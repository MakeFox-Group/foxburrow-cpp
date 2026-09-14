// Fused fp8 (E4M3) activation quantisation. See fp8_quant.hpp for why this replaced an
// ATen chain, and nvfp4_quant.cu for the same story told about NVFP4.

#include <torch/types.h>
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cmath>
#include <atomic>
#include <cstdio>

#include "foxburrow/cuda_arena.hpp"   // fb::stage_epoch — the scratch guard below
#include "foxburrow/fp8_quant.hpp"

namespace foxburrow::fp8 {

namespace {

constexpr float kE4M3Max = 448.0f;
constexpr int   kThreads = 256;

// Widen a kernel element to float. Plain overloads on the exact element types (not a
// generic template) so an unsupported T fails to compile instead of silently
// reinterpreting. float is here so count_nonfinite can see the fp8 SCALES, which are
// float32 -- it used to ignore them.
__device__ __forceinline__ float widen(const __nv_bfloat16& v) { return __bfloat162float(v); }
__device__ __forceinline__ float widen(const __half& v)        { return __half2float(v); }
__device__ __forceinline__ float widen(const float& v)         { return v; }

__device__ __forceinline__ __nv_fp8_storage_t to_e4m3(float v) {
    // SATFINITE clamps to +-448 in hardware, which is exactly what the .clamp() in the
    // old chain did, so the clamp is not a separate step here.
    return __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
}

// ---- static scale: one pass, grid-stride ------------------------------------------
template <typename T>
__global__ void quant_static_kernel(const T* __restrict__ x,
                                    __nv_fp8_storage_t* __restrict__ out,
                                    float inv, int64_t n) {
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
        out[i] = to_e4m3(widen(x[i]) * inv);
}

// ---- dynamic: fused abs-max, then quantise with a device-side scale ----------------
//
// NO EARLY RETURN BEFORE THE WARP REDUCTION. This is the bug nvfp4_quant.cu's
// blockamax_kernel documents at length and paid for: a thread that returns early has
// exited, and __shfl_down_sync naming it in a full mask is undefined behaviour. The
// result there was not a crash but a too-large amax, every activation quantised toward
// zero, and a finite, plausible, wrong latent. Inactive lanes carry 0.0 instead, which
// is the identity for a max over non-negative magnitudes, and every lane reaches the
// shuffle.
template <typename T>
__global__ void amax_kernel(const T* __restrict__ x, int* __restrict__ gmax_bits, int64_t n) {
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    float a = 0.0f;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
        a = fmaxf(a, fabsf(widen(x[i])));
    for (int off = 16; off > 0; off >>= 1)
        a = fmaxf(a, __shfl_down_sync(0xffffffffu, a, off));
    // amax is non-negative, so the int reinterpretation preserves ordering and atomicMax
    // on the bit pattern is a correct max on the float.
    if ((threadIdx.x & 31) == 0)
        atomicMax(gmax_bits, __float_as_int(a));
}

__global__ void scale_from_amax_kernel(const int* __restrict__ gmax_bits,
                                       float* __restrict__ scale,
                                       float* __restrict__ inv) {
    float gmax = __int_as_float(*gmax_bits);
    // CLAMP DOWN AS WELL AS UP. This clamped only the bottom (1e-12, so an
    // all-zero activation cannot give a 0 scale) and let the top run away.
    //
    // An amax of INF makes inv = 448/inf = 0, and then the quantise below
    // evaluates inf * 0 for the very element that was infinite. That is NaN.
    // So a single inf anywhere in an activation does not saturate -- it
    // POISONS THE WHOLE TENSOR through the scale, and every finite element
    // quantises to zero at the same time.
    //
    // This is also why no inf has ever been seen in this investigation. The
    // quantiser eats inf and emits NaN, so by the time anything downstream
    // looks, there is no inf left to find -- an observation that stood
    // unexplained through nine hypotheses.
    //
    // Clamping to a finite amax makes an inf element saturate to +-448 like
    // any other out-of-range value (SATFINITE, see to_e4m3) and leaves the
    // finite elements correctly scaled. Degraded, but finite and recoverable,
    // which is the difference between one bad pixel and a dead generation.
    if (!isfinite(gmax) || gmax <= 0.0f) gmax = 1.0f;
    gmax = fmaxf(gmax, 1e-12f);
    const float s    = gmax / kE4M3Max;
    *scale = s;
    *inv   = kE4M3Max / gmax;      // == 1/s, computed without a second division
}

template <typename T>
__global__ void quant_dynamic_kernel(const T* __restrict__ x,
                                     __nv_fp8_storage_t* __restrict__ out,
                                     const float* __restrict__ inv, int64_t n) {
    const float k = *inv;
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
        out[i] = to_e4m3(widen(x[i]) * k);
}

// ---- NaN birthplace, device-side ---------------------------------------------------
//
// One kernel per promoted linear, NO host sync. Each block reduces "does my slice
// contain a NaN" and, if so, atomicMin's this layer's index into a single int. The
// host reads that int once, only when the forward has already been found bad.
//
// The sync-per-layer version could only be armed on a RETRY, and retries usually
// succeed -- three consecutive firings reported "the retry produced no NaN" and named
// nothing. This records on the ORIGINAL forward, which is the one that actually fails.
template <typename T>
__global__ void nan_first_kernel(const T* __restrict__ x, int64_t n, int idx,
                                 int* __restrict__ first_bad) {
    // NO EARLY RETURN before the reduction, for the reason amax_kernel documents:
    // a thread that has exited is still named by a full-mask shuffle, which is UB.
    bool bad = false;
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const float v = widen(x[i]);
        // NON-FINITE, not just NaN. This was `v != v`, which is blind to inf,
        // and inf is precisely what an fp16 overflow produces BEFORE anything
        // turns it into NaN. With the quantiser now saturating (SATFINITE) an
        // inf in the activation quantises to a finite 448, so a linear whose
        // INPUT carried inf reads "CLEAN IN" on the fp8 flag and then "NaN
        // OUT" when its fp16 output overflows and the next op does inf-inf.
        // That is the exact signature of the residual firing, and it would
        // send the hunt to the GEMM when the origin is an upstream overflow.
        // "Zero inf ever seen" in this investigation was measured with this
        // NaN-only test and therefore never tested for inf at all.
        bad = bad || !isfinite(v);
    }
    unsigned mask = __ballot_sync(0xffffffffu, bad);
    if ((threadIdx.x & 31) == 0 && mask != 0u) atomicMin(first_bad, idx);
}

// fp8 flavour of the same check. e4m3 NaN is the all-ones exponent AND all-ones
// mantissa, i.e. the byte 0x7F or 0xFF -- there is no inf encoding to confuse it
// with. Lets the trace see whether a linear's INPUT was already bad, which the
// bf16/half overload cannot do because the input has already been quantised.
__global__ void nan_first_fp8_kernel(const unsigned char* __restrict__ x, int64_t n,
                                     int idx, int* __restrict__ first_bad) {
    bool bad = false;
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const unsigned char b = x[i] & 0x7F;
        bad = bad || (b == 0x7F);
    }
    unsigned mask = __ballot_sync(0xffffffffu, bad);
    if ((threadIdx.x & 31) == 0 && mask != 0u) atomicMin(first_bad, idx);
}

int blocks_for(int64_t n) {
    const int64_t want = (n + kThreads - 1) / kThreads;
    return (int)(want < 1 ? 1 : (want > 65535 ? 65535 : want));   // grid-stride handles the rest
}

at::Tensor make_out(const at::Tensor& x) {
    return at::empty(x.sizes(), x.options().dtype(at::kFloat8_e4m3fn));
}

void check_in(const at::Tensor& x) {
    TORCH_CHECK(x.is_cuda(), "fp8 quantise: input must be CUDA");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16 || x.scalar_type() == at::kHalf,
                "fp8 quantise: input must be bf16 or fp16, got ", x.scalar_type());
}

}  // namespace

at::Tensor quantize_static(const at::Tensor& x_in, float inv_scale) {
    check_in(x_in);
    // SAME HAZARD FROM THE OTHER DIRECTION, guarded at the boundary rather than
    // trusted from the caller. `inv` is 1/(scale * headroom); a denormal-tiny
    // frozen scale overflows that to inf, and then every ZERO element of the
    // activation quantises as 0 * inf = NaN -- the failure fp8_calib_cache's
    // kMinPersistedActScale exists to keep off disk. The layer-level guards
    // catch it upstream; this makes the kernel itself incapable of turning a
    // bad scale into NaN, which is worth having in the one place every fp8
    // activation in the daemon passes through.
    if (!std::isfinite(inv_scale) || inv_scale == 0.0f) inv_scale = 1.0f;
    auto x = x_in.contiguous();
    auto out = make_out(x);
    const int64_t n = x.numel();
    if (n == 0) return out;
    const c10::cuda::CUDAGuard g(x.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int blocks = blocks_for(n);
    if (x.scalar_type() == at::kBFloat16) {
        quant_static_kernel<__nv_bfloat16><<<blocks, kThreads, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.const_data_ptr()),
            reinterpret_cast<__nv_fp8_storage_t*>(out.data_ptr()), inv_scale, n);
    } else {
        quant_static_kernel<__half><<<blocks, kThreads, 0, stream>>>(
            reinterpret_cast<const __half*>(x.const_data_ptr()),
            reinterpret_cast<__nv_fp8_storage_t*>(out.data_ptr()), inv_scale, n);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

DynQuant quantize_dynamic(const at::Tensor& x_in) {
    check_in(x_in);
    auto x = x_in.contiguous();
    auto out = make_out(x);
    auto f32 = x.options().dtype(at::kFloat);
    if (x.numel() == 0) { auto z = at::empty({1}, f32); z.fill_(1.0f); return {out, z}; }

    const c10::cuda::CUDAGuard g(x.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int64_t n = x.numel();
    const int blocks = blocks_for(n);

    // gmax and inv live on device for the whole sequence; nothing crosses to the
    // host. They are also REUSED per thread rather than reallocated, because
    // this is the highest-frequency allocation in the daemon: on the fp8 path it
    // runs per promoted linear per forward, ~25k times a generation. Caching the
    // frozen path's equivalent tensor (x_scale_dev_lane_ in no_init_layers.hpp)
    // took the NaN rate from 14 retries in 192 generations to 1 in 195, so this
    // churn is implicated and this is the rest of it.
    //
    // thread_local IS per lane: each lane is its own runner thread with its own
    // stream, so no buffer is shared between lanes and no ordering between them
    // is needed. Within a lane, reuse is safe because every read and write is
    // enqueued on that one stream and runs in order -- the next call cannot
    // overtake the previous call's kernels.
    //
    // `scale` RIDES A RING rather than a single shared buffer, because unlike
    // gmax and inv it ESCAPES this function. Cross-attention holds TWO QuantActs
    // alive at once:
    //     auto qx = to_q->fp8_prequantize(x);
    //     auto qc = to_k->fp8_prequantize(ctx);
    // One shared buffer would make those alias and to_q's GEMM would silently
    // rescale by the CONTEXT's amax -- wrong numbers, no error, nothing in the
    // log. I wrote that version first and reverted it before it shipped.
    //
    // At most two are ever live, so with 16 slots a buffer is only rewritten
    // after 16 intervening calls, by which time the earlier GEMM is long
    // enqueued on this same stream and ordered ahead of the rewrite.
    constexpr int kRing = 16;
    // STAGE EPOCH. This is the guard x_scale_epoch_ and act_scale_epoch_ exist
    // for, in the one place that cached device tensors across stages without
    // it.
    //
    // gmax, inv and all sixteen ring slots are minted inside a stage and then
    // held for the life of the thread. A tensor minted inside a stage lives in a
    // band that is RESET at the stage boundary: the handle stays defined, stays
    // on the right device and stays non-null, while the bytes underneath it are
    // handed to whatever allocates next. Every check above -- dev, defined() --
    // still passes, so the scratch is reused and:
    //
    //   * gmax.zero_() and amax_kernel write into another tenant's bytes;
    //   * scale_from_amax_kernel then READS gmax, gets that tenant's data
    //     rather than this activation's amax, and writes inv;
    //   * quant_dynamic_kernel divides the activation by that inv.
    //
    // A clean tensor goes in and a corrupt fp8 activation comes out, which is
    // exactly what the failing forward reports: inputs clean, weights clean,
    // frozen scales intact (those ARE epoch-guarded), and q/k/v all non-finite
    // together -- together because self-attention shares ONE QuantAct across
    // to_q/to_k/to_v, so one bad quantise poisons all three. k and v carried
    // byte-identical non-finite counts, which is what sharing one input looks
    // like and not what three independent corruptions look like.
    //
    // It also explains the two axes the bug always needed. fp8, because this
    // scratch only exists on the fp8 path. Multi-lane, because the reissued
    // bytes need another tenant to claim them. And every failure reports "630
    // still CALIBRATING", i.e. the dynamic path -- the only path that touches
    // this scratch at all; the frozen path uses x_scale_dev_lane_, which was
    // epoch-guarded already.
    //
    // Recorded in the fix history as "allocation churn in quantize_dynamic
    // narrowed the window and moved the rate, which READ as progress and was
    // the same bug made less likely": allocating fresh every call was never a
    // performance mistake being corrected, it was accidentally correct. Caching
    // the buffers is the right optimisation and this stamp is what makes it
    // safe.
    // AND THE STREAM. gmax and inv are SINGLE buffers shared by every call this
    // thread makes, and the only thing making that safe is stated in the comment
    // above: "every read and write is enqueued on that one stream and runs in
    // order -- the next call cannot overtake the previous call's kernels."
    //
    // That is true for one stream and false the moment the thread's current
    // stream changes. The sequence per call is gmax.zero_() -> amax_kernel ->
    // scale_from_amax_kernel (reads gmax, writes scale and inv) ->
    // quant_dynamic_kernel (reads inv). Run call N on stream A and call N+1 on
    // stream B and nothing orders them: N+1's zero_ and amax can land between
    // N's amax and N's scale_from_amax, so N's GEMM is rescaled by an amax that
    // belongs to a different activation -- or by a half-written one.
    //
    // Nothing in quantize_dynamic pins the stream; it takes whatever
    // getCurrentCUDAStream() returns, so any CUDAStreamGuard anywhere up the
    // call stack silently changes it. Including the stream in the rebuild
    // condition removes the assumption entirely: a different stream gets
    // different buffers, so cross-stream reuse cannot happen whether or not the
    // stream actually moves.
    //
    // This is the residual after the epoch fix: one NaN in 284 generations,
    // "CLEAN IN, NaN OUT" at a single fp8 GEMM with every weight finite and the
    // input already quantised clean, on the CALIBRATING path -- which is this
    // path. The activation scale is the only input to that GEMM nothing had
    // checked (DEVICE SCALE SCAN covers x_scale_dev_lane_, the FROZEN path).
    struct DynScratch {
        at::Tensor gmax, inv;
        at::Tensor ring[kRing];
        int next = 0;
        int dev  = -1;
        std::uint64_t epoch = 0;   // 0 is never live: fb::stage_epoch() starts at 1
        cudaStream_t stream = nullptr;
    };
    thread_local DynScratch t_scr;
    const int dev_i = x.device().index();
    const cudaStream_t stream_now = stream.stream();
    const std::uint64_t epoch_now = fb::stage_epoch();
    if (t_scr.dev != dev_i || !t_scr.gmax.defined() || t_scr.epoch != epoch_now
        || t_scr.stream != stream_now) {
        // SAY SO IF THE STREAM IS WHAT MOVED — that is the unordered-reuse case
        // and it is worth knowing whether it happens at all, because if it does
        // then every dynamic quantise before this guard was racing its own
        // predecessor on gmax/inv.
        if (t_scr.gmax.defined() && t_scr.dev == dev_i && t_scr.epoch == epoch_now
            && t_scr.stream != stream_now) {
            static thread_local bool said_stream = false;
            if (!said_stream) {
                said_stream = true;
                std::fprintf(stderr,
                             "[fp8-quant] dynamic-quantise scratch reused on a DIFFERENT "
                             "STREAM within one stage (%p -> %p) — rebuilding. gmax/inv are "
                             "single buffers whose safety depended on one stream ordering "
                             "every call; across streams nothing ordered them.\n",
                             static_cast<void*>(t_scr.stream),
                             static_cast<void*>(stream_now));
            }
        }
        // SAY SO THE FIRST TIME THE EPOCH IS WHAT REBUILT IT.
        //
        // A clean run cannot distinguish "this guard fixed the bug" from "this
        // guard never fires and something else moved the rate" -- three fixes on
        // this bug already passed clean runs and were later measured dead. This
        // line is the positive reading: if it prints, the scratch really was
        // being carried across a stage boundary and really was being reused with
        // its bytes reissued. If it never prints, this fix is inert and the
        // cause is elsewhere, whatever the NaN count says.
        //
        // Once per thread, naming both epochs, so it is evidence rather than
        // noise.
        if (t_scr.gmax.defined() && t_scr.dev == dev_i && t_scr.epoch != epoch_now) {
            static thread_local bool said = false;
            if (!said) {
                said = true;
                std::fprintf(stderr,
                             "[fp8-quant] dynamic-quantise scratch was STALE across a "
                             "stage boundary (built in epoch %llu, now %llu) — rebuilding. "
                             "Before this guard the old handles were reused and their "
                             "bytes had already been reissued.\n",
                             static_cast<unsigned long long>(t_scr.epoch),
                             static_cast<unsigned long long>(epoch_now));
            }
        }
        t_scr.gmax = at::empty({1}, x.options().dtype(at::kInt));
        t_scr.inv  = at::empty({1}, f32);
        for (int i = 0; i < kRing; ++i) t_scr.ring[i] = at::empty({1}, f32);
        t_scr.next   = 0;
        t_scr.dev    = dev_i;
        t_scr.epoch  = epoch_now;
        t_scr.stream = stream_now;
    }
    auto gmax = t_scr.gmax;
    auto inv  = t_scr.inv;
    gmax.zero_();   // atomicMax needs a zero start; a kernel, not an allocation

    if (x.scalar_type() == at::kBFloat16) {
        amax_kernel<__nv_bfloat16><<<blocks, kThreads, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.const_data_ptr()),
            gmax.data_ptr<int>(), n);
    } else {
        amax_kernel<__half><<<blocks, kThreads, 0, stream>>>(
            reinterpret_cast<const __half*>(x.const_data_ptr()),
            gmax.data_ptr<int>(), n);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    // ENFORCED, not merely asserted in a comment. The 16 slots are sufficient
    // only while at most a couple of returned scales are live at once, and
    // nothing in the type system says a future caller has to honour that. A
    // violation would be silent: two unrelated activations sharing one scale
    // buffer, wrong numbers, no error, nothing in the log -- the exact failure
    // the single-buffer version was reverted for.
    //
    // The ring holds one reference to each slot, so use_count() > 1 means a
    // caller downstream is still holding this one. Rather than abort a
    // generation, fall back to a fresh allocation for this call: correct by
    // construction, no worse than the pre-ring behaviour, and it says so once
    // per thread so the invariant break is visible instead of theoretical.
    // PROBE FORWARD past a live slot rather than giving up on the ring. Stopping
    // at the first busy slot and never advancing `next` would pin the cursor
    // there: one long-held QuantAct would turn every later call into a fresh
    // allocation for the rest of the thread's life, which is the churn the ring
    // exists to remove.
    at::Tensor scale;
    for (int probe = 0; probe < kRing; ++probe) {
        const int slot = (t_scr.next + probe) % kRing;
        if (t_scr.ring[slot].use_count() > 1) continue;   // ring + nobody else == 1
        scale = t_scr.ring[slot];
        t_scr.next = (slot + 1) % kRing;
        break;
    }
    if (!scale.defined()) {
        // Every slot live at once. Correct by construction, no worse than the
        // pre-ring behaviour, and said once per thread so the broken invariant is
        // visible instead of theoretical.
        static thread_local bool warned = false;
        if (!warned) {
            warned = true;
            std::fprintf(stderr,
                         "[fp8-quant] all %d scale ring slots are still live -- more "
                         "QuantActs are being held at once than the ring can cover. "
                         "Falling back to fresh buffers; the ring needs to grow or "
                         "the caller needs to release sooner.\n", kRing);
        }
        scale = at::empty({1}, f32);
    }

    scale_from_amax_kernel<<<1, 1, 0, stream>>>(
        gmax.const_data_ptr<int>(), scale.data_ptr<float>(), inv.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    if (x.scalar_type() == at::kBFloat16) {
        quant_dynamic_kernel<__nv_bfloat16><<<blocks, kThreads, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.const_data_ptr()),
            reinterpret_cast<__nv_fp8_storage_t*>(out.data_ptr()),
            inv.const_data_ptr<float>(), n);
    } else {
        quant_dynamic_kernel<__half><<<blocks, kThreads, 0, stream>>>(
            reinterpret_cast<const __half*>(x.const_data_ptr()),
            reinterpret_cast<__nv_fp8_storage_t*>(out.data_ptr()),
            inv.const_data_ptr<float>(), n);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out, scale};
}

}  // namespace foxburrow::fp8

namespace foxburrow::fp8 {
// PER THREAD, i.e. per lane. A process-global was wrong and the trace caught
// it itself: the UNet has 630 promoted linears and single firings reported 483
// and 1028. Anything over 630 is peer traffic -- while lane A had the flag
// armed, every OTHER lane's fp8_forward saw `armed` too and incremented the
// counters, so layers_seen was contaminated and `first_layer` could name a
// layer from a forward that never failed.
//
// A lane arms this around its own retry and reads it on the same thread, so
// thread_local is exactly the scope the diagnostic always meant.
NanTrace& nan_trace() { thread_local NanTrace t; return t; }
}  // namespace foxburrow::fp8

namespace foxburrow::fp8 {

// Flag, on device and without syncing, whether `t` contains a NaN — recording
// `idx` into `first_bad` if it does and `idx` is the lowest so far. Supports the
// two half types the fp8 path produces; anything else is ignored rather than
// forcing a conversion that would allocate on a hot path.
void nan_flag_first(const at::Tensor& t, int idx, at::Tensor& first_bad) {
    if (!t.defined() || t.numel() == 0 || !t.is_cuda() || !first_bad.defined()) return;
    const auto dt = t.scalar_type();
    if (dt == at::kFloat8_e4m3fn) {
        auto x8 = t.contiguous();
        const int64_t n8 = x8.numel();
        const c10::cuda::CUDAGuard g8(x8.device());
        auto st8 = at::cuda::getCurrentCUDAStream();
        const int b8 = (int)std::min<int64_t>((n8 + 255) / 256, 1024);
        nan_first_fp8_kernel<<<b8 < 1 ? 1 : b8, 256, 0, st8>>>(
            reinterpret_cast<const unsigned char*>(x8.const_data_ptr()), n8, idx,
            first_bad.data_ptr<int>());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return;
    }
    if (dt != at::kBFloat16 && dt != at::kHalf && dt != at::kFloat) return;
    auto x = t.contiguous();
    const int64_t n = x.numel();
    const c10::cuda::CUDAGuard g(x.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int blocks = (int)std::min<int64_t>((n + 255) / 256, 1024);
    if (dt == at::kBFloat16) {
        nan_first_kernel<__nv_bfloat16><<<blocks < 1 ? 1 : blocks, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.const_data_ptr()), n, idx,
            first_bad.data_ptr<int>());
    } else if (dt == at::kHalf) {
        nan_first_kernel<__half><<<blocks < 1 ? 1 : blocks, 256, 0, stream>>>(
            reinterpret_cast<const __half*>(x.const_data_ptr()), n, idx,
            first_bad.data_ptr<int>());
    } else {
        nan_first_kernel<float><<<blocks < 1 ? 1 : blocks, 256, 0, stream>>>(
            x.const_data_ptr<float>(), n, idx, first_bad.data_ptr<int>());
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace foxburrow::fp8

namespace foxburrow::fp8 {
namespace {
// Count non-finite elements and remember the LOWEST slot that had any. Two
// ints: [0] = total non-finite seen this forward, [1] = first slot (atomicMin).
// NON-FINITE = inf OR NaN, counted into out[slot]. Each slot is an INDEPENDENT
// counter, so several tensors can be checked in one forward and the report can
// say which of them went bad rather than only which was lowest-indexed.
template <typename T>
__global__ void count_nonfinite_kernel(const T* __restrict__ x, int64_t n,
                                       int slot, int* __restrict__ out) {
    int local = 0;
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const float v = widen(x[i]);
        if (!isfinite(v)) ++local;
    }
    for (int off = 16; off > 0; off >>= 1)
        local += __shfl_down_sync(0xffffffffu, local, off);
    if ((threadIdx.x & 31) == 0 && local > 0) atomicAdd(out + slot, local);
}
}  // namespace

void count_nonfinite(const at::Tensor& t, at::Tensor& counter, int slot) {
    if (!t.defined() || t.numel() == 0 || !t.is_cuda() || !counter.defined()) return;
    if (slot < 0 || slot >= counter.numel()) return;   // the only slot-indexed probe without the guard
    const auto dt = t.scalar_type();
    // FLOAT32 TOO. This accepted only the two half types and silently
    // returned for anything else -- and the fp8 SCALES are float32. The GEMM
    // SCALE SCAN that counts non-finite x_scale/weight_scale was therefore
    // going to report 0 on every firing for the life of the branch, and read
    // as "both scales finite everywhere -- the corruption is not the scale
    // operand". An instrument that cannot see its operand is not an
    // instrument; it is a reassurance generator. Caught on read before it ran.
    if (dt != at::kBFloat16 && dt != at::kHalf && dt != at::kFloat) return;
    auto x = t.contiguous();
    const int64_t n = x.numel();
    const c10::cuda::CUDAGuard g(x.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int blocks = (int)std::min<int64_t>((n + 255) / 256, 1024);
    if (dt == at::kBFloat16) {
        count_nonfinite_kernel<__nv_bfloat16><<<blocks < 1 ? 1 : blocks, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.const_data_ptr()), n, slot,
            counter.data_ptr<int>());
    } else if (dt == at::kHalf) {
        count_nonfinite_kernel<__half><<<blocks < 1 ? 1 : blocks, 256, 0, stream>>>(
            reinterpret_cast<const __half*>(x.const_data_ptr()), n, slot,
            counter.data_ptr<int>());
    } else {
        count_nonfinite_kernel<float><<<blocks < 1 ? 1 : blocks, 256, 0, stream>>>(
            x.const_data_ptr<float>(), n, slot, counter.data_ptr<int>());
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}  // namespace foxburrow::fp8

namespace foxburrow::fp8 {
namespace {
// Max |x| into out[slot], as an ordered int bit-pattern (amax is non-negative,
// so atomicMax on the bits is a correct max on the float — same trick
// amax_kernel uses).
template <typename T>
__global__ void amax_slot_kernel(const T* __restrict__ x, int64_t n, int slot,
                                 int* __restrict__ out) {
    float a = 0.0f;
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const float v = fabsf(widen(x[i]));
        if (isfinite(v)) a = fmaxf(a, v);        // ignore inf/NaN: we want the
                                                 // largest FINITE magnitude
    }
    for (int off = 16; off > 0; off >>= 1)
        a = fmaxf(a, __shfl_down_sync(0xffffffffu, a, off));
    if ((threadIdx.x & 31) == 0) atomicMax(out + slot, __float_as_int(a));
}
}  // namespace

void amax_into(const at::Tensor& t, at::Tensor& out, int slot) {
    if (!t.defined() || t.numel() == 0 || !t.is_cuda() || !out.defined()) return;
    if (slot < 0 || slot >= out.numel()) return;   // every sibling probe checks; this one wrote past the buffer
    const auto dt = t.scalar_type();
    if (dt != at::kBFloat16 && dt != at::kHalf) return;
    auto x = t.contiguous();
    const int64_t n = x.numel();
    const c10::cuda::CUDAGuard g(x.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int blocks = (int)std::min<int64_t>((n + 255) / 256, 1024);
    if (dt == at::kBFloat16)
        amax_slot_kernel<__nv_bfloat16><<<blocks < 1 ? 1 : blocks, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.const_data_ptr()), n, slot,
            out.data_ptr<int>());
    else
        amax_slot_kernel<__half><<<blocks < 1 ? 1 : blocks, 256, 0, stream>>>(
            reinterpret_cast<const __half*>(x.const_data_ptr()), n, slot,
            out.data_ptr<int>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

namespace {
// AMAX OF AN fp8 OPERAND, decoded. e4m3 tops out at 448 by construction, so a
// value above it means the bytes are not a valid quantised activation/weight --
// i.e. something wrote into the buffer. NaN bytes (0x7F/0xFF) are skipped so a
// poisoned element cannot mask the magnitude question.
__global__ void amax_fp8_kernel(const unsigned char* __restrict__ x, int64_t n,
                                int slot, int* __restrict__ out) {
    float a = 0.0f;
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const unsigned char b = x[i];
        if ((b & 0x7F) == 0x7F) continue;               // e4m3 NaN
        const float v = __half2float(__nv_cvt_fp8_to_halfraw(b, __NV_E4M3));
        a = fmaxf(a, fabsf(v));
    }
    for (int off = 16; off > 0; off >>= 1)
        a = fmaxf(a, __shfl_down_sync(0xffffffffu, a, off));
    if ((threadIdx.x & 31) == 0) atomicMax(out + slot, __float_as_int(a));
}
}  // namespace

namespace {
// 0x7E00 — an fp16 quiet NaN with a distinctive payload. Deliberately NOT
// 0x7C00 (the inf an overflow produces) so a survivor cannot be mistaken for a
// computed result, and NOT zero so it cannot be mistaken for an untouched
// zero-init buffer.
constexpr unsigned short kPoison16 = 0x7E00;

__global__ void poison_kernel(unsigned short* __restrict__ p, int64_t n) {
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
        p[i] = kPoison16;
}

__global__ void count_poison_kernel(const unsigned short* __restrict__ p, int64_t n,
                                    int slot, int* __restrict__ out) {
    int local = 0;
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
        if (p[i] == kPoison16) ++local;
    for (int off = 16; off > 0; off >>= 1)
        local += __shfl_down_sync(0xffffffffu, local, off);
    if ((threadIdx.x & 31) == 0 && local > 0) atomicAdd(out + slot, local);
}
}  // namespace

void poison_fp16(at::Tensor& t) {
    if (!t.defined() || t.numel() == 0 || !t.is_cuda()) return;
    if (t.scalar_type() != at::kHalf) return;   // bf16 path is not the failing one
    const c10::cuda::CUDAGuard g(t.device());
    const int64_t n = t.numel();
    const int blocks = (int)std::min<int64_t>((n + 255) / 256, 1024);
    poison_kernel<<<blocks < 1 ? 1 : blocks, 256, 0,
                    at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<unsigned short*>(t.data_ptr()), n);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void count_poison_fp16(const at::Tensor& t, at::Tensor& out, int slot) {
    if (!t.defined() || t.numel() == 0 || !t.is_cuda() || !out.defined()) return;
    if (t.scalar_type() != at::kHalf) return;
    if (slot < 0 || slot >= out.numel()) return;
    auto x = t.contiguous();
    const c10::cuda::CUDAGuard g(x.device());
    const int64_t n = x.numel();
    const int blocks = (int)std::min<int64_t>((n + 255) / 256, 1024);
    count_poison_kernel<<<blocks < 1 ? 1 : blocks, 256, 0,
                          at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const unsigned short*>(x.const_data_ptr()), n, slot,
        out.data_ptr<int>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void amax_fp8_into(const at::Tensor& t, at::Tensor& out, int slot) {
    if (!t.defined() || t.numel() == 0 || !t.is_cuda() || !out.defined()) return;
    if (t.scalar_type() != at::kFloat8_e4m3fn) return;
    if (slot < 0 || slot >= out.numel()) return;
    auto x = t.contiguous();
    const int64_t n = x.numel();
    const c10::cuda::CUDAGuard g(x.device());
    const int blocks = (int)std::min<int64_t>((n + 255) / 256, 1024);
    amax_fp8_kernel<<<blocks < 1 ? 1 : blocks, 256, 0,
                      at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const unsigned char*>(x.const_data_ptr()), n, slot,
        out.data_ptr<int>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

namespace {
// One thread. Copies the two scalars the GEMM is about to consume.
__global__ void record_scales_kernel(const float* __restrict__ xs,
                                     const float* __restrict__ ws,
                                     int idx, float* __restrict__ out) {
    // NaN, NOT 0, when an operand could not be read. A rejected operand
    // recorded as 0.0 is indistinguishable from a genuine zero scale, and the
    // first run of this probe printed "w_scale=0" for all 630 layers -- a dead
    // column that read as data. NaN cannot be mistaken for a measurement.
    out[2 * idx]     = (xs != nullptr) ? *xs : __int_as_float(0x7fc00000);
    out[2 * idx + 1] = (ws != nullptr) ? *ws : __int_as_float(0x7fc00000);
}
}  // namespace

namespace {
std::atomic<bool> g_nan_trace{false};
std::atomic<bool> g_nan_trace_amax{false};
}  // namespace

void set_nan_trace(bool on, bool amax) noexcept {
    g_nan_trace.store(on, std::memory_order_relaxed);
    g_nan_trace_amax.store(on && amax, std::memory_order_relaxed);
}
bool nan_trace_on()      noexcept { return g_nan_trace.load(std::memory_order_relaxed); }
bool nan_trace_amax_on() noexcept { return g_nan_trace_amax.load(std::memory_order_relaxed); }

void record_gemm_scales(const at::Tensor& x_scale, const at::Tensor& w_scale,
                        int idx, at::Tensor& out) {
    if (!out.defined() || idx < 0 || 2 * idx + 1 >= out.numel()) return;
    // Both scales are float32 by construction (DynQuant::scale and the
    // registered weight_scale buffer). A non-float scale means the caller
    // changed something this recorder has not been taught, and recording a
    // reinterpreted value would be worse than recording none.
    const float* xp = (x_scale.defined() && x_scale.numel() > 0
                       && x_scale.is_cuda()
                       && x_scale.scalar_type() == at::kFloat)
                          ? x_scale.const_data_ptr<float>() : nullptr;
    const float* wp = (w_scale.defined() && w_scale.numel() > 0
                       && w_scale.is_cuda()
                       && w_scale.scalar_type() == at::kFloat)
                          ? w_scale.const_data_ptr<float>() : nullptr;
    // Do NOT early-return when both are unreadable: the slot must show NaN so
    // the report says "not read" instead of leaving a stale zero in place.
    const c10::cuda::CUDAGuard g(out.device());
    record_scales_kernel<<<1, 1, 0, at::cuda::getCurrentCUDAStream()>>>(
        xp, wp, idx, out.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}  // namespace foxburrow::fp8
