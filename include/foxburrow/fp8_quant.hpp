#pragma once

// Fused activation quantisation for the native fp8 (E4M3) GEMM path.
//
// WHY THIS EXISTS. fp8_forward used to quantise its activation with an ATen chain:
//
//     x_fp8 = x.mul(inv).clamp(-448, 448).to(kFloat8_e4m3fn);
//
// which is three kernels and two full-size temporaries per call, on top of whatever
// the reduction costs on the dynamic path. That is per LINEAR, per forward: an SDXL
// UNet promotes 630 of them and runs 40 forwards for a 20-step CFG job, so the chain
// executes ~25k times per image, each pass reading and writing the whole activation.
//
// It is the same trap, in the same codebase, that nvfp4_quant.cu was written to get out
// of — its header records that the equivalent ATen chain "was the whole reason the
// NVFP4 checkpoint ran 2.2x SLOWER than the fp8 one instead of faster". The fp8 path
// simply had not been given the same treatment yet.
//
// These kernels do it in ONE pass over the activation (two on the dynamic path: a fused
// abs-max reduction, then the quantise), with no intermediate tensors and no host sync.
//
// DTYPE: bf16 and fp16 inputs are both supported and BOTH matter — the DiT families run
// bf16, SDXL runs fp16. Arithmetic is done in fp32 regardless, which is if anything
// more accurate than the old chain's bf16-precision multiply; against e4m3's 3 mantissa
// bits the difference is far below one ulp of the result.
//
// MULTI-ARCH: plain CUDA cores plus the cuda_fp8.h conversion intrinsics only, so this
// builds and runs across CMAKE_CUDA_ARCHITECTURES (86/89/120) rather than needing
// Blackwell — the same portability constraint nvfp4_w4a16.cu documents.

#include <torch/types.h>

namespace foxburrow::fp8 {

// Quantise with a KNOWN scale (the frozen, headroom-padded calibration scale).
// `inv_scale` is 448/scale, passed by value as a host float — no device round trip.
// Returns a contiguous Float8_e4m3fn tensor with x's shape.
at::Tensor quantize_static(const at::Tensor& x, float inv_scale);

struct DynQuant {
    at::Tensor x_fp8;    // Float8_e4m3fn, x's shape
    at::Tensor scale;    // (1,) float32 — amax/448, on x's device
};

// Quantise with a per-call amax, computed ENTIRELY on device: a fused abs-max reduction
// then a fused quantise. No .item(), so no host sync anywhere on this path.
DynQuant quantize_dynamic(const at::Tensor& x);
// quantize_dynamic with the max already known (amax: fp32 [1] on x's device, the largest
// |x| -- e.g. from the GEGLU epilogue, sdxl_fp8::gemm's geglu_amax): its quantise pass
// alone, the same scale and bytes. CUDA and metadata allocate the same tensors.
DynQuant quantize_with_amax(const at::Tensor& x, const at::Tensor& amax);
// LayerNorm (affine, eps) of x's rows, written as e4m3 with quantize_dynamic's scale for
// that output -- without the fp16 output: x_fp8 is [rows, C]. x: contiguous fp16, rows of
// C % 8 == 0, C <= 2048 halves, 16-byte aligned; gamma/beta fp16 [C]. The row statistics (a
// two-pass mean and variance, not ATen's Welford) and the per-element arithmetic order are
// this kernel's own, so a value can differ from at::layer_norm's by an fp16 ulp. CUDA and
// metadata allocate the same tensors (metadata also the unfused path's fp16 output).
DynQuant layer_norm_dynamic(const at::Tensor& x, const at::Tensor& gamma, const at::Tensor& beta, double eps);
// Per-token s8 for the s8 linears: x_fp8 is kChar [rows, C] (x's rows), scale fp32 [rows]
// = each row's |max| / 127 (1 for a zero row), values rounded half to even (a NaN to 0).
// x: contiguous fp16, C % 8 == 0, C <= 2048, 16-byte aligned. One launch.
DynQuant quantize_rows_s8(const at::Tensor& x);
// The same of each row's LayerNorm (affine, eps), its fp16 value as layer_norm_dynamic's.
DynQuant layer_norm_rows_s8(const at::Tensor& x, const at::Tensor& gamma, const at::Tensor& beta, double eps);

// An e4m3 tensor as bf16 or fp16, exactly, in one launch. (The stock dtype
// conversion of an fp8 tensor on a card goes through the generic per-element
// dynamic cast: correct, and several times slower than the weights' bytes can
// be read.) The same allocation on Meta.
at::Tensor decode_e4m3(const at::Tensor& values, c10::ScalarType dtype);

// values <- values * scale in place, for a bf16 or fp16 tensor and one fp32
// scale on the same card (an fp8 weight scale, say): the product is formed in
// fp32 and rounded once, with the scale read on the device. A Meta tensor is
// left alone (nothing is allocated either way).
void scale_inplace(at::Tensor& values, const at::Tensor& scale);

// ---------------------------------------------------------------------------
// NaN birthplace trace — diagnostic, OFF unless armed
// ---------------------------------------------------------------------------
//
// The multilane fp8 NaN is born in an attention-bearing block and never in an
// attention-free one, which is the same statement as "born at a promoted
// linear": ResBlocks are convolutions and are not promoted. Everything durable
// has been measured clean at the moment of failure -- weights, the frozen
// device scales, the inputs to the network, and the inputs again compared
// across the forward -- and the arena reports zero overlapping allocations
// while cuBLASLt hands every lane its own handle, stream and workspace.
//
// So the remaining question is narrow: is there a promoted linear whose INPUT
// is clean and whose OUTPUT is NaN? If yes, the corruption is born inside one
// GEMM with good weights, a good scale and a good activation, and the fault is
// below this code. If the first bad layer already had a NaN input, the birth is
// upstream of the linears and the search moves to the blocks between them.
//
// ARMED ONLY AROUND A RETRY. Each check is a host sync per layer -- ~630 of
// them -- so this is far too slow for steady state and costs nothing when off.
struct NanTrace {
    std::atomic<bool> armed{false};
    std::atomic<int>  layers_seen{0};        // also the next execution index
    // Execution order -> the LinearImpl that ran there. Plain vector: this is
    // thread_local, so only the owning lane touches it.
    std::vector<const void*> order;
    // int32 CUDA scalar, seeded high; the flag kernel atomicMin's the lowest
    // NaN-producing execution index into it. Read once, at a failure.
    at::Tensor first_bad_dev;
    // Lowest execution index whose INPUT was already NaN. Compared with
    // first_bad_dev: equal means the corruption arrived at that linear rather
    // than being produced by it.
    at::Tensor first_bad_in_dev;
    // [0] = inf elements clamped this forward, [1] = lowest block slot that had
    // any. Makes the fp16 saturation a POSITIVE observation instead of an
    // absence of NaN, which is all a clean run would otherwise show.
    at::Tensor sat_count_dev;
    // Four independent flags around the attention product: [0]=q [1]=k [2]=v
    // [3]=SDPA output. No ordering, just "was this tensor non-finite", so the
    // report can say which one went bad FIRST without relying on inference from
    // which promoted linear happened to be flagged.
    at::Tensor attn_bad_dev;
    // THE ACTIVATION SCALE ITSELF, at every promoted-linear GEMM.
    //
    // _scaled_mm(x_fp8, w_fp8.t(), x_scale, weight_scale) has four inputs and
    // three of them were already covered: x_fp8 by the birthplace trace, and
    // both weight tensors by the WEIGHT SCAN. x_scale was not, and on the
    // CALIBRATING path it does not come from the epoch-guarded per-lane cache
    // that DEVICE SCALE SCAN inspects -- it comes from quantize_dynamic, which
    // writes it from its quantising launch into that call's own allocation.
    //
    // So "weights clean, input clean, scales intact, NaN out" was never the
    // contradiction it read as: the one operand that could carry the corruption
    // was the one nothing looked at. [0] = non-finite x_scale count, [1] =
    // non-finite weight_scale count. Device-side, no sync.
    at::Tensor scale_bad_dev;
    // BLOCK flags live in their OWN tensor, apart from the linear flags.
    //
    // Both used to atomicMin into first_bad_dev, with block indices negative
    // (kBlockIdxBase) and linear indices positive -- so a block flag won every
    // time, regardless of execution order, and the linear that actually
    // produced the value was ERASED. Two of the three origins in the 636-
    // generation run were lost that way: the report could only say "non-finite
    // seen at the output of input_block N" while the linear trace, which had
    // the answer, had already been overwritten. Separate tensors, both
    // reported.
    at::Tensor first_block_dev;
    // WHAT EACH GEMM ACTUALLY MULTIPLIED BY, and how big its output got.
    //
    // "Both scales finite" is not "both scales correct", and the failing GEMM
    // is arithmetically impossible without a wrong operand: a finite fp8 input
    // (|x| <= 448 by construction), finite fp8 weights (same), and finite
    // scales cannot overflow fp16 unless a scale is orders of magnitude larger
    // than it should be. A scan taken AFTER the forward re-reads the tensors
    // and sees whatever they hold then -- it cannot see a transiently wrong
    // value the GEMM consumed. These record, on device, at the GEMM:
    //   gemm_scale_dev[2*idx]   = the x_scale that GEMM used
    //   gemm_scale_dev[2*idx+1] = the weight_scale that GEMM used
    //   gemm_amax_dev[idx]      = largest FINITE |output| (ordered int bits)
    // Indexed by execution order, so the report can print the failing layer
    // beside its neighbours and beside the run of normal layers.
    at::Tensor gemm_scale_dev, gemm_amax_dev;
    // THE fp8 OPERANDS' OWN MAGNITUDES, per promoted GEMM.
    //
    // Splits the one question left after the hard bound was violated. e4m3 is
    // bounded by 448 by construction, so:
    //   |x_fp8| > 448 or |w_fp8| > 448  -> an OPERAND buffer was written into;
    //   both <= 448 while |out| exceeds K*448^2*sx*sw -> the OUTPUT buffer was
    //   written into after the GEMM produced it.
    // Different bugs, different suspects. [2*idx] = x, [2*idx+1] = weight.
    at::Tensor op_amax_dev;
    // How many elements of each GEMM's output still hold the poison sentinel,
    // i.e. bytes the kernel never wrote. Non-zero is proof the GEMM did not
    // produce its output, which is a different fault from producing a wrong one.
    at::Tensor unwritten_dev;
    // Ten slots inside BasicTransformerBlock::forward, in execution order:
    // 0 input, 1 norm1, 2 attn1-out, 3 resid1, 4 norm2, 5 attn2-out,
    // 6 resid2, 7 norm3, 8 ff-out, 9 resid3. Counts non-finite so the census
    // names the exact op that first goes bad, not the one that notices.
    at::Tensor block_op_dev;
    // ORDERED first-bad-op, the way the linear trace works. Counting was wrong:
    // the census accumulates over all ~70 transformer blocks in a forward, so
    // once the NaN appears at block N every later block has a bad input and
    // every slot lights up. atomicMin over (block_seq * 16 + op) names the
    // EARLIEST (block, op) pair instead.
    at::Tensor first_op_dev;
    // [0]=max|q| [1]=max|k| [2]=max|v| [3]=max|SDPA out|, largest finite
    // magnitudes seen this forward.
    at::Tensor attn_mag_dev;
    std::atomic<int> block_seq{0};   // transformer blocks entered this forward

    void note_order(int idx, const void* who) {
        if (idx >= 0 && static_cast<std::size_t>(idx) < order.size()) order[idx] = who;
    }
    void reset(std::size_t cap) {
        layers_seen.store(0, std::memory_order_relaxed);
        order.assign(cap, nullptr);
    }
};
NanTrace& nan_trace();

// Device-side non-finite flagging: no host sync, one kernel. See nan_first_kernel.
// `first_bad` is an int32 CUDA scalar the caller seeds high; this atomicMin's
// `idx` into it when `t` contains NaN or infinity (fp16, bf16, fp32 or e4m3).
void nan_flag_first(const at::Tensor& t, int idx, at::Tensor& first_bad);

// Count INF elements in `t` (not NaN -- clamp bounds inf only) into a 2-int
// CUDA counter: [0] total, [1] lowest slot. No host sync.
void count_nonfinite(const at::Tensor& t, at::Tensor& counter, int slot);

// Largest FINITE |x| into out[slot], as a float bit-pattern under atomicMax.
// Answers "were the inputs merely finite, or enormous" -- the difference
// between a magnitude problem and a kernel problem.
void amax_into(const at::Tensor& t, at::Tensor& out, int slot);

// Largest |value| in an e4m3 tensor, NaN bytes skipped. e4m3 is bounded by 448
// by construction, so a reading above that proves the bytes are not a valid
// quantised operand -- which is what separates "something corrupted the GEMM's
// INPUT" from "something corrupted its OUTPUT after it was written".
void amax_fp8_into(const at::Tensor& t, at::Tensor& out, int slot);

// Fill an fp16 tensor with a sentinel, and count how many elements still hold
// it. Together they answer whether a GEMM WROTE its output at all -- the one
// question that separates "cuBLASLt computed the wrong number" from "cuBLASLt
// computed no number and the buffer is whatever was there before".
void poison_fp16(at::Tensor& t);
void count_poison_fp16(const at::Tensor& t, at::Tensor& out, int slot);

// Copy the two scale scalars a GEMM is about to use into out[2*idx],
// out[2*idx+1]. Device-side, no sync: this has to record what the GEMM
// CONSUMED, which a host read after the fact cannot recover.
void record_gemm_scales(const at::Tensor& x_scale, const at::Tensor& w_scale,
                        int idx, at::Tensor& out);

// THE TRACE'S MASTER GATE, set once at startup from the INI.
//
// Every per-layer probe already sits behind NanTrace::armed, so refusing to arm
// is what turns the whole instrument off -- the code stays, it just does not
// run. nan_trace_amax_on() is the separate, more expensive half (a third
// whole-tensor reduction per promoted linear) and implies the master gate.
void set_nan_trace(bool on, bool amax) noexcept;
[[nodiscard]] bool nan_trace_on() noexcept;
[[nodiscard]] bool nan_trace_amax_on() noexcept;

}  // namespace foxburrow::fp8
