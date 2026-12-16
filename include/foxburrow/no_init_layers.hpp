#pragma once
#include "foxburrow/meta_operator_plan.hpp"
#include "foxburrow/plan_access.hpp"
#include "foxburrow/group_norm_nhwc.hpp"
#include "foxburrow/kernel_tuning.hpp"
#include "foxburrow/train_adapter.hpp"
#include "foxburrow/train_autograd.hpp"

// foxburrow::nn::{Linear, Conv2d, LayerNorm, GroupNorm, Embedding}
//
// Drop-in replacements for libtorch's stock layers, with one critical
// difference: parameter random init is SKIPPED. Construction is essentially
// free (just registers torch::empty(...) tensors).
//
// Why not subclass torch::nn::LinearImpl etc.?
//   The stock impls' ctors call their OWN reset() with explicit class
//   qualification (e.g. `LinearImpl::reset()`), which defeats virtual dispatch
//   during construction — a subclass override never fires.
//
// Solution: inherit from Cloneable<Derived> directly. Cloneable's reset() is
// pure virtual but never called by the base ctor, so we have full control.
// Our ctor explicitly calls Derived::reset() which registers parameters as
// torch::empty(...) tensors WITHOUT calling kaiming_uniform_ / ones_ / etc.
//
// Memory: torch::empty on CPU uses lazy mmap for large allocations. Since we
// never touch the memory (no init fill), the OS never backs the pages with
// physical RAM. A "constructed-but-not-loaded" SDXL UNet costs ~0 RAM, not
// ~5 GB. After construction, SdxlComponentOwner swaps each param's storage to
// GPU via set_data(), then the safetensors loader writes real weights there.

#include "foxburrow/cuda_arena.hpp"   // fb::current_lane / kMaxLanes
#include "foxburrow/shape_module_construction.hpp"

#include <array>
#include <mutex>
#include <set>
#include <utility>
#include "foxburrow/fp8_native.hpp"
#include "foxburrow/fp8_quant.hpp"
#include "foxburrow/sdxl_fp8_gemm.hpp"
#include "foxburrow/int8_convrot.hpp"
#include "foxburrow/nvfp4_native.hpp"

#include <atomic>
#include <cmath>
#include <torch/torch.h>

#include <functional>

#include <cstdint>
#include <vector>

namespace foxburrow::nn {

// fp8 GEMM ACCUMULATION MODE.
//
// use_fast_accum=false selects cuBLASLt's higher-precision fp8 accumulation,
// which is a DIFFERENT kernel family from the fast path. The residual SDXL NaN
// is now bracketed to exactly this call: it needs fp8 AND more than one lane on
// the card, both measured at matched sample sizes on one build —
//
//     fp8 ON,  3 lanes   192 generations   14 retries
//     fp8 OFF, 3 lanes   193 generations    0 retries
//     fp8 ON,  1 lane    214 generations    0 retries
//
// with weights, activation scales, inputs, pins, calibration state, the arena's
// deferred-free discipline and the cuBLASLt handle/workspace all eliminated by
// direct measurement. What is left is the GEMM itself under concurrent streams,
// The accumulation mode was tested against that bracket and is NOT the cause:
// fast_accum=true gave 12 retries in 122 generations against 14 in 192 with it
// off — no improvement, and it costs accuracy. Left false.
inline constexpr bool kFp8FastAccum = false;

// A real std::atomic that a torch::nn::Cloneable can hold as a member.
//
// WHY THIS EXISTS. These modules are SHARED per-card copies: under
// parallel_stages > 1 two lanes forward one object concurrently, so the fp8
// calibration state (the running activation max, the calibrating flag, the forward
// counter) genuinely needs atomic access. But torch::nn::Cloneable<Impl> clones by
// calling Impl's COPY CONSTRUCTOR, and std::atomic is neither copy-constructible nor
// copy-assignable, so a plain std::atomic member makes the module uncloneable and
// fails to compile.
//
// The previous answer here was std::atomic_ref over plain members. That buys atomic
// ACCESS but not an atomic OBJECT, and the difference is exactly the case Cloneable
// creates: the implicitly-generated copy constructor reads the plain member
// NON-atomically, so cloning a module while a peer lane is mid-forward is a data
// race on that byte — undefined behaviour, not a benign stale read. Nothing in the
// tree clones a LinearImpl today, which is precisely the kind of property that stops
// being true without anyone noticing, and the compiler cannot warn about it.
//
// Holding a genuine std::atomic and routing the copy operations through
// load()/store() fixes both halves at once: every access is atomic, and the copy is
// a DEFINED atomic read rather than a race. Copies come out independent, which is
// what a cloned module wants — it calibrates for itself rather than sharing a peer's
// counter.
//
// Relaxed ordering throughout, for the reason the fp8 members always used it: these
// guard no other memory, they ARE the value, and a lost calibration sample only
// means a slightly smaller recorded max.
template <class T>
class CopyableAtomic {
public:
    CopyableAtomic() noexcept = default;
    explicit CopyableAtomic(T v) noexcept : v_(v) {}
    CopyableAtomic(const CopyableAtomic& o) noexcept
        : v_(o.v_.load(std::memory_order_relaxed)) {}
    CopyableAtomic& operator=(const CopyableAtomic& o) noexcept {
        if (this != &o) v_.store(o.v_.load(std::memory_order_relaxed),
                                 std::memory_order_relaxed);
        return *this;
    }

    T    load()  const noexcept { return v_.load(std::memory_order_relaxed); }
    void store(T v)    noexcept { v_.store(v, std::memory_order_relaxed); }
    T    fetch_add(T d) noexcept { return v_.fetch_add(d, std::memory_order_relaxed); }
    // The freeze gate (round-6): exactly one lane may win the calibrating ->
    // frozen transition, so the per-load "pending" callback fires once.
    T    exchange(T v) noexcept { return v_.exchange(v, std::memory_order_relaxed); }

    // Assignment from / conversion to T, exactly as std::atomic offers them, so this
    // stays a drop-in for the plain member it replaces and existing direct reads and
    // writes at call sites (qwen25_vl's loader, for one) keep compiling AND become
    // atomic rather than needing to be rewritten into setter calls they might be
    // forgotten in. Note operator=(T) returns T, not a reference: handing back a
    // reference to the atomic would invite a caller to read it non-atomically, which
    // is the whole failure this type exists to remove.
    T operator=(T v) noexcept { store(v); return v; }
    operator T() const noexcept { return load(); }

    // CAS-max — the one compound operation the calibration path needs, and the
    // reason these members cannot simply be plain values: two lanes both
    // read-compare-write the running maximum.
    void store_max(T v) noexcept {
        T cur = v_.load(std::memory_order_relaxed);
        while (v > cur && !v_.compare_exchange_weak(cur, v, std::memory_order_relaxed)) {}
    }

private:
    std::atomic<T> v_{};
};

// ---------- Linear ----------
//
// Forward picks one of two paths at run time based on `weight`'s dtype:
//
//   • BF16 / FP32 weight                → at::linear (cuBLAS bf16/fp32 GEMM)
//   • Float8_E4M3 weight + weight_scale → at::_scaled_mm via foxburrow::fp8
//
// `weight_scale` is registered as a buffer (not a parameter) so it
// participates in named_buffers() iteration during streamed weight
// load but does NOT touch named_parameters() — the eager safetensors
// loader writes weights via named_parameters(), and we don't want it
// trying to materialise a scale tensor as if it were a weight.
//
// The buffer is created with an UNDEFINED tensor (`{}`) so it stays
// invisible / no-op for the bf16 path. The streaming loader fills it
// when it sees a `<name>.weight_scale` entry in the safetensors file.
struct LinearImpl : torch::nn::Cloneable<LinearImpl> {
    LinearImpl(int64_t in_features, int64_t out_features, bool with_bias = true)
        : in_features_(in_features), out_features_(out_features), with_bias_(with_bias)
    {
        LinearImpl::reset();
    }

    void reset() override {
        weight = register_parameter(
            "weight", construction_empty({out_features_, in_features_}), /*requires_grad=*/false);
        if (with_bias_) {
            bias = register_parameter("bias", construction_empty({out_features_}), /*requires_grad=*/false);
        } else {
            bias = register_parameter("bias", {}, /*requires_grad=*/false);
        }
        // weight_fp8 and weight_scale are deliberately NOT registered
        // with the Module machinery. libtorch's Variable infrastructure
        // rejects set_data() that changes dtype to fp8 ("incompatible
        // tensor type"), so the streamed-fp8 weight cannot live inside
        // a registered Parameter/Buffer. The loader sets these via
        // dynamic_cast<LinearImpl*>(submodule) and reads them back
        // from forward(). named_parameters()/named_buffers() iteration
        // sees only the original bf16 weight slot, which keeps the
        // generic safetensors loader path unchanged.
    }

    // A single LoRA contribution (delta = scale * B @ A applied to the
    // weight, or equivalently at-output: scale * (x @ A.T) @ B.T).
    // Stored on the LinearImpl rather than baked into `weight` when the
    // module is in fp8 mode, because the fp8 path bypasses the bf16
    // `weight` Parameter — modifying it does nothing. The at-output
    // form is mathematically equivalent and adds only a tiny low-rank
    // matmul on top of the main GEMM.
    struct LoraRec {
        // Low-rank form (plain "lora"): delta = scale * (x @ A.T) @ B.T.
        torch::Tensor A;            // (r, in)   fp16/bf16/fp32
        torch::Tensor B;            // (out_full or row_size, r)
        // Full weight-delta form (loha / lokr / full|diff / glora): delta =
        // scale * (x @ D.T), D shape (out_full or row_size, in). Mutually
        // exclusive with A/B on a given record.
        torch::Tensor D;            // (out|row_size, in)
        // Additive bias delta (diff_b): out += scale * bias_delta. May be set
        // on a record with or without A/B/D.
        torch::Tensor bias_delta;   // (out_full or row_size)
        float scale = 1.0f;
        int row_offset = 0;         // 0 = full out; else slice along dim 0
        int row_size   = 0;         // 0 = full out; else this many rows
    };

    // STACKED-LORA COMPACTION. N full-output low-rank records cost 2N GEMMs
    // per forward (measured ~11% of a 3-stack LTX denoise); merging them into
    // ONE record — A's concatenated along rank, scales folded into B — makes
    // the existing fused path serve the whole stack with the same 2 GEMMs it
    // uses for a single LoRA. Math-identical: the deltas were summed into
    // `out` anyway, and a block-diagonal-free concat computes the same sum in
    // one accumulate. Row-sliced records, D-form records and bias deltas are
    // left as-is (bias deltas from merged records are re-emitted as bias-only
    // records so nothing is dropped). Call after ALL apply_lora() calls for a
    // stack; safe to call with 0 or 1 record (no-op).
    void compact_loras() {
        const auto mergeable = [](const LoraRec& l) {
            return l.row_size == 0 && l.A.defined() && l.B.defined()
                && !l.D.defined();
        };
        std::size_t n_merge = 0;
        for (const auto& l : loras) n_merge += mergeable(l) ? 1 : 0;
        if (n_merge < 2) return;   // nothing to merge; loras untouched

        std::vector<torch::Tensor> as, bs;
        std::vector<LoraRec> keep;
        for (auto& l : loras) {
            if (!mergeable(l)) { keep.push_back(std::move(l)); continue; }
            const auto adt = as.empty() ? l.A.scalar_type() : as[0].scalar_type();
            const auto bdt = bs.empty() ? l.B.scalar_type() : bs[0].scalar_type();
            as.push_back(l.A.to(adt));
            bs.push_back(at::mul(l.B.to(torch::kFloat32), l.scale).to(bdt));   // never mul_ the caller's B in place
            if (l.bias_delta.defined()) {
                LoraRec bias_only;
                bias_only.bias_delta = std::move(l.bias_delta);
                bias_only.scale      = l.scale;
                keep.push_back(std::move(bias_only));
            }
        }
        LoraRec cat;
        cat.A     = at::cat(as, 0).contiguous();   // [sum(r), in]
        cat.B     = at::cat(bs, 1).contiguous();   // [out, sum(r)]
        cat.scale = 1.0f;                          // folded into B above
        keep.insert(keep.begin(), std::move(cat));
        loras = std::move(keep);
    }

    // AWQ PRE-QUANT SCALE. Activation-aware quantisation moves per-input-channel
    // scale OUT of the weight and into the activation: the checkpoint stores
    // W' = W * s and expects x' = x / s, so the product is unchanged while the
    // weight's dynamic range is flattened enough to survive 4 bits.
    //
    // It is stored as the RECIPROCAL already (the reference multiplies), so this
    // multiplies too. Dropping it entirely still produces output — just output
    // computed with a systematically mis-scaled weight, which reads as a model
    // that "sort of works", which is the worst failure mode to debug.
    //
    // Deliberately NOT a registered parameter: same reason as weight_fp8 below.
    // Empty on every layer that does not carry one.
    torch::Tensor pre_quant_scale;   // [in_features]

    // Set by the H3 loaders for diagnostics; empty elsewhere.
    std::string debug_name;

    torch::Tensor forward(const torch::Tensor& input_raw) {
      try {
        return forward_impl(input_raw);
      } catch (const std::exception& e) {
        if (!debug_name.empty())
            throw std::runtime_error(debug_name + ": " + e.what());
        throw;
      }
    }

    torch::Tensor forward_impl(const torch::Tensor& input_raw) {
        if (input_raw.is_meta()) {
            auto* scope = MetaOperatorPlanningScope::current();
            TORCH_CHECK(scope, "linear metadata execution requires a native planning scope");
            const std::int64_t outputs = weight_fp4.defined() && fb::weight_bytes(weight_fp4) ? fb::weight_sizes(weight_fp4)[0]
                : (weight_fp8.defined() && fb::weight_bytes(weight_fp8) ? fb::weight_sizes(weight_fp8)[0] : out_features_);
            (void)scope;
            fb::count_work(fb::numel(input_raw) * (2 * outputs), 1);
        }
        const torch::Tensor input = pre_quant_scale.defined()
            ? input_raw * pre_quant_scale.to(input_raw.scalar_type())
            : input_raw;
        torch::Tensor out;
        if (w4a8_ && weight_w4.defined() && weight_w4.numel() > 0) {
            // (K from the scale grid: 4- and 6-bit rows differ in packed width, not in K)
            TORCH_CHECK(input.size(-1) == weight_w4_srel.size(1) * w4a8_group_,
                "grouped int8 linear wiring: input K=", input.size(-1),
                " vs qdata [", weight_w4.size(0), ",", weight_w4.size(1),
                "] (expects K=", weight_w4_srel.size(1) * w4a8_group_,
                "), s_rel [", weight_w4_srel.size(0), ",", weight_w4_srel.size(1),
                "], group=", w4a8_group_);
            // Expand the 4- or 6-bit codes -> int8 (transient), then the standard ConvRot W8A8
            // linear. The file's rotation convention matches int8_tensorwise, so
            // the activation-side Hadamard is identical.
            // (a W4Hold, below, has both steps done once for several forwards)
            const bool held = w4_expanded_.defined();
            auto w8 = held ? w4_expanded_
                : foxburrow::int8cr::dequant_grouped_to_int8(
                      weight_w4, weight_w4_srel, weight_w4_codebook, w4a8_group_);
            out = foxburrow::int8cr::int8_convrot_linear(
                input, w8, weight_w4_schannel, bias, int8_convrot_group_, /*weight_transposed=*/held);
        } else if (int8_convrot_ && weight_int8.defined() && weight_int8.numel() > 0) {
            // W8A8 with an online group-wise Hadamard on the activation. The
            // rotation is not optional: the stored weight was rotated offline, so
            // multiplying an unrotated activation against it computes a different
            // function. See int8_convrot.hpp.
            out = foxburrow::int8cr::int8_convrot_linear(
                input, weight_int8, weight_int8_scale, bias, int8_convrot_group_,
                /*weight_transposed=*/int8_weight_transposed_, int8_gemm_);
        } else if (nvfp4_w4a16_ && weight_fp4.defined() && weight_fp4.numel() > 0) {
            // Weight-only: 4-bit weights stay packed and resident, activations
            // stay bf16. See use_nvfp4_weight_only for why this and not the
            // tensor-core path.
            out = foxburrow::nvfp4::nvfp4_w4a16_linear(
                input, weight_fp4, weight_scale_plain,
                weight_scale_2_host_, bias);   // cached at adoption: .item() here was a device sync per layer per step
        } else if (nvfp4_gemm_ && weight_fp4.defined() && weight_fp4.numel() > 0) {
            // Native NVFP4 GEMM. Weights stay PACKED at 4 bits, so a 12B encoder
            // is ~6 GiB resident rather than the ~24 GiB it would be dequantised
            // to bf16 -- dequantising fp4 makes a model bigger than its fp8 copy,
            // not smaller, which is the whole reason this path exists.
            out = foxburrow::nvfp4::nvfp4_linear(input, weight_fp4, weight_scale_blocked,
                                                 weight_scale_2, bias);
        } else if (fp8_gemm_ && weight_fp8.defined() && weight_fp8.numel() > 0) {
            // Native fp8 E4M3 GEMM (Anima DiT large-M compute-bound path). See fp8_forward:
            // calibration gen records the per-layer activation scale, steady state uses a
            // frozen RAM scale + a single-pass bf16→fp8 cast (the win). Toggled by the loader.
            // Inside a training step: the same GEMM with a recorded backward and
            // without touching calibration (every pass of the step, also a
            // checkpointed block's first, so both compute the same values).
            out = !train::StageThreadAutograd::active() ? fp8_forward(input)
                : int8_ ? int8_forward_recorded(input) : fp8_forward_recorded(input);
        } else {
            // Streamed models keep weight_fp8 as STORAGE only — the BlockPrefetcher dequants
            // fp8→bf16 into `weight`, which at::linear reads (fp8_gemm_ stays false, no native
            // GEMM). Per-tensor native fp8 at B=1 loses on our cards; MXFP8 removed 2026-05-22.
            // A training step's plain low-rank adapter takes this frozen
            // layer with it, as one recorded operator (none on any inference
            // path, and never beside at-output LoRA factors).
            if (loras.empty())
                if (const auto* adapter = train::AdapterScope::find(this);
                    adapter && train::adapter_owns_base(*adapter, input))
                    return train::adapted_linear_recorded(*adapter, input, weight, bias);
            // Inside a kernel_tuning::Scope (the SDXL UNet) this is the measured
            // fastest kernel for the exact shape on this card model; elsewhere,
            // and for anything it cannot take, it is at::linear itself.
            out = kernel_tuning::linear(input, weight, bias);
        }
        // A GEGLU projection stored with its rows interleaved for the hand-written epilogue
        // (geglu_rows_interleaved_; fp8 or expanded from it) produced its columns in that
        // order: back to [value | gate] here, before any LoRA, adapter or caller sees them,
        // so everything below and above is exactly as for an uninterleaved projection.
        if (geglu_rows_interleaved_) out = deinterleave_geglu_(out);

        // At-output LoRA: each record adds `scale * (x @ A.T) @ B.T` to
        // the relevant rows of `out`. Mathematically identical to the
        // weight-baking form but works through the fp8 path because
        // the main GEMM's output is the bf16 tensor we already have.
        // Only fires when the loader chose at-output mode (the bf16
        // path bakes LoRAs into `weight` and leaves this empty).
        if (!loras.empty()) {
            for (const auto& l : loras) {
                // Full-width, matching-dtype low-rank updates accumulate into
                // the owned GEMM result without a full output-sized temporary.
                const int64_t nout = out.size(-1);
                bool fused = false;
                if (l.row_size == 0 && l.A.defined() && l.B.defined()
                    && !l.D.defined()
                    && out.is_contiguous() && input.is_contiguous()
                    && l.A.scalar_type() == input.scalar_type()
                    && l.B.scalar_type() == out.scalar_type()) {
                    auto out2 = out.view({-1, nout});
                    auto in2  = input.reshape({-1, input.size(-1)});
                    auto xa   = at::mm(in2, l.A.transpose(0, 1));        // [M, r]
                    out2.addmm_(xa, l.B.transpose(0, 1), /*beta=*/1.0,
                                /*alpha=*/static_cast<double>(l.scale));
                    fused = true;
                }

                // `fused` and not `continue`: a record may carry BOTH a low-rank
                // pair and a bias_delta, and the bias still has to be applied
                // below. Skipping the whole iteration would drop it; falling
                // through without this flag would add the low-rank delta twice.
                torch::Tensor delta;
                if (fused) {
                    // already accumulated into `out`
                } else if (l.A.defined() && l.B.defined()) {
                    // Low-rank: delta = (x @ A.T) @ B.T ⇒ (..., row_size)
                    delta = at::matmul(at::matmul(input, l.A.transpose(0, 1)),
                                       l.B.transpose(0, 1));
                } else if (l.D.defined()) {
                    // Full weight delta: delta = x @ D.T ⇒ (..., row_size)
                    delta = at::matmul(input, l.D.transpose(0, 1));
                }
                if (delta.defined()) {
                    if (delta.scalar_type() != out.scalar_type())
                        delta = delta.to(out.scalar_type());
                    // Scale rides add_'s alpha rather than a separate mul_ pass:
                    // one fewer full read+write of a layer-sized tensor.
                    if (l.row_size > 0) {
                        out.slice(-1, l.row_offset, l.row_offset + l.row_size)
                           .add_(delta, l.scale);
                    } else {
                        // Every linear path returns its own output storage;
                        // same-stream accumulation is ordered after its GEMM.
                        out.add_(delta, l.scale);
                    }
                }
                // Additive bias delta (broadcast over the leading dims).
                if (l.bias_delta.defined()) {
                    auto bd = l.bias_delta;
                    if (l.scale != 1.0f) bd = bd * l.scale;
                    if (bd.scalar_type() != out.scalar_type())
                        bd = bd.to(out.scalar_type());
                    if (l.row_size > 0)
                        out.slice(-1, l.row_offset, l.row_offset + l.row_size).add_(bd);
                    else
                        out.add_(bd);
                }
            }
        }
        // Training adapter for this step (none on every inference path). DoRA
        // reads the frozen weight; a promoted layer holds none dense, so it
        // gets the dequantised one for the length of the call.
        if (const auto* adapter = train::AdapterScope::find(this)) {
            const bool dense = weight.defined() && weight.dim() == 2 && weight.numel() > 0;
            // (An interleaved projection's weight and bias in [value | gate] order, as its
            // output now is: true_weight_fp32 reorders the rows itself.)
            const auto frozen = !adapter->magnitude.defined() ? weight
                : geglu_rows_interleaved_ || !dense ? true_weight_fp32() : weight;
            const auto ordered_bias = geglu_rows_interleaved_ && bias.defined() && bias.numel()
                ? deinterleave_geglu_(bias) : bias;
            out = train::apply_linear_adapter(*adapter, input, out, frozen, ordered_bias);
        }
        return out;
    }

    // Native fp8 (E4M3) GEMM. PER-TENSOR everywhere (Ada sm_89 has no rowwise _scaled_mm).
    //  • CALIBRATION gen (fp8_calibrating_): dynamic per-tensor scale (amax) drives a correct
    //    GEMM AND records the running MAX activation scale into act_scale_host_ (system RAM).
    //  • STEADY state: quantize with the FROZEN RAM scale in a single bf16→fp8 pass (no amax,
    //    no fp32 intermediate) — this is what makes fp8 a win instead of a loss. The scale's
    //    source of truth is act_scale_host_ (RAM, survives GPU eviction of this layer);
    //    the device-side scalar is rebuilt on the CURRENT stream each call (it used
    //    to be cached on the module, which two lanes raced — see act_scale_host_).
    torch::Tensor fp8_forward(const torch::Tensor& input) {
        const int64_t K = input.size(-1);
        auto sizes = input.sizes().vec();
        // OUTPUT DTYPE FOLLOWS THE CALLER. This used to hardcode bf16 both for the
        // working copy and for _scaled_mm's out_dtype, which is correct for every
        // family that reached this path first (Anima, LTX, H3, Gemma are all bf16) and
        // WRONG for SDXL, which runs fp16. The failure was not in the GEMM: it returned
        // a perfectly good bf16 tensor into an fp16 graph, and the next LayerNorm --
        // holding fp16 affine weights -- died in layer_norm_cuda asking for a Float
        // pointer off a Half tensor. Nothing in between type-checks, so a family whose
        // dtype differs from the one this was written against fails several ops later
        // with a message that names neither fp8 nor the layer.
        //
        // Half and BFloat16 are both passed through untouched; anything else (fp32
        // callers, tests) is served in bf16 as before.
        const auto in_dt  = input.scalar_type();
        const auto work_dt = (in_dt == torch::kHalf || in_dt == torch::kBFloat16)
                                 ? in_dt : torch::kBFloat16;
        auto x = (in_dt == work_dt ? input : input.to(work_dt)).reshape({-1, K});
        at::Tensor x_scale, x_fp8;
        quantize_act_(x, x_fp8, x_scale);

        // The birthplace trace used to sit here. It now lives in fp8_gemm_pre_,
        // which EVERY promoted linear passes through -- including attention's
        // shared-quantise path, which never calls this function and so was
        // invisible from here. Tracing in both places would double-count.
        return fp8_gemm_pre_(QuantAct{x_fp8, x_scale, sizes, work_dt}, /*count=*/false);
    }

    // The promoted linear inside a training step: the frozen fp8 base with a
    // recorded backward (LORA-TRAINING-TODO.md WP-14).
    //
    // Forward: the activation quantised with a per-call scale computed on the
    // device, then the fp8 GEMM generation runs. Never quantize_act_: its
    // calibration branch keeps a running maximum and a freeze counter on the
    // shared module, and a training step must leave both alone.
    //
    // Backward: the weight is frozen, so there is only the input's gradient,
    //     dX = (dY * r) W8 * s
    // with W8 the stored e4m3 weight read in the compute dtype (exact: every
    // e4m3 value is a bf16 and an fp16 value), s the weight scale and r the
    // per-output residual scale where there is one. The 16-bit copy of the
    // weight is step workspace for the length of one GEMM. Quantising the
    // activation is treated as the identity (straight through), as every
    // trainer on a quantised base does.
    torch::Tensor fp8_forward_recorded(const torch::Tensor& input) {
        const int64_t K = input.size(-1);
        const auto in_dt = input.scalar_type();
        const auto work_dt = (in_dt == torch::kHalf || in_dt == torch::kBFloat16)
                                 ? in_dt : torch::kBFloat16;
        const auto sizes = input.sizes().vec();
        const bool per_ch = weight_scale_res.defined() && weight_scale_res.numel() > 0;
        const auto w_scale_f32 = weight_scale.scalar_type() == at::kFloat
                                     ? weight_scale.reshape({1})
                                     : weight_scale.reshape({1}).to(torch::kFloat32);
        const auto detached = input.detach();
        return train::differentiable("frozen_fp8_linear", {input},
            [&]() -> std::vector<at::Tensor> {
                const auto x = (in_dt == work_dt ? detached : detached.to(work_dt)).reshape({-1, K});
                const auto q = foxburrow::fp8::quantize_dynamic(x);
                const bool has_bias = bias.defined() && bias.numel() > 0;
                std::optional<at::Tensor> bias_opt;
                if (has_bias && !per_ch) bias_opt = bias.scalar_type() == work_dt ? bias : bias.to(work_dt);
                auto sizes_out = q.x_fp8.sizes().vec();
                sizes_out.back() = weight_fp8.size(0);
                at::Tensor out2 = q.x_fp8.is_meta()
                    ? at::empty(sizes_out, q.x_fp8.options().dtype(work_dt))
                    : at::_scaled_mm(q.x_fp8, weight_fp8.t(), q.scale, w_scale_f32, bias_opt, std::nullopt,
                                     work_dt, /*use_fast_accum=*/kFp8FastAccum);
                if (per_ch) {
                    const auto r = (weight_scale_res.scalar_type() == work_dt
                                        ? weight_scale_res : weight_scale_res.to(work_dt)).reshape({1, -1});
                    if (has_bias) {
                        const auto b = (bias.scalar_type() == work_dt ? bias : bias.to(work_dt)).reshape({1, -1});
                        out2 = at::addcmul(b, out2, r);
                    } else {
                        out2 = out2.mul_(r);
                    }
                }
                auto shape = sizes;
                shape.back() = weight_fp8.size(0);
                return {out2.reshape(shape)};
            },
            [this, sizes, in_dt, work_dt, per_ch, w_scale_f32](const std::vector<at::Tensor>&) -> train::Backward {
                return [this, sizes, in_dt, work_dt, per_ch, w_scale_f32](const std::vector<at::Tensor>& grads)
                           -> std::vector<at::Tensor> {
                    auto upstream = grads.at(0).reshape({-1, weight_fp8.size(0)});
                    if (upstream.scalar_type() != work_dt) upstream = upstream.to(work_dt);
                    if (per_ch)
                        upstream = upstream * (weight_scale_res.scalar_type() == work_dt
                            ? weight_scale_res : weight_scale_res.to(work_dt)).reshape({1, -1});
                    auto gradient = at::mm(upstream, foxburrow::fp8::decode_e4m3(weight_fp8, work_dt));
                    foxburrow::fp8::scale_inplace(gradient, w_scale_f32);
                    if (train::take_kernel_check(gradient)) {
                        // [training] kernel_check: against the dequantised weight in fp32.
                        // (true_weight_fp32 has [value | gate] rows; this gradient is of the
                        // GEMM's own output, interleaved when the rows are: put it in the
                        // same order.)
                        auto incoming = grads.at(0).reshape({-1, weight_fp8.size(0)}).to(torch::kFloat32);
                        if (geglu_rows_interleaved_) incoming = deinterleave_geglu_(incoming);
                        const auto reference = at::mm(incoming, true_weight_fp32());
                        const double peak = reference.abs().max().item<float>();
                        const double error = (gradient.to(torch::kFloat32) - reference).abs().max().item<float>();
                        spdlog::info("[train-kernel-check] frozen fp8 linear d/dx shape={} max_abs_diff={:.3e} "
                                     "reference_max={:.3e}", c10::str(gradient.sizes()), error, peak);
                    }
                    gradient = gradient.reshape(sizes);
                    return {in_dt == work_dt ? gradient : gradient.to(in_dt)};
                };
            }).at(0);
    }

    // fp8_forward_recorded for an s8 layer ([sdxl] linear_int8): the forward is inference's
    // (s8 rows, the s8 GEMM; no calibration on an s8 layer), the backward
    //     dX = dY (W8 * s)
    // with s the per-row weight scale, the dequantised weight step workspace for the length
    // of one GEMM. Straight through the activation quantise, as above.
    torch::Tensor int8_forward_recorded(const torch::Tensor& input) {
        const int64_t K = input.size(-1);
        const auto in_dt = input.scalar_type();
        const auto work_dt = (in_dt == torch::kHalf || in_dt == torch::kBFloat16) ? in_dt : torch::kBFloat16;
        const auto sizes = input.sizes().vec();
        const auto detached = input.detach();
        return train::differentiable("frozen_s8_linear", {input},
            [&]() -> std::vector<at::Tensor> {
                const auto x = (in_dt == work_dt ? detached : detached.to(work_dt)).reshape({-1, K});
                QuantAct q;
                q.sizes = sizes;
                q.work_dt = work_dt;
                quantize_act_(x, q.x_fp8, q.x_scale);
                return {int8_gemm_pre_(q, torch::Tensor{}, /*geglu=*/false, nullptr)};
            },
            [this, sizes, in_dt, work_dt](const std::vector<at::Tensor>&) -> train::Backward {
                return [this, sizes, in_dt, work_dt](const std::vector<at::Tensor>& grads) -> std::vector<at::Tensor> {
                    auto upstream = grads.at(0).reshape({-1, weight_fp8.size(0)});
                    if (upstream.scalar_type() != work_dt) upstream = upstream.to(work_dt);
                    auto gradient = at::mm(upstream, int8_dense_weight(work_dt));
                    if (train::take_kernel_check(gradient)) {
                        // [training] kernel_check: against the dequantised weight in fp32 (in
                        // [value | gate] order, as fp8_forward_recorded's).
                        auto incoming = grads.at(0).reshape({-1, weight_fp8.size(0)}).to(torch::kFloat32);
                        if (geglu_rows_interleaved_) incoming = deinterleave_geglu_(incoming);
                        const auto reference = at::mm(incoming, true_weight_fp32());
                        const double peak = reference.abs().max().item<float>();
                        const double error = (gradient.to(torch::kFloat32) - reference).abs().max().item<float>();
                        spdlog::info("[train-kernel-check] frozen s8 linear d/dx shape={} max_abs_diff={:.3e} "
                                     "reference_max={:.3e}", c10::str(gradient.sizes()), error, peak);
                    }
                    gradient = gradient.reshape(sizes);
                    return {in_dt == work_dt ? gradient : gradient.to(in_dt)};
                };
            }).at(0);
    }

    // A quantised activation, detached from the layer that produced it, so ONE quantise
    // can feed SEVERAL linears.
    //
    // WHY THIS IS SEPARABLE AT ALL. The scale is only ever used to undo itself:
    //     out = x_scale * w_scale * (x_fp8 @ w_fp8)
    // so ANY scale is exact as long as the same value quantises the activation and
    // rescales the GEMM. It does not have to be the scale this particular layer
    // calibrated -- that only decides how well the range is used, not correctness.
    // Which is what makes sharing safe.
    struct QuantAct {
        at::Tensor x_fp8;               // (M,K) Float8_e4m3fn
        at::Tensor x_scale;             // (1,) fp32
        std::vector<int64_t> sizes;     // caller's original shape
        c10::ScalarType work_dt = torch::kBFloat16;
        bool defined() const { return x_fp8.defined() && x_fp8.numel() > 0; }
    };

    // True when this layer can consume a QuantAct (native fp8 GEMM live).
    bool fp8_ready() const {
        return fp8_gemm_ && weight_fp8.defined() && weight_fp8.numel() > 0;
    }

    // Quantise an activation with THIS layer's scale policy, for reuse across peers.
    QuantAct fp8_prequantize(const torch::Tensor& input) {
        const int64_t K = input.size(-1);
        auto sizes = input.sizes().vec();
        const auto in_dt = input.scalar_type();
        const auto work_dt = (in_dt == torch::kHalf || in_dt == torch::kBFloat16)
                                 ? in_dt : torch::kBFloat16;
        auto x = (in_dt == work_dt ? input : input.to(work_dt)).reshape({-1, K});
        QuantAct q; q.sizes = sizes; q.work_dt = work_dt;
        quantize_act_(x, q.x_fp8, q.x_scale);
        return q;
    }

    // GEMM + epilogue against an activation someone else already quantised.
    torch::Tensor fp8_gemm_pre(const QuantAct& q) { return fp8_gemm_pre_(q, /*count=*/true); }

    // The promoted GEMM with its consumer folded in, for the SDXL transformer block:
    //   residual defined -- forward(input) + residual, the same bytes (the add is fp32,
    //                       rounded once to fp16, as ATen's add of two fp16 tensors);
    //   geglu            -- this is the GEGLU projection, its rows interleaved at
    //                       promotion (geglu_rows_interleaved_): value * gelu(gate) of its
    //                       two halves, [..., out/2], geglu_kernel's arithmetic.
    // With [sdxl] fp8_kernels = handwritten the hand-written kernels do it in the GEMM's
    // epilogue; otherwise, or for a call they do not cover, cuBLASLt runs the GEMM and the
    // residual / GEGLU follow as separate operations. Only on the plain promoted path:
    // fused_eligible() says when.
    bool fused_eligible() const {
        return fp8_gemm_ && weight_fp8.defined() && weight_fp8.numel() > 0 && loras.empty()
            && !train::AdapterScope::find(this) && !train::StageThreadAutograd::active()
            && !(weight_scale_res.defined() && weight_scale_res.numel() > 0);
    }
    // Whether forward_fused would quantise an input of `dtype` from a given |max|
    // (input_amax): the producer asks before computing one.
    bool takes_input_amax(c10::ScalarType dtype) const {
        return fused_eligible() && !int8_ && fp8_dynamic_.load() && (dtype == torch::kHalf || dtype == torch::kBFloat16);
    }
    // Whether this layer takes an activation its producer already quantised: e4m3 with a
    // dynamic per-tensor scale (fp8::layer_norm_dynamic), or -- an s8 layer, fp8_int8() --
    // s8 rows (fp8::layer_norm_rows_s8). The fused path, fp16.
    bool takes_quantized() const { return fused_eligible() && (int8_ || fp8_dynamic_.load()); }
    // forward_fused on such an activation (q.work_dt fp16): the GEMM and its epilogue only.
    torch::Tensor forward_quantized(const QuantAct& q, const torch::Tensor& residual, bool geglu,
                                    at::Tensor* geglu_amax = nullptr) {
        return fp8_gemm_pre_(q, /*count=*/true, residual, geglu, geglu_amax);
    }
    // geglu_amax (with geglu): receives the output's |max| when the GEGLU epilogue computed
    // it, else stays undefined. input_amax: the input's |max| when its producer had it (a
    // GEGLU projection's geglu_amax): the dynamic quantise then skips its own max pass --
    // the same max, so the same scale and bytes.
    torch::Tensor forward_fused(const torch::Tensor& input, const torch::Tensor& residual, bool geglu,
                                at::Tensor* geglu_amax = nullptr, const at::Tensor& input_amax = {}) {
        if (!fused_eligible()) {
            // The ordinary forward (training step, LoRA or adapter, per-channel scales, an
            // unpromoted layer) -- which returns [value | gate] even for an interleaved
            // projection -- then the consumer as separate operations.
            auto out = forward(input);
            if (geglu) out = train::geglu_recorded(out, out.size(-1) / 2);
            return residual.defined() ? residual + out : out;
        }
        const int64_t K = input.size(-1);
        const auto in_dt = input.scalar_type();
        const auto work_dt = (in_dt == torch::kHalf || in_dt == torch::kBFloat16) ? in_dt : torch::kBFloat16;
        auto x = (in_dt == work_dt ? input : input.to(work_dt)).reshape({-1, K});
        QuantAct q;
        q.sizes = input.sizes().vec();
        q.work_dt = work_dt;
        if (input_amax.defined() && !int8_ && fp8_dynamic_.load() && in_dt == work_dt) {
            auto known = foxburrow::fp8::quantize_with_amax(x, input_amax);
            q.x_fp8 = known.x_fp8;
            q.x_scale = known.scale;
        } else {
            quantize_act_(x, q.x_fp8, q.x_scale);
        }
        return fp8_gemm_pre_(q, /*count=*/false, residual, geglu, geglu_amax);
    }
    // An interleaved projection's [.., 2W] (value/gate groups of kGegluGroup along the last
    // dimension) back to [value | gate].
    static torch::Tensor deinterleave_geglu_(const torch::Tensor& h) {
        const int64_t width = h.size(-1) / 2, groups = width / sdxl_fp8::kGegluGroup;
        auto sizes = h.sizes().vec();
        return h.reshape({-1, groups, 2, sdxl_fp8::kGegluGroup}).transpose(1, 2).reshape(sizes);
    }
    // ... and its GEGLU, as GEGLUImpl computes it for an uninterleaved projection.
    static torch::Tensor geglu_of_interleaved_(const torch::Tensor& h) {
        return train::geglu_recorded(deinterleave_geglu_(h), h.size(-1) / 2);
    }
    // Set by the SDXL UNet's shape pass when its promoted master carries the GEGLU
    // projection's rows interleaved (sdxl_fp8::interleave_geglu_rows).
    void set_geglu_rows_interleaved(bool interleaved) { geglu_rows_interleaved_ = interleaved; }
    bool geglu_rows_interleaved() const { return geglu_rows_interleaved_; }

    // count=false is the path fp8_forward takes: quantize_act_ has ALREADY advanced this
    // layer's calibration for the call, and counting again here made every forward
    // increment twice (the guard test caught it as 512 observed against 256 expected).
    // ---- s8 ([sdxl] linear_int8): the promoted master holds this linear as s8 [N, K]
    // `weight_int8` with one fp32 scale per row ([N] `weight_scale`); its input is quantised
    // per token (fp8::quantize_rows_s8 / layer_norm_rows_s8) and the GEMM sums exactly in
    // s32 (sdxl_fp8::gemm). No calibration: the scales are the activation's own.
    void prepare_int8_shell() {
        if (fp8_gemm_) return;
        const int64_t N = out_features_, K = in_features_;
        if (!fp8_registered_) {
            weight_fp8   = register_buffer("weight_int8",  construction_empty({N, K}, torch::TensorOptions().dtype(torch::kChar)));
            weight_scale = register_buffer("weight_scale", construction_empty({N}, torch::TensorOptions().dtype(torch::kFloat32)));
            fp8_registered_ = true;
        }
        bind_inference_tensor(weight, construction_empty({0}, weight.options()));
        fp8_gemm_ = true;
        int8_ = true;
        set_calibrating_(false);
    }
    bool fp8_int8() const { return int8_; }
    // The s8 weight as a dense one of `dtype` (rows in stored order).
    // One weight-sized tensor of `dtype`: the s8 values (exact in fp16, bf16 and fp32) times
    // the fp32 row scale in place -- ATen computes an in-place product in fp32 and rounds it
    // once to `dtype`, the bytes of the fp32 product cast (on CUDA without an fp32 copy; on
    // CPU TensorIterator stages one).
    torch::Tensor int8_dense_weight(c10::ScalarType dtype) const {
        return weight_fp8.to(dtype).mul_(weight_scale.reshape({-1, 1}));
    }
    // The s8 GEMM and its epilogue (sdxl_fp8::gemm on kChar operands). It writes fp16: a
    // graph of another dtype (q.work_dt) runs dense on the dequantised operands instead --
    // on meta tensors too, so the plan declares what that path allocates.
    torch::Tensor int8_gemm_pre_(const QuantAct& q, const torch::Tensor& residual, bool geglu,
                                 at::Tensor* geglu_amax) {
        if (geglu && !geglu_rows_interleaved_)
            throw std::logic_error("fused GEGLU asked of a projection whose rows are not interleaved");
        if (geglu && residual.defined())
            throw std::logic_error("s8 linear: a GEGLU projection takes no residual");
        const int64_t N = weight_fp8.size(0);
        auto sizes = q.sizes;
        sizes.back() = geglu ? N / 2 : N;
        const bool has_bias = bias.defined() && bias.numel() > 0;
        const bool meta = q.x_fp8.is_meta();
        if (q.work_dt != torch::kHalf) {
            // (Correct and slow: the whole weight widened every call. SDXL runs fp16; say so
            // once if a graph of another dtype ever reaches an s8 layer.)
            if (!meta) {
                static std::once_flag told;
                std::call_once(told, [&] {
                    spdlog::warn("[sdxl] an s8 linear ([sdxl] linear_int8) was called with {} input (a "
                                 "graph or a training step): such calls run dense on its dequantised "
                                 "weight, every call", c10::toString(q.work_dt));
                });
            }
            const auto opts = q.x_fp8.options().dtype(q.work_dt);
            const auto x = (q.x_fp8.to(torch::kFloat32) * q.x_scale.reshape({-1, 1})).to(q.work_dt);
            // (On meta, stand-ins of the weight's and bias's shapes: the layer's own are real.)
            const auto w = meta ? at::empty({N, weight_fp8.size(1)}, opts) : int8_dense_weight(q.work_dt);
            const auto b = !has_bias ? torch::Tensor{} : meta ? at::empty({N}, opts) : bias.to(q.work_dt);
            auto full = q.sizes;
            full.back() = N;
            auto ret = at::linear(x, w, b).reshape(full);
            if (geglu) ret = geglu_of_interleaved_(ret);
            return residual.defined() ? residual + ret : ret;
        }
        auto out = at::empty({q.x_fp8.size(0), geglu ? N / 2 : N}, q.x_fp8.options().dtype(torch::kHalf));
        // The residual as the kernel reads it: contiguous fp16 and 16-byte aligned, staged
        // into one fresh tensor when it is not (the metadata replay declares that copy
        // always: the plan covers either).
        torch::Tensor r;
        if (residual.defined()) {
            r = residual.reshape({-1, N});
            if (r.is_meta() || r.scalar_type() != torch::kHalf || !r.is_contiguous() ||
                reinterpret_cast<std::uintptr_t>(r.const_data_ptr()) % 16) {
                auto staged = at::empty(r.sizes(), r.options().dtype(torch::kHalf));
                staged.copy_(r);
                r = std::move(staged);
            }
        }
        if (meta) {
            if (geglu && geglu_amax) *geglu_amax = at::empty({1}, q.x_fp8.options().dtype(torch::kFloat));
            return out.reshape(sizes);
        }
        const auto epilogue = geglu ? sdxl_fp8::Epilogue::Geglu
                            : residual.defined() ? sdxl_fp8::Epilogue::Residual : sdxl_fp8::Epilogue::Plain;
        const auto b = has_bias ? (bias.scalar_type() == torch::kHalf ? bias : bias.to(torch::kHalf)) : torch::Tensor{};
        // Every call an s8 layer makes is one the kernel takes: the selection admits only
        // shapes within its limits (sdxl_linear_int8_selected); the quantisers write fresh
        // CUDA operands on the layer's device, 16-byte aligned; the bias is an fp16
        // parameter (or converted to one), the residual staged above; and an s8 layer exists
        // only on a card with the 8-bit tensor cores (others expand it to dense at load).
        // What is left -- a CPU tensor, M past INT32_MAX -- is a caller's error.
        if (!sdxl_fp8::gemm(q.x_fp8, weight_fp8, q.x_scale, weight_scale, b, r, epilogue, out,
                            geglu ? geglu_amax : nullptr))
            throw std::logic_error("s8 linear: the s8 GEMM refused a call (" + c10::str(q.x_fp8.sizes()) + " x " +
                                   c10::str(weight_fp8.sizes()) + ")");
        return out.reshape(sizes);
    }

    torch::Tensor fp8_gemm_pre_(const QuantAct& q, bool count, const torch::Tensor& residual = {},
                                bool geglu = false, at::Tensor* geglu_amax = nullptr) {
        // (An activation's format must be its layer's: s8 rows for an s8 weight, e4m3 for e4m3.)
        if ((q.x_fp8.scalar_type() == torch::kChar) != int8_)
            throw std::logic_error("quantised activation and linear weight formats differ (s8 vs e4m3)");
        if (int8_) {
            auto ret = int8_gemm_pre_(q, residual, geglu, geglu_amax);
            // The NaN birthplace trace below, for an s8 layer: its place in the order, its
            // output (an s8 input holds no NaN), its scales and, gated, its output's |max|.
            // (The e4m3 operand decode and the scalar-scale record do not apply.)
            auto& tr = foxburrow::fp8::nan_trace();
            if (!q.x_fp8.is_meta() && tr.armed.load(std::memory_order_relaxed)) {
                const int idx = tr.layers_seen.fetch_add(1, std::memory_order_relaxed);
                tr.note_order(idx, static_cast<const void*>(this));
                foxburrow::fp8::nan_flag_first(ret, idx, tr.first_bad_dev);
                if (tr.scale_bad_dev.defined()) {
                    foxburrow::fp8::count_nonfinite(q.x_scale, tr.scale_bad_dev, 0);
                    foxburrow::fp8::count_nonfinite(weight_scale, tr.scale_bad_dev, 1);
                }
                if (tr.gemm_amax_dev.defined() && foxburrow::fp8::nan_trace_amax_on())
                    foxburrow::fp8::amax_into(ret, tr.gemm_amax_dev, idx);
            }
            return ret;
        }
        // CALIBRATION STILL HAS TO ADVANCE HERE.
        //
        // A layer reached through this entry point never runs quantize_act_, so it never
        // touched its own counter -- and with the shared-quantise path in attention that
        // is to_k and to_v on EVERY forward. They stayed in calibration forever: their
        // frozen scale was never established, and any calibration group waiting on the
        // whole set never completed, so nothing was ever persisted.
        //
        // The scale they should record is exactly the one they were handed, since that
        // is the scale their GEMM actually uses. Accumulating it here makes them
        // converge and freeze on the same schedule as the layer that did the quantising.
        if (count && load_calibrating_() && q.x_scale.defined()) {
            {
                auto& acc = act_scale_slot_();
                // STAGE EPOCH, same guard as x_scale_epoch_. Without it this
                // accumulator survives the transient band reset as a live-looking
                // handle over reissued bytes -- and it is WRITTEN here, so the
                // maximum_out below lands in whatever owns those bytes now.
                if (!acc.defined() || acc.device() != q.x_scale.device()
                    || !act_scale_epoch_fresh_()) {
                    acc = at::zeros({1}, q.x_scale.options());
                    act_scale_epoch_stamp_();
                }
                at::maximum_out(acc, acc, calib_observable_(q.x_scale));
            }
            if (!q.x_scale.is_meta() && calib_seen_.fetch_add(1) + 1 >= act_calib_forwards_) {
                freeze_act_scale_from_device_();
                if (load_act_scale_() > 0.0f) {
                    // ONE winner (round-6): two lanes crossing the shared
                    // counter together both reached here and double-fired
                    // the callback, driving the per-load pending count to 0
                    // early and skipping the calibration persist.
                    if (fp8_calibrating_.exchange(false) && on_calib_frozen_)
                        on_calib_frozen_();
                } else {
                    // No sane scale after the calibration window: DYNAMIC from
                    // here (as the other pre-path does), or this layer re-runs a
                    // blocking device->host sync on every forward forever.
                    fp8_dynamic_.store(true);
                    set_calibrating_(false);
                }
            }
        }
        const auto work_dt = q.work_dt;
        const bool per_ch = weight_scale_res.defined() && weight_scale_res.numel() > 0;
        const bool has_bias = bias.defined() && bias.numel() > 0;

        std::optional<at::Tensor> bias_opt;
        if (has_bias && !per_ch)
            bias_opt = bias.scalar_type() == work_dt ? bias : bias.to(work_dt);
        // HOISTED, and this is the tensor the GEMM actually receives.
        //
        // It was inlined as weight_scale.reshape({1}).to(kFloat32) in the call.
        // Two consequences worth naming. First, when weight_scale is NOT
        // already f32 -- which the disk-cache restore path allows, since it
        // registers whatever dtype the cache holds -- .to() ALLOCATES a
        // transient device tensor per GEMM, 630 per forward on the hot path,
        // and hands it to an async kernel. Second, a probe reading the raw
        // weight_scale is not reading what the GEMM read.
        //
        // That second one already cost a measurement: the operand recorder
        // required kFloat and silently recorded 0 for every layer, so the
        // w_scale column of the report was dead while looking like data.
        const auto w_scale_f32 = weight_scale.scalar_type() == at::kFloat
                                     ? weight_scale.reshape({1})
                                     : weight_scale.reshape({1}).to(torch::kFloat32);
        // DID THE GEMM ACTUALLY WRITE ITS OUTPUT?
        //
        // at::_scaled_mm allocates the result with at::empty, so if the kernel
        // does not run the tensor simply holds whatever was in that memory. That
        // fits the failing case exactly, and better than any arithmetic story:
        // the observed |out| exceeded the hard bound K*448^2*x_scale*w_scale by
        // 15.5x, which no valid fp8 operand pair can do; its largest FINITE
        // value sat just under 65504, which is what random bit patterns read as
        // fp16 look like; and a retry of the identical call succeeds.
        //
        // Under fp8_nan_trace_amax, allocate the output here, POISON it, and let
        // the GEMM write into it. Anything left holding the sentinel afterwards
        // is memory the kernel never touched -- which distinguishes "cuBLASLt
        // produced a wrong number" from "cuBLASLt produced no number at all",
        // and those have completely different fixes.
        //
        // 0x7E00 is an fp16 quiet NaN with a distinctive payload: it cannot be
        // confused with a computed value, and it is not the 0x7C00 an overflow
        // would produce.
        auto sizes_out = q.x_fp8.sizes().vec();
        sizes_out.back() = weight_fp8.size(0);
        at::Tensor out2;
        auto& tr_p = foxburrow::fp8::nan_trace();
        const bool poison = foxburrow::fp8::nan_trace_amax_on()
                            && tr_p.armed.load(std::memory_order_relaxed)
                            && work_dt == torch::kHalf;
        if (geglu && !geglu_rows_interleaved_)
            throw std::logic_error("fused GEGLU asked of a projection whose rows are not interleaved");
        // THE HAND-WRITTEN KERNELS: the same GEMM with the residual or GEGLU in its
        // epilogue (sdxl_fp8_gemm.hpp). Not under the NaN poison probe, per-channel
        // scales or a bf16 graph; a call they do not cover keeps cuBLASLt below.
        bool fused = false;
        if (sdxl_fp8::enabled() && !poison && !per_ch && work_dt == torch::kHalf && !q.x_fp8.is_meta()) {
            auto shape = sizes_out;
            if (geglu) shape.back() /= 2;
            auto candidate = at::empty(shape, q.x_fp8.options().dtype(torch::kHalf));
            const auto epilogue = geglu ? sdxl_fp8::Epilogue::Geglu
                                : residual.defined() ? sdxl_fp8::Epilogue::Residual : sdxl_fp8::Epilogue::Plain;
            const auto b = has_bias ? (bias.scalar_type() == torch::kHalf ? bias : bias.to(torch::kHalf))
                                    : torch::Tensor{};
            const auto r = residual.defined() ? residual.reshape({-1, weight_fp8.size(0)}) : torch::Tensor{};
            if (sdxl_fp8::gemm(q.x_fp8, weight_fp8, q.x_scale, w_scale_f32, b, r, epilogue, candidate,
                               geglu ? geglu_amax : nullptr)) {
                out2 = std::move(candidate);
                fused = true;
            }
        }
        if (fused) {
            // done in the epilogue
        } else if (q.x_fp8.is_meta()) {
            out2 = at::empty(sizes_out, q.x_fp8.options().dtype(work_dt));
            // (The real fused GEGLU allocates its |max| too: the plan declares it.)
            if (geglu && geglu_amax) *geglu_amax = at::empty({1}, q.x_fp8.options().dtype(torch::kFloat));
        } else if (poison) {
            out2 = at::empty(sizes_out, q.x_fp8.options().dtype(work_dt));
            foxburrow::fp8::poison_fp16(out2);
            at::_scaled_mm_out(out2, q.x_fp8, weight_fp8.t(), q.x_scale,
                               w_scale_f32, bias_opt, std::nullopt, work_dt,
                               /*use_fast_accum=*/kFp8FastAccum);
        } else {
            out2 = at::_scaled_mm(q.x_fp8, weight_fp8.t(), q.x_scale,
                                  w_scale_f32,
                                  bias_opt, std::nullopt, work_dt,
                                  /*use_fast_accum=*/kFp8FastAccum);
        }
        if (per_ch) {
            auto r = weight_scale_res.scalar_type() == work_dt
                         ? weight_scale_res.reshape({1, -1})
                         : weight_scale_res.to(work_dt).reshape({1, -1});   // (1,N)
            if (has_bias) {
                auto b = (bias.scalar_type() == work_dt ? bias : bias.to(work_dt))
                             .reshape({1, -1});
                out2 = at::addcmul(b, out2, r);                  // bias + out*r, one kernel
            } else {
                out2 = out2.mul_(r);
            }
        }
        auto sizes = q.sizes;
        sizes.back() = weight_fp8.size(0);
        if (fused && geglu) sizes.back() /= 2;
        auto ret = out2.reshape(sizes);
        if (!fused && geglu) ret = geglu_of_interleaved_(ret);
        if (!fused && residual.defined()) ret = residual + ret;

        // NaN BIRTHPLACE TRACE — see fp8_quant.hpp. It lives HERE, not in
        // fp8_forward, because fp8_forward is not the path attention takes.
        //
        // Self- and cross-attention share ONE quantise across to_q/to_k/to_v via
        // fp8_prequantize and then call this entry point directly, so a trace in
        // fp8_forward never sees them. Measured: a firing reported 210 promoted
        // linears out of 630 -- exactly the third that go the fp8_forward way.
        // The NaN is born in attention-bearing blocks, so the two thirds the
        // trace could not see were precisely the ones worth seeing.
        //
        // Off unless a retry armed it; thread_local, so only the arming lane's
        // own work is counted.
        // DEVICE-SIDE, EVERY FORWARD, NO SYNC. The sync-per-layer version could
        // only be armed on a retry, and retries usually succeed -- three
        // consecutive firings named nothing because the retry came back clean.
        // This flags the ORIGINAL forward, which is the one that fails.
        //
        // The order a layer is REACHED is what matters, not its name, so each
        // records the running per-lane counter and the lowest wins on device.
        auto& tr = foxburrow::fp8::nan_trace();
        if (!q.x_fp8.is_meta() && tr.armed.load(std::memory_order_relaxed)) {
            const int idx = tr.layers_seen.fetch_add(1, std::memory_order_relaxed);
            tr.note_order(idx, static_cast<const void*>(this));
            // INPUT as well as output. At execution #0 there is no earlier
            // promoted linear to compare against, so "everything before it was
            // finite" says nothing about the convs and ResBlocks upstream --
            // they are not promoted and this trace never sees them. Flagging the
            // quantised input is what distinguishes "this GEMM produced the NaN"
            // from "the NaN arrived here already".
            foxburrow::fp8::nan_flag_first(q.x_fp8, idx, tr.first_bad_in_dev);
            foxburrow::fp8::nan_flag_first(ret, idx, tr.first_bad_dev);
            // THE SCALES TOO — the operands nothing has ever checked. A GEMM
            // reported "CLEAN IN, NaN OUT" with every weight finite and the
            // quantised input finite; x_scale and weight_scale are the only
            // remaining inputs, and on the calibrating path x_scale comes from
            // quantize_dynamic's ring rather than the epoch-guarded per-lane
            // cache DEVICE SCALE SCAN looks at.
            if (tr.scale_bad_dev.defined()) {
                foxburrow::fp8::count_nonfinite(q.x_scale, tr.scale_bad_dev, 0);
                if (weight_scale.defined())
                    foxburrow::fp8::count_nonfinite(weight_scale, tr.scale_bad_dev, 1);
            }
            // WHAT THIS GEMM CONSUMED, and how big its output got. A finite
            // fp8 input and finite fp8 weights are both bounded by 448, so
            // an fp16 overflow here is arithmetically impossible unless a
            // SCALE was far larger than it should be -- and a scan taken
            // after the forward re-reads the tensor, not the value the GEMM
            // used. Recorded per execution index so the failing layer can be
            // read beside its neighbours.
            if (tr.gemm_scale_dev.defined())
                foxburrow::fp8::record_gemm_scales(q.x_scale, w_scale_f32, idx,
                                                   tr.gemm_scale_dev);
            // The per-layer amax of `ret` is the EXPENSIVE half -- a full
            // reduction over every promoted linear's output, on a path already
            // launch-bound at 47% mean GPU utilisation and already paying two
            // whole-tensor nan_flag_first reductions per linear. Kept, behind
            // its own INI gate (fp8_nan_trace_amax), because "how big did it
            // get on the way" is a real question when the birthplace has
            // already named the layer -- just not one worth charging real
            // traffic for by default.
            if (tr.gemm_amax_dev.defined() && foxburrow::fp8::nan_trace_amax_on())
                foxburrow::fp8::amax_into(ret, tr.gemm_amax_dev, idx);
            // The operands themselves, decoded. Cheap next to the output
            // reduction above, and it is what separates a corrupted INPUT from a
            // corrupted OUTPUT once the arithmetic bound has been violated.
            if (tr.op_amax_dev.defined() && foxburrow::fp8::nan_trace_amax_on()) {
                foxburrow::fp8::amax_fp8_into(q.x_fp8,    tr.op_amax_dev, 2 * idx);
                foxburrow::fp8::amax_fp8_into(weight_fp8, tr.op_amax_dev, 2 * idx + 1);
            }
            // Survivors of the sentinel = output bytes the GEMM never wrote.
            if (poison && tr.unwritten_dev.defined())
                foxburrow::fp8::count_poison_fp16(ret, tr.unwritten_dev, idx);
        }
        return ret;
    }



    // THE ACTIVATION QUANTISE, factored out so one call can serve several linears.
    //
    // Self-attention runs to_q/to_k/to_v against the SAME input and cross-attention runs
    // to_k/to_v against the same context, so the old shape -- quantise inside each
    // layer's forward -- produced two or three byte-identical fp8 tensors per attention
    // block, from separate kernel launches. On a launch-starved card (SDXL measured 47%
    // GPU utilisation against bf16's 65%) those duplicates are not free; see
    // CrossAttentionImpl::forward for the caller that now hoists them.
    void quantize_act_(const torch::Tensor& x, at::Tensor& x_fp8, at::Tensor& x_scale) {
        if (int8_) {
            // Per token, s8 (x is the [M, K] working copy). The kernel reads fp16; another
            // dtype takes the same rules in fp32 (its values may not fit fp16): the finite
            // values' row |max| / 127, half to even, an Inf saturating and a NaN 0 alone.
            if (x.scalar_type() == torch::kHalf) {
                auto q = foxburrow::fp8::quantize_rows_s8(x.contiguous());
                x_fp8 = q.x_fp8;
                x_scale = q.scale;
                return;
            }
            const auto f = x.to(torch::kFloat32);
            auto top = at::where(f.isfinite(), f.abs(), at::zeros_like(f)).amax(1, true);
            top = at::where(top.gt(0), top, at::ones_like(top));
            const auto k127 = at::full_like(top, 127.0f);
            const auto scaled = (f * (k127 / top)).clamp(-127, 127);
            x_fp8 = at::where(scaled.isnan(), at::zeros_like(scaled), scaled).round().to(torch::kChar);
            x_scale = (top / k127).reshape({-1});
            return;
        }
        if (fp8_dynamic_.load()) {
            // True per-call dynamic activation scaling, computed ENTIRELY on
            // device. Used by loaders that install an already-quantised weight
            // from a checkpoint (Gemma 3, LTX DiT) rather than quantising a
            // bf16 one at runtime: those never run the calibration pass, so
            // act_scale_host_ would stay 0 and _scaled_mm would multiply the
            // whole GEMM by zero — a silent all-zeros forward, not an error.
            //
            // No .item() anywhere, so this costs one amax reduction and no
            // host sync; it is also strictly more accurate than a frozen scale
            // because nothing ever clamps at 448.
            // NATIVE FUSED KERNEL — a device-side abs-max then a single quantise pass,
            // no temporaries and no host sync. See fp8_quant.hpp for what this replaced
            // and why an ATen chain here is not a small cost.
            auto q = foxburrow::fp8::quantize_dynamic(x);
            x_fp8   = q.x_fp8;
            x_scale = q.scale;
        } else if (load_calibrating_()) {
            // CALIBRATION WITHOUT A HOST SYNC.
            //
            // This used to do amax.item<float>() -- a blocking device->host read -- on
            // every forward until the layer left calibration. At 630 promoted linears
            // and a 64-forward bound that is ~40k stalls, and it showed: the first three
            // generations after a load measured 4509, 2652 and 2609 ms against a
            // steady-state 1568 ms. Quantisation work during generation, which is
            // exactly what must not happen.
            //
            // The scale never needed to be on the host to be USED: _scaled_mm takes
            // x_scale as a device tensor. It is only needed on the host to be PERSISTED
            // (Anima's RAM calibration store). So calibration now runs the same fused
            // device-side path as fp8_dynamic_ -- correct, unclamped, no sync -- and
            // accumulates the running max in a device buffer. finalize_fp8_calibration
            // does ONE read at the end of the generation instead of 64 per layer.
            auto qd = foxburrow::fp8::quantize_dynamic(x);
            x_fp8   = qd.x_fp8;
            x_scale = qd.scale;
            // Device-side running max: max(acc, this call's scale), no host round trip.
            {
                auto& acc = act_scale_slot_();
                // STAGE EPOCH — see the sibling site in fp8_gemm_pre_ and
                // act_scale_epoch_. A stale handle here is WRITTEN, not just
                // read, so it corrupts whoever owns the bytes now.
                if (!acc.defined() || acc.device() != x.device()
                    || !act_scale_epoch_fresh_()) {
                    acc = at::zeros({1}, x.options().dtype(torch::kFloat));
                    act_scale_epoch_stamp_();
                }
                at::maximum_out(acc, acc, calib_observable_(qd.scale));
            }
            // AUTO-FREEZE ON A FORWARD COUNT — never on the headroom value.
            //
            // The .item() above is a blocking host sync, so a layer that never leaves
            // calibration pays it per forward, per layer, forever. SDXL has no pipeline
            // hook to call finalize_fp8_calibration() (Anima does), so without a bound
            // here it would sit in this branch for the module's whole life and fp8 would
            // measure slower than bf16 for a reason that is not fp8.
            //
            // The bound is a COUNT, deliberately: an earlier version gated the freeze on
            // `act_headroom_ > 1.0f`, which tied "how long do we observe" to "how much do
            // we pad" -- two unrelated things. It also meant the documented A/B setting
            // headroom=1.0 silently reinstated the perpetual-calibration stall for SDXL.
            //
            // Counting forwards also keeps the running MAX meaningful. Freezing after a
            // single forward would have calibrated off one denoising step (and only the
            // cond half of it), where the old behaviour observed a whole generation.
            // kCalibForwards is sized to cover a normal schedule's steps x {cond,uncond}.
            if (!x.is_meta() && calib_seen_.fetch_add(1) + 1 >= act_calib_forwards_) {
                // MOVE THE OBSERVED MAX TO THE HOST *BEFORE* LEAVING CALIBRATION.
                //
                // Getting this wrong shipped noise. The steady-state branch reads
                // act_scale_host_ and multiplies the GEMM by it; when calibration
                // stopped writing that value (it accumulates on device now, to avoid a
                // per-forward sync) and nothing moved it across at the transition, the
                // frozen scale was 0. x_scale = 0 makes _scaled_mm return zeros from
                // every promoted linear, and a UNet whose attention and FFN all output
                // zero produces pure noise.
                //
                // It hid because it needs act_calib_forwards_ forwards to trigger --
                // ~4 generations at 20 steps -- and a three-generation test never
                // crosses it. SDXL also has no finalize_fp8_calibration() hook to catch
                // it later, unlike Anima.
                //
                // This is ONE sync per layer per load, at the transition, not the ~40k
                // per-forward syncs the device accumulator exists to remove.
                {
                    const float s = act_scale_observed_();
                    // FINITE, not merely positive. inf passes `> 0` and is
                    // precisely the value a raced accumulator produced; freezing
                    // on it gives x_scale = inf with x_fp8 = 0, i.e. 0 * inf =
                    // NaN out of every promoted GEMM.
                    if (sane_act_scale_(s)) record_act_scale_max_(s);
                }
                // Refuse to leave calibration with a scale that would zero the GEMM.
                // If the max never landed, stay dynamic rather than emit zeros: slower
                // is a tradeoff, silent noise is not.
                if (load_act_scale_() > 0.0f) {
                    // Tell whoever owns this layer's calibration group that it settled,
                    // so the group can persist the whole set once the last one lands.
                    // Fired exactly once BY CONSTRUCTION (round-6): the exchange is the
                    // gate. Two lanes crossing the shared counter together both reach
                    // this branch ("unreachable after calibrating_ goes false" was false
                    // under parallel_stages > 1); only the one that flips the flag fires.
                    if (fp8_calibrating_.exchange(false) && on_calib_frozen_)
                        on_calib_frozen_();
                }
                else                          fp8_dynamic_.store(true);
            }
        } else {
            // Built on the CURRENT stream every call, NOT cached on the module.
            //
            // This module is a SHARED per-card copy: with parallel_stages > 1
            // two lanes forward it concurrently on different streams. A cached
            // device tensor is written by whichever lane found it undefined and
            // read by the other with no ordering between their streams — the
            // peer can consume it before the fill kernel has run, and the
            // `defined() || device()` test is itself a data race on a plain
            // Tensor member. The same hazard s3_dit's RoPE tables and umT5's
            // bucket cache were re-keyed by stream to avoid.
            //
            // The cache bought nothing worth that: it is a 4-byte
            // caching-allocator allocation plus one fill launch, against a
            // millisecond-scale GEMM on the very next line.
            // HEADROOM IS APPLIED HERE, AT USE — not baked into act_scale_host_.
            //
            // The first version multiplied the stored scale once at freeze time. That
            // was wrong three ways and this placement fixes all of them: (1) the freeze
            // was a load-then-store against a value whose only other writer is a CAS
            // loop, so two lanes calibrating the same shared per-card module could lose
            // an update -- and the loser's smaller scale was then PERSISTED to Anima's
            // RAM store and reused for the daemon's life; (2) it forced the freeze to
            // happen at a specific moment, which is what pushed calibration down to a
            // single forward; (3) it meant the persisted scale carried the padding, so
            // reload paths had to know not to pad again. Applying it here leaves
            // act_scale_host_ as the pure observed maximum with exactly one writer,
            // makes the multiply idempotent by construction, and lets the headroom be
            // retuned without invalidating a cached calibration.
            // VALIDATE THE PRODUCT, NOT JUST THE STORED VALUE.
            //
            // sane_act_scale_ checks what gets FROZEN, but the headroom
            // multiply happens HERE, at use. Any stored scale above
            // FLT_MAX/act_headroom is finite going in and inf coming out, and
            // an inf x_scale with inv = 1/inf = 0 gives x_fp8 all zeros against
            // an inf scale: 0 * inf = NaN out of this GEMM. Guarding only the
            // stored value left exactly that gap open.
            float host_scale = load_act_scale_() * act_headroom_;
            // GUARD inv, NOT JUST host_scale. host_scale stays finite for a
            // denormal scale (8.83e-43 * 8 = 7.06e-42) while its reciprocal
            // overflows to inf, and inf is what reaches the quantise kernel.
            const float inv_probe = host_scale > 0.0f ? 1.0f / host_scale : 0.0f;
            if (!std::isfinite(host_scale) || host_scale <= 0.0f ||
                !std::isfinite(inv_probe) || inv_probe <= 0.0f) {
                // Unusable frozen scale: quantise dynamically for this call
                // rather than emit NaN or zeros. Slower and correct.
                auto qd = foxburrow::fp8::quantize_dynamic(x);
                x_fp8   = qd.x_fp8;
                x_scale = qd.scale;
                return;
            }
            // CACHED PER LANE, not rebuilt 25,000 times a job.
            //
            // This allocated a fresh 4-byte device tensor on EVERY promoted
            // linear on every forward — ~25k per generation, times one per
            // lane — and handed it to an ASYNCHRONOUS GEMM. It is by far the
            // highest-frequency allocation in the system and it exists only on
            // the fp8 path, which is precisely the axis the NaN needs.
            //
            // The frozen scale is a constant once calibration ends, so there is
            // nothing to rebuild. Cached per LANE (never shared across lanes:
            // that is the mistake act_scale_dev_ made and was deleted for), so
            // no lane reads a tensor another lane is writing and no ordering
            // between them is required. Costs 4 bytes per lane per layer —
            // ~7.5 KB per card at 630 linears and three lanes — and duplicates
            // no weights.
            //
            // REBUILT EVERY STAGE, and this is the NaN.
            //
            // This tensor is allocated under whatever LifetimeScope is active,
            // and the runner makes Lifetime::Transient the default for
            // everything a stage allocates. Transient is documented as "reset
            // to empty at the stage boundary". So after the boundary the cached
            // handle is STILL defined(), STILL on the right device and STILL
            // carrying the right cached value -- while the four bytes under it
            // have been handed to another allocation. Every check here passed
            // and the GEMM read someone else's memory as its activation scale.
            //
            // That is the whole shape of the bug:
            //   * fp8 only        nothing else caches a device scalar per lane.
            //   * multilane only  solo, the freed bytes are not reclaimed by
            //                     anyone, so the stale read still returns the
            //                     right number. A co-tenant is what turns it
            //                     into garbage -- no cross-lane race required,
            //                     which is why peers-in-module was always 0.
            //   * step 0          the first forward after a boundary is exactly
            //                     when the band has just been reset, in both
            //                     the base and the hires stage.
            //   * weights clean   measured at the failure: 630 layers, zero NaN
            //                     in weight_fp8 or weight_scale. It was never
            //                     the weights.
            //
            // Comparing the stage epoch costs one relaxed atomic load per
            // promoted linear and rebuilds 630 four-byte tensors per stage
            // instead of ~25,000 per generation, so the allocation win this
            // cache exists for is kept.
            {
                std::uint32_t li = fb::current_lane();
                if (li >= fb::kMaxLanes) li = fb::kMaxLanes - 1;
                const std::uint64_t epoch = fb::stage_epoch();
                auto& cached = x_scale_dev_lane_[li];
                if (!cached.defined() || cached.device() != x.device()
                    || x_scale_cached_val_[li] != host_scale
                    || x_scale_epoch_[li] != epoch) {
                    x_scale_epoch_[li] = epoch;
                    cached = torch::full({1}, host_scale,
                        torch::TensorOptions().dtype(torch::kFloat32).device(x.device()));
                    x_scale_cached_val_[li] = host_scale;
                }
                x_scale = cached;
            }
            const float inv = host_scale > 0.0f ? 1.0f / host_scale : 1.0f;
            // ONE fused kernel: widen, scale, saturate, convert. The mul->clamp->cast
            // ATen chain this replaced was three kernels and two full-size temporaries,
            // executed once per promoted linear per forward (~25k times for a 20-step
            // SDXL job at 630 linears).
            x_fp8 = foxburrow::fp8::quantize_static(x, inv);
        }
    }

    // EXPAND fp8 WEIGHTS BACK TO A DENSE dtype, ONCE, AT LOAD.
    //
    // This is what lets a card with no fp8 tensor cores share the fp8 master, so bf16
    // can leave the pool fleet-wide instead of only on fp8-capable burrows. Maltose's
    // 3090 Ti (sm_86) is the case: it cannot execute an fp8 GEMM at all.
    //
    // AT LOAD, NOT IN THE GEMM, and that distinction is the whole point. Fusing the
    // dequant into the matmul is the obvious-looking alternative and it is the slow one:
    // unpacking costs CUDA-core work that cannot keep pace with the tensor cores, which
    // is why published W4A8 kernels measure SLOWER end-to-end than plain W8A8 in cuBLAS
    // without a great deal of kernel engineering. Expanding once here leaves an ordinary
    // dense weight, so the GEMM afterwards IS the bf16/fp16 GEMM -- identical kernel,
    // identical speed, by construction rather than by hoping.
    //
    // What is kept and what is not: the RAM master, the PCIe transfer and the pool
    // charge all stay halved, because those are fp8 end to end. Only device VRAM returns
    // to dense, which is unavoidable on a card whose tensor cores cannot read fp8.
    //
    // The weights have been through e4m3 rounding, so this card's output matches the
    // fp8 cards' rather than a pristine bf16 load. That is the intended trade: one set
    // of weights, one behaviour, across the fleet.
    // The layer's TRUE dense weight in fp32, for LoRA types whose delta depends
    // on W (DoRA, GLoRA, OFT/BOFT, IA3, full replacement). Undefined when the
    // stored form is a TRANSFORMED weight -- Hadamard-rotated int8 (ConvRot),
    // w4a8, nvfp4, or AWQ pre-scaled: dequantising those yields the rotated or
    // prescaled matrix, not W, and a delta computed from it would be wrong.
    // Also undefined when the layer holds no resident weight (streamed).
    torch::Tensor true_weight_fp32() const {
        torch::NoGradGuard ng;
        if (pre_quant_scale.defined() && pre_quant_scale.numel()) return {};
        if ((w4a8_ && weight_w4.defined() && weight_w4.numel()) ||
            (int8_convrot_ && weight_int8.defined() && weight_int8.numel()) ||
            (weight_fp4.defined() && weight_fp4.numel())) return {};
        // (Rows in [value | gate] order even for an interleaved GEGLU projection.)
        const auto ordered = [&](torch::Tensor w) {
            return geglu_rows_interleaved_ ? deinterleave_geglu_(w.t()).t().contiguous() : w;
        };
        if (fp8_gemm_ && weight_fp8.defined() && weight_fp8.numel()) {
            if (int8_) return ordered(int8_dense_weight(torch::kFloat32));
            auto w = weight_fp8.to(torch::kFloat32);
            w.mul_(weight_scale.reshape({1}).to(torch::kFloat32));
            if (weight_scale_res.defined() && weight_scale_res.numel() > 0)
                w.mul_(weight_scale_res.to(torch::kFloat32).reshape({-1, 1}));
            return ordered(w);
        }
        if (weight.defined() && weight.numel() && at::isFloatingType(weight.scalar_type()))
            return ordered(weight.to(torch::kFloat32));
        return {};
    }

    void expand_fp8_to_dense(c10::ScalarType dt) {
        if (!fp8_gemm_ || !weight_fp8.defined() || weight_fp8.numel() == 0) return;
        torch::NoGradGuard ng;
        const auto dev = weight_fp8.device();
        torch::Tensor dense;
        {
            fb::LifetimeScope final_storage(fb::Lifetime::Weights);
            dense = torch::empty(weight_fp8.sizes(), weight_fp8.options().dtype(dt));
        }
        {
            fb::LifetimeScope conversion(fb::Lifetime::Workspace);
            auto w = int8_ ? int8_dense_weight(torch::kFloat32) : weight_fp8.to(torch::kFloat32);
            if (!int8_) w.mul_(weight_scale.reshape({1}).to(torch::kFloat32));
            if (weight_scale_res.defined() && weight_scale_res.numel() > 0)
                w.mul_(weight_scale_res.to(torch::kFloat32).reshape({-1, 1}));
            // An interleaved GEGLU projection becomes an ordinary one: the fused epilogue
            // never runs on a dense layer, so its rows (and bias) go back to [value | gate]
            // here, once, and nothing dense ever sees the interleaved order.
            if (geglu_rows_interleaved_) {
                w = deinterleave_geglu_(w.t()).t();
                if (bias.defined() && bias.numel()) bias.copy_(deinterleave_geglu_(bias));
            }
            dense.copy_(w);
        }
        geglu_rows_interleaved_ = false;
        bind_inference_tensor(weight, dense);
        // Drop the fp8 copies: nothing reads them again and they are half a weight each.
        //
        // set_data, NOT assignment. These are REGISTERED BUFFERS: the module's buffer map
        // holds the tensor, so rebinding the member leaves the map -- and therefore the
        // storage -- pointing at the original. Measured the difference: the expanded UNet
        // came out at 6589.2 MiB instead of 4897.0, which is exactly dense plus the fp8
        // copy that should have gone. set_data swaps the storage on the SAME TensorImpl
        // the map references, which is why quantize_to_fp8's adopt8 uses it too.
        bind_inference_tensor(weight_fp8, torch::empty({0}, weight_fp8.options().device(dev)));
        bind_inference_tensor(weight_scale, torch::empty({0}, torch::TensorOptions()
                                                    .dtype(torch::kFloat32).device(dev)));
        if (weight_scale_res.defined())
            bind_inference_tensor(weight_scale_res, torch::empty({0}, weight_scale_res.options()));
        fp8_gemm_ = false;
        int8_ = false;
        set_calibrating_(false);
    }

    // Shape this Linear for an fp8 restore, WITHOUT ever holding a bf16 weight.
    //
    // The point of the whole exercise: when the fp8 form already exists in the host
    // cache, a load should be a straight fp8 H2D. It cannot be if the module is built
    // bf16-shaped, because allocate_storage_on runs BEFORE the copy and would allocate
    // the full bf16 weight on device (4.9 GiB for an SDXL UNet) only for
    // quantize_to_fp8 to throw it away -- which is also what made the old path peak at
    // bf16 + fp8 resident simultaneously.
    //
    // So: empty `weight` (allocate_storage_on skips numel()==0), and register the fp8
    // buffers at their real SHAPES so the allocator sizes them correctly and load_into
    // fills them by key. The CPU placeholders are torch::empty, which this file already
    // relies on being lazily backed -- shape without resident pages.
    //
    // The activation scale is deliberately NOT part of this: it is calibration state,
    // not a weight, and it re-establishes itself per card.
    void prepare_fp8_shell(bool per_channel) {
        if (fp8_gemm_) return;
        const int64_t N = out_features_, K = in_features_;
        const auto f8  = torch::TensorOptions().dtype(torch::kFloat8_e4m3fn);
        const auto f32 = torch::TensorOptions().dtype(torch::kFloat32);
        if (!fp8_registered_) {
            weight_fp8   = register_buffer("weight_fp8",   construction_empty({N, K}, f8));
            weight_scale = register_buffer("weight_scale", construction_empty({1},    f32));
            fp8_registered_ = true;
        }
        // The residual exists exactly when the promote stores one: per-channel,
        // more than one row, and any elements (sdxl_fp8_rowwise's rule).
        if (per_channel && N > 1 && N * K > 0 && !fp8_res_registered_) {
            weight_scale_res = register_buffer(
                "weight_scale_res",
                construction_empty({N}, torch::TensorOptions().dtype(torch::kBFloat16)));
            fp8_res_registered_ = true;
        }
        bind_inference_tensor(weight, construction_empty({0}, weight.options()));
        fp8_gemm_ = true;
        set_calibrating_(load_act_scale_() <= 0.0f);
    }

    // Quantize the bf16 `weight` → E4M3 + scale, enable the fp8 GEMM, and (unless a
    // calibrated activation scale was already supplied via set_fp8_act_scale) enter CALIBRATION.
    // Releases the bf16 weight storage (fp8 GEMM never reads it). Idempotent.
    //
    // PER-OUTPUT-CHANNEL by default, and that is the whole point of this function.
    //
    // WHY. The old form took ONE absmax over the entire (N,K) weight. A row whose own
    // absmax is 10x below the tensor's peak then only ever reaches ~45 of e4m3's ±448,
    // so it spends 3 mantissa bits describing a tenth of the range -- roughly 3 bits of
    // real precision thrown away on every such row. Diffusion weights are exactly the
    // pathological case: a handful of outlier rows set the global scale and crush all
    // the rest. That is the documented cause of the "fp8 online quantisation produces
    // catastrophic LPIPS regression" reports on diffusion transformers, and it is the
    // reason the published W8A8 recipes (Ideogram 4.0, MLSys'24 FP8-formats) all specify
    // PER-CHANNEL weights + per-token activations rather than per-tensor anything.
    //
    // HOW, GIVEN sm_89 HAS NO ROWWISE _scaled_mm. Rather than ask _scaled_mm for a
    // non-scalar scale_b -- which Ada rejects, and which silently produced black frames
    // the last time this file reached for a fancier scaled kernel (see the MXFP8 note in
    // fp8_native.hpp) -- the per-channel scale is SPLIT:
    //
    //     s_n  = absmax(W[n,:]) / 448          per-row scale
    //     S    = max_n(s_n)                    the old per-tensor scale, unchanged
    //     r_n  = s_n / S   in (0,1]            residual, stored in weight_scale_res
    //
    //     W_fp8[n,k] = W[n,k] / s_n            every row now uses the FULL e4m3 range
    //     out        = scaled_mm(x, W_fp8, x_scale, S) * r_n   (+ bias)
    //
    // which is algebraically the per-channel GEMM, because
    //     x_scale * s_n * SUM = x_scale * S * r_n * SUM.
    // scale_b stays a scalar, so this runs on sm_89, sm_90 and sm_120 identically and
    // needs no arch probe. The r_n fold is one broadcast multiply that addcmul fuses
    // with the bias add -- the same single elementwise pass _scaled_mm's own bias
    // epilogue was already doing, so it is not a new pass over the output.
    //
    // Keeping S in `weight_scale` as a (1,) tensor is deliberate: every existing reader
    // of that buffer (the checkpoint loaders' use_prequantized_fp8 path, the module
    // walks) sees exactly what it saw before, and per-channel is carried entirely in the
    // new, separately-registered weight_scale_res.
    void quantize_to_fp8(bool per_channel = true) {
        if (fp8_gemm_ || !weight.defined() || weight.numel() == 0) return;
        torch::NoGradGuard ng;
        const auto dev = weight.device();
        auto w32 = weight.to(torch::kFloat32);

        // Per-row absmax → (N,1). clamp_min keeps an all-zero row (which does exist in
        // pruned checkpoints) from producing a 0 scale and a 0/0 weight.
        // (The same rule as prepare_fp8_shell and sdxl_fp8_rowwise: an empty
        // matrix has no rows to measure.)
        const bool rowwise = per_channel && w32.dim() == 2 && w32.size(0) > 1 && w32.numel() > 0;
        at::Tensor s_row;                       // (N,1) fp32, per-row scale
        double     S = 1.0;                     // scalar head scale
        if (rowwise) {
            s_row = w32.abs().amax(/*dim=*/1, /*keepdim=*/true)
                        .div_(foxburrow::fp8::kE4M3Max)
                        .clamp_min(1e-12);
            S = s_row.max().item<double>();
            if (!(S > 0.0)) S = 1.0;
        } else {
            // (The full max has no empty case; an empty matrix gets scale 1.)
            const double absmax = w32.numel() ? w32.abs().max().item<double>() : 0.0;
            S = (absmax > 0.0) ? absmax / foxburrow::fp8::kE4M3Max : 1.0;
        }

        // Registered, for the same reason as use_nvfp4's three: line 251 empties
        // the registered `weight`, so without this the fp8 weights are invisible
        // to every generic walk of the module — including record_module_stream,
        // which is what tells the allocator a peer lane's stream is reading them.
        auto w8 = (rowwise ? (w32 / s_row) : (w32 / S))
                      .clamp(-foxburrow::fp8::kE4M3Max, foxburrow::fp8::kE4M3Max)
                      .to(torch::kFloat8_e4m3fn).contiguous();
        auto ws = torch::full({1}, S,
                              torch::TensorOptions().dtype(torch::kFloat32).device(dev));
        // bf16 residual: the epilogue runs in bf16 and the output it multiplies is
        // already bf16, so an fp32 residual would only force a promote-then-cast for a
        // rounding 30x finer than the e4m3 error it is correcting.
        at::Tensor wr;
        if (rowwise)
            wr = (s_row / S).reshape({-1}).to(torch::kBFloat16).contiguous();  // (N,)

        auto adopt8 = [](torch::Tensor& dst, const torch::Tensor& src) {
            if (dst.defined() && src.defined()
                && dst.scalar_type() == src.scalar_type()
                && dst.device() == src.device()) {
                bind_inference_tensor(dst, src);
            } else {
                dst = src;
            }
        };
        if (!fp8_registered_) {
            weight_fp8   = register_buffer("weight_fp8",   w8);
            weight_scale = register_buffer("weight_scale", ws);
            fp8_registered_ = true;
        } else {
            adopt8(weight_fp8,   w8);
            adopt8(weight_scale, ws);
        }
        // Registered on the first per-channel quantise; adopted in place on a reload of
        // the same module object.
        //
        // There is deliberately NO "was per-tensor, now per-channel" transition here. The
        // fp8_gemm_ early-return above makes this function a no-op on an already-quantised
        // module, so a mode FLIP in place is unreachable by construction -- every caller
        // quantises a freshly built module (Anima rebuilds the whole DiT on a cold load,
        // SDXL materialises a new per-card copy), and a reload recomputes the residual
        // from the live bf16 weight rather than inheriting a stale one. Code for a
        // transition that cannot happen would only be code nobody can test.
        if (rowwise) {
            if (!fp8_res_registered_) {
                weight_scale_res = register_buffer("weight_scale_res", wr);
                fp8_res_registered_ = true;
            } else {
                adopt8(weight_scale_res, wr);
            }
        }
        weight_scale_host = static_cast<float>(S);
        fp8_gemm_ = true;
        set_calibrating_(load_act_scale_() <= 0.0f);
        bind_inference_tensor(weight, torch::empty({0}, torch::TensorOptions().dtype(weight.scalar_type()).device(dev)));
    }
    // DYNAMIC per-call activation scale instead of the frozen calibrated one.
    //
    // The frozen path records ONE generation's activation amax, freezes it, caches it in
    // RAM keyed by (payload|arch) and reuses it for the life of the daemon. Every later
    // forward then does (x / frozen).clamp(-448, 448) -- so any job whose activations run
    // larger than that one calibration generation has its outliers CLIPPED, silently, and
    // keeps being clipped until the daemon restarts. Measured (tools/fp8_scale_check,
    // median column error against a bf16 reference):
    //
    //     inference vs calibration      frozen      dynamic
    //     same                          0.0377      0.0376
    //     2x                            0.0542      0.0377
    //     4x                            0.2768      0.0375
    //     8x                            0.5677      0.0376
    //
    // Dynamic is flat because nothing ever clamps. It costs one extra read of the
    // activation (an amax reduction) on top of the quantise pass it already does, and no
    // host sync. That is the trade: a few percent of one stage against a cliff that,
    // once a model calibrates on an unrepresentative first generation, is permanent.
    void set_fp8_dynamic_act(bool on) { fp8_dynamic_.store(on); if (on) set_calibrating_(false); }

    // Apply a persisted (RAM) activation scale — skips calibration on an evicted+reloaded DiT.
    //
    // VALIDATED, because this is the path a bad value comes back on. It stored
    // whatever the caller handed it and then left calibration in the same
    // breath, so a persisted denormal became the frozen scale for the life of
    // the load: 1/(s*headroom) overflows to inf and every zero in the
    // activation quantises to NaN. Refusing it leaves the layer CALIBRATING,
    // which is the correct fallback — dynamic per-call scaling, slower and
    // exact — instead of a permanently poisoned GEMM.
    void set_fp8_act_scale(float s) {
        if (!sane_act_scale_(s)) {
            spdlog::warn("[fp8] refusing a persisted activation scale of {:.6g} "
                         "— staying dynamic for this layer", s);
            return;
        }
        act_scale_host_.store(s);
        set_calibrating_(false);
    }
    // HEADROOM on the frozen activation scale — the fix for the clipping cliff, and the
    // reason the frozen path can stay.
    //
    // The frozen scale is fast precisely because it is a host float: one fused
    // mul->clamp->cast, no reduction, no extra launches. Its only defect is that it
    // CLAMPS anything above the calibrated max, and the calibration is one generation
    // that may not represent the next prompt, resolution or CFG. Padding the scale fixes
    // that, and for e4m3 it is FREE: fp8 is floating point, so scaling the tensor down
    // 8x walks values down the EXPONENT and costs no mantissa precision. (This is the
    // same property that makes per-channel weight scaling a no-op here -- an int8
    // quantiser could not do this, because there the padding would eat real levels.)
    //
    // Measured, median column error against a bf16 reference, activations run N x hotter
    // than the calibration generation (tools/fp8_scale_check):
    //
    //     N x        frozen    frozen+8x    dynamic
    //     1          0.0378      0.0378      0.0376
    //     2          0.0537      0.0377      0.0376
    //     4          0.2848      0.0377      0.0375
    //     8          0.5655      0.0376      0.0375
    //
    // Flat, matching dynamic, at the frozen path's cost -- where dynamic itself measured
    // +13% on a large MLP and +85% on a small projection.
    void set_fp8_act_headroom(float h) { act_headroom_ = (h > 1.0f) ? h : 1.0f; }
    // How many forwards to observe before auto-leaving calibration. Independent of the
    // headroom on purpose -- see the auto-freeze comment in fp8_forward.
    void set_fp8_calib_forwards(int n) { act_calib_forwards_ = (n > 0) ? n : 1; }
    // Callback invoked ONCE, when this layer leaves calibration with a usable scale.
    // The promotion installs a shared group handle here so the set can be written to
    // the persistent cache the moment the last layer settles -- there is no
    // end-of-generation hook in the SDXL pipeline to hang that off instead.
    void set_fp8_calib_frozen_cb(std::function<void()> cb) { on_calib_frozen_ = std::move(cb); }

    // Leave calibration and return the observed scale.
    //
    // Returns the RAW observed maximum, UNPADDED — headroom is applied at use
    // (see fp8_forward), so what Anima persists to its RAM store and reloads through
    // set_fp8_act_scale stays the pure measurement and can never be padded twice.
    float finalize_fp8_calibration() {
        freeze_act_scale_from_device_();
        set_calibrating_(false);
        return load_act_scale_();
    }

    // The device->host handoff, in ONE place so its two callers cannot drift.
    // Everything during a generation stays on device; this is the only point the
    // observed maximum crosses to the host, and act_scale_host_ MUST be populated
    // before any layer takes the frozen path or that path multiplies by zero.
    void freeze_act_scale_from_device_() {
        const float s = act_scale_observed_();
        if (!sane_act_scale_(s)) return;
        if (s > 0.0f) record_act_scale_max_(s);
    }
    bool  is_fp8()        const { return fp8_gemm_; }
    bool  fp8_calibrating() const { return load_calibrating_(); }
    float fp8_act_scale() const { return load_act_scale_(); }

    // DIAGNOSTIC: does the per-lane cached DEVICE scale still hold what we
    // wrote into it? This is the direct test for the staleness the stage-epoch
    // guard exists to prevent -- the handle stays valid-looking while the bytes
    // underneath are reissued, so the only way to know is to read the device
    // value back and compare it with the value we recorded writing.
    //
    // Returns: 1 intact, 0 MISMATCHED (stale/garbage), -1 nothing cached for
    // this lane. Costs a 4-byte D2H and a sync, so failure paths only.
    int fp8_dev_scale_intact(std::uint32_t li) const {
        if (li >= fb::kMaxLanes) return -1;
        const auto& t = x_scale_dev_lane_[li];
        if (!t.defined() || t.numel() == 0) return -1;
        float dev = 0.0f;
        try { dev = t.to(torch::kCPU).item<float>(); } catch (...) { return 0; }
        const float want = x_scale_cached_val_[li];
        if (!std::isfinite(dev) || dev != want) return 0;
        return 1;
    }
    float fp8_dev_scale_value(std::uint32_t li) const {
        if (li >= fb::kMaxLanes) return std::numeric_limits<float>::quiet_NaN();
        const auto& t = x_scale_dev_lane_[li];
        if (!t.defined() || t.numel() == 0)
            return std::numeric_limits<float>::quiet_NaN();
        try { return t.to(torch::kCPU).item<float>(); }
        catch (...) { return std::numeric_limits<float>::quiet_NaN(); }
    }

    // Thin named accessors over the CopyableAtomic members. These are what the rest of
    // the class calls; the atomicity and the Cloneable-safe copy both live in the type.
    float load_act_scale_()   const { return act_scale_host_.load(); }
    bool  load_calibrating_() const { return fp8_calibrating_.load(); }
    void  set_calibrating_(bool v)  { fp8_calibrating_.store(v); }
    void  record_act_scale_max_(float s) { act_scale_host_.store_max(s); }

    // Enable the native fp8 GEMM for a weight that arrived ALREADY quantised
    // (E4M3 + per-tensor scale straight out of the checkpoint). Selects the
    // device-side dynamic activation scale, because the calibration pass that
    // normally establishes that scale never runs on this path.
    void use_prequantized_fp8() {
        if (!fp8_registered_) {
            weight_fp8 = register_buffer("weight_fp8", weight_fp8);
            weight_scale = register_buffer("weight_scale", weight_scale);
            fp8_registered_ = true;
        } else {
            auto buffers = named_buffers(false);
            auto packed = buffers["weight_fp8"], scale = buffers["weight_scale"];
            bind_inference_tensor(packed, weight_fp8); bind_inference_tensor(scale, weight_scale);
            weight_fp8 = packed; weight_scale = scale;
        }
        fp8_gemm_ = true; fp8_dynamic_.store(true);
    }

    /// Adopt pre-quantised NVFP4 weights and use the native Blackwell GEMM.
    /// `block_scale` must be passed in the layout it was STORED in (swizzled);
    /// do NOT un-swizzle it here -- that is only for the dequant path.
    void use_nvfp4(torch::Tensor packed, torch::Tensor block_scale, torch::Tensor global_scale) {
        // REGISTERED AS BUFFERS, not held as loose members.
        //
        // These three ARE the weights on this path — use_nvfp4 immediately
        // follows them with bind_inference_tensor(weight, at::empty({0})), so the registered
        // `weight` becomes a zero-element placeholder and every generic
        // traversal of the module sees nothing of the ~9.8 GiB the GEMM
        // actually reads. Two things silently depended on that traversal:
        //
        //   record_module_stream() walks parameters() and buffers() to
        //   recordStream the weights against the CONSUMING lane's stream. It
        //   never saw these, so the caching allocator had no record that lane
        //   B's stream was reading them and was free to hand that memory to the
        //   next allocation while lane B's GEMM was still running. That is a
        //   cross-lane use-after-free, and it is why two identical forwards
        //   diverge with a peer running and are bit-exact alone.
        //
        //   The weight checksum walked parameters() and summed 4474 zero-element
        //   placeholders, then reported "no parameter moved" — which is how the
        //   weights got cleared as a suspect for most of this investigation.
        //
        // Registering keeps one TensorImpl shared between the member handle and
        // the module's buffer map, so a reload through set_data updates both.
        // set_data only when the destination is a live variable of the SAME
        // type. A caller that cleared the member to an undefined Tensor (or a
        // reload at a different dtype) would otherwise throw "incompatible
        // tensor type" from set_data — which is precisely how the streaming path
        // broke: free_block used to null these out between blocks.
        auto adopt = [](torch::Tensor& dst, const torch::Tensor& src) {
            if (dst.defined() && src.defined()
                && dst.scalar_type() == src.scalar_type()
                && dst.device() == src.device()) {
                bind_inference_tensor(dst, src);
            } else {
                dst = src;   // first adoption, or a genuine type change
            }
        };
        if (!nvfp4_registered_) {
            weight_fp4           = register_buffer("weight_fp4",           packed);
            weight_scale_blocked = register_buffer("weight_scale_blocked", block_scale);
            weight_scale_2       = register_buffer("weight_scale_2",       global_scale);
            nvfp4_registered_    = true;
        } else {
            adopt(weight_fp4,           packed);
            adopt(weight_scale_blocked, block_scale);
            adopt(weight_scale_2,       global_scale);
        }
        nvfp4_gemm_ = true;
    }

    // WEIGHT-ONLY NVFP4 (W4A16). Same packed weights as use_nvfp4, but the GEMM
    // keeps activations at bf16 and unpacks the 4-bit weights in-register.
    //
    // For a checkpoint tagged {"format":"nvfp4","full_precision_matrix_mult":
    // true} this is the ONLY correct resident path: that flag is the quantiser
    // stating the model was not calibrated for 4-bit ACTIVATIONS, which is what
    // use_nvfp4's tensor-core path would impose. The alternative that respects
    // it — dequantise the whole layer to bf16 — costs 4x the VRAM and turns a
    // 14 GiB encoder into a 50 GiB one that fits nothing.
    //
    // Takes the UNSWIZZLED [N, K/16] scale (nvfp4_unswizzle_scale), because the
    // kernel indexes it per element.
    void use_nvfp4_weight_only(torch::Tensor packed, torch::Tensor plain_scale,
                               torch::Tensor global_scale, float global_scale_host) {
        auto adopt = [](torch::Tensor& dst, const torch::Tensor& src) {
            if (dst.defined() && src.defined()
                && dst.scalar_type() == src.scalar_type()
                && dst.device() == src.device()) {
                bind_inference_tensor(dst, src);
            } else {
                dst = src;
            }
        };
        // Registered for the same reason use_nvfp4 registers its three: these
        // ARE the weights, and record_module_stream must be able to see them.
        if (!nvfp4_w4a16_registered_) {
            weight_fp4         = register_buffer("weight_fp4",         packed);
            weight_scale_plain = register_buffer("weight_scale_plain", plain_scale);
            weight_scale_2     = register_buffer("weight_scale_2",     global_scale);
            nvfp4_w4a16_registered_ = true;
        } else {
            adopt(weight_fp4,         packed);
            adopt(weight_scale_plain, plain_scale);
            adopt(weight_scale_2,     global_scale);
        }
        weight_scale_2_host_ = global_scale_host;
        nvfp4_w4a16_ = true;
    }

    // INT8 W8A8 + ConvRot (ComfyUI's int8_tensorwise with convrot). `packed` is
    // the stored I8 [N, K] weight -- ALREADY rotated by the quantiser -- and
    // `scale` its F32 per-output-channel scale, [N] or [N, 1].
    //
    // Registered as buffers for the same reason the NVFP4 pair is: these ARE the
    // weights, and record_module_stream has to be able to see them or a streamed
    // layer's storage can be recycled under an in-flight forward.
    void use_int8_convrot(torch::Tensor packed, torch::Tensor scale,
                          int64_t group_size) {
        auto adopt = [](torch::Tensor& dst, const torch::Tensor& src) {
            if (dst.defined() && src.defined()
                && dst.scalar_type() == src.scalar_type()
                && dst.device() == src.device()) {
                bind_inference_tensor(dst, src);
            } else {
                dst = src;
            }
        };
        if (!int8_convrot_registered_) {
            weight_int8       = register_buffer("weight_int8",       packed);
            weight_int8_scale = register_buffer("weight_int8_scale", scale);
            int8_convrot_registered_ = true;
        } else {
            adopt(weight_int8,       packed);
            adopt(weight_int8_scale, scale);
        }
        int8_convrot_group_ = group_size;
        int8_convrot_       = true;
        int8_weight_transposed_ = false;
    }

    // The GEMM this INT8 linear multiplies with (int8cr::Int8Gemm). HandWritten
    // reads the weight as use_int8_convrot adopts it, [N, K]: never together
    // with a held transposed weight (hold_int8_transposed).
    void use_int8_gemm(foxburrow::int8cr::Int8Gemm gemm) {
        TORCH_CHECK(int8_convrot_, "use_int8_gemm needs an INT8 ConvRot linear");
        TORCH_CHECK(gemm != foxburrow::int8cr::Int8Gemm::HandWritten || !int8_weight_transposed_,
                    "the hand-written INT8 GEMM reads the weight as stored, not transposed");
        int8_gemm_ = gemm;
    }

    // A resident INT8 linear's weight held as the [K, N] (padded) the GEMM
    // multiplies by, made ONCE here (int8_convrot_transposed), so no forward
    // transposes it again: each call otherwise copied the whole weight. The
    // buffer holds that form from here on; the scale is unchanged.
    // ONE-WAY: weight_int8 is [Kp, Np] from here on, not the [N, K] its name
    // and use_int8_convrot describe, so nothing may capture or re-read it as a
    // file weight. The scale must be per output channel: with a transposed
    // weight int8_convrot_linear reads N from its length (a scalar's would
    // leave N the padded width).
    void hold_int8_transposed() {
        TORCH_CHECK(int8_convrot_ && weight_int8.defined() && weight_int8.numel() > 0 && !int8_weight_transposed_,
                    "hold_int8_transposed needs a resident, untransposed INT8 weight");
        TORCH_CHECK(int8_gemm_ == foxburrow::int8cr::Int8Gemm::CublasLt,
                    "the hand-written INT8 GEMM reads the weight as stored, not transposed");
        TORCH_CHECK(weight_int8_scale.defined() && weight_int8_scale.numel() == weight_int8.size(0),
                    "hold_int8_transposed needs a per-output-channel scale");
        bind_inference_tensor(weight_int8, foxburrow::int8cr::int8_convrot_transposed(weight_int8));
        int8_weight_transposed_ = true;
    }

    // W4A8 (asym_w4a8_int8, symmetric): packed nibbles stay RESIDENT at 4 bits;
    // every forward expands them into a transient int8 [N, K] (caching-allocator
    // recycled) and rides the int8_convrot path. The expansion is bandwidth-only
    // -- unlike the nvfp4 weight-only path this never re-materialises bf16, so
    // resident execution does not carry that path's 12-GiB-per-step cost.
    void use_w4a8(torch::Tensor qdata, torch::Tensor s_rel,
                  torch::Tensor s_channel, torch::Tensor codebook,
                  int64_t group_size, int64_t convrot_group) {
        auto adopt = [](torch::Tensor& dst, const torch::Tensor& src) {
            if (dst.defined() && src.defined()
                && dst.scalar_type() == src.scalar_type()
                && dst.device() == src.device()) {
                bind_inference_tensor(dst, src);
            } else {
                dst = src;
            }
        };
        if (!w4a8_registered_) {
            weight_w4          = register_buffer("weight_w4",          qdata);
            weight_w4_srel     = register_buffer("weight_w4_srel",     s_rel);
            weight_w4_schannel = register_buffer("weight_w4_schannel", s_channel);
            // codebook may be undefined (uniform levels); register_buffer on an
            // undefined tensor is fine and keeps reload symmetry.
            weight_w4_codebook = register_buffer("weight_w4_codebook", codebook);
            w4a8_registered_ = true;
        } else {
            adopt(weight_w4,          qdata);
            adopt(weight_w4_srel,     s_rel);
            adopt(weight_w4_schannel, s_channel);
            adopt(weight_w4_codebook, codebook);
        }
        w4a8_group_         = group_size;
        int8_convrot_group_ = convrot_group;
        w4a8_               = true;
    }

    bool is_w4a8() const { return w4a8_; }

    // The 4-bit weight expanded to int8, and transposed as the int8 GEMM
    // multiplies by it, ONCE for several forwards in a row. A forward does
    // both for itself and lets the copies go; a caller that runs one layer
    // over its input in slices of rows (the H3 DiT, minimax_h3_dit.cpp) would
    // pay them per slice (measured 2026-10-13: 8% of a 1280x720 denoise).
    // While the returned hold lives, every forward of this layer reads the
    // one prepared weight. A no-op (an empty hold)
    // on a layer that is not w4a8 or is already held. The caller owns the
    // module for that time, as it does for the forwards themselves.
    class W4Hold {
    public:
        W4Hold() = default;
        explicit W4Hold(LinearImpl* layer) : layer_(layer) {}
        W4Hold(const W4Hold&) = delete;
        W4Hold& operator=(const W4Hold&) = delete;
        W4Hold(W4Hold&& other) noexcept : layer_(std::exchange(other.layer_, nullptr)) {}
        W4Hold& operator=(W4Hold&&) = delete;
        ~W4Hold() { if (layer_) layer_->w4_expanded_ = torch::Tensor{}; }
    private:
        LinearImpl* layer_ = nullptr;
    };
    W4Hold hold_w4_expanded() {
        if (!w4a8_ || !weight_w4.defined() || weight_w4.numel() == 0 || w4_expanded_.defined())
            return W4Hold{};
        w4_expanded_ = foxburrow::int8cr::int8_convrot_transposed(
            foxburrow::int8cr::dequant_grouped_to_int8(
                weight_w4, weight_w4_srel, weight_w4_codebook, w4a8_group_));
        return W4Hold{this};
    }

    torch::Tensor weight_w4;               // [N, K/2] (4-bit) or [N, 3K/4] (6-bit) int8 storage, packed codes
    torch::Tensor weight_w4_srel;          // [N, K/group] fp8 e4m3 group scales
    torch::Tensor weight_w4_schannel;      // [N] fp32 per-output-channel
    torch::Tensor weight_w4_codebook;      // [16] fp32 or undefined
    torch::Tensor w4_expanded_;            // int8 [K, N] (transposed) while a W4Hold lives; not a buffer
    bool w4a8_registered_ = false;
    bool w4a8_ = false;
    int64_t w4a8_group_ = 16;

    bool is_int8_convrot() const { return int8_convrot_; }
    bool is_nvfp4() const { return nvfp4_gemm_ || nvfp4_w4a16_; }

    torch::Tensor weight_int8;             // [N, K] int8, rotated offline
    torch::Tensor weight_int8_scale;       // [N] or [N, 1] fp32, per-output-channel
    bool int8_convrot_registered_ = false;
    bool int8_convrot_ = false;
    bool int8_weight_transposed_ = false;   // (hold_int8_transposed)
    foxburrow::int8cr::Int8Gemm int8_gemm_ = foxburrow::int8cr::Int8Gemm::CublasLt;   // (use_int8_gemm)
    int64_t int8_convrot_group_ = 256;

    torch::Tensor weight_scale_plain;      // [N, K/16] e4m3, unswizzled
    bool nvfp4_w4a16_registered_ = false;
    bool nvfp4_w4a16_ = false;             // weight-only path (use_nvfp4_weight_only)
    float weight_scale_2_host_ = 1.0f;     // global scale, host copy (forward must not sync)

    bool  nvfp4_registered_ = false;  // buffers registered once; reloads set_data
    bool  fp8_registered_   = false;  // same, for the fp8 path
    bool  fp8_res_registered_ = false;  // ditto for the per-channel residual buffer
    bool  nvfp4_gemm_      = false;   // native NVFP4 GEMM path (set by use_nvfp4)
    bool  fp8_gemm_        = false;   // native fp8 GEMM path (set by quantize_to_fp8)
    bool  int8_            = false;   // ... on s8 per-row weights ([sdxl] linear_int8, prepare_int8_shell)
    bool  geglu_rows_interleaved_ = false;   // GEGLU projection, rows interleaved (forward_fused)
    // CopyableAtomic, not std::atomic and not atomic_ref over a plain member. These
    // are genuinely concurrent -- this module is a SHARED per-card copy and two lanes
    // forward it at once under parallel_stages > 1, with the calibration path
    // read-compare-writing the scale while a peer reads the flag -- and the module
    // must ALSO stay copy-constructible for torch::nn::Cloneable. See CopyableAtomic
    // at the top of this header for why atomic_ref satisfied only the first of those
    // and left the clone path a data race.
    CopyableAtomic<bool>  fp8_calibrating_{false};  // first-gen calibration in progress
    // ATOMIC for the same reason fp8_calibrating_ next to it is: this module is
    // a SHARED per-card copy and this flag is WRITTEN FROM INSIDE A FORWARD
    // (the freeze-failed branch does `fp8_dynamic_ = true`), so a peer lane
    // reading it in quantize_act_ raced a plain bool. A 1-byte bool does not
    // tear on x86, so the reader saw either the old or the new value and both
    // are safe to act on -- unlike the 4-byte float next door, this one was
    // benign in effect. It is still a data race on shared state, and the
    // CopyableAtomic that fixes it is already in this file.
    CopyableAtomic<bool>  fp8_dynamic_{false};   // per-call device-side activation scale
    CopyableAtomic<float> act_scale_host_{0.0f};   // RAM source of truth (eviction-safe)
    // Device-side running max used DURING calibration so no forward has to sync.
    //
    // ONE PER LANE, and that is the whole point. A single shared Tensor here was
    // the same hazard the dynamic branch below documents and avoids: this module
    // is a SHARED per-card copy, so with parallel_stages > 1 two lanes execute
    // this line concurrently on different streams. `!defined()` is a data race on
    // a plain Tensor member; both lanes could assign, one freeing the buffer the
    // other is mid-kernel on, and maximum_out is an unordered read-modify-write
    // across streams either way.
    //
    // What it produced: garbage in the accumulator, read at the freeze as INF.
    // `s > 0.0f` admits inf, so the frozen scale became inf -- and then
    // inv = 1/inf = 0 makes x_fp8 all zeros while x_scale stays inf, so the GEMM
    // computes 0 * inf = NaN. That is the NaN latent the decode tripwire has been
    // catching: fp8 only, calibration only (a checkpoint with a cached
    // calibration skips this path entirely, which is why only some models did
    // it), and concurrency only, which is why every sequential test passed.
    //
    // Indexed by fb::current_lane(), so each lane touches only its own slot and
    // no ordering between them is needed. That isolation is the whole point and
    // it is now actually held: the freeze reads THIS lane's slot only. It used
    // to take the max across all slots, which reached into buffers other
    // streams were concurrently writing and handed back torn words -- see
    // act_scale_observed_. Convergence to the global max is preserved by
    // act_scale_host_ being a CAS store_max that every lane writes.
    torch::Tensor act_scale_dev_lane_[fb::kMaxLanes];
    // Stage epoch each accumulator was built in — the SAME guard x_scale_epoch_
    // carries, for the same reason, on an array I missed the first time.
    //
    // This one is worse than the frozen cache. That one is only READ through a
    // stale handle; this one is WRITTEN on every calibrating forward
    // (at::maximum_out(acc, acc, q.x_scale)), so once the transient band has
    // been reset and the arena has reissued those four bytes, the write lands
    // in whatever now owns them -- another lane's live activation, mid-forward.
    // That is a cross-lane corruption with a clean weight scan, clean inputs and
    // no peer inside the module, which is the shape of the bug being hunted.
    //
    // It also sits exactly where the failures are: every recent event reports
    // "630 still CALIBRATING", and this accumulator only exists on the
    // calibrating path.
    std::uint64_t act_scale_epoch_[fb::kMaxLanes]{};
    // The frozen x_scale handed to _scaled_mm, cached per lane. See the note at
    // its use: it was a 4-byte allocation per linear per forward.
    torch::Tensor x_scale_dev_lane_[fb::kMaxLanes];
    float         x_scale_cached_val_[fb::kMaxLanes]{};
    // Stage epoch the cached tensor was built in. Zero-init never matches a
    // live epoch (fb::stage_epoch starts at 1), so the first use always builds.
    std::uint64_t x_scale_epoch_[fb::kMaxLanes]{};
    // This lane's accumulator slot. current_lane() is thread-local and bounded by
    // kMaxLanes; anything past it shares the last slot, which is the pre-existing
    // convention elsewhere in the allocator and is safe here (a shared slot is
    // only ever LESS accurate, never corrupt, because the max is monotone).
    // A FROZEN SCALE THIS SMALL IS NOT A CALIBRATION, IT IS AN ARTEFACT.
    //
    // The stored scale is amax/448, so a real fp16 activation of O(1..100)
    // yields ~0.002..0.2. Measured across this fleet's persisted calibrations:
    // median 0.030, max 12.2 -- and a minimum of 2.8e-09, which corresponds to
    // an observed amax of ~1.3e-06. That layer saw essentially nothing during
    // its calibration window.
    //
    // Freezing on it is silently destructive. inv = 1/(s * headroom) is then
    // ~4.4e07, so EVERY element saturates at the e4m3 limit and the
    // reconstructed output is ~1e-05 of the true value -- a layer that outputs
    // zero where a real activation belonged, for the life of the load, and
    // persisted to disk so it comes back after a restart.
    //
    // 1e-06 is far below anything real (it needs amax < 4.5e-04) so it cannot
    // reject a genuine observation; it only catches the degenerate one. Such a
    // layer stays DYNAMIC, which is slower per call and correct.
    static constexpr float kMinSaneActScale = 1e-6f;
    [[nodiscard]] static bool sane_act_scale_(float s) noexcept {
        return std::isfinite(s) && s >= kMinSaneActScale;
    }

    torch::Tensor& act_scale_slot_() noexcept {
        std::uint32_t l = fb::current_lane();
        if (l >= fb::kMaxLanes) l = fb::kMaxLanes - 1;
        return act_scale_dev_lane_[l];
    }
    // Was THIS lane's accumulator built in the current stage? A Transient
    // allocation does not survive a stage boundary, and the handle gives no
    // sign of it -- still defined(), still the right device, still the right
    // dtype, over bytes the arena has since given to someone else.
    [[nodiscard]] bool act_scale_epoch_fresh_() const noexcept {
        std::uint32_t l = fb::current_lane();
        if (l >= fb::kMaxLanes) l = fb::kMaxLanes - 1;
        return act_scale_epoch_[l] == fb::stage_epoch();
    }
    void act_scale_epoch_stamp_() noexcept {
        std::uint32_t l = fb::current_lane();
        if (l >= fb::kMaxLanes) l = fb::kMaxLanes - 1;
        act_scale_epoch_[l] = fb::stage_epoch();
    }
    // THIS LANE'S ACCUMULATOR ONLY. Never a peer's.
    //
    // This used to take the max across every lane's slot, which threw away the
    // isolation the per-lane array exists to provide and reintroduced the race
    // the comment above claims cannot happen. A peer lane runs
    //     at::maximum_out(acc, acc, q.x_scale)
    // into its own 4-byte buffer on its own stream while this loop reads that
    // same buffer from a different stream with no event between them: a plain
    // cross-stream data race on device memory. The read can return a torn word,
    // i.e. an arbitrary bit pattern, and an arbitrary LARGE FINITE one passes
    // the isfinite test, gets frozen, and then overflows to inf at use — the
    // 0 * inf = NaN documented against act_scale_dev_lane_ above. It also reads
    // the peer's `torch::Tensor` member while the peer may be assigning it.
    //
    // WHAT IS LOST BY DROPPING THE CROSS-LANE MAX (round-6 audit; the earlier
    // "nothing, the peers contribute when they freeze" was false): calib_seen_
    // and fp8_calibrating_ are SHARED across lanes, so the first lane to cross
    // the counter freezes on ITS OWN accumulator alone and flips the flag; a
    // peer's next forward takes the frozen branch and its accumulator is
    // never read by anyone. The persisted scale is therefore the crossing
    // lane's subset of the observations (~1/N of the window with N lanes),
    // and the 8x at-use headroom is what covers the difference. That is the
    // accepted trade: reading a peer's slot is a cross-stream data race on
    // device memory (torn word -> huge finite -> inf at use) AND a host race
    // on the peer's Tensor member, and a device-wide sync per layer per load
    // is 630 syncs across every lane's stream. Do not reintroduce the read.
    [[nodiscard]] float act_scale_observed_() const {
        std::uint32_t l = fb::current_lane();
        if (l >= fb::kMaxLanes) l = fb::kMaxLanes - 1;
        const auto& t = act_scale_dev_lane_[l];
        if (!t.defined()) return 0.0f;
        const float v = t.item<float>();
        return std::isfinite(v) ? v : 0.0f;
    }
    // A calibration OBSERVATION must be a measurement, not a synthetic. The
    // dynamic quantiser substitutes gmax = 1.0 (scale = 1/448) when a forward
    // held nothing finite/positive — all-zero or NaN activations, e.g. torn
    // upstream weights. Folding that sentinel into the running max froze and
    // PERSISTED half the layers of nine checkpoints at a hard-clipping 1/448
    // during the 2026-08-23 torn-slab window. Mask it to the accumulator's
    // identity (zero) device-side, no host sync. A genuine amax of exactly
    // 1.0f is also skipped: the 8x at-use headroom and any neighbouring
    // forward with amax != 1.0f cover that layer.
    [[nodiscard]] static at::Tensor calib_observable_(const at::Tensor& scale) {
        const float kSentinel =
            1.0f / static_cast<float>(foxburrow::fp8::kE4M3Max);
        if (scale.is_meta()) {
            // A planning replay: the same three tensors (the stock where()
            // has no Meta kernel).
            const auto mask = scale.ne(kSentinel);
            const auto zero = at::zeros_like(scale);
            return at::empty_like(scale);
        }
        return at::where(scale.ne(kSentinel), scale,
                         at::zeros_like(scale));
    }
    // Copy-constructible by construction (std::function is), so Cloneable stays happy.
    std::function<void()> on_calib_frozen_;
    // Multiplier applied AT USE, on every forward that takes the frozen branch --
    // never baked into act_scale_host_, which stays the pure observed maximum with
    // the CAS in record_act_scale_max_ as its only writer. >1 trades unused e4m3
    // exponent range (free) for immunity to a job running hotter than the calibration
    // generation (a cliff). See set_fp8_act_headroom and fp8_forward's frozen branch.
    float act_headroom_    = 8.0f;
    // Calibration forwards observed so far, and the bound at which the layer stops
    // calibrating on its own. Atomic for the same reason act_scale_host_ is: two lanes
    // forward one shared per-card module concurrently. The bound itself is a plain int
    // -- it is written once by the loader before the module is published and only read
    // afterwards, so it never races.
    CopyableAtomic<int>   calib_seen_{0};
    int   act_calib_forwards_ = 64;
    // (act_scale_dev_ DELETED — a device-side cache of the above, written by
    //  whichever lane found it undefined and read by the other with no ordering
    //  between their streams. It is now built on the current stream per call:
    //  a 4-byte alloc plus one fill, against a millisecond-scale GEMM.)
    torch::Tensor weight;
    torch::Tensor bias;
    // Unregistered fp8 storage. Loader sets these via direct module
    // pointer access; module iteration (named_parameters / named_buffers)
    // ignores them. Clear them out on unload to release GPU memory.
    torch::Tensor weight_fp8;

    // NVFP4 (Blackwell native). weight_fp4 is the packed U8 blob, two values per
    // byte; weight_scale_blocked is the fp8_e4m3 per-16 block scale in the
    // SWIZZLED (32,4,4) layout it was stored in -- handed to the hardware as-is;
    // weight_scale_2 is the fp32 per-tensor global scale.
    torch::Tensor weight_fp4;
    torch::Tensor weight_scale_blocked;
    torch::Tensor weight_scale_2;
    torch::Tensor weight_scale;        // per-tensor fp32 scale (fp8 path) — the head scale S
    // (N,) bf16 per-output-channel residual r_n = s_n / S, or undefined for a per-tensor
    // weight. Defined ONLY by quantize_to_fp8(per_channel=true); the checkpoint loaders'
    // use_prequantized_fp8 path leaves it undefined and keeps its historical per-tensor
    // behaviour untouched. fp8_forward folds it into the output columns. See
    // quantize_to_fp8 for why the scale is split into S and r rather than handed to
    // _scaled_mm as a rowwise scale_b (Ada sm_89 has no rowwise scaled GEMM).
    torch::Tensor weight_scale_res;
    // Host-side cache of the per-tensor scale. Set alongside weight_scale
    // by the loader/promoter so forward() does NOT have to call
    // tensor.item<float>() per call (which forces a D→H cudaMemcpy and
    // a stream sync — at ~30k forwards per SDXL gen that's > 3 seconds
    // of wasted sync time).
    float weight_scale_host = 1.0f;
    // At-output LoRA records. Populated by the loader when fp8 path is
    // active (the bf16 weight-baking form doesn't reach the fp8 GEMM,
    // so we accumulate the delta on the output instead). Empty when
    // running pure bf16, in which case LoRAs are still baked into
    // `weight` as before.
    std::vector<LoraRec> loras;
    int64_t in_features_, out_features_;
    bool with_bias_;
};
TORCH_MODULE(Linear);

// ---------- Conv2d ----------
struct Conv2dImpl : torch::nn::Cloneable<Conv2dImpl> {
    Conv2dImpl(int64_t in_channels, int64_t out_channels, int64_t kernel_size,
               int64_t stride = 1, int64_t padding = 0,
               int64_t dilation = 1, int64_t groups = 1,
               bool with_bias = true)
        : in_channels_(in_channels), out_channels_(out_channels),
          kernel_size_(kernel_size), stride_(stride), padding_(padding),
          dilation_(dilation), groups_(groups), with_bias_(with_bias)
    {
        Conv2dImpl::reset();
    }

    void reset() override {
        weight = register_parameter(
            "weight", construction_empty({out_channels_,
                                    in_channels_ / groups_,
                                    kernel_size_, kernel_size_}), /*requires_grad=*/false);
        if (with_bias_) {
            bias = register_parameter("bias", construction_empty({out_channels_}), /*requires_grad=*/false);
        } else {
            bias = register_parameter("bias", {}, /*requires_grad=*/false);
        }
        // A clone of an fp8 shell (Cloneable::clone resets the copy, then copies every
        // registered tensor's data by name) needs the fp8 buffers registered too.
        if (fp8_registered_) {
            weight_fp8 = register_buffer(fp8_int8_ ? "weight_int8" : "weight_fp8", construction_empty({0},
                torch::TensorOptions().dtype(fp8_int8_ ? torch::kChar : torch::kFloat8_e4m3fn)));
            weight_scale = register_buffer("weight_scale", construction_empty({0},
                torch::TensorOptions().dtype(torch::kFloat32)));
        }
    }

    torch::Tensor forward(const torch::Tensor& input) {
        // Give half-precision spatial convolutions their native Tensor Core
        // layout. Leaving both operands planar makes cuDNN select expensive
        // SGEMM paths for the large image workload. Perform conversions here,
        // above both metadata replay and the CUDA convolution boundary, so
        // the exact temporary storage is included in the stage commitment.
        // Existing NHWC activations pass through without another allocation.
        const bool channels_last = (input.is_cuda() || input.is_meta())
            && input.dim() == 4
            && (input.scalar_type() == at::kHalf || input.scalar_type() == at::kBFloat16);
        const auto conv_input = channels_last
            ? input.contiguous(at::MemoryFormat::ChannelsLast) : input;
        // (An fp8 convolution reached by anything but forward_fp8 -- an attached LoRA, a
        // training step -- runs on its weight expanded for the call: already channels-last,
        // correct, and slower, so it is said once.)
        if (fp8_ready() && !input.is_meta()) {
            // Once per convolution (not per process: one module's fallback must not hide
            // another's; the destructor forgets it, so a reused address warns afresh).
            auto&& [mu, said] = fallback_warned_();
            std::lock_guard lock(mu);
            if (said.insert(this).second)
                spdlog::warn("[fp8-conv] an fp8 convolution ({}->{}, k{} s{}) ran outside forward_fp8 on input "
                             "{} {}; its weight is expanded per call (LoRA at output, training, or an ineligible "
                             "input)", in_channels_, out_channels_, kernel_size_, stride_, c10::str(input.sizes()),
                             input.is_contiguous(at::MemoryFormat::ChannelsLast) ? "channels-last" : "not channels-last");
        }
        const auto base_weight = fp8_ready() ? fp8_dense_weight(input.scalar_type()) : weight;
        const auto conv_weight = channels_last
            ? base_weight.contiguous(at::MemoryFormat::ChannelsLast) : base_weight;
        torch::Tensor out = at::conv2d(conv_input, conv_weight, bias,
                          /*stride=*/{stride_, stride_},
                          /*padding=*/{padding_, padding_},
                          /*dilation=*/{dilation_, dilation_},
                          /*groups=*/groups_);
        // At-output LoRA for conv (LoCon / conv full-diff). Each record's D is a
        // conv-kernel delta with the SAME geometry as `weight`; the delta output
        // is conv2d(input, D, …) with identical stride/pad/dilation/groups, so
        // out += scale·conv(x, D) ≡ conv(x, weight + scale·D). bias_delta is a
        // per-out-channel additive term (NCHW → broadcast over H,W).
        if (!loras.empty()) {
            for (const auto& l : loras) {
                if (l.D.defined()) {
                    const auto delta_weight = channels_last
                        ? l.D.contiguous(at::MemoryFormat::ChannelsLast) : l.D;
                    auto delta = at::conv2d(conv_input, delta_weight, /*bias=*/{},
                                            {stride_, stride_}, {padding_, padding_},
                                            {dilation_, dilation_}, groups_);
                    if (l.scale != 1.0f) delta.mul_(l.scale);
                    if (delta.scalar_type() != out.scalar_type())
                        delta = delta.to(out.scalar_type());
                    out.add_(delta);
                }
                if (l.bias_delta.defined()) {
                    auto bd = l.bias_delta;
                    if (l.scale != 1.0f) bd = bd * l.scale;
                    if (bd.scalar_type() != out.scalar_type())
                        bd = bd.to(out.scalar_type());
                    out.add_(bd.view({1, -1, 1, 1}));
                }
            }
        }
        // Training adapter for this step (none on every inference path).
        if (const auto* adapter = train::AdapterScope::find(this))
            out = train::apply_conv_adapter(*adapter, conv_input, out, stride_, padding_, dilation_);
        return out;
    }

    // ---- FP8 ([sdxl] fp8_conv) ----
    // The promoted master holds this convolution as e4m3 `weight_fp8` [Cout, k, k, Cin]
    // with per-output-channel fp32 `weight_scale` [Cout] (sdxl_fp8_conv_selected), and no
    // `weight`. Shaped as such before the load, as LinearImpl::prepare_fp8_shell, so the
    // load is a straight fp8 copy.
    // int8 ([sdxl] fp8_conv_format = int8): s8 `weight_int8` in place of `weight_fp8`, the
    // same layout and scales; the member weight_fp8 holds either.
    void prepare_fp8_shell(bool int8 = false) {
        if (fp8_) return;
        if (!fp8_registered_) {
            const auto k = kernel_size_;
            weight_fp8 = register_buffer(int8 ? "weight_int8" : "weight_fp8", construction_empty(
                {out_channels_, k, k, in_channels_ / groups_},
                torch::TensorOptions().dtype(int8 ? torch::kChar : torch::kFloat8_e4m3fn)));
            weight_scale = register_buffer("weight_scale", construction_empty(
                {out_channels_}, torch::TensorOptions().dtype(torch::kFloat32)));
            fp8_registered_ = true;
            fp8_int8_ = int8;
        }
        bind_inference_tensor(weight, construction_empty({0}, weight.options()));
        fp8_ = true;
    }
    // Whether the shell's weight is s8 (its input must be too: GroupNorm writes either).
    bool fp8_int8() const { return fp8_int8_; }
    bool fp8_ready() const { return fp8_ && weight_fp8.defined() && weight_fp8.numel() > 0; }

    // Whether forward_fp8 may take this input: an fp8 weight, fp16 activations and bias,
    // no at-output LoRA, no training adapter or graph, and everything sdxl_fp8::conv checks
    // of the geometry and the card (so it never refuses an admitted call).
    // up_h/up_w (> 0): the input is read nearest-upsampled to that size (forward_fp8's).
    bool fp8_forward_eligible(const torch::Tensor& input, int64_t up_h = 0, int64_t up_w = 0) const {
        if (!fp8_ready() || !loras.empty() || groups_ != 1 || dilation_ != 1 || !(input.is_cuda() || input.is_meta())
            || input.dim() != 4 || input.scalar_type() != at::kHalf || (bias.defined() && bias.scalar_type() != at::kHalf)
            || (at::GradMode::is_enabled() && input.requires_grad()) || train::AdapterScope::find(this))
            return false;
        if (input.size(0) <= 0 || input.size(1) != in_channels_ || in_channels_ % 64 || out_channels_ % 8
            || stride_ <= 0 || padding_ < 0 || kernel_size_ * kernel_size_ * in_channels_ > INT32_MAX
            || input.size(2) > INT32_MAX || input.size(3) > INT32_MAX || up_h < 0 || up_w < 0
            || (up_h > 0) != (up_w > 0) || up_h > INT32_MAX || up_w > INT32_MAX)
            return false;
        const auto gh = up_h > 0 ? up_h : input.size(2), gw = up_w > 0 ? up_w : input.size(3);
        const auto oh = (gh + 2 * padding_ - kernel_size_) / stride_ + 1;
        const auto ow = (gw + 2 * padding_ - kernel_size_) / stride_ + 1;
        if (oh <= 0 || ow <= 0 || input.size(0) * oh * ow > INT32_MAX) return false;
        // The card: a metadata replay inside a planning scope asks the scope's card (as
        // has_fp8_tensorcores does for Meta); outside one there is no card to ask, and the
        // shell exists only where the load kept it, a card with e4m3 tensor cores.
        return (input.is_meta() && !MetaOperatorPlanningScope::current()) || fp8::has_fp8_tensorcores(input.device());
    }

    // The fp8 weight as a dense one of `dtype`, [Cout, Cin, k, k] in channels-last strides.
    torch::Tensor fp8_dense_weight(c10::ScalarType dtype) const {
        return (weight_fp8.to(torch::kFloat32) * weight_scale.view({-1, 1, 1, 1}))
            .permute({0, 3, 1, 2}).to(dtype);
    }

    // conv(x) (+ bias) (+ residual), x the e4m3 channels-last input with its one fp32 scale
    // (group_norm_silu_nhwc_fp8's output), on the hand-written implicit GEMM; fp16
    // channels-last out. The caller checks fp8_forward_eligible. Metadata allocates the same.
    // up_h/up_w (> 0): x is read nearest-upsampled to that size (no upsampled tensor).
    torch::Tensor forward_fp8(const torch::Tensor& x_fp8, const torch::Tensor& x_scale,
                              const torch::Tensor& residual = {}, int64_t up_h = 0, int64_t up_w = 0) {
        const auto gh = up_h > 0 ? up_h : x_fp8.size(2), gw = up_w > 0 ? up_w : x_fp8.size(3);
        const auto oh = (gh + 2 * padding_ - kernel_size_) / stride_ + 1;
        const auto ow = (gw + 2 * padding_ - kernel_size_) / stride_ + 1;
        auto out = at::empty({x_fp8.size(0), out_channels_, oh, ow}, x_fp8.options().dtype(at::kHalf),
                             at::MemoryFormat::ChannelsLast);
        if (x_fp8.is_meta()) return out;
        if (!sdxl_fp8::conv(x_fp8, x_scale, weight_fp8, weight_scale, bias, residual, stride_, padding_, out, up_h,
                            up_w))
            throw std::logic_error("fp8 convolution: the kernel refused operands fp8_forward_eligible admitted");
        return out;
    }

    // Back to a dense `weight` of `dt` (a card without e4m3 tensor cores, a training
    // step), dropping the fp8 copies, as LinearImpl::expand_fp8_to_dense.
    void expand_fp8_to_dense(c10::ScalarType dt) {
        if (!fp8_ready()) return;
        torch::NoGradGuard no_grad;
        const auto device = weight_fp8.device();
        torch::Tensor dense;
        {
            fb::LifetimeScope final_storage(fb::Lifetime::Weights);
            dense = at::empty({out_channels_, in_channels_ / groups_, kernel_size_, kernel_size_},
                              weight_fp8.options().dtype(dt), at::MemoryFormat::ChannelsLast);
        }
        {
            fb::LifetimeScope conversion(fb::Lifetime::Workspace);
            dense.copy_(fp8_dense_weight(dt));
        }
        bind_inference_tensor(weight, dense);
        // (set_data through bind_inference_tensor: the buffer map holds these tensors.)
        bind_inference_tensor(weight_fp8, torch::empty({0}, weight_fp8.options().device(device)));
        bind_inference_tensor(weight_scale, torch::empty({0}, torch::TensorOptions()
                                                    .dtype(torch::kFloat32).device(device)));
        fp8_ = false;
    }
    bool is_fp8() const { return fp8_; }

    ~Conv2dImpl() override {
        // (Only a convolution with fp8 buffers can have warned: every other one -- every
        // family's -- skips the lock.)
        if (!fp8_registered_) return;
        auto&& [mu, said] = fallback_warned_();
        std::lock_guard lock(mu);
        said.erase(this);
    }
    // The convolutions that have warned of an fp8 fallback (forward). Never destroyed: a
    // module destroyed during static destruction at exit must not find them gone.
    static std::pair<std::mutex&, std::set<const void*>&> fallback_warned_() {
        static auto* mu = new std::mutex;
        static auto* said = new std::set<const void*>;
        return {*mu, *said};
    }

    torch::Tensor weight;
    torch::Tensor bias;
    torch::Tensor weight_fp8, weight_scale;   // [sdxl] fp8_conv (prepare_fp8_shell)
    std::vector<LinearImpl::LoraRec> loras;   // at-output conv LoRA deltas
    int64_t in_channels_, out_channels_, kernel_size_;
    int64_t stride_, padding_, dilation_, groups_;
    bool with_bias_;
    bool fp8_ = false, fp8_registered_ = false, fp8_int8_ = false;
};
TORCH_MODULE(Conv2d);

// ---------- LayerNorm ----------
struct LayerNormImpl : torch::nn::Cloneable<LayerNormImpl> {
    LayerNormImpl(std::vector<int64_t> normalized_shape,
                  double eps = 1e-5, bool affine = true)
        : normalized_shape_(std::move(normalized_shape)), eps_(eps), affine_(affine)
    {
        LayerNormImpl::reset();
    }

    LayerNormImpl(int64_t normalized_dim, double eps = 1e-5, bool affine = true)
        : LayerNormImpl(std::vector<int64_t>{normalized_dim}, eps, affine) {}

    void reset() override {
        if (affine_) {
            weight = register_parameter("weight", construction_empty(normalized_shape_), /*requires_grad=*/false);
            bias   = register_parameter("bias",   construction_empty(normalized_shape_), /*requires_grad=*/false);
        } else {
            weight = register_parameter("weight", {}, /*requires_grad=*/false);
            bias   = register_parameter("bias",   {}, /*requires_grad=*/false);
        }
    }

    torch::Tensor forward(const torch::Tensor& input) {
        // A recorded graph takes the operator below on Meta as well: its Meta
        // kernel mirrors the same storage and, unlike this shortcut, is
        // differentiable.
        if (input.is_meta() && !(at::GradMode::is_enabled() && input.requires_grad())) {
            const auto contiguous = input.contiguous();
            const auto output = at::empty(contiguous.sizes(), contiguous.options());
            int64_t columns = 1;
            for (const auto n : normalized_shape_) columns *= n;
            const auto options = input.options().dtype(input.scalar_type() == at::kDouble ? at::kDouble : at::kFloat);
            [[maybe_unused]] const auto mean = at::empty({input.numel() / columns}, options);
            [[maybe_unused]] const auto rstd = at::empty({input.numel() / columns}, options);
            return output;
        }

        if (loras.empty())
            return at::layer_norm(input, normalized_shape_, weight, bias, eps_,
                                  /*cudnn_enable=*/true);
        // At-output Norm LoRA (kohya/LyCORIS w_norm/b_norm → Forge "diff" on the
        // affine params): w' = weight + Σ scaleᵢ·Dᵢ, b' = bias + Σ scaleᵢ·bias_deltaᵢ.
        auto w = weight, b = bias;
        for (const auto& l : loras) {
            if (l.D.defined()) {
                auto d = l.scale != 1.0f ? l.D * l.scale : l.D;
                w = w.defined() ? w + d.to(w.scalar_type()) : d;
            }
            if (l.bias_delta.defined()) {
                auto bd = l.scale != 1.0f ? l.bias_delta * l.scale : l.bias_delta;
                b = b.defined() ? b + bd.to(b.scalar_type()) : bd;
            }
        }
        return at::layer_norm(input, normalized_shape_, w, b, eps_,
                              /*cudnn_enable=*/true);
    }

    // forward() with the dynamic fp8 quantise of its output folded in, for linears that take
    // a quantised activation (LinearImpl::takes_quantized): fp8::layer_norm_dynamic, no fp16
    // output. Inference only, where fp8_eligible holds.
    bool fp8_eligible(const torch::Tensor& input) const {
        if (!loras.empty() || !affine_ || normalized_shape_.size() != 1 || !weight.defined() || !bias.defined())
            return false;
        const int64_t C = normalized_shape_[0];
        return (input.is_cuda() || input.is_meta()) && input.dim() >= 2 && input.scalar_type() == at::kHalf
            && input.is_contiguous() && input.size(-1) == C && C % 8 == 0 && C <= 2048 && input.numel() > 0
            && weight.scalar_type() == at::kHalf && bias.scalar_type() == at::kHalf
            && weight.is_contiguous() && bias.is_contiguous()
            && !(at::GradMode::is_enabled() && input.requires_grad())
            && (input.is_meta() || reinterpret_cast<std::uintptr_t>(input.const_data_ptr()) % 16 == 0);
    }
    // int8: s8 rows for an s8 consumer (fp8::layer_norm_rows_s8) instead of e4m3.
    LinearImpl::QuantAct forward_fp8(const torch::Tensor& input, bool int8 = false) {
        auto q = int8 ? fp8::layer_norm_rows_s8(input, weight, bias, eps_)
                      : fp8::layer_norm_dynamic(input, weight, bias, eps_);
        LinearImpl::QuantAct act;
        act.x_fp8 = q.x_fp8;
        act.x_scale = q.scale;
        act.sizes = input.sizes().vec();
        act.work_dt = at::kHalf;
        return act;
    }

    torch::Tensor weight;
    torch::Tensor bias;
    std::vector<LinearImpl::LoraRec> loras;   // at-output affine (w_norm/b_norm) deltas
    std::vector<int64_t> normalized_shape_;
    double eps_;
    bool affine_;
};
TORCH_MODULE(LayerNorm);

// ---------- GroupNorm ----------
struct GroupNormImpl : torch::nn::Cloneable<GroupNormImpl> {
    GroupNormImpl(int64_t num_groups, int64_t num_channels,
                  double eps = 1e-5, bool affine = true)
        : num_groups_(num_groups), num_channels_(num_channels),
          eps_(eps), affine_(affine)
    {
        GroupNormImpl::reset();
    }

    void reset() override {
        if (affine_) {
            weight = register_parameter("weight", construction_empty({num_channels_}), /*requires_grad=*/false);
            bias   = register_parameter("bias",   construction_empty({num_channels_}), /*requires_grad=*/false);
        } else {
            weight = register_parameter("weight", {}, /*requires_grad=*/false);
            bias   = register_parameter("bias",   {}, /*requires_grad=*/false);
        }
    }

    bool uses_nhwc(const torch::Tensor& input) const {
        if (!(input.is_cuda() || input.is_meta()) || input.dim() != 4 ||
            !input.numel() || !input.is_contiguous(at::MemoryFormat::ChannelsLast) ||
            (input.scalar_type() != at::kHalf && input.scalar_type() != at::kBFloat16) ||
            !loras.empty()) return false;
        for (const auto& parameter : {weight, bias})
            if (parameter.defined() && (parameter.scalar_type() != input.scalar_type() ||
                !parameter.is_contiguous())) return false;
        return true;
    }

    torch::Tensor forward_silu(const torch::Tensor& input) {
        // (A training step records the kernel's backward.)
        if (uses_nhwc(input))
            return train::group_norm_nhwc_recorded(input, weight, bias, num_groups_, eps_, true);
        return at::silu(forward(input));
    }

    // forward_silu written as e4m3 with one fp32 scale (group_norm_silu_nhwc_fp8), for an
    // fp8 convolution (Conv2dImpl::forward_fp8). Inference only, where uses_nhwc holds.
    std::pair<torch::Tensor, torch::Tensor> forward_silu_fp8(const torch::Tensor& input, bool int8 = false) {
        return fused::group_norm_silu_nhwc_fp8(input, weight, bias, num_groups_, eps_, int8);
    }

    torch::Tensor forward(const torch::Tensor& input) {
        if (uses_nhwc(input))
            return train::group_norm_nhwc_recorded(input, weight, bias, num_groups_, eps_, false);
        // (As LayerNorm above: a recorded graph uses the differentiable operator.)
        if (input.is_meta() && !(at::GradMode::is_enabled() && input.requires_grad())) {
            const auto contiguous = input.contiguous();
            const auto output = at::empty(contiguous.sizes(), contiguous.options());
            const auto n = input.size(0), c = input.size(1);
            [[maybe_unused]] const auto mean = at::empty({n, num_groups_}, input.options());
            [[maybe_unused]] const auto rstd = at::empty({n, num_groups_}, input.options());
            const auto options = input.options().dtype(input.scalar_type() == at::kDouble ? at::kDouble : at::kFloat);
            std::vector<at::Tensor> scratch;
            if (input.scalar_type() == at::kHalf || input.scalar_type() == at::kBFloat16) {
                scratch.push_back(at::empty({n, num_groups_}, options));
                scratch.push_back(at::empty({n, num_groups_}, options));
            }
            if (input.numel() / (n * c) > 1 && affine_) {
                scratch.push_back(at::empty({n, c}, options));
                scratch.push_back(at::empty({n, c}, options));
            }
            return output;
        }

        // The metadata branch above declares the contiguous native group-norm
        // kernel and its scratch. A preceding convolution may now publish
        // NHWC storage; do not let backend layout selection silently switch
        // to a different scratch/output contract during execution.
        const auto normalized = input.is_cuda() ? input.contiguous() : input;
        if (loras.empty())
            return at::group_norm(normalized, num_groups_, weight, bias, eps_,
                                  /*cudnn_enabled=*/true);
        // At-output Norm LoRA (w_norm/b_norm → Forge "diff" on the affine params).
        auto w = weight, b = bias;
        for (const auto& l : loras) {
            if (l.D.defined()) {
                auto d = l.scale != 1.0f ? l.D * l.scale : l.D;
                w = w.defined() ? w + d.to(w.scalar_type()) : d;
            }
            if (l.bias_delta.defined()) {
                auto bd = l.scale != 1.0f ? l.bias_delta * l.scale : l.bias_delta;
                b = b.defined() ? b + bd.to(b.scalar_type()) : bd;
            }
        }
        return at::group_norm(normalized, num_groups_, w, b, eps_,
                              /*cudnn_enabled=*/true);
    }

    torch::Tensor weight;
    torch::Tensor bias;
    std::vector<LinearImpl::LoraRec> loras;   // at-output affine (w_norm/b_norm) deltas
    int64_t num_groups_, num_channels_;
    double eps_;
    bool affine_;
};
TORCH_MODULE(GroupNorm);

// ---------- Embedding ----------
struct EmbeddingImpl : torch::nn::Cloneable<EmbeddingImpl> {
    EmbeddingImpl(int64_t num_embeddings, int64_t embedding_dim)
        : num_embeddings_(num_embeddings), embedding_dim_(embedding_dim)
    {
        EmbeddingImpl::reset();
    }

    void reset() override {
        weight = register_parameter(
            "weight", construction_empty({num_embeddings_, embedding_dim_}), /*requires_grad=*/false);
    }

    torch::Tensor forward(const torch::Tensor& input) {
        return at::embedding(weight, input,
                             /*padding_idx=*/-1,
                             /*scale_grad_by_freq=*/false,
                             /*sparse=*/false);
    }

    torch::Tensor weight;
    int64_t num_embeddings_, embedding_dim_;
};
TORCH_MODULE(Embedding);

}  // namespace foxburrow::nn
