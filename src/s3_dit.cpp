#include "foxburrow/s3_dit.hpp"
#include "foxburrow/weight_source.hpp"
#include "foxburrow/runtime_tuning.hpp"   // block_probe diagnostic gate

#include "foxburrow/dit_common.hpp"

#include "foxburrow/block_prefetcher.hpp"
#include "foxburrow/fp8_native.hpp"
#include "foxburrow/state_dict_loader.hpp"
#include "foxburrow/stage_bus.hpp"   // add_lora_apply_us (at-output LoRA timing)

#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <atomic>
#include <cmath>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace foxburrow {

bool zdit_is_streamable_param(const std::string& name) {
    return name.rfind("layers.", 0) == 0
        || name.rfind("noise_refiner.", 0) == 0
        || name.rfind("context_refiner.", 0) == 0;
}

namespace {

// One LoRA target: maps a key suffix in the LoRA file to a parameter inside
// a freshly-loaded ZBlock, optionally addressing a contiguous row range of the
// output dimension (used to splice to_q/to_k/to_v deltas into the fused qkv).
struct LoraTargetMap {
    const char* lora_suffix;     // appears after the block prefix in the LoRA file
    const char* block_param;     // name in block.named_parameters()
    int row_offset;              // 0 = full tensor; >=0 = slice along dim 0
    int row_size;                // 0 = use full out dim; else this many rows
};

// Layout of LoRA targets for a Z-Image S3-DiT main block. `dim` = hidden = 3840.
// to_q/to_k/to_v all map into the fused attention.qkv.weight rows. Order
// matches ZAttention::forward's `qkv_out.chunk(3, dim=-1)` (Q, K, V).
std::array<LoraTargetMap, 8> zimage_block_lora_targets(int dim) {
    return {{
        {"adaLN_modulation.0", "adaln.weight",           0,      0    },
        {"feed_forward.w1",    "feed_forward.w1.weight", 0,      0    },
        {"feed_forward.w2",    "feed_forward.w2.weight", 0,      0    },
        {"feed_forward.w3",    "feed_forward.w3.weight", 0,      0    },
        {"attention.to_out.0", "attention.out.weight",   0,      0    },
        {"attention.to_q",     "attention.qkv.weight",   0,      dim  },
        {"attention.to_k",     "attention.qkv.weight",   dim,    dim  },
        {"attention.to_v",     "attention.qkv.weight",   2 * dim, dim },
    }};
}

// Read a tensor entry from the LoRA file to a CPU tensor in fp32.
// Returns an undefined tensor if the key is missing.
torch::Tensor lora_get_f32(const WeightSource& f, const std::string& key) {
    auto entry = f.get(key);
    if (!entry) return {};
    auto t = f.materialize(key);
    return t.to(torch::kFloat32);
}

// Apply one LoRA to one block. Skips silently if the LoRA doesn't target
// this prefix (e.g. refiner blocks for a layers-only LoRA). Since
// MXFP8 was removed, only the bf16 baked path runs in practice — the
// fp8 install no longer fires from stream_load_block, so weight_fp8
// stays empty and `fp8_active` evaluates false below. The at-output
// branch is kept as scaffolding in case a future fp8 install path
// returns; it's a no-op on the current hot path.
void apply_one_zimage_lora_to_block(torch::nn::Module& block,
                                    const std::string& lora_block_prefix,
                                    const WeightSource& lora_file,
                                    float user_scale,
                                    torch::Device device,
                                    int dim,
                                    const std::string& lora_name)
{
    torch::NoGradGuard ng;
    // Accrue the time spent applying this LoRA to this block (validate + materialize + bake) into the
    // stage's at-output LoRA total — flushed as one APPLY_LORA row by stage_dit_sample. Covers every
    // return path (skips included), so the row reflects all LoRA work the DiT forward did.
    struct LoraApplyTimer {
        std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
        ~LoraApplyTimer() {
            foxburrow::add_lora_apply_us(std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - t0).count());
        }
    } _lora_timer;
    // Build a name -> tensor lookup on the block once.
    std::unordered_map<std::string, torch::Tensor*> block_params;
    for (auto& kv : block.named_parameters(/*recurse=*/true)) {
        if (kv.value().defined() && kv.value().numel() > 0) {
            block_params.emplace(kv.key(), &kv.value());
        }
    }
    // ALSO build a module-path → LinearImpl* map so the fp8 at-output
    // path can find the right submodule. The param key
    // "attention.qkv.weight" maps to module path "attention.qkv".
    std::unordered_map<std::string, foxburrow::nn::LinearImpl*> linears;
    for (auto& mk : block.named_modules()) {
        if (auto* lin = mk.value()->as<foxburrow::nn::LinearImpl>()) {
            linears.emplace(mk.key(), lin);
        }
    }

    auto fmt_sizes = [](c10::IntArrayRef s) {
        std::string r = "[";
        for (auto i = 0u; i < s.size(); ++i) {
            if (i) r += ',';
            r += std::to_string(s[i]);
        }
        return r + "]";
    };

    // ALL-OR-NOTHING (two-phase). A partially-applied LoRA — some of the 8
    // targets bound, some skipped — leaves the block in an inconsistent state
    // that produced exploding activations (attn_out std ~1e4-1e5) and crashed
    // the daemon. The classic trigger is a streamed block whose param was not
    // yet materialized at apply time → dst is empty ([]) → the per-target
    // `continue` silently dropped just that target. So: VALIDATE every target
    // first, mutate NOTHING; only if all that the LoRA defines for this block
    // bind cleanly do we apply. If any defined target fails to bind, skip the
    // WHOLE block's LoRA and run clean base (numerically stable, valid image).
    struct PendingTarget {
        const LoraTargetMap* tgt;
        torch::Tensor A, B;            // CPU fp32
        float scale;
        torch::Tensor dst;            // bf16-baked path — held BY VALUE (a
                                      // reference to the weight's storage) so a
                                      // concurrent set_data/free of the module
                                      // slot can't pull the storage out from
                                      // under the apply (no UAF → no 0-dim
                                      // slice throw, no SIGSEGV).
        foxburrow::nn::LinearImpl* lin;  // fp8 at-output path (or null)
        bool fp8;
    };
    std::vector<PendingTarget> pending;
    pending.reserve(8);
    bool ok = true;
    std::string fail_reason;

    for (const auto& tgt : zimage_block_lora_targets(dim)) {
        const std::string base_key = lora_block_prefix + tgt.lora_suffix;
        auto A = lora_get_f32(lora_file, base_key + ".lora_A.weight");
        auto B = lora_get_f32(lora_file, base_key + ".lora_B.weight");
        // If neither factor is present, this LoRA simply doesn't target this
        // slot — that's fine (not every LoRA touches every projection); skip
        // WITHOUT failing the block. But if exactly one is present, the file is
        // malformed for this target → fail the block.
        if (!A.defined() && !B.defined()) continue;
        if (!A.defined() || !B.defined()) {
            ok = false;
            fail_reason = base_key + " (only one of lora_A/lora_B present)";
            break;
        }

        const int64_t rank = A.size(0);  // [rank, in]
        float alpha = static_cast<float>(rank);
        if (auto alpha_e = lora_file.get(base_key + ".alpha")) {
            auto a = lora_file.materialize(base_key + ".alpha").to(torch::kFloat32);
            alpha = a.item<float>();
        }
        const float scale = (alpha / static_cast<float>(rank)) * user_scale;

        auto it = block_params.find(tgt.block_param);
        // Capture the weight BY VALUE — `dst` is now an independent reference
        // to the param's storage, so even if the streaming loader re-seats the
        // module slot (set_data) or the allocator frees the old block between
        // here and the phase-B mutate, OUR handle keeps that storage alive and
        // valid. This is what makes the apply race-immune (the prior pointer
        // captured the slot, not the storage, and could dangle).
        torch::Tensor dst = (it != block_params.end()) ? *it->second : torch::Tensor{};
        // The empty/not-yet-materialized trap: require a real 2-D resident dst.
        if (!dst.defined() || dst.dim() != 2
            || dst.numel() == 0 || dst.device() != device) {
            ok = false;
            fail_reason = std::string(tgt.block_param) + " dst="
                + (dst.defined() ? fmt_sizes(dst.sizes()) : std::string("<missing>"))
                + " not a resident 2-D weight on " + device.str();
            break;
        }

        // Look up the parent LinearImpl. block_param is e.g.
        // "attention.qkv.weight" → strip ".weight" → "attention.qkv".
        foxburrow::nn::LinearImpl* lin = nullptr;
        {
            std::string parent = tgt.block_param;
            constexpr const char* kSuf = ".weight";
            const size_t suf_len = std::char_traits<char>::length(kSuf);
            if (parent.size() > suf_len
                && parent.compare(parent.size() - suf_len, suf_len, kSuf) == 0)
            {
                parent.resize(parent.size() - suf_len);
            }
            auto lit = linears.find(parent);
            if (lit != linears.end()) lin = lit->second;
        }
        const bool fp8_active = (lin != nullptr)
            && lin->weight_fp8.defined() && lin->weight_fp8.numel() > 0;

        // Shape contract check (no mutation): the baked delta is B@A =
        // [B.size(0), A.size(1)]. For a sliced target it must be
        // [row_size, dst.cols]; for full it must equal dst exactly.
        const int64_t d0 = B.size(0), d1 = A.size(1);
        bool shape_ok;
        if (tgt.row_size > 0) {
            shape_ok = (d0 == tgt.row_size && d1 == dst.size(1)
                        && tgt.row_offset + tgt.row_size <= dst.size(0));
        } else {
            shape_ok = (d0 == dst.size(0) && d1 == dst.size(1));
        }
        if (!shape_ok) {
            ok = false;
            fail_reason = base_key + " delta=[" + std::to_string(d0) + ","
                + std::to_string(d1) + "] vs dst=" + fmt_sizes(dst.sizes())
                + (tgt.row_size > 0 ? " (sliced rows "
                    + std::to_string(tgt.row_offset) + ":"
                    + std::to_string(tgt.row_offset + tgt.row_size) + ")" : "");
            break;
        }

        pending.push_back({&tgt, std::move(A), std::move(B), scale, std::move(dst), lin, fp8_active});
    }

    if (!ok) {
        spdlog::warn("zimage LoRA '{}' block '{}': target failed to bind ({}); "
                     "skipping this LoRA for the block (running clean base) to "
                     "avoid a partial-LoRA explosion",
                     lora_name, lora_block_prefix, fail_reason);
        return;
    }

    // Phase B: every defined target validated — apply them all.
    //
    // CRASH-PROOFING (prime directive: the daemon NEVER crashes). Phase A
    // validated each dst as a resident 2-D weight, but the param tensors live
    // inside the ZBlock module and the streaming prefetcher / stream_unload run
    // on other threads. In the window between validate and mutate, a concurrent
    // reload/unload of this block can re-seat dst (set_data) to a 0-dim/CPU
    // placeholder — which made dst.slice() throw "slice() cannot be applied to
    // a 0-dim tensor" and, because the throw propagated out of the runner, the
    // bot's auto-resubmit turned a single failure into a service-wide crash
    // loop (addr2line confirmed the fault was this slice). So: re-check
    // writability immediately before each mutate AND wrap the whole apply in
    // try/catch. On ANY failure, abandon this block's LoRA and run clean base —
    // a valid un-LoRA'd block beats a dead daemon, and streamed blocks reload
    // fresh next step so any residual is transient.
    int applied = 0;
    try {
        for (auto& p : pending) {
            const auto& tgt = *p.tgt;
            auto& A = p.A;
            auto& B = p.B;
            const float scale = p.scale;

            if (p.fp8) {
                // AT-OUTPUT MODE (fp8 GEMM live). Store bf16 low-rank factors;
                // forward() folds them into the GEMM output.
                const auto run_dtype = p.lin->weight.scalar_type();
                foxburrow::nn::LinearImpl::LoraRec rec;
                rec.A = A.to(device).to(run_dtype);  // (r, in)
                rec.B = B.to(device).to(run_dtype);  // (out_full or row_size, r)
                rec.scale = scale;
                rec.row_offset = tgt.row_offset;
                rec.row_size   = tgt.row_size;
                p.lin->loras.push_back(std::move(rec));
                ++applied;
                continue;
            }

            // BF16 BAKED MODE. delta = scale * B @ A, cast to dst dtype, add in.
            // dst is held BY VALUE (a reference to the weight's storage), so
            // the storage stays alive for this whole apply even if the module
            // slot is re-seated concurrently — no UAF, no 0-dim slice.
            torch::Tensor& dst = p.dst;
            // Re-validate at the last possible moment (closes the race window
            // against a concurrent stream reload/unload of this block).
            if (!dst.defined() || dst.dim() != 2 || dst.numel() == 0
                || dst.device() != device) {
                throw std::runtime_error(
                    std::string(tgt.block_param) + " became non-resident ("
                    + (dst.defined() ? fmt_sizes(dst.sizes()) : std::string("<undef>"))
                    + ") between validate and apply");
            }
            auto A_gpu = A.to(device);
            auto B_gpu = B.to(device);
            auto delta = torch::matmul(B_gpu, A_gpu).mul_(scale).to(dst.scalar_type());
            if (tgt.row_size > 0) {
                dst.slice(0, tgt.row_offset, tgt.row_offset + tgt.row_size).add_(delta);
            } else {
                dst.add_(delta);
            }
            ++applied;
        }
    } catch (const std::exception& e) {
        // Drop any fp8 at-output recs we pushed so the block doesn't run a
        // partially-applied LoRA. (bf16 bakes already added in-place can't be
        // reverted, but a partial bake only degrades the image — it does NOT
        // crash.) Either way the daemon survives.
        for (auto& mk : block.named_modules()) {
            if (auto* lin = mk.value()->as<foxburrow::nn::LinearImpl>()) {
                lin->loras.clear();
            }
        }
        spdlog::error("zimage LoRA '{}' block '{}': apply aborted after {}/{} "
                      "targets ({}); running clean base — daemon protected",
                      lora_name, lora_block_prefix, applied, pending.size(),
                      e.what());
        return;
    }

    // One-time per-block per-LoRA log: how many of the (up to 8) targets bound.
    // All-or-nothing means this is either the full count this LoRA defines for
    // the block, or we returned early above — so a low number here that isn't 0
    // would be surprising and worth seeing at info level once.
    static thread_local std::unordered_set<std::string> logged;
    auto key = lora_name + "|" + lora_block_prefix;
    if (logged.find(key) == logged.end()) {
        // Bound the dedup set: lora_name is request-controlled, so over a
        // long daemon lifetime distinct names would grow it without limit.
        // Clearing on overflow just re-logs once after a reset — harmless.
        if (logged.size() >= 4096) logged.clear();
        spdlog::info("zimage LoRA '{}' bound {} target(s) to block '{}'",
                     lora_name, applied, lora_block_prefix);
        logged.insert(std::move(key));
    }
}

// Forward decl — defined below stream_load_block. Applies any Z-Image
// LoRAs that match the block's prefix; no-op for refiner blocks.
void apply_block_loras(torch::nn::Module& block,
                       const DiTStreamingSource& src,
                       const std::string& block_prefix);

// install_block_fp8_weights was the MXFP8 install hook; removed
// 2026-05-22 with the rest of the MXFP8 path. Per-tensor fp8 files
// go through the BlockPrefetcher's generic dequant-to-bf16 path now
// (the bf16 GEMM at B=1 beats per-tensor fp8 native on every card
// we ship, see foxburrow-fp8-native memory).

// Allocate fresh GPU storage on each param of `block` (using its current shape,
// which we preserve across the unload/load cycle), then load the actual weights
// from the safetensors source via load_state_dict.
void stream_load_block(torch::nn::Module& block,
                       const std::string& block_prefix,
                       const DiTStreamingSource& src)
{
    torch::NoGradGuard ng;
    // Phase 1: GPU storage for every defined param.
    for (auto& kv : block.named_parameters(/*recurse=*/true)) {
        auto& t = kv.value();
        if (!t.defined() || t.numel() == 0) continue;
        auto tdt = at::isFloatingType(t.scalar_type()) ? src.dtype : t.scalar_type();
        t.set_data(at::empty(t.sizes(),
                             at::TensorOptions().device(src.device).dtype(tdt)));
    }
    // Phase 2: per-param copy from pinned host → GPU.
    auto block_mapper = [&](const std::string& name) -> std::optional<std::string> {
        return src.mapper(block_prefix + name);
    };
    // NO CALLERS TODAY: every S3 block load goes through BlockPrefetcher
    // (configure_host with the master, or configure(path) without one). This
    // is kept as the depth-0 direct loader; if it is ever reached it MUST obey
    // the same rule as everything else -- open the file for THIS block, read,
    // drop, never hold it.
    TORCH_CHECK(!src.file.empty(), "s3 dit stream: no host master and no fallback path");
    auto fallback = SafetensorsFile::open(src.file);
    auto stats = load_state_dict(block, *fallback, block_mapper, src.device, src.dtype);

    // Phase 3 was the fp8-native promotion path. Removed 2026-05-22:
    // MXFP8 (the only fp8 path that beat bf16 GEMM in production) didn't
    // work correctly and was excised; per-tensor fp8 native is measurably
    // slower than bf16 at B=1 (see foxburrow-fp8-native memory). The
    // BlockPrefetcher's generic copy already dequants fp8 → bf16 in
    // Phase 2, so the Parameter slot is correct for at::linear.
    //
    // Diagnostic: if any param is missing, the streamed weights are partial
    // garbage — exactly the kind of bug that produces NaN cascades. Log loudly.
    if (!stats.missing.empty() || !stats.shape_mismatches.empty()) {
        static int warn_count = 0;
        if (warn_count < 5) {
            spdlog::warn("stream_load_block({}): missing={} mismatched={} bytes={:.1f}MB",
                         block_prefix, stats.missing.size(),
                         stats.shape_mismatches.size(),
                         stats.bytes_copied / (1024.0 * 1024.0));
            for (std::size_t i = 0; i < std::min<std::size_t>(3, stats.missing.size()); ++i) {
                spdlog::warn("    MISSING (mapped key): {}", stats.missing[i]);
            }
            for (std::size_t i = 0; i < std::min<std::size_t>(3, stats.shape_mismatches.size()); ++i) {
                spdlog::warn("    MISMATCH: {}", stats.shape_mismatches[i]);
            }
            ++warn_count;
        }
    }

    apply_block_loras(block, src, block_prefix);
}

// Public helper — apply Z-Image LoRAs to a block. Extracted from the
// streaming loader so the prefetcher path can call it after waiting on
// the async load event (LoRAs need the just-loaded weights present, then
// run a few small matmuls on the compute stream).
void apply_block_loras(torch::nn::Module& block,
                       const DiTStreamingSource& src,
                       const std::string& block_prefix)
{
    if (src.loras.empty() || block_prefix.rfind("layers.", 0) != 0) return;
    int dim = 0;
    for (auto& kv : block.named_parameters(/*recurse=*/true)) {
        if (kv.key() == "attention.qkv.weight" && kv.value().defined()) {
            dim = static_cast<int>(kv.value().size(0) / 3);
            break;
        }
    }
    if (dim <= 0) return;
    const std::string lora_prefix = "diffusion_model." + block_prefix;
    for (const auto& lora : src.loras) {
        apply_one_zimage_lora_to_block(block, lora_prefix, WeightSource(*lora.bag),
                                       lora.scale, src.device, dim, lora.name);
    }
}

// record_stream the consumer (compute) stream onto a GPU tensor's storage
// before its last reference is dropped. The block buffers are FILLED on the
// prefetcher's COPY stream and READ on the COMPUTE stream; the free we are
// about to trigger (by re-seating onto CPU storage) is observed by the caching
// allocator on whatever stream is current on this host thread, NOT the compute
// stream where the forward kernels may still be reading. Without this record,
// the allocator could hand this freed block back to the next copy-stream
// prefetch and the H→D would overwrite memory the compute stream is still
// reading (write-after-read / use-after-free). Recording the compute stream
// here makes the allocator defer reuse until the compute stream has passed the
// last enqueued read of this block. Changes no values; only the safe-reuse point.
static inline void record_compute_stream_(torch::Tensor& t) {
    if (!t.defined() || !t.is_cuda()) return;
    auto cs = at::cuda::getCurrentCUDAStream(t.device().index());
    c10::cuda::CUDACachingAllocator::recordStream(t.storage().data_ptr(), cs);
}

void stream_unload_block(torch::nn::Module& block) {
    torch::NoGradGuard ng;
    for (auto& kv : block.named_parameters(/*recurse=*/true)) {
        auto& t = kv.value();
        if (!t.defined() || t.numel() == 0) continue;
        // Pin the GPU storage to the compute stream before we drop it, so the
        // allocator won't recycle it under an in-flight forward read.
        record_compute_stream_(t);
        // Re-seat onto a lazy-mmap CPU tensor of the same shape. Lazy because
        // we never write to it, so no physical pages get committed. GPU storage
        // is released as soon as no other tensor references it.
        t.set_data(at::empty(t.sizes(),
                             at::TensorOptions().device(torch::kCPU).dtype(t.scalar_type())));
    }
    // Drop fp8-native scratch tensors held outside the Module machinery
    // (LinearImpl::weight_fp8 / weight_scale — see stream_load_block).
    for (auto& mk : block.named_modules()) {
        if (auto* lin = mk.value()->as<foxburrow::nn::LinearImpl>()) {
            record_compute_stream_(lin->weight_fp8);
            record_compute_stream_(lin->weight_scale);
            lin->weight_fp8         = torch::Tensor{};
            lin->weight_scale       = torch::Tensor{};
            lin->loras.clear();
        }
    }
}

}  // namespace

namespace {

constexpr int SEQ_MULTI_OF = 32;   // Pad caption sequence to multiples of 32 tokens

// 3-axis RoPE: precompute per-axis cos/sin tables (in fp32), then for each
// token's [time, h, w] position, gather and concat. Returns complex frequency
// table as parallel cos/sin tensors of shape [T_total, head_dim/2].
struct RopeTables {
    torch::Tensor cos_t, sin_t;   // [axis_lens[0], axes_dims[0]/2]
    torch::Tensor cos_h, sin_h;
    torch::Tensor cos_w, sin_w;
};

RopeTables build_rope_tables(const std::vector<int>& axes_dims,
                              const std::vector<int>& axes_lens,
                              double theta,
                              torch::Device device)
{
    // Match upstream Z-Image diffusers exactly: compute the frequency
    // basis in fp64, then cast to fp32 for storage. The fp32 path we
    // had previously accumulated enough cos/sin error at higher token
    // counts (2048² = 16k image tokens) that attention collapsed into
    // structured noise. The fp64 precompute fixes the high-resolution
    // case AND is cheap (one-shot per pipeline lifetime, small tables).
    auto build_one = [&](int dim, int seq_len) {
        auto inv_freq = torch::arange(0, dim, 2,
                                      torch::TensorOptions().dtype(torch::kFloat64).device(device))
                            .div(static_cast<double>(dim));
        inv_freq = torch::pow(theta, -inv_freq);   // [dim/2] fp64
        auto pos = torch::arange(seq_len,
                                 torch::TensorOptions().dtype(torch::kFloat64).device(device));
        auto freqs = pos.unsqueeze(1) * inv_freq.unsqueeze(0);  // [seq_len, dim/2] fp64
        // cos/sin in fp32 — same as upstream's `.float()` cast after
        // the fp64 outer product.
        return std::make_pair(freqs.cos().to(torch::kFloat32),
                              freqs.sin().to(torch::kFloat32));
    };
    RopeTables t;
    auto [c0, s0] = build_one(axes_dims[0], axes_lens[0]);
    auto [c1, s1] = build_one(axes_dims[1], axes_lens[1]);
    auto [c2, s2] = build_one(axes_dims[2], axes_lens[2]);
    t.cos_t = std::move(c0); t.sin_t = std::move(s0);
    t.cos_h = std::move(c1); t.sin_h = std::move(s1);
    t.cos_w = std::move(c2); t.sin_w = std::move(s2);
    return t;
}

// position_ids: [T_total, 3] long. Returns (cos, sin) each [T_total, head_dim/2].
std::pair<torch::Tensor, torch::Tensor>
gather_rope(const torch::Tensor& position_ids, const RopeTables& tbl) {
    auto idx_t = position_ids.select(1, 0);  // [T]
    auto idx_h = position_ids.select(1, 1);
    auto idx_w = position_ids.select(1, 2);
    auto cos_part_t = tbl.cos_t.index_select(0, idx_t);
    auto sin_part_t = tbl.sin_t.index_select(0, idx_t);
    auto cos_part_h = tbl.cos_h.index_select(0, idx_h);
    auto sin_part_h = tbl.sin_h.index_select(0, idx_h);
    auto cos_part_w = tbl.cos_w.index_select(0, idx_w);
    auto sin_part_w = tbl.sin_w.index_select(0, idx_w);
    auto cos = torch::cat({cos_part_t, cos_part_h, cos_part_w}, /*dim=*/-1);
    auto sin = torch::cat({sin_part_t, sin_part_h, sin_part_w}, /*dim=*/-1);
    return {cos, sin};
}

// Apply RoPE as complex multiplication on a [B, T, H, D] tensor.
// freqs_cos/sin: [T, D/2] in fp32. Returns same shape + dtype as input.
// Runs the rotation in fp32 (mirrors upstream's
// `torch.amp.autocast(enabled=False)` wrapper) because bf16 precision
// bleeds enough through the per-token complex multiply to corrupt
// attention at long sequences.
torch::Tensor apply_zrope(const torch::Tensor& x,
                          const torch::Tensor& cos,
                          const torch::Tensor& sin)
{
    const auto B = x.size(0);
    const auto T = x.size(1);
    const auto H = x.size(2);
    const auto D = x.size(3);
    const auto orig_dtype = x.scalar_type();
    auto x_fp32 = (orig_dtype == torch::kFloat32) ? x : x.to(torch::kFloat32);
    auto x_view = x_fp32.view({B, T, H, D / 2, 2});
    auto x_re = x_view.select(-1, 0);
    auto x_im = x_view.select(-1, 1);
    auto cos_b = cos.unsqueeze(0).unsqueeze(2);
    auto sin_b = sin.unsqueeze(0).unsqueeze(2);
    auto out_re = x_re * cos_b - x_im * sin_b;
    auto out_im = x_re * sin_b + x_im * cos_b;
    auto out = torch::stack({out_re, out_im}, /*dim=*/-1).view({B, T, H, D});
    return (orig_dtype == torch::kFloat32) ? out : out.to(orig_dtype);
}

}  // namespace

// ---------- Sinusoidal timestep embedding ----------
//
// Z-Image's TimestepEmbedder.forward(t) does sincos of `t * t_scale` where
// t_scale = 1000 (from config). The Z-Image pipeline passes a NORMALIZED
// timestep in [0,1] (computed as `(num_train - raw_t) / num_train` from the
// scheduler), so the default time_factor here is 1000 — scaling the [0,1]
// input back up to [0,1000] which matches what the model was trained on.
// (zimage_timestep_embedding moved to dit_common.hpp as sinusoidal_timestep_embedding —
// same body verbatim, so Z-Image stays bit-identical; it also gains the frequency cache.)

// ---------- ZAttention ----------
ZAttentionImpl::ZAttentionImpl(int hidden, int num_heads)
    : hidden_(hidden), num_heads_(num_heads), head_dim_(hidden / num_heads)
{
    if (hidden % num_heads != 0) throw std::invalid_argument("ZAttention: hidden % heads != 0");
    qkv = register_module("qkv", foxburrow::nn::Linear(hidden_, 3 * hidden_, /*bias=*/false));
    out = register_module("out", foxburrow::nn::Linear(hidden_, hidden_, /*bias=*/false));
    q_norm = register_module("q_norm", RMSNorm(head_dim_, /*eps=*/1e-5));
    k_norm = register_module("k_norm", RMSNorm(head_dim_, /*eps=*/1e-5));
}

torch::Tensor ZAttentionImpl::forward(const torch::Tensor& x,
                                      const torch::Tensor& cos,
                                      const torch::Tensor& sin,
                                      const torch::Tensor& attn_mask)
{
    const auto B = x.size(0);
    const auto T = x.size(1);
    auto qkv_out = qkv->forward(x);  // [B, T, 3H]
    auto chunks  = qkv_out.chunk(3, /*dim=*/-1);
    auto q = chunks[0].view({B, T, num_heads_, head_dim_});
    auto k = chunks[1].view({B, T, num_heads_, head_dim_});
    auto v = chunks[2].view({B, T, num_heads_, head_dim_});
    q = q_norm->forward(q);  // per-head RMSNorm
    k = k_norm->forward(k);
    q = apply_zrope(q, cos, sin);
    k = apply_zrope(k, cos, sin);
    // [B, T, H, D] -> [B, H, T, D]
    q = q.transpose(1, 2);
    k = k.transpose(1, 2);
    v = v.transpose(1, 2);

    std::optional<torch::Tensor> mask_opt;
    if (attn_mask.defined()) {
        // attn_mask [B, T] (true=keep) → additive [B, 1, 1, T] (0 / -inf)
        auto m = attn_mask.to(torch::kBool);
        auto add = torch::zeros({m.size(0), 1, 1, m.size(1)},
                                torch::TensorOptions().dtype(x.dtype()).device(x.device()));
        add.masked_fill_(~m.unsqueeze(1).unsqueeze(1),
                         -std::numeric_limits<float>::infinity());
        mask_opt = add;
    }

    auto attn = at::scaled_dot_product_attention(
        q, k, v, mask_opt, /*dropout_p=*/0.0, /*is_causal=*/false);


    attn = attn.transpose(1, 2).contiguous().view({B, T, num_heads_ * head_dim_});
    return out->forward(attn);
}

// ---------- ZFeedForward ----------
ZFeedForwardImpl::ZFeedForwardImpl(int dim, int intermediate) {
    w1 = register_module("w1", foxburrow::nn::Linear(dim, intermediate, /*bias=*/false));
    w2 = register_module("w2", foxburrow::nn::Linear(intermediate, dim, /*bias=*/false));
    w3 = register_module("w3", foxburrow::nn::Linear(dim, intermediate, /*bias=*/false));
}
torch::Tensor ZFeedForwardImpl::forward(const torch::Tensor& x) {
    return w2->forward(torch::silu(w1->forward(x)) * w3->forward(x));
}

// ---------- ZBlock ----------
ZBlockImpl::ZBlockImpl(int dim, int num_heads, int intermediate, bool modulation,
                       int adaln_in_dim)
    : modulation_(modulation), dim_(dim)
{
    attention       = register_module("attention",       ZAttention(dim, num_heads));
    feed_forward    = register_module("feed_forward",    ZFeedForward(dim, intermediate));
    attention_norm1 = register_module("attention_norm1", RMSNorm(dim, /*eps=*/1e-5));
    attention_norm2 = register_module("attention_norm2", RMSNorm(dim, /*eps=*/1e-5));
    ffn_norm1       = register_module("ffn_norm1",       RMSNorm(dim, /*eps=*/1e-5));
    ffn_norm2       = register_module("ffn_norm2",       RMSNorm(dim, /*eps=*/1e-5));
    if (modulation_) {
        // adaLN_modulation.0 = SiLU (no params).
        // adaLN_modulation.1 = Linear(adaln_in_dim -> 4*dim)  [in our keys it's stored as adaLN_modulation.0.weight]
        // The .0 in the safetensors key refers to the LINEAR layer (libtorch's Sequential indexing),
        // because there's no separate SiLU child registered — SiLU is just inlined. Confirm by
        // checking shapes: 15360 = 4 * 3840 ✓ matches.
        adaln = register_module("adaln", foxburrow::nn::Linear(adaln_in_dim, 4 * dim, /*bias=*/true));
    }
}

torch::Tensor ZBlockImpl::forward(const torch::Tensor& x,
                                  const torch::Tensor& cos,
                                  const torch::Tensor& sin,
                                  const torch::Tensor& adaln_input,
                                  const torch::Tensor& attn_mask)
{
    static std::atomic<int> trace_id{0};
    const int my_trace = trace_id.fetch_add(1);
    // Log first noise_refiner block (id 2) and a few main layers (id 4, 10, 25, 33).
    auto is_traced = [my_trace]() {
        return my_trace == 2 || my_trace == 4 || my_trace == 10 ||
               my_trace == 20 || my_trace == 30 || my_trace == 33;
    };
    auto log = [&](const char* label, const torch::Tensor& t) {
        if (!is_traced()) return;
        auto t32 = t.to(torch::kFloat32);
        spdlog::info("    trace[{}] {}: mean={:.3f} std={:.3f} min={:.3f} max={:.3f}",
                     my_trace, label,
                     t32.mean().item<float>(), t32.std().item<float>(),
                     t32.min().item<float>(), t32.max().item<float>());
    };

    if (modulation_) {
        // CRITICAL: Block's adaLN_modulation = Sequential(Linear) — NO SiLU.
        // (The safetensors key `layers.X.adaLN_modulation.0.weight` confirms
        // index 0 is the Linear, not a SiLU activation.) The FinalLayer has
        // its own SiLU; blocks do not.
        auto mod = adaln->forward(adaln_input);
        auto chunks = mod.unsqueeze(1).chunk(4, /*dim=*/-1);
        auto scale_msa = 1.0 + chunks[0];
        auto gate_msa  = torch::tanh(chunks[1]);
        auto scale_mlp = 1.0 + chunks[2];
        auto gate_mlp  = torch::tanh(chunks[3]);
        log("x_in",       x);
        log("scale_msa",  scale_msa);
        log("gate_msa",   gate_msa);

        auto pre_attn  = attention_norm1->forward(x);
        log("pre_attn_norm1", pre_attn);
        auto attn_in   = pre_attn * scale_msa;
        log("attn_in_scaled", attn_in);
        auto attn_out  = attention->forward(attn_in, cos, sin, attn_mask);
        log("attn_out", attn_out);
        auto post_an2  = attention_norm2->forward(attn_out);
        log("attn_post_norm2", post_an2);
        auto h = x + gate_msa * post_an2;
        log("h_after_attn", h);

        auto ffn_in   = ffn_norm1->forward(h) * scale_mlp;
        auto ffn_out  = feed_forward->forward(ffn_in);
        log("ffn_out", ffn_out);
        h = h + gate_mlp * ffn_norm2->forward(ffn_out);
        log("h_final", h);
        return h;
    } else {
        auto attn_out = attention->forward(attention_norm1->forward(x), cos, sin, attn_mask);
        auto h = x + attention_norm2->forward(attn_out);
        auto ffn_out = feed_forward->forward(ffn_norm1->forward(h));
        h = h + ffn_norm2->forward(ffn_out);
        return h;
    }
}

// ---------- ZFinalLayer ----------
ZFinalLayerImpl::ZFinalLayerImpl(int dim, int adaln_in_dim, int out_dim) {
    adaln  = register_module("adaln",  foxburrow::nn::Linear(adaln_in_dim, dim, /*bias=*/true));
    linear = register_module("linear", foxburrow::nn::Linear(dim, out_dim, /*bias=*/true));
}
torch::Tensor ZFinalLayerImpl::forward(const torch::Tensor& x,
                                       const torch::Tensor& adaln_input)
{
    auto scale = 1.0 + adaln->forward(torch::silu(adaln_input)).unsqueeze(1);
    // LayerNorm with elementwise_affine=False, shared with the Cosmos DiT via dit_common
    // (was hand-inlined here as centered.pow(2).mean(); the shared body spells the same
    // maths as var(unbiased=false), a <=1 ULP op-order shift on a non-bit-gated family).
    auto normed = layer_norm_no_affine(x);
    return linear->forward(normed * scale);
}

// ---------- ZTimeEmbedder ----------
ZTimeEmbedderImpl::ZTimeEmbedderImpl(int in_dim, int hidden, int out_dim) {
    mlp0 = register_module("mlp0", foxburrow::nn::Linear(in_dim, hidden, /*bias=*/true));
    mlp2 = register_module("mlp2", foxburrow::nn::Linear(hidden, out_dim, /*bias=*/true));
}
torch::Tensor ZTimeEmbedderImpl::forward(const torch::Tensor& t_freq) {
    return mlp2->forward(torch::silu(mlp0->forward(t_freq)));
}

// ---------- ZCapEmbedder ----------
ZCapEmbedderImpl::ZCapEmbedderImpl(int in_dim, int out_dim) {
    norm = register_module("norm", RMSNorm(in_dim, /*eps=*/1e-5));
    proj = register_module("proj", foxburrow::nn::Linear(in_dim, out_dim, /*bias=*/true));
}
torch::Tensor ZCapEmbedderImpl::forward(const torch::Tensor& cap) {
    return proj->forward(norm->forward(cap));
}

// ---------- S3DiT ----------
S3DiTImpl::~S3DiTImpl() = default;

S3DiTImpl::S3DiTImpl(int dim, int num_heads, int num_layers, int n_refiner_layers,
                     int intermediate, int in_channels, int patch_size,
                     int cap_feat_dim, int t_freq_dim, int adaln_in_dim,
                     double rope_theta,
                     std::vector<int> axes_dims, std::vector<int> axes_lens)
    : dim_(dim), num_heads_(num_heads), head_dim_(dim / num_heads),
      in_channels_(in_channels), patch_size_(patch_size),
      rope_theta_(rope_theta),
      axes_dims_(std::move(axes_dims)), axes_lens_(std::move(axes_lens))
{
    // x patch embedder: Linear(in_ch * patch_size * patch_size -> dim)
    const int patch_dim = in_channels * patch_size * patch_size;
    x_embedder = register_module("x_embedder",
        foxburrow::nn::Linear(patch_dim, dim, /*bias=*/true));
    x_pad_token = register_parameter("x_pad_token", torch::empty({1, dim}));

    cap_embedder = register_module("cap_embedder", ZCapEmbedder(cap_feat_dim, dim));
    cap_pad_token = register_parameter("cap_pad_token", torch::empty({1, dim}));

    t_embedder = register_module("t_embedder",
        ZTimeEmbedder(t_freq_dim, /*hidden=*/1024, /*out=*/adaln_in_dim));

    noise_refiner = register_module("noise_refiner", torch::nn::ModuleList());
    for (int i = 0; i < n_refiner_layers; ++i) {
        noise_refiner->push_back(ZBlock(dim, num_heads, intermediate, /*modulation=*/true, adaln_in_dim));
    }
    context_refiner = register_module("context_refiner", torch::nn::ModuleList());
    for (int i = 0; i < n_refiner_layers; ++i) {
        context_refiner->push_back(ZBlock(dim, num_heads, intermediate, /*modulation=*/false, adaln_in_dim));
    }
    layers = register_module("layers", torch::nn::ModuleList());
    for (int i = 0; i < num_layers; ++i) {
        layers->push_back(ZBlock(dim, num_heads, intermediate, /*modulation=*/true, adaln_in_dim));
    }

    // Final layer: out_dim = patch_dim = in_ch * p * p (16 * 2 * 2 = 64)
    final_layer = register_module("final_layer",
        ZFinalLayer(dim, adaln_in_dim, patch_dim));
}

// Note on safetensors loading:
//   The Comfy format ships keys like `layers.0.attention.qkv.weight` and
//   `layers.0.adaLN_modulation.0.weight`. To match our module names we use
//   load-time key remapping in the pipeline (state_dict_loader's mapper):
//     "adaLN_modulation.0.weight" → "adaln.weight"
//     "adaLN_modulation.0.bias"   → "adaln.bias"
//     "t_embedder.mlp.0.*"        → "t_embedder.mlp0.*"
//     "t_embedder.mlp.2.*"        → "t_embedder.mlp2.*"
//     "cap_embedder.0.*"          → "cap_embedder.norm.*"
//     "cap_embedder.1.*"          → "cap_embedder.proj.*"
//     "final_layer.adaLN_modulation.1.*" → "final_layer.adaln.*"

torch::Tensor S3DiTImpl::forward(const torch::Tensor& x,
                                 const torch::Tensor& t,
                                 const torch::Tensor& cap)
{
    // Inputs:
    //   x:   [B, 16, H, W]  noisy latents
    //   t:   [B]            timestep (will be embedded)
    //   cap: [B, T_cap, 2560]
    // Returns: [B, 16, H, W] velocity.

    const auto B   = x.size(0);
    const auto H   = x.size(2);
    const auto W   = x.size(3);
    const auto p   = patch_size_;
    const int  H_p = static_cast<int>(H / p);
    const int  W_p = static_cast<int>(W / p);
    const int  N_img = H_p * W_p;  // image tokens count
    const int  T_cap = static_cast<int>(cap.size(1));

    auto device = x.device();
    auto dtype  = x.dtype();

    // ---- 1) Patchify x and embed.
    // Per Z-Image diffusers: image (C, H, W) → patches (N, pH*pW*C) with
    // channel INNERMOST. Mirrors the reference einops:
    //   b c (h p1) (w p2) -> b (h w) (p1 p2 c)
    const int64_t C = x.size(1);
    auto x_view = x.view({B, C, H_p, p, W_p, p});            // [B, C, H_p, pH, W_p, pW]
    auto x_perm = x_view.permute({0, 2, 4, 3, 5, 1});         // [B, H_p, W_p, pH, pW, C]
    auto x_unf  = x_perm.contiguous().view({B, N_img, p * p * C});  // [B, N, 64]
    auto x_tok  = x_embedder->forward(x_unf);                 // [B, N, dim]
    {
        static int once = 0;
        if (once++ == 0) {
            auto x32 = x_tok.to(torch::kFloat32);
            spdlog::info("DiT stats: x_embedded mean={:.3f} std={:.3f} min={:.3f} max={:.3f}",
                         x32.mean().item<float>(), x32.std().item<float>(),
                         x32.min().item<float>(), x32.max().item<float>());
        }
    }

    // ---- 2) Embed cap.
    auto cap_tok = cap_embedder->forward(cap.to(dtype));  // [B, T_cap, dim]
    {
        static int once = 0;
        if (once++ == 0) {
            auto c32 = cap_tok.to(torch::kFloat32);
            auto cin32 = cap.to(torch::kFloat32);
            spdlog::info("DiT stats: cap_in    mean={:.3f} std={:.3f} min={:.3f} max={:.3f}",
                         cin32.mean().item<float>(), cin32.std().item<float>(),
                         cin32.min().item<float>(), cin32.max().item<float>());
            spdlog::info("DiT stats: cap_embed mean={:.3f} std={:.3f} min={:.3f} max={:.3f}",
                         c32.mean().item<float>(), c32.std().item<float>(),
                         c32.min().item<float>(), c32.max().item<float>());
        }
    }

    // ---- 3) Pad cap to next multiple of SEQ_MULTI_OF.
    const int T_cap_padded = ((T_cap + SEQ_MULTI_OF - 1) / SEQ_MULTI_OF) * SEQ_MULTI_OF;
    if (T_cap_padded > T_cap) {
        auto pad_count = T_cap_padded - T_cap;
        // cap_pad_token: [1, dim] -> [B, pad_count, dim]
        auto pad = cap_pad_token.unsqueeze(0).expand({B, pad_count, dim_}).to(dtype);
        cap_tok = torch::cat({cap_tok, pad}, /*dim=*/1);
    }
    // Image side: SEQ_MULTI_OF likely divides N_img already (64x64=4096).
    const int N_img_padded = ((N_img + SEQ_MULTI_OF - 1) / SEQ_MULTI_OF) * SEQ_MULTI_OF;
    if (N_img_padded > N_img) {
        auto pad_count = N_img_padded - N_img;
        auto pad = x_pad_token.unsqueeze(0).expand({B, pad_count, dim_}).to(dtype);
        x_tok = torch::cat({x_tok, pad}, /*dim=*/1);
    }

    // ---- 4) Build position ids and RoPE.
    auto opts_long = torch::TensorOptions().dtype(torch::kLong).device(device);
    // Per Tongyi-MAI / diffusers reference `_pad_with_ids`:
    //   REAL caption tokens [0..T_cap-1] → axis-0 positions 1..T_cap.
    //   PAD caption tokens [T_cap..T_cap_padded-1] → (0, 0, 0).
    //   Image tokens [0..N_img-1] → axis-0 = T_cap_padded + 1 (single
    //     shared value), axis-1 = h ∈ [0, H_p), axis-2 = w ∈ [0, W_p).
    //   Image pad tokens [N_img..N_img_padded-1] → (0, 0, 0).
    //
    // The earlier version put pad caption rows at positions
    // T_cap+1..T_cap_padded — non-zero positions caused real attention
    // mass to be allocated to padding via non-identity RoPE rotations.
    // At long image sequences this drift compounds and the model
    // produces structured-noise output.
    auto cap_pos = torch::zeros({T_cap_padded, 3}, opts_long);
    {
        auto col0 = cap_pos.select(1, 0);
        // Real cap rows: positions 1..T_cap. Pad rows stay at zero.
        auto idx = torch::arange(1, T_cap + 1, opts_long);
        col0.slice(0, 0, T_cap).copy_(idx);
    }
    auto img_pos = torch::zeros({N_img_padded, 3}, opts_long);
    {
        auto col0 = img_pos.select(1, 0);
        auto col1 = img_pos.select(1, 1);
        auto col2 = img_pos.select(1, 2);
        col0.slice(0, 0, N_img).fill_(T_cap_padded + 1);
        auto hs = torch::arange(H_p, opts_long).repeat_interleave(W_p);
        auto ws = torch::arange(W_p, opts_long).repeat(H_p);
        col1.slice(0, 0, N_img).copy_(hs);
        col2.slice(0, 0, N_img).copy_(ws);
        // image pad rows: (0, 0, 0).
    }

    // audit: RoPE tables depend ONLY on (axes_dims_, axes_lens_, rope_theta_, device) — all constant
    // across the denoise loop. Build once per distinct config and reuse, instead of rebuilding the
    // fp64 arange/pow/cos/sin tables every step. gather_rope below stays per-forward (cheap). The
    // cache is process-wide but keyed on the FULL config, so it never serves the wrong tables.
    static std::mutex s_rope_mu;
    static std::unordered_map<std::string, RopeTables> s_rope_cache;
    RopeTables rope;
    {
        // Keyed by STREAM as well as device.
        //
        // These tensors are produced by kernels enqueued on the building lane's
        // current stream. With parallel_stages > 1 two lanes share cuda:0 but
        // have different streams, so a device-only key let lane B take a cache
        // hit on tables whose build kernels are ordered only against lane A's
        // stream — a read-before-write with no fence between them. The tables
        // are small (cos/sin over the axis dims), so a per-stream copy is far
        // cheaper than the alternative of recording and waiting on an event.
        std::string key = std::to_string(device.is_cuda() ? device.index() : -1)
                        + "@" + std::to_string(
                              device.is_cuda()
                                  ? static_cast<long long>(
                                        c10::cuda::getCurrentCUDAStream(device.index()).id())
                                  : 0LL)
                        + "|" + std::to_string(rope_theta_);
        for (int d : axes_dims_) key += "|" + std::to_string(d);
        for (int l : axes_lens_) key += "#" + std::to_string(l);
        std::lock_guard<std::mutex> lk(s_rope_mu);
        auto it = s_rope_cache.find(key);
        if (it == s_rope_cache.end())
            it = s_rope_cache.emplace(std::move(key),
                     build_rope_tables(axes_dims_, axes_lens_, rope_theta_, device)).first;
        rope = it->second;
    }
    auto [cap_cos, cap_sin] = gather_rope(cap_pos, rope);
    auto [img_cos, img_sin] = gather_rope(img_pos, rope);

    // Per the DiffSynth reference, attention does NOT mask intra-sequence pads.
    // Pads are first-class tokens with the learned x_pad_token / cap_pad_token
    // features. The `attention_mask` in the reference is only used for
    // batch-level padding (different sequence lengths per batch item), which
    // doesn't apply at B=1. Pass {} so SDPA runs unmasked.
    auto opts_bool = torch::TensorOptions().dtype(torch::kBool).device(device);
    (void)opts_bool;
    torch::Tensor cap_mask, img_mask;

    // ---- 6) Timestep embedding → adaln conditioning.
    auto t_freq = sinusoidal_timestep_embedding(t, /*dim=*/256,
                                                /*max_period=*/10000.0, /*time_factor=*/1000.0);   // [B, 256] fp32
    t_freq = t_freq.to(dtype);
    auto adaln = t_embedder->forward(t_freq);                   // [B, adaln_in_dim]

    // ---- Prefetcher init (lazy, once per pipeline lifetime).
    // The prefetcher overlaps each block's H→D weight load with the
    // PREVIOUS block's forward compute. Without it, PCIe and SMs run
    // sequentially (one half-utilized while the other works).
    // FOXBURROW_PREFETCH_DEPTH=1 disables the overlap (1-block window
    // = legacy behavior); used by the benchmark to measure the
    // speedup attributable to prefetching.
    if (streamer_.enabled() && !prefetcher_) {
        prefetcher_ = std::make_unique<BlockPrefetcher>(
            streamer_.device, streamer_.dtype);
        // BEFORE the first configure_lookahead: rings are claimed there, and a
        // ring carved without a name is invisible to the per-tenant accounting
        // until something re-claims it.
        prefetcher_->set_tenant(streamer_.tenant);
        if (streamer_.host) prefetcher_->configure_host(streamer_.host.get(), streamer_.mapper);
        else                prefetcher_->configure(streamer_.file, streamer_.mapper);
        // Per-GPU INI value (resolved by the dispatcher into
        // streamer_.prefetch_depth). 0 = auto-tune.
        prefetcher_->configure_lookahead(*context_refiner[0],
                                         streamer_.prefetch_depth);
        if (noise_refiner->size() > 0)
            prefetcher_->configure_lookahead(*noise_refiner[0],
                                             streamer_.prefetch_depth);
        if (layers->size() > 0)
            prefetcher_->configure_lookahead(*layers[0],
                                             streamer_.prefetch_depth);
    }

    // Device-side tally of "a streamed block's weights contained NaN at the
    // moment the forward was about to read them". Only allocated when the
    // diagnostic is on; read once at the end of the stack.
    torch::Tensor blk_nan;
    if (runtime_tuning().block_probe) {
        blk_nan = torch::zeros({1}, torch::TensorOptions()
                                        .dtype(torch::kFloat32).device(adaln.device()));
    }

    auto run_block_group = [&](torch::nn::ModuleList& group,
                                const std::string& prefix_kind,
                                auto block_forward_fn)
    {
        const int N = static_cast<int>(group->size());
        if (!streamer_.enabled() || !prefetcher_) {
            // Fall-through: legacy non-prefetched path. Kept so tests
            // and configurations without a streamer still work.
            for (int i = 0; i < N; ++i) {
                block_forward_fn(*group[i]);
            }
            return;
        }

        prefetcher_->reset();
        const int D = std::min(prefetcher_->lookahead(), N);

        // No install hook anymore — MXFP8 removed 2026-05-22 and plain
        // fp8 goes through the BlockPrefetcher's bf16 dequant path.
        // Pre-prime the pipeline: kick off the first D loads.
        for (int j = 0; j < D; ++j) {
            prefetcher_->prefetch(*group[j],
                prefix_kind + std::to_string(j) + ".",
                {});
        }

        for (int i = 0; i < N; ++i) {
            // Compute stream waits for block i's load event. Front-of-
            // queue is always the oldest outstanding prefetch (= block i).
            prefetcher_->wait_for_next();

            // NON-PERTURBING weight check. The probe below reads values and so
            // syncs, and this fault vanishes under syncs -- so the question
            // "were the weights ready when the forward ran?" cannot be answered
            // by reading them. OR a flag on device instead and read it once,
            // after the whole stack, where a sync happens anyway.
            if (blk_nan.defined()) {
                for (auto& kv : group[i]->named_parameters(true)) {
                    auto& t = kv.value();
                    if (!t.defined() || t.numel() == 0 || !t.is_cuda()) continue;
                    blk_nan[0] += torch::isnan(t).any().to(torch::kFloat32);
                    break;
                }
            }

            // The value-reading version of this probe is DELETED, not disabled.
            // It called .item(), which syncs, and this fault does not survive a
            // sync -- with it on the frame came out correct and the job took
            // 29.1 s; with it off, NaN and 20.1 s. A diagnostic that repairs the
            // thing it is measuring is worse than none: it reported healthy
            // weights and sent the search downstream, twice.

            // LoRAs need just-loaded weights present; apply on compute
            // stream after the event has been waited on. On the fp8
            // path this is just vector pushes (no GPU work).
            apply_block_loras(*group[i], streamer_,
                prefix_kind + std::to_string(i) + ".");

            // Forward on the compute stream.
            block_forward_fn(*group[i]);

            // Issue the next prefetch (block i+D) on the copy stream.
            const int next = i + D;
            if (next < N) {
                prefetcher_->prefetch(*group[next],
                    prefix_kind + std::to_string(next) + ".",
                    {});
            }

            // Release block i's GPU storage. libtorch's caching
            // allocator defers the actual free until in-flight ops
            // on this storage complete, so this is safe even though
            // the compute stream may still be running block i's
            // forward asynchronously.
            stream_unload_block(*group[i]);
        }
        // No-op when queue is empty; drains any stragglers.
        prefetcher_->synchronize();
    };

    // Where does the NaN enter? The weights arrive healthy at hand-off (see the
    // per-block probe above) and both stage inputs are healthy, so whatever goes
    // wrong happens inside the forward. Probing between the block GROUPS is what
    // narrows that from "the DiT" to one group.
    // DEVICE-SIDE ONLY. This used to read values and log them, which meant a
    // .item() per call -- and a sync per call. The fault under investigation
    // does not survive a sync, so the probe was repairing what it measured and
    // reporting everything healthy. It now ORs a flag into blk_nan and reads
    // nothing, so the timing it observes is the timing that actually runs.
    auto act_probe = [&](const char* /*what*/, const torch::Tensor& t) {
        if (!blk_nan.defined() || !t.defined() || t.numel() == 0) return;
        blk_nan[0] += torch::isnan(t).any().to(torch::kFloat32);
    };
    act_probe("pre.cap_tok", cap_tok);
    act_probe("pre.x_tok",   x_tok);
    act_probe("pre.adaln",   adaln);

    // ---- 7) Refine context (modulation=false, no adaln).
    torch::Tensor empty_adaln;
    run_block_group(context_refiner, "context_refiner.",
        [&](torch::nn::Module& blk) {
            cap_tok = blk.as<ZBlockImpl>()->forward(
                cap_tok, cap_cos, cap_sin, empty_adaln, cap_mask);
        });
    act_probe("post.context_refiner.cap_tok", cap_tok);

    // ---- 8) Refine noise (modulation=true).
    run_block_group(noise_refiner, "noise_refiner.",
        [&](torch::nn::Module& blk) {
            x_tok = blk.as<ZBlockImpl>()->forward(
                x_tok, img_cos, img_sin, adaln, img_mask);
        });
    act_probe("post.noise_refiner.x_tok", x_tok);

    // ---- 9) Concat into unified sequence.  Basic mode is [x | cap] per the
    // DiffSynth reference (`_build_unified_sequence`).  Get the order wrong
    // and the model produces noise — it was trained with image tokens FIRST.
    auto unified = torch::cat({x_tok, cap_tok}, /*dim=*/1);  // [B, N_img_padded + T_cap_padded, dim]
    auto u_cos   = torch::cat({img_cos, cap_cos}, /*dim=*/0);
    auto u_sin   = torch::cat({img_sin, cap_sin}, /*dim=*/0);
    torch::Tensor u_mask;   // undefined → SDPA runs unmasked

    // ---- 10) Main transformer.
    run_block_group(layers, "layers.",
        [&](torch::nn::Module& blk) {
            unified = blk.as<ZBlockImpl>()->forward(
                unified, u_cos, u_sin, adaln, u_mask);
            act_probe("layers.step", unified);
        });
    act_probe("post.layers.unified", unified);

    // ---- 11) Final layer + unpatchify (image tokens only).
    // Unpatchify reverses the channel-innermost layout:
    //   b (h w) (p1 p2 c) -> b c (h p1) (w p2)
    {
        static int once = 0;
        if (once++ == 0) {
            auto u32 = unified.to(torch::kFloat32);
            auto a32 = adaln.to(torch::kFloat32);
            spdlog::info("DiT pre-final: unified mean={:.3f} std={:.3f} min={:.3f} max={:.3f}; adaln mean={:.3f} std={:.3f} min={:.3f} max={:.3f}",
                         u32.mean().item<float>(), u32.std().item<float>(),
                         u32.min().item<float>(), u32.max().item<float>(),
                         a32.mean().item<float>(), a32.std().item<float>(),
                         a32.min().item<float>(), a32.max().item<float>());
        }
    }
    unified = final_layer->forward(unified, adaln);                       // [B, T_total, 64]
    {
        static int once = 0;
        if (once++ == 0) {
            auto u32 = unified.to(torch::kFloat32);
            spdlog::info("DiT post-final: unified mean={:.3f} std={:.3f} min={:.3f} max={:.3f}",
                         u32.mean().item<float>(), u32.std().item<float>(),
                         u32.min().item<float>(), u32.max().item<float>());
        }
    }
    // Image tokens are FIRST in the unified sequence [x | cap]; take 0..N_img
    // (skipping image pads that come right after the real image tokens).
    auto img_out = unified.slice(1, 0, N_img);                            // [B, N_img, 64]
    auto img_view = img_out.view({B, H_p, W_p, p, p, C});                  // [B, H_p, W_p, pH, pW, C]
    auto img_perm = img_view.permute({0, 5, 1, 3, 2, 4});                  // [B, C, H_p, pH, W_p, pW]
    auto v = img_perm.contiguous().view({B, C, H, W});
    // The block stack is clean at every step (288 probes, zero NaN) and the
    // sampler's x_final is NaN, so the tail -- final_layer, the slice, and this
    // permute+contiguous -- is the remaining span. Probe what the DiT actually
    // hands back.
    act_probe("ret.final_layer", unified);
    act_probe("ret.v",           v);
    if (blk_nan.defined()) {
        spdlog::info("[blk-nan] streamed blocks whose weights held NaN at forward "
                     "time: {}", blk_nan.to(torch::kCPU)[0].item<float>());
    }
    return v;
}

}  // namespace foxburrow
