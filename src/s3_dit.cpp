#include "foxburrow/s3_dit.hpp"

#include "foxburrow/block_prefetcher.hpp"
#include "foxburrow/fp8_native.hpp"
#include "foxburrow/state_dict_loader.hpp"

#include <cuda_runtime.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <stdexcept>
#include <unordered_map>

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
torch::Tensor lora_get_f32(SafetensorsFile& f, const std::string& key) {
    auto entry = f.get(key);
    if (!entry) return {};
    auto t = f.materialize(key);
    return t.to(torch::kFloat32);
}

// Apply one LoRA to one block. Skips silently if the LoRA doesn't target
// this prefix (e.g. refiner blocks for a layers-only LoRA).
//
// Two modes:
//   • bf16 path (no fp8 install for this Linear): bake delta = scale*B@A
//     into the existing bf16 `weight` Parameter (historical behavior).
//   • fp8/MXFP8 path (weight_fp8 populated): store A, B, scale, slice
//     on LinearImpl::loras so forward() adds the delta at OUTPUT —
//     mathematically equivalent to weight-baking but works through
//     the fp8 GEMM which doesn't read the bf16 Parameter.
void apply_one_zimage_lora_to_block(torch::nn::Module& block,
                                    const std::string& lora_block_prefix,
                                    SafetensorsFile& lora_file,
                                    float user_scale,
                                    torch::Device device,
                                    int dim,
                                    const std::string& lora_name)
{
    torch::NoGradGuard ng;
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

    int applied = 0;
    for (const auto& tgt : zimage_block_lora_targets(dim)) {
        const std::string base_key = lora_block_prefix + tgt.lora_suffix;
        auto A = lora_get_f32(lora_file, base_key + ".lora_A.weight");
        if (!A.defined()) continue;
        auto B = lora_get_f32(lora_file, base_key + ".lora_B.weight");
        if (!B.defined()) continue;

        // Scale: alpha / rank * user_scale (alpha defaults to rank → unit per-LoRA scale).
        const int64_t rank = A.size(0);  // [rank, in]
        float alpha = static_cast<float>(rank);
        if (auto alpha_e = lora_file.get(base_key + ".alpha")) {
            auto a = lora_file.materialize(base_key + ".alpha").to(torch::kFloat32);
            alpha = a.item<float>();
        }
        const float scale = (alpha / static_cast<float>(rank)) * user_scale;

        auto it = block_params.find(tgt.block_param);
        if (it == block_params.end()) continue;
        torch::Tensor& dst = *it->second;
        if (dst.device() != device) continue;  // block not on GPU yet?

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
        // Use the at-output LoRA path ONLY when this Linear actually
        // runs through the fp8 GEMM (weight_fp8 populated). Otherwise
        // the bf16 weight is the live path and weight-baking is correct.
        const bool fp8_active = (lin != nullptr)
            && lin->weight_fp8.defined() && lin->weight_fp8.numel() > 0;

        auto fmt_sizes = [](c10::IntArrayRef s) {
            std::string r = "[";
            for (auto i = 0u; i < s.size(); ++i) {
                if (i) r += ',';
                r += std::to_string(s[i]);
            }
            return r + "]";
        };

        if (fp8_active) {
            // AT-OUTPUT MODE. Cast A and B to the Linear's run dtype
            // (bf16 for Z-Image — the `weight` Parameter's dtype is the
            // canonical activation dtype here). Storing low-rank
            // factors in bf16 instead of fp32 halves their VRAM
            // footprint AND keeps the tiny matmul on tensor cores.
            // forward() will fold them into the GEMM output.
            const auto run_dtype = lin->weight.scalar_type();
            foxburrow::nn::LinearImpl::LoraRec rec;
            rec.A = A.to(device).to(run_dtype);  // (r, in)
            rec.B = B.to(device).to(run_dtype);  // (out_full or row_size, r)
            rec.scale = scale;
            rec.row_offset = tgt.row_offset;
            rec.row_size   = tgt.row_size;
            // Shape sanity: forward expects A.size(1) == in_features
            // and B.size(0) == row_size (when sliced) or == out (full).
            const int64_t expected_in  = lin->in_features_;
            const int64_t expected_out = tgt.row_size > 0
                ? tgt.row_size : lin->out_features_;
            if (rec.A.size(1) != expected_in
                || rec.B.size(0) != expected_out)
            {
                spdlog::warn("zimage LoRA '{}' {}: at-output shape mismatch "
                             "A={} B={} (Linear in={} expected out={})",
                             lora_name, base_key,
                             fmt_sizes(rec.A.sizes()), fmt_sizes(rec.B.sizes()),
                             expected_in, expected_out);
                continue;
            }
            lin->loras.push_back(std::move(rec));
            ++applied;
            continue;
        }

        // BF16 BAKED MODE (no fp8 path active on this Linear).
        // Compute delta = scale * B @ A on GPU in fp32, cast to dst dtype, add in.
        auto A_gpu = A.to(device);
        auto B_gpu = B.to(device);
        auto delta = torch::matmul(B_gpu, A_gpu).mul_(scale).to(dst.scalar_type());

        if (tgt.row_size > 0) {
            if (delta.size(0) != tgt.row_size || delta.size(1) != dst.size(1)) {
                spdlog::warn("zimage LoRA '{}' {}: delta {} doesn't fit slice [{}:{}, :] of {} {}",
                             lora_name, base_key, fmt_sizes(delta.sizes()),
                             tgt.row_offset, tgt.row_offset + tgt.row_size,
                             tgt.block_param, fmt_sizes(dst.sizes()));
                continue;
            }
            dst.slice(0, tgt.row_offset, tgt.row_offset + tgt.row_size).add_(delta);
        } else {
            if (delta.sizes() != dst.sizes()) {
                spdlog::warn("zimage LoRA '{}' {}: delta shape mismatch, dst={} delta={}",
                             lora_name, base_key,
                             fmt_sizes(dst.sizes()), fmt_sizes(delta.sizes()));
                continue;
            }
            dst.add_(delta);
        }
        ++applied;
    }

    // One-time per-block per-LoRA debug log.
    static thread_local std::unordered_map<std::string, bool> logged;
    auto key = lora_name + "|" + lora_block_prefix;
    if (!logged.count(key)) {
        spdlog::debug("zimage LoRA '{}' applied {} targets to {}", lora_name, applied, lora_block_prefix);
        logged[key] = true;
    }
}

// Forward decl — defined below stream_load_block. Applies any Z-Image
// LoRAs that match the block's prefix; no-op for refiner blocks.
void apply_block_loras(torch::nn::Module& block,
                       const DiTStreamingSource& src,
                       const std::string& block_prefix);

// FP8 / MXFP8 install hook. Walks a block's LinearImpl submodules and
// for each one whose file entry is F8_E4M3, installs the raw fp8
// bytes on LinearImpl::weight_fp8 + the matching scale on
// weight_scale (per-tensor 1.0) or weight_scale_block (per-block
// E8M0 from the file when the device supports MXFP8 tensor cores).
//
// Called from run_block_group AFTER BlockPrefetcher::wait_for_next so
// the file's pinned-memory bytes can be re-read into proper fp8 GPU
// tensors — the prefetcher's generic copy path dequants to bf16, but
// MXFP8 files need the per-block scale step OR an actual fp8 GEMM.
void install_block_fp8_weights(torch::nn::Module& block,
                               const DiTStreamingSource& src,
                               const std::string& block_prefix)
{
    torch::NoGradGuard ng;
    const bool fp8_native_ok = foxburrow::fp8::has_fp8_tensorcores(src.device);
    if (!fp8_native_ok) return;
    const bool use_mxfp8 = src.is_mxfp8
        && foxburrow::fp8::has_mxfp8_tensorcores(src.device);

    // Plain fp8 (non-MXFP8) is intentionally skipped here:
    //   • The BlockPrefetcher's generic per-tensor copy already dequants
    //     fp8 → bf16 on the copy stream, so the Parameter slot is
    //     usable for at::linear without any additional work.
    //   • Per [[foxburrow-fp8-native]] the dynamic activation quant in
    //     fp8_scaled_linear at B=1 cancels (and on some cards exceeds)
    //     the fp8 tensor-core gain. Routing plain-fp8 through
    //     fp8_scaled_linear measurably *slows down* the 4070 Super
    //     (bench: 6.93s → 9.93s with install on compute stream;
    //     7.78s with install moved to copy stream; 6.93s with this
    //     skip). MXFP8 is the path that's actually a win on Blackwell.
    //   • Avoids holding both bf16 and fp8 storage on GPU at the same
    //     time, which also reduces eviction pressure.
    // We keep the MXFP8 branch live because its per-block E8M0 scales
    // can't be applied via the generic dequant — install IS correctness
    // there, not just perf.
    if (!use_mxfp8) return;

    for (auto& mk : block.named_modules()) {
        auto* lin = mk.value()->as<foxburrow::nn::LinearImpl>();
        if (!lin) continue;
        if (lin->weight.dim() != 2) continue;
        const std::string weight_key = mk.key() + ".weight";
        auto file_key = src.mapper(block_prefix + weight_key);
        if (!file_key) continue;
        auto entry = src.file->get(*file_key);
        if (!entry || entry->dtype != "F8_E4M3") continue;

        auto fp8_cpu = src.file->materialize(*file_key);
        if (fp8_cpu.sizes() != lin->weight.sizes()) continue;
        auto fp8_gpu = at::empty(lin->weight.sizes(),
            at::TensorOptions().device(src.device).dtype(c10::kFloat8_e4m3fn));
        fp8_gpu.copy_(fp8_cpu, /*non_blocking=*/true);
        lin->weight_fp8 = std::move(fp8_gpu);

        // MXFP8: per-32 E8M0 block scales from the file's <key>_scale
        // U8 tensor, reinterpreted as Float8_E8M0FNU.
        auto scale_file_key = *file_key + "_scale";
        auto scale_entry = src.file->get(scale_file_key);
        if (scale_entry && scale_entry->dtype == "U8"
            && scale_entry->shape.size() == 2)
        {
            auto sc_cpu = src.file->materialize(scale_file_key);
            auto sc_gpu_u8 = at::empty(sc_cpu.sizes(),
                at::TensorOptions().device(src.device).dtype(torch::kByte));
            sc_gpu_u8.copy_(sc_cpu, /*non_blocking=*/true);
            lin->weight_scale_block = sc_gpu_u8.view(c10::kFloat8_e8m0fnu);
        }
    }
}

// Allocate fresh GPU storage on each param of `block` (using its current shape,
// which we preserve across the unload/load cycle), then load the actual weights
// from the safetensors source via load_state_dict.
void stream_load_block(torch::nn::Module& block,
                       const std::string& block_prefix,
                       const DiTStreamingSource& src)
{
    torch::NoGradGuard ng;
    // Phase 0: index LinearImpl submodules for the fp8-native fast path
    // (need to poke unregistered members from outside the Module API
    // because Variable::set_data rejects fp8 dtype transitions on a
    // Parameter — see the matching machinery in qwen3_encoder.cpp).
    std::unordered_map<std::string, foxburrow::nn::LinearImpl*> linears;
    const bool fp8_native_ok = foxburrow::fp8::has_fp8_tensorcores(src.device);
    if (fp8_native_ok) {
        for (auto& mk : block.named_modules()) {
            if (auto* lin = mk.value()->as<foxburrow::nn::LinearImpl>()) {
                linears.emplace(mk.key(), lin);
            }
        }
    }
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
    auto stats = load_state_dict(block, *src.file, block_mapper, src.device, src.dtype);

    // Phase 3 — fp8-native promotion: walk Linear submodules whose file
    // entry is F8_E4M3, alloc fp8 storage, copy the raw bytes, install
    // on LinearImpl::weight_fp8. The bf16 Parameter slot above ate one
    // dequant pass during Phase 2; that's "wasted" work but it's done
    // on-stream and the streaming model rotates layers quickly enough
    // that the cost is amortised. The Z-Image DiT fp8 file stores raw
    // e4m3 with NO per-tensor scale → use scalar 1.0 (no rescaling).
    //
    // 2D-only: bias and 1D LayerNorm/RMSNorm weights stay bf16 (the
    // _scaled_mm path is matmul-only). We gate strictly on the
    // ".weight" suffix + 2D shape so 1D weights (norms) aren't touched.
    // Pick the most accurate / fast path supported by the device:
    //   MXFP8 (BlockWise1x32) on Blackwell sm_100+/sm_120 — requires
    //   the file to actually have per-block U8 weight_scale entries.
    //   Otherwise plain fp8 + scalar-1.0 scale on Ada+.
    const bool use_mxfp8 = fp8_native_ok && src.is_mxfp8
        && foxburrow::fp8::has_mxfp8_tensorcores(src.device);
    // Same rationale as install_block_fp8_weights above: plain fp8
    // native loses to the bf16 GEMM path at B=1 due to per-call
    // dynamic activation quant. Only MXFP8 is worth promoting here.
    if (fp8_native_ok && use_mxfp8) {
        for (auto& [mod_name, lin] : linears) {
            if (lin->weight.dim() != 2) continue;
            const std::string weight_key = mod_name + ".weight";
            auto file_key = src.mapper(block_prefix + weight_key);
            if (!file_key) continue;
            auto entry = src.file->get(*file_key);
            if (!entry || entry->dtype != "F8_E4M3") continue;
            // Allocate fp8 GPU storage matching the model's shape and
            // copy the raw fp8 file bytes straight in.
            auto fp8_gpu = at::empty(lin->weight.sizes(),
                at::TensorOptions().device(src.device).dtype(c10::kFloat8_e4m3fn));
            auto fp8_cpu = src.file->materialize(*file_key);
            if (fp8_cpu.sizes() != lin->weight.sizes()) {
                spdlog::warn("stream_load_block({}): fp8 shape mismatch on {}, skipping native path",
                             block_prefix, *file_key);
                continue;
            }
            fp8_gpu.copy_(fp8_cpu, /*non_blocking=*/true);
            lin->weight_fp8 = std::move(fp8_gpu);

            // MXFP8 PATH: load per-32-element E8M0 block scales from the
            // file's `<key>.weight_scale` U8 tensor and reinterpret as
            // Float8_E8M0FNU (same bit layout). LinearImpl::forward
            // dispatches to mxfp8_scaled_linear when weight_scale_block
            // is populated; per-tensor weight_scale stays empty.
            if (use_mxfp8) {
                auto scale_file_key = *file_key + "_scale";
                auto scale_entry = src.file->get(scale_file_key);
                if (scale_entry && scale_entry->dtype == "U8"
                    && scale_entry->shape.size() == 2)
                {
                    auto sc_cpu_u8 = src.file->materialize(scale_file_key);
                    auto sc_gpu_u8 = at::empty(sc_cpu_u8.sizes(),
                        at::TensorOptions().device(src.device).dtype(torch::kUInt8));
                    sc_gpu_u8.copy_(sc_cpu_u8, /*non_blocking=*/true);
                    // Reinterpret bytes as Float8_E8M0FNU — same raw
                    // bit layout, just changes how cuBLAS reads them.
                    lin->weight_scale_block = sc_gpu_u8.view(c10::kFloat8_e8m0fnu);
                    continue;
                }
                // Missing or mis-shaped scale → fall through to scalar-1.0
                // fp8 path so we still get SOME native fp8 speedup.
            }
            // FP8-NATIVE PATH (no block scales): scalar 1.0.
            auto sc_gpu = at::ones({1}, at::TensorOptions()
                                              .device(src.device)
                                              .dtype(torch::kFloat32));
            lin->weight_scale = std::move(sc_gpu);
        }
    }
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
        apply_one_zimage_lora_to_block(block, lora_prefix, *lora.file,
                                       lora.scale, src.device, dim, lora.name);
    }
}

void stream_unload_block(torch::nn::Module& block) {
    torch::NoGradGuard ng;
    for (auto& kv : block.named_parameters(/*recurse=*/true)) {
        auto& t = kv.value();
        if (!t.defined() || t.numel() == 0) continue;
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
            lin->weight_fp8         = torch::Tensor{};
            lin->weight_scale       = torch::Tensor{};
            lin->weight_scale_block = torch::Tensor{};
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
    auto build_one = [&](int dim, int seq_len) {
        // inv_freq = 1 / (theta^(2i/dim)) for i in [0, dim/2)
        auto inv_freq = torch::arange(0, dim, 2, torch::TensorOptions().dtype(torch::kFloat32).device(device))
                            .div(static_cast<float>(dim));
        inv_freq = torch::pow(static_cast<float>(theta), -inv_freq);   // [dim/2]
        auto pos = torch::arange(seq_len, torch::TensorOptions().dtype(torch::kFloat32).device(device));
        auto freqs = pos.unsqueeze(1) * inv_freq.unsqueeze(0);  // [seq_len, dim/2]
        return std::make_pair(freqs.cos(), freqs.sin());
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
// freqs_cos/sin: [T, D/2]. Returns same shape, same dtype.
torch::Tensor apply_zrope(const torch::Tensor& x,
                          const torch::Tensor& cos,
                          const torch::Tensor& sin)
{
    // x: [B, T, H, D]
    const auto B = x.size(0);
    const auto T = x.size(1);
    const auto H = x.size(2);
    const auto D = x.size(3);
    auto x_view = x.view({B, T, H, D / 2, 2});  // last dim: real, imag pairs
    auto x_re = x_view.select(-1, 0);
    auto x_im = x_view.select(-1, 1);
    // cos/sin: [T, D/2] -> [1, T, 1, D/2]
    auto cos_b = cos.unsqueeze(0).unsqueeze(2).to(x.dtype());
    auto sin_b = sin.unsqueeze(0).unsqueeze(2).to(x.dtype());
    auto out_re = x_re * cos_b - x_im * sin_b;
    auto out_im = x_re * sin_b + x_im * cos_b;
    auto out = torch::stack({out_re, out_im}, /*dim=*/-1).view({B, T, H, D});
    return out;
}

}  // namespace

// ---------- Sinusoidal timestep embedding ----------
//
// Z-Image's TimestepEmbedder.forward(t) does sincos of `t * t_scale` where
// t_scale = 1000 (from config). The Z-Image pipeline passes a NORMALIZED
// timestep in [0,1] (computed as `(num_train - raw_t) / num_train` from the
// scheduler), so the default time_factor here is 1000 — scaling the [0,1]
// input back up to [0,1000] which matches what the model was trained on.
torch::Tensor zimage_timestep_embedding(const torch::Tensor& t, int dim,
                                        double max_period, double time_factor)
{
    if (dim % 2 != 0) throw std::invalid_argument("zimage_timestep_embedding: dim must be even");
    auto t_scaled = t.to(torch::kFloat32) * static_cast<float>(time_factor);
    const int half = dim / 2;
    auto freqs = torch::exp(
        -std::log(max_period) *
        torch::arange(half, torch::TensorOptions().dtype(torch::kFloat32).device(t.device())) /
        static_cast<float>(half));
    auto args = t_scaled.unsqueeze(-1) * freqs.unsqueeze(0);
    return torch::cat({torch::cos(args), torch::sin(args)}, /*dim=*/-1);
}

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
    // LayerNorm with elementwise_affine=False: mean-subtract then divide by std.
    // Done in fp32 for numerical safety, cast back.
    auto orig_dtype = x.scalar_type();
    auto x32 = x.to(torch::kFloat32);
    auto mean = x32.mean(-1, /*keepdim=*/true);
    auto centered = x32 - mean;
    auto var = centered.pow(2).mean(-1, /*keepdim=*/true);
    auto rstd = torch::rsqrt(var + 1e-6);
    auto normed = (centered * rstd).to(orig_dtype);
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
    // Per DiffSynth/Tongyi-MAI reference:
    //   Cap positions are sequential 1..T_cap_padded on axis 0 INCLUDING pads
    //   (pads occupy axis-0 positions T_cap+1..T_cap_padded).
    //   Image axis-0 position is T_cap_padded + 1 (after all cap, real + pads).
    //   Image pad positions are (0, 0, 0).
    auto cap_pos = torch::zeros({T_cap_padded, 3}, opts_long);
    {
        auto col0 = cap_pos.select(1, 0);
        auto idx  = torch::arange(1, T_cap_padded + 1, opts_long);
        col0.copy_(idx);   // 1..T_cap_padded — all cap rows including pads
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
        // image pad rows: (0, 0, 0) — matches DiffSynth
    }

    auto rope = build_rope_tables(axes_dims_, axes_lens_, rope_theta_, device);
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
    auto t_freq = zimage_timestep_embedding(t, /*dim=*/256);   // [B, 256] fp32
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
        prefetcher_->configure(streamer_.file, streamer_.mapper);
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

        // FP8 install hook: runs on the COPY stream alongside the
        // generic bf16 dequant load, NOT on the compute stream after
        // wait_for_next. Putting ~130 MB of fp8 H→D work per block on
        // the compute stream stalls forward by ~22 ms per block on
        // PCIe Gen3 (×33 blocks × per-step adds seconds). The hook
        // captures block + prefix by reference (the lambda only fires
        // before its enclosing prefetch() call returns, so refs stay
        // valid).
        auto make_install_hook = [this, &prefix_kind](
                                     torch::nn::Module& blk, int idx)
        {
            return [&blk, idx, this, &prefix_kind]() {
                install_block_fp8_weights(blk, streamer_,
                    prefix_kind + std::to_string(idx) + ".");
            };
        };

        // Pre-prime the pipeline: kick off the first D loads. They
        // start streaming H→D on the copy CUDA stream immediately.
        for (int j = 0; j < D; ++j) {
            prefetcher_->prefetch(*group[j],
                prefix_kind + std::to_string(j) + ".",
                make_install_hook(*group[j], j));
        }

        for (int i = 0; i < N; ++i) {
            // Compute stream waits for block i's load event. Front-of-
            // queue is always the oldest outstanding prefetch (= block i).
            // The event was recorded AFTER the fp8 install hook ran on
            // the copy stream, so by the time compute proceeds the fp8
            // members are already populated and forward() routes
            // through fp8_scaled_linear / mxfp8_scaled_linear with no
            // additional sync.
            prefetcher_->wait_for_next();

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
                    make_install_hook(*group[next], next));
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

    // ---- 7) Refine context (modulation=false, no adaln).
    torch::Tensor empty_adaln;
    run_block_group(context_refiner, "context_refiner.",
        [&](torch::nn::Module& blk) {
            cap_tok = blk.as<ZBlockImpl>()->forward(
                cap_tok, cap_cos, cap_sin, empty_adaln, cap_mask);
        });

    // ---- 8) Refine noise (modulation=true).
    run_block_group(noise_refiner, "noise_refiner.",
        [&](torch::nn::Module& blk) {
            x_tok = blk.as<ZBlockImpl>()->forward(
                x_tok, img_cos, img_sin, adaln, img_mask);
        });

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
        });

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
    return v;
}

}  // namespace foxburrow
