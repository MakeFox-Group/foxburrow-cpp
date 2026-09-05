#include "foxburrow/qwen3_encoder.hpp"

#include "foxburrow/nvfp4.hpp"

#include "foxburrow/block_prefetcher.hpp"
#include "foxburrow/fp8_native.hpp"
#include "foxburrow/pinned_staging.hpp"
#include "foxburrow/state_dict_loader.hpp"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <cuda_runtime.h>
#include <spdlog/spdlog.h>

#include <cmath>
#include <stdexcept>

namespace foxburrow {

namespace {


// Stream a single Qwen3DecoderLayer in: allocate GPU storage for each of its
// params, then for each one either dequant-load from fp8+scale or direct-load
// from bf16. Keys in the file: "model.layers.{idx}.{tail}".
//
// `sync_at_end` defaults to true (legacy behavior — block until H→D finishes
// so the caller can immediately use the loaded weights). The prefetcher
// callback path passes false: it lets the prefetcher's own cudaEvent
// handle ordering, and a sync here would defeat the whole overlap.
// Async H→D from the safetensors file's host buffer.
//
// Historical note: when the data section was page-LOCKED, the
// source pointer is a real pinned buffer and we issue a raw cudaMemcpyAsync.
// The libtorch path (Tensor::copy_(non_blocking=true)) was silently degrading
// to a SYNCHRONOUS memcpy because tensors made via at::from_blob over a
// safetensors-owned pinned buffer don't carry the `is_pinned()` flag, and
// non_blocking only takes effect when the source is marked pinned. The raw
// cudaMemcpyAsync with the known-pinned pointer recovers the real async
// behavior the BlockPrefetcher relies on.
//
// The source is always PAGEABLE now, so an
// async H→D directly from that pointer is UNSAFE: a non-blocking copy from
// pageable memory may be staged by the driver behind the host's back, and the
// async copy can race the source if its pages are reused/unmapped → torn or
// incorrect weights. In that case we stage through the per-device pinned ring
// (same mechanism the BlockPrefetcher's generic copy path uses), which keeps
// the H→D genuinely async + ordered on `stream` while making the source safe.
// Values are identical either way; only the pageable path's copy is made safe.
static inline void async_h2d_pinned(void* dst_gpu, const void* src_host,
                                    std::size_t bytes, cudaStream_t stream,
                                    int device_index)
{
    // Always stage through the device's pinned ring: async + ordered on `stream`,
    // with a synchronous per-chunk host memcpy so the pageable source is safe to
    // reuse immediately on return.
    //
    // The direct cudaMemcpyAsync-from-source fast path is gone with the pinned
    // model cache. It required the safetensors data section to be page-locked,
    // which only happened under pin_model_cache — off by default, now removed.
    // Copying pageable -> pinned at ~15 GB/s is fully hidden behind a ~5.7 GB/s
    // PCIe ceiling by the ring's double buffering, so this costs nothing.
    PinnedStagingRing::instance().copy_h2d(dst_gpu, src_host, bytes,
                                           stream, device_index);
}


// ── Streaming source adapter: HOST MASTER first, mmap only as fallback ───────
//
// The block loader below DMAs raw bytes and branches on the safetensors dtype
// string, so it needs (ptr, bytes, shape, dtype) rather than a torch tensor.
// This yields that from EITHER source, so the hot path is unchanged in shape and
// the only difference is where the bytes live.
//
// Host master = a Weights bag holding every streamed tensor at FILE dtype
// (packed NVFP4 stays u8, fp8 stays fp8 -- the per-block dequant still runs on
// the GPU exactly as before, just fed from RAM). That is the whole point: these
// are the largest models in the fleet and without it every load re-reads them
// from DISK, which is the churn the host tier exists to eliminate.
struct SrcTensor {
    const void*          data  = nullptr;
    std::size_t          bytes = 0;
    std::vector<int64_t> shape;
    std::string          dtype;          // safetensors spelling, e.g. "U8"
    // Owner of `data` on the fallback path (a self-owned copy made before the
    // transient SafetensorsFile is dropped). Empty on the master path, where
    // `data` points into the Weights bag that outlives this struct.
    torch::Tensor        keepalive;
    explicit operator bool() const { return data != nullptr; }
};

static std::string st_dtype_of(c10::ScalarType t) {
    switch (t) {
        case torch::kUInt8:         return "U8";
        case torch::kFloat8_e4m3fn: return "F8_E4M3";
        case torch::kBFloat16:      return "BF16";
        case torch::kFloat16:       return "F16";
        case torch::kFloat32:       return "F32";
        default:                    return "OTHER";
    }
}

static SrcTensor src_fetch(const Qwen3StreamingSource& src, const std::string& key) {
    SrcTensor o;
    if (src.host) {
        if (const torch::Tensor* t = src.host->get(key)) {
            if (t->defined() && t->numel()) {
                o.data  = t->data_ptr();
                o.bytes = static_cast<std::size_t>(t->nbytes());
                o.shape.assign(t->sizes().begin(), t->sizes().end());
                o.dtype = st_dtype_of(t->scalar_type());
                return o;
            }
        }
        return o;   // absent from the master => absent, full stop. Falling back to
                    // the file here would silently reintroduce the disk read the
                    // master exists to remove, and hide a mis-built master.
    }
    // NO MASTER: this is the degraded path and it says so. A SafetensorsFile
    // is opened for this ONE lookup and dropped -- nothing is kept open, and
    // the returned view is only valid until `f` dies, so we copy the entry's
    // bytes out into a tensor the caller owns (see src_cpu).
    TORCH_CHECK(!src.file.empty(), "qwen3 stream: no host master and no fallback path");
    auto f = SafetensorsFile::open(src.file);
    if (auto e = f->get(key)) {
        // Materialise a self-owned copy so the fallback file can close.
        auto t = f->materialize(key).clone();
        o.data  = t.data_ptr();
        o.bytes = static_cast<std::size_t>(t.nbytes());
        o.shape.assign(t.sizes().begin(), t.sizes().end());
        o.dtype = e->dtype;
        o.keepalive = std::move(t);
    }
    return o;
}

static torch::Tensor src_cpu(const Qwen3StreamingSource& src, const std::string& key) {
    if (src.host) {
        if (const torch::Tensor* t = src.host->get(key)) return *t;
        return {};
    }
    TORCH_CHECK(!src.file.empty(), "qwen3 stream: no host master and no fallback path");
    auto f = SafetensorsFile::open(src.file);
    return f->materialize(key).clone();   // owned; `f` may die
}

void stream_load_qwen_layer(torch::nn::Module& layer, int layer_idx,
                            const Qwen3StreamingSource& src,
                            bool sync_at_end = true)
{
    torch::NoGradGuard ng;

    const std::string prefix = "model.layers." + std::to_string(layer_idx) + ".";

    // Stream for raw cudaMemcpyAsync. Inside the BlockPrefetcher loader the
    // current stream IS the prefetcher's copy_stream (guarded by the caller),
    // so this picks the right one automatically. When called for one-shot
    // loads outside the prefetcher, it picks the worker's default stream.
    cudaStream_t raw_stream = nullptr;
    int dev_idx = -1;
    if (src.device.is_cuda()) {
        dev_idx = src.device.index();
        raw_stream = at::cuda::getCurrentCUDAStream(dev_idx).stream();
    }

    // Build a map: "self_attn.q_proj" → LinearImpl* so the fp8 native
    // path can poke fp8 storage into the unregistered members
    // (weight_fp8, weight_scale) WITHOUT going through Variable's
    // set_data (which rejects bf16 ↔ fp8 transitions).
    std::unordered_map<std::string, foxburrow::nn::LinearImpl*> linears;
    for (auto& mk : layer.named_modules()) {
        if (auto* lin = mk.value()->as<foxburrow::nn::LinearImpl>()) {
            linears.emplace(mk.key(), lin);
        }
    }

    // ---- AWQ pre-quant scales, BEFORE the parameter walk.
    //
    // These are not parameters of any module (see LinearImpl::pre_quant_scale
    // for why), so the loop below never sees them. Without this pass an AWQ
    // checkpoint loads without complaint and then computes every GEMM against a
    // weight whose per-input-channel scaling was never undone — a model that
    // half-works, which is worse than one that fails.
    for (auto& [lin_name, lin] : linears) {
        const std::string pqs_key = prefix + lin_name + ".pre_quant_scale";
        auto pqs = src_fetch(src, pqs_key);
        if (!pqs) continue;
        auto cpu = src_cpu(src, pqs_key);
        lin->pre_quant_scale = cpu.to(src.dtype).to(src.device, /*non_blocking=*/true);
    }

    // ---- NVFP4 WEIGHT-ONLY (W4A16), BEFORE the parameter walk and driven off
    // the module map rather than it.
    //
    // use_nvfp4_weight_only parks an EMPTY tensor in the `weight` Parameter (the
    // real weights live in the weight_fp4 buffer), so after the first layer load
    // the parameter walk below skips these with numel()==0 and would never load
    // them again. Streaming re-loads every layer every forward, so driving this
    // from the walk would work exactly once.
    //
    // Everything here is issued on the caller's stream — inside the prefetcher
    // that is the copy stream — and nothing synchronises, so a layer's H→D and
    // its unswizzle overlap the previous layer's compute.
    // ---- INT8 + ConvRot, same reasoning as the NVFP4 block below: the weight
    // Parameter is left empty, so the parameter walk cannot drive this.
    if (src.int8_convrot) {
        for (auto& [lin_name, lin] : linears) {
            const std::string base = prefix + lin_name;
            const auto we = src_fetch(src, base + ".weight");
            const auto se = src_fetch(src, base + ".weight_scale");
            if (!we || !se || we.dtype != "I8" || we.shape.size() != 2) continue;

            auto wq = at::empty(c10::IntArrayRef(we.shape),
                                at::TensorOptions().device(src.device).dtype(torch::kInt8));
            if (raw_stream) {
                async_h2d_pinned(wq.data_ptr(), we.data, we.bytes, raw_stream, dev_idx);
            } else {
                wq.copy_(src_cpu(src, base + ".weight"), /*non_blocking=*/true);
            }
            // The per-output-channel scale is [N, 1] fp32 — 32 KiB at N=8192,
            // small enough that staging it through the ring costs more than the
            // copy saves, but it must land on the device for the epilogue kernel.
            auto sc = src_cpu(src, base + ".weight_scale")
                          .to(torch::kFloat32).to(src.device, /*non_blocking=*/true);

            int64_t gs = foxburrow::int8cr::kGroupSize;
            if (auto cq = src_fetch(src, base + ".comfy_quant")) {
                gs = foxburrow::int8cr::convrot_group_from_json(
                    reinterpret_cast<const char*>(cq.data), cq.bytes, base);
            }
            lin->use_int8_convrot(std::move(wq), std::move(sc), gs);
            // Park an EMPTY weight so the parameter walk below skips this linear:
            // it was installing the full-width bf16 tensor on top of the packed
            // one, doubling per-layer VRAM and PCIe traffic on every streamed layer.
            lin->weight.set_data(at::empty({0}, lin->weight.options()));
        }
    }

    if (src.nvfp4_weight_only) {
        for (auto& [lin_name, lin] : linears) {
            const std::string base = prefix + lin_name;
            const auto we  = src_fetch(src, base + ".weight");
            const auto se  = src_fetch(src, base + ".weight_scale");
            const auto se2 = src_fetch(src, base + ".weight_scale_2");
            if (!we || !se || !se2 || we.dtype != "U8" || we.shape.size() != 2) continue;

            const int64_t N = we.shape[0];
            const int64_t K = we.shape[1] * 2;   // two 4-bit values per byte

            auto stage = [&](const SrcTensor& s, const std::string& key,
                             c10::ScalarType dt) {
                auto g = at::empty(c10::IntArrayRef(s.shape),
                                   at::TensorOptions().device(src.device).dtype(dt));
                if (raw_stream) {
                    async_h2d_pinned(g.data_ptr(), s.data, s.bytes, raw_stream, dev_idx);
                } else {
                    g.copy_(src_cpu(src, key), /*non_blocking=*/true);
                }
                return g;
            };

            auto wq = stage(we, base + ".weight", torch::kUInt8);
            auto sc_raw = stage(se, base + ".weight_scale", c10::kFloat8_e4m3fn);
            // UNSWIZZLE ONCE, on this stream. Stored in ComfyUI's cuBLAS tile
            // layout; the W4A16 kernel indexes [N, K/16] per element.
            auto sc = foxburrow::nvfp4_unswizzle_scale(sc_raw, N, K / 16).contiguous();

            // weight_scale_2 stays on the HOST. LinearImpl::forward reads it with
            // .item<float>(), which on a CUDA tensor is a full sync of the compute
            // stream — 7 linears x 50 layers = 350 stalls per encode, each one
            // blocking the host thread that is supposed to be queuing the next
            // layer's prefetch. As a 4-byte CPU tensor the read is free and the
            // overlap survives. record_module_stream skips non-CUDA buffers, so
            // this is safe to leave registered.
            auto g2 = src_cpu(src, base + ".weight_scale_2").to(torch::kFloat32).contiguous();

            lin->use_nvfp4_weight_only(std::move(wq), std::move(sc), std::move(g2));
            lin->weight.set_data(at::empty({0}, lin->weight.options()));   // see the int8 arm above
        }
    }

    for (auto& kv : layer.named_parameters(/*recurse=*/true)) {
        auto& dst = kv.value();
        if (!dst.defined() || dst.numel() == 0) continue;
        const std::string file_key = prefix + kv.key();

        auto entry = src_fetch(src, file_key);
        if (!entry) {
            spdlog::warn("Qwen3 stream layer {}: {} MISSING in file", layer_idx, file_key);
            continue;
        }

        // Allocate GPU storage of the original (model-expected) shape, target dtype.
        // FP8 weights take a separate path below — for the Parameter
        // slot we still allocate bf16 storage so set_data doesn't
        // reject a fp8 transition.
        const auto dst_sizes = dst.sizes();
        auto tdt = at::isFloatingType(dst.scalar_type()) ? src.dtype : dst.scalar_type();
        dst.set_data(at::empty(dst_sizes,
                               at::TensorOptions().device(src.device).dtype(tdt)));

        // Re-fetch scale lookups (used by NVFP4 + fp8 branches below).
        const auto scale_entry  = src_fetch(src, file_key + "_scale");
        const auto scale2_entry = src_fetch(src, file_key + "_scale_2");

        // ---- NVFP4 path: weight_scale_2 (F32 scalar) exists → packed fp4 in U8.
        //
        // Hot path: raw async H→D of the packed u8 weight + fp8 block scales
        // straight from the pinned safetensors buffer, then do the dequant
        // ON GPU on the prefetcher's copy stream. The previous CPU dequant
        // was stalling the prefetcher's calling thread (~300+ ms / layer
        // accumulated across 8-9 NVFP4 params), preventing any overlap with
        // the previous layer's GPU compute. With the dequant on GPU, the
        // loader callback is just memcpy + a few cheap kernels and returns
        // immediately so the next layer's compute can fire.
        if (entry.dtype == "U8" && scale_entry && scale2_entry) {
            if (dst_sizes.size() != 2) {
                throw std::runtime_error("nvfp4: expected 2D weight at " + file_key);
            }
            // scale_2 is a single F32 — cheap to read as item().
            auto scale2_cpu = src_cpu(src, file_key + "_scale_2");
            const float gscale = scale2_cpu.to(torch::kFloat32).item<float>();

            // Stage the u8 packed weight on GPU. Shape from the file entry.
            auto u8_gpu = at::empty(
                c10::IntArrayRef(entry.shape),
                at::TensorOptions().device(src.device).dtype(torch::kUInt8));
            if (raw_stream) {
                async_h2d_pinned(u8_gpu.data_ptr(), entry.data,
                                 entry.bytes, raw_stream, dev_idx);
            } else {
                auto u8_cpu = src_cpu(src, file_key);
                u8_gpu.copy_(u8_cpu, /*non_blocking=*/true);
            }

            // Same for the per-block fp8 scales.
            auto scale_gpu = at::empty(
                c10::IntArrayRef(scale_entry.shape),
                at::TensorOptions().device(src.device).dtype(c10::kFloat8_e4m3fn));
            if (raw_stream) {
                async_h2d_pinned(scale_gpu.data_ptr(), scale_entry.data,
                                 scale_entry.bytes, raw_stream, dev_idx);
            } else {
                auto scale_cpu = src_cpu(src, file_key + "_scale");
                scale_gpu.copy_(scale_cpu, /*non_blocking=*/true);
            }

            // GPU dequant. dequant_nvfp4_to_bf16 is device-agnostic; with GPU
            // inputs every op (bitwise_*, index_select, stack, mul) runs on
            // the current stream (= copy stream inside prefetcher).
            //
            // BLOCKED SCALE. This call OMITTED the flag and so took the default,
            // false — the only NVFP4 call site in the tree that did; ltx_dit
            // (x2), gemma3_encoder and both nvfp4_native paths all pass true.
            // Every checkpoint ComfyUI's quantiser writes is blocked, and
            // reading a blocked scale as a plain one applies each scale to the
            // wrong 16 weights: the result is not an error, it is a model that
            // loads, runs, and emits confident nonsense.
            //
            // It went unnoticed because Z-Image and Flux2 — the only users of
            // this loader until now — ship fp8_mixed Qwen3, which takes the
            // F8_E4M3 branch below and never reaches here. MiniMax-H3's
            // Qwen3-VL-32B is the first NVFP4 file through this path, and the
            // symptom was exactly what the header warns about: the text encoder
            // produced plausible, prompt-varying, meaningless states, so video
            // generated cleanly and ignored the prompt entirely.
            auto bf16_gpu = dequant_nvfp4_to_bf16(u8_gpu, scale_gpu, gscale, dst_sizes[1],
                                                  /*blocked_scale=*/true);
            if (bf16_gpu.sizes() != dst_sizes) {
                std::string ds, bs;
                for (auto d : dst_sizes)        { ds += std::to_string(d) + "x"; }
                for (auto d : bf16_gpu.sizes()) { bs += std::to_string(d) + "x"; }
                spdlog::error("Qwen3 stream layer {}: NVFP4 dequant size mismatch '{}' dst=[{}] bf16=[{}]",
                              layer_idx, kv.key(), ds, bs);
                throw std::runtime_error("qwen3 nvfp4 dequant size mismatch on " + file_key);
            }
            // GPU→GPU copy into the param slot — same stream, no sync.
            dst.data().copy_(bf16_gpu, /*non_blocking=*/true);
            continue;
        }

        // ---- FP8 path: F8_E4M3 weight + F32 scalar scale (per-tensor scale).
        //
        // TWO sub-paths, picked by whether the device has fp8 tensor cores:
        //
        //   (a) NATIVE FP8 (sm_89+): keep the weight as fp8 e4m3 on GPU,
        //       leave dequant to foxburrow::nn::LinearImpl::forward via
        //       at::_scaled_mm. The corresponding weight_scale buffer
        //       is filled in a separate buffer-loading pass below
        //       (so the buffer's value lives on the same module as the
        //       weight, where forward can find it).
        //
        //   (b) DEQUANT FALLBACK (older GPUs): fp8 → bf16 on GPU, scaled
        //       by the per-tensor scale. Was the only path before; kept
        //       for completeness even though every card in the foxburrow
        //       fleet currently supports fp8 tensor cores.
        if (entry.dtype == "F8_E4M3" && scale_entry && src.is_fp8_mixed) {
            auto fp8_cpu = src_cpu(src, file_key);
            if (fp8_cpu.sizes() != dst_sizes) {
                std::string ds, fs;
                for (auto d : dst_sizes)       { ds += std::to_string(d) + "x"; }
                for (auto d : fp8_cpu.sizes()) { fs += std::to_string(d) + "x"; }
                spdlog::error("Qwen3 stream layer {}: FP8 shape mismatch '{}' dst=[{}] file=[{}]",
                              layer_idx, kv.key(), ds, fs);
                throw std::runtime_error("qwen3 fp8 shape mismatch on " + file_key);
            }
            // Lookup the parent LinearImpl from the parameter name
            // (e.g. "self_attn.q_proj.weight" → "self_attn.q_proj").
            const auto& param_key = kv.key();
            auto dot = param_key.rfind('.');
            foxburrow::nn::LinearImpl* lin = nullptr;
            if (dot != std::string::npos) {
                auto it = linears.find(param_key.substr(0, dot));
                if (it != linears.end()) lin = it->second;
            }
            // Plain fp8 native path is intentionally disabled — see
            // install_block_fp8_weights in s3_dit.cpp for the full
            // rationale. Short version: at B=1 the dynamic activation
            // quant in fp8_scaled_linear cancels (or exceeds) the fp8
            // tensor-core gain, so we'd be measurably slower than
            // dequant→bf16→at::linear. Re-enable only when a real
            // MXFP8/NVFP4 path makes it a win (or for batched
            // workloads). The dequant path below stays. [[foxburrow-fp8-native]]
            if (false /* lin && foxburrow::fp8::has_fp8_tensorcores(src.device) */) {
                // NATIVE FP8 PATH (disabled): would store fp8 storage
                // on LinearImpl::weight_fp8 + per-tensor scale.
                auto fp8_gpu = at::empty(dst_sizes,
                    at::TensorOptions().device(src.device).dtype(c10::kFloat8_e4m3fn));
                fp8_gpu.copy_(fp8_cpu, /*non_blocking=*/true);
                lin->weight_fp8 = std::move(fp8_gpu);
                auto sc_cpu = src_cpu(src, file_key + "_scale");
                auto sc_gpu = at::empty({1}, at::TensorOptions()
                                                .device(src.device)
                                                .dtype(torch::kFloat32));
                sc_gpu.copy_(sc_cpu.to(torch::kFloat32), /*non_blocking=*/true);
                lin->weight_scale = std::move(sc_gpu);
            } else {
                // Fallback: dequant fp8 → bf16, write to the Parameter.
                auto sc_cpu = src_cpu(src, file_key + "_scale");
                const float scale = sc_cpu.to(torch::kFloat32).item<float>();
                auto fp8_gpu = at::empty(dst_sizes,
                    at::TensorOptions().device(src.device).dtype(c10::kFloat8_e4m3fn));
                // Raw async H→D from the pinned safetensors buffer (bypass the
                // libtorch copy_ path that was forcing this synchronous).
                async_h2d_pinned(fp8_gpu.data_ptr(), entry.data,
                                 entry.bytes, raw_stream, dev_idx);
                dst.data().copy_(
                    fp8_gpu.to(torch::kFloat32).mul_(scale).to(torch::kBFloat16),
                    /*non_blocking=*/true);
            }
            continue;
        }

        // ---- Direct load (BF16, F32, norms, etc.) — must match dst shape.
        auto cpu = src_cpu(src, file_key);
        if (cpu.sizes() != dst_sizes) {
            std::string ds, cs;
            for (auto d : dst_sizes)   { ds += std::to_string(d) + "x"; }
            for (auto d : cpu.sizes()) { cs += std::to_string(d) + "x"; }
            spdlog::error("Qwen3 stream layer {}: DIRECT shape mismatch '{}' dst=[{}] file=[{}] dtype={}",
                          layer_idx, kv.key(), ds, cs, entry.dtype);
            throw std::runtime_error("qwen3 direct-load shape mismatch on " + file_key);
        }
        if (cpu.scalar_type() == dst.scalar_type() && raw_stream) {
            // Same-dtype fast path: raw async H→D direct from the pinned
            // safetensors buffer. Skips libtorch's copy_ which goes sync
            // on from_blob sources.
            async_h2d_pinned(dst.data_ptr(), entry.data, entry.bytes,
                             raw_stream, dev_idx);
        } else {
            // Cross-dtype: CPU convert (rare for Qwen3 norms/embeds), then
            // pinned-host stage so the GPU copy is genuinely async too.
            auto staged = cpu;
            if (staged.scalar_type() != dst.scalar_type()) {
                staged = staged.to(dst.scalar_type());
            }
            // pin_memory() copies bytes into a cudaHostAlloc'd buffer, which
            // libtorch DOES recognize as pinned → non_blocking copy honored.
            staged = staged.pin_memory();
            dst.data().copy_(staged, /*non_blocking=*/true);
        }
    }

    if (sync_at_end && src.device.is_cuda()) {
        auto stream = at::cuda::getCurrentCUDAStream(src.device.index());
        cudaStreamSynchronize(stream.stream());
    }
}

// record_stream the consumer (compute) stream onto a GPU tensor's storage
// before its last reference is dropped. Qwen3 layer weights are FILLED on the
// prefetcher's COPY stream and READ on the COMPUTE stream during forward. The
// free we trigger here (re-seating onto CPU storage) is observed by the caching
// allocator on this host thread's current stream, NOT the compute stream that
// may still be reading. Without this record the allocator could recycle the
// freed storage into the next copy-stream layer load and overwrite weights the
// compute stream is still reading (WAR / use-after-free → torn/wrong weights).
// Recording the compute stream defers reuse until the compute stream finishes
// its last enqueued read. No value change; only the allocator's safe-reuse point.
static inline void record_compute_stream_(torch::Tensor& t) {
    if (!t.defined() || !t.is_cuda()) return;
    auto cs = at::cuda::getCurrentCUDAStream(t.device().index());
    c10::cuda::CUDACachingAllocator::recordStream(t.storage().data_ptr(), cs);
}

void stream_unload_qwen_layer(torch::nn::Module& layer) {
    torch::NoGradGuard ng;
    for (auto& kv : layer.named_parameters(/*recurse=*/true)) {
        auto& t = kv.value();
        if (!t.defined() || t.numel() == 0) continue;
        // Pin the GPU storage to the compute stream before dropping it, so the
        // allocator won't recycle it under an in-flight forward read.
        record_compute_stream_(t);
        // Re-seat onto lazy-mmap CPU storage of same shape; the old GPU
        // storage drops as soon as no other tensor references it.
        t.set_data(at::empty(t.sizes(),
                             at::TensorOptions().device(torch::kCPU).dtype(t.scalar_type())));
    }
    // Drop fp8-native scratch tensors held outside the Module's
    // parameter/buffer machinery. These are populated by the loader
    // via dynamic_cast<LinearImpl*>; we walk the same way here.
    for (auto& mk : layer.named_modules()) {
        if (auto* lin = mk.value()->as<foxburrow::nn::LinearImpl>()) {
            record_compute_stream_(lin->weight_fp8);
            record_compute_stream_(lin->weight_scale);
            record_compute_stream_(lin->pre_quant_scale);
            lin->weight_fp8         = torch::Tensor{};
            lin->weight_scale       = torch::Tensor{};
            lin->pre_quant_scale    = torch::Tensor{};
            // NVFP4 weight-only storage is REGISTERED BUFFERS, so neither the
            // parameter walk above nor the three assignments here reach it —
            // without this the packed weights of every streamed layer stay
            // resident and streaming saves nothing at all.
            //
            // Re-seat rather than clear, and re-seat to a zero-element tensor of
            // the SAME device and dtype: use_nvfp4_weight_only's adopt() only
            // takes its set_data path when both match, and that path is what
            // keeps the module's buffer map pointing at live storage. Clearing
            // to an undefined tensor would send the next load down `dst = src`,
            // leaving the registered buffer stale.
            auto drop_buffer = [](torch::Tensor& t) {
                if (!t.defined() || !t.is_cuda()) return;   // scale_2 lives on the host
                record_compute_stream_(t);
                t.set_data(at::empty({0}, t.options()));
            };
            drop_buffer(lin->weight_fp4);
            drop_buffer(lin->weight_scale_plain);
            drop_buffer(lin->weight_int8);
            drop_buffer(lin->weight_int8_scale);
            lin->loras.clear();
        }
    }
}

}  // namespace

namespace {

// HF GPT-style rotary embedding: split last dim into two halves and rotate
// pairwise. We split last dim into half-1 + half-2, and rotate
//   out_a = x_a * cos - x_b * sin
//   out_b = x_a * sin + x_b * cos
// Where (x_a, x_b) = x.split(half, dim=-1).
torch::Tensor apply_rope(const torch::Tensor& x,
                         const torch::Tensor& cos,
                         const torch::Tensor& sin)
{
    // x: [B, H, T, D]. cos/sin: [T, D].
    auto cos_b = cos.unsqueeze(0).unsqueeze(0);  // [1, 1, T, D]
    auto sin_b = sin.unsqueeze(0).unsqueeze(0);
    const auto D = x.size(-1);
    auto x_a = x.slice(-1, 0, D / 2);
    auto x_b = x.slice(-1, D / 2, D);
    // rotate_half(x) == cat([-x_b, x_a], -1)
    auto rotated = torch::cat({-x_b, x_a}, /*dim=*/-1);
    return x * cos_b + rotated * sin_b;
}

}  // namespace

// ---------- Qwen3Attention ----------

Qwen3AttentionImpl::Qwen3AttentionImpl(int hidden_size, int num_heads,
                                       int num_kv_heads, int head_dim,
                                       double /*rope_theta*/)
    : hidden_(hidden_size), num_heads_(num_heads), num_kv_heads_(num_kv_heads),
      head_dim_(head_dim)
{
    const int q_out = num_heads_ * head_dim_;
    const int kv_out = num_kv_heads_ * head_dim_;
    q_proj = register_module("q_proj", foxburrow::nn::Linear(hidden_, q_out, /*bias=*/false));
    k_proj = register_module("k_proj", foxburrow::nn::Linear(hidden_, kv_out, /*bias=*/false));
    v_proj = register_module("v_proj", foxburrow::nn::Linear(hidden_, kv_out, /*bias=*/false));
    o_proj = register_module("o_proj", foxburrow::nn::Linear(q_out, hidden_, /*bias=*/false));
    q_norm = register_module("q_norm", RMSNorm(head_dim_, /*eps=*/1e-6));
    k_norm = register_module("k_norm", RMSNorm(head_dim_, /*eps=*/1e-6));
}

torch::Tensor Qwen3AttentionImpl::forward(const torch::Tensor& x,
                                          const torch::Tensor& cos,
                                          const torch::Tensor& sin)
{
    const auto B = x.size(0);
    const auto T = x.size(1);

    auto q = q_proj->forward(x).view({B, T, num_heads_, head_dim_});       // [B, T, Hq, D]
    auto k = k_proj->forward(x).view({B, T, num_kv_heads_, head_dim_});    // [B, T, Hkv, D]
    auto v = v_proj->forward(x).view({B, T, num_kv_heads_, head_dim_});

    // Per-head RMSNorm on q/k (applied on last dim D before RoPE).
    q = q_norm->forward(q);
    k = k_norm->forward(k);

    // [B, T, H, D] -> [B, H, T, D]
    q = q.transpose(1, 2);
    k = k.transpose(1, 2);
    v = v.transpose(1, 2);

    // RoPE on q and k.
    q = apply_rope(q, cos, sin);
    k = apply_rope(k, cos, sin);

    // GQA: repeat KV heads to match Q heads.
    if (num_heads_ != num_kv_heads_) {
        const int repeat = num_heads_ / num_kv_heads_;
        k = k.repeat_interleave(repeat, /*dim=*/1);
        v = v.repeat_interleave(repeat, /*dim=*/1);
    }

    // SDPA (no causal mask — encoding doesn't need causality for our use).
    // Actually: Qwen3 was trained as a causal LM. For text encoding for
    // diffusion, both diffusers' usage and Z-Image expect the standard
    // causal mask. We pass is_causal=true.
    auto attn = at::scaled_dot_product_attention(
        q, k, v, /*attn_mask=*/{}, /*dropout_p=*/0.0, /*is_causal=*/true);

    attn = attn.transpose(1, 2).contiguous().view({B, T, num_heads_ * head_dim_});
    return o_proj->forward(attn);
}

// ---------- Qwen3MLP ----------

Qwen3MLPImpl::Qwen3MLPImpl(int hidden_size, int intermediate_size) {
    gate_proj = register_module("gate_proj", foxburrow::nn::Linear(hidden_size, intermediate_size, /*bias=*/false));
    up_proj   = register_module("up_proj",   foxburrow::nn::Linear(hidden_size, intermediate_size, /*bias=*/false));
    down_proj = register_module("down_proj", foxburrow::nn::Linear(intermediate_size, hidden_size, /*bias=*/false));
}

torch::Tensor Qwen3MLPImpl::forward(const torch::Tensor& x) {
    auto g = torch::silu(gate_proj->forward(x));
    auto u = up_proj->forward(x);
    return down_proj->forward(g * u);
}

// ---------- Qwen3DecoderLayer ----------

Qwen3DecoderLayerImpl::Qwen3DecoderLayerImpl(int hidden_size, int intermediate_size,
                                             int num_heads, int num_kv_heads,
                                             int head_dim, double rope_theta)
{
    self_attn = register_module("self_attn",
        Qwen3Attention(hidden_size, num_heads, num_kv_heads, head_dim, rope_theta));
    mlp = register_module("mlp", Qwen3MLP(hidden_size, intermediate_size));
    input_layernorm = register_module("input_layernorm", RMSNorm(hidden_size, /*eps=*/1e-6));
    post_attention_layernorm = register_module("post_attention_layernorm", RMSNorm(hidden_size, /*eps=*/1e-6));
}

torch::Tensor Qwen3DecoderLayerImpl::forward(const torch::Tensor& x,
                                             const torch::Tensor& cos,
                                             const torch::Tensor& sin)
{
    auto h = x + self_attn->forward(input_layernorm->forward(x), cos, sin);
    h = h + mlp->forward(post_attention_layernorm->forward(h));
    return h;
}

// ---------- Qwen3Model ----------

Qwen3ModelImpl::~Qwen3ModelImpl() = default;

Qwen3ModelImpl::Qwen3ModelImpl(int vocab_size, int hidden_size, int num_layers,
                               int num_heads, int num_kv_heads, int head_dim,
                               int intermediate_size, double rope_theta, int max_pos)
    : num_layers_(num_layers), head_dim_(head_dim), max_pos_(max_pos),
      rope_theta_(rope_theta)
{
    embed_tokens = register_module("embed_tokens",
        foxburrow::nn::Embedding(vocab_size, hidden_size));
    layers = register_module("layers", torch::nn::ModuleList());
    for (int i = 0; i < num_layers; ++i) {
        layers->push_back(Qwen3DecoderLayer(hidden_size, intermediate_size,
                                            num_heads, num_kv_heads, head_dim, rope_theta));
    }
    norm = register_module("norm", RMSNorm(hidden_size, /*eps=*/1e-6));
}

void Qwen3ModelImpl::build_freqs_(int seq_len, torch::Device device, c10::ScalarType dtype) {
    // STAGE EPOCH — see the member declaration. Without it this cache is the
    // same defect quantize_dynamic's scratch had: every condition below stays
    // true across a stage boundary while the bytes are handed to another
    // tenant, and the reuse test is LOOSER than that one was -- `size(0) >=
    // seq_len` means that once built for a long prompt it is reused for every
    // shorter prompt forever, so a single stale build poisons RoPE for every
    // later text-encode on this module. Reached by Anima, Z-Image and Flux2.
    const std::uint64_t epoch_now = fb::stage_epoch();
    if (cached_cos_.defined() && cached_cos_.size(0) >= seq_len &&
        cached_cos_.device() == device && cached_cos_.scalar_type() == dtype &&
        rope_epoch_ == epoch_now)
    {
        return;
    }
    rope_epoch_ = epoch_now;
    // Standard RoPE: theta^-(2i/D) for i in [0, D/2).
    const int D = head_dim_;
    auto inv_freq = torch::arange(0, D, 2, torch::TensorOptions().dtype(torch::kFloat32).device(device))
                        .div(static_cast<float>(D));
    inv_freq = torch::pow(static_cast<float>(rope_theta_), -inv_freq);
    // positions: [seq_len]
    auto pos = torch::arange(seq_len, torch::TensorOptions().dtype(torch::kFloat32).device(device));
    auto freqs = pos.unsqueeze(1) * inv_freq.unsqueeze(0);   // [T, D/2]
    // HF Qwen does cat([freqs, freqs], dim=-1) to match the rotate_half layout.
    auto emb = torch::cat({freqs, freqs}, /*dim=*/-1);       // [T, D]
    cached_cos_ = emb.cos().to(dtype);
    cached_sin_ = emb.sin().to(dtype);
}

torch::Tensor Qwen3ModelImpl::encode_penultimate(const torch::Tensor& input_ids) {
    if (input_ids.dim() != 2) {
        throw std::invalid_argument("Qwen3: input_ids must be [B, T]");
    }
    const auto B = input_ids.size(0);
    const auto T = input_ids.size(1);
    auto device = input_ids.device();

    // Embeddings.
    auto h = embed_tokens->forward(input_ids);  // [B, T, hidden]

    // RoPE freqs (in the embedding's dtype, on the embedding's device).
    build_freqs_(static_cast<int>(T), device, h.scalar_type());
    auto cos = cached_cos_.slice(0, 0, T);
    auto sin = cached_sin_.slice(0, 0, T);

    // Modern HF transformers' output_hidden_states is
    //   (embed, layer0_out, ..., layerN-1_out, final_norm_out)
    // so hidden_states[-2] = layerN-1_out (output of the final decoder layer,
    // BEFORE final norm). We therefore run ALL layers and skip self->norm.
    const auto N = layers->size();

    // Lazy prefetcher init — same pattern as S3DiT. When enabled, each
    // layer's H→D weight load runs on a dedicated copy CUDA stream while
    // the compute stream forwards the previous layer. Per-tensor FP8 /
    // NVFP4 dispatch from stream_load_qwen_layer still runs inside the
    // loader callback, so the prefetcher stays format-agnostic.
    if (streamer_.enabled() && !prefetcher_ && N > 0) {
        prefetcher_ = std::make_unique<BlockPrefetcher>(
            streamer_.device, streamer_.dtype);
        // No mapper needed for the callback variant — stream_load_qwen_layer
        // composes its own keys.
        // Named BEFORE configure_lookahead, which is where the ring is claimed.
        prefetcher_->set_tenant(streamer_.tenant);
        prefetcher_->configure(streamer_.file, /*mapper=*/{});
        prefetcher_->configure_lookahead(*layers[0], streamer_.prefetch_depth);
    }

    if (!streamer_.enabled() || !prefetcher_) {
        for (std::size_t i = 0; i < N; ++i) {
            h = layers[i]->as<Qwen3DecoderLayerImpl>()->forward(h, cos, sin);
        }
        (void)B;
        return h;
    }

    prefetcher_->reset();
    const int D = std::min(prefetcher_->lookahead(), static_cast<int>(N));

    // Pre-prime the pipeline: kick off the first D async loads.
    for (int j = 0; j < D; ++j) {
        auto& block = *layers[j];
        const int layer_idx = j;
        prefetcher_->prefetch_via_loader([&block, layer_idx, this]() {
            stream_load_qwen_layer(block, layer_idx, streamer_,
                                   /*sync_at_end=*/false);
        });
    }

    for (std::size_t i = 0; i < N; ++i) {
        // Compute stream waits for layer i's load event to complete.
        prefetcher_->wait_for_next();

        // Forward on compute stream.
        h = layers[i]->as<Qwen3DecoderLayerImpl>()->forward(h, cos, sin);

        // Issue the next prefetch (layer i+D) on the copy stream.
        const int next = static_cast<int>(i) + D;
        if (next < static_cast<int>(N)) {
            auto& nblock = *layers[next];
            const int nidx = next;
            prefetcher_->prefetch_via_loader([&nblock, nidx, this]() {
                stream_load_qwen_layer(nblock, nidx, streamer_,
                                       /*sync_at_end=*/false);
            });
        }

        // Drop layer i's GPU storage. libtorch's caching allocator defers
        // the actual free until the in-flight forward kernels complete,
        // so this is safe even though the compute stream may still be
        // running layer i's forward asynchronously.
        stream_unload_qwen_layer(*layers[i]);
    }
    prefetcher_->synchronize();
    (void)B;
    return h;
}

// ---------------------------------------------------------------------------
// encode_concat_layers — capture hidden states after layers in
// `layer_idxs` (0-indexed) and concatenate along feature dim. Used by
// FLUX.2-klein-9B's text-encoder convention.
// ---------------------------------------------------------------------------
torch::Tensor Qwen3ModelImpl::encode_concat_layers(
    const torch::Tensor& input_ids,
    const std::vector<int>& layer_idxs)
{
    // Inference-only. Without this, the autograd graph keeps a reference to
    // every layer's parameters AS WE FORWARD THROUGH THEM, so the subsequent
    // stream_unload_qwen_layer's set_data(CPU empty) doesn't actually drop
    // the GPU storage (refcount never reaches zero) → 36 layers worth of
    // GPU memory accumulates and OOMs on Qwen3-8B.
    torch::NoGradGuard ng;

    if (input_ids.dim() != 2) {
        throw std::invalid_argument("Qwen3: input_ids must be [B, T]");
    }
    const auto T = input_ids.size(1);
    auto device = input_ids.device();
    auto h = embed_tokens->forward(input_ids);

    build_freqs_(static_cast<int>(T), device, h.scalar_type());
    auto cos = cached_cos_.slice(0, 0, T);
    auto sin = cached_sin_.slice(0, 0, T);

    const auto N = layers->size();

    // Validate / pre-sort layer indices for the capture pass.
    std::vector<int> wanted(layer_idxs.begin(), layer_idxs.end());
    for (int idx : wanted) {
        TORCH_CHECK(idx >= 0 && idx < static_cast<int>(N),
            "encode_concat_layers: layer idx ", idx,
            " out of range [0, ", N, ")");
    }
    std::vector<torch::Tensor> captures(wanted.size());
    auto maybe_capture = [&](int layer_i, const torch::Tensor& hi) {
        for (size_t j = 0; j < wanted.size(); ++j) {
            if (wanted[j] == layer_i) captures[j] = hi.clone();
        }
    };

    // Lazy prefetcher init — same pattern as encode_penultimate. Without
    // this the streaming branch is skipped and the non-streaming path
    // forwards on the layers' CPU-empty placeholder weights (→ device-
    // mismatch crash at the first matmul against the GPU activations).
    if (streamer_.enabled() && !prefetcher_ && N > 0) {
        prefetcher_ = std::make_unique<BlockPrefetcher>(
            streamer_.device, streamer_.dtype);
        prefetcher_->set_tenant(streamer_.tenant);
        prefetcher_->configure(streamer_.file, /*mapper=*/{});
        prefetcher_->configure_lookahead(*layers[0], streamer_.prefetch_depth);
    }

    auto trace_mem = [&](const char* tag) {
        if (!streamer_.device.is_cuda()) return;
        c10::cuda::CUDAGuard g(streamer_.device);
        std::size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        spdlog::info("[qwen3] {}: free={:.2f}GB used={:.2f}GB",
            tag, free_b / 1024.0 / 1024.0 / 1024.0,
            (total_b - free_b) / 1024.0 / 1024.0 / 1024.0);
    };
    trace_mem("encode_concat_layers start");

    if (!streamer_.enabled() || !prefetcher_) {
        for (std::size_t i = 0; i < N; ++i) {
            h = layers[i]->as<Qwen3DecoderLayerImpl>()->forward(h, cos, sin);
            maybe_capture(static_cast<int>(i), h);
        }
    } else {
        prefetcher_->reset();
        const int D = std::min(prefetcher_->lookahead(), static_cast<int>(N));
        for (int j = 0; j < D; ++j) {
            auto& block = *layers[j];
            const int layer_idx = j;
            prefetcher_->prefetch_via_loader([&block, layer_idx, this]() {
                stream_load_qwen_layer(block, layer_idx, streamer_,
                                       /*sync_at_end=*/false);
            });
        }
        for (std::size_t i = 0; i < N; ++i) {
            prefetcher_->wait_for_next();
            h = layers[i]->as<Qwen3DecoderLayerImpl>()->forward(h, cos, sin);
            maybe_capture(static_cast<int>(i), h);
            const int next = static_cast<int>(i) + D;
            if (next < static_cast<int>(N)) {
                auto& nblock = *layers[next];
                const int nidx = next;
                prefetcher_->prefetch_via_loader([&nblock, nidx, this]() {
                    stream_load_qwen_layer(nblock, nidx, streamer_,
                                           /*sync_at_end=*/false);
                });
            }
            stream_unload_qwen_layer(*layers[i]);
            if (i % 8 == 0 || i + 1 == N) {
                trace_mem(("after layer " + std::to_string(i)).c_str());
            }
        }
        prefetcher_->synchronize();
    }

    for (size_t j = 0; j < captures.size(); ++j) {
        TORCH_CHECK(captures[j].defined(),
            "encode_concat_layers: layer ", wanted[j], " not captured");
    }
    return torch::cat(captures, /*dim=*/-1);
}

// ---------------------------------------------------------------------------
// encode_embeds_mrope — VLM-conditioned encode. See the header for why the
// embeddings, the rope tables and the deepstack features all come from outside.
// ---------------------------------------------------------------------------
torch::Tensor Qwen3ModelImpl::encode_embeds_mrope(
    const torch::Tensor& embeds,
    const torch::Tensor& cos, const torch::Tensor& sin,
    const std::vector<torch::Tensor>& deepstack,
    const torch::Tensor& visual_mask)
{
    torch::NoGradGuard ng;
    TORCH_CHECK(embeds.dim() == 3, "encode_embeds_mrope: embeds must be [B, T, H]");

    auto h = embeds;
    const auto N = layers->size();

    // DeepStack injection: after layer i, add feature set i at the image rows.
    // It is an in-place scatter on a masked view rather than a full-tensor add
    // because the features cover only the image tokens.
    auto inject = [&](std::size_t i) {
        if (i >= deepstack.size() || !deepstack[i].defined()) return;
        TORCH_CHECK(visual_mask.defined(),
                    "encode_embeds_mrope: deepstack features without a visual mask");
        auto rows = h.index({visual_mask});
        h.index_put_({visual_mask}, rows + deepstack[i].to(rows.options()));
    };

    if (streamer_.enabled() && !prefetcher_ && N > 0) {
        prefetcher_ = std::make_unique<BlockPrefetcher>(streamer_.device, streamer_.dtype);
        prefetcher_->set_tenant(streamer_.tenant);
        prefetcher_->configure(streamer_.file, /*mapper=*/{});
        prefetcher_->configure_lookahead(*layers[0], streamer_.prefetch_depth);
    }

    if (!streamer_.enabled() || !prefetcher_) {
        for (std::size_t i = 0; i < N; ++i) {
            h = layers[i]->as<Qwen3DecoderLayerImpl>()->forward(h, cos, sin);
            inject(i);
        }
        return h;
    }

    prefetcher_->reset();
    const int D = std::min(prefetcher_->lookahead(), static_cast<int>(N));
    for (int j = 0; j < D; ++j) {
        auto& block = *layers[j];
        const int layer_idx = j;
        prefetcher_->prefetch_via_loader([&block, layer_idx, this]() {
            stream_load_qwen_layer(block, layer_idx, streamer_, /*sync_at_end=*/false);
        });
    }
    for (std::size_t i = 0; i < N; ++i) {
        prefetcher_->wait_for_next();
        h = layers[i]->as<Qwen3DecoderLayerImpl>()->forward(h, cos, sin);
        inject(i);
        const int next = static_cast<int>(i) + D;
        if (next < static_cast<int>(N)) {
            auto& nblock = *layers[next];
            const int nidx = next;
            prefetcher_->prefetch_via_loader([&nblock, nidx, this]() {
                stream_load_qwen_layer(nblock, nidx, streamer_, /*sync_at_end=*/false);
            });
        }
        stream_unload_qwen_layer(*layers[i]);
    }
    prefetcher_->synchronize();
    return h;
}

}  // namespace foxburrow
