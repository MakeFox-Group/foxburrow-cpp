#include "foxburrow/image_ops.hpp"

#include "foxburrow/bgremover_cache.hpp"
#include "foxburrow/birefnet.hpp"
#include "foxburrow/image_io.hpp"
#include "foxburrow/png_writer.hpp"
#include "foxburrow/tagger.hpp"
#include "foxburrow/tagger_cache.hpp"
#include "foxburrow/vlm_cache.hpp"
#include "foxburrow/vram_registry.hpp"
#include "foxburrow/oom_recovery.hpp"

#include <chrono>

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDACachingAllocator.h>

#include <algorithm>
#include <stdexcept>

namespace foxburrow {

namespace {

std::string resolve_tagger(const std::string& requested) {
    if (!requested.empty()) return requested;
    auto names = global_tagger_cache().available_names();
    if (names.empty()) {
        throw std::runtime_error("no tagger models found in --taggers-dir");
    }
    auto it = std::find(names.begin(), names.end(), std::string("JTP_PILOT2"));
    return (it != names.end()) ? *it : names.front();
}

std::string resolve_bgremover(const std::string& requested) {
    if (!requested.empty()) return requested;
    auto names = global_bgremover_cache().available_names();
    if (names.empty()) {
        throw std::runtime_error("no bgremover models found in --bgremovers-dir");
    }
    auto it = std::find(names.begin(), names.end(), std::string("RMBG-2.0"));
    return (it != names.end()) ? *it : names.front();
}

}  // namespace

nlohmann::json run_tag(const TagParams& params, torch::Device device) {
    if (params.input.empty()) {
        throw std::runtime_error("empty body (expected image bytes)");
    }
    const std::string mname = resolve_tagger(params.tagger_name);

    auto img_hwc = decode_image_bytes(params.input, /*prefer_rgba=*/true);
    auto tagger  = global_tagger_cache().get(mname, device);
    // The tagger shares the GPU with generation; on a full card its forward
    // activations OOM (e.g. swiglu intermediates). Wrap it in the same
    // recovery machinery generation uses — on OOM, drain the caching pool and
    // evict NON-pinned residents (generation UNet/CLIP/VAE), then retry. The
    // tagger model is pinned, so it survives eviction and the tag job
    // completes instead of failing. Reactive (vs. a pre-flight reserve) is
    // correct here because a co-scheduled generation job can fill the card
    // AFTER placement.
    torch::Tensor probs;
    if (auto* reg = vram_registry_for(device); reg && device.is_cuda()) {
        // MEASURE the tagger forward's true transient peak via the caching
        // allocator's peak stat (captures the mid-forward peak even though it's
        // freed by return — a free-delta probe would miss it), then set a
        // PERSISTENT workspace reservation so generation admission leaves this
        // much physically free on this card. After the first tag job the
        // reservation guarantees no further tagger OOM; the first job is
        // covered by the drain-only retry below. No guessed constant — the
        // tagger's fixed-size input makes the measured peak stable.
        // (Concurrency only inflates the reading → still safe.)
        namespace cca = c10::cuda::CUDACachingAllocator;
        const int didx = device.index();
        std::size_t before = 0;
        {
            c10::cuda::CUDAGuard g(device);
            before = cca::getDeviceStats(didx).allocated_bytes[0].current;
            cca::resetPeakStats(didx);
        }
        // The WS tag path runs this forward on the tagger thread-pool, NOT the
        // device's GpuRunner — concurrently with whatever generation is running
        // on the same card. So OOM recovery here must NEVER evict registry
        // entries: those belong to a concurrent generation on the owning runner
        // thread, and tearing down its in-flight UNet/CLIP/VAE from this foreign
        // thread is a cross-thread data race / UAF on the live torch modules.
        // Instead, on OOM only drain THIS forward's own caching-allocator
        // blocks and retry once; if it still OOMs, the tag fails cleanly (never
        // dragging down an in-flight generation). The pinned-workspace
        // reservation below keeps generation admission leaving room so this
        // drain-only path essentially never has to fail.
        auto tag_body = [&] {
            return tagger->forward_image(img_hwc, device, c10::kHalf);
        };
        try {
            probs = tag_body();
        } catch (const c10::OutOfMemoryError&) {
            { c10::cuda::CUDAGuard g(device);
              cca::emptyCache(); }
            probs = tag_body();   // one retry after drain; propagate if it OOMs again
        } catch (const c10::Error& e) {
            if (!is_cuda_oom(e)) throw;
            { c10::cuda::CUDAGuard g(device);
              cca::emptyCache(); }
            probs = tag_body();
        }
        {
            c10::cuda::CUDAGuard g(device);
            torch::cuda::synchronize(didx);
            const std::size_t peak = cca::getDeviceStats(didx).allocated_bytes[0].peak;
            const std::size_t workspace = (peak > before) ? (peak - before) : 0;
            if (workspace > 0) {
                // +10% headroom over the measured peak for run-to-run variance.
                reg->reserve_pinned_workspace(workspace + workspace / 10);
            }
        }
    } else {
        probs = tagger->forward_image(img_hwc, device, c10::kHalf);
    }
    auto top     = jtp_top_tags(probs, tagger->tags(),
                                params.threshold, params.top_k);

    nlohmann::json out;
    out["model"]        = mname;
    out["architecture"] = tagger->architecture();
    out["device"]       = device.str();
    out["count"]        = top.size();
    nlohmann::json arr  = nlohmann::json::array();
    for (const auto& r : top) {
        arr.push_back({{"tag", r.tag}, {"score", r.score}});
    }
    out["tags"] = std::move(arr);
    return out;
}

std::vector<std::uint8_t> run_bgremove(const BgremoveParams& params,
                                       torch::Device device) {
    if (params.input.empty()) {
        throw std::runtime_error("empty body (expected image bytes)");
    }
    const std::string mname = resolve_bgremover(params.bgremover_name);

    auto img_hwc = decode_image_bytes(params.input, /*prefer_rgba=*/false);
    const int H = static_cast<int>(img_hwc.size(0));
    const int W = static_cast<int>(img_hwc.size(1));
    const int C = static_cast<int>(img_hwc.size(2));

    auto loaded = global_bgremover_cache().get(mname, device);
    auto inp    = birefnet_preprocess(img_hwc, device, c10::kHalf);
    torch::Tensor logit;
    {
        torch::NoGradGuard ng;
        // BiRefNet runs full-resolution (no tiling); on a full GPU it OOMs.
        // Same recovery as generation/tagger/upscale: on OOM, drain the cache
        // + evict NON-pinned residents (the co-resident generation models) and
        // retry. Empty active set is safe — recovery evicts lowest-score
        // (stale generation weights) first; the just-loaded BiRefNet is
        // highest-score and won't be reached before the alloc fits.
        auto run = [&]() -> torch::Tensor {
            auto outs = loaded.model->forward(inp);
            if (device.is_cuda()) {
                c10::cuda::CUDAGuard g(device);
                torch::cuda::synchronize(device.index());
            }
            return outs.back().squeeze(0).squeeze(0);
        };
        if (auto* reg = vram_registry_for(device); reg && device.is_cuda()) {
            logit = with_oom_recovery(device, *reg, /*active=*/{}, run);
        } else {
            logit = run();
        }
    }
    auto alpha = birefnet_postprocess_alpha(logit, H, W);
    // Drop intermediates and drain the caching allocator. Same rationale
    // as run_upscale: BiRefNet produces a logit tensor at the input
    // resolution which can be tens of MiB at high-res; without an
    // explicit drain the caching pool grows monotonically across
    // back-to-back /bgremove calls. See [foxburrow upscale leak] for
    // the symptom this prevents.
    inp.reset();
    logit.reset();
    if (device.is_cuda()) {
        c10::cuda::CUDAGuard g(device);
        torch::cuda::synchronize(device.index());
        c10::cuda::CUDACachingAllocator::emptyCache();
    }
    const std::uint8_t* a   = alpha.data_ptr<std::uint8_t>();
    const std::uint8_t* src = img_hwc.data_ptr<std::uint8_t>();

    if (params.output_format == "alpha") {
        std::vector<std::uint8_t> rgb(static_cast<std::size_t>(H) * W * 3);
        for (std::size_t i = 0; i < static_cast<std::size_t>(H) * W; ++i) {
            rgb[3 * i + 0] = a[i];
            rgb[3 * i + 1] = a[i];
            rgb[3 * i + 2] = a[i];
        }
        return encode_png_rgb(W, H, rgb);
    }
    std::vector<std::uint8_t> rgba(static_cast<std::size_t>(H) * W * 4);
    for (std::size_t i = 0; i < static_cast<std::size_t>(H) * W; ++i) {
        if (C >= 3) {
            rgba[4 * i + 0] = src[C * i + 0];
            rgba[4 * i + 1] = src[C * i + 1];
            rgba[4 * i + 2] = src[C * i + 2];
        } else {
            rgba[4 * i + 0] = src[i];
            rgba[4 * i + 1] = src[i];
            rgba[4 * i + 2] = src[i];
        }
        rgba[4 * i + 3] = a[i];
    }
    return encode_png_rgba(W, H, rgba);
}

nlohmann::json run_caption(const CaptionParams& params, torch::Device device) {
    if (params.input.empty()) {
        throw std::runtime_error("empty body (expected image bytes)");
    }
    if (!device.is_cuda()) {
        throw std::runtime_error("caption requires a CUDA device");
    }

    auto t0 = std::chrono::steady_clock::now();

    // Aux admission (Finding 1) — the reservation MUST precede the VLM LOAD, not
    // just the forward: global_vlm_cache().get() cold-loads the ~6 GiB JoyCaption
    // weights, so evict the co-resident generation models BEFORE get() (held
    // across both load and forward) or the weight load itself OOMs on a busy
    // card. ~9 GiB covers the 6 GiB weights + the vision/KV/prefill transient.
    // On a cold load nothing VLM is resident yet (keep empty); on a warm load the
    // resident VLM is protected. The pre-throw OOM observer means reactive
    // recovery alone can't keep "0 throws"; the with_oom_recovery wrap is residual.
    auto* reg = vram_registry_for(device);
    VRAMReservation cap_resv;
    if (reg) {
        std::unordered_set<VRAMRegistry::Token> keep;
        for (const auto& e : reg->snapshot())
            if (e.family == "vlm") keep.insert(e.token);
        cap_resv = reg->reserve_aux(std::size_t{9} << 30, keep);
    }

    auto jc = global_vlm_cache().get(device);

    JoyCaptionOptions opts;
    opts.max_new_tokens = params.max_new_tokens;
    opts.temperature    = params.temperature;
    opts.top_p          = params.top_p;
    opts.seed           = params.seed;

    auto run = [&]{ return jc->caption(params.input, params.system_prompt,
                                       params.user_prompt, opts); };
    std::string caption;
    if (reg) {
        std::unordered_set<VRAMRegistry::Token> keep;   // VLM now resident → protect it
        for (const auto& e : reg->snapshot())
            if (e.family == "vlm") keep.insert(e.token);
        caption = with_oom_recovery(device, *reg, keep, run);
    } else {
        caption = run();
    }
    auto t1 = std::chrono::steady_clock::now();
    auto ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    nlohmann::json out;
    out["model"]    = VLMCache::kModelName;
    out["device"]   = device.str();
    out["caption"]  = caption;
    out["total_ms"] = ms;
    return out;
}

}  // namespace foxburrow
