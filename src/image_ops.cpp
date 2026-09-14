#include <ATen/cuda/CUDAContext.h>   // getCurrentCUDAStream — lane sync, not device sync
#include "foxburrow/residency.hpp"
#include "foxburrow/image_ops.hpp"
#include "foxburrow/cuda_allocator.hpp"

#include "foxburrow/bgremover_cache.hpp"
#include "foxburrow/birefnet.hpp"
#include "foxburrow/image_io.hpp"
#include "foxburrow/png_writer.hpp"
#include "foxburrow/tagger.hpp"
#include "foxburrow/tagger_cache.hpp"
#include "foxburrow/dispatcher.hpp"
#include "foxburrow/vlm_model.hpp"

#include <chrono>

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDACachingAllocator.h>

#include <algorithm>
#include <stdexcept>
#include <mutex>
#include <map>
#include <memory>
#include <atomic>

namespace foxburrow {

namespace {

std::string resolve_tagger(const std::string& requested) {
    if (!requested.empty()) return requested;
    auto names = global_tagger_cache().available_names();
    if (names.empty()) {
        throw std::runtime_error("no tagger models found in --taggers-dir");
    }
    // Default preference is JTP-3, matching the FLEET contract: the bot cut
    // over on 2026-07-18 — its moderation vocabulary, thresholds and the
    // images.tags_tagger stamp all assume JTP-3's names and score convention.
    // The old PILOT2-first default only ever worked because every serving
    // burrow pinned JTP-3 explicitly; an unpinned tag-capable card silently
    // answered with the WRONG vocabulary. PILOT2 stays requestable by name.
    auto it = std::find(names.begin(), names.end(), std::string("JTP-3"));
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
    // Say WHICH model an unspecified request resolved to. The two shipped
    // taggers use different score conventions — JTP-3 is a raw sigmoid where
    // 0.5 means absent, while PILOT2's are rescaled — so the SAME `threshold`
    // means different things depending on which one answered. A silent default
    // is therefore a silent change in the returned tag set, which is exactly
    // what happened when the REST default stopped being a hardcoded name.
    if (params.tagger_name.empty())
        spdlog::info("tag: no model requested — resolved to '{}' (threshold {} is "
                     "interpreted in THAT model's score convention)",
                     mname, params.threshold);

    // PIN-OR-NOTHING. Taggers serve ONLY where explicitly pinned in the GPU
    // section: pinning is what guarantees the model was loaded at startup
    // with its workspace reserved and cannot be evicted out from under the
    // parallel tag path mid-forward. Without this gate, get() below would
    // lazily load an unpinned model at request time — racing a live
    // generation for VRAM and serving from a card the operator never
    // dedicated to tagging.
    if (!global_tagger_cache().is_pinned(mname, device))
        throw std::runtime_error(
            "tagger '" + mname + "' is not pinned on " + device.str()
            + " — taggers serve only where explicitly pinned (GPU section: pinned = "
            + mname + ")");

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
    if (device.is_cuda() && Gpus::instance().card(device.index()).has_residency()) {   // is_cuda FIRST: card(-1) throws
        namespace cca = c10::cuda::CUDACachingAllocator;
        const int didx = device.index();

        // A2 — SERIALIZE tag forwards per device. The WS tag path runs on an
        // 8-thread asio pool (REST adds more), all landing on the one tagger-capable
        // card. Without this, N concurrent forwards stack their transient peaks
        // against the SINGLE workspace reservation and the 2nd..Nth OOM in
        // silu/swiglu — the live tagger OOM. Serializing makes the single reserved
        // peak (now actually held, via the additive available_bytes fix) sufficient.
        //
        // A3 — measure the workspace ONCE on a generation-uncontaminated window,
        // reserve, then FREEZE. The tagger input is fixed-size so the transient peak
        // is constant; the old code re-measured every call off a device-GLOBAL stat
        // and ratcheted the reservation UP from concurrent-generation contamination,
        // over-reserving and starving generation. (Startup also pre-reserves on a
        // clean empty card; this is the lazy-load fallback.)
        struct TagDevState { std::mutex fwd_mu; std::atomic<bool> ws_set{false}; };
        static std::mutex states_guard;
        static std::map<int, std::unique_ptr<TagDevState>> states;
        TagDevState* ds;
        {
            std::lock_guard<std::mutex> g(states_guard);
            auto& s = states[didx];
            if (!s) s = std::make_unique<TagDevState>();
            ds = s.get();
        }
        std::lock_guard<std::mutex> tag_lock(ds->fwd_mu);

        // Foreign-in-flight marker. TELEMETRY ONLY: no teardown path reads the
        // counter, so this forward (asio pool, not the GpuRunner thread) is NOT
        // protected against a concurrent full-card teardown by it.
        Gpu::ForeignScope aux_scope(Gpus::instance().card(device.index()));

        const bool want_measure = !ds->ws_set.load(std::memory_order_relaxed);
        std::size_t resv_before = 0, alloc_before = 0;
        if (want_measure) {
            c10::cuda::CUDAGuard g(device);
            resv_before  = cca::getDeviceStats(didx).reserved_bytes[0].current;
            alloc_before = cca::getDeviceStats(didx).allocated_bytes[0].current;
        }

        // On OOM, only drain THIS forward's own caching blocks and retry once —
        // NEVER evict registry entries: a concurrent generation owns them on the
        // runner thread, and tearing its live UNet/CLIP/VAE down from this foreign
        // thread is a cross-thread UAF. The reservation keeps generation leaving
        // room, so this drain-only path essentially never has to fire.
        auto tag_body = [&] {
            return tagger->forward_image(img_hwc, device, c10::kHalf);
        };
        // Stock-only drain on the retry (the long-deferred follow-up): the
        // full sweep decommitted EVERY idle arena granule to the driver, and
        // under VMM the co-tenant stages immediately re-mapped them — the
        // sweep<->remap ping-pong was measured at 3M driver calls/minute on
        // maltose dev=5 (2026-08-27 16:22), serializing every card's kernel
        // launches behind the driver's global lock (19-32 s VAE decodes,
        // predicted 0.5 s). The tagger's own retry only needs stock blocks
        // back; arena room is the VMM ladder's job.
        try {
            probs = tag_body();
        } catch (const c10::OutOfMemoryError&) {
            fb::FbCudaAllocator::instance().emptyStockCache();
            probs = tag_body();   // one retry after drain; propagate if it OOMs again
        } catch (const c10::Error& e) {
            // Not every c10::Error is an OOM; retrying an unrelated fault after
            // a drain would mask it as a memory problem.
            const std::string what = e.what();
            if (what.find("out of memory") == std::string::npos) throw;
            fb::FbCudaAllocator::instance().emptyStockCache();
            probs = tag_body();
        }

        if (want_measure) {
            c10::cuda::CUDAGuard g(device);
            at::cuda::getCurrentCUDAStream(didx).synchronize();
            const std::size_t resv_after  = cca::getDeviceStats(didx).reserved_bytes[0].current;
            const std::size_t alloc_after = cca::getDeviceStats(didx).allocated_bytes[0].current;
            // forward_image routed into the retained private pool; the RESERVED-bytes
            // growth this call is the pool's physical size — reserve exactly that so
            // generation admission excludes the pool's (cached-free, walled-off)
            // bytes. Trust only an uncontaminated window: net allocation returned to
            // baseline (no concurrent generation segment folded into the delta; the
            // forward is serialized above so no other tag perturbs it). Eager-loaded
            // taggers are already sized at startup — this is the lazy-load fallback,
            // so keep retrying until a clean window, then freeze.
            if (alloc_after == alloc_before && resv_after > resv_before) {
                // CEILING. reserved_bytes is a per-DEVICE counter, but only other TAGS
                // are serialized here — a concurrent GENERATION growing the shared pool
                // lands in this delta, and if its allocations happen to be back at
                // baseline the "uncontaminated window" test above still passes. Because
                // reserve_pinned_workspace only ever ratchets UP (it keeps the max), one
                // such sample permanently carves multi-GiB out of the budget and silently
                // shrinks what generation may use for the life of the process.
                //
                // A tagger forward at fixed resolution has a bounded working set, so a
                // delta far above that is definitionally not ours. Clamp it and say so:
                // under-reserving here only costs a tag-time re-measure, while
                // over-reserving is permanent.
                constexpr std::size_t kTaggerWorkspaceCeiling = 1ull << 30;   // 1 GiB
                const std::size_t raw = resv_after - resv_before;
                if (raw > kTaggerWorkspaceCeiling) {
                    spdlog::warn("[{}] tagger workspace measure saw {:.0f} MiB of pool growth "
                                 "— far beyond a tagger forward; treating it as contaminated by "
                                 "concurrent work and NOT freezing the reservation",
                                 device.str(), raw / (1024.0 * 1024.0));
                } else {
                    // Nothing to declare. The tagger's retained MemPool is a
                    // region the arena carves, so it is already outside the
                    // admission figure -- where this used to infer a size from
                    // before/after polls taken around a load and hand it to a
                    // separate accountant, which is exactly the measurement the
                    // branch above exists to distrust.
                    ds->ws_set.store(true, std::memory_order_relaxed);
                }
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
        // No in-op OOM recovery here (an earlier comment described drain +
        // evict + retry machinery that never existed): an OOM propagates to the
        // runner's ladder like every other stage.
        auto run = [&]() -> torch::Tensor {
            auto outs = loaded->model->forward(inp);
            if (device.is_cuda()) {
                c10::cuda::CUDAGuard g(device);
                at::cuda::getCurrentCUDAStream(device.index()).synchronize();
            }
            return outs.back().squeeze(0).squeeze(0);
        };
        logit = run();
    }
    auto alpha = birefnet_postprocess_alpha(logit, H, W);
    // An all-zero mask is overwhelmingly the corrupt-weights signature, not a
    // legitimate answer: NaN logits saturate to alpha=0 through the uint8
    // conversion, and shipping that as HTTP 200 is how every bgremove ran
    // blank for a day (2026-08-26) with nothing noticing. Evict the suspect
    // resident copy so the RETRY reloads fresh weights, then fail the stage
    // retriably.
    if (alpha.max().item<std::uint8_t>() == 0) {
        // DROP OUR OWN HOLDER FIRST (round-6 audit). `loaded` shares the
        // DeviceCopy's module control block, so with it alive the tenancy
        // hook saw holders_on > 0 and DECLINED — the retire was a no-op, the
        // throw below claimed "copy evicted", and every retry reused the
        // same corrupt copy (the 2026-08-26 all-blank shape this tripwire
        // exists to end). The forward is stream-synchronised above and the
        // alpha is a CPU tensor, so nothing in flight references the weights.
        logit.reset();
        inp.reset();
        loaded.reset();
        bool evicted = false;
        if (device.is_cuda() && Gpus::initialised()) {
            Gpu& card = Gpus::instance().card(device.index());
            if (card.has_residency()) {
                const std::string tenant = component_tenant(mname, "birefnet");
                evicted = card.retire_tenant(tenant) > 0;
                if (!evicted)
                    spdlog::warn("bgremove: retire_tenant('{}') evicted nothing "
                                 "(another bgremove holding the copy, policy-pinned, "
                                 "or already gone) — corrupt copy may survive the retry",
                                 tenant);
            }
        }
        throw std::runtime_error(
            std::string("bgremove: all-zero alpha mask — corrupt resident weights "
                        "suspected; ") +
            (evicted ? "copy evicted, retry will reload"
                     : "copy NOT evicted, retry may repeat"));
    }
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
        at::cuda::getCurrentCUDAStream(device.index()).synchronize();
        // STOCK cache only. The full emptyCache also decommitted every
        // carved arena's idle granules on EVERY device — 15-17 GiB of
        // lazy-decommit pool nuked per /bgremove, forcing peers to
        // re-commit and starving concurrent big transients (the arenas
        // reclaim their own idle under pressure; only the stock pool has
        // the monotonic growth this drain exists for).
        fb::FbCudaAllocator::instance().emptyStockCache();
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

nlohmann::json run_caption(const CaptionParams& params, torch::Device device,
                           Dispatcher& dispatcher, const std::shared_ptr<ModelBase>& prepared_vlm,
                           const torch::Tensor& pixels, const CaptionSequencePlan& sequence) {
    if (!pixels.defined()) throw std::runtime_error("caption pixels were not prepared");
    if (!device.is_cuda()) {
        throw std::runtime_error("caption requires a CUDA device");
    }

    auto t0 = std::chrono::steady_clock::now();

    // Aux admission (Finding 1) — the reservation MUST precede the VLM LOAD, not
    // just the forward: get_or_load cold-loads the ~6 GiB JoyCaption weights, so
    // evict the co-resident generation models BEFORE the load (the shared_ptr is
    // held across both load and forward) or the weight load itself OOMs on a busy
    // card. ~9 GiB covers the 6 GiB weights + the vision/KV/prefill transient.
    // On a cold load nothing VLM is resident yet (keep empty); on a warm load the
    // resident VLM is protected. The pre-throw OOM observer means reactive
    // recovery alone can't keep "0 throws"; the with_oom_recovery wrap is residual.
    Gpu& vlm_card = Gpus::instance().card(device.index());
    const bool reg = vlm_card.has_residency();
    TenancyPins cap_resv;
    bool pre_pinned = false;   // did the pre-load pin hold any VLM token
    if (reg) {
        // PIN the VLM for the caption, rather than reserving 9 GiB against it.
        // The reserve was holding bytes so the caption's own allocations could
        // not be beaten to them; the arena serves those when they are asked
        // for, and what actually needed protecting was the VLM itself.
        std::vector<TenantId> keep;
        for (const auto& e : vlm_card.residency_snapshot())
            if (e.family == "vlm") keep.push_back(e.token);
        cap_resv = vlm_card.pin(keep);
        pre_pinned = !keep.empty();
    }

    // Resolve through the [cache-3] forever pool. The shared_ptr<const VLMModel>
    // is held for the whole caption() — so a concurrent eviction can drop this
    // card's DeviceCopy while the physical weights survive until this last
    // holder releases. It is also the reference the master's unload hook counts,
    // so eviction correctly DECLINES while the caption is in flight.
    const std::string model_name = params.model.empty() ? std::string(kVlmModelName)
                                                         : params.model;
    auto vlm = dispatcher.load_vlm_pooled(device, prepared_vlm);

    JoyCaptionOptions opts;
    opts.max_new_tokens = params.max_new_tokens;
    opts.temperature    = params.temperature;
    opts.top_p          = params.top_p;
    opts.seed           = params.seed;

    auto run = [&]{ return vlm->caption_prepared(pixels, sequence, opts); };
    std::string caption;
    if (reg) {
        Gpu& card = Gpus::instance().card(device.index());
        std::unordered_set<TenantId> keep;   // VLM now resident → protect it
        for (const auto& e : card.residency_snapshot())
            if (e.family == "vlm") keep.insert(e.token);
        // APPLY the post-load set when the pre-load pin had nothing to hold
        // (cold load: nothing VLM was resident yet), so the forward does not
        // run with the just-loaded weights unpinned. A warm load pinned the
        // same tokens above already.
        if (!keep.empty() && !pre_pinned) cap_resv = card.pin(keep);
        caption = (run)();
    } else {
        caption = run();
    }
    auto t1 = std::chrono::steady_clock::now();
    auto ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    nlohmann::json out;
    out["model"]    = model_name;
    out["device"]   = device.str();
    out["caption"]  = caption;
    out["total_ms"] = ms;
    return out;
}

}  // namespace foxburrow
