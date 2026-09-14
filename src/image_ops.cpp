#include <ATen/cuda/CUDAContext.h>   // getCurrentCUDAStream — lane sync, not device sync
#include "foxburrow/residency.hpp"
#include "foxburrow/image_ops.hpp"
#include "foxburrow/gpus.hpp"
#include "foxburrow/cuda_allocator.hpp"

#include "foxburrow/bgremover_cache.hpp"
#include "foxburrow/birefnet.hpp"
#include "foxburrow/fp8_quant.hpp"
#include <climits>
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

nlohmann::json run_tag(const TagParams& params, torch::Device device, const PreparedTaggerInput& input) {
    if (!StageResourcePlanScope::current())
        throw std::logic_error("tagging requires a committed stage resource plan");
    const auto& mname = params.tagger_name;
    if (!global_tagger_cache().is_pinned(mname, device))
        throw std::runtime_error("tagger is not permitted on the selected device: " + mname);
    const auto tagger = global_tagger_cache().get(mname, device);
    const auto probs = tagger->forward_prepared(input, device);
    if (!probs.isfinite().all().item<bool>())
        throw std::runtime_error("tagger returned non-finite scores");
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

torch::Tensor run_bgremove(const std::string& name, torch::Device device,
                           const torch::Tensor& normalized) {
    if (!device.is_cuda() || !StageResourcePlanScope::current())
        throw std::logic_error("background removal requires a committed GPU stage plan");
    if (normalized.sizes() != torch::IntArrayRef({1, 3, 1024, 1024}) ||
        normalized.scalar_type() != c10::kHalf || normalized.device() != device)
        throw std::logic_error("background removal input does not match its prepared geometry");
    const auto loaded = global_bgremover_cache().get(name, device, normalized.scalar_type());
    auto outputs = loaded->model->forward(normalized);
    auto result = outputs.back().squeeze(0).squeeze(0);
    auto nonfinite = torch::full({1}, INT_MAX, result.options().dtype(torch::kInt32));
    fp8::nan_flag_first(result, 0, nonfinite);
    if (nonfinite.item<int>() != INT_MAX)
        throw std::runtime_error("background removal returned non-finite logits");
    return result;
}

std::vector<std::uint8_t> finalize_bgremove(const torch::Tensor& img_hwc,
    const torch::Tensor& logit, const std::string& output_format) {
    if (!img_hwc.device().is_cpu() || !logit.device().is_cpu())
        throw std::logic_error("background removal finalization requires host tensors");
    const int H = static_cast<int>(img_hwc.size(0));
    const int W = static_cast<int>(img_hwc.size(1));
    const int C = static_cast<int>(img_hwc.size(2));
    const auto alpha = birefnet_postprocess_alpha(logit, H, W);
    const std::uint8_t* a   = alpha.data_ptr<std::uint8_t>();
    const std::uint8_t* src = img_hwc.data_ptr<std::uint8_t>();

    if (output_format == "alpha") {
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
