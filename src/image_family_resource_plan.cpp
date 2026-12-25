#include "foxburrow/image_family_resource_plan.hpp"

#include <array>

#include "foxburrow/component_id.hpp"
#include "foxburrow/anima_image.hpp"
#include "foxburrow/anima_text.hpp"
#include "foxburrow/anima_pipeline.hpp"
#include "foxburrow/moss_pipeline.hpp"
#include "foxburrow/zimage_pipeline.hpp"
#include "foxburrow/model_type.hpp"
#include "foxburrow/job.hpp"
#include "foxburrow/diffusion_text_model.hpp"
#include "foxburrow/model.hpp"
#include "foxburrow/dispatcher.hpp"
#include "foxburrow/fbcache.hpp"
#include <ATen/Context.h>
#include "foxburrow/prepared_generate_model.hpp"
#include "foxburrow/qwen3_geometry.hpp"
#include "foxburrow/resource_liveness.hpp"
#include "foxburrow/size_class.hpp"
#include "foxburrow/runtime_tuning.hpp"
#include "foxburrow/stage.hpp"
#include "foxburrow/work_queue.hpp"
#include "foxburrow/lora.hpp"
#include "foxburrow/content_digest.hpp"
#include "foxburrow/plan_cache.hpp"
#include "foxburrow/plan_access.hpp"
#include "foxburrow/inpaint_common.hpp"
#include "foxburrow/cuda_allocator.hpp"
#include "foxburrow/meta_allocation_trace.hpp"
#include "foxburrow/meta_operator_plan.hpp"
#include "foxburrow/plan_trace.hpp"
#include "foxburrow/flux2_pipeline.hpp"
#include "foxburrow/qwen3_encoder.hpp"

#include <algorithm>
#include <bit>
#include <deque>
#include <optional>

namespace foxburrow {
namespace {

// What an image plan's key adds for the parts of a job the builders read beyond its settings
// (key_generate_request): the prepared Anima or MOSS prompt layout (every prompt's lengths, the schedules,
// the regions) and the prepared source picture (its size, crop box and tensors).
void key_composable(plan::PlanKey& key, const std::vector<std::pair<float, std::size_t>>& prompts) {
    key.count("composable_prompts", static_cast<std::int64_t>(prompts.size()));
    for (std::size_t i = 0; i < prompts.size(); ++i)
        key.real("composable." + std::to_string(i) + ".weight", prompts[i].first)
           .count("composable." + std::to_string(i) + ".prompt", static_cast<std::int64_t>(prompts[i].second));
}
// `lengths` false: the prompts' token counts are the template's symbols (AnimaStageSizes), not the key's.
void key_anima_text(plan::PlanKey& key, const PreparedAnimaText& text, bool lengths) {
    key.flag("anima.lengths", lengths);
    if (lengths) key.count("anima.qwen_tokens", text.qwen_tokens).count("anima.t5_tokens", text.t5_tokens);
    key.count("anima.prompts", static_cast<std::int64_t>(text.prompts.size()))
       .count("anima.positive", static_cast<std::int64_t>(text.positive))
       .count("anima.negative", static_cast<std::int64_t>(text.negative))
       .flag("anima.regional", text.regional).flag("anima.composable", text.composable);
    for (std::size_t i = 0; lengths && i < text.prompts.size(); ++i) {
        const auto& prompt = text.prompts[i];
        const auto name = "anima.prompt." + std::to_string(i);
        key.count(name + ".qwen", static_cast<std::int64_t>(prompt.qwen_ids.size()))
           .count(name + ".t5", static_cast<std::int64_t>(prompt.t5_ids.size()))
           .count(name + ".t5_weights", static_cast<std::int64_t>(prompt.t5_weights.size()))
           .count(name + ".qwen_offset", prompt.qwen_offset).count(name + ".t5_offset", prompt.t5_offset);
    }
    for (const auto& [name, schedule] : {std::pair{"anima.base", &text.base}, std::pair{"anima.hires", &text.hires}}) {
        key.count(std::string(name) + ".steps", schedule->steps);
        key_schedule(key, std::string(name) + ".positive", schedule->positive);
        key_schedule(key, std::string(name) + ".negative", schedule->negative);
    }
    // (the regions' rectangles and the base's ratio are contents: build_region_masks fills a mask at the
    // latent's sizes whatever they are, and the base branch runs whenever a base exists)
    key.count("anima.regions", static_cast<std::int64_t>(text.regions.regions.size()))
       .flag("anima.region_negatives", text.regions.has_per_region_neg)
       .flag("anima.region_base", !text.regions.base_prompt.empty());
    for (std::size_t i = 0; i < text.regions.regions.size(); ++i)
        key.flag("anima.region." + std::to_string(i) + ".negative", !text.regions.regions[i].negative.empty());
    key.count("anima.region_prompts", static_cast<std::int64_t>(text.region_prompts.size()));
    for (std::size_t i = 0; i < text.region_prompts.size(); ++i)
        key.count("anima.region_prompt." + std::to_string(i), static_cast<std::int64_t>(text.region_prompts[i]));
    key.count("anima.base_prompt", text.base_prompt ? static_cast<std::int64_t>(*text.base_prompt) : -1);
    key_composable(key, text.composable_prompts);
}
// `lengths` false: the prompts' token counts are the template's symbols (MossStageSizes), not the key's.
void key_moss_text(plan::PlanKey& key, const PreparedMossText& text, bool lengths) {
    key.flag("moss.lengths", lengths);
    if (lengths) key.count("moss.tokens", text.tokens);
    key.count("moss.prompts", static_cast<std::int64_t>(text.prompts.size()))
       .count("moss.positive", static_cast<std::int64_t>(text.positive))
       .count("moss.negative", static_cast<std::int64_t>(text.negative)).flag("moss.composable", text.composable)
       .count("moss.fixed_steps", text.fixed_steps);
    for (const auto& [name, schedule] : {std::pair{"moss.base", &text.base}, std::pair{"moss.hires", &text.hires}}) {
        key.count(std::string(name) + ".steps", schedule->steps);
        key_schedule(key, std::string(name) + ".positive", schedule->positive);
        key_schedule(key, std::string(name) + ".negative", schedule->negative);
        key.count(std::string(name) + ".composed", static_cast<std::int64_t>(schedule->composed.size()));
        for (std::size_t part = 0; part < schedule->composed.size(); ++part)
            key_schedule(key, std::string(name) + ".composed." + std::to_string(part), schedule->composed[part]);
    }
    key_composable(key, text.composable_prompts);
    for (std::size_t i = 0; i < text.prompts.size(); ++i) {
        if (lengths)
            key.count("moss.prompt." + std::to_string(i) + ".tokens", static_cast<std::int64_t>(text.prompts[i].ids.size()));
        key.flag("moss.prompt." + std::to_string(i) + ".bias", !text.prompts[i].bias.empty());
    }
}
// A templated image op (design §11, MOSS and Anima): the family's sizes its step reads, in order (names and the
// request's values, each a symbol; a size the step never reads is no symbol, E32: image_template_sizes),
// its inputs' shapes in those sizes, the counts no size holds, and the VAE tile list it keys (the candidates
// follow the picture's size). Each family gives its own rules (moss_template, anima_template). A CPU-prepared
// picture enters the trace at formulas of these sizes (fb::prepared_input): at the canvas (the latent's
// sizes), or at its own size (`picture`: an enhance source, a reference); an "only masked" paste reads the
// box (`box`).
struct ImageSizeLayout {
    // (E32: the sizes the op's step reads -- the base latent's pair, the hires latent's pair (canvas_pairs: a
    //  denoise its own canvas's only), and the prompt lengths with Prompt (stage_param_reads); a size the step
    //  never reads is no symbol of its template)
    bool latent = false, hires = false;   // (set by add_image_template_sizes)
    std::size_t prompts = 0;   // (MOSS: prompts; Anima: prompts, each with a Qwen3 and a T5 count)
    std::size_t references = 0;   // (MOSS's denoise: its reference latents, an h and a w each)
    bool box = false, picture = false;
};
struct ImageTemplate {
    bool templated = false;
    // (a decode: which latent it decodes -- decided once, at the stage's own inputs against its own request, and
    //  carried into a coverage probe's planning of phantom inputs: canvas_pairs)
    bool decode_hires = false;
    ImageSizeLayout layout;
    std::vector<std::string> names;
    std::vector<std::int64_t> values;
    std::function<std::vector<plan::Shape>(const std::vector<plan::Dim>&)> inputs;
    std::vector<std::pair<std::string, std::int64_t>> counts;
    void add(std::string name, const plan::Dim& value) {
        names.push_back(std::move(name));
        values.push_back(value.value());
    }
};

// The box (x1, y1, height, width) and the stage picture (height, width) after a family's own sizes, when the
// template carries them: the one tail both families share.
void add_picture_sizes(ImageTemplate& t, const std::string& family, const std::optional<InpaintBox>& box,
                       const plan::Dim& picture_h, const plan::Dim& picture_w) {
    if (t.layout.box) {
        if (!box) throw std::logic_error("an image template's paste has no box");
        t.add(family + ".box.x1", box->x1);
        t.add(family + ".box.y1", box->y1);
        t.add(family + ".box.height", box->height);
        t.add(family + ".box.width", box->width);
    }
    if (t.layout.picture) {
        t.add(family + ".picture_h", picture_h);
        t.add(family + ".picture_w", picture_w);
    }
}
template <typename Sizes>
void read_picture_sizes(Sizes& sizes, const std::vector<plan::Dim>& flat, std::size_t at, const ImageSizeLayout& layout) {
    if (layout.box) {
        sizes.box = InpaintBox{flat.at(at), flat.at(at + 1), flat.at(at + 2), flat.at(at + 3)};
        at += 4;
    }
    if (layout.picture) {
        sizes.picture_h = flat.at(at);
        sizes.picture_w = flat.at(at + 1);
        at += 2;
    }
    if (at != flat.size()) throw std::logic_error("an image template's sizes do not match its layout");
}

// Which latent pairs a templated step's trace reads (E32), from the stage bodies of MOSS and Anima alike: a
// text encode, an enhance source and a reference (its picture at its own size) none; the init latent, an enhance
// encode and the base denoise the base canvas; the inpaint encode stage (planned at the hires canvas,
// stage_inpaint_encode's `hires_canvas`), the hires encode and the hires denoise the hires one; a decode the latent
// it decodes; the hires latent (the base interpolated to the hires) both. A denoise samples at its own canvas only:
// its inputs (the latent, an inpaint's clean latent and keep mask) are that canvas's and its program reads no size of
// the other (run_sampler: the prompt lengths and tensor shapes) -- a bound pair it never read cost a full trace at
// each new value (811 "symbol moss.latent_h / latent_w (unread)" on the hires denoise in 40 logs).
struct CanvasPairs { bool latent = true, hires = true; };
CanvasPairs canvas_pairs(StageStep step, bool decode_hires) {
    switch (step) {
        case StageStep::TextEncode:
        case StageStep::EnhanceSource:
        case StageStep::RefEncode: return {false, false};
        case StageStep::InitLatent:
        case StageStep::EnhanceEncode:
        case StageStep::DitSample: return {true, false};
        case StageStep::InpaintEncode:
        case StageStep::HiresEncode:
        case StageStep::DitSampleHires: return {false, true};
        case StageStep::VaeDecode: return {!decode_hires, decode_hires};
        default: return {true, true};   // (the hires latent: the base interpolated to the hires canvas)
    }
}
// The template's leading sizes, one form for both families: the base pair, the hires pair (each where the
// layout binds it), then the prompts' lengths (each list of `prompts`, in order, each family's names).
struct CanvasSizes { plan::Dim base_h, base_w, high_h, high_w; };
// `prompts`: each per-prompt list's name suffix and lengths (MOSS: tokens; Anima: qwen, then t5), all of one
// count, written list by list as the families' sizes readers take them.
void add_image_template_sizes(ImageTemplate& t, const std::string& family, const std::array<const char*, 4>& names,
                              const CanvasSizes& canvas, CanvasPairs pairs, ParamReads reads,
                              const std::vector<std::pair<const char*, const std::vector<plan::Dim>*>>& prompts) {
    t.layout.latent = pairs.latent;
    t.layout.hires = pairs.hires;
    if (pairs.latent) {
        t.add(family + "." + names[0], canvas.base_h);
        t.add(family + "." + names[1], canvas.base_w);
    }
    if (pairs.hires) {
        t.add(family + "." + names[2], canvas.high_h);
        t.add(family + "." + names[3], canvas.high_w);
    }
    const auto count = prompts.empty() ? std::size_t{0} : prompts.front().second->size();
    for (const auto& [suffix, lengths] : prompts)
        if (lengths->size() != count) throw std::logic_error("an image template's prompt lengths differ in count");
    t.layout.prompts = reads.has(ParamGroup::Prompt) ? count : 0;
    for (const auto& [suffix, lengths] : prompts)
        for (std::size_t i = 0; i < t.layout.prompts; ++i)
            t.add(family + ".prompt." + std::to_string(i) + "." + suffix, (*lengths)[i]);
}
// Reads them back: the canvas pair by pair, then returns the index after them (the prompts' first).
std::size_t read_image_template_canvas(const std::vector<plan::Dim>& flat, const ImageSizeLayout& layout,
                                       CanvasSizes& canvas) {
    std::size_t at = 0;
    if (layout.latent) {
        canvas.base_h = flat.at(at);
        canvas.base_w = flat.at(at + 1);
        at += 2;
    }
    if (layout.hires) {
        canvas.high_h = flat.at(at);
        canvas.high_w = flat.at(at + 1);
        at += 2;
    }
    return at;
}

// MOSS: latent h, w, hires h, w (patched, /16; each pair where bound), then each prompt's tokens, then each
// reference latent's h and w, then the picture sizes.
MossStageSizes moss_sizes(const std::vector<plan::Dim>& flat, const ImageSizeLayout& layout) {
    MossStageSizes sizes;
    CanvasSizes canvas;
    auto at = read_image_template_canvas(flat, layout, canvas);
    sizes.latent_h = canvas.base_h;
    sizes.latent_w = canvas.base_w;
    sizes.hires_h = canvas.high_h;
    sizes.hires_w = canvas.high_w;
    if (flat.size() < at + layout.prompts) throw std::logic_error("an image template's sizes do not match its layout");
    const auto from = flat.begin() + static_cast<std::ptrdiff_t>(at);
    sizes.prompt_tokens.assign(from, from + static_cast<std::ptrdiff_t>(layout.prompts));
    at += layout.prompts;
    for (std::size_t r = 0; r < layout.references; ++r, at += 2) sizes.references.emplace_back(flat.at(at), flat.at(at + 1));
    read_picture_sizes(sizes, flat, at, layout);
    return sizes;
}
// `structure`: the stage's own request, unprobed: what each input IS (a decode's base or hires latent) is read
// off the stage's own inputs against it, or given (`known_decode_hires`) to a probe's planning of phantom
// inputs; `request` may carry a coverage probe's sizes.
ImageTemplate moss_template(const StageOp& op, ParamReads reads, const GenerateParams& request,
                            const GenerateParams& structure, std::optional<bool> known_decode_hires,
                            const std::vector<torch::Tensor>& real) {
    const auto sizes = MossPipeline::request_sizes(request);
    const auto base = [](const MossStageSizes& s) { return plan::Shape{1, 128, s.latent_h, s.latent_w}; };
    const auto high = [](const MossStageSizes& s) { return plan::Shape{1, 128, s.hires_h, s.hires_w}; };
    ImageTemplate t;
    std::function<std::vector<plan::Shape>(const MossStageSizes&)> shapes = [](const MossStageSizes&) {
        return std::vector<plan::Shape>{};
    };
    std::vector<std::pair<std::int64_t, std::int64_t>> references;   // (a denoise's reference latents: h, w)
    const bool reference = MossPipeline::reference_index(op) >= 0;
    if (op.step == StageStep::TextEncode) t.templated = true;
    else if (op.step == StageStep::InitLatent) {
        // (with or without a source picture: the picture enters at the canvas, fb::prepared_input)
        if (!real.empty()) return {};
        t.templated = true;
    } else if (op.step == StageStep::InpaintEncode || op.step == StageStep::EnhanceEncode) {
        if (!real.empty()) return {};
        t.templated = true;
    } else if (op.step == StageStep::EnhanceSource || reference) {
        // (the stage's picture at its own size: a reference is encoded there, an enhance source passed on)
        if (!real.empty() || !request.prepared_anima_image) return {};
        t.templated = true;
        t.layout.picture = true;
    } else if (op.step == StageStep::DitSample || op.step == StageStep::DitSampleHires) {
        // The packed text, the latent, an inpaint's clean latent and keep mask at the canvas, then each reference
        // latent at its own size (MossPipeline::resource_plans reads them in that order; the reference pass's
        // work is once a stage, plan::OnceWorkScope, so the plan's finish scales the forwards around it).
        const bool inpaint = !request.init_image.empty() && !request.init_mask.empty();
        const std::size_t fixed = inpaint ? 4 : 2;
        if (real.size() != fixed + request.ref_images.size() || real[0].dim() != 3) return {};
        for (std::size_t r = fixed; r < real.size(); ++r)
            if (real[r].dim() != 4 || real[r].size(0) != 1) return {};
        const auto hidden = real[0].size(2);
        const auto channels = fixed < real.size() ? real[fixed].size(1) : 0;
        const bool is_hires = op.step == StageStep::DitSampleHires;
        t.templated = true;
        t.counts.emplace_back("moss.text_hidden", hidden);
        t.counts.emplace_back("moss.reference_channels", channels);
        for (std::size_t r = fixed; r < real.size(); ++r) references.emplace_back(real[r].size(2), real[r].size(3));
        shapes = [=](const MossStageSizes& s) {
            const auto canvas = is_hires ? high(s) : base(s);
            std::vector<plan::Shape> out{{1, s.offset(s.prompt_tokens.size()), hidden}, canvas};
            if (inpaint) {
                out.push_back(canvas);
                out.push_back({1, 1, canvas[2], canvas[3]});
            }
            for (const auto& [h, w] : s.references) out.push_back({1, channels, h, w});
            return out;
        };
    } else if (op.step == StageStep::VaeDecode) {
        if (real.size() != 1) return {};
        // (the base's first: the stage's own input against its own request's base, unless a probe carries the
        //  kind its stage's own inputs had)
        const bool is_hires = known_decode_hires ? *known_decode_hires
            : plan::traced_values(base(MossPipeline::request_sizes(structure))) != real[0].sizes().vec();
        t.templated = true;
        t.decode_hires = is_hires;
        t.layout.box = inpaint_only_masked(request) && sizes.box.has_value();   // (the "only masked" paste)
        t.counts.emplace_back("moss.decode_hires", is_hires);
        shapes = [=](const MossStageSizes& s) { return std::vector<plan::Shape>{is_hires ? high(s) : base(s)}; };
    } else if (op.step == StageStep::HiresEncode) {
        t.templated = true;
        shapes = [](const MossStageSizes& s) {
            return std::vector<plan::Shape>{{1, 3, s.hires_h * 16, s.hires_w * 16}};
        };
    } else if (op.step == StageStep::HiresLatent) {
        t.templated = true;
        shapes = [=](const MossStageSizes& s) { return std::vector<plan::Shape>{base(s)}; };
    }
    if (!t.templated) return {};
    add_image_template_sizes(t, "moss", {"latent_h", "latent_w", "hires_h", "hires_w"},
                             {sizes.latent_h, sizes.latent_w, sizes.hires_h, sizes.hires_w},
                             canvas_pairs(op.step, t.decode_hires), reads, {{"tokens", &sizes.prompt_tokens}});
    for (std::size_t r = 0; r < references.size(); ++r) {
        t.add("moss.reference." + std::to_string(r) + ".h", plan::Dim(references[r].first));
        t.add("moss.reference." + std::to_string(r) + ".w", plan::Dim(references[r].second));
    }
    t.layout.references = references.size();
    add_picture_sizes(t, "moss", sizes.box, sizes.picture_h, sizes.picture_w);
    t.inputs = [shapes, layout = t.layout](const std::vector<plan::Dim>& flat) { return shapes(moss_sizes(flat, layout)); };
    return t;
}

// Anima: grid h, w, hires grid h, w (latent / 2; each pair where bound), then each prompt's Qwen3 tokens, then
// each prompt's T5 tokens, then the picture sizes.
AnimaStageSizes anima_sizes(const std::vector<plan::Dim>& flat, const ImageSizeLayout& layout) {
    AnimaStageSizes sizes;
    CanvasSizes canvas;
    const auto at = read_image_template_canvas(flat, layout, canvas);
    sizes.grid_h = canvas.base_h;
    sizes.grid_w = canvas.base_w;
    sizes.hires_grid_h = canvas.high_h;
    sizes.hires_grid_w = canvas.high_w;
    if (flat.size() < at + 2 * layout.prompts)
        throw std::logic_error("an image template's sizes do not match its layout");
    const auto prompts = static_cast<std::ptrdiff_t>(layout.prompts);
    const auto from = flat.begin() + static_cast<std::ptrdiff_t>(at);
    sizes.qwen_tokens.assign(from, from + prompts);
    sizes.t5_tokens.assign(from + prompts, from + 2 * prompts);
    read_picture_sizes(sizes, flat, at + 2 * layout.prompts, layout);
    return sizes;
}
ImageTemplate anima_template(const StageOp& op, ParamReads reads, const GenerateParams& request,
                             const GenerateParams& structure, std::optional<bool> known_decode_hires,
                             const std::vector<torch::Tensor>& real) {
    const auto sizes = AnimaPipeline::request_sizes(request);
    const auto base = [](const AnimaStageSizes& s) { return plan::Shape{1, 16, s.grid_h * 2, s.grid_w * 2}; };
    const auto high = [](const AnimaStageSizes& s) {
        return plan::Shape{1, 16, s.hires_grid_h * 2, s.hires_grid_w * 2};
    };
    ImageTemplate t;
    std::function<std::vector<plan::Shape>(const AnimaStageSizes&)> shapes = [](const AnimaStageSizes&) {
        return std::vector<plan::Shape>{};
    };
    // (the init latent from noise is the decomposer's noise plan, never this planner's; from a source picture,
    // the picture enters at the canvas, fb::prepared_input)
    if (op.step == StageStep::InitLatent || op.step == StageStep::InpaintEncode ||
        op.step == StageStep::EnhanceEncode) {
        if (!real.empty() || request.init_image.empty()) return {};
        t.templated = true;
    } else if (op.step == StageStep::EnhanceSource) {
        // (the source at its own size, passed on to the upscaler)
        if (!real.empty() || !request.prepared_anima_image) return {};
        t.templated = true;
        t.layout.picture = true;
    } else if (op.step == StageStep::DitSample || op.step == StageStep::DitSampleHires) {
        // (regional prompting too: its region count and prompts are key fields, its masks follow the latent's
        // symbols, its rectangles are contents)
        if (real.size() != 4 || real[0].dim() != 3) return {};
        const auto hidden = real[0].size(2);
        const bool is_hires = op.step == StageStep::DitSampleHires;
        t.templated = true;
        t.counts.emplace_back("anima.text_hidden", hidden);
        shapes = [=](const AnimaStageSizes& s) {
            const auto q = s.qwen_offset(s.qwen_tokens.size()), t5 = s.t5_offset(s.t5_tokens.size());
            return std::vector<plan::Shape>{{1, q, hidden}, {1, t5}, {1, t5}, is_hires ? high(s) : base(s)};
        };
    } else if (op.step == StageStep::VaeDecode) {
        if (real.size() != 1) return {};
        // (the base's first: the stage's own input against its own request's base, unless a probe carries the
        //  kind its stage's own inputs had)
        const bool is_hires = known_decode_hires ? *known_decode_hires
            : plan::traced_values(base(AnimaPipeline::request_sizes(structure))) != real[0].sizes().vec();
        t.templated = true;
        t.decode_hires = is_hires;
        t.layout.box = inpaint_only_masked(request) && sizes.box.has_value();   // (the "only masked" paste)
        t.counts.emplace_back("anima.decode_hires", is_hires);
        shapes = [=](const AnimaStageSizes& s) { return std::vector<plan::Shape>{is_hires ? high(s) : base(s)}; };
    } else if (op.step == StageStep::HiresEncode) {
        t.templated = true;
        shapes = [](const AnimaStageSizes& s) {
            return std::vector<plan::Shape>{{1, 3, s.hires_grid_h * 16, s.hires_grid_w * 16}};
        };
    } else if (op.step == StageStep::HiresLatent) {
        t.templated = true;
        shapes = [=](const AnimaStageSizes& s) { return std::vector<plan::Shape>{base(s)}; };
    }
    if (!t.templated) return {};
    add_image_template_sizes(t, "anima", {"grid_h", "grid_w", "hires_grid_h", "hires_grid_w"},
                             {sizes.grid_h, sizes.grid_w, sizes.hires_grid_h, sizes.hires_grid_w},
                             canvas_pairs(op.step, t.decode_hires), reads,
                             {{"qwen", &sizes.qwen_tokens}, {"t5", &sizes.t5_tokens}});
    add_picture_sizes(t, "anima", sizes.box, sizes.picture_h, sizes.picture_w);
    t.inputs = [shapes, layout = t.layout](const std::vector<plan::Dim>& flat) { return shapes(anima_sizes(flat, layout)); };
    return t;
}
// The stage's prepared picture. Templated: its structure only (the full-res flag, each tensor's layout); its
// sizes and box are the template's symbols, checked against it by fb::prepared_input. Exact: all of it.
void key_anima_image(plan::PlanRequest& request, const PreparedAnimaImage* image, bool templated) {
    auto& key = request.key;
    key.flag("anima_image", image != nullptr);
    if (!image) return;
    if (templated) {
        key.flag("anima_image.full_res", image->box.full_res);
        for (const auto& [name, tensor] : {std::pair{"anima_image.original", &image->original},
                                           std::pair{"anima_image.cropped", &image->cropped},
                                           std::pair{"anima_image.mask_original", &image->mask_original},
                                           std::pair{"anima_image.mask_cropped", &image->mask_cropped}})
            request.key_layout(name, *tensor);
        return;
    }
    key.count("anima_image.width", image->width).count("anima_image.height", image->height)
       .flag("anima_image.full_res", image->box.full_res).count("anima_image.x1", image->box.x1)
       .count("anima_image.y1", image->box.y1).count("anima_image.x2", image->box.x2)
       .count("anima_image.y2", image->box.y2);
    for (const auto& [name, tensor] : {std::pair{"anima_image.original", &image->original},
                                       std::pair{"anima_image.cropped", &image->cropped},
                                       std::pair{"anima_image.mask_original", &image->mask_original},
                                       std::pair{"anima_image.mask_cropped", &image->mask_cropped}})
        (void)request.tensor(name, *tensor);
}
using Shape = std::vector<std::int64_t>;

std::vector<SlotTensor> text_layer_layout(const Qwen3Geometry& geometry, c10::ScalarType dtype) {
    const auto hidden = geometry.hidden;
    const auto q = geometry.heads * geometry.head_width;
    const auto kv = geometry.kv_heads * geometry.head_width;
    const auto intermediate = geometry.intermediate;
    // Same registration/parameter order as Qwen3DecoderLayerImpl.
    return {
        {"self_attn.q_proj.weight", dtype, {q, hidden}},
        {"self_attn.k_proj.weight", dtype, {kv, hidden}},
        {"self_attn.v_proj.weight", dtype, {kv, hidden}},
        {"self_attn.o_proj.weight", dtype, {hidden, q}},
        {"self_attn.q_norm.weight", dtype, {geometry.head_width}},
        {"self_attn.k_norm.weight", dtype, {geometry.head_width}},
        {"mlp.gate_proj.weight", dtype, {intermediate, hidden}},
        {"mlp.up_proj.weight", dtype, {intermediate, hidden}},
        {"mlp.down_proj.weight", dtype, {hidden, intermediate}},
        {"input_layernorm.weight", dtype, {hidden}},
        {"post_attention_layernorm.weight", dtype, {hidden}}
    };
}

struct TextStorage {
    // The load's one weight slot, declared ("diffusion-text", E57): the embedding, every layer's tensors in
    // registration order, the norm -- or, with the layers streamed, the embedding and the norm. Named and ordered as
    // the loaded Qwen3Model's parameters: the load validates its module walk against it (streamed: those two).
    ModuleLayout loaded, loaded_streamed;
    std::size_t initial_upload = 0;
    std::size_t layer_upload = 0;
    std::size_t conversion_held = 0;
    ModuleLayout block;
};

TextStorage text_storage(const ModelSource& source, const Qwen3Geometry& geometry,
                         c10::ScalarType dtype) {
    if (!source) throw std::logic_error("diffusion text plan has no prepared source");
    TextStorage storage;
    const auto layout = text_layer_layout(geometry, dtype);
    storage.block = tensor_layout(layout);
    const auto validate = [&](const std::string& name, const Shape& shape) {
        const auto entry = source.get(name);
        if (!entry || entry->shape != shape)
            throw std::logic_error("diffusion text weight geometry differs from source: " + name);
        return *entry;
    };
    const auto add_resident = [&](const std::string& name, const Shape& shape) {
        const auto entry = validate(name, shape);
        if (entry.dtype != "BF16" && entry.dtype != "F16" && entry.dtype != "F32")
            throw std::logic_error("diffusion text embedding/norm requires its prepared floating representation");
        storage.initial_upload = checked_resource_add(storage.initial_upload, ResourceLiveness::bytes(shape, dtype));
    };
    const Shape embedding{geometry.vocabulary, geometry.hidden}, norm{geometry.hidden};
    add_resident("model.embed_tokens.weight", embedding);
    add_resident("model.norm.weight", norm);
    std::vector<SlotTensor> loaded{{kQwen3EmbeddingWeight, dtype, embedding}};
    for (int layer = 0; layer < geometry.layers; ++layer)
        for (const auto& tensor : layout)
            loaded.push_back({"layers." + std::to_string(layer) + "." + tensor.name, tensor.dtype, tensor.sizes});
    loaded.push_back({kQwen3NormWeight, dtype, norm});
    storage.loaded = tensor_layout(loaded);
    storage.loaded_streamed =
        tensor_layout({{kQwen3EmbeddingWeight, dtype, embedding}, {kQwen3NormWeight, dtype, norm}});
    // Every FP8 tensor's conversion, in the run's order (the layers', each in its registration order: the layout's),
    // in one caching pool: the run converts each in the stage's execution pool, which keeps its freed temporaries'
    // blocks for the next tensor that fits them, so its scratch holds the pool they grow, not one conversion's peak
    // (E42).
    ResourceLiveness conversion(true);
    for (int layer = 0; layer < geometry.layers; ++layer) {
        const auto prefix = "model.layers." + std::to_string(layer) + ".";
        for (const auto& tensor : layout) {
            const auto name = prefix + tensor.name;
            const auto entry = validate(name, tensor.sizes);
            if (entry.dtype == "F8_E4M3") {
                storage.layer_upload = checked_resource_add(storage.layer_upload, entry.bytes);
                const auto scale = source.get(name + "_scale");
                if (!scale || ResourceLiveness::bytes(scale->shape, c10::kByte) != 1)
                    throw std::logic_error("diffusion text FP8 weight requires one prepared scalar scale");
                // (the run's temporaries, freed at the tensor's end as the run frees them: bf16, fp32, packed)
                auto packed = conversion.tensor(plan::constant_shape(tensor.sizes), c10::kFloat8_e4m3fn);
                auto fp32 = conversion.cast(packed, c10::kFloat);
                auto bf16 = conversion.cast(fp32, c10::kBFloat16);
            } else if (entry.dtype != "BF16" && entry.dtype != "F16" && entry.dtype != "F32") {
                throw std::logic_error("diffusion text weight representation has no declared conversion: " + name);
            } else {
                storage.layer_upload = checked_resource_add(storage.layer_upload,
                    ResourceLiveness::bytes(tensor.sizes, dtype));
            }
        }
    }
    storage.conversion_held = conversion.graph_pool_bytes();
    return storage;
}

}

std::vector<StageResourcePlan> diffusion_text_resource_plans(
    const Stage& stage, const Gpu& card, const PreparedGenerateHost& prepared) {
    const auto* dispatcher = dispatcher_for_generate();
    if (!dispatcher) throw std::logic_error("text resource planning has no dispatcher");
    const bool anima = prepared.family == ModelFamily::Anima;
    const bool flux2 = prepared.family == ModelFamily::Flux2;
    if ((anima && !prepared.anima_text) || (!anima && prepared.text_tokens.empty()))
        throw std::logic_error("diffusion text resource planning preceded prompt preparation");
    const auto dtype = family_compute_dtype(prepared.family, dispatcher->config().inference_dtype);
    const auto depths = card_streaming_depths(card);
    const auto factors = prepared.text_lora_factors ? prepared.text_lora_factors->snapshot() : nullptr;
    const auto workspace = fb::FbCudaAllocator::instance().workspace_grant(card.cuda_index());
    // The key: the family, the text encoder's layout, the LoRA factors' layout, and the prompts' structure;
    // their token counts are the template's symbols (Anima: each prompt's Qwen3 and T5 counts; Z-Image: its
    // tokens; Flux2 pads to 512, a count). Contents never: the components (the encoder's and the factors'
    // contents, the stage's model reference) and the prepared host owners are the job's, attached by finish.
    plan::PlanRequest request{plan::PlanKey("image", stage.op_tag(), card.cuda_index(), workspace)};
    // (the trace finishes with what the stage publishes: Anima's three conditioning tensors at slots 0 to 2,
    //  kSlotAnimaQh / T5 / T5w; the other families' hidden states at slot 0)
    request.output_slots = prepared.family == ModelFamily::Anima ? std::vector<int>{0, 1, 2} : std::vector<int>{0};
    auto& key = request.key;
    request.templated = true;
    request.alignment = 512;
    request.graph_pool = true;
    // [defaults] always_stream = diffusion_qwen3: only the streamed residencies (the encoder Anima, Z-Image and
    // Flux2 share), as h3_dit's and anima_dit's labels do for theirs.
    const bool stream_forced = runtime_tuning().stream_always("diffusion_qwen3");
    key.count("dtype", static_cast<std::int64_t>(dtype)).count("max_depth", depths.maximum)
       .flag("depth_forced", depths.forced)
       .count("family", static_cast<std::int64_t>(prepared.family)).flag("stream_forced", stream_forced);
    plan::key_source(key, "text_encoder", prepared.bundle.text_encoder);
    key.flag("text_lora_factors", factors != nullptr).layout("text_lora_factors.layout", plan::layout_of(factors));
    key.flag("anima_text", anima);
    std::vector<plan::PlanSize> qwen_sizes, t5_sizes;
    std::optional<plan::PlanSize> token_size;
    std::int64_t longest = 0;
    std::uint64_t forwards = 0;
    if (anima) {
        const auto& text = *prepared.anima_text;
        key_anima_text(key, text, false);
        for (std::size_t i = 0; i < text.prompts.size(); ++i) {
            const auto qwen = static_cast<std::int64_t>(text.prompts[i].qwen_ids.size());
            const auto name = "anima.prompt." + std::to_string(i);
            qwen_sizes.push_back(request.size(name + ".qwen", qwen));
            t5_sizes.push_back(request.size(name + ".t5", static_cast<std::int64_t>(text.prompts[i].t5_ids.size())));
            longest = std::max(longest, qwen);
            if (qwen) ++forwards;
        }
    } else {
        longest = static_cast<std::int64_t>(prepared.text_tokens.size());
        forwards = 1;
        if (flux2) {
            if (longest != kFlux2TextTokens) throw std::logic_error("Flux2 prepared tokens are not its padded length");
            key.count("tokens", longest);
        } else token_size = request.size("tokens", longest);
    }
    // The query-tiled alternatives (a memory fallback: explicit math, another reduction order): powers of two
    // below the longest prompt, so the set is the key's (the bit width of longest - 1: every job in the bucket
    // has each tile under its longest prompt).
    const auto below_longest = static_cast<std::uint64_t>(std::max<std::int64_t>(longest - 1, 0));
    const int tile_levels = static_cast<int>(std::bit_width(below_longest));
    key.count("query_tile_levels", tile_levels);
    const auto model = diffusion_qwen3_geometry(prepared.family);
    auto reference = stage.model_ref();
    if (prepared.family == ModelFamily::ZImage) reference.subkind = ModelSubkind::ZImageQwen3;
    else if (flux2) reference.subkind = ModelSubkind::Flux2Qwen3;
    else reference.subkind = ModelSubkind::AnimaQwen3;
    std::deque<StageResourcePlan> traced;   // (the drafts' plans, alive until plan_stage returns)
    request.trace = [&](std::span<const plan::Dim> symbols) {
        const auto storage = text_storage(prepared.bundle.text_encoder, model, dtype);
        // The stage's encoder, shape-only on Meta, with the factors' shapes attached (constant work of the
        // key's layouts: never the stage's trace or pool).
        Qwen3Model qwen{nullptr};
        {
            const plan::PlanTracePause untraced;
            const MetaAllocationTracePause unpooled;
            qwen = make_diffusion_qwen3_shape(prepared.family, dtype);
            if (factors) attach_prepared_lora(*qwen, *factors, torch::Device(torch::kMeta));
        }
        std::vector<std::int64_t> tiles{0};
        for (int level = tile_levels - 1; level >= 0; --level) tiles.push_back(std::int64_t{1} << level);
        std::vector<plan::PlanDraft> alternatives;
        for (const auto query_tile : tiles) {
            auto& operators = traced.emplace_back();
            operators.attention_query_tile = query_tile;
            operators.forward_count = forwards;
            std::optional<plan::PlanDraft> draft;
            {
                MetaOperatorPlanningScope scope(card.cuda_index(), operators, workspace);
                MetaAllocationTraceScope trace(512, true);
                const torch::Device meta(torch::kMeta);
                std::vector<torch::Tensor> outputs;
                if (anima) {
                    AnimaStageSizes sizes;
                    for (const auto& size : qwen_sizes) sizes.qwen_tokens.push_back(size.in(symbols));
                    for (const auto& size : t5_sizes) sizes.t5_tokens.push_back(size.in(symbols));
                    const auto c = AnimaPipeline::encode_text(qwen, *prepared.anima_text, meta, dtype, &sizes);
                    outputs = {c.qh, c.t5, c.t5w};
                } else {
                    // (the run's device ids: from_blob(...).to(device), an allocation of the stage)
                    const plan::Dim tokens = token_size ? token_size->in(symbols) : plan::Dim(longest);
                    const auto ids = fb::empty({1, tokens}, torch::TensorOptions().device(meta).dtype(torch::kLong));
                    outputs = {flux2 ? qwen->encode_concat_layers(ids, kFlux2TextLayers)
                                     : qwen->encode_penultimate(ids)};
                }
                draft.emplace(fb::draft_of(operators));
                fb::finish_trace(*draft, trace, outputs);
                // (after the finish, which marks a trace's plan complete) At-output factors add both retained
                // storage and forward operators; an Anima plan without its prepared factors is not complete.
                draft->plan.complete = !anima || factors;
            }
            // The residencies: depth zero materializes every layer; streamed alternatives retain only their
            // declared ring slots (the same operators).
            // (depth zero: the resident residency, unless always_stream; then the card's streamed depths)
            const int deepest = std::min(depths.maximum, model.layers);
            const int shallowest = std::min(depths.first(), deepest);
            for (int depth = stream_forced ? shallowest : 0; depth <= deepest;
                 depth = depth ? depth + 1 : shallowest) {
                auto copy = *draft;
                auto& plan = copy.plan;
                plan.representation = "diffusion-qwen3-" + std::to_string(static_cast<int>(dtype)) +
                    (depth ? ":streamed:" + std::to_string(depth) : ":resident") +
                    ":query-tile:" + std::to_string(query_tile);
                plan.streamed = depth > 0;
                plan.prefetch_depth = depth;
                const auto& loaded = plan.streamed ? storage.loaded_streamed : storage.loaded;
                plan.resident_weights_bytes = loaded.bytes;
                plan.resident_load_layouts.push_back({"diffusion-text", loaded.hash, loaded.bytes});
                plan.initial_h2d_bytes = storage.initial_upload;
                if (plan.streamed) {
                    plan.streaming_layouts.push_back({"qwen3-layer", storage.block.hash, storage.block.bytes});
                    plan.streaming_ring_bytes = streaming_ring_bytes(plan.streaming_layouts, depth, depths.ring_granule);
                    plan.h2d_bytes_per_forward = storage.layer_upload;
                } else {
                    plan.initial_h2d_bytes = checked_resource_add(storage.initial_upload, storage.layer_upload);
                }
                plan.transient_load_bytes = storage.conversion_held;
                if (factors) {
                    plan.resident_weights_bytes = checked_resource_add(plan.resident_weights_bytes,
                                                                       factors->device_bytes);
                    for (const auto& record : factors->records)
                        for (const auto& tensor : {record.A, record.B, record.D, record.bias_delta})
                            if (tensor.defined())
                                plan.initial_h2d_bytes = checked_resource_add(plan.initial_h2d_bytes, tensor.nbytes());
                }
                alternatives.push_back(std::move(copy));
            }
        }
        return alternatives;
    };
    request.finish = [&](std::vector<StageResourcePlan>& plans) {
        // A tiled alternative is kept only when it saves workspace over the untiled one: its explicit math is
        // a memory fallback, never to be picked by timing noise. Decided on the answer's own numbers (a
        // template's evaluation or a trace alike).
        std::optional<std::size_t> untiled;
        for (const auto& plan : plans)
            if (!plan.attention_query_tile) untiled = std::max(untiled.value_or(0), plan.workspace_bytes());
        if (untiled)
            std::erase_if(plans, [&](const StageResourcePlan& plan) {
                return plan.attention_query_tile && plan.workspace_bytes() >= *untiled;
            });
        for (auto& plan : plans) {
            const auto payload = diffusion_qwen3_payload(prepared.bundle.text_encoder, plan, factors.get());
            plan.retained_components = {{reference, component_representation_hash(payload, dtype, "qwen3")}};
            if (factors) plan.prepared_models.push_back(std::const_pointer_cast<PreparedLoraFactors>(factors));
        }
    };
    return plan::plan_stage(request);
}

namespace {
// One request per tiling candidate of `base` (the tile and the batch in its key, as the SDXL VAE's), planned at
// once (plan::plan_each), the answers in candidate order: the order placement tries them. A stage's candidate
// list is no longer in its key, so two sizes whose ladders differ share every candidate they have in common.
// Each request owns the plans its trace records against (`traced`); `trace` runs one candidate, and what it
// reads of its caller no request changes.
using CandidateTrace = std::function<std::vector<plan::PlanDraft>(
    const TileCandidate& candidate, std::deque<StageResourcePlan>& traced, std::span<const plan::Dim> symbols)>;
std::vector<StageResourcePlan> candidate_plans(const plan::PlanRequest& base,
                                               const std::vector<TileCandidate>& candidates,
                                               const CandidateTrace& trace) {
    std::vector<plan::PlanRequest> requests;
    requests.reserve(candidates.size());
    for (const auto candidate : candidates) {
        auto request = base;
        request.key.count("tile", candidate.tile).count("batch", candidate.batch);
        if (candidates.size() > 1)
            request.detail += " tile=" + std::to_string(candidate.tile) + " batch=" + std::to_string(candidate.batch);
        request.trace = [&trace, candidate, traced = std::make_shared<std::deque<StageResourcePlan>>()](
                            std::span<const plan::Dim> symbols) {
            traced->clear();   // (each trace of the request from nothing)
            return trace(candidate, *traced, symbols);
        };
        requests.push_back(std::move(request));
    }
    std::vector<StageResourcePlan> plans;
    for (auto& answer : plan::plan_each(requests))
        plans.insert(plans.end(), std::make_move_iterator(answer.begin()), std::make_move_iterator(answer.end()));
    return plans;
}
// `known_decode_hires`: a coverage probe's planning of phantom inputs, the kind its stage's own inputs had.
std::vector<StageResourcePlan> image_family_plans(const Stage& stage, const Gpu& card,
                                                  const std::vector<torch::Tensor>& inputs, int width, int height,
                                                  std::optional<bool> known_decode_hires) {
    const auto identity = std::dynamic_pointer_cast<const PreparedGenerateModel>(stage.model_identity());
    const auto prepared = identity ? identity->snapshot() : nullptr;
    if (!prepared) throw std::logic_error("image resource planning preceded host metadata preparation");
    const auto& op = stage.op();
    const auto& tag = stage.op_tag();
    const bool text_op = op.step == StageStep::TextEncode;
    // (a text stage of every family but MOSS, whose replay is its own: the one text entry, one cached plan)
    if (text_op && prepared->family != ModelFamily::Moss) return diffusion_text_resource_plans(stage, card, *prepared);
    const auto* dispatcher = dispatcher_for_generate();
    if (!dispatcher) throw std::logic_error("image resource planning has no dispatcher");
    const auto dtype = family_compute_dtype(prepared->family, dispatcher->config().inference_dtype);
    const auto depths = card_streaming_depths(card);
    const auto factors = prepared->text_lora_factors ? prepared->text_lora_factors->snapshot() : nullptr;
    const bool dit_op = op.sampling();
    // The key names what the builders read: the settings below, the weights' and masters' layouts, the
    // prepared prompt layout and source picture, the stage's inputs, and the job's settings for the replays
    // that read the job.
    // (The Anima and MOSS replays size their operators against the card's whole memory: the key's workspace.)
    plan::PlanRequest plan_request{plan::PlanKey("image", tag, card.cuda_index(), card.total_vram_bytes())};
    // What each family's trace finishes with, as its stage publishes it (stage_decomposers.cpp): Z-Image and
    // Flux2 one tensor at slot 0; MOSS and Anima the stage's tensor at slot 0 and an inpaint's clean latent
    // and keep mask at slots 1 and 2 (kSlot*Clean, kSlot*Keep; an inpaint-encode stage publishes only those
    // two: its first tensor is the clean latent again, or none).
    if (prepared->family == ModelFamily::ZImage || prepared->family == ModelFamily::Flux2)
        plan_request.output_slots = {0};
    else if (prepared->family == ModelFamily::Moss || prepared->family == ModelFamily::Anima)
        plan_request.output_slots = {op.step == StageStep::InpaintEncode ? -1 : 0, 1, 2};
    auto& key = plan_request.key;
    plan_request.detail = "width=" + std::to_string(width) + " height=" + std::to_string(height);
    key.count("dtype", static_cast<std::int64_t>(dtype)).count("max_depth", depths.maximum)
       .flag("depth_forced", depths.forced)
       .count("family", static_cast<std::int64_t>(prepared->family))
       .flag("anima_stream", runtime_tuning().stream_always("anima_dit"))
       .flag("anima_vae_stream", runtime_tuning().stream_always("anima_vae"))
       .count("vae_tile_batch_card", card_vae_tile_batch(card))
       .flag("anima_fp8", runtime_tuning().anima.fp8_enabled)
       .flag("zimage_stream", runtime_tuning().stream_always("zimage_dit"))
       .flag("flux2_stream", runtime_tuning().stream_always("flux2_dit"));
    // The weights' layouts, never their contents: the components (the weights' contents and the stage's model
    // reference) are the job's, named by the request's finish (plan_components) as are its host owners.
    plan::key_source(key, "primary", prepared->bundle.primary);
    plan::key_source(key, "text_encoder", prepared->bundle.text_encoder);
    plan::key_source(key, "vae", prepared->bundle.vae);
    // What the op's step reads of the request (E32, stage_param_reads): a step without Prompt (a VAE's, a
    // latent's) keys no LoRA, text factor or prompt structure -- its stage reads none of them.
    const auto reads = stage_param_reads(op.step);
    const bool reads_prompt = reads.has(ParamGroup::Prompt);
    key.count("reads", reads.bits);
    if (reads_prompt) {
        key.count("tokens", static_cast<std::int64_t>(prepared->text_tokens.size()));
        key.flag("text_lora_factors", factors != nullptr)
           .layout("text_lora_factors.layout", plan::layout_of(factors));
        plan::key_loras(key, prepared->loras);
    }
    key.count("inputs", static_cast<std::int64_t>(inputs.size()));
    // The prepared masters the replays restore their modules from, each only for the stages whose plans read
    // it (another stage's key would change, and miss, as the master is published or released mid-job): one
    // snapshot each, the trace's layout and the finish's components alike.
    const auto master_layout = [](const auto& master) {
        return plan::layout_of(master ? std::shared_ptr<const Weights>(master, &master->weights) : nullptr);
    };
    const auto anima_dit = dit_op && prepared->anima_dit_weights ? prepared->anima_dit_weights->snapshot() : nullptr;
    if (dit_op) key.flag("anima_dit", anima_dit != nullptr).layout("anima_dit.layout", master_layout(anima_dit));
    // (MOSS: its masters, MossPipeline::masters -- the text master, the DiT the stage runs)
    const auto owner = std::dynamic_pointer_cast<GenerateJob>(WorkQueue::instance().get_job_for_stage(stage.id()));
    const bool moss = prepared->family == ModelFamily::Moss;
    if (moss && !owner) throw std::logic_error("image resource planning lost its owning job");
    // The job's request as this planner reads it: the job's own, or under a coverage probe the probed job's
    // sizes in it (apply_probe_shape).
    const auto job_params = [&owner] {
        auto params = owner->params();
        apply_probe_shape(params);
        return params;
    };
    const auto moss_masters = moss ? MossPipeline::masters(*prepared, op, job_params()) : MossPipeline::Masters{};
    if (text_op && moss)
        key.flag("moss_text_master", moss_masters.text != nullptr)
           .layout("moss_text_master.layout", master_layout(moss_masters.text));
    // (the [anima] settings the replay reads, reloadable live)
    const auto& anima = runtime_tuning().anima;
    key.flag("anima_sage", anima.sage_enabled).flag("anima_fused", anima.fused_kernels)
       .flag("anima_cfg_interval", anima.cfg_interval_enabled).flag("fbcache", fbcache_enabled());
    // The job's settings. The replays read the job itself (MOSS's every stage; Anima's, Z-Image's and Flux2's
    // non-text ones); the shared text plans, asked for after their job is gone (a cancel racing a claim), are
    // keyed without it.
    const bool reads_job = prepared->family == ModelFamily::Moss
        || ((prepared->family == ModelFamily::Anima || prepared->family == ModelFamily::ZImage
             || prepared->family == ModelFamily::Flux2) && !text_op);
    if (!owner && reads_job) throw std::logic_error("image resource planning lost its owning job");
    // A templated op (ImageTemplate): its sizes are symbols, its inputs made at them, checked here against the
    // stage's real inputs (a difference: the exact tier, logged). Every other plan is the exact tier's (the
    // SDXL-family image code is not on Dims yet): its sizes and inputs in the key.
    ImageTemplate image_template;
    std::vector<plan::PlanSize> template_sizes;
    // (the stage's CPU-prepared picture: its box and own size are the template's symbols)
    const auto storage = stage.retain_host_preparation();
    if (reads_job && (prepared->family == ModelFamily::Moss || prepared->family == ModelFamily::Anima)) {
        auto own = job_params();
        own.prepared_host = prepared;
        if (storage) own.prepared_anima_image = storage->anima_image;
        // (what a decode's input IS is read against the job's own request: under a probe, whose request carries
        //  the probe's sizes, the unprobed one, until the kind is decided and carried; `own` otherwise, which is
        //  the job's request itself)
        std::optional<GenerateParams> unprobed;
        if (plan::PlanProbeScope::current() && !known_decode_hires && op.step == StageStep::VaeDecode) {
            unprobed = owner->params();
            unprobed->prepared_host = prepared;
            if (storage) unprobed->prepared_anima_image = storage->anima_image;
        }
        const auto& structure = unprobed ? *unprobed : own;
        image_template = prepared->family == ModelFamily::Moss
            ? moss_template(op, reads, own, structure, known_decode_hires, inputs)
            : anima_template(op, reads, own, structure, known_decode_hires, inputs);
        if (image_template.templated) {
            std::vector<plan::Dim> values(image_template.values.begin(), image_template.values.end());
            const auto shapes = image_template.inputs(values);
            bool matches = shapes.size() == inputs.size();
            for (std::size_t i = 0; matches && i < inputs.size(); ++i)
                matches = plan::traced_values(shapes[i]) == inputs[i].sizes().vec();   // (any layout: key_layout)
            // (a coverage probe: the stage's inputs are its own job's, the sizes planned another's. Planned
            //  from inputs of those sizes with nothing in them, as a stage planned ahead of its inputs is.)
            // What each input IS (a base or a hires latent: a template reads that off the inputs' sizes) is
            // the stage's own, read from the job's unprobed request and its real inputs (`structure`), and
            // carried into the planning of the phantoms; the sizes are the probe's: the template's own shapes.
            if (!matches && plan::PlanProbeScope::current()) {
                const auto& probed_shapes = shapes;
                if (probed_shapes.size() != inputs.size() || inputs.empty() ||
                    !std::ranges::all_of(inputs, [](const torch::Tensor& input) { return input.defined(); }))
                    throw plan::PlanProbeRefused("not_plannable");
                std::vector<torch::Tensor> probed;
                bool differs = false;
                for (std::size_t i = 0; i < inputs.size(); ++i) {
                    const auto sizes = plan::traced_values(probed_shapes[i]);
                    differs = differs || sizes != inputs[i].sizes().vec();
                    probed.push_back(fb::phantom_like(inputs[i], sizes));
                }
                // (likenesses of the very inputs it was given would come back here: not this planner's sizes)
                if (!differs) throw plan::PlanProbeRefused("not_plannable");
                return image_family_plans(stage, card, probed, width, height, image_template.decode_hires);
            }
            if (!matches) {
                spdlog::warn("[plan] {}: the stage's inputs differ from the request's sizes; planned exactly", tag);
                image_template = {};
            }
        }
        if (image_template.templated) {
            for (std::size_t i = 0; i < image_template.names.size(); ++i)
                template_sizes.push_back(plan_request.size(image_template.names[i], image_template.values[i]));
            for (const auto& [name, value] : image_template.counts) key.count(name, value);
            for (std::size_t i = 0; i < inputs.size(); ++i) plan_request.key_layout("input." + std::to_string(i), inputs[i]);
        }
    }
    plan_request.templated = image_template.templated;
    key.flag("sized_by_symbols", image_template.templated);
    if (!image_template.templated) {
        key.count("width", width).count("height", height);
        for (std::size_t i = 0; i < inputs.size(); ++i)
            (void)plan_request.tensor("input." + std::to_string(i), inputs[i]);
    }
    // The trace's Meta inputs and the family's sizes in its symbols (a templated op), else copies of the inputs.
    const auto trace_inputs = [&](std::span<const plan::Dim> symbols) {
        std::vector<plan::Dim> flat;
        std::vector<torch::Tensor> metadata;
        if (!image_template.templated) {
            for (const auto& input : inputs) metadata.push_back(fb::meta_like(input));
            return std::pair{flat, metadata};
        }
        for (const auto& size : template_sizes) flat.push_back(size.in(symbols));
        const auto shapes = image_template.inputs(flat);
        for (std::size_t i = 0; i < inputs.size(); ++i) metadata.push_back(fb::meta_input(inputs[i], shapes.at(i)));
        return std::pair{flat, metadata};
    };
    key.flag("reads_job", reads_job);
    if (reads_job) key_generate_request(key, job_params(), !image_template.templated, reads);
    key.flag("anima_text", prepared->anima_text != nullptr);
    if (prepared->anima_text && reads_prompt) key_anima_text(key, *prepared->anima_text, !image_template.templated);
    // (the prepared picture: read by the steps that read a source or a mask)
    if (reads.has(ParamGroup::Sources) || reads.has(ParamGroup::Mask))
        key_anima_image(plan_request, storage ? storage->anima_image.get() : nullptr, image_template.templated);
    if (prepared->family == ModelFamily::Moss) {
        // The DiT the stage runs (MossPipeline::masters, taken once: the key, the trace, the finish's components
        // alike): its master's layout, its factors' layout, whether it is a baked master (folded already), and
        // whether this stage merges a pending bake (no streaming) with the merge's device bytes (the trace's).
        const auto& selection = moss_masters;
        const auto& factors_moss = selection.factors;
        key.flag("moss_dit", selection.master != nullptr).layout("moss_dit.layout", master_layout(selection.master))
           .flag("moss_dit.baked", selection.master &&
                                   ModelType::of(selection.master->key().ref).role == ModelRole::Bake)
           .flag("moss_lora", factors_moss != nullptr).layout("moss_lora.layout", plan::layout_of(factors_moss))
           .flag("moss_merging", selection.merging)
           .count("moss_merge_bytes", selection.merging
                                       ? static_cast<std::int64_t>(selection.pending->plan.device_bytes) : 0);
        key.flag("moss_text", prepared->moss_text != nullptr);
        if (prepared->moss_text && reads_prompt) key_moss_text(key, *prepared->moss_text, !image_template.templated);
        // The daemon's MOSS settings shape the sampler's replay (its streaming, attention path, negative branch
        // skip, guided steps, the First-Block-Cache's walk, the edit layout its references are prepared in):
        // keyed where the step reads the guidance (the samplers) only.
        const auto settings = moss_settings();
        if (reads.has(ParamGroup::Guidance)) {
            key.flag("moss_stream", runtime_tuning().stream_always("moss_dit"));
            key.flag("moss_sage", settings.sage).real("moss_cfg_low", settings.cfg_interval_low)
               .real("moss_cfg_high", settings.cfg_interval_high);
            const auto key_layers = [&](const std::string& name, const std::vector<int>& layers) {
                key.count(name, static_cast<std::int64_t>(layers.size()));
                for (std::size_t i = 0; i < layers.size(); ++i) key.count(name + "." + std::to_string(i), layers[i]);
            };
            key_layers("moss_skip", settings.uncond_skip_layers);
            key_layers("moss_edit_skip", settings.edit_uncond_skip_layers);
            key.flag("moss_fbcache", settings.fbcache).real("moss_fbcache_threshold", settings.fbcache_threshold)
               .count("moss_fbcache_warmup", settings.fbcache_warmup)
               .count("moss_fbcache_max_skips", settings.fbcache_max_consec_skips)
               .count("moss_fbcache_taylor", settings.fbcache_taylor_order)
               .choice("moss_edit_layout", settings.edit_layout).flag("moss_edit_adapter", moss_edit_available());
        }
        plan::key_source(key, "moss_distill", prepared->bundle.moss_distill_time);
        auto request = job_params();
        request.prepared_host = prepared;
        request.resolved_loras = prepared->loras;
        if (storage) request.prepared_anima_image = storage->anima_image;
        // Every answer: a denoise draft is its trace's work (the run's own steps); the components are the job's;
        // the prepared masters (and the DiT's LoRA factors) ride each attempt's plans, the loaders reading them from
        // the committed plan.
        std::vector<std::shared_ptr<ModelBase>> owners;
        if (op.step == StageStep::TextEncode) {
            if (!moss_masters.text) throw std::logic_error("MOSS plan lost prepared text ownership");
            owners.push_back(moss_masters.text);
        } else if (dit_op) {
            if (!selection.master) throw std::logic_error("MOSS plan lost prepared DiT ownership");
            owners.push_back(selection.master);
            if (factors_moss) owners.push_back(std::const_pointer_cast<PreparedLoraFactors>(factors_moss));
        }
        plan_request.finish = [&](std::vector<StageResourcePlan>& plans) {
            for (auto& plan : plans) {
                plan.retained_components = MossPipeline::plan_components(stage, request, selection, plan);
                for (const auto& held : owners) plan.prepared_models.push_back(held);
            }
        };
        // (the weights' measurement: one for the stage's candidates, plan item 2.4-c)
        const auto measured = MossPipeline::plan_measurement();
        return candidate_plans(plan_request, MossPipeline::plan_candidates(op, card, request, width, height),
            [&](const TileCandidate& candidate, std::deque<StageResourcePlan>& traced,
                std::span<const plan::Dim> symbols) {
                const auto [flat, metadata] = trace_inputs(symbols);
                const auto sizes = image_template.templated ? std::optional(moss_sizes(flat, image_template.layout))
                                                            : std::nullopt;
                return MossPipeline::resource_plans(stage, card, metadata, sizes ? &*sizes : nullptr, request, width,
                                                    height, traced, &moss_masters, &candidate, measured.get());
            });
    }
    std::vector<StageResourcePlan> plans;
    if (prepared->family == ModelFamily::Anima) {
        auto request = job_params();
        request.prepared_host = prepared;
        request.resolved_loras = prepared->loras;
        // The image stages' plans replay the VAE encode over the CPU-
        // prepared pixels, exactly as execution does (params_copy_for).
        // Planning without them threw "Anima image GPU stage has no
        // CPU-prepared inputs" for EVERY Anima img2img: 0 of 29 finished
        // across the fleet on 2026-09-22.
        if (storage) request.prepared_anima_image = storage->anima_image;
        // Every answer: the components are the job's (the DiT master's: the key's snapshot), and the DiT
        // master rides each attempt's plans.
        const auto components = AnimaPipeline::stage_components(op, request);
        // (planned ahead of the stage's weight preparation: the typed answer, the stage is planned when ready)
        if (dit_op && !anima_dit) throw PlannedBeforePreparation("Anima DiT planning preceded weight preparation");
        plan_request.finish = [&](std::vector<StageResourcePlan>& plans) {
            for (auto& plan : plans) {
                plan.retained_components = AnimaPipeline::plan_components(stage, request, components, anima_dit, plan);
                if (dit_op) plan.prepared_models.push_back(anima_dit);
            }
        };
        plans = candidate_plans(plan_request, AnimaPipeline::plan_candidates(components, card, request, width, height),
            [&](const TileCandidate& candidate, std::deque<StageResourcePlan>& traced,
                std::span<const plan::Dim> symbols) {
                const auto [flat, metadata] = trace_inputs(symbols);
                const auto sizes = image_template.templated ? std::optional(anima_sizes(flat, image_template.layout))
                                                            : std::nullopt;
                return AnimaPipeline::resource_plans(stage, card, metadata, sizes ? &*sizes : nullptr, request, width,
                                                     height, traced, anima_dit, &candidate);
            });
    } else if (prepared->family == ModelFamily::ZImage || prepared->family == ModelFamily::Flux2) {
        // The DiT and VAE stages replay their bodies on Meta (ZImagePipeline / Flux2Pipeline::resource_plans), the
        // exact tier's: the sizes and inputs keyed above.
        const bool zimage = prepared->family == ModelFamily::ZImage;
        auto request = job_params();
        request.prepared_host = prepared;
        request.resolved_loras = prepared->loras;
        const auto* tokenizer = dispatcher->qwen_tokenizer();
        if (!tokenizer) throw std::logic_error("Z-Image/Flux2 planning has no Qwen3 tokenizer");
        std::deque<StageResourcePlan> traced;   // (the drafts' plans, alive until plan_stage returns)
        plan_request.trace = [&](std::span<const plan::Dim> symbols) {
            const auto [flat, metadata] = trace_inputs(symbols);
            (void)flat;
            return zimage
                ? ZImagePipeline::resource_plans(stage, card, metadata, request, *tokenizer, width, height, traced)
                : Flux2Pipeline::resource_plans(stage, card, metadata, request, *tokenizer, width, height, traced);
        };
        plan_request.finish = [&](std::vector<StageResourcePlan>& plans) {
            for (auto& plan : plans)
                plan.retained_components = zimage ? ZImagePipeline::plan_components(stage, request, plan)
                                                  : Flux2Pipeline::plan_components(stage, request, plan);
        };
        plans = plan::plan_stage(plan_request);
    } else {
        throw std::logic_error(std::string("image-family planning has no implementation for ") +
                               std::string(family_to_string(prepared->family)));
    }
    return plans;
}
}  // namespace

std::vector<StageResourcePlan> image_family_resource_plans(
    const Stage& stage, const Gpu& card, const std::vector<torch::Tensor>& inputs,
    int width, int height) {
    return image_family_plans(stage, card, inputs, width, height, std::nullopt);
}

}  // namespace foxburrow
