#pragma once

// A stage's operation as a type (plan DESIGN 9.2 §4).
//
// Every stage is constructed with a StageOp: the family whose pipeline runs it, the step it is in that pipeline,
// whether it is the host-storage preparation ahead of that step (`_load`), and whether it is a training job's
// step. Everything the engine asks of an operation is a field of the step's row in kStageSteps: its StageKind,
// whether it runs on the CPU lane, the operator op it is gated as, whether its steps move the job's progress, and
// its span of the progress bar. Nothing reads the op tag's text to learn any of these.
//
// The op tag (op_tag()) is the operation's WORD: "<family>_<suffix>[_load]", "train_<family>_<suffix>[_load]", or
// the bare suffix of a stage no family owns ("tag", "upscale_load"). It is written in logs, plan keys, the
// traffic statistics, and read from the configuration's stage lists (deny_stages, resident_stages,
// stream_when_best, prefer_stages) through stage_op_from_tag. The words are exactly the ones the engine has always
// written, so an operator's existing lists keep matching.

#include <array>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

#include "foxburrow/model_family.hpp"
#include "foxburrow/stage_kind.hpp"
#include "foxburrow/wire_words.hpp"

namespace foxburrow {

// ── THE OPERATOR'S OPS ──────────────────────────────────────────────────────
// What a card's allow_ops / deny_ops name (foxburrow.ini [GPU-…]). Each stage is gated as one of these, or as
// None: a structural or CPU-lane step that executes no gated operator, which a restricted card may still run so
// that it can finish a job it legitimately holds.
enum class GateOp : std::uint8_t {
    ClipLEncode, ClipGEncode, UnetSample, VaeEncode, VaeDecode, Esrgan, Bicubic,
    // NVENC encode of a decoded clip: its own op, because a card can run a DiT and have no NVENC session.
    VideoEncode,
    // The standalone job kinds, each its own whole pipeline.
    Tag, BgRemove, Embed,
    // Every GPU stage of a LoRA training job, whatever it encodes or samples on the way.
    TrainStep,
    None,
};
inline constexpr std::array<WireWord<GateOp>, 12> kGateOpWords{{
    {GateOp::ClipLEncode, "clip_l_encode"}, {GateOp::ClipGEncode, "clip_g_encode"},
    {GateOp::UnetSample, "unet_sample"},    {GateOp::VaeEncode, "vae_encode"},
    {GateOp::VaeDecode, "vae_decode"},      {GateOp::Esrgan, "esrgan"},
    {GateOp::Bicubic, "bicubic"},           {GateOp::VideoEncode, "video_encode"},
    {GateOp::Tag, "tag"},                   {GateOp::BgRemove, "bgremove"},
    {GateOp::Embed, "embed"},               {GateOp::TrainStep, "train_step"},
}};
static_assert(words_in_enum_order(kGateOpWords, GateOp::TrainStep));
constexpr std::string_view to_wire(GateOp op) { return word_of(kGateOpWords, op); }

// A group word an operator may write in allow_ops / deny_ops for several ops at once. Its ops end at the first
// GateOp::None.
struct GateOpGroup {
    std::string_view          word;
    std::array<GateOp, 7>     ops;
};
inline constexpr std::array<GateOpGroup, 8> kGateOpGroups{{
    // the image pipeline as a whole
    {"generate", {GateOp::ClipLEncode, GateOp::ClipGEncode, GateOp::UnetSample, GateOp::VaeEncode,
                  GateOp::VaeDecode, GateOp::Esrgan, GateOp::Bicubic}},
    // the video pipeline as a whole (text and image encode, denoise, VAE decode, NVENC): exactly the set a video
    // job needs and nothing else
    {"video", {GateOp::ClipLEncode, GateOp::UnetSample, GateOp::VaeEncode, GateOp::VaeDecode, GateOp::VideoEncode,
               GateOp::None, GateOp::None}},
    // /upscale and the upscale half of hires-fix
    {"upscale", {GateOp::Esrgan, GateOp::Bicubic, GateOp::None, GateOp::None, GateOp::None, GateOp::None,
                 GateOp::None}},
    {"vae", {GateOp::VaeEncode, GateOp::VaeDecode, GateOp::None, GateOp::None, GateOp::None, GateOp::None,
             GateOp::None}},
    // single-op groups, so a job kind's word works as the op's
    {"tag", {GateOp::Tag, GateOp::None, GateOp::None, GateOp::None, GateOp::None, GateOp::None, GateOp::None}},
    {"bgremove", {GateOp::BgRemove, GateOp::None, GateOp::None, GateOp::None, GateOp::None, GateOp::None,
                  GateOp::None}},
    {"embed", {GateOp::Embed, GateOp::None, GateOp::None, GateOp::None, GateOp::None, GateOp::None, GateOp::None}},
    {"train", {GateOp::TrainStep, GateOp::None, GateOp::None, GateOp::None, GateOp::None, GateOp::None,
               GateOp::None}},
}};

// ── THE STEPS ───────────────────────────────────────────────────────────────
enum class StageStep : std::uint8_t {
    // a family pipeline's steps
    TextEncode, InitLatent, DenoiseBase, DenoiseHires, DitSample, DitSampleHires, VaeDecode, VaeDecodeFinal,
    VaeEncode, VaeEncodeHires, HiresLatent, HiresEncode, EnhanceSource, EnhanceEncode, InpaintEncode,
    RefEncode,   // a MOSS reference picture into its clean latent: StageOp::reference names which
    ImageEncode, Connect, EncodeVideo, AudioDecode, Esrgan, Finalize, Bake, GpuBake,
    Load,        // the family's host prepare (`<family>_load`), not a step's storage prep (StageModifier::Load)
    // a training job's steps (train_<family>_<suffix>)
    TrainPrep, TrainCacheText, TrainCacheContext, TrainCacheLatents, TrainEncodeLatents, TrainSegment,
    TrainPreview, TrainPreviewDecode, TrainValidate, TrainExport,
    // the standalone jobs' steps, which no family owns (the bare suffix)
    Upscale, Tag, BgRemove, BgRemoveFinalize, Embed,
};
inline constexpr std::size_t kStageStepCount = static_cast<std::size_t>(StageStep::Embed) + 1;

// Where a step's word may stand: after a family's prefix, after "train_<family>_", or alone.
enum class StepScope : std::uint8_t { Family, Training, Bare };

// The job's progress bar over a step: the percent its start reports, and for a sampling step the percent its
// last step reaches (the next stage's). start < 0: the step reports no number of its own.
struct ProgressBand {
    std::int8_t start = -1;
    std::int8_t end   = -1;
};

struct StageStepRow {
    StageStep        step;
    std::string_view suffix;
    StepScope        scope;
    StageKind        kind;        // its queue_stages row and live label
    StageKind        load_kind;   // its storage prep's (StageModifier::Load)
    GateOp           gate;
    bool             prep;        // runs on the CPU lane, never on a card
    bool             sampling;    // a sampling loop, whose steps move the bar within the stage (StageProgress)
    ProgressBand     band;
};

namespace stage_rows {
using enum StageStep;
using K = StageKind;
using G = GateOp;
constexpr ProgressBand none{};
constexpr ProgressBand at(int percent) {
    return {static_cast<std::int8_t>(percent), static_cast<std::int8_t>(percent)};
}
constexpr ProgressBand span(int from, int to) { return {static_cast<std::int8_t>(from), static_cast<std::int8_t>(to)}; }
enum Flags : unsigned { kPlain = 0, kPrep = 1, kSampling = 2 };
constexpr StageStepRow row(StepScope scope, StageStep step, std::string_view suffix, K kind, G gate, ProgressBand band,
                           unsigned flags = kPlain, K load_kind = K::LOAD_CHECKPOINT) {
    return {step, suffix, scope, kind, load_kind, gate, (flags & kPrep) != 0, (flags & kSampling) != 0, band};
}
constexpr StageStepRow fam(StageStep step, std::string_view suffix, K kind, G gate, ProgressBand band,
                           unsigned flags = kPlain) {
    return row(StepScope::Family, step, suffix, kind, gate, band, flags);
}
constexpr StageStepRow train(StageStep step, std::string_view suffix, K kind, unsigned flags = kPlain) {
    return row(StepScope::Training, step, suffix, kind, G::TrainStep, none, flags);
}
constexpr StageStepRow bare(StageStep step, std::string_view suffix, K kind, G gate, ProgressBand band,
                            unsigned flags = kPlain, K load_kind = K::LOAD_CHECKPOINT) {
    return row(StepScope::Bare, step, suffix, kind, gate, band, flags, load_kind);
}
// (the table is written inside this namespace, never brought out by a using-directive: its helpers and the
//  enumerators `using enum` names hide foxburrow's own `train` namespace and `TrainPreview` struct only here)
inline constexpr std::array<StageStepRow, kStageStepCount> kRows{{
    fam(TextEncode, "text_encode", K::TEXT_ENCODE, G::ClipLEncode, at(8)),
    fam(InitLatent, "init_latent", K::INIT_LATENT, G::None, at(10)),
    fam(DenoiseBase, "denoise_base", K::DENOISE_BASE, G::UnetSample, span(25, 60), kSampling),
    fam(DenoiseHires, "denoise_hires", K::DENOISE_HIRES, G::UnetSample, span(88, 98), kSampling),
    fam(DitSample, "dit_sample", K::DIT_SAMPLE, G::UnetSample, span(20, 60), kSampling),
    // (the hires DiT pass reports as DENOISE_HIRES, so the stage log tells the two passes apart)
    fam(DitSampleHires, "dit_sample_hires", K::DENOISE_HIRES, G::UnetSample, span(88, 98), kSampling),
    fam(VaeDecode, "vae_decode", K::VAE_DECODE, G::VaeDecode, at(60)),
    fam(VaeDecodeFinal, "vae_decode_final", K::VAE_DECODE, G::VaeDecode, at(60)),
    fam(VaeEncode, "vae_encode", K::VAE_ENCODE, G::VaeEncode, at(80)),
    fam(VaeEncodeHires, "vae_encode_hires", K::VAE_ENCODE, G::VaeEncode, at(80)),
    // (the latent-space hires upscale: bilinear on the base latent, then re-noised)
    fam(HiresLatent, "hires_latent", K::UPSCALE, G::None, none),
    fam(HiresEncode, "hires_encode", K::VAE_ENCODE, G::VaeEncode, at(80)),
    fam(EnhanceSource, "enhance_source", K::ENHANCE_SOURCE, G::None, none),
    fam(EnhanceEncode, "enhance_encode", K::VAE_ENCODE, G::VaeEncode, none),
    fam(InpaintEncode, "inpaint_encode", K::VAE_ENCODE, G::VaeEncode, none),
    fam(RefEncode, "ref_encode", K::VAE_ENCODE, G::VaeEncode, none),
    fam(ImageEncode, "image_encode", K::VAE_ENCODE, G::VaeEncode, at(12)),
    fam(Connect, "connect", K::CONNECT, G::None, none),
    // (a video's NVENC stage IS its finalize: it publishes the result; FINALIZE keeps the bot's ENUM)
    fam(EncodeVideo, "encode_video", K::FINALIZE, G::VideoEncode, at(96)),
    // (H3's audio VAE: a VAE decode, which keeps the bot's ENUM)
    fam(AudioDecode, "audio_decode", K::VAE_DECODE, G::VaeDecode, none),
    fam(Esrgan, "esrgan", K::ESRGAN, G::Esrgan, at(70)),
    fam(Finalize, "finalize", K::FINALIZE, G::None, at(98)),
    fam(Bake, "bake", K::BAKE_LORA, G::None, none, kPrep),
    fam(GpuBake, "gpu_bake", K::BAKE_LORA, G::None, none),
    fam(Load, "load", K::LOAD_CHECKPOINT, G::None, none, kPrep),
    train(TrainPrep, "prep", K::TRAIN_PREP, kPrep),
    train(TrainCacheText, "cache_text", K::TEXT_ENCODE),
    train(TrainCacheContext, "cache_context", K::TEXT_ENCODE),
    train(TrainCacheLatents, "cache_latents", K::VAE_ENCODE),
    train(TrainEncodeLatents, "encode_latents", K::VAE_ENCODE),
    train(TrainSegment, "segment", K::TRAIN),
    train(TrainPreview, "preview", K::DENOISE_BASE),
    train(TrainPreviewDecode, "preview_decode", K::VAE_DECODE),
    train(TrainValidate, "validate", K::DENOISE_BASE),
    train(TrainExport, "export", K::FINALIZE, kPrep),
    bare(Upscale, "upscale", K::UPSCALE, G::Esrgan, none, kPlain, K::LOAD_ESRGAN),
    bare(Tag, "tag", K::TAG, G::Tag, none),
    bare(BgRemove, "bgremove", K::BGREMOVE, G::BgRemove, none, kPlain, K::LOAD_BGREMOVE),
    bare(BgRemoveFinalize, "bgremove_finalize", K::FINALIZE, G::None, at(98), kPrep),
    bare(Embed, "embed", K::EMBED, G::Embed, none, kPlain, K::LOAD_EMBED),
}};
}  // namespace stage_rows

inline constexpr const std::array<StageStepRow, kStageStepCount>& kStageSteps = stage_rows::kRows;

consteval bool stage_steps_in_order() {
    for (std::size_t i = 0; i < kStageSteps.size(); ++i) {
        if (static_cast<std::size_t>(kStageSteps[i].step) != i) return false;
        for (std::size_t k = i + 1; k < kStageSteps.size(); ++k)
            if (kStageSteps[i].suffix == kStageSteps[k].suffix) return false;
    }
    return true;
}
static_assert(stage_steps_in_order(), "kStageSteps: one row per StageStep, in enum order, each suffix once");

constexpr const StageStepRow& row_of(StageStep step) { return kStageSteps[static_cast<std::size_t>(step)]; }

// ── THE OPERATION ───────────────────────────────────────────────────────────
enum class StageModifier : std::uint8_t {
    None,
    // the host-storage preparation ahead of the step (`<its tag>_load`): reads what the step needs into host
    // memory on the CPU lane
    Load,
};

struct StageOp {
    ModelFamily   family    = ModelFamily::Unknown;   // Unknown for a Bare step
    StageStep     step      = StageStep::Finalize;
    StageModifier modifier  = StageModifier::None;
    std::uint8_t  reference = 0;                      // RefEncode's picture (moss_ref_encode0..3); 0 otherwise

    friend constexpr auto operator<=>(const StageOp&, const StageOp&) = default;

    constexpr bool training() const { return row_of(step).scope == StepScope::Training; }
    constexpr bool load() const { return modifier == StageModifier::Load; }
    // What the operation is under its modifier: a storage prep is the CPU lane's, gated as its step is, and
    // reports its own load kind and no span of the bar (a host read is not its step's work).
    constexpr StageKind kind() const { return load() ? row_of(step).load_kind : row_of(step).kind; }
    constexpr GateOp gate() const { return row_of(step).gate; }
    constexpr bool prep() const { return load() || row_of(step).prep; }
    constexpr bool sampling() const { return !load() && row_of(step).sampling; }
    constexpr ProgressBand band() const { return load() ? ProgressBand{} : row_of(step).band; }
    constexpr bool is(StageStep s) const { return step == s && !load(); }
    constexpr bool is(ModelFamily f, StageStep s) const { return family == f && is(s); }
};

// The storage prep ahead of an operation: the same operation under the Load modifier.
// The bare job steps' ops, named once: each is the one op of its job kind's stage (and of the capability the
// configuration derives from it).
inline constexpr StageOp kTagOp{.step = StageStep::Tag};
inline constexpr StageOp kBgRemoveOp{.step = StageStep::BgRemove};
inline constexpr StageOp kEmbedOp{.step = StageStep::Embed};
inline constexpr StageOp kUpscaleOp{.step = StageStep::Upscale};

constexpr StageOp storage_prep_of(StageOp op) {
    op.modifier = StageModifier::Load;
    return op;
}

// The operation's word (see the top of this file).
std::string op_tag(const StageOp& op);
// The operation a word names; none for a word that names no operation. Read only where an operator writes a
// stage word (the configuration's stage lists).
std::optional<StageOp> stage_op_from_tag(std::string_view tag);

}  // namespace foxburrow
