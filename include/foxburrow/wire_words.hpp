#pragma once

// The words the engine and the bot say to each other about what a burrow is and
// can do, as types.
//
// A word is turned into one of these where it is read (the configuration file,
// a frame from the bot) and back into its word where it is written (a frame, an
// HTTP answer, a log line, an error text). Nowhere else in the engine is a
// capability, a lane, an advertised job kind or a model group a string.
//
// The bot has the same types under the same names, with the same members in the
// same order: makefoxsrv/cs/FoxBurrowWords.cs. A member added to one side is
// added to the other. (ModelFamily, the fifth of them, is in model_family.hpp.)
//
// THE WIRE DOES NOT CHANGE BY THIS. Every word is spelled as it always was, and
// a set of these values is ordered by its members' WORDS, as the std::set of
// strings it replaces was: a capability list is written in the same order.

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "foxburrow/model_family.hpp"

namespace foxburrow {

// A family's word under the name every other word here is written by: what
// the generic writers of a list of words call (wire_array, wire_words_json.hpp,
// for a card's drain families).
constexpr std::string_view to_wire(ModelFamily family) { return family_to_string(family); }

// ── Error classes ───────────────────────────────────────────────────────────
// Failure classification for JobFailed / job_event state=failed wire
// frames. Bot dispatch uses this to decide retry vs fail-fast.
//
//   - Retryable:        transient — re-queue with preserveQueuePosition.
//   - ParamInvalid:     bad parameters in the submit (mask wrong size,
//                       unsupported steps, etc) — terminal, fail-fast.
//   - ModelNotFound:    model name doesn't resolve — terminal, fail-fast.
//   - OutOfMemoryHard:  three-tier OOM recovery exhausted on this GPU.
//                       Re-queue (different GPU may succeed).
//   - GpuFault:         CUDA/PCIe error on the GPU. GPU goes offline;
//                       job re-queues.
//   - Cancelled:        user-initiated cancel. Terminal, no retry.
//   - Capacity:         the burrow ACCEPTED the job but could not seat it
//                       within the admission-gate ceiling (~2s). Not a
//                       defect in the job and not this card being broken —
//                       the card is simply full right now. The bot re-routes
//                       to another burrow (or re-queues here after a short
//                       cooldown) with NO retry-count charge, exactly like
//                       OutOfMemoryHard, but distinguished so the burrow's
//                       own slot-learning can see how often it over-promised.
//   - Unknown:          legacy / unclassified — bot treats as Retryable
//                       once with capped backoff.
// The coarse class of a failure, as the bot has always been sent it (job_event error_class, result_ready,
// the outbox, the welcome's error_classes). The engine's own reason is ErrorReason (failure.hpp), whose table
// gives each reason one of these.
enum class ErrorClass : std::uint8_t {
    Unknown          = 0,
    Retryable        = 1,
    ParamInvalid     = 2,
    ModelNotFound    = 3,
    OutOfMemoryHard  = 4,
    GpuFault         = 5,
    Cancelled        = 6,
    Capacity         = 7,
    // No card of THIS burrow can ever run the job, whatever else it is doing:
    // every card allowed the work has no execution plan that fits its arena,
    // none was merely busy, none was offline. A burrow with larger cards may
    // still run it, so the bot offers it nowhere it was already refused and
    // ends the job once every capable burrow has refused it.
    WontFitForever   = 8,
};

struct ErrorClassWord {
    ErrorClass       error_class;
    std::string_view word;
};
// In enum order: the welcome's error_classes list is written from it.
inline constexpr std::array<ErrorClassWord, 9> kErrorClassWords{{
    {ErrorClass::Unknown,         "unknown"},
    {ErrorClass::Retryable,       "retryable"},
    {ErrorClass::ParamInvalid,    "param_invalid"},
    {ErrorClass::ModelNotFound,   "model_not_found"},
    {ErrorClass::OutOfMemoryHard, "oom_hard"},
    {ErrorClass::GpuFault,        "gpu_fault"},
    {ErrorClass::Cancelled,       "cancelled"},
    {ErrorClass::Capacity,        "capacity"},
    {ErrorClass::WontFitForever,  "wont_fit_forever"},
}};
static_assert([] {
    for (std::size_t i = 0; i < kErrorClassWords.size(); ++i)
        if (static_cast<std::size_t>(kErrorClassWords[i].error_class) != i) return false;
    return static_cast<std::size_t>(ErrorClass::WontFitForever) + 1 == kErrorClassWords.size();
}(), "kErrorClassWords: one row per ErrorClass, in enum order");

// (a value outside the enum, from a cast or a corrupted field, reads as "unknown", never out of bounds)
constexpr std::string_view to_wire(ErrorClass error_class) {
    const auto index = static_cast<std::size_t>(error_class);
    return kErrorClassWords[index < kErrorClassWords.size() ? index : 0].word;
}

// ── Refusal codes ───────────────────────────────────────────────────────────
// The `code` of a claim_error, a submit_error and an `error` frame: why the burrow did not take a frame's work
// (plan DESIGN 9.2 §2). The words are the ones the bot has always been sent.
enum class RefusalCode : std::uint8_t {
    BadParams,           // the request's own values cannot be run
    MissingPayload,      // a kind that needs a binary part came without one
    MissingPictures,     // a training dataset's pictures are not all here (the bot sends them, then claims again)
    ModelNotReady,       // a model, LoRA or part the job names is not ready on this burrow
    NoInitLora,          // the LoRA a training run continues from is not here
    UnknownKind,         // a kind the frame's path does not take
    WontFit,             // no room for it here now (capacity: another burrow, or here a moment later)
    WontFitForever,      // no card of this burrow can ever run it
    ColdModel,           // its checkpoint is not in host memory, and the claim said it may not wait for the read
    Superseded,          // a claim at or below the epoch accepted or fenced here
    Expired,             // the claim reached its reply_within_ms deadline before it was accepted
    UnexpectedBinary,    // a binary frame no announced submit or claim was waiting for
    PayloadSizeMismatch, // the binary part is not the size its frame announced
    BadJson,             // a text frame that is not JSON
    BadFrame,            // a JSON frame missing what its type needs
    SubmitInflight,      // a second submit or claim while one waits for its binary part
    UnknownCommand,      // a frame type this burrow does not know
};
struct RefusalCodeWord {
    RefusalCode      code;
    std::string_view word;
};
inline constexpr std::array<RefusalCodeWord, 17> kRefusalCodeWords{{
    {RefusalCode::BadParams,           "bad_params"},
    {RefusalCode::MissingPayload,      "missing_payload"},
    {RefusalCode::MissingPictures,     "missing_pictures"},
    {RefusalCode::ModelNotReady,       "model_not_ready"},
    {RefusalCode::NoInitLora,          "no_init_lora"},
    {RefusalCode::UnknownKind,         "unknown_kind"},
    {RefusalCode::WontFit,             "wont_fit"},
    {RefusalCode::WontFitForever,      "wont_fit_forever"},
    {RefusalCode::ColdModel,           "cold_model"},
    {RefusalCode::Superseded,          "superseded"},
    {RefusalCode::Expired,             "expired"},
    {RefusalCode::UnexpectedBinary,    "unexpected_binary"},
    {RefusalCode::PayloadSizeMismatch, "payload_size_mismatch"},
    {RefusalCode::BadJson,             "bad_json"},
    {RefusalCode::BadFrame,            "bad_frame"},
    {RefusalCode::SubmitInflight,      "submit_inflight"},
    {RefusalCode::UnknownCommand,      "unknown_command"},
}};
static_assert([] {
    for (std::size_t i = 0; i < kRefusalCodeWords.size(); ++i)
        if (static_cast<std::size_t>(kRefusalCodeWords[i].code) != i) return false;
    return static_cast<std::size_t>(RefusalCode::UnknownCommand) + 1 == kRefusalCodeWords.size();
}(), "kRefusalCodeWords: one row per RefusalCode, in enum order");
// (a value outside the enum reads as bad_params, never out of bounds)
constexpr std::string_view to_wire(RefusalCode code) {
    const auto index = static_cast<std::size_t>(code);
    return kRefusalCodeWords[index < kRefusalCodeWords.size() ? index : 0].word;
}
// A capacity refusal (the bot re-routes the job): the two wont_fit words.
constexpr bool capacity_refusal(RefusalCode code) {
    return code == RefusalCode::WontFit || code == RefusalCode::WontFitForever;
}

// ── Claim kinds ─────────────────────────────────────────────────────────────
// The work a claim, a submit_<kind> frame or a REST /jobs/<kind> asks for (plan DESIGN 9.2 §3): the bot's
// ClaimKind, and Tag, which a submit_tag or a REST tag asks for.
enum class ClaimKind : std::uint8_t { Generate, Img2Img, Upscale, BgRemove, Embed, Train, Tag };
struct ClaimKindWord {
    ClaimKind        kind;
    std::string_view word;
};
inline constexpr std::array<ClaimKindWord, 7> kClaimKindWords{{
    {ClaimKind::Generate, "generate"},
    {ClaimKind::Img2Img,  "img2img"},
    {ClaimKind::Upscale,  "upscale"},
    {ClaimKind::BgRemove, "bgremove"},
    {ClaimKind::Embed,    "embed"},
    {ClaimKind::Train,    "train"},
    {ClaimKind::Tag,      "tag"},
}};
static_assert([] {
    for (std::size_t i = 0; i < kClaimKindWords.size(); ++i)
        if (static_cast<std::size_t>(kClaimKindWords[i].kind) != i) return false;
    return static_cast<std::size_t>(ClaimKind::Tag) + 1 == kClaimKindWords.size();
}(), "kClaimKindWords: one row per ClaimKind, in enum order");
// (a value outside the enum reads as generate, never out of bounds)
constexpr std::string_view to_wire(ClaimKind kind) {
    const auto index = static_cast<std::size_t>(kind);
    return kClaimKindWords[index < kClaimKindWords.size() ? index : 0].word;
}
constexpr std::optional<ClaimKind> claim_kind_from_wire(std::string_view word) {
    for (const auto& row : kClaimKindWords)
        if (row.word == word) return row.kind;
    return std::nullopt;
}

// ── Hint states ─────────────────────────────────────────────────────────────
// A readiness hint's answer (the `ack` of a `hint` frame; a cold_model refusal's `state`) (plan DESIGN 9.2 §5).
// Warm, Loading, Queued: the read is there, running or behind others. HostFull, Failed: it cannot start here.
// UnknownModel, Unsupported: nothing here to make ready. BadArgs: the frame's own fault. Cancelled, Unknown:
// a cancel's answer (the hint was there / was not). (The design's NotReady is not written: no answer is it;
// a file on disk and not ready is UnknownModel.)
enum class HintState : std::uint8_t {
    Warm, Loading, Queued, HostFull, Failed, UnknownModel, Unsupported, BadArgs, Cancelled, Unknown
};
struct HintStateWord {
    HintState        state;
    std::string_view word;
};
inline constexpr std::array<HintStateWord, 10> kHintStateWords{{
    {HintState::Warm,         "warm"},
    {HintState::Loading,      "loading"},
    {HintState::Queued,       "queued"},
    {HintState::HostFull,     "host_full"},
    {HintState::Failed,       "failed"},
    {HintState::UnknownModel, "unknown_model"},
    {HintState::Unsupported,  "unsupported"},
    {HintState::BadArgs,      "bad_args"},
    {HintState::Cancelled,    "cancelled"},
    {HintState::Unknown,      "unknown"},
}};
static_assert([] {
    for (std::size_t i = 0; i < kHintStateWords.size(); ++i)
        if (static_cast<std::size_t>(kHintStateWords[i].state) != i) return false;
    return static_cast<std::size_t>(HintState::Unknown) + 1 == kHintStateWords.size();
}(), "kHintStateWords: one row per HintState, in enum order");
// (a value outside the enum reads as unknown, never out of bounds)
constexpr std::string_view to_wire(HintState state) {
    const auto index = static_cast<std::size_t>(state);
    return kHintStateWords[index < kHintStateWords.size() ? index : kHintStateWords.size() - 1].word;
}

// ── Advertised job kinds ────────────────────────────────────────────────────
// The kinds of work a burrow says it runs (its `job_kinds`). Not JobKind
// (job.hpp: what a claim's `kind` is parsed into), SchedulingClass or
// TrafficKind, which are other things with other members.
enum class AdvertisedJobKind {
    Generate,
    GenerateHires,
    Edit,
    Tag,
    Upscale,
    BgRemove,
    Video,
    Embed,
    TextEmbed,
};

// THE list, in the order `job_kinds` is written in.
inline constexpr std::array<AdvertisedJobKind, 9> kAdvertisedJobKinds{
    AdvertisedJobKind::Generate, AdvertisedJobKind::GenerateHires, AdvertisedJobKind::Edit,
    AdvertisedJobKind::Tag,      AdvertisedJobKind::Upscale,       AdvertisedJobKind::BgRemove,
    AdvertisedJobKind::Video,    AdvertisedJobKind::Embed,         AdvertisedJobKind::TextEmbed};

constexpr std::string_view to_wire(AdvertisedJobKind kind) {
    switch (kind) {
        case AdvertisedJobKind::Generate:      return "generate";
        case AdvertisedJobKind::GenerateHires: return "generate_hires";
        case AdvertisedJobKind::Edit:          return "edit";
        case AdvertisedJobKind::Tag:           return "tag";
        case AdvertisedJobKind::Upscale:       return "upscale";
        case AdvertisedJobKind::BgRemove:      return "bgremove";
        case AdvertisedJobKind::Video:         return "video";
        case AdvertisedJobKind::Embed:         return "embed";
        case AdvertisedJobKind::TextEmbed:     return "text_embed";
    }
    return "";
}

// ── Capabilities and lanes ──────────────────────────────────────────────────
// What a capability is for. The first three belong to a family (a family's
// pictures or videos, its hires pass, training on it); the rest are
// capabilities and lanes that belong to none.
enum class CapabilityUse {
    Generate,
    Hires,
    Train,
    Upscale,
    Tag,
    Tags,        // the old plural of Tag, still sent as a word of its own
    BgRemove,
    Embed,
    TextEmbed,
    TrainMask,
    MainLane,
    CpuBake,
    CpuLoad,
};

// A capability of a card, and the lane its slots are counted in: a family and
// what it is used for ("sdxl_hires" is SDXL, Hires), or a use that belongs to
// no family ("upscale").
struct Capability {
    ModelFamily   family = ModelFamily::Unknown;
    CapabilityUse use    = CapabilityUse::Generate;

    // A family's own capability: its pictures, or its videos.
    static constexpr Capability of(ModelFamily f) { return {f, CapabilityUse::Generate}; }
    // A family's hires pass.
    static constexpr Capability hires_of(ModelFamily f) { return {f, CapabilityUse::Hires}; }
    // Training a LoRA on a family.
    static constexpr Capability train_of(ModelFamily f) { return {f, CapabilityUse::Train}; }

    friend constexpr bool operator==(const Capability& a, const Capability& b) {
        return a.family == b.family && a.use == b.use;
    }
};

inline constexpr Capability kCapUpscale{ModelFamily::Unknown, CapabilityUse::Upscale};
inline constexpr Capability kCapTag{ModelFamily::Unknown, CapabilityUse::Tag};
inline constexpr Capability kCapTags{ModelFamily::Unknown, CapabilityUse::Tags};
inline constexpr Capability kCapBgRemove{ModelFamily::Unknown, CapabilityUse::BgRemove};
inline constexpr Capability kCapEmbed{ModelFamily::Unknown, CapabilityUse::Embed};
inline constexpr Capability kCapTextEmbed{ModelFamily::Unknown, CapabilityUse::TextEmbed};
inline constexpr Capability kCapTrainMask{ModelFamily::Unknown, CapabilityUse::TrainMask};
inline constexpr Capability kLaneMain{ModelFamily::Unknown, CapabilityUse::MainLane};
inline constexpr Capability kLaneCpuBake{ModelFamily::Unknown, CapabilityUse::CpuBake};
inline constexpr Capability kLaneCpuLoad{ModelFamily::Unknown, CapabilityUse::CpuLoad};

// One row of THE table of the capabilities and lanes there are. The shape of
// the struct alone would allow more ("ltx_hires", "sd15_train"), which nothing
// has.
struct CapabilityWord {
    Capability       capability;
    std::string_view word;
    // A capability a card can have and a configuration file can name
    // (known_capabilities()); false for a word that is only a lane.
    bool             of_card;
};

inline constexpr std::array<CapabilityWord, 26> kCapabilityWords{{
    {Capability::of(ModelFamily::SDXL),         "sdxl",         true},
    {Capability::hires_of(ModelFamily::SDXL),   "sdxl_hires",   true},
    {Capability::train_of(ModelFamily::SDXL),   "sdxl_train",   true},
    {Capability::of(ModelFamily::SD15),         "sd15",         true},
    {Capability::hires_of(ModelFamily::SD15),   "sd15_hires",   true},
    {Capability::of(ModelFamily::ZImage),       "zimage",       true},
    {Capability::hires_of(ModelFamily::ZImage), "zimage_hires", true},
    {Capability::of(ModelFamily::Flux2),        "flux2",        true},
    {Capability::hires_of(ModelFamily::Flux2),  "flux2_hires",  true},
    {Capability::of(ModelFamily::Anima),        "anima",        true},
    {Capability::hires_of(ModelFamily::Anima),  "anima_hires",  true},
    {Capability::train_of(ModelFamily::Anima),  "anima_train",  true},
    {Capability::of(ModelFamily::Moss),         "moss",         true},
    {Capability::hires_of(ModelFamily::Moss),   "moss_hires",   true},
    {Capability::of(ModelFamily::LTX),          "ltx",          true},
    {Capability::of(ModelFamily::MinimaxH3),    "h3",           true},
    {kCapUpscale,                               "upscale",      true},
    {kCapTag,                                   "tag",          true},
    {kCapTags,                                  "tags",         true},
    {kCapBgRemove,                              "bgremove",     true},
    {kCapEmbed,                                 "embed",        true},
    // (derived from the two training capabilities, never allowed by name;
    // a card capability so that a card can be denied masked training alone)
    {kCapTrainMask,                             "train_mask",   true},
    {kCapTextEmbed,                             "text_embed",   false},
    {kLaneMain,                                 "main_lane",    false},
    {kLaneCpuBake,                              "cpu_bake",     false},
    {kLaneCpuLoad,                              "cpu_load",     false},
}};

// The capability's word, as it is written to the wire, to a log and in the
// configuration file. Empty for a value that is none of the capabilities there
// are (never the case for one made from the table or parsed from a word).
constexpr std::string_view to_wire(Capability capability) {
    for (const auto& row : kCapabilityWords)
        if (row.capability == capability) return row.word;
    return {};
}

// The capability or lane a word names; none for any other word. Exact, as the
// configuration file's words always were: "SDXL" names nothing.
constexpr std::optional<Capability> capability_from_wire(std::string_view word) {
    for (const auto& row : kCapabilityWords)
        if (row.word == word) return row.capability;
    return std::nullopt;
}

// Ordered by WORD, so that a set of capabilities is written in the order the
// set of strings it replaces was.
// (Two values with the same word are the same value, but for values that are
// none of the capabilities there are, which all have no word: those are told
// apart by their parts, so that the order agrees with ==.)
// Compared by each value's place among the table's words, worked out once at
// compile time and looked up by (family, use): never by the words themselves,
// and with no scan (these sets are searched on the placement paths).
inline constexpr std::size_t kFamilyCount = static_cast<std::size_t>(ModelFamily::Mochi) + 1;
inline constexpr std::size_t kCapabilityUseCount = static_cast<std::size_t>(CapabilityUse::CpuLoad) + 1;

inline constexpr auto kCapabilityRank = [] {
    std::array<std::array<signed char, kCapabilityUseCount>, kFamilyCount> rank{};
    for (auto& family : rank)
        for (auto& use : family) use = -1;   // none of the capabilities there are: no word, sorts first
    for (std::size_t i = 0; i < kCapabilityWords.size(); ++i) {
        signed char before = 0;
        for (std::size_t k = 0; k < kCapabilityWords.size(); ++k)
            if (kCapabilityWords[k].word < kCapabilityWords[i].word) ++before;
        const Capability& capability = kCapabilityWords[i].capability;
        rank[static_cast<std::size_t>(capability.family)][static_cast<std::size_t>(capability.use)] = before;
    }
    return rank;
}();

constexpr int capability_rank(const Capability& capability) {
    const auto family = static_cast<std::size_t>(capability.family);
    const auto use = static_cast<std::size_t>(capability.use);
    return family < kFamilyCount && use < kCapabilityUseCount ? kCapabilityRank[family][use] : -1;
}

constexpr bool operator<(const Capability& a, const Capability& b) {
    const int ra = capability_rank(a), rb = capability_rank(b);
    if (ra != rb) return ra < rb;
    if (a.family != b.family) return a.family < b.family;
    return a.use < b.use;
}

// A family's own capabilities, in the table's order: its generation and its
// hires pass (not its training, which is a card's and not a job family's).
// THE list FamilyTraits::capabilities is filled from.
inline std::vector<Capability> family_capabilities(ModelFamily family) {
    std::vector<Capability> out;
    for (const auto& row : kCapabilityWords)
        if (row.capability.family == family &&
            (row.capability.use == CapabilityUse::Generate || row.capability.use == CapabilityUse::Hires))
            out.push_back(row.capability);
    return out;
}

// Whether the family has a hires capability of its own.
constexpr bool family_has_hires(ModelFamily family) {
    for (const auto& row : kCapabilityWords)
        if (row.capability == Capability::hires_of(family)) return true;
    return false;
}

using CapabilitySet = std::set<Capability>;

// The training capabilities there are (a family's "<word>_train"), from the table.
inline CapabilitySet training_capabilities() {
    CapabilitySet out;
    for (const auto& row : kCapabilityWords)
        if (row.capability.use == CapabilityUse::Train) out.insert(row.capability);
    return out;
}

// The capability's word as a string of its own: a JSON key, a map key, a part
// of a message.
inline std::string wire_key(Capability capability) { return std::string(to_wire(capability)); }

// The words of a set, in its order, joined: for a log line or an error text.
inline std::string to_wire_list(const CapabilitySet& capabilities, std::string_view separator = ",") {
    std::string out;
    for (const auto& capability : capabilities) {
        if (!out.empty()) out += separator;
        out += to_wire(capability);
    }
    return out;
}

// ── Model groups ────────────────────────────────────────────────────────────
// What part of a family's models a group lists (its checkpoints, or all its
// component files), or a group that belongs to no family.
enum class ModelGroupPart {
    Checkpoints,
    Components,
    Loras,
    Embedders,
    TextEmbedders,
    Upscalers,
    Taggers,
    BgRemovers,
    StandaloneVaes,
};

// A group a burrow lists its models under, and a card's model gates can name:
// "ltx_checkpoints" is LTX, Checkpoints.
struct ModelGroup {
    ModelFamily    family = ModelFamily::Unknown;
    ModelGroupPart part   = ModelGroupPart::Loras;

    // The group of a family's checkpoints: the models a job of the family is
    // given by name.
    static constexpr ModelGroup checkpoints_of(ModelFamily f) { return {f, ModelGroupPart::Checkpoints}; }
    // The group of all a family's component files.
    static constexpr ModelGroup components_of(ModelFamily f) { return {f, ModelGroupPart::Components}; }

    friend constexpr bool operator==(const ModelGroup& a, const ModelGroup& b) {
        return a.family == b.family && a.part == b.part;
    }
};

inline constexpr ModelGroup kGroupLoras{ModelFamily::Unknown, ModelGroupPart::Loras};
inline constexpr ModelGroup kGroupEmbedders{ModelFamily::Unknown, ModelGroupPart::Embedders};
inline constexpr ModelGroup kGroupTextEmbedders{ModelFamily::Unknown, ModelGroupPart::TextEmbedders};
inline constexpr ModelGroup kGroupUpscalers{ModelFamily::Unknown, ModelGroupPart::Upscalers};
inline constexpr ModelGroup kGroupTaggers{ModelFamily::Unknown, ModelGroupPart::Taggers};
inline constexpr ModelGroup kGroupBgRemovers{ModelFamily::Unknown, ModelGroupPart::BgRemovers};
inline constexpr ModelGroup kGroupStandaloneVaes{ModelFamily::Unknown, ModelGroupPart::StandaloneVaes};

// The group a word names; none for any other word (a model's own name, in a
// card's model gates).
inline std::optional<ModelGroup> model_group_from_wire(std::string_view word) {
    if (word == "loras")           return kGroupLoras;
    if (word == "embedders")       return kGroupEmbedders;
    if (word == "text_embedders")  return kGroupTextEmbedders;
    if (word == "upscalers")       return kGroupUpscalers;
    if (word == "taggers")         return kGroupTaggers;
    if (word == "bgremovers")      return kGroupBgRemovers;
    if (word == "standalone_vaes") return kGroupStandaloneVaes;
    for (auto [suffix, part] : {std::pair<std::string_view, ModelGroupPart>{"_checkpoints", ModelGroupPart::Checkpoints},
                                std::pair<std::string_view, ModelGroupPart>{"_components", ModelGroupPart::Components}}) {
        if (word.size() > suffix.size() && word.substr(word.size() - suffix.size()) == suffix) {
            // (only a family this daemon runs has groups: "flux1_checkpoints" names none)
            const ModelFamily family = family_from_string(word.substr(0, word.size() - suffix.size()));
            if (family_has_pipeline(family)) return ModelGroup{family, part};
        }
    }
    return std::nullopt;
}

// Ordered by WORD, as the map of strings it replaces was, without building
// the words: a group's word is a stem (a family's word, or the group's own)
// and, for a family's group, a suffix.
constexpr std::pair<std::string_view, std::string_view> wire_parts(ModelGroup group) {
    switch (group.part) {
        case ModelGroupPart::Checkpoints:    return {family_to_string(group.family), "_checkpoints"};
        case ModelGroupPart::Components:     return {family_to_string(group.family), "_components"};
        case ModelGroupPart::Loras:          return {"loras", {}};
        case ModelGroupPart::Embedders:      return {"embedders", {}};
        case ModelGroupPart::TextEmbedders:  return {"text_embedders", {}};
        case ModelGroupPart::Upscalers:      return {"upscalers", {}};
        case ModelGroupPart::Taggers:        return {"taggers", {}};
        case ModelGroupPart::BgRemovers:     return {"bgremovers", {}};
        case ModelGroupPart::StandaloneVaes: return {"standalone_vaes", {}};
    }
    return {};
}

constexpr bool operator<(const ModelGroup& a, const ModelGroup& b) {
    const auto [a1, a2] = wire_parts(a);
    const auto [b1, b2] = wire_parts(b);
    const auto at = [](std::string_view first, std::string_view second, std::size_t i) {
        return i < first.size() ? first[i] : second[i - first.size()];
    };
    const std::size_t na = a1.size() + a2.size(), nb = b1.size() + b2.size();
    for (std::size_t i = 0; i < na && i < nb; ++i) {
        const char ca = at(a1, a2, i), cb = at(b1, b2, i);
        if (ca != cb) return static_cast<unsigned char>(ca) < static_cast<unsigned char>(cb);
    }
    return na < nb;
}

// The group's word.
inline std::string to_wire(ModelGroup group) {
    const auto [stem, suffix] = wire_parts(group);
    return std::string(stem) + std::string(suffix);
}

// A burrow's models, by the group it lists them under.
using ModelGroups = std::map<ModelGroup, std::set<std::string>>;

}  // namespace foxburrow
