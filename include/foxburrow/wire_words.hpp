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

// ── THE WORD TABLE ──────────────────────────────────────────────────────────
// One row per value of an enum the engine and the bot say to each other: its value and its word (plan DESIGN 9.2
// §7). Every vocabulary that is only a word per value is one of these, read by the three functions below; a
// vocabulary whose rows carry more (kCapabilityWords, failure.hpp's kErrorReasons) keeps its own row type.
template <class E>
struct WireWord {
    E                value;
    std::string_view word;
};
// Each value once and each word once: checked by a static_assert beside every table, so a row written twice is
// a build failure. (A dense enum's table also checks words_in_enum_order, so a value without a row is one too.)
template <class E, std::size_t N>
consteval bool words_unique(const std::array<WireWord<E>, N>& table) {
    for (std::size_t i = 0; i < N; ++i)
        for (std::size_t k = i + 1; k < N; ++k)
            if (table[i].value == table[k].value || table[i].word == table[k].word) return false;
    return true;
}
// Row i is the value i, and the table ends at `last`: every value of a dense enum has its row.
template <class E, std::size_t N>
consteval bool words_in_enum_order(const std::array<WireWord<E>, N>& table, E last) {
    for (std::size_t i = 0; i < N; ++i)
        if (static_cast<std::size_t>(table[i].value) != i) return false;
    return static_cast<std::size_t>(last) + 1 == N && words_unique(table);
}
// The value's word; "unknown" for a value no row has (from a cast or a corrupted field, never one made here).
template <class E, std::size_t N>
constexpr std::string_view word_of(const std::array<WireWord<E>, N>& table, E value) {
    for (const auto& row : table)
        if (row.value == value) return row.word;
    return "unknown";
}
// The value a word names; none for any other word (the caller says what an unknown word means).
template <class E, std::size_t N>
constexpr std::optional<E> value_of(const std::array<WireWord<E>, N>& table, std::string_view word) {
    for (const auto& row : table)
        if (row.word == word) return row.value;
    return std::nullopt;
}
// The table's words in its order, for a welcome's `vocabularies` list.
template <class E, std::size_t N>
std::vector<std::string> words_of(const std::array<WireWord<E>, N>& table) {
    std::vector<std::string> words;
    words.reserve(N);
    for (const auto& row : table) words.emplace_back(row.word);
    return words;
}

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

// In enum order: the welcome's error_classes list is written from it.
inline constexpr std::array<WireWord<ErrorClass>, 9> kErrorClassWords{{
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
static_assert(words_in_enum_order(kErrorClassWords, ErrorClass::WontFitForever));
constexpr std::string_view to_wire(ErrorClass error_class) { return word_of(kErrorClassWords, error_class); }

// ── Protocol version ────────────────────────────────────────────────────────
// Bumped on any incompatible wire change: a hello naming another version is answered protocol_ok false (the
// field is optional; the bot sends none, and an absent one passes).
inline constexpr int kWireProtocolVersion = 1;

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
inline constexpr std::array<WireWord<RefusalCode>, 17> kRefusalCodeWords{{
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
static_assert(words_in_enum_order(kRefusalCodeWords, RefusalCode::UnknownCommand));
constexpr std::string_view to_wire(RefusalCode code) { return word_of(kRefusalCodeWords, code); }
// A capacity refusal (the bot re-routes the job): the two wont_fit words.
constexpr bool capacity_refusal(RefusalCode code) {
    return code == RefusalCode::WontFit || code == RefusalCode::WontFitForever;
}

// ── Claim kinds ─────────────────────────────────────────────────────────────
// The work a claim, a submit_<kind> frame or a REST /jobs/<kind> asks for (plan DESIGN 9.2 §3): the bot's
// ClaimKind, and Tag, which a submit_tag or a REST tag asks for.
enum class ClaimKind : std::uint8_t { Generate, Img2Img, Upscale, BgRemove, Embed, Train, Tag };
inline constexpr std::array<WireWord<ClaimKind>, 7> kClaimKindWords{{
    {ClaimKind::Generate, "generate"},
    {ClaimKind::Img2Img,  "img2img"},
    {ClaimKind::Upscale,  "upscale"},
    {ClaimKind::BgRemove, "bgremove"},
    {ClaimKind::Embed,    "embed"},
    {ClaimKind::Train,    "train"},
    {ClaimKind::Tag,      "tag"},
}};
static_assert(words_in_enum_order(kClaimKindWords, ClaimKind::Tag));
constexpr std::string_view to_wire(ClaimKind kind) { return word_of(kClaimKindWords, kind); }
constexpr std::optional<ClaimKind> claim_kind_from_wire(std::string_view word) {
    return value_of(kClaimKindWords, word);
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
inline constexpr std::array<WireWord<HintState>, 10> kHintStateWords{{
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
static_assert(words_in_enum_order(kHintStateWords, HintState::Unknown));
constexpr std::string_view to_wire(HintState state) { return word_of(kHintStateWords, state); }

// ── GPU health ──────────────────────────────────────────────────────────────
// A card's health as /status, status_update and the welcome's gpus[] say it (plan DESIGN 9.2 §5).
enum class GpuHealth : std::uint8_t { Healthy, Quarantined };
inline constexpr std::array<WireWord<GpuHealth>, 2> kGpuHealthWords{{
    {GpuHealth::Healthy,     "healthy"},
    {GpuHealth::Quarantined, "quarantined"},
}};
static_assert(words_in_enum_order(kGpuHealthWords, GpuHealth::Quarantined));
constexpr std::string_view to_wire(GpuHealth health) { return word_of(kGpuHealthWords, health); }

// ── Burrow features ─────────────────────────────────────────────────────────
// The additive frames and fields a burrow speaks, as its welcome's `features` says them (plan DESIGN 9.2 §5);
// a bot gates each behaviour on its feature. ResultRestV1 is also a bot's own, in its hello. HostFull is the
// hint ack's state (no claim is refused host_full since 2026-09-03); it stays because a fielded bot may gate on it.
enum class BurrowFeature : std::uint8_t {
    CacheMap, HostFull, HostCache, Readiness, ResultRestV1, EpochCancelV1, LoraSha256, ClaimAttemptsV1,
    LoraPrivate, EmbeddingsSha256, TrainPictures, KeptResults, ErrorReasonV1, Hint, ColdModel
};
inline constexpr std::array<WireWord<BurrowFeature>, 15> kBurrowFeatureWords{{
    {BurrowFeature::CacheMap,         "cache_map"},
    {BurrowFeature::HostFull,         "host_full"},
    {BurrowFeature::HostCache,        "host_cache"},
    {BurrowFeature::Readiness,        "readiness"},
    {BurrowFeature::ResultRestV1,     "result_rest_v1"},
    {BurrowFeature::EpochCancelV1,    "epoch_cancel_v1"},
    {BurrowFeature::LoraSha256,       "lora_sha256"},
    {BurrowFeature::ClaimAttemptsV1,  "claim_attempts_v1"},
    {BurrowFeature::LoraPrivate,      "lora_private"},
    {BurrowFeature::EmbeddingsSha256, "embeddings_sha256"},
    {BurrowFeature::TrainPictures,    "train_pictures"},
    {BurrowFeature::KeptResults,      "kept_results"},
    {BurrowFeature::ErrorReasonV1,    "error_reason_v1"},
    {BurrowFeature::Hint,             "hint"},
    {BurrowFeature::ColdModel,        "cold_model"},
}};
static_assert(words_in_enum_order(kBurrowFeatureWords, BurrowFeature::ColdModel));
constexpr std::string_view to_wire(BurrowFeature feature) { return word_of(kBurrowFeatureWords, feature); }

// ── Parallel limits ─────────────────────────────────────────────────────────
// A key of a card's `max_parallel` (the INI's words, parsed once in parse_max_parallel; plan DESIGN 9.2 §3): a
// family's own jobs, every video job (the group), the number of image families at once, or a kind of work of no
// family. The INI is unchanged: `max_parallel = sdxl:3, ltx:1, video:1, image_families:1`.
enum class ParallelGroup : std::uint8_t { Family, Video, ImageFamilies, Upscale, Bgremove, Tag, Embed, Train };
inline constexpr std::array<WireWord<ParallelGroup>, 7> kParallelGroupWords{{
    {ParallelGroup::Video,         "video"},
    {ParallelGroup::ImageFamilies, "image_families"},
    {ParallelGroup::Upscale,       "upscale"},
    {ParallelGroup::Bgremove,      "bgremove"},
    {ParallelGroup::Tag,           "tag"},
    {ParallelGroup::Embed,         "embed"},
    {ParallelGroup::Train,         "train"},
}};
static_assert(words_unique(kParallelGroupWords));   // (Family's word is the family's)
struct ParallelKey {
    ParallelGroup group  = ParallelGroup::Family;
    ModelFamily   family = ModelFamily::Unknown;   // Family only
    friend constexpr auto operator<=>(const ParallelKey&, const ParallelKey&) = default;
    static constexpr ParallelKey of(ModelFamily f) { return {ParallelGroup::Family, f}; }
    static constexpr ParallelKey group_of(ParallelGroup g) { return {g, ModelFamily::Unknown}; }
};
// The key's INI word.
constexpr std::string_view to_wire(ParallelKey key) {
    return key.group == ParallelGroup::Family ? family_to_string(key.family) : word_of(kParallelGroupWords, key.group);
}
// The key an INI word names: a family's word, or a group's ("tags" is "tag", as it always was read); none for a
// word that names neither (parse_max_parallel refuses it).
constexpr std::optional<ParallelKey> parallel_key_from_wire(std::string_view word) {
    if (word == "tags") word = "tag";
    if (const auto group = value_of(kParallelGroupWords, word)) return ParallelKey::group_of(*group);
    // (a family this daemon runs: a LoRA architecture's name caps nothing)
    if (const auto family = family_from_string(word); family_has_pipeline(family)) return ParallelKey::of(family);
    return std::nullopt;
}
using ParallelLimits = std::map<ParallelKey, int>;

// ── Frame types ─────────────────────────────────────────────────────────────
// The type of a text frame a client sends a burrow's socket (plan DESIGN 9.2 §5): the receive chain switches
// over it, and an ack's or error's `of` is written from it. A pushed submit's type is "submit_<kind>": Submit,
// its kind a ClaimKind (parse_frame_type).
enum class FrameType : std::uint8_t {
    Ping, Hello, Subscribe, Unsubscribe, Cancel, AckTerminals, RenameLora, FetchInventory, Lookahead, Demand,
    CacheMap, Hint, ResultAck, TrainPause, TrainPicturesCheck, TrainPicture, Claim, Submit
};
inline constexpr std::array<WireWord<FrameType>, 18> kFrameTypeWords{{
    {FrameType::Ping,               "ping"},
    {FrameType::Hello,              "hello"},
    {FrameType::Subscribe,          "subscribe"},
    {FrameType::Unsubscribe,        "unsubscribe"},
    {FrameType::Cancel,             "cancel"},
    {FrameType::AckTerminals,       "ack_terminals"},
    {FrameType::RenameLora,         "rename_lora"},
    {FrameType::FetchInventory,     "fetch_inventory"},
    {FrameType::Lookahead,          "lookahead"},
    {FrameType::Demand,             "demand"},
    {FrameType::CacheMap,           "cache_map"},
    {FrameType::Hint,               "hint"},
    {FrameType::ResultAck,          "result_ack"},
    {FrameType::TrainPause,         "train_pause"},
    {FrameType::TrainPicturesCheck, "train_pictures_check"},
    {FrameType::TrainPicture,       "train_picture"},
    {FrameType::Claim,              "claim"},
    {FrameType::Submit,             "submit"},   // (on the wire only as "submit_<kind>")
}};
static_assert(words_in_enum_order(kFrameTypeWords, FrameType::Submit));
constexpr std::string_view to_wire(FrameType type) { return word_of(kFrameTypeWords, type); }
// A frame's type word read: its type (none for a word naming no type, or a bare "submit"), and for Submit the
// word after "submit_" (the kind, which the caller parses: an unknown kind is answered as such, not as an
// unknown type).
struct ParsedFrameType {
    std::optional<FrameType> type;
    std::string_view         kind_word;
};
constexpr ParsedFrameType parse_frame_type(std::string_view word) {
    constexpr std::string_view kSubmit = "submit_";
    if (word.substr(0, kSubmit.size()) == kSubmit) return {FrameType::Submit, word.substr(kSubmit.size())};
    const auto type = value_of(kFrameTypeWords, word);
    if (type == FrameType::Submit) return {};
    return {type, {}};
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
inline constexpr std::size_t kFamilyCount = static_cast<std::size_t>(kLastModelFamily) + 1;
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
