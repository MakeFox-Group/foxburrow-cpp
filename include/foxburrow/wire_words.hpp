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
#include <compare>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <string_view>

#include "foxburrow/model_family.hpp"

namespace foxburrow {

// A family's word (family_to_string), under the name every other word here is
// written by.
constexpr std::string_view to_wire(ModelFamily family) { return family_to_string(family); }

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

    // Whether this is a family's capability (its own, its hires pass or its
    // training).
    constexpr bool of_family() const {
        return use == CapabilityUse::Generate || use == CapabilityUse::Hires
            || use == CapabilityUse::Train;
    }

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
constexpr bool operator<(const Capability& a, const Capability& b) {
    return to_wire(a) < to_wire(b);
}

using CapabilitySet = std::set<Capability>;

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

    constexpr bool of_family() const {
        return part == ModelGroupPart::Checkpoints || part == ModelGroupPart::Components;
    }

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

// The group's word. A family's group is the family's word and a suffix.
inline std::string to_wire(ModelGroup group) {
    switch (group.part) {
        case ModelGroupPart::Checkpoints:    return std::string(family_to_string(group.family)) + "_checkpoints";
        case ModelGroupPart::Components:     return std::string(family_to_string(group.family)) + "_components";
        case ModelGroupPart::Loras:          return "loras";
        case ModelGroupPart::Embedders:      return "embedders";
        case ModelGroupPart::TextEmbedders:  return "text_embedders";
        case ModelGroupPart::Upscalers:      return "upscalers";
        case ModelGroupPart::Taggers:        return "taggers";
        case ModelGroupPart::BgRemovers:     return "bgremovers";
        case ModelGroupPart::StandaloneVaes: return "standalone_vaes";
    }
    return {};
}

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
            const ModelFamily family = family_from_string(word.substr(0, word.size() - suffix.size()));
            if (family != ModelFamily::Unknown) return ModelGroup{family, part};
        }
    }
    return std::nullopt;
}

// Ordered by WORD, as the map of strings it replaces was.
inline bool operator<(const ModelGroup& a, const ModelGroup& b) {
    return to_wire(a) < to_wire(b);
}

// A burrow's models, by the group it lists them under.
using ModelGroups = std::map<ModelGroup, std::set<std::string>>;

}  // namespace foxburrow
