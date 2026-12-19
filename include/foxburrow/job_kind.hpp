#pragma once

// A job's kind and its words, and the class of work a card's policy counts a job under (plan DESIGN 9.2 §3). Its
// own header so that the card (gpu.hpp), which job.hpp includes, can name them.

#include "foxburrow/model_family.hpp"
#include "foxburrow/wire_words.hpp"

#include <array>
#include <cstdint>
#include <optional>
#include <string_view>

namespace foxburrow {

// Top-level kind. Atomic kinds map 1:1 to a concrete Job subclass;
// composite kinds (Generate) carry a family that maps to a StageDecomposer.
enum class JobKind : std::uint8_t {
    Unknown        = 0,
    Generate       = 10,    // composite (decompose to Stage DAG)
    Upscale        = 20,    // atomic
    Tag            = 21,    // atomic
    Bgremove       = 22,    // atomic
    Embed          = 23,    // atomic: an image's vision encoding for the LLM (LLM_DESIGN §6.1)
    Train          = 30,    // composite (LoRA training; see train_job.hpp)
};

// The words of a job's kind, as GET /jobs and job_event write them and the ?kind= filter reads them.
// JobKind::Unknown has no word ("unknown" by word_of).
inline constexpr std::array<WireWord<JobKind>, 6> kJobKindWords{{
    {JobKind::Generate, "generate"},
    {JobKind::Upscale,  "upscale"},
    {JobKind::Tag,      "tag"},
    {JobKind::Bgremove, "bgremove"},
    {JobKind::Embed,    "embed"},
    {JobKind::Train,    "train"},
}};
static_assert(words_unique(kJobKindWords));   // (JobKind is not dense)
constexpr std::string_view to_wire(JobKind kind) { return word_of(kJobKindWords, kind); }
constexpr std::optional<JobKind> job_kind_from_wire(std::string_view word) { return value_of(kJobKindWords, word); }

// THE CLASS A CARD'S POLICY COUNTS A JOB UNDER: its kind, and for generation its family (the job's, not the
// stage's: a VAE or upscale stage of an image job carries its job's caps and its image/video exclusion). Every
// other kind is of no family, whatever model it runs: a training run is its own whole-card class.
struct WorkClass {
    JobKind     kind   = JobKind::Unknown;
    ModelFamily family = ModelFamily::Unknown;
    friend constexpr bool operator==(const WorkClass&, const WorkClass&) = default;
};

// The max_parallel key a class counts under by itself (a video family's jobs count under the video group too:
// counts_under).
constexpr ParallelKey parallel_key_of(WorkClass work) {
    switch (work.kind) {
        case JobKind::Upscale:  return ParallelKey::group_of(ParallelGroup::Upscale);
        case JobKind::Bgremove: return ParallelKey::group_of(ParallelGroup::Bgremove);
        case JobKind::Tag:      return ParallelKey::group_of(ParallelGroup::Tag);
        case JobKind::Embed:    return ParallelKey::group_of(ParallelGroup::Embed);
        case JobKind::Train:    return ParallelKey::group_of(ParallelGroup::Train);
        case JobKind::Unknown:
        case JobKind::Generate: return ParallelKey::of(work.family);
    }
    return ParallelKey::of(work.family);
}

// Whether a job of this class is one `key` counts: its own key, or the video group for a video family.
// (image_families counts families, not jobs: it is never asked here.)
constexpr bool counts_under(WorkClass work, ParallelKey key) {
    if (key.group == ParallelGroup::Video)
        return parallel_key_of(work).group == ParallelGroup::Family && family_is_video(work.family);
    return parallel_key_of(work) == key;
}

// The class of a job's words for logs: the key's word ("sdxl", "train", "upscale").
constexpr std::string_view to_wire(WorkClass work) { return to_wire(parallel_key_of(work)); }

}  // namespace foxburrow
