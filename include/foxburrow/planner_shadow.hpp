// planner_shadow.hpp — P2 shadow admission. See planner_shadow.cpp.

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>

namespace foxburrow {

class Gpu;

// Called at the per-stage reserve point with the stage's declared working
// set. Runs the ReservationBook's admission arithmetic in shadow and logs
// where it diverges from the live path's answer. Never gates anything.
// Returns the shadow reservation id (0 = none); the caller attaches it to
// the stage's TenancyPins so the grant lives exactly as long as the stage —
// which is what makes the would-queue signal real under concurrency.
struct ShadowVerdict {
    std::uint64_t id = 0;          // shadow reservation (0 = none minted)
    std::size_t   working_set = 0; // max(declared, measured p95) — what the
                                   // caller should ACTUALLY make room for
};

// `pixels` is the stage's output resolution (width*height), used to pick the
// geometry-specific profile bucket — a 1024² decode and a 2048² decode have
// wildly different measured peaks. 0 = unknown, falls back to the worst bucket.
ShadowVerdict planner_shadow_observe(int device, const char* family,
                                     const char* stage, std::size_t need_bytes,
                                     Gpu& card, std::size_t pixels = 0);

// The advertisement's measured term (D14): the largest pixel bucket at which
// the fleet's profiles say a `family` job fits `budget_bytes` — see
// ProfileStore::max_feasible_pixels. Served from the same 60 s-cached store
// the shadow admissions read. 0 = nothing measured fits (formula governs).
std::size_t planner_measured_feasible_pixels(const char* family,
                                             std::size_t budget_bytes);

// Release a shadow reservation (stage over). Safe on 0 / unknown ids.
// In authority mode this also pumps the queue and wakes granted waiters.
void planner_shadow_release(int device, std::uint64_t id);

// The largest single GRANTED/ACTIVE reservation currently held on `device`:
// its bytes and the family prefix of its tag ("ltx/dit_sample" → "ltx").
// {0, ""} when nothing is granted. The placement gate reads this to keep
// other-family stages off a card a big grant is squeezing (§5.2 priority-
// at-admission in miniature; runs 167-170's dead jobs were all non-video
// stages placed onto the card a video-class grant held).
std::pair<std::size_t, std::string> planner_largest_grant(int device);

// [defaults] fb_planner = authority: queued admissions WAIT (bounded) for a
// grant before their stage runs. Default off (shadow only).
void planner_set_authority(bool on);

}  // namespace foxburrow
