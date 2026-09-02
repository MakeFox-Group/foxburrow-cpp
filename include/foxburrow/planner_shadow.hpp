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
// allow_wait=false: mint the shadow reservation (the arithmetic must still
// see the ask) but NEVER block on the authority gate. This is for the
// SECOND observe a stage makes (component-load room inside a stage whose
// reserve_stage_run grant is already held): gating it queues a stage
// behind a book its own first grant helped fill — under real prod hires
// traffic every stage paid the full 120 s timeout and the burrow read as
// locked up (run210, 2026-08-11).
ShadowVerdict planner_shadow_observe(int device, const char* family,
                                     const char* stage, std::size_t need_bytes,
                                     Gpu& card, std::size_t pixels = 0,
                                     bool allow_wait = true);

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

// ── Slot-advertisement / gate-learning surface (Honest Slots plan) ──────

// The real room a new admission has on `device` right now: the settle-
// discounted arena ceiling minus what the book has already granted. This is
// exactly what the gate will honour, so the advertisement can promise it.
std::size_t planner_headroom(int device);
std::size_t planner_discounted_ceiling(int device);

// Conservative per-family working set the advertisement must fit before
// offering `family` on `device` — profiler p95 (family default when
// unmeasured), scaled by the learner's decayed over-promise inflation.
std::size_t planner_family_working_set(int device, const char* family);

// The un-inflated base footprint for a family (before any learner inflation)
// — the drain rule compares headroom against this to decide whether a family
// is blocked only by learner over-inflation (→ recover) vs genuinely no room.
std::size_t planner_family_base_ws(const char* family);

// A stage bounced at the 2s gate for (device, family): arm the 500 ms
// advertisement hold-down and step the learner's over-promise inflation up.
void mark_gate_bounce(int device, const char* family);

// True while a family is inside its post-bounce 500 ms hold-down on a card
// (advertisement must not offer it).
bool gate_family_held_down(int device, const char* family);

// Demand for `family` persisted while `device` sat idle and un-advertised —
// step the learner's inflation back down (we under-promised).
void gate_learn_recover(int device, const char* family);

// ── Measured working set (WE DO NOT GUESS) ──────────────────────────────
//
// Every stage already produced both halves of its own footprint and threw
// both away. `shadow_lane_watermark` returns, per lane and reset per stage:
//
//   live — the resident set at the boundary. For an SDXL stage that is the
//          component weights actually on the card (measured 4797 MiB with an
//          fp8 UNet: 3204.9 unet + 1326 clip_g + 236 clip_l), so it follows
//          fp8 by itself. No shape arithmetic, no per-family constant.
//   peak — the high-water including this stage's transients, so `peak - live`
//          IS the workspace, per stage and per geometry (measured on the
//          5070: text_encode 104 MiB, denoise 1326, vae_decode 1441,
//          finalize 0).
//
// The runner's bracket feeds them here. The two are kept SEPARATE on purpose:
// summed they read as device occupancy and the geometry signal disappears —
// which is exactly how the journal's live_peak_carve field came to look like
// a per-job measurement while behaving like a per-card one (a 15403 MiB p95
// for sdxl_text_encode, and bigger geometries reporting SMALLER peaks).
// `pinned_bytes` is the sum of the tenants this stage actually pinned, read at
// pin time (foxburrow::stage_attrib_bytes). It is the only term here with no
// co-tenancy in it, and it is what lets a family with no residency-ledger group
// -- upscale, bgremove -- be measured at all instead of charged the card total.
void planner_note_stage_watermark(int device, const char* family,
                                  const char* stage, std::size_t pixels,
                                  std::size_t live_bytes,
                                  std::size_t peak_bytes,
                                  std::size_t pinned_bytes = 0);

// What the learner has actually measured for (device, family): resident
// weights and workspace, each a p95 over its own decaying sample ring.
// `samples` is 0 when nothing has been measured yet — the ONLY case in which
// a caller may fall back to a constant.
struct MeasuredWorkingSet {
    std::size_t weights_bytes   = 0;
    std::size_t workspace_bytes = 0;
    std::size_t samples         = 0;
};
MeasuredWorkingSet planner_measured_working_set(int device, const char* family);

// The measured branch of planner_family_working_set engages at this many
// samples (~4 SDXL jobs — enough for the p95 to have seen a decode and a
// denoise). ONE constant, shared: the admission gates gate their warm
// credit on the SAME threshold, so "measured enough to trust" means one
// thing everywhere.
inline constexpr std::size_t kWsMinSamples = 16;

}  // namespace foxburrow
