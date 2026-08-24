// band_hint — the measured weight working set, carried across restarts so the
// arena carve can size the weights band from a REAL number.
//
// WHY THIS EXISTS. Arena::carve sizes the weight side as `between / 8` unless a
// caller pins it explicitly, and only video and pinned-tagger cards do. A
// fraction of capacity is the wrong shape for the quantity being sized: what a
// card must hold is decided by the MODEL, not by the card. Measured on the
// glucose 5070 (2026-08-20):
//
//   [fb-carve] dev=0 capacity=10496MiB weights=1206MiB middle=8441MiB
//
// 1206 MiB is smaller than a single SDXL CLIP-G (1325 MiB), so no component
// larger than that could ever sit in the weights band. Every one spilled into
// the middle as a slot, scattering 4922 MiB of weights through the band the
// activations allocate from, and a 577 MiB VAE-decode allocation could then no
// longer find a run. The allocator did the only thing left to it:
//
//   [fb-alloc] dev=0 reclaimed for 577 MiB: 1 tenant(s) evicted,
//              1326 MiB of slot span returned to the bands
//
// -- five times in ninety seconds, evicting CLIP-G (390 ms to reload, and
// wanted again by the very next text encode) and once a 4898 MiB UNet slot.
// The weights band was never too small to HOLD the models; it was too small to
// keep them out of the activation space.
//
// The honest number is the one the planner already measures: `live` at each
// stage boundary is the resident weight set, and its p95 per (device, family)
// is exactly the span the weights band has to cover. The only problem is WHEN
// -- carve runs at startup, before any load, so the measurement does not exist
// yet. So persist it, keyed by GPU UUID (never index: cuda:N moved between the
// 5070 and the 5090 across a single restart today) and read it back at the next
// carve. First boot on new hardware falls back to `between / 8` exactly as
// before; every boot after that is sized by what the card actually held.
//
// Deliberately NOT a config knob. See [[no-env-var-tunables]]: a number we can
// measure must not become a number someone has to guess.

#pragma once

#include <cstddef>
#include <filesystem>
#include <string>

namespace foxburrow {

// Driver-side free-memory floor. Below this, the NVML probe warns (FOREIGN
// FENCE PRESSURE) and preventively flushes stock's cache; the carve folds the
// SAME figure on top of the persisted ctx-overhead hint so the next boot
// leaves at least this much behind. ONE definition on purpose — the two sites
// live in different translation units (gpu.cpp, cuda_allocator.cpp — both
// include this header for the hint itself) and a silent disagreement between
// them re-opens the driver-starvation window this floor polices.
inline constexpr std::size_t kDriverFenceFloor = 128ull << 20;

// Where the hints live. Shares [dirs] cache with the fp8 calibration, for the
// same reason: derived artefacts we compute once and want back after a restart.
void set_band_hint_dir(std::filesystem::path dir);

// "GPU-c741bb0b-7a13-14bf-11ba-9086e1122a96", straight from the driver.
//
// THE ONE implementation, used by BOTH ends on purpose. The writer runs long
// after startup and the reader runs inside the carve, before Gpus exists — so
// the reader cannot borrow Gpu::uuid(), and two formatters that disagree by a
// single character would silently key the hint to a card that never reads it.
// Empty on any driver error, which callers treat as "no hint".
[[nodiscard]] std::string cuda_uuid_string(int device);

// Record the measured resident weight set for a card. Cheap and idempotent;
// writes only when the value moves by more than 64 MiB, so a steady card
// touches the disk once and then never again.
void band_hint_note(const std::string& gpu_uuid, std::size_t weights_bytes);

// The largest per-stage WORKSPACE this card has been seen to need, across every
// family it serves. The weights band must leave this much behind or the middle
// cannot serve a big activation and the card starts refusing transients with
// bytes still free.
//
// MAX, not a p95: this is a reserve, not an estimate. The p95 of a mostly-768px
// workload is ~1.5 GiB and says nothing about the 2048x2048 hires tail that is
// exactly what runs out of room.
void activation_reserve_note(const std::string& gpu_uuid, std::size_t bytes);
[[nodiscard]] std::size_t activation_reserve_get(const std::string& gpu_uuid);

// The DRIVER-SIDE overhead this card was measured to reach outside the carve
// — context, cuBLAS/cuDNN workspaces and plans, lazily-loaded kernels — with
// stock's cached-but-free segments already subtracted by the writer, so a
// transient spill can never inflate it. HIGH WATER, like the activation
// reserve: this is what the next carve must leave behind, and late growth is
// the whole point (2026-08-24 maltose: boot ctx + the flat 512 MiB cushion
// was outgrown by mixed anima+sdxl traffic over hours, driver-free pinned at
// ~100 MiB, and cuBLAS' own internal allocations were next in line).
// get returns 0 for "no measurement recorded" — the caller MUST fall back to
// its own estimate (carve_all's guess terms), never treat it as a real zero.
void ctx_overhead_note(const std::string& gpu_uuid, std::size_t bytes);
[[nodiscard]] std::size_t ctx_overhead_get(const std::string& gpu_uuid);

// The last measured weight set for this card, or 0 if nothing is recorded.
// 0 means "no measurement" and the caller MUST fall back rather than treat it
// as a real zero -- a zero-sized weights band would put every component in the
// middle, which is the failure this exists to end.
[[nodiscard]] std::size_t band_hint_get(const std::string& gpu_uuid);

// ── The admission working set, same problem one layer up ────────────────
//
// planner_family_working_set falls back to default_family_ws (10 GiB for sdxl)
// until the learner has 16 stage samples. On a 12 GiB card that constant is
// clamped to 0.7x the arena span = 7347 MiB, so `used 7347 + need 7347 >
// ceiling 10496` and the card refuses a SECOND checkpoint for the whole
// warm-up -- every restart re-enters the state the measurement exists to end.
//
// So persist the two terms per (card, family) exactly as the band hint does:
// one model's component set, and the workspace its stages actually needed.
// Both measured, both keyed by UUID.
struct AdmissionHint {
    std::size_t per_model_bytes = 0;
    std::size_t workspace_bytes = 0;
};
void admission_hint_note(const std::string& gpu_uuid, const std::string& family,
                         AdmissionHint h);
[[nodiscard]] AdmissionHint admission_hint_get(const std::string& gpu_uuid,
                                               const std::string& family);

}  // namespace foxburrow
