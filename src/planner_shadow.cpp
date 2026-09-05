// planner_shadow.cpp — P2 shadow admission. The ReservationBook runs the I2
// arithmetic against every live stage reserve and says what it WOULD have
// done; the live path proceeds regardless. Divergences — the book queueing or
// refusing what today's stack admitted — are the measurement that justifies
// (and tunes) the authority switch, exactly as the P1 shadow ledger did for
// allocation arithmetic.
//
// v1 scope: admission verdicts only. Grant lifetimes (hold across the stage,
// release at stage end) land with the lane plumbing; profiles join once the
// reserve site carries geometry. Budget: achievable bytes from the residency
// view; contiguity is approximated by the same figure until the Ledger is
// authoritative (its free_contiguous() is the real answer, shadow-only today).

#include "foxburrow/planner_shadow.hpp"

#include "foxburrow/gpu.hpp"
#include "foxburrow/residency.hpp"
#include "foxburrow/cuda_allocator.hpp"
#include "foxburrow/profile_store.hpp"
#include "foxburrow/reservation.hpp"

#include <spdlog/spdlog.h>

#include <atomic>
#include <filesystem>
#include <fstream>
#include <thread>
#include <map>
#include <chrono>
#include <cmath>
#include <algorithm>
#include <condition_variable>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace foxburrow {

namespace {

// authority mode ([defaults] fb_planner = authority): queued admissions WAIT.
std::atomic<bool> g_authority{false};

// ── Gate hold-down + slot learner (B3 + B5) ─────────────────────────────
// Per (device, family): the 500 ms hold-down after a bounce (advertisement
// drops the family from this card until it expires so a boomeranging
// sibling can't re-enter), and the AIMD learner's working-set inflation
// (each bounce means we over-promised; grow the effective footprint we
// require before advertising the family again, decaying back over ~10 min).
struct GateFamilyState {
    std::chrono::steady_clock::time_point hold_until{};
    double ws_inflation = 1.0;
    std::chrono::steady_clock::time_point inflation_at{};
};
std::mutex g_gate_mu;
std::unordered_map<std::string, GateFamilyState> g_gate;   // "dev/family"

std::string gate_key(int device, const char* family) {
    return std::to_string(device) + "/" + (family ? family : "?");
}

// ── The measured working set ────────────────────────────────────────────
// Two rings per (device, family), fed from the runner's stage bracket. They
// are kept apart because they answer different questions and decay at
// different rates in reality: `weights` is a step function that only moves
// when a component set changes (an fp8 promotion, a different family), while
// `workspace` varies per job with geometry.
//
// p95 rather than max: a single pathological stage (a hires decode that
// tiled, an OOM retry) must not pin the advertisement high forever, which is
// the failure the old AIMD inflation kept re-creating. p95 over a bounded
// ring is self-healing — a genuine step change washes the ring within
// kWsRing samples and the number follows.
struct WsSeries {
    static constexpr std::size_t kWsRing = 128;
    std::vector<std::size_t> v;
    std::size_t next = 0;
    void push(std::size_t x) {
        if (v.size() < kWsRing) v.push_back(x);
        else { v[next] = x; next = (next + 1) % kWsRing; }
    }
    [[nodiscard]] std::size_t p95() const {
        if (v.empty()) return 0;
        std::vector<std::size_t> s(v);
        std::sort(s.begin(), s.end());
        return s[static_cast<std::size_t>(0.95 * static_cast<double>(s.size() - 1))];
    }
};
struct WsFamilyState {
    // THE CARD'S WHOLE RESIDENT WEIGHT SET (`live` at the stage boundary).
    // This is what the arena's weights BAND must span, because the band holds
    // every model at once. It is NOT what a single admission costs.
    WsSeries    weights;
    // ONE MODEL'S component set — the UNet + both CLIPs + VAE that a single
    // distinct checkpoint puts on the card.
    //
    // These have to be separate and it is not a nicety. The admission gate
    // charges PER DISTINCT COMMITTED MODEL, so feeding it the card total makes
    // the charge grow as the card fills: measured 2026-08-20 on the 5090,
    // three resident models produced `used 24553 MiB + need 8184 MiB >
    // ceiling 25007` and the card refused a fourth while holding 13877 MiB
    // admissible. A feedback loop that stops a card filling the moment it
    // starts succeeding — the opposite of the intent.
    WsSeries    per_model;
    WsSeries    workspace;   // `peak - live`
    std::size_t samples = 0;
};
std::mutex g_ws_mu;
std::unordered_map<std::string, WsFamilyState> g_ws;   // "dev/family"

// Decay the inflation geometrically toward 1.0 over ~10 min since it was
// last set. Caller holds g_gate_mu.
double decayed_inflation_locked(GateFamilyState& st,
                                std::chrono::steady_clock::time_point now) {
    if (st.ws_inflation <= 1.0) return 1.0;
    const double age_s =
        std::chrono::duration<double>(now - st.inflation_at).count();
    constexpr double kHalfLifeS = 300.0;   // halve every 5 min
    const double factor = std::pow(0.5, age_s / kHalfLifeS);
    const double infl = 1.0 + (st.ws_inflation - 1.0) * factor;
    return infl < 1.0 ? 1.0 : infl;
}

struct DomainShadow {
    std::mutex mu;
    std::condition_variable cv;              // woken by release()'s pump
    std::unordered_set<std::uint64_t> woke;  // ids granted by a pump
    planner::ReservationBook book;
    std::uint64_t observed = 0, would_queue = 0, would_refuse = 0,
                  gated = 0, gate_timeouts = 0;
};

DomainShadow& shadow_of(int device) {
    // Sized well past any card count we run; a device beyond it FAILS rather
    // than aliasing device 0's admission book (which the previous clamp did).
    constexpr int kMaxDevices = 64;
    static DomainShadow doms[kMaxDevices];
    if (device < 0 || device >= kMaxDevices)
        throw std::out_of_range("planner-shadow: device index " + std::to_string(device)
                                + " outside the shadow table");
    return doms[device];
}

// The profile store, served as an immutable SNAPSHOT that callers only
// read. NOTHING on a caller thread ever parses: the 2026-08-26 prod
// outage was this cache's 60 s expiry re-parsing a 122 MB journal with
// nlohmann INLINE — under the DISPATCHER LOCK via
// worker_family_pixel_ceiling_locked — so every admission, stage start,
// demand advertisement and HTTP status blocked for the parse, every
// minute, fleet-wide (maltose runs this same code and lost 3 of 9 cards'
// advertisements to it; glucose stages billed whole walls as
// contention). Refresh runs on a detached background thread,
// single-flight, and INCREMENTALLY: per-file byte offsets, only newly
// appended lines ingested into a clone, then an atomic snapshot swap.
// A shrunk/removed file triggers one full off-thread rebuild.
struct ProfileCache {
    std::mutex mu;   // guards the snapshot pointer + refresh stamps ONLY
    std::shared_ptr<const planner::ProfileStore> snap;   // may be null pre-first-refresh
    std::chrono::steady_clock::time_point loaded{};
    std::atomic<bool> refreshing{false};
    // Refresher-thread-only state (no lock needed): bytes already ingested
    // per journal file.
    std::map<std::string, std::uintmax_t> offsets;
};
ProfileCache& profiles() {
    static ProfileCache pc;
    return pc;
}

// Take the current snapshot (never blocks on parsing; null until the first
// background refresh lands) and kick a refresh if the snapshot is stale and
// none is in flight.
std::shared_ptr<const planner::ProfileStore> profile_snapshot() {
    ProfileCache& pc = profiles();
    std::shared_ptr<const planner::ProfileStore> out;
    bool kick = false;
    {
        std::lock_guard<std::mutex> lk(pc.mu);
        out = pc.snap;
        const auto now = std::chrono::steady_clock::now();
        if ((pc.snap == nullptr ||
             now - pc.loaded > std::chrono::seconds(60)) &&
            !pc.refreshing.exchange(true))
            kick = true;
    }
    if (kick) {
        try {
        std::thread([]() {
            ProfileCache& pc = profiles();
            try {
                namespace fs = std::filesystem;
                const std::string dir = "data/profiles";
                // Detect shrink/removal → full rebuild; else incremental.
                bool full = false;
                std::map<std::string, std::uintmax_t> sizes;
                std::error_code ec;
                for (const auto& e : fs::directory_iterator(dir, ec)) {
                    if (!e.is_regular_file()) continue;
                    sizes[e.path().string()] = e.file_size();
                }
                for (const auto& [p, off] : pc.offsets)
                    if (sizes.count(p) == 0 || sizes[p] < off) { full = true; break; }
                std::shared_ptr<planner::ProfileStore> next;
                if (full || pc.offsets.empty()) {
                    next = std::make_shared<planner::ProfileStore>();
                    next->load_directory(dir);
                    pc.offsets.clear();
                    for (const auto& [p, sz] : sizes) pc.offsets[p] = sz;
                } else {
                    // Clone the current aggregates, ingest only new bytes.
                    {
                        std::lock_guard<std::mutex> lk(pc.mu);
                        next = pc.snap
                                   ? std::make_shared<planner::ProfileStore>(*pc.snap)
                                   : std::make_shared<planner::ProfileStore>();
                    }
                    for (const auto& [p, sz] : sizes) {
                        auto& off = pc.offsets[p];   // 0 for a new file
                        if (sz <= off) continue;
                        std::ifstream f(p);
                        if (!f) continue;
                        f.seekg(static_cast<std::streamoff>(off));
                        std::string line;
                        while (std::getline(f, line))
                            if (!line.empty()) (void)next->ingest_line(line);
                        off = sz;
                    }
                }
                std::lock_guard<std::mutex> lk(pc.mu);
                pc.snap   = std::move(next);
                pc.loaded = std::chrono::steady_clock::now();
            } catch (const std::exception& e) {
                spdlog::warn("[ws-learn] profile refresh failed: {}", e.what());
            } catch (...) {}
            pc.refreshing.store(false, std::memory_order_release);
        }).detach();
        } catch (const std::exception& e) {
            profiles().refreshing.store(false);   // or refresh is disabled for the process life
            spdlog::warn("[plan] profile refresh thread could not start: {}", e.what());
        }
    }
    return out;
}

// Measured working set for (family, stage): the p95 live-peak the profiler
// has actually recorded, worst geometry. 0 when nothing is known yet — the
// caller then falls back to the declared figure.
std::size_t profiled_working_set(const char* family, const char* stage,
                                 std::size_t pixels) {
    const auto store = profile_snapshot();
    if (store == nullptr) return 0;   // no data yet: caller falls back
    const auto& pcs = *store;
    if (family == nullptr) return 0;
    if (stage != nullptr) {
        // Geometry-specific bucket first — a 1024² decode (~6 GiB p95) and a
        // 2048² decode (~22 GiB) are different jobs, and charging every decode
        // the worst geometry is exactly the over-reservation the soak exposed.
        if (pixels > 0) {
            if (auto st = pcs.lookup(stage, family, pixels))
                return st->live_peak_p95;
        }
        // No sample at this geometry yet: the worst bucket for this stage is a
        // safe conservative floor, better than the family's worst stage.
        if (auto st = pcs.lookup_any(stage, family)) return st->live_peak_p95;
    }
    auto fam = pcs.worst_for_family(family);
    return fam ? fam->live_peak_p95 : 0;
}

// SIZES ARE COMPUTED OR MEASURED — NEVER GUESSED. This function is the standing
// violation of that rule and is scheduled for replacement; do not tune the
// constants below, replace them with a computation.
//
// All three inputs to an admission decision are knowable:
//
//   1. WEIGHTS — the shapes are known at load. Compute the bytes, from the form
//      actually resident: an fp8 UNet is 3204.9 MiB, not the bf16 4897.0. A
//      per-family constant cannot see that, so every byte the fp8 work saved is
//      invisible to the scheduler that decides whether a job fits.
//   2. THE REQUESTED JOB — the bot sends resolution, steps, batch and hires. The
//      activation footprint follows from that geometry. Compute it per job; never
//      gate a 512x512 request on a 2048x2048 estimate.
//   3. WORKSPACE — the only genuinely variable part, and we own the allocator that
//      hands it out. MEASURE it, keep a decaying per-(card, family, geometry)
//      record, and adjust. Learned, not assumed.
//
// A guessed constant is wrong in both directions and both are expensive. Too high
// refuses work the card could do: the flat 10 GiB below, clamped to 0.7x the arena
// span (7347 MiB on a 12 GiB card), meant such a card admitted exactly ONE SDXL
// model and bounced every second checkpoint back to the bot. Too low is the OOM
// avalanche the headroom gate was added for on 2026-08-11. Only a real number is
// safe in both directions.
//
// Weights are DORMANT until a workspace needs the room. Hold them and let the arena
// evict on demand, rather than pre-charging a worst case at admit time.
//
// Conservative per-family working-set fallback when the profiler has no
// sample yet — rough measured p95s, deliberately generous so a cold burrow
// under-advertises rather than over-promises.
std::size_t default_family_ws(const char* family) {
    if (family == nullptr) return std::size_t(2) << 30;
    const std::string_view f(family);
    if (f == "ltx")   return std::size_t(22) << 30;
    if (f == "h3")    return std::size_t(16) << 30;
    if (f == "anima") return std::size_t(10) << 30;
    if (f == "sdxl" || f == "sd15") return std::size_t(10) << 30;
    if (f == "zimage" || f == "flux2") return std::size_t(9) << 30;
    return std::size_t(2) << 30;   // upscale/bgremove/vlm/tag
}

}  // namespace

// ── Slot-advertisement helpers (B1) ─────────────────────────────────────

std::size_t planner_discounted_ceiling(int device) {
    // The arena span less the settle discount — the room a card has for
    // resident working sets before the book's in-flight grants are subtracted.
    // The headroom gate compares this against the sum of DISTINCT committed
    // models (race-free at admit time), where planner_headroom subtracts the
    // book (only what has reached a granting stage).
    // budget_squeeze(), NOT space_stats().budget_squeeze: the latter takes
    // VmmSpace's mu_ -- the hot allocation lock -- and walks granules_ (~12-16k
    // entries on a 24-32 GiB card) plus the VA free list, to hand back one
    // atomic. This function runs per candidate per placement decision, and
    // since f2100fb also once per DISTINCT COMMITTED MODEL inside the admission
    // gate's loop, so that scan was landing several times per decision. The
    // 2026-08-26 profile-parse outage was O(N) work under a dispatch-path lock;
    // do not reintroduce a stats() call here.
    std::size_t ceiling = 0;
    std::size_t squeeze = 0;
    if (auto* a = fb::FbCudaAllocator::instance().arena(device)) {
        ceiling = a->span().bytes;
        squeeze = a->budget_squeeze();
    }
    if (ceiling == 0) return 0;
    // The live fence-reconciliation squeeze comes off the ADMISSION ceiling
    // first: when a foreign consumer (cuDNN plans, NVENC) holds part of the
    // budget, fewer concurrent stages get admitted — backpressure lands
    // here, at accept time, instead of as mid-stage commit_ooms after the
    // work is half done and the user already charged.
    ceiling -= std::min(ceiling, squeeze);
    // Settle discount from the ARENA's own parked-free count (the shadow's
    // unsettled view is deleted with the shadow); the ceiling/4 cap keeps
    // its measured rationale (run198 ready-pool stall).
    std::size_t unsettled = 0;
    if (auto* a = fb::FbCudaAllocator::instance().arena(device))
        unsettled = a->pending_free_bytes();
    ceiling -= std::min<std::size_t>({ceiling, unsettled, ceiling / 4});
    // NO policy-pin subtraction here (r-pc audit PR-1, 2026-09-02): only
    // the tagger/upscaler/bgremover caches ever mint pinned_by_policy rows
    // — no checkpoint or video DiT can carry the flag — so a subtraction
    // aimed at "the pinned video set" was provably zero on the card it was
    // written for, and its companion credits were dead code (the residency
    // family namespace, "upscaler", never equals the job family,
    // "upscale"). The sucrose thrash's real mechanism was the HOST pool
    // ('2', 24 GiB) churning ~8 distinct SDXL pipelines through ~3 slots.
    // policy_pinned_bytes stays as a diagnostic (the vram inventory prints
    // it) so any future term is sized from a measured number first.
    return ceiling;
}

std::size_t planner_headroom(int device) {
    // The discounted ceiling minus what the book has already granted — the
    // real room a new admission has right now. Mirrors the ceiling math in
    // planner_shadow_observe so the advertisement promises exactly what the
    // gate will grant.
    const std::size_t ceiling = planner_discounted_ceiling(device);
    if (ceiling == 0) return 0;
    DomainShadow& s = shadow_of(device);
    std::lock_guard<std::mutex> lk(s.mu);
    const std::size_t granted = s.book.granted_bytes();
    return ceiling > granted ? ceiling - granted : 0;
}

std::size_t planner_family_base_ws(const char* family) {
    return default_family_ws(family);
}

std::size_t planner_family_working_set(int device, const char* family) {
    // TYPICAL per-family footprint for the advertisement — deliberately NOT
    // the profiler's worst-stage p95. A slot is generic (the bot does not
    // tell us the job's resolution), so gating advertisement on the worst
    // case (a 2048² hires decode) refuses to offer sdxl whenever a card
    // cannot hold a hires job — leaving the common small-sdxl work on the
    // table, which requirement 4 forbids. The per-job TRUTH is enforced at
    // the gate (planner_shadow_observe uses the exact stage+pixels p95); the
    // advertisement promises the typical job and lets the bounce+learner
    // correct the occasional over-promise. The learner's decayed inflation
    // is the only thing that grows this over time, per card, from real
    // bounces.
    //
    // THE BASE IS MEASURED, NOT GUESSED. default_family_ws is now only the
    // cold-start answer, for a (card, family) pair that has never completed a
    // stage. Once it has, `live` and `peak - live` from the runner's bracket
    // give the two terms directly — and they track fp8 without being told:
    // the same UNet measured 4897 MiB in bf16 and 3204.9 in fp8, and the
    // weights ring follows because it never knew the dtype in the first place.
    //
    // What the constant was costing (glucose 5070, 12 GiB, measured
    // 2026-08-20): default_family_ws("sdxl") = 10240 MiB against a discounted
    // ceiling of 7872, so `head >= need` could NEVER hold. The drain rule in
    // Dispatcher::slot_groups therefore cleared the card's whole
    // advertisement on every pass — 12,456 drains in 17 minutes, zero
    // successes, and the card offering nothing while idle. The measured
    // answer for the same card is 4797 + 1441 = 6238 MiB, which fits, so the
    // drain terminates and the slot is advertised.
    const auto meas = planner_measured_working_set(device, family);
    // Shared threshold (planner_shadow.hpp): ~4 SDXL jobs, enough for the
    // p95 to have seen a decode and a denoise rather than a run of encodes.
    constexpr std::size_t kMinSamples = kWsMinSamples;
    // `live` comes from the lane's carve watermark, which is every resident
    // weight on that lane — NOT the weights this stage used. For a family that
    // owns the card while it runs (sdxl, ltx, h3, anima) the two are close
    // enough. For a small family that runs BESIDE a big one they are not
    // related at all: measured on glucose 2026-08-21, the `upscale` stage rows
    // carry p50 4252 MiB and max 21932 MiB, for RealESRGAN_x2plus — a ~64 MiB
    // model. What they actually recorded was the co-resident SDXL UNet.
    //
    // AN EARLIER VERSION OF THIS COMMENT WAS WRONG ABOUT THE CONSEQUENCE, and
    // the error is worth keeping because it hid a live capacity bug for a week.
    // It said those rows are filed under family "unknown" and so "this branch
    // never sees them". The branch is keyed by the SAME string the gate is
    // called with, so it saw every one of them: samples accumulated under
    // "unknown", per_model never got a sample (no ledger group matches that
    // label), and planner_measured_working_set's card-total fallback returned
    // 25.8 GiB on the 5090. That went out to admhint-<uuid>-unknown.txt and was
    // read back on every restart. The mislabel was never "the only thing
    // keeping the gate honest" -- it was the trigger.
    //
    // Fixed at the source instead: the runner now hands over the bytes the
    // stage actually PINNED, per_model is floored with it, and the card-total
    // fallback is gone. The family label may now be corrected freely.
    //
    // AND IT IS NOT ONLY THE SMALL FAMILIES. tools/ws_probe over this fleet's
    // own data/profiles (276,745 samples) reports, as the worst stage's p95:
    //
    //     sdxl   24867 MiB   anima 17157 MiB   ltx 26713 MiB   h3 22974 MiB
    //     sdxl_text_encode alone: 15403 MiB p95 over 22187 samples
    //
    // A CLIP-L + CLIP-G pair is ~1.5 GiB. A text encode did not need 15.4 GiB;
    // it ran beside a resident UNet and recorded the lane. Every family's p50
    // is 0 for the same reason the p95 is enormous — the number tracks what
    // else happened to be resident, not the stage.
    //
    // Downstream, 0.7x-span clamps that to 7347 MiB on the 5070, which is
    // precisely the `used 7347 + need 7347 > ceiling 10336` refusal-of-a-
    // second-checkpoint that the comment at the top of this function says the
    // measurement exists to END. It is not ending it; on that card it is
    // producing it.
    //
    // The real fix is per-tenant attribution: charge a stage the bytes of the
    // tenants it actually pinned, not the lane's residency. Until then, treat
    // this branch as trustworthy only for families that run alone, and do not
    // tune the constants against these numbers — they are not measuring the
    // thing their name says.
    std::size_t base = 0;
    if (meas.samples >= kMinSamples && meas.weights_bytes > 0) {
        base = meas.weights_bytes + meas.workspace_bytes;
    } else {
        // The persisted admission/band hints that used to bridge this gap
        // are DELETED with the reserve model (WORKING_PLAN 2.11.c): nothing
        // measured in one run may steer the next — poisoned persistence is
        // incident class 2. The warm-up pays ~16 stages of default_family_ws
        // conservatism per restart, the accepted price of a budget no stale
        // file can shrink; the live learner takes over from there.
        base = default_family_ws(family);
    }
    const auto now = std::chrono::steady_clock::now();
    double infl = 1.0;
    {
        std::lock_guard<std::mutex> lk(g_gate_mu);
        auto it = g_gate.find(gate_key(device, family));
        if (it != g_gate.end()) infl = decayed_inflation_locked(it->second, now);
    }
    std::size_t ws = static_cast<std::size_t>(static_cast<double>(base) * infl);
    // HARD CLAMP so a family can NEVER become structurally unadvertisable
    // (run218 bug: the learner inflated ltx to 4× = 88 GiB, so no card could
    // ever fit it — ltx starved forever and the 5090 drained pointlessly).
    // A near-idle card's headroom is at least ceiling − the ceiling/4 settle
    // discount = 0.75×ceiling, so clamping the required footprint to
    // 0.7×ceiling guarantees the family is always advertisable once its card
    // is empty. The gate still enforces the true per-job footprint.
    //
    // CLAMP AGAINST THE CEILING, WHICH IS WHAT THIS COMMENT HAS ALWAYS SAID.
    // The code clamped against the raw arena SPAN, while every gate compares
    // the result against planner_discounted_ceiling() — span less the fence
    // squeeze less the settle discount. When those bite, 0.7*span can EXCEED
    // the ceiling, and then a SINGLE committed model's charge alone fails the
    // gate. Measured on glucose: `used 7347 MiB + need 2048 MiB > ceiling
    // 7872 MiB` (7347 = 0.7 * 10496), i.e. a 2 GiB background remover refused
    // beside one SDXL, 37 times; 743 upscale + 401 bgremove rejects
    // fleet-wide. That is exactly the "structurally unadvertisable" state this
    // clamp exists to make impossible, manufactured by the clamp itself.
    //
    // ceiling <= span always, so this can only ever LOWER the charge: no
    // admission that succeeds today can begin to fail. And it does not open
    // the door the gate guards — two distinct big models still cost
    // 2 * 0.7 * ceiling = 1.4 * ceiling > ceiling, so the second-checkpoint
    // refusal and the 3+-distinct-UNet pileup refusal are untouched BY
    // CONSTRUCTION. Only the one-model-alone-over-ceiling case changes.
    //
    // NOT a second-checkpoint fix, and must not be sold as one: on a 12 GiB
    // maltose card ONE sdxl_denoise_base measures ws=9660 MiB (plan-shadow
    // p95, 469 obs) against an 11222 MiB span, so a second checkpoint cannot
    // be seated there at all and refusing it is correct.
    if (const std::size_t ceil = planner_discounted_ceiling(device); ceil > 0) {
        const std::size_t cap = (ceil / 10) * 7;
        if (cap > 0 && ws > cap) ws = cap;
    }
    return ws;
}

void mark_gate_bounce(int device, const char* family) {
    const auto now = std::chrono::steady_clock::now();
    std::lock_guard<std::mutex> lk(g_gate_mu);
    auto& st = g_gate[gate_key(device, family)];
    // B3: 500 ms hold-down — drop this family from the card's advertisement
    // so a boomeranging sibling can't re-enter before the bot sees the
    // refreshed slots.
    st.hold_until = now + std::chrono::milliseconds(500);
    // B5 AIMD multiplicative decrease: we over-promised, so require a bigger
    // footprint before re-advertising. Capped at 2.0× — the ceiling clamp in
    // planner_family_working_set bounds it further, and a larger cap only
    // starved families without ever helping (run218: 4× drove ltx to 88 GiB).
    const double cur = decayed_inflation_locked(st, now);
    st.ws_inflation = std::min(2.0, cur * 1.35);
    st.inflation_at = now;
    spdlog::info("[slot-learn] dev={} family={} bounce → hold 500ms, "
                 "ws_inflation={:.2f}", device, family ? family : "?",
                 st.ws_inflation);
}

bool gate_family_held_down(int device, const char* family) {
    const auto now = std::chrono::steady_clock::now();
    std::lock_guard<std::mutex> lk(g_gate_mu);
    auto it = g_gate.find(gate_key(device, family));
    return it != g_gate.end() && now < it->second.hold_until;
}

void gate_learn_recover(int device, const char* family) {
    // B5 additive recovery: demand for `family` persisted while this card sat
    // idle and un-advertised — we under-promised. Step the inflation down.
    const auto now = std::chrono::steady_clock::now();
    std::lock_guard<std::mutex> lk(g_gate_mu);
    auto it = g_gate.find(gate_key(device, family));
    if (it == g_gate.end()) return;
    const double cur = decayed_inflation_locked(it->second, now);
    if (cur <= 1.0) { it->second.ws_inflation = 1.0; return; }
    it->second.ws_inflation = std::max(1.0, cur - 0.25);
    it->second.inflation_at = now;
    spdlog::info("[slot-learn] dev={} family={} recover → ws_inflation={:.2f}",
                 device, family ? family : "?", it->second.ws_inflation);
}

void planner_note_stage_watermark(int device, const char* family,
                                  const char* stage, std::size_t pixels,
                                  std::size_t live_bytes,
                                  std::size_t peak_bytes,
                                  std::size_t pinned_bytes) {
    if (family == nullptr || *family == '\0') return;
    // peak BELOW live means the watermark was not armed for this stage (the
    // shadow returns zeros then). Recording it would drag both p95s toward
    // zero and hand the gate a working set no job could fit inside — the
    // opposite of the failure being fixed, and just as silent.
    if (peak_bytes == 0 || peak_bytes < live_bytes) return;

    const std::size_t ws = peak_bytes - live_bytes;

    // ONE MODEL'S weight set, measured: group the residency ledger by label and
    // take the largest. The ledger's BYTE values are the real registration
    // measurements (an fp8 UNet reads 3204.9 MiB, not the bf16 4897), which is
    // the number a new admission actually has to find room for. Grouping by
    // label is what makes it per-MODEL: an SDXL checkpoint's unet, clip_l,
    // clip_g and vae all carry the same one.
    // THE CARD'S WHOLE RESIDENT SET, from the same walk. NOT `live_bytes`.
    //
    // `live` is the SHADOW's per-LANE watermark, attributed to whichever lane's
    // thread minted the extent. On a one-lane card that happens to equal the
    // card total, which is why it looked right on the 5070 (4797 MiB). On the
    // three-lane 5090 it is a partial view: measured 5116 MiB recorded against
    // 11333 MiB actually resident, so the weights band was sized from a third
    // of the truth and `peak - live` collected the remainder as phantom
    // workspace (4628 MiB, against the 5070's 1441 for the same geometry).
    // Both terms wrong, in opposite directions, from the same cause.
    //
    // The residency ledger is lane-independent and its byte values are the real
    // registration measurements, so it answers both questions exactly.
    std::size_t one_model = 0, card_total = 0;
    if (device >= 0) {
        std::unordered_map<std::string, std::size_t> by_label;
        for (const auto& e : residency_of(device).snapshot()) {
            card_total += e.bytes;                 // every family: the band spans all of it
            if (e.family == family) by_label[e.label] += e.bytes;
        }
        for (const auto& [lbl, b] : by_label) { (void)lbl; one_model = std::max(one_model, b); }
    }
    // FLOOR IT WITH WHAT THE STAGE ACTUALLY PINNED. The group above is right
    // when the family owns a checkpoint and EMPTY when it does not: RealESRGAN
    // and RMBG-2.0 run under family "unknown" and match no group at all, so
    // one_model stayed 0 for them forever and planner_measured_working_set
    // fell through to the card total -- 25.8 GiB charged as the working set of
    // a 64 MiB upscaler on the 5090. The pinned sum has no co-tenancy in it,
    // so it is a truthful lower bound for every family; max() keeps the
    // checkpoint families on the group, which is larger because it spans all
    // of a model's components and not just this one stage's.
    one_model = std::max(one_model, pinned_bytes);

    std::size_t weights_p95 = 0, nsamples = 0;
    {
        std::lock_guard<std::mutex> lk(g_ws_mu);
        auto& st = g_ws[gate_key(device, family)];
        if (one_model > 0) st.per_model.push(one_model);
        // A stage that loaded nothing and allocated nothing (finalize, whose
        // measured workspace is exactly 0) still carries a VALID weights
        // sample, so the two rings are pushed independently rather than
        // skipping the row.
        if (card_total > 0) st.weights.push(card_total);
        // Workspace stays the LANE's own figure: peak and live are both that
        // lane's, so their difference is this stage's transient high-water and
        // is correctly lane-scoped. Only the weights term needed the ledger.
        st.workspace.push(ws);
        ++st.samples;
        weights_p95 = st.weights.p95();
        nsamples    = st.samples;
    }

    // CARRY THE WEIGHT SET TO THE NEXT CARVE. Arena::carve sizes the weights
    // band as `between / 8` for any card that is not video or pinned-tagger --
    // 1206 MiB on the glucose 5070, which is less than one SDXL CLIP-G. Every
    // component then lands in the middle as a slot and fragments the space the
    // activations allocate from, until a 577 MiB decode allocation cannot find
    // a run and the allocator evicts a 1326 MiB CLIP-G to make one (five times
    // in ninety seconds, 2026-08-20). The band was never too small to hold the
    // models, only too small to keep them out of the activation space.
    //
    // The hint WRITERS that fed the next carve from here are DELETED with
    // the reserve model (2.11.c): under the VMM budget there is no carve to
    // size, and nothing measured mid-run persists across a restart.
    (void)weights_p95;
    (void)nsamples;
    spdlog::debug("[ws-learn] dev={} family={} stage={} px={} live={}MiB "
                  "ws={}MiB", device, family, stage ? stage : "?", pixels,
                  live_bytes >> 20, ws >> 20);
}

MeasuredWorkingSet planner_measured_working_set(int device, const char* family) {
    MeasuredWorkingSet out;
    if (family == nullptr) return out;
    std::lock_guard<std::mutex> lk(g_ws_mu);
    auto it = g_ws.find(gate_key(device, family));
    if (it == g_ws.end()) return out;
    // PER-MODEL, not the card total — this feeds planner_family_working_set,
    // which the admission gate multiplies by the number of distinct committed
    // models.
    //
    // THERE IS NO CARD-TOTAL FALLBACK, and adding one back is a capacity bug.
    // It used to read `pm > 0 ? pm : weights.p95()` and was described as
    // "conservative in the safe direction". It is not conservative, it is
    // wrong by two orders of magnitude in the direction that REFUSES work:
    // weights.p95() is every resident byte on the card, all families, so a
    // family with no per-model sample was charged the whole card and then
    // multiplied by the committed-model count. Measured on this fleet, the
    // persisted hint for family "unknown" was 25.8 GiB per-model on a 32 GiB
    // 5090 and 6.85 GiB on a 12 GiB 5070 -- neither card could admit an
    // upscale beside anything, and both had been quietly refusing to.
    //
    // Zero here means NOT MEASURED, which is exactly what `samples` already
    // promises the caller and what its cold-start path is for. An honest
    // absence beats a confident wrong number.
    out.weights_bytes   = it->second.per_model.p95();
    out.workspace_bytes = it->second.workspace.p95();
    out.samples         = it->second.samples;
    return out;
}

std::size_t planner_measured_feasible_pixels(const char* family,
                                             std::size_t budget_bytes) {
    if (family == nullptr || budget_bytes == 0) return 0;
    const auto store = profile_snapshot();
    if (store == nullptr) return 0;   // no data yet: formula ceiling stands
    return store->max_feasible_pixels(family, budget_bytes);
}

ShadowVerdict planner_shadow_observe(int device, const char* family,
                                     const char* stage, std::size_t need_bytes,
                                     Gpu& card, std::size_t pixels,
                                     bool allow_wait) {
    DomainShadow& s = shadow_of(device);
    std::unique_lock<std::mutex> lk(s.mu);   // unique_lock: the gate cv waits on it
    ++s.observed;

    // The budget is the card's TOTAL manageable VRAM, held stable — NOT
    // max_available_bytes(). available already subtracts other lanes' pinned
    // reservations, and the book's own granted_ sum tracks exactly that
    // co-residency; feeding it `available` would double-count the peers and
    // the sum-of-reservations check could never fire. The whole point is to
    // let granted_ (measured peaks) accumulate against a fixed ceiling and
    // catch the over-commit the per-instant `available` view hides.
    std::size_t ceiling = card.arena_total_vram();
    // Settle-discount at ADMISSION (the taxonomy's standing lesson, applied
    // at the gate itself): bytes whose DataPtr died but whose stream events
    // have not retired are NOT servable this instant, and admitting against
    // them is how a granted stage still OOMs (run183: 31 MiB ask, arena 18
    // MiB real, ledger claiming 1641 MiB — all parked). The book's contract
    // makes the shrink safe: grants already made are never revoked.
    // Capped at a quarter of the card: a long video stage parks gigabytes
    // for its whole runtime, and an uncapped discount collapsed the budget
    // until even the video's own next stage waited out the 120 s gate
    // (run198 ready-pool stall). The cap keeps the discount's purpose —
    // don't admit against bytes that cannot be served this instant — while
    // Band::place-served claims (settle-truth rebuild) carry the
    // fine-grained protection the uncapped form was overpaying for.
    std::size_t unsettled = 0;
    if (auto* a2 = fb::FbCudaAllocator::instance().arena(device))
        unsettled = a2->pending_free_bytes();
    ceiling -= std::min({ceiling, unsettled, ceiling / 4});
    s.book.set_budget({ceiling, ceiling});

    // Reserve against the MEASURED peak, not the declared figure. The live
    // path's `need` is the optimistic room estimate (~6.4 GiB for an SDXL
    // stage); the profiler has recorded the true co-resident peak (~9.3 GiB).
    // Using the larger is the whole point of the profile-fed reservation —
    // it is what lets the book see a 4-lane over-commit the declared figure
    // hides. Falls back to `need` until the profiler has data.
    std::size_t measured = profiled_working_set(family, stage, pixels);
    // A "measured peak" larger than the whole card is not a measurement of a
    // completable stage — it is the residue of a failed/livelocked run (the
    // LTX broken-decode era journaled 37 GiB peaks on a 30 GiB card). Charging
    // it would make every future instance of the stage structurally refused
    // forever. Treat it as no-data and fall back to the declared figure; real
    // completable-run samples will displace the residue as they accumulate.
    // §5.2 priority classes at ADMISSION (replaces the video-preemption
    // special case's justification): a video-class job is atomic and
    // multi-stage — once admitted its stages must keep granting ahead of
    // newly-arriving image work, or the fleet pays the destroy-and-requeue
    // choreography runs 167-170 measured. The book's pump is class-ordered
    // with no overtaking within a class, so this single classification IS
    // the priority mechanism.
    const bool video_class =
        family != nullptr && (std::string_view(family) == "ltx" ||
                              std::string_view(family) == "anima" ||
                              std::string_view(family) == "h3");
    if (measured > ceiling) measured = 0;
    // CONTAMINATION GUARD (run199 stall + run227 LTX/H3 livelock): live_peak_
    // carve measures the carve's co-resident live, so a SMALL stage bracketed
    // beside a big neighbour inherits the card as its 'measured' peak. Only the
    // family's HEAVY diffusion stage (the DiT/sample/denoise that genuinely
    // under-declares — D55) needs the uncapped measured. Every other stage
    // declares honestly and must be capped, or it books the whole card for a
    // light forward.
    //
    // The video-class blanket exemption was the LTX/H3 killer: ltx/text_encode
    // 'measured' ~21.6 GiB against ~11 declared (the DiT neighbour's peak), so
    // its book grant needed a near-empty card and BOUNCED whenever anything
    // co-resided — the pipeline never reached dit_sample and no LTX/H3 job ever
    // completed (run227). Small video stages declare honestly (a Qwen encode,
    // a TAE decode are known sizes), so trust the declaration for them; keep
    // the uncapped measured ONLY for the heavy stage. Image-class small stages
    // keep the 3x cap their smaller honest declares were tuned for.
    const bool heavy_video_stage =
        video_class && stage != nullptr &&
        (std::string_view(stage).find("dit")     != std::string_view::npos ||
         std::string_view(stage).find("sample")  != std::string_view::npos ||
         std::string_view(stage).find("denoise") != std::string_view::npos);
    if (need_bytes > 0 && !heavy_video_stage) {
        // Video small stages: trust the declaration (their 'measured' is pure
        // neighbour contamination). Image-class: 3x declared.
        const std::size_t cap = video_class ? need_bytes : need_bytes * 3;
        measured = std::min(measured, cap);
    }
    const std::size_t ws = std::max(need_bytes, measured);

    const std::string tag = std::string(family ? family : "?") + "/" +
                            (stage ? stage : "?");
    auto adm = s.book.request(tag, ws, ws,
                              video_class ? planner::Priority::Video
                                          : planner::Priority::Normal);
    // The grant (or queue position) is HELD until the stage's TenancyPins
    // release it — real lifetimes are what make the would-queue divergence
    // meaningful when lanes actually contend. Structural refusals mint no
    // reservation, so there is nothing to hold.

    using K = planner::Admission::Kind;
    if (adm.kind == K::Queued) {
        ++s.would_queue;
        if (s.would_queue <= 40 || (s.would_queue & 0xFFu) == 0) {
            spdlog::info("[plan-shadow] dev={} {} ws={} MiB (declared {}): book "
                         "would QUEUE — {} MiB already granted of {} MiB card; "
                         "live path admitted it [{} obs, {} queue, {} refuse]",
                         device, tag, ws >> 20, need_bytes >> 20,
                         s.book.granted_bytes() >> 20, ceiling >> 20,
                         s.observed, s.would_queue, s.would_refuse);
        }
        // AUTHORITY: wait briefly for the pump to grant, then BOUNCE.
        //
        // OWNER REQUIREMENT (2026-08-11): foxburrow may not hold work in a
        // wait queue for more than 1-2 seconds, and a job it cannot seat in
        // that window must go BACK to the bot for reassignment — NOT run
        // under a legacy net that could hold or OOM it. Two seconds buys the
        // common case (a peer stage releasing within moments); on expiry we
        // throw a Capacity-classified error the runner turns into a
        // JobFailed{capacity} frame, and the bot re-routes (or re-queues
        // here after its own cooldown). The B3 hold-down drops our
        // advertisement for this family first so the same job's siblings
        // don't boomerang straight back.
        if (allow_wait && g_authority.load(std::memory_order_relaxed)) {
            ++s.gated;
            const auto deadline = std::chrono::steady_clock::now() +
                                  std::chrono::seconds(2);
            const bool granted = s.cv.wait_until(lk, deadline, [&] {
                return s.woke.erase(adm.id) > 0;
            });
            if (!granted) {
                ++s.gate_timeouts;
                // Release our own queued reservation before throwing — the
                // throw skips the caller's GrantUnwind (which never receives
                // our verdict id), so without this the slot leaks. Wake any
                // peer the release unblocks.
                const auto woke = s.book.release(adm.id);
                for (const auto w : woke) s.woke.insert(w);
                const bool wake = !woke.empty();
                const auto timeouts_now = s.gate_timeouts;   // read under the lock; logged after
                lk.unlock();
                if (wake) s.cv.notify_all();
                mark_gate_bounce(device, family);   // B3 hold-down + B5 learn
                spdlog::warn("[plan-gate] dev={} {} BOUNCED after 2 s without a "
                             "grant — returning to the bot ({} timeouts)",
                             device, tag, timeouts_now);
                throw std::runtime_error(
                    "gate admission timeout: no admission grant within 2s on "
                    "cuda:" + std::to_string(device) +
                    " — reassign to another burrow");
            }
            spdlog::info("[plan-gate] dev={} {} granted after wait "
                         "({} MiB now granted)", device, tag,
                         s.book.granted_bytes() >> 20);
        }
    } else if (adm.kind == K::Infeasible) {
        ++s.would_refuse;
        if (s.would_refuse <= 20 || (s.would_refuse & 0xFFu) == 0) {
            spdlog::warn("[plan-shadow] dev={} {} need={} MiB: book would REFUSE "
                         "structurally ({}) — live path admitted it "
                         "[{} observed, {} queue, {} refuse]",
                         device, tag, need_bytes >> 20, adm.reason,
                         s.observed, s.would_queue, s.would_refuse);
        }
    }
    return ShadowVerdict{adm.id, ws};
}

void planner_shadow_release(int device, std::uint64_t id) {
    if (id == 0) return;
    DomainShadow& s = shadow_of(device);
    bool wake = false;
    {
        std::lock_guard<std::mutex> lk(s.mu);
        const auto woke = s.book.release(id);
        for (const auto w : woke) s.woke.insert(w);
        wake = !woke.empty();
        // A gate-timeout's reservation is released here too (its TenancyPins
        // still carries the id whether or not the grant ever came), so queued
        // entries can never leak.
    }
    if (wake) s.cv.notify_all();
}

std::pair<std::size_t, std::string> planner_largest_grant(int device) {
    DomainShadow& s = shadow_of(device);
    std::lock_guard<std::mutex> lk(s.mu);
    std::size_t best = 0;
    std::string fam;
    for (const auto& r : s.book.snapshot()) {
        if (r.state == planner::ResState::Queued) continue;
        if (r.bytes <= best) continue;
        best = r.bytes;
        const auto slash = r.stage.find('/');
        fam = (slash == std::string::npos) ? r.stage : r.stage.substr(0, slash);
    }
    return {best, fam};
}

void planner_set_authority(bool on) {
    g_authority.store(on, std::memory_order_relaxed);
    spdlog::info("[plan-gate] admission authority {}", on ? "ON — queued "
                 "reservations now wait for grants" : "off (shadow only)");
}

}  // namespace foxburrow
