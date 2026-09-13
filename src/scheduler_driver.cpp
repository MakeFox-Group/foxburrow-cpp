#include "foxburrow/runtime_tuning.hpp"
#include "foxburrow/residency.hpp"
#include "foxburrow/scheduler_driver.hpp"

#include "foxburrow/demand_tracker.hpp"
#include "foxburrow/events.hpp"
#include "foxburrow/gpus.hpp"
#include "foxburrow/planner_shadow.hpp"
#include "foxburrow/job.hpp"
#include "foxburrow/prepared_sdxl_model.hpp"
#include "foxburrow/stage_decomposer.hpp"
#include "foxburrow/torch.hpp"             // R2 accept-path terminal
#include "foxburrow/torch_ledger.hpp"
#include "foxburrow/video_preemption.hpp"
#include "foxburrow/pipeline.hpp"        // §7.10.7 generate_params_can_batch (fusion predicate)
#include "foxburrow/dispatcher.hpp"      // per-GPU batch_max (INI fuse-width cap)
#include "foxburrow/host_warmer.hpp"     // pump() once per tick: map/hint reads on freed permits
#include "foxburrow/model_loader_gate.hpp"   // try_begin_warm: a forecast never takes the gate's last permit
#include "foxburrow/cost_model.hpp"      // §7.8.6 kSdxlUnetSeedBpp (per-sample activation)
#include "foxburrow/work_queue.hpp"
#include "foxburrow/lora_bake.hpp"       // set_bake_thread_budget (bounded CPU bake lane)
#include "foxburrow/cpu_meter.hpp"
#include "foxburrow/stage_bus.hpp"       // stage load-context + publish_stage_timing (run_prep_on_cpu)
#include "foxburrow/broker.hpp"          // §7.10 speculation pre-warm decision
#include "foxburrow/ready_pool.hpp"      // §7.2.1 shared-pool vs local stage policy
#include "foxburrow/tail_drain.hpp"      // §7.8.2.2 tail component-group drains

#include <spdlog/spdlog.h>

#include "foxburrow/family_traits.hpp"   // keep_estimate: the family working set
#include "foxburrow/gpu_class.hpp"       // GpuClass::of — quantisation is per-card

#include <algorithm>
#include <limits>
#include <map>
#include <set>
#include <chrono>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <variant>

namespace foxburrow {

namespace {
inline std::int64_t sched_steady_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}
// §S.2.2 FeasibilityPredicate for the stage-pool-exec DagAcceptGate (LIVE — run_stage_pool_tick is
// the only execution path post all-stage-mobility cutover). Checks the
// REAL admission constraints: per-card op-deny (gpu_op_allowed) + quarantine (online / not
// defragging) + byte-fit-after-eviction (footprint <= reclaimable). Per-D evictable tiers are a
// switch-cost-residency refinement; this uses the full reclaimable as the admission denominator.
struct DriverFeasibilityPredicate : foxburrow::FeasibilityPredicate {
    // §S.2.2 real feasibility: capability (deny_ops) + quarantine (online / not defragging) +
    // byte-fit-after-eviction (the stage's VRAM footprint <= the GPU's reclaimable bytes =
    // available + non-pinned resident). Per-D evictable tiers are a switch-cost-residency
    // refinement; this uses the full reclaimable as the admission denominator. Replaces the
    // op-deny-only stub so the whole-DAG ACCEPT pins to a GPU that actually FITS and rejects
    // a job too large for any card (cold_infeasible).
    // SAY WHICH RULE REFUSED.
    //
    // Every path out of here used to be a bare `false`, and the caller reports
    // all of them as cold_infeasible -- so a stage denied by allow_ops/
    // deny_capabilities, a stage on a quarantined card, and a stage that
    // genuinely does not fit are indistinguishable to whoever is reading. On a
    // burrow whose INI denies a family outright, every request for it comes back
    // "too large for any GPU", which sends someone hunting a VRAM problem that
    // does not exist. Rate-limited: this runs per candidate GPU per stage.
    static void refuse(const char* why, const foxburrow::Stage& s, int gpu_index,
                       std::size_t cost = 0) {
        // PER (reason, stage), not one counter for everything.
        //
        // A single process-wide budget is spent by whatever refuses FIRST --
        // typically a burst of ordinary "does not fit right now" at startup --
        // after which a STANDING refusal like a denied capability can never get
        // a line, which is the case the log is most needed for. Keyed so every
        // distinct (reason, stage) pair is guaranteed its first report.
        // KEYED ON THE CARD TOO. Without the gpu index, the first card to
        // refuse for a given (reason, stage) consumed the report and every
        // other card's refusal for the same reason was silently rate-limited
        // away -- so a job that could not be placed ANYWHERE looked like one
        // card declining it. That is the exact question this line exists to
        // answer.
        static std::mutex seen_mu;
        static std::set<std::tuple<int, std::string, std::string>> seen;
        bool first_of_kind = false;
        {
            std::lock_guard<std::mutex> lk(seen_mu);
            first_of_kind = seen.emplace(gpu_index, why, std::string(s.op_tag())).second;
        }
        static std::atomic<std::uint64_t> n{0};
        const auto k = first_of_kind ? 0u : n.fetch_add(1, std::memory_order_relaxed) + 1u;
        // INFO, NOT DEBUG. This line exists to stop someone "hunting a VRAM
        // problem that does not exist" -- and at debug level, on a daemon that
        // runs at info, nobody ever saw it, so it prevented exactly nothing.
        // Found the hard way: all three Z-Image checkpoints answer
        // `accept: cold_infeasible` on a COMPLETELY EMPTY card (29.7 GiB free
        // contiguous), and the burrow log had not one word about why. The
        // rejection reaches the bot as a bare "capacity", which is both wrong
        // and unactionable.
        //
        // Already rate-limited to the first 32 and every 4096th after, per
        // process -- a permanent refusal is a standing condition, and 32 lines
        // is enough to name it.
        if (k < 32 || (k & 0xFFFu) == 0) {
            spdlog::info("[accept] gpu={} stage={} REFUSED: {}{}",
                         gpu_index, s.op_tag(), why,
                         cost ? fmt::format(" (needs {} MiB)", cost >> 20) : "");
        }
    }

    bool stage_feasible_at_D(const foxburrow::Stage& s, int gpu_index, int /*D*/) const override {
        if (!foxburrow::gpu_op_allowed(gpu_index, std::string(s.op_tag()))) {
            refuse("op not permitted on this card (allow_ops/deny_capabilities)", s, gpu_index);
            return false;
        }
        if (!foxburrow::Gpus::initialised()
            || gpu_index < 0
            || gpu_index >= static_cast<int>(foxburrow::Gpus::instance().lane_count())) return false;
        auto& g = foxburrow::Gpus::instance().lane(gpu_index).card();
        if (g.power_status() != foxburrow::Gpu::Power::Online) {
            refuse("card is not online", s, gpu_index);
            return false;
        }
        if (g.defragging()) { refuse("card is defragmenting", s, gpu_index); return false; }
        if (g.has_residency()) {
            const std::size_t cost = s.expected_vram_cost(g);
            // STRUCTURAL feasibility ONLY: reject cold_infeasible when the stage
            // cannot fit even after this card gives up everything it may.
            // "Fits but not right NOW" is a transient wait, NOT infeasibility —
            // a stage that does not fit yet stays pooled and retries the instant
            // a card frees.
            //
            // can_ever_fit is the exact denominator this check always wanted.
            // The old code reached for budget_bytes() precisely because the
            // alternatives were wrong: reclaimable_bytes() counted a RUNNING
            // job's pinned weights as unavailable, so the next identical job
            // read as cold_infeasible for the whole duration of the first --
            // routine with a large resident LTX DiT. budget_bytes() dodged that
            // by ignoring occupancy entirely, which over-admits in the other
            // direction: it says yes to a card whose arena is smaller than the
            // job, because it measures the card rather than the arena.
            //
            // can_ever_fit subtracts only what is PINNED by a live stage, which
            // is the one thing that genuinely cannot be given up. Everything
            // else -- unpinned tenants, lane bands, the reclaimable workspace --
            // counts toward the ceiling, because all of it can be had by asking.
            if (cost > 0 && !g.can_ever_fit(cost)) {
                refuse("does not fit even with the card emptied", s, gpu_index, cost);
                return false;
            }
        }
        return true;
    }
};

// CO-RESIDENCY ADMISSION — the check that makes parallel_stages > 1 safe with
// MORE THAN ONE FAMILY on a card.
//
// stage_feasible_at_D above is deliberately STRUCTURAL: "could this card EVER
// run this stage once idle". That is the right question for cold_infeasible,
// and it is the reason a busy card still accepts — but it means N lanes on one
// card each answer it independently, in ignorance of each other. Four lanes
// therefore admitted four jobs whose PEAKS summed far past the card, because at
// accept time none had loaded anything yet. What follows is an eviction storm:
// each job evicts the others' components mid-flight, every one of them reloads,
// and the card thrashes instead of running.
//
// So: charge each accepted job's peak against the PHYSICAL card and refuse to
// over-commit it. Notes on the shape:
//
//   * PEAK, not sum. A job's stages run sequentially, so its high-water mark is
//     max(expected_vram_cost). Summing would refuse work that fits comfortably.
//   * PHYSICAL card, not lane. Gpus::lane(i).card() folds every split lane onto
//     the one Gpu that owns the ledger, so a sibling lane's commitment is
//     visible with no cross-lane plumbing at all.
//   * budget_bytes() is the denominator, matching the predicate above -- the
//     usable ceiling, not this instant's free bytes. Another job's pinned
//     weights free when it finishes; its COMMITMENT is what actually competes.
//   * Refusal here is TRANSIENT, never a job failure. The caller leaves the
//     stage Ready so it re-offers next tick, exactly as a stage that "doesn't
//     fit yet" already behaves.
//
// This is the reservation DagAcceptGate::install_pin has always claimed to make
// ("TenancyPins handles are filled by the sibling GpuLedger soft-mode
// integration") while ProvisionalPin carried no such member and reserved
// nothing.
// R2: the caller's all-reject terminal needs to know WHY a card refused —
// operator policy (max_parallel caps: the owner's own INI concurrency
// choice, kept as reassign pending his carve-out ruling) vs capacity
// (exclusions: occupancy a torch can free).
// `headroom` vs `capacity` is LOAD-BEARING (canary 2026-09-01): the byte
// gate briefly classified capacity, which armed the accept-path torch on
// EVERY "N distinct checkpoints don't fit" refusal — on a one-card burrow
// that is "refused everywhere", so routine load-shedding torched the card
// every ~10s, killing the running jobs to seat the next (testset 32/278,
// ending in a dead CUDA context). A headroom refusal is a HEALTHY reassign
// (the job re-routes or waits for the book to release); only occupancy a
// torch can actually free — and that work would otherwise be LOST — may be
// classified capacity.
enum class AdmitRefusal { none, policy_cap, capacity, headroom, card_state };

std::string committed_model_identity(const foxburrow::Job& job) {
    if (const auto* generate = dynamic_cast<const foxburrow::GenerateJob*>(&job)) {
        if (generate->params().prepared_sdxl)
            return generate->params().prepared_sdxl->commitment();
        // Other families have no pre-admission resolved bag handoff yet.
        // Their request spelling must not authorize shared model capacity.
        if (!generate->params().loras.empty())
            return "unresolved:" + std::to_string(job.attempt_id());
    }
    return job.primary_model().label;
}

static bool co_resident_admit(const std::shared_ptr<foxburrow::Job>& pj, int lane,
                              AdmitRefusal* why = nullptr) {
    if (why) *why = AdmitRefusal::none;
    // WHAT THIS GATE IS FOR — and what it deliberately does NOT do.
    //
    // It enforces OPERATOR POLICY: the per-job-type lane caps from
    // [GPU-...] max_parallel. It does NOT try to predict VRAM.
    //
    // An earlier version priced each job's PEAK stage against the card's budget
    // and refused when the sum did not fit. That was wrong twice over:
    //
    //   * It duplicated work the runtime already does better. Every heavy stage
    //     already reserves through reserve_stage_run / ltx_ensure_vram at the
    //     moment it runs, with LIVE numbers — free bytes, real residency, real
    //     fragmentation — and evicts or tiles to make room. Admission was
    //     guessing hours ahead of that with static estimates.
    //
    //   * It serialised work that should pipeline. A job's stages run in
    //     sequence, so a second video only needs ~1 GiB for its text encode
    //     while the first is deep in a 12 GiB denoise. Refusing the whole DAG on
    //     its eventual peak left a lane idle and the job sitting in the queue
    //     doing nothing — the exact "assigned but not progressing" symptom.
    //
    // The small stages of several jobs SHOULD run concurrently; only the big
    // ones need to take turns, and the per-stage reserve is what makes them.
    // So: cap concurrency by type, admit, and let each stage answer for itself.
    if (!pj || lane < 0) return true;
    if (!foxburrow::Gpus::initialised()
        || lane >= static_cast<int>(foxburrow::Gpus::instance().lane_count())) return true;
    auto& card = foxburrow::Gpus::instance().lane(lane).card();

    // The job TYPE, named the same way live_lane_counts() names it so the
    // max_parallel keys mean the same thing everywhere. The standalone kinds are
    // not GenerateJobs and have no ModelFamily.
    std::string fam;
    switch (pj->kind()) {
        case foxburrow::JobKind::Upscale:  fam = "upscale";  break;
        case foxburrow::JobKind::Bgremove: fam = "bgremove"; break;
        case foxburrow::JobKind::Caption:  fam = "vlm";      break;
        default: break;
    }
    if (const auto* gj = dynamic_cast<const foxburrow::GenerateJob*>(pj.get()))
        fam = std::string(foxburrow::family_to_string(gj->family()));
    if (fam.empty()) return true;

    // `ltx:1` means never two LTX jobs on this card even if the bytes would fit
    // — a hard policy, not an estimate. A type with NO entry is UNCAPPED and
    // inherits parallel_stages, so capping only ltx still lets four bgremove
    // jobs share the card.
    const int lim = card.max_parallel_for(fam);
    if (lim >= 0) {
        const std::size_t running = card.family_job_count(fam, pj->id());
        if (running >= static_cast<std::size_t>(lim)) {
            spdlog::info("[co-residency] defer job {} on cuda:{} — {} at its "
                         "per-type limit ({} running, max_parallel {})",
                         pj->id(), card.cuda_index(), fam, running, lim);
            if (why) *why = AdmitRefusal::policy_cap;
            return false;
        }
    }

    // ---- GROUP CAP: `video:1` -------------------------------------------
    //
    // A per-FAMILY cap cannot bound a SUM. `ltx:1` and `h3:1` are BOTH
    // satisfied by running one LTX job and one H3 job at the same time, and
    // that combination does not fit any card we own: measured on Glucose,
    // h3_text 14,956 MiB + h3_dit 12,031 MiB = ~27 GiB of a 32 GiB card, with
    // LTX admitted alongside it. The card reached device_free=84 MiB, eviction
    // returned 0 MiB because nothing left was unpinned, and two user jobs
    // bounced through their whole re-queue budget and failed.
    //
    // ONE video generation per card, whatever engine it belongs to. The group
    // is a property of the family (kVideoFamilies) rather than a list spelled
    // out here, so a new video engine is bounded the day it lands instead of
    // the day someone remembers this gate exists.
    //
    // A type with no `video` entry is uncapped, exactly like the per-family
    // keys above -- this changes nothing on a burrow that does not set it.
    if (const auto group = family_group_key(family_from_string(fam));
        !group.empty()) {
        const std::string gkey(group);
        const int glim = card.max_parallel_for(gkey);
        if (glim >= 0) {
            std::size_t running = 0;
            std::string breakdown;
            for (const ModelFamily vf : kVideoFamilies) {
                const std::string vname(family_to_string(vf));
                const std::size_t n = card.family_job_count(vname, pj->id());
                if (n == 0) continue;
                running += n;
                if (!breakdown.empty()) breakdown += "+";
                breakdown += vname + "x" + std::to_string(n);
            }
            if (running >= static_cast<std::size_t>(glim)) {
                spdlog::info("[co-residency] defer job {} on cuda:{} — {} is in "
                             "group '{}', which is at its limit ({} running [{}], "
                             "max_parallel {})",
                             pj->id(), card.cuda_index(), fam, gkey, running,
                             breakdown, glim);
                if (why) *why = AdmitRefusal::policy_cap;
                return false;
            }
        }
    }

    // ---- CARD VIDEO-STATE GATE (the one state test; run268: EVERY accept
    // path passes through here, home_gpu included) -------------------------
    //
    // Replaces the VIDEO/BIG-IMAGE exclusion + SDXL-sneak apparatus (9acc52c
    // lineage): video and image never co-reside BY STATE, not by per-tick
    // mediation. A job ALREADY committed here is exempt on a DRAINING card
    // ONLY — finishing in-flight image IS the drain. The exemption must NOT
    // extend to VIDEO (SM-3): once promoted, a committed image job's
    // remaining stages place elsewhere (inputs are cached and migrate);
    // letting them back in would re-create the co-residency the machine
    // exists to forbid.
    {
        const auto inc_fam = family_from_string(fam);
        if (inc_fam != ModelFamily::Unknown
            && !card.card_accepts_family(inc_fam)
            && !(card.video_state() == Gpu::CardVideoState::Draining
                 && card.job_committed(pj->id()))) {
            spdlog::info("[card-state] refuse job {} ({}) on cuda:{} — card is {} "
                         "(re-home / reassign)",
                         pj->id(), fam, card.cuda_index(),
                         card.video_state() == Gpu::CardVideoState::Video ? "VIDEO"
                         : card.video_state() == Gpu::CardVideoState::Draining
                               ? "DRAINING"
                               : "IMAGE (video waits for its drained card)");
            if (why) *why = AdmitRefusal::card_state;
            return false;
        }
        // mark_video_active stamp preserved (input to warm/streamed logic) —
        // both when the incoming job is video and when the card holds video.
        if (family_is_video(inc_fam)
            || card.video_state() == Gpu::CardVideoState::Video)
            card.mark_video_active();
    }

    // ---- THE BYTE GATE (plan step 6, item 6) -----------------------------
    //
    // The per-type caps above bound each FAMILY and nothing bounds their SUM.
    // Four SDXL lanes plus LTX plus Anima plus H3 is six working sets admitted
    // onto one card, and H3 alone wants ~22 GiB of 31.
    //
    // MEASURED on Glucose: 21 failed user jobs in twenty minutes, all of them
    // OOM on h3_dit_sample / h3_text_encode / ltx_vae_decode, with the arena at
    // middle[21759/24714MiB live] and a 2209 MiB transient unable to land. No
    // allocator behaviour makes that fit. The INI's own comment predicted it --
    // "sharing the card with SDXL/Anima/LTX residency would make every OOM
    // ambiguous between 'the new engine is wrong' and 'the card was full'".
    //
    // WHAT THIS GATE MUST NOT DO is defer work a card could run by evicting the
    // last job's model. A single-lane card holds exactly one job's models and
    // replaces them every time; that is correct, it costs a reload, and that
    // card should fly. An earlier attempt at this gate used would_need() > 0,
    // which is true on such a card ALWAYS -- it would have wedged it completely.
    //
    // seatable_bytes() draws the line in the right place: free, PLUS everything
    // resident that no live stage is reading. The last job's model is unpinned
    // and therefore seatable; a peer's mid-forward working set is pinned and
    // therefore not. Admit when the job fits that, defer when it does not, and
    // never charge a job for memory it can legitimately take.
    //
    // Deferring is cheap and self-correcting -- the job re-offers next tick and
    // lands the moment a peer finishes. Admitting an unfittable job is not: it
    // burns the retry budget and fails the job outright.
    // DISABLED — IT WEDGED THE BURROW. Kept, with the evidence, because the
    // problem it addresses is real and the next attempt needs to know why this
    // one failed.
    //
    // It worked for exactly one window: 230 deferrals across 11 jobs, 87 jobs
    // finalized, zero failures where the previous twenty minutes had 21. Then
    // the next window completed ZERO stages, deferrals went to 883, and the
    // stall watchdog force-failed 7 jobs. The burrow stopped entirely.
    //
    // The tell is in its own log line: "card can seat 4989 MiB", the SAME figure
    // every time, for ten minutes. seatable_bytes() = free + unpinned slots +
    // idle rings, so a constant means nothing was ever released -- and if the
    // seatable figure cannot rise, a job that does not fit it now can never fit
    // it, and deferring is not backpressure but a permanent refusal.
    //
    // The gate assumed deferral is always self-correcting: the job re-offers and
    // lands when a peer finishes. That holds only if peers finish AND release.
    // Whatever holds those pins on cuda:1 does not, and the gate turned a card
    // that was failing SOME jobs into a card that ran NONE. A wedge is worse
    // than an OOM: an OOM fails one job and reroutes, a wedge stops everything
    // and needs a watchdog to notice.
    //
    // Before re-enabling: find out why seatable_bytes() is pinned at a constant
    // on a card whose stages are completing. That is a pin-lifetime question,
    // and it may well be the same one behind "0 MiB of slot span returned".
    (void)0;

    // Only resolved immutable contents authorize same-model weight credit.
    // This optional warm lookup performs no tensor reads or materialisation.
    if (auto* gj = dynamic_cast<foxburrow::GenerateJob*>(pj.get())) {
        if (auto* dispatcher = foxburrow::dispatcher_for_generate())
            dispatcher->try_prepare_sdxl_identity(*gj);
    }
    std::string model = committed_model_identity(*pj);
    if (model.empty()) model = fam;

    // ---- HEADROOM GATE (owner requirement 2026-08-11) --------------------
    // Reject a job the card cannot seat RIGHT NOW so it goes BACK to the bot
    // (reassign) instead of piling onto a full card — the 3+-distinct-UNet
    // pileup that produced the OOM avalanche → displaced-handle → NaN under
    // blind over-submission (wsmix --parallel 4). This is the daemon
    // ENFORCING its own advertisement: planner_headroom is exactly what
    // slot_groups() advertises with, so a job only lands when a slot was
    // really open.
    //
    // Why this does NOT re-wedge the burrow like the old byte gate: that gate
    // DEFERRED (kept re-offering locally) against seatable_bytes(), which
    // pinned at a constant when pins didn't release — a permanent local
    // refusal. This REJECTS (the call site fails the stage → reassign, the
    // job LEAVES), and planner_headroom tracks the BOOK (in-flight stage
    // grants), which release when stages complete. A full card frees, its
    // headroom rises, and the re-queued job lands. Idle resident weights are
    // NOT charged (they aren't book-granted, so they're evictable) — a card
    // holding only its last job's unpinned model still admits the next one.
    {
        const int dev = card.device().index();
        const std::size_t ceil = foxburrow::planner_discounted_ceiling(dev);
        if (ceil > 0) {
            // Charge one working set per DISTINCT committed model. Same-model
            // jobs share the pinned UNet (charge once); different checkpoints
            // each need their own ~5 GiB. This is race-free where the book is
            // not: a just-committed job appears here immediately, but reaches
            // book.granted_bytes() only at its granting stage — so N jobs would
            // otherwise all read the same empty book and pile onto one card.
            std::set<std::string> distinct;
            std::size_t used = 0;
            // The job's own commitment (present on a re-admission — its
            // charge moved here with a previous stage) is excluded: charging
            // it in `used` while `need` charges the job again would bill one
            // job w+2ws.
            for (const auto& [f, m] : card.committed_slots(pj->id())) {
                const std::string key = m.empty() ? f : m;
                if (distinct.insert(key).second) {
                    used += foxburrow::planner_family_working_set(dev, f.c_str());
                } else {
                    // SECOND JOB OF A MODEL SHARES WEIGHTS, NOT WORKSPACE
                    // (2026-09-02, sucrose grind): same-model jobs used to
                    // admit FREE, so N sneaks stacked N workspaces onto a
                    // card charged for one — the card sat at its budget
                    // wall and every transient ask walked the reclaim
                    // ladder (18 s decodes on a 5090). Each concurrent job
                    // is charged its family's measured workspace; the
                    // weights stay charged once, on the first. Gated on the
                    // shared measured-enough threshold: a 1-2 sample p95 is
                    // the minimum of a noisy pair, not a workspace.
                    const auto fm = foxburrow::planner_measured_working_set(
                        dev, f.c_str());
                    if (fm.samples >= foxburrow::kWsMinSamples)
                        used += fm.workspace_bytes;
                }
            }
            const std::string mkey = model.empty() ? fam : model;
            // ONE profile read for the whole decision (r-wc N2): need,
            // floor, samples gate and the log all see the same p95 — the
            // multi-read version had a torn-read window where a concurrent
            // watermark push could open a credit the floor was meant to bar.
            const auto mm =
                foxburrow::planner_measured_working_set(dev, fam.c_str());
            const bool same_model = distinct.count(mkey) > 0;
            const std::size_t need_raw =
                same_model
                ? (mm.samples >= foxburrow::kWsMinSamples
                       ? mm.workspace_bytes : 0)
                : foxburrow::planner_family_working_set(dev, fam.c_str());
            std::size_t need = need_raw;
            // WARM CREDIT (2026-09-02, corrected per the r-wc audit): a
            // job's commitment MOVES with its stages (recommit_on_take_),
            // so a first-accept/reassign landing on a card that already
            // holds its weights was charged the full cold-start set. Bytes
            // this job would actually PIN are credited against need, down
            // to the measured-workspace floor. The match uses the labels
            // the loaders MINT (warm_model_bytes: baked UNets live under
            // the FNV hex label, never the raw sig; a LoRA'd job is never
            // credited a bare-label UNet). The credit requires a MEASURED
            // workspace (kWsMinSamples): an absent measurement must never
            // read as a zero floor — that would license the credit to erase
            // exactly the cold-start conservatism the fallback table exists
            // to provide.
            std::size_t warm = 0, credit = 0, floor_ws = 0;
            if (!same_model && need > 0
                && mm.samples >= foxburrow::kWsMinSamples) {
                const auto* generate = dynamic_cast<const foxburrow::GenerateJob*>(pj.get());
                if (generate && generate->params().prepared_sdxl) {
                    warm = card.warm_bytes(generate->params().prepared_sdxl->component_keys({
                        foxburrow::ModelSubkind::SdxlUnet, foxburrow::ModelSubkind::SdxlClipL,
                        foxburrow::ModelSubkind::SdxlClipG, foxburrow::ModelSubkind::SdxlVae}));
                } else if (!generate || generate->params().loras.empty()) {
                    warm = card.warm_model_bytes(fam, pj->primary_model().label);
                }
                floor_ws = std::min(need, mm.workspace_bytes);
                credit = std::min(warm, need - floor_ws);
                need -= credit;
            }
            if (used + need > ceil) {
                // JOB ID + DECOMPOSITION. Without the id this line cannot be
                // joined to a job, so "is the SAME job being refused over and
                // over" — the difference between a load spreader and a
                // bouncing job — was unanswerable from the log, and cost a
                // full investigation to disambiguate on 2026-08-29. The
                // w/ws split says whether `need` is a MEASUREMENT or the
                // 0.7x clamp: all 1476 lines of a 72-minute maltose boot
                // carried the clamp value and nothing in the line said so.
                // clamped is judged against the PRE-credit figure (r-wc B5):
                // judging post-credit made every credited reject print
                // CLAMPED, burying the one diagnostic the flag exists for.
                // Same-model rejects are ws-only by design — w > ws there
                // always, so without the guard every one printed CLAMPED
                // and buried the diagnostic (r-gf m2).
                const bool clamped =
                    !same_model && need_raw > 0 &&
                    (mm.weights_bytes + mm.workspace_bytes) > need_raw;
                // SAY WHERE need CAME FROM (deep-audit EF-4, keyed on the
                // BRANCH that produced need_raw — r-w1 EF-1): the
                // same-model path never consults the family table at all,
                // so it gets its own labels; the family path mirrors
                // planner_family_working_set's measured-branch predicate.
                const char* need_src =
                    same_model
                        ? (mm.samples >= foxburrow::kWsMinSamples
                               ? "measured-ws" : "unmeasured-ws0")
                        : ((mm.samples >= foxburrow::kWsMinSamples
                            && mm.weights_bytes > 0)
                               ? "measured" : "FALLBACK");
                spdlog::info("[admit-reject] job={} dev={} {} model={} used {} MiB "
                             "+ need {} MiB > ceiling {} MiB ({} distinct pins; "
                             "{}w{} + ws{} over {} samples, src={}{}, warm {} "
                             "MiB credited {} MiB floor {} MiB) — reassign",
                             pj->id(), dev, fam, model, used >> 20, need >> 20,
                             ceil >> 20, distinct.size(),
                             same_model ? "same-model, ws-only; " : "need = ",
                             mm.weights_bytes >> 20, mm.workspace_bytes >> 20,
                             mm.samples, need_src,
                             clamped ? ", CLAMPED" : "",
                             warm >> 20, credit >> 20, floor_ws >> 20);
                // HEADROOM, never capacity — see the enum comment: capacity
                // here armed the accept torch on routine byte-gate shedding
                // and fratricided the canary. The reassign is the fix; the
                // accept torch stays reserved for refusals whose victim work
                // would otherwise be lost.
                if (why) *why = AdmitRefusal::headroom;
                return false;
            }
        }
    }

    // ONE HOME HOLDS THE CHARGE. This gate is re-invoked up to three times per
    // accept (the policy-refusal loop, the post-torch re-accept, the final
    // check), and a re-accept can land on a different card; committing again
    // without releasing the earlier home charged the job on two cards for its
    // whole life. COMMIT FIRST, then release elsewhere (recommit_on_take_'s
    // order): the new home holds the charge before the old one lets go, so a
    // concurrent admit reading either card errs conservative, never over-admits.
    card.commit_job(pj->id(), 0, fam, model);
    {
        auto& gpus = foxburrow::Gpus::instance();
        for (std::size_t l = 0; l < gpus.lane_count(); ++l) {
            auto& c = gpus.lane(static_cast<int>(l)).card();
            if (c.cuda_index() == card.cuda_index()) continue;
            if (c.job_committed(pj->id())) c.release_job(pj->id());
        }
    }
    return true;
}
}  // namespace

SchedulerDriver::SchedulerDriver(EventBus& events, foxburrow::StageBus& bus,
                                 std::chrono::seconds reap_ttl,
                                 std::chrono::seconds stall_deadline,
                                 int cpu_bake_slots,
                                 int cpu_load_slots)
    : events_(events), bus_(bus), reap_ttl_(reap_ttl),
      stall_deadline_(stall_deadline)
{
    // Bounded off-GPU CPU bake lane width + per-bake thread budget (floor(cores/N) so N concurrent bakes,
    // each spawning up to bake_threads() internal threads, never oversubscribe the dual-socket cores).
    bake_lane_limit_ = std::max<std::size_t>(1, static_cast<std::size_t>(cpu_bake_slots));
    load_lane_limit_ = std::max<std::size_t>(1, static_cast<std::size_t>(cpu_load_slots));
    {
        const unsigned cores = std::max(1u, std::thread::hardware_concurrency());
        set_bake_thread_budget(std::max(1u, static_cast<unsigned>(cores / bake_lane_limit_)));
    }
    if (Gpus::initialised()) {
        for (std::size_t i = 0; i < Gpus::instance().lane_count(); ++i) {
            runners_.push_back(std::make_unique<GpuRunner>(
                Gpus::instance().lane(static_cast<int>(i)), bus_));
        }
    }
    // Every runner initializes before any accepted job can reach an inbox.
    // An initialization failure aborts startup instead of failing the first job.
    for (auto& runner : runners_) runner->wait_ready();
    accept_pins_.assign(runners_.size(), 0);   // §B2 per-GPU accept-counter (driver-loop-only access)
    active_job_.assign(runners_.size(), JobId{});   // one active generation job per GPU (serialization)
    // §S.2 stage-pool-exec: the whole-DAG ACCEPT gate over the real feasibility predicate.
    // num_gpus = runner count; stages_of returns the job's WHOLE DAG.
    // The old F2 re-float bond is subsumed by the per-tick place()-over-all_claimable() residency
    // re-evaluation + the urgency forced-ladder, so progress_bond.hpp is unwired. F3 soft-pin = the
    // provisional reservation whose firm_pin marks the soft->hard boundary at CLAIM.
    feasibility_ = std::make_unique<DriverFeasibilityPredicate>();
    accept_gate_ = std::make_unique<DagAcceptGate>(
        *feasibility_, static_cast<int>(runners_.size()),
        [](const JobId& jid) {
            // §S.2.2 the WHOLE DAG (all stages of the job), so the home-GPU pin is chosen on
            // the feasibility of EVERY stage incl. the expensive denoise — not just the cheap
            // head stage that happens to be ready first.
            return WorkQueue::instance().stages_of(jid);
        },
        [this](int g) -> std::size_t {   // §S.2.1 / §B2-VRAM per-GPU VRAM PRESSURE -> least-pressured home
            if (!(foxburrow::Gpus::initialised()
                  && g >= 0 && g < static_cast<int>(foxburrow::Gpus::instance().lane_count())))
                return 0;
            auto& gpu = foxburrow::Gpus::instance().lane(g).card();
            // LOADED pressure: VRAM already committed (running + resident). available_bytes() is the
            // honest floor (fresh cudaMemGetInfo), so a GPU running ONE heavy 1024^2 denoise reads as
            // heavily loaded even though its stage COUNT is 1 — the count-blind load piled jobs onto a
            // filling GPU and deadlocked it (B2). used = ceil - available so the most-free GPU wins.
            std::size_t used = 0;
            if (gpu.has_residency()) {
                const std::size_t avail = gpu.available_bytes();
                constexpr std::size_t CEIL = static_cast<std::size_t>(64) << 30;   // 64 GiB > any card
                used = (avail != SIZE_MAX && CEIL > avail) ? (CEIL - avail) : 0;
            }
            // ACCEPTED-but-not-yet-resident pressure: a just-accepted job's model isn't loaded yet, so
            // `used` can't see it — estimate each as ~6 GiB so two heavy accepts don't both pick one home.
            const std::size_t accepted = (g < static_cast<int>(accept_pins_.size()) && accept_pins_[g] > 0)
                ? static_cast<std::size_t>(accept_pins_[g]) * (static_cast<std::size_t>(6) << 30) : 0;
            return used + accepted;
        });
}

SchedulerDriver::~SchedulerDriver() {
    stop();
}

void SchedulerDriver::start() {
    std::lock_guard lk(mu_);
    if (thread_.joinable()) return;
    if (stop_.load(std::memory_order_acquire))
        throw std::logic_error("scheduler driver cannot restart after stop");
    auto wake_now = [this](const auto&) { wake(); };
    sub_job_submitted_ = events_.subscribe<JobSubmitted>(wake_now);
    sub_stage_ready_   = events_.subscribe<StageReady>(wake_now);
    sub_gpu_ready_     = events_.subscribe<GpuReady>(wake_now);
    sub_gpu_online_    = events_.subscribe<GpuOnline>(wake_now);
    // LAST-RESORT NET on the thread entry, matching GpuRunner's. loop() drives
    // placement, admission and requeue across every card, and an exception
    // escaping the thread entry is an unconditional std::terminate for the whole
    // daemon — the entire fleet's in-flight work destroyed by one bad tick, with
    // nothing logged. There is no useful recovery here (without this loop nothing
    // is ever scheduled again), but there is a very useful difference between
    // dying loudly with a reason and dying silently.
    thread_ = std::thread([this] {
        { std::lock_guard startup(mu_); }  // start() completes admission before any exit path
        try {
            loop();
        } catch (const std::exception& e) {
            WorkQueue::instance().set_accepting(false);
            healthy_.store(false, std::memory_order_release);
            spdlog::critical("scheduler driver: loop died with an unhandled "
                             "exception — NO further work will be scheduled: {}", e.what());
        } catch (...) {
            WorkQueue::instance().set_accepting(false);
            healthy_.store(false, std::memory_order_release);
            spdlog::critical("scheduler driver: loop died with a non-std exception "
                             "— NO further work will be scheduled");
        }
        WorkQueue::instance().set_accepting(false);
        healthy_.store(false, std::memory_order_release);
    });
    // The loop begins by taking mu_. It cannot exit and close admission until
    // this startup transaction has made the newly constructed thread visible.
    healthy_.store(true, std::memory_order_release);
    WorkQueue::instance().set_accepting(true);
    spdlog::info("scheduler driver: started ({} runners)", runners_.size());
}

void SchedulerDriver::stop() {
    {
        // Serialize shutdown with granting background warm permits. A warm
        // cannot pass the stop check and increment after the drain sees zero.
        std::lock_guard lk(mu_);
        WorkQueue::instance().set_accepting(false);
        healthy_.store(false, std::memory_order_release);
        stop_.store(true, std::memory_order_release);
        wake_pending_.store(true, std::memory_order_release);
        cv_.notify_all();
    }
    if (thread_.joinable()) thread_.join();
    if (sub_job_submitted_) events_.unsubscribe(sub_job_submitted_);
    if (sub_stage_ready_)   events_.unsubscribe(sub_stage_ready_);
    if (sub_gpu_ready_)     events_.unsubscribe(sub_gpu_ready_);
    if (sub_gpu_online_)    events_.unsubscribe(sub_gpu_online_);
    // Drain any dispatch already queued with our [this] wake callback so it
    // cannot run after `this` is destroyed (queued lambdas snapshot the
    // callback before unsubscribe and run regardless of later detach).
    events_.flush();
    sub_job_submitted_ = sub_stage_ready_ = sub_gpu_ready_ = sub_gpu_online_ = 0;
    // Every prep owns a joinable thread. Never destroy its captured driver,
    // stage bus, or runners merely because a disk read exceeded a deadline.
    prep_tasks_.join();
    {
        std::unique_lock lk(mu_);
        cv_.wait(lk, [this] {
            return warm_in_flight_.load(std::memory_order_acquire) == 0;
        });
    }
    runners_.clear();   // joins each runner thread
}

bool SchedulerDriver::try_begin_warm(bool job_origin) {
    std::lock_guard lk(mu_);
    // The global loader gate is the disk cap EVERY family's cold read shares
    // (VLM shards, ComponentModel materialise, taggers, the SDXL pool). The lane
    // counters alone cannot see those, so both are consulted — see the header.
    auto& gate = model_loader_gate();
    for (;;) {
        // Shutdown closes admission under the same mutex as this grant.
        if (stop_.load(std::memory_order_acquire)) return false;
        std::size_t warms = warm_in_flight_.load(std::memory_order_acquire);
        const std::size_t loads = load_in_flight_.load(std::memory_order_acquire);
        const int gate_permits  = std::max(1, gate.permits());
        const int gate_inflight = gate.inflight();
        // NEVER THE GATE'S LAST PERMIT — for EITHER class. The loader gate is
        // the disk cap every family's cold read shares, and an accepted prep
        // (an old bot's cold claim, a forced job, a VIDEO family's DiT read)
        // passes the Prep branch on the lane counter alone and then parks in
        // model_loader_gate().acquire(). With the default two permits, two
        // hint reads that took both parked every accepted prep behind a full
        // multi-GiB read for jobs this burrow had NOT accepted — accepted work
        // waiting, and for a video family a video-first inversion. One permit
        // stays free for accepted work at all times; a hint read that cannot
        // start is bounded by the bot's force backstop (cold dispatch, whose
        // prep reads at accepted class). A single-permit gate therefore never
        // runs a warm of either class, and such a burrow does not advertise
        // hint/cold_model (http_server welcome.features), so the bot never
        // holds a job for it.
        //
        // GRANTED WARMS COUNT AS GATE HOLDERS. gate.inflight() counts HOLDERS
        // only, and a warm takes its permit on its own read thread INSIDE the
        // pool's producer (ModelPool::get_or_produce_gated) — after the thread
        // spawn, the pool probe and reserve_host's eviction, a multi-GiB pinned
        // free under the pool mutex. For that whole window the gate cannot see
        // the warm, and pump_once_ tries its next candidate microseconds after
        // granting the first: two job-origin (or map + job) reads both passed
        // `inflight + 1 < permits` against the same stale zero, both took a
        // permit of the two-permit gate, and every accepted prep — the SDXL
        // clean load and every video family's DiT read — parked behind two
        // reads for jobs this burrow had not accepted. `warms` is the snapshot
        // the CAS below grants against, so counting it keeps the check and the
        // increment consistent. Exact for two permits (a warm already holding
        // the gate blocked the next one anyway); with three or more it also
        // counts a warm that already holds the gate, so a burrow runs one
        // background read in the steady state and a second only inside the
        // first's pre-gate window — conservative, never past the invariant.
        // What this does NOT close is the header's "bounded, not absolute"
        // residual: an ACCEPTED read in its own pre-gate window (a load prep
        // between the Prep branch and its acquire, a video DiT read on a runner
        // thread) is just as invisible here, and a warm granted in that window
        // can hold a permit a third accepted reader then waits one file for.
        // That is a race between two independent threads, not a grant the pump
        // makes against itself, and the gate's own count catches it the moment
        // the accepted read acquires.
        const bool gate_ok = gate_inflight + static_cast<int>(warms) + 1 < gate_permits;
        bool ok;
        if (job_origin) {
            // A held job's read: an accepted-prep-class LANE permit (may take
            // the lane's last one, never past the limit) plus gate_ok.
            ok = loads + warms < load_lane_limit_ && gate_ok;
        } else if (load_lane_limit_ >= 2) {
            ok = loads + warms + 1 < load_lane_limit_          // never the lane's last permit
              && gate_ok;
        } else {
            ok = loads == 0 && warms == 0 && !prep_pending_.load(std::memory_order_acquire)
              && gate_ok;
        }
        if (!ok) return false;
        if (warm_in_flight_.compare_exchange_weak(warms, warms + 1,
                std::memory_order_acq_rel, std::memory_order_acquire))
            return true;
    }
}

void SchedulerDriver::end_warm() {
    // Keep the final counter decrement and notification under the drain's
    // mutex. stop cannot pass the zero predicate until our last member access.
    std::lock_guard lk(mu_);
    warm_in_flight_.fetch_sub(1, std::memory_order_acq_rel);
    wake_pending_.store(true, std::memory_order_release);
    cv_.notify_all();
}

void SchedulerDriver::wake() {
    // Set the predicate flag UNDER mu_ — the same mutex loop() holds while evaluating
    // its wait predicate. Storing it lock-free (as before) let a notify land in the
    // window between the waiter's predicate check and its sleep, so the wake was lost
    // and scheduling stalled until the 5 s reap tick.
    {
        std::lock_guard<std::mutex> lk(mu_);
        wake_pending_.store(true, std::memory_order_release);
    }
    cv_.notify_one();
}

void SchedulerDriver::loop() {
    // Wake at least this often even with no events so reap_terminal() runs
    // on a steady cadence; real work still wakes us immediately via wake().
    constexpr std::chrono::seconds kReapInterval{5};
    bool fusion_pending = false;   // a sub-cap fusion group is accumulating peers
    while (!stop_.load(std::memory_order_acquire)) {
        {
            std::unique_lock lk(mu_);
            // While a fusion group is inside its batch_window_ms, re-check every
            // 20ms so it fires promptly once the window elapses; else steady cadence.
            const auto timeout = (fusion_pending
                                  || tail_pending_.load(std::memory_order_acquire)
                                  || prep_pending_.load(std::memory_order_acquire))
                ? std::chrono::milliseconds(20)
                : std::chrono::duration_cast<std::chrono::milliseconds>(kReapInterval);
            cv_.wait_for(lk, timeout, [this] {
                return wake_pending_.exchange(false, std::memory_order_acq_rel)
                    || stop_.load(std::memory_order_acquire);
            });
            if (stop_.load(std::memory_order_acquire)) break;
        }
        fusion_pending = false;

        auto& wq = WorkQueue::instance();
        // §7.10.7 batch window: hold a generate job for up to batch_window_ms so
        // compatible peers can arrive and fuse with it (operator-tunable in
        // [defaults]/[GPU-<uuid>]; 0 = no wait, fusion is then opportunistic-only).
        //
        // Resolved PER GPU below, beside the op_cap that shares its section. This
        // read used to be defaults()-only while op_cap honoured the per-card
        // override, so `[GPU-<uuid>] batch_window_ms` was parsed, documented and
        // silently fleet-wide -- one of a pair of sibling keys behaving
        // differently, which is worse than neither working.
        auto* g_disp = foxburrow::dispatcher_for_generate();
        // Fleet-level window, for the SOLO-hold further down where no card has
        // been chosen yet. The MAX across cards is the right question there —
        // "could ANY card still want to fuse this?" — because taking defaults()
        // alone would mean a fleet whose only fusing card sets the key under
        // [GPU-<uuid>] never holds a job at all, so that card could never form a
        // batch no matter how it was configured.
        int fleet_window_ms = 0;
        if (g_disp) {
            const auto& df  = g_disp->defaults();
            fleet_window_ms = df.batch_window_ms;
            for (std::size_t i = 0; i < runners_.size(); ++i) {
                fleet_window_ms = std::max(fleet_window_ms,
                    foxburrow::eff_batch_window_ms(
                        g_disp->gpu_config(static_cast<int>(i)), df));
            }
        }
        auto job_wait_ms = [](const std::shared_ptr<Job>& j) -> double {
            auto sa = j->timings().submitted_at;
            if (sa.time_since_epoch().count() == 0) return 1e9;   // unknown → already "old"
            return std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - sa).count();
        };

        // §7.10.7 MICRO-BATCH COALESCING: group pending generates into FUSABLE sets
        // and run each set through ONE batched UNet+VAE pass (FusedGenerateJob), so
        // the fused members never decompose into N separate Stage DAGs. Grouping uses
        // the AUTHORITATIVE generate_params_can_batch() predicate — the exact same
        // §7.10.7 rules the executor's batched forward enforces (model/dims/steps/
        // sampler/scheduler/prediction/zsnr/vae-tiles/lora-stack/vae-override must all
        // match; per-sample seed/prompt/cfg may differ) — NOT a loose string. Only
        // SDXL fuses in v1. Members placed into a fused set are set Running so they
        // leave jobs_needing_decomposition; singletons fall through to normal stages.
        // DEFENCE IN DEPTH, not the primary guard. generate_needs_advanced_cond
        // is total by construction (see pipeline.cpp) — this exists so the NEXT
        // predicate someone adds here cannot kill the scheduler thread. An
        // exception escaping loop() reaches the thread-entry net, which logs
        // "NO further work will be scheduled" and lets the thread exit: every
        // job in the daemon then wedges in Queued until the process restarts.
        // Falling through to normal per-job decomposition is always safe;
        // fusion is an optimisation, never a correctness requirement.
        try {
        if (broker_instance().config().fusion_enabled) {
            std::vector<std::vector<std::shared_ptr<GenerateJob>>> groups;
            for (auto& j : wq.jobs_needing_decomposition()) {
                auto gj = std::dynamic_pointer_cast<GenerateJob>(j);
                if (!gj) continue;
                bool placed = false;
                for (auto& grp : groups) {
                    if (grp[0]->family() == gj->family() &&
                        grp[0]->pinned_gpu() == gj->pinned_gpu() &&   // can't fuse across pins
                        foxburrow::generate_params_can_batch(
                            gj->family(), grp[0]->params(), gj->params())) {
                        grp.push_back(gj);
                        placed = true;
                        break;
                    }
                }
                if (!placed) groups.push_back({gj});
            }
            for (auto& members : groups) {
                if (members.size() < 2) continue;             // nothing to fuse

                // §7.8.6 the fuse width is VRAM-bounded on the TARGET card, so choose
                // that card first: honor a pin, else probe-place a single member.
                int gpu = members[0]->pinned_gpu().value_or(-1);
                if (gpu < 0) {
                    auto probe = scheduler_.place(*members[0], /*quiet=*/true);
                    auto* ppl = std::get_if<Placement>(&probe);
                    if (!ppl || ppl->gpu_index < 0) continue;  // can't place even one
                    gpu = ppl->gpu_index;
                }
                if (gpu < 0 || gpu >= static_cast<int>(runners_.size())) continue;

                // §7.10.7 + §7.8.6 fuse width on THIS card, bounded by BOTH:
                //   • the PER-GPU operator cap — INI batch_max (default 1 = fusion off
                //     until an operator opts in; per-[GPU-<uuid>] override honored),
                //   • the REAL free VRAM ÷ REAL per-sample activation (so a fused
                //     formation is admitted only at a width the card can hold),
                //   • the kMaxFusedWidth hard ceiling.
                // Both knobs resolve through the SHARED eff_* helpers rather than
                // re-spelling `.value_or(defaults())` here. The open-coded copy is
                // how the two drifted: op_cap got the per-card override and
                // window_ms silently did not.
                int op_cap    = 1;
                int window_ms = 0;
                if (g_disp) {
                    const auto& gc = g_disp->gpu_config(gpu);
                    const auto& df = g_disp->defaults();
                    op_cap    = foxburrow::eff_batch_max(gc, df);
                    window_ms = foxburrow::eff_batch_window_ms(gc, df);
                }

                // §7.10.7 BATCH WINDOW: if this group could still grow (below the
                // per-GPU cap) and its oldest member is still inside batch_window_ms,
                // DEFER — give compatible peers time to arrive and join one batch
                // rather than dispatching a narrow batch now.
                if (window_ms > 0 && static_cast<int>(members.size()) < op_cap) {
                    double oldest = 0.0;
                    for (auto& m : members) oldest = std::max(oldest, job_wait_ms(m));
                    if (oldest < window_ms) { fusion_pending = true; continue; }
                }
                // Candidate width: group size capped by the per-GPU operator cap +
                // the hard ceiling. The REAL VRAM bound is then enforced by place()
                // below — FusedGenerateJob::expected_vram_cost is N-wide (weights once
                // + N marginal activations), so the VRAM ledger admits only a width
                // that actually fits; we shrink to the widest that places.
                std::size_t Wmax = std::min<std::size_t>({ members.size(),
                    static_cast<std::size_t>(std::max(1, op_cap)),
                    static_cast<std::size_t>(foxburrow::kMaxFusedWidth) });

                std::shared_ptr<FusedGenerateJob> fused;
                int placed_gpu = -1;
                for (std::size_t W = Wmax; W >= 2; --W) {
                    std::vector<std::shared_ptr<GenerateJob>> sub(
                        members.begin(), members.begin() + static_cast<long>(W));
                    auto cand = std::make_shared<FusedGenerateJob>(
                        "fused-" + sub[0]->id(), sub[0]->family(), sub);
                    cand->set_pinned_gpu(gpu);
                    auto decision = scheduler_.place(*cand);
                    if (auto* pl = std::get_if<Placement>(&decision);
                        pl && pl->gpu_index >= 0 && pl->gpu_index < static_cast<int>(runners_.size())) {
                        fused = cand; placed_gpu = pl->gpu_index; members.resize(W); break;
                    }
                }
                if (!fused) continue;   // even width-2 won't fit → no fusion, decompose normally

                for (auto& m : members) m->set_state(JobState::Running);  // leave decomposition
                if (!runners_[placed_gpu]->try_push(fused)) {
                    for (auto& m : members) m->set_state(JobState::Queued);
                    fusion_pending = true;
                    continue;
                }
                spdlog::info("[batch] fusing {} can_batch generates on cuda:{} (op_cap={})",
                             members.size(), placed_gpu, op_cap);
            }
        }
        } catch (const std::exception& e) {
            spdlog::error("[batch] fusion pass threw ({}) — skipping fusion this "
                          "tick; jobs fall through to normal decomposition", e.what());
        }

        // Composite Jobs that need decomposition into a Stage DAG.
        // Per ARCHITECTURE.md §1.7 + §1.8: when a Generate (composite)
        // Job is submitted, the scheduler calls the family's
        // StageDecomposer::decompose() and admits the resulting DAG to the
        // queue, then individual Stages become Ready and place() as
        // their inputs satisfy.
        // OWNER DOCTRINE (2026-09-01): video-capable hosts prefer taking
        // video jobs FIRST. Video GenerateJobs (LTX / MinimaxH3) live HERE —
        // they decompose, so they never appear in atomic_pending — and this
        // is the head of their pipeline: decomposed earlier means their
        // stages hit the ready pool (already video-first partitioned) and
        // the accept gate's video reservation earlier. Stable, so FIFO holds
        // within each class.
        auto decomp = wq.jobs_needing_decomposition();
        std::stable_partition(decomp.begin(), decomp.end(),
            [](const std::shared_ptr<Job>& j) {
                const auto* g = dynamic_cast<const GenerateJob*>(j.get());
                return g && family_is_video(g->family());
            });
        for (auto& j : decomp) {
            std::shared_ptr<StageDecomposer> pipe;
            auto* gj = dynamic_cast<GenerateJob*>(j.get());
            // §7.10.7 batch window: hold a generate job for batch_window_ms before
            // decomposing it solo, so compatible peers can still arrive and fuse
            // with it instead of it dispatching as a width-1 batch.
            if (gj && fleet_window_ms > 0 && broker_instance().config().fusion_enabled
                && job_wait_ms(j) < fleet_window_ms) {
                fusion_pending = true;
                continue;
            }
            if (gj) {
                pipe = StageDecomposerRegistry::instance().for_family(gj->family());
                if (!pipe) {
                    wq.on_job_failed(*j,
                        "no StageDecomposer registered for the job's family");
                    continue;
                }
            }
            try {
                StageDecomposerCtx ctx{j->id(), j->sched_class()};
                // GenerateJob fans out via its family decomposer; the other composites
                // (upscale / bgremove / caption) self-decompose into their single stage.
                auto stages = gj ? pipe->decompose(*j, ctx)
                                 : j->decompose(ctx);
                // D#6: decompose() ran outside the queue lock; admit_stage_dag re-checks the job's
                // terminal state under mu_ and returns false (installing nothing) if a cancel landed in
                // that window. Only promote to Running when the DAG was actually admitted — otherwise a
                // cancelled composite would be clobbered back to Running with no live stages.
                if (wq.admit_stage_dag(*j, std::move(stages))) {
                    // Job moves from Queued to Running once stages are
                    // admitted; the JobDone event fires when the final
                    // stage marks the Job done. (set_state also refuses a
                    // terminal→Running overwrite, so this is doubly safe.)
                    j->set_state(JobState::Running);
                }
            } catch (const std::exception& e) {
                wq.on_job_failed(*j,
                    std::string("decompose failed: ") + e.what());
            }
        }

        // Atomic Jobs that need placement.
        // §7.3 per-tick solve: place in cross-job priority order — forced-first,
        // then two-phase-urgency descending — under one T_tick, so under GPU
        // contention the most-urgent (premium-tier) job claims the scarce idle
        // card first. Per-GPU value() argmax (residency/speed/spill) stays in place().
        auto atomic_pending = wq.jobs_needing_placement();
        // SLA urgency wait: measure from the STABLE enqueued_at (the bot's queue-entry time, back-dated
        // onto our clock) — NOT the per-claim submitted_at that job_wait_ms uses. A re-claimed job resets
        // submitted_at to "now", which would sort it to the BACK of the urgency order and starve it behind
        // newer work; enqueued_at survives re-claims so its wait grows monotonically and crosses into
        // Forcing. This matches Scheduler::place()'s SLA-wait read (scheduler.cpp) — both urgency sort
        // sites now key on the same stable clock. (job_wait_ms stays on submitted_at for the batch-window
        // fusion logic above, which is deliberately about per-claim freshness, not SLA urgency.)
        auto urgency_wait_ms = [](const std::shared_ptr<Job>& j) -> double {
            const auto ea = j->timings().enqueued_at;
            const auto sa = j->timings().submitted_at;
            const auto anchor = (ea.time_since_epoch().count() != 0) ? ea : sa;
            if (anchor.time_since_epoch().count() == 0) return 1e9;   // unstamped → already "old"
            return std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - anchor).count();
        };
        std::stable_sort(atomic_pending.begin(), atomic_pending.end(),
            [&](const std::shared_ptr<Job>& a, const std::shared_ptr<Job>& b) {
                const double wa = urgency_wait_ms(a), wb = urgency_wait_ms(b);
                const auto ua = broker_instance().urgency(wa, a->service_tier(), a->urgency_budget_ms());
                const auto ub = broker_instance().urgency(wb, b->service_tier(), b->urgency_budget_ms());
                if (ua.force != ub.force) return ua.force;        // forced classes first
                if (ua.bonus_ms != ub.bonus_ms) return ua.bonus_ms > ub.bonus_ms;
                // bonus_ms SATURATES at max the moment a job is forced, so every forced
                // job ties here — which let a premium that just breached its 2 min budget
                // leap a free job that had been starving far longer. Break the tie by real
                // wait: the most over-budget job goes next. Without this the burrow does not
                // take a long-starved job any more seriously than a freshly-forced one.
                // (No video tiebreak here — video GenerateJobs DECOMPOSE and
                // never enter atomic_pending; the audited first attempt at a
                // video-first ordering on this path was unreachable. The real
                // ordering lives at the decomposition loop, where video jobs
                // actually queue.)
                return wa > wb;
            });
        for (auto& j : atomic_pending) {
            auto decision = scheduler_.place(*j);
            if (auto* p = std::get_if<Placement>(&decision)) {
                if (p->gpu_index >= 0
                    && p->gpu_index < static_cast<int>(runners_.size())) {
                    if (!runners_[p->gpu_index]->try_push(j)) {
                        fusion_pending = true;
                        continue;
                    }
                    events_.publish(JobAssigned{j->id(), p->gpu_index, j->attempt_id()});
                } else {
                    wq.on_job_failed(*j,
                        "no runner for gpu " + std::to_string(p->gpu_index));
                }
            } else if (auto* r = std::get_if<RejectReason>(&decision)) {
                if (r->transient) {
                    // One-task-per-GPU: no free card right now. Leave the job
                    // needing placement and retry on the next GpuReady/tick — do
                    // NOT fail it out (it's placeable, just not this instant).
                    spdlog::debug("scheduler: job {} deferred: {}", j->id(), r->text);
                    continue;
                }
                // Not placeable on this burrow. FAIL it immediately (no
                // delay, no silent drop) so makefoxsrv is told and can
                // re-route to a different burrow. on_job_failed publishes
                // JobFailed{error_class} which the bot consumes to re-queue.
                spdlog::warn("scheduler: job {} not placeable: {}",
                              j->id(), r->text);
                wq.on_job_failed(*j, r->text);
            }
        }

        // §S.2 stage-pool-exec is the ONLY stage-execution path: lazy whole-DAG ACCEPT,
        // the per-burrow ReadyPool (ALL stage types — head/denoise/tail), residency-aware
        // CLAIM-drain, and TailDrain. The legacy push-style ready-stage loop and its opt-in
        // flag were removed 2026-06-20 (all-stage intra-burrow mobility pivot, §S.1.6).
        run_stage_pool_tick(wq);
        // Host warmer: start any map/hint read a freed cpu_load permit now
        // allows. Returns immediately when nothing is pending; never blocks.
        if (auto* d = dispatcher_for_generate()) d->host_warmer().pump();

        // §7.10 SPECULATION pre-warm EXECUTION lives in the status tick
        // (http_server StatusBroadcaster::loop), which has the dispatcher/registry
        // needed to resolve the model family and submit the synthetic warm job.

        // §7.2.2 ACCEPT/CLAIM gate cleanup: release the accept-gate entry for every
        // terminal job so states_ can't grow unbounded (the audit's gate-leak fix).
        // Bounded — terminal jobs live only until reap_terminal() below removes them;
        // release() is an idempotent erase, so re-visiting an already-freed key no-ops.
        {
            auto& gate = broker_instance().accept_gate();
            for (auto st : {JobState::Done, JobState::Failed, JobState::Cancelled})
                for (auto& j : wq.list_jobs(st))
                    gate.release(j->id());
        }

        // Reclaim terminal jobs + their stages + StageBus slots once they
        // have aged past the metadata TTL (bounds jobs_/stages_/slots_).
        wq.reap_terminal(reap_ttl_);
        // Force-fail jobs wedged in Assigned/Running past the deadline so a
        // hung stage can't leak its main_lane slot for process life (the
        // "stuck Maltose 0%" symptom). Logged so the recovery is visible.
        if (const std::size_t reaped = wq.reap_stalled(stall_deadline_)) {
            spdlog::warn("scheduler driver: stall watchdog force-failed {} "
                         "wedged job(s) (deadline {}s) — lane(s) released",
                         reaped, stall_deadline_.count());
        }
        // Drop demand labels whose window has fully expired (bounds q_).
        DemandTracker::instance().prune_all();

        // CO-TENANT RECONCILIATION used to happen here, by re-deriving the
        // budget on a timer. It is gone, and nothing replaces it, because
        // available_bytes() now tracks a co-tenant on its own: it folds a FRESH
        // cudaMemGetInfo on every call with no startup offset, so a co-tenant
        // taking or releasing VRAM moves the number immediately and
        // symmetrically. The old path additionally re-armed the allocator memory
        // fence on each re-anchor -- a hard, sticky cap -- which is what made
        // 1,639 allocations throw in 110 minutes on cards that were mostly free.
    }
    spdlog::info("scheduler driver: stopped");
}


// §S.2 stage-pool-exec tick — the LIVE, only execution path (the all-stage-mobility cutover removed
// the push loop). Lazy whole-DAG ACCEPT per a ready stage's parent job (-> one home GPU pin for
// latent-locality), role-partition (Head + Denoise -> ReadyPool [all-stage mobile, placed residency-
// aware by the CLAIM-drain below], TailDrain -> TailDrainGrouper [component-grouped, residency-placed],
// Atomic -> local-staple on home), CLAIM-drain each GPU (epoch-guarded CAS), then flush tail buckets.
// The ACCEPT FeasibilityPredicate does op-deny + quarantine + byte-fit-after-eviction (full reclaimable
// as the denominator; the §7.4.1 per-D evictable tiers are the switch-cost-residency refinement, still
// deferred). attempt_epoch = enqueued_epoch is an intra-burrow arbitration counter (which GPU pulls a
// pooled stage); the bot's cross-host exactly-once / double-denoise fence is g_claim_fence (full
// Epoch{gen,seq}). soft VRAM reservation: firm_pin marks the boundary.
// Off-GPU CPU LoRA host-bake, run on an owned bake-lane thread (NOT a GpuRunner). Mirrors the GpuRunner
// stage body — load-context + timing + on_stage_complete (so the LOAD_LORA/BAKE_LORA rows fire and
// text_encode is promoted) — but issues NO GPU calls (no set_busy / bump_pending / set_ready), so the home
// card stays Idle during the bake and the scheduler fills it with unrelated work. The bake is pure CPU;
// `home` feeds only the timing row's gpu_index + the load context (telemetry/locality).
void SchedulerDriver::run_prep_on_cpu(const std::shared_ptr<Stage>& s) {
    auto& wq = WorkQueue::instance();
    int home = 0;
    std::uint64_t attempt_id = 0;
    if (auto pj = wq.get_job_for_stage(s->id())) {
        attempt_id = pj->attempt_id();
        const int h = pj->home_gpu();
        if (h >= 0) home = h;
    }
    torch::NoGradGuard no_grad;
    // gpu_index = -1 (CPU sentinel) on the load-context + StageStarted so the LOAD_* / job_event /
    // queue_stages rows surface this work as "CPU" — a prep touches no card. `home` is used ONLY to
    // hand s->run a valid Gpu& for API symmetry (the bake/load is pure CPU and ignores it) + locality.
    set_stage_load_context(s->job_id(), s->id(), -1, attempt_id);
    set_stage_model(s->model_ref().label);
    // Honour the terminal refusal, as GpuRunner does. A cancel can flip this
    // stage terminal between placement and here; running it anyway burns a
    // scarce CPU bake/load permit for the full duration of a bake nobody is
    // waiting on — and the permit is the whole point of the lane being bounded.
    if (!s->set_state(StageState::Running)) {
        spdlog::info("[prep] stage {} (job {}) went terminal before run-start "
                     "— skipping", s->id(), s->job_id());
        clear_stage_load_context();
        return;
    }
    wq.on_stage_started(s->id(), -1);
    try {
        Lane& g = Gpus::instance().lane(home);   // passed for API symmetry; the prep ignores it (pure CPU)
        // A prep touches no card, so no Gpu::Occupancy -- but it IS CPU work,
        // and the CPU meter needs to know whose thread this is: its LOAD_LORA /
        // BAKE_LORA child rows carry this stage's id and get its CPU energy.
        CpuMeter::Scope _cpu(s->id());
        s->run(g, bus_);
        // No publish_stage_timing for the prep stage itself: its pure-compute time is ~0 (the whole bake
        // is billed to its LOAD_LORA + BAKE_LORA child rows by the LoraBakeScope during s->run), and
        // "sdxl_bake" has no StageKind — a row would be a noise UNKNOWN (and a new kind would need a
        // queue_stages ENUM migration). The bake fully surfaces via those child rows.
        clear_stage_load_context();
        wq.on_stage_complete(s->id());
    } catch (const std::exception& e) {
        clear_stage_load_context();
        spdlog::error("bake-prep stage {} failed: {}", s->op_tag(), e.what());
        wq.on_stage_failed(s->id(), std::string("bake-prep: ") + e.what());
    }
}

std::set<int> SchedulerDriver::video_aware_blocked(const JobId& job) const {
    auto& wq = WorkQueue::instance();
    auto is_video = [&wq](const JobId& j) -> bool {
        auto pj = wq.get_job(j);
        if (!pj) return false;
        if (const auto* gj = dynamic_cast<const foxburrow::GenerateJob*>(pj.get()))
            return family_is_video(gj->family());
        return false;
    };
    auto dev_of = [](std::size_t bg) {
        return foxburrow::Gpus::instance().lane(static_cast<int>(bg)).card().cuda_index();
    };
    const bool job_video = is_video(job);
    std::set<int> blocked, my_devs, exclusive_devs;
    for (std::size_t bg = 0; bg < active_job_.size(); ++bg) {
        if (active_job_[bg].empty()) continue;
        const int dev = dev_of(bg);
        if (active_job_[bg] == job) { my_devs.insert(dev); continue; }
        blocked.insert(static_cast<int>(bg));                 // base per-lane hold
        // A video HOLDER owns its whole physical card; and a video PLACER needs a
        // whole card, so any other-job card is off-limits to it.
        if (job_video || is_video(active_job_[bg])) exclusive_devs.insert(dev);
    }
    if (!exclusive_devs.empty())
        for (std::size_t bg = 0; bg < active_job_.size(); ++bg) {
            const int dev = dev_of(bg);
            if (exclusive_devs.count(dev) && !my_devs.count(dev))
                blocked.insert(static_cast<int>(bg));         // sibling lanes of an owned card
        }
    return blocked;
}

void SchedulerDriver::recommit_on_take_(int lane, const JobId& job) {
    if (!foxburrow::Gpus::initialised()) return;
    if (lane < 0
        || lane >= static_cast<int>(foxburrow::Gpus::instance().lane_count()))
        return;
    // MOVE, never accumulate (owner-visible bounce storm 2026-09-01):
    // leaving the old card's entry in place double-charged the model on two
    // cards for the job's whole life, inflating every card's distinct-model
    // sum until the byte gate read "full" fleet-wide and the accept
    // terminal bounced 4-5%% of peak jobs "refused everywhere".
    //
    // Ordering is LOAD-BEARING, both halves (gate #5):
    //  - COMMIT-FIRST: dst holds the charge before any release, so a moving
    //    job is never zero-charged mid-move — a concurrent advert/byte-gate
    //    read errs conservative, never over-admits (CL-A blessing).
    //  - RELEASE-ELSEWHERE UNCONDITIONALLY (CL-A1 blocker): the old
    //    "committed on dst => done" early return let the post-terminal
    //    same-id resubmit path regenerate the double-charge — a bounced
    //    job's fresh life commits on card B at accept while card A's stale
    //    entry survives the sweeps (the id reads ALIVE), and the guard then
    //    skipped the release for the job's entire second life. Refresh the
    //    destination identity too: CPU preparation may have resolved it since
    //    the original conservative commitment.
    auto& gpus = foxburrow::Gpus::instance();
    auto& dst  = gpus.lane(lane).card();
    {
        auto pj = WorkQueue::instance().get_job(job);
        if (pj) {
            // Same identity derivation as the accept path
            // (co_resident_admit), so the byte gate's distinct-model math
            // sees one consistent key.
            std::string fam;
            switch (pj->kind()) {
                case foxburrow::JobKind::Upscale:  fam = "upscale";  break;
                case foxburrow::JobKind::Bgremove: fam = "bgremove"; break;
                case foxburrow::JobKind::Caption:  fam = "vlm";      break;
                default: break;
            }
            std::string model = committed_model_identity(*pj);
            if (const auto* gj =
                    dynamic_cast<const foxburrow::GenerateJob*>(pj.get())) {
                fam = std::string(foxburrow::family_to_string(gj->family()));
            }
            if (!fam.empty()) {
                if (model.empty()) model = fam;
                dst.commit_job(job, 0, fam, model);
            }
        }
    }
    // Release elsewhere only once dst actually holds the charge (a job we
    // could not identify keeps its old entry — conservative, never zero).
    if (!dst.job_committed(job)) return;
    for (std::size_t l = 0; l < gpus.lane_count(); ++l) {
        auto& c = gpus.lane(static_cast<int>(l)).card();
        if (c.cuda_index() == dst.cuda_index()) continue;
        if (c.job_committed(job)) c.release_job(job);
    }
}

void SchedulerDriver::reconcile_video_states(WorkQueue& wq) {
    if (!foxburrow::Gpus::initialised()) return;
    auto& gpus = foxburrow::Gpus::instance();
    // 1) DEMANDED video families — probe where video ACTUALLY queues
    //    (jobs_needing_decomposition, the e55b16b lesson: the other probe
    //    locations were dead code) + the pool + live commitments.
    std::set<ModelFamily> demanded;
    for (const auto& j : wq.jobs_needing_decomposition())
        if (const auto* gj = dynamic_cast<const foxburrow::GenerateJob*>(j.get());
            gj && family_is_video(gj->family()))
            demanded.insert(gj->family());
    // SM-1 (rollout audit, CRITICAL): a queued video job spends nearly its
    // whole pre-accept life in NONE of the other probes — decomposition runs
    // before this tick, pool admit is post-accept, commitment is post-accept.
    // Without this scan the IMAGE->DRAINING edge never fires for a single
    // arriving video job (the accept-defer spins forever) and the VIDEO exit
    // collapses the state the same call promotion created. Any non-terminal,
    // un-homed video GenerateJob IS demand.
    for (const auto& j : wq.list_jobs()) {
        if (!j || j->home_gpu() >= 0) continue;
        const auto st = j->state();
        if (st == JobState::Done || st == JobState::Failed
            || st == JobState::Cancelled) continue;
        if (const auto* gj = dynamic_cast<const foxburrow::GenerateJob*>(j.get());
            gj && family_is_video(gj->family()))
            demanded.insert(gj->family());
    }
    for (const auto& ps : ready_pool_.all_claimable())
        if (ps.stage && family_is_video(ps.stage->model_ref().family))
            demanded.insert(ps.stage->model_ref().family);
    // A committed video job is demand for ITS card until it finishes.
    std::map<int, std::set<ModelFamily>> committed_video;   // dev -> families
    std::map<int, bool> image_live;                          // dev -> image gen live
    std::set<int> devs;
    for (std::size_t l = 0; l < gpus.lane_count(); ++l) {
        auto& c = gpus.lane(static_cast<int>(l)).card();
        devs.insert(c.cuda_index());
        for (const auto& [cf, cm] : c.committed_slots()) {
            (void)cm;
            const auto f = family_from_string(cf);
            if (f == ModelFamily::Unknown) continue;
            if (family_is_video(f)) {
                committed_video[c.cuda_index()].insert(f);
                demanded.insert(f);
            }
            // SM-3: image commitments do NOT gate the drain. A commitment is
            // an accept-time book entry that survives cross-card requeues, so
            // testing it held a physically idle card DRAINING for the whole
            // stall window and then torched a job progressing elsewhere.
            // OCCUPANCY (active_job_ below) is the drain condition; a
            // committed image job between stages places its next stage on
            // another card — the state gate's committed-job exemption applies
            // in DRAINING only, never VIDEO (see co_resident_admit).
        }
        if (!active_job_[l].empty())
            if (auto pj = wq.get_job(active_job_[l]))
                if (const auto* gj = dynamic_cast<const foxburrow::GenerateJob*>(pj.get());
                    gj && !family_is_video(gj->family()))
                    image_live[c.cuda_index()] = true;
    }
    // Capability: can this card run family F's defining stage? The op-deny
    // map is the authority — no hardcoded per-host lists; h3-glucose-only
    // and the utility-card exclusions fall out of the INI.
    auto lane_for_dev = [&](int dev) -> int {
        for (std::size_t l = 0; l < gpus.lane_count(); ++l)
            if (gpus.lane(static_cast<int>(l)).card().cuda_index() == dev)
                return static_cast<int>(l);
        return -1;
    };
    auto dev_runs = [&](int dev, ModelFamily f) -> bool {
        const int l = lane_for_dev(dev);
        if (l < 0) return false;
        const auto* tr = foxburrow::FamilyRegistry::instance().find(f);
        return tr && tr->defining_stage
            && foxburrow::gpu_op_allowed(l, tr->defining_stage);
    };
    auto video_cap_count = [&](int dev) {
        int n = 0;
        for (const ModelFamily vf : kVideoFamilies)
            if (dev_runs(dev, vf)) ++n;
        return n;
    };
    // 2) DRAINING -> VIDEO promotion (in-flight image finished; bytes freed)
    //    + the wedge backstop (owner ladder R2): an image job that outlives
    //    the daemon's own stall bound while a video job waits gets torched —
    //    progress-guarded by the ledger, kills are OOM-worded retryable,
    //    NEVER cancel.
    std::set<int> promoted_this_call;   // one-tick exit grace (SM-1 belt)
    // Promotion bookkeeping, shared by both enter_video sites:
    //  - SM-2-EPOCH-RATCHET: draining_ms restarts per drain instance (the CAS
    //    restamps video_state_since_ms_), so the torch-window epoch restarts
    //    at 1 while the stored max only grew — without the erase, a card that
    //    once torched at epoch K could not torch again until a later drain
    //    stalled K windows deep. The window bound is per drain INSTANCE.
    //  - SM-3-STALE-COMMIT-WAIT: promotion happens only with no image job
    //    ACTIVE here, but a migrated live image job's accept-book commitment
    //    survives on this card and its working set poisons the byte gate —
    //    an arriving h3 was refused on its own freshly-drained idle card for
    //    the image job's whole remaining runtime. The commitment is released
    //    at promotion: the job is real, its bytes are not on THIS card any
    //    more, and its remaining stages place elsewhere (VIDEO gate).
    auto promote = [&](int dev, const char* why) {
        promoted_this_call.insert(dev);
        last_drain_torch_epoch_.erase(dev);
        auto& pc = gpus.card(dev);
        for (const auto& jid : pc.committed_jobs()) {
            auto pj = wq.get_job(jid);
            if (!pj) continue;
            const auto st = pj->state();
            if (st == JobState::Done || st == JobState::Failed
                || st == JobState::Cancelled) continue;   // sweep handles these
            const auto* gj = dynamic_cast<const foxburrow::GenerateJob*>(pj.get());
            if (!gj || family_is_video(gj->family())) continue;
            pc.release_job(jid);
            spdlog::info("[card-state] dev={} released stale image commitment "
                         "of live job {} at promotion (its stages run "
                         "elsewhere; byte gate must not charge this card)",
                         dev, jid);
        }
        spdlog::info("[card-state] dev={} DRAINING -> VIDEO ({})", dev, why);
    };
    for (int dev : devs) {
        auto& c = gpus.card(dev);
        if (c.video_state() != Gpu::CardVideoState::Draining) continue;
        if (image_live[dev] && stall_deadline_.count() > 0
            && c.draining_ms() >
                   std::chrono::duration_cast<std::chrono::milliseconds>(
                       stall_deadline_).count()) {
            // C3 windowing lives HERE, not in the ledger: the driver's own
            // per-tick sweep erases a stamp keyed to the synthetic
            // "card-drain" id (its job is never live in the queue), so the
            // ledger's futility proof cannot bound this path — SM-2. One
            // torch per stall window, tracked driver-locally.
            const int epoch = static_cast<int>(
                c.draining_ms() /
                std::max<std::int64_t>(
                    1, std::chrono::duration_cast<std::chrono::milliseconds>(
                           stall_deadline_).count()));
            auto it_e = last_drain_torch_epoch_.find(dev);
            const bool fresh_window =
                it_e == last_drain_torch_epoch_.end() || epoch > it_e->second;
            if (fresh_window
                && !foxburrow::TorchLedger::instance().owner_live(dev)
                && foxburrow::TorchLedger::instance().request(
                       dev, JobId{"card-drain"},
                       "drain:" + std::to_string(dev), {epoch, 0})) {
                // C2: torch with the demanded family's defining stage so
                // job-scarcity math protects video peers and kills image.
                // SM-4: an unknown drain family falls back to any video
                // family THIS card runs (drain semantics = single-capable
                // work waits here), never to a literal that may not be
                // capability-known and would invert the scarcity math.
                const auto* tr = foxburrow::FamilyRegistry::instance().find(
                    drain_for_.count(dev) ? drain_for_[dev]
                                          : ModelFamily::Unknown);
                if (!(tr && tr->defining_stage))
                    for (const ModelFamily vf : kVideoFamilies)
                        if (dev_runs(dev, vf)) {
                            tr = foxburrow::FamilyRegistry::instance().find(vf);
                            break;
                        }
                bool torch_denied = false;
                (void)foxburrow::torch_card(
                    dev, JobId{"card-drain"},
                    tr && tr->defining_stage ? std::string(tr->defining_stage)
                                             : std::string("dit_sample"),
                    &torch_denied);
                // Stamp AFTER, and only on a real torch (gate #5 B2): burning
                // the epoch on a cooldown denial cost a waiting video job the
                // WHOLE next stall window — up to +300s — for a torch that
                // never happened. A denial retries next tick until the
                // cooldown passes, then torches and stamps.
                if (!torch_denied) {
                    last_drain_torch_epoch_[dev] = epoch;
                    spdlog::warn("[card-state] dev={} DRAINING past "
                                 "stall_deadline with image still live — "
                                 "TORCHED (owner ladder R2)", dev);
                } else {
                    // The ledger stamped {epoch,0} at grant; without this
                    // cancel the same-stamp de-dup refused every retry until
                    // the NEXT 300s epoch — the exact wait B2 exists to kill.
                    foxburrow::TorchLedger::instance().cancel(
                        dev, JobId{"card-drain"},
                        "drain:" + std::to_string(dev), {epoch, 0});
                }
                foxburrow::VideoPreemption::instance().disarm(dev);
                foxburrow::TorchLedger::instance().release(dev, JobId{"card-drain"});
            }
        }
        if (!image_live[dev] && c.enter_video())
            promote(dev, "image drained");
    }
    // 3) IMAGE -> DRAINING edge, per unserved demanded family, b902dda order
    //    (toward the most video-specialized card, fewest committed jobs).
    for (const ModelFamily f : demanded) {
        bool served = false;
        for (int dev : devs) {
            const auto st = gpus.card(dev).video_state();
            if ((st == Gpu::CardVideoState::Draining
                 || st == Gpu::CardVideoState::Video)
                && dev_runs(dev, f)) { served = true; break; }
        }
        if (served) continue;
        int best = -1;
        int best_caps = std::numeric_limits<int>::max();
        std::size_t best_jobs = std::numeric_limits<std::size_t>::max();
        for (int dev : devs) {
            auto& c = gpus.card(dev);
            if (c.power_status() != Gpu::Power::Online) continue;
            if (c.video_state() != Gpu::CardVideoState::Image) continue;
            if (!dev_runs(dev, f)) continue;
            const int vc = video_cap_count(dev);   // fewest = most specialized
            const std::size_t nj = c.committed_jobs().size();
            if (vc < best_caps || (vc == best_caps && nj < best_jobs)) {
                best = dev; best_caps = vc; best_jobs = nj;
            }
        }
        if (best >= 0 && gpus.card(best).begin_draining()) {
            drain_for_[best] = f;
            spdlog::warn("[card-state] dev={} IMAGE -> DRAINING for {} "
                         "(0 image slots advertised; in-flight image will finish)",
                         best, family_to_string(f));
            // Idle card: promote in the same tick — no latency added.
            if (!image_live[best] && gpus.card(best).enter_video())
                promote(best, "card was idle");
        }
    }
    // 4) VIDEO -> IMAGE exit: no demand this card serves + no sticky batch.
    for (int dev : devs) {
        auto& c = gpus.card(dev);
        if (c.video_state() != Gpu::CardVideoState::Video) continue;
        // One-tick grace: never exit a state this same invocation created —
        // the accept loop has not run yet, so the deferred video job that
        // triggered the drain has had zero chance to claim the card (SM-1's
        // promote-then-exit collapse).
        if (promoted_this_call.count(dev)) continue;
        if (!committed_video[dev].empty()) continue;   // a video job still owns it
        bool wanted = false;
        for (const ModelFamily f : demanded)
            if (dev_runs(dev, f)) { wanted = true; break; }
        if (wanted) continue;
        bool sticky = false;   // the 94880a9 predicate, reused as-is
        if (auto it = video_batch_.find(dev);
            it != video_batch_.end() && it->second.family >= 0
            && runtime_tuning().video_model_sticky_jobs > 0) {
            const auto warm = static_cast<ModelFamily>(it->second.family);
            for (const auto& ps : ready_pool_.all_claimable())
                if (ps.stage && ps.stage->model_ref().family == warm) {
                    sticky = true; break;
                }
            sticky = sticky
                  && it->second.count < runtime_tuning().video_model_sticky_jobs
                  && (sched_steady_ms() - it->second.start_ms)
                         < runtime_tuning().video_model_sticky_ms;
        }
        if (!sticky && c.exit_video()) {
            drain_for_.erase(dev);
            spdlog::info("[card-state] dev={} VIDEO -> IMAGE "
                         "(video queue empty, no sticky batch)", dev);
        }
    }
}

void SchedulerDriver::run_stage_pool_tick(WorkQueue& wq) {
    reconcile_video_states(wq);
    prep_pending_.store(false, std::memory_order_release);  // recomputed below: true iff a prep defers
    // §B2 accept_pins_ IS DERIVED FROM THE QUEUE, NOT MAINTAINED BY UNDOS
    // (round-6 audit). The undo sweeps below key on the terminal Job OBJECT,
    // but WorkQueue::submit replaces a terminal entry with a fresh Job on a
    // same-id re-submit (the bot re-claims after a reap_stalled failure,
    // and the driver is not woken by JobFailed, so the sweep can run a tick
    // later): the old object is gone from jobs_, the new one has home -1,
    // and the accept bump leaked for process life (+6 GiB phantom pressure
    // per recurrence on the wedging card). Rebuilding from the live jobs —
    // accepted (home >= 0) and not yet firmed — is the same queue-derived
    // discipline the commitment reconcile uses, and is exact whatever
    // happened between ticks. The immediate `++` at ACCEPT and the `--` at
    // first CLAIM stay: they keep the counter accurate WITHIN a tick, where
    // several accepts must not pick the same home. home_gpu_/pin_firmed_
    // are written only on this thread.
    accept_pins_.assign(runners_.size(), 0);
    for (auto st : {JobState::Queued, JobState::Assigned, JobState::Running}) {
        for (auto& pj : wq.list_jobs(st)) {
            if (!pj) continue;
            const int h = pj->home_gpu();
            if (h >= 0 && !pj->pin_firmed() && h < static_cast<int>(accept_pins_.size()))
                ++accept_pins_[h];
        }
    }
    // §S.2 withdraw-on-terminal: a job that went Done/Failed/Cancelled (or was reaped) must not
    // leave orphaned pooled denoise stages / tail buckets / a stale home pin behind (pool leak).
    for (const auto& jid : ready_pool_.pooled_jobs()) {
        auto pj = wq.get_job(jid);
        if (!pj || pj->state() == JobState::Done || pj->state() == JobState::Failed
                || pj->state() == JobState::Cancelled) {
            for (const auto& sid : ready_pool_.withdraw_job(jid))
                events_.publish(StageWithdrawn{sid, jid});
            tail_grouper_.drop_job(jid);
            if (pj) {
                const int h = pj->home_gpu();
                // (No accept_pins_ decrement here: the counter is rebuilt from
                // the live queue at the top of the tick, which already
                // excludes this terminal job — round-6.)
                // Co-residency commitment dies with the pin, and for the same
                // reason the accept bump does: a job that never reached the
                // active-job hold (its first ready stage was a CPU Prep) would
                // otherwise hold budget on this card forever.
                if (h >= 0 && foxburrow::Gpus::initialised()
                    && h < static_cast<int>(foxburrow::Gpus::instance().lane_count()))
                    foxburrow::Gpus::instance().lane(h).card().release_job(jid);
                pj->release_pin();
            }
        }
    }
    // §B2 accept-pin leak fix: the pooled-jobs sweep above ONLY reaches a terminal job that still has a
    // live ready_pool_ entry. A job whose ACCEPTED root never reached the pool — its first ready stage is
    // a Prep (sdxl_bake / *_load → CPU lane, NOT admitted to ready_pool_) — gets accept_pins_[home]++ at
    // ACCEPT but is invisible to pooled_jobs(); if it then goes terminal (the prep fails, or a WS/REST
    // cancel / GpuOffline lands) BEFORE any Head/Denoise is pooled and firms the pin, its accept bump is
    // never undone. The phantom bump permanently inflates that GPU's accept pressure (~6 GiB each,
    // home-pressure scorer), biasing placement off the card and eventually wedging admission. Sweep the
    // terminal jobs directly and undo any still-un-firmed accept bump. release_pin() zeroes home_gpu so
    // this is idempotent across ticks (a re-visit sees home_gpu<0 and skips) and disjoint from the pooled
    // sweep above (which already release_pin()'d the jobs it handled). The accept bump itself is no
    // longer undone here: accept_pins_ is rebuilt from the live queue at the top of every tick
    // (round-6), so a terminal job — even one whose object was replaced by a same-id re-submit —
    // simply stops being counted. This sweep only releases the pin.
    for (auto st : {JobState::Done, JobState::Failed, JobState::Cancelled}) {
        for (auto& pj : wq.list_jobs(st)) {
            if (!pj) continue;
            const int h = pj->home_gpu();
            if (h < 0) continue;   // already released (pooled sweep, or a prior tick of this sweep)
            pj->release_pin();
        }
    }

    // Release a GPU's active-job hold once that job is terminal or gone (its whole
    // pipeline is finished/failed/cancelled), so the next accepted job can take the
    // card. This is the only place a hold is released because the job went TERMINAL,
    // and a card stays owned by its job across the gaps between its stages (incl.
    // while the job runs a CPU prep) — which is what prevents another job from
    // interleaving onto a busy card. It is NOT the only place active_job_ is cleared:
    // take_card() releases the job's PREVIOUS card whenever a mobile stage moves it
    // (reached from the atomic path, the pooled claim and the tail-drain flush), and
    // three sites clear a hold while the job is still live — the atomic-stage and
    // pooled-claim deadlock-breaks, and the host-limbo evacuation (which is why the
    // "owned across the gaps" inference does not hold for a job parked on the host).
    for (std::size_t g = 0; g < active_job_.size(); ++g) {
        if (active_job_[g].empty()) continue;
        auto pj = wq.get_job(active_job_[g]);
        if (!pj || pj->state() == JobState::Done || pj->state() == JobState::Failed
                || pj->state() == JobState::Cancelled) {
            // Release the co-residency commitment with the active-job hold. A
            // commitment that outlives its job would shrink the card's
            // admissible budget permanently -- the same leak class as the
            // accept_pins_ undo above, and the reason release is driven from the
            // terminal sweep rather than from any one completion path.
            if (foxburrow::Gpus::initialised()
                && g < foxburrow::Gpus::instance().lane_count())
                foxburrow::Gpus::instance().lane(static_cast<int>(g)).card()
                    .release_job(active_job_[g]);
            active_job_[g].clear();
        }
    }
    // ---- RECONCILE the co-residency commitments against the queue ---------
    //
    // The per-type cap (`max_parallel = sdxl:4`) counts commitments, and a
    // commitment that outlives its job does not degrade gracefully: it closes
    // the card for that type PERMANENTLY. Measured twice while getting this
    // right -- both GPUs at 0% utilisation, nothing running, and "sdxl at its
    // per-type limit (4 running, max_parallel 4)" every 5 s forever.
    //
    // Releasing on each job's terminal transition cannot be made airtight, and
    // the second measurement is what proved it. The release has to fire on the
    // card the job was ADMITTED to, but a mobile stage moves the job and
    // take_card() hands the previous card's hold back, so by the time the job
    // is terminal nothing remembers where its commitment lives. Widening the
    // release to every card fixed that and still left a hole: the sweeps can
    // only see jobs the workqueue still HOLDS, and a job reaped between two
    // driver ticks is terminal in a queue that has already forgotten it.
    //
    // So stop chasing the moment a job dies and ask the opposite question: is
    // this commitment's job still alive? A commit whose id is not a live job is
    // dead by definition, whatever path it took to get there. That makes the
    // counter DERIVED from the queue rather than maintained alongside it --
    // the same discipline the arena applies to residency, for the same reason:
    // two records that must be kept in step eventually are not.
    //
    // Cost is one hash lookup per commitment per tick, and a card holds at most
    // a handful.
    if (foxburrow::Gpus::initialised()) {
        auto& gpus = foxburrow::Gpus::instance();
        for (std::size_t l = 0; l < gpus.lane_count(); ++l) {
            auto& card = gpus.lane(static_cast<int>(l)).card();
            for (const auto& jid : card.committed_jobs()) {
                auto pj = wq.get_job(jid);
                const bool dead = !pj
                    || pj->state() == JobState::Done
                    || pj->state() == JobState::Failed
                    || pj->state() == JobState::Cancelled;
                if (dead) card.release_job(jid);
                else if (const auto* generate = dynamic_cast<const GenerateJob*>(pj.get());
                         generate && generate->params().prepared_sdxl) {
                    // CPU prep publishes metadata before making its successor
                    // Ready. Refresh already-owned commitments on this thread;
                    // unresolved-to-exact can only reduce conservative charging.
                    card.commit_job(jid, 0, "sdxl", committed_model_identity(*pj));
                }
            }
        }
        // Torch-ledger reconcile (audit C8): a dead beneficiary must not
        // hold a card's torch grant, and stamp history for terminal jobs
        // is garbage.
        foxburrow::TorchLedger::instance().sweep([&](const JobId& jid) {
            auto pj2 = wq.get_job(jid);
            return !pj2 || pj2->state() == JobState::Done
                || pj2->state() == JobState::Failed
                || pj2->state() == JobState::Cancelled;
        });
    }

    // Terminal jobs must also leave host limbo, or a job that died while parked
    // would suppress a slot for the life of the process.
    {
        std::lock_guard<std::mutex> lk(limbo_mu_);
        for (auto it = limbo_jobs_.begin(); it != limbo_jobs_.end(); ) {
            auto pj = wq.get_job(*it);
            if (!pj || pj->state() == JobState::Done || pj->state() == JobState::Failed
                    || pj->state() == JobState::Cancelled) it = limbo_jobs_.erase(it);
            else ++it;
        }
    }

    // (The ReadyPool::refloat_requeued() sweep that used to run here is DELETED —
    // it could never find anything. It looked for entries in ClaimStatus::Claimed,
    // and try_claim has exactly one caller, whose branch ends in an unconditional
    // ready_pool_.withdraw() that ERASES the entry. So no PooledStage ever
    // persists as Claimed across a tick, the filter skipped every entry, and it
    // returned 0 every time.
    //
    // Re-queue after an unrecoverable OOM does work, by a different route:
    // requeue_stage sets the stage Ready, ready_stages() picks it up on the next
    // tick, and the admit sweep below re-admits it — admit is idempotent.)

    // §5.2 whole-queue ordering (MUST 4 remainder): the snapshot is
    // considered in the SAME class order as the ReservationBook's pump —
    // video-class jobs (atomic, multi-stage, priciest to bounce) ahead of
    // image work, stable within a class so arrival order still rules peers.
    // Without this the accept gate admitted in arrival order while the book
    // granted in class order, and the two disagreed exactly at saturation.
    auto ready_snapshot = wq.ready_stages();
    std::stable_partition(
        ready_snapshot.begin(), ready_snapshot.end(),
        [](const std::shared_ptr<Stage>& st) {
            const auto f = st->model_ref().family;
            return f == ModelFamily::LTX || f == ModelFamily::Anima ||
                   f == ModelFamily::MinimaxH3;
        });

    // The per-tick video_demand/video_reserved/kVideoReserveMs hysteresis is
    // GONE: the card-state machine (reconcile_video_states) is a latch by
    // construction — DRAINING/VIDEO holds until served, so nothing here can
    // flicker (run269 class) and the SDXL-sneak has no gate to sneak past.

    for (auto& s : ready_snapshot) {
        // §S.2 Finding-4: ready_stages() is a snapshot taken this tick; an ACCEPT failure below cascade-
        // fails the WHOLE job, so a later sibling in this same snapshot may already be non-Ready / its job
        // terminal. Skip it, else we re-ACCEPT a dead job and churn admit/withdraw + spurious StageFailed.
        if (s->state() != StageState::Ready) continue;
        auto pj = wq.get_job_for_stage(s->id());
        if (!pj || pj->state() == JobState::Failed || pj->state() == JobState::Cancelled
                || pj->state() == JobState::Done) continue;
        if (pj->home_gpu() < 0) {                       // §S.2.2 ACCEPT whole DAG -> one home GPU
            auto dec = accept_gate_->try_accept(pj->id(), /*demotion_D=*/0);
            // A home the gate likes but the card POLICY refuses (running video,
            // big-image exclusion, per-type cap) is not a reason to hand the job
            // back yet: exclude that whole card and ask the gate for another
            // home first. Bounce only when no card will take it.
            std::map<int, AdmitRefusal> refusal_kind;   // per physical card
            bool torch_ran = false;   // truthful post-torch labeling (C10)
            {
                std::set<int> refused;
                AdmitRefusal kind = AdmitRefusal::none;
                while (dec.accepted && !co_resident_admit(pj, dec.home_gpu, &kind)) {
                    const int dev = foxburrow::Gpus::instance().lane(dec.home_gpu).card().cuda_index();
                    refusal_kind[dev] = kind;
                    for (std::size_t bg = 0; bg < active_job_.size(); ++bg)
                        if (foxburrow::Gpus::instance().lane(static_cast<int>(bg)).card().cuda_index() == dev)
                            refused.insert(static_cast<int>(bg));
                    if (refused.size() >= active_job_.size()) break;   // every card refused
                    dec = accept_gate_->try_accept_excluding(pj->id(), /*demotion_D=*/0, refused);
                }
                if (dec.accepted && !refused.empty() && !refused.count(dec.home_gpu))
                    spdlog::debug("[accept] job {} re-homed to lane {} after {} lane(s) refused on policy",
                                  pj->id(), dec.home_gpu, refused.size());
            }
            // R2 TERMINAL for the accept path: every card refused. If ANY
            // refusal was CAPACITY-shaped (an exclusion — occupancy a torch
            // can free), torch the cheapest such card and re-accept. NOTE:
            // co_resident_admit never classifies a refusal as `capacity`
            // today (headroom / max_parallel only), so this block is INERT
            // until it does; every all-card refusal currently reassigns. Pure
            // max_parallel refusals are the operator's own INI concurrency
            // policy and keep the reassign (carve-out pending the owner's
            // ruling; extending the terminal to caps is a three-line change).
            if (dec.accepted && !co_resident_admit(pj, dec.home_gpu)) {
                int best_dev = -1;
                for (const auto& [dev, k] : refusal_kind) {
                    if (k != AdmitRefusal::capacity) continue;
                    if (foxburrow::TorchLedger::instance().owner_live(dev)) continue;
                    // Cheapest = fewest RUNNING jobs homed there (each kill is
                    // a measured re-run of work already spent). Counted, not
                    // guessed; ties resolve to the lowest ordinal.
                    if (best_dev < 0) { best_dev = dev; continue; }
                    std::size_t nb = 0, nc = 0;
                    for (const auto& oj : wq.list_jobs()) {
                        if (!oj) continue;
                        const auto ost = oj->state();
                        if (ost == JobState::Done || ost == JobState::Failed
                            || ost == JobState::Cancelled) continue;
                        // home_gpu() is a LANE index — map to the ordinal
                        // (audit F3: raw compares count/kill the wrong card).
                        const int oh = oj->home_gpu();
                        if (oh < 0 || oh >= static_cast<int>(
                                foxburrow::Gpus::instance().lane_count()))
                            continue;
                        const int ord = foxburrow::Gpus::instance()
                                            .lane(oh).card().cuda_index();
                        if (ord == best_dev) ++nb;
                        if (ord == dev)      ++nc;
                    }
                    if (nc < nb) best_dev = dev;
                }
                if (best_dev >= 0
                    && foxburrow::TorchLedger::instance().request(
                           best_dev, pj->id(), s->id(),
                           {s->oom_attempts(), s->requeue_count()})) {
                    torch_ran = true;
                    spdlog::warn("[accept] job {} refused by every card — "
                                 "TORCHING cuda:{} so accepted work runs "
                                 "(owner ruling R2)",
                                 pj->id(), best_dev);
                    bool torch_denied = false;
                    (void)foxburrow::torch_card(best_dev, pj->id(),
                                                std::string(s->op_tag()),
                                                &torch_denied);
                    // A cooldown denial must not burn the futility stamp —
                    // the accept counters may not advance between ticks, and
                    // the stale stamp made this job's next request falsely
                    // futile (gate #5 re-check, third site).
                    if (torch_denied)
                        foxburrow::TorchLedger::instance().cancel(
                            best_dev, pj->id(), s->id(),
                            {s->oom_attempts(), s->requeue_count()});
                    foxburrow::VideoPreemption::instance().disarm(best_dev);
                    // Release the KILLED jobs' accept-book commitments on the
                    // torched card SYNCHRONOUSLY (audit C8: without this the
                    // re-accept below still sees the dead jobs' bytes and
                    // every accept-path torch is a guaranteed
                    // peer-kill-for-nothing until the next tick's reconcile).
                    for (std::size_t l2 = 0;
                         l2 < foxburrow::Gpus::instance().lane_count(); ++l2) {
                        auto& c2 = foxburrow::Gpus::instance()
                                       .lane(static_cast<int>(l2)).card();
                        if (c2.cuda_index() != best_dev) continue;
                        for (const auto& jid2 : c2.committed_jobs()) {
                            auto pj2 = wq.get_job(jid2);
                            if (!pj2 || pj2->state() == JobState::Done
                                || pj2->state() == JobState::Failed
                                || pj2->state() == JobState::Cancelled)
                                c2.release_job(jid2);
                        }
                    }
                    dec = accept_gate_->try_accept(pj->id(), /*demotion_D=*/0);
                    // A successful accept proceeds below; a failed or
                    // elsewhere-homed one releases the grant (audit C8 —
                    // otherwise the card is torch-locked to a beneficiary
                    // that never arrived).
                    if (!dec.accepted
                        || foxburrow::Gpus::instance().lane(dec.home_gpu)
                               .card().cuda_index() != best_dev)
                        foxburrow::TorchLedger::instance().release(best_dev,
                                                                   pj->id());
                }
            }
            if (dec.accepted && !co_resident_admit(pj, dec.home_gpu)) {
                // VIDEO WAITS FOR ITS DRAIN, never bounces off the only capable
                // burrow (a video job that leaves here may be LOST — h3 runs on
                // one card in the fleet). The DRAINING it triggered is bounded
                // (stall_deadline backstop in reconcile_video_states), so this
                // cannot wedge; the 20ms re-check picks it up the moment the
                // card flips to VIDEO.
                if (const auto* gj =
                        dynamic_cast<const foxburrow::GenerateJob*>(pj.get());
                    gj && family_is_video(gj->family())) {
                    prep_pending_.store(true, std::memory_order_release);
                    continue;   // stage stays Ready; re-offered next tick
                }
                // SITTING ON WORK IS NOT AN OPTION -- HAND IT BACK.
                //
                // This used to leave the stage Ready and re-offer it on the
                // normal tick. That is the burrow HOLDING a job it has already
                // decided it will not start: the job is ours, invisible to every
                // other burrow, and it makes no progress until a RUNNING job on
                // this card goes terminal. That is precisely the "assigned but
                // not progressing" symptom the co_resident_admit comment above
                // says the gate exists to avoid, reintroduced one level up.
                // Measured as a flood of `co-residency defer job N on cuda:1 --
                // anima at its per-type limit (2 running, max_parallel 2)`.
                //
                // A per-type lane cap is a CAPACITY condition, not a defect in
                // the job, so it classifies OutOfMemoryHard via "won't fit on
                // cuda" -- the cap-exempt re-queue documented in
                // classify_error(), which lets the bot re-route to a burrow with
                // a free lane of this type or re-offer here once one frees. A
                // roomier burrow starts it NOW; sitting on it starts it never.
                //
                // The deleted comment's livelock warning was about arming the
                // 20ms short tick, and it still stands -- we do not arm it. The
                // difference is that the job is no longer parked here while we
                // wait: it goes back where another burrow can see it.
                // SAY BUSY, NOT "WON'T FIT". The old text led with "won't fit
                // on cuda:N", which reads as a VRAM refusal and sent the owner
                // hunting a memory bug on a card that was merely full — twice.
                // classify_error keys on the "co-residency" token (kept), not
                // on the prefix, so the wording is free to tell the truth: this
                // is a slot-occupancy busy signal, and the job re-routes.
                wq.on_stage_failed(
                    s->id(),
                    "busy on cuda:" + std::to_string(dec.home_gpu)
                        + std::string(torch_ran
                            ? " — refused everywhere (capacity — post-torch)"
                            : " — refused everywhere (operator policy / "
                              "torch grant denied)")
                        + " (co-residency: a slot refusal, not a VRAM one) "
                          "— reassign");
                continue;
            }
            if (dec.accepted) {
                pj->set_home_gpu(dec.home_gpu);
                if (dec.home_gpu >= 0 && dec.home_gpu < static_cast<int>(accept_pins_.size()))
                    ++accept_pins_[dec.home_gpu];   // §B2 immediate accept bump (no head->denoise gap)
                events_.publish(JobAssigned{pj->id(), dec.home_gpu, pj->attempt_id()});
                events_.publish(JobAccepted{pj->id(), dec.home_gpu, pj->attempt_id()});
            } else {
                wq.on_stage_failed(s->id(), "accept: " + dec.reject_cause);
                continue;
            }
        }
        const int home = pj->home_gpu();
        const auto cg  = component_group(s->model_ref().label);
        switch (s->role()) {
            case StageRole::Prep: {
                // Off-GPU CPU prep lane — the LoRA host-bake (op_tag "sdxl_bake" → cpu_bake) OR the cold
                // clean-checkpoint disk load (op_tag "*_load" → cpu_load). Each is its own bounded lane:
                // dispatch ONLY when in_flight < limit; otherwise leave the stage Ready (it reappears next
                // tick) and arm a 20ms short-tick so it's re-picked the instant a permit frees — never the
                // 5s reap. The prep runs on an owned thread that NEVER marks the card Busy (no set_busy/
                // bump_pending/set_ready), so the home card reads Idle and the claim-drain + bot fill it
                // with unrelated work. The completion wake() re-ticks so a deferred prep is picked up.
                const bool is_load = s->op_tag().find("_load") != std::string::npos;
                std::atomic<std::size_t>& in_flight = is_load ? load_in_flight_ : bake_in_flight_;
                const std::size_t limit = is_load ? load_lane_limit_ : bake_lane_limit_;
                if (in_flight.load(std::memory_order_acquire) >= limit) {
                    prep_pending_.store(true, std::memory_order_release);
                    break;
                }
                in_flight.fetch_add(1, std::memory_order_acq_rel);
                s->set_state(StageState::Assigned);   // leaves ready_stages() — not lost, not re-dispatched
                std::shared_ptr<Stage> ps = s;
                // A failed thread spawn (std::system_error) must give the permit
                // back and re-queue the stage, or the lane permit leaks for the
                // process life and the scheduler loop dies on the throw.
                try {
                prep_tasks_.start([this, ps, is_load] {
                    // Exception net: run_prep_on_cpu (disk load / LoRA bake) can throw. An
                    // uncaught throw on a worker thread std::terminates the daemon AND
                    // skips the in_flight decrement below (leaking the lane permit forever).
                    // Fail the stage instead so the job doesn't wedge, then always release
                    // the permit + wake.
                    try {
                        run_prep_on_cpu(ps);
                    } catch (const std::exception& ex) {
                        spdlog::error("[prep] {} (job {}) threw: {}", ps->op_tag(), ps->job_id(), ex.what());
                        try { WorkQueue::instance().on_stage_failed(ps->id(),
                                  std::string("cpu-prep threw: ") + ex.what()); } catch (...) {}
                    } catch (...) {
                        try { WorkQueue::instance().on_stage_failed(ps->id(), "cpu-prep threw (unknown)"); } catch (...) {}
                    }
                    // The task remains owned until all member accesses finish.
                    wake();
                    (is_load ? load_in_flight_ : bake_in_flight_).fetch_sub(1, std::memory_order_acq_rel);
                });
                } catch (const std::exception& te) {   // system_error from the thread, bad_alloc from the closure copy
                    in_flight.fetch_sub(1, std::memory_order_acq_rel);
                    s->set_state(StageState::Ready);   // back into ready_stages() for the next tick
                    prep_pending_.store(true, std::memory_order_release);
                    spdlog::error("[prep] could not start CPU-prep thread for {} (job {}): {}",
                                  s->op_tag(), s->job_id(), te.what());
                }
                break;
            }
            case StageRole::Head:        // §S.1.6 all-stage mobility: head joins the pool (residency-placed)
            case StageRole::Denoise:
                ready_pool_.admit(s, s->job_id(), cg, home);
                break;
            case StageRole::TailDrain:
                // §S.2.4 mark Assigned so this stage leaves ready_stages() immediately. Otherwise it
                // re-appears every tick and is enqueued into the grouper bucket repeatedly, and the
                // flush then runs the SAME tail stage N times (the 2nd+ run hits the freed latent →
                // "Expected a proper Tensor but got None"). Head/Atomic already do this on push.
                tail_grouper_.enqueue(s, cg);
                s->set_state(StageState::Assigned);
                break;
            default:                                    // Atomic (single-stage whole-job): local-staple on home
                if (home >= 0 && home < static_cast<int>(runners_.size())) {
                    // ONE-ACTIVE-JOB SERIALIZATION (one task per GPU). An atomic stage must NOT
                    // run on a card another job is mid-pipeline on — its model + scratch load would
                    // evict the holder's checkpoint and force a reload (the interleave-thrash). This
                    // covers BOTH a generation job's own atomic stages (esrgan / enhance-source, which
                    // pass here as the owner: active_job == job) AND standalone aux atomic jobs
                    // (upscale / bgremove / caption, which decompose to a single atomic stage and now
                    // serialize behind any active generation instead of interleaving). Defer (leave
                    // Ready → re-evaluated next tick / on the holder's GpuReady) if held by another job.
                    //
                    // No op-name exemption: the ONLY legitimate overlap is the pinned tagger, and it
                    // runs on a SEPARATE direct path (http_server tagjob->run) with reserved workspace
                    // — it never reaches this gate, so nothing here needs to be exempted.
                    // Deadlock-break (as in the pooled claim): this stage is placed on home,
                    // so release any OTHER card this job still holds before contending for it —
                    // otherwise a deferred atomic keeps its stale hold and can circular-deadlock.
                    for (std::size_t o = 0; o < active_job_.size(); ++o)
                        if (static_cast<int>(o) != home && active_job_[o] == s->job_id())
                            active_job_[o].clear();
                    if (!card_free_for(home, s->job_id())) {
                        prep_pending_.store(true, std::memory_order_release);   // arm a 20ms re-check
                        break;   // leave Ready; do NOT set Assigned/push
                    }
                    // CARD VIDEO-STATE GATE for the staple (SM-3-ATOMIC-STAPLE):
                    // this path bypasses accept AND place(), so a migrated image
                    // job's late esrgan/enhance stage could staple onto its
                    // now-VIDEO home. Keyed on the OWNING JOB's family, not the
                    // stage's model_ref — SDXL's GPU esrgan stage carries
                    // Unknown while Anima's carries Anima, so the stage field
                    // is not truthful here (gate #3 STAPLE-ESRGAN-NOT-GATED).
                    // DRAINING-committed exemption matches the other two gates.
                    {
                        auto& hc = foxburrow::Gpus::instance().lane(home).card();
                        auto sfam = s->model_ref().family;
                        if (auto gpj = wq.get_job_for_stage(s->id()))
                            if (const auto* gj =
                                    dynamic_cast<const foxburrow::GenerateJob*>(gpj.get()))
                                sfam = gj->family();
                        if (sfam != ModelFamily::Unknown
                            && !hc.card_accepts_family(sfam)
                            && !(hc.video_state() == Gpu::CardVideoState::Draining
                                 && hc.job_committed(s->job_id()))) {
                            // FAIL FAST (gate #3 STAPLE-300S-PARK): an atomic
                            // stage is home-stapled — no pool, no place(), no
                            // re-route while parked — so deferring here waits
                            // out the whole video, and the 300s reap's wording
                            // classifies Retryable (a full-job redo). Hand it
                            // back NOW as capacity; the bot re-routes to a
                            // burrow that can run it immediately.
                            wq.on_stage_failed(
                                s->id(),
                                "busy on cuda:" + std::to_string(home)
                                    + " — home card is in video state and an "
                                      "atomic stage cannot re-home "
                                      "(co-residency: a slot refusal, not a "
                                      "VRAM one) — reassign");
                            break;
                        }
                    }
                    take_card(home, s->job_id());       // first GPU stage → this job holds its card for the whole pipeline
                    if (!runners_[home]->try_push(s))
                        prep_pending_.store(true, std::memory_order_release);
                } else {                                // §S.2 Finding-5: unroutable home (gpu-count drift) ->
                    wq.on_stage_failed(s->id(),         // fail it, don't silently re-loop until the 300s watchdog.
                                       "stage-pool: unroutable home gpu " + std::to_string(home));
                }
                break;
        }
    }

    // §S.2.3 residency-aware CLAIM-drain: place EACH pooled stage (head + denoise; tails drain
    // residency-aware in the tail-flush below, not via the pool) on its value()-argmax FREE feasible
    // GPU (scheduler_.place prices warm-model affinity, transfer, and eviction), then the burrow-local
    // epoch CAS commits it. A transient reject (best GPU busy) leaves the stage Pooled; place()
    // re-evaluates next tick so it tracks the current best free card.
    // Recomputed locally for the stickiness hold below (the accept-loop
    // demand apparatus is gone — the card-state machine owns demand now).
    std::set<ModelFamily> video_ready_families;
    for (const auto& vps : ready_pool_.all_claimable())
        if (vps.stage && family_is_video(vps.stage->model_ref().family))
            video_ready_families.insert(vps.stage->model_ref().family);
    for (auto& ps : ready_pool_.all_claimable()) {
        if (!ps.stage) continue;
        // Skip + evict a pooled stage whose DAG already went terminal (a sibling structural-reject below
        // can cascade-fail the WHOLE job while its other stages are still pooled) or that is no longer
        // Ready — never place/run a dead stage (its latent may be freed → "proper Tensor but got None").
        if (ps.stage->state() != StageState::Ready) { ready_pool_.withdraw(ps.stage->id()); continue; }
        if (auto cj0 = wq.get_job_for_stage(ps.stage->id());
            !cj0 || cj0->state() == JobState::Failed || cj0->state() == JobState::Cancelled
                 || cj0->state() == JobState::Done) {
            ready_pool_.withdraw(ps.stage->id());
            continue;
        }
        // Cards committed to a DIFFERENT job — hand them to place() so it cannot
        // recommend one. Without this the scorer kept returning the same held card
        // every tick, the gate below rejected it, the stage stayed pooled, and the
        // pair span a ~21ms re-place loop with every card idle: observed on an 8-GPU
        // burrow with three stages all pinned to cuda:0 and nothing running.
        std::set<int> blocked = video_aware_blocked(ps.job_id);
        // VIDEO MODEL STICKINESS: hold a video stage off any card that is batching
        // a DIFFERENT video model, so that model's warm ~12 GiB DiT keeps serving
        // its queued jobs instead of being evicted+reloaded (~3 s) for a swap. Only
        // while the warm model still has ready work (else we would idle the card)
        // and its fairness cap is unmet; auto-releases on drain or cap so the swap
        // still happens. The blocked-set defer is transient (stage stays Pooled,
        // retries next tick) — it never bounces the held job.
        if (const auto sf = ps.stage->model_ref().family;
            family_is_video(sf) && runtime_tuning().video_model_sticky_jobs > 0) {
            const auto& tun = runtime_tuning();
            const std::int64_t now_ms = sched_steady_ms();
            for (std::size_t bg = 0; bg < active_job_.size(); ++bg) {
                const int dev =
                    foxburrow::Gpus::instance().lane(static_cast<int>(bg)).card().cuda_index();
                auto it = video_batch_.find(dev);
                if (it == video_batch_.end() || it->second.family < 0) continue;
                const auto warm = static_cast<ModelFamily>(it->second.family);
                if (warm == sf) continue;                          // same model: never hold
                if (!video_ready_families.count(warm)) continue;   // no warm work waiting → don't idle
                const bool under_cap =
                    it->second.count < tun.video_model_sticky_jobs &&
                    (now_ms - it->second.start_ms) < tun.video_model_sticky_ms;
                if (under_cap) blocked.insert(static_cast<int>(bg));
            }
        }
        // The SDXL-sneak claim hold (24 GiB heuristic) is GONE: place() now
        // asks Gpu::card_accepts_family, so a DRAINING/VIDEO card refuses
        // image stages structurally — no size guess, no sneak to gate.
        // OOM RETRY GOES SOMEWHERE ELSE. requeue_stage's whole premise is that
        // "the stage's working set very likely fits a card that isn't in this
        // state" — but nothing made the retry land on a different card, and the
        // card that just OOM'd scores BEST for it: warm_bonus rewards the model
        // this card loaded seconds ago. So both attempts died on the same starved
        // card, the job bounced to the bot as capacity, came back as a fresh
        // generation, and reloaded every component from disk. Prod cost of that
        // loop: jobs touching 5-7 cards, seventeen repeats of one 6 s CLIP-G load,
        // and 110+ s of GPU time billed to a user for a single image.
        //
        // Advisory, never a wedge: a blocked lane produces a TRANSIENT reject, so
        // if this were to cover every lane the stage would sit pooled forever
        // instead of failing. Single-card burrows (sucrose) and the case where a
        // stage has already OOM'd everywhere therefore keep today's behaviour.
        std::set<int> oom_lanes;
        if (const auto oomed = ps.stage->oom_devices(); !oomed.empty()) {
            for (std::size_t bg = 0; bg < active_job_.size(); ++bg) {
                const auto& c =
                    foxburrow::Gpus::instance().lane(static_cast<int>(bg)).card();
                if (c.power_status() != foxburrow::Gpu::Power::Online) continue;
                if (oomed.count(c.cuda_index())) oom_lanes.insert(static_cast<int>(bg));
            }
        }
        std::set<int> blocked_pref = blocked;
        blocked_pref.insert(oom_lanes.begin(), oom_lanes.end());
        auto decision = scheduler_.place(*ps.stage, blocked_pref);
        auto* pl = std::get_if<Placement>(&decision);
        if (!pl && !oom_lanes.empty()) {
            // PREFERENCE, NOT A CONSTRAINT. Counting online lanes to decide
            // whether the exclusion is safe was wrong: eligibility is per
            // family, not per host. Exactly one maltose card allows ltx (the
            // other eight deny the capability) and lactose is the same shape,
            // so excluding the OOM'd card there leaves ZERO eligible lanes —
            // and a blocked lane rejects TRANSIENTLY, so the stage would sit
            // Pooled forever, never running and never failing, until the stall
            // reaper took it. Re-placing without the exclusion is the only
            // formulation that cannot wedge whatever the capability map says:
            // worst case we land exactly where today's code would have.
            decision = scheduler_.place(*ps.stage, blocked);
            pl = std::get_if<Placement>(&decision);
            if (pl)
                spdlog::info("scheduler: stage {} had to return to a card that OOM'd it "
                             "— no other eligible lane", ps.stage->id());
        } else if (pl && !oom_lanes.empty()) {
            spdlog::info("scheduler: stage {} placed off {} lane(s) that OOM'd it",
                         ps.stage->id(), oom_lanes.size());
        }
        if (!pl || pl->gpu_index < 0 || pl->gpu_index >= static_cast<int>(runners_.size())) {
            // A pooled (head/denoise) stage place() rejects is EITHER transient (best GPU busy right now →
            // leave it Pooled, re-evaluated next tick when a card frees) OR structural (won't fit on ANY
            // card even after full eviction / op denied everywhere / all offline → transient=false). The
            // old code treated EVERY reject as transient and left the stage Pooled forever; a STRUCTURAL
            // reject then wedged the whole job in Queued indefinitely — reap_stalled only reaps Running/
            // Assigned jobs, never a never-placed Queued one, so nothing on the burrow ever failed it and
            // the bot only noticed via its own 5-minute lease timeout. FAIL a structural reject at once
            // (mirrors the atomic place() path above): on_stage_failed cascades the job Failed and
            // publishes JobFailed{error_class}, so makefoxsrv is told immediately and re-routes.
            auto* rj = std::get_if<RejectReason>(&decision);
            if (rj && !rj->transient) {
                spdlog::warn("scheduler: pooled stage {} ({}) not placeable on this burrow: {} — failing job {}",
                             ps.stage->id(), ps.stage->op_tag(), rj->text, ps.job_id);
                ready_pool_.withdraw(ps.stage->id());
                wq.on_stage_failed(ps.stage->id(), "place: " + rj->text);
                continue;
            }
            // HOST LIMBO on a TRANSIENT reject. The stage could not be placed
            // because every card it can use is committed to another job. If THIS
            // job is meanwhile holding a card of its own, that is hold-and-wait,
            // and with a split DAG it deadlocks outright: one job held cuda:0
            // after ltx_image_encode wanting cuda:1, the other held cuda:1 after
            // ltx_dit_sample wanting cuda:0. The blocked-set above hands both to
            // place() as unavailable, so place() fails and the DEADLOCK-BREAK
            // further down — which only runs after a SUCCESSFUL placement — is
            // never reached.
            //
            // Park the job's intermediates on the host and let the card go. The
            // job keeps its ReadyPool entry, so it still counts against
            // max_concurrent_main_lane's drain-before-pull subtraction and the
            // burrow does NOT advertise the freed card as capacity for new work.
            // Only ALREADY-ACCEPTED stages can claim it.
            {
                bool holds = false;
                for (std::size_t o = 0; o < active_job_.size(); ++o)
                    if (active_job_[o] == ps.job_id) { holds = true; break; }
                // Never evacuate a job that still has a stage on a card: a
                // parallel branch mid-flight would have its output yanked out
                // from under it, and the card is legitimately busy.
                bool in_flight = false;
                if (holds) {
                    for (const auto& st : wq.stages_of(ps.job_id))
                        if (st && (st->state() == StageState::Assigned
                                   || st->state() == StageState::Running)) { in_flight = true; break; }
                }
                if (holds && !in_flight) {
                    std::vector<std::string> ids;
                    for (const auto& st : wq.stages_of(ps.job_id))
                        if (st) ids.push_back(st->id());
                    const std::size_t moved = bus_.evacuate_to_host(ids);
                    for (std::size_t o = 0; o < active_job_.size(); ++o)
                        if (active_job_[o] == ps.job_id) active_job_[o].clear();
                    // The released card now reads IDLE. Record the job so
                    // capacity accounting still counts it as occupying the
                    // burrow — otherwise parking a job hands the bot a free slot.
                    { std::lock_guard<std::mutex> lk(limbo_mu_); limbo_jobs_.insert(ps.job_id); }
                    spdlog::info("[stage-limbo] job {} released its card(s) waiting for {} ({} slot(s) parked on host)",
                                 ps.job_id, ps.stage->op_tag(), moved);
                }
            }
            continue;
        }
        const int g = pl->gpu_index;
        // DEADLOCK-BREAK (all-stage mobility): this job's next ready stage is placed on
        // card g, so the job has MOVED here — release any OTHER card it still holds NOW,
        // before contending for g. Without this, take_card frees stale holds only on a
        // SUCCESSFUL claim; a gate-blocked stage never reaches take_card, so the job kept
        // holding its old card while waiting for g — and two such jobs (X holds g0 wants
        // g1, Y holds g1 wants g0) circular-deadlocked, wedging the fleet in a tight
        // re-place loop. Releasing is safe: the job's NEXT stage being ready means its
        // prior stage on the old card already completed, so nothing runs there anymore.
        if (g >= 0 && g < static_cast<int>(active_job_.size()))
            for (std::size_t o = 0; o < active_job_.size(); ++o)
                if (static_cast<int>(o) != g && active_job_[o] == ps.job_id)
                    active_job_[o].clear();
        // OVERCOMMIT GATE — one active job per GPU: if this card is already committed
        // to a DIFFERENT job's pipeline, leave this stage Pooled. It re-evaluates next
        // tick and claims once the owning job goes terminal (active_job_ cleared at the
        // top of the tick). Extra accepted jobs therefore WAIT here — they never load
        // weights or run denoise on a card another job is mid-pipeline on, which on a
        // tight card would OOM both. The card is claimed for this job on first dispatch.
        if (g >= 0 && g < static_cast<int>(active_job_.size())
            && !active_job_[g].empty() && active_job_[g] != ps.job_id)
            continue;
        if (ready_pool_.try_claim(ps.stage->id(), ps.enqueued_epoch, g)) {
            // The driver is the only claimant. Withdraw immediately, before
            // any allocating bookkeeping or enqueue, so a failed admission
            // remains Ready and can enter the pool again on the next tick.
            ready_pool_.withdraw(ps.stage->id());
            // Out of limbo: it holds a card again, so normal card accounting
            // covers it and the limbo subtraction must stop.
            { std::lock_guard<std::mutex> lk(limbo_mu_); limbo_jobs_.erase(ps.job_id); }
            take_card(g, ps.job_id);   // exclusive: this job's current card; frees any it moved off of
            if (!runners_[g]->try_push(ps.stage)) {
                prep_pending_.store(true, std::memory_order_release);
                continue;
            }
            if (auto cj = wq.get_job_for_stage(ps.stage->id())) {                      // soft -> hard at first CLAIM
                const int h = cj->home_gpu();
                if (cj->firm_pin() && h >= 0 && h < static_cast<int>(accept_pins_.size()))
                    --accept_pins_[h];   // §B2 first CLAIM firms the pin -> undo the accept bump
            }
            // STAMP video model stickiness on the DiT dispatch (one per video job —
            // dit_sample is unique per job). A model switch opens a fresh batch
            // window; a same-model dispatch advances the count toward the cap.
            if (const auto sf = ps.stage->model_ref().family;
                family_is_video(sf) &&
                ps.stage->op_tag().find("dit_sample") != std::string_view::npos) {
                const int dev = foxburrow::Gpus::instance().lane(g).card().cuda_index();
                auto& vb = video_batch_[dev];
                if (vb.family != static_cast<int>(sf)) {
                    vb.family = static_cast<int>(sf);
                    vb.start_ms = sched_steady_ms();
                    vb.count = 1;
                } else {
                    ++vb.count;
                }
            }
            events_.publish(StageAssigned{ps.stage->id(), ps.job_id, g});
            events_.publish(StageClaimed{ps.stage->id(), ps.job_id, g, ps.enqueued_epoch});
        }
    }

    const auto now = std::chrono::steady_clock::now();

    // Defense-in-depth staleness alarm. Any stage still Pooled after the claim-drain above
    // transient-rejected on EVERY gpu this tick. A healthy pool clears within a tick or two; stages
    // stuck Pooled for tens of seconds are the EARLY signature of the fleet-starvation wedge (e.g. a
    // leaked VRAM pin keeping the needed model un-evictable → place() perpetually can't-fit), which
    // otherwise sits silent until the 300s stall watchdog. Surface it as a rate-limited warning (≤ once
    // / 30s) naming the oldest stuck model+job so the wedge is diagnosable in seconds, not minutes.
    // Pure telemetry — no scheduling behaviour change.
    {
        constexpr auto kStaleAfter = std::chrono::seconds(30);
        constexpr auto kWarnEvery  = std::chrono::seconds(30);
        const auto rep = ready_pool_.stale_report(kStaleAfter);
        if (rep.stale > 0 && (last_stale_warn_.time_since_epoch().count() == 0
                              || now - last_stale_warn_ >= kWarnEvery)) {
            last_stale_warn_ = now;
            // SAY WHY. The reject reason exists inside place() every tick and
            // was thrown away, which made every stall a guessing game — the
            // lora'd-LTX wedge sat for 300s with nothing but "unplaceable" in
            // the log. place() is pure (no claim), so re-asking it for the
            // oldest stuck stage costs one scoring pass per warning.
            std::string why = "(stage not found)";
            for (auto& ps : ready_pool_.all_claimable()) {
                if (!ps.stage || ps.job_id != rep.oldest_job) continue;
                auto dec = scheduler_.place(*ps.stage, {}, /*quiet=*/true);
                if (auto* rj = std::get_if<RejectReason>(&dec))
                    why = rj->text;
                else
                    why = "(place() now succeeds — racing a claim)";
                break;
            }
            spdlog::warn("ready-pool STALL: {}/{} pooled stage(s) unplaceable for >={}s — fleet may be "
                         "idling with un-evictable models. Oldest: job {} model '{}' stuck {:.0f}s — {}",
                         rep.stale, rep.pooled,
                         std::chrono::duration_cast<std::chrono::seconds>(kStaleAfter).count(),
                         rep.oldest_job, rep.oldest_cg, rep.oldest_ms / 1000.0, why);
        }
    }

    // §S.2.4 PLACE-NOW gate for the tail-flush: release a bucket the instant a free feasible card can
    // take a live member — so a lone VAE on the just-idle producing card decodes immediately (zero gap), not
    // after the coalesce window. Coalescing still applies only when every card is busy. place() is pure
    // (no claim), so the flush below re-decides the first feasible member and its actual dst.
    // Cards another job currently holds are NOT candidates for a tail drain —
    // same rule the pooled claim-drain applies. Without this the gate reports
    // "placeable" against a held card, the bucket is flushed, and the fallback
    // below used to push it there anyway.
    auto blocked_for = [&](const JobId& jid) { return video_aware_blocked(jid); };
    auto tail_can_place = [&](Stage& lead) -> bool {
        // QUIET: this is the placeability PREDICATE, not the dispatch. The
        // flush below re-places the same lead to decide the actual dst (see
        // the note above about place() being pure), so logging here printed
        // every tail placement twice with identical timestamps.
        auto d = scheduler_.place(lead, blocked_for(lead.job_id()), /*quiet=*/true);
        auto* pl = std::get_if<Placement>(&d);
        return pl && pl->gpu_index >= 0 && pl->gpu_index < static_cast<int>(runners_.size())
            && card_free_for(pl->gpu_index, lead.job_id());
    };
    for (auto& bucket : tail_grouper_.drainable_or_placeable(now, tail_can_place)) {  // §S.2.4 tail-flush
        // §S.2.4 all-stage mobility: PLACE the grouped tail drain residency-aware (onto the GPU that
        // already holds the tail component — a VAE-warm sibling), NOT the denoise home. The small-VRAM
        // VAE-evict fix: don't reload/evict a UNet to decode locally when a peer has the VAE warm.
        Stage* lead = nullptr;
        int dst = -1;
        for (auto& s : bucket) {
            if (!s) continue;
            const auto st = s->state();
            if (st == StageState::Done || st == StageState::Failed || st == StageState::Cancelled) continue;
            if (!lead) lead = s.get();
            // A blocked or larger first sibling must not prevent another
            // independently feasible tail in the component group from running.
            //
            // QUIET, like tail_can_place above: this is a probe over the
            // siblings, up to width_cap of them per bucket per tick, and the
            // dispatch below re-places the chosen lead with logging. Left
            // loud, a bucket whose first N-1 members were transiently
            // infeasible printed N placement lines every tick for as long as
            // it persisted -- the busiest moments got the noisiest logs.
            auto decision = scheduler_.place(*s, blocked_for(s->job_id()), /*quiet=*/true);
            if (auto* pl = std::get_if<Placement>(&decision);
                pl && pl->gpu_index >= 0 && pl->gpu_index < static_cast<int>(runners_.size())
                && card_free_for(pl->gpu_index, s->job_id())) {
                lead = s.get();
                dst = pl->gpu_index;
                break;
            }
        }
        if (!lead) continue;
        if (dst < 0) {
            // The lead job's home was the old fallback, but it is NOT necessarily
            // free — under load it is typically held by a third job, and the code
            // then pushed the whole bucket (up to width_cap stages, spanning
            // several jobs) onto that held card anyway. take_card was correctly
            // skipped, which only meant the tail ran with no hold at all: the one
            // active job per GPU invariant broke silently, exactly the condition
            // the rest of this file exists to maintain.
            //
            // drainable_or_placeable REMOVED this bucket, so simply skipping it
            // would strand the stages forever. Put them back and retry on a later
            // tick; the place-now gate drains them the instant a card frees, and
            // the 20 ms failsafe tick below guarantees we re-examine promptly.
            int requeued = 0;
            for (auto& s : bucket) {
                if (!s) continue;
                const auto sst = s->state();
                if (sst == StageState::Done || sst == StageState::Failed
                    || sst == StageState::Cancelled) continue;
                tail_grouper_.enqueue(s, component_group(s->model_ref().label));
                ++requeued;
            }
            if (requeued)
                spdlog::debug("tail-drain: no free feasible card for job {} — "
                              "re-queued {} stage(s)", lead->job_id(), requeued);
            // The failsafe short-tick at the end of this function derives from
            // bucket_count(), which the re-enqueue above has just made non-zero,
            // so the retry is already scheduled.
            continue;
        }
        // Validate the subgroup BEFORE its first enqueue makes this lane busy.
        // Audio/video and encode/decode siblings share a component-group label
        // but can differ in memory, edge policy, op permission and input cost.
        // Each receives the full placement decision on dst, retaining its user
        // pin. Only this job can own dst while its subgroup is in flight.
        std::vector<std::shared_ptr<Stage>> fit_members;
        fit_members.reserve(bucket.size());
        for (const auto& s : bucket) {
            if (!s || s->job_id() != lead->job_id()) continue;
            const auto st = s->state();
            if (st == StageState::Done || st == StageState::Failed
                || st == StageState::Cancelled) continue;
            auto decision = scheduler_.place_on(*s, dst, blocked_for(s->job_id()), /*quiet=*/true);
            if (const auto* pl = std::get_if<Placement>(&decision); pl && pl->gpu_index == dst)
                fit_members.push_back(s);
        }
        if (!fit_members.empty()) {
            take_card(dst, lead->job_id());
            events_.publish(TailDrainReady{component_group(lead->model_ref().label), dst});
        }
        int tail_deferred = 0;
        for (auto& s : bucket) {
            if (!s) continue;
            // §S.2 Finding-1: the job may have gone terminal (WS/REST cancel, GpuOffline) DURING the
            // coalesce window. A terminal stage left in this bucket must NOT run — its latent may be
            // freed -> "Expected a proper Tensor but got None" (same crash class as the tail-dup bug).
            const auto st = s->state();
            if (st == StageState::Done || st == StageState::Failed || st == StageState::Cancelled) continue;
            // An unfit sibling stays grouped and is reconsidered independently
            // on the next tick. A lead's placement never authorizes its peers.
            if (std::find(fit_members.begin(), fit_members.end(), s) == fit_members.end()
                || !card_free_for(dst, s->job_id())) {
                tail_grouper_.enqueue(s, component_group(s->model_ref().label));
                ++tail_deferred;
                continue;
            }
            take_card(dst, s->job_id());
            if (!runners_[dst]->try_push(s)) {
                s->set_state(StageState::Ready);
                prep_pending_.store(true, std::memory_order_release);
            }
        }
        if (tail_deferred)
            spdlog::debug("tail-drain: {} bucket stage(s) re-queued — lane {} is "
                          "held by job {} or cannot admit their subgroup", tail_deferred, dst,
                          lead->job_id());
    }

    // §S.2.4 FAILSAFE short-tick: if any tail bucket is still waiting to coalesce (every card was busy
    // this tick), have loop() re-check every 20ms so it drains within the ~150ms window instead of
    // sleeping to the 5s reap. The instant a card frees, GpuReady also wakes us and the place-now gate
    // above drains it with zero extra wait — so this is purely a backstop, never the primary trigger.
    tail_pending_.store(tail_grouper_.bucket_count() > 0, std::memory_order_release);
}

namespace { std::atomic<SchedulerDriver*> g_sched_driver{nullptr}; }
void set_scheduler_driver_instance(SchedulerDriver* d) { g_sched_driver.store(d, std::memory_order_release); }
SchedulerDriver* scheduler_driver_instance() { return g_sched_driver.load(std::memory_order_acquire); }

}  // namespace foxburrow
