// Gpu — first-class object representing one CUDA device.
//
// One instance per enabled CUDA device, owned by Gpus (see gpus.hpp).
// Replaces the ad-hoc `Dispatcher::Worker` struct's "what is this device?"
// surface. State is observable (Online/Offline + Busy/Ready), and every
// transition publishes an event on the supplied EventBus.
//
// Step 0 scope: identity + status + memory accounting + NUMA detection +
// thermal/power stubs. The execution surface (run(Job&), run(Stage&)) and
// the residency surface (load/evict, registry) land in Step 1.
//
// Thread-safety:
//   - power_status / busy_status / offline_reason / error_count
//       lock-free reads of atomics.
//   - go_online / go_offline / set_busy / set_ready
//       safe from any thread; serialised by an internal mutex.
//   - free_vram_bytes / temperature_c / power_draw_watts
//       direct CUDA/NVML calls; thread-safe.

#pragma once

#include <deque>

#include "foxburrow/failure.hpp"
#include "foxburrow/residency.hpp"
#include "foxburrow/vmm_space.hpp"
#include "foxburrow/cpu_meter.hpp"
#include "foxburrow/model_family.hpp"   // card_accepts_family
#include <shared_mutex>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <thread>

#include <unordered_set>
#include <vector>

#include <cuda_runtime.h>
#include <torch/torch.h>

#include <c10/cuda/CUDAStream.h>

// Forward-declared for Gpu::arena(). Including cuda_arena.hpp here would pull
// the allocator's internals into every translation unit that knows what a card
// is, which is most of them.
namespace fb { class Arena; }

namespace foxburrow {

class EventBus;
// Forward-declared, NOT included: content_key.hpp pulls in model.hpp, which
// includes this header. Only tokens_for()/warm_bytes() name the type, and a
// declaration taking `const std::vector<ContentKey>&` does not need it
// complete — gpu.cpp includes the real definition.
struct ContentKey;
class Stage;
class Job;
struct StageResourcePlan;
struct StageExecutionMember {
    std::string stage;
    std::string job;
    std::uint64_t attempt = 0;
};
// GpuLedger is GONE -- the last thing left of it was this forward declaration,
// with no definition anywhere in the tree and no member holding one. Residency
// is the arena's slot table plus the residency rows; there is no second record
// of what is on the card, which was the entire point of the rewrite.

// Coarse architecture family for kernel-registry dispatch.
// (Specific compute capability is still available via Gpu::compute_capability.)
enum class GpuArch : std::uint8_t {
    Unknown   = 0,
    Pascal    = 60,  // sm_60..62
    Volta     = 70,  // sm_70
    Turing    = 75,  // sm_75
    Ampere    = 80,  // sm_80..86
    Ada       = 89,  // sm_89 (RTX 40-series)
    Hopper    = 90,  // sm_90
    Blackwell = 120, // sm_120 (RTX 50-series)
};

std::string_view to_string(GpuArch a);

// The key of one life of a job on a card ("<job>@<attempt>"): reservation rows, video demand, training
// owners and the encode hold are all named by it. The one place it is spelled.
[[nodiscard]] inline std::string job_attempt_key(std::string_view job, std::uint64_t attempt) {
    std::string key(job);
    key += '@';
    key += std::to_string(attempt);
    return key;
}

class Gpu {
public:
    enum class Power : std::uint8_t { Online, Offline };
    enum class Busy  : std::uint8_t { Ready,  Busy };

    // Constructed by Gpus during init, ONE PER PHYSICAL CARD. Not for direct use.
    // `cuda_index` physical CUDA device ordinal (ALL CUDA calls target this).
    //
    // Gpu used to be per-LANE, so with parallel_stages > 1 several objects each
    // held a private copy of one card's physical truth -- VRAM totals, thermals,
    // fragmentation, teardown history -- and each started its own NVML poll
    // thread on the same device. Scheduler-slot state lives on Lane
    // (lane.hpp); everything here is the card.
    Gpu(int cuda_index, std::string uuid, std::string name,
        cudaDeviceProp props, EventBus* bus);

    // audit: Gpu owns running probe threads that capture `this`; the old move ops copied the data
    // members without moving/joining the threads → a moved-from object's threads ran with a dangling
    // `this` (UAF) and move-assign mutated fields under a live thread. Gpu is pinned once probes start
    // (stored as unique_ptr<Gpu>), so the move ops are DELETED rather than made thread-safe.
    Gpu(Gpu&&) = delete;
    Gpu& operator=(Gpu&&) = delete;
    Gpu(const Gpu&) = delete;
    Gpu& operator=(const Gpu&) = delete;
    ~Gpu();

    // ------- Identity -------
    int                 cuda_index()             const { return cuda_index_; }   // physical CUDA device ordinal
    const std::string&  uuid()                   const { return uuid_; }
    const std::string&  name()                   const { return name_; }
    torch::Device       device()                 const { return torch::Device(torch::kCUDA, cuda_index_); }
    GpuArch             arch()                   const { return arch_; }

    // The logical scheduler slots running on this card (>1 only when split).
    // Populated by Gpus::init. Card-level lifecycle events fan out across them:
    // when the hardware faults, EVERY lane on it is affected, and the events are
    // lane-keyed because that is what ?gpu=N and jobs_on_gpu() match against.
    // Before this, a split card's siblings stayed Online on dead hardware.
    const std::vector<int>& lane_indices() const { return lane_indices_; }
    void                add_lane_index(int i)    { lane_indices_.push_back(i); }

    // The card's event bus, so its Lanes can publish their own lane-keyed
    // occupancy events (GpuBusy/GpuReady) without a second wiring path.
    // Nullable in tests; not owned.
    EventBus*           bus() const noexcept     { return bus_; }
    int                 compute_capability()     const { return cc_; }  // 89, 120, ...
    const cudaDeviceProp& properties()           const { return props_; }

    // ------- Status -------
    Power               power_status()           const { return power_.load(std::memory_order_acquire); }
    std::string         offline_reason()         const;
    std::int64_t        error_count()            const { return error_count_.load(std::memory_order_acquire); }
    std::chrono::steady_clock::time_point last_error_at() const;

    // Cross-job quarantine learning (EXPECTATIONS implicit §17): the
    // last time this GPU went through a hard_teardown. The scheduler's
    // teardown_penalty consults this so the next job placement biases
    // away briefly (60 s decay window) — gives the caching allocator
    // headroom + lets driver-side metadata settle. NOT an error; a
    // recently-torndown GPU is healthy, just freshly drained.
    std::chrono::steady_clock::time_point last_teardown_at() const;
    void                record_teardown();

    // Cached default-pool fragmentation ratio, written by the owning GpuRunner's
    // job-boundary probe (sample_fragmentation). The scheduler reads it lock-free
    // for the fragmentation_penalty placement term — NO allocator syscall on the
    // hot path. 0.0 = perfectly packed.

    // HEALTHY transient unavailability for a fragmentation teardown+rebuild.
    // Distinct from go_offline (which is a FAULT: it bumps error_count + emits
    // GpuOffline to the bot). While set, the scheduler excludes this card from
    // auto-routed placement so work moves elsewhere instead of waiting on the
    // teardown — but it is NOT an error and needs no bot round-trip (the local
    // scheduler reroutes; the window is sub-second + anti-thrash-bounded).
    bool                defragging() const { return defragging_.load(std::memory_order_acquire); }
    void                set_defragging(bool on) { defragging_.store(on, std::memory_order_release); }

    // ------- Memory (true values via CUDA APIs) -------
    std::size_t         total_vram_bytes()       const;
    std::size_t         free_vram_bytes()        const;
    std::size_t         reserved_vram_bytes()    const;  // cuDNN ws + ctx
    // Ratchet the measured context/overhead term upward (never down): used by
    // the post-warm re-anchor in main so the reserve reflects what startup
    // actually cost driver-side, not the pre-warm estimate.
    void raise_ctx_overhead(std::size_t measured) {
        if (measured > cuda_ctx_bytes_.load(std::memory_order_acquire))
            cuda_ctx_bytes_.store(measured, std::memory_order_release);
    }
    // Sum of bytes for every model currently resident on this device,
    // sourced from the per-device GpuLedger. EXPECTATIONS §1.14
    // "trivially observable which models AND which Jobs/Stages are
    // loaded on a given GPU and how much memory each consumes."
    std::size_t         resident_model_bytes()   const;

    // Per-card runtime overhead the daemon reserves before any model
    // load. cuDNN workspace comes from the INI's [defaults]
    // cudnn_workspace_mib; CUDA context overhead is measured at
    // dispatcher init (touch a tiny tensor + read free delta).
    // SdxlComponentOwner + reserved_vram_bytes() consume the sum.
    void                set_reserved_overhead(std::size_t cudnn_ws_bytes,
                                              std::size_t cuda_ctx_bytes);

    // Per-card POLICY ceiling on the longest output edge this card may produce
    // (INI `max_output_edge`, [defaults] or per-[GPU-<uuid>]). Unlike the
    // VRAM-derived pixel capacity this is what the OPERATOR allows, not what the
    // card can physically hold, so the two gates are independent and both apply.
    // 0 = unset → not gated (a config-less daemon, or a card whose section and
    // [defaults] both omit the key while an INI is present, still resolves to
    // the [defaults] built-in, so 0 only arises with no INI at all).
    void                set_max_output_edge(int px);
    int                 max_output_edge()  const noexcept;

    // ------- ledger, through the card (step 7 pivot) -------
    //
    // These forward to the per-card GpuLedger. They exist so callers ask the
    // CARD about its memory instead of reaching for a registry object, which is
    // what allows the registry to be folded into Gpu and vram_registry.hpp
    // deleted. Behaviour is identical -- pure forwarding, no policy here.
    // False on a card with no ledger configured (CPU, or unconfigured device).
    // Callers used to spell this `vram_registry_for(dev) != nullptr`; it is a
    // property of the card, so it belongs here.
    // True when this card has a carved arena. Replaces has_ledger(): residency
    // and allocation are one fact now, so there is only one thing to ask about.
    bool        has_residency()          const;
    // EXACT, from our own counters -- not a cudaMemGetInfo poll. What a new
    // allocation can actually reach: the middle plus the weight side.
    std::size_t available_bytes()        const;

    // Claims belong to stage attempts and survive job cancellation until the
    // runner has established CUDA completion. All sibling lanes share this map.
    bool try_claim_stage(const Stage& stage, const std::string& family,
                         const std::vector<torch::Tensor>& inputs, int copy_lane, std::string& reason);
    void release_stage_claim(const std::string& stage);
    bool validate_stage_capacity(const std::string& stage, std::size_t bytes) const;
    [[nodiscard]] std::shared_ptr<const std::string> stage_execution_owner(const std::string& stage) const;
    [[nodiscard]] bool stage_claimed(const std::string& stage) const;
    [[nodiscard]] std::size_t stage_claim_headroom() const;
    struct ComponentProducerQuote {
        std::string stage;
        ComponentPayloadHash payload;
        int copy_lane = -1;
        double remaining_upload_ms = 0.0;
    };
    std::vector<ComponentProducerQuote> component_producer_quotes() const;
    struct StageCompletionQuote {
        std::shared_ptr<const std::string> execution;
        double remaining_ms = 0.0;
    };
    [[nodiscard]] std::vector<StageCompletionQuote> stage_completion_quotes() const;
    [[nodiscard]] std::vector<std::string> active_stage_jobs() const;
    [[nodiscard]] std::vector<std::pair<std::string, std::string>> active_stage_models() const;
    [[nodiscard]] std::size_t active_stage_count() const;
    [[nodiscard]] std::size_t job_reservation_count() const;
    [[nodiscard]] std::size_t occupied_lane_count() const;
    [[nodiscard]] bool has_job_reservation(const std::string& job,
                                           std::uint64_t attempt) const;
    [[nodiscard]] bool video_stages_active() const;
    [[nodiscard]] std::size_t family_active_jobs(const std::string& family) const;
    // `embed`: for the Unknown family, whether the job is an EMBED (rather than
    // an upscale or background removal), when the caller knows.
    [[nodiscard]] bool accepts_job_family(ModelFamily family,
                                          const std::string& job = {},
                                          std::uint64_t attempt = 0,
                                          std::optional<bool> embed = std::nullopt,
                                          const Stage* stage = nullptr) const;

    // ------- THE CARD'S TAGGER -------
    //
    // THE TAGGER IS ITS OWN ENTITY (owner, 2026-10-08). A card whose GPU
    // section pins a tagger is a TAGGING CARD. Its tagger is seated at
    // startup: the weights are loaded and policy-pinned, and a STANDING
    // EXECUTION RESERVATION in the allocator's own ledger holds the weights
    // and one tag job's whole working memory for the life of the process. The
    // reservation is an ordinary execution claim (VmmSpace::claim_execution),
    // so every projection, admission and headroom figure on the card already
    // counts it: no other work is ever planned into that memory, nothing can
    // evict it, and nothing has to be told about it separately. A tag job runs
    // INSIDE that reservation, on the card's tagger lane (its own thread and
    // CUDA stream, beside the card's scheduler slots), so it never waits for a
    // lane or for memory another job holds, and no job of any other kind is
    // ever placed in front of it. Tag jobs queue on the tagger; a busy tagger
    // is a tagger.
    //
    // It was not always so. 2026-09-13/14 routed tag jobs through the staged
    // scheduler as ordinary lane stages and deleted the startup load, and
    // from then a tag job waited for a free lane and for memory like a
    // picture; 2026-10-08 a one-second refusal was put on top, and pictures
    // went out unmoderated or were delayed for hours.
    //
    // THE ONE EXCEPTION is a training job that cannot run on this card at all
    // with the tagger's memory held (set_tagger_withheld): the seat is given
    // up for as long as that job is on the card, the card is not counted or
    // advertised as a tagger in that time, and it is seated again, before any
    // other work is placed, the moment the job has left.
    enum class TaggerSeat {
        None,      // not a tagging card
        Empty,     // marked; nothing held (startup, or given up for training)
        Claimed,   // the reservation is held; the weights are being loaded, or their load failed and waits
        Ready,     // loaded: tag jobs run
        Leaving,   // being unloaded for the training job that needs the card whole
    };
    // Startup, once: this card runs `model` as its tagger.
    void mark_tagger(std::string model);
    [[nodiscard]] std::string tagger_model() const;      // "" = not a tagging card
    [[nodiscard]] TaggerSeat tagger_seat() const;
    // Seated, not withheld, card online: tag jobs placed here run.
    [[nodiscard]] bool tagger_ready() const;
    // An empty seat that should be taken now: not withheld, the card online,
    // and no pause running (defer_tagger_seat; a card found unable to hold
    // its tagger, see claim_tagger_seat).
    [[nodiscard]] bool tagger_seat_due() const;
    // The next attempt at an empty seat waits (kTaggerRetry): what a failure
    // before the reservation was even claimed asks for.
    void defer_tagger_seat();
    // When the seat is next acted on (possibly already past): an empty seat
    // that is not withheld when it is next asked for, a seat held with
    // nothing loaded when its load may be tried again, a withheld tagger
    // still on the card when its unload is next asked for. The scheduler
    // wakes for it then, since no event says that a pause is over. Nothing
    // when the seat is waiting for none of these.
    [[nodiscard]] std::optional<std::chrono::steady_clock::time_point> tagger_seat_asked_at() const;
    // Empty -> Claimed: takes the standing reservation, making room for it by
    // evicting idle residents if it has to. False when the card cannot give
    // it now, or when the seat is not due (tagger_seat_due). `sized`: the
    // budget was worked out for this seating; false when it is the last
    // seating's, taken only to hold the room until a load that failed lately
    // may be tried again (the seat is still sized anew before that load).
    bool claim_tagger_seat(fb::VmmSpace::ExecutionBudget budget, bool sized = true);
    // Claimed -> Ready (the weights are on the card and a forward has run).
    void tagger_seated();
    // Claimed or Leaving -> Empty: the reservation is released. Only when a
    // leave has finished its unload (begin_tagger_leave: the one exception,
    // or a seat that has to be taken again at another size). A load that
    // fails does NOT come here: see tagger_load_failed.
    void release_tagger_seat();
    // A LOAD THAT FAILED KEEPS ITS SEAT. The reservation is not released:
    // the seat stays Claimed, with nothing loaded in it (or with weights
    // that declined to go, which it goes on paying for), and the load is
    // tried again after a while (kTaggerRetry). Released, even for the
    // moment until it was claimed again, the room was other work's to take:
    // planning still called it the tagger's, nothing in the ledger said so,
    // and a card busy enough never got its tagger back.
    //   tagger_load_failed    the load just run did not succeed.
    //   tagger_load_deferred  the wait is not over: a seat claimed now (after
    //                         the one exception, say) only holds its room.
    //   tagger_load_due       Claimed, not withheld, and the wait is over: the
    //                         caller, when no load is running, sizes the seat
    //                         anew (keep_tagger_seat) and loads.
    //   defer_tagger_load     the wait starts again (the sizing failed).
    void tagger_load_failed();
    [[nodiscard]] bool tagger_load_deferred() const;
    [[nodiscard]] bool tagger_load_due() const;
    void defer_tagger_load();
    // The seat held without a load, measured against the size just worked
    // out for it (the sizing takes most of a second, so everything is asked
    // again here):
    //   Keep    it is that size. It is kept, and the caller loads into it:
    //           the seat counts as being loaded from this instant.
    //   Resize  the tagger's file is not what the seat was sized for. Nothing
    //           is changed: the caller has the seat leave
    //           (begin_tagger_leave(resize)), which takes whatever an earlier
    //           load left on the card off BEFORE the reservation that pays
    //           for it is released; the seat is then taken at the new size.
    //   No      no seat is Claimed, one is being loaded, or the tagger has
    //           been withheld meanwhile. Nothing is changed.
    enum class TaggerSeatCheck { Keep, Resize, No };
    [[nodiscard]] TaggerSeatCheck keep_tagger_seat(fb::VmmSpace::ExecutionBudget sized);
    // A seat just claimed (claim_tagger_seat) into which nothing is loaded
    // now: it only holds its room. (From a successful claim until the load is
    // over the seat counts as being loaded, and neither a leave nor a second
    // load can begin on it; a caller that claims without loading says so.)
    void hold_tagger_seat();
    // The seat's last size, also when it has to be worked out again before
    // the next load (tagger_seat_size is nothing then). Nothing before the
    // first sizing.
    [[nodiscard]] fb::VmmSpace::ExecutionBudget tagger_last_size() const;
    // The seat's size as worked out off the scheduler's thread (SchedulerDriver::seat_tagger): the next
    // pass claims the seat at it.
    void note_tagger_size(fb::VmmSpace::ExecutionBudget sized);
    // Ready or Claimed -> Leaving, when the tagger is withheld and no tag job
    // is left on it. The caller then unloads it on the tagger lane's thread:
    // also from a seat that holds no loaded tagger (its load failed), since
    // weights that declined to go may still be on the card. `resize`: a
    // Claimed seat leaves although it is not withheld, to be taken again at
    // another size (keep_tagger_seat). Refused while the seat is being
    // claimed or loaded.
    bool begin_tagger_leave(bool resize = false);
    // Leaving -> the state it left (Ready or Claimed): the unload was
    // declined (something still holds the tagger's module), so its weights
    // are still on the card and the reservation that pays for them stays.
    // Asked again in a moment.
    void tagger_leave_declined();
    // The standing reservation's owner; null unless it is held.
    [[nodiscard]] std::shared_ptr<const std::string> tagger_execution() const;
    // What the standing reservation holds (0 unless it is held): memory no
    // other work on this card can ever be planned into.
    [[nodiscard]] std::size_t tagger_reserved_bytes() const;
    // The reservation the seat was last sized for (weights and one tag job),
    // whether or not it is held now: what a plan must leave free to run
    // beside the tagger. 0 before the first seating.
    [[nodiscard]] std::size_t tagger_room_bytes() const;

    // THE SEAT'S RECORD (plan 9.1 D.8): what the tagger seat was sized from and for. Kept by the card (it was a
    // function static of the tagger kind, beside two more maps keyed by card): written by the seat's sizing and
    // load on the tagger lane, read by every tag job's plan.
    struct TaggerSeatRecord {
        std::string source;                              // the tagger source's payload digest
        std::pair<int, int> largest{1, 1};               // the token grid whose plan holds the most working memory
        std::shared_ptr<const StageResourcePlan> plan;   // the seat's plan, every grid's largest of each part
        // A load into the seat succeeded under this plan: only then do tag jobs commit it, so a plan sized for
        // another source is never committed to the tagger already on the card.
        bool loaded = false;
    };
    [[nodiscard]] std::optional<TaggerSeatRecord> tagger_record() const;
    void set_tagger_record(TaggerSeatRecord record);
    // The record's plan marked loaded; false when the seat was sized again meanwhile (another plan).
    [[nodiscard]] bool mark_tagger_record_loaded(const std::shared_ptr<const StageResourcePlan>& plan);
    // The tagger source (payload digest) whose sizing found a defect of the trace: not swept again until it
    // changes.
    [[nodiscard]] bool tagger_sizing_failed(const std::string& source) const;
    void note_tagger_sizing_failed(std::string source);
    // A declined unload is said when it starts and then once a minute: true when it is to be said now.
    [[nodiscard]] bool tagger_decline_to_say();
    void tagger_decline_cleared();
    // At teardown, while CUDA lives: the record's plan holds the prepared tagger, whose device copy must be freed
    // with its frees fenced (a record left to static destruction: 336 spans quarantined at exit, 12-17).
    void release_tagger_record() noexcept;
    // The size to claim the seat with: as last sized, or nothing when it has
    // to be worked out (never sized yet, or the last load failed and the
    // tagger's file may be what changed).
    [[nodiscard]] fb::VmmSpace::ExecutionBudget tagger_seat_size() const;
    // A tag stage takes its place on this card's tagger. It claims no memory
    // of its own: it runs in the standing reservation. Refused only when the
    // tagger is not ready here, or the stage is already claimed.
    bool claim_tag_stage(const Stage& stage, const std::vector<torch::Tensor>& inputs,
                         std::string& reason);
    // Tag jobs on this card's tagger now: the one running and those queued
    // behind it.
    [[nodiscard]] std::size_t tag_jobs() const;
    // What a stage of other work could ever be given on this card: the card's
    // sealed memory budget (what the allocator's ledger admits against; never
    // the arena's address span, which is larger), less what the tagger holds.
    // A tagger that is WITHHELD for the card's training job is not counted:
    // its memory is that job's the moment its tag jobs are done. The
    // structural "can this card run it at all" tests use this, never
    // arena_total_vram(), or a plan that fits the card only without its
    // tagger, or only by the span, would wait on it for ever.
    [[nodiscard]] std::size_t placeable_vram() const;
    // The same card with nothing taken off for the tagger: what a training
    // job has once the tagger is withheld for it.
    [[nodiscard]] std::size_t whole_vram() const;
    // The tagger lane's runner, around each tag job: lets the card's other
    // runners tell the tagger from a second stage that should not be there.
    void note_tagger_run(bool running) noexcept {
        tagger_running_.fetch_add(running ? 1 : -1, std::memory_order_relaxed);
    }
    [[nodiscard]] int tagger_running() const noexcept {
        return tagger_running_.load(std::memory_order_relaxed);
    }

    // TRAINING OWNS ITS CARD. A training job is designated one card
    // (SchedulerDriver::reconcile_train_demand). From then on that card starts
    // no stage of any job that does not already hold a reservation on it, so
    // the work already there finishes and nothing new lands; once the card is
    // empty the training job's stages -- and only they -- are admitted, until
    // the job is terminal. `job_key` is "<job>@<attempt>", empty to clear.
    //
    // NOT THE TAGGER. It is not one of the card's scheduler slots and holds
    // no reservation among them: tag jobs run on the tagger lane throughout,
    // whoever the card is designated to.
    //
    // Returns whether the card's tagger stopped being withheld with this call
    // (the owner it was withheld for has now left: see set_tagger_withheld),
    // so the caller seats it again at once.
    bool set_training_owner(std::string job_key);
    // THE ONE CASE A TAGGER IS TAKEN OFFLINE: the card's training job has no
    // plan that fits the card with the tagger's memory held, and has one that
    // fits the card whole. The training stage's planning decides that, once
    // per job, and says so here; from then until the job leaves the card, the
    // card is not counted among the burrow's taggers (so the bot stops
    // choosing it, at once if it was the only one), no tag job is placed on
    // it, its seat is given up as soon as the tag jobs already on it are done,
    // and the plans of the job use the whole card. `job_key` is the training
    // owner's. Returns whether this call changed what the burrow advertises.
    bool set_tagger_withheld(const std::string& job_key, bool withheld) const;
    [[nodiscard]] bool tagger_withheld() const;
    // Whether the tagger is withheld for this training job, once one of its
    // stages has been planned here (empty before). "Kept" may still become
    // "withheld" at a later stage of the job, once; never the reverse, so the
    // advert does not flap.
    [[nodiscard]] std::optional<bool> tagger_decision(const std::string& job_key) const;
    [[nodiscard]] std::string training_owner() const;
    // Whether a GPU stage of this training attempt may be admitted here now:
    // the card is designated to it and holds no other job's reservation.
    [[nodiscard]] bool accepts_training_job(const std::string& job, std::uint64_t attempt) const;
    // A training attempt one of whose stages has no execution plan that fits
    // this card's arena at all (not merely not now). Placement records it;
    // the driver then stops designating this card to that attempt, so the job
    // moves to a card that can hold it instead of starving on one that never
    // will. The driver forgets attempts that are no longer live.
    void note_training_misfit(const std::string& job_key) const;
    [[nodiscard]] bool training_misfit(const std::string& job_key) const;
    [[nodiscard]] std::size_t training_misfit_count() const;
    void retain_training_misfits(const std::set<std::string>& live_job_keys);
    void set_video_demanded(bool value) { video_demanded_.store(value, std::memory_order_release); }
    [[nodiscard]] bool video_demanded() const {
        return video_demanded_.load(std::memory_order_acquire);
    }
    // The video jobs (by job id) whose next stage waits for THIS card
    // while their reservation is on another (SchedulerDriver tick): an LTX DiT
    // that only streams where its text encode ran, waiting for the 5090. No
    // other video starts here meanwhile -- it would take the card from the
    // stage that was waiting for it first (glucose 2026-12-08, H3 job 35243856
    // and LTX job 35243844). Replaced whole on every tick.
    void set_video_awaited_by(std::vector<std::string> keys);
    // One more job the card is kept for, at once, between two ticks: a
    // stream verdict that has just said "wait for this card" (gate_streamed_plans).
    void keep_for_video(const std::string& key);
    // The runner is about to execute this claimed stage (native code accounting
    // counts only stages that ran: account_native_code at release).
    void mark_stage_started(const std::string& stage);
    // CUDA work on this card outside any claim (planning a card's pixel
    // ceiling), from begin to end: what the driver takes meanwhile is no
    // running stage's own, nor that of one starting meanwhile.
    void begin_foreign_activity();
    void end_foreign_activity();
    // For as long as it lives.
    class ForeignActivity {
    public:
        explicit ForeignActivity(Gpu& card) : card_(card) { card_.begin_foreign_activity(); }
        ~ForeignActivity() { card_.end_foreign_activity(); }
        ForeignActivity(const ForeignActivity&) = delete;
        ForeignActivity& operator=(const ForeignActivity&) = delete;
    private:
        Gpu& card_;
    };
    [[nodiscard]] bool video_awaited() const;
    // Draining for an image family (SchedulerDriver::reconcile_image_family_demand):
    // jobs of that family wait at the bot with no opening anywhere, this card
    // runs it, and only the one-image-family-at-a-time rule keeps it out. Jobs
    // already reserved here finish; no new job of an image family of lower
    // priority (image_family_priority) starts. Unknown: not draining.
    void set_image_family_demanded(ModelFamily family) {
        image_family_demanded_.store(family, std::memory_order_release);
    }
    [[nodiscard]] ModelFamily image_family_demanded() const {
        return image_family_demanded_.load(std::memory_order_acquire);
    }
    // Whether a job of this image family is refused here now by the
    // image_families limit alone: the image families of the jobs reserved here,
    // with this one, are more than the card may run at once.
    [[nodiscard]] bool image_family_excluded(ModelFamily family) const;
    // Whether this card could be drained for jobs of this image family now: it
    // is on, not given to video, EMBED or training, it runs the family, some
    // image family is below it (image_family_priority), and either it is
    // refused here by the image_families limit alone, or the card is already
    // draining for it and no job of it has the card yet.
    [[nodiscard]] bool drains_for_image_family(ModelFamily family) const;
    // Held for EMBED (owner, 2026-10-16; LLM_DESIGN §4.3): a raw image at the
    // LLM endpoint needs an encoding. Jobs already reserved here finish; no
    // other job starts until no EMBED is pending for the card.
    void set_embed_exclusive(bool value) { embed_exclusive_.store(value, std::memory_order_release); }
    [[nodiscard]] bool embed_exclusive() const {
        return embed_exclusive_.load(std::memory_order_acquire);
    }
    void mark_job_reservation_terminal(const std::string& job, std::uint64_t attempt);
    void mark_job_reservation_weights_done(const std::string& job, std::uint64_t attempt);
    // THE ENCODE HOLD (design 1.1, 2026-12-18). The mark (WorkQueue::on_stage_complete): takes the encode
    // hold for `encode` here -- its NVENC session, by earmark, and its memory, as an execution claim -- and,
    // only then, marks the job weights_done (this card's row and the Job, under this card's claim lock).
    // False with a reason when it cannot: the job then keeps its lane and slot until its encode is done.
    bool reserve_encode(const Stage& encode, const std::shared_ptr<Job>& job,
                        const std::vector<torch::Tensor>& inputs, std::string& reason);
    // The plan an unconsumed hold here will commit for `stage`, and the hold's execution: for placement
    // (Scheduler::place), which does not count the hold's own claim against its own plan.
    struct EncodeHoldPlan {
        std::shared_ptr<const StageResourcePlan> plan;
        std::shared_ptr<const std::string> execution;
    };
    [[nodiscard]] std::optional<EncodeHoldPlan> encode_hold_plan(const std::string& stage) const;
    // Once a scheduler pass. Lets go the holds a job's end set aside (end_job_reservation_), and releases
    // any hold whose job@attempt is not in `live`: none should be found (each is logged as a defect).
    void retain_encode_holds(const std::set<std::string>& live);
    void release_job_reservation(const std::string& job, std::uint64_t attempt);

    // ---- PER-JOB-TYPE PARALLELISM CAP ([GPU-...] max_parallel) -------------
    //
    // parallel_stages is the card's total lane count; this caps how many of
    // those lanes ONE job type may occupy. Set once at startup from the merged
    // [defaults] + [GPU-...] maps.
    //
    // A type with NO entry is UNCAPPED — it inherits parallel_stages. Absence
    // means "no opinion", never "one at a time", so a card that caps only ltx
    // still runs four bgremove jobs in parallel.
    void set_max_parallel(std::map<std::string, int> caps);
    // 0 = this type is disabled here; <0 = uncapped (no entry).
    [[nodiscard]] int max_parallel_for(const std::string& type) const;
    // Residency list for this card, warmth-ordered. ≡ the old
    // vram_registry_for(dev)->snapshot(); /vram and the placement scorer both
    // read it.
    std::vector<ResidentComponent> residency_snapshot() const;

    // Retire the residency entry naming `tenant`. Returns how many were retired.
    std::size_t retire_tenant(const std::string& tenant);
    // ABSENT is NOT a decline (root-cause D3, the orphan veto). "No live row
    // names this tenant" means nothing in the process has a record of those
    // bytes: no tenancy, therefore no unload hook, therefore nothing
    // forwarding through the slot. Reporting it as a decline is what made an
    // orphaned slot unreclaimable by every rung for the life of the process.
    enum class RowRelease { gone, declined, absent };
    RowRelease release_tenant_row(const std::string& tenant);

    // Evict any OTHER video engine's warm-resident DiT from this card before a
    // video DiT loads. The video:1 per-card group cap guarantees no other video
    // job is RUNNING here, so a foreign DiT (H3 ~12 GiB / LTX ~10 GiB) is a
    // FINISHED job's warm cache -- unload_model()'s hook grants because nothing
    // forwards through it, and declines authoritatively if it somehow is held.
    // Keeps whatever matches `keep_subkind` (the engine about to load). Returns
    // bytes reclaimed. Without this, the foreign DiT keeps the weights band full
    // and the incoming DiT spills into the middle, OOMing its own activation.
    std::size_t evict_foreign_video_dits(const std::string& keep_subkind);

    // reclaim_pool_if_tight and peaks() are GONE. The first handed fully-free
    // caching-pool segments back to the driver, because that pool bloated and
    // fragmented across stages -- the "OOM on a roomy card" with 11.5 GB
    // reserved against 5.7 GB live. The arena never returns memory to the
    // driver and coalesces its own free blocks, so there is neither bloat to
    // reclaim nor fragmentation to chase. The second measured stage activation
    // peaks so they could be reserved ahead; nothing forecasts any more.


    // ------- eviction, through the card -------
    // Frees at least `bytes_needed` by evicting non-active entries, hard_active
    // first-protected and soft_active only as a last resort. Returns bytes
    // actually freed -- MEASURED, never predicted, because a shared payload's
    // last holder is the only release that yields anything.

    // OOM recovery ladder. recover_one_oom returning 0 is CORRECT when
    // everything resident is pinned by the running stage -- it means "nothing
    // eligible", not "this tier is dead weight".



    void log_breakdown(std::string_view label);
    // Held EXCLUSIVELY around a defrag teardown so no foreign forward (tagger on
    // the asio pool, http_server) is mid-flight. On a ledger-less card this
    // returns a process-wide dummy: there is nothing to quiesce, and handing
    // back a null reference would be worse than a mutex nobody contends.
    std::shared_mutex& quiesce_mu();
    // Runs live on this card right now (Occupancy): stages on its scheduler
    // slots and tag jobs on its tagger. Read by the runner's contention
    // sample; nothing waits on it.
    int inflight_stages() const;
    // Cumulative ms this CARD had >= 2 reservations in flight, open window
    // included. Sample before and after a stage; the delta is the time that
    // stage genuinely spent sharing the hardware. See GpuLedger::contended_ms.
    std::int64_t contended_ms() const;

    // WHO IS EXECUTING ON THIS CARD RIGHT NOW. Hold one of these across every
    // stage or job run on the card: GpuRunner's two run paths and the WS
    // tagger's direct run. It is what inflight_stages() and contended_ms()
    // count, and what the energy meter divides the card's draw by.
    //
    // These counters used to be maintained by the GpuLedger's reservation
    // count. 364c1fd retired the ledger and left the two atomics on the card
    // with nothing writing them, so for nine days inflight_stages() read 0
    // and contended_ms() never moved: the runner's contention subtraction
    // was dead and queue_stages compute rows billed other jobs' kernels as
    // their own again -- exactly the defect b33ef37 had fixed.
    //
    // `key` is the stage (or job) id: it also registers the calling thread
    // with the CPU meter for the same span, so the row can carry the CPU
    // energy the stage's own thread -- and the pool work it drove -- cost.
    class Occupancy {
    public:
        Occupancy(Gpu& g, std::string key) : g_(&g), cpu_(std::move(key)) { g.note_run_begin(); }
        ~Occupancy() { if (g_) g_->note_run_end(); }
        Occupancy(const Occupancy&)            = delete;
        Occupancy& operator=(const Occupancy&) = delete;
    private:
        Gpu*            g_;
        CpuMeter::Scope cpu_;
    };
    void note_run_begin();
    void note_run_end();

    // ------- Energy -------
    // MICROJOULES this card drew inside [start_ms, end_ms) (UTC wall ms, the
    // same clock queue_stages rows are stamped with), divided at each sample
    // at actual run start/end boundaries -- so the rows of two concurrent stages
    // sum to the card's draw, not twice it. Idle draw between runs belongs
    // to no row.
    //
    // MICROJOULES because they are what the hardware counts, so storage
    // rounds nothing: NVML's counter is millijoules (x1000 exactly), RAPL's
    // is microjoules, and the fallback integrator's mW x ms IS microjoules.
    // Watt-hours were the wrong shape -- 1 mWh is 3.6 J, which at 300 W is
    // 12 ms, and on prod that quantised 30% of sub-5ms rows and (the CPU
    // share being smaller still) 100% of sub-50ms CPU values to a zero
    // indistinguishable from "drew nothing". Divide by 3.6e9 for Wh.
    //
    // nullopt when the window cannot be metered: the card has no NVML
    // meter, or the window predates what the sampler remembers.
    std::optional<std::int64_t> energy_uj_between(std::int64_t start_ms,
                                                  std::int64_t end_ms) const;
    // The card's configured power cap in watts (what nvidia-smi -pl set),
    // as last read by the sampler. 0 = unknown.
    int power_limit_watts() const {
        return power_limit_w_.load(std::memory_order_acquire);
    }
    // Off-ledger consumers (tagger forward, cross-GPU ESRGAN/VAE) currently
    // allocating on this card. Also must be 0 before a teardown.
    int foreign_aux_inflight() const;
    // Rate-limit on defrag teardowns; false means one ran too recently.

    // RAII marker for an OFF-LEDGER forward on this card (tagger, VLM,
    // cross-GPU ESRGAN): bumps foreign_aux_inflight for its lifetime. TELEMETRY
    // ONLY today -- nothing in the tree reads the counter, so it protects
    // nothing; it takes no lock and is not ledger-conditional.
    class ForeignScope {
    public:
        explicit ForeignScope(Gpu& g);
        ~ForeignScope();
        ForeignScope(const ForeignScope&) = delete;
        ForeignScope& operator=(const ForeignScope&) = delete;
    private:
        // A plain back-pointer now. The type erasure existed because the real
        // scope was nested inside the ledger implementation and a nested type
        // cannot be forward-declared, which is what forced this public header to
        // drag in the whole residency implementation. With the ledger gone the
        // counter is a member of Gpu itself and there is nothing to erase.
        Gpu* card_ = nullptr;
    };

    // estimate_eviction is GONE. "What eviction could free, without doing it"
    // is would_need() above (bytes) plus can_ever_fit() (structural). With
    // fixed slots the victim can only be the occupant of the slot being
    // claimed, so the keep-sets its signature took had nothing left to
    // influence -- no subset to search, no soft/hard distinction to weigh.

    TenantId register_model(ComponentTenancy e);
    void        forget_model(TenantId t);
    // The last three the ledger exposed that Gpu did not. With these,
    // SdxlComponentOwner needs no GpuLedger* of its own — the card is the
    // whole residency surface.
    // Every currently-pinned entry. The cross-GPU placement caller passes this
    // as a REAL active keep-set: it runs on a foreign thread concurrent with
    // the winner's own runner, and an empty set would let eviction take that
    // runner's in-flight components (audit HIGH).
    std::unordered_set<TenantId> pinned_model_tokens() const;
    bool        model_resident(TenantId t) const;
    bool        model_pinned(TenantId t) const;
    // Correct a registered entry's byte count after the fact (a loader that
    // learns its true resident footprint only once the weights are up).
    bool        set_model_bytes(TenantId t, std::size_t bytes);

    // Tagger/VLM workspace the ledger must treat as permanently spoken for.

    // ---- Content-keyed residency (plan §7 / §8) --------------------------
    //
    // Answer "what of this set is resident HERE" by CONTENT, not by label.
    // These are what Stage::keep_set() feeds: tokens_for() turns a declared
    // keep-set into the token set admission pins, and warm_bytes() is the
    // placement scorer's warmth answer.
    //
    // warm_bytes REPLACES residency_bonus()/warm_on(), which compared
    // (label, subkind) strings. A label cannot see that two checkpoints share a
    // byte-identical CLIP-L, and it cannot see that the standalone VAE on this
    // card is the same file every checkpoint wants. Matching on payload answers
    // the question directly instead of by string comparison.
    // Key->entry predicate: CONTENT when the key carries a payload, REFERENCE
    // (family, subkind, label) when it does not. See the definition in gpu.cpp
    // for why both forms exist and which caller wants which.
    [[nodiscard]] static bool key_matches_entry(const ContentKey& k,
                                                const ResidentComponent& e) noexcept;

    [[nodiscard]] std::vector<TenantId> tokens_for(
        const std::vector<ContentKey>& keys) const;
    [[nodiscard]] std::size_t warm_bytes(const std::vector<ContentKey>& keys) const;

    // Identity of the residency store backing this card. Two lanes of a split
    // card MUST report the same value; /vram exposes it so a per-lane
    // regression fails loudly at boot rather than as an OOM at 1/N.
    // set_ceiling / set_fence_floor are GONE.
    //
    // They armed the caching allocator's fence at a budget derived from a
    // measured off-pool constant plus an INI safety margin -- a guess at how
    // much of the card someone ELSE was holding, used to keep torch from
    // over-reserving into it. The arena does not need to be told: it takes a
    // real span from the driver at startup and every byte it hands out after
    // that is one it owns. There is no fraction to set and no margin to tune,
    // so the two calls have no replacement rather than a new spelling.
    std::uint64_t residency_store_id() const;
    // reclaimable_bytes / reserved_bytes / offpool_bytes / card_total_bytes /
    // fence_fraction / fence_set_unix_s are GONE with the ledger they described.
    // /vram now prints the arena's own map -- per band live/capacity/virgin plus
    // the slot table -- which answers "how much, and WHERE". A single scalar
    // could never answer the second half, and that gap is what let a request
    // fall through to stock on a card reporting gigabytes free.
    // Total bytes accounted as resident on this card.
    std::size_t resident_bytes() const;
    // Live bytes of one kind's rows on this card (one label's when `label` is given). (It took a family and
    // handed the label to residency's SUBKIND test, so /taggers, /bgremovers and /upscalers never reported a
    // loaded copy.)
    std::size_t resident_bytes_for(ModelSubkind kind, const std::string& label = {}) const;
    // Warm-credit probe: bytes a job whose stack registers under `label`
    // (bare for clean, baked_label(...) for LoRA'd) would pin here.
    std::size_t warm_model_bytes(const std::string& family,
                                 const std::string& label) const;
    // Configuration-pinned resident bytes (family empty = all).
    std::size_t policy_pinned_bytes(const std::string& family) const;
    // Were ledger_free_vram / ledger_total_vram. The names distinguished "what
    // the ledger believes" from "what the driver reports", back when the two
    // could differ and the ledger's figure could be 0 on a failed query. They
    // cannot differ now: the arena is the only thing handing out VRAM on this
    // card, so its accounting IS the answer, and it is exact rather than polled.
    std::size_t arena_free_vram() const;
    // The biggest SINGLE buffer this card can still hand out. Use this, never
    // arena_free_vram(), when choosing the shape of one allocation -- a tile
    // size, a batch width. Free bytes are a sum over a scattered list; this is
    // what a request can actually be given. See Arena::max_contiguous_bytes.
    std::size_t arena_max_contiguous() const;
    std::size_t arena_total_vram() const;

    // STRUCTURAL feasibility: could this card run a job needing `bytes` after
    // evicting everything it is allowed to evict?
    //
    // The scheduler must consult this BEFORE accepting a job, not the
    // free-right-now figure. A card that fails here can never run the work and
    // has to reject so the job reroutes; a card that is merely full accepts and
    // evicts. Placing on the strength of "busy vs full" is how a job lands
    // somewhere it cannot finish and OOMs mid-flight, with the work already
    // partly done and no reroute left to take.
    [[nodiscard]] bool        can_ever_fit(std::size_t bytes) const;
    [[nodiscard]] std::size_t max_available_bytes() const;

    // The arena itself, for the placement queries that have no scalar form:
    // slot_tenant / slot_for / switch_cost / would_need / all_pinned.
    //
    // Exposed rather than mirrored one accessor at a time. Every mirror is a
    // chance for the copy to answer differently from the thing that owns the
    // memory, and this rewrite exists because that kept happening -- the
    // scheduler's byte model and the card's actual occupancy were two records
    // with nothing forcing them to agree.
    //
    // Null when the card has no carved arena (CPU-only, or a device that failed
    // to carve). Callers MUST treat null as "unknown, do not gate", never as
    // "empty": gating on a null arena rejects work from a card that is merely
    // un-instrumented.
    [[nodiscard]] fb::Arena*       arena() noexcept;
    [[nodiscard]] const fb::Arena* arena() const noexcept;

    // How many bytes eviction would have to reclaim before `bytes` is
    // admissible here. 0 = fits now. SIZE_MAX is never returned: a card with no
    // arena answers 0, because "unknown" must not read as "needs eviction".
    [[nodiscard]] std::size_t would_need(std::size_t bytes) const;

    // Every occupied slot is pinned by a live stage. Eviction has nothing to
    // take, so a request that does not fit will not fit by waiting for reclaim
    // -- only by waiting for a stage to finish.
    [[nodiscard]] bool all_pinned() const;

    // CAN THIS CARD HOST A JOB OF N PIXELS? The one implementation.
    //
    // This arithmetic existed twice -- Dispatcher::worker_generate_pixels for
    // the advertised ceiling, and the scheduler's gpu_pixel_capacity for
    // placement -- computing the same thing from the same inputs and free to
    // drift. They did drift: the dispatcher counted stage pins in a figure it
    // calls STATIC, so the advertised maximum resolution fell while a card was
    // busy and rose when it went idle, and placement disagreed with the number
    // the bot had been given.
    //
    //   keep_reserve : the one component held resident across the stage (an
    //                  SDXL UNet, a streamed DiT's window). 0 = use `fallback`.
    //   bpp          : the family's gate coefficient, bytes per output pixel.
    //   assume_idle  : ignore what is pinned RIGHT NOW and answer for an idle
    //                  card -- the "could it ever" form.
    //
    // Returns SIZE_MAX when the card has no carved arena, meaning "unknown, do
    // not gate", and 0 when the fixed costs already exceed the arena.
    [[nodiscard]] std::size_t host_pixels(double bpp,
                                          std::size_t keep_reserve,
                                          std::size_t fallback,
                                          bool assume_idle = false) const;
    void        touch_model(TenantId t);
    void        pin_model(TenantId t, bool pinned, bool policy = false);
    // POLICY PINS ([gpu] `pinned`, plan 9.1): a kind's unit, by name, held on this card for the life of the
    // process. The card keeps them (one record for every kind: the five aux caches each kept their own set):
    // pin_policy pins what is resident now, and the loader asks policy_pinned when it registers a copy made
    // later, so a pin set before or after a load, after an eviction, or for one card only, all hold.
    void        pin_policy(ModelSubkind kind, const std::string& label);
    [[nodiscard]] bool policy_pinned(ModelSubkind kind, const std::string& label) const;
    std::size_t unload_model(TenantId t, bool* forgot = nullptr);

    // ------- admission (step 4) -------
    //
    // PINS, not reservations.
    //
    // Every one of the five entry points that used to live here -- reserve,
    // pin_hold, reserve_aux, try_reserve, and the tri-state AdmissionResult --
    // existed to answer "will this stage's bytes fit, and can I hold them
    // aside until it finishes". The allocator answers that itself now: a
    // request arrives, the arena makes room, the request is served. Reserving
    // ahead reserves nothing, so those are gone rather than renamed.
    //
    // What remains is the half that was never about bytes. Pinning keeps a
    // component's slot from being refilled while a stage is still reading it,
    // and a pinned slot REFUSES refill -- which is what makes evict-then-fill
    // safe instead of hopeful. THE CALLER MUST KEEP THE GUARD ALIVE ACROSS THE
    // FORWARD; dropping it early reopens the eviction-unload-hook UAF that
    // fda9864 closed.
    [[nodiscard]] TenancyPins pin(const std::vector<TenantId>& tenants);
    [[nodiscard]] TenancyPins pin(const std::unordered_set<TenantId>& tenants);

    // ------- NUMA -------
    int                 cpu_numa_node()          const { return numa_node_; }
    // A CUDA device's NUMA node from sysfs (0 on a single-node system, -1
    // unreadable): also for a card no Gpu stands for (the LLM card's ring).
    static int          read_numa_node(int cuda_index);

    // ------- Thermal / power (Step 2: NVML; for now: stubs) -------
    int                 temperature_c()          const { return temperature_c_.load(std::memory_order_acquire); }
    int                 power_draw_watts()       const { return power_draw_w_.load(std::memory_order_acquire); }
    // Degrees of margin remaining to the card's memory-junction / core limits
    // (-1 = the driver does not expose it). Small and shrinking under load is the
    // degraded thermal-interface signature that precedes an Xid 79 bus drop.
    int                 mem_margin_c()           const { return mem_margin_c_.load(std::memory_order_relaxed); }
    int                 gpu_margin_c()           const { return gpu_margin_c_.load(std::memory_order_relaxed); }
    bool                throttled_now()          const { return throttled_.load(std::memory_order_acquire); }

    // Producer for GpuThrottle event. Idempotent on same value — publishes
    // when the card starts or stops throttling, and when, still throttling,
    // `serious` changes. Driven by the NVML probe.
    // serious: one of the reasons is other than the routine ones (the software
    // power cap, the board's own limit).
    void                set_throttling(bool throttling, int temperature_c,
                                        std::string reason = {}, bool serious = false);

    // Start a 5-second NVML poll thread that calls set_throttling with
    // the real driver-reported state. Joined by destructor. Safe to call
    // once per Gpu instance. No-op if NVML init fails (driver mismatch,
    // missing dev node, etc.) so non-Linux/non-NVIDIA builds work.
    void                start_nvml_probe();

    // Stop + JOIN the NVML and recovery probes and drop the EventBus pointer.
    // Idempotent; ~Gpu calls it. Call it explicitly on every path that leaves
    // main() after start_nvml_probe(): the bus is an automatic in main and this
    // object is owned by a function-local static, so without it the probes keep
    // publishing into a destroyed bus for the whole of static destruction.
    void                stop_probes();

    // THE CARD'S PULSE: is the card still answering?
    //
    // A card whose firmware stops (glucose's 5080, 2026-11-13: GSP heartbeat
    // timeout, Xid 154 "GPU Reset Required") returns no error to anybody. The
    // calls made on it simply never come back: the stage running on it hangs,
    // a plan replay on it hangs, and nothing that classifies errors ever sees
    // one. The burrow went on placing work there for as long as it ran, each
    // job lost until the stall watchdog failed it five minutes later.
    //
    // start_pulse starts a thread that every few seconds has the card do the
    // smallest piece of work there is (a 64-byte memset on a stream of its
    // own, then waits for it). check_pulse, called four times a second by
    // main()'s watch thread, takes the card offline (announced: the bot takes its jobs back at once)
    // when a beat has gone unanswered for `hang_seconds`, or has come back with
    // an error several times running; and brings it back when the beats answer
    // again, if it was the pulse that took it offline. hang_seconds 0: no pulse.
    //
    // The thread owns nothing of this object (it may be stuck in the driver
    // for good, so it is never joined): it and the card share PulseState.
    //
    // What check_pulse decides is carried out on a thread of its own
    // (pulse_act_): taking a card offline cancels its jobs, which lets go of
    // tensors on the card, and that may hang with it.
    void                start_pulse(int hang_seconds);
    void                check_pulse();
    // Ends the pulse (the thread is told, not waited for) and check_pulse
    // with it. Called when the daemon begins to shut down.
    void                stop_pulse();
    // A decision of the pulse's is still being carried out (it may be stuck
    // on the card for good). main() asks at exit: with one out, the process
    // ends without its exit handlers, which would tear this object down
    // under that thread.
    bool                pulse_acting() const { return pulse_acting_.load(std::memory_order_acquire); }

    // EXPECTATIONS §8: "self-corrects … advertises online when probe
    // passes." Spawns a recovery probe thread (1 thread per Gpu max,
    // idempotent) that periodically attempts a small cudaMalloc on the
    // device while it's in the Offline state. On success it calls
    // go_online() and the thread exits. Joined by the destructor or
    // by go_online (whichever fires first). Called by oom_recovery
    // when the recovery cascade exhausts.
    void                start_recovery_probe(int probe_interval_s = 10);

    // Active-work state (active_model / current_op / busy / pending_work) lives
    // on Lane — it belongs to the scheduler slot, not the silicon.

    // ------- Lifecycle (publishes events) -------
    // announce=true (default): publish GpuOffline → the bot MarkBurrowDowns the whole burrow (correct for
    // a genuine HARDWARE fault). announce=false: mark the card Offline locally (the scheduler stops placing
    // on it) WITHOUT the broadcast — for a sticky context-corrupting fault on one card of a healthy burrow,
    // so the bot fails just the one job (via the ParamInvalid result) and the burrow stays up (audit B3).
    // restart=true also asks for the supervised process recreation (GpuRecovery::request): the card's context
    // is corrupt (a sticky CUDA fault, a quarantined library) and no probe can bring it back. The caller knows
    // which it is from the failure's reason (takes_card_offline / card_effect), never from these words.
    void                go_offline(std::string reason, bool announce, bool restart);
    // A stopped execution thread cannot be recovered by a device probe.
    void                mark_runner_unavailable(std::string reason);
    void                go_online();

    // Bump the per-GPU error counter without changing power state.
    void                record_error();
    // Shared across lanes: successful GPU execution breaks a failure streak.
    void record_execution_success() noexcept { execution_failures_.store(0); }
    // A failure whose card effect is CountExecutionFailure counts toward the streak that takes the card offline
    // for recreation (GpuRecovery::execution_failures in a row). Any other failure is not counted. True when this
    // one took the card offline.
    bool record_execution_failure(const Failure& failure);


private:
    // THE RETIREMENT INVARIANT (D3): row retirement implies span vacation.
    // Every path that ends a residency row funnels through here. Returns the
    // row's bytes (0 on decline or absent); *forgot distinguishes a granted
    // retirement from a decline for callers that need the tri-state.
    std::size_t retire_row_and_vacate_(TenantId t, bool* forgot = nullptr);

    std::atomic<int> execution_failures_{0};
    int                 cuda_index_;                // physical CUDA device ordinal
    std::vector<int>    lane_indices_;              // scheduler slots on this card
    std::atomic<bool> video_demanded_{false};
    std::vector<std::string> video_awaited_by_;   // (stage_claim_mu_; sorted)
    int foreign_activity_ = 0;                    // (stage_claim_mu_) begin_foreign_activity
    std::atomic<ModelFamily> image_family_demanded_{ModelFamily::Unknown};
    std::atomic<bool> embed_exclusive_{false};
    mutable std::mutex stage_claim_mu_;
    std::string training_owner_;                    // guarded by stage_claim_mu_
    // The training job whose plans were decided against the tagger's room,
    // and which way (see set_tagger_withheld). Guarded by stage_claim_mu_.
    mutable std::string tagger_decided_for_;
    mutable bool tagger_withheld_ = false;
    mutable std::set<std::string> training_misfits_;   // guarded by stage_claim_mu_
    // A finished video's encode, held on this card from the mark until its claim ends. Owns a ledger
    // execution claim (the encode's own new bytes) and an NVENC earmark; letting it go gives back both and
    // cannot throw. Let go only outside stage_claim_mu_ (the arena and the encoder pool are never asked
    // under it), and never by a job's end itself: that runs under WorkQueue::mu_ (cancel, the terminal
    // doors), so the hold of a row that ends is set aside (retired_encode_holds_) for the scheduler's next
    // pass, which is asked for at once.
    struct EncodeHold {
        fb::Arena* arena = nullptr;
        std::shared_ptr<const std::string> execution;     // "encode:<job@attempt>@cuda:<n>#<seq>"; null: empty
        fb::VmmSpace::ExecutionBudget budget{};
        std::shared_ptr<const StageResourcePlan> plan;    // the encode's plan under this earmark
        std::uint64_t earmark = 0;                        // release_video_encoder_earmark
        std::string stage, job;                           // the encode stage's id; its job
        std::uint64_t attempt = 0;
        int cuda = -1;
        const char* release_reason = "claim-ended";       // logged when it is let go
        EncodeHold() = default;
        EncodeHold(EncodeHold&& other) noexcept { *this = std::move(other); }
        EncodeHold& operator=(EncodeHold&& other) noexcept;   // leaves `other` empty
        EncodeHold(const EncodeHold&) = delete;
        EncodeHold& operator=(const EncodeHold&) = delete;
        ~EncodeHold() { release(); }
        void release() noexcept;
    };
    struct StageClaim {
        std::string stage, job, family, model;
        std::string op;   // the stage's op tag (account_native_code at release)
        // Execution began (mark_stage_started), and no other claim was made on
        // the card since: what the driver took meanwhile is this stage's alone.
        bool started = false, alone = false;
        std::uint64_t attempt = 0;
        std::vector<StageExecutionMember> members;
        fb::VmmSpace::ExecutionBudget budget{};
        std::chrono::steady_clock::time_point predicted_completion{};
        std::chrono::steady_clock::time_point predicted_upload_ready{};
        std::vector<std::pair<ComponentPayloadHash, int>> transfer_producers;
        // Only exact resident payloads earn sharing credit. Unresolved and
        // differently represented copies remain charged independently.
        std::vector<fb::VmmSpace::SharedAllocation> shared;
        std::shared_ptr<TenancyPins> resident_hold;
        std::vector<torch::Tensor> inputs;
        std::shared_ptr<const std::string> execution;
        // The encode hold this claim runs under (an encode's claim always has one): released with the claim.
        std::optional<EncodeHold> encode_hold = std::nullopt;
    };
    // The fields every claim starts from. Empty, with the reason, when the stage names no member.
    [[nodiscard]] std::optional<StageClaim> make_stage_claim_(const Stage& stage, const std::string& family,
        const std::vector<torch::Tensor>& inputs, std::shared_ptr<const std::string> execution,
        std::string& reason) const;
    // The job's row here ends (terminal, or moved to another card): let go now, or, while a claim of the job
    // still runs here, marked and let go when its last claim retires.
    void end_job_reservation_(const std::string& job, std::uint64_t attempt, bool terminal);
    // Whether a stage claim here names the job's attempt.
    [[nodiscard]] bool job_claimed_locked_(const std::string& job, std::uint64_t attempt) const;
    // Earmarks the card's encoder for the encode, plans it under that earmark and claims the plan's bytes.
    // Empty, with the reason, when the session or the room is not to be had now. Never called under
    // stage_claim_mu_.
    [[nodiscard]] std::optional<EncodeHold> take_encode_hold_(const Stage& stage, const std::string& job,
        std::uint64_t attempt, const std::vector<torch::Tensor>& inputs, std::string& reason);
    std::atomic<std::uint64_t> encode_hold_seq_{0};
    std::vector<EncodeHold> retired_encode_holds_;   // (stage_claim_mu_; let go by retain_encode_holds)
    std::unordered_map<std::string, StageClaim> stage_claims_;
    // The tagger's seat and the tag stages on it. Guarded by stage_claim_mu_.
    // Tag stages are NOT in stage_claims_ and hold no job reservation: every
    // count of the card's scheduler slots and of the jobs on them is of other
    // work only.
    TaggerSeat tagger_seat_ = TaggerSeat::None;
    TaggerSeat tagger_left_ = TaggerSeat::Ready;   // what a Leaving seat was (tagger_leave_declined)
    bool tagger_loading_ = false;                  // Claimed, and being claimed or loaded (hold_tagger_seat)
    std::string tagger_model_;
    std::shared_ptr<const std::string> tagger_execution_;
    fb::VmmSpace::ExecutionBudget tagger_budget_{};       // of the reservation held now
    fb::VmmSpace::ExecutionBudget tagger_room_{};         // as last sized
    std::chrono::steady_clock::time_point tagger_retry_at_{};
    std::chrono::steady_clock::time_point tagger_load_at_{};   // a failed load is tried again from then
    std::chrono::steady_clock::time_point tagger_leave_at_{};  // a declined unload is asked again from then
    // Since when the card has not been able to give an empty seat its
    // reservation (zero: it has not been refused), when it may next be asked,
    // and how often running it has been found unable to hold its tagger at
    // all. See claim_tagger_seat.
    mutable std::chrono::steady_clock::time_point tagger_refused_since_{};   // (set_tagger_withheld is const)
    std::chrono::steady_clock::time_point tagger_next_claim_at_{};
    int tagger_cannot_hold_ = 0;
    bool tagger_room_stale_ = false;   // the seat is sized anew before it is next claimed
    // (stage_claim_mu_ held) A tagging card without its tagger, whose seat is
    // due: THE TAGGER COMES FIRST, so the card starts no other stage until
    // the seat's reservation is held.
    [[nodiscard]] bool tagger_seat_due_locked_() const;
    // occupied_lane_count with stage_claim_mu_ already held.
    [[nodiscard]] std::size_t occupied_lanes_locked_() const;
    // One job per lane (try_claim_stage). A claim member's standing, read
    // before stage_claim_mu_ (the work queue and the other cards lock their own).
    struct MemberLane {
        std::string key;            // job@attempt
        bool takes_lane = true;     // Job::counts_toward_main_lane
        bool forced_move = false;   // held on another card that cannot run this stage
        bool weights_done = false;  // Job::weights_done: a video in its encode
        std::shared_ptr<const Job> job;   // read again under the claim lock when its row is made
    };
    [[nodiscard]] std::vector<MemberLane> member_lanes_(const Stage& stage) const;
    // Whether the members new to this card find lanes for themselves here.
    [[nodiscard]] bool lanes_admit_locked_(const std::vector<MemberLane>& members) const;
    std::unordered_map<std::string, StageClaim> tag_claims_;
    std::atomic<int> tagger_running_{0};
    struct JobReservation {
        std::string job;
        std::uint64_t attempt = 0;
        std::string family;
        bool established = false;
        bool terminal = false;
        // A later stage established the attempt on another card. Keep this
        // card's policy row until its final local claim retires: parallel DAG
        // branches may still be executing here during the migration.
        bool moved = false;
        // The job holds one of the card's lanes (Job::counts_toward_main_lane:
        // a text embed does not, so it never waits for a lane or takes one).
        bool takes_lane = true;
        // Job::weights_done: only weightless stages (a video's encode) are
        // left. The reservation still admits the job's own stages, but holds
        // no lane and counts in no exclusion or max_parallel limit.
        bool weights_done = false;
        // Its encode's hold, from the mark (reserve_encode) until the encode's claim takes it. While it is
        // here the card keeps its last idle lane for that encode (see try_claim_stage).
        std::optional<EncodeHold> encode_hold = std::nullopt;
    };
    // Per-card job ownership outlives individual stage claims. In particular,
    // video:1 must remain held while a video job moves from text encode through
    // denoise, decode and NVENC; otherwise another lane can enter in the gaps.
    std::unordered_map<std::string, JobReservation> job_reservations_;
    std::map<std::string, int> max_parallel_;
    std::string         uuid_;
    std::string         name_;
    cudaDeviceProp      props_{};
    GpuArch             arch_ = GpuArch::Unknown;
    int                 cc_   = 0;
    int                 numa_node_ = -1;

    // Nullable for tests; not owned. Atomic: stop_probes clears it while a
    // pulse action (pulse_act_) may still be publishing; every user loads it once.
    std::atomic<EventBus*> bus_{nullptr};

    std::atomic<Power>  power_{Power::Online};
    std::atomic<std::int64_t> error_count_{0};
    std::atomic<bool>   throttled_{false};
    // Whether the throttle last announced had a reason other than the routine ones (see set_throttling); false
    // when not throttling. Touched only by the telemetry probe thread, in set_throttling.
    bool                throttle_serious_ = false;
    std::atomic<int>    temperature_c_{0};
    std::atomic<int>    power_draw_w_{0};
    std::atomic<std::size_t> cudnn_ws_bytes_{0};
    std::atomic<std::size_t> cuda_ctx_bytes_{0};
    std::atomic<int>    max_output_edge_{0};   // 0 = unset → policy gate off
    std::atomic<bool>   defragging_{false}; // healthy transient: out of placement for a teardown
    std::atomic<bool>   nvml_stop_{false};
    // Thermal margins to the card's own limits (degrees remaining), -1 = unavailable.
    // Consumer cards do not expose a raw hotspot reading; these margins are what a
    // degrading thermal interface actually eats into, and they move long before core
    // temperature looks alarming. Sampled by the NVML probe.
    std::atomic<int>    mem_margin_c_{-1};   // memory-junction margin
    std::atomic<int>    gpu_margin_c_{-1};   // core-max margin
    std::chrono::steady_clock::time_point last_thermal_warn_{};
    // Append one telemetry sample to the on-disk trace. MUST hit disk: an Xid 79 /
    // node-condemn event takes every in-memory sample with it, so a trace that only
    // lives in RAM is worthless for exactly the failure it exists to diagnose.
    void append_thermal_trace(int core_c, int mem_margin_c, int gpu_margin_c,
                              int slowdown_margin_c, int watts, bool throttling);
    std::thread         nvml_probe_thread_;
    std::atomic<bool>   recovery_probe_running_{false};
    std::atomic<bool>   recovery_probe_stop_{false};
    std::thread         recovery_probe_thread_;

    // Serializes announced offline snapshot/publication with recovery. Quiet
    // exclusions from storage cleanup never acquire it; state_mu_ is released
    // before queue snapshots.
    std::mutex          lifecycle_mu_;
    // (see start_pulse) Written by the pulse thread, read by check_pulse.
    struct PulseState {
        std::atomic<bool>         stop{false};
        std::atomic<std::int64_t> beat_started_ms{0};   // steady clock; 0 between beats
        std::atomic<int>          good_beats{0};        // answered without error, in a row
        std::atomic<int>          bad_beats{0};         // answered with an error, in a row
        std::atomic<int>          last_error{0};        // the cudaError_t of the last bad beat
    };
    std::shared_ptr<PulseState> pulse_;
    std::int64_t        pulse_hang_ms_ = 0;
    // The reason check_pulse took the card offline with; empty when it has not
    // (only check_pulse's caller, main()'s watch thread, reads or writes it,
    // and the two clocks below).
    std::string         pulse_lost_reason_;
    std::int64_t        pulse_last_check_ms_ = 0;   // check_pulse's own last run
    std::int64_t        pulse_dead_since_ms_ = 0;   // first of an unbroken run of checks that found the card silent; 0: none
    // A decision of check_pulse's is being carried out (pulse_act_).
    std::atomic<bool>   pulse_acting_{false};
    // error_count() as the pulse's own go_offline left it; -1 until it has returned.
    std::atomic<std::int64_t> pulse_offline_errors_{-1};
    void                pulse_act_(std::function<void()> action);
    // Tells the bus the card is offline, with the jobs on its lanes (go_offline's announcement).
    void                announce_offline_();
    // The pulse's go_offline: announced, also when the card was already
    // offline but the bus never told (taken offline quietly). Returns
    // error_count() as this call left it, read under the same lock as the
    // transition, so an error counted from then on is seen as a later one.
    std::int64_t        go_offline_for_pulse_(std::string reason);

    mutable std::mutex  policy_pins_mu_;   // leaf
    std::set<std::pair<std::uint8_t, std::string>> policy_pins_;

    // The tagger seat's record (above). LEAF: never held across a call into the arena, the pool, residency or
    // another Gpu lock (the sizing and the load write it from the tagger lane while claims run, so
    // stage_claim_mu_ is not used for it).
    mutable std::mutex  tagger_record_mu_;
    std::optional<TaggerSeatRecord> tagger_record_;
    std::string         tagger_failed_sizing_;
    std::chrono::steady_clock::time_point tagger_decline_said_{};

    mutable std::mutex  state_mu_;
    bool               runner_unavailable_ = false;
    std::string         offline_reason_;
    // The bus has been told of the card's present offline state (cleared by
    // go_online). A card taken offline quietly has it false.
    bool                offline_announced_ = false;
    std::chrono::steady_clock::time_point last_error_at_{};
    std::chrono::steady_clock::time_point last_teardown_at_{};

    // THE CARD'S LEDGER, owned here.
    //
    // It used to live in a process-global table keyed by cuda_index, reached
    // through vram_registry_for(device). That table existed only because the
    // ledger had no owner: Gpu was a per-LANE object, so N lanes on one card
    // could not each hold one without the split-brain 3c2c103 fixed. Gpu is the
    // physical card now, so "one ledger per card" is structural rather than a
    // convention the global table had to enforce -- and the table, its mutex,
    // install_vram_registry() and uninstall_vram_registry() are all deleted.
    //
    // Created on first use rather than in the constructor: Gpus::init() runs
    // before any CUDA context work that the registry's own ctor would trigger,
    // and a card the daemon never touches should not pay for a ledger.
    // The per-card ledger object is gone. Residency lives in the arena, which
    // is per-device and created at carve, so there is no second object to
    // lazily construct and no once_flag to guard it.
    //
    // These counters were fields of that object. They are card state, not
    // allocator state -- how many stages are mid-flight, how long they spent
    // contending, whether a foreign forward (tagger, http_server) is running --
    // so they move onto the card itself rather than following the ledger out.
    std::atomic<int>          inflight_stages_{0};
    std::atomic<std::int64_t> contended_ms_{0};
    std::atomic<int>          foreign_aux_{0};
    // The contention clock behind contended_ms(): open while >= 2 runs are
    // live, closed (and its span banked into contended_ms_) on the way back
    // down. Same arithmetic GpuLedger::note_inflight_delta had.
    mutable std::mutex        occ_mu_;   // locked from const contended_ms()
    bool                      contended_open_ = false;
    std::chrono::steady_clock::time_point contended_since_{};

    // ------- Energy meter -------
    // A ring of (wall ms, microjoules since the sampler started, runs live),
    // taken every 100 ms by the NVML thread. Microjoules come from the
    // driver's own energy counter where the card has one (millijoules,
    // integrated far faster than we could sample) and from trapezoid-
    // integrated power draw where it does not -- mW x ms is exactly uJ.
    // 36,000 samples = one hour: longer than any single stage lives between
    // starting and having its row published.
    struct EnergySample {
        std::int64_t  wall_ms;
        std::uint64_t uj;
        int           runs;
    };
    static constexpr std::size_t kEnergyRing = 36000;
    void energy_sample(std::int64_t wall_ms, std::uint64_t uj);
    // Size the ring and forget every sample: at probe start, and when the
    // sampler changes source (the two sources' baselines are unrelated).
    void energy_reset();
    void energy_occupancy(int runs);
    struct EnergyOccupancy { std::int64_t wall_ms; int runs; };
    std::deque<EnergyOccupancy> energy_occupancy_;
    mutable std::mutex        energy_mu_;
    std::vector<EnergySample> energy_ring_;
    std::size_t               energy_head_ = 0;   // next write slot
    std::size_t               energy_count_ = 0;  // <= kEnergyRing
    std::atomic<int>          power_limit_w_{0};
    // Held EXCLUSIVELY when something must observe the card at rest. Nothing
    // tears the card down any more, but a slot refill still wants to know no
    // foreign forward is mid-flight.
    std::shared_mutex         quiesce_mu_;

    static GpuArch arch_from_cc(int major, int minor);

};

// R1 immediate-reclaim hook body (wired into VmmSpace at startup): evict
// unpinned residency on `cuda_dev` until `need` beyond current free is
// available, market-priced, never sleeping. Returns bytes freed.
std::size_t vmm_immediate_reclaim(int cuda_dev, std::size_t need);
// Fence-sweep hook body (round-6): lift the vacate fences on `cuda_dev`
// whose events have fired, so the ladder's fence census is current before
// it decides whether evicting could serve an ask. Takes only the arena mu_;
// never waits on the device.
void vmm_fence_sweep(int cuda_dev) noexcept;

// R2: the executing stage's identity, visible to reserve_stage_run so its
// structural-refusal terminal can request a progress-stamped torch grant.
// Thread-local, installed by the runner around stage execution; nullptr on
// threads not running a stage (the terminal then falls straight to refusal).
class Stage;   // fwd — gpu.cpp reads the live counters through it
struct StageCtx {
    std::string  job;      // JobId (string alias; job.hpp not pulled in here)
    std::string  stage;    // StageId
    std::string  op_tag;
    // LIVE stage, for reading oom_attempts()/requeue_count() AT REQUEST TIME
    // (audit C8: stamps snapshotted at stage start were stale after the OOM
    // ladder bumped the counters, wrongly denying/granting torches). Owned
    // by the runner's work item; valid for the ctx's install window.
    const Stage* live = nullptr;
    // The reserve path's about-to-pin keep set, published for the make_room
    // window only (audit C10): the R1 reclaim hook honors it so a stage
    // cannot self-evict components it is one instruction from pinning.
    const std::unordered_set<TenantId>* keep = nullptr;
};
const StageCtx* current_stage_ctx() noexcept;
void set_current_stage_ctx(const StageCtx* c) noexcept;   // RAII at the caller

// `sacrificial` (optional): tenants the REQUESTING stage names as its own
// job's just-used, store-warm components — evictable BY THIS RESERVE when the
// only alternative left is the torch rung (owner doctrine: hot weights are a
// preference, never a veto for the job's own progress). It is the keep set's
// mirror: keep says "never displace these for me", sacrificial says "displace
// MINE before you torch the card". It changes NOTHING on the routine path —
// the market and backstop still evict cold tenants first and the hot veto
// still spares these against every OTHER job's reserve — so the family's
// warmth preference survives everywhere except the one rung where the card
// was about to be torched (which would have dropped them anyway, after
// killing peers). See the SELF-SACRIFICE rung in reserve_stage_run for the
// safety sequencing (lane-stream drain + decline-honouring unloads).
void require_stage_capacity(Gpu& card, std::size_t bytes);

[[nodiscard]] TenancyPins reserve_stage_run(
    torch::Device dev, const char* family, const char* stage, std::size_t need,
    const std::unordered_set<TenantId>& keep, std::size_t churn_floor,
    const std::unordered_set<TenantId>& sacrificial = {});

// THE VRAM INVENTORY (owner-requested, 2026-08-10). Logged on EVERY wont_fit
// and OOM for the relevant device: one line per named resident component
// (registry view, largest first), a rollup of unnamed live allocations by
// (lane, lifetime) from the tracer, the arena band occupancy, and the
// stock/driver figures. The point is that "that VAE was 30 GB?!" or "why are
// there 391 workspaces?!" is readable directly in the log at the failure,
// with no forensics session. Rate-limited per device (2 s) so an OOM storm
// prints the picture, not a flood.
void log_vram_inventory(int device, const char* why);

// The 1-D memory map, one printable line per extent ("yiffymix_v52XL.unet=4.8gb",
// "free_space_hole=1.2gb", "pending_free=256mb", stage scratch with progress).
// Also serialized by the WS/REST vram endpoints so it is queryable ANY time,
// not only at failures.
[[nodiscard]] std::vector<std::string> vram_map_lines(int device);

}  // namespace foxburrow
