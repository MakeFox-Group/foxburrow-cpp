#pragma once

#include "foxburrow/content_key.hpp"
#include "foxburrow/plan_dim.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <functional>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <span>
#include <string_view>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace foxburrow {

class Gpu;
struct GpuConfig;
class ConvolutionPlan;
class AttentionPlan;
struct SageAttentionPlan;
class ModelBase;
class Stage;
class Job;

// Transfer forecasts never grant allocation sharing. The resident key names
// the exact full representation that can serve this branch.
struct ComponentTransferDemand {
    ContentKey resident_key;
    std::size_t resident_upload_bytes = 0;
    std::size_t streamed_forward_bytes = 0;
    std::uint64_t forwards = 1;
    bool resident_allowed = true;
    bool minimum_forward_bound = true;
    int copy_lane = -1;
};
// The queued stages' certain next uses of one card's residents: for each payload, how many
// stages that have not started yet declare it in their keep-set (WorkQueue::upcoming_component_uses).
using UpcomingComponentUses = std::unordered_map<ComponentPayloadHash, int>;

struct ComponentDemandSnapshot {
    struct Entry {
        std::shared_ptr<Stage> stage;
        std::shared_ptr<Job> owner;
        int assigned_lane = -1;
        std::vector<ComponentTransferDemand> components;
    };
    std::vector<Entry> entries;
};
std::shared_ptr<const ComponentDemandSnapshot> capture_component_demand(const Stage& candidate);

namespace nvfp4 { struct LinearPlan; }

inline std::size_t checked_resource_add(std::size_t a, std::size_t b) {
    if (b > std::numeric_limits<std::size_t>::max() - a)
        throw std::overflow_error("stage resource byte addition overflow");
    return a + b;
}

inline std::size_t checked_resource_mul(std::size_t a, std::size_t b) {
    if (a && b > std::numeric_limits<std::size_t>::max() / a)
        throw std::overflow_error("stage resource byte multiplication overflow");
    return a * b;
}

struct StreamingLayoutPlan {
    std::string name;
    std::uint64_t layout_hash = 0;
    std::size_t entry_bytes = 0;
};

struct ResidentLoadLayoutPlan {
    std::string name;
    std::uint64_t layout_hash = 0;
    std::size_t bytes = 0;
};

// One published output as its stage's plan predicts it: what the bus will hold at `slot` when the stage ends.
// A template evaluates every number at the job's sizes, as it does a plan's fields.
struct PlannedOutput {
    int slot = 0;
    std::vector<std::int64_t> sizes, strides;
    std::int64_t storage_offset = 0;
    std::int64_t storage_bytes = 0;   // the storage's bytes as asked (fb::output_bytes' formula before alignment)
    int dtype = 0;                    // c10::ScalarType's number (this header does not include torch)
    // Published in host memory (a decoded picture), declared by its stage and never by a trace: not stored
    // with a plan, and its phantom is a host tensor.
    bool host = false;
    bool operator==(const PlannedOutput&) const = default;
};

namespace plan {
struct StageOffsetsSource;   // (plan_offsets.hpp)
}  // namespace plan

// One executable alternative. Fields describe simultaneous peak ownership;
// neither a cache label nor a byte count grants a sharing credit. The allocator
// resolves immutable allocation generations when it commits this declaration.
struct StageResourcePlan {
    std::string representation;
    // Storage-only alternatives execute the same operators as this reference.
    // A cold alternative cannot claim faster math by losing the reference's
    // measured compute history. Transfer remains separately priced.
    std::string compute_reference;
    // The same floor from several references: this plan is priced no faster
    // than any of them that has been measured, at its own work and launch
    // count. A training segment's alternatives name every faster alternative
    // of their kind here.
    std::vector<std::string> compute_floors;
    // Exact components compatible with this representation. In particular a
    // streamed alternative cannot retain a full resident module by label.
    std::vector<ContentKey> retained_components;
    std::vector<ComponentTransferDemand> component_transfers;
    // Mandatory phase exclusions, priced before admission and verified before
    // any execution allocation. Pinned residents cannot be retired.
    std::vector<std::string> required_absent_subkinds;
    // Final storage for one contiguous component load, excluding factors or
    // auxiliary branches attached after that load has closed its slot.
    std::vector<ResidentLoadLayoutPlan> resident_load_layouts;
    std::vector<StreamingLayoutPlan> streaming_layouts;
    std::vector<std::shared_ptr<const ConvolutionPlan>> convolution_plans;
    std::vector<std::shared_ptr<const nvfp4::LinearPlan>> nvfp4_plans;
    std::vector<std::shared_ptr<const AttentionPlan>> attention_plans;
    std::vector<std::shared_ptr<const SageAttentionPlan>> sage_plans;
    std::vector<std::shared_ptr<ModelBase>> prepared_models;
    std::size_t resident_weights_bytes = 0;
    std::size_t streaming_ring_bytes = 0;
    std::size_t graph_storage_bytes = 0;
    // E61: the plan's replay lives wholly in its graph pool (graph_storage_bytes), its operators' library workspaces
    // among its Meta allocations there -- the training graph plans, which set it -- so workspace_bytes() funds no
    // library_workspace_bytes beside the pool (no finish subtracted it from a peak, as an eager plan's does).
    // library_workspace_bytes stays the run's bound for library operators either way. Not a stored field: the plan
    // store refuses a plan carrying it (training plans are untemplated).
    bool workspaces_in_graph_pool = false;
    // Exact best-fit cache high-water from metadata allocation/free replay.
    // This ephemeral execution pool stays in the workspace population and
    // retains its own stream completion obligations after logical release.
    std::size_t workspace_reuse_bytes = 0;
    // Block sizes the stage grows its workspace pool to before it runs, in
    // the order the replay grew them (the replay did the same first, so
    // workspace_reuse_bytes includes them). Empty for every stage that lets
    // its pool grow as it goes. A training segment of several batch shapes
    // fills this with the pool its largest shapes need: a best-fit pool that
    // never splits a block otherwise ends up holding a full set per shape
    // whenever a smaller shape happens to run first.
    std::vector<std::size_t> workspace_prewarm;
    // E40: every block the plan's pool simulation grew, at the end of a training segment's replay (its captured
    // graphs' pool, or its workspace pool): what the stage's real pool is compared with at the segment's end, the
    // blocks the simulation did not grow named. Set only by replay_training_plan (inside the training stage's
    // trace, so the in-memory memo keeps it with the plan); not written by plan_store (training plans are not
    // stored: write_plan refuses a plan that carries one) nor compared by settle; empty for every other plan, and
    // the stage compares nothing against an empty one.
    std::vector<std::size_t> simulated_pool;
    // E39: the plan system's word for how THIS request was answered (plan_stage's [plan] outcome: memo, template,
    // template+verify, trace, ...), said on the stage's [stage-plan] line so a stage that outgrows its plan names
    // the answer it ran on. A templated memo hit names the answer that made the remembered plan too, "memo<word"
    // (most stages are answered at admission and hit the memo at their own request). A merged stage names each of
    // its plans' words, comma-separated. Empty for a plan built outside plan_stage; never stored or compared.
    std::string answer;
    // E23 step 9: where this stage's static offsets come from (plan_offsets.hpp: the answer's variant, bindings,
    // card and simulation), set by the plan cache on an answer a variant evaluated; null for every other plan, and
    // dropped where plans are combined into one stage (one simulation no longer describes its run). The execution
    // pool takes them at its first allocation; a plan whose workspace_reuse_bytes differs from the source's (changed
    // after its answer) takes none.
    std::shared_ptr<const plan::StageOffsetsSource> offsets;
    // The one way a plan gives up its offsets (combined into a stage one simulation no longer describes, or
    // rewritten after its answer): a plan whose region was to SERVE (9f (B)) and still carries its served figure is
    // funded with its pool figure and prewarm again -- the served figure (region + residual + kept) holds only for
    // the run its region serves.
    // Before any use of workspace_reuse_bytes in a combination (plan_offsets.cpp).
    void drop_offsets();
    // The serving decision undone, the offsets kept for a shadow measurement: a plan kept past its answer (a
    // tagger's seat), which no later answer re-decides and so no revocation could reach.
    void unserve();
    std::size_t retained_input_bytes = 0;
    std::size_t input_copy_bytes = 0;
    std::size_t output_bytes = 0;
    std::size_t activation_bytes = 0;
    std::size_t library_workspace_bytes = 0;
    std::size_t transient_load_bytes = 0;
    std::size_t external_bytes = 0;
    // The part of external_bytes kept for the code this op's first run on the
    // card will load (native_code_forecast). A first run's room only: never a
    // reason to call a card unable to hold the stage (structural_bytes).
    std::size_t first_run_code_bytes = 0;

    bool streamed = false;
    // A streamed plan of a stage the card lists in stream_when_best: it counts
    // for structural fit, but is used only when stream_clearly_best agrees.
    bool stream_when_best = false;
    int tile_width = 0;
    int tile_height = 0;
    int tile_frames = 0;
    int tile_batch = 1;
    std::int64_t attention_query_tile = 0;
    int prefetch_depth = 0;
    std::int64_t linear_output_tile = 0;
    // A text EMBED plan's batch budget (text_embed_batch_tokens when planned):
    // the run splits its texts into exactly the planned forwards. 0 otherwise.
    std::int64_t text_embed_batch_tokens = 0;
    std::uint64_t forward_count = 1;
    std::size_t initial_h2d_bytes = 0;
    std::size_t h2d_bytes_per_forward = 0;
    double compute_ms = 0.0;
    double compute_operations = 0.0;
    std::uint64_t operator_invocations = 0;
    // The part of the two above run once a stage, not once a forward (plan::OnceWorkScope: MOSS's reference
    // pass): a builder that scales a replay's forwards to the run's leaves it as it is.
    double once_compute_operations = 0.0;
    std::uint64_t once_operator_invocations = 0;

    // False until every allocation family has an explicit source/layout or a
    // measured library-workspace bound. An incomplete declaration cannot be
    // represented as production evidence by a successful small workload.
    bool complete = false;
    // The stage's published outputs as this plan predicts them (PlannedOutput), for planning its consumers
    // before it ends. Empty: not declared (its request named no output slots).
    std::vector<PlannedOutput> outputs;

    [[nodiscard]] bool tiled() const noexcept {
        return tile_width > 0 || tile_height > 0 || tile_frames > 0 || attention_query_tile > 0;
    }
    [[nodiscard]] std::size_t durable_bytes() const {
        return checked_resource_add(checked_resource_add(resident_weights_bytes,
            streaming_ring_bytes), graph_storage_bytes);
    }
    [[nodiscard]] std::size_t workspace_bytes() const {
        // (E61: a plan whose workspaces live in its graph pool funds them there, not again here)
        const auto library = workspaces_in_graph_pool ? std::size_t{0} : library_workspace_bytes;
        if (workspace_reuse_bytes)
            return checked_resource_add(
                checked_resource_add(checked_resource_add(input_copy_bytes,
                    transient_load_bytes), workspace_reuse_bytes),
                library);
        std::size_t n = input_copy_bytes;
        for (const auto value : {output_bytes, activation_bytes, library, transient_load_bytes})
            n = checked_resource_add(n, value);
        return n;
    }
    [[nodiscard]] std::size_t total_bytes() const {
        return checked_resource_add(checked_resource_add(durable_bytes(), workspace_bytes()),
            checked_resource_add(retained_input_bytes, external_bytes));
    }
    // What the stage needs of a card once its code is there: the test of
    // whether a card can ever hold it (structural fit, never-fits records).
    [[nodiscard]] std::size_t structural_bytes() const {
        const auto total = total_bytes();
        return total > first_run_code_bytes ? total - first_run_code_bytes : 0;
    }
    [[nodiscard]] std::size_t h2d_bytes() const {
        if (forward_count > std::numeric_limits<std::size_t>::max())
            throw std::overflow_error("stage resource forward count overflow");
        return checked_resource_add(initial_h2d_bytes,
            checked_resource_mul(h2d_bytes_per_forward,
                                 static_cast<std::size_t>(forward_count)));
    }
};

// PLACEMENT NEVER TRACES. On a thread inside this scope plan_stage answers only from what it remembers (a
// memo, or a template that applies); where it would trace it throws PlanNotBuilt, and a verification it
// would make is left to a plan worker. Placement reads plans the workers built (SchedulerDriver::plan_built),
// but a key can move after the build (card state some plans key on): a trace there stopped every placement
// for its length (an ESRGAN tile trace, glucose 2026-12-16 18:05 until its SIGTERM).
class PlanNoTraceScope {
public:
    PlanNoTraceScope();
    ~PlanNoTraceScope();
    PlanNoTraceScope(const PlanNoTraceScope&) = delete;
    PlanNoTraceScope& operator=(const PlanNoTraceScope&) = delete;
    static bool active();
private:
    bool previous_;
};
struct PlanNotBuilt : std::runtime_error {
    PlanNotBuilt(const std::string& what, bool unshared_key) : std::runtime_error(what), unshared(unshared_key) {}
    // The key is unshared (each build traces its own): answered at placement only from the book of the build
    // that traced it, never from another's (a composite, made anew each pass, has no build of its own there).
    bool unshared = false;
};

// The answers one plan build received from plan_stage, by memo key (before each request's own finish): what a
// plan worker's build of a stage asked and got, kept by the Stage per card. Under PlanNoTraceScope a key the
// plan cache no longer remembers (evicted, unshared, never memoized) is answered from the book being read when
// that exact key is in it; a key not in it (moved since the build: card state some plans key on) is
// PlanNotBuilt, and is built again. Never an answer for a key other than its own, nor one the plan cache has
// since withdrawn. Each answer keeps what the memo's own rules read: the template generation it came from,
// whether it is a full trace's (a key whose template was discarded is exact-only, and the exact tier reads only
// generation 0 or traced answers, as its memo does), and whether its key was unshared (a key unshared since is
// not read from an answer made before).
struct PlanBook {
    struct Answer {
        std::vector<StageResourcePlan> plans;
        std::uint64_t generation = 0;   // the template's generation; 0 for the exact tier's
        bool traced = false;            // a full trace's answer (the exact tier's are)
        bool unshared = false;          // the key was unshared: the answer is its own build's trace
        // A templated key whose sizes are all the request's own (no input follows a symbol): what a coverage
        // probe can ask again at other sizes (PlanProbe). Its key text, and the request's symbol names and
        // values; empty for every other answer.
        std::string probe_key{};
        std::string family{}, op{};
        std::vector<std::string> symbols{};
        std::vector<std::int64_t> bindings{};
    };
    std::unordered_map<std::string, Answer> answers;
};
// While alive, the calling thread's plan_stage answers are written into `book` (a plan worker's build).
class PlanBookRecording {
public:
    explicit PlanBookRecording(PlanBook& book);
    ~PlanBookRecording();
    PlanBookRecording(const PlanBookRecording&) = delete;
    PlanBookRecording& operator=(const PlanBookRecording&) = delete;
    static PlanBook* current();
private:
    PlanBook* previous_;
};
// While alive, the calling thread's plan_stage under PlanNoTraceScope may answer from `book` (may be null).
class PlanBookReading {
public:
    explicit PlanBookReading(const PlanBook* book);
    ~PlanBookReading();
    PlanBookReading(const PlanBookReading&) = delete;
    PlanBookReading& operator=(const PlanBookReading&) = delete;
    static const PlanBook* current();
private:
    const PlanBook* previous_;
};

// Marks the calling thread as planning a stage AHEAD of its inputs, from its producers' planned outputs
// (fb::phantom_input: tensors with every property of the inputs and no data). While it is active the
// device allocator refuses every allocation on this thread (AheadAllocationRefused): planning allocates on
// Meta only, so an allocation here is a planner reading a phantom's data through an op with no Meta
// kernel. That makes "no ahead work takes VRAM" enforced, not assumed. Carried to plan_each's pool threads.
class PlanAheadScope {
public:
    explicit PlanAheadScope(bool ahead = true);
    ~PlanAheadScope();
    PlanAheadScope(const PlanAheadScope&) = delete;
    PlanAheadScope& operator=(const PlanAheadScope&) = delete;
    static bool active();
private:
    bool previous_;
};
// A planner reached weights or a model source its job has not prepared yet. Never an ordinary build's (a
// stage is ready only after what prepares it); a build made ahead of the stage's inputs can meet it where
// the preparation is a running producer's own work: GET /plan ahead `not_prepared`, asked again when ready. A
// coverage probe meets it too when its stage let a preparation go before the probe ran (probes `not_prepared`).
struct PlannedBeforePreparation : std::logic_error {
    using std::logic_error::logic_error;
};
struct AheadAllocationRefused : std::runtime_error {
    AheadAllocationRefused()
        : std::runtime_error("a plan made ahead of its inputs asked the device allocator for memory") {}
};

// Marks the calling thread as a plan-build worker (SchedulerDriver's), which may spend a rebuild checking
// a cached plan (plan_cache's periodic checks). Every other thread, the scheduler's above all, never does.
class PlanWorkerScope {
public:
    PlanWorkerScope();
    ~PlanWorkerScope();
    PlanWorkerScope(const PlanWorkerScope&) = delete;
    PlanWorkerScope& operator=(const PlanWorkerScope&) = delete;
    static bool active();
private:
    bool previous_;
};

// THE CHECK IS MADE AFTER THE STAGE HAS ITS PLAN. A plan-build worker's
// replay is what its stage waits for, and a shared plan's check rebuilds the
// plan whole: on the first reuse of each key that is a second build on the
// stage's critical path (an H3 DiT's 330-560 ms, glucose 2026-12-16). While
// one of these is alive on the thread, a check that falls due is only noted
// and the cached plan returned at once; run() then repeats the replay, after
// the stage's build has been reported, with each noted key rebuilt and
// compared. A noted check never run (the stage gone, the replay throwing) is
// ended unchecked when this is destroyed: the key is checked at a later reuse.
class DeferredPlanChecks {
public:
    DeferredPlanChecks();
    ~DeferredPlanChecks();
    DeferredPlanChecks(const DeferredPlanChecks&) = delete;
    DeferredPlanChecks& operator=(const DeferredPlanChecks&) = delete;
    bool empty() const { std::lock_guard lock(mu_); return due_.empty(); }
    // `replay` asks for the same plans again; its checks are made inline.
    void run(const std::function<void()>& replay);
    // Inside run(): the replay that makes the checks.
    bool running() const noexcept { return running_.load(std::memory_order_relaxed); }
    // A check fell due: noted for run() (true), or, inside run(), to be made now (false). `abandon` is
    // called for a noted check that never ran.
    bool note(const std::string& key, std::uint64_t generation, std::function<void()> abandon);
    // The thread's current scope, if any.
    static DeferredPlanChecks* current() noexcept;
    // Inside run(): whether this key's entry `generation` was noted (and no longer is).
    bool take(const std::string& key, std::uint64_t generation);
    // While alive, `checks` (may be null) is this thread's current scope too: a plan-pool thread answering one
    // of the asking thread's requests (plan::plan_each) notes and takes in the asker's scope, which outlives it.
    class Carried {
    public:
        explicit Carried(DeferredPlanChecks* checks);
        ~Carried();
        Carried(const Carried&) = delete;
        Carried& operator=(const Carried&) = delete;
    private:
        DeferredPlanChecks* previous_;
    };
private:
    struct Due { std::string key; std::uint64_t generation; std::function<void()> abandon; };
    mutable std::mutex mu_;   // due_: several threads note and take at once (Carried)
    std::vector<Due> due_;
    std::atomic<bool> running_{false};   // (written by run() only, on the asking thread, around its replay)
    DeferredPlanChecks* previous_;
};

struct GenerateParams;
namespace plan { class PlanKey; }
enum class StageStep : std::uint8_t;
// Who consumes a request setting (plan DESIGN E32): every FB_GENERATE_PARAMS_PLAN field names its group, and a
// stage step names the groups its stage body reads (stage_param_reads), so a key holds only what its replay can
// read. Prompt also stands for what a family keys of the prompt beside the request: the LoRAs, the text factors,
// the prepared text's structure and the prompt-length symbols; Canvas for the latent and hires symbols.
// None: an Irrelevant field (keyed by no one).
enum class ParamGroup : std::uint8_t {
    None, Canvas, Prompt, Schedule, Guidance, Noise, Sources, Mask, Vae, Upscale, Video, Count
};
struct ParamReads {
    std::uint32_t bits = 0;
    [[nodiscard]] static constexpr ParamReads all() { return {(1u << static_cast<unsigned>(ParamGroup::Count)) - 1}; }
    [[nodiscard]] constexpr bool has(ParamGroup group) const {
        return group == ParamGroup::None || (bits >> static_cast<unsigned>(group) & 1u) != 0;
    }
    constexpr ParamReads operator|(ParamGroup group) const { return {bits | 1u << static_cast<unsigned>(group)}; }
};
// The groups a family stage of `step` reads of its request, read from the stage bodies of MOSS, Anima, Z-Image
// and Flux2 (one meaning per step in every family); ALL for the steps that read the request broadly (the DiT, the
// denoise, the connect). The net for a read the table misses: the periodic and settle checks re-trace with the
// job's own request (a difference is a defect, raised).
ParamReads stage_param_reads(StageStep step);
// The settings of a generation request, as typed PlanKey fields, for builders that read the request broadly
// (the Anima, MOSS, Z-Image and Flux2 stage replays): every setting EXCEPT the prompt text, the
// seeds, the pictures' bytes (their presence and count are in), and what the family keys from the prepared
// bundle instead (the model, VAE and text encoder files: their layouts; the LoRAs: their resolved files,
// plan::key_loras). A plan whose shape follows the prompt or a picture keys that through its own inputs.
// `reads`: only the groups the op's step reads (stage_param_reads, E32). Generated from the plan registry
// (FB_GENERATE_PARAMS_PLAN, stage_resource_plan.cpp: every field a key field, a size or irrelevant with its
// reason, and its group; a field left unclassed does not compile). `sizes` false: the picture's and the hires
// target's width and height are only keyed as set or not, for a family whose template takes them as symbols
// (PlanRequest::size).
void key_generate_request(plan::PlanKey& key, const GenerateParams& request, bool sizes = true,
                          ParamReads reads = ParamReads::all());
// A prompt's step schedule in the key: its (end step, prompt) entries, the prompt as the family identifies
// its structure (Anima/MOSS: the prepared prompt's index; SDXL: the text's chunk count). One form for
// every family's scheduled prompts.
void key_schedule(plan::PlanKey& key, const std::string& name, const std::vector<std::pair<int, std::size_t>>& entries);

class Gpu;
// The most VAE tiles one forward batches on `card` when the request names none: its lane's setting
// (eff_vae_tile_batch), else the dispatcher's default. A planner keys it (the request's own are in
// key_generate_request).
int card_vae_tile_batch(const Gpu& card);
// The most VAE tiles a stage batches: an encode's vae_enc_tile_batch, else the request's vae_tile_batch, else
// the card's (card_vae_tile_batch). One rule for every family's VAE planner.
int vae_tile_batch_limit(const GenerateParams& request, const Gpu& card, bool encode);
// The VAE tile edges (latent units, /8 pixels) a picture of width x height tries, in order: the request's
// own vae_tile_size, else the whole picture (0) then tile_ladder's edges (tile_starts.hpp) down to `minimum`
// (MOSS, Anima, FLUX.2, Z-Image; SDXL adds its grid breakpoints to the same ladder).
std::vector<int> vae_tile_ladder(const GenerateParams& request, int width, int height, int minimum);
// One tiling a tiled stage may run: a tile edge (0: the whole picture) and how many tiles a forward batches.
struct TileCandidate {
    int tile = 0;
    int batch = 1;
};
// A tiled stage's candidates, in the order placement tries them: each edge of `tiles` at `maximum_batch` tiles
// a forward, then at each halving down to one; the whole picture (0) alone. One rule for every family's VAE
// planner; each candidate is planned as its own request (plan::plan_each), the tile and batch in its key.
std::vector<TileCandidate> tile_candidates(const std::vector<int>& tiles, int maximum_batch);
// The card's [GPU-...] section (every lane of a card reads the one section). Throws for a card without a lane
// or without a dispatcher: a plan for such a card has no configuration to be made from.
GpuConfig card_gpu_config(const Gpu& card);
// The prefetch depths a streamed residency on `card` is offered at: 1..maximum, or only the maximum when
// forced. [defaults] prefetch_depth_override forces its depth; otherwise the card's own [GPU-...] prefetch_depth
// is the ceiling, else `family_ceiling` (a family's measured one: H3's, LTX's) when given, else [defaults]
// prefetch_depth. One answer for every planner and its key.
struct StreamingDepths {
    int maximum = 1;
    bool forced = false;
    // The card's funding granule (card_ring_granule): what streaming_ring_bytes rounds each ring to.
    std::size_t ring_granule = 1;
    int first() const noexcept { return forced ? maximum : 1; }
};
StreamingDepths card_streaming_depths(const Gpu& card, int family_ceiling = 0);
// The granule `card` funds its spans in (its arena's; a card without the managed arena funds bytes: 1).
std::size_t card_ring_granule(const Gpu& card);
// The bytes `layouts`' rings cost at prefetch `depth` on a card funding in `granule`: each layout's depth + 1
// entries, each aligned as Arena::ensure_ring carves them, in ONE span: rounded up to whole granules, and one
// granule more, since a span not granule-aligned covers one granule beyond its bytes (E27: a ring admitted at
// its bytes came up 4 MiB short on a card packed to its budget). One arithmetic for every streamed residency.
std::size_t streaming_ring_bytes(const std::vector<StreamingLayoutPlan>& layouts, int depth, std::size_t granule);
// A traced resident plan made a streamed residency at `depth`: `block_storage` and `block_upload` leave its
// resident counts for the rings of `layouts` and a per-forward upload (the representation is the caller's to
// name). Throws when the blocks exceed the resident representation: the planner's own error.
void stream_blocks(StageResourcePlan& plan, int depth, std::size_t ring_granule,
                   std::vector<StreamingLayoutPlan> layouts, std::size_t block_storage, std::size_t block_upload);
class ModelBase;
namespace plan { struct PlanDraft; struct PlanRequest; }
// A standalone model's size: a template's symbol when `modulus` > 0 (PlanRequest::size: its residue mod
// `modulus` fixed, for the guards a model takes on it), else a key count (structure, or a size the model's code
// is not on Dims for).
struct ModelPlanSize {
    std::string name;
    std::int64_t value = 0;
    std::int64_t modulus = 0;
};
using ModelPlanShape = std::vector<ModelPlanSize>;
// The builder: given the card's workspace grant (the one in the key), the sizes as Dims in `shape`'s order (a
// symbol's, or a constant), and the deque its drafts' plans live in until plan_stage returns (draft_of); it
// returns one draft per alternative (an exact builder: plan::drafts_of of its plans).
using ModelPlanBuilder = std::function<std::vector<plan::PlanDraft>(
    std::size_t workspace, std::span<const plan::Dim> sizes, std::deque<StageResourcePlan>& traced)>;
// A standalone model's plans (tagger, upscaler, background remover, vision and text embedders), through
// plan_stage: keyed by the master's layout (ModelBase::plan_master), `op` (with any structure the builder reads
// that the layout does not fix: the tagger's architecture), `shape` (everything else the builder reads that
// varies by job), the card, its workspace grant and the library settings (PlanKey); a template when any size is
// a symbol. The
// model and its content key are attached to the returned copies as prepared_models and retained_components; the
// cached plans hold neither. `memoize`: PlanRequest::memoize.
std::vector<StageResourcePlan> shared_model_plans(std::string_view family, const std::string& op,
    const std::shared_ptr<ModelBase>& prepared, const Gpu& card, const ModelPlanShape& shape,
    const ModelPlanBuilder& builder, bool memoize = true);
// shared_model_plans' request, for a model that asks several at once (plan::plan_each: the upscaler's tiling
// candidates). It owns everything its trace and finish change (the deque `builder` traces into, a copy of
// `builder`); `builder` may read only what no other request changes.
plan::PlanRequest shared_model_request(std::string_view family, const std::string& op,
    const std::shared_ptr<ModelBase>& prepared, const Gpu& card, const ModelPlanShape& shape,
    ModelPlanBuilder builder, bool memoize = true);

struct StagePlanSelection {
    StageResourcePlan plan;
    double total_cost_ms = 0.0;
    std::size_t eviction_bytes = 0;
    std::size_t alternative_index = 0;
    std::size_t shared_weight_bytes = 0;
    double transfer_cost_ms = 0.0;
    double eviction_cost_ms = 0.0;
    // Advisory only: leave the stage ready and reconsider when peers finish.
    // No allocation or execution ownership is granted by a future quote.
    double completion_wait_ms = 0.0;
    double demand_h2d_ms = 0.0;
    double producer_wait_ms = 0.0;
    std::size_t demand_consumers = 0;
    bool demand_minimum_forward_bound = false;
};

// The score is advisory. A successful allocator commitment is the sole
// authority to execute; a changed physical state requires a new selection.
std::optional<StagePlanSelection> select_stage_resource_plan(const Gpu& card,
    const std::vector<StageResourcePlan>& alternatives,
    int copy_lane,
    const std::unordered_set<std::uint64_t>& protected_tokens = {},
    bool consider_peer_completion = false,
    const ComponentDemandSnapshot* demand = nullptr,
    const std::string& stage_id = {},
    // The card's upcoming component uses, worked out once by the caller for a decision that
    // prices several lanes or alternatives; null works them out here (this stage excluded).
    const UpcomingComponentUses* upcoming = nullptr,
    // An execution claim already held for these very plans (an encode's hold): not counted against them.
    const std::shared_ptr<const std::string>& credited_execution = nullptr);

// A stage's measured compute on its card, learned per card type (architecture, SMs, memory size, bus width) and representation and kept in
// the compute-fits table (configure_compute_fits) across restarts.
void observe_stage_resource_cost(int cuda_index, const StageResourcePlan& plan,
                                 double elapsed_compute_ms);
// Loads the compute-fits table (<cache dir>/compute_fits.tsv: measurement_table.hpp), keeping only
// its latest line for each fit, and appends to it from then on; empty keeps them in memory only.
void configure_compute_fits(const std::filesystem::path& file);
double stage_compute_cost_ms(const Gpu& card, const StageResourcePlan& plan);
double stage_transfer_cost_ms(const Gpu& card, std::size_t bytes);
// `upcoming` (WorkQueue::upcoming_component_uses for this card): a resident that queued stages
// still need costs one more measured reload per such stage, since evicting it owes them that.
double stage_eviction_cost_ms(const Gpu& card, std::size_t bytes,
    const std::unordered_set<std::uint64_t>& protected_tokens = {},
    bool stage_pins_released = false,
    const UpcomingComponentUses* upcoming = nullptr);

// The executor installs the already committed plan on its own thread. Loaders
// and tilers consume it instead of choosing a second mode during allocation.
class StageResourcePlanScope {
public:
    // `stage_op`: the op tag of the stage this thread RUNS under the plan (the runner's scope); empty for a
    // scope that only selects a plan (a planner's replay).
    explicit StageResourcePlanScope(std::shared_ptr<const StageResourcePlan> plan, std::string stage_op = {});
    ~StageResourcePlanScope();
    StageResourcePlanScope(const StageResourcePlanScope&) = delete;
    StageResourcePlanScope& operator=(const StageResourcePlanScope&) = delete;
    static std::shared_ptr<const StageResourcePlan> current();
    static const std::string& current_stage_op();
private:
    std::shared_ptr<const StageResourcePlan> previous_;
    std::string previous_op_;
};

}  // namespace foxburrow
