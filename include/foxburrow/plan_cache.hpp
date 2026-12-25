#pragma once

// PlanKey, PlanCache and plan_stage: the one entry point for every family's resource plans
// (design-unified-plan-system-2026-12-16.md §5.6, §5.7, §4 R3-R5).
//
// plan_stage(request): memo (key + bindings) -> template (guards, evaluation, R3) -> or a full trace, which
// verifies the template (R4) or adds a variant -> the family's per-job finish. A key whose template fails
// (S5-S8, R5) or that is not templated is served by the exact tier: key + bindings -> the plans of a full
// concrete trace, as before, with a correct key.

#include "foxburrow/plan_template.hpp"
#include "foxburrow/stage_resource_plan.hpp"

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <set>
#include <span>
#include <string>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace at { class Tensor; }
namespace foxburrow {
class SafetensorsFile;
class PreparedLoraFactors;
class Weights;
class ModelSource;
}

namespace foxburrow::plan {

struct RunVerification;   // (plan_offsets.hpp: E38)
class StageCursor;        // (plan_offsets.hpp)

// A plan's key: typed fields only (§5.6). The constructor adds what every plan depends on: the family and
// op, the card's MODEL (identical cards share), the workspace grant, cuDNN determinism and TF32, cuBLAS TF32.
// The family adds the settings that change which code runs and the job's structure. Sizes are never in the
// key: they are the bindings.
class PlanKey {
public:
    PlanKey(std::string_view family, std::string_view op, int cuda_index, std::size_t workspace_grant);
    PlanKey& flag(std::string_view name, bool value);
    PlanKey& count(std::string_view name, std::int64_t value);
    // A real setting (its exact bits): a schedule shift, a threshold.
    PlanKey& real(std::string_view name, double value);
    // One of a fixed set of named choices (a representation, a sampler class): never free text from a request.
    PlanKey& choice(std::string_view name, std::string_view value);
    // A weights' layout (names, shapes, dtypes; never contents or labels) as its hash.
    PlanKey& layout(std::string_view name, std::uint64_t layout_hash);
    // The digest of structure a family derives from free text it does not type yet (SDXL's regional,
    // scheduled and composable prompts are a parse of the prompt): over-specific, never wrong. Exact tier.
    PlanKey& digest(std::string_view name, std::string_view digest);
    const std::string& text() const noexcept { return text_; }
    const std::string& family() const noexcept { return family_; }
    const std::string& op() const noexcept { return op_; }
    int cuda_index() const noexcept { return cuda_; }
private:
    void field(std::string_view name, std::string_view value);
    std::string family_, op_, text_;
    int cuda_ = -1;
};

// A weights' layout hash from (name, sizes, dtype) triples, for PlanKey::layout.
class LayoutHash {
public:
    void add(std::string_view name, std::span<const std::int64_t> sizes, int dtype);
    void add(std::string_view name, std::uint64_t value);
    void add(std::string_view name, std::span<const std::int64_t> sizes, std::string_view dtype);
    // Every tensor of a weights file (its header: no data read) or of host weights, in name order.
    void add(const SafetensorsFile& header);
    void add(const Weights& weights);
    std::uint64_t value() const noexcept { return h_; }
private:
    std::uint64_t h_ = 0xcbf29ce484222325ULL;
};

// A layout hash worked out once per owner object and remembered while the owner lives (keyed by its address and
// `what`, checked through a weak reference: a freed owner's address reused by another object is recomputed).
// For hashes over things that no longer change (a header, finished host weights, a prepared representation)
// that a placement pass would otherwise redo on every call: a UNet layout costs a module build. `what` must
// name everything else the hash depends on.
std::uint64_t memo_layout(const std::shared_ptr<const void>& owner, std::string_view what,
                          const std::function<std::uint64_t()>& compute);
// A weights file's (header) or host weights' layout, through memo_layout. An empty handle: the empty hash.
std::uint64_t layout_of(const std::shared_ptr<const SafetensorsFile>& header);
std::uint64_t layout_of(const std::shared_ptr<const Weights>& weights);
// Prepared LoRA factors' layout: each record's module, kind, rows, whether it is scaled (a scale other than one:
// a temporary in the forward), its tensors' sizes and dtypes, and the device bytes they take (never a scale's or
// a tensor's value). No factors: the empty hash.
std::uint64_t layout_of(const std::shared_ptr<const PreparedLoraFactors>& factors);
// A weights file's layout in the key (names, shapes, dtypes: never its contents or label); an empty source has
// the empty hash.
void key_source(PlanKey& key, std::string_view name, const ModelSource& source);
// A weights file named by path (a setting, not a prepared source) in the key: its header's layout, read once per
// version of the file (its size and modification time); a missing file throws.
void key_file(PlanKey& key, std::string_view name, const std::filesystem::path& path);
// A LoRA stack in the key: its count, each file's layout, and whether its scale is zero (compact_loras and the
// bakes drop those).
void key_loras(PlanKey& key, const std::vector<std::pair<std::shared_ptr<const Weights>, float>>& loras);
// A weights source's layout and its contents, for exact-tier builders that name the contents in their
// component keys (the image families, training): over-specific for the plan's numbers, never wrong.
void key_content(PlanKey& key, std::string_view name, const ModelSource& source);
// A builder's finished plans as the drafts of an exact trace (no expressions).
std::vector<PlanDraft> drafts_of(std::vector<StageResourcePlan> plans);

// A job size as the trace reads it back (PlanRequest::size).
struct PlanSize {
    std::int32_t symbol = -1;   // its index among the request's symbols; -1: a constant of the key
    std::int64_t value = 0;
    Dim in(std::span<const Dim> symbols) const { return symbol >= 0 ? symbols[symbol] : Dim(value); }
};

struct PlanRequest {
    PlanKey key;
    // The symbols (declaration order) and this job's values. S3: a size of 1 (or 0) is never a symbol: the
    // family puts such a size in the key (count) and passes it as a constant.
    std::vector<SymbolInfo> symbols{};
    std::vector<std::int64_t> bindings{};
    // The symbols tensor() declared: an input's sizes, which the trace builds the input at (fb::meta_input), so
    // its template must read them (design C2).
    std::vector<std::uint32_t> input_symbols{};
    // false: the exact tier only (training, a family not yet on Dim).
    bool templated = true;
    // A key that names one stage (training: its run state is in no typed field): no other job shares it, so its
    // answers sit in a small memo of their own (never evicting shared plans) and are never checked.
    bool per_stage = false;
    // false: answers are not remembered (a sweep over many sizes, as the tagger seat's sizing: each is evaluated
    // from its template and would only evict the shared plans jobs reuse).
    bool memoize = true;
    // The PlanTrace's own allocator scope (body 0): set to what the family's own per-alternative scopes use
    // (every device family: 512-byte blocks, graph pool), so anything allocated outside them counts alike.
    std::size_t alignment = 1;
    bool graph_pool = false;
    // Runs the family's model code once and returns one draft per alternative. `symbols` are the symbols as
    // Dims: carrying expressions inside a template trace, plain values in an exact trace.
    std::function<std::vector<PlanDraft>(std::span<const Dim> symbols)> trace{};
    // The per-job parts (prepared models, retained components, owners), applied to every result.
    std::function<void(std::vector<StageResourcePlan>&)> finish{};
    std::string detail{};   // for the log line ("width=1280 height=720")
    // The bus slots of the tensors the trace finishes each alternative with (fb::finish_trace's outputs), in
    // their order: set where those are exactly what the stage publishes. The plans then carry them as
    // planned outputs (StageResourcePlan::outputs), from which the stage's consumers are planned before it
    // ends. A slot below 0: that tensor is finished with but not published. A tensor that is not defined
    // publishes nothing at its slot. Empty: none are recorded, and its consumers are planned when it has
    // published.
    std::vector<int> output_slots{};

    // S3 as one rule for every family: a size of 0 or 1 goes into the key as a count and stays a constant (it
    // changes which code runs); any other size is a symbol (`modulus`: its value is only ever this residue).
    PlanSize size(std::string_view name, std::int64_t value, std::int64_t modulus = 1);
    // A tensor input: its dtype, rank and layout (fb::input_layout: each stride a formula of the sizes or a
    // constant of the producer's structure) in the key, each of its sizes through size(), except the dimensions in
    // `key_dims`, which are key counts (structure the model code loops over in plain numbers, as the H3 video
    // VAE does a latent's frames). The trace makes it with fb::meta_input(like, sizes), in any layout.
    std::vector<PlanSize> tensor(std::string_view name, const at::Tensor& tensor,
                                 std::initializer_list<std::int64_t> key_dims = {});
    // Only the tensor's dtype, rank and layout (tensor()'s first part), for an input whose sizes are formulas of
    // other symbols: fb::meta_input(like, those formulas) rebuilds it.
    void key_layout(std::string_view name, const at::Tensor& tensor);
};
// The Dims of sizes made by PlanRequest::tensor.
std::vector<Dim> dims_of(const std::vector<PlanSize>& sizes, std::span<const Dim> symbols);

std::vector<StageResourcePlan> plan_stage(const PlanRequest& request);

// ---- coverage probes (plan 2.4 C) -----------------------------------------------------------------------------
// A stage's sampling pass cannot be planned ahead of its inputs (its producer is over in a moment), so the
// sizes a key has not verified yet are traced while a job of that key runs: each a plan build of the same
// stage at sizes this burrow has served before (the binding history), by a plan worker, at the lowest class.
// A probe is an ordinary plan_stage call (evaluation, verification trace, R4, discards): what a real job of
// those sizes would get. No template is served unverified and no size is guessed.
struct PlanProbe {
    std::vector<std::string> keys;        // the template keys the stage's own build asked (a probe without a
                                          // shape asks no other)
    std::vector<std::string> symbols;     // their symbol names, in order
    std::vector<std::int64_t> bindings;   // the sizes probed, in that order
    // The shape of the job that asked those sizes (Job::probe_shape: a picture job's width, height and
    // steps), which the probe's planner is run at: every read of the job's request gives it
    // (apply_probe_shape, job.hpp). With a shape the planner asks what a job of that shape asks, so a key
    // that is not among `keys` (a tiling candidate only that size has) is planned too.
    std::vector<std::pair<std::string, std::int64_t>> shape;
    // The sizes the stage's own build asked, each with its key: a shaped probe that plans a key's own again
    // was not moved by its shape ("bindings_differ").
    std::vector<std::pair<std::string, std::vector<std::int64_t>>> own;
};
// One entry of the binding history: sizes some job asked, and that job's shape.
struct PlanBindingRecord {
    std::vector<std::int64_t> bindings;
    std::vector<std::pair<std::string, std::int64_t>> shape;
};
// A probe that was not made, with the counted reason: "key_differs" (the stage's planner asked another key at
// the probe's sizes: they are not the same key), "bindings_differ" (it did not plan the probe's sizes;
// with a shape: it planned the job's own again),
// "exact_tier" (the key is served by exact traces: no template to cover).
struct PlanProbeRefused : std::runtime_error {
    explicit PlanProbeRefused(const std::string& why) : std::runtime_error(why) {}
};
// While alive, this thread's plan_stage calls are `probe`'s: each is checked against it (PlanProbeRefused),
// is never remembered, and counts as no use of its key.
class PlanProbeScope {
public:
    explicit PlanProbeScope(const PlanProbe* probe);
    ~PlanProbeScope();
    PlanProbeScope(const PlanProbeScope&) = delete;
    PlanProbeScope& operator=(const PlanProbeScope&) = delete;
    static const PlanProbe* current();
private:
    const PlanProbe* previous_;
};
// Whether a job of `key` (a template key's text) at `bindings` would run a full trace now, by plan_stage's
// own rule: the FIRST variant whose guards pass is the one it would use, and it traces when that variant's
// R3 lacks these sizes (or no variant applies, or the key has none yet). No operator is prepared. A key
// served by exact traces only is never probed: false.
bool would_trace(const std::string& key, std::span<const std::int64_t> bindings);
// 9f (B): one region run of `variant` (a template of `key`, the template key's text) recorded in its serving proof
// (store::VariantProof) -- runs, a defective one, the residual run-only peak of a clean one -- and persisted with
// the entry's state, or into the stored key when the entry is no longer in memory. `revoke`: a SERVED run that was
// defective or drew past the residual it was funded with -- the variant is revoked (answers on the pool figure in
// shadow for the rest of the build), said at warning.
void note_variant_run(const std::string& key, const std::shared_ptr<const PlanVariant>& variant, bool defective,
                      std::size_t residual, bool revoke) noexcept;
// E38: a stage's run's verdict on the answer that left R3's gap to it (`cursor`'s run_verify), read once when the
// stage ends, its regions released (`completed`: it ended normally). VERIFIED -- it completed, no region open, at
// least one region proved, none missed or was disturbed: the bindings enter the variant's R3 state as a trace's
// agreement would (r3_pass). MISSED -- a region's program left its plan: the proof counts a run miss (stored) and
// the variant's gaps are traced from then on (its memo answers awaiting a run are not served again). Anything
// else settles nothing (counted unsettled): the next answer at those bindings is its run's to verify again.
void settle_run_verification(const StageCursor& cursor, bool completed) noexcept;
// E45: a stage that overdrew its plan (`owner`, its execution) says its plan's own growths beside the run's
// [pool-growths]: the variant replayed with a record and no settle skip (every pass) at the cursor's bindings and card
// (StageCursor::replay), the growths of the simulation its offsets were made for -- `[plan-growths] owner=...
// sim=k allocations=N growths=M pool=B replay_ms=T: ord:asked ...`, ordinals counted over that simulation's
// nonzero allocations as PrivatePool::allocations counts the real pool's -- which also counts run-only allocations
// (inputs arriving, off-program work, other threads'), each shifting the real ordinals after it, so the lists are
// aligned by asked bytes in sequence, not by ordinal alone. One replay, only for a stage that drew past its plan
// itself (the runner compares the execution's overdraft before and after the stage: a standing claim keeps its
// overdraft across stages); one that cannot be made is said at warning, never thrown.
void say_plan_growths(const StageCursor& cursor, const std::string& owner) noexcept;
// The binding history (<cache dir>/plan_bindings.tsv): the sizes this burrow's jobs have asked of each
// (family, op, symbol names), with their counts. It does not depend on the build, so a new build, cold in the
// plan store, still knows which sizes to cover first. Sizes only: no user text.
void configure_binding_history(const std::filesystem::path& file);
// One job's stage asked (family, op) at these sizes: counted once per build, by the scheduler's plan worker,
// for a stage that can be probed (never by plan_stage: one build asks several keys of an op, and placement
// and a build made ahead ask the same sizes again).
void note_bindings(const std::string& family, const std::string& op, const std::vector<std::string>& symbols,
                   const std::vector<std::int64_t>& bindings,
                   const std::vector<std::pair<std::string, std::int64_t>>& shape);
// The history's sizes for (family, op, symbols), most asked first, then most recent.
std::vector<PlanBindingRecord> binding_history(const std::string& family, const std::string& op,
                                               const std::vector<std::string>& symbols);
// One coverage probe's fate, per stage op (GET /plan `probes`): "queued", "traced" (it ran a full trace),
// "covered" (covered by the time it ran), "dropped" (its job ended, its card went, a training capture), or
// a PlanProbeRefused reason, or "failed".
void count_probe(const std::string& stage_op, std::string_view what);

// Several whole plan_stage calls run as one group: by the thread that asked (which starts on them at once and
// alone can finish the group, so it never waits on a pool that is full) and by any plan-pool thread that takes
// the group meanwhile. A thread only ever runs tasks of the group it was handed: one that helped by running
// other groups' work while it waits could run into a lock its own caller holds.
class PlanTaskGroup {
public:
    // Each task is told whether a pool thread runs it, and must not throw (plan_each's keep their own error).
    explicit PlanTaskGroup(std::vector<std::function<void(bool pooled)>> tasks);
    std::size_t size() const noexcept { return tasks_.size(); }
    // No task is left to start (the ones started may still run).
    bool exhausted() const noexcept { return next_.load(std::memory_order_relaxed) >= tasks_.size(); }
    // Runs tasks until none is left to start.
    void work(bool pooled);
    // The asking thread, after its own work(): until every task has ended.
    void wait();
private:
    std::vector<std::function<void(bool)>> tasks_;
    std::atomic<std::size_t> next_{0};
    std::mutex mu_;
    std::condition_variable ended_;
    std::size_t done_ = 0;   // under mu_
};
// Where plan_each hands a group to the plan pool (SchedulerDriver installs it at start, and takes it away
// before its workers end): `submit` queues the group for up to `helpers` pool threads and returns at once.
// None installed (the tools, the tests): plan_each runs on the asking thread alone.
// `retire` (may be empty) is told when the group's asker has every answer, so entries no pool thread took
// are dropped and wake nobody. `owner` names the installer: remove_plan_fanout(owner) takes away only its own
// (a second driver's stop never clears the first's).
struct PlanFanout {
    std::function<void(std::shared_ptr<PlanTaskGroup> group, std::size_t helpers)> submit;
    std::function<void(const std::shared_ptr<PlanTaskGroup>& group)> retire{};
    const void* owner = nullptr;
};
void install_plan_fanout(PlanFanout fanout);
void remove_plan_fanout(const void* owner);
// A request's identity among plan_stage's answers (its memo key: the key, the card, the bindings): for a
// planner that remembers something it derived from one answer.
std::string request_identity(const PlanRequest& request);

// Answers each request as plan_stage would, results in request order. On a plan worker with a fan-out
// installed the requests run at once, on the plan pool's threads and on this one (each pool thread given
// what plan_stage reads of the asking thread: PlanThreadContext in plan_cache.cpp, with the list of every
// thread-local considered); otherwise in order on this thread (placement, which only reads; the tools): the
// answers are the same either way, so nothing is said. Every request's `trace` and `finish` must own what
// they change, and may read only what no other request changes. An exception from a request is rethrown
// after every request has ended: the first by request order, as the loop would have thrown it. Under
// [scheduler] plan_trace_dir (test runs) every request a pool thread traced is traced again here and the two
// compared exactly: a difference is logged as an error, and is a context the fan-out failed to carry.
std::vector<std::vector<StageResourcePlan>> plan_each(const std::vector<PlanRequest>& requests);

inline constexpr std::size_t kTemplateToleranceBytes = std::size_t{32} << 20;
// How two answers are compared: their names in the message, and how far the first's byte fields may exceed
// the second's (never fall under: that is the unsafe direction).
struct PlanComparison { const char* first; const char* second; std::uint64_t over_bytes; };
// R4: a template's answer against a full trace's (at most 32 MiB over).
inline constexpr PlanComparison kTemplateComparison{"template", "trace", kTemplateToleranceBytes};
// The exact tier's check: a remembered plan against a fresh trace of the same key (any amount over is safe).
inline constexpr PlanComparison kExactComparison{"remembered", "fresh", UINT64_MAX};
// Why a key is traced in full (plan DESIGN 9.2 E8): set where the reason is made, its word GET /plan's
// `full_traces` count (kTraceReasonWords, plan_cache.cpp), its detail only in the log.
enum class TraceReason {
    NoVariantYet, NoVariantApplies, VariantReplaced, R3Unreadable, R3DivisionEntry, R3LoopCountClass,
    R3SymbolRange, R3SymbolValues, SettleCheck, SettleCheckCouldNotReplay, PeriodicCheck,
    // (the exact tier's: a key no template serves)
    ExactUnshared, ExactNewBinding, ExactPeriodicCheck,
};
// What R3 lacks for an evaluation: none (`why` empty) when it is covered, else its kind and words.
struct R3Gap {
    std::optional<TraceReason> kind;   // none: no gap
    std::string why;                    // the detail, for the log (may be empty)
    [[nodiscard]] bool empty() const noexcept { return !kind; }
};
// R3's symbol rule (§4 R3, E19): none when `binding` is covered by `seen`, the values R4 agreed at (a value
// verified itself, or one inside the verified range once kR3Values distinct values are verified, fewer when the
// symbol has fewer legal values); else the gap (R3SymbolRange or R3SymbolValues), naming an unread symbol as
// such. One rule for every symbol.
inline constexpr std::int64_t kR3Values = 2;
std::int64_t r3_values_needed(const SymbolInfo& symbol);
R3Gap r3_symbol_missing(const std::set<std::int64_t>& seen, std::int64_t binding, const SymbolInfo& symbol,
                        bool read);

// R4 (§4) and the exact tier's check: `templated` against `traced`. Empty when they agree: every byte field
// never under and at most `how.over_bytes` over, every other field equal, the same alternatives, the same
// library operator counts, and the same number of nonzero allocations. Otherwise the first difference, named.
std::string compare_plans(const std::vector<StageResourcePlan>& templated,
                          const std::vector<StageResourcePlan>& traced,
                          std::size_t templated_nonzero, std::size_t traced_nonzero,
                          const PlanComparison& how = kTemplateComparison);
inline constexpr std::size_t kMaxVariants = 8;
inline constexpr std::uint64_t kCheckInterval = 64;

// The time template evaluation took per family and op since start, against §12's bar of 2 ms at the 99th
// percentile (Q-F): `answered`, the variants evaluated until one applied (guards, formulas, arm selection,
// loop skipping and the replay); `unanswered`, the variants evaluated before none applied and a full trace
// answered (the cost paid for nothing). Operator preparation for a new geometry (library queries execution
// needs anyway, cached per geometry) is excluded from both and reported apart as `preparation`. The
// quantiles come from geometric buckets (each 1.25x the last, from 10 us; HdrHistogram's and Prometheus's
// scheme): an upper bound at most 25% high, never low, capped at the largest time seen.
struct PlanEvaluationQuantiles {
    std::uint64_t count = 0;
    double p50_ms = 0, p99_ms = 0, max_ms = 0;
};
// Per family and op since start, also: each full trace run, by why it ran (templated keys: no variant
// applied, which R3 coverage was missing, the periodic check; exact keys: a new binding, an unshared key, the
// periodic check), and why templates were discarded (the variant limit among them; a key exact by design is
// not a discard and is not counted): how many traces real traffic still brings, and why (Remaining work 10).
// E23's measurement, per op: the static offset plans of its fresh answers, each checked by an every-pass replay
// (plan_offsets.hpp): checked, found defective, and their regions, never-split pools and true live peaks (bytes
// asked, OffsetChecker::live_peak) summed
// (bytes, over the checked simulations).
struct PlanOffsetStats {
    std::uint64_t checks = 0, errors = 0;
    std::uint64_t failed = 0;   // (offsets-only checks, and settle checks that held the variant's claim, whose
                                //  replay threw or did not apply: nothing checked (a refused settle check is also
                                //  a settle refusal); a variant whose check fails twice keeps its claim and is
                                //  checked again only by settle checks)
    double region = 0, pool = 0, peak = 0;
    double plan_ms = 0, rules = 0;   // (plan_offsets alone and the plan's rules, summed over the checked simulations)
    double ms = 0;   // (every check's every-pass replay alone, summed, a settle check's too (whose `settle` time
                     //  also holds its comparison); GET /plan's mean is per check)
};
struct PlanOpStats {
    std::string family, op;
    PlanEvaluationQuantiles answered, unanswered;
    PlanEvaluationQuantiles preparation;   // (operators prepared for a new geometry during those evaluations,
                                           //  excluded from both: execution needs them, and they are cached)
    PlanEvaluationQuantiles settle;        // (the settle check's unskipped replays, E19: apart from `answered`,
                                           //  and like it without operator preparation)
    std::vector<std::pair<std::string, std::uint64_t>> full_traces, discards;   // (reason, count)
    // (plan_each's requests of this op that a plan-pool thread answered, and that the asking thread did)
    std::uint64_t fanout_tasks = 0, fanout_inline = 0;
    std::size_t keys = 0, variants = 0;   // (the template keys of this op the cache holds now, their variants)
    // (the answering variant's evaluation by phase, mean ms: values and guards, library uses without their
    //  preparation, replay, plans; what `answered` holds beyond their sum is variants tried that did not apply)
    std::array<double, 4> phase_mean_ms{};
    // (the answering variant's replay, mean per evaluation: bodies run, their program operations (allocations,
    //  frees, uses and loop markers alike), passes counted unrun, summed over every loop level, and passes
    //  whose recorded transition was applied; of the skipped, those skipped by whole cycles of 2-4 passes)
    double replay_bodies_mean = 0, replay_ops_mean = 0, replay_skipped_mean = 0, replay_reused_mean = 0,
           replay_cycled_mean = 0;
    PlanOffsetStats offsets{};
    // (E28: `full_traces` counts the traces a job ran, `probe_traces` those a coverage probe (PlanProbeScope) ran:
    //  a probe is sent to sizes no template covers yet, so its traces are not traffic's. A trace is counted once,
    //  by the thread that leads its single flight; a request that waited on another's flight says so in its
    //  outcome ("trace-shared"). A job's stage planned ahead of its inputs (PlanAheadScope) is a job's.
    //  Every request's outcome, by who asked, is its [plan] line's word, or, when it ended in an exception, the
    //  word plan_stage names it by (end_word): "unbuilt" (PlanNotBuilt under PlanNoTraceScope), "unprepared"
    //  (PlannedBeforePreparation, AheadAllocationRefused under PlanAheadScope or a coverage probe: planned
    //  before its weights or allocation where that is expected), each a miss its caller plans again, else
    //  "threw" (a failure, an ordinary build's unprepared weights among them):
    //  answered with no trace: "template", "memo", "exact-memo", "book", "template+run-verify" (E38: R3's gap left
    //  to the run, settle_run_verification); answered and verified by a trace:
    //  "template+verify", "template+check", "exact-memo+check", "exact-memo+mismatch"; traced: "trace",
    //  "trace-shared", "exact", "exact-unshared"; answered after the verifying trace failed (the trace counted in
    //  full_traces, the remembered or template answer standing, warned): "template+trace-failed",
    //  "exact-memo+check-failed" -- in neither the no-trace nor the verified group. The P3 reading's answer share
    //  is jobs' answered-with-no-trace over jobs' outcomes less "unbuilt" and "unprepared" (misses asked again).
    //  A probe refused (PlanProbeRefused, wherever thrown) is counted in `probes` only.)
    std::vector<std::pair<std::string, std::uint64_t>> probe_traces, job_outcomes, probe_outcomes;
    // 9f (B): those variants' serving proofs (store::VariantProof): variants with region runs, revoked variants, and
    // their runs, defective runs and largest clean residual run-only peak (bytes)
    std::size_t proof_variants = 0, proof_revoked = 0;
    std::uint64_t proof_runs = 0, proof_defective = 0, proof_residual_max = 0;
};
// For tests and the log: the cache's counts.
// Published outputs checked against their plans' forecasts, per stage op tag: `misses` differed (or were
// published at a slot the plan did not declare).
struct PlanForecastStats {
    std::string op;
    std::uint64_t checks = 0, misses = 0;
};

struct PlanAheadStats {
    std::string op;
    std::vector<std::pair<std::string, std::uint64_t>> outcomes;
};

struct PlanCacheStats {
    std::size_t keys = 0, variants = 0, exact_keys = 0, memo_entries = 0;
    std::uint64_t traces = 0, evaluations = 0, memo_hits = 0, exact_hits = 0, failures = 0;
    // The settle check (E19): fresh answers that skipped passes, replayed unskipped; those whose unskipped
    // replay differed and those whose unskipped replay did not apply (either discards the variant); and those
    // whose unskipped replay threw (no verdict: the full trace's R4 decides).
    std::uint64_t settle_checks = 0, settle_differences = 0, settle_refusals = 0, settle_errors = 0;
    // E23: fresh answers whose static offsets were checked by an every-pass replay, and those found defective
    // (an overlap, an instance past its region, one no rule placed, or a plan that could not be made).
    std::uint64_t offset_checks = 0, offset_errors = 0;
    // E38: answers whose R3 gap was left to their run ("template+run-verify"), runs that verified one, runs whose
    // program left its plan (each a run miss: its variant traces again), runs that settled nothing (not completed,
    // a region open or disturbed, or no region walked the program).
    std::uint64_t run_verify_answers = 0, run_verified = 0, run_verify_misses = 0, run_verify_unsettled = 0;
    std::vector<PlanOpStats> ops;   // (GET /plan)
    std::vector<PlanForecastStats> forecasts;   // (per stage op that published under a plan with planned outputs)
    std::vector<PlanAheadStats> ahead;           // (per stage op considered for planning ahead of its inputs)
    std::vector<PlanAheadStats> probes;          // (per stage op: its coverage probes' fates, count_probe)
};
// One stage considered for planning ahead of its inputs (SchedulerDriver), counted per stage op: `what` is
// "asked" (queued), "built" (its build ended with plans), then of the ordinary build that follows it when the
// stage is ready "hit" (it traced nothing: the forecast planned the sizes the stage got) or "retraced"; or why
// it was not planned ahead: "producer_not_placed",
// "producer_outputs_undeclared", "not_prepared" (its weights are prepared by a producer still running),
// "no_plan" (the planner returned none: it reads a product that is not on the bus), "allocation_refused" (the
// planner read a phantom's data: PlanAheadScope), "failed" (it threw).
// A cohort's composite planned while it waits for peers (op "sdxl_cohort", SchedulerDriver::plan_cohort_ahead)
// counts "asked", then "built", "unshared" (built, but every answer its own trace's: none a formed cohort
// reads), "no_plan", "not_prepared", "allocation_refused", "failed", "dropped" (its
// members were gone when a worker took it) or "superseded" (the cohort formed first and its own build took the
// queued one's place), and "hit" when the formed cohort read the answers the build made ahead.
void count_ahead(const std::string& stage_op, std::string_view what);
// A memo key as 16 hex digits, for a log line: a plan not built names the key it asked, and a build the keys
// it answered, so the two can be read against each other.
std::string key_tag(const std::string& memo_key);
// A stage's published output against what its running plan planned for that slot (StageResourcePlan::outputs):
// called by StageBus::publish on the stage's thread. A difference is logged and counted (GET /plan,
// forecasts); it never changes the job: the published tensor is what it is, and the consumer planned ahead
// from the wrong forecast is simply planned again when it is ready. Nothing when the plan declares no outputs.
void check_forecast(const std::string& stage_id, int slot, const at::Tensor& tensor);
PlanCacheStats plan_cache_stats();

}  // namespace foxburrow::plan
