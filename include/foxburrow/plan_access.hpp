#pragma once

// How model code carries formulas (design-unified-plan-system-2026-12-16.md §5.2, §5.2a, §5.4).
//
// Traced code reads sizes only through fb::dim / fb::shape / fb::numel (Dims, keeping the formula) or
// fb::raw_size (a plain number, recorded as the guard "this size equals this value"). Shape-taking operators
// have thin wrappers that take Dims and hand the formulas to the operator's rule. Outside a PlanTrace all of
// them are the plain LibTorch calls: no observer, no allocation beyond LibTorch's own.
//
// fb::plan_repeat marks a loop whose passes are identical in shape (stored once, its count a formula);
// fb::plan_region marks a stretch planned on its own. fb::finish_trace is the one copy of the plan
// builders' "output, pool, activation" arithmetic.

#include "foxburrow/meta_allocation_trace.hpp"
#include "foxburrow/plan_dim.hpp"
#include "foxburrow/plan_template.hpp"
#include "foxburrow/tile_starts.hpp"

#include <ATen/ATen.h>

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace fb {

using foxburrow::plan::Dim;
using foxburrow::plan::Shape;

// ---- reading sizes ---------------------------------------------------------------------------------------
Dim dim(const at::Tensor& t, std::int64_t i);
Shape shape(const at::Tensor& t);
Dim numel(const at::Tensor& t);
Dim stride(const at::Tensor& t, std::int64_t i);
Dim storage_offset(const at::Tensor& t);
// A plain number; inside a trace it pins the template to this value (records the equality guard). For a
// weight's or a layout's size this is a constant of the key, and the guard always holds.
std::int64_t raw_size(const at::Tensor& t, std::int64_t i);
// A weight's or a host tensor's sizes and bytes, read plainly: constants of the key's weights layout (loaders,
// host-side preparation). Never for an activation: that is what fb::dim / fb::shape are for.
std::vector<std::int64_t> weight_sizes(const at::Tensor& t);
std::size_t weight_bytes(const at::Tensor& t);
std::size_t weight_storage_bytes(const at::Tensor& t);   // its whole storage's (a view may use less)
std::int64_t weight_numel(const at::Tensor& t);
std::vector<std::int64_t> weight_strides(const at::Tensor& t);
bool weight_dense(const at::Tensor& t);   // non-overlapping and dense (any dimension order)
// A kernel launch's geometry: a real tensor's sizes, read plainly, for the launch beside its data_ptr (after the
// Meta branch's return). A Meta tensor is refused, so these numbers never reach a template (design E12).
inline void require_launch_tensor(const at::Tensor& t) {
    TORCH_CHECK(!t.is_meta(), "a kernel launch's geometry read from a Meta tensor (fb::launch_*): a traced path "
                "reads sizes through fb::dim / fb::shape");
}
inline c10::IntArrayRef launch_sizes(const at::Tensor& t) { require_launch_tensor(t); return t.sizes(); }
inline c10::IntArrayRef launch_strides(const at::Tensor& t) { require_launch_tensor(t); return t.strides(); }
inline std::int64_t launch_size(const at::Tensor& t, std::int64_t i) { require_launch_tensor(t); return t.size(i); }
inline std::int64_t launch_stride(const at::Tensor& t, std::int64_t i) { require_launch_tensor(t); return t.stride(i); }
inline std::int64_t launch_numel(const at::Tensor& t) { require_launch_tensor(t); return t.numel(); }
// Whether the tensor is contiguous (in `format`). Contiguity ignores size-1 dimensions' strides, so inside a
// trace each symbolic size's "is it 1" is guarded (a plain symbol never is, S3: no guard).
bool is_contiguous(const at::Tensor& t, at::MemoryFormat format = at::MemoryFormat::Contiguous);
// The other layout flags traced code may branch on (S9: guarded in a trace, as is_contiguous).
at::MemoryFormat suggest_memory_format(const at::Tensor& t);
bool is_non_overlapping_and_dense(const at::Tensor& t);
// The sizes as text, for messages only (decides nothing).
std::string sizes_text(const at::Tensor& t);
// The rank: structure, never a symbol (an input's rank is in its key, PlanRequest::tensor), so no guard.
std::int64_t rank(const at::Tensor& t);

// ---- shape-taking operators -----------------------------------------------------------------------------
// [..., K] -> [rows, K]: a linear layer's input as GEMM rows, the row count a formula of the input's sizes.
at::Tensor gemm_rows(const at::Tensor& t, const Dim& columns);
// The row count of [..., K] as GEMM rows (numel / K, K the last size): what gemm_rows makes, without the view.
Dim leading_rows(const at::Tensor& t);
at::Tensor view(const at::Tensor& t, const Shape& sizes);
at::Tensor reshape(const at::Tensor& t, const Shape& sizes);
at::Tensor expand(const at::Tensor& t, const Shape& sizes);
at::Tensor unflatten(const at::Tensor& t, std::int64_t d, const Shape& sizes);
at::Tensor repeat(const at::Tensor& t, const Shape& repeats);
at::Tensor narrow(const at::Tensor& t, std::int64_t d, const Dim& start, const Dim& length);
// A view at explicit sizes, strides and storage offset (all Dims: an overlapping window's formulas).
at::Tensor as_strided(const at::Tensor& t, const Shape& sizes, const Shape& strides, const Dim& offset);
at::Tensor slice(const at::Tensor& t, std::int64_t d, const Dim& start, const Dim& end, std::int64_t step = 1);
// torch::topk with its `k` a Dim. Inside a planning scope it records the "topk" operator use: the CUDA kernel's
// own scratch (the input's dense copy, the multi-block radix select's buffers: PyTorch 2.13 TensorTopK.cu),
// prepared from the evaluated geometry.
// A sorted k above 4096 on a card (LibTorch's full-sort path, its scratch unplanned) is refused, on a run and in a
// plan; a host (CPU) tensor's sort makes no card scratch and is not bound.
std::tuple<at::Tensor, at::Tensor> topk(const at::Tensor& t, const Dim& k, std::int64_t d = -1, bool largest = true,
                                        bool sorted = true);
at::Tensor empty(const Shape& sizes, const at::TensorOptions& options);
at::Tensor zeros(const Shape& sizes, const at::TensorOptions& options);
at::Tensor ones(const Shape& sizes, const at::TensorOptions& options);
at::Tensor full(const Shape& sizes, const at::Scalar& value, const at::TensorOptions& options);
at::Tensor randn(const Shape& sizes, const at::TensorOptions& options);
at::Tensor randn(const Shape& sizes, at::Generator generator, const at::TensorOptions& options);
at::Tensor arange(const Dim& end, const at::TensorOptions& options);
at::Tensor arange(const Dim& start, const Dim& end, const at::TensorOptions& options);
// How a plan input's strides follow from its sizes (the one rule PlanRequest::tensor / key_layout key and
// meta_input rebuilds), in the layout the input ARRIVES in on its stage's device (copy_stage_tensor: an input
// already there keeps its layout; a card's tensor moved elsewhere is made contiguous first; a host tensor
// moved to a card goes through transfer_prepared_tensor, which keeps a dense layout's strides and makes any
// other row-major). A stage input's destination is its Stage::input_device (PlanInputArrival); a host tensor
// that is no stage input is a CPU-prepared input, which reaches its card through transfer_prepared_tensor.
//
// The dimensions of size above 1 form a chain, ordered from the largest stride to the smallest (ties keep the
// dimensions' order). Walking it from the innermost, each stride is: `next`, the inner chain dimension's size
// times its stride (row-major, a channels-last picture, a transposed producer's output: formulas of the
// sizes); else `multiple`, a whole constant multiple of the inner stride (the channel slice of a larger
// producer: its extent is the constant, the sizes stay symbols); else a `constant` (the innermost stride, a
// broadcast 0, a crop of a larger picture's rows). A size-1 dimension's stride is `same` as, `outer` of, or a
// `multiple` of a chain dimension's (`of`), else a constant. This follows PyTorch's
// ShapeEnv._compute_symbolic_stride, which matches each stride against the candidates size x stride of the
// dimensions already placed and gives any other stride a fresh symbol; a fresh symbol here is a key constant
// (or a constant multiple), since it is the producer's structure, not the job's size.
struct InputLayout {
    enum class How : std::int64_t { constant, next, multiple, same, outer };
    struct Stride {
        How how = How::constant;
        std::int64_t value = 0;   // constant: the stride; multiple: the factor
        std::int64_t of = -1;     // a size-1 dimension's same/outer/multiple: the chain dimension
    };
    bool contiguous = true;                 // exactly row-major as it arrives (fb::empty's strides)
    std::vector<std::int64_t> chain{};      // outer to inner
    std::vector<Stride> strides{};          // per dimension
};
// The stage boundary: while it lives, each of `inputs` arrives on `devices[i]` (Stage::input_device), for
// input_layout. Stage::resource_plans_for_inputs opens it around its planner.
class PlanInputArrival {
public:
    PlanInputArrival(const std::vector<at::Tensor>& inputs, const std::vector<at::Device>& devices);
    ~PlanInputArrival();
    PlanInputArrival(const PlanInputArrival&) = delete;
    PlanInputArrival& operator=(const PlanInputArrival&) = delete;
    // The thread's innermost one, if any.
    static const PlanInputArrival* current() noexcept;
    // Where `t` arrives as a stage input, from this thread's boundaries (innermost first); none: no stage input
    // (a host tensor so is CPU-prepared: input_layout, meta_input).
    static std::optional<at::Device> arrival_of(const at::Tensor& t);
    // While alive, `arrival` (may be null) and those around it are this thread's: a plan-pool thread answering
    // one of the asking thread's requests (plan::plan_each) reads the asker's stage boundary, which outlives it.
    class Carried {
    public:
        explicit Carried(const PlanInputArrival* arrival);
        ~Carried();
        Carried(const Carried&) = delete;
        Carried& operator=(const Carried&) = delete;
    private:
        const PlanInputArrival* previous_;
    };
private:
    std::vector<std::pair<const void*, at::Device>> arrivals_;
    const PlanInputArrival* previous_;
};
InputLayout input_layout(const at::Tensor& t);
// A plan's input: a Meta tensor of `like`'s dtype whose sizes are `sizes` (the job's symbols inside a trace)
// and whose strides are input_layout(like)'s, as formulas of those sizes. Throws when the sizes or strides at the trace's values are not
// `like`'s (the family declared them wrong).
// `like` is the stage's own tensor (PlanInputArrival matches it by identity): a host tensor no stage boundary lists
// is CPU-prepared (ProgramSite::prepared), so a planner's phantom input stands inside a PlanInputArrival of its own.
at::Tensor meta_input(const at::Tensor& like, const Shape& sizes);
// A CPU-prepared host tensor (a source picture, a mask) moved to `device` for a stage, its sizes declared by
// the caller as formulas of the stage's sizes: on Meta (a plan's trace) it is meta_input(host, sizes), so the
// picture follows the symbols; on a card it is transfer_prepared_tensor, after checking the declared sizes.
at::Tensor prepared_input(const at::Tensor& host, const at::Device& device, const Shape& sizes);
// The run side of a stage input whose plan builds its Meta phantom elsewhere (fb::meta_input in the family's
// resource plan, carried in the traced request): `host` uploaded to `device` as an input ARRIVING
// (plan::StageAllocation::Input), which the stage's cursor matches to the program's input site. The upload is the input
// itself, in the input's own dtype: a cast the plan makes after its meta_input is the stage's, on the card.
at::Tensor arriving_input(const at::Tensor& host, const at::Device& device);
// The tensor on Meta with its own sizes and strides (undefined: undefined): an exact trace's copy of a job's
// tensor, or a weight's Meta stand-in. Its sizes are plain numbers: a templated input is meta_input.
at::Tensor meta_like(const at::Tensor& tensor);
// pads: the last dimension first, as at::pad. mode: "constant", "reflect", "replicate".
at::Tensor pad(const at::Tensor& t, const Shape& pads, const std::string& mode = "constant", double value = 0.0);
// nearest or bilinear (align_corners false) to an explicit size of the last two dimensions.
// torch::nn::functional::interpolate with an output size, the same operator and arguments (upsampling.h,
// LibTorch 2.13: nearest, bilinear and bicubic upsample with no scales, the antialiased variants, area =
// adaptive_avg_pool2d), so the pixels are the same. The sizes are Dims, so a plan follows them: LibTorch's
// frontend computes a scale factor's output size in plain C++ the trace cannot see (the SDXL VAE constant,
// 8d38d78b), and the S1 check refuses the frontend call in traced sources.
at::Tensor interpolate(const at::Tensor& t, const Shape& size, const std::string& mode, bool align_corners = false,
                       bool antialias = false);

// ---- operators whose Meta decomposition differs from CUDA's ---------------------------------------------
// LibTorch counts every Meta tensor as tensor-subclass-like (TensorSubclassLikeUtils.h: kTensorSubclassLike
// holds MetaBit), and two composites the engine calls branch on that: on Meta they allocate what CUDA does
// not, so a trace of at::linear / at::matmul would not be the plan of the CUDA run. On a real tensor these
// ARE at::linear / at::matmul (the same kernels, the same bits); on a Meta tensor they run LibTorch's CUDA
// branch spelled out with the same operators (Linear.cpp linear and LinearAlgebra.cpp _matmul_impl at
// LibTorch 2.13.0's commit cf30153c). The plan rules refuse the diverging Meta branches, so a call that
// skips these gets no template (an error in the log) instead of a template of Meta's allocations.
// `bias` may be undefined.
at::Tensor linear(const at::Tensor& input, const at::Tensor& weight, const at::Tensor& bias = {});
at::Tensor matmul(const at::Tensor& a, const at::Tensor& b);
// Whether a Meta trace of at::linear / at::matmul with these operands takes LibTorch's subclass branch (what
// the plan rules refuse).
bool linear_diverges_on_meta(const at::Tensor& input, const at::Tensor& bias);
bool matmul_diverges_on_meta(const at::Tensor& a, const at::Tensor& b);

// ---- the work a Meta kernel stands for --------------------------------------------------------------------
// Its compute (operations) and kernel launches, counted as an operator use of kind "work": a template
// re-counts it at the evaluated sizes and multiplies it by its repeats, as it does a library operator's.
// Outside MetaOperatorPlanningScope, nothing. Every Meta branch counts its work through this, never by adding
// to the scope's plan (a direct addition stays at the traced size: audit 4, 12-16).
void count_work(const Dim& compute, std::int64_t invocations);
// The model forwards a plan stands for (StageResourcePlan::forward_count: a tiled decode's tile groups), added to
// the planning scope's plan; inside a recording trace the alternative's draft carries the sum as a formula
// (finish_trace). Outside MetaOperatorPlanningScope, nothing (only planning runs inside one: no real run
// counts). Call it once per loop with the loop's count.
void count_forwards(const Dim& forwards);
// Registers the "work" operator use: called once by install_meta_operator_planning, with the other kinds (a stored
// variant holding a "work" use must evaluate before any trace counted one).
void register_work_use();
// Registers the "topk" operator use (fb::topk), with the other kinds.
void register_topk_use();
// CUB's InclusiveSumByKey temp storage for `items` uint32 values on the card (torch_cub_sizes.cu, asked of
// LibTorch's own CCCL): PyTorch's multi-block topk scans with it twice, while its buffers are live.
std::size_t topk_scan_storage_bytes(std::int64_t items, int cuda_index);

// ---- code a template does not cover ----------------------------------------------------------------------------
// Inside a recording trace, fails it with `why`: the trace still runs (its concrete plan is right) and the key
// is served by the exact tier (§4 S8). Outside a trace, nothing. For paths planned with plain sizes on purpose
// (experiment settings, data-dependent sparse kernels, a library backend with no operator use).
void exact_only(const std::string& why);

// ---- loops and regions (§5.2a) ----------------------------------------------------------------------------
// Runs body(pass) for pass in [0, count). Every pass must allocate and free alike (frees of earlier passes'
// tensors included); the first and last passes may differ (they become the loop's head and tail).
// Kept: a pass may leave tensors behind (outputs gathered for a later cat). InPlace: a pass writes its results
// only into tensors made before the loop or by its first pass (the first pass always runs and never stands for
// the others: it may differ, as a result it allocates does), so an exact plan may count, rather than run, the
// middle passes that repeat an unchanged Meta pool, in an exact plan and a recording trace alike (§5.2a). The
// last 4 passes always run (the template compiler's largest tail). An InPlace body's allocations follow only
// what the tail covers (its count, the last pass's shorter length), never a pass's position or edges.
// Independent (a run's loop, traced as one pass: the training latent cache's encodes): every pass is that one
// pass's program and leaves nothing on the card for another (each image's latent goes to the host in its pass), so
// a run of any count walks every pass on a plan of ONE pass; a plan of any other count is still walked only at its
// own count (StageCursor: no fold keeps a carried instance where the next pass reads it, E51).
enum class RepeatPasses { Kept, InPlace, Independent };
void plan_repeat(const std::string& name, const Dim& count, const std::function<void(std::int64_t)>& body,
                 RepeatPasses kind = RepeatPasses::Kept);
void plan_region(const std::string& name, const std::function<void()>& body);
// A repeat's count as a symbol (§7: steps are a symbol, not a key field): inside the scope, an fb::plan_repeat
// named `name` takes `count` (a symbol, or a formula of symbols) as its count. Its traced value must equal the
// loop's own count, or the trace fails (exact tier, its reason counted): a loop the key builder counted wrong
// never takes the symbol silently. The innermost binding of a name wins. Outside a trace, nothing.
class PlanRepeatCount {
public:
    PlanRepeatCount(std::string name, Dim count);
    ~PlanRepeatCount();
    PlanRepeatCount(const PlanRepeatCount&) = delete;
    PlanRepeatCount& operator=(const PlanRepeatCount&) = delete;
    const std::string& name() const noexcept { return name_; }
    const Dim& count() const noexcept { return count_; }
    const PlanRepeatCount* outer() const noexcept { return outer_; }
    static const PlanRepeatCount* innermost() noexcept;

private:
    std::string name_;
    Dim count_;
    const PlanRepeatCount* outer_;
};
// Runs body(start, length) over [0, total) in pieces of `chunk` (the last piece the remainder), as a repeat:
// the middle pieces are identical, the last piece's start and length are formulas in the piece count.
// `chunk` may itself be a formula (a piece size that follows the job's sizes).
void plan_chunks(const std::string& name, const Dim& total, const Dim& chunk,
                 const std::function<void(const Dim& start, const Dim& length)>& body,
                 RepeatPasses kind = RepeatPasses::Kept);
// The same, telling the body which piece it is: the first piece (start 0) and the last (ending at `total`) are
// the loop's head and tail, so a piece that reads past its ends (a halo) can clamp at the range's own ends
// structurally, leaving every middle piece's sizes one formula.
struct Chunk { Dim start, length; bool first = true, last = true; };
void plan_chunks(const std::string& name, const Dim& total, const Dim& chunk,
                 const std::function<void(const Chunk&)>& body, RepeatPasses kind = RepeatPasses::Kept);

// Overlapping windows over [0, total) (LTX's decode in time, ltx_vae.cpp): every window `window` long but the
// last, with `halo` extra at each end that is not an end of the range. Window k begins at k x (window - 2 halo)
// and keeps [begin, end): the first keeps from 0, the last runs to `total`. Requires total > window > 2 halo
// (the caller's branch: a range that fits one window is the caller's own whole pass). As a repeat: the first
// window is its head, the last its tail (its length a formula in the window count), the middle ones alike.
struct TimeWindow { Dim begin, end, window_begin, window_end; bool first = true, last = true; };
void plan_time_windows(const std::string& name, const Dim& total, const Dim& window, std::int64_t halo,
                       const std::function<void(const TimeWindow&)>& body,
                       RepeatPasses kind = RepeatPasses::Kept);

// One tile of a tiled axis (tile_starts.hpp TileAxis), as plan_tiles hands it to its body.
struct TileStep {
    std::int64_t index = 0;            // which tile (its traced position)
    bool first = true, last = true;
    Dim start, length;
    Dim before{0}, after{0};           // the overlap with the tile before it and with the tile after it
};
// Runs body over the tiles of `axis`: the tiles before the last as one repeat (its first pass the head, the
// one before the last its tail: the last seam overlaps more), then the last tile on its own. One tile: one
// call. Each step's position is told without a guard; every size in it is a formula of the extent, and a
// start is counted from the front or the end, whichever bounds hold at more counts (axis_step).
void plan_tiles(const std::string& name, const foxburrow::TileAxis& axis,
                const std::function<void(const TileStep&)>& body);
// One tile of a two-axis grid (its row's step and its column's step).
struct TileCell { TileStep y, x; };
// Runs body over the tiles of ys x xs (row-major) in groups of `batch`, as plan_chunks: `length` is the group's
// tile count (a formula in the counts for the last group), `cells` its tiles' positions, told without a guard.
// A batch that groups tiles across rows: the groups' allocations follow their length, never their positions.
// THE CONTRACT the repeat's skipping rests on: a body whose allocations read a tile's place (its edges, its
// overlaps) must not use this (its last row's passes would be skipped as repeats of a middle one).
// The body writes its results only into tensors made before the call (RepeatPasses::InPlace).
void plan_tile_groups(const std::string& name, const foxburrow::TileAxis& ys, const foxburrow::TileAxis& xs,
                      std::int64_t batch, const std::function<void(const Dim& length,
                                                                   const std::vector<TileCell>& cells)>& body);

// ---- the one finish_trace (§5.4) -----------------------------------------------------------------------------
// The output bytes (each distinct storage once, at the device tensor alignment), the trace's graph pool, and
// the activation bytes (peak minus output minus library workspace, never negative), for an alternative traced
// in `scope`; written into the draft as expressions when a PlanTrace records, else as plain numbers.
// The peak and pool are the scope's whole-run figures in a template (its body's simulation to the end): an
// alternative finished while its scope keeps allocating for another is evaluated at least as large as traced,
// never smaller. Give each alternative its own scope where that matters.
// `outputs` are also recorded as the plan's planned outputs (StageResourcePlan::outputs, with their formulas in
// a template) when the trace's request names their bus slots (PlanRequest::output_slots, TraceOutputSlots):
// then they must be the stage's published outputs in that order, one per slot (else std::logic_error).
void finish_trace(foxburrow::plan::PlanDraft& draft, const foxburrow::MetaAllocationTraceScope& scope,
                  const std::vector<at::Tensor>& outputs);
// A tensor with every property of the input the bus will hold when its producer ends (device, dtype, sizes,
// strides, offset, storage bytes) and no data: Meta-dispatched, its storage on `device` with no memory behind
// it. Any op on it runs a Meta kernel (a data read throws); nothing can launch on the device. What a stage
// is planned from ahead of its inputs (PlanAheadScope), each number the producer's plan's own.
at::Tensor phantom_input(const foxburrow::PlannedOutput& output, at::Device device);
// A phantom of `sizes` with `like`'s element type and device, contiguous: a coverage probe's input, where the
// stage's real input has the job's sizes and the probe plans another's.
at::Tensor phantom_like(const at::Tensor& like, const std::vector<std::int64_t>& sizes);
// `tensor` as a phantom: its sizes, strides, offset, storage size, element type and device, and no data. A
// phantom already (phantom_input's) is itself. What a build queued for later keeps of a job's tensor.
at::Tensor likeness(const at::Tensor& tensor);
// The same, standing on `device`: a forecast of a tensor that will arrive from there.
at::Tensor likeness_on(const at::Tensor& tensor, const at::Device& device);
// The bus slots of the outputs this thread's trace finishes with (plan_cache's traces set it around a
// request's trace; set and read on the tracing thread only). Null or empty: none are recorded.
class TraceOutputSlots {
public:
    explicit TraceOutputSlots(const std::vector<int>* slots);
    ~TraceOutputSlots();
    TraceOutputSlots(const TraceOutputSlots&) = delete;
    TraceOutputSlots& operator=(const TraceOutputSlots&) = delete;

private:
    const std::vector<int>* outer_;
};
// The same finish for a simulation that is not a Meta allocator scope (a hand-written plan's ResourceLiveness):
// its body's serial, alignment and capture, its peak and pool, the output as a Dim.
void finish_simulation(foxburrow::plan::PlanDraft& draft, std::uint64_t body_serial, std::size_t alignment,
                       bool capture, std::size_t peak, std::size_t pool, const Dim& output);
// The same output bytes, as a Dim (for builders that need them apart).
Dim output_bytes(const std::vector<at::Tensor>& outputs);
// A draft for a plan the family fills through MetaOperatorPlanningScope: remembers the plan object, whose
// library operator uses belong to this alternative. Call after the trace that filled `plan`.
foxburrow::plan::PlanDraft draft_of(const foxburrow::StageResourcePlan& plan);

}  // namespace fb
