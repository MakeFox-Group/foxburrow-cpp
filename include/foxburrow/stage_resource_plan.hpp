#pragma once

#include "foxburrow/content_key.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace foxburrow {

class Gpu;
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

    // False until every allocation family has an explicit source/layout or a
    // measured library-workspace bound. An incomplete declaration cannot be
    // represented as production evidence by a successful small workload.
    bool complete = false;

    [[nodiscard]] bool tiled() const noexcept {
        return tile_width > 0 || tile_height > 0 || tile_frames > 0 || attention_query_tile > 0;
    }
    [[nodiscard]] std::size_t durable_bytes() const {
        return checked_resource_add(checked_resource_add(resident_weights_bytes,
            streaming_ring_bytes), graph_storage_bytes);
    }
    [[nodiscard]] std::size_t workspace_bytes() const {
        if (workspace_reuse_bytes)
            return checked_resource_add(
                checked_resource_add(checked_resource_add(input_copy_bytes,
                    transient_load_bytes), workspace_reuse_bytes),
                library_workspace_bytes);
        std::size_t n = input_copy_bytes;
        for (const auto value : {output_bytes, activation_bytes,
                                 library_workspace_bytes, transient_load_bytes})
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
    const UpcomingComponentUses* upcoming = nullptr);

void observe_stage_resource_cost(int cuda_index, const StageResourcePlan& plan,
                                 double elapsed_compute_ms);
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
    explicit StageResourcePlanScope(std::shared_ptr<const StageResourcePlan> plan);
    ~StageResourcePlanScope();
    StageResourcePlanScope(const StageResourcePlanScope&) = delete;
    StageResourcePlanScope& operator=(const StageResourcePlanScope&) = delete;
    static std::shared_ptr<const StageResourcePlan> current();
private:
    std::shared_ptr<const StageResourcePlan> previous_;
};

}  // namespace foxburrow
