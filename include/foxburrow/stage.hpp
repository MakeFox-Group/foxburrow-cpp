#pragma once

// Stage-DAG scheduler primitives.
//
// A Job decomposes into a DAG of Stages. Each Stage is a unit of GPU
// work with explicit inputs (refs to other stages' outputs), explicit
// outputs (tensors that land on a chosen device), capability
// requirements, predicted VRAM bytes, and a predicted runtime.
//
// Why this exists: the previous worker_loop ran each Job to completion
// on one worker thread, blocking on cudaStreamSynchronize during
// cross-GPU handoffs (ESRGAN → aux). The blocked thread couldn't pick
// up the next Job, so jobs serialized even when GPUs were idle. With
// stages, each unit of work is independently schedulable — when a
// worker finishes a stage, it pulls the next ready one from the
// global queue. Cross-GPU hops run on the destination worker's own
// thread; the originating worker is free to start something else.
//
// Tensor lifetime:
//   * Stage outputs live in a StageBus (per-Job, owned by the Job).
//   * Each output has an explicit device. Downstream stages on a
//     different device trigger a transfer at dispatch time.
//   * The bus refcounts outputs by remaining consumer count and
//     releases the tensor as soon as all consumers are done.
//
// Scheduling:
//   * StageScheduler::on_stage_ready(stage_id) when all deps satisfied.
//   * On worker idle, scheduler picks the best ready stage for that
//     worker (capability match + fits + locality + warmth + priority).
//   * Output of a finished stage triggers downstream ready checks.

#include "foxburrow/job.hpp"

#include <torch/torch.h>

#include <atomic>
#include <chrono>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace foxburrow {

// ---------- Stage identity / labels ----------

// Stable string IDs identify well-known stage shapes. Used by the bot
// for user-facing labels (via Queue.Stage.<id> resx lookup) and by the
// scheduler for runtime statistics keyed on (kind, model).
namespace stage_kind {
    constexpr const char* kPrepRequest      = "prep_request";       // CPU-only: parse, resolve checkpoint
    constexpr const char* kTextEncodePos    = "text_encode_pos";    // CLIP-L + CLIP-G forward on positive prompt
    constexpr const char* kTextEncodeNeg    = "text_encode_neg";    // CLIP-L + CLIP-G forward on negative prompt
    constexpr const char* kInitLatent       = "init_latent";        // txt2img random / img2img encode → x_init
    constexpr const char* kDenoiseBase      = "denoise_base";       // UNet sampling loop at base resolution
    constexpr const char* kVaeDecodeBase    = "vae_decode_base";    // VAE decode base latent → image (hires only)
    constexpr const char* kEsrgan           = "esrgan";             // ESRGAN upscale (pixel-space)
    constexpr const char* kVaeEncodeHires   = "vae_encode_hires";   // VAE encode upscaled image → latent (hires only)
    constexpr const char* kDenoiseHires     = "denoise_hires";      // UNet sampling at hires resolution
    constexpr const char* kVaeDecodeFinal   = "vae_decode_final";   // Final VAE decode → output image
    constexpr const char* kFinalize         = "finalize";           // CPU: PNG encode + result delivery
}

// ---------- Stage outputs ----------

// A typed tensor reference produced by one stage and consumed by zero
// or more downstream stages. Lives in StageBus; ref-counted there.
// Transferring to a different device clones the tensor (PCIe copy on
// the destination's stream).
struct StageTensor {
    torch::Tensor   tensor;         // empty until producer finishes
    torch::Device   device;         // device the tensor currently lives on

    StageTensor() : device(torch::kCPU) {}
    StageTensor(torch::Tensor t, torch::Device d)
        : tensor(std::move(t)), device(d) {}
};

// Output slot identifier — most stages emit one tensor, but text_encode
// and others may emit multiple (cond + pooled + added_cond). The slot
// index lets downstream stages reference a specific output without
// inventing N stage IDs.
struct OutputRef {
    std::string stage_id;
    int         slot = 0;
};

// ---------- StageBus: per-Job tensor storage ----------
//
// Producers store outputs at (stage_id, slot). Consumers pull. Refcount
// tracks remaining consumers; when zero, the tensor is dropped to free
// VRAM. The bus is thread-safe under shared_mutex — many readers, one
// writer per slot.

class StageBus {
public:
    StageBus() = default;

    // Producer side: declare a slot before consumers go looking. The
    // declared refcount is the number of downstream stages that will
    // read this slot. Once each consumer takes it, the bus drops it.
    void declare(const std::string& stage_id, int slot, int consumer_count);

    // Producer side: publish the actual tensor for a previously-declared
    // slot. Wakes any consumers waiting via take_when_ready().
    void publish(const std::string& stage_id, int slot,
                 torch::Tensor tensor, torch::Device device);

    // Consumer side: take (and decrement refcount) the tensor for a
    // slot. If the tensor isn't on `want_device`, it's transferred
    // (cross-GPU copy). Returns the tensor on `want_device`.
    //
    // Blocks via the bus's cv until the producer publishes. Caller is
    // responsible for not calling this from a worker that produces an
    // upstream dependency (no cycle detection).
    torch::Tensor take(const std::string& stage_id, int slot,
                       torch::Device want_device);

    // Producer-side observation: did we already publish this slot?
    bool published(const std::string& stage_id, int slot) const;

    // Releases all storage. Called when a Job completes (success or
    // failure) so partially-produced tensors don't leak.
    void clear();

private:
    struct Slot {
        torch::Tensor tensor;
        torch::Device device = torch::Device(torch::kCPU);
        int           refcount = 0;
        bool          published = false;
    };
    using Key = std::pair<std::string, int>;
    struct KeyHash {
        std::size_t operator()(const Key& k) const noexcept {
            return std::hash<std::string>{}(k.first) ^ (std::hash<int>{}(k.second) << 1);
        }
    };

    mutable std::shared_mutex mu_;
    std::condition_variable_any cv_;
    std::unordered_map<Key, Slot, KeyHash> slots_;
};

// ---------- StageContext: per-stage execution params ----------
//
// Passed to a stage's run() function. Wraps the per-stage I/O surface
// so stage authors don't need to thread bus references manually. Also
// carries the worker-side handles (ComponentManager, BPE tokenizer,
// etc.) that the stage needs.

struct Stage;
class Dispatcher;

struct StageContext {
    // Identity
    std::string             job_id;
    const Stage*            stage = nullptr;       // the stage being run (for outputs)
    torch::Device           device = torch::Device(torch::kCPU);
    // Which worker is executing this stage. Stage closures use this to
    // route Dispatcher::submit_with_invoke() calls back to the same
    // worker (so the closure runs on its worker_loop thread with all
    // the per-worker setup — bundle, LoRAs, hooks — in place).
    int                     worker_index = -1;

    // Tensor I/O
    StageBus*               bus = nullptr;

    // Worker-side resources. Set by the worker_loop wrapper.
    void*                   worker = nullptr;      // Worker* (opaque to avoid circular deps)

    // Progress reporting — calls JobStore::set_progress(job_id, pct).
    std::function<void(int /*pct*/)> on_progress;

    // Cancellation. Stages must check this between substeps where
    // sensible (sampling loops, tiled VAE, etc.).
    std::atomic<bool>*      cancel = nullptr;

    // Convenience: read an input tensor onto this stage's device.
    torch::Tensor input(const OutputRef& ref) {
        return bus->take(ref.stage_id, ref.slot, device);
    }

    // Convenience: publish an output to this stage's slot N. Defined
    // in stage.cpp because the inline-friendly version would dereference
    // an incomplete Stage type.
    void output(torch::Tensor t);
    void output_slot(int slot, torch::Tensor t);
};

// ---------- Stage ----------

struct Stage {
    // Unique within a Job. Convention: "<job_id>.<kind>" or
    // "<job_id>.<kind>.<seq>" when a job has multiple of the same kind.
    std::string                         id;

    // One of stage_kind::* (or another stable identifier). Used by the
    // bot for user-facing labels, and by traffic_stats for runtime
    // bookkeeping.
    std::string                         kind;

    // Job this stage belongs to. Stages from the same job share a
    // StageBus and a progress hook.
    std::string                         job_id;

    // Capability requirements (legacy back-compat field — populated
    // automatically from op_tag where possible). Newer code prefers
    // op_tag + needed_models which feed into per-card allow_ops /
    // allow_models gate checks done in the placement engine.
    std::set<std::string>               required_caps;

    // Operator tag — one of the names from known_op_tags() (e.g.
    // "esrgan", "unet_sample", "vae_decode"). Empty for utility
    // stages like finalize. The placement engine uses this to apply
    // each card's allow_ops / deny_ops gate.
    std::string                         op_tag;

    // Models this operator needs (e.g. "yiffymix_v61XL.unet",
    // "sdxl-vae-fp16-fix", "RealESRGAN_x2plus"). Used by:
    //   • per-card allow_models / deny_models gate
    //   • residency_of() lookup for cold-load cost in the placement score
    // Empty = no model dependency (e.g. bicubic resize, finalize).
    std::vector<std::string>            needed_models;

    // Predicted VRAM activation peak in bytes. Used by the placer to
    // gate against current free space + evictable cache on each
    // candidate. Includes tile-batch + cuDNN workspace overhead.
    std::size_t                         predicted_bytes = 0;

    // Predicted wall-clock runtime in milliseconds. Used to score the
    // critical path (longer remaining path = higher priority) and to
    // forecast worker free times for upstream-stage placement.
    double                              predicted_ms = 0.0;

    // Optional: pin this stage to a specific worker index. Used during
    // the gradual migration from the legacy job-routing path — the
    // existing Scheduler::route() picks a worker, then the SDXL stage
    // builder pins the gen stage to that worker so the SDXLPipeline
    // captured by its run() runs on the matching ComponentManager.
    // When unset, the scheduler is free to pick the best-fitting
    // worker that satisfies required_caps.
    std::optional<int>                  pinned_worker;

    // Input edges. Each entry is "stage X produced an output at slot Y;
    // we read it." The scheduler waits for all listed producers to
    // publish before marking this stage ready. The runtime materializes
    // each input on `StageContext::device` at run time.
    std::vector<OutputRef>              inputs;

    // The actual GPU work. Reads inputs from ctx.bus, publishes
    // outputs to ctx.bus. May call ctx.on_progress(pct) for live
    // updates and ctx.cancel->load() to abort.
    std::function<void(StageContext&)>  run;

    // ── Peer-batching (optional) ────────────────────────────────────
    // When `batchable` is true, the scheduler may pick this stage
    // together with up to `batch_max - 1` other Ready stages whose
    // can_batch_with(*this) is true and that this stage's
    // can_batch_with(other) is also true (symmetry required).
    //
    // Batched dispatch invokes `run_batched(contexts)` with one
    // StageContext per grouped stage — contexts[0] is THIS stage
    // (the primary), contexts[1..] are the peers. The handler is
    // responsible for gathering inputs from each context's bus,
    // running a single batched operator on the GPU, and scattering
    // outputs back to each context's bus.
    //
    // If `run_batched` is empty or batchable=false or fewer than 2
    // compatible stages are Ready at pick time, the scheduler falls
    // back to single-stage `run(ctx)`.
    bool                                batchable = false;
    int                                 batch_max = 4;
    std::function<bool(const Stage&)>   can_batch_with;
    std::function<void(std::vector<StageContext>&)> run_batched;

    // Opaque per-stage state used by batch-compatibility predicates to
    // peek at peer stages' parameters. The producer (the stage builder)
    // owns the lifetime: typically a shared_ptr to a per-job context
    // (e.g. SDXLOpJobCtx) captured by the stage's `run` / `run_batched`
    // closures, so the pointee outlives the Stage. The scheduler treats
    // this as completely opaque; only `can_batch_with` reads it.
    void*                               op_state = nullptr;

    // Number of downstream stages that will consume each output slot.
    // Tells StageBus when to release the tensor (refcount hits zero).
    // Index 0 → consumers of slot 0, etc.
    std::vector<int>                    output_consumers;

    // Convenience helper used by stage builders: declare all output
    // slots up front so consumers blocking on take() see a slot to
    // wait on. Called by the scheduler before dispatch.
    void declare_outputs(StageBus& bus) const {
        for (std::size_t slot = 0; slot < output_consumers.size(); ++slot) {
            bus.declare(id, static_cast<int>(slot), output_consumers[slot]);
        }
    }
};

// ---------- StageGraph: a Job's DAG ----------
//
// Built by pipelines from a request. Stage IDs must be unique within
// a graph; references between stages use those IDs.

struct StageGraph {
    std::string                 job_id;
    JobKind                     job_kind = JobKind::Generate;
    std::vector<Stage>          stages;

    // Owning bus. Stages publish/consume here. Lives as long as the
    // graph; the scheduler drops the graph after all stages complete.
    std::shared_ptr<StageBus>   bus = std::make_shared<StageBus>();

    // Final result stage — its output(s) get pulled out by the
    // dispatcher's job-completion handler. For Generate jobs this is
    // the kFinalize stage; for Upscale, kEsrgan; for Tag, the tagger
    // stage; etc.
    std::string                 result_stage_id;

    // Validate the DAG: no cycles, every input references an existing
    // stage's declared output, every stage has a run function, etc.
    // Throws std::runtime_error with a descriptive message on first
    // violation.
    void validate() const;
};

}  // namespace foxburrow
