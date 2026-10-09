#pragma once

// Lane — one scheduler slot on a physical card.
//
// WHY THIS EXISTS. `Gpu` used to be per-LANE: with parallel_stages > 1 several
// Gpu objects shared one cuda_index and were driven as independent lanes. But
// almost everything on it was per-CARD -- total/free VRAM, thermals, the
// fragmentation ratio, the defragging flag, teardown history, the NVML probe
// thread, the CUDA context overhead. A split card therefore had N objects each
// holding a private copy of one card's physical truth, and N NVML poll threads
// on one device.
//
// That is not hypothetical. It is the defect class 3c2c103 had to fix one site
// at a time: N GpuLedger objects installed under one device key (split-brain
// residency, aliased tokens, the shared allocator fenced at 1/N of the card),
// 23 dispatcher sites subscripting the lane vector with a physical ordinal,
// by_uuid resolving to lane 0, a pipeline dropped on the wrong lane. And one
// instance was still live until this change: vram_registry.cpp did
// Gpus::instance()[device_.index()].record_teardown(), indexing the LOGICAL
// lane vector with the PHYSICAL cuda ordinal.
//
// Putting the residency list and reserve() on the per-lane object -- which the
// model/cache rewrite needs -- would have re-created all of it. So ownership is
// fixed instead: Gpu is now the physical card, one per cuda_index, and Lane
// holds the genuinely per-lane state with a reference to its card.
//
// THE ACCESSOR IS THE POINT. Gpus::operator[] is DELETED. It took "an index"
// and every caller had to know, unwritten, whether that meant a lane or a
// cuda ordinal -- which is exactly how the bug above got written and stayed
// written. Callers now say lane() or card() and the compiler checks them.

#include "foxburrow/gpu.hpp"

#include <c10/cuda/CUDAStream.h>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <memory>
#include <mutex>
#include <optional>
#include <string>

namespace foxburrow {

class Lane {
public:
    // `index` logical scheduler slot -- runners_/active_job_/events key on it.
    // `split_slot`/`split_count` position within the card's split (1 = not split).
    //
    // `tagger`: THE CARD'S TAGGER LANE (Gpus::add_tagger_lane). It is not one
    // of the card's scheduler slots: it exists beside them, runs nothing but
    // tag jobs, and no other work is ever placed on it. It carries the index
    // of the card's first scheduler slot (what policy, events and timing rows
    // key on: the tagger answers to that GPU section), its own slot number
    // after the card's last, and always its own CUDA stream.
    Lane(int index, Gpu& card, int split_slot, int split_count, bool tagger = false);

    // Pinned once created: GpuRunner threads hold references.
    Lane(Lane&&) = delete;
    Lane& operator=(Lane&&) = delete;
    Lane(const Lane&) = delete;
    Lane& operator=(const Lane&) = delete;

    // ------- Identity -------
    Gpu&                card()        noexcept       { return card_; }
    const Gpu&          card()  const noexcept       { return card_; }
    int                 index() const noexcept       { return index_; }
    int                 split_slot()  const noexcept { return split_slot_; }
    int                 split_count() const noexcept { return split_count_; }
    bool                is_split()    const noexcept { return split_count_ > 1; }
    bool                tagger()      const noexcept { return tagger_; }
    // The crash black box's slot (crash_context.hpp). A tagger lane shares its
    // index with a scheduler slot whose stage may be running at the same
    // moment, so it notes into a slot of its own.
    int                 crash_slot()  const noexcept { return crash_slot_; }
    void                set_crash_slot(int slot) noexcept { crash_slot_ = slot; }

    // The CUDA stream this lane executes on. Distinct per split sibling so
    // concurrent lanes on one card overlap on the GPU; the card's DEFAULT
    // stream when not split (byte-identical to pre-split behaviour).
    c10::cuda::CUDAStream stream() const;

    // ------- Occupancy -------
    // Busy while a stage runs on the lane (set_busy/set_ready, the runner's)
    // or while the lane is HELD for work that is not a stage.
    Gpu::Busy           busy_status() const {
        return held_.load(std::memory_order_acquire) > 0 ? Gpu::Busy::Busy
                                                         : busy_.load(std::memory_order_acquire);
    }
    void                set_busy();
    void                set_ready();
    // A hold keeps the lane Busy whatever its runner sets around its stages:
    // the tagger lane is held from the moment its tagger's load or unload is
    // decided until that work is over, so a stage that finishes in between
    // (and marks the lane ready) does not make the lane look idle to the
    // quiesce before a card is abandoned. Counted: every hold_busy is paired
    // with one release_busy.
    void                hold_busy() noexcept { held_.fetch_add(1, std::memory_order_acq_rel); }
    void                release_busy() noexcept { held_.fetch_sub(1, std::memory_order_acq_rel); }
    // A hold as an object: taken when it is made, let go when its last copy
    // is gone. For a hold that travels with a task to the lane's thread: a
    // task that is dropped unrun (the runner stopped, or died) lets go with
    // it, where a hold released by the task's own code stayed for good.
    class BusyHold {
    public:
        explicit BusyHold(Lane& lane) noexcept : lane_(lane) { lane_.hold_busy(); }
        ~BusyHold() { lane_.release_busy(); }
        BusyHold(const BusyHold&) = delete;
        BusyHold& operator=(const BusyHold&) = delete;
    private:
        Lane& lane_;
    };
    [[nodiscard]] std::shared_ptr<BusyHold> hold() { return std::make_shared<BusyHold>(*this); }

    // Scheduler queue depth: work units sitting in this lane's GpuRunner inbox
    // WAITING to execute. busy_status alone bounces between in-flight stages
    // and undercounts the true wait.
    std::size_t         pending_work() const { return pending_work_.load(std::memory_order_acquire); }
    void                bump_pending(std::ptrdiff_t delta) noexcept;

    // Jobs whose FINAL stage completed on this lane. Exported as
    // gpus[].jobs_done / /api/v1/gpus.jobs_completed, which read a permanent 0
    // because the only increments lived on the direct paths (SD15-only, and
    // fusion which is off by default) while every live job goes through stages.
    void                note_job_completed() {
        jobs_completed_.fetch_add(1, std::memory_order_relaxed);
    }
    std::uint64_t       jobs_completed() const {
        return jobs_completed_.load(std::memory_order_relaxed);
    }

    // ------- Active work (cold-load visibility) -------
    // Label of the checkpoint the running unit is working on ("" idle). With
    // the card's resident set, the bot derives "this GPU is LOADING model M" =
    // active_model == M AND M not yet resident, so it can count in-flight cold
    // loads instead of redundantly loading the same model elsewhere.
    void                set_active_model(std::string label);
    void                clear_active_model();
    std::string         active_model() const;
    double              active_model_age_s() const;   // 0 when idle

    // op_tag of the stage currently executing ("" idle), and how long it has
    // been running. predicted_free_ms(expected) = max(0, expected - running_ms).
    std::string         current_op() const;
    void                set_current_op(std::string op);
    double              current_op_running_ms() const;   // 0 when idle

private:
    int   index_;
    Gpu&  card_;
    int   split_slot_  = 0;
    int   split_count_ = 1;
    bool  tagger_      = false;
    int   crash_slot_  = 0;
    std::optional<c10::cuda::CUDAStream> stream_;   // nullopt = card's default stream

    std::atomic<Gpu::Busy>    busy_{Gpu::Busy::Ready};
    std::atomic<int>          held_{0};   // see hold_busy
    std::atomic<std::size_t>  pending_work_{0};
    std::atomic<std::uint64_t> jobs_completed_{0};

    mutable std::mutex active_mu_;
    std::string        active_model_;
    std::string        current_op_;
    std::chrono::steady_clock::time_point active_since_{};
    std::chrono::steady_clock::time_point op_since_{};
};

}  // namespace foxburrow
