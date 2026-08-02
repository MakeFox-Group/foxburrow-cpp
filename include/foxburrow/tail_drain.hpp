// tail_drain.hpp — TAIL component-grouped drains (§7.8.2.2; glossary line 102).
// Post-denoise stages (vae_decode*, esrgan_upscale, finalize) drain on a retiring
// executor GROUPED by their shared component, so one component load amortizes
// across every queued stage in the group (one VAE resident serves all pending
// vae_decodes; one ESRGAN serves all upscales). Two policies:
//   • tail_component() — the component-group key the drainer batches by.
//   • bond_force_target_in_tail() — §7.8.2.2: a job reclaimed AFTER denoise but
//     DURING its tail drain spends its progress bond forcing the TAIL component
//     group (VAE/ESRGAN/finalize), NOT the now-irrelevant UNet.
#pragma once

#include "foxburrow/stage_role.hpp"
#include "foxburrow/stage.hpp"   // Stage, StageId, JobId

#include <algorithm>
#include <chrono>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace foxburrow {

// (The TailComponent grouping API — the enum, tail_component_name,
//  tail_component, tail_drain_key and bond_force_target_in_tail — is DELETED.
//  It had zero callers, and worse, the key it computed DISAGREED with the one
//  TailDrainGrouper actually uses: it grouped by component ("tail:vae"), while
//  the grouper buckets by component_group(model_ref().label), i.e. the
//  checkpoint stem. Anyone reading this header to understand the bucket key
//  would have learned the wrong thing. The live key is in the grouper below.)


// ===========================================================================
// §S.2.4 TailDrainGrouper — coalesces trailing stages (vae_decode/finalize/esrgan) that share a
// tail component into one bucket so the component loads ONCE and the bucket drains as a batch.
// §S.1.6 all-stage mobility: buckets are GPU-AGNOSTIC (keyed by component group ONLY). The driver
// PLACES each drained bucket residency-aware across the burrow's GPUs (onto the card already holding
// the component), so one load serves tails from EVERY home — not one bucket per home GPU. A bucket
// flushes when width_cap is reached OR the coalesce window elapses (so the LAST sample never hangs).
// ===========================================================================
class TailDrainGrouper {
public:
    using Clock = std::chrono::steady_clock;
    explicit TailDrainGrouper(double coalesce_ms = 150.0, std::size_t width_cap = 8)
        : coalesce_ms_(coalesce_ms), width_cap_(width_cap) {}

    void enqueue(std::shared_ptr<Stage> tail_stage, std::string cg) {
        std::lock_guard<std::mutex> lk(mu_);
        auto& b = buckets_[cg];
        if (b.stages.empty()) { b.cg = cg; b.first_enqueue = Clock::now(); }
        b.stages.push_back(std::move(tail_stage));
    }

    // Buckets ready to flush (width_cap reached OR coalesce window elapsed). Returns + REMOVES them.
    // GPU-agnostic: the driver places each returned bucket residency-aware.
    std::vector<std::vector<std::shared_ptr<Stage>>> drainable(Clock::time_point now) {
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<std::vector<std::shared_ptr<Stage>>> out;
        for (auto it = buckets_.begin(); it != buckets_.end(); ) {
            auto& b = it->second;
            if (b.stages.empty()) { ++it; continue; }
            const double age_ms = std::chrono::duration<double, std::milli>(now - b.first_enqueue).count();
            if (b.stages.size() >= width_cap_ || age_ms >= coalesce_ms_) {
                out.push_back(std::move(b.stages));
                it = buckets_.erase(it);
            } else ++it;
        }
        return out;
    }

    // Like drainable(), but ALSO releases a bucket the instant `can_place(lead)` returns true — i.e. a
    // free feasible card can take its lead stage NOW — even before the coalesce window elapses. So a lone
    // tail on the just-idle producing card drains with ZERO wait; coalescing still happens only while
    // every card is busy (the bucket keeps waiting, ripening by width/age). `can_place` is invoked on the
    // bucket's first live (non-terminal) lead. Returns + REMOVES the released buckets.
    template <class CanPlace>
    std::vector<std::vector<std::shared_ptr<Stage>>>
    drainable_or_placeable(Clock::time_point now, CanPlace&& can_place) {
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<std::vector<std::shared_ptr<Stage>>> out;
        for (auto it = buckets_.begin(); it != buckets_.end(); ) {
            auto& b = it->second;
            if (b.stages.empty()) { ++it; continue; }
            const double age_ms = std::chrono::duration<double, std::milli>(now - b.first_enqueue).count();
            bool flush = (b.stages.size() >= width_cap_ || age_ms >= coalesce_ms_);
            if (!flush) {
                Stage* lead = nullptr;
                for (auto& s : b.stages) {
                    if (!s) continue;
                    const auto st = s->state();
                    if (st == StageState::Done || st == StageState::Failed
                        || st == StageState::Cancelled) continue;
                    lead = s.get(); break;
                }
                flush = (lead && can_place(*lead));
            }
            if (flush) { out.push_back(std::move(b.stages)); it = buckets_.erase(it); }
            else ++it;
        }
        return out;
    }

    void on_drained(const std::string& cg) {
        std::lock_guard<std::mutex> lk(mu_);
        buckets_.erase(cg);
    }

    void drop_job(const JobId& job_id) {
        std::lock_guard<std::mutex> lk(mu_);
        for (auto it = buckets_.begin(); it != buckets_.end(); ) {
            auto& v = it->second.stages;
            v.erase(std::remove_if(v.begin(), v.end(),
                    [&](const std::shared_ptr<Stage>& s){ return s && s->job_id() == job_id; }), v.end());
            if (v.empty()) it = buckets_.erase(it); else ++it;
        }
    }

    [[nodiscard]] std::size_t bucket_count() const { std::lock_guard<std::mutex> lk(mu_); return buckets_.size(); }

private:
    struct Bucket {
        std::string cg;
        std::vector<std::shared_ptr<Stage>> stages;
        Clock::time_point first_enqueue{};
    };
    mutable std::mutex mu_;
    std::unordered_map<std::string, Bucket> buckets_;
    double coalesce_ms_;
    std::size_t width_cap_;
};

}  // namespace foxburrow
