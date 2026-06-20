#pragma once

// micro_batch.hpp — denoise micro-batching / fusion (spec §7.10.7, §7.8.6). Sits
// BELOW the scheduler: the job pool stays logically B=1, and the runner fuses
// same-SIGNATURE jobs into one wider forward when they fit WITHOUT eviction. The
// fusion width is bounded by the SAME peak-resident-bytes class the feasibility
// lattice validated (§7.8.6) — a fused formation is never admitted at a width the
// feasibility bit never checked. Default OFF (kill-switch); MAX_FUSED_WIDTH = 16.

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace foxburrow {

inline constexpr int kMaxFusedWidth = 16;   // code-design MAX_FUSED_WIDTH

// Two jobs are fusable iff identical signature: same model payload, same step
// geometry (dims), same step count, same sampler/scheduler. Different signature ⇒
// different forward, never fused.
struct FusionSignature {
    std::string model_payload_hex;
    std::uint32_t width = 0, height = 0;
    std::uint32_t steps = 0;
    std::string sampler;
    friend bool operator==(const FusionSignature&, const FusionSignature&) = default;
};

// §7.8.6 / §7.10.7: the max fusion width that fits WITHOUT eviction. The first
// member pays the resident model bytes; each ADDITIONAL member adds only its
// marginal (activation) bytes. B is clamped to [1, MAX_FUSED_WIDTH].
inline int max_fuse_width(std::uint64_t resident_free_bytes,
                          std::uint64_t per_member_marginal_bytes,
                          int hard_cap = kMaxFusedWidth) {
    if (per_member_marginal_bytes == 0) return hard_cap;
    const std::uint64_t fit = resident_free_bytes / per_member_marginal_bytes;
    return static_cast<int>(std::clamp<std::uint64_t>(fit, 1, static_cast<std::uint64_t>(hard_cap)));
}

// A forming batch of same-signature jobs. The Broker is the single writer of
// resident_free; the formation only accumulates members up to the width the
// feasibility class permits.
class Formation {
public:
    Formation(FusionSignature sig, int max_width)
        : sig_(std::move(sig)), max_width_(std::max(1, max_width)) {}

    // Try to add a job; succeeds iff same signature and under the width bound.
    bool try_add(std::uint64_t job_id, const FusionSignature& sig) {
        if (!(sig == sig_)) return false;
        if (static_cast<int>(members_.size()) >= max_width_) return false;
        members_.push_back(job_id);
        return true;
    }

    [[nodiscard]] int width() const noexcept { return static_cast<int>(members_.size()); }
    [[nodiscard]] bool full() const noexcept { return width() >= max_width_; }
    [[nodiscard]] const std::vector<std::uint64_t>& members() const noexcept { return members_; }
    [[nodiscard]] const FusionSignature& signature() const noexcept { return sig_; }

    // §7.7.4: total formation runtime at the MEASURED per-step time at width B.
    // (fused_step_ms_B is supplied by the runner's measurement, never an estimate
    // that ignores fusion.)
    [[nodiscard]] double formation_runtime_ms(double fused_step_ms_B) const {
        return fused_step_ms_B * static_cast<double>(sig_.steps);
    }

private:
    FusionSignature sig_;
    int max_width_;
    std::vector<std::uint64_t> members_;
};

}  // namespace foxburrow
