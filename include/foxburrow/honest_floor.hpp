#pragma once

// honest_floor.hpp — the Honest-Floor VRAM ledger primitive (§7.6 R-V + the R-AG
// keystone weld). Two pieces:
//   (1) off_ledger() — the physical-truth fold the admission gate uses: a FRESH
//       cudaMemGetInfo poll nets out the CUDA context + foreign processes + our
//       caching pool so admission can never over-promise VRAM that physically
//       isn't there. vram_registry.cpp is the live consumer; this is the canonical
//       formula it (and any other caller) shares.
//   (2) PollGeneration — the R-AG settle-window hand-off that closes the D1 OOM
//       hole: between a prefetch landing-event firing and the next honest-floor
//       re-poll, a concurrent admission could see the just-landed bytes as BOTH
//       free AND not-reserved. The fix is ONE monotonic counter (not a second
//       store): a landing event's reservation stays outstanding until the event
//       has COMPLETED *and* a fresh poll has been taken since it fired
//       (poll-generation > event.settle_gen).

#include <atomic>
#include <cstdint>

namespace foxburrow::honest_floor {

// Bytes used OUTSIDE our caching pool (CUDA context + cuBLAS/cuDNN scratch +
// foreign processes): max(0, (card_total − driver_free) − our_pool_bytes). The
// admission gate adds this to our live ledger to get physical resident bytes.
[[nodiscard]] inline std::uint64_t off_ledger(std::uint64_t card_total,
                                              std::uint64_t driver_free,
                                              std::uint64_t pool_bytes) noexcept {
    const std::uint64_t used_outside_driver =
        (card_total > driver_free) ? (card_total - driver_free) : 0;
    return used_outside_driver > pool_bytes ? used_outside_driver - pool_bytes : 0;
}

// Honest free bytes for admission: budget − (our live resident + off_ledger).
// Never returns more than physically free.
[[nodiscard]] inline std::uint64_t honest_free(std::uint64_t budget,
                                               std::uint64_t live_resident,
                                               std::uint64_t off_ledger_bytes) noexcept {
    const std::uint64_t phys = live_resident + off_ledger_bytes;
    return budget > phys ? budget - phys : 0;
}

// §R-AG settle-window. Bumped (bump()) on every fresh honest-floor poll; a prefetch
// landing event records current() at fire-time as its settle_gen and releases its
// standing reservation only once settled(settle_gen) is true AND the transfer
// completed. One counter, no second store, no free-side double-count.
// ⚠ NOT WIRED UP. bump() is called (vram_registry.cpp, on every fresh honest-floor
// poll), but NOTHING calls settled()/current() — the consumer half of this hand-off
// was never implemented, so the settle-window provides NO protection today. The block
// prefetcher instead holds a STATIC reserve (vram_prefetch_reserve_bytes(), default
// 512 MiB) rather than a standing reservation released on settle. Treat this class as
// design intent, not a live guarantee: do not assume a prefetch landing is gated on
// the poll generation. Wiring it means giving the prefetcher a real standing
// reservation and a correct release condition — release too early and you reintroduce
// the D1 OOM this was meant to close; never release and you leak the reservation.
class PollGeneration {
public:
    [[nodiscard]] std::uint64_t current() const noexcept {
        return gen_.load(std::memory_order_acquire);
    }
    std::uint64_t bump() noexcept {
        return gen_.fetch_add(1, std::memory_order_acq_rel) + 1;
    }
    [[nodiscard]] bool settled(std::uint64_t settle_gen) const noexcept {
        return current() > settle_gen;
    }
private:
    std::atomic<std::uint64_t> gen_{0};
};

// Process-global poll generation — the admission poll bumps it; prefetch landing
// events read it. One per process (the ledgers are per-device but the generation
// is a monotonic clock; a global counter is conservative across devices).
inline PollGeneration& poll_generation() {
    static PollGeneration g;
    return g;
}

}  // namespace foxburrow::honest_floor
