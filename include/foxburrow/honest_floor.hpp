#pragma once

// honest_floor.hpp — the Honest-Floor VRAM ledger primitive (§7.6 R-V).
//
//   off_ledger() — the physical-truth fold the admission gate uses: a FRESH
//   cudaMemGetInfo poll nets out the CUDA context + foreign processes + our
//   caching pool so admission can never over-promise VRAM that physically
//   isn't there. vram_registry.cpp is the live consumer; this is the canonical
//   formula it (and any other caller) shares.
//
// The R-AG PollGeneration settle-window was removed -- see the note below.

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

// §R-AG settle-window (PollGeneration / poll_generation) was REMOVED: its
// producer half bumped a counter on every honest-floor poll, its consumer half
// was never written, and nothing ever called settled()/current(). The block
// prefetcher holds a static reserve (vram_prefetch_reserve_bytes(), default
// 512 MiB) instead. Do not resurrect it — the allocator rewrite makes prefetch
// landings allocate from an arena region we own, which is the real fix.

}  // namespace foxburrow::honest_floor
