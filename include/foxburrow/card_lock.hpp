#pragma once

// A CUDA card's identity and its one-process ownership. Kept apart from config.hpp so a tool that links only the
// CUDA runtime (vmm_check) holds its cards the same way as the daemon.

#include <string>

namespace foxburrow {

// The canonical "GPU-1a2b3c4d-..." form of an active CUDA device index, as nvidia-smi -L prints it (no context:
// cudaGetDeviceProperties). Throws on a CUDA failure.
std::string cuda_device_uuid(int device_index);

// Holds CUDA card `device_index` for this process's life: an exclusive flock (FileLock) on
// /dev/shm/foxburrow-card-<uuid>.lock. One process per card: a second foxburrowd, or a check tool, beside the
// daemon made contexts and carved an arena on the daemon's cards (2026-12-19: a 22.7 GB carve on glucose's
// cuda:0 OOM'd a running stage). Every process that uses a card takes it before its first CUDA call on it (a
// context alone is hundreds of MiB, and an allocation beside the daemon shrinks what its arena can still
// commit): the daemon in main, each check tool and bench in its main (hold_card_for_tool), and carve_all again
// for each card it carves. (tools/sdxl_kernels/*.cu and tools/kernel_tuning/gemm_bench.cpp, built by hand
// outside CMake, do not: run them only on a card no daemon uses.) Called again for a card already held, it
// verifies the lock file is still the one held (lock-then-verify: a removed file ends the exclusion for whoever
// opens the path afresh) and takes the new one if it was replaced, keeping the old until then. Throws
// std::runtime_error naming the card, and the process holding it or why the file cannot be locked.
void hold_card(int device_index);

// hold_card for a check tool or bench: a card held elsewhere is said on stderr and the tool exits 2.
void hold_card_for_tool(int device_index);

}  // namespace foxburrow
