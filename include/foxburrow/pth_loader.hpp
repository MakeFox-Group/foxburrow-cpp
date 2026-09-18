#pragma once

// Read a PyTorch `.pth` / `.pt` file written by `torch.save(state_dict, ...)`.
//
// The pickle declares storage identities and tensor views. Metadata inspection
// reads no weight payload. Execution reads each physical storage once directly
// into a funded host slab, preserving aliases until their final consumer exits.

#include <torch/torch.h>

#include "foxburrow/versioned_file_cache.hpp"
#include "foxburrow/weights.hpp"

#include <filesystem>
#include <optional>
#include <string>
#include <unordered_map>

namespace foxburrow {

struct PthStatePlan {
    std::unordered_map<std::string, torch::Tensor> tensors; // metadata only
    std::size_t storage_bytes = 0; // aligned, deduplicated archive storages
};

PthStatePlan inspect_pth_state_dict(const std::filesystem::path& path,
                                  std::optional<FileVersion> expected_version);

// Prefer params_ema over params when the archive wraps its state dictionary.
// Every weight allocation is funded before the archive payload is read.
std::unordered_map<std::string, torch::Tensor>
load_pth_state_dict(const std::filesystem::path& path,
                   std::optional<FileVersion> expected_version,
                   const Weights::StorageAllocator& allocator);

}  // namespace foxburrow
