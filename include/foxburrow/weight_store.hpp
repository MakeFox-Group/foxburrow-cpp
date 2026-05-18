#pragma once

#include "foxburrow/safetensors.hpp"

#include <filesystem>
#include <memory>
#include <shared_mutex>
#include <string>
#include <unordered_map>

namespace foxburrow {

// Process-wide store for safetensors files.
//
// Owns SafetensorsFile instances (mmap-backed). Threadsafe: many readers
// concurrently materialize tensors; first-load and eviction take a write lock.
// Cheap to keep open: mmap'd files cost virtual address space, not RAM, until
// pages are touched.
class WeightStore {
public:
    // Open (or reuse) a checkpoint file. Returns a stable handle.
    std::shared_ptr<SafetensorsFile> open(const std::filesystem::path& path);

    // Look up a previously-opened checkpoint, or nullptr if not open.
    std::shared_ptr<SafetensorsFile> get(const std::filesystem::path& path) const;

    // Drop the in-store reference. External shared_ptr holders keep the mmap
    // alive until they release; new open() calls re-mmap.
    void release(const std::filesystem::path& path);

    std::size_t size() const;

private:
    mutable std::shared_mutex mu_;
    std::unordered_map<std::string, std::shared_ptr<SafetensorsFile>> files_;
};

}  // namespace foxburrow
