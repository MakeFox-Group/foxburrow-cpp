#pragma once

// cached_safetensors.hpp — the Cache<T> payload that replaced the legacy FileCache.
// FileCache hard-coded `shared_ptr<SafetensorsFile>` as its value + SafetensorsFile::
// open() as its loader; the typed Cache<T> takes a caller-supplied loader and hands
// back `shared_ptr<const T>`. SafetensorsFile is intentionally MUTABLE (its
// materialize() memoizes into an internal `ready_` map), so we wrap it: the Cache
// owns a `const CachedSafetensors`, but the held `file` shared_ptr is still mutable,
// so every Z-Image / Flux2 / LoRA / VAE consumer keeps calling the same
// SafetensorsFile methods through `->file` with zero const-propagation churn.
//
// bytes() = the mmap size, which is exactly the byte-budget basis the old FileCache
// LRU used, so cache sizing/eviction behaviour is unchanged.

#include "foxburrow/safetensors.hpp"

#include <cstddef>
#include <memory>

namespace foxburrow {

struct CachedSafetensors {
    std::shared_ptr<SafetensorsFile> file;
    std::size_t bytes() const noexcept { return file ? file->file_size() : 0; }
};

}  // namespace foxburrow
