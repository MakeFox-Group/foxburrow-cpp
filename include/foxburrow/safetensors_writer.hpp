#pragma once

// Safetensors WRITER. The tree has had a reader since the beginning and no
// writer, which is the only reason the fp8 weight cache did not exist earlier:
// promotion runs on every load, converts ~6.9 GB of bf16 into ~3.2 GB of e4m3,
// and throws the result away when the model is evicted.
//
// Writing the promoted weights back out in the SAME container the loader
// already reads means the read side costs nothing new -- WeightSource and
// safetensors_dtype_to_torch already speak "F8_E4M3", and the checkpoint
// loaders already branch on an fp8 weight plus an F32 scale (see
// qwen3_encoder.cpp:392, gemma3_encoder.cpp:286, minimax_h3_dit.cpp:839).
//
// FORMAT, in full, because it is short:
//   [0,8)      u64 little-endian header length N
//   [8,8+N)    JSON: {"name":{"dtype":..,"shape":[..],"data_offsets":[a,b]},..}
//              plus an optional "__metadata__" object of string->string
//   [8+N,..)   the tensor blob; data_offsets are relative to its start
//
// Offsets must be non-overlapping and ascending, and the blob must be exactly
// as long as the last offset. Everything written here is contiguous CPU data.

#include <torch/types.h>

#include <cstddef>
#include <filesystem>
#include <map>
#include <string>

namespace foxburrow {

// Write `tensors` to `path` atomically: the bytes land in a sibling .tmp and
// are renamed into place, so a reader either sees the whole file or no file.
// A crash mid-write leaves the .tmp, never a short header over a truncated
// blob -- which would otherwise read back as a plausible tensor of garbage.
//
// Tensors are moved to CPU and made contiguous as needed; the caller may hand
// in CUDA tensors. `metadata` goes into "__metadata__" verbatim and is where
// the cache key lives.
//
// std::map, not unordered_map: the key order is the on-disk order, and a
// deterministic file for a deterministic input is what makes the cache
// verifiable by hashing it.
//
// Throws std::runtime_error on any I/O failure. Never leaves a partial file at
// `path`.
//
// `durable`: the bytes are forced to disk before the file is published, and
// the directory entry after, so `path` holds either the whole old file or the
// whole new one even after a power loss or a kernel crash. For files nothing
// can rebuild (a training job's committed state); a cache that can be
// recomputed does not pay for it.
void safetensors_write(const std::filesystem::path& path,
                       const std::map<std::string, torch::Tensor>& tensors,
                       const std::map<std::string, std::string>& metadata = {},
                       bool durable = false);

// The safetensors dtype spelling for a ScalarType -- the inverse of
// safetensors_dtype_to_torch. Throws std::invalid_argument for a type the
// format has no name for.
std::string torch_dtype_to_safetensors(c10::ScalarType t);

}  // namespace foxburrow
