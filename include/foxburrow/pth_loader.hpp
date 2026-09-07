#pragma once

// Read a PyTorch `.pth` / `.pt` file written by `torch.save(state_dict, ...)`.
//
// A .pth file is a ZIP archive containing one pickle blob (`data.pkl`) plus
// separate `data/{idx}` files holding raw tensor storage. We use libtorch's
// `caffe2::serialize::PyTorchStreamReader` + `torch::jit::readArchiveAndTensors`
// to parse both at once — they are the same primitives torch.load() uses
// underneath.
//
// Models in the wild (e.g. Real-ESRGAN .pth) often wrap the state dict in
// `{"params_ema": {...}, "params": {...}}`. `load_pth_state_dict` returns
// the raw outer dict; `unwrap_pth_state_dict` peels common wrappers.

#include <torch/torch.h>

#include "foxburrow/versioned_file_cache.hpp"

#include <filesystem>
#include <optional>
#include <string>
#include <unordered_map>

namespace foxburrow {

// Returns the state dict from the .pth file. If the outer dict has a
// "params_ema" or "params" entry that is itself a dict (Real-ESRGAN
// convention), descends to that — prefers "params_ema". Throws on read/parse
// failure or if no string-keyed tensor dict is found at the top level or one
// level below.
std::unordered_map<std::string, torch::Tensor>
load_pth_state_dict(const std::filesystem::path& path,
                    std::optional<FileVersion> expected_version = std::nullopt);

}  // namespace foxburrow
