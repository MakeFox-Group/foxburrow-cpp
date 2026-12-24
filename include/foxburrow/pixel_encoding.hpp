#pragma once

// THE conversions between a picture's encodings, one of each kind. Every pipeline uses these and none writes its
// own, and a stage's plan traces the same expressions on meta tensors (design E23 decision 7: the plan traces a
// stage's whole device work), so each conversion's allocations are the run's own.

#include <torch/torch.h>

namespace foxburrow {

struct GeneratedImage;

// [0,1] float -> uint8, rounded (to(kByte) truncates: a ~0.5/255 downward bias) and clamped to [0,255]. Same
// device as `unit`, NCHW-contiguous whatever its layout (E47: a picture handed to another stage has one layout).
torch::Tensor unit_to_bytes(const torch::Tensor& unit);
// [-1,1] float -> uint8: clamped to [-1,1], then x127.5 and rounded as unit_to_bytes. Same device,
// NCHW-contiguous as unit_to_bytes.
torch::Tensor signed_to_bytes(const torch::Tensor& pm1);
// [-1,1] -> [0,1] float32 on `device`, clamped, in `format`.
torch::Tensor signed_to_unit(const torch::Tensor& pm1, torch::Device device, c10::MemoryFormat format);
// A host uint8 HWC picture -> [1,3,H,W] in [0,1] as `dtype` on `device` (meta in a plan's trace), in `format`.
torch::Tensor host_rgb_to_unit(const torch::Tensor& host, torch::Device device, c10::ScalarType dtype,
                               c10::MemoryFormat format);
// A [1,3,H,W] uint8 picture on any device -> the host picture (row-major HWC).
GeneratedImage pack_rgb_bytes(const torch::Tensor& bytes);

}  // namespace foxburrow
