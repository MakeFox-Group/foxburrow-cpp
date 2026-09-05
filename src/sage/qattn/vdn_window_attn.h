#pragma once

// Block-sparse SageAttention2++ for the VDN windowed softmax. See
// qk_int_sv_f8_vdn_window_sm89.cuh for the key-set definition.

#include <torch/torch.h>
#include <cstdint>

struct VdnWindowParams {
  uint32_t video_start;       // first video row
  uint32_t tokens_per_frame;  // L
  uint32_t video_end;         // video_start + num_frames * L
  uint32_t num_frames;        // F
  uint32_t chunk;             // frames per chunk (K)
  uint32_t radius;            // chunks each side (R)
};

// tensor_layout 1 (HND): query/key [1,H,S,D] int8, value [1,H,D,padded] fp8, output [1,H,S,D]
// tensor_layout 0 (NHD): query/key [1,S,H,D] int8, value [1,D,H,padded] fp8, output [1,S,H,D]
// Scales [1,H,*] as produced by sage_attention.cu's quantisers in the same layout.
void qk_int8_sv_f8_vdn_window_attn(torch::Tensor query, torch::Tensor key, torch::Tensor value,
                                   torch::Tensor output, torch::Tensor query_scale,
                                   torch::Tensor key_scale, torch::Tensor value_scale,
                                   const VdnWindowParams& w, float sm_scale, int tensor_layout);
