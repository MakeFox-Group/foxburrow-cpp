#pragma once

// foxburrow::WanVAE — the **Wan 2.2** 3D-causal video autoencoder.
//
// Reference (authoritative): comfy/ldm/wan/vae2_2.py, with the CausalConv3d /
// RMS_norm / AttentionBlock primitives from comfy/ldm/wan/vae.py. Config comes
// from comfy/sd.py's Wan-2.2 branch:
//
//   dim = 160, dec_dim = 256 (WanVAE default — sd.py does NOT override it),
//   z_dim = 48, dim_mult = [1, 2, 4, 4], num_res_blocks = 2, attn_scales = [],
//   temperal_downsample = [false, true, true], dropout = 0.0
//
// Compression: 16× spatial, 4× temporal, 48 latent channels.
//   • 2× spatial comes from the pixel-space patchify (2×2 → 12 channels),
//     8× more from the three stride-2 spatial `Resample`s.
//   • 4× temporal from the two `downsample3d` stages.
//   • frames:  T_pixel = 1 + 4*(T_latent - 1)   ⇔   T_latent = 1 + (T_pixel-1)/4
//
// Pipeline (encode):  img[B,3,T,H,W]
//   → patchify(2)          → [B,12,T,H/2,W/2]
//   → Encoder3d (chunked)  → [B,96,Tl,H/16,W/16]     (moments, z_dim*2)
//   → conv1 (1×1×1)        → [B,96,Tl,...]
//   → chunk → mu           → [B,48,Tl,H/16,W/16]     RAW latent (no norm)
//
// Pipeline (decode):  z[B,48,Tl,h,w]
//   → conv2 (1×1×1)        → [B,48,Tl,h,w]           (applied ONCE, not per frame)
//   → Decoder3d (per latent frame, feat-cached) → [B,12,T,h*8,w*8]
//   → unpatchify(2)        → [B,3,T,h*16,w*16]
//
// LATENT NORMALIZATION is the CALLER's job, exactly as in ComfyUI (the VAE
// returns/consumes raw latents; `LatentFormat.process_in/out` does the
// per-channel affine). The 48 constants live here as public statics:
//     to DiT space:   (raw - mean) / std        [Wan22 scale_factor == 1.0]
//     from DiT space:  z * std + mean
// See kLatentsMean / kLatentsStd and the process_in / process_out helpers.
//
// TEMPORAL FEATURE CACHE
// ----------------------
// Both encoder and decoder are run in temporal chunks and carry a flat
// `Wan22FeatCache` sized `count_conv3d(module)`. A mutable index counter walks
// that list **in execution order**, one slot per cached CausalConv3d call.
// (Residual-block `shortcut` convs are counted by count_conv3d but never
// consume a slot — the list is therefore slightly oversized, which is exactly
// what the reference does.) The cache PERSISTS across chunks; the counter is
// RESET at the top of every chunk.
//
// Weights are stored bf16/fp32 in the file. Unlike QwenImageVAE, load() HONOURS
// the requested dtype rather than forcing fp32: this VAE is only 4× temporal, so
// a decode holds an activation pyramid over T·H·W instead of H·W, and fp32
// doubles the peak that actually decides whether a clip fits on a 12 GiB card.
// bf16 is the recommendation (ComfyUI runs it at vae_dtype(), also not fp32).
// Keys are bare: conv1.*, conv2.*, encoder.*, decoder.*

#include "foxburrow/no_init_layers.hpp"
#include "foxburrow/safetensors.hpp"
#include "foxburrow/state_dict_loader.hpp"   // LoadStats

#include <torch/torch.h>

#include <array>
#include <cstdint>
#include <functional>
#include <vector>

namespace foxburrow {

// Number of trailing frames each CausalConv3d snapshots for the next chunk.
inline constexpr int64_t kWan22CacheT = 2;

// ---------------------------------------------------------------------------
// One slot of the flat temporal feature cache.
//
// The reference stores a Python list whose entries are one of:
//   None            → nothing cached yet          (Kind::Empty)
//   "Rep"           → upsample3d's first-call sentinel (Kind::Rep)
//   torch.Tensor    → the last ≤2 input frames    (Kind::Data)
// ---------------------------------------------------------------------------
struct Wan22FeatSlot {
    enum class Kind : std::uint8_t { Empty, Rep, Data };
    Kind          kind = Kind::Empty;
    torch::Tensor data;                       // valid iff kind == Data

    bool empty() const { return kind == Kind::Empty; }
};

using Wan22FeatCache = std::vector<Wan22FeatSlot>;

// ---------------------------------------------------------------------------
// Wan22CausalConv3d — Conv3d with **causal** temporal padding.
//
// The reference sets the conv's own temporal padding to 0 and front-pads the
// time axis with `2 * padding_t` frames: either zeros, or (when a cache is
// supplied) the tail frames of the previous chunk followed by however many
// zeros are still needed. Spatial padding stays on the conv.
//
// Fast path (mirrors ComfyUI's `autopad="causal_zero"`): when no cache is
// supplied and T == 1, the front zeros null all but the LAST temporal tap, so
// the op degenerates to a Conv2d on w[:, :, -1]. Materially cheaper and avoids
// a large padded transient.
// ---------------------------------------------------------------------------
struct Wan22CausalConv3dImpl : torch::nn::Cloneable<Wan22CausalConv3dImpl> {
    Wan22CausalConv3dImpl(int64_t in_ch, int64_t out_ch,
                          std::vector<int64_t> kernel,               // {kt,kh,kw}
                          std::vector<int64_t> stride  = {1, 1, 1},
                          std::vector<int64_t> padding = {0, 0, 0},  // {pt,ph,pw}
                          bool with_bias = true)
        : in_ch_(in_ch), out_ch_(out_ch),
          kernel_(std::move(kernel)), stride_(std::move(stride)),
          padding_(std::move(padding)), with_bias_(with_bias)
    {
        Wan22CausalConv3dImpl::reset();
    }
    void reset() override;

    // `cache_x` (optional) is the previous chunk's tail frames; it is consumed
    // as left temporal context and reduces the number of zero frames prepended.
    torch::Tensor forward(const torch::Tensor& x,
                          const torch::Tensor& cache_x = {});

    torch::Tensor weight;
    torch::Tensor bias;
    int64_t in_ch_, out_ch_;
    std::vector<int64_t> kernel_, stride_, padding_;
    bool with_bias_;
};
TORCH_MODULE(Wan22CausalConv3d);

// ---------------------------------------------------------------------------
// Wan22RMSNorm — channel-wise RMS norm:  F.normalize(x, dim=1) * sqrt(dim) * gamma
// gamma carries the checkpoint's broadcast shape:
//   images=false → [C,1,1,1] (5D activations),  images=true → [C,1,1] (4D).
// No bias in this checkpoint.
// ---------------------------------------------------------------------------
struct Wan22RMSNormImpl : torch::nn::Cloneable<Wan22RMSNormImpl> {
    Wan22RMSNormImpl(int64_t dim, bool images)
        : dim_(dim), images_(images) { Wan22RMSNormImpl::reset(); }
    void reset() override;
    torch::Tensor forward(const torch::Tensor& x);

    torch::Tensor gamma;
    int64_t dim_;
    bool    images_;
};
TORCH_MODULE(Wan22RMSNorm);

// ---------------------------------------------------------------------------
// Wan22ResidualBlock —
//   residual = Sequential(RMS, SiLU, CausalConv3, RMS, SiLU, Dropout, CausalConv3)
//   shortcut = CausalConv3d(k=1) when in != out, else Identity.
// The SiLU/Dropout are kept as index placeholders so the checkpoint keys land
// at residual.{0,2,3,6}. Both residual convs consume a feat-cache slot; the
// shortcut conv does NOT (the reference calls it uncached).
// ---------------------------------------------------------------------------
struct Wan22ResidualBlockImpl : torch::nn::Cloneable<Wan22ResidualBlockImpl> {
    Wan22ResidualBlockImpl(int64_t in_dim, int64_t out_dim)
        : in_dim_(in_dim), out_dim_(out_dim) { Wan22ResidualBlockImpl::reset(); }
    void reset() override;
    torch::Tensor forward(const torch::Tensor& x,
                          Wan22FeatCache* cache = nullptr,
                          int64_t* idx = nullptr);

    torch::nn::ModuleList residual{nullptr};
    Wan22CausalConv3d     shortcut{nullptr};   // null when in == out
    int64_t in_dim_, out_dim_;
};
TORCH_MODULE(Wan22ResidualBlock);

// ---------------------------------------------------------------------------
// Wan22AttentionBlock — single-head spatial self-attention, per frame.
//   norm(RMS images=true) → to_qkv(Conv2d 1×1) → SDPA → proj(Conv2d 1×1) + res
// Stateless w.r.t. the temporal cache (no CausalConv3d inside).
// ---------------------------------------------------------------------------
struct Wan22AttentionBlockImpl : torch::nn::Cloneable<Wan22AttentionBlockImpl> {
    explicit Wan22AttentionBlockImpl(int64_t dim)
        : dim_(dim) { Wan22AttentionBlockImpl::reset(); }
    void reset() override;
    torch::Tensor forward(const torch::Tensor& x);

    Wan22RMSNorm          norm{nullptr};
    foxburrow::nn::Conv2d to_qkv{nullptr};
    foxburrow::nn::Conv2d proj{nullptr};
    int64_t dim_;
};
TORCH_MODULE(Wan22AttentionBlock);

// ---------------------------------------------------------------------------
// Wan22Resample — resample = [placeholder(0), Conv2d(1)] (+ time_conv for the
// 3d modes). NOTE the Wan-2.2 divergence from Wan-2.1: the upsample Conv2d is
// dim→dim here (Wan-2.1 halved to dim//2).
//
//   Upsample2D : nearest-exact 2× → Conv2d(dim, dim, 3, pad 1)
//   Upsample3D : + time_conv CausalConv3d(dim, 2*dim, (3,1,1), pad (1,0,0))
//                The FIRST call on a fresh cache stores the "Rep" sentinel and
//                skips time_conv entirely (temporal size unchanged); later
//                calls run time_conv and interleave the 2×dim channels into 2×
//                the frames.
//   Downsample2D: ZeroPad2d((0,1,0,1)) → Conv2d(dim, dim, 3, stride 2)
//   Downsample3D: + time_conv CausalConv3d(dim, dim, (3,1,1), stride (2,1,1),
//                pad 0). The FIRST call caches x and performs NO conv.
// ---------------------------------------------------------------------------
enum class Wan22ResampleMode : int {
    Upsample2D   = 0,
    Upsample3D   = 1,
    Downsample2D = 2,
    Downsample3D = 3,
};

struct Wan22ResampleImpl : torch::nn::Cloneable<Wan22ResampleImpl> {
    Wan22ResampleImpl(int64_t dim, Wan22ResampleMode mode)
        : dim_(dim), mode_(mode) { Wan22ResampleImpl::reset(); }
    void reset() override;
    torch::Tensor forward(const torch::Tensor& x,
                          Wan22FeatCache* cache = nullptr,
                          int64_t* idx = nullptr);

    torch::nn::ModuleList resample{nullptr};    // [Identity placeholder, Conv2d]
    Wan22CausalConv3d     time_conv{nullptr};   // only for the 3d modes
    int64_t           dim_;
    Wan22ResampleMode mode_;
};
TORCH_MODULE(Wan22Resample);

// ---------------------------------------------------------------------------
// Wan22AvgDown3D — parameter-free average-pooling shortcut used by the
// encoder's Down_ResidualBlock. Front-pads T to a multiple of factor_t, folds
// (factor_t, factor_s, factor_s) into the channel axis, then averages groups of
// `group_size` channels down to out_channels.
// ---------------------------------------------------------------------------
struct Wan22AvgDown3DImpl : torch::nn::Cloneable<Wan22AvgDown3DImpl> {
    Wan22AvgDown3DImpl(int64_t in_channels, int64_t out_channels,
                       int64_t factor_t, int64_t factor_s = 1);
    void reset() override {}                   // no parameters
    torch::Tensor forward(const torch::Tensor& x);

    int64_t in_channels_, out_channels_, factor_t_, factor_s_, factor_, group_size_;
};
TORCH_MODULE(Wan22AvgDown3D);

// ---------------------------------------------------------------------------
// Wan22DupUp3D — parameter-free duplicating-upsample shortcut, the mirror of
// AvgDown3D. `first_chunk` drops the leading factor_t-1 frames (the decoder's
// very first latent frame expands to 1 pixel frame, not factor_t).
// ---------------------------------------------------------------------------
struct Wan22DupUp3DImpl : torch::nn::Cloneable<Wan22DupUp3DImpl> {
    Wan22DupUp3DImpl(int64_t in_channels, int64_t out_channels,
                     int64_t factor_t, int64_t factor_s = 1);
    void reset() override {}                   // no parameters
    torch::Tensor forward(const torch::Tensor& x, bool first_chunk = false);

    int64_t in_channels_, out_channels_, factor_t_, factor_s_, factor_, repeats_;
};
TORCH_MODULE(Wan22DupUp3D);

// ---------------------------------------------------------------------------
// Wan22DownResidualBlock — `mult` residual blocks (+ optional Resample) on the
// main path, plus a parameter-free AvgDown3D shortcut that is ADDED to it.
// Checkpoint keys nest as: encoder.downsamples.{i}.downsamples.{j}.*
// ---------------------------------------------------------------------------
struct Wan22DownResidualBlockImpl : torch::nn::Cloneable<Wan22DownResidualBlockImpl> {
    Wan22DownResidualBlockImpl(int64_t in_dim, int64_t out_dim, int64_t mult,
                               bool temperal_downsample, bool down_flag)
        : in_dim_(in_dim), out_dim_(out_dim), mult_(mult),
          temperal_downsample_(temperal_downsample), down_flag_(down_flag)
    { Wan22DownResidualBlockImpl::reset(); }
    void reset() override;
    torch::Tensor forward(const torch::Tensor& x,
                          Wan22FeatCache* cache = nullptr,
                          int64_t* idx = nullptr);

    Wan22AvgDown3D        avg_shortcut{nullptr};
    torch::nn::ModuleList downsamples{nullptr};
    int64_t in_dim_, out_dim_, mult_;
    bool    temperal_downsample_, down_flag_;
};
TORCH_MODULE(Wan22DownResidualBlock);

// ---------------------------------------------------------------------------
// Wan22UpResidualBlock — mirror of the above. The DupUp3D shortcut exists ONLY
// when up_flag (the last decoder level has no shortcut at all).
// Checkpoint keys nest as: decoder.upsamples.{i}.upsamples.{j}.*
// ---------------------------------------------------------------------------
struct Wan22UpResidualBlockImpl : torch::nn::Cloneable<Wan22UpResidualBlockImpl> {
    Wan22UpResidualBlockImpl(int64_t in_dim, int64_t out_dim, int64_t mult,
                             bool temperal_upsample, bool up_flag)
        : in_dim_(in_dim), out_dim_(out_dim), mult_(mult),
          temperal_upsample_(temperal_upsample), up_flag_(up_flag)
    { Wan22UpResidualBlockImpl::reset(); }
    void reset() override;
    torch::Tensor forward(const torch::Tensor& x,
                          Wan22FeatCache* cache = nullptr,
                          int64_t* idx = nullptr,
                          bool first_chunk = false);

    Wan22DupUp3D          avg_shortcut{nullptr};   // null when !up_flag_
    torch::nn::ModuleList upsamples{nullptr};
    int64_t in_dim_, out_dim_, mult_;
    bool    temperal_upsample_, up_flag_;
};
TORCH_MODULE(Wan22UpResidualBlock);

// ---------------------------------------------------------------------------
// Wan22Encoder3d — conv1 → downsamples → middle → head.
// Input is the PATCHIFIED image (12 channels), output is `z_dim` channels
// (= 2 * latent channels: the moments).
// ---------------------------------------------------------------------------
struct Wan22Encoder3dImpl : torch::nn::Cloneable<Wan22Encoder3dImpl> {
    Wan22Encoder3dImpl(int64_t dim, int64_t z_dim, std::vector<int64_t> dim_mult,
                       int64_t num_res_blocks, std::vector<bool> temperal_downsample)
        : dim_(dim), z_dim_(z_dim), dim_mult_(std::move(dim_mult)),
          num_res_blocks_(num_res_blocks),
          temperal_downsample_(std::move(temperal_downsample))
    { Wan22Encoder3dImpl::reset(); }
    void reset() override;
    torch::Tensor forward(const torch::Tensor& x,
                          Wan22FeatCache* cache = nullptr,
                          int64_t* idx = nullptr);

    Wan22CausalConv3d     conv1{nullptr};
    torch::nn::ModuleList downsamples{nullptr};
    torch::nn::ModuleList middle{nullptr};
    torch::nn::ModuleList head{nullptr};
    int64_t dim_, z_dim_;
    std::vector<int64_t> dim_mult_;
    int64_t num_res_blocks_;
    std::vector<bool> temperal_downsample_;
};
TORCH_MODULE(Wan22Encoder3d);

// ---------------------------------------------------------------------------
// Wan22Decoder3d — conv1 → middle → upsamples → head. Emits 12 channels (the
// patchified pixel space); the caller unpatchifies to 3.
// NOTE `dim` here is dec_dim (256), NOT the encoder's 160.
// ---------------------------------------------------------------------------
struct Wan22Decoder3dImpl : torch::nn::Cloneable<Wan22Decoder3dImpl> {
    Wan22Decoder3dImpl(int64_t dim, int64_t z_dim, std::vector<int64_t> dim_mult,
                       int64_t num_res_blocks, std::vector<bool> temperal_upsample)
        : dim_(dim), z_dim_(z_dim), dim_mult_(std::move(dim_mult)),
          num_res_blocks_(num_res_blocks),
          temperal_upsample_(std::move(temperal_upsample))
    { Wan22Decoder3dImpl::reset(); }
    void reset() override;
    torch::Tensor forward(const torch::Tensor& x,
                          Wan22FeatCache* cache = nullptr,
                          int64_t* idx = nullptr,
                          bool first_chunk = false);

    Wan22CausalConv3d     conv1{nullptr};
    torch::nn::ModuleList middle{nullptr};
    torch::nn::ModuleList upsamples{nullptr};
    torch::nn::ModuleList head{nullptr};
    int64_t dim_, z_dim_;
    std::vector<int64_t> dim_mult_;
    int64_t num_res_blocks_;
    std::vector<bool> temperal_upsample_;
};
TORCH_MODULE(Wan22Decoder3d);

// ---------------------------------------------------------------------------
// WanDecodeTiling — spatial tiling controls for WanVAE::decode_streaming.
//
// BOTH FIELDS ARE IN **LATENT** UNITS. The VAE is 16× spatial, so
// tile_latent = 32 is a 512-PIXEL tile and overlap_latent = 8 is a 128-PIXEL
// feather. Do not pass pixels here.
//
// (Namespace scope rather than nested in WanVAEImpl only because a nested class
// with default member initializers cannot be used as a default argument of its
// own enclosing class. WanVAEImpl::DecodeTiling is an alias for it.)
// ---------------------------------------------------------------------------
struct WanDecodeTiling {
    // -1 = auto (pick from free VRAM vs the predicted decode cost)
    //  0 = off  (single full-frame tile; bit-identical to the untiled path)
    // >0 = forced tile edge, in latent samples.
    int64_t tile_latent    = -1;
    // -1 = auto (a quarter of the tile, clamped to [8,16] latent samples)
    // >=0 = forced overlap, in latent samples. Must be < tile_latent.
    int64_t overlap_latent = -1;
};

// ---------------------------------------------------------------------------
// WanVAE — top level. encoder + conv1(1×1×1 on moments) + conv2(1×1×1 pre-decode)
// + decoder, plus the patchify/unpatchify and the temporal chunk drivers.
// ---------------------------------------------------------------------------
struct WanVAEImpl : torch::nn::Cloneable<WanVAEImpl> {
    // Wan 2.2 defaults, straight out of comfy/sd.py.
    WanVAEImpl(int64_t dim = 160, int64_t dec_dim = 256, int64_t z_dim = 48,
               std::vector<int64_t> dim_mult = {1, 2, 4, 4},
               int64_t num_res_blocks = 2,
               std::vector<bool> temperal_downsample = {false, true, true});
    void reset() override {}   // built in the ctor body

    // img[B,3,T,H,W] in [-1,1] → RAW latent mean [B,48,1+(T-1)/4,H/16,W/16].
    // Accepts a 4D [B,3,H,W] still, treated as T=1. The caller applies
    // process_in() to move into DiT space.
    torch::Tensor encode(const torch::Tensor& x);

    // RAW latent [B,48,Tl,h,w] → img[B,3,1+4*(Tl-1),h*16,w*16] in ~[-1,1].
    // The caller applies process_out() BEFORE calling this.
    //
    // Materialises the ENTIRE clip in VRAM. Prefer decode_streaming below for
    // anything longer than a probe; see the note on the definition.
    torch::Tensor decode(const torch::Tensor& z);

    // Streaming decode: invokes `sink` once per latent frame with that chunk
    // already unpatchified to pixels, [B,3,t,h*16,w*16], plus its latent index.
    //
    // This is the form the video path uses. The decoder is inherently causal and
    // sequential — it already walks one latent frame at a time carrying a feature
    // cache — so handing each chunk out as it is produced costs nothing and turns
    // the peak from "whole clip + activations" into "one chunk + activations".
    // That is the difference between fitting and not fitting on a 12 GiB card:
    // decoding just 3 latent frames at 640^2 was measured at 15.1 of 15.5 GiB.
    //
    // The sink must not retain the tensor beyond the call unless it copies it;
    // dropping the reference is what lets the allocator reuse the block for the
    // next chunk. Frame counts differ per chunk: the first yields 1 pixel frame
    // (the causal frame), each subsequent one yields 4.
    using DecodeSink = std::function<void(torch::Tensor pixels, int64_t latent_index)>;

    // ---- SPATIAL TILING ---------------------------------------------------
    // Orthogonal to the temporal chunking above: the latent is additionally cut
    // into overlapping h/w tiles, each tile carries its OWN Wan22FeatCache (the
    // temporal cache is a per-spatial-region thing — sharing one across tiles
    // corrupts the picture), and the tiles are feathered back together in pixel
    // space before the sink ever sees them. The sink contract is unchanged: it
    // still gets one full-frame [B,3,t,h*16,w*16] chunk per latent index, in
    // order. It just gets them all at the END of the decode rather than as each
    // is produced, because the tiled path walks tiles on the outside and time on
    // the inside (see the definition for why that ordering is forced).
    //
    // BOTH FIELDS ARE IN **LATENT** UNITS. The VAE is 16× spatial, so
    // tile_latent = 32 is a 512-PIXEL tile and overlap_latent = 8 is a
    // 128-PIXEL feather. Do not pass pixels here. See WanDecodeTiling above.
    using DecodeTiling = WanDecodeTiling;

    void decode_streaming(const torch::Tensor& z, const DecodeSink& sink,
                          DecodeTiling tiling = {});

    // Predicted PEAK VRAM (bytes, on top of whatever is already resident) for a
    // decode of an `lh`×`lw`×`latent_frames` latent with the given tiling. Two
    // terms, both fitted to measured decodes — see the definition:
    //   • the decoder working set (feature cache + activation pyramid), which
    //     scales with the LARGEST single tile area, and
    //   • when tiling, the full-clip blend accumulator, which scales with the
    //     whole FRAME area times the clip length and is completely insensitive
    //     to tile size. On a long clip that term, not the tiles, is what binds.
    static std::size_t predict_decode_bytes(int64_t lh, int64_t lw,
                                            int64_t latent_frames,
                                            int64_t tile_latent,
                                            int64_t overlap_latent,
                                            c10::ScalarType dtype);

    // The SMALLEST VRAM this decode can possibly need, over the untiled path
    // and every rung of the tile ladder. This — not the untiled figure — is what
    // an admission gate must ask for: the question there is "can this stage ever
    // run on this card", and choose_tiling() adapts at run time. See the
    // definition for the measured case this fixes.
    static std::size_t predict_decode_floor_bytes(int64_t lh, int64_t lw,
                                                  int64_t latent_frames,
                                                  c10::ScalarType dtype);

    // Pick a tiling that is predicted to fit in the free VRAM of `device`.
    // Returns {0,0} when the untiled decode already fits — small clips take the
    // fast path without the caller ever thinking about it. This PREDICTS; it
    // never generates-and-catches an OOM.
    // `reserve_bytes` is VRAM the CALLER will hold while the decode runs (the
    // accumulating clip, typically), subtracted from the budget before sizing.
    // Pass it rather than letting the budget carry a blanket haircut for it: the
    // caller knows the real number and already reserves it, so a haircut here
    // charges for it twice and buys extra tiles nobody needed.
    static DecodeTiling choose_tiling(int64_t lh, int64_t lw,
                                      int64_t latent_frames,
                                      torch::Device device,
                                      c10::ScalarType dtype,
                                      std::size_t reserve_bytes = 0);

    // Bare-key state dict (conv1.*, conv2.*, encoder.*, decoder.*). Unlike
    // QwenImageVAE this HONOURS `dtype`; bf16 is recommended and fp32 doubles a
    // peak that is already the binding VRAM constraint. See the definition.
    LoadStats load(SafetensorsFile& weights, torch::Device device,
                   c10::ScalarType dtype = torch::kFloat32);

    // ---- 48-channel latent statistics (comfy/latent_formats.py, class Wan22).
    // Wan22::scale_factor is 1.0, so the affine is a plain (x-mean)/std.
    static const std::array<float, 48> kLatentsMean;
    static const std::array<float, 48> kLatentsStd;
    static constexpr float             kScaleFactor = 1.0f;

    // Raw VAE latent → DiT latent:  (x - mean) / std
    static torch::Tensor process_in(const torch::Tensor& latent);
    // DiT latent → raw VAE latent:  x * std + mean
    static torch::Tensor process_out(const torch::Tensor& latent);

    // Pixel-space 2×2 patch fold/unfold used by encode()/decode().
    // Channel index is  c*4 + r*2 + q  with q over HEIGHT and r over WIDTH.
    static torch::Tensor patchify(const torch::Tensor& x, int64_t patch_size = 2);
    static torch::Tensor unpatchify(const torch::Tensor& x, int64_t patch_size = 2);

    Wan22Encoder3d    encoder{nullptr};
    Wan22CausalConv3d conv1{nullptr};   // 2*z_dim → 2*z_dim, k=1
    Wan22CausalConv3d conv2{nullptr};   // z_dim   → z_dim,   k=1
    Wan22Decoder3d    decoder{nullptr};
    int64_t z_dim_;
};
TORCH_MODULE(WanVAE);

// Count every Wan22CausalConv3d under `m` — the size of a feat-cache list.
std::size_t wan22_count_conv3d(const torch::nn::Module& m);

}  // namespace foxburrow
