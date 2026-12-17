#include "foxburrow/ltx_tae.hpp"

#include "foxburrow/cuda_arena.hpp"   // LifetimeScope -- weights are not Transient

#include "foxburrow/image_io.hpp"
#include "foxburrow/plan_access.hpp"
#include "foxburrow/png_writer.hpp"

#include <c10/cuda/CUDAGuard.h>
#include <spdlog/spdlog.h>

#include <cstdlib>
#include <fstream>
#include <filesystem>

namespace foxburrow {

namespace {
// Every 3x3 in TAEHV is padding=1; the stride-2 ones drop bias. Kept as one
// helper so the checkpoint's uniform conv shape is expressed once.
nn::Conv2d conv3(int64_t in_c, int64_t out_c, int64_t stride = 1, bool bias = true) {
    // NOTE the signature: (in, out, kernel, stride, padding, dilation, groups,
    // with_bias). `bias` is the EIGHTH argument — passing it sixth silently sets
    // DILATION instead and leaves the layer with an uninitialised bias, which the
    // loader then reports as a missing key rather than failing outright.
    return nn::Conv2d(in_c, out_c, /*kernel=*/3, stride, /*pad=*/1,
                      /*dilation=*/1, /*groups=*/1, bias);
}
}  // namespace

// --------------------------------------------------------------------------
LtxMemBlockImpl::LtxMemBlockImpl(int64_t n_in, int64_t n_out)
    : n_in_(n_in), n_out_(n_out) {
    // Sequential(conv(2n_in -> n_out), ReLU, conv, ReLU, conv). The ReLUs occupy
    // indices 1 and 3 so the checkpoint's conv.0 / conv.2 / conv.4 line up.
    conv = register_module("conv", torch::nn::Sequential(
        conv3(n_in * 2, n_out),
        torch::nn::ReLU(torch::nn::ReLUOptions(true)),
        conv3(n_out, n_out),
        torch::nn::ReLU(torch::nn::ReLUOptions(true)),
        conv3(n_out, n_out)));
    if (n_in != n_out)
        skip = register_module("skip", nn::Conv2d(n_in, n_out, 1, 1, 0, 1, 1, /*with_bias=*/false));
}

torch::Tensor LtxMemBlockImpl::forward(const torch::Tensor& x, const torch::Tensor& past) {
    auto h = conv->forward(torch::cat({x, past}, /*dim=*/1));
    auto s = skip ? skip->forward(x) : x;
    return torch::relu(h + s);
}

// --------------------------------------------------------------------------
LtxTPoolImpl::LtxTPoolImpl(int64_t n_f, int64_t stride) : stride_(stride) {
    conv = register_module("conv", nn::Conv2d(n_f * stride, n_f, 1, 1, 0, 1, 1, /*with_bias=*/false));
}

torch::Tensor LtxTPoolImpl::forward(const torch::Tensor& x) {
    // [(B T) C H W] -> [(B T/s) (s C) H W]: `stride` frames become channels.
    const int64_t C = x.size(1), H = x.size(2), W = x.size(3);
    return conv->forward(x.reshape({-1, stride_ * C, H, W}));
}

// --------------------------------------------------------------------------
LtxTGrowImpl::LtxTGrowImpl(int64_t n_f, int64_t stride) : stride_(stride) {
    conv = register_module("conv", nn::Conv2d(n_f, n_f * stride, 1, 1, 0, 1, 1, /*with_bias=*/false));
}

torch::Tensor LtxTGrowImpl::forward(const torch::Tensor& x) {
    // Widen by `stride`, then let the extra channels become extra frames.
    auto y = conv->forward(x);
    const int64_t C = x.size(1), H = y.size(2), W = y.size(3);
    return y.reshape({-1, C, H, W});
}

// --------------------------------------------------------------------------
LtxTinyAEImpl::LtxTinyAEImpl() {
    const int64_t img_c = 3 * kPatch * kPatch;    // 48 after pixel_unshuffle(4)
    const int64_t L     = kLatentChannels;

    // Encoder: conv, ReLU, then three (TPool, stride-2 conv, 3x MemBlock) stages,
    // then the projection to latent. Indices 0..17 exactly as in the checkpoint.
    encoder = register_module("encoder", torch::nn::ModuleList());
    encoder->push_back(conv3(img_c, 64));                                  // 0
    encoder->push_back(torch::nn::ReLU(torch::nn::ReLUOptions(true)));     // 1
    for (int stage = 0; stage < 3; ++stage) {
        encoder->push_back(LtxTPool(64, 2));                               // 2, 7, 12
        encoder->push_back(conv3(64, 64, /*stride=*/2, /*bias=*/false));   // 3, 8, 13
        for (int r = 0; r < 3; ++r)
            encoder->push_back(LtxMemBlock(64, 64));                       // 4..6, 9..11, 14..16
    }
    encoder->push_back(conv3(64, L));                                      // 17

    // Decoder mirrors it: Clamp (no params, an Identity placeholder here so the
    // indices match), conv, ReLU, then three (3x MemBlock, Upsample, TGrow, conv)
    // stages, then ReLU and the projection back to 48 channels.
    const int64_t n_f[4] = {256, 128, 64, 64};
    decoder = register_module("decoder", torch::nn::ModuleList());
    decoder->push_back(torch::nn::Identity());                             // 0 Clamp
    decoder->push_back(conv3(L, n_f[0]));                                  // 1
    decoder->push_back(torch::nn::ReLU(torch::nn::ReLUOptions(true)));     // 2
    for (int stage = 0; stage < 3; ++stage) {
        for (int r = 0; r < 3; ++r)
            decoder->push_back(LtxMemBlock(n_f[stage], n_f[stage]));       // 3..5, 9..11, 15..17
        decoder->push_back(torch::nn::Identity());                         // 6, 12, 18 Upsample
        decoder->push_back(LtxTGrow(n_f[stage], 2));                       // 7, 13, 19
        decoder->push_back(conv3(n_f[stage], n_f[stage + 1], 1, /*bias=*/false)); // 8, 14, 20
    }
    decoder->push_back(torch::nn::ReLU(torch::nn::ReLUOptions(true)));     // 21
    decoder->push_back(conv3(n_f[3], img_c));                              // 22
}

// --------------------------------------------------------------------------
// Walk a stack in the PARALLEL formulation: every frame is resident and a
// MemBlock's "previous frame" is the same tensor shifted one along T, zero at
// t=0. The streaming formulation in taehv.py computes the same thing one frame at
// a time; this trades memory for not having to carry per-block state.
torch::Tensor LtxTinyAEImpl::run_stack(torch::nn::ModuleList& stack, torch::Tensor x,
                                       int64_t B, bool decode_side) {
    int64_t idx = 0;
    for (const auto& m : *stack) {
        if (auto mb = std::dynamic_pointer_cast<LtxMemBlockImpl>(m)) {
            const int64_t BT = x.size(0), C = x.size(1), H = x.size(2), W = x.size(3);
            const int64_t T  = BT / B;
            auto v    = x.view({B, T, C, H, W});
            // Shift by one along T, zero-filled at the front.
            auto zero = torch::zeros({B, 1, C, H, W}, x.options());
            auto mem  = torch::cat({zero, v.narrow(1, 0, T - 1)}, /*dim=*/1)
                            .reshape({BT, C, H, W});
            x = mb->forward(x, mem);
        } else if (auto tp = std::dynamic_pointer_cast<LtxTPoolImpl>(m)) {
            x = tp->forward(x);
        } else if (auto tg = std::dynamic_pointer_cast<LtxTGrowImpl>(m)) {
            x = tg->forward(x);
        } else if (std::dynamic_pointer_cast<torch::nn::ReLUImpl>(m)) {
            x = torch::relu(x);
        } else if (auto cv = std::dynamic_pointer_cast<nn::Conv2dImpl>(m)) {
            x = cv->forward(x);
        } else {
            // Identity placeholders: index 0 of the decoder is Clamp, and the
            // decoder's 6/12/18 are 2x nearest Upsample. Both are parameter-free,
            // so they are placeholders in the module list and applied here by
            // position rather than by type.
            if (decode_side && idx == 0) {
                x = torch::tanh(x / 3.0) * 3.0;                    // Clamp
            } else if (decode_side) {
                x = fb::interpolate(x, {fb::dim(x, 2) * 2, fb::dim(x, 3) * 2}, "nearest");
            }
        }
        ++idx;
    }
    return x;
}

torch::Tensor LtxTinyAEImpl::encode(const torch::Tensor& x) {
    torch::NoGradGuard ng;
    TORCH_CHECK(x.dim() == 5, "LtxTinyAE::encode expects [B,T,3,H,W]; got dim=", x.dim());
    const int64_t B = x.size(0), T = x.size(1);
    // Pad T up to a multiple of the temporal fold by REPEATING the last frame,
    // exactly as taehv.encode does. Zero-padding here would encode a hard cut to
    // black into the final latent frame.
    auto xin = x;
    if (T % kTemporalScale != 0) {
        const int64_t pad = kTemporalScale - (T % kTemporalScale);
        xin = torch::cat({xin, xin.narrow(1, T - 1, 1).repeat({1, pad, 1, 1, 1})}, 1);
    }
    const int64_t Tp = xin.size(1);
    auto y = xin.reshape({B * Tp, xin.size(2), xin.size(3), xin.size(4)});
    y = at::pixel_unshuffle(y, kPatch);                      // 3 -> 48 channels
    y = run_stack(encoder, y, B, /*decode_side=*/false);
    return y.view({B, y.size(0) / B, y.size(1), y.size(2), y.size(3)});
}

torch::Tensor LtxTinyAEImpl::decode(const torch::Tensor& z) {
    torch::NoGradGuard ng;
    TORCH_CHECK(z.dim() == 5, "LtxTinyAE::decode expects [B,T,128,h,w]; got dim=", z.dim());
    const int64_t B = z.size(0), T = z.size(1);
    auto y = z.reshape({B * T, z.size(2), z.size(3), z.size(4)});
    y = run_stack(decoder, y, B, /*decode_side=*/true);
    y = at::pixel_shuffle(y, kPatch);                        // 48 -> 3 channels
    auto out = y.view({B, y.size(0) / B, y.size(1), y.size(2), y.size(3)});

    // TRIM the temporal warm-up. The decoder emits t_upscale * T frames, but the
    // leading (t_upscale - 1) are produced while the MemBlock memory is still
    // zero-initialised and are discarded — taehv.decode returns
    // x[:, frames_to_trim:]. They are not merely lower quality, they are not part
    // of the clip: N latent frames correspond to 8N-7 pixel frames, mirroring the
    // causal "first frame is special" structure these video AEs use.
    const int64_t trim = kTemporalScale - 1;
    TORCH_CHECK(out.size(1) > trim, "LtxTinyAE::decode needs > ", trim,
                " output frames to trim; got ", out.size(1));
    return out.narrow(1, trim, out.size(1) - trim);
}

void LtxTinyAEImpl::load(SafetensorsFile& f, torch::Device device, c10::ScalarType dtype) {
    // WEIGHTS, not Transient (section 0.1). Covers BOTH allocating steps below:
    // the .to(device, dtype) materialisation and the state-dict copy. Small
    // compared to the full VAE, but the rule is about WHERE an allocation comes
    // from, not how big it is -- a Transient-tagged weight is one that can be
    // reset out from under its module at the next stage boundary.
    fb::LifetimeScope _fb_weights(fb::Lifetime::Weights);
    this->to(device, dtype);
    auto stats = load_state_dict_with_prefix(*this, f, /*prefix=*/"", device, dtype);
    spdlog::info("[ltx-tae] loaded {} params, {} buffers ({} missing, {} unused)",
                 stats.params_loaded, stats.buffers_loaded,
                 stats.missing.size(), stats.unused.size());
    for (const auto& m : stats.missing) spdlog::warn("[ltx-tae] missing: {}", m);
    for (const auto& u : stats.unused)  spdlog::warn("[ltx-tae] unused: {}", u);
}


}  // namespace foxburrow
