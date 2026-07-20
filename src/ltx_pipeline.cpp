#include "foxburrow/ltx_pipeline.hpp"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <cmath>

namespace foxburrow {

int64_t ltx_latent_frames(int frames) {
    // F = 8N - 7  =>  N = (F + 7) / 8
    return std::max<int64_t>(1, (static_cast<int64_t>(frames) + 7) / 8);
}

void ltx_snap_geometry(int& width, int& height, int& frames) {
    const int w0 = width, h0 = height, f0 = frames;

    // /32: the TAE folds 4x by pixel-unshuffle and 8x more through three stride-2
    // stages. This is NOT the same rule as Wan's despite the same number.
    auto snap32 = [](int v) { return std::max(32, (v / 32) * 32); };
    width  = snap32(width);
    height = snap32(height);

    // Frames must land on 8N-7 — the decoder emits 8N and drops a 7-frame
    // temporal warm-up, so any other count cannot be produced exactly.
    if (frames < 1) frames = 1;
    const int64_t n = ltx_latent_frames(frames);
    frames = static_cast<int>(8 * n - 7);

    if (w0 != width || h0 != height || f0 != frames) {
        spdlog::info("[ltx] geometry snapped {}x{}x{}f -> {}x{}x{}f "
                     "(dims /32, frames 8N-7)", w0, h0, f0, width, height, frames);
    }
}

std::vector<double> ltx_sigmas(int steps, int64_t tokens,
                               double base_shift, double max_shift,
                               bool stretch, double terminal) {
    std::vector<double> s;
    s.reserve(static_cast<std::size_t>(steps) + 1);

    // The shift interpolates between a 1024-token and a 4096-token reference and
    // EXTRAPOLATES beyond them, so a 720p clip gets a genuinely different ladder
    // from a 480p one. Reusing one for the other is a quality change.
    const double x1 = 1024.0, x2 = 4096.0;
    const double mm = (max_shift - base_shift) / (x2 - x1);
    const double b  = base_shift - mm * x1;
    const double sigma_shift = static_cast<double>(tokens) * mm + b;
    const double es = std::exp(sigma_shift);

    for (int i = 0; i <= steps; ++i) {
        const double lin = 1.0 - static_cast<double>(i) / static_cast<double>(steps);
        // power == 1 in the reference, so the inner term is a plain (1/s - 1).
        s.push_back(lin != 0.0 ? es / (es + (1.0 / lin - 1.0)) : 0.0);
    }

    if (stretch) {
        // Rescale so the last NON-ZERO sigma lands exactly on `terminal`. Without
        // this the ladder stops short of the terminal and the final step does not
        // fully denoise.
        double last_one_minus = 0.0;
        for (double v : s) if (v != 0.0) last_one_minus = 1.0 - v;
        if (last_one_minus > 0.0) {
            const double scale = last_one_minus / (1.0 - terminal);
            for (double& v : s) if (v != 0.0) v = 1.0 - (1.0 - v) / scale;
        }
    }
    return s;
}

LtxTokens ltx_patchify(const torch::Tensor& latent) {
    TORCH_CHECK(latent.dim() == 5, "ltx_patchify expects [B,T,C,h,w]; got dim=", latent.dim());
    const int64_t B = latent.size(0), T = latent.size(1), C = latent.size(2),
                  h = latent.size(3), w = latent.size(4);

    // LTX's patch size is 1 in every axis — the 4x pixel patching already happened
    // inside the TAE — so this is a reshape, not a fold. Token order is
    // t-major, then h, then w, which is what the position grid below must match.
    auto tok = latent.permute({0, 1, 3, 4, 2}).reshape({B, T * h * w, C}).contiguous();

    auto opt = torch::TensorOptions().dtype(torch::kFloat32).device(latent.device());
    auto ti = torch::arange(T, opt).view({T, 1, 1}).expand({T, h, w}).reshape({-1});
    auto hi = torch::arange(h, opt).view({1, h, 1}).expand({T, h, w}).reshape({-1});
    auto wi = torch::arange(w, opt).view({1, 1, w}).expand({T, h, w}).reshape({-1});
    return {tok, torch::stack({ti, hi, wi}, 0)};
}

torch::Tensor ltx_unpatchify(const torch::Tensor& tokens, int64_t T, int64_t h, int64_t w) {
    TORCH_CHECK(tokens.dim() == 3, "ltx_unpatchify expects [B,L,C]");
    const int64_t B = tokens.size(0), C = tokens.size(2);
    TORCH_CHECK(tokens.size(1) == T * h * w,
                "ltx_unpatchify: token count ", tokens.size(1), " != T*h*w = ", T * h * w);
    return tokens.view({B, T, h, w, C}).permute({0, 1, 4, 2, 3}).contiguous();
}

}  // namespace foxburrow
