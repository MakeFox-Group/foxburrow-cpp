#include "foxburrow/wan_pipeline.hpp"

#include <spdlog/spdlog.h>

#include <cmath>

namespace foxburrow {

// ---------------------------------------------------------------------------
// Latent statistics (comfy/latent_formats.py class Wan22, scale_factor 1.0).
// Verified bit-identical to the official repo's wan/modules/vae2_2.py.
// ---------------------------------------------------------------------------

const std::vector<float>& wan22_latents_mean() {
    static const std::vector<float> m = {
        -0.2289f, -0.0052f, -0.1323f, -0.2339f, -0.2799f,  0.0174f,  0.1838f,  0.1557f,
        -0.1382f,  0.0542f,  0.2813f,  0.0891f,  0.1570f, -0.0098f,  0.0375f, -0.1825f,
        -0.2246f, -0.1207f, -0.0698f,  0.5109f,  0.2665f, -0.2108f, -0.2158f,  0.2502f,
        -0.2055f, -0.0322f,  0.1109f,  0.1567f, -0.0729f,  0.0899f, -0.2799f, -0.1230f,
        -0.0313f, -0.1649f,  0.0117f,  0.0723f, -0.2839f, -0.2083f, -0.0520f,  0.3748f,
         0.0152f,  0.1957f,  0.1433f, -0.2944f,  0.3573f, -0.0548f, -0.1681f, -0.0667f};
    return m;
}

const std::vector<float>& wan22_latents_std() {
    static const std::vector<float> s = {
        0.4765f, 1.0364f, 0.4514f, 1.1677f, 0.5313f, 0.4990f, 0.4818f, 0.5013f,
        0.8158f, 1.0344f, 0.5894f, 1.0901f, 0.6885f, 0.6165f, 0.8454f, 0.4978f,
        0.5759f, 0.3523f, 0.7135f, 0.6804f, 0.5833f, 1.4146f, 0.8986f, 0.5659f,
        0.7069f, 0.5338f, 0.4889f, 0.4917f, 0.4069f, 0.4999f, 0.6866f, 0.4093f,
        0.5709f, 0.6065f, 0.6415f, 0.4944f, 0.5726f, 1.2042f, 0.5458f, 1.6887f,
        0.3971f, 1.0600f, 0.3943f, 0.5537f, 0.5444f, 0.4089f, 0.7468f, 0.7744f};
    return s;
}

namespace {
// [1, 48, 1, 1, 1] view of a constant vector, on the latent's device/dtype.
torch::Tensor stat_view(const std::vector<float>& v, const torch::Tensor& like) {
    auto t = torch::from_blob(const_cast<float*>(v.data()),
                              {1, static_cast<int64_t>(v.size()), 1, 1, 1},
                              torch::TensorOptions().dtype(torch::kFloat32)).clone();
    return t.to(like.device()).to(like.scalar_type());
}
}  // namespace

torch::Tensor wan_process_in(const torch::Tensor& raw) {
    return (raw - stat_view(wan22_latents_mean(), raw)) / stat_view(wan22_latents_std(), raw);
}

torch::Tensor wan_process_out(const torch::Tensor& norm) {
    return norm * stat_view(wan22_latents_std(), norm) + stat_view(wan22_latents_mean(), norm);
}

// ---------------------------------------------------------------------------
// Geometry
// ---------------------------------------------------------------------------

void wan_snap_geometry(int& width, int& height, int& frames) {
    const int w0 = width, h0 = height, f0 = frames;

    // VAE 16x spatial * 2x2 DiT patch = 32. This is stricter than SDXL's /8 and
    // stricter than the A14B's /16 — do not carry the SDXL habit over here.
    auto snap32 = [](int v) { return std::max(32, (v / 32) * 32); };
    width  = snap32(width);
    height = snap32(height);

    // 4x temporal compression with a causal first frame => T_latent = (F-1)/4 + 1,
    // so F must be 4n+1 or the last chunk is malformed.
    if (frames < 1) frames = 1;
    frames = ((frames - 1) / 4) * 4 + 1;

    if (w0 != width || h0 != height || f0 != frames) {
        spdlog::info("[wan] geometry snapped {}x{}x{}f -> {}x{}x{}f "
                     "(dims must be /32, frames 4n+1)",
                     w0, h0, f0, width, height, frames);
    }
}

// ---------------------------------------------------------------------------
// Sampling schedule
// ---------------------------------------------------------------------------

std::vector<double> wan_sigmas(int steps, double shift) {
    // ModelSamplingDiscreteFlow: sigma(t) = shift*t / (1 + (shift-1)*t), t in (0,1].
    // The "normal" scheduler walks timesteps linearly from 1000 down to
    // 1000*sigma_min and appends a terminal 0.
    auto snr_shift = [shift](double t) {
        return shift * t / (1.0 + (shift - 1.0) * t);
    };
    const double sigma_min = snr_shift(0.001);

    std::vector<double> sig;
    sig.reserve(static_cast<std::size_t>(steps) + 1);
    for (int i = 0; i < steps; ++i) {
        const double frac = static_cast<double>(i) / static_cast<double>(steps > 1 ? steps - 1 : 1);
        const double ts   = 1.0 + (sigma_min - 1.0) * frac;   // 1.0 -> sigma_min
        sig.push_back(snr_shift(ts));
    }
    sig.push_back(0.0);
    return sig;
}

torch::Tensor wan_frame_timesteps(const torch::Tensor& frame_mask, double sigma,
                                  torch::Device dev) {
    // ComfyUI (WAN22::process_timestep) averages the denoise mask over channel and
    // both spatial axes to get one timestep PER LATENT FRAME, then repeat_e inside
    // the DiT broadcasts it back across that frame's tokens. Conditioned frames have
    // mask 0 and therefore timestep 0, which is what tells the model to leave them
    // alone. The official repo instead builds a genuinely per-TOKEN vector via a
    // strided subsample; the two agree exactly whenever the mask is uniform within a
    // frame, which it is for image conditioning.
    auto m = frame_mask.to(dev).to(torch::kFloat32);
    return (m * static_cast<float>(sigma * 1000.0)).unsqueeze(0);   // [1, T]
}

}  // namespace foxburrow
