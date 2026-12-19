#include "foxburrow/ascii_case.hpp"
#include "foxburrow/plan_access.hpp"
#include "foxburrow/sampler.hpp"

#include "foxburrow/progress.hpp"   // report_sampler_step: per-step progress + cancel poll
#include "foxburrow/weights.hpp"    // transfer_prepared_tensor: CPU-drawn noise onto the card

#include <spdlog/spdlog.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <stdexcept>
#include <string>

namespace foxburrow {

// NOTE: the former resolution_scaled_s_noise() ramp is REMOVED. ComfyUI's sample_er_sde /
// sample_euler_ancestral use a FIXED s_noise at every resolution (magnitude comes purely from the
// SDE math, not image area). The ramp's hardcoded 1024² native starved er_sde/euler-a at Anima's
// OWN native (1536²) — collapsing 1536² gens to flat, background-less output. The high-res speckle
// it was papering over is a foxburrow-only concern (FBCache/TaylorSeer, which ComfyUI lacks) and/or
// running the model far past its native area; damping s_noise (→ making the SDE deterministic) was a
// band-aid, not the fix. Match the reference: s_noise is passed through unchanged.

// ---------------------------------------------------------------------------
// DDPM schedule + sigma-to-timestep mapping (unchanged from before)
// ---------------------------------------------------------------------------

DDPMSchedule::DDPMSchedule() {
    auto sqrt_beta_start = std::sqrt(beta_start);
    auto sqrt_beta_end   = std::sqrt(beta_end);
    auto betas_sqrt = torch::linspace(sqrt_beta_start, sqrt_beta_end, num_timesteps,
                                      torch::TensorOptions().dtype(torch::kFloat32));
    auto betas = betas_sqrt * betas_sqrt;
    auto alphas = 1.0 - betas;
    auto alphas_cumprod = torch::cumprod(alphas, /*dim=*/0);
    sigmas = torch::sqrt((1.0 - alphas_cumprod) / alphas_cumprod);
    log_sigmas = torch::log(sigmas);
}

torch::Tensor DDPMSchedule::sigma_to_t(const torch::Tensor& sigma) const {
    auto log_sigma = torch::log(sigma);
    const auto& ls = log_sigmas;
    const int64_t N = fb::raw_size(ls, 0);   // (the schedule's table: a constant of the model)
    auto idx = torch::searchsorted(ls, log_sigma, /*out_int32=*/false, /*right=*/false);
    idx = idx.clamp(1, N - 1);
    auto i0 = idx - 1;
    auto x0 = ls.index_select(0, i0);
    auto x1 = ls.index_select(0, idx);
    auto w = (log_sigma - x0) / (x1 - x0).clamp_min(1e-12);
    auto t = (1.0 - w) * i0.to(torch::kFloat32) + w * idx.to(torch::kFloat32);
    return t;
}

torch::Tensor rescale_zero_terminal_snr_sigmas(const torch::Tensor& sigmas) {
    auto s = sigmas.to(torch::kFloat64);
    auto alphas_cumprod = 1.0 / (s * s + 1.0);
    auto alphas_bar_sqrt = torch::sqrt(alphas_cumprod);
    auto a0 = alphas_bar_sqrt[0].clone();
    auto aT = alphas_bar_sqrt[-1].clone();
    alphas_bar_sqrt = alphas_bar_sqrt - aT;
    alphas_bar_sqrt = alphas_bar_sqrt * (a0 / (a0 - aT));
    auto alphas_bar = alphas_bar_sqrt * alphas_bar_sqrt;
    alphas_bar.index_put_({-1}, 4.8973451890853435e-08);
    auto out = torch::sqrt((1.0 - alphas_bar) / alphas_bar);
    return out.to(sigmas.dtype());
}

// ---------------------------------------------------------------------------
// Scheduler enum / parsing / sigma builders
// ---------------------------------------------------------------------------

double flow_time_shift(double shift, double t) { return shift * t / (1.0 + (shift - 1.0) * t); }

std::vector<double> flow_sgm_uniform_sigmas(int steps, double shift) {
    const double t_start = 1.0;
    const double t_end   = flow_time_shift(shift, 0.001);
    std::vector<double> sig;
    sig.reserve(static_cast<std::size_t>(std::max(steps, 0)) + 1);
    for (int i = 0; i < steps; ++i)
        sig.push_back(flow_time_shift(shift, t_start + (t_end - t_start) * static_cast<double>(i) / steps));
    sig.push_back(0.0);
    return sig;
}

// Normalize a user-supplied sampler name: lowercase, strip {-, _, ' '}, and FOLD
// '+' → 'p'. Folds a few synonyms.
//
// '+' is folded to 'p', NOT stripped. In the A1111 display spelling the "++" of
// "DPM++ 2M" IS the "pp" of the canonical "dpmpp_2m" — so "dpm++2m" must normalize
// to "dpmpp2m" (stripping would give the wrong key "dpm2m", matching nothing).
// No canonical name contains '+', so the fold collides with nothing. The one
// folding both parsers use (whitespace is dropped as space is) (parse_sampler, parse_scheduler), at the intake.
static std::string normalize_sampler_key(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        if (c == ' ' || c == '\t' || c == '-' || c == '_') continue;
        if (c == '+') { out.push_back('p'); continue; }
        out.push_back(ascii_lower(c));
    }
    return out;
}

const char* to_string(SigmaScheduler s) {
    switch (s) {
        case SigmaScheduler::Normal:     return "normal";
        case SigmaScheduler::Karras:     return "karras";
        case SigmaScheduler::Beta:       return "beta";
        case SigmaScheduler::Beta57:     return "beta57";
        case SigmaScheduler::Simple:     return "simple";
        case SigmaScheduler::SgmUniform: return "sgm_uniform";
        case SigmaScheduler::Ltxv:       return "ltxv";
        case SigmaScheduler::Manual:     return "manual";
    }
    return "?";
}

std::optional<SigmaScheduler> parse_scheduler(const std::string& s) {
    // (the sampler key's folding: case, spaces, '-' and '_' -- "SGM Uniform" is "sgm_uniform")
    const auto k = normalize_sampler_key(s);
    if (k == "normal" || k == "default" || k == "linear" || k == "linspace") return SigmaScheduler::Normal;
    if (k == "karras")                                                       return SigmaScheduler::Karras;
    if (k == "beta")                                                         return SigmaScheduler::Beta;
    if (k == "beta57")                                                       return SigmaScheduler::Beta57;
    if (k == "simple")                                                       return SigmaScheduler::Simple;
    if (k == "sgmuniform")                                                   return SigmaScheduler::SgmUniform;
    if (k == "ltxv" || k == "ltxvscheduler")                                 return SigmaScheduler::Ltxv;
    if (k == "manual")                                                       return SigmaScheduler::Manual;
    return std::nullopt;
}

torch::Tensor karras_sigmas(int steps, double sigma_min, double sigma_max,
                            double rho, torch::Device device)
{
    if (steps < 1) throw std::invalid_argument("karras_sigmas: steps must be >= 1");
    auto ramp = torch::linspace(0.0, 1.0, steps,
                                torch::TensorOptions().dtype(torch::kFloat32).device(device));
    auto min_inv = std::pow(sigma_min, 1.0 / rho);
    auto max_inv = std::pow(sigma_max, 1.0 / rho);
    auto sigmas = (max_inv + ramp * (min_inv - max_inv)).pow(rho);
    auto zero = torch::zeros({1}, sigmas.options());
    return torch::cat({sigmas, zero}, 0);
}

torch::Tensor linspace_sigmas(int steps, const DDPMSchedule& ddpm,
                              torch::Device device)
{
    if (steps < 1) throw std::invalid_argument("linspace_sigmas: steps must be >= 1");
    const int N = static_cast<int>(fb::raw_size(ddpm.sigmas, 0));
    // timesteps decreasing from N-1 down to 0, in `steps` evenly-spaced steps.
    auto ts = torch::linspace(static_cast<double>(N - 1), 0.0, steps,
                              torch::TensorOptions().dtype(torch::kFloat64));
    // The timesteps are FRACTIONAL, so interpolate LOG-linearly between the two
    // bracketing DDPM indices — do NOT snap to the nearest one. Rounding cost up to
    // half a timestep of log-sigma accuracy for any step count that doesn't divide
    // num_timesteps, i.e. every real 20/25/30-step request. This mirrors k-diffusion's
    // CompVisDenoiser.t_to_sigma and ComfyUI's ModelSamplingDiscrete.sigma(), and is the
    // exact inverse of sigma_to_t() above, which already log-interpolates.
    //
    // Interpolate over the STORED log_sigmas (not a freshly-computed log of sigmas) so
    // the zSNR-rescaled schedule stays consistent — pipeline.cpp refreshes both buffers
    // together when it rescales. Both endpoints are finite (zSNR clamps the terminal
    // alphas_bar to 4.9e-08 rather than 0), so no inf/NaN can enter the blend.
    const auto low_f = torch::floor(ts);
    const auto w     = ts - low_f;                                  // frac in [0,1)
    const auto low   = low_f.to(torch::kLong).clamp(0, N - 1);
    const auto high  = torch::ceil(ts).to(torch::kLong).clamp(0, N - 1);
    const auto ls    = ddpm.log_sigmas.to(torch::kFloat64);
    auto sigs = torch::exp((1.0 - w) * ls.index_select(0, low)
                           + w * ls.index_select(0, high)).to(torch::kFloat32);
    if (device != torch::kCPU) sigs = sigs.to(device);
    auto zero = torch::zeros({1}, sigs.options());
    return torch::cat({sigs, zero}, 0);
}

torch::Tensor build_sigmas(SigmaScheduler sched, int steps,
                           const DDPMSchedule& ddpm, torch::Device device)
{
    // (the DDPM schedules: a flow family's ladders are its own, and SDXL's request rule admits only these two)
    if (sched != SigmaScheduler::Normal && sched != SigmaScheduler::Karras)
        throw std::logic_error(std::string("build_sigmas: '") + to_string(sched) + "' is not a DDPM schedule");
    if (sched == SigmaScheduler::Karras) {
        const double sigma_max = ddpm.sigmas[DDPMSchedule::num_timesteps - 1].item<double>();
        const double sigma_min = ddpm.sigmas[0].item<double>();
        return karras_sigmas(steps, sigma_min, sigma_max, /*rho=*/7.0, device);
    }
    return linspace_sigmas(steps, ddpm, device);
}

torch::Tensor ddim_sigmas(int steps, const DDPMSchedule& ddpm,
                          torch::Device device)
{
    // Mirrors A1111/Forge's `get_timesteps` exactly
    // (modules/sd_samplers_timesteps.py::CompVisSampler.get_timesteps):
    //   list(range(0, 1000, 1000 // steps)) + 1, clipped to [0, 999]
    // For steps that don't divide 1000 evenly (e.g. 30 → c = 33 → 31
    // timesteps) this returns CEIL(num_ddpm / c) entries, matching A1111's
    // behaviour. We then REVERSE the list so the sigma trajectory is
    // decreasing (high noise → low noise) as the rest of foxburrow's
    // samplers expect, and look up VE sigmas at those DDPM indices from
    // the model's standard `sigmas` table.
    if (steps < 1) throw std::invalid_argument("ddim_sigmas: steps >= 1");
    const int N = DDPMSchedule::num_timesteps;     // 1000
    const int c = std::max(1, N / steps);
    std::vector<int64_t> ts;
    ts.reserve(N / c + 2);
    for (int v = 0; v < N; v += c) {
        int t = v + 1;
        if (t > N - 1) t = N - 1;                  // clip(..., 0, 999)
        ts.push_back(t);
    }
    std::reverse(ts.begin(), ts.end());
    auto idx  = torch::tensor(ts, torch::TensorOptions().dtype(torch::kLong));
    auto sigs = ddpm.sigmas.index_select(0, idx).to(torch::kFloat32);
    if (device != torch::kCPU) sigs = sigs.to(device);
    // NO trailing zero: A1111 loops `len(timesteps) - 1` times so the
    // last update lands on alpha_prev[1] = alphas_cumprod[1] (the second
    // DDPM index, sigma ≈ 0.029), not on alpha_cumprod[0].
    return sigs;
}

torch::Tensor build_sigmas_for_sampler(Sampler s, SigmaScheduler sched, int steps,
                                       const DDPMSchedule& ddpm, torch::Device device)
{
    // UniPC ignores the scheduler dropdown and uses its own schedule (as in
    // A1111/Forge, where UniPC isn't a k-diffusion sampler). In foxburrow's
    // VE/x0 sampler framework UniPC's high-order divided-difference solver is
    // numerically stable ONLY on a Karras (sigma^(1/rho)-uniform) schedule —
    // any uniform-in-timestep schedule (round()-snapped "normal" OR smooth
    // time_uniform) makes its corrector overshoot a few latent elements →
    // bright-speckle corruption. A1111 escapes this because it runs UniPC in
    // the model's native VP (alpha/sigma) space; matching that exactly is a
    // separate VP-space port. Karras gives clean, high-quality UniPC output.
    if (s == Sampler::DDIM) {
        // A1111/Forge DDIM ignores the scheduler dropdown — it always uses
        // its own `range(0, 1000, 1000//steps) + 1` uniform discretization
        // (see modules/sd_samplers_timesteps.py). Linspace / Karras here
        // would give a different trajectory and a different image.
        return ddim_sigmas(steps, ddpm, device);
    }
    if (s == Sampler::UniPC) {
        // UniPC ignores the scheduler dropdown and uses its own schedule (as in
        // A1111/Forge, where UniPC is not a k-diffusion sampler). The faithful
        // UniPC algorithm (bh1, order 3, lower_order_final, no x0 thresholding —
        // all A1111 defaults) is numerically sound, but on A1111's default
        // time_uniform schedule its multistep corrector does not resolve the
        // denoiser's occasional outlier x0 elements at 20 steps — they survive
        // as bright VAE speckles. (A1111's stock UniPC+Normal speckles the same
        // way; the clean A1111 UniPC results are UniPC+Karras.) Karras
        // concentrates steps at low sigma and resolves them. So: UniPC always
        // runs on Karras, matching the clean A1111 UniPC configuration.
        const double sigma_max = ddpm.sigmas[DDPMSchedule::num_timesteps - 1].item<double>();
        const double sigma_min = ddpm.sigmas[0].item<double>();
        return karras_sigmas(steps, sigma_min, sigma_max, /*rho=*/7.0, device);
    }
    return build_sigmas(sched, steps, ddpm, device);
}

// ---------------------------------------------------------------------------
// Sampler enum / parsing
// ---------------------------------------------------------------------------

const char* to_string(Sampler s) {
    switch (s) {
        case Sampler::EulerA:       return "euler_a";
        case Sampler::Euler:        return "euler";
        case Sampler::Heun:         return "heun";
        case Sampler::DPMPP_2M:     return "dpmpp_2m";
        case Sampler::DPMPP_2M_SDE: return "dpmpp_2m_sde";
        case Sampler::DPMPP_SDE:    return "dpmpp_sde";
        case Sampler::DPMPP_2S_A:   return "dpmpp_2s_a";
        case Sampler::UniPC:        return "unipc";
        case Sampler::DDIM:         return "ddim";
        case Sampler::ErSde:        return "er_sde";
        case Sampler::ResMultistep: return "res_multistep";
        case Sampler::Lcm:          return "lcm";
    }
    return "?";
}

std::optional<Sampler> parse_sampler(const std::string& s) {
    const auto k = normalize_sampler_key(s);
    if (k == "eulera" || k == "eulerancestral")                  return Sampler::EulerA;
    if (k == "euler")                                            return Sampler::Euler;
    if (k == "heun")                                             return Sampler::Heun;
    // normalize_sampler_key folds '+' → 'p', so the A1111 "dpm++…" spellings arrive
    // here already canonicalised ("dpm++2m" → "dpmpp2m"); no separate '+' branches.
    if (k == "dpmpp2m")                                          return Sampler::DPMPP_2M;
    if (k == "dpmpp2msde")                                       return Sampler::DPMPP_2M_SDE;
    if (k == "dpmppsde")                                         return Sampler::DPMPP_SDE;
    if (k == "dpmpp2sa" || k == "dpmpp2sancestral")              return Sampler::DPMPP_2S_A;
    if (k == "unipc")                                            return Sampler::UniPC;
    if (k == "ddim")                                             return Sampler::DDIM;
    if (k == "ersde")                                            return Sampler::ErSde;
    if (k == "resmultistep")                                     return Sampler::ResMultistep;
    if (k == "lcm")                                              return Sampler::Lcm;
    return std::nullopt;
}

const std::map<ModelFamily, std::vector<SamplerOption>>& sampler_menu() {
    static const std::map<ModelFamily, std::vector<SamplerOption>> kMenu = [] {
        std::map<ModelFamily, std::vector<SamplerOption>> m;
        // SDXL / SD1.5 — the k-diffusion menu. Canonical names round-trip
        // through parse_sampler / parse_scheduler; nn_seed marks the SDE combos
        // whose Brownian tree needs a non-negative seed.
        const std::vector<SamplerOption> sdxl = {
            {Sampler::EulerA,       std::nullopt,           "Euler a",             false},
            {Sampler::EulerA,       SigmaScheduler::Karras, "Euler a Karras",      false},
            {Sampler::Euler,        std::nullopt,           "Euler",               false},
            {Sampler::Heun,         std::nullopt,           "Heun",                false},
            {Sampler::DPMPP_2M,     SigmaScheduler::Karras, "DPM++ 2M Karras",     false},
            {Sampler::DPMPP_2M_SDE, SigmaScheduler::Karras, "DPM++ 2M SDE Karras", true},
            {Sampler::DPMPP_SDE,    SigmaScheduler::Karras, "DPM++ SDE Karras",    true},
            {Sampler::DPMPP_2S_A,   SigmaScheduler::Karras, "DPM++ 2S a Karras",   false},
            {Sampler::UniPC,        std::nullopt,           "UniPC",               false},
            {Sampler::DDIM,         std::nullopt,           "DDIM",                false},
        };
        m[ModelFamily::SDXL] = sdxl;
        m[ModelFamily::SD15] = sdxl;
        // Anima (flow-match DiT). Euler a and ER SDE use the rectified-flow
        // ancestral/SDE noise scaling (alpha = 1 - sigma) in the pipeline. Each
        // sampler is offered with three sigma schedules over the flow range: the
        // default (SGM-uniform, ""), beta57 (Beta(0.5,0.7), the model author's
        // recommended painterly curve) and karras (rho=7, ComfyUI's karras
        // scheduler on a flow model).
        const std::vector<SamplerOption> anima = {
            {Sampler::ErSde,    std::nullopt,           "ER SDE",            false},
            {Sampler::ErSde,    SigmaScheduler::Beta57, "ER SDE (beta57)",   false},
            {Sampler::ErSde,    SigmaScheduler::Karras, "ER SDE Karras",     false},
            {Sampler::Euler,    std::nullopt,           "Euler",             false},
            {Sampler::Euler,    SigmaScheduler::Beta57, "Euler (beta57)",    false},
            {Sampler::Euler,    SigmaScheduler::Karras, "Euler Karras",      false},
            {Sampler::EulerA,   std::nullopt,           "Euler a",           false},
            {Sampler::EulerA,   SigmaScheduler::Beta57, "Euler a (beta57)",  false},
            {Sampler::EulerA,   SigmaScheduler::Karras, "Euler a Karras",    false},
            {Sampler::DPMPP_2M, std::nullopt,           "DPM++ 2M",          false},
            {Sampler::DPMPP_2M, SigmaScheduler::Beta57, "DPM++ 2M (beta57)", false},
            {Sampler::DPMPP_2M, SigmaScheduler::Karras, "DPM++ 2M Karras",   false},
            // Heun (and any predictor-corrector / 2-eval-per-step sampler) is DISABLED for Anima:
            // it calls the model twice per step, which FBCache (a per-step block cache, default-on
            // for Anima) can't track — the mismatched predictor/corrector states diverge to a black
            // image. The multistep samplers above are all one-eval-per-step, so they're FBCache-safe.
            // {Sampler::Heun, std::nullopt, "Heun", false},
        };
        m[ModelFamily::Anima] = anima;
        // MOSS-Image: the release's Euler on its own schedule (shift 5 snapped to
        // the training grid) is the default; the other one-eval flow samplers run
        // on the same schedule. Euler a and ER SDE use the rectified-flow noise.
        // sgm_uniform (ComfyUI's, owner 2026-12-15) is advertised so a bot sends it only to a
        // burrow that runs it.
        m[ModelFamily::Moss] = {
            {Sampler::Euler,    std::nullopt,               "Euler",             false},
            {Sampler::Euler,    SigmaScheduler::SgmUniform, "Euler SGM Uniform", false},
            {Sampler::EulerA,   std::nullopt,               "Euler a",           false},
            {Sampler::DPMPP_2M, std::nullopt,               "DPM++ 2M",          false},
            {Sampler::ErSde,    std::nullopt,               "ER SDE",            false},
        };
        // Z-Image / Flux2 still run a fixed Euler (sampler choice not wired yet).
        const std::vector<SamplerOption> flow = {
            {Sampler::Euler, std::nullopt, "Euler", false},
        };
        m[ModelFamily::ZImage] = flow;
        m[ModelFamily::Flux2]  = flow;
        // MiniMax-H3. ComfyUI's official H3 templates and the NVFP4 release both
        // specify res_multistep, and the pipeline implements exactly that
        // integrator — but Euler is offered alongside it so the integrator can be
        // isolated when output quality is in question. Both are one eval per step,
        // so the choice costs nothing in time; see stage_dit_sample.
        // er_sde is what the reference workflow selects (KSamplerSelect
        // ['er_sde'] with BasicScheduler ['simple', 8]); euler and res_multistep
        // are kept because the LoRA's own release notes name them instead. The
        // sources genuinely disagree, so all three are offered.
        // er_sde is REMOVED: it is a single-tensor sampler and can only drive the
        // packed latent if audio is carried onto the video schedule. larryvrh's
        // turbo sampler steps each stream on its own clock instead, so there is
        // no single tensor for er_sde to integrate.
        // LCM is what step-distilled merges (10Eros-Max's 8-step turbo) are sampled
        // with. It drives the packed latent, which is exact here: the carried audio
        // is an ordinary flow latent on the video schedule (sigma*noise +
        // (1-sigma)*scale*x0, minimax_h3_dit.cpp), so re-noising it with unit noise
        // at the next video sigma is what LCM's CONST noise scaling does.
        m[ModelFamily::MinimaxH3]     = { {Sampler::Euler, std::nullopt, "Euler",                false},
                        {Sampler::Euler,        SigmaScheduler::Beta, "Euler (Beta)",         false},
                        {Sampler::ResMultistep, std::nullopt,         "RES Multistep",        false},
                        {Sampler::ResMultistep, SigmaScheduler::Beta, "RES Multistep (Beta)", false},
                        {Sampler::Lcm, std::nullopt, "LCM",                  false} };
        return m;
    }();
    return kMenu;
}

bool sampler_supported(ModelFamily family, Sampler sampler) {
    const auto& menu = sampler_menu();
    auto it = menu.find(family);
    if (it == menu.end()) return true;   // family not sampler-gated (legacy) → allow
    for (const auto& o : it->second)
        if (o.sampler == sampler) return true;
    return false;
}

// (sampler_is_stochastic REMOVED — declared and defined, zero call sites.)

// ---------------------------------------------------------------------------
// Helpers used by several samplers
// ---------------------------------------------------------------------------

namespace {

// Faithful port of k-diffusion's `get_ancestral_step`
// (k_diffusion/sampling.py:51-58). Returns (sigma_down, sigma_up).
inline std::pair<double, double>
get_ancestral_step(double sigma, double sigma_next, double eta) {
    // k-diffusion's `if not eta: return sigma_to, 0.` — eta == 0 ⇒ pure
    // deterministic, sigma_up == 0, sigma_down == sigma_next exactly (no
    // sqrt round-off).
    if (eta == 0.0) return {sigma_next, 0.0};
    if (sigma_next <= 0.0) return {0.0, 0.0};
    const double sf = sigma;
    const double st = sigma_next;
    const double up_sq = (st * st) * (sf * sf - st * st) / (sf * sf);
    double sigma_up = eta * std::sqrt(std::max(0.0, up_sq));
    // k-diffusion clamps sigma_up ≤ sigma_to (line 56) so the sigma_down sqrt
    // can't go imaginary at eta > 1. For eta ≤ 1 this is a no-op (the
    // unclamped value is already ≤ sigma_to by the (1 - (st/sf)²) factor).
    if (sigma_up > st) sigma_up = st;
    const double sigma_down = std::sqrt(std::max(0.0, st * st - sigma_up * sigma_up));
    return {sigma_down, sigma_up};
}

inline torch::Tensor randn_like_gen(const torch::Tensor& x, at::Generator* gen) {
    if (x.is_meta()) return torch::empty_like(x);
    if (!gen) return torch::randn_like(x);
    // A CPU generator for a tensor on a card: drawn on the CPU and copied over, so a
    // seed gives the same numbers on every card (a CUDA generator's numbers depend on
    // the card's SM count -- H3's step noise, h3_integrate_latents).
    if (gen->device().is_cpu() && !x.device().is_cpu())
        return transfer_prepared_tensor(fb::randn(fb::shape(x), *gen, x.options().device(torch::kCPU)),
                                        x.device());
    return fb::randn(fb::shape(x), *gen, x.options());
}

// expm1(x) = e^x - 1. Used by all the DPM++ family.
inline double expm1(double x) { return std::expm1(x); }

}  // namespace

// ---------------------------------------------------------------------------
// Samplers — direct ports of k-diffusion's `k_diffusion/sampling.py`
// algorithms. All accept x scaled by sigmas[0], sigmas as [N+1] decreasing
// with last==0, and a denoise(x, sigma)→x_denoised function.
// ---------------------------------------------------------------------------

std::int64_t sampler_steps(const torch::Tensor& sigmas) { return fb::raw_size(sigmas, 0) - 1; }

// Step loops. Every sampler's step loop is an fb::plan_repeat (§5.2a), kind Kept: every pass runs and a plan
// trace records every pass; the template compiler proves which middle steps are alike (a sampler's first
// and last steps differ, and fall in the head and tail; a multistep sampler's head also holds its history's
// reach) and stores them once, and a template's replay runs middle passes until the pool settles (three
// periods of a cycle up to 4 passes long: plan_template.cpp kSettlePeriods) and counts the rest, so evaluating
// a 30-step job's plan costs about what a 10-step one's does. Outside a trace it is a plain loop. (The same in
// flow_match_sampler.cpp, LTX's, H3's and the fused SDXL batch's.)

// Deterministic Euler — faithful port of k-diffusion's `sample_euler`
// (k_diffusion/sampling.py:117-135), Algorithm 2 of Karras et al. (2022).
// At A1111's defaults (s_churn=0) this is a pure Euler stepper; s_churn > 0
// activates the Karras stochastic "churn" pass (inject Gaussian noise to
// bump σ from σ_i to σ_hat = σ_i·(1+γ), then Euler from σ_hat to σ_{i+1}).
// s_tmin / s_tmax restrict churn to a sigma window; s_noise is the noise
// scale (A1111 calls it "sigma noise" in the UI).
torch::Tensor sample_euler(
    const torch::Tensor& x_init,
    const torch::Tensor& sigmas,
    const DenoiseFn& denoise,
    at::Generator* generator,
    double s_churn,
    double s_tmin,
    double s_tmax,
    double s_noise)
{
    auto x = x_init.clone();
    const int64_t N = sampler_steps(sigmas);
    // Hoist the whole sigma trajectory to a CPU/double tensor ONCE so each
    // per-step scalar read is a host-side index (no GPU→CPU sync). Identical
    // double values to sigmas[i].item<double>(); only the sync timing changes.
    const auto sig_cpu = sigmas.to(torch::kCPU, torch::kDouble);
    const double gamma_cap = std::sqrt(2.0) - 1.0;
    // (the step loop: a plan repeat, see "Step loops" above)
    fb::plan_repeat("sampler_steps", plan::Dim(N), [&](std::int64_t i) {
        if (!x_init.is_meta()) report_sampler_step(static_cast<int>(i), static_cast<int>(N));
        const double sigma      = sig_cpu[i].item<double>();
        const double sigma_next = sig_cpu[i + 1].item<double>();
        // Karras churn (k-diff line 123): γ = min(s_churn/(N-1), √2-1) in the
        // [s_tmin, s_tmax] band, else 0. σ_hat = σ_i·(1+γ); the post-churn x
        // is x + ε·√(σ_hat² - σ_i²).
        double sigma_hat = sigma;
        if (s_churn > 0.0 && sigma >= s_tmin && sigma <= s_tmax) {
            const double gamma = std::min(s_churn / static_cast<double>(N),
                                          gamma_cap);
            sigma_hat = sigma * (1.0 + gamma);
            if (gamma > 0.0) {
                auto eps = randn_like_gen(x, generator);
                const double scale = std::sqrt(sigma_hat * sigma_hat - sigma * sigma);
                x = x + eps * (scale * s_noise);
            }
        }
        auto denoised = denoise(x, sigma_hat);
        auto d = (x - denoised) / sigma_hat;
        x = x + d * (sigma_next - sigma_hat);
    });
    return x;
}

// Euler ancestral. (Kept here verbatim; was the only sampler before.)
torch::Tensor sample_euler_ancestral(
    const torch::Tensor& x_init,
    const torch::Tensor& sigmas,
    const DenoiseFn& denoise,
    at::Generator* generator,
    double eta,
    double s_noise)
{
    auto x = x_init.clone();
    const int64_t N = sampler_steps(sigmas);
    // Hoist sigmas to CPU/double once (no per-step GPU→CPU sync); same values.
    const auto sig_cpu = sigmas.to(torch::kCPU, torch::kDouble);
    // (the step loop: a plan repeat, see "Step loops" above)
    fb::plan_repeat("sampler_steps", plan::Dim(N), [&](std::int64_t i) {
        if (!x_init.is_meta()) report_sampler_step(static_cast<int>(i), static_cast<int>(N));
        const double sigma      = sig_cpu[i].item<double>();
        const double sigma_next = sig_cpu[i + 1].item<double>();
        auto denoised = denoise(x, sigma);
        auto [sigma_down, sigma_up] = get_ancestral_step(sigma, sigma_next, eta);
        auto d = (x - denoised) / sigma;
        x = x + d * (sigma_down - sigma);
        if (sigma_next > 0.0) {
            auto noise = randn_like_gen(x, generator);
            x = x + noise * (sigma_up * s_noise);
        }
    });
    return x;
}

// Euler ancestral for RECTIFIED-FLOW (flow-match) models — ComfyUI's
// sample_euler_ancestral_RF. The plain (eps-convention) ancestral above adds
// noise scaled by sigma_up, which is variance-EXPLODING and blows up on a
// flow-match model (x_t = (1-sigma)*x0 + sigma*eps is variance-preserving); the
// RF variant instead rescales x by the alpha ratio (alpha = 1 - sigma) before
// re-noising. Ported 1:1 from ComfyUI. Used only by the flow-match families.
torch::Tensor sample_euler_ancestral_rf(
    const torch::Tensor& x_init,
    const torch::Tensor& sigmas,
    const DenoiseFn& denoise,
    at::Generator* generator,
    double eta,
    double s_noise)
{
    auto x = x_init.clone();
    const int64_t N = sampler_steps(sigmas);
    const auto sig_cpu = sigmas.to(torch::kCPU, torch::kDouble);
    const double s_noise_eff = s_noise;   // fixed s_noise at all resolutions (ComfyUI parity — see note up top)
    // (the step loop: a plan repeat, see "Step loops" above)
    fb::plan_repeat("sampler_steps", plan::Dim(N), [&](std::int64_t i) {
        if (!x_init.is_meta()) report_sampler_step(static_cast<int>(i), static_cast<int>(N));
        const double sigma      = sig_cpu[i].item<double>();
        const double sigma_next = sig_cpu[i + 1].item<double>();
        auto denoised = denoise(x, sigma);
        if (sigma_next == 0.0) { x = denoised; return; }
        const double downstep_ratio = 1.0 + (sigma_next / sigma - 1.0) * eta;
        const double sigma_down = sigma_next * downstep_ratio;
        const double alpha_ip1  = 1.0 - sigma_next;
        const double alpha_down = 1.0 - sigma_down;
        const double renoise_coeff = std::sqrt(std::max(0.0,
            sigma_next * sigma_next
            - sigma_down * sigma_down * (alpha_ip1 * alpha_ip1) / (alpha_down * alpha_down)));
        // Euler step to sigma_down (identical to the eps euler in denoised form).
        const double sdr = sigma_down / sigma;
        x = sdr * x + (1.0 - sdr) * denoised;
        if (eta > 0.0 && s_noise_eff > 0.0) {
            auto noise = randn_like_gen(x, generator);
            x = (alpha_ip1 / alpha_down) * x + noise * (s_noise_eff * renoise_coeff);
        }
    });
    return x;
}

// Extended Reverse-time SDE solver (ER-SDE-Solver-3) for RECTIFIED-FLOW models —
// ComfyUI's sample_er_sde, ported 1:1. It is flow-match-native: half-logSNR uses
// logit() (CONST model sampling), so er_lambda = sigma/(1-sigma) = sigma/alpha,
// and every update is expressed via alpha_t = 1 - sigma. max_stage 1/2/3 selects
// Euler / 2nd- / 3rd-order (the 3rd/2nd terms need 1/2 history steps, so early
// steps fall back to lower order). Deterministic-part + a variance-preserving
// noise term. `noise_scaler(x) = x*(e^{x^0.3}+10)` is ComfyUI's default.
torch::Tensor sample_er_sde_rf(
    const torch::Tensor& x_init,
    const torch::Tensor& sigmas,
    const DenoiseFn& denoise,
    at::Generator* generator,
    double s_noise,
    int max_stage,
    double first_sigma)
{
    auto x = x_init.clone();
    const double s_noise_eff = s_noise;   // fixed s_noise at all resolutions (ComfyUI parity — see note up top)
    const int64_t N = sampler_steps(sigmas);
    const auto sig_cpu = sigmas.to(torch::kCPU, torch::kDouble);
    std::vector<double> s(N + 1);
    for (int64_t i = 0; i <= N; ++i) s[i] = sig_cpu[i].item<double>();
    // offset_first_sigma_for_snr: sigma=1 → logit(1)=+inf; the caller supplies
    // the model's percent_to_sigma(1e-4).
    if (N > 0 && s[0] >= 1.0) s[0] = first_sigma;
    // er_lambda = exp(-half_log_snr) = sigma/(1-sigma) for CONST model sampling.
    std::vector<double> el(N + 1);
    for (int64_t i = 0; i <= N; ++i)
        el[i] = (s[i] <= 0.0) ? 0.0 : (s[i] >= 1.0 ? 1e12 : s[i] / (1.0 - s[i]));
    auto ns = [](double v) { return v * (std::exp(std::pow(v, 0.3)) + 10.0); };
    const int P = 200;

    torch::Tensor old_denoised, old_denoised_d;
    // (the step loop: a plan repeat, see "Step loops" above)
    fb::plan_repeat("sampler_steps", plan::Dim(N), [&](std::int64_t i) {
        // (progress + cancel poll, like every other sampler)
        if (!x_init.is_meta()) report_sampler_step(static_cast<int>(i), static_cast<int>(N));
        auto denoised = denoise(x, s[i]);
        const int stage_used = std::min<int>(max_stage, static_cast<int>(i) + 1);
        if (s[i + 1] == 0.0) { x = denoised; old_denoised = denoised; return; }

        const double el_s = el[i], el_t = el[i + 1];
        const double alpha_s = s[i]     / el_s;       // = 1 - s[i]
        const double alpha_t = s[i + 1] / el_t;       // = 1 - s[i+1]
        const double r_alpha = alpha_t / alpha_s;
        const double r = ns(el_t) / ns(el_s);
        x = (r_alpha * r) * x + (alpha_t * (1.0 - r)) * denoised;

        if (stage_used >= 2 && old_denoised.defined()) {
            const double dt = el_t - el_s;
            const double step = -dt / P;
            double sum_s = 0.0;
            for (int k = 0; k < P; ++k) sum_s += 1.0 / ns(el_t + k * step);
            sum_s *= step;
            auto denoised_d = (denoised - old_denoised) / (el_s - el[i - 1]);
            x = x + (alpha_t * (dt + sum_s * ns(el_t))) * denoised_d;

            if (stage_used >= 3 && old_denoised_d.defined()) {
                double sum_u = 0.0;
                for (int k = 0; k < P; ++k) {
                    const double lp = el_t + k * step;
                    sum_u += (lp - el_s) / ns(lp);
                }
                sum_u *= step;
                auto denoised_u = (denoised_d - old_denoised_d) / ((el_s - el[i - 2]) / 2.0);
                x = x + (alpha_t * ((dt * dt) / 2.0 + sum_u * ns(el_t))) * denoised_u;
            }
            old_denoised_d = denoised_d;
        }

        if (s_noise_eff > 0.0) {
            const double noise_term = std::sqrt(std::max(0.0, el_t * el_t - el_s * el_s * r * r));
            auto noise = randn_like_gen(x, generator);
            x = x + (alpha_t * s_noise_eff * noise_term) * noise;
        }
        old_denoised = denoised;
    });
    return x;
}

// ComfyUI sample_lcm with CONST (flow) model sampling: noise_scaling(sigma, noise,
// latent) = sigma * noise + (1 - sigma) * latent.
torch::Tensor sample_lcm_rf(
    const torch::Tensor& x_init,
    const torch::Tensor& sigmas,
    const DenoiseFn& denoise,
    at::Generator* generator)
{
    auto x = x_init.clone();
    const int64_t N = sampler_steps(sigmas);
    const auto sig_cpu = sigmas.to(torch::kCPU, torch::kDouble);
    // (the step loop: a plan repeat, see "Step loops" above)
    fb::plan_repeat("sampler_steps", plan::Dim(N), [&](std::int64_t i) {
        // (progress + cancel poll, like every other sampler)
        if (!x_init.is_meta()) report_sampler_step(static_cast<int>(i), static_cast<int>(N));
        const double s = sig_cpu[i].item<double>(), s_next = sig_cpu[i + 1].item<double>();
        x = denoise(x, s);
        if (s_next > 0.0) {
            auto noise = randn_like_gen(x, generator);
            x = noise * s_next + x * (1.0 - s_next);
        }
    });
    return x;
}

// Heun's method (2nd-order deterministic) — faithful port of k-diffusion's
// `sample_heun` (k_diffusion/sampling.py:158-184), Algorithm 2 of Karras et
// al. (2022). Two denoise calls per step except at the terminal step, which
// falls back to Euler. The same Karras churn (s_churn/s_tmin/s_tmax/s_noise)
// applies as in sample_euler — no-op at A1111's defaults (s_churn=0).
torch::Tensor sample_heun(
    const torch::Tensor& x_init,
    const torch::Tensor& sigmas,
    const DenoiseFn& denoise,
    at::Generator* generator,
    double s_churn,
    double s_tmin,
    double s_tmax,
    double s_noise)
{
    auto x = x_init.clone();
    const int64_t N = sampler_steps(sigmas);
    // Hoist sigmas to CPU/double once (no per-step GPU→CPU sync); same values.
    const auto sig_cpu = sigmas.to(torch::kCPU, torch::kDouble);
    const double gamma_cap = std::sqrt(2.0) - 1.0;
    // (the step loop: a plan repeat, see "Step loops" above)
    fb::plan_repeat("sampler_steps", plan::Dim(N), [&](std::int64_t i) {
        if (!x_init.is_meta()) report_sampler_step(static_cast<int>(i), static_cast<int>(N));
        const double sigma      = sig_cpu[i].item<double>();
        const double sigma_next = sig_cpu[i + 1].item<double>();
        double sigma_hat = sigma;
        if (s_churn > 0.0 && sigma >= s_tmin && sigma <= s_tmax) {
            const double gamma = std::min(s_churn / static_cast<double>(N),
                                          gamma_cap);
            sigma_hat = sigma * (1.0 + gamma);
            if (gamma > 0.0) {
                auto eps = randn_like_gen(x, generator);
                const double scale = std::sqrt(sigma_hat * sigma_hat - sigma * sigma);
                x = x + eps * (scale * s_noise);
            }
        }
        auto denoised = denoise(x, sigma_hat);
        auto d = (x - denoised) / sigma_hat;
        const double dt = sigma_next - sigma_hat;
        if (sigma_next == 0.0) {
            // Terminal: Euler step (k-diff line 175-176).
            x = x + d * dt;
        } else {
            // Heun: predict at σ_next, evaluate, average derivatives
            // (k-diff line 178-183).
            auto x_2 = x + d * dt;
            auto denoised_2 = denoise(x_2, sigma_next);
            auto d_2 = (x_2 - denoised_2) / sigma_next;
            auto d_prime = (d + d_2) * 0.5;
            x = x + d_prime * dt;
        }
    });
    return x;
}

// DPM++ 2M (deterministic multistep, 2nd-order). One denoise call per step;
// uses the previous step's denoised to upgrade the derivative.
//
// Math (lambda = -log(sigma), h = lambda_next - lambda):
//   sigma_fn(t) = exp(-t); t_fn(sigma) = -log(sigma).
//   x_next = (sigma_next/sigma) * x - (e^{-h} - 1) * denoised_d
//   denoised_d = (1 + 1/(2r)) * denoised - (1/(2r)) * old_denoised
//   r = h_last / h
// First step (and terminal step where sigma_next==0): falls back to plain
// Euler-equivalent (denoised_d = denoised).
torch::Tensor sample_dpmpp_2m(
    const torch::Tensor& x_init,
    const torch::Tensor& sigmas,
    const DenoiseFn& denoise)
{
    auto x = x_init.clone();
    const int64_t N = sampler_steps(sigmas);
    // Hoist sigmas to CPU/double once (no per-step GPU→CPU sync); same values.
    const auto sig_cpu = sigmas.to(torch::kCPU, torch::kDouble);
    torch::Tensor old_denoised;
    double sigma_prev = 0.0;  // valid once i >= 1

    // (the step loop: a plan repeat, see "Step loops" above)
    fb::plan_repeat("sampler_steps", plan::Dim(N), [&](std::int64_t i) {
        if (!x_init.is_meta()) report_sampler_step(static_cast<int>(i), static_cast<int>(N));
        const double sigma      = sig_cpu[i].item<double>();
        const double sigma_next = sig_cpu[i + 1].item<double>();
        auto denoised = denoise(x, sigma);

        const double t      = -std::log(sigma);
        const double t_next = -std::log(std::max(sigma_next, 1e-30));
        const double h      = t_next - t;

        torch::Tensor denoised_d;
        if (!old_denoised.defined() || sigma_next == 0.0) {
            denoised_d = denoised;
        } else {
            const double t_prev   = -std::log(sigma_prev);
            const double h_last   = t - t_prev;
            const double r        = h_last / h;
            denoised_d = (1.0 + 1.0 / (2.0 * r)) * denoised
                       - (1.0 / (2.0 * r)) * old_denoised;
        }

        const double s_ratio = sigma_next / sigma;
        const double coeff   = expm1(-h);   // = sigma_next/sigma - 1 (lambda-space identity)
        x = s_ratio * x - coeff * denoised_d;

        old_denoised = denoised;
        sigma_prev = sigma;
    });
    return x;
}

// DPM++ 2M SDE — same multistep predictor as 2M, plus a per-step stochastic
// noise term scaled by eta·h. Reduces to 2M when eta=0.
//
// Reference: k-diffusion sample_dpmpp_2m_sde (sampling.py:610-651), solver
// type 'midpoint' (A1111's default — line 611 / 644-645). When a
// BrownianTreeNoiseSampler is supplied, each step's noise comes from a
// torchsde-compatible Brownian-bridge increment normalised by √|Δσ| — the
// SAME `noise_sampler(sigmas[i], sigmas[i+1])` call A1111 makes (line 648),
// so the output is bit-identical at the same user seed. With `noise_sampler`
// empty (legacy callers, no seed available) we draw independent randn —
// algorithmically a valid SDE step, but not seed-equivalent to A1111.
torch::Tensor sample_dpmpp_2m_sde(
    const torch::Tensor& x_init,
    const torch::Tensor& sigmas,
    const DenoiseFn& denoise,
    at::Generator* generator,
    double eta,
    double s_noise,
    BrownianNoiseSampler noise_sampler)
{
    auto x = x_init.clone();
    const int64_t N = sampler_steps(sigmas);
    // Hoist sigmas to CPU/double once (no per-step GPU→CPU sync); same values.
    const auto sig_cpu = sigmas.to(torch::kCPU, torch::kDouble);
    torch::Tensor old_denoised;
    double h_last = 0.0;

    // (the step loop: a plan repeat, see "Step loops" above)
    fb::plan_repeat("sampler_steps", plan::Dim(N), [&](std::int64_t i) {
        if (!x_init.is_meta()) report_sampler_step(static_cast<int>(i), static_cast<int>(N));
        const double sigma      = sig_cpu[i].item<double>();
        const double sigma_next = sig_cpu[i + 1].item<double>();
        auto denoised = denoise(x, sigma);

        if (sigma_next == 0.0) {
            x = denoised;
        } else {
            const double t      = -std::log(sigma);
            const double s      = -std::log(sigma_next);
            const double h      = s - t;             // = log(sigma/sigma_next) > 0
            const double eta_h  = eta * h;

            // Predictor (lambda-space).
            //   x = (sigma_next/sigma) * e^{-eta*h} * x
            //       + (1 - e^{-h-eta*h}) * denoised
            const double s_ratio = sigma_next / sigma;
            const double pre_coef = s_ratio * std::exp(-eta_h);
            const double den_coef = -expm1(-h - eta_h);
            x = pre_coef * x + den_coef * denoised;

            if (old_denoised.defined()) {
                const double r = h_last / h;
                x = x + (1.0 / (2.0 * r)) * den_coef * (denoised - old_denoised);
            }
            // Noise injection: x += noise · σ_next · √(1 - e^{-2η·h})
            // k-diffusion gates this on `if eta:` (line 647) — don't even
            // draw a random sample at eta=0, so the RNG stream stays in
            // step with A1111 / k-diffusion when DPM++ 2M SDE is run at
            // eta=0 (rare but valid). At eta>0 the noise sample IS NOT
            // a Brownian bridge — see the comment block above the loop.
            if (eta > 0.0) {
                // BrownianTreeNoiseSampler call (k-diff line 648):
                // `noise_sampler(sigmas[i], sigmas[i+1]) · σ_{i+1} ·
                //  √(1 - e^{-2η·h}) · s_noise`. Without one we fall back
                // to independent randn at the same scale.
                auto noise = noise_sampler
                    ? noise_sampler(sigma, sigma_next)
                    : randn_like_gen(x, generator);
                const double n_scale = sigma_next * std::sqrt(std::max(0.0, -expm1(-2.0 * eta_h)));
                x = x + noise * (n_scale * s_noise);
            }
            h_last = h;
        }
        old_denoised = denoised;
    });
    return x;
}

// DPM++ SDE (single-step stochastic, 2 denoise calls). Two denoise
// evaluations per step + ancestral noise injection at BOTH the midpoint
// and the final step.
//
// k-diffusion reference (sample_dpmpp_sde with r=1/2):
//   each step: get ancestral (σ → σ_mid) → deterministic to σ_down1 +
//   noise*σ_up1 to land at σ_mid → denoise_2 → get ancestral (σ → σ_next)
//   → deterministic to σ_down2 + noise*σ_up2 to land at σ_next.
//
// My earlier version targeted σ_next in the deterministic step AND added
// σ_up of noise on top of that, ending each step at sqrt(σ_next² + σ_up²)
// instead of σ_next. The error compounded into pure noise output. This
// rewrite matches the reference exactly.
torch::Tensor sample_dpmpp_sde(
    const torch::Tensor& x_init,
    const torch::Tensor& sigmas,
    const DenoiseFn& denoise,
    at::Generator* generator,
    double eta,
    double s_noise,
    BrownianNoiseSampler noise_sampler)
{
    auto x = x_init.clone();
    const int64_t N = sampler_steps(sigmas);
    // Hoist sigmas to CPU/double once (no per-step GPU→CPU sync); same values.
    const auto sig_cpu = sigmas.to(torch::kCPU, torch::kDouble);
    constexpr double r = 0.5;
    constexpr double fac = 1.0 / (2.0 * r);   // = 1.0; included for clarity

    // (the step loop: a plan repeat, see "Step loops" above)
    fb::plan_repeat("sampler_steps", plan::Dim(N), [&](std::int64_t i) {
        if (!x_init.is_meta()) report_sampler_step(static_cast<int>(i), static_cast<int>(N));
        const double sigma      = sig_cpu[i].item<double>();
        const double sigma_next = sig_cpu[i + 1].item<double>();
        auto denoised = denoise(x, sigma);

        if (sigma_next == 0.0) {
            // Terminal step: plain Euler.
            auto d = (x - denoised) / sigma;
            x = x + d * (sigma_next - sigma);
            return;
        }

        const double t      = -std::log(sigma);
        const double t_next = -std::log(sigma_next);
        const double h      = t_next - t;
        const double s      = t + r * h;
        const double sigma_mid = std::exp(-s);       // full midpoint σ

        // --- Step 1: deterministic to σ_down1, then noise back up to σ_mid.
        // A1111's k-diff sample_dpmpp_sde (sampling.py:569-572) calls
        // `noise_sampler(sigma_fn(t), sigma_fn(s))` for this — i.e. the
        // Brownian-bridge increment between σ and σ_mid, normalised by
        // √|Δσ|. We pass the SAME (σ, σ_mid) pair so the seeded sampler
        // returns the same noise.
        auto [sd1, su1] = get_ancestral_step(sigma, sigma_mid, eta);
        const double pre1 = sd1 / sigma;
        auto x_2 = pre1 * (x - denoised) + denoised;
        if (su1 > 0.0) {
            auto noise1 = noise_sampler
                ? noise_sampler(sigma, sigma_mid)
                : randn_like_gen(x, generator);
            x_2 = x_2 + noise1 * (su1 * s_noise);
        }
        // Re-denoise at the full midpoint sigma (the post-noise level).
        auto denoised_2 = denoise(x_2, sigma_mid);

        // --- Step 2: deterministic to σ_down2, then noise back up to σ_next.
        // k-diff line 576: `noise_sampler(sigma_fn(t), sigma_fn(t_next))`
        // — second Brownian-bridge increment, this one over [σ, σ_next].
        auto [sd2, su2] = get_ancestral_step(sigma, sigma_next, eta);
        auto denoised_d = (fac == 1.0)
                        ? denoised_2
                        : ((1.0 - fac) * denoised + fac * denoised_2);
        const double pre2 = sd2 / sigma;
        x = pre2 * (x - denoised_d) + denoised_d;
        if (su2 > 0.0) {
            auto noise2 = noise_sampler
                ? noise_sampler(sigma, sigma_next)
                : randn_like_gen(x, generator);
            x = x + noise2 * (su2 * s_noise);
        }
    });
    return x;
}

// DPM++ 2S a (ancestral 2-step). Two denoise calls per step + ancestral
// noise. Reference: k-diffusion sample_dpmpp_2s_ancestral.
torch::Tensor sample_dpmpp_2s_ancestral(
    const torch::Tensor& x_init,
    const torch::Tensor& sigmas,
    const DenoiseFn& denoise,
    at::Generator* generator,
    double eta,
    double s_noise)
{
    auto x = x_init.clone();
    const int64_t N = sampler_steps(sigmas);
    // Hoist sigmas to CPU/double once (no per-step GPU→CPU sync); same values.
    const auto sig_cpu = sigmas.to(torch::kCPU, torch::kDouble);
    // (the step loop: a plan repeat, see "Step loops" above)
    fb::plan_repeat("sampler_steps", plan::Dim(N), [&](std::int64_t i) {
        if (!x_init.is_meta()) report_sampler_step(static_cast<int>(i), static_cast<int>(N));
        const double sigma      = sig_cpu[i].item<double>();
        const double sigma_next = sig_cpu[i + 1].item<double>();
        auto denoised = denoise(x, sigma);

        auto [sigma_down, sigma_up] = get_ancestral_step(sigma, sigma_next, eta);

        if (sigma_down == 0.0) {
            // Euler to sigma_down=0.
            auto d = (x - denoised) / sigma;
            x = x + d * (sigma_down - sigma);
        } else {
            const double t      = -std::log(sigma);
            const double t_down = -std::log(sigma_down);
            const double h      = t_down - t;
            const double r      = 0.5;
            const double s      = t + r * h;
            const double sigma_s = std::exp(-s);

            // Intermediate point.
            const double pre1 = sigma_s / sigma;
            const double co1  = expm1(-h * r);
            auto x_2 = pre1 * x - co1 * denoised;
            auto denoised_2 = denoise(x_2, sigma_s);

            // Full step.
            const double pre2 = sigma_down / sigma;
            const double co2  = expm1(-h);
            x = pre2 * x - co2 * denoised_2;
        }
        // Ancestral noise.
        if (sigma_next > 0.0) {
            auto noise = randn_like_gen(x, generator);
            x = x + noise * (sigma_up * s_noise);
        }
    });
    return x;
}

// Solve the leading n×n block of A (row-major) against the leading n of b,
// via Gaussian elimination with partial pivoting. n ≤ order ≤ 3 here.
static std::vector<double> solve_leading(
    const std::vector<std::vector<double>>& A_in,
    const std::vector<double>& b_in, int n)
{
    std::vector<std::vector<double>> A(n, std::vector<double>(n));
    std::vector<double> b(n);
    for (int i = 0; i < n; ++i) {
        b[i] = b_in[i];
        for (int j = 0; j < n; ++j) A[i][j] = A_in[i][j];
    }
    for (int col = 0; col < n; ++col) {
        int piv = col; double best = std::fabs(A[col][col]);
        for (int r = col + 1; r < n; ++r) {
            double v = std::fabs(A[r][col]);
            if (v > best) { best = v; piv = r; }
        }
        std::swap(A[col], A[piv]); std::swap(b[col], b[piv]);
        const double d = A[col][col];
        for (int r = col + 1; r < n; ++r) {
            const double f = A[r][col] / d;
            for (int j = col; j < n; ++j) A[r][j] -= f * A[col][j];
            b[r] -= f * b[col];
        }
    }
    std::vector<double> x(n);
    for (int i = n - 1; i >= 0; --i) {
        double s = b[i];
        for (int j = i + 1; j < n; ++j) s -= A[i][j] * x[j];
        x[i] = s / A[i][i];
    }
    return x;
}

// UniPC (Zhao et al. 2023), multistep predictor-corrector. Faithful port of
// the implementation A1111 / Forge bundle (sd-webui
// modules/models/diffusion/uni_pc/uni_pc.py): bh1 variant, order 3,
// lower_order_final, data (x0) prediction. Both the predictor and corrector
// coefficients come from solving the small R·ρ = b system (so they adapt to
// the actual step-size ratios), instead of a fixed 0.5 — the prior hand-rolled
// version's hardcoded 0.5 corrector was only valid for uniform step sizes and
// produced bright-speckle corruption on the non-uniform "normal" (linspace)
// schedule the bot sends by default.
//
// k-diffusion / VE parameterization: alpha_t = 1, lambda = -log(sigma),
// model_fn(x, sigma) returns x0 (= denoise). The corrector's model eval is
// reused as the next step's history, so this costs one denoise per step + the
// initial one (the old code denoised twice per step).
torch::Tensor sample_unipc(
    const torch::Tensor& x_init,
    const torch::Tensor& sigmas,
    const DenoiseFn& denoise,
    int max_order)
{
    if (max_order < 1) max_order = 1;
    if (max_order > 3) max_order = 3;
    const std::string variant = "bh1";          // A1111 default
    const bool lower_order_final = true;

    auto x = x_init.clone();
    const int64_t N = sampler_steps(sigmas);   // number of steps
    if (N <= 0) return x;

    // Hoist sigmas to CPU/double once (no per-step GPU→CPU sync); same values.
    const auto sig_cpu = sigmas.to(torch::kCPU, torch::kDouble);

    auto lambda_of = [](double s) { return -std::log(std::max(s, 1e-30)); };

    // VE sigma → VP (alpha, sigma_vp), the bounded variance-preserving form
    // A1111's UniPC works in. VE: x = x0 + sigma_ve·eps (sigma_ve unbounded).
    // VP: x = alpha·x0 + sigma_vp·eps with alpha² + sigma_vp² = 1, sigma_ve =
    // sigma_vp/alpha. So alpha = 1/sqrt(1+sigma_ve²), sigma_vp = sigma_ve·alpha.
    // x_vp = alpha·x_ve. lambda = -log(sigma_ve) is unchanged (invariant).
    auto vp_of = [](double sigma_ve) -> std::pair<double, double> {
        const double denom = std::sqrt(1.0 + sigma_ve * sigma_ve);
        return {1.0 / denom, sigma_ve / denom};   // {alpha, sigma_vp}
    };

    // History, newest at back: denoised (x0) prediction + its sigma.
    std::vector<torch::Tensor> model_prev;
    std::vector<double>        sigma_hist;

    // One UniPC bh update stepping from the newest history point to sigma_t,
    // at the given order. Returns {x_new, model_t} (model_t undefined when the
    // corrector is skipped). Mirrors multistep_uni_pc_bh_update for predict_x0.
    auto uni_pc_update = [&](const torch::Tensor& x_in, double sigma_t,
                             int order, bool use_corrector)
        -> std::pair<torch::Tensor, torch::Tensor>
    {
        const torch::Tensor& model_prev_0 = model_prev.back();
        const double sigma_p0  = sigma_hist.back();
        const double lambda_p0 = lambda_of(sigma_p0);
        const double lambda_t  = lambda_of(sigma_t);
        const double h         = lambda_t - lambda_p0;     // > 0 as sigma drops
        const double hh        = -h;                       // predict_x0
        const double h_phi_1   = std::expm1(hh);           // e^{-h} - 1
        const double B_h       = (variant == "bh1") ? hh : std::expm1(hh);
        // VP (alpha/sigma) quantities for the update — see vp_of. Working in VP
        // keeps x bounded (sigma_vp ≤ 1); the VE sigmas blow up to ~4500 on
        // zSNR/v-pred models and wreck UniPC's multistep precision.
        const auto [alpha_t, svp_t] = vp_of(sigma_t);
        const double svp_p0 = vp_of(sigma_p0).second;

        // Step-ratio history (rks) and divided differences (D1s).
        std::vector<double> rks;
        std::vector<torch::Tensor> D1s;
        for (int i = 1; i < order; ++i) {
            const int idx = static_cast<int>(model_prev.size()) - 1 - i;
            const double lam_i = lambda_of(sigma_hist[idx]);
            const double rk = (lam_i - lambda_p0) / h;
            rks.push_back(rk);
            D1s.push_back((model_prev[idx] - model_prev_0) / rk);
        }
        rks.push_back(1.0);

        // Build R (order×order) and b (order) from the phi recurrence.
        std::vector<std::vector<double>> R(order, std::vector<double>(order));
        std::vector<double> b(order);
        double h_phi_k = h_phi_1 / hh - 1.0;
        double factorial_i = 1.0;
        for (int i = 1; i <= order; ++i) {
            for (int j = 0; j < order; ++j)
                R[i - 1][j] = std::pow(rks[j], i - 1);
            b[i - 1] = h_phi_k * factorial_i / B_h;
            factorial_i *= (i + 1);
            h_phi_k = h_phi_k / hh - 1.0 / factorial_i;
        }

        // Predictor coeffs (order-1): order==2 → [0.5]; else solve R[:-1,:-1]·ρ=b[:-1].
        std::vector<double> rhos_p;
        if (order >= 2) {
            rhos_p = (order == 2) ? std::vector<double>{0.5}
                                  : solve_leading(R, b, order - 1);
        }
        // Corrector coeffs (order): order==1 → [0.5]; else solve R·ρ=b.
        std::vector<double> rhos_c;
        if (use_corrector) {
            rhos_c = (order == 1) ? std::vector<double>{0.5}
                                  : solve_leading(R, b, order);
        }

        // x_t_ (first-order base), VP: (sigma_vp_t/sigma_vp_prev0)·x − alpha_t·h_phi_1·x0.
        // x_in is the VP-space latent; model_prev_0 is the x0 prediction.
        torch::Tensor x_t_ = (svp_t / svp_p0) * x_in - (alpha_t * h_phi_1) * model_prev_0;

        // Predictor: subtract alpha_t · B_h · Σ ρ_p[k]·D1s[k].
        torch::Tensor x_t = x_t_;
        if (order >= 2) {
            torch::Tensor pred_res = rhos_p[0] * D1s[0];
            for (int k = 1; k < order - 1; ++k) pred_res = pred_res + rhos_p[k] * D1s[k];
            x_t = x_t_ - (alpha_t * B_h) * pred_res;
        }

        // Corrector: re-denoise at the target (converting the VP latent back to
        // the VE form the denoiser expects: x_ve = x_vp / alpha_t), refine with ρ_c.
        torch::Tensor model_t;   // undefined unless corrector runs
        if (use_corrector) {
            model_t = denoise(x_t / alpha_t, sigma_t);
            torch::Tensor corr = rhos_c[order - 1] * (model_t - model_prev_0);
            for (int k = 0; k < order - 1; ++k) corr = corr + rhos_c[k] * D1s[k];
            x_t = x_t_ - (alpha_t * B_h) * corr;
        }
        return {x_t, model_t};
    };

    // Initial model eval at the top of the schedule. x_init is VE; denoise it
    // as-is, then carry x in VP form (bounded) for the rest of the trajectory.
    const double sigma0 = sig_cpu[0].item<double>();
    model_prev.push_back(denoise(x, sigma0));
    sigma_hist.push_back(sigma0);
    x = vp_of(sigma0).first * x;   // VE → VP: x_vp = alpha(sigma0) · x_ve

    // (the step loop: a plan repeat, see "Step loops" above; its steps count from 1)
    fb::plan_repeat("sampler_steps", plan::Dim(N), [&](std::int64_t pass) {
        const std::int64_t step = pass + 1;
        const double sigma_t = sig_cpu[step].item<double>();
        const bool terminal  = (sigma_t <= 0.0);

        // Order schedule: warmup ramps 1..order-1, then lower_order_final tail.
        int order;
        if (step < static_cast<int64_t>(max_order)) {
            order = static_cast<int>(step);
        } else {
            order = lower_order_final
                  ? std::min<int>(max_order, static_cast<int>(N + 1 - step))
                  : max_order;
        }
        order = std::max(1, std::min<int>(order, static_cast<int>(model_prev.size())));
        // Terminal step (sigma→0): first-order, no corrector — yields x = the
        // last denoised and avoids the degenerate denoise-at-sigma-0 / B_h blowup.
        if (terminal) order = 1;
        const bool use_corrector = !terminal;

        auto [x_new, model_t] = uni_pc_update(x, sigma_t, order, use_corrector);
        x = std::move(x_new);

        if (step < N) {
            torch::Tensor m = model_t.defined() ? model_t
                                                : denoise(x, sigma_t);
            model_prev.push_back(std::move(m));
            sigma_hist.push_back(sigma_t);
            if (static_cast<int>(model_prev.size()) > max_order) {
                model_prev.erase(model_prev.begin());
                sigma_hist.erase(sigma_hist.begin());
            }
        }
    });
    return x;
}

// Faithful 1:1 port of A1111 / Forge / CompVis DDIM, expressed in foxburrow's
// VE / denoise(x, sigma) → x0 interface.
//
// CompVis p_sample_ddim (ldm/models/diffusion/ddim.py:188-202, in VP space):
//   pred_x0   = (x_vp - sqrt(1 - a_t) * eps) / sqrt(a_t)
//   dir_xt    = sqrt(1 - a_prev - sigma_t^2) * eps
//   noise     = sigma_t * randn_like(x)
//   x_prev_vp = sqrt(a_prev) * pred_x0 + dir_xt + noise
// with sigma_t = eta * sqrt((1 - a_prev)/(1 - a_t) * (1 - a_t/a_prev))
// (DDIM η-schedule, util.py:69; eta = 0 → deterministic, eta = 1 → full DDPM).
//
// Foxburrow's denoise(x_ve, sigma_ve) returns x0 directly and the rest of
// the pipeline expects x in VE form. Translating per-step
// (x_ve = x_vp / sqrt(a), eps = (x_ve - x0) / sigma_ve) gives:
//   x_prev_ve = pred_x0 + sigma_eff * eps + sigma_noise * z
//   sigma_eff   = sqrt((1 - a_prev - sigma_t^2) / a_prev)
//   sigma_noise = sigma_t / sqrt(a_prev)
// At eta = 0 this collapses to the VE-Euler step (pred_x0 + sigma_prev * eps),
// so the CompVis update with eta = 0 IS Euler at the same sigmas — but the
// DDIM schedule (ddim_sigmas above) differs from any k-diffusion schedule, so
// the trajectory and the produced image differ.
//
// Loop count matches A1111 exactly: `for i in range(len(timesteps) - 1)`
// (sd_samplers_timesteps_impl.py:22). For a length-N sigma trajectory this
// is N - 1 update steps; the final step lands at the smallest sigma in the
// trajectory (ddpm.sigmas[1] ≈ 0.029, NOT zero).
torch::Tensor sample_ddim(
    const torch::Tensor& x_init,
    const torch::Tensor& sigmas,
    const DenoiseFn& denoise,
    at::Generator* generator,
    double eta)
{
    auto x = x_init.clone();
    const int64_t N = sampler_steps(sigmas);   // = number of DDIM iterations
    // Hoist sigmas to CPU/double once (no per-step GPU→CPU sync); same values.
    const auto sig_cpu = sigmas.to(torch::kCPU, torch::kDouble);
    // (the step loop: a plan repeat, see "Step loops" above)
    fb::plan_repeat("sampler_steps", plan::Dim(N), [&](std::int64_t i) {
        if (!x_init.is_meta()) report_sampler_step(static_cast<int>(i), static_cast<int>(N));
        const double sigma_t  = sig_cpu[i].item<double>();
        const double sigma_p  = sig_cpu[i + 1].item<double>();
        // VE → VP alphas: a = 1 / (1 + sigma_ve^2) (same identity as vp_of).
        const double a_t      = 1.0 / (1.0 + sigma_t * sigma_t);
        const double a_prev   = 1.0 / (1.0 + sigma_p * sigma_p);
        // DDIM η-schedule (CompVis util.py:69). For eta = 0 this is exactly
        // zero — guarded so we skip the sqrt/division and the randn at the
        // common deterministic case (and avoid float noise where 1 - a_t is
        // tiny at the trajectory's low-sigma tail).
        double sigma_d2 = 0.0;
        if (eta > 0.0) {
            const double num = (1.0 - a_prev) * (1.0 - a_t / a_prev);
            const double den = std::max(1.0 - a_t, 1e-30);
            sigma_d2 = (eta * eta) * (num / den);
            if (sigma_d2 < 0.0) sigma_d2 = 0.0;  // float-rounding guard
        }
        auto denoised = denoise(x, sigma_t);
        auto eps      = (x - denoised) / sigma_t;
        const double sigma_eff_sq = std::max(
            (1.0 - a_prev - sigma_d2) / a_prev, 0.0);
        const double sigma_eff    = std::sqrt(sigma_eff_sq);
        x = denoised + sigma_eff * eps;
        if (sigma_d2 > 0.0) {
            const double sigma_noise = std::sqrt(sigma_d2 / a_prev);
            auto z = randn_like_gen(x, generator);
            x = x + sigma_noise * z;
        }
    });
    return x;
}

// ---------------------------------------------------------------------------
// Dispatcher
// ---------------------------------------------------------------------------

torch::Tensor sample(
    Sampler s,
    const torch::Tensor& x_init,
    const torch::Tensor& sigmas,
    const DenoiseFn& denoise,
    at::Generator* generator,
    double eta,
    double s_noise,
    double s_churn,
    double s_tmin,
    double s_tmax)
{
    // Build the BrownianTreeNoiseSampler once for the SDE samplers so each
    // step's noise matches A1111 / k-diffusion at the same user seed. The
    // `generator->current_seed()` is the seed the caller manual_seed'd with
    // (the user-supplied per-image seed); BrownianTreeNoiseSampler uses
    // exactly that integer (k-diff line 80, A1111 sd_samplers_common). When
    // there's no generator we let the noise sampler pick a random 63-bit
    // seed (matching k-diff line 72).
    auto sde_noise_sampler = [&]() -> BrownianNoiseSampler {
        if (s != Sampler::DPMPP_SDE && s != Sampler::DPMPP_2M_SDE)
            return {};
        // k-diff's `sigmas[sigmas > 0].min(), sigmas.max()` (lines 545/617).
        // Pull the trajectory to CPU/double ONCE and reduce host-side so the
        // min/max are a single GPU→CPU copy instead of two device-side
        // reductions each forcing their own sync. Same double values
        // (CPU min/max over the exact same elements), only sync timing changes.
        const auto sig_cpu = sigmas.to(torch::kCPU, torch::kDouble);
        auto pos = sig_cpu.masked_select(sig_cpu.gt(0.0));
        const double sigma_min = fb::weight_numel(pos) > 0   // (host values: their count is data)
            ? pos.min().item<double>() : 0.0;
        const double sigma_max = sig_cpu.max().item<double>();
        std::vector<std::int64_t> seeds;
        if (generator) {
            std::int64_t seed = 0;
            {
                std::lock_guard<std::mutex> lk(generator->mutex());
                seed = static_cast<std::int64_t>(generator->current_seed());
            }
            seeds.push_back(seed);
        }
        return make_brownian_tree_noise_sampler(x_init, sigma_min, sigma_max, seeds);
    }();

    switch (s) {
        case Sampler::EulerA:
            return sample_euler_ancestral(x_init, sigmas, denoise, generator, eta, s_noise);
        case Sampler::Euler:
            return sample_euler(x_init, sigmas, denoise, generator,
                                s_churn, s_tmin, s_tmax, s_noise);
        case Sampler::Heun:
            return sample_heun(x_init, sigmas, denoise, generator,
                               s_churn, s_tmin, s_tmax, s_noise);
        case Sampler::DPMPP_2M:
            return sample_dpmpp_2m(x_init, sigmas, denoise);
        case Sampler::DPMPP_2M_SDE:
            return sample_dpmpp_2m_sde(x_init, sigmas, denoise, generator,
                                       eta, s_noise, sde_noise_sampler);
        case Sampler::DPMPP_SDE:
            return sample_dpmpp_sde(x_init, sigmas, denoise, generator,
                                    eta, s_noise, sde_noise_sampler);
        case Sampler::DPMPP_2S_A:
            return sample_dpmpp_2s_ancestral(x_init, sigmas, denoise, generator, eta, s_noise);
        case Sampler::UniPC:
            return sample_unipc(x_init, sigmas, denoise, /*max_order=*/3);  // A1111 default
        case Sampler::DDIM:
            // Always eta = 0 (A1111's `eta_default = 0.0` for the CompVis
            // sampler family) — overrides the dispatcher's default eta so
            // pipeline.cpp doesn't have to special-case DDIM. If we ever
            // plumb ddim_eta through the request, swap this for the
            // request-supplied value.
            return sample_ddim(x_init, sigmas, denoise, generator, /*eta=*/0.0);
        case Sampler::ErSde:
        case Sampler::ResMultistep:
        case Sampler::Lcm:
            // (the flow families' integrators: their pipelines run them, and no family's rule passes one here)
            throw std::logic_error(std::string("sample: '") + to_string(s) + "' is not a k-diffusion sampler");
    }
    throw std::runtime_error("sample: unknown sampler enum");
}

}  // namespace foxburrow
