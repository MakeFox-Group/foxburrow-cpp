#pragma once

#include "foxburrow/model_family.hpp"
#include "foxburrow/brownian_tree.hpp"
#include "foxburrow/unet.hpp"

#include <torch/torch.h>

#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace foxburrow {

// SDXL noise schedule (matches Stability AI's official config).
//   num_timesteps = 1000
//   beta_start = 0.00085, beta_end = 0.012  (scaled_linear)
struct DDPMSchedule {
    static constexpr int num_timesteps = 1000;
    static constexpr double beta_start = 0.00085;
    static constexpr double beta_end   = 0.012;

    // Precompute alphas_cumprod and the resulting sigmas for epsilon-prediction.
    // Lives on CPU (small, accessed per-step for sigma->t mapping).
    DDPMSchedule();

    // sigmas[t] for t in [0, num_timesteps).
    torch::Tensor sigmas;        // [1000], float32
    torch::Tensor log_sigmas;    // [1000], float32

    // Convert a continuous sigma to a continuous timestep index via
    // log-linear interpolation over log_sigmas.
    torch::Tensor sigma_to_t(const torch::Tensor& sigma) const;
};

// ---------------------------------------------------------------------------
// Schedulers — generate the sigma trajectory for the denoise loop.
//
//   Normal  — sample the DDPM sigma table at uniformly-spaced timestep
//             indices (the diffusers "linspace" / A1111 default). Slower
//             initial denoising, faster terminal denoising.
//   Karras  — Karras et al. 2022 schedule. Smooth ρ=7 ramp from σ_max
//             to σ_min in 1/ρ-space. Better mid-range step distribution
//             at small step counts; the de-facto default for DPM++ family.
// ---------------------------------------------------------------------------
enum class SigmaScheduler { Normal, Karras };

const char* to_string(SigmaScheduler s);
std::optional<SigmaScheduler> parse_scheduler(const std::string& s);

// ---------------------------------------------------------------------------
// Sampler MENU — the (sampler, scheduler) combos this burrow OFFERS per model
// family, advertised to the bot so its /sampler list and queue routing reflect
// real burrow capability instead of a static DB table. SDXL/SD15 expose the
// full k-diffusion menu; the flow-match DiT families (Z-Image / Anima / Flux2)
// expose their single Euler. `sampler`/`scheduler` are the canonical strings
// the bot echoes back in the generate payload (SDXL parses them via
// parse_sampler/parse_scheduler; the DiT families ignore them and always run
// flow-match Euler). `label` is the user-facing name; `nn_seed` marks combos
// whose stochastic Brownian tree requires a non-negative seed.
// ---------------------------------------------------------------------------
struct SamplerOption {
    std::string sampler;
    std::string scheduler;   // "" = none / family default
    std::string label;
    bool        nn_seed = false;
};

// family → offered combos.
const std::map<ModelFamily, std::vector<SamplerOption>>& sampler_menu();

// True iff `family` offers a sampler whose name matches `sampler` (normalized
// case/underscore-insensitively, scheduler-agnostic). Each family's pipeline
// calls this to REJECT an incompatible sampler (e.g. DDIM/UniPC on a flow-match
// Anima model) with a clean error instead of silently running something else.
// Unknown family → true (no gate; legacy-safe).
bool sampler_supported(ModelFamily family, const std::string& sampler);

// Canonical form of a sampler name: lowercased, with spaces/dashes/underscores
// dropped and '+' folded to 'p'. Compare against this rather than the raw string
// when a pipeline needs to branch on which integrator was requested, so that
// "Euler", "euler" and "eu-ler" all agree with the menu's canonical name.
std::string normalize_sampler_key(const std::string& s);

// Build a sigma trajectory of length `steps + 1` (with sigma=0 sentinel
// appended). The DDPMSchedule provides the underlying sigma table; any
// zSNR rescaling should already be applied to it. Lives on `device`.
torch::Tensor build_sigmas(SigmaScheduler sched, int steps,
                           const DDPMSchedule& ddpm,
                           torch::Device device);

// Karras (et al. 2022) sigma schedule of length `steps+1` (with sigma=0 appended).
//   sigma_i = ((sigma_max^(1/rho)) + i/(steps-1) * (sigma_min^(1/rho) - sigma_max^(1/rho)))^rho
//   rho = 7
// Exposed because callers (img2img, hires fix) construct it directly from
// the rescaled DDPM bounds.
torch::Tensor karras_sigmas(int steps, double sigma_min, double sigma_max, double rho = 7.0,
                            torch::Device device = torch::kCPU);

// Linspace ("Normal") sigma schedule of length `steps+1`. Picks `steps`
// uniformly-spaced timestep indices from [N-1, 0] and reads them off the
// DDPM sigma table; appends 0. Matches diffusers' "set_timesteps" with
// `timestep_spacing='linspace'`.
torch::Tensor linspace_sigmas(int steps, const DDPMSchedule& ddpm,
                              torch::Device device);

// Rescale a per-timestep sigma schedule so that the terminal SNR is zero
// (alphas_bar at the last timestep ≈ 0, sigma → ~∞). Used by v-pred SDXL
// models like NoobAI-XL-Vpred. Direct port of forge's rescale_zero_terminal_snr_sigmas.
torch::Tensor rescale_zero_terminal_snr_sigmas(const torch::Tensor& sigmas);

// ---------------------------------------------------------------------------
// Samplers — given x_init (scaled by sigmas[0]), a sigma trajectory, and a
// denoise function, walk the trajectory and return x_final.
//
// Naming matches A1111 / sd-webui conventions:
//   EulerA       — Euler ancestral (k-diffusion's `sample_euler_ancestral`).
//                  Stochastic; injects noise per step. Robust default.
//   Euler        — Deterministic Euler (k-diffusion's `sample_euler`).
//                  Same as Euler A with eta=0.
//   Heun         — 2nd-order deterministic. Two denoise calls per step.
//   DPM++ 2M     — 2nd-order deterministic multistep. Re-uses previous
//                  step's denoised — single denoise call per step but
//                  better-than-Euler accuracy.
//   DPM++ 2M SDE — 2M variant with stochastic noise injection (eta*h).
//   DPM++ SDE   — Single-step stochastic DPM++. Two denoise calls per step.
//   DPM++ 2S a   — 2-step ancestral DPM++. Two denoise calls per step,
//                  stochastic.
//   UniPC        — Zhao et al. 2023. Multistep predictor-corrector with
//                  BH2 parameterization. Stateful (history buffer).
//   DDIM         — Faithful port of A1111 / Forge / CompVis DDIM. Uses its own
//                  uniform-discretization timestep schedule (ignoring the
//                  scheduler dropdown, exactly as A1111 does — A1111 routes
//                  DDIM through `sd_samplers_timesteps.py::CompVisSampler`,
//                  not the k-diffusion path), and the canonical CompVis
//                  per-step update (`p_sample_ddim`) with eta defaulting to
//                  0.0 (deterministic). At eta=0 the per-step math is
//                  mathematically equivalent to deterministic Euler at the
//                  same sigmas, but the SCHEDULE differs (and A1111's loop
//                  iterates len(timesteps)-1 times, ending at alpha_cumprod[1]
//                  ≈ 0.029 not at sigma=0), so the trajectory points differ
//                  and the produced image differs — which is the bug an
//                  earlier "alias DDIM to Euler" shortcut introduced.
// ---------------------------------------------------------------------------
enum class Sampler {
    EulerA,
    Euler,
    Heun,
    DPMPP_2M,
    DPMPP_2M_SDE,
    DPMPP_SDE,
    DPMPP_2S_A,
    UniPC,
    DDIM,
};

const char* to_string(Sampler s);
std::optional<Sampler> parse_sampler(const std::string& s);
// (sampler_is_stochastic REMOVED — declared and defined, zero call sites.)

// Build the sigma trajectory for a specific sampler, honoring per-sampler
// schedule overrides that match A1111/Forge. Currently: UniPC always uses its
// own smooth time_uniform schedule (ignoring the scheduler dropdown, exactly
// as A1111 does); every other sampler uses build_sigmas(sched, ...).
torch::Tensor build_sigmas_for_sampler(Sampler s, SigmaScheduler sched, int steps,
                                       const DDPMSchedule& ddpm,
                                       torch::Device device);

// The denoise function signature: takes noisy x and sigma, returns x_denoised.
//   x_in = x / sqrt(sigma^2 + 1)
//   t    = sigma_to_t(sigma)
//   eps  = unet(x_in, t, context, y)
//   x_denoised = x - sigma * eps
using DenoiseFn = std::function<torch::Tensor(const torch::Tensor& x, double sigma)>;

// Per-sampler functions. The dispatcher `sample(...)` below picks the right
// one by enum, but they're exported so callers can wire test harnesses
// directly without going through the enum.
// Deterministic Euler (Karras et al. 2022, Algorithm 2). With s_churn > 0
// the optional churn pass adds stochastic noise per step (k-diff line 123);
// at A1111's defaults (s_churn=0) it's pure Euler and the generator/s_*
// args are unused.
torch::Tensor sample_euler(
    const torch::Tensor& x_init, const torch::Tensor& sigmas,
    const DenoiseFn& denoise,
    at::Generator* generator = nullptr,
    double s_churn = 0.0, double s_tmin = 0.0,
    double s_tmax = std::numeric_limits<double>::infinity(),
    double s_noise = 1.0);

torch::Tensor sample_euler_ancestral(
    const torch::Tensor& x_init, const torch::Tensor& sigmas,
    const DenoiseFn& denoise,
    at::Generator* generator = nullptr,
    double eta = 1.0, double s_noise = 1.0);

// Euler ancestral for RECTIFIED-FLOW models (ComfyUI sample_euler_ancestral_RF):
// re-noises with the alpha-ratio rescale (alpha = 1 - sigma) instead of the
// eps-convention sigma_up, which blows up on a flow-match model. Flow-match only.
torch::Tensor sample_euler_ancestral_rf(
    const torch::Tensor& x_init, const torch::Tensor& sigmas,
    const DenoiseFn& denoise,
    at::Generator* generator = nullptr,
    double eta = 1.0, double s_noise = 1.0);

// ComfyUI's time_snr_shift: a rectified-flow model's sigma at fraction t of its
// schedule under `shift` (ModelSamplingDiscreteFlow.sigma).
double flow_time_shift(double shift, double t);

// ComfyUI's sgm_uniform on ModelSamplingDiscreteFlow(shift): fractions evenly
// spaced from 1 down to flow_time_shift(shift, 1/1000) (sigma_min, the low end
// ComfyUI's timestep(sigma) gives), the last left out, each shifted, then a
// trailing 0. Anima's default schedule (shift 3), MOSS's sgm_uniform (shift 5).
std::vector<double> flow_sgm_uniform_sigmas(int steps, double shift);

// Extended Reverse-time SDE solver for RECTIFIED-FLOW models (ComfyUI
// sample_er_sde). Flow-match-native (half-logSNR via logit; alpha = 1 - sigma).
// max_stage 1/2/3 = Euler / 2nd / 3rd order. Flow-match only.
// first_sigma replaces a first sigma >= 1 (whose logit is infinite); ComfyUI's
// offset_first_sigma_for_snr uses the model's percent_to_sigma(1e-4), which for
// ModelSamplingDiscreteFlow is time_snr_shift(shift, 1 - 1e-4). The replacement
// is also the sigma the first model call sees.
torch::Tensor sample_er_sde_rf(
    const torch::Tensor& x_init, const torch::Tensor& sigmas,
    const DenoiseFn& denoise,
    at::Generator* generator,
    double s_noise, int max_stage, double first_sigma);

// LCM for RECTIFIED-FLOW models (ComfyUI sample_lcm): each step takes the
// model's prediction of the clean sample and noises it afresh to the next sigma
// (x = sigma_next * noise + (1 - sigma_next) * denoised, the CONST model's
// noise_scaling); the last step returns the prediction itself. One model call a
// step. What step-distilled ("turbo") flow models are sampled with: the
// distillation trains the model to land on x0 from any sigma, which this takes
// at face value. Flow-match only.
torch::Tensor sample_lcm_rf(
    const torch::Tensor& x_init, const torch::Tensor& sigmas,
    const DenoiseFn& denoise,
    at::Generator* generator);

// Heun's method (Karras et al. 2022, Algorithm 2). Same churn parameters as
// sample_euler; no-op at A1111's defaults.
torch::Tensor sample_heun(
    const torch::Tensor& x_init, const torch::Tensor& sigmas,
    const DenoiseFn& denoise,
    at::Generator* generator = nullptr,
    double s_churn = 0.0, double s_tmin = 0.0,
    double s_tmax = std::numeric_limits<double>::infinity(),
    double s_noise = 1.0);

torch::Tensor sample_dpmpp_2m(
    const torch::Tensor& x_init, const torch::Tensor& sigmas,
    const DenoiseFn& denoise);

// DPM-Solver++(2M) SDE. Faithful to k-diffusion's sample_dpmpp_2m_sde
// (sampling.py:610-651) with `solver_type='midpoint'` (A1111's default).
// The per-step noise sample MUST be a BrownianTreeNoiseSampler increment for
// byte-identical reproduction with A1111 (k-diff line 618); pass one via
// `noise_sampler`. With `noise_sampler` empty, falls back to per-step plain
// randn (algorithmically a valid SDE step but not seed-equivalent to A1111).
torch::Tensor sample_dpmpp_2m_sde(
    const torch::Tensor& x_init, const torch::Tensor& sigmas,
    const DenoiseFn& denoise,
    at::Generator* generator = nullptr,
    double eta = 1.0, double s_noise = 1.0,
    BrownianNoiseSampler noise_sampler = {});

// DPM-Solver++(SDE) at r=1/2. Same BrownianTreeNoiseSampler requirement
// (k-diff line 546) for A1111-byte-identical output.
torch::Tensor sample_dpmpp_sde(
    const torch::Tensor& x_init, const torch::Tensor& sigmas,
    const DenoiseFn& denoise,
    at::Generator* generator = nullptr,
    double eta = 1.0, double s_noise = 1.0,
    BrownianNoiseSampler noise_sampler = {});

torch::Tensor sample_dpmpp_2s_ancestral(
    const torch::Tensor& x_init, const torch::Tensor& sigmas,
    const DenoiseFn& denoise,
    at::Generator* generator = nullptr,
    double eta = 1.0, double s_noise = 1.0);

torch::Tensor sample_unipc(
    const torch::Tensor& x_init, const torch::Tensor& sigmas,
    const DenoiseFn& denoise,
    int order = 2);

// Faithful A1111/CompVis DDIM step (canonical `p_sample_ddim`), expressed in
// foxburrow's VE / denoise(x, sigma)→x0 interface. Iterates exactly
// `sigmas.size(0) - 1` times — matching A1111's
// `for i in range(len(timesteps) - 1)` — and supports the DDIM stochastic
// schedule via `eta` (CompVis default 0.0 = deterministic, equivalent to
// VE Euler at the same sigmas; eta == 1.0 is full-DDPM noise).
//
// `sigmas` MUST be the DDIM schedule (length N, no trailing zero; see
// `ddim_sigmas`). Length N + 1 with a trailing zero would mis-iterate and
// blow up the eps division at the terminal sigma.
torch::Tensor sample_ddim(
    const torch::Tensor& x_init, const torch::Tensor& sigmas,
    const DenoiseFn& denoise,
    at::Generator* generator = nullptr,
    double eta = 0.0);

// A1111/CompVis DDIM timestep schedule, converted to VE sigmas. Mirrors
//   timesteps = clip(range(0, 1000, 1000//N) + 1, 0, 999)
// from `modules/sd_samplers_timesteps.py::CompVisSampler.get_timesteps`,
// reversed so sigmas are decreasing (high → low noise). Returns a tensor of
// length N (NOT N + 1 — no trailing zero), with the smallest entry equal to
// `ddpm.sigmas[1]` ≈ 0.029 — the alpha_prev[1] = alphas_cumprod[1] landing
// point A1111's `for i in range(len(timesteps) - 1)` loop terminates at.
torch::Tensor ddim_sigmas(int steps, const DDPMSchedule& ddpm,
                          torch::Device device);

// A sigma trajectory's step count (its length less the final sigma). A plain read of the size: a symbol where
// the family binds the step count (sdxl_resource_plan.cpp steps_symbol, PlanRepeatCount), else a key field.
std::int64_t sampler_steps(const torch::Tensor& sigmas);

// Dispatcher: picks the right sample_*() for `s`. For stochastic samplers,
// `generator` controls per-step noise; for deterministic ones (and DDIM
// with eta=0) it's ignored. `s_churn / s_tmin / s_tmax` activate the
// Karras-2022 churn pass on Euler/Heun (k-diff line 123) — A1111 defaults
// are 0 / 0 / +inf / 1.
torch::Tensor sample(
    Sampler s,
    const torch::Tensor& x_init,
    const torch::Tensor& sigmas,
    const DenoiseFn& denoise,
    at::Generator* generator = nullptr,
    double eta = 1.0,
    double s_noise = 1.0,
    double s_churn = 0.0,
    double s_tmin  = 0.0,
    double s_tmax  = std::numeric_limits<double>::infinity());

}  // namespace foxburrow
