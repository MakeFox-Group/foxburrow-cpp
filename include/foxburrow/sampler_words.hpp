#pragma once

// The sampler and sigma-schedule vocabularies (plan DESIGN 9.2 E8): one enum each, one parse and one to_string,
// read by every family. The words follow ComfyUI's canonical names (comfy/samplers.py KSAMPLER_NAMES and
// SCHEDULER_NAMES); beta57 is RES4LYF's Beta(0.5, 0.7). A request carries them parsed (GenerateParams); which
// of them a family runs is the family's own rule (sampler_menu, and each pipeline's schedule).

#include <optional>
#include <string>

namespace foxburrow {

// The integrators. EulerA .. DDIM are the k-diffusion samplers `sample()` dispatches (sampler.hpp, where each
// is described); ErSde, ResMultistep and Lcm are the flow families' own integrators, run by their pipelines.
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
    ErSde,
    ResMultistep,
    Lcm,
};

const char* to_string(Sampler s);
// Any spelling normalize_sampler_key folds ("DPM++ 2M", "dpmpp_2m", "Euler a", "euler_ancestral"); none when the
// word names no sampler (and for the empty word: "not named" is the caller's empty optional).
std::optional<Sampler> parse_sampler(const std::string& s);

// The sigma schedules.
//   Normal     — the DDPM table at uniformly spaced timesteps (A1111's default; aliases default, linear,
//                linspace). A flow family reads it as its own default ladder.
//   Karras     — Karras et al. 2022, rho 7.
//   Beta       — ComfyUI's beta scheduler (H3's beta ladder).
//   Beta57     — Beta(0.5, 0.7) (Anima).
//   Simple     — ComfyUI's uniform-in-t ladder (H3's default).
//   SgmUniform — ComfyUI's sgm_uniform (Anima's default ladder; MOSS's alternative).
//   Ltxv       — the LTXVScheduler formula (aliases ltxvscheduler, ltxv_scheduler).
//   Manual     — LTX's base distilled ladder, the word the bot sends for it.
enum class SigmaScheduler { Normal, Karras, Beta, Beta57, Simple, SgmUniform, Ltxv, Manual };

const char* to_string(SigmaScheduler s);
// Case-, space-, '-'- and '_'-insensitive; none when the word names no schedule (the empty word included).
std::optional<SigmaScheduler> parse_scheduler(const std::string& s);

}  // namespace foxburrow
