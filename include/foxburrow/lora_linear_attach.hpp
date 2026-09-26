#pragma once

#include "foxburrow/lora.hpp"
#include "foxburrow/no_init_layers.hpp"

#include <functional>
#include <string>
#include <unordered_set>

namespace foxburrow {

// Attach every adapter in `f` whose stem is NOT in `plain_stems` (the caller
// attached those as low-rank A/B) to the Linear `resolve` returns for it, as a
// full-delta at-output record: LyCORIS LoHa, LoKr, GLoRA, OFT/BOFT, IA3,
// full/diff, LoCon/Tucker and DoRA. Types whose delta depends on the module's
// weight read it through LinearImpl::true_weight_fp32; on a layer stored
// rotated or 4-bit quantised that is unavailable and those modules are
// skipped, counted and named in one warning. Stems `resolve` cannot place add
// to `unmatched`. Returns the modules attached. `tag` prefixes the log lines.
int apply_full_delta_loras(const WeightSource& f, float scale, torch::Device device,
                           c10::ScalarType dtype, const std::unordered_set<std::string>& plain_stems,
                           const std::function<nn::Linear*(const std::string&)>& resolve,
                           const char* tag, int& unmatched);

}  // namespace foxburrow
