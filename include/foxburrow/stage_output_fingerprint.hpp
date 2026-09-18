#pragma once
#include <ATen/core/Tensor.h>
#include <cstddef>
#include <string>
namespace foxburrow {
class Stage;
class Lane;
// Boot-only, after the host domain exists and before lane workers start.
void initialize_stage_output_fingerprints(bool enabled, std::size_t lanes);
class StageOutputFingerprintScope {
public:
    StageOutputFingerprintScope(const Stage&, const Lane&);
    ~StageOutputFingerprintScope();
    StageOutputFingerprintScope(const StageOutputFingerprintScope&) = delete;
    StageOutputFingerprintScope& operator=(const StageOutputFingerprintScope&) = delete;
private:
    const StageOutputFingerprintScope* previous_;
    const Stage& stage_;
    const Lane& lane_;
    friend void fingerprint_stage_output(const std::string&, int, const at::Tensor&);
};
// Called outside the bus mutex, on the publishing thread, before publication.
void fingerprint_stage_output(const std::string& stage, int slot, const at::Tensor&);
}
