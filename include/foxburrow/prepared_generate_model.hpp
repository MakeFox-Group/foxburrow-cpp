#pragma once

#include "foxburrow/pipeline.hpp"
#include "foxburrow/stage_model_identity.hpp"

#include <mutex>
#include <stdexcept>

namespace foxburrow {

// The job owns the prepared storage. Stages retain immutable metadata and a
// weak publication cell so completed DAG diagnostics do not pin host masters.
class PreparedGenerateModel final : public StageModelIdentity {
public:
    explicit PreparedGenerateModel(ModelRef declared) : declared_(std::move(declared)) {}
    void publish(std::shared_ptr<const PreparedGenerateHost> prepared) {
        if (!prepared) throw std::logic_error("empty host preparation publication");
        std::lock_guard lock(mu_);
        if (const auto old = prepared_.lock(); old && old != prepared)
            throw std::logic_error("host preparation was already published");
        prepared_ = std::move(prepared);
    }
    std::shared_ptr<const PreparedGenerateHost> snapshot() const {
        std::lock_guard lock(mu_);
        return prepared_.lock();
    }
    ModelRef model_ref(const ModelRef& declared) const override { return declared; }
    std::vector<ContentKey> component_keys(const std::vector<ModelSubkind>& components) const override {
        std::vector<ContentKey> keys;
        for (const auto component : components)
            keys.push_back({ModelRef{declared_.family, component, declared_.label}, {}});
        return keys;
    }
private:
    const ModelRef declared_;
    mutable std::mutex mu_;
    std::weak_ptr<const PreparedGenerateHost> prepared_;
};

}  // namespace foxburrow
