#include "foxburrow/v2/pipeline.hpp"

namespace foxburrow::v2 {

namespace {
std::unique_ptr<PipelineRegistry>& holder() {
    static std::unique_ptr<PipelineRegistry> p;
    return p;
}
}  // namespace

PipelineRegistry& PipelineRegistry::instance() {
    auto& h = holder();
    if (!h) h.reset(new PipelineRegistry());
    return *h;
}

void PipelineRegistry::reset_for_tests() {
    holder().reset();
}

void PipelineRegistry::register_pipeline(std::shared_ptr<Pipeline> p) {
    if (!p) return;
    std::lock_guard lk(mu_);
    by_family_[p->family()] = std::move(p);
}

std::shared_ptr<Pipeline> PipelineRegistry::for_family(ModelFamily f) const {
    std::lock_guard lk(mu_);
    auto it = by_family_.find(f);
    return it == by_family_.end() ? nullptr : it->second;
}

}  // namespace foxburrow::v2
