#include "foxburrow/stage_decomposer.hpp"

namespace foxburrow {

namespace {
std::unique_ptr<StageDecomposerRegistry>& holder() {
    static std::unique_ptr<StageDecomposerRegistry> p;
    return p;
}
}  // namespace

StageDecomposerRegistry& StageDecomposerRegistry::instance() {
    auto& h = holder();
    if (!h) h.reset(new StageDecomposerRegistry());
    return *h;
}

void StageDecomposerRegistry::reset_for_tests() {
    holder().reset();
}

void StageDecomposerRegistry::register_pipeline(std::shared_ptr<StageDecomposer> p) {
    if (!p) return;
    std::lock_guard lk(mu_);
    by_family_[p->family()] = std::move(p);
}

std::shared_ptr<StageDecomposer> StageDecomposerRegistry::for_family(ModelFamily f) const {
    std::lock_guard lk(mu_);
    auto it = by_family_.find(f);
    return it == by_family_.end() ? nullptr : it->second;
}

}  // namespace foxburrow
