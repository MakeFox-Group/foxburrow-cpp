#include "foxburrow/models.hpp"

#include <spdlog/spdlog.h>

namespace foxburrow {

namespace {
std::unique_ptr<Models>& holder() {
    static std::unique_ptr<Models> p;
    return p;
}
}  // namespace

void Models::init() {
    auto& h = holder();
    if (h) return;
    h.reset(new Models());
}

Models& Models::instance() {
    auto& h = holder();
    if (!h) init();
    return *h;
}

void Models::reset_for_tests() {
    holder().reset();
}

void Models::register_factory(ModelSubkind subkind, Factory f) {
    std::lock_guard lk(mu_);
    factories_[subkind] = std::move(f);
}

std::shared_ptr<Model> Models::resolve(const ModelRef& ref) {
    std::lock_guard lk(mu_);
    auto it = cache_.find(ref);
    if (it != cache_.end()) return it->second;

    auto fi = factories_.find(ref.subkind);
    if (fi == factories_.end()) {
        spdlog::debug("Models::resolve: no factory for subkind={} label='{}'",
                      to_string(ref.subkind), ref.label);
        return nullptr;
    }
    auto m = fi->second(ref);
    if (m) cache_[ref] = m;
    return m;
}

std::vector<ModelRef> Models::resident_refs() const {
    std::vector<ModelRef> out;
    std::lock_guard lk(mu_);
    out.reserve(cache_.size());
    for (const auto& [ref, _] : cache_) out.push_back(ref);
    return out;
}

}  // namespace foxburrow
