#include "foxburrow/home_node_registry.hpp"

#include "foxburrow/event_bus.hpp"
#include "foxburrow/events.hpp"

namespace foxburrow {

HomeNodeRegistry& HomeNodeRegistry::instance() {
    static HomeNodeRegistry r;
    return r;
}

void HomeNodeRegistry::attach(EventBus& bus) {
    bus.subscribe<HostModelHomed>(
        [this](const HostModelHomed& e) { on_homed(e.label, e.node); });
    bus.subscribe<HostModelDropped>(
        [this](const HostModelDropped& e) { on_dropped(e.label); });
}

void HomeNodeRegistry::on_homed(const std::string& label, int node) {
    if (label.empty() || node < 0) return;
    std::lock_guard<std::mutex> lk(mu_);
    map_[label] = node;
}

void HomeNodeRegistry::on_dropped(const std::string& label) {
    std::lock_guard<std::mutex> lk(mu_);
    map_.erase(label);
}

std::optional<int> HomeNodeRegistry::home_of(const std::string& label) const {
    if (label.empty()) return std::nullopt;
    std::lock_guard<std::mutex> lk(mu_);
    auto it = map_.find(label);
    if (it == map_.end()) return std::nullopt;
    return it->second;
}

}  // namespace foxburrow
