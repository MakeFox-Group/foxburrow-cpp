#include "foxburrow/demand_tracker.hpp"

#include <algorithm>
#include <cmath>

namespace foxburrow {

namespace {
std::unique_ptr<DemandTracker>& holder() {
    static std::unique_ptr<DemandTracker> p;
    return p;
}
}  // namespace

DemandTracker& DemandTracker::instance() {
    auto& h = holder();
    if (!h) h.reset(new DemandTracker());
    return *h;
}

void DemandTracker::reset_for_tests() {
    holder().reset();
}

void DemandTracker::attach(EventBus& bus) {
    detach();
    bus_ = &bus;
    sub_ = bus.subscribe<DemandUpdated>(
        [this](const DemandUpdated& e) {
            // Treat a DemandUpdated event as if the request was just
            // made `weight` times. This is how bot-side hints
            // multiply into the daemon's local picture.
            //
            // Recorded as ONE weighted entry, never a loop. e.weight comes
            // straight off the wire (upcoming_count in the WS demand message),
            // and this subscriber runs inline on the EventBus's single
            // dispatcher thread — so a loop here turns a peer-supplied integer
            // into that many mutex acquisitions and deque pushes while every
            // other subscriber waits, including the JobDone/JobFailed handlers
            // that release lane slots. Weighted entries decay identically to
            // the duplicates they replace, so the demand curve is unchanged.
            record_request(e.model_ref.label, e.weight);
        });
}

void DemandTracker::detach() {
    if (bus_ && sub_) {
        bus_->unsubscribe(sub_);
        // Drain any dispatch already queued with our [this] callback so it
        // cannot run after detach (queued lambdas snapshot the callback
        // before unsubscribe and run regardless of later detach).
        bus_->flush();
    }
    bus_ = nullptr;
    sub_ = 0;
}

void DemandTracker::record_request(const std::string& label, double weight) {
    if (label.empty()) return;
    // A hint that is negative, NaN or absurd must not enter the window. Demand
    // feeds eviction scoring and the mirror policy, so a poisoned weight skews
    // placement for the whole 15-minute window rather than just wasting time.
    if (!(weight > 0.0)) weight = 1.0;              // also rejects NaN
    weight = std::min(weight, kMaxRecordWeight);
    std::lock_guard lk(mu_);
    auto& q = q_[label];
    q.push_back({std::chrono::steady_clock::now(), weight});
    // Trim expired front entries here so a hot label that is recorded but
    // never queried via demand() can't grow its deque without bound (the
    // only other prune path is demand(), which non-mirrored labels never
    // hit). We just pushed, so q is non-empty and the entry is not erased.
    prune_locked(label, q);
}

void DemandTracker::prune_all() {
    std::lock_guard lk(mu_);
    const auto cutoff = std::chrono::steady_clock::now() - kDemandWindow;
    for (auto it = q_.begin(); it != q_.end(); ) {
        auto& q = it->second;
        while (!q.empty() && q.front().at < cutoff) q.pop_front();
        it = q.empty() ? q_.erase(it) : std::next(it);
    }
}

void DemandTracker::prune_locked(const std::string& label,
                                 std::deque<Entry>& q)
{
    const auto cutoff = std::chrono::steady_clock::now() - kDemandWindow;
    while (!q.empty() && q.front().at < cutoff) q.pop_front();
    if (q.empty()) q_.erase(label);
}

double DemandTracker::demand(const std::string& label) const {
    std::lock_guard lk(const_cast<std::mutex&>(mu_));
    auto it = q_.find(label);
    if (it == q_.end()) return 0.0;
    auto& q = const_cast<std::deque<Entry>&>(it->second);
    const_cast<DemandTracker*>(this)->prune_locked(label, q);
    auto fresh = q_.find(label);
    if (fresh == q_.end()) return 0.0;
    const auto now = std::chrono::steady_clock::now();
    double total = 0.0;
    for (const auto& e : fresh->second) {
        const double age_min =
            std::chrono::duration<double>(now - e.at).count() / 60.0;
        // count * decay — identical to summing `count` separate entries
        // recorded at this instant, which is what the loop used to build.
        total += e.count * std::pow(2.0, -age_min / kHalfLifeMinutes);
    }
    return total;
}

std::vector<std::pair<std::string, double>>
DemandTracker::top(std::size_t n) const {
    std::vector<std::pair<std::string, double>> out;
    {
        std::lock_guard lk(const_cast<std::mutex&>(mu_));
        out.reserve(q_.size());
        for (const auto& [label, _] : q_) {
            out.emplace_back(label, 0.0);
        }
    }
    // Fill demands outside the lock (demand() re-locks; that's fine).
    for (auto& kv : out) kv.second = demand(kv.first);
    std::sort(out.begin(), out.end(),
              [](const auto& a, const auto& b) { return a.second > b.second; });
    if (out.size() > n) out.resize(n);
    return out;
}

std::size_t DemandTracker::tracked_label_count() const {
    std::lock_guard lk(const_cast<std::mutex&>(mu_));
    return q_.size();
}

}  // namespace foxburrow
