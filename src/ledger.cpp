// ledger.cpp — Ledger core implementation. See the header for the contract.

#include "foxburrow/ledger.hpp"

#include "foxburrow/eviction_market.hpp"

#include <algorithm>

namespace foxburrow::ledger {

namespace {
Bytes align_up(Bytes v, Bytes a) { return (v + a - 1) / a * a; }
}  // namespace

Ledger::Ledger(Bytes capacity, Bytes alignment)
    : capacity_(align_up(capacity, alignment) == capacity
                    ? capacity
                    : capacity / alignment * alignment),
      align_(alignment) {
    // Capacity is truncated to alignment rather than rounded up: the domain
    // must never claim bytes it does not have.
    if (capacity_ > 0) {
        extents_.emplace(0, Record{capacity_, State::Free, {}, 0});
        index_free(0, capacity_);
        free_total_ = capacity_;
    }
}

// ---- tenants --------------------------------------------------------------

TenantId Ledger::create_tenant(std::string name) {
    const TenantId t = next_tenant_++;
    TenantRow row;
    row.name = std::move(name);
    tenants_.emplace(t, std::move(row));
    return t;
}

bool Ledger::rename_tenant(TenantId t, std::string name) {
    auto it = tenants_.find(t);
    if (it == tenants_.end()) return false;
    it->second.name = std::move(name);
    return true;
}

std::optional<std::string> Ledger::tenant_name(TenantId t) const {
    auto it = tenants_.find(t);
    if (it == tenants_.end()) return std::nullopt;
    return it->second.name;
}

void Ledger::set_tenant_owner(TenantId t,
                              std::weak_ptr<const fb::AllocOwner> o) {
    auto it = tenants_.find(t);
    if (it != tenants_.end()) it->second.owner = std::move(o);
}

std::weak_ptr<const fb::AllocOwner> Ledger::tenant_owner(TenantId t) const {
    auto it = tenants_.find(t);
    return it != tenants_.end() ? it->second.owner
                                : std::weak_ptr<const fb::AllocOwner>{};
}

Bytes Ledger::tenant_bytes(TenantId t) const {
    auto it = tenants_.find(t);
    return it == tenants_.end() ? 0 : it->second.bytes;
}

Generation Ledger::generation(TenantId t) const {
    auto it = tenants_.find(t);
    return it == tenants_.end() ? 0 : it->second.gen;
}

void Ledger::mark_refilled(TenantId t) {
    auto it = tenants_.find(t);
    if (it != tenants_.end()) ++it->second.gen;
}

// ---- pins -----------------------------------------------------------------

bool Ledger::pin(TenantId t, const std::string& owner) {
    auto it = tenants_.find(t);
    if (it == tenants_.end()) return false;
    ++it->second.pins[owner];
    ++it->second.pin_total;
    return true;
}

bool Ledger::unpin(TenantId t, const std::string& owner) {
    auto it = tenants_.find(t);
    if (it == tenants_.end()) return false;
    auto po = it->second.pins.find(owner);
    // An unpin by an owner holding no pin is REFUSED, not absorbed. Absorbing
    // it is how a mispaired release once cancelled someone else's protection.
    if (po == it->second.pins.end() || po->second == 0) return false;
    if (--po->second == 0) it->second.pins.erase(po);
    --it->second.pin_total;
    return true;
}

bool Ledger::pinned(TenantId t) const {
    auto it = tenants_.find(t);
    return it != tenants_.end() && it->second.pin_total > 0;
}

std::vector<std::pair<std::string, std::uint32_t>>
Ledger::pin_owners(TenantId t) const {
    std::vector<std::pair<std::string, std::uint32_t>> out;
    auto it = tenants_.find(t);
    if (it == tenants_.end()) return out;
    out.assign(it->second.pins.begin(), it->second.pins.end());
    std::sort(out.begin(), out.end());
    return out;
}

// ---- free-index helpers ---------------------------------------------------

void Ledger::index_free(Offset off, Bytes len) {
    free_by_size_.emplace(len, off);
}

void Ledger::unindex_free(Offset off, Bytes len) {
    auto it = free_by_size_.find({len, off});
    if (it != free_by_size_.end()) free_by_size_.erase(it);
}

void Ledger::detach_from_tenant(Offset off, const Record& r) {
    if (r.tag.tenant == kNoTenant) return;
    auto it = tenants_.find(r.tag.tenant);
    if (it == tenants_.end()) return;
    if (it->second.extents.erase(off) > 0) {
        it->second.bytes -= std::min(it->second.bytes, r.len);
    }
}

void Ledger::release_and_coalesce(Offset off) {
    auto it = extents_.find(off);
    it->second.state = State::Free;
    it->second.tag   = {};
    it->second.event = 0;
    free_total_ += it->second.len;

    // Merge right first, then left, so one pass covers both neighbours.
    auto next = std::next(it);
    if (next != extents_.end() && next->second.state == State::Free) {
        unindex_free(next->first, next->second.len);
        it->second.len += next->second.len;
        extents_.erase(next);
    }
    if (it != extents_.begin()) {
        auto prev = std::prev(it);
        if (prev->second.state == State::Free) {
            unindex_free(prev->first, prev->second.len);
            prev->second.len += it->second.len;
            extents_.erase(it);
            it = prev;
        }
    }
    index_free(it->first, it->second.len);
}

// ---- allocation -----------------------------------------------------------

std::optional<Offset> Ledger::peek_alloc(Bytes bytes) const {
    if (bytes == 0) return std::nullopt;
    bytes = align_up(bytes, align_);
    auto cand = free_by_size_.lower_bound({bytes, 0});
    if (cand == free_by_size_.end()) return std::nullopt;
    return cand->second;
}

std::optional<Offset> Ledger::peek_alloc_directional(Bytes bytes,
                                                     bool low) const {
    if (bytes == 0) return std::nullopt;
    bytes = align_up(bytes, align_);
    if (low) {
        for (const auto& [off, r] : extents_)
            if (r.state == State::Free && r.len >= bytes) return off;
        return std::nullopt;
    }
    for (auto it = extents_.rbegin(); it != extents_.rend(); ++it)
        if (it->second.state == State::Free && it->second.len >= bytes) {
            const Bytes slack = it->second.len - bytes;
            return it->first + (slack / align_) * align_;
        }
    return std::nullopt;
}

std::optional<Offset> Ledger::peek_alloc_window(Bytes bytes, Offset lo,
                                                Offset hi, bool low) const {
    if (bytes == 0 || hi <= lo) return std::nullopt;
    bytes = align_up(bytes, align_);
    hi -= hi % align_;
    lo = align_up(lo, align_);   // an unaligned lo would hand claim() an offset that breaks alloc()'s aligned-by-construction invariant
    std::optional<Offset> best;
    for (const auto& [off, r] : extents_) {
        if (r.state != State::Free) continue;
        const Offset a = std::max<Offset>(off, lo);
        const Offset b = std::min<Offset>(off + r.len, hi);
        if (b <= a || b - a < bytes) continue;
        if (low) return a;                      // first fit from the low edge
        best = a + ((b - a - bytes) / align_) * align_;  // keep highest
    }
    return best;
}

std::optional<Extent> Ledger::alloc(Bytes bytes, const Tag& tag) {
    if (bytes == 0) return std::nullopt;
    bytes = align_up(bytes, align_);

    // Best fit: smallest free extent that holds the request. Offsets are
    // always aligned by construction (capacity and every split are aligned),
    // so no per-candidate alignment probing is needed.
    auto cand = free_by_size_.lower_bound({bytes, 0});
    if (cand == free_by_size_.end()) return std::nullopt;

    const Offset off = cand->second;
    const Bytes  len = cand->first;
    free_by_size_.erase(cand);

    auto it = extents_.find(off);
    if (len > bytes) {
        // Split: tail stays free.
        const Offset tail_off = off + bytes;
        const Bytes  tail_len = len - bytes;
        it->second.len = bytes;
        extents_.emplace(tail_off, Record{tail_len, State::Free, {}, 0});
        index_free(tail_off, tail_len);
    }
    it->second.state = State::Live;
    it->second.tag   = tag;
    it->second.event = 0;
    free_total_ -= bytes;

    if (tag.tenant != kNoTenant) {
        auto t = tenants_.find(tag.tenant);
        if (t != tenants_.end()) {
            t->second.extents.insert(off);
            t->second.bytes += bytes;
        }
    }
    return Extent{off, bytes};
}

std::optional<Extent> Ledger::claim(Offset off, Bytes len, const Tag& tag) {
    if (len == 0 || off + len > capacity_ || off + len < off) return std::nullopt;

    // The free extent containing off. upper_bound gives the first extent
    // STRICTLY after off; its predecessor is the candidate.
    auto it = extents_.upper_bound(off);
    if (it == extents_.begin()) return std::nullopt;
    --it;
    const Offset ext_off = it->first;
    const Bytes  ext_len = it->second.len;
    if (it->second.state != State::Free) return std::nullopt;
    // Full containment. Free extents are always maximally coalesced, so if
    // the range hangs over this extent's end, the overhang is non-free.
    if (off + len > ext_off + ext_len) return std::nullopt;

    unindex_free(ext_off, ext_len);

    // Split into up to three: free head, the claim, free tail.
    if (off > ext_off) {
        it->second.len = off - ext_off;
        index_free(ext_off, it->second.len);
        it = extents_.emplace(off, Record{len, State::Free, {}, 0}).first;
    }
    const Bytes tail = (ext_off + ext_len) - (off + len);
    if (tail > 0) {
        it->second.len = len;
        extents_.emplace(off + len, Record{tail, State::Free, {}, 0});
        index_free(off + len, tail);
    }
    it->second.len   = len;
    it->second.state = State::Live;
    it->second.tag   = tag;
    it->second.event = 0;
    free_total_ -= len;

    if (tag.tenant != kNoTenant) {
        auto t = tenants_.find(tag.tenant);
        if (t != tenants_.end()) {
            t->second.extents.insert(off);
            t->second.bytes += len;
        }
    }
    return Extent{off, len};
}

bool Ledger::free(const Extent& e) {
    auto it = extents_.find(e.off);
    if (it == extents_.end() || it->second.state != State::Live ||
        it->second.len != e.len) {
        return false;
    }
    detach_from_tenant(e.off, it->second);
    release_and_coalesce(e.off);
    return true;
}

bool Ledger::park_free(const Extent& e, EventToken ev) {
    if (ev == 0) return free(e);
    auto it = extents_.find(e.off);
    if (it == extents_.end() || it->second.state != State::Live ||
        it->second.len != e.len) {
        return false;
    }
    detach_from_tenant(e.off, it->second);
    it->second.state = State::Parked;
    it->second.event = ev;
    parked_[ev].insert(e.off);
    return true;
}

Bytes Ledger::settle(EventToken ev) {
    auto it = parked_.find(ev);
    if (it == parked_.end()) return 0;
    Bytes released = 0;
    for (const Offset off : it->second) {
        auto rec = extents_.find(off);
        if (rec == extents_.end() || rec->second.state != State::Parked) continue;
        released += rec->second.len;
        release_and_coalesce(off);
    }
    parked_.erase(it);
    return released;
}

// ---- eviction -------------------------------------------------------------

std::optional<Proof> Ledger::retire_tenant(TenantId t, EventToken ev) {
    auto row = tenants_.find(t);
    if (row == tenants_.end()) return std::nullopt;
    if (row->second.pin_total > 0) return std::nullopt;   // ask pin_owners()

    Proof proof;
    // extents set mutates as we go; walk a copy.
    const std::vector<Offset> offs(row->second.extents.begin(),
                                   row->second.extents.end());
    Bytes parked_bytes = 0;
    for (const Offset off : offs) {
        auto rec = extents_.find(off);
        if (rec == extents_.end() || rec->second.state != State::Live) continue;
        const Bytes len = rec->second.len;
        detach_from_tenant(off, rec->second);
        if (ev == 0) {
            release_and_coalesce(off);
            proof.now += len;
        } else {
            rec->second.state = State::Parked;
            rec->second.event = ev;
            parked_[ev].insert(off);
            parked_bytes += len;
        }
    }
    if (parked_bytes > 0) proof.after.emplace_back(ev, parked_bytes);
    return proof;
}

// ---- queries --------------------------------------------------------------

Bytes Ledger::free_contiguous() const {
    if (free_by_size_.empty()) return 0;
    return free_by_size_.rbegin()->first;
}

bool Ledger::can_fit(Bytes bytes) const {
    return free_contiguous() >= align_up(bytes, align_);
}

Proof Ledger::claimable(Bytes bytes) const {
    Proof p;
    p.now = free_total_;
    if (p.now >= bytes) return p;
    // Parked bytes per event, in token order. Token order is mint order in
    // the binding, which approximates resolution order; the Planner re-prices
    // with real event state anyway.
    std::map<EventToken, Bytes> by_event;
    for (const auto& [ev, offs] : parked_) {
        Bytes b = 0;
        for (const Offset off : offs) {
            auto it = extents_.find(off);
            if (it != extents_.end() && it->second.state == State::Parked) {
                b += it->second.len;
            }
        }
        if (b > 0) by_event[ev] = b;
    }
    Bytes have = p.now;
    for (const auto& [ev, b] : by_event) {
        if (have >= bytes) break;
        p.after.emplace_back(ev, b);
        have += b;
    }
    return p;
}

std::vector<OccRow> Ledger::occupancy() const {
    std::vector<OccRow> out;
    out.reserve(extents_.size());
    for (const auto& [off, r] : extents_) {
        OccRow row;
        row.off   = off;
        row.len   = r.len;
        row.state = r.state == State::Free    ? OccRow::State::Free
                    : r.state == State::Live  ? OccRow::State::Live
                                              : OccRow::State::Parked;
        row.tag   = r.tag;
        row.event = r.event;
        out.push_back(row);
    }
    return out;
}

std::vector<OccRow> Ledger::live_in(Offset off, Bytes len) const {
    std::vector<OccRow> out;
    if (len == 0 || off >= capacity_) return out;
    auto it = extents_.upper_bound(off);
    if (it != extents_.begin()) --it;      // extent containing off, if any
    for (; it != extents_.end() && it->first < off + len; ++it) {
        const Record& r = it->second;
        if (r.state == State::Free) continue;
        if (it->first + r.len <= off) continue;
        OccRow row;
        row.off   = it->first;
        row.len   = r.len;
        row.state = r.state == State::Live ? OccRow::State::Live
                                           : OccRow::State::Parked;
        row.tag   = r.tag;
        row.event = r.event;
        out.push_back(row);
    }
    return out;
}

Ledger::EvictionQuote Ledger::price_eviction(
    Bytes bytes, const std::unordered_map<TenantId, double>& heat) const {
    EvictionQuote q;
    if (bytes == 0) return q;
    // Selection policy lives in market::price_cover — the SAME brain the
    // daemon's residency eviction consults, so "whom do I displace" has one
    // answer everywhere. This wrapper only maps tenant rows to candidates.
    std::vector<TenantId>     ids;
    std::vector<market::Cand> cands;
    for (const auto& [t, row] : tenants_) {
        if (row.pin_total > 0 || row.bytes == 0) continue;
        auto h = heat.find(t);
        const double w = h == heat.end() ? 1.0 : std::max(0.0, h->second);
        ids.push_back(t);
        cands.push_back({row.bytes, w});
    }
    const market::Quote mq = market::price_cover(bytes, cands);
    for (const std::size_t i : mq.picks) q.tenants.push_back(ids[i]);
    q.price  = mq.price;
    q.covers = mq.covers;
    return q;
}

// ---- audit ----------------------------------------------------------------

std::vector<std::string> Ledger::audit() const {
    std::vector<std::string> bad;
    // Partition: extents tile [0, capacity) exactly, in order, no overlap.
    Offset expect = 0;
    Bytes  free_seen = 0;
    const Record* prev = nullptr;
    std::unordered_map<TenantId, Bytes> tenant_seen;
    for (const auto& [off, r] : extents_) {
        if (off != expect) {
            bad.push_back("gap/overlap at offset " + std::to_string(off) +
                          " (expected " + std::to_string(expect) + ")");
        }
        if (r.len == 0) bad.push_back("zero-length extent at " + std::to_string(off));
        if (r.state == State::Free) {
            free_seen += r.len;
            if (free_by_size_.find({r.len, off}) == free_by_size_.end()) {
                bad.push_back("free extent at " + std::to_string(off) +
                              " missing from size index");
            }
            if (prev != nullptr && prev->state == State::Free) {
                bad.push_back("uncoalesced free neighbours before " +
                              std::to_string(off));
            }
        }
        if (r.state == State::Live && r.tag.tenant != kNoTenant) {
            tenant_seen[r.tag.tenant] += r.len;
        }
        expect = off + r.len;
        prev   = &r;
    }
    if (expect != capacity_) {
        bad.push_back("extents cover " + std::to_string(expect) + " of " +
                      std::to_string(capacity_) + " bytes");
    }
    if (free_seen != free_total_) {
        bad.push_back("free_total_ " + std::to_string(free_total_) +
                      " != summed free " + std::to_string(free_seen));
    }
    if (free_by_size_.size() !=
        static_cast<std::size_t>(std::count_if(
            extents_.begin(), extents_.end(),
            [](const auto& kv) { return kv.second.state == State::Free; }))) {
        bad.push_back("free index size mismatch");
    }
    for (const auto& [t, row] : tenants_) {
        const Bytes seen = tenant_seen.count(t) ? tenant_seen.at(t) : 0;
        if (seen != row.bytes) {
            bad.push_back("tenant " + std::to_string(t) + " ('" + row.name +
                          "') accounts " + std::to_string(row.bytes) +
                          " but owns " + std::to_string(seen));
        }
    }
    return bad;
}

}  // namespace foxburrow::ledger
