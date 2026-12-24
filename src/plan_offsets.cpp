#include "foxburrow/plan_offsets.hpp"

#include "foxburrow/lru_map.hpp"

#include <spdlog/fmt/fmt.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <bit>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>

namespace foxburrow::plan {

namespace {

constexpr std::uint32_t kRoot = 0;

std::size_t checked_product(std::size_t a, std::size_t b) {
    if (a && b > std::numeric_limits<std::size_t>::max() / a) throw std::range_error("plan offsets: bytes overflow");
    return a * b;
}

std::size_t checked_sum(std::size_t a, std::size_t b) {
    if (b > std::numeric_limits<std::size_t>::max() - a) throw std::range_error("plan offsets: bytes overflow");
    return a + b;
}

// One item the stage's axis packs (decision 10d): a home instance class (times its multiplicity) or one copy of a
// carried class. Its lifetime is its image: spans of axis positions (inclusive), in every placement of its body.
struct Item {
    std::size_t bytes = 0;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> spans;
    std::size_t offset = 0;
    std::uint32_t birth = 0;  // (pack's: its earliest span, set once before the sort)
};

// The placed items' spans by time, for the meeting query: a placed span [lo, hi] meets a query span [ql, qh]
// exactly when it contains ql (a stabbing query) or its lo lies in (ql, qh] (a range query on starts), never both,
// so each meeting span is reported once per query span, in O(log + reported) (the interval tree's decomposition,
// de Berg et al., Computational Geometry 3rd ed., 10.1; the stabbing half by its segment tree, 10.3). Positions are
// cut indices (the elementary intervals between every span's ends, found by one array over the axis, no sort): the
// stabbing half an iterative segment tree over them (leaves at base + i: a span's canonical nodes by the
// bottom-up loop, disjoint, so a leaf-to-root walk meets each containing span once); the starts per cut, with a
// bitset of the cuts holding a placed start, scanned a word at a time. Every span is known before packing, so the
// tree's and the starts' lists are flat arrays sized by a counting pass (CSR), filled as items are placed: a
// report reads contiguous item numbers. Zero-byte items are not indexed (pack gives them no place to find).
// Measured 12-20 against the 256 time buckets before (an item visited once per bucket its life covered, every
// pair a bucket held tested): an SDXL denoise simulation of 3,360 items 300 ms, an H3 decode of 61,123 sized
// items and 236,697 spans (imaged in 8 placements each) 720 ms; linked entries cost 58 ns a report in misses, a
// range visit of the tree alone reported a meeting item once per canonical node.
class SpanIndex {
public:
    // `items` numbered by position; spans sorted and merged; those of zero bytes left out
    explicit SpanIndex(const std::vector<Item*>& items) : first_(items.size() + 1, 0) {
        std::uint64_t end = 0;
        for (const auto* item : items)
            if (item->bytes && !item->spans.empty()) end = std::max<std::uint64_t>(end, item->spans.back().second);
        // (one entry per axis position up to the last span's end + 1: the axis lay() builds is the program times
        //  the slots of the loops above each body, at most the every-pass replay's own length; take_position only
        //  keeps it below the uint32 range)
        std::vector<std::uint32_t> cut(static_cast<std::size_t>(end) + 2, 0);
        for (const auto* item : items)
            if (item->bytes)
                for (const auto& [lo, hi] : item->spans) cut[lo] = cut[std::size_t{hi} + 1] = 1;
        std::uint32_t cuts = 0;
        for (auto& c : cut)
            if (c) c = cuts++;
        base_ = std::bit_ceil(std::max<std::size_t>(1, cuts));
        for (std::size_t n = 0; n < items.size(); ++n) {
            first_[n] = static_cast<std::uint32_t>(spans_.size());
            if (!items[n]->bytes) continue;
            for (const auto& [lo, hi] : items[n]->spans) spans_.emplace_back(cut[lo], cut[std::size_t{hi} + 1]);
        }
        first_.back() = static_cast<std::uint32_t>(spans_.size());
        std::vector<std::uint32_t> node_count(2 * base_, 0), start_count(cuts, 0);
        for (const auto& [l, r] : spans_) {
            canonical(l, r, [&](std::size_t node) { ++node_count[node]; });
            ++start_count[l];
        }
        node_items_.resize(offsets(node_count, node_));
        start_items_.resize(offsets(start_count, start_));
        started_.assign((cuts + 63) / 64, 0);
    }
    void insert(std::uint32_t number) {
        for (auto s = first_[number]; s < first_[number + 1]; ++s) {
            const auto [l, r] = spans_[s];
            canonical(l, r, [&](std::size_t node) { node_items_[node_[node].second++] = number; });
            start_items_[start_[l].second++] = number;
            started_[l / 64] |= std::uint64_t{1} << (l % 64);
        }
    }
    // f(other) once per (span of item `number`, placed span meeting it)
    template <class F>
    void meeting(std::uint32_t number, F&& f) const {
        for (auto s = first_[number]; s < first_[number + 1]; ++s) {
            const auto [l, r] = spans_[s];
            // (spans containing l: the canonical nodes on its leaf's way to the root)
            for (auto node = base_ + l; node; node >>= 1)
                for (auto e = node_[node].first; e < node_[node].second; ++e) f(node_items_[e]);
            // (spans starting in (l, r): the started cuts there, a bitset word at a time)
            for (std::size_t at = std::size_t{l} + 1; at < r;) {
                const auto word = started_[at / 64] >> (at % 64);
                if (!word) { at = (at / 64 + 1) * 64; continue; }
                at += static_cast<std::size_t>(std::countr_zero(word));
                if (at >= r) break;
                for (auto e = start_[at].first; e < start_[at].second; ++e) f(start_items_[e]);
                ++at;
            }
        }
    }

private:
    std::size_t base_ = 1;
    std::vector<std::uint32_t> first_;                                  // per item: its first span (CSR)
    std::vector<std::pair<std::uint32_t, std::uint32_t>> spans_;        // [l, r) in cut indices
    // per tree node and per cut, [begin, fill) of its items (CSR, filled as items are placed; the two in one 8-byte
    //  pair: the stabbing walk's one load per level): a node's canonical spans, a cut's starting spans
    std::vector<std::pair<std::uint32_t, std::uint32_t>> node_, start_;
    std::vector<std::uint32_t> node_items_, start_items_;
    std::vector<std::uint64_t> started_;                                // per cut: a placed start there

    // `part` per count: [its prefix sum, the same] (begin, an empty fill); returns the total
    static std::size_t offsets(const std::vector<std::uint32_t>& count,
                               std::vector<std::pair<std::uint32_t, std::uint32_t>>& part) {
        part.resize(count.size());
        std::uint64_t total = 0;
        for (std::size_t i = 0; i < count.size(); ++i) {
            part[i] = {static_cast<std::uint32_t>(total), static_cast<std::uint32_t>(total)};
            total += count[i];
            if (total >= std::numeric_limits<std::uint32_t>::max())
                throw std::range_error("plan offsets: too many span entries");
        }
        return static_cast<std::size_t>(total);
    }
    // [l, r)'s canonical nodes, bottom-up
    template <class F>
    void canonical(std::size_t l, std::size_t r, F&& f) const {
        for (l += base_, r += base_; l < r; l >>= 1, r >>= 1) {
            if (l & 1) f(l++);
            if (r & 1) f(--r);
        }
    }
};

// Greedy by size, ties by birth (E23 decision 1): each item at the lowest offset clear of every placed item whose
// spans meet its own, those the SpanIndex finds. The gap is then found over the items it meets in offset order:
// their offsets sorted when they are few, or the placed items walked in offset order when sorting would cost more
// than that walk (a stage whose items are nearly all alive at once meets every placed item: sorting them per item
// made its packing n^2 log n, 458 ms for one SDXL denoise simulation of 3,360 items, 12-20); the walk's order a
// sorted array, the items placed since the last walk merged into it then (a tree's nodes chased cost more). A
// zero-byte item has offset 0: it takes no bytes, so no place is checked for it (the checker returns before its
// test), and as the smallest it came last, meeting nearly every placed item (34M of the H3 decode's 38M reports).
// Returns the extent.
std::size_t pack(std::vector<Item*>& items) {
    for (auto* item : items) {
        // (an image's spans come in time order per placement, not in axis order across them: sorted and merged once)
        auto& spans = item->spans;
        std::sort(spans.begin(), spans.end());
        std::size_t kept = 0;
        for (std::size_t i = 0; i < spans.size(); ++i) {
            // (an inverted span is a defect of the image, reported: the index addresses the axis by both ends)
            if (spans[i].first > spans[i].second)
                throw std::logic_error("plan offsets: an image span ends before it begins");
            if (kept && spans[i].first <= std::uint64_t{spans[kept - 1].second} + 1)
                spans[kept - 1].second = std::max(spans[kept - 1].second, spans[i].second);
            else
                spans[kept++] = spans[i];
        }
        spans.resize(kept);
        item->birth = spans.empty() ? std::numeric_limits<std::uint32_t>::max() : spans.front().first;
    }
    std::stable_sort(items.begin(), items.end(), [](const Item* a, const Item* b) {
        return a->bytes != b->bytes ? a->bytes > b->bytes : a->birth < b->birth;
    });
    if (items.size() >= std::numeric_limits<std::uint32_t>::max())
        throw std::range_error("plan offsets: too many items");
    SpanIndex index(items);
    // (per item number, dense: its bytes and offset; the meeting marks a bitset, cleared after each item by its
    //  meeting list: a report reads L1, not the item)
    std::vector<std::size_t> size(items.size()), offset(items.size(), 0);
    for (std::size_t i = 0; i < items.size(); ++i) size[i] = items[i]->bytes;
    std::vector<std::uint64_t> met((items.size() + 63) / 64, 0);
    const auto is_met = [&](std::uint32_t n) { return (met[n / 64] >> (n % 64)) & 1; };
    std::vector<std::uint32_t> meeting;
    std::vector<std::pair<std::size_t, std::size_t>> busy;
    std::vector<std::pair<std::size_t, std::uint32_t>> order, recent;   // (placed: by offset, and since the walk)
    std::size_t extent = 0;
    for (std::uint32_t number = 0; number < items.size(); ++number) {
        const auto bytes = size[number];
        if (!bytes) {
            items[number]->offset = 0;
            continue;
        }
        meeting.clear();
        index.meeting(number, [&](std::uint32_t other) {
            if (is_met(other)) return;
            met[other / 64] |= std::uint64_t{1} << (other % 64);
            meeting.push_back(other);
        });
        std::size_t at = 0;
        const auto gap = [&](std::size_t lo, std::size_t hi) {
            if (lo >= checked_sum(at, bytes)) return false;
            at = std::max(at, hi);
            return true;
        };
        const auto placed = order.size() + recent.size();
        if (meeting.size() * static_cast<std::size_t>(std::bit_width(meeting.size())) > placed) {
            if (!recent.empty()) {
                std::sort(recent.begin(), recent.end());
                const auto mid = static_cast<std::ptrdiff_t>(order.size());
                order.insert(order.end(), recent.begin(), recent.end());
                std::inplace_merge(order.begin(), order.begin() + mid, order.end());
                recent.clear();
            }
            for (const auto& [lo, other] : order)
                if (is_met(other) && !gap(lo, lo + size[other])) break;
        } else {
            busy.clear();
            for (const auto other : meeting) busy.emplace_back(offset[other], offset[other] + size[other]);
            std::sort(busy.begin(), busy.end());
            for (const auto& [lo, hi] : busy)
                if (!gap(lo, hi)) break;
        }
        for (const auto other : meeting) met[other / 64] &= ~(std::uint64_t{1} << (other % 64));
        offset[number] = at;
        items[number]->offset = at;
        extent = std::max(extent, checked_sum(at, bytes));
        recent.emplace_back(at, number);
        index.insert(number);
    }
    return extent;
}

class Planner {
public:
    Planner(const PlanVariant& v, std::uint32_t sim, const std::function<std::size_t(std::uint32_t)>& bytes,
            const std::function<std::int64_t(std::uint32_t)>& count)
        : v_(v), p_(v.program()), sim_(sim), bytes_(bytes), count_(count) {}

    std::optional<OffsetPlan> run() {
        index();
        walk(kRoot);   // the reached bodies, their frees resolved into rules and items
        if (!any_) return std::nullopt;
        plan_.sim = sim_;
        complete_rules();
        lay(kRoot);    // the stage's one axis (decision 10d)
        plan_.region = place();
        return std::move(plan_);
    }

private:
    const PlanVariant& v_;
    const Program& p_;
    std::uint32_t sim_;
    const std::function<std::size_t(std::uint32_t)>& bytes_;
    const std::function<std::int64_t(std::uint32_t)>& count_;
    OffsetPlan plan_;
    bool any_ = false;

    // structure
    std::vector<std::uint32_t> body_loop_, body_depth_;   // per body: its loop node (none for the root), depth
    std::vector<std::uint32_t> loop_body_, loop_op_;      // per loop node: its parent body, its op position there
    std::vector<std::uint32_t> site_body_, site_op_;      // per site
    std::vector<std::vector<std::uint32_t>> body_sites_;  // per body: its sites by ordinal
    std::vector<std::vector<std::uint32_t>> site_loops_;  // per site: its enclosing loop nodes, outermost first
    std::vector<std::uint8_t> reached_;
    std::map<std::uint32_t, std::int64_t> counts_;
    std::uint32_t trailing_ = 0;   // (the root's position after this simulation's last own op: walk)
    std::vector<std::int8_t> loop_own_;   // (per loop: -1 unread, else whether it holds an own op of this simulation)
    int capturing_sims_ = -1;   // (the program's capturing simulations, counted once)
    int capturing_sims() {
        if (capturing_sims_ < 0) {
            capturing_sims_ = 0;
            for (const auto& body : p_.sims) capturing_sims_ += body.capture ? 1 : 0;
        }
        return capturing_sims_;
    }
    // An op of this simulation's own for the trailing position: its allocation, a loop holding one (nested loops'
    // included), or -- in a program that captures one simulation only -- an operator use.
    bool own_op(const ProgramOp& op) {
        if (op.kind == ProgramOp::Kind::Alloc) return p_.sites.at(op.a).sim == sim_;
        // (an operator use: in a program that captures ONE simulation, its own -- the old rule exactly; in one that
        //  captures several, nobody's: a use's drafts do not say which simulation made it (a copied draft -- H3's
        //  streamed alternatives copy the resident one -- lists every use of the scope it copied), and a
        //  simulation's uses precede the allocations they write, so its last own allocation or loop is past them)
        if (op.kind == ProgramOp::Kind::Use) return capturing_sims() <= 1;
        if (op.kind != ProgramOp::Kind::Loop) return false;
        if (loop_own_.empty()) loop_own_.assign(p_.loops.size(), -1);
        auto& own = loop_own_.at(op.a);
        if (own < 0) {
            own = 0;
            for (const auto b : p_.loops.at(op.a).bodies) {
                for (const auto& inner : p_.bodies.at(b))
                    if (own_op(inner)) {
                        own = 1;
                        break;
                    }
                if (own) break;
            }
        }
        return own != 0;
    }
    std::vector<std::vector<std::pair<std::int64_t, std::int64_t>>> running_;   // (passes_running's, per loop)
    std::vector<std::uint8_t> running_made_;

    // A time inside a body, from that body down: per loop on the way, its op and the pass; the op last (pass -1).
    struct Step {
        std::uint32_t op = 0;
        std::int64_t pass = -1;
    };
    // The home classes: the body they live in, their earliest making and latest free from that body down.
    struct Home {
        std::uint32_t site = 0;
        std::size_t rule = 0;
        std::uint32_t body = 0;
        std::vector<Step> made, freed;
        std::unique_ptr<Item> item;
    };
    std::vector<Home> homes_;
    // per loop: its carried classes (the site, its rule, the free that ends them, k)
    struct Carried {
        std::uint32_t site = 0;
        std::size_t rule = 0;
        std::uint32_t free_body = 0, free_op = 0;
        std::int64_t k = 0;
    };
    std::vector<std::vector<Carried>> rotating_rules_;
    std::vector<std::uint64_t> covered_;   // per site: instances its rules cover

    std::int64_t count(std::uint32_t node) {
        const auto it = counts_.find(node);
        if (it != counts_.end()) return it->second;
        const auto n = count_(node);
        if (n < 0) throw std::logic_error("plan offsets: a negative loop count");
        counts_.emplace(node, n);
        return n;
    }

    std::uint32_t loop_at(std::uint32_t body, std::uint32_t ordinal) const {
        const auto& start = v_.loop_start();
        const auto begin = start.at(body), end = start.at(body + 1);
        if (ordinal >= end - begin) throw std::logic_error("plan offsets: a reference names a loop its body lacks");
        return v_.body_loops()[begin + ordinal];
    }

    void index() {
        const auto bodies = p_.bodies.size();
        body_loop_.assign(bodies, kNoIndex);
        body_depth_.assign(bodies, 0);
        loop_body_.assign(p_.loops.size(), kNoIndex);
        loop_op_.assign(p_.loops.size(), 0);
        site_body_.assign(p_.sites.size(), kNoIndex);
        site_op_.assign(p_.sites.size(), 0);
        body_sites_.assign(bodies, {});
        reached_.assign(bodies, 0);
        laid_of_body_.assign(bodies, {});
        rotating_rules_.resize(p_.loops.size());
        running_.assign(p_.loops.size(), {});
        running_made_.assign(p_.loops.size(), 0);
        geometry_.resize(p_.loops.size());
        laid_of_loop_.assign(p_.loops.size(), {});
        plan_.rules.assign(p_.sites.size(), {});
        site_loops_.assign(p_.sites.size(), {});
        covered_.assign(p_.sites.size(), 0);
        for (std::uint32_t b = 0; b < bodies; ++b) {
            const auto& ops = p_.bodies[b];
            for (std::uint32_t j = 0; j < ops.size(); ++j) {
                if (ops[j].kind == ProgramOp::Kind::Alloc) {
                    site_body_.at(ops[j].a) = b;
                    site_op_[ops[j].a] = j;
                    body_sites_[b].push_back(ops[j].a);
                } else if (ops[j].kind == ProgramOp::Kind::Loop) {
                    loop_body_.at(ops[j].a) = b;
                    loop_op_[ops[j].a] = j;
                    for (const auto child : p_.loops[ops[j].a].bodies) body_loop_.at(child) = ops[j].a;
                }
            }
        }
        // depths, root down (a body's loop is in a body made before it is read: walk up each)
        for (std::uint32_t b = 0; b < bodies; ++b) {
            std::uint32_t depth = 0;
            for (auto at = b; body_loop_[at] != kNoIndex; at = loop_body_[body_loop_[at]]) ++depth;
            body_depth_[b] = depth;
        }
        for (std::uint32_t s = 0; s < p_.sites.size(); ++s) {
            if (site_body_[s] == kNoIndex) continue;
            auto& chain = site_loops_[s];
            for (auto at = site_body_[s]; body_loop_[at] != kNoIndex; at = loop_body_[body_loop_[at]])
                chain.push_back(body_loop_[at]);
            std::reverse(chain.begin(), chain.end());
        }
    }

    // The body at `depth` above `body` (its ancestor), and the op in that ancestor holding `body`'s subtree.
    // (the program's invariants, checked: a reference's depth beyond its body's, or a body not under the ancestor
    //  asked, is a defect of the program said as one, never an index past a table)
    std::uint32_t ancestor(std::uint32_t body, std::uint32_t depth) const {
        if (body_depth_.at(body) < depth) throw std::logic_error("plan offsets: an ancestor deeper than its body");
        while (body_depth_[body] > depth) body = loop_body_.at(body_loop_.at(body));
        return body;
    }
    // The time of op `op` of `body` seen from `from` (an ancestor body): per loop on the way down, its op in the
    // body above and the pass `pass(loop, the loop's body on the way)` asks; the op last.
    template <class Pass>
    std::vector<Step> path(std::uint32_t from, std::uint32_t body, std::uint32_t op, Pass pass) {
        std::vector<Step> out{{op, -1}};
        for (auto at = body; at != from;) {
            const auto loop = body_loop_.at(at);
            if (loop == kNoIndex) throw std::logic_error("plan offsets: a body outside the ancestor asked");
            out.push_back({loop_op_.at(loop), pass(loop, at)});
            at = loop_body_.at(loop);
        }
        std::reverse(out.begin(), out.end());
        return out;
    }
    // A free's latest time from `from`: the last pass running its body at each loop on the way.
    std::vector<Step> last_free(std::uint32_t from, std::uint32_t body, std::uint32_t op) {
        return path(from, body, op, [&](std::uint32_t loop, std::uint32_t at) {
            const auto range = passes_running(loop, at);
            if (range.first > range.second) throw std::logic_error("plan offsets: a free in a body no pass runs");
            return range.second;
        });
    }
    // A class's earliest making from `from`: the first pass of its range at each loop on the way (`passes` per
    // loop of the site, outermost first).
    std::vector<Step> first_making(std::uint32_t from, std::uint32_t site,
                                   const std::vector<std::pair<std::int64_t, std::int64_t>>& passes) {
        return path(from, site_body_[site], site_op_[site], [&](std::uint32_t, std::uint32_t at) {
            return passes.at(body_depth_[at] - 1).first;
        });
    }

    // The passes of loop `node` that run `body` (one of its bodies), as a range [first, last] (empty: first > last).
    // (a loop's ranges made once, for all its bodies, by one look at its head, tail and middle passes: asked per
    //  free and per target, a loop with no middle -- every pass a head pass -- cost its count per ask, 12-20)
    std::pair<std::int64_t, std::int64_t> passes_running(std::uint32_t node, std::uint32_t body) {
        const auto& loop = p_.loops[node];
        auto& ranges = running_.at(node);
        if (!running_made_[node]) {
            const auto n = count(node);
            ranges.assign(loop.bodies.size(), {std::numeric_limits<std::int64_t>::max(), -1});
            const auto consider = [&](std::int64_t pass) {
                if (pass < 0 || pass >= n) return;
                const auto b = loop_body_for(loop, pass, n);
                const auto it = std::find(loop.bodies.begin(), loop.bodies.end(), b);
                if (it == loop.bodies.end()) throw std::logic_error("plan offsets: a pass runs a body not its loop's");
                auto& [first, last] = ranges[static_cast<std::size_t>(it - loop.bodies.begin())];
                first = std::min(first, pass);
                last = std::max(last, pass);
            };
            const auto head = static_cast<std::int64_t>(loop.head), tail = static_cast<std::int64_t>(loop.tail);
            for (std::int64_t pass = 0; pass < std::min(head, n); ++pass) consider(pass);
            for (std::int64_t pass = std::max<std::int64_t>(head, n - tail); pass < n; ++pass) consider(pass);
            if (loop.has_middle && n - tail > head) { consider(head); consider(n - tail - 1); }
            running_made_[node] = 1;   // (made: a throw above leaves it to be made again, never half made)
        }
        const auto it = std::find(loop.bodies.begin(), loop.bodies.end(), body);
        if (it == loop.bodies.end()) return {std::numeric_limits<std::int64_t>::max(), -1};
        return ranges[static_cast<std::size_t>(it - loop.bodies.begin())];
    }

    void walk(std::uint32_t body) {
        reached_[body] = 1;
        const auto& ops = p_.bodies[body];
        if (body == kRoot) {
            // (the root's trailing frees FOR THIS SIMULATION: after its last own op -- an allocation of its, or a
            //  loop holding one -- the stage's end: its outputs dropped after its trace finished, and the last
            //  op's inputs and any tail temporaries (a decode's last feature map, a list of chunks a final cat
            //  read: E34), all alive past the program at run; every instance they free is to_end, the pool's,
            //  summed in kept_to_end. Another simulation's ops after it --
            //  H3 text's per-layer streaming-size scopes traced after the streamed forward -- never hide them: the
            //  position counted over every op put the forward's outputs in the region, held past the pool at
            //  run, 9.6 (c8))
            trailing_ = static_cast<std::uint32_t>(ops.size());
            while (trailing_ > 0 && !own_op(ops[trailing_ - 1])) --trailing_;
        }
        for (std::uint32_t j = 0; j < ops.size(); ++j) {
            const auto& op = ops[j];
            switch (op.kind) {
                case ProgramOp::Kind::Alloc:
                    if (p_.sites.at(op.a).sim == sim_) any_ = true;
                    break;
                case ProgramOp::Kind::Free:
                case ProgramOp::Kind::FreeRange:
                    resolve_free(body, j, p_.refs.at(op.a));
                    break;
                case ProgramOp::Kind::Loop: {
                    const auto node = op.a;
                    std::vector<std::uint32_t> seen;
                    const auto n = count(node);
                    const auto& loop = p_.loops[node];
                    for (std::int64_t pass = 0; pass < n; ++pass) {
                        const auto b = loop_body_for(loop, pass, n);
                        if (std::find(seen.begin(), seen.end(), b) == seen.end()) { seen.push_back(b); walk(b); }
                        // (the middle's passes run one body: jump to the tail)
                        if (loop.has_middle && pass == static_cast<std::int64_t>(loop.head) &&
                            n - static_cast<std::int64_t>(loop.tail) > pass + 1)
                            pass = n - static_cast<std::int64_t>(loop.tail) - 1;
                    }
                    break;
                }
                case ProgramOp::Kind::Use:
                    break;
            }
        }
    }

    // One target of a free: the allocation's body at each level, and the passes per level it covers.
    struct Target {
        std::uint32_t body = kRoot;
        std::vector<std::pair<std::int64_t, std::int64_t>> passes;   // per level of the allocation
    };

    // A free at (body F, op j) of `ref`: its targets, their home, their rules and items.
    void resolve_free(std::uint32_t free_body, std::uint32_t op, const ProgramRef& ref) {
        const auto levels = static_cast<std::uint32_t>(ref.levels.size());
        const auto shared = ref.shared;
        const bool carried = shared > 0 && ref.levels[shared - 1].kind == LevelRef::Kind::Rel;
        // The targets through the shared levels: the free's own bodies (Same), the last one possibly another
        // body of its loop (Rel k: the passes k back of the passes running the free's body there).
        std::vector<Target> targets(1);
        for (std::uint32_t d = 1; d <= shared; ++d) {
            const auto mine = ancestor(free_body, d);
            const auto node = body_loop_.at(mine);
            if (node == kNoIndex) throw std::logic_error("plan offsets: a shared level above the root");
            const auto [first, last] = passes_running(node, mine);
            if (first > last) return;   // (not reached at these counts)
            if (d < shared || !carried) {
                for (auto& t : targets) { t.body = mine; t.passes.emplace_back(first, last); }
                continue;
            }
            const auto k = ref.levels[d - 1].k;
            std::vector<Target> next;
            for (const auto& t : targets) {
                // every body of the loop whose passes meet [first - k, last - k]
                const auto lo = std::max<std::int64_t>(0, first - k), hi = last - k;
                if (lo > hi) continue;
                for (const auto b : p_.loops[node].bodies) {
                    const auto [bf, bl] = passes_running(node, b);
                    const auto f = std::max(bf, lo), l = std::min(bl, hi);
                    if (f > l) continue;
                    auto copy = t;
                    copy.body = b;
                    copy.passes.emplace_back(f, l);
                    next.push_back(std::move(copy));
                }
            }
            targets = std::move(next);
        }
        // Below the shared levels: into the target body's loops at the referenced passes.
        for (std::uint32_t i = shared; i < levels; ++i) {
            const auto& level = ref.levels[i];
            std::vector<Target> next;
            for (const auto& t : targets) {
                const auto node = loop_at(t.body, level.loop);
                const auto n = count(node);
                std::int64_t first, last;
                switch (level.kind) {
                    case LevelRef::Kind::FromStart: first = last = level.k; break;
                    case LevelRef::Kind::FromEnd: first = last = n - 1 - level.k; break;
                    case LevelRef::Kind::RangeAsc: case LevelRef::Kind::RangeDesc:
                        first = level.k; last = n - 1 - level.k2; break;
                    default: throw std::logic_error("plan offsets: a shared level below the shared ones");
                }
                if (first > last || first < 0 || last >= n) continue;
                for (const auto b : p_.loops[node].bodies) {
                    const auto [bf, bl] = passes_running(node, b);
                    const auto f = std::max(bf, first), l = std::min(bl, last);
                    if (f > l) continue;
                    auto copy = t;
                    copy.body = b;
                    copy.passes.emplace_back(f, l);
                    next.push_back(std::move(copy));
                }
            }
            targets = std::move(next);
        }
        for (const auto& t : targets) {
            const auto& sites = body_sites_.at(t.body);
            if (ref.ordinal >= sites.size())
                throw std::logic_error("plan offsets: a reference past its body's allocations");
            const auto site = sites[ref.ordinal];
            if (p_.sites[site].sim != sim_) continue;
            add_rule(site, t, free_body, op, shared, carried ? ref.levels[shared - 1].k : 0);
        }
    }

    // The instances below `depth` (levels depth.. of the site's): how many, the product of the ranges' widths.
    static std::size_t multiplicity(const std::vector<std::pair<std::int64_t, std::int64_t>>& passes,
                                    std::size_t from) {
        std::size_t m = 1;
        for (auto i = from; i < passes.size(); ++i)
            m = checked_product(m, static_cast<std::size_t>(passes[i].second - passes[i].first + 1));
        return m;
    }

    // `carried`: 0, else the k of a free k passes after the making (Rel k at depth `shared`).
    void add_rule(std::uint32_t site, const Target& t, std::uint32_t free_body, std::uint32_t op,
                  std::uint32_t shared, std::int64_t carried) {
        OffsetRule rule;
        rule.passes = t.passes;
        rule.unit = bytes_(site);
        auto& rules = plan_.rules[site];
        covered_[site] += multiplicity(t.passes, 0);
        if (carried == 0) {
            // home: the body at depth `shared` holding both
            const auto home = ancestor(free_body, shared);
            rule.kind = OffsetRule::Kind::Home;
            rule.depth = shared;
            rule.to_end = free_body == kRoot && op >= trailing_;
            if (rule.to_end && p_.sites[site].kept_own())
                plan_.kept_to_end = checked_sum(plan_.kept_to_end,
                                                checked_product(rule.unit, multiplicity(t.passes, 0)));
            Home h;
            h.site = site;
            h.body = home;
            h.made = first_making(home, site, t.passes);
            h.freed = last_free(home, free_body, op);
            h.item = std::make_unique<Item>();
            h.item->bytes = checked_product(rule.unit, multiplicity(t.passes, shared));
            rules.push_back(std::move(rule));
            h.rule = rules.size() - 1;
            homes_.push_back(std::move(h));
            return;
        }
        // carried k passes: laid on the axis by place() (its copies and their offsets; one item set per class,
        // since two classes of one site alive in one pass number each from its own range)
        const auto node = site_loops_[site].at(shared - 1);
        rule.kind = OffsetRule::Kind::Rotating;
        rule.depth = shared;
        rule.stride = checked_product(rule.unit, multiplicity(t.passes, shared));
        rules.push_back(std::move(rule));
        rotating_rules_[node].push_back({site, rules.size() - 1, free_body, op, carried});
    }

    // Sites with instances no free covers (never freed: outputs, or kept to the stage's end) get a home at the
    // root for every instance, alive from their making to the root's end.
    void complete_rules() {
        for (std::uint32_t site = 0; site < p_.sites.size(); ++site) {
            if (site_body_[site] == kNoIndex || !reached_[site_body_[site]] || p_.sites[site].sim != sim_) continue;
            OffsetRule rule;
            std::size_t total = 1;
            for (const auto node : site_loops_[site]) {
                // (the site's body is set: checked above)
                const auto range = passes_running(node, body_on_path(site, node));
                if (range.first > range.second) { total = 0; break; }
                rule.passes.push_back(range);
                total = checked_product(total, static_cast<std::size_t>(range.second - range.first + 1));
            }
            if (total == 0 || covered_[site] >= total) continue;
            rule.kind = OffsetRule::Kind::Home;
            rule.depth = 0;
            rule.to_end = true;
            rule.unit = bytes_(site);
            // (alive from its earliest making to the root's end position)
            Home h;
            h.site = site;
            h.body = kRoot;
            h.made = first_making(kRoot, site, rule.passes);
            h.freed = {{static_cast<std::uint32_t>(p_.bodies[kRoot].size()), -1}};
            h.item = std::make_unique<Item>();
            // (the instances no free rule covers: those the site's earlier rules match first are not this
            //  rule's -- the home spans the whole range, its count is the remainder; a to_end home is never
            //  packed, so its item holds that figure only)
            const auto uncovered = checked_product(rule.unit, total - covered_[site]);
            h.item->bytes = uncovered;
            plan_.never_freed = checked_sum(plan_.never_freed, uncovered);
            if (p_.sites[site].kept_own()) plan_.kept_to_end = checked_sum(plan_.kept_to_end, uncovered);
            auto& rules = plan_.rules[site];
            rules.push_back(std::move(rule));
            h.rule = rules.size() - 1;
            homes_.push_back(std::move(h));
        }
    }
    // The body of loop `node` on the path from the root to `site` (the site's ancestor in that loop).
    std::uint32_t body_on_path(std::uint32_t site, std::uint32_t node) const {
        auto body = site_body_[site];
        while (body_loop_[body] != node) body = loop_body_[body_loop_[body]];
        return body;
    }

    // ---- the stage's one axis (decision 10d) ----
    // A loop's geometry (decision 10c): pass p's slot. A head or tail pass, and the first E and last X middle passes
    // (the prologue and epilogue: as far as a class made in a head pass or freed in a tail pass reaches into the
    // middle), each its own slot; the steady middle passes between them fold onto u window slots, pass p on
    // (p - head) mod u (u: the largest k + 1 of the middle-to-middle classes).
    struct Class {
        const Carried* c = nullptr;
        std::uint32_t made_in = 0, freed_in = 0;   // the loop's bodies holding the making and the free
        std::int64_t first = 0, last = 0;          // the passes it is made in
        bool window = false;
    };
    struct Geometry {
        bool laid = false, steady = false;
        std::int64_t n = 0, head = 0, steady_first = 0, steady_end = 0, u = 1;
        std::vector<Class> classes;
        std::size_t slot(std::int64_t pass) const {
            if (pass < steady_first) return static_cast<std::size_t>(pass);
            if (pass < steady_end) return static_cast<std::size_t>(steady_first + (pass - head) % u);
            return static_cast<std::size_t>(steady_first + (steady ? u : 0) + (pass - steady_end));
        }
    };
    // One placement of a body on the axis: per op its first position (a loop op holds its slots' positions up to
    // the next op's), then the body's end position; per op, its laid loop (kNone: not a loop, or no pass).
    static constexpr std::size_t kNone = std::numeric_limits<std::size_t>::max();
    struct Laid {
        std::vector<std::uint32_t> at;
        std::vector<std::size_t> loop;
    };
    struct LaidLoop {
        std::uint32_t node = 0;
        std::vector<std::size_t> slots;   // per slot, its laid body
    };
    std::vector<Laid> laid_;
    std::vector<LaidLoop> laid_loops_;
    std::vector<std::vector<std::size_t>> laid_of_body_, laid_of_loop_;
    std::vector<Geometry> geometry_;
    std::uint64_t axis_ = 0;

    std::uint32_t take_position() {
        // (below the type's last value: pack reads a span's end + 1)
        if (axis_ + 1 >= std::numeric_limits<std::uint32_t>::max())
            throw std::range_error("plan offsets: the stage's axis too long");
        return static_cast<std::uint32_t>(axis_++);
    }

    std::size_t lay(std::uint32_t body) {
        if (!reached_.at(body)) throw std::logic_error("plan offsets: a pass runs a body the walk did not reach");
        const auto& ops = p_.bodies[body];
        Laid laid;
        laid.loop.assign(ops.size(), kNone);
        for (std::uint32_t j = 0; j < ops.size(); ++j) {
            if (ops[j].kind == ProgramOp::Kind::Loop && count(ops[j].a) > 0) {
                laid.at.push_back(static_cast<std::uint32_t>(axis_));
                laid.loop[j] = lay_loop(ops[j].a);
            } else {
                laid.at.push_back(take_position());
            }
        }
        laid.at.push_back(take_position());
        const auto id = laid_.size();
        laid_.push_back(std::move(laid));
        laid_of_body_.at(body).push_back(id);
        return id;
    }

    const Geometry& geometry(std::uint32_t node) {
        auto& g = geometry_.at(node);
        if (g.laid) return g;
        const auto& loop = p_.loops[node];
        g.n = count(node);
        g.head = static_cast<std::int64_t>(loop.head);
        const auto tail = static_cast<std::int64_t>(loop.tail);
        const auto middle = loop.has_middle ? loop.bodies.at(loop.head) : kNoIndex;
        const std::int64_t mid_first = std::min(g.head, g.n);
        const std::int64_t mid_end = loop.has_middle ? std::max(mid_first, g.n - tail) : mid_first;
        std::int64_t prologue = 0, epilogue = 0;
        for (const auto& c : rotating_rules_[node]) {
            const auto& rule = plan_.rules[c.site][c.rule];
            const auto [first, last] = rule.passes.at(rule.depth - 1);
            Class cl{&c, ancestor(site_body_[c.site], rule.depth), ancestor(c.free_body, rule.depth), first, last,
                     false};
            cl.window = middle != kNoIndex && cl.made_in == middle && cl.freed_in == middle;
            // (by construction any other class is one pass's site freed k passes on, inside the loop: a head or
            //  tail body runs one pass, and a tail body's free reaches one pass back; anything else is a defect)
            if (first > last || last + c.k >= g.n || (!cl.window && first != last))
                throw std::logic_error("plan offsets: a carried class outside its loop's passes, or spanning several "
                                       "outside the middle");
            if (cl.window) g.u = std::max(g.u, c.k + 1);
            else if (first < mid_first && first + c.k >= mid_first && first + c.k < mid_end)
                prologue = std::max(prologue, first + c.k - mid_first + 1);
            else if (first >= mid_first && first < mid_end && first + c.k >= mid_end)
                epilogue = std::max(epilogue, mid_end - first);
            g.classes.push_back(cl);
        }
        if (mid_end - mid_first <= prologue + epilogue) { prologue = mid_end - mid_first; epilogue = 0; }
        g.steady_first = mid_first + prologue;
        g.steady_end = mid_end - epilogue;
        g.steady = g.steady_end > g.steady_first;
        g.laid = true;
        return g;
    }

    // A loop laid: its slots in pass order, the passes before the steady part, the window, the passes after it.
    std::size_t lay_loop(std::uint32_t node) {
        const auto& g = geometry(node);
        const auto& loop = p_.loops[node];
        LaidLoop laid;
        laid.node = node;
        for (std::int64_t pass = 0; pass < g.steady_first; ++pass)
            laid.slots.push_back(lay(loop_body_for(loop, pass, g.n)));
        if (g.steady)
            for (std::int64_t copy = 0; copy < g.u; ++copy) laid.slots.push_back(lay(loop.bodies.at(loop.head)));
        for (std::int64_t pass = g.steady_end; pass < g.n; ++pass)
            laid.slots.push_back(lay(loop_body_for(loop, pass, g.n)));
        const auto id = laid_loops_.size();
        laid_loops_.push_back(std::move(laid));
        laid_of_loop_.at(node).push_back(id);
        return id;
    }

    static void add_span(Item& item, std::uint32_t lo, std::uint32_t hi) {
        if (!item.spans.empty() && item.spans.back().first <= lo && lo <= item.spans.back().second + 1) {
            item.spans.back().second = std::max(item.spans.back().second, hi);
            return;
        }
        item.spans.emplace_back(lo, hi);
    }

    // The image on the axis of the time from `a` to `b` in laid body `id` (each a path from that body down; null:
    // the body's start, its end): every position of every time between them. A loop's whole steady passes stop
    // after u, which cover the window; a slot unions the passes it stands for (never optimistic).
    void image_body(std::size_t id, const Step* a, const Step* b, Item& item) {
        const auto& laid = laid_[id];
        const auto ops = static_cast<std::uint32_t>(laid.loop.size());
        if ((a && a->op >= ops) || (b && b->op > ops) || (a && b && a->op > b->op))
            throw std::logic_error("plan offsets: an image's ends outside their body, or a free before its making");
        const auto in_loop = [&](const Step* s) { return s && s->op < ops && laid.loop[s->op] != kNone; };
        if (a && b && a->op == b->op) {
            if (in_loop(a)) image_loop(laid.loop[a->op], a, b, item);
            else add_span(item, laid.at[a->op], laid.at[a->op]);
            return;
        }
        std::uint64_t from = a ? laid.at[a->op] : laid.at.front();
        if (in_loop(a)) {
            image_loop(laid.loop[a->op], a, nullptr, item);
            from = laid.at[a->op + 1];
        }
        std::uint64_t to_end = b ? std::uint64_t{laid.at[b->op]} + 1 : std::uint64_t{laid.at.back()} + 1;
        if (in_loop(b)) to_end = laid.at[b->op];
        if (from < to_end) add_span(item, static_cast<std::uint32_t>(from), static_cast<std::uint32_t>(to_end - 1));
        if (in_loop(b)) image_loop(laid.loop[b->op], nullptr, b, item);
    }
    void image_loop(std::size_t id, const Step* a, const Step* b, Item& item) {
        const auto& g = geometry_.at(laid_loops_[id].node);
        const auto pa = a ? a->pass : 0, pb = b ? b->pass : g.n - 1;
        if (pa < 0 || pb >= g.n || pa > pb) throw std::logic_error("plan offsets: an image outside its loop's passes");
        const auto slot = [&](std::int64_t pass) { return laid_loops_[id].slots.at(g.slot(pass)); };
        if (pa == pb) {
            image_body(slot(pa), a ? a + 1 : nullptr, b ? b + 1 : nullptr, item);
            return;
        }
        image_body(slot(pa), a ? a + 1 : nullptr, nullptr, item);
        std::int64_t whole_steady = 0;
        for (auto pass = pa + 1; pass < pb; ++pass) {
            if (pass >= g.steady_first && pass < g.steady_end && whole_steady++ == g.u) {
                pass = std::min(pb, g.steady_end) - 1;
                continue;
            }
            const auto& laid = laid_[slot(pass)];
            add_span(item, laid.at.front(), laid.at.back());
        }
        image_body(slot(pb), nullptr, b ? b + 1 : nullptr, item);
    }

    // Every item's image, one packing (greedy by size, ties by birth), the offsets into the rules. Returns the
    // region. A home class in each placement of its body; a carried class's copies in each placement of its loop,
    // by its instances' images: steady instances by representatives (an image whose ends are both steady depends
    // only on its phase: the first u steady instances of the class and the last k, whose free leaves the steady
    // part, cover every one).
    std::size_t place() {
        std::vector<Item*> items;
        for (auto& h : homes_) {
            // (an instance kept to the stage's end is the pool's at run: it takes no room in the region)
            if (plan_.rules[h.site][h.rule].to_end) continue;
            for (const auto id : laid_of_body_.at(h.body)) image_body(id, h.made.data(), h.freed.data(), *h.item);
            if (!h.item->spans.empty()) items.push_back(h.item.get());
        }
        struct Copies {
            const Class* cl = nullptr;
            std::int64_t head = 0;
            std::vector<std::unique_ptr<Item>> arcs;
        };
        std::vector<Copies> carried;
        for (std::uint32_t node = 0; node < p_.loops.size(); ++node) {
            if (laid_of_loop_[node].empty()) continue;
            const auto& g = geometry_[node];
            const auto op = loop_op_.at(node);
            for (const auto& cl : g.classes) {
                const auto& c = *cl.c;
                const auto& rule = plan_.rules[c.site][c.rule];
                Copies copies;
                copies.cl = &cl;
                copies.head = g.head;
                for (std::int64_t copy = 0; copy < (cl.window ? g.u : 1); ++copy) {
                    copies.arcs.push_back(std::make_unique<Item>());
                    copies.arcs.back()->bytes = rule.stride;
                }
                // (the loop's step, then the inner times: from the pass body down)
                auto made = first_making(cl.made_in, c.site, rule.passes);
                auto freed = last_free(cl.freed_in, c.free_body, c.free_op);
                made.insert(made.begin(), Step{op, 0});
                freed.insert(freed.begin(), Step{op, 0});
                const auto instance = [&](std::int64_t pass) {
                    made.front().pass = pass;
                    freed.front().pass = pass + c.k;
                    auto& arc = *copies.arcs[static_cast<std::size_t>(cl.window ? (pass - g.head) % g.u : 0)];
                    for (const auto id : laid_of_loop_[node]) image_loop(id, made.data(), freed.data(), arc);
                };
                const auto passes = [&](std::int64_t lo, std::int64_t hi) {
                    for (auto pass = std::max(lo, cl.first); pass <= std::min(hi, cl.last); ++pass) instance(pass);
                };
                passes(cl.first, g.steady_first - 1);
                passes(g.steady_end, cl.last);
                const auto lo = std::max(cl.first, g.steady_first), hi = std::min(cl.last, g.steady_end - 1);
                if (lo <= hi) {
                    passes(lo, std::min(hi, lo + g.u - 1));
                    passes(std::max(lo + g.u, g.steady_end - c.k), hi);
                }
                bool imaged = false;
                for (auto& arc : copies.arcs)
                    if (!arc->spans.empty()) { items.push_back(arc.get()); imaged = true; }
                // (a class of a laid loop has instances: one with none imaged is a defect, said, never offset 0)
                if (!imaged && copies.arcs.front()->bytes)
                    throw std::logic_error("plan offsets: a carried class laid with no image");
                carried.push_back(std::move(copies));
            }
        }
        const auto region = pack(items);
        for (auto& h : homes_) {
            if (plan_.rules[h.site][h.rule].to_end) continue;   // (the pool's: no offset)
            // (a home whose body no pass lays has no instance; one with bytes and no image is a defect, said)
            if (h.item->spans.empty() && h.item->bytes && !laid_of_body_.at(h.body).empty())
                throw std::logic_error("plan offsets: a home class laid with no image");
            auto& rule = plan_.rules[h.site][h.rule];
            if (!h.item->spans.empty() && h.item->bytes > rule.unit) {
                plan_.multiplied = checked_sum(plan_.multiplied, h.item->bytes);
                ++plan_.multiplied_classes;
            }
            rule.offset = h.item->spans.empty() ? 0 : h.item->offset;
        }
        for (const auto& copies : carried) {
            auto& rule = plan_.rules[copies.cl->c->site][copies.cl->c->rule];
            rule.copies = static_cast<std::int64_t>(copies.arcs.size());
            rule.rotation_base = copies.head;
            rule.offset = 0;
            rule.copy_offset.clear();
            // (a copy no instance takes keeps offset 0: nothing asks for it)
            for (const auto& arc : copies.arcs) rule.copy_offset.push_back(arc->spans.empty() ? 0 : arc->offset);
        }
        plan_.axis = static_cast<std::size_t>(axis_);
        for (std::uint32_t node = 0; node < p_.loops.size(); ++node)
            if (!laid_of_loop_[node].empty())
                plan_.loops.push_back({node, laid_loops_[laid_of_loop_[node].front()].slots.size(),
                                       laid_of_loop_[node].size()});
        return region;
    }
};

}  // namespace

bool OffsetRule::matches(std::span<const std::int64_t> passes_now) const {
    if (passes_now.size() != passes.size()) return false;
    for (std::size_t i = 0; i < passes.size(); ++i)
        if (passes_now[i] < passes[i].first || passes_now[i] > passes[i].second) return false;
    return true;
}

std::size_t OffsetRule::index(std::span<const std::int64_t> passes_now) const {
    std::size_t index = 0;
    for (auto i = static_cast<std::size_t>(depth); i < passes.size(); ++i)
        index = index * static_cast<std::size_t>(passes[i].second - passes[i].first + 1) +
                static_cast<std::size_t>(passes_now[i] - passes[i].first);
    return index;
}

const OffsetRule& OffsetPlan::rule_at(std::uint32_t site, std::span<const std::int64_t> passes) const {
    for (const auto& rule : rules.at(site))
        if (rule.matches(passes)) return rule;
    throw std::logic_error("plan offsets: no rule places site " + std::to_string(site) + " at these passes");
}

std::size_t OffsetPlan::offset_by(const OffsetRule& rule, std::span<const std::int64_t> passes) {
    auto at = rule.offset;
    if (rule.kind == OffsetRule::Kind::Rotating) {
        const auto pass = passes[rule.depth - 1] - rule.rotation_base;
        const auto copy = ((pass % rule.copies) + rule.copies) % rule.copies;
        at += rule.copy_offset.at(static_cast<std::size_t>(copy));
    }
    return at + rule.index(passes) * rule.unit;
}

std::size_t OffsetPlan::offset(std::uint32_t site, std::span<const std::int64_t> passes) const {
    return offset_by(rule_at(site, passes), passes);
}

std::string OffsetPlan::describe(std::size_t limit) const {
    auto sorted = loops;
    // (most positions first, ties by loop node: two checks of one variant list the same loops)
    const auto weight = [](const LoopLaid& l) { return l.slots * l.placements; };
    std::sort(sorted.begin(), sorted.end(), [&](const LoopLaid& a, const LoopLaid& b) {
        return weight(a) != weight(b) ? weight(a) > weight(b) : a.node < b.node;
    });
    std::string out = fmt::format("never_freed_mib={:.1f} kept_to_end_mib={:.1f} multiplied_mib={:.1f} "
                                  "multiplied_classes={} axis={} loops={}",
                                  static_cast<double>(never_freed) / 1048576.0,
                                  static_cast<double>(kept_to_end) / 1048576.0,
                                  static_cast<double>(multiplied) / 1048576.0, multiplied_classes, axis, loops.size());
    for (std::size_t i = 0; i < sorted.size() && i < limit; ++i)
        out += fmt::format(" [loop {} slots={} placements={}]", sorted[i].node, sorted[i].slots, sorted[i].placements);
    return out;
}

std::optional<OffsetPlan> plan_offsets(const PlanVariant& variant, std::uint32_t sim,
                                       const std::function<std::size_t(std::uint32_t)>& bytes,
                                       const std::function<std::int64_t(std::uint32_t)>& count) {
    return Planner(variant, sim, bytes, count).run();
}

std::size_t OffsetChecker::allocate(std::uint32_t site, std::size_t bytes,
                                    std::span<const std::int64_t> passes) noexcept {
    if (!error_.empty()) return 0;
    try {
        const auto& rule = plan_.rule_at(site, passes);
        ++checked_;
        if (rule.to_end) return kPool;   // (the pool's at run: not in the region)
        const auto at = OffsetPlan::offset_by(rule, passes);
        if (!bytes) return at;
        const auto fail = [&](const std::string& why) {
            error_ = "site " + std::to_string(site) + " at " + std::to_string(at) + " +" + std::to_string(bytes) +
                     ": " + why;
            return at;
        };
        if (at > plan_.region || bytes > plan_.region - at)
            return fail("passes the region " + std::to_string(plan_.region));
        const auto it = live_.lower_bound(at);
        if (it != live_.end() && it->first < at + bytes)
            return fail("overlaps a live instance at " + std::to_string(it->first));
        if (it != live_.begin() && std::prev(it)->first + std::prev(it)->second > at)
            return fail("overlaps a live instance at " + std::to_string(std::prev(it)->first));
        live_.emplace_hint(it, at, bytes);
        live_bytes_ += bytes;
        live_peak_ = std::max(live_peak_, live_bytes_);
        return at;
    } catch (const std::exception& e) {
        error_ = e.what();
        return 0;
    }
}

void OffsetChecker::release(std::size_t offset, std::size_t bytes) noexcept {
    if (!error_.empty() || !bytes || offset == kPool) return;
    const auto it = live_.find(offset);
    if (it == live_.end() || it->second != bytes) {
        error_ = "a free of no live instance at " + std::to_string(offset);
        return;
    }
    live_bytes_ -= bytes;
    live_.erase(it);
}

// ---- E23 step 9: the run side -----------------------------------------------------------------------------------

std::size_t StageOffsets::host_bytes() const noexcept {
    std::size_t n = sizeof(*this) + site_bytes.capacity() * sizeof(std::size_t) +
                    loop_counts.capacity() * sizeof(std::int64_t) + loop_served.capacity() +
                    plan.loops.capacity() * sizeof(OffsetPlan::LoopLaid) +
                    plan.rules.capacity() * sizeof(std::vector<OffsetRule>);
    for (const auto& site : plan.rules) {
        n += site.capacity() * sizeof(OffsetRule);
        for (const auto& rule : site)
            n += rule.passes.capacity() * sizeof(rule.passes[0]) + rule.copy_offset.capacity() * sizeof(std::size_t);
    }
    return n;
}

namespace {

// The offsets kept for the keys that run (decision 9a refined), and the keys whose offsets could not be made (kept
// as that: not made again at every start). The variant weakly: a kept entry keeps no discarded variant alive, and
// one whose variant is gone, or whose key a later variant at the same address asks, is no hit.
struct Kept {
    struct Entry {
        std::weak_ptr<const PlanVariant> variant;
        std::shared_ptr<const StageOffsets> offsets;   // (null: refused, or nothing allocated)
        bool refused = false;
        std::size_t bytes = 0;
        std::string family, op;
        // (9f (B)'s measurement: its runs that walked the program -- record_kept_run)
        std::uint64_t runs = 0, defective = 0;
        std::size_t residual_min = std::numeric_limits<std::size_t>::max(), residual_max = 0;
    };
    using Map = LruMap<std::string, Entry>;
    std::mutex mu;
    Map map{Map::Unbounded{}};
    std::size_t bytes = 0, bound = 0;
    // (under mu) the least recent forgotten until the kept bytes are within the bound
    void trim() {
        while (bytes > bound) {
            const auto* oldest = map.find_oldest_if([](const std::string&, const Entry&) { return true; });
            if (!oldest) break;
            const auto key = *oldest;
            bytes -= map.peek(key)->bytes;
            map.erase(key);
        }
    }
    void erase(const std::string& key) {
        if (const auto* entry = map.peek(key)) {
            bytes -= entry->bytes;
            map.erase(key);
        }
    }
};
Kept& kept() {
    static Kept k;
    return k;
}

struct RunRecords {
    std::mutex mu;
    std::map<std::pair<std::string, std::string>, StageRunCounts> by_op;
};
RunRecords& run_records() {
    static RunRecords r;
    return r;
}

thread_local std::weak_ptr<StageCursor> t_cursor;

}  // namespace

void set_kept_offsets_bytes(std::size_t bytes) {
    auto& k = kept();
    std::lock_guard lock(k.mu);
    k.bound = bytes;
    k.trim();
}

std::shared_ptr<const StageOffsets> StageOffsetsSource::offsets(Ask ask) const {
    const auto refused = [&](const std::string& why, bool say) -> std::shared_ptr<const StageOffsets> {
        if (ask == Ask::Kept) return nullptr;
        record_stage_run(family, op, StageRunCounts{.refused = 1});
        if (say)
            spdlog::error("[plan-offsets-run] family={} op={} cuda={} sim={}: the offsets could not be made ({}): the "
                          "stage runs on the pool", family, op, cuda_index, sim, why);
        return nullptr;
    };
    const auto held = variant.lock();
    if (!held) return refused("its variant was discarded", false);
    auto& k = kept();
    {
        std::lock_guard lock(k.mu);
        if (const auto* hit = k.map.find(key)) {
            if (hit->variant.lock() == held) {
                if (hit->refused) return refused("", false);
                return hit->offsets;
            }
            k.erase(key);   // (a key a later variant at the discarded one's address asks: not its offsets)
        }
    }
    if (ask == Ask::Kept) return nullptr;   // (an answer's decision makes nothing: its stage makes them, kept)
    std::shared_ptr<const StageOffsets> made;
    std::string why;
    try {
        auto r = held->offsets_for(bindings, cuda_index, sim);
        if (!r.applies) why = "the variant does not apply to its own answer's bindings: " + r.reason;
        else made = std::move(r.stage_offsets);
    } catch (const std::exception& e) {
        why = e.what();
    }
    {
        std::lock_guard lock(k.mu);
        Kept::Entry entry{held, made, !why.empty(),
                          (made ? made->host_bytes() : key.size() + sizeof(Kept::Entry)) + family.size() + op.size(),
                          family, op};
        if (entry.bytes <= k.bound) {
            const auto size = entry.bytes;
            if (k.map.emplace(key, std::move(entry)).second) {
                k.bytes += size;
                k.trim();
            }
        }
    }
    if (!why.empty()) return refused(why, true);
    return made;
}

std::shared_ptr<StageCursor> StageOffsetsSource::cursor() const {
    auto made = serve ? served_offsets : offsets(Ask::Run);
    const auto held = serve ? served_variant : variant.lock();
    if (!made || !held) {
        if (serve)   // (a served source carries both: a defect, its admission funded a region it cannot run)
            spdlog::error("[plan-offsets-run] family={} op={}: a served source holds no offsets: the stage runs on "
                          "the pool, funded for its region", family, op);
        return nullptr;
    }
    // (the kept term is the offsets' own: kept_to_end, E34)
    const auto kept = made->plan.kept_to_end;
    auto made_cursor = std::make_shared<StageCursor>(held, std::move(made));
    made_cursor->set_kept_key(key);
    made_cursor->set_template_key(template_key);
    made_cursor->set_terms({serve, residual, declared_off_program, kept});
    made_cursor->set_run_verify(run_verify);
    return made_cursor;
}

bool run_undeclared(const StageRunCounts& c, const StageCursor& cursor) noexcept {
    const auto& terms = cursor.terms();
    return c.off_program_peak_bytes > terms.off_program || c.kept_peak_bytes > terms.kept;
}
// (A refused region block is defective for a SERVED run's proof -- its run went to the pool unfunded -- and for
//  E38 only a disturbance: what the block's refusal sent to the pool says nothing of the program.)
bool run_defective(const StageRunCounts& c, const StageCursor& cursor, bool failed) noexcept {
    return c.conflicts || c.lost || c.unplanned || c.held || failed || run_undeclared(c, cursor) ||
           (c.served && c.region_refused);
}
StageCursor::RegionVerdict region_verdict(const StageRunCounts& c, const StageCursor& cursor, bool failed,
                                          bool proves, std::uint64_t to_end, bool overdraft_grew) noexcept {
    using V = StageCursor::RegionVerdict;
    if (!proves) return V::silent;
    // (what the program itself did, seen whatever else happened: first)
    if (c.conflicts || c.lost || c.unplanned || c.held || run_undeclared(c, cursor) || c.loop_stops || c.detached)
        return V::misses;
    // (what can swell the pool's run-only count and peak without the program leaving its plan: before them)
    if (failed || c.other_stream || c.other_thread || c.fenced || c.region_refused || c.retries || c.overdrawn ||
        overdraft_grew)
        return V::disturbed;
    if (c.run_only != to_end - std::min(to_end, c.to_end_inputs) || c.run_only_peak_bytes != 0) return V::misses;
    return V::proves;
}

void StageCursor::note_region_verdict(RegionVerdict verdict) noexcept {
    switch (verdict) {
    case RegionVerdict::proves: regions_proving_.fetch_add(1, std::memory_order_relaxed); break;
    case RegionVerdict::misses: regions_missing_.fetch_add(1, std::memory_order_relaxed); break;
    case RegionVerdict::disturbed: regions_disturbed_.fetch_add(1, std::memory_order_relaxed); break;
    case RegionVerdict::silent: break;
    }
}

StageCursor::RunVerdict StageCursor::run_verdict() const noexcept {
    return {regions_open_.load(std::memory_order_relaxed), regions_proving_.load(std::memory_order_relaxed),
            regions_missing_.load(std::memory_order_relaxed), regions_disturbed_.load(std::memory_order_relaxed)};
}

void record_kept_run(const StageCursor& cursor, const StageRunCounts& c, bool failed) noexcept {
    // (the per-key measurement GET /plan shows; the variant's serving proof, the unit 9f (B)'s gate reads, is recorded
    //  by the arena after its lock: RegionReport, note_variant_run)
    const auto& kept_key = cursor.kept_key();
    if (kept_key.empty() || c.matched == 0) return;   // (no program walked: a merge's pool, a lost start)
    try {
        auto& k = kept();
        std::lock_guard lock(k.mu);
        auto* entry = k.map.peek(kept_key);
        if (!entry) return;   // (forgotten meanwhile: its measurement goes with it)
        ++entry->runs;
        if (run_defective(c, cursor, failed)) ++entry->defective;
        entry->residual_min = std::min(entry->residual_min, static_cast<std::size_t>(c.run_only_peak_bytes));
        entry->residual_max = std::max(entry->residual_max, static_cast<std::size_t>(c.run_only_peak_bytes));
    } catch (...) {}   // (a lock that cannot be taken: this run's measurement only, the region retires)
}

std::map<std::pair<std::string, std::string>, KeptRunSummary> kept_run_summary() {
    // (copied out under the lock -- region retirements wait on it under the arena's -- and summed outside it)
    struct Row {
        std::string family, op;
        std::uint64_t runs, defective;
        std::size_t residual_min, residual_max;
    };
    std::vector<Row> rows;
    {
        auto& k = kept();
        std::lock_guard lock(k.mu);
        rows.reserve(k.map.size());
        k.map.for_each([&](const std::string&, const Kept::Entry& e) {
            if (e.runs) rows.push_back({e.family, e.op, e.runs, e.defective, e.residual_min, e.residual_max});
        });
    }
    std::map<std::pair<std::string, std::string>, KeptRunSummary> out;
    for (const auto& e : rows) {
        auto& s = out[{e.family, e.op}];
        ++s.keys;
        s.runs += e.runs;
        s.defective += e.defective;
        if (e.residual_max != e.residual_min) ++s.varying;
        s.residual_max = std::max(s.residual_max, e.residual_max);
        s.spread_max = std::max(s.spread_max, e.residual_max - e.residual_min);
    }
    return out;
}

}  // namespace foxburrow::plan

namespace foxburrow {
namespace {
// A served plan's pool figure and prewarm given back (a figure rewritten after the decision is the rewriter's: only
// the served one is).
void give_back_pool_figure(StageResourcePlan& plan) {
    if (!plan.offsets || !plan.offsets->serve) return;
    if (plan.workspace_reuse_bytes != plan.offsets->workspace_reuse_bytes) return;
    plan.workspace_reuse_bytes = plan.offsets->pool_bytes;
    plan.workspace_prewarm = plan.offsets->pool_prewarm;
}
}  // namespace

void StageResourcePlan::unserve() {
    if (!offsets || !offsets->serve) return;
    give_back_pool_figure(*this);
    auto shadow = std::make_shared<plan::StageOffsetsSource>(*offsets);
    shadow->serve = false;
    shadow->residual = 0;
    shadow->served_offsets.reset();
    shadow->served_variant.reset();
    shadow->workspace_reuse_bytes = shadow->pool_bytes;
    offsets = std::move(shadow);
}
void StageResourcePlan::drop_offsets() {
    give_back_pool_figure(*this);
    offsets.reset();
}
}  // namespace foxburrow

namespace foxburrow::plan {

void attach_stage_offsets(std::vector<StageResourcePlan>& plans, const std::vector<StageResourcePlan>& evaluated,
                          const std::shared_ptr<const PlanVariant>& variant, std::span<const std::int64_t> bindings,
                          int cuda_index, const std::string& key, const std::string& template_key,
                          const std::string& family, const std::string& op) {
    for (auto& plan : plans) plan.offsets.reset();
    if (!variant) return;
    if (plans.size() != variant->drafts().size() || evaluated.size() != plans.size()) {
        // (an answer is one plan per draft of the variant that made it: anything else is a defect, said, and the
        //  answer runs on the pool)
        spdlog::error("[plan-offsets-run] family={} op={}: an answer of {} plans ({} evaluated) from a variant of {} "
                      "drafts: no offsets", family, op, plans.size(), evaluated.size(), variant->drafts().size());
        return;
    }
    for (std::size_t d = 0; d < plans.size(); ++d) {
        const auto sim = variant->draft_sim(d);
        if (!sim) continue;
        auto source = std::make_shared<StageOffsetsSource>();
        source->variant = variant;
        source->bindings.assign(bindings.begin(), bindings.end());
        source->cuda_index = cuda_index;
        source->sim = *sim;
        source->template_key = template_key;
        // (the variant by address, checked at a hit: a kept entry holds it weakly, so another may come to have it)
        source->key = fmt::format("{}|cuda={}|sim={}|variant={}", key, cuda_index, *sim,
                                  static_cast<const void*>(variant.get()));
        source->family = family;
        source->op = op;
        source->workspace_reuse_bytes = evaluated[d].workspace_reuse_bytes;
        source->pool_bytes = evaluated[d].workspace_reuse_bytes;
        source->pool_prewarm = evaluated[d].workspace_prewarm;
        source->declared_off_program = evaluated[d].transient_load_bytes;
        plans[d].offsets = std::move(source);
    }
}

StageCursor::StageCursor(std::shared_ptr<const PlanVariant> variant, std::shared_ptr<const StageOffsets> offsets)
    : variant_(std::move(variant)), offsets_(std::move(offsets)) {
    if (!variant_ || !offsets_) throw std::logic_error("plan offsets: a cursor with no program or no offsets");
    frames_.push_back(Frame{kRoot, 0, 0, 0});
}

void mark_served_loops(const Program& p, StageOffsets& offsets) {
    // A loop is ANOTHER simulation's when its bodies (nested loops' included) hold another simulation's allocations
    // and none of this one's with bytes; every other loop is this simulation's -- one holding no allocation at all
    // (a zero-pass skip_blocks, a loop of zero-byte sites) among them, so the run entering it enters IT, never a
    // later loop of its name (audit of 150a0be3: such a loop passed over let walk_loop latch onto the next one).
    // A nested loop's node is numbered after its parent's (the compiler takes the node, then compiles its
    // bodies), so one pass from the last node sees every child before its parent.
    std::vector<char> own(p.loops.size(), 0), foreign(p.loops.size(), 0);
    for (auto l = p.loops.size(); l-- > 0;) {
        for (const auto body : p.loops[l].bodies) {
            for (const auto& op : p.bodies.at(body)) {
                if (op.kind == ProgramOp::Kind::Alloc) {
                    if (p.sites.at(op.a).sim != offsets.plan.sim) foreign[l] = 1;
                    else if (offsets.site_bytes.at(op.a) != 0) own[l] = 1;
                } else if (op.kind == ProgramOp::Kind::Loop) {
                    if (op.a <= l) throw std::logic_error("plan offsets: a nested loop numbered before its parent");
                    own[l] |= own.at(op.a);
                    foreign[l] |= foreign.at(op.a);
                }
            }
        }
    }
    offsets.loop_served.assign(p.loops.size(), 0);
    for (std::size_t l = 0; l < p.loops.size(); ++l) offsets.loop_served[l] = own[l] || !foreign[l];
}

void StageCursor::lose(std::string_view why) noexcept {
    if (lost()) return;
    try {
        lost_why_.assign(why);
    } catch (...) {}   // (the flag is what matters; the reason is the log's)
    lost_.store(true, std::memory_order_release);
}

void StageCursor::begin_loop(const std::string& name, std::int64_t passes) noexcept {
    loops_.fetch_add(1, std::memory_order_relaxed);
    try {
        walk_loop(name, passes);
    } catch (...) {
        lose("the cursor failed entering a loop");
    }
}
void StageCursor::begin_pass(std::int64_t pass) noexcept {
    passes_begun_.fetch_add(1, std::memory_order_relaxed);
    try {
        walk_pass(pass);
    } catch (...) {
        lose("the cursor failed beginning a pass");
    }
}
void StageCursor::end_loop() noexcept {
    try {
        walk_end();
    } catch (...) {
        lose("the cursor failed ending a loop");
    }
}

bool StageCursor::unmatch() noexcept {
    if (!undo_.valid || lost() || nest_ > 0 || undo_.frame + 1 != frames_.size()) return false;
    frames_.back().op = undo_.op;
    last_match_prepared_ = last_passed_input_ = false;
    skipped_.fetch_sub(undo_.passed, std::memory_order_relaxed);
    matched_.fetch_sub(1, std::memory_order_relaxed);
    last_site_ = undo_.site;
    undo_.valid = false;
    return true;
}

std::string StageCursor::site_text(std::uint32_t site) const {
    const auto& p = variant_->program();
    if (site >= p.sites.size() || p.sites[site].maker.empty()) return "site " + std::to_string(site);
    return fmt::format("site {} {}", site, p.sites[site].maker);
}

std::string StageCursor::position_text() const {
    const auto& p = variant_->program();
    std::string text;
    for (std::size_t i = 1; i < frames_.size(); ++i) {
        const auto& f = frames_[i];
        text += fmt::format("{}{} {}/{}->{}", i > 1 ? " " : "", p.loops.at(f.loop).name, f.pass, f.run,
                            passes_.at(i - 1));
    }
    const auto& f = frames_.back();
    // (the next op: past a conflict's match, the matched op + 1; an unplanned one, unmatched, stands on it)
    text += fmt::format("{}body {} next op {}", text.empty() ? "" : " ", f.body, f.op);
    if (nest_ > 0) text += " (in a loop of the run's own)";
    return text;
}

std::uint64_t StageCursor::planned_from(const Frame& f, bool to_loop) const {
    if (f.body == kNoIndex) return 0;
    const auto& p = variant_->program();
    const auto& ops = p.bodies.at(f.body);
    std::uint64_t n = 0;
    for (auto j = static_cast<std::size_t>(f.op); j < ops.size(); ++j) {
        const auto& op = ops[j];
        if (to_loop && op.kind == ProgramOp::Kind::Loop && offsets_->loop_served.at(op.a)) break;
        // (an instance of this simulation with bytes: a zero-byte site is no allocation the arena sees)
        if (op.kind == ProgramOp::Kind::Alloc && p.sites.at(op.a).sim == offsets_->plan.sim &&
            offsets_->site_bytes.at(op.a) != 0)
            ++n;
    }
    return n;
}

std::optional<std::size_t> StageCursor::match(std::size_t aligned, bool input) noexcept {
    undo_.valid = false;
    last_match_prepared_ = last_passed_input_ = false;
    if (lost() || nest_ > 0) return std::nullopt;
    try {
        auto& f = frames_.back();
        if (f.body == kNoIndex) {
            lose("an allocation inside a loop before its first pass");
            return std::nullopt;
        }
        const auto& p = variant_->program();
        const auto& ops = p.bodies.at(f.body);
        std::uint64_t passed = 0;
        std::uint32_t scanned = 0;   // (the simulation's allocations looked at: the window)
        std::size_t loop_at = ops.size();   // (the own loop the scan stopped at, if it did)
        for (auto j = static_cast<std::size_t>(f.op); j < ops.size() && scanned < kWindow; ++j) {
            const auto& op = ops[j];
            // (the simulation's own loop owns what follows; another simulation's is passed)
            if (op.kind == ProgramOp::Kind::Loop && offsets_->loop_served.at(op.a)) {
                loop_at = j;
                break;
            }
            if (op.kind != ProgramOp::Kind::Alloc || p.sites.at(op.a).sim != offsets_->plan.sim) continue;
            const auto bytes = offsets_->site_bytes.at(op.a);
            if (bytes == 0) continue;
            // ((c5f) a program allocation never takes an input site: it passes one, unscanned (no window spent on an
            //  input site no arrival took), noting a pass at its own size)
            if (!input && p.sites[op.a].input) {
                if (bytes == aligned) last_passed_input_ = true;
                ++passed;
                continue;
            }
            ++scanned;
            // (an input arriving takes an input site only, never passing a program site to reach one)
            if (input && !p.sites[op.a].input) return std::nullopt;
            if (bytes != aligned) {
                ++passed;
                continue;
            }
            const auto& rule = offsets_->plan.rule_at(op.a, passes_);
            last_match_prepared_ = p.sites[op.a].prepared;   // (only ever an input site's)
            undo_ = Undo{frames_.size() - 1, f.op, passed, last_site_, !rule.to_end};
            f.op = static_cast<std::uint32_t>(j + 1);
            skipped_.fetch_add(passed, std::memory_order_relaxed);
            if (rule.to_end) {
                to_end_.fetch_add(1, std::memory_order_relaxed);
                return std::nullopt;
            }
            matched_.fetch_add(1, std::memory_order_relaxed);
            last_site_ = op.a;
            return OffsetPlan::offset_by(rule, passes_);
        }
        // (a loop stop: a site of this size planned past the loop the scan stopped at, within the window -- work the
        //  run makes where the plan has it after a loop the run did not enter; a kernel's own workspace standing
        //  before a loop has no such site, and is not one)
        for (auto j = loop_at + 1; loop_at < ops.size() && j < ops.size() && scanned < kWindow; ++j) {
            const auto& op = ops[j];
            // (past that loop only: a second own loop ends it too, as it ends the match's own scan)
            if (op.kind == ProgramOp::Kind::Loop && offsets_->loop_served.at(op.a)) break;
            if (op.kind != ProgramOp::Kind::Alloc || p.sites.at(op.a).sim != offsets_->plan.sim) continue;
            // (an input counts against input sites only, a program allocation against program sites only, (c5f))
            if (input != p.sites[op.a].input) continue;
            const auto bytes = offsets_->site_bytes.at(op.a);
            if (bytes == 0) continue;
            ++scanned;
            if (bytes == aligned) {
                loop_stops_.fetch_add(1, std::memory_order_relaxed);
                break;
            }
        }
        return std::nullopt;
    } catch (...) {
        lose("the cursor failed matching an allocation");
        return std::nullopt;
    }
}

void StageCursor::walk_loop(const std::string& name, std::int64_t passes) {
    undo_.valid = false;
    if (lost()) return;
    if (nest_ > 0) {
        ++nest_;
        return;
    }
    const auto& p = variant_->program();
    auto& f = frames_.back();
    if (f.body == kNoIndex) {
        // (a loop of the run's own before a planned loop's first pass: nothing is planned there, walked through)
        nest_ = 1;
        detached_count_.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    const auto& ops = p.bodies.at(f.body);
    // (the body's next loop of this name: a loop of another name before it is one the run did not make -- work
    //  the trace did that the run took elsewhere, a cache -- and its planned instances are skipped)
    //  (the first of that name, a run's count may differ from its plan's; but a later one of that name whose
    //  planned count is the run's, where the first's is not, is the one: the first is a loop the run did not make)
    const auto next_named = [&](std::size_t from) {
        auto j = from;
        // (the simulation's own loops only: another simulation's loop of the same name is not the run's)
        while (j < ops.size() && !(ops[j].kind == ProgramOp::Kind::Loop && offsets_->loop_served.at(ops[j].a) &&
                                   p.loops.at(ops[j].a).name == name))
            ++j;
        return j;
    };
    auto j = next_named(f.op);
    if (j < ops.size() && offsets_->loop_counts.at(ops[j].a) != passes)
        for (auto later = next_named(j + 1); later < ops.size(); later = next_named(later + 1))
            if (offsets_->loop_counts.at(ops[later].a) == passes) {
                j = later;
                break;
            }
    // (no loop of that name left, or one the plan gives no pass where the run makes some: a loop of the run's
    //  own, walked through)
    if (j == ops.size() || (offsets_->loop_counts.at(ops[j].a) <= 0 && passes > 0)) {
        nest_ = 1;
        detached_count_.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    const auto node = ops[j].a;
    skipped_.fetch_add(planned_from(f, true), std::memory_order_relaxed);
    f.op = static_cast<std::uint32_t>(j + 1);
    frames_.push_back(Frame{kNoIndex, 0, node, passes});
    passes_.push_back(-1);
}

void StageCursor::walk_pass(std::int64_t pass) {
    undo_.valid = false;
    if (lost() || nest_ > 0) return;   // (a pass of a loop of the run's own)
    if (frames_.size() < 2) return lose("a pass begun with no loop open");
    auto& f = frames_.back();
    const auto& loop = variant_->program().loops.at(f.loop);
    const auto n = offsets_->loop_counts.at(f.loop);
    if (pass < 0 || pass >= f.run)
        return lose("loop " + loop.name + " pass " + std::to_string(pass) + " outside its count " +
                    std::to_string(f.run));
    const auto planned = planned_pass(loop, pass, f.run, n);
    if (planned != pass) folded_.fetch_add(1, std::memory_order_relaxed);
    skipped_.fetch_add(planned_from(f, false), std::memory_order_relaxed);
    f.body = loop_body_for(loop, planned, n);
    f.pass = pass;
    f.op = 0;
    passes_.back() = planned;
}

std::int64_t StageCursor::planned_pass(const ProgramLoop& loop, std::int64_t pass, std::int64_t run, std::int64_t n) {
    if (run == n) return pass;
    if (n <= 0) return 0;   // (walk_loop takes no such loop)
    const auto head = std::min<std::int64_t>(loop.head, n);
    const auto tail = std::min<std::int64_t>(loop.tail, n - head);
    const auto middle = n - head - tail;
    if (loop.has_middle) {
        // (the tail, aligned from the end, before the head: a short run's last pass is the tail's -- its output, E51 --
        //  the first pass always the head's own)
        if (pass >= 1 && pass >= run - tail) return pass - (run - n);
        if (pass < head) return pass;
        if (middle > 0) return head + (pass - head) % middle;   // (the middle is periodic: folded)
        // (no middle pass planned: the passes between alternate over the last two head passes, the first of them
        //  after the last head pass, so two in a row never share one; one head pass: it; none: the first tail's)
        if (head >= 2) return head - 2 + (pass - head) % 2;
        return head == 1 ? 0 : n - tail;
    }
    // (a loop whose planned passes are each its own body -- MOSS's representative sampler steps: the first, middle
    //  ones, the last -- is walked by role: the run's first pass on the first planned one, its last on the last, and
    //  the passes between alternating over the planned middle two, ending on the one before the last as the plan
    //  does, so an instance carried one pass forward (a sampler's update) takes another offset than the next pass's
    //  own; 9.6 reading 3: folding middle steps onto the final step, whose update is not carried, collided)
    if (pass == 0) return 0;
    if (pass == run - 1) return n - 1;
    if (n <= 2) return 0;
    if (n == 3) return 1;
    return (n - 2) - (run - 2 - pass) % 2;
}

void StageCursor::walk_end() {
    undo_.valid = false;
    if (lost()) return;
    if (nest_ > 0) {
        --nest_;   // (a loop of the run's own ends: at 0 the walk resumes where it was)
        return;
    }
    if (frames_.size() < 2) return lose("a loop ended with none open");
    skipped_.fetch_add(planned_from(frames_.back(), false), std::memory_order_relaxed);
    frames_.pop_back();
    passes_.pop_back();
}

void set_stage_cursor(std::weak_ptr<StageCursor> cursor) noexcept { t_cursor = std::move(cursor); }

namespace {
thread_local StageAllocation t_allocation = StageAllocation::Program;
thread_local std::uint64_t t_off_phase = 0;
std::atomic<std::uint64_t> off_phases{0};
}  // namespace
StageAllocationScope::StageAllocationScope(StageAllocation kind) noexcept
    : previous_(t_allocation), previous_phase_(t_off_phase) {
    // (off-program work is wholly so: a scope inside it never makes its allocations the cursor's, nor a phase --
    //  both stay, and the destructor restores what they were)
    if (previous_ == StageAllocation::OffProgram) return;
    t_allocation = kind;
    if (kind == StageAllocation::OffProgram) t_off_phase = off_phases.fetch_add(1, std::memory_order_relaxed) + 1;
}
StageAllocationScope::~StageAllocationScope() {
    t_allocation = previous_;
    t_off_phase = previous_phase_;
}
StageAllocation StageAllocationScope::current() noexcept { return t_allocation; }
std::uint64_t StageAllocationScope::off_phase() noexcept { return t_off_phase; }

void stage_cursor_begin_loop(const std::string& name, std::int64_t passes) noexcept {
    if (const auto cursor = t_cursor.lock()) cursor->begin_loop(name, passes);
}
void stage_cursor_begin_pass(std::int64_t pass) noexcept {
    if (const auto cursor = t_cursor.lock()) cursor->begin_pass(pass);
}
void stage_cursor_end_loop() noexcept {
    if (const auto cursor = t_cursor.lock()) cursor->end_loop();
}

void record_stage_run(const std::string& family, const std::string& op, const StageRunCounts& c) {
    auto& r = run_records();
    std::lock_guard lock(r.mu);
    auto& into = r.by_op[{family, op}];
    into.stages += c.stages;
    into.unnamed += c.unnamed;
    into.changed += c.changed;
    into.refused += c.refused;
    into.matched += c.matched;
    into.run_only += c.run_only;
    into.run_only_peak_bytes = std::max(into.run_only_peak_bytes, c.run_only_peak_bytes);
    into.kept_peak_bytes = std::max(into.kept_peak_bytes, c.kept_peak_bytes);
    into.input_peak_bytes = std::max(into.input_peak_bytes, c.input_peak_bytes);
    into.off_program_peak_bytes = std::max(into.off_program_peak_bytes, c.off_program_peak_bytes);
    into.off_released_bytes += c.off_released_bytes;
    into.off_live_at_program += c.off_live_at_program;
    into.lost += c.lost;
    into.conflicts += c.conflicts;
    into.unplanned += c.unplanned;
    into.inputs += c.inputs;
    into.off_program += c.off_program;
    into.unscoped_inputs += c.unscoped_inputs;
    into.other_stream += c.other_stream;
    into.other_thread += c.other_thread;
    into.fenced += c.fenced;
    into.held += c.held;
    into.folded += c.folded;
    into.region_refused += c.region_refused;
    into.to_end_inputs += c.to_end_inputs;
    into.retries += c.retries;
    into.detached += c.detached;
    into.skipped += c.skipped;
    into.loop_stops += c.loop_stops;
    into.served += c.served;
    into.overdrawn += c.overdrawn;
}

std::map<std::pair<std::string, std::string>, StageRunCounts> stage_run_counts() {
    auto& r = run_records();
    std::lock_guard lock(r.mu);
    return r.by_op;
}

}  // namespace foxburrow::plan
