#include "foxburrow/plan_offsets.hpp"

#include <spdlog/fmt/fmt.h>

#include <algorithm>
#include <limits>
#include <map>
#include <memory>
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

// One item a body packs: a home instance class (times its multiplicity), a child loop's block, or one copy of a
// carried class on a loop's cyclic window (decision 10a). Its lifetime is one or more spans of op positions
// (inclusive): one in a body; one a copy in a window, where a carried arc that wraps is two.
struct Item {
    std::size_t bytes = 0;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> spans;
    std::size_t offset = 0;
    std::uint64_t seen = 0;   // (pack's visit mark)
    std::uint32_t birth() const { return spans.front().first; }
};

std::unique_ptr<Item> item_of(std::size_t bytes, std::uint32_t birth, std::uint32_t death) {
    auto item = std::make_unique<Item>();
    item->bytes = bytes;
    item->spans.emplace_back(birth, death);
    return item;
}

bool meet(const Item& a, const Item& b) {
    for (const auto& [a0, a1] : a.spans)
        for (const auto& [b0, b1] : b.spans)
            if (a0 <= b1 && b0 <= a1) return true;
    return false;
}

// Greedy by size, ties by birth (E23 decision 1): each item at the lowest offset clear of every placed item whose
// spans meet its own. Placed items are indexed by time buckets (the positions split into at most 256), so an item
// scans only the items that can meet it (the measurement script's index, offset_pack.py), each once (a visit mark).
// Returns the extent.
std::size_t pack(std::vector<Item*>& items) {
    std::stable_sort(items.begin(), items.end(), [](const Item* a, const Item* b) {
        return a->bytes != b->bytes ? a->bytes > b->bytes : a->birth() < b->birth();
    });
    std::uint32_t span = 1;
    for (const auto* item : items)
        for (const auto& [lo, hi] : item->spans) span = std::max(span, hi + 1);
    const std::uint32_t width = std::max<std::uint32_t>(1, (span + 255) / 256);
    std::vector<std::vector<Item*>> buckets((span + width - 1) / width);
    std::vector<std::pair<std::size_t, std::size_t>> busy;
    std::size_t extent = 0;
    std::uint64_t round = 0;
    for (auto* item : items) {
        busy.clear();
        ++round;
        for (const auto& [lo, hi] : item->spans)
            for (auto bucket = lo / width; bucket <= hi / width; ++bucket)
                for (auto* other : buckets[bucket]) {
                    if (other->seen == round) continue;
                    other->seen = round;
                    if (meet(*item, *other)) busy.emplace_back(other->offset, other->offset + other->bytes);
                }
        std::sort(busy.begin(), busy.end());
        std::size_t at = 0;
        for (const auto& [lo, hi] : busy) {
            if (lo >= checked_sum(at, item->bytes)) break;
            at = std::max(at, hi);
        }
        item->offset = at;
        extent = std::max(extent, checked_sum(at, item->bytes));
        if (!item->bytes) continue;
        for (const auto& [lo, hi] : item->spans)
            for (auto bucket = lo / width; bucket <= hi / width; ++bucket)
                if (buckets[bucket].empty() || buckets[bucket].back() != item) buckets[bucket].push_back(item);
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
        plan_.loop_offset.assign(p_.loops.size(), 0);
        complete_rules();
        plan_.region = pack_body(kRoot);
        // (the items' offsets are final now: written into their rules)
        for (auto& [rule, item] : home_items_) rule_at(rule).offset = item->offset;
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
    std::vector<std::uint8_t> reached_, packed_;
    std::map<std::uint32_t, std::int64_t> counts_;

    // per body: the home items packed in it
    std::vector<std::vector<std::unique_ptr<Item>>> body_items_;
    std::vector<std::pair<std::pair<std::uint32_t, std::size_t>, Item*>> home_items_;   // (site, rule) -> item
    // per loop: its carried classes (the site, its rule, the free that ends them, k)
    struct Carried {
        std::uint32_t site = 0;
        std::size_t rule = 0;
        std::uint32_t free_body = 0, free_op = 0;
        std::int64_t k = 0;
    };
    std::vector<std::vector<Carried>> rotating_rules_;
    std::vector<std::uint64_t> covered_;   // per site: instances its rules cover

    OffsetRule& rule_at(const std::pair<std::uint32_t, std::size_t>& at) { return plan_.rules[at.first][at.second]; }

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
        packed_.assign(bodies, 0);
        body_items_.resize(bodies);
        rotating_rules_.resize(p_.loops.size());
        plan_.rules.assign(p_.sites.size(), {});
        plan_.site_loops.assign(p_.sites.size(), {});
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
            auto& chain = plan_.site_loops[s];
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
    std::uint32_t position_in(std::uint32_t ancestor_body, std::uint32_t body, std::uint32_t op) const {
        while (body != ancestor_body) {
            const auto loop = body_loop_.at(body);
            if (loop == kNoIndex) throw std::logic_error("plan offsets: a body outside the ancestor asked");
            op = loop_op_.at(loop);
            body = loop_body_.at(loop);
        }
        return op;
    }

    // The passes of loop `node` that run `body` (one of its bodies), as a range [first, last] (empty: first > last).
    std::pair<std::int64_t, std::int64_t> passes_running(std::uint32_t node, std::uint32_t body) {
        const auto& loop = p_.loops[node];
        const auto n = count(node);
        std::int64_t first = std::numeric_limits<std::int64_t>::max(), last = -1;
        const auto consider = [&](std::int64_t pass) {
            if (pass < 0 || pass >= n || loop_body_for(loop, pass, n) != body) return;
            first = std::min(first, pass);
            last = std::max(last, pass);
        };
        const auto head = static_cast<std::int64_t>(loop.head), tail = static_cast<std::int64_t>(loop.tail);
        for (std::int64_t pass = 0; pass < std::min(head, n); ++pass) consider(pass);
        for (std::int64_t pass = std::max<std::int64_t>(head, n - tail); pass < n; ++pass) consider(pass);
        if (loop.has_middle && n - tail > head) { consider(head); consider(n - tail - 1); }
        return {first, last};
    }

    void walk(std::uint32_t body) {
        reached_[body] = 1;
        const auto& ops = p_.bodies[body];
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
            if (ref.ordinal >= sites.size()) throw std::logic_error("plan offsets: a reference past its body's allocations");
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
            const auto m = multiplicity(t.passes, shared);
            const auto birth = position_in(home, site_body_[site], site_op_[site]);
            const auto death = position_in(home, free_body, op);
            if (death < birth) throw std::logic_error("plan offsets: a free before its allocation");
            auto item = item_of(checked_product(rule.unit, m), birth, death);
            rules.push_back(std::move(rule));
            home_items_.push_back({{site, rules.size() - 1}, item.get()});
            body_items_[home].push_back(std::move(item));
            return;
        }
        // carried k passes: the rotation area of the loop at depth `shared`
        const auto node = plan_.site_loops[site].at(shared - 1);
        const auto& loop = p_.loops[node];
        rule.kind = OffsetRule::Kind::Rotating;
        rule.depth = shared;
        rule.stride = checked_product(rule.unit, multiplicity(t.passes, shared));
        // (the pass body of the rotating loop the instance was made in: the site's own body or, for a site in a
        //  loop below it, its ancestor at that depth)
        const bool middle = loop.has_middle && ancestor(site_body_[site], shared) == loop.bodies.at(loop.head);
        rule.rotation_base = static_cast<std::int64_t>(loop.head);
        // (a middle site's instances of k + 1 consecutive passes are alive at once; a head or tail site's once)
        // (never more copies than the class has passes at that depth: k + 1 consecutive passes, or all of them)
        const auto passes_here = t.passes.at(shared - 1).second - t.passes.at(shared - 1).first + 1;
        rule.copies = middle ? std::min<std::int64_t>(carried + 1, passes_here) : 1;
        // (one area per class: two classes of one site alive in one pass are numbered each from its own range,
        //  so a shared area would give both index 0)
        rules.push_back(std::move(rule));
        rotating_rules_[node].push_back({site, rules.size() - 1, free_body, op, carried});
    }

    // Sites with instances no free covers (never freed: outputs, or kept to the stage's end) get a home at the
    // root for every instance, alive from their making to the root's end.
    void complete_rules() {
        for (std::uint32_t site = 0; site < p_.sites.size(); ++site) {
            if (site_body_[site] == kNoIndex || !reached_[site_body_[site]] || p_.sites[site].sim != sim_) continue;
            OffsetRule rule;
            std::uint64_t total = 1;
            for (const auto node : plan_.site_loops[site]) {
                const auto range = passes_running(node, site_body_[site] == kNoIndex ? 0 : body_on_path(site, node));
                if (range.first > range.second) { total = 0; break; }
                rule.passes.push_back(range);
                total *= static_cast<std::uint64_t>(range.second - range.first + 1);
            }
            if (total == 0 || covered_[site] >= total) continue;
            rule.kind = OffsetRule::Kind::Home;
            rule.depth = 0;
            rule.unit = bytes_(site);
            auto item = item_of(checked_product(rule.unit, multiplicity(rule.passes, 0)),
                                position_in(kRoot, site_body_[site], site_op_[site]),
                                static_cast<std::uint32_t>(p_.bodies[kRoot].size()));
            plan_.never_freed = checked_sum(plan_.never_freed, item->bytes);
            auto& rules = plan_.rules[site];
            rules.push_back(std::move(rule));
            home_items_.push_back({{site, rules.size() - 1}, item.get()});
            body_items_[kRoot].push_back(std::move(item));
        }
    }
    // The body of loop `node` on the path from the root to `site` (the site's ancestor in that loop).
    std::uint32_t body_on_path(std::uint32_t site, std::uint32_t node) const {
        auto body = site_body_[site];
        while (body_loop_[body] != node) body = loop_body_[body_loop_[body]];
        return body;
    }

    // A body's region: its child loops' blocks and its home items, packed together. With `window` (decision 10a,
    // the loop's middle body and u = window->copies), every block and item occupies its span in each of the u
    // copies of the body at one offset, and the window's carried arcs are packed with them.
    struct Window {
        std::int64_t copies = 1;
        std::vector<std::unique_ptr<Item>> arcs;
    };
    // A body's child blocks (its loops packed first) and home items, their spans shifted by `shift` (an exact
    // loop's segment, decision 10b), appended to `items`; the blocks kept in `blocks` with their loop nodes.
    struct Blocks {
        std::vector<std::unique_ptr<Item>> items;
        std::vector<std::uint32_t> nodes;
        void place(OffsetPlan& plan) const {
            for (std::size_t i = 0; i < items.size(); ++i) plan.loop_offset[nodes[i]] = items[i]->offset;
        }
    };
    void gather(std::uint32_t body, std::uint32_t shift, std::vector<Item*>& items, Blocks& blocks) {
        // (each body once: its items' spans are rewritten for a window or a segment, and their visit marks
        //  restart a pack)
        if (packed_.at(body)) throw std::logic_error("plan offsets: a body packed twice");
        packed_[body] = 1;
        const auto first_new = items.size();   // (only this body's items are shifted: `items` may hold others')
        const auto& ops = p_.bodies[body];
        for (std::uint32_t j = 0; j < ops.size(); ++j) {
            if (ops[j].kind != ProgramOp::Kind::Loop || count(ops[j].a) == 0) continue;
            blocks.items.push_back(item_of(pack_loop(ops[j].a), j, j));
            blocks.nodes.push_back(ops[j].a);
            items.push_back(blocks.items.back().get());
        }
        for (auto& item : body_items_[body]) items.push_back(item.get());
        if (shift)
            for (auto i = first_new; i < items.size(); ++i)
                for (auto& [lo, hi] : items[i]->spans) {
                    if (static_cast<std::uint64_t>(hi) + shift >= std::numeric_limits<std::uint32_t>::max())
                        throw std::range_error("plan offsets: a timeline too long");
                    lo += shift;
                    hi += shift;
                }
    }

    std::size_t pack_body(std::uint32_t body, Window* window = nullptr) {
        std::vector<Item*> items;
        Blocks blocks;
        gather(body, 0, items, blocks);
        const auto& ops = p_.bodies[body];
        if (window) {
            const auto length = static_cast<std::uint64_t>(ops.size()) + 1;
            for (auto* item : items) {
                const auto [birth, death] = item->spans.front();
                item->spans.clear();
                for (std::int64_t c = 0; c < window->copies; ++c)
                    item->spans.emplace_back(window_position(length, c, birth), window_position(length, c, death));
            }
            for (auto& arc : window->arcs) items.push_back(arc.get());
        }
        const auto extent = pack(items);
        blocks.place(plan_);
        return extent;
    }
    static std::uint32_t window_position(std::uint64_t length, std::int64_t copy, std::uint64_t position) {
        const auto at = static_cast<std::uint64_t>(copy) * length + position;
        // (below the type's last value: pack reads a span's end + 1)
        if (at >= std::numeric_limits<std::uint32_t>::max()) throw std::range_error("plan offsets: a window too long");
        return static_cast<std::uint32_t>(at);
    }

    // A loop's block: the largest of its reached pass bodies' regions (the middle body packed with its carried
    // classes on its cyclic window, decision 10a), then the rotation areas of the carried classes made or ended
    // outside the middle body.
    std::size_t pack_loop(std::uint32_t node) {
        const auto& loop = p_.loops[node];
        if (!loop.has_middle) return pack_exact_loop(node);
        const auto middle = loop.has_middle ? loop.bodies.at(loop.head) : kNoIndex;
        // the middle-to-middle carried classes and the window's copies: the largest k + 1
        Window window;
        std::vector<const Carried*> in_window;
        if (middle != kNoIndex && reached_[middle])
            for (const auto& c : rotating_rules_[node]) {
                const auto depth = plan_.rules[c.site][c.rule].depth;
                if (ancestor(site_body_[c.site], depth) != middle || ancestor(c.free_body, depth) != middle) continue;
                in_window.push_back(&c);
                window.copies = std::max(window.copies, c.k + 1);
            }
        std::vector<std::vector<Item*>> arcs_of(in_window.size());
        if (!in_window.empty()) {
            const auto length = static_cast<std::uint64_t>(p_.bodies[middle].size()) + 1;
            const auto total = static_cast<std::uint64_t>(window.copies) * length;
            // (every arc's spans lie below `total`: checked once for the narrowings below)
            if (total >= std::numeric_limits<std::uint32_t>::max())
                throw std::range_error("plan offsets: a window too long");
            for (std::size_t i = 0; i < in_window.size(); ++i) {
                const auto& c = *in_window[i];
                const auto& rule = plan_.rules[c.site][c.rule];
                const auto made = position_in(middle, site_body_[c.site], site_op_[c.site]);
                const auto freed = position_in(middle, c.free_body, c.free_op);
                for (std::int64_t copy = 0; copy < window.copies; ++copy) {
                    auto arc = std::make_unique<Item>();
                    arc->bytes = rule.stride;
                    const auto start = static_cast<std::uint64_t>(window_position(length, copy, made));
                    const auto end = static_cast<std::uint64_t>(copy + c.k) * length + freed;
                    if (end < total) {
                        arc->spans.emplace_back(static_cast<std::uint32_t>(start), static_cast<std::uint32_t>(end));
                    } else {
                        arc->spans.emplace_back(static_cast<std::uint32_t>(start), static_cast<std::uint32_t>(total - 1));
                        arc->spans.emplace_back(0u, static_cast<std::uint32_t>(end - total));
                    }
                    arcs_of[i].push_back(arc.get());
                    window.arcs.push_back(std::move(arc));
                }
            }
        }
        std::size_t region = 0;
        for (const auto body : loop.bodies)
            if (reached_[body])
                region = std::max(region, pack_body(body, body == middle && !in_window.empty() ? &window : nullptr));
        for (std::size_t i = 0; i < in_window.size(); ++i) {
            auto& rule = plan_.rules[in_window[i]->site][in_window[i]->rule];
            rule.copies = window.copies;
            rule.copy_offset.clear();
            for (const auto* arc : arcs_of[i]) rule.copy_offset.push_back(arc->offset);
        }
        auto at = region;
        for (const auto& c : rotating_rules_[node]) {
            auto& rule = plan_.rules[c.site][c.rule];
            if (!rule.copy_offset.empty()) continue;   // (on the window)
            rule.offset = at;
            at = checked_sum(at, checked_product(rule.stride, static_cast<std::size_t>(rule.copies)));
        }
        plan_.blocks.push_back({node, at, region, at - region});
        return at;
    }

    // An exact loop (decision 10b): pass p runs bodies[p], each once, so the passes are segments of one timeline:
    // every body's items and child blocks in their segment, each carried class (a site of one pass) the straight
    // span from its making in segment q to its free in segment q + k, all packed together. A class whose passes
    // are not one, or whose free is not in its pass q + k's body, keeps a rotation area after the packing.
    std::size_t pack_exact_loop(std::uint32_t node) {
        const auto& loop = p_.loops[node];
        const auto n = count(node);
        std::vector<std::uint32_t> body_of, segment;   // per pass
        std::uint64_t at_time = 0;
        for (std::int64_t pass = 0; pass < n; ++pass) {
            body_of.push_back(loop_body_for(loop, pass, n));
            if (at_time >= std::numeric_limits<std::uint32_t>::max())
                throw std::range_error("plan offsets: a timeline too long");
            segment.push_back(static_cast<std::uint32_t>(at_time));
            at_time += static_cast<std::uint64_t>(p_.bodies[body_of.back()].size()) + 1;
        }
        std::vector<Item*> items;
        std::vector<Blocks> blocks(body_of.size());
        for (std::size_t pass = 0; pass < body_of.size(); ++pass)
            if (reached_[body_of[pass]]) gather(body_of[pass], segment[pass], items, blocks[pass]);
        std::vector<std::pair<const Carried*, Item*>> spans;
        std::vector<std::unique_ptr<Item>> arcs;
        for (const auto& c : rotating_rules_[node]) {
            const auto& rule = plan_.rules[c.site][c.rule];
            const auto [first, last] = rule.passes.at(rule.depth - 1);
            if (first != last || last + c.k >= n) continue;
            const auto made_in = body_of[static_cast<std::size_t>(first)];
            const auto freed_in = body_of[static_cast<std::size_t>(first + c.k)];
            if (ancestor(site_body_[c.site], rule.depth) != made_in || ancestor(c.free_body, rule.depth) != freed_in)
                continue;
            const auto start = static_cast<std::uint64_t>(segment[static_cast<std::size_t>(first)]) +
                               position_in(made_in, site_body_[c.site], site_op_[c.site]);
            const auto end = static_cast<std::uint64_t>(segment[static_cast<std::size_t>(first + c.k)]) +
                             position_in(freed_in, c.free_body, c.free_op);
            if (end >= std::numeric_limits<std::uint32_t>::max()) throw std::range_error("plan offsets: a timeline too long");
            arcs.push_back(item_of(rule.stride, static_cast<std::uint32_t>(start), static_cast<std::uint32_t>(end)));
            spans.emplace_back(&c, arcs.back().get());
            items.push_back(arcs.back().get());
        }
        const auto region = pack(items);
        for (const auto& b : blocks) b.place(plan_);
        std::vector<std::uint8_t> on_timeline(rotating_rules_[node].size(), 0);
        for (const auto& [c, arc] : spans) {
            auto& rule = plan_.rules[c->site][c->rule];
            rule.offset = arc->offset;
            rule.copies = 1;
            on_timeline[static_cast<std::size_t>(c - rotating_rules_[node].data())] = 1;
        }
        auto at = region;
        for (std::size_t i = 0; i < rotating_rules_[node].size(); ++i) {
            if (on_timeline[i]) continue;
            const auto& c = rotating_rules_[node][i];
            auto& rule = plan_.rules[c.site][c.rule];
            rule.offset = at;
            at = checked_sum(at, checked_product(rule.stride, static_cast<std::size_t>(rule.copies)));
        }
        plan_.blocks.push_back({node, at, region, at - region});
        return at;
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

std::size_t OffsetPlan::offset(std::uint32_t site, std::span<const std::int64_t> passes) const {
    const auto& site_rules = rules.at(site);
    const auto& loops = site_loops.at(site);
    for (const auto& rule : site_rules) {
        if (!rule.matches(passes)) continue;
        std::size_t at = 0;
        for (std::uint32_t d = 0; d < rule.depth; ++d) at += loop_offset.at(loops.at(d));
        at += rule.offset;
        if (rule.kind == OffsetRule::Kind::Rotating) {
            const auto pass = passes[rule.depth - 1] - rule.rotation_base;
            const auto copy = ((pass % rule.copies) + rule.copies) % rule.copies;
            // (on a cyclic window each copy has its own offset, block-relative, and the rule's `offset` is 0; in a
            //  rotation area the copies follow one another from `offset`)
            if (!rule.copy_offset.empty()) at += rule.copy_offset.at(static_cast<std::size_t>(copy));
            else at += static_cast<std::size_t>(copy) * rule.stride;
        }
        return at + rule.index(passes) * rule.unit;
    }
    throw std::logic_error("plan offsets: no rule places site " + std::to_string(site) + " at these passes");
}

std::string OffsetPlan::describe(std::size_t limit) const {
    constexpr double mib = 1048576.0;
    auto sorted = blocks;
    // (largest first, ties by loop node: two checks of one variant list the same loops)
    std::sort(sorted.begin(), sorted.end(), [](const LoopBlock& a, const LoopBlock& b) {
        return a.block != b.block ? a.block > b.block : a.node < b.node;
    });
    const auto in_mib = [](std::size_t bytes) { return fmt::format("{:.1f}", static_cast<double>(bytes) / mib); };
    std::string out = "never_freed_mib=" + in_mib(never_freed) + " loops=" + std::to_string(blocks.size());
    for (std::size_t i = 0; i < sorted.size() && i < limit; ++i)
        out += " [loop " + std::to_string(sorted[i].node) + " block=" + in_mib(sorted[i].block) + " bodies=" +
               in_mib(sorted[i].bodies) + " rotation=" + in_mib(sorted[i].rotation) + "]";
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
        const auto at = plan_.offset(site, passes);
        ++checked_;
        if (!bytes) return at;
        const auto fail = [&](const std::string& why) {
            error_ = "site " + std::to_string(site) + " at " + std::to_string(at) + " +" + std::to_string(bytes) + ": " + why;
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
    if (!error_.empty() || !bytes) return;
    const auto it = live_.find(offset);
    if (it == live_.end() || it->second != bytes) {
        error_ = "a free of no live instance at " + std::to_string(offset);
        return;
    }
    live_bytes_ -= bytes;
    live_.erase(it);
}

}  // namespace foxburrow::plan
