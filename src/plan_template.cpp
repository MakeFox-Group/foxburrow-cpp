#include "foxburrow/plan_template.hpp"
#include "foxburrow/plan_offsets.hpp"

#include "foxburrow/plan_operator.hpp"
#include "foxburrow/size_class.hpp"

#include <boost/container/small_vector.hpp>
#include <boost/unordered/unordered_flat_map.hpp>
#include <boost/unordered/unordered_flat_set.hpp>
#include <spdlog/fmt/fmt.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <tuple>
#include <utility>

namespace foxburrow::plan {

// ---- PoolSimulation ----------------------------------------------------------------------------------------

namespace {
// Capacity for n elements, grown geometrically: reserve(n) alone sets exactly n, so a vector reserved one
// element ahead on every growth reallocated and copied itself every time (quadratic in the pool's slots).
template <class T>
void reserve_at_least(std::vector<T>& v, std::size_t n) {
    if (v.capacity() < n) v.reserve(std::max(n, v.capacity() * 2));
}
}  // namespace

std::size_t PoolSimulation::allocate(std::size_t asked) {
    // (every check and allocation first, every change after: a throw leaves the simulation as it was)
    std::size_t charged = asked;
    auto it = free_.end();
    if (capture_ && asked) {
        // best fit: the smallest free size that holds the request
        it = std::lower_bound(free_.begin(), free_.end(), asked,
                              [](const auto& run, std::size_t size) { return run.first < size; });
        // (the smallest that holds it is the one to test: a larger free size serves it less)
        if (it != free_.end() && !pool_block_serves(it->first, asked)) it = free_.end();
        if (it != free_.end()) charged = it->first;
    }
    const auto live = checked_resource_add(live_, charged);
    if (capture_ && asked && it == free_.end()) {
        const auto pool = checked_resource_add(pool_, asked);
        reserve_at_least(slot_sizes_, slot_sizes_.size() + 1);
        reserve_at_least(free_, slot_sizes_.size() + 1);
        slot_sizes_.push_back(asked);   // (no throw: reserved)
        pool_ = pool;
    } else if (it != free_.end()) {
        if (--it->second == 0) free_.erase(it);
        --free_count_;
    }
    live_ = live;
    peak_ = std::max(peak_, live_);
    return charged;
}

void PoolSimulation::cancel(std::size_t charged, std::size_t peak_before) noexcept {
    release_owned(charged);
    peak_ = std::max(peak_before, live_);
}

void PoolSimulation::add_slots(const std::vector<std::size_t>& sizes) {
    reserve_at_least(slot_sizes_, slot_sizes_.size() + sizes.size());
    slot_sizes_.insert(slot_sizes_.end(), sizes.begin(), sizes.end());
    reserve_at_least(free_, slot_sizes_.size());
}

void PoolSimulation::release(std::size_t charged) {
    if (charged > live_) throw std::logic_error("plan: a replayed free exceeds the live bytes");
    // (an owned free relies on the free list never holding more slots than the pool grew: a replay that would
    // break it is a replay fault, said here rather than reallocating inside release_owned)
    if (capture_ && charged && free_count_ >= slot_sizes_.size())
        throw std::logic_error("plan: a replayed free returns more slots than the pool grew");
    release_owned(charged);
}

void PoolSimulation::release_owned(std::size_t charged) noexcept {
    live_ -= std::min(charged, live_);
    // (within the capacity add_slots reserved: no allocation)
    if (!charged || !capture_) return;
    const auto it = std::lower_bound(free_.begin(), free_.end(), charged,
                                     [](const auto& run, std::size_t size) { return run.first < size; });
    if (it != free_.end() && it->first == charged) ++it->second;
    else free_.insert(it, {charged, 1u});
    ++free_count_;
}

std::string pool_growths_text(const std::vector<PoolGrowth>& growths, const std::vector<HolderFree>& freed) {
    std::string at;
    std::set<std::size_t> holders, said;
    for (const auto& g : growths) {
        at += fmt::format(" {}:{}", g.ordinal, g.asked);
        if (g.holder != 0) {
            at += fmt::format("<{}", g.holder);
            holders.insert(g.holder);
        }
    }
    if (!holders.empty()) at += freed.empty() ? "; holders freed: none" : "; holders freed:";
    for (const auto& f : freed) {
        at += fmt::format(" {}>{}", f.holder, f.at);
        if (f.mark != 0) at += f.mark;
        said.insert(f.holder);
    }
    const auto unfreed = std::count_if(holders.begin(), holders.end(), [&](std::size_t h) { return !said.count(h); });
    if (!holders.empty()) at += fmt::format("; unfreed at retirement {}", unfreed);
    return at;
}

PoolGrowthReplay replay_pool_growths(const std::vector<ReplayAllocation>& record, std::uint32_t sim) {
    constexpr std::size_t kNone = std::numeric_limits<std::size_t>::max();
    struct Block {
        std::size_t bytes = 0, ordinal = 0;
        bool live = false, holder = false;
    };
    PoolGrowthReplay out;
    std::vector<Block> blocks;   // (a pool's blocks number tens to hundreds: scanned whole, as the census scans)
    std::vector<std::size_t> block_of(record.size(), kNone);
    std::vector<std::pair<std::size_t, std::size_t>> frees;   // (the record's length at the free, the allocation)
    for (std::size_t i = 0; i < record.size(); ++i) {
        const auto& a = record[i];
        if (a.sim == sim) out.simulated = std::max(out.simulated, a.pool_after);
        if (a.sim != sim || a.bytes == 0 || a.freed == ReplayAllocation::kNotFreed) continue;
        if (a.freed <= i || a.freed > record.size())
            throw std::logic_error("plan: a recorded free outside its allocation's life");
        frees.emplace_back(a.freed, i);
    }
    // (by place, then as the program freed them: the holders' frees said in the run's order)
    std::sort(frees.begin(), frees.end(), [&](const auto& x, const auto& y) {
        return x.first != y.first ? x.first < y.first : record[x.second].free_order < record[y.second].free_order;
    });
    auto next = frees.begin();
    const auto free_before = [&](std::size_t position) {
        for (; next != frees.end() && next->first <= position; ++next) {
            auto& b = blocks.at(block_of.at(next->second));
            b.live = false;
            if (b.holder) {
                b.holder = false;
                out.holder_freed.push_back({b.ordinal, out.allocations, 0});
            }
        }
    };
    for (std::size_t i = 0; i < record.size(); ++i) {
        free_before(i);
        const auto& a = record[i];
        // (a 0-byte allocation is no pool allocation: VmmSpace refuses them, PoolSimulation charges nothing)
        if (a.sim != sim || a.bytes == 0) continue;
        ++out.allocations;
        // (best fit, PoolSimulation's: the smallest free block that holds it, taken only if the rule allows it)
        auto best = kNone;
        for (std::size_t k = 0; k < blocks.size(); ++k)
            if (!blocks[k].live && blocks[k].bytes >= a.bytes &&
                (best == kNone || blocks[k].bytes < blocks[best].bytes))
                best = k;
        if (best != kNone && pool_block_serves(blocks[best].bytes, a.bytes)) {
            blocks[best].live = true;
            blocks[best].ordinal = out.allocations;
            block_of[i] = best;
            continue;
        }
        // (the census's holder: the smallest live block the rule allows, the earliest taken of equal ones)
        auto holder = kNone;
        for (std::size_t k = 0; k < blocks.size(); ++k) {
            const auto& b = blocks[k];
            if (b.live && pool_block_serves(b.bytes, a.bytes) &&
                (holder == kNone || b.bytes < blocks[holder].bytes ||
                 (b.bytes == blocks[holder].bytes && b.ordinal < blocks[holder].ordinal)))
                holder = k;
        }
        if (holder != kNone) blocks[holder].holder = true;
        out.growths.push_back({out.allocations, a.bytes, holder == kNone ? 0 : blocks[holder].ordinal});
        block_of[i] = blocks.size();
        blocks.push_back({a.bytes, out.allocations, true, false});
        out.pool = checked_resource_add(out.pool, a.bytes);
    }
    free_before(record.size());
    return out;
}

std::vector<std::size_t> PoolSimulation::free_slots() const {
    std::vector<std::size_t> out;
    out.reserve(free_count_);
    for (const auto& [size, count] : free_) out.insert(out.end(), count, size);
    return out;
}

void PoolSimulation::touch(std::size_t transient) {
    peak_ = std::max(peak_, checked_resource_add(live_, transient));
}

void PoolSimulation::extrapolate(std::size_t live_rise, std::size_t pool_rise,
                                 const std::vector<std::size_t>& new_slots, std::size_t peak) {
    live_ = checked_resource_add(live_, live_rise);
    pool_ = checked_resource_add(pool_, pool_rise);
    add_slots(new_slots);
    peak_ = std::max({peak_, peak, live_});
}

void PoolSimulation::apply_transition(std::int64_t live_change, const std::vector<std::size_t>& new_slots,
                                      const FreeRuns& exit, std::size_t peak) {
    std::size_t live;
    if (live_change < 0) {
        const auto drop = static_cast<std::size_t>(0 - static_cast<std::uint64_t>(live_change));
        if (drop > live_) throw std::logic_error("plan: a reused pass frees more than is live");
        live = live_ - drop;
    } else {
        live = checked_resource_add(live_, static_cast<std::size_t>(live_change));
    }
    std::size_t pool = pool_;
    for (const auto size : new_slots) pool = checked_resource_add(pool, size);
    std::size_t count = 0;
    for (const auto& run : exit) count += run.second;
    if (capture_ ? count > slot_sizes_.size() + new_slots.size() : (count || !new_slots.empty()))
        throw std::logic_error("plan: a reused pass leaves free slots the pool does not have");
    add_slots(new_slots);
    free_ = exit;
    reserve_at_least(free_, slot_sizes_.size());   // (a free never allocates)
    free_count_ = count;
    live_ = live;
    pool_ = pool;
    peak_ = std::max({peak_, peak, live_});
}

// ---- fields ------------------------------------------------------------------------------------------------

const char* plan_field_name(PlanField field) noexcept {
    switch (field) {
#define FB_PLAN_FIELD_NAME(name, bytes) case PlanField::name: return #name;
        FB_PLAN_FIELDS(FB_PLAN_FIELD_NAME)
#undef FB_PLAN_FIELD_NAME
        case PlanField::count_: break;
    }
    return "?";
}

bool plan_field_is_bytes(PlanField field) noexcept {
    switch (field) {
#define FB_PLAN_FIELD_BYTES(name, bytes) case PlanField::name: return bytes;
        FB_PLAN_FIELDS(FB_PLAN_FIELD_BYTES)
#undef FB_PLAN_FIELD_BYTES
        case PlanField::count_: break;
    }
    return false;
}

std::int64_t get_plan_field(const StageResourcePlan& plan, PlanField field) {
    switch (field) {
#define FB_PLAN_FIELD_GET(name, bytes) case PlanField::name: return static_cast<std::int64_t>(plan.name);
        FB_PLAN_FIELDS(FB_PLAN_FIELD_GET)
#undef FB_PLAN_FIELD_GET
        case PlanField::count_: break;
    }
    throw std::logic_error("plan: no such field");
}

void set_plan_field(StageResourcePlan& plan, PlanField field, std::int64_t value) {
    if (value < 0) throw std::range_error(std::string("plan: field ") + plan_field_name(field) + " evaluated negative");
    switch (field) {
#define FB_PLAN_FIELD_SET(name, bytes)                                                                      \
        case PlanField::name:                                                                               \
            if (static_cast<std::uint64_t>(value) >                                                           \
                static_cast<std::uint64_t>(std::numeric_limits<decltype(plan.name)>::max()))                  \
                throw std::range_error(std::string("plan: field ") + #name + " evaluated past its type");     \
            plan.name = static_cast<decltype(plan.name)>(value);                                              \
            return;
        FB_PLAN_FIELDS(FB_PLAN_FIELD_SET)
#undef FB_PLAN_FIELD_SET
        case PlanField::count_: break;
    }
    throw std::logic_error("plan: no such field");
}

void PlanDraft::set(PlanField field, const Dim& value) {
    set_plan_field(plan, field, value.traced_value());
    const auto e = value.expr();
    set_values.resize(fields.size(), kNotSet);
    for (std::size_t i = 0; i < fields.size(); ++i) {
        if (fields[i].first == field) {
            fields[i].second = e;
            set_values[i] = value.traced_value();
            return;
        }
    }
    fields.emplace_back(field, e);
    set_values.push_back(value.traced_value());
}

Dim PlanDraft::get(PlanField field) const {
    const auto value = get_plan_field(plan, field);
    for (std::size_t i = 0; i < fields.size(); ++i) {
        const auto& [f, expr] = fields[i];
        if (f != field || expr == kNoExpr) continue;
        if (i < set_values.size() && set_values[i] != kNotSet && set_values[i] != value)
            throw std::logic_error(std::string("plan: field ") + plan_field_name(field) +
                                   " was written directly after its expression was set");
        return Dim::symbolic(value, expr);
    }
    return Dim(value);
}

// ---- compiling a trace -------------------------------------------------------------------------------------

std::uint32_t loop_body_for(const ProgramLoop& loop, std::int64_t pass, std::int64_t n) {
    if (pass < static_cast<std::int64_t>(loop.head)) return loop.bodies.at(static_cast<std::size_t>(pass));
    if (!loop.has_middle) throw std::logic_error("plan: a pass beyond an exact loop's bodies");
    if (pass >= n - static_cast<std::int64_t>(loop.tail))
        return loop.bodies.at(loop.head + 1 + static_cast<std::size_t>(pass - (n - loop.tail)));
    return loop.bodies.at(loop.head);
}

namespace {

struct RawItem {
    enum class Kind : std::uint8_t { Alloc, Free, Use, Loop };
    Kind kind;
    std::uint32_t id;   // trace allocation, trace use, or raw loop (= repeat record)
};
using RawList = std::vector<RawItem>;
struct RawLoop {
    std::uint32_t repeat = 0;
    std::vector<RawList> passes;
};

// Where an item sits: the loops around it (repeat record and pass), outermost first, with each loop's
// ordinal among the loops of the list that holds it.
struct ChainLevel {
    std::uint32_t loop;       // raw loop
    std::int64_t pass;
    std::uint32_t ordinal;    // the loop's ordinal among its list's loops
};
using Chain = std::vector<ChainLevel>;

struct AllocPosition {
    Chain chain;
    std::uint32_t ordinal = 0;   // among its list's allocations
    bool seen = false;
};

struct LoopDecision {
    std::uint32_t head = 0, tail = 0;
    bool middle = false;
    bool pinned = false;          // valid for its traced count only
    std::int64_t lo = 0;          // with a middle: the least count it serves
    std::string why;              // with no middle: where the passes differ (the refusal names it)
};

class Compiler {
public:
    Compiler(const PlanTrace& trace, PlanVariant& out) : trace_(trace), out_(out), p_(out.program_) {}

    void run() {
        parse();
        {
            Chain c;
            record_loop_chains(root_, c, {});
        }
        // Loop decisions bottom-up, in the order loops ended (every loop a pass can refer to has ended first).
        decisions_.resize(loops_.size());
        for (const auto loop : end_order_) decide(loop);
        // Then every free, once: which counts each loop's compiled bodies serve. A loop pinned because a pass
        // among its last 4 made what is freed after the loop (a step loop's result) is decided again with that
        // pass in its tail -- a tail pass is fixed from the end, so the free names it at any count -- and every
        // free bounded again. Each round grows some position's need (each at most 4) or is the last, so this
        // ends within 4 rounds for each loop position (nested loops: more than 4 in all). A need is never lowered, and
        // one instance's need holds for every loop at its position (a need that cannot be met falls back to the
        // least tail and pins, as before the escape tail).
        for (;;) {
            bounds_.clear();
            tail_need_grew_ = false;
            Chain c;
            bound_list(root_, c);
            // (and every allocation never freed: it escapes every loop it was made in, E51)
            for (std::uint32_t a = 0; a < positions_.size(); ++a)
                if (positions_[a].seen && free_event_.at(a) < 0)
                    escapes(a, positions_[a], 0, std::nullopt, true,
                            "the loop's last pass's allocation never freed (an output)");
            if (!tail_need_grew_) break;
            for (const auto loop : end_order_) decide(loop);
        }
        p_.sims = trace_.bodies();
        p_.trace_use_site.assign(trace_.uses().size(), kNoIndex);
        p_.bodies.emplace_back();
        compile_list(root_, Chain{}, 0);
        map_uses(root_, 0);
    }

    // Where event `e` was recorded, as what a job must run for the event to be its own (E20):
    // - `when`: for every loop whose MIDDLE pass holds the event (the represented one or one folded into
    //   it; nested loops' events inside such a pass included), that the loop's count reaches the pass. A
    //   recorded pass p is the job's pass p or a later one (the passes plan_repeat skipped lie before it),
    //   and a middle pass at p exists once the count is p + tail + 1: the number is never above the true
    //   one, so a guard is asked wherever its pass may exist. Head and tail passes ask nothing: every count
    //   the loop serves has them.
    // - `folded`: the event lies in a middle pass the template folds into its loop's one middle body (a pass
    //   after the represented middle pass and before the tail). Its guards differ from the represented
    //   pass's by that pass's own position; the passes plan_repeat skipped recorded no guards at all.
    // The loop NODE a condition names is the one the pass's body holds: walked from the root body through
    // each enclosing loop's body for the pass (a loop compiles once per body of its parent, not per pass).
    struct EventScope {
        RunWhen when;
        bool folded = false;
    };
    EventScope event_scope(std::uint32_t e) const {
        struct Enclosing { std::uint32_t begin; std::uint32_t loop; std::int64_t pass; };
        std::vector<Enclosing> enclosing;
        for (std::size_t id = 0; id < loops_.size(); ++id) {
            const auto& r = trace_.repeats()[loops_[id].repeat];
            if (e <= r.begin || e >= r.end) continue;
            for (std::size_t p = 0; p < r.pass_ends.size(); ++p) {
                if (e > r.pass_ends[p]) continue;
                enclosing.push_back({r.begin, static_cast<std::uint32_t>(id), static_cast<std::int64_t>(p)});
                break;
            }
        }
        std::sort(enclosing.begin(), enclosing.end(),
                  [](const Enclosing& a, const Enclosing& b) { return a.begin < b.begin; });
        EventScope scope;
        std::uint32_t body = 0;
        for (const auto& level : enclosing) {
            const auto ordinal = loop_position_.at(level.loop).back();
            std::uint32_t seen = 0, node = kNoIndex;
            for (const auto& op : p_.bodies.at(body)) {
                if (op.kind != ProgramOp::Kind::Loop) continue;
                if (seen++ == ordinal) { node = op.a; break; }
            }
            if (node == kNoIndex) unsupported("an event's loop is not in the body that stands for its pass");
            const auto& d = decisions_.at(level.loop);
            const auto n = static_cast<std::int64_t>(loops_[level.loop].passes.size());
            const auto h = static_cast<std::int64_t>(d.head), t = static_cast<std::int64_t>(d.tail);
            if (level.pass >= n) unsupported("an event in a pass its loop did not record");
            if (d.middle && level.pass >= h && level.pass < n - t) {
                scope.when.emplace_back(node, level.pass + t + 1);
                scope.folded = scope.folded || level.pass > h;
            }
            body = body_for(p_.loops.at(node), level.pass, n);
        }
        return scope;
    }

private:
    const PlanTrace& trace_;
    PlanVariant& out_;
    Program& p_;
    RawList root_;
    std::vector<RawLoop> loops_;
    std::vector<std::uint32_t> end_order_;
    std::vector<AllocPosition> positions_;
    std::vector<std::int64_t> free_event_;     // per trace allocation: the event index of its free, or -1
    std::vector<std::int64_t> loop_end_event_; // per raw loop
    std::vector<LoopDecision> decisions_;

    [[noreturn]] void unsupported(const std::string& why) const { throw TemplateUnsupported(why); }

    void parse() {
        const auto& events = trace_.events();
        positions_.assign(trace_.allocations().size(), {});
        free_event_.assign(trace_.allocations().size(), -1);
        struct Open {
            RawList* list;
            std::uint32_t allocs = 0, loops = 0;
            std::int64_t loop = -1;   // the raw loop this list is a pass of
        };
        std::vector<Open> stack{{&root_}};
        Chain chain;
        for (std::size_t e = 0; e < events.size(); ++e) {
            const auto& ev = events[e];
            auto& top = stack.back();
            switch (ev.kind) {
                case EventKind::Alloc: {
                    auto& pos = positions_.at(ev.a);
                    pos.chain = chain;
                    pos.ordinal = top.allocs++;
                    pos.seen = true;
                    top.list->push_back({RawItem::Kind::Alloc, ev.a});
                    break;
                }
                case EventKind::Free:
                    free_event_.at(ev.a) = static_cast<std::int64_t>(e);
                    top.list->push_back({RawItem::Kind::Free, ev.a});
                    break;
                case EventKind::UseBegin:
                    top.list->push_back({RawItem::Kind::Use, ev.a});
                    break;
                case EventKind::RepeatBegin: {
                    const auto id = static_cast<std::uint32_t>(loops_.size());
                    if (ev.a != id) unsupported("repeat records out of order");
                    loops_.push_back(RawLoop{ev.a, {RawList{}}});
                    const auto ordinal = top.loops++;
                    top.list->push_back({RawItem::Kind::Loop, id});
                    chain.push_back({id, 0, ordinal});
                    stack.push_back(Open{&loops_[id].passes.back(), 0, 0, id});
                    break;
                }
                case EventKind::PassEnd: {
                    if (top.loop != static_cast<std::int64_t>(ev.a)) unsupported("a pass ended outside its repeat");
                    auto& loop = loops_[ev.a];
                    loop.passes.emplace_back();
                    stack.back() = Open{&loop.passes.back(), 0, 0, ev.a};
                    ++chain.back().pass;
                    break;
                }
                case EventKind::RepeatEnd: {
                    if (top.loop != static_cast<std::int64_t>(ev.a)) unsupported("a repeat ended out of order");
                    auto& loop = loops_[ev.a];
                    if (!loop.passes.back().empty()) unsupported("repeat " + trace_.repeats()[ev.a].name +
                                                                 " has events after its last pass");
                    loop.passes.pop_back();
                    stack.pop_back();
                    chain.pop_back();
                    end_order_.push_back(ev.a);
                    loop_end_event_.resize(loops_.size(), 0);
                    loop_end_event_[ev.a] = static_cast<std::int64_t>(e);
                    break;
                }
                case EventKind::OpBegin: case EventKind::OpEnd: case EventKind::UseEnd:
                case EventKind::RegionBegin: case EventKind::RegionEnd: case EventKind::Guard:
                    break;
            }
            // (`top` may dangle after a push: not used past the switch)
        }
        if (stack.size() != 1) unsupported("the trace ended inside a repeat");
        loop_end_event_.resize(loops_.size(), 0);
    }

    // The ref for freeing allocation `a` from a free at `chain`.
    ProgramRef make_ref(std::uint32_t a, const Chain& chain) {
        const auto& pos = positions_.at(a);
        if (!pos.seen) unsupported("a free of an allocation made before the trace");
        ProgramRef ref;
        ref.ordinal = pos.ordinal;
        std::size_t i = 0;
        for (; i < pos.chain.size() && i < chain.size(); ++i) {
            if (pos.chain[i].loop != chain[i].loop) break;
            const auto back = chain[i].pass - pos.chain[i].pass;
            if (back < 0) unsupported("a free of an allocation from a later pass");
            if (back == 0) {
                ref.levels.push_back({LevelRef::Kind::Same, 0, 0, pos.chain[i].ordinal});
            } else {
                ref.levels.push_back({LevelRef::Kind::Rel, back, 0, pos.chain[i].ordinal});
                ++i;
                break;
            }
        }
        ref.shared = static_cast<std::uint32_t>(i);
        for (; i < pos.chain.size(); ++i) {
            const auto& level = pos.chain[i];
            const auto& d = decisions_.at(level.loop);
            const auto n = static_cast<std::int64_t>(loops_[level.loop].passes.size());
            if (level.pass < d.head || !d.middle) {
                ref.levels.push_back({LevelRef::Kind::FromStart, level.pass, 0, level.ordinal});
            } else {
                // (a middle pass named from outside pins the loop: bound_free)
                ref.levels.push_back({LevelRef::Kind::FromEnd, n - 1 - level.pass, 0, level.ordinal});
            }
        }
        return ref;
    }

    static constexpr std::uint32_t kNoAllocation = std::numeric_limits<std::uint32_t>::max();
    // (an allocation's maker, for a refusal's words)
    std::string maker_of(std::uint32_t a) const {
        const auto& allocation = trace_.allocations().at(a);
        std::string out = allocation.maker < trace_.names().size() ? trace_.names()[allocation.maker] : "?";
        if (allocation.use >= 0) out += "/" + trace_.uses()[allocation.use].kind;
        return out;
    }

    // Tokens of a list, for comparing passes (nested loops encoded pass by pass).
    // `marks` (when given): where each of the list's own records begins in `out`, and what it is.
    void encode(const RawList& list, Chain& chain, std::vector<std::int64_t>& out,
                std::vector<std::pair<std::size_t, std::string>>* marks = nullptr,
                std::vector<std::uint32_t>* mark_allocations = nullptr) {
        const auto& allocations = trace_.allocations();
        std::uint32_t loop_ordinal = 0;
        for (std::size_t i = 0; i < list.size(); ++i) {
            const auto& item = list[i];
            if (marks) {
                std::string what;
                switch (item.kind) {
                    // (the formula is added for the one record a refusal names: record() below)
                    case RawItem::Kind::Alloc: what = "allocation by " + maker_of(item.id); break;
                    case RawItem::Kind::Free: what = "free of " + maker_of(item.id); break;
                    case RawItem::Kind::Use: what = "operator " + trace_.uses().at(item.id).kind; break;
                    case RawItem::Kind::Loop: what = "repeat " + trace_.repeats()[loops_[item.id].repeat].name; break;
                }
                marks->emplace_back(out.size(), std::move(what));
                if (mark_allocations)
                    mark_allocations->push_back(item.kind == RawItem::Kind::Alloc ? item.id : kNoAllocation);
            }
            switch (item.kind) {
                case RawItem::Kind::Alloc: {
                    const auto& a = allocations.at(item.id);
                    out.push_back(1);
                    out.push_back(a.use >= 0 ? -1 : static_cast<std::int64_t>(a.formula));
                    out.push_back(a.body);
                    break;
                }
                case RawItem::Kind::Free: {
                    const auto ref = make_ref(item.id, chain);
                    out.push_back(2);
                    out.push_back(ref.shared);
                    out.push_back(ref.ordinal);
                    for (const auto& l : ref.levels) {
                        out.push_back(static_cast<std::int64_t>(l.kind));
                        out.push_back(l.k);
                        out.push_back(l.loop);
                    }
                    out.push_back(-7);
                    break;
                }
                case RawItem::Kind::Use: {
                    const auto& u = trace_.uses().at(item.id);
                    out.push_back(3);
                    out.push_back(static_cast<std::int64_t>(std::hash<std::string>{}(u.kind)));
                    for (const auto& d : u.geometry)
                        out.push_back(d.is_symbolic() ? static_cast<std::int64_t>(d.expr()) : -d.traced_value() - 16);
                    out.push_back(-8);
                    out.insert(out.end(), u.flags.begin(), u.flags.end());
                    out.push_back(-9);
                    break;
                }
                case RawItem::Kind::Loop: {
                    const auto& loop = loops_[item.id];
                    const auto& r = trace_.repeats()[loop.repeat];
                    out.push_back(4);
                    out.push_back(static_cast<std::int64_t>(r.count));
                    out.push_back(static_cast<std::int64_t>(loop.passes.size()));
                    for (std::size_t p = 0; p < loop.passes.size(); ++p) {
                        chain.push_back({item.id, static_cast<std::int64_t>(p), loop_ordinal});
                        encode(loop.passes[p], chain, out);
                        chain.pop_back();
                        out.push_back(-10);
                    }
                    ++loop_ordinal;
                    break;
                }
            }
        }
    }

    Chain chain_of_loop(std::uint32_t loop) const {
        // (the chain of a loop's own passes: found from any allocation or the parse; recomputed here from
        // the repeat nesting by scanning positions is costly, so it is stored during decide's caller walk)
        return loop_chains_.at(loop);
    }
    std::unordered_map<std::uint32_t, Chain> loop_chains_;

    // Each raw loop's chain, and its structural position: the loop ordinals from the root, pass indices
    // left out. Every raw loop at one position (the same loop in another pass of an enclosing loop) shares
    // one compiled body, so the bounds below are kept per position (conservative for the others).
    void record_loop_chains(const RawList& list, Chain& chain, const std::vector<std::uint32_t>& position) {
        std::uint32_t ordinal = 0;
        for (const auto& item : list) {
            if (item.kind != RawItem::Kind::Loop) continue;
            loop_chains_[item.id] = chain;
            auto own = position;
            own.push_back(ordinal);
            const auto& loop = loops_[item.id];
            for (std::size_t p = 0; p < loop.passes.size(); ++p) {
                chain.push_back({item.id, static_cast<std::int64_t>(p), ordinal});
                record_loop_chains(loop.passes[p], chain, own);
                chain.pop_back();
            }
            loop_position_[item.id] = std::move(own);
            ++ordinal;
        }
    }
    std::unordered_map<std::uint32_t, std::vector<std::uint32_t>> loop_position_;

    struct Bounds {
        bool pinned = false;     // its traced count only
        std::int64_t lo = 0;     // the least count its bodies serve
        std::string why;         // the first free that pinned it (the refusal names it)
    };
    std::map<std::vector<std::uint32_t>, Bounds> bounds_;
    Bounds& bounds_of(std::uint32_t loop) { return bounds_[loop_position_.at(loop)]; }
    // Per loop position: the least tail that holds every pass among its last 4 whose allocation is freed from
    // outside the loop (decide() asks for it; bound_free records it as it pins).
    std::map<std::vector<std::uint32_t>, std::uint32_t> tail_need_;
    bool tail_need_grew_ = false;
    std::uint32_t tail_need(std::uint32_t loop) const {
        const auto it = tail_need_.find(loop_position_.at(loop));
        return it == tail_need_.end() ? 0 : it->second;
    }
    static constexpr std::int64_t kNeverFreed = -2;   // (pin's `freed` for an allocation the trace never frees)
    void pin(std::uint32_t loop, std::uint32_t a, std::int64_t made, std::int64_t freed, const char* how) {
        auto& b = bounds_of(loop);
        if (!b.pinned)
            b.why = "the free of " + maker_of(a) + " (made in pass " + std::to_string(made) +
                    (freed == kNeverFreed ? std::string(", never freed")
                     : freed < 0          ? std::string(", freed outside the loop")
                                          : ", freed in pass " + std::to_string(freed)) +
                    "): " + how;
        b.pinned = true;
    }

    // Every free of the trace (every raw pass, not only the compiled ones), as compile_list will emit it.
    void bound_list(const RawList& list, Chain& chain) {
        std::uint32_t loop_ordinal = 0;
        for (std::size_t i = 0; i < list.size(); ++i) {
            const auto& item = list[i];
            if (item.kind == RawItem::Kind::Free) {
                std::size_t run_end = i, ranged = 0;
                if (free_range(list, i, chain, run_end, &ranged)) {
                    // (the ranged level names no single middle pass; every other level of each free is
                    // bounded as a single free's would be)
                    for (auto k = i; k <= run_end; ++k) bound_free(list[k].id, chain, ranged);
                    i = run_end;
                    continue;
                }
                bound_free(item.id, chain);
            } else if (item.kind == RawItem::Kind::Loop) {
                const auto& loop = loops_[item.id];
                for (std::size_t p = 0; p < loop.passes.size(); ++p) {
                    chain.push_back({item.id, static_cast<std::int64_t>(p), loop_ordinal});
                    bound_list(loop.passes[p], chain);
                    chain.pop_back();
                }
                ++loop_ordinal;
            }
        }
    }

    // Where a free at count n' lands must be where it landed in the trace:
    // - a Rel reference (the free k passes after the allocation, in loop L): from a tail pass into the
    //   middle, L's middle must reach back that far (a least count); from a tail pass into the head, the
    //   target moves with the count (pinned); from a middle pass into the head, the trace must also have
    //   had middle passes freeing middle passes at that distance, or a longer middle would free a middle
    //   allocation the trace never freed this way (pinned);
    // - a pass of a loop the free is not inside, named from outside: a head or tail pass is fixed; a
    //   middle pass is a different allocation at another count (pinned).
    // `ranged`: a level a range covers (no bound from it).
    void bound_free(std::uint32_t a, const Chain& chain, std::optional<std::size_t> ranged = std::nullopt) {
        const auto& pos = positions_.at(a);
        if (!pos.seen) return;   // (make_ref refuses it)
        // (a free a MIDDLE pass q makes of what is not a middle pass's -- a head pass's allocation, or one
        // from outside the loop -- is made only on a job whose count has that pass, q + tail + 1: at a
        // lesser count the allocation would be left, where the job's own code may well free it elsewhere)
        const auto needs_middle_pass = [&](const ChainLevel& freer) {
            const auto& d = decisions_.at(freer.loop);
            if (!d.middle) return;
            const auto n = static_cast<std::int64_t>(loops_[freer.loop].passes.size());
            const auto h = static_cast<std::int64_t>(d.head), t = static_cast<std::int64_t>(d.tail);
            if (freer.pass >= h && freer.pass < n - t)
                bounds_of(freer.loop).lo = std::max(bounds_of(freer.loop).lo, freer.pass + t + 1);
        };
        std::size_t i = 0;
        std::size_t freer_only = chain.size();   // the freer's levels from here on do not hold the allocation
        for (; i < pos.chain.size() && i < chain.size(); ++i) {
            if (pos.chain[i].loop != chain[i].loop) break;
            const auto back = chain[i].pass - pos.chain[i].pass;
            if (back == 0) continue;
            const auto loop = chain[i].loop;
            const auto& d = decisions_.at(loop);
            if (d.middle) {
                const auto n = static_cast<std::int64_t>(loops_[loop].passes.size());
                const auto h = static_cast<std::int64_t>(d.head), t = static_cast<std::int64_t>(d.tail);
                const auto q = chain[i].pass, target = pos.chain[i].pass;
                if (q >= n - t) {
                    const auto m = q - (n - t);
                    if (target < h) pin(loop, a, target, q, "a tail pass freeing a head pass's allocation");
                    else if (target < n - t) bounds_of(loop).lo = std::max(bounds_of(loop).lo, h + t + back - m);
                } else if (q >= h && target < h && n - t - h <= back) {
                    pin(loop, a, target, q, "a middle pass freeing a head pass's allocation, at a distance the "
                                            "middle passes never freed each other's");
                } else if (target < h) {
                    needs_middle_pass(chain[i]);
                }
            }
            freer_only = i + 1;
            ++i;
            break;
        }
        if (freer_only == chain.size()) freer_only = std::min(i, chain.size());
        for (auto k = freer_only; k < chain.size(); ++k) needs_middle_pass(chain[k]);
        escapes(a, pos, i, ranged, false, "a middle pass's allocation freed from outside its loop");
    }

    // A middle pass's allocation that leaves its loop -- freed from outside it, or never freed at all (a stage's
    // output: E51, a sampler's last latent update) -- pins the loop and asks for a tail that holds its pass, so a run
    // of any count walks its last passes on the passes that make what escapes: on a middle pass instead, the
    // allocation's rule frees it in a next pass the run never makes, and the run holds it past the plan (MOSS
    // denoise's sampler_steps, before E51's fix: 4 traced passes, head 2, middle 2, tail 0 -- a run whose middle count
    // was odd ended on the first middle pass; 114 held runs a day. It now replays 5, and compiles with a tail). The levels of `pos.chain` from `from` are each a loop the
    // allocation was made in; `ranged`, a free range's level, is skipped. `never_freed`: the allocation is never
    // freed, and only a level whose pass is the loop's LAST traced pass escapes -- the chain's end, a step loop's
    // output; a never-freed allocation of every pass (an accumulator: a per-step list, a video's frames) asks a tail
    // of 1 for its last pass only, its middle passes' instances the middle's own kept work, which a middle body
    // repeats at any count (pinning those would make every such loop exact-count only).
    void escapes(std::uint32_t a, const AllocPosition& pos, std::size_t from, std::optional<std::size_t> ranged,
                 bool never_freed, const char* how) {
        for (auto i = from; i < pos.chain.size(); ++i) {
            if (ranged && i == *ranged) continue;
            const auto& level = pos.chain[i];
            const auto& d = decisions_.at(level.loop);
            const auto n = static_cast<std::int64_t>(loops_[level.loop].passes.size());
            if (never_freed && level.pass != n - 1) continue;
            if (d.middle && level.pass >= d.head && n - 1 - level.pass >= d.tail) {
                pin(level.loop, a, level.pass, never_freed ? kNeverFreed : -1, how);
                const auto need = n - level.pass;   // (the tail that holds the pass)
                auto& want = tail_need_[loop_position_.at(level.loop)];
                if (need <= 4 && need > want) {
                    want = static_cast<std::uint32_t>(need);
                    tail_need_grew_ = true;
                }
            }
        }
    }

    void decide(std::uint32_t loop_id) {
        const auto& loop = loops_[loop_id];
        const auto n = static_cast<std::int64_t>(loop.passes.size());
        std::vector<std::vector<std::int64_t>> tokens(static_cast<std::size_t>(n));
        auto chain = chain_of_loop(loop_id);
        const auto ordinal_here = [&]() -> std::uint32_t {
            // this loop's ordinal in its parent list
            const auto& parent = chain.empty() ? root_ : loops_[chain.back().loop].passes[chain.back().pass];
            std::uint32_t o = 0;
            for (const auto& item : parent) {
                if (item.kind != RawItem::Kind::Loop) continue;
                if (item.id == loop_id) return o;
                ++o;
            }
            unsupported("a loop not found in its parent");
        }();
        for (std::int64_t p = 0; p < n; ++p) {
            chain.push_back({loop_id, p, ordinal_here});
            encode(loop.passes[static_cast<std::size_t>(p)], chain, tokens[static_cast<std::size_t>(p)]);
            chain.pop_back();
        }
        LoopDecision best;
        best.head = static_cast<std::uint32_t>(n);   // every pass its own body: exact count only
        best.pinned = true;
        bool found = false;
        // (the head holds a step loop's warm-up AND its history's reach: a multistep sampler whose step frees the
        //  output of k steps back frees a pre-loop or head pass's in its first k middle steps, so its head is
        //  warm-up + k -- UniPC at order 3: 2 + 3 = 5. At most 8 serves every multistep order to 4; the tail,
        //  the lower-order final steps, at most 4. A loop shorter than head + tail + 2 stays exact. The tail is at
        //  least what the loop's escaping last passes need (tail_need, from bound_free); with none that fits, the
        //  least tail, and bound_free pins as before.)
        const auto search = [&](std::int64_t least_tail) {
            for (std::int64_t total = least_tail; total <= 12 && !found; ++total) {
                for (std::int64_t h = 0; h <= std::min<std::int64_t>(8, total - least_tail) && !found; ++h) {
                    const auto t = total - h;
                    if (t > 4 || h + t + 2 > n) continue;
                    bool same = true;
                    for (auto p = h + 1; p < n - t && same; ++p) same = tokens[p] == tokens[h];
                    if (!same) continue;
                    // (a middle is MADE only from two or more middle passes the trace had, the test above;
                    // made, it serves every count that has the head and the tail, with no middle pass or
                    // with one too: the replay maps any such count's passes onto the bodies, and what a
                    // lesser count would miss is asked for where it is found -- bound_free raises this
                    // for the references, and a guard taken in a middle pass is asked only of a job that
                    // has the pass, event_scope. Each such count is its own class to R3, count_class: its
                    // first job is traced in full before the template answers there. E20.)
                    best = LoopDecision{static_cast<std::uint32_t>(h), static_cast<std::uint32_t>(t), true, false,
                                        h + t, {}};
                    found = true;
                }
            }
        };
        const auto need = static_cast<std::int64_t>(tail_need(loop_id));
        search(need);
        if (!found && need > 0) search(0);
        if (!found) {
            // (which passes repeat their predecessor, and where the first that does not after pass 1 parts from
            //  it: the record each holds at the first differing token)
            std::string same;
            std::optional<std::int64_t> parts;
            for (std::int64_t p = 1; p < n; ++p) {
                const bool equal = tokens[static_cast<std::size_t>(p)] == tokens[static_cast<std::size_t>(p - 1)];
                same += equal ? 'Y' : 'N';
                if (!equal && p >= 2 && !parts) parts = p;
            }
            best.why = n < 2 ? std::to_string(n) + " recorded pass" + (n == 1 ? "" : "es") + ": too few to compare"
                             : std::to_string(n) + " recorded passes, each the same as the one before: " + same;
            if (parts) {
                const auto& a = tokens[static_cast<std::size_t>(*parts - 1)];
                const auto& b = tokens[static_cast<std::size_t>(*parts)];
                std::size_t at = 0;
                while (at < a.size() && at < b.size() && a[at] == b[at]) ++at;
                // (the two passes encoded again with their records named: only for a refusal's words)
                const auto record = [&](std::int64_t p) -> std::string {
                    std::vector<std::int64_t> again;
                    std::vector<std::pair<std::size_t, std::string>> m;
                    std::vector<std::uint32_t> allocated;
                    chain.push_back({loop_id, p, ordinal_here});
                    encode(loop.passes[static_cast<std::size_t>(p)], chain, again, &m, &allocated);
                    chain.pop_back();
                    if (at >= again.size()) return "its end (" + std::to_string(m.size()) + " records)";
                    std::string what = "its end";
                    std::size_t index = 0;
                    for (std::size_t r = 0; r < m.size() && m[r].first <= at; ++r) { what = m[r].second; index = r; }
                    if (index < allocated.size() && allocated[index] != kNoAllocation) {
                        const auto& a = trace_.allocations().at(allocated[index]);
                        if (a.use < 0 && a.formula != kNoExpr) {
                            auto formula = trace_.pool().to_string(a.formula);
                            if (formula.size() > 240) formula = formula.substr(0, 240) + "...";
                            what += " of " + formula;
                        }
                    }
                    return "record " + std::to_string(index) + " of " + std::to_string(m.size()) + " (" + what + ")";
                };
                best.why += "; pass " + std::to_string(*parts) + " parts from pass " + std::to_string(*parts - 1) +
                            " at " + record(*parts) + " against " + record(*parts - 1);
            }
        }
        decisions_[loop_id] = best;
    }

    // Emits a body for `list` at `chain` into body index `body`.
    void compile_list(const RawList& list, Chain chain, std::uint32_t body) {
        const auto& allocations = trace_.allocations();
        std::uint32_t loop_ordinal = 0;
        for (std::size_t i = 0; i < list.size(); ++i) {
            const auto& item = list[i];
            switch (item.kind) {
                case RawItem::Kind::Alloc: {
                    const auto& a = allocations.at(item.id);
                    ProgramSite site;
                    site.sim = a.body;
                    if (a.use >= 0) {
                        site.use = use_site(static_cast<std::uint32_t>(a.use));
                        const auto& ws = trace_.uses()[a.use].workspaces;
                        site.workspace = static_cast<std::uint32_t>(
                            std::find(ws.begin(), ws.end(), item.id) - ws.begin());
                    } else {
                        if (!a.explained || a.formula == kNoExpr)
                            unsupported("allocation " + std::to_string(item.id) + " has no formula");
                        site.bytes = a.formula;
                    }
                    if (a.maker < trace_.names().size()) site.maker = trace_.names()[a.maker];
                    if (a.use >= 0) site.maker += "/" + trace_.uses()[a.use].kind;
                    site.input = a.input;
                    site.prepared = a.prepared;
                    p_.sites.push_back(std::move(site));
                    p_.bodies[body].push_back({ProgramOp::Kind::Alloc, static_cast<std::uint32_t>(p_.sites.size() - 1)});
                    break;
                }
                case RawItem::Kind::Free: {
                    // a run of frees of one site over every pass of a finished loop: one FreeRange
                    std::size_t run_end = i;
                    auto ref = make_ref(item.id, chain);
                    if (const auto range = free_range(list, i, chain, run_end)) {
                        p_.refs.push_back(*range);
                        p_.bodies[body].push_back({ProgramOp::Kind::FreeRange, static_cast<std::uint32_t>(p_.refs.size() - 1)});
                        i = run_end;
                        break;
                    }
                    p_.refs.push_back(std::move(ref));
                    p_.bodies[body].push_back({ProgramOp::Kind::Free, static_cast<std::uint32_t>(p_.refs.size() - 1)});
                    break;
                }
                case RawItem::Kind::Use:
                    p_.bodies[body].push_back({ProgramOp::Kind::Use, use_site(item.id)});
                    break;
                case RawItem::Kind::Loop: {
                    const auto node = static_cast<std::uint32_t>(p_.loops.size());
                    p_.loops.emplace_back();
                    p_.bodies[body].push_back({ProgramOp::Kind::Loop, node});
                    compile_loop(item.id, chain, loop_ordinal, node);
                    ++loop_ordinal;
                    break;
                }
            }
        }
    }

    std::optional<ProgramRef> free_range(const RawList& list, std::size_t start, const Chain& chain,
                                         std::size_t& run_end, std::size_t* ranged_level = nullptr) {
        // frees list[start..] of allocations whose refs differ only in one finished level's pass
        const auto first = make_ref(list[start].id, chain);
        std::optional<std::size_t> level;
        std::vector<std::int64_t> passes;
        const auto pass_at = [&](std::uint32_t a, std::size_t lv) {
            return positions_.at(a).chain.at(lv).pass;
        };
        std::size_t j = start + 1;
        for (; j < list.size() && list[j].kind == RawItem::Kind::Free; ++j) {
            const auto ref = make_ref(list[j].id, chain);
            if (ref.shared != first.shared || ref.ordinal != first.ordinal || ref.levels.size() != first.levels.size())
                break;
            std::optional<std::size_t> differs;
            bool ok = true;
            for (std::size_t lv = 0; lv < ref.levels.size() && ok; ++lv) {
                const auto& x = ref.levels[lv];
                const auto& y = first.levels[lv];
                const bool equal = x.kind == y.kind && x.k == y.k && x.loop == y.loop;
                if (equal) continue;
                if (lv < first.shared || differs) ok = false;
                else differs = lv;
            }
            if (!ok || !differs) break;
            if (level && *level != *differs) break;
            // (one loop across the run: sibling loops at the same depth are not one range)
            if (positions_.at(list[j].id).chain.at(*differs).loop != positions_.at(list[start].id).chain.at(*differs).loop)
                break;
            level = differs;
        }
        if (!level || j - start < 2) return std::nullopt;
        const auto lv = *level;
        const auto loop_id = positions_.at(list[start].id).chain.at(lv).loop;
        const auto n = static_cast<std::int64_t>(loops_[loop_id].passes.size());
        for (auto k = start; k < j; ++k) passes.push_back(pass_at(list[k].id, lv));
        const bool ascending = std::is_sorted(passes.begin(), passes.end());
        if (!ascending && !std::is_sorted(passes.rbegin(), passes.rend())) return std::nullopt;
        const auto lo = std::min(passes.front(), passes.back());
        const auto hi = std::max(passes.front(), passes.back());
        if (hi - lo + 1 != static_cast<std::int64_t>(passes.size())) return std::nullopt;   // not consecutive
        const auto& d = decisions_.at(loop_id);
        // it must cover the whole middle (the part whose length follows the count)
        if (!d.middle || lo > d.head || hi < n - 1 - d.tail) return std::nullopt;
        ProgramRef ref = first;
        auto& l = ref.levels[lv];
        l.kind = ascending ? LevelRef::Kind::RangeAsc : LevelRef::Kind::RangeDesc;
        l.k = lo;
        l.k2 = n - 1 - hi;
        run_end = j - 1;
        if (ranged_level) *ranged_level = lv;
        return ref;
    }

    void compile_loop(std::uint32_t loop_id, const Chain& chain, std::uint32_t ordinal, std::uint32_t node) {
        const auto& loop = loops_[loop_id];
        const auto& r = trace_.repeats()[loop.repeat];
        const auto& d = decisions_[loop_id];
        const auto n = static_cast<std::int64_t>(loop.passes.size());
        ProgramLoop compiled;
        compiled.name = r.name;
        compiled.count = r.count;
        // (the count the trace ran: its recorded passes and the settled middle passes it skipped)
        compiled.traced_count = r.count_value;
        compiled.head = d.head;
        compiled.tail = d.middle ? d.tail : 0;
        compiled.has_middle = d.middle;
        compiled.runs_when = runs_when_;
        std::vector<std::int64_t> represented;   // the trace pass each body is compiled from
        for (std::int64_t p = 0; p < std::min<std::int64_t>(d.head, n); ++p) represented.push_back(p);
        if (d.middle) {
            represented.push_back(d.head);
            for (auto p = n - static_cast<std::int64_t>(d.tail); p < n; ++p) represented.push_back(p);
        }
        for (const auto p : represented) {
            const auto body = static_cast<std::uint32_t>(p_.bodies.size());
            p_.bodies.emplace_back();
            compiled.bodies.push_back(body);
            (void)p;
        }
        p_.loops[node] = compiled;
        for (std::size_t b = 0; b < represented.size(); ++b) {
            auto c = chain;
            c.push_back({loop_id, represented[b], ordinal});
            // (what the middle body holds runs only on a job whose count has a middle pass)
            const bool middle_body = d.middle && represented[b] == static_cast<std::int64_t>(d.head);
            if (middle_body)
                runs_when_.emplace_back(node, static_cast<std::int64_t>(d.head) + static_cast<std::int64_t>(d.tail) + 1);
            compile_list(loop.passes[static_cast<std::size_t>(represented[b])], c, p_.loops[node].bodies[b]);
            if (middle_body) runs_when_.pop_back();
        }
        auto& done = p_.loops[node];
        const auto& bounds = bounds_of(loop_id);
        const bool exact = !d.middle || d.pinned || bounds.pinned;
        // A loop whose bodies serve its recorded passes only cannot stand for passes the trace skipped.
        if (exact && r.skipped)
            unsupported("repeat " + r.name + " skipped " + std::to_string(r.skipped) +
                        " settled passes but its passes do not compile to one repeated middle: " +
                        (!d.middle ? d.why : d.pinned ? std::string("its decision is pinned") : bounds.why));
        done.count_lo = exact ? n : std::max(d.lo, bounds.lo);
        done.count_hi = exact ? n : std::numeric_limits<std::int64_t>::max();
        if (d.middle) {
            // the middle body's allocations never freed inside the loop (a growing body's kept results)
            const auto mid = static_cast<std::size_t>(d.head);
            const auto& list = loop.passes[mid];
            for (const auto& item : list) {
                if (item.kind != RawItem::Kind::Alloc) continue;
                const auto fe = free_event_.at(item.id);
                done.kept.push_back(fe < 0 || fe > loop_end_event_.at(loop_id));
            }
        }
    }

    RunWhen runs_when_;   // (the middle bodies open while compiling: ProgramLoop::runs_when)

    std::uint32_t use_site(std::uint32_t trace_use) {
        auto& site = p_.trace_use_site.at(trace_use);
        if (site != kNoIndex) return site;
        const auto& u = trace_.uses().at(trace_use);
        ProgramUse use;
        use.kind = u.kind;
        for (const auto& d : u.geometry)
            use.geometry.push_back(d.is_symbolic() ? d.expr() : out_.pool_.constant(d.traced_value()));
        use.flags = u.flags;
        use.workspace_count = static_cast<std::uint32_t>(u.workspaces.size());
        use.choice = u.choice;
        use.once = u.once;
        for (std::size_t k = 0; k < out_.drafts_.size(); ++k)
            if (out_.drafts_[k].traced_plan && out_.drafts_[k].traced_plan == u.plan)
                use.drafts.push_back(static_cast<std::uint32_t>(k));
        p_.uses.push_back(std::move(use));
        site = static_cast<std::uint32_t>(p_.uses.size() - 1);
        return site;
    }

    // Every trace use, in passes not compiled, maps to the use site of the body that stands for its pass.
    void map_uses(const RawList& list, std::uint32_t body) {
        const auto& ops = p_.bodies.at(body);
        std::size_t op = 0;
        const auto next = [&](ProgramOp::Kind kind) -> const ProgramOp& {
            while (op < ops.size() && ops[op].kind != kind) ++op;
            if (op >= ops.size()) unsupported("a pass does not match the body that stands for it");
            return ops[op++];
        };
        for (const auto& item : list) {
            if (item.kind == RawItem::Kind::Use) {
                const auto& use_op = next(ProgramOp::Kind::Use);
                auto& site = p_.trace_use_site.at(item.id);
                if (site == kNoIndex) site = use_op.a;
                else if (site != use_op.a) unsupported("an operator use maps to two sites");
                if (p_.uses.at(site).once != trace_.uses().at(item.id).once)
                    unsupported("an operator use's pass and the body standing for it differ in once-a-stage work");
            } else if (item.kind == RawItem::Kind::Loop) {
                const auto& loop_op = next(ProgramOp::Kind::Loop);
                const auto& node = p_.loops[loop_op.a];
                const auto& raw = loops_[item.id];
                const auto n = static_cast<std::int64_t>(raw.passes.size());
                for (std::int64_t p = 0; p < n; ++p)
                    map_uses(raw.passes[static_cast<std::size_t>(p)], body_for(node, p, n));
            }
        }
    }

public:
    static std::uint32_t body_for(const ProgramLoop& loop, std::int64_t pass, std::int64_t n) {
        return loop_body_for(loop, pass, n);
    }
};

}  // namespace

std::shared_ptr<PlanVariant> PlanVariant::compile(const PlanTrace& trace, std::vector<PlanDraft> drafts) {
    if (!trace.failure().empty()) throw TemplateUnsupported(trace.failure(), trace.failed_by_design());
    auto v = std::make_shared<PlanVariant>();
    v->pool_ = trace.pool();
    v->drafts_ = std::move(drafts);
    for (const auto& a : trace.allocations())
        if (a.asked > 0) ++v->traced_nonzero_;
    v->traced_nonzero_ += trace.skipped_nonzero();   // (the settled passes fb::plan_repeat skipped)
    Compiler compiler(trace, *v);
    compiler.run();
    // Guards: one each, the ones the analyzer proves always true dropped; one proved false is an error.
    // A precondition in a folded middle pass is not one: that pass's position is its own (GuardRecord::precondition).
    // Each is asked where it was taken (event_scope): one taken at several places, where any of them runs;
    // one taken anywhere outside a middle pass, always.
    // (x implies y: every job x holds on, y holds on)
    const auto implies = [](const RunWhen& x, const RunWhen& y) {
        return std::all_of(y.begin(), y.end(), [&](const auto& need) {
            return std::any_of(x.begin(), x.end(), [&](const auto& has) {
                return has.first == need.first && has.second >= need.second;
            });
        });
    };
    std::vector<bool> always;   // parallel to guards_
    // Each distinct comparison once: its place in guards_, or kProven for one the analyzer proves. (A trace
    // repeats its comparisons at every pass and every tensor of a shape, the layout facts of S9 above all; a
    // search of guards_ for each was quadratic.)
    constexpr std::size_t kProven = std::numeric_limits<std::size_t>::max();
    struct GuardHash {
        std::size_t operator()(const Guard& g) const noexcept {
            return std::hash<std::uint64_t>{}((static_cast<std::uint64_t>(g.lhs) << 32 | static_cast<std::uint64_t>(g.rhs)) *
                                              0x9e3779b97f4a7c15ULL + static_cast<std::uint64_t>(g.rel));
        }
    };
    std::unordered_map<Guard, std::size_t, GuardHash> placed;
    for (const auto& g : trace.guards()) {
        const auto known = placed.find(g.guard);
        if (known != placed.end() && (known->second == kProven || always[known->second])) continue;
        auto scope = compiler.event_scope(g.event);
        if (g.precondition && scope.folded) continue;
        std::size_t found = 0;
        if (known != placed.end()) {
            found = known->second;
        } else {
            switch (v->pool_.prove(g.guard)) {
                case Truth::True: placed.emplace(g.guard, kProven); continue;
                case Truth::False: throw TemplateUnsupported("a guard the trace took is never true: " +
                                                             v->pool_.to_string(g.guard.lhs) + " vs " +
                                                             v->pool_.to_string(g.guard.rhs));
                case Truth::Unknown: break;
            }
            found = v->guards_.size();
            placed.emplace(g.guard, found);
            v->guards_.push_back(g.guard);
            // (a shape rule's guard names its operator; model code's, the code that compared)
            v->guard_where_.push_back(!g.rule.empty() ? "rule " + std::string(g.rule) : code_location(g.address));
            v->guard_scope_.emplace_back();
            always.push_back(false);
        }
        auto& alternatives = v->guard_scope_[found];
        if (scope.when.empty()) {
            always[found] = true;
            alternatives.clear();
            continue;
        }
        // (the alternatives kept are the widest: one that holds only where another does adds nothing)
        if (std::any_of(alternatives.begin(), alternatives.end(),
                        [&](const RunWhen& kept) { return implies(scope.when, kept); }))
            continue;
        std::erase_if(alternatives, [&](const RunWhen& kept) { return implies(kept, scope.when); });
        alternatives.push_back(std::move(scope.when));
    }
    for (std::size_t t = 0; t < trace.uses().size(); ++t) {
        const auto site = v->program_.trace_use_site.at(t);
        if (site == kNoIndex) continue;
        for (const auto k : v->program_.uses[site].drafts) {
            v->drafts_[k].traced_use_invocations += trace.uses()[t].invocations;
            v->drafts_[k].traced_use_compute += trace.uses()[t].compute_operations;
            if (trace.uses()[t].once) {
                v->drafts_[k].traced_once_use_invocations += trace.uses()[t].invocations;
                v->drafts_[k].traced_once_use_compute += trace.uses()[t].compute_operations;
            }
        }
    }
    // The uses of passes the trace skipped (fb::plan_repeat): in the trace's totals, extrapolated, and replaced
    // by the evaluated uses' like every recorded use.
    for (auto& draft : v->drafts_) {
        if (!draft.traced_plan) continue;
        if (const auto skipped = trace.skipped_use_work().find(draft.traced_plan); skipped != trace.skipped_use_work().end()) {
            draft.traced_use_invocations += skipped->second.invocations;
            draft.traced_use_compute += skipped->second.compute_operations;
            draft.traced_once_use_invocations += skipped->second.once_invocations;
            draft.traced_once_use_compute += skipped->second.once_compute_operations;
        }
    }
    // Every library operator a draft's plan holds must come from one of its uses (else evaluation could not
    // prepare it for another geometry).
    for (std::size_t k = 0; k < v->drafts_.size(); ++k) {
        const auto& plan = v->drafts_[k].plan;
        const auto operators = plan.convolution_plans.size() + plan.nvfp4_plans.size() + plan.attention_plans.size() +
                               plan.sage_plans.size();
        bool has_use = false;
        for (const auto& u : v->program_.uses) has_use = has_use || u.serves(k);
        if (operators && !has_use)
            throw TemplateUnsupported("alternative " + std::to_string(k) + " (" + plan.representation +
                                      ") holds library operators planned without an operator use");
    }
    for (ExprId id = 1; id < v->pool_.size(); ++id) {
        const auto op = v->pool_.node(id).op;
        if ((op == ExprOp::FloorDiv || op == ExprOp::Mod) && !v->pool_.node(id).has_atom) v->divisions_.push_back(id);
    }
    // What the replay and the guards consume is evaluated before the replay: no trace-result atom in it.
    const auto atom_free = [&](ExprId e, const char* what) {
        if (e != kNoExpr && v->pool_.node(e).has_atom)
            throw TemplateUnsupported(std::string(what) + " depends on a trace result (" + v->pool_.to_string(e) + ")");
    };
    for (const auto& site : v->program_.sites)
        if (site.use == kNoIndex) atom_free(site.bytes, "an allocation's size");
    for (const auto& loop : v->program_.loops) atom_free(loop.count, "a repeat count");
    for (const auto& g : v->guards_) {
        atom_free(g.lhs, "a guard");
        atom_free(g.rhs, "a guard");
    }
    for (const auto& u : v->program_.uses)
        for (const auto e : u.geometry) atom_free(e, "an operator's geometry");
    v->index();
    return v;
}

void PlanVariant::index() {
    std::map<std::tuple<const std::string&, const std::vector<ExprId>&, const std::vector<std::int64_t>&>,
             std::uint32_t> first;
    division_offsets_.clear();
    division_offsets_.reserve(divisions_.size());
    for (const auto d : divisions_) division_offsets_.push_back(pool_.constant_term(pool_.operands(d)[0]));
    use_first_.clear();
    use_first_.reserve(program_.uses.size());
    for (std::size_t u = 0; u < program_.uses.size(); ++u) {
        const auto& use = program_.uses[u];
        const auto [it, added] = first.try_emplace({use.kind, use.geometry, use.flags}, static_cast<std::uint32_t>(u));
        use_first_.push_back(it->second);
    }
    body_loops_.clear();
    loop_start_.clear();
    body_allocs_.clear();
    loop_start_.reserve(program_.bodies.size() + 1);
    body_allocs_.reserve(program_.bodies.size());
    for (const auto& body : program_.bodies) {
        loop_start_.push_back(static_cast<std::uint32_t>(body_loops_.size()));
        std::uint32_t allocs = 0;
        for (const auto& op : body) {
            if (op.kind == ProgramOp::Kind::Loop) body_loops_.push_back(op.a);
            if (op.kind == ProgramOp::Kind::Alloc) ++allocs;
        }
        body_allocs_.push_back(allocs);
    }
    loop_start_.push_back(static_cast<std::uint32_t>(body_loops_.size()));
    local_ref_.clear();
    local_ref_.reserve(program_.refs.size());
    for (const auto& ref : program_.refs)
        local_ref_.push_back(ref.shared == ref.levels.size() &&
                             std::all_of(ref.levels.begin(), ref.levels.end(),
                                         [](const LevelRef& l) { return l.kind == LevelRef::Kind::Same; }));
    if (guard_scope_.size() != guards_.size()) throw std::logic_error("plan: a variant's guards without their scopes");
    // the nodes an evaluation reads: the guards' and loop counts' first, then the rest
    std::vector<ExprId> guard_roots, value_roots;
    for (const auto& g : guards_) { guard_roots.push_back(g.lhs); guard_roots.push_back(g.rhs); }
    for (const auto& loop : program_.loops) guard_roots.push_back(loop.count);
    for (const auto& site : program_.sites) if (site.use == kNoIndex) value_roots.push_back(site.bytes);
    for (const auto& u : program_.uses) value_roots.insert(value_roots.end(), u.geometry.begin(), u.geometry.end());
    for (const auto& draft : drafts_) for (const auto& [field, e] : draft.fields) value_roots.push_back(e);
    for (const auto& draft : drafts_)
        draft.each_output_expr([&](ExprId e) { if (e != kNoExpr) value_roots.push_back(e); });
    for (const auto d : divisions_) value_roots.push_back(d);
    guard_nodes_ = pool_.closure(guard_roots);
    std::vector<std::uint8_t> in_guards(pool_.size(), 0);
    for (const auto e : guard_nodes_) in_guards[e] = 1;
    value_nodes_ = pool_.closure(value_roots, &in_guards);
    // (split: the atom-free ones before the replay, the ones reading an atom after it; each pass walked them all
    //  to skip the other's)
    atom_nodes_.clear();
    std::erase_if(value_nodes_, [&](ExprId e) {
        if (!pool_.node(e).has_atom) return false;
        atom_nodes_.push_back(e);
        return true;
    });
    // per use, the bodies holding it
    std::vector<std::vector<std::uint32_t>> bodies_of(program_.uses.size());
    for (std::uint32_t b = 0; b < program_.bodies.size(); ++b)
        for (const auto& op : program_.bodies[b])
            if (op.kind == ProgramOp::Kind::Use) bodies_of.at(op.a).push_back(b);
    use_body_start_.clear();
    use_bodies_.clear();
    for (const auto& list : bodies_of) {
        use_body_start_.push_back(static_cast<std::uint32_t>(use_bodies_.size()));
        use_bodies_.insert(use_bodies_.end(), list.begin(), list.end());
    }
    use_body_start_.push_back(static_cast<std::uint32_t>(use_bodies_.size()));
    // per loop node: the furthest back, in its own passes, any free inside its bodies reaches (a Rel at the
    // loop's depth), which the settle window must pass
    loop_reach_.assign(program_.loops.size(), 0);
    const std::function<void(std::uint32_t, std::size_t)> place = [&](std::uint32_t body, std::size_t depth) {
        for (const auto& op : program_.bodies.at(body)) {
            if (op.kind != ProgramOp::Kind::Loop) continue;
            std::int64_t furthest = 0;
            std::vector<std::uint32_t> stack(program_.loops.at(op.a).bodies.begin(), program_.loops.at(op.a).bodies.end());
            std::unordered_set<std::uint32_t> seen;
            while (!stack.empty()) {
                const auto b = stack.back();
                stack.pop_back();
                if (!seen.insert(b).second) continue;
                for (const auto& inner : program_.bodies.at(b)) {
                    if (inner.kind == ProgramOp::Kind::Loop) {
                        stack.insert(stack.end(), program_.loops.at(inner.a).bodies.begin(), program_.loops.at(inner.a).bodies.end());
                    } else if (inner.kind == ProgramOp::Kind::Free || inner.kind == ProgramOp::Kind::FreeRange) {
                        const auto& ref = program_.refs.at(inner.a);
                        if (depth < ref.shared && ref.levels[depth].kind == LevelRef::Kind::Rel)
                            furthest = std::max(furthest, ref.levels[depth].k);
                    }
                }
            }
            loop_reach_.at(op.a) = furthest;
            for (const auto b : program_.loops.at(op.a).bodies) place(b, depth + 1);
        }
    };
    place(0, 0);
}

const std::string& PlanVariant::guard_where(std::size_t guard) const {
    static const std::string unknown;
    return guard < guard_where_.size() ? guard_where_[guard] : unknown;
}

std::string PlanVariant::guard_text(std::size_t guard) const {
    const auto& g = guards_.at(guard);
    const std::array<ExprId, 2> sides{g.lhs, g.rhs};
    const auto text = pool_.to_shared_text(sides);
    auto line = text.roots[0] + " " + relation_name(g.rel) + " " + text.roots[1] +
                (text.definitions.empty() ? "" : " where " + text.definitions);
    if (line.size() > kGuardTextLimit) {
        const auto more = line.size() - kGuardTextLimit;
        line.resize(kGuardTextLimit);
        line += " ... (" + std::to_string(more) + " more characters)";
    }
    return line;
}

std::vector<bool> PlanVariant::read_symbols(bool evaluated) const {
    std::vector<bool> seen(pool_.size(), false), read(pool_.symbols().size(), false);
    std::vector<ExprId> stack;
    const auto root = [&](ExprId e) { if (e != kNoExpr) stack.push_back(e); };
    for (const auto& site : program_.sites) if (site.use == kNoIndex && !site.input) root(site.bytes);
    for (const auto& loop : program_.loops) root(loop.count);
    for (const auto& u : program_.uses) for (const auto e : u.geometry) root(e);
    for (const auto& draft : drafts_) for (const auto& [field, e] : draft.fields) root(e);
    for (const auto& draft : drafts_) draft.each_output_expr(root);   // (a planned output is read by its consumer)
    for (const auto& g : guards_) { root(g.lhs); root(g.rhs); }
    if (evaluated) for (const auto d : divisions_) root(d);
    while (!stack.empty()) {
        const auto e = stack.back();
        stack.pop_back();
        if (seen[e]) continue;
        seen[e] = true;
        const auto& node = pool_.node(e);
        if (node.op == ExprOp::Symbol) read.at(static_cast<std::size_t>(node.k)) = true;
        for (const auto operand : pool_.operands(e)) stack.push_back(operand);
    }
    return read;
}

// ---- evaluation --------------------------------------------------------------------------------------------

namespace {

// (a replay makes one of each per allocation: the passes and loops of a few nesting levels kept inline, and
//  the live set an open-addressing table, so an allocation costs no heap allocation of its own. With
//  std::vector keys in a node-based std::unordered_map, four allocations an event were most of a template
//  evaluation: SDXL denoise 3.6 ms of replay, the Anima text encoder 11.8 ms, glucose 12-17. Boost 1.81+
//  on every burrow: 1.90, carbohydrate 1.83.)
using LevelPasses = boost::container::small_vector<std::int64_t, 6>;
struct InstanceKey {
    std::uint32_t body = 0, ordinal = 0;
    LevelPasses passes;
    bool operator==(const InstanceKey&) const = default;
};
struct InstanceKeyHash {
    std::size_t operator()(const InstanceKey& k) const noexcept {
        std::uint64_t h = (static_cast<std::uint64_t>(k.body) << 32) ^ k.ordinal;
        for (const auto p : k.passes) h = h * 0x100000001b3ULL ^ static_cast<std::uint64_t>(p);
        return static_cast<std::size_t>(h ^ (h >> 29));
    }
};
// A site's aligned bytes at an evaluation's values (its workspace's, for an operator's): the replay's and the offset
// plan's one rule.
std::size_t site_aligned_bytes(const Program& p, const ProgramSite& site, const std::vector<std::int64_t>& values,
                               const std::vector<std::vector<std::size_t>>& workspaces) {
    const auto alignment = static_cast<std::int64_t>(p.sims.at(site.sim).alignment);
    std::int64_t bytes;
    if (site.use != kNoIndex) {
        const auto raw = workspaces.at(site.use).at(site.workspace);
        bytes = static_cast<std::int64_t>(aligned_device_tensor_bytes(raw));
    } else {
        bytes = values.at(site.bytes);
    }
    if (bytes < 0) throw std::range_error("plan: an allocation evaluated negative");
    return static_cast<std::size_t>(checked_mul(floor_div(checked_add(bytes, alignment - 1), alignment), alignment));
}

struct Instance {
    std::size_t charged = 0;
    std::uint32_t sim = 0;
    std::uint32_t site = 0;
    std::size_t offset = 0;   // (its place in its simulation's offset plan, when one is checked: E23)
    // (the replay's allocation serial: an instance was made inside an open pass iff born >= the pass's first)
    std::uint64_t born = 0;
};

struct Frame {
    std::uint32_t loop;
    std::int64_t pass;
    std::int64_t count;
    std::uint32_t body;
};

// A simulation's numbers after one middle pass, for the settle test.
struct SimState {
    std::size_t live, window_peak, pool;
    PoolSimulation::FreeRuns free;   // ascending
    std::vector<std::size_t> new_slots;
};
// The longest cycle a loop's passes are tested for settling into (DECISION PERIODIC SETTLE): a best fit that
// alternates between slots of different sizes repeats its passes with period 2 (SDXL DPM++ 2M on glucose, round
// 34), a multistep history over k slots with period up to k. Each period P costs 3P middle passes run before the
// test can pass; 4 covers every multistep order the samplers use.
constexpr std::int64_t kSettlePeriods = 4;
// (count classes run to 4 + kSettlePeriods, one bit each in R3's 16-bit seen sets: plan_cache.cpp class_seen)
static_assert(4 + kSettlePeriods < 16, "count classes must fit R3's 16-bit seen sets");

// The middle passes a loop's replay runs before it can test settling at `period`: past every middle free's reach
// back (a pass that frees an instance `reach` passes back must not free a head pass's, which the states do not
// show); at period P the first transition compared is the (3P-1)th last middle pass, so reach + 3P - 1, and 3P
// at least (three samples a phase). run_loop's window and count_class read it.
std::int64_t settle_window(std::int64_t reach, std::int64_t period) {
    return std::max<std::int64_t>(3 * period, reach + 3 * period - 1);
}

struct PassState {
    std::vector<SimState> sims;
    // live instances made in this loop's middle passes, relative to the pass: (site, age, deeper passes,
    // charged), kept ones only when made in this pass
    std::vector<std::tuple<std::uint32_t, std::int64_t, std::vector<std::int64_t>, std::size_t>> instances;
    std::size_t nonzero = 0;   // nonzero allocations the pass made (nested loops included)
};

// A pass's transition (DECISION PASS TRANSITION REUSE): a later pass of the same loop node and body that starts
// from the same free lists, and whose outside frees name live instances of the same sizes, applies it instead
// of running (best fit reads only the free list, so its every decision repeats).
using RangePass = std::optional<std::pair<std::size_t, std::int64_t>>;   // (a ranged free's level and pass)
struct OutsideFree {   // a free of an instance made before the pass
    std::uint32_t ref = 0;
    RangePass range;
    std::vector<Frame> deeper;   // the loop frames below the pass's own when it freed: re-resolved with them
    std::size_t charged = 0;
    std::uint32_t sim = 0;
};
struct RangeCount {   // a ranged free's loop count, read at the pass (a reference through outer frames may
                      // reach another body's loop elsewhere: the count is checked, not assumed)
    std::uint32_t ref = 0;
    std::size_t level = 0;
    std::vector<Frame> deeper;
    std::int64_t count = 0;
};
struct SimTransition {
    PoolSimulation::FreeRuns entry, exit;
    std::int64_t live_change = 0;
    std::size_t excursion = 0;   // the pass's peak over its entry live
    std::vector<std::size_t> new_slots;
};
struct Survivor {   // an instance the pass made, live at its end
    std::uint32_t body = 0, ordinal = 0;
    LevelPasses deeper;   // its passes below the pass's depth
    Instance inst;
};
struct Transition {
    std::vector<SimTransition> sims;
    std::vector<OutsideFree> frees;
    std::vector<RangeCount> ranges;
    std::vector<Survivor> survivors;
    std::size_t nonzero = 0;
};
struct Recording {   // an open pass being recorded
    std::size_t depth = 0;
    std::uint64_t first_born = 0;
    std::size_t nonzero = 0;
    std::vector<std::size_t> live, slots;
    std::vector<PoolSimulation::FreeRuns> free;
    std::vector<OutsideFree> frees;
    std::vector<RangeCount> ranges;
};

class Replay {
public:
    Replay(const PlanVariant& v, const std::vector<std::int64_t>& values,
           const std::vector<std::vector<std::size_t>>& workspaces, std::vector<ReplayAllocation>* record,
           bool settle, std::vector<OffsetChecker*> checkers = {})
        : p_(v.program()), values_(values), workspaces_(workspaces), record_(record), settle_(settle),
          checkers_(std::move(checkers)),
          body_loops_(v.body_loops()),
          loop_start_(v.loop_start()), body_allocs_(v.body_allocs()), local_ref_(v.local_refs()),
          loop_reach_(v.loop_reach()) {
        for (const auto& b : p_.sims) sims_.emplace_back(b.capture);
        windows_.resize(sims_.size());
        site_bytes_.assign(p_.sites.size(), kUnsized);
    }

    void run() { run_body(0); }
    // (EvaluationResult's replay_*)
    std::uint64_t bodies_run = 0, ops_run = 0, passes_skipped = 0, passes_reused = 0, passes_cycled = 0;

    std::vector<PoolSimulation> sims_;
    std::size_t nonzero = 0;

private:
    const Program& p_;
    const std::vector<std::int64_t>& values_;
    const std::vector<std::vector<std::size_t>>& workspaces_;
    std::vector<ReplayAllocation>* record_;   // (diagnostics: every allocation, when given)
    std::size_t frees_recorded_ = 0;          // (the record's frees counted: ReplayAllocation::free_order)
    bool settle_;                             // false: no pass skipped by the settle extrapolation (skip)
    // Per simulation: its offset plan's checker (E23 ALGORITHM 8 step 5), or null. Any: every pass's every
    // allocation runs (no skip, no transition reused), as with the record.
    std::vector<OffsetChecker*> checkers_;
    bool checking() const noexcept {
        return std::any_of(checkers_.begin(), checkers_.end(), [](const OffsetChecker* c) { return c != nullptr; });
    }
    OffsetChecker* checker(std::uint32_t sim) const noexcept { return sim < checkers_.size() ? checkers_[sim] : nullptr; }
    // The open loops' passes, outermost first (one buffer, refilled: called at every checked allocation).
    std::vector<std::int64_t> passes_;
    std::span<const std::int64_t> open_passes() {
        passes_.clear();
        for (const auto& f : frames_) passes_.push_back(f.pass);
        return passes_;
    }
    std::vector<Frame> frames_;
    LevelPasses cur_;   // the open frames' passes (an allocation's key)
    boost::unordered_flat_map<InstanceKey, Instance, InstanceKeyHash> live_;
    std::uint64_t born_ = 0;
    // the open passes being recorded, outermost first: the first open_recs_ (the rest kept for their storage,
    // as each (node, body)'s transition is overwritten in place: a pass's recording allocates nothing new once
    // the replay has warmed)
    std::vector<Recording> recs_;
    std::size_t open_recs_ = 0;
    // the last transition of each (loop node, body): node << 32 | body
    boost::unordered_flat_map<std::uint64_t, Transition> memo_;
    // Per open loop (by depth): the keys of the allocations made in its current run (an inner loop's
    // survivors join its parent's when it ends), so a settle capture and a skip read the few instances a loop
    // made, not the whole live set (whose scans, every middle pass of every loop level, were a quarter of a
    // template replay's time, glucose 12-17). Kept lazily: a freed key leaves at the next compaction.
    std::vector<std::vector<InstanceKey>> made_;
    // per sim: the window peaks of the open passes, innermost last. Only the innermost is raised as live
    // rises; a pass's window raises its parent's when the pass ends (so every open window is current by the
    // time it is read: a pass reads its own at its end)
    std::vector<std::vector<std::size_t>> windows_;
    // (the variant's replay indexes: PlanVariant::index)
    const std::vector<std::uint32_t>& body_loops_;   // every body's loop nodes in order, body after body
    const std::vector<std::uint32_t>& loop_start_;   // where each body's begin in body_loops_ (and the end)
    // The open pass's own allocations, per body depth (0: the root), by ordinal: an allocation and its free in
    // one pass -- most of them -- are a slot set and cleared, no key built or hashed. A reference whose every
    // level is Same names exactly these (the open pass at its depth: local_ref_). The survivors move to live_,
    // keyed, when the pass's body ends; every other reference names a finished pass's, in live_.
    struct LocalSlot {
        Instance inst;
        bool live = false;
    };
    std::vector<std::vector<LocalSlot>> locals_;
    const std::vector<std::uint32_t>& body_allocs_;   // per body: its allocations (the size of its locals)
    const std::vector<std::uint8_t>& local_ref_;      // per reference: every level Same
    const std::vector<std::int64_t>& loop_reach_;     // per loop node: its frees' furthest reach back
    // per site: its aligned bytes, once an evaluation (the values are fixed within one)
    static constexpr std::size_t kUnsized = std::numeric_limits<std::size_t>::max();
    std::vector<std::size_t> site_bytes_;


    void note_live(std::uint32_t sim) {
        if (auto& open = windows_[sim]; !open.empty()) open.back() = std::max(open.back(), sims_[sim].live());
    }

    std::size_t site_bytes(std::uint32_t index) {
        auto& bytes = site_bytes_[index];
        if (bytes == kUnsized) bytes = compute_site_bytes(p_.sites[index]);
        return bytes;
    }

    std::size_t compute_site_bytes(const ProgramSite& site) const {
        return site_aligned_bytes(p_, site, values_, workspaces_);
    }

    void run_body(std::uint32_t body) {
        ++bodies_run;
        ops_run += p_.bodies.at(body).size();
        const auto level = frames_.size();   // (the body's depth: its locals)
        if (locals_.size() <= level) locals_.resize(level + 1);
        locals_[level].resize(std::max<std::size_t>(locals_[level].size(), body_allocs_[body]));
        std::uint32_t ordinal = 0;
        for (const auto& op : p_.bodies.at(body)) {
            switch (op.kind) {
                case ProgramOp::Kind::Alloc: {
                    const auto& site = p_.sites[op.a];
                    const auto bytes = site_bytes(op.a);
                    if (bytes) ++nonzero;
                    const auto charged = sims_[site.sim].allocate(bytes);
                    note_live(site.sim);
                    if (record_) record_->push_back({op.a, bytes, sims_[site.sim].pool(), site.sim});
                    auto& slot = locals_[level][ordinal++];   // (indexed afresh: a nested body may grow locals_)
                    if (slot.live) throw std::logic_error("plan: an allocation replayed twice");
                    auto* check = checker(site.sim);
                    const auto offset = check ? check->allocate(op.a, bytes, open_passes()) : 0;
                    slot = {Instance{charged, site.sim, op.a, offset, born_++}, true};
                    break;
                }
                case ProgramOp::Kind::Free:
                    free(op.a, std::nullopt);
                    break;
                case ProgramOp::Kind::FreeRange: {
                    const auto& ref = p_.refs[op.a];
                    std::size_t lv = 0;
                    while (ref.levels[lv].kind != LevelRef::Kind::RangeAsc && ref.levels[lv].kind != LevelRef::Kind::RangeDesc)
                        ++lv;
                    // (the count of the ranged loop is resolved inside `resolve`; iterate its passes)
                    const auto n = range_count(ref, lv, frames_);
                    note_range(op.a, lv, n, frames_);
                    const auto lo = ref.levels[lv].k, hi = n - 1 - ref.levels[lv].k2;
                    if (ref.levels[lv].kind == LevelRef::Kind::RangeAsc)
                        for (auto p = lo; p <= hi; ++p) free(op.a, std::make_pair(lv, p));
                    else
                        for (auto p = hi; p >= lo; --p) free(op.a, std::make_pair(lv, p));
                    break;
                }
                case ProgramOp::Kind::Loop:
                    run_loop(op.a, body);
                    break;
                case ProgramOp::Kind::Use:
                    break;
            }
        }
        if (level == 0) return;   // (the root's locals end with the replay)
        // the pass's survivors move to live_, keyed, and to its loop's list
        auto& locals = locals_[level];
        for (std::uint32_t o = 0; o < body_allocs_[body]; ++o) {
            auto& slot = locals[o];
            if (!slot.live) continue;
            slot.live = false;
            InstanceKey key{body, o, cur_};
            made_[level - 1].push_back(key);
            if (!live_.emplace(std::move(key), slot.inst).second)
                throw std::logic_error("plan: an allocation replayed twice");
        }
    }

    void free(std::uint32_t ref, RangePass range) {
        if (local_ref_[ref]) {
            const auto& reference = p_.refs[ref];
            auto& slot = locals_.at(reference.levels.size()).at(reference.ordinal);
            if (!slot.live) throw std::logic_error("plan: a replayed free names no live allocation");
            note_outside(ref, range, slot.inst, frames_);
            sims_[slot.inst.sim].release(slot.inst.charged);
            release_offset(slot.inst);
            note_freed(slot.inst);
            slot.live = false;
            return;
        }
        const auto it = live_.find(resolve(p_.refs[ref], range, frames_));
        if (it == live_.end()) throw std::logic_error("plan: a replayed free names no live allocation");
        note_outside(ref, range, it->second, frames_);
        sims_[it->second.sim].release(it->second.charged);
        release_offset(it->second);
        note_freed(it->second);
        live_.erase(it);
    }

    // A free told to the diagnostics' record: its allocation is the record's entry `born` -- with a record every
    // pass runs (run_pass, settle off: evaluate_core), so every instance is born of one recorded allocation
    void note_freed(const Instance& inst) {
        if (!record_) return;
        if (inst.born >= record_->size() || (*record_)[inst.born].site != inst.site)
            throw std::logic_error("plan: a recorded free names no recorded allocation");
        (*record_)[inst.born].freed = record_->size();
        (*record_)[inst.born].free_order = frees_recorded_++;
    }

    void release_offset(const Instance& inst) {
        if (auto* check = checker(inst.sim)) check->release(inst.offset, site_bytes(inst.site));
    }

    // The live instance reference `ref` resolved to `key` names (an open pass's local, or a keyed one), if any.
    const Instance* find_instance(std::uint32_t ref, const InstanceKey& key) const {
        if (local_ref_[ref]) {
            const auto level = key.passes.size();
            if (level >= locals_.size() || key.ordinal >= locals_[level].size()) return nullptr;
            const auto& slot = locals_[level][key.ordinal];
            return slot.live ? &slot.inst : nullptr;
        }
        const auto it = live_.find(key);
        return it == live_.end() ? nullptr : &it->second;
    }

    void erase_instance(std::uint32_t ref, const InstanceKey& key) {
        if (local_ref_[ref]) locals_.at(key.passes.size()).at(key.ordinal).live = false;
        else live_.erase(key);
    }

    // A ranged free's count, at the loop frames `ctx`, told to every recording it can vary for (each checks it
    // when reused). The count is a loop node's; the node is reached through the bodies of the reference's levels.
    // Up to a recording's depth those are the frames' own bodies -- fixed by the recorded (loop node, body) --
    // unless a level reads an earlier pass (Rel, always the last shared level), whose body may be another;
    // inside the pass every body repeats. So only a Rel at or above the recording's depth can change it.
    void note_range(std::uint32_t ref, std::size_t level, std::int64_t count, const std::vector<Frame>& ctx) {
        const auto& reference = p_.refs[ref];
        if (reference.shared == 0 || reference.levels[reference.shared - 1].kind != LevelRef::Kind::Rel) return;
        const auto rel_depth = static_cast<std::size_t>(reference.shared - 1);
        for (std::size_t i = 0; i < open_recs_; ++i)
            if (auto& r = recs_[i]; rel_depth <= r.depth)
                r.ranges.push_back({ref, level, std::vector<Frame>(ctx.begin() + static_cast<std::ptrdiff_t>(r.depth) + 1, ctx.end()),
                                count});
    }

    // A free of `inst`, at the loop frames `ctx`, told to every recording whose pass it predates.
    void note_outside(std::uint32_t ref, const RangePass& range, const Instance& inst, const std::vector<Frame>& ctx) {
        for (std::size_t i = 0; i < open_recs_; ++i) {
            auto& r = recs_[i];
            if (inst.born >= r.first_born) continue;
            r.frees.push_back({ref, range, std::vector<Frame>(ctx.begin() + static_cast<std::ptrdiff_t>(r.depth) + 1, ctx.end()),
                               inst.charged, inst.sim});
        }
    }

    std::int64_t count_of(const ProgramLoop& loop) const { return values_.at(loop.count); }

    // The body at depth `shared` (the root for 0), and the loop at ordinal `loop` in it.
    std::uint32_t loop_at(std::uint32_t body, std::uint32_t ordinal) const {
        const auto begin = loop_start_.at(body), end = loop_start_.at(body + 1);
        if (ordinal >= end - begin) throw std::logic_error("plan: a reference names a loop its body does not have");
        return body_loops_[begin + ordinal];
    }

    std::int64_t range_count(const ProgramRef& ref, std::size_t range_level, const std::vector<Frame>& frames) const {
        std::uint32_t body = 0;
        for (std::size_t i = 0; i < range_level; ++i) {
            const auto [b, pass] = step(ref, i, body, std::nullopt, frames);
            (void)pass;
            body = b;
        }
        return count_of(p_.loops[loop_at(body, ref.levels[range_level].loop)]);
    }

    // One level of a reference: the body the referenced pass ran and its pass index.
    // (`frames`: the loop frames the reference is read from -- the replay's own, or a reused pass's)
    std::pair<std::uint32_t, std::int64_t> step(const ProgramRef& ref, std::size_t i, std::uint32_t body,
                                                const RangePass& range, const std::vector<Frame>& frames) const {
        const auto& l = ref.levels[i];
        if (i < ref.shared) {
            const auto& f = frames.at(i);
            const auto pass = l.kind == LevelRef::Kind::Same ? f.pass : f.pass - l.k;
            if (pass < 0) throw std::logic_error("plan: a reference before a loop's first pass");
            return {Compiler::body_for(p_.loops[f.loop], pass, f.count), pass};
        }
        const auto node = loop_at(body, l.loop);
        const auto& loop = p_.loops[node];
        const auto n = count_of(loop);
        std::int64_t pass;
        switch (l.kind) {
            case LevelRef::Kind::FromStart: pass = l.k; break;
            case LevelRef::Kind::FromEnd: pass = n - 1 - l.k; break;
            case LevelRef::Kind::RangeAsc: case LevelRef::Kind::RangeDesc:
                if (!range || range->first != i) throw std::logic_error("plan: a range reference resolved as one");
                pass = range->second;
                break;
            default: throw std::logic_error("plan: a shared level below the shared ones");
        }
        if (pass < 0 || pass >= n) throw std::logic_error("plan: a reference to a pass the loop does not run");
        return {Compiler::body_for(loop, pass, n), pass};
    }

    InstanceKey resolve(const ProgramRef& ref, const RangePass& range, const std::vector<Frame>& frames) const {
        InstanceKey key;
        std::uint32_t body = 0;
        for (std::size_t i = 0; i < ref.levels.size(); ++i) {
            const auto [b, pass] = step(ref, i, body, range, frames);
            body = b;
            key.passes.push_back(pass);
        }
        key.body = body;
        key.ordinal = ref.ordinal;
        return key;
    }

    // Every live instance of the loop at `depth`'s current run (its list holds only those, by construction:
    // cleared when the run opens, an inner run's survivors joined when it ends), the list compacted in the same
    // walk (one lookup a key; a freed key is dropped).
    template <class F>
    void walk_live(std::size_t depth, F&& visit) {
        auto& keys = made_[depth];
        std::size_t kept_keys = 0;
        for (std::size_t i = 0; i < keys.size(); ++i) {
            const auto found = live_.find(keys[i]);
            if (found == live_.end()) continue;
            if (kept_keys != i) keys[kept_keys] = std::move(keys[i]);
            visit(keys[kept_keys++], found->second);
        }
        keys.resize(kept_keys);
    }

    PassState capture(std::size_t depth, std::int64_t pass, std::int64_t head,
                      const std::vector<std::size_t>& slots_before, const ProgramLoop& loop) {
        PassState s;
        for (std::size_t k = 0; k < sims_.size(); ++k) {
            const auto& sim = sims_[k];
            SimState st{sim.live(), windows_[k].empty() ? sim.live() : windows_[k].back(), sim.pool(), sim.free_runs(), {}};
            st.new_slots.assign(sim.slot_sizes().begin() + static_cast<std::ptrdiff_t>(slots_before[k]),
                                sim.slot_sizes().end());
            s.sims.push_back(std::move(st));
        }
        walk_live(depth, [&](const InstanceKey& key, const Instance& inst) {
            const auto made = key.passes[depth];
            if (made < head) return;
            const bool kept = is_kept(inst.site, loop);
            if (kept && made != pass) return;
            std::vector<std::int64_t> deeper(key.passes.begin() + static_cast<std::ptrdiff_t>(depth) + 1, key.passes.end());
            s.instances.emplace_back(inst.site, kept ? 0 : pass - made, std::move(deeper), inst.charged);
        });
        std::sort(s.instances.begin(), s.instances.end());
        return s;
    }

    // A site of a loop's middle body (or deeper) whose allocations outlive the loop.
    bool is_kept(std::uint32_t site, const ProgramLoop& loop) const {
        const auto mid = loop.bodies.at(loop.head);
        std::uint32_t ordinal = 0;
        for (const auto& op : p_.bodies.at(mid)) {
            if (op.kind != ProgramOp::Kind::Alloc) continue;
            if (op.a == site) return loop.kept.at(ordinal);
            ++ordinal;
        }
        return false;   // (deeper sites: freed within the pass that made them, or by Rel within the loop)
    }

    static bool same_shape(const PassState& a, const PassState& b) {
        if (a.instances != b.instances || a.nonzero != b.nonzero || a.sims.size() != b.sims.size()) return false;
        for (std::size_t k = 0; k < a.sims.size(); ++k) {
            if (a.sims[k].free != b.sims[k].free || a.sims[k].new_slots != b.sims[k].new_slots) return false;
        }
        return true;
    }

    // The pass state `back` passes before the newest (0: the newest).
    static const PassState& back_of(const std::vector<PassState>& history, std::int64_t back) {
        return history[history.size() - 1 - static_cast<std::size_t>(back)];
    }

    // Whether the last passes repeat with `period` (the history holds 3 periods at least): each of the last
    // period's passes the same shape as the pass a period before it, with the same rise over each of the last
    // two periods (same_rise: none negative). Period 1 is the plain settle; a longer one is a cycle the pool
    // settles into, the best fit alternating between slots of different sizes (SDXL DPM++ 2M: period 2).
    static bool settled(const std::vector<PassState>& history, std::int64_t period) {
        const auto at = [&](std::int64_t back) -> const PassState& { return back_of(history, back); };
        for (std::int64_t j = 0; j < period; ++j)
            if (!same_shape(at(j + period), at(j)) || !same_rise(at(j + 2 * period), at(j + period), at(j)))
                return false;
        return true;
    }

    static bool same_rise(const PassState& a, const PassState& b, const PassState& c) {
        for (std::size_t k = 0; k < a.sims.size(); ++k) {
            const auto rise = [](std::size_t x, std::size_t y) { return static_cast<std::int64_t>(y) - static_cast<std::int64_t>(x); };
            if (rise(a.sims[k].live, b.sims[k].live) != rise(b.sims[k].live, c.sims[k].live)) return false;
            if (rise(a.sims[k].window_peak, b.sims[k].window_peak) != rise(b.sims[k].window_peak, c.sims[k].window_peak)) return false;
            if (rise(a.sims[k].pool, b.sims[k].pool) != rise(b.sims[k].pool, c.sims[k].pool)) return false;
            if (rise(b.sims[k].live, c.sims[k].live) < 0 || rise(b.sims[k].window_peak, c.sims[k].window_peak) < 0 ||
                rise(b.sims[k].pool, c.sims[k].pool) < 0)
                return false;
        }
        return true;
    }

    void run_loop(std::uint32_t node, std::uint32_t /*parent body*/) {
        const auto& loop = p_.loops[node];
        const auto n = count_of(loop);
        const auto depth = frames_.size();
        frames_.push_back(Frame{node, 0, n, 0});
        cur_.push_back(0);
        if (made_.size() < frames_.size()) made_.resize(frames_.size());
        made_[depth].clear();
        const auto head = static_cast<std::int64_t>(loop.head);
        const auto middle_end = loop.has_middle ? n - static_cast<std::int64_t>(loop.tail) : head;
        // (the history settling is tested over: settle_window)
        const auto reach = loop_reach_[node];
        const auto window_for = [reach](std::int64_t period) {
            return static_cast<std::size_t>(settle_window(reach, period));
        };
        const auto window = window_for(kSettlePeriods);
        std::vector<PassState> history;
        for (std::int64_t pass = 0; pass < n; ++pass) {
            frames_.back().pass = pass;
            cur_.back() = pass;
            frames_.back().body = Compiler::body_for(loop, pass, n);
            const bool middle = loop.has_middle && pass >= head && pass < middle_end;
            std::vector<std::size_t> slots_before;
            for (std::size_t k = 0; k < sims_.size(); ++k) {
                slots_before.push_back(sims_[k].slot_sizes().size());
                windows_[k].push_back(sims_[k].live());
            }
            const auto nonzero_before = nonzero;
            run_pass(node, depth);
            if (middle && settle_) {   // (the history only settling reads: none without it)
                history.push_back(capture(depth, pass, head, slots_before, loop));
                history.back().nonzero = nonzero - nonzero_before;
                if (history.size() > window) history.erase(history.begin());
            } else if (middle) {
                compact(depth);   // (what capture's walk also does: the loop's list holds live keys only)
            }
            for (std::size_t k = 0; k < sims_.size(); ++k) {
                const auto w = windows_[k].back();
                windows_[k].pop_back();
                if (!windows_[k].empty()) windows_[k].back() = std::max(windows_[k].back(), w);
            }
            if (!middle || !settle_) continue;   // (settle_ false: every pass replayed, the settle check)
            const auto remaining = middle_end - 1 - pass;
            // (the shortest period the last passes repeat with; whole periods skipped, the rest run)
            for (std::int64_t period = 1; period <= kSettlePeriods; ++period) {
                const auto r = remaining / period * period;
                if (r <= 0 || history.size() < window_for(period)) break;
                if (!settled(history, period)) continue;
                skip(depth, pass, r, head, history, period, loop);
                pass += r;
                history.clear();
                break;
            }
        }
        // (this run's survivors were made in the parent's current pass too)
        compact(depth);
        if (depth > 0) {
            auto& parent = made_[depth - 1];
            for (auto& key : made_[depth]) parent.push_back(std::move(key));
        }
        made_[depth].clear();
        frames_.pop_back();
        cur_.pop_back();
    }

    // Drops the keys of freed allocations from the loop at `depth`'s list.
    void compact(std::size_t depth) {
        walk_live(depth, [](const InstanceKey&, const Instance&) {});
    }

    // One pass of the innermost open loop: its recorded transition applied when one applies, else run and
    // recorded (DECISION PASS TRANSITION REUSE). Not with the diagnostics' record, which wants every allocation.
    void run_pass(std::uint32_t node, std::size_t depth) {
        const auto body = frames_.back().body;
        if (record_ || checking()) {
            run_body(body);
            return;
        }
        const auto id = (static_cast<std::uint64_t>(node) << 32) | body;
        if (const auto it = memo_.find(id); it != memo_.end() && apply(it->second, depth)) {
            ++passes_reused;
            return;
        }
        // (an outermost loop's head or tail pass runs once an evaluation: nothing to reuse it for)
        const auto& loop = p_.loops[node];
        if (depth == 0 && !(loop.has_middle && body == loop.bodies.at(loop.head))) {
            run_body(body);
            return;
        }
        begin_recording(depth);
        run_body(body);   // (may record inner passes: memo_ grows; no iterator is held across it)
        finish_recording(depth, memo_[id]);   // (memo_ is not touched in between: no reference is held across)
    }

    void begin_recording(std::size_t depth) {
        if (open_recs_ == recs_.size()) recs_.emplace_back();
        auto& r = recs_[open_recs_++];
        r.depth = depth;
        r.first_born = born_;
        r.nonzero = nonzero;
        r.live.resize(sims_.size());
        r.slots.resize(sims_.size());
        r.free.resize(sims_.size());
        for (std::size_t k = 0; k < sims_.size(); ++k) {
            r.live[k] = sims_[k].live();
            r.slots[k] = sims_[k].slot_sizes().size();
            r.free[k] = sims_[k].free_runs();   // (copied into the storage the last recording here left)
        }
        r.frees.clear();
        r.ranges.clear();
    }

    // Ends the innermost recording into `t` (the (node, body)'s transition, overwritten in place; the storage
    // the two trade is kept for the next).
    void finish_recording(std::size_t depth, Transition& t) {
        auto& r = recs_[--open_recs_];
        t.nonzero = nonzero - r.nonzero;
        t.frees.swap(r.frees);
        t.ranges.swap(r.ranges);
        t.sims.resize(sims_.size());
        for (std::size_t k = 0; k < sims_.size(); ++k) {
            const auto& sim = sims_[k];
            auto& st = t.sims[k];
            st.entry.swap(r.free[k]);
            st.exit = sim.free_runs();
            st.live_change = static_cast<std::int64_t>(sim.live()) - static_cast<std::int64_t>(r.live[k]);
            st.excursion = windows_[k].back() - r.live[k];   // (the pass's window opened at its entry live)
            st.new_slots.assign(sim.slot_sizes().begin() + static_cast<std::ptrdiff_t>(r.slots[k]), sim.slot_sizes().end());
        }
        t.survivors.clear();
        // (the pass's survivors are all in its loop's list: made in its body, or joined by an inner run)
        walk_live(depth, [&](const InstanceKey& key, const Instance& inst) {
            if (inst.born < r.first_born) return;
            t.survivors.push_back({key.body, key.ordinal,
                                   LevelPasses(key.passes.begin() + static_cast<std::ptrdiff_t>(depth) + 1, key.passes.end()),
                                   inst});
        });
    }

    // Applies `t` to the innermost open pass when it applies: the free lists as it found them, every ranged
    // free's loop count as it read it, and each outside free (re-resolved at the pass's frames by the replay's
    // own reference reading) naming a live instance of the size and simulation it freed. The checks change
    // nothing, so a transition that does not apply leaves the pass to run; past them, a throw (a replay fault)
    // ends the evaluation as a run's would.
    bool apply(const Transition& t, std::size_t depth) {
        for (std::size_t k = 0; k < sims_.size(); ++k)
            if (sims_[k].free_runs() != t.sims[k].entry) return false;
        std::vector<Frame> ctx;
        const auto context = [&](const std::vector<Frame>& deeper) -> const std::vector<Frame>& {
            ctx.assign(frames_.begin(), frames_.end());
            ctx.insert(ctx.end(), deeper.begin(), deeper.end());
            return ctx;
        };
        for (const auto& c : t.ranges) {
            try {
                if (range_count(p_.refs[c.ref], c.level, context(c.deeper)) != c.count) return false;
            } catch (const std::logic_error&) {
                return false;
            }
        }
        std::vector<InstanceKey> freed;
        freed.reserve(t.frees.size());
        boost::unordered_flat_set<InstanceKey, InstanceKeyHash> distinct;
        for (const auto& f : t.frees) {
            InstanceKey key;
            try {
                key = resolve(p_.refs[f.ref], f.range, context(f.deeper));
            } catch (const std::logic_error&) {
                return false;   // (run instead: the run says what is wrong)
            }
            const auto* inst = find_instance(f.ref, key);
            if (!inst || inst->charged != f.charged || inst->sim != f.sim) return false;
            if (!distinct.insert(key).second) return false;
            freed.push_back(std::move(key));
        }
        for (const auto& c : t.ranges) note_range(c.ref, c.level, c.count, context(c.deeper));
        for (std::size_t i = 0; i < t.frees.size(); ++i) {
            const auto& f = t.frees[i];
            note_outside(f.ref, f.range, *find_instance(f.ref, freed[i]), context(f.deeper));
            erase_instance(f.ref, freed[i]);
        }
        for (std::size_t k = 0; k < sims_.size(); ++k) {
            const auto& st = t.sims[k];
            const auto peak = checked_resource_add(sims_[k].live(), st.excursion);
            sims_[k].apply_transition(st.live_change, st.new_slots, st.exit, peak);
            if (!windows_[k].empty()) windows_[k].back() = std::max(windows_[k].back(), peak);
        }
        nonzero = checked_resource_add(nonzero, t.nonzero);
        for (const auto& s : t.survivors) {
            InstanceKey key{s.body, s.ordinal, LevelPasses(cur_.begin(), cur_.begin() + static_cast<std::ptrdiff_t>(depth) + 1)};
            key.passes.insert(key.passes.end(), s.deeper.begin(), s.deeper.end());
            made_[depth].push_back(key);
            auto inst = s.inst;
            inst.born = born_++;
            if (!live_.emplace(std::move(key), inst).second)
                throw std::logic_error("plan: a reused pass's allocation collides with a live one");
        }
        return true;
    }

    // The middle passes pass+1 .. pass+r (r whole periods) repeat the last period's transitions: skipped exactly.
    void skip(std::size_t depth, std::int64_t pass, std::int64_t r, std::int64_t head,
              const std::vector<PassState>& history, std::int64_t period, const ProgramLoop& loop) {
        passes_skipped += static_cast<std::uint64_t>(r);
        if (period > 1) passes_cycled += static_cast<std::uint64_t>(r);
        const auto periods = static_cast<std::size_t>(r / period);
        const auto at = [&](std::int64_t back) -> const PassState& { return back_of(history, back); };
        // instances made in the middle: kept ones copied into every skipped pass (from the last period's pass
        // of its phase), the rest moved r passes on
        // (the loop's own list: the capture just before compacted it)
        std::vector<std::pair<InstanceKey, Instance>> moved, copies;
        auto& keys = made_[depth];
        std::vector<InstanceKey> staying;
        staying.reserve(keys.size());
        for (auto& key : keys) {
            const auto it = live_.find(key);
            if (it == live_.end()) throw std::logic_error("plan: a skip read a freed allocation");
            if (key.passes[depth] >= head) {   // (the list holds only this run's instances)
                if (is_kept(it->second.site, loop)) {
                    if (const auto made = key.passes[depth]; made > pass - period) {
                        for (auto q = made - pass + period; q <= r; q += period) {
                            auto k = key;
                            k.passes[depth] = pass + q;
                            copies.emplace_back(std::move(k), it->second);
                        }
                    }
                    staying.push_back(std::move(key));
                    continue;
                }
                auto k = key;
                k.passes[depth] += r;
                moved.emplace_back(std::move(k), std::move(it->second));
                live_.erase(it);
                continue;
            }
            staying.push_back(std::move(key));
        }
        keys = std::move(staying);
        for (auto* list : {&moved, &copies})
            for (auto& [k, inst] : *list) {
                keys.push_back(k);
                if (!live_.emplace(std::move(k), std::move(inst)).second)
                    throw std::logic_error("plan: a skipped pass's allocation collides with a live one");
            }
        // (each period: the last period's passes again, in order; live and pool rise by a period's rise each)
        std::size_t period_nonzero = 0;
        for (std::int64_t j = 0; j < period; ++j) period_nonzero = checked_resource_add(period_nonzero, at(j).nonzero);
        nonzero = checked_resource_add(nonzero, checked_resource_mul(period_nonzero, periods));
        for (std::size_t k = 0; k < sims_.size(); ++k) {
            const auto& c = at(0).sims[k];
            const auto& b = at(period).sims[k];
            const auto live_rise = c.live - b.live;   // (settled: none negative)
            const auto pool_rise = c.pool - b.pool;
            std::vector<std::size_t> slots;
            for (std::size_t q = 0; q < periods; ++q)
                for (auto j = period - 1; j >= 0; --j)
                    slots.insert(slots.end(), at(j).sims[k].new_slots.begin(), at(j).sims[k].new_slots.end());
            // (the highest window over the skipped passes: each phase's, risen by its rise a period, in the last
            //  period)
            std::size_t peak = 0;
            for (std::int64_t j = 0; j < period; ++j) {
                const auto rise = at(j).sims[k].window_peak - at(j + period).sims[k].window_peak;
                peak = std::max(peak, checked_resource_add(at(j).sims[k].window_peak, checked_resource_mul(rise, periods)));
            }
            sims_[k].extrapolate(checked_resource_mul(live_rise, periods), checked_resource_mul(pool_rise, periods),
                                 slots, peak);
            if (!windows_[k].empty()) windows_[k].back() = std::max(windows_[k].back(), peak);
        }
    }

};

// R3's class of a loop's count (Signature::count_class): 0 (no pass), 1, 2, 3 (each its own), 4 (four or more)
// for a loop without a middle; with one, 4 plus how many settle periods may skip a whole period at its middle's
// length (period P may once the middle holds settle_window(reach, P) + P passes): 4, none (every middle pass
// replayed), up to 4 + kSettlePeriods = 8, every period. Each replay path verified by a full trace before it is
// trusted (whether a loop settles, and at which period, is the data's: a class says what may happen).
// With a middle and four or more passes of which NONE is a middle pass, 9, and of which ONE is, 10 (E20: a
// middle serves these counts though the trace it was made from had two middle passes or more; head against
// tail with nothing between, and one pass between, are each a replay path of their own). The classes are
// bits of VariantState::class_seen, a 16-bit mask.
constexpr std::int64_t kNoMiddlePassClass = 9, kOneMiddlePassClass = 10;
std::int64_t count_class(std::int64_t n, const ProgramLoop& loop, std::int64_t reach) {
    if (n <= 0) return 0;
    if (n < 4) return n;
    if (!loop.has_middle) return 4;
    const auto middle = n - static_cast<std::int64_t>(loop.head) - static_cast<std::int64_t>(loop.tail);
    if (middle == 0) return kNoMiddlePassClass;
    if (middle == 1) return kOneMiddlePassClass;
    std::int64_t periods = 0;
    for (std::int64_t period = 1; period <= kSettlePeriods; ++period)
        periods += middle >= settle_window(reach, period) + period ? 1 : 0;
    return 4 + periods;
}

}  // namespace

std::string diagnose_use_work(std::vector<UseWork> a, std::vector<UseWork> b) {
    // (alike uses merged on each side: one (kind, geometry) a row, its executions and work summed)
    const auto merged = [](std::vector<UseWork>& v) {
        std::sort(v.begin(), v.end(), [](const UseWork& x, const UseWork& y) {
            return std::tie(x.kind, x.geometry) < std::tie(y.kind, y.geometry);
        });
        std::vector<UseWork> out;
        for (auto& w : v) {
            if (!out.empty() && out.back().kind == w.kind && out.back().geometry == w.geometry) {
                out.back().executions += w.executions;
                out.back().compute += w.compute;
            } else {
                out.push_back(std::move(w));
            }
        }
        return out;
    };
    const auto ma = merged(a), mb = merged(b);
    const auto text = [](const UseWork& w) {
        std::string g;
        for (std::size_t i = 0; i < w.geometry.size() && i < 12; ++i) g += (i ? "x" : "") + std::to_string(w.geometry[i]);
        if (w.geometry.size() > 12) g += "x...";
        return w.kind + "[" + g + "] x" + std::to_string(w.executions) + " " + fmt::format("{:.0f}", w.compute);
    };
    std::string only_a, only_b;
    std::size_t na = 0, nb = 0;
    std::size_t i = 0, j = 0;
    while (i < ma.size() || j < mb.size()) {
        const bool take_a = j >= mb.size() ||
                            (i < ma.size() && std::tie(ma[i].kind, ma[i].geometry) < std::tie(mb[j].kind, mb[j].geometry));
        const bool take_b = i >= ma.size() ||
                            (j < mb.size() && std::tie(mb[j].kind, mb[j].geometry) < std::tie(ma[i].kind, ma[i].geometry));
        if (take_a) {
            if (na++ < 4) only_a += (only_a.empty() ? "" : "; ") + text(ma[i]);
            ++i;
        } else if (take_b) {
            if (nb++ < 4) only_b += (only_b.empty() ? "" : "; ") + text(mb[j]);
            ++j;
        } else {
            // (R4's own tolerance: a difference it passes is not listed)
            if (ma[i].executions != mb[j].executions || work_differs(ma[i].compute, mb[j].compute)) {
                if (na++ < 4) only_a += (only_a.empty() ? "" : "; ") + text(ma[i]);
                if (nb++ < 4) only_b += (only_b.empty() ? "" : "; ") + text(mb[j]);
            }
            ++i;
            ++j;
        }
    }
    if (!na && !nb) return {};
    return fmt::format("uses differing: {} on the first side ({}), {} on the second ({})", na, only_a, nb, only_b);
}

std::string diagnose_replays(const PlanVariant& a, const std::vector<ReplayAllocation>& a_record,
                             const PlanVariant& b, const std::vector<ReplayAllocation>& b_record) {
    // Both sides' makers at index i. A variant read from the store has none: the other side's stands for it,
    // marked so.
    const auto makers = [&](std::size_t i) {
        auto ma = a.program().sites.at(a_record[i].site).maker;
        auto mb = b.program().sites.at(b_record[i].site).maker;
        if (ma.empty() && !mb.empty()) ma = mb + " (the other side's)";
        if (mb.empty() && !ma.empty()) mb = ma + " (the other side's)";
        if (ma.empty()) ma = mb = "(unknown)";
        return std::pair{ma, mb};
    };
    const auto common = std::min(a_record.size(), b_record.size());
    std::string out;
    for (std::size_t i = 0; i < common; ++i) {
        if (a_record[i].bytes == b_record[i].bytes) continue;
        const auto [ma, mb] = makers(i);
        // (each side's formula for it, in its own variant's symbols: what the template got wrong)
        const auto formula = [](const PlanVariant& v, std::uint32_t site) {
            const auto& s = v.program().sites.at(site);
            return s.bytes == kNoExpr ? std::string("a workspace") : v.pool().to_string(s.bytes);
        };
        out += "first differing allocation " + std::to_string(i) + ": " + std::to_string(a_record[i].bytes) +
               " bytes by " + ma + " = " + formula(a, a_record[i].site) + " against " +
               std::to_string(b_record[i].bytes) + " by " + mb + " = " + formula(b, b_record[i].site);
        break;
    }
    for (std::size_t i = 0; i < common; ++i) {
        if (a_record[i].pool_after == b_record[i].pool_after) continue;
        const auto [ma, mb] = makers(i);
        out += std::string(out.empty() ? "" : "; ") + "pools part after allocation " + std::to_string(i) + ": " +
               std::to_string(a_record[i].pool_after) + " (by " + ma + ") against " +
               std::to_string(b_record[i].pool_after) + " (by " + mb + ")";
        break;
    }
    if (a_record.size() != b_record.size())
        out += std::string(out.empty() ? "" : "; ") + std::to_string(a_record.size()) + " allocations against " +
               std::to_string(b_record.size());
    return out;
}

EvaluationResult PlanVariant::evaluate(std::span<const std::int64_t> bindings, int cuda_index,
                                       std::vector<ReplayAllocation>* record, std::vector<UseWork>* uses,
                                       bool settle, bool coverage_only, bool check_offsets) const {
    return evaluate_core(bindings, cuda_index, record, uses, settle, coverage_only, check_offsets, std::nullopt);
}

EvaluationResult PlanVariant::offsets_for(std::span<const std::int64_t> bindings, int cuda_index,
                                          std::uint32_t sim) const {
    if (sim >= program_.sims.size() || !program_.sims[sim].capture)
        throw std::logic_error("plan: offsets asked of simulation " + std::to_string(sim) + ", not a capturing one");
    return evaluate_core(bindings, cuda_index, nullptr, nullptr, true, false, false, sim);
}

std::optional<std::uint32_t> PlanVariant::draft_sim(std::size_t draft) const {
    for (const auto& [field, expr] : drafts_.at(draft).fields) {
        if (field != PlanField::workspace_reuse_bytes) continue;
        if (expr == kNoExpr || pool_.node(expr).op != ExprOp::Atom) return std::nullopt;
        const auto& ref = pool_.atoms().at(static_cast<std::size_t>(pool_.node(expr).k));
        if (ref.kind != AtomKind::Pool || ref.body >= program_.sims.size() || !program_.sims[ref.body].capture)
            return std::nullopt;
        return ref.body;
    }
    return std::nullopt;
}

EvaluationResult PlanVariant::evaluate_core(std::span<const std::int64_t> bindings, int cuda_index,
                                            std::vector<ReplayAllocation>* record, std::vector<UseWork>* uses,
                                            bool settle, bool coverage_only, bool check_offsets,
                                            std::optional<std::uint32_t> offsets_sim) const {
    if (check_offsets && settle)
        throw std::logic_error("plan: offsets are checked on the every-pass replay (settle off)");
    // (a record's frees name their allocations by place: every pass replayed, from an empty record)
    if (record && (settle || !record->empty()))
        throw std::logic_error("plan: a record is made on the every-pass replay (settle off), into an empty record");
    if (offsets_sim && (check_offsets || coverage_only || record || uses))
        throw std::logic_error("plan: a stage's offsets are made alone (no check, coverage, record or uses)");
    EvaluationResult result;
    auto phase_start = std::chrono::steady_clock::now();
    const auto phase_end = [&](std::size_t phase) {
        const auto now = std::chrono::steady_clock::now();
        result.phase_ms[phase] = std::chrono::duration<double, std::milli>(now - phase_start).count();
        phase_start = now;
    };
    if (const auto bad = pool_.check_bindings(bindings); !bad.empty()) {
        result.reason = bad;
        return result;
    }
    if (use_first_.size() != program_.uses.size() || body_allocs_.size() != program_.bodies.size() ||
        local_ref_.size() != program_.refs.size() || use_body_start_.size() != program_.uses.size() + 1 ||
        loop_reach_.size() != program_.loops.size())
        throw std::logic_error("plan: a variant not indexed");
    // (one buffer a thread, reused: a pool's values are hundreds of kilobytes, and a fresh vector an evaluation
    //  page-faulted them in every time; zeroed, so a node no closure lists reads 0 as before. evaluate is
    //  therefore not re-entrant on one thread: no preparer evaluates a template, and none may)
    thread_local std::vector<std::int64_t> values_buffer;
    values_buffer.assign(pool_.size(), 0);
    auto& values = values_buffer;
    // A node that cannot be evaluated here (a division by a non-positive value, an overflow: a division a
    // guard protects, at a binding past the guard) refuses the variant only if the job reads it. A template
    // holds the expressions of every pass its trace had; at a count with no middle pass the middle's guards,
    // nested loop counts, allocation sizes and operator geometries are not this job's, and one of them
    // failing (or an operator of theirs choosing another kernel) must not refuse a count the loop serves
    // (E20: each such refusal was a variant).
    std::vector<ExprPool::FailedNode> failed;
    std::vector<std::uint8_t> tainted;   // (filled only when something failed: rare)
    const auto evaluate_nodes = [&](const std::vector<ExprId>& nodes) {
        const auto before = failed.size();
        pool_.evaluate(bindings, values, nodes, failed);
        if (failed.size() != before) tainted = pool_.depends_on_failed(failed);
    };
    // Whether the job reads a failed node through `e`; sets the refusal.
    const auto unreadable = [&](ExprId e) {
        if (tainted.empty() || e == kNoExpr || !tainted[e]) return false;
        result.reason = failed.front().why;
        return true;
    };
    evaluate_nodes(guard_nodes_);
    // (the loops' counts before the guards: a count the bodies do not serve is said as that, not as whichever
    // guard of a pass the job does not have happens to fail. A loop inside a middle the job has no pass of
    // does not run: its count is not asked, and its class is "no pass".)
    // Whether the passes `when` names all run. No: a count that can be read says one does not (whatever the
    // others are). Unreadable: none says so, and one cannot be evaluated; the refusal is set.
    enum class Runs { No, Yes, Unreadable };
    const auto runs = [&](const RunWhen& when) {
        bool unread = false;
        for (const auto& need : when) {
            const auto count = program_.loops[need.first].count;
            if (!tainted.empty() && tainted[count]) unread = true;
            else if (values.at(count) < need.second) return Runs::No;
        }
        if (!unread) return Runs::Yes;
        result.reason = failed.front().why;
        return Runs::Unreadable;
    };
    for (std::size_t l = 0; l < program_.loops.size(); ++l) {
        const auto& loop = program_.loops[l];
        if (const auto reached = runs(loop.runs_when); reached != Runs::Yes) {
            if (reached == Runs::Unreadable) return result;
            // (its own class: "not reached" is not "reached with no pass", which a uniform loop serves and R3
            // verifies apart)
            result.signature.count_class.push_back(kClassNotReached);
            continue;
        }
        if (unreadable(loop.count)) return result;
        const auto n = values.at(loop.count);
        if (n != loop.traced_count && (n < loop.count_lo || n > loop.count_hi)) {
            result.reason = "loop " + loop.name + " runs " + std::to_string(n) + " passes; its bodies serve " +
                            (loop.count_lo == loop.count_hi ? std::to_string(loop.count_lo)
                                                            : std::to_string(loop.count_lo) + " or more");
            return result;
        }
        result.signature.count_class.push_back(static_cast<std::uint8_t>(count_class(n, loop, loop_reach_.at(l))));
    }
    for (std::size_t g = 0; g < guards_.size(); ++g) {
        // (a guard taken in middle passes only is asked of a job that has one of them)
        // (asked where any of its scopes runs; refused only where none is known to and one cannot be told)
        const auto& scope = guard_scope_[g];
        if (!scope.empty()) {
            bool asked = false, unread = false;
            for (const auto& when : scope) {
                const auto reached = runs(when);
                if (reached == Runs::Yes) { asked = true; break; }
                unread = unread || reached == Runs::Unreadable;
            }
            if (!asked) {
                if (unread) return result;
                result.reason.clear();
                continue;
            }
            result.reason.clear();
        }
        if (unreadable(guards_[g].lhs) || unreadable(guards_[g].rhs)) return result;
        if (!ExprPool::holds(guards_[g], values)) {
            result.reason = "guard " + std::to_string(g) + " does not hold";   // (its text: guard_text)
            result.failed_guard = g;
            return result;
        }
    }
    evaluate_nodes(value_nodes_);
    // Executions of each use site: the product of its loops' pass counts -- each body's count, from the root
    // down its loops (a body belongs to one loop), summed over the bodies holding the use.
    std::vector<std::uint64_t> body_times(program_.bodies.size(), 0);
    const std::function<void(std::uint32_t, std::uint64_t)> walk = [&](std::uint32_t body, std::uint64_t times) {
        body_times.at(body) += times;
        for (auto i = loop_start_.at(body); i < loop_start_.at(body + 1); ++i) {
            const auto& loop = program_.loops[body_loops_[i]];
            const auto n = values.at(loop.count);
            for (std::uint32_t h = 0; h < loop.head && h < n; ++h) walk(loop.bodies[h], times);
            if (loop.has_middle) {
                const auto middle = n - static_cast<std::int64_t>(loop.head) - static_cast<std::int64_t>(loop.tail);
                if (middle > 0) walk(loop.bodies[loop.head], times * static_cast<std::uint64_t>(middle));
                for (std::uint32_t t = 0; t < loop.tail; ++t) walk(loop.bodies[loop.head + 1 + t], times);
            }
        }
    };
    walk(0, 1);
    std::vector<std::uint64_t> executions(program_.uses.size(), 0);
    for (std::size_t u = 0; u < program_.uses.size(); ++u)
        for (auto i = use_body_start_[u]; i < use_body_start_[u + 1]; ++i) executions[u] += body_times[use_bodies_[i]];
    // What this job reads of the values: the sizes of the allocations in the bodies it runs, the geometries of
    // the operators it runs (below), its plans' fields.
    if (!tainted.empty()) {
        for (std::uint32_t b = 0; b < program_.bodies.size(); ++b) {
            if (!body_times[b]) continue;
            for (const auto& op : program_.bodies[b])
                if (op.kind == ProgramOp::Kind::Alloc && program_.sites[op.a].use == kNoIndex &&
                    unreadable(program_.sites[op.a].bytes))
                    return result;
        }
        // (a field with no atom that cannot be read: refused before the operators are prepared and the
        // program is replayed; one with an atom is looked at after them, below)
        for (const auto& draft : drafts_)
            for (const auto& [field, expr] : draft.fields)
                if (unreadable(expr)) return result;
    }
    {
        // (a planned output's numbers have no atom: read like the fields, with or without a failed node)
        bool output_unreadable = false;
        if (!tainted.empty())
            for (const auto& draft : drafts_)
                draft.each_output_expr([&](ExprId e) { output_unreadable = output_unreadable || unreadable(e); });
        if (output_unreadable) return result;
    }
    for (const auto& d : divisions_) {
        const auto operands = pool_.operands(d);
        // (a division this job could not evaluate, in a pass it does not run -- its divisor is not positive
        // there, or an operand of its could not be evaluated: its own class, not the class the values
        // standing in would give)
        if (!tainted.empty() && tainted[d]) {
            result.signature.division_class.push_back(kDivisionNotEvaluated);
            continue;
        }
        const auto dividend = values.at(operands[0]);
        const auto divisor = values.at(operands[1]);
        const auto multiple = [&](std::int64_t x) { return divisor > 0 && floor_mod(x, divisor) == 0; };
        std::int64_t variable = 0;
        // (an overflowing difference is no multiple anyone verified: its own class with bit 1 clear)
        const bool whole = !__builtin_sub_overflow(dividend, division_offsets_[&d - divisions_.data()], &variable) &&
                           multiple(variable);
        result.signature.division_class.push_back(static_cast<std::uint8_t>((multiple(dividend) ? 1 : 0) | (whole ? 2 : 0)));
    }
    phase_end(0);
    if (coverage_only) {
        result.applies = true;   // (so far: an operator's kernel choice may still refuse it, evaluate proper)
        return result;
    }
    // Library operators for the evaluated geometries.
    std::vector<std::shared_ptr<const PreparedUse>> prepared(program_.uses.size());
    std::vector<std::vector<std::size_t>> workspaces(program_.uses.size());
    // (an operator in no body this job runs is not prepared: it has no workspace here, and what kernel it
    // would choose at a pass the job does not have decides nothing)
    static const auto not_run = std::make_shared<const PreparedUse>();
    std::vector<std::uint8_t> wanted(program_.uses.size(), 0);   // per first use: one that shares it runs
    for (std::size_t u = 0; u < program_.uses.size(); ++u)
        if (executions[u]) wanted[use_first_[u]] = 1;
    for (std::size_t u = 0; u < program_.uses.size(); ++u) {
        const auto& use = program_.uses[u];
        if (!executions[u] && !wanted[u]) {
            prepared[u] = not_run;
            workspaces[u].assign(use.workspace_count, 0);
            continue;
        }
        if (const auto first = use_first_[u]; first != u) {
            // (the same operator at the same geometry as an earlier use: prepared once)
            prepared[u] = prepared[first];
            workspaces[u] = workspaces[first];
        } else {
            boost::container::small_vector<std::int64_t, 16> geometry;
            for (const auto e : use.geometry) {
                if (unreadable(e)) return result;
                geometry.push_back(values.at(e));
            }
            prepared[u] = prepare_use(use.kind, cuda_index, std::span<const std::int64_t>(geometry.data(), geometry.size()),
                                      use.flags);
            // (every workspace, a zero-byte one in its place: the trace's list, note_workspace, E30)
            workspaces[u].assign(prepared[u]->workspaces.begin(), prepared[u]->workspaces.end());
        }
        if (prepared[u]->choice != use.choice) {
            result.reason = "operator " + use.kind + " chooses kernel " + std::to_string(prepared[u]->choice) +
                            " at this geometry, " + std::to_string(use.choice) + " at the trace";
            return result;
        }
        if (workspaces[u].size() != use.workspace_count) {
            result.reason = "operator " + use.kind + " makes " + std::to_string(workspaces[u].size()) +
                            " workspaces at this geometry, " + std::to_string(use.workspace_count) + " at the trace";
            return result;
        }
    }
    phase_end(1);
    // (E23: what plan_offsets reads of this evaluation, for a stage's offsets and for the check alike)
    const auto aligned_bytes = [&](std::uint32_t site) {
        return site_aligned_bytes(program_, program_.sites.at(site), values, workspaces);
    };
    const auto loop_count = [&](std::uint32_t loop) { return values.at(program_.loops.at(loop).count); };
    if (offsets_sim) {
        // E23 step 9: one simulation's offsets for a stage's run, at this evaluation's numbers; the cursor's walk
        // reads each site's aligned bytes and each loop's count (-1: a loop this job does not reach, or whose count
        // could not be read here: the cursor is lost if the run enters it)
        auto planned = plan_offsets(*this, *offsets_sim, aligned_bytes, loop_count);
        result.applies = true;
        if (!planned) return result;
        auto made = std::make_shared<StageOffsets>();
        made->plan = std::move(*planned);
        made->site_bytes.assign(program_.sites.size(), 0);
        for (std::uint32_t site = 0; site < program_.sites.size(); ++site)
            if (program_.sites[site].sim == *offsets_sim) made->site_bytes[site] = aligned_bytes(site);
        mark_served_loops(program_, *made);
        made->loop_counts.assign(program_.loops.size(), -1);
        for (std::size_t l = 0; l < program_.loops.size(); ++l) {
            const auto count = program_.loops[l].count;
            if (runs(program_.loops[l].runs_when) == Runs::Yes && (tainted.empty() || !tainted[count]))
                made->loop_counts[l] = values.at(count);
        }
        result.stage_offsets = std::move(made);
        return result;
    }
    // E23: each capturing simulation's offset plan, checked by this replay (check_offsets only). A plan that can
    // not be made is a defect reported in the result, never a failure of the answer.
    std::vector<OffsetPlan> offset_plans;
    std::vector<double> offset_plan_ms;
    std::vector<std::unique_ptr<OffsetChecker>> offset_checkers;
    std::vector<OffsetChecker*> checkers;
    if (check_offsets) {
        try {
            offset_plans.reserve(program_.sims.size());
            for (std::uint32_t sim = 0; sim < program_.sims.size(); ++sim) {
                if (!program_.sims[sim].capture) continue;
                const auto planning = std::chrono::steady_clock::now();
                auto planned = plan_offsets(*this, sim, aligned_bytes, loop_count);
                if (!planned) continue;
                offset_plans.push_back(std::move(*planned));
                offset_plan_ms.push_back(
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - planning).count());
            }
            checkers.assign(program_.sims.size(), nullptr);
            for (const auto& planned : offset_plans) {
                offset_checkers.push_back(std::make_unique<OffsetChecker>(planned));
                checkers[planned.sim] = offset_checkers.back().get();
            }
        } catch (const std::exception& e) {
            result.offset_error = std::string("the offset plan could not be made: ") + e.what();
            checkers.clear();
            offset_checkers.clear();
        }
    }
    Replay replay(*this, values, workspaces, record, settle, checkers);
    replay.run();
    for (std::size_t i = 0; i < offset_checkers.size(); ++i) {
        const auto& check = offset_checkers[i];
        const auto sim = check->plan().sim;
        std::size_t rules = 0;
        for (const auto& site : check->plan().rules) rules += site.size();
        result.offsets.push_back({sim, check->plan().region, replay.sims_.at(sim).pool(), check->live_peak(),
                                  check->checked(), check->plan().describe(4), offset_plan_ms.at(i), rules});
        if (result.offset_error.empty() && !check->error().empty())
            result.offset_error = "sim " + std::to_string(sim) + ": " + check->error();
    }
    result.nonzero_allocations = replay.nonzero;
    result.replay_bodies = replay.bodies_run;
    result.replay_ops = replay.ops_run;
    result.replay_skipped = replay.passes_skipped;
    result.replay_cycled = replay.passes_cycled;
    result.replay_reused = replay.passes_reused;
    phase_end(2);
    // Atoms, then the drafts' fields.
    const auto& atoms = pool_.atoms();
    std::vector<std::int64_t> atom_values(atoms.size(), 0);
    for (std::size_t i = 0; i < atoms.size(); ++i) {
        const auto& atom = atoms[i];
        switch (atom.kind) {
            case AtomKind::Peak: atom_values[i] = static_cast<std::int64_t>(replay.sims_.at(atom.body).peak()); break;
            case AtomKind::Pool: atom_values[i] = static_cast<std::int64_t>(replay.sims_.at(atom.body).pool()); break;
            case AtomKind::Slot: {
                const auto& slots = replay.sims_.at(atom.body).slot_sizes();
                atom_values[i] = atom.index < slots.size() ? static_cast<std::int64_t>(slots[atom.index]) : 0;
                break;
            }
            case AtomKind::Workspace: {
                const auto site = program_.trace_use_site.at(atom.body);
                if (site == kNoIndex) throw std::logic_error("plan: a workspace atom of an unmapped use");
                atom_values[i] = static_cast<std::int64_t>(aligned_device_tensor_bytes(workspaces[site].at(atom.index)));
                break;
            }
            case AtomKind::Funding: {
                const auto site = program_.trace_use_site.at(atom.body);
                if (site == kNoIndex) throw std::logic_error("plan: a funding atom of an unmapped use");
                atom_values[i] = static_cast<std::int64_t>(prepared[site]->funding);
                break;
            }
        }
    }
    // (guards and loop counts are atom-free: atom_free. A node with an atom fails as any other does, and
    // refuses the variant only if the job reads it: its plans' fields)
    const auto failed_before_atoms = failed.size();
    pool_.evaluate_atoms(atom_values, values, atom_nodes_, failed);
    if (failed.size() != failed_before_atoms) tainted = pool_.depends_on_failed(failed);
    for (const auto& draft : drafts_)
        for (const auto& [field, expr] : draft.fields)
            if (unreadable(expr)) return result;
    if (uses)
        for (std::size_t u = 0; u < program_.uses.size(); ++u) {
            UseWork work{program_.uses[u].kind, {}, executions[u],
                         static_cast<double>(executions[u]) * prepared[u]->compute_operations};
            for (const auto e : program_.uses[u].geometry) work.geometry.push_back(values.at(e));
            uses->push_back(std::move(work));
        }
    // the drafts' plans, then one pass over the uses adding each to the drafts it serves (a use names its
    // drafts: a pass per draft over every use, asking each whether it served, made the phase drafts x uses)
    result.plans.reserve(drafts_.size());
    for (const auto& draft : drafts_) {
        auto plan = draft.plan;
        for (const auto& [field, expr] : draft.fields)
            set_plan_field(plan, field, expr == kNoExpr ? get_plan_field(draft.plan, field) : values.at(expr));
        // (the planned outputs at this job's sizes: each number its formula's value, a constant as traced)
        if (draft.outputs.size() != plan.outputs.size())
            throw std::logic_error("plan: a draft's output formulas do not match its planned outputs");
        for (std::size_t o = 0; o < draft.outputs.size(); ++o) {
            const auto& from = draft.outputs[o];
            auto& out = plan.outputs[o];
            if (from.sizes.size() != out.sizes.size() || from.strides.size() != out.strides.size())
                throw std::logic_error("plan: a planned output's rank differs from its formulas'");
            const auto at_job = [&](ExprId e, std::int64_t& number) { if (e != kNoExpr) number = values.at(e); };
            for (std::size_t d = 0; d < from.sizes.size(); ++d) at_job(from.sizes[d], out.sizes[d]);
            for (std::size_t d = 0; d < from.strides.size(); ++d) at_job(from.strides[d], out.strides[d]);
            at_job(from.storage_offset, out.storage_offset);
            at_job(from.storage_bytes, out.storage_bytes);
        }
        plan.convolution_plans.clear();
        plan.nvfp4_plans.clear();
        plan.attention_plans.clear();
        plan.sage_plans.clear();
        result.plans.push_back(std::move(plan));
    }
    // invocations and compute: the trace's, with its uses' part replaced by the evaluated uses' (and the same
    // for their once-a-stage part)
    struct UseSums {
        std::uint64_t invocations = 0, once_invocations = 0;
        double compute = 0.0, once_compute = 0.0;
    };
    std::vector<UseSums> sums(drafts_.size());
    // (each distinct prepared use attached once a draft: alike uses share one, and an attach searches the
    //  plan's list; per (draft, first alike use))
    std::vector<std::uint8_t> attached(drafts_.size() * program_.uses.size(), 0);
    for (std::size_t u = 0; u < program_.uses.size(); ++u) {
        const auto& use = program_.uses[u];
        const auto invocations = executions[u] * prepared[u]->invocations;
        const auto compute = static_cast<double>(executions[u]) * prepared[u]->compute_operations;
        for (const auto k : use.drafts) {   // (distinct, each a draft: compile, decode_variant)
            if (prepared[u]->attach &&
                !std::exchange(attached[k * program_.uses.size() + use_first_[u]], std::uint8_t{1}))
                prepared[u]->attach(result.plans[k]);
            auto& sum = sums[k];
            sum.invocations += invocations;
            sum.compute += compute;
            if (use.once) {
                sum.once_invocations += invocations;
                sum.once_compute += compute;
            }
        }
    }
    for (std::size_t k = 0; k < drafts_.size(); ++k) {
        const auto& draft = drafts_[k];
        const auto& sum = sums[k];
        auto& plan = result.plans[k];
        plan.operator_invocations = plan.operator_invocations -
                                    std::min(plan.operator_invocations, draft.traced_use_invocations) +
                                    sum.invocations;
        plan.compute_operations = plan.compute_operations - draft.traced_use_compute + sum.compute;
        plan.once_operator_invocations = plan.once_operator_invocations -
                                         std::min(plan.once_operator_invocations, draft.traced_once_use_invocations) +
                                         sum.once_invocations;
        plan.once_compute_operations = plan.once_compute_operations - draft.traced_once_use_compute + sum.once_compute;
    }
    phase_end(3);
    result.applies = true;
    return result;
}

}  // namespace foxburrow::plan
