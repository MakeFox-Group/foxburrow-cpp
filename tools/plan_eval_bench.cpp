// plan_eval_bench — a stored template's evaluation time, alone (design-unified-plan-system-2026-12-16.md
// §12's 2 ms bar), out of the daemon: no other job's trace on the CPU, the same file a job's evaluation reads.
//
//   plan_eval_bench [--cuda N] [--repeat R] [--flush] [--idle MS] [--loops] [--offsets] [--sites a,b]
//                   <k/file.key | store directory>...
//
// Each variant of each file is evaluated at bindings drawn from its own verified values (R3's sets: the i-th
// binding takes each symbol's i-th verified value, the last one when a symbol has fewer), R times each. The
// library operators are STAND-INS: preparing the real ones (cuDNN, cuBLASLt) needs the daemon's managed arena
// on the card, which a tool beside a running service must not carve. A stand-in answers each use with the
// trace's workspace count and kernel choice for its evaluated geometry (so the variant applies) and workspaces
// sized from the geometry (product of its values x 2 bytes, capped at 512 MiB, halved per further workspace):
// the replay's operations, reuses and skips are the real program's, the bytes it simulates approximate. The
// bar's time is the evaluation's CPU work, which this measures; the uses phase is the stand-ins' (not the bar's),
// and the stand-ins attach nothing, so the plans phase omits the real operators' attach. --flush writes 256 MiB
// between evaluations, so each starts with cold caches, as a job after idle does; --idle sleeps MS before each
// (the core's clock falls back as it would between jobs). Prints per variant the phases' medians (values and
// guards, uses, replay, plans) and the bar's time (all but uses) at its median and worst, and the replay's counts.
// --offsets replays every pass and plans and checks each capturing simulation's static offsets (E23), printing
// per simulation plan_offsets' own time, its rules, its region against the live peak and the never-split pool;
// and per draft its stage offsets, then a perfect run (the plan's own allocations) walked by a StageCursor, which
// must take every allocation's site (a cursor defect otherwise).

#include "foxburrow/plan_access.hpp"
#include "foxburrow/plan_offsets.hpp"
#include "foxburrow/plan_operator.hpp"
#include "foxburrow/plan_store.hpp"
#include "foxburrow/plan_template.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <functional>
#include <iterator>
#include <memory>
#include <map>
#include <set>
#include <span>
#include <tuple>
#include <utility>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

// A stage run that makes exactly its plan, walked by the run's own cursor (StageCursor): the simulation's
// allocations with bytes in program order, its own loops entered at their counts (plan_repeat's calls), every pass
// on its planned body. Each allocation must take its site -- matched, or consumed to the stage's end -- with none
// skipped and the cursor never lost: anything else is a cursor defect (9.6 (c7'): a window that never reached a
// later simulation, a loop of another simulation entered by name).
struct PerfectWalk {
    std::uint64_t asked = 0, missed = 0, unreached = 0;   // (unreached: served loops whose count is unreadable here)
    bool lost = false;
    std::uint64_t matched = 0, to_end = 0, skipped = 0;
    bool defect() const { return missed || skipped || lost; }
};
// (the whole run's tally: walks made, allocations asked, defects; the exit status follows it)
struct WalkTotals {
    std::uint64_t walks = 0, asked = 0, defects = 0, empty = 0, no_offsets = 0, unnamed = 0;
} walk_totals;
PerfectWalk perfect_walk(const std::shared_ptr<const foxburrow::plan::PlanVariant>& variant,
                         const std::shared_ptr<const foxburrow::plan::StageOffsets>& offsets) {
    using foxburrow::plan::ProgramOp;
    const auto& p = variant->program();
    const auto& o = *offsets;
    foxburrow::plan::StageCursor cursor(variant, offsets);
    PerfectWalk w;
    std::function<void(std::uint32_t)> walk = [&](std::uint32_t body) {
        for (const auto& op : p.bodies.at(body)) {
            if (op.kind == ProgramOp::Kind::Alloc) {
                const auto bytes = o.site_bytes.at(op.a);
                if (!bytes) continue;
                ++w.asked;
                const auto to_end = cursor.to_end();
                if (!cursor.match(bytes, p.sites.at(op.a).input) && cursor.to_end() == to_end) ++w.missed;
            } else if (op.kind == ProgramOp::Kind::Loop && o.loop_served.at(op.a)) {
                // (every loop the run makes: the simulation's own, those holding no allocation among them --
                //  another simulation's loops are not this run's code)
                const auto& loop = p.loops.at(op.a);
                const auto n = o.loop_counts.at(op.a);
                // (a count unreadable here: what follows in this body cannot be walked -- reported apart, never
                //  blamed on the cursor)
                if (n < 0) {
                    ++w.unreached;
                    return;
                }
                cursor.begin_loop(loop.name, n);
                for (std::int64_t pass = 0; pass < n; ++pass) {
                    cursor.begin_pass(pass);
                    walk(foxburrow::plan::loop_body_for(loop, pass, n));
                }
                cursor.end_loop();
            }
        }
    };
    walk(0);   // (body 0: the root)
    w.lost = cursor.lost();
    w.matched = cursor.matched();
    w.to_end = cursor.to_end();
    w.skipped = cursor.skipped();
    return w;
}

// The stand-ins' answers: (kind, flags, evaluated geometry) -> the trace's (workspace count, choice), filled
// for each binding before it is evaluated (stand_in_shapes).
using UseShape = std::tuple<std::string, std::vector<std::int64_t>, std::vector<std::int64_t>>;
std::map<UseShape, std::set<std::pair<std::uint32_t, std::int64_t>>> traced;

void stand_in_shapes(const foxburrow::plan::PlanVariant& variant, const std::vector<std::int64_t>& bindings) {
    const auto& pool = variant.pool();
    std::vector<foxburrow::plan::ExprId> roots;
    for (const auto& u : variant.program().uses) roots.insert(roots.end(), u.geometry.begin(), u.geometry.end());
    std::vector<std::int64_t> values(pool.size(), 0);
    pool.evaluate(bindings, values, pool.closure(roots));
    for (const auto& u : variant.program().uses) {
        std::vector<std::int64_t> geometry;
        for (const auto e : u.geometry) geometry.push_back(values[e]);
        traced[{u.kind, u.flags, std::move(geometry)}].insert({u.workspace_count, u.choice});
    }
}

double median(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

void flush_caches() {
    static std::vector<unsigned char> sink(std::size_t{256} << 20);
    static unsigned char value = 0;
    std::memset(sink.data(), ++value, sink.size());
}

}  // namespace

int main(int argc, char** argv) {
    int cuda = 0;
    int repeat = 5;
    bool flush = false;
    bool guards = false;  // (--guards: each variant's guards as text and its verified values per symbol; no evaluation)
    bool loops = false;   // (--loops: each variant's loops -- name, traced count, head, middle, tail, reach)
    // (--offsets: every pass replayed with each capturing simulation's static offsets planned and checked (E23),
    //  as a check of the daemon's is; per simulation its plan_offsets time, rules, region and live peak)
    bool offsets = false;
    // (--sites a,b,...: each listed program site's body and the ops around it -- allocations by site, frees by the
    //  site they name where it is the same body's, loops by name -- the program's order to read a run against)
    std::vector<std::uint32_t> sites;
    int idle_ms = 0;
    std::vector<std::filesystem::path> files;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--cuda" && i + 1 < argc) cuda = std::atoi(argv[++i]);
        else if (arg == "--repeat" && i + 1 < argc) repeat = std::max(1, std::atoi(argv[++i]));
        else if (arg == "--flush") flush = true;
        else if (arg == "--loops") loops = true;
        else if (arg == "--offsets") offsets = true;
        else if (arg == "--sites" && i + 1 < argc) {
            std::string list = argv[++i];
            for (std::size_t at = 0; at < list.size();) {
                const auto comma = list.find(',', at);
                sites.push_back(static_cast<std::uint32_t>(std::stoul(list.substr(at, comma - at))));
                at = comma == std::string::npos ? list.size() : comma + 1;
            }
        }
        else if (arg == "--guards") guards = true;
        else if (arg == "--idle" && i + 1 < argc) idle_ms = std::max(0, std::atoi(argv[++i]));
        else if (std::filesystem::is_directory(arg)) {
            // (a store's build directory, or its k/ directory of key files)
            const std::filesystem::path dir(arg);
            const auto keys = std::filesystem::is_directory(dir / "k") ? dir / "k" : dir;
            for (const auto& entry : std::filesystem::directory_iterator(keys))
                if (entry.path().extension() == ".key") files.push_back(entry.path());
        } else {
            files.emplace_back(arg);
        }
    }
    if (files.empty()) {
        std::fprintf(stderr, "usage: plan_eval_bench [--cuda N] [--repeat R] [--flush] [--idle MS] [--loops] "
                             "[--offsets] [--sites a,b] <k/file.key | store directory>...\n");
        return 2;
    }
    std::sort(files.begin(), files.end());
    // the host kinds as the daemon registers them; the library kinds as stand-ins (above), answering with the
    // trace's (workspace count, choice) for the use's (kind, flags, evaluated geometry)
    fb::register_work_use();
    fb::register_topk_use();
    std::set<std::string> kinds;
    for (const auto& path : files) {
        try {
            for (const auto& sv : foxburrow::plan::store::read_file(path).second.variants)
                for (const auto& u : sv.variant->program().uses) kinds.insert(u.kind);
        } catch (const std::exception&) {
            // (said again where the file is evaluated)
        }
    }
    for (const auto& kind : kinds) {
        if (foxburrow::plan::operator_kind_registered(kind)) continue;
        foxburrow::plan::register_operator_kind(kind, [kind](int, std::span<const std::int64_t> geometry,
                                                             std::span<const std::int64_t> flags) {
            const auto it = traced.find({kind, std::vector<std::int64_t>(flags.begin(), flags.end()),
                                         std::vector<std::int64_t>(geometry.begin(), geometry.end())});
            if (it == traced.end() || it->second.size() != 1)
                throw std::runtime_error("stand-in " + kind + ": no single traced shape for this use");
            const auto [count, choice] = *it->second.begin();
            double elements = 1;
            for (const auto g : geometry) elements *= static_cast<double>(std::max<std::int64_t>(g, 1));
            auto bytes = static_cast<std::size_t>(std::min(elements * 2.0, 512.0 * 1024 * 1024));
            foxburrow::plan::PreparedUse use;
            for (std::uint32_t w = 0; w < count; ++w, bytes = std::max<std::size_t>(bytes / 2, 256))
                use.workspaces.push_back(bytes);
            use.choice = choice;
            return use;
        });
    }
    for (const auto& path : files) {
        std::pair<std::string, foxburrow::plan::store::StoredKey> stored;
        try {
            stored = foxburrow::plan::store::read_file(path);
        } catch (const std::exception& e) {
            std::printf("%s: %s\n", path.filename().c_str(), e.what());
            continue;
        }
        const auto& [key, state] = stored;
        std::printf("%s\n", key.substr(0, 160).c_str());
        if (guards) {
            if (state.exact_only) std::printf("  exact only: %s\n", state.reason.c_str());
            for (std::size_t vi = 0; vi < state.variants.size(); ++vi) {
                const auto& v = *state.variants[vi].variant;
                std::printf("  variant %zu: %zu guards\n", vi + 1, v.guards().size());
                for (std::size_t g = 0; g < v.guards().size(); ++g)
                    std::printf("    guard %zu: %s  [%s]\n", g, v.guard_text(g).c_str(), v.guard_where(g).c_str());
                const auto& verified = state.variants[vi].verified;
                for (std::size_t sy = 0; sy < verified.size(); ++sy) {
                    std::string values;
                    for (const auto x : verified[sy]) values += (values.empty() ? "" : ",") + std::to_string(x);
                    std::printf("    symbol %zu (%s) verified {%s}\n", sy,
                                sy < v.pool().symbols().size() ? v.pool().symbols()[sy].name.c_str() : "?",
                                values.c_str());
                }
            }
            continue;
        }
        if (!sites.empty()) {
            for (std::size_t vi = 0; vi < state.variants.size(); ++vi) {
                const auto& p = state.variants[vi].variant->program();
                for (const auto site : sites)
                    for (std::uint32_t b = 0; b < p.bodies.size(); ++b) {
                        const auto& ops = p.bodies[b];
                        std::vector<std::uint32_t> body_sites;
                        std::size_t at = ops.size(), instance = 0;   // (its last making in the body, and its ordinal)
                        for (std::size_t j = 0; j < ops.size(); ++j)
                            if (ops[j].kind == foxburrow::plan::ProgramOp::Kind::Alloc) {
                                if (ops[j].a == site) { at = j; instance = body_sites.size(); }
                                body_sites.push_back(ops[j].a);
                            }
                        // (a free of this pass's own instance: every level Same, the replay's local test)
                        const auto& local = state.variants[vi].variant->local_refs();
                        if (at == ops.size()) continue;
                        // (the body's own free of that instance, if any: where the program ends it)
                        std::size_t freed = ops.size();
                        for (std::size_t j = at + 1; j < ops.size() && freed == ops.size(); ++j)
                            if (ops[j].kind == foxburrow::plan::ProgramOp::Kind::Free && local.at(ops[j].a) &&
                                p.refs.at(ops[j].a).ordinal == instance)
                                freed = j;
                        std::printf("  variant %zu site %u (%s, sim %llu): body %u op %zu of %zu, freed %s\n", vi + 1,
                                    site, site < p.sites.size() ? p.sites[site].maker.c_str() : "?",
                                    site < p.sites.size() ? static_cast<unsigned long long>(p.sites[site].sim) : 0ULL,
                                    b, at, ops.size(),
                                    freed == ops.size() ? "never in its body"
                                                        : ("at op " + std::to_string(freed)).c_str());
                        const auto from = at > 10 ? at - 10 : 0, to = std::min(ops.size(), at + 14);
                        for (auto j = from; j < to; ++j) {
                            const auto& op = ops[j];
                            using K = foxburrow::plan::ProgramOp::Kind;
                            std::string text;
                            if (op.kind == K::Alloc) text = "alloc site " + std::to_string(op.a);
                            else if (op.kind == K::Loop) text = "loop " + p.loops.at(op.a).name;
                            else if (op.kind == K::Use) text = "use " + std::to_string(op.a);
                            else {
                                const auto& ref = p.refs.at(op.a);
                                text = std::string(op.kind == K::Free ? "free" : "free-range") + " ordinal " +
                                       std::to_string(ref.ordinal) + " levels " + std::to_string(ref.levels.size());
                                if (local.at(op.a) && ref.ordinal < body_sites.size())
                                    text += " (site " + std::to_string(body_sites[ref.ordinal]) + ")";
                            }
                            std::printf("    %s%zu %s\n", j == at ? "> " : "  ", j, text.c_str());
                        }
                    }
            }
            continue;
        }
        for (std::size_t vi = 0; vi < state.variants.size(); ++vi) {
            const auto& sv = state.variants[vi];
            std::size_t combos = 1;
            for (const auto& s : sv.verified) combos = std::max(combos, s.size());
            std::vector<double> phase[4], bar;
            std::uint64_t ops = 0, reused = 0, skipped = 0, evaluations = 0, refused = 0;
            std::vector<std::int64_t> evaluated;   // (the last evaluated binding: --loops prints the counts at it)
            for (std::size_t c = 0; c < combos; ++c) {
                std::vector<std::int64_t> bindings;
                for (const auto& s : sv.verified) {
                    if (s.empty()) { bindings.push_back(0); continue; }
                    auto it = s.begin();
                    std::advance(it, static_cast<std::ptrdiff_t>(std::min(c, s.size() - 1)));
                    bindings.push_back(*it);
                }
                try {
                    stand_in_shapes(*sv.variant, bindings);
                } catch (const std::exception& e) {
                    if (refused++ == 0) std::printf("  (variant %zu: %s)\n", vi + 1, e.what());
                    continue;
                }
                for (int r = 0; r < repeat; ++r) {
                    if (flush) flush_caches();
                    if (idle_ms > 0) std::this_thread::sleep_for(std::chrono::milliseconds(idle_ms));
                    foxburrow::plan::EvaluationResult result;
                    try {
                        result = offsets ? sv.variant->evaluate(bindings, cuda, nullptr, nullptr, false, false, true)
                                         : sv.variant->evaluate(bindings, cuda);
                    } catch (const std::exception& e) {
                        if (refused++ == 0) std::printf("  (variant %zu: %s)\n", vi + 1, e.what());
                        break;
                    }
                    if (!result.applies) {
                        if (refused++ == 0) std::printf("  (variant %zu: %s)\n", vi + 1, result.reason.c_str());
                        break;
                    }
                    ++evaluations;
                    evaluated = bindings;
                    if (offsets) {
                        if (!result.offset_error.empty())
                            std::printf("    offsets: %s\n", result.offset_error.c_str());
                        for (const auto& o : result.offsets)
                            std::printf("    offsets sim %u: plan %.3f ms, %zu rules, region %.1f MiB, peak %.1f MiB, "
                                        "pool %.1f MiB, %llu checked  %s\n",
                                        o.sim, o.plan_ms, o.rules, static_cast<double>(o.region) / 1048576.0,
                                        static_cast<double>(o.peak) / 1048576.0,
                                        static_cast<double>(o.pool) / 1048576.0,
                                        static_cast<unsigned long long>(o.checked), o.layout.c_str());
                        // (E23 step 9: each draft's simulation, and its stage offsets made as a run makes them: the
                        //  region must be the checked plan's for that simulation)
                        for (std::size_t d = 0; d < sv.variant->drafts().size(); ++d) {
                            const auto sim = sv.variant->draft_sim(d);
                            if (!sim) {
                                if (r == 0) ++walk_totals.unnamed;
                                std::printf("    draft %zu: names no simulation\n", d);
                                continue;
                            }
                            const auto started = std::chrono::steady_clock::now();
                            // (a throw making the offsets -- mark_served_loops' logic error among them -- is the
                            //  daemon's `refused`: here a defect, counted and said, the run going on)
                            foxburrow::plan::EvaluationResult made;
                            try {
                                made = sv.variant->offsets_for(bindings, cuda, *sim);
                            } catch (const std::exception& e) {
                                if (r == 0) ++walk_totals.defects;
                                std::printf("    draft %zu sim %u: making the stage offsets threw: %s  CURSOR DEFECT\n",
                                            d, *sim, e.what());
                                continue;
                            }
                            const auto ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - started).count();
                            const auto checked = std::find_if(result.offsets.begin(), result.offsets.end(),
                                                              [&](const auto& o) { return o.sim == *sim; });
                            if (!made.applies || !made.stage_offsets) {
                                if (r == 0) ++walk_totals.no_offsets;
                                std::printf("    draft %zu sim %u: no stage offsets (%s)\n", d, *sim,
                                            made.applies ? "nothing allocated" : made.reason.c_str());
                                continue;
                            }
                            const auto region = made.stage_offsets->plan.region;
                            std::printf("    draft %zu sim %u: stage offsets in %.3f ms, region %.1f MiB (%s the "
                                        "check's), kept %.2f MiB\n", d, *sim, ms,
                                        static_cast<double>(region) / 1048576.0,
                                        checked == result.offsets.end() ? "no plan in"
                                        : checked->region == region     ? "equal to"
                                                                        : "DIFFERENT FROM",
                                        static_cast<double>(made.stage_offsets->host_bytes()) / 1048576.0);
                            if (r > 0) continue;   // (the walk is deterministic: once per binding)
                            const auto w = perfect_walk(sv.variant, made.stage_offsets);
                            ++walk_totals.walks;
                            walk_totals.asked += w.asked;
                            if (w.defect()) ++walk_totals.defects;
                            if (!w.asked) ++walk_totals.empty;
                            std::printf("    draft %zu sim %u: a perfect run walked %llu allocations: matched %llu, to "
                                        "the end %llu, missed %llu, skipped %llu, loops unreached %llu%s%s\n", d, *sim,
                                        static_cast<unsigned long long>(w.asked),
                                        static_cast<unsigned long long>(w.matched),
                                        static_cast<unsigned long long>(w.to_end),
                                        static_cast<unsigned long long>(w.missed),
                                        static_cast<unsigned long long>(w.skipped),
                                        static_cast<unsigned long long>(w.unreached), w.lost ? ", LOST" : "",
                                        w.defect() ? "  CURSOR DEFECT" : "");
                        }
                    }
                    for (int p = 0; p < 4; ++p) phase[p].push_back(result.phase_ms[p]);
                    bar.push_back(result.phase_ms[0] + result.phase_ms[2] + result.phase_ms[3]);
                    ops = result.replay_ops;
                    reused = result.replay_reused;
                    skipped = result.replay_skipped;
                }
            }
            if (loops && !evaluated.empty())
                for (std::size_t l = 0; l < sv.variant->program().loops.size(); ++l) {
                    const auto& loop = sv.variant->program().loops[l];
                    const auto& pool = sv.variant->pool();
                    std::vector<std::int64_t> values(pool.size(), 0);
                    const auto nodes = pool.closure(std::span<const foxburrow::plan::ExprId>(&loop.count, 1));
                    pool.evaluate(evaluated, values, nodes);
                    std::printf("    loop %zu %s: count %lld (traced %lld), head %u %s tail %u, reach %lld, "
                                "bodies %zu\n",
                                l, loop.name.c_str(), static_cast<long long>(values.at(loop.count)),
                                static_cast<long long>(loop.traced_count), loop.head,
                                loop.has_middle ? "middle" : "no middle", loop.tail,
                                static_cast<long long>(sv.variant->loop_reach().at(l)), loop.bodies.size());
                }
            const auto worst = bar.empty() ? 0.0 : *std::max_element(bar.begin(), bar.end());
            std::printf("  variant %zu/%zu: %llu evaluations (%llu refused)  bar p50 %.3f worst %.3f ms  "
                        "[values %.3f uses %.3f replay %.3f plans %.3f]  ops %llu reused %llu skipped %llu  "
                        "(drafts %zu, uses %zu, bodies %zu, pool %zu)\n",
                        vi + 1, state.variants.size(), static_cast<unsigned long long>(evaluations),
                        static_cast<unsigned long long>(refused), median(bar), worst, median(phase[0]),
                        median(phase[1]), median(phase[2]), median(phase[3]),
                        static_cast<unsigned long long>(ops), static_cast<unsigned long long>(reused),
                        static_cast<unsigned long long>(skipped), sv.variant->drafts().size(),
                        sv.variant->program().uses.size(), sv.variant->program().bodies.size(),
                        sv.variant->pool().size());
        }
    }
    if (offsets) {
        // (the cursor walk's tally: a run that walked nothing is said, never read as a pass)
        std::printf("perfect-run walks %llu (allocations %llu), cursor defects %llu, walks with no allocation %llu, "
                    "drafts naming no simulation %llu, drafts with no stage offsets %llu\n",
                    static_cast<unsigned long long>(walk_totals.walks),
                    static_cast<unsigned long long>(walk_totals.asked),
                    static_cast<unsigned long long>(walk_totals.defects),
                    static_cast<unsigned long long>(walk_totals.empty),
                    static_cast<unsigned long long>(walk_totals.unnamed),
                    static_cast<unsigned long long>(walk_totals.no_offsets));
        // (a defect, or nothing walked at all: never read as a pass)
        if (walk_totals.defects || !walk_totals.walks) return 2;
    }
    return 0;
}
