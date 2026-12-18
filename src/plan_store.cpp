#include "foxburrow/plan_store.hpp"

#include "foxburrow/content_digest.hpp"

#include <cublasLt.h>
#include <cuda_runtime.h>
#include <cudnn.h>
#include <spdlog/spdlog.h>

#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <bit>
#include <condition_variable>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <unordered_map>

namespace foxburrow::plan::store {

namespace {

// (4: once-a-stage work, design B17; 6: count classes 4-8, one a settle period that may skip, 16-bit seen sets)
constexpr std::uint32_t kFormat = 8;   // (8: where each guard and loop runs, why each variant was made, two facts a division)

// ---- canonical little-endian fields ----------------------------------------------------------------------------

class Writer {
public:
    void u64(std::uint64_t v) {
        for (int i = 0; i < 8; ++i) out_.push_back(static_cast<char>((v >> (8 * i)) & 0xff));
    }
    void i64(std::int64_t v) { u64(static_cast<std::uint64_t>(v)); }
    void f64(double v) { u64(std::bit_cast<std::uint64_t>(v)); }
    void str(std::string_view s) {
        u64(s.size());
        out_.append(s);
    }
    template <class T, class F>
    void list(const std::vector<T>& v, F&& each) {
        u64(v.size());
        for (const auto& x : v) each(x);
    }
    std::string& bytes() { return out_; }
private:
    std::string out_;
};

class Reader {
public:
    explicit Reader(std::string_view in) : in_(in) {}
    std::uint64_t u64() {
        if (in_.size() - at_ < 8) throw std::runtime_error("plan store: truncated");
        std::uint64_t v = 0;
        for (int i = 0; i < 8; ++i) v |= static_cast<std::uint64_t>(static_cast<unsigned char>(in_[at_ + i])) << (8 * i);
        at_ += 8;
        return v;
    }
    std::int64_t i64() { return static_cast<std::int64_t>(u64()); }
    double f64() { return std::bit_cast<double>(u64()); }
    std::uint32_t u32() {
        const auto v = u64();
        if (v > 0xffffffffu) throw std::runtime_error("plan store: a 32-bit field out of range");
        return static_cast<std::uint32_t>(v);
    }
    std::size_t count() {
        const auto n = u64();
        if (n > in_.size()) throw std::runtime_error("plan store: a count beyond the payload");
        return static_cast<std::size_t>(n);
    }
    std::string str() {
        const auto n = count();
        if (in_.size() - at_ < n) throw std::runtime_error("plan store: truncated string");
        std::string s(in_.substr(at_, n));
        at_ += n;
        return s;
    }
    template <class F>
    void list(F&& each) {
        const auto n = count();
        for (std::size_t i = 0; i < n; ++i) each();
    }
    bool done() const { return at_ == in_.size(); }
private:
    std::string_view in_;
    std::size_t at_ = 0;
};

// ---- plans ---------------------------------------------------------------------------------------------------

bool storable(const StageResourcePlan& p) {
    return p.retained_components.empty() && p.component_transfers.empty() && p.prepared_models.empty();
}

void write_run_when(Writer& w, const RunWhen& when) {
    w.list(when, [&](const std::pair<std::uint32_t, std::int64_t>& need) { w.u64(need.first); w.i64(need.second); });
}
RunWhen read_run_when(Reader& r) {
    RunWhen when;
    r.list([&] {
        const auto node = r.u32();
        when.emplace_back(node, r.i64());
    });
    return when;
}

void write_plan(Writer& w, const StageResourcePlan& p) {
    w.str(p.representation);
    w.str(p.compute_reference);
    w.list(p.compute_floors, [&](const std::string& s) { w.str(s); });
    w.list(p.required_absent_subkinds, [&](const std::string& s) { w.str(s); });
    w.list(p.resident_load_layouts, [&](const ResidentLoadLayoutPlan& l) { w.str(l.name); w.u64(l.layout_hash); w.u64(l.bytes); });
    w.list(p.streaming_layouts, [&](const StreamingLayoutPlan& l) { w.str(l.name); w.u64(l.layout_hash); w.u64(l.entry_bytes); });
    w.list(p.workspace_prewarm, [&](std::size_t b) { w.u64(b); });
    for (std::uint8_t f = 0; f < static_cast<std::uint8_t>(PlanField::count_); ++f)
        w.i64(get_plan_field(p, static_cast<PlanField>(f)));
    w.u64(p.streamed); w.u64(p.stream_when_best); w.u64(p.complete);
    w.f64(p.compute_ms); w.f64(p.compute_operations); w.u64(p.operator_invocations);
    w.f64(p.once_compute_operations); w.u64(p.once_operator_invocations);
}

StageResourcePlan read_plan(Reader& r) {
    StageResourcePlan p;
    p.representation = r.str();
    p.compute_reference = r.str();
    r.list([&] { p.compute_floors.push_back(r.str()); });
    r.list([&] { p.required_absent_subkinds.push_back(r.str()); });
    r.list([&] { ResidentLoadLayoutPlan l; l.name = r.str(); l.layout_hash = r.u64(); l.bytes = r.u64(); p.resident_load_layouts.push_back(l); });
    r.list([&] { StreamingLayoutPlan l; l.name = r.str(); l.layout_hash = r.u64(); l.entry_bytes = r.u64(); p.streaming_layouts.push_back(l); });
    r.list([&] { p.workspace_prewarm.push_back(r.u64()); });
    for (std::uint8_t f = 0; f < static_cast<std::uint8_t>(PlanField::count_); ++f)
        set_plan_field(p, static_cast<PlanField>(f), r.i64());
    p.streamed = r.u64(); p.stream_when_best = r.u64(); p.complete = r.u64();
    p.compute_ms = r.f64(); p.compute_operations = r.f64(); p.operator_invocations = r.u64();
    p.once_compute_operations = r.f64(); p.once_operator_invocations = r.u64();
    return p;
}

// ---- files -----------------------------------------------------------------------------------------------------

// (never destroyed, like writer_state: the detached writer reads them while statics are torn down)
std::mutex& mu = *new std::mutex;
std::filesystem::path& directory = *new std::filesystem::path;   // empty: memory only
std::string& hash = *new std::string;
int lock_fd = -1;

std::string sha256(std::string_view bytes) {
    ContentDigest d;
    d.bytes(bytes.data(), bytes.size());
    return d.finish();
}

std::string key_digest(const std::string& key) { return sha256(key); }

std::string frame(const std::string& payload) {
    Writer w;
    w.bytes() = "FBPL";
    w.u64(kFormat);
    w.u64(payload.size());
    w.bytes() += payload;
    w.bytes() += sha256(payload);
    return std::move(w.bytes());
}

std::optional<std::string> unframe(const std::string& file) {
    if (file.size() < 4 + 16 + 64 || file.compare(0, 4, "FBPL") != 0) return std::nullopt;
    Reader r(std::string_view(file).substr(4, 16));
    if (r.u64() != kFormat) return std::nullopt;
    const auto length = r.u64();
    if (file.size() != 4 + 16 + length + 64) return std::nullopt;
    std::string payload = file.substr(20, length);
    if (sha256(payload) != file.substr(20 + length)) return std::nullopt;
    return payload;
}

std::string compute_build_hash() {
    ContentDigest d;
    d.field("foxburrow-plan-build-v1");
    std::error_code ec;
    d.field(std::filesystem::read_symlink("/proc/self/exe", ec).string());
    std::ifstream maps("/proc/self/maps");
    std::map<std::string, int> files;
    for (std::string line; std::getline(maps, line);) {
        const auto slash = line.find('/');
        if (slash != std::string::npos) files.emplace(line.substr(slash), 0);
    }
    files.emplace(std::filesystem::read_symlink("/proc/self/exe", ec).string(), 0);
    for (const auto& [path, unused] : files) {
        struct stat st{};
        if (::stat(path.c_str(), &st) != 0) continue;
        d.field(path);
        d.integer(static_cast<std::uint64_t>(st.st_size));
        d.integer(static_cast<std::uint64_t>(st.st_mtim.tv_sec));
        d.integer(static_cast<std::uint64_t>(st.st_mtim.tv_nsec));
        d.integer(static_cast<std::uint64_t>(st.st_ino));
    }
    int runtime = 0, driver = 0;
    cudaRuntimeGetVersion(&runtime);
    cudaDriverGetVersion(&driver);
    d.integer(static_cast<std::uint64_t>(runtime));
    d.integer(static_cast<std::uint64_t>(driver));
    d.integer(static_cast<std::uint64_t>(cudnnGetVersion()));
    d.integer(static_cast<std::uint64_t>(cublasLtGetVersion()));
    return d.finish();
}

// The background writer: the latest state per key. (Never destroyed: the detached writer may still be
// waiting on them while static objects are torn down at exit.)
struct WriterState {
    std::mutex mu;
    std::condition_variable cv;
    std::map<std::string, StoredKey> pending;
    bool started = false;
};
WriterState& writer_state() {
    static auto* state = new WriterState;
    return *state;
}

// A variant's encoding, made once: a variant never changes after it is compiled, but its key is saved again
// at every verification it gains (R3's seen values), and re-encoding every variant each time was 230 ms of
// the writer's CPU over 16 SDXL jobs (perf, glucose 12-17). Only the writer thread calls this. An entry
// whose variant is gone is pruned when the cache outgrows twice what it held after the last prune.
const std::string& encoded(const std::shared_ptr<const PlanVariant>& v) {
    // (never destroyed, like writer_state: the detached writer may run while statics are torn down)
    static auto& cache =
        *new std::unordered_map<const PlanVariant*, std::pair<std::weak_ptr<const PlanVariant>, std::string>>;
    static std::size_t prune_at = 64;
    if (const auto it = cache.find(v.get()); it != cache.end() && it->second.first.lock() == v) return it->second.second;
    if (cache.size() >= prune_at) {
        std::erase_if(cache, [](const auto& e) { return e.second.first.expired(); });
        prune_at = std::max<std::size_t>(64, cache.size() * 2);
    }
    auto& slot = cache[v.get()];   // (a freed variant's address reused: replaced here)
    slot = {v, encode_variant(*v)};
    return slot.second;
}

void write_now(const std::string& key, const StoredKey& state) {
    std::filesystem::path dir;
    {
        std::lock_guard lock(mu);
        dir = directory;
    }
    if (dir.empty()) return;
    Writer w;
    w.str(key);
    w.u64(state.exact_only);
    w.str(state.reason);
    std::vector<const StoredVariant*> kept;
    for (const auto& v : state.variants) {
        bool ok = true;
        for (const auto& d : v.variant->drafts()) ok = ok && storable(d.plan);
        if (ok) kept.push_back(&v);
    }
    w.u64(kept.size());
    for (const auto* v : kept) {
        w.str(encoded(v->variant));
        w.list(v->division_seen, [&](std::uint8_t b) { w.u64(b); });
        w.list(v->class_seen, [&](std::uint16_t b) { w.u64(b); });
        w.str(v->created_by);
        w.u64(v->verified.size());
        for (const auto& s : v->verified) {
            w.u64(s.size());
            for (const auto x : s) w.i64(x);
        }
    }
    const auto bytes = frame(w.bytes());
    const auto target = dir / (key_digest(key) + ".tpl");
    const auto temp = dir / (key_digest(key) + ".tpl.tmp");
    {
        std::ofstream out(temp, std::ios::binary | std::ios::trunc);
        out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        if (!out) {
            spdlog::warn("[plan-store] writing {} failed", temp.string());
            return;
        }
    }
    std::error_code ec;
    std::filesystem::rename(temp, target, ec);
    if (ec) spdlog::warn("[plan-store] renaming {} failed: {}", temp.string(), ec.message());
}

void writer() {
    auto& w = writer_state();
    for (;;) {
        std::pair<std::string, StoredKey> job;
        {
            std::unique_lock lock(w.mu);
            w.cv.wait(lock, [&] { return !w.pending.empty(); });
            auto it = w.pending.begin();
            job = {it->first, std::move(it->second)};
            w.pending.erase(it);
        }
        try {
            write_now(job.first, job.second);
        } catch (const std::exception& e) {
            spdlog::warn("[plan-store] saving a template failed: {}", e.what());
        }
    }
}

}  // namespace

// ---- variants ----------------------------------------------------------------------------------------------------

std::string encode_variant(const PlanVariant& v) {
    Writer w;
    const auto& pool = v.pool();
    w.list(pool.symbols(), [&](const SymbolInfo& s) { w.str(s.name); w.i64(s.lo); w.i64(s.hi); w.i64(s.modulus); w.i64(s.residue); });
    w.list(pool.atoms(), [&](const AtomRef& a) { w.u64(static_cast<std::uint64_t>(a.kind)); w.u64(a.body); w.u64(a.index); });
    w.list(pool.raw_nodes(), [&](const ExprPool::Node& n) {
        w.u64(static_cast<std::uint64_t>(n.op)); w.u64(n.has_atom); w.u64(n.first); w.u64(n.count); w.i64(n.k);
    });
    w.list(pool.raw_args(), [&](ExprId a) { w.u64(a); });
    const auto& p = v.program();
    w.list(p.bodies, [&](const std::vector<ProgramOp>& body) {
        w.list(body, [&](const ProgramOp& op) { w.u64(static_cast<std::uint64_t>(op.kind)); w.u64(op.a); });
    });
    w.list(p.sites, [&](const ProgramSite& s) { w.u64(s.bytes); w.u64(s.sim); w.u64(s.use); w.u64(s.workspace); });
    w.list(p.refs, [&](const ProgramRef& r) {
        w.u64(r.shared);
        w.u64(r.ordinal);
        w.list(r.levels, [&](const LevelRef& l) { w.u64(static_cast<std::uint64_t>(l.kind)); w.i64(l.k); w.i64(l.k2); w.u64(l.loop); });
    });
    w.list(p.loops, [&](const ProgramLoop& l) {
        w.u64(l.count); w.i64(l.traced_count); w.u64(l.head); w.u64(l.tail); w.u64(l.has_middle);
        w.i64(l.count_lo); w.i64(l.count_hi); w.str(l.name);
        w.list(l.bodies, [&](std::uint32_t b) { w.u64(b); });
        w.list(l.kept, [&](bool k) { w.u64(k); });
        write_run_when(w, l.runs_when);
    });
    w.list(p.uses, [&](const ProgramUse& u) {
        w.str(u.kind);
        w.list(u.geometry, [&](ExprId e) { w.u64(e); });
        w.list(u.flags, [&](std::int64_t f) { w.i64(f); });
        w.list(u.drafts, [&](std::uint32_t k) { w.u64(k); });
        w.u64(u.workspace_count);
        w.i64(u.choice);
        w.u64(u.once);
    });
    w.list(p.trace_use_site, [&](std::uint32_t s) { w.u64(s); });
    w.list(p.sims, [&](const TraceBody& b) { w.u64(b.serial); w.u64(b.alignment); w.u64(b.capture); });
    w.list(v.guards(), [&](const Guard& g) { w.u64(g.lhs); w.u64(g.rhs); w.u64(static_cast<std::uint64_t>(g.rel)); });
    w.list(v.guards(), [&](const Guard& g) { w.str(v.guard_where(static_cast<std::size_t>(&g - v.guards().data()))); });
    w.list(v.guard_scope_, [&](const std::vector<RunWhen>& alternatives) {
        w.list(alternatives, [&](const RunWhen& when) { write_run_when(w, when); });
    });
    w.list(v.drafts(), [&](const PlanDraft& d) {
        write_plan(w, d.plan);
        w.list(d.fields, [&](const std::pair<PlanField, ExprId>& f) { w.u64(static_cast<std::uint64_t>(f.first)); w.u64(f.second); });
        w.u64(d.traced_use_invocations);
        w.f64(d.traced_use_compute);
        w.u64(d.traced_once_use_invocations);
        w.f64(d.traced_once_use_compute);
    });
    w.list(v.division_nodes(), [&](ExprId e) { w.u64(e); });
    w.u64(v.traced_nonzero_allocations());
    return std::move(w.bytes());
}

std::shared_ptr<PlanVariant> decode_variant(const std::string& bytes) {
    Reader r(bytes);
    auto v = std::make_shared<PlanVariant>();
    std::vector<SymbolInfo> symbols;
    r.list([&] { SymbolInfo s; s.name = r.str(); s.lo = r.i64(); s.hi = r.i64(); s.modulus = r.i64(); s.residue = r.i64(); symbols.push_back(s); });
    std::vector<AtomRef> atoms;
    r.list([&] {
        AtomRef a{};
        const auto kind = r.u64();
        if (kind > static_cast<std::uint64_t>(AtomKind::Funding)) throw std::runtime_error("plan store: atom kind");
        a.kind = static_cast<AtomKind>(kind); a.body = r.u32(); a.index = r.u32();
        atoms.push_back(a);
    });
    std::vector<ExprPool::Node> nodes;
    r.list([&] {
        ExprPool::Node n{};
        const auto op = r.u64();
        if (op > static_cast<std::uint64_t>(ExprOp::Atom)) throw std::runtime_error("plan store: node op");
        n.op = static_cast<ExprOp>(op); n.has_atom = r.u64(); n.first = r.u32(); n.count = r.u32(); n.k = r.i64();
        nodes.push_back(n);
    });
    std::vector<ExprId> args;
    r.list([&] { args.push_back(r.u32()); });
    v->pool_.restore(std::move(symbols), std::move(atoms), std::move(nodes), std::move(args));
    const auto node_count = v->pool_.size();
    const auto expr = [&] {
        const auto e = r.u32();
        if (e >= node_count) throw std::runtime_error("plan store: an expression beyond the pool");
        return e;
    };
    auto& p = v->program_;
    r.list([&] {
        std::vector<ProgramOp> body;
        r.list([&] {
            const auto kind = r.u64();
            if (kind > static_cast<std::uint64_t>(ProgramOp::Kind::Use)) throw std::runtime_error("plan store: op kind");
            body.push_back({static_cast<ProgramOp::Kind>(kind), r.u32()});
        });
        p.bodies.push_back(std::move(body));
    });
    r.list([&] { ProgramSite s; s.bytes = r.u32(); s.sim = r.u32(); s.use = r.u32(); s.workspace = r.u32(); p.sites.push_back(s); });
    r.list([&] {
        ProgramRef ref;
        ref.shared = r.u32();
        ref.ordinal = r.u32();
        r.list([&] {
            LevelRef l;
            const auto kind = r.u64();
            if (kind > static_cast<std::uint64_t>(LevelRef::Kind::RangeDesc)) throw std::runtime_error("plan store: level kind");
            l.kind = static_cast<LevelRef::Kind>(kind); l.k = r.i64(); l.k2 = r.i64(); l.loop = r.u32();
            ref.levels.push_back(l);
        });
        p.refs.push_back(std::move(ref));
    });
    r.list([&] {
        ProgramLoop l;
        l.count = expr(); l.traced_count = r.i64(); l.head = r.u32(); l.tail = r.u32(); l.has_middle = r.u64();
        l.count_lo = r.i64(); l.count_hi = r.i64(); l.name = r.str();
        r.list([&] { l.bodies.push_back(r.u32()); });
        r.list([&] { l.kept.push_back(r.u64() != 0); });
        l.runs_when = read_run_when(r);
        p.loops.push_back(std::move(l));
    });
    r.list([&] {
        ProgramUse u;
        u.kind = r.str();
        r.list([&] { u.geometry.push_back(expr()); });
        r.list([&] { u.flags.push_back(r.i64()); });
        r.list([&] { u.drafts.push_back(r.u32()); });
        u.workspace_count = r.u32();
        u.choice = r.i64();
        u.once = r.u64() != 0;
        p.uses.push_back(std::move(u));
    });
    r.list([&] { p.trace_use_site.push_back(r.u32()); });
    r.list([&] { TraceBody b; b.serial = r.u64(); b.alignment = r.u64(); b.capture = r.u64(); p.sims.push_back(b); });
    r.list([&] {
        Guard g;
        g.lhs = expr(); g.rhs = expr();
        const auto rel = r.u64();
        if (rel > static_cast<std::uint64_t>(Relation::GE)) throw std::runtime_error("plan store: relation");
        g.rel = static_cast<Relation>(rel);
        v->guards_.push_back(g);
    });
    r.list([&] { v->guard_where_.push_back(r.str()); });
    if (v->guard_where_.size() != v->guards_.size()) throw std::runtime_error("plan store: guard locations");
    r.list([&] {
        std::vector<RunWhen> alternatives;
        r.list([&] { alternatives.push_back(read_run_when(r)); });
        v->guard_scope_.push_back(std::move(alternatives));
    });
    if (v->guard_scope_.size() != v->guards_.size()) throw std::runtime_error("plan store: guard scopes");
    r.list([&] {
        PlanDraft d;
        d.plan = read_plan(r);
        r.list([&] {
            const auto f = r.u64();
            if (f >= static_cast<std::uint64_t>(PlanField::count_)) throw std::runtime_error("plan store: field");
            d.fields.emplace_back(static_cast<PlanField>(f), expr());
        });
        d.traced_use_invocations = r.u64();
        d.traced_use_compute = r.f64();
        d.traced_once_use_invocations = r.u64();
        d.traced_once_use_compute = r.f64();
        v->drafts_.push_back(std::move(d));
    });
    r.list([&] { v->divisions_.push_back(expr()); });
    v->traced_nonzero_ = r.u64();
    if (!r.done()) throw std::runtime_error("plan store: trailing bytes");
    // (every index into the program checked once, so a corrupt file cannot index out of range at evaluation)
    const auto check = [](bool ok) { if (!ok) throw std::runtime_error("plan store: an index out of range"); };
    for (const auto& body : p.bodies)
        for (const auto& op : body) {
            switch (op.kind) {
                case ProgramOp::Kind::Alloc: check(op.a < p.sites.size()); break;
                case ProgramOp::Kind::Free: case ProgramOp::Kind::FreeRange: check(op.a < p.refs.size()); break;
                case ProgramOp::Kind::Loop: check(op.a < p.loops.size()); break;
                case ProgramOp::Kind::Use: check(op.a < p.uses.size()); break;
            }
        }
    for (const auto& s : p.sites) {
        check(s.sim < p.sims.size());
        check(s.use == kNoIndex ? s.bytes < node_count && s.bytes != kNoExpr : s.use < p.uses.size());
    }
    for (const auto& l : p.loops) for (const auto b : l.bodies) check(b < p.bodies.size());
    for (const auto s : p.trace_use_site) check(s == kNoIndex || s < p.uses.size());
    // (a use's drafts ascending and distinct, as compiled: the plans phase adds a use once to each)
    for (const auto& u : p.uses)
        for (std::size_t i = 0; i < u.drafts.size(); ++i)
            check(u.drafts[i] < v->drafts_.size() && (i == 0 || u.drafts[i - 1] < u.drafts[i]));
    check(!p.bodies.empty());
    // The structure the replay walks without further checks.
    for (const auto& b : p.sims) check(b.alignment > 0);
    for (const auto& site : p.sites)
        if (site.use != kNoIndex) check(site.workspace < p.uses[site.use].workspace_count);
    for (const auto& ref : p.refs) {
        check(ref.shared <= ref.levels.size());
        for (std::size_t i = 0; i < ref.levels.size(); ++i) {
            const auto kind = ref.levels[i].kind;
            if (i < ref.shared)
                check(kind == LevelRef::Kind::Same || (kind == LevelRef::Kind::Rel && i + 1 == ref.shared));
            else
                check(kind != LevelRef::Kind::Same && kind != LevelRef::Kind::Rel);
        }
    }
    for (const auto& body : p.bodies)
        for (const auto& op : body) {
            if (op.kind != ProgramOp::Kind::FreeRange) continue;
            const auto& levels = p.refs[op.a].levels;
            check(std::any_of(levels.begin(), levels.end(), [](const LevelRef& l) {
                return l.kind == LevelRef::Kind::RangeAsc || l.kind == LevelRef::Kind::RangeDesc;
            }));
        }
    const auto check_run_when = [&](const RunWhen& when) {
        for (const auto& [node, least] : when) check(node < p.loops.size() && least >= 1);
    };
    for (const auto& alternatives : v->guard_scope_) {
        for (const auto& when : alternatives) {
            check(!when.empty());   // (an alternative that asks nothing is "always": no alternatives at all)
            check_run_when(when);
        }
    }
    for (const auto& l : p.loops) {
        check_run_when(l.runs_when);
        check(l.count < node_count);
        check(l.bodies.size() == l.head + (l.has_middle ? 1u + l.tail : 0u));
        check(l.count_lo <= l.count_hi && l.count_lo <= l.traced_count && l.traced_count <= l.count_hi);
        if (l.has_middle) {
            std::size_t allocs = 0;
            for (const auto& op : p.bodies[l.bodies[l.head]]) allocs += op.kind == ProgramOp::Kind::Alloc ? 1 : 0;
            check(l.kept.size() == allocs);
        }
    }
    // (no body reaches itself through its loops: the replay would recurse without end)
    std::vector<std::uint8_t> state(p.bodies.size(), 0);   // 0 unvisited, 1 on the path, 2 done
    const std::function<void(std::uint32_t)> visit = [&](std::uint32_t b) {
        check(state[b] != 1);
        if (state[b] == 2) return;
        state[b] = 1;
        for (const auto& op : p.bodies[b])
            if (op.kind == ProgramOp::Kind::Loop)
                for (const auto inner : p.loops[op.a].bodies) visit(inner);
        state[b] = 2;
    };
    visit(0);
    for (const auto d : v->divisions_) {
        const auto& node = v->pool_.node(d);
        check((node.op == ExprOp::FloorDiv || node.op == ExprOp::Mod) && v->pool_.operands(d).size() == 2);
    }
    v->index();
    return v;
}

// ---- configuration, load and save ----------------------------------------------------------------------------------

void configure(const std::filesystem::path& cache_directory) {
    std::lock_guard lock(mu);
    hash = compute_build_hash();
    if (cache_directory.empty()) return;
    const auto root = cache_directory / "plans";
    const auto dir = root / hash;
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec) {
        spdlog::warn("[plan-store] cannot create {}: {}; templates are kept in memory only", dir.string(), ec.message());
        return;
    }
    lock_fd = ::open((dir / "lock").c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
    if (lock_fd < 0 || ::flock(lock_fd, LOCK_SH) != 0) {
        spdlog::warn("[plan-store] cannot lock {}; templates are kept in memory only", dir.string());
        if (lock_fd >= 0) ::close(lock_fd);
        lock_fd = -1;
        return;
    }
    // Every other build's directory whose lock can be taken (no process holds it) is removed.
    for (const auto& other : std::filesystem::directory_iterator(root, ec)) {
        std::error_code type;
        if (!other.is_directory(type) || other.path() == dir) continue;
        const int fd = ::open((other.path() / "lock").c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
        if (fd < 0) continue;
        if (::flock(fd, LOCK_EX | LOCK_NB) == 0) {
            std::error_code rm;
            std::filesystem::remove_all(other.path(), rm);
            spdlog::info("[plan-store] removed the templates of another build: {}", other.path().string());
        }
        ::close(fd);
    }
    directory = dir;
    spdlog::info("[plan-store] templates kept in {}", dir.string());
}

const std::string& build_hash() {
    std::lock_guard lock(mu);
    if (hash.empty()) hash = compute_build_hash();
    return hash;
}

std::optional<StoredKey> load(const std::string& key) {
    std::filesystem::path dir;
    {
        std::lock_guard lock(mu);
        dir = directory;
    }
    if (dir.empty()) return std::nullopt;
    const auto path = dir / (key_digest(key) + ".tpl");
    std::error_code missing;
    if (!std::filesystem::exists(path, missing)) return std::nullopt;   // (an error here reads as no file, as the open did)
    try {
        auto [stored_key, state] = read_file(path);
        if (stored_key != key) throw std::runtime_error("another key with the same digest");
        return std::move(state);
    } catch (const std::exception& e) {
        spdlog::warn("[plan-store] {} ignored ({}): it will be rewritten", path.string(), e.what());
        return std::nullopt;
    }
}

std::pair<std::string, StoredKey> read_file(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot be read");
    std::stringstream buffer;
    buffer << in.rdbuf();
    const auto payload = unframe(buffer.str());
    if (!payload) throw std::runtime_error("bad header, length or checksum");
    Reader r(*payload);
    auto key = r.str();
    StoredKey state;
    state.exact_only = r.u64();
    state.reason = r.str();
    r.list([&] {
        StoredVariant v;
        v.variant = decode_variant(r.str());
        r.list([&] { v.division_seen.push_back(static_cast<std::uint8_t>(r.u64())); });
        r.list([&] { v.class_seen.push_back(static_cast<std::uint16_t>(r.u64())); });
        v.created_by = r.str();
        r.list([&] {
            std::set<std::int64_t> s;
            r.list([&] { s.insert(r.i64()); });
            v.verified.push_back(std::move(s));
        });
        // (four classes a node: a bit past them is no state this build wrote)
        if (std::any_of(v.division_seen.begin(), v.division_seen.end(), [](std::uint8_t b) { return b > 15; }))
            throw std::runtime_error("verification state holds a division class that does not exist");
        if (v.division_seen.size() != v.variant->division_nodes().size() ||
            v.class_seen.size() != v.variant->program().loops.size() ||
            v.verified.size() != v.variant->pool().symbols().size())
            throw std::runtime_error("verification state does not fit its variant");
        state.variants.push_back(std::move(v));
    });
    if (!r.done()) throw std::runtime_error("trailing bytes");
    return {std::move(key), std::move(state)};
}

void save(const std::string& key, StoredKey state) {
    {
        std::lock_guard lock(mu);
        if (directory.empty()) return;
    }
    auto& w = writer_state();
    std::lock_guard lock(w.mu);
    w.pending.insert_or_assign(key, std::move(state));
    if (!w.started) {
        w.started = true;
        std::thread(writer).detach();
    }
    w.cv.notify_one();
}

}  // namespace foxburrow::plan::store
