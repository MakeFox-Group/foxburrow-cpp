#include "foxburrow/plan_expr.hpp"

#include <optional>

#include <algorithm>
#include <bit>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>

namespace foxburrow::plan {

__extension__ typedef __int128 i128;   // (as cpu_meter.cpp: ISO C++ has no 128-bit integer)

namespace {

constexpr std::int64_t kMax = std::numeric_limits<std::int64_t>::max();
constexpr std::int64_t kMin = std::numeric_limits<std::int64_t>::min();

std::int64_t saturate(i128 v) {
    if (v > kMax) return kMax;
    if (v < kMin) return kMin;
    return static_cast<std::int64_t>(v);
}

std::int64_t gcd0(std::int64_t a, std::int64_t b) {
    // gcd where 0 means "exact" (no modulus): gcd0(0, m) = m.
    return std::gcd(a < 0 ? -a : a, b < 0 ? -b : b);
}

}  // namespace

std::int64_t checked_add(std::int64_t a, std::int64_t b) {
    std::int64_t r;
    if (__builtin_add_overflow(a, b, &r)) throw std::overflow_error("plan expression: addition overflows int64");
    return r;
}

std::int64_t checked_mul(std::int64_t a, std::int64_t b) {
    std::int64_t r;
    if (__builtin_mul_overflow(a, b, &r)) throw std::overflow_error("plan expression: product overflows int64");
    return r;
}

std::int64_t floor_div(std::int64_t a, std::int64_t b) {
    if (b <= 0) throw std::domain_error("plan expression: division by a non-positive value");
    // (a power of two -- every alignment, most tile and head sizes -- is an arithmetic shift, which floors for
    //  negative values too: the 64-bit divide was 8% of a template replay's time, glucose 12-17)
    if ((b & (b - 1)) == 0) return a >> std::countr_zero(static_cast<std::uint64_t>(b));
    const std::int64_t q = a / b;
    return (a % b != 0 && a < 0) ? q - 1 : q;
}

std::int64_t floor_mod(std::int64_t a, std::int64_t b) {
    if (b <= 0) throw std::domain_error("plan expression: modulo by a non-positive value");
    if ((b & (b - 1)) == 0) return a & (b - 1);   // (two's complement: the non-negative residue)
    const std::int64_t r = a % b;
    return r < 0 ? r + b : r;
}

const char* relation_name(Relation rel) noexcept {
    switch (rel) {
        case Relation::EQ: return "==";
        case Relation::NE: return "!=";
        case Relation::LT: return "<";
        case Relation::LE: return "<=";
        case Relation::GT: return ">";
        case Relation::GE: return ">=";
    }
    return "?";
}

std::size_t ExprPool::KeyHash::operator()(const Key& key) const noexcept {
    std::uint64_t h = 0xcbf29ce484222325ULL ^ static_cast<std::uint64_t>(key.op);
    h = (h ^ static_cast<std::uint64_t>(key.k)) * 0x100000001b3ULL;
    for (const auto id : key.operands) h = (h ^ id) * 0x100000001b3ULL;
    return static_cast<std::size_t>(h);
}

ExprPool::ExprPool() {
    // Node 0 is the "no expression" sentinel; it is never interned or referenced as an operand.
    nodes_.push_back(Node{ExprOp::Const, false, 0, 0, 0});
}

ExprId ExprPool::intern(ExprOp op, std::int64_t k, std::vector<ExprId> operands) {
    Key key{op, k, std::move(operands)};
    if (const auto it = interned_.find(key); it != interned_.end()) return it->second;
    if (nodes_.size() >= std::numeric_limits<ExprId>::max()) throw std::length_error("plan expression pool is full");
    Node node{op, op == ExprOp::Atom, static_cast<std::uint32_t>(args_.size()),
              static_cast<std::uint32_t>(key.operands.size()), k};
    for (const auto id : key.operands) {
        if (id == kNoExpr || id >= nodes_.size()) throw std::logic_error("plan expression: bad operand");
        node.has_atom = node.has_atom || nodes_[id].has_atom;
        args_.push_back(id);
    }
    const auto id = static_cast<ExprId>(nodes_.size());
    nodes_.push_back(node);
    interned_.emplace(std::move(key), id);
    return id;
}

std::span<const ExprId> ExprPool::operands(ExprId id) const {
    const auto& n = nodes_.at(id);
    return {args_.data() + n.first, n.count};
}

std::int64_t ExprPool::const_value(ExprId id) const {
    const auto& n = nodes_.at(id);
    if (n.op != ExprOp::Const || id == kNoExpr) throw std::logic_error("plan expression: not a constant");
    return n.k;
}

std::int64_t ExprPool::constant_term(ExprId id) const {
    const auto& n = nodes_.at(id);
    if (n.op == ExprOp::Const) return n.k;
    if (n.op != ExprOp::Add) return 0;
    std::int64_t term = 0;
    for (const auto operand : operands(id))
        if (nodes_.at(operand).op == ExprOp::Const) term += nodes_.at(operand).k;
    return term;
}

ExprId ExprPool::constant(std::int64_t value) { return intern(ExprOp::Const, value, {}); }

std::uint32_t ExprPool::add_symbol(SymbolInfo info) {
    if (info.lo < 2) throw std::invalid_argument("plan symbol " + info.name + ": lower bound below 2 (S3)");
    if (info.hi < info.lo) throw std::invalid_argument("plan symbol " + info.name + ": empty range");
    if (info.modulus < 1) throw std::invalid_argument("plan symbol " + info.name + ": modulus below 1");
    info.residue = floor_mod(info.residue, info.modulus);
    symbols_.push_back(std::move(info));
    return static_cast<std::uint32_t>(symbols_.size() - 1);
}

ExprId ExprPool::symbol(std::uint32_t index) {
    if (index >= symbols_.size()) throw std::out_of_range("plan expression: unknown symbol");
    return intern(ExprOp::Symbol, index, {});
}

std::size_t ExprPool::AtomHash::operator()(const AtomRef& ref) const noexcept {
    std::uint64_t h = 0xcbf29ce484222325ULL ^ static_cast<std::uint64_t>(ref.kind);
    h = (h ^ ref.body) * 0x100000001b3ULL;
    h = (h ^ ref.index) * 0x100000001b3ULL;
    return static_cast<std::size_t>(h);
}

ExprId ExprPool::atom(AtomRef ref) {
    // (the atom appended before it is indexed: an index never names an atom that is not there)
    if (const auto found = atom_index_.find(ref); found != atom_index_.end())
        return intern(ExprOp::Atom, static_cast<std::int64_t>(found->second), {});
    const auto index = static_cast<std::uint32_t>(atoms_.size());
    atoms_.push_back(ref);
    atom_index_.emplace(ref, index);
    return intern(ExprOp::Atom, static_cast<std::int64_t>(index), {});
}

std::pair<std::int64_t, ExprId> ExprPool::split_coefficient(ExprId id) {
    const auto n = nodes_.at(id);   // (a copy: interning below may grow nodes_)
    if (n.op == ExprOp::Const) return {n.k, kNoExpr};
    if (n.op == ExprOp::Mul && n.count >= 2 && nodes_[args_[n.first]].op == ExprOp::Const) {
        const auto c = nodes_[args_[n.first]].k;
        if (n.count == 2) return {c, args_[n.first + 1]};
        // The rest is itself a normalised product (sorted, no constant): interned, so 3xy and 2xy combine
        // whatever was built before.
        std::vector<ExprId> rest(args_.begin() + n.first + 1, args_.begin() + n.first + n.count);
        return {c, intern(ExprOp::Mul, 0, std::move(rest))};
    }
    return {1, id};
}

ExprId ExprPool::build_add(std::vector<ExprId> terms) {
    // Flatten nested sums.
    std::vector<ExprId> flat;
    for (std::size_t i = 0; i < terms.size(); ++i) {
        const auto& n = nodes_.at(terms[i]);
        if (n.op == ExprOp::Add) for (const auto id : operands(terms[i])) flat.push_back(id);
        else flat.push_back(terms[i]);
    }
    // Combine like terms: coefficient per non-constant part, one constant.
    std::map<ExprId, std::int64_t> coefficients;
    std::int64_t constant_term = 0;
    for (const auto id : flat) {
        auto [c, rest] = split_coefficient(id);
        if (rest == kNoExpr) constant_term = checked_add(constant_term, c);
        else coefficients[rest] = checked_add(coefficients[rest], c);
    }
    std::vector<ExprId> out;
    for (const auto& [rest, c] : coefficients) {
        if (c == 0) continue;
        out.push_back(c == 1 ? rest : build_mul({constant(c), rest}));
    }
    if (constant_term != 0 || out.empty()) out.push_back(constant(constant_term));
    if (out.size() == 1) return out.front();
    std::sort(out.begin(), out.end());
    return intern(ExprOp::Add, 0, std::move(out));
}

ExprId ExprPool::build_mul(std::vector<ExprId> factors) {
    std::vector<ExprId> flat;
    for (const auto id : factors) {
        const auto& n = nodes_.at(id);
        if (n.op == ExprOp::Mul) for (const auto f : operands(id)) flat.push_back(f);
        else flat.push_back(id);
    }
    std::int64_t c = 1;
    std::vector<ExprId> rest;
    for (const auto id : flat) {
        if (nodes_[id].op == ExprOp::Const) c = checked_mul(c, nodes_[id].k);
        else rest.push_back(id);
    }
    if (c == 0 || rest.empty()) return constant(c);
    std::sort(rest.begin(), rest.end());
    if (c == 1 && rest.size() == 1) return rest.front();
    // A constant times one sum is distributed (c x (a + b) = c x a + c x b), so a difference of sums combines
    // its like terms: a strip's rows, (k + 1) x E + 1 - (k x E - 1), are one formula whatever k (without it,
    // 1 + 6F - (-1 + 4F) and 1 + 4F - (-1 + 2F) stayed two formulas of one value, and the MOSS VAE's strip
    // loops never compiled, 12-17). A product of a sum with symbols is left as it is (no expansion).
    if (rest.size() == 1 && nodes_[rest.front()].op == ExprOp::Add) {
        // (copied first: building interns nodes, which may move the pool's operand storage)
        const auto sum = operands(rest.front());
        const std::vector<ExprId> addends(sum.begin(), sum.end());
        std::vector<ExprId> terms;
        for (const auto term : addends) terms.push_back(build_mul({constant(c), term}));
        return build_add(std::move(terms));
    }
    std::vector<ExprId> out;
    if (c != 1) out.push_back(constant(c));
    out.insert(out.end(), rest.begin(), rest.end());
    return intern(ExprOp::Mul, 0, std::move(out));
}

ExprId ExprPool::add(ExprId a, ExprId b) { return build_add({a, b}); }
ExprId ExprPool::sub(ExprId a, ExprId b) { return build_add({a, build_mul({constant(-1), b})}); }
ExprId ExprPool::mul(ExprId a, ExprId b) { return build_mul({a, b}); }

// `a` as d x q + k with q an expression and k a constant, when every non-constant term's coefficient is a
// multiple of d (then floor(a / d) = q + floor(k / d) and a mod d = k mod d for every integer value of q):
// the strips and halves of a loop's passes, k x 2X - 1 halved, come out as one formula per pass shape.
std::optional<std::pair<ExprId, std::int64_t>> ExprPool::divide_terms(ExprId a, std::int64_t d) {
    const auto& n = nodes_.at(a);
    const std::vector<ExprId> terms = n.op == ExprOp::Add ? std::vector<ExprId>(operands(a).begin(), operands(a).end())
                                                          : std::vector<ExprId>{a};
    std::vector<ExprId> quotient;
    std::int64_t k = 0;
    for (const auto id : terms) {
        const auto [c, rest] = split_coefficient(id);
        if (rest == kNoExpr) { k = checked_add(k, c); continue; }
        if (c % d != 0) return std::nullopt;
        quotient.push_back(build_mul({constant(c / d), rest}));
    }
    if (quotient.empty()) return std::nullopt;   // (a constant: folded by the callers)
    return std::pair{build_add(std::move(quotient)), k};
}

ExprId ExprPool::floordiv(ExprId a, ExprId b) {
    if (is_const(b)) {
        const auto d = const_value(b);
        if (d <= 0) throw std::domain_error("plan expression: division by a non-positive constant");
        if (d == 1) return a;
        if (is_const(a)) return constant(floor_div(const_value(a), d));
        if (const auto split = divide_terms(a, d)) return add(split->first, constant(floor_div(split->second, d)));
    }
    return intern(ExprOp::FloorDiv, 0, {a, b});
}

ExprId ExprPool::ceildiv(ExprId a, ExprId b) { return floordiv(add(a, sub(b, constant(1))), b); }

ExprId ExprPool::mod(ExprId a, ExprId b) {
    if (is_const(b)) {
        const auto d = const_value(b);
        if (d <= 0) throw std::domain_error("plan expression: modulo by a non-positive constant");
        if (d == 1) return constant(0);
        if (is_const(a)) return constant(floor_mod(const_value(a), d));
        if (const auto split = divide_terms(a, d)) return constant(floor_mod(split->second, d));
    }
    return intern(ExprOp::Mod, 0, {a, b});
}

ExprId ExprPool::align_up(ExprId a, std::int64_t to) {
    if (to <= 0) throw std::domain_error("plan expression: alignment must be positive");
    if (to == 1) return a;
    return mul(ceildiv(a, constant(to)), constant(to));
}

// (min and max fold when the operands' ranges decide them: every evaluation's bindings lie inside the symbols'
// bounds, check_bindings, so an operand whose whole range lies at or below the other's is the min at every binding
// -- arange's max(0, end - start) of a positive length is the length itself, never a node a comparison cannot
// see through: E60's audit. Equal one-value ranges fold to the first operand, the same value. A fold may give a
// constant -- min(x, 1) is 1, a symbol being at least 2 (S3) -- and the Dim that holds it is then a plain number.)
ExprId ExprPool::min(ExprId a, ExprId b) {
    if (a == b) return a;
    if (is_const(a) && is_const(b)) return constant(std::min(const_value(a), const_value(b)));
    const auto ra = range(a), rb = range(b);
    if (ra.hi <= rb.lo) return a;
    if (rb.hi <= ra.lo) return b;
    return intern(ExprOp::Min, 0, {std::min(a, b), std::max(a, b)});
}

ExprId ExprPool::max(ExprId a, ExprId b) {
    if (a == b) return a;
    if (is_const(a) && is_const(b)) return constant(std::max(const_value(a), const_value(b)));
    const auto ra = range(a), rb = range(b);
    if (ra.hi <= rb.lo) return b;
    if (rb.hi <= ra.lo) return a;
    return intern(ExprOp::Max, 0, {std::min(a, b), std::max(a, b)});
}

std::string ExprPool::check_bindings(std::span<const std::int64_t> v) const {
    if (v.size() != symbols_.size())
        return "expected " + std::to_string(symbols_.size()) + " symbol values, got " + std::to_string(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) {
        const auto& s = symbols_[i];
        if (v[i] < s.lo || v[i] > s.hi)
            return s.name + " = " + std::to_string(v[i]) + " is outside [" + std::to_string(s.lo) + ", " +
                   std::to_string(s.hi) + "]";
        if (floor_mod(v[i], s.modulus) != s.residue)
            return s.name + " = " + std::to_string(v[i]) + " is not " + std::to_string(s.residue) + " mod " +
                   std::to_string(s.modulus);
    }
    return {};
}

namespace {

std::int64_t eval_node(const ExprPool::Node& n, const ExprId* args, const std::vector<std::int64_t>& values,
                       std::span<const std::int64_t> symbols, std::span<const std::int64_t> atoms) {
    switch (n.op) {
        case ExprOp::Const: return n.k;
        case ExprOp::Symbol: return symbols[static_cast<std::size_t>(n.k)];
        case ExprOp::Atom: return atoms[static_cast<std::size_t>(n.k)];
        case ExprOp::Add: {
            std::int64_t r = 0;
            for (std::uint32_t i = 0; i < n.count; ++i) r = checked_add(r, values[args[i]]);
            return r;
        }
        case ExprOp::Mul: {
            std::int64_t r = 1;
            for (std::uint32_t i = 0; i < n.count; ++i) r = checked_mul(r, values[args[i]]);
            return r;
        }
        case ExprOp::FloorDiv: return floor_div(values[args[0]], values[args[1]]);
        case ExprOp::Mod: return floor_mod(values[args[0]], values[args[1]]);
        case ExprOp::Min: return std::min(values[args[0]], values[args[1]]);
        case ExprOp::Max: return std::max(values[args[0]], values[args[1]]);
    }
    throw std::logic_error("plan expression: unknown node");
}

}  // namespace

void ExprPool::evaluate(std::span<const std::int64_t> symbol_values, std::vector<std::int64_t>& values,
                        std::span<const ExprId> nodes) const {
    if (values.size() != nodes_.size()) throw std::logic_error("plan evaluation: values not sized");
    if (symbol_values.size() != symbols_.size()) throw std::invalid_argument("plan evaluation: symbol count mismatch");
    for (const auto i : nodes) {
        const auto& n = nodes_[i];   // (a closure's ids: within the pool)
        if (n.has_atom) continue;
        values[i] = eval_node(n, args_.data() + n.first, values, symbol_values, {});
    }
}

void ExprPool::evaluate(std::span<const std::int64_t> symbol_values, std::vector<std::int64_t>& values,
                        std::span<const ExprId> nodes, std::vector<FailedNode>& failed) const {
    if (values.size() != nodes_.size()) throw std::logic_error("plan evaluation: values not sized");
    if (symbol_values.size() != symbols_.size()) throw std::invalid_argument("plan evaluation: symbol count mismatch");
    for (const auto i : nodes) {
        const auto& n = nodes_[i];   // (a closure's ids: within the pool)
        if (n.has_atom) continue;
        try {
            values[i] = eval_node(n, args_.data() + n.first, values, symbol_values, {});
        } catch (const std::domain_error& e) {
            values[i] = 0;
            failed.push_back({i, e.what()});
        } catch (const std::overflow_error& e) {
            values[i] = 0;
            failed.push_back({i, e.what()});
        }
    }
}

std::vector<std::uint8_t> ExprPool::depends_on_failed(const std::vector<FailedNode>& failed) const {
    std::vector<std::uint8_t> tainted(nodes_.size(), 0);
    for (const auto& f : failed) tainted.at(f.node) = 1;
    // (a node's operands are made before it: ascending ids reach every reader after what it reads)
    for (ExprId id = 1; id < nodes_.size(); ++id) {
        if (tainted[id]) continue;
        for (const auto operand : operands(id))
            if (tainted[operand]) { tainted[id] = 1; break; }
    }
    return tainted;
}

void ExprPool::evaluate_atoms(std::span<const std::int64_t> atom_values, std::vector<std::int64_t>& values,
                              std::span<const ExprId> nodes, std::vector<FailedNode>& failed) const {
    if (atom_values.size() != atoms_.size()) throw std::invalid_argument("plan evaluation: atom count mismatch");
    if (values.size() != nodes_.size()) throw std::logic_error("plan evaluation: phase 1 not run");
    for (const auto i : nodes) {
        const auto& n = nodes_[i];
        if (!n.has_atom) continue;
        try {
            values[i] = eval_node(n, args_.data() + n.first, values, {}, atom_values);
        } catch (const std::domain_error& e) {
            values[i] = 0;
            failed.push_back({i, e.what()});
        } catch (const std::overflow_error& e) {
            values[i] = 0;
            failed.push_back({i, e.what()});
        }
    }
}

std::vector<ExprId> ExprPool::closure(std::span<const ExprId> roots, const std::vector<std::uint8_t>* skip) const {
    std::vector<std::uint8_t> seen(nodes_.size(), 0);
    std::vector<ExprId> stack;
    for (const auto r : roots)
        if (r != kNoExpr) stack.push_back(r);
    while (!stack.empty()) {
        const auto e = stack.back();
        stack.pop_back();
        if (e >= nodes_.size()) throw std::logic_error("plan expression: a root past the pool");
        if (seen[e]) continue;
        seen[e] = 1;
        for (const auto operand : operands(e)) stack.push_back(operand);
    }
    std::vector<ExprId> out;
    for (std::size_t i = 1; i < nodes_.size(); ++i)
        if (seen[i] && !(skip && (*skip)[i])) out.push_back(static_cast<ExprId>(i));
    return out;
}

ExprPool::Range ExprPool::range(ExprId id) const {
    while (ranges_.size() < nodes_.size()) {
        const auto i = ranges_.size();
        const auto& n = nodes_[i];
        const ExprId* a = args_.data() + n.first;
        Range r{kMin, kMax};
        switch (n.op) {
            case ExprOp::Const: r = {n.k, n.k}; break;
            case ExprOp::Symbol: {
                if (i == 0) break;
                const auto& s = symbols_[static_cast<std::size_t>(n.k)];
                r = {s.lo, s.hi};
                break;
            }
            case ExprOp::Atom: r = {0, kMax}; break;
            case ExprOp::Add: {
                i128 lo = 0, hi = 0;
                for (std::uint32_t k = 0; k < n.count; ++k) { lo += ranges_[a[k]].lo; hi += ranges_[a[k]].hi; }
                r = {saturate(lo), saturate(hi)};
                break;
            }
            case ExprOp::Mul: {
                i128 lo = 1, hi = 1;
                for (std::uint32_t k = 0; k < n.count; ++k) {
                    const i128 c[4] = {lo * ranges_[a[k]].lo, lo * ranges_[a[k]].hi,
                                           hi * ranges_[a[k]].lo, hi * ranges_[a[k]].hi};
                    lo = std::min({c[0], c[1], c[2], c[3]});
                    hi = std::max({c[0], c[1], c[2], c[3]});
                    // keep within a range where the next product cannot overflow i128
                    lo = std::max<i128>(lo, kMin);
                    hi = std::min<i128>(hi, kMax);
                }
                r = {saturate(lo), saturate(hi)};
                break;
            }
            case ExprOp::FloorDiv: {
                const auto x = ranges_[a[0]], d = ranges_[a[1]];
                if (d.lo <= 0) break;   // (evaluation throws on such a divisor)
                const std::int64_t c[4] = {floor_div(x.lo, d.lo), floor_div(x.lo, d.hi), floor_div(x.hi, d.lo),
                                           floor_div(x.hi, d.hi)};
                r = {std::min({c[0], c[1], c[2], c[3]}), std::max({c[0], c[1], c[2], c[3]})};
                break;
            }
            case ExprOp::Mod: {
                const auto x = ranges_[a[0]], d = ranges_[a[1]];
                if (d.lo <= 0) break;
                if (x.lo >= 0 && x.hi < d.lo) r = x;
                else r = {0, d.hi - 1};
                break;
            }
            case ExprOp::Min:
                r = {std::min(ranges_[a[0]].lo, ranges_[a[1]].lo), std::min(ranges_[a[0]].hi, ranges_[a[1]].hi)};
                break;
            case ExprOp::Max:
                r = {std::max(ranges_[a[0]].lo, ranges_[a[1]].lo), std::max(ranges_[a[0]].hi, ranges_[a[1]].hi)};
                break;
        }
        ranges_.push_back(r);
    }
    return ranges_.at(id);
}

ExprPool::Modular ExprPool::modular(ExprId id) const {
    while (modulars_.size() < nodes_.size()) {
        const auto i = modulars_.size();
        const auto& n = nodes_[i];
        const ExprId* a = args_.data() + n.first;
        Modular m{1, 0};
        switch (n.op) {
            case ExprOp::Const: m = {0, n.k}; break;
            case ExprOp::Symbol: {
                if (i == 0) break;
                const auto& s = symbols_[static_cast<std::size_t>(n.k)];
                m = {s.modulus, s.residue};
                break;
            }
            case ExprOp::Add: {
                i128 mod = 0, res = 0;
                for (std::uint32_t k = 0; k < n.count; ++k) {
                    const auto x = modulars_[a[k]];
                    mod = gcd0(static_cast<std::int64_t>(mod), x.modulus);
                    res += x.residue;
                    if (mod != 0) res %= mod;
                }
                if (mod == 0) m = {0, saturate(res)};
                else m = {static_cast<std::int64_t>(mod), static_cast<std::int64_t>(((res % mod) + mod) % mod)};
                break;
            }
            case ExprOp::Mul: {
                // (m1 Z + r1)(m2 Z + r2) = r1 r2 + (m1 r2, m2 r1, m1 m2) Z
                i128 mod = 0, res = 1;
                bool ok = true;
                for (std::uint32_t k = 0; k < n.count && ok; ++k) {
                    const auto x = modulars_[a[k]];
                    const i128 g = std::gcd(static_cast<std::int64_t>(saturate(mod * x.residue)),
                                                std::gcd(static_cast<std::int64_t>(saturate(x.modulus * res)),
                                                         static_cast<std::int64_t>(saturate(mod * x.modulus))));
                    mod = g;
                    res = res * x.residue;
                    if (res > kMax || res < kMin) ok = false;
                    if (mod != 0) res %= mod;
                }
                if (!ok) break;
                if (mod == 0) m = {0, saturate(res)};
                else m = {static_cast<std::int64_t>(mod), static_cast<std::int64_t>(((res % mod) + mod) % mod)};
                break;
            }
            case ExprOp::Mod: {
                const auto x = modulars_[a[0]];
                if (nodes_[a[1]].op != ExprOp::Const) break;
                const auto d = nodes_[a[1]].k;
                if (d <= 0) break;
                if (x.modulus == 0) m = {0, floor_mod(x.residue, d)};
                else if (x.modulus % d == 0) m = {0, floor_mod(x.residue, d)};
                else { const auto g = std::gcd(x.modulus, d); m = {g, floor_mod(x.residue, g)}; }
                break;
            }
            default: break;
        }
        if (m.modulus < 0) m = {1, 0};
        modulars_.push_back(m);
    }
    return modulars_.at(id);
}

Truth ExprPool::prove(const Guard& g) const {
    if (g.lhs == g.rhs) {
        switch (g.rel) {
            case Relation::EQ: case Relation::LE: case Relation::GE: return Truth::True;
            default: return Truth::False;
        }
    }
    const auto l = range(g.lhs), r = range(g.rhs);
    // the difference lhs - rhs
    const auto dlo = saturate(static_cast<i128>(l.lo) - r.hi);
    const auto dhi = saturate(static_cast<i128>(l.hi) - r.lo);
    const auto ml = modular(g.lhs), mr = modular(g.rhs);
    const auto mod = gcd0(ml.modulus, mr.modulus);
    const bool never_zero = (dlo > 0 || dhi < 0) ||
                            (mod != 0 && floor_mod(saturate(static_cast<i128>(ml.residue) - mr.residue), mod) != 0);
    const bool always_zero = dlo == 0 && dhi == 0;
    const auto tri = [](bool yes, bool no) { return yes ? Truth::True : no ? Truth::False : Truth::Unknown; };
    switch (g.rel) {
        case Relation::EQ: return tri(always_zero, never_zero);
        case Relation::NE: return tri(never_zero, always_zero);
        case Relation::LT: return tri(dhi < 0, dlo >= 0);
        case Relation::LE: return tri(dhi <= 0, dlo > 0);
        case Relation::GT: return tri(dlo > 0, dhi <= 0);
        case Relation::GE: return tri(dlo >= 0, dhi < 0);
    }
    return Truth::Unknown;
}

bool ExprPool::holds(const Guard& g, std::span<const std::int64_t> values) {
    const auto a = values[g.lhs], b = values[g.rhs];
    switch (g.rel) {
        case Relation::EQ: return a == b;
        case Relation::NE: return a != b;
        case Relation::LT: return a < b;
        case Relation::LE: return a <= b;
        case Relation::GT: return a > b;
        case Relation::GE: return a >= b;
    }
    return false;
}

namespace {
// One node as text, its operands written by `operand`.
template <class Operand>
std::string node_text(const ExprPool& pool, ExprId id, Operand&& operand) {
    const auto& n = pool.node(id);
    const auto ops = pool.operands(id);
    const auto join = [&](const char* sep) {
        std::string s = "(";
        for (std::size_t i = 0; i < ops.size(); ++i) s += (i ? sep : "") + operand(ops[i]);
        return s + ")";
    };
    switch (n.op) {
        case ExprOp::Const: return std::to_string(n.k);
        case ExprOp::Symbol: return pool.symbols().at(static_cast<std::size_t>(n.k)).name;
        case ExprOp::Atom: {
            const auto& a = pool.atoms().at(static_cast<std::size_t>(n.k));
            static const char* kinds[] = {"Peak", "Pool", "Slot", "Workspace", "Funding"};
            return std::string(kinds[static_cast<int>(a.kind)]) + "(" + std::to_string(a.body) +
                   (a.kind == AtomKind::Slot ? "," + std::to_string(a.index) : "") + ")";
        }
        case ExprOp::Add: return join(" + ");
        case ExprOp::Mul: return join(" * ");
        case ExprOp::FloorDiv: return "floor(" + operand(ops[0]) + " / " + operand(ops[1]) + ")";
        case ExprOp::Mod: return "(" + operand(ops[0]) + " mod " + operand(ops[1]) + ")";
        case ExprOp::Min: return "min" + join(", ");
        case ExprOp::Max: return "max" + join(", ");
    }
    return "?";
}
}  // namespace

std::string ExprPool::to_string(ExprId id) const {
    if (id == kNoExpr) return "<none>";
    return node_text(*this, id, [&](ExprId operand) { return to_string(operand); });
}

ExprPool::SharedText ExprPool::to_shared_text(std::span<const ExprId> roots) const {
    // How many places read each node (a node's operands are walked once, at its first reading).
    std::map<ExprId, std::size_t> read;
    std::vector<ExprId> stack;
    for (const auto root : roots)
        if (root != kNoExpr) stack.push_back(root);
    while (!stack.empty()) {
        const auto e = stack.back();
        stack.pop_back();
        if (++read[e] > 1) continue;
        for (const auto operand : operands(e)) stack.push_back(operand);
    }
    const auto named = [&](ExprId e) { return read.at(e) > 1 && !operands(e).empty(); };
    const auto operand_text = [&](auto&& self, ExprId e) -> std::string {
        if (named(e)) return "e" + std::to_string(e);
        return node_text(*this, e, [&](ExprId operand) { return self(self, operand); });
    };
    SharedText text;
    // (ascending ids: a node's operands are before it in the pool, so a name is defined before it is used)
    for (const auto& [e, count] : read) {
        if (!named(e)) continue;
        text.definitions += (text.definitions.empty() ? "" : "; ") + ("e" + std::to_string(e)) + " = " +
                            node_text(*this, e, [&](ExprId operand) { return operand_text(operand_text, operand); });
    }
    for (const auto root : roots)
        text.roots.push_back(root == kNoExpr ? std::string("<none>") : operand_text(operand_text, root));
    return text;
}

void ExprPool::restore(std::vector<SymbolInfo> symbols, std::vector<AtomRef> atoms, std::vector<Node> nodes,
                       std::vector<ExprId> args) {
    if (nodes.empty()) throw std::invalid_argument("plan expression pool: no sentinel node");
    for (std::size_t i = 1; i < nodes.size(); ++i) {
        const auto& n = nodes[i];
        if (static_cast<std::size_t>(n.first) + n.count > args.size())
            throw std::invalid_argument("plan expression pool: operand range out of bounds");
        for (std::uint32_t k = 0; k < n.count; ++k)
            if (args[n.first + k] == kNoExpr || args[n.first + k] >= i)
                throw std::invalid_argument("plan expression pool: operand not before its node");
        if (n.op == ExprOp::Symbol && static_cast<std::size_t>(n.k) >= symbols.size())
            throw std::invalid_argument("plan expression pool: unknown symbol");
        if (n.op == ExprOp::Atom && static_cast<std::size_t>(n.k) >= atoms.size())
            throw std::invalid_argument("plan expression pool: unknown atom");
        const bool binary = n.op == ExprOp::FloorDiv || n.op == ExprOp::Mod || n.op == ExprOp::Min || n.op == ExprOp::Max;
        const bool leaf = n.op == ExprOp::Const || n.op == ExprOp::Symbol || n.op == ExprOp::Atom;
        if ((binary && n.count != 2) || (leaf && n.count != 0) ||
            ((n.op == ExprOp::Add || n.op == ExprOp::Mul) && n.count < 2))
            throw std::invalid_argument("plan expression pool: wrong operand count");
        bool atom = n.op == ExprOp::Atom;
        for (std::uint32_t k = 0; k < n.count; ++k) atom = atom || nodes[args[n.first + k]].has_atom;
        if (atom != n.has_atom) throw std::invalid_argument("plan expression pool: wrong atom flag");
    }
    symbols_ = std::move(symbols);
    atoms_ = std::move(atoms);
    atom_index_.clear();
    for (std::size_t i = 0; i < atoms_.size(); ++i)
        atom_index_.try_emplace(atoms_[i], static_cast<std::uint32_t>(i));
    nodes_ = std::move(nodes);
    args_ = std::move(args);
    interned_.clear();
    ranges_.clear();
    modulars_.clear();
    for (std::size_t i = 1; i < nodes_.size(); ++i) {
        const auto& n = nodes_[i];
        interned_.emplace(Key{n.op, n.k, {args_.begin() + n.first, args_.begin() + n.first + n.count}},
                          static_cast<ExprId>(i));
    }
}

}  // namespace foxburrow::plan
