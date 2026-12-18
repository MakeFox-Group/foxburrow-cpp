#include "foxburrow/plan_dim.hpp"

#include <algorithm>
#include <atomic>
#include <map>
#include <stdexcept>

namespace foxburrow::plan {

namespace {

thread_local ExprContext* active_context = nullptr;
std::atomic<std::uint64_t> next_generation{1};


bool apply(Relation rel, std::int64_t a, std::int64_t b) {
    switch (rel) {
        case Relation::EQ: return a == b;
        case Relation::NE: return a != b;
        case Relation::LT: return a < b;
        case Relation::LE: return a <= b;
        case Relation::GT: return a > b;
        case Relation::GE: return a >= b;
    }
    return false;
}

// The context a symbolic result is built in: the active one, which must be the one the operands came from.
ExprContext& context_for(std::uint64_t generation) {
    auto* context = active_context;
    if (!context || context->generation() != generation)
        throw std::logic_error("plan: a symbolic size was used outside the trace that made it");
    return *context;
}

}  // namespace

Relation negate(Relation rel) {
    switch (rel) {
        case Relation::EQ: return Relation::NE;
        case Relation::NE: return Relation::EQ;
        case Relation::LT: return Relation::GE;
        case Relation::LE: return Relation::GT;
        case Relation::GT: return Relation::LE;
        case Relation::GE: return Relation::LT;
    }
    return rel;
}

ExprContext::ExprContext() : generation_(next_generation.fetch_add(1, std::memory_order_relaxed)) {}
ExprContext::~ExprContext() = default;

ExprContext* active_expr_context() noexcept { return active_context; }

ExprContextScope::ExprContextScope(ExprContext* context) noexcept : previous_(active_context) {
    active_context = context;
}
ExprContextScope::~ExprContextScope() { active_context = previous_; }

Dim Dim::symbolic(std::int64_t value, ExprId expr) {
    Dim d(value);
    if (expr == kNoExpr) return d;
    auto* context = active_context;
    if (!context) throw std::logic_error("plan: Dim::symbolic outside a trace");
    if (context->pool().is_const(expr)) return d;
    d.e_ = expr;
    d.generation_ = context->generation();
    return d;
}

ExprId Dim::expr() const {
    if (e_ == kNoExpr) return kNoExpr;
    (void)context_for(generation_);
    return e_;
}

namespace {

// Both operands' expressions in one context (a constant operand becomes a Const node there).
struct Operands {
    ExprContext* context = nullptr;
    ExprId a = kNoExpr, b = kNoExpr;
};

Operands operands_of(const Dim& a, const Dim& b, std::uint64_t ga, std::uint64_t gb, ExprId ea, ExprId eb,
                     std::int64_t va, std::int64_t vb) {
    Operands out;
    if (ea == kNoExpr && eb == kNoExpr) return out;
    const auto generation = ea != kNoExpr ? ga : gb;
    if (ea != kNoExpr && eb != kNoExpr && ga != gb)
        throw std::logic_error("plan: sizes from two different traces combined");
    auto& context = context_for(generation);
    auto& pool = context.pool();
    out.context = &context;
    out.a = ea != kNoExpr ? ea : pool.constant(va);
    out.b = eb != kNoExpr ? eb : pool.constant(vb);
    (void)a; (void)b;
    return out;
}

}  // namespace

#define FB_DIM_BINARY(NAME, VALUE_EXPR, POOL_CALL)                                                       \
    Dim NAME(const Dim& a, const Dim& b) {                                                               \
        const std::int64_t x = a.v_, y = b.v_;                                                           \
        const std::int64_t value = VALUE_EXPR;                                                           \
        const auto ops = operands_of(a, b, a.generation_, b.generation_, a.e_, b.e_, x, y);             \
        if (!ops.context) return Dim(value);                                                             \
        auto& pool = ops.context->pool();                                                                \
        return Dim::symbolic(value, POOL_CALL);                                                          \
    }

FB_DIM_BINARY(operator+, checked_add(x, y), pool.add(ops.a, ops.b))
FB_DIM_BINARY(operator-, checked_add(x, -y), pool.sub(ops.a, ops.b))
FB_DIM_BINARY(operator*, checked_mul(x, y), pool.mul(ops.a, ops.b))
FB_DIM_BINARY(floordiv, floor_div(x, y), pool.floordiv(ops.a, ops.b))
FB_DIM_BINARY(ceildiv, floor_div(checked_add(x, y - 1), y), pool.ceildiv(ops.a, ops.b))
FB_DIM_BINARY(mod, floor_mod(x, y), pool.mod(ops.a, ops.b))
FB_DIM_BINARY(min, std::min(x, y), pool.min(ops.a, ops.b))
FB_DIM_BINARY(max, std::max(x, y), pool.max(ops.a, ops.b))
#undef FB_DIM_BINARY

Dim align_up(const Dim& a, std::int64_t to) {
    if (to <= 0) throw std::domain_error("plan: alignment must be positive");
    const auto value = checked_mul(floor_div(checked_add(a.v_, to - 1), to), to);
    if (a.e_ == kNoExpr) return Dim(value);
    auto& pool = context_for(a.generation_).pool();
    return Dim::symbolic(value, pool.align_up(a.e_, to));
}

bool compare(const Dim& a, const Dim& b, Relation rel, const void* site) {
    const bool result = apply(rel, a.v_, b.v_);
    const auto ops = operands_of(a, b, a.generation_, b.generation_, a.e_, b.e_, a.v_, b.v_);
    if (!ops.context) return result;
    const Guard guard{ops.a, ops.b, result ? rel : negate(rel)};
    if (ops.context->pool().prove(guard) == Truth::True) return result;   // always so: no decision
    ops.context->record_guard(guard, site);
    return result;
}

#define FB_DIM_COMPARE(OP, REL)                                                                          \
    __attribute__((noinline)) bool operator OP(const Dim& a, const Dim& b) {                            \
        return compare(a, b, Relation::REL, __builtin_return_address(0));                               \
    }
FB_DIM_COMPARE(==, EQ)
FB_DIM_COMPARE(!=, NE)
FB_DIM_COMPARE(<, LT)
FB_DIM_COMPARE(<=, LE)
FB_DIM_COMPARE(>, GT)
FB_DIM_COMPARE(>=, GE)
#undef FB_DIM_COMPARE

__attribute__((noinline)) std::int64_t Dim::value() const {
    if (e_ != kNoExpr) {
        auto& context = context_for(generation_);
        context.record_guard(Guard{e_, context.pool().constant(v_), Relation::EQ}, __builtin_return_address(0));
    }
    return v_;
}

Dim product(const Shape& shape) {
    Dim r(1);
    for (const auto& d : shape) r *= d;
    return r;
}

std::vector<std::int64_t> traced_values(const Shape& shape) {
    std::vector<std::int64_t> out;
    out.reserve(shape.size());
    for (const auto& d : shape) out.push_back(d.traced_value());
    return out;
}

Shape constant_shape(const std::vector<std::int64_t>& sizes) { return Shape(sizes.begin(), sizes.end()); }

Quantity::Quantity(const Dim& d) : value_(static_cast<double>(d.traced_value())) {
    const auto e = d.expr();
    if (e == kNoExpr) { constant_ = value_; return; }
    terms_.emplace_back(1.0, e);
    generation_ = active_expr_context()->generation();
}

double Quantity::evaluate(const std::vector<std::int64_t>& node_values) const {
    double r = constant_;
    for (const auto& [scale, e] : terms_) r += scale * static_cast<double>(node_values.at(e));
    return r;
}

namespace {

std::vector<std::pair<double, ExprId>> merge(const std::vector<std::pair<double, ExprId>>& a, double ka,
                                             const std::vector<std::pair<double, ExprId>>& b, double kb) {
    std::map<ExprId, double> sum;
    for (const auto& [s, e] : a) sum[e] += ka * s;
    for (const auto& [s, e] : b) sum[e] += kb * s;
    std::vector<std::pair<double, ExprId>> out;
    for (const auto& [e, s] : sum) if (s != 0.0) out.emplace_back(s, e);
    return out;
}

std::uint64_t joint_generation(std::uint64_t a, std::uint64_t b) {
    if (a && b && a != b) throw std::logic_error("plan: quantities from two different traces combined");
    return a ? a : b;
}

}  // namespace

Quantity operator+(const Quantity& a, const Quantity& b) {
    Quantity r;
    r.generation_ = joint_generation(a.generation_, b.generation_);
    r.value_ = a.value_ + b.value_;
    r.constant_ = a.constant_ + b.constant_;
    r.terms_ = merge(a.terms_, 1.0, b.terms_, 1.0);
    return r;
}

Quantity operator-(const Quantity& a, const Quantity& b) {
    Quantity r;
    r.generation_ = joint_generation(a.generation_, b.generation_);
    r.value_ = a.value_ - b.value_;
    r.constant_ = a.constant_ - b.constant_;
    r.terms_ = merge(a.terms_, 1.0, b.terms_, -1.0);
    return r;
}

Quantity operator*(const Quantity& a, double k) {
    Quantity r;
    r.generation_ = a.generation_;
    r.value_ = a.value_ * k;
    r.constant_ = a.constant_ * k;
    r.terms_ = merge(a.terms_, k, {}, 0.0);
    return r;
}

}  // namespace foxburrow::plan
