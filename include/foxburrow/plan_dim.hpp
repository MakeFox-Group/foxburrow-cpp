#pragma once

// Dim, ScalarValue and Quantity: how code carries formulas (design-unified-plan-system-2026-12-16.md §5.2).
//
// A Dim is a size: its value and, inside a plan trace, its expression in the job's symbols. Arithmetic on
// Dims builds expressions; outside a trace it is plain checked integer arithmetic with no allocation.
// Comparing Dims returns a plain bool from the values and records the guard (the condition and the code
// site that asked) unless the analyzer proves it always true or always false. Dim::value() records an
// equality guard. Dim::scalar() returns a ScalarValue, which shape-taking code refuses: a size used only as
// an operator's scalar argument or a tensor's contents needs no guard (S1).

#include "foxburrow/plan_expr.hpp"

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <string>
#include <utility>
#include <vector>

namespace foxburrow::plan {

// The expression context of the active plan trace on this thread (PlanTrace installs one). Expressions in
// Dims refer to this context's pool; `generation` tells a Dim made under another trace apart.
class ExprContext {
public:
    ExprContext();
    virtual ~ExprContext();
    ExprContext(const ExprContext&) = delete;
    ExprContext& operator=(const ExprContext&) = delete;
    ExprPool& pool() noexcept { return pool_; }
    const ExprPool& pool() const noexcept { return pool_; }
    std::uint64_t generation() const noexcept { return generation_; }
    // A shape-dependent decision: `guard` held at the trace's values; `site` is the code address that asked.
    virtual void record_guard(const Guard& guard, const void* site) = 0;
protected:
    ExprPool pool_;
private:
    std::uint64_t generation_;
};

ExprContext* active_expr_context() noexcept;
// Installs `context` on this thread for its lifetime (PlanTrace's scope); nesting restores the previous.
class ExprContextScope {
public:
    explicit ExprContextScope(ExprContext* context) noexcept;
    ~ExprContextScope();
    ExprContextScope(const ExprContextScope&) = delete;
    ExprContextScope& operator=(const ExprContextScope&) = delete;
private:
    ExprContext* previous_;
};

// A size's number for use as a scalar argument or tensor contents only. Not convertible to an integer
// implicitly, and refused by every shape-taking wrapper (they take Dim or plain integers).
class ScalarValue {
public:
    explicit constexpr ScalarValue(std::int64_t v) noexcept : v_(v) {}
    constexpr std::int64_t as_scalar_argument() const noexcept { return v_; }
    constexpr double as_double() const noexcept { return static_cast<double>(v_); }
private:
    std::int64_t v_;
};

class Dim {
public:
    constexpr Dim() noexcept = default;
    constexpr Dim(std::int64_t v) noexcept : v_(v) {}   // NOLINT: a plain integer is a constant Dim
    // A Dim with an expression in the active context (made by the accessors and by the trace).
    static Dim symbolic(std::int64_t value, ExprId expr);

    // Records an equality guard (this size is exactly this value) when symbolic.
    std::int64_t value() const;
    // No guard; for scalar arguments and tensor contents only (S1).
    ScalarValue scalar() const noexcept { return ScalarValue(v_); }
    // The number without recording anything: for the plan system's own bookkeeping (the trace's R1/R2
    // checks, the evaluator), never for model code. The AST check (S1) allows it only in plan_*.cpp.
    std::int64_t traced_value() const noexcept { return v_; }
    // The expression in the active context; kNoExpr for a constant. Throws if made under another trace.
    ExprId expr() const;
    bool is_symbolic() const noexcept { return e_ != kNoExpr; }

    friend Dim operator+(const Dim& a, const Dim& b);
    friend Dim operator-(const Dim& a, const Dim& b);
    friend Dim operator*(const Dim& a, const Dim& b);
    Dim& operator+=(const Dim& b) { return *this = *this + b; }
    Dim& operator-=(const Dim& b) { return *this = *this - b; }
    Dim& operator*=(const Dim& b) { return *this = *this * b; }

    // Comparisons record their guard at the caller's code site.
    friend bool operator==(const Dim& a, const Dim& b);
    friend bool operator!=(const Dim& a, const Dim& b);
    friend bool operator<(const Dim& a, const Dim& b);
    friend bool operator<=(const Dim& a, const Dim& b);
    friend bool operator>(const Dim& a, const Dim& b);
    friend bool operator>=(const Dim& a, const Dim& b);

private:
    friend Dim floordiv(const Dim&, const Dim&);
    friend Dim ceildiv(const Dim&, const Dim&);
    friend Dim mod(const Dim&, const Dim&);
    friend Dim min(const Dim&, const Dim&);
    friend Dim max(const Dim&, const Dim&);
    friend Dim align_up(const Dim&, std::int64_t);
    friend bool compare(const Dim&, const Dim&, Relation, const void*);
    std::int64_t v_ = 0;
    ExprId e_ = kNoExpr;
    std::uint64_t generation_ = 0;
};

Dim floordiv(const Dim& a, const Dim& b);
Dim ceildiv(const Dim& a, const Dim& b);
Dim mod(const Dim& a, const Dim& b);
// The sum of the first n sizes (a packed sequence's offset of part n; n = sizes.size(): its length).
inline Dim prefix_sum(const std::vector<Dim>& sizes, std::size_t n) {
    Dim sum(0);
    for (std::size_t i = 0; i < n; ++i) sum += sizes.at(i);
    return sum;
}
Dim min(const Dim& a, const Dim& b);     // builds a min node, records nothing
Dim max(const Dim& a, const Dim& b);
Dim align_up(const Dim& a, std::int64_t to);
// The comparison behind the operators; `site` names the decision (branch identity, §5.2a).
bool compare(const Dim& a, const Dim& b, Relation rel, const void* site);
// The relation that holds exactly where `rel` does not.
Relation negate(Relation rel);

// A convolution's output side (PyTorch's: floor((x + 2p - d(k - 1) - 1) / s) + 1), the one copy (the
// convolution rule, the fp8 convolution's eligibility).
inline Dim conv_output_side(const Dim& x, const Dim& kernel, std::int64_t stride, std::int64_t padding,
                            std::int64_t dilation = 1) {
    return floordiv(x + Dim(2 * padding) - Dim(dilation) * (kernel - Dim(1)) - Dim(1), Dim(stride)) + Dim(1);
}

using Shape = std::vector<Dim>;
Dim product(const Shape& shape);
std::vector<std::int64_t> traced_values(const Shape& shape);
Shape constant_shape(const std::vector<std::int64_t>& sizes);

// Bytes, counts and costs (§5.2). A Quantity is constant + sum(scale_i * expr_i) with real scales, so the
// builders' floating-point cost arithmetic (operations x 2.0, bytes / bandwidth) keeps its formula.
class Quantity {
public:
    Quantity() = default;
    Quantity(double v) : value_(v), constant_(v) {}       // NOLINT: a number is a constant Quantity
    Quantity(const Dim& d);                               // NOLINT
    double value() const noexcept { return value_; }
    double constant() const noexcept { return constant_; }
    const std::vector<std::pair<double, ExprId>>& terms() const noexcept { return terms_; }
    bool is_symbolic() const noexcept { return !terms_.empty(); }
    // Evaluates on node values from ExprPool::evaluate (both phases where atoms appear).
    double evaluate(const std::vector<std::int64_t>& node_values) const;

    friend Quantity operator+(const Quantity& a, const Quantity& b);
    friend Quantity operator-(const Quantity& a, const Quantity& b);
    friend Quantity operator*(const Quantity& a, double k);
    friend Quantity operator*(double k, const Quantity& a) { return a * k; }
    friend Quantity operator/(const Quantity& a, double k) { return a * (1.0 / k); }
    Quantity& operator+=(const Quantity& b) { return *this = *this + b; }
    Quantity& operator-=(const Quantity& b) { return *this = *this - b; }
private:
    double value_ = 0.0, constant_ = 0.0;
    std::vector<std::pair<double, ExprId>> terms_;   // sorted by ExprId, scales combined
    std::uint64_t generation_ = 0;
};

}  // namespace foxburrow::plan
