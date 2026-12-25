// plan_rules_check — §12's unit tests of the plan system (design-unified-plan-system-2026-12-16.md §12, P4a-c).
//
//   plan_rules_check [--seed N] [--trials T] [--only SUBSTRING] [--operators]
//   (--only rebound / --only store: the rebound-weight case / the store's form alone)
//
// --operators: prints every operator the selected cases run (name, inputs, outputs as RecordFunction hands them
// to an observer), to see what a rule is given.
//
// HOST-ONLY: LibTorch's Meta tensors, no CUDA, no daemon. Three parts, each printing its failures and a count;
// the exit status is 0 only when every check passes.
//
// 1. RULES, DIFFERENTIAL (P4a). Every case below runs one operator on Meta inputs inside a PlanTrace whose sizes
//    are symbols (R1 compares the rule's layout with LibTorch's own output at the traced numbers), then
//    evaluates the rule's output layout -- sizes, strides and offset as formulas -- at T other random bindings
//    and compares each with LibTorch's stock Meta kernel run at those sizes. A binding at which a guard the
//    trace recorded does not hold is skipped (the template would not answer it). The daemon's Meta operator
//    kernels (install_meta_operator_planning) are installed, as in every plan trace: stock LibTorch has no Meta
//    kernel for many operators, so the reference is the Meta forward the engine's traces really run.
// 2. EXPRESSIONS (P4b). Random expression trees over three small-ranged symbols, built through ExprPool's
//    normalising builders, against a plain interpreter of the same tree at EVERY binding of the ranges; the
//    analyzer's range() and modular() facts and prove()'s verdicts on random guards checked against the same
//    brute force.
// 3. SAFETY (P4c, item 13's R3 half). A layout deliberately made wrong is caught by R1 at the next operator;
//    an operator with no rule fails the trace (no template: the exact tier); a size read as a plain number
//    (raw_size, Dim::value) is recorded as a guard that a different binding fails; a template compiled from a
//    trace with such a guard refuses that binding (applies false, the failed guard named).
//
// Every case is a call the engine's models make, so a trace that fails for any reason (R1, R2, an operator
// with no rule, a rule that refuses or throws) is a FAILURE here, though in service it only sends a key to the
// exact tier; so is a case no binding was compared at, and a layout formula undefined where every guard holds.

#include "foxburrow/lora.hpp"
#include "foxburrow/meta_allocation_trace.hpp"
#include "foxburrow/meta_operator_plan.hpp"
#include "foxburrow/plan_access.hpp"
#include "foxburrow/plan_cache.hpp"
#include "foxburrow/plan_expr.hpp"
#include "foxburrow/plan_operator.hpp"
#include "foxburrow/plan_store.hpp"
#include "foxburrow/plan_template.hpp"
#include "foxburrow/plan_trace.hpp"
#include "foxburrow/sampler.hpp"
#include "foxburrow/shape_module_construction.hpp"
#include "foxburrow/varint.hpp"

#include <ATen/ATen.h>
#include <ATen/record_function.h>
#include <torch/torch.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace plan = foxburrow::plan;
using plan::Dim;
using plan::Shape;

namespace {

std::mt19937_64 rng;
int failures = 0;

std::int64_t pick(std::int64_t lo, std::int64_t hi) {
    return std::uniform_int_distribution<std::int64_t>(lo, hi)(rng);
}

void fail(const std::string& what) {
    ++failures;
    std::printf("FAIL %s\n", what.c_str());
}

// ---------------------------------------------------------------------------------------------------------------
// 1. Rules, differential

struct Symbol {
    const char* name;
    std::int64_t lo, hi;
};
struct Case {
    std::string name;
    std::vector<Symbol> symbols;
    // Runs the operator; `d` are the symbols (Dims of the trace, or plain constants outside it).
    std::function<std::vector<at::Tensor>(const std::vector<Dim>& d)> run;
    // Optional: a binding is valid only when this holds (an operator's own precondition).
    std::function<bool(const std::vector<std::int64_t>&)> valid = {};
};

const at::TensorOptions kF = at::TensorOptions().device(at::kMeta).dtype(at::kFloat);
const at::TensorOptions kH = at::TensorOptions().device(at::kMeta).dtype(at::kBFloat16);
const at::TensorOptions kL = at::TensorOptions().device(at::kMeta).dtype(at::kLong);

// check_matmul_reference sets this: the cases' inputs are then CPU tensors, so fb::matmul runs LibTorch's own
// matmul (CPU's _matmul_impl is CUDA's: one composite) as the reference for its Meta decomposition.
bool cpu_inputs = false;

at::Tensor in(const Shape& s, const at::TensorOptions& o = kF) {
    if (!cpu_inputs) return fb::empty(s, o);
    std::vector<std::int64_t> sizes;
    for (const auto& d : s) sizes.push_back(d.traced_value());
    return at::empty(sizes, o.device(at::kCPU));
}

std::vector<Case> cases() {
    std::vector<Case> c;
    const std::vector<Symbol> abc{{"a", 2, 9}, {"b", 2, 9}, {"c", 2, 9}};   // (S3: a symbol is at least 2)
    using T = std::vector<at::Tensor>;
    using D = const std::vector<Dim>&;
    // Unary elementwise and their in-place forms.
    const std::vector<std::pair<std::string, std::function<at::Tensor(const at::Tensor&)>>> unary{
        {"abs", [](auto& x) { return at::abs(x); }}, {"acos", [](auto& x) { return at::acos(x); }},
        {"cos", [](auto& x) { return at::cos(x); }}, {"exp", [](auto& x) { return at::exp(x); }},
        {"floor", [](auto& x) { return at::floor(x); }}, {"log", [](auto& x) { return at::log(x); }},
        {"neg", [](auto& x) { return at::neg(x); }}, {"reciprocal", [](auto& x) { return at::reciprocal(x); }},
        {"relu", [](auto& x) { return at::relu(x); }}, {"round", [](auto& x) { return at::round(x); }},
        {"rsqrt", [](auto& x) { return at::rsqrt(x); }}, {"sigmoid", [](auto& x) { return at::sigmoid(x); }},
        {"silu", [](auto& x) { return at::silu(x); }}, {"sin", [](auto& x) { return at::sin(x); }},
        {"sqrt", [](auto& x) { return at::sqrt(x); }}, {"square", [](auto& x) { return at::square(x); }},
        {"tanh", [](auto& x) { return at::tanh(x); }}, {"gelu", [](auto& x) { return at::gelu(x); }},
        {"gelu_tanh", [](auto& x) { return at::gelu(x, "tanh"); }},
        {"isfinite", [](auto& x) { return at::isfinite(x); }}, {"isinf", [](auto& x) { return at::isinf(x); }},
        {"isnan", [](auto& x) { return at::isnan(x); }},
        {"softplus", [](auto& x) { return at::softplus(x); }},
{"clone", [](auto& x) { return at::clone(x); }},
        {"contiguous", [](auto& x) { return x.contiguous(); }}, {"detach", [](auto& x) { return x.detach(); }},
        {"nan_to_num", [](auto& x) { return at::nan_to_num(x); }},
        {"leaky_relu", [](auto& x) { return at::leaky_relu(x, 0.1); }},
        {"clamp", [](auto& x) { return at::clamp(x, -1.0, 1.0); }},
        {"clamp_min", [](auto& x) { return at::clamp_min(x, 0.0); }},
        {"clamp_max", [](auto& x) { return at::clamp_max(x, 1.0); }},
        {"pow_scalar", [](auto& x) { return at::pow(x, 2.0); }},
        {"to_half", [](auto& x) { return x.to(at::kBFloat16); }},
        {"logical_not", [](auto& x) { return at::logical_not(x); }},
        {"softmax", [](auto& x) { return at::softmax(x, -1); }},
        {"softmax_dim0", [](auto& x) { return at::softmax(x, 0); }},
        {"cumprod", [](auto& x) { return at::cumprod(x, 1); }},
        {"cumsum", [](auto& x) { return at::cumsum(x, 0); }},
        {"empty_like", [](auto& x) { return at::empty_like(x); }},
        {"zeros_like", [](auto& x) { return at::zeros_like(x); }},
        {"ones_like", [](auto& x) { return at::ones_like(x); }},
        {"relu_", [](auto& x) { auto y = x.clone(); return y.relu_(); }},
        {"silu_", [](auto& x) { auto y = x.clone(); return at::silu_(y); }},
        {"gelu_", [](auto& x) { auto y = x.clone(); return at::gelu_(y); }},
        {"mul_", [](auto& x) { auto y = x.clone(); return y.mul_(2.0); }},
        {"add_", [](auto& x) { auto y = x.clone(); return y.add_(x); }},
        {"fill_", [](auto& x) { auto y = x.clone(); return y.fill_(1.0); }},
        {"zero_", [](auto& x) { auto y = x.clone(); return y.zero_(); }},
        {"copy_", [](auto& x) { auto y = at::empty_like(x); return y.copy_(x); }},
        {"normal_", [](auto& x) { auto y = x.clone(); return y.normal_(); }},
        {"tril_", [](auto& x) { auto y = x.clone(); return y.tril_(); }},
        {"triu_", [](auto& x) { auto y = x.clone(); return y.triu_(); }},
        {"clamp_", [](auto& x) { auto y = x.clone(); return y.clamp_(-1.0, 1.0); }},
        {"rsqrt_", [](auto& x) { auto y = x.clone(); return y.rsqrt_(); }},
        {"square_", [](auto& x) { auto y = x.clone(); return y.square_(); }},
        {"reciprocal_", [](auto& x) { auto y = x.clone(); return y.reciprocal_(); }},
        {"nan_to_num_", [](auto& x) { auto y = x.clone(); return y.nan_to_num_(); }},
        {"masked_fill_", [](auto& x) { auto y = x.clone(); return y.masked_fill_(at::gt(x, 0), 0.0); }},
        {"flip", [](auto& x) { return at::flip(x, {0, 2}); }},
        {"transpose", [](auto& x) { return x.transpose(0, 2); }},
        {"permute", [](auto& x) { return x.permute({2, 0, 1}); }},
        {"movedim", [](auto& x) { return x.movedim(0, 2); }},
        {"unsqueeze", [](auto& x) { return x.unsqueeze(1); }},
        {"flatten", [](auto& x) { return x.flatten(1); }},
        {"select", [](auto& x) { return x.select(1, 0); }},
        {"sum", [](auto& x) { return x.sum({1}); }}, {"sum_keep", [](auto& x) { return x.sum({0, 2}, true); }},
        {"sum_all", [](auto& x) { return x.sum(); }}, {"mean", [](auto& x) { return x.mean({-1}); }},
        {"mean_keep", [](auto& x) { return x.mean({1}, true); }},
        {"sum_none_keep", [](auto& x) { return at::sum(x, at::OptionalIntArrayRef{}, true); }},
        {"sum_dtype", [](auto& x) { return at::sum(x, at::kFloat); }},
        {"amax_all", [](auto& x) { return x.amax(); }}, {"amax_keep", [](auto& x) { return x.amax({1}, true); }},
        {"vector_norm", [](auto& x) { return at::linalg_vector_norm(x, 2, {-1}, true, at::kFloat); }},
        {"vector_norm_all", [](auto& x) { return at::linalg_vector_norm(x); }},
        {"argmax", [](auto& x) { return x.argmax(-1); }}, {"argmin_keep", [](auto& x) { return x.argmin(1, true); }},
        {"argmax_all", [](auto& x) { return x.argmax(); }},
        {"pad_reflect", [](auto& x) { return at::pad(x, {1, 1}, "reflect"); }},
        {"pad_replicate", [](auto& x) { return at::pad(x, {1, 2}, "replicate"); }},
        {"constant_pad_nd", [](auto& x) { return at::constant_pad_nd(x, {1, 2, 0, 3}); }},
        {"repeat_interleave", [](auto& x) { return x.repeat_interleave(2, 1); }},
        {"chunk0", [](auto& x) { return x.chunk(1, 0)[0]; }},
        {"split0", [](auto& x) { return x.split(1, 0)[0]; }},
        {"unfold", [](auto& x) { return x.unfold(2, 1, 1); }},
        {"t", [](auto& x) { return x.flatten(1).t(); }},
        {"_to_copy", [](auto& x) { return at::_to_copy(x, kH); }},
    };
    for (const auto& [name, op] : unary)
        c.push_back({name, abc, [op](D d) -> T { return {op(in({d[0], d[1], d[2]}))}; }});
    // Binary elementwise, broadcasting both ways.
    const std::vector<std::pair<std::string, std::function<at::Tensor(const at::Tensor&, const at::Tensor&)>>> binary{
        {"add", [](auto& x, auto& y) { return at::add(x, y); }}, {"sub", [](auto& x, auto& y) { return at::sub(x, y); }},
        {"mul", [](auto& x, auto& y) { return at::mul(x, y); }}, {"div", [](auto& x, auto& y) { return at::div(x, y); }},
        {"pow", [](auto& x, auto& y) { return at::pow(x, y); }}, {"eq", [](auto& x, auto& y) { return at::eq(x, y); }},
        {"ne", [](auto& x, auto& y) { return at::ne(x, y); }}, {"lt", [](auto& x, auto& y) { return at::lt(x, y); }},
        {"le", [](auto& x, auto& y) { return at::le(x, y); }}, {"gt", [](auto& x, auto& y) { return at::gt(x, y); }},
        {"ge", [](auto& x, auto& y) { return at::ge(x, y); }},
        {"logical_and", [](auto& x, auto& y) { return at::logical_and(x, y); }},
        {"logical_or", [](auto& x, auto& y) { return at::logical_or(x, y); }},
        {"where", [](auto& x, auto& y) { return at::where(at::gt(x, 0), x, y); }},
        {"masked_fill", [](auto& x, auto& y) { return x.expand_as(at::add(x, y)).masked_fill(at::gt(y, 0), 1.0); }},
        {"addcmul", [](auto& x, auto& y) { return at::addcmul(x, x, y); }},
        {"expand_as", [](auto& x, auto& y) { return x.expand_as(at::add(x, y)); }},
    };
    for (const auto& [name, op] : binary) {
        c.push_back({name + "_bcast_left", abc, [op](D d) -> T { return {op(in({d[0], 1, d[2]}), in({d[1], 1}))}; }});
        c.push_back({name + "_same", abc, [op](D d) -> T { return {op(in({d[0], d[1], d[2]}), in({d[0], d[1], d[2]}))}; }});
    }
    const std::vector<std::pair<std::string, std::function<at::Tensor(const at::Tensor&, const at::Tensor&)>>> integer{
        {"bitwise_and", [](auto& x, auto& y) { return at::bitwise_and(x, y); }},
        {"bitwise_or", [](auto& x, auto& y) { return at::bitwise_or(x, y); }},
        {"bitwise_xor", [](auto& x, auto& y) { return at::bitwise_xor(x, y); }},
        {"bitwise_left_shift", [](auto& x, auto& y) { return at::bitwise_left_shift(x, y); }},
        {"bitwise_right_shift", [](auto& x, auto& y) { return at::bitwise_right_shift(x, y); }},
        {"__and__", [](auto& x, auto& y) { return x.__and__(y); }},
        {"__or__", [](auto& x, auto& y) { return x.__or__(y); }},
        {"__xor__", [](auto& x, auto& y) { return x.__xor__(y); }},
        {"__lshift__", [](auto& x, auto& y) { return x.__lshift__(y); }},
        {"__rshift__", [](auto& x, auto& y) { return x.__rshift__(y); }},
        {"bitwise_not", [](auto& x, auto&) { return at::bitwise_not(x); }},
        {"__iand__", [](auto& x, auto& y) { auto z = x.clone(); return z.__iand__(y); }},
        {"__ior__", [](auto& x, auto& y) { auto z = x.clone(); return z.__ior__(y); }},
        {"__ixor__", [](auto& x, auto& y) { auto z = x.clone(); return z.__ixor__(y); }},
        {"__ilshift__", [](auto& x, auto& y) { auto z = x.clone(); return z.__ilshift__(y); }},
        {"__irshift__", [](auto& x, auto& y) { auto z = x.clone(); return z.__irshift__(y); }},
    };
    for (const auto& [name, op] : integer)
        c.push_back({name, abc, [op](D d) -> T { return {op(in({d[0], d[1], d[2]}, kL), in({d[1], d[2]}, kL))}; }});
    // Shapes through the Dim wrappers.
    c.push_back({"view", abc, [](D d) -> T { return {fb::view(in({d[0], d[1], d[2]}), {d[0] * d[1], d[2]})}; }});
    c.push_back({"reshape_t", abc, [](D d) -> T {
        return {fb::reshape(in({d[0], d[1], d[2]}).transpose(0, 1), {d[1], d[0] * d[2]})}; }});
    c.push_back({"reshape_empty", abc, [](D d) -> T {     // (an empty tensor views: resize strides)
        return {fb::reshape(in({d[0], 0, d[1]}).transpose(0, 2), {d[1] * d[0], 0, 1})}; }});
    c.push_back({"reshape_empty_rank", abc, [](D d) -> T {   // (rank changes: the resize loop at another rank)
        return {fb::reshape(in({0, d[0], d[1]}).transpose(0, 2), {d[1] * d[0], 0})}; }});
    c.push_back({"view_empty", abc, [](D d) -> T {           // (view, not reshape, of an empty tensor)
        return {fb::view(in({d[0], d[1], 0}), {d[0], 1, d[1], 0})}; }});
    c.push_back({"reshape_empty_same", abc, [](D d) -> T {   // (an empty tensor's unchanged shape: its strides)
        return {fb::reshape(in({d[0], 0, d[1]}).transpose(0, 2), {d[1], 0, d[0]})}; }});
    c.push_back({"expand", abc, [](D d) -> T { return {fb::expand(in({d[0], 1, d[2]}), {d[0], d[1], d[2]})}; }});
    c.push_back({"unflatten", abc, [](D d) -> T { return {fb::unflatten(in({d[0] * d[1], d[2]}), 0, {d[0], d[1]})}; }});
    c.push_back({"repeat", abc, [](D d) -> T { return {fb::repeat(in({d[0], d[2]}), {d[1], 2})}; }});
    c.push_back({"narrow", abc, [](D d) -> T { return {fb::narrow(in({d[0] + d[1], d[2]}), 0, d[1], d[0])}; }});
    c.push_back({"slice", abc, [](D d) -> T { return {fb::slice(in({d[0] + d[1], d[2]}), 0, d[1], d[0] + d[1])}; }});
    c.push_back({"slice_step", abc, [](D d) -> T { return {fb::slice(in({d[0], d[1] * 2}), 1, 0, d[1] * 2, 2)}; }});
    c.push_back({"as_strided", abc, [](D d) -> T {
        return {fb::as_strided(in({d[0] * d[1] * d[2]}), {d[0], d[1]}, {d[1] * d[2], d[2]}, d[2] - 1)}; }});
    c.push_back({"squeeze", abc, [](D d) -> T { return {in({d[0], 1, d[2]}).squeeze(1)}; }});
    c.push_back({"cat", abc, [](D d) -> T { return {at::cat({in({d[0], d[2]}), in({d[1], d[2]})}, 0)}; }});
    c.push_back({"cat1", abc, [](D d) -> T { return {at::cat({in({d[0], d[1]}), in({d[0], d[2]})}, 1)}; }});
    c.push_back({"stack", abc, [](D d) -> T { return {at::stack({in({d[0], d[1]}), in({d[0], d[1]})}, 1)}; }});
    c.push_back({"meshgrid", abc, [](D d) -> T {
        return at::meshgrid({fb::arange(d[0], kF), fb::arange(d[1], kF)}, "ij"); }});
    c.push_back({"pixel_shuffle", abc, [](D d) -> T { return {at::pixel_shuffle(in({1, d[0] * 4, d[1], d[2]}), 2)}; }});
    c.push_back({"topk", abc, [](D d) -> T {
        auto [v, i] = fb::topk(in({d[0], d[1] + 2}), 2); return {v, i}; }});
    // Matrix products.
    c.push_back({"mm", abc, [](D d) -> T { return {at::mm(in({d[0], d[1]}), in({d[1], d[2]}))}; }});
    c.push_back({"bmm", abc, [](D d) -> T { return {at::bmm(in({d[0], d[1], d[2]}), in({d[0], d[2], d[1]}))}; }});
    c.push_back({"baddbmm", abc, [](D d) -> T {
        return {at::baddbmm(in({d[0], d[1], 1}), in({d[0], d[1], d[2]}), in({d[0], d[2], d[1]}))}; }});
    c.push_back({"baddbmm_out", abc, [](D d) -> T {
        auto out = in({d[0], d[1], d[1]});
        return {at::baddbmm_out(out, in({d[1], d[1]}), in({d[0], d[1], d[2]}), in({d[0], d[2], d[1]}))}; }});
    c.push_back({"baddbmm_out_self", abc, [](D d) -> T {
        auto out = in({d[0], d[1], d[1]});
        return {at::baddbmm_out(out, out, in({d[0], d[1], d[2]}), in({d[0], d[2], d[1]}))}; }});
    c.push_back({"linalg_cholesky_2d", abc, [](D d) -> T {
        return {fb::expand(at::linalg_cholesky(at::eye(6, kF)), {d[0], 6, 6})}; }});
    c.push_back({"eye_m", abc, [](D d) -> T { return {fb::expand(at::eye(5, 3, kF), {d[0], 5, 3})}; }});
    c.push_back({"linalg_cholesky", abc, [](D d) -> T { return {at::linalg_cholesky(in({d[0], d[1], d[1]}))}; }});
    c.push_back({"eye_expand", abc, [](D d) -> T { return {fb::expand(at::eye(5, kF), {d[0], 5, 5})}; }});
    c.push_back({"addmm_", abc, [](D d) -> T {
        auto self = in({d[0], d[2]});
        return {self.addmm_(in({d[0], d[1]}), in({d[1], d[2]}), 1.0, 0.5)}; }});
    c.push_back({"addmm", abc, [](D d) -> T { return {at::addmm(in({d[2]}), in({d[0], d[1]}), in({d[1], d[2]}))}; }});
    c.push_back({"matmul_2d", abc, [](D d) -> T { return {fb::matmul(in({d[0], d[1]}), in({d[1], d[2]}))}; }});
    c.push_back({"matmul_3d_2d", abc, [](D d) -> T { return {fb::matmul(in({d[0], d[1], d[2]}), in({d[2], 5}))}; }});
    c.push_back({"matmul_4d", abc, [](D d) -> T {
        return {fb::matmul(in({2, d[0], d[1], d[2]}), in({2, d[0], d[2], d[1]}))}; }});
    c.push_back({"matmul_bcast", abc, [](D d) -> T { return {fb::matmul(in({d[0], d[1], d[2]}), in({1, d[2], 3}))}; }});
    c.push_back({"matmul_1d", abc, [](D d) -> T { return {fb::matmul(in({d[0], d[1]}), in({d[1]}))}; }});
    // H3's ER-SDE/LCM denoiser row (minimax_h3_pipeline.cpp h3_integrate_latents): video and audio packed into
    // one row and split again at the video's numel, every size a formula (E9: the split read plainly froze it).
    c.push_back({"packed_row_split", abc, [](D d) -> T {
        auto v = in({d[0], d[1], d[2]});
        auto a = in({d[2], d[1]});
        const auto vs = fb::shape(v), as = fb::shape(a);
        const auto vn = fb::numel(v), an = fb::numel(a);
        auto packed = at::cat({fb::reshape(v, {1, vn}), fb::reshape(a, {1, an})}, 1);
        return {fb::reshape(fb::narrow(packed, 1, 0, vn), vs), fb::reshape(fb::narrow(packed, 1, vn, an), as)}; }});
    // The text embedder's unit vectors (text_embedder.cpp): linalg_vector_norm over the last dim, kept (aten::norm,
    // CUDA's thin wrapper over it, has no rule: every engine norm calls linalg_vector_norm; E8, 12-17).
    c.push_back({"l2_normalize", abc, [](D d) -> T {
        auto v = in({d[0], d[1], d[2]});
        return {v / at::linalg_vector_norm(v, 2, at::IntArrayRef{-1}, true).clamp_min(1e-12)}; }});
    // Every branch of LibTorch's _matmul_impl (fb::matmul's decomposition on Meta): dot, mv, vector @ matrix,
    // the fold to one mm or mv (either operand the larger), the batched bmm with broadcast batches, and operands
    // whose folding reshape cannot view (a transposed or permuted operand: the copy is the ruled reshape's
    // output). matmul_4d_t is H3 VDN's readout (q @ state^T), whose hidden copy failed R2 on prod (12-17).
    c.push_back({"matmul_dot", abc, [](D d) -> T { return {fb::matmul(in({d[0]}), in({d[0]}))}; }});
    c.push_back({"matmul_vec_mat", abc, [](D d) -> T { return {fb::matmul(in({d[0]}), in({d[0], d[1]}))}; }});
    c.push_back({"matmul_2d_3d", abc, [](D d) -> T { return {fb::matmul(in({d[0], d[1]}), in({d[2], d[1], 5}))}; }});
    c.push_back({"matmul_1d_3d", abc, [](D d) -> T { return {fb::matmul(in({d[1]}), in({d[2], d[1], d[0]}))}; }});
    c.push_back({"matmul_3d_1d", abc, [](D d) -> T { return {fb::matmul(in({d[0], d[1], d[2]}), in({d[2]}))}; }});
    c.push_back({"matmul_3d_2d_perm", abc, [](D d) -> T {
        return {fb::matmul(in({d[1], d[0], d[2]}).transpose(0, 1), in({d[2], 5}))}; }});
    c.push_back({"matmul_4d_t", abc, [](D d) -> T {
        return {fb::matmul(in({d[0], 2, d[1], d[2]}), in({d[0], 2, 3, d[2]}).transpose(-1, -2))}; }});
    c.push_back({"matmul_4d_lhs_t", abc, [](D d) -> T {
        return {fb::matmul(in({d[0], 2, d[2], d[1]}).transpose(-1, -2), in({d[0], 2, d[2], 3}))}; }});
    c.push_back({"matmul_bcast_4d_3d", abc, [](D d) -> T {
        return {fb::matmul(in({d[0], 1, d[1], d[2]}), in({2, d[2], 3}).transpose(-1, -2).transpose(-1, -2))}; }});
    c.push_back({"matmul_bcast_rank", abc, [](D d) -> T {
        return {fb::matmul(in({d[0], 2, d[1], d[2]}), in({1, d[2], 3}))}; }});
    c.push_back({"matmul_3d_vec_batched", abc, [](D d) -> T {   // (a's rows do not view: the vector bmm path)
        return {fb::matmul(in({d[1], d[0], d[2]}).transpose(0, 1), in({d[2]}))}; }});
    c.push_back({"matmul_1d_3d_fold", abc, [](D d) -> T {       // (b transposed views as rows: the fold to mv)
        return {fb::matmul(in({d[1]}), in({d[2], d[0], d[1]}).transpose(-1, -2))}; }});
    c.push_back({"matmul_empty_fold", abc, [](D d) -> T {       // (an empty operand always folds)
        return {fb::matmul(in({0, d[0], d[1]}).transpose(0, 1), in({d[1], d[2]}))}; }});
    c.push_back({"linear", abc, [](D d) -> T { return {fb::linear(in({d[0], d[1], 8}), in({6, 8}, kF), in({6}))}; }});
    c.push_back({"linear_t", abc, [](D d) -> T {
        return {fb::linear(in({d[0], 8, d[1]}).transpose(1, 2), in({6, 8}, kF), in({6}))}; }});
    c.push_back({"linear_nobias", abc, [](D d) -> T { return {fb::linear(in({d[0], 8}), in({6, 8}, kF))}; }});
    c.push_back({"outer", abc, [](D d) -> T { return {at::outer(in({d[0]}), in({d[1]}))}; }});
    // Norms, convolutions, pooling, resampling.
    c.push_back({"group_norm", abc, [](D d) -> T { return {at::group_norm(in({d[0], 8, d[1], d[2]}), 4)}; }});
    c.push_back({"group_norm_affine", abc, [](D d) -> T {
        return {at::group_norm(in({d[0], 8, d[1], d[2]}), 4, in({8}), in({8}))}; }});
    c.push_back({"layer_norm_affine", abc, [](D d) -> T {
        return {at::layer_norm(in({d[0], d[1], 8}), {8}, in({8}), in({8}))}; }});
    c.push_back({"conv2d", abc, [](D d) -> T { return {at::conv2d(in({d[0], 3, d[1] + 2, d[2] + 2}), in({5, 3, 3, 3}))}; }});
    c.push_back({"conv2d_pad_stride", abc, [](D d) -> T {
        return {at::conv2d(in({d[0], 3, d[1], d[2]}), in({5, 3, 3, 3}), in({5}), {2, 2}, {1, 1})}; }});
    c.push_back({"conv1d", abc, [](D d) -> T { return {at::conv1d(in({d[0], 3, d[1] + 2}), in({4, 3, 3}))}; }});
    c.push_back({"conv3d", abc, [](D d) -> T {
        return {at::conv3d(in({1, 2, d[0] + 2, d[1] + 2, d[2] + 2}), in({4, 2, 3, 3, 3}))}; }});
    c.push_back({"conv_transpose1d", abc, [](D d) -> T {
        return {at::conv_transpose1d(in({d[0], 3, d[1]}), in({3, 4, 3}), {}, 2)}; }});
    c.push_back({"avg_pool2d", abc, [](D d) -> T { return {at::avg_pool2d(in({d[0], 3, d[1] * 2, d[2] * 2}), {2, 2})}; }});
    c.push_back({"interpolate_nearest", abc, [](D d) -> T {
        return {fb::interpolate(in({1, 3, d[1], d[2]}), {d[1] * 2, d[2] * 2}, "nearest")}; }});
    c.push_back({"interpolate_bilinear", abc, [](D d) -> T {
        return {fb::interpolate(in({1, 3, d[1], d[2]}), {d[1] * 2, d[2] + 1}, "bilinear")}; }});
    c.push_back({"interpolate_bicubic_aa", abc, [](D d) -> T {
        return {fb::interpolate(in({1, 3, d[1] * 2, d[2] * 2}), {d[1], d[2]}, "bicubic", false, true)}; }});
    c.push_back({"pad_wrapper", abc, [](D d) -> T { return {fb::pad(in({1, 2, d[1], d[2]}), {1, 1, 2, 2}, "reflect")}; },
                 [](const std::vector<std::int64_t>& v) { return v[1] > 2; }});   // (reflect: pad below the size)
    c.push_back({"layer_norm", abc, [](D d) -> T { return {at::layer_norm(in({d[0], d[1], 8}), {8})}; }});
    // Factories and indexing.
    c.push_back({"empty", abc, [](D d) -> T { return {fb::empty({d[0], d[1]}, kF)}; }});
    c.push_back({"zeros", abc, [](D d) -> T { return {fb::zeros({d[0], d[1]}, kF)}; }});
    c.push_back({"ones", abc, [](D d) -> T { return {fb::ones({d[0]}, kH)}; }});
    c.push_back({"full", abc, [](D d) -> T { return {fb::full({d[0], d[2]}, 2.0, kF)}; }});
    c.push_back({"randn", abc, [](D d) -> T { return {fb::randn({d[0], d[1]}, kF)}; }});
    c.push_back({"arange", abc, [](D d) -> T { return {fb::arange(d[0] + d[1], kL)}; }});
    c.push_back({"arange2", abc, [](D d) -> T { return {fb::arange(d[1], d[0] + d[1], kF)}; }});
    c.push_back({"index_select", abc, [](D d) -> T {
        return {at::index_select(in({d[0], d[1]}), 0, fb::empty({d[2]}, kL))}; }});
    c.push_back({"embedding", abc, [](D d) -> T { return {at::embedding(in({10, d[1]}), fb::empty({d[0], d[2]}, kL))}; }});
    c.push_back({"index", abc, [](D d) -> T {
        return {at::index(in({d[0], d[1]}), {std::optional<at::Tensor>(fb::empty({d[2]}, kL))})}; }});
    c.push_back({"index_copy_", abc, [](D d) -> T {
        auto t = in({d[0], d[1]}); return {t.index_copy_(0, fb::empty({d[0]}, kL), in({d[0], d[1]}))}; }});
    return c;
}

// The layout a rule left on `t` (formulas), evaluated at `values` (the pool's evaluation at another binding).
struct Concrete {
    std::vector<std::int64_t> sizes, strides;
    std::int64_t offset = 0;
};
// A Dim's formula, read while its trace is alive (a Dim's expression is not readable once its trace ends).
struct Formula {
    plan::ExprId e = plan::kNoExpr;
    std::int64_t constant = 0;
};
Formula formula(const Dim& d) { return d.is_symbolic() ? Formula{d.expr(), 0} : Formula{plan::kNoExpr, d.traced_value()}; }
std::int64_t value_of(const Formula& f, const std::vector<std::int64_t>& values) {
    return f.e == plan::kNoExpr ? f.constant : values.at(f.e);
}
struct LayoutFormula {
    std::vector<Formula> sizes, strides;
    Formula offset;
};

void check_rules(int trials, const std::string& only) {
    int cases_run = 0, compared = 0, skipped = 0;
    for (const auto& k : cases()) {
        if (!only.empty() && k.name.find(only) == std::string::npos) continue;
        ++cases_run;
        std::vector<std::int64_t> a;
        for (int draw = 0; draw < 1000 && (draw == 0 || (k.valid && !k.valid(a))); ++draw) {
            a.clear();
            for (const auto& s : k.symbols) a.push_back(pick(s.lo, s.hi));
        }
        if (k.valid && !k.valid(a)) {
            fail(k.name + ": no valid binding drawn for the trace");
            continue;
        }
        std::optional<plan::PlanTrace> trace;
        trace.emplace("rules_check:" + k.name, 64, false);
        std::vector<Dim> dims;
        for (std::size_t i = 0; i < k.symbols.size(); ++i)
            dims.push_back(trace->declare({k.symbols[i].name, k.symbols[i].lo, k.symbols[i].hi}, a[i]));
        std::vector<at::Tensor> outputs;
        std::vector<LayoutFormula> layouts;
        try {
            outputs = k.run(dims);
            for (const auto& t : outputs) {
                const auto l = trace->layout_of(t);
                LayoutFormula f;
                for (const auto& d : l.sizes) f.sizes.push_back(formula(d));
                for (const auto& d : l.strides) f.strides.push_back(formula(d));
                f.offset = formula(l.offset);
                layouts.push_back(std::move(f));
            }
        } catch (const std::exception& e) {
            if (trace->failure().empty()) trace->fail(e.what());
        }
        // Every case is one the engine's models call: a trace that fails (R1, R2, an operator with no rule, a
        // rule that refuses or throws) is a failure here, though in service it only sends a key to the exact tier.
        if (trace->failure().empty()) trace->finish();   // (finish can fail the trace too: R2 at its end)
        if (!trace->failure().empty()) {
            fail(k.name + ": " + trace->failure());
            continue;
        }
        // Every node the layouts and guards read, evaluated at random other bindings.
        const plan::ExprPool pool = trace->pool();   // (a copy: the trace ends before the reference runs)
        std::vector<plan::ExprId> roots;
        for (const auto& l : layouts) {
            for (const auto& f : l.sizes) if (f.e != plan::kNoExpr) roots.push_back(f.e);
            for (const auto& f : l.strides) if (f.e != plan::kNoExpr) roots.push_back(f.e);
            if (l.offset.e != plan::kNoExpr) roots.push_back(l.offset.e);
        }
        std::vector<plan::ExprId> guard_roots;
        for (const auto& g : trace->guards()) { guard_roots.push_back(g.guard.lhs); guard_roots.push_back(g.guard.rhs); }
        const auto guard_nodes = pool.closure(guard_roots);
        const auto nodes = pool.closure(roots);
        std::vector<plan::GuardRecord> guards = trace->guards();
        trace.reset();   // (the reference runs outside any trace)
        int case_compared = 0;
        for (int t = 0; t < trials; ++t) {
            std::vector<std::int64_t> b;
            for (const auto& s : k.symbols) b.push_back(pick(s.lo, s.hi));
            if (k.valid && !k.valid(b)) { ++skipped; continue; }
            // The guards first, as the template does: a binding one refuses is skipped. A layout formula
            // undefined at a binding every guard allows (a divisor reaching 0, an overflow) is the rule's bug.
            std::vector<std::int64_t> values(pool.size(), 0);
            bool applies = true;
            try {
                pool.evaluate(b, values, guard_nodes);
                for (const auto& g : guards) applies = applies && plan::ExprPool::holds(g.guard, values);
            } catch (const std::exception&) {
                applies = false;   // (a guard's own formula undefined here: refused, as the template's evaluation)
            }
            if (!applies) { ++skipped; continue; }
            try {
                pool.evaluate(b, values, nodes);
            } catch (const std::exception& e) {
                fail(k.name + ": a layout formula is undefined at a binding every guard allows: " + e.what());
                continue;
            }
            std::vector<Dim> plain(b.begin(), b.end());
            std::vector<at::Tensor> reference;
            try {
                reference = k.run(plain);
            } catch (const std::exception& e) {
                fail(k.name + ": LibTorch refused a binding every guard allows: " + e.what());
                continue;
            }
            ++compared;
            ++case_compared;
            if (reference.size() != layouts.size()) {
                fail(k.name + ": " + std::to_string(layouts.size()) + " traced outputs, LibTorch " +
                     std::to_string(reference.size()));
                continue;
            }
            for (std::size_t o = 0; o < layouts.size(); ++o) {
                Concrete expected;
                for (const auto& d : layouts[o].sizes) expected.sizes.push_back(value_of(d, values));
                for (const auto& d : layouts[o].strides) expected.strides.push_back(value_of(d, values));
                expected.offset = value_of(layouts[o].offset, values);
                const auto& r = reference[o];
                const bool sizes_ok = expected.sizes == r.sizes().vec();
                // (strides of a size-1 dimension are not observable: compared only where the size exceeds 1)
                bool strides_ok = expected.strides.size() == static_cast<std::size_t>(r.dim());
                for (std::int64_t i = 0; strides_ok && i < r.dim(); ++i)
                    strides_ok = r.size(i) <= 1 || expected.strides[static_cast<std::size_t>(i)] == r.stride(i);
                const bool offset_ok = r.numel() == 0 || expected.offset == r.storage_offset();
                if (!sizes_ok || !strides_ok || !offset_ok) {
                    std::string text = k.name + " output " + std::to_string(o) + " at (";
                    for (const auto v : b) text += std::to_string(v) + ",";
                    text += "): rule sizes " + c10::str(c10::IntArrayRef(expected.sizes)) + " strides " +
                            c10::str(c10::IntArrayRef(expected.strides)) + " offset " + std::to_string(expected.offset) +
                            ", LibTorch " + c10::str(r.sizes()) + " " + c10::str(r.strides()) + " " +
                            std::to_string(r.storage_offset());
                    fail(text);
                    break;
                }
            }
        }
        // (a rule that pins its sizes, or guards every other binding away, would otherwise pass unseen)
        if (case_compared == 0) fail(k.name + ": no binding compared (every one refused by a guard)");
    }
    std::printf("rules: %d cases, %d comparisons, %d skipped (a guard or the case's precondition)\n", cases_run, compared, skipped);
}

// ---------------------------------------------------------------------------------------------------------------
// 2. Expressions

struct Tree {
    enum Op { Const, Sym, Add, Sub, Mul, Div, Ceil, Mod, Min, Max } op;
    std::int64_t k = 0;
    std::vector<Tree> kids;
};

Tree random_tree(int depth, bool positive) {
    if (depth == 0 || pick(0, 3) == 0) {
        if (positive || pick(0, 1)) return pick(0, 1) ? Tree{Tree::Sym, pick(0, 2), {}} : Tree{Tree::Const, pick(1, 7), {}};
        return Tree{Tree::Const, pick(-5, 7), {}};
    }
    // (a divisor is kept positive: a symbol, a positive constant, or a sum of such)
    const auto op = positive ? static_cast<Tree::Op>(pick(0, 1) ? Tree::Add : Tree::Max)
                             : static_cast<Tree::Op>(pick(Tree::Add, Tree::Max));
    if (op == Tree::Div || op == Tree::Ceil || op == Tree::Mod)
        return Tree{op, 0, {random_tree(depth - 1, false), random_tree(depth - 1, true)}};
    return Tree{op, 0, {random_tree(depth - 1, positive), random_tree(depth - 1, positive)}};
}

std::int64_t floor_div_ref(std::int64_t a, std::int64_t b) { return a / b - ((a % b != 0) && ((a < 0) != (b < 0))); }

std::int64_t reference(const Tree& t, const std::int64_t* s) {
    switch (t.op) {
        case Tree::Const: return t.k;
        case Tree::Sym: return s[t.k];
        default: break;
    }
    const auto a = reference(t.kids[0], s), b = reference(t.kids[1], s);
    switch (t.op) {
        case Tree::Add: return a + b;
        case Tree::Sub: return a - b;
        case Tree::Mul: return a * b;
        case Tree::Div: return floor_div_ref(a, b);
        case Tree::Ceil: return floor_div_ref(a + b - 1, b);
        case Tree::Mod: return a - floor_div_ref(a, b) * b;
        case Tree::Min: return std::min(a, b);
        case Tree::Max: return std::max(a, b);
        default: throw std::logic_error("tree op");
    }
}

plan::ExprId build(plan::ExprPool& pool, const Tree& t) {
    switch (t.op) {
        case Tree::Const: return pool.constant(t.k);
        case Tree::Sym: return pool.symbol(static_cast<std::uint32_t>(t.k));
        default: break;
    }
    const auto a = build(pool, t.kids[0]), b = build(pool, t.kids[1]);
    switch (t.op) {
        case Tree::Add: return pool.add(a, b);
        case Tree::Sub: return pool.sub(a, b);
        case Tree::Mul: return pool.mul(a, b);
        case Tree::Div: return pool.floordiv(a, b);
        case Tree::Ceil: return pool.ceildiv(a, b);
        case Tree::Mod: return pool.mod(a, b);
        case Tree::Min: return pool.min(a, b);
        case Tree::Max: return pool.max(a, b);
        default: throw std::logic_error("tree op");
    }
}

void check_expressions(int trials) {
    int trees = 0, guards = 0;
    for (int t = 0; t < trials * 20; ++t) {
        plan::ExprPool pool;
        // three symbols, small ranges, one with a modulus
        const plan::SymbolInfo infos[3] = {{"x", 2, 9}, {"y", 2, 8, 2, 0}, {"z", 2, 6}};   // (S3: lo >= 2)
        for (const auto& info : infos) pool.add_symbol(info);
        const auto ta = random_tree(4, false), tb = random_tree(4, false);
        const auto ea = build(pool, ta), eb = build(pool, tb);
        const auto range = pool.range(ea);
        const auto modular = pool.modular(ea);
        const plan::Relation rel = static_cast<plan::Relation>(pick(0, 5));
        const plan::Guard guard{ea, eb, rel};
        const auto truth = pool.prove(guard);
        const std::vector<plan::ExprId> roots{ea, eb};
        const auto nodes = pool.closure(roots);
        bool ever = false, always = true;
        ++trees;
        // (every binding the symbols' facts allow: from lo, stepping by the modulus from the first matching value)
        const auto first = [](const plan::SymbolInfo& f) {
            auto v = f.lo;
            while (f.modulus > 1 && floor_div_ref(v, f.modulus) * f.modulus + f.residue != v) ++v;
            return v;
        };
        const auto step = [](const plan::SymbolInfo& f) { return std::max<std::int64_t>(f.modulus, 1); };
        for (std::int64_t x = first(infos[0]); x <= infos[0].hi; x += step(infos[0]))
            for (std::int64_t y = first(infos[1]); y <= infos[1].hi; y += step(infos[1]))
                for (std::int64_t z = first(infos[2]); z <= infos[2].hi; z += step(infos[2])) {
                    const std::int64_t s[3] = {x, y, z};
                    std::vector<std::int64_t> values(pool.size(), 0);
                    pool.evaluate(std::span<const std::int64_t>(s, 3), values, nodes);
                    const auto va = reference(ta, s), vb = reference(tb, s);
                    const auto at = [&](plan::ExprId e) { return e == plan::kNoExpr ? 0 : values[e]; };
                    if (at(ea) != va || at(eb) != vb) {
                        fail("expression " + pool.to_string(ea) + " / " + pool.to_string(eb) + " at (" +
                             std::to_string(x) + "," + std::to_string(y) + "," + std::to_string(z) + "): pool " +
                             std::to_string(at(ea)) + "," + std::to_string(at(eb)) + " reference " +
                             std::to_string(va) + "," + std::to_string(vb));
                        goto next_tree;
                    }
                    if (va < range.lo || va > range.hi)
                        fail("range of " + pool.to_string(ea) + " [" + std::to_string(range.lo) + ", " +
                             std::to_string(range.hi) + "] misses " + std::to_string(va));
                    if (modular.modulus == 0 ? va != modular.residue
                                             : modular.modulus > 1 &&
                                                   va - floor_div_ref(va, modular.modulus) * modular.modulus != modular.residue)
                        fail("modular fact of " + pool.to_string(ea) + " (" + std::to_string(modular.modulus) + ", " +
                             std::to_string(modular.residue) + ") misses " + std::to_string(va));
                    const bool holds = plan::ExprPool::holds(guard, values);
                    ever = ever || holds;
                    always = always && holds;
                }
        ++guards;
        if (truth == plan::Truth::True && !always)
            fail("prove: True for a guard that fails: " + pool.to_string(ea) + " rel " + std::to_string(int(rel)) +
                 " " + pool.to_string(eb));
        if (truth == plan::Truth::False && ever)
            fail("prove: False for a guard that holds: " + pool.to_string(ea) + " rel " + std::to_string(int(rel)) +
                 " " + pool.to_string(eb));
    next_tree:;
    }
    std::printf("expressions: %d trees at every binding, %d guards proved\n", trees, guards);
    // min / max fold where the operands' ranges decide them (E60's audit: arange's max(0, end - start) of a positive
    // length is the length, so a view of the gathered piece compares the same node as its target)
    plan::ExprPool pool;
    const auto x = pool.symbol(pool.add_symbol({"x", 2, 9})), top = pool.symbol(pool.add_symbol({"top", 2, 6}));
    const auto zero = pool.constant(0), one = pool.constant(1), big = pool.constant(100);
    const auto length = pool.ceildiv(pool.sub(pool.add(top, x), top), one);
    if (length != x) fail("expressions: (top + x) - top over 1 is not x itself");
    if (pool.max(zero, length) != x) fail("expressions: max(0, x) did not fold to x (x >= 2)");
    if (pool.min(x, big) != x || pool.max(big, x) != big) fail("expressions: min / max against a larger constant");
    if (pool.min(x, one) != one) fail("expressions: min(x, 1) did not fold to 1 (x >= 2)");
    if (pool.max(x, top) == x || pool.max(x, top) == top) fail("expressions: max of overlapping ranges folded");
    std::printf("expressions: the range folds of min / max hold\n");
}

// ---------------------------------------------------------------------------------------------------------------
// 3. Safety

void check_safety() {
    int checks = 0;
    // (a) A layout made wrong on purpose is caught by R1 at the next operator.
    {
        plan::PlanTrace trace("safety:r1", 64, false);
        const auto n = trace.declare({"n", 2, 64}, 6);
        auto x = fb::empty({n, 4}, kF);
        auto wrong = trace.layout_of(x);
        wrong.sizes[0] = n + 1;   // (the rule's world disagrees with LibTorch's)
        trace.set_layout(x, wrong);
        try { (void)at::relu(x); } catch (const std::exception&) {}
        ++checks;
        if (trace.failure().rfind("R1", 0) != 0) fail("safety: a wrong layout was not caught by R1 (" + trace.failure() + ")");
    }
    // (b) An operator with no rule fails the trace: no template, the exact tier.
    {
        plan::PlanTrace trace("safety:no_rule", 64, false);
        const auto n = trace.declare({"n", 2, 64}, 6);
        auto x = fb::empty({n, 4}, kF);
        // (erf: a structured operator with a stock Meta kernel and, on purpose, no plan rule: none is called)
        try { (void)at::erf(x); } catch (const std::exception&) {}
        ++checks;
        if (trace.failure().empty()) fail("safety: an operator with no rule (aten::erf) left the trace templatable");
    }
    // (c) A size read as a plain number is a guard a different binding fails, and the template refuses it.
    for (const bool through_value : {false, true}) {
        plan::PlanTrace trace("safety:plain", 64, false);
        const auto n = trace.declare({"n", 2, 64}, 6);
        auto x = fb::empty({n, 4}, kF);
        const std::int64_t plain = through_value ? fb::dim(x, 0).value() : fb::raw_size(x, 0);
        // (a loop whose count was read as a plain number: unchecked, were the read not a guard)
        for (std::int64_t i = 0; i < plain; ++i) x = at::relu(x);
        trace.finish();
        ++checks;
        bool pinned = false;
        const auto& pool = trace.pool();
        for (const auto& g : trace.guards()) {
            std::vector<plan::ExprId> roots{g.guard.lhs, g.guard.rhs};
            const auto nodes = pool.closure(roots);
            std::vector<std::int64_t> values(pool.size(), 0);
            const std::int64_t other = 7;
            pool.evaluate(std::span<const std::int64_t>(&other, 1), values, nodes);
            pinned = pinned || !plan::ExprPool::holds(g.guard, values);
        }
        const char* how = through_value ? "Dim::value()" : "raw_size";
        if (!pinned) {
            fail(std::string("safety: a size read through ") + how + " records no guard that n = 7 fails");
            continue;
        }
        try {
            const auto variant = plan::PlanVariant::compile(trace, {});
            const std::int64_t same = 6;   // (the positive control: the traced value is answered)
            if (!variant->evaluate(std::span<const std::int64_t>(&same, 1), -1).applies)
                fail(std::string("safety: the ") + how + " template refused the binding it was traced at");
            const std::int64_t other = 7;
            const auto result = variant->evaluate(std::span<const std::int64_t>(&other, 1), -1);
            ++checks;
            if (result.applies || !result.failed_guard)
                fail(std::string("safety: a template whose size was read through ") + how + " answered n = 7");
        } catch (const std::exception& e) {
            fail(std::string("safety: compiling the ") + how + " trace threw: " + e.what());
        }
    }
    // (d) A size read past every accessor (x.sizes(): no guard, no formula; plan_size_check refuses it in src/,
    // so this is the read that check would miss) is caught at run time. The template applies at any binding with
    // the traced number frozen in. R4 (compare_plans) refuses an answer UNDER the trace's and accepts one over by
    // at most 32 MiB (over is safe), so: traced small and asked larger, R4 refuses; traced large and asked
    // smaller, R4 accepts the safe over-answer, and the binding that would be under (larger than every verified
    // value) is outside R3's verified range, so the cache traces it in full (r3_missing) and R4 refuses it
    // there. The accessor's read is the positive control: R4 finds nothing at any of them.
    {
        // One trace at n = value: x [n, 1024] read for its row count, y [rows, 1024] made from it, y the output.
        struct Traced { std::shared_ptr<plan::PlanVariant> variant; std::vector<foxburrow::StageResourcePlan> plans;
                        std::size_t nonzero = 0; };
        const auto traced = [](std::int64_t value, bool raw) {
            Traced out;
            plan::PlanTrace trace("safety:r3", 64, false);
            const auto n = trace.declare({"n", 2, 64}, value);
            foxburrow::StageResourcePlan plan;
            std::vector<plan::PlanDraft> drafts{fb::draft_of(plan)};
            {
                foxburrow::MetaAllocationTraceScope scope(64);
                const auto x = fb::empty({n, 1024}, kF);
                const auto y = raw ? at::empty({x.sizes()[0], 1024}, kF) : fb::empty({fb::dim(x, 0), 1024}, kF);
                fb::finish_trace(drafts.front(), scope, {y});
            }
            trace.finish();
            out.nonzero = trace.skipped_nonzero();
            for (const auto& a : trace.allocations()) out.nonzero += a.asked > 0 ? 1 : 0;
            out.plans.push_back(drafts.front().plan);
            out.variant = plan::PlanVariant::compile(trace, std::move(drafts));
            return out;
        };
        // R4 at `asked` for the template traced at `at`: empty when it accepts.
        const auto r4 = [&](std::int64_t at, std::int64_t asked, bool raw) -> std::string {
            const auto t = traced(at, raw);
            const auto answer = t.variant->evaluate(std::span<const std::int64_t>(&asked, 1), -1);
            if (!answer.applies) throw std::runtime_error("the template refused n = " + std::to_string(asked) + " (" +
                                                          answer.reason + ")");
            const auto fresh = traced(asked, raw);
            return plan::compare_plans(answer.plans, fresh.plans, answer.nonzero_allocations, fresh.nonzero);
        };
        for (const bool raw : {true, false}) {
            const std::string how = raw ? "x.sizes()" : "fb::dim";
            try {
                ++checks;
                const auto up = r4(6, 40, raw), down = r4(40, 6, raw), past = r4(40, 64, raw);
                if (raw) {
                    if (up.empty()) fail("safety: x.sizes() traced at 6 answered n = 40 and R4 found nothing");
                    if (!down.empty()) fail("safety: R4 refused x.sizes()'s safe over-answer at n = 6: " + down);
                    if (past.empty()) fail("safety: x.sizes() traced at 40 answered n = 64 and R4 found nothing");
                } else {
                    for (const auto* d : {&up, &down, &past})
                        if (!d->empty()) fail("safety: R4 refused the fb::dim template: " + *d);
                }
            } catch (const std::exception& e) {
                fail("safety: the " + how + " R3/R4 case threw: " + e.what());
            }
        }
    }
    // (e) A library operator whose weight the stage computes (E18: the regional mask blur's gaussian, 2r + 1 taps
    // with r a formula of the latent): the convolution use must take the weight's sizes as the trace knows them.
    // As constants, the template traced at n = 8 prepares a 17-tap convolution at every n, and its answer at
    // n = 20 differs from the trace's (compute, and the cuDNN geometry the run would not find). Traced at 8 and
    // at 20, each template must pass R4 against a fresh trace at the other's size, and its compute must be the
    // convolution's own, 2 x n x 8 x (2n + 1) (a stride-1 unpadded [1,1,3n,8] by [1,1,2n+1,1]). The real
    // preparer needs the daemon's managed arena, which this host tool has none of (plan_eval_bench): a stand-in
    // reads the use's geometry as prepare_convolution_use does and answers its output and compute from it,
    // touching no card.
    {
        struct StandIn {
            plan::UsePreparer previous;
            StandIn() {
                previous = plan::replace_operator_preparer("convolution", [](int, std::span<const std::int64_t> g,
                                                                             std::span<const std::int64_t> f) {
                    // geometry [rank, input sizes, strides, offset, weight sizes, strides, offset]; flags
                    // [transposed, groups, ..., stride, padding, dilation, output padding] (one per spatial axis).
                    // Checked as prepare_convolution_use checks them; a forward convolution only (a transposed
                    // one's output is not this formula: refused, not answered wrong).
                    if (g.empty()) throw std::invalid_argument("stand-in convolution: empty geometry");
                    const auto rank = static_cast<std::size_t>(g[0]);
                    if (rank < 3 || rank > 5 || g.size() != 1 + 4 * rank + 2 || f.size() != 6 + 4 * (rank - 2))
                        throw std::invalid_argument("stand-in convolution: malformed geometry");
                    if (f[0] != 0) throw std::invalid_argument("stand-in convolution: transposed is not modelled");
                    if (f[1] <= 0) throw std::invalid_argument("stand-in convolution: groups must be positive");
                    for (std::size_t d = 0; d < rank - 2; ++d)
                        if (f[6 + d] <= 0) throw std::invalid_argument("stand-in convolution: stride must be positive");
                    const auto dims = rank - 2;
                    const auto groups = f[1];
                    double output = static_cast<double>(g[1]) * static_cast<double>(g[2 + 2 * rank]), kernel = 1;
                    for (std::size_t d = 0; d < dims; ++d) {
                        const auto in = g[3 + d], k = g[4 + 2 * rank + d];
                        const auto stride = f[6 + d], pad = f[6 + dims + d], dilation = f[6 + 2 * dims + d];
                        const auto side = (in + 2 * pad - dilation * (k - 1) - 1) / stride + 1;
                        // (a kernel larger than the padded input: what a constant weight from a larger traced size
                        //  makes, so named)
                        if (side <= 0)
                            throw std::invalid_argument("stand-in convolution: a " + std::to_string(k) +
                                                        "-tap kernel over " + std::to_string(in) +
                                                        " (its weight taken as a constant?)");
                        output *= static_cast<double>(side);
                        kernel *= static_cast<double>(k);
                    }
                    plan::PreparedUse use;
                    use.invocations = 1;
                    use.compute_operations = 2.0 * output * static_cast<double>(g[2] / groups) * kernel;
                    return use;
                });
            }
            ~StandIn() {
                try {
                    plan::replace_operator_preparer("convolution", std::move(previous));
                } catch (const std::exception& e) {   // (unreachable: the constructor's swap found the kind)
                    std::fprintf(stderr, "safety: the convolution preparer was not restored: %s\n", e.what());
                    std::abort();
                }
            }
        } stand_in;
        struct Traced { std::shared_ptr<plan::PlanVariant> variant; std::vector<foxburrow::StageResourcePlan> plans;
                        std::size_t nonzero = 0; };
        const auto traced = [](std::int64_t value) {
            Traced out;
            plan::PlanTrace trace("safety:conv_weight", 64, false);
            const auto n = trace.declare({"n", 4, 32}, value);
            foxburrow::StageResourcePlan plan;
            std::vector<plan::PlanDraft> drafts;
            {
                foxburrow::MetaOperatorPlanningScope operators(0, plan, std::size_t{256} << 20);
                foxburrow::MetaAllocationTraceScope scope(64);
                const auto k = n * 2 + 1;
                const auto weight = fb::view(fb::arange(k, kF), {1, 1, k, 1});
                const auto y = at::conv2d(fb::empty({1, 1, n * 3, 8}, kF), weight);
                drafts.push_back(fb::draft_of(plan));
                fb::finish_trace(drafts.front(), scope, {y});
            }
            trace.finish();
            out.nonzero = trace.skipped_nonzero();
            for (const auto& a : trace.allocations()) out.nonzero += a.asked > 0 ? 1 : 0;
            out.plans.push_back(drafts.front().plan);
            out.variant = plan::PlanVariant::compile(trace, std::move(drafts));
            return out;
        };
        for (const auto [at, asked] : {std::pair<std::int64_t, std::int64_t>{8, 20}, {20, 8}}) {
            try {
                ++checks;
                const auto t = traced(at);
                const auto answer = t.variant->evaluate(std::span<const std::int64_t>(&asked, 1), 0);
                const auto expected = 2.0 * static_cast<double>(asked * 8 * (2 * asked + 1));
                if (!answer.applies) {
                    fail("safety: the computed-weight convolution traced at " + std::to_string(at) + " refused n = " +
                         std::to_string(asked) + " (" + answer.reason + ")");
                    continue;
                }
                const auto fresh = traced(asked);
                if (const auto d = plan::compare_plans(answer.plans, fresh.plans, answer.nonzero_allocations,
                                                         fresh.nonzero);
                    !d.empty())
                    fail("safety: the computed-weight convolution traced at " + std::to_string(at) + " answered n = " +
                         std::to_string(asked) + " unlike its trace: " + d);
                else if (answer.plans.empty() || plan::work_differs(answer.plans.front().compute_operations, expected))
                    fail("safety: the computed-weight convolution traced at " + std::to_string(at) + " answered n = " +
                         std::to_string(asked) + " with compute " +
                         std::to_string(answer.plans.empty() ? 0.0 : answer.plans.front().compute_operations) +
                         ", the convolution's is " + std::to_string(expected) + " (its weight taken as a constant?)");
            } catch (const std::exception& e) {
                fail(std::string("safety: the computed-weight convolution case threw: ") + e.what());
            }
        }
    }
    // (f) R3's symbol rule (E19): a verified value is covered; another inside the verified range once two values
    // are verified; outside the range never; a symbol with one legal value needs only it. Each case, read and
    // unread alike, against what r3_symbol_missing says.
    {
        plan::SymbolInfo wide{"w", 2, 4096, 8, 0};      // every multiple of 8 in [8, 4096]
        plan::SymbolInfo single{"s", 16, 16, 1, 0};     // one legal value
        struct Case { const char* what; std::set<std::int64_t> seen; std::int64_t binding; const plan::SymbolInfo* sym;
                      bool covered; };
        const Case cases[] = {
            {"nothing verified", {}, 512, &wide, false},
            {"the one verified value", {512}, 512, &wide, true},
            {"a second value, one verified", {512}, 640, &wide, false},
            {"inside the range of two", {512, 1024}, 768, &wide, true},
            {"a verified value of two", {512, 1024}, 1024, &wide, true},
            {"below the range of two", {512, 1024}, 256, &wide, false},
            {"above the range of two", {512, 1024}, 2048, &wide, false},
            {"a symbol's only legal value, unverified", {}, 16, &single, false},
            {"a symbol's only legal value, verified", {16}, 16, &single, true},
        };
        for (const bool read : {true, false})
            for (const auto& c : cases) {
                ++checks;
                const auto why = plan::r3_symbol_missing(c.seen, c.binding, *c.sym, read);
                if (why.empty() != c.covered)
                    fail(std::string("safety: R3's rule, ") + c.what + (read ? "" : " (unread)") + ": " +
                         (why.empty() ? "covered" : "not covered (" + why.why + ")") + ", expected " +
                         (c.covered ? "covered" : "not covered"));
            }
        ++checks;
        if (plan::r3_values_needed(wide) != plan::kR3Values || plan::r3_values_needed(single) != 1)
            fail("safety: R3's value count is not min(kR3Values, the legal values)");
    }
    std::printf("safety: %d checks\n", checks);
}

// ---------------------------------------------------------------------------------------------------------------
// 4. Step loops (Remaining work 9, Q-D; A4): every sampler's step loop is an fb::plan_repeat whose settled middle
// passes the replay skips, so a template's evaluation costs the same at 80 steps as at 40. Each stage is traced on
// Meta into a graph pool (as the UNet's forwards are) with the step count a symbol (PlanRepeatCount, as
// sdxl_resource_plan binds it), compiled at 40 steps and evaluated at every count from the least its step loop
// serves to 48, and at 80; each answer must equal a fresh trace at that count exactly (compare_plans, 0 bytes
// over), the 80-step replay must skip passes and cost at most 1.1x the 40-step one. Beside the samplers (stand-in
// denoiser), loops built to settle into cycles (DECISION PERIODIC SETTLE): a ping-pong (a free slot half again the
// result's size: the best fit alternates, period 2, as SDXL DPM++ 2M's did on glucose, round 34), the same with
// an allocation kept by every pass (live rises each pass: copies from the pass of each phase), a rotation through
// three slots (period 3), and a ping-pong nested in an outer step loop; each must skip by cycles (replay_cycled).
// And loops whose last passes' results are freed after them (DECISION ESCAPE TAIL): "escape 4" must be decided
// again with a tail of 4 (its natural tail is 0) and serve every count; "escape 5" (an escaping pass past the
// tail's reach) must keep its middle and stay pinned to its traced count, exact there.

void check_step_loops() {
    using foxburrow::Sampler;
    using Stage = std::function<at::Tensor(const at::Tensor& x)>;
    struct Traced { std::shared_ptr<plan::PlanVariant> variant; std::vector<foxburrow::StageResourcePlan> plans;
                    std::size_t nonzero = 0; };
    const auto trace_at = [](const std::string& name, const Stage& stage, std::int64_t steps) {
        Traced out;
        plan::PlanTrace trace("steps:" + name, 64, false);
        const auto n = trace.declare({"n", 8, 64}, 32);
        const auto count = trace.declare({"steps", 2, 128}, steps);   // (a symbol's floor, S3: one step is a key field, PlanRequest::size)
        foxburrow::StageResourcePlan plan;
        std::vector<plan::PlanDraft> drafts{fb::draft_of(plan)};
        {
            foxburrow::MetaAllocationTraceScope scope(64, true);
            const fb::PlanRepeatCount bound("sampler_steps", count);
            const auto x = fb::empty({1, 4, n * 8, n * 8}, kF);
            fb::finish_trace(drafts.front(), scope, {stage(x)});
        }
        trace.finish();
        out.nonzero = trace.skipped_nonzero();
        for (const auto& a : trace.allocations()) out.nonzero += a.asked > 0 ? 1 : 0;
        out.plans.push_back(drafts.front().plan);
        out.variant = plan::PlanVariant::compile(trace, std::move(drafts));
        return out;
    };
    // (a stage's step count, read the way the samplers read theirs: the loop takes the bound symbol)
    // (`cycles`: must skip by cycles; `tail`: the step loop's tail it must be decided with, when set; `pinned`:
    //  must keep a middle and serve its traced count only)
    struct StepStage { std::string name; std::function<at::Tensor(const at::Tensor&, std::int64_t)> run; bool cycles;
                       std::int64_t tail = -1; bool pinned = false; };
    std::vector<StepStage> stages;
    for (const auto sampler : {Sampler::EulerA, Sampler::Euler, Sampler::Heun, Sampler::DPMPP_2M,
                               Sampler::DPMPP_2M_SDE, Sampler::DPMPP_SDE, Sampler::DPMPP_2S_A, Sampler::UniPC,
                               Sampler::DDIM})
        stages.push_back({foxburrow::to_string(sampler), [sampler](const at::Tensor& x, std::int64_t steps) {
            // (a real, decreasing sigma trajectory ending on 0, as the families build it)
            const auto sigmas = at::cat({at::linspace(10.0, 0.1, steps, at::kFloat), at::zeros({1}, at::kFloat)});
            const foxburrow::DenoiseFn denoise = [](const at::Tensor& v, double sigma) {
                return (v * (1.0 / (1.0 + sigma))) + v;
            };
            return foxburrow::sample(sampler, x, sigmas, denoise, nullptr, 0.0);
        }, false});
    // (each made after its result's first slot, so the result does not take them: pass 1's result takes the
    //  larger free slot and frees the first, pass 2's takes the first back, ...)
    const auto larger = [](const at::Tensor& like, std::int64_t channels) {
        const auto t = fb::empty({1, channels, fb::dim(like, 2), fb::dim(like, 3)}, kF);
    };
    stages.push_back({"ping-pong", [larger](const at::Tensor& x, std::int64_t steps) {
        auto y = x * 2.0;
        larger(x, 6);
        fb::plan_repeat("sampler_steps", plan::Dim(steps), [&](std::int64_t) { y = y * 2.0; });
        return y;
    }, true});
    stages.push_back({"ping-pong kept", [larger](const at::Tensor& x, std::int64_t steps) {
        auto y = x * 2.0;
        larger(x, 6);
        // (one allocation a pass held past the loop, larger than either slot y alternates between, so it takes a
        //  new slot each pass and the ping-pong goes on beneath it; the list freed after the loop, by a range)
        std::vector<at::Tensor> kept;
        fb::plan_repeat("sampler_steps", plan::Dim(steps), [&](std::int64_t) {
            y = y * 2.0;
            kept.push_back(fb::empty({1, 8, fb::dim(x, 2), fb::dim(x, 3)}, kF));
        });
        auto out = y * 2.0;
        kept.clear();
        return out;
    }, true});
    stages.push_back({"rotate three", [](const at::Tensor& x, std::int64_t steps) {
        // (two results live across a pass, three slots of three sizes: each pass's result takes the one free
        //  slot and frees the oldest, so the slot sizes come round every three passes)
        auto cur = x * 2.0;
        { const auto a = fb::empty({1, 5, fb::dim(x, 2), fb::dim(x, 3)}, kF);
          const auto b = fb::empty({1, 6, fb::dim(x, 2), fb::dim(x, 3)}, kF); }
        at::Tensor prev;
        fb::plan_repeat("sampler_steps", plan::Dim(steps), [&](std::int64_t) {
            auto next = cur * 2.0;
            prev = cur;
            cur = next;
        });
        return cur + prev;
    }, true});
    stages.push_back({"nested ping-pong", [larger](const at::Tensor& x, std::int64_t steps) {
        auto y = x * 2.0;
        larger(x, 6);
        fb::plan_repeat("sampler_steps", plan::Dim(steps), [&](std::int64_t) {
            fb::plan_repeat("inner", plan::Dim(12), [&](std::int64_t) { y = y * 2.0; });
        });
        return y;
    }, true});
    // (a ring of the last `keep` results, freed after the loop: its last `keep` passes' allocations escape it;
    //  up to 4 the compiler holds them in the tail (DECISION ESCAPE TAIL), 5 stays pinned to the traced count)
    for (const std::int64_t keep : {4, 5})
        stages.push_back({"escape " + std::to_string(keep), [keep](const at::Tensor& x, std::int64_t steps) {
            auto y = x * 2.0;
            std::deque<at::Tensor> ring;
            fb::plan_repeat("sampler_steps", plan::Dim(steps), [&](std::int64_t) {
                y = y * 2.0;
                ring.push_back(y);
                if (static_cast<std::int64_t>(ring.size()) > keep) ring.pop_front();
            });
            auto out = y * 2.0;
            ring.clear();
            return out;
        }, false, keep > 4 ? -1 : keep, keep > 4});
    for (const auto& st : stages) {
        try {
            const Stage traced40 = [&](const at::Tensor& x) { return st.run(x, 40); };
            const auto compiled = trace_at(st.name, traced40, 40);
            std::string loops;   // (the step loop's structure, printed beside the counts)
            for (std::size_t l = 0; l < compiled.variant->program().loops.size(); ++l) {
                const auto& loop = compiled.variant->program().loops[l];
                if (loop.name != "sampler_steps") continue;
                loops += " [head " + std::to_string(loop.head) + (loop.has_middle ? " middle" : " no middle") +
                         " tail " + std::to_string(loop.tail) + " reach " +
                         std::to_string(compiled.variant->loop_reach().at(l)) + "]";
            }
            std::size_t step_loops = 0;   // (the structural checks below must not pass for want of the loop)
            for (const auto& loop : compiled.variant->program().loops) {
                if (loop.name != "sampler_steps") continue;
                ++step_loops;
                if (st.tail >= 0 && static_cast<std::int64_t>(loop.tail) != st.tail)
                    fail("step loops: " + st.name + " decided with tail " + std::to_string(loop.tail) + ", not " +
                         std::to_string(st.tail));
                // (a middle, yet its traced count only: pinned by a free, not by a loop that never repeats)
                if (st.pinned && (!loop.has_middle || loop.count_lo != 40 || loop.count_hi != 40))
                    fail("step loops: " + st.name + " is not pinned with a middle");
            }
            if (step_loops == 0) fail("step loops: " + st.name + " compiled no sampler_steps loop");
            if (st.pinned) {
                // (refused past its traced count, exact at it)
                for (const std::int64_t count : {40, 41}) {
                    const std::int64_t bindings[2] = {32, count};
                    const auto result = compiled.variant->evaluate(bindings, -1);
                    if (result.applies != (count == 40))
                        fail("step loops: " + st.name + (count == 40 ? " refused its traced count: " + result.reason
                                                                     : std::string(" served 41 steps; it must pin")));
                    if (count != 40 || !result.applies) continue;
                    const auto differs =
                        plan::compare_plans(result.plans, compiled.plans, result.nonzero_allocations, compiled.nonzero,
                                            plan::PlanComparison{"replay", "trace", 0});
                    if (!differs.empty()) fail("step loops: " + st.name + " at 40 steps: " + differs);
                }
                std::printf("step loops: %-16s pinned to its traced count%s\n", st.name.c_str(), loops.c_str());
                continue;
            }
            // Every count from the least the step loop serves to 48, and 80: each exact against a fresh trace.
            // (From the loop's own floor, the head and the tail with no middle pass between: E20. Below
            // kLeastRequired steps a count the template refuses, or the sampler itself cannot run, is said
            // and passed over; one the template ANSWERS must equal its trace like any other.)
            constexpr std::int64_t kLeastRequired = 8;
            std::int64_t least = 40;
            for (const auto& loop : compiled.variant->program().loops)
                if (loop.name == "sampler_steps") least = std::max<std::int64_t>(2, std::min(least, loop.count_lo));
            std::vector<std::int64_t> counts;
            for (auto c = least; c <= 48; ++c) counts.push_back(c);
            counts.push_back(80);
            std::map<std::int64_t, plan::EvaluationResult> answered;
            std::size_t settle_compared = 0;
            for (const auto count : counts) {
                const std::int64_t bindings[2] = {32, count};
                auto result = compiled.variant->evaluate(bindings, -1);
                if (!result.applies) {
                    if (count < kLeastRequired)
                        std::printf("step loops: %-16s refuses %lld steps (%s)\n", st.name.c_str(),
                                    static_cast<long long>(count), result.reason.c_str());
                    else
                        fail("step loops: " + st.name + " refused " + std::to_string(count) + " steps: " + result.reason);
                    continue;
                }
                const Stage fresh_stage = [&](const at::Tensor& x) { return st.run(x, count); };
                std::optional<decltype(trace_at(st.name, fresh_stage, count))> fresh_trace;
                try {
                    fresh_trace.emplace(trace_at(st.name, fresh_stage, count));
                } catch (const std::exception& e) {
                    if (count >= kLeastRequired) throw;
                    std::printf("step loops: %-16s does not run %lld steps (%s)\n", st.name.c_str(),
                                static_cast<long long>(count), e.what());
                    continue;
                }
                const auto& fresh = *fresh_trace;
                const auto differs = plan::compare_plans(result.plans, fresh.plans, result.nonzero_allocations,
                                                         fresh.nonzero, plan::PlanComparison{"replay", "trace", 0});
                if (!differs.empty())
                    fail("step loops: " + st.name + " at " + std::to_string(count) + " steps: " + differs);
                // (the settle check's replay, E19: every pass run, none skipped, the same answer as the skipping one)
                const auto unskipped = compiled.variant->evaluate(bindings, -1, nullptr, nullptr, false);
                if (!unskipped.applies || unskipped.replay_skipped != 0 || unskipped.replay_cycled != 0)
                    fail("step loops: " + st.name + " at " + std::to_string(count) +
                         " steps: the unskipped replay did not apply or skipped passes");
                else if (const auto settle = plan::compare_plans(result.plans, unskipped.plans, result.nonzero_allocations,
                                                                 unskipped.nonzero_allocations,
                                                                 plan::PlanComparison{"skipping", "unskipped", 0});
                         !settle.empty())
                    fail("step loops: " + st.name + " at " + std::to_string(count) + " steps, settle check: " + settle);
                else if (result.replay_skipped > 0)
                    ++settle_compared;   // (a skip compared with a run: the counts the settle check says something at)
                answered.emplace(count, std::move(result));
            }
            // (40 and 80 are always asked: least <= 40, 80 appended; a refusal of either failed above)
            if (!answered.count(40) || !answered.count(80)) continue;
            const auto& at40 = answered.at(40);
            const auto& at80 = answered.at(80);
            if (settle_compared == 0) fail("step loops: " + st.name + ": the settle check compared no skipping answer");
            std::printf("step loops: %-16s replay ops %6llu at 40, %6llu at 80, skipped %llu, by cycles %llu at 80; "
                        "exact at %lld-48 and 80, settle check at %zu counts%s\n", st.name.c_str(),
                        static_cast<unsigned long long>(at40.replay_ops),
                        static_cast<unsigned long long>(at80.replay_ops),
                        static_cast<unsigned long long>(at80.replay_skipped),
                        static_cast<unsigned long long>(at80.replay_cycled), static_cast<long long>(least),
                        settle_compared, loops.c_str());
            if (at80.replay_skipped == 0) fail("step loops: " + st.name + " skipped no pass at 80 steps");
            if (static_cast<double>(at80.replay_ops) > 1.1 * static_cast<double>(at40.replay_ops))
                fail("step loops: " + st.name + "'s replay grows with the steps (" + std::to_string(at40.replay_ops) +
                     " ops at 40, " + std::to_string(at80.replay_ops) + " at 80)");
            if (st.cycles && at80.replay_cycled == 0) fail("step loops: " + st.name + " did not skip by cycles");
        } catch (const std::exception& e) {
            fail("step loops: " + st.name + " threw: " + e.what());
        }
    }
}

std::string sizes_text(c10::IntArrayRef s) {
    std::string out = "[";
    for (std::size_t i = 0; i < s.size(); ++i) out += (i ? "," : "") + std::to_string(s[i]);
    return out + "]";
}

// The store's form (to-do plan 2.3): a variant written and read back is the same variant. Its encoding
// encodes again to the same bytes (every stored field), it reads the same symbols (the stage-input flag of a
// site is stored: 2.5b), and it answers the same at `bindings`.
void check_round_trip(const plan::PlanVariant& variant, std::span<const std::int64_t> bindings, const std::string& what) {
    try {
        const auto bytes = plan::store::encode_variant(variant);
        const auto back = plan::store::decode_variant(bytes);
        if (plan::store::encode_variant(*back) != bytes) fail("round trip: " + what + " encodes differently once read back");
        for (const bool evaluated : {false, true})
            if (back->read_symbols(evaluated) != variant.read_symbols(evaluated))
                fail("round trip: " + what + " reads other symbols once read back");
        const auto a = variant.evaluate(bindings, -1), b = back->evaluate(bindings, -1);
        if (a.applies != b.applies) { fail("round trip: " + what + " applies differently once read back"); return; }
        if (!a.applies) return;
        const auto differs = plan::compare_plans(a.plans, b.plans, a.nonzero_allocations, b.nonzero_allocations,
                                                 plan::PlanComparison{"compiled", "read back", 0});
        if (!differs.empty()) fail("round trip: " + what + ": " + differs);
    } catch (const std::exception& e) {
        fail("round trip: " + what + ": " + e.what());
    }
}

// The store's fields and frames: varints at their boundaries, and each kind of damage refused with its own
// message; then a variant one of whose symbols is read only as a stage input's own storage (2.5b: the flag
// that says so was not stored, so a variant read back counted the symbol as read).
void check_store_form() {
    using foxburrow::get_varint;
    using foxburrow::get_zigzag;
    for (const std::uint64_t v : {std::uint64_t{0}, std::uint64_t{127}, std::uint64_t{128}, std::uint64_t{1} << 63,
                                  ~std::uint64_t{0}}) {
        std::string bytes;
        foxburrow::put_varint(bytes, v);
        std::size_t at = 0;
        if (get_varint(bytes, at) != v || at != bytes.size()) fail("store form: varint " + std::to_string(v));
    }
    for (const std::int64_t v : {std::int64_t{0}, std::int64_t{-1}, std::int64_t{63}, std::int64_t{-64}, std::int64_t{64},
                                 std::numeric_limits<std::int64_t>::min(), std::numeric_limits<std::int64_t>::max()}) {
        std::string bytes;
        foxburrow::put_zigzag(bytes, v);
        std::size_t at = 0;
        if (get_zigzag(bytes, at) != v || at != bytes.size()) fail("store form: zigzag " + std::to_string(v));
    }
    const auto refused = [](const char* what, const std::string& expected, const std::function<void()>& run) {
        try {
            run();
            fail(std::string("store form: ") + what + " was accepted");
        } catch (const std::exception& e) {
            if (std::string(e.what()).find(expected) == std::string::npos)
                fail(std::string("store form: ") + what + " refused as \"" + e.what() + "\", not \"" + expected + "\"");
        }
    };
    refused("a truncated varint", "truncated varint", [] { std::size_t at = 0; (void)get_varint(std::string("\x80\x80", 2), at); });
    refused("an 11-byte varint", "longer than 10 bytes", [] {
        std::size_t at = 0;
        (void)get_varint(std::string(9, '\x80') + std::string("\x81\x01", 2), at);
    });
    refused("a varint past 64 bits", "overflows 64 bits", [] {
        std::size_t at = 0;
        (void)get_varint(std::string(9, '\x80') + std::string("\x02", 1), at);
    });
    const std::string payload = "a payload of the plan store";
    const auto framed = plan::store::frame("FBPV", payload);
    if (plan::store::unframe("FBPV", framed) != payload) fail("store form: a frame does not read back");
    refused("a flipped payload byte", "checksum", [&] { auto f = framed; f[24] ^= 1; (void)plan::store::unframe("FBPV", f); });
    refused("another kind's magic", "not a FBPK file", [&] { (void)plan::store::unframe("FBPK", framed); });
    refused("a cut file", "length", [&] { (void)plan::store::unframe("FBPV", framed.substr(0, framed.size() - 1)); });
    refused("another format", "format", [&] { auto f = framed; f[4] ^= 1; (void)plan::store::unframe("FBPV", f); });
    // (9f (B): a variant's serving proof through its key record and back, and the records the reader refuses)
    {
        const plan::store::VariantProof proof{12345, 6, std::uint64_t(3) << 33, true};
        const auto back = plan::store::proof_round_trip(proof);
        if (back.runs != proof.runs || back.defective != proof.defective || back.residual_max != proof.residual_max ||
            back.revoked != proof.revoked)
            fail("store form: a variant's proof does not read back");
        const auto empty = plan::store::proof_round_trip({});
        if (empty.runs || empty.defective || empty.residual_max || empty.revoked)
            fail("store form: an empty proof does not read back empty");
        refused("more defective runs than runs", "more defective",
                [&] { (void)plan::store::proof_round_trip({2, 3, 0, false}); });
        refused("a verdict with no runs", "no runs", [&] { (void)plan::store::proof_round_trip({0, 0, 0, true}); });
        refused("a residual with no runs", "no runs", [&] { (void)plan::store::proof_round_trip({0, 0, 1, false}); });
    }
    try {
        plan::PlanTrace trace("input", 64, false);
        const auto rows = trace.declare({"rows", 2, 4096}, 48);
        const auto seen = trace.declare({"seen", 2, 4096}, 24);
        foxburrow::StageResourcePlan plan;
        std::vector<plan::PlanDraft> drafts{fb::draft_of(plan)};
        {
            foxburrow::MetaAllocationTraceScope scope(64, true);
            // (`seen` sizes the input's own storage and nothing the trace does with it)
            const auto input = fb::meta_input(at::empty({24, 4}, at::TensorOptions().dtype(at::kFloat)), {seen, plan::Dim(4)});
            auto result = fb::empty({rows, 4}, kF) * 2.0;
            (void)input;
            fb::finish_trace(drafts.front(), scope, {result});
        }
        trace.finish();
        if (!trace.failure().empty()) throw std::runtime_error("the trace failed: " + trace.failure());
        const auto variant = plan::PlanVariant::compile(trace, std::move(drafts));
        const auto read = variant->read_symbols(false);
        if (read.size() != 2 || !read[0] || read[1])
            fail("store form: the input case reads rows=" + std::to_string(read.size() > 0 && read[0]) + " seen=" +
                 std::to_string(read.size() > 1 && read[1]) + ", expected rows read and seen unread");
        const std::int64_t bindings[2] = {48, 24};
        check_round_trip(*variant, bindings, "a variant with a stage input's storage");
    } catch (const std::exception& e) {
        fail(std::string("store form: the input case: ") + e.what());
    }
}

// 5. Chunk loops (E20): an fb::plan_chunks loop runs few passes (H3's run 1 to 6), so a template made at one
// count must serve the others, or every count is a variant. A middle is made from two traced middle passes; made,
// it serves every count that has the loop's head and tail. Three loops, each compiled at the fewest passes that
// give it a middle and again at 6,
// then asked at 1 to 8 passes (whole chunks and a remainder both) against a fresh trace of each:
// - "premade": the output made before the loop (head 0, tail 1: the remainder). Every count is served.
// - "first pass": the output made by the first pass (head 1). One pass is refused by the loop's count (its
//   bodies need the head and the tail); two and more are served.
// - "freed a pass back": each pass frees what the pass before it made, and the last pass's is freed after the
//   loop (head 1: the first pass frees nothing). The floor follows the references (bound_free): three passes,
//   the fewest at which the middle frees the head's and the tail the middle's as the bodies say. Two passes
//   are refused, though they have the head and the tail: the tail would free a middle pass's allocation the
//   job does not have.
// - "nested": each pass runs a loop of its own over its rows. The loop inside the middle body is not reached by
//   a job with no middle pass: its count is not asked, and its class is "not reached".
// - "unevaluated": the middle passes alone run a loop whose chunk is a formula of the rows that is zero or
//   less at every count with no middle pass, so the division counting its passes cannot be evaluated there.
//   Such a job reads none of it: with two passes (the head and the tail the bodies serve from) it is
//   answered, the loop is "not reached" and the division "not evaluated"; one pass is under the loop's floor.
// - "kept": every pass leaves its piece allocated until after the loop (a growing body); the frees after the
//   loop name the middle's passes as a range, which is empty at a count with no middle pass.
// And a guard taken inside a middle pass (the slice's narrow) is not asked of a job with no middle pass.
void check_chunk_loops() {
    using plan::Dim;
    struct Traced { std::shared_ptr<plan::PlanVariant> variant; std::vector<foxburrow::StageResourcePlan> plans;
                    std::size_t nonzero = 0; };
    constexpr std::int64_t kChunk = 8;
    // (the last chunk's shortfall where the rows are no whole chunks: 2, so the nested case's last inner piece
    // is 2 rows and not 1. A size of 1 is its own guard, S3, and a job with whole chunks is rightly refused it.)
    constexpr std::int64_t kShort = 2;
    enum class Made { Premade, FirstPass, FreedAPassBack, Nested, Kept, Unevaluated };
    const auto trace_at = [](const std::string& name, Made shape, std::int64_t rows_value) {
        Traced out;
        plan::PlanTrace trace("chunks:" + name, 64, false);
        const auto rows = trace.declare({"rows", 2, 4096}, rows_value);
        foxburrow::StageResourcePlan plan;
        std::vector<plan::PlanDraft> drafts{fb::draft_of(plan)};
        {
            foxburrow::MetaAllocationTraceScope scope(64, true);
            const auto x = fb::empty({rows, 16}, kF);
            at::Tensor result, held;
            std::vector<at::Tensor> kept;
            if (shape != Made::FirstPass) result = fb::empty({rows, 16}, kF);
            const std::int64_t passes = (rows_value + kChunk - 1) / kChunk;
            std::int64_t pass = 0;
            fb::plan_chunks("chunks", rows, Dim(kChunk), [&](const Dim& at, const Dim& count) {
                const bool middle = pass > 0 && pass + 1 < passes;
                ++pass;
                auto part = fb::narrow(x, 0, at, count) * 2.0;
                if (!result.defined()) result = fb::empty({rows, 16}, kF);
                if (shape == Made::Unevaluated && middle) {
                    // (a chunk that is no size at all where there is no middle pass, 16 rows or fewer: the
                    // division that counts this loop's passes cannot be evaluated there. One pass wherever
                    // there is a middle pass: the chunk is 8 rows or more.)
                    fb::plan_chunks("inner", count, (rows - Dim(2 * kChunk)) * Dim(kChunk),
                                    [&](const Dim& inner_at, const Dim& inner_count) {
                                        const auto piece = fb::narrow(part, 0, inner_at, inner_count) * 3.0;
                                        fb::narrow(result, 0, at + inner_at, inner_count).copy_(piece);
                                    });
                    return;
                }
                if (shape == Made::Nested) {
                    fb::plan_chunks("inner", count, Dim(kChunk / 2), [&](const Dim& inner_at, const Dim& inner_count) {
                        const auto piece = fb::narrow(part, 0, inner_at, inner_count) * 3.0;
                        fb::narrow(result, 0, at + inner_at, inner_count).copy_(piece);
                    });
                    return;
                }
                fb::narrow(result, 0, at, count).copy_(part);
                if (shape == Made::FreedAPassBack) held = std::move(part);   // (frees the pass before's)
                else if (shape == Made::Kept) kept.push_back(std::move(part));
            });
            auto last = result * 2.0;
            kept.clear();
            held = at::Tensor{};
            fb::finish_trace(drafts.front(), scope, {last});
        }
        trace.finish();
        out.nonzero = trace.skipped_nonzero();
        for (const auto& a : trace.allocations()) out.nonzero += a.asked > 0 ? 1 : 0;
        out.plans.push_back(drafts.front().plan);
        out.variant = plan::PlanVariant::compile(trace, std::move(drafts));
        return out;
    };
    // (`least_traced`: the fewest passes a trace of it has two middle passes at; `least_served`: its floor)
    struct Case { std::string name; Made shape; std::int64_t least_traced; std::int64_t least_served; };
    for (const auto& c : {Case{"premade", Made::Premade, 3, 1}, Case{"first pass", Made::FirstPass, 4, 2},
                          Case{"freed a pass back", Made::FreedAPassBack, 4, 3}, Case{"nested", Made::Nested, 3, 1},
                          Case{"kept", Made::Kept, 3, 1}, Case{"unevaluated", Made::Unevaluated, 4, 2}}) {
        for (const std::int64_t traced_passes : {c.least_traced, std::int64_t{6}}) {
            try {
                const auto compiled = trace_at(c.name, c.shape, traced_passes * kChunk - kShort);
                const plan::ProgramLoop* loop = nullptr;
                for (const auto& l : compiled.variant->program().loops)
                    if (l.name == "chunks") loop = &l;
                if (!loop) { fail("chunk loops: " + c.name + " compiled no chunks loop"); continue; }
                if (!loop->has_middle) { fail("chunk loops: " + c.name + " has no middle at " +
                                              std::to_string(traced_passes) + " passes"); continue; }
                for (const std::int64_t passes : {std::int64_t{1}, traced_passes, std::int64_t{8}}) {
                    const std::int64_t bindings[1] = {passes * kChunk - kShort};
                    check_round_trip(*compiled.variant, bindings, "chunk loop " + c.name + " at " + std::to_string(passes) + " passes");
                }
                std::string served;
                bool no_middle_pass_asked = false;   // (the nested case's point was put to an answering job)
                for (std::int64_t passes = 1; passes <= 8; ++passes) {
                    for (const std::int64_t rows : {passes * kChunk - kShort, passes * kChunk}) {
                        const std::int64_t bindings[1] = {rows};
                        const auto result = compiled.variant->evaluate(bindings, -1);
                        const auto what = c.name + " (traced at " + std::to_string(traced_passes) + " passes) at " +
                                          std::to_string(rows) + " rows, " + std::to_string(passes) + " passes";
                        if (!result.applies) {
                            if (passes >= c.least_served)
                                fail("chunk loops: " + what + " refused: " + result.reason +
                                     (result.failed_guard ? ": " + compiled.variant->guard_text(*result.failed_guard) : ""));
                            // (a refusal below the floor is the loop's count, never a guard of a pass the job
                            // does not have)
                            else if (result.failed_guard)
                                fail("chunk loops: " + what + " refused by guard " +
                                     compiled.variant->guard_text(*result.failed_guard) + ", not by its count");
                            continue;
                        }
                        if (passes < c.least_served)
                            fail("chunk loops: " + what + " answered below the loop's floor");
                        // (a loop inside the middle body, on a job with no middle pass: not reached)
                        const bool no_middle = passes <= static_cast<std::int64_t>(loop->head) + loop->tail;
                        // (a division of the middle's that the job could not evaluate, and does not read:
                        // its own class, and the job is answered)
                        if (c.shape == Made::Unevaluated && no_middle) {
                            no_middle_pass_asked = true;
                            if (std::count(result.signature.division_class.begin(), result.signature.division_class.end(),
                                           plan::kDivisionNotEvaluated) == 0)
                                fail("chunk loops: " + what + ": no division has the class \"not evaluated\", though the "
                                     "middle's chunk is no size at this job");
                            if (std::count(result.signature.count_class.begin(), result.signature.count_class.end(),
                                           plan::kClassNotReached) == 0)
                                fail("chunk loops: " + what + ": the middle's inner loop has a class, though the job never reaches it");
                        }
                        if (c.shape == Made::Nested && no_middle) {
                            no_middle_pass_asked = true;
                            if (std::count(result.signature.count_class.begin(), result.signature.count_class.end(),
                                           plan::kClassNotReached) == 0)
                                fail("chunk loops: " + what + ": the middle's inner loop has a class, though the job never reaches it");
                        }
                        const auto fresh = trace_at(c.name, c.shape, rows);
                        const auto differs =
                            plan::compare_plans(result.plans, fresh.plans, result.nonzero_allocations, fresh.nonzero,
                                                plan::PlanComparison{"replay", "trace", 0});
                        if (!differs.empty()) fail("chunk loops: " + what + ": " + differs);
                        if (rows % kChunk) served += " " + std::to_string(passes);
                    }
                }
                if ((c.shape == Made::Nested || c.shape == Made::Unevaluated) && !no_middle_pass_asked)
                    fail("chunk loops: " + c.name + ": no job without a middle pass was answered, so the inner loop's "
                         "class was never looked at");
                std::printf("chunk loops: %-18s traced at %lld passes [head %u tail %u floor %lld]: exact at%s\n",
                            c.name.c_str(), static_cast<long long>(traced_passes), loop->head, loop->tail,
                            static_cast<long long>(loop->count_lo), served.c_str());
            } catch (const std::exception& e) {
                fail("chunk loops: " + c.name + ": " + e.what());
            }
        }
    }
}

// S9 (to-do plan 2.2c). Three points:
// - the port: plan::layout_facts gives, for every sizes and strides tried (ranks 1 to 5; sizes 0 to 3; strides
//   of permutations, expansions, narrows and arbitrary ones), the flags LibTorch caches on the tensor;
// - a crop that is the whole canvas at one size and a strided view at another (the upscaler's old crop:
//   `.contiguous()` returns the tensor itself or copies, decided in LibTorch's header before any operator
//   runs): a variant traced at either refuses the other by a guard, and serves its own kind exactly;
// - fb::is_contiguous on a strided view records a guard.
// A weight REBOUND beside the trace (9.6 (c5g), the 12-21 22:03 incident): a convolution weight the trace made
// (its entry contiguous) is packed channels-last while the trace is paused -- bind_inference_tensor keeps its
// TensorImpl, the trace's key -- as the plan's resident UNet is. Without PlanTrace::resync_rebound the
// convolution's planned use declares the CONTIGUOUS weight strides (the incident: the card's channels-last
// convolution then matched no declared geometry); with it, the channels-last strides the card runs. Neither makes
// a copy of the weight (the trace's allocations: the weight, a shell, the input, the output, nothing else), and a
// size-changing rebind (an fp8 shell's weight made [0]) is resynced to its new sizes, never failing the trace. The
// convolution's preparer is a recorder: the declared geometry is what is proven, not cuDNN's matching.
void check_rebound_weight() {
    static thread_local std::vector<std::int64_t> seen;   // the planned use's weight strides
    struct Recorder {
        plan::UsePreparer previous;
        Recorder() {
            previous = plan::replace_operator_preparer("convolution", [](int, std::span<const std::int64_t> g,
                                                                         std::span<const std::int64_t>) {
                const auto rank = static_cast<std::size_t>(g[0]);
                seen.assign(g.begin() + 2 + 3 * rank, g.begin() + 2 + 4 * rank);
                plan::PreparedUse use;
                use.invocations = 1;
                return use;
            });
        }
        ~Recorder() {
            try {
                plan::replace_operator_preparer("convolution", std::move(previous));
            } catch (const std::exception& e) {
                std::fprintf(stderr, "rebound: the convolution preparer was not restored: %s\n", e.what());
                std::abort();
            }
        }
    } recorder;
    int checks = 0;
    const auto half = at::TensorOptions().device(at::kMeta).dtype(at::kHalf);
    const std::vector<std::int64_t> packed_strides{36, 1, 12, 4}, plain_strides{36, 9, 3, 1};
    for (const bool resync : {false, true}) {
        seen.clear();
        std::size_t allocations = 0;
        try {
            plan::PlanTrace trace(resync ? "rebound:resynced" : "rebound:stale", 64, false);
            foxburrow::StageResourcePlan plan;
            std::vector<plan::PlanDraft> drafts;
            {
                foxburrow::MetaOperatorPlanningScope operators(0, plan, std::size_t{256} << 20);
                foxburrow::MetaAllocationTraceScope scope(64);
                auto weight = at::empty({8, 4, 3, 3}, half);
                {
                    const plan::PlanTracePause paused;
                    const foxburrow::MetaAllocationTracePause unpooled;
                    const auto packed = weight.contiguous(at::MemoryFormat::ChannelsLast);
                    auto destination = weight.as_strided(packed.sizes(), packed.strides());
                    destination.copy_(packed);
                    foxburrow::bind_inference_tensor(weight, destination);
                }
                // (and a size-changing rebind, as an fp8 shell's: a constant [8] made [0] beside the trace)
                auto shell = at::empty({8}, half);
                {
                    const plan::PlanTracePause paused;
                    foxburrow::bind_inference_tensor(shell, at::empty({0}, half));
                }
                if (resync) {
                    (void)trace.resync_rebound(weight);
                    (void)trace.resync_rebound(shell);
                    if (trace.layout_of(shell).sizes.size() != 1 || trace.layout_of(shell).sizes[0].traced_value() != 0)
                        fail("rebound: a size-changing rebind's entry was not made its new sizes");
                }
                const auto input = at::empty({2, 4, 16, 16}, half.memory_format(at::MemoryFormat::ChannelsLast));
                const auto y = at::conv2d(input, weight.contiguous(at::MemoryFormat::ChannelsLast));
                drafts.push_back(fb::draft_of(plan));
                fb::finish_trace(drafts.front(), scope, {y});
            }
            trace.finish();
            ++checks;
            if (!trace.failure().empty()) fail("rebound: the trace failed: " + trace.failure());
            for (const auto& a : trace.allocations()) allocations += a.asked > 0 ? 1 : 0;
        } catch (const std::exception& e) {
            fail(std::string("rebound: the traced convolution threw: ") + e.what());
            continue;
        }
        ++checks;
        const auto& want = resync ? packed_strides : plain_strides;
        if (seen != want)
            fail(std::string("rebound: the planned convolution's weight strides ") + (resync ? "after" : "without") +
                 " the resync are not the expected " + (resync ? "channels-last" : "stale contiguous") + " ones");
        ++checks;
        if (allocations != 4)
            fail("rebound: the traced convolution made " + std::to_string(allocations) +
                 " allocations, not the weight, the shell, the input and the output (a weight copy?)");
    }
    std::printf("rebound weight: %d checks\n", checks);
}

void check_layout_facts() {
    using plan::Dim;
    {
        const auto plain = [](const Dim& a, plan::Relation rel, const Dim& b) { return plan::compare(a, b, rel, nullptr); };
        const auto base = at::empty({1 << 16}, at::TensorOptions().dtype(at::kByte));
        std::size_t tried = 0, wrong = 0;
        const auto check = [&](const at::Tensor& t) {
            ++tried;
            const auto f = plan::layout_facts(plan::constant_layout(t), plain);
            const auto* impl = t.unsafeGetTensorImpl();
            const bool same = f.contiguous == t.is_contiguous() &&
                              f.channels_last_contiguous == t.is_contiguous(at::MemoryFormat::ChannelsLast) &&
                              f.channels_last_3d_contiguous == t.is_contiguous(at::MemoryFormat::ChannelsLast3d) &&
                              f.channels_last == impl->is_strides_like_channels_last() &&
                              f.channels_last_3d == impl->is_strides_like_channels_last_3d() &&
                              f.non_overlapping_and_dense == t.is_non_overlapping_and_dense() &&
                              f.suggested() == t.suggest_memory_format();
            if (same) return;
            if (++wrong <= 5)
                fail("layout facts: sizes " + sizes_text(t.sizes()) + " strides " + sizes_text(t.strides()) +
                     " differ from LibTorch's flags");
        };
        // Every sizes in {1, 2, 3}^rank, as LibTorch lays it out and in every dimension order; then each
        // with one dimension narrowed and one expanded.
        for (std::int64_t rank = 1; rank <= 5; ++rank) {
            std::int64_t combinations = 1;
            for (std::int64_t d = 0; d < rank; ++d) combinations *= 3;
            for (std::int64_t c = 0; c < combinations; ++c) {
                std::vector<std::int64_t> sizes(static_cast<std::size_t>(rank));
                for (std::int64_t d = 0, rest = c; d < rank; ++d, rest /= 3) sizes[static_cast<std::size_t>(d)] = 1 + rest % 3;
                std::int64_t count = 1;
                for (const auto v : sizes) count *= v;
                const auto dense = base.narrow(0, 0, count).view(sizes);
                std::vector<std::int64_t> order(static_cast<std::size_t>(rank));
                std::iota(order.begin(), order.end(), 0);
                do {
                    const auto t = dense.permute(order);
                    check(t);
                    for (std::int64_t d = 0; d < rank; ++d) {
                        if (t.size(d) > 1) check(t.narrow(d, 0, t.size(d) - 1));
                        if (t.size(d) > 1) check(t.narrow(d, 1, 1));
                        if (t.size(d) == 1) {
                            auto wide = t.sizes().vec();
                            wide[static_cast<std::size_t>(d)] = 3;
                            check(t.expand(wide));
                        }
                    }
                } while (std::next_permutation(order.begin(), order.end()));
            }
        }
        // Arbitrary strides, sizes 0 to 3.
        const std::int64_t strides_tried[] = {0, 1, 2, 3, 4, 6, 8, 9, 12, 18, 24, 27, 36, 54, 81, 108, 162, 243};
        for (int trial = 0; trial < 40000; ++trial) {
            const auto rank = pick(1, 5);
            std::vector<std::int64_t> sizes, strides;
            for (std::int64_t d = 0; d < rank; ++d) {
                sizes.push_back(pick(0, 9) == 0 ? 0 : pick(1, 3));
                strides.push_back(strides_tried[pick(0, static_cast<std::int64_t>(std::size(strides_tried)) - 1)]);
            }
            check(base.as_strided(sizes, strides));
        }
        std::printf("layout facts: %zu layouts against LibTorch's flags, %zu differ\n", tried, wrong);
    }
    struct Traced { std::shared_ptr<plan::PlanVariant> variant; std::vector<foxburrow::StageResourcePlan> plans;
                    std::size_t nonzero = 0; std::size_t query_guards = 0; };
    // `through_view` 1: the crop's contiguous() is followed by a view, so the first operator sees only a view
    // of the tensor whose flags were read (its guards come from the view's bases). 2: and that tensor is
    // gone before the operator runs (dropped at the end of its own statement; a temporary of the operator's
    // statement would live until the operator had run).
    const auto trace_at = [](std::int64_t height, std::int64_t width, int through_view = 0) {
        Traced out;
        plan::PlanTrace trace("crop", 64, false);
        const auto h = trace.declare({"height", 2, 4096}, height);
        const auto w = trace.declare({"width", 2, 4096}, width);
        foxburrow::StageResourcePlan plan;
        std::vector<plan::PlanDraft> drafts{fb::draft_of(plan)};
        {
            foxburrow::MetaAllocationTraceScope scope(64, true);
            const auto canvas = fb::empty({1, 3, plan::ceildiv(h, Dim(8)) * 8, plan::ceildiv(w, Dim(8)) * 8},
                                          kF.dtype(at::kHalf));
            const auto crop = fb::narrow(fb::narrow(canvas, 2, 0, h), 3, 0, w);
            // (the raw calls: what S9 has to see through)
            at::Tensor result;
            if (through_view == 2) {
                at::Tensor view;
                {
                    const auto read = fb::narrow(fb::narrow(canvas, 2, 0, h), 3, 0, w).contiguous();
                    view = read.transpose(2, 3);
                }
                result = view + 1.0;
            } else {
                result = through_view == 1 ? crop.contiguous().transpose(2, 3) + 1.0 : crop.contiguous().to(at::kFloat);
            }
            const auto before = trace.guards().size();
            (void)fb::is_contiguous(fb::narrow(canvas, 3, 0, w));
            out.query_guards = trace.guards().size() - before;
            fb::finish_trace(drafts.front(), scope, {result});
        }
        trace.finish();
        if (!trace.failure().empty()) throw std::runtime_error("the crop's trace failed: " + trace.failure());
        out.nonzero = trace.skipped_nonzero();
        for (const auto& a : trace.allocations()) out.nonzero += a.asked > 0 ? 1 : 0;
        out.plans.push_back(drafts.front().plan);
        out.variant = plan::PlanVariant::compile(trace, std::move(drafts));
        return out;
    };
    try {
        struct Ask { std::int64_t traced_h, traced_w, h, w; bool serves; int through_view = 0; };
        for (const auto& ask : {Ask{16, 24, 32, 48, true}, Ask{16, 24, 18, 24, false}, Ask{16, 24, 16, 28, false},
                                Ask{18, 28, 20, 36, true}, Ask{18, 28, 16, 24, false}, Ask{18, 24, 16, 24, false},
                                Ask{16, 24, 32, 48, true, 1}, Ask{16, 24, 18, 28, false, 1},
                                Ask{18, 28, 20, 36, true, 1}, Ask{18, 28, 16, 24, false, 1},
                                Ask{16, 24, 32, 48, true, 2}, Ask{16, 24, 18, 28, false, 2},
                                Ask{18, 28, 20, 36, true, 2}, Ask{18, 28, 16, 24, false, 2}}) {
            const auto compiled = trace_at(ask.traced_h, ask.traced_w, ask.through_view);
            const std::int64_t bindings[2] = {ask.h, ask.w};
            check_round_trip(*compiled.variant, bindings, "the crop at " + std::to_string(ask.h) + "x" + std::to_string(ask.w));
            const auto result = compiled.variant->evaluate(bindings, -1);
            const auto what = "layout facts: the crop traced at " + std::to_string(ask.traced_h) + "x" +
                              std::to_string(ask.traced_w) + ", asked at " + std::to_string(ask.h) + "x" +
                              std::to_string(ask.w) + (ask.through_view == 2 ? " (through a view of a dropped tensor)" : ask.through_view ? " (through a view)" : "");
            if (!ask.serves) {
                if (result.applies) fail(what + " was answered: no guard holds the crop's layout");
                else if (!result.failed_guard) fail(what + " was refused, but not by a guard: " + result.reason);
                else std::printf("%s: refused by %s\n", what.c_str(),
                                 compiled.variant->guard_text(*result.failed_guard).c_str());
                continue;
            }
            if (!result.applies) { fail(what + " refused: " + result.reason); continue; }
            const auto fresh = trace_at(ask.h, ask.w, ask.through_view);
            const auto differs = plan::compare_plans(result.plans, fresh.plans, result.nonzero_allocations, fresh.nonzero,
                                                     plan::PlanComparison{"replay", "trace", 0});
            if (!differs.empty()) fail(what + ": " + differs);
        }
        // (a narrow along the last axis is strided whenever it is shorter than the canvas: a decision)
        if (trace_at(18, 28).query_guards == 0) fail("layout facts: fb::is_contiguous on a strided view recorded no guard");
    } catch (const std::exception& e) {
        fail(std::string("layout facts: ") + e.what());
    }
}

// fb::matmul's Meta decomposition against LibTorch's matmul: at random bindings of every matmul case, the
// output's sizes, strides and offset on Meta (the decomposition) equal LibTorch's on CPU tensors.
void check_matmul_reference(int trials) {
    int compared = 0;
    for (const auto& k : cases()) {
        if (!k.name.starts_with("matmul")) continue;
        for (int t = 0; t < trials; ++t) {
            std::vector<std::int64_t> b;
            for (const auto& sym : k.symbols) b.push_back(pick(sym.lo, sym.hi));
            if (k.valid && !k.valid(b)) continue;
            const std::vector<Dim> plain(b.begin(), b.end());
            try {
                const auto meta = k.run(plain);
                cpu_inputs = true;
                const auto cpu = k.run(plain);
                cpu_inputs = false;
                for (std::size_t j = 0; j < meta.size(); ++j)
                    if (!meta[j].is_meta() || cpu[j].is_meta() || meta[j].sizes() != cpu[j].sizes() ||
                        meta[j].strides() != cpu[j].strides() || meta[j].storage_offset() != cpu[j].storage_offset())
                        fail(k.name + ": fb::matmul on Meta gives sizes " + sizes_text(meta[j].sizes()) + " strides " +
                             sizes_text(meta[j].strides()) + ", LibTorch's matmul " + sizes_text(cpu[j].sizes()) +
                             " " + sizes_text(cpu[j].strides()));
                ++compared;
            } catch (const std::exception& e) {
                cpu_inputs = false;
                fail(k.name + ": the matmul reference threw: " + e.what());
            }
        }
    }
    std::printf("matmul reference: %d comparisons with LibTorch's matmul\n", compared);
}

}  // namespace

int main(int argc, char** argv) {
    std::uint64_t seed = 20261217;
    int trials = 24;
    std::string only;
    bool operators = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--seed" && i + 1 < argc) seed = std::strtoull(argv[++i], nullptr, 10);
        else if (arg == "--trials" && i + 1 < argc) trials = std::max(1, std::atoi(argv[++i]));
        else if (arg == "--only" && i + 1 < argc) only = argv[++i];
        else if (arg == "--operators") operators = true;
        else {
            std::fprintf(stderr, "usage: plan_rules_check [--seed N] [--trials T] [--only SUBSTRING] [--operators]\n");
            return 2;
        }
    }
    rng.seed(seed);
    std::optional<at::CallbackHandle> observer;
    if (operators)
        observer = at::addThreadLocalCallback(
            at::RecordFunctionCallback(
                [](const at::RecordFunction& f) -> std::unique_ptr<at::ObserverContext> {
                    std::printf("  begin %s inputs %zu\n", f.name(), f.inputs().size());
                    return nullptr;
                },
                [](const at::RecordFunction& f, at::ObserverContext*) {
                    std::string ranks;
                    for (const auto& v : f.inputs())
                        ranks += v.isTensor() ? " in" + c10::str(v.toTensor().sizes()) : std::string(" in-");
                    for (const auto& v : f.outputs())
                        ranks += v.isTensor() ? " out" + c10::str(v.toTensor().sizes()) : std::string(" out-");
                    std::printf("  end   %s outputs %zu%s\n", f.name(), f.outputs().size(), ranks.c_str());
                })
                .scopes({at::RecordScope::FUNCTION})
                .needsInputs(true)
                .needsOutputs(true));
    try {
        // (the daemon's trace environment: its Meta operator kernels -- stock LibTorch has none for many
        //  operators -- and the Meta allocator a PlanTrace's simulation reads)
        foxburrow::install_meta_operator_planning();
        foxburrow::initialize_lora_preparation_planner();
        torch::NoGradGuard no_grad;
        if (only == "rebound" || only == "store") {   // (one quick check alone, before a build reaches a card)
            if (only == "rebound") check_rebound_weight();
            else check_store_form();
            if (observer) at::removeCallback(*observer);
            std::printf("%s: %d failure(s)\n", failures ? "FAILED" : "PASSED", failures);
            return failures ? 1 : 0;
        }
        check_rules(trials, only);
        if (only.empty() || std::string("matmul").find(only) != std::string::npos || only.find("matmul") != std::string::npos)
            check_matmul_reference(trials);
        if (only.empty()) {
            check_expressions(trials);
            check_safety();
            check_step_loops();
            check_chunk_loops();
            check_layout_facts();
            check_rebound_weight();
            check_store_form();
        }
    } catch (const std::exception& e) {
        fail(std::string("the check itself threw: ") + e.what());
    }
    if (observer) at::removeCallback(*observer);
    std::printf("%s: %d failure(s)\n", failures ? "FAILED" : "PASSED", failures);
    return failures ? 1 : 0;
}
