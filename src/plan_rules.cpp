// Shape rules for every operator the engine's traced code runs on Meta tensors (design §6). The operator set
// is the one the plan traces of 2026-12-16 recorded (135 names over every family); an operator not here
// makes its trace produce no template (RuleKind::Unknown, §4 S8).
//
// Principle (found writing these): a composite whose decomposition computes shape INTEGERS from sizes
// (matmul folding [B, N, K] to [B*N, K], linear, flatten, expand_as, meshgrid, repeat, narrow) must have its
// own rule, or its nested view/reshape would receive B*N as a plain integer and pin it (S2). Transparent
// composites pass only ranks, dtypes, user constants or dims to their nested operators.

#include "foxburrow/plan_rules.hpp"

#include "foxburrow/plan_access.hpp"   // linear_diverges_on_meta, matmul_diverges_on_meta

#include <ATen/ATen.h>

#include <algorithm>
#include <functional>
#include <numeric>
#include <optional>
#include <string>
#include <unordered_map>

namespace foxburrow::plan {

namespace {

using RuleFn = std::function<void(RuleCall&)>;

std::int64_t wrap_dim(std::int64_t d, std::size_t rank) {
    const auto r = static_cast<std::int64_t>(std::max<std::size_t>(rank, 1));
    if (d < -r || d >= r) throw RuleUnsupported("dimension " + std::to_string(d) + " out of range for rank " +
                                                std::to_string(rank));
    return d < 0 ? d + r : d;
}

// The dimension order of an actual dense tensor (innermost first), ties (size-1 dimensions) broken innermost
// first, as TensorIterator's permutation and the memory-format kernels lay out fresh outputs.
std::vector<std::size_t> order_of(const at::Tensor& t) {
    std::vector<std::size_t> order(static_cast<std::size_t>(t.dim()));
    std::iota(order.begin(), order.end(), 0);
    const auto strides = t.strides();
    std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        if (strides[a] != strides[b]) return strides[a] < strides[b];
        return a > b;
    });
    return order;
}

// A fresh output with `sizes`, laid out the way LibTorch laid out `actual` (R1 checks the result).
// The dimension ORDER is read from LibTorch's output, not modelled: TensorIterator orders by the inputs'
// strides, and the memory-format kernels by the inputs' suggested format. Both follow from the inputs'
// layout flags, and those are pinned for the template by S9: an input whose flags could differ at another
// binding has them guarded when its consumer begins (plan_trace.cpp settle_layout), so the order read here
// is the order at every binding the variant serves.
Layout fresh(const Shape& sizes, const at::Tensor& actual) {
    if (static_cast<std::int64_t>(sizes.size()) != actual.dim())
        throw RuleUnsupported("fresh output rank differs from LibTorch's");
    Layout l;
    l.sizes = sizes;
    l.strides = dense_strides_in_order(sizes, order_of(actual));
    l.offset = Dim(0);
    return l;
}

Layout contiguous_layout(const Shape& sizes) { return Layout{sizes, contiguous_strides(sizes), Dim(0)}; }

const at::Tensor& out_tensor(const RuleCall& call, std::size_t j = 0) {
    const auto& outputs = call.output_tensors();   // (owned by the call: no reference outlives the operator)
    if (j >= outputs.size()) throw RuleUnsupported("missing output " + std::to_string(j));
    return outputs[j];
}

// Whether a size is 1, as a guard when it is an expression (S3 makes a plain symbol never 1, which the
// analyzer proves without a guard; a derived size such as x - 1 can be 1 at another binding).
bool is_one(RuleCall& call, const Dim& d) {
    if (!d.is_symbolic()) return d.traced_value() == 1;
    return call.decide(d, Relation::EQ, Dim(1));
}

// Broadcasting (§6): right-aligned; a constant 1 takes the other side; two different non-constant
// expressions record an equality guard (S3: a symbol is never 1, so "is it 1" is never a question).
Shape broadcast(RuleCall& call, const std::vector<const Shape*>& shapes) {
    std::size_t rank = 0;
    for (const auto* s : shapes) rank = std::max(rank, s->size());
    Shape out(rank, Dim(1));
    for (std::size_t k = 0; k < rank; ++k) {
        std::optional<Dim> chosen;
        for (const auto* s : shapes) {
            if (s->size() + k < rank) continue;
            const Dim& d = (*s)[s->size() - rank + k];
            if (is_one(call, d)) continue;
            if (!chosen) { chosen = d; continue; }
            if (chosen->is_symbolic() || d.is_symbolic()) {
                if (chosen->expr() != d.expr() || (!chosen->is_symbolic() || !d.is_symbolic()))
                    call.require(*chosen, Relation::EQ, d, "broadcast sizes must agree");
                if (!chosen->is_symbolic()) chosen = d;   // keep the symbolic side
            } else if (chosen->traced_value() != d.traced_value()) {
                throw RuleUnsupported("broadcast of unequal constant sizes");
            }
        }
        out[k] = chosen ? *chosen : Dim(1);
    }
    return out;
}

std::vector<const Shape*> tensor_shapes(const RuleCall& call) {
    std::vector<const Shape*> shapes;
    for (std::size_t i = 0; i < call.input_count(); ++i)
        if (call.is_tensor(i) && call.tensor(i).defined()) shapes.push_back(&call.layout(i).sizes);
    return shapes;
}

// (a trailing underscore, but a Python dunder only as __i...__: aten::__and__ makes a new tensor,
//  aten::__iand__ writes self)
bool inplace_name(std::string_view op) {
    if (op.empty() || op.back() != '_') return false;
    const auto name = op.substr(op.rfind(':') == std::string_view::npos ? 0 : op.rfind(':') + 1);
    if (name.size() > 4 && name.starts_with("__") && name.ends_with("__")) return name[2] == 'i';
    return true;
}

// An out-variant (mul.out, sum.IntList_out: RecordFunction names them as the plain operator) returns its `out`
// argument: the result is that input's own layout (a slice of a destination keeps its strides), never a fresh
// tensor. `sizes`: the result's sizes by the rule; an out argument it does not fit was resized: unsupported.
bool out_alias(RuleCall& call, const Shape& sizes) {
    const auto& output = out_tensor(call);
    for (std::size_t i = 0; i < call.input_count(); ++i) {
        if (!call.is_tensor(i) || !call.tensor(i).defined() || !call.tensor(i).is_same(output)) continue;
        const auto& layout = call.layout(i);
        if (layout.sizes.size() != sizes.size()) throw RuleUnsupported("an out argument of another rank (resized)");
        for (std::size_t k = 0; k < sizes.size(); ++k)
            call.require(layout.sizes[k], Relation::EQ, sizes[k], "an out argument fits its result");
        call.result = {layout};
        return true;
    }
    return false;
}

// ---- rule bodies ------------------------------------------------------------------------------------------

void alias_self(RuleCall& call) { call.result = {call.layout(0)}; }

void no_tensor_output(RuleCall& call) {
    if (!call.output_tensors().empty()) throw RuleUnsupported("expected no tensor output");
    call.result.clear();
}

void scalar_reader(RuleCall&) {
    throw RuleUnsupported("a scalar read of a Meta tensor's contents (never in a traced path, §6)");
}

void elementwise(RuleCall& call) {
    if (inplace_name(call.op)) {
        const auto shapes = tensor_shapes(call);
        if (shapes.size() > 1) {
            const auto b = broadcast(call, shapes);
            // the result keeps self's shape: every other operand broadcasts into it
            const auto& self = call.layout(0).sizes;
            if (b.size() != self.size()) throw RuleUnsupported("in-place broadcast changes the rank");
            for (std::size_t k = 0; k < b.size(); ++k)
                if (b[k].traced_value() != self[k].traced_value())
                    throw RuleUnsupported("in-place broadcast grows self");
        }
        alias_self(call);
        return;
    }
    // (an out argument broadcasts with the operands it receives: its own sizes are among the shapes)
    const auto sizes = broadcast(call, tensor_shapes(call));
    if (out_alias(call, sizes)) return;
    call.result = {fresh(sizes, out_tensor(call))};
}

// A reduction over the dims list at argument `dims_at` (absent, None or empty: every dim), keepdim at
// `keepdim_at`: each reduced dim removed, or kept as 1 (ATen's resize_reduction).
void reduce_over(RuleCall& call, std::size_t dims_at, std::size_t keepdim_at) {
    const auto& in = call.layout(0).sizes;
    std::vector<std::int64_t> dims;
    bool keepdim = false;
    if (call.input_count() > dims_at && (call.inputs[dims_at].isIntList() || call.inputs[dims_at].isList())) {
        dims = call.integers(dims_at);
        if (call.input_count() > keepdim_at && call.inputs[keepdim_at].isBool())
            keepdim = call.inputs[keepdim_at].toBool();
    } else if (call.input_count() > keepdim_at && call.inputs[keepdim_at].isBool()) {
        keepdim = call.inputs[keepdim_at].toBool();
    }
    std::vector<bool> reduced(in.size(), dims.empty());
    for (const auto d : dims) reduced.at(static_cast<std::size_t>(wrap_dim(d, in.size()))) = true;
    Shape out;
    for (std::size_t k = 0; k < in.size(); ++k) {
        if (!reduced[k]) out.push_back(in[k]);
        else if (keepdim) out.push_back(Dim(1));
    }
    if (out_alias(call, out)) return;
    call.result = {fresh(out, out_tensor(call))};
}

// sum/mean/amax(self, dims, keepdim, ...): sum and mean take their dims as a list (a lone integer in place 1 is
// sum(self, dtype)); amax's empty list is every dim, as sum's is.
void reduction(RuleCall& call) {
    if (call.input_count() > 1 && call.inputs[1].isInt()) {   // sum(self, dtype): every dim
        reduce_over(call, call.input_count(), call.input_count());
        return;
    }
    reduce_over(call, 1, 2);
}

// linalg_vector_norm(self, ord, dim=None, keepdim=False, *, dtype=None): the reduction's dims at 2.
void vector_norm(RuleCall& call) { reduce_over(call, 2, 3); }

// eye(n, <4 options>) | eye.m(n, m, <4 options>): told by the argument count, as arange is.
void eye(RuleCall& call) {
    const auto counts = static_cast<std::int64_t>(call.input_count()) - 4;
    if (counts < 1 || counts > 2) throw RuleUnsupported("eye with an unexpected argument count");
    const auto n = call.dim_argument(0);
    const auto m = counts == 2 ? call.dim_argument(1) : n;
    call.result = {fresh({n, m}, out_tensor(call))};
}

// baddbmm(self, batch1, batch2, beta, alpha) [out]: [b, n, p] from the batches, self broadcast into it.
void baddbmm(RuleCall& call) {
    const auto& a = call.layout(1).sizes;
    const auto& b = call.layout(2).sizes;
    if (a.size() != 3 || b.size() != 3) throw RuleUnsupported("baddbmm needs batches of matrices");
    call.require(a[0], Relation::EQ, b[0], "baddbmm batch sizes");
    call.require(a[2], Relation::EQ, b[1], "baddbmm inner sizes");
    const Shape sizes{a[0], a[1], b[2]};
    const auto& self = call.layout(0).sizes;
    (void)broadcast(call, {&self, &sizes});
    if (out_alias(call, sizes)) return;
    call.result = {fresh(sizes, out_tensor(call))};
}

// linalg_cholesky_ex(self, upper, check_errors) -> (L, info): L the input's sizes (column-major, as LibTorch
// lays it: fresh follows the actual strides' order), info the batch sizes (int32).
void cholesky_ex(RuleCall& call) {
    const auto& in = call.layout(0).sizes;
    if (in.size() < 2) throw RuleUnsupported("cholesky needs matrices");
    call.require(in[in.size() - 2], Relation::EQ, in[in.size() - 1], "cholesky square matrices");
    call.result = {fresh(in, out_tensor(call, 0)), fresh(Shape(in.begin(), in.end() - 2), out_tensor(call, 1))};
}

// argmax/argmin(self, dim=None, keepdim=False): ATen's meta function (ReduceOps.cpp, TORCH_META_FUNC(argmax))
// is resize_reduction over the given dim, or over every dim when none is given: each reduced dim removed, or
// kept as 1 with keepdim (so no dim and keepdim is the input's rank, all ones; no dim alone is 0-d). Its
// contents are indices: the size is structure only.
void argreduce(RuleCall& call) {
    const auto& in = call.layout(0).sizes;
    const bool keepdim = call.input_count() > 2 && call.inputs[2].isBool() && call.inputs[2].toBool();
    const auto reduced = call.has_integer(1)
        ? static_cast<std::ptrdiff_t>(wrap_dim(call.integer(1), in.size())) : std::ptrdiff_t{-1};
    Shape out;
    for (std::size_t k = 0; k < in.size(); ++k) {
        const bool gone = reduced < 0 || static_cast<std::ptrdiff_t>(k) == reduced;
        if (!gone) out.push_back(in[k]);
        else if (keepdim) out.push_back(Dim(1));
    }
    if (out_alias(call, out)) return;
    call.result = {fresh(out, out_tensor(call))};
}

// topk(self, k, dim, largest, sorted): values and indices, `dim` replaced by k (fb::topk's Dim).
void topk(RuleCall& call) {
    const auto& in = call.layout(0).sizes;
    if (in.empty()) throw RuleUnsupported("topk of a scalar");
    Shape out = in;
    out.at(static_cast<std::size_t>(wrap_dim(call.has_integer(2) ? call.integer(2) : -1, in.size()))) =
        call.dim_argument(1);
    const auto& outputs = call.output_tensors();
    if (outputs.size() != 2) throw RuleUnsupported("topk without its two outputs");
    call.result = {fresh(out, outputs[0]), fresh(out, outputs[1])};
}

void same_shape_fresh(RuleCall& call) { call.result = {fresh(call.layout(0).sizes, out_tensor(call))}; }

void mm(RuleCall& call) {
    const auto& a = call.layout(0).sizes;
    const auto& b = call.layout(1).sizes;
    if (a.size() != 2 || b.size() != 2) throw RuleUnsupported("mm needs matrices");
    call.require(a[1], Relation::EQ, b[0], "mm inner sizes");
    call.result = {fresh({a[0], b[1]}, out_tensor(call))};
}

void mv(RuleCall& call) {
    const auto& a = call.layout(0).sizes;
    const auto& v = call.layout(1).sizes;
    if (a.size() != 2 || v.size() != 1) throw RuleUnsupported("mv needs a matrix and a vector");
    call.require(a[1], Relation::EQ, v[0], "mv inner sizes");
    call.result = {fresh({a[0]}, out_tensor(call))};
}

void dot(RuleCall& call) {
    const auto& a = call.layout(0).sizes;
    const auto& b = call.layout(1).sizes;
    if (a.size() != 1 || b.size() != 1) throw RuleUnsupported("dot needs vectors");
    call.require(a[0], Relation::EQ, b[0], "dot sizes");
    call.result = {fresh({}, out_tensor(call))};
}

void bmm(RuleCall& call) {
    const auto& a = call.layout(0).sizes;
    const auto& b = call.layout(1).sizes;
    if (a.size() != 3 || b.size() != 3) throw RuleUnsupported("bmm needs batches of matrices");
    call.require(a[0], Relation::EQ, b[0], "bmm batch sizes");
    call.require(a[2], Relation::EQ, b[1], "bmm inner sizes");
    call.result = {fresh({a[0], a[1], b[2]}, out_tensor(call))};
}

void addmm(RuleCall& call) {
    const auto& m1 = call.layout(1).sizes;
    const auto& m2 = call.layout(2).sizes;
    if (m1.size() != 2 || m2.size() != 2) throw RuleUnsupported("addmm needs matrices");
    call.require(m1[1], Relation::EQ, m2[0], "addmm inner sizes");
    call.result = {fresh({m1[0], m2[1]}, out_tensor(call))};
}

// addmm_(self, mat1, mat2, beta, alpha): self += mat1 @ mat2, in place (self is the result: exactly the
// product's [n, p], an in-place operand never broadcasts to grow).
void addmm_inplace(RuleCall& call) {
    const auto& self = call.layout(0).sizes;
    const auto& m1 = call.layout(1).sizes;
    const auto& m2 = call.layout(2).sizes;
    if (self.size() != 2 || m1.size() != 2 || m2.size() != 2) throw RuleUnsupported("addmm_ needs matrices");
    call.require(m1[1], Relation::EQ, m2[0], "addmm_ inner sizes");
    call.require(self[0], Relation::EQ, m1[0], "addmm_ rows");
    call.require(self[1], Relation::EQ, m2[1], "addmm_ columns");
    alias_self(call);
}

void outer(RuleCall& call) {
    call.result = {fresh({call.layout(0).sizes.at(0), call.layout(1).sizes.at(0)}, out_tensor(call))};
}

void linear(RuleCall& call) {
    const auto& in = call.layout(0).sizes;
    const auto& w = call.layout(1).sizes;
    if (in.empty() || w.size() != 2) throw RuleUnsupported("linear shapes");
    if (call.input_count() > 2 && call.inputs[2].isTensor() &&
        fb::linear_diverges_on_meta(call.inputs[0].toTensor(), call.inputs[2].toTensor()))
        throw RuleUnsupported("on Meta, linear adds this bias out of place where CUDA adds it in place "
                              "(call fb::linear)");
    call.require(in.back(), Relation::EQ, w[1], "linear inner sizes");
    Shape out(in.begin(), in.end() - 1);
    out.push_back(w[0]);
    call.result = {fresh(out, out_tensor(call))};
}

void matmul(RuleCall& call) {
    const auto& a = call.layout(0).sizes;
    const auto& b = call.layout(1).sizes;
    if (a.empty() || b.empty()) throw RuleUnsupported("matmul of a scalar");
    if (call.is_tensor(0) && call.is_tensor(1) &&
        fb::matmul_diverges_on_meta(call.inputs[0].toTensor(), call.inputs[1].toTensor()))
        throw RuleUnsupported("on Meta, matmul folds this batch broadcast where CUDA expands it (call fb::matmul)");
    Shape out;
    if (a.size() == 1 && b.size() == 1) {
        call.require(a[0], Relation::EQ, b[0], "dot sizes");
    } else if (b.size() == 1) {
        call.require(a.back(), Relation::EQ, b[0], "matmul inner sizes");
        out.assign(a.begin(), a.end() - 1);
    } else if (a.size() == 1) {
        call.require(a[0], Relation::EQ, b[b.size() - 2], "matmul inner sizes");
        out.assign(b.begin(), b.end() - 2);
        out.push_back(b.back());
    } else {
        call.require(a.back(), Relation::EQ, b[b.size() - 2], "matmul inner sizes");
        const Shape ab(a.begin(), a.end() - 2), bb(b.begin(), b.end() - 2);
        out = broadcast(call, {&ab, &bb});
        out.push_back(a[a.size() - 2]);
        out.push_back(b.back());
    }
    const auto& actual = out_tensor(call);
    call.result = {fresh(out, actual)};
}

// ATen's computeStride (TensorUtils.cpp) on Dims: every comparison is a guard. nullopt: not viewable.
std::optional<Shape> view_strides(RuleCall& call, const Shape& old_sizes, const Shape& old_strides,
                                  const Shape& new_sizes) {
    Shape new_strides(new_sizes.size(), Dim(1));
    if (old_sizes.empty()) return Shape(new_sizes.size(), Dim(1));
    // An empty tensor always views (TensorUtils.cpp:337-359 at cf30153c): its own strides when the shape is
    // unchanged, otherwise the strides a resize would give, each later size taken as at least 1.
    if (call.decide(product(old_sizes), Relation::EQ, Dim(0))) {
        bool same = old_sizes.size() == new_sizes.size();
        for (std::size_t k = 0; same && k < old_sizes.size(); ++k)
            same = call.decide(old_sizes[k], Relation::EQ, new_sizes[k]);
        if (same) return old_strides;
        for (auto view_d = static_cast<std::int64_t>(new_sizes.size()) - 2; view_d >= 0; --view_d) {
            const auto d = static_cast<std::size_t>(view_d);
            new_strides[d] = max(new_sizes[d + 1], Dim(1)) * new_strides[d + 1];
        }
        return new_strides;
    }
    auto view_d = static_cast<std::int64_t>(new_sizes.size()) - 1;
    Dim chunk_base_stride = old_strides.back();
    Dim tensor_numel(1), view_numel(1);
    for (auto tensor_d = static_cast<std::int64_t>(old_sizes.size()) - 1; tensor_d >= 0; --tensor_d) {
        tensor_numel = tensor_numel * old_sizes[static_cast<std::size_t>(tensor_d)];
        const bool chunk_ends =
            tensor_d == 0 ||
            (call.decide(old_sizes[static_cast<std::size_t>(tensor_d - 1)], Relation::NE, Dim(1)) &&
             call.decide(old_strides[static_cast<std::size_t>(tensor_d - 1)], Relation::NE,
                         tensor_numel * chunk_base_stride));
        if (!chunk_ends) continue;
        while (view_d >= 0 && (call.decide(view_numel, Relation::LT, tensor_numel) ||
                               call.decide(new_sizes[static_cast<std::size_t>(view_d)], Relation::EQ, Dim(1)))) {
            new_strides[static_cast<std::size_t>(view_d)] = view_numel * chunk_base_stride;
            view_numel = view_numel * new_sizes[static_cast<std::size_t>(view_d)];
            --view_d;
        }
        if (call.decide(view_numel, Relation::NE, tensor_numel)) return std::nullopt;
        if (tensor_d > 0) {
            chunk_base_stride = old_strides[static_cast<std::size_t>(tensor_d - 1)];
            tensor_numel = Dim(1);
            view_numel = Dim(1);
        }
    }
    if (view_d != -1) return std::nullopt;
    return new_strides;
}

// A shape argument with at most one -1, inferred from the input's element count (with the divisibility
// recorded as a guard).
Shape infer_shape(RuleCall& call, Shape shape, const Shape& input_sizes) {
    const auto numel = product(input_sizes);
    std::optional<std::size_t> infer;
    Dim known(1);
    for (std::size_t k = 0; k < shape.size(); ++k) {
        if (!shape[k].is_symbolic() && shape[k].traced_value() == -1) {
            if (infer) throw RuleUnsupported("two inferred sizes");
            infer = k;
        } else {
            known = known * shape[k];
        }
    }
    if (infer) {
        call.require(mod(numel, known), Relation::EQ, Dim(0), "inferred size divides");
        shape[*infer] = floordiv(numel, known);
    } else {
        call.require(numel, Relation::EQ, known, "a view keeps the element count");
    }
    return shape;
}

void view(RuleCall& call) {
    const auto& in = call.layout(0);
    const auto shape = infer_shape(call, call.shape_argument(1), in.sizes);
    const auto strides = view_strides(call, in.sizes, in.strides, shape);
    if (!strides) throw RuleUnsupported("view of a non-viewable layout");
    call.result = {Layout{shape, *strides, in.offset}};
}

void unsafe_view(RuleCall& call) {
    const auto& in = call.layout(0);
    const auto shape = infer_shape(call, call.shape_argument(1), in.sizes);
    call.result = {Layout{shape, contiguous_strides(shape), in.offset}};
}

// reshape / flatten: a view when computeStride succeeds, else a contiguous copy (decided on Dims).
void reshape_to(RuleCall& call, const Shape& shape) {
    const auto& in = call.layout(0);
    const auto& actual = out_tensor(call);
    const bool aliases = actual.defined() && call.tensor(0).defined() && actual.is_alias_of(call.tensor(0));
    const auto strides = view_strides(call, in.sizes, in.strides, shape);
    if (strides.has_value() != aliases)
        throw RuleUnsupported("reshape's alias-or-copy decision differs from LibTorch's");
    if (strides) call.result = {Layout{shape, *strides, in.offset}};
    else call.result = {contiguous_layout(shape)};
}

void reshape(RuleCall& call) {
    const auto& in = call.layout(0);
    reshape_to(call, infer_shape(call, call.shape_argument(1), in.sizes));
}

void flatten(RuleCall& call) {
    const auto& in = call.layout(0).sizes;
    if (in.empty()) { reshape_to(call, {Dim(1)}); return; }
    const auto start = wrap_dim(call.has_integer(1) ? call.integer(1) : 0, in.size());
    const auto end = wrap_dim(call.has_integer(2) ? call.integer(2) : -1, in.size());
    if (start > end) throw RuleUnsupported("flatten start after end");
    if (start == end) { alias_self(call); return; }
    Shape shape(in.begin(), in.begin() + start);
    Dim merged(1);
    for (auto k = start; k <= end; ++k) merged = merged * in[static_cast<std::size_t>(k)];
    shape.push_back(merged);
    shape.insert(shape.end(), in.begin() + end + 1, in.end());
    reshape_to(call, shape);
}

void squeeze(RuleCall& call) {
    const auto& in = call.layout(0);
    std::vector<bool> drop(in.sizes.size(), false);
    if (call.input_count() == 1) {
        for (std::size_t k = 0; k < drop.size(); ++k) drop[k] = is_one(call, in.sizes[k]);
    } else {
        for (const auto d : call.integers(1)) {
            const auto k = static_cast<std::size_t>(wrap_dim(d, in.sizes.size()));
            drop[k] = is_one(call, in.sizes[k]);
        }
    }
    Layout out;
    out.offset = in.offset;
    for (std::size_t k = 0; k < drop.size(); ++k) {
        if (drop[k]) continue;
        out.sizes.push_back(in.sizes[k]);
        out.strides.push_back(in.strides[k]);
    }
    call.result = {out};
}

void unsqueeze(RuleCall& call) {
    const auto& in = call.layout(0);
    const auto d = static_cast<std::size_t>(wrap_dim(call.integer(1), in.sizes.size() + 1));
    Layout out = in;
    const Dim stride = d >= in.sizes.size() ? Dim(1) : in.sizes[d] * in.strides[d];
    out.sizes.insert(out.sizes.begin() + static_cast<std::ptrdiff_t>(d), Dim(1));
    out.strides.insert(out.strides.begin() + static_cast<std::ptrdiff_t>(d), stride);
    call.result = {out};
}

void transpose(RuleCall& call) {
    Layout out = call.layout(0);
    const auto rank = out.sizes.size();
    if (rank < 2) { call.result = {out}; return; }   // (0-d and 1-d: t and transpose(0, 0) are the tensor)
    const auto a = static_cast<std::size_t>(wrap_dim(call.op == "aten::t" ? 0 : call.integer(1), rank));
    const auto b = static_cast<std::size_t>(wrap_dim(call.op == "aten::t" ? 1 : call.integer(2), rank));
    std::swap(out.sizes[a], out.sizes[b]);
    std::swap(out.strides[a], out.strides[b]);
    call.result = {out};
}

void permute(RuleCall& call) {
    const auto& in = call.layout(0);
    const auto dims = call.integers(1);
    if (dims.size() != in.sizes.size()) throw RuleUnsupported("permute rank");
    Layout out;
    out.offset = in.offset;
    for (const auto d : dims) {
        const auto k = static_cast<std::size_t>(wrap_dim(d, in.sizes.size()));
        out.sizes.push_back(in.sizes[k]);
        out.strides.push_back(in.strides[k]);
    }
    call.result = {out};
}

// ATen's inferExpandGeometry on Dims, from the last dimension: a new leading dimension's stride is the next
// one's size times stride; a size-1 dimension expanded to another size gets stride 0.
void expand_to(RuleCall& call, const Shape& target) {
    const auto& in = call.layout(0);
    const auto ndim = static_cast<std::int64_t>(target.size());
    const auto tensor_dim = static_cast<std::int64_t>(in.sizes.size());
    if (ndim < tensor_dim) throw RuleUnsupported("expand to a lower rank");
    Layout out;
    out.offset = in.offset;
    out.sizes.assign(target.size(), Dim(1));
    out.strides.assign(target.size(), Dim(0));
    for (auto i = ndim - 1; i >= 0; --i) {
        const auto offset = ndim - 1 - i;
        const auto dim = tensor_dim - 1 - offset;
        Dim size = dim >= 0 ? in.sizes[static_cast<std::size_t>(dim)] : Dim(1);
        Dim stride = dim >= 0 ? in.strides[static_cast<std::size_t>(dim)]
                   : i == ndim - 1 ? Dim(1)
                                   : out.sizes[static_cast<std::size_t>(i + 1)] * out.strides[static_cast<std::size_t>(i + 1)];
        Dim want = target[static_cast<std::size_t>(i)];
        if (!want.is_symbolic() && want.traced_value() == -1) {
            if (dim < 0) throw RuleUnsupported("expand with -1 for a new dimension");
            want = size;
        }
        const bool equal = size.is_symbolic() || want.is_symbolic()
                               ? call.decide(size, Relation::EQ, want)
                               : size.traced_value() == want.traced_value();
        if (!equal) {
            if (!is_one(call, size)) throw RuleUnsupported("expand of a non-1 size to another size");
            size = want;
            stride = Dim(0);
        } else if (want.is_symbolic() && !size.is_symbolic()) {
            size = want;   // (equal by the guard just recorded: keep the expression)
        }
        out.sizes[static_cast<std::size_t>(i)] = size;
        out.strides[static_cast<std::size_t>(i)] = stride;
    }
    call.result = {out};
}

void expand(RuleCall& call) { expand_to(call, call.shape_argument(1)); }
void expand_as(RuleCall& call) { expand_to(call, call.layout(1).sizes); }

// slice / narrow / select: start and end clamped like ATen, on Dims.
Layout slice_layout(const Layout& in, std::size_t d, Dim start, Dim end, std::int64_t step) {
    if (step <= 0) throw RuleUnsupported("slice step must be positive");
    const Dim size = in.sizes.at(d);
    if (!start.is_symbolic() && start.traced_value() < 0) start = start + size;
    if (!end.is_symbolic() && end.traced_value() < 0) end = end + size;
    start = max(Dim(0), min(start, size));
    end = max(start, min(end, size));
    Layout out = in;
    out.sizes[d] = ceildiv(end - start, Dim(step));
    out.strides[d] = in.strides[d] * Dim(step);
    out.offset = in.offset + start * in.strides[d];
    return out;
}

void slice(RuleCall& call) {
    const auto& in = call.layout(0);
    const auto d = static_cast<std::size_t>(wrap_dim(call.has_integer(1) ? call.integer(1) : 0, in.sizes.size()));
    Dim start = call.has_integer(2) ? call.dim_argument(2) : Dim(0);
    Dim end = call.has_integer(3) ? call.dim_argument(3) : in.sizes[d];
    if (!end.is_symbolic() && end.traced_value() >= INT64_C(1) << 62) end = in.sizes[d];
    const auto step = call.has_integer(4) ? call.integer(4) : 1;
    call.result = {slice_layout(in, d, start, end, step)};
}

void narrow(RuleCall& call) {
    const auto& in = call.layout(0);
    const auto d = static_cast<std::size_t>(wrap_dim(call.integer(1), in.sizes.size()));
    Dim start = call.dim_argument(2);
    const Dim length = call.dim_argument(3);
    if (!start.is_symbolic() && start.traced_value() < 0) start = start + in.sizes[d];
    call.require(start + length, Relation::LE, in.sizes[d], "narrow stays inside the dimension");
    Layout out = in;
    out.sizes[d] = length;
    out.offset = in.offset + start * in.strides[d];
    call.result = {out};
}

void select(RuleCall& call) {
    const auto& in = call.layout(0);
    const auto d = static_cast<std::size_t>(wrap_dim(call.integer(1), in.sizes.size()));
    Dim index = call.dim_argument(2);
    if (!index.is_symbolic() && index.traced_value() < 0) index = index + in.sizes[d];
    Layout out;
    out.offset = in.offset + index * in.strides[d];
    for (std::size_t k = 0; k < in.sizes.size(); ++k) {
        if (k == d) continue;
        out.sizes.push_back(in.sizes[k]);
        out.strides.push_back(in.strides[k]);
    }
    call.result = {out};
}

void as_strided(RuleCall& call) {
    Layout out;
    out.sizes = call.shape_argument(1);
    out.strides = call.shape_argument(2);
    out.offset = call.input_count() > 3 && call.has_integer(3) ? call.dim_argument(3) : call.layout(0).offset;
    call.result = {out};
}

void unfold(RuleCall& call) {
    const auto& in = call.layout(0);
    if (in.sizes.empty()) throw RuleUnsupported("unfold of a 0-d tensor");
    const auto d = static_cast<std::size_t>(wrap_dim(call.integer(1), in.sizes.size()));
    const Dim size = call.dim_argument(2);
    const auto step = call.integer(3);
    Layout out = in;
    out.sizes[d] = floordiv(in.sizes[d] - size, Dim(step)) + Dim(1);
    out.strides[d] = in.strides[d] * Dim(step);
    out.sizes.push_back(size);
    out.strides.push_back(in.strides[d]);
    call.result = {out};
}

void split_pieces(RuleCall& call, std::size_t d, const Dim& piece) {
    const auto& in = call.layout(0);
    const Dim n = in.sizes.at(d);
    const auto outputs = call.output_tensors();
    const Dim count = max(Dim(1), ceildiv(n, piece));
    call.require(count, Relation::EQ, Dim(static_cast<std::int64_t>(outputs.size())), "split piece count");
    call.result.clear();
    for (std::size_t k = 0; k < outputs.size(); ++k) {
        Layout l = in;
        const Dim start = piece * Dim(static_cast<std::int64_t>(k));
        l.sizes[d] = k + 1 == outputs.size() ? n - start : piece;
        l.offset = in.offset + start * in.strides[d];
        call.result.push_back(l);
    }
}

void split(RuleCall& call) {
    const auto& in = call.layout(0);
    const auto d = static_cast<std::size_t>(wrap_dim(call.has_integer(2) ? call.integer(2) : 0, in.sizes.size()));
    split_pieces(call, d, call.dim_argument(1));
}

void chunk(RuleCall& call) {
    const auto& in = call.layout(0);
    const auto d = static_cast<std::size_t>(wrap_dim(call.has_integer(2) ? call.integer(2) : 0, in.sizes.size()));
    const auto chunks = call.integer(1);
    split_pieces(call, d, ceildiv(in.sizes[d], Dim(chunks)));
}

void cat(RuleCall& call) {
    const auto d_arg = call.has_integer(1) ? call.integer(1) : 0;
    const auto& layouts = call.input_layouts.at(0);
    std::optional<Shape> base;
    Dim joined(0);
    std::size_t d = 0;
    for (const auto& l : layouts) {
        // (a legacy empty [0] input is skipped, as ATen does)
        if (l.sizes.size() == 1 && !l.sizes[0].is_symbolic() && l.sizes[0].traced_value() == 0) continue;
        if (!base) {
            base = l.sizes;
            d = static_cast<std::size_t>(wrap_dim(d_arg, l.sizes.size()));
        } else {
            if (l.sizes.size() != base->size()) throw RuleUnsupported("cat ranks differ");
            for (std::size_t k = 0; k < base->size(); ++k)
                if (k != d) call.require((*base)[k], Relation::EQ, l.sizes[k], "cat sizes agree off the joined dim");
        }
        joined = joined + l.sizes[d];
    }
    if (!base) throw RuleUnsupported("cat of nothing");
    Shape out = *base;
    out[d] = joined;
    call.result = {fresh(out, out_tensor(call))};
}

// stack: its own rule, not a transparent composite. LibTorch's decomposition (cat, then a view to sizes it
// computes as plain numbers) would pin those sizes as constants, guarded only by the element count, so a
// binding of equal count but other sizes would be answered with the traced shape (plan_rules_check, 12-17:
// [4, 2, 9] answered for [6, 2, 6], 72 elements each).
void stack(RuleCall& call) {
    const auto d_arg = call.has_integer(1) ? call.integer(1) : 0;
    const auto& layouts = call.input_layouts.at(0);
    if (layouts.empty()) throw RuleUnsupported("stack of nothing");
    const auto& base = layouts.front().sizes;
    for (std::size_t i = 1; i < layouts.size(); ++i) {
        if (layouts[i].sizes.size() != base.size()) throw RuleUnsupported("stack ranks differ");
        for (std::size_t k = 0; k < base.size(); ++k)
            call.require(base[k], Relation::EQ, layouts[i].sizes[k], "stack inputs agree in size");
    }
    const auto d = static_cast<std::size_t>(wrap_dim(d_arg, base.size() + 1));
    Shape out = base;
    out.insert(out.begin() + static_cast<std::ptrdiff_t>(d), Dim(static_cast<std::int64_t>(layouts.size())));
    call.result = {fresh(out, out_tensor(call))};
}

// contiguous: an alias when the layout is already contiguous in the format asked for (decided on Dims, the
// one port: layout_facts), else a copy.
void contiguous(RuleCall& call) {
    const auto& in = call.layout(0);
    const auto& actual = out_tensor(call);
    const bool aliases = actual.unsafeGetTensorImpl() == call.tensor(0).unsafeGetTensorImpl();
    const auto format = call.input_count() > 1 && call.inputs[1].isInt()
                            ? static_cast<c10::MemoryFormat>(call.integer(1)) : c10::MemoryFormat::Contiguous;
    // (Preserve: LibTorch returns a contiguous input itself and throws for any other; only the alias is ruled)
    if (format != c10::MemoryFormat::Contiguous && format != c10::MemoryFormat::ChannelsLast &&
        format != c10::MemoryFormat::ChannelsLast3d && !(format == c10::MemoryFormat::Preserve && aliases))
        throw RuleUnsupported("contiguous to a memory format that is no layout");
    const auto facts = layout_facts(in, [&](const Dim& a, Relation rel, const Dim& b) { return call.decide(a, rel, b); });
    if (facts.is_contiguous(format) != aliases)
        throw RuleUnsupported("contiguous's copy decision differs from LibTorch's");
    // (a copy to channels-last: its dimension order is LibTorch's output's; R1 checks every stride)
    call.result = {aliases ? in : format == c10::MemoryFormat::Contiguous ? contiguous_layout(in.sizes)
                                                                           : fresh(in.sizes, actual)};
}

void clone_like(RuleCall& call) { call.result = {fresh(call.layout(0).sizes, out_tensor(call))}; }

void copy_into(RuleCall& call) {
    const auto& self = call.layout(0).sizes;
    const auto& src = call.layout(1).sizes;
    const auto b = broadcast(call, {&self, &src});
    if (b.size() != self.size()) throw RuleUnsupported("copy_ source of higher rank");
    alias_self(call);
}

void factory_sized(RuleCall& call) {
    const auto sizes = call.shape_argument(0);
    call.result = {fresh(sizes, out_tensor(call))};
}

void empty_strided(RuleCall& call) {
    Layout l;
    l.sizes = call.shape_argument(0);
    l.strides = call.shape_argument(1);
    l.offset = Dim(0);
    call.result = {l};
}

void like_factory(RuleCall& call) { call.result = {fresh(call.layout(0).sizes, out_tensor(call))}; }

// a 0-dimensional fresh tensor
void scalar_tensor(RuleCall& call) { call.result = {Layout{{}, {}, Dim(0)}}; }

void arange(RuleCall& call) {
    // arange(end, dtype, layout, device, pin) | arange.start(start, end, ...) | arange.start_step(start, end,
    // step, ...): the overload is told by the argument count (the four trailing options are always boxed,
    // a dtype as an integer, so the leading numbers cannot be told by type)
    const auto bounds = static_cast<std::int64_t>(call.input_count()) - 4;
    if (bounds < 1 || bounds > 3) throw RuleUnsupported("arange with an unexpected argument count");
    for (std::int64_t i = 0; i < bounds; ++i)
        if (!call.inputs[static_cast<std::size_t>(i)].isInt()) throw RuleUnsupported("arange with floating-point bounds");
    Dim start(0), end(0), step(1);
    if (bounds == 1) end = call.dim_argument(0);
    else {
        start = call.dim_argument(0);
        end = call.dim_argument(1);
        if (bounds == 3) step = call.dim_argument(2);
    }
    if (step.traced_value() <= 0) throw RuleUnsupported("arange with a non-positive step");
    call.result = {contiguous_layout({max(Dim(0), ceildiv(end - start, step))})};
}

void linspace(RuleCall& call) {
    // linspace(start, end, steps, ...)
    for (std::size_t i = 2; i < call.input_count(); ++i) {
        if (call.inputs[i].isInt()) { call.result = {contiguous_layout({call.dim_argument(i)})}; return; }
    }
    throw RuleUnsupported("linspace without a step count");
}

void pad_sides(RuleCall& call) {
    const auto& in = call.layout(0).sizes;
    const auto pads = call.shape_argument(1);
    if (pads.size() % 2 != 0 || pads.size() / 2 > in.size()) throw RuleUnsupported("pad list");
    Shape out = in;
    for (std::size_t p = 0; p < pads.size() / 2; ++p) {
        const auto d = in.size() - 1 - p;
        out[d] = in[d] + pads[2 * p] + pads[2 * p + 1];
    }
    call.result = {fresh(out, out_tensor(call))};
}

void upsample(RuleCall& call) {
    const auto& in = call.layout(0).sizes;
    const auto spatial = call.op.find("1d") != std::string_view::npos ? 1u
                       : call.op.find("3d") != std::string_view::npos ? 3u : 2u;
    if (in.size() < spatial) throw RuleUnsupported("upsample rank");
    Shape out = in;
    const auto& size_arg = call.inputs.at(1);
    if (!size_arg.isNone()) {
        const auto size = call.shape_argument(1);
        if (size.size() != spatial) throw RuleUnsupported("upsample output size rank");
        for (std::size_t k = 0; k < spatial; ++k) out[in.size() - spatial + k] = size[k];
    } else {
        // scale factors: exact integer scales only (a real scale would decide a shape in floating point)
        std::optional<std::size_t> scales_at;
        for (std::size_t i = 2; i < call.input_count(); ++i)
            if (call.inputs[i].isDoubleList() || call.inputs[i].isList()) { scales_at = i; break; }
        if (!scales_at) throw RuleUnsupported("upsample without a size or scales");
        const auto scales = call.inputs[*scales_at].toDoubleVector();
        if (scales.size() != spatial) throw RuleUnsupported("upsample scale rank");
        for (std::size_t k = 0; k < spatial; ++k) {
            const auto s = scales[k];
            const auto integral = static_cast<std::int64_t>(s);
            if (static_cast<double>(integral) != s || integral < 1)
                throw RuleUnsupported("upsample by a non-integer scale");
            out[in.size() - spatial + k] = in[in.size() - spatial + k] * Dim(integral);
        }
    }
    call.result = {fresh(out, out_tensor(call))};
}

void pixel_shuffle(RuleCall& call) {
    const auto& in = call.layout(0).sizes;
    const auto r = call.integer(1);
    if (in.size() < 3) throw RuleUnsupported("pixel_shuffle rank");
    const auto c = in.size() - 3;
    call.require(mod(in[c], Dim(r * r)), Relation::EQ, Dim(0), "pixel_shuffle channels divide by r^2");
    Shape out = in;
    out[c] = floordiv(in[c], Dim(r * r));
    out[c + 1] = in[c + 1] * Dim(r);
    out[c + 2] = in[c + 2] * Dim(r);
    call.result = {fresh(out, out_tensor(call))};
}

void repeat(RuleCall& call) {
    const auto& in = call.layout(0).sizes;
    const auto reps = call.shape_argument(1);
    if (reps.size() < in.size()) throw RuleUnsupported("repeat with fewer repeats than dimensions");
    Shape out(reps.size(), Dim(1));
    const auto lead = reps.size() - in.size();
    for (std::size_t k = 0; k < reps.size(); ++k)
        out[k] = k < lead ? reps[k] : in[k - lead] * reps[k];
    call.result = {fresh(out, out_tensor(call))};
}

void index_select(RuleCall& call) {
    const auto& in = call.layout(0).sizes;
    if (in.empty()) throw RuleUnsupported("index_select of a 0-d tensor");
    const auto d = static_cast<std::size_t>(wrap_dim(call.integer(1), in.size()));
    const auto& index = call.layout(2).sizes;
    Shape out = in;
    out[d] = product(index);
    call.result = {fresh(out, out_tensor(call))};
}

// index(self, indices): ATen's advanced indexing (TensorAdvancedIndexing.cpp, index's meta via
// make_info/restride_src). `indices` holds at most self's rank entries, None or an integer tensor; the defined
// ones broadcast together to B. When they sit at adjacent positions, B replaces them in place (self's sizes
// before the first, B, then self's sizes after the last); when apart, B comes first, then every dimension no
// index names (in order, the trailing ones beyond the list included). A mask (bool or uint8) selects as many
// elements as are true: a size from the data, not ruled. (A None item has no layout: list items flattened.)
void index(RuleCall& call) {
    const auto& in = call.layout(0).sizes;
    if (in.empty()) throw RuleUnsupported("index of a 0-d tensor");
    const auto list = call.inputs.at(1).toListRef();
    if (list.size() > in.size()) throw RuleUnsupported("more indices than dimensions");
    std::vector<const Shape*> indexed;
    std::vector<bool> named(in.size(), false);
    std::size_t layout = 0, first = in.size(), last = 0;
    for (std::size_t p = 0; p < list.size(); ++p) {
        if (!list[p].isTensor()) continue;
        const auto& t = list[p].toTensor();
        const auto k = layout++;
        if (!t.defined()) continue;
        if (t.scalar_type() != c10::kLong && t.scalar_type() != c10::kInt)
            throw RuleUnsupported("index by a mask (bool or uint8)");
        indexed.push_back(&call.layout(1, k).sizes);
        named[p] = true;
        first = std::min(first, p);
        last = p;
    }
    if (indexed.empty()) throw RuleUnsupported("index with no index tensor");
    const Shape b = broadcast(call, indexed);
    bool adjacent = true;
    for (std::size_t p = first; p <= last; ++p) adjacent = adjacent && named[p];
    Shape out;
    if (adjacent) {
        out.insert(out.end(), in.begin(), in.begin() + static_cast<std::ptrdiff_t>(first));
        out.insert(out.end(), b.begin(), b.end());
        out.insert(out.end(), in.begin() + static_cast<std::ptrdiff_t>(last) + 1, in.end());
    } else {
        out = b;
        for (std::size_t p = 0; p < in.size(); ++p)
            if (!named[p]) out.push_back(in[p]);
    }
    if (out_alias(call, out)) return;
    call.result = {fresh(out, out_tensor(call))};
}

// repeat_interleave(self, repeats, dim=None, *, output_size=None): with integer repeats r, dim d's size times
// r, or with no dim the flattened tensor's (numel times r, 1-d). With a tensor of repeats the size is their sum
// (data): ruled only when output_size gives it. repeat_interleave(repeats) alone (no self) is data: not ruled.
void repeat_interleave(RuleCall& call) {
    // (the self overloads take 4 arguments, repeats alone 2: an integer at position 1 is output_size there)
    if (call.input_count() != 4 || !call.is_tensor(0)) throw RuleUnsupported("repeat_interleave of repeats alone");
    const auto& in = call.layout(0).sizes;
    std::optional<Dim> along;   // (the repeated dimension's new size)
    std::optional<std::size_t> d;
    if (call.has_integer(2)) {
        if (in.empty()) throw RuleUnsupported("repeat_interleave of a 0-d tensor along a dim");
        d = static_cast<std::size_t>(wrap_dim(call.integer(2), in.size()));
    }
    const Dim base = d ? in[*d] : product(in);
    if (call.has_integer(1)) along = base * call.dim_argument(1);
    else if (call.has_integer(3)) along = call.dim_argument(3);
    else throw RuleUnsupported("repeat_interleave by a tensor of repeats without output_size");
    Shape out;
    if (!d) out = {*along};
    else { out = in; out[*d] = *along; }
    if (out_alias(call, out)) return;
    call.result = {fresh(out, out_tensor(call))};
}

void embedding(RuleCall& call) {
    const auto& weight = call.layout(0).sizes;
    Shape out = call.layout(1).sizes;
    if (weight.size() != 2) throw RuleUnsupported("embedding weight rank");
    out.push_back(weight[1]);
    call.result = {fresh(out, out_tensor(call))};
}

void convolution(RuleCall& call) {
    // convolution(input, weight, bias, stride, padding, dilation, transposed, output_padding, groups)
    const auto& in = call.layout(0).sizes;
    const auto& w = call.layout(1).sizes;
    const auto stride = call.integers(3), padding = call.integers(4), dilation = call.integers(5);
    const bool transposed = call.inputs.at(6).toBool();
    const auto output_padding = call.integers(7);
    const auto groups = call.integer(8);
    if (in.size() < 3) throw RuleUnsupported("convolution input rank");
    const auto spatial = in.size() - 2;
    if (w.size() != in.size()) throw RuleUnsupported("convolution weight rank");
    const auto at = [](const std::vector<std::int64_t>& v, std::size_t k) { return v.size() == 1 ? v[0] : v.at(k); };
    Shape out{in[0], transposed ? w[1] * Dim(groups) : w[0]};
    for (std::size_t k = 0; k < spatial; ++k) {
        const Dim x = in[2 + k];
        const Dim kernel = w[2 + k];
        const auto s = at(stride, k), p = at(padding, k), dl = at(dilation, k);
        if (transposed) {
            out.push_back((x - Dim(1)) * Dim(s) - Dim(2 * p) + Dim(dl) * (kernel - Dim(1)) +
                          Dim(at(output_padding, k)) + Dim(1));
        } else {
            out.push_back(conv_output_side(x, kernel, s, p, dl));
        }
    }
    call.result = {fresh(out, out_tensor(call))};
}

// avg_pool2d(self, kernel_size, stride, padding, ceil_mode, count_include_pad, divisor_override): the
// convolution's side formula (dilation 1; an empty stride is the kernel). ceil_mode's last-window rule
// (PyTorch pooling_output_shape) is not ruled.
void avg_pool2d(RuleCall& call) {
    const auto& in = call.layout(0).sizes;
    if (in.size() != 3 && in.size() != 4) throw RuleUnsupported("avg_pool2d input rank");
    const auto kernel = call.integers(1);
    auto stride = call.integers(2);
    const auto padding = call.integers(3);
    if (call.inputs.at(4).toBool()) throw RuleUnsupported("avg_pool2d ceil_mode");
    if (stride.empty()) stride = kernel;
    const auto at = [](const std::vector<std::int64_t>& v, std::size_t k) { return v.size() == 1 ? v[0] : v.at(k); };
    Shape out(in.begin(), in.end() - 2);
    for (std::size_t k = 0; k < 2; ++k)
        out.push_back(conv_output_side(in[in.size() - 2 + k], Dim(at(kernel, k)), at(stride, k), at(padding, k), 1));
    call.result = {fresh(out, out_tensor(call))};
}

void native_layer_norm(RuleCall& call) {
    // (input, normalized_shape, weight, bias, eps) -> (out, mean, rstd)
    const auto& in = call.layout(0).sizes;
    const auto normalized = call.integers(1).size();
    if (normalized > in.size()) throw RuleUnsupported("layer_norm normalized rank");
    Shape stat(in.begin(), in.end() - static_cast<std::ptrdiff_t>(normalized));
    for (std::size_t k = 0; k < normalized; ++k) stat.push_back(Dim(1));
    const auto outs = call.output_tensors();
    call.result = {fresh(in, outs.at(0)), fresh(stat, outs.at(1)), fresh(stat, outs.at(2))};
}

void native_group_norm(RuleCall& call) {
    // (input, weight, bias, N, C, HxW, group, eps) -> (out, mean [N, group], rstd [N, group]); N from the
    // input's layout (the composite passes it as a plain integer computed from the size)
    const auto& in = call.layout(0).sizes;
    const auto group = call.integer(6);
    const auto outs = call.output_tensors();
    const Shape stat{in.at(0), Dim(group)};
    call.result = {fresh(in, outs.at(0)), fresh(stat, outs.at(1)), fresh(stat, outs.at(2))};
}

void meshgrid(RuleCall& call) {
    const auto& layouts = call.input_layouts.at(0);
    Shape sizes;
    for (const auto& l : layouts) sizes.push_back(product(l.sizes));
    const auto outs = call.output_tensors();
    if (outs.size() != layouts.size()) throw RuleUnsupported("meshgrid outputs");
    bool xy = false;
    if (call.input_count() > 1 && call.inputs[1].isString()) xy = call.inputs[1].toStringRef() == "xy";
    Shape grid = sizes;
    if (xy && grid.size() >= 2) std::swap(grid[0], grid[1]);
    call.result.clear();
    for (std::size_t i = 0; i < layouts.size(); ++i) {
        Layout l;
        l.sizes = grid;
        l.strides.assign(grid.size(), Dim(0));
        auto axis = i;
        if (xy && grid.size() >= 2 && i < 2) axis = 1 - i;
        l.strides[axis] = layouts[i].strides.empty() ? Dim(1) : layouts[i].strides.back();
        l.offset = layouts[i].offset;
        call.result.push_back(l);
    }
}

// ---- the table ---------------------------------------------------------------------------------------------

struct Entry {
    RuleKind kind;
    RuleFn fn;
};

// Keyed by the literal names below (string views of static storage): a lookup allocates nothing.
const std::unordered_map<std::string_view, Entry>& table() {
    static const auto t = [] {
        std::unordered_map<std::string_view, Entry> m;
        const auto ruled = [&](std::initializer_list<const char*> names, RuleFn fn) {
            for (const auto* n : names) m[n] = Entry{RuleKind::Ruled, fn};
        };
        // (a view computed from the input's sizes and strides alone: S9 does not ask for its input's facts.
        // reshape is one: whether it copies is decided on the Dims, by its own rule)
        const auto viewed = [&](std::initializer_list<const char*> names, RuleFn fn) {
            for (const auto* n : names) m[n] = Entry{RuleKind::View, fn};
        };
        const auto transparent = [&](std::initializer_list<const char*> names) {
            for (const auto* n : names) m[n] = Entry{RuleKind::Transparent, nullptr};
        };
        ruled({"aten::silu", "aten::gelu", "aten::sigmoid", "aten::tanh", "aten::sin", "aten::cos", "aten::acos", "aten::exp",
               "aten::log", "aten::sqrt", "aten::rsqrt", "aten::softplus", "aten::abs", "aten::neg", "aten::floor", "aten::round", "aten::round_",
               "aten::reciprocal", "aten::square", "aten::relu", "aten::leaky_relu", "aten::nan_to_num",
               "aten::clamp", "aten::clamp_min", "aten::clamp_max", "aten::pow", "aten::add", "aten::sub",
               "aten::mul", "aten::div", "aten::where", "aten::addcmul", "aten::masked_fill", "aten::ne",
               "aten::eq", "aten::gt", "aten::ge", "aten::lt", "aten::le", "aten::logical_and",
               "aten::logical_or", "aten::logical_not", "aten::bitwise_and", "aten::bitwise_or",
               "aten::bitwise_xor", "aten::bitwise_not", "aten::__and__", "aten::__or__", "aten::__xor__",
               "aten::bitwise_left_shift", "aten::bitwise_right_shift", "aten::__lshift__", "aten::__rshift__",
               "aten::silu_", "aten::gelu_", "aten::cos_", "aten::rsqrt_", "aten::reciprocal_", "aten::square_",
               "aten::pow_", "aten::add_", "aten::sub_", "aten::mul_", "aten::div_", "aten::clamp_",
               "aten::clamp_min_", "aten::leaky_relu_", "aten::relu_", "aten::addcmul_", "aten::masked_fill_",
               "aten::fill_", "aten::zero_", "aten::normal_", "aten::triu_", "aten::tril_", "aten::nan_to_num_",
               "aten::bitwise_and_", "aten::bitwise_or_", "aten::bitwise_xor_", "aten::bitwise_not_",
               "aten::bitwise_left_shift_", "aten::bitwise_right_shift_", "aten::__iand__", "aten::__ior__",
               "aten::__ixor__", "aten::__ilshift__", "aten::__irshift__"},
              elementwise);
        ruled({"aten::sum", "aten::mean", "aten::amax"}, reduction);
        ruled({"aten::linalg_vector_norm"}, vector_norm);
        ruled({"aten::eye"}, eye);
        ruled({"aten::baddbmm"}, baddbmm);
        ruled({"aten::linalg_cholesky_ex"}, cholesky_ex);
        ruled({"aten::topk"}, topk);
        ruled({"aten::argmax", "aten::argmin"}, argreduce);
        ruled({"aten::cumprod", "aten::cumsum", "aten::_softmax", "aten::flip"}, same_shape_fresh);
        ruled({"aten::mm"}, mm);
        ruled({"aten::bmm"}, bmm);
        ruled({"aten::mv"}, mv);
        ruled({"aten::dot"}, dot);
        ruled({"aten::addmm"}, addmm);
        ruled({"aten::addmm_"}, addmm_inplace);
        ruled({"aten::outer"}, outer);
        ruled({"aten::linear"}, linear);
        ruled({"aten::matmul"}, matmul);
        viewed({"aten::view"}, view);
        viewed({"aten::_unsafe_view"}, unsafe_view);
        viewed({"aten::reshape"}, reshape);
        viewed({"aten::flatten"}, flatten);
        viewed({"aten::squeeze"}, squeeze);
        viewed({"aten::unsqueeze"}, unsqueeze);
        viewed({"aten::transpose", "aten::t"}, transpose);
        viewed({"aten::permute"}, permute);
        viewed({"aten::expand"}, expand);
        viewed({"aten::expand_as"}, expand_as);
        viewed({"aten::slice"}, slice);
        viewed({"aten::narrow"}, narrow);
        viewed({"aten::select"}, select);
        viewed({"aten::as_strided"}, as_strided);
        viewed({"aten::unfold"}, unfold);
        viewed({"aten::split"}, split);
        viewed({"aten::chunk"}, chunk);
        ruled({"aten::cat"}, cat);
        ruled({"aten::stack"}, stack);
        ruled({"aten::contiguous"}, contiguous);
        ruled({"aten::clone", "aten::_to_copy"}, clone_like);
        ruled({"aten::copy_"}, copy_into);
        ruled({"aten::empty", "aten::zeros", "aten::ones", "aten::randn", "aten::full"}, factory_sized);
        ruled({"aten::empty_strided"}, empty_strided);
        ruled({"aten::empty_like", "aten::zeros_like", "aten::ones_like", "aten::randn_like"}, like_factory);
        ruled({"aten::scalar_tensor"}, scalar_tensor);
        ruled({"aten::arange"}, arange);
        ruled({"aten::linspace"}, linspace);
        ruled({"aten::constant_pad_nd", "aten::reflection_pad1d", "aten::reflection_pad2d",
               "aten::reflection_pad3d", "aten::replication_pad1d", "aten::replication_pad2d",
               "aten::replication_pad3d"}, pad_sides);
        ruled({"aten::upsample_nearest2d", "aten::upsample_bilinear2d", "aten::upsample_bicubic2d",
               "aten::_upsample_bilinear2d_aa", "aten::_upsample_bicubic2d_aa"}, upsample);
        ruled({"aten::pixel_shuffle"}, pixel_shuffle);
        ruled({"aten::repeat"}, repeat);
        ruled({"aten::index_select"}, index_select);
        ruled({"aten::index"}, index);
        ruled({"aten::repeat_interleave"}, repeat_interleave);
        ruled({"aten::embedding"}, embedding);
        ruled({"aten::convolution"}, convolution);
        ruled({"aten::avg_pool2d"}, avg_pool2d);
        ruled({"aten::native_layer_norm"}, native_layer_norm);
        ruled({"aten::native_group_norm"}, native_group_norm);
        ruled({"aten::meshgrid"}, meshgrid);
        viewed({"aten::detach", "detach", "aten::alias"}, alias_self);
        ruled({"aten::index_copy_"}, alias_self);
        ruled({"aten::resize_"}, [](RuleCall& call) {
            // the grown storage is a fresh allocation spanning the new contiguous layout
            const auto sizes = call.shape_argument(1);
            call.result = {fresh(sizes, out_tensor(call))};
        });
        ruled({"aten::_has_compatible_shallow_copy_type", "aten::result_type"}, no_tensor_output);
        ruled({"aten::item", "aten::_local_scalar_dense", "aten::searchsorted"}, scalar_reader);
        // (composites whose children are ruled: isinf is abs then eq, a temporary between them; R2 refuses a
        //  ruled operator's own temporaries)
        transparent({"aten::isinf", "aten::isnan", "aten::isfinite"});
        // (linalg_cholesky is linalg_cholesky_ex and an error check that reads nothing on Meta)
        transparent({"aten::linalg_cholesky"});
        ruled({"aten::_linalg_check_errors"}, no_tensor_output);
        transparent({"aten::to", "aten::conv1d", "aten::conv2d", "aten::conv3d", "aten::conv_transpose1d",
                     "aten::layer_norm", "aten::group_norm", "aten::softmax"});
        // (movedim is a permute, unflatten a view -- its nested view/reshape takes fb::unflatten's whole
        // shape --, pad a call of the padding operator, which asks for itself: none reads a flag, and
        // asking at their call guarded facts nothing used)
        for (const auto* n : {"aten::movedim", "aten::pad", "aten::_pad_enum", "aten::unflatten"})
            m[n] = Entry{RuleKind::TransparentView, nullptr};
        return m;
    }();
    return t;
}

}  // namespace

LayoutFacts layout_facts(const Layout& l, const Decide& decide) {
    const auto rank = l.sizes.size();
    if (l.strides.size() != rank) throw RuleUnsupported("a layout's strides are not its rank");
    const auto is = [&](const Dim& a, Relation rel, const Dim& b) { return decide(a, rel, b); };
    // Contiguity.h _compute_contiguous and the channels-last forms: the dimensions from the innermost out,
    // a dimension of size 1 skipped, each stride the product of the sizes inside it.
    const auto dense_in = [&](std::initializer_list<std::size_t> order) {
        Dim expected(1);
        for (const auto d : order) {
            if (is(l.sizes[d], Relation::EQ, Dim(1))) continue;
            if (is(l.strides[d], Relation::NE, expected)) return false;
            expected = expected * l.sizes[d];
        }
        return true;
    };
    // MemoryFormat.h is_channels_last_strides_2d_s4 / _3d_s5.
    const auto strides_like = [&](std::initializer_list<std::size_t> order) {
        Dim least(0);
        if (is(l.strides[1], Relation::EQ, Dim(0))) return false;
        for (const auto d : order) {
            if (is(l.sizes[d], Relation::EQ, Dim(0))) return false;
            if (is(l.strides[d], Relation::LT, least)) return false;
            if (d == 0 && is(least, Relation::EQ, l.strides[1])) return false;
            least = l.strides[d];
            if (is(l.sizes[d], Relation::GT, Dim(1))) least = least * l.sizes[d];
        }
        return true;
    };
    // Contiguity.h _compute_non_overlapping_and_dense.
    const auto non_overlapping_and_dense = [&] {
        if (rank == 1) return is(l.sizes[0], Relation::LT, Dim(2)) || is(l.strides[0], Relation::EQ, Dim(1));
        std::vector<std::size_t> order(rank);
        std::iota(order.begin(), order.end(), 0);
        // (by stride, the dimensions of size 0 and 1 last; the comparisons are decisions as any other: a
        // binding where they all hold sorts the same way)
        std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
            if (is(l.sizes[a], Relation::LT, Dim(2))) return false;
            if (is(l.sizes[b], Relation::LT, Dim(2))) return true;
            return is(l.strides[a], Relation::LT, l.strides[b]);
        });
        Dim required(1);
        for (const auto d : order) {
            if (is(l.sizes[d], Relation::LT, Dim(2))) return true;
            if (is(l.strides[d], Relation::NE, required)) return false;
            required = required * l.sizes[d];
        }
        return true;
    };
    LayoutFacts f;
    // (_compute_contiguous: no elements is contiguous)
    bool empty = false;
    for (std::size_t d = 0; d < rank && !empty; ++d) empty = is(l.sizes[d], Relation::EQ, Dim(0));
    if (empty) {
        f.contiguous = true;
    } else {
        Dim expected(1);
        f.contiguous = true;
        for (std::size_t d = rank; d-- > 0 && f.contiguous;) {
            if (is(l.sizes[d], Relation::EQ, Dim(1))) continue;
            if (is(l.strides[d], Relation::NE, expected)) f.contiguous = false;
            else expected = expected * l.sizes[d];
        }
    }
    // TensorImpl.h _refresh_contiguous, with its short-circuits in its order.
    if (rank == 4) {
        f.channels_last_contiguous = dense_in({1, 3, 2, 0});
        f.channels_last = strides_like({1, 3, 2, 0});
        f.non_overlapping_and_dense = f.contiguous || f.channels_last_contiguous || non_overlapping_and_dense();
    } else if (rank == 5) {
        // (_compute_channels_last_contiguous_2d is false at every rank but 4; is_channels_last_strides_2d too)
        f.channels_last_3d_contiguous = !f.channels_last_contiguous && dense_in({1, 4, 3, 2, 0});
        f.channels_last_3d = !f.channels_last && strides_like({1, 4, 3, 2, 0});
        f.non_overlapping_and_dense = f.contiguous || f.channels_last_contiguous || f.channels_last_3d_contiguous ||
                                      non_overlapping_and_dense();
    } else {
        f.non_overlapping_and_dense = f.contiguous || non_overlapping_and_dense();
    }
    return f;
}

RuleKind rule_kind(std::string_view op) {
    const auto& t = table();
    const auto it = t.find(op);
    return it == t.end() ? RuleKind::Unknown : it->second.kind;
}

void apply_rule(RuleCall& call) {
    const auto& t = table();
    const auto it = t.find(call.op);
    if (it == t.end() || (it->second.kind != RuleKind::Ruled && it->second.kind != RuleKind::View) || !it->second.fn)
        throw RuleUnsupported("no rule");
    it->second.fn(call);
}

}  // namespace foxburrow::plan
