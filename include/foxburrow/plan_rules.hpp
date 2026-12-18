#pragma once

// Shape rules: one per operator the engine calls (design-unified-plan-system-2026-12-16.md §6).
//
// A rule carries shadow layouts from an operator's inputs to its outputs. It reads the inputs' layouts (Dims)
// and the operator's plain arguments; it never calls an ATen operator. Plain integers given where an input is
// symbolic are constants, and whatever equalities the shapes then require are recorded as guards (S2). A
// rule that meets a case it does not model throws RuleUnsupported: the trace then makes no template (S8).

#include "foxburrow/plan_trace.hpp"

#include <ATen/core/ivalue.h>

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace at { struct RecordFunction; }

namespace foxburrow::plan {

struct RuleUnsupported : std::runtime_error {
    using std::runtime_error::runtime_error;
};

enum class RuleKind : std::uint8_t {
    Ruled,          // has its own rule; operators nested inside it are not ruled again
    View,           // Ruled, and its result is a view computed from its input's sizes and strides alone: it
                    // reads none of the input's layout flags (S9: its inputs' facts are not asked for)
    Transparent,    // a composite whose decomposition reads ranks and dtypes only: its nested operators are ruled
    TransparentView,// Transparent, and its own body reads no layout flag of its inputs (it only views them, or
                    // hands them to nested operators that ask for themselves): S9 asks nothing at its call
    Unknown,        // no rule: the trace makes no template
};
RuleKind rule_kind(std::string_view op);

class RuleCall {
public:
    RuleCall(std::string_view op, PlanTrace& trace, std::vector<c10::IValue> inputs,
             std::vector<std::vector<Layout>> input_layouts);

    std::string_view op;
    PlanTrace& trace;
    std::vector<c10::IValue> inputs;
    std::vector<std::vector<Layout>> input_layouts;   // per input: one layout per tensor (lists flattened)
    std::vector<c10::IValue> outputs;                 // set before the rule runs
    std::vector<at::Tensor> output_list;              // the output tensors, flattened (lists expanded)
    std::vector<Layout> result;                       // the rule's output: one per output tensor, flattened
    // The recorded call (set while its rule runs): its schema says which inputs are integer-encoded enums.
    const at::RecordFunction* record = nullptr;
    // Input i is an integer-encoded enum (ScalarType, Layout, MemoryFormat) in the operator's schema: never a size,
    // so its value never makes a size argument ambiguous (arange(6, dtype=float): kFloat is 6). Asked only where
    // an ambiguity is found; the schema (copied out of the record) is read once per call, on the first ask.
    bool enum_argument(std::size_t i) const;

    std::size_t input_count() const noexcept { return inputs.size(); }
    bool is_tensor(std::size_t i) const;
    const at::Tensor& tensor(std::size_t i) const;
    const Layout& layout(std::size_t i, std::size_t k = 0) const;
    std::int64_t integer(std::size_t i) const;
    bool has_integer(std::size_t i) const;
    std::vector<std::int64_t> integers(std::size_t i) const;
    // An integer list argument as Dims: the stashed shape a Dim wrapper handed over when its values match,
    // otherwise constants (S2).
    Shape shape_argument(std::size_t i);
    // A single integer argument as a Dim (a stashed scalar when one matches, else a constant).
    Dim dim_argument(std::size_t i);
    // The output tensors, flattened (tensor lists expanded), in order.
    const std::vector<at::Tensor>& output_tensors() const;
    // A rule's guard: recorded at this rule's site.
    void require(const Dim& a, Relation rel, const Dim& b, const char* why);
    bool decide(const Dim& a, Relation rel, const Dim& b);

private:
    mutable std::optional<std::vector<bool>> enum_arguments_;   // enum_argument's mask, filled on its first ask
};

// Runs the rule for call.op; fills call.result. Throws RuleUnsupported when the rule cannot model the call.
void apply_rule(RuleCall& call);

// The Dim wrappers (§5.2) hand their Dims to the rule of the operator they call (`op`, e.g. "aten::view"),
// which reads them where its integer list or integer argument has their values. Cleared when the outermost
// operator ends. A Dim stashed with its argument `position` (the wrapper knows it: narrow's start is argument 2)
// is read only there, whatever other arguments share its value (narrow's start equal to its length or dim).
// `position`: the argument the shape is (two shape arguments of equal values are then told apart); -1: matched
// by its values.
void stash_shape(std::string_view op, const Shape& shape, int position = -1);
void stash_dim(std::string_view op, const Dim& dim, int position = -1);
void clear_stash() noexcept;

}  // namespace foxburrow::plan
