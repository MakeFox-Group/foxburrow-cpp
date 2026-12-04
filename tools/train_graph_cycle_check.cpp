// train_graph_cycle_check -- a graph our recorded operators build is freed
// when it is dropped without its backward having run.
//
// A step that fails in its forward (an allocation beyond the stage's plan)
// drops the graph built so far without running the backward. An operator
// whose backward saved its own output (flash attention keeps `out`) then held
// a cycle -- the output, its node, the node's backward, the output again --
// and with it every node upstream and everything they saved: 8.5 GB of the
// 5080 for the life of the process (2026-12-03/04). Checks, on the host:
//   - an operator that saves its output computes the right gradient, and its
//     output's node is gone once the output is dropped after the backward;
//   - the same chain dropped WITHOUT its backward frees its nodes and its
//     saved tensors;
//   - a forward that throws after recording an operator leaves nothing alive
//     once the error is caught.
// Exits non-zero on the first check that fails.
#include "foxburrow/train_autograd.hpp"

#include <torch/torch.h>

#include <cstdio>
#include <memory>
#include <stdexcept>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
}

struct Saved {
    at::Tensor out;   // the operator's own output, as flash attention keeps it
};

// y = 2x, its backward reading the output it saved.
at::Tensor doubled(const at::Tensor& x, std::weak_ptr<Saved>* observe = nullptr) {
    const auto saved = std::make_shared<Saved>();
    if (observe) *observe = saved;
    auto outputs = foxburrow::train::differentiable("doubled", {x},
        [&]() -> std::vector<at::Tensor> {
            saved->out = x.detach() * 2;
            return {saved->out};
        },
        [saved](const std::vector<at::Tensor>&) -> foxburrow::train::Backward {
            return [saved](const std::vector<at::Tensor>& grads) -> std::vector<at::Tensor> {
                // (reads the saved output, as a backward that needs it would)
                if (!saved->out.defined()) throw std::logic_error("saved output missing");
                return {grads.at(0) * 2};
            };
        });
    return outputs.at(0);
}

}  // namespace

int main() {
    torch::NoGradGuard off;
    at::AutoGradMode on(true);

    {
        // The gradient is right, and a finished backward frees the node.
        // (This one passes without the fix too: a backward releases what its
        // nodes saved. The fix is checked by the next two.)
        auto x = torch::ones({4}, torch::requires_grad());
        std::weak_ptr<Saved> saved;
        auto y = doubled(doubled(x), &saved);
        y.sum().backward();
        check(x.grad().defined() && x.grad().allclose(torch::full({4}, 4.0f)), "gradient through two saved-output operators");
        y.reset();
        check(saved.expired(), "a finished graph frees its saved output");
    }
    {
        // Dropped without its backward: everything goes.
        auto x = torch::ones({4}, torch::requires_grad());
        std::weak_ptr<Saved> first, second;
        auto y = doubled(doubled(x, &first), &second);
        c10::weak_intrusive_ptr<torch::autograd::Node> node(y.grad_fn());
        check(!node.expired() && !first.expired() && !second.expired(), "the graph is alive while its output is");
        y.reset();
        check(node.expired(), "a graph dropped without its backward frees its nodes");
        check(first.expired() && second.expired(), "a graph dropped without its backward frees what it saved");
    }
    {
        // A forward that throws after recording an operator.
        auto x = torch::ones({4}, torch::requires_grad());
        std::weak_ptr<Saved> saved;
        try {
            auto y = doubled(x, &saved);
            throw std::runtime_error("allocation beyond the plan");
        } catch (const std::exception&) {}
        check(saved.expired(), "a forward that throws leaves nothing it recorded alive");
    }
    {
        // Outputs of every kind: an undefined one, an integer one (no
        // history), and the operator's input handed back as it is.
        auto x = torch::ones({4}, torch::requires_grad());
        const auto x_impl = x.unsafeGetTensorImpl();
        auto outputs = foxburrow::train::differentiable("mixed", {x},
            [&]() -> std::vector<at::Tensor> {
                return {x * 3, at::Tensor(), torch::arange(4, torch::kLong), x};
            },
            [](const std::vector<at::Tensor>&) -> foxburrow::train::Backward {
                return [](const std::vector<at::Tensor>& grads) -> std::vector<at::Tensor> {
                    auto grad = grads.at(0).defined() ? grads.at(0) * 3 : at::Tensor();
                    if (grads.at(3).defined()) grad = grad.defined() ? grad + grads.at(3) : grads.at(3);
                    return {grad};
                };
            });
        check(outputs.size() == 4 && !outputs[1].defined(), "an undefined output stays undefined");
        check(outputs[2].scalar_type() == at::kLong && !outputs[2].requires_grad(), "an integer output has no history");
        check(outputs[3].unsafeGetTensorImpl() != x_impl && x.is_leaf() && !x.grad_fn(),
              "an input handed back keeps its own history (the output is a new tensor)");
        (outputs[0].sum() + outputs[3].sum()).backward();
        check(x.grad().defined() && x.grad().allclose(torch::full({4}, 4.0f)), "gradient through a mixed operator");
    }

    std::printf("%s\n", failures ? "train_graph_cycle_check: FAILED" : "train_graph_cycle_check: all passed");
    return failures ? 1 : 0;
}
