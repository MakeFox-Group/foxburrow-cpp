// train_dropout_check -- rank and module dropout of low-rank adapters, checked.
//
// Lays LoRA adapters out on stand-in modules, prepares dropout on a CPU state
// and draws steps as a segment does (train::prepare_dropout,
// train::set_step_dropout, train::bind_adapters), then checks:
//   - a draw is ones and zeros, as many zeros as the rates say, and the same
//     for the same seed;
//   - a rank left out is a zero row of the bound down tensor and a zero
//     column of the bound up tensor, every other element is the parameter
//     itself, and the adapter's scale is 1 / (1 - rank_dropout) times its own;
//   - the gradient the recorded adapter operators leave in the flat gradient
//     is the gradient autograd gives for the same expression written out with
//     the mask, and is exactly zero for every rank left out;
//   - a state bound without dropout prepared (previews, the export) reads
//     every rank at the adapter's own scale.
// Host-only; exits non-zero on the first check that fails.
#include "foxburrow/no_init_layers.hpp"
#include "foxburrow/train_adapter.hpp"
#include "foxburrow/train_state.hpp"

#include <torch/torch.h>

#include <cmath>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

namespace {

// A module tree addressed by dotted paths, with linears for leaves.
struct Tree : torch::nn::Module {
    void add(const std::string& path, std::int64_t in, std::int64_t out) {
        const auto dot = path.find('.');
        if (dot == std::string::npos) {
            register_module(path, foxburrow::nn::Linear(in, out, /*with_bias=*/false));
            return;
        }
        const auto head = path.substr(0, dot);
        std::shared_ptr<Tree> child;
        for (const auto& item : named_children())
            if (item.key() == head) child = std::dynamic_pointer_cast<Tree>(item.value());
        if (!child) child = register_module(head, std::make_shared<Tree>());
        child->add(path.substr(dot + 1), in, out);
    }
};

int failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s  %s\n", ok ? "ok    " : "FAILED", what.c_str());
    if (!ok) ++failures;
}

double relative(const at::Tensor& got, const at::Tensor& want) {
    const double scale = want.abs().max().item<double>();
    const double error = (got.to(at::kDouble) - want.to(at::kDouble)).abs().max().item<double>();
    return scale > 0.0 ? error / scale : error;
}

}  // namespace

int main() {
    using namespace foxburrow;
    constexpr std::int64_t kIn = 24, kOut = 40, kRank = 8, kRows = 6;
    const auto tree = std::make_shared<Tree>();
    for (int block = 0; block < 6; ++block)
        for (const char* name : {"self_attn.q_proj", "self_attn.v_proj", "mlp.layer1"})
            tree->add("blocks." + std::to_string(block) + "." + name, kIn, kOut);

    TrainParams params;
    params.family = ModelFamily::Anima;
    params.adapter.rank = static_cast<int>(kRank);
    params.adapter.alpha = 4.0;
    params.adapter.targets = {"attn", "ff"};
    params.adapter.rank_dropout = 0.375;
    params.adapter.module_dropout = 0.25;
    TrainState state;
    train::layout_adapters(train::TrainModules{&*tree}, params, state);
    auto generator = at::make_generator<at::CPUGeneratorImpl>(20261008ULL);
    state.params = torch::randn({state.numel}, generator);
    const auto modules = train::adapter_modules(*tree, state);

    const auto make_state = [&] {
        train::DeviceState device;
        device.layout = &state;
        device.params = state.params.clone();
        device.grads = torch::zeros({state.numel});
        device.params.set_requires_grad(true);
        device.params.mutable_grad() = device.grads;
        return device;
    };
    auto device = make_state();
    train::prepare_dropout(params.adapter, state, device);
    const auto ranks = static_cast<std::int64_t>(state.adapters.size()) * kRank;
    check(device.dropout_keep.defined() && device.dropout_keep.numel() == ranks + 1
          && device.dropout_index.numel() == state.numel,
          "prepared: a word per rank of every adapter and one more, and an index per element");

    // Many draws: ones and zeros, the last word 1, and the share left out is
    // what the two rates give together (1 - (1 - module)(1 - rank)).
    std::int64_t left_out = 0, drawn = 0;
    bool binary = true;
    for (std::uint64_t seed = 1; seed <= 400; ++seed) {
        train::set_step_dropout(params.adapter, state, device, seed);
        const auto keep = device.dropout_keep;
        binary = binary && keep[ranks].item<float>() == 1.0f
            && ((keep == 0) | (keep == 1)).all().item<bool>();
        left_out += ranks - static_cast<std::int64_t>(keep.narrow(0, 0, ranks).sum().item<float>());
        drawn += ranks;
    }
    const double share = static_cast<double>(left_out) / static_cast<double>(drawn);
    const double expected = 1.0 - (1.0 - params.adapter.module_dropout) * (1.0 - params.adapter.rank_dropout);
    std::printf("        left out %.4f of the ranks over 400 draws (expected %.4f)\n", share, expected);
    check(binary && std::abs(share - expected) < 0.02, "a draw is ones and zeros at the rates asked for");
    train::set_step_dropout(params.adapter, state, device, 77);
    const auto first = device.dropout_keep.clone();
    train::set_step_dropout(params.adapter, state, device, 78);
    const bool differs = !torch::equal(first, device.dropout_keep);
    train::set_step_dropout(params.adapter, state, device, 77);
    check(differs && torch::equal(first, device.dropout_keep), "the same seed draws the same ranks, another seed others");

    // The bound tensors under that draw, against the mask applied by hand.
    const auto keep = device.dropout_keep.clone();
    const double scale_up = 1.0 / (1.0 - params.adapter.rank_dropout);
    bool bound = true, any_out = false, any_kept = false;
    {
        at::NoGradGuard no_grad;
        const auto table = train::bind_adapters(state, device, modules, at::kFloat);
        std::int64_t place = 0;
        for (const auto& entry : state.adapters) {
            const auto& adapter = table.at(modules.at(train::adapter_key(entry)));
            const auto& down_slot = state.slots[entry.slots.at("down")];
            const auto& up_slot = state.slots[entry.slots.at("up")];
            const auto mask = keep.narrow(0, place, kRank);
            const auto down = state.params.narrow(0, down_slot.offset, kRank * kIn).view({kRank, kIn});
            const auto up = state.params.narrow(0, up_slot.offset, kOut * kRank).view({kOut, kRank});
            bound = bound && torch::equal(adapter.down, down * mask.view({kRank, 1}))
                && torch::equal(adapter.up, up * mask.view({1, kRank}))
                && std::abs(adapter.scale - entry.scale * scale_up) < 1e-12;
            any_out = any_out || (mask == 0).any().item<bool>();
            any_kept = any_kept || (mask == 1).any().item<bool>();
            place += kRank;
        }
    }
    check(bound && any_out && any_kept,
          "a rank left out is a zero row of down and a zero column of up; the scale is 1 / (1 - rank_dropout) times");

    // Gradients: the recorded operators through the bound adapters, against
    // autograd over the expression with the mask written out.
    const auto x = torch::randn({kRows, kIn}, generator);
    std::vector<at::Tensor> functionals;
    for (std::size_t index = 0; index < state.adapters.size(); ++index)
        functionals.push_back(torch::randn({kRows, kOut}, generator));
    at::Tensor reference;
    {
        const auto leaf = state.params.clone().requires_grad_(true);
        at::Tensor loss = torch::zeros({});
        std::int64_t place = 0;
        for (std::size_t index = 0; index < state.adapters.size(); ++index) {
            const auto& entry = state.adapters[index];
            const auto mask = keep.narrow(0, place, kRank);
            const auto down = leaf.narrow(0, state.slots[entry.slots.at("down")].offset, kRank * kIn)
                .view({kRank, kIn}) * mask.view({kRank, 1});
            const auto up = leaf.narrow(0, state.slots[entry.slots.at("up")].offset, kOut * kRank)
                .view({kOut, kRank}) * mask.view({1, kRank});
            const auto delta = torch::linear(torch::linear(x, down), up) * (entry.scale * scale_up);
            loss = loss + (delta * functionals[index]).sum();
            place += kRank;
        }
        reference = torch::autograd::grad({loss}, {leaf}).at(0);
    }
    {
        train::GradientSink sink;
        const auto table = train::bind_adapters(state, device, modules, at::kFloat, &sink);
        train::AdapterScope scope(&table, &sink);
        at::Tensor loss = torch::zeros({});
        for (std::size_t index = 0; index < state.adapters.size(); ++index) {
            const auto& adapter = table.at(modules.at(train::adapter_key(state.adapters[index])));
            const auto base = torch::zeros({kRows, kOut});
            const auto out = train::apply_linear_adapter(adapter, x, base, {}, {});
            loss = loss + (out * functionals[index]).sum();
        }
        loss.backward();
    }
    const double difference = relative(device.grads, reference);
    std::printf("        worst relative gradient difference %.2e\n", difference);
    check(difference < 2e-4, "the flat gradient is autograd's for the masked expression");
    bool silent = true;
    std::int64_t place = 0;
    for (const auto& entry : state.adapters) {
        const auto down = device.grads.narrow(0, state.slots[entry.slots.at("down")].offset, kRank * kIn)
            .view({kRank, kIn});
        const auto up = device.grads.narrow(0, state.slots[entry.slots.at("up")].offset, kOut * kRank)
            .view({kOut, kRank});
        for (std::int64_t rank = 0; rank < kRank; ++rank) {
            if (keep[place + rank].item<float>() != 0.0f) continue;
            silent = silent && down.select(0, rank).abs().max().item<float>() == 0.0f
                && up.select(1, rank).abs().max().item<float>() == 0.0f;
        }
        place += kRank;
    }
    check(silent, "a rank left out has no gradient at all");

    // Without dropout prepared (a preview, the export): every rank, own scale.
    {
        at::NoGradGuard no_grad;
        auto plain = make_state();
        const auto table = train::bind_adapters(state, plain, modules, at::kFloat);
        bool whole = true;
        for (const auto& entry : state.adapters) {
            const auto& adapter = table.at(modules.at(train::adapter_key(entry)));
            const auto& down_slot = state.slots[entry.slots.at("down")];
            whole = whole && adapter.scale == entry.scale
                && torch::equal(adapter.down, state.params.narrow(0, down_slot.offset, kRank * kIn).view({kRank, kIn}));
        }
        check(whole, "a state without dropout prepared binds every rank at the adapter's own scale");
        auto off = params.adapter;
        off.rank_dropout = off.module_dropout = 0.0;
        train::prepare_dropout(off, state, plain);
        check(!plain.dropout_keep.defined() && !plain.dropout_index.defined(),
              "a request with neither rate prepares nothing");
    }

    std::printf("%s\n", failures ? "FAILED" : "OK");
    return failures ? 1 : 0;
}
