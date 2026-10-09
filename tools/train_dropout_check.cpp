// train_dropout_check -- rank and module dropout of low-rank adapters, and
// SDXL's input perturbation, checked.
//
// Lays LoRA adapters out on stand-in modules (and adds a convolution adapter
// by hand, as LoCon lays one out), prepares dropout on a CPU state and draws
// steps as a segment does (train::prepare_dropout, train::set_step_dropout,
// train::bind_adapters), then checks:
//   - a draw is ones and zeros at the rates asked for, and the same for the
//     same seed;
//   - a rank left out is a zero row of the bound down tensor and a zero
//     column of the bound up tensor (a convolution's included), every other
//     element is the parameter itself, and the adapter's scale is
//     1 / (1 - rank_dropout) times its own;
//   - the gradient the recorded adapter operators leave in the flat gradient
//     -- the adapter on a layer's output, the adapter together with its
//     frozen layer, the convolution adapter -- is the gradient autograd gives
//     for the same expressions written out with the mask, and is exactly zero
//     for every rank left out;
//   - module dropout alone leaves whole adapters out or in, at their own
//     scale;
//   - a state bound without dropout prepared (previews, the export) reads
//     every rank at the adapter's own scale;
//   - train::perturbed_latents adds sigma * gamma * xi in fp32, xi of unit
//     variance, the same for the same seed, and the step's input from it is
//     the input noised with n + gamma * xi.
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

constexpr std::int64_t kIn = 24, kOut = 40, kRank = 8, kRows = 6;
constexpr std::int64_t kConvIn = 6, kConvOut = 10, kConvRank = 4, kKernel = 3;

}  // namespace

int main() {
    using namespace foxburrow;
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
    const std::size_t linear_adapters = state.adapters.size();
    auto modules = train::adapter_modules(*tree, state);

    // A convolution adapter as LoCon lays one out: down [r, in, k, k] with the
    // layer's kernel, up [out, r, 1, 1], after everything else.
    {
        TrainAdapterEntry entry;
        entry.module = "conv.stand_in";
        entry.stem = "lora_unet_conv_stand_in";
        entry.in = kConvIn;
        entry.out = kConvOut;
        entry.kernel = kKernel;
        entry.padding = 1;
        entry.kind = train::Adapter::Kind::LoCon;
        entry.scale = 0.5;
        entry.alpha = 2.0;
        TrainSlot down, up;
        down.key = entry.stem + ".lora_down.weight";
        down.shape = {kConvRank, kConvIn, kKernel, kKernel};
        down.offset = state.numel;
        state.numel += kConvRank * kConvIn * kKernel * kKernel;
        up.key = entry.stem + ".lora_up.weight";
        up.shape = {kConvOut, kConvRank, 1, 1};
        up.offset = state.numel;
        state.numel += kConvOut * kConvRank;
        entry.slots["down"] = state.slots.size();
        state.slots.push_back(down);
        entry.slots["up"] = state.slots.size();
        state.slots.push_back(up);
        static const int conv_tag = 0;
        modules.emplace(train::adapter_key(entry), &conv_tag);
        state.adapters.push_back(entry);
    }
    auto generator = at::make_generator<at::CPUGeneratorImpl>(20261008ULL);
    state.params = torch::randn({state.numel}, generator);

    const auto make_state = [&] {
        train::DeviceState device;
        device.layout = &state;
        device.params = state.params.clone();
        device.grads = torch::zeros({state.numel});
        device.params.set_requires_grad(true);
        device.params.mutable_grad() = device.grads;
        return device;
    };
    const auto rank_of = [&](const TrainAdapterEntry& entry) { return state.slots[entry.slots.at("down")].shape[0]; };
    std::int64_t ranks = 0;
    for (const auto& entry : state.adapters) ranks += rank_of(entry);

    auto device = make_state();
    train::prepare_dropout(params.adapter, state, device);
    check(device.dropout_keep.defined() && device.dropout_keep.numel() == ranks,
          "prepared: a word for every rank of every low-rank adapter");

    // Many draws: ones and zeros, and the share left out is what the two
    // rates give together (1 - (1 - module)(1 - rank)).
    std::int64_t left_out = 0, drawn = 0;
    bool binary = true;
    for (std::uint64_t seed = 1; seed <= 400; ++seed) {
        train::set_step_dropout(params.adapter, state, device, seed);
        const auto keep = device.dropout_keep;
        binary = binary && ((keep == 0) | (keep == 1)).all().item<bool>();
        left_out += ranks - static_cast<std::int64_t>(keep.sum().item<float>());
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

    // The tensors of `entry` as the parameters hold them, with the mask of
    // `keep` applied by hand; `flat` is the vector they are slices of.
    const auto keep = device.dropout_keep.clone();
    const double scale_up = 1.0 / (1.0 - params.adapter.rank_dropout);
    struct Masked { at::Tensor down, up, mask; };
    const auto masked = [&](const at::Tensor& flat, const TrainAdapterEntry& entry, std::int64_t place) {
        const auto& down_slot = state.slots[entry.slots.at("down")];
        const auto& up_slot = state.slots[entry.slots.at("up")];
        const auto rank = down_slot.shape[0];
        const auto mask = keep.narrow(0, place, rank);
        std::int64_t down_count = 1, up_count = 1;
        for (const auto extent : down_slot.shape) down_count *= extent;
        for (const auto extent : up_slot.shape) up_count *= extent;
        std::vector<std::int64_t> by_row(down_slot.shape.size(), 1), by_column(up_slot.shape.size(), 1);
        by_row[0] = rank;
        by_column[1] = rank;
        return Masked{flat.narrow(0, down_slot.offset, down_count).view(down_slot.shape) * mask.view(by_row),
                      flat.narrow(0, up_slot.offset, up_count).view(up_slot.shape) * mask.view(by_column), mask};
    };
    bool bound = true, any_out = false, any_kept = false;
    {
        at::NoGradGuard no_grad;
        const auto table = train::bind_adapters(state, device, modules, at::kFloat);
        std::int64_t place = 0;
        for (const auto& entry : state.adapters) {
            const auto& adapter = table.at(modules.at(train::adapter_key(entry)));
            const auto want = masked(state.params, entry, place);
            bound = bound && torch::equal(adapter.down, want.down) && torch::equal(adapter.up, want.up)
                && std::abs(adapter.scale - entry.scale * scale_up) < 1e-12;
            any_out = any_out || (want.mask == 0).any().item<bool>();
            any_kept = any_kept || (want.mask == 1).any().item<bool>();
            place += rank_of(entry);
        }
    }
    check(bound && any_out && any_kept,
          "a rank left out is a zero row of down and a zero column of up, a convolution's too; the scale is "
          "1 / (1 - rank_dropout) times");

    // Gradients: the recorded operators through the bound adapters, against
    // autograd over the expressions with the mask written out. Linear
    // adapters alternate between the two recorded forms: the adapter added to
    // a layer's output, and the adapter with its frozen layer as one operator.
    const auto x = torch::randn({kRows, kIn}, generator);
    const auto weight = torch::randn({kOut, kIn}, generator);
    const auto image = torch::randn({2, kConvIn, 5, 5}, generator);
    std::vector<at::Tensor> functionals;
    for (std::size_t index = 0; index < linear_adapters; ++index)
        functionals.push_back(torch::randn({kRows, kOut}, generator));
    functionals.push_back(torch::randn({2, kConvOut, 5, 5}, generator));
    at::Tensor reference;
    {
        const auto leaf = state.params.clone().requires_grad_(true);
        at::Tensor loss = torch::zeros({});
        std::int64_t place = 0;
        for (std::size_t index = 0; index < state.adapters.size(); ++index) {
            const auto& entry = state.adapters[index];
            const auto tensors = masked(leaf, entry, place);
            const double scale = entry.scale * scale_up;
            at::Tensor out;
            if (index < linear_adapters) {
                out = torch::linear(torch::linear(x, tensors.down), tensors.up) * scale;
                if (index % 2) out = out + torch::linear(x, weight);
            } else {
                const auto projected = torch::conv2d(image, tensors.down, {}, 1, 1);
                out = torch::conv2d(projected, tensors.up) * scale;
            }
            loss = loss + (out * functionals[index]).sum();
            place += rank_of(entry);
        }
        reference = torch::autograd::grad({loss}, {leaf}).at(0);
    }
    bool owned = true;
    {
        train::GradientSink sink;
        const auto table = train::bind_adapters(state, device, modules, at::kFloat, &sink);
        train::AdapterScope scope(&table, &sink);
        at::Tensor loss = torch::zeros({});
        for (std::size_t index = 0; index < state.adapters.size(); ++index) {
            const auto& adapter = table.at(modules.at(train::adapter_key(state.adapters[index])));
            at::Tensor out;
            if (index >= linear_adapters) {
                out = train::apply_conv_adapter(adapter, image, torch::zeros({2, kConvOut, 5, 5}), 1, 1, 1);
            } else if (index % 2) {
                owned = owned && train::adapter_owns_base(adapter, x);
                out = train::adapted_linear_recorded(adapter, x, weight, {});
            } else {
                out = train::apply_linear_adapter(adapter, x, torch::zeros({kRows, kOut}), {}, {});
            }
            loss = loss + (out * functionals[index]).sum();
        }
        loss.backward();
    }
    const double difference = relative(device.grads, reference);
    std::printf("        worst relative gradient difference %.2e\n", difference);
    check(owned && difference < 1e-5,
          "the flat gradient is autograd's for the masked expressions (both linear forms and the convolution)");
    bool silent = true;
    {
        std::int64_t place = 0;
        for (const auto& entry : state.adapters) {
            const auto gradients = masked(device.grads, entry, place);   // (the mask zeroes nothing new here)
            const auto& down_slot = state.slots[entry.slots.at("down")];
            const auto& up_slot = state.slots[entry.slots.at("up")];
            std::int64_t down_count = 1, up_count = 1;
            for (const auto extent : down_slot.shape) down_count *= extent;
            for (const auto extent : up_slot.shape) up_count *= extent;
            const auto down = device.grads.narrow(0, down_slot.offset, down_count).view(down_slot.shape);
            const auto up = device.grads.narrow(0, up_slot.offset, up_count).view(up_slot.shape);
            for (std::int64_t rank = 0; rank < rank_of(entry); ++rank) {
                if (gradients.mask[rank].item<float>() != 0.0f) continue;
                silent = silent && down.select(0, rank).abs().max().item<float>() == 0.0f
                    && up.select(1, rank).abs().max().item<float>() == 0.0f;
            }
            place += rank_of(entry);
        }
    }
    check(silent, "a rank left out has no gradient at all");

    // The same gradient where no adapter writes into the flat gradient
    // itself: bound without a sink, every tensor's gradient comes back
    // through the views and is gathered into the flat one.
    {
        auto gathered = make_state();
        train::prepare_dropout(params.adapter, state, gathered);
        gathered.dropout_keep.copy_(keep);
        const auto table = train::bind_adapters(state, gathered, modules, at::kFloat);
        train::AdapterScope scope(&table);
        at::Tensor loss = torch::zeros({});
        for (std::size_t index = 0; index < state.adapters.size(); ++index) {
            const auto& adapter = table.at(modules.at(train::adapter_key(state.adapters[index])));
            const auto out = index >= linear_adapters
                ? train::apply_conv_adapter(adapter, image, torch::zeros({2, kConvOut, 5, 5}), 1, 1, 1)
                : train::apply_linear_adapter(adapter, x, torch::zeros({kRows, kOut}), {}, {});
            loss = loss + (out * functionals[index]).sum();
        }
        loss.backward();
        const double gathered_difference = relative(gathered.grads, reference);
        std::printf("        worst relative gradient difference, gathered through the views %.2e\n", gathered_difference);
        check(gathered_difference < 1e-5, "and the same gradient when it is gathered through the views");
    }

    // In the half precision a step computes in: a rank left out is still
    // exactly zero, a rank kept is the parameter in that precision.
    {
        at::NoGradGuard no_grad;
        auto half = make_state();
        train::prepare_dropout(params.adapter, state, half);
        half.dropout_keep.copy_(keep);
        const auto table = train::bind_adapters(state, half, modules, at::kBFloat16);
        bool exact = true;
        std::int64_t place = 0;
        for (const auto& entry : state.adapters) {
            const auto& adapter = table.at(modules.at(train::adapter_key(entry)));
            const auto want = masked(state.params.to(at::kBFloat16), entry, place);
            exact = exact && adapter.down.scalar_type() == at::kBFloat16
                && torch::equal(adapter.down, want.down.to(at::kBFloat16))
                && torch::equal(adapter.up, want.up.to(at::kBFloat16));
            place += rank_of(entry);
        }
        check(exact, "bound in bf16, a rank left out is exactly zero and a rank kept is the parameter in bf16");
    }

    // On Meta (a plan's replay): the same tensors, nothing read.
    {
        at::NoGradGuard no_grad;
        const auto meta = at::TensorOptions().device(at::kMeta).dtype(at::kFloat);
        train::DeviceState replay;
        replay.layout = &state;
        replay.params = at::empty({state.numel}, meta);
        train::prepare_dropout(params.adapter, state, replay);
        train::set_step_dropout(params.adapter, state, replay, 5);
        const auto table = train::bind_adapters(state, replay, modules, at::kBFloat16);
        bool shaped = replay.dropout_keep.is_meta() && replay.dropout_keep.numel() == ranks;
        for (const auto& entry : state.adapters) {
            const auto& adapter = table.at(modules.at(train::adapter_key(entry)));
            shaped = shaped && adapter.down.is_meta() && adapter.up.is_meta()
                && adapter.down.sizes() == at::IntArrayRef(state.slots[entry.slots.at("down")].shape)
                && adapter.up.sizes() == at::IntArrayRef(state.slots[entry.slots.at("up")].shape);
        }
        check(shaped, "on a Meta state the draw and the bound tensors have the device's shapes");
    }

    // Module dropout alone: whole adapters, at their own scale.
    {
        at::NoGradGuard no_grad;
        auto spec = params.adapter;
        spec.rank_dropout = 0.0;
        spec.module_dropout = 0.5;
        auto whole_state = make_state();
        train::prepare_dropout(spec, state, whole_state);
        bool all_or_none = true, some_out = false, some_in = false, own_scale = true;
        for (std::uint64_t seed = 1; seed <= 20; ++seed) {
            train::set_step_dropout(spec, state, whole_state, seed);
            const auto table = train::bind_adapters(state, whole_state, modules, at::kFloat);
            std::int64_t place = 0;
            for (const auto& entry : state.adapters) {
                const auto words = whole_state.dropout_keep.narrow(0, place, rank_of(entry));
                const auto kept = words.sum().item<float>();
                all_or_none = all_or_none && (kept == 0.0f || kept == static_cast<float>(rank_of(entry)));
                some_out = some_out || kept == 0.0f;
                some_in = some_in || kept != 0.0f;
                own_scale = own_scale && table.at(modules.at(train::adapter_key(entry))).scale == entry.scale;
                place += rank_of(entry);
            }
        }
        check(all_or_none && some_out && some_in && own_scale,
              "module dropout alone leaves whole adapters out or in, at their own scale");
    }

    // Without dropout prepared (a preview, the export): every rank, own scale.
    {
        at::NoGradGuard no_grad;
        auto plain = make_state();
        const auto table = train::bind_adapters(state, plain, modules, at::kFloat);
        bool whole = true;
        for (const auto& entry : state.adapters) {
            const auto& adapter = table.at(modules.at(train::adapter_key(entry)));
            const auto& down_slot = state.slots[entry.slots.at("down")];
            std::int64_t count = 1;
            for (const auto extent : down_slot.shape) count *= extent;
            whole = whole && adapter.scale == entry.scale
                && torch::equal(adapter.down, state.params.narrow(0, down_slot.offset, count).view(down_slot.shape));
        }
        check(whole, "a state without dropout prepared binds every rank at the adapter's own scale");
        auto off = params.adapter;
        off.rank_dropout = off.module_dropout = 0.0;
        train::prepare_dropout(off, state, plain);
        check(!plain.dropout_keep.defined(), "a request with neither rate prepares nothing");
    }

    // Input perturbation: half-precision latents in, fp32 out, sigma * gamma
    // * xi added, and the step's input from it is the perturbed input.
    {
        const std::vector<float> sigmas{0.03f, 0.9f, 14.6f};
        const double gamma = 0.1;
        const auto clean = torch::randn({3, 4, 32, 32}, generator).to(torch::kHalf);
        const auto perturbed = train::perturbed_latents(clean, sigmas, gamma, 99);
        const auto again = train::perturbed_latents(clean, sigmas, gamma, 99);
        const auto other = train::perturbed_latents(clean, sigmas, gamma, 100);
        check(perturbed.scalar_type() == torch::kFloat32 && torch::equal(perturbed, again)
              && !torch::equal(perturbed, other),
              "perturbed latents are fp32, the same for the same seed and others for another");
        bool unit = true;
        const auto added = perturbed - clean.to(torch::kFloat32);
        for (std::int64_t row = 0; row < 3; ++row) {
            const auto xi = added[row] / (static_cast<double>(sigmas[static_cast<std::size_t>(row)]) * gamma);
            const double mean = xi.mean().item<double>(), deviation = xi.std().item<double>();
            std::printf("        sample %lld (sigma %.2f): xi mean %+.3f deviation %.3f\n",
                        static_cast<long long>(row), static_cast<double>(sigmas[static_cast<std::size_t>(row)]),
                        mean, deviation);
            unit = unit && std::abs(mean) < 0.08 && std::abs(deviation - 1.0) < 0.08;
        }
        check(unit, "what is added to each sample is sigma * gamma times a unit Gaussian, at every noise level");
        // The step's own arithmetic on it: (x0' + sigma n) / sqrt(1 + sigma^2)
        // against (x0 + sigma (n + gamma xi)) / sqrt(1 + sigma^2).
        const auto noise = torch::randn({3, 4, 32, 32}, generator);
        const auto sigma = torch::tensor(sigmas).view({3, 1, 1, 1});
        const auto norm = (sigma * sigma + 1.0).rsqrt();
        const auto xi = added / (sigma * gamma);
        const auto from_perturbed = (perturbed + noise * sigma) * norm;
        const auto wanted = (clean.to(torch::kFloat32) + (noise + xi * gamma) * sigma) * norm;
        check(relative(from_perturbed, wanted) < 1e-5,
              "noised with the noise it predicts, that is the input noised with n + gamma * xi");
        bool refused = false;
        try { train::perturbed_latents(clean, {0.5f}, gamma, 1); } catch (const std::exception&) { refused = true; }
        check(refused, "refused: a noise level missing for a sample");
    }

    std::printf("%s\n", failures ? "FAILED" : "OK");
    return failures ? 1 : 0;
}
