// train_layout_check -- the adapter layout of a training request, checked.
//
// A saved training state is resumed only by a request whose layout (every
// trainable tensor's name, place and shape, in order) is the one it was
// written with, and a LoRA is read back by the names the layout gives its
// tensors. This lays adapters out on small stand-in modules with the module
// paths the real models have and checks what must not change:
//   - an Anima request's DiT adapters are found by target group, are named
//     lora_unet_<path with underscores>, and hold rank * (in + out) elements;
//   - adding the text encoder (`te`) appends its adapters AFTER the DiT's:
//     everything a request without `te` lays out is the same, tensor for
//     tensor, at the same offsets;
//   - the text encoder's adapters are named lora_te_<path with underscores>
//     (the reference trainer's and the generator's name for them), one for
//     every linear of every layer.
// Host-only; exits non-zero on the first check that fails.
#include "foxburrow/no_init_layers.hpp"
#include "foxburrow/train_state.hpp"

#include <torch/torch.h>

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

const foxburrow::TrainSlot* find(const foxburrow::TrainState& state, const std::string& key) {
    for (const auto& slot : state.slots)
        if (slot.key == key) return &slot;
    return nullptr;
}

}  // namespace

int main() {
    using namespace foxburrow;
    constexpr std::int64_t kWidth = 32, kWide = 64, kRank = 4;
    const int blocks = 2, layers = 3;

    // (owned by shared_ptr: a module's own name walk asks for that)
    const auto dit_owner = std::make_shared<Tree>();
    const auto qwen_owner = std::make_shared<Tree>();
    Tree& dit = *dit_owner;
    Tree& qwen = *qwen_owner;
    std::int64_t dit_elements = 0, attention_ff = 0;
    // What the layout must give, written down here from the modules' own
    // order and not read back from the layout: every tensor's name and place.
    struct Expected { std::string key; std::int64_t offset; };
    std::vector<Expected> expected;
    const auto expect = [&](const std::string& path, std::int64_t in, std::int64_t out) {
        std::string stem = "lora_unet_" + path;
        for (auto& character : stem) if (character == '.') character = '_';
        expected.push_back({stem + ".lora_down.weight", dit_elements});
        dit_elements += kRank * in;
        expected.push_back({stem + ".lora_up.weight", dit_elements});
        dit_elements += out * kRank;
        ++attention_ff;
    };
    for (int block = 0; block < blocks; ++block) {
        const auto at = "blocks." + std::to_string(block) + ".";
        for (const char* name : {"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.output_proj",
                                 "cross_attn.q_proj", "cross_attn.k_proj", "cross_attn.v_proj",
                                 "cross_attn.output_proj"}) {
            dit.add(at + name, kWidth, kWidth);
            expect(at + name, kWidth, kWidth);
        }
        dit.add(at + "mlp.layer1", kWidth, kWide);
        expect(at + "mlp.layer1", kWidth, kWide);
        dit.add(at + "mlp.layer2", kWide, kWidth);
        expect(at + "mlp.layer2", kWide, kWidth);
        dit.add(at + "adaln_modulation_self_attn.1", kWidth, kWidth);   // (the proj group: not asked for below)
    }
    dit.add("final_layer.linear", kWidth, kWidth);                       // (never adapted)
    dit.add("llm_adapter.blocks.0.self_attn.q_proj", kWidth, kWidth);     // (the llm group: not asked for)

    std::int64_t qwen_adapters = 0;
    for (int layer = 0; layer < layers; ++layer) {
        const auto at = "layers." + std::to_string(layer) + ".";
        for (const char* name : {"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                                 "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"}) {
            qwen.add(at + name, kWidth, kWide);
            ++qwen_adapters;
        }
    }

    TrainParams params;
    params.family = ModelFamily::Anima;
    params.adapter.rank = static_cast<int>(kRank);
    params.adapter.alpha = static_cast<double>(kRank);
    params.adapter.targets = {"attn", "ff"};
    TrainState plain;
    train::layout_adapters(train::TrainModules{&dit}, params, plain);
    check(static_cast<std::int64_t>(plain.adapters.size()) == attention_ff,
          "attention and MLP linears of the DiT blocks get an adapter, nothing else does");
    check(plain.numel == dit_elements, "a rank-r adapter on [out, in] holds r * (in + out) elements");
    bool in_order = plain.slots.size() == expected.size();
    for (std::size_t index = 0; in_order && index < expected.size(); ++index)
        in_order = plain.slots[index].key == expected[index].key && plain.slots[index].offset == expected[index].offset;
    check(in_order, "every tensor has the name and the place the modules' own order gives it "
                    "(down then up, module after module): what a saved state is resumed by");
    const auto* down = find(plain, "lora_unet_blocks_0_self_attn_q_proj.lora_down.weight");
    const auto* up = find(plain, "lora_unet_blocks_0_self_attn_q_proj.lora_up.weight");
    check(down && up && down->shape == std::vector<std::int64_t>{kRank, kWidth}
          && up->shape == std::vector<std::int64_t>{kWidth, kRank},
          "a DiT adapter's tensors are lora_unet_<path>.lora_down / lora_up, [r, in] and [out, r]");

    params.adapter.targets = {"attn", "ff", "te"};
    TrainState with_te;
    train::layout_adapters(train::TrainModules{&dit, nullptr, nullptr, &qwen}, params, with_te);
    bool same = with_te.slots.size() > plain.slots.size() && with_te.adapters.size() > plain.adapters.size();
    for (std::size_t index = 0; same && index < plain.slots.size(); ++index)
        same = with_te.slots[index].key == plain.slots[index].key
            && with_te.slots[index].offset == plain.slots[index].offset
            && with_te.slots[index].shape == plain.slots[index].shape;
    check(same, "with te, everything a request without it lays out is unchanged and comes first");
    check(static_cast<std::int64_t>(with_te.adapters.size() - plain.adapters.size()) == qwen_adapters,
          "every linear of every text-encoder layer gets an adapter");
    check(with_te.numel == plain.numel + qwen_adapters * kRank * (kWidth + kWide),
          "the text encoder's adapters hold r * (in + out) elements each, after the DiT's");
    const auto* te_down = find(with_te, "lora_te_layers_0_mlp_down_proj.lora_down.weight");
    check(te_down && te_down->offset >= plain.numel && find(with_te, "lora_te_layers_2_self_attn_o_proj.lora_up.weight"),
          "a text-encoder adapter's tensors are lora_te_<path>.lora_down / lora_up");

    std::printf("%s\n", failures ? "FAILED" : "OK");
    return failures ? 1 : 0;
}
