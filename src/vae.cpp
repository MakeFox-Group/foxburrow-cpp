#include "foxburrow/attention_plan.hpp"
#include "foxburrow/vae.hpp"
#include "foxburrow/block_prefetcher.hpp"
#include "foxburrow/weights.hpp"
#include "foxburrow/module_load.hpp"
#include "foxburrow/vae_common.hpp"

#include "foxburrow/state_dict_loader.hpp"

#include <cmath>

namespace foxburrow {

namespace {

constexpr int kGroupNormGroups = 32;
constexpr double kGroupNormEps = 1e-6;

// Factories shared via vae_common (they construct, never name — key parity is unaffected).
foxburrow::nn::GroupNorm make_gn(int channels) { return vae_common::gn32(channels); }

foxburrow::nn::Conv2d make_conv3x3(int in_ch, int out_ch) { return vae_common::conv3x3(in_ch, out_ch); }

foxburrow::nn::Conv2d make_conv1x1(int in_ch, int out_ch) { return vae_common::conv1x1(in_ch, out_ch); }

}  // namespace

// ---------- AttnBlock ----------

VAEAttnBlockImpl::VAEAttnBlockImpl(int channels) {
    norm     = register_module("norm",     make_gn(channels));
    q        = register_module("q",        make_conv1x1(channels, channels));
    k        = register_module("k",        make_conv1x1(channels, channels));
    v        = register_module("v",        make_conv1x1(channels, channels));
    proj_out = register_module("proj_out", make_conv1x1(channels, channels));
}

torch::Tensor VAEAttnBlockImpl::forward(const torch::Tensor& x) {
    auto h = norm->forward(x);
    auto qv = q->forward(h);
    auto kv = k->forward(h);
    auto vv = v->forward(h);

    const auto B = qv.size(0);
    const auto C = qv.size(1);
    const auto H = qv.size(2);
    const auto W = qv.size(3);
    const auto HW = H * W;

    // Single-head SDPA (head_dim = C). The explicit bmm+softmax+bmm this replaces
    // MATERIALISED the full [B,HW,HW] fp32 score matrix — ~1.07 GB per batch element at
    // 1024² (HW=16384) and ~17 GB at 2048² (HW=65536): a hard OOM cliff that only tiling
    // was hiding. SDPA's memory-efficient backend takes fp32 on CUDA (flash rejects fp32
    // and head_dim>256; mem-efficient has no head_dim cap there, and math remains a
    // no-worse fallback) and never materialises the matrix.
    //
    // Same math: to_heads gives [B,1,HW,C], so q@k^T reproduces bmm(qr,kr) elementwise,
    // SDPA's default scale is 1/sqrt(head_dim)=1/sqrt(C) — exactly the explicit scale it
    // replaces — softmax is over the same (key) dim, and @v reproduces the second bmm.
    // Mirrors the in-tree Qwen VAE (qwenimage_vae.cpp WanAttentionBlockImpl), which
    // already used SDPA for this identical pattern.
    auto to_heads = [&](const torch::Tensor& t) {
        // [B, C, H, W] -> [B, 1, HW, C]  (single head, head_dim=C)
        return t.reshape({B, C, HW}).permute({0, 2, 1}).unsqueeze(1).contiguous();
    };
    auto out = foxburrow::managed_attention(to_heads(qv), to_heads(kv), to_heads(vv));
    out = out.squeeze(1).permute({0, 2, 1}).reshape({B, C, H, W}).contiguous();   // [B, C, H, W]
    out = proj_out->forward(out);
    return x + out;
}

// ---------- ResnetBlock ----------

VAEResnetBlockImpl::VAEResnetBlockImpl(int in_ch, int out_ch) : has_shortcut_(in_ch != out_ch) {
    norm1 = register_module("norm1", make_gn(in_ch));
    conv1 = register_module("conv1", make_conv3x3(in_ch, out_ch));
    norm2 = register_module("norm2", make_gn(out_ch));
    conv2 = register_module("conv2", make_conv3x3(out_ch, out_ch));
    if (has_shortcut_) {
        nin_shortcut = register_module("nin_shortcut", make_conv1x1(in_ch, out_ch));
    }
}

torch::Tensor VAEResnetBlockImpl::forward(const torch::Tensor& x) {
    auto h = conv1->forward(torch::silu(norm1->forward(x)));
    h = conv2->forward(torch::silu(norm2->forward(h)));
    if (has_shortcut_) {
        return nin_shortcut->forward(x) + h;
    }
    return x + h;
}

// ---------- Upsample ----------

VAEUpsampleImpl::VAEUpsampleImpl(int channels) {
    conv = register_module("conv", make_conv3x3(channels, channels));
}

torch::Tensor VAEUpsampleImpl::forward(const torch::Tensor& x) {
    auto up = torch::nn::functional::interpolate(
        x, torch::nn::functional::InterpolateFuncOptions()
               .scale_factor(std::vector<double>{2.0, 2.0})
               .mode(torch::kNearest));
    return conv->forward(up);
}

// ---------- Up stage ----------

VAEUpStageImpl::VAEUpStageImpl(int in_ch, int out_ch, int num_blocks, bool has_upsample)
    : has_upsample_(has_upsample) {
    block = register_module("block", torch::nn::ModuleList());
    for (int i = 0; i < num_blocks; ++i) {
        const int b_in  = (i == 0) ? in_ch : out_ch;
        block->push_back(VAEResnetBlock(b_in, out_ch));
    }
    if (has_upsample_) {
        upsample = register_module("upsample", VAEUpsample(out_ch));
    }
}

torch::Tensor VAEUpStageImpl::forward(const torch::Tensor& x) {
    auto h = x;
    for (auto& b : *block) {
        h = b->as<VAEResnetBlockImpl>()->forward(h);
    }
    if (has_upsample_) {
        h = upsample->forward(h);
    }
    return h;
}

// ---------- Decoder mid ----------

VAEDecoderMidImpl::VAEDecoderMidImpl(int channels) {
    block_1 = register_module("block_1", VAEResnetBlock(channels, channels));
    attn_1  = register_module("attn_1",  VAEAttnBlock(channels));
    block_2 = register_module("block_2", VAEResnetBlock(channels, channels));
}

torch::Tensor VAEDecoderMidImpl::forward(const torch::Tensor& x) {
    auto h = block_1->forward(x);
    h = attn_1->forward(h);
    h = block_2->forward(h);
    return h;
}

// ---------- Decoder ----------

VAEDecoderImpl::VAEDecoderImpl() {
    // SDXL VAE constants.
    const int ch = 128;
    const std::vector<int> ch_mult = {1, 2, 4, 4};
    const int num_res_blocks = 2;          // decoder uses num_res_blocks + 1 = 3
    const int z_channels = 4;
    const int out_channels = 3;
    const int blocks_per_stage = num_res_blocks + 1;

    const int n_stages = static_cast<int>(ch_mult.size());

    // Channels at the bottom (deepest, lowest res).
    int block_in = ch * ch_mult.back();   // 128 * 4 = 512

    conv_in = register_module("conv_in", make_conv3x3(z_channels, block_in));
    mid     = register_module("mid", VAEDecoderMid(block_in));

    // Build up stages 0..n_stages-1 with INDICES MATCHING THE FILE.
    // Decoder executes from up[n_stages-1] down to up[0].
    // For stage i: in_ch = ch * ch_mult[i+1] if i < n_stages-1 else ch * ch_mult[i] (= block_in from mid)
    //              out_ch = ch * ch_mult[i]
    //              has_upsample = (i > 0)  (no upsample on the highest-res stage)
    up = register_module("up", torch::nn::ModuleList());
    // Populate placeholder entries so we can register them in the correct index order.
    // (ModuleList push_back assigns indices 0,1,2,3 in order.)
    for (int i = 0; i < n_stages; ++i) {
        const int out_ch = ch * ch_mult[i];
        const int in_ch  = (i == n_stages - 1) ? block_in : (ch * ch_mult[i + 1]);
        const bool has_upsample = (i > 0);
        up->push_back(VAEUpStage(in_ch, out_ch, blocks_per_stage, has_upsample));
    }

    const int final_ch = ch * ch_mult[0];  // 128
    norm_out = register_module("norm_out", make_gn(final_ch));
    conv_out = register_module("conv_out", make_conv3x3(final_ch, out_channels));
}

// ---------- Downsample (asymmetric pad + stride-2 conv) ----------

VAEDownsampleImpl::VAEDownsampleImpl(int channels) {
    // LDM convention: 3x3, stride=2, padding=0 (asymmetric pad applied in forward).
    conv = register_module(
        "conv",
        foxburrow::nn::Conv2d(channels, channels, /*kernel=*/3, /*stride=*/2, /*padding=*/0));
}

torch::Tensor VAEDownsampleImpl::forward(const torch::Tensor& x) {
    namespace F = torch::nn::functional;
    // pad (left=0, right=1, top=0, bottom=1) — matches torch.nn.functional.pad order.
    auto padded = F::pad(x, F::PadFuncOptions({0, 1, 0, 1}).mode(torch::kConstant).value(0.0));
    return conv->forward(padded);
}

// ---------- Down stage ----------

VAEDownStageImpl::VAEDownStageImpl(int in_ch, int out_ch, int num_blocks, bool has_downsample)
    : has_downsample_(has_downsample) {
    block = register_module("block", torch::nn::ModuleList());
    for (int i = 0; i < num_blocks; ++i) {
        const int b_in = (i == 0) ? in_ch : out_ch;
        block->push_back(VAEResnetBlock(b_in, out_ch));
    }
    if (has_downsample_) {
        downsample = register_module("downsample", VAEDownsample(out_ch));
    }
}

torch::Tensor VAEDownStageImpl::forward(const torch::Tensor& x) {
    auto h = x;
    for (auto& b : *block) {
        h = b->as<VAEResnetBlockImpl>()->forward(h);
    }
    if (has_downsample_) {
        h = downsample->forward(h);
    }
    return h;
}

// ---------- Encoder ----------

VAEEncoderImpl::VAEEncoderImpl() {
    // SDXL VAE encoder constants (mirror of decoder).
    const int ch = 128;
    const std::vector<int> ch_mult = {1, 2, 4, 4};
    const int num_res_blocks = 2;        // encoder uses exactly num_res_blocks
    const int z_channels = 4;
    const int in_channels = 3;
    const int n_stages = static_cast<int>(ch_mult.size());

    conv_in = register_module("conv_in", make_conv3x3(in_channels, ch * ch_mult[0]));

    down = register_module("down", torch::nn::ModuleList());
    int cur_in = ch * ch_mult[0];  // 128
    for (int i = 0; i < n_stages; ++i) {
        const int out_ch = ch * ch_mult[i];
        const bool has_downsample = (i < n_stages - 1);
        down->push_back(VAEDownStage(cur_in, out_ch, num_res_blocks, has_downsample));
        cur_in = out_ch;
    }

    mid      = register_module("mid", VAEDecoderMid(cur_in));   // 512
    norm_out = register_module("norm_out", make_gn(cur_in));
    // Output is 2*z_channels (mean ∥ logvar) = 8.
    conv_out = register_module("conv_out", make_conv3x3(cur_in, 2 * z_channels));
}

// ---------- AutoencoderKL ----------

AutoencoderKLImpl::AutoencoderKLImpl(bool include_encoder) : has_encoder_(include_encoder) {
    decoder         = register_module("decoder",         VAEDecoder());
    post_quant_conv = register_module("post_quant_conv", make_conv1x1(4, 4));
    if (include_encoder) {
        encoder    = register_module("encoder",    VAEEncoder());
        quant_conv = register_module("quant_conv", make_conv1x1(8, 8));
    }
}

std::vector<AutoencoderKLImpl::StreamBlock> AutoencoderKLImpl::stream_blocks(bool encode) {
    if (encode) {
        if (!has_encoder_) throw std::logic_error("VAE encoder was not constructed");
        std::vector<StreamBlock> blocks{{"encoder.conv_in.", encoder->conv_in.ptr()}};
        for (std::size_t i = 0; i < encoder->down->size(); ++i)
            blocks.emplace_back("encoder.down." + std::to_string(i) + ".", encoder->down[i]);
        blocks.emplace_back("encoder.mid.", encoder->mid.ptr());
        blocks.emplace_back("encoder.norm_out.", encoder->norm_out.ptr());
        blocks.emplace_back("encoder.conv_out.", encoder->conv_out.ptr());
        blocks.emplace_back("quant_conv.", quant_conv.ptr());
        return blocks;
    }
    std::vector<StreamBlock> blocks{{"post_quant_conv.", post_quant_conv.ptr()},
        {"decoder.conv_in.", decoder->conv_in.ptr()}, {"decoder.mid.", decoder->mid.ptr()}};
    for (int i = static_cast<int>(decoder->up->size()) - 1; i >= 0; --i)
        blocks.emplace_back("decoder.up." + std::to_string(i) + ".", decoder->up[i]);
    blocks.emplace_back("decoder.norm_out.", decoder->norm_out.ptr());
    blocks.emplace_back("decoder.conv_out.", decoder->conv_out.ptr());
    return blocks;
}

void AutoencoderKLImpl::begin_stream_session(bool encode, torch::Device device) {
    if (!stream_host || stream_session)
        throw std::logic_error("VAE streaming session requires an idle prepared representation");
    std::vector<StreamedBlockSequence::Block> blocks;
    for (auto& [prefix, module] : stream_blocks(encode)) {
        std::vector<std::pair<torch::Tensor, std::string>> tensors;
        const auto collect = [&](auto entries) {
            for (const auto& entry : entries) {
                const auto& target = entry.value();
                if (!target.defined() || !target.numel()) continue;
                const auto* source = stream_host->get(prefix + entry.key());
                if (!source || source->sizes() != target.sizes() || source->scalar_type() != target.scalar_type())
                    throw std::logic_error("VAE streaming source differs: " + prefix + entry.key());
                tensors.emplace_back(target, prefix + entry.key());
            }
        };
        collect(module->named_parameters(true)); collect(module->named_buffers(true));
        blocks.push_back({prefix, module, "sdxl-vae-block",
            [tensors, device](const Weights& weights) {
                for (const auto& [target, key] : tensors) {
                    const auto* source = weights.get(key);
                    if (!source || source->sizes() != target.sizes() || source->scalar_type() != target.scalar_type())
                        throw std::logic_error("stream block lease differs from its exact representation: " + key);
                    bind_inference_tensor(target, transfer_prepared_tensor(*source, device));
                }
            },
            [tensors] {
                for (const auto& [target, key] : tensors) {
                    (void)key;
                    bind_inference_tensor(target, at::empty_strided(target.sizes(), target.strides(),
                        target.options().device(at::kMeta)));
                }
            }});
    }
    stream_session = std::make_shared<StreamedBlockSequence>(stream_host, device,
        stream_host->dtype(), stream_tenant, std::move(blocks));
}

torch::Tensor AutoencoderKLImpl::decode(const torch::Tensor& z) {
    if (stream_host && !stream_session) throw std::logic_error("VAE decode has no streaming session");
    auto h = z;
    const std::size_t count = decoder->up->size();
    const auto step = [&](std::size_t index) {
        if (index == 0) h = post_quant_conv->forward(h);
        else if (index == 1) h = decoder->conv_in->forward(h);
        else if (index == 2) h = decoder->mid->forward(h);
        else if (index < 3 + count) h = decoder->up[count - 1 - (index - 3)]->as<VAEUpStageImpl>()->forward(h);
        else if (index == 3 + count) h = torch::silu(decoder->norm_out->forward(h));
        else h = decoder->conv_out->forward(h);
    };
    if (stream_session) stream_session->run(0, count + 5, step);
    else for (std::size_t i = 0; i < count + 5; ++i) step(i);
    return h;
}

torch::Tensor AutoencoderKLImpl::encode_mean(const torch::Tensor& x) {
    if (!has_encoder_) throw std::logic_error("VAE encoder was not constructed");
    if (stream_host && !stream_session) throw std::logic_error("VAE encode has no streaming session");
    auto h = x;
    const std::size_t count = encoder->down->size();
    const auto step = [&](std::size_t index) {
        if (index == 0) h = encoder->conv_in->forward(h);
        else if (index <= count) h = encoder->down[index - 1]->as<VAEDownStageImpl>()->forward(h);
        else if (index == count + 1) h = encoder->mid->forward(h);
        else if (index == count + 2) h = torch::silu(encoder->norm_out->forward(h));
        else if (index == count + 3) h = encoder->conv_out->forward(h);
        else h = quant_conv->forward(h);
    };
    if (stream_session) stream_session->run(0, count + 5, step);
    else for (std::size_t i = 0; i < count + 5; ++i) step(i);
    return h.chunk(2, 1)[0];
}

// ---------- Build helper ----------

AutoencoderKL build_vae_from_safetensors(SafetensorsFile& weights, torch::Device device,
                                         bool include_encoder)
{
    auto m = AutoencoderKL(include_encoder);
    // Force fp32 per A1111 — VAE produces NaNs in fp16.
    m->to(device, c10::kFloat);
    auto stats = load_state_dict_with_prefix(
        *m, weights,
        "first_stage_model.",
        device, c10::kFloat);
    (void)stats;
    return m;
}

}  // namespace foxburrow
