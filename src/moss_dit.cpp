// MOSS-Image DiT (moss_dit.hpp). The arithmetic is the official
// pipeline_moss_image.py; the operator chains are fused where ComfyUI's
// comfy_kitchen fuses them (adaLN norm, q/k norm + RoPE, SITU), and the text
// embedder runs once per prompt rather than once per forward.

#include "foxburrow/plan_access.hpp"
#include "foxburrow/moss_dit.hpp"

#include "foxburrow/attention_plan.hpp"
#include "foxburrow/block_prefetcher.hpp"
#include "foxburrow/fbcache.hpp"
#include "foxburrow/fused_norm.hpp"
#include "foxburrow/int8_convrot.hpp"
#include "foxburrow/meta_operator_plan.hpp"
#include "foxburrow/moss_kernels.hpp"
#include "foxburrow/sage_attention.hpp"
#include "foxburrow/shape_module_construction.hpp"
#include "foxburrow/weights.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <stdexcept>
#include <unordered_set>

namespace foxburrow {

namespace {
constexpr double kNormEps = 1e-6;
thread_local const MossAdapterScope::Records* g_adapters = nullptr;
thread_local MossRopeScope* g_rope = nullptr;

// Same at-output arithmetic as LinearImpl's own adapter path, applied from the
// stage's scope instead of the module: out += scale * (x A^T) B^T (rows, when
// sliced), or scale * x D^T, plus any bias delta.
torch::Tensor run_linear(nn::Linear& linear, const torch::Tensor& input) {
    auto out = linear->forward(input);
    const auto* adapters = g_adapters;
    if (!adapters) return out;
    const auto found = adapters->find(linear.get());
    if (found == adapters->end()) return out;
    const auto& group = found->second;
    // (the features: the linear's own widths)
    auto in2 = input.reshape({-1, fb::raw_size(input, -1)});
    auto out2 = out.view({-1, fb::raw_size(out, -1)});
    if (group.A.defined()) {
        // Two GEMMs for the whole stack on this linear: x A^T, then into the
        // whole (contiguous) output in place.
        const auto low = at::mm(in2.scalar_type() == group.A.scalar_type() ? in2 : in2.to(group.A.scalar_type()),
                                group.A.transpose(0, 1));
        if (input.is_meta())
            fb::count_work(fb::dim(in2, 0) * (2 * fb::weight_sizes(group.A)[0] *
                                              (fb::raw_size(in2, 1) + fb::raw_size(out2, 1))), 2);
        if (group.B.defined() && low.scalar_type() == out2.scalar_type() && fb::is_contiguous(out2)) {
            out2.addmm_(low, group.B.transpose(0, 1));
        } else {
            for (const auto& slice : group.slices) {
                auto rows = slice.row_size > 0 ? out2.narrow(1, slice.row_offset, slice.row_size) : out2;
                auto b = slice.b.defined() ? slice.b
                    : (slice.row_size > 0 ? group.B.narrow(0, slice.row_offset, slice.row_size) : group.B)
                          .narrow(1, slice.rank_offset, slice.rank);
                rows.add_(at::mm(low.narrow(1, slice.rank_offset, slice.rank), b.transpose(0, 1))
                              .to(rows.scalar_type()));
            }
        }
    }
    for (const auto& record : group.other) {
        auto target = record.row_size > 0 ? out2.narrow(1, record.row_offset, record.row_size) : out2;
        if (record.D.defined())
            target.add_(at::mm(in2.to(record.D.scalar_type()), record.D.transpose(0, 1)).to(target.scalar_type()),
                        record.scale);
        if (record.bias_delta.defined()) target.add_(record.bias_delta.to(target.scalar_type()), record.scale);
    }
    return out;
}

// [1, H, N, D] attention output back to [N, H*D] rows.
torch::Tensor merge_heads(const torch::Tensor& attended) {
    const auto shape = fb::shape(attended);   // [1, heads, tokens, width]
    return fb::reshape(attended.squeeze(0).transpose(0, 1), {shape[2], shape[1] * shape[3]});
}

// v of a fused qkv output, [N, 3*dim] -> [1, H, N, D] (a strided view).
torch::Tensor value_heads(const torch::Tensor& qkv, int64_t dim, int64_t heads) {
    return fb::view(qkv.narrow(1, 2 * dim, dim), {fb::dim(qkv, 0), heads, dim / heads}).permute({1, 0, 2}).unsqueeze(0);
}

torch::Tensor situ_split(const torch::Tensor& hidden, const torch::Tensor& gate) {
    const auto g = gate.to(torch::kFloat32);
    const auto h = hidden.to(torch::kFloat32);
    return ((4.0 * torch::tanh(g / 4.0) * torch::sigmoid(g)) * (25.0 * torch::tanh(h / 25.0)))
        .to(hidden.scalar_type());
}

// An INT8 linear's buffers in the layout its GEMM reads, which is the layout
// the file stores and the prepared master holds: [N, K], so a restore
// allocates the final storage once. The hand-written s8 GEMM multiplies
// (int8_convrot.hpp, Int8Gemm::HandWritten).
void shell_int8(nn::Linear& linear) {
    torch::NoGradGuard no_grad;
    const auto meta = torch::TensorOptions().device(torch::kMeta);
    const auto sizes = fb::weight_sizes(linear->weight);
    const auto n = sizes.at(0), k = sizes.at(1);
    linear->use_int8_convrot(torch::empty({n, k}, meta.dtype(torch::kInt8)),
                             torch::empty({n, 1}, meta.dtype(torch::kFloat32)), int8cr::kGroupSize);
    linear->use_int8_gemm(int8cr::Int8Gemm::HandWritten);
    bind_inference_tensor(linear->weight, torch::empty({0}, linear->weight.options()));
}

std::string underscored(std::string name) {
    std::replace(name.begin(), name.end(), '.', '_');
    return name;
}

std::vector<std::string> stems_of(const std::string& module) {
    return {module, "diffusion_model." + module, "model.diffusion_model." + module, "transformer." + module,
            "lora_unet_" + underscored(module), "lycoris_" + underscored(module)};
}
}  // namespace

MossNormImpl::MossNormImpl(int64_t dim) {
    weight = register_parameter("weight", nn::construction_empty({dim}), /*requires_grad=*/false);
}

MossDitConfig MossDitConfig::from_names(const std::vector<std::string>& names, const std::string& qkv_dtype) {
    MossDitConfig config;
    int64_t layers = 0;
    for (const auto& name : names) {
        if (!name.starts_with("layers.")) continue;
        const auto dot = name.find('.', 7);
        if (dot == std::string::npos) continue;
        layers = std::max<int64_t>(layers, std::stoll(name.substr(7, dot - 7)) + 1);
    }
    if (layers == 0) throw std::runtime_error("MOSS DiT has no transformer layers");
    config.layers = layers;
    config.int8 = qkv_dtype == "I8";
    if (!config.int8 && qkv_dtype != "BF16" && qkv_dtype != "F16" && qkv_dtype != "F32")
        throw std::runtime_error("MOSS DiT projection representation is not supported: " + qkv_dtype);
    return config;
}

MossTextBlockImpl::MossTextBlockImpl(const MossDitConfig& c) {
    qkv = register_module("qkv", nn::Linear(c.dim, 3 * c.dim, true));
    proj = register_module("proj", nn::Linear(c.dim, c.dim, true));
    ffn_gate = register_module("ffn_gate", nn::Linear(c.dim, c.ffn, true));
    ffn_up = register_module("ffn_up", nn::Linear(c.dim, c.ffn, true));
    ffn_down = register_module("ffn_down", nn::Linear(c.ffn, c.dim, true));
    norm1 = register_module("norm1", MossNorm(c.dim));
    norm2 = register_module("norm2", MossNorm(c.dim));
    q_norm = register_module("q_norm", MossNorm(c.head_width()));
    k_norm = register_module("k_norm", MossNorm(c.head_width()));
}

MossTextEmbedderImpl::MossTextEmbedderImpl(const MossDitConfig& c) {
    proj = register_module("proj", nn::Linear(c.text_dim, c.dim, true));
    blocks = register_module("blocks", torch::nn::ModuleList());
    for (int i = 0; i < 2; ++i) blocks->push_back(MossTextBlock(c));
}

MossProjImpl::MossProjImpl(const MossDitConfig& c) {
    qkv = register_module("qkv", nn::Linear(c.dim, 3 * c.dim, false));
    o = register_module("o", nn::Linear(c.dim, c.dim, false));
    ffn_up_gate = register_module("ffn_up_gate", nn::Linear(c.dim, 2 * c.ffn, false));
    ffn_down = register_module("ffn_down", nn::Linear(c.ffn, c.dim, false));
}

MossBlockImpl::MossBlockImpl(const MossDitConfig& c) {
    proj = register_module("proj", MossProj(c));
    norm1 = register_module("norm1", MossNorm(c.dim));
    norm2 = register_module("norm2", MossNorm(c.dim));
    q_norm = register_module("q_norm", MossNorm(c.head_width()));
    k_norm = register_module("k_norm", MossNorm(c.head_width()));
}

MossTimeEmbeddingImpl::MossTimeEmbeddingImpl(const MossDitConfig& c) {
    first = register_module("0", nn::Linear(c.freq_dim, c.dim, true));
    second = register_module("2", nn::Linear(c.dim, c.dim, true));
}

MossAdapterScope::MossAdapterScope(const Records* records) : previous_(g_adapters) { g_adapters = records; }
MossAdapterScope::~MossAdapterScope() { g_adapters = previous_; }
const MossAdapterScope::Records* MossAdapterScope::current() { return g_adapters; }

MossDiTImpl::MossDiTImpl(MossDitConfig c) : config(c) {
    if (c.dim % c.heads || c.head_width() != 128)
        throw std::invalid_argument("MOSS DiT requires 128-wide heads");
    video_embedder = register_module("video_embedder", nn::Linear(c.latent, c.dim, true));
    text_embedder = register_module("text_embedder", MossTextEmbedder(c));
    time_embedding = register_module("time_embedding", MossTimeEmbedding(c));
    shared_block_modulation = register_module("shared_block_modulation", nn::Linear(c.dim, 6 * c.dim, true));
    layers = register_module("layers", torch::nn::ModuleList());
    for (int64_t i = 0; i < c.layers; ++i) layers->push_back(MossBlock(c));
    final_norm_video = register_module("final_norm_video", MossNorm(c.dim));
    final_linear_video = register_module("final_linear_video", nn::Linear(c.dim, c.latent, false));
    video_head_modulation = register_module("video_head_modulation", nn::Linear(c.dim, 2 * c.dim, true));
}

void MossDiTImpl::prepare_int8_shell() {
    if (!config.int8) return;
    for (std::size_t i = 0; i < layers->size(); ++i) {
        auto& proj = layers->ptr<MossBlockImpl>(i)->proj;
        for (auto* linear : {&proj->qkv, &proj->o, &proj->ffn_up_gate, &proj->ffn_down}) shell_int8(*linear);
    }
}

std::vector<std::pair<std::string, nn::LinearImpl*>> MossDiTImpl::named_linears() {
    std::vector<std::pair<std::string, nn::LinearImpl*>> out;
    for (const auto& item : named_modules("", /*include_self=*/false))
        if (auto* linear = dynamic_cast<nn::LinearImpl*>(item.value().get())) out.emplace_back(item.key(), linear);
    return out;
}

namespace {
// The rotary tables of tokens at the given (r, f, h, w) coordinates, fp32
// [N, head_width/2] each. The reference builds the bands in fp32 on the CPU
// (1 / base**(i/n)) and the phases in fp32: same order of operations here.
std::pair<torch::Tensor, torch::Tensor> rope_of_coordinates(const plan::Dim& token_count, int64_t head_width,
    double base, torch::Device device,
    const std::function<void(const std::function<void(int64_t, const float[4])>&)>& each) {
    const int64_t bands = head_width / 8;           // per axis; four axes, sin and cos halves
    const int64_t half = head_width / 2;
    if (device.is_meta()) {
        const auto options = torch::TensorOptions().device(device).dtype(torch::kFloat32);
        return {fb::empty({token_count, half}, options), fb::empty({token_count, half}, options)};
    }
    // (the run's tables: no trace builds values)
    const auto tokens = token_count.value();
    std::vector<float> band(static_cast<std::size_t>(bands));
    for (int64_t i = 0; i < bands; ++i)
        band[static_cast<std::size_t>(i)] = 1.0f / std::pow(static_cast<float>(base),
            static_cast<float>(i) / static_cast<float>(bands));
    auto cosine = torch::empty({tokens, half}, torch::TensorOptions().dtype(torch::kFloat32));
    auto sine = torch::empty({tokens, half}, torch::TensorOptions().dtype(torch::kFloat32));
    float* c = cosine.data_ptr<float>();
    float* s = sine.data_ptr<float>();
    each([&](int64_t token, const float coords[4]) {
        for (int axis = 0; axis < 4; ++axis)
            for (int64_t i = 0; i < bands; ++i) {
                const float phase = coords[axis] * band[static_cast<std::size_t>(i)];
                c[token * half + axis * bands + i] = std::cos(phase);
                s[token * half + axis * bands + i] = std::sin(phase);
            }
    });
    return {transfer_prepared_tensor(cosine, device), transfer_prepared_tensor(sine, device)};
}
}  // namespace

std::pair<torch::Tensor, torch::Tensor> moss_rope_tables(const plan::Dim& height_dim, const plan::Dim& width_dim,
                                                         const plan::Dim& text_dim, int64_t head_width, double base,
                                                         torch::Device device, const plan::Dim& f_dim) {
    return rope_of_coordinates(height_dim * width_dim + text_dim, head_width, base, device, [&](const auto& fill) {
        // (the run's values: called only off Meta)
        const auto height = height_dim.value(), width = width_dim.value(), text_length = text_dim.value();
        const auto f_offset = f_dim.value();
        for (int64_t y = 0; y < height; ++y)
            for (int64_t x = 0; x < width; ++x) {
                const float coords[4] = {0.f, static_cast<float>(text_length + f_offset),
                                         static_cast<float>(y) - static_cast<float>(height - 1) / 2.f,
                                         static_cast<float>(x) - static_cast<float>(width - 1) / 2.f};
                fill(y * width + x, coords);
            }
        for (int64_t t = 0; t < text_length; ++t) {
            const float coords[4] = {0.f, static_cast<float>(t + f_offset), 0.f, 0.f};
            fill(height * width + t, coords);
        }
    });
}

std::pair<torch::Tensor, torch::Tensor> moss_reference_rope_tables(
    const std::vector<std::pair<plan::Dim, plan::Dim>>& shapes, int64_t head_width, double base, torch::Device device) {
    plan::Dim tokens = 0;
    for (const auto& [height, width] : shapes) tokens += height * width;
    return rope_of_coordinates(tokens, head_width, base, device, [&](const auto& fill) {
        int64_t offset = 0;
        for (std::size_t index = 0; index < shapes.size(); ++index) {
            const auto height = shapes[index].first.value(), width = shapes[index].second.value();   // (off Meta only)
            for (int64_t y = 0; y < height; ++y)
                for (int64_t x = 0; x < width; ++x) {
                    const float coords[4] = {static_cast<float>(index + 1), 0.f,
                                             static_cast<float>(y) - static_cast<float>(height - 1) / 2.f,
                                             static_cast<float>(x) - static_cast<float>(width - 1) / 2.f};
                    fill(offset + y * width + x, coords);
                }
            offset += height * width;
        }
    });
}

MossRopeScope::MossRopeScope() : previous_(g_rope) { g_rope = this; }
MossRopeScope::~MossRopeScope() { g_rope = previous_; }

namespace {
// The stage's tables for this sequence, built on first use (MossRopeScope).
std::pair<torch::Tensor, torch::Tensor> rope_tables(const plan::Dim& height, const plan::Dim& width,
                                                    const plan::Dim& text_length, int64_t head_width, double base,
                                                    torch::Device device, const plan::Dim& f_offset = 0) {
    auto* scope = g_rope;
    if (!scope) return moss_rope_tables(height, width, text_length, head_width, base, device, f_offset);
    for (const auto& e : scope->entries)
        if (e.height == height && e.width == width && e.text_length == text_length && e.f_offset == f_offset
            && e.cosine.device() == device)
            return {e.cosine, e.sine};
    auto built = moss_rope_tables(height, width, text_length, head_width, base, device, f_offset);
    scope->entries.push_back({height, width, text_length, f_offset, built.first, built.second});
    return built;
}
}  // namespace

MossTextTokens MossDiTImpl::embed_text(const torch::Tensor& context, const torch::Tensor& emphasis) {
    torch::NoGradGuard no_grad;
    const auto dtype = text_embedder->proj->weight.scalar_type();
    auto states = fb::rank(context) == 3 ? context.squeeze(0) : context;
    const auto length = fb::dim(states, 0);
    if (length == 0) throw std::invalid_argument("MOSS text conditioning has no tokens");
    auto [cosine, sine] = rope_tables(0, 0, length, config.head_width(), config.rope_base, states.device());
    std::optional<torch::Tensor> mask;
    if (emphasis.defined()) mask = fb::reshape(emphasis.to(states.device(), torch::kFloat32), {1, 1, 1, length});
    auto x = run_linear(text_embedder->proj, states.to(dtype));
    // (the blocks: one plan repeat, run_blocks)
    run_blocks(nullptr, 0, text_embedder->blocks->size(), [&](std::size_t i) {
        auto block = text_embedder->blocks->ptr<MossTextBlockImpl>(i);
        auto y = fused::rms_norm_w_fused(x, block->norm1->weight, kNormEps);
        auto qkv = run_linear(block->qkv, y);
        auto q = moss::qk_norm_rope(qkv, 0, config.heads, block->q_norm->weight, cosine, sine, kNormEps);
        auto k = moss::qk_norm_rope(qkv, config.dim, config.heads, block->k_norm->weight, cosine, sine, kNormEps);
        auto attended = managed_attention(q, k, value_heads(qkv, config.dim, config.heads), mask);
        x = x + run_linear(block->proj, merge_heads(attended));
        y = fused::rms_norm_w_fused(x, block->norm2->weight, kNormEps);
        x = x + run_linear(block->ffn_down, situ_split(run_linear(block->ffn_up, y), run_linear(block->ffn_gate, y)));
    });
    MossTextTokens out;
    out.tokens = x.contiguous();
    if (emphasis.defined()) out.bias = emphasis.to(states.device(), torch::kFloat32).contiguous();
    return out;
}

std::pair<torch::Tensor, torch::Tensor> MossDiTImpl::modulation_at(double timestep, torch::Device device,
                                                                   const MossTimeOverride* time_override) {
    const int64_t dim = config.dim;
    // Timestep: the sinusoid in float64, the MLP fed float32, as trained.
    torch::Tensor embedding;
    {
        const int64_t half = config.freq_dim / 2;
        auto host = torch::empty({1, config.freq_dim}, torch::TensorOptions().dtype(torch::kFloat32));
        float* values = host.data_ptr<float>();
        for (int64_t i = 0; i < half; ++i) {
            const double frequency = std::pow(10000.0, -static_cast<double>(i) / static_cast<double>(half));
            const double phase = timestep * frequency;
            values[i] = static_cast<float>(std::cos(phase));
            values[half + i] = static_cast<float>(std::sin(phase));
        }
        embedding = device.is_meta() ? host.to(device) : transfer_prepared_tensor(host, device);
    }
    torch::Tensor modulation, head;
    if (time_override && time_override->defined()) {
        // The distilled variant: its own fp32 time MLP and modulation biases,
        // the modulation weights themselves in fp32 ("keep these in fp32").
        const auto& o = *time_override;
        auto time = fb::linear(embedding, o.first_weight, o.first_bias);
        time = fb::linear(torch::silu(time), o.second_weight, o.second_bias);
        modulation = fb::linear(time, shared_block_modulation->weight.to(torch::kFloat32), o.modulation_bias)
            .view({6, dim});
        head = fb::linear(time, video_head_modulation->weight.to(torch::kFloat32), o.head_bias).view({2, dim});
    } else {
        const auto time_dtype = time_embedding->first->weight.scalar_type();
        auto time = run_linear(time_embedding->first, embedding.to(time_dtype));
        time = torch::silu(time);
        time = run_linear(time_embedding->second, time).to(torch::kFloat32);
        modulation = run_linear(shared_block_modulation,
            time.to(shared_block_modulation->weight.scalar_type())).to(torch::kFloat32).view({6, dim});
        head = run_linear(video_head_modulation,
            time.to(video_head_modulation->weight.scalar_type())).to(torch::kFloat32).view({2, dim});
    }
    return {modulation, head};
}

void MossDiTImpl::run_block(std::size_t index, torch::Tensor& residual, const torch::Tensor& modulation,
                            const torch::Tensor& cosine, const torch::Tensor& sine,
                            const std::optional<torch::Tensor>& mask, bool round_first_norm,
                            const MossReferenceCache::Block* extra, MossReferenceCache::Block* capture) {
    const auto device = residual.device();
    const auto dtype = video_embedder->weight.scalar_type();
    const int64_t dim = config.dim, heads = config.heads;
    auto block = layers->ptr<MossBlockImpl>(index);
    auto& proj = block->proj;
    // Until the first gated update the release's residual is still in the
    // model dtype, so its first norm is a bf16 norm (the residual's values
    // already are bf16). MOSS always runs bf16; another dtype keeps fp32.
    auto y = moss::rms_norm_modulate(residual, block->norm1->weight, modulation[1], modulation[0], kNormEps,
                                     dtype, round_first_norm && dtype == torch::kBFloat16);
    auto qkv = run_linear(proj->qkv, y);
    y = torch::Tensor{};
    auto q = moss::qk_norm_rope(qkv, 0, heads, block->q_norm->weight, cosine, sine, kNormEps);
    auto k = moss::qk_norm_rope(qkv, dim, heads, block->k_norm->weight, cosine, sine, kNormEps);
    auto v = value_heads(qkv, dim, heads);
    if (capture) {
        if (capture->keys.defined()) {
            // Kept past this block, in the storage the caller laid out for every
            // block before the first ran (prepare_references says why).
            // (a copy, never a conversion: what later forwards read is what this block made)
            TORCH_CHECK(k.scalar_type() == capture->keys.scalar_type() && v.scalar_type() == capture->values.scalar_type(),
                        "MOSS reference keys are not in the dtype their storage was laid out in");
            capture->keys.copy_(k);
            capture->values.copy_(v);
            k = capture->keys;
        } else {
            // (the values as their own storage, not a view of the fused projection)
            capture->keys = k;
            capture->values = v.contiguous();
        }
        v = capture->values;
    }
    if (extra) {
        k = at::cat({k, extra->keys}, 2);
        v = at::cat({v, extra->values}, 2);
    }
    torch::Tensor attended;
    if (sage && !mask && sage_fp8_supported(device)) {
        // (the kernel resets the handles it is given once each is quantised;
        // captured keys and values stay the cache's)
        auto owned = v.contiguous();
        v = qkv = torch::Tensor{};
        attended = sage_attn_fp8_owned(q, k, owned);
    } else {
        attended = managed_attention(q, k, v, mask);
    }
    q = k = v = qkv = torch::Tensor{};
    residual.addcmul_(run_linear(proj->o, merge_heads(attended)), modulation[2]);
    attended = torch::Tensor{};
    y = moss::rms_norm_modulate(residual, block->norm2->weight, modulation[4], modulation[3], kNormEps, dtype);
    auto activated = moss::situ(run_linear(proj->ffn_up_gate, y));
    y = torch::Tensor{};
    residual.addcmul_(run_linear(proj->ffn_down, activated), modulation[5]);
}

MossReferenceCache MossDiTImpl::prepare_references(const std::vector<torch::Tensor>& latents, bool at_image_frame,
                                                   const std::vector<int>& skip, MossReferenceCache* skipping) {
    torch::NoGradGuard no_grad;
    if (latents.empty()) return {};
    if (stream_host_ && !streamed_blocks_)
        throw std::logic_error("streamed MOSS reference pass has no execution session");
    const auto device = latents.front().device();
    const auto dtype = video_embedder->weight.scalar_type();
    std::vector<std::pair<plan::Dim, plan::Dim>> shapes;
    std::vector<torch::Tensor> rows;
    for (const auto& latent : latents) {
        // (an invariant of the caller's, not a card fault: a plain exception, as c10::Error would be read as one;
        // the sizes as traced, no guard: the check decides nothing a plan reads)
        const auto sizes = plan::traced_values(fb::shape(latent));
        if (sizes.size() != 4 || sizes[0] != 1 || sizes[1] != config.latent)
            throw std::logic_error("MOSS reference latent is not [1, " + std::to_string(config.latent) + ", h, w]");
        shapes.emplace_back(fb::dim(latent, 2), fb::dim(latent, 3));
        rows.push_back(latent.flatten(2).transpose(1, 2).squeeze(0).to(dtype));
    }
    MossReferenceCache cache;
    cache.at_image_frame = at_image_frame;
    auto video = (rows.size() == 1 ? rows.front() : at::cat(rows, 0)).contiguous();
    rows.clear();
    cache.tokens = fb::dim(video, 0);
    // (fp32, as the picture's residual is: the gates carry it in fp32)
    auto residual = run_linear(video_embedder, video).to(torch::kFloat32);
    video = torch::Tensor{};
    // A reference is clean: time 0, whatever the step.
    auto modulation = modulation_at(0.0, device, nullptr).first;
    auto [cosine, sine] = moss_reference_rope_tables(shapes, config.head_width(), config.rope_base, device);
    cache.blocks.resize(layers->size());
    for (const int layer : skip)
        if (layer < 0 || static_cast<std::size_t>(layer) >= layers->size())
            throw std::runtime_error("MOSS config: [moss] uncond_skip_layers / edit_uncond_skip_layers block " +
                                     std::to_string(layer) +
                                     " is not one of the DiT's " + std::to_string(layers->size()));
    // Every block's keys and values are kept for the whole stage, and they are
    // laid out here, in one piece each, before any block runs. Kept one block at
    // a time, each pair was allocated among that block's working tensors and
    // took two of the slots those are reused from, block after block: the
    // working set then grew by the slots it had lost, a second copy of the
    // largest ones for every block (4.4 GB at one megapixel of references,
    // measured 2026-12-01, against 2 GB of keys and values).
    const auto lay_out = [&](std::vector<MossReferenceCache::Block>& blocks, const std::vector<std::size_t>& indices) {
        if (indices.empty()) return;
        const plan::Shape shape{static_cast<int64_t>(indices.size()), 1, config.heads, cache.tokens,
                                config.head_width()};
        const auto options = torch::TensorOptions().dtype(dtype).device(device);
        auto keys = fb::empty(shape, options), values = fb::empty(shape, options);
        for (std::size_t slot = 0; slot < indices.size(); ++slot) {
            blocks[indices[slot]].keys = keys.select(0, static_cast<int64_t>(slot));
            blocks[indices[slot]].values = values.select(0, static_cast<int64_t>(slot));
        }
    };
    {
        std::vector<std::size_t> every(layers->size());
        for (std::size_t index = 0; index < every.size(); ++index) every[index] = index;
        lay_out(cache.blocks, every);
    }
    // A forward that skips blocks skips them for the references too (theirs is
    // the same stack), so past the first skipped block their keys are its own.
    // Before it the two stacks are one: the skipping cache shares those blocks.
    const bool branches = skipping && !skip.empty();
    const std::size_t branch_at = branches
        ? static_cast<std::size_t>(*std::min_element(skip.begin(), skip.end())) : layers->size();
    torch::Tensor branch;
    bool first_block = true;
    const auto block_forward = [&](std::size_t index) {
        if (index == branch_at) branch = residual.clone();
        run_block(index, residual, modulation, cosine, sine, std::nullopt, first_block, nullptr, &cache.blocks[index]);
        first_block = false;
    };
    run_blocks(streamed_blocks_.get(), 0, layers->size(), block_forward);
    if (!branches) return cache;

    skipping->at_image_frame = at_image_frame;
    skipping->tokens = cache.tokens;
    skipping->blocks.assign(layers->size(), {});
    for (std::size_t index = 0; index < branch_at; ++index) skipping->blocks[index] = cache.blocks[index];
    const std::unordered_set<int> skipped(skip.begin(), skip.end());
    {
        // (its own blocks, laid out as the other's are)
        std::vector<std::size_t> own;
        for (std::size_t index = branch_at; index < layers->size(); ++index)
            if (!skipped.count(static_cast<int>(index))) own.push_back(index);
        lay_out(skipping->blocks, own);
    }
    bool first_skipping = branch_at == 0;
    const auto skipping_forward = [&](std::size_t index) {
        if (skipped.count(static_cast<int>(index))) return;
        run_block(index, branch, modulation, cosine, sine, std::nullopt, first_skipping, nullptr,
                  &skipping->blocks[index]);
        first_skipping = false;
    };
    run_blocks(streamed_blocks_.get(), branch_at, layers->size(), skipping_forward);
    return cache;
}

torch::Tensor MossDiTImpl::forward(const torch::Tensor& x, double timestep, const MossTextTokens& text,
                                   const std::vector<int>& skip, const MossTimeOverride* time_override,
                                   const MossReferenceCache* references) {
    torch::NoGradGuard no_grad;
    if (stream_host_ && !streamed_blocks_)
        throw std::logic_error("streamed MOSS forward has no execution session");
    if (references && !references->defined()) references = nullptr;
    if (references && references->blocks.size() != layers->size())
        throw std::logic_error("MOSS reference cache is not this DiT's");
    const auto device = x.device();
    if (device.is_meta()) ++metadata_forward_count;
    const auto dtype = video_embedder->weight.scalar_type();
    const auto height = fb::dim(x, 2), width = fb::dim(x, 3), grid = height * width;
    const auto length = fb::dim(text.tokens, 0), tokens = grid + length;
    const int64_t dim = config.dim;

    auto [modulation, head] = modulation_at(timestep, device, time_override);

    // [image | text] in fp32: the reference's fp32 gates carry the residual in fp32.
    auto video = x.flatten(2).transpose(1, 2).squeeze(0).to(dtype).contiguous();
    auto residual = fb::empty({tokens, dim}, video.options().dtype(torch::kFloat32));
    fb::narrow(residual, 0, 0, grid).copy_(run_linear(video_embedder, video));
    fb::narrow(residual, 0, grid, length).copy_(text.tokens);
    // (references read at the picture's f: the picture and its text move to meet them, where they were keyed)
    auto [cosine, sine] = rope_tables(height, width, length, config.head_width(), config.rope_base, device,
                                      references && references->at_image_frame ? plan::Dim(0) - length : plan::Dim(0));
    std::optional<torch::Tensor> mask;
    if (text.bias.defined()) {
        // (the references' keys, after the text's, are not biased)
        auto bias = fb::zeros({1, 1, 1, tokens + (references ? references->tokens : plan::Dim(0))}, residual.options());
        fb::narrow(bias, 3, grid, length).copy_(fb::reshape(text.bias, {1, 1, 1, length}));
        mask = bias;
    }
    for (const int layer : skip)
        if (layer < 0 || layer >= static_cast<int>(layers->size()))
            throw std::runtime_error("MOSS config: [moss] uncond_skip_layers / edit_uncond_skip_layers block " +
                                     std::to_string(layer) +
                                     " is outside the DiT's " + std::to_string(layers->size()) + " blocks");
    const std::unordered_set<int> skipped(skip.begin(), skip.end());

    bool first_block = true;
    const auto block_forward = [&](std::size_t index) {
        if (skipped.count(static_cast<int>(index))) return;
        run_block(index, residual, modulation, cosine, sine, mask, first_block,
                  references ? &references->blocks[index] : nullptr, nullptr);
        first_block = false;
    };
    const auto run_range = [&](std::size_t begin, std::size_t end) {
        foxburrow::run_blocks(streamed_blocks_.get(), begin, end, block_forward);
    };
    auto* fb = current_fbcache();
    if (fb && fb->active && layers->size() > 1) {
        // First-Block-Cache, as the Cosmos DiT runs it (fbcache.hpp): block 0,
        // then its residual decides whether the rest of the stack is computed
        // or forecast from the steps that were. The residual is updated in
        // place here, so block 0's input is a copy, freed once the decision is
        // made; the stack's input is held in the ring row its residual then
        // overwrites (no copy of its own).
        bool skip_stack = false;
        {
            const auto before = residual.clone();
            run_range(0, 1);
            skip_stack = fb->decide_skip(residual - before);
        }
        auto& branch = fb->cur();
        if (skip_stack) {
            branch.add_forecast(residual, plan::Dim(0), fb->step, fb->taylor_order);
            foxburrow::skip_blocks();
        } else {
            auto slot = fb::view(branch.next_slot(), fb::shape(residual));
            slot.copy_(residual);
            run_range(1, layers->size());
            at::sub_out(slot, residual, slot);
            branch.commit(fb->step);
        }
    } else {
        run_range(0, layers->size());
    }

    auto normed = moss::rms_norm_modulate(fb::narrow(residual, 0, 0, grid).contiguous(), final_norm_video->weight,
                                          head[1], head[0], kNormEps, dtype);
    auto out = run_linear(final_linear_video, normed).to(torch::kFloat32);   // [grid, latent]
    return fb::reshape(out.transpose(0, 1), {1, config.latent, height, width});
}

void MossDiTImpl::set_streaming_source(std::shared_ptr<const Weights> host, torch::Device device,
                                       c10::ScalarType dtype, std::string tenant) {
    if (config.int8)
        throw std::logic_error("MOSS DiT block streaming is implemented for the dense representation only");
    stream_host_ = std::move(host);
    stream_device_ = device;
    stream_dtype_ = dtype;
    stream_tenant_ = std::move(tenant);
}

void MossDiTImpl::begin_stream_session() {
    if (!stream_host_ || streamed_blocks_)
        throw std::logic_error("MOSS streaming session requires an idle prepared representation");
    std::vector<StreamedBlockSequence::Block> sequence;
    for (std::size_t index = 0; index < layers->size(); ++index)
        sequence.push_back({"layers." + std::to_string(index) + ".", layers->ptr(index), {}, {}, {}});
    streamed_blocks_ = std::make_unique<StreamedBlockSequence>(stream_host_, stream_device_,
        stream_dtype_, stream_tenant_, std::move(sequence));
}

void MossDiTImpl::end_stream_session() { streamed_blocks_.reset(); }

std::vector<LoraPreparationTarget> moss_dit_lora_targets(const MossDitConfig& config,
    const std::function<torch::Tensor(const std::string&, torch::Device, c10::ScalarType)>& clean_weight) {
    std::vector<LoraPreparationTarget> targets;
    const auto add = [&](const std::string& module, std::vector<int64_t> shape, const std::string& stem_module,
                         int row_offset = 0, int row_size = 0) {
        LoraPreparationTarget target;
        target.module_name = module;
        target.kind = LoraFactorKind::Linear;
        target.shape = std::move(shape);
        target.source_stems = stems_of(stem_module);
        target.row_offset = row_offset;
        target.row_size = row_size;
        if (clean_weight)
            target.clean_weight = [clean_weight, module, row_offset, row_size](torch::Device device, c10::ScalarType dtype) {
                auto weight = clean_weight(module, device, dtype);
                return row_size > 0 ? weight.narrow(0, row_offset, row_size) : weight;
            };
        targets.push_back(std::move(target));
    };
    const auto d = config.dim, f = config.ffn;
    for (int64_t i = 0; i < config.layers; ++i) {
        const auto p = "layers." + std::to_string(i) + ".proj.";
        add(p + "qkv", {3 * d, d}, p + "qkv");
        add(p + "qkv", {d, d}, p + "q", 0, static_cast<int>(d));
        add(p + "qkv", {d, d}, p + "k", static_cast<int>(d), static_cast<int>(d));
        add(p + "qkv", {d, d}, p + "v", static_cast<int>(2 * d), static_cast<int>(d));
        add(p + "o", {d, d}, p + "o");
        add(p + "ffn_up_gate", {2 * f, d}, p + "ffn_up_gate");
        add(p + "ffn_down", {d, f}, p + "ffn_down");
    }
    for (int i = 0; i < 2; ++i) {
        const auto p = "text_embedder.blocks." + std::to_string(i) + ".";
        add(p + "qkv", {3 * d, d}, p + "qkv");
        add(p + "proj", {d, d}, p + "proj");
        add(p + "ffn_gate", {f, d}, p + "ffn_gate");
        add(p + "ffn_up", {f, d}, p + "ffn_up");
        add(p + "ffn_down", {d, f}, p + "ffn_down");
    }
    add("text_embedder.proj", {d, config.text_dim}, "text_embedder.proj");
    add("video_embedder", {d, config.latent}, "video_embedder");
    add("final_linear_video", {config.latent, d}, "final_linear_video");
    return targets;
}

MossAdapterScope::Records moss_adapter_records(MossDiTImpl& model, const PreparedLoraFactors& factors,
                                               torch::Device device) {
    // Every factor uploads as prepared (the plan's H2D is exactly their bytes);
    // the stacked A and folded B are then built on the card, where the stage's
    // metadata replay sees every allocation. No host-side copies.
    std::unordered_map<std::string, nn::LinearImpl*> linears;
    for (const auto& [name, linear] : model.named_linears()) linears.emplace(name, linear);
    const auto upload = [&](const torch::Tensor& tensor) {
        return tensor.defined() ? (device.is_meta() ? tensor.to(device) : transfer_prepared_tensor(tensor, device))
                                : torch::Tensor{};
    };
    std::unordered_map<const nn::LinearImpl*, std::vector<const PreparedLoraFactor*>> pending;
    MossAdapterScope::Records records;
    for (const auto& factor : factors.records) {
        const auto found = linears.find(factor.module_name);
        if (found == linears.end())
            throw std::logic_error("MOSS LoRA factor targets no DiT linear: " + factor.module_name);
        auto& group = records[found->second];
        if (factor.A.defined() && factor.B.defined() && !factor.D.defined()) {
            pending[found->second].push_back(&factor);
            if (factor.bias_delta.defined()) {
                nn::LinearImpl::LoraRec bias;
                bias.bias_delta = upload(factor.bias_delta);
                bias.scale = factor.scale;
                bias.row_offset = factor.row_offset;
                bias.row_size = factor.row_size;
                group.other.push_back(std::move(bias));
            }
        } else {
            nn::LinearImpl::LoraRec record;
            record.D = upload(factor.D);
            record.bias_delta = upload(factor.bias_delta);
            record.scale = factor.scale;
            record.row_offset = factor.row_offset;
            record.row_size = factor.row_size;
            group.other.push_back(std::move(record));
        }
    }
    for (auto& [linear, entries] : pending) {
        auto& group = records[linear];
        const auto dtype = entries.front()->A.scalar_type();
        // A bf16 stack folds into one zero-padded B: two GEMMs, accumulated in
        // place. An fp32 stack (the distillation adapter, rank 128) keeps each
        // record's own B: its products are fp32 and added per record anyway.
        const bool fold = dtype != torch::kFloat32;
        const int64_t outputs = linear->weight_int8.defined() && fb::weight_numel(linear->weight_int8)
            ? fb::weight_numel(linear->weight_int8_scale) : fb::weight_sizes(linear->weight).at(0);
        std::vector<torch::Tensor> as;
        int64_t rank = 0;
        for (const auto* f : entries) { as.push_back(upload(f->A).to(dtype)); rank += fb::weight_sizes(f->A).at(0); }
        group.A = as.size() == 1 ? as.front().contiguous() : at::cat(as, 0);
        as.clear();
        if (fold) group.B = torch::zeros({outputs, rank}, torch::TensorOptions().device(device).dtype(dtype));
        int64_t offset = 0;
        for (const auto* f : entries) {
            const auto r = fb::weight_sizes(f->A).at(0);
            auto b = upload(f->B);
            // Out of place: the upload may alias the prepared factor.
            if (f->scale != 1.0f) b = b.to(torch::kFloat32).mul(f->scale);
            b = b.to(dtype);
            if (fold) {
                auto rows = f->row_size > 0 ? group.B.narrow(0, f->row_offset, f->row_size) : group.B;
                rows.narrow(1, offset, r).copy_(b);
                group.slices.push_back({offset, r, f->row_offset, f->row_size, {}});
            } else {
                group.slices.push_back({offset, r, f->row_offset, f->row_size, b.contiguous()});
            }
            offset += r;
        }
    }
    return records;
}

}  // namespace foxburrow
