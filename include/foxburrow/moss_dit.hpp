#pragma once

// foxburrow::MossDiT — the MOSS-Image 5B single-stream DiT (OpenMOSS).
//
// Module names are the checkpoint's own (Comfy-Org repackage and OpenMOSS
// release alike), so a prepared host master restores by name:
//
//   video_embedder              Linear(128 -> 3072)
//   text_embedder.proj          Linear(4096 -> 3072)
//   text_embedder.blocks.{0,1}  qkv / proj / ffn_{gate,up,down} (+bias), norm1/2, q_/k_norm
//   time_embedding.{0,2}        Linear(256 -> 3072) SiLU Linear(3072 -> 3072)
//   shared_block_modulation     Linear(3072 -> 6*3072), ONE modulation for all 42 blocks
//   layers.N.proj.{qkv,o,ffn_up_gate,ffn_down}   (no bias; INT8 ConvRot or bf16)
//   layers.N.{norm1,norm2,q_norm,k_norm}
//   final_norm_video, final_linear_video, video_head_modulation
//
// A quantised linear's weight is its `weight_int8` / `weight_int8_scale`
// buffers (prepared master keys of the same names), its bf16 Parameter empty.
//
// Arithmetic follows the official pipeline_moss_image.py: fp32 timestep MLP
// input, fp32 modulation, fp32 residual stream (the reference's fp32 gates
// promote it), bf16 projections, fp32 velocity.

#include "foxburrow/lora.hpp"
#include "foxburrow/no_init_layers.hpp"
#include "foxburrow/plan_dim.hpp"

#include <torch/torch.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace foxburrow {

class StreamedBlockSequence;
class Weights;

struct MossNormImpl : torch::nn::Module {
    explicit MossNormImpl(int64_t dim);
    torch::Tensor weight;
};
TORCH_MODULE(MossNorm);

struct MossDitConfig {
    int64_t dim = 3072, ffn = 8192, heads = 24, layers = 42;
    int64_t text_dim = 4096, freq_dim = 256, latent = 128;
    double rope_base = 10000.0;
    bool int8 = false;   // the block projections are INT8 ConvRot
    int64_t head_width() const { return dim / heads; }
    // Geometry from a checkpoint's (or master's) tensor names; `qkv_dtype` is
    // the safetensors spelling of layers.0.proj.qkv.weight ("I8" = INT8 ConvRot).
    static MossDitConfig from_names(const std::vector<std::string>& names, const std::string& qkv_dtype);
};

struct MossTextBlockImpl : torch::nn::Module {
    MossTextBlockImpl(const MossDitConfig& config);
    nn::Linear qkv{nullptr}, proj{nullptr}, ffn_gate{nullptr}, ffn_up{nullptr}, ffn_down{nullptr};
    MossNorm norm1{nullptr}, norm2{nullptr}, q_norm{nullptr}, k_norm{nullptr};
};
TORCH_MODULE(MossTextBlock);

struct MossTextEmbedderImpl : torch::nn::Module {
    explicit MossTextEmbedderImpl(const MossDitConfig& config);
    nn::Linear proj{nullptr};
    torch::nn::ModuleList blocks{nullptr};
};
TORCH_MODULE(MossTextEmbedder);

struct MossProjImpl : torch::nn::Module {
    explicit MossProjImpl(const MossDitConfig& config);
    nn::Linear qkv{nullptr}, o{nullptr}, ffn_up_gate{nullptr}, ffn_down{nullptr};
};
TORCH_MODULE(MossProj);

struct MossBlockImpl : torch::nn::Module {
    explicit MossBlockImpl(const MossDitConfig& config);
    MossProj proj{nullptr};
    MossNorm norm1{nullptr}, norm2{nullptr}, q_norm{nullptr}, k_norm{nullptr};
};
TORCH_MODULE(MossBlock);

struct MossTimeEmbeddingImpl : torch::nn::Module {
    explicit MossTimeEmbeddingImpl(const MossDitConfig& config);
    nn::Linear first{nullptr}, second{nullptr};   // registered as "0" and "2"
};
TORCH_MODULE(MossTimeEmbedding);

// One prompt's text tokens after the DiT's own text embedder: they depend on
// the prompt alone, never on the step, so a denoise computes each once.
struct MossTextTokens {
    torch::Tensor tokens;     // [L, dim] bf16
    torch::Tensor bias;       // [L] fp32 attention logit bias (log emphasis), or undefined
};

// The 8-step distillation's replacements for the time MLP and the two
// modulation biases (fp32). Applied per forward, so the distilled variant runs
// on the base model's resident DiT instead of a second 5 GB copy.
struct MossTimeOverride {
    torch::Tensor first_weight, first_bias, second_weight, second_bias;   // time_embedding.{0,2}
    torch::Tensor modulation_bias, head_bias;     // shared_block_modulation / video_head_modulation
    bool defined() const { return first_weight.defined(); }
};

// The reference pictures of one denoise (an edit LoRA's; the released model
// takes none), as every block's keys and values for them. The layout is
// Moss-Image-Edit's (chinoll): a reference is clean, so its tokens are
// modulated at time 0, and it attends only to the references, so nothing of it
// depends on the step, the prompt or the picture being made: computed once
// (MossDiTImpl::prepare_references) and read by every forward, whose image and
// text tokens attend to their own keys and these.
struct MossReferenceCache {
    struct Block { torch::Tensor keys, values; };   // [1, heads, R, head_width], model dtype
    std::vector<Block> blocks;                       // one per DiT block
    plan::Dim tokens = 0;                            // R: every reference's tokens together
    // Where the references sit on the rotary f axis against the picture and
    // its text. false: at the text's start (Moss-Image-Edit: the picture at
    // f = text length, text token t at f = t, references at f = 0). true: at
    // the picture's own f (ai-toolkit's edit training: the same, the picture
    // and its text moved by -text length, so the references' keys still do not
    // depend on the prompt).
    bool at_image_frame = false;
    bool defined() const { return !blocks.empty(); }
};

// At-output adapter records for one denoise, by linear. Installed for the
// forwards of a stage on the executing thread only: the resident DiT stays
// shared and immutable, so lanes with different LoRA stacks run it at once.
// One linear's adapters, grouped for the forward: every low-rank record's A
// concatenated along the rank (one GEMM of the input for all of them, e.g. a
// LoRA's q, k and v slices of the fused qkv), each B accumulating straight into
// its rows of the output; full-delta and bias records as they come.
struct MossLinearAdapters {
    torch::Tensor A;                         // [R, in]: every low-rank record's A, stacked
    torch::Tensor B;                         // [out, R]: each record's B in its rows and rank
                                             // columns, scale folded in (zero elsewhere);
                                             // undefined for an fp32 stack (see slices)
    // Each record's rows and rank columns within B: an fp32 stack (the
    // distillation adapter) multiplies per record, not through B's zeros.
    struct Slice { int64_t rank_offset = 0, rank = 0; int row_offset = 0, row_size = 0; torch::Tensor b; };
    std::vector<Slice> slices;
    std::vector<nn::LinearImpl::LoraRec> other;   // D / bias-only records
};

class MossAdapterScope {
public:
    using Records = std::unordered_map<const nn::LinearImpl*, MossLinearAdapters>;
    explicit MossAdapterScope(const Records* records);
    ~MossAdapterScope();
    MossAdapterScope(const MossAdapterScope&) = delete;
    MossAdapterScope& operator=(const MossAdapterScope&) = delete;
    static const Records* current();
private:
    const Records* previous_;
};

struct MossDiTImpl : torch::nn::Module {
    // Empty: the component store default-constructs a holder its loader replaces.
    MossDiTImpl() = default;
    explicit MossDiTImpl(MossDitConfig config);

    // Registers each block linear's INT8 buffers (shape-only) in the layout the
    // GEMM reads ([N, K], as the file stores and the prepared master holds
    // them) and empties its Parameter, so a restore binds the buffers.
    // Construction scope only.
    void prepare_int8_shell();
    // Names of every INT8 / bf16 block linear, for LoRA targeting.
    std::vector<std::pair<std::string, nn::LinearImpl*>> named_linears();

    MossTextTokens embed_text(const torch::Tensor& context, const torch::Tensor& emphasis = {});

    // One velocity prediction. `x` [1, 128, h, w] (any float dtype), `timestep`
    // the model's own time value (sigma * 1000 for the release schedule; the
    // DMD step code for the distilled sampler). `skip` lists block indices the
    // forward leaves out (the release's negative-branch skip of block 22).
    // Returns fp32 [1, 128, h, w].
    // `references`: the denoise's reference pictures (prepare_references), or none.
    torch::Tensor forward(const torch::Tensor& x, double timestep, const MossTextTokens& text,
                          const std::vector<int>& skip = {}, const MossTimeOverride* time_override = nullptr,
                          const MossReferenceCache* references = nullptr);

    // Every block's keys and values for the reference latents ([1, 128, h, w]
    // each, as the VAE encodes them; up to four, each its own size). Reference i
    // sits at rotary coordinates (i + 1, 0, row, column), rows and columns
    // centred as the picture's are: the axis the released model leaves at 0.
    // `skipping` (with a non-empty `skip`): also filled, for the forwards that
    // skip exactly the blocks of `skip`; it shares the blocks before the first.
    MossReferenceCache prepare_references(const std::vector<torch::Tensor>& latents, bool at_image_frame = false,
                                          const std::vector<int>& skip = {}, MossReferenceCache* skipping = nullptr);

    // Block streaming: blocks come from the prepared master one at a time.
    void set_streaming_source(std::shared_ptr<const Weights> host, torch::Device device,
                              c10::ScalarType dtype, std::string tenant);
    bool streamed() const noexcept { return static_cast<bool>(stream_host_); }
    void begin_stream_session();
    void end_stream_session();

    MossDitConfig config;
    nn::Linear video_embedder{nullptr};
    MossTextEmbedder text_embedder{nullptr};
    MossTimeEmbedding time_embedding{nullptr};
    nn::Linear shared_block_modulation{nullptr};
    torch::nn::ModuleList layers{nullptr};
    MossNorm final_norm_video{nullptr};
    nn::Linear final_linear_video{nullptr};
    nn::Linear video_head_modulation{nullptr};

    std::uint64_t metadata_forward_count = 0;
    // Quantized joint attention (SageAttention2++: INT8 QK, FP8 PV) where the
    // card supports it and no logit bias applies. The checkpoint itself names
    // INT8 attention for every block (comfy_attention.config).
    bool sage = false;

private:
    // The time MLP and the two modulations of one time value: [6, dim] for the
    // blocks and [2, dim] for the head, fp32.
    std::pair<torch::Tensor, torch::Tensor> modulation_at(double timestep, torch::Device device,
                                                          const MossTimeOverride* time_override);
    // One block over `residual` ([N, dim] fp32), in place. `extra`: keys and
    // values the block's queries attend to beside its own (the references');
    // `capture`: where this block's own keys and values are kept.
    void run_block(std::size_t index, torch::Tensor& residual, const torch::Tensor& modulation,
                   const torch::Tensor& cosine, const torch::Tensor& sine, const std::optional<torch::Tensor>& mask,
                   bool round_first_norm, const MossReferenceCache::Block* extra, MossReferenceCache::Block* capture);

    std::shared_ptr<const Weights> stream_host_;
    torch::Device stream_device_{torch::kCPU};
    c10::ScalarType stream_dtype_ = c10::kBFloat16;
    std::string stream_tenant_;
    std::unique_ptr<StreamedBlockSequence> streamed_blocks_;
};
TORCH_MODULE(MossDiT);

// The four rotary axes' phases for one sequence, fp32 [N, head_width/2] each:
// image tokens (h, w grid, centred) first, then `text_length` text tokens.
// (`f_offset`: added to every token's f coordinate, MossReferenceCache::at_image_frame)
// (Dims: a plan's trace builds Meta tables at its formulas; the run builds the values)
std::pair<torch::Tensor, torch::Tensor> moss_rope_tables(const plan::Dim& height, const plan::Dim& width,
                                                         const plan::Dim& text_length, int64_t head_width,
                                                         double base, torch::Device device,
                                                         const plan::Dim& f_offset = 0);
// The same for reference pictures alone, each `shapes` entry one's (height,
// width) in tokens: reference i at (i + 1, 0, row, column), centred.
std::pair<torch::Tensor, torch::Tensor> moss_reference_rope_tables(
    const std::vector<std::pair<plan::Dim, plan::Dim>>& shapes, int64_t head_width, double base, torch::Device device);

// The rotary tables of one denoise, built once per (grid, text length) instead
// of once per forward: a stage walks the same two or three sequences a hundred
// times, and each build is half a million sines on the CPU and an upload. Held
// by the stage (its scope), so the tables are the stage's memory like every
// other activation of it. No scope: every forward builds its own, as before.
class MossRopeScope {
public:
    MossRopeScope();
    ~MossRopeScope();
    MossRopeScope(const MossRopeScope&) = delete;
    MossRopeScope& operator=(const MossRopeScope&) = delete;
    struct Entry { plan::Dim height, width, text_length, f_offset; torch::Tensor cosine, sine; };
    std::vector<Entry> entries;
private:
    MossRopeScope* previous_;
};

// The LoRA preparation targets of a MOSS DiT: each projection, with the
// spellings LoRA trainers use for it, and q/k/v as row slices of the fused qkv.
std::vector<LoraPreparationTarget> moss_dit_lora_targets(const MossDitConfig& config,
    const std::function<torch::Tensor(const std::string&, torch::Device, c10::ScalarType)>& clean_weight);

// Upload a prepared stack's factors for one denoise, by the module each targets.
MossAdapterScope::Records moss_adapter_records(MossDiTImpl& model, const PreparedLoraFactors& factors,
                                               torch::Device device);

}  // namespace foxburrow
