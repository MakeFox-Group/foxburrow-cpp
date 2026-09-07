#include "foxburrow/model_registry.hpp"

#include "foxburrow/checksum.hpp"
#include "foxburrow/safetensors.hpp"

#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>
#include <sys/inotify.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>

namespace foxburrow {
namespace {
// Erase an index row only if it still points at THIS entry: two files can
// share a lowered name or a hash (copy, rename mid-scan), and a blind erase
// un-indexed a different, still-live model.
template <class Index>
void erase_index_if(Index& index, const std::string& key,
                    const std::shared_ptr<ModelEntry>& e) {
    if (auto jt = index.find(key); jt != index.end() && jt->second == e) index.erase(jt);
}
// Cross-map cleanup on a kind change: drop the OTHER map's row for this
// lowered name only if it belongs to THIS PATH (a same-stem row for a
// different live file must survive).
template <class Index>
void erase_same_path(Index& index, const std::string& key,
                     const std::shared_ptr<ModelEntry>& e) {
    if (auto jt = index.find(key); jt != index.end() && jt->second && jt->second->path == e->path)
        index.erase(jt);
}
}  // namespace

namespace {

std::string to_lower(std::string s) {
    for (auto& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

// ---- hashing-progress formatting helpers ----------------------------------

// Group an integer with thousands separators: 12345 -> "12,345".
std::string commafy(std::uint64_t v) {
    std::string s = std::to_string(v);
    std::string out;
    out.reserve(s.size() + s.size() / 3);
    const int n = static_cast<int>(s.size());
    for (int i = 0; i < n; ++i) {
        if (i && (n - i) % 3 == 0) out.push_back(',');
        out.push_back(s[i]);
    }
    return out;
}

// Humanize a duration in seconds: "2d 4h", "3h 12m", "5m 09s", "42s".
std::string human_dur(double sec) {
    if (!std::isfinite(sec) || sec < 0) return "—";
    auto s = static_cast<std::uint64_t>(sec + 0.5);
    const std::uint64_t d = s / 86400; s %= 86400;
    const std::uint64_t h = s / 3600;  s %= 3600;
    const std::uint64_t m = s / 60;    s %= 60;
    char buf[48];
    if      (d) std::snprintf(buf, sizeof buf, "%llud %lluh", (unsigned long long)d, (unsigned long long)h);
    else if (h) std::snprintf(buf, sizeof buf, "%lluh %llum", (unsigned long long)h, (unsigned long long)m);
    else if (m) std::snprintf(buf, sizeof buf, "%llum %02llus", (unsigned long long)m, (unsigned long long)s);
    else        std::snprintf(buf, sizeof buf, "%llus", (unsigned long long)s);
    return buf;
}

// Files-per-minute, with a decimal only when the rate is slow enough to need it.
std::string fmt_rate(double per_min) {
    char buf[32];
    if (per_min >= 100.0) std::snprintf(buf, sizeof buf, "%.0f/min", per_min);
    else                  std::snprintf(buf, sizeof buf, "%.1f/min", per_min);
    return buf;
}

// Compact unicode progress bar: ▕████████░░░░░░░░░░░░▏
std::string progress_bar(double frac, int width = 18) {
    frac = frac < 0 ? 0 : (frac > 1 ? 1 : frac);
    const int fill = static_cast<int>(frac * width + 0.5);
    std::string b = "▕";  // ▕
    for (int i = 0; i < width; ++i) b += (i < fill ? "█" : "░");  // █ / ░
    b += "▏";  // ▏
    return b;
}

// Above this many pending files we consider the run a "bulk" batch: per-file
// log lines drop to debug and the periodic progress line takes over.
constexpr std::uint64_t kBulkThreshold = 8;
// Minimum gap between progress lines.
constexpr double kProgressIntervalS = 3.0;

std::int64_t file_mtime_ns(const std::filesystem::path& p) {
    std::error_code ec;
    auto ftime = std::filesystem::last_write_time(p, ec);
    if (ec) return 0;
    // Convert file_clock to system epoch ns; portable-ish via duration_cast.
    auto sys = std::chrono::file_clock::to_sys(ftime);
    return std::chrono::duration_cast<std::chrono::nanoseconds>(sys.time_since_epoch()).count();
}

// Read the JSON header of a safetensors file without mapping the data section.
// Returns parsed JSON; empty object on failure.
nlohmann::json read_safetensors_header(const std::filesystem::path& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return nlohmann::json::object();
    std::uint64_t header_len = 0;
    f.read(reinterpret_cast<char*>(&header_len), 8);
    if (!f || header_len == 0 || header_len > (256ULL * 1024 * 1024)) {
        return nlohmann::json::object();
    }
    std::string buf;
    buf.resize(header_len);
    f.read(buf.data(), static_cast<std::streamsize>(header_len));
    if (!f) return nlohmann::json::object();
    try {
        return nlohmann::json::parse(buf);
    } catch (...) {
        return nlohmann::json::object();
    }
}

// Bytes before the data section: the 8-byte header length prefix plus the
// header itself. Every data_offsets pair in the header is relative to the end
// of this span, so it is what a declared tensor end has to be measured from.
// Returns 0 if the file cannot be read as safetensors at all.
std::uint64_t header_span_bytes(const std::filesystem::path& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return 0;
    std::uint64_t header_len = 0;
    f.read(reinterpret_cast<char*>(&header_len), 8);
    if (!f || header_len == 0 || header_len > (256ULL * 1024 * 1024)) return 0;
    return 8 + header_len;
}

// Pull the first integer in a "[a,b,c]" JSON shape list. Helper for cheap
// shape probes on the safetensors header without materializing anything.
int shape_at(const nlohmann::json& entry, std::size_t idx) {
    if (!entry.is_object() || !entry.contains("shape")) return -1;
    const auto& s = entry["shape"];
    if (!s.is_array() || idx >= s.size()) return -1;
    // audit (HIGH crash): a non-integer shape element (corrupt/adversarial header) would throw
    // nlohmann::json::type_error out of .get<int>(), up through classify/process_entry/hasher_loop
    // (a raw std::thread entry point) -> std::terminate. One bad dropped-in .safetensors must not
    // crash the daemon, so guard the element type too.
    if (!s[idx].is_number_integer()) return -1;
    // audit (hostile-file misclassify): a safetensors header dim is int64. Reading
    // it straight into `int` truncates the high bits, so a crafted out-of-range dim
    // (e.g. 2^32 + 128) would wrap to a small value and spoof a shape probe
    // (== 128, == 2048, ...). Read the full int64 and reject anything outside int
    // range so it can never match a probe constant. Valid models (normal dims) are
    // far below INT_MAX and are unchanged.
    const std::int64_t v = s[idx].get<std::int64_t>();
    if (v < std::numeric_limits<int>::min() || v > std::numeric_limits<int>::max())
        return -1;
    return static_cast<int>(v);
}

// Classifier version. BUMP THIS whenever classify() below changes in a way that could alter an
// already-cached entry's kind or lora_arch. On the next scan, cached entries whose stored "cv"
// differs are RE-CLASSIFIED from the header only (a ~1 MB read) -- the cached full-file hash is
// kept, so there is no expensive re-hash and no need to clear the fpcache. History:
//   "1"  SDXL mixed-context fix + Anima kohya/PEFT LoRA detection.
//   "2"  Anima diffusion_model.blocks. detection also accepts .lora_down/.lora_up (not just .lora_A/B).
//   "3"  Wan 2.2 DiT / VAE / umT5 + Wan LoRA detection. The Wan VAE and the Anima (Wan 2.1) VAE
//        BOTH have a bare top-level conv2.weight, so an already-cached Wan VAE was stamped
//        AnimaVAE; and a Wan LoRA matched the Anima diffusion_model.blocks. branch and was
//        stamped arch=anima. Both need a re-classify.
//   "5"  LTX text-encoder detection no longer keys on spiece_model alone -- umT5-XXL has one too and
//        the LTX branch runs first, so umT5 was stamped LtxTextEncoder and Wan lost its encoder.
//   "4"  LTX-2.3 DiT / text projection / Gemma text encoder / TAE detection. The LTX branch was
//        added to classify() WITHOUT bumping this, so every LTX file that had already been scanned
//        kept its pre-LTX kind (Unknown) forever: the daemon advertised no ltx_checkpoints, the bot
//        found none, PickWanModel() fell back to a Wan DiT, and every /video silently ran WAN. The
//        LTX pipeline was never reached at all.
// H3 detection (DiT/TE/VAE kinds and the LoRA arch) was added WITHOUT bumping
// this, deliberately. A bump invalidates every cached classification in the
// fleet and forces a full re-scan on the next start of every burrow -- and on a
// production box that is thousands of LoRAs re-read at once, for a family none
// of them had ever classified before. H3 is brand new: nothing in any existing
// fpcache was ever stamped with an H3 kind, so there is no stale entry to
// correct. The one box that had already scanned H3 files had its H3 cache
// entries removed by hand instead.
static constexpr const char* kClassifierVersion = "5";

// Classify a safetensors header (already loaded as JSON) into a ModelKind +
// extract any per-kind markers. Forge's classification heuristics:
//   SDXL:    has conditioner.embedders.0 AND .1 (or label_emb in the UNet)
//   SD1.5:   has cond_stage_model.* (single CLIP-L) and model.diffusion_model.*
//   LoRA:    has lora_unet_*, lora_te*, no model.diffusion_model.* keys
//   LoRA arch (sdxl vs sd15): inferred from cross-attn context_dim — SDXL is
//                             2048, SD1.5 is 768 — visible in any
//                             lora_unet_*.attn2.to_k.lora_down.weight shape.
void classify(const nlohmann::json& header, ModelEntry& out) {
    bool has_unet_keys = false;
    bool has_lora_keys = false;
    bool has_sdxl_clip_g = false;
    bool has_sdxl_label_emb = false;
    bool has_sd15_cond_stage = false;
    bool has_lora_te2 = false;   // a second text encoder (CLIP-G) => dual-encoder SDXL, never SD1.5
    int lora_cross_attn_context_dim = -1;

    // Z-Image discriminators:
    bool zi_dit_x_embedder = false;     // S3-DiT signature: top-level x_embedder.weight
    bool zi_dit_refiner    = false;     // noise_refiner.* or context_refiner.*
    bool zi_vae_decoder    = false;     // top-level decoder.conv_in.* (no SGM prefix)
    int  zi_vae_latent_ch  = -1;        // from decoder.conv_in.weight shape[1]
    bool zi_qwen3_embed    = false;     // model.embed_tokens.weight present
    int  zi_qwen3_vocab    = -1;        // from model.embed_tokens.weight shape[0]
    bool zi_lora_keys      = false;     // diffusion_model.layers.N.<x>.lora_A/B.weight
    bool anima_lora_keys   = false;     // lora_unet_blocks_N_{adaln_modulation,{self,cross}_attn_*_proj}
    bool anima_peft_lora   = false;     // PEFT: diffusion_model.blocks.N.<cosmos_mod>.lora_A/B.weight
    // LTX-2.3 DiT LoRA. NO branch produced lora_arch="ltx", so an LTX LoRA was
    // stamped "sdxl" by the generic fallback and then rejected by the
    // dispatcher's arch gate — every LTX LoRA job failed at prepare time, even
    // though LtxDiTImpl::apply_lora supports both key conventions in full.
    bool ltx_lora_keys     = false;     // lora_unet_transformer_blocks_… / transformer.transformer_blocks.…
    // MiniMax-H3 DiT LoRA (the turbo distills). PEFT spelling only in the wild:
    //   diffusion_model.blocks.0.attn.qkv_proj.lora_A.weight
    //   diffusion_model.token_refiner.blocks.0.mlp.fc1.lora_B.weight
    // Distinct from the Anima PEFT branch, which shares the
    // diffusion_model.blocks. prefix but gates on Cosmos module names
    // (adaln_modulation / self_attn / cross_attn) that H3 never uses.
    bool h3_lora_keys      = false;

    // Flux2 (klein 9b/4b) signatures.
    bool flux2_dit_doubleblocks = false;   // double_blocks.0.img_attn.qkv.weight
    bool flux2_dit_singleblocks = false;   // single_blocks.0.linear1.weight
    bool flux2_dit_img_in       = false;   // img_in.weight with in_channels=128
    bool flux2_vae_bn           = false;   // bn.running_mean (128-d, post-shuffle)
    bool flux2_vae_z32          = false;   // decoder.conv_in.weight with z_channels=32
    bool flux2_vae_quant_conv   = false;   // quant_conv [64,64,1,1]
    int  qwen3_hidden           = 0;       // distinguishes 4B (2560), 8B (4096), 0.6B (1024)

    // Anima (Cosmos-Predict2-2B) signatures.
    bool anima_dit_llm_adapter = false;    // model.diffusion_model.llm_adapter.* (unique to Anima)
    bool anima_vae_conv2       = false;    // bare top-level conv2.weight (Wan 2.1 VAE root)

    // Wan 2.2 TI2V-5B (video) signatures.
    bool wan_dit_patch_embed = false;      // bare patch_embedding.weight (5-D Conv3d, root level)
    // ---- LTX-2.3 markers. Each is unique to exactly one of the four files. ----
    bool ltx_dit_connector = false;   // model.diffusion_model.video_embeddings_connector.*
    bool ltx_tae_enc0      = false;   // encoder.0.weight with 48 in-channels (3 * patch^2)
    bool ltx_gemma_spiece  = false;   // the embedded SentencePiece model
    bool ltx_gemma_embed   = false;   // model.embed_tokens.weight [262208, 3840] — Gemma 3 12B
    bool ltx_text_proj     = false;   // text_embedding_projection.video_aggregate_embed.*
    // MiniMax-H3. Each of the four files has ONE key that no other checkpoint in
    // the tree carries, which is what makes the classification safe to run early.
    bool h3_dit_audio_out  = false;   // final_layer.audio_out.weight (packed AV DiT)
    bool h3_te_deepstack   = false;   // visual.deepstack_merger_list.* (Qwen3-VL)
    bool h3_vvae_registers = false;   // decoder.register_tokens (ViT3D decoder)
    bool h3_avae_snake     = false;   // decoder.resblocks.*.activations.*.act.beta
    bool wan_vae_z48         = false;      // bare conv2.weight with 48 out-channels (Wan 2.2 z_dim)
    bool umt5_shared_vocab   = false;      // shared.weight [256384, 4096] — umT5-XXL, unique vocab
    bool wan_lora_keys       = false;      // diffusion_model.blocks.N.{self_attn,cross_attn,ffn}.<bare>.lora_*

    for (auto it = header.begin(); it != header.end(); ++it) {
        const std::string& k = it.key();
        if (k == "__metadata__") continue;
        if (k == "v_pred")  out.sdxl_v_pred = true;
        if (k == "ztsnr")   out.sdxl_ztsnr = true;

        if (k.rfind("model.diffusion_model.", 0) == 0) {
            has_unet_keys = true;
            if (k.rfind("model.diffusion_model.label_emb.", 0) == 0) {
                has_sdxl_label_emb = true;
            }
        }
        if (k.rfind("conditioner.embedders.1.", 0) == 0)   has_sdxl_clip_g = true;
        if (k.rfind("cond_stage_model.", 0) == 0)          has_sd15_cond_stage = true;

        if (k.rfind("lora_unet_", 0) == 0 ||
            k.rfind("lora_te1_", 0) == 0 ||
            k.rfind("lora_te2_", 0) == 0 ||
            k.rfind("lora_te_",  0) == 0)
        {
            has_lora_keys = true;
            // A second text encoder (CLIP-G) only exists in dual-encoder SDXL; SD1.5 LoRAs never
            // carry lora_te2_ keys. Definitive SDXL signal on its own.
            if (k.rfind("lora_te2_", 0) == 0) has_lora_te2 = true;
            // Cross-attn context dim: SDXL is 2048, SD1.5 is 768. Take the MAX across ALL attn2
            // layers, not the first one that happens to serialize -- some SDXL LoRAs (merged /
            // frankenmerged, or trained with mixed tooling) carry a handful of stray 768-context
            // attn2 blocks alongside the real 2048 ones. Grabbing the first key seen classified the
            // whole LoRA by that stray block: "big hyper bulge v1" (Illustrious/SDXL) has 132
            // attn2_to_k at 2048 and 16 at 768, and its first-serialized one is 768 -> was called
            // sd15 and rejected at bake-prep on every SDXL job.
            if (k.find("attn2_to_k.lora_down.weight") != std::string::npos)
            {
                int cd = shape_at(it.value(), 1);
                if (cd > lora_cross_attn_context_dim) lora_cross_attn_context_dim = cd;
            }
        }

        // Z-Image DiT signatures. Two file variants exist in the wild:
        //   * Comfy-Org split files: bare keys (e.g. "x_embedder.weight")
        //   * ComfyUI full-checkpoint / FP8 variants: "model.diffusion_model." prefix
        const auto matches_dit_x = (k == "x_embedder.weight" || k == "x_embedder.bias" ||
                                    k == "model.diffusion_model.x_embedder.weight" ||
                                    k == "model.diffusion_model.x_embedder.bias");
        const auto matches_dit_refiner = (k.rfind("noise_refiner.", 0) == 0 ||
                                          k.rfind("context_refiner.", 0) == 0 ||
                                          k.rfind("model.diffusion_model.noise_refiner.", 0) == 0 ||
                                          k.rfind("model.diffusion_model.context_refiner.", 0) == 0);
        if (matches_dit_x)       zi_dit_x_embedder = true;
        if (matches_dit_refiner) zi_dit_refiner    = true;

        // Z-Image (Flux) VAE: top-level decoder.* without first_stage_model prefix.
        if (k == "decoder.conv_in.weight") {
            zi_vae_decoder = true;
            zi_vae_latent_ch = shape_at(it.value(), 1);  // [out, in, k, k]
        }
        if (k.rfind("decoder.", 0) == 0 || k.rfind("encoder.", 0) == 0) {
            // Could be Flux VAE — promotes if we also have the conv_in signature.
            if (k == "decoder.conv_in.weight" || k == "encoder.conv_in.weight") {
                if (!zi_vae_decoder && k == "decoder.conv_in.weight") {
                    zi_vae_decoder = true;
                    zi_vae_latent_ch = shape_at(it.value(), 1);
                }
            }
        }

        // Qwen3 text encoder. hidden_size distinguishes the variants:
        //   2560 → Qwen3-4B → Z-Image
        //   4096 → Qwen3-8B → Flux2
        if (k == "model.embed_tokens.weight") {
            zi_qwen3_embed = true;
            zi_qwen3_vocab = shape_at(it.value(), 0);
            qwen3_hidden   = shape_at(it.value(), 1);
        }

        // ---- Flux2 (klein) DiT signatures ----
        if (k.rfind("double_blocks.", 0) == 0 &&
            k.find(".img_attn.qkv.weight") != std::string::npos)
        {
            flux2_dit_doubleblocks = true;
        }
        if (k.rfind("single_blocks.", 0) == 0 &&
            k.find(".linear1.weight") != std::string::npos)
        {
            flux2_dit_singleblocks = true;
        }
        if (k == "img_in.weight" && shape_at(it.value(), 1) == 128) {
            flux2_dit_img_in = true;
        }

        // ---- Flux2 VAE signatures ----
        // bn.running_mean is a 128-d (post-pixel-shuffle channel count)
        // running stat — no Z-Image VAE has this, so it's the strongest
        // single signal.
        if (k == "bn.running_mean" && shape_at(it.value(), 0) == 128) {
            flux2_vae_bn = true;
        }
        if (k == "decoder.conv_in.weight" && shape_at(it.value(), 1) == 32) {
            flux2_vae_z32 = true;
        }
        if (k == "quant_conv.weight" && shape_at(it.value(), 0) == 64) {
            flux2_vae_quant_conv = true;
        }

        // ---- Anima (Cosmos-Predict2-2B) signatures ----
        // The in-DiT llm_adapter is unique to Anima and rides under the
        // model.diffusion_model. prefix (so the DiT must be classified BEFORE
        // the SDXL has_unet_keys fallback).
        if (k.rfind("model.diffusion_model.llm_adapter.", 0) == 0) {
            anima_dit_llm_adapter = true;
        }
        // Qwen-Image VAE (= Wan 2.1) has bare-key conv1/conv2 at the root — no
        // other VAE in the tree has a top-level conv2.weight.
        if (k == "conv2.weight") {
            anima_vae_conv2 = true;
            // ...and so does the Wan 2.2 3D VAE, which is the SAME topology one
            // generation on. The ONLY thing that separates them is the latent
            // width: Wan 2.1 / Qwen-Image is 16 channels, Wan 2.2 is 48. Without
            // this the Wan VAE classifies as AnimaVAE and the Anima bundle picks
            // it up, which fails deep inside the decoder with a shape mismatch.
            if (shape_at(it.value(), 0) == 48) wan_vae_z48 = true;
        }

        // ---- Wan 2.2 TI2V-5B signatures ----
        // The Wan DiT's patch embed is a ROOT-level Conv3d — no `model.` and no
        // `model.diffusion_model.` prefix — which no other checkpoint in the tree
        // has, so one key settles it.
        if (k == "patch_embedding.weight") wan_dit_patch_embed = true;
        if (k.rfind("model.diffusion_model.video_embeddings_connector.", 0) == 0)
            ltx_dit_connector = true;
        if (k == "spiece_model") ltx_gemma_spiece = true;
        if (k == "final_layer.audio_out.weight")   h3_dit_audio_out  = true;
        if (k.rfind("visual.deepstack_merger_list.", 0) == 0) h3_te_deepstack = true;
        if (k == "decoder.register_tokens")        h3_vvae_registers = true;
        if (k.rfind("decoder.resblocks.", 0) == 0 &&
            k.size() > 9 && k.compare(k.size() - 9, 9, ".act.beta") == 0)
            h3_avae_snake = true;
        // spiece_model ALONE is not enough: umT5-XXL embeds one too, and the LTX
        // branch runs before Wan, so keying on it stole Wan's text encoder and
        // broke every Wan job with "no umT5-XXL text encoder in registry". Pair
        // it with Gemma 3 12B's own embedding shape.
        if (k == "model.embed_tokens.weight" && shape_at(it.value(), 1) == 3840)
            ltx_gemma_embed = true;
        if (k.rfind("text_embedding_projection.video_aggregate_embed.", 0) == 0)
            ltx_text_proj = true;
        // The TAE's first conv takes 48 in-channels (3 * patch^2, patch 4),
        // which no other encoder.0 in the tree does.
        if (k == "encoder.0.weight" && shape_at(it.value(), 1) == 48)
            ltx_tae_enc0 = true;
        // umT5-XXL: the 256384-entry sentencepiece vocab is unique here (every
        // Qwen3 encoder is 151936), and 4096-d pins it to the XXL.
        if (k == "shared.weight" && shape_at(it.value(), 0) == 256384
                                 && shape_at(it.value(), 1) == 4096) {
            umt5_shared_vocab = true;
        }
        // Wan LoRA (Kijai / Comfy-Org): dotted module paths under
        // `diffusion_model.`, with BARE projection names (self_attn.q, ffn.0) —
        // where Cosmos/Anima uses `_proj`-suffixed ones (self_attn.q_proj) and
        // Z-Image uses `layers.` not `blocks.`. Must be tested BEFORE the Anima
        // diffusion_model.blocks. branch, which would otherwise claim it.
        if (k.rfind("diffusion_model.blocks.", 0) == 0 &&
            (k.find(".lora_down.weight") != std::string::npos ||
             k.find(".lora_up.weight")   != std::string::npos ||
             k.find(".lora_A.weight")    != std::string::npos ||
             k.find(".lora_B.weight")    != std::string::npos) &&
            (k.find(".ffn.0.")        != std::string::npos ||
             k.find(".ffn.2.")        != std::string::npos ||
             k.find(".self_attn.q.")  != std::string::npos ||
             k.find(".self_attn.k.")  != std::string::npos ||
             k.find(".self_attn.v.")  != std::string::npos ||
             k.find(".self_attn.o.")  != std::string::npos ||
             k.find(".cross_attn.q.") != std::string::npos ||
             k.find(".cross_attn.k.") != std::string::npos ||
             k.find(".cross_attn.v.") != std::string::npos ||
             k.find(".cross_attn.o.") != std::string::npos))
        {
            wan_lora_keys = true;
        }

        // Z-Image LoRA: diffusion_model.layers.N.<target>.lora_A/B.weight
        // (No `model.` prefix, no `lora_unet_` prefix — distinguishes from SDXL.)
        if (k.rfind("diffusion_model.layers.", 0) == 0 &&
            (k.find(".lora_A.weight") != std::string::npos ||
             k.find(".lora_B.weight") != std::string::npos))
        {
            zi_lora_keys = true;
        }

        // Anima (Cosmos-Predict2) LoRA in the `diffusion_model.blocks.` native naming:
        //   diffusion_model.blocks.N.<cosmos_mod>.{lora_A/B | lora_down/up}.weight
        // No `lora_unet_` prefix (so has_lora_keys stays false) and no `model.` prefix (so
        // has_unet_keys stays false), which is why this format previously fell through to
        // ModelKind::Unknown and was never recognised as a LoRA at all. Told apart from Z-Image
        // (which is diffusion_model.LAYERS) by the `blocks` segment plus a Cosmos DiT module name.
        //
        // BOTH LoRA-tensor suffix conventions occur in the wild on this prefix: PEFT (.lora_A/.lora_B,
        // e.g. Birisoba) and kohya (.lora_down/.lora_up, e.g. toony_e621_anima). Match either -- the
        // suffix is just the factor naming; the arch is fixed by the prefix + Cosmos module. The baker
        // already handles both: build_module_cands emits a `diffusion_model.<mod>` candidate for the
        // lora_unet_ prefix, and reconstruct_lora maps .lora_A/.lora_B AND .lora_down/.lora_up.
        if (k.rfind("diffusion_model.blocks.", 0) == 0 &&
            (k.find(".lora_A.weight")    != std::string::npos ||
             k.find(".lora_B.weight")    != std::string::npos ||
             k.find(".lora_down.weight") != std::string::npos ||
             k.find(".lora_up.weight")   != std::string::npos) &&
            (k.find("adaln_modulation") != std::string::npos ||
             k.find("cross_attn")       != std::string::npos ||
             k.find("self_attn")        != std::string::npos))
        {
            anima_peft_lora = true;
        }

        // ---- MiniMax-H3 DiT LoRA ----
        // Matched on the H3 module names, which no other family in the tree uses
        // in this combination: qkv_proj/out_proj under `.attn.` (not self_attn or
        // cross_attn), and fc1/fc2 under `.mlp.`. token_refiner is H3-only and is
        // accepted on its own.
        // Both spellings are in the wild: the CivitAI repacks carry a
        // `diffusion_model.` prefix, larryvrh's originals do not. h3_canon()
        // strips the prefix when present, so both reach the same modules.
        if ((k.rfind("diffusion_model.blocks.", 0) == 0 ||
             k.rfind("diffusion_model.token_refiner.blocks.", 0) == 0 ||
             k.rfind("blocks.", 0) == 0 ||
             k.rfind("token_refiner.blocks.", 0) == 0 ||
             k.rfind("final_layer.adaln_proj.", 0) == 0) &&
            (k.find(".lora_A.weight")    != std::string::npos ||
             k.find(".lora_B.weight")    != std::string::npos ||
             k.find(".lora_down.weight") != std::string::npos ||
             k.find(".lora_up.weight")   != std::string::npos) &&
            (k.find(".attn.qkv_proj") != std::string::npos ||
             k.find(".attn.out_proj") != std::string::npos ||
             k.find(".mlp.fc1")       != std::string::npos ||
             k.find(".mlp.fc2")       != std::string::npos ||
             k.find(".adaln_proj.")   != std::string::npos))
        {
            h3_lora_keys = true;
        }

        // ---- LTX-2.3 DiT LoRA ----
        // Two spellings in the wild, both of which LtxDiTImpl::apply_lora's
        // canon() already strips:
        //   kohya     lora_unet_transformer_blocks_0_attn1_to_q.lora_down.weight
        //   diffusers transformer.transformer_blocks.0.attn1.to_q.lora_A.weight
        // Matched on the `transformer_blocks` segment PLUS one of the module
        // names apply_lora targets, so a bare "some transformer" LoRA for an
        // unsupported family is not swept in. Anima is `blocks.` (no
        // `transformer_`) and Z-Image is `layers.`, so neither collides.
        {
            const bool ltx_prefix =
                k.rfind("lora_unet_transformer_blocks_", 0) == 0 ||
                k.find("transformer.transformer_blocks.") != std::string::npos ||
                k.find("diffusion_model.transformer_blocks.") != std::string::npos;
            const bool ltx_factor =
                k.find(".lora_A.weight")    != std::string::npos ||
                k.find(".lora_B.weight")    != std::string::npos ||
                k.find(".lora_down.weight") != std::string::npos ||
                k.find(".lora_up.weight")   != std::string::npos;
            const bool ltx_module =
                k.find("attn1")       != std::string::npos ||
                k.find("attn2")       != std::string::npos ||
                k.find("ff.net")      != std::string::npos ||
                k.find("ff_net")      != std::string::npos ||
                k.find("patchify_proj") != std::string::npos ||
                k.find("proj_out")    != std::string::npos;
            if (ltx_prefix && ltx_factor && ltx_module) ltx_lora_keys = true;
        }

        // Anima (Cosmos-Predict2) LoRA. It shares the `lora_unet_` prefix with SDXL LoRAs, but the
        // block naming alone tells them apart: Cosmos DiT is a FLAT stack, so its keys are
        // `lora_unet_blocks_<digit>_...`, whereas every SDXL UNet LoRA nests under
        // down_blocks/up_blocks/mid_block (diffusers) or input_blocks/output_blocks/middle_block
        // (ldm) -- none of which put a digit immediately after `lora_unet_blocks_`.
        //
        // This structural check is used INSTEAD OF fingerprinting specific module names
        // (adaln_modulation / q_proj). A LoRA that trained only, say, the MLP or only k/v/o
        // projections has none of those named modules, so the old fingerprint missed it, it fell
        // through to the generic branch, and -- having no attn2_to_k either -- got stamped arch=sdxl
        // and was then rejected on every Anima job. The block prefix is present regardless of which
        // modules were trained. (Same class of bug as the SDXL context-dim issue above.)
        if (k.rfind("lora_unet_blocks_", 0) == 0) {
            const char c = k.size() > 17 ? k[17] : '\0';   // char after "lora_unet_blocks_"
            if (c >= '0' && c <= '9') anima_lora_keys = true;
        }
    }

    // ---- Z-Image LoRA classification (before generic LoRA) ----
    if (zi_lora_keys && !has_unet_keys && !has_lora_keys) {
        out.kind = ModelKind::LoRA;
        out.lora_arch = "zimage";
        return;
    }

    // ---- Flux2 (klein) classification — must come BEFORE Z-Image since
    // the Qwen3-8B file shares the same `model.embed_tokens.weight` key
    // as Z-Image's Qwen3-4B (only the hidden_size differs). ----
    if (flux2_dit_doubleblocks && flux2_dit_singleblocks && flux2_dit_img_in) {
        out.kind = ModelKind::Flux2DiT;
        return;
    }
    if (flux2_vae_bn || (flux2_vae_z32 && flux2_vae_quant_conv)) {
        out.kind = ModelKind::Flux2VAE;
        return;
    }
    if (zi_qwen3_embed && zi_qwen3_vocab == 151936 && qwen3_hidden == 4096) {
        out.kind = ModelKind::Flux2TextEncoder;
        return;
    }

    // ---- MiniMax-H3 classification. Each test keys on a tensor unique to that
    // file, so ordering against the other families is not load-bearing — but it
    // sits before LTX because H3's video VAE also has bare decoder.* roots. ----
    if (h3_dit_audio_out)  { out.kind = ModelKind::H3DiT;         return; }
    if (h3_te_deepstack)   { out.kind = ModelKind::H3TextEncoder; return; }
    if (h3_vvae_registers) { out.kind = ModelKind::H3VideoVAE;    return; }
    if (h3_avae_snake)     { out.kind = ModelKind::H3AudioVAE;    return; }

    // ---- LTX-2.3 classification. BEFORE Wan: the LTX text encoder is a Gemma
    // checkpoint that would otherwise fall through to generic sniffing, and the
    // TAE's bare encoder.N/decoder.N roots are shared with other tiny AEs. ----
    if (ltx_dit_connector) { out.kind = ModelKind::LtxDiT;            return; }
    if (ltx_text_proj)     { out.kind = ModelKind::LtxTextProjection; return; }
    if (ltx_gemma_spiece && ltx_gemma_embed)
                           { out.kind = ModelKind::LtxTextEncoder;    return; }
    if (ltx_tae_enc0)      { out.kind = ModelKind::LtxTAE;            return; }

    // ---- Wan REJECTION, not classification (plan section 0.7) ----
    //
    // The Wan kinds are gone with the family. The DETECTORS are not, and must
    // not be: they are what stops a Wan file being mistaken for something we do
    // still run. The Wan 2.2 VAE and the Anima (Wan 2.1) VAE share the bare
    // conv1/conv2 root and differ only in latent width (48 vs 16), so deleting
    // the z48 test does not make the Wan VAE unclassifiable -- it makes it
    // classify as AnimaVAE, get picked up by an Anima bundle, and fail deep
    // inside the decoder with a shape mismatch. Likewise umT5-XXL embeds a
    // SentencePiece model and would otherwise drift toward the LTX Gemma
    // branch's `spiece_model` marker.
    //
    // So each still matches, and each returns Unknown: recognised, and
    // deliberately not offered. That is a file the burrow declines to advertise,
    // which is the loud-and-early failure the removal is for.
    if (wan_dit_patch_embed || wan_vae_z48 || umt5_shared_vocab ||
        (wan_lora_keys && !has_unet_keys)) {
        out.kind = ModelKind::Unknown;
        return;
    }

    // ---- Anima (Cosmos-Predict2-2B) classification — before Z-Image and the
    // SDXL has_unet_keys fallback (the DiT lives under model.diffusion_model.). ----
    if (anima_dit_llm_adapter) {
        out.kind = ModelKind::AnimaDiT;
        return;
    }
    if (anima_vae_conv2) {
        out.kind = ModelKind::AnimaVAE;
        return;
    }
    if (zi_qwen3_embed && zi_qwen3_vocab == 151936 && qwen3_hidden == 1024) {
        out.kind = ModelKind::AnimaTextEncoder;
        return;
    }

    // ---- Z-Image classification ----
    if (zi_dit_x_embedder || zi_dit_refiner) {
        out.kind = ModelKind::ZImageDiT;
        return;
    }
    if (zi_vae_decoder && zi_vae_latent_ch == 16) {
        out.kind = ModelKind::ZImageVAE;
        return;
    }
    if (zi_qwen3_embed && zi_qwen3_vocab == 151936) {
        out.kind = ModelKind::ZImageTextEncoder;
        return;
    }

    // ---- Anima (Cosmos DiT) LoRA — a `lora_unet_` LoRA whose modules are Cosmos DiT
    // (adaln_modulation / {self,cross}_attn_*_proj). MUST precede the generic
    // has_lora_keys → SDXL fallback below, which would otherwise stamp it arch=sdxl and
    // the dispatcher's arch gate would reject it on an Anima model. ----
    if (anima_lora_keys && has_lora_keys && !has_unet_keys) {
        out.kind = ModelKind::LoRA;
        out.lora_arch = "anima";
        return;
    }

    // ---- Anima (Cosmos DiT) PEFT-format LoRA — diffusion_model.blocks.N.*.lora_A/B ----
    // Separate from the kohya branch above because this format sets neither has_lora_keys
    // (no lora_unet_ prefix) nor has_unet_keys (no model. prefix); without this it landed on
    // ModelKind::Unknown and vanished. MUST precede the generic has_lora_keys → SDXL fallback.
    if (anima_peft_lora && !has_unet_keys) {
        out.kind = ModelKind::LoRA;
        out.lora_arch = "anima";
        return;
    }

    // ---- LTX-2.3 DiT LoRA ----
    // MUST precede the generic has_lora_keys → SDXL fallback: the kohya spelling
    // carries a `lora_unet_` prefix, so it sets has_lora_keys and would otherwise
    // be stamped "sdxl" and then rejected by the dispatcher's arch gate.
    if (ltx_lora_keys && !has_unet_keys) {
        out.kind = ModelKind::LoRA;
        out.lora_arch = "ltx";
        return;
    }

    // ---- MiniMax-H3 DiT LoRA ----
    // Same reasoning as the two branches above: PEFT spelling sets neither
    // has_lora_keys nor has_unet_keys, so without this it lands on Unknown and
    // never reaches the bot at all.
    if (h3_lora_keys && !has_unet_keys) {
        out.kind = ModelKind::LoRA;
        out.lora_arch = "h3";
        return;
    }

    // ---- SDXL/SD1.5/LoRA classification ----
    if (has_lora_keys && !has_unet_keys) {
        out.kind = ModelKind::LoRA;
        // te2 (CLIP-G) is definitive SDXL and wins outright. Otherwise fall back to the cross-attn
        // context dim (now the MAX over all attn2 layers): 2048 -> SDXL, 768 -> SD1.5, unknown -> SDXL.
        if (has_lora_te2)                            out.lora_arch = "sdxl";
        else if (lora_cross_attn_context_dim == 2048) out.lora_arch = "sdxl";
        else if (lora_cross_attn_context_dim == 768)  out.lora_arch = "sd15";
        else out.lora_arch = "sdxl";
    } else if (has_unet_keys && (has_sdxl_clip_g || has_sdxl_label_emb)) {
        out.kind = ModelKind::SDXLCheckpoint;
    } else if (has_unet_keys && has_sd15_cond_stage) {
        out.kind = ModelKind::SD15Checkpoint;
    } else if (has_unet_keys) {
        out.kind = ModelKind::SDXLCheckpoint;
    } else {
        out.kind = ModelKind::Unknown;
    }
}

}  // namespace

ModelRegistry::ModelRegistry(Config cfg) : cfg_(std::move(cfg)) {
    // FpCaches are created lazily per-subdirectory during scan(). This way
    // /loras/style/.fpcache and /loras/character/.fpcache are independent
    // files — moving or renaming a category subtree never invalidates the
    // fingerprints of other categories.
}

FpCache* ModelRegistry::cache_for_dir(const std::filesystem::path& dir) {
    const std::string key = dir.string();
    std::lock_guard lk(caches_mu_);
    auto it = dir_to_cache_.find(key);
    if (it != dir_to_cache_.end()) return it->second;
    auto c = std::make_unique<FpCache>(dir);
    c->load();
    FpCache* raw = c.get();
    dir_to_cache_[key] = raw;
    caches_.push_back(std::move(c));
    return raw;
}

std::optional<std::string> ModelRegistry::file_extra(
    const std::filesystem::path& file, const std::string& key) {
    FpCache* c = cache_for_dir(file.parent_path());
    if (!c) return std::nullopt;
    auto row = c->get(file.filename().string());
    if (!row) return std::nullopt;
    auto it = row->extras.find(key);
    if (it == row->extras.end()) return std::nullopt;
    return it->second;
}

void ModelRegistry::set_file_extra(const std::filesystem::path& file,
                                   const std::string& key, const std::string& value) {
    if (FpCache* c = cache_for_dir(file.parent_path()))
        c->set_extra(file.filename().string(), key, value);
}

ModelRegistry::~ModelRegistry() {
    // The flag write must happen UNDER q_mu_, even though stopping_ is atomic.
    // Atomicity does not close the evaluate-then-enqueue window in the hasher's
    // wait: a notify_all from a thread that never held q_mu_ can land after the
    // waiter tested the predicate and before it registered on the condvar.
    // Nothing else pushes to queue_ during teardown, so that lost wakeup means
    // the join below never returns.
    { std::lock_guard<std::mutex> lk(q_mu_); stopping_ = true; }
    q_cv_.notify_all();
    // The discovery walk FIRST: it feeds the hash queue, so joining the
    // hashers while it is still enqueuing would race teardown. It is also a
    // joinable member — destroying one is std::terminate, so this join is not
    // optional. The walk polls stopping_ once per directory entry, so it
    // unwinds within one entry rather than making the restart wait out a
    // 35,640-file tier; the same flag stops the hashers draining behind it.
    //
    // Residual risk, stated rather than papered over: the poll sits BETWEEN
    // entries, so it cannot interrupt a blocking syscall already in flight.
    // A genuinely stalled mount can still hold this join for as long as the
    // kernel holds that stat(). Bounding that needs async or timeout-wrapped
    // I/O, which the walk does not have; what is fixed is the common case,
    // where the wait was the whole remaining tier rather than one entry.
    if (scan_thread_.joinable()) scan_thread_.join();
    for (auto& t : hashers_) if (t.joinable()) t.join();
    reconcile_cv_.notify_all();
    if (reconcile_thread_.joinable()) reconcile_thread_.join();
    if (watch_thread_.joinable()) watch_thread_.join();
    if (inotify_fd_ >= 0) ::close(inotify_fd_);
}

void ModelRegistry::attach(EventBus& bus) {
    bus_.store(&bus, std::memory_order_release);
    // Replay-on-attach: if start() already discovered files, publish them
    // now so the late-attached subscriber catches up. Hot-reload code
    // paths will publish in real time once added.
    std::shared_lock lock(mu_);
    for (const auto& [path, e] : by_path_) {
        bus.publish(ModelDiscovered{
            /*family=*/std::string{}, /*subkind=*/std::string{},
            /*label=*/e->path.stem().string(), /*path=*/path});
    }
}

void ModelRegistry::start() {
    if (started_.exchange(true)) return;

    // HASHERS FIRST, THEN DISCOVERY, AND DISCOVERY OFF THE STARTUP PATH.
    //
    // This used to scan every configured directory synchronously, publish, and
    // only then start the hashers — all inside the Dispatcher constructor,
    // which runs ~1000 lines before HttpServer is created. So the daemon did
    // not LISTEN until the whole library had been walked. On maltose's 2.4 TB
    // tree (7,195 LoRAs on a 16M-recordsize dataset with primarycache=metadata,
    // where reading one file header pulls a full 16 MiB record off raidz2) that
    // was 15+ minutes of a burrow that was up, healthy, and completely
    // invisible to the bot. The old comment here claimed "stats are cheap, no
    // I/O reads on file bodies yet"; that is false the moment an fpcache misses.
    //
    // Three properties now hold:
    //   1. DISCOVERY, SCAN AND HASH OVERLAP. The hashers are running before the
    //      first directory is walked, so each entry starts hashing the moment
    //      it is queued instead of waiting for the last directory to finish.
    //   2. CHECKPOINTS FIRST, LORAS LAST. A LoRA is useless without the
    //      checkpoint it applies to, and the LoRA set is the overwhelming bulk
    //      of the tree (1.4 TB of the 2.4 TB here). Walking it first delayed
    //      every generate on the burrow behind files no job could use yet.
    //   3. SERVE THE INSTANT A MODEL IS READY. Each tier publishes its
    //      ModelDiscovered events as soon as that tier is walked, rather than
    //      one batch at the very end, so a checkpoint that is already cached
    //      is advertised while the LoRA walk is still running.
    for (int i = 0; i < std::max(1, cfg_.hasher_threads); ++i) {
        hashers_.emplace_back(&ModelRegistry::hasher_loop, this);
    }

    scan_thread_ = std::thread([this] {
        // Completion on EVERY exit path, including one taken by a throw.
        //
        // An earlier version stored the flag at the bottom of the body and
        // claimed that covered everything. It did not: only the per-directory
        // scan_directory calls were guarded, while publish_new() and the final
        // tally allocate and take locks outside any net. A bad_alloc from one
        // of those under host pressure -- routine on these boxes while walking
        // a 35,640-file library -- would escape the thread entry function and
        // terminate the daemon, or, if swallowed higher up, leave the flag
        // false for the life of the process so every lookup miss bounced as
        // capacity forever. A destructor cannot be skipped, so the guarantee
        // lives in one.
        struct DoneGuard {
            std::atomic<bool>& flag;
            ~DoneGuard() { flag.store(true, std::memory_order_release); }
        } done_guard{discovery_done_};

        const auto t0 = std::chrono::steady_clock::now();

        // Publish what a tier discovered, immediately after walking it.
        // Snapshot under the shared lock and publish outside it: a subscriber
        // that calls back into the registry would otherwise self-deadlock.
        std::unordered_set<std::string> published;
        const auto publish_new = [&] {
            std::vector<std::pair<std::string, std::string>> fresh;   // path, label
            {
                std::shared_lock lock(mu_);
                for (const auto& [path, e] : by_path_) {
                    if (published.count(path)) continue;
                    fresh.emplace_back(path, e->path.stem().string());
                }
            }
            for (auto& [path, label] : fresh) published.insert(path);
            if (EventBus* bus = bus_.load(std::memory_order_acquire)) {
                for (auto& [path, label] : fresh) {
                    bus->publish(ModelDiscovered{
                        /*family=*/std::string{}, /*subkind=*/std::string{},
                        /*label=*/label, /*path=*/path});
                }
            }
        };

        // EXCEPTION NET, same argument as hasher_loop's.
        //
        // The walk crosses live, mutable, multi-terabyte storage: a directory
        // can be renamed or chmod'd out from under the iterator by an rsync or
        // an operator mid-walk, and std::filesystem then throws. An exception
        // escaping a thread entry function is std::terminate. That was
        // survivable while this ran in the constructor -- it killed a daemon
        // that was not yet serving, and systemd restarted it. Now it runs
        // ALONGSIDE live GPU work, so one flaky directory anywhere in the tree
        // would take down every in-flight job on the box. One poisonous
        // directory must cost us that directory, never the process.
        const auto walk = [this](const std::filesystem::path& d, ModelKind k) {
            if (stopping_.load(std::memory_order_acquire)) return;
            try {
                scan_directory(d, k);
            } catch (const std::exception& ex) {
                spdlog::error("registry: scan of {} aborted: {} — models under it "
                              "will be MISSING from the catalog until rescanned",
                              d.string(), ex.what());
            } catch (...) {
                spdlog::error("registry: scan of {} aborted on a non-std exception", d.string());
            }
        };

        // Outer net around the tiers themselves, not just each directory.
        // publish_new() and the closing tally allocate and take locks; a throw
        // from either is still a throw out of a thread entry function, which
        // is std::terminate with live GPU work on the box.
        try {
        // TIER 1 — checkpoints. What a generate actually needs.
        for (const auto& d : cfg_.checkpoint_dirs) walk(d, ModelKind::SDXLCheckpoint);
        publish_new();
        const auto t_ckpt = std::chrono::steady_clock::now();
        spdlog::info("registry: checkpoints walked in {} ms — serving can begin",
                     std::chrono::duration_cast<std::chrono::milliseconds>(t_ckpt - t0).count());

        // TIER 2 — the other families' own checkpoints. Same argument.
        for (const auto& d : cfg_.zimage_dirs) walk(d, ModelKind::Unknown);
        for (const auto& d : cfg_.flux2_dirs)  walk(d, ModelKind::Unknown);
        for (const auto& d : cfg_.anima_dirs)  walk(d, ModelKind::Unknown);
        for (const auto& d : cfg_.ltx_dirs)    walk(d, ModelKind::Unknown);
        for (const auto& d : cfg_.h3_dirs)     walk(d, ModelKind::Unknown);
        publish_new();

        // TIER 3 — LoRAs, ALWAYS LAST. The bulk of the tree, and unusable
        // without a checkpoint, so nothing is gained by finding them early.
        for (const auto& d : cfg_.lora_dirs) walk(d, ModelKind::LoRA);
        publish_new();

        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t0).count();
        std::size_t total = 0, ready = 0;
        {
            std::shared_lock lock(mu_);
            total = by_path_.size();
            for (const auto& [_, e] : by_path_) if (e->status == HashStatus::Ready) ++ready;
        }
        spdlog::info("registry: discovered {} files in {} ms ({} cached, {} to hash)",
                     total, ms, ready, total - ready);

        } catch (const std::exception& ex) {
            // Deliberately does not say "the walk failed": this net also
            // covers publish_new(), so a throw from a ModelDiscovered
            // SUBSCRIBER lands here too, and blaming the scan would send the
            // next person reading this line to the wrong subsystem.
            spdlog::error("registry: discovery aborted in the walk or an event "
                          "subscriber: {} — the catalog may be incomplete until "
                          "a rescan", ex.what());
        } catch (...) {
            spdlog::error("registry: discovery aborted on a non-std exception");
        }
        // The guard above publishes completion on the way out, thrown or not;
        // from here a lookup miss is a REAL miss and the dispatcher goes back
        // to calling names unknown.
    });

    // Filesystem-watch on configured dirs. Live ModelDiscovered /
    // ModelRemoved per EXPECTATIONS.md §4. We watch the directories
    // non-recursively from inotify's perspective; the registry's
    // initial scan already enumerated all subdirs, and the watcher
    // adds them on first IN_CREATE | IN_ISDIR for new subtrees.
    inotify_fd_ = ::inotify_init1(IN_NONBLOCK | IN_CLOEXEC);
    if (inotify_fd_ >= 0) {
        // Seed watches: each configured dir and every dir under it that
        // the initial scan walked.
        std::lock_guard wlk(wd_mu_);
        auto seed = [&](const std::vector<std::filesystem::path>& roots) {
            for (const auto& d : roots) {
                std::error_code ec;
                if (!std::filesystem::is_directory(d, ec)) continue;
                add_watch_locked(d);
                for (auto& sub : std::filesystem::recursive_directory_iterator(
                                     d, ec)) {
                    if (ec) break;
                    if (sub.is_directory(ec)) add_watch_locked(sub.path());
                }
            }
        };
        seed(cfg_.checkpoint_dirs);
        seed(cfg_.lora_dirs);
        seed(cfg_.zimage_dirs);
        seed(cfg_.flux2_dirs);
        seed(cfg_.anima_dirs);
        seed(cfg_.ltx_dirs);
        seed(cfg_.h3_dirs);
        watch_thread_ = std::thread(&ModelRegistry::watch_loop, this);
    } else {
        spdlog::warn("registry: inotify_init1 failed; live model discovery disabled");
    }
    // OUTSIDE the inotify branch on purpose: when inotify is unavailable the
    // periodic sweep is the ONLY way a file added at runtime is ever seen.
    reconcile_thread_ = std::thread(&ModelRegistry::reconcile_loop, this);
}

bool ModelRegistry::add_watch_locked(const std::filesystem::path& dir) {
    // Caller holds wd_mu_.
    const int wd = ::inotify_add_watch(inotify_fd_, dir.c_str(),
        IN_CREATE | IN_DELETE | IN_MOVED_TO | IN_MOVED_FROM |
        IN_CLOSE_WRITE | IN_ONLYDIR | IN_DONT_FOLLOW);
    if (wd < 0) {
        spdlog::debug("registry: inotify_add_watch({}) failed: errno {}",
                      dir.string(), errno);
        return false;
    }
    wd_to_dir_[wd] = dir.string();
    return true;
}

void ModelRegistry::watch_loop() {
    // 4 KB buffer per the inotify man page recommendation (each event
    // up to PATH_MAX + sizeof(inotify_event)).
    constexpr std::size_t kBufBytes = 8192;
    alignas(struct inotify_event) char buf[kBufBytes];
    // Files seen by the watcher but not yet queued for hashing. A transfer
    // (scp/rsync/cp) can fire IN_CREATE / IN_CLOSE_WRITE / IN_MOVED_TO while
    // the file is still being written (batch renames, staged writes), and
    // hashing a partial file fails — and a Failed entry is never retried. So
    // we hold a detected file here and only queue it once its SIZE has been
    // stable for kSettleWindow (i.e. the transfer is actually finished).
    // Touched only from this (watcher) thread, so no lock is needed.
    struct Settle {
        std::uint64_t                          size = 0;
        std::chrono::steady_clock::time_point  last_change{};
        bool                                   announced = false;
    };
    std::unordered_map<std::string, Settle> settling;
    constexpr auto kSettleWindow = std::chrono::milliseconds(2000);

    auto sweep_settled = [&]() {
        const auto now = std::chrono::steady_clock::now();
        for (auto it = settling.begin(); it != settling.end(); ) {
            const std::string path = it->first;
            std::error_code ec;
            if (!std::filesystem::is_regular_file(path, ec)) {
                it = settling.erase(it);            // vanished before it settled
                continue;
            }
            const auto sz = static_cast<std::uint64_t>(
                std::filesystem::file_size(path, ec));
            if (ec) { ++it; continue; }
            if (sz != it->second.size) {            // still growing → reset timer
                it->second.size = sz;
                it->second.last_change = now;
                ++it;
                continue;
            }
            if (now - it->second.last_change < kSettleWindow) { ++it; continue; }

            // Size held steady for the whole window → transfer finished. NOW
            // register + queue it for hashing (the path that used to run
            // inline on the inotify event).
            auto fp = std::filesystem::path(path);
            auto e  = std::make_shared<ModelEntry>();
            e->path       = fp;
            e->name       = fp.stem().string();
            e->size_bytes = sz;
            e->mtime_ns   = file_mtime_ns(fp);
            e->status     = HashStatus::Pending;
            e->kind       = ModelKind::Unknown;
            {
                std::unique_lock lk(mu_);
                if (by_path_.contains(path)) { it = settling.erase(it); continue; }
                by_path_[path] = e;
            }
            if (EventBus* bus = bus_.load(std::memory_order_acquire)) {
                bus->publish(ModelDiscovered{
                    /*family=*/std::string{}, /*subkind=*/std::string{},
                    /*label=*/e->name, /*path=*/path});
            }
            spdlog::info("registry: '{}' settled ({:.1f} MiB) — queued for hashing",
                         e->name, sz / 1048576.0);
            {
                std::lock_guard qlk(q_mu_);
                queue_.push_back(e);
            }
            q_cv_.notify_one();
            note_hash_enqueued();
            it = settling.erase(it);
        }
    };

    // Purge all maps for a path + publish ModelRemoved. Reused by a plain
    // IN_DELETE, an unpaired IN_MOVED_FROM (swept), and the fallback when a
    // paired move turns out not to be an in-place LoRA rename.
    auto do_delete_path = [&](const std::filesystem::path& full) {
        settling.erase(full.string());
        std::shared_ptr<ModelEntry> e;
        {
            std::unique_lock lk(mu_);
            auto it = by_path_.find(full.string());
            if (it == by_path_.end()) return;
            e = it->second;
            by_path_.erase(it);
            // IDENTITY-CHECKED erases: two files can share a name or a hash
            // (a copy, a rename mid-scan), and dropping the index row for a
            // different, still-live entry un-indexed a model that was there.
            if (e->kind == ModelKind::LoRA) erase_index_if(lora_by_lname_, to_lower(e->name), e);
            else                            erase_index_if(ckpt_by_lname_, to_lower(e->name), e);
            if (!e->sha256.empty())      erase_index_if(by_sha256_, e->sha256, e);
            if (!e->sha256_data.empty()) erase_index_if(by_sha256_data_, e->sha256_data, e);
        }
        if (EventBus* bus = bus_.load(std::memory_order_acquire))
            bus->publish(ModelRemoved{std::string{}, std::string{}, e->name});
        spdlog::info("registry: live removal '{}' ({})", e->name, full.string());
        // A removal never enters the hash queue, so it would not otherwise reach
        // the drain point that refreshes the per-GPU model gates — a deleted
        // model would stay in an expanded allow_models set until restart.
        fire_inventory_settled();
    };

    // Start (or refresh) settle-tracking for a newly-appeared .safetensors.
    // Reused by IN_CREATE / IN_CLOSE_WRITE and an unpaired IN_MOVED_TO.
    auto do_track_create = [&](const std::filesystem::path& full) {
        std::error_code ec;
        if (!std::filesystem::is_regular_file(full, ec)) return;
        {
            std::unique_lock lk(mu_);
            auto kit = by_path_.find(full.string());
            if (kit != by_path_.end()) {
                // Already tracked. Re-track if the hash FAILED, or if the FILE
                // ITSELF CHANGED under a path we already know.
                //
                // The size/mtime test is the second half. A model overwritten
                // in place -- `mv new.safetensors over/an/existing/name`, or a
                // re-download to the same path -- kept the entry from the file
                // that used to be there, so the registry served the OLD
                // sha256, the old kind and the old architecture for the new
                // bytes, permanently. It also left the moved-onto path
                // unadvertised in the one case where a relocation superseded
                // an existing entry. Nothing re-reads a path once it is
                // Ready, so nothing would ever have noticed.
                std::error_code sec, mec;
                const auto cur_sz = std::filesystem::file_size(full, sec);
                const auto cur_mt = file_mtime_ns(full);
                const bool changed =
                    !sec && (static_cast<std::uint64_t>(cur_sz) != kit->second->size_bytes ||
                             (cur_mt != 0 && cur_mt != kit->second->mtime_ns));
                if (kit->second->status != HashStatus::Failed && !changed) return;
                if (changed && kit->second->status != HashStatus::Failed)
                    spdlog::info("registry: '{}' was REPLACED on disk ({} -> {} bytes) "
                                 "— re-hashing rather than serving the old identity",
                                 kit->second->name, kit->second->size_bytes,
                                 static_cast<std::uint64_t>(cur_sz));
                if (!kit->second->sha256.empty())
                    erase_index_if(by_sha256_, kit->second->sha256, kit->second);
                if (!kit->second->sha256_data.empty())
                    erase_index_if(by_sha256_data_, kit->second->sha256_data, kit->second);
                if (kit->second->kind == ModelKind::LoRA)
                    erase_index_if(lora_by_lname_, to_lower(kit->second->name), kit->second);
                else
                    erase_index_if(ckpt_by_lname_, to_lower(kit->second->name), kit->second);
                by_path_.erase(kit);
                spdlog::info("registry: '{}' changed after a failed hash — "
                             "will retry once it settles", full.stem().string());
            }
        }
        const auto sz = static_cast<std::uint64_t>(
            std::filesystem::file_size(full, ec));
        if (ec) return;
        auto& st = settling[full.string()];
        if (st.size != sz) {
            st.size = sz;
            st.last_change = std::chrono::steady_clock::now();
        }
        if (!st.announced) {
            st.announced = true;
            spdlog::info("registry: detected '{}' — waiting for transfer "
                         "to settle before hashing", full.stem().string());
        }
    };

    // Paired-rename tracking. `mv a b` fires IN_MOVED_FROM(a) + IN_MOVED_TO(b)
    // sharing one cookie. We park the FROM here and pair it with the TO so a
    // rename re-keys in place (no re-hash, no remove+add) instead of looking
    // like a delete+create. An unpaired FROM held past the window is a real
    // move-out → delete.
    struct PendingMove {
        std::filesystem::path old_path;
        std::chrono::steady_clock::time_point ts;
    };
    std::unordered_map<std::uint32_t, PendingMove> pending_moves;
    constexpr auto kMovePairWindow = std::chrono::milliseconds(200);

    auto sweep_pending_moves = [&]() {
        const auto now = std::chrono::steady_clock::now();
        for (auto it = pending_moves.begin(); it != pending_moves.end(); ) {
            if (now - it->second.ts < kMovePairWindow) { ++it; continue; }
            do_delete_path(it->second.old_path);
            it = pending_moves.erase(it);
        }
    };

    while (!stopping_.load(std::memory_order_acquire)) {
        // Poll with a 200 ms timeout so the destructor can join us promptly,
        // and so settling files are re-checked even when no events arrive.
        struct timespec ts{0, 200 * 1000 * 1000};
        fd_set rfds;
        FD_ZERO(&rfds);
        FD_SET(inotify_fd_, &rfds);
        int r = ::pselect(inotify_fd_ + 1, &rfds, nullptr, nullptr,
                          &ts, nullptr);
        if (r < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (r == 0) { sweep_settled(); sweep_pending_moves(); continue; }
        ssize_t n = ::read(inotify_fd_, buf, sizeof(buf));
        if (n <= 0) { sweep_settled(); sweep_pending_moves(); continue; }
        char* p = buf;
        while (p < buf + n) {
            auto* ev = reinterpret_cast<struct inotify_event*>(p);
            p += sizeof(struct inotify_event) + ev->len;

            // THE KERNEL TELLING US IT DROPPED EVENTS.
            //
            // IN_Q_OVERFLOW carries wd = -1 and no name, so it fell into the
            // len == 0 discard below and was thrown away silently -- the one
            // notice the kernel gives that the watch is now lying about the
            // tree. A bulk copy overruns max_queued_events (16,384 by
            // default) easily, and everything past that point is simply not
            // reported. Rescan; it is the only way back to the truth.
            if (ev->mask & IN_Q_OVERFLOW) {
                spdlog::warn("registry: inotify queue OVERFLOWED — events were "
                             "dropped by the kernel, reconciling against disk");
                request_reconcile();
                continue;
            }
            if (ev->len == 0) continue;
            std::string parent;
            {
                std::lock_guard wlk(wd_mu_);
                auto it = wd_to_dir_.find(ev->wd);
                if (it == wd_to_dir_.end()) continue;
                parent = it->second;
            }
            std::filesystem::path full = std::filesystem::path(parent) / ev->name;
            const bool is_dir = (ev->mask & IN_ISDIR) != 0;

            // Directory appeared (created or moved in) → watch it too.
            if (is_dir && (ev->mask & (IN_CREATE | IN_MOVED_TO | IN_CLOSE_WRITE))) {
                { std::lock_guard wlk(wd_mu_); add_watch_locked(full); }
                // Then SCAN it. A watch only reports what happens after it is
                // installed, and a directory moved in whole (mv, or an rsync
                // staging into a temp name) already contains its files by the
                // time this event arrives -- every one of them predates the
                // watch and would never be reported. Even a plain mkdir has a
                // race between creation and the add_watch above.
                //
                // The kind comes from WHICH configured root contains it: a new
                // directory under loras/ holds LoRAs, and passing Unknown would
                // leave every file in it out of lora_by_lname_, so it would be
                // in the registry but not selectable by name -- a subtler
                // version of the same invisibility.
                request_reconcile();
                continue;
            }
            if (!is_dir && full.extension() != ".safetensors") continue;

            // --- Paired-rename handling. MOVED_FROM/MOVED_TO carry a shared
            //     cookie; everything else routes to plain create/delete. ---
            if (ev->mask & IN_MOVED_FROM) {
                // Park it — do NOT purge maps yet. The paired MOVED_TO (or the
                // sweep, if unpaired) decides rename-vs-delete.
                pending_moves[ev->cookie] =
                    PendingMove{full, std::chrono::steady_clock::now()};
                continue;
            }
            if (ev->mask & IN_MOVED_TO) {
                auto pit = pending_moves.find(ev->cookie);
                if (pit != pending_moves.end()) {
                    const std::filesystem::path old_path = pit->second.old_path;
                    pending_moves.erase(pit);

                    // BY PATH FIRST. Both full paths are in hand from the two
                    // events, so the move can be applied exactly as it
                    // happened -- including a move to another DIRECTORY,
                    // which the stem-based path below cannot express at all
                    // and which used to leave the entry pointing at a file
                    // that no longer exists.
                    if (relocate_path(old_path, full)) {
                        settling.erase(full.string());
                        continue;
                    }

                    // Same-cookie pair → a rename. Try an in-place re-key (LoRAs
                    // only, must be Ready); the new file is already on disk.
                    // rename_lora_by_stem publishes ModelRenamed itself on Ok.
                    RenameResult rr = rename_lora_by_stem(
                        old_path.stem().string(), full.stem().string(),
                        /*do_disk_rename=*/false);
                    if (rr == RenameResult::Ok) {
                        settling.erase(full.string());   // the rename wins
                        continue;
                    }
                    // Not an in-place LoRA rename (checkpoint, not-yet-hashed,
                    // cross-dir, collision): fall back to delete-old + create-new.
                    do_delete_path(old_path);
                    do_track_create(full);
                    continue;
                }
                // Unpaired move-in (from an unwatched dir) → a genuinely new file.
                do_track_create(full);
                continue;
            }

            // Plain create (created / closed-after-write) and plain delete.
            if (ev->mask & (IN_CREATE | IN_CLOSE_WRITE))
                do_track_create(full);
            if (ev->mask & IN_DELETE)
                do_delete_path(full);
        }
    }
}

void ModelRegistry::request_reconcile() {
    { std::lock_guard<std::mutex> lk(reconcile_mu_); reconcile_requested_ = true; }
    reconcile_cv_.notify_one();
}

void ModelRegistry::reconcile_loop() {
    const auto every = std::chrono::minutes(std::max(0, cfg_.reconcile_minutes));
    for (;;) {
        bool on_request = false;
        {
            std::unique_lock<std::mutex> lk(reconcile_mu_);
            // With the timer disabled this still waits on the condvar, so an
            // overflow can request a sweep even when the periodic one is off.
            const auto pred = [this] { return reconcile_requested_ || stopping_.load(
                                           std::memory_order_acquire); };
            if (every.count() == 0) reconcile_cv_.wait(lk, pred);
            else                    reconcile_cv_.wait_for(lk, every, pred);
            if (stopping_.load(std::memory_order_acquire)) return;
            on_request = reconcile_requested_;
            reconcile_requested_ = false;
        }
        // Never race the boot walk over the same files: it is already reading
        // the whole tree, and only_new would turn every one of our findings
        // into a no-op anyway. Pure wasted I/O on a box mid-scan.
        if (!discovery_done_.load(std::memory_order_acquire)) continue;
        if (stopping_.load(std::memory_order_acquire)) return;
        reconcile(on_request ? "requested" : "periodic");
    }
}

// THE SAFETY NET UNDER INOTIFY.
//
// inotify is not a guarantee, and treating it as one cost us 1,318 LoRAs on
// maltose (2026-09-06): 35,796 files on disk, 34,478 advertised, 1,289 of the
// missing ones in a single directory. The kernel queue is bounded
// (max_queued_events, 16,384 by default) and a bulk copy of 35k files
// overruns it; every event past the limit is DROPPED and the only notice is a
// single IN_Q_OVERFLOW, which this daemon discarded because it carries no
// name. Files that exist on disk were then invisible for the life of the
// process, and a job asking for one got "unknown lora".
//
// There is no way to make inotify lossless, so the fix is not to depend on it
// being lossless: walk the tree and register whatever is missing. Runs on
// overflow, when a new directory appears, and on a timer.
std::size_t ModelRegistry::reconcile(const char* why) {
    const auto t0 = std::chrono::steady_clock::now();
    std::size_t before = 0;
    { std::shared_lock lock(mu_); before = by_path_.size(); }

    const auto sweep = [this](const std::vector<std::filesystem::path>& dirs, ModelKind k) {
        for (const auto& d : dirs) {
            if (stopping_.load(std::memory_order_acquire)) return;
            try {
                scan_directory(d, k, /*only_new=*/true);
            } catch (const std::exception& ex) {
                spdlog::error("registry: reconcile of {} aborted: {}", d.string(), ex.what());
            } catch (...) {
                spdlog::error("registry: reconcile of {} aborted on a non-std exception",
                              d.string());
            }
        }
    };
    sweep(cfg_.checkpoint_dirs, ModelKind::SDXLCheckpoint);
    sweep(cfg_.zimage_dirs, ModelKind::Unknown);
    sweep(cfg_.flux2_dirs,  ModelKind::Unknown);
    sweep(cfg_.anima_dirs,  ModelKind::Unknown);
    sweep(cfg_.ltx_dirs,    ModelKind::Unknown);
    sweep(cfg_.h3_dirs,     ModelKind::Unknown);
    sweep(cfg_.lora_dirs,   ModelKind::LoRA);

    std::size_t after = 0;
    { std::shared_lock lock(mu_); after = by_path_.size(); }
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t0).count();
    const std::size_t found = after > before ? after - before : 0;

    if (found) {
        // WARN, not info: every file here is one inotify lost, and it was
        // missing from the catalog until this moment. A burrow silently short
        // of the models it is supposed to have is exactly the failure this
        // exists to surface, so it must be greppable and must not read as
        // routine bookkeeping.
        spdlog::warn("registry: reconcile ({}) RECOVERED {} file(s) inotify missed "
                     "— now {} known, swept in {} ms", why, found, after, ms);
    } else {
        spdlog::info("registry: reconcile ({}) — {} known, nothing missing, {} ms",
                     why, after, ms);
    }
    return found;
}

void ModelRegistry::scan_directory(const std::filesystem::path& dir, ModelKind hint,
                                   bool only_new) {
    std::error_code ec;
    if (!std::filesystem::is_directory(dir, ec)) {
        // CONFIGURATION ERROR, not a passing note: every model that directory
        // was meant to provide is simply absent from the catalog, so jobs
        // naming one fail later with "model not found" — or, for a family whose
        // dir key is unset and falls back to a path that does not exist, die
        // deeper still at open(). Named as such so it is greppable.
        spdlog::error("registry: configured model directory does not exist, "
                      "SKIPPING it — every model under it will be missing from "
                      "the catalog: {}", dir.string());
        return;
    }

    // Explicit iteration with the NON-THROWING increment. A range-for over a
    // recursive_directory_iterator desugars to ++__begin, and that overload
    // throws -- passing an error_code to the CONSTRUCTOR only covers opening
    // the top directory, not the descent. Every subsequent step across live
    // storage (a subdirectory renamed by an rsync, a permission fixup, a
    // stalled mount) would throw from a background thread, which is
    // std::terminate. The increment(ec) form reports instead, so one bad
    // subtree costs that subtree and the walk carries on.
    std::filesystem::recursive_directory_iterator it(dir, ec), end;
    if (ec) {
        spdlog::error("registry: cannot walk {}: {}", dir.string(), ec.message());
        return;
    }
    for (; it != end; it.increment(ec)) {
        if (ec) {                                 // ITERATOR error only
            spdlog::error("registry: walk of {} stopped early: {} — models past "
                          "this point are MISSING from the catalog",
                          dir.string(), ec.message());
            break;
        }
        // Shutdown must not wait for a 35,640-file tier to finish. The
        // destructor joins this thread, so without a cancellation point a
        // restart issued mid-walk blocks for the whole remaining walk --
        // forever, if the storage is stalled in a stat().
        if (stopping_.load(std::memory_order_acquire)) return;
        const auto& de = *it;
        std::error_code fec;                      // per-file stat ec: MUST NOT pollute the loop-top
        if (!de.is_regular_file(fec)) continue;   // break, or one unreadable file silently truncates
                                                  // the entire model walk (every later file skipped).
        if (de.path().extension() != ".safetensors") continue;

        if (only_new) {
            // Leave anything already known exactly as it is. Cheap enough to
            // run over 35,796 files -- one hash-map probe per path, no stat
            // and no fpcache read, so a sweep that finds nothing costs the
            // directory walk and nothing else.
            //
            // A FAILED entry is the exception: it is retried. Hashing can fail
            // because the file really is corrupt, or because it was caught
            // mid-copy, and a sweep that skipped Failed would make the second
            // case permanent -- the entry sits in by_path_ forever, so nothing
            // ever looks at the file again.
            {
                std::shared_lock lock(mu_);
                auto it2 = by_path_.find(de.path().string());
                if (it2 != by_path_.end() && it2->second->status != HashStatus::Failed)
                    continue;
            }

            // SETTLE GATE. The inotify path holds a newly-seen file until its
            // size has been stable for 2 s, because hashing a file that is
            // still being written produces a hash of a PARTIAL file -- and
            // that entry then goes Ready and is never revisited, so the wrong
            // content hash is served for the life of the process. The sweep
            // reached the same files by a different road and had no such
            // guard; worse, the overflow trigger fires DURING a bulk copy, so
            // it is the path most likely to meet a half-written file.
            //
            // mtime age is the test: a file being written has its mtime
            // bumped continuously, so it stays inside the window for as long
            // as the copy runs and only ages out once the writer stops. A
            // file skipped here is not lost -- the next sweep takes it.
            const auto mt = static_cast<std::uint64_t>(
                std::max<std::int64_t>(0, file_mtime_ns(de.path())));
            const auto now_ns = static_cast<std::uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::system_clock::now().time_since_epoch()).count());
            constexpr std::uint64_t kSettleNs = 5ull * 1000 * 1000 * 1000;
            if (mt != 0 && now_ns > mt && now_ns - mt < kSettleNs) {
                spdlog::debug("registry: '{}' modified {:.1f}s ago — still settling, "
                              "leaving it for the next sweep",
                              de.path().string(), (now_ns - mt) / 1e9);
                continue;
            }
        }

        // ONE LINE PER FILE, NEVER AGGREGATED.
        //
        // The walk itself was completely dark: maltose spent 970 SECONDS here
        // across 6,066 files and emitted a single summary at the end, so there
        // was no way to see which files or which directory cost the time. On a
        // 16M-recordsize dataset with primarycache=metadata every stat and
        // every .fpcache read pulls a full record off the pool, which is how
        // ~200 MiB of useful data cost 300 GiB of block reads. A per-file line
        // is the only thing that makes that attributable.
        const auto t_file0 = std::chrono::steady_clock::now();

        // Per-subdirectory fpcache: each containing directory gets its own
        // .fpcache file so categories stay independent at 200k+ entries.
        auto* cache = cache_for_dir(de.path().parent_path());

        auto e = std::make_shared<ModelEntry>();
        e->path = de.path();
        e->name = de.path().stem().string();
        e->size_bytes = std::filesystem::file_size(de.path(), fec);
        if (fec) continue;   // vanished / unstat-able mid-scan: skip, don't record size (uintmax_t)-1
        e->mtime_ns = file_mtime_ns(de.path());
        e->kind = hint;  // refined after header inspection

        // Check fpcache for a still-valid entry. Schema v2 requires both
        // the full-file sha256 AND the data-section sha256 to be cached so
        // we don't have to re-read every LoRA after a schema bump.
        bool cached_ready = false;
        if (cache) {
            const std::string fname = de.path().filename().string();
            auto row = cache->get(fname);
            const bool size_mtime_match =
                row && row->size == e->size_bytes && row->mtime_ns == e->mtime_ns;
            auto vit = row ? row->extras.find("v") : decltype(row->extras.find("v")){};
            const bool schema_ok = row && vit != row->extras.end() && vit->second == "2";
            if (size_mtime_match && schema_ok && !row->sha256.empty()) {
                // Hash is content-derived and the content is unchanged (size+mtime match), so the
                // cached hash is ALWAYS reusable -- never re-hash here.
                e->sha256 = row->sha256;
                auto sd = row->extras.find("sha256_data");
                if (sd != row->extras.end()) e->sha256_data = sd->second;
                auto md = row->extras.find("metadata");    if (md != row->extras.end()) e->metadata_json = md->second;

                // Classification (kind + lora_arch), on the other hand, is only reused if it was
                // produced by the CURRENT classifier. A stale "cv" means the classify() logic has
                // changed since this entry was cached; leave cached_ready false so the entry falls
                // through to process_entry, which -- seeing e->sha256 already set -- re-reads just
                // the header and re-classifies WITHOUT re-hashing the file.
                auto cvit = row->extras.find("cv");
                const bool classifier_current =
                    (cvit != row->extras.end() && cvit->second == kClassifierVersion);

                if (classifier_current) {
                    auto vp = row->extras.find("v_pred");      if (vp != row->extras.end()) e->sdxl_v_pred = (vp->second == "1");
                    auto zt = row->extras.find("ztsnr");       if (zt != row->extras.end()) e->sdxl_ztsnr  = (zt->second == "1");
                    auto la = row->extras.find("lora_arch");   if (la != row->extras.end()) e->lora_arch = la->second;
                    auto kk = row->extras.find("kind");
                    if (kk != row->extras.end()) {
                        if      (kk->second == "sdxl")  e->kind = ModelKind::SDXLCheckpoint;
                        else if (kk->second == "sd15")  e->kind = ModelKind::SD15Checkpoint;
                        else if (kk->second == "lora")  e->kind = ModelKind::LoRA;
                        else if (kk->second == "zi_dit") e->kind = ModelKind::ZImageDiT;
                        else if (kk->second == "zi_vae") e->kind = ModelKind::ZImageVAE;
                        else if (kk->second == "zi_te")  e->kind = ModelKind::ZImageTextEncoder;
                        else if (kk->second == "f2_dit") e->kind = ModelKind::Flux2DiT;
                        else if (kk->second == "f2_vae") e->kind = ModelKind::Flux2VAE;
                        else if (kk->second == "f2_te")  e->kind = ModelKind::Flux2TextEncoder;
                        else if (kk->second == "an_dit") e->kind = ModelKind::AnimaDiT;
                        else if (kk->second == "an_vae") e->kind = ModelKind::AnimaVAE;
                        else if (kk->second == "an_te")  e->kind = ModelKind::AnimaTextEncoder;
                        else if (kk->second == "lt_dit") e->kind = ModelKind::LtxDiT;
                        else if (kk->second == "lt_tae") e->kind = ModelKind::LtxTAE;
                        else if (kk->second == "lt_te")  e->kind = ModelKind::LtxTextEncoder;
                        else if (kk->second == "lt_proj") e->kind = ModelKind::LtxTextProjection;
                        else if (kk->second == "h3_dit")  e->kind = ModelKind::H3DiT;
                        else if (kk->second == "h3_te")   e->kind = ModelKind::H3TextEncoder;
                        else if (kk->second == "h3_vvae") e->kind = ModelKind::H3VideoVAE;
                        else if (kk->second == "h3_avae") e->kind = ModelKind::H3AudioVAE;
                        // "wn_dit" / "wn_vae" / "wn_te" are intentionally absent.
                        // A tree hashed before the Wan removal still carries them
                        // in its extras cache; leaving the mapping in would
                        // resurrect the kind from a stale cache entry on the one
                        // path that skips re-classification. Unmapped, the entry
                        // falls through to the header classifier, which now
                        // returns Unknown for exactly these files.
                    }
                    e->status = HashStatus::Ready;
                    cached_ready = true;
                }
                // else: e->sha256 is set (re-hash skipped) but cached_ready stays false → the entry
                // is queued for process_entry, which re-classifies from the header only.
            }
        }

        {
            const double file_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_file0).count();
            spdlog::info("[scan] {} {:.2f} MiB in {:.1f} ms ({})",
                         de.path().string(),
                         e->size_bytes / (1024.0 * 1024.0), file_ms,
                         cached_ready ? "fpcache hit" : "queued for hash");
        }

        // Register in maps.
        {
            std::unique_lock lock(mu_);
            const std::string lname = to_lower(e->name);
            by_path_[de.path().string()] = e;
            // A cache-restored Ready entry never passes through process_entry,
            // which is where the hash maps were filled -- so after a warm
            // restart find_by_hash() missed every model. Fill them here too.
            if (cached_ready) {
                if (!e->sha256.empty())      by_sha256_[e->sha256] = e;
                if (!e->sha256_data.empty()) by_sha256_data_[e->sha256_data] = e;
            }
            if (e->kind == ModelKind::LoRA) {
                lora_by_lname_[lname] = e;
            } else if (e->kind == ModelKind::SDXLCheckpoint ||
                       e->kind == ModelKind::SD15Checkpoint ||
                       e->kind == ModelKind::ZImageDiT ||
                       e->kind == ModelKind::Flux2DiT ||
                       e->kind == ModelKind::AnimaDiT ||
                       e->kind == ModelKind::LtxDiT ||
                       e->kind == ModelKind::H3DiT) {
                // The DiT is the user-visible "checkpoint" for Z-Image / Flux2 /
                // Anima / LTX / H3; VAE/text_encoder are auto-discovered separately.
                ckpt_by_lname_[lname] = e;
            }
            // Unknown / ZImageVAE / ZImageTextEncoder kinds wait for the hasher
            // to classify; they go into by_path_ but aren't user-selectable by
            // short-name. The pipeline pulls them via first_zimage_vae() etc.
        }

        if (!cached_ready) {
            {
                std::lock_guard ql(q_mu_);
                queue_.push_back(e);
            }
            q_cv_.notify_one();
            note_hash_enqueued();
        }
    }
}

void ModelRegistry::hasher_loop() {
    while (true) {
        std::shared_ptr<ModelEntry> e;
        {
            std::unique_lock lock(q_mu_);
            q_cv_.wait(lock, [&]{ return stopping_ || !queue_.empty(); });
            if (stopping_ && queue_.empty()) return;
            e = std::move(queue_.front());
            queue_.pop_front();
        }
        // EXCEPTION NET. hasher_loop is a raw std::thread entry point, so any
        // escaping exception goes straight to std::terminate and kills the
        // ENTIRE daemon along with every in-flight GPU job — observed for real
        // when a .safetensors with a non-UTF-8 filename appeared in the loras
        // dir and FpCache's json dump threw type_error.316. The individual
        // throw sites get fixed as they are found, but a file dropped into a
        // watched directory is untrusted input arriving on a background
        // thread: one poisonous file must cost us that file, never the
        // process. Swallow, log, and keep draining the queue.
        const std::string ename = e ? e->name : std::string("<null>");
        try {
            process_entry(std::move(e));
        } catch (const std::exception& ex) {
            spdlog::error("model-registry: hashing '{}' threw ({}) — skipping "
                          "this file; the catalog continues", ename, ex.what());
        } catch (...) {
            spdlog::error("model-registry: hashing '{}' threw a non-standard "
                          "exception — skipping this file", ename);
        }
        // Count the file as done (whether it hashed cleanly or failed — either
        // way it left the queue) and tick the progress reporter.
        hash_done_.fetch_add(1, std::memory_order_relaxed);
        report_hash_progress();
    }
}

void ModelRegistry::note_hash_enqueued() {
    const std::uint64_t total = hash_total_.fetch_add(1, std::memory_order_relaxed) + 1;
    const std::uint64_t done  = hash_done_.load(std::memory_order_relaxed);
    // A backlog bigger than a handful of files → bulk run; quiet the per-file
    // lines so the periodic progress line is the only info-level output.
    if (total - done > kBulkThreshold)
        hash_bulk_mode_.store(true, std::memory_order_relaxed);

    std::lock_guard lk(progress_mu_);
    if (!prog_running_) {
        prog_running_    = true;
        prog_ticked_     = false;
        prog_base_total_ = total - 1;  // everything enqueued before this batch
        prog_base_done_  = done;
        prog_last_done_  = done;
        prog_rate_       = 0.0;
        prog_start_      = prog_last_ = std::chrono::steady_clock::now();
    }
}

void ModelRegistry::report_hash_progress() {
    using namespace std::chrono;
    // Set when this call closes the batch, i.e. the hash queue just drained and
    // the catalog is settled. The callback runs AFTER progress_mu_ is dropped —
    // it re-expands the per-GPU model gates, which takes other locks, and doing
    // that under the progress mutex would invert the lock order against any
    // hasher that ticks progress from inside them.
    bool settled = false;
    {
    std::lock_guard lk(progress_mu_);
    if (!prog_running_) return;  // no batch open (shouldn't happen on completion)

    const auto now = steady_clock::now();
    const std::uint64_t total = hash_total_.load(std::memory_order_relaxed);
    const std::uint64_t done  = hash_done_.load(std::memory_order_relaxed);
    const bool drained = done >= total;

    const double since = duration<double>(now - prog_last_).count();
    if (!drained && since < kProgressIntervalS) return;

    // Smooth the rate over the window since the last line (EMA, recent-weighted)
    // so the ETA doesn't whipsaw as individual files of varying size complete.
    const double dt   = std::max(since, 1e-3);
    const double inst = static_cast<double>(done - prog_last_done_) / dt;  // files/sec
    prog_rate_     = prog_rate_ <= 0.0 ? inst : 0.5 * prog_rate_ + 0.5 * inst;
    prog_last_     = now;
    prog_last_done_ = done;

    // Batch-relative counts.
    const std::uint64_t b_total = total - prog_base_total_;
    const std::uint64_t b_done  = done  - prog_base_done_;

    if (!drained) {
        if (hash_bulk_mode_.load(std::memory_order_relaxed)) {
            const double frac = b_total ? static_cast<double>(b_done) / b_total : 0.0;
            const double eta  = prog_rate_ > 1e-6
                ? static_cast<double>(b_total - b_done) / prog_rate_ : -1.0;
            spdlog::info("registry: hashing {}  {} / {}  ({:.0f}%)  ·  {}  ·  ETA {}",
                         progress_bar(frac), commafy(b_done), commafy(b_total),
                         frac * 100.0, fmt_rate(prog_rate_ * 60.0), human_dur(eta));
            prog_ticked_ = true;
        }
    } else {
        if (prog_ticked_) {  // only summarise runs that actually showed progress
            const double elapsed = duration<double>(now - prog_start_).count();
            const double avg_min = elapsed > 0 ? static_cast<double>(b_done) / elapsed * 60.0 : 0.0;
            spdlog::info("registry: hashing complete  ·  {} file(s) in {}  ·  {} avg",
                         commafy(b_done), human_dur(elapsed), fmt_rate(avg_min));
        }
        prog_running_ = false;
        hash_bulk_mode_.store(false, std::memory_order_relaxed);
        settled = true;
    }
    }   // progress_mu_ released

    if (settled) fire_inventory_settled();
}

void ModelRegistry::set_on_inventory_settled(std::function<void()> cb) {
    std::lock_guard lk(settled_mu_);
    on_inventory_settled_ = std::move(cb);
}

void ModelRegistry::fire_inventory_settled() {
    // settled_mu_ is HELD ACROSS cb(), deliberately.
    //
    // Copying the callback and dropping the lock let set_on_inventory_settled(nullptr)
    // return while a hasher was already running the copy. ~Dispatcher clears the
    // callback for exactly that reason — but members destroy in reverse
    // declaration order, and workers_ is declared after registry_, so workers_
    // is gone before ~ModelRegistry joins the hasher and watcher threads. The
    // callback iterates workers_ and locks each w->gpu_mu, and it first walks
    // the vlm/vaes directories (real IO), so the overlap is wide rather than
    // razor-thin.
    //
    // Holding the lock makes the clear synchronous with any in-flight
    // invocation: set_on_inventory_settled(nullptr) blocks until the callback
    // returns, and afterwards no new one can start. The only cost is that two
    // settle events serialise, which is correct anyway — they re-expand the same
    // gates. progress_mu_ is already released before we get here, so the
    // documented lock ordering is unchanged.
    std::lock_guard lk(settled_mu_);
    const auto& cb = on_inventory_settled_;
    if (!cb) return;
    // Runs on a hasher or the inotify watcher thread. A throw here would escape
    // into that loop and kill the worker for the rest of the process, taking
    // hashing or live model discovery with it.
    try {
        cb();
    } catch (const std::exception& ex) {
        spdlog::error("registry: inventory-settled callback threw ({}) — "
                      "model gates may be stale until the next change", ex.what());
    } catch (...) {
        spdlog::error("registry: inventory-settled callback threw a non-standard "
                      "exception — model gates may be stale until the next change");
    }
}

void ModelRegistry::process_entry(std::shared_ptr<ModelEntry> e) {
    {
        std::unique_lock lock(mu_);
        e->status = HashStatus::Hashing;
    }
    spdlog::debug("registry: hashing '{}' ({:.1f} MiB) {}",
                  e->name, e->size_bytes / 1048576.0, e->path.string());

    // Inspect safetensors header (fast — just reads first N MB at most).
    auto header = read_safetensors_header(e->path);
    if (!header.is_object() || header.empty()) {
        {
            std::unique_lock lock(mu_);
            e->status = HashStatus::Failed;
        }
        ready_cv_.notify_all();
        spdlog::warn("registry: '{}' FAILED — unreadable / invalid safetensors "
                     "header (truncated or still transferring?): {}",
                     e->name, e->path.string());
        return;
    }
    // IS THE FILE ACTUALLY ALL THERE?
    //
    // The header is small and written first, so a file caught mid-copy parses
    // perfectly while most of its tensor data is still missing. Hashing it
    // then yields a valid-looking sha256 of a PARTIAL file, the entry goes
    // Ready, and nothing ever looks at it again -- the wrong content hash is
    // served for the life of the process, and the weights behind it are
    // truncated. The header already says exactly how long the file must be:
    // the largest data_offsets end, plus the 8-byte length prefix and the
    // header itself. Check it rather than trusting the copy finished.
    {
        std::error_code fec;
        const auto actual = std::filesystem::file_size(e->path, fec);
        std::uint64_t need = 0;
        for (auto it = header.begin(); it != header.end(); ++it) {
            if (it.key() == "__metadata__" || !it.value().is_object()) continue;
            const auto& v = it.value();
            if (!v.contains("data_offsets")) continue;
            const auto& d = v["data_offsets"];
            if (!d.is_array() || d.size() != 2 || !d[1].is_number_unsigned()) continue;
            need = std::max(need, d[1].get<std::uint64_t>());
        }
        const std::uint64_t hdr_bytes = header_span_bytes(e->path);
        if (!fec && need && hdr_bytes && actual < hdr_bytes + need) {
            {
                std::unique_lock lock(mu_);
                e->status = HashStatus::Failed;
            }
            ready_cv_.notify_all();
            // Failed, not Ready, and deliberately so: the reconcile sweep
            // retries Failed entries, so a file that was merely mid-copy is
            // picked up again once it stops growing.
            spdlog::warn("registry: '{}' TRUNCATED — {} bytes on disk, header "
                         "declares {} — refusing to hash a partial file (still "
                         "copying?); will retry on the next sweep",
                         e->name, actual, hdr_bytes + need);
            return;
        }
    }

    // audit (HIGH crash, defense-in-depth): classify/__metadata__ inspect un-validated header JSON
    // on a raw hasher thread; an unexpected throw here would std::terminate the daemon. Treat any
    // failure as a FAILED entry (same as an unreadable header above), never a crash.
    try {
        // Dump the kohya `__metadata__` block OUTSIDE the lock (it can be large), then
        // commit the classified fields (kind / lora_arch / sdxl_v_pred / sdxl_ztsnr)
        // AND metadata_json under mu_ — the same lock HTTP readers copy the entry
        // under. Writing them bare (as before) raced every /api/v1/models reader that
        // copied a still-Hashing entry, tearing kind/metadata mid-classify.
        std::string meta_local;
        if (header.contains("__metadata__") && header["__metadata__"].is_object()
            && !header["__metadata__"].empty())
        {
            meta_local = header["__metadata__"].dump();
        }
        {
            std::unique_lock lock(mu_);
            classify(header, *e);   // free function — writes *e only, never touches mu_
            e->metadata_json = std::move(meta_local);
        }
    } catch (const std::exception& ex) {
        {
            std::unique_lock lock(mu_);
            e->status = HashStatus::Failed;
        }
        ready_cv_.notify_all();
        spdlog::warn("registry: '{}' FAILED — header classification threw ({}): {}",
                     e->name, ex.what(), e->path.string());
        return;
    }

    // Hashes. Normally computed in a single read pass:
    //   sha256       full-file (A1111 UI / `cache.json` "sha256")
    //   sha256_data  data-section only (kohya/AddNet/civitai AutoV2)
    // BUT if e->sha256 is already populated, this is a re-classify-only pass (the cache had a valid
    // hash but a stale classifier version): reuse it and DO NOT re-read the whole file. This is what
    // makes a classifier change cost one header read per LoRA instead of a full re-hash.
    std::string sha_full = e->sha256, sha_data = e->sha256_data;
    if (sha_full.empty()) {
        auto hashes = compute_safetensors_hashes(e->path);
        if (!hashes || hashes->sha256_full.empty()) {
            {
                std::unique_lock lock(mu_);
                e->status = HashStatus::Failed;
            }
            ready_cv_.notify_all();
            spdlog::warn("registry: '{}' FAILED — could not compute hash "
                         "(read error / truncated file?): {}",
                         e->name, e->path.string());
            return;
        }
        sha_full = hashes->sha256_full;
        sha_data = hashes->sha256_data;
    }

    // Persist to the file's own subdirectory .fpcache (per-subdir, not
    // top-level — categories stay independent at 200k+ entries).
    if (auto* cache = cache_for_dir(e->path.parent_path())) {
        FpRow r;
        r.file = e->path.filename().string();
        r.size = e->size_bytes;
        r.mtime_ns = e->mtime_ns;
        r.sha256 = sha_full;
        r.extras["v"] = "2";
        r.extras["cv"] = kClassifierVersion;   // classifier version that produced kind/lora_arch below
        if (!sha_data.empty()) {
            r.extras["sha256_data"] = sha_data;
        }
        if      (e->kind == ModelKind::SDXLCheckpoint)    r.extras["kind"] = "sdxl";
        else if (e->kind == ModelKind::SD15Checkpoint)    r.extras["kind"] = "sd15";
        else if (e->kind == ModelKind::LoRA)              r.extras["kind"] = "lora";
        else if (e->kind == ModelKind::ZImageDiT)         r.extras["kind"] = "zi_dit";
        else if (e->kind == ModelKind::ZImageVAE)         r.extras["kind"] = "zi_vae";
        else if (e->kind == ModelKind::ZImageTextEncoder) r.extras["kind"] = "zi_te";
        else if (e->kind == ModelKind::Flux2DiT)          r.extras["kind"] = "f2_dit";
        else if (e->kind == ModelKind::Flux2VAE)          r.extras["kind"] = "f2_vae";
        else if (e->kind == ModelKind::Flux2TextEncoder)  r.extras["kind"] = "f2_te";
        else if (e->kind == ModelKind::AnimaDiT)          r.extras["kind"] = "an_dit";
        else if (e->kind == ModelKind::AnimaVAE)          r.extras["kind"] = "an_vae";
        else if (e->kind == ModelKind::AnimaTextEncoder)  r.extras["kind"] = "an_te";
        else if (e->kind == ModelKind::LtxDiT)            r.extras["kind"] = "lt_dit";
        else if (e->kind == ModelKind::LtxTAE)            r.extras["kind"] = "lt_tae";
        else if (e->kind == ModelKind::LtxTextEncoder)    r.extras["kind"] = "lt_te";
        else if (e->kind == ModelKind::LtxTextProjection) r.extras["kind"] = "lt_proj";
        else if (e->kind == ModelKind::H3DiT)             r.extras["kind"] = "h3_dit";
        else if (e->kind == ModelKind::H3TextEncoder)     r.extras["kind"] = "h3_te";
        else if (e->kind == ModelKind::H3VideoVAE)        r.extras["kind"] = "h3_vvae";
        else if (e->kind == ModelKind::H3AudioVAE)        r.extras["kind"] = "h3_avae";
        if (e->sdxl_v_pred) r.extras["v_pred"] = "1";
        if (e->sdxl_ztsnr)  r.extras["ztsnr"]  = "1";
        if (!e->lora_arch.empty()) r.extras["lora_arch"] = e->lora_arch;
        if (!e->metadata_json.empty()) r.extras["metadata"] = e->metadata_json;
        cache->put(r);
    }

    // Promote into kind-specific maps now that we know the type.
    bool still_live = true;
    {
        std::unique_lock lock(mu_);
        // LIVENESS RE-CHECK. The watcher can delete or rename this file while its
        // hash is in flight: do_delete_path erases by_path_ and the name maps but
        // cannot touch an entry already handed to a hasher, and the hasher's fd
        // survives the rename so the hash completes normally. Promoting
        // unconditionally then RESURRECTED the entry — Ready, back in
        // ckpt_by_lname_, advertised by list_checkpoints_of_kind and resolved by
        // find_checkpoint to a path that no longer exists, failing at open. And
        // because do_delete_path early-returns when by_path_ lacks the path, the
        // ghost could never be cleared afterwards.
        //
        // Identity is compared by POINTER: a re-created file at the same path is a
        // different ModelEntry, and that one's own hash should win.
        auto live = by_path_.find(e->path.string());
        if (live == by_path_.end() || live->second != e) {
            still_live = false;
        }
    }
    if (!still_live) {
        spdlog::info("registry: '{}' was removed or renamed while hashing — "
                     "discarding the result rather than re-adding it", e->name);
        ready_cv_.notify_all();   // unblock find/wait-for-model rather than hang it
        return;
    }
    {
        std::unique_lock lock(mu_);
        e->sha256 = sha_full;
        e->sha256_data = sha_data;
        e->status = HashStatus::Ready;
        const std::string lname = to_lower(e->name);
        // audit (LOW): a file scan-added to one name map under a DIRECTORY hint (ckpt dir ->
        // ckpt_by_lname_, lora dir -> lora_by_lname_) may be RE-classified here by content. Erase the
        // stale cross-map entry so e.g. a LoRA dropped in a checkpoint dir is not still listed by
        // checkpoint_names() (which filters by status, not kind).
        if (e->kind == ModelKind::SDXLCheckpoint ||
            e->kind == ModelKind::SD15Checkpoint ||
            e->kind == ModelKind::ZImageDiT ||
            e->kind == ModelKind::Flux2DiT ||
            e->kind == ModelKind::AnimaDiT ||
            e->kind == ModelKind::LtxDiT ||
            e->kind == ModelKind::H3DiT) {
            ckpt_by_lname_[lname] = e;
            erase_same_path(lora_by_lname_, lname, e);
        } else if (e->kind == ModelKind::LoRA) {
            lora_by_lname_[lname] = e;
            erase_same_path(ckpt_by_lname_, lname, e);
        } else {
            erase_same_path(ckpt_by_lname_, lname, e);
            erase_same_path(lora_by_lname_, lname, e);
        }
        // Index by content fingerprint now that both hashes are known (used by
        // the on-demand metadata detail endpoint). All kinds indexed.
        if (!e->sha256.empty())      by_sha256_[e->sha256] = e;
        if (!e->sha256_data.empty()) by_sha256_data_[e->sha256_data] = e;
    }
    ready_cv_.notify_all();
    // Announce the now-hashed, classified entry so the WS layer can push a
    // coalesced inventory_delta to connected bots (hot-drop without reconnect).
    if (EventBus* bus = bus_.load(std::memory_order_acquire))
        bus->publish(ModelReady{e->name, e->path.string()});
    // (Pre-existing dangling-pointer bug fixed: build the kind label as a
    // std::string so the LoRA branch's temporary string outlives the log
    // call — the old `.c_str()` of a temporary was UB.)
    std::string kind_str;
    switch (e->kind) {
        case ModelKind::SDXLCheckpoint:    kind_str = "sdxl"; break;
        case ModelKind::SD15Checkpoint:    kind_str = "sd15"; break;
        case ModelKind::ZImageDiT:         kind_str = "zimage/dit"; break;
        case ModelKind::ZImageVAE:         kind_str = "zimage/vae"; break;
        case ModelKind::ZImageTextEncoder: kind_str = "zimage/qwen3"; break;
        case ModelKind::Flux2DiT:          kind_str = "flux2/dit"; break;
        case ModelKind::Flux2VAE:          kind_str = "flux2/vae"; break;
        case ModelKind::Flux2TextEncoder:  kind_str = "flux2/qwen3-8b"; break;
        case ModelKind::AnimaDiT:          kind_str = "anima/dit"; break;
        case ModelKind::AnimaVAE:          kind_str = "anima/vae"; break;
        case ModelKind::AnimaTextEncoder:  kind_str = "anima/qwen3-0.6b"; break;
        case ModelKind::LtxDiT:            kind_str = "ltx/dit"; break;
        case ModelKind::LtxTAE:            kind_str = "ltx/tae"; break;
        case ModelKind::LtxTextEncoder:    kind_str = "ltx/gemma3-12b"; break;
        case ModelKind::LtxTextProjection: kind_str = "ltx/text-proj"; break;
        case ModelKind::H3DiT:             kind_str = "h3/dit"; break;
        case ModelKind::H3TextEncoder:     kind_str = "h3/qwen3vl-32b"; break;
        case ModelKind::H3VideoVAE:        kind_str = "h3/video-vae"; break;
        case ModelKind::H3AudioVAE:        kind_str = "h3/audio-vae"; break;
        case ModelKind::LoRA:
            kind_str = e->lora_arch.empty() ? "lora" : "lora/" + e->lora_arch;
            break;
        default:                            kind_str = "unknown"; break;
    }
    // During a bulk startup scan the periodic progress line is the info-level
    // output; demote the per-file confirmation to debug so it doesn't drown it.
    // A lone drop-in (steady state) still logs its name/kind/hash at info.
    if (hash_bulk_mode_.load(std::memory_order_relaxed)) {
        spdlog::debug("registry: hashed {} ({}, {:.2f} MiB) [{}]",
                      e->path.filename().string(), kind_str,
                      e->size_bytes / (1024.0 * 1024.0),
                      e->sha256.substr(0, 10));
    } else {
        spdlog::info("registry: hashed {} ({}, {:.2f} MiB) [{}]",
                     e->path.filename().string(), kind_str,
                     e->size_bytes / (1024.0 * 1024.0),
                     e->sha256.substr(0, 10));
    }
}

std::optional<ModelEntry> ModelRegistry::find_checkpoint(std::string_view name) const {
    const std::string lname = to_lower(std::string(name));
    std::shared_lock lock(mu_);
    auto it = ckpt_by_lname_.find(lname);
    if (it == ckpt_by_lname_.end()) return std::nullopt;
    return *it->second;
}

std::optional<ModelEntry> ModelRegistry::find_lora(std::string_view name) const {
    const std::string lname = to_lower(std::string(name));
    std::shared_lock lock(mu_);
    auto it = lora_by_lname_.find(lname);
    if (it == lora_by_lname_.end()) return std::nullopt;
    return *it->second;
}

bool ModelRegistry::relocate_path(const std::filesystem::path& old_full,
                                  const std::filesystem::path& new_full)
{
    std::shared_ptr<ModelEntry> e;
    std::string old_name, new_name, sha_full, sha_data;
    std::uintmax_t size_snap = 0;
    std::int64_t   mtime_snap = 0;
    bool ready = false, name_taken = false, is_lora = false;
    {
        std::unique_lock lock(mu_);
        auto it = by_path_.find(old_full.string());
        if (it == by_path_.end()) return false;      // never knew it — treat as new
        e = it->second;
        old_name = e->name;
        new_name = new_full.stem().string();

        // AN ENTRY ALREADY AT THE DESTINATION MUST BE RETIRED, NOT DROPPED.
        //
        // A bulk move fires per-file rename pairs while the directory-arrival
        // reconcile is walking the same tree, so the sweep can register the
        // destination path as a brand-new entry moments before the pair for
        // that very file arrives. Overwriting the by_path_ row silently left
        // that entry in the name and hash indexes with nothing keyed to it in
        // by_path_ -- unreachable by the only code that cleans indexes, which
        // finds entries BY PATH. It would advertise a model forever whose
        // file had moved: exactly the failure this function exists to fix,
        // reintroduced from the other side.
        if (auto dup = by_path_.find(new_full.string());
            dup != by_path_.end() && dup->second != e) {
            // A COPY of the shared_ptr, never a reference into the node: the
            // erase below destroys that node, and the log line after it read
            // through the reference -- a use-after-free that crashed the
            // daemon the first time this path was exercised.
            const std::shared_ptr<ModelEntry> d = dup->second;
            if (d->kind == ModelKind::LoRA) erase_index_if(lora_by_lname_, to_lower(d->name), d);
            else                            erase_index_if(ckpt_by_lname_, to_lower(d->name), d);
            if (!d->sha256.empty())      erase_index_if(by_sha256_, d->sha256, d);
            if (!d->sha256_data.empty()) erase_index_if(by_sha256_data_, d->sha256_data, d);
            by_path_.erase(dup);
            spdlog::info("registry: '{}' superseded at {} by the moved file of the "
                         "same name", d->name, new_full.string());
        }

        // Re-key the path. This is the whole point: the entry keeps its
        // identity (sha, status, kind, arch) and only its location changes.
        by_path_.erase(old_full.string());
        e->path = new_full;
        e->name = new_name;
        by_path_[new_full.string()] = e;

        // Name maps only move when the NAME actually changed; a pure
        // directory move leaves them exactly as they were.
        if (to_lower(old_name) != to_lower(new_name)) {
            auto& idx = (e->kind == ModelKind::LoRA) ? lora_by_lname_ : ckpt_by_lname_;
            erase_index_if(idx, to_lower(old_name), e);
            // NEVER CLOBBER A LIVE NAME. rename_lora_by_stem refuses outright
            // on a taken name; this path cannot refuse, because the file has
            // already moved on disk. So the incumbent keeps the name and this
            // entry stays reachable by path and by hash. Said out loud,
            // because a model quietly losing its name is the kind of thing
            // that surfaces days later as "unknown lora".
            auto ex = idx.find(to_lower(new_name));
            if (ex != idx.end() && ex->second != e) {
                name_taken = true;
            } else {
                idx[to_lower(new_name)] = e;
            }
        }

        // SNAPSHOT UNDER THE LOCK. The hasher mutates status/sha/size/mtime
        // under this same mutex, and these are std::strings -- reading them
        // after the lock is released is a real data race, not merely a stale
        // read, if a move lands on an entry that is mid-hash.
        ready     = (e->status == HashStatus::Ready);
        is_lora   = (e->kind == ModelKind::LoRA);
        sha_full  = e->sha256;
        sha_data  = e->sha256_data;
        size_snap = e->size_bytes;
        mtime_snap = e->mtime_ns;
    }

    if (name_taken) {
        spdlog::warn("registry: '{}' moved to {} but the name is already held by "
                     "another live model — it stays addressable by hash, not by name",
                     new_name, new_full.string());
    }

    // CARRY THE FINGERPRINT TO THE NEW DIRECTORY, and drop it from the old.
    // The cache is per-directory, so a moved file has no row where it now
    // lives and the next restart re-hashes it -- 562 files and eight minutes
    // after one reorganisation on maltose, for content that never changed.
    // The source row has to go too: left behind it claims a file that is not
    // there, and a later arrival with the same name, size and mtime would be
    // handed the wrong fingerprint by a cold scan.
    if (ready && !sha_full.empty()) {
        if (FpCache* c = cache_for_dir(new_full.parent_path())) {
            FpRow r;
            r.file     = new_full.filename().string();
            r.size     = size_snap;
            r.mtime_ns = mtime_snap;
            r.sha256   = sha_full;
            r.extras["v"] = "2";
            r.extras["cv"] = kClassifierVersion;
            if (!sha_data.empty()) r.extras["sha256_data"] = sha_data;
            c->put(r);
        }
    }
    if (old_full.parent_path() != new_full.parent_path()) {
        if (FpCache* c = cache_for_dir(old_full.parent_path()))
            c->erase_entry(old_full.filename().string());
    }

    spdlog::info("registry: '{}' moved {} -> {} (identity kept, no re-hash)",
                 new_name, old_full.parent_path().string(),
                 new_full.parent_path().string());

    // Tell subscribers only when the NAME changed; a relocation is invisible
    // to anything that addresses a model by name, which is everything.
    if (old_name != new_name) {
        if (EventBus* bus = bus_.load(std::memory_order_acquire))
            // sha_full/is_lora from the SNAPSHOT taken under mu_, not a fresh
            // read of e-> : the hasher owns those fields and this runs unlocked.
            bus->publish(ModelRenamed{old_name, new_name, sha_full, is_lora});
    }
    return true;
}

RenameResult ModelRegistry::rename_lora_by_stem(std::string_view old_stem,
                                                std::string_view new_stem,
                                                bool do_disk_rename)
{
    const std::string lold = to_lower(std::string(old_stem));
    const std::string lnew = to_lower(std::string(new_stem));

    std::filesystem::path old_path, new_path;
    std::string new_name, sha256;               // captured under lock, used after
    {
        std::unique_lock lock(mu_);                 // exclusive — re-keying maps

        auto it = lora_by_lname_.find(lold);
        if (it == lora_by_lname_.end()) return RenameResult::SourceMissing;
        std::shared_ptr<ModelEntry> e = it->second; // SAME shared_ptr — identity kept

        if (e->status != HashStatus::Ready) return RenameResult::NotReady;
        if (lora_by_lname_.count(lnew))     return RenameResult::DestExists;

        old_path = e->path;
        new_path = old_path.parent_path() /
                   (std::string(new_stem) + old_path.extension().string());

        if (do_disk_rename) {
            std::error_code ec;
            if (std::filesystem::exists(new_path, ec))
                return RenameResult::DestExists;     // no clobber
            std::filesystem::rename(old_path, new_path, ec);
            if (ec) {
                spdlog::warn("registry: rename '{}' -> '{}' failed: {}",
                             old_path.string(), new_path.string(), ec.message());
                return RenameResult::DiskError;
            }
        } else {
            // Cookie-pairing path: the file was already moved out-of-band.
            std::error_code ec;
            if (!std::filesystem::exists(new_path, ec))
                return RenameResult::DiskError;
        }

        // Re-key in place. Content unchanged → sha maps + hash fields untouched,
        // and NOTHING is enqueued for hashing.
        by_path_.erase(old_path.string());
        erase_index_if(lora_by_lname_, lold, e);   // only if it is still THIS entry's row
        e->path = new_path;
        e->name = new_path.stem().string();
        by_path_[new_path.string()] = e;
        lora_by_lname_[lnew] = e;

        new_name = e->name;
        sha256   = e->sha256;
    }  // release registry lock before touching the fpcache / publishing

    // Move the per-dir .fpcache row (same dir) so a cold restart-scan hits the
    // cache for the new name and never re-hashes byte-identical content. The
    // cache keys rows by FULL filename (see process_entry: r.file =
    // e->path.filename()), so pass filenames-with-extension, not stems.
    if (auto* cache = cache_for_dir(new_path.parent_path()))
        cache->rename_entry(old_path.filename().string(), new_path.filename().string());

    spdlog::info("registry: renamed LoRA '{}' -> '{}' in place (no re-hash)",
                 old_path.stem().string(), new_name);

    // Publish so the WS layer emits a `renamed` inventory_delta (a re-key, not a
    // remove+add). Both the WS command and the inotify cookie path funnel here,
    // so the event is published exactly once per rename.
    if (EventBus* bus = bus_.load(std::memory_order_acquire))
        bus->publish(ModelRenamed{std::string(old_stem), new_name, sha256, true});

    return RenameResult::Ok;
}

std::optional<ModelEntry> ModelRegistry::find_by_hash(std::string_view hash) const {
    if (hash.empty()) return std::nullopt;
    const std::string h(hash);
    std::shared_lock lock(mu_);
    if (auto it = by_sha256_.find(h); it != by_sha256_.end())
        return *it->second;
    if (auto it = by_sha256_data_.find(h); it != by_sha256_data_.end())
        return *it->second;
    // Short-hash (A1111 UI) prefix: first >=10 hex chars of the full sha256.
    // Linear scan of the (Ready-only) full-hash index — detail lookups are
    // rare and per-key, so the O(n) fallback is acceptable.
    if (h.size() >= 10) {
        for (const auto& [full, e] : by_sha256_)
            if (full.compare(0, h.size(), h) == 0) return *e;
    }
    return std::nullopt;
}

std::optional<ModelEntry> ModelRegistry::await_ready(
    const std::filesystem::path& path, std::chrono::milliseconds timeout)
{
    std::shared_ptr<ModelEntry> e;
    {
        std::shared_lock lock(mu_);
        auto it = by_path_.find(path.string());
        if (it == by_path_.end()) return std::nullopt;
        e = it->second;
        // audit (LOW race): read status (+ copy *e) UNDER the lock -- the hasher mutates e->status
        // under mu_, so the old unlocked fast-path read below was a data race on the enum. The
        // fast-return now happens within this shared_lock scope.
        if (e->status == HashStatus::Ready || e->status == HashStatus::Failed) return *e;
    }

    std::unique_lock<FairSharedMutex> lock(mu_);
    if (!ready_cv_.wait_for(lock, timeout, [&]{
        return e->status == HashStatus::Ready || e->status == HashStatus::Failed;
    })) {
        return *e;
    }
    return *e;
}

void ModelRegistry::prioritize(const std::filesystem::path& path) {
    std::lock_guard ql(q_mu_);
    // Linear walk is fine — backlog size is bounded by the file count under
    // the configured model dirs (hundreds of thousands at most), and this
    // path only runs when a live request hits an un-hashed dependency.
    auto it = std::find_if(queue_.begin(), queue_.end(),
        [&path](const std::shared_ptr<ModelEntry>& e) {
            return e->path == path;
        });
    if (it == queue_.end()) return;     // not queued (already hashing or terminal)
    if (it == queue_.begin()) return;   // already at front
    auto e = std::move(*it);
    queue_.erase(it);
    queue_.push_front(std::move(e));
    q_cv_.notify_one();
}

ModelRegistry::Stats ModelRegistry::stats() const {
    Stats s;
    std::shared_lock lock(mu_);
    for (const auto& [_, e] : by_path_) {
        if (e->kind == ModelKind::SDXLCheckpoint) {
            ++s.total_checkpoints;
            if (e->status == HashStatus::Ready) ++s.ready_checkpoints;
        } else if (e->kind == ModelKind::LoRA) {
            ++s.total_loras;
            if (e->status == HashStatus::Ready) ++s.ready_loras;
        }
        if (e->status == HashStatus::Failed) ++s.failed;
    }
    return s;
}

// NOTE: the four list/name accessors below return ONLY Ready entries. They feed
// every "usable inventory" consumer — the REST list endpoints, the WS inventory
// frames, and the capability advertisement — and an unhashed model has an empty
// sha256 and must not be listed, advertised, or routed work until hashing
// completes. The unfiltered view (with per-entry status) is list_all(), used by
// stats() and the admin `?include_unhashed=1` debug path.
std::vector<std::string> ModelRegistry::checkpoint_names() const {
    std::vector<std::string> out;
    std::shared_lock lock(mu_);
    out.reserve(ckpt_by_lname_.size());
    for (auto& [_, e] : ckpt_by_lname_)
        if (e->status == HashStatus::Ready) out.push_back(e->name);
    std::sort(out.begin(), out.end());
    return out;
}

std::vector<std::string> ModelRegistry::lora_names() const {
    std::vector<std::string> out;
    std::shared_lock lock(mu_);
    out.reserve(lora_by_lname_.size());
    for (auto& [_, e] : lora_by_lname_)
        if (e->status == HashStatus::Ready) out.push_back(e->name);
    std::sort(out.begin(), out.end());
    return out;
}

std::vector<ModelEntry> ModelRegistry::list_checkpoints_of_kind(ModelKind kind) const {
    std::vector<ModelEntry> out;
    std::shared_lock lock(mu_);
    // Over by_path_, NOT ckpt_by_lname_. The name map deliberately holds only
    // the user-selectable checkpoint kinds (DiTs), so asking it for
    // H3TextEncoder / H3VideoVAE / any component kind returned EMPTY by
    // construction — which made the h3_components advertisement list only the
    // DiTs, which made the bot unable to see which burrows hold which text
    // encoders, which is how sucrose was handed an H3 job whose bf16 TE it
    // does not have (2026-08-25, fatal "requested text_encoder not found" on
    // a user job). The kind filter below makes the two maps equivalent for
    // checkpoint kinds; for component kinds only this one can answer.
    out.reserve(by_path_.size());
    for (auto& [_, e] : by_path_) {
        if (e->kind == kind && e->status == HashStatus::Ready) out.push_back(*e);
    }
    std::sort(out.begin(), out.end(),
              [](const ModelEntry& a, const ModelEntry& b){ return a.name < b.name; });
    return out;
}

std::vector<ModelEntry> ModelRegistry::list_loras_of_arch(std::string_view arch) const {
    std::vector<ModelEntry> out;
    std::shared_lock lock(mu_);
    out.reserve(lora_by_lname_.size());
    for (auto& [_, e] : lora_by_lname_) {
        if (e->status != HashStatus::Ready) continue;
        if (arch.empty() || e->lora_arch == arch) out.push_back(*e);
    }
    std::sort(out.begin(), out.end(),
              [](const ModelEntry& a, const ModelEntry& b){ return a.name < b.name; });
    return out;
}

std::vector<ModelIdentity> ModelRegistry::list_lora_identities_of_arch(
    std::string_view arch) const
{
    std::vector<ModelIdentity> out;
    std::shared_lock lock(mu_);
    out.reserve(lora_by_lname_.size());
    for (auto& [_, e] : lora_by_lname_) {
        if (e->status != HashStatus::Ready) continue;
        if (!arch.empty() && e->lora_arch != arch) continue;
        out.push_back(ModelIdentity{e->name, e->sha256, e->lora_arch,
                                    e->kind, e->sdxl_v_pred, e->sdxl_ztsnr});
    }
    std::sort(out.begin(), out.end(),
              [](const ModelIdentity& a, const ModelIdentity& b){
                  return a.name < b.name;
              });
    return out;
}

std::vector<ModelEntry> ModelRegistry::list_all() const {
    std::vector<ModelEntry> out;
    std::shared_lock lock(mu_);
    out.reserve(by_path_.size());
    for (auto& [_, e] : by_path_) out.push_back(*e);
    std::sort(out.begin(), out.end(),
              [](const ModelEntry& a, const ModelEntry& b){ return a.name < b.name; });
    return out;
}

// ---- Z-Image helpers ----

std::optional<ModelEntry> ModelRegistry::find_zimage_dit(std::string_view name) const {
    const std::string lname = to_lower(std::string(name));
    std::shared_lock lock(mu_);
    auto it = ckpt_by_lname_.find(lname);
    if (it == ckpt_by_lname_.end()) return std::nullopt;
    if (it->second->kind != ModelKind::ZImageDiT) return std::nullopt;
    return *it->second;
}

std::optional<ModelEntry> ModelRegistry::first_zimage_vae() const {
    std::shared_lock lock(mu_);
    for (const auto& [_, e] : by_path_) {
        if (e->kind == ModelKind::ZImageVAE && e->status == HashStatus::Ready) {
            return *e;
        }
    }
    return std::nullopt;
}

std::optional<ModelEntry> ModelRegistry::first_zimage_text_encoder(
    ZImageTEPref pref) const
{
    // When multiple Qwen3 variants are available (bf16 + fp8_mixed):
    //   Smallest — fp8 fits on the 8 GB card; bf16 doesn't.
    //   Largest  — full bf16 for highest-quality runs on big GPUs.
    //   Auto     — same as Smallest for now (callers should pick explicitly).
    std::shared_lock lock(mu_);
    std::optional<ModelEntry> best;
    const bool want_larger = (pref == ZImageTEPref::Largest);
    for (const auto& [_, e] : by_path_) {
        if (e->kind != ModelKind::ZImageTextEncoder) continue;
        if (e->status != HashStatus::Ready) continue;
        if (!best ||
            (want_larger  ? e->size_bytes > best->size_bytes
                          : e->size_bytes < best->size_bytes))
        {
            best = *e;
        }
    }
    return best;
}

std::vector<ModelEntry> ModelRegistry::list_zimage_dits() const {
    std::vector<ModelEntry> out;
    std::shared_lock lock(mu_);
    for (const auto& [_, e] : ckpt_by_lname_) {
        if (e->kind == ModelKind::ZImageDiT) out.push_back(*e);
    }
    std::sort(out.begin(), out.end(),
              [](const ModelEntry& a, const ModelEntry& b){ return a.name < b.name; });
    return out;
}

// ---- Flux2 helpers ----
std::optional<ModelEntry> ModelRegistry::find_flux2_dit(std::string_view name) const {
    const std::string lname = to_lower(std::string(name));
    std::shared_lock lock(mu_);
    auto it = ckpt_by_lname_.find(lname);
    if (it == ckpt_by_lname_.end()) return std::nullopt;
    if (it->second->kind != ModelKind::Flux2DiT) return std::nullopt;
    return *it->second;
}
std::optional<ModelEntry> ModelRegistry::first_flux2_vae() const {
    std::shared_lock lock(mu_);
    for (const auto& [_, e] : by_path_) {
        if (e->kind == ModelKind::Flux2VAE && e->status == HashStatus::Ready) {
            return *e;
        }
    }
    return std::nullopt;
}
std::optional<ModelEntry> ModelRegistry::first_flux2_text_encoder() const {
    std::shared_lock lock(mu_);
    for (const auto& [_, e] : by_path_) {
        if (e->kind == ModelKind::Flux2TextEncoder && e->status == HashStatus::Ready) {
            return *e;
        }
    }
    return std::nullopt;
}
std::vector<ModelEntry> ModelRegistry::list_flux2_dits() const {
    std::vector<ModelEntry> out;
    std::shared_lock lock(mu_);
    for (const auto& [_, e] : ckpt_by_lname_) {
        if (e->kind == ModelKind::Flux2DiT) out.push_back(*e);
    }
    std::sort(out.begin(), out.end(),
              [](const ModelEntry& a, const ModelEntry& b){ return a.name < b.name; });
    return out;
}

// ---- Anima helpers ----
std::optional<ModelEntry> ModelRegistry::find_anima_dit(std::string_view name) const {
    const std::string lname = to_lower(std::string(name));
    std::shared_lock lock(mu_);
    auto it = ckpt_by_lname_.find(lname);
    if (it == ckpt_by_lname_.end()) return std::nullopt;
    if (it->second->kind != ModelKind::AnimaDiT) return std::nullopt;
    return *it->second;
}
std::optional<ModelEntry> ModelRegistry::first_anima_vae() const {
    std::shared_lock lock(mu_);
    for (const auto& [_, e] : by_path_) {
        if (e->kind == ModelKind::AnimaVAE && e->status == HashStatus::Ready) {
            return *e;
        }
    }
    return std::nullopt;
}
std::optional<ModelEntry> ModelRegistry::first_anima_text_encoder() const {
    std::shared_lock lock(mu_);
    for (const auto& [_, e] : by_path_) {
        if (e->kind == ModelKind::AnimaTextEncoder && e->status == HashStatus::Ready) {
            return *e;
        }
    }
    return std::nullopt;
}
std::vector<ModelEntry> ModelRegistry::list_anima_dits() const {
    std::vector<ModelEntry> out;
    std::shared_lock lock(mu_);
    for (const auto& [_, e] : ckpt_by_lname_) {
        if (e->kind == ModelKind::AnimaDiT) out.push_back(*e);
    }
    std::sort(out.begin(), out.end(),
              [](const ModelEntry& a, const ModelEntry& b){ return a.name < b.name; });
    return out;
}

}  // namespace foxburrow
