// test_flux2 — standalone smoke test for FLUX.2 klein-9b-kv text-to-image.
//
// Loads tokenizer + Qwen3-8B (streamed) + VAE + DiT, runs 4-step rectified
// flow at 1024×1024 and writes the result to /tmp/flux2_test.png.
//
// Not a benchmark target; just proof-of-life for the pipeline before
// integrating into the full dispatcher/scheduler.
//
// Usage:
//   ./build/test_flux2 [prompt] [steps] [seed]

#include "foxburrow/flux2_dit.hpp"
#include "foxburrow/flux2_vae.hpp"
#include "foxburrow/qwen3_encoder.hpp"
#include "foxburrow/qwen3_tokenizer.hpp"
#include "foxburrow/safetensors.hpp"
#include "foxburrow/state_dict_loader.hpp"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/torch.h>

#include <spdlog/spdlog.h>

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

namespace {

constexpr int kMaxLength      = 512;   // Qwen3 max length per FLUX.2 ref
constexpr int kImgSide        = 1024;
constexpr int kVaeStride      = 16;    // 8× conv + 2× patch shuffle
constexpr int kInChannels     = 128;   // DiT in_channels = z(32) × 2×2
constexpr int kQwenLayer1     = 8;     // 0-indexed for HF's hidden_states[9]
constexpr int kQwenLayer2     = 17;    // hidden_states[18]
constexpr int kQwenLayer3     = 26;    // hidden_states[27]

std::int64_t pad_token_id = 151643;    // <|endoftext|> from Qwen3 tokenizer

torch::Tensor make_img_ids(int B, int H, int W, torch::Device device) {
    // axes order: (t, h, w, l), t=0, l=0, varies over (h, w).
    auto h_axis = torch::arange(H, torch::TensorOptions().dtype(torch::kInt64));
    auto w_axis = torch::arange(W, torch::TensorOptions().dtype(torch::kInt64));
    auto grid = torch::meshgrid({h_axis, w_axis}, "ij");
    auto hh = grid[0].flatten();
    auto ww = grid[1].flatten();
    auto zero = torch::zeros({hh.size(0)}, hh.options());
    auto ids = torch::stack({zero, hh, ww, zero}, /*dim=*/-1);  // [L, 4]
    return ids.unsqueeze(0).expand({B, -1, -1}).contiguous().to(device);
}

torch::Tensor make_txt_ids(int B, int L, torch::Device device) {
    // axes order: (t, h, w, l), only l varies.
    auto l_axis = torch::arange(L, torch::TensorOptions().dtype(torch::kInt64));
    auto zero = torch::zeros({L}, l_axis.options());
    auto ids = torch::stack({zero, zero, zero, l_axis}, /*dim=*/-1);
    return ids.unsqueeze(0).expand({B, -1, -1}).contiguous().to(device);
}

// Generalized-time SNR shift used by FLUX.2 (rectified-flow timestep warp).
double generalized_time_snr_shift(double t, double mu, double sigma) {
    return std::exp(mu) / (std::exp(mu) + std::pow(1.0 / t - 1.0, sigma));
}

double compute_empirical_mu(int image_seq_len, int num_steps) {
    constexpr double a1 = 8.73809524e-05, b1 = 1.89833333;
    constexpr double a2 = 0.00016927, b2 = 0.45666666;
    if (image_seq_len > 4300) return a2 * image_seq_len + b2;
    const double m_200 = a2 * image_seq_len + b2;
    const double m_10  = a1 * image_seq_len + b1;
    const double a = (m_200 - m_10) / 190.0;
    const double b = m_200 - 200.0 * a;
    return a * num_steps + b;
}

std::vector<double> get_schedule(int num_steps, int image_seq_len) {
    const double mu = compute_empirical_mu(image_seq_len, num_steps);
    std::vector<double> ts(num_steps + 1);
    for (int i = 0; i <= num_steps; ++i) {
        const double t = 1.0 - static_cast<double>(i) / num_steps;
        ts[i] = generalized_time_snr_shift(t, mu, 1.0);
    }
    return ts;
}

// Minimal PNG writer (stb_image_write style — but we can use libtorch's
// PNG encoder via at::image_write? Simpler: write raw PPM then convert).
// Actually use libpng directly is too heavy; let's write a P6 PPM file and
// trust the user to view it with anything (`xdg-open`, magick, etc.).
void write_ppm(const std::string& path, const torch::Tensor& rgb_uint8) {
    // rgb_uint8: [H, W, 3] uint8 on CPU.
    TORCH_CHECK(rgb_uint8.dim() == 3 && rgb_uint8.size(2) == 3,
                "PPM: expected [H, W, 3]");
    TORCH_CHECK(rgb_uint8.scalar_type() == torch::kByte, "PPM: expected uint8");
    const int H = rgb_uint8.size(0);
    const int W = rgb_uint8.size(1);
    auto contig = rgb_uint8.contiguous();
    FILE* f = std::fopen(path.c_str(), "wb");
    TORCH_CHECK(f, "PPM: can't open ", path);
    std::fprintf(f, "P6\n%d %d\n255\n", W, H);
    std::fwrite(contig.data_ptr<uint8_t>(), 1, static_cast<size_t>(H) * W * 3, f);
    std::fclose(f);
}

}  // namespace

int main(int argc, char** argv) {
    spdlog::set_level(spdlog::level::info);

    const std::string prompt = (argc > 1) ? argv[1]
        : "a portrait of an anthropomorphic red fox character, detailed fur, forest background";
    const int steps = (argc > 2) ? std::atoi(argv[2]) : 4;
    const int seed  = (argc > 3) ? std::atoi(argv[3]) : 42;
    const std::string out_path = "/tmp/flux2_test.png";   // (PPM under the hood)
    const std::string out_ppm  = "/tmp/flux2_test.ppm";

    spdlog::info("flux2 test: prompt='{}' steps={} seed={}", prompt, steps, seed);

    torch::Device device(torch::kCUDA, /*5080*/1);
    c10::cuda::CUDAGuard guard(device);
    torch::manual_seed(seed);
    torch::cuda::manual_seed(seed);

    // ---- Tokenizer ----
    const auto t0 = std::chrono::steady_clock::now();
    auto tok = foxburrow::Qwen3Tokenizer::load(
        "/home/makefoxbot/dev/foxburrow-cpp/assets/qwen3_tokenizer/tokenizer.json");
    // FLUX.2 uses enable_thinking=False per the reference.
    auto chat_text = tok.apply_chat_template(prompt, /*enable_thinking=*/false);
    auto ids = tok.encode(chat_text);
    // Pad / truncate to kMaxLength.
    if (static_cast<int>(ids.size()) > kMaxLength) ids.resize(kMaxLength);
    while (static_cast<int>(ids.size()) < kMaxLength) ids.push_back(pad_token_id);
    auto input_ids = torch::tensor(ids,
        torch::TensorOptions().dtype(torch::kInt64)).reshape({1, kMaxLength}).to(device);
    spdlog::info("tokenizer: prompt → {} tokens (padded to {})", ids.size(), kMaxLength);

    // ---- Qwen3-8B text encoder (streamed) ----
    // Don't .to(device) the whole model — the 36 layers' params are
    // CPU-empty placeholders for the streaming loader; moving them all
    // to GPU OOMs immediately. Pattern: alloc GPU storage ONLY for
    // non-`layers.*` params (embed_tokens.weight + norm.weight), leave
    // layers as empty CPU tensors, then set the streaming source.
    auto qwen_t0 = std::chrono::steady_clock::now();
    auto qwen_file = foxburrow::SafetensorsFile::open(
        "/home/makefoxbot/dev/foxburrow-cpp/models/flux2/qwen_3_8b_fp8mixed.safetensors");
    foxburrow::Qwen3Model qwen(
        /*vocab=*/151936, /*hidden=*/4096, /*num_layers=*/36,
        /*num_heads=*/32, /*num_kv=*/8, /*head_dim=*/128,
        /*intermediate=*/12288, /*rope_theta=*/1000000.0, /*max_pos=*/40960);
    {
        torch::NoGradGuard ng;
        for (auto& kv : qwen->named_parameters(/*recurse=*/true)) {
            auto& t = kv.value();
            if (!t.defined() || t.numel() == 0) continue;
            if (kv.key().rfind("layers.", 0) == 0) continue;   // streamed
            const auto tdt = at::isFloatingType(t.scalar_type())
                ? torch::kBFloat16 : t.scalar_type();
            t.set_data(at::empty(t.sizes(),
                                 at::TensorOptions().device(device).dtype(tdt)));
        }
    }
    foxburrow::Qwen3StreamingSource src;
    src.file = qwen_file.get();
    src.is_fp8_mixed = true;
    src.device = device;
    src.dtype = torch::kBFloat16;
    src.prefetch_depth = 2;
    qwen->set_streaming_source(src);
    // Load the non-streamed bits (embed_tokens, model.norm).
    foxburrow::load_state_dict_with_prefix(
        *qwen->embed_tokens, *qwen_file, "model.embed_tokens.", device, torch::kBFloat16);
    foxburrow::load_state_dict_with_prefix(
        *qwen->norm, *qwen_file, "model.norm.", device, torch::kBFloat16);
    spdlog::info("qwen3-8b loaded (streamed) in {} ms",
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - qwen_t0).count());

    // ---- Run encode ----
    auto enc_t0 = std::chrono::steady_clock::now();
    auto ctx = qwen->encode_concat_layers(input_ids,
        {kQwenLayer1, kQwenLayer2, kQwenLayer3});
    spdlog::info("qwen3 encode: ctx shape=[{},{},{}] in {} ms",
        ctx.size(0), ctx.size(1), ctx.size(2),
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - enc_t0).count());
    // After streaming, Qwen3 layers have empty GPU storage — but the
    // embed_tokens / norm modules still own ~600 MB. Drop the encoder.
    qwen = nullptr;

    // ---- Flux2 VAE (cold load) ----
    auto vae_t0 = std::chrono::steady_clock::now();
    foxburrow::Flux2VAE vae;
    vae->to(device);
    auto vae_file = foxburrow::SafetensorsFile::open(
        "/home/makefoxbot/dev/foxburrow-cpp/models/flux2/flux2-vae.safetensors");
    auto vae_stats = foxburrow::load_state_dict_with_prefix(
        *vae, *vae_file, /*prefix=*/"", device, torch::kFloat32);
    spdlog::info("flux2-vae loaded: missing={} mismatched={} in {} ms",
        vae_stats.missing.size(), vae_stats.shape_mismatches.size(),
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - vae_t0).count());
    for (const auto& m : vae_stats.missing) {
        spdlog::warn("vae missing: {}", m);
    }

    // ---- Flux2 DiT (head + tail resident, blocks streamed per-forward) ----
    // 9B params bf16 = 18 GB total — won't fit on 5080. Only the small
    // head/tail (img_in, txt_in, time_in, modulations, final_layer) stay
    // resident. Each of the 8 double_blocks + 24 single_blocks gets its
    // weights copied from pinned host into GPU storage just before its
    // forward and dropped just after. Slow first pass (no prefetch yet)
    // — proves the architecture is correct end-to-end.
    auto dit_t0 = std::chrono::steady_clock::now();
    foxburrow::Klein9BParams params;
    foxburrow::Flux2DiT dit(params);
    auto dit_file = foxburrow::SafetensorsFile::open(
        "/home/makefoxbot/dev/foxburrow-cpp/models/flux2/flux-2-klein-9b-kv.safetensors");
    // Allocate GPU storage ONLY for non-block params.
    auto is_block_param = [](const std::string& k) {
        return k.rfind("double_blocks.", 0) == 0
            || k.rfind("single_blocks.", 0) == 0;
    };
    {
        torch::NoGradGuard ng;
        for (auto& kv : dit->named_parameters(/*recurse=*/true)) {
            auto& t = kv.value();
            if (!t.defined() || t.numel() == 0) continue;
            if (is_block_param(kv.key())) continue;   // streamed
            const auto tdt = at::isFloatingType(t.scalar_type())
                ? torch::kBFloat16 : t.scalar_type();
            t.set_data(at::empty(t.sizes(),
                                 at::TensorOptions().device(device).dtype(tdt)));
        }
    }
    // Load the resident (non-block) params from file.
    int n_resident = 0;
    {
        torch::NoGradGuard ng;
        for (auto& kv : dit->named_parameters(/*recurse=*/true)) {
            auto& dst = kv.value();
            if (!dst.defined() || dst.numel() == 0) continue;
            if (is_block_param(kv.key())) continue;
            auto entry = dit_file->get(kv.key());
            if (!entry) { spdlog::warn("dit missing resident: {}", kv.key()); continue; }
            auto cpu = dit_file->materialize(kv.key());
            if (cpu.scalar_type() != dst.scalar_type()) cpu = cpu.to(dst.scalar_type());
            dst.data().copy_(cpu, /*non_blocking=*/true);
            ++n_resident;
        }
        c10::cuda::CUDAGuard g(device);
        torch::cuda::synchronize(device.index());
    }
    spdlog::info("flux2-dit head/tail loaded: {} params resident, blocks "
                 "streamed in {} ms",
        n_resident,
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - dit_t0).count());

    // Helper: load every param of a single block (or unload by replacing
    // GPU storage with a tiny CPU placeholder).
    auto stream_load_block = [&](torch::nn::Module& block,
                                 const std::string& block_prefix) {
        torch::NoGradGuard ng;
        for (auto& kv : block.named_parameters(/*recurse=*/true)) {
            auto& dst = kv.value();
            if (!dst.defined()) continue;
            // Allocate GPU storage matching the file's shape.
            const std::string fkey = block_prefix + kv.key();
            auto entry = dit_file->get(fkey);
            if (!entry) {
                spdlog::warn("block missing: {}", fkey);
                continue;
            }
            // Get the file tensor's sizes.
            std::vector<int64_t> sizes(entry->shape.begin(), entry->shape.end());
            dst.set_data(at::empty(sizes,
                at::TensorOptions().device(device).dtype(torch::kBFloat16)));
            auto cpu = dit_file->materialize(fkey);
            if (cpu.scalar_type() != torch::kBFloat16) cpu = cpu.to(torch::kBFloat16);
            dst.data().copy_(cpu, /*non_blocking=*/true);
        }
        c10::cuda::CUDAGuard g(device);
        torch::cuda::synchronize(device.index());
    };
    auto stream_unload_block = [&](torch::nn::Module& block) {
        torch::NoGradGuard ng;
        for (auto& kv : block.named_parameters(/*recurse=*/true)) {
            auto& dst = kv.value();
            if (!dst.defined()) continue;
            // Replace with tiny placeholder so the GPU memory frees.
            dst.set_data(at::empty({1},
                at::TensorOptions().device(torch::kCPU).dtype(dst.scalar_type())));
        }
    };

    // Override the standard forward with one that streams blocks in / out.
    // Mirrors Flux2DiTImpl::forward but loads each block just before use.
    auto flux2_forward_streamed = [&](const torch::Tensor& x,
                                      const torch::Tensor& x_ids,
                                      const torch::Tensor& t_in,
                                      const torch::Tensor& ctx_in,
                                      const torch::Tensor& ctx_ids,
                                      const torch::Tensor& guidance) -> torch::Tensor
    {
        const int64_t num_txt = ctx_in.size(1);
        auto time_emb = foxburrow::timestep_embedding(t_in, 256);
        auto vec = dit->time_in->forward(time_emb);
        if (params.use_guidance_embed) {
            auto g_emb = foxburrow::timestep_embedding(guidance, 256);
            vec = vec + dit->guidance_in->forward(g_emb);
        }
        auto mod_img = dit->double_stream_modulation_img->forward(vec);
        auto mod_txt = dit->double_stream_modulation_txt->forward(vec);
        auto mod_sgl = dit->single_stream_modulation->forward(vec).first;

        auto img = dit->img_in->forward(x);
        auto txt = dit->txt_in->forward(ctx_in);
        auto pe_x   = dit->pe_embedder.forward(x_ids);
        auto pe_ctx = dit->pe_embedder.forward(ctx_ids);

        for (size_t i = 0; i < dit->double_blocks->size(); ++i) {
            auto* blk = dit->double_blocks[i]->as<foxburrow::DoubleStreamBlockImpl>();
            const std::string prefix = "double_blocks." + std::to_string(i) + ".";
            stream_load_block(*blk, prefix);
            auto r = blk->forward(img, txt, pe_x, pe_ctx, mod_img, mod_txt);
            img = r.first; txt = r.second;
            stream_unload_block(*blk);
        }

        auto stream = torch::cat({txt, img}, /*dim=*/1);
        auto pe_full = torch::cat({pe_ctx, pe_x}, /*dim=*/2);

        for (size_t i = 0; i < dit->single_blocks->size(); ++i) {
            auto* blk = dit->single_blocks[i]->as<foxburrow::SingleStreamBlockImpl>();
            const std::string prefix = "single_blocks." + std::to_string(i) + ".";
            stream_load_block(*blk, prefix);
            stream = blk->forward(stream, pe_full, mod_sgl);
            stream_unload_block(*blk);
        }

        auto img_out = stream.slice(/*dim=*/1, num_txt);
        return dit->final_layer->forward(img_out, vec);
    };

    // ---- Build inputs ----
    const int Hlat = kImgSide / kVaeStride;   // 64
    const int Wlat = kImgSide / kVaeStride;   // 64
    const int L_img = Hlat * Wlat;            // 4096
    auto noise = torch::randn({1, L_img, kInChannels},
        torch::TensorOptions().dtype(torch::kBFloat16).device(device));
    auto img_ids = make_img_ids(/*B=*/1, Hlat, Wlat, device);
    auto txt_ids = make_txt_ids(/*B=*/1, kMaxLength, device);
    auto schedule = get_schedule(steps, L_img);
    spdlog::info("flux2 schedule (mu shifted): first={:.4f} last={:.4f}",
        schedule.front(), schedule.back());

    // ---- Sample ----
    // Inference-only across DiT + VAE. Without NoGradGuard, the autograd
    // graph keeps refs to streamed DiT block weights across iterations
    // → stream_unload_block fails to release GPU storage → OOM.
    torch::NoGradGuard ng;
    auto sample_t0 = std::chrono::steady_clock::now();
    auto img_lat = noise;
    auto guidance = torch::Tensor{};   // klein 9b: use_guidance_embed=false
    for (int step = 0; step < steps; ++step) {
        const double t_curr = schedule[step];
        const double t_prev = schedule[step + 1];
        auto t_vec = torch::full({1}, t_curr,
            torch::TensorOptions().dtype(torch::kBFloat16).device(device));
        auto pred = flux2_forward_streamed(img_lat, img_ids, t_vec,
                                           ctx, txt_ids, guidance);
        img_lat = img_lat + (t_prev - t_curr) * pred;
        spdlog::info("step {} t={:.4f}→{:.4f}", step, t_curr, t_prev);
    }
    spdlog::info("dit sampling {} steps in {} ms", steps,
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - sample_t0).count());
    dit = nullptr;   // free DiT VRAM before VAE decode

    // ---- VAE decode ----
    // Reshape from [B, L, 128] back to [B, 128, Hlat, Wlat] using the same
    // ordering as make_img_ids (h outer, w inner).
    auto z = img_lat.transpose(1, 2).contiguous().reshape({1, kInChannels, Hlat, Wlat});
    z = z.to(torch::kFloat32);   // VAE is fp32
    auto dec_t0 = std::chrono::steady_clock::now();
    auto img = vae->decode(z);   // [1, 3, H, W] in [-1, 1]
    spdlog::info("vae decode in {} ms",
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - dec_t0).count());

    // ---- Save ----
    img = (img.clamp(-1.0, 1.0) + 1.0) * 127.5;
    img = img.clamp(0.0, 255.0).to(torch::kByte).cpu();
    img = img.squeeze(0).permute({1, 2, 0}).contiguous();   // [H, W, 3]
    write_ppm(out_ppm, img);
    spdlog::info("wrote {} ({}x{} 3ch)", out_ppm, img.size(1), img.size(0));
    spdlog::info("total: {} ms",
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t0).count());
    // Convert PPM→PNG with imagemagick (best-effort).
    if (system(("magick " + out_ppm + " " + out_path).c_str()) == 0) {
        spdlog::info("converted to PNG: {}", out_path);
    } else {
        spdlog::info("(magick not available — PPM at {})", out_ppm);
    }
    return 0;
}
