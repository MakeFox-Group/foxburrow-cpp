// test_anima — standalone smoke test for the Anima (Cosmos-Predict2-2B) text-to-image pipeline.
//
// Loads Qwen3-0.6B + T5 tokenizer + Anima DiT (with its in-DiT llm_adapter) + the
// Qwen-Image (Wan 2.1) VAE, runs rectified-flow sampling with CFG, and writes
// /tmp/anima_test.ppm (converted to .png via `magick` if available).
//
// Everything loads fully resident (~5.5 GB total: DiT 3.9 + Qwen 1.1 + VAE 0.25),
// so — unlike test_flux2 — there is no weight streaming here.
//
// Usage:
//   ./build/test_anima [prompt] [steps] [cfg] [seed] [negative]

#include "foxburrow/cosmos_dit.hpp"
#include "foxburrow/qwen3_encoder.hpp"
#include "foxburrow/qwen3_tokenizer.hpp"
#include "foxburrow/qwenimage_vae.hpp"
#include "foxburrow/safetensors.hpp"
#include "foxburrow/state_dict_loader.hpp"
#include "foxburrow/t5_tokenizer.hpp"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/torch.h>

#include <spdlog/spdlog.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace {

const std::string kDir    = "/home/makefoxbot/dev/foxburrow-cpp/models/anima/";
const std::string kAssets = "/home/makefoxbot/dev/foxburrow-cpp/assets/";

// Wan2.1 per-channel latent normalization (16 ch), latent_formats.Wan21 (scale_factor=1.0).
// DiT works in the normalized z-space; the VAE wants the raw latent:
//   process_out (DiT -> VAE):  x_vae = z * std + mean
const std::vector<float> kLatMean = {
    -0.7571f, -0.7089f, -0.9113f,  0.1075f, -0.1745f,  0.9653f, -0.1517f,  1.5508f,
     0.4134f, -0.0715f,  0.5517f, -0.3632f, -0.1922f, -0.9497f,  0.2503f, -0.2921f};
const std::vector<float> kLatStd = {
     2.8184f,  1.4541f,  2.3275f,  2.6558f,  1.2196f,  1.7708f,  2.6052f,  2.0743f,
     3.2687f,  2.1526f,  2.8652f,  1.5579f,  1.6382f,  1.1253f,  2.8251f,  1.9160f};

double time_snr_shift(double a, double t) { return a * t / (1.0 + (a - 1.0) * t); }

// Rectified-flow SGM-uniform schedule for ModelSamplingDiscreteFlow(shift=3.0, multiplier=1.0).
// Mirrors ComfyUI normal_scheduler(sgm=True): timesteps = linspace(1.0, sigma_min, steps+1)[:-1],
// sigmas = time_snr_shift(3, t) for each, then a trailing 0.0. (multiplier=1.0 => the DiT is fed
// t == sigma directly.)
std::vector<double> make_sigmas(int steps) {
    const double shift   = 3.0;
    const double t_start = 1.0;                          // timestep(sigma_max)=sigma_max=1.0
    const double t_end   = time_snr_shift(shift, 0.001); // timestep(sigma_min)=sigma_min
    std::vector<double> sig;
    sig.reserve(steps + 1);
    for (int i = 0; i < steps; ++i) {
        const double t = t_start + (t_end - t_start) * static_cast<double>(i) / steps;
        sig.push_back(time_snr_shift(shift, t));
    }
    sig.push_back(0.0);
    return sig;
}

void write_ppm(const std::string& path, const torch::Tensor& rgb_u8) {
    TORCH_CHECK(rgb_u8.dim() == 3 && rgb_u8.size(2) == 3, "PPM expects [H,W,3]");
    TORCH_CHECK(rgb_u8.scalar_type() == torch::kByte, "PPM expects uint8");
    const int H = rgb_u8.size(0), W = rgb_u8.size(1);
    auto c = rgb_u8.contiguous();
    FILE* f = std::fopen(path.c_str(), "wb");
    TORCH_CHECK(f, "cannot open ", path);
    std::fprintf(f, "P6\n%d %d\n255\n", W, H);
    std::fwrite(c.data_ptr<uint8_t>(), 1, static_cast<size_t>(H) * W * 3, f);
    std::fclose(f);
}

// Generic resident load: copy every named parameter from `file` (under `prefix`) into GPU
// storage of `dtype`. Non-float tensors keep their file dtype. Reports missing keys.
int load_resident(torch::nn::Module& m, foxburrow::SafetensorsFile& file,
                  const std::string& prefix, torch::Device device, c10::ScalarType dtype) {
    torch::NoGradGuard ng;
    int n = 0, miss = 0;
    for (auto& kv : m.named_parameters(/*recurse=*/true)) {
        const std::string fkey = prefix + kv.key();
        auto entry = file.get(fkey);
        if (!entry) { spdlog::warn("missing: {}", fkey); ++miss; continue; }
        auto cpu = file.materialize(fkey);
        const auto tdt = at::isFloatingType(cpu.scalar_type()) ? dtype : cpu.scalar_type();
        std::vector<int64_t> sizes(entry->shape.begin(), entry->shape.end());
        kv.value().set_data(at::empty(sizes, at::TensorOptions().device(device).dtype(tdt)));
        kv.value().data().copy_(cpu.to(tdt), /*non_blocking=*/true);
        ++n;
    }
    for (auto& kv : m.named_buffers(/*recurse=*/true)) {
        const std::string fkey = prefix + kv.key();
        auto entry = file.get(fkey);
        if (!entry) continue;   // rope tables etc. are computed, not stored
        auto cpu = file.materialize(fkey);
        kv.value().set_data(cpu.to(device));
    }
    c10::cuda::CUDAGuard g(device);
    torch::cuda::synchronize(device.index());
    if (miss) spdlog::warn("{} missing params under '{}'", miss, prefix);
    return n;
}

}  // namespace

int main(int argc, char** argv) {
    spdlog::set_level(spdlog::level::info);

    const std::string prompt = (argc > 1) ? argv[1]
        : "masterpiece, best quality, anthro fox, detailed fur, sitting in a sunlit forest, safe";
    const int    steps = (argc > 2) ? std::atoi(argv[2]) : 30;
    const double cfg   = (argc > 3) ? std::atof(argv[3]) : 4.0;
    const int    seed  = (argc > 4) ? std::atoi(argv[4]) : 42;
    const std::string neg = (argc > 5) ? argv[5]
        : "worst quality, low quality, blurry, jpeg artifacts, watermark, signature";

    const int side = 1024;
    const int Hlat = side / 8, Wlat = side / 8;

    spdlog::info("anima test: prompt='{}' steps={} cfg={} seed={} {}x{}",
                 prompt, steps, cfg, seed, side, side);

    torch::Device device(torch::kCUDA, /*4070S on Silver (11.6G free; 5080 is busy with prod)*/0);
    c10::cuda::CUDAGuard guard(device);
    torch::manual_seed(seed);
    torch::cuda::manual_seed(seed);
    torch::NoGradGuard ng;

    // ANIMA_VAE_TEST: encode a synthetic spatially-structured image and decode it.
    // A correct VAE reconstructs it; texture-out means the VAE's spatial path is broken
    // (the constant-latent probe can't catch that). Fast — skips the DiT.
    if (std::getenv("ANIMA_VAE_TEST")) {
        using namespace torch::indexing;
        foxburrow::QwenImageVAE vae;
        auto vfile = foxburrow::SafetensorsFile::open(kDir + "qwen_image_vae.safetensors");
        vae->load(*vfile, device, torch::kFloat32);
        const int S = 512;
        auto opt = torch::TensorOptions().dtype(torch::kFloat32).device(device);
        auto xr = torch::linspace(-1, 1, S, opt).view({1, 1, 1, S}).expand({1, 1, S, S});
        auto yr = torch::linspace(-1, 1, S, opt).view({1, 1, S, 1}).expand({1, 1, S, S});
        auto Bc = torch::zeros({1, 1, S, S}, opt);
        auto img0 = torch::cat({xr, yr, Bc}, 1).contiguous();
        img0.index_put_({0, Slice(), Slice(S / 4, 3 * S / 4), Slice(S / 4, 3 * S / 4)}, 0.9);
        auto z = vae->encode(img0);
        spdlog::info("VAE roundtrip: img {}x{} -> z [{},{},{},{}] (z std {:.3f})",
                     S, S, z.size(0), z.size(1), z.size(2), z.size(3), z.std().item<float>());
        auto rec = vae->decode(z);
        auto save = [&](const torch::Tensor& im, const std::string& p) {
            auto t = ((im.clamp(-1.0, 1.0) + 1.0) * 127.5).clamp(0.0, 255.0).to(torch::kByte)
                         .cpu().squeeze(0).permute({1, 2, 0}).contiguous();
            write_ppm(p + ".ppm", t);
            std::system(("magick " + p + ".ppm " + p + ".png").c_str());
        };
        save(img0, "/tmp/anima_vae_in");
        save(rec, "/tmp/anima_vae_out");
        spdlog::info("wrote /tmp/anima_vae_in.png + /tmp/anima_vae_out.png");
        return 0;
    }

    // ANIMA_DECODE_REF: decode the python-reference latent (ref_latent.bin) with the C++ VAE.
    if (std::getenv("ANIMA_DECODE_REF")) {
        const std::string T = "/home/makefoxbot/.claude/jobs/bce18aaf/tmp/";
        std::vector<float> buf(1 * 16 * 128 * 128);
        { FILE* f = std::fopen((T + "ref_latent.bin").c_str(), "rb"); TORCH_CHECK(f, "ref_latent"); (void)std::fread(buf.data(), sizeof(float), buf.size(), f); std::fclose(f); }
        auto z = torch::from_blob(buf.data(), {1, 16, 128, 128}, torch::kFloat32).clone().to(device);
        auto mean = torch::tensor(kLatMean, torch::TensorOptions().dtype(torch::kFloat32).device(device)).reshape({1, 16, 1, 1});
        auto std  = torch::tensor(kLatStd, torch::TensorOptions().dtype(torch::kFloat32).device(device)).reshape({1, 16, 1, 1});
        auto z_vae = z * std + mean;
        foxburrow::QwenImageVAE vae;
        auto vfile = foxburrow::SafetensorsFile::open(kDir + "qwen_image_vae.safetensors");
        vae->load(*vfile, device, torch::kFloat32);
        auto img = vae->decode(z_vae);
        img = ((img.clamp(-1.0, 1.0) + 1.0) * 127.5).clamp(0.0, 255.0).to(torch::kByte).cpu().squeeze(0).permute({1, 2, 0}).contiguous();
        write_ppm("/tmp/anima_refgen.ppm", img);
        std::system("magick /tmp/anima_refgen.ppm /tmp/anima_refgen.png");
        spdlog::info("decoded python-ref latent -> /tmp/anima_refgen.png");
        return 0;
    }

    // ANIMA_REF_TEST: load fixed inputs saved by anima_ref.py, run the DiT (fp32,
    // ANIMA_DUMP=1 dumps ctx/tok/blk0), dump velocity -> compare vs the python ref.
    if (std::getenv("ANIMA_REF_TEST")) {
        const std::string T = "/home/makefoxbot/.claude/jobs/bce18aaf/tmp/";
        auto readf = [&](const std::string& n, std::vector<int64_t> shape) {
            int64_t numel = 1; for (auto d : shape) numel *= d;
            std::vector<float> buf(numel);
            FILE* f = std::fopen((T + n).c_str(), "rb"); TORCH_CHECK(f, "open ", n);
            (void)std::fread(buf.data(), sizeof(float), numel, f); std::fclose(f);
            return torch::from_blob(buf.data(), shape, torch::kFloat32).clone().to(device);
        };
        auto x = readf("x.bin", {1, 16, 32, 32});
        auto sigma = readf("sigma.bin", {1});
        auto qh = readf("qwen.bin", {1, 8, 1024});
        std::vector<int64_t> ibuf(10);
        { FILE* f = std::fopen((T + "t5.bin").c_str(), "rb"); (void)std::fread(ibuf.data(), sizeof(int64_t), 10, f); std::fclose(f); }
        auto t5 = torch::from_blob(ibuf.data(), {1, 10}, torch::kInt64).clone().to(device);

        foxburrow::AnimaDiT dit;
        auto dfile = foxburrow::SafetensorsFile::open(kDir + "iLikeFurries_v40Anima.safetensors");
        load_resident(*dit, *dfile, "model.diffusion_model.", device, torch::kFloat32);
        auto vel = dit->forward(x, sigma, qh, t5, torch::Tensor{});
        auto vc = vel.to(torch::kFloat32).cpu().contiguous();
        FILE* f = std::fopen((T + "cpp_vel.bin").c_str(), "wb");
        std::fwrite(vc.data_ptr<float>(), sizeof(float), vc.numel(), f); std::fclose(f);
        spdlog::info("REF_TEST: vel std {:.4f} mean {:.4f}", vel.std().item<float>(), vel.mean().item<float>());
        return 0;
    }

    // ---- Tokenizers ----
    auto qtok = foxburrow::Qwen3Tokenizer::load(kAssets + "qwen3_tokenizer/tokenizer.json");
    auto ttok = foxburrow::T5Tokenizer::load(kAssets + "t5_tokenizer/tokenizer.json");

    auto to_ids = [&](const std::vector<std::int64_t>& v) {
        return torch::tensor(v, torch::TensorOptions().dtype(torch::kInt64))
                   .reshape({1, static_cast<long>(v.size())}).to(device);
    };
    // Qwen: RAW encode (no chat template, no BOS). T5: unigram + trailing </s>.
    auto qids_pos = to_ids(qtok.encode(prompt));
    auto qids_neg = to_ids(qtok.encode(neg));
    auto t5_pos   = to_ids(ttok.encode(prompt));
    auto t5_neg   = to_ids(ttok.encode(neg));
    spdlog::info("tokens: qwen pos={} neg={} | t5 pos={} neg={}",
                 qids_pos.size(1), qids_neg.size(1), t5_pos.size(1), t5_neg.size(1));

    // ---- Qwen3-0.6B (resident) ----
    auto qfile = foxburrow::SafetensorsFile::open(kDir + "qwen_3_06b_base.safetensors");
    foxburrow::Qwen3Model qwen(
        /*vocab=*/151936, /*hidden=*/1024, /*num_layers=*/28,
        /*num_heads=*/16, /*num_kv=*/8, /*head_dim=*/128,
        /*intermediate=*/3072, /*rope_theta=*/1000000.0, /*max_pos=*/40960);
    load_resident(*qwen, *qfile, "model.", device, torch::kBFloat16);
    // encode_penultimate == last decoder-layer hidden state WITHOUT the final norm
    //   == ComfyUI Anima layer="last", layer_norm_hidden_state=False.
    // Anima uses the qwen LAST hidden state WITH the final RMSNorm applied (validated cos>0.9998
    // vs transformers last_hidden_state). encode_penultimate returns the pre-final-norm output, so
    // apply norm here.
    auto qh_pos = qwen->norm->forward(qwen->encode_penultimate(qids_pos));   // [1, Nq, 1024]
    auto qh_neg = qwen->norm->forward(qwen->encode_penultimate(qids_neg));
    if (std::getenv("ANIMA_DUMP_QWEN")) {
        const std::string T = "/home/makefoxbot/.claude/jobs/bce18aaf/tmp/";
        auto qi = qids_pos.to(torch::kInt64).cpu().contiguous();
        { FILE* f = std::fopen((T + "cpp_qids.bin").c_str(), "wb"); std::fwrite(qi.data_ptr<int64_t>(), sizeof(int64_t), qi.numel(), f); std::fclose(f); }
        auto qhh = qh_pos.to(torch::kFloat32).cpu().contiguous();
        { FILE* f = std::fopen((T + "cpp_qh.bin").c_str(), "wb"); std::fwrite(qhh.data_ptr<float>(), sizeof(float), qhh.numel(), f); std::fclose(f); }
        spdlog::info("dumped cpp qwen: ids={} hidden=[{},{},{}] std={:.4f}", qi.numel(), qh_pos.size(0), qh_pos.size(1), qh_pos.size(2), qh_pos.std().item<float>());
    }
    qwen = nullptr;                                      // free the encoder VRAM
    spdlog::info("qwen hidden: pos=[{},{},{}]", qh_pos.size(0), qh_pos.size(1), qh_pos.size(2));

    // ---- Anima DiT (resident, bf16) ----
    foxburrow::AnimaDiT dit;
    auto dfile = foxburrow::SafetensorsFile::open(kDir + "iLikeFurries_v40Anima.safetensors");
    // fp32 residual: this DiT's stream reaches ~1e3 and loses coherence in bf16 (ComfyUI keeps it fp32).
    const auto dit_dtype = std::getenv("ANIMA_BF16") ? torch::kBFloat16 : torch::kFloat32;
    int nd = load_resident(*dit, *dfile, "model.diffusion_model.", device, dit_dtype);
    spdlog::info("anima dit: {} params resident", nd);

    // ---- Sample (rectified flow + CFG) ----
    auto sig = make_sigmas(steps);
    spdlog::info("schedule: sigma[0]={:.4f} sigma[{}]={:.5f} -> 0", sig.front(), steps - 1, sig[steps - 1]);

    auto x = torch::randn({1, 16, Hlat, Wlat},
                          torch::TensorOptions().dtype(torch::kFloat32).device(device));
    auto t5w = torch::Tensor{};   // weights = 1.0 (v1: no prompt weighting)
    auto sample_t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < steps; ++i) {
        auto s = torch::full({1}, sig[i], torch::TensorOptions().dtype(torch::kFloat32).device(device));
        // NOTE: reconcile these two calls with the final AnimaDiT::forward signature.
        auto v_c = dit->forward(x, s, qh_pos, t5_pos, t5w);   // [1,16,H,W] velocity
        auto v_u = dit->forward(x, s, qh_neg, t5_neg, t5w);
        auto v   = v_u + cfg * (v_c - v_u);
        x = x + static_cast<float>(sig[i + 1] - sig[i]) * v;
        if (i % 5 == 0 || i == steps - 1)
            spdlog::info("step {:2d}/{}  sigma {:.4f}->{:.4f}", i, steps, sig[i], sig[i + 1]);
    }
    spdlog::info("sampled {} steps in {} ms", steps,
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - sample_t0).count());
    dit = nullptr;   // free DiT VRAM before decode

    // ---- Wan2.1 latent un-normalize (process_out) -> raw VAE latent ----
    auto mean = torch::tensor(kLatMean, torch::TensorOptions().dtype(torch::kFloat32).device(device))
                    .reshape({1, 16, 1, 1});
    auto std  = torch::tensor(kLatStd, torch::TensorOptions().dtype(torch::kFloat32).device(device))
                    .reshape({1, 16, 1, 1});
    auto z_vae = (x.to(torch::kFloat32) * std + mean);

    // DIAG: sampled latent per-channel stats (normalized z-space). If the DiT is
    // healthy, a denoised z should be O(1) per channel (mean ~0, std ~1); wild or
    // near-constant values point at the DiT rather than the VAE.
    {
        auto xf = x.to(torch::kFloat32);
        auto cm = xf.mean({0, 2, 3});   // [16]
        auto cs = xf.std(/*dim=*/std::vector<int64_t>{0, 2, 3}, /*unbiased=*/false);
        spdlog::info("DIAG latent z: global mean={:.3f} std={:.3f}",
                     xf.mean().item<float>(), xf.std().item<float>());
        auto cmc = cm.cpu(), csc = cs.cpu();
        std::string s;
        for (int i = 0; i < 16; ++i)
            s += "(" + std::to_string(cmc[i].item<float>()).substr(0,6) + "/"
                     + std::to_string(csc[i].item<float>()).substr(0,5) + ") ";
        spdlog::info("DIAG per-ch mean/std: {}", s);
    }

    // ---- VAE decode ----
    foxburrow::QwenImageVAE vae;
    auto vfile = foxburrow::SafetensorsFile::open(kDir + "qwen_image_vae.safetensors");
    vae->load(*vfile, device, torch::kFloat32);

    // DIAG: VAE sanity probe — decode a spatially-CONSTANT latent (== per-channel
    // mean). A correct VAE renders this as a smooth, near-uniform image; if THIS
    // comes out textured, the VAE decode is the culprit, not the DiT.
    {
        auto probe = mean.expand({1, 16, Hlat, Wlat}).contiguous();
        auto pimg = vae->decode(probe);
        pimg = ((pimg.clamp(-1.0, 1.0) + 1.0) * 127.5).clamp(0.0, 255.0).to(torch::kByte).cpu();
        pimg = pimg.squeeze(0).permute({1, 2, 0}).contiguous();
        write_ppm("/tmp/anima_vae_probe.ppm", pimg);
        std::system("magick /tmp/anima_vae_probe.ppm /tmp/anima_vae_probe.png");
        spdlog::info("DIAG wrote VAE constant-latent probe -> /tmp/anima_vae_probe.png");
    }

    auto dec_t0 = std::chrono::steady_clock::now();
    auto img = vae->decode(z_vae);   // [1,3,H,W] in ~[-1,1]
    spdlog::info("vae decode [{},{},{},{}] in {} ms", img.size(0), img.size(1), img.size(2), img.size(3),
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - dec_t0).count());

    // ---- Save ----
    img = ((img.clamp(-1.0, 1.0) + 1.0) * 127.5).clamp(0.0, 255.0).to(torch::kByte).cpu();
    img = img.squeeze(0).permute({1, 2, 0}).contiguous();   // [H,W,3]
    const std::string ppm = "/tmp/anima_test.ppm", png = "/tmp/anima_test.png";
    write_ppm(ppm, img);
    spdlog::info("wrote {} ({}x{})", ppm, img.size(1), img.size(0));
    if (std::system(("magick " + ppm + " " + png).c_str()) == 0)
        spdlog::info("converted -> {}", png);
    return 0;
}
