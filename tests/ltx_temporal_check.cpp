#include "foxburrow/card_lock.hpp"
#include "foxburrow/checksum.hpp"
#include "foxburrow/config.hpp"
#include "foxburrow/cuda_allocator.hpp"
#include "foxburrow/cuda_arena.hpp"
#include "foxburrow/ltx_vae.hpp"
#include "foxburrow/model_cache.hpp"
#include "foxburrow/model_source.hpp"
#include "foxburrow/versioned_file_cache.hpp"
#include "foxburrow/weights.hpp"
#include <boost/property_tree/ini_parser.hpp>
#include <c10/cuda/CUDAGuard.h>
#include <iostream>

int main(int argc, char** argv) {
    if (argc != 3 || std::string(argv[1]) != "--config") return 2;
    try {
        torch::NoGradGuard no_grad;
        boost::property_tree::ptree settings;
        boost::property_tree::read_ini(argv[2], settings);
        const int device = settings.get<int>("check.device");
        foxburrow::hold_card(device);   // (one process per card, before anything here makes a context)
        torch::set_num_threads(settings.get<int>("check.cpu_threads"));
        const auto config = foxburrow::load_config_from_ini(settings.get<std::string>("check.daemon_config"));
        foxburrow::ModelCache::init(config.caches);
        // (a source is read only through a verified identity: the file's version and its digest, as the
        //  registry gives the daemon one; a check tool hashes the file itself)
        const std::filesystem::path model_path = settings.get<std::string>("check.model");
        const auto version = foxburrow::FileVersion::read(model_path);
        if (!version) throw std::runtime_error("cannot stat " + model_path.string());
        const auto digest = foxburrow::sha256_file(model_path);   // ("" when the read failed or the file changed)
        if (digest.empty()) throw std::runtime_error("cannot hash " + model_path.string());
        const foxburrow::ModelSource source(foxburrow::FileContentIdentity{model_path, *version, digest});
        const auto owner = source.prepare({foxburrow::ModelFamily::LTX,
            foxburrow::ModelSubkind::LtxTae, "temporal-decode-check"},
            {{"per_channel_statistics.mean-of-means", torch::kFloat32},
             {"per_channel_statistics.std-of-means", torch::kFloat32}});
        const c10::cuda::CUDAGuard guard(device);
        fb::FbCudaAllocator::install(fb::AllocatorMode::Own);
        fb::FbCudaAllocator::set_serve_weights(true);
        fb::Arena::CarveRequest request;
        request.capacity = settings.get<std::size_t>("check.arena_mib") << 20;
        request.lanes = 1;
        request.lane_band = request.job_band = request.workspace = request.pool_reserve = std::size_t(16) << 20;
        for (const auto& result : fb::FbCudaAllocator::carve_all(request, {device}))
            TORCH_CHECK(result.ok, "cannot carve decoder validation arena");
        for (const auto type : {torch::kFloat32, torch::kFloat16, torch::kBFloat16}) {
            for (const int temporal : {1, 5}) {
                const auto pixels = torch::randn({2, 8, temporal, 3, 4},
                    torch::TensorOptions().device(torch::Device(torch::kCUDA, device)).dtype(type));
                const auto normalized = foxburrow::ltx_pixel_norm_silu(pixels);
                for (const bool causal : {false, true}) {
                    const auto first = normalized.narrow(2, 0, 1);
                    const auto expected = causal
                        ? torch::cat({first, first, normalized}, 2)
                        : torch::cat({first, normalized, normalized.narrow(2, temporal - 1, 1)}, 2);
                    const auto actual = foxburrow::ltx_pixel_norm_silu(pixels, causal ? 2 : 1, causal ? 0 : 1);
                    TORCH_CHECK(torch::equal(actual, expected), "fused temporal padding changed normalized values");
                }
            }
        }
        std::cout << "LTX fused normalization/padding parity: PASS\n";
        const auto dtype = torch::kBFloat16;
        auto weights = foxburrow::ltx_vae_host_weights(source, dtype);
        foxburrow::LtxVideoVAE model{nullptr};
        { foxburrow::ShapeModuleConstructionScope shapes; model = foxburrow::LtxVideoVAE(); }
        const auto loaded = foxburrow::restore_module_from_host(*model, weights,
            torch::Device(torch::kCPU), dtype);
        model->to(torch::Device(torch::kCUDA, device));
        TORCH_CHECK(loaded.missing.empty() && loaded.shape_mismatches.empty(), "incomplete VAE weights");
        const auto frames = settings.get<int>("check.latent_frames");
        const auto spatial = settings.get<int>("check.latent_spatial");
        torch::manual_seed(1826);
        const auto input = torch::randn({1, frames, 128, spatial, spatial},
            torch::TensorOptions().dtype(torch::kFloat32)).to(torch::Device(torch::kCUDA, device), dtype);
        const auto expected = model->decode(input).to(torch::kFloat32);
        for (const int tile : {frames / 2, frames / 3}) {
            const auto actual = model->decode_tiled(input, 0, tile).to(torch::kFloat32);
            TORCH_CHECK(actual.sizes() == expected.sizes(), "temporal output geometry changed");
            const auto delta = (actual - expected).abs();
            const auto maximum = delta.max().item<float>();
            const auto mean = delta.mean().item<float>();
            std::cout << "tile=" << tile << " max=" << maximum << " mean=" << mean << std::endl;
            TORCH_CHECK(torch::isfinite(actual).all().item<bool>() &&
                maximum <= settings.get<float>("check.max_error") &&
                mean <= settings.get<float>("check.mean_error"), "temporal decode differs from full context");
        }
        std::cout << "LTX temporal decode parity: PASS\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n'; return 1;
    }
}
