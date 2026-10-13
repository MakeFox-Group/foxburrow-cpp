#include "foxburrow/ltx_latent_upsampler.hpp"

#include "foxburrow/safetensors.hpp"

#include <nlohmann/json.hpp>

#include <map>
#include <mutex>
#include <stdexcept>

namespace foxburrow {

namespace {

std::runtime_error file_error(const std::filesystem::path& path, const std::string& what) {
    return std::runtime_error("ltx latent upsampler " + path.string() + ": " + what);
}

// Only the one architecture the 2x spatial files have is built: 3-D
// convolutions, spatial upsampling by a plain pixel shuffle, no temporal one.
void read_config(LtxLatentUpsampler& model, const std::filesystem::path& path, const SafetensorsFile& file) {
    const auto& outer = file.metadata();
    const auto found = outer.find("config");
    if (found == outer.end()) throw file_error(path, "has no config metadata");
    nlohmann::json config;
    try {
        config = nlohmann::json::parse(found->second);
    } catch (const nlohmann::json::exception&) {
        throw file_error(path, "has a config that is not JSON");
    }
    if (config.value("_class_name", std::string()) != "LatentUpsampler")
        throw file_error(path, "is not a LatentUpsampler");
    if (config.value("dims", 0) != 3 || !config.value("spatial_upsample", false) ||
        config.value("temporal_upsample", true) || config.value("rational_resampler", true) ||
        config.value("spatial_scale", 0.0) != 2.0)
        throw file_error(path, "is not a 2x spatial upsampler of 3-D convolutions");
    model.in_channels = config.value("in_channels", int64_t{0});
    model.mid_channels = config.value("mid_channels", int64_t{0});
    model.blocks_per_stage = config.value("num_blocks_per_stage", int64_t{0});
    if (model.in_channels != 128) throw file_error(path, "is not for LTX's 128-channel latent");
    if (model.mid_channels < 32 || model.mid_channels > 4096 || model.mid_channels % 32)
        throw file_error(path, "has a channel count out of range");
    if (model.blocks_per_stage < 1 || model.blocks_per_stage > 64)
        throw file_error(path, "has a block count out of range");
}

std::shared_ptr<const LtxLatentUpsampler> read_host(const std::filesystem::path& path) {
    const auto file = SafetensorsFile::open(path);
    auto model = std::make_shared<LtxLatentUpsampler>();
    read_config(*model, path, *file);
    for (const auto& key : file->keys())
        model->weights.emplace(key, file->materialize(key).contiguous().clone());
    return model;
}

struct Reader {
    const LtxLatentUpsampler& model;
    const torch::Tensor& operator()(const std::string& key) const {
        const auto found = model.weights.find(key);
        if (found == model.weights.end())
            throw std::runtime_error("ltx latent upsampler: the file has no tensor '" + key + "'");
        return found->second;
    }
};

torch::Tensor conv3d(const Reader& w, const torch::Tensor& x, const std::string& name) {
    return torch::conv3d(x, w(name + ".weight"), w(name + ".bias"), std::vector<int64_t>{1, 1, 1},
                         std::vector<int64_t>{1, 1, 1});
}

torch::Tensor group_norm(const Reader& w, const torch::Tensor& x, const std::string& name) {
    return torch::group_norm(x, 32, w(name + ".weight"), w(name + ".bias"), 1e-5);
}

torch::Tensor res_block(const Reader& w, const torch::Tensor& x, const std::string& name) {
    auto y = torch::silu(group_norm(w, conv3d(w, x, name + ".conv1"), name + ".norm1"));
    y = group_norm(w, conv3d(w, y, name + ".conv2"), name + ".norm2");
    return torch::silu(y + x);
}

}  // namespace

std::size_t LtxLatentUpsampler::bytes() const {
    std::size_t total = 0;
    for (const auto& [key, tensor] : weights) total += tensor.nbytes();
    return total;
}

std::shared_ptr<const LtxLatentUpsampler> LtxLatentUpsampler::load(const std::filesystem::path& path,
                                                                 torch::Device device, c10::ScalarType dtype) {
    struct Cached {
        std::uintmax_t size = 0;
        std::filesystem::file_time_type written;
        std::shared_ptr<const LtxLatentUpsampler> host;
    };
    static std::mutex mutex;
    static std::map<std::string, Cached> cache;
    std::shared_ptr<const LtxLatentUpsampler> host;
    {
        std::lock_guard lock(mutex);
        std::error_code error;
        const auto size = std::filesystem::file_size(path, error);
        if (error) throw file_error(path, "cannot be read (" + error.message() + ")");
        const auto written = std::filesystem::last_write_time(path, error);
        if (error) throw file_error(path, "cannot be read (" + error.message() + ")");
        auto& slot = cache[path.string()];
        if (!slot.host || slot.size != size || slot.written != written) {
            slot.host = read_host(path);
            slot.size = size;
            slot.written = written;
        }
        host = slot.host;
    }
    auto model = std::make_shared<LtxLatentUpsampler>(*host);
    for (auto& [key, tensor] : model->weights) tensor = tensor.to(device, dtype);
    return model;
}

torch::Tensor LtxLatentUpsampler::forward(const torch::Tensor& latent) const {
    if (latent.dim() != 5 || latent.size(1) != in_channels)
        throw std::logic_error("ltx latent upsampler: expected a [B, 128, T, H, W] latent");
    const Reader w{*this};
    const auto b = latent.size(0), frames = latent.size(2), h = latent.size(3), wd = latent.size(4);
    auto x = torch::silu(group_norm(w, conv3d(w, latent, "initial_conv"), "initial_norm"));
    for (int64_t i = 0; i < blocks_per_stage; ++i) x = res_block(w, x, "res_blocks." + std::to_string(i));
    // Each frame on its own: into four times the channels, shuffled to twice
    // the height and width.
    x = x.permute({0, 2, 1, 3, 4}).reshape({b * frames, mid_channels, h, wd});
    x = torch::conv2d(x, w("upsampler.0.weight"), w("upsampler.0.bias"), std::vector<int64_t>{1, 1},
                      std::vector<int64_t>{1, 1});
    x = torch::pixel_shuffle(x, 2);
    x = x.view({b, frames, mid_channels, h * 2, wd * 2}).permute({0, 2, 1, 3, 4});
    for (int64_t i = 0; i < blocks_per_stage; ++i)
        x = res_block(w, x, "post_upsample_res_blocks." + std::to_string(i));
    return conv3d(w, x, "final_conv");
}

}  // namespace foxburrow
