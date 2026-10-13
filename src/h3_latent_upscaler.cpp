#include "foxburrow/h3_latent_upscaler.hpp"

#include "foxburrow/safetensors.hpp"

#include <nlohmann/json.hpp>

#include <cmath>
#include <map>
#include <mutex>
#include <stdexcept>

namespace foxburrow {

namespace {

constexpr const char* kFormat = "minimax_h3_clean_latent_upscaler_v3_factorized_attention";

std::runtime_error file_error(const std::filesystem::path& path, const std::string& what) {
    return std::runtime_error("h3 latent upscaler " + path.string() + ": " + what);
}

int64_t groups_for(int64_t channels) {
    int64_t groups = std::min<int64_t>(16, channels);
    while (channels % groups) --groups;
    return groups;
}

// The architecture the file declares, checked against the limits the
// reference enforces before it builds anything from a file's metadata.
void read_config(H3LatentUpscaler& model, const std::filesystem::path& path, const SafetensorsFile& file) {
    const auto& outer = file.metadata();
    const auto found = outer.find("metadata");
    if (found == outer.end()) throw file_error(path, "has no upscaler metadata");
    nlohmann::json metadata;
    try {
        metadata = nlohmann::json::parse(found->second);
    } catch (const nlohmann::json::exception&) {
        throw file_error(path, "has metadata that is not JSON");
    }
    if (metadata.value("format", std::string()) != kFormat)
        throw file_error(path, "is not in the format '" + std::string(kFormat) + "'");
    const auto field = [&](const char* group, const char* name, int64_t maximum) {
        if (!metadata.contains(group) || !metadata[group].contains(name) || !metadata[group][name].is_number_integer())
            throw file_error(path, std::string("metadata lacks ") + group + "." + name);
        const auto value = metadata[group][name].get<int64_t>();
        if (value < 1 || value > maximum)
            throw file_error(path, std::string(group) + "." + name + " is out of range");
        return value;
    };
    model.in_channels = field("base_config", "in_channels", 24);
    model.hidden_channels = field("base_config", "hidden_channels", 1024);
    model.num_blocks = field("base_config", "num_blocks", 64);
    model.refine_channels = field("base_config", "refine_channels", 1024);
    model.refine_blocks = field("base_config", "refine_blocks", 64);
    model.temporal_kernel = field("base_config", "temporal_kernel", 9);
    model.width = field("config", "width", 1024);
    model.blocks = field("config", "blocks", 64);
    model.heads = field("config", "heads", 64);
    model.window = field("config", "window", 64);
    model.mlp_ratio = field("config", "mlp_ratio", 8);
    if (model.in_channels != 24) throw file_error(path, "is not for H3's 24-channel video latent");
    if (model.temporal_kernel % 2 != 1) throw file_error(path, "has an even temporal kernel");
    if (model.width % model.heads) throw file_error(path, "has an attention width its heads do not divide");
}

std::shared_ptr<const H3LatentUpscaler> read_host(const std::filesystem::path& path) {
    const auto file = SafetensorsFile::open(path);
    auto model = std::make_shared<H3LatentUpscaler>();
    read_config(*model, path, *file);
    for (const auto& key : file->keys())
        model->weights.emplace(key, file->materialize(key).to(torch::kFloat32).contiguous().clone());
    return model;
}

// Every tensor read through here, so a file that lacks one says which.
struct Reader {
    const H3LatentUpscaler& model;
    const torch::Tensor& operator()(const std::string& key) const {
        const auto found = model.weights.find(key);
        if (found == model.weights.end())
            throw std::runtime_error("h3 latent upscaler: the file has no tensor '" + key + "'");
        return found->second;
    }
};

torch::Tensor conv3d(const Reader& w, const torch::Tensor& x, const std::string& name,
                     std::vector<int64_t> padding, std::vector<int64_t> dilation = {1, 1, 1}, int64_t groups = 1) {
    return torch::conv3d(x, w(name + ".weight"), w(name + ".bias"), std::vector<int64_t>{1, 1, 1},
                         padding, dilation, groups);
}

torch::Tensor group_norm(const Reader& w, const torch::Tensor& x, int64_t groups, const std::string& name) {
    return torch::group_norm(x, groups, w(name + ".weight"), w(name + ".bias"), 1e-6);
}

torch::Tensor layer_norm(const Reader& w, const torch::Tensor& x, const std::string& name) {
    return torch::layer_norm(x, {x.size(-1)}, w(name + ".weight"), w(name + ".bias"), 1e-6);
}

// [B, C, T, H, W] -> [B, C, T, 2H, 2W], each latent frame resized on its own.
torch::Tensor spatial_bilinear_2x(const torch::Tensor& x) {
    const auto b = x.size(0), c = x.size(1), t = x.size(2), h = x.size(3), wd = x.size(4);
    auto frames = x.permute({0, 2, 1, 3, 4}).reshape({b * t, c, h, wd});
    frames = torch::upsample_bilinear2d(frames, std::vector<int64_t>{h * 2, wd * 2}, false);
    return frames.view({b, t, c, h * 2, wd * 2}).permute({0, 2, 1, 3, 4});
}

// [B, C*4, T, H, W] -> [B, C, T, 2H, 2W]
torch::Tensor spatial_pixel_shuffle_2x(const torch::Tensor& x, int64_t out_channels) {
    const auto b = x.size(0), t = x.size(2), h = x.size(3), wd = x.size(4);
    if (x.size(1) != out_channels * 4) throw std::logic_error("h3 latent upscaler: pixel shuffle channel count");
    return x.view({b, out_channels, 2, 2, t, h, wd}).permute({0, 1, 4, 5, 2, 6, 3})
            .reshape({b, out_channels, t, h * 2, wd * 2});
}

torch::Tensor residual_block(const Reader& w, const torch::Tensor& x, const std::string& name,
                             int64_t channels, int64_t temporal_kernel, int64_t spatial_dilation) {
    const std::vector<int64_t> padding{temporal_kernel / 2, spatial_dilation, spatial_dilation};
    const std::vector<int64_t> dilation{1, spatial_dilation, spatial_dilation};
    const auto groups = groups_for(channels);
    auto residual = conv3d(w, torch::silu(group_norm(w, x, groups, name + ".norm1")), name + ".conv1", padding, dilation);
    residual = conv3d(w, torch::silu(group_norm(w, residual, groups, name + ".norm2")), name + ".conv2", padding, dilation);
    return x + residual;
}

// torch.nn.MultiheadAttention (batch_first, self-attention) on [N, L, C].
torch::Tensor self_attention(const Reader& w, const torch::Tensor& tokens, const std::string& name, int64_t heads) {
    const auto n = tokens.size(0), length = tokens.size(1), channels = tokens.size(2);
    auto qkv = torch::linear(tokens, w(name + ".in_proj_weight"), w(name + ".in_proj_bias"))
                   .view({n, length, 3, heads, channels / heads}).permute({2, 0, 3, 1, 4});
    // Written out (the sequences are a window or a clip's latent frames, tens
    // of tokens): the library's fused attention has no Meta kernel, and the
    // stage plan runs this forward on Meta tensors.
    const double scale = 1.0 / std::sqrt(static_cast<double>(channels / heads));
    auto out = torch::matmul(torch::softmax(torch::matmul(qkv[0], qkv[1].transpose(-2, -1)) * scale, -1), qkv[2]);
    out = out.permute({0, 2, 1, 3}).reshape({n, length, channels});
    return torch::linear(out, w(name + ".out_proj.weight"), w(name + ".out_proj.bias"));
}

// Attention inside window x window tiles of every latent frame; odd blocks
// shift the tiling by half a window.
torch::Tensor windowed_spatial(const Reader& w, torch::Tensor x, const std::string& name,
                               int64_t heads, int64_t window, int64_t shift) {
    const auto batch = x.size(0), channels = x.size(1), frames = x.size(2), height = x.size(3), width = x.size(4);
    if (shift) x = torch::constant_pad_nd(x, std::vector<int64_t>{shift, 0, shift, 0});
    const auto padded_height = x.size(3), padded_width = x.size(4);
    x = torch::constant_pad_nd(x, std::vector<int64_t>{0, (window - padded_width % window) % window,
                                                       0, (window - padded_height % window) % window});
    const auto full_height = x.size(3), full_width = x.size(4);
    auto tokens = x.permute({0, 2, 3, 4, 1})
                      .reshape({batch * frames, full_height / window, window, full_width / window, window, channels})
                      .permute({0, 1, 3, 2, 4, 5}).reshape({-1, window * window, channels});
    tokens = tokens + self_attention(w, layer_norm(w, tokens, name + ".spatial_norm"), name + ".spatial", heads);
    x = tokens.reshape({batch * frames, full_height / window, full_width / window, window, window, channels})
            .permute({0, 1, 3, 2, 4, 5}).reshape({batch, frames, full_height, full_width, channels})
            .permute({0, 4, 1, 2, 3});
    x = x.slice(3, 0, padded_height).slice(4, 0, padded_width);
    if (shift) return x.slice(3, shift, shift + height).slice(4, shift, shift + width);
    return x.slice(3, 0, height).slice(4, 0, width);
}

torch::Tensor factorized_block(const Reader& w, torch::Tensor x, const std::string& name,
                               const H3LatentUpscaler& model, bool shifted) {
    x = windowed_spatial(w, x, name, model.heads, model.window, shifted ? model.window / 2 : 0);
    const auto batch = x.size(0), channels = x.size(1), frames = x.size(2), height = x.size(3), width = x.size(4);
    // Attention along time, every latent position on its own.
    auto tokens = x.permute({0, 3, 4, 2, 1}).reshape({batch * height * width, frames, channels});
    tokens = tokens + self_attention(w, layer_norm(w, tokens, name + ".temporal_norm"), name + ".temporal", model.heads);
    x = tokens.reshape({batch, height, width, frames, channels}).permute({0, 4, 3, 1, 2});
    x = x + conv3d(w, torch::silu(group_norm(w, x, 1, name + ".local_norm")), name + ".local", {1, 1, 1}, {1, 1, 1}, channels);
    auto last = x.permute({0, 2, 3, 4, 1});
    auto mlp = torch::linear(layer_norm(w, last, name + ".mlp_norm"), w(name + ".mlp.0.weight"), w(name + ".mlp.0.bias"));
    mlp = torch::linear(torch::gelu(mlp), w(name + ".mlp.2.weight"), w(name + ".mlp.2.bias"));
    return x + mlp.permute({0, 4, 1, 2, 3});
}

}  // namespace

std::size_t H3LatentUpscaler::bytes() const {
    std::size_t total = 0;
    for (const auto& [key, tensor] : weights) total += tensor.nbytes();
    return total;
}

std::shared_ptr<const H3LatentUpscaler> H3LatentUpscaler::load(const std::filesystem::path& path,
                                                               torch::Device device) {
    struct Cached {
        std::uintmax_t size = 0;
        std::filesystem::file_time_type written;
        std::shared_ptr<const H3LatentUpscaler> host;
    };
    static std::mutex mutex;
    static std::map<std::string, Cached> cache;
    std::shared_ptr<const H3LatentUpscaler> host;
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
    auto model = std::make_shared<H3LatentUpscaler>(*host);
    for (auto& [key, tensor] : model->weights) tensor = tensor.to(device);
    return model;
}

torch::Tensor H3LatentUpscaler::forward(const torch::Tensor& low) const {
    if (low.dim() != 5 || low.size(1) != in_channels)
        throw std::logic_error("h3 latent upscaler: expected a [B, 24, T, H, W] video latent");
    const Reader w{*this};
    const std::vector<int64_t> temporal_padding{temporal_kernel / 2, 1, 1};
    const auto bilinear = spatial_bilinear_2x(low);

    // The convolution stack: features at the low size, shuffled up, refined
    // beside the bilinear resize.
    static constexpr int64_t kDilations[] = {1, 2, 1, 3};
    auto features = conv3d(w, low, "base.low_stem", temporal_padding);
    for (int64_t i = 0; i < num_blocks; ++i)
        features = residual_block(w, features, "base.low_blocks." + std::to_string(i), hidden_channels,
                                  temporal_kernel, kDilations[i % 4]);
    features = conv3d(w, torch::silu(group_norm(w, features, groups_for(hidden_channels), "base.low_norm")),
                      "base.to_high", temporal_padding);
    features = spatial_pixel_shuffle_2x(features, refine_channels);
    features = conv3d(w, torch::cat({features, bilinear}, 1), "base.refine_stem", temporal_padding);
    for (int64_t i = 0; i < refine_blocks; ++i)
        features = residual_block(w, features, "base.refine_blocks." + std::to_string(i), refine_channels,
                                  temporal_kernel, 1);
    auto out = bilinear + conv3d(w, torch::silu(group_norm(w, features, groups_for(refine_channels), "base.out_norm")),
                                 "base.out", temporal_padding);

    // The attention stack, at the low size, adds its own shuffled-up delta.
    auto x = conv3d(w, low, "stem", {1, 1, 1});
    for (int64_t i = 0; i < blocks; ++i)
        x = factorized_block(w, x, "blocks." + std::to_string(i), *this, i % 2 == 1);
    const auto delta = conv3d(w, torch::silu(group_norm(w, x, 1, "norm")), "to_delta", {1, 1, 1});
    return out + spatial_pixel_shuffle_2x(delta, in_channels);
}

}  // namespace foxburrow
