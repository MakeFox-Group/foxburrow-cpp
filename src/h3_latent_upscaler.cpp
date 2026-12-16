#include "foxburrow/plan_access.hpp"
#include "foxburrow/h3_latent_upscaler.hpp"

#include "foxburrow/safetensors.hpp"
#include "foxburrow/versioned_file_cache.hpp"

#include <nlohmann/json.hpp>

#include <cmath>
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
    return torch::layer_norm(x, {fb::raw_size(x, -1)}, w(name + ".weight"), w(name + ".bias"), 1e-6);
}

// [B, C, T, H, W] -> [B, C, T, 2H, 2W], each latent frame resized on its own.
torch::Tensor spatial_bilinear_2x(const torch::Tensor& x) {
    const auto b = fb::dim(x, 0), c = fb::dim(x, 1), t = fb::dim(x, 2), h = fb::dim(x, 3), wd = fb::dim(x, 4);
    auto frames = fb::reshape(x.permute({0, 2, 1, 3, 4}), {b * t, c, h, wd});
    frames = fb::interpolate(frames, {h * 2, wd * 2}, "bilinear");
    return fb::view(frames, {b, t, c, h * 2, wd * 2}).permute({0, 2, 1, 3, 4});
}

// [B, C*4, T, H, W] -> [B, C, T, 2H, 2W]
torch::Tensor spatial_pixel_shuffle_2x(const torch::Tensor& x, int64_t out_channels) {
    const auto b = fb::dim(x, 0), t = fb::dim(x, 2), h = fb::dim(x, 3), wd = fb::dim(x, 4);
    if (fb::raw_size(x, 1) != out_channels * 4) throw std::logic_error("h3 latent upscaler: pixel shuffle channel count");
    return fb::reshape(fb::view(x, {b, out_channels, 2, 2, t, h, wd}).permute({0, 1, 4, 5, 2, 6, 3}),
                       {b, out_channels, t, h * 2, wd * 2});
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
    const auto n = fb::dim(tokens, 0), length = fb::dim(tokens, 1);
    const auto channels = fb::raw_size(tokens, 2);   // (the model's width: a constant)
    auto qkv = fb::view(torch::linear(tokens, w(name + ".in_proj_weight"), w(name + ".in_proj_bias")),
                        {n, length, 3, heads, channels / heads}).permute({2, 0, 3, 1, 4});
    // Written out (the sequences are a window or a clip's latent frames, tens
    // of tokens): the library's fused attention has no Meta kernel, and the
    // stage plan runs this forward on Meta tensors.
    const double scale = 1.0 / std::sqrt(static_cast<double>(channels / heads));
    auto out = torch::matmul(torch::softmax(torch::matmul(qkv[0], qkv[1].transpose(-2, -1)) * scale, -1), qkv[2]);
    out = fb::reshape(out.permute({0, 2, 1, 3}), {n, length, channels});
    return torch::linear(out, w(name + ".out_proj.weight"), w(name + ".out_proj.bias"));
}

// Attention inside window x window tiles of every latent frame; odd blocks
// shift the tiling by half a window.
torch::Tensor windowed_spatial(const Reader& w, torch::Tensor x, const std::string& name,
                               int64_t heads, int64_t window, int64_t shift) {
    using foxburrow::plan::align_up;
    using foxburrow::plan::floordiv;
    const auto batch = fb::dim(x, 0), channels = fb::dim(x, 1), frames = fb::dim(x, 2),
               height = fb::dim(x, 3), width = fb::dim(x, 4);
    if (shift) x = fb::pad(x, {shift, 0, shift, 0});
    const auto padded_height = fb::dim(x, 3), padded_width = fb::dim(x, 4);
    x = fb::pad(x, {0, align_up(padded_width, window) - padded_width, 0, align_up(padded_height, window) - padded_height});
    const auto full_height = fb::dim(x, 3), full_width = fb::dim(x, 4);
    const auto rows = floordiv(full_height, window), columns = floordiv(full_width, window);
    auto tokens = fb::reshape(fb::reshape(x.permute({0, 2, 3, 4, 1}),
                                          {batch * frames, rows, window, columns, window, channels})
                                  .permute({0, 1, 3, 2, 4, 5}),
                              {batch * frames * rows * columns, window * window, channels});
    tokens = tokens + self_attention(w, layer_norm(w, tokens, name + ".spatial_norm"), name + ".spatial", heads);
    x = fb::reshape(fb::reshape(tokens, {batch * frames, rows, columns, window, window, channels})
                        .permute({0, 1, 3, 2, 4, 5}),
                    {batch, frames, full_height, full_width, channels})
            .permute({0, 4, 1, 2, 3});
    x = fb::slice(fb::slice(x, 3, 0, padded_height), 4, 0, padded_width);
    if (shift) return fb::slice(fb::slice(x, 3, shift, height + shift), 4, shift, width + shift);
    return fb::slice(fb::slice(x, 3, 0, height), 4, 0, width);
}

torch::Tensor factorized_block(const Reader& w, torch::Tensor x, const std::string& name,
                               const H3LatentUpscaler& model, bool shifted) {
    x = windowed_spatial(w, x, name, model.heads, model.window, shifted ? model.window / 2 : 0);
    const auto batch = fb::dim(x, 0), channels = fb::dim(x, 1), frames = fb::dim(x, 2),
               height = fb::dim(x, 3), width = fb::dim(x, 4);
    // Attention along time, every latent position on its own.
    auto tokens = fb::reshape(x.permute({0, 3, 4, 2, 1}), {batch * height * width, frames, channels});
    tokens = tokens + self_attention(w, layer_norm(w, tokens, name + ".temporal_norm"), name + ".temporal", model.heads);
    x = fb::reshape(tokens, {batch, height, width, frames, channels}).permute({0, 4, 3, 1, 2});
    x = x + conv3d(w, torch::silu(group_norm(w, x, 1, name + ".local_norm")), name + ".local", {1, 1, 1}, {1, 1, 1},
                   fb::raw_size(x, 1));
    auto last = x.permute({0, 2, 3, 4, 1});
    auto mlp = torch::linear(layer_norm(w, last, name + ".mlp_norm"), w(name + ".mlp.0.weight"), w(name + ".mlp.0.bias"));
    mlp = torch::linear(torch::gelu(mlp), w(name + ".mlp.2.weight"), w(name + ".mlp.2.bias"));
    return x + mlp.permute({0, 4, 1, 2, 3});
}

}  // namespace

std::size_t H3LatentUpscaler::bytes() const {
    std::size_t total = 0;
    for (const auto& [key, tensor] : weights) total += static_cast<std::size_t>(fb::numel(tensor).value()) * tensor.element_size();
    return total;
}

std::shared_ptr<const H3LatentUpscaler> H3LatentUpscaler::load(const std::filesystem::path& path,
                                                               torch::Device device) {
    // One host copy per file version, shared by every load.
    static VersionedFileCache<H3LatentUpscaler> cache;
    std::error_code error;
    const auto host = cache.get(path, [](const std::filesystem::path& file) {
        auto host = read_host(file);
        const auto bytes = host->bytes();
        return VersionedFileCache<H3LatentUpscaler>::Loaded{std::move(host), bytes};
    }, &error);
    if (!host) throw file_error(path, "cannot be read (" + error.message() + ")");
    auto model = std::make_shared<H3LatentUpscaler>(*host);
    for (auto& [key, tensor] : model->weights) tensor = tensor.to(device);
    return model;
}

torch::Tensor H3LatentUpscaler::forward(const torch::Tensor& low) const {
    if (fb::rank(low) != 5 || fb::raw_size(low, 1) != in_channels)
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
