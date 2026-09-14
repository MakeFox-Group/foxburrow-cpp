#include "foxburrow/ltx_vae.hpp"
#include "foxburrow/convolution_plan.hpp"
#include "foxburrow/cuda_allocator.hpp"
#include "foxburrow/gpu.hpp"
#include "foxburrow/model_source.hpp"
#include "foxburrow/resource_liveness.hpp"
#include "foxburrow/reduction_plan.hpp"
#include <ATen/Context.h>
#include <map>
#include <mutex>
#include <set>
#include <sstream>

namespace foxburrow {
namespace {
class VaeTrace {
public:
    using Value = ResourceLiveness::Value;
    VaeTrace(const ModelSource& source, const Gpu& card, StageResourcePlan& plan, c10::ScalarType dtype)
        : source_(source), card_(card), plan_(plan), dtype_(dtype) {}
    ResourceLiveness live;
    Value tensor(std::vector<std::int64_t> shape) { return live.tensor(std::move(shape), dtype_); }
    Value point(const Value& input) { ++plan_.operator_invocations; return live.like(input); }
    Value pad(const Value& input, bool causal) {
        auto shape = input.shape;
        shape[2] = causal ? 2 : 1;
        const auto first = tensor(shape);
        shape[2] += input.shape[2];
        auto result = tensor(shape);
        if (!causal) {
            shape[2] = 1;
            const auto last = tensor(shape);
            shape[2] = input.shape[2] + 2;
            result = tensor(shape);
        }
        plan_.operator_invocations += causal ? 2 : 4;
        return result;
    }
    Value conv(const Value& input, const std::string& key, bool causal) {
        const auto source = source_.get(key + ".weight");
        if (!source || source->shape.size() != 5 || source->shape[1] != input.shape[1])
            throw std::logic_error("LTX VAE convolution source geometry mismatch: " + key);
        const auto padded = pad(input, causal);
        ConvolutionGeometry geometry;
        geometry.input_shape = padded.shape; geometry.weight_shape = source->shape;
        geometry.dtype = dtype_; geometry.stride = {1, 1, 1}; geometry.padding = {0, 1, 1};
        geometry.dilation = {1, 1, 1}; geometry.output_padding = {0, 0, 0};
        geometry.deterministic = at::globalContext().deterministicCuDNN();
        geometry.allow_tf32 = at::globalContext().allowTF32CuDNN();
        const auto selected = prepare_convolution(card_.cuda_index(), geometry,
            fb::FbCudaAllocator::instance().workspace_grant(card_.cuda_index()));
        if (std::find(plan_.convolution_plans.begin(), plan_.convolution_plans.end(), selected) == plan_.convolution_plans.end())
            plan_.convolution_plans.push_back(selected);
        plan_.library_workspace_bytes = std::max(plan_.library_workspace_bytes, selected->workspace_bytes());
        const auto result = tensor(selected->output_shape());
        plan_.compute_operations += 2.0 * (result.bytes() / c10::elementSize(dtype_)) *
            source->shape[1] * source->shape[2] * source->shape[3] * source->shape[4];
        ++plan_.operator_invocations;
        return point(result);
    }
    Value residual(const Value& input, const std::string& prefix, bool causal) {
        auto h = conv(point(input), prefix + ".conv1.conv", causal);
        h = conv(point(h), prefix + ".conv2.conv", causal);
        return point(input);
    }
    Value upsample(const Value& input, const std::string& prefix, const LtxVaeBlockSpec& spec) {
        auto value = conv(input, prefix + ".conv.conv", false);
        auto shape = value.shape;
        shape[1] /= spec.st * spec.sh * spec.sw;
        shape[2] *= spec.st; shape[3] *= spec.sh; shape[4] *= spec.sw;
        value = tensor(shape);
        if (spec.st == 2) { --shape[2]; value = tensor(shape); }
        plan_.operator_invocations += 2;
        return value;
    }
    Value space_to_depth(const Value& input, const LtxVaeBlockSpec& spec) {
        return tensor({input.shape[0], input.shape[1] * spec.st * spec.sh * spec.sw,
            input.shape[2] / spec.st, input.shape[3] / spec.sh, input.shape[4] / spec.sw});
    }
    Value downsample(const Value& input, const std::string& prefix, const LtxVaeBlockSpec& spec) {
        auto x = input;
        if (spec.st == 2) { auto shape = input.shape; ++shape[2]; x = tensor(shape); }
        auto skip = space_to_depth(x, spec);
        auto reduced = skip.shape; reduced[1] = spec.up_out;
        // Each tiny (1/2/4/8-element) group has one output and no cross-CTA
        // native reduction storage. The source and reduced tensor overlap.
        skip = tensor(reduced);
        auto y = space_to_depth(conv(x, prefix + ".conv.conv", true), spec);
        ++plan_.operator_invocations;
        return y;
    }
    Value decode(const Value& latent) {
        auto shape = latent.shape;
        std::swap(shape[1], shape[2]);
        auto x = tensor(shape);
        {
            const auto mean = tensor({1, shape[1], 1, 1, 1});
            const auto scale = tensor({1, shape[1], 1, 1, 1});
            x = point(point(x));
        }
        x = conv(x, "decoder.conv_in.conv", false);
        int index = 0;
        for (const auto& spec : ltx_vae_decoder_spec()) {
            const auto prefix = "decoder.up_blocks." + std::to_string(index++);
            if (spec.res > 0) {
                for (int r = 0; r < spec.res; ++r)
                    x = residual(x, prefix + ".res_blocks." + std::to_string(r), false);
            } else x = upsample(x, prefix, spec);
        }
        x = conv(point(x), "decoder.conv_out.conv", false);
        shape = {x.shape[0], x.shape[2], 3, x.shape[3] * 4, x.shape[4] * 4};
        x = tensor(shape);
        return point(x); // remaining scaling/clamp are in place
    }
    Value encode(const Value& image) {
        const auto fp32 = live.cast(image, c10::kFloat);
        auto scaled = point(point(fp32));
        scaled = live.cast(scaled, dtype_);
        auto shape = image.shape; std::swap(shape[1], shape[2]);
        auto x = tensor(shape);
        scaled = {}; // expression's normalization temporaries have retired
        shape[1] *= 16; shape[3] /= 4; shape[4] /= 4;
        x = tensor(shape);
        x = conv(x, "encoder.conv_in.conv", true);
        int index = 0;
        for (const auto& spec : ltx_vae_encoder_spec()) {
            const auto prefix = "encoder.down_blocks." + std::to_string(index++);
            if (spec.res > 0) {
                for (int r = 0; r < spec.res; ++r)
                    x = residual(x, prefix + ".res_blocks." + std::to_string(r), true);
            } else x = downsample(x, prefix, spec);
        }
        x = conv(point(x), "encoder.conv_out.conv", true);
        shape = x.shape; shape[1] = LtxVideoVAEImpl::kLatentChannels;
        auto means = live.reshape(x, shape);
        const auto mean = tensor({1, shape[1], 1, 1, 1});
        const auto scale = tensor({1, shape[1], 1, 1, 1});
        means = point(point(means));
        std::swap(shape[1], shape[2]);
        return tensor(shape);
    }
private:
    const ModelSource& source_;
    const Gpu& card_;
    StageResourcePlan& plan_;
    c10::ScalarType dtype_;
};

std::size_t weight_bytes(const ModelSource& source, c10::ScalarType dtype) {
    std::size_t bytes = 0;
    const auto add = [&](const std::string& name, c10::ScalarType type) {
        const auto entry = source.get(name);
        if (!entry) throw std::logic_error("LTX VAE declaration is missing tensor: " + name);
        bytes = checked_resource_add(bytes, aligned_device_tensor_bytes(ResourceLiveness::bytes(entry->shape, type)));
    };
    const auto conv = [&](const std::string& name) { add(name + ".weight", dtype); add(name + ".bias", dtype); };
    for (const auto& side : {std::string("encoder"), std::string("decoder")}) {
        conv(side + ".conv_in.conv"); conv(side + ".conv_out.conv");
        const auto& specs = side == "encoder" ? ltx_vae_encoder_spec() : ltx_vae_decoder_spec();
        int index = 0;
        for (const auto& spec : specs) {
            const auto prefix = side + (side == "encoder" ? ".down_blocks." : ".up_blocks.") + std::to_string(index++);
            if (spec.res > 0) {
                for (int r = 0; r < spec.res; ++r) {
                    const auto block = prefix + ".res_blocks." + std::to_string(r);
                    conv(block + ".conv1.conv"); conv(block + ".conv2.conv");
                }
            } else conv(prefix + ".conv.conv");
        }
    }
    add("per_channel_statistics.mean-of-means", c10::kFloat);
    add("per_channel_statistics.std-of-means", c10::kFloat);
    return bytes;
}
}

std::vector<StageResourcePlan> ltx_vae_resource_plans(const ModelSource& source,
    const Gpu& card, const std::vector<ContentKey>& components,
    const std::vector<std::int64_t>& shape, c10::ScalarType dtype, bool encode) {
    if (!source || shape.size() != 5 || shape[0] <= 0 || shape[1] <= 0 || shape[3] <= 0 || shape[4] <= 0 ||
        (shape[2] != (encode ? 3 : LtxVideoVAEImpl::kLatentChannels)))
        throw std::invalid_argument("invalid LTX VAE input declaration");
    std::ostringstream key;
    key << source.content_tag() << ':' << static_cast<int>(dtype) << ':' << encode << ':' <<
        fb::FbCudaAllocator::instance().workspace_grant(card.cuda_index()) << ':' <<
        at::globalContext().deterministicCuDNN() << ':' << at::globalContext().allowTF32CuDNN();
    for (const auto value : shape) key << ':' << value;
    struct Cached { std::string key; std::vector<StageResourcePlan> plans; };
    static std::mutex mutex;
    static std::map<int, Cached> cache;
    {
        std::lock_guard lock(mutex);
        const auto found = cache.find(card.cuda_index());
        if (found != cache.end() && found->second.key == key.str()) {
            auto plans = found->second.plans;
            for (auto& plan : plans) plan.retained_components = components;
            return plans;
        }
    }
    const auto weights = weight_bytes(source, dtype);
    std::vector<StageResourcePlan> plans;
    std::vector<int> tiles{0};
    if (!encode) {
        for (auto tile = std::max(shape[3], shape[4]) / 2; tile > 0; tile /= 2)
            tiles.push_back(static_cast<int>(tile));
    }
    for (const auto tile : tiles) {
        StageResourcePlan plan;
        plan.representation = encode ? "ltx-vae-encode" : "ltx-vae-decode";
        plan.retained_components = components;
        plan.resident_weights_bytes = weights;
        plan.initial_h2d_bytes = weights;
        plan.tile_width = tile; plan.tile_height = tile;
        VaeTrace trace(source, card, plan, dtype);
        const auto input = trace.tensor(shape);
        VaeTrace::Value output;
        if (encode) output = trace.encode(input);
        else if (tile == 0) output = trace.decode(input);
        else {
            const auto halo = ltx_vae_spatial_halo();
            // Output exists from the first tile onward. Keep it while tracing
            // every actual expanded geometry, including boundary/remainder tiles.
            output = trace.tensor({shape[0], shape[1] * 8 - 7, 3, shape[3] * 32, shape[4] * 32});
            std::map<std::pair<std::int64_t, std::int64_t>, std::size_t> geometries;
            for (std::int64_t y = 0; y < shape[3]; y += tile)
                for (std::int64_t x = 0; x < shape[4]; x += tile)
                    ++geometries[{std::min(shape[3], y + tile + halo) - std::max<std::int64_t>(0, y - halo),
                        std::min(shape[4], x + tile + halo) - std::max<std::int64_t>(0, x - halo)}];
            plan.forward_count = 0;
            for (const auto& [geometry, count] : geometries) {
                const auto before = plan.compute_operations;
                const auto before_ops = plan.operator_invocations;
                const auto sub = trace.tensor({shape[0], shape[1], shape[2], geometry.first, geometry.second});
                const auto result = trace.decode(sub);
                plan.compute_operations += (plan.compute_operations - before) * (count - 1);
                plan.operator_invocations += (plan.operator_invocations - before_ops) * (count - 1);
                plan.forward_count += count;
            }
        }
        output = trace.point(output); // stage clamp
        const auto nonfinite = trace.live.tensor({1}, c10::kInt);
        plan.output_bytes = output.bytes();
        plan.activation_bytes = trace.live.peak_bytes() - input.bytes() - plan.output_bytes;
        plan.complete = true;
        plans.push_back(std::move(plan));
    }
    Cached stored{key.str(), plans}, retired;
    for (auto& plan : stored.plans) plan.retained_components.clear();
    {
        std::lock_guard lock(mutex);
        auto& entry = cache[card.cuda_index()]; retired = std::move(entry); entry = std::move(stored);
    }
    return plans;
}
}
