#include "foxburrow/bgremover_cache.hpp"
#include "foxburrow/convolution_plan.hpp"
#include "foxburrow/cuda_allocator.hpp"
#include "foxburrow/gpu.hpp"
#include "foxburrow/model_base.hpp"
#include "foxburrow/resource_liveness.hpp"
#include "foxburrow/stage_resource_plan.hpp"
#include <ATen/Context.h>
#include <map>
#include <mutex>

namespace foxburrow {
namespace {
class BiRefNetTrace {
public:
    using Value = ResourceLiveness::Value;
    BiRefNetTrace(const Weights& weights, const Gpu& card, StageResourcePlan& plan)
        : weights_(weights), card_(card), plan_(plan),
          workspace_limit_(fb::FbCudaAllocator::instance().workspace_grant(card.cuda_index())) {}
    ResourceLiveness live;
    Value tensor(std::vector<std::int64_t> shape, c10::ScalarType dtype = c10::kHalf) {
        return live.tensor(std::move(shape), dtype);
    }
    Value pointwise(const Value& input) { ++plan_.operator_invocations; return live.like(input); }
    const torch::Tensor& weight(const std::string& key) const {
        const auto* found = weights_.get(key);
        if (!found) throw std::logic_error("BiRefNet plan is missing source tensor: " + key);
        return *found;
    }
    Value conv_shape(const Value& input, std::vector<std::int64_t> shape,
                     std::vector<std::int64_t> strides, int stride, int padding) {
        if (input.shape.size() != 4 || shape.size() != 4 || input.shape[1] != shape[1])
            throw std::logic_error("BiRefNet convolution input and source layout disagree");
        ConvolutionGeometry geometry;
        geometry.input_shape = input.shape; geometry.weight_shape = std::move(shape);
        geometry.weight_strides = std::move(strides); geometry.dtype = input.dtype;
        geometry.stride = {stride, stride}; geometry.padding = {padding, padding};
        geometry.dilation = {1, 1}; geometry.output_padding = {0, 0};
        geometry.deterministic = at::globalContext().deterministicCuDNN();
        geometry.allow_tf32 = at::globalContext().allowTF32CuDNN();
        const auto selected = prepare_convolution(card_.cuda_index(), geometry, workspace_limit_);
        if (std::find(plan_.convolution_plans.begin(), plan_.convolution_plans.end(), selected) == plan_.convolution_plans.end())
            plan_.convolution_plans.push_back(selected);
        plan_.library_workspace_bytes = std::max(plan_.library_workspace_bytes, selected->workspace_bytes());
        const auto& output = selected->output_shape();
        plan_.compute_operations += 2.0 * output[0] * output[1] * output[2] * output[3] *
            geometry.weight_shape[1] * geometry.weight_shape[2] * geometry.weight_shape[3];
        ++plan_.operator_invocations;
        auto result = tensor(output, input.dtype);
        // The public convolution adds bias after cuDNN's bias-free result.
        return pointwise(result);
    }
    Value conv(const Value& input, const std::string& key, int stride = 1, int padding = -1) {
        const auto& source = weight(key + ".weight");
        if (padding < 0) padding = static_cast<int>(source.size(2) / 2);
        return conv_shape(input, source.sizes().vec(), source.strides().vec(), stride, padding);
    }
    Value linear(const Value& input, const std::string& key) {
        const auto& source = weight(key + ".weight");
        auto shape = input.shape;
        if (source.dim() != 2 || shape.back() != source.size(1))
            throw std::logic_error("BiRefNet linear source shape mismatch: " + key);
        const auto rows = ResourceLiveness::bytes(shape, c10::kByte) / shape.back();
        plan_.compute_operations += 2.0 * rows * source.size(0) * source.size(1);
        ++plan_.operator_invocations;
        shape.back() = source.size(0);
        return tensor(std::move(shape), input.dtype);
    }
    Value norm(const Value& input) {
        // LayerNorm may normalize a strided token view before its row kernel.
        const auto contiguous = live.like(input);
        const auto result = live.like(input);
        auto shape = input.shape; shape.back() = 2;
        const auto statistics = tensor(std::move(shape), c10::kFloat);
        ++plan_.operator_invocations;
        return result;
    }
    Value bn(const Value& input) {
        const auto result = pointwise(input);
        const auto statistics = tensor({2, input.shape[1]}, c10::kFloat);
        return result;
    }
    Value resize(const Value& input, std::int64_t height, std::int64_t width) {
        ++plan_.operator_invocations;
        return tensor({input.shape[0], input.shape[1], height, width}, input.dtype);
    }
    Value cat(const std::vector<Value>& inputs, int axis = 1) {
        auto shape = inputs.front().shape; shape[axis] = 0;
        for (const auto& input : inputs) shape[axis] += input.shape[axis];
        ++plan_.operator_invocations;
        return tensor(std::move(shape), inputs.front().dtype);
    }
    Value mask(std::int64_t height, std::int64_t width, int window) {
        const auto windows = height / window * (width / window);
        const auto tokens = static_cast<std::int64_t>(window) * window;
        const auto labels = tensor({1, height, width, 1}, c10::kFloat);
        const auto partition = live.like(labels);
        auto differences = tensor({windows, tokens, tokens}, c10::kFloat);
        {
            const auto nonzero = tensor(differences.shape, c10::kBool);
            const auto fill = pointwise(differences);
            const auto zero = tensor(differences.shape, c10::kBool);
            differences = pointwise(fill);
        }
        plan_.operator_invocations += 15;
        return tensor(differences.shape);
    }
    Value window_attention(const Value& input, const std::string& prefix, bool masked) {
        const auto packed = linear(input, prefix + ".qkv");
        const auto heads = weight(prefix + ".relative_position_bias_table").size(1);
        const auto batch = input.shape[0], tokens = input.shape[1], channels = input.shape[2];
        const auto q = tensor({batch, heads, tokens, channels / heads});
        Value attention;
        {
            const auto q_matrix = live.like(q), k_matrix = live.like(q);
            attention = tensor({batch, heads, tokens, tokens});
        }
        Value bias;
        {
            const auto gathered = tensor({tokens, tokens, heads});
            bias = tensor({heads, tokens, tokens});
        }
        attention = pointwise(attention);
        if (masked) attention = pointwise(attention);
        attention = pointwise(attention); // native last-axis softmax, window length 144
        Value output;
        {
            const auto values = live.like(q);
            const auto product = live.like(q);
            output = tensor(input.shape);
        }
        plan_.compute_operations += 4.0 * batch * heads * tokens * tokens * (channels / heads);
        plan_.operator_invocations += 7;
        return linear(output, prefix + ".proj");
    }
    Value block(const Value& input, const std::string& prefix, int height, int width, bool shifted) {
        constexpr int window = 12;
        const int hp = ((height + window - 1) / window) * window;
        const int wp = ((width + window - 1) / window) * window;
        const auto channels = input.shape[2];
        auto x = norm(input);
        x = live.reshape(x, {1, height, width, channels});
        if (hp != height || wp != width) x = tensor({1, hp, wp, channels});
        auto shift = shifted ? pointwise(x) : x;
        const auto windows = tensor({hp / window * (wp / window), window * window, channels});
        auto attended = window_attention(windows, prefix + ".attn", shifted);
        shift = tensor({1, hp, wp, channels});
        auto y = shifted ? pointwise(shift) : shift;
        if (hp != height || wp != width) y = tensor({1, height, width, channels});
        y = live.reshape(y, input.shape);
        auto z = pointwise(input);
        z = pointwise(mlp(norm(z), prefix + ".mlp"));
        return z;
    }
    Value mlp(const Value& input, const std::string& prefix) {
        return linear(pointwise(linear(input, prefix + ".fc1")), prefix + ".fc2");
    }
    Value merge(const Value& input, const std::string& prefix, int height, int width) {
        const auto concatenated = tensor({1, (height + 1) / 2 * ((width + 1) / 2), input.shape[2] * 4});
        const auto normalized = norm(concatenated);
        return linear(normalized, prefix + ".reduction");
    }
    std::vector<Value> backbone(const Value& input) {
        auto x = conv(input, "bb.patch_embed.proj", 4, 0);
        int height = static_cast<int>(x.shape[2]), width = static_cast<int>(x.shape[3]);
        x = live.reshape(x, {1, height * width, x.shape[1]});
        x = norm(x);
        std::vector<Value> outputs;
        const int depth[] = {2, 2, 18, 2};
        for (int level = 0; level < 4; ++level) {
            const auto prefix = "bb.layers." + std::to_string(level);
            Value output, next;
            {
                const auto attention_mask = mask((height + 11) / 12 * 12, (width + 11) / 12 * 12, 12);
                auto layer_input = x;
                for (int i = 0; i < depth[level]; ++i)
                    layer_input = block(layer_input, prefix + ".blocks." + std::to_string(i), height, width, i % 2 != 0);
                output = layer_input;
                next = level < 3 ? merge(layer_input, prefix + ".downsample", height, width) : layer_input;
            }
            const auto normalized = norm(output);
            outputs.push_back(tensor({1, normalized.shape[2], height, width}));
            x = next;
            if (level < 3) { height = (height + 1) / 2; width = (width + 1) / 2; }
        }
        return outputs;
    }
    Value deform(const Value& input, const std::string& prefix) {
        const auto offset = conv(input, prefix + ".offset_conv");
        const auto modulator = pointwise(conv(input, prefix + ".modulator_conv"));
        const auto& source = weight(prefix + ".regular_conv.weight");
        const auto kernel = source.size(2), points = kernel * kernel;
        const auto batch = input.shape[0], channels = input.shape[1], height = input.shape[2], width = input.shape[3];
        const auto base_y = tensor({height}), base_x = tensor({width});
        std::vector<Value> samples;
        for (std::int64_t i = 0; i < points; ++i) {
            auto sy = pointwise(tensor({batch, height, width}));
            auto sx = pointwise(tensor({batch, height, width}));
            auto ny = pointwise(pointwise(sy));
            auto nx = pointwise(pointwise(sx));
            const auto grid = tensor({batch, height, width, 2});
            const auto sampled = tensor(input.shape);
            samples.push_back(pointwise(sampled));
            plan_.operator_invocations += 2;
        }
        const auto stacked = cat(samples);
        const auto reordered = tensor({source.size(0), channels * points, 1, 1});
        return conv_shape(stacked, reordered.shape, {}, 1, 0);
    }
    Value branch(const Value& input, const std::string& prefix) {
        auto y = deform(input, prefix + ".atrous_conv");
        y = bn(y);
        return pointwise(y);
    }
    Value aspp(const Value& input, const std::string& prefix) {
        const auto first = branch(input, prefix + ".aspp1");
        std::vector<Value> parts{first};
        for (int i = 0; i < 3; ++i)
            parts.push_back(branch(input, prefix + ".aspp_deforms." + std::to_string(i)));
        auto pooled = tensor({input.shape[0], input.shape[1], 1, 1});
        pooled = conv(pooled, prefix + ".global_avg_pool.1", 1, 0);
        pooled = bn(pooled);
        pooled = resize(pooled, input.shape[2], input.shape[3]);
        parts.push_back(pooled);
        auto y = cat(parts);
        y = conv(y, prefix + ".conv1", 1, 0);
        y = bn(y);
        return pointwise(y);
    }
    Value decode_block(const Value& input, const std::string& prefix) {
        auto x = conv(input, prefix + ".conv_in");
        x = bn(x); x = pointwise(x);
        x = aspp(x, prefix + ".dec_att");
        x = conv(x, prefix + ".conv_out");
        return bn(x);
    }
    Value injection(const Value& image, const Value& feature, const std::string& prefix) {
        const auto height = feature.shape[2], width = feature.shape[3];
        const auto patches = tensor({image.shape[0], image.shape[1] * image.shape[2] / height * (image.shape[3] / width), height, width});
        const auto projected = conv(conv(patches, prefix + ".conv1"), prefix + ".conv_out");
        return cat({feature, projected});
    }
    Value gate(const Value& input, int level) {
        const auto prefix = "decoder.gdt_convs_" + std::to_string(level);
        auto gradient = conv(input, prefix + ".0");
        gradient = bn(gradient);
        const auto attention = pointwise(conv(gradient, "decoder.gdt_convs_attn_" + std::to_string(level) + ".0", 1, 0));
        return pointwise(input);
    }
    std::vector<Value> decoder(const Value& image, const std::vector<Value>& features) {
        auto x4 = injection(image, features[3], "decoder.ipt_blk5");
        auto p4 = decode_block(x4, "decoder.decoder_block4");
        const auto m4 = conv(p4, "decoder.conv_ms_spvn_4", 1, 0);
        p4 = gate(p4, 4);
        const auto up4 = resize(p4, features[2].shape[2], features[2].shape[3]);
        auto in3 = pointwise(conv(features[2], "decoder.lateral_block4.conv", 1, 0));
        in3 = injection(image, in3, "decoder.ipt_blk4");
        auto p3 = decode_block(in3, "decoder.decoder_block3");
        const auto m3 = conv(p3, "decoder.conv_ms_spvn_3", 1, 0);
        p3 = gate(p3, 3);
        const auto up3 = resize(p3, features[1].shape[2], features[1].shape[3]);
        auto in2 = pointwise(conv(features[1], "decoder.lateral_block3.conv", 1, 0));
        in2 = injection(image, in2, "decoder.ipt_blk3");
        auto p2 = decode_block(in2, "decoder.decoder_block2");
        const auto m2 = conv(p2, "decoder.conv_ms_spvn_2", 1, 0);
        p2 = gate(p2, 2);
        const auto up2 = resize(p2, features[0].shape[2], features[0].shape[3]);
        auto in1 = pointwise(conv(features[0], "decoder.lateral_block2.conv", 1, 0));
        in1 = injection(image, in1, "decoder.ipt_blk2");
        in1 = decode_block(in1, "decoder.decoder_block1");
        in1 = resize(in1, image.shape[2], image.shape[3]);
        in1 = injection(image, in1, "decoder.ipt_blk1");
        const auto out = conv(in1, "decoder.conv_out1.0", 1, 0);
        return {m4, m3, m2, out};
    }
    std::vector<Value> forward(const Value& input) {
        const auto full = backbone(input);
        const auto half_input = resize(input, input.shape[2] / 2, input.shape[3] / 2);
        const auto half = backbone(half_input);
        std::vector<Value> feature;
        for (int i = 0; i < 4; ++i)
            feature.push_back(cat({full[i], resize(half[i], full[i].shape[2], full[i].shape[3])}));
        const auto height = feature[3].shape[2], width = feature[3].shape[3];
        const auto context = cat({resize(feature[0], height, width), resize(feature[1], height, width),
            resize(feature[2], height, width), feature[3]});
        const auto squeezed = decode_block(context, "squeeze_module.0");
        return decoder(input, {feature[0], feature[1], feature[2], squeezed});
    }
private:
    const Weights& weights_;
    const Gpu& card_;
    StageResourcePlan& plan_;
    std::size_t workspace_limit_;
};
}

StageResourcePlan bgremover_resource_plan(const std::shared_ptr<ModelBase>& prepared, const Gpu& card) {
    const auto model = std::dynamic_pointer_cast<Model<LoadedBiRefNet>>(prepared);
    if (!model || !model->master()) throw std::logic_error("BiRefNet planning requires its prepared source");
    const auto source = model->master();
    const auto limit = fb::FbCudaAllocator::instance().workspace_grant(card.cuda_index());
    const auto cache_key = prepared->key().hash.digest.hex() + ":" + std::to_string(limit) + ":" +
        std::to_string(at::globalContext().deterministicCuDNN()) + ":" + std::to_string(at::globalContext().allowTF32CuDNN());
    struct Cached { std::string key; StageResourcePlan plan; };
    static std::mutex cache_mutex;
    static std::map<int, Cached> cache;
    {
        std::lock_guard lock(cache_mutex);
        const auto found = cache.find(card.cuda_index());
        if (found != cache.end() && found->second.key == cache_key) {
            auto result = found->second.plan;
            result.prepared_models = {prepared}; result.retained_components = {prepared->key()};
            return result;
        }
    }
    StageResourcePlan plan;
    plan.representation = "birefnet-fp16";
    plan.prepared_models = {prepared}; plan.retained_components = {prepared->key()};
    for (const auto& name : source->keys())
        plan.resident_weights_bytes = checked_resource_add(plan.resident_weights_bytes, aligned_device_tensor_bytes(source->get(name)->nbytes()));
    plan.initial_h2d_bytes = source->bytes();
    BiRefNetTrace trace(*source, card, plan);
    const auto input = trace.tensor({1, 3, 1024, 1024});
    const auto output = trace.forward(input);
    const auto nonfinite_flag = trace.tensor({1}, c10::kInt);
    plan.output_bytes = output.back().bytes();
    if (trace.live.peak_bytes() < checked_resource_add(input.bytes(), plan.output_bytes))
        throw std::logic_error("BiRefNet resource declaration ownership underflow");
    plan.activation_bytes = trace.live.peak_bytes() - input.bytes() - plan.output_bytes;
    plan.complete = true;
    Cached stored{cache_key, plan}, retired;
    stored.plan.prepared_models.clear();
    {
        std::lock_guard lock(cache_mutex);
        auto& entry = cache[card.cuda_index()];
        retired = std::move(entry); entry = std::move(stored);
    }
    return plan;
}
}
