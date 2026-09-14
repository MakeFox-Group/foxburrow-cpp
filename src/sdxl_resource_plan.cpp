#include "foxburrow/sdxl_resource_plan.hpp"

#include "foxburrow/convolution_plan.hpp"
#include "foxburrow/attention_plan.hpp"
#include "foxburrow/resource_liveness.hpp"
#include "foxburrow/reduction_plan.hpp"
#include "foxburrow/size_class.hpp"
#include "foxburrow/cuda_allocator.hpp"
#include "foxburrow/gpu.hpp"
#include "foxburrow/prepared_sdxl_model.hpp"
#include "foxburrow/sdxl_checkpoint.hpp"
#include "foxburrow/lora.hpp"
#include "foxburrow/sdxl_components.hpp"
#include "foxburrow/meta_allocation_trace.hpp"
#include "foxburrow/meta_operator_plan.hpp"
#include "foxburrow/fp8_native.hpp"

#include <ATen/Context.h>

#include <algorithm>
#include <charconv>
#include <functional>
#include <string_view>
#include <unordered_map>

namespace foxburrow {
namespace {
int segment_index(std::string_view key, std::string_view prefix) {
    if (!key.starts_with(prefix)) return -1;
    key.remove_prefix(prefix.size());
    const auto end = key.find('.');
    int value = -1;
    const auto result = std::from_chars(key.data(), key.data() + std::min(end, key.size()), value);
    return result.ec == std::errc{} ? value : -1;
}
std::int64_t ceil_half(std::int64_t value) { return (value + 1) / 2; }
}

void plan_sdxl_convolutions(StageResourcePlan& plan, const PreparedSdxlWeights& prepared,
                           const Gpu& card, SdxlConvolutionOperation operation,
                           int image_width, int image_height, int batch) {
    if (image_width <= 0 || image_height <= 0 || batch <= 0)
        throw std::invalid_argument("invalid SDXL convolution plan geometry");
    if (!prepared.checkpoint)
        throw std::logic_error("SDXL convolution planning has no prepared weights");
    const bool unet = operation == SdxlConvolutionOperation::Denoise;
    const bool encode = operation == SdxlConvolutionOperation::Encode;
    const auto dtype = unet ? prepared.inference_dtype : prepared.vae_dtype;
    const auto limit = fb::FbCudaAllocator::instance().workspace_grant(card.cuda_index());
    const auto visit = [&](std::string key, const std::vector<std::int64_t>& shape) {
        if (shape.size() != 4 || !key.ends_with(".weight")) return;
        if (key.starts_with("model.diffusion_model.")) key.erase(0, 22);
        if (key.starts_with("first_stage_model.")) key.erase(0, 18);
        std::int64_t h = image_height;
        std::int64_t w = image_width;
        std::int64_t stride = 1;
        std::int64_t padding = shape[2] / 2;
        if (unet) {
            h /= 8; w /= 8;
            const int input = segment_index(key, "input_blocks.");
            const int output = segment_index(key, "output_blocks.");
            if (input >= 0) {
                if (input > 3) { h = ceil_half(h); w = ceil_half(w); }
                if (input > 6) { h = ceil_half(h); w = ceil_half(w); }
                if (input == 3 || input == 6) stride = 2;
            } else if (output >= 0) {
                if (output < 6) { h = ceil_half(h); w = ceil_half(w); }
                if (output < 3) { h = ceil_half(h); w = ceil_half(w); }
                // The final child of blocks 2 and 5 upsamples before its conv.
                if (key.find(".conv.weight") != std::string::npos) {
                    if (output == 2) { h = ceil_half(image_height / 8); w = ceil_half(image_width / 8); }
                    if (output == 5) { h = image_height / 8; w = image_width / 8; }
                }
            } else if (key.starts_with("middle_block.")) {
                h = ceil_half(ceil_half(h)); w = ceil_half(ceil_half(w));
            } else if (!key.starts_with("out.")) {
                throw std::logic_error("unrecognized SDXL convolution: " + key);
            }
        } else if (encode) {
            if (!key.starts_with("encoder.") && !key.starts_with("quant_conv.")) return;
            const int down = segment_index(key, "encoder.down.");
            if (down >= 0) {
                for (int i = 0; i < down; ++i) { h /= 2; w /= 2; }
                if (key.find(".downsample.") != std::string::npos) {
                    // Encoder explicitly pads the right/bottom edge first.
                    ++h; ++w; stride = 2; padding = 0;
                }
            } else if (!key.starts_with("encoder.conv_in.")) {
                h /= 8; w /= 8;
            }
        } else {
            if (!key.starts_with("decoder.") && !key.starts_with("post_quant_conv.")) return;
            const int up = segment_index(key, "decoder.up.");
            if (up >= 0) {
                h /= (std::int64_t{1} << up); w /= (std::int64_t{1} << up);
                if (key.find(".upsample.") != std::string::npos) { h *= 2; w *= 2; }
            } else if (!key.starts_with("decoder.conv_out.")) {
                h /= 8; w /= 8;
            }
        }
        ConvolutionGeometry geometry;
        geometry.input_shape = {batch, shape[1], h, w};
        geometry.weight_shape = shape;
        geometry.stride = {stride, stride};
        geometry.padding = {padding, padding};
        geometry.dtype = dtype;
        geometry.deterministic = at::globalContext().deterministicCuDNN();
        geometry.allow_tf32 = at::globalContext().allowTF32CuDNN();
        const auto selected = prepare_convolution(card.cuda_index(), geometry, limit);
        plan.library_workspace_bytes = std::max(plan.library_workspace_bytes, selected->workspace_bytes());
        plan.convolution_plans.push_back(selected);
    };
    const auto& weights = unet ? prepared.checkpoint->unet : prepared.checkpoint->vae;
    if (weights) {
        for (const auto& key : weights->keys()) {
            const auto* tensor = weights->get(key);
            if (tensor && tensor->defined())
                visit(key, std::vector<std::int64_t>(tensor->sizes().begin(), tensor->sizes().end()));
        }
    } else if (!unet && prepared.verified_vae_source) {
        for (const auto& key : prepared.verified_vae_source.keys())
            if (const auto tensor = prepared.verified_vae_source.get(key)) visit(key, tensor->shape);
    } else {
        throw std::logic_error("SDXL convolution planning has no selected component storage");
    }
    if (plan.convolution_plans.empty())
        throw std::logic_error("SDXL convolution planning selected no operations");
}

namespace {
using Shape = std::vector<std::int64_t>;
using PlannedValue = ResourceLiveness::Value;
class VaeStorageTrace {
public:
    VaeStorageTrace(StageResourcePlan& plan, const PreparedSdxlWeights& prepared,
                    const Gpu& card)
        : plan_(plan), dtype_(prepared.vae_dtype), card_(card),
          limit_(fb::FbCudaAllocator::instance().workspace_grant(card.cuda_index())) {
        const auto add = [&](std::string key, Shape shape) {
            if (key.starts_with("first_stage_model.")) key.erase(0, 18);
            if (key.starts_with("encoder.") || key.starts_with("decoder.") ||
                key.starts_with("quant_conv.") || key.starts_with("post_quant_conv."))
                shapes_.emplace(std::move(key), std::move(shape));
        };
        if (!prepared.embedded_vae && prepared.verified_vae_source) {
            for (const auto& key : prepared.verified_vae_source.keys())
                if (const auto entry = prepared.verified_vae_source.get(key)) add(key, entry->shape);
        } else if (prepared.checkpoint && prepared.checkpoint->vae) {
            for (const auto& key : prepared.checkpoint->vae->keys())
                if (const auto* tensor = prepared.checkpoint->vae->get(key))
                    add(key, tensor->sizes().vec());
        } else throw std::logic_error("VAE storage trace has no selected prepared weights");
        for (const auto& [key, shape] : shapes_) {
            (void)key;
            const auto bytes = ResourceLiveness::bytes(shape, dtype_);
            plan_.resident_weights_bytes = checked_resource_add(plan_.resident_weights_bytes,
                aligned_device_tensor_bytes(bytes));
            plan_.initial_h2d_bytes = checked_resource_add(plan_.initial_h2d_bytes, bytes);
        }
    }
    ResourceLiveness memory{true};
    PlannedValue pointwise(const PlannedValue& x) {
        ++plan_.operator_invocations;
        plan_.compute_operations += static_cast<double>(ResourceLiveness::bytes(x.shape, c10::kByte));
        return memory.like(x);
    }
    PlannedValue norm(const PlannedValue& x, const std::string& name) {
        const auto& affine = weight(name + ".weight");
        if (affine.size() != 1 || affine[0] != x.shape[1])
            throw std::logic_error("VAE normalization shape does not match prepared weight");
        (void)weight(name + ".bias");
        auto result = memory.like(x);
        // Installed GroupNorm: dtype mean/rstd plus fp32 accumulation copies
        // for half types, then two fp32 affine tables [batch,channels].
        const auto element = c10::elementSize(dtype_);
        const auto groups = std::int64_t{32};
        if (x.shape[1] % groups) throw std::logic_error("VAE channels not divisible by norm groups");
        std::vector<PlannedValue> scratch;
        scratch.push_back(memory.tensor({x.shape[0], groups}, dtype_));
        scratch.push_back(memory.tensor({x.shape[0], groups}, dtype_));
        if (element < sizeof(float)) {
            scratch.push_back(memory.tensor({x.shape[0], groups}, c10::kFloat));
            scratch.push_back(memory.tensor({x.shape[0], groups}, c10::kFloat));
        }
        if (x.shape[2] * x.shape[3] > 1) {
            scratch.push_back(memory.tensor({x.shape[0], x.shape[1]}, c10::kFloat));
            scratch.push_back(memory.tensor({x.shape[0], x.shape[1]}, c10::kFloat));
        }
        ++plan_.operator_invocations;
        plan_.compute_operations += static_cast<double>(ResourceLiveness::bytes(x.shape, c10::kByte)) * 8.0;
        return result;
    }
    PlannedValue conv(const PlannedValue& x, const std::string& name,
                      int stride = 1, int padding = -1) {
        const auto& shape = weight(name + ".weight");
        if (shape.size() != 4 || shape[1] != x.shape[1])
            throw std::logic_error("VAE convolution input shape mismatch: " + name);
        (void)weight(name + ".bias");
        ConvolutionGeometry geometry;
        geometry.input_shape = x.shape;
        geometry.weight_shape = shape;
        geometry.stride = {stride, stride};
        const auto pad = padding < 0 ? shape[2] / 2 : padding;
        geometry.padding = {pad, pad};
        geometry.dtype = dtype_;
        geometry.deterministic = at::globalContext().deterministicCuDNN();
        geometry.allow_tf32 = at::globalContext().allowTF32CuDNN();
        const auto native = prepare_convolution(card_.cuda_index(), geometry, limit_);
        if (std::find(plan_.convolution_plans.begin(), plan_.convolution_plans.end(), native) == plan_.convolution_plans.end())
            plan_.convolution_plans.push_back(native);
        plan_.library_workspace_bytes = std::max(plan_.library_workspace_bytes, native->workspace_bytes());
        ++plan_.operator_invocations;
        const auto output = native->output_shape();
        plan_.compute_operations += static_cast<double>(ResourceLiveness::bytes(output, c10::kByte))
            * shape[1] * shape[2] * shape[3] * 2.0;
        auto result = memory.tensor(output, dtype_);
        memory.scratch(native->workspace_bytes());
        return result;
    }
    PlannedValue resblock(const PlannedValue& x, const std::string& name) {
        auto h = conv(pointwise(norm(x, name + ".norm1")), name + ".conv1");
        h = conv(pointwise(norm(h, name + ".norm2")), name + ".conv2");
        if (shapes_.count(name + ".nin_shortcut.weight")) {
            const auto shortcut = conv(x, name + ".nin_shortcut");
            return add(shortcut, h);
        }
        return add(x, h);
    }
    PlannedValue attention(const PlannedValue& x, const std::string& name) {
        auto h = norm(x, name + ".norm");
        auto q = conv(h, name + ".q");
        auto k = conv(h, name + ".k");
        auto v = conv(h, name + ".v");
        const auto tokens = x.shape[2] * x.shape[3];
        // to_heads explicitly makes Q/K/V contiguous [B,1,HW,C].
        auto qh = memory.tensor({x.shape[0], 1, tokens, x.shape[1]}, dtype_);
        auto kh = memory.like(qh);
        auto vh = memory.like(qh);
        AttentionGeometry geometry;
        geometry.batch = x.shape[0]; geometry.heads = geometry.kv_heads = 1;
        geometry.query_tokens = geometry.key_tokens = tokens;
        geometry.query_width = geometry.value_width = x.shape[1];
        geometry.dtype = dtype_;
        geometry.normalize_inputs = false;
        const auto native = prepare_attention(card_.cuda_index(), geometry);
        plan_.attention_plans.push_back(native);
        plan_.library_workspace_bytes = std::max(plan_.library_workspace_bytes, native->workspace_bytes());
        ++plan_.operator_invocations;
        plan_.compute_operations += static_cast<double>(x.shape[0]) * tokens * tokens * x.shape[1] * 4.0;
        auto out = memory.tensor(x.shape, dtype_);
        {
            std::vector<PlannedValue> scratch;
            for (const auto bytes : native->storage_allocations())
                scratch.push_back(memory.tensor({static_cast<std::int64_t>(bytes)}, c10::kByte));
        }
        // SDPA output is transposed back to NCHW; cuDNN requires contiguous
        // convolution input for the projection. Its copy overlaps output.
        const auto contiguous = memory.like(out);
        out = conv(contiguous, name + ".proj_out");
        return add(x, out);
    }
    PlannedValue mid(const PlannedValue& x, const std::string& name) {
        auto h = resblock(x, name + ".block_1");
        h = attention(h, name + ".attn_1");
        h = resblock(h, name + ".block_2");
        return h;
    }
    PlannedValue stage(const PlannedValue& x, const std::string& name, bool encode, bool resize) {
        auto h = x;
        for (int block = 0; shapes_.count(name + ".block." + std::to_string(block) + ".conv1.weight"); ++block)
            h = resblock(h, name + ".block." + std::to_string(block));
        if (resize && encode) {
            auto padded = memory.tensor({h.shape[0], h.shape[1], h.shape[2] + 1, h.shape[3] + 1}, dtype_);
            h = conv(padded, name + ".downsample.conv", 2, 0);
        } else if (resize) {
            auto up = memory.tensor({h.shape[0], h.shape[1], h.shape[2] * 2, h.shape[3] * 2}, dtype_);
            h = conv(up, name + ".upsample.conv");
        }
        return h;
    }
    PlannedValue network(const PlannedValue& input, bool encode) {
        auto h = encode ? conv(input, "encoder.conv_in") : conv(input, "post_quant_conv");
        if (encode) {
            for (int level = 0; level < 4; ++level)
                h = stage(h, "encoder.down." + std::to_string(level), true, level < 3);
            h = mid(h, "encoder.mid");
            h = conv(pointwise(norm(h, "encoder.norm_out")), "encoder.conv_out");
            const auto moments = conv(h, "quant_conv");
            auto shape = moments.shape; shape[1] /= 2;
            return memory.reshape(moments, std::move(shape));
        }
        // post_quant_conv output remains owned by AutoencoderKL::decode while
        // the nested decoder executes its complete forward.
        const auto quant = h;
        h = conv(quant, "decoder.conv_in");
        h = mid(h, "decoder.mid");
        for (int level = 3; level >= 0; --level)
            h = stage(h, "decoder.up." + std::to_string(level), false, level > 0);
        h = pointwise(norm(h, "decoder.norm_out"));
        return conv(h, "decoder.conv_out");
    }
    PlannedValue add(const PlannedValue& a, const PlannedValue& b) {
        if (a.shape != b.shape) throw std::logic_error("VAE residual shape mismatch");
        return pointwise(a);
    }
    std::int64_t tiles_for_axis(std::int64_t extent, std::int64_t tile, int overlap) const {
        if (tile >= extent) return 1;
        const auto stride = std::max<std::int64_t>(1, tile - overlap);
        return 1 + (extent - tile + stride - 1) / stride;
    }
    PlannedValue tiled(const PlannedValue& input, bool encode, int tile, int overlap, int max_batch) {
        const auto x = memory.cast(input, dtype_);
        const auto h = encode ? x.shape[2] / 8 : x.shape[2];
        const auto w = encode ? x.shape[3] / 8 : x.shape[3];
        if (tile <= 0 || (tile >= h && tile >= w)) {
            plan_.forward_count = 1;
            return network(x, encode);
        }
        if (encode && tile < 8) throw std::logic_error("VAE encode tile below implemented extent");
        const auto th = std::min<std::int64_t>(tile, h);
        const auto tw = std::min<std::int64_t>(tile, w);
        overlap = std::max(0, overlap);
        if (overlap >= std::min(th, tw)) overlap = static_cast<int>(std::min(th, tw) / 4);
        const auto tiles = tiles_for_axis(h, th, overlap) * tiles_for_axis(w, tw, overlap);
        const auto batch = std::min<std::int64_t>(max_batch, tiles);
        const auto channels = encode ? 4 : 3;
        const auto oh = encode ? h : h * 8, ow = encode ? w : w * 8;
        auto accumulator = memory.tensor({x.shape[0], channels, oh, ow}, c10::kFloat);
        const auto blend = memory.tensor({1, 1, oh, ow}, c10::kFloat);
        const auto fh = encode ? th : th * 8, fw = encode ? tw : tw * 8;
        const auto make_feather = [&](std::int64_t extent) {
            auto mask = memory.tensor({extent}, c10::kFloat);
            if (overlap > 0) {
                const auto fade = std::min<std::int64_t>(encode ? overlap : overlap * 8, extent / 2);
                const auto ramp = memory.tensor({fade + 1}, c10::kFloat);
                const auto reversed = memory.tensor({fade}, c10::kFloat);
            }
            return mask;
        };
        const auto feather_h = make_feather(fh);
        const auto feather_w = make_feather(fw);
        const auto feather = memory.tensor({fh, fw}, c10::kFloat);
        const auto before_operations = plan_.compute_operations;
        const auto before_calls = plan_.operator_invocations;
        const auto groups = (tiles + batch - 1) / batch;
        plan_.forward_count = static_cast<std::uint64_t>(groups);
        const auto trace_group = [&](std::int64_t count) {
            const auto ih = encode ? th * 8 : th, iw = encode ? tw * 8 : tw;
            auto group = memory.tensor({x.shape[0] * count, x.shape[1], ih, iw}, dtype_);
            const auto output = network(group, encode);
            const auto multiply = memory.tensor({x.shape[0], channels, fh, fw}, c10::kFloat);
            (void)multiply;
        };
        const auto full_groups = tiles / batch;
        for (std::int64_t group = 0; group < full_groups; ++group) {
            const auto before_pool = memory.graph_pool_bytes();
            trace_group(batch);
            if (before_pool == memory.graph_pool_bytes()) {
                // Every group's temporaries are dead here. An unchanged pool
                // has the same free size multiset, so all remaining identical
                // groups reuse this exact set of slots.
                const auto traced = static_cast<double>(group + 1);
                const auto remaining = static_cast<std::uint64_t>(full_groups - group - 1);
                plan_.compute_operations += (plan_.compute_operations - before_operations) / traced * remaining;
                plan_.operator_invocations += (plan_.operator_invocations - before_calls)
                    / static_cast<std::uint64_t>(group + 1) * remaining;
                break;
            }
        }
        if (tiles % batch) trace_group(tiles % batch);
        return accumulator;
    }
    PlannedValue overlay(const PlannedValue& image, const GenerateParams& request) {
        if (request.hires_upscale > 1.001f || request.init_image.empty() || request.init_mask.empty())
            return image;
        if (!request.prepared_inpaint)
            throw std::logic_error("VAE overlay plan preceded CPU pixel preparation");
        const auto& prepared = *request.prepared_inpaint;
        if (!prepared.active) return image;
        auto original = memory.tensor(prepared.orig_img.sizes().vec(), c10::kFloat);
        auto overlay = memory.tensor(prepared.overlay_mask.sizes().vec(), c10::kFloat);
        auto mask_proc = memory.tensor(prepared.mask_proc.sizes().vec(), c10::kFloat);
        const auto resize = [&](const PlannedValue& source) {
            if (source.shape[2] == image.shape[2] && source.shape[3] == image.shape[3]) return source;
            return memory.tensor({source.shape[0], source.shape[1], image.shape[2], image.shape[3]}, source.dtype);
        };
        auto orig_out = memory.cast(resize(original), image.dtype);
        auto mask_out = memory.cast(pointwise(resize(overlay)), image.dtype);
        PlannedValue decoded;
        if (prepared.full_res) {
            const auto sx = static_cast<double>(image.shape[3]) / request.width;
            const auto sy = static_cast<double>(image.shape[2]) / request.height;
            const auto x1 = std::clamp(static_cast<int>(prepared.x1 * sx), 0, static_cast<int>(image.shape[3]) - 1);
            const auto y1 = std::clamp(static_cast<int>(prepared.y1 * sy), 0, static_cast<int>(image.shape[2]) - 1);
            const auto x2 = std::clamp(static_cast<int>(prepared.x2 * sx), x1 + 1, static_cast<int>(image.shape[3]));
            const auto y2 = std::clamp(static_cast<int>(prepared.y2 * sy), y1 + 1, static_cast<int>(image.shape[2]));
            auto patch = pointwise(memory.tensor({1, 3, y2 - y1, x2 - x1}, image.dtype));
            decoded = memory.like(orig_out);
        } else decoded = resize(image);
        // Broadcast mask arithmetic has one single-channel complement plus
        // two RGB products, their sum, and the clamped result.
        const auto blend = [&](const PlannedValue& a, const PlannedValue& b) {
            (void)b;
            return pointwise(a);
        };
        return pointwise(blend(blend(orig_out, pointwise(mask_out)), blend(decoded, mask_out)));
    }
private:
    const Shape& weight(const std::string& key) const {
        const auto found = shapes_.find(key);
        if (found == shapes_.end()) throw std::logic_error("VAE prepared weight is missing: " + key);
        return found->second;
    }
    StageResourcePlan& plan_;
    c10::ScalarType dtype_;
    const Gpu& card_;
    std::size_t limit_;
    std::unordered_map<std::string, Shape> shapes_;
};
}

std::vector<StageResourcePlan> sdxl_vae_resource_plans(
    const PreparedSdxlWeights& prepared, const Gpu& card,
    const std::vector<ContentKey>& components, int width, int height,
    bool encode, int overlap, int max_tile_batch, int requested_tile,
    const GenerateParams& request, bool source_prepared_pixels) {
    if (width <= 0 || height <= 0 || width % 8 || height % 8)
        throw std::invalid_argument("VAE resource plan requires positive pixel dimensions divisible by eight");
    max_tile_batch = std::max(1, max_tile_batch);
    std::vector<int> tiles;
    if (requested_tile > 0) tiles.push_back(encode ? std::max(8, requested_tile) : requested_tile);
    else {
        tiles.push_back(0);
        const int minimum = encode ? 8 : 1;
        for (int tile = std::max(width, height) / 16; tile >= minimum; tile /= 2)
            tiles.push_back(tile);
        if (tiles.back() != minimum) tiles.push_back(minimum);
    }
    std::vector<StageResourcePlan> alternatives;
    for (const int tile : tiles) {
        for (int batch = tile ? max_tile_batch : 1;; batch = std::max(1, batch / 2)) {
            StageResourcePlan plan;
            plan.representation = std::string("sdxl-vae-") + (encode ? "encode-" : "decode-")
                + std::to_string(static_cast<int>(prepared.vae_dtype));
            plan.retained_components = components;
            plan.tile_width = plan.tile_height = tile;
            plan.tile_batch = batch;
            VaeStorageTrace trace(plan, prepared, card);
            if (encode) {
                auto uploaded = trace.memory.tensor({1, 3, height, width}, prepared.inference_dtype);
                auto input = source_prepared_pixels ? uploaded : trace.pointwise(trace.pointwise(trace.memory.like(uploaded)));
                uploaded = {};
                const auto image = trace.pointwise(trace.pointwise(input)); // [0,1] to [-1,1]
                const auto latent = trace.tiled(image, true, tile, overlap, batch);
                const auto scaled = trace.pointwise(latent);
                const auto output = trace.memory.cast(scaled, prepared.inference_dtype);
                (void)output;
            } else {
                auto input = trace.memory.external_tensor({1, 4, height / 8, width / 8}, prepared.inference_dtype);
                auto z = trace.pointwise(trace.memory.cast(input, c10::kFloat));
                auto image = trace.tiled(z, false, tile, overlap, batch);
                // Returned image validation may normalize a strided output.
                trace.memory.scratch(sizeof(std::int32_t));
                z = {}; // helper owns the scaled latent until its return
                auto image01 = trace.pointwise(trace.pointwise(trace.pointwise(image)));
                image01 = trace.overlay(image01, request);
                auto rounded = trace.pointwise(trace.pointwise(image01));
                const auto packed = trace.memory.cast(rounded, c10::kByte);
                (void)packed;
            }
            // GPU outputs, temporaries and native scratch share the same
            // per-execution workspace pool. Existing input storage is external.
            plan.activation_bytes = trace.memory.peak_bytes();
            plan.workspace_reuse_bytes = trace.memory.graph_pool_bytes();
            plan.complete = true;
            alternatives.push_back(std::move(plan));
            if (batch == 1) break;
        }
    }
    return alternatives;
}

namespace {
class ClipStorageTrace {
public:
    ClipStorageTrace(StageResourcePlan& plan, const PreparedSdxlWeights& prepared, const Gpu& card)
        : plan(plan), dtype(prepared.inference_dtype), card(card),
          left(*prepared.checkpoint->clip_l), right(*prepared.checkpoint->clip_g) {
        register_clip(false);
        register_clip(true);
    }
    ResourceLiveness memory{true};
    PlannedValue pointwise(const PlannedValue& input) {
        ++plan.operator_invocations;
        plan.compute_operations += ResourceLiveness::bytes(input.shape, c10::kByte);
        return memory.like(input);
    }
    PlannedValue norm(const PlannedValue& input, const Weights&, const std::string&) {
        auto result = memory.like(input);
        const auto rows = input.shape[0] * input.shape[1];
        const auto mean = memory.tensor({rows}, c10::kFloat);
        const auto rstd = memory.tensor({rows}, c10::kFloat);
        ++plan.operator_invocations;
        plan.compute_operations += ResourceLiveness::bytes(input.shape, c10::kByte) * 8.0;
        return result;
    }
    PlannedValue linear(const PlannedValue& input, const Weights& weights, const std::string& name,
                         bool fused = false) {
        const auto& shape = weight(weights, name + (fused ? "_weight" : ".weight"));
        if (shape.size() != 2 || shape[1] != input.shape.back())
            throw std::logic_error("CLIP linear representation mismatch: " + name);
        auto out_shape = input.shape;
        out_shape.back() = shape[0];
        auto output = memory.tensor(out_shape, dtype);
        ++plan.operator_invocations;
        plan.compute_operations += ResourceLiveness::bytes(out_shape, c10::kByte) * shape[1] * 2.0;
        return output;
    }
    PlannedValue attention(const PlannedValue& input, const Weights& weights,
                           const std::string& name, bool g) {
        const auto hidden = input.shape.back();
        const auto heads = hidden / 64;
        PlannedValue fused, q, k, v;
        if (g) {
            fused = linear(input, weights, name + ".in_proj", true);
            q = memory.like(input); k = memory.like(input); v = memory.like(input);
        } else {
            q = linear(input, weights, name + ".q_proj");
            k = linear(input, weights, name + ".k_proj");
            v = linear(input, weights, name + ".v_proj");
        }
        AttentionGeometry geometry;
        geometry.batch = 1; geometry.heads = geometry.kv_heads = heads;
        geometry.query_tokens = geometry.key_tokens = input.shape[1];
        geometry.query_width = geometry.value_width = 64;
        geometry.dtype = dtype; geometry.causal = true;
        geometry.normalize_inputs = false;
        const auto selected = prepare_attention(card.cuda_index(), geometry);
        plan.attention_plans.push_back(selected);
        plan.library_workspace_bytes = std::max(plan.library_workspace_bytes, selected->workspace_bytes());
        ++plan.operator_invocations;
        plan.compute_operations += 4.0 * heads * input.shape[1] * input.shape[1] * 64;
        auto output = memory.like(input);
        {
            std::vector<PlannedValue> scratch;
            for (const auto bytes : selected->storage_allocations())
                scratch.push_back(memory.tensor({static_cast<std::int64_t>(bytes)}, c10::kByte));
        }
        output = memory.like(output); // transpose then contiguous
        return linear(output, weights, name + ".out_proj");
    }
    PlannedValue mlp(const PlannedValue& input, const Weights& weights, const std::string& name, bool g) {
        auto h = linear(input, weights, name + (g ? ".c_fc" : ".fc1"));
        if (g) h = pointwise(h);
        else h = pointwise(pointwise(pointwise(h))); // h * sigmoid(1.702*h)
        return linear(h, weights, name + (g ? ".c_proj" : ".fc2"));
    }
    PlannedValue layer(const PlannedValue& input, const Weights& weights, const std::string& name, bool g) {
        auto h = pointwise(attention(norm(input, weights, name + (g ? ".ln_1" : ".layer_norm1")), weights, name + (g ? ".attn" : ".self_attn"), g));
        h = pointwise(mlp(norm(h, weights, name + (g ? ".ln_2" : ".layer_norm2")), weights, name + ".mlp", g));
        return h;
    }
    std::pair<PlannedValue, PlannedValue> encode(bool g, std::int64_t tokens) {
        const auto& weights = g ? right : left;
        const auto& embedding = weight(weights, g ? "token_embedding.weight" : "embeddings.token_embedding.weight");
        const auto hidden = embedding[1];
        const auto ids = memory.tensor({1, tokens}, c10::kLong);
        PlannedValue positions;
        if (!g) positions = memory.tensor({tokens}, c10::kLong);
        auto x = memory.tensor({1, tokens, hidden}, dtype);
        if (g) x = pointwise(x);
        else {
            const auto pos_embed = memory.like(x);
            x = pointwise(x);
        }
        auto h = x;
        if (!g) x = {};
        PlannedValue sequence;
        const auto layers = g ? right_layers : left_layers - 1;
        for (int layer_index = 0; layer_index < layers; ++layer_index) {
            const auto name = (g ? "transformer.resblocks." : "encoder.layers.") + std::to_string(layer_index);
            h = layer(h, weights, name, g);
            if (g && layer_index + 1 == right_layers - 1) sequence = h;
        }
        if (!g) return {h, {}};
        const auto last = norm(h, weights, "ln_final");
        // One 77-token argmax row uses a single native block, no global
        // reduction staging; both index tensors and selected EOS row remain.
        const auto eos = memory.tensor({1}, c10::kLong);
        const auto batch = memory.tensor({1}, c10::kLong);
        const auto selected = memory.tensor({1, hidden}, dtype);
        const auto pooled = memory.like(selected);
        ++plan.operator_invocations;
        plan.compute_operations += hidden * hidden * 2.0;
        return {sequence, pooled};
    }
    PlannedValue emphasis(const PlannedValue& input) {
        const auto weights = memory.tensor({input.shape[1]}, c10::kFloat);
        const auto fp32 = memory.cast(input, c10::kFloat);
        const auto workspace = fp32_reduction_workspace(card.cuda_index(), input.shape, -1);
        plan.library_workspace_bytes = std::max(plan.library_workspace_bytes, workspace);
        const auto reduce = [&] {
            const auto scalar = memory.tensor({}, c10::kFloat);
            trace_reduction_storage(memory, card.cuda_index(), input.shape, -1, c10::kFloat);
        };
        reduce();
        auto weighted = pointwise(fp32);
        reduce();
        weighted = pointwise(weighted);
        if (dtype == c10::kHalf) {
            const auto mask = memory.tensor(input.shape, c10::kBool);
            weighted = pointwise(pointwise(weighted));
        }
        return memory.cast(weighted, input.dtype);
    }
    void prompt(const PreparedSdxlPrompt& prepared) {
        std::vector<PlannedValue> left_pieces, right_pieces;
        PlannedValue pooled;
        std::int64_t tokens = 0;
        for (std::size_t i = 0; i < prepared.clip_l.size(); ++i) {
            const auto count = static_cast<std::int64_t>(prepared.clip_l[i].tokens.size());
            if (count != 77 || prepared.clip_g[i].tokens.size() != static_cast<std::size_t>(count))
                throw std::logic_error("CLIP prepared chunk differs from positional embedding geometry");
            auto l = encode(false, count).first;
            auto [g, p] = encode(true, count);
            l = emphasis(l); g = emphasis(g);
            left_pieces.push_back(l); right_pieces.push_back(g);
            if (!i) pooled = p;
            tokens += count;
        }
        const auto left_cat = memory.tensor({1, tokens, 768}, dtype);
        const auto right_cat = memory.tensor({1, tokens, 1280}, dtype);
        const auto sequence = memory.tensor({1, tokens, 2048}, dtype);
        memory.scratch(aligned_device_tensor_bytes(sizeof(std::int32_t)));
    }
private:
    Shape weight(const Weights& weights, const std::string& name) const {
        const auto* tensor = weights.get(name);
        if (!tensor || !tensor->defined()) throw std::logic_error("CLIP prepared tensor missing: " + name);
        return tensor->sizes().vec();
    }
    void add(const Weights& weights, const std::string& name) {
        const auto shape = weight(weights, name);
        const auto bytes = ResourceLiveness::bytes(shape, dtype);
        plan.resident_weights_bytes = checked_resource_add(plan.resident_weights_bytes,
            aligned_device_tensor_bytes(bytes));
        plan.initial_h2d_bytes = checked_resource_add(plan.initial_h2d_bytes, bytes);
    }
    void affine(const Weights& weights, const std::string& name) {
        add(weights, name + ".weight"); add(weights, name + ".bias");
    }
    void register_clip(bool g) {
        const auto& weights = g ? right : left;
        if (g) {
            add(weights, "token_embedding.weight"); add(weights, "positional_embedding");
            add(weights, "text_projection"); affine(weights, "ln_final");
        } else {
            add(weights, "embeddings.token_embedding.weight");
            add(weights, "embeddings.position_embedding.weight");
            affine(weights, "final_layer_norm");
        }
        int count = 0;
        for (;; ++count) {
            const auto name = (g ? "transformer.resblocks." : "encoder.layers.") + std::to_string(count);
            const auto probe = name + (g ? ".attn.in_proj_weight" : ".self_attn.q_proj.weight");
            if (!weights.get(probe)) break;
            if (g) {
                add(weights, probe); add(weights, name + ".attn.in_proj_bias");
                affine(weights, name + ".attn.out_proj");
                affine(weights, name + ".ln_1"); affine(weights, name + ".ln_2");
                affine(weights, name + ".mlp.c_fc"); affine(weights, name + ".mlp.c_proj");
            } else {
                for (const auto* projection : {"q_proj", "k_proj", "v_proj", "out_proj"})
                    affine(weights, name + ".self_attn." + projection);
                affine(weights, name + ".layer_norm1"); affine(weights, name + ".layer_norm2");
                affine(weights, name + ".mlp.fc1"); affine(weights, name + ".mlp.fc2");
            }
        }
        if (count != (g ? 32 : 12)) throw std::logic_error("CLIP prepared layer count differs from executable architecture");
        if (g) right_layers = count; else left_layers = count;
    }
    StageResourcePlan& plan;
    c10::ScalarType dtype;
    const Gpu& card;
    const Weights& left;
    const Weights& right;
    int left_layers = 0, right_layers = 0;
};
}

std::vector<StageResourcePlan> sdxl_text_resource_plans(const PreparedSdxlWeights& prepared,
    const PreparedSdxlPrompts& prompts, const Gpu& card, const std::vector<ContentKey>& components) {
    if (!prepared.checkpoint || !prepared.checkpoint->clip_l || !prepared.checkpoint->clip_g)
        throw std::logic_error("CLIP resource plan preceded host weights");
    StageResourcePlan plan;
    plan.representation = "sdxl-clip-" + std::to_string(static_cast<int>(prepared.inference_dtype));
    plan.retained_components = components;
    ClipStorageTrace trace(plan, prepared, card);
    for (const auto& [text, prompt] : prompts.by_text) { (void)text; trace.prompt(prompt); }
    plan.activation_bytes = trace.memory.peak_bytes();
    plan.workspace_reuse_bytes = trace.memory.graph_pool_bytes();
    plan.complete = prepared.baked || prepared.stack.empty();
    return {std::move(plan)};
}

}  // namespace foxburrow

namespace foxburrow {
std::vector<StageResourcePlan> sdxl_denoise_resource_plans(
    const PreparedSdxlWeights& prepared, const SDXLPipeline::EncodedPrompts& conditioning,
    const GenerateParams& request, const Gpu& card, bool hires, int width, int height,
    const std::vector<torch::Tensor>& inputs, const ClipBPE& tokenizer) {
    if (!prepared.unet_representation || !conditioning.valid()) return {};
    torch::NoGradGuard no_grad;
    std::vector<StageResourcePlan> alternatives;
    for (const std::int64_t query_tile : {std::int64_t{0}, std::int64_t{128}}) {
        auto model = make_sdxl_unet_shape(*prepared.unet_representation,
            prepared.inference_dtype, prepared.unet_tuning);
        StageResourcePlan plan;
        plan.representation = "sdxl-unet:" + prepared.unet_key.hash.digest.hex()
            + ":attention-tile=" + std::to_string(query_tile);
        plan.attention_query_tile = query_tile;
        plan.retained_components = {prepared.unet_key};
        plan.resident_weights_bytes = sdxl_unet_layout(model).bytes;
        for (const auto& entry : prepared.unet_representation->keys())
            plan.initial_h2d_bytes = checked_resource_add(plan.initial_h2d_bytes,
                prepared.unet_representation->get(entry)->nbytes());
        if (!fp8::has_fp8_tensorcores(card.device())) {
            for (const auto& entry : model->named_modules()) {
                auto* linear = dynamic_cast<nn::LinearImpl*>(entry.value().get());
                if (!linear || !linear->weight_fp8.defined() || !linear->weight_fp8.numel()) continue;
                MetaAllocationTraceScope expansion(512);
                linear->expand_fp8_to_dense(prepared.inference_dtype);
                const auto retained = expansion.live_bytes();
                plan.resident_weights_bytes = checked_resource_add(plan.resident_weights_bytes, retained);
                plan.transient_load_bytes = std::max(plan.transient_load_bytes,
                    expansion.peak_bytes() - retained);
            }
        }
        torch::Tensor input;
        if (!inputs.empty()) input = at::empty(inputs.front().sizes(),
            inputs.front().options().device(at::kMeta));
        MetaAllocationTraceScope trace(512, true);
        MetaOperatorPlanningScope operators(card.cuda_index(), plan,
            fb::FbCudaAllocator::instance().workspace_grant(card.cuda_index()));
        auto output = sdxl_denoise_metadata_forward(prepared, request, conditioning,
            model, hires, width, height, input, tokenizer);
        plan.output_bytes = aligned_device_tensor_bytes(output.nbytes());
        const auto separated = checked_resource_add(plan.output_bytes, plan.library_workspace_bytes);
        plan.activation_bytes = trace.peak_bytes() > separated ? trace.peak_bytes() - separated : 0;
        plan.workspace_reuse_bytes = trace.graph_pool_bytes();
        plan.complete = true;
        alternatives.push_back(std::move(plan));
        if (!query_tile) {
            MetaAllocationTracePause descriptors;
            bool dominated = true;
            for (const auto& native : alternatives.back().attention_plans) {
                const auto tiled = prepare_attention(card.cuda_index(), native->geometry(), 128);
                if (tiled->workspace_bytes() < native->workspace_bytes()) {
                    dominated = false;
                    break;
                }
            }
            if (dominated) break;
        }
    }
    return alternatives;
}
}
