#include <ATen/cuda/CUDAContext.h>   // getCurrentCUDAStream — lane sync, not device sync
#include "foxburrow/birefnet.hpp"

#include "foxburrow/image_io.hpp"
#include "foxburrow/module_bytes.hpp"
#include "foxburrow/state_dict_loader.hpp"

#include <c10/cuda/CUDAGuard.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace foxburrow {

namespace {

// BN config — eps and momentum match PyTorch defaults (eps=1e-5, momentum=0.1).
torch::nn::BatchNorm2d make_bn(int channels) {
    return torch::nn::BatchNorm2d(
        torch::nn::BatchNorm2dOptions(channels).eps(1e-5).momentum(0.1).affine(true).track_running_stats(true));
}

// 3×3 Conv2d with padding=1.
foxburrow::nn::Conv2d make_conv3x3(int in_ch, int out_ch, bool bias = true) {
    return foxburrow::nn::Conv2d(in_ch, out_ch, /*kernel=*/3, /*stride=*/1, /*padding=*/1,
                                 /*dilation=*/1, /*groups=*/1, /*bias=*/bias);
}

// 1×1 Conv2d with padding=0.
foxburrow::nn::Conv2d make_conv1x1(int in_ch, int out_ch, bool bias = true) {
    return foxburrow::nn::Conv2d(in_ch, out_ch, /*kernel=*/1, /*stride=*/1, /*padding=*/0,
                                 /*dilation=*/1, /*groups=*/1, /*bias=*/bias);
}

}  // namespace

// ---------- ASPPModuleDeformable ----------

ASPPModuleDeformableImpl::ASPPModuleDeformableImpl(int in_channels, int planes,
                                                    int kernel_size, int padding)
{
    atrous_conv = register_module("atrous_conv",
        DeformableConv2d(in_channels, planes, kernel_size, padding, /*bias=*/false));
    bn          = register_module("bn", make_bn(planes));
}

torch::Tensor ASPPModuleDeformableImpl::forward(const torch::Tensor& x) {
    auto y = atrous_conv->forward(x);
    y = bn->forward(y);
    return torch::relu(y);
}

// ---------- ASPPDeformable ----------

ASPPDeformableImpl::ASPPDeformableImpl(int in_channels, int out_channels)
    : inter_channels_(256)
{
    aspp1 = register_module("aspp1",
        ASPPModuleDeformable(in_channels, inter_channels_, /*kernel=*/1, /*padding=*/0));

    // parallel_block_sizes = [1, 3, 7]
    aspp_deforms = register_module("aspp_deforms", torch::nn::ModuleList());
    const int sizes[] = {1, 3, 7};
    for (int k : sizes) {
        aspp_deforms->push_back(
            ASPPModuleDeformable(in_channels, inter_channels_, k, k / 2));
    }

    // global_avg_pool: Sequential[AdaptiveAvgPool2d(1), Conv2d(1×1), BatchNorm2d, ReLU]
    // We use index-named registration so the safetensors keys
    // "global_avg_pool.1.weight" / "global_avg_pool.2.weight" line up.
    global_avg_pool = torch::nn::Sequential();
    global_avg_pool->push_back(torch::nn::AdaptiveAvgPool2d(
        torch::nn::AdaptiveAvgPool2dOptions(1)));                          // .0
    global_avg_pool->push_back(foxburrow::nn::Conv2d(
        in_channels, inter_channels_, /*k=*/1, /*s=*/1, /*p=*/0,
        /*dil=*/1, /*g=*/1, /*bias=*/false));                              // .1
    global_avg_pool->push_back(make_bn(inter_channels_));                  // .2
    global_avg_pool->push_back(torch::nn::ReLU(torch::nn::ReLUOptions(true))); // .3
    register_module("global_avg_pool", global_avg_pool);

    conv1 = register_module("conv1",
        make_conv1x1(inter_channels_ * (2 + 3), out_channels, /*bias=*/false));
    bn1 = register_module("bn1", make_bn(out_channels));
}

torch::Tensor ASPPDeformableImpl::forward(const torch::Tensor& x) {
    auto x1 = aspp1->forward(x);
    std::vector<torch::Tensor> parts;
    parts.push_back(x1);
    for (std::size_t i = 0; i < aspp_deforms->size(); ++i) {
        parts.push_back(aspp_deforms[i]->as<ASPPModuleDeformableImpl>()->forward(x));
    }
    auto x5 = global_avg_pool->forward(x);   // [B, 256, 1, 1]
    namespace F = torch::nn::functional;
    x5 = F::interpolate(x5,
        F::InterpolateFuncOptions()
            .size(std::vector<int64_t>{x1.size(2), x1.size(3)})
            .mode(torch::kBilinear)
            .align_corners(true));
    parts.push_back(x5);

    auto y = torch::cat(parts, /*dim=*/1);   // [B, 256*5, H, W]
    y = conv1->forward(y);
    y = bn1->forward(y);
    y = torch::relu(y);
    // Dropout(0.5) is a no-op in eval mode; omit.
    return y;
}

// ---------- BasicDecBlk ----------

BasicDecBlkImpl::BasicDecBlkImpl(int in_channels, int out_channels, int inter_channels) {
    conv_in  = register_module("conv_in",  make_conv3x3(in_channels, inter_channels, /*bias=*/true));
    bn_in    = register_module("bn_in",    make_bn(inter_channels));
    dec_att  = register_module("dec_att",  ASPPDeformable(inter_channels, inter_channels));
    conv_out = register_module("conv_out", make_conv3x3(inter_channels, out_channels, /*bias=*/true));
    bn_out   = register_module("bn_out",   make_bn(out_channels));
}

torch::Tensor BasicDecBlkImpl::forward(const torch::Tensor& x_in) {
    // Python order:  conv_in → bn_in → relu → dec_att → conv_out → bn_out
    auto x = conv_in->forward(x_in);
    x = bn_in->forward(x);
    x = torch::relu(x);
    x = dec_att->forward(x);
    x = conv_out->forward(x);
    x = bn_out->forward(x);
    return x;
}

// ---------- BasicLatBlk ----------

BasicLatBlkImpl::BasicLatBlkImpl(int in_channels, int out_channels) {
    conv = register_module("conv", make_conv1x1(in_channels, out_channels, /*bias=*/true));
}

torch::Tensor BasicLatBlkImpl::forward(const torch::Tensor& x) {
    return conv->forward(x);
}

// ---------- SimpleConvs ----------

SimpleConvsImpl::SimpleConvsImpl(int in_channels, int out_channels, int inter_channels) {
    conv1    = register_module("conv1",    make_conv3x3(in_channels, inter_channels, /*bias=*/true));
    conv_out = register_module("conv_out", make_conv3x3(inter_channels, out_channels, /*bias=*/true));
}

torch::Tensor SimpleConvsImpl::forward(const torch::Tensor& x) {
    return conv_out->forward(conv1->forward(x));
}

// ---------- BiRefNetDecoder ----------

BiRefNetDecoderImpl::BiRefNetDecoderImpl(const std::vector<int>& channels)
    : channels_(channels)
{
    if (channels.size() != 4) {
        throw std::invalid_argument("BiRefNetDecoder: expected 4 channels");
    }
    const int c0 = channels[0], c1 = channels[1], c2 = channels[2], c3 = channels[3];
    const int N_dec_ipt = 0;   // unused branch with ipt_cha_opt=1
    (void)N_dec_ipt;

    // ipt_blkN: in = 2^(10-2N) * 3 (i.e. patches at progressively coarser strides),
    // out = channels[k]//8 for the level it slots into.
    ipt_blk5 = register_module("ipt_blk5", SimpleConvs(/*in=*/3072, c0 / 8));
    ipt_blk4 = register_module("ipt_blk4", SimpleConvs(/*in=*/ 768, c0 / 8));
    ipt_blk3 = register_module("ipt_blk3", SimpleConvs(/*in=*/ 192, c1 / 8));
    ipt_blk2 = register_module("ipt_blk2", SimpleConvs(/*in=*/  48, c2 / 8));
    ipt_blk1 = register_module("ipt_blk1", SimpleConvs(/*in=*/   3, c3 / 8));

    decoder_block4 = register_module("decoder_block4", BasicDecBlk(c0 + c0 / 8, c1));
    decoder_block3 = register_module("decoder_block3", BasicDecBlk(c1 + c0 / 8, c2));
    decoder_block2 = register_module("decoder_block2", BasicDecBlk(c2 + c1 / 8, c3));
    decoder_block1 = register_module("decoder_block1", BasicDecBlk(c3 + c2 / 8, c3 / 2));

    lateral_block4 = register_module("lateral_block4", BasicLatBlk(c1, c1));
    lateral_block3 = register_module("lateral_block3", BasicLatBlk(c2, c2));
    lateral_block2 = register_module("lateral_block2", BasicLatBlk(c3, c3));

    conv_ms_spvn_4 = register_module("conv_ms_spvn_4", make_conv1x1(c1, 1));
    conv_ms_spvn_3 = register_module("conv_ms_spvn_3", make_conv1x1(c2, 1));
    conv_ms_spvn_2 = register_module("conv_ms_spvn_2", make_conv1x1(c3, 1));

    // gdt_convs_N = Sequential(Conv3x3, BN, ReLU)
    auto make_gdt_seq = [&](int in_ch) {
        auto s = torch::nn::Sequential();
        s->push_back(make_conv3x3(in_ch, 16, /*bias=*/true));     // .0
        s->push_back(make_bn(16));                                // .1
        s->push_back(torch::nn::ReLU(torch::nn::ReLUOptions(true))); // .2
        return s;
    };
    gdt_convs_4 = register_module("gdt_convs_4", make_gdt_seq(c1));
    gdt_convs_3 = register_module("gdt_convs_3", make_gdt_seq(c2));
    gdt_convs_2 = register_module("gdt_convs_2", make_gdt_seq(c3));

    // gdt_convs_{pred,attn}_N are Sequential(Conv2d(16,1,1,1,0)) — single 1×1 conv.
    // Register the single conv at name "<container>.0" by using a Sequential.
    auto add_seq_conv = [&](const char* name, foxburrow::nn::Conv2d& slot, int in_ch) {
        slot = make_conv1x1(in_ch, 1);
        // Wrap in a sequential-style key path. The simplest match for the
        // safetensors key "gdt_convs_pred_2.0.weight" is to put the conv
        // INSIDE a torch::nn::Sequential and register that. But we can
        // achieve the same by registering with the suffix ".0" via the
        // register_module path: torch::nn::Module nests by submodule name.
        // Easiest: register a tiny inner module that contains slot at "0".
        // For our state_dict_loader (which uses dotted hierarchy), the
        // dotted path comes from the submodule registration chain.
        auto inner = torch::nn::Sequential(slot);
        register_module(name, inner);
    };
    add_seq_conv("gdt_convs_pred_4", gdt_convs_pred_4_0, 16);
    add_seq_conv("gdt_convs_pred_3", gdt_convs_pred_3_0, 16);
    add_seq_conv("gdt_convs_pred_2", gdt_convs_pred_2_0, 16);
    add_seq_conv("gdt_convs_attn_4", gdt_convs_attn_4_0, 16);
    add_seq_conv("gdt_convs_attn_3", gdt_convs_attn_3_0, 16);
    add_seq_conv("gdt_convs_attn_2", gdt_convs_attn_2_0, 16);

    conv_out1_0 = make_conv1x1(c3 / 2 + c3 / 8, 1);
    auto s_out1 = torch::nn::Sequential(conv_out1_0);
    register_module("conv_out1", s_out1);
}

namespace {

// Spatial-tile splitter (image2patches / get_patches_batch). For an image
// `x` [B, 3, Hx, Wx] and a feature map `p` of shape [_, _, Hp, Wp], split x
// into Hx/Hp × Wx/Wp tiles of size Hp × Wp and concat them along the
// CHANNEL dim → [B, 3 * (Hx/Hp) * (Wx/Wp), Hp, Wp].
torch::Tensor get_patches_batch(const torch::Tensor& x, int Hp, int Wp) {
    const int B  = static_cast<int>(x.size(0));
    const int C  = static_cast<int>(x.size(1));
    const int Hx = static_cast<int>(x.size(2));
    const int Wx = static_cast<int>(x.size(3));
    if (Hx % Hp != 0 || Wx % Wp != 0) {
        throw std::runtime_error("get_patches_batch: image dims not divisible by patch dims");
    }
    const int nh = Hx / Hp;
    const int nw = Wx / Wp;
    // [B, C, nh, Hp, nw, Wp] → permute → [B, nh*nw, C, Hp, Wp] → flatten
    auto y = x.view({B, C, nh, Hp, nw, Wp})
              .permute({0, 2, 4, 1, 3, 5})
              .contiguous()
              .view({B, nh * nw * C, Hp, Wp});
    return y;
}

torch::Tensor interp_to(const torch::Tensor& x, int64_t H, int64_t W) {
    namespace F = torch::nn::functional;
    return F::interpolate(x,
        F::InterpolateFuncOptions()
            .size(std::vector<int64_t>{H, W})
            .mode(torch::kBilinear)
            .align_corners(true));
}

}  // namespace

std::vector<torch::Tensor> BiRefNetDecoderImpl::forward(
    const std::vector<torch::Tensor>& features)
{
    if (features.size() != 5) throw std::invalid_argument("decoder: need 5 features");
    auto x  = features[0];   // input image (full res)
    auto x1 = features[1];
    auto x2 = features[2];
    auto x3 = features[3];
    auto x4 = features[4];   // already squeezed (output of squeeze_module)

    // --- level 4 ---
    {
        auto patches = get_patches_batch(x, static_cast<int>(x4.size(2)),
                                           static_cast<int>(x4.size(3)));
        x4 = torch::cat({x4, ipt_blk5->forward(patches)}, /*dim=*/1);
    }
    auto p4 = decoder_block4->forward(x4);
    auto m4 = conv_ms_spvn_4->forward(p4);
    {
        auto p4_gdt = gdt_convs_4->forward(p4);
        auto attn = gdt_convs_attn_4_0->forward(p4_gdt).sigmoid();
        p4 = p4 * attn;
    }
    auto _p4 = interp_to(p4, x3.size(2), x3.size(3));
    auto _p3 = _p4 + lateral_block4->forward(x3);

    // --- level 3 ---
    {
        auto patches = get_patches_batch(x, static_cast<int>(_p3.size(2)),
                                           static_cast<int>(_p3.size(3)));
        _p3 = torch::cat({_p3, ipt_blk4->forward(patches)}, /*dim=*/1);
    }
    auto p3 = decoder_block3->forward(_p3);
    auto m3 = conv_ms_spvn_3->forward(p3);
    {
        auto p3_gdt = gdt_convs_3->forward(p3);
        auto attn = gdt_convs_attn_3_0->forward(p3_gdt).sigmoid();
        p3 = p3 * attn;
    }
    auto _p3i = interp_to(p3, x2.size(2), x2.size(3));
    auto _p2 = _p3i + lateral_block3->forward(x2);

    // --- level 2 ---
    {
        auto patches = get_patches_batch(x, static_cast<int>(_p2.size(2)),
                                           static_cast<int>(_p2.size(3)));
        _p2 = torch::cat({_p2, ipt_blk3->forward(patches)}, /*dim=*/1);
    }
    auto p2 = decoder_block2->forward(_p2);
    auto m2 = conv_ms_spvn_2->forward(p2);
    {
        auto p2_gdt = gdt_convs_2->forward(p2);
        auto attn = gdt_convs_attn_2_0->forward(p2_gdt).sigmoid();
        p2 = p2 * attn;
    }
    auto _p2i = interp_to(p2, x1.size(2), x1.size(3));
    auto _p1 = _p2i + lateral_block2->forward(x1);

    // --- level 1 ---
    {
        auto patches = get_patches_batch(x, static_cast<int>(_p1.size(2)),
                                           static_cast<int>(_p1.size(3)));
        _p1 = torch::cat({_p1, ipt_blk2->forward(patches)}, /*dim=*/1);
    }
    _p1 = decoder_block1->forward(_p1);
    _p1 = interp_to(_p1, x.size(2), x.size(3));
    {
        auto patches = get_patches_batch(x, static_cast<int>(_p1.size(2)),
                                           static_cast<int>(_p1.size(3)));
        _p1 = torch::cat({_p1, ipt_blk1->forward(patches)}, /*dim=*/1);
    }
    auto p1_out = conv_out1_0->forward(_p1);

    return {m4, m3, m2, p1_out};
}

// ---------- BiRefNet wrapper ----------

BiRefNetImpl::BiRefNetImpl() {
    bb = register_module("bb", SwinTransformer(
        /*patch_size=*/4, /*in_ch=*/3, /*embed_dim=*/192,
        /*depths=*/std::vector<int>{2, 2, 18, 2},
        /*heads=*/std::vector<int>{6, 12, 24, 48},
        /*window=*/12));

    // After mul_scl_ipt='cat' doubling, channels become [3072, 1536, 768, 384].
    // The squeeze_module is a single BasicDecBlk(5760, 3072) — input adds
    // sum(cxt) = 384 + 768 + 1536 = 2688 to the 3072 x4 channels.
    squeeze_module = torch::nn::Sequential(BasicDecBlk(5760, 3072));
    register_module("squeeze_module", squeeze_module);

    decoder = register_module("decoder",
        BiRefNetDecoder(std::vector<int>{3072, 1536, 768, 384}));
}

std::vector<torch::Tensor> BiRefNetImpl::forward(const torch::Tensor& x) {
    // Run Swin twice — full resolution and half-resolution — and concat the
    // outputs along channel (mul_scl_ipt='cat'). Both runs see the same
    // network, just different image sizes.
    auto outs_full = bb->forward(x);
    // Half-resolution pass. Pass an EXPLICIT output size rather than
    // scale_factor=0.5.
    //
    // A float scale_factor makes ATen emit the "default behavior for
    // interpolate/upsample with float scale_factor changed in 1.6.0" warning on
    // every single bgremove — because with recompute_scale_factor unset it now
    // uses the scale directly and derives the output size as
    // floor(input * scale), rather than the pre-1.6 computed-size behaviour.
    //
    // floor(H * 0.5) is exactly integer H / 2 for non-negative H, so computing
    // the size here is bit-identical to what ATen does today — this changes no
    // output, it just states the intent unambiguously and pins the semantics so
    // a future libtorch default can't silently move them. Every other
    // interpolate in this file already passes .size(); this was the last one
    // that didn't.
    const int64_t half_h = x.size(2) / 2;
    const int64_t half_w = x.size(3) / 2;
    auto x_half = torch::nn::functional::interpolate(
        x, torch::nn::functional::InterpolateFuncOptions()
              .size(std::vector<int64_t>{half_h, half_w})
              .mode(torch::kBilinear)
              .align_corners(true));
    auto outs_half = bb->forward(x_half);

    auto upcat = [](const torch::Tensor& a, const torch::Tensor& b) {
        auto b_up = torch::nn::functional::interpolate(
            b, torch::nn::functional::InterpolateFuncOptions()
                  .size(std::vector<int64_t>{a.size(2), a.size(3)})
                  .mode(torch::kBilinear)
                  .align_corners(true));
        return torch::cat({a, b_up}, /*dim=*/1);
    };
    auto x1 = upcat(outs_full[0], outs_half[0]);
    auto x2 = upcat(outs_full[1], outs_half[1]);
    auto x3 = upcat(outs_full[2], outs_half[2]);
    auto x4 = upcat(outs_full[3], outs_half[3]);

    // cxt: concat F.interpolate(x1, x4_size), F.interpolate(x2, x4_size),
    // F.interpolate(x3, x4_size) and the existing x4 — order = the last
    // `len(cxt)=3` entries of `[x1, x2, x3]`, then x4.
    auto h_to_4 = [&](const torch::Tensor& t) {
        return torch::nn::functional::interpolate(
            t, torch::nn::functional::InterpolateFuncOptions()
                  .size(std::vector<int64_t>{x4.size(2), x4.size(3)})
                  .mode(torch::kBilinear)
                  .align_corners(true));
    };
    auto x4_cat = torch::cat({h_to_4(x1), h_to_4(x2), h_to_4(x3), x4}, /*dim=*/1);

    // Squeeze module (one BasicDecBlk).
    auto x4_sq = squeeze_module->forward(x4_cat);

    return decoder->forward({x, x1, x2, x3, x4_sq});
}

// ---------- Loader ----------

BiRefNet build_birefnet_structure(torch::Device device, c10::ScalarType dtype)
{
    auto model = BiRefNet();
    model->to(device, dtype);
    // libtorch's Module::to(device, dtype) converts EVERY buffer to the new
    // dtype, including integer index buffers. PyTorch's Python equivalent
    // skips integer tensors. We restore the Swin attention's relative-position
    // index buffers back to int64 before loading weights, otherwise the
    // index_select inside WindowAttention raises "gather: expected int32/int64".
    // Descend through every submodule and restore each WindowAttention's
    // relative_position_index back to int64 (Module::to converts it to half,
    // which then explodes inside index_select).
    for (const auto& mod : model->modules(/*include_self=*/true)) {
        if (auto* wa = mod->as<WindowAttentionImpl>()) {
            // set_data() mutates the underlying TensorImpl referenced by both
            // the member and the buffer dict, so both stay in sync.
            wa->relative_position_index.set_data(
                wa->relative_position_index.to(torch::kInt64));
        }
    }
    return model;
}

LoadedBiRefNet build_birefnet(const std::filesystem::path& weights_path,
                              torch::Device device, c10::ScalarType dtype,
                              std::optional<FileVersion> expected_version)
{
    auto wf = SafetensorsFile::open(weights_path, expected_version);

    // Bracket the on-device materialisation with the caching allocator's
    // per-process allocated_bytes; floor with the exact storage footprint.
    const std::size_t alloc_before = allocated_bytes_on(device);
    // SHARED with the host-master path (BgremoverModel phase B), deliberately.
    // This function does more than "construct": the int64 index-buffer restore
    // above is load-bearing, and a second caller that re-implemented
    // construction WITHOUT it produced exactly the documented explosion --
    // "gather(): Expected dtype int32/int64 for index" inside WindowAttention.
    // One definition of a correctly-shaped BiRefNet, used by both paths.
    auto model = build_birefnet_structure(device, dtype);
    auto stats = load_state_dict_with_prefix(*model, *wf, /*prefix=*/"", device, dtype);

    if (!stats.missing.empty() || !stats.shape_mismatches.empty()) {
        spdlog::warn("BiRefNet load: missing={} mismatched={} unused={}",
                     stats.missing.size(), stats.shape_mismatches.size(),
                     stats.unused.size());
        for (std::size_t i = 0; i < std::min<std::size_t>(stats.missing.size(), 16); ++i) {
            spdlog::warn("  MISSING: {}", stats.missing[i]);
        }
        for (std::size_t i = 0; i < std::min<std::size_t>(stats.shape_mismatches.size(), 16); ++i) {
            spdlog::warn("  MISMATCH: {}", stats.shape_mismatches[i]);
        }
        for (std::size_t i = 0; i < std::min<std::size_t>(stats.unused.size(), 16); ++i) {
            spdlog::warn("  UNUSED: {}", stats.unused[i]);
        }
    }
    model->eval();
    if (device.is_cuda()) {
        c10::cuda::CUDAGuard g(device);
        at::cuda::getCurrentCUDAStream(device.index()).synchronize();
    }
    const std::size_t alloc_after = allocated_bytes_on(device);
    const std::size_t measured = std::max(
        (alloc_after > alloc_before) ? (alloc_after - alloc_before) : std::size_t{0},
        resident_module_bytes(*model, device));
    spdlog::info("BiRefNet: loaded {} params + {} buffers ({:.1f} MiB resident) on {} @ {}, unused={}",
                 stats.params_loaded, stats.buffers_loaded,
                 measured / (1024.0 * 1024.0),
                 device.str(), c10::toString(dtype), stats.unused.size());
    LoadedBiRefNet out;
    out.model = model;
    out.bytes = measured;
    return out;
}

// ---------- Preprocessing / postprocessing ----------

torch::Tensor birefnet_preprocess(const torch::Tensor& rgba_or_rgb_u8_hwc,
                                  torch::Device device,
                                  c10::ScalarType dtype)
{
    if (rgba_or_rgb_u8_hwc.dim() != 3 ||
        rgba_or_rgb_u8_hwc.scalar_type() != torch::kUInt8) {
        throw std::invalid_argument("birefnet_preprocess: input must be [H, W, C] uint8");
    }
    const int C = static_cast<int>(rgba_or_rgb_u8_hwc.size(2));
    if (C != 3 && C != 4) {
        throw std::invalid_argument("birefnet_preprocess: expected 3 or 4 channel input");
    }

    // Drop alpha if present (BiRefNet processes 3-channel RGB).
    auto rgb_u8 = (C == 4) ? rgba_or_rgb_u8_hwc.slice(2, 0, 3).contiguous()
                            : rgba_or_rgb_u8_hwc;

    // BILINEAR resize to 1024×1024. We don't have a Lanczos-quality BILINEAR
    // in stb (its built-in TRIANGLE is similar but not bit-exact with PIL).
    // Use libtorch's bilinear interpolate after a [C, H, W] float cast.
    auto x = rgb_u8.to(torch::kFloat32).div_(255.0f)
                   .permute({2, 0, 1}).unsqueeze(0).contiguous();
    namespace F = torch::nn::functional;
    x = F::interpolate(x,
        F::InterpolateFuncOptions()
            .size(std::vector<int64_t>{1024, 1024})
            .mode(torch::kBilinear)
            .align_corners(false))
        .clamp(0.0f, 1.0f);

    // ImageNet normalize.
    const float mean_[] = {0.485f, 0.456f, 0.406f};
    const float std_[]  = {0.229f, 0.224f, 0.225f};
    auto mean = torch::from_blob(const_cast<float*>(mean_), {1, 3, 1, 1},
                                 torch::TensorOptions().dtype(torch::kFloat32)).clone();
    auto std_t = torch::from_blob(const_cast<float*>(std_), {1, 3, 1, 1},
                                  torch::TensorOptions().dtype(torch::kFloat32)).clone();
    x = (x - mean) / std_t;
    return x.to(device, dtype, /*non_blocking=*/false, /*copy=*/false);
}

torch::Tensor birefnet_postprocess_alpha(const torch::Tensor& logit_2d,
                                         int orig_h, int orig_w)
{
    // logit_2d: [H_lat, W_lat] raw → sigmoid → [0, 1] → resize → uint8.
    auto p = logit_2d.to(torch::kFloat32).sigmoid().clamp(0.0f, 1.0f);
    if (p.dim() == 2) p = p.unsqueeze(0).unsqueeze(0);   // [1, 1, H, W]
    namespace F = torch::nn::functional;
    auto up = F::interpolate(p,
        F::InterpolateFuncOptions()
            .size(std::vector<int64_t>{orig_h, orig_w})
            .mode(torch::kBilinear)
            .align_corners(false));
    auto u8 = (up * 255.0f).round().clamp(0.0f, 255.0f).to(torch::kUInt8).cpu();
    return u8.squeeze(0).squeeze(0).contiguous();   // [orig_h, orig_w]
}

}  // namespace foxburrow
