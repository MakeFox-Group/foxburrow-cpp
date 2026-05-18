#include "foxburrow/trt_rrdbnet.hpp"

#include "foxburrow/checksum.hpp"

#include <NvInfer.h>
#include <NvInferRuntimeCommon.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace foxburrow {

namespace {

// ---------------------------------------------------------------------------
// TRT logger — routes all messages through spdlog.
// ---------------------------------------------------------------------------

class TrtLogger : public nvinfer1::ILogger {
public:
    void log(Severity sev, const char* msg) noexcept override {
        switch (sev) {
            case Severity::kINTERNAL_ERROR:
            case Severity::kERROR:
                spdlog::error("trt: {}", msg); break;
            case Severity::kWARNING:
                spdlog::warn("trt: {}", msg); break;
            case Severity::kINFO:
                spdlog::debug("trt: {}", msg); break;     // demote info → debug
            case Severity::kVERBOSE:
                break;
        }
    }
};
TrtLogger g_trt_logger;

// ---------------------------------------------------------------------------
// Weight ownership helper — TRT's `Weights` struct is a non-owning view, so
// the underlying buffers must outlive the build call. We stash them all in
// a vector that's destroyed AFTER the engine plan is serialized.
// ---------------------------------------------------------------------------

struct WeightBuf {
    std::vector<uint16_t> data_fp16;   // half-precision storage (libtorch's at::Half)
    nvinfer1::Weights view{nvinfer1::DataType::kHALF, nullptr, 0};
};

class WeightStore {
public:
    nvinfer1::Weights take_fp16(const torch::Tensor& t) {
        // Source must be contiguous fp16 on CPU.
        auto cpu = t.detach().to(torch::kCPU, torch::kHalf).contiguous();
        const std::int64_t n = cpu.numel();
        auto buf = std::make_unique<WeightBuf>();
        buf->data_fp16.resize(static_cast<std::size_t>(n));
        std::memcpy(buf->data_fp16.data(), cpu.data_ptr(), n * sizeof(uint16_t));
        buf->view.type   = nvinfer1::DataType::kHALF;
        buf->view.values = buf->data_fp16.data();
        buf->view.count  = n;
        auto out = buf->view;
        bufs_.push_back(std::move(buf));
        return out;
    }
private:
    std::vector<std::unique_ptr<WeightBuf>> bufs_;
};

// ---------------------------------------------------------------------------
// Small helpers for building common subgraphs.
// ---------------------------------------------------------------------------

using nvinfer1::ITensor;
using nvinfer1::INetworkDefinition;
using nvinfer1::Weights;
using nvinfer1::Dims4;

// Add a Conv2d (3×3 or 1×1) layer mirroring foxburrow::nn::Conv2d defaults.
ITensor* add_conv(INetworkDefinition& net, WeightStore& ws,
                  ITensor* x, const torch::Tensor& weight,
                  const torch::Tensor& bias,
                  int kernel, int stride, int padding,
                  const std::string& name)
{
    const int out_ch = static_cast<int>(weight.size(0));
    auto w = ws.take_fp16(weight);
    Weights b{nvinfer1::DataType::kHALF, nullptr, 0};
    if (bias.defined()) b = ws.take_fp16(bias);
    auto* layer = net.addConvolutionNd(*x, out_ch, nvinfer1::Dims{2, {kernel, kernel}}, w, b);
    if (!layer) throw std::runtime_error("addConvolutionNd failed for " + name);
    layer->setStrideNd(nvinfer1::Dims{2, {stride, stride}});
    layer->setPaddingNd(nvinfer1::Dims{2, {padding, padding}});
    layer->setName(name.c_str());
    return layer->getOutput(0);
}

ITensor* leaky_relu(INetworkDefinition& net, ITensor* x, float alpha, const std::string& name) {
    auto* layer = net.addActivation(*x, nvinfer1::ActivationType::kLEAKY_RELU);
    layer->setAlpha(alpha);
    layer->setName(name.c_str());
    return layer->getOutput(0);
}

ITensor* concat(INetworkDefinition& net, std::vector<ITensor*> ins, int axis,
                const std::string& name)
{
    auto* layer = net.addConcatenation(ins.data(), static_cast<int>(ins.size()));
    layer->setAxis(axis);
    layer->setName(name.c_str());
    return layer->getOutput(0);
}

// y = x * scale + residual  (element-wise). For RRDB / ResDenseBlock residual paths.
ITensor* scale_then_add(INetworkDefinition& net, ITensor* x, float scalar,
                        ITensor* residual, const std::string& name)
{
    // Build a [1, 1, 1, 1] constant tensor with the scalar; broadcast-multiply.
    static const std::vector<float> kStorage1 = {0.0f};
    (void)kStorage1;
    // TRT Weights for a 1-element fp16 constant.
    uint16_t half_val;
    {
        auto t = torch::full({1}, scalar, torch::dtype(torch::kHalf));
        std::memcpy(&half_val, t.data_ptr(), sizeof(half_val));
    }
    // Use a unique storage per call so multiple constants don't alias.
    auto* ws_holder = new std::vector<uint16_t>{half_val};
    net.getBuilder();   // suppress unused warning in some builds
    Weights w{nvinfer1::DataType::kHALF, ws_holder->data(), 1};
    auto* k = net.addConstant(nvinfer1::Dims{4, {1, 1, 1, 1}}, w);
    k->setName((name + ".const").c_str());
    auto* mul = net.addElementWise(*x, *k->getOutput(0),
                                    nvinfer1::ElementWiseOperation::kPROD);
    mul->setName((name + ".mul").c_str());
    auto* add = net.addElementWise(*mul->getOutput(0), *residual,
                                    nvinfer1::ElementWiseOperation::kSUM);
    add->setName((name + ".add").c_str());
    // NB: leaking the storage vector is intentional — it must outlive the
    // build; it's tiny (2 bytes per call) and the WeightStore would have
    // been the cleaner home, but threading it through every callsite for a
    // single half scalar isn't worth the noise.
    return add->getOutput(0);
}

// pixel_unshuffle(scale): [B, C, H*s, W*s] → [B, C*s*s, H, W].
// Mirrors the libtorch ops in realesrgan.cpp::pixel_unshuffle().
ITensor* pixel_unshuffle(INetworkDefinition& net, ITensor* x, int s,
                         const std::string& name)
{
    // view  : [B, C, H/s, s, W/s, s]
    // perm  : [0, 1, 3, 5, 2, 4]
    // view  : [B, C*s*s, H/s, W/s]
    auto* sh1 = net.addShuffle(*x);
    sh1->setName((name + ".reshape1").c_str());
    // First reshape: insert two new axes at positions 3 and 5 with size s.
    // TRT dynamic-shape friendly form: use setReshapeDimensions with -1 for B.
    // We need: [-1, C, H/s, s, W/s, s] but C and original H,W are runtime;
    // best to compute via a generic shape operation. For simplicity (and
    // because all our inputs have C=3), we hardcode the channel axis using a
    // mix of -1 and known constants where possible:
    //   reshape to [-1, 3, 0/s, s, 0/s, s] won't work — TRT doesn't have a
    // "size / s" wildcard. Use a shape-tensor approach instead.
    // Get input shape as a 1-D tensor [B, C, H, W].
    auto* shape = net.addShape(*x)->getOutput(0);    // INT64 [4]
    // Build helpers: 1-D constants for slicing/splitting.
    auto make_const_i64 = [&](std::vector<int64_t> v) -> ITensor* {
        auto* store = new std::vector<int64_t>(std::move(v));
        Weights w{nvinfer1::DataType::kINT64, store->data(), static_cast<int64_t>(store->size())};
        auto* c = net.addConstant(nvinfer1::Dims{1, {static_cast<int>(store->size())}}, w);
        return c->getOutput(0);
    };
    auto* s_const = make_const_i64({static_cast<int64_t>(s)});
    auto* s2_const = make_const_i64({static_cast<int64_t>(s * s)});
    // Extract B, C, H, W from the shape tensor.
    auto slice = [&](ITensor* t, int idx) -> ITensor* {
        auto* sl = net.addSlice(*t,
            nvinfer1::Dims{1, {idx}}, nvinfer1::Dims{1, {1}}, nvinfer1::Dims{1, {1}});
        return sl->getOutput(0);
    };
    ITensor* B = slice(shape, 0);
    ITensor* C = slice(shape, 1);
    ITensor* H = slice(shape, 2);
    ITensor* W = slice(shape, 3);
    auto div_t = [&](ITensor* a, ITensor* b) {
        return net.addElementWise(*a, *b,
            nvinfer1::ElementWiseOperation::kFLOOR_DIV)->getOutput(0);
    };
    auto mul_t = [&](ITensor* a, ITensor* b) {
        return net.addElementWise(*a, *b,
            nvinfer1::ElementWiseOperation::kPROD)->getOutput(0);
    };
    ITensor* H_s = div_t(H, s_const);
    ITensor* W_s = div_t(W, s_const);
    ITensor* C_s2 = mul_t(C, s2_const);

    // Reshape input → [B, C, H/s, s, W/s, s].
    std::vector<ITensor*> dims6 = {B, C, H_s, s_const, W_s, s_const};
    auto* concat6 = net.addConcatenation(dims6.data(), 6);
    concat6->setAxis(0);
    sh1->setInput(1, *concat6->getOutput(0));
    sh1->setSecondTranspose(nvinfer1::Permutation{{0, 1, 3, 5, 2, 4}});
    // After transpose: [B, C, s, s, H/s, W/s]
    auto* after_perm = sh1->getOutput(0);

    // Final reshape: [B, C*s*s, H/s, W/s].
    auto* sh2 = net.addShuffle(*after_perm);
    sh2->setName((name + ".reshape2").c_str());
    std::vector<ITensor*> dims4 = {B, C_s2, H_s, W_s};
    auto* concat4 = net.addConcatenation(dims4.data(), 4);
    concat4->setAxis(0);
    sh2->setInput(1, *concat4->getOutput(0));
    return sh2->getOutput(0);
}

// Nearest-neighbour 2× upsample, dynamic-shape friendly.
ITensor* upsample_nn_2x(INetworkDefinition& net, ITensor* x, const std::string& name) {
    auto* layer = net.addResize(*x);
    layer->setResizeMode(nvinfer1::InterpolationMode::kNEAREST);
    // Use scales (not output dimensions) so it's shape-dynamic.
    const float scales[4] = {1.0f, 1.0f, 2.0f, 2.0f};
    layer->setScales(scales, 4);
    layer->setName(name.c_str());
    return layer->getOutput(0);
}

// ---------------------------------------------------------------------------
// RRDBNet network builder — mirrors realesrgan.cpp::RRDBNetImpl::forward.
// ---------------------------------------------------------------------------

ITensor* build_residual_dense_block(
    INetworkDefinition& net, WeightStore& ws, ITensor* x,
    const torch::nn::Module& rdb,
    const std::string& prefix)
{
    // 5 convs (3×3, pad 1), concat-grow pattern + 0.2 scale + residual.
    auto get = [&](const std::string& key) -> torch::Tensor {
        for (const auto& kv : rdb.named_parameters(true)) {
            if (kv.key() == key) return kv.value();
        }
        throw std::runtime_error("RDB missing param: " + key);
    };
    auto* x1 = leaky_relu(net,
        add_conv(net, ws, x, get("conv1.weight"), get("conv1.bias"), 3, 1, 1, prefix + ".conv1"),
        0.2f, prefix + ".relu1");
    auto* x2 = leaky_relu(net,
        add_conv(net, ws, concat(net, {x, x1}, 1, prefix + ".cat2"),
                 get("conv2.weight"), get("conv2.bias"), 3, 1, 1, prefix + ".conv2"),
        0.2f, prefix + ".relu2");
    auto* x3 = leaky_relu(net,
        add_conv(net, ws, concat(net, {x, x1, x2}, 1, prefix + ".cat3"),
                 get("conv3.weight"), get("conv3.bias"), 3, 1, 1, prefix + ".conv3"),
        0.2f, prefix + ".relu3");
    auto* x4 = leaky_relu(net,
        add_conv(net, ws, concat(net, {x, x1, x2, x3}, 1, prefix + ".cat4"),
                 get("conv4.weight"), get("conv4.bias"), 3, 1, 1, prefix + ".conv4"),
        0.2f, prefix + ".relu4");
    auto* x5 = add_conv(net, ws,
                        concat(net, {x, x1, x2, x3, x4}, 1, prefix + ".cat5"),
                        get("conv5.weight"), get("conv5.bias"), 3, 1, 1, prefix + ".conv5");
    return scale_then_add(net, x5, 0.2f, x, prefix + ".res");
}

ITensor* build_rrdb(INetworkDefinition& net, WeightStore& ws, ITensor* x,
                    const torch::nn::Module& rrdb, const std::string& prefix)
{
    // 3 RDBs in series + 0.2 scale + residual.
    auto child = [&](const std::string& key) -> const torch::nn::Module& {
        for (const auto& kv : rrdb.named_children()) {
            if (kv.key() == key) return *kv.value();
        }
        throw std::runtime_error("RRDB missing child: " + key);
    };
    auto* a = build_residual_dense_block(net, ws, x,    child("rdb1"), prefix + ".rdb1");
    auto* b = build_residual_dense_block(net, ws, a,    child("rdb2"), prefix + ".rdb2");
    auto* c = build_residual_dense_block(net, ws, b,    child("rdb3"), prefix + ".rdb3");
    return scale_then_add(net, c, 0.2f, x, prefix + ".res");
}

void build_rrdbnet_network(INetworkDefinition& net, WeightStore& ws,
                           RRDBNet& src, int scale)
{
    // Input: [-1, 3, -1, -1] in fp16. Dynamic batch + spatial.
    auto* input = net.addInput("x", nvinfer1::DataType::kHALF,
        nvinfer1::Dims4{-1, 3, -1, -1});

    // Optional pixel_unshuffle at input (scale=2 needs ×2, scale=1 needs ×4).
    ITensor* feat = input;
    if (scale == 2)      feat = pixel_unshuffle(net, feat, 2, "unshuf");
    else if (scale == 1) feat = pixel_unshuffle(net, feat, 4, "unshuf");

    auto get = [&](const std::string& key) -> torch::Tensor {
        for (const auto& kv : src->named_parameters(true)) {
            if (kv.key() == key) return kv.value();
        }
        throw std::runtime_error("RRDBNet missing param: " + key);
    };

    auto child = [&](const torch::nn::Module& parent, const std::string& key)
        -> const torch::nn::Module&
    {
        for (const auto& kv : parent.named_children()) {
            if (kv.key() == key) return *kv.value();
        }
        throw std::runtime_error("missing child: " + key);
    };

    feat = add_conv(net, ws, feat,
                    get("conv_first.weight"), get("conv_first.bias"),
                    3, 1, 1, "conv_first");

    // Body: N RRDB blocks (a torch::nn::Sequential named "body").
    const auto& body = child(*src, "body");
    ITensor* body_in = feat;
    int rrdb_idx = 0;
    for (const auto& kv : body.named_children()) {
        body_in = build_rrdb(net, ws, body_in, *kv.value(),
                             "rrdb_" + std::to_string(rrdb_idx++));
    }
    auto* body_feat = add_conv(net, ws, body_in,
                               get("conv_body.weight"), get("conv_body.bias"),
                               3, 1, 1, "conv_body");
    // feat = conv_first_out + body_feat
    feat = net.addElementWise(*feat, *body_feat,
                              nvinfer1::ElementWiseOperation::kSUM)->getOutput(0);

    // Two 2× nearest upsamples + 3x3 conv + leaky_relu.
    feat = leaky_relu(net,
        add_conv(net, ws, upsample_nn_2x(net, feat, "up1"),
                 get("conv_up1.weight"), get("conv_up1.bias"), 3, 1, 1, "conv_up1"),
        0.2f, "relu_up1");
    feat = leaky_relu(net,
        add_conv(net, ws, upsample_nn_2x(net, feat, "up2"),
                 get("conv_up2.weight"), get("conv_up2.bias"), 3, 1, 1, "conv_up2"),
        0.2f, "relu_up2");
    feat = add_conv(net, ws, feat,
                    get("conv_hr.weight"), get("conv_hr.bias"),
                    3, 1, 1, "conv_hr");
    feat = leaky_relu(net, feat, 0.2f, "relu_hr");
    feat = add_conv(net, ws, feat,
                    get("conv_last.weight"), get("conv_last.bias"),
                    3, 1, 1, "conv_last");

    feat->setName("y");
    net.markOutput(*feat);
    // Output dtype follows the strongly-typed network — all ops are fp16,
    // so `feat` is already fp16; no setType() needed (it's deprecated in TRT 10).
}

// ---------------------------------------------------------------------------
// Plan cache helpers.
// ---------------------------------------------------------------------------

// Pretty (h, w) tag used in filenames so a glance at trt_cache/ tells you
// which engine is which.
std::string shape_tag(int h, int w) {
    return std::to_string(h) + "x" + std::to_string(w);
}

struct DeviceKey {
    int sm_arch    = 0;   // e.g. 89 for Ada
    int sm_count   = 0;   // multiProcessorCount — engines are tuned to this!
};

DeviceKey device_key(torch::Device device) {
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, device.index());
    return {prop.major * 10 + prop.minor, prop.multiProcessorCount};
}

std::string plan_filename(const std::filesystem::path& weights_path,
                          torch::Device device,
                          const TrtRrdbnetOptions& opts)
{
    auto sha = sha256_file(weights_path).substr(0, 16);
    auto dk = device_key(device);
    const auto& p = opts.profile;
    std::ostringstream s;
    s << weights_path.stem().string()
      << "__sha" << sha
      << "__sm" << dk.sm_arch << "x" << dk.sm_count
      << "__fp16"
      << "__" << opts.kind
      << "__b" << p.min_batch << "-" << p.max_batch
      << "__h" << p.min_h << "-" << p.max_h
      << "__w" << p.min_w << "-" << p.max_w
      << "__trt" << NV_TENSORRT_MAJOR << "_" << NV_TENSORRT_MINOR << "_" << NV_TENSORRT_PATCH
      << ".plan";
    return s.str();
}

std::vector<char> read_file(const std::filesystem::path& p) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    if (!f) return {};
    auto sz = f.tellg();
    f.seekg(0);
    std::vector<char> v(static_cast<std::size_t>(sz));
    f.read(v.data(), sz);
    return v;
}

void write_file(const std::filesystem::path& p, const void* data, std::size_t n) {
    std::filesystem::create_directories(p.parent_path());
    std::ofstream f(p, std::ios::binary);
    f.write(static_cast<const char*>(data), static_cast<std::streamsize>(n));
}

}  // namespace

// ---------------------------------------------------------------------------
// TrtRrdbnet::Impl
// ---------------------------------------------------------------------------

struct TrtRrdbnet::Impl {
    std::unique_ptr<nvinfer1::IRuntime>          runtime;
    std::unique_ptr<nvinfer1::ICudaEngine>       engine;
    std::unique_ptr<nvinfer1::IExecutionContext> context;
    cudaStream_t stream = nullptr;
    // Scratch is allocated via libtorch's caching allocator (so the bytes
    // show up in cudaMemGetInfo and our VRAM-budget logic sees them).
    torch::Tensor scratch;
    std::size_t weight_bytes  = 0;
    std::size_t scratch_bytes = 0;
    ~Impl() {
        if (stream) cudaStreamDestroy(stream);
    }
};

TrtRrdbnet::TrtRrdbnet() : impl_(std::make_unique<Impl>()) {}
TrtRrdbnet::~TrtRrdbnet() = default;

namespace {

// Build the plan and write it to `plan_path`. Caller responsible for
// constructing `plan_path` and ensuring CUDA device guard.
void build_and_write_plan(
    RRDBNet net,
    const std::filesystem::path& weights_path,
    int scale,
    const TrtRrdbnetOptions& opts,
    const std::filesystem::path& plan_path)
{
    spdlog::info("trt: building plan '{}' for {} — ~30-60s",
                 opts.kind, weights_path.stem().string());
    auto t0 = std::chrono::steady_clock::now();

    std::unique_ptr<nvinfer1::IBuilder> builder(
        nvinfer1::createInferBuilder(g_trt_logger));
    if (!builder) throw std::runtime_error("trt: createInferBuilder failed");
    auto net_flags = 1U << static_cast<int>(
        nvinfer1::NetworkDefinitionCreationFlag::kSTRONGLY_TYPED);
    std::unique_ptr<INetworkDefinition> trt_net(
        builder->createNetworkV2(net_flags));
    if (!trt_net) throw std::runtime_error("trt: createNetworkV2 failed");

    WeightStore ws;
    build_rrdbnet_network(*trt_net, ws, net, scale);

    std::unique_ptr<nvinfer1::IBuilderConfig> cfg(builder->createBuilderConfig());
    cfg->setMemoryPoolLimit(nvinfer1::MemoryPoolType::kWORKSPACE, opts.workspace_bytes);

    const auto& p = opts.profile;
    auto* profile = builder->createOptimizationProfile();
    profile->setDimensions("x", nvinfer1::OptProfileSelector::kMIN,
        nvinfer1::Dims4{p.min_batch, 3, p.min_h, p.min_w});
    profile->setDimensions("x", nvinfer1::OptProfileSelector::kOPT,
        nvinfer1::Dims4{p.opt_batch, 3, p.opt_h, p.opt_w});
    profile->setDimensions("x", nvinfer1::OptProfileSelector::kMAX,
        nvinfer1::Dims4{p.max_batch, 3, p.max_h, p.max_w});
    cfg->addOptimizationProfile(profile);

    std::unique_ptr<nvinfer1::IHostMemory> ser(
        builder->buildSerializedNetwork(*trt_net, *cfg));
    if (!ser) throw std::runtime_error("trt: buildSerializedNetwork returned null");

    write_file(plan_path, ser->data(), ser->size());
    auto t1 = std::chrono::steady_clock::now();
    spdlog::info("trt: built {} in {} ms, plan {:.1f} MiB",
                 plan_path.filename().string(),
                 std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count(),
                 ser->size() / (1024.0 * 1024.0));
}

}  // namespace

void TrtRrdbnet::ensure_plan_on_disk(
    RRDBNet net,
    const std::filesystem::path& weights_path,
    torch::Device device,
    const std::filesystem::path& plan_cache_dir,
    TrtRrdbnetOptions opts)
{
    if (!device.is_cuda()) throw std::invalid_argument("TrtRrdbnet: CUDA only");
    c10::cuda::CUDAGuard guard(device);

    const auto plan_path = plan_cache_dir / plan_filename(weights_path, device, opts);
    if (std::filesystem::exists(plan_path)) {
        spdlog::debug("trt: plan {} already on disk, skipping build", plan_path.filename().string());
        return;
    }
    build_and_write_plan(std::move(net), weights_path, net->scale_, opts, plan_path);
}

std::unique_ptr<TrtRrdbnet> TrtRrdbnet::build_or_load(
    RRDBNet net,
    const std::filesystem::path& weights_path,
    torch::Device device,
    const std::filesystem::path& plan_cache_dir,
    TrtRrdbnetOptions opts)
{
    if (!device.is_cuda()) throw std::invalid_argument("TrtRrdbnet: CUDA only");
    c10::cuda::CUDAGuard guard(device);

    auto out = std::unique_ptr<TrtRrdbnet>(new TrtRrdbnet());
    out->device_   = device;
    out->scale_    = net->scale_;
    out->kind_     = opts.kind;
    out->use_      = opts.use;
    out->profile_  = opts.profile;

    const auto plan_path = plan_cache_dir / plan_filename(weights_path, device, opts);
    if (!std::filesystem::exists(plan_path)) {
        build_and_write_plan(net, weights_path, out->scale_, opts, plan_path);
    }
    auto plan_bytes = read_file(plan_path);
    spdlog::debug("trt: loaded cached plan {} ({:.1f} MiB)",
                 plan_path.filename().string(),
                 plan_bytes.size() / (1024.0 * 1024.0));

    out->impl_->runtime.reset(nvinfer1::createInferRuntime(g_trt_logger));
    out->impl_->engine.reset(out->impl_->runtime->deserializeCudaEngine(
        plan_bytes.data(), plan_bytes.size()));
    if (!out->impl_->engine) throw std::runtime_error("trt: engine deserialize failed");
    // Use ExecutionContextAllocationStrategy::kUSER_MANAGED so we can defer
    // the scratch-memory allocation to forward() time and use libtorch's
    // caching allocator (so the bytes are visible/evictable like other
    // model activations, rather than locked away by TRT). This was failing
    // on the 4060 Ti when the default eager-allocation strategy tried to
    // claim 4.8 GiB up-front at deserialize time.
    out->impl_->context.reset(out->impl_->engine->createExecutionContext(
        nvinfer1::ExecutionContextAllocationStrategy::kUSER_MANAGED));
    if (!out->impl_->context) throw std::runtime_error("trt: createExecutionContext failed");

    out->impl_->weight_bytes  = plan_bytes.size();
    out->impl_->scratch_bytes = out->impl_->engine->getDeviceMemorySizeV2();
    if (cudaStreamCreateWithFlags(&out->impl_->stream, cudaStreamNonBlocking) != cudaSuccess) {
        throw std::runtime_error("trt: cudaStreamCreateWithFlags failed");
    }
    // Allocate scratch via libtorch — visible to cudaMemGetInfo + freeable
    // when this TrtRrdbnet is destroyed.
    out->impl_->scratch = at::empty(
        {static_cast<int64_t>(out->impl_->scratch_bytes)},
        torch::TensorOptions().dtype(torch::kByte).device(device));
    out->impl_->context->setDeviceMemoryV2(
        out->impl_->scratch.data_ptr(), out->impl_->scratch_bytes);
    spdlog::info("trt: engine '{}' loaded ({:.1f} MiB weights + {:.1f} MiB scratch)",
                 opts.kind,
                 out->impl_->weight_bytes  / (1024.0 * 1024.0),
                 out->impl_->scratch_bytes / (1024.0 * 1024.0));
    return out;
}

std::size_t TrtRrdbnet::device_memory_bytes() const {
    return impl_->scratch_bytes;
}

torch::Tensor TrtRrdbnet::forward(const torch::Tensor& x) {
    if (x.dim() != 4 || x.size(1) != 3)
        throw std::invalid_argument("TrtRrdbnet: expected [B, 3, H, W] input");
    c10::cuda::CUDAGuard guard(device_);
    auto x_in = x.to(torch::kHalf).contiguous();
    const int64_t B = x_in.size(0);
    const int64_t H = x_in.size(2);
    const int64_t W = x_in.size(3);

    impl_->context->setInputShape("x", nvinfer1::Dims4{B, 3, H, W});
    auto out = at::empty({B, 3, H * scale_, W * scale_},
                         x_in.options().dtype(torch::kHalf));

    impl_->context->setInputTensorAddress("x", x_in.data_ptr());
    impl_->context->setOutputTensorAddress("y", out.data_ptr());

    // We use a dedicated TRT stream. Wait on torch's current stream first
    // (so the input tensor is ready), then make torch's stream wait on TRT
    // (so the output is ready for whatever torch does next). Done via
    // events on each side — cheaper than a full device sync.
    auto torch_stream = at::cuda::getCurrentCUDAStream(device_.index()).stream();
    cudaEvent_t ev_in;  cudaEventCreateWithFlags(&ev_in,  cudaEventDisableTiming);
    cudaEvent_t ev_out; cudaEventCreateWithFlags(&ev_out, cudaEventDisableTiming);
    cudaEventRecord(ev_in, torch_stream);
    cudaStreamWaitEvent(impl_->stream, ev_in, 0);
    if (!impl_->context->enqueueV3(impl_->stream)) {
        cudaEventDestroy(ev_in); cudaEventDestroy(ev_out);
        throw std::runtime_error("trt: enqueueV3 failed");
    }
    cudaEventRecord(ev_out, impl_->stream);
    cudaStreamWaitEvent(torch_stream, ev_out, 0);
    cudaEventDestroy(ev_in); cudaEventDestroy(ev_out);
    return out;
}

std::size_t TrtRrdbnet::weight_bytes() const { return impl_->weight_bytes; }

// ---------------------------------------------------------------------------
// Engine catalog — operator-editable JSONL describing which TRT engines to
// compile per model.
// ---------------------------------------------------------------------------

namespace {

std::vector<EngineCatalogEntry> default_catalog() {
    // Ships if engines.jsonl is missing. Covers the most common production
    // shapes (640×768 portrait, 768×640 landscape, 1024² square) as fixed-
    // shape engines, a dynamic no-tile for everything else that fits, and
    // the existing tiling engine as catch-all.
    auto mk = [](std::string kind, std::string use,
                 int mh, int oh, int Mh, int mw, int ow, int Mw) {
        EngineCatalogEntry e;
        e.kind = std::move(kind);
        e.use  = std::move(use);
        e.profile = {1,1,1, mh,oh,Mh, mw,ow,Mw};
        return e;
    };
    return {
        mk("640x768",         "static", 768, 768, 768, 640, 640, 640),
        mk("768x640",         "static", 640, 640, 640, 768, 768, 768),
        mk("1024x1024",       "static",1024,1024,1024,1024,1024,1024),
        mk("notile_256_1024", "notile", 256, 768,1024, 256, 640,1024),
        mk("tile_128_1044",   "tile",   128, 532,1044, 128, 532,1044),
    };
}

}  // namespace

std::vector<EngineCatalogEntry> load_engine_catalog(
    const std::filesystem::path& jsonl_path)
{
    std::ifstream f(jsonl_path);
    if (!f) {
        spdlog::info("engines.jsonl not found at {} — using built-in default catalog",
                     jsonl_path.string());
        return default_catalog();
    }
    std::vector<EngineCatalogEntry> out;
    std::string line;
    int lineno = 0;
    while (std::getline(f, line)) {
        ++lineno;
        // Strip leading whitespace, skip blanks + // comments.
        auto p = line.find_first_not_of(" \t");
        if (p == std::string::npos) continue;
        if (line.compare(p, 2, "//") == 0 || line[p] == '#') continue;
        try {
            auto j = nlohmann::json::parse(line);
            EngineCatalogEntry e;
            e.kind = j.at("kind").get<std::string>();
            e.use  = j.at("use").get<std::string>();
            auto h = j.at("h"); auto w = j.at("w");
            e.profile.min_h = h[0]; e.profile.opt_h = h[1]; e.profile.max_h = h[2];
            e.profile.min_w = w[0]; e.profile.opt_w = w[1]; e.profile.max_w = w[2];
            if (auto it = j.find("b"); it != j.end()) {
                e.profile.min_batch = (*it)[0];
                e.profile.opt_batch = (*it)[1];
                e.profile.max_batch = (*it)[2];
            }
            out.push_back(std::move(e));
        } catch (const std::exception& ex) {
            spdlog::warn("engines.jsonl line {}: parse error ({}) — skipped",
                         lineno, ex.what());
        }
    }
    if (out.empty()) {
        spdlog::warn("engines.jsonl had no valid entries — using built-in default");
        return default_catalog();
    }
    spdlog::info("engines.jsonl: loaded {} entries from {}",
                 out.size(), jsonl_path.string());
    return out;
}

TrtRrdbnetOptions catalog_to_options(const EngineCatalogEntry& e) {
    TrtRrdbnetOptions o;
    o.kind    = e.kind;
    o.use     = e.use;
    o.profile = e.profile;
    return o;
}

}  // namespace foxburrow
