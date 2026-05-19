#pragma once

// TensorRT 10 backend for RealESRGAN RRDBNet upscalers.
//
// Builds the network directly in TRT's C++ INetworkDefinition API — no
// ONNX / no Python step ever. Weights come from a loaded `RRDBNet` (our
// libtorch implementation in realesrgan.cpp), copied once at build time.
//
// The compiled engine is cached on disk keyed by:
//   <basename>__sha<sha16>__sm<arch>__fp16__min<H>opt<H>max<H>__trt<ver>.plan
// so the slow (~30–60 s) builder runs once per (.pth, GPU arch, dtype, shape
// profile) tuple. Subsequent process restarts deserialize the plan in ~100 ms.
//
// Runtime is fully dynamic-shape (one TRT optimization profile covers the
// full {128, 256, 512, 1024}-tile range the auto-picker can choose) so the
// existing rrdbnet_tiled_forward batching path works unchanged — we just
// swap which net evaluates each tile-batch.

#include "foxburrow/realesrgan.hpp"

#include <torch/torch.h>

#include <cstddef>
#include <filesystem>
#include <memory>
#include <string>

namespace nvinfer1 {
class IRuntime;
class ICudaEngine;
class IExecutionContext;
}

namespace foxburrow {

// Fully general TRT profile — each dim has independent min/opt/max so we can
// describe fixed-shape (min=opt=max) and dynamic-shape engines uniformly.
struct TrtRrdbnetProfile {
    int min_batch = 1, opt_batch = 1, max_batch = 1;
    int min_h     = 0, opt_h     = 0, max_h     = 0;
    int min_w     = 0, opt_w     = 0, max_w     = 0;
};

struct TrtRrdbnetOptions {
    // Short tag baked into the cache filename — see engines.jsonl for what
    // each one means at runtime.
    std::string kind = "tile_128_1044";

    // "static" | "notile" | "tile" — see EngineCatalogEntry::use.
    std::string use = "tile";

    TrtRrdbnetProfile profile{
        /*min_batch=*/1, /*opt_batch=*/1, /*max_batch=*/1,
        /*min_h=*/128,  /*opt_h=*/532,   /*max_h=*/1044,
        /*min_w=*/128,  /*opt_w=*/532,   /*max_w=*/1044,
    };

    // Builder workspace cap (transient — allocated during compilation,
    // released when the plan is serialized; NOT a runtime cost).
    //
    // The right value depends on the GPU: bigger archs introduce
    // tactics with higher workspace requirements (Blackwell sm_120
    // wants ~4.03 GiB for x4plus.notile_256_1024 where Ada sm_89 was
    // happy with <4 GiB), and smaller cards can't spare 6 GiB during
    // build without OOMing other resident components.
    //
    // Callers should set this dynamically based on the target card's
    // free VRAM at build time. Keep the default modest as a
    // last-resort floor for cards that can't be queried.
    std::size_t workspace_bytes = 4ULL * 1024 * 1024 * 1024;
};

// Engine catalog loaded from <upscalers_dir>/engines.jsonl. Each line
// describes one engine profile to compile for every discovered model. See
// the default file shipped at models/upscalers/engines.jsonl for the schema:
//
//   {"kind": "640x768",
//    "use": "static",         // "static" | "notile" | "tile"
//    "h":   [768, 768, 768],  // [min, opt, max] in INPUT pixels
//    "w":   [640, 640, 640],
//    "b":   [1, 1, 1],
//    "comment": "human-readable note (ignored by parser)"}
//
//   {"kind": "notile_256_1024",
//    "use":  "notile",
//    "h":    [256, 768, 1024],
//    "w":    [256, 640, 1024],
//    "b":    [1, 1, 1]}
//
// `use` controls runtime dispatch:
//   "static" — image dims must equal opt; routed as single-shot no padding.
//   "notile" — image dims in [min, max]; routed as single-shot no padding.
//   "tile"   — image is reflection-padded to a fixed tile size and processed
//              in chunks (the existing tiling path).
//
// Add a new line, restart, and the engine appears (compiled lazily on first
// use, then cached on disk). No C++ change needed.
struct EngineCatalogEntry {
    std::string kind;             // unique tag, used in plan filename
    std::string use;              // "static" | "notile" | "tile"
    TrtRrdbnetProfile profile;
};

// Parse engines.jsonl. Returns the default catalog if the file doesn't exist.
std::vector<EngineCatalogEntry> load_engine_catalog(
    const std::filesystem::path& jsonl_path);

// Convert a catalog entry into the options struct passed to build_or_load.
TrtRrdbnetOptions catalog_to_options(const EngineCatalogEntry& e);

class TrtRrdbnet {
public:
    // Build (or load from disk cache) a TRT engine for the given libtorch
    // RRDBNet on `device`. Pulls weights directly from `net`; `net` is not
    // referenced after this call returns. `plan_cache_dir` is where the
    // compiled plan files live; created if missing.
    //
    // `weights_path` is used only for naming the on-disk cache file (and
    // hashing it for invalidation).
    static std::unique_ptr<TrtRrdbnet> build_or_load(
        RRDBNet net,
        const std::filesystem::path& weights_path,
        torch::Device device,
        const std::filesystem::path& plan_cache_dir,
        TrtRrdbnetOptions opts = {});

    // Build the plan and write it to disk, WITHOUT deserializing the
    // engine onto the GPU. For the startup warmup, where loading each
    // built engine into VRAM (with its ~0.5–6.4 GiB scratch) would prevent
    // subsequent builds from finding the workspace they need. After all
    // plans exist on disk, call build_or_load() to actually use them —
    // that path will hit the disk cache and skip rebuild.
    static void ensure_plan_on_disk(
        RRDBNet net,
        const std::filesystem::path& weights_path,
        torch::Device device,
        const std::filesystem::path& plan_cache_dir,
        TrtRrdbnetOptions opts = {});

    ~TrtRrdbnet();
    TrtRrdbnet(const TrtRrdbnet&) = delete;
    TrtRrdbnet& operator=(const TrtRrdbnet&) = delete;

    int scale() const     { return scale_; }
    int max_batch() const { return profile_.max_batch; }
    const TrtRrdbnetProfile& profile() const { return profile_; }
    const std::string& kind() const { return kind_; }
    const std::string& use()  const { return use_; }
    torch::Device device() const { return device_; }

    // Returns true if (h, w) lies inside the engine's profile.
    bool accepts_shape(int h, int w) const {
        return h >= profile_.min_h && h <= profile_.max_h
            && w >= profile_.min_w && w <= profile_.max_w;
    }

    // Forward a [B, 3, H, W] fp16 CUDA tensor (any HxW in [min_edge, max_edge])
    // through the engine. Returns [B, 3, H*scale, W*scale] fp16 CUDA tensor on
    // the same device.
    torch::Tensor forward(const torch::Tensor& x);

    // Activation workspace this engine reserves on device. Sized to the
    // max profile at build time; allocated via libtorch's caching allocator
    // when the engine is loaded.
    std::size_t device_memory_bytes() const;

    // Weight bytes pinned in the engine plan. Returned for symmetric VRAM
    // accounting next to ComponentManager::real_size_for().
    std::size_t weight_bytes() const;

private:
    TrtRrdbnet();
    struct Impl;
    std::unique_ptr<Impl> impl_;
    int scale_ = 0;
    std::string kind_;
    std::string use_;
    TrtRrdbnetProfile profile_{};
    torch::Device device_ = torch::Device(torch::kCPU);
};

}  // namespace foxburrow
