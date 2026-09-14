// size_class.hpp — the weight-slot layout table.
//
// A SizeClass is a named, fixed-size home for one component of one family. The
// point is that two different checkpoints of the same ClassKey land at
// BYTE-IDENTICAL offsets inside their slot, so swapping one for another is a
// memcpy over the live bytes rather than a free-and-reallocate. That property
// is what makes a model swap allocate nothing at all, and it is enforced --
// not assumed -- by layout_hash() below.
//
// Nothing here allocates, touches CUDA, or knows the allocator exists. The
// table is built from module walks at inventory time and consumed by the arena
// in a later step.
//
// NOTE: there is deliberately no SlotGroup / `rotating` concept. Components
// that never co-reside do not need a shared slot: placement is a bias rather
// than a fence and eviction is demand-driven, so loading B after A evicts A
// because B asked for room. The one real datum a rotating group encoded --
// which components are never live together -- is a property of the stage DAG
// and belongs to the scheduler.

#pragma once

#include "foxburrow/gpu_class.hpp"
#include "foxburrow/model_family.hpp"

#include <torch/torch.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace foxburrow {

// Hash of a module's ordered (name, device_dtype, sizes) walk. Two checkpoints
// with the same LayoutHash are guaranteed to bump-allocate identically.
using LayoutHash = std::uint64_t;

// The capability subset of a GpuClass that can change a module's DEVICE tensor
// set. Not vram_bytes and not link_gbps: those change what fits and how fast it
// loads, never which tensors exist. Compute capability plus the two tensor-core
// flags DO change it -- an NVFP4 Linear stays packed (4 device tensors) on a
// card with fp4 tensor cores and dequantises to bf16 (1 tensor, ~4x larger) on
// one without, from the SAME file.
using GpuClassKey = std::uint32_t;

[[nodiscard]] GpuClassKey gpu_class_key(const GpuClass& gc) noexcept;
[[nodiscard]] std::string  gpu_class_key_str(GpuClassKey k);

// Identity of a weight slot. `subkind` is an interned free-form component name
// ("unet", "clip_g", "dit", "text_encoder", "vae", "connector", ...) rather
// than an enum, deliberately: an enum would have to be extended for every new
// family, which is the per-family-gate wedge this tree keeps getting caught by.
// Families register components; they do not get switched on.
struct ClassKey {
    ModelFamily family    = ModelFamily::Unknown;
    std::string subkind;
    LayoutHash  layout    = 0;
    GpuClassKey gpu_class = 0;

    [[nodiscard]] bool operator==(const ClassKey& o) const noexcept {
        return family == o.family && subkind == o.subkind
            && layout == o.layout && gpu_class == o.gpu_class;
    }
    [[nodiscard]] std::string str() const;
};

struct ClassKeyHash {
    [[nodiscard]] std::size_t operator()(const ClassKey& k) const noexcept;
};

// Shared padding rule for module layout and pre-execution representation plans.
[[nodiscard]] std::size_t aligned_device_tensor_bytes(std::size_t bytes);

// What a module walk yields. `bytes` is the sum of aligned per-tensor sizes at
// the device dtype -- i.e. exactly what bump-allocating the module will consume,
// not a file prefix sum. A file prefix sum over-counts: novaFurryXL_V120 carries
// a duplicate token_embedding under both CLIP prefixes that no module registers.
struct ModuleLayout {
    LayoutHash  hash          = 0;
    std::size_t bytes         = 0;
    std::size_t tensor_count  = 0;
};

// THE enforcement mechanism for the byte-identical-offsets invariant.
//
// Walks named_parameters(recurse=true) then named_buffers(recurse=true) -- the
// same order, with the same skips, as module_load.hpp's allocate_storage_on(),
// because that is the walk that actually lays weights out. Never iterate
// SafetensorsFile::keys() for this: its index_ is an unordered_map documented
// as "unspecified order", libstdc++ rehashes on load factor, and CLIP-L key
// counts differ across checkpoints (196/197/198), so a keys()-driven layout is
// stable within one file and reorders across files.
[[nodiscard]] ModuleLayout module_layout(torch::nn::Module& m,
                                         c10::ScalarType float_dtype);

// Convenience: just the hash.
[[nodiscard]] LayoutHash layout_hash(torch::nn::Module& m,
                                     c10::ScalarType float_dtype);

// Per-tensor detail, for the step-1 validation tool and for diagnosing a hash
// mismatch (which tensor diverged, and how).
struct SlotTensor {
    std::string          name;
    c10::ScalarType      dtype = c10::ScalarType::Undefined;
    std::vector<int64_t> sizes;
    std::size_t          bytes  = 0;
    std::size_t          offset = 0;   // bump offset within the slot
};

// Descriptor-only counterpart; `bytes`/`offset` inputs are ignored. Order,
// names, final dtypes and shapes use the same hash as the module walk.
[[nodiscard]] ModuleLayout tensor_layout(const std::vector<SlotTensor>& tensors);

[[nodiscard]] std::vector<SlotTensor> module_tensor_map(
    torch::nn::Module& m, c10::ScalarType float_dtype);

// One weight slot's specification.
struct SizeClass {
    ClassKey    key;
    std::size_t slot_bytes   = 0;   // max over installed inventory for this key
    std::size_t tensor_count = 0;   // reserve the region vector to this
    int         count        = 1;   // how many such slots this card holds

    // Block-streamed families keep their ring INSIDE this slot, so a streamed
    // model still occupies exactly one tenancy and the scheduler sees one
    // number. Zero depth = not streamed.
    std::uint32_t ring_depth       = 0;
    std::size_t   ring_entry_bytes = 0;
};

// One card's slot list.
struct LayoutPlan {
    std::vector<SizeClass> classes;

    [[nodiscard]] std::size_t weights_bytes() const noexcept;
    [[nodiscard]] LayoutHash  hash() const noexcept;   // changes => relayout
    [[nodiscard]] const SizeClass* find(const ClassKey& k) const noexcept;
    [[nodiscard]] const SizeClass* find(ModelFamily f,
                                        std::string_view subkind) const noexcept;
};

// An observation fed into the table builder: one installed checkpoint's
// component, walked on a given GpuClass.
struct ClassObservation {
    ClassKey    key;
    std::string source;        // checkpoint stem, for error messages
    std::size_t bytes        = 0;
    std::size_t tensor_count = 0;
};

// Build the table. slot_bytes = max over observations sharing a ClassKey.
//
// Observations whose (family, subkind, gpu_class) match but whose layout hash
// DIFFERS are separate classes, not an error: two LTX 2.3 NVFP4 checkpoints
// genuinely differ in 112 keys (U8 (4096,2048) vs BF16 (4096,4096)), and the
// bump cursor diverges at the first mixed module, so they cannot share a slot.
[[nodiscard]] LayoutPlan build_layout_plan(
    const std::vector<ClassObservation>& obs);

// Validation for the step-1 tool: every observation must fit the slot its
// ClassKey resolved to, and every checkpoint of one (family, subkind,
// gpu_class) that claims one layout must actually hash to it.
struct LayoutConflict {
    ClassKey    key;
    std::string source;
    std::string detail;
};

[[nodiscard]] std::vector<LayoutConflict> validate_layout_plan(
    const LayoutPlan& plan, const std::vector<ClassObservation>& obs);

}  // namespace foxburrow
