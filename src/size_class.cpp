// size_class.cpp — weight-slot layout table + the layout-hash enforcement.

#include "foxburrow/size_class.hpp"

#include "foxburrow/module_load.hpp"   // fb_keeps_own_dtype — ONE copy of the rule

#include <algorithm>
#include <sstream>
#include <unordered_map>

namespace foxburrow {
namespace {

// Every device allocation is 512-byte aligned (matches what the caching
// allocator guaranteed, so nothing that was happy before can become unhappy;
// at::_scaled_mm TORCH_CHECKs on under-alignment and SageAttention's
// cp.async.cg.shared.global needs 16B). Measured cost on novaFurryXL_V160:
// 2,516 tensors, 6,775.8 MiB raw vs 6,775.9 MiB padded -- 0.0009%.
constexpr std::size_t kAlign = 512;

constexpr std::size_t align_up(std::size_t n) noexcept {
    return (n + kAlign - 1) & ~(kAlign - 1);
}

// FNV-1a. Not cryptographic -- this detects accidental divergence between two
// checkpoints, not adversarial collision.
constexpr std::uint64_t kFnvOffset = 1469598103934665603ULL;
constexpr std::uint64_t kFnvPrime  = 1099511628211ULL;

inline void hash_bytes(std::uint64_t& h, const void* p, std::size_t n) noexcept {
    const auto* b = static_cast<const unsigned char*>(p);
    for (std::size_t i = 0; i < n; ++i) {
        h ^= b[i];
        h *= kFnvPrime;
    }
}

inline void hash_str(std::uint64_t& h, std::string_view s) noexcept {
    hash_bytes(h, s.data(), s.size());
}

inline void hash_u64(std::uint64_t& h, std::uint64_t v) noexcept {
    hash_bytes(h, &v, sizeof(v));
}

// The device dtype a tensor will actually occupy: floating types are
// normalised to the inference dtype, everything else keeps its own. This
// mirrors allocate_storage_on exactly -- if the two ever diverge, the hash
// stops describing the layout it is supposed to enforce.
//
// AND THEY DID DIVERGE. allocate_storage_on grew fb_keeps_own_dtype when fp8
// landed, because Float8 IS a floating type to ATen and a fp8 master was
// silently coming back as fp16. This copy of the rule was not updated, so it
// went on sizing every fp8 weight at the inference dtype's 2 bytes: measured
// on the glucose 5070, a 3204.9 MiB fp8 UNet carved a 4898 MiB slot -- 1693
// MiB reserved and unusable on a 12 GiB card. fp8 halved the weights and
// bought no residency, because the arena was never told.
//
// Call the predicate, do not restate it. Restating it is what allowed one bug
// to live in two files.
inline c10::ScalarType device_dtype(const at::Tensor& t,
                                    c10::ScalarType float_dtype) noexcept {
    return fb_keeps_own_dtype(t.scalar_type()) ? t.scalar_type() : float_dtype;
}

inline std::size_t tensor_bytes(const at::Tensor& t,
                                c10::ScalarType float_dtype) noexcept {
    const auto dt = device_dtype(t, float_dtype);
    return static_cast<std::size_t>(t.numel()) * c10::elementSize(dt);
}

// One pass over the module in allocate_storage_on order, calling `fn` for each
// tensor that will actually get storage. Skips undefined and numel()==0
// exactly as the loader does -- a zero-size sentinel (NVFP4 carries one) takes
// no storage and must not shift the bump cursor.
template <typename Fn>
void walk(torch::nn::Module& m, Fn&& fn) {
    for (auto& kv : m.named_parameters(/*recurse=*/true)) {
        auto& t = kv.value();
        if (!t.defined() || t.numel() == 0) continue;
        fn(kv.key(), t);
    }
    for (auto& kv : m.named_buffers(/*recurse=*/true)) {
        auto& t = kv.value();
        if (!t.defined() || t.numel() == 0) continue;
        fn(kv.key(), t);
    }
}

}  // namespace

// ---------------------------------------------------------------------------
// GpuClass identity
// ---------------------------------------------------------------------------

GpuClassKey gpu_class_key(const GpuClass& gc) noexcept {
    return (static_cast<GpuClassKey>(gc.cc()) << 2)
         | (gc.fp8_tensorcores ? 0x2u : 0u)
         | (gc.fp4_tensorcores ? 0x1u : 0u);
}

std::string gpu_class_key_str(GpuClassKey k) {
    std::ostringstream os;
    os << "sm_" << (k >> 2);
    if (k & 0x2u) os << "+fp8";
    if (k & 0x1u) os << "+fp4";
    return os.str();
}

// ---------------------------------------------------------------------------
// ClassKey
// ---------------------------------------------------------------------------

std::string ClassKey::str() const {
    std::ostringstream os;
    os << family_to_string(family) << '/' << subkind
       << '@' << gpu_class_key_str(gpu_class)
       << "#0x" << std::hex << layout;
    return os.str();
}

std::size_t ClassKeyHash::operator()(const ClassKey& k) const noexcept {
    std::uint64_t h = kFnvOffset;
    hash_u64(h, static_cast<std::uint64_t>(k.family));
    hash_str(h, k.subkind);
    hash_u64(h, k.layout);
    hash_u64(h, k.gpu_class);
    return static_cast<std::size_t>(h);
}

// ---------------------------------------------------------------------------
// The module walk
// ---------------------------------------------------------------------------

std::size_t aligned_device_tensor_bytes(std::size_t bytes) {
    if (bytes > SIZE_MAX - (kAlign - 1))
        throw std::overflow_error("device tensor storage padding overflow");
    return align_up(bytes);
}

ModuleLayout tensor_layout(const std::vector<SlotTensor>& tensors) {
    ModuleLayout out;
    std::uint64_t h = kFnvOffset;
    for (const auto& tensor : tensors) {
        std::size_t count = 1;
        for (const auto extent : tensor.sizes) {
            if (extent < 0 || (extent && count > SIZE_MAX / static_cast<std::size_t>(extent)))
                throw std::overflow_error("invalid planned device tensor shape");
            count *= static_cast<std::size_t>(extent);
        }
        if (!count) continue;
        const auto element = c10::elementSize(tensor.dtype);
        if (count > SIZE_MAX / element) throw std::overflow_error("device tensor size overflow");
        const auto storage = aligned_device_tensor_bytes(count * element);
        if (storage > SIZE_MAX - out.bytes) throw std::overflow_error("device tensor layout overflow");
        hash_str(h, tensor.name);
        hash_u64(h, static_cast<std::uint64_t>(tensor.dtype));
        for (const auto extent : tensor.sizes) hash_u64(h, static_cast<std::uint64_t>(extent));
        out.bytes += storage;
        ++out.tensor_count;
    }
    out.hash = h;
    return out;
}

ModuleLayout module_layout(torch::nn::Module& m, c10::ScalarType float_dtype) {
    ModuleLayout out;
    std::uint64_t h = kFnvOffset;
    walk(m, [&](const std::string& name, const at::Tensor& t) {
        const auto dt = device_dtype(t, float_dtype);
        hash_str(h, name);
        hash_u64(h, static_cast<std::uint64_t>(dt));
        for (const auto s : t.sizes()) hash_u64(h, static_cast<std::uint64_t>(s));
        // The bump cursor itself is part of the identity: two modules with the
        // same tensors in the same order but different padding would produce
        // different offsets, and offsets are the whole point.
        const auto storage = aligned_device_tensor_bytes(tensor_bytes(t, float_dtype));
        if (storage > SIZE_MAX - out.bytes) throw std::overflow_error("module layout overflow");
        out.bytes += storage;
        ++out.tensor_count;
    });
    out.bytes = align_up(out.bytes);
    out.hash  = h;
    return out;
}

LayoutHash layout_hash(torch::nn::Module& m, c10::ScalarType float_dtype) {
    return module_layout(m, float_dtype).hash;
}

std::vector<SlotTensor> module_tensor_map(torch::nn::Module& m,
                                           c10::ScalarType float_dtype) {
    std::vector<SlotTensor> out;
    std::size_t bump = 0;
    walk(m, [&](const std::string& name, const at::Tensor& t) {
        bump = align_up(bump);
        SlotTensor e;
        e.name   = name;
        e.dtype  = device_dtype(t, float_dtype);
        e.sizes.assign(t.sizes().begin(), t.sizes().end());
        e.bytes  = tensor_bytes(t, float_dtype);
        e.offset = bump;
        bump += e.bytes;
        out.push_back(std::move(e));
    });
    return out;
}

// ---------------------------------------------------------------------------
// LayoutPlan
// ---------------------------------------------------------------------------

std::size_t LayoutPlan::weights_bytes() const noexcept {
    std::size_t n = 0;
    for (const auto& c : classes) n += c.slot_bytes * static_cast<std::size_t>(c.count);
    return n;
}

LayoutHash LayoutPlan::hash() const noexcept {
    // Order-independent: the plan is a set of slots, and the order we happen to
    // enumerate them in must not make two identical plans look different.
    std::uint64_t acc = 0;
    for (const auto& c : classes) {
        std::uint64_t h = kFnvOffset;
        hash_u64(h, ClassKeyHash{}(c.key));
        hash_u64(h, c.slot_bytes);
        hash_u64(h, static_cast<std::uint64_t>(c.count));
        acc ^= h;
    }
    return acc;
}

const SizeClass* LayoutPlan::find(const ClassKey& k) const noexcept {
    for (const auto& c : classes)
        if (c.key == k) return &c;
    return nullptr;
}

const SizeClass* LayoutPlan::find(ModelFamily f,
                                  std::string_view subkind) const noexcept {
    for (const auto& c : classes)
        if (c.key.family == f && c.key.subkind == subkind) return &c;
    return nullptr;
}

// ---------------------------------------------------------------------------
// Table construction
// ---------------------------------------------------------------------------

LayoutPlan build_layout_plan(const std::vector<ClassObservation>& obs) {
    LayoutPlan plan;
    std::unordered_map<ClassKey, std::size_t, ClassKeyHash> index;

    for (const auto& o : obs) {
        auto it = index.find(o.key);
        if (it == index.end()) {
            SizeClass sc;
            sc.key          = o.key;
            sc.slot_bytes   = o.bytes;
            sc.tensor_count = o.tensor_count;
            sc.count        = 1;
            index.emplace(o.key, plan.classes.size());
            plan.classes.push_back(std::move(sc));
            continue;
        }
        SizeClass& sc   = plan.classes[it->second];
        sc.slot_bytes   = std::max(sc.slot_bytes, o.bytes);
        sc.tensor_count = std::max(sc.tensor_count, o.tensor_count);
    }
    return plan;
}

std::vector<LayoutConflict> validate_layout_plan(
    const LayoutPlan& plan, const std::vector<ClassObservation>& obs)
{
    std::vector<LayoutConflict> bad;

    for (const auto& o : obs) {
        const SizeClass* sc = plan.find(o.key);
        if (sc == nullptr) {
            bad.push_back({o.key, o.source, "no slot for this ClassKey"});
            continue;
        }
        if (o.bytes > sc->slot_bytes) {
            std::ostringstream d;
            d << "needs " << o.bytes << " B but slot is " << sc->slot_bytes << " B";
            bad.push_back({o.key, o.source, d.str()});
        }
    }

    // A (family, subkind, gpu_class) triple carrying more than one layout hash
    // is legal but expensive: each hash is its own slot, so the card pays for
    // both. Surface it -- on SDXL it would mean the invariant broke, while on
    // LTX 2.3 it is expected and known.
    std::unordered_map<std::string, std::vector<const SizeClass*>> by_triple;
    for (const auto& c : plan.classes) {
        std::ostringstream t;
        t << family_to_string(c.key.family) << '/' << c.key.subkind
          << '@' << gpu_class_key_str(c.key.gpu_class);
        by_triple[t.str()].push_back(&c);
    }
    for (const auto& [triple, list] : by_triple) {
        if (list.size() < 2) continue;
        std::ostringstream d;
        d << list.size() << " distinct layout hashes for " << triple
          << " (each needs its own slot):";
        for (const auto* c : list) d << ' ' << std::hex << c->key.layout;
        bad.push_back({list.front()->key, "<table>", d.str()});
    }

    return bad;
}

}  // namespace foxburrow
