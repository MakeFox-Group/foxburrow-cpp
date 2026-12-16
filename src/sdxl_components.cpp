#include "foxburrow/plan_access.hpp"
#include "foxburrow/sdxl_host_blocks.hpp"
#include "foxburrow/pinned_staging.hpp"
#include <ATen/cuda/CUDAContext.h>
#include "foxburrow/residency.hpp"
#include "foxburrow/sdxl_components.hpp"
#include "foxburrow/meta_allocation_trace.hpp"
#include "foxburrow/host_tensor_allocation.hpp"
#include "foxburrow/host_parallel.hpp"
#include "foxburrow/sdxl_fp8_gemm.hpp"
#include "foxburrow/cpu_preparation_scope.hpp"
#include "foxburrow/shape_module_construction.hpp"
#include "foxburrow/stage_resource_plan.hpp"

#include "foxburrow/broker.hpp"          // §7.6.4 bandwidth-ledger feed
#include "foxburrow/fp8_native.hpp"      // has_fp8_tensorcores — UNet fp8 promotion
#include "foxburrow/model_cache.hpp"     // ModelPool / ModelCache
#include "foxburrow/no_init_layers.hpp"  // nn::LinearImpl::quantize_to_fp8
#include "foxburrow/runtime_tuning.hpp"  // INI [sdxl] fp8 toggles
#include "foxburrow/gpus.hpp"
#include "foxburrow/module_bytes.hpp"
#include "foxburrow/module_load.hpp"
#include "foxburrow/pcie_topology.hpp"
#include "foxburrow/stage_bus.hpp"
#include "foxburrow/shared_module_guard.hpp"   // publish_writer_fence at the tail of materialise

#include <c10/cuda/CUDAGuard.h>
#include <spdlog/spdlog.h>

#include "foxburrow/lora.hpp"
#include "foxburrow/fp8_calib_cache.hpp"  // persisted activation calibration
#include "foxburrow/fp8_weight_cache.hpp" // persisted promoted fp8 weights

#include <thread>
#include "foxburrow/lora_master.hpp"   // LoraMasterModel — pooled host-only Weights bag
#include "foxburrow/host_warmer.hpp"   // note_cold_checkpoint_read — the cold-read ETA ring

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <optional>
#include <type_traits>
#include <vector>

namespace foxburrow {

ContentKey sdxl_clip_streamed_key(ContentKey resident) {
    resident.hash = payload_hash_of(resident.hash.digest.hex() + ":streamed-clip");
    return resident;
}

template <class Encoder>
ClipModel<Encoder>::ClipModel(ContentKey key, std::string label, c10::ScalarType dtype,
                              double evict_priority,
                              std::shared_ptr<const SDXLCheckpoint> ckpt_pin,
                              const char* subkind, bool streamed)
    : Model<Encoder>(std::move(key)), label_(std::move(label)), dtype_(dtype),
      evict_priority_(evict_priority), subkind_(subkind), streamed_(streamed)
{
    // TAKE OWNERSHIP OF THIS COMPONENT'S SLICE, not a pin on the whole bag.
    // The bag may now be evicted from the pool independently; this master keeps
    // exactly the ~235 MiB (CLIP-L) or ~1.3 GiB (CLIP-G) it actually needs to
    // re-materialise, and charges that rather than nothing.
    if (ckpt_pin) {
        this->set_master(std::is_same_v<Encoder, CLIPLEncoder> ? ckpt_pin->clip_l
                                                               : ckpt_pin->clip_g);
    }
}

template <class Encoder>
DeviceCopy ClipModel<Encoder>::materialise(Gpu& g)
{
    torch::NoGradGuard no_grad;
    fb::AllocOwnerScope _own(this->alloc_owner_ref());
    constexpr bool kIsL = std::is_same_v<Encoder, CLIPLEncoder>;
    constexpr const char* kName  = kIsL ? "CLIP-L" : "CLIP-G";
    const StageKind       kStage = kIsL ? StageKind::LOAD_CLIP_L : StageKind::LOAD_CLIP_G;

    const torch::Device dev = g.device();
    const auto t0 = std::chrono::steady_clock::now();
    spdlog::info("[{}] loading {} ({})", dev.str(), kName, label_);
    // label_ directly — a LOAD row names the component itself (see the LOAD_UNET note).
    ComponentLoadScope load_scope(kStage, label_);

    if (!this->master()) {
        throw std::runtime_error(std::string("ClipModel::materialise: no host weights bound for ")
                                 + kName);
    }
    const Weights& weights = *this->master();

    std::shared_ptr<Encoder> model;
    { ShapeModuleConstructionScope shape; model = std::make_shared<Encoder>(); }
    // A baked checkpoint's CLIP is a VARIANT of the clean master's bytes: fill
    // under this variant's own tenant (component_tenant(label_, subkind_), the
    // name the residency row and alloc_owner_name() use), or the slot carries
    // the clean name while the bytes are baked -- the mismatch UnetModel's
    // fill_tenant closes.
    const int copy_lane = this->materialising_copy_lane();
    const auto tenant = component_tenant(label_, subkind_)
        + (streamed_ ? ":streamed:" + this->key().hash.digest.hex() : "")
        + (copy_lane < 0 ? std::string{} : ":lane=" + std::to_string(copy_lane));
    if (streamed_) {
        const std::string prefix = kIsL ? "encoder.layers." : "transformer.resblocks.";
        fb::LifetimeScope lifetime(fb::Lifetime::Weights);
        fb::WeightTenantScope owner(tenant);
        const auto bind = [&](auto entries) {
            for (const auto& entry : entries) {
                auto target = entry.value();
                if (!target.defined() || !fb::weight_numel(target)) continue;
                const auto* source = weights.get(entry.key());
                if (!source || fb::weight_sizes(*source) != fb::weight_sizes(target) || source->scalar_type() != dtype_)
                    throw std::logic_error("CLIP prepared streaming tensor differs: " + entry.key());
                bind_inference_tensor(target, entry.key().starts_with(prefix)
                    ? at::empty(fb::weight_sizes(*source), source->options().device(at::kMeta))
                    : transfer_prepared_tensor(*source, dev));
            }
        };
        bind((*model)->named_parameters(true)); bind((*model)->named_buffers(true));
        (*model)->stream_host = this->master();
        (*model)->stream_tenant = tenant;
    } else {
        load_module_from_weights(*model, weights, dev, dtype_, kName, tenant);
    }
    // Residency belongs to this module, not allocations on sibling lanes.
    const std::size_t measured = resident_module_bytes(**model, dev);

    // 7.6.4 bandwidth-ledger feed -- the text encoders' H2D load is a real
    // upstream PCIe sample, exactly as it was through ComponentModuleCache.
    if (dev.is_cuda() && measured > 0) {
        const double load_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        if (load_ms > 0.5) {
            const int sw = PcieTopology::instance().switch_of(dev.index());
            broker_instance().add_switch_sample(
                sw, static_cast<double>(measured) / load_ms, /*dirty=*/false);
        }
    }

    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t0).count();
    spdlog::info("[{}] {} ({}) ready in {} ms ({:.1f} MiB, shared)",
                 dev.str(), kName, label_, ms, measured / (1024.0 * 1024.0));

    // `measured`, not the bare module footprint — module_bytes.hpp's floor
    // contract is "callers take max(...) so the registry never under-counts",
    // which UnetModel and ComponentModel already follow.
    DeviceCopy copy(model, measured, streamed_ ? DeviceCopy::Form::Streamed : DeviceCopy::Form::Full,
                    streamed_ ? weights.bytes() : measured);
    // Writer fence recorded here, BEFORE register_model (round-6 + re-audit):
    // see the block comment in ComponentModel::materialise. A throw after
    // registration would strand a live, undroppable residency row.
    publish_writer_fence(copy.mutation_mu_ptr(), g.device());
    if (g.has_residency()) {
        ComponentTenancy re;
        re.family         = "sdxl";
        re.copy_lane      = copy_lane;
        re.subkind        = subkind_;
        re.tenant         = tenant;
        re.label          = label_;
        re.bytes          = measured;   // the floor contract, as above
        re.payload        = this->key().hash;
        re.evict_priority = evict_priority_;
        // DECLINE on the INNER module's refcount, exactly as the
        // ComponentModuleCache hook did: callers adopt the encoder holder out
        // of the copy, so the outer shared_ptr stays unique and the generic
        // wrapper test would free an encoder still in use mid-forward.
        // weak_from_this(), not `this` — the pool can now reap a master, so a raw
        // capture would leave this hook calling into freed memory.
        std::weak_ptr<ModelBase> wself = this->weak_from_this();
        re.unload = [wself, idx = g.cuda_index(), copy_lane]() -> bool {
                const auto self = wself.lock();
                return !self || self->drop_copy_slot_idx(idx, copy_lane);
        };
        copy.set_token(g.register_model(std::move(re)));
    }
    return copy;
}

// ONE master store, for SDXL too. These used to be a private `models_` map
// right here, outside ModelPool -- so the CLIP and UNet masters had no LRU and
// NOTHING ever erased one, which is what made a bag-eviction sweep necessary in
// the first place. Now they are ordinary pool entries under the same budget and
// the same single-flight latch as every other family.
template <class Encoder>
std::shared_ptr<ClipModel<Encoder>> ClipStore<Encoder>::get_or_produce(
    const ContentKey& key, const std::string& label, c10::ScalarType dtype,
    double evict_priority, const std::shared_ptr<const SDXLCheckpoint>& ckpt,
    const char* subkind, bool streamed)
{
    auto& pool = ModelCache::system().pool_for(key.type());
    auto base = pool.get_or_produce(key, [&]() -> std::shared_ptr<ModelBase> {
        return std::make_shared<ClipModel<Encoder>>(key, label, dtype, evict_priority,
                                                    ckpt, subkind, streamed);
    });
    auto m = std::dynamic_pointer_cast<ClipModel<Encoder>>(base);
    if (!m) {
        // CLIP-L and CLIP-G share this pool namespace with the UNet and the bag,
        // so a key collision here is TYPE CONFUSION rather than a stale entry.
        // The per-store maps made that structurally impossible; it becomes
        // possible with the unification, so it gets a real check.
        throw std::runtime_error("clip-store: key collision on " + key.describe() +
                                 " -- a master of another component type already "
                                 "owns this key");
    }
    return m;
}

// (is_host_ballast + both sweep_unreferenced implementations DELETED. They
//  existed because these stores only ever INSERTED and therefore held masters
//  forever, so a bag eviction had to reach in and sweep the derived masters that
//  were still pinning it. Pool entries have an LRU and a reap path, so the
//  condition the sweep was written for cannot arise.)

template class ClipModel<CLIPLEncoder>;
template class ClipModel<CLIPGEncoder>;
template class ClipStore<CLIPLEncoder>;
template class ClipStore<CLIPGEncoder>;

// ---------------------------------------------------------------------------
// UNet

ContentKey unet_content_key(const ComponentPayloadHash& unet_payload,
                            const std::string& bake_sig,
                            c10::ScalarType dtype,
                            const std::string& label)
{
    ContentKey k;
    k.ref  = ModelRef{ModelFamily::SDXL, ModelSubkind::SdxlUnet, label};
    // The WHOLE stack signature, not per-LoRA: one master per (base, stack).
    k.hash = payload_hash_of(unet_payload.digest.hex() + ":" + bake_sig + ":" +
                             std::to_string(static_cast<int>(dtype)));
    return k;
}

ContentKey sdxl_unet_streamed_key(ContentKey resident) {
    resident.hash = payload_hash_of(resident.hash.digest.hex() + ":streamed-unet");
    return resident;
}

UnetModel::UnetModel(ContentKey key, std::string label, c10::ScalarType dtype,
                     double evict_priority, std::shared_ptr<const Weights> representation,
                     SdxlTuning tuning, bool streamed, std::shared_ptr<const HostBlockManifest> blocks)
    : Model<SDXLUNet>(std::move(key)), label_(std::move(label)), dtype_(dtype),
      evict_priority_(evict_priority), tuning_(tuning), streamed_(streamed), blocks_(std::move(blocks)) {
    this->set_master(std::move(representation));
}


namespace {
// THE POINT OF THE fp8 PATH: quantise ONCE, keep the result in system RAM, and never
// convert again at generation time.
//
// Before this, every UNet load H2D'd the full bf16 master (4.9 GiB), quantised it on the
// GPU, and dropped the bf16 -- so each load paid the whole bf16 transfer, a GPU quantise
// pass, and a transient peak of bf16 + fp8 resident at once, on every eviction, every
// card, every bake variant.
//
// The quantised form lives in the ORDINARY MODEL POOL, not a private map. A static cache
// would have been a second, invisible memory owner with no budget and no eviction --
// growing without bound as a burrow cycled checkpoints and bake variants, and competing
// for the same RAM the pool is trying to manage. As a pool entry it inherits everything
// that already exists: the [cache-N] budget, "evict nothing until the budget is actually
// under pressure, then least-recently-used", and the lower evict_priority that makes
// baked variants decay before clean ones (the key is derived from the UnetModel's, which
// already carries the bake signature and its subkind).
//
// LoraMasterModel is the host-only ModelBase this needs -- a Weights bag with real
// host_bytes(), no device copy, budgeted and LRU'd like everything else. Its name says
// LoRA because that was its first user; the shape is generic.
//
// NOT KEYED BY ARCH. It was, and the reason given no longer existed:
//
//     "the bf16 master is deliberately LEFT IN PLACE. A burrow can be mixed: maltose
//      has a 3090 Ti (sm_86, no fp8 tensor cores) beside Blackwell cards. Those cards
//      never look this up and never write it -- they load the bf16 master exactly as
//      before."
//
// The bf16 master is not left in place any more -- see "THE bf16 MASTER GOES" further
// down, which drops it once the fp8 form exists so the model does not own its weights
// twice. An sm_86 card therefore already restores the fp8 bag and expands it with
// expand_fp8_to_dense; `expand_after_load` in materialise() is that path. It was not
// reading a bf16 master, it was looking up an arch key that nothing ever writes (only
// cards WITH fp8 tensor cores promote), missing, and falling through.
//
// THE BITS ARE ARCHITECTURE-INDEPENDENT. quantize_to_fp8 is a per-row or per-tensor
// absmax, a divide, a clamp and a cast to e4m3. amax is a max, which is exact and
// order-independent -- unlike a float sum, it cannot vary with reduction order -- and
// the rest is elementwise IEEE. Two cards handed the same checkpoint produce the same
// bytes. Keying by arch made every card in a mixed burrow quantise and store its own
// identical copy.
//
// The activation CALIBRATION cache keeps its arch, and that asymmetry is deliberate:
// those scales come from observing real forwards, whose matmuls genuinely can differ
// between architectures. Weights are computed, activations are measured.
ContentKey unet_fp8_key(const ContentKey& base, const SdxlTuning& tuning) {
    ContentKey k;
    k.ref  = base.ref;   // same family + subkind => same pool, same evict priority class
    // (":geglu=1" -- the GEGLU projections' rows interleaved for the hand-written epilogue
    // -- is a different master: absent, the key is exactly what it always was.)
    k.hash = payload_hash_of(base.hash.digest.hex() + ":fp8:pc="
        + (tuning.fp8_per_channel ? "1" : "0") + ":protect="
        + (tuning.fp8_protect_ffn_down ? "1" : "0")
        + (tuning.fp8_geglu_interleave ? ":geglu=1" : "")
        // (":conv=2": e4m3 masters also hold the up/down-sampling convolutions.)
        + (tuning.fp8_conv ? (tuning.fp8_conv_int8 ? ":conv=i8" : ":conv=2") : "")
        + (tuning.linear_int8 ? ":lin8=1" : ""));
    return k;
}

// The GEGLU projection ([value W | gate W] rows) as the hand-written epilogue reads it:
// output row r holds source row geglu_source_row(r, W) (sdxl_fp8::interleave_geglu_rows).
bool geglu_projection(const std::string& name) {
    return name.ends_with(".ff.net.0.proj.weight") || name.ends_with(".ff.net.0.proj.bias");
}
std::size_t geglu_source_row(std::size_t row, std::size_t width) {
    constexpr std::size_t group = sdxl_fp8::kGegluGroup;
    const std::size_t pair = row / (2 * group), half = (row / group) % 2, j = row % group;
    return half * width + pair * group + j;
}
// Walk the UNet's transformer linears exactly as the promotion does, so the shell pass
// and the quantise pass can never disagree about WHICH layers are fp8.
template <class F>
int for_each_promotable_linear(torch::nn::Module& m, bool protect_ffn_down, F&& fn) {
    int n = 0;
    for (auto& mk : m.named_modules()) {
        auto* lin = mk.value()->as<foxburrow::nn::LinearImpl>();
        if (!lin) continue;
        if (mk.key().find(".transformer_blocks.") == std::string::npos) continue;
        if (protect_ffn_down && mk.key().size() >= 8
            && mk.key().compare(mk.key().size() - 8, 8, "ff.net.2") == 0) continue;
        fn(*lin); ++n;
    }
    return n;
}

// Names of the promoted layers, in walk order. The calibration file stores one scale per
// entry, so the order and the set are part of the cache key's validity, not incidental.
bool master_holds_fp8(const std::shared_ptr<const Weights>& w) {
    if (!w) return false;
    for (const auto& k : w->keys())
        if (k.size() >= 10 && k.compare(k.size() - 10, 10, "weight_fp8") == 0) return true;
    return false;
}

}  // namespace

bool sdxl_fp8_selected(const std::string& name, const torch::Tensor& value, const SdxlTuning& tuning) {
    return fb::rank(value) == 2 && name.ends_with(".weight")
        && name.find(".transformer_blocks.") != std::string::npos
        && !(tuning.fp8_protect_ffn_down && name.ends_with(".ff.net.2.weight"));
}

bool sdxl_linear_int8_selected(const std::string& name, const torch::Tensor& value, const SdxlTuning& tuning) {
    // The linears whose inputs measured more accurate as s8 per token than e4m3 per tensor
    // on real activations (fp8_conv_probe): attn1's q/k/v and out, attn2's out, the GEGLU
    // projection. (attn2's q and the down projection stay e4m3.) Only shapes the s8 GEMM
    // takes (sdxl_fp8::gemm: K % 128, N % 8, a GEGLU projection's N in whole value/gate
    // groups) with K within the per-row quantisers' reach: an s8 layer has no other path.
    if (!tuning.linear_int8 || !sdxl_fp8_selected(name, value, tuning) || fb::rank(value) != 2 || fb::weight_numel(value) == 0)
        return false;
    if (const auto shape = fb::weight_sizes(value); shape[0] % 8 || shape[1] % 128 || shape[1] > 2048 ||
        (geglu_projection(name) && shape[0] % (2 * sdxl_fp8::kGegluGroup)))
        return false;
    for (const char* tail : {".attn1.to_q.weight", ".attn1.to_k.weight", ".attn1.to_v.weight",
                             ".attn1.to_out.0.weight", ".attn2.to_out.0.weight", ".ff.net.0.proj.weight"})
        if (name.ends_with(tail)) return true;
    return false;
}

bool sdxl_fp8_conv_selected(const std::string& name, const torch::Tensor& value, const SdxlTuning& tuning) {
    // The ResBlocks' two convolutions (3x3 in SDXL; any square kernel the kernel takes),
    // whose inputs are GroupNorm+SiLU's: it writes them as e4m3. (sdxl_fp8::conv takes
    // C % 64 == 0 and Cout % 8 == 0; SDXL's all are.)
    // With e4m3, also the up path's upsampling convolutions (output_blocks.N.K.conv, read
    // through the nearest mapping) and the down path's stride-2 ones (input_blocks.N.0.op),
    // whose fp16 inputs are quantised as a linear's are (fp8::quantize_dynamic).
    // Matched exactly: "output_blocks.<n>.<k>.conv.weight" / "input_blocks.<n>.0.op.weight"
    // (after any prefix), not any name that happens to contain the pieces.
    const auto shaped = [&](const std::string& head, const std::string& tail, bool middle_zero) {
        const auto at = name.rfind(head);
        if (at == std::string::npos || !name.ends_with(tail) || at + head.size() > name.size() - tail.size())
            return false;
        const auto mid = name.substr(at + head.size(), name.size() - tail.size() - at - head.size());
        const auto dot = mid.find('.');   // "<n>.<k>"
        if (dot == std::string::npos || dot == 0 || dot + 1 >= mid.size()) return false;
        const auto digits = [](const std::string& s) {
            return !s.empty() && std::all_of(s.begin(), s.end(), [](char ch) { return ch >= '0' && ch <= '9'; });
        };
        const auto k = mid.substr(dot + 1);
        return digits(mid.substr(0, dot)) && digits(k) && (!middle_zero || k == "0");
    };
    const bool resample = !tuning.fp8_conv_int8 &&
        (shaped("output_blocks.", ".conv.weight", false) || shaped("input_blocks.", ".op.weight", true));
    if (!tuning.fp8_conv || fb::rank(value) != 4
        || !(name.ends_with(".in_layers.2.weight") || name.ends_with(".out_layers.3.weight") || resample))
        return false;
    const auto shape = fb::weight_sizes(value);
    return shape[2] == shape[3] && shape[1] % 64 == 0 && shape[0] % 8 == 0 && fb::weight_numel(value) > 0;
}
namespace {
// float -> e4m3fn, round to nearest even, for |x| <= 448 or NaN (callers clamp first):
// the value c10::Float8_e4m3fn gives (fp8_host_quant_check compares every float), a few
// times faster -- a convolution's per-channel scales rule out quantize_e4m3's table.
std::uint8_t e4m3_bits(float x) {
    std::uint32_t bits;
    std::memcpy(&bits, &x, sizeof bits);
    const auto sign = static_cast<std::uint8_t>((bits >> 24) & 0x80);
    bits &= 0x7fffffffu;
    if (bits > 0x7f800000u) return sign | 0x7f;   // NaN
    if (bits < 0x3c800000u) {                     // below 2^-6: subnormal, steps of 2^-9
        float magnitude;
        std::memcpy(&magnitude, &bits, sizeof magnitude);
        return sign | static_cast<std::uint8_t>(std::nearbyint(magnitude * 512.0f));
    }
    bits += 0x7ffffu + ((bits >> 20) & 1u);       // the mantissa to 3 bits, ties to even
    return sign | static_cast<std::uint8_t>((bits >> 20) - (120u << 3));
}

// A convolution weight [Cout, Cin, k, k] as sdxl_fp8::conv reads it: e4m3 [Cout, k, k, Cin]
// (K-contiguous, tap-major), each output channel divided by its own scale, its absmax / 448
// (as sdxl_fp8_rowwise's rows, and as quantize_e4m3: a NaN in the channel makes it 1).
// INT8 ([sdxl] fp8_conv_format = int8): s8 instead, scale = absmax / 127, each value
// rounded to nearest even -- the same layout. s8 has no NaN: a NaN weight is stored as 0
// (and an Inf channel's scale is Inf, so its outputs are NaN, as e4m3's are).
template <class T, bool INT8 = false>
void quantize_conv_e4m3(const T* values, std::size_t cout, std::size_t cin, std::size_t taps, std::uint8_t* out,
                        float* scales) {
    const std::size_t per = cin * taps;
    const auto limit = INT8 ? 127.0f : static_cast<float>(fp8::kE4M3Max);
    for (std::size_t o = 0; o < cout; ++o) {
        const T* row = values + o * per;
        float maximum = 0;
        bool seen_nan = false;
        for (std::size_t i = 0; i < per; ++i) {
            const float magnitude = std::fabs(static_cast<float>(row[i]));
            seen_nan |= magnitude != magnitude;
            maximum = magnitude > maximum ? magnitude : maximum;
        }
        double scale = seen_nan ? 1 : (maximum > 0 ? maximum / limit : 1);
        if (!(scale > 0)) scale = 1;
        const auto divisor = static_cast<float>(scale);
        scales[o] = divisor;
        std::uint8_t* destination = out + o * per;
        for (std::size_t c = 0; c < cin; ++c)
            for (std::size_t t = 0; t < taps; ++t) {
                const float v = static_cast<float>(row[c * taps + t]) / divisor;
                if constexpr (INT8)
                    destination[t * cin + c] = static_cast<std::uint8_t>(static_cast<std::int8_t>(
                        v != v ? 0.0f : std::nearbyint(std::min(std::max(v, -limit), limit))));
                else
                    destination[t * cin + c] = e4m3_bits(v != v ? v : std::min(std::max(v, -limit), limit));
            }
    }
}

// A linear weight [N, K] as s8 rows ([sdxl] linear_int8): each row / (its |max| / 127),
// rounded half to even (a NaN to 0; a zero row's scale 1). geglu_row_len > 0: a GEGLU
// projection, its rows (and scales) written in the interleaved order (geglu_source_row).
template <class T>
void quantize_rows_s8_host(const T* values, std::size_t rows, std::size_t cols, std::int8_t* out, float* scales,
                           bool interleave) {
    for (std::size_t r = 0; r < rows; ++r) {
        const T* row = values + (interleave ? geglu_source_row(r, rows / 2) : r) * cols;
        float maximum = 0;
        bool seen_nan = false;
        for (std::size_t i = 0; i < cols; ++i) {
            const float magnitude = std::fabs(static_cast<float>(row[i]));
            seen_nan |= magnitude != magnitude;
            maximum = magnitude > maximum ? magnitude : maximum;
        }
        double scale = seen_nan ? 1 : (maximum > 0 ? maximum / 127.0 : 1);
        if (!(scale > 0) || !std::isfinite(scale)) scale = 1;
        const auto divisor = static_cast<float>(scale);
        scales[r] = divisor;
        for (std::size_t i = 0; i < cols; ++i) {
            const float v = static_cast<float>(row[i]) / divisor;
            out[r * cols + i] = static_cast<std::int8_t>(v != v ? 0.0f : std::nearbyint(std::min(std::max(v, -127.0f), 127.0f)));
        }
    }
}

void quantize_rows_s8_host_tensor(const torch::Tensor& source, std::int8_t* out, float* scales, bool interleave) {
    const auto shape = fb::weight_sizes(source);
    const auto rows = static_cast<std::size_t>(shape[0]), cols = static_cast<std::size_t>(shape[1]);
    switch (source.scalar_type()) {
        case torch::kHalf: return quantize_rows_s8_host(source.const_data_ptr<c10::Half>(), rows, cols, out, scales, interleave);
        case torch::kBFloat16:
            return quantize_rows_s8_host(source.const_data_ptr<c10::BFloat16>(), rows, cols, out, scales, interleave);
        case torch::kFloat: return quantize_rows_s8_host(source.const_data_ptr<float>(), rows, cols, out, scales, interleave);
        default: throw std::logic_error("SDXL s8 linear quantise: no pass for this dtype");
    }
}

void quantize_conv_e4m3_tensor(const torch::Tensor& source, std::uint8_t* out, float* scales, bool int8) {
    TORCH_CHECK(source.dim() == 4 && source.is_contiguous(), "SDXL fp8 conv quantise needs a contiguous 4-D weight");
    const auto shape = fb::weight_sizes(source);
    const auto cout = static_cast<std::size_t>(shape[0]), cin = static_cast<std::size_t>(shape[1]);
    const auto taps = static_cast<std::size_t>(shape[2] * shape[3]);
    const auto run = [&](const auto* values) {
        using T = std::remove_cv_t<std::remove_pointer_t<decltype(values)>>;
        if (int8) quantize_conv_e4m3<T, true>(values, cout, cin, taps, out, scales);
        else quantize_conv_e4m3<T, false>(values, cout, cin, taps, out, scales);
    };
    switch (source.scalar_type()) {
        case torch::kHalf: return run(source.const_data_ptr<c10::Half>());
        case torch::kBFloat16: return run(source.const_data_ptr<c10::BFloat16>());
        case torch::kFloat: return run(source.const_data_ptr<float>());
        default: throw std::logic_error("SDXL fp8 conv quantise: no pass for this dtype");
    }
}
}  // namespace

std::uint8_t sdxl_e4m3_bits(float x) { return e4m3_bits(x); }

namespace {
// The per-tensor quantise in two passes over the source, split across a few
// threads: |x| max, then x / scale, clamp, e4m3 cast per element. The torch
// expression it replaces made six single-threaded fp32 passes (the preparation
// thread runs ATen at one thread); with fp8 on, the sdxl_gpu_bake stage spent
// 11-13 s per new LoRA stack on maltose, nearly all of it here. Same
// arithmetic, so the same bytes: fp32 divide by the fp32 scale, NaN kept by
// the clamp, c10's own e4m3 conversion.
//
// Split by host_parallel_for: the preparation scope holds ATen to one thread,
// and these plain threads add a bounded few for the length of one tensor.
constexpr std::size_t kFp8HostWorkers = 8;
bool fused_sdxl_quantise(c10::ScalarType type) {
    return type == torch::kHalf || type == torch::kBFloat16 || type == torch::kFloat;
}
// The arithmetic alone, on raw memory: no torch allocation, so it may run on
// any thread (prepare_sdxl_fp8_host runs whole tensors on a worker pool).
// Writes count e4m3 bytes to `out`, split over `workers` threads (1: this
// thread only), and returns the fp32 divisor, the stored weight scale.
// geglu_row_len > 0: the matrix is a GEGLU projection of rows that long, written in the
// interleaved row order (geglu_source_row). The scale is a max, which row order cannot
// change, so every byte is the plain pass's byte, moved.
template <class T>
float quantize_e4m3(const T* values, std::size_t count, std::uint8_t* out, std::size_t workers,
                    std::size_t geglu_row_len = 0) {
    constexpr std::size_t kWorkers = kFp8HostWorkers, kMinSplit = std::size_t{1} << 20;
    workers = std::min(count < kMinSplit ? std::size_t{1} : workers, kWorkers);
    const auto split = [&](auto&& fn) { host_parallel_for(count, workers, kMinSplit, fn); };
    // Half and bf16 are 16-bit patterns, which makes both passes cheap without
    // changing a result. With the sign cleared, a pattern's integer order IS
    // its magnitude order (NaNs sort above Inf), so the max is an integer max.
    // And x / scale, clamp, e4m3 is a function of the pattern alone, so it is
    // evaluated once per magnitude that occurs (at most 32768, about 16k for
    // weights within +-1) through c10's own conversion and then looked up:
    // c10's float -> e4m3 is scalar bit work (~15 ns an element on maltose)
    // and was most of this function's time. Negation commutes with the divide,
    // the clamp and the cast (each is sign-symmetric), so a negative pattern's
    // byte is its magnitude's with the sign bit set.
    constexpr bool kSixteenBit = !std::is_same_v<T, float>;
    constexpr std::uint16_t kInfinity = std::is_same_v<T, c10::Half> ? 0x7c00 : 0x7f80;
    std::array<float, kWorkers> maxima{};
    std::array<std::uint16_t, kWorkers> patterns{};
    std::array<bool, kWorkers> nan{};
    split([&](std::size_t w, std::size_t begin, std::size_t end) {
        if constexpr (kSixteenBit) {
            std::uint16_t largest = 0;
            for (std::size_t i = begin; i < end; ++i)
                largest = std::max<std::uint16_t>(largest, values[i].x & 0x7fff);
            patterns[w] = largest;
        } else {
            float maximum = 0;
            bool seen_nan = false;
            for (std::size_t i = begin; i < end; ++i) {
                const float magnitude = std::fabs(values[i]);
                seen_nan |= magnitude != magnitude;
                maximum = magnitude > maximum ? magnitude : maximum;
            }
            maxima[w] = maximum;
            nan[w] = seen_nan;
        }
    });
    float maximum = 0;
    bool seen_nan = false;
    std::uint16_t largest = 0;
    for (std::size_t w = 0; w < workers; ++w) {
        if constexpr (kSixteenBit) {
            largest = std::max(largest, patterns[w]);
        } else {
            maximum = std::max(maximum, maxima[w]);
            seen_nan |= nan[w];
        }
    }
    if constexpr (kSixteenBit) {
        seen_nan = largest > kInfinity;
        maximum = static_cast<float>(T(largest, T::from_bits()));
    }
    // As ATen's max: a NaN anywhere is the maximum, and a NaN scale becomes 1.
    // The scale is a double rounded once to the stored fp32 (as torch::full of
    // a double into an fp32 tensor rounds it).
    double scale = seen_nan ? 1 : (maximum > 0 ? maximum / fp8::kE4M3Max : 1);
    if (!(scale > 0)) scale = 1;
    const auto divisor = static_cast<float>(scale);
    const auto limit = static_cast<float>(fp8::kE4M3Max);
    const auto quantise = [&](float x) {
        const float v = x / divisor;
        return c10::Float8_e4m3fn(v != v ? v : std::min(std::max(v, -limit), limit)).x;
    };
    // Every magnitude up to the largest present, or all of them past a NaN. On the
    // stack, not the heap: this runs on pool workers, which must not throw.
    std::array<std::uint8_t, 0x8000> table;
    if constexpr (kSixteenBit)
        for (std::size_t bits = 0; bits <= largest; ++bits)
            table[bits] = quantise(static_cast<float>(T(static_cast<std::uint16_t>(bits), T::from_bits())));
    const auto convert = [&](std::size_t from, std::size_t to, std::size_t n) {
        for (std::size_t i = 0; i < n; ++i) {
            if constexpr (kSixteenBit) {
                const std::uint16_t bits = values[from + i].x;
                out[to + i] = table[bits & 0x7fff] | static_cast<std::uint8_t>((bits >> 8) & 0x80);
            } else {
                out[to + i] = quantise(values[from + i]);
            }
        }
    };
    if (geglu_row_len == 0) {
        split([&](std::size_t, std::size_t begin, std::size_t end) { convert(begin, begin, end - begin); });
    } else {
        const std::size_t rows = count / geglu_row_len;
        host_parallel_for(rows, workers, 1, [&](std::size_t, std::size_t begin, std::size_t end) {
            for (std::size_t r = begin; r < end; ++r)
                convert(geglu_source_row(r, rows / 2) * geglu_row_len, r * geglu_row_len, geglu_row_len);
        });
    }
    return divisor;
}

// quantize_e4m3 over a contiguous half / bf16 / float tensor's memory.
float quantize_e4m3_tensor(const torch::Tensor& source, std::uint8_t* out, std::size_t workers,
                           std::size_t geglu_row_len = 0) {
    const auto count = static_cast<std::size_t>(fb::weight_numel(source));
    switch (source.scalar_type()) {
        case torch::kHalf:
            return quantize_e4m3(source.const_data_ptr<c10::Half>(), count, out, workers, geglu_row_len);
        case torch::kBFloat16:
            return quantize_e4m3(source.const_data_ptr<c10::BFloat16>(), count, out, workers, geglu_row_len);
        case torch::kFloat:
            return quantize_e4m3(source.const_data_ptr<float>(), count, out, workers, geglu_row_len);
        default: throw std::logic_error("SDXL fp8 host quantise: no fused pass for this dtype");
    }
}
}  // namespace

bool sdxl_fp8_rowwise(at::IntArrayRef shape, const SdxlTuning& tuning) {
    return tuning.fp8_per_channel && !shape.empty() && shape[0] > 1 && c10::multiply_integers(shape) > 0;
}

std::array<torch::Tensor, 3> quantize_sdxl_host_tensor(const torch::Tensor& source, const SdxlTuning& tuning,
                                                       const torch::Tensor& into) {
    const bool rowwise = sdxl_fp8_rowwise(fb::weight_sizes(source), tuning);
    if (into.defined())
        TORCH_CHECK(into.is_meta() == source.is_meta() && into.is_contiguous()
                    && into.scalar_type() == torch::kFloat8_e4m3fn && into.sizes() == source.sizes(),
                    "SDXL fp8 host quantise: `into` must match the matrix");
    if (!rowwise && fused_sdxl_quantise(source.scalar_type())) {
        // The planning replay allocates exactly what the real pass does: the
        // scale, and the matrix unless `into` is its home; no temporaries.
        // Other dtypes replay the torch expression below, which is also what
        // they run.
        auto matrix = into.defined() ? into
                                     : torch::empty(fb::weight_sizes(source), source.options().dtype(torch::kFloat8_e4m3fn));
        if (source.is_meta())
            return std::array<torch::Tensor, 3>{
                matrix, torch::full({1}, 1.0, source.options().dtype(torch::kFloat32)), torch::Tensor{}};
        // The plan funds the outputs only, so a strided view (which no caller
        // passes) would need an unfunded copy: refuse it rather than allocate.
        TORCH_CHECK(source.is_contiguous(), "SDXL fp8 host quantise needs a contiguous source");
        const auto divisor = quantize_e4m3_tensor(
            source, reinterpret_cast<std::uint8_t*>(matrix.data_ptr<c10::Float8_e4m3fn>()), kFp8HostWorkers);
        return std::array<torch::Tensor, 3>{
            matrix, torch::full({1}, static_cast<double>(divisor), source.options().dtype(torch::kFloat32)),
            torch::Tensor{}};
    }
    const auto fp32 = source.to(torch::kFloat32);
    torch::Tensor rows;
    double scale = 1;
    if (rowwise) {
        // (A tensor divisor here too; see below.)
        const auto limit = torch::full({1}, fp8::kE4M3Max, fp32.options());
        // abs has no Meta kernel: the planning replay allocates its result's
        // stand-in, the same bytes, and carries on with the shapes.
        const auto magnitude = source.is_meta() ? torch::empty_like(fp32) : fp32.abs();
        rows = magnitude.amax(1, true).div_(limit).clamp_min(1e-12);
        // (The stock full maximum has no Meta kernel: a planning replay
        // declares its one-element result itself.)
        const auto maximum = source.is_meta() ? torch::empty({}, rows.options()) : rows.max();
        if (!source.is_meta()) scale = maximum.item<double>();
    } else if (!source.is_meta() && fb::weight_numel(source) == 0) {
        scale = 1;   // (as the fused pass: the full max has no empty case)
    } else if (!source.is_meta()) {
        const auto maximum = fp32.abs().max().item<double>();
        scale = maximum > 0 ? maximum / fp8::kE4M3Max : 1;
    } else {
        // The replay of the line above: abs and the full max have no Meta
        // kernels, so it allocates their results' stand-ins.
        const auto magnitude = torch::empty_like(fp32);
        const auto maximum = torch::empty({}, magnitude.options());
        (void)maximum;
    }
    if (!(scale > 0)) scale = 1;
    // The divisor as an fp32 tensor, not a host number: dividing by a number
    // wraps it in tensors, and how many differs between the CPU and the Meta
    // replay that sizes this expression's scratch (the replay came up 256
    // bytes short and every fp8 preparation failed its funded layout).
    auto scalar = torch::full({1}, scale, source.options().dtype(torch::kFloat32));
    auto matrix = (rowwise ? fp32 / rows : fp32 / scalar)
        .clamp(-fp8::kE4M3Max, fp8::kE4M3Max).to(torch::kFloat8_e4m3fn).contiguous();
    auto residual = rowwise ? (rows / scalar).reshape({-1}).to(torch::kBFloat16).contiguous()
                            : torch::Tensor{};
    if (into.defined()) {
        into.copy_(matrix);
        matrix = into;
    }
    return std::array<torch::Tensor,3>{matrix, scalar, residual};
}

SdxlFp8HostPlan plan_sdxl_fp8_tensor(const torch::Tensor& source, const SdxlTuning& tuning) {
    CpuPreparationThreadScope local_tensor_work;
    const auto metadata = torch::empty(fb::weight_sizes(source), source.options().device(torch::kMeta));
    // Every caller hands the matrix's destination in as `into`, so the matrix
    // is a destination byte, never a scratch byte: it is made before tracing.
    const auto matrix = torch::empty(fb::weight_sizes(source), metadata.options().dtype(torch::kFloat8_e4m3fn));
    MetaAllocationTraceScope trace(HostWeightSlab::aligned_bytes(1));
    HostTensorAllocationTraceScope host_trace;
    const auto tensors = quantize_sdxl_host_tensor(metadata, tuning, matrix);
    SdxlFp8HostPlan plan;
    plan.scratch_bytes = checked_resource_add(trace.allocated_bytes(), host_trace.allocated_bytes());
    for (const auto& tensor : tensors)
        if (tensor.defined()) plan.destination_bytes = checked_resource_add(plan.destination_bytes,
            HostWeightSlab::aligned_bytes(fb::weight_bytes(tensor)));
    return plan;
}

SdxlFp8HostPlan plan_sdxl_fp8_host(const Weights& clean, const SdxlTuning& tuning) {
    SdxlFp8HostPlan plan;
    if (!tuning.fp8_enabled) return plan;
    CpuPreparationThreadScope local_tensor_work;
    for (const auto& name : clean.keys()) {
        const auto& source = *clean.get(name);
        if (sdxl_linear_int8_selected(name, source, tuning)) {
            // (The s8 matrix and its per-row scales; no scratch.)
            plan.destination_bytes = checked_resource_add(plan.destination_bytes,
                HostWeightSlab::aligned_bytes(static_cast<std::size_t>(fb::weight_numel(source))));
            plan.destination_bytes = checked_resource_add(plan.destination_bytes,
                HostWeightSlab::aligned_bytes(static_cast<std::size_t>(fb::weight_sizes(source)[0]) * sizeof(float)));
        } else if (sdxl_fp8_selected(name, source, tuning)) {
            const auto tensor_plan = plan_sdxl_fp8_tensor(source, tuning);
            plan.scratch_bytes = std::max(plan.scratch_bytes, tensor_plan.scratch_bytes);
            plan.destination_bytes = checked_resource_add(plan.destination_bytes, tensor_plan.destination_bytes);
        } else if (sdxl_fp8_conv_selected(name, source, tuning)) {
            // (The e4m3 or s8 matrix, a byte an element, and the per-channel scales; no scratch.)
            plan.destination_bytes = checked_resource_add(plan.destination_bytes,
                HostWeightSlab::aligned_bytes(static_cast<std::size_t>(fb::weight_numel(source))));
            plan.destination_bytes = checked_resource_add(plan.destination_bytes,
                HostWeightSlab::aligned_bytes(static_cast<std::size_t>(fb::weight_sizes(source)[0]) * sizeof(float)));
        } else plan.destination_bytes = checked_resource_add(plan.destination_bytes,
            HostWeightSlab::aligned_bytes(fb::weight_bytes(source)));
    }
    return plan;
}

std::shared_ptr<ModelBase> find_sdxl_fp8_host(const ContentKey& base, const SdxlTuning& tuning) {
    if (!tuning.fp8_enabled) return {};
    const auto key = unet_fp8_key(base, tuning);
    return ModelCache::system().pool_for(key.type()).get(key);
}

std::shared_ptr<ModelBase> prepare_sdxl_fp8_host(
    const ContentKey& base, const std::string& label, c10::ScalarType dtype,
    const Weights& clean, const SdxlTuning& tuning, const SdxlFp8HostPlan& plan) {
    if (!tuning.fp8_enabled) return {};
    const auto key = unet_fp8_key(base, tuning);
    auto& pool = ModelCache::system().pool_for(key.type());
    return pool.get_or_prepare(key, [&](ModelPool::Preparation& preparation) -> std::shared_ptr<ModelBase> {
        torch::NoGradGuard no_grad;
        CpuPreparationThreadScope local_tensor_work;
        preparation.reserve(checked_resource_add(plan.destination_bytes, plan.scratch_bytes));
        Weights storage(unet_fp8_tenant(label), clean.prefix(), dtype, clean.home_node());
        storage.retain_preparation(preparation.storage(plan.destination_bytes));
        if (!storage.reserve_storage(plan.destination_bytes)) throw std::runtime_error("SDXL FP8 source allocation refused");
        std::unique_ptr<HostTensorScratch> scratch;
        if (plan.scratch_bytes) {
            auto backing = HostWeightSlab::make(plan.scratch_bytes, preparation.storage(plan.scratch_bytes));
            if (!backing) throw std::bad_alloc();
            scratch = std::make_unique<HostTensorScratch>(std::move(backing));
        }
        fill_sdxl_fp8_host(storage, clean, tuning, scratch.get(), label);
        return std::make_shared<LoraMasterModel>(key, unet_fp8_tenant(label), std::make_shared<const Weights>(std::move(storage)));
    });
}

void fill_sdxl_fp8_host(Weights& storage, const Weights& clean, const SdxlTuning& tuning,
                        HostTensorScratch* scratch, const std::string& label) {
    using Clock = std::chrono::steady_clock;
    const auto started = Clock::now();
    // First, on this thread, every output gets its place in the promoted
    // storage (same order and sizes as the plan). Then one pool of workers
    // takes whole tensors -- quantise this linear, copy that convolution --
    // until none are left. Per-tensor splitting started and joined threads
    // 1,400 times a promote and barely beat four workers with eight.
    struct Job {
        const torch::Tensor* source;
        std::uint8_t* matrix;    // quantise into here, scale into `scale`,
        float* scale;
        void* copy;              // or, when `copying`, copy the source here
        bool copying;
        std::size_t geglu_row_len;   // > 0: a GEGLU projection, rows written interleaved
        bool convolution = false;    // a convolution: `scale` is [Cout] (quantize_conv_e4m3)
        bool int8 = false;           // ... as s8 ([sdxl] fp8_conv_format = int8)
        bool linear_s8 = false;      // an s8 linear ([sdxl] linear_int8): `scale` is [N]
    };
    std::vector<Job> jobs;
    std::size_t quantized = 0, quantized_convolutions = 0, copied_bytes = 0;
    for (const auto& name : clean.keys()) {
        const auto& source = *clean.get(name);
        // The GEGLU projection's rows (and its bias) interleaved for the hand-written
        // epilogue; the module side reads tuning.fp8_geglu_interleave the same way.
        const bool interleave = tuning.fp8_geglu_interleave && geglu_projection(name);
        const std::size_t row_len = !interleave ? 0
            : fb::rank(source) == 1 ? 1 : static_cast<std::size_t>(fb::weight_numel(source) / fb::weight_sizes(source)[0]);
        if (interleave && (fb::weight_sizes(source)[0] % (2 * sdxl_fp8::kGegluGroup) || !fb::is_contiguous(source)))
            throw std::logic_error("GEGLU projection cannot be interleaved: " + name);
        if (sdxl_linear_int8_selected(name, source, tuning)) {
            // (Checked here, on this thread: the pool's workers must not throw.)
            TORCH_CHECK(source.is_contiguous() && fused_sdxl_quantise(source.scalar_type()),
                        "SDXL s8 linear quantise needs a contiguous half/bf16/float weight: ", name);
            const auto stem = name.substr(0, name.size() - std::string("weight").size());
            auto matrix = storage.allocate_host(fb::weight_sizes(source), torch::kChar);
            auto scales = storage.allocate_host({fb::weight_sizes(source)[0]}, torch::kFloat32);
            Job job{&source, static_cast<std::uint8_t*>(matrix.data_ptr()), scales.data_ptr<float>(), nullptr, false,
                    row_len};
            job.linear_s8 = true;
            jobs.push_back(job);
            storage.insert(stem + "weight_int8", std::move(matrix));
            storage.insert(stem + "weight_scale", std::move(scales));
            ++quantized;
            continue;
        }
        if (sdxl_fp8_conv_selected(name, source, tuning)) {
            // (Checked here, on this thread: the pool's workers must not throw.)
            TORCH_CHECK(source.is_contiguous() && fused_sdxl_quantise(source.scalar_type()),
                        "SDXL fp8 conv quantise needs a contiguous half/bf16/float weight: ", name);
            const auto stem = name.substr(0, name.size() - std::string("weight").size());
            const bool int8 = tuning.fp8_conv_int8;
            const auto shape = fb::weight_sizes(source);
            auto matrix = storage.allocate_host({shape[0], shape[2], shape[3], shape[1]},
                                                int8 ? torch::kChar : torch::kFloat8_e4m3fn);
            auto scales = storage.allocate_host({fb::weight_sizes(source)[0]}, torch::kFloat32);
            Job job{&source, static_cast<std::uint8_t*>(matrix.data_ptr()), scales.data_ptr<float>(), nullptr, false, 0};
            job.convolution = true;
            job.int8 = int8;
            jobs.push_back(job);
            storage.insert(stem + (int8 ? "weight_int8" : "weight_fp8"), std::move(matrix));
            storage.insert(stem + "weight_scale", std::move(scales));
            ++quantized_convolutions;
            continue;
        }
        if (!sdxl_fp8_selected(name, source, tuning)) {
            if (fb::is_contiguous(source)) {
                auto destination = storage.allocate_host(fb::weight_sizes(source), source.scalar_type());
                // (An empty tensor has nothing to copy, and no pointer to copy to.)
                if (fb::weight_bytes(source))
                    jobs.push_back({&source, nullptr, nullptr, destination.data_ptr(), true, row_len});
                storage.insert(name, std::move(destination));
            } else {
                storage.insert_host(name, source);
            }
            copied_bytes += fb::weight_bytes(source);
            continue;
        }
        const auto stem = name.substr(0, name.size() - std::string("weight").size());
        auto matrix = storage.allocate_host(fb::weight_sizes(source), torch::kFloat8_e4m3fn);
        ++quantized;
        const bool rowwise = sdxl_fp8_rowwise(fb::weight_sizes(source), tuning);
        if (!rowwise && fused_sdxl_quantise(source.scalar_type())) {
            // (A strided source is refused, as quantize_sdxl_host_tensor
            // refuses it: its plan has no room for a contiguous copy.)
            TORCH_CHECK(source.is_contiguous(), "SDXL fp8 host quantise needs a contiguous source: ", name);
            auto scale = storage.allocate_host({1}, torch::kFloat32);
            jobs.push_back({&source, reinterpret_cast<std::uint8_t*>(matrix.data_ptr<c10::Float8_e4m3fn>()),
                            scale.data_ptr<float>(), nullptr, false, row_len});
            storage.insert(stem + "weight_fp8", std::move(matrix));
            storage.insert(stem + "weight_scale", std::move(scale));
            continue;
        }
        // Per-channel scales and other dtypes: the torch expression, here.
        if (interleave)
            throw std::logic_error("an interleaved GEGLU projection needs per-tensor scales on half/bf16/float: " + name);
        if (!scratch) throw std::logic_error("SDXL FP8 transform has no funded scratch layout");
        HostTensorAllocationScope expression(*scratch);
        const auto values = quantize_sdxl_host_tensor(source, tuning, matrix);
        storage.insert(stem + "weight_fp8", std::move(matrix));
        storage.insert_host(stem + "weight_scale", values[1]);
        if (values[2].defined()) storage.insert_host(stem + "weight_scale_res", values[2]);
    }
    const auto placed = Clock::now();
    std::atomic<std::size_t> next{0}, helpers{0};
    const auto caller = std::this_thread::get_id();
    host_parallel_for(kFp8HostWorkers, kFp8HostWorkers, 1, [&](std::size_t, std::size_t, std::size_t) {
        // (A share whose thread could not be started runs on the caller.)
        if (std::this_thread::get_id() != caller) helpers.fetch_add(1, std::memory_order_relaxed);
        for (auto i = next.fetch_add(1, std::memory_order_relaxed); i < jobs.size();
             i = next.fetch_add(1, std::memory_order_relaxed)) {
            const auto& job = jobs[i];
            if (job.copying && job.geglu_row_len) {
                const auto row_bytes = job.geglu_row_len * job.source->element_size();
                const auto rows = static_cast<std::size_t>(fb::weight_numel(*job.source)) / job.geglu_row_len;
                const auto* from = static_cast<const std::uint8_t*>(job.source->const_data_ptr());
                for (std::size_t r = 0; r < rows; ++r)
                    std::memcpy(static_cast<std::uint8_t*>(job.copy) + r * row_bytes,
                                from + geglu_source_row(r, rows / 2) * row_bytes, row_bytes);
            } else if (job.copying) {
                std::memcpy(job.copy, job.source->const_data_ptr(), fb::weight_bytes(*job.source));
            } else if (job.linear_s8) {
                quantize_rows_s8_host_tensor(*job.source, reinterpret_cast<std::int8_t*>(job.matrix), job.scale,
                                             job.geglu_row_len > 0);
            } else if (job.convolution) {
                quantize_conv_e4m3_tensor(*job.source, job.matrix, job.scale, job.int8);
            } else {
                *job.scale = quantize_e4m3_tensor(*job.source, job.matrix, 1, job.geglu_row_len);
            }
        }
    });
    const auto worked = Clock::now();
    storage.finalize();
    const auto ms = [](Clock::duration d) {
        return std::chrono::duration_cast<std::chrono::milliseconds>(d).count();
    };
    spdlog::info("[fp8] '{}' host weights: {} linears and {} convolutions quantised and {} MiB kept "
                 "tensors copied in {} ms on {} threads; placed in {} ms; {} ms in all", label, quantized,
                 quantized_convolutions, copied_bytes >> 20, ms(worked - placed), helpers.load() + 1, ms(placed - started),
                 ms(Clock::now() - started));
}

SDXLUNet make_sdxl_unet_shape(const Weights& representation, c10::ScalarType dtype,
                             const SdxlTuning& tuning) {
    ShapeModuleConstructionScope shape_scope;
    SDXLUNet model;
    if (master_holds_fp8(std::shared_ptr<const Weights>(&representation, [](const Weights*) {}))) {
        // The linears the promote stored as s8 rows ([sdxl] linear_int8): exactly those whose
        // `weight_int8` the representation holds. (prepare_fp8_shell below then leaves them.)
        for (auto& entry : model->named_modules())
            if (auto* layer = entry.value()->as<foxburrow::nn::LinearImpl>())
                if (representation.get(entry.key() + ".weight_int8")) layer->prepare_int8_shell();
        for_each_promotable_linear(*model, tuning.fp8_protect_ffn_down,
            [&](foxburrow::nn::LinearImpl& layer) { layer.prepare_fp8_shell(tuning.fp8_per_channel); });
        // The promoted master stored the GEGLU projections' rows interleaved
        // (fill_sdxl_fp8_host, same tuning): their layers read them that way.
        if (tuning.fp8_geglu_interleave)
            for (auto& entry : model->named_modules())
                if (entry.key().ends_with(".ff.net.0.proj"))
                    if (auto* layer = entry.value()->as<foxburrow::nn::LinearImpl>())
                        layer->set_geglu_rows_interleaved(true);
        // The convolutions the promote stored as e4m3 or s8 ([sdxl] fp8_conv): exactly those
        // whose `weight_fp8` / `weight_int8` the representation holds.
        for (auto& entry : model->named_modules())
            if (auto* conv = entry.value()->as<foxburrow::nn::Conv2dImpl>()) {
                if (representation.get(entry.key() + ".weight_fp8")) conv->prepare_fp8_shell(false);
                else if (representation.get(entry.key() + ".weight_int8")) conv->prepare_fp8_shell(true);
            }
    }
    const auto shape = [&](auto entries) {
        for (auto& entry : entries) {
            auto& target = entry.value();
            if (!target.defined() || !fb::weight_numel(target)) continue;
            const auto* source = representation.get(entry.key());
            if (!source || fb::weight_sizes(*source) != fb::weight_sizes(target))
                throw std::logic_error("UNet prepared representation mismatch: " + entry.key());
            bind_inference_tensor(target, at::empty(fb::weight_sizes(*source), source->options().device(at::kMeta)));
        }
    };
    shape(model->named_parameters(true));
    shape(model->named_buffers(true));
    for_each_promotable_linear(*model, tuning.fp8_protect_ffn_down,
        [&](foxburrow::nn::LinearImpl& layer) {
            layer.set_fp8_act_headroom(tuning.fp8_act_headroom);
            layer.set_fp8_calib_forwards(tuning.fp8_calib_forwards);
            layer.set_fp8_dynamic_act(tuning.fp8_dynamic_act);
        });
    (void)dtype;
    return model;
}
ModuleLayout sdxl_unet_layout(SDXLUNet& model) {
    std::vector<SlotTensor> entries;
    const auto add = [&](auto tensors) {
        for (const auto& tensor : tensors)
            if (tensor.value().defined() && fb::weight_numel(tensor.value()))
                entries.push_back({tensor.key(), tensor.value().scalar_type(), fb::weight_sizes(tensor.value())});
    };
    add(model->named_parameters(true)); add(model->named_buffers(true));
    return tensor_layout(entries);
}

std::size_t sdxl_unet_convolution_repack_bytes(SDXLUNet& model) {
    std::size_t pending = 0;
    for (const auto& entry : model->named_modules()) {
        const auto* convolution = dynamic_cast<nn::Conv2dImpl*>(entry.value().get());
        if (!convolution) continue;
        const auto& weight = convolution->weight;
        // (An fp8 convolution's `weight` is empty: it has nothing to repack.)
        if (!fb::weight_numel(weight)) continue;
        if ((weight.scalar_type() == at::kHalf || weight.scalar_type() == at::kBFloat16)
            && !fb::is_contiguous(weight, at::MemoryFormat::ChannelsLast))
            pending = checked_resource_add(pending, aligned_device_tensor_bytes(fb::weight_bytes(weight)));
    }
    return pending;
}

DeviceCopy UnetModel::materialise(Gpu& g)
{
    fb::AllocOwnerScope _own(this->alloc_owner_ref());
    const torch::Device dev = g.device();
    const auto t0 = std::chrono::steady_clock::now();
    spdlog::info("[{}] loading UNet ({})", dev.str(), label_);
    // label_ DIRECTLY, not stage_model_or(label_): a LOAD_UNET row names the UNet being loaded.
    // The stage override is the job's gen model (or was, before the fix, whatever get_vae left in
    // it — job 31956731's LOAD_UNET row read "sdxl-vae-fp16-fix"). label_ carries "#bake=<sig>"
    // for a baked variant; the frame splits that into model + bake_sig.
    ComponentLoadScope load_scope(StageKind::LOAD_UNET, label_);

    if (!this->master() && !blocks_) throw std::runtime_error("UnetModel::materialise: no prepared source bound");
    const auto source = blocks_ ? SdxlHostBlockScope::current() : nullptr;
    if (blocks_ && (!source || source->manifest().identity() != blocks_->identity()))
        throw std::logic_error("UNet block source differs from its current execution attempt");
    auto model = std::make_shared<SDXLUNet>(blocks_ ? make_sdxl_unet_shape(*blocks_, dtype_, tuning_)
        : make_sdxl_unet_shape(*this->master(), dtype_, tuning_));
    const auto& st_ = tuning_;
    const int copy_lane = this->materialising_copy_lane();
    const std::string arena_tenant = component_tenant(label_, "unet")
        + (streamed_ ? ":streamed:" + this->key().hash.digest.hex() : "")
        + (copy_lane < 0 ? std::string{} : ":lane=" + std::to_string(copy_lane));
    bool promoted = master_holds_fp8(this->master());
    if (blocks_) for (const auto& block : blocks_->blocks()) for (const auto& tensor : block.tensors)
        promoted |= tensor.identity.weight_key.ends_with("weight_fp8");
    const bool expand_after_load = promoted && !fp8::has_fp8_tensorcores(dev);
    if (streamed_) {
        (*model)->stream_host = this->master();
        (*model)->stream_blocks_manifest = blocks_;
        (*model)->stream_tenant = arena_tenant;
    } else {
        const auto layout = sdxl_unet_layout(*model);
        fb::WeightTenantScope tenant(arena_tenant);
        fb::LifetimeScope lifetime(fb::Lifetime::Weights);
        auto fill = begin_weight_fill(dev, layout.hash, layout.bytes);
        const auto allocate = [&](auto tensors) {
            for (auto& tensor : tensors) {
                auto& target = tensor.value();
                if (target.defined() && fb::weight_numel(target))
                    bind_inference_tensor(target, at::empty(fb::weight_sizes(target), target.options().device(dev)));
            }
        };
        allocate((*model)->named_parameters(true));
        allocate((*model)->named_buffers(true));
        if (!blocks_) this->master()->load_into(**model, dev, dtype_);
        else {
            auto parameters = (*model)->named_parameters(true);
            auto buffers = (*model)->named_buffers(true);
            for (std::size_t index = 0; index < blocks_->blocks().size(); ++index) {
                const auto lease = source->request(index).get();
                try {
                for (const auto& tensor : blocks_->blocks()[index].tensors) {
                    const auto& key = tensor.identity.weight_key;
                    const auto* input = lease.weights->get(key);
                    const auto* output = parameters.find(key);
                    if (!output) output = buffers.find(key);
                    if (!input || !output || fb::weight_sizes(*input) != fb::weight_sizes(*output)
                        || input->scalar_type() != output->scalar_type())
                        throw std::logic_error("UNet prepared block differs during resident load: " + key);
                    PinnedStagingRing::instance().copy_h2d(output->data_ptr(), input->data_ptr(), fb::weight_bytes(*input),
                        at::cuda::getCurrentCUDAStream(dev.index()).stream(), dev.index());
                }
                at::cuda::getCurrentCUDAStream(dev.index()).synchronize();
                }
                catch (...) { source->retain_after_failed_copy(); throw; }
            }
        }
    }
    if (!streamed_) {
        // This module has not been published to residency or another lane.
        // Reuse each parameter's owned allocation instead of repacking it on
        // every UNet forward. All queued temporaries remain funded until
        // their completion fences retire, even after tensor handles go away.
        // Upload and both copies use the stage stream; allocator retirement
        // fences keep the temporary alive until its final copy completes.
        fb::LifetimeScope temporary(fb::Lifetime::Transient);
        torch::NoGradGuard no_grad;
        for (const auto& entry : (*model)->named_modules()) {
            auto* convolution = dynamic_cast<nn::Conv2dImpl*>(entry.value().get());
            if (!convolution) continue;
            auto& weight = convolution->weight;
            if (!fb::weight_numel(weight)) continue;   // (an fp8 convolution's: empty)
            if ((weight.scalar_type() != at::kHalf && weight.scalar_type() != at::kBFloat16)
                || fb::is_contiguous(weight, at::MemoryFormat::ChannelsLast)) continue;
            auto packed = weight.contiguous(at::MemoryFormat::ChannelsLast);
            auto destination = weight.as_strided(fb::weight_sizes(packed), fb::weight_strides(packed));
            destination.copy_(packed);
            bind_inference_tensor(weight, destination);
        }
    }
    if (promoted && !streamed_) {
        for_each_promotable_linear(**model, st_.fp8_protect_ffn_down,
            [&](foxburrow::nn::LinearImpl& layer) {
                layer.set_fp8_act_headroom(st_.fp8_act_headroom);
                layer.set_fp8_calib_forwards(st_.fp8_calib_forwards);
                layer.set_fp8_dynamic_act(st_.fp8_dynamic_act);
                if (expand_after_load) { fb::LifetimeScope lifetime(fb::Lifetime::Weights); layer.expand_fp8_to_dense(dtype_); }
            });
        if (expand_after_load)
            for (const auto& entry : (*model)->named_modules())
                if (auto* convolution = dynamic_cast<nn::Conv2dImpl*>(entry.value().get())) {
                    fb::LifetimeScope lifetime(fb::Lifetime::Weights);
                    convolution->expand_fp8_to_dense(dtype_);
                }
    }

    // Only this module owns these resident bytes. Device-wide allocation
    // deltas also include sibling work and pending conversion temporaries.
    const std::size_t measured = resident_module_bytes(**model, dev);

    if (dev.is_cuda() && measured > 0) {
        const double load_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        if (load_ms > 0.5) {
            const int sw = PcieTopology::instance().switch_of(dev.index());
            broker_instance().add_switch_sample(
                sw, static_cast<double>(measured) / load_ms, /*dirty=*/false);
        }
    }

    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t0).count();
    spdlog::info("[{}] loaded UNet ({}) in {} ms ({:.1f} MiB)",
                 dev.str(), label_, ms, measured / (1024.0 * 1024.0));

    DeviceCopy copy(model, measured, streamed_ ? DeviceCopy::Form::Streamed : DeviceCopy::Form::Full,
                    streamed_ ? sdxl_unet_layout(*model).bytes : measured);
    // Writer fence recorded here, BEFORE register_model (round-6 + re-audit):
    // see the block comment in ComponentModel::materialise. A throw after
    // registration would strand a live, undroppable residency row.
    publish_writer_fence(copy.mutation_mu_ptr(), g.device());
    if (g.has_residency()) {
        ComponentTenancy re;
        re.family         = "sdxl";
        re.copy_lane      = copy_lane;
        re.subkind        = "unet";
        // ONE NAME FOR ONE SET OF BYTES. Empty here would re-derive
        // "<checkpoint>.unet" and diverge from the slot again; see arena_tenant
        // above. Falls back to the derived form only if no load path ran.
        if (!arena_tenant.empty()) re.tenant = arena_tenant;
        re.label          = label_;
        re.bytes          = measured;
        // A baked variant is NOT the clean weights, so it must not share the
        // clean payload -- the eviction planner groups by payload and would
        // believe dropping one frees both. Clean keeps the raw checkpoint
        // payload so existing §7.6.2 content matching is unchanged.
        re.payload        = this->key().hash;
        re.evict_priority = evict_priority_;
        // weak_from_this(), not `this` — the pool can now reap a master, so a raw
        // capture would leave this hook calling into freed memory.
        std::weak_ptr<ModelBase> wself = this->weak_from_this();
        re.unload = [wself, idx = g.cuda_index(), copy_lane]() -> bool {
                const auto self = wself.lock();
                return !self || self->drop_copy_slot_idx(idx, copy_lane);
        };
        copy.set_token(g.register_model(std::move(re)));
    }
    return copy;
}

// See ClipStore::get_or_produce -- same move into ModelPool, same reasoning.
std::shared_ptr<UnetModel> UnetStore::get_or_produce(
    const ContentKey& key, const std::string& label, c10::ScalarType dtype,
    double evict_priority, const std::shared_ptr<const Weights>& representation, SdxlTuning tuning,
    bool streamed, std::shared_ptr<const HostBlockManifest> blocks)
{
    auto& pool = ModelCache::system().pool_for(key.type());
    auto base = pool.get_or_produce(key, [&]() -> std::shared_ptr<ModelBase> {
        return std::make_shared<UnetModel>(key, label, dtype, evict_priority, representation, tuning, streamed, blocks);
    });
    auto m = std::dynamic_pointer_cast<UnetModel>(base);
    if (!m) {
        throw std::runtime_error("unet-store: key collision on " + key.describe() +
                                 " -- a master of another component type already "
                                 "owns this key");
    }
    return m;
}

ContentKey sdxl_checkpoint_pool_key(const FileContentIdentity& source,
    c10::ScalarType dtype, bool embedded_vae, const std::string& bake_sig, bool include_unet) {
    ContentDigest digest;
    digest.field(include_unet ? "sdxl-host-representation-v3" : "sdxl-host-conditioning-v1");
    digest.field(source.sha256);
    digest.integer(static_cast<std::uint64_t>(dtype));
    digest.integer(embedded_vae ? 1 : 0);
    digest.field(bake_sig);
    ContentKey key;
    key.ref = {ModelFamily::SDXL,
        bake_sig.empty() ? ModelSubkind::Unknown : ModelSubkind::Bake,
        source.path.stem().string()};
    key.hash = payload_hash_of(digest.finish());
    return key;
}

std::shared_ptr<ModelBase> load_sdxl_checkpoint_master(
    const FileContentIdentity& identity, c10::ScalarType dtype, bool embedded_vae,
    const SdxlCheckpointLoader& loader, bool include_unet) {
    const auto& base_path = identity.path;
    const auto key = sdxl_checkpoint_pool_key(identity, dtype, embedded_vae, {}, include_unet);
    auto& pool = ModelCache::system().pool_for(key.type());

    // MISS PATH → meter it. Both the producer's multi-second disk read/bake AND a peer's
    // single-flight WAIT on that produce used to bill as the calling stage's pure compute —
    // three concurrent sdxl_text_encode rows billed 38.9-41.4 s of "compute" with every overlay 0,
    // all parked behind one cold checkpoint produce. A scope here bills that time as
    // LOAD_CHECKPOINT (real duration, model = the checkpoint stem) and out of stage compute; a
    // nested LoraBakeScope in the bake producer still splits its own rows via nested-exclusion.
    // Warm hits skip this entirely (get() below returns), so no per-job row spam. The probe races
    // a peer's insert benignly: worst case is a short LOAD_CHECKPOINT row for a near-zero wait.
    std::optional<ComponentLoadScope> miss_scope;
    if (!pool.get(key)) {
        miss_scope.emplace(StageKind::LOAD_CHECKPOINT, base_path.stem().string());
    }

    auto master = pool.get_or_prepare(
        key, [&](ModelPool::Preparation& preparation) -> std::shared_ptr<ModelBase> {
            // PROBE-TO-GATE EVICTION WINDOW: the probe above said HIT (no
            // miss_scope), but the entry was evicted before the gate and THIS
            // caller is now the producer of a full cold load — without a
            // scope it billed as stage compute with every overlay 0. Open one
            // here, covering the produce itself. Residual: a caller in the
            // same window who is NOT the producer waits on the single-flight
            // gate unmetered — rarer still (needs the eviction AND a
            // concurrent producer), and a scope cannot be opened
            // retroactively around a wait that already happened.
            std::optional<ComponentLoadScope> cold_scope;
            if (!miss_scope)
                cold_scope.emplace(StageKind::LOAD_CHECKPOINT,
                                   base_path.stem().string());
            const auto t_read0 = std::chrono::steady_clock::now();
            identity.require_current();
            auto ck = loader(preparation);
            const auto sdxl = std::dynamic_pointer_cast<const SDXLCheckpoint>(ck);
            if (!sdxl || sdxl->source_sha256 != identity.sha256 ||
                static_cast<bool>(sdxl->unet) != include_unet || !sdxl->clip_l || !sdxl->clip_g ||
                (sdxl->unet && sdxl->unet->dtype() != dtype) || sdxl->clip_l->dtype() != dtype ||
                sdxl->clip_g->dtype() != dtype ||
                static_cast<bool>(sdxl->vae) != embedded_vae || !sdxl->resolved_lora_sig.empty())
                throw std::runtime_error("checkpoint loader returned different source content: " +
                                         base_path.string());
            // Shared component hits read no tensor bytes. Only actual selected
            // reads contribute to preparation cost learning.
            if (sdxl->source_read_bytes != 0)
                note_cold_checkpoint_read(sdxl->source_read_bytes,
                    std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t_read0).count());
            return std::make_shared<SdxlCheckpointModel>(key, std::move(ck));
        });
    return master;
}

UnetStore& unet_store() {
    static UnetStore inst;
    return inst;
}

ClipStore<CLIPLEncoder>& clip_l_store() {
    static ClipStore<CLIPLEncoder> inst;
    return inst;
}
ClipStore<CLIPGEncoder>& clip_g_store() {
    static ClipStore<CLIPGEncoder> inst;
    return inst;
}

}  // namespace foxburrow
