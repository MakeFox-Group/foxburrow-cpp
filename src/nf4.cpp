#include "foxburrow/nf4.hpp"

#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <stdexcept>

namespace foxburrow {

// ---------------------------------------------------------------------------
// Quant-state JSON blob parser.
// ---------------------------------------------------------------------------

NF4QuantState parse_nf4_quant_state(const torch::Tensor& blob_u8) {
    if (!blob_u8.defined() || blob_u8.scalar_type() != at::kByte) {
        throw std::runtime_error("parse_nf4_quant_state: blob must be a defined uint8 tensor");
    }
    const auto* p = blob_u8.data_ptr<std::uint8_t>();
    const auto  n = static_cast<std::size_t>(blob_u8.numel());
    const std::string s(reinterpret_cast<const char*>(p), n);
    NF4QuantState out;
    try {
        const auto j = nlohmann::json::parse(s);
        if (auto it = j.find("blocksize");        it != j.end()) out.blocksize_outer  = it->get<int>();
        if (auto it = j.find("nested_blocksize"); it != j.end()) out.blocksize_nested = it->get<int>();
        if (auto it = j.find("nested_offset");    it != j.end()) out.offset           = it->get<double>();
        if (auto it = j.find("shape"); it != j.end() && it->is_array()) {
            for (const auto& d : *it) out.shape.push_back(d.get<int64_t>());
        }
        if (auto it = j.find("quant_type");
            it != j.end() && it->get<std::string>() != "nf4")
        {
            throw std::runtime_error("parse_nf4_quant_state: unsupported quant_type '" +
                                     it->get<std::string>() + "' (expected 'nf4')");
        }
    } catch (const nlohmann::json::exception& e) {
        throw std::runtime_error(std::string("parse_nf4_quant_state: JSON parse failed: ") + e.what());
    }
    return out;
}

// ---------------------------------------------------------------------------
// Dequant kernel.
//
// All work in libtorch ops (no custom CUDA — see nf4.hpp header note on
// the v1 perf trade-off). Algorithm runs entirely on `packed.device()`:
//
//   1. Reinterpret packed as a 1D uint8 byte stream of length 2N (where N
//      is the original bf16 numel). Each byte holds 2 nf4 codes, high
//      nibble first.
//   2. Build per-element NF4 code index via {byte>>4, byte&0xF} interleaved
//      → length 4N (matches the original quantized element count).
//   3. Gather the NF4 codebook (16 fp32 values) at those indices → fp32
//      values in [-1, 1].
//   4. Dequant the per-block absmax: gather the 256-entry nested_quant_map
//      at the uint8 absmax indices, multiply by the per-super-block
//      nested_absmax (broadcast via repeat_interleave), add the offset.
//   5. Multiply NF4 values by the per-block absmax (repeat_interleave to
//      element-wise alignment), reshape to target [out, in], cast bf16.
// ---------------------------------------------------------------------------

torch::Tensor dequant_nf4(
    const torch::Tensor& packed,
    const torch::Tensor& absmax_u8,
    const torch::Tensor& nested_absmax,
    const torch::Tensor& quant_map,
    const torch::Tensor& nested_quant_map,
    const NF4QuantState& state)
{
    TORCH_CHECK(packed.defined() && absmax_u8.defined() &&
                nested_absmax.defined() && quant_map.defined() &&
                nested_quant_map.defined(),
                "dequant_nf4: all inputs must be defined");
    TORCH_CHECK(state.shape.size() == 2,
                "dequant_nf4: expected 2-D target shape");
    TORCH_CHECK(quant_map.numel() == 16,
                "dequant_nf4: quant_map must have 16 entries (got ",
                quant_map.numel(), ")");
    TORCH_CHECK(nested_quant_map.numel() == 256,
                "dequant_nf4: nested_quant_map must have 256 entries (got ",
                nested_quant_map.numel(), ")");

    const int64_t N = state.shape[0] * state.shape[1];
    const int     bs = state.blocksize_outer;
    const int     bn = state.blocksize_nested;
    TORCH_CHECK(N % bs == 0,
                "dequant_nf4: target numel (", N, ") not divisible by blocksize_outer (", bs, ")");
    const int64_t n_blocks = N / bs;
    TORCH_CHECK(absmax_u8.numel() == n_blocks,
                "dequant_nf4: absmax has ", absmax_u8.numel(),
                " entries, expected ", n_blocks);
    // nested_absmax may be ceil(n_blocks / bn) — bnb pads the last super-
    // block. We use repeat_interleave + slice to handle either case.

    const auto dev = packed.device();
    auto codebook = quant_map.to(dev).to(at::kFloat).flatten();           // [16]
    auto nest_cb  = nested_quant_map.to(dev).to(at::kFloat).flatten();    // [256]
    auto abs_u8   = absmax_u8.to(dev);
    auto nest_amx = nested_absmax.to(dev).to(at::kFloat).flatten();       // [super]

    // 1. Reinterpret packed as a uint8 byte stream.
    auto packed_flat = packed.contiguous().flatten();
    int64_t byte_count = packed_flat.numel() *
                         static_cast<int64_t>(c10::elementSize(packed_flat.scalar_type()));
    TORCH_CHECK(byte_count == N / 2,
                "dequant_nf4: byte count ", byte_count, " != N/2 (", N/2, ")");
    auto bytes = packed_flat.view(at::kByte);   // [N/2] uint8

    // 2. Unpack nibbles. High nibble = first element (matches bnb).
    // Use int64 indices once (required by index_select); compute hi/lo via
    // bit ops on the int64 tensor. Two large casts are unavoidable here
    // unless we ship a fused kernel.
    auto bytes_long = bytes.to(at::kLong);
    auto hi = bytes_long.bitwise_right_shift(4).bitwise_and(0xF);
    auto lo = bytes_long.bitwise_and(0xF);
    std::vector<torch::Tensor> stack_in{hi, lo};
    auto codes = torch::stack(stack_in, /*dim=*/-1).reshape({N});

    // 3. NF4 codebook lookup.
    auto values = codebook.index_select(/*dim=*/0, codes);   // [N] fp32

    // 4. Dequant absmax — broadcast-multiply against nested_absmax via view
    // reshape (avoids materializing repeat_interleave(N) tensors). The
    // last super-block is allowed to be partial.
    auto abs_q = nest_cb.index_select(/*dim=*/0, abs_u8.to(at::kLong));  // [n_blocks]
    // Build absmax_per_block by view-multiply: shape [n_super, bn] @ [n_super, 1] = [n_super, bn]
    const int64_t n_super_full = nest_amx.numel();
    // Slice abs_q into [n_super_full × bn] aligned chunks; if abs_q doesn't
    // evenly divide (partial last super), handle the tail separately.
    torch::Tensor absmax_f32;  // [n_blocks]
    if (abs_q.numel() == n_super_full * bn) {
        auto abs_2d = abs_q.view({n_super_full, bn});
        auto nest_col = nest_amx.view({n_super_full, 1});
        absmax_f32 = (abs_2d * nest_col + static_cast<float>(state.offset)).flatten();
    } else {
        // Slow fallback: build per-block scale via repeat_interleave.
        auto super_per_block = nest_amx.repeat_interleave(bn);
        if (super_per_block.numel() > n_blocks) {
            super_per_block = super_per_block.slice(0, 0, n_blocks);
        } else if (super_per_block.numel() < n_blocks) {
            auto pad = super_per_block.index({-1}).expand({n_blocks - super_per_block.numel()});
            super_per_block = torch::cat({super_per_block, pad});
        }
        absmax_f32 = abs_q * super_per_block + static_cast<float>(state.offset);
    }

    // 5. Scale — view as [n_blocks, bs] and broadcast-multiply against
    //    [n_blocks, 1]. Avoids repeat_interleave(bs) which materializes
    //    an N-element absmax tensor.
    auto values_2d = values.view({n_blocks, bs});
    auto absmax_col = absmax_f32.view({n_blocks, 1});
    auto scaled = (values_2d * absmax_col).flatten();
    auto out = scaled.reshape({state.shape[0], state.shape[1]}).to(at::kBFloat16);
    return out;
}

// ---------------------------------------------------------------------------
// LinearNF4 module.
// ---------------------------------------------------------------------------

LinearNF4Impl::LinearNF4Impl(NF4QuantState state, int64_t bias_dim, bool cache_dequant)
    : cache_dequant_(cache_dequant), state_(std::move(state))
{
    // Register buffers so torch::nn parameter/buffer walks discover them
    // (VRAMRegistry sums bytes via the buffer iterator). In cached mode we
    // register only `weight`; in fly mode we register the packed buffers.
    if (cache_dequant_) {
        weight_ = register_buffer("weight", torch::Tensor());
    } else {
        packed_           = register_buffer("packed",           torch::Tensor());
        absmax_           = register_buffer("absmax",           torch::Tensor());
        nested_absmax_    = register_buffer("nested_absmax",    torch::Tensor());
        quant_map_        = register_buffer("quant_map",        torch::Tensor());
        nested_quant_map_ = register_buffer("nested_quant_map", torch::Tensor());
    }
    if (bias_dim > 0) {
        bias_ = register_buffer("bias", torch::Tensor());
    }
}

namespace {

// Read a top-level tensor from a SafetensorsFile, fail loudly if missing.
torch::Tensor require_tensor(SafetensorsFile& f,
                             const std::string& key,
                             torch::Device device)
{
    auto entry = f.get(key);
    if (!entry) {
        throw std::runtime_error("LinearNF4::load_from: missing key '" + key + "'");
    }
    // materialize → CPU tensor with the on-disk dtype, then ship to device.
    auto cpu = f.materialize(key);
    if (!device.is_cuda()) return cpu.contiguous();
    return cpu.to(device, /*non_blocking=*/false).contiguous();
}

}  // namespace

void LinearNF4Impl::load_from(SafetensorsFile& f,
                              const std::string& weight_key,
                              torch::Device device)
{
    // Parse the quant_state metadata blob.
    {
        auto qs_blob = require_tensor(
            f, weight_key + ".quant_state.bitsandbytes__nf4",
            torch::Device(torch::kCPU));
        auto parsed = parse_nf4_quant_state(qs_blob);
        if (!parsed.shape.empty()) state_.shape = parsed.shape;
        if (parsed.blocksize_outer  > 0)  state_.blocksize_outer  = parsed.blocksize_outer;
        if (parsed.blocksize_nested > 0)  state_.blocksize_nested = parsed.blocksize_nested;
        state_.offset = parsed.offset;
    }

    // Load packed + scales onto device.
    auto packed        = require_tensor(f, weight_key,                       device);
    auto absmax        = require_tensor(f, weight_key + ".absmax",           device);
    auto nested_absmax = require_tensor(f, weight_key + ".nested_absmax",    device);
    auto qmap          = require_tensor(f, weight_key + ".quant_map",        device);
    auto nest_qmap     = require_tensor(f, weight_key + ".nested_quant_map", device);

    // NOTE on Module buffer accounting:
    //   register_buffer() inserts an empty Tensor handle into the
    //   internal buffer dict and returns it; we assign that handle into
    //   the member and then reassign the member to the loaded tensor. The
    //   buffer-dict slot still points at the (empty) ORIGINAL handle, so
    //   torch::nn::Module::buffers() walks won't surface the real bytes.
    //   That's fine: VRAMRegistry for JoyCaption is fed by direct numel()
    //   accounting in joycaption.cpp, not the Module walk. Switching the
    //   API to set_data() would propagate via the shared TensorImpl, but
    //   only after we initialize the slot to a non-empty placeholder — not
    //   worth the complication for v1.
    if (cache_dequant_) {
        weight_ = dequant_nf4(packed, absmax, nested_absmax, qmap, nest_qmap, state_);
        // packed/absmax/etc. fall out of scope; the caching allocator
        // reclaims their CUDA storage shortly after.
    } else {
        packed_           = std::move(packed);
        absmax_           = std::move(absmax);
        nested_absmax_    = std::move(nested_absmax);
        quant_map_        = std::move(qmap);
        nested_quant_map_ = std::move(nest_qmap);
    }

    const std::string bias_key = weight_key.substr(
        0, weight_key.size() - std::string(".weight").size()) + ".bias";
    auto bias_entry = f.get(bias_key);
    if (bias_entry) {
        bias_ = require_tensor(f, bias_key, device).to(at::kBFloat16);
    }
}

torch::Tensor LinearNF4Impl::forward(const torch::Tensor& x) {
    if (cache_dequant_) {
        TORCH_CHECK(weight_.defined(),
                    "LinearNF4(cached): forward called before load_from");
        return at::linear(x, weight_, bias_.defined() ? bias_ : torch::Tensor{});
    }
    TORCH_CHECK(packed_.defined(),
                "LinearNF4(fly): forward called before load_from");

    // Fused dequant+GEMV path for the decode hot case (M small). Skips the
    // bf16 weight materialization and the kernel-launch storm of the
    // libtorch dequant ops.
    const int64_t N_out = state_.shape.size() > 0 ? state_.shape[0] : 0;
    const int64_t K_in  = state_.shape.size() > 1 ? state_.shape[1] : 0;
    if (K_in > 0 && N_out > 0 && nf4_gemv_eligible(x, K_in)) {
        return nf4_gemv_cuda(x, packed_, absmax_, nested_absmax_,
                             quant_map_, nested_quant_map_,
                             static_cast<float>(state_.offset),
                             bias_.defined() ? bias_ : torch::Tensor{},
                             N_out, K_in);
    }

    // Fallback (prefill / vision / CPU / unsupported shape): dequant +
    // standard linear.
    auto W = dequant_nf4(packed_, absmax_, nested_absmax_,
                         quant_map_, nested_quant_map_, state_);
    return at::linear(x, W, bias_.defined() ? bias_ : torch::Tensor{});
}

}  // namespace foxburrow
