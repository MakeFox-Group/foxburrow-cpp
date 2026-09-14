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

// Materialize exactly one BF16 matrix; scales and codebooks remain shared.
torch::Tensor dequant_nf4(const torch::Tensor& packed, const torch::Tensor& absmax,
    const torch::Tensor& nested_absmax, const torch::Tensor& quant_map,
    const torch::Tensor& nested_quant_map, const NF4QuantState& state) {
    TORCH_CHECK(state.shape.size() == 2 && state.shape[0] >= 0 && state.shape[1] >= 0,
                "dequant_nf4: expected nonnegative matrix shape");
    TORCH_CHECK(state.shape[1] == 0 || state.shape[0] <= INT64_MAX / state.shape[1],
                "dequant_nf4: matrix size overflow");
    const auto count = state.shape[0] * state.shape[1];
    TORCH_CHECK(state.blocksize_outer > 0 && state.blocksize_nested > 0 && count % state.blocksize_outer == 0,
                "dequant_nf4: invalid quantization block geometry");
    TORCH_CHECK(packed.is_contiguous() && packed.nbytes() == static_cast<std::size_t>(count / 2) && count % 2 == 0,
                "dequant_nf4: invalid packed matrix layout");
    for (const auto* value : {&absmax, &nested_absmax, &quant_map, &nested_quant_map})
        TORCH_CHECK(value->defined() && value->device() == packed.device() && value->is_contiguous(),
                    "dequant_nf4: all sources must be dense on the same device");
    TORCH_CHECK(absmax.scalar_type() == at::kByte && absmax.numel() == count / state.blocksize_outer &&
                nested_absmax.scalar_type() == at::kFloat && nested_absmax.numel() > 0 &&
                quant_map.scalar_type() == at::kFloat && quant_map.numel() == 16 &&
                nested_quant_map.scalar_type() == at::kFloat && nested_quant_map.numel() == 256,
                "dequant_nf4: source representation was not prepared");
    if (packed.is_cuda()) return dequant_nf4_cuda(packed, absmax, nested_absmax, quant_map, nested_quant_map, state);
    TORCH_CHECK(packed.device().is_cpu(), "dequant_nf4: unsupported device");
    auto result = torch::empty(state.shape, packed.options().dtype(at::kBFloat16));
    auto* output = result.data_ptr<c10::BFloat16>();
    const auto* codes = reinterpret_cast<const std::uint8_t*>(packed.const_data_ptr());
    const auto* scales = absmax.data_ptr<std::uint8_t>();
    const auto* nested = nested_absmax.data_ptr<float>();
    const auto* map = quant_map.data_ptr<float>();
    const auto* nested_map = nested_quant_map.data_ptr<float>();
    for (std::int64_t i = 0; i < count; ++i) {
        const auto block = i / state.blocksize_outer;
        const auto super = std::min<std::int64_t>(block / state.blocksize_nested, nested_absmax.numel() - 1);
        const float scaled = nested_map[scales[block]] * nested[super];
        const float scale = scaled + static_cast<float>(state.offset);
        const auto code = (i & 1) ? codes[i / 2] & 15 : codes[i / 2] >> 4;
        output[i] = c10::BFloat16(map[code] * scale);
    }
    return result;
}

// ---------------------------------------------------------------------------
// LinearNF4 module.
// ---------------------------------------------------------------------------

LinearNF4Impl::LinearNF4Impl(NF4QuantState state, int64_t bias_dim, bool cache_dequant)
    : cache_dequant_(cache_dequant), state_(std::move(state))
{
    (void)bias_dim;
    // Buffers are registered with their actual dtype/device on first load.
    // Undefined placeholder handles cannot be adopted into the module registry.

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
    const auto target = key.ends_with(".nested_absmax") || key.ends_with(".quant_map") || key.ends_with(".nested_quant_map")
        ? std::optional<c10::ScalarType>{at::kFloat}
        : key.ends_with(".bias") ? std::optional<c10::ScalarType>{at::kBFloat16} : std::nullopt;
    auto cpu = target ? f.materialize_ready(key, *target) : f.materialize(key);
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

    const auto adopt = [&](torch::Tensor& slot, const char* name, torch::Tensor value) {
        if (slot.defined()) {
            if (slot.scalar_type() != value.scalar_type() || slot.device() != value.device())
                throw std::logic_error("NF4 buffer representation changed on reload");
            slot.set_data(value);
        } else slot = register_buffer(name, std::move(value));
    };
    if (cache_dequant_) {
        adopt(weight_, "weight", dequant_nf4(packed, absmax, nested_absmax, qmap, nest_qmap, state_));
        // packed/absmax/etc. fall out of scope; the caching allocator
        // reclaims their CUDA storage shortly after.
    } else {
        adopt(packed_, "packed", std::move(packed));
        adopt(absmax_, "absmax", std::move(absmax));
        adopt(nested_absmax_, "nested_absmax", std::move(nested_absmax));
        adopt(quant_map_, "quant_map", std::move(qmap));
        adopt(nested_quant_map_, "nested_quant_map", std::move(nest_qmap));
    }

    const std::string bias_key = weight_key.substr(
        0, weight_key.size() - std::string(".weight").size()) + ".bias";
    auto bias_entry = f.get(bias_key);
    if (bias_entry) {
        adopt(bias_, "bias", require_tensor(f, bias_key, device).to(at::kBFloat16));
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
    if (K_in > 0 && N_out > 0 && state_.blocksize_outer == 64 && state_.blocksize_nested == 256 &&
        nf4_gemv_eligible(x, K_in)) {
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
