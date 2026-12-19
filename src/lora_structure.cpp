#include "foxburrow/lora_structure.hpp"

#include "foxburrow/lora_keys.hpp"

#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace foxburrow {
namespace {

using Shape = std::vector<std::int64_t>;

// A refusal: the message is the answer's structure_error.
struct Refused : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct Tensor {
    Shape shape;
    std::string dtype;
};

std::int64_t product(Shape::const_iterator begin, Shape::const_iterator end) {
    std::int64_t n = 1;
    for (auto it = begin; it != end; ++it)
        if (__builtin_mul_overflow(n, *it, &n)) throw Refused("adapter dimensions overflow");
    return n;
}
std::int64_t product(const Shape& s) { return product(s.begin(), s.end()); }
std::int64_t checked_mul(std::int64_t a, std::int64_t b) {
    std::int64_t n = 0;
    if (__builtin_mul_overflow(a, b, &n)) throw Refused("adapter dimensions overflow");
    return n;
}

// A name as a refusal quotes it: a header's key may be megabytes long (only the request's body limit bounds it),
// and the answer goes back to the uploader.
std::string clip(std::string name) {
    constexpr std::size_t kShown = 200;
    if (name.size() > kShown) {
        // (cut before the character the first byte not shown belongs to: a continuation byte there means that
        // character began within the bytes shown)
        std::size_t end = kShown;
        while (end > 0 && (static_cast<unsigned char>(name[end]) & 0xC0) == 0x80) --end;
        name.resize(end);
        name += "...";
    }
    return name;
}

// The suffix a key names its module by: one of the adapter suffixes, or a whole ".weight" (judged per module
// below); empty for any other key.
std::string_view module_suffix(std::string_view key) {
    if (const auto suffix = lora_adapter_suffix(key); !suffix.empty()) return suffix;
    constexpr std::string_view weight = ".weight";
    if (key.size() > weight.size() && key.ends_with(weight)) return weight;
    return {};
}

class Module {
public:
    Module(std::string stem, const std::map<std::string, Tensor>& tensors, const std::set<std::string>& suffixes)
        : stem_(std::move(stem)), tensors_(tensors), suffixes_(suffixes) {}

    bool has(std::string_view suffix) const { return suffixes_.count(std::string(suffix)) > 0; }
    bool has_prefix(std::string_view prefix) const {
        for (const auto& s : suffixes_)
            if (std::string_view(s).starts_with(prefix)) return true;
        return false;
    }

    // A factor's shape: present, at most four positive dimensions, floating point (but alpha and on_input).
    const Shape& shape(std::string_view suffix) const {
        const auto it = tensors_.find(stem_ + std::string(suffix));
        if (it == tensors_.end()) throw Refused("Incomplete adapter module: " + clip(stem_ + std::string(suffix)) + ".");
        const auto& t = it->second;
        if (t.shape.size() > 4) throw Refused("Invalid adapter dimensions in " + clip(stem_) + ".");
        for (const auto d : t.shape)
            if (d <= 0) throw Refused("Invalid adapter dimensions in " + clip(stem_) + ".");
        if (suffix != ".on_input" && suffix != ".alpha" &&
            !(t.dtype == "F16" || t.dtype == "BF16" || t.dtype == "F32" || t.dtype == "F64" || t.dtype == "F8_E4M3" ||
              t.dtype == "F8_E5M2"))
            throw Refused("Adapter weights must be floating point: " + clip(stem_ + std::string(suffix)) + ".");
        return t.shape;
    }
    Shape matrix(std::string_view suffix) const {
        const auto& s = shape(suffix);
        if (s.size() != 2) throw Refused("Expected a matrix in " + clip(stem_ + std::string(suffix)) + ".");
        return s;
    }
    Shape multiply(std::string_view left, std::string_view right) const {
        const auto l = matrix(left), r = matrix(right);
        if (l[1] != r[0]) throw Refused("Incompatible adapter factor dimensions in " + clip(stem_) + ".");
        return {l[0], r[1]};
    }
    // A Tucker-decomposed convolution factor: prefix_a, prefix_b and the 4-d core.
    Shape tucker(std::string_view prefix, std::string_view core) const {
        const auto a = matrix(std::string(prefix) + "_a"), b = matrix(std::string(prefix) + "_b");
        const auto& t = shape(core);
        if (t.size() != 4 || t[0] != a[0] || t[1] != b[0])
            throw Refused("Incompatible convolution factors in " + clip(stem_) + ".");
        return {a[1], b[1], t[2], t[3]};
    }

    void check() const {
        std::optional<Shape> output;
        int types = 0;

        // Low rank, in its spellings, with an optional LoCon mid.
        static constexpr std::pair<std::string_view, std::string_view> pairs[] = {
            {".lora_down.weight", ".lora_up.weight"}, {".lora_A.weight", ".lora_B.weight"},
            {".lora_A.default.weight", ".lora_B.default.weight"},
            {".lora_linear_layer.down.weight", ".lora_linear_layer.up.weight"},
            {".lora.down.weight", ".lora.up.weight"}, {"_lora.down.weight", "_lora.up.weight"}};
        for (const auto& [down, up] : pairs) {
            if (!has(down) && !has(up)) continue;
            const auto d = shape(down), u = shape(up);
            if (d.size() < 2 || u.size() < 2) throw Refused("Invalid LoRA factor dimensions in " + clip(stem_) + ".");
            if (has(".lora_mid.weight")) {
                const auto& mid = shape(".lora_mid.weight");
                if (mid.size() != 4 || product(d.begin() + 2, d.end()) != 1 || mid[0] != d[0] || mid[1] != d[0] ||
                    product(u.begin() + 1, u.end()) != d[0])
                    throw Refused("Incompatible LoCon dimensions in " + clip(stem_) + ".");
                output = Shape{u[0], d[1], mid[2], mid[3]};
            } else {
                if (product(u.begin() + 1, u.end()) != d[0]) throw Refused("Incompatible LoRA rank in " + clip(stem_) + ".");
                Shape out{u[0]};
                out.insert(out.end(), d.begin() + 1, d.end());
                output = out;
            }
            ++types;
        }
        // LoHa (core contractions on the same a/b axes as the burrow's einsum).
        if (has_prefix(".hada_")) {
            Shape first, second;
            if (has(".hada_t1") || has(".hada_t2")) {
                const auto a1 = matrix(".hada_w1_a"), b1 = matrix(".hada_w1_b");
                const auto a2 = matrix(".hada_w2_a"), b2 = matrix(".hada_w2_b");
                const auto &t1 = shape(".hada_t1"), &t2 = shape(".hada_t2");
                if (t1.size() != 4 || t2.size() != 4 || t1[0] != a1[0] || t1[1] != b1[0] || t2[0] != a2[0] ||
                    t2[1] != b2[0])
                    throw Refused("Incompatible LoHa core dimensions in " + clip(stem_) + ".");
                first = {a1[1], b1[1], t1[2], t1[3]};
                second = {a2[1], b2[1], t2[2], t2[3]};
            } else {
                first = multiply(".hada_w1_a", ".hada_w1_b");
                second = multiply(".hada_w2_a", ".hada_w2_b");
            }
            if (first != second) throw Refused("Incompatible LoHa output dimensions in " + clip(stem_) + ".");
            output = first;
            ++types;
        }
        // LoKr.
        if (has_prefix(".lokr_")) {
            const auto w1 = has(".lokr_w1") ? matrix(".lokr_w1") : multiply(".lokr_w1_a", ".lokr_w1_b");
            const auto w2 = has(".lokr_w2")   ? shape(".lokr_w2")
                            : has(".lokr_t2") ? tucker(".lokr_w2", ".lokr_t2")
                                              : multiply(".lokr_w2_a", ".lokr_w2_b");
            if ((w2.size() != 2 && w2.size() != 4) || has(".lokr_t1"))
                throw Refused("Unsupported LoKr layout in " + clip(stem_) + ".");
            Shape out{checked_mul(w1[0], w2[0]), checked_mul(w1[1], w2[1])};
            out.insert(out.end(), w2.begin() + 2, w2.end());
            output = out;
            ++types;
        }
        // GLoRA, in its old and its modern factor layouts.
        if (has(".a1.weight") || has(".a2.weight") || has(".b1.weight") || has(".b2.weight")) {
            const auto flat = [&](std::string_view suffix) -> Shape {
                const auto& s = shape(suffix);
                if (s.size() < 2) throw Refused("Invalid GLoRA factor in " + clip(stem_) + ".");
                return {s[0], product(s.begin() + 1, s.end())};
            };
            const auto a1 = flat(".a1.weight"), a2 = flat(".a2.weight"), b1 = flat(".b1.weight"),
                       b2 = flat(".b2.weight");
            const bool old = b2[1] == b1[0] && b1[0] == a1[0] && a1[0] == a2[1] && a2[0] == a1[1] && b1[1] == a1[1];
            const bool modern =
                b2[0] == b1[1] && b1[1] == a1[1] && a1[1] == a2[0] && a1[0] == a2[1] && b2[1] % a1[0] == 0;
            if (!old && !modern) throw Refused("Incompatible GLoRA factors in " + clip(stem_) + ".");
            output = modern ? Shape{b1[0], b2[1]} : Shape{b2[0], b1[1]};
            ++types;
        }
        // OFT / BOFT.
        if (has(".oft_blocks") || has(".oft_diag")) {
            const auto& oft = shape(has(".oft_blocks") ? ".oft_blocks" : ".oft_diag");
            const auto n = oft.size();
            if ((n != 3 && n != 4) || oft[n - 1] != oft[n - 2] || (has(".oft_diag") && n != 3))
                throw Refused("Invalid OFT block dimensions in " + clip(stem_) + ".");
            const auto rows = checked_mul(oft[n - 3], oft[n - 2]);
            if (n == 4) {
                if (oft[n - 1] % 2 != 0 || oft[0] > 30) throw Refused("Invalid BOFT layout in " + clip(stem_) + ".");
                for (std::int64_t i = 0; i < oft[0]; ++i)
                    if (rows % checked_mul(std::int64_t{1} << i, oft[n - 1]) != 0)
                        throw Refused("Invalid BOFT partition in " + clip(stem_) + ".");
            }
            if (has(".rescale") && product(shape(".rescale")) != rows)
                throw Refused("Invalid OFT rescale in " + clip(stem_) + ".");
            output = Shape{rows};
            ++types;
        }
        // A full diff.
        if (has(".diff") || has(".diff_b")) {
            output = shape(has(".diff") ? ".diff" : ".diff_b");
            ++types;
        }
        // A whole weight: IA3's (with on_input) or a kohya-named module's; anything else is a model's own weight.
        if (has(".weight")) {
            if (!has(".on_input") && !std::string_view(stem_).starts_with("lora_"))
                throw Refused("Standalone model weights are not a LoRA adapter: " + clip(stem_) + ".weight.");
            output = shape(".weight");
            ++types;
        }
        // A norm.
        if (has(".w_norm") || has(".b_norm")) {
            output = shape(has(".w_norm") ? ".w_norm" : ".b_norm");
            if (has(".b_norm") && product(shape(".b_norm")) != product(*output))
                throw Refused("Invalid norm dimensions in " + clip(stem_) + ".");
            ++types;
        }
        if (types != 1 || !output) throw Refused("Unrecognized, ambiguous or incomplete adapter module: " + clip(stem_) + ".");

        for (const std::string_view scalar : {".alpha", ".on_input"})
            if (has(scalar) && product(shape(scalar)) != 1)
                throw Refused("Adapter scalar has multiple values: " + clip(stem_ + std::string(scalar)) + ".");
        for (const std::string_view magnitude : {".dora_scale", ".lora_magnitude_vector.weight", ".lora_magnitude_vector"})
            if (has(magnitude)) {
                const auto count = product(shape(magnitude));
                // (a scalar diff, weight or norm has no output dimension for a magnitude to fit: the old bot rules
                // refused it here too, by an index past the end; without a magnitude it is accepted, as there)
                if (output->empty()) throw Refused("Invalid adapter dimensions in " + clip(stem_) + ".");
                if (count != (*output)[0] && (output->size() < 2 || count != (*output)[1]))
                    throw Refused("DoRA magnitude does not fit the adapter in " + clip(stem_) + ".");
            }
        for (const auto& suffix : suffixes_) (void)shape(suffix);
    }

private:
    std::string stem_;
    const std::map<std::string, Tensor>& tensors_;
    const std::set<std::string>& suffixes_;
};

}  // namespace

std::optional<std::string> adapter_structure_error(const nlohmann::json& header) {
    try {
        std::map<std::string, Tensor> tensors;
        std::map<std::string, std::set<std::string>> modules;
        for (const auto& [key, value] : header.items()) {
            if (key == "__metadata__") continue;
            if (!value.is_object() || !value.contains("shape") || !value.contains("dtype"))
                throw Refused("Invalid tensor descriptor: " + clip(key) + ".");
            Tensor t;
            t.dtype = value.at("dtype").get<std::string>();
            for (const auto& d : value.at("shape")) t.shape.push_back(d.get<std::int64_t>());
            const auto suffix = module_suffix(key);
            if (suffix.empty()) throw Refused("Unsupported adapter tensor: " + clip(key) + ".");
            modules[key.substr(0, key.size() - suffix.size())].insert(std::string(suffix));
            tensors.emplace(key, std::move(t));
        }
        if (tensors.empty()) throw Refused("The file contains no tensors.");
        for (const auto& [stem, suffixes] : modules) Module(stem, tensors, suffixes).check();
        return std::nullopt;
    } catch (const Refused& refused) {
        return std::string(refused.what());
    } catch (const nlohmann::json::exception& e) {
        return std::string("Invalid tensor descriptor: ") + e.what();
    }
}

}  // namespace foxburrow
