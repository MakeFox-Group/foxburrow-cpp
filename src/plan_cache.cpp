#include "foxburrow/plan_cache.hpp"
#include "foxburrow/failure_throw.hpp"

#include "foxburrow/cuda_allocator.hpp"
#include "foxburrow/cuda_thread.hpp"
#include "foxburrow/kernel_tuning.hpp"
#include "foxburrow/plan_offsets.hpp"
#include "foxburrow/lora.hpp"
#include "foxburrow/meta_allocation_trace.hpp"
#include "foxburrow/model_source.hpp"
#include "foxburrow/lru_map.hpp"
#include "foxburrow/measurement_table.hpp"
#include "foxburrow/plan_access.hpp"
#include "foxburrow/plan_operator.hpp"
#include "foxburrow/plan_store.hpp"
#include "foxburrow/safetensors.hpp"
#include "foxburrow/train_autograd.hpp"   // train::DeterministicScope: carried to a pool thread
#include "foxburrow/train_job.hpp"   // ahead_plan_replay: carried to a pool thread (PlanThreadContext)
#include "foxburrow/weights.hpp"
#include "foxburrow/wire_words.hpp"
#include <ATen/ThreadLocalState.h>
#include <ATen/core/Tensor.h>
#include <c10/cuda/CUDAGuard.h>

#include <ATen/Context.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <chrono>
#include <filesystem>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <exception>
#include <functional>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <system_error>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <sys/stat.h>

namespace foxburrow::plan {

// ---- PlanKey -------------------------------------------------------------------------------------------------

PlanKey::PlanKey(std::string_view family, std::string_view op, int cuda_index, std::size_t workspace_grant)
    : family_(family), op_(op), cuda_(cuda_index) {
    field("family", family);
    field("op", op);
    field("card", cuda_index >= 0 ? kernel_tuning::card_model(cuda_index) : std::string("host"));
    field("workspace", std::to_string(workspace_grant));
    const auto& context = at::globalContext();
    field("cudnn_deterministic", context.deterministicCuDNN() ? "1" : "0");
    field("cudnn_tf32", context.allowTF32CuDNN() ? "1" : "0");
    field("cublas_tf32", context.allowTF32CuBLAS() ? "1" : "0");
}

void PlanKey::field(std::string_view name, std::string_view value) {
    // name=value; with the value's length first, so no value can imitate a field boundary
    text_ += name;
    text_ += '=';
    text_ += std::to_string(value.size());
    text_ += ':';
    text_ += value;
    text_ += ';';
}

PlanKey& PlanKey::flag(std::string_view name, bool value) { field(name, value ? "1" : "0"); return *this; }
PlanKey& PlanKey::count(std::string_view name, std::int64_t value) { field(name, std::to_string(value)); return *this; }
PlanKey& PlanKey::real(std::string_view name, double value) {
    field(name, std::to_string(std::bit_cast<std::uint64_t>(value)));
    return *this;
}
PlanKey& PlanKey::choice(std::string_view name, std::string_view value) { field(name, value); return *this; }
PlanKey& PlanKey::layout(std::string_view name, std::uint64_t layout_hash) {
    field(name, std::to_string(layout_hash));
    return *this;
}
PlanKey& PlanKey::digest(std::string_view name, std::string_view digest) { field(name, digest); return *this; }

void LayoutHash::add(std::string_view name, std::span<const std::int64_t> sizes, int dtype) {
    const auto mix = [&](std::uint64_t v) { h_ = (h_ ^ v) * 0x100000001b3ULL; };
    for (const char c : name) mix(static_cast<unsigned char>(c));
    mix(0xff);
    mix(sizes.size());
    for (const auto s : sizes) mix(static_cast<std::uint64_t>(s));
    mix(static_cast<std::uint64_t>(dtype) | 0x5500);
}

void LayoutHash::add(std::string_view name, std::span<const std::int64_t> sizes, std::string_view dtype) {
    std::uint64_t d = 0xcbf29ce484222325ULL;
    for (const char c : dtype) d = (d ^ static_cast<unsigned char>(c)) * 0x100000001b3ULL;
    add(name, sizes, 0);
    add("dtype", d);
}

void LayoutHash::add(const SafetensorsFile& header) {
    auto keys = header.keys();
    std::sort(keys.begin(), keys.end());
    add("tensors", keys.size());
    for (const auto& k : keys) {
        const auto e = header.get(k);
        if (e) add(k, std::span<const std::int64_t>(e->shape), e->dtype);
    }
}

void LayoutHash::add(const Weights& weights) {
    auto keys = weights.keys();
    std::sort(keys.begin(), keys.end());
    add("tensors", keys.size());
    for (const auto& k : keys) {
        const auto* t = weights.get(k);
        if (!t || !t->defined()) continue;
        const auto sizes = t->sizes();
        add(k, std::span<const std::int64_t>(sizes.data(), sizes.size()), static_cast<int>(t->scalar_type()));
    }
}

PlanSize PlanRequest::size(std::string_view name, std::int64_t value, std::int64_t modulus) {
    if (value < 0) throw std::logic_error("plan: size " + std::string(name) + " is negative");
    if (value <= 1) {
        key.count(name, value);
        return PlanSize{-1, value};
    }
    const auto m = std::max<std::int64_t>(1, modulus);
    key.choice(name, "symbol");
    // (a variant serves one residue: keyed, sizes of another residue are another key, never a ninth variant)
    if (m > 1) key.count(std::string(name) + ".residue", value % m);
    symbols.push_back(SymbolInfo{std::string(name), 2, INT64_C(1) << 40, m, value % m});
    bindings.push_back(value);
    return PlanSize{static_cast<std::int32_t>(symbols.size() - 1), value};
}

void PlanRequest::key_layout(std::string_view name, const at::Tensor& tensor) {
    const std::string n(name);
    key.flag(n + ".defined", tensor.defined());
    if (!tensor.defined()) return;
    key.count(n + ".dtype", static_cast<std::int64_t>(tensor.scalar_type()));
    key.count(n + ".rank", tensor.dim());
    // (how its strides follow from its sizes: fb::meta_input rebuilds the same layout from the same rule)
    const auto layout = fb::input_layout(tensor);
    key.flag(n + ".contiguous", layout.contiguous);
    if (layout.contiguous) return;
    for (std::size_t k = 0; k < layout.chain.size(); ++k) key.count(n + ".chain." + std::to_string(k), layout.chain[k]);
    for (std::size_t d = 0; d < layout.strides.size(); ++d)
        key.count(n + ".stride." + std::to_string(d) + ".how", static_cast<std::int64_t>(layout.strides[d].how))
           .count(n + ".stride." + std::to_string(d), layout.strides[d].value)
           .count(n + ".stride." + std::to_string(d) + ".of", layout.strides[d].of);
}

std::vector<PlanSize> PlanRequest::tensor(std::string_view name, const at::Tensor& tensor,
                                          std::initializer_list<std::int64_t> key_dims) {
    std::vector<PlanSize> out;
    const std::string n(name);
    key_layout(name, tensor);
    if (!tensor.defined()) return out;
    for (std::int64_t d = 0; d < tensor.dim(); ++d) {
        const auto dim_name = n + "." + std::to_string(d);
        if (std::find(key_dims.begin(), key_dims.end(), d) != key_dims.end()) {
            key.count(dim_name, tensor.size(d));
            out.push_back(PlanSize{-1, tensor.size(d)});
        } else {
            out.push_back(size(dim_name, tensor.size(d)));
            // (an empty input reads none of its sizes: its every allocation is 0 bytes)
            if (out.back().symbol >= 0 && tensor.numel() > 0)
                input_symbols.push_back(static_cast<std::uint32_t>(out.back().symbol));
        }
    }
    return out;
}

std::vector<Dim> dims_of(const std::vector<PlanSize>& sizes, std::span<const Dim> symbols) {
    std::vector<Dim> out;
    out.reserve(sizes.size());
    for (const auto& s : sizes) out.push_back(s.in(symbols));
    return out;
}

std::uint64_t memo_layout(const std::shared_ptr<const void>& owner, std::string_view what,
                          const std::function<std::uint64_t()>& compute) {
    if (!owner) return compute();
    struct Entry { std::weak_ptr<const void> owner; std::uint64_t value = 0; };
    static std::mutex mu;
    static std::unordered_map<std::string, Entry> entries;
    auto key = std::to_string(reinterpret_cast<std::uintptr_t>(owner.get())) + ":" + std::string(what);
    {
        std::lock_guard lock(mu);
        if (const auto it = entries.find(key); it != entries.end() && it->second.owner.lock() == owner)
            return it->second.value;
    }
    const auto value = compute();   // (outside the lock: a module build; two racing callers agree)
    std::lock_guard lock(mu);
    if (entries.size() >= 1024)
        std::erase_if(entries, [](const auto& e) { return e.second.owner.expired(); });
    entries.insert_or_assign(std::move(key), Entry{owner, value});
    return value;
}

std::uint64_t layout_of(const std::shared_ptr<const SafetensorsFile>& header) {
    return memo_layout(header, "header", [&] {
        LayoutHash h;
        if (header) h.add(*header);
        return h.value();
    });
}

std::uint64_t layout_of(const std::shared_ptr<const PreparedLoraFactors>& factors) {
    if (!factors) return LayoutHash{}.value();
    return memo_layout(factors, "lora_factors", [&] {
        LayoutHash h;
        for (const auto& record : factors->records) {
            h.add(record.module_name + ".kind", static_cast<std::uint64_t>(record.kind));
            // (a scale of one is skipped by the forwards; any other multiplies D or the bias delta into a
            // temporary: its presence, never its value)
            h.add(record.module_name + ".scaled", record.scale != 1.0f ? 1 : 0);
            const auto offset = static_cast<std::uint64_t>(static_cast<std::uint32_t>(record.row_offset));
            h.add(record.module_name + ".rows", (offset << 32) | static_cast<std::uint32_t>(record.row_size));
            for (const auto& [part, tensor] : {std::pair{".A", &record.A}, std::pair{".B", &record.B},
                                               std::pair{".D", &record.D}, std::pair{".bias", &record.bias_delta}}) {
                if (!tensor->defined()) { h.add(record.module_name + part + ".none", 0); continue; }
                const auto sizes = fb::weight_sizes(*tensor);
                h.add(record.module_name + part, sizes, static_cast<int>(tensor->scalar_type()));
            }
        }
        h.add("device_bytes", static_cast<std::uint64_t>(factors->device_bytes));
        return h.value();
    });
}

void key_source(PlanKey& key, std::string_view name, const ModelSource& source) {
    key.layout(name, source ? layout_of(source.header_handle()) : LayoutHash{}.value());
}

void key_file(PlanKey& key, std::string_view name, const std::filesystem::path& path) {
    // (a file's version: its device and inode, size, and modification and change times -- a replacement that
    // keeps the size and the modification time, cp -p or rsync -t, still changes the inode or the change time)
    struct Stamp {
        std::uint64_t device = 0, inode = 0, size = 0;
        std::int64_t modified_s = 0, modified_ns = 0, changed_s = 0, changed_ns = 0;
        bool operator==(const Stamp&) const = default;
    };
    struct Entry { Stamp stamp; std::uint64_t value = 0; };
    static std::mutex mu;
    static std::unordered_map<std::string, Entry> entries;
    const auto text = path.string();
    struct stat st {};
    if (::stat(text.c_str(), &st) != 0)
        throw std::runtime_error("plan: weights file " + text + " cannot be read: " +
                                 std::error_code(errno, std::generic_category()).message());
    const Stamp stamp{static_cast<std::uint64_t>(st.st_dev), static_cast<std::uint64_t>(st.st_ino),
                      static_cast<std::uint64_t>(st.st_size), st.st_mtim.tv_sec, st.st_mtim.tv_nsec,
                      st.st_ctim.tv_sec, st.st_ctim.tv_nsec};
    {
        std::lock_guard lock(mu);
        if (const auto it = entries.find(text); it != entries.end() && it->second.stamp == stamp) {
            key.layout(name, it->second.value);
            return;
        }
    }
    LayoutHash h;
    h.add(*SafetensorsFile::open_header(path));   // (outside the lock: two racing callers agree)
    std::lock_guard lock(mu);
    entries.insert_or_assign(text, Entry{stamp, h.value()});
    key.layout(name, h.value());
}

void key_loras(PlanKey& key, const std::vector<std::pair<std::shared_ptr<const Weights>, float>>& loras) {
    key.count("loras", static_cast<std::int64_t>(loras.size()));
    for (std::size_t i = 0; i < loras.size(); ++i) {
        key.layout("lora." + std::to_string(i), layout_of(loras[i].first));
        key.flag("lora." + std::to_string(i) + ".zero", loras[i].second == 0.0f);
    }
}

void key_content(PlanKey& key, std::string_view name, const ModelSource& source) {
    key_source(key, name, source);
    key.digest(std::string(name) + ".content", source ? source.content_tag() : std::string());
}

std::vector<PlanDraft> drafts_of(std::vector<StageResourcePlan> plans) {
    std::vector<PlanDraft> drafts(plans.size());
    for (std::size_t i = 0; i < plans.size(); ++i) drafts[i].plan = std::move(plans[i]);
    return drafts;
}

std::uint64_t layout_of(const std::shared_ptr<const Weights>& weights) {
    // (host weights change while built -- inserted, renamed, retyped: their revision is in the memo's key, so a
    // hash made before the last change is never reused after it)
    const auto what = "weights:" + std::to_string(weights ? weights->revision() : 0);
    return memo_layout(weights, what, [&] {
        LayoutHash h;
        if (weights) h.add(*weights);
        return h.value();
    });
}

void LayoutHash::add(std::string_view name, std::uint64_t value) {
    const auto mix = [&](std::uint64_t v) { h_ = (h_ ^ v) * 0x100000001b3ULL; };
    for (const char c : name) mix(static_cast<unsigned char>(c));
    mix(0xfe);
    mix(value);
}

// ---- R4 ---------------------------------------------------------------------------------------------------------

// A text cut at a UTF-8 character boundary to at most `limit` bytes.
static std::string utf8_prefix(std::string text, std::size_t limit) {
    if (text.size() <= limit) return text;
    std::size_t cut = limit;
    while (cut > 0 && (static_cast<unsigned char>(text[cut]) & 0xC0) == 0x80) --cut;
    text.resize(cut);
    return text;
}
// The same, then "..." marking a cut (so at most limit + 3 bytes).
static std::string bounded_text(std::string text, std::size_t limit) {
    const bool cut = text.size() > limit;
    return utf8_prefix(std::move(text), limit) + (cut ? "..." : "");
}

std::string compare_plans(const std::vector<StageResourcePlan>& templated, const std::vector<StageResourcePlan>& traced,
                          std::size_t templated_nonzero, std::size_t traced_nonzero, const PlanComparison& how) {
    const std::string A = std::string(" ") + how.first + " ", B = std::string(", ") + how.second + " ";
    if (templated.size() != traced.size())
        return "alternatives:" + A + std::to_string(templated.size()) + B + std::to_string(traced.size());
    if (templated_nonzero != traced_nonzero)
        return "nonzero allocations:" + A + std::to_string(templated_nonzero) + B + std::to_string(traced_nonzero);
    for (std::size_t i = 0; i < traced.size(); ++i) {
        const auto& a = templated[i];
        const auto& b = traced[i];
        const auto where = "alternative " + std::to_string(i) + " (" + b.representation + "): ";
        if (a.representation != b.representation) return where + "representation " + a.representation + " / " + b.representation;
        for (std::uint8_t f = 0; f < static_cast<std::uint8_t>(PlanField::count_); ++f) {
            const auto field = static_cast<PlanField>(f);
            const auto x = get_plan_field(a, field), y = get_plan_field(b, field);
            if (plan_field_is_bytes(field)) {
                if (x < y || static_cast<std::uint64_t>(x - y) > how.over_bytes)
                    return where + plan_field_name(field) + A + std::to_string(x) + B + std::to_string(y);
            } else if (x != y) {
                return where + plan_field_name(field) + A + std::to_string(x) + B + std::to_string(y);
            }
        }
        if (a.operator_invocations != b.operator_invocations)
            return where + "operator_invocations" + A + std::to_string(a.operator_invocations) + B +
                   std::to_string(b.operator_invocations);
        // (a work figure that is not finite differs from everything but itself: work_differs; named as such)
        const auto finite = [](double x, double y) {
            return std::isfinite(x) && std::isfinite(y) ? std::string() : std::string(" (not finite)");
        };
        if (work_differs(a.compute_operations, b.compute_operations))
            return where + "compute_operations" + A + std::to_string(a.compute_operations) + B +
                   std::to_string(b.compute_operations) + finite(a.compute_operations, b.compute_operations);
        if (a.once_operator_invocations != b.once_operator_invocations)
            return where + "once_operator_invocations" + A + std::to_string(a.once_operator_invocations) + B +
                   std::to_string(b.once_operator_invocations);
        if (work_differs(a.once_compute_operations, b.once_compute_operations))
            return where + "once_compute_operations" + A + std::to_string(a.once_compute_operations) + B +
                   std::to_string(b.once_compute_operations) +
                   finite(a.once_compute_operations, b.once_compute_operations);
        if (a.convolution_plans.size() != b.convolution_plans.size() || a.attention_plans.size() != b.attention_plans.size() ||
            a.sage_plans.size() != b.sage_plans.size() || a.nvfp4_plans.size() != b.nvfp4_plans.size())
            return where + "library operator counts differ";
        if (a.workspace_prewarm.size() != b.workspace_prewarm.size()) return where + "workspace_prewarm differs";
        // (the planned outputs: exact, each a layout its consumer's plan is keyed on)
        if (a.outputs != b.outputs) {
            const auto text = [](const std::vector<PlannedOutput>& outputs) {
                const auto list = [](const std::vector<std::int64_t>& numbers) {
                    std::string l;
                    for (const auto n : numbers) l += (l.empty() ? "" : ",") + std::to_string(n);
                    return l;
                };
                std::string s;
                for (const auto& o : outputs)
                    s += fmt::format("{}slot {} dtype {} sizes [{}] strides [{}] offset {} bytes {}", s.empty() ? "" : "; ",
                                     o.slot, o.dtype, list(o.sizes), list(o.strides), o.storage_offset,
                                     o.storage_bytes);
                return s.empty() ? std::string("none") : s;
            };
            return where + "planned outputs" + A + text(a.outputs) + B + text(b.outputs);
        }
        if (a.streamed != b.streamed || a.stream_when_best != b.stream_when_best || a.complete != b.complete)
            return where + "streamed/complete flags differ";
    }
    return {};
}

// ---- the cache ------------------------------------------------------------------------------------------------

namespace {

std::int64_t legal_values(const SymbolInfo& s) {
    const auto m = std::max<std::int64_t>(1, s.modulus);
    const auto r = floor_mod(s.residue, m);
    auto first = s.lo + floor_mod(r - s.lo, m);
    if (first > s.hi) return 0;
    return (s.hi - first) / m + 1;
}

struct VariantState {
    std::shared_ptr<const PlanVariant> variant;
    std::vector<std::uint8_t> division_seen;   // per division node: bit c set when its class c (Signature) was verified
    std::vector<std::uint16_t> class_seen;     // bit c: count class c seen (classes 0-10: count_class; 11: kClassNotReached)
    std::vector<std::set<std::int64_t>> verified;
    // Why the variant was made: what the variants before it refused the job with ("first" for a key's first).
    // The discard at the variant limit lists these, so it says what the key split on (E20: the limit's old
    // message guessed "a size is pinned", and the evidence said pass counts and alignment pads).
    std::string created_by;
    // per symbol: an evaluation of the variant reads it (PlanVariant::read_symbols(true)); shared, as the variants
    // are copied out of the entry on every evaluation
    std::shared_ptr<const std::vector<bool>> read;
    store::VariantProof proof = {};   // (9f (B): its regions' runs, kept with it -- note_variant_run)
};
constexpr std::size_t kCreatedByLimit = 240;
VariantState variant_state(std::shared_ptr<const PlanVariant> variant, std::string created_by,
                           std::vector<std::uint8_t> division_seen = {},
                           std::vector<std::uint16_t> class_seen = {}, std::vector<std::set<std::int64_t>> verified = {}) {
    auto read = std::make_shared<const std::vector<bool>>(variant->read_symbols(true));
    created_by = utf8_prefix(std::move(created_by), kCreatedByLimit);   // (a key's detail may hold any character)
    return VariantState{std::move(variant), std::move(division_seen), std::move(class_seen), std::move(verified),
                        std::move(created_by), std::move(read)};
}

struct TemplateEntry {
    std::pair<std::string, std::string> op;   // (family, op): GET /plan counts keys and variants per op
    std::mutex mu;
    std::vector<VariantState> variants;
    bool exact_only = false;
    std::string reason;
    std::uint64_t generation = 1;
    std::uint64_t uses = 0, next_check = kCheckInterval;
    bool checking = false;
    bool loaded = false;
};

}  // namespace

// R3's symbol rule, one for every symbol, read or not (§4 R3, E19): a value verified itself, or any value inside
// the verified range once kR3Values distinct values are verified (fewer when the symbol has fewer legal values).
// A template's formulas are derived from the trace, not fitted to it, so more points prove nothing more about a
// formula; what verification exists to catch is a size the trace did not record (a number frozen at the traced
// value: E9, E10, E18), and a frozen number disagrees with the trace at any second value. The range is kept: a
// read the expressions missed is not trusted to extrapolate past every verified value (plan_rules_check safety
// (d)). Prod's own values make the count a requirement that is met: steps are 20, 30, sometimes 40 and 50, or
// fixed by the model (owner 12-18: "If you're waiting for more, they will not come"), so a key's verification
// ends within its first few jobs of a build. The periodic check stays (kCheckInterval).
std::int64_t r3_values_needed(const SymbolInfo& symbol) { return std::min<std::int64_t>(kR3Values, legal_values(symbol)); }
R3Gap r3_symbol_missing(const std::set<std::int64_t>& seen, std::int64_t binding, const SymbolInfo& symbol,
                        bool read) {
    if (seen.contains(binding)) return {};
    const std::string name = "symbol " + symbol.name + (read ? "" : " (unread)");
    const auto need = r3_values_needed(symbol);
    // (the range first, as before E19, so GET /plan's reason kinds keep their meaning; an empty set has no range)
    if (!seen.empty() && (binding < *seen.begin() || binding > *seen.rbegin()))
        return {TraceReason::R3SymbolRange, name + " outside its verified range"};
    if (seen.empty() || static_cast<std::int64_t>(seen.size()) < need)
        return {TraceReason::R3SymbolValues, name + " verified at " + std::to_string(seen.size()) + " of " +
                                                 std::to_string(std::max<std::int64_t>(need, 1)) + " values"};
    return {};
}

namespace {

// What the R3 state says about one evaluation: whether it may skip the full trace.
R3Gap r3_missing(const VariantState& s, const Signature& sig, std::span<const std::int64_t> bindings,
                 const ExprPool& pool) {
    for (std::size_t d = 0; d < sig.division_class.size(); ++d)
        if (!(s.division_seen.at(d) & (1u << sig.division_class[d])))
            return {TraceReason::R3DivisionEntry, "division entry " + std::to_string(d)};
    for (std::size_t l = 0; l < sig.count_class.size(); ++l)
        if (!(s.class_seen.at(l) & (1u << sig.count_class[l])))
            return {TraceReason::R3LoopCountClass,
                    "loop count class " + std::to_string(sig.count_class[l]) + " of loop " + std::to_string(l)};
    const auto& symbols = pool.symbols();
    // (a value verified itself: S3's key constant, a size always the same, included; whether the variant reads the
    //  symbol only names it in the reason, and decides the memo key's star, templated_memo_key)
    for (std::size_t k = 0; k < bindings.size(); ++k)
        if (auto why = r3_symbol_missing(s.verified.at(k), bindings[k], symbols[k], s.read->at(k)); !why.empty())
            return why;
    return {};
}

void r3_pass(VariantState& s, const Signature& sig, std::span<const std::int64_t> bindings) {
    s.division_seen.resize(sig.division_class.size(), 0);
    s.class_seen.resize(sig.count_class.size(), 0);
    s.verified.resize(bindings.size());
    for (std::size_t d = 0; d < sig.division_class.size(); ++d)
        s.division_seen[d] |= static_cast<std::uint8_t>(1u << sig.division_class[d]);
    for (std::size_t l = 0; l < sig.count_class.size(); ++l)
        s.class_seen[l] |= static_cast<std::uint16_t>(1u << sig.count_class[l]);
    for (std::size_t k = 0; k < bindings.size(); ++k) s.verified[k].insert(bindings[k]);
}

// E38: whether R3's gap `gap` in `s` may be left to the stage's own run (plan_stage), and so is no trace a coverage
// probe should build (would_trace): a symbol's range, a division entry or a loop count class -- what the run checks
// -- on a variant whose runs prove its plans (kRunVerifyRuns clean region runs, the rule of three; none defective,
// never revoked, no run miss) and whose VALUES rule is met for every symbol (r3_values_needed values verified each:
// the second value is what proves a size not frozen at its traced value, R3's own purpose, and only a trace that
// agreed may give it).
constexpr std::uint64_t kRunVerifyRuns = 3;
bool run_verifiable(const VariantState& s, const R3Gap& gap) {
    if (gap.empty() || (*gap.kind != TraceReason::R3SymbolRange && *gap.kind != TraceReason::R3DivisionEntry &&
                        *gap.kind != TraceReason::R3LoopCountClass))
        return false;
    // (and no run-only peak in its clean runs, residual_max 0: the run's verdict counts any as a departure)
    const auto& proof = s.proof;
    if (proof.runs < kRunVerifyRuns || proof.defective != 0 || proof.revoked || proof.run_misses != 0 ||
        proof.residual_max != 0)
        return false;
    const auto& symbols = s.variant->pool().symbols();
    if (s.verified.size() != symbols.size()) return false;
    for (std::size_t k = 0; k < symbols.size(); ++k)
        if (static_cast<std::int64_t>(s.verified[k].size()) < r3_values_needed(symbols[k])) return false;
    return true;
}

// The entry's state of `variant`: by address, or -- the entry forgotten and made again from the store meanwhile --
// by its body's name. Null when the entry no longer holds it (discarded). With the entry's lock held.
VariantState* state_of(TemplateEntry& entry, const std::shared_ptr<const PlanVariant>& variant) {
    const auto* digest = variant->stored_digest();
    for (auto& state : entry.variants) {
        const auto* name = state.variant->stored_digest();
        if (state.variant == variant || (digest && name && *name == *digest)) return &state;
    }
    return nullptr;
}

// E38: a remembered answer that left R3's gap to its run, whose variant has since had a run miss (or is gone): not
// served again -- the job evaluates afresh, and its gap is traced. Takes the entry's lock (call without it). Plans
// already handed out -- a PlanBook's, a job's own -- keep their run_verify: their runs still settle, and a miss only
// ends the variant's E38 answers.
bool run_verify_withdrawn(TemplateEntry& entry, const std::vector<StageResourcePlan>& plans) {
    if (plans.size() != 1 || !plans[0].offsets || !plans[0].offsets->run_verify) return false;
    const auto variant = plans[0].offsets->variant.lock();
    if (!variant) return true;
    std::lock_guard lock(entry.mu);
    const auto* state = state_of(entry, variant);
    return !state || state->proof.run_misses != 0;
}

// A reason as the [plan] line says it (one quoted field): quotes become apostrophes and control characters spaces,
// the length bounded at a UTF-8 character boundary.
std::string said_reason(std::string text) {
    for (auto& c : text) {
        const auto u = static_cast<unsigned char>(c);
        if (c == '"') c = '\'';
        else if (u < 0x20 || u == 0x7f) c = ' ';
    }
    return bounded_text(std::move(text), 400);
}

// The words GET /plan counts full traces under (TraceReason, plan_cache.hpp): each reason's kind, never its
// text, which names a symbol or an index and is only logged. The words are the ones the counts have always had.
constexpr std::array<WireWord<TraceReason>, 14> kTraceReasonWords{{
    {TraceReason::NoVariantYet, "no variant yet"},
    {TraceReason::NoVariantApplies, "no variant applies"},
    {TraceReason::VariantReplaced, "variant replaced"},
    {TraceReason::R3Unreadable, "R3 coverage could not be read"},
    {TraceReason::R3DivisionEntry, "R3: a division entry"},
    {TraceReason::R3LoopCountClass, "R3: a loop count class"},
    {TraceReason::R3SymbolRange, "R3: a symbol's range"},
    {TraceReason::R3SymbolValues, "R3: a symbol's values"},
    {TraceReason::SettleCheck, "settle check"},
    {TraceReason::SettleCheckCouldNotReplay, "settle check could not replay"},
    {TraceReason::PeriodicCheck, "periodic check"},
    {TraceReason::ExactUnshared, "exact: an unshared key"},
    {TraceReason::ExactNewBinding, "exact: a new binding"},
    {TraceReason::ExactPeriodicCheck, "exact: periodic check"},
}};
static_assert(words_in_enum_order(kTraceReasonWords, TraceReason::ExactPeriodicCheck));

// Why a template is discarded and its key served by exact traces (plan DESIGN 9.2 E8): set where the reason is
// made, its word what GET /plan's `discards` counts (an exact-by-design path is not a fault: logged at info,
// not counted), its detail only in the log and the persisted entry.
enum class DiscardReason {
    SettleCheck, PeriodicCheck, Verification, NoTemplate, ExactByDesign, SelfCheck, VariantLimit,
};
constexpr std::array<WireWord<DiscardReason>, 7> kDiscardReasonWords{{
    {DiscardReason::SettleCheck, "settle check"},
    {DiscardReason::PeriodicCheck, "periodic check"},
    {DiscardReason::Verification, "verification"},
    {DiscardReason::NoTemplate, "no template"},
    {DiscardReason::ExactByDesign, "exact by design"},
    {DiscardReason::SelfCheck, "self-check"},
    {DiscardReason::VariantLimit, "variant limit"},
}};
static_assert(words_in_enum_order(kDiscardReasonWords, DiscardReason::VariantLimit));

struct Traced {
    std::vector<StageResourcePlan> plans;
    std::size_t nonzero = 0;
    std::shared_ptr<PlanVariant> variant;   // null when the trace could not be compiled
    std::string reason;                      // why not
    bool by_design = false;                  // not compiled because the path is planned exact on purpose
    int cuda = -1;                           // the card it was traced for: its plans' operators are that device's
};

enum class MemoKind { Templated, Exact, Stage };

// (E39: a templated memo's copy of an answer's plans, named by that answer's outcome word: a later hit says
//  "memo<word", plan_stage; a templated memo stored without its word says "memo<unnamed", a defect to name)
std::vector<StageResourcePlan> answered_as(std::vector<StageResourcePlan> plans, std::string_view word) {
    for (auto& plan : plans) plan.answer = word;
    return plans;
}

struct Memo {
    std::uint64_t generation = 0;        // 0: the exact tier's
    std::vector<StageResourcePlan> plans;
    std::size_t nonzero = 0;             // the answer's nonzero allocations (R4 compares them)
    bool traced = false;                 // a full trace's answer (exact whatever the generation)
    // The exact tier's shape-equivalence check (its key claims every job of it shares the plan): on a plan
    // worker at its second reuse (the first is often a waiter on the build itself; the 64th for a build of a
    // second or more), then every 64th use. Every use counts, on any thread.
    std::uint64_t uses = 0, next_check = 2;
    bool checking = false;
};

class Cache {
public:
    static Cache& instance() {
        static Cache cache;
        return cache;
    }

    // (bounded: a key forgotten here is read again from the disk store the next time it is asked for, with
    // its variants and verification state. One key never has two live entries: while a caller still holds a
    // forgotten entry, that entry is the one handed out again, so no two copies diverge and persist over
    // each other)
    std::shared_ptr<TemplateEntry> entry(const std::string& key, const PlanKey& plan_key) {
        std::lock_guard lock(mu_);
        if (auto* e = templates_.find(key)) return *e;
        std::shared_ptr<TemplateEntry> e;
        if (const auto it = held_.find(key); it != held_.end()) e = it->second.lock();
        if (!e) {
            e = std::make_shared<TemplateEntry>();
            e->op = {plan_key.family(), plan_key.op()};
        }
        held_[key] = e;
        if (held_.size() > 2 * kTemplateEntries) {
            for (auto it = held_.begin(); it != held_.end();) {
                if (it->second.expired()) it = held_.erase(it);
                else ++it;
            }
        }
        return templates_.put(key, std::move(e));
    }

    // Which memo holds a request's answers (MemoKind): a request that is never templated keeps them apart from
    // the templated tier's, and a per-stage request's (PlanRequest::per_stage) are apart from both, so keys that
    // are unique per job or per stage never evict another family's memo.
    LruMap<std::string, Memo>& memo_of(MemoKind kind) {
        return kind == MemoKind::Templated ? memo_ : kind == MemoKind::Exact ? untemplated_memo_ : stage_memo_;
    }
    std::optional<Memo> memo(const std::string& key, MemoKind kind = MemoKind::Templated) {
        std::lock_guard lock(mu_);
        const auto* hit = memo_of(kind).find(key);
        if (!hit) return std::nullopt;
        ++stats_.memo_hits;
        return *hit;
    }
    // Whether the memo holds `key` at `generation` (any generation when none is given): no hit counted, no copy.
    bool remembers(const std::string& key, MemoKind kind, std::optional<std::uint64_t> generation) {
        std::lock_guard lock(mu_);
        const auto* hit = memo_of(kind).find(key);
        return hit && (!generation || hit->generation == *generation);
    }

    void remember(const std::string& key, Memo memo, MemoKind kind = MemoKind::Templated) {
        std::lock_guard lock(mu_);
        if (unshared_.count(key)) return;   // (a build that finished after its key was unshared)
        memo_of(kind).put(key, std::move(memo));
    }

    // An exact-tier reuse, counted: whether its check is due now and `may_check` (then it is this caller's until
    // exact_check_end).
    bool exact_check_due(const std::string& key, MemoKind kind, bool may_check) {
        std::lock_guard lock(mu_);
        auto* m = memo_of(kind).find(key);
        if (!m || ++m->uses < m->next_check || m->checking || !may_check) return false;
        m->checking = true;
        return true;
    }
    void exact_check_end(const std::string& key, MemoKind kind) {
        std::lock_guard lock(mu_);
        if (auto* m = memo_of(kind).find(key)) {
            m->checking = false;
            m->next_check = m->uses + kCheckInterval;
        }
    }
    // A key whose plan differed from a fresh trace: never shared again (every job traces its own).
    void unshare(const std::string& key, MemoKind kind) {
        std::lock_guard lock(mu_);
        memo_of(kind).erase(key);
        unshared_.insert(key);
    }
    bool unshared(const std::string& key) {
        std::lock_guard lock(mu_);
        return unshared_.count(key) > 0;
    }

    // One build per key at a time: a caller asking for what another is building waits for it.
    template <class T>
    // `built` (if given): whether this caller ran `build` itself (else it waited for another's, whose throw is
    // then rethrown here too, but for the two errors that are the leader's own state: see below).
    T once(std::unordered_map<std::string, std::shared_future<std::shared_ptr<const T>>>& flights,
           const std::string& key, const std::function<T()>& build, bool* built = nullptr) {
        for (;;) {
            std::shared_ptr<std::promise<std::shared_ptr<const T>>> producer;
            std::shared_future<std::shared_ptr<const T>> future;
            {
                std::lock_guard lock(mu_);
                if (const auto it = flights.find(key); it != flights.end()) future = it->second;
                else {
                    producer = std::make_shared<std::promise<std::shared_ptr<const T>>>();
                    future = producer->get_future().share();
                    flights.emplace(key, future);
                }
            }
            if (built) *built = producer != nullptr;
            if (producer) {
                try {
                    producer->set_value(std::make_shared<const T>(build()));
                } catch (...) {
                    // (the flight is gone before its waiters hear of the failure: one that asks again never
                    //  finds the ended flight and turns on the cache's lock until this thread takes it)
                    const auto error = std::current_exception();
                    try {
                        std::lock_guard lock(mu_);
                        flights.erase(key);
                    } catch (...) {
                    }
                    producer->set_exception(error);
                    return *future.get();
                }
                std::lock_guard lock(mu_);
                flights.erase(key);
                return *future.get();
            }
            // "Not prepared yet" and "may not allocate" are the asking stage's own state (its weights, its
            // being planned ahead), never a waiter's: a waiter asks again, leading the flight now (its own
            // answer or its own error) or waiting for another's. Each turn ends a flight: no waiter turns
            // more often than there are askers.
            try {
                return *future.get();
            } catch (const PlannedBeforePreparation&) {
            } catch (const AheadAllocationRefused&) {
            }
        }
    }

    std::unordered_map<std::string, std::shared_future<std::shared_ptr<const Traced>>> trace_flights;
    std::unordered_map<std::string, std::shared_future<std::shared_ptr<const std::vector<StageResourcePlan>>>> exact_flights;
    PlanCacheStats stats_;
    std::mutex mu_;

    // Template answers' times, per (family, op): under mu_.
    struct EvaluationHistogram {
        static constexpr double kFirstMs = 0.01, kRatio = 1.25;
        std::array<std::uint64_t, 96> buckets{};
        std::uint64_t count = 0;
        double max_ms = 0;
        void add(double ms) {
            const auto i = !(ms > kFirstMs) ? 0.0 : std::ceil(std::log(ms / kFirstMs) / std::log(kRatio));
            ++buckets[static_cast<std::size_t>(std::min(i, static_cast<double>(buckets.size() - 1)))];
            ++count;
            max_ms = std::max(max_ms, ms);
        }
        double quantile(double q) const {
            const auto rank = static_cast<std::uint64_t>(std::ceil(q * static_cast<double>(count)));
            std::uint64_t seen = 0;
            for (std::size_t i = 0; i < buckets.size(); ++i)
                if ((seen += buckets[i]) >= rank && seen > 0)
                    return std::min(max_ms, kFirstMs * std::pow(kRatio, static_cast<double>(i)));
            return max_ms;
        }
        PlanEvaluationQuantiles quantiles() const { return {count, quantile(0.5), quantile(0.99), max_ms}; }
    };
    struct OpRecord {
        EvaluationHistogram answered, unanswered, preparation, settle;
        std::map<std::string, std::uint64_t> full_traces, discards;   // (reason, count; full_traces: jobs')
        std::map<std::string, std::uint64_t> probe_traces;             // (a coverage probe's, E28)
        // (outcome word, count; looked up by the word's view, so a counted outcome allocates nothing)
        std::map<std::string, std::uint64_t, std::less<>> job_outcomes, probe_outcomes;
        std::uint64_t fanout_tasks = 0, fanout_inline = 0;   // (plan_each: answered by a pool thread, by the asker)
        std::array<double, 4> phase_total{};   // (the answering variant's evaluation by phase, summed)
        std::uint64_t phase_count = 0;
        // (summed over phase_count)
        std::uint64_t replay_bodies = 0, replay_ops = 0, replay_skipped = 0, replay_reused = 0, replay_cycled = 0;
        PlanOffsetStats offsets{};
    };
    std::map<std::pair<std::string, std::string>, OpRecord> op_records_;   // (family, op)
    static double mean(std::uint64_t total, std::uint64_t count) {
        return count ? static_cast<double>(total) / static_cast<double>(count) : 0.0;
    }
    static std::array<double, 4> phase_means(const OpRecord& record) {
        std::array<double, 4> out{};
        if (!record.phase_count) return out;
        for (std::size_t p = 0; p < out.size(); ++p) out[p] = record.phase_total[p] / static_cast<double>(record.phase_count);
        return out;
    }
    // A full trace about to run (counted as it starts, inside the single flight: one count a trace run, the
    // failed ones included), by its reason's kind; a coverage probe's apart (E28).
    void count_trace(const PlanRequest& request, TraceReason kind) {
        std::lock_guard lock(mu_);
        auto& record = op_records_[{request.key.family(), request.key.op()}];
        auto& counts = PlanProbeScope::current() ? record.probe_traces : record.full_traces;
        ++counts[std::string(word_of(kTraceReasonWords, kind))];
    }
    // A request's outcome (its [plan] line's word, or the word plan_stage names its exception by: end_word), by
    // who asked (E28). Called with an entry's lock
    // held at most (entry first, then mu_, as everywhere).
    void count_outcome(const PlanRequest& request, std::string_view outcome, bool probe) {
        std::lock_guard lock(mu_);
        auto& record = op_records_[{request.key.family(), request.key.op()}];
        auto& counts = probe ? record.probe_outcomes : record.job_outcomes;
        if (const auto it = counts.find(outcome); it != counts.end()) ++it->second;
        else counts.emplace(std::string(outcome), 1);
    }
    // A published output checked against its plan's forecast; true when this miss is to be logged (the
    // first of its op, then each time the count doubles: a wrong mapping misses on every job).
    bool count_forecast(const std::string& op, bool miss) {
        std::lock_guard lock(mu_);
        auto& record = forecasts_[op];
        ++record.first;
        if (!miss) return false;
        ++record.second;
        return std::has_single_bit(record.second);
    }
    std::map<std::string, std::pair<std::uint64_t, std::uint64_t>> forecasts_;   // (op: checks, misses; under mu_)
    // Stages planned ahead of their inputs, per stage op: what became of each (count_ahead); under mu_.
    std::map<std::string, std::map<std::string, std::uint64_t>> ahead_;
    void count_ahead(const std::string& op, std::string_view what) {
        std::lock_guard lock(mu_);
        ++ahead_[op][std::string(what)];
    }
    // Coverage probes' fates, per stage op (count_probe); under mu_.
    std::map<std::string, std::map<std::string, std::uint64_t>> probes_;
    void count_probe(const std::string& op, std::string_view what) {
        std::lock_guard lock(mu_);
        ++probes_[op][std::string(what)];
    }
    // The entry of a key some request has asked for (never made here, never read from the store): would_trace.
    std::shared_ptr<TemplateEntry> known_entry(const std::string& key) {
        std::lock_guard lock(mu_);
        if (auto* e = templates_.find(key)) return *e;
        if (const auto it = held_.find(key); it != held_.end()) return it->second.lock();
        return nullptr;
    }

    // One of plan_each's requests on a plan worker, by the thread that answered it.
    void count_fanout(const PlanRequest& request, bool pooled) {
        std::lock_guard lock(mu_);
        auto& record = op_records_[{request.key.family(), request.key.op()}];
        ++(pooled ? record.fanout_tasks : record.fanout_inline);
    }

    // (entry locks are taken after mu_ is released: everywhere else an entry's lock is taken first)
    PlanCacheStats stats() {
        PlanCacheStats s;
        std::vector<std::shared_ptr<TemplateEntry>> entries;
        {
            std::lock_guard lock(mu_);
            s = stats_;
            for (const auto& [name, record] : op_records_)
                s.ops.push_back({name.first, name.second, record.answered.quantiles(), record.unanswered.quantiles(),
                                 record.preparation.quantiles(), record.settle.quantiles(),
                                 {record.full_traces.begin(), record.full_traces.end()},
                                 {record.discards.begin(), record.discards.end()},
                                 record.fanout_tasks, record.fanout_inline, 0, 0,   // (keys, variants: below)
                                 phase_means(record), mean(record.replay_bodies, record.phase_count),
                                 mean(record.replay_ops, record.phase_count),
                                 mean(record.replay_skipped, record.phase_count),
                                 mean(record.replay_reused, record.phase_count),
                                 mean(record.replay_cycled, record.phase_count), record.offsets,
                                 {record.probe_traces.begin(), record.probe_traces.end()},
                                 {record.job_outcomes.begin(), record.job_outcomes.end()},
                                 {record.probe_outcomes.begin(), record.probe_outcomes.end()}});
            for (const auto& [op, counts] : forecasts_) s.forecasts.push_back({op, counts.first, counts.second});
            for (const auto& [op, counts] : ahead_) s.ahead.push_back({op, {counts.begin(), counts.end()}});
            for (const auto& [op, counts] : probes_) s.probes.push_back({op, {counts.begin(), counts.end()}});
            s.keys = templates_.size();
            s.memo_entries = memo_.size() + untemplated_memo_.size() + stage_memo_.size();
            entries.reserve(templates_.size());
            templates_.for_each([&](const std::string&, const std::shared_ptr<TemplateEntry>& e) { entries.push_back(e); });
        }
        std::map<std::pair<std::string, std::string>, std::pair<std::size_t, std::size_t>> per_op;   // keys, variants
        std::map<std::pair<std::string, std::string>, PlanOpStats> proofs;   // (only its proof_* fields)
        for (const auto& e : entries) {
            std::lock_guard el(e->mu);
            s.variants += e->variants.size();
            s.exact_keys += e->exact_only ? 1 : 0;
            auto& counted = per_op[e->op];
            ++counted.first;
            counted.second += e->variants.size();
            auto& proof = proofs[e->op];
            for (const auto& v : e->variants) {
                if (!v.proof.runs) continue;
                ++proof.proof_variants;
                proof.proof_revoked += v.proof.revoked ? 1 : 0;
                proof.proof_runs += v.proof.runs;
                proof.proof_defective += v.proof.defective;
                proof.proof_residual_max = std::max(proof.proof_residual_max, v.proof.residual_max);
            }
        }
        const auto take_proof = [&proofs](PlanOpStats& op) {
            if (const auto found = proofs.find({op.family, op.op}); found != proofs.end()) {
                op.proof_variants = found->second.proof_variants;
                op.proof_revoked = found->second.proof_revoked;
                op.proof_runs = found->second.proof_runs;
                op.proof_defective = found->second.proof_defective;
                op.proof_residual_max = found->second.proof_residual_max;
            }
        };
        for (auto& op : s.ops) {
            take_proof(op);
            if (const auto found = per_op.find({op.family, op.op}); found != per_op.end()) {
                op.keys = found->second.first;
                op.variants = found->second.second;
                per_op.erase(found);
            }
        }
        // (keys held with no evaluation or trace since the start: loaded from the disk store, never asked)
        for (const auto& [name, counted] : per_op) {
            PlanOpStats op;   // (by name: a field added to the struct leaves this as it is)
            op.family = name.first;
            op.op = name.second;
            op.keys = counted.first;
            op.variants = counted.second;
            take_proof(op);
            s.ops.push_back(std::move(op));
        }
        std::ranges::sort(s.ops, {}, [](const PlanOpStats& op) { return std::tie(op.family, op.op); });
        return s;
    }

private:
    static constexpr std::size_t kMemoEntries = 4096;
    static constexpr std::size_t kTemplateEntries = 2048;
    LruMap<std::string, std::shared_ptr<TemplateEntry>> templates_{kTemplateEntries};
    std::unordered_map<std::string, std::weak_ptr<TemplateEntry>> held_;   // every entry still alive
    LruMap<std::string, Memo> memo_{kMemoEntries};
    LruMap<std::string, Memo> untemplated_memo_{kMemoEntries / 4};
    LruMap<std::string, Memo> stage_memo_{256};
    // (never forgotten: a key found too loose stays unshared for the process; such keys are rare, each a fault
    // logged at error)
    std::unordered_set<std::string> unshared_;
};

std::string bindings_text(const std::vector<std::int64_t>& bindings) {
    std::string s = "|";
    for (const auto b : bindings) s += std::to_string(b) + ",";
    return s;
}

// `per_stage`: PlanRequest::per_stage (a training stage's plans are its own, remembered for that stage alone).
std::vector<StageResourcePlan> plans_of(const std::vector<PlanDraft>& drafts, bool per_stage) {
    std::vector<StageResourcePlan> plans;
    plans.reserve(drafts.size());
    for (const auto& d : drafts) {
        // A remembered plan is shared by every job of its key, outlives them, and is kept on disk: nothing of
        // one job may be in it. The components a job retains, its component transfers and its host owners
        // are attached to each job's own copy after the cache (the families' `finish`; plan_stage for the
        // transfers). The one place they could enter a shared plan is here, so here it is refused, loudly:
        // a programming fault, never a plan quietly kept in memory only (plan_store's old `storable`).
        if (!d.plan.prepared_models.empty() ||
            (!per_stage && (!d.plan.retained_components.empty() || !d.plan.component_transfers.empty())))
            throw std::logic_error("plan: a traced plan carries per-job parts (" + d.plan.representation +
                                   "): retained components / component transfers / prepared models; they are "
                                   "attached in finish");
        plans.push_back(d.plan);
    }
    return plans;
}

// Where this thread's full traces leave their plans as traced (before any finish), when someone wants them:
// plan_each's pool threads under plan_trace_dir, for the asking thread's comparison.
struct CapturedTrace {
    bool templated = false;   // (a template trace, inside a PlanTrace: compared with one made the same way)
    std::vector<StageResourcePlan> plans;
};
thread_local std::vector<CapturedTrace>* trace_capture = nullptr;

// A full trace inside a PlanTrace (the template tier's), compiled into a variant when it can be.
Traced template_trace(const PlanRequest& request) {
    Traced out;
    std::vector<PlanDraft> drafts;
    {
        PlanTrace trace(request.key.family() + ":" + request.key.op(), request.alignment, request.graph_pool);
        std::vector<Dim> symbols;
        for (std::size_t k = 0; k < request.symbols.size(); ++k)
            symbols.push_back(trace.declare(request.symbols[k], request.bindings.at(k)));
        out.cuda = request.key.cuda_index();
        {
            const fb::TraceOutputSlots slots(&request.output_slots);
            drafts = request.trace(symbols);
        }
        trace.finish();
        for (const auto& a : trace.allocations()) out.nonzero += a.asked > 0 ? 1 : 0;
        out.nonzero += trace.skipped_nonzero();   // (the settled passes fb::plan_repeat skipped)
        out.plans = plans_of(drafts, request.per_stage);
        if (trace_capture) trace_capture->push_back({true, out.plans});
        try {
            out.variant = PlanVariant::compile(trace, std::move(drafts));
            // C2: an input's declared sizes the template never reads (its own storage aside) mean the trace
            // built that input at plain sizes (fb::meta_like where fb::meta_input was meant) or read them as
            // plain numbers past it: one job's sizes served to every job of the key. Refused, so the key is
            // served by exact traces. (A family size that an op does not read is not refused: the image
            // templates share one op's template across such a size's values on purpose. An input whose sizes
            // reach the plan only through its own storage, held to the end, is refused too: slower, never wrong;
            // the milestone tests read every such reason.)
            const auto read = out.variant->read_symbols();
            for (const auto s : request.input_symbols)
                if (!read.at(s)) {
                    out.reason = "input size " + request.symbols.at(s).name + " is declared but the trace never reads it "
                                 "(the input traced at plain sizes?)";
                    out.variant.reset();
                    break;
                }
        } catch (const TemplateUnsupported& e) {
            out.reason = e.what();
            out.by_design = e.by_design;
        } catch (const std::exception& e) {
            out.reason = std::string("compiling the trace threw: ") + e.what();
        }
    }
    std::lock_guard lock(Cache::instance().mu_);
    ++Cache::instance().stats_.traces;
    return out;
}

// A full trace with plain sizes (the exact tier's): no observer, no shadow layouts.
std::vector<StageResourcePlan> exact_trace(const PlanRequest& request) {
    std::vector<Dim> symbols;
    for (const auto b : request.bindings) symbols.emplace_back(b);
    std::vector<PlanDraft> drafts;
    {
        const fb::TraceOutputSlots slots(&request.output_slots);
        drafts = request.trace(symbols);
    }
    auto plans = plans_of(drafts, request.per_stage);
    if (trace_capture) trace_capture->push_back({false, plans});
    return plans;
}

// The entry's state, kept on disk (written in the background). Called with the entry locked.
void persist(const TemplateEntry& e, const std::string& key) {
    store::StoredKey state;
    state.exact_only = e.exact_only;
    state.reason = e.reason;
    for (const auto& v : e.variants)
        state.variants.push_back(
            store::StoredVariant{v.variant, v.division_seen, v.class_seen, v.verified, v.created_by, v.proof});
    store::save(key, std::move(state));
}

void discard_template(TemplateEntry& e, const PlanRequest& request, DiscardReason reason, const std::string& detail) {
    const auto why = std::string(word_of(kDiscardReasonWords, reason)) + (detail.empty() ? "" : ": " + detail);
    e.exact_only = true;
    e.reason = why;
    e.variants.clear();
    ++e.generation;   // every memo entry of the older generation is stale at once
    persist(e, request.key.text());
    // (a path planned with plain sizes on purpose is the design, not a fault)
    if (reason == DiscardReason::ExactByDesign) {
        spdlog::info("[plan] family={} op={} cuda={} {}: the key is served by exact traces: {}",
                     request.key.family(), request.key.op(), request.key.cuda_index(), request.detail, why);
        return;
    }
    spdlog::error("[plan] family={} op={} cuda={} {}: template discarded, the key is served by exact traces: {}",
                  request.key.family(), request.key.op(), request.key.cuda_index(), request.detail, why);
    std::lock_guard lock(Cache::instance().mu_);
    ++Cache::instance().stats_.failures;
    ++Cache::instance().op_records_[{request.key.family(), request.key.op()}]
          .discards[std::string(word_of(kDiscardReasonWords, reason))];
}

// The memo and the in-flight builds are per card index: a built plan holds operator plans prepared for its
// device (AttentionPlan / ConvolutionPlan match on it), so an identical second card must not take it. The
// template and the store stay keyed by the card model: a variant is evaluated for the asking card.
std::string memo_key_of(const PlanRequest& request) {
    return request.key.text() + "cuda=" + std::to_string(request.key.cuda_index()) + ";" +
           bindings_text(request.bindings);
}

// The templated tier's memo key (the entry locked): memo_key_of with each symbol that no variant reads, that every
// variant has verified at min(2, legal) values, and whose value lies inside every variant's verified range (r3_missing's
// unread rule, so a memo hit never answers where R3 would trace), written "*". A variant that does not read a
// symbol answers the same at every value of it, guards included; a variant added later that reads it brings the
// value back into the key (variants are only removed by a discard, which retires the generation). A variant whose
// symbol count is not the request's (a stored variant of another declaration) stars nothing.
std::string templated_memo_key(const PlanRequest& request, const std::vector<VariantState>& variants) {
    if (variants.empty()) return memo_key_of(request);
    std::string text = request.key.text() + "cuda=" + std::to_string(request.key.cuda_index()) + ";|";
    for (std::size_t k = 0; k < request.bindings.size(); ++k) {
        const auto need = r3_values_needed(request.symbols[k]);
        const auto b = request.bindings[k];
        bool unread = true;
        for (const auto& v : variants) {
            if (!unread) break;
            if (!v.read || v.read->size() != request.bindings.size() || v.verified.size() != request.bindings.size()) {
                unread = false;
                break;
            }
            const auto& seen = v.verified[k];
            unread = !(*v.read)[k] && !seen.empty() && static_cast<std::int64_t>(seen.size()) >= need &&
                     b >= *seen.begin() && b <= *seen.rbegin();
        }
        text += (unread ? std::string("*") : std::to_string(b)) + ",";
    }
    return text;
}

// ---- the binding history (plan_bindings.tsv: configure_binding_history) ------------------------------------
// Line: binding \t 1 \t family \t op \t symbol names (,) \t values (,) \t count \t UTC seconds last seen.
// Appended when a tuple is first seen and each time its count reaches a power of two (so the file grows with
// the logarithm of the uses); read whole at start, a later line winning, and rewritten compacted.
struct BindingHistory {
    struct Seen {
        std::uint64_t count = 0;
        std::int64_t last = 0;
        std::vector<std::pair<std::string, std::int64_t>> shape;   // (the last job's that asked it)
    };
    static constexpr std::size_t kTuples = 4096;   // (sizes kept per (family, op, names))
    std::mutex mu;
    std::filesystem::path file;
    // (family \t op \t names) -> values -> seen
    std::map<std::string, std::map<std::vector<std::int64_t>, Seen>> seen;
    static BindingHistory& instance() {
        static BindingHistory history;
        return history;
    }
    static std::string joined(const std::vector<std::string>& names) {
        std::string text;
        for (const auto& name : names) text += (text.empty() ? "" : ",") + name;
        return text;
    }
    static std::string joined(const std::vector<std::int64_t>& values) {
        std::string text;
        for (const auto value : values) text += (text.empty() ? "" : ",") + std::to_string(value);
        return text;
    }
    static std::vector<std::string> line(const std::string& family, const std::string& op, const std::string& names,
                                         const std::vector<std::int64_t>& values, const Seen& seen) {
        std::string shape;
        for (const auto& [name, value] : seen.shape) shape += (shape.empty() ? "" : ",") + name + "=" + std::to_string(value);
        return {"binding", "2", family, op, names, joined(values), std::to_string(seen.count),
                std::to_string(seen.last), shape};
    }
};

thread_local const PlanProbe* active_probe = nullptr;

// What the answer is, for a book that records it (PlanBook::Answer): the exact tier's by default.
struct AnswerKind {
    std::uint64_t generation = 0;
    bool traced = true;
    bool unshared = false;
};

// 9f (B) steps (3)-(4): whether each plan's region SERVES its run, decided per answer from its variant's stored proof
// (the design file's STEPS (3)-(5)): P the answer's pool figure, R the region at its bindings (the kept offsets its
// key's earlier runs made -- nothing is made here, which may be a placement thread: a first answer at new bindings runs
// in shadow and its stage makes them), r the proof's residual bound, K the offsets' kept bytes
// (OffsetPlan::kept_to_end: instances kept to the stage's end are the pool's, beside the region -- outputs, the last
// op's inputs, tail temporaries, E34; the proof holds every run's kept peak within it). Served when the variant is
// unrevoked with no defective run and n >= ceil(3P / S) clean runs, S = P - (R + r + K) > 0 (the rule of three: a
// defect rate under 3/n at 95%, a defect costing about the pool beside the region). A served plan is funded R + r + K
// (its other declared terms are their own fields), prewarms nothing, and its source holds the offsets and variant its
// stage will run; every other keeps the pool figure in shadow. Decided again at every answer, a memo hit's too (a
// revocation takes effect at once), by plan_stage with no plan-cache lock held (it takes the key's entry lock). A
// decision that throws leaves the plan as it was answered, in shadow, said.
void serve_proven(std::vector<StageResourcePlan>& plans) {
    for (auto& plan : plans) {
        const auto& source = plan.offsets;
        if (!source || source->serve) continue;   // (decided already: answers are decided once, from their copies)
        // (a plan changed after its answer keeps no offsets: StageOffsetsRun's `changed`)
        if (plan.workspace_reuse_bytes != source->workspace_reuse_bytes || source->pool_bytes == 0) continue;
        try {
            const auto variant = source->variant.lock();
            const auto entry = variant ? Cache::instance().known_entry(source->template_key) : nullptr;
            std::optional<store::VariantProof> proof;
            if (entry) {
                std::lock_guard lock(entry->mu);
                for (const auto& state : entry->variants)
                    if (state.variant == variant) proof = state.proof;
            }
            if (!proof || proof->revoked || proof->defective != 0 || proof->runs == 0) continue;
            const auto offsets = source->offsets(StageOffsetsSource::Ask::Kept);
            if (!offsets) continue;
            const auto pool = static_cast<std::uint64_t>(source->pool_bytes);
            const auto need = static_cast<std::uint64_t>(offsets->plan.region) + proof->residual_max +
                              static_cast<std::uint64_t>(offsets->plan.kept_to_end);
            if (need >= pool) continue;
            const auto saving = pool - need;
            if (proof->runs < (3 * pool + saving - 1) / saving) continue;
            auto decided = std::make_shared<StageOffsetsSource>(*source);
            decided->serve = true;
            decided->residual = static_cast<std::size_t>(proof->residual_max);
            decided->workspace_reuse_bytes = static_cast<std::size_t>(need);
            decided->served_offsets = offsets;
            decided->served_variant = variant;
            plan.workspace_reuse_bytes = decided->workspace_reuse_bytes;
            plan.workspace_prewarm.clear();
            plan.offsets = std::move(decided);
        } catch (const std::exception& e) {
            try {
                spdlog::warn("[plan-proof] family={} op={}: the serving decision failed ({}): the answer runs in "
                             "shadow", source->family, source->op, e.what());
            } catch (...) {}
        }
    }
}

std::vector<StageResourcePlan> finished(const PlanRequest& request, std::vector<StageResourcePlan> plans,
                                        AnswerKind answer = {}) {
    // (a plan worker's build keeps what it was answered, before this request's finish: PlanBook)
    if (auto* book = PlanBookRecording::current()) {
        PlanBook::Answer kept{plans, answer.generation, answer.traced, answer.unshared};
        // (what a coverage probe may ask again at other sizes: a shared, templated key every size of which
        //  is the request's own)
        if (request.templated && !request.per_stage && request.memoize && !answer.unshared &&
            !request.symbols.empty() && request.input_symbols.empty()) {
            kept.probe_key = request.key.text();
            kept.family = request.key.family();
            kept.op = request.key.op();
            for (const auto& symbol : request.symbols) kept.symbols.push_back(symbol.name);
            kept.bindings = request.bindings;
        }
        book->answers.insert_or_assign(memo_key_of(request), std::move(kept));
    }
    if (request.finish) request.finish(plans);
    return plans;
}

// Under PlanNoTraceScope, a key the plan cache does not answer: the book being read answers it if a worker's
// build asked this exact key (PlanBook) and the cache has not withdrawn that answer since, by the memo's own
// rules (`generation`: the template's now, for the templated tier; none for the exact tier, which reads only a
// generation-0 or traced answer; `unshared`: the key's now), else it is not built.
std::vector<StageResourcePlan> unbuilt(const PlanRequest& request, const std::string& memo_key,
                                       const std::function<void(std::string_view)>& log,
                                       std::optional<std::uint64_t> generation, bool unshared) {
    if (const auto* book = PlanBookReading::current()) {
        if (const auto found = book->answers.find(memo_key); found != book->answers.end() &&
            found->second.unshared == unshared &&
            (generation ? found->second.generation == *generation
                        : found->second.generation == 0 || found->second.traced)) {
            log("book");
            return finished(request, found->second.plans);
        }
    }
    // (which key, and what the book it was read from held of it: a build reads its own line against this)
    std::string held = "no book read";
    if (const auto* book = PlanBookReading::current()) {
        const auto found = book->answers.find(memo_key);
        held = found == book->answers.end()
            ? "not among its book's " + std::to_string(book->answers.size()) + " answers"
            : "its book's answer is of generation " + std::to_string(found->second.generation) +
              (found->second.traced ? ", traced" : "") + (found->second.unshared ? ", unshared" : "") +
              ", asked for " + (generation ? "generation " + std::to_string(*generation) : std::string("the exact tier"));
    }
    throw PlanNotBuilt("plan: " + request.key.op() + " is not built for these sizes on cuda " +
                       std::to_string(request.key.cuda_index()) + (unshared ? " (an unshared key)" : "") +
                       " (key " + key_tag(memo_key) + ": " + held + ")", unshared);
}

}  // namespace

void check_forecast(const std::string& stage_id, int slot, const at::Tensor& tensor) {
    const auto running = StageResourcePlanScope::current();
    if (!running) return;
    const auto& op = StageResourcePlanScope::current_stage_op();
    if (op.empty()) return;   // (no stage runs under this plan: a planner's selection)
    const auto list = [](const auto& numbers) {
        std::string l;
        for (const auto n : numbers) l += (l.empty() ? "" : ",") + std::to_string(n);
        return l;
    };
    if (running->outputs.empty()) {
        // (a plan that declares nothing: its consumers are planned when ready, GET /plan ahead
        //  producer_outputs_undeclared; what it published is said here, for whoever declares it)
        if (tensor.defined() && tensor.has_storage() && spdlog::should_log(spdlog::level::debug))
            spdlog::debug("[plan] undeclared output: stage={} op={} slot={} dtype {} sizes {} strides {} offset {} "
                          "bytes {} {}", stage_id, op, slot, static_cast<int>(tensor.scalar_type()),
                          list(tensor.sizes()), list(tensor.strides()), tensor.storage_offset(),
                          tensor.storage().nbytes(), tensor.is_contiguous() ? "contiguous" : "strided");
        return;
    }
    const auto text = [&](int dtype, const auto& sizes, const auto& strides, std::int64_t offset, std::int64_t bytes) {
        return fmt::format("dtype {} sizes [{}] strides [{}] offset {} bytes {}", dtype, list(sizes), list(strides),
                           offset, bytes);
    };
    const PlannedOutput* planned = nullptr;
    for (const auto& output : running->outputs)
        if (output.slot == slot) planned = &output;
    std::string planned_text = "none", published_text = "none";
    bool same = false;
    if (planned)
        planned_text = text(planned->dtype, planned->sizes, planned->strides, planned->storage_offset,
                            planned->storage_bytes);
    if (tensor.defined() && tensor.has_storage()) {
        const auto bytes = static_cast<std::int64_t>(tensor.storage().nbytes());
        published_text = text(static_cast<int>(tensor.scalar_type()), tensor.sizes(), tensor.strides(),
                              tensor.storage_offset(), bytes);
        same = planned && planned->dtype == static_cast<int>(tensor.scalar_type()) &&
               std::ranges::equal(planned->sizes, tensor.sizes()) &&
               std::ranges::equal(planned->strides, tensor.strides()) &&
               planned->storage_offset == tensor.storage_offset() && planned->storage_bytes == bytes;
    }
    if (Cache::instance().count_forecast(op, !same))
        spdlog::warn("[plan] forecast: stage={} op={} slot={} planned={} published={}", stage_id, op, slot,
                     planned_text, published_text);
}

void count_ahead(const std::string& stage_op, std::string_view what) { Cache::instance().count_ahead(stage_op, what); }
void count_probe(const std::string& stage_op, std::string_view what) { Cache::instance().count_probe(stage_op, what); }

PlanProbeScope::PlanProbeScope(const PlanProbe* probe) : previous_(active_probe) { active_probe = probe; }
PlanProbeScope::~PlanProbeScope() { active_probe = previous_; }
const PlanProbe* PlanProbeScope::current() { return active_probe; }

void note_variant_run(const std::string& key, const std::shared_ptr<const PlanVariant>& variant, bool defective,
                      std::size_t residual, bool revoke) noexcept {
    if (!variant || key.empty()) return;
    try {
        // (said once a variant: at its revocation in memory; a run queued for an entry not in memory says it at
        //  each such run, which is rare)
        const auto say_revoked = [&] {
            spdlog::warn("[plan-proof] {}: a served region's run was {}: its variant is revoked (shadow, on the pool "
                         "figure, for the rest of the build)", key,
                         defective ? "defective" : "past its funding (its residual, or its execution's claim)");
        };
        const auto* digest = variant->stored_digest();
        // (no entry in memory: the run queued for the store's writer -- the decision and the queueing under the
        //  store's proof lock, so a load (which holds it from its file read to its fold of the queue) is wholly
        //  before the decision, its entry then seen here, or wholly after the queueing, folding the run in)
        std::shared_ptr<TemplateEntry> entry;
        {
            auto proof = store::proof_lock(key);
            entry = Cache::instance().known_entry(key);
            if (!entry) {
                if (digest) store::add_proof_run(key, *digest, defective, residual, revoke);
                else spdlog::debug("[plan-proof] {}: a run of a variant never stored, its entry not in memory", key);
            }
        }
        if (!entry) {
            if (revoke) say_revoked();   // (after the store's lock)
            return;
        }
        // (the entry in memory, the store's lock released first -- a load holds the entry's lock and then the
        //  store's: its variant by address, or -- the entry forgotten and made again from the store while the
        //  stage ran -- by its body's name; the proof persisted with the entry's state)
        // (said after the entry's lock: a variant revoked now, or a run queued for an entry not read yet)
        bool found = false, newly_revoked = false, queued = false;
        bool unpersisted = false;   // (a revocation is said even when its write failed: it holds in memory)
        {
            std::lock_guard lock(entry->mu);
            if (auto* state = state_of(*entry, variant)) {
                newly_revoked = revoke && !state->proof.revoked;
                store::add_run(state->proof, defective, residual, revoke);
                found = true;
                try {
                    persist(*entry, key);
                } catch (...) {
                    unpersisted = true;
                }
            }
            // (a variant the entry no longer holds -- discarded: its proof goes with it; an entry made, its store
            //  not read yet -- that load comes under this entry's lock and folds the queue)
            if (!found && !entry->loaded && digest) {
                store::add_proof_run(key, *digest, defective, residual, revoke);
                queued = true;
            }
        }
        if (newly_revoked || (queued && revoke)) say_revoked();
        if (unpersisted)
            spdlog::warn("[plan-proof] {}: a run's proof is held in memory but could not be written (written with "
                         "the entry's next change)", key);
    } catch (const std::exception& e) {
        try {
            spdlog::warn("[plan-proof] {}: a run's proof could not be recorded: {}", key, e.what());
        } catch (...) {}
    } catch (...) {}
}

void say_plan_growths(const StageCursor& cursor, const std::string& owner) noexcept {
    const auto& variant = cursor.variant();
    if (!variant) return;
    try {
        const auto& replay = cursor.replay();
        std::vector<ReplayAllocation> record;
        const auto started = std::chrono::steady_clock::now();
        // (settle false: every pass replayed -- the settle extrapolation skips settled middle passes even with a
        //  record, which would drop their allocations and shift every ordinal after them)
        const auto result = variant->evaluate(replay.bindings, replay.cuda_index, &record, nullptr,
                                              /*settle=*/false);
        if (!result.applies) {
            spdlog::warn("[plan-growths] owner={}: the plan does not apply at its own bindings: {}", owner,
                         result.reason);
            return;
        }
        // (a cursor's simulation is its draft's capturing one -- offsets_for refuses any other -- so a simulation
        //  without capture keeps no pool to replay: a defect said, never a line of growths it cannot make)
        const auto& sims = variant->program().sims;
        if (replay.sim >= sims.size() || !sims[replay.sim].capture) {
            spdlog::warn("[plan-growths] owner={}: simulation {} keeps no pool (a cursor defect)", owner, replay.sim);
            return;
        }
        // (the growths block by block, holders named as the run's census names them; the block replay must grow
        //  what PoolSimulation grew -- the plan's own pool -- or its holders are not the plan's, and that is said)
        const auto blocks = replay_pool_growths(record, replay.sim);
        const auto pool = blocks.simulated;
        if (blocks.pool != pool)
            spdlog::warn("[plan-growths] owner={}: the block replay grew {} bytes where the plan's pool simulation "
                         "grew {}: its holders below are not the plan's (a replay defect)", owner, blocks.pool, pool);
        // (the replay's time said: it runs on the stage's thread before its claim is released, the lane busy; the
        //  list unbounded, as [pool-growths]' is -- one entry a growth, said only for a stage that drew past its plan
        //  itself)
        const auto ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
        spdlog::info("[plan-growths] owner={} sim={} allocations={} growths={} pool={} replay_ms={:.1f}:{}", owner,
                     replay.sim, blocks.allocations, blocks.growths.size(), pool, ms,
                     pool_growths_text(blocks.growths, blocks.holder_freed));
    } catch (const std::exception& e) {
        try {
            spdlog::warn("[plan-growths] owner={}: the plan's growths could not be replayed: {}", owner, e.what());
        } catch (...) {}
    } catch (...) {}
}

void settle_run_verification(const StageCursor& cursor, bool completed) noexcept {
    const auto& verify = cursor.run_verify();
    const auto& variant = cursor.variant();
    if (!verify || !variant) return;
    try {
        auto& cache = Cache::instance();
        const auto v = cursor.run_verdict();
        enum class Verdict { verified, missed, unsettled };
        // (a miss only of a completed stage: one cut short by a failure, a cancel or a retry vouches for nothing)
        const auto verdict = !completed ? Verdict::unsettled
                           : v.missing != 0 ? Verdict::missed
                           : v.open == 0 && v.disturbed == 0 && v.proving != 0 ? Verdict::verified
                           : Verdict::unsettled;
        const auto count = [&](Verdict counted) {
            std::lock_guard lock(cache.mu_);
            ++(counted == Verdict::verified ? cache.stats_.run_verified
               : counted == Verdict::missed ? cache.stats_.run_verify_misses
                                            : cache.stats_.run_verify_unsettled);
        };
        const auto& key = cursor.template_key();
        const auto entry = verdict == Verdict::unsettled ? nullptr : cache.known_entry(key);
        if (!entry) {   // (no verdict, or its entry no longer in memory: nothing recorded, the next answer's run asks)
            count(Verdict::unsettled);
            return;
        }
        bool found = false, first_miss = false, unpersisted = false;
        {
            std::lock_guard lock(entry->mu);
            if (auto* state = state_of(*entry, variant)) {
                if (verdict == Verdict::verified) {
                    r3_pass(*state, verify->signature, verify->bindings);
                } else {
                    first_miss = state->proof.run_misses == 0;
                    ++state->proof.run_misses;
                }
                found = true;
                try {
                    persist(*entry, key);
                } catch (...) {
                    unpersisted = true;
                }
            }
        }
        count(found ? verdict : Verdict::unsettled);
        if (first_miss)
            spdlog::warn("[plan-proof] {}: a run's program left the plan of the answer R3's gap was left to (bindings "
                         "{}): the variant's gaps are traced from here", key, bindings_text(verify->bindings));
        if (unpersisted)
            spdlog::warn("[plan-proof] {}: a run's verdict is held in memory but could not be written (written with "
                         "the entry's next change)", key);
    } catch (const std::exception& e) {
        try {
            spdlog::warn("[plan-proof] {}: a run's verdict could not be recorded: {}", cursor.template_key(), e.what());
        } catch (...) {}
    } catch (...) {}
}

bool would_trace(const std::string& key, std::span<const std::int64_t> bindings) {
    const auto entry = Cache::instance().known_entry(key);
    if (!entry) return true;
    // (the variants as they are now, evaluated with the entry unlocked: plan_stage takes its lock on every
    //  call, the scheduler's too. A VariantState's variant is shared and never changed; its verified sets
    //  are copied with it, a few numbers a size.)
    std::vector<VariantState> variants;
    {
        std::lock_guard lock(entry->mu);
        if (entry->exact_only) return false;
        variants = entry->variants;
    }
    for (const auto& state : variants) {
        // (not this key's symbols: no job of it has these sizes, and no probe)
        if (state.variant->pool().symbols().size() != bindings.size()) return false;
        try {
            const auto covered = state.variant->evaluate(bindings, -1, nullptr, nullptr, true, true);
            if (!covered.applies) continue;
            // (the variant plan_stage would use: the first whose guards pass. Where its operators then
            //  cannot be prepared plan_stage goes on to the next and may trace: not seen here, where no
            //  operator is prepared; such a size is then traced by its own job, as without probes.)
            // (E38: a gap the job's own run verifies is no trace: a probe would build what the job does not need)
            const auto gap = r3_missing(state, covered.signature, bindings, state.variant->pool());
            return !gap.empty() && !run_verifiable(state, gap);
        } catch (const std::exception&) {
            return true;   // (a variant that cannot be evaluated is not used: plan_stage traces)
        }
    }
    return true;
}

void note_bindings(const std::string& family, const std::string& op, const std::vector<std::string>& symbols,
                   const std::vector<std::int64_t>& bindings,
                   const std::vector<std::pair<std::string, std::int64_t>>& shape) {
    const auto joined = BindingHistory::joined(symbols);
    const auto now = std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
    auto& history = BindingHistory::instance();
    std::lock_guard lock(history.mu);
    auto& tuples = history.seen[family + "\t" + op + "\t" + joined];
    // (bounded: the tuple asked longest ago makes room)
    // The OLDEST of the least asked goes, never the newest: a size seen once just now is the likeliest to be
    // asked again (evicting the minimum by count alone would evict each newcomer by the next).
    if (tuples.size() >= BindingHistory::kTuples && !tuples.count(bindings)) {
        tuples.erase(std::ranges::min_element(tuples, [](const auto& a, const auto& b) {
            return a.second.last != b.second.last ? a.second.last < b.second.last : a.second.count < b.second.count;
        }));
    }
    auto& seen = tuples[bindings];
    ++seen.count;
    seen.last = now;
    seen.shape = shape;
    // (under the lock: the file's lines in the order of the counts; rare, a line per doubling)
    if (std::has_single_bit(seen.count))
        measurement_table::append(history.file, BindingHistory::line(family, op, joined, bindings, seen),
                                  "plan binding history");
}

void configure_binding_history(const std::filesystem::path& file) {
    auto& history = BindingHistory::instance();
    std::lock_guard lock(history.mu);
    history.file = file;
    history.seen.clear();
    const auto numbers = [](const std::string& text) -> std::optional<std::vector<std::int64_t>> {
        std::vector<std::int64_t> values;
        std::size_t at = 0;
        while (at <= text.size()) {
            const auto end = std::min(text.find(',', at), text.size());
            std::int64_t value = 0;
            const auto parsed = std::from_chars(text.data() + at, text.data() + end, value);
            if (parsed.ec != std::errc{} || parsed.ptr != text.data() + end) return std::nullopt;
            values.push_back(value);
            at = end + 1;
        }
        return values;
    };
    std::size_t lines = 0;
    bool foreign = false;   // (a line of another version: a newer build's, kept: the file is not rewritten)
    for (const auto& fields : measurement_table::read(file)) {
        ++lines;
        // (version 1, this build's first hours on glucose, had no shape: its lines are dropped, compacted away)
        if (fields.size() >= 2 && fields[0] == "binding" && fields[1] != "1" && fields[1] != "2") foreign = true;
        if (fields.size() != 9 || fields[0] != "binding" || fields[1] != "2") continue;
        const auto values = numbers(fields[5]);
        const auto count = numbers(fields[6]);
        const auto last = numbers(fields[7]);
        if (!values || !count || count->size() != 1 || count->front() <= 0 || !last || last->size() != 1) continue;
        // (name=value pairs: the job's shape)
        std::vector<std::pair<std::string, std::int64_t>> shape;
        bool shaped = !fields[8].empty();
        for (std::size_t at = 0; shaped && at <= fields[8].size();) {
            const auto end = std::min(fields[8].find(',', at), fields[8].size());
            const auto equals = fields[8].find('=', at);
            const auto value = equals < end ? numbers(fields[8].substr(equals + 1, end - equals - 1)) : std::nullopt;
            if (!value || value->size() != 1) { shaped = false; break; }
            shape.emplace_back(fields[8].substr(at, equals - at), value->front());
            at = end + 1;
        }
        if (!shaped) continue;
        // (a later line wins: the same tuple at a higher count)
        history.seen[fields[2] + "\t" + fields[3] + "\t" + fields[4]][*values] =
            {static_cast<std::uint64_t>(count->front()), last->front(), std::move(shape)};
    }
    std::vector<std::vector<std::string>> compacted;
    for (const auto& [name, tuples] : history.seen) {
        const auto first = name.find('\t');
        const auto second = name.find('\t', first + 1);
        for (const auto& [values, seen] : tuples)
            compacted.push_back(BindingHistory::line(name.substr(0, first), name.substr(first + 1, second - first - 1),
                                                     name.substr(second + 1), values, seen));
    }
    // (bounded as note_bindings bounds it: the most recently asked kTuples of each)
    bool trimmed = false;
    for (auto& [name, tuples] : history.seen) {
        while (tuples.size() > BindingHistory::kTuples) {
            tuples.erase(std::ranges::min_element(tuples, [](const auto& a, const auto& b) {
                return a.second.last != b.second.last ? a.second.last < b.second.last : a.second.count < b.second.count;
            }));
            trimmed = true;
        }
    }
    if (trimmed) {
        std::erase_if(compacted, [&](const std::vector<std::string>& fields) {
            const auto found = history.seen.find(fields[2] + "\t" + fields[3] + "\t" + fields[4]);
            if (found == history.seen.end()) return true;
            return std::ranges::none_of(found->second, [&](const auto& tuple) {
                return BindingHistory::joined(tuple.first) == fields[5];
            });
        });
    }
    // (one line a tuple again; only the daemon opens this file, main.cpp, so no other process's lines are lost)
    if (!foreign && (trimmed || lines > compacted.size()))
        (void)measurement_table::rewrite(file, compacted, "plan binding history");
}

std::vector<PlanBindingRecord> binding_history(const std::string& family, const std::string& op,
                                               const std::vector<std::string>& symbols) {
    auto& history = BindingHistory::instance();
    std::vector<std::pair<std::vector<std::int64_t>, BindingHistory::Seen>> tuples;
    {
        std::lock_guard lock(history.mu);
        const auto found = history.seen.find(family + "\t" + op + "\t" + BindingHistory::joined(symbols));
        if (found == history.seen.end()) return {};
        tuples.assign(found->second.begin(), found->second.end());
    }
    std::ranges::sort(tuples, [](const auto& a, const auto& b) {
        return a.second.count != b.second.count ? a.second.count > b.second.count : a.second.last > b.second.last;
    });
    std::vector<PlanBindingRecord> records;
    records.reserve(tuples.size());
    for (auto& tuple : tuples) records.push_back({std::move(tuple.first), std::move(tuple.second.shape)});
    return records;
}

std::string request_identity(const PlanRequest& request) { return memo_key_of(request); }

std::string key_tag(const std::string& memo_key) {
    char tag[17];
    std::snprintf(tag, sizeof tag, "%016llx", static_cast<unsigned long long>(std::hash<std::string>{}(memo_key)));
    return tag;
}

PlanCacheStats plan_cache_stats() { return Cache::instance().stats(); }

namespace {

// How a request ended, for its outcome count (E28): `counted` once it is past a probe's checks (a probe refused
// before is counted in `probes`), `logged` once its [plan] line has counted its outcome word.
struct PlanEnd {
    bool counted = false, logged = false;
    std::string outcome;   // (E39: the word the [plan] line said, for the plans' `answer`)
};

// The word a request that ended in `e` is counted under (E28 audits 2-5): what its caller recovers from is
// named apart from errors, so "threw" is a failure and the answer share's denominator can leave the rest out.
// "unprepared" is a stage planned before its weights or allocation where its caller asks again: planned ahead
// of its inputs (PlanAheadScope; AheadAllocationRefused is only thrown there), or a coverage probe that came
// before the stage's preparation or after it was released (scheduler_driver's `not_prepared`). A stage that is
// never prepared would repeat it: GET /plan's `probes` and `ahead` count `not_prepared` per op, where it shows.
// An ordinary job's build that meets unprepared weights is a defect (scheduler_driver classes and says it):
// "threw".
std::string_view end_word(const std::exception& e) {
    if (dynamic_cast<const PlanProbeRefused*>(&e)) return {};   // (a refusal: `probes` counts it)
    if (dynamic_cast<const PlanNotBuilt*>(&e)) return "unbuilt";   // (PlanNoTraceScope: rebuilt by its caller)
    if ((PlanAheadScope::active() || PlanProbeScope::current()) &&
        (dynamic_cast<const PlannedBeforePreparation*>(&e) || dynamic_cast<const AheadAllocationRefused*>(&e)))
        return "unprepared";
    return "threw";
}

std::vector<StageResourcePlan> plan_stage_counted(const PlanRequest& request, PlanEnd& end);

}  // namespace

std::vector<StageResourcePlan> plan_stage(const PlanRequest& request) {
    PlanEnd end;
    const auto count = [&](std::string_view word) {
        if (!end.counted || end.logged || word.empty()) return;
        // (counted while the request's exception is handled: a count that cannot be made (out of memory) is
        //  lost, never put in place of the request's own exception)
        try {
            Cache::instance().count_outcome(request, word, PlanProbeScope::current() != nullptr);
        } catch (...) {
        }
    };
    try {
        // (decided here, past every answer's return: finished() may run under the key's entry lock, which
        //  serve_proven takes to read the variant's proof; after the request's finish, so a plan it rewrote keeps
        //  no served figure -- serve_proven decides only where the plan's figure is still its source's; a probe's
        //  unremembered recursion is decided by its own plan_stage, and again here: a plan served already is skipped,
        //  one in shadow decided again from the same proof, idempotent)
        auto plans = plan_stage_counted(request, end);
        // (E39; a probe's unremembered recursion said its own, and this request's line none. A templated memo's
        //  plans carry the word of the answer they remember, answered_as; every other answer's plans carry none)
        if (!end.outcome.empty()) {
            for (auto& plan : plans) {
                // (a memo's plans carry a bare word, answered_as; prefixed once, so a plan_stage that meets plans
                //  already prefixed -- none does today -- never makes "memo<memo<")
                if (end.outcome != "memo") plan.answer = end.outcome;
                else if (!plan.answer.starts_with("memo<"))
                    plan.answer.insert(0, plan.answer.empty() ? "memo<unnamed" : "memo<");
            }
        }
        serve_proven(plans);
        return plans;
    } catch (const std::exception& e) {
        count(end_word(e));
        throw;
    } catch (...) {
        count("threw");
        throw;
    }
}

namespace {

std::vector<StageResourcePlan> plan_stage_counted(const PlanRequest& request, PlanEnd& end) {
    auto& cache = Cache::instance();
    const auto begin = std::chrono::steady_clock::now();
    const auto& key = request.key.text();
    const auto memo_key = memo_key_of(request);   // (per card index: memo_key_of)
    if (request.bindings.size() != request.symbols.size())
        throw std::logic_error("plan: " + request.key.op() + " binds " + std::to_string(request.bindings.size()) +
                               " values to " + std::to_string(request.symbols.size()) + " symbols");
    // A coverage probe's request (PlanProbeScope): what a job of the probe's shape asks of this stage (its
    // inputs likenesses at those sizes); never remembered (a probe's answers would only push out the
    // plans jobs reuse), and no use of its key (the periodic check counts jobs).
    const auto* const probe = PlanProbeScope::current();
    if (probe) {
        // (What is traced for a key at its bindings is that key's plan at those bindings whoever asks: the
        //  key names everything a trace reads, the inputs' layouts with it. The checks here keep a probe to
        //  what it was sent for; they are not what makes its answers right.)
        if (std::ranges::find(probe->keys, key) != probe->keys.end()) {
            // (a probe with a shape plans what a job of that shape asks ON THIS JOB: the symbols the shape
            //  does not decide, a prompt's token counts, are this job's own and need not be the history's)
            // (and never the sizes the stage's own build asked: a planner the shape does not move plans
            //  those again, which covers nothing)
            bool same = request.symbols.size() == probe->symbols.size() &&
                        (probe->shape.empty() ? request.bindings == probe->bindings
                                              : std::ranges::find(probe->own, std::pair{key, request.bindings}) ==
                                                    probe->own.end());
            for (std::size_t k = 0; same && k < request.symbols.size(); ++k)
                same = request.symbols[k].name == probe->symbols[k];
            if (!same) throw PlanProbeRefused("bindings_differ");
        } else if (probe->shape.empty()) {
            throw PlanProbeRefused("key_differs");
        }
        if (request.memoize) {
            auto unremembered = request;
            unremembered.memoize = false;
            return plan_stage(unremembered);
        }
    }
    // (a template answer's evaluation time -- every variant tried, preparation excluded: the `answered` figure
    //  the 2 ms bar judges -- beside the stage's whole planning time, which includes operator preparation and
    //  any verification trace)
    double evaluation_ms = -1;
    std::size_t evaluated_variant = 0, evaluated_of = 0;   // (the answering variant, of those tried in order)
    // (why a full trace ran: its kind, with R3's missing entry or the variants' refusals; on the outcome line)
    std::string trace_reason;
    // (past the probe's checks: from here a request that ends in an exception is counted by plan_stage, E28)
    end.counted = true;
    const auto log = [&](std::string_view outcome) {
        const auto ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
        auto evaluated = evaluation_ms >= 0 ? fmt::format(" eval_ms={:.3f} variant={}/{}", evaluation_ms,
                                                          evaluated_variant + 1, evaluated_of)
                                            : std::string();
        if (!trace_reason.empty()) evaluated += fmt::format(" reason=\"{}\"", trace_reason);
        // (a coverage probe's request is said as one, and counted apart from jobs': E28)
        if (probe) evaluated += " probe=1";
        cache.count_outcome(request, outcome, probe != nullptr);
        end.logged = true;   // (after the count: a throw before it is counted by plan_stage, one after it is not)
        end.outcome = outcome;
        // (a sweep's answers, never remembered, are its caller's to summarise: the tagger seat's thousands)
        // (a template evaluation over the 2 ms bar is said, whatever the stage's whole time)
        if ((outcome == "memo" || outcome == "template" || outcome == "exact-memo" || outcome == "book" ||
             !request.memoize) && ms < 50.0 && evaluation_ms <= 2.0)
            spdlog::debug("[plan] family={} op={} cuda={} {} outcome={} ms={:.3f}{}", request.key.family(),
                          request.key.op(), request.key.cuda_index(), request.detail, outcome, ms, evaluated);
        else
            spdlog::info("[plan] family={} op={} cuda={} {} outcome={} ms={:.3f}{}", request.key.family(),
                         request.key.op(), request.key.cuda_index(), request.detail, outcome, ms, evaluated);
    };

    // An exact-tier request (not templated, or a binding outside its symbol's facts: S3's 0 and 1 included).
    bool exact = !request.templated;
    for (std::size_t k = 0; k < request.symbols.size() && !exact; ++k) {
        const auto& s = request.symbols[k];
        const auto v = request.bindings[k];
        const auto m = std::max<std::int64_t>(1, s.modulus);
        exact = v < s.lo || v > s.hi || floor_mod(v, m) != floor_mod(s.residue, m);
    }
    // (an untemplated key has no template: no entry, no store read)
    const bool untemplated = !request.templated;
    const auto kind = request.per_stage ? MemoKind::Stage : untemplated ? MemoKind::Exact : MemoKind::Templated;
    auto entry = untemplated ? nullptr : cache.entry(key, request.key);
    if (entry) {
        std::lock_guard lock(entry->mu);
        if (!entry->loaded) {
            entry->loaded = true;
            if (auto stored = store::load(key)) {
                entry->exact_only = stored->exact_only;
                entry->reason = stored->reason;
                for (auto& v : stored->variants) {
                    entry->variants.push_back(variant_state(std::move(v.variant), std::move(v.created_by),
                                                            std::move(v.division_seen), std::move(v.class_seen),
                                                            std::move(v.verified)));
                    entry->variants.back().proof = v.proof;
                }
            }
        }
        exact = exact || entry->exact_only;
    }
    // (a probe covers templates: an exact trace it would throw away covers nothing)
    if (probe && exact) throw PlanProbeRefused("exact_tier");
    if (exact) {
        if (PlanNoTraceScope::active()) {
            // (no trace here and no check: a remembered exact plan, or none yet)
            const bool unshared = cache.unshared(memo_key);
            const auto memo = unshared ? std::nullopt : cache.memo(memo_key, kind);
            if (!memo || !(memo->generation == 0 || memo->traced))
                return unbuilt(request, memo_key, log, std::nullopt, unshared);
            log("exact-memo");
            return finished(request, memo->plans);
        }
        if (cache.unshared(memo_key)) {
            cache.count_trace(request, TraceReason::ExactUnshared);
            trace_reason = "exact: an unshared key";
            auto own = exact_trace(request);
            log("exact-unshared");
            return finished(request, std::move(own), AnswerKind{.unshared = true});
        }
        bool built_here = false;
        bool mismatched = false;   // (the check unshared the key: the answer is this build's own trace)
        auto plans = cache.once<std::vector<StageResourcePlan>>(cache.exact_flights, memo_key, [&] {
            // (a templated answer of the same bindings is not exact; a full trace's is)
            if (auto memo = cache.memo(memo_key, kind); memo && (memo->generation == 0 || memo->traced)) {
                {
                    std::lock_guard lock(cache.mu_);
                    ++cache.stats_.exact_hits;
                }
                return memo->plans;
            }
            const auto started = std::chrono::steady_clock::now();
            cache.count_trace(request, TraceReason::ExactNewBinding);
            trace_reason = "exact: a new binding";
            auto built = exact_trace(request);
            Memo memo{0, built, 0, true};
            if (std::chrono::steady_clock::now() - started >= std::chrono::seconds(1)) memo.next_check = kCheckInterval;
            if (request.memoize) cache.remember(memo_key, std::move(memo), kind);
            built_here = true;
            return built;
        });
        // The shape-equivalence check (as the templated tier's: deferred into a DeferredPlanChecks scope's
        // replay when one is open, else made now on this plan worker).
        bool check_due = false;
        auto* deferred = DeferredPlanChecks::current();
        if (!built_here) {
            if (deferred && deferred->running()) {
                check_due = deferred->take(memo_key, 0);
            } else if (!request.per_stage && cache.exact_check_due(memo_key, kind, PlanWorkerScope::active())) {
                // (a per-stage key is shared by no other job: nothing to check)
                const bool noted = deferred && deferred->note(memo_key, 0, [memo_key, kind] {
                    Cache::instance().exact_check_end(memo_key, kind);
                });
                check_due = !noted;
            }
        }
        std::string_view outcome = built_here ? "exact" : "exact-memo";
        if (check_due) {
            // (the check ends however this block is left: a key left "checking" is never checked again)
            struct CheckEnd {
                const std::string& key; MemoKind kind;
                ~CheckEnd() { try { Cache::instance().exact_check_end(key, kind); } catch (...) {} }
            } check_end{memo_key, kind};
            std::optional<std::vector<StageResourcePlan>> fresh;
            try {
                cache.count_trace(request, TraceReason::ExactPeriodicCheck);
                trace_reason = "exact: periodic check";
                fresh = exact_trace(request);
            } catch (const std::exception& e) {
                // (the check is not the caller's business: its failure keeps the remembered plan)
                spdlog::warn("[plan] family={} op={} cuda={} {}: the check's trace failed, the remembered plan is "
                             "kept: {}", request.key.family(), request.key.op(), request.key.cuda_index(),
                             request.detail, e.what());
            }
            // (a check whose trace failed is said apart from one that agreed, as the templated tier's)
            outcome = fresh ? "exact-memo+check" : "exact-memo+check-failed";
            if (fresh) {
                if (const auto diff = compare_plans(plans, *fresh, 0, 0, kExactComparison); !diff.empty()) {
                    spdlog::error("[plan] family={} op={} cuda={} {}: the remembered plan differs from a fresh "
                                  "trace (key too loose): never sharing this key again; {}", request.key.family(),
                                  request.key.op(), request.key.cuda_index(), request.detail, diff);
                    {
                        std::lock_guard lock(cache.mu_);
                        ++cache.stats_.failures;
                    }
                    cache.unshare(memo_key, kind);
                    plans = std::move(*fresh);
                    mismatched = true;
                    outcome = "exact-memo+mismatch";
                }
            }
        }
        log(outcome);
        return finished(request, std::move(plans), AnswerKind{.unshared = mismatched});
    }

    // The periodic check every 64th use (memo hits included). On a plan worker inside a deferral scope it
    // is noted and run when the scope replays (DeferredPlanChecks); a replay's use is not counted again.
    std::uint64_t generation;
    bool check_due = false;
    std::string answer_key;   // (the memo's key for this tier's answers: templated_memo_key)
    {
        std::lock_guard lock(entry->mu);
        generation = entry->generation;
        answer_key = templated_memo_key(request, entry->variants);
        auto* deferred = DeferredPlanChecks::current();
        if (deferred && deferred->running()) {
            check_due = deferred->take(memo_key, generation);
        } else if (!probe) {
            ++entry->uses;
            if (!entry->checking && entry->uses >= entry->next_check && PlanWorkerScope::active()) {
                const std::weak_ptr<TemplateEntry> weak = entry;
                const bool noted = deferred && deferred->note(memo_key, generation, [weak] {
                    if (const auto e = weak.lock()) {
                        std::lock_guard l(e->mu);
                        e->checking = false;
                    }
                });
                entry->checking = true;
                check_due = !noted;   // (no deferral scope: checked now, on this plan worker)
            }
        }
    }
    const auto end_check = [&] {   // (with the entry locked)
        if (!check_due) return;
        entry->checking = false;
        entry->next_check = entry->uses + kCheckInterval;
    };

    std::optional<std::vector<StageResourcePlan>> answer;
    std::size_t answer_nonzero = 0;
    std::uint64_t answer_skipped = 0;   // (a fresh evaluation's passes the settle extrapolation skipped)
    bool answer_traced = false;   // (the memo's answer was a full trace's: PlanBook::Answer::traced)
    std::shared_ptr<const PlanVariant> used;
    std::size_t used_index = 0;
    Signature used_signature;
    // (a due check skips the memo: it checks what a variant answers now)
    if (auto memo = check_due ? std::nullopt : cache.memo(answer_key);
        memo && memo->generation == generation && !(entry && run_verify_withdrawn(*entry, memo->plans))) {
        answer = std::move(memo->plans);
        answer_nonzero = memo->nonzero;
        answer_traced = memo->traced;
    }

    if (PlanNoTraceScope::active()) {
        // (the memo only: a variant's evaluation prepares operators, slow, and its answer may want
        // verification; a plan worker's build is what answers otherwise, Stage::resource_plans_for_inputs)
        if (!answer) return unbuilt(request, memo_key, log, generation, cache.unshared(memo_key));
        log("memo");
        return finished(request, std::move(*answer), AnswerKind{generation, answer_traced});
    }
    std::size_t variants_seen = 0;
    std::string refusals;   // (the variants' first two refusals: the outcome line's reason)
    // Every variant's refusal, the same cause once with the variants that gave it: why a new variant is made
    // (VariantState::created_by), which the limit's message lists.
    std::vector<std::pair<std::string, std::vector<std::size_t>>> causes;
    if (!answer) {
        std::vector<VariantState> variants;
        {
            std::lock_guard lock(entry->mu);
            variants = entry->variants;
        }
        variants_seen = variants.size();
        const auto evaluating = std::chrono::steady_clock::now();
        const auto prepared_before = operator_preparation_ms();   // (preparation is reported apart)
        auto timing_key = std::pair{request.key.family(), request.key.op()};   // (made before mu_ is taken)
        for (std::size_t i = 0; i < variants.size() && !answer; ++i) {
            EvaluationResult r;
            const auto variant_prepared_before = operator_preparation_ms();   // (this variant's alone: its phases)
            try {
                r = variants[i].variant->evaluate(request.bindings, request.key.cuda_index());
            } catch (const std::exception& e) {
                // (this job only: a full trace answers it; a variant is discarded by R4, never by a throw)
                spdlog::warn("[plan] family={} op={} cuda={} {}: variant {} not used: {}", request.key.family(),
                             request.key.op(), request.key.cuda_index(), request.detail, i, e.what());
                continue;
            }
            if (!r.applies) {
                // (a failed guard with the code that took it: plan_eval_bench --guards prints its text)
                const auto where = r.failed_guard ? variants[i].variant->guard_where(*r.failed_guard) : std::string();
                {
                    // (a guard's number is its variant's own: the site is what two variants share)
                    auto cause = r.failed_guard && !where.empty() ? "a guard at " + where : r.reason.substr(0, 120);
                    const auto known = std::find_if(causes.begin(), causes.end(), [&](const auto& c) { return c.first == cause; });
                    if (known == causes.end()) causes.push_back({std::move(cause), {i + 1}});
                    else known->second.push_back(i + 1);
                }
                // (the first two refusals, for the outcome line's reason)
                if (i < 2) refusals += fmt::format("{}variant {}: {}{}", refusals.empty() ? "" : "; ", i + 1,
                                                   r.reason.substr(0, 120),
                                                   r.failed_guard && !variants[i].variant->guard_where(*r.failed_guard).empty()
                                                       ? " at " + variants[i].variant->guard_where(*r.failed_guard)
                                                       : std::string());
                continue;
            }
            const auto preparing = operator_preparation_ms() - prepared_before;
            const auto ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - evaluating)
                                .count() - preparing;
            {
                std::lock_guard lock(cache.mu_);
                ++cache.stats_.evaluations;
                auto& record = cache.op_records_[timing_key];
                record.answered.add(ms);
                evaluation_ms = std::max(0.0, ms);
                evaluated_variant = i;
                evaluated_of = variants.size();
                if (preparing > 0) record.preparation.add(preparing);
                // (by phase; the uses' phase without the preparation, which is reported apart)
                auto phases = r.phase_ms;
                phases[1] = std::max(0.0, phases[1] - (operator_preparation_ms() - variant_prepared_before));
                for (std::size_t p = 0; p < phases.size(); ++p) record.phase_total[p] += phases[p];
                ++record.phase_count;
                record.replay_bodies += r.replay_bodies;
                record.replay_ops += r.replay_ops;
                record.replay_skipped += r.replay_skipped;
                record.replay_reused += r.replay_reused;
                record.replay_cycled += r.replay_cycled;
            }
            answer = std::move(r.plans);
            answer_nonzero = r.nonzero_allocations;
            answer_skipped = r.replay_skipped;
            used = variants[i].variant;
            // (E23 step 9: each plan whose draft names a capturing simulation carries where its offsets come from)
            attach_stage_offsets(*answer, *answer, used, request.bindings, request.key.cuda_index(), answer_key,
                                 request.key.text(), std::string(request.key.family()), std::string(request.key.op()));
            used_index = i;
            used_signature = std::move(r.signature);
        }
        if (!answer && !variants.empty()) {
            const auto preparing = operator_preparation_ms() - prepared_before;
            const auto ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - evaluating)
                                .count() - preparing;
            std::lock_guard lock(cache.mu_);
            auto& record = cache.op_records_[timing_key];
            record.unanswered.add(ms);
            if (preparing > 0) record.preparation.add(preparing);
        }
    }

    // A full trace: no variant applies, R3 asks for verification, or the periodic check is due.
    R3Gap verify;   // (why this answer is verified by a full trace; none when it is not)
    if (answer && used) {
        std::lock_guard lock(entry->mu);
        try {
            if (used_index < entry->variants.size() && entry->variants[used_index].variant == used)
                verify = r3_missing(entry->variants[used_index], used_signature, request.bindings, used->pool());
            else
                verify = {TraceReason::VariantReplaced, ""};
        } catch (const std::exception& e) {
            // (a verification state that cannot be read asks for verification: the full trace below)
            verify = {TraceReason::R3Unreadable, e.what()};
        } catch (...) {
            end_check();   // (anything else is not ours to recover from: the check this call holds ends)
            throw;
        }
    }
    // E38: R3's gap left to the run. A symbol's range, a division entry or a loop count class not yet verified
    // asks a full trace for what the run itself checks: every allocation the program makes, at its size, matched
    // against this answer's offsets (StageCursor, region_verdict). Where run_verifiable allows it the answer goes
    // without the trace, and its run's verdict, read when the stage ends (settle_run_verification), enters the
    // bindings in the variant's R3 state or counts a run miss, after which the variant traces as before. Only an
    // answer a run will check: one plan (its run is the one that verifies; a variant's R3 state covers every
    // alternative it plans) whose offsets make a cursor (an execution pool, the source's own figure: StageOffsetsRun)
    // -- and never a coverage probe's, which no stage runs. A periodic check keeps its trace.
    std::shared_ptr<const RunVerification> run_verify;
    if (!verify.empty() && !check_due && !PlanProbeScope::current() && answer && answer->size() == 1 &&
        (*answer)[0].offsets && (*answer)[0].offsets->pool_bytes != 0 && (*answer)[0].workspace_reuse_bytes != 0 &&
        (*answer)[0].offsets->workspace_reuse_bytes == (*answer)[0].workspace_reuse_bytes) {
        bool allowed = false;
        {
            std::lock_guard lock(entry->mu);
            allowed = used_index < entry->variants.size() && entry->variants[used_index].variant == used &&
                      run_verifiable(entry->variants[used_index], verify);
        }
        if (allowed) {
            run_verify = std::make_shared<const RunVerification>(RunVerification{request.bindings, used_signature});
            auto source = std::make_shared<StageOffsetsSource>(*(*answer)[0].offsets);
            source->run_verify = run_verify;
            (*answer)[0].offsets = std::move(source);
            trace_reason = said_reason(std::string(word_of(kTraceReasonWords, *verify.kind)) +
                                       (verify.why.empty() ? "" : ": " + verify.why));
            verify = {};
        }
    }
    // The settle check (E19): a fresh answer whose replay skipped passes by the settle extrapolation (a fit of
    // the pool's rise over the last periods, Replay::settled) is replayed again with every pass run; the two must
    // agree as R4 agrees a template with a trace. R3 covers a value inside its verified range (two values), so
    // the fit's answer at that value is otherwise checked only by the periodic check: this checks it at every
    // value's first answer (once per memo key: later uses take the memo), with no trace. A difference asks for
    // the full trace below, whose R4 then discards the variant (the trace and the unskipped replay agree) or
    // finds the trace's answer differs too. Either way the variant is discarded (settle_diff: after the trace, or
    // where the trace fails): a template whose two replays disagree, or whose unskipped replay does not apply
    // where its skipping one did, is a defect whichever the trace sides with, and kept it would repeat this
    // check, a trace and the error at every new value of its range. An unskipped replay that THREW proves nothing
    // of the template (a variant is discarded by a comparison, never by a throw: an allocation or a preparation
    // can fail for the card's reasons): it asks for the trace, whose R4 decides, and is said and counted.
    std::optional<std::vector<StageResourcePlan>> unskipped;   // (a differing settle check's every-pass answer)
    std::string settle_diff;   // (a proven disagreement: discards the variant)
    // The same every-pass replay checks the answer's static offsets (E23 ALGORITHM 8 step 5): on every settle check,
    // which replays every pass anyway, and once per variant besides (its first fresh answer: claim_offset_check),
    // so an answer that skipped nothing pays it once a variant, not once a size. A measurement until the run takes
    // the offsets (E23 step 9): its defect is counted and said, never a reason to trace or discard.
    const bool settle_due = answer_skipped > 0;
    const bool may_check = answer && used && verify.empty() && !check_due;
    // (a settle check takes the claim too: its replay is the variant's check, not one more before its first
    //  answer that skipped nothing)
    const bool offset_claimed = may_check && used->claim_offset_check();
    if (may_check && (settle_due || offset_claimed)) {
        const auto settling = std::chrono::steady_clock::now();
        const auto prepared_before = operator_preparation_ms();
        std::string threw;
        bool refused = false;
        std::vector<OffsetReading> offsets;
        std::string offset_error;
        bool replay_applied = false;
        bool evaluated = false;   // (the replay returned: its offsets stand whatever the settle comparison does)
        double replay_ms = 0;   // (the every-pass replay alone, operator preparation apart: the offsets' cost)
        try {
            auto full = used->evaluate(request.bindings, request.key.cuda_index(), nullptr, nullptr, false, false,
                                       true);
            replay_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - settling).count() -
                        (operator_preparation_ms() - prepared_before);
            offsets = std::move(full.offsets);
            offset_error = std::move(full.offset_error);
            replay_applied = full.applies;
            evaluated = true;
            if (settle_due) {
                refused = !full.applies;
                auto diff = refused ? "the unskipped replay does not apply: " + full.reason
                                    : compare_plans(*answer, full.plans, answer_nonzero, full.nonzero_allocations,
                                                    PlanComparison{"skipping replay", "unskipped replay",
                                                                   kTemplateToleranceBytes});
                if (!refused && !diff.empty()) unskipped = full.plans;
                settle_diff = std::move(diff);   // (set last: a throw above leaves no verdict, only `threw`)
            }
        } catch (const std::exception& e) {
            threw = e.what();
        }
        // (the replay's own time: operator preparation apart, as `answered` has it)
        const auto ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - settling).count() -
                        (operator_preparation_ms() - prepared_before);
        bool offset_said = false, failed_said = false;
        {
            std::lock_guard lock(cache.mu_);
            auto& record = cache.op_records_[{request.key.family(), request.key.op()}];
            if (settle_due) {
                ++cache.stats_.settle_checks;
                if (!threw.empty()) ++cache.stats_.settle_errors;
                else if (refused) ++cache.stats_.settle_refusals;
                else if (!settle_diff.empty()) ++cache.stats_.settle_differences;
                record.settle.add(std::max(0.0, ms));
            }
            // (a check: an evaluation that placed instances or found the offsets defective; one that planned no
            //  simulation checked nothing and is not counted)
            // (an offsets-only replay that threw or did not apply where the answer did: a failed check, counted and
            //  said at the op's first and each doubling)
            if ((!settle_due || offset_claimed) && (!evaluated || !replay_applied)) {
                const auto n = ++record.offsets.failed;
                failed_said = (n & (n - 1)) == 0;
            }
            if (evaluated && replay_applied && (!offsets.empty() || !offset_error.empty())) {
                ++cache.stats_.offset_checks;
                ++record.offsets.checks;
                record.offsets.ms += std::max(0.0, replay_ms);
                for (const auto& o : offsets) {
                    record.offsets.region += static_cast<double>(o.region);
                    record.offsets.pool += static_cast<double>(o.pool);
                    record.offsets.peak += static_cast<double>(o.peak);
                    record.offsets.plan_ms += o.plan_ms;
                    record.offsets.rules += static_cast<double>(o.rules);
                }
                if (!offset_error.empty()) {
                    ++cache.stats_.offset_errors;
                    // (said at the op's first defect, then each time its count doubles)
                    const auto n = ++record.offsets.errors;
                    offset_said = (n & (n - 1)) == 0;
                }
            }
        }
        // (a variant's one check whose replay threw or did not apply is given back: its next fresh answer checks;
        //  a variant with no capturing simulation has nothing to check, and keeps its claim)
        if (offset_claimed && (!evaluated || !replay_applied)) used->release_offset_check();
        // (E23's measurement, one line a check: the region against the true live peak and the pool, and where the
        //  region goes; a check runs once a variant and at settle checks)
        // (only for a counted check: a replay that did not apply measured nothing; a defective one says so, its
        //  peak partial, the checker stopping at its first defect)
        if (evaluated && replay_applied)
            for (const auto& o : offsets)
                spdlog::info("[plan-offsets] family={} op={} cuda={} sim={} region_mib={:.1f} live_peak_mib={:.1f} "
                             "pool_mib={:.1f} instances={} plan_ms={:.2f} rules={}{} {}", request.key.family(),
                             request.key.op(), request.key.cuda_index(), o.sim,
                             static_cast<double>(o.region) / 1048576.0, static_cast<double>(o.peak) / 1048576.0,
                             static_cast<double>(o.pool) / 1048576.0, o.checked, o.plan_ms, o.rules,
                             offset_error.empty() ? "" : " defective", o.layout);
        if (offset_said)
            spdlog::warn("[plan] family={} op={} cuda={} {}: the static offset plan is defective (E23, measured, not "
                         "used): {}", request.key.family(), request.key.op(), request.key.cuda_index(),
                         request.detail, bounded_text(offset_error, 400));
        if (failed_said)
            // (no settle verdict was asked: the answer stands; the offsets could not be checked)
            spdlog::warn("[plan] family={} op={} cuda={} {}: the offsets' every-pass replay {}: not checked",
                         request.key.family(), request.key.op(), request.key.cuda_index(), request.detail,
                         !threw.empty() ? "threw (" + bounded_text(threw, 400) + ")"
                                        : std::string("does not apply where the answer did"));
        if (!settle_due) threw.clear();
        if (!settle_diff.empty()) {
            settle_diff += " (" + std::to_string(answer_skipped) + " passes skipped)";
            verify = {TraceReason::SettleCheck, settle_diff};   // (said once, by the discard that follows)
        } else if (!threw.empty()) {
            verify = {TraceReason::SettleCheckCouldNotReplay, threw};
            spdlog::warn("[plan] family={} op={} cuda={} {}: the settle check's unskipped replay threw ({}): the full "
                         "trace verifies this answer", request.key.family(), request.key.op(),
                         request.key.cuda_index(), request.detail, bounded_text(threw, 400));
        }
    }
    if (!answer || !verify.empty() || check_due) {
        // (the reason's kind, set where it was found: a due check that also lacks R3 coverage is counted as the
        //  coverage, one trace serving both)
        const auto trace_kind = !answer ? (variants_seen ? TraceReason::NoVariantApplies : TraceReason::NoVariantYet)
                              : !verify.empty() ? *verify.kind
                              : TraceReason::PeriodicCheck;
        const std::string kind_word(word_of(kTraceReasonWords, trace_kind));
        trace_reason = !verify.empty() && !verify.why.empty() ? kind_word + ": " + verify.why
                     : !answer && !refusals.empty() ? kind_word + ": " + refusals
                     : kind_word;
        trace_reason = said_reason(std::move(trace_reason));
        std::shared_ptr<const Traced> traced_ptr;
        // One flight per card MODEL and bindings (the template's key holds the model, not the card): identical
        // cards asked at the same moment trace once. A card that waited for another's flight takes the variant
        // and the trace's numbers, which are its own too, but not the plans: those hold operators prepared for
        // the tracing device. Its plans are the new variant evaluated here, when that agrees with the trace
        // (the variant's self-check, on this card); with no variant, or one that does not, it traces itself.
        // A flight that threw proves nothing of the key and nothing for a waiter: each waiter traces itself.
        std::optional<std::vector<StageResourcePlan>> own_plans;
        std::size_t own_nonzero = 0;
        try {
            const std::function<Traced()> own_trace = [&] {
                cache.count_trace(request, trace_kind);
                return template_trace(request);
            };
            bool built = false;
            try {
                traced_ptr = std::make_shared<const Traced>(
                    cache.once<Traced>(cache.trace_flights, key + ";" + bindings_text(request.bindings), own_trace,
                                       &built));
            } catch (...) {
                if (built) throw;
                traced_ptr = std::make_shared<const Traced>(own_trace());
            }
            if (traced_ptr->cuda != request.key.cuda_index()) {
                bool evaluated = false;
                if (traced_ptr->variant) {
                    try {
                        auto here = traced_ptr->variant->evaluate(request.bindings, request.key.cuda_index());
                        if (here.applies && compare_plans(here.plans, traced_ptr->plans, here.nonzero_allocations,
                                                          traced_ptr->nonzero).empty()) {
                            own_plans = std::move(here.plans);
                            own_nonzero = here.nonzero_allocations;
                            evaluated = true;
                        }
                    } catch (const std::exception&) {   // (its own trace says what is wrong, if anything is)
                    }
                }
                if (!evaluated) traced_ptr = std::make_shared<const Traced>(own_trace());
            }
        } catch (const std::exception& e) {
            auto served_generation = generation;
            {
                std::lock_guard lock(entry->mu);
                end_check();
                // (the settle check's disagreement is proven without the trace: the variant is discarded here too)
                if (!settle_diff.empty() && entry->generation == generation && !entry->exact_only) {
                    discard_template(*entry, request, DiscardReason::SettleCheck, settle_diff);
                    served_generation = entry->generation;
                }
            }
            // (a check or verification that could not trace leaves the job its template answer; after a settle
            //  check that differed, the unskipped replay's: every pass run, no extrapolation; after one whose
            //  unskipped replay did not apply there is no answer to trust, as where no variant answered: the
            //  trace's failure is the job's)
            if (unskipped) answer = std::move(unskipped);
            else if (!settle_diff.empty()) answer.reset();
            if (!answer) throw;
            // (a build made ahead, or a coverage probe, whose trace met unprepared weights: nothing unverified is
            //  answered or remembered for it, and no warning; its caller asks again (scheduler_driver: the ahead
            //  build when the stage is ready, the probe's sizes as `not_prepared`; end_word's "unprepared"). A
            //  periodic check due on it is released (end_check above) and runs on a later request.)
            if ((PlanAheadScope::active() || PlanProbeScope::current()) &&
                dynamic_cast<const PlannedBeforePreparation*>(&e))
                throw;
            spdlog::warn("[plan] family={} op={} cuda={} {}: the full trace for {} failed: {}", request.key.family(),
                         request.key.op(), request.key.cuda_index(), request.detail,
                         check_due ? "the periodic check" : "verification", e.what());
            // (its own outcome word: the template's answer, its trace failed -- counted and on the [stage-plan] line)
            log("template+trace-failed");
            return finished(request, std::move(*answer), AnswerKind{served_generation, false});
        }
        const auto& traced = *traced_ptr;

        // A new variant's self-check, evaluated before the entry is locked (operator preparation is slow).
        EvaluationResult fresh;
        std::string fresh_diff;
        if (!answer && traced.variant) {
            try {
                fresh = traced.variant->evaluate(request.bindings, request.key.cuda_index());
                fresh_diff = !fresh.applies ? "the new variant does not apply to its own job: " + fresh.reason +
                                                  (fresh.failed_guard ? " (" + traced.variant->guard_text(*fresh.failed_guard) + ")"
                                                                      : std::string())
                                            : compare_plans(fresh.plans, traced.plans, fresh.nonzero_allocations, traced.nonzero);
            } catch (const std::exception& e) {
                fresh_diff = std::string("the new variant's evaluation threw: ") + e.what();
            }
        }
        // Variants another job added meanwhile: when one serves these bindings, no new variant is added.
        bool served_meanwhile = false;
        if (!answer && traced.variant && fresh_diff.empty()) {
            std::vector<VariantState> added;
            {
                std::lock_guard lock(entry->mu);
                if (entry->variants.size() > variants_seen)
                    added.assign(entry->variants.begin() + static_cast<std::ptrdiff_t>(variants_seen), entry->variants.end());
            }
            for (const auto& v : added) {
                try {
                    if (v.variant->evaluate(request.bindings, request.key.cuda_index()).applies) served_meanwhile = true;
                } catch (const std::exception&) {
                }
            }
        }

        // R4: the template's answer against the trace (a pure comparison, made before the lock so that a failure
        // can be explained outside it: the variant used and the trace's own replayed side by side, which
        // prepares operators).
        // (anything thrown here still ends a due check, as the trace's failure above does)
        std::string r4_diff, replays;
        bool settle_only = false;   // (r4_diff is the settle check's, R4 itself agreeing)
        try {
            if (answer) r4_diff = compare_plans(*answer, traced.plans, answer_nonzero, traced.nonzero);
            // (the settle check's disagreement discards the variant as R4's does, the trace answering the job; its
            //  discard is named apart, and R4's side-by-side replays explain nothing of it: they agree)
            settle_only = r4_diff.empty() && !settle_diff.empty();
            if (settle_only) r4_diff = settle_diff;
            bool still_current = false;
            if (!r4_diff.empty() && !settle_only && used && traced.variant) {
                std::lock_guard lock(entry->mu);
                still_current = entry->generation == generation && !entry->exact_only;
            }
            // (not for a template another job has discarded meanwhile: its discard says nothing more)
            if (still_current) {
                try {
                    std::vector<ReplayAllocation> template_record, trace_record;
                    std::vector<UseWork> template_uses, trace_uses;
                    // (settle false on both: the settle extrapolation skips settled middle passes even with a
                    //  record, so a skipping side's record would lack their allocations and misplace the first
                    //  difference. Both sides are then the exact program: a difference made by the skip alone is the
                    //  settle check's to name (settle_diff, E19), not this diagnosis')
                    (void)used->evaluate(request.bindings, request.key.cuda_index(), &template_record, &template_uses,
                                         /*settle=*/false);
                    const auto retraced = traced.variant->evaluate(request.bindings, request.key.cuda_index(),
                                                                   &trace_record, &trace_uses, /*settle=*/false);
                    // (each part bounded alone, so a long byte diagnosis never crowds out the work one)
                    const auto bytes = bounded_text(diagnose_replays(*used, template_record, *traced.variant, trace_record), 800);
                    // (bytes that agree with work that does not: which operator uses carry the difference)
                    const auto uses = bounded_text(diagnose_use_work(std::move(template_uses), std::move(trace_uses)), 700);
                    std::string work;   // (the per-alternative report: its own bound, after the uses')
                    // (and the work no use carries: each side's baseline, the trace's compute outside its uses, kept
                    //  as a constant of the traced size; and the trace's own variant evaluated against the trace,
                    //  for a difference the trace-to-variant step made)
                    const auto& td = used->drafts();
                    const auto& vd = traced.variant->drafts();
                    // (each work field R4 compares, where it differs: the value, then the baseline in brackets)
                    const auto field = [](std::string_view name, double a, double a_base, double t,
                                          std::optional<double> v, double v_base) {
                        return fmt::format("{} template {:.0f} [{:.0f}], trace {:.0f}, the trace's variant {} [{:.0f}]",
                                           name, a, a_base, t, v ? fmt::format("{:.0f}", *v) : std::string("n/a"),
                                           v_base);
                    };
                    for (std::size_t k = 0; k < answer->size() && k < traced.plans.size() && k < 4; ++k) {
                        const auto& a = (*answer)[k];
                        const auto& t = traced.plans[k];
                        const PlanDraft* ad = k < td.size() ? &td[k] : nullptr;
                        const PlanDraft* vdk = k < vd.size() ? &vd[k] : nullptr;
                        const StageResourcePlan* v = retraced.applies && k < retraced.plans.size() ? &retraced.plans[k]
                                                                                                    : nullptr;
                        std::string parts;
                        const auto add = [&](std::string text) { parts += (parts.empty() ? "" : ", ") + std::move(text); };
                        if (a.operator_invocations != t.operator_invocations)
                            add(field("invocations", static_cast<double>(a.operator_invocations),
                                      ad ? static_cast<double>(ad->plan.operator_invocations -
                                                               std::min(ad->plan.operator_invocations,
                                                                        ad->traced_use_invocations)) : 0.0,
                                      static_cast<double>(t.operator_invocations),
                                      v ? std::optional<double>(static_cast<double>(v->operator_invocations)) : std::nullopt,
                                      vdk ? static_cast<double>(vdk->plan.operator_invocations -
                                                                std::min(vdk->plan.operator_invocations,
                                                                         vdk->traced_use_invocations)) : 0.0));
                        if (work_differs(a.compute_operations, t.compute_operations))
                            add(field("compute", a.compute_operations,
                                      ad ? ad->plan.compute_operations - ad->traced_use_compute : 0.0,
                                      t.compute_operations,
                                      v ? std::optional<double>(v->compute_operations) : std::nullopt,
                                      vdk ? vdk->plan.compute_operations - vdk->traced_use_compute : 0.0));
                        if (a.once_operator_invocations != t.once_operator_invocations)
                            add(field("once invocations", static_cast<double>(a.once_operator_invocations),
                                      ad ? static_cast<double>(ad->plan.once_operator_invocations -
                                                               std::min(ad->plan.once_operator_invocations,
                                                                        ad->traced_once_use_invocations)) : 0.0,
                                      static_cast<double>(t.once_operator_invocations),
                                      v ? std::optional<double>(static_cast<double>(v->once_operator_invocations))
                                        : std::nullopt,
                                      vdk ? static_cast<double>(vdk->plan.once_operator_invocations -
                                                                std::min(vdk->plan.once_operator_invocations,
                                                                         vdk->traced_once_use_invocations)) : 0.0));
                        if (work_differs(a.once_compute_operations, t.once_compute_operations))
                            add(field("once compute", a.once_compute_operations,
                                      ad ? ad->plan.once_compute_operations - ad->traced_once_use_compute : 0.0,
                                      t.once_compute_operations,
                                      v ? std::optional<double>(v->once_compute_operations) : std::nullopt,
                                      vdk ? vdk->plan.once_compute_operations - vdk->traced_once_use_compute : 0.0));
                        if (!parts.empty())
                            work += fmt::format("{}alternative {}: {}", work.empty() ? "" : "; ", k, parts);
                    }
                    // (bounded: the reason is logged and kept in the store)
                    work = bounded_text(std::move(work), 700);
                    // (at most 3 x 703 bytes and two separators: about 2.1 KB)
                    for (const std::string& part : {bytes, uses, work})
                        if (!part.empty()) replays += (replays.empty() ? "" : "; ") + part;
                } catch (const std::exception& e) {
                    replays = bounded_text(std::string("the replays could not be compared: ") + e.what(), 400);
                }
            }
        } catch (...) {
            std::lock_guard lock(entry->mu);
            end_check();
            throw;
        }
        std::lock_guard lock(entry->mu);
        end_check();
        // (one flight serves every card and job that asked together: its variant, the same object, is added
        //  by the first of them only; audit 2.4-1 F4)
        if (traced.variant && std::ranges::any_of(entry->variants, [&](const VariantState& state) {
                return state.variant == traced.variant;
            }))
            served_meanwhile = true;
        if (entry->generation != generation || entry->exact_only) {
            // (discarded meanwhile)
        } else if (answer) {
            const auto& diff = r4_diff;
            if (!diff.empty()) {
                // (a settle disagreement is named as one, R4's own difference beside it when the trace differs too)
                const auto reason = !settle_diff.empty() ? DiscardReason::SettleCheck
                                  : check_due ? DiscardReason::PeriodicCheck : DiscardReason::Verification;
                discard_template(*entry, request, reason,
                                 (!settle_diff.empty() ? settle_diff + (settle_only ? "" : "; and against the trace: ")
                                                       : std::string()) +
                                     (settle_only ? "" : diff) +
                                     (replays.empty() ? "" : " [replays: " + replays + "]"));
            } else if (used && used_index < entry->variants.size() && entry->variants[used_index].variant == used) {
                r3_pass(entry->variants[used_index], used_signature, request.bindings);
                persist(*entry, key);
            }
        } else if (!traced.variant) {
            discard_template(*entry, request,
                             traced.by_design ? DiscardReason::ExactByDesign : DiscardReason::NoTemplate,
                             traced.reason);
        } else if (served_meanwhile) {
            // (the variant another job added serves these bindings; its verification follows on later jobs)
        } else if (!fresh_diff.empty()) {
            discard_template(*entry, request, DiscardReason::SelfCheck, fresh_diff);
        } else if (const auto made_for = [&] {
                       // (the newest variants' causes first: what the earlier variants did not already split on;
                       // cut at a cause's end, never inside one)
                       std::string text;
                       for (auto c = causes.rbegin(); c != causes.rend(); ++c) {
                           std::string who;
                           for (const auto v : c->second) who += (who.empty() ? "" : ", ") + std::to_string(v);
                           auto part = fmt::format("{}{} (variant{} {})", text.empty() ? "" : "; ", c->first,
                                                   c->second.size() == 1 ? "" : "s", who);
                           if (text.size() + part.size() > kCreatedByLimit) {
                               if (text.empty()) text = utf8_prefix(std::move(part), kCreatedByLimit);
                               break;
                           }
                           text += part;
                       }
                       return text.empty() ? std::string("no variant refused it: the variants were made meanwhile") : text;
                   }();
                   entry->variants.size() >= kMaxVariants) {
            // (what each variant was made for: a size frozen to a value shows as one guard site again and
            // again, a real split as its loop or its site)
            std::string split;
            for (std::size_t i = 1; i < entry->variants.size(); ++i)
                split += fmt::format("{}{}: {}", split.empty() ? "" : "; ", i + 1, entry->variants[i].created_by);
            discard_template(*entry, request, DiscardReason::VariantLimit,
                             fmt::format("variant {} (the limit is {}); the variants split on: {}; {}: {}",
                                         entry->variants.size() + 1, kMaxVariants, split, entry->variants.size() + 1,
                                         made_for));
        } else {
            auto state = variant_state(traced.variant, entry->variants.empty() ? std::string("first") : made_for);
            r3_pass(state, fresh.signature, request.bindings);
            entry->variants.push_back(std::move(state));
            persist(*entry, key);
        }
        // (what this card is served: the trace's plans, or where another card traced, the variant's here)
        auto served = own_plans ? *own_plans : traced.plans;
        const bool served_traced = !own_plans;
        // (E23 step 9: the variant whose evaluation these plans are, where one is -- this card's evaluation of the
        //  trace's variant, the variant R4 just agreed, or the trace's own new variant that agreed with its trace --
        //  gives their offsets' source; a trace no variant agrees with gives none)
        //  (the source keeps that evaluation's own workspace figure: a trace's plans within R4's tolerance of it
        //  differ, and 9h's check then gives them no offsets)
        std::shared_ptr<const PlanVariant> served_variant;
        const std::vector<StageResourcePlan>* evaluated = nullptr;
        if (own_plans) {
            served_variant = traced_ptr->variant;
            evaluated = &*own_plans;
        } else if (answer && r4_diff.empty()) {
            served_variant = used;
            evaluated = &*answer;
        } else if (traced.variant && fresh.applies && fresh_diff.empty()) {
            served_variant = traced.variant;
            evaluated = &fresh.plans;
        }
        if (evaluated)
            attach_stage_offsets(served, *evaluated, served_variant, request.bindings, request.key.cuda_index(),
                                 memo_key, request.key.text(), std::string(request.key.family()),
                                 std::string(request.key.op()));
        else
            for (auto& plan : served) plan.drop_offsets();
        const std::string_view traced_word =
            answer ? (check_due ? "template+check" : "template+verify") : own_plans ? "trace-shared" : "trace";
        if (request.memoize) {
            cache.remember(memo_key, Memo{entry->generation, answered_as(served, traced_word),
                                          own_plans ? own_nonzero : traced.nonzero, served_traced});
            // Where unread symbols leave the key (recomputed: this trace's verification may have just starred one),
            // the variant's answer R4 just passed serves their every value; the trace's plans are this binding's
            // alone. (A new variant has one verified value of each symbol, so it stars nothing a store could serve.)
            if (answer && r4_diff.empty() && entry->generation == generation && !entry->exact_only) {
                const auto shared_key = templated_memo_key(request, entry->variants);
                if (shared_key != memo_key)
                    cache.remember(shared_key, Memo{generation, answered_as(*answer, traced_word), answer_nonzero,
                                                    false});
            }
        }
        log(traced_word);
        return finished(request, std::move(served), AnswerKind{entry->generation, served_traced});
    }
    const std::string_view word = !used ? "memo" : run_verify ? "template+run-verify" : "template";
    if (used && request.memoize)
        cache.remember(answer_key, Memo{generation, answered_as(*answer, word), answer_nonzero, false});
    if (run_verify) {
        std::lock_guard lock(cache.mu_);
        ++cache.stats_.run_verify_answers;
    }
    log(word);
    return finished(request, std::move(*answer), AnswerKind{generation, answer_traced});   // (false for a variant's)
}

}  // namespace

// ---- plan_each: several requests at once ------------------------------------------------------------------

PlanTaskGroup::PlanTaskGroup(std::vector<std::function<void(bool)>> tasks) : tasks_(std::move(tasks)) {}
void PlanTaskGroup::work(bool pooled) {
    for (;;) {
        const auto index = next_.fetch_add(1, std::memory_order_relaxed);
        if (index >= tasks_.size()) return;
        // (a task keeps its own failure, FanoutAnswer::error; whatever else it throws ends here, or the
        //  group would never end and its asker's frame be unwound under the pool's threads)
        try {
            tasks_[index](pooled);
        } catch (...) {
        }
        std::lock_guard lock(mu_);
        if (++done_ == tasks_.size()) ended_.notify_all();
    }
}
void PlanTaskGroup::wait() {
    std::unique_lock lock(mu_);
    ended_.wait(lock, [&] { return done_ == tasks_.size(); });
}

namespace {
std::mutex fanout_mu;
std::shared_ptr<const PlanFanout> fanout;   // under fanout_mu

// What a plan_stage call reads of the thread that asked for it, taken there and given to the pool thread
// that answers it. Both are plan workers, so a pool thread differs from the asker only by the scopes the
// asker opened between SchedulerDriver::plan_worker and plan_each; every thread_local of the engine
// (grep thread_local, 2026-12-18) is one of:
//
//  CARRIED (set by the asker around its planner, read under plan_stage):
//   LibTorch's own (grad and inference mode, dispatch keys, the operator observers): at::ThreadLocalState.
//     The asker's PlanStructureScope observer is among them, so the pool thread's scope adds none
//     (PlanStructureScope::Carried).
//   stage_resource_plan.cpp plan_worker                   PlanWorkerScope (a due check may be made here)
//   stage_resource_plan.cpp deferred_checks               DeferredPlanChecks::Carried: the asker's, locked
//   plan_access.cpp current_arrival                       PlanInputArrival::Carried: the asker's stage boundary
//   train_stages.cpp replaying_ahead                      set_ahead_plan_replay
//   stage_resource_plan.cpp plan_ahead                    PlanAheadScope
//   plan_cache.cpp active_probe                           PlanProbeScope
//   train_autograd.cpp deterministic_operators            train::DeterministicScope (a training stage's VAE)
//   vmm_space.cpp DeviceClaim::active_, the CUDA context  its own claim, attach and guard on the request's card
//
//  ITS OWN, MERGED AFTER (the asker's would be written by several threads):
//   stage_resource_plan.cpp plan_book_recording           a book a request, into the asker's in request order
//   lora.cpp active_plan_structure                        a scope a request, its records adopted after the asker's own
//
//  NEVER HERE: plan_no_trace and plan_book_reading (placement reads in order on its own thread).
//
//  SET AND READ INSIDE ONE plan_stage CALL, or inside the request's own trace (nothing to carry):
//   plan_cache.cpp trace_capture; plan_trace.cpp active_trace, recording_state, stashed_shapes,
//   stashed_dims, known, asking_rule, asking_precondition; plan_dim.cpp active_context; plan_template.cpp
//   values_buffer; plan_access.cpp forward_sums, repeat_counts; plan_operator.cpp once_work_depth and
//   preparation_ms (read only as a difference inside one call); meta_operator_plan.cpp active; lora.cpp
//   active_meta_trace, resident_bake_planning, t_plan_mirrors, t_plan_mirror_cast, t_read_factors (opened by
//   the bake planners inside a trace); stage_resource_plan.cpp `known`; shape_module_construction.hpp;
//   host_tensor_allocation.cpp and image_io.cpp (a query's own scope); train_stages.cpp micro_batch_size,
//   train_adapter.hpp, train_dataset.cpp and the rest of train_autograd.cpp (a training step's own scopes,
//   opened inside its trace; a training encode or decode stage does reach plan_each, through the SDXL VAE's
//   planner, under train::DeterministicScope: carried, above); moss_dit.cpp g_adapters and g_rope, regional.cpp, h3_veda.cpp, h3_vdn.cpp,
//   h3_attn_profile.cpp, sdxl_host_blocks.cpp, reduction_plan.cu (a forward's own scopes, opened by the
//   model code a trace runs); kernel_tuning.cpp, sdxl_fp8_gemm.cu, gemma4_engine.cpp, s3_dit.cpp (caches a
//   thread keeps for itself).
//
//  NOT ON THE PLAN PATH (execution, loading and allocation state; planning allocates on Meta only):
//   stage.cpp t_*, gpu.cpp t_stage_ctx, stage_resource_plan.cpp current_plan (the running stage's),
//   stage_output_fingerprint.cpp, progress.cpp, residency.cpp, model_cache.cpp, model_base.hpp,
//   model_loader_gate.hpp, fbcache.cpp, cuda_allocator.cpp, cuda_arena.cpp, vmm_space.cpp t_execution,
//   t_in_reclaim, t_last_refusal and capture_sensitive_depth, lora.cpp t_bake_mirrors, g_tl_bake,
//   t_bake_device, t_bake_mirror and bounce, fp8_quant, no_init_layers.hpp, main.cpp.
//
// A request whose planner opens another scope around plan_each must add it here; the comparison under
// plan_trace_dir (plan_each) is what shows one that was missed.
struct PlanThreadContext {
    at::ThreadLocalState torch{};
    bool ahead = ahead_plan_replay();
    bool from_forecast = PlanAheadScope::active();   // (planned from phantom inputs: no device memory)
    const PlanProbe* probe = PlanProbeScope::current();   // (a coverage probe's requests: checked as its own)
    // (a deterministic training job's encode and decode stages plan their VAE through plan_each: the
    //  attention geometry reads it)
    bool deterministic = train::DeterministicScope::enabled();
    const fb::PlanInputArrival* arrival = fb::PlanInputArrival::current();
    DeferredPlanChecks* checks = DeferredPlanChecks::current();
    bool structure = PlanStructureScope::current() != nullptr;
    bool tracing = PlanStructureScope::tracing();
    bool recording = PlanBookRecording::current() != nullptr;
};

struct FanoutAnswer {
    std::vector<StageResourcePlan> plans;
    std::exception_ptr error;
    bool pooled = false;
    PlanBook book;                                           // (a pool thread's: what it was answered)
    std::vector<PlanStructureRecord> structure;              // (a pool thread's traces)
    std::vector<CapturedTrace> traced;                       // (a pool thread's full traces, under plan_trace_dir)
};

// One request answered on a pool thread, as the asker would have answered it.
void answer_pooled(const PlanRequest& request, const PlanThreadContext& context, FanoutAnswer& out) {
    const at::ThreadLocalStateGuard torch_state(context.torch);
    const PlanWorkerScope worker;
    struct Ahead {
        explicit Ahead(bool ahead) { set_ahead_plan_replay(ahead); }
        ~Ahead() { set_ahead_plan_replay(false); }   // (a plan worker between tasks: never ahead)
    } const ahead(context.ahead);
    const PlanAheadScope from_forecast(context.from_forecast);
    const PlanProbeScope probing(context.probe);
    const train::DeterministicScope deterministic(context.deterministic);
    const int cuda = request.key.cuda_index();
    auto* arena = fb::FbCudaAllocator::instance().arena(cuda);
    TORCH_CHECK(arena, "plan: a request planned on a pool thread requires a managed physical device");
    auto device_claim = arena->device_claim();
    FB_CHECK_REASON(device_claim, ErrorReason::CardUnavailable, "plan: the request's device is unavailable");
    TORCH_CHECK(attach_cuda_thread(cuda), "plan: could not query the pool thread's CUDA context");
    const c10::cuda::CUDAGuard device(static_cast<c10::DeviceIndex>(cuda));
    C10_CUDA_CHECK(cudaSetDevice(cuda));
    const fb::PlanInputArrival::Carried arrival(context.arrival);
    const DeferredPlanChecks::Carried checks(context.checks);
    std::optional<PlanStructureScope> structure;
    if (context.structure) structure.emplace(PlanStructureScope::Carried{});
    std::optional<PlanBookRecording> recording;
    if (context.recording) recording.emplace(out.book);
    struct Capture {
        explicit Capture(std::vector<CapturedTrace>* into) { trace_capture = into; }
        ~Capture() { trace_capture = nullptr; }
    } const capture(context.tracing ? &out.traced : nullptr);
    struct Records {   // (kept however the request ends: a trace that threw is still in the build's line)
        std::optional<PlanStructureScope>& scope;
        FanoutAnswer& out;
        ~Records() { if (scope) out.structure = scope->release(); }
    } const records{structure, out};
    out.plans = plan_stage(request);
}
}  // namespace

// Whether plan_stage would answer `request` from the memo now (a hint for plan_each: a wrong "no" costs a
// queued group, a wrong "yes" one request answered in turn).
static bool remembered(const PlanRequest& request) {
    auto& cache = Cache::instance();
    if (!request.memoize) return false;
    const auto memo_key = memo_key_of(request);
    const auto kind = request.per_stage ? MemoKind::Stage : !request.templated ? MemoKind::Exact : MemoKind::Templated;
    if (!request.templated) return cache.remembers(memo_key, kind, std::nullopt);
    const auto entry = cache.known_entry(request.key.text());
    if (!entry) return false;
    std::string answer_key;
    std::uint64_t generation = 0;
    {
        std::lock_guard lock(entry->mu);
        if (entry->exact_only) return cache.remembers(memo_key, kind, std::nullopt);
        generation = entry->generation;
        answer_key = templated_memo_key(request, entry->variants);
    }
    return cache.remembers(answer_key, MemoKind::Templated, generation);
}

void remove_plan_fanout(const void* owner) {
    std::lock_guard lock(fanout_mu);
    if (fanout && fanout->owner == owner) fanout.reset();
}

void install_plan_fanout(PlanFanout installed) {
    auto next = installed.submit ? std::make_shared<const PlanFanout>(std::move(installed)) : nullptr;
    std::lock_guard lock(fanout_mu);
    fanout = std::move(next);
}

std::vector<std::vector<StageResourcePlan>> plan_each(const std::vector<PlanRequest>& requests) {
    std::vector<std::vector<StageResourcePlan>> plans(requests.size());
    // (placement only reads, in order on its own thread; a thread that is no plan worker has no pool)
    const bool worker = PlanWorkerScope::active() && !PlanNoTraceScope::active();
    std::shared_ptr<const PlanFanout> pool;
    if (worker && requests.size() > 1) {
        std::lock_guard lock(fanout_mu);
        pool = fanout;
    }
    // (every request remembered: answered here in microseconds; a group would only queue entries and wake
    //  workers for nothing, on every warm build: audit 2.4-1 F5)
    if (pool && std::ranges::all_of(requests, [](const PlanRequest& request) { return remembered(request); }))
        pool.reset();
    if (!pool) {
        for (std::size_t index = 0; index < requests.size(); ++index) {
            plans[index] = plan_stage(requests[index]);
            if (worker) Cache::instance().count_fanout(requests[index], false);
        }
        return plans;
    }
    const PlanThreadContext context;
    std::vector<FanoutAnswer> answers(requests.size());
    std::vector<std::function<void(bool)>> tasks;
    tasks.reserve(requests.size());
    for (std::size_t index = 0; index < requests.size(); ++index)
        tasks.emplace_back([&requests, &context, &answers, index](bool pooled) {
            auto& out = answers[index];
            out.pooled = pooled;
            try {
                if (pooled) answer_pooled(requests[index], context, out);
                else out.plans = plan_stage(requests[index]);
                Cache::instance().count_fanout(requests[index], pooled);
            } catch (...) {
                out.error = std::current_exception();
            }
        });
    const auto group = std::make_shared<PlanTaskGroup>(std::move(tasks));
    // (a submit that throws has handed the group to no thread it did not finish queuing for: those entries
    //  are answered or dropped as any; the asker runs the rest, and waits for every task either way)
    try {
        pool->submit(group, requests.size() - 1);
    } catch (const std::exception& error) {
        spdlog::warn("[plan] a build's requests could not be handed to the plan workers: {}", error.what());
    }
    group->work(false);
    group->wait();   // (every task has ended: nothing of this frame is read by another thread past here)
    if (pool->retire) {
        try { pool->retire(group); } catch (...) {}   // (its entries still queued: nothing left to start)
    }
    auto* const book = PlanBookRecording::current();
    auto* const structure = PlanStructureScope::current();
    for (std::size_t index = 0; index < requests.size(); ++index) {
        auto& out = answers[index];
        if (!out.pooled) continue;
        if (book)
            for (auto& [key, answer] : out.book.answers) book->answers.insert_or_assign(key, std::move(answer));
        // (under plan_trace_dir the traces below are this build's records, and its file's)
        if (structure && !context.tracing) structure->adopt(std::move(out.structure));
        for (const auto& traced : out.traced) {
            // The same request traced again here, where every scope of the asker is live by construction.
            std::string differs;
            try {
                // (made as the pool thread's was: a template trace and an exact one count a repeat's passes
                //  by different rules, plan_repeat, and would differ in work with nothing wrong)
                const auto inline_plans = traced.templated ? template_trace(requests[index]).plans
                                                           : exact_trace(requests[index]);
                constexpr PlanComparison kFanned{"pool thread", "asking thread", 0};
                constexpr PlanComparison kInline{"asking thread", "pool thread", 0};
                differs = compare_plans(traced.plans, inline_plans, 0, 0, kFanned);
                if (differs.empty()) differs = compare_plans(inline_plans, traced.plans, 0, 0, kInline);
            } catch (const std::exception& error) {
                differs = std::string("the asking thread's trace threw: ") + error.what();
            }
            if (!differs.empty())
                spdlog::error("[plan] fanout differs: family={} op={} cuda={} {}: {}", requests[index].key.family(),
                              requests[index].key.op(), requests[index].key.cuda_index(), requests[index].detail,
                              differs);
        }
    }
    for (auto& out : answers)
        if (out.error) std::rethrow_exception(out.error);
    for (std::size_t index = 0; index < requests.size(); ++index) plans[index] = std::move(answers[index].plans);
    return plans;
}

}  // namespace foxburrow::plan
