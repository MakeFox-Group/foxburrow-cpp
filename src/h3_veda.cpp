// h3_veda.cpp — Veda learned sparse attention for the MiniMax-H3 DiT.
// See h3_veda.hpp for the rules; every function here names the reference
// routine it mirrors (veda-sparse/Veda-on-ComfyUI, veda_comfy/core/*.py).
#include "foxburrow/h3_veda.hpp"

#include "foxburrow/safetensors.hpp"
#include "foxburrow/sage_attention.hpp"

#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <mutex>
#include <set>
#include <stdexcept>
#include <system_error>

namespace foxburrow {

namespace {

constexpr const char* kVedaFormat = "miowtion-veda-predictor-v1";

std::runtime_error bundle_error(const std::filesystem::path& path, const std::string& what) {
    return std::runtime_error("veda predictor " + path.filename().string() + ": " + what);
}

// E4M3 (1 sign, 4 exponent, 3 mantissa bits, bias 7, no infinities) -> fp32.
const std::array<float, 256>& e4m3_table() {
    static const std::array<float, 256> table = [] {
        std::array<float, 256> t{};
        for (int b = 0; b < 256; ++b) {
            const int sign = b >> 7, exponent = (b >> 3) & 0xF, mantissa = b & 0x7;
            float v;
            if (exponent == 0) v = std::ldexp(static_cast<float>(mantissa) / 8.0f, -6);
            else if (exponent == 15 && mantissa == 7) v = std::numeric_limits<float>::quiet_NaN();
            else v = std::ldexp(1.0f + static_cast<float>(mantissa) / 8.0f, exponent - 7);
            t[static_cast<std::size_t>(b)] = sign ? -v : v;
        }
        return t;
    }();
    return table;
}

std::size_t element_count(const std::vector<int64_t>& shape) {
    std::size_t n = 1;
    for (const auto d : shape) n *= static_cast<std::size_t>(d);
    return n;
}

// (k_lo, k_hi, frac) with 1 <= k_lo <= k_hi <= n_cols (selection.split_budget).
struct SplitBudget { int64_t k_lo, k_hi; double frac; };
SplitBudget split_budget(double budget, int64_t n_cols) {
    if (budget >= static_cast<double>(n_cols)) return {n_cols, n_cols, 0.0};
    const int64_t k_lo = std::min<int64_t>(std::max<int64_t>(1, static_cast<int64_t>(std::floor(budget))), n_cols);
    // Rounded so that e.g. 2.3 - 2 gives 0.3 and not 0.2999999999999998, which
    // would drop one extra tile every 1 / frac rows.
    double frac = std::min(std::max(budget - static_cast<double>(k_lo), 0.0), 1.0);
    frac = std::round(frac * 1e12) / 1e12;
    return {k_lo, std::min(k_lo + 1, n_cols), frac};
}

// [n_rows] int64: 1 where row r keeps k_hi, i.e. floor((r+1) f) > floor(r f).
// `total` receives how many rows that is.
torch::Tensor bresenham_extra(int64_t n_rows, double frac, torch::Device device, int64_t& total) {
    std::vector<int64_t> extra(static_cast<std::size_t>(n_rows));
    double previous = 0.0;
    total = 0;
    for (int64_t r = 0; r < n_rows; ++r) {
        const double next = std::floor(static_cast<double>(r + 1) * frac);
        extra[static_cast<std::size_t>(r)] = next > previous ? 1 : 0;
        total += extra[static_cast<std::size_t>(r)];
        previous = next;
    }
    return torch::tensor(extra, torch::TensorOptions().dtype(torch::kInt64)).to(device);
}

struct SectionTimer {
    H3VedaCtx& ctx;
    int section;
    std::chrono::steady_clock::time_point start;
    SectionTimer(H3VedaCtx& c, int s) : ctx(c), section(s) {
        if (ctx.profile) { torch::cuda::synchronize(); start = std::chrono::steady_clock::now(); }
    }
    ~SectionTimer() {
        if (!ctx.profile) return;
        torch::cuda::synchronize();
        ctx.section_ms[section] += std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start).count();
    }
};

thread_local H3VedaCtx* g_veda_ctx = nullptr;

}  // namespace

// ---------------------------------------------------------------------------
// Tile shapes (tiling.py)

std::array<int64_t, 3> VedaTileShape::padded_grid(const std::array<int64_t, 3>& grid) const {
    return {(grid[0] + t - 1) / t * t, (grid[1] + h - 1) / h * h, (grid[2] + w - 1) / w * w};
}

int64_t VedaTileShape::num_tiles(const std::array<int64_t, 3>& grid) const {
    const auto p = padded_grid(grid);
    return p[0] * p[1] * p[2] / kVedaTile;
}

VedaTileShape VedaTileShape::parse(const std::string& text) {
    VedaTileShape s;
    char x1 = 0, x2 = 0;
    long long t = 0, h = 0, w = 0;
    if (std::sscanf(text.c_str(), "%lld%c%lld%c%lld", &t, &x1, &h, &x2, &w) != 5 || x1 != 'x' || x2 != 'x')
        throw std::invalid_argument("veda: bad tile shape '" + text + "'");
    s.t = t; s.h = h; s.w = w;
    if (s.t <= 0 || s.h <= 0 || s.w <= 0 || s.t * s.h * s.w != kVedaTile)
        throw std::invalid_argument("veda: tile " + text + " does not hold 128 tokens");
    return s;
}

std::string VedaTileShape::str() const {
    return std::to_string(t) + "x" + std::to_string(h) + "x" + std::to_string(w);
}

std::vector<VedaTileShape> veda_all_shapes() {
    std::vector<VedaTileShape> shapes;
    constexpr int exponent = 7;   // 128 = 2^7
    for (int i = 0; i <= exponent; ++i)
        for (int j = 0; i + j <= exponent; ++j)
            shapes.push_back({int64_t{1} << i, int64_t{1} << j, int64_t{1} << (exponent - i - j)});
    std::sort(shapes.begin(), shapes.end());
    return shapes;
}

VedaTileShape veda_least_padding_shape(const std::array<int64_t, 3>& grid) {
    const auto all = veda_all_shapes();
    std::vector<VedaTileShape> fitting;
    for (const auto& s : all)
        if (s.t <= grid[0] && s.h <= grid[1] && s.w <= grid[2]) fitting.push_back(s);
    const auto& candidates = fitting.empty() ? all : fitting;
    const auto spread = [](const VedaTileShape& s) {
        return static_cast<double>(std::max({s.t, s.h, s.w})) / static_cast<double>(std::min({s.t, s.h, s.w}));
    };
    const VedaTileShape* best = nullptr;
    for (const auto& s : candidates) {
        if (!best) { best = &s; continue; }
        const auto a = std::make_tuple(s.num_tiles(grid), spread(s), s.t, s.h, s.w);
        const auto b = std::make_tuple(best->num_tiles(grid), spread(*best), best->t, best->h, best->w);
        if (a < b) best = &s;
    }
    return *best;
}

// ---------------------------------------------------------------------------
// Budgets and plans (selection.py, plans.py)

double VedaBudget::per_row(int64_t real_tokens, int64_t n_cols) const {
    if (is_tiles) return value;
    const double n_ideal = std::ceil(static_cast<double>(real_tokens) / static_cast<double>(kVedaTile));
    return value * n_ideal * n_ideal / static_cast<double>(n_cols);
}

std::string VedaBudget::str() const {
    char text[64];
    if (is_tiles) std::snprintf(text, sizeof text, "%g tiles", value);
    else std::snprintf(text, sizeof text, "%g%% sparse", 100.0 * (1.0 - std::min(value, 1.0)));
    return text;
}

VedaPlan VedaPlan::transposed() const {
    VedaPlan p;
    p.name = name + "_T";
    p.grid = {grid[0], grid[2], grid[1]};
    for (const auto& s : shapes) p.shapes.push_back(s.transposed());
    p.head_shape = head_shape;
    return p;
}

VedaPlanChoice VedaBundle::select(const std::array<int64_t, 3>& grid) const {
    if (plans.empty()) throw std::logic_error("veda: a predictor bundle needs at least one plan");
    // Nearest aspect ratio, then nearest duration (latent frames), then least
    // padding; the H<->W transposed plans are candidates too and only win when
    // no plan has a closer aspect ratio. The first minimum wins, as in the
    // reference: the bundle's plans in file order, then their mirrors.
    std::vector<VedaPlan> candidates = plans;
    for (const auto& p : plans) candidates.push_back(p.transposed());
    const auto aspect = [](const std::array<int64_t, 3>& g) {
        return static_cast<double>(g[2]) / static_cast<double>(g[1]);
    };
    const double target = std::log(aspect(grid));
    const auto cost = [&](const VedaPlan& p) {
        int64_t padding = 0;
        for (const auto& s : p.shapes) padding += s.num_tiles(grid);
        const double off = std::round(std::fabs(std::log(aspect(p.grid)) - target) * 1000.0) / 1000.0;
        return std::make_tuple(off, std::llabs(p.grid[0] - grid[0]), padding);
    };
    std::size_t best = 0;
    for (std::size_t i = 1; i < candidates.size(); ++i)
        if (cost(candidates[i]) < cost(candidates[best])) best = i;
    VedaPlanChoice choice;
    choice.plan = candidates[best];
    choice.exact = choice.plan.grid == grid;
    const auto describe = [](const std::array<int64_t, 3>& g) {
        return std::to_string(g[2] * 32) + "x" + std::to_string(g[1] * 32) + " x " + std::to_string(g[0]) + " latent frames";
    };
    choice.how = choice.exact ? "trained for this size (" + describe(grid) + ")"
                              : "nearest trained size: " + describe(choice.plan.grid) + " (this video: " + describe(grid) + ")";
    return choice;
}

std::size_t VedaBundle::device_bytes() const {
    std::size_t n = 0;
    for (const auto& t : proj_q) n += static_cast<std::size_t>(t.numel()) * t.element_size();
    for (const auto& t : proj_k) n += static_cast<std::size_t>(t.numel()) * t.element_size();
    return n;
}

namespace {

struct BundleHeader {
    int num_layers = 0, num_heads = 0;
    int64_t head_dim = 0;
    VedaBudget generated, reference;
    std::vector<VedaPlan> plans;
    std::string dtype;
};

BundleHeader read_bundle_header(const std::filesystem::path& path, const SafetensorsFile& file) {
    const auto& metadata = file.metadata();
    const auto get = [&](const char* key) -> const std::string* {
        const auto it = metadata.find(key);
        return it == metadata.end() ? nullptr : &it->second;
    };
    const auto need = [&](const char* key) -> const std::string& {
        const auto* value = get(key);
        if (!value) throw bundle_error(path, std::string("incomplete metadata ('") + key + "')");
        return *value;
    };
    if (const auto* format = get("format"); !format || *format != kVedaFormat)
        throw bundle_error(path, std::string("not a Veda predictor bundle (format '") +
                                 (format ? *format : std::string("none")) + "', expected '" + kVedaFormat + "')");
    BundleHeader h;
    try {
        h.num_layers = std::stoi(need("num_layers"));
        h.num_heads  = std::stoi(need("num_heads"));
        h.head_dim   = std::stoll(need("head_dim"));
    } catch (const std::logic_error& e) {
        throw bundle_error(path, std::string("unreadable metadata (") + e.what() + ")");
    }
    // Bundles before the R2VA release state one `keep_ratio` for both streams;
    // newer ones state `<prefix>_budget_kind` ('ratio' or 'tiles') and
    // `<prefix>_budget_value`.
    const auto budget = [&](const std::string& prefix, const VedaBudget* fallback) {
        const auto* kind = get((prefix + "_budget_kind").c_str());
        if (!kind) {
            if (!fallback) throw bundle_error(path, "incomplete metadata ('" + prefix + "_budget_kind')");
            return *fallback;
        }
        const auto& value = need((prefix + "_budget_value").c_str());
        VedaBudget b;
        try { b.value = std::stod(value); }
        catch (const std::logic_error&) { throw bundle_error(path, prefix + "_budget_value: not a number"); }
        if (*kind == "tiles") b.is_tiles = true;
        else if (*kind == "ratio") b.is_tiles = false;
        else throw bundle_error(path, prefix + "_budget_kind: unknown budget kind '" + *kind + "'");
        if (b.value <= 0.0) throw bundle_error(path, prefix + " budget must be positive");
        return b;
    };
    VedaBudget from_ratio;
    const VedaBudget* fallback = nullptr;
    if (const auto* keep = get("keep_ratio")) {
        try { from_ratio.value = std::stod(*keep); }
        catch (const std::logic_error&) { throw bundle_error(path, "keep_ratio: not a number"); }
        if (from_ratio.value <= 0.0) throw bundle_error(path, "keep_ratio must be positive");
        fallback = &from_ratio;
    }
    h.generated = budget("target", fallback);
    h.reference = budget("ref", &h.generated);
    h.dtype = get("dtype") ? *get("dtype") : std::string("float32");   // bundles before the dtype was recorded are fp32

    nlohmann::ordered_json plans;
    try { plans = nlohmann::ordered_json::parse(need("plans")); }
    catch (const nlohmann::json::exception& e) { throw bundle_error(path, std::string("plans: ") + e.what()); }
    try {
        for (const auto& item : plans.items()) {
            const auto& data = item.value();
            VedaPlan plan;
            plan.name = data.at("geometry").get<std::string>();
            const auto grid = data.at("grid").get<std::vector<int64_t>>();
            if (grid.size() != 3) throw std::invalid_argument("grid is not (T, H, W)");
            plan.grid = {grid[0], grid[1], grid[2]};
            for (const auto& s : data.at("shapes")) plan.shapes.push_back(VedaTileShape::parse(s.get<std::string>()));
            plan.head_shape = data.at("head_shape").get<std::vector<std::vector<int>>>();
            if (static_cast<int>(plan.head_shape.size()) != h.num_layers)
                throw std::invalid_argument("plan " + plan.name + " has " + std::to_string(plan.head_shape.size()) + " layers");
            for (const auto& row : plan.head_shape) {
                if (static_cast<int>(row.size()) != h.num_heads)
                    throw std::invalid_argument("plan " + plan.name + " has a row of " + std::to_string(row.size()) + " heads");
                for (const int index : row)
                    if (index < 0 || index >= static_cast<int>(plan.shapes.size()))
                        throw std::invalid_argument("plan " + plan.name + " names a shape it does not list");
            }
            h.plans.push_back(std::move(plan));
        }
    } catch (const nlohmann::json::exception& e) {
        throw bundle_error(path, std::string("plans: ") + e.what());
    } catch (const std::invalid_argument& e) {
        throw bundle_error(path, std::string("plans: ") + e.what());
    }
    if (h.plans.empty()) throw bundle_error(path, "no tile plans");
    if (h.num_layers <= 0 || h.num_heads <= 0 || h.head_dim <= 0) throw bundle_error(path, "empty geometry");
    return h;
}

}  // namespace

std::size_t VedaBundle::resident_bytes(const std::filesystem::path& path) {
    const auto file = SafetensorsFile::open_header(path);
    const auto h = read_bundle_header(path, *file);
    // Two [H, 3D, D] bf16 projections per layer.
    return static_cast<std::size_t>(h.num_layers) * 2 * static_cast<std::size_t>(h.num_heads) *
           static_cast<std::size_t>(3 * h.head_dim) * static_cast<std::size_t>(h.head_dim) * 2;
}

namespace {

// The bundle with its projections on the host in bf16. Reading and decoding the
// file costs about a second; a denoise only pays the copy to the card.
std::shared_ptr<const VedaBundle> read_host_bundle(const std::filesystem::path& path) {
    const auto file = SafetensorsFile::open(path);
    const auto h = read_bundle_header(path, *file);
    if (h.dtype != "float32" && h.dtype != "bfloat16" && h.dtype != "float8_e4m3fn")
        throw bundle_error(path, "unknown storage dtype '" + h.dtype + "'");
    auto bundle = std::make_shared<VedaBundle>();
    bundle->path = path;
    bundle->num_layers = h.num_layers; bundle->num_heads = h.num_heads; bundle->head_dim = h.head_dim;
    bundle->generated = h.generated; bundle->reference = h.reference;
    bundle->plans = h.plans;
    const std::vector<int64_t> shape{h.num_heads, 3 * h.head_dim, h.head_dim};
    std::set<std::string> seen;
    for (int layer = 0; layer < h.num_layers; ++layer) {
        for (const char* name : {"proj_q", "proj_k"}) {
            const std::string key = "layers." + std::to_string(layer) + "." + name;
            const auto entry = file->get(key);
            if (!entry || entry->shape != shape)
                throw bundle_error(path, key + " missing or not [" + std::to_string(shape[0]) + ", " +
                                         std::to_string(shape[1]) + ", " + std::to_string(shape[2]) + "]");
            seen.insert(key);
            auto stored = file->materialize(key);
            torch::Tensor value;
            if (h.dtype == "float8_e4m3fn") {
                // One amax scale per head rides next to every fp8 tensor.
                const std::string scale_key = key + ".__scale";
                const auto scale_entry = file->get(scale_key);
                if (!scale_entry || scale_entry->shape != std::vector<int64_t>{h.num_heads})
                    throw bundle_error(path, key + " has no per-head fp8 scale");
                seen.insert(scale_key);
                if (stored.element_size() != 1)
                    throw bundle_error(path, key + " is not stored as fp8");
                const auto count = element_count(shape);
                value = torch::empty(shape, torch::TensorOptions().dtype(torch::kFloat32));
                const auto* bytes = static_cast<const uint8_t*>(stored.data_ptr());
                auto* out = value.data_ptr<float>();
                const auto& table = e4m3_table();
                for (std::size_t i = 0; i < count; ++i) out[i] = table[bytes[i]];
                const auto scale = file->materialize(scale_key).to(torch::kFloat32);
                value = value * scale.view({-1, 1, 1});
            } else {
                value = stored.to(torch::kFloat32);
            }
            (std::strcmp(name, "proj_q") == 0 ? bundle->proj_q : bundle->proj_k)
                .push_back(value.to(torch::kBFloat16).contiguous());
        }
    }
    for (const auto& key : file->keys())
        if (!seen.count(key)) throw bundle_error(path, "unexpected tensor " + key);
    return bundle;
}

}  // namespace

std::shared_ptr<VedaBundle> VedaBundle::load(const std::filesystem::path& path, torch::Device device) {
    // One host copy per file version, shared by every load.
    struct Cached {
        std::uintmax_t size = 0;
        std::filesystem::file_time_type written;
        std::shared_ptr<const VedaBundle> host;
    };
    static std::mutex mutex;
    static std::map<std::string, Cached> cache;
    std::shared_ptr<const VedaBundle> host;
    {
        std::lock_guard lock(mutex);
        std::error_code error;
        const auto size = std::filesystem::file_size(path, error);
        if (error) throw bundle_error(path, "cannot be read (" + error.message() + ")");
        const auto written = std::filesystem::last_write_time(path, error);
        if (error) throw bundle_error(path, "cannot be read (" + error.message() + ")");
        auto& slot = cache[path.string()];
        if (!slot.host || slot.size != size || slot.written != written) {
            slot.host = read_host_bundle(path);
            slot.size = size; slot.written = written;
        }
        host = slot.host;
    }
    auto bundle = std::make_shared<VedaBundle>(*host);
    for (auto& tensor : bundle->proj_q) tensor = tensor.to(device);
    for (auto& tensor : bundle->proj_k) tensor = tensor.to(device);
    return bundle;
}

// ---------------------------------------------------------------------------
// Tile layout (tiling.py: span_tiles, build_tile_layout)

VedaTileLayout veda_build_layout(const std::vector<std::pair<VedaSpan, VedaTileShape>>& spans,
                                 int64_t seq_len, torch::Device device) {
    if (spans.empty()) throw std::invalid_argument("veda: at least the target span must be tiled");
    std::vector<int64_t> perm;
    std::vector<char> covered(static_cast<std::size_t>(seq_len), 0);
    int64_t previous_stop = 0, n_ref_tiles = 0, ref_tokens = 0;
    for (std::size_t index = 0; index < spans.size(); ++index) {
        const auto& [span, shape] = spans[index];
        const auto [t, h, w] = std::make_tuple(span.grid[0], span.grid[1], span.grid[2]);
        if (span.start < previous_stop || span.start + span.rows() > seq_len)
            throw std::invalid_argument("veda: a tiled span overlaps another or exceeds the sequence");
        previous_stop = span.start + span.rows();
        for (int64_t r = span.start; r < previous_stop; ++r) covered[static_cast<std::size_t>(r)] = 1;
        const auto padded = shape.padded_grid(span.grid);
        const int64_t tiles_before = static_cast<int64_t>(perm.size()) / kVedaTile;
        // Box order (h-block, w-block, t-block); rows inside a box t, h, w
        // row-major; real rows compacted to the front (stably).
        for (int64_t hb = 0; hb < padded[1] / shape.h; ++hb)
            for (int64_t wb = 0; wb < padded[2] / shape.w; ++wb)
                for (int64_t tb = 0; tb < padded[0] / shape.t; ++tb) {
                    int64_t real = 0;
                    for (int64_t tt = 0; tt < shape.t; ++tt)
                        for (int64_t hh = 0; hh < shape.h; ++hh)
                            for (int64_t ww = 0; ww < shape.w; ++ww) {
                                const int64_t T = tb * shape.t + tt, H = hb * shape.h + hh, W = wb * shape.w + ww;
                                if (T < t && H < h && W < w) {
                                    perm.push_back(span.start + (T * h + H) * w + W);
                                    ++real;
                                }
                            }
                    perm.insert(perm.end(), static_cast<std::size_t>(kVedaTile - real), -1);
                }
        if (index + 1 < spans.size()) {
            n_ref_tiles += static_cast<int64_t>(perm.size()) / kVedaTile - tiles_before;
            ref_tokens += span.rows();
        }
    }
    VedaTileLayout layout;
    layout.n_video_tiles = static_cast<int64_t>(perm.size()) / kVedaTile;
    layout.n_ref_tiles = n_ref_tiles;
    layout.ref_tokens = ref_tokens;
    layout.target_tokens = spans.back().first.rows();
    layout.seq_len = seq_len;
    int64_t global_rows = 0;
    for (int64_t r = 0; r < seq_len; ++r)
        if (!covered[static_cast<std::size_t>(r)]) { perm.push_back(r); ++global_rows; }
    layout.n_global_tiles = (global_rows + kVedaTile - 1) / kVedaTile;
    perm.resize(static_cast<std::size_t>(layout.n_tiles() * kVedaTile), -1);

    const auto n_tiles = layout.n_tiles();
    std::vector<int64_t> gather(perm.size()), scatter(perm.size()), pad;
    std::vector<int32_t> block_valid(static_cast<std::size_t>(n_tiles * 2));
    std::vector<uint8_t> ok(static_cast<std::size_t>(n_tiles));
    std::vector<float> count_f(static_cast<std::size_t>(layout.n_video_tiles));
    std::vector<float> pad_count_f(static_cast<std::size_t>(layout.n_video_tiles));
    std::vector<float> video_ok_f(static_cast<std::size_t>(layout.n_video_tiles));
    bool video_padding = false, video_empty = false;
    layout.host_valid_count.assign(static_cast<std::size_t>(n_tiles), 0);
    for (int64_t tile = 0; tile < n_tiles; ++tile) {
        int32_t valid = 0;
        // Real rows are a prefix of the tile, so its first slot is real unless
        // the tile is empty. A padding slot reads that row again: the kernel
        // never reads padding, and a repeated row leaves the tile's maximum
        // and minimum what they are.
        const auto first = std::max<int64_t>(perm[static_cast<std::size_t>(tile * kVedaTile)], 0);
        for (int64_t slot = tile * kVedaTile; slot < (tile + 1) * kVedaTile; ++slot) {
            const auto row = perm[static_cast<std::size_t>(slot)];
            gather[static_cast<std::size_t>(slot)]  = row < 0 ? first : row;
            scatter[static_cast<std::size_t>(slot)] = row < 0 ? seq_len : row;
            if (row < 0) pad.push_back(slot); else ++valid;
        }
        layout.host_valid_count[static_cast<std::size_t>(tile)] = valid;
        block_valid[static_cast<std::size_t>(tile * 2)]     = std::min<int32_t>(valid, 64);
        block_valid[static_cast<std::size_t>(tile * 2 + 1)] = std::max<int32_t>(valid - 64, 0);
        ok[static_cast<std::size_t>(tile)] = valid > 0;
        if (tile < layout.n_video_tiles) {
            count_f[static_cast<std::size_t>(tile)] = static_cast<float>(std::max<int32_t>(valid, 1));
            pad_count_f[static_cast<std::size_t>(tile)] = static_cast<float>(kVedaTile - valid);
            video_ok_f[static_cast<std::size_t>(tile)] = valid > 0 ? 1.0f : 0.0f;
            video_padding = video_padding || valid < kVedaTile;
            video_empty = video_empty || valid == 0;
        }
    }
    const auto i64 = torch::TensorOptions().dtype(torch::kInt64);
    layout.gather_index  = torch::tensor(gather, i64).to(device);
    layout.scatter_index = torch::tensor(scatter, i64).to(device);
    layout.pad_slots     = torch::tensor(pad, i64).to(device);
    layout.valid_count   = torch::tensor(layout.host_valid_count, torch::TensorOptions().dtype(torch::kInt32)).to(device);
    layout.block_valid   = torch::tensor(block_valid, torch::TensorOptions().dtype(torch::kInt32)).to(device);
    layout.kv_ok         = torch::tensor(ok, torch::TensorOptions().dtype(torch::kUInt8)).to(torch::kBool).to(device);
    layout.count_f       = torch::tensor(count_f, torch::TensorOptions().dtype(torch::kFloat32)).view({-1, 1, 1}).to(device);
    const auto f32 = torch::TensorOptions().dtype(torch::kFloat32);
    if (video_padding) layout.pad_count_f = torch::tensor(pad_count_f, f32).view({-1, 1, 1}).to(device);
    if (video_empty) layout.video_ok_f = torch::tensor(video_ok_f, f32).view({1, -1, 1}).to(device);
    return layout;
}

torch::Tensor veda_gather_tiles(const torch::Tensor& x, const VedaTileLayout& layout,
                                const torch::Tensor& heads) {
    return x.index({layout.gather_index.unsqueeze(1), heads.unsqueeze(0)});   // [N, H', D]
}

// ---------------------------------------------------------------------------
// Scores (predictor.py)

torch::Tensor veda_pool_video_tiles(const torch::Tensor& x, const VedaTileLayout& layout) {
    const int64_t n_tiles = layout.n_video_tiles;
    const int64_t heads = x.size(1), dim = x.size(2);
    auto tiles = x.narrow(0, 0, n_tiles * kVedaTile).view({n_tiles, kVedaTile, heads, dim});
    // Every tensor made here has a twin in pool_plan, in the same order.
    // Sum with fp32 accumulation instead of upcasting the whole tensor.
    auto mean = torch::sum(tiles, std::vector<int64_t>{1}, /*keepdim=*/false, torch::kFloat32);
    if (layout.pad_count_f.defined()) {
        // A padding slot repeats the tile's first row: take those repeats out.
        auto first = tiles.select(1, 0).to(torch::kFloat32, /*non_blocking=*/false, /*copy=*/true);
        mean.sub_(first.mul_(layout.pad_count_f));
    }
    mean.div_(layout.count_f);
    auto extremes = torch::aminmax(tiles, 1);
    auto joined = torch::cat({mean, std::get<1>(extremes).to(torch::kFloat32),
                              std::get<0>(extremes).to(torch::kFloat32)}, -1);   // [n, H', 3D]
    auto feats = joined.permute({1, 0, 2}).contiguous();
    if (layout.video_ok_f.defined()) feats.mul_(layout.video_ok_f);
    return feats;
}

torch::Tensor veda_tile_logits(const torch::Tensor& feats_q, const torch::Tensor& feats_k,
                               const torch::Tensor& proj_q, const torch::Tensor& proj_k) {
    // Every tensor made here has a twin in logits_plan, in the same order.
    const int64_t dim = proj_q.size(-1);
    torch::Tensor q_hat, k_hat;
    {
        auto wide = proj_q.to(torch::kFloat32);
        q_hat = torch::bmm(feats_q, wide);
    }
    q_hat.add_(feats_q.narrow(-1, 0, dim));
    {
        auto wide = proj_k.to(torch::kFloat32);
        k_hat = torch::bmm(feats_k, wide);
    }
    k_hat.add_(feats_k.narrow(-1, 0, dim));
    auto scores = torch::bmm(q_hat, k_hat.transpose(1, 2));
    scores.div_(std::sqrt(static_cast<double>(dim)));
    return scores;
}

// ---------------------------------------------------------------------------
// Selection (selection.py: select)

VedaSelection veda_select(const torch::Tensor& scores, const VedaTileLayout& layout,
                          const VedaBudget& generated, const VedaBudget& reference) {
    const int64_t heads = scores.size(0), n_video = layout.n_video_tiles;
    const auto device = scores.device();
    const double inf = std::numeric_limits<double>::infinity();
    const auto rows = torch::arange(n_video, torch::TensorOptions().dtype(torch::kInt64).device(device));

    struct Block { int64_t start, stop; const VedaBudget* budget; int64_t real_tokens; };
    // The generated block first: it is the kernel's first list segment.
    std::vector<Block> blocks{{layout.n_ref_tiles, n_video, &generated, layout.target_tokens}};
    if (layout.n_ref_tiles > 0) blocks.push_back({0, layout.n_ref_tiles, &reference, layout.ref_tokens});

    std::vector<torch::Tensor> indices, counts;
    double kept = 0.0;
    for (const auto& block : blocks) {
        const int64_t n_cols = block.stop - block.start;
        if (block.budget->keeps_all()) {
            // Every key tile of the block that has a real row.
            std::vector<int32_t> every;
            for (int64_t tile = block.start; tile < block.stop; ++tile)
                if (layout.host_valid_count[static_cast<std::size_t>(tile)] > 0) every.push_back(static_cast<int32_t>(tile));
            const auto width = static_cast<int64_t>(every.size());
            auto idx = torch::tensor(every, torch::TensorOptions().dtype(torch::kInt32)).to(device);
            indices.push_back(idx.view({1, 1, width}).expand({heads, n_video, width}).contiguous());
            counts.push_back(torch::full({heads, n_video}, width, torch::TensorOptions().dtype(torch::kInt64).device(device)));
            kept += static_cast<double>(heads) * static_cast<double>(n_video) * static_cast<double>(width);
            continue;
        }
        auto s = scores.narrow(2, block.start, n_cols).to(torch::kFloat32).clone();
        // Empty key tiles are never selected.
        s.masked_fill_(layout.kv_ok.narrow(0, block.start, n_cols).logical_not().view({1, 1, n_cols}), -inf);
        // A query tile always keeps its own key tile, and that consumes budget.
        const auto own = (rows >= block.start).logical_and(rows < block.stop).view({1, n_video, 1});
        const auto col = (rows - block.start).clamp(0, n_cols - 1).view({1, n_video, 1}).expand({heads, n_video, 1});
        s.scatter_(-1, col, torch::where(own, torch::full_like(s.narrow(2, 0, 1), inf), s.gather(-1, col)));
        const auto split = split_budget(block.budget->per_row(block.real_tokens, n_cols), n_cols);
        auto top = torch::topk(s, split.k_hi, -1, /*largest=*/true, /*sorted=*/true);
        const auto vals = std::get<0>(top), idx = std::get<1>(top);
        // Sorted descending, so both conditions cut a prefix.
        int64_t rows_with_extra = 0;
        const auto allowed = bresenham_extra(n_video, split.frac, device, rows_with_extra) + split.k_lo;
        kept += static_cast<double>(heads) * static_cast<double>(n_video * split.k_lo + rows_with_extra);
        const auto position = torch::arange(split.k_hi, torch::TensorOptions().dtype(torch::kInt64).device(device));
        const auto keep = (position.view({1, 1, split.k_hi}) < allowed.view({1, n_video, 1}))
            .logical_and(vals > -inf);
        indices.push_back((idx + block.start).to(torch::kInt32));
        counts.push_back(keep.sum(-1));
    }
    VedaSelection selection;
    selection.seg1_width = indices.front().size(2);
    selection.tile_index = indices.size() == 1 ? indices.front().contiguous() : torch::cat(indices, -1).contiguous();
    auto packed = counts.front();
    if (counts.size() > 1) packed = packed + counts[1] * 65536;
    selection.tile_count = packed.to(torch::kInt32).contiguous();
    selection.kept = kept;
    return selection;
}

// ---------------------------------------------------------------------------
// Attention

torch::Tensor veda_sparse_attention(const torch::Tensor& q, const torch::Tensor& k,
                                    const torch::Tensor& v, const VedaSelection& selection,
                                    const VedaTileLayout& layout) {
    return sage_attn_fp8_veda(q, k, v, selection.tile_index, selection.tile_count, layout.block_valid,
                              layout.n_video_tiles, selection.seg1_width);
}

torch::Tensor veda_reference_attention(const torch::Tensor& q, const torch::Tensor& k,
                                       const torch::Tensor& v, const VedaSelection& selection,
                                       const VedaTileLayout& layout) {
    const int64_t n = layout.n_tiles(), n_video = layout.n_video_tiles;
    const int64_t heads = q.size(1), dim = q.size(2);
    const auto device = q.device();
    // Tile mask, rows are query tiles: kept video pairs, plus every global key
    // tile for everyone and every tile for the global query tiles.
    auto mask = torch::zeros({heads, n, n}, torch::TensorOptions().dtype(torch::kBool).device(device));
    const auto width = selection.tile_index.size(2);
    const auto position = torch::arange(width, torch::TensorOptions().dtype(torch::kInt64).device(device)).view({1, 1, width});
    const auto packed = selection.tile_count.to(torch::kInt64);
    const auto kept1 = packed.bitwise_and(0xffff).unsqueeze(-1), kept2 = packed.div(65536, "floor").unsqueeze(-1);
    const auto keep = (position < kept1).logical_or((position >= selection.seg1_width)
        .logical_and(position < kept2 + selection.seg1_width));
    // Dropped entries are sent to a spare column.
    auto wide = torch::zeros({heads, n_video, n + 1}, torch::TensorOptions().dtype(torch::kBool).device(device));
    wide.scatter_(2, torch::where(keep, selection.tile_index.to(torch::kInt64), torch::full_like(position, n)),
                  torch::ones({heads, n_video, width}, torch::TensorOptions().dtype(torch::kBool).device(device)));
    mask.narrow(1, 0, n_video).copy_(wide.narrow(2, 0, n));
    mask.narrow(2, n_video, n - n_video).fill_(true);
    mask.narrow(1, n_video, n - n_video).fill_(true);
    const auto slot_valid = (layout.scatter_index < layout.seq_len);   // [N]
    auto allowed = mask.repeat_interleave(kVedaTile, 1).repeat_interleave(kVedaTile, 2)
        .logical_and(slot_valid.view({1, 1, -1}));
    const double scale = 1.0 / std::sqrt(static_cast<double>(dim));
    auto scores = torch::einsum("qhd,khd->hqk", {q.to(torch::kFloat32), k.to(torch::kFloat32)}) * scale;
    scores = scores.masked_fill(allowed.logical_not(), -std::numeric_limits<double>::infinity());
    auto probs = torch::nan_to_num(torch::softmax(scores, -1), 0.0);
    auto out = torch::einsum("hqk,khd->qhd", {probs, v.to(torch::kFloat32)});
    out = out * slot_valid.to(torch::kFloat32).view({-1, 1, 1});
    return out.to(q.scalar_type());
}

// ---------------------------------------------------------------------------
// Per-denoise context (engine.py)

const char* H3VedaCtx::section_name(int s) {
    static const char* names[kSections] = {"gather", "score", "select", "attend", "scatter"};
    return (s >= 0 && s < kSections) ? names[s] : "?";
}

double H3VedaCtx::compute_fraction() const {
    if (dense_blocks <= 0.0) return 0.0;
    return std::min(1.0, (kept_pairs + work_blocks) / dense_blocks);
}

const VedaTileLayout& H3VedaCtx::layout_for(const VedaTileShape& shape, torch::Device device) {
    const auto key = std::make_tuple(shape.t, shape.h, shape.w);
    if (const auto found = layouts.find(key); found != layouts.end()) return found->second;
    std::vector<std::pair<VedaSpan, VedaTileShape>> spans;
    // References are tiled unless their budget keeps everything, in which case
    // they stay global rows (dense both ways).
    if (!reference.keeps_all())
        for (const auto& span : spec.references) spans.emplace_back(span, veda_least_padding_shape(span.grid));
    spans.emplace_back(spec.target, shape);
    return layouts.emplace(key, veda_build_layout(spans, spec.seq_len, device)).first->second;
}

const std::vector<H3VedaCtx::HeadGroup>& H3VedaCtx::groups_for(int which, torch::Device device) {
    if (const auto found = head_groups.find(which); found != head_groups.end()) return found->second;
    const auto& row = choice.plan.head_shape.at(static_cast<std::size_t>(which));
    std::vector<HeadGroup> groups;
    for (const int index : std::set<int>(row.begin(), row.end())) {
        std::vector<int64_t> heads;
        for (std::size_t head = 0; head < row.size(); ++head)
            if (row[head] == index) heads.push_back(static_cast<int64_t>(head));
        HeadGroup group;
        group.shape = choice.plan.shapes.at(static_cast<std::size_t>(index));
        group.count = static_cast<int64_t>(heads.size());
        group.heads = torch::tensor(heads, torch::TensorOptions().dtype(torch::kInt64)).to(device);
        groups.push_back(std::move(group));
    }
    return head_groups.emplace(which, std::move(groups)).first->second;
}

H3VedaCtx* current_h3_veda() { return g_veda_ctx; }
H3VedaScope::H3VedaScope(H3VedaCtx* ctx) : previous_(g_veda_ctx) { g_veda_ctx = ctx; }
H3VedaScope::~H3VedaScope() { g_veda_ctx = previous_; }

std::string h3_veda_prepare(H3VedaCtx& ctx, const std::filesystem::path& predictor,
                            const H3VedaGeometry& g, int heads, int64_t head_dim,
                            int layers, torch::Device device) {
    auto bundle = VedaBundle::load(predictor, device);
    if (bundle->num_heads != heads || bundle->head_dim != head_dim || bundle->num_layers != layers)
        throw bundle_error(predictor, "is for " + std::to_string(bundle->num_layers) + " blocks x " +
            std::to_string(bundle->num_heads) + " heads x " + std::to_string(bundle->head_dim) +
            ", this DiT has " + std::to_string(layers) + " x " + std::to_string(heads) + " x " + std::to_string(head_dim));
    const int64_t frame_rows = g.grid_h * g.grid_w;
    if (frame_rows <= 0 || g.lat_t <= 0 || g.video_start + g.lat_t * frame_rows != g.seq_len)
        throw std::logic_error("veda: the target video is not the last segment of the pack");
    ctx.bundle = bundle;
    ctx.generated = bundle->generated;
    ctx.reference = bundle->reference;
    ctx.spec = {};
    ctx.spec.seq_len = g.seq_len;
    ctx.spec.target = {g.video_start, {g.lat_t, g.grid_h, g.grid_w}};
    // Keyframe conditioning: whole frames in frame order, each h, w row-major,
    // i.e. one (frames, H, W) grid. Anything else stays global (dense).
    if (g.cond_rows > 0 && g.cond_rows % frame_rows == 0)
        ctx.spec.references.push_back({g.text_len, {g.cond_rows / frame_rows, g.grid_h, g.grid_w}});
    ctx.choice = bundle->select(ctx.spec.target.grid);
    ctx.layouts.clear();
    ctx.head_groups.clear();
    // Everything that lives as long as the denoise is made here, ahead of the
    // first forward. The workspace pool hands a request the smallest free
    // block that holds it and never splits one, so a small tensor first made
    // in the middle of a forward would pin a large block until the denoise
    // ends. The head lists of every block are views of one tensor.
    std::vector<int64_t> all_heads;
    struct Pending { int layer; VedaTileShape shape; int64_t start, count; };
    std::vector<Pending> pending;
    for (int layer = 0; layer < bundle->num_layers; ++layer) {
        const auto& row = ctx.choice.plan.head_shape.at(static_cast<std::size_t>(layer));
        for (const int index : std::set<int>(row.begin(), row.end())) {
            const auto start = static_cast<int64_t>(all_heads.size());
            for (std::size_t head = 0; head < row.size(); ++head)
                if (row[head] == index) all_heads.push_back(static_cast<int64_t>(head));
            pending.push_back({layer, ctx.choice.plan.shapes.at(static_cast<std::size_t>(index)), start,
                               static_cast<int64_t>(all_heads.size()) - start});
        }
    }
    const auto heads_on_device = torch::tensor(all_heads, torch::TensorOptions().dtype(torch::kInt64)).to(device);
    for (const auto& entry : pending) {
        H3VedaCtx::HeadGroup group;
        group.shape = entry.shape;
        group.count = entry.count;
        group.heads = heads_on_device.narrow(0, entry.start, entry.count);
        ctx.head_groups[entry.layer].push_back(std::move(group));
        (void)ctx.layout_for(entry.shape, device);
    }
    ctx.layer = -1;
    ctx.enabled = true;
    return "plan " + ctx.choice.plan.name + ", " + ctx.choice.how + "; generated " + ctx.generated.str() +
           ", reference " + ctx.reference.str() + (ctx.spec.references.empty() ? " (no tiled reference)" : "");
}

bool h3_veda_active(const H3VedaCtx* ctx) {
    return ctx && ctx->enabled && ctx->bundle && ctx->layer >= 0 && ctx->layer < ctx->bundle->num_layers;
}

// ---------------------------------------------------------------------------
// Planning twins. On the planning device nothing is computed: each function
// declares the tensors its real counterpart allocates, in the same order and
// with the same lifetimes, so the stage plan is sized from the real shapes.
namespace {

torch::Tensor pool_plan(const torch::Tensor& x, const VedaTileLayout& layout) {
    const int64_t n = layout.n_video_tiles, heads = x.size(1), dim = x.size(2);
    const auto f32 = x.options().dtype(torch::kFloat32);
    const bool widen = x.scalar_type() != torch::kFloat32;
    auto mean = torch::empty({n, heads, dim}, f32);
    if (layout.pad_count_f.defined()) { auto first = torch::empty({n, heads, dim}, f32); }
    auto lo = torch::empty({n, heads, dim}, x.options()), hi = torch::empty({n, heads, dim}, x.options());
    torch::Tensor joined;
    {
        torch::Tensor hi_wide, lo_wide;
        if (widen) {
            hi_wide = torch::empty({n, heads, dim}, f32);
            lo_wide = torch::empty({n, heads, dim}, f32);
        }
        joined = torch::empty({n, heads, 3 * dim}, f32);
    }
    return torch::empty({heads, n, 3 * dim}, f32);
}

torch::Tensor logits_plan(const torch::Tensor& feats_q, const torch::Tensor& proj_q) {
    const int64_t heads = feats_q.size(0), n = feats_q.size(1), dim = proj_q.size(-1);
    const auto f32 = feats_q.options();
    const bool widen = proj_q.scalar_type() != torch::kFloat32;
    torch::Tensor q_hat, k_hat;
    for (auto* hat : {&q_hat, &k_hat}) {
        torch::Tensor wide;
        if (widen) wide = torch::empty({heads, 3 * dim, dim}, f32);
        *hat = torch::empty({heads, n, dim}, f32);
    }
    return torch::empty({heads, n, n}, f32);
}

VedaSelection select_plan(const torch::Tensor& scores, const VedaTileLayout& layout,
                          const VedaBudget& generated, const VedaBudget& reference) {
    const int64_t heads = scores.size(0), n_video = layout.n_video_tiles;
    const auto f32 = scores.options();
    const auto i64 = scores.options().dtype(torch::kInt64), i32 = scores.options().dtype(torch::kInt32);
    const auto flag = scores.options().dtype(torch::kBool);
    struct Block { int64_t start, stop; const VedaBudget* budget; int64_t real_tokens; };
    std::vector<Block> blocks{{layout.n_ref_tiles, n_video, &generated, layout.target_tokens}};
    if (layout.n_ref_tiles > 0) blocks.push_back({0, layout.n_ref_tiles, &reference, layout.ref_tokens});

    std::vector<torch::Tensor> indices, counts;
    for (const auto& block : blocks) {
        const int64_t n_cols = block.stop - block.start;
        if (block.budget->keeps_all()) {
            int64_t width = 0;
            for (int64_t tile = block.start; tile < block.stop; ++tile)
                if (layout.host_valid_count[static_cast<std::size_t>(tile)] > 0) ++width;
            auto idx = torch::empty({width}, i32);
            indices.push_back(torch::empty({heads, n_video, width}, i32));
            counts.push_back(torch::empty({heads, n_video}, i64));
            continue;
        }
        auto s = torch::empty({heads, n_video, n_cols}, f32);
        {
            auto fill = torch::empty({heads, n_video, 1}, f32), own = torch::empty({heads, n_video, 1}, f32);
            auto diagonal = torch::empty({heads, n_video, 1}, f32);
        }
        const auto split = split_budget(block.budget->per_row(block.real_tokens, n_cols), n_cols);
        auto vals = torch::empty({heads, n_video, split.k_hi}, f32);
        auto idx = torch::empty({heads, n_video, split.k_hi}, i64);
        torch::Tensor keep;
        {
            auto within = torch::empty({1, n_video, split.k_hi}, flag);
            auto finite = torch::empty({heads, n_video, split.k_hi}, flag);
            keep = torch::empty({heads, n_video, split.k_hi}, flag);
        }
        {
            auto shifted = torch::empty({heads, n_video, split.k_hi}, i64);
            indices.push_back(torch::empty({heads, n_video, split.k_hi}, i32));
        }
        counts.push_back(torch::empty({heads, n_video}, i64));
    }
    VedaSelection selection;
    selection.seg1_width = indices.front().size(2);
    int64_t width = 0;
    for (const auto& index : indices) width += index.size(2);
    selection.tile_index = indices.size() == 1 ? indices.front() : torch::empty({heads, n_video, width}, i32);
    {
        torch::Tensor scaled, packed;
        if (counts.size() > 1) {
            scaled = torch::empty({heads, n_video}, i64);
            packed = torch::empty({heads, n_video}, i64);
        }
        selection.tile_count = torch::empty({heads, n_video}, i32);
    }
    return selection;
}

torch::Tensor attention_plan(const torch::Tensor& q, H3VedaCtx& ctx) {
    const int64_t seq_len = q.size(0), heads = q.size(1), dim = q.size(2);
    const auto device = q.device();
    auto out = torch::empty({seq_len + 1, heads, dim}, q.options());
    const auto& proj_q = ctx.bundle->proj_q.at(static_cast<std::size_t>(ctx.layer));
    for (const auto& group : ctx.groups_for(ctx.layer, device)) {
        const auto& layout = ctx.layout_for(group.shape, device);
        const auto per_head = static_cast<std::size_t>(layout.num_slots() * dim) * q.element_size();
        const auto step = static_cast<int64_t>(std::max<std::size_t>(1, ctx.chunk_bytes / per_head));
        for (int64_t offset = 0; offset < group.count; offset += step) {
            const int64_t chunk_heads = std::min(step, group.count - offset);
            const auto tiled = [&] { return torch::empty({layout.num_slots(), chunk_heads, dim}, q.options()); };
            auto q_t = tiled(), k_t = tiled();
            torch::Tensor scores;
            {
                auto feats_q = pool_plan(q_t, layout), feats_k = pool_plan(k_t, layout);
                const auto picked = [&] { return torch::empty({chunk_heads, 3 * dim, dim}, proj_q.options()); };
                auto pq = picked(), pk = picked();
                scores = logits_plan(feats_q, pq);
            }
            auto selection = select_plan(scores, layout, ctx.generated, ctx.reference);
            scores.reset();
            auto v_t = tiled();
            auto o_t = veda_sparse_attention(q_t, k_t, v_t, selection, layout);
        }
    }
    return out.narrow(0, 0, seq_len);
}

}  // namespace

torch::Tensor h3_veda_attention(const torch::Tensor& q, const torch::Tensor& k,
                                const torch::Tensor& v, H3VedaCtx& ctx) {
    const int64_t seq_len = q.size(0), heads = q.size(1), dim = q.size(2);
    if (seq_len != ctx.spec.seq_len || heads != ctx.bundle->num_heads || dim != ctx.bundle->head_dim)
        throw std::logic_error("veda: the attention call does not match the prepared layout");
    if (q.is_meta()) return attention_plan(q, ctx);
    const auto device = q.device();
    // One spare row takes what the padding slots scatter.
    auto out = torch::empty({seq_len + 1, heads, dim}, q.options());
    const auto& proj_q = ctx.bundle->proj_q.at(static_cast<std::size_t>(ctx.layer));
    const auto& proj_k = ctx.bundle->proj_k.at(static_cast<std::size_t>(ctx.layer));
    for (const auto& group : ctx.groups_for(ctx.layer, device)) {
        const auto& layout = ctx.layout_for(group.shape, device);
        const auto per_head = static_cast<std::size_t>(layout.num_slots() * dim) * q.element_size();
        const auto step = static_cast<int64_t>(std::max<std::size_t>(1, ctx.chunk_bytes / per_head));
        for (int64_t offset = 0; offset < group.count; offset += step) {
            const auto chunk = group.heads.narrow(0, offset, std::min(step, group.count - offset));
            const int64_t chunk_heads = chunk.size(0);
            torch::Tensor q_t, k_t, v_t, o_t;
            VedaSelection selection;
            {
                SectionTimer timer(ctx, H3VedaCtx::kGather);
                q_t = veda_gather_tiles(q, layout, chunk);
                k_t = veda_gather_tiles(k, layout, chunk);
            }
            torch::Tensor scores;
            {
                SectionTimer timer(ctx, H3VedaCtx::kScore);
                // In this order: attention_plan declares the same tensors.
                auto feats_q = veda_pool_video_tiles(q_t, layout);
                auto feats_k = veda_pool_video_tiles(k_t, layout);
                auto pq = proj_q.index_select(0, chunk);
                auto pk = proj_k.index_select(0, chunk);
                scores = veda_tile_logits(feats_q, feats_k, pq, pk);
            }
            {
                SectionTimer timer(ctx, H3VedaCtx::kSelect);
                selection = veda_select(scores, layout, ctx.generated, ctx.reference);
            }
            scores.reset();
            ctx.kept_pairs += selection.kept;
            ctx.video_pairs  += static_cast<double>(chunk_heads) * static_cast<double>(layout.n_video_tiles) * static_cast<double>(layout.n_video_tiles);
            ctx.work_blocks  += static_cast<double>(chunk_heads) * static_cast<double>(layout.n_global_tiles) *
                                static_cast<double>(layout.n_tiles() + layout.n_video_tiles);
            const double ideal = static_cast<double>(seq_len) / static_cast<double>(kVedaTile);
            ctx.dense_blocks += static_cast<double>(chunk_heads) * ideal * ideal;
            {
                SectionTimer timer(ctx, H3VedaCtx::kGather);
                v_t = veda_gather_tiles(v, layout, chunk);
            }
            {
                SectionTimer timer(ctx, H3VedaCtx::kAttend);
                o_t = veda_sparse_attention(q_t, k_t, v_t, selection, layout);
            }
            q_t.reset(); k_t.reset(); v_t.reset();
            {
                SectionTimer timer(ctx, H3VedaCtx::kScatter);
                out.index_put_({layout.scatter_index.unsqueeze(1), chunk.unsqueeze(0)}, o_t);
            }
        }
    }
    ++ctx.calls;
    return out.narrow(0, 0, seq_len);
}

}  // namespace foxburrow
