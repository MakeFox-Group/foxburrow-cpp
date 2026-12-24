#include "foxburrow/regional.hpp"
#include "foxburrow/attention_plan.hpp"
#include "foxburrow/reduction_plan.hpp"
#include "foxburrow/plan_access.hpp"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <regex>
#include <stdexcept>

namespace foxburrow {

// ---------------------------------------------------------------------------
// Parsing
// ---------------------------------------------------------------------------

namespace {

// Word-boundary regexes for each keyword. ADDCOL / ADDROW accept an optional
// :ratio suffix (`ADDCOL:2`); ADDBASE and ADDCOMM never take a ratio.
const std::regex kAnyKw   (R"(\bADDCOL\b|\bADDROW\b|\bADDBASE\b|\bADDCOMM\b)");
const std::regex kColKw   (R"(\bADDCOL(?::(\d+(?:\.\d+)?))?\b)");
const std::regex kRowKw   (R"(\bADDROW(?::(\d+(?:\.\d+)?))?\b)");

inline std::string trim(const std::string& s) {
    auto a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return "";
    auto b = s.find_last_not_of(" \t\r\n");
    return s.substr(a, b - a + 1);
}

// Pull the text before the first occurrence of `keyword` (as a plain whole-word
// match) out, return the remainder. If the keyword doesn't appear, `extracted`
// is empty and `remaining` is the original string.
void extract_keyword(const std::string& prompt, const std::string& keyword,
                     std::string& extracted, std::string& remaining)
{
    std::regex re("\\b" + keyword + "\\b");
    std::smatch m;
    if (!std::regex_search(prompt, m, re)) {
        extracted = "";
        remaining = prompt;
        return;
    }
    extracted = trim(prompt.substr(0, m.position(0)));
    remaining = trim(prompt.substr(m.position(0) + m.length(0)));
}

// Split `text` on every match of `kw_re`, capturing the optional :ratio
// suffix from group 1. The first segment (before the first keyword) gets
// ratio 1.0; each subsequent segment gets the ratio from the keyword that
// precedes it. If `text` has no matches, returns {[text], [1.0]}.
struct Split {
    std::vector<std::string> segments;
    std::vector<float>       ratios;
};
Split split_on_keyword(const std::string& text, const std::regex& kw_re) {
    Split out;
    auto begin = std::sregex_iterator(text.begin(), text.end(), kw_re);
    auto end   = std::sregex_iterator();
    std::vector<std::smatch> matches(begin, end);

    if (matches.empty()) {
        out.segments.push_back(trim(text));
        out.ratios.push_back(1.0f);
        return out;
    }

    // First segment: before the first keyword (implicit ratio 1.0).
    out.segments.push_back(trim(text.substr(0, matches[0].position(0))));
    out.ratios.push_back(1.0f);

    for (std::size_t i = 0; i < matches.size(); ++i) {
        const auto& m = matches[i];
        float r = 1.0f;
        if (m.size() > 1 && m[1].matched) {
            try { r = std::stof(m[1].str()); } catch (...) { r = 1.0f; }
        }
        out.ratios.push_back(r);
        const std::size_t start = m.position(0) + m.length(0);
        const std::size_t stop  = (i + 1 < matches.size())
                                  ? matches[i + 1].position(0)
                                  : text.size();
        out.segments.push_back(trim(text.substr(start, stop - start)));
    }
    return out;
}

// Turn ratios [r0, r1, …] into normalized [0,1] spans summing to 1.
std::vector<std::pair<float, float>> ratios_to_spans(const std::vector<float>& ratios) {
    float total = 0.0f;
    for (auto r : ratios) total += r;
    if (total <= 0.0f) total = static_cast<float>(ratios.size());
    std::vector<std::pair<float, float>> spans;
    spans.reserve(ratios.size());
    float pos = 0.0f;
    for (auto r : ratios) {
        const float w = r / total;
        spans.emplace_back(pos, pos + w);
        pos += w;
    }
    return spans;
}

// Split the negative prompt the same way as the positive. If the negative
// lacks the relevant keywords, returns n_regions copies of the negative.
// ADDCOMM in the negative is appended to every region.
std::vector<std::string> split_negative_like_positive(
    const std::string& negative,
    bool pos_has_row, bool pos_has_col,
    std::size_t n_regions,
    const std::vector<int>* grid_shape)   // non-null when pos has both row+col
{
    std::string neg_common, neg_body;
    extract_keyword(negative, "ADDCOMM", neg_common, neg_body);

    const bool neg_has_col = std::regex_search(neg_body, kColKw);
    const bool neg_has_row = std::regex_search(neg_body, kRowKw);

    std::vector<std::string> segs;

    if (pos_has_row && pos_has_col && grid_shape) {
        if (neg_has_row) {
            auto rows = split_on_keyword(neg_body, kRowKw);
            for (std::size_t r = 0; r < grid_shape->size(); ++r) {
                const int expected_cols = (*grid_shape)[r];
                const std::string& row_text =
                    r < rows.segments.size() ? rows.segments[r]
                    : (!rows.segments.empty() ? rows.segments.back() : neg_body);
                std::vector<std::string> cols;
                if (neg_has_col && std::regex_search(row_text, kColKw)) {
                    cols = split_on_keyword(row_text, kColKw).segments;
                } else {
                    cols.push_back(row_text);
                }
                while ((int)cols.size() < expected_cols)
                    cols.push_back(cols.empty() ? neg_body : cols.back());
                for (int c = 0; c < expected_cols; ++c) segs.push_back(cols[c]);
            }
        } else if (neg_has_col) {
            auto cols = split_on_keyword(neg_body, kColKw).segments;
            for (std::size_t r = 0; r < grid_shape->size(); ++r) {
                const int expected_cols = (*grid_shape)[r];
                std::vector<std::string> row_cols = cols;
                while ((int)row_cols.size() < expected_cols)
                    row_cols.push_back(row_cols.empty() ? neg_body : row_cols.back());
                for (int c = 0; c < expected_cols; ++c) segs.push_back(row_cols[c]);
            }
        } else {
            segs.assign(n_regions, neg_body);
        }
    } else if (pos_has_col) {
        if (neg_has_col) segs = split_on_keyword(neg_body, kColKw).segments;
        else             segs.assign(n_regions, neg_body);
    } else if (pos_has_row) {
        if (neg_has_row) segs = split_on_keyword(neg_body, kRowKw).segments;
        else             segs.assign(n_regions, neg_body);
    } else {
        segs = { neg_body };
    }

    while (segs.size() < n_regions) segs.push_back(segs.empty() ? neg_body : segs.back());
    segs.resize(n_regions);

    if (!neg_common.empty()) {
        for (auto& s : segs) {
            if (trim(s).empty()) s = neg_common;
            else                 s = s + ", " + neg_common;
        }
    }
    return segs;
}

}  // anonymous namespace

bool detect_regional_keywords(const std::string& prompt) {
    return std::regex_search(prompt, kAnyKw);
}

RegionalPromptResult parse_regional_prompt(const std::string& positive,
                                           const std::string& negative)
{
    RegionalPromptResult out;
    out.negative_prompt = negative;
    out.base_ratio = 0.2f;

    // Extract ADDBASE and ADDCOMM prefixes.
    std::string body = positive;
    std::string base, common;
    extract_keyword(body, "ADDBASE", base, body);
    extract_keyword(body, "ADDCOMM", common, body);
    out.base_prompt = base;

    const bool has_col = std::regex_search(body, kColKw);
    const bool has_row = std::regex_search(body, kRowKw);

    std::vector<int> grid_shape;
    auto add_region = [&](const std::string& p, float x0, float y0, float x1, float y1) {
        RegionInfo r;
        r.prompt = p;
        r.negative = "";
        r.x0 = x0; r.y0 = y0; r.x1 = x1; r.y1 = y1;
        out.regions.push_back(std::move(r));
    };

    if (has_row && has_col) {
        auto rows = split_on_keyword(body, kRowKw);
        auto row_spans = ratios_to_spans(rows.ratios);
        for (std::size_t r = 0; r < rows.segments.size(); ++r) {
            auto cols = split_on_keyword(rows.segments[r], kColKw);
            auto col_spans = ratios_to_spans(cols.ratios);
            grid_shape.push_back(static_cast<int>(cols.segments.size()));
            for (std::size_t c = 0; c < cols.segments.size(); ++c) {
                add_region(cols.segments[c],
                           col_spans[c].first, row_spans[r].first,
                           col_spans[c].second, row_spans[r].second);
            }
        }
    } else if (has_col) {
        auto cols = split_on_keyword(body, kColKw);
        auto spans = ratios_to_spans(cols.ratios);
        for (std::size_t c = 0; c < cols.segments.size(); ++c) {
            add_region(cols.segments[c], spans[c].first, 0.0f, spans[c].second, 1.0f);
        }
    } else if (has_row) {
        auto rows = split_on_keyword(body, kRowKw);
        auto spans = ratios_to_spans(rows.ratios);
        for (std::size_t r = 0; r < rows.segments.size(); ++r) {
            add_region(rows.segments[r], 0.0f, spans[r].first, 1.0f, spans[r].second);
        }
    } else {
        add_region(body, 0.0f, 0.0f, 1.0f, 1.0f);
    }

    // Bound the region count BEFORE anything downstream sizes itself from it.
    // Each region is a full CLIP-L + CLIP-G encode plus a row in the embedding
    // stack and a [1, lat_h, lat_w] mask plane, and the encode reservation held
    // across the whole loop is sized for a single batch=1 encode — so an
    // unbounded count is an unbounded allocation against a fixed reservation.
    if (out.regions.size() > kMaxRegions)
        throw std::runtime_error(
            "regional prompt asks for " + std::to_string(out.regions.size()) +
            " regions, limit is " + std::to_string(kMaxRegions));

    // Prepend the ADDCOMM common text to every region — matches Forge's
    // sd-webui-regional-prompter (comadder: ppl[i] = ppl[0] + ", " + ppl[i]).
    // Common-first keeps it from truncating past 77 tokens and gives it the
    // leading-token weight, exactly as the old Forge worker did.
    if (!common.empty()) {
        for (auto& r : out.regions) {
            if (trim(r.prompt).empty()) r.prompt = common;
            else                        r.prompt = common + ", " + r.prompt;
        }
    }

    auto neg_segs = split_negative_like_positive(
        negative, has_row, has_col, out.regions.size(),
        (has_row && has_col) ? &grid_shape : nullptr);
    for (std::size_t i = 0; i < out.regions.size(); ++i) {
        out.regions[i].negative = neg_segs[i];
    }

    std::sort(neg_segs.begin(), neg_segs.end());
    neg_segs.erase(std::unique(neg_segs.begin(), neg_segs.end()), neg_segs.end());
    out.has_per_region_neg = neg_segs.size() > 1;

    return out;
}

// ---------------------------------------------------------------------------
// Mask building
// ---------------------------------------------------------------------------

namespace {
// The feather: sigma = kRegionFeather * min(h, w), radius = min(ceil(3 sigma), min(h, w) - 1). With the float
// 0.12f in double arithmetic, ceil(3 sigma) equals ceil(9m/25) for every side m below 4,971,039 (checked
// exhaustively; latent sides are below 2^14): the float's error is about 8e-9 m, and 9m/25 is either an
// integer (where the double falls just under it and ceil returns it) or at least 0.04 under the next one.
// So the radius is an exact formula of the sides, and the pads and kernel that depend on it follow a plan's
// symbols.
constexpr float kRegionFeather = 0.12f;
plan::Dim region_feather_radius(const plan::Dim& h, const plan::Dim& w) {
    const auto m = plan::min(h, w);
    return plan::min(plan::ceildiv(m * 9, 25), m - 1);
}
}  // namespace

// Separable Gaussian blur over H,W of a [N,1,H,W] mask (each region blurred independently),
// replicate-padded so edge regions keep their weight. sigma is in latent units.
static torch::Tensor gaussian_blur_hw(const torch::Tensor& m, const plan::Dim& radius, double sigma) {
    if (radius < plan::Dim(1) || sigma <= 0.0) return m;
    const auto k = radius * 2 + 1;
    const auto options = torch::TensorOptions().dtype(torch::kFloat32).device(m.device());
    // (arange(-r, r + 1): the same integers, made as arange(2r + 1) - r so the length is a formula)
    auto idx = fb::arange(k, options).sub(radius.scalar().as_scalar_argument());
    auto g = torch::exp(-(idx * idx) / (2.0 * sigma * sigma));
    g = g / (g.device().is_cpu() ? g.sum() : reduce_tensor(g, -1, Fp32Reduction::Sum));
    auto mf = m.to(torch::kFloat32);
    // (F::conv2d's own call: stride 1, no padding, dilation 1, one group)
    mf = torch::conv2d(fb::pad(mf, {0, 0, radius, radius}, "replicate"), fb::view(g, {1, 1, k, 1}));
    mf = torch::conv2d(fb::pad(mf, {radius, radius, 0, 0}, "replicate"), fb::view(g, {1, 1, 1, k}));
    return mf.to(m.scalar_type());
}

torch::Tensor build_region_masks(const std::vector<RegionInfo>& regions,
                                 const plan::Dim& lat_h, const plan::Dim& lat_w,
                                 torch::Device device, c10::ScalarType dtype)
{
    TORCH_CHECK(!regions.empty(), "build_region_masks: regions empty");
    const int64_t N = static_cast<int64_t>(regions.size());

    auto opts = torch::TensorOptions().dtype(dtype).device(device);
    auto masks = fb::zeros({N, 1, lat_h, lat_w}, opts);
    // (the rectangles are contents: each region's rows and columns compared to its bounds, the same ones the
    // old slice-and-fill wrote, so every value is unchanged and no allocation follows a region's extent)
    const auto h = lat_h.scalar().as_scalar_argument(), w = lat_w.scalar().as_scalar_argument();
    const auto index = torch::TensorOptions().dtype(torch::kLong).device(device);
    const auto rows = fb::arange(lat_h, index), cols = fb::arange(lat_w, index);
    for (int64_t i = 0; i < N; ++i) {
        const auto& r = regions[i];
        const int64_t y0 = std::max<int64_t>(0, static_cast<int64_t>(std::round(r.y0 * h)));
        const int64_t y1 = std::min<int64_t>(h, static_cast<int64_t>(std::round(r.y1 * h)));
        const int64_t x0 = std::max<int64_t>(0, static_cast<int64_t>(std::round(r.x0 * w)));
        const int64_t x1 = std::min<int64_t>(w, static_cast<int64_t>(std::round(r.x1 * w)));
        const auto inside = rows.ge(y0).logical_and(rows.lt(y1)).unsqueeze(1)
                                .logical_and(cols.ge(x0).logical_and(cols.lt(x1)).unsqueeze(0));
        masks.select(0, i).select(0, 0).copy_(inside);
    }

    // Rounding gaps: positions where no region voted → uniform 1/N.
    auto mask_sum = (masks.device().is_cpu() ? masks.sum(0, true) : reduce_tensor(masks.contiguous(), 0, Fp32Reduction::Sum, true));   // [1, 1, h, w]
    auto gaps = mask_sum.eq(0).to(dtype);                     // [1, 1, h, w]
    {
        auto fill = gaps.expand({N, -1, -1, -1}) * (1.0 / static_cast<double>(N));
        masks = masks + fill;
    }
    // Feather the boundaries so each region's cross-attn conditioning blends smoothly across the
    // seam (a soft spatial INFLUENCE, not a hard image split). Renormalised below to a partition
    // of unity, so a wide feather just widens the blend zone — the center mixes both prompts.
    const double sigma = static_cast<double>(kRegionFeather) * plan::min(lat_h, lat_w).scalar().as_double();
    masks = gaussian_blur_hw(masks, region_feather_radius(lat_h, lat_w), sigma);
    // Renormalise (handles overlaps + the feather spread).
    mask_sum = (masks.device().is_cpu() ? masks.sum(0, true) : reduce_tensor(masks.contiguous(), 0, Fp32Reduction::Sum, true)).clamp_min(1e-8);
    masks = masks / mask_sum;
    return masks;
}

// ---------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------

torch::Tensor RegionalAttnState::mask_for_seq_len(const plan::Dim& seq_len) {
    // Drop the cache when region_masks itself changed (a hires pass rebuilt it at a new
    // resolution): entries are derived from the PREVIOUS masks, so a colliding seq_len
    // would otherwise return a stale mask.
    const void* cur = region_masks.defined() ? static_cast<const void*>(region_masks.unsafeGetTensorImpl()) : nullptr;
    if (cur != cache_basis_) { cache_.clear(); cache_basis_ = cur; }
    // (a hit compares the Dims: inside a plan's trace two lengths equal at this size are equal by a guard)
    const auto length = seq_len.scalar().as_scalar_argument();
    for (const auto& c : cache_) if (c.seq_len == seq_len) return c.mask;

    TORCH_CHECK(region_masks.defined(), "RegionalAttnState: region_masks not set");
    const auto full_h = fb::dim(region_masks, 2);
    const auto full_w = fb::dim(region_masks, 3);

    if (seq_len == full_h * full_w) {
        cache_.push_back({seq_len, region_masks});
        return region_masks;
    }

    // SDXL attention layers downscale by 1, 2, or 4 (sometimes 8). Try
    // both floor and ceil division to handle strided convs on odd dims.
    plan::Dim lh = full_h, lw = full_w;
    bool found = false;

    // Preferred: the model published the EXACT patch grid for THIS forward (Anima/Cosmos —
    // AnimaDiTImpl::forward calls set_grid after patchify). Resize straight to it, correct for
    // ANY aspect ratio — including non-square grids the scalar seq_len can't disambiguate on its
    // own (6×23, 2×69, 3×46 all = 138). This is what a non-square Anima gen needs; the mask grid
    // and the DiT grid can differ, and only the DiT knows its true [Hp, Wp].
    if (grid_published && grid_h * grid_w == seq_len) {
        lh = grid_h; lw = grid_w; found = true;
    }

    // Fallback (SDXL, no grid published): assume a square-ish uniform downscale of the mask.
    // (each test a guard: the same choice for every size the template serves)
    for (int k : {1, 2, 4, 8}) {
        if (found) break;
        const auto a = plan::floordiv(full_h, k), b = plan::floordiv(full_w, k);
        if (a >= plan::Dim(1) && b >= plan::Dim(1) && a * b == seq_len) { lh = a; lw = b; found = true; break; }
        const auto aa = plan::ceildiv(full_h, k), bb = plan::ceildiv(full_w, k);
        if (aa >= plan::Dim(1) && bb >= plan::Dim(1) && aa * bb == seq_len) { lh = aa; lw = bb; found = true; break; }
    }
    if (!found) {
        throw std::runtime_error(
            "RegionalAttnState: can't fit seq_len=" + std::to_string(length) +
            " to mask " + fb::sizes_text(region_masks) + (grid_published ? " (a published grid)" : ""));
    }

    auto resized = fb::interpolate(region_masks, {lh, lw}, "nearest");
    auto s = (resized.device().is_cpu() ? resized.sum(0, true) : reduce_tensor(resized.contiguous(), 0, Fp32Reduction::Sum, true)).clamp_min(1e-8);
    resized = resized / s;

    cache_.push_back({seq_len, resized});
    return resized;
}

// ---------------------------------------------------------------------------
// Thread-local active state
// ---------------------------------------------------------------------------

namespace {
thread_local RegionalAttnState* tls_state_ = nullptr;
}

RegionalAttnState* current_regional_state() { return tls_state_; }
void set_current_regional_state(RegionalAttnState* s) { tls_state_ = s; }

torch::Tensor regional_attend(const torch::Tensor& q, const torch::Tensor& k,
                              const torch::Tensor& v, const torch::Tensor& mask,
                              const std::vector<plan::Dim>& lengths)
{
    const auto N     = fb::raw_size(k, 0);   // (the region count: structure)
    if (!lengths.empty() && static_cast<int64_t>(lengths.size()) != N)
        throw std::logic_error("regional attention: a length for every region, or none");
    const auto H     = fb::dim(q, 1);
    const auto Lq    = fb::dim(q, 2);
    const auto inner = H * fb::dim(q, 3);
    const auto weights = fb::reshape(mask, {N, Lq, 1});
    torch::Tensor sum;
    c10::ScalarType working = q.scalar_type();
    for (int64_t region = 0; region < N; ++region) {
        auto kr = k.narrow(0, region, 1), vr = v.narrow(0, region, 1);
        if (!lengths.empty()) {   // (its own context, not the stack's padding past it)
            const auto& own = lengths[static_cast<std::size_t>(region)];
            kr = fb::narrow(kr, 2, plan::Dim(0), own);
            vr = fb::narrow(vr, 2, plan::Dim(0), own);
        }
        auto out = managed_attention(q, kr, vr, /*attn_mask=*/{}, /*dropout_p=*/0.0, /*is_causal=*/false);
        // [1, H, Lq, Dh] → [1, Lq, H*Dh]
        out = fb::view(out.transpose(1, 2).contiguous(), {1, Lq, inner});
        working = out.scalar_type();
        const auto masked = (out * weights.narrow(0, region, 1).to(working)).to(torch::kFloat);
        if (region == 0) sum = masked;
        else sum += masked;
    }
    return sum.to(working);
}

}  // namespace foxburrow
