#include "foxburrow/regional.hpp"
#include "foxburrow/attention_plan.hpp"
#include "foxburrow/reduction_plan.hpp"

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

// Separable Gaussian blur over H,W of a [N,1,H,W] mask (each region blurred independently),
// replicate-padded so edge regions keep their weight. sigma is in latent units.
static torch::Tensor gaussian_blur_hw(const torch::Tensor& m, double sigma) {
    const int64_t H = m.size(2), W = m.size(3);
    int radius = static_cast<int>(std::ceil(3.0 * sigma));
    radius = std::min<int>(radius, static_cast<int>(std::min(H, W)) - 1);
    if (radius < 1 || sigma <= 0.0) return m;
    const int k = 2 * radius + 1;
    auto idx = torch::arange(-radius, radius + 1,
                             torch::TensorOptions().dtype(torch::kFloat32).device(m.device()));
    auto g = torch::exp(-(idx * idx) / (2.0 * sigma * sigma));
    g = g / (g.device().is_cpu() ? g.sum() : reduce_tensor(g, -1, Fp32Reduction::Sum));
    namespace F = torch::nn::functional;
    auto mf = m.to(torch::kFloat32);
    mf = F::conv2d(F::pad(mf, F::PadFuncOptions({0, 0, radius, radius}).mode(torch::kReplicate)),
                   g.view({1, 1, k, 1}));
    mf = F::conv2d(F::pad(mf, F::PadFuncOptions({radius, radius, 0, 0}).mode(torch::kReplicate)),
                   g.view({1, 1, 1, k}));
    return mf.to(m.scalar_type());
}

torch::Tensor build_region_masks(const std::vector<RegionInfo>& regions,
                                 int64_t lat_h, int64_t lat_w,
                                 torch::Device device, c10::ScalarType dtype,
                                 float feather_frac)
{
    TORCH_CHECK(!regions.empty(), "build_region_masks: regions empty");
    const int64_t N = static_cast<int64_t>(regions.size());

    auto opts = torch::TensorOptions().dtype(dtype).device(device);
    auto masks = torch::zeros({N, 1, lat_h, lat_w}, opts);

    for (int64_t i = 0; i < N; ++i) {
        const auto& r = regions[i];
        int64_t y0 = static_cast<int64_t>(std::round(r.y0 * lat_h));
        int64_t y1 = static_cast<int64_t>(std::round(r.y1 * lat_h));
        int64_t x0 = static_cast<int64_t>(std::round(r.x0 * lat_w));
        int64_t x1 = static_cast<int64_t>(std::round(r.x1 * lat_w));
        y0 = std::max<int64_t>(0, y0);
        y1 = std::min<int64_t>(lat_h, y1);
        x0 = std::max<int64_t>(0, x0);
        x1 = std::min<int64_t>(lat_w, x1);
        if (y0 < y1 && x0 < x1) {
            masks.index({i, 0,
                         torch::indexing::Slice(y0, y1),
                         torch::indexing::Slice(x0, x1)}).fill_(1.0);
        }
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
    if (feather_frac > 0.0f) {
        const double sigma = static_cast<double>(feather_frac) *
                             static_cast<double>(std::min(lat_h, lat_w));
        masks = gaussian_blur_hw(masks, sigma);
    }
    // Renormalise (handles overlaps + the feather spread).
    mask_sum = (masks.device().is_cpu() ? masks.sum(0, true) : reduce_tensor(masks.contiguous(), 0, Fp32Reduction::Sum, true)).clamp_min(1e-8);
    masks = masks / mask_sum;
    return masks;
}

// ---------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------

torch::Tensor RegionalAttnState::mask_for_seq_len(int64_t seq_len) {
    // Drop the cache when region_masks itself changed (a hires pass rebuilt it at a new
    // resolution): entries are derived from the PREVIOUS masks, so a colliding seq_len
    // would otherwise return a stale mask.
    const void* cur = region_masks.defined() ? static_cast<const void*>(region_masks.unsafeGetTensorImpl()) : nullptr;
    if (cur != cache_basis_) { cache_.clear(); cache_basis_ = cur; }
    for (const auto& c : cache_) if (c.seq_len == seq_len) return c.mask;

    TORCH_CHECK(region_masks.defined(), "RegionalAttnState: region_masks not set");
    const int64_t full_h = region_masks.size(2);
    const int64_t full_w = region_masks.size(3);

    if (seq_len == full_h * full_w) {
        cache_.push_back({seq_len, region_masks});
        return region_masks;
    }

    // SDXL attention layers downscale by 1, 2, or 4 (sometimes 8). Try
    // both floor and ceil division to handle strided convs on odd dims.
    int64_t lh = full_h, lw = full_w;
    bool found = false;

    // Preferred: the model published the EXACT patch grid for THIS forward (Anima/Cosmos —
    // AnimaDiTImpl::forward calls set_grid after patchify). Resize straight to it, correct for
    // ANY aspect ratio — including non-square grids the scalar seq_len can't disambiguate on its
    // own (6×23, 2×69, 3×46 all = 138). This is what a non-square Anima gen needs; the mask grid
    // and the DiT grid can differ, and only the DiT knows its true [Hp, Wp].
    if (grid_h > 0 && grid_w > 0 && grid_h * grid_w == seq_len) {
        lh = grid_h; lw = grid_w; found = true;
    }

    // Fallback (SDXL, no grid published): assume a square-ish uniform downscale of the mask.
    for (int k : {1, 2, 4, 8}) {
        if (found) break;
        const int64_t a = full_h / k, b = full_w / k;
        if (a >= 1 && b >= 1 && a * b == seq_len) { lh = a; lw = b; found = true; break; }
        const int64_t aa = (full_h + k - 1) / k, bb = (full_w + k - 1) / k;
        if (aa >= 1 && bb >= 1 && aa * bb == seq_len) { lh = aa; lw = bb; found = true; break; }
    }
    if (!found) {
        throw std::runtime_error(
            "RegionalAttnState: can't fit seq_len=" + std::to_string(seq_len) +
            " to mask [" + std::to_string(full_h) + "," + std::to_string(full_w) + "]"
            " (published grid " + std::to_string(grid_h) + "x" + std::to_string(grid_w) + ")");
    }

    auto resized = torch::nn::functional::interpolate(
        region_masks,
        torch::nn::functional::InterpolateFuncOptions()
            .size(std::vector<int64_t>{lh, lw})
            .mode(torch::kNearest));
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
                              const torch::Tensor& v, const torch::Tensor& mask)
{
    const auto N     = k.size(0);
    const auto H     = q.size(1);
    const auto Lq    = q.size(2);
    const auto inner = H * q.size(3);
    const auto weights = mask.reshape({N, Lq, 1});
    torch::Tensor sum;
    c10::ScalarType working = q.scalar_type();
    for (int64_t region = 0; region < N; ++region) {
        auto out = managed_attention(q, k.narrow(0, region, 1), v.narrow(0, region, 1),
                                     /*attn_mask=*/{}, /*dropout_p=*/0.0, /*is_causal=*/false);
        // [1, H, Lq, Dh] → [1, Lq, H*Dh]
        out = out.transpose(1, 2).contiguous().view({1, Lq, inner});
        working = out.scalar_type();
        const auto masked = (out * weights.narrow(0, region, 1).to(working)).to(torch::kFloat);
        if (region == 0) sum = masked;
        else sum += masked;
    }
    return sum.to(working);
}

}  // namespace foxburrow
