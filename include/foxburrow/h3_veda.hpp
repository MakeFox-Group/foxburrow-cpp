// h3_veda.hpp — Veda learned sparse attention for the MiniMax-H3 DiT.
//
// A port of veda-sparse/Veda-on-ComfyUI (MIT; Han et al., "Veda: Scalable Video
// Diffusion via Distilled Sparse Attention", ICML 2026). A small distilled
// predictor says, per DiT block and head, which key TILES of the video each
// query tile needs; attention is then computed over those tiles only.
//
// THE RULES BELOW ARE A CONTRACT. The released predictors and their tile plans
// were trained against exactly this tile order, pooling, scoring and selection
// (the reference's core/tiling.py, plans.py, predictor.py, selection.py), so
// none of it may drift:
//
//   * A tile is 128 rows. A tile shape (t, h, w), t*h*w = 128, cuts a span's
//     (T, H, W) token grid into boxes; box order is (h-block, w-block,
//     t-block), outer to inner; rows inside a box are t, h, w row-major, and
//     the real rows are compacted to the front, so a tile's real rows are
//     always a prefix.
//   * Rows outside every tiled span (text, audio) are "global": chunked into
//     128-row tiles in sequence order, after the tiles of all spans. Global
//     tiles are dense in both directions.
//   * Only the video -> video quadrant is sparse: per query tile a top-k over
//     the key tiles' scores. The video columns split into the reference block
//     (keyframe conditioning) and the generated block (the target video), each
//     with its own top-k and budget. A query tile's own tile is always kept.
//   * A ratio budget is equal-kernel-cost: ratio * n_ideal^2 / n_cols key
//     tiles per query tile, n_ideal = ceil(real tokens / 128); its fractional
//     part is spread over the query tiles by a Bresenham pattern.
//   * The tile shape of every (block, head) comes from the plan searched for
//     the nearest trained geometry: nearest aspect ratio, then nearest length,
//     then least padding.
//
// The attention arithmetic is the burrow's own SageAttention2++ (INT8 QK, FP8
// PV; src/sage/qattn/qk_int_sv_f8_veda_sm89.cuh), not the reference's INT8 QK
// / fp16 PV: sparsity sits on top of the precision the dense path already has.
//
// q, k, v reach this module after QK-norm and RoPE, [S, H, D], exactly what the
// dense kernel would consume.
#pragma once

#include "foxburrow/plan_dim.hpp"

#include <torch/torch.h>

#include <array>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

namespace foxburrow {

constexpr int64_t kVedaTile = 128;

struct VedaTileShape {
    int64_t t = 0, h = 0, w = 0;
    bool operator==(const VedaTileShape& o) const { return t == o.t && h == o.h && w == o.w; }
    bool operator<(const VedaTileShape& o) const {
        return std::tie(t, h, w) < std::tie(o.t, o.h, o.w);
    }
    VedaTileShape transposed() const { return {t, w, h}; }
    std::array<int64_t, 3> padded_grid(const std::array<int64_t, 3>& grid) const;
    int64_t num_tiles(const std::array<int64_t, 3>& grid) const;
    // "8x4x4". Throws unless the three extents multiply to 128.
    static VedaTileShape parse(const std::string& text);
    std::string str() const;
};

// Every power-of-two (t, h, w) with product 128, sorted.
std::vector<VedaTileShape> veda_all_shapes();
// The shape with the least padding on `grid` (the rule for tiled conditions);
// ties go to the most cubic, then the lexicographic first.
VedaTileShape veda_least_padding_shape(const std::array<int64_t, 3>& grid);

// Keep budget of one column block: a keep ratio or a tile count.
struct VedaBudget {
    bool   is_tiles = false;
    double value    = 1.0;      // keep ratio (1 - sparsity), or key tiles per query tile
    bool   keeps_all() const { return !is_tiles && value >= 1.0; }
    double per_row(int64_t real_tokens, int64_t n_cols) const;
    std::string str() const;
};

// Which tile shape every (block, head) uses on one geometry.
struct VedaPlan {
    std::string name;                           // e.g. "16x9_t37"
    std::array<int64_t, 3> grid{0, 0, 0};       // target token grid (T, H, W) it was searched on
    std::vector<VedaTileShape> shapes;          // distinct shapes
    std::vector<std::vector<int>> head_shape;   // [layers][heads] index into shapes
    VedaPlan transposed() const;                // the H<->W mirrored plan
};

struct VedaPlanChoice {
    VedaPlan plan;
    bool     exact = false;     // searched on exactly this grid
    std::string how;            // for the log
};

// A predictor bundle: the projections plus the plans they were trained against
// (format "miowtion-veda-predictor-v1").
struct VedaBundle {
    std::filesystem::path path;
    int     num_layers = 0;
    int     num_heads  = 0;
    int64_t head_dim   = 0;
    VedaBudget generated;       // trained budget on the generated video
    VedaBudget reference;       // and on the reference spans
    std::vector<VedaPlan> plans;                // in file order
    std::vector<torch::Tensor> proj_q, proj_k;  // per layer [H, 3D, D] bf16 on the device

    // Plan for a target token grid (T, H, W). Never fails: a plan of another
    // size still tiles any grid, it is only outside the training data.
    VedaPlanChoice select(const std::array<int64_t, 3>& grid) const;
    std::size_t device_bytes() const;

    // Reads the file strictly (every tensor present and of the declared shape)
    // and puts the projections on `device` in bf16. Throws std::runtime_error
    // with a message naming the file on any mismatch.
    static std::shared_ptr<VedaBundle> load(const std::filesystem::path& path, torch::Device device);
    // Device bytes load() will hold, from the header alone.
    static std::size_t resident_bytes(const std::filesystem::path& path);
};

// A video-like span of the packed sequence: rows [start, start + T*H*W),
// T, H, W row-major.
struct VedaSpan {
    int64_t start = 0;
    std::array<int64_t, 3> grid{0, 0, 0};
    int64_t rows() const { return grid[0] * grid[1] * grid[2]; }
};

struct VedaLayoutSpec {
    int64_t seq_len = 0;
    VedaSpan target;                    // the generated video
    std::vector<VedaSpan> references;   // tiled conditions, in packed order (before the target)
};

// One permutation of the packed sequence into tile order, and its constants.
// Built once per (geometry, tile shape) and reused on every call.
struct VedaTileLayout {
    int64_t n_video_tiles = 0;   // tiles of all tiled spans: references, then the target
    int64_t n_ref_tiles   = 0;   // leading tiles that belong to reference spans
    int64_t n_global_tiles = 0;  // trailing tiles of global rows
    int64_t ref_tokens = 0, target_tokens = 0, seq_len = 0;
    int64_t n_tiles() const { return n_video_tiles + n_global_tiles; }
    int64_t num_slots() const { return n_tiles() * kVedaTile; }

    torch::Tensor gather_index;         // [N] int64: packed row of every slot, padding -> the tile's first row
    torch::Tensor scatter_index;        // [N] int64: the same, padding -> row S (a spare row)
    torch::Tensor pad_slots;            // [P] int64: slots that are padding
    torch::Tensor valid_count;          // [n_tiles] int32: real rows per tile (a prefix)
    torch::Tensor block_valid;          // [2 * n_tiles] int32: real rows per 64-row key block
    torch::Tensor kv_ok;                // [n_tiles] bool: the tile has a real row
    torch::Tensor count_f;              // [n_video_tiles, 1, 1] fp32: max(valid_count, 1)
    torch::Tensor pad_count_f;          // [n_video_tiles, 1, 1] fp32: padding slots per tile; undefined when none
    torch::Tensor video_ok_f;           // [1, n_video_tiles, 1] fp32: 1 for a tile with a real row; undefined when all have
    std::vector<int32_t> host_valid_count;   // valid_count on the host (selection widths)
};

// The selection's blocks of a layout (selection.py): the generated block first (the kernel's first list
// segment), then the references' when they are tiled. A block's list width is every key tile with a real
// row when its budget keeps all, else the budget's k_hi.
struct VedaSelectionBlock { int64_t start, stop; const VedaBudget* budget; int64_t real_tokens; };
std::vector<VedaSelectionBlock> veda_selection_blocks(const VedaTileLayout& layout, const VedaBudget& generated,
                                                      const VedaBudget& reference);
int64_t veda_block_width(const VedaSelectionBlock& block, const VedaTileLayout& layout);

// A plan's view of one tile shape's layout (design B12): the counts are Dims (the planner's derived symbols,
// computed per job by veda_numbers), the two flags structure. Every tensor of the sparse path is a formula of
// these.
struct VedaPlannedLayout {
    plan::Dim n_video, n_ref, n_global, seq_len;
    bool padding = false;               // some video tile has padding slots (pad_count_f exists)
    bool empty = false;                 // some video tile has no real row (video_ok_f exists)
    std::vector<plan::Dim> widths;      // per selection block, generated first
    plan::Dim n_tiles() const { return n_video + n_global; }
    plan::Dim num_slots() const { return n_tiles() * kVedaTile; }
};

// `spans`: the tiled spans in packed order, each with its tile shape; the LAST
// one is the target. Throws std::invalid_argument on overlap or overrun.
VedaTileLayout veda_build_layout(const std::vector<std::pair<VedaSpan, VedaTileShape>>& spans,
                                 int64_t seq_len, torch::Device device);

// Tile-ordered rows of the heads `heads` ([H'] int64 on x's device):
// x [S, H, D] -> [N, H', D], padding slots zero.
torch::Tensor veda_gather_tiles(const torch::Tensor& x, const VedaTileLayout& layout,
                                const torch::Tensor& heads);

// Masked mean / max / min over the real rows of every video tile ("TripPool"):
// x [N, H', D] tile order -> [H', n_video_tiles, 3D] fp32, exactly 0 for an
// empty tile.
torch::Tensor veda_pool_video_tiles(const torch::Tensor& x, const VedaTileLayout& layout);

// Block logits: feats [H', n, 3D] fp32, proj [H', 3D, D] -> [H', n_q, n_k] fp32.
torch::Tensor veda_tile_logits(const torch::Tensor& feats_q, const torch::Tensor& feats_k,
                               const torch::Tensor& proj_q, const torch::Tensor& proj_k);

// The kept key tiles of every video query tile, as the sparse kernel takes
// them (src/sage/qattn/veda_attn.h): two segments, the generated block first.
struct VedaSelection {
    torch::Tensor tile_index;   // [H', n_video_tiles, list_width] int32
    torch::Tensor tile_count;   // [H', n_video_tiles] int32, two packed prefix lengths
    int64_t seg1_width = 0;     // width of the first (generated) segment
    // Tile pairs kept (statistics). Computed from the budget on the host, so it
    // is an upper bound in a block that has empty key tiles.
    double kept = 0.0;
};
VedaSelection veda_select(const torch::Tensor& scores, const VedaTileLayout& layout,
                          const VedaBudget& generated, const VedaBudget& reference);

// Block-sparse attention on tile-ordered tensors: q, k, v [N, H', D] (bf16 or
// fp16) -> [N, H', D]. Requires sage_fp8_supported() on the device.
torch::Tensor veda_sparse_attention(const torch::Tensor& q, const torch::Tensor& k,
                                    const torch::Tensor& v, const VedaSelection& selection,
                                    const VedaTileLayout& layout);

// The same attention in fp32 with no quantisation, token level, O(N^2) memory:
// the ground truth the kernel is checked against. Small problems only.
torch::Tensor veda_reference_attention(const torch::Tensor& q, const torch::Tensor& k,
                                       const torch::Tensor& v, const VedaSelection& selection,
                                       const VedaTileLayout& layout);

// Per-denoise state. Set by the H3 pipeline for the duration of one denoise
// (H3VedaScope); consulted by every DiT block's attention. `enabled` false =
// the ordinary dense path.
struct H3VedaCtx {
    bool enabled = false;
    std::shared_ptr<const VedaBundle> bundle;
    VedaLayoutSpec spec;
    VedaPlanChoice choice;
    VedaBudget generated, reference;
    // The DiT block now running, set by the DiT's block loop; -1 outside it
    // (the token refiner, which is never sparse).
    int layer = -1;
    // Bound of one tile-ordered q / k / v / out copy of a head chunk.
    std::size_t chunk_bytes = 256ull << 20;

    // Section profiling ([minimax_h3] attn_profile): synchronises the device
    // around each section, so read the figures as attribution, not speed.
    bool profile = false;
    enum Section : int { kGather = 0, kScore, kSelect, kAttend, kScatter, kSections };
    static const char* section_name(int s);
    double section_ms[kSections] = {};

    // Statistics, in host arithmetic (nothing is read back from the device).
    double kept_pairs = 0.0;     // tile pairs kept in the sparse quadrant
    double video_pairs = 0.0;    // head x query tile x key tile pairs of the sparse quadrant
    double work_blocks = 0.0;    // dense share of the work in 128x128 blocks (global rows / columns)
    double dense_blocks = 0.0;   // what full attention would have been
    int64_t calls = 0;
    // Share of full-attention work actually done, 0 when nothing ran.
    double compute_fraction() const;

    // In a plan's trace (Meta): each tile shape's layout as the planner's Dims, set before h3_veda_prepare.
    std::map<std::tuple<int64_t, int64_t, int64_t>, VedaPlannedLayout> planned;
    const VedaPlannedLayout& planned_for(const VedaTileShape& shape) const;

    // Caches, per geometry.
    struct HeadGroup { VedaTileShape shape; torch::Tensor heads; int64_t count = 0; };
    std::map<std::tuple<int64_t, int64_t, int64_t>, VedaTileLayout> layouts;
    std::map<int, std::vector<HeadGroup>> head_groups;
    const VedaTileLayout& layout_for(const VedaTileShape& shape, torch::Device device);
    const std::vector<HeadGroup>& groups_for(int layer, torch::Device device);
};

H3VedaCtx* current_h3_veda();
class H3VedaScope {
public:
    explicit H3VedaScope(H3VedaCtx* ctx);
    ~H3VedaScope();
    H3VedaScope(const H3VedaScope&) = delete;
    H3VedaScope& operator=(const H3VedaScope&) = delete;
private:
    H3VedaCtx* previous_;
};

// What the pipeline knows of one clip's packed sequence.
struct H3VedaGeometry {
    int64_t seq_len = 0;       // packed rows
    int64_t text_len = 0;      // prompt rows, first in the pack
    int64_t cond_rows = 0;     // keyframe conditioning rows, right after the text
    int64_t video_start = 0;   // first row of the target video (the last segment)
    int64_t lat_t = 0, grid_h = 0, grid_w = 0;   // target token grid
};

// A job's Veda numbers (design B12), computed by the run's own functions (h3_veda_prepare's choice, the
// layouts, the selection widths): the chosen plan and the flags are a plan key's structure, the counts and
// widths its derived symbols. One entry per tile shape the plan uses, in VedaTileShape order.
struct VedaShapeNumbers {
    VedaTileShape shape;
    int64_t n_video = 0, n_ref = 0, n_global = 0;
    bool padding = false, empty = false;
    bool slack = false;   // some slot holds no packed row (pad_slots is not empty)
    std::vector<int64_t> widths;
};
struct VedaNumbers {
    std::string plan;
    std::vector<VedaShapeNumbers> shapes;
};
VedaNumbers veda_numbers(const std::filesystem::path& predictor, const H3VedaGeometry& geometry, int heads,
                         int64_t head_dim, int layers);

// The plan of one Veda attention call (h3_veda_plan.cpp): every tensor the real call makes, at the planned
// layout's Dims, in the same order. q is a Meta tensor [S, H, D].
torch::Tensor veda_attention_plan(const torch::Tensor& q, H3VedaCtx& ctx);
// The layout's device tensors on Meta at the planned Dims, in veda_build_layout's order.
VedaTileLayout veda_meta_layout(const VedaPlannedLayout& planned, torch::Device device);

struct MinimaxH3Pack;
struct MinimaxH3Config;
// The geometry of a pack built at plain sizes (a job's, or the planner's at the job's): the target video is
// the pack's last segment, its token grid the latent's over the patch.
H3VedaGeometry h3_veda_geometry(const MinimaxH3Pack& pack, const MinimaxH3Config& config);

// Arms `ctx` for one denoise: loads the predictor onto `device`, checks it
// against the DiT (heads, head_dim, layers), lays out the spans and picks the
// tile plan. Returns the line that describes the choice. Throws
// std::runtime_error when the predictor cannot serve this DiT: a clip asked to
// run sparse must not quietly run dense.
std::string h3_veda_prepare(H3VedaCtx& ctx, const std::filesystem::path& predictor,
                            const H3VedaGeometry& geometry, int heads, int64_t head_dim,
                            int layers, torch::Device device);

// Whether block `ctx.layer` runs sparse on this call.
bool h3_veda_active(const H3VedaCtx* ctx);

// One Veda attention call: q, k, v [S, H, D] -> [S, H, D] in q's dtype.
torch::Tensor h3_veda_attention(const torch::Tensor& q, const torch::Tensor& k,
                                const torch::Tensor& v, H3VedaCtx& ctx);

}  // namespace foxburrow
