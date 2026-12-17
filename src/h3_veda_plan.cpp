// Veda's plans (design B12): every tensor a Veda attention call makes, declared on Meta at the planned
// layout's Dims (VedaPlannedLayout: the planner's derived symbols), in the order the real call makes them
// (h3_veda.cpp: veda_build_layout, veda_pool_video_tiles, veda_tile_logits, veda_select, h3_veda_attention).
// Nothing is computed. The layout's host counts (n_video_tiles, seg1_width, the host vectors) stay 0 and empty:
// the Meta branch of sage_attn_fp8_veda reads its counts from the tensors' Dims, never from those values. S1-checked: every size is read through fb::.
#include "foxburrow/h3_veda.hpp"
#include "foxburrow/plan_access.hpp"

#include <algorithm>
#include <stdexcept>

namespace foxburrow {

VedaTileLayout veda_meta_layout(const VedaPlannedLayout& p, torch::Device device) {
    // (the counts are the plan's: VedaPlannedLayout; the host vectors stay empty)
    VedaTileLayout layout;
    const auto options = torch::TensorOptions().device(device);
    const auto i64 = options.dtype(torch::kInt64), i32 = options.dtype(torch::kInt32);
    const auto f32 = options.dtype(torch::kFloat32);
    const auto slots = p.num_slots(), n = p.n_tiles();
    layout.gather_index = fb::empty({slots}, i64);
    layout.scatter_index = fb::empty({slots}, i64);
    // (every packed row is in exactly one slot: the rest are padding)
    layout.pad_slots = fb::empty({slots - p.seq_len}, i64);
    layout.valid_count = fb::empty({n}, i32);
    layout.block_valid = fb::empty({n * 2}, i32);
    layout.kv_ok = fb::empty({n}, options.dtype(torch::kBool));
    layout.count_f = fb::empty({p.n_video, 1, 1}, f32);
    if (p.padding) layout.pad_count_f = fb::empty({p.n_video, 1, 1}, f32);
    if (p.empty) layout.video_ok_f = fb::empty({1, p.n_video, 1}, f32);
    return layout;
}

namespace {
torch::Tensor pool_plan(const torch::Tensor& x, const VedaPlannedLayout& layout) {
    const auto n = layout.n_video, heads = fb::dim(x, 1), dim = fb::dim(x, 2);
    const auto f32 = x.options().dtype(torch::kFloat32);
    const bool widen = x.scalar_type() != torch::kFloat32;
    auto mean = fb::empty({n, heads, dim}, f32);
    if (layout.padding) { auto first = fb::empty({n, heads, dim}, f32); }
    auto lo = fb::empty({n, heads, dim}, x.options()), hi = fb::empty({n, heads, dim}, x.options());
    torch::Tensor joined;
    {
        torch::Tensor hi_wide, lo_wide;
        if (widen) {
            hi_wide = fb::empty({n, heads, dim}, f32);
            lo_wide = fb::empty({n, heads, dim}, f32);
        }
        joined = fb::empty({n, heads, dim * 3}, f32);
    }
    return fb::empty({heads, n, dim * 3}, f32);
}

torch::Tensor logits_plan(const torch::Tensor& feats_q, const torch::Tensor& proj_q) {
    const auto heads = fb::dim(feats_q, 0), n = fb::dim(feats_q, 1), dim = fb::dim(proj_q, 2);
    const auto f32 = feats_q.options();
    const bool widen = proj_q.scalar_type() != torch::kFloat32;
    torch::Tensor q_hat, k_hat;
    for (auto* hat : {&q_hat, &k_hat}) {
        torch::Tensor wide;
        if (widen) wide = fb::empty({heads, dim * 3, dim}, f32);
        *hat = fb::empty({heads, n, dim}, f32);
    }
    return fb::empty({heads, n, n}, f32);
}

VedaSelection select_plan(const torch::Tensor& scores, const VedaPlannedLayout& layout,
                          const VedaBudget& generated, const VedaBudget& reference) {
    const auto heads = fb::dim(scores, 0), n_video = layout.n_video;
    const auto f32 = scores.options();
    const auto i64 = scores.options().dtype(torch::kInt64), i32 = scores.options().dtype(torch::kInt32);
    const auto flag = scores.options().dtype(torch::kBool);
    // (veda_selection_blocks: the generated block, then the references' when tiled; their widths are the
    // planner's, veda_numbers)
    struct Block { plan::Dim n_cols; const VedaBudget* budget; plan::Dim width; };
    if (layout.widths.empty() || layout.widths.size() > 2) throw std::logic_error("veda: a plan has 1 or 2 selection blocks");
    std::vector<Block> blocks{{layout.n_video - layout.n_ref, &generated, layout.widths[0]}};
    if (layout.widths.size() == 2) blocks.push_back({layout.n_ref, &reference, layout.widths[1]});

    // (veda_select's row numbers, alive through every block)
    const auto rows = fb::arange(n_video, i64);
    std::vector<torch::Tensor> indices, counts;
    for (const auto& block : blocks) {
        if (block.budget->keeps_all()) {
            auto idx = fb::empty({block.width}, i32);
            indices.push_back(fb::empty({heads, n_video, block.width}, i32));
            counts.push_back(fb::empty({heads, n_video}, i64));
            continue;
        }
        auto s = fb::empty({heads, n_video, block.n_cols}, f32);
        { auto unusable = fb::empty({block.n_cols}, flag); }   // (the empty key tiles' mask)
        torch::Tensor own, col;
        {
            auto from = fb::empty({n_video}, flag), to = fb::empty({n_video}, flag);
            own = fb::empty({n_video}, flag);
        }
        {
            auto shifted = fb::empty({n_video}, i64);
            col = fb::empty({n_video}, i64);
        }
        {
            auto fill = fb::empty({heads, n_video, 1}, f32), gathered = fb::empty({heads, n_video, 1}, f32);
            auto chosen = fb::empty({heads, n_video, 1}, f32);
        }
        // (the run's own call: its outputs, then the kernel's scratch, the "topk" operator use)
        const auto [vals, idx] = fb::topk(s, block.width, -1, true, true);
        torch::Tensor allowed;
        {
            auto extra = fb::empty({n_video}, i64);   // (bresenham_extra's upload)
            allowed = fb::empty({n_video}, i64);
        }
        const auto position = fb::arange(block.width, i64);
        torch::Tensor keep;
        {
            auto within = fb::empty({1, n_video, block.width}, flag);
            auto finite = fb::empty({heads, n_video, block.width}, flag);
            keep = fb::empty({heads, n_video, block.width}, flag);
        }
        {
            auto shifted = fb::empty({heads, n_video, block.width}, i64);
            indices.push_back(fb::empty({heads, n_video, block.width}, i32));
        }
        counts.push_back(fb::empty({heads, n_video}, i64));
    }
    VedaSelection selection;
    // (the first segment's width is a value the kernel takes; a plan never reads it)
    plan::Dim width = 0;
    for (const auto& block : blocks) width += block.width;
    selection.tile_index = indices.size() == 1 ? indices.front() : fb::empty({heads, n_video, width}, i32);
    {
        torch::Tensor scaled, packed;
        if (counts.size() > 1) {
            scaled = fb::empty({heads, n_video}, i64);
            packed = fb::empty({heads, n_video}, i64);
        }
        selection.tile_count = fb::empty({heads, n_video}, i32);
    }
    return selection;
}
}  // namespace

torch::Tensor veda_attention_plan(const torch::Tensor& q, H3VedaCtx& ctx) {
    const auto seq_len = fb::dim(q, 0), heads = fb::dim(q, 1), dim = fb::dim(q, 2);
    const auto device = q.device();
    auto out = fb::empty({seq_len + 1, heads, dim}, q.options());
    const auto& proj_q = ctx.bundle->proj_q.at(static_cast<std::size_t>(ctx.layer));
    for (const auto& group : ctx.groups_for(ctx.layer, device)) {
        const auto& planned = ctx.planned_for(group.shape);
        if (seq_len != planned.seq_len) throw std::logic_error("veda: the attention call does not match the planned layout");
        const auto& layout = ctx.layouts.at(std::make_tuple(group.shape.t, group.shape.h, group.shape.w));
        // (h3_veda_attention's head chunks: a floordiv of the byte bound, the loop's count a guard)
        const auto per_head = planned.num_slots() * dim * static_cast<std::int64_t>(q.element_size());
        const auto step = plan::max(1, plan::floordiv(static_cast<std::int64_t>(ctx.chunk_bytes), per_head));
        const plan::Dim count = group.count;
        for (plan::Dim offset = 0; offset < count; offset += step) {
            const auto chunk_heads = plan::min(step, count - offset);
            const auto tiled = [&] { return fb::empty({planned.num_slots(), chunk_heads, dim}, q.options()); };
            auto q_t = tiled(), k_t = tiled();
            torch::Tensor scores;
            {
                auto feats_q = pool_plan(q_t, planned), feats_k = pool_plan(k_t, planned);
                const auto picked = [&] { return fb::empty({chunk_heads, dim * 3, dim}, proj_q.options()); };
                auto pq = picked(), pk = picked();
                scores = logits_plan(feats_q, pq);
            }
            auto selection = select_plan(scores, planned, ctx.generated, ctx.reference);
            scores.reset();
            auto v_t = tiled();
            auto o_t = veda_sparse_attention(q_t, k_t, v_t, selection, layout);
        }
    }
    return fb::narrow(out, 0, 0, seq_len);
}

}  // namespace foxburrow
