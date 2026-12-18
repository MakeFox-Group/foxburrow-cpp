#include "foxburrow/train_adapter.hpp"

#include "foxburrow/train_adapter_gemm.hpp"
#include "foxburrow/train_autograd.hpp"
#include "foxburrow/train_loss.hpp"
#include "foxburrow/plan_access.hpp"

#include <ATen/ATen.h>

#include <atomic>
#include <cstdint>
#include <stdexcept>

namespace foxburrow::train {

namespace {

// What the production loader adds to the norm (finfo(float32).eps).
constexpr double kDoraEps = 1.1920929e-07;

at::Tensor factor(const at::Tensor& whole, const at::Tensor& a, const at::Tensor& b) {
    if (whole.defined()) return whole;
    if (!a.defined() || !b.defined())
        throw std::logic_error("training adapter factor is incomplete");
    return at::mm(a, b);
}

bool low_rank(const Adapter& adapter) {
    return adapter.kind == Adapter::Kind::Lora || adapter.kind == Adapter::Kind::LoCon;
}

// The weight delta of the forms that are not a plain low-rank pair, as a
// [out, in] matrix. These are built once per step from small factors.
at::Tensor delta_weight(const Adapter& adapter) {
    switch (adapter.kind) {
        case Adapter::Kind::LoHa:
            return factor({}, adapter.w1a, adapter.w1b) * factor({}, adapter.w2a, adapter.w2b);
        case Adapter::Kind::LoKr:
            return at::kron(factor(adapter.w1, adapter.w1a, adapter.w1b),
                            factor(adapter.w2, adapter.w2a, adapter.w2b));
        case Adapter::Kind::Full:
            return adapter.w1;
        default:
            throw std::logic_error("training adapter kind has no dense weight delta");
    }
}

// DoRA: the norm of the adapted weight W + s dW per output feature, fp32 [out].
// A low-rank pair with the frozen weight's own squared norms at hand never
// forms the [out, in] sum:
//   |W + s B A|^2 = |W|^2 + 2 s rowsum(B * (W A^T)) + s^2 rowsum((B (A A^T)) * B).
at::Tensor adapted_weight_norm(const Adapter& adapter, const at::Tensor& weight) {
    if (!weight.defined() || weight.dim() != 2)
        throw std::logic_error("DoRA requires the frozen dense weight of its layer");
    if (low_rank(adapter) && adapter.base_norm_sq.defined()) {
        const auto up = adapter.up.to(at::kFloat), down = adapter.down.to(at::kFloat);
        const auto across = at::mm(weight, adapter.down.to(weight.scalar_type()).t()).to(at::kFloat);
        const auto cross = (up * across).sum(std::vector<std::int64_t>{1});
        const auto square = (at::mm(up, at::mm(down, down.t())) * up).sum(std::vector<std::int64_t>{1});
        return (adapter.base_norm_sq + cross * (2.0 * adapter.scale)
                + square * (adapter.scale * adapter.scale)).clamp_min_(0.0).sqrt_();
    }
    const auto delta = low_rank(adapter) ? at::mm(adapter.up, adapter.down) : delta_weight(adapter);
    return at::linalg_vector_norm(weight.to(at::kFloat) + adapter.scale * delta.to(at::kFloat), 2,
                                  at::IntArrayRef{1}, false);
}

// Where a bound adapter tensor sits in the step's flat gradient, or -1.
std::int64_t sink_offset(const GradientSink* sink, const at::Tensor& tensor) {
    if (!sink || !sink->flat.defined() || !tensor.defined()) return -1;
    const auto found = sink->offsets.find(tensor.unsafeGetTensorImpl());
    return found == sink->offsets.end() ? -1 : found->second;
}

std::vector<const at::Tensor*> trained_tensors(const Adapter& adapter) {
    return {&adapter.down, &adapter.up, &adapter.w1, &adapter.w1a, &adapter.w1b,
            &adapter.w2, &adapter.w2a, &adapter.w2b, &adapter.magnitude};
}

// One adapter as its recorded operator keeps it: the tensors detached (the
// operator computes their gradients itself) and each one's place in the flat
// gradient.
struct Bound {
    Adapter adapter;
    at::Tensor flat;
    std::int64_t down = -1, up = -1, w1 = -1, w1a = -1, w1b = -1, w2 = -1, w2a = -1, w2b = -1,
                 magnitude = -1;

    Bound(const Adapter& source, const GradientSink& sink) : adapter(source), flat(sink.flat) {
        const auto take = [&](at::Tensor& tensor, std::int64_t& place) {
            if (!tensor.defined()) return;
            place = sink_offset(&sink, tensor);
            tensor = tensor.detach();
        };
        take(adapter.down, down); take(adapter.up, up);
        take(adapter.w1, w1); take(adapter.w1a, w1a); take(adapter.w1b, w1b);
        take(adapter.w2, w2); take(adapter.w2a, w2a); take(adapter.w2b, w2b);
        take(adapter.magnitude, magnitude);
    }

    // gradient * scale into the flat gradient at `place`.
    void add(std::int64_t place, const at::Tensor& gradient, double scale = 1.0) const {
        if (place < 0) throw std::logic_error("adapter gradient has no place in the flat gradient");
        accumulate_gradient(flat, place, gradient, scale);
    }

    // scale * a^T b into the flat gradient at `place`: by the library in
    // mixed precision, with no temporary, where it takes the combination.
    void add_product(std::int64_t place, const at::Tensor& a, const at::Tensor& b, double scale) const {
        if (place < 0) throw std::logic_error("adapter gradient has no place in the flat gradient");
        if (!accumulate_product(flat, place, a, b, scale)) accumulate_gradient(flat, place, at::mm(a.t(), b), scale);
    }

    // Two of them in one launch.
    void add_pair(std::int64_t first_place, const at::Tensor& first, double first_scale,
                  std::int64_t second_place, const at::Tensor& second, double second_scale) const {
        if (first_place < 0 || second_place < 0)
            throw std::logic_error("adapter gradient has no place in the flat gradient");
        accumulate_gradients(flat, first_place, first, first_scale, second_place, second, second_scale);
    }

    // A factor's gradient from the gradient of its product, or the whole's.
    void add_factored(std::int64_t whole, std::int64_t a, std::int64_t b, const at::Tensor& wa,
                      const at::Tensor& wb, const at::Tensor& gradient, double scale) const {
        if (whole >= 0) {
            add(whole, gradient, scale);
            return;
        }
        add(a, at::mm(gradient, wb.t()), scale);
        add(b, at::mm(wa.t(), gradient), scale);
    }

    // The gradients of a dense-delta form's factors from the gradient of its
    // [out, in] delta (before the adapter scale).
    void add_dense(const at::Tensor& delta_gradient) const {
        const double s = adapter.scale;
        switch (adapter.kind) {
            case Adapter::Kind::LoHa: {
                // dW = (w1a w1b) * (w2a w2b): each product's gradient is the
                // delta's gradient times the other product.
                const auto first = at::mm(adapter.w1a, adapter.w1b), second = at::mm(adapter.w2a, adapter.w2b);
                add_factored(-1, w1a, w1b, adapter.w1a, adapter.w1b, delta_gradient * second, s);
                add_factored(-1, w2a, w2b, adapter.w2a, adapter.w2b, delta_gradient * first, s);
                return;
            }
            case Adapter::Kind::LoKr: {
                // dW[(a o), (b p)] = w1[a, b] w2[o, p]: with the gradient laid
                // out as [(a b), (o p)], each factor's gradient is its product
                // with the other factor, flattened.
                const auto first = factor(adapter.w1, adapter.w1a, adapter.w1b);
                const auto second = factor(adapter.w2, adapter.w2a, adapter.w2b);
                const auto o1 = first.size(0), i1 = first.size(1), o2 = second.size(0), i2 = second.size(1);
                const auto blocks = delta_gradient.reshape({o1, o2, i1, i2}).permute({0, 2, 1, 3})
                    .reshape({o1 * i1, o2 * i2});
                const auto first_gradient = at::mv(blocks, second.reshape({-1})).view({o1, i1});
                const auto second_gradient = at::mv(blocks.t(), first.reshape({-1})).view({o2, i2});
                add_factored(w1, w1a, w1b, adapter.w1a, adapter.w1b, first_gradient, s);
                add_factored(w2, w2a, w2b, adapter.w2a, adapter.w2b, second_gradient, s);
                return;
            }
            case Adapter::Kind::Full:
                add(w1, delta_gradient, s);
                return;
            default:
                throw std::logic_error("training adapter kind has no dense weight delta");
        }
    }
};

// Whether a base layer's output can take the adapter's delta in place: dense
// rows the layer has just produced. (One part of a fused projection is a
// strided view of the whole and cannot.)
bool accumulates_in_place(const at::Tensor& base) {
    return base.dim() >= 2 && base.is_contiguous() && base.is_floating_point();
}

// [training] adapter_kernel.
std::atomic<bool> adapter_kernel{false};

// Whether the low-rank chain kernel (K-8) takes `rows` through this adapter
// into `dest`: in the forward direction rows is the layer's input and dest
// its output, in the backward direction rows is the output's gradient and
// dest the input's (only its width matters when it is not written).
bool chain_takes(const at::Tensor& rows, const Adapter& adapter, const at::Tensor& dest) {
    return adapter_kernel.load(std::memory_order_relaxed) && low_rank(adapter) && adapter.down.dim() == 2
        && adapter.up.dim() == 2 && dest.defined() && dest.dim() >= 1 && accumulates_in_place(dest)
        && lowrank_chain_supported(rows, adapter.down.size(0), dest.size(-1))
        && adapter.down.scalar_type() == rows.scalar_type() && adapter.up.scalar_type() == rows.scalar_type()
        && dest.scalar_type() == rows.scalar_type() && adapter.down.is_contiguous() && adapter.up.is_contiguous()
        && (dest.is_meta() || reinterpret_cast<std::uintptr_t>(dest.const_data_ptr()) % 4 == 0);
}

// The adapter of a linear layer as one recorded operator.
//
// Low-rank pair (A = down [r, in], B = up [out, r]):
//   T = x A^T,  D = T B^T                and for an upstream gradient G of D:
//   U = G B,  dB = G^T T,  dA = U^T x,  dX = U A.
// Dense forms (LoHa, LoKr, full): D = x dW^T with dW built from the factors;
//   d(dW) = G^T x, chained into the factors (Bound::add_dense);  dX = G dW.
// Without DoRA:  Y = base + s D,  dBase = G.
// With DoRA (magnitude m, n = |W + s dW| per output feature, detached as the
// reference does):  Y = (base - bias + s D) m / n + bias, so
//   dm = colsum(G * (base - bias + s D)) / n,  and the rest sees G m / n.
//
// Every trained tensor's gradient is final here (only this layer reads it),
// so it goes into the step's flat gradient at once. Left to the engine it
// would be a small tensor per factor per layer held until the step's graph
// finishes, each sitting in whatever pool block happened to be free --
// storage a plan cannot place.
at::Tensor adapter_linear_recorded(const Adapter& adapter, const GradientSink& sink,
    const at::Tensor& input, const at::Tensor& base_out, const at::Tensor& weight,
    const at::Tensor& bias) {
    struct Saved {
        Bound bound;
        at::Tensor input, projected, combined, ratio, inverse_norm;
        bool input_needs = false;
        Saved(const Adapter& adapter, const GradientSink& sink) : bound(adapter, sink) {}
    };
    const auto saved = std::make_shared<Saved>(adapter, sink);
    saved->input = input.detach();
    saved->input_needs = input.requires_grad();
    const bool dora = adapter.magnitude.defined();
    return differentiable("adapter_linear", {input, base_out},
        [&]() -> std::vector<at::Tensor> {
            const auto& bound = saved->bound.adapter;
            auto base = base_out.detach();
            at::Tensor delta;
            if (low_rank(bound)) {
                saved->projected = fb::linear(saved->input, bound.down);
                // The plain low-rank adapter is this GEMM and one more that
                // accumulates s T B^T straight into the base layer's output
                // (which nothing else reads): two launches, where the delta,
                // its scale and the sum were four.
                if (!dora && accumulates_in_place(base)) {
                    base.view({-1, base.size(-1)}).addmm_(
                        saved->projected.reshape({-1, bound.down.size(0)}), bound.up.t(), 1.0, bound.scale);
                    return {base};
                }
                if (!accumulates_in_place(base)) delta = fb::linear(saved->projected, bound.up);
            } else {
                delta = fb::linear(saved->input, delta_weight(bound));
            }
            if (!dora) return {base + bound.scale * delta};
            saved->inverse_norm = (adapted_weight_norm(bound, weight) + kDoraEps).reciprocal_();
            saved->ratio = (bound.magnitude.to(at::kFloat) * saved->inverse_norm).to(base.scalar_type());
            const bool biased = bias.defined() && bias.numel();
            // The bias is outside the magnitude: only x W'^T is rescaled.
            if (delta.defined()) {
                saved->combined = biased ? base - bias + bound.scale * delta : base + bound.scale * delta;
            } else {
                // Low rank on dense rows: the delta accumulates by one GEMM,
                // as without DoRA.
                saved->combined = biased ? base - bias : base;
                saved->combined.view({-1, saved->combined.size(-1)}).addmm_(
                    saved->projected.reshape({-1, bound.down.size(0)}), bound.up.t(), 1.0, bound.scale);
            }
            auto out = saved->combined * saved->ratio;
            if (biased) out.add_(bias);
            return {out};
        },
        [saved, dora](const std::vector<at::Tensor>&) -> Backward {
            return [saved, dora](const std::vector<at::Tensor>& grads) -> std::vector<at::Tensor> {
                const auto& bound = saved->bound;
                const auto& adapter = bound.adapter;
                auto upstream = grads.at(0);
                const auto out = upstream.size(-1);
                if (dora) {
                    // Column sums as a GEMM with a row of ones: accumulated in
                    // fp32 by the library, with none of the staging storage
                    // the stock reduction takes for this shape.
                    const auto product = (upstream * saved->combined).reshape({-1, out});
                    const auto by_feature = at::mm(at::ones({1, product.size(0)}, product.options()), product)
                        .reshape({-1}).to(at::kFloat);
                    bound.add(bound.magnitude, by_feature * saved->inverse_norm);
                    upstream = upstream * saved->ratio;
                }
                const auto upstream_rows = upstream.reshape({-1, out});
                const auto input_rows = saved->input.reshape({-1, saved->input.size(-1)});
                at::Tensor input_gradient;
                if (low_rank(adapter)) {
                    // s U as one GEMM (the library's own alpha), so neither
                    // dA nor dX needs a scaling pass of its own.
                    const auto rank = adapter.down.size(0);
                    auto by_rank = at::empty({upstream_rows.size(0), rank}, upstream_rows.options());
                    by_rank.addmm_(upstream_rows, adapter.up, 0.0, adapter.scale);         // s U [M, r]
                    bound.add_pair(
                        bound.up, at::mm(upstream_rows.t(), saved->projected.reshape({-1, rank})), adapter.scale,
                        bound.down, at::mm(by_rank.t(), input_rows), 1.0);
                    if (saved->input_needs)
                        input_gradient = at::mm(by_rank, adapter.down).view(saved->input.sizes());
                } else {
                    bound.add_dense(at::mm(upstream_rows.t(), input_rows));
                    if (saved->input_needs)
                        input_gradient = fb::matmul(upstream, delta_weight(adapter)) * adapter.scale;
                }
                return {input_gradient, upstream};
            };
        }, /*always_record=*/true).at(0);
}

// A channel-first tensor as rows of channels: [N, C, H, W] -> [N, H, W, C],
// a view when the tensor is stored channels-last.
at::Tensor channel_rows(const at::Tensor& tensor) { return tensor.permute({0, 2, 3, 1}); }

// The low-rank adapter of a convolution as one recorded operator (LoCon):
//   T = conv(x, A)  (A = down [r, in, kh, kw], the layer's geometry),
//   D = T B^T over channels  (B = up [out, r, 1, 1]),  Y = base + s D.
// For an upstream gradient G:  U = G B over channels,  dB = G^T T,
//   dA[., ., ky, kx] = U^T x shifted by (ky, kx)  -- one GEMM per kernel tap,
//   which needs no convolution filter-gradient algorithm --
//   dX = conv_transpose(U, A),  dBase = G.
at::Tensor adapter_conv_recorded(const Adapter& adapter, const GradientSink& sink,
    const at::Tensor& input, const at::Tensor& base_out, std::int64_t stride,
    std::int64_t padding, std::int64_t dilation) {
    struct Saved {
        Bound bound;
        at::Tensor input, kernel, projected;
        bool input_needs = false;
        Saved(const Adapter& adapter, const GradientSink& sink) : bound(adapter, sink) {}
    };
    const auto saved = std::make_shared<Saved>(adapter, sink);
    saved->input = input.detach();
    saved->input_needs = input.requires_grad();
    const bool channels_last = input.is_contiguous(at::MemoryFormat::ChannelsLast)
        && !input.is_contiguous();
    return differentiable("adapter_conv", {input, base_out},
        [&]() -> std::vector<at::Tensor> {
            const auto& bound = saved->bound.adapter;
            saved->kernel = channels_last ? bound.down.contiguous(at::MemoryFormat::ChannelsLast) : bound.down;
            saved->projected = at::conv2d(saved->input, saved->kernel, {}, {stride, stride},
                                          {padding, padding}, {dilation, dilation});
            const auto up = bound.up.reshape({bound.up.size(0), bound.up.size(1)});
            const auto delta = fb::linear(channel_rows(saved->projected), up).permute({0, 3, 1, 2});
            return {base_out.detach() + bound.scale * delta};
        },
        [saved, stride, padding, dilation](const std::vector<at::Tensor>&) -> Backward {
            return [saved, stride, padding, dilation](const std::vector<at::Tensor>& grads)
                       -> std::vector<at::Tensor> {
                const auto& bound = saved->bound;
                const auto& adapter = bound.adapter;
                const auto& upstream = grads.at(0);
                const auto rank = adapter.down.size(0), channels = adapter.down.size(1);
                const auto kernel_h = adapter.down.size(2), kernel_w = adapter.down.size(3);
                const auto out_h = upstream.size(2), out_w = upstream.size(3);
                const auto up = adapter.up.reshape({adapter.up.size(0), rank});
                const auto upstream_rows = channel_rows(upstream).reshape({-1, upstream.size(1)});
                const auto by_rank = at::mm(upstream_rows, up);                           // U [N*H*W, r]
                bound.add(bound.up, at::mm(upstream_rows.t(),
                              channel_rows(saved->projected).reshape({-1, rank})), adapter.scale);
                // The input as zero-padded rows of channels; each kernel tap
                // reads a strided window of it.
                auto padded = channel_rows(saved->input);
                if (padding > 0)
                    padded = at::constant_pad_nd(padded, {0, 0, padding, padding, padding, padding}, 0);
                std::vector<at::Tensor> taps;
                taps.reserve(static_cast<std::size_t>(kernel_h * kernel_w));
                const auto transposed = by_rank.t();
                for (std::int64_t ky = 0; ky < kernel_h; ++ky) {
                    for (std::int64_t kx = 0; kx < kernel_w; ++kx) {
                        const auto window = padded
                            .slice(1, ky * dilation, ky * dilation + (out_h - 1) * stride + 1, stride)
                            .slice(2, kx * dilation, kx * dilation + (out_w - 1) * stride + 1, stride)
                            .reshape({-1, channels});
                        taps.push_back(at::mm(transposed, window));                        // [r, in]
                    }
                }
                bound.add(bound.down, at::stack(taps, 2), adapter.scale);                 // [r, in, kh*kw]
                at::Tensor input_gradient;
                if (saved->input_needs) {
                    auto columns = by_rank.reshape({upstream.size(0), out_h, out_w, rank}).permute({0, 3, 1, 2});
                    if (saved->kernel.is_contiguous(at::MemoryFormat::ChannelsLast) && !saved->kernel.is_contiguous())
                        columns = columns.contiguous(at::MemoryFormat::ChannelsLast);
                    const auto extra_h = saved->input.size(2)
                        - ((out_h - 1) * stride - 2 * padding + dilation * (kernel_h - 1) + 1);
                    const auto extra_w = saved->input.size(3)
                        - ((out_w - 1) * stride - 2 * padding + dilation * (kernel_w - 1) + 1);
                    input_gradient = at::convolution(columns, saved->kernel, {}, {stride, stride},
                        {padding, padding}, {dilation, dilation}, /*transposed=*/true,
                        {extra_h, extra_w}, 1) * adapter.scale;
                }
                return {input_gradient, upstream};
            };
        }, /*always_record=*/true).at(0);
}

}  // namespace

void set_adapter_kernel(bool enabled) { adapter_kernel.store(enabled); }

bool adapter_sinks_directly(const Adapter& adapter, const GradientSink* sink) {
    bool any = false;
    for (const auto* tensor : trained_tensors(adapter)) {
        if (!tensor->defined()) continue;
        if (sink_offset(sink, *tensor) < 0) return false;
        any = true;
    }
    return any;
}

bool adapter_owns_base(const Adapter& adapter, const at::Tensor& input) {
    return at::GradMode::is_enabled() && low_rank(adapter) && !adapter.magnitude.defined()
        && adapter.down.dim() == 2 && input.dim() >= 2 && input.is_floating_point()
        && adapter_sinks_directly(adapter, active_gradient_sink);
}

at::Tensor adapted_linear_recorded(const Adapter& adapter, const at::Tensor& input,
                                   const at::Tensor& weight, const at::Tensor& bias) {
    struct Saved {
        Bound bound;
        at::Tensor input, projected, weight;
        bool input_needs = false;
        Saved(const Adapter& adapter, const GradientSink& sink) : bound(adapter, sink) {}
    };
    const auto saved = std::make_shared<Saved>(adapter, *active_gradient_sink);
    saved->input = input.detach();
    saved->input_needs = input.requires_grad();
    saved->weight = weight;
    return differentiable("adapted_linear", {input},
        [&]() -> std::vector<at::Tensor> {
            const auto& bound = saved->bound.adapter;
            auto out = fb::linear(saved->input, weight, bias);
            if (chain_takes(saved->input, bound, out)) {
                // The low-rank path as one launch (train_adapter_gemm.hpp).
                saved->projected = lowrank_forward(saved->input, bound.down, bound.up, out, bound.scale);
                return {out};
            }
            saved->projected = fb::linear(saved->input, bound.down);
            if (accumulates_in_place(out)) {
                out.view({-1, out.size(-1)}).addmm_(
                    saved->projected.reshape({-1, bound.down.size(0)}), bound.up.t(), 1.0, bound.scale);
                return {out};
            }
            return {out + bound.scale * fb::linear(saved->projected, bound.up)};
        },
        [saved](const std::vector<at::Tensor>&) -> Backward {
            return [saved](const std::vector<at::Tensor>& grads) -> std::vector<at::Tensor> {
                const auto& bound = saved->bound;
                const auto& adapter = bound.adapter;
                const auto& upstream = grads.at(0);
                const auto rank = adapter.down.size(0);
                const auto upstream_rows = upstream.reshape({-1, upstream.size(-1)});
                const auto input_rows = saved->input.reshape({-1, saved->input.size(-1)});
                if (chain_takes(upstream_rows, adapter, input_rows)) {
                    // G W by the library, then s U = s G B and (s U) A added
                    // to it as one launch; and the two factor gradients by
                    // the library straight into the flat gradient.
                    at::Tensor input_gradient;
                    if (saved->input_needs) input_gradient = at::mm(upstream_rows, saved->weight);
                    const auto by_rank = lowrank_backward(upstream_rows, adapter.down, adapter.up, adapter.scale,
                                                          input_gradient, /*accumulate=*/true);
                    bound.add_product(bound.up, upstream_rows, saved->projected.reshape({-1, rank}), adapter.scale);
                    bound.add_product(bound.down, by_rank, input_rows, 1.0);
                    if (!saved->input_needs) return {at::Tensor()};
                    return {input_gradient.view(saved->input.sizes())};
                }
                auto by_rank = at::empty({upstream_rows.size(0), rank}, upstream_rows.options());
                by_rank.addmm_(upstream_rows, adapter.up, 0.0, adapter.scale);             // s U [M, r]
                // dB = s G^T T and dA = (s U)^T x, each by the library
                // straight into the flat gradient.
                bound.add_product(bound.up, upstream_rows, saved->projected.reshape({-1, rank}), adapter.scale);
                bound.add_product(bound.down, by_rank, input_rows, 1.0);
                if (!saved->input_needs) return {at::Tensor()};
                // G W, then (s U) A accumulated into it by the library.
                auto input_gradient = at::mm(upstream_rows, saved->weight);
                input_gradient.addmm_(by_rank, adapter.down);
                return {input_gradient.view(saved->input.sizes())};
            };
        }, /*always_record=*/true).at(0);
}

at::Tensor apply_linear_adapter(const Adapter& adapter, const at::Tensor& input,
                                const at::Tensor& base_out, const at::Tensor& weight,
                                const at::Tensor& bias) {
    if (adapter.down.defined() && adapter.down.dim() != 2)
        throw std::logic_error("a convolution adapter is bound to a linear layer");
    if (at::GradMode::is_enabled() && adapter_sinks_directly(adapter, active_gradient_sink))
        return adapter_linear_recorded(adapter, *active_gradient_sink, input, base_out, weight, bias);
    // Nothing here asks for a gradient: gradient mode is off (previews, the
    // export check), or it is on and neither the input, the layer's output
    // nor the adapter's tensors require one (a validation forward). The
    // plain low-rank adapter is then the same two GEMMs as its recorded
    // form, accumulated into the layer's own output. (An adapter whose
    // tensors require a gradient and has no direct sink, or whose input
    // does, takes the expression below, which autograd records.)
    if (!needs_grad({input, base_out, adapter.down, adapter.up}) && low_rank(adapter)
        && !adapter.magnitude.defined() && accumulates_in_place(base_out)) {
        auto out = base_out;
        if (chain_takes(input, adapter, out)) {
            (void)lowrank_forward(input, adapter.down, adapter.up, out, adapter.scale);
            return out;
        }
        out.view({-1, out.size(-1)}).addmm_(
            fb::linear(input, adapter.down).reshape({-1, adapter.down.size(0)}), adapter.up.t(), 1.0,
            adapter.scale);
        return out;
    }
    // Otherwise the expression.
    const auto delta = low_rank(adapter)
        ? fb::linear(fb::linear(input, adapter.down), adapter.up)
        : fb::linear(input, delta_weight(adapter));
    if (!adapter.magnitude.defined()) return base_out + adapter.scale * delta;
    // DoRA: W' = m * (W + s dW) / |W + s dW|, norm per output feature, detached
    // as the DoRA reference does: the gradient reaches the direction through
    // the numerator only.
    const auto norm = adapted_weight_norm(adapter, weight).detach();
    const auto ratio = (adapter.magnitude.to(at::kFloat) / (norm + kDoraEps)).to(base_out.scalar_type());
    // The bias is outside the magnitude: only x W'^T is rescaled.
    if (bias.defined() && bias.numel())
        return (base_out - bias + adapter.scale * delta) * ratio + bias;
    return (base_out + adapter.scale * delta) * ratio;
}

at::Tensor apply_conv_adapter(const Adapter& adapter, const at::Tensor& input,
                              const at::Tensor& base_out, std::int64_t stride,
                              std::int64_t padding, std::int64_t dilation) {
    if (!low_rank(adapter) || !adapter.down.defined() || adapter.down.dim() != 4)
        throw std::logic_error("a convolution adapter must be a low-rank pair");
    if (adapter.magnitude.defined())
        throw std::logic_error("DoRA is not applied to convolution adapters");
    if (at::GradMode::is_enabled() && adapter_sinks_directly(adapter, active_gradient_sink))
        return adapter_conv_recorded(adapter, *active_gradient_sink, input, base_out, stride,
                                     padding, dilation);
    const bool channels_last = input.is_contiguous(at::MemoryFormat::ChannelsLast) && !input.is_contiguous();
    const auto kernel = channels_last ? adapter.down.contiguous(at::MemoryFormat::ChannelsLast) : adapter.down;
    const auto projected = at::conv2d(input, kernel, {}, {stride, stride}, {padding, padding},
                                      {dilation, dilation});
    const auto up = adapter.up.reshape({adapter.up.size(0), adapter.up.size(1)});
    return base_out + adapter.scale * fb::linear(channel_rows(projected), up).permute({0, 3, 1, 2});
}

}  // namespace foxburrow::train
