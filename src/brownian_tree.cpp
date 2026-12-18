// Byte-faithful port of A1111/Forge's BrownianTreeNoiseSampler stack — see
// the header for the call chain. Three layers:
//
//   1) SeedSequence — a literal C++ port of NumPy's
//      `numpy/random/bit_generator.pyx` (entropy + spawn_key → uint32 stream).
//      torchsde derives every per-node seed via
//      `np.random.SeedSequence(entropy=user_seed, spawn_key=(path,depth),
//                              pool_size=24).generate_state(4)[0]`.
//      Bit-faithful reproduction REQUIRES the same mix algorithm; nothing in
//      the standard library matches it (SeedSequence is documented in NEP 19,
//      implementation in `bit_generator.pyx`). Constants and the assemble/mix
//      loops below are transcribed directly from there.
//
//   2) BrownianInterval — a lazy dyadic binary tree of intervals over the
//      configured [t0, t1]. Each node has a uint32 W-seed derived from
//      SeedSequence; on query we descend, building children on demand and
//      computing each interval's W via the Brownian-bridge midpoint formula
//      (mean = (left_diff/h)·W_parent, var = left_diff·right_diff/h). Output
//      is independent of cache size and query order — purely a function of
//      (entropy, t-bounds, pool_size, halfway_tree, latent shape/dtype/device).
//
//   3) BatchedBrownianTree + the noise-sampler wrapper — one tree per batch
//      element (when seeds is per-image, A1111's
//      `BatchedBrownianTree.batched=True` path) or one shared tree (single
//      seed → the `batched=False` path). Tracks the `sign` from the canonical
//      `sort(t0, t1)` so a query with reversed arguments returns the negated
//      increment (k-diff line 88).

#include "foxburrow/brownian_tree.hpp"
#include "foxburrow/plan_access.hpp"

#include <ATen/core/Generator.h>
#include <c10/core/DeviceType.h>
#include <ATen/cuda/CUDAGeneratorImpl.h>
#include <ATen/CPUGeneratorImpl.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <memory>
#include <mutex>
#include <random>
#include <vector>

namespace foxburrow {

// ---------------------------------------------------------------------------
// Layer 1: NumPy SeedSequence (verbatim port of bit_generator.pyx).
// ---------------------------------------------------------------------------
//
// Algorithm constants (numpy/random/bit_generator.pyx):
//   INIT_A     = 0x43b0d7e5      MULT_A     = 0x931e8875
//   INIT_B     = 0x8b51f9dd      MULT_B     = 0x58f38ded
//   MIX_MULT_L = 0xca01f9dd      MIX_MULT_R = 0x4973f715
//   XSHIFT     = 16
//
// Pipeline:
//   assembled = coerce(entropy) ++ coerce(spawn_key)        (all uint32)
//   pool[i]   = hashmix(assembled[i] or 0, &hash_const)     for i in [0,P)
//   pool[d]   = mix(pool[d], hashmix(pool[s], &hash_const)) for s != d in [0,P)
//   pool[d]   = mix(pool[d], hashmix(assembled[i], &hash_const))  for i in [P, len)
//   state[i]  = pool[i%P] ^ const; const *= MULT_B; state[i] *= const; state[i] ^= state[i]>>16

namespace {

constexpr std::uint32_t kInitA     = 0x43b0d7e5u;
constexpr std::uint32_t kMultA     = 0x931e8875u;
constexpr std::uint32_t kInitB     = 0x8b51f9ddu;
constexpr std::uint32_t kMultB     = 0x58f38dedu;
constexpr std::uint32_t kMixMultL  = 0xca01f9ddu;
constexpr std::uint32_t kMixMultR  = 0x4973f715u;
constexpr std::uint32_t kXShift    = 16u;

inline std::uint32_t hashmix(std::uint32_t value, std::uint32_t& hash_const) {
    value      = value ^ hash_const;
    hash_const = hash_const * kMultA;
    value      = value * hash_const;
    value      = value ^ (value >> kXShift);
    return value;
}

inline std::uint32_t mix(std::uint32_t x, std::uint32_t y) {
    // Per NumPy's `mix`: arithmetic in uint32 (defined wrap-around).
    std::uint32_t r = kMixMultL * x - kMixMultR * y;
    r ^= (r >> kXShift);
    return r;
}

// _int_to_uint32_array — little-endian split, NO trailing zero. 0 → [0].
// NumPy accepts arbitrary Python ints; A1111 seeds fit in 64 bits at most
// (k-diff fallback is `torch.randint(0, 2**63 - 1, [])`), so int64 plus a
// single high-bit overflow word covers every legal entropy value.
inline std::vector<std::uint32_t> int_to_uint32_array(std::uint64_t n) {
    std::vector<std::uint32_t> out;
    if (n == 0) { out.push_back(0); return out; }
    while (n != 0) {
        out.push_back(static_cast<std::uint32_t>(n & 0xFFFFFFFFu));
        n >>= 32;
    }
    return out;
}

// NumPy's `_coerce_to_uint32_array` — for our (int entropy, tuple spawn_key)
// case we never see strings/bytes; concatenate per-element little-endian arrays.
inline void coerce_tuple_to_uint32(const std::vector<std::uint64_t>& tup,
                                   std::vector<std::uint32_t>& out) {
    for (auto v : tup) {
        auto chunk = int_to_uint32_array(v);
        out.insert(out.end(), chunk.begin(), chunk.end());
    }
}

class SeedSequence {
public:
    // entropy + spawn_key both as little-endian-uint32 arrays already. pool_size
    // is fixed at 24 by torchsde's BrownianTree wrapper, but kept parameterised
    // so the implementation matches NumPy 1:1 for any pool_size.
    SeedSequence(std::uint64_t entropy,
                 const std::vector<std::uint64_t>& spawn_key,
                 std::size_t pool_size)
        : pool_(pool_size, 0u)
    {
        // NumPy's `get_assembled_entropy` (bit_generator.pyx):
        //   run_entropy   = coerce(entropy)
        //   spawn_entropy = coerce(spawn_key)        // tuple → flat uint32
        //   if spawn_entropy is non-empty AND run_entropy < pool_size:
        //       run_entropy = run_entropy ++ zeros(pool_size − len)
        //   assembled = run_entropy ++ spawn_entropy
        // This forces spawn_key to land AT/beyond position pool_size so it
        // folds in via phase 3 of mix_entropy — never via the initial pool
        // fill. Skipping the pad makes spawn_key entries overwrite the
        // single-uint32 entropy in the pool fill instead, producing wrong
        // states (every per-node W_seed off).
        auto run_entropy = int_to_uint32_array(entropy);
        std::vector<std::uint32_t> spawn_entropy;
        coerce_tuple_to_uint32(spawn_key, spawn_entropy);
        if (!spawn_entropy.empty() && run_entropy.size() < pool_size) {
            run_entropy.resize(pool_size, 0u);
        }
        std::vector<std::uint32_t> assembled;
        assembled.reserve(run_entropy.size() + spawn_entropy.size());
        assembled.insert(assembled.end(), run_entropy.begin(), run_entropy.end());
        assembled.insert(assembled.end(), spawn_entropy.begin(), spawn_entropy.end());
        mix_entropy(assembled);
    }

    // generate_state(n) — produce `n` uint32 words. Stateless w.r.t. prior
    // calls (k-diff/torchsde always asks for the same prefix at each node).
    std::vector<std::uint32_t> generate_state(std::size_t n) const {
        std::vector<std::uint32_t> state(n, 0u);
        std::uint32_t hash_const = kInitB;
        const std::size_t P = pool_.size();
        for (std::size_t i = 0; i < n; ++i) {
            std::uint32_t v = pool_[i % P];
            v ^= hash_const;
            hash_const = hash_const * kMultB;
            v = v * hash_const;
            v ^= (v >> kXShift);
            state[i] = v;
        }
        return state;
    }

private:
    void mix_entropy(const std::vector<std::uint32_t>& assembled) {
        const std::size_t P = pool_.size();
        std::uint32_t hash_const = kInitA;
        // Phase 1: fill pool, padding with zeros to `pool_size`.
        for (std::size_t i = 0; i < P; ++i) {
            std::uint32_t src = (i < assembled.size()) ? assembled[i] : 0u;
            pool_[i] = hashmix(src, hash_const);
        }
        // Phase 2: mix all i_src != i_dst pairs.
        for (std::size_t s = 0; s < P; ++s) {
            for (std::size_t d = 0; d < P; ++d) {
                if (s == d) continue;
                pool_[d] = mix(pool_[d], hashmix(pool_[s], hash_const));
            }
        }
        // Phase 3: fold in extra entropy beyond pool_size.
        for (std::size_t i = P; i < assembled.size(); ++i) {
            for (std::size_t d = 0; d < P; ++d) {
                pool_[d] = mix(pool_[d], hashmix(assembled[i], hash_const));
            }
        }
    }

    std::vector<std::uint32_t> pool_;
};

// torchsde's `_randn`: fresh torch::Generator per call, manual_seed(seed),
// torch::randn into the latent's shape/dtype/device. This is THE reason the
// port can be bit-faithful — libtorch's randn IS what PyTorch calls.
torch::Tensor randn_with_seed(const fb::Shape& shape,
                              caffe2::TypeMeta dtype,
                              torch::Device device,
                              std::uint32_t seed)
{
    // (the latent's sizes as Dims: on the planner's Meta trace a draw keeps their formulas, E12)
    if (device.is_meta())
        return fb::empty(shape, torch::TensorOptions().dtype(dtype).device(device));
    // Build a fresh per-call generator on the latent's device. Cannot use the
    // global default generator: torchsde explicitly constructs a new one per
    // _randn call to keep streams independent (line 31 of brownian_interval.py).
    at::Generator g;
    if (device.is_cuda()) {
        g = at::cuda::detail::createCUDAGenerator(device.index());
    } else {
        g = at::detail::createCPUGenerator();
    }
    {
        std::lock_guard<std::mutex> lk(g.mutex());
        g.set_current_seed(static_cast<std::uint64_t>(seed));
    }
    auto opts = torch::TensorOptions().dtype(dtype).device(device);
    return fb::randn(shape, g, opts);
}

// Python's `round(x, 6)` is NOT just `nearbyint(x*1e6)/1e6`. CPython
// implements it as `snprintf("%.6f", x)` + `strtod` — i.e. round-half-to-even
// on the binary value, but mediated by the IEEE-754 decimal-output rounding
// inside libc's snprintf. The two algorithms agree for clean values but
// can disagree by 1 ULP at half-way binary representations (the `5.0055665`
// kind of value the tree generates while descending toward a query
// boundary). A 1-ULP difference at a single split changes that node's
// midway, which changes child spawn_keys, which changes per-node W_seeds —
// the noise diverges by far more than the original 1 ULP. Match CPython's
// algorithm via snprintf/strtod so per-node seeds (and the tree topology)
// land bit-identical.
inline double round6(double x) {
    char buf[48];
    std::snprintf(buf, sizeof buf, "%.6f", x);
    return std::strtod(buf, nullptr);
}

}  // namespace

// ---------------------------------------------------------------------------
// Layer 2: BrownianInterval (single-tree).
// ---------------------------------------------------------------------------

namespace {

// Tree node. Mirrors torchsde's _Interval (brownian_interval.py:135-345).
// Splits are lazy AND only ever at the GEOMETRIC midpoint of the current
// node (halfway_tree=True). A query that needs a non-dyadic boundary forces
// the tree to keep splitting (always at geom midpoints) until the boundary
// coincides with a node edge — see `split()` below.
//
// W_seed is set ONLY when this node is `split_exact`-ed and is used for the
// noise sample drawn by the bridge formula when computing THIS node's
// CHILDREN's W (torchsde brownian_interval.py:231 — `parent._randn(parent._W_seed)`).
// The root is special: its W is cached at construction from a different
// seed (`initial_W_seed`, the first uint32 of the entropy-only SeedSequence),
// while its `W_seed` is derived later, from SeedSequence(entropy, (0,0), 24).
struct Interval {
    double start;
    double end;
    double midway = 0.0;
    bool   has_midway = false;       // i.e. has been split
    bool   is_left = false;
    std::uint64_t spawn_key = 0;     // bit path: 2·parent + (left?0:1)
    std::uint32_t depth = 0;
    std::uint32_t W_seed = 0;        // set during split_exact
    bool   W_seed_set = false;
    std::unique_ptr<Interval> left;
    std::unique_ptr<Interval> right;
    Interval* parent = nullptr;
    // Per-node W cache. Root's is filled at construction; everyone else's
    // is lazily computed via the bridge formula on first query through it.
    bool   has_W = false;
    torch::Tensor W;                 // a row of the tree's slab (BrownianInterval::slab_)
    int    slot = -1;                // which row, while has_W
};

// Brownian-bridge midpoint formula (k-diff path, _have_H=False — torchsde
// brownian_interval.py:229-237).
//   mean = left_diff · W · h_reciprocal       (tensor·scalar·scalar in fp32)
//   var  = left_diff · right_diff · h_reciprocal      (scalar in fp32)
//   left_W = mean + sqrt(var) · noise         (sqrt is fp64 via __float__)
//   out_W  = is_left ? left_W : W_parent − left_W
//
// torchsde does ALL the scalar arithmetic on 0-dim fp32 tensors (because
// k-diff passes `torch.tensor(t)` which defaults to fp32) — that means the
// `left_diff`, `right_diff`, `h_reciprocal` SCALAR FACTORS round to fp32
// at every step. Doing the same here in fp64 then casting at the multiply
// loses ULPs differently. We cast each scalar to fp32 once before
// multiplying so each per-element fp32 op rounds the same way it does on
// the Python side.
torch::Tensor bridge_increment(const torch::Tensor& W_parent,
                               double left_diff, double right_diff,
                               double h, bool is_left,
                               const torch::Tensor& noise)
{
    const float ld_f = static_cast<float>(left_diff);
    const float rd_f = static_cast<float>(right_diff);
    const float hr_f = static_cast<float>(1.0 / h);
    // mean = (left_diff * W) * h_reciprocal — same per-element evaluation
    // order as torchsde line 229. PyTorch broadcasts the fp32 scalar against
    // the fp32 tensor element-wise with no precision change.
    auto mean = (ld_f * W_parent) * hr_f;
    // var is a pure scalar in fp32; sqrt promotes to fp64 (torchsde reaches
    // fp64 via `math.sqrt` calling __float__ on the 0-dim tensor).
    const float var_f = ld_f * rd_f * hr_f;
    const double sd   = std::sqrt(static_cast<double>(std::max(0.0f, var_f)));
    auto left_W = mean + sd * noise;
    return is_left ? left_W : (W_parent - left_W);
}

class BrownianInterval {
public:
    BrownianInterval(const torch::Tensor& x_like,
                     double t0, double t1,
                     std::uint64_t entropy)
        : entropy_(entropy),
          shape_(fb::shape(x_like)),
          dtype_(x_like.dtype()),
          device_(x_like.device())
    {
        // BatchedBrownianTree.sort (k-diff sampling.py:82-84): the smaller
        // t becomes the tree's t0; mismatched-order queries flip the sign.
        if (t0 > t1) { std::swap(t0, t1); sign_ = -1; }
        const double rt0 = round6(t0);
        const double rt1 = round6(t1);
        root_ = std::make_unique<Interval>();
        root_->start = rt0;
        root_->end   = rt1;
        root_->is_left = false;
        root_->spawn_key = 0;          // BrownianInterval._set_spawn_key_and_depth
        root_->depth     = 0;          // overrides to 0/0 (brownian_interval.py:585).
        // Root's W comes from `initial_W_seed`, the FIRST uint32 of the
        // entropy-only SeedSequence's generate_state(3) (brownian_interval.py:
        // 551-554). NOT to be confused with root's `_W_seed` (the noise seed
        // for the bridge formula that computes its children), which is
        // derived later, the first time root is split — SeedSequence(entropy,
        // (0, 0), 24).generate_state(4)[0].
        SeedSequence ss_root(entropy_, {}, /*pool_size=*/24);
        const std::uint32_t initial_W_seed = ss_root.generate_state(3)[0];
        auto base_noise = randn_with_seed(shape_, dtype_, device_, initial_W_seed);
        // torchsde + k-diff pass `torch.tensor(t0)` / `torch.tensor(t1)` —
        // 0-dim fp32 tensors (default dtype). The `t1 - t0` subtraction
        // therefore happens in fp32 BEFORE `math.sqrt(...)` (which goes
        // through __float__ → fp64). Computing the subtraction in fp64 and
        // then sqrt'ing in fp64 gives a 1-ULP-different scalar — silently
        // skews the per-element multiply. Match torchsde by truncating to
        // fp32 first.
        const float rt0_f = static_cast<float>(rt0);
        const float rt1_f = static_cast<float>(rt1);
        const float h_f   = rt1_f - rt0_f;       // fp32 subtraction
        const double sqrt_h = std::sqrt(static_cast<double>(std::max(0.0f, h_f)));
        // ONE BLOCK FOR EVERY W THE TREE KEEPS (the root's and the cache's).
        //
        // Each kept W used to be a tensor of its own. The workspace pool
        // does not split blocks, and a full-latent fp32 tensor is a size
        // nothing else in a denoise asks for: each one took whichever larger
        // free block fitted best and held it across the UNet forwards that
        // needed it back, so the pool grew a second set of its large blocks.
        // A 2048x2048 hires denoise planned 5,238 MiB of workspace with an
        // SDE sampler against 2,310 with any other (maltose 2026-11-17: with
        // these samplers a hires pass stopped at 2048x2048 on a 12 GB card).
        // The slab is made here, before the first forward, and is the only
        // thing the tree holds between forwards; a W is a row of it. What
        // the bridge formula makes on the way (the draw, the products) is
        // gone before the next forward, as any sampler's arithmetic is.
        // Everything stays on the latent's device and in the same
        // arithmetic: nothing waits for the card.
        fb::Shape slab_shape{static_cast<std::int64_t>(kWCacheSize) + 1};
        slab_shape.insert(slab_shape.end(), shape_.begin(), shape_.end());
        slab_ = fb::empty(slab_shape, torch::TensorOptions().dtype(dtype_).device(device_));
        for (int slot = static_cast<int>(kWCacheSize); slot >= 1; --slot) free_slots_.push_back(slot);
        root_->slot = 0;
        root_->W = slab_.select(0, 0);
        root_->W.copy_(base_noise * sqrt_h);
        root_->has_W = true;
    }

    // Query: noise increment for [a, b] over the interval. Returns a tensor
    // with shape / dtype / device matching the BrownianInterval's x_like.
    // Caller (BrownianTreeNoiseSampler) divides by sqrt(|a − b|) to get
    // unit-variance Gaussian noise.
    torch::Tensor query(double a, double b) {
        auto opts = torch::TensorOptions().dtype(dtype_).device(device_);
        if (a == b) return fb::zeros(shape_, opts);
        int call_sign = 1;
        if (a > b) { std::swap(a, b); call_sign = -1; }
        a = round6(a);
        b = round6(b);
        // Clamp to [root.start, root.end] — torchsde's __call__ does this
        // explicitly (brownian_interval.py:593-598).
        if (a < root_->start) a = root_->start;
        if (b > root_->end)   b = root_->end;
        if (a >= b) return fb::zeros(shape_, opts);
        std::vector<Interval*> leaves;
        loc(root_.get(), a, b, leaves);
        torch::Tensor total;
        for (auto* leaf : leaves) {
            auto w = W_of(leaf);
            total = total.defined() ? (total + w) : w;
        }
        if (sign_ * call_sign < 0) total = -total;
        return total;
    }

private:
    // Faithful port of torchsde `_Interval._loc_inner` (brownian_interval.py
    // :609-647) for the no-Levy-area branch. Collects (in order) the leaf
    // intervals whose union is exactly [ta, tb], splitting the tree as
    // needed to make ta / tb node boundaries.
    void loc(Interval* node, double ta, double tb, std::vector<Interval*>& out) {
        // Out-of-jurisdiction: kick up to parent.
        if (ta < node->start || tb > node->end) {
            assert(node->parent && "loc fell off root");
            loc(node->parent, ta, tb, out);
            return;
        }
        // Exact match: we ARE the leaf for this range.
        if (ta == node->start && tb == node->end) {
            out.push_back(node);
            return;
        }
        // No children yet — must split the tree to make ta or tb a boundary.
        if (!node->has_midway) {
            if (ta == node->start) {
                split(node, tb);
                if (!node->has_midway) { out.push_back(node); return; }   // split declined (degenerate): this node IS the interval
                loc(node->left.get(), ta, tb, out);
            } else {
                // ta > start: force ta to be a boundary, then the rest of
                // the range lives in the right child (which may itself split).
                split(node, ta);
                if (!node->has_midway) { out.push_back(node); return; }
                loc(node->right.get(), ta, tb, out);
            }
            return;
        }
        // Has children — descend.
        if (tb <= node->midway) {
            loc(node->left.get(), ta, tb, out);
            return;
        }
        if (ta >= node->midway) {
            loc(node->right.get(), ta, tb, out);
            return;
        }
        // Straddles midway: split the query at midway and walk both sides
        // (order matters so `out` stays in increasing-t order — same as
        // brownian_interval.py:644-646).
        loc(node->left.get(),  ta,           node->midway, out);
        loc(node->right.get(), node->midway, tb,           out);
    }

    // `_split(midway)` in halfway_tree mode (brownian_interval.py:321-328):
    // ALWAYS split at the geometric midpoint first; if `midway` differs
    // from that, recurse into whichever child contains `midway`. The
    // recursion terminates when rounded geom-midpoint equals `midway`
    // (round6 quantises so this happens in finite steps).
    void split(Interval* node, double midway) {
        if (!node->has_midway) {
            if (!split_exact(node, 0.5 * (node->start + node->end))) return;   // degenerate: leaf, nothing to descend into
        }
        if (midway > node->midway) {
            split(node->right.get(), midway);
        } else if (midway < node->midway) {
            split(node->left.get(), midway);
        }
        // midway == node->midway: done — `midway` already IS a boundary.
    }

    // `_split_exact(midway)` (brownian_interval.py:332-350) — actually
    // create the two children at the supplied midway. Derives THIS node's
    // _W_seed (used by the bridge formula when computing the children's W)
    // via SeedSequence(entropy, (spawn_key, depth), pool_size).
    // Returns false when the split is declined (degenerate interval); the
    // node is then a LEAF and callers must not descend into children.
    bool split_exact(Interval* node, double midway_raw) {
        // Defensive: if rounding collapses the midpoint to the boundary
        // (degenerate sub-1e-6 interval), don't split -- and decide that
        // BEFORE mutating the node: setting has_midway with no children left
        // a node split()/loc() then dereferenced as if it had them.
        const double m = round6(midway_raw);
        if (m <= node->start || m >= node->end) return false;
        node->midway = m;
        node->has_midway = true;

        // Derive this node's W_seed (the noise seed for bridging to children).
        // Root has spawn_key=0, depth=0 set in the ctor; non-root nodes
        // inherit spawn_key/depth from their parent at split time below.
        if (!node->W_seed_set) {
            SeedSequence ss(entropy_,
                            {node->spawn_key, static_cast<std::uint64_t>(node->depth)},
                            /*pool_size=*/24);
            // generate_state(4) → [W_seed, H_seed, left_a_seed, right_a_seed];
            // only W_seed is consumed in the no-Levy-area path. Always
            // request all 4 so the prefix matches NumPy if anyone ever
            // adds Levy area downstream (the W_seed result is identical
            // whether we ask for 1, 3, or 4 words — SeedSequence is
            // deterministic per index).
            node->W_seed = ss.generate_state(4)[0];
            node->W_seed_set = true;
        }

        node->left  = std::make_unique<Interval>();
        node->right = std::make_unique<Interval>();
        node->left->start  = node->start;
        node->left->end    = node->midway;
        node->left->is_left  = true;
        node->left->spawn_key = 2u * node->spawn_key + 0u;
        node->left->depth = node->depth + 1;
        node->left->parent = node;
        node->right->start = node->midway;
        node->right->end   = node->end;
        node->right->is_left = false;
        node->right->spawn_key = 2u * node->spawn_key + 1u;
        node->right->depth = node->depth + 1;
        node->right->parent = node;
        return true;
    }

    // Return W of a node, computing from parent via the Brownian-bridge
    // midpoint formula if not yet cached.
    //
    // BOUNDED CACHE (round-6 audit). Every W is a full-latent fp32 tensor, and
    // caching one on every node for the sampler's lifetime held 0.3-3 GiB of
    // unaccounted VRAM across a whole SDE (hires) denoise — none of it in the
    // stage's reservation, on the same card as the UNet activation peak.
    // torchsde bounds the identical cache with an LRU of 45 entries
    // (brownian_interval.py cache_size=45); this is that bound. The ROOT's W
    // is never evicted (it is the only one not derivable from a parent).
    // An evicted W is recomputed from its parent by the same deterministic
    // bridge formula with the same seeded noise, so the output is bit-
    // identical whatever the cache size — the header's claim, now true.
    static constexpr std::size_t kWCacheSize = 45;
    torch::Tensor W_of(Interval* node) {
        if (node->has_W) {
            touch_cached_(node);
            return node->W;
        }
        Interval* p = node->parent;
        assert(p && "W_of on root with no cached W");
        // Parent's W must exist (cached at root, or recursively computed).
        auto W_parent = W_of(p);
        const double h          = p->end - p->start;
        const double left_diff  = p->midway - p->start;
        const double right_diff = p->end - p->midway;
        // Noise sample for the bridge step: randn(parent._W_seed)
        // (brownian_interval.py:231). Parent MUST have been split before
        // we ask for a child's W (otherwise the child wouldn't exist).
        assert(p->W_seed_set);
        auto noise = randn_with_seed(shape_, dtype_, device_, p->W_seed);
        const auto value = bridge_increment(W_parent, left_diff, right_diff, h,
                                            node->is_left, noise);
        // (the row is taken after the value is made: taking it may give this
        // node the least recently used W's row, and the parent's W, just
        // used, is never that one)
        node->slot = take_slot_();
        node->W = slab_.select(0, node->slot);
        node->W.copy_(value);
        node->has_W = true;
        w_lru_.push_back(node);
        return node->W;
    }
    // LRU bookkeeping for the non-root W cache: a small vector in recency
    // order (front = least recent). Linear ops over <= 45 entries.
    void touch_cached_(Interval* node) {
        if (node == root_.get()) return;
        auto it = std::find(w_lru_.begin(), w_lru_.end(), node);
        if (it == w_lru_.end()) return;
        w_lru_.erase(it);
        w_lru_.push_back(node);
    }
    // A free row of the slab for a new W: one never used, or the least
    // recently used W's (which is then recomputed from its parent if it is
    // asked for again, to the same bits).
    int take_slot_() {
        if (free_slots_.empty()) {
            Interval* victim = w_lru_.front();
            w_lru_.erase(w_lru_.begin());
            free_slots_.push_back(victim->slot);
            victim->W = torch::Tensor();
            victim->has_W = false;
            victim->slot = -1;
        }
        const int slot = free_slots_.back();
        free_slots_.pop_back();
        return slot;
    }
    std::vector<Interval*> w_lru_;
    torch::Tensor slab_;                 // [kWCacheSize + 1, latent...]: row 0 is the root's
    std::vector<int> free_slots_;

    std::uint64_t       entropy_;
    int                 sign_ = 1;       // BatchedBrownianTree.sign
    fb::Shape shape_;   // (the latent's sizes: formulas on a plan's trace)
    caffe2::TypeMeta    dtype_;
    torch::Device       device_;
    std::unique_ptr<Interval> root_;
};

}  // namespace

// ---------------------------------------------------------------------------
// Layer 3: BatchedBrownianTree + BrownianTreeNoiseSampler.
// ---------------------------------------------------------------------------

namespace {

// k-diff BatchedBrownianTree (sampling.py:65-89). When per-image seeds are
// supplied (len == batch_size), build one tree per element using a single
// slice of x as the shape reference, then stack on query. Otherwise build
// one shared tree.
class BatchedBrownianTree {
public:
    BatchedBrownianTree(const torch::Tensor& x,
                        double t0, double t1,
                        const std::vector<std::int64_t>& seeds)
    {
        if (seeds.empty()) {
            // k-diff: torch.randint(0, 2**63 - 1, []) — match the SAMPLE
            // SPACE, not the actual PyTorch RNG state (the test for byte
            // equality with A1111 requires a known seed anyway). Pick a
            // 63-bit random from /dev/urandom-style C++ RNG.
            std::random_device rd;
            std::uint64_t s = (static_cast<std::uint64_t>(rd()) << 32)
                            | static_cast<std::uint64_t>(rd());
            s &= 0x7FFFFFFFFFFFFFFFull;
            trees_.push_back(std::make_unique<BrownianInterval>(x, t0, t1, s));
            batched_ = false;
            return;
        }
        if (fb::Dim(static_cast<std::int64_t>(seeds.size())) == fb::dim(x, 0)) {
            // Batched path: one tree per image, all of shape x[0]. Per torchsde
            // each tree owns its own root noise, the only place the per-image
            // separation actually shows up.
            auto x0 = fb::dim(x, 0) > 0 ? x.select(0, 0).contiguous() : x;
            for (auto s : seeds) {
                trees_.push_back(std::make_unique<BrownianInterval>(
                    x0, t0, t1, static_cast<std::uint64_t>(s)));
            }
            batched_ = true;
        } else {
            // Single tree shared across the batch.
            trees_.push_back(std::make_unique<BrownianInterval>(
                x, t0, t1, static_cast<std::uint64_t>(seeds.front())));
            batched_ = false;
        }
    }

    torch::Tensor operator()(double a, double b) {
        if (!batched_) return trees_[0]->query(a, b);
        std::vector<torch::Tensor> per_image;
        per_image.reserve(trees_.size());
        for (auto& t : trees_) per_image.push_back(t->query(a, b));
        return torch::stack(per_image, /*dim=*/0);
    }

private:
    std::vector<std::unique_ptr<BrownianInterval>> trees_;
    bool batched_ = false;
};

}  // namespace

// ---------------------------------------------------------------------------
// Test hook: expose SeedSequence directly for byte-equivalence verification.
// ---------------------------------------------------------------------------

std::vector<std::uint32_t> seed_sequence_generate_state(
    std::uint64_t entropy,
    const std::vector<std::uint64_t>& spawn_key,
    std::size_t pool_size,
    std::size_t n_words)
{
    SeedSequence ss(entropy, spawn_key, pool_size);
    return ss.generate_state(n_words);
}

// ---------------------------------------------------------------------------
// Public factory.
// ---------------------------------------------------------------------------

BrownianNoiseSampler make_brownian_tree_noise_sampler(
    const torch::Tensor& x,
    double sigma_min, double sigma_max,
    const std::vector<std::int64_t>& seeds)
{
    // k-diff BrownianTreeNoiseSampler.__init__ uses `transform=lambda x: x`
    // by default (sampling.py:107), so t == sigma. The DPM++ SDE samplers
    // pass sigma_min/sigma_max in the data sigma space — we follow suit.
    // `sigma_min` is the smallest POSITIVE sigma (sigmas[sigmas>0].min()),
    // and `sigma_max` is the trajectory max. Both must already be > 0;
    // the caller computes them via sigmas[sigmas>0].min(), sigmas.max().
    // Build the tree in fp32 regardless of the latent dtype. The Brownian-
    // bridge recursion (mean + sqrt(var)·noise, then W_parent − left_W) is
    // numerically unstable in bf16/fp16 at zSNR sigma ranges (sigma_max ~4518
    // for v-pred zero-terminal-SNR models): it produces NaN, which poisons the
    // SDE re-noise term and renders a fully black image. euler doesn't use the
    // tree (so it stays correct on the same schedule), and at normal sigma
    // (~14.6) bf16 happens to survive — which is why only SDE×zSNR broke.
    // fp32 here is also closer to the k-diffusion/torchsde reference numerics;
    // we cast the unit-variance result back to the caller's latent dtype.
    const auto out_dtype = x.scalar_type();
    auto x32 = x.to(torch::kFloat32);
    auto tree = std::make_shared<BatchedBrownianTree>(x32, sigma_min, sigma_max, seeds);
    return [tree, out_dtype](double a, double b) -> torch::Tensor {
        auto w = (*tree)(a, b);
        // a == b is a zero-width interval: the Brownian increment is 0 and the
        // unit-variance normalization 1/sqrt(|a-b|) would be 1/0 = inf, turning
        // 0*inf into NaN. No current caller hits a==b, but guard the limit
        // (return 0) so it can never poison the SDE re-noise term. a!=b is
        // numerically identical to before.
        if (a == b) return torch::zeros_like(w).to(out_dtype);
        const double scale = 1.0 / std::sqrt(std::abs(a - b));
        return (w * scale).to(out_dtype);
    };
}

}  // namespace foxburrow
