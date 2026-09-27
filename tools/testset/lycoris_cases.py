#!/usr/bin/env python3
"""Write the lycoris_check case file: every LoRA adapter type, with an
independent float64 reference of its merged delta.

Semantics are the TRAINER's -- LyCORIS lycoris/modules + lycoris/functional
(and kohya sd-scripts networks/oft.py for OFT) -- and ComfyUI's
weight_adapter where the two agree (LoRA/LoCon/Tucker, LoHa, LoKr, GLoRA).
Where they differ the trainer wins, as in src/lora.cpp:
  * DoRA normalises the MERGED weight on both axes; strength interpolates
    the merged weight, W + s*(W' - W).
  * OFT/BOFT: constraint = alpha * out_dim; OFT merges
    rescale * ((s*R + (1-s)*I) @ W); BOFT folds s into every stage and is
    not scaled again.
  * IA3: delta = s * W * v on the vector's channel axis.

    python3 tools/testset/lycoris_cases.py OUT.safetensors
    build/lycoris_check OUT.safetensors

Needs numpy only.
"""
import json
import struct
import sys

import numpy as np

rng = np.random.default_rng(20260926)
EPS32 = float(np.finfo(np.float32).eps)
tensors = {}


def put(name, value):
    tensors[name] = np.asarray(value, dtype=np.float32)


def rand(*shape, scale=1.0):
    return rng.standard_normal(shape) * scale


# --------------------------------------------------------------------------
# reference deltas (float64)
def lora_full(up, down, mid=None):
    """LoRA/LoCon, and LoCon Tucker via lora_mid (ComfyUI lora.py)."""
    if mid is None:
        return up.reshape(up.shape[0], -1) @ down.reshape(down.shape[0], -1)
    fin = [down.shape[1], down.shape[0], mid.shape[2], mid.shape[3]]
    mat2 = (np.swapaxes(down, 0, 1).reshape(down.shape[1], -1)
            @ np.swapaxes(mid, 0, 1).reshape(mid.shape[1], -1)).reshape(fin)
    mat2 = np.swapaxes(mat2, 0, 1)
    return up.reshape(up.shape[0], -1) @ mat2.reshape(mat2.shape[0], -1)


def tucker(t, wb, wa):
    return np.einsum("ijkl,jr,ip->prkl", t, wb, wa)


def cayley(blocks, constraint):
    q = blocks - np.swapaxes(blocks, -1, -2)
    if constraint > 0:
        n = np.linalg.norm(q.reshape(-1)) + 1e-8
        if n > constraint:
            q = q * constraint / n
    eye = np.eye(blocks.shape[-1])
    return (eye + q) @ np.linalg.inv(eye - q)


def dora(W, add, ds):
    M = W + add
    if ds.shape[0] == W.shape[0]:
        norm = np.linalg.norm(M.reshape(W.shape[0], -1), axis=1)
        norm = norm.reshape([W.shape[0]] + [1] * (W.ndim - 1))
    else:
        norm = np.linalg.norm(np.swapaxes(M, 0, 1).reshape(W.shape[1], -1), axis=1)
        norm = norm.reshape([1, W.shape[1]] + [1] * (W.ndim - 2))
    return M * (ds.reshape(norm.shape) / (norm + EPS32)) - W


def case(stem, W, s, delta):
    put("base::" + stem, W)
    put("strength::" + stem, np.float32(s))
    put("expect::" + stem, delta)


# --------------------------------------------------------------------------
O, I, R, K = 64, 48, 8, 3            # linear out/in, rank, conv kernel
CO, CI = 32, 16                      # conv out/in


def lin_w(o=O, i=I):
    return rand(o, i, scale=0.05)


def conv_w(o=CO, i=CI):
    return rand(o, i, K, K, scale=0.05)


for s in (1.0, 0.6):
    tag = "" if s == 1.0 else "_s06"

    # LoRA (linear), LoCon (conv), LoCon Tucker (conv, lora_mid)
    W = lin_w(); up, down = rand(O, R, scale=0.1), rand(R, I, scale=0.1); alpha = 4.0
    st = "lora_unet_lora" + tag
    put(st + ".lora_up.weight", up); put(st + ".lora_down.weight", down); put(st + ".alpha", alpha)
    case(st, W, s, s * (alpha / R) * lora_full(up, down))

    W = conv_w(); up, down = rand(CO, R, 1, 1, scale=0.1), rand(R, CI, K, K, scale=0.1)
    st = "lora_unet_locon" + tag
    put(st + ".lora_up.weight", up); put(st + ".lora_down.weight", down); put(st + ".alpha", alpha)
    case(st, W, s, s * (alpha / R) * lora_full(up, down).reshape(W.shape))

    W = conv_w(); up, down, mid = rand(CO, R, 1, 1, scale=0.1), rand(R, CI, 1, 1, scale=0.1), rand(R, R, K, K, scale=0.2)
    st = "lora_unet_locon_tucker" + tag
    put(st + ".lora_up.weight", up); put(st + ".lora_down.weight", down)
    put(st + ".lora_mid.weight", mid); put(st + ".alpha", alpha)
    case(st, W, s, s * (alpha / R) * lora_full(up, down, mid).reshape(W.shape))

    # LoHa (linear) and LoHa Tucker (conv)
    W = lin_w(); w1a, w1b, w2a, w2b = rand(O, R, scale=0.2), rand(R, I, scale=0.2), rand(O, R, scale=0.2), rand(R, I, scale=0.2)
    st = "lora_unet_loha" + tag
    for n, v in (("hada_w1_a", w1a), ("hada_w1_b", w1b), ("hada_w2_a", w2a), ("hada_w2_b", w2b)):
        put(st + "." + n, v)
    put(st + ".alpha", alpha)
    case(st, W, s, s * (alpha / R) * (w1a @ w1b) * (w2a @ w2b))

    W = conv_w(); t1, t2 = rand(R, R, K, K, scale=0.2), rand(R, R, K, K, scale=0.2)
    w1a, w1b, w2a, w2b = rand(R, CO, scale=0.2), rand(R, CI, scale=0.2), rand(R, CO, scale=0.2), rand(R, CI, scale=0.2)
    st = "lora_unet_loha_tucker" + tag
    for n, v in (("hada_t1", t1), ("hada_t2", t2), ("hada_w1_a", w1a), ("hada_w1_b", w1b),
                 ("hada_w2_a", w2a), ("hada_w2_b", w2b)):
        put(st + "." + n, v)
    put(st + ".alpha", alpha)
    case(st, W, s, s * (alpha / R) * tucker(t1, w1b, w1a) * tucker(t2, w2b, w2a))

    # LoKr (linear, full w1 + factored w2) and LoKr Tucker (conv)
    W = lin_w(); w1, w2a, w2b = rand(4, 4, scale=0.3), rand(16, R, scale=0.3), rand(R, 12, scale=0.3)
    st = "lora_unet_lokr" + tag
    put(st + ".lokr_w1", w1); put(st + ".lokr_w2_a", w2a); put(st + ".lokr_w2_b", w2b); put(st + ".alpha", alpha)
    case(st, W, s, s * (alpha / R) * np.kron(w1, w2a @ w2b))

    W = conv_w(); w1, t2, w2a, w2b = rand(4, 4, scale=0.3), rand(R, R, K, K, scale=0.3), rand(R, 8, scale=0.3), rand(R, 4, scale=0.3)
    st = "lora_unet_lokr_tucker" + tag
    put(st + ".lokr_w1", w1); put(st + ".lokr_t2", t2)
    put(st + ".lokr_w2_a", w2a); put(st + ".lokr_w2_b", w2b); put(st + ".alpha", alpha)
    case(st, W, s, s * (alpha / R) * np.kron(w1[:, :, None, None], tucker(t2, w2b, w2a)))

    # GLoRA: new layout (linear, conv) and old layout (linear)
    W = lin_w(); a1, a2, b1, b2 = rand(I, R, scale=0.2), rand(R, I, scale=0.2), rand(O, R, scale=0.2), rand(R, I, scale=0.2)
    st = "lora_unet_glora_new" + tag
    for n, v in (("a1", a1), ("a2", a2), ("b1", b1), ("b2", b2)):
        put(st + "." + n + ".weight", v)
    put(st + ".alpha", alpha)
    case(st, W, s, s * (alpha / R) * ((W @ a1) @ a2 + b1 @ b2))

    W = lin_w(); a1, a2, b1, b2 = rand(R, I, scale=0.2), rand(I, R, scale=0.2), rand(R, I, scale=0.2), rand(O, R, scale=0.2)
    st = "lora_unet_glora_old" + tag
    for n, v in (("a1", a1), ("a2", a2), ("b1", b1), ("b2", b2)):
        put(st + "." + n + ".weight", v)
    put(st + ".alpha", alpha)
    case(st, W, s, s * (alpha / R) * ((W @ a2) @ a1 + b2 @ b1))

    W = conv_w(); a1, a2, b1, b2 = rand(CI, R, scale=0.2), rand(R, CI, scale=0.2), rand(CO, R, scale=0.2), rand(R, CI * K * K, scale=0.2)
    st = "lora_unet_glora_conv" + tag
    for n, v in (("a1", a1), ("a2", a2), ("b1", b1), ("b2", b2)):
        put(st + "." + n + ".weight", v)
    put(st + ".alpha", alpha)
    lead = np.einsum("oi...,ij->oj...", np.einsum("oi...,ij->oj...", W, a1), a2)
    case(st, W, s, s * (alpha / R) * (lead + (b1 @ b2).reshape(W.shape)))

    # GLoRA on a SQUARE weight, both layouts: every factor-shape test passes
    # for both, and ComfyUI's tiebreak (old kept iff a2 rows == W rows on a
    # square W) is what decides.
    S2 = 48
    W = rand(S2, S2, scale=0.05); a1, a2, b1, b2 = rand(R, S2, scale=0.2), rand(S2, R, scale=0.2), rand(R, S2, scale=0.2), rand(S2, R, scale=0.2)
    st = "lora_unet_glora_old_square" + tag
    for n, v in (("a1", a1), ("a2", a2), ("b1", b1), ("b2", b2)):
        put(st + "." + n + ".weight", v)
    put(st + ".alpha", alpha)
    case(st, W, s, s * (alpha / R) * ((W @ a2) @ a1 + b2 @ b1))
    W = rand(S2, S2, scale=0.05); a1, a2, b1, b2 = rand(S2, R, scale=0.2), rand(R, S2, scale=0.2), rand(S2, R, scale=0.2), rand(R, S2, scale=0.2)
    st = "lora_unet_glora_new_square" + tag
    for n, v in (("a1", a1), ("a2", a2), ("b1", b1), ("b2", b2)):
        put(st + "." + n + ".weight", v)
    put(st + ".alpha", alpha)
    case(st, W, s, s * (alpha / R) * ((W @ a1) @ a2 + b1 @ b2))

    # IA3 on a one-output-row layer: its [in] vector has the whole weight's
    # element count, so only the on_input flag says it is IA3.
    W = rand(1, I, scale=0.05); v = rand(I, scale=0.3)
    st = "lora_unet_ia3_one_row" + tag
    put(st + ".weight", v); put(st + ".on_input", np.float32(1))
    case(st, W, s, s * W * v[None, :])

    # OFT: LyCORIS stem with clamp + rescale, kohya stem, conv
    for name, prefix, shape, rescaled in (("oft", "lora_unet_", (O, I), True),
                                          ("oftk", "oft_unet_", (O, I), False),
                                          ("oft_conv", "lora_unet_", (CO, CI, K, K), False)):
        W = rand(*shape, scale=0.05); out = shape[0]; m = 8; n = out // m
        blocks = rand(n, m, m, scale=0.3)
        q = blocks - np.swapaxes(blocks, -1, -2)
        a = 0.5 * np.linalg.norm(q.reshape(-1)) / out            # makes the clamp bite
        st = prefix + "case_" + name + tag
        put(st + ".oft_blocks", blocks); put(st + ".alpha", a)
        r = cayley(blocks, a * out)
        rs = s * r + (1 - s) * np.eye(m)
        merged = np.einsum("knm,kn...->km...", rs, W.reshape(n, m, *shape[1:])).reshape(shape)
        if rescaled:
            rescale = 1.0 + rand(out, 1, scale=0.1)
            put(st + ".rescale", rescale)
            merged = merged * rescale
        case(st, W, s, merged - W)

    # BOFT: linear and conv, 3 butterfly stages of 4x4 blocks
    for name, shape in (("boft", (32, I)), ("boft_conv", (CO, CI, K, K))):
        W = rand(*shape, scale=0.05); out = shape[0]; b = 4; num = out // b; stages = 3
        blocks = rand(stages, num, b, b, scale=0.3)
        a = 0.0
        st = "lora_unet_case_" + name + tag
        put(st + ".oft_blocks", blocks); put(st + ".alpha", a)
        r = cayley(blocks, a * out)
        inp = W.copy(); rb = b // 2
        for i in range(stages):
            bi = r[i]
            if s != 1:
                bi = bi * s + (1 - s) * np.eye(b)
            k = (2 ** i) * rb
            inp = np.swapaxes(inp.reshape(-1, 2, k, *shape[1:]), 1, 2).reshape(-1, b, *shape[1:])
            inp = np.einsum("bij,bj...->bi...", bi, inp)
            inp = np.swapaxes(inp.reshape(-1, k, 2, *shape[1:]), 1, 2).reshape(shape)
        rescale = 1.0 + rand(out, *([1] * (len(shape) - 1)), scale=0.1)
        put(st + ".rescale", rescale)
        case(st, W, s, inp * rescale - W)

    # IA3: output axis (linear), input axis with on_input (linear), conv output axis
    W = lin_w(); v = rand(O, scale=0.3)
    st = "lora_unet_ia3_out" + tag
    put(st + ".weight", v); put(st + ".on_input", np.float32(0))
    case(st, W, s, s * W * v[:, None])
    W = lin_w(); v = rand(I, scale=0.3)
    st = "lora_unet_ia3_in" + tag
    put(st + ".weight", v); put(st + ".on_input", np.float32(1))
    case(st, W, s, s * W * v[None, :])
    W = conv_w(); v = rand(1, CO, 1, 1, scale=0.3)
    st = "lora_unet_ia3_conv" + tag
    put(st + ".weight", v); put(st + ".on_input", np.float32(0))
    case(st, W, s, s * W * v.reshape(CO, 1, 1, 1))

    # full / diff
    W = lin_w(); d = rand(O, I, scale=0.01)
    st = "lora_unet_full" + tag
    put(st + ".diff", d); put(st + ".diff_b", rand(O, scale=0.01))
    case(st, W, s, s * d)

    # DoRA: square linear on the output axis and on the input axis (the
    # square layer is where the old flattened-axis read went wrong), conv,
    # PEFT magnitude naming, and DoRA on LoHa and LoKr.
    for name, axis in (("dora_out", 0), ("dora_in", 1)):
        W = rand(O, O, scale=0.05); up, down = rand(O, R, scale=0.1), rand(R, O, scale=0.1)
        add = (alpha / R) * lora_full(up, down)
        mag = np.linalg.norm((W + add).reshape(O, -1), axis=1) * (1 + rand(O, scale=0.05))
        ds = mag.reshape(O, 1) if axis == 0 else mag.reshape(1, O)
        st = "lora_unet_" + name + tag
        put(st + ".lora_up.weight", up); put(st + ".lora_down.weight", down)
        put(st + ".alpha", alpha); put(st + ".dora_scale", ds)
        case(st, W, s, s * dora(W, add, ds))

    W = conv_w(); up, down = rand(CO, R, 1, 1, scale=0.1), rand(R, CI, K, K, scale=0.1)
    add = (alpha / R) * lora_full(up, down).reshape(W.shape)
    ds = (np.linalg.norm((W + add).reshape(CO, -1), axis=1) * (1 + rand(CO, scale=0.05))).reshape(CO, 1, 1, 1)
    st = "lora_unet_dora_conv" + tag
    put(st + ".lora_up.weight", up); put(st + ".lora_down.weight", down); put(st + ".alpha", alpha)
    put(st + ".dora_scale", ds)
    case(st, W, s, s * dora(W, add, ds))

    W = lin_w(); up, down = rand(O, R, scale=0.1), rand(R, I, scale=0.1)
    add = lora_full(up, down)                                     # PEFT: no alpha tensor
    mag = np.linalg.norm((W + add), axis=1) * (1 + rand(O, scale=0.05))
    st = "lora_unet_dora_peft" + tag
    put(st + ".lora_B.weight", up); put(st + ".lora_A.weight", down)
    put(st + ".lora_magnitude_vector", mag)
    case(st, W, s, s * dora(W, add, mag))

    W = lin_w(); w1a, w1b, w2a, w2b = rand(O, R, scale=0.2), rand(R, I, scale=0.2), rand(O, R, scale=0.2), rand(R, I, scale=0.2)
    add = (alpha / R) * (w1a @ w1b) * (w2a @ w2b)
    ds = (np.linalg.norm(W + add, axis=1) * (1 + rand(O, scale=0.05))).reshape(O, 1)
    st = "lora_unet_doha" + tag
    for n, v in (("hada_w1_a", w1a), ("hada_w1_b", w1b), ("hada_w2_a", w2a), ("hada_w2_b", w2b)):
        put(st + "." + n, v)
    put(st + ".alpha", alpha); put(st + ".dora_scale", ds)
    case(st, W, s, s * dora(W, add, ds))

    W = lin_w(); w1, w2a, w2b = rand(4, 4, scale=0.3), rand(16, R, scale=0.3), rand(R, 12, scale=0.3)
    add = (alpha / R) * np.kron(w1, w2a @ w2b)
    ds = (np.linalg.norm(np.swapaxes(W + add, 0, 1), axis=1) * (1 + rand(I, scale=0.05))).reshape(1, I)
    st = "lora_unet_dokr_in" + tag
    put(st + ".lokr_w1", w1); put(st + ".lokr_w2_a", w2a); put(st + ".lokr_w2_b", w2b)
    put(st + ".alpha", alpha); put(st + ".dora_scale", ds)
    case(st, W, s, s * dora(W, add, ds))


# --------------------------------------------------------------------------
def write_safetensors(path, items):
    header, blobs, offset = {}, [], 0
    for name, array in items.items():
        data = np.ascontiguousarray(array, dtype=np.float32).tobytes()
        header[name] = {"dtype": "F32", "shape": list(array.shape), "data_offsets": [offset, offset + len(data)]}
        blobs.append(data)
        offset += len(data)
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(raw)))
        fh.write(raw)
        for blob in blobs:
            fh.write(blob)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: lycoris_cases.py OUT.safetensors")
    write_safetensors(sys.argv[1], tensors)
    print(f"{sum(1 for k in tensors if k.startswith('expect::'))} cases -> {sys.argv[1]}")
