#!/usr/bin/env python3
"""Reference runs for build/train_optim_check.

Reads that tool's output on stdin and repeats every run in float64 numpy from
the update rules of the reference implementations (torch.optim.AdamW,
facebookresearch/schedule_free AdamWScheduleFree, konstmish/prodigy Prodigy),
then compares the parameters an inference would read.

  build/train_optim_check | python3 tools/train/optim_reference.py
"""
import json
import math
import sys

import numpy as np

ELEMENTS = 64
DECAY = 0.01
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8
TOLERANCE = 2e-3   # float32 execution against a float64 reference, relative to max |p|


def problem():
    index = np.arange(ELEMENTS, dtype=np.float64)
    start = np.sin(index * 0.37).astype(np.float32).astype(np.float64)
    target = np.cos(index * 0.11 + 0.5).astype(np.float32).astype(np.float64)
    curvature = 1.0 + (index % 7) * 0.5
    return start, target, curvature


def averaged(average, value, k, decay):
    """The weight average after step k (0-based): decay rises to `decay` as
    min(decay, (1 + t) / (10 + t)) with t = k + 1 (the warm-up of
    diffusers' EMAModel)."""
    t = k + 1
    rate = 1 - min(decay, (1 + t) / (10 + t))
    return average + (value - average) * rate


def adamw(steps, lr, ema=0.0):
    p, target, c = problem()
    m = np.zeros_like(p)
    v = np.zeros_like(p)
    average = p.copy()
    for k in range(steps):
        g = c * (p - target)
        m = BETA1 * m + (1 - BETA1) * g
        v = BETA2 * v + (1 - BETA2) * g * g
        update = (m / (1 - BETA1 ** (k + 1))) / (np.sqrt(v / (1 - BETA2 ** (k + 1))) + EPS)
        p = p - lr * (update + DECAY * p)
        average = averaged(average, p, k, ema)
    return average if ema else p


def adamw_schedulefree(steps, lr, warmup, ema=0.0):
    y, target, c = problem()
    z = y.copy()
    v = np.zeros_like(y)
    weight_sum, lr_max = 0.0, -1.0
    average = y.copy()
    for k in range(steps):
        g = c * (y - target)
        sched = (k + 1) / warmup if k < warmup else 1.0
        step_lr = lr * sched
        lr_max = max(step_lr, lr_max)
        weight = lr_max ** 2
        weight_sum += weight
        ckp1 = weight / weight_sum
        v = BETA2 * v + (1 - BETA2) * g * g
        denom = np.sqrt(v / (1 - BETA2 ** (k + 1))) + EPS
        normalized = g / denom + DECAY * y
        y = y + (z - y) * ckp1
        y = y + normalized * (step_lr * (BETA1 * (1 - ckp1) - 1))
        z = z - normalized * step_lr
        # The average is of what eval() reads.
        average = averaged(average, y + (z - y) * (1 - 1 / BETA1), k, ema)
    if ema:
        return average
    # eval(): p.lerp_(z, 1 - 1/beta1)
    return y + (z - y) * (1 - 1 / BETA1)


def prodigy(steps, lr, d0=1e-6, d_coef=1.0, growth_rate=math.inf,
            use_bias_correction=False, safeguard_warmup=False):
    p, target, c = problem()
    p0 = p.copy()
    s = np.zeros_like(p)
    m = np.zeros_like(p)
    v = np.zeros_like(p)
    beta3 = math.sqrt(BETA2)
    d, d_max, d_numerator = d0, d0, 0.0
    for k in range(steps):
        g = c * (p - target)
        correction = (math.sqrt(1 - BETA2 ** (k + 1)) / (1 - BETA1 ** (k + 1))) if use_bias_correction else 1.0
        dlr = d * lr * correction
        d_numerator *= beta3
        delta_numerator = (d / d0) * dlr * float(np.dot(g, p0 - p))
        m = BETA1 * m + d * (1 - BETA1) * g
        v = BETA2 * v + d * d * (1 - BETA2) * g * g
        s = beta3 * s + g * ((d / d0) * (d if safeguard_warmup else dlr))
        d_denom = float(np.abs(s).sum())
        if d_denom == 0:
            continue
        d_numerator = d_numerator + delta_numerator
        d_hat = d_coef * d_numerator / d_denom
        if d == d0:
            d = max(d, d_hat)
        d_max = max(d_max, d_hat)
        d = min(d_max, d * growth_rate)
        denom = np.sqrt(v) + d * EPS
        p = p - DECAY * dlr * p
        p = p - dlr * m / denom
    return p


def prodigy_schedulefree(steps, lr, beta1=0.9, beta2=0.99, d0=1e-6, d_coef=1.0, eps=1e-8):
    """ProdigyPlusScheduleFree.step_param_schedulefree with its defaults except
    factored=False: StableAdamW scaling per tensor, the d limiter, one d for
    all tensors, weight decay multiplied by the step, every 11th element of
    each tensor for the step-size statistics. The two tensors of the problem
    are elements [0, 32) and [32, 64)."""
    y, target, c = problem()
    z = y.copy()
    v = np.zeros_like(y)
    tensors = [(0, 32), (32, 64)]
    index = np.concatenate([np.arange(begin, end, 11) for begin, end in tensors])
    p0 = y[index].copy()
    s = np.zeros(len(index))
    beta3 = math.sqrt(beta2)
    d, numerator, weight_sum = d0, 0.0, 0.0
    for _ in range(steps):
        g = c * (y - target)
        dlr = d * lr
        v = beta2 * v + (1 - beta2) * d * d * g * g
        update = (g * d) / (np.sqrt(v) + d * eps)
        for begin, end in tensors:
            piece = update[begin:end]
            rms = max(float(np.linalg.norm(piece)) / math.sqrt(end - begin), 1.0)
            update[begin:end] = piece * rms ** -0.5
        d_update = d * d / math.sqrt(d0)
        x0_dot = float(np.dot(g[index], p0 - z[index]))
        s = s * beta3 + d_update * g[index]
        denominator = float(np.abs(s).sum())
        proposed = d_update * x0_dot
        weight = dlr * dlr
        new_weight_sum = weight_sum + weight
        ckp1 = weight / new_weight_sum if new_weight_sum else 0.0
        xy_step = 1 - beta1 * (1 - ckp1)
        update = update + DECAY * y
        moved = y + (z - y) * ckp1
        z = z - dlr * update
        y = moved - dlr * xy_step * update
        # on_end_step: update_d_stats_and_reset, calculate_d.
        grown = d > d0
        numerator *= beta3
        if grown or proposed > 0:
            numerator += proposed
        if denominator > 0:
            d_hat = min(d * 2 ** 0.25, numerator / denominator)
            d = max(d, d_hat * d_coef)
        weight_sum = new_weight_sum
    return y + (z - y) * (1 - 1 / beta1)


def adopt(steps, lr, beta2=0.9999, eps=1e-6):
    """iShohei220/adopt, _single_tensor_adopt, decouple=True, clip_lambda = step ** 0.25."""
    p, target, c = problem()
    m = np.zeros_like(p)
    v = np.zeros_like(p)
    for k in range(steps):
        g = c * (p - target)
        if k == 0:
            v = v + g * g
            continue
        p = p - lr * DECAY * p
        normed = g / np.maximum(np.sqrt(v), eps)
        clip = k ** 0.25
        normed = np.clip(normed, -clip, clip)
        m = m + (1 - BETA1) * (normed - m)
        p = p - lr * m
        v = beta2 * v + (1 - beta2) * g * g
    return p


# The tool lays the 64 parameters out as two trained tensors.
TENSORS = [(0, (4, 8)), (32, (8, 4))]


def approx_sq_grad(row, col):
    r = 1.0 / np.sqrt(row / row.mean(axis=-1, keepdims=True))
    return r[..., None] * (1.0 / np.sqrt(col))[..., None, :]


def rms(x):
    return np.linalg.norm(x) / math.sqrt(x.size)


def adafactor(steps, lr, eps=1e-30, clip_threshold=1.0, decay_rate=-0.8):
    """transformers Adafactor with relative_step=False, scale_parameter=False, beta1=None."""
    p, target, c = problem()
    state = {offset: (np.zeros(shape[:-1]), np.zeros(shape[:-2] + shape[-1:])) for offset, shape in TENSORS}
    for k in range(steps):
        g_all = c * (p - target)
        beta2t = 1.0 - (k + 1) ** decay_rate
        for offset, shape in TENSORS:
            size = int(np.prod(shape))
            g = g_all[offset:offset + size].reshape(shape)
            row, col = state[offset]
            update = g * g + eps
            row = beta2t * row + (1 - beta2t) * update.mean(axis=-1)
            col = beta2t * col + (1 - beta2t) * update.mean(axis=-2)
            state[offset] = (row, col)
            update = approx_sq_grad(row, col) * g
            update = update / max(1.0, rms(update) / clip_threshold)
            update = update * lr
            view = p[offset:offset + size].reshape(shape)
            view = view - DECAY * lr * view
            p[offset:offset + size] = (view - update).reshape(-1)
    return p


def came(steps, lr, eps=(1e-30, 1e-16), clip_threshold=1.0, betas=(0.9, 0.999, 0.9999)):
    """yangluo7/CAME, CAME.step."""
    p, target, c = problem()
    state = {}
    for offset, shape in TENSORS:
        state[offset] = dict(m=np.zeros(shape),
                             row=np.zeros(shape[:-1]), col=np.zeros(shape[:-2] + shape[-1:]),
                             res_row=np.zeros(shape[:-1]), res_col=np.zeros(shape[:-2] + shape[-1:]))
    for _ in range(steps):
        g_all = c * (p - target)
        for offset, shape in TENSORS:
            size = int(np.prod(shape))
            g = g_all[offset:offset + size].reshape(shape)
            s = state[offset]
            update = g * g + eps[0]
            s["row"] = betas[1] * s["row"] + (1 - betas[1]) * update.mean(axis=-1)
            s["col"] = betas[1] * s["col"] + (1 - betas[1]) * update.mean(axis=-2)
            update = approx_sq_grad(s["row"], s["col"]) * g
            update = update / max(1.0, rms(update) / clip_threshold)
            s["m"] = betas[0] * s["m"] + (1 - betas[0]) * update
            res = (update - s["m"]) ** 2 + eps[1]
            s["res_row"] = betas[2] * s["res_row"] + (1 - betas[2]) * res.mean(axis=-1)
            s["res_col"] = betas[2] * s["res_col"] + (1 - betas[2]) * res.mean(axis=-2)
            update = approx_sq_grad(s["res_row"], s["res_col"]) * s["m"]
            view = p[offset:offset + size].reshape(shape)
            view = view - DECAY * lr * view
            p[offset:offset + size] = (view - lr * update).reshape(-1)
    return p


def main() -> int:
    references = {
        "adopt": lambda steps: adopt(steps, 1e-2),
        "adafactor": lambda steps: adafactor(steps, 1e-2),
        "came": lambda steps: came(steps, 1e-2),
        "adamw": lambda steps: adamw(steps, 1e-2),
        "adamw_schedulefree": lambda steps: adamw_schedulefree(steps, 1e-2, 20),
        "adamw_ema": lambda steps: adamw(steps, 1e-2, ema=0.98),
        "adamw_schedulefree_ema": lambda steps: adamw_schedulefree(steps, 1e-2, 20, ema=0.98),
        "prodigy": lambda steps: prodigy(steps, 1.0),
        "prodigy_schedulefree": lambda steps: prodigy_schedulefree(steps, 1.0),
        "prodigy_bias_safeguard_growth": lambda steps: prodigy(
            steps, 1.0, d_coef=2.0, growth_rate=1.02, use_bias_correction=True, safeguard_warmup=True),
    }
    failed = 0
    seen = 0
    start = problem()[0]
    for line in sys.stdin:
        line = line.strip()
        if not line.startswith("{"):
            continue
        run = json.loads(line)
        got = np.array(run["params"], dtype=np.float64)
        expected = references[run["optimizer"]](run["steps"])
        scale = float(np.abs(expected).max())
        error = float(np.abs(got - expected).max()) / scale
        moved = float(np.abs(expected - start).max())
        ok = error <= TOLERANCE
        failed += not ok
        seen += 1
        print(f"{'ok  ' if ok else 'FAIL'} {run['optimizer']:32s} steps={run['steps']} "
              f"rel_err={error:.2e} moved={moved:.3f}")
    print(f"{seen} runs, {failed} failed")
    return 1 if failed or seen != len(references) else 0


if __name__ == "__main__":
    sys.exit(main())
