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


def adamw(steps, lr):
    p, target, c = problem()
    m = np.zeros_like(p)
    v = np.zeros_like(p)
    for k in range(steps):
        g = c * (p - target)
        m = BETA1 * m + (1 - BETA1) * g
        v = BETA2 * v + (1 - BETA2) * g * g
        update = (m / (1 - BETA1 ** (k + 1))) / (np.sqrt(v / (1 - BETA2 ** (k + 1))) + EPS)
        p = p - lr * (update + DECAY * p)
    return p


def adamw_schedulefree(steps, lr, warmup):
    y, target, c = problem()
    z = y.copy()
    v = np.zeros_like(y)
    weight_sum, lr_max = 0.0, -1.0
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


def main() -> int:
    references = {
        "adamw": lambda steps: adamw(steps, 1e-2),
        "adamw_schedulefree": lambda steps: adamw_schedulefree(steps, 1e-2, 20),
        "prodigy": lambda steps: prodigy(steps, 1.0),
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
