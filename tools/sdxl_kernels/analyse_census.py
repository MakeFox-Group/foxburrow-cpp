#!/usr/bin/env python3
"""Summarise an fp8_gemm_bench census: which hand-written variants win where, what the
whole census would cost with cuBLAS alone vs the best of (variants, cuBLAS), and the
smallest variant set that keeps nearly all of that gain (greedy cover).

Usage: analyse_census.py <census.tsv> [keep_fraction]"""
import collections
import sys

path = sys.argv[1]
keep = float(sys.argv[2]) if len(sys.argv) > 2 else 0.98

times = collections.defaultdict(dict)   # (M, N, K, bias) -> {variant: ms}
cublas = {}
for line in open(path):
    f = line.rstrip("\n").split("\t")
    if not f or f[0] in ("M", "BEST") or f[0].startswith("#") or len(f) < 8:
        continue
    m, n, k, b, name, ms, cu = int(f[0]), int(f[1]), int(f[2]), int(f[3]), f[4], float(f[5]), float(f[6])
    key = (m, n, k, b)
    cublas[key] = cu
    if ms > 0:
        times[key][name] = ms

total_cu = sum(cublas.values())
best = {k: min([cublas[k]] + list(times[k].values())) for k in cublas}
total_best = sum(best.values())
print(f"shapes {len(cublas)}  cuBLAS {total_cu:.3f} ms  best-of {total_best:.3f} ms  "
      f"({100 * (1 - total_best / total_cu):.1f}% less)")

wins = collections.Counter()
saving = collections.Counter()
for k, v in times.items():
    if not v:
        continue
    name = min(v, key=v.get)
    if v[name] < cublas[k]:
        wins[name] += 1
        saving[name] += cublas[k] - v[name]
print("\nwinner counts (beats cuBLAS):")
for name, n in wins.most_common():
    print(f"  {n:4d}  {saving[name]:8.3f} ms  {name}")

# Greedy cover: add the variant that lowers the census total most until the total is
# within (1 - keep) of the full best-of saving.
chosen = []
cur = dict(cublas)
target = total_cu - keep * (total_cu - total_best)
names = sorted({n for v in times.values() for n in v})
while sum(cur.values()) > target + 1e-9:
    gain = {}
    for name in names:
        if name in chosen:
            continue
        g = sum(max(0.0, cur[k] - times[k][name]) for k in cur if name in times[k])
        gain[name] = g
    if not gain or max(gain.values()) <= 0:
        break
    pick = max(gain, key=gain.get)
    chosen.append(pick)
    for k in cur:
        if pick in times[k]:
            cur[k] = min(cur[k], times[k][pick])
    print(f"cover +{pick}: total {sum(cur.values()):.3f} ms")
print(f"\n{len(chosen)} variants keep {100 * keep:.0f}% of the gain")

by_family = collections.defaultdict(lambda: [0.0, 0.0])
for k in cublas:
    fam = (k[1], k[2])
    by_family[fam][0] += cublas[k]
    by_family[fam][1] += best[k]
print("\nper (N, K) family: cuBLAS ms -> best ms")
for fam, (c, b) in sorted(by_family.items(), key=lambda x: -x[1][0])[:20]:
    print(f"  N={fam[0]:6d} K={fam[1]:5d}  {c:8.3f} -> {b:8.3f}  ({c / b:.3f}x)")
