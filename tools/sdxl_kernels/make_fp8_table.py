#!/usr/bin/env python3
"""Per-card table of hand-written FP8 GEMM choices from the benchmarks' TSVs.

  make_fp8_table.py <card> <gemm census.tsv> <residual census.tsv> <geglu census.tsv> <compiled> [margin]
                    [--s8 <s8 gemm census.tsv> <s8 residual census.tsv> <s8 geglu census.tsv>]

Plain lines (gemm census) and Residual lines (the residual census: the fused residual
epilogue against cuBLASLt's GEMM plus the separate fp16 add): a shape is listed only where
the best compiled variant beat that by more than `margin` (default 1%); the rest keep
cuBLASLt. Geglu lines: every shape, its fastest compiled variant (there is no cuBLAS path
for the interleaved projection). With --s8, s8gemm lines for the s8 linears ([sdxl]
linear_int8) from the benchmarks' int8 modes: every shape, its fastest compiled variant
(no cuBLAS path either). The compiled list is the names in src/sdxl_fp8_gemm.cu's
kVariants, one per line; a census name without a _bN suffix is _b1."""
import collections
import os
import sys

args = sys.argv[1:]
s8_tsvs = None
if args.count("--s8") > 1:
    sys.exit("--s8 given more than once")
if "--s8" in args:
    at = args.index("--s8")
    s8_tsvs = args[at + 1:at + 4]
    if len(s8_tsvs) != 3 or not all(os.path.isfile(a) for a in s8_tsvs):
        sys.exit("--s8 takes three existing census files: gemm, residual, geglu")
    args = args[:at] + args[at + 4:]
card, gemm_tsv, residual_tsv, geglu_tsv, compiled_file = args[:5]
margin = float(args[5]) if len(args) > 5 else 0.01
compiled = {l.strip() for l in open(compiled_file) if l.strip() and not l.startswith("#")}


def canonical(name):
    return name if "_b" in name.rsplit("_g", 1)[-1] else name + "_b1"


def rows(path, plain):
    out = collections.defaultdict(dict)   # (M, N, K, bias) -> {variant: ms}, plus cublas
    base = {}
    for line in open(path):
        f = line.rstrip("\n").split("\t")
        if not f or f[0] in ("M", "BEST") or f[0].startswith("#"):
            continue
        if plain:
            if len(f) < 8:
                continue
            m, n, k, b, name, ms, cu = int(f[0]), int(f[1]), int(f[2]), int(f[3]), f[4], float(f[5]), float(f[6])
        else:
            if len(f) < 7:
                continue
            m, n, k, name, ms, cu = int(f[0]), int(f[1]), int(f[2]), f[3], float(f[4]), float(f[5])
            b = 1
        key = (m, n, k, b)
        base[key] = cu
        name = canonical(name)
        if ms > 0 and name in compiled:
            out[key][name] = ms
    return out, base


lines = []
s8_lines = []
kept = {}
for epi, path in ((0, gemm_tsv), (1, residual_tsv)):
    census, cublas = rows(path, True)
    kept[epi] = 0
    for key, variants in sorted(census.items()):
        if not variants:
            continue
        name = min(variants, key=variants.get)
        if variants[name] < cublas[key] * (1 - margin):
            m, n, k, b = key
            lines.append(f"fp8gemm\t{card}\t{epi}\t{m}\t{n}\t{k}\t{b}\t{name}")
            kept[epi] += 1
geglu, _ = rows(geglu_tsv, False)
for key, variants in sorted(geglu.items()):
    if not variants:
        continue
    m, n, k, b = key
    lines.append(f"fp8gemm\t{card}\t2\t{m}\t{n}\t{k}\t{b}\t{min(variants, key=variants.get)}")
s8_count = 0
if s8_tsvs:
    for epi, path, plain in ((0, s8_tsvs[0], True), (1, s8_tsvs[1], True), (2, s8_tsvs[2], False)):
        census, _ = rows(path, plain)
        for key, variants in sorted(census.items()):
            if not variants:
                continue
            m, n, k, b = key
            s8_lines.append(f"s8gemm\t{card}\t{epi}\t{m}\t{n}\t{k}\t{b}\t{min(variants, key=variants.get)}")
            s8_count += 1
print("# Hand-written FP8 GEMM choices (tools/sdxl_kernels/make_fp8_table.py)")
print("# fp8gemm <card> <epilogue 0 plain|1 residual|2 geglu> <M> <N> <K> <bias> <variant>")
if lines:
    print("\n".join(lines))
if s8_tsvs:
    # (The headers assets/kernel_tuning/sdxl_fp8.tsv carries above its s8 block.)
    print("# Hand-written s8 GEMM choices for the s8 linears, [sdxl] linear_int8 (make_fp8_table.py --s8)")
    print("# s8gemm <card> <epilogue 0 plain|1 residual|2 geglu> <M> <N> <K> <bias> <variant>")
    if s8_lines:
        print("\n".join(s8_lines))
print(f"# {kept[0]} plain and {kept[1]} residual shapes beat cuBLASLt by >{margin:.0%}; "
      f"{len(geglu)} geglu shapes; {s8_count} s8 shapes", file=sys.stderr)
