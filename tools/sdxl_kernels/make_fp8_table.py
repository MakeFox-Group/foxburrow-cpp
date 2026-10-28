#!/usr/bin/env python3
"""Per-card table of hand-written FP8 GEMM choices from the benchmarks' TSVs.

  make_fp8_table.py <card> <gemm census.tsv> <residual census.tsv> <geglu census.tsv> <compiled> [margin]

Plain lines (gemm census) and Residual lines (the residual census: the fused residual
epilogue against cuBLASLt's GEMM plus the separate fp16 add): a shape is listed only where
the best compiled variant beat that by more than `margin` (default 1%); the rest keep
cuBLASLt. Geglu lines: every shape, its fastest compiled variant (there is no cuBLAS path
for the interleaved projection). The compiled list is the names in src/sdxl_fp8_gemm.cu's
kVariants, one per line; a census name without a _bN suffix is _b1."""
import collections
import sys

card, gemm_tsv, residual_tsv, geglu_tsv, compiled_file = sys.argv[1:6]
margin = float(sys.argv[6]) if len(sys.argv) > 6 else 0.01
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
print("# Hand-written FP8 GEMM choices (tools/sdxl_kernels/make_fp8_table.py)")
print("# fp8gemm <card> <epilogue 0 plain|1 residual|2 geglu> <M> <N> <K> <bias> <variant>")
print("\n".join(lines))
print(f"# {kept[0]} plain and {kept[1]} residual shapes beat cuBLASLt by >{margin:.0%}; "
      f"{len(geglu)} geglu shapes", file=sys.stderr)
