#!/usr/bin/env python3
"""Per-card table of hand-written FP8 GEMM choices from the benchmarks' TSVs.

  make_fp8_table.py <card identity> <gemm census.tsv> <geglu census.tsv> <compiled variants> [margin]

Plain and Residual lines: a shape is listed only where the best compiled variant beat
cuBLASLt by more than `margin` (default 1%); the rest keep cuBLASLt. The residual epilogue
costs the plain kernel one coalesced load more and saves cuBLAS a whole separate add, so it
takes the plain winner's variant. Geglu lines: every shape, its fastest compiled variant
(there is no cuBLAS path for the interleaved projection). The compiled list is the names in
src/sdxl_fp8_gemm.cu's kVariants, one per line; a census name without a _bN suffix is _b1."""
import collections
import sys

card, gemm_tsv, geglu_tsv, compiled_file = sys.argv[1:5]
margin = float(sys.argv[5]) if len(sys.argv) > 5 else 0.01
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
gemm, cublas = rows(gemm_tsv, True)
kept = 0
for key, variants in sorted(gemm.items()):
    if not variants:
        continue
    name = min(variants, key=variants.get)
    if variants[name] < cublas[key] * (1 - margin):
        m, n, k, b = key
        for epi in (0, 1):
            lines.append(f"fp8gemm\t{card}\t{epi}\t{m}\t{n}\t{k}\t{b}\t{name}")
        kept += 1
geglu, _ = rows(geglu_tsv, False)
for key, variants in sorted(geglu.items()):
    if not variants:
        continue
    m, n, k, b = key
    lines.append(f"fp8gemm\t{card}\t2\t{m}\t{n}\t{k}\t{b}\t{min(variants, key=variants.get)}")
print("# Hand-written FP8 GEMM choices (tools/sdxl_kernels/make_fp8_table.py)")
print("# fp8gemm <card> <epilogue 0 plain|1 residual|2 geglu> <M> <N> <K> <bias> <variant>")
print("\n".join(lines))
print(f"# {kept} plain/residual shapes beat cuBLASLt by >{margin:.0%}; {len(geglu)} geglu shapes", file=sys.stderr)
