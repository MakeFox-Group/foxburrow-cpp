#!/usr/bin/env python3
"""Benchmark output (gemm_bench2) -> burrow kernel_tuning table lines.
Usage: make_table.py <bench.tsv> [<bench.tsv> ...] > table.tsv
Each bench file starts with '# card\t<identity>\tcublasLt\t<version>'. With several files for one card,
a later file's line for the same shape wins (the Ti spot check over the 4070 SUPER base table).
--as "<identity>" re-labels a file's choices for another card model (prefix the file with it)."""
import sys

out = {}
args = sys.argv[1:]
relabel = None
for a in args:
    if a.startswith("--as="):
        relabel = a[5:]
        continue
    card = version = None
    for line in open(a):
        f = line.rstrip("\n").split("\t")
        if line.startswith("# card"):
            card, version = f[1], f[3]
            continue
        if len(f) < 9 or not card:
            continue
        m, n, k, bias, aten, best, gain, choice = f[:8]
        out[(relabel or card, m, n, k, bias)] = (version, choice)
    relabel = None
for (card, m, n, k, bias), (version, choice) in sorted(out.items(), key=lambda x: (x[0][0], int(x[0][2]), int(x[0][3]), x[0][4], int(x[0][1]))):
    print(f"gemm\t{version}\t{card}\tHalf\t{m}\t{n}\t{k}\t{bias}\t{choice}")
