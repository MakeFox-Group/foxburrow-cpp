#!/usr/bin/env python3
"""The FP8 convolution lines of a card's kernel table from fp8_conv_bench censuses.

  make_conv_table.py <card> <plain census.tsv> <residual census.tsv> <compiled> [keep]

Every census shape gets its fastest variant among those compiled; the compiled list is
the names in src/sdxl_fp8_gemm.cu's kConvVariants, one per line. Without a compiled list
("-"), prints the greedy cover instead: the fewest variants whose best-of keeps `keep`
(default 0.995) of the full best-of saving over the single best variant, to choose what
to compile. Lines: fp8conv <card> <epilogue> <M> <Cout> <Cin> <ks> <stride> <bias> <variant>
(bias 1: SDXL's ResBlock convolutions all have one)."""
import collections
import sys

card, plain_tsv, residual_tsv, compiled_file = sys.argv[1:5]
keep = float(sys.argv[5]) if len(sys.argv) > 5 else 0.995


def census(path):
    times = collections.defaultdict(dict)   # (n, h, w, c, k, ks, stride) -> {variant: ms}
    for line in open(path):
        f = line.rstrip("\n").split("\t")
        if not f or f[0] in ("n", "BEST") or f[0].startswith("#") or len(f) < 9:
            continue
        ms = float(f[8])
        if ms > 0:
            times[tuple(int(x) for x in f[:7])][f[7]] = ms
    return times


data = {0: census(plain_tsv), 1: census(residual_tsv)}
if compiled_file == "-":
    names = sorted({v for t in data.values() for shape in t.values() for v in shape})
    shapes = [(e, s) for e, t in data.items() for s in t]
    cost = lambda chosen: sum(min(data[e][s].get(v, 1e9) for v in chosen) for e, s in shapes)
    best_all, single = cost(names), min(names, key=lambda v: cost([v]))
    chosen = [single]
    while cost(chosen) - best_all > (1 - keep) * (cost([single]) - best_all) and len(chosen) < len(names):
        chosen.append(min((v for v in names if v not in chosen), key=lambda v: cost(chosen + [v])))
    print(f"# best-of all {best_all:.2f} ms; best single ({single}) {cost([single]):.2f} ms; "
          f"cover of {len(chosen)}: {cost(chosen):.2f} ms")
    for v in chosen:
        print(v)
    sys.exit(0)

compiled = {l.strip() for l in open(compiled_file) if l.strip() and not l.startswith("#")}
# The table is keyed by M, so shapes of one M (portrait and landscape of a size) pool their
# times: the variant fastest over all of them.
pooled = collections.defaultdict(lambda: collections.defaultdict(float))
counts = collections.defaultdict(lambda: collections.defaultdict(int))
for epilogue, t in data.items():
    for (n, h, w, c, k, ks, stride), variants in t.items():
        pad = ks // 2
        m = n * ((h + 2 * pad - ks) // stride + 1) * ((w + 2 * pad - ks) // stride + 1)
        key = (epilogue, m, k, c, ks, stride)
        for v, ms in variants.items():
            if v in compiled:
                pooled[key][v] += ms
                counts[key][v] += 1
lines = []
for key in sorted(pooled):
    most = max(counts[key].values())
    usable = {v: ms for v, ms in pooled[key].items() if counts[key][v] == most}
    epilogue, m, k, c, ks, stride = key
    lines.append(f"fp8conv\t{card}\t{epilogue}\t{m}\t{k}\t{c}\t{ks}\t{stride}\t1\t{min(usable, key=usable.get)}")
print("\n".join(lines))
