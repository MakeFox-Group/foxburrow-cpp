#!/usr/bin/env python3
"""The plan-system design's open questions (docs/plans/design-unified-plan-system-2026-12-16.md, Q-A..Q-F),
asked of the plan-paths test's whole traces. Each question prints its answer per op.

  qa   Attribution: is each allocation the storage of a tensor the allocating operator (or an operator
       enclosing it) returns? Unexplained allocations are listed by operator.

  qd   Loops: the repeated stretches of each trace (tandem repeats of the event stream, operators with
       allocations and frees, a free written as the age of what it frees), and whether each is balanced
       (live bytes equal at every repetition's start), as plan_repeat requires.

Usage: prove.py <trace dir> <question> [op substring]"""
import collections, math, pathlib, sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from traces import parse_cached as parse, tensors

trace_dir, question = pathlib.Path(sys.argv[1]), sys.argv[2]
only = sys.argv[3] if len(sys.argv) > 3 else ""

def op_of(path):
    # <stage>.<op>.cuda<N>[.ahead].trace
    parts = path.name.split(".")
    return next(p for p in parts[1:] if not p.startswith(("0#", "1#")) and "#" not in p and p != "trace")

def nbytes(t):
    """A tensor's allocation as the Meta allocator records it: its bytes rounded up to 512."""
    sizes, item = t
    return -(-math.prod(sizes) * item // 512) * 512

def attribution(trace):
    """-> (direct, enclosing, unexplained list of (operator, asked, enclosing operators))"""
    stack, direct, enclosing, unexplained = [], 0, 0, []
    for e in trace.events:
        if e[0] == "op":
            stack.append([e[1], []])                 # name, allocations made while it was innermost
        elif e[0] == "a":
            if stack: stack[-1][1].append(e[1])
            else: unexplained.append(("<no operator>", e[1], ()))
        elif e[0] == "end" and stack:
            name, asked = stack.pop()
            outs = {nbytes(t) for t in tensors(e[1])}
            for a in asked:
                if a in outs: direct += 1
                elif stack:
                    stack[-1][1].append(a)           # perhaps an enclosing operator returns it
                else:
                    unexplained.append((name, a, ()))
    for name, asked in stack:                    # (an operator still open at the end)
        unexplained += [(name, a, ()) for a in asked]
    return direct, enclosing, unexplained

def qa():
    totals = collections.defaultdict(lambda: [0, 0, collections.Counter(), collections.Counter()])
    for path in sorted(trace_dir.glob("*.trace")):
        op = op_of(path)
        if only and only not in op: continue
        for _, traces in parse(path):
            for t in traces:
                direct, _, unexplained = attribution(t)
                row = totals[op]
                row[0] += direct; row[1] += len(unexplained)
                for name, asked, _ in unexplained:
                    row[2][name] += 1; row[3][name] += asked
    print("op | allocations tied to a returned tensor | not tied | not tied, by operator (count, MiB summed)")
    for op, (tied, untied, names, sizes) in sorted(totals.items()):
        worst = ", ".join(f"{n} {c} ({sizes[n] / 2**20:.0f})" for n, c in names.most_common(5))
        print(f"{op} | {tied} | {untied} ({100 * untied / max(1, tied + untied):.2f}%) | {worst}")

def tokens_and_live(trace):
    """-> (token ids, live charged bytes before each event)"""
    ids, tokens, live, before, made, charged = {}, [], 0, [], 0, {}
    for e in trace.events:
        before.append(live)
        if e[0] == "op": key = e[1]
        elif e[0] == "end": key = "/"
        elif e[0] == "a":
            key = "A"; made += 1; charged[e[3]] = e[2]; live += e[2]
        else:
            key = "F%d" % (made - e[1]); live -= charged.pop(e[1], 0)
        tokens.append(ids.setdefault(key, len(ids)))
    before.append(live)
    return tokens, before

def repeats(tokens, k=16, periods=48):
    """The outermost tandem repeats of a token stream -> [(start, L, count)], non-overlapping.
    Each k-gram is hashed; for a period L, kgram[j] == kgram[j + L] over a run of r consecutive j means
    the stream repeats with period L across r + k - 1 + L tokens. Candidate periods are the commonest
    distances between consecutive occurrences of one k-gram (a stretch that occurs once an iteration
    recurs at exactly the loop's period). Where repeats overlap, the one covering most tokens wins, so a
    sampling loop wins over the blocks inside one step."""
    import numpy as np
    t = np.asarray(tokens, dtype=np.uint64)
    n = len(t)
    if n < 4 * k: return []
    h = np.zeros(n - k + 1, dtype=np.uint64)
    for j in range(k):                                   # (wrapping uint64 arithmetic: a hash)
        h = h * np.uint64(1000003) + t[j:n - k + 1 + j] + np.uint64(1)
    order = np.argsort(h, kind="stable")
    same = h[order][1:] == h[order][:-1]
    gaps = (order[1:] - order[:-1])[same]
    gaps = gaps[gaps >= k]
    if not len(gaps): return []
    values, counts = np.unique(gaps, return_counts=True)
    candidates = values[np.argsort(-counts)][:periods]
    found = []
    for L in (int(v) for v in candidates):
        eq = h[:-L] == h[L:]
        if not eq.any(): continue
        padded = np.concatenate(([False], eq, [False]))
        edges = np.flatnonzero(padded[1:] != padded[:-1])
        for a, b in zip(edges[::2], edges[1::2]):          # run of equal k-grams: j in [a, b)
            span = int(b - a) + k - 1                       # tokens equal to the ones L later
            count = span // L + 1
            if count >= 2 and count * L >= 4 * k: found.append((int(a), L, count))
    found.sort(key=lambda r: -r[1] * r[2])
    taken, chosen = [], []
    for start, L, count in found:
        end = start + L * count
        if any(start < e and s < end for s, e in taken): continue
        taken.append((start, end)); chosen.append((start, L, count))
    return sorted(chosen)

def qd():
    rows = collections.defaultdict(lambda: [0, 0, 0, 0, [], 0])   # repeats, balanced, events covered, events, bad
    for path in sorted(trace_dir.glob("*.trace")):
        op = op_of(path)
        if only and only not in op: continue
        for _, traces in parse(path):
            for t in traces:
                tokens, live = tokens_and_live(t)
                row = rows[op]; row[3] += len(tokens); row[5] += 1
                for start, L, c in repeats(tokens):
                    marks = {live[start + j * L] for j in range(c + 1)}
                    row[0] += 1; row[2] += L * c
                    if len(marks) == 1: row[1] += 1
                    elif len(row[4]) < 3:
                        drift = live[start + c * L] - live[start]
                        row[4].append(f"L={L} x{c} drift {drift / 2**20:+.1f} MiB at event {start}")
    print("op | traces | repeated stretches | balanced | events inside repeats | unbalanced examples")
    for op, (n, ok, covered, total, bad, traces) in sorted(rows.items()):
        print(f"{op} | {traces} | {n} | {ok} ({100 * ok / max(1, n):.1f}%) | {100 * covered / max(1, total):.1f}% | {'; '.join(bad)}")

{"qa": qa, "qd": qd}[question]()
