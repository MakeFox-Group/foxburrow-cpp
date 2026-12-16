#!/usr/bin/env python3
"""The plan-system design's open questions (docs/plans/design-unified-plan-system-2026-12-16.md, Q-A..Q-F),
asked of the plan-paths test's whole traces. Each question prints its answer per op.

  qa   Attribution: is each allocation the storage of a tensor the allocating operator (or an operator
       enclosing it) returns? Unexplained allocations are listed by operator.

Usage: prove.py <trace dir> <question> [op substring]"""
import collections, math, pathlib, sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from traces import parse, tensors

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

{"qa": qa}[question]()
