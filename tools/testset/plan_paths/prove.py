#!/usr/bin/env python3
"""The plan-system design's open questions (docs/plans/design-unified-plan-system-2026-12-16.md, Q-A..Q-F),
asked of the plan-paths test's whole traces. Each question prints its answer per op.

  qa   Attribution: is each allocation the storage of a tensor the allocating operator (or an operator
       enclosing it) returns? Unexplained allocations are listed by operator.

  qd   Loops: the repeated stretches of each trace (tandem repeats of the event stream, operators with
       allocations and frees, a free written as the age of what it frees), and whether each is balanced
       (live bytes equal at every repetition's start), as plan_repeat requires.

  qc   Prediction at an unseen size: within traces of one op and one folded structure (folded(): every loop
       and tile grid folded to its first, one middle and last pass, so traces of any count compare), each
       allocation's tensor
       (from qa's attribution) has its dimensions fitted as formulas of the job's sizes on all sizes but
       one; the held-out size's allocations are predicted, the engine's Meta allocator (lora.cpp: 512
       alignment, best-fit graph-pool slots when the trace has a pool) is replayed on them, and the
       predicted peak is compared with the held-out trace's recorded peak.

  ql   Loops, classified: for each outermost repeated stretch, whether its passes allocate identical sizes,
       whether it is balanced or grows by the same bytes every pass, and whether replaying it with only
       two passes (the rest removed) gives the same peak and pool as the whole trace (the evaluation
       shortcut of plan_repeat).
  qfix The exact loop shortcut: for each outermost repeat whose passes allocate identical sizes, the
       allocator state at each pass boundary (live bytes, the free-slot multiset, the sizes of the live
       allocations); the pass after which it stops changing (balanced) or changes only by the same live
       bytes and the same peak rise every pass (growing), after which the rest can be skipped or
       extrapolated exactly. Prints the share of events an evaluation would still replay.
  qdet Determinism: builds of one op at identical sizes must give identical traces.
  qsim The allocator replica: simulate() on each trace's own sizes must give its recorded peak and pool.
  qb   Formulas: within one structure at >= 4 sizes, is every dimension of every allocated tensor a formula
       of the sizes in the design's language (§5.1)? Library byte workspaces are counted separately.
  (qc --why lists the allocations each held-out size mispredicts. ql's two-pass column is invalid: use qfix.)

How to capture traces and what a new family needs: §13 of the design.

Usage: prove.py <trace dir> <question> [file-name substring] [--why]
Flags may go anywhere; the substring is the first argument after the question that is not a flag.
qb and qc group by card (on Glucose cuda0 = RTX 5090, cuda1 = RTX 5080: CUDA orders cards fastest first, unlike nvidia-smi) as well as model, op and structure."""
import collections, hashlib, math, pathlib, sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from traces import parse_cached as parse, tensors

ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
FLAGS = {a for a in sys.argv[1:] if a.startswith("--")}
trace_dir, question = pathlib.Path(ARGS[0]), ARGS[1]
only = ARGS[2] if len(ARGS) > 2 else ""

def card_of(path):
    """The card a trace was taken on (cuda<N>); traces from different card models never share a group."""
    return next((p for p in path.name.split(".") if p.startswith("cuda")), "?")

VERDICT_SIZES = 8   # a qc verdict from fewer sizes is printed as indicative only (§13.2: the fit can be fooled)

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

def workspace_allocations(trace):
    """-> the numbers of the allocations made inside a library operator's workspace record ("fb::workspace",
    written by MetaOperatorPlanningScope::workspace): the evaluator takes these from the operator prepared for
    the job's geometry (§5.5), as execution does. Classified from the trace's operator records, never from a
    shape, so a formula buffer that happens to be 1-D bytes is still fitted."""
    stack, out, marked = [], set(), False
    for e in trace.events:
        if e[0] == "op":
            stack.append(e[1]); marked = marked or e[1] == "fb::workspace"
        elif e[0] == "end" and stack: stack.pop()
        elif e[0] == "a" and "fb::workspace" in stack: out.add(e[3])
    unmarked = False
    if not marked and not _warned_unmarked:
        maker = {e[3]: trace.allocs[n][1] for n, e in enumerate(e for e in trace.events if e[0] == "a")}
        unmarked = any(len(sizes) == 1 and item == 1 and maker.get(k) == "aten::empty"
                       for k, (sizes, item) in tensor_of_each_allocation(trace).items())
    if unmarked:
        # (1-D byte buffers and no record: the trace may predate the record, and its library workspaces be
        #  fitted as formulas -- or they are formula buffers of that shape, which is right)
        _warned_unmarked.append(True)
        print("warning: traces with 1-D byte buffers and no fb::workspace record: they may predate the record "
              "(1276d7a5), in which case their library workspaces are fitted as formulas; capture them again",
              file=sys.stderr)
    return out
_warned_unmarked = []   # (once a run)

def tensor_of_each_allocation(trace):
    """-> {allocation number: (sizes, item)} for allocations tied to a returned tensor (qa's rule)."""
    stack, out = [], {}
    for e in trace.events:
        if e[0] == "op": stack.append([e[1], []])
        elif e[0] == "a" and stack: stack[-1][1].append((e[1], e[3]))
        elif e[0] == "end" and stack:
            name, made = stack.pop()
            outs = tensors(e[1])
            left = []
            for asked, k in made:
                t = next((t for t in outs if nbytes(t) == asked), None)
                if t is not None: out[k] = t
                else: left.append((asked, k))
            if stack: stack[-1][1] += left
    return out

def qa():
    totals = collections.defaultdict(lambda: [0, 0, collections.Counter(), collections.Counter()])
    for path in sorted(trace_dir.glob("*.trace")):
        op = op_of(path)
        if only and only not in path.name: continue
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

def token_keys(trace):
    """-> (keys, live): one structural key per event (an operator's name; "/" for an end; "A" for an
    allocation; "F<n>" for the free of the allocation made n allocations earlier), and the live charged bytes
    before each event plus after the last."""
    keys, live, before, made, charged = [], 0, [], 0, {}
    for e in trace.events:
        before.append(live)
        if e[0] == "op": key = e[1]
        elif e[0] == "end": key = "/"
        elif e[0] == "a":
            key = "A"; made += 1; charged[e[3]] = e[2]; live += e[2]
        else:
            key = "F%d" % (made - e[1]); live -= charged.pop(e[1], 0)
        keys.append(key)
    before.append(live)
    return keys, before

def tokens_and_live(trace):
    """-> (token ids, live charged bytes before each event)"""
    keys, before = token_keys(trace)
    ids = {}
    return [ids.setdefault(key, len(ids)) for key in keys], before

_folded = {}   # id(trace) -> (trace, result): the trace is held, so its id is never reused meanwhile
def folded(trace):
    """-> (signature, {allocation number: key}): the trace's structure with every tandem repeat (repeats())
    folded to its first pass, one middle pass and its last pass (two passes stay two: the template's cases 2,
    3 and 4-or-more, §5.2a), and each allocation keyed by its place in that folded structure; the later middle
    passes' allocations take the first middle pass's keys. Folded in rounds until a round folds nothing: a
    2-D grid whose row period repeats() misses (its candidates are the commonest gaps, where the column period
    dominates) has its columns folded first, after which its rows are identical and fold in the next round.
    Traces of different tile counts (a tiled decode's grid, per axis) or loop counts then share a signature
    and line up allocation by allocation (Remaining work 3)."""
    if id(trace) in _folded: return _folded[id(trace)][1]
    keys, _ = token_keys(trace)
    ids = {}
    tokens = [ids.setdefault(key, len(ids)) for key in keys]
    rep = list(range(len(tokens)))
    alive = list(range(len(tokens)))      # (the original indices still in the folded stream)
    while True:
        stream = [tokens[i] for i in alive]
        drop = set()
        def visit(lo, hi):
            if hi - lo < 64: return                   # (repeats() needs 4 k-grams)
            for start, L, c in repeats(stream[lo:hi]):
                s0 = lo + start
                if c >= 3:
                    for j in range(2, c - 1):         # the later middle passes onto the first middle pass
                        for o in range(L):
                            rep[alive[s0 + j * L + o]] = alive[s0 + L + o]; drop.add(s0 + j * L + o)
                    kept = (s0, s0 + L, s0 + (c - 1) * L)
                else:
                    kept = tuple(s0 + j * L for j in range(c))
                for p in kept: visit(p, p + L)
        visit(0, len(stream))
        if not drop: break
        alive = [i for p, i in enumerate(alive) if p not in drop]
    def find(i):
        while rep[i] != i: i = rep[i]
        return i
    place = {i: n for n, i in enumerate(alive)}
    signature = hashlib.blake2b("\x1f".join(keys[i] for i in alive).encode(), digest_size=8).hexdigest()
    key_of = {e[3]: place[find(i)] for i, e in enumerate(trace.events) if e[0] == "a"}
    _folded[id(trace)] = (trace, (signature, key_of))
    return _folded[id(trace)][1]

def folded_groups(minimum):
    """-> {(model, card, op, trace position, folded signature): [(symbols, trace)]} over the selected files,
    each trace at its first symbols; and the (model, card, op, position) whose traces split over more than
    one signature, with each part's size (printed by the callers: a split shrinks a group unseen)."""
    groups = collections.defaultdict(list)
    for path in sorted(trace_dir.glob("*.trace")):
        op = op_of(path)
        if only and only not in path.name: continue
        job = job_of(path)
        for header, traces in parse(path):
            for position, t in enumerate(traces):
                if t.peak is None or not t.allocs: continue      # (an empty trace proves nothing)
                groups[(job.get("model", "?"), card_of(path), op, position, folded(t)[0])].append(
                    (symbols_of(header, job, t), t))
    parts = collections.defaultdict(list)
    for key, samples in groups.items():
        parts[key[:4]].append(len({tuple(sym) for sym, _ in samples}))
    for where, sizes in sorted(parts.items()):
        if len(sizes) > 1 and any(n < minimum for n in sizes):
            print(f"note: {' / '.join(map(str, where))} splits over {len(sizes)} folded structures, sizes "
                  f"{sorted(sizes, reverse=True)}: parts under {minimum} sizes are not judged")
    return groups

def keyed(items):
    """For traces of one folded structure: (key_of, tied, asked, library, varied), each per trace: tied {key:
    the tensor (qa's rule) of the largest allocation the key stands for}, asked {key: the largest bytes asked},
    library {keys under an fb::workspace record}, varied {keys whose allocations (a loop's later middle passes)
    asked different bytes: a size that grows pass by pass, which one formula of the sizes does not hold}."""
    key_of = [folded(t)[1] for _, t in items]
    tied, asked, library, varied = [], [], [], []
    for (_, t), keys in zip(items, key_of):
        ties, workspaces_of = tensor_of_each_allocation(t), workspace_allocations(t)
        by_key, sizes_of, lib, var = {}, {}, set(), set()
        for e in t.events:
            if e[0] != "a": continue
            key = keys[e[3]]
            if key in sizes_of and sizes_of[key] != e[1]: var.add(key)
            sizes_of[key] = max(sizes_of.get(key, 0), e[1])
            if e[3] in workspaces_of: lib.add(key)
            if e[3] in ties and (key not in by_key or nbytes(ties[e[3]]) > nbytes(by_key[key])):
                by_key[key] = ties[e[3]]
        tied.append(by_key); asked.append(sizes_of); library.append(lib); varied.append(var)
    return key_of, tied, asked, library, varied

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
        if only and only not in path.name: continue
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

def simulate(trace, sizes):
    """The engine's Meta allocator replayed (lora.cpp PreparationMetaAllocator): sizes {allocation number:
    requested bytes}; best-fit graph-pool slots when the trace was captured (its pool is not zero).
    -> (peak, pool)"""
    capture = bool(trace.pool)
    free_slots, pool, live, peak, held = [], 0, 0, 0, {}
    for e in trace.events:
        if e[0] == "a":
            b = sizes[e[3]]
            if capture and b:
                fits = [x for x in free_slots if x >= b]
                if fits:
                    b = min(fits); free_slots.remove(b)
                else:
                    pool += b
            held[e[3]] = b; live += b; peak = max(peak, live)
        elif e[0] == "f" and e[1] in held:
            b = held.pop(e[1]); live -= b
            if capture and b: free_slots.append(b)
    return peak, pool

def features(xs):
    """The size terms the formula search multiplies: each varying symbol x as x, ceil(x/d) and floor(x/d)
    (§5.1's floor division gives both). -> [(name, values over xs, callable)]"""
    width = min(len(x) for x in xs)
    out = []
    for i in range(width):
        values = [x[i] for x in xs]
        if len(set(values)) < 2: continue
        out.append((f"s{i}", values, (lambda i: lambda v: v[i])(i)))
        for d in (2, 3, 4, 5, 8, 16, 32, 64, 128, 256, 512, 1024, 4096, 8192):
            out.append((f"ceil(s{i}/{d})", [-(-v // d) for v in values], (lambda i, d: lambda v: -(-v[i] // d))(i, d)))
            out.append((f"floor(s{i}/{d})", [v // d for v in values], (lambda i, d: lambda v: v[i] // d)(i, d)))
    seen, unique = set(), []
    for f in out:                                   # (two terms equal on every sample: keep the first)
        key = tuple(f[1])
        if key not in seen: seen.add(key); unique.append(f)
    return unique

_fits = {}
def fit_value(xs, ys, max_terms=3):
    key = (tuple(map(tuple, xs)), tuple(ys))
    if key not in _fits: _fits[key] = _fit_value(xs, ys, max_terms)
    return _fits[key]

def _fit_value(xs, ys, max_terms=3):
    """Exact integer forms first (a * P + c over every product of 1-3 size terms), then the rounded
    divisions (ceil or floor of r * P). A rounded fraction fits almost any few points, so it is only taken
    when no exact product does: the operator rules the design derives formulas from produce products of
    size terms, with a rounded division only where the code divides (a chunk count, a padded length)."""
    from fractions import Fraction
    import itertools as _it
    if len(set(ys)) == 1: return lambda v, y=ys[0]: y
    terms = features(xs)
    products = []
    for n in range(1, max_terms + 1):
        for combo in _it.combinations_with_replacement(range(len(terms)), n):
            P = [math.prod(terms[t][1][k] for t in combo) for k in range(len(ys))]
            if len(set(P)) < 2: continue
            fns = [terms[t][2] for t in combo]
            fn = (lambda fns: lambda v: math.prod(f(v) for f in fns))(fns)
            fn._terms = n
            products.append((P, fn))
    for P, prod in products:
        p0, y0 = P[0], ys[0]
        other = next(((p, y) for p, y in zip(P, ys) if p != p0), None)
        if other and (other[1] - y0) % (other[0] - p0) == 0:
            a_ = (other[1] - y0) // (other[0] - p0); c_ = y0 - a_ * p0
            if a_ and all(a_ * p + c_ == y for p, y in zip(P, ys)):
                return lambda v, a_=a_, c_=c_, prod=prod: a_ * prod(v) + c_
    for P, prod in products:
        if min(P) <= 0: continue
        for mode in ("ceil", "floor"):
            lo = max(Fraction(y - 1, p) if mode == "ceil" else Fraction(y, p) for p, y in zip(P, ys))
            hi = min(Fraction(y, p) if mode == "ceil" else Fraction(y + 1, p) for p, y in zip(P, ys))
            for e in range(0, 13):
                den = 1 << e
                if mode == "ceil": num = math.floor(lo * den) + 1; ok = Fraction(num, den) <= hi
                else: num = math.ceil(lo * den); ok = Fraction(num, den) < hi
                if ok and num > 0:
                    r = Fraction(num, den)
                    if mode == "ceil":
                        return lambda v, r=r, prod=prod: -(-(r.numerator * prod(v)) // r.denominator)
                    return lambda v, r=r, prod=prod: (r.numerator * prod(v)) // r.denominator
    return _fit_sum(terms, products, ys)

def _fit_sum(terms, products, ys):
    """a * P + b * x + c: a product of up to two size terms plus a second term (a sum, e.g. image tokens +
    text tokens: §5.1's language has sums). Solved exactly from three samples for every (P, x) at once,
    then checked on every sample in integers."""
    import numpy as np
    n = len(ys)
    if n < 4: return None                        # (three unknowns: a fourth sample must confirm)
    Y = np.array(ys, dtype=np.float64)
    small = [(P, prod) for P, prod in products if getattr(prod, "_terms", 3) <= 2] or products
    Pm = np.array([P for P, _ in small], dtype=np.float64)          # (nP, n)
    for name, xv, xf in terms:
        X = np.array(xv, dtype=np.float64)
        # least squares of Y on [P, X, 1] for every P: normal equations, solved in closed form per row
        ones = np.ones(n)
        A = np.stack([Pm, np.broadcast_to(X, Pm.shape), np.broadcast_to(ones, Pm.shape)], axis=2)  # (nP,n,3)
        AtA = np.einsum("pni,pnj->pij", A, A); AtY = np.einsum("pni,n->pi", A, Y)
        det = np.linalg.det(AtA)
        ok = np.abs(det) > 1e-6
        if not ok.any(): continue
        sol = np.zeros((len(small), 3))
        sol[ok] = np.linalg.solve(AtA[ok], AtY[ok][..., None])[..., 0]
        for idx in np.nonzero(ok & (np.abs(sol[:, 0] - np.round(sol[:, 0])) < 1e-2)
                              & (np.abs(sol[:, 1] - np.round(sol[:, 1])) < 1e-2)
                              & (np.abs(sol[:, 2] - np.round(sol[:, 2])) < 1e-2)
                              & (np.round(sol[:, 0]) != 0) & (np.round(sol[:, 1]) != 0))[0]:
            a_, b_, c_ = (int(round(v)) for v in sol[idx])
            P, prod = small[idx]
            if all(a_ * p + b_ * x + c_ == y for p, x, y in zip(P, xv, ys)):
                return lambda v, a_=a_, b_=b_, c_=c_, prod=prod, xf=xf: a_ * prod(v) + b_ * xf(v) + c_
    return None

def symbols_of(header, job, trace=None, entry_ops=24):
    """The job's width, height, frames and steps, every integer in the trace header's inputs, and (given
    the trace) every integer in the shapes entering its first `entry_ops` operators. A header can hide the
    family's real inputs (H3's DiT header shows only the text; its row count -- video + audio + text
    tokens -- appears first in the operators' inputs), and the fit needs the real ones (§13.2)."""
    own = [int((job or {}).get(k, 0) or 0) for k in ("width", "height", "frames", "steps")]
    import re as _re
    out = own + [int(v) for v in _re.findall(r"\d+", header.get("inputs", ""))]
    if trace is not None:
        # every value in position, duplicates kept: within one structure the entry shapes have the same
        # ranks at every size, so position k is the same symbol in every sample (dropping a repeated value
        # -- a square grid's two equal sides -- would shift every later position at some sizes only)
        n = 0
        for e in trace.events:
            if e[0] != "op": continue
            n += 1
            if n > entry_ops: break
            for shape in _re.findall(r"(\d+(?:x\d+)*):\d", e[2]):
                out.extend(map(int, shape.split("x")))
    return out

_runs = {}
def job_of(path):
    """The job a trace came from: its name is testset-<run>-<index>..., and each test-set run records the
    jobs it ran, in order, in logs/testset/<run>/selected_jobs.jsonl."""
    import json, re as _re
    m = _re.match(r"testset-([0-9a-f]+)-(\d+)", path.name)
    if not m: return {}
    if m[1] not in _runs:
        f = trace_dir.parent / "testset" / m[1] / "selected_jobs.jsonl"
        _runs[m[1]] = [json.loads(l) for l in f.read_text().splitlines() if l.strip()] if f.exists() else []
    jobs = _runs[m[1]]
    return jobs[int(m[2])] if int(m[2]) < len(jobs) else {}

def qc():
    groups = folded_groups(5)
    print("model / card / op / trace | sizes | folded allocations predicted (workspaces from the trace; varied: "
          "a loop's passes asked different bytes, predicted at the largest) | peak and pool "
          "predicted - traced, MiB, per held-out size (never under, at most 32 over is the bar; under "
          f"{VERDICT_SIZES} sizes the verdict is indicative only)")
    verdict = collections.Counter()
    for (model, card, op, position, _), samples in sorted(groups.items(), key=lambda kv: kv[0][:4]):
        distinct = {}
        for sym, t in samples: distinct.setdefault(tuple(sym), t)
        if len(distinct) < 5: continue          # (with fewer, a held-out fit has too few points to mean anything)
        items = list(distinct.items())
        # Each trace's allocations by folded key: its tensor and its bytes, the largest of the allocations a key
        # stands for (a loop's later middle passes), so a fit is never under any of them.
        key_of, tied, asked, library, varied = keyed(items)
        numbers = sorted(asked[0])
        results, predicted_all, total_all, workspaces = [], 0, 0, 0
        tier = "" if len(items) >= VERDICT_SIZES else "indicative "
        for h in range(len(items)):
            train = [i for i in range(len(items)) if i != h]
            sym_h, t_h = items[h]
            predicted_of, predicted = {}, 0
            for k in numbers:
                xs = [list(items[i][0]) for i in train]
                if k in library[h]:
                    # a library operator's workspace: the evaluator takes it from the operator prepared
                    # for the job's geometry (§5.5), as execution does -- the traced value
                    predicted_of[k] = asked[h][k]; predicted += 1; workspaces += 1; continue
                if all(k in tied[i] for i in train) and len({len(tied[i][k][0]) for i in train}) == 1:
                    dims = []
                    for d in range(len(tied[train[0]][k][0])):
                        f = fit_value(xs, [tied[i][k][0][d] for i in train])
                        if f is None: dims = None; break
                        dims.append(f(list(sym_h)))
                    if dims is not None:
                        predicted_of[k] = nbytes((tuple(dims), tied[train[0]][k][1])); predicted += 1; continue
                f = fit_value(xs, [asked[i].get(k, 0) for i in train])
                if f is not None:
                    predicted_of[k] = -(-max(0, f(list(sym_h))) // 512) * 512; predicted += 1; continue
                predicted_of[k] = None
            total_all += len(numbers); predicted_all += predicted
            if any(v is None for v in predicted_of.values()):
                results.append("unpredicted"); verdict[tier + "unpredicted"] += 1; continue
            sizes = {e[3]: predicted_of[key_of[h][e[3]]] for e in t_h.events if e[0] == "a"}
            peak, pool = simulate(t_h, sizes)
            delta = (peak - t_h.peak) / 2**20
            pool_delta = (pool - t_h.pool) / 2**20 if t_h.pool else delta
            if "--why" in FLAGS and (peak != t_h.peak or (t_h.pool and pool != t_h.pool)):
                actual = {e[3]: e[1] for e in t_h.events if e[0] == "a"}
                maker = {e[3]: t_h.allocs[n][1] for n, e in enumerate(e for e in t_h.events if e[0] == "a")}
                wrong = [(k, sizes[k], actual[k], maker[k],
                          tied[h].get(key_of[h][k], ((), 0))[0]) for k in actual if sizes[k] != actual[k]]
                print(f"   held out {sym_h[:4]}: {len(wrong)} allocations mispredicted, e.g.",
                      [(w[3], w[4], f"pred {w[1]} actual {w[2]}") for w in wrong[:4]])
            results.append(f"{delta:+.1f}/{pool_delta:+.1f}")
            under = peak < t_h.peak or (t_h.pool and pool < t_h.pool)          # zero tolerance: one byte is under
            verdict[tier + ("under" if under else "over32" if max(delta, pool_delta) > 32 else "ok")] += 1
        print(f"{model} / {card} / {op} / {position} | {len(items)} | {predicted_all}/{total_all} "
              f"({workspaces} workspaces, {len(set().union(*varied))} varied) | {' '.join(results)}")
    print("held-out predictions:", dict(verdict))

def qb():
    """Q-B: within each folded structure (one op, one trace position; folded(): loops and tile grids of any
    count) seen at >= 4 sizes, is every dimension of every allocation's tensor a formula of the sizes
    (fit_value on ALL sizes)? Keys whose loop passes asked different bytes are counted in their own column
    (varied), outside the formula/not verdict."""
    groups = folded_groups(4)
    totals = collections.defaultdict(lambda: [0, 0, 0, collections.Counter(), 0])
    for (model, card, op, position, _), samples in groups.items():
        distinct = {}
        for sym, t in samples: distinct.setdefault(tuple(sym), t)
        if len(distinct) < 4: continue
        items = list(distinct.items())
        xs = [list(k) for k, _ in items]
        key_of, tied, asked, library, varied = keyed(items)
        any_varied = set().union(*varied)
        memo, row = {}, totals[op]
        row[2] += 1
        for k in sorted(asked[0]):
            if k in library[0]:
                row[3]["(a library workspace: from the prepared operator, §5.5)"] += 1; row[0] += 1; continue
            if k in any_varied:
                row[4] += 1; continue
            if not all(k in td for td in tied) or len({len(td[k][0]) for td in tied}) != 1:
                row[1] += 1; row[3]["(no common tensor rank)"] += 1; continue
            ok = True
            for d in range(len(tied[0][k][0])):
                ys = tuple(td[k][0][d] for td in tied)
                if ys not in memo: memo[ys] = fit_value(xs, list(ys)) is not None
                if not memo[ys]:
                    ok = False; row[3][f"key {k} {str(ys)[:70]}"] += 1; break
            row[0 if ok else 1] += 1
    print("op | folded structures at >= 4 sizes | folded allocations whose every dimension is a formula | not | "
          "varied (a loop's passes asked different bytes: apart) | commonest unfitted value lists")
    for op, (good, bad, n, worst, apart) in sorted(totals.items()):
        print(f"{op} | {n} | {good} | {bad} ({100 * bad / max(1, good + bad):.2f}%) | {apart} | {worst.most_common(3)}")

def qsim():
    """The simulator against the recorded peaks and pools, with the traced sizes."""
    rows = collections.defaultdict(lambda: [0, 0, []])
    for path in sorted(trace_dir.glob("*.trace")):
        op = op_of(path)
        if only and only not in path.name: continue
        for _, traces in parse(path):
            for t in traces:
                if t.peak is None: continue
                sizes = {e[3]: e[1] for e in t.events if e[0] == "a"}
                peak, pool = simulate(t, sizes)
                r = rows[op]; r[0] += 1
                if peak == t.peak and (not t.pool or pool == t.pool): r[1] += 1
                elif len(r[2]) < 3: r[2].append(f"peak {peak - t.peak:+d} pool {pool - (t.pool or 0):+d}")
    for op, (n, ok, bad) in sorted(rows.items()):
        print(f"{op} | {n} traces | simulator == recorded peak and pool: {ok} | {'; '.join(bad)}")

def stream_of(trace):
    """-> [("a", requested) | ("f", age)] with a free naming the allocation by how many allocations ago it
    was made, so a stretch can be cut out without renumbering."""
    out, made, order = [], 0, {}
    for e in trace.events:
        if e[0] == "a":
            order[e[3]] = made; made += 1; out.append(("a", e[1]))
        elif e[0] == "f" and e[1] in order:
            out.append(("f", made - 1 - order.pop(e[1])))
        else:
            out.append(None)                           # (operators: kept so positions match the tokens)
    return out

def simulate_stream(stream, capture):
    free_slots, pool, live, peak, held = [], 0, 0, 0, []
    for ev in stream:
        if ev is None: continue
        if ev[0] == "a":
            b = ev[1]
            if capture and b:
                fits = [x for x in free_slots if x >= b]
                if fits: b = min(fits); free_slots.remove(b)
                else: pool += b
            held.append(b); live += b; peak = max(peak, live)
        else:
            i = len(held) - 1 - ev[1]
            if 0 <= i < len(held) and held[i] is not None:
                b = held[i]; held[i] = None; live -= b
                if capture and b: free_slots.append(b)
    return peak, pool

def ql():
    rows = collections.defaultdict(lambda: collections.Counter())
    examples = collections.defaultdict(list)
    for path in sorted(trace_dir.glob("*.trace")):
        op = op_of(path)
        if only and only not in path.name: continue
        for _, traces in parse(path):
            for t in traces:
                if t.peak is None: continue
                tokens, live = tokens_and_live(t)
                stream = stream_of(t)
                full = simulate_stream(stream, bool(t.pool))
                for start, L, c in repeats(tokens):
                    passes = [[ev[1] for ev in stream[start + j * L:start + (j + 1) * L] if ev and ev[0] == "a"]
                              for j in range(c)]
                    same_sizes = all(p == passes[0] for p in passes)
                    marks = [live[start + j * L] for j in range(c + 1)]
                    steps = {marks[j + 1] - marks[j] for j in range(c)}
                    kind = ("balanced" if steps == {0} else "constant-growth" if len(steps) == 1 else "irregular")
                    key = f"{kind}/{'same-sizes' if same_sizes else 'sizes-differ'}"
                    rows[op][key] += 1
                    if c > 2 and same_sizes and kind != "irregular":
                        cut = stream[:start + 2 * L] + stream[start + c * L:]
                        short = simulate_stream(cut, bool(t.pool))
                        if kind == "balanced":
                            ok = short == full
                        else:   # growth g per pass: the removed passes would have added (c-2)*g live
                            ok = short[0] <= full[0]
                        rows[op]["two-pass replay " + ("equal" if ok else "DIFFERS")] += 1
                        if not ok and len(examples[op]) < 3:
                            examples[op].append(f"{kind} L={L} x{c}: full peak/pool {full[0] >> 20}/{full[1] >> 20} "
                                                f"MiB, two passes {short[0] >> 20}/{short[1] >> 20} MiB")
                    if kind == "irregular" and len(examples[op]) < 3:
                        examples[op].append(f"irregular L={L} x{c} growth per pass MiB "
                                            f"{[(marks[j + 1] - marks[j]) >> 20 for j in range(min(c, 6))]}")
    for op in sorted(rows):
        print(op, "|", dict(rows[op]), "|", "; ".join(examples[op]))

def qdet():
    """One stage planned more than once (on two cards, or ahead and again) must give identical traces when
    the cards are the same model; listed with the first differing event otherwise."""
    import re as _re
    seen = collections.defaultdict(dict)
    for path in sorted(trace_dir.glob("*.trace")):
        op = op_of(path)
        if only and only not in path.name: continue
        stage = path.name.split(".")[0]
        where = ".".join(p for p in path.name.split(".") if p.startswith("cuda") or p == "ahead")
        for header, traces in parse(path):
            seen[(stage, op)][where] = traces
    same = differ = 0
    for (stage, op), copies in sorted(seen.items()):
        if len(copies) < 2: continue
        (wa, a), (wb, b) = list(copies.items())[:2]
        ea = [t.events for t in a]; eb = [t.events for t in b]
        if ea == eb: same += 1; continue
        differ += 1
        first = next(((i, j) for i, (x, y) in enumerate(zip(ea, eb)) for j, (u, v) in enumerate(zip(x, y)) if u != v), None)
        detail = ""
        if first:
            i, j = first; detail = f"trace {i} event {j}: {ea[i][j][:3]} vs {eb[i][j][:3]}"
        print(f"DIFFERENT: {op} {wa} vs {wb}: traces {len(a)}/{len(b)} events {sum(map(len, ea))}/{sum(map(len, eb))} {detail}")
    print(f"one stage planned twice -> identical traces: {same}; different: {differ}")

def states(stream, capture, marks):
    """simulate_stream, returning (live, peak, pool, free slots, live sizes) at each position in marks."""
    free_slots, pool, live, peak, held, out = [], 0, 0, 0, [], {}
    wanted = set(marks)
    for pos, ev in enumerate(stream):
        if pos in wanted:
            out[pos] = (live, peak, pool, tuple(sorted(free_slots)), tuple(b for b in held if b is not None))
        if ev is None: continue
        if ev[0] == "a":
            b = ev[1]
            if capture and b:
                fits = [x for x in free_slots if x >= b]
                if fits: b = min(fits); free_slots.remove(b)
                else: pool += b
            held.append(b); live += b; peak = max(peak, live)
        else:
            i = len(held) - 1 - ev[1]
            if 0 <= i < len(held) and held[i] is not None:
                b = held[i]; held[i] = None; live -= b
                if capture and b: free_slots.append(b)
    if len(stream) in wanted:
        out[len(stream)] = (live, peak, pool, tuple(sorted(free_slots)), tuple(b for b in held if b is not None))
    return out

def skip_and_replay(trace, cuts):
    """The allocator replayed with the passes in cuts [(from, to) event positions, each a whole number of
    passes of period L ending where the loop ends] left out, as an evaluator would: allocations are named
    by number, and a free of an allocation made in a skipped pass frees the same allocation of the last
    pass that ran, lined up from the loop's end (the state at the cut equals the state at the loop's end,
    pass for pass)."""
    events, numbers = trace.events, [e[3] if e[0] == "a" else None for e in trace.events]
    alias, skip = {}, set()
    for a, b, L, first in cuts:
        # Passes line up from the loop's end: the last skipped pass is the last pass that ran, the one
        # before it the pass before that (a pass may free the allocation of one or more passes back).
        skipped = (b - a) // L
        for j in range(skipped):
            src = a + j * L
            dst = a - (skipped - j) * L
            if dst < first: continue        # (further back than the loop: freed inside the window)
            mine = [n for n in numbers[src:src + L] if n is not None]
            ran = [n for n in numbers[dst:dst + L] if n is not None]
            for k, n in enumerate(mine): alias[n] = ran[k]
        skip.update(range(a, b))
    capture = bool(trace.pool)
    free_slots, pool, live, peak, held = [], 0, 0, 0, {}
    for pos, e in enumerate(events):
        if pos in skip: continue
        if e[0] == "a":
            b = e[1]
            if capture and b:
                fits = [x for x in free_slots if x >= b]
                if fits: b = min(fits); free_slots.remove(b)
                else: pool += b
            held[e[3]] = b; live += b; peak = max(peak, live)
        elif e[0] == "f":
            n = alias.get(e[1], e[1])
            if n in held:
                b = held.pop(n); live -= b
                if capture and b: free_slots.append(b)
    return peak, pool

def qfix():
    rows = collections.defaultdict(lambda: collections.Counter())
    replayed = collections.defaultdict(lambda: [0, 0])
    for path in sorted(trace_dir.glob("*.trace")):
        op = op_of(path)
        if only and only not in path.name: continue
        for _, traces in parse(path):
            for t in traces:
                if t.peak is None: continue
                tokens, live = tokens_and_live(t)
                stream = stream_of(t)
                kept, cuts = len(stream), []
                for start, L, c in repeats(tokens):
                    passes = [[ev[1] for ev in stream[start + j * L:start + (j + 1) * L] if ev and ev[0] == "a"]
                              for j in range(c)]
                    if c < 3 or any(p != passes[0] for p in passes):
                        rows[op]["sizes differ or under 3 passes: replayed whole"] += 1; continue
                    marks = [start + j * L for j in range(c + 1)]
                    st = states(stream, bool(t.pool), marks)
                    seq = [st[m] for m in marks]
                    fixed = next((j for j in range(1, c) if seq[j] == seq[j - 1]), None)
                    if fixed is not None:
                        rows[op][f"balanced: fixed after pass {min(fixed, 4)}{'+' if fixed >= 4 else ''}"] += 1
                        kept -= (c - fixed - 1) * L
                        cuts.append((start + (fixed + 1) * L, start + c * L, L, start)); continue
                    d = [tuple(seq[j + 1][k] - seq[j][k] for k in (0, 1, 2)) + (seq[j + 1][3] == seq[j][3],) for j in range(c)]
                    lin = next((j for j in range(1, c - 1) if all(d[i] == d[j] for i in range(j, c))), None)
                    if lin is not None and d[lin][3]:
                        rows[op][f"growing: linear after pass {min(lin, 4)}"] += 1
                        kept -= (c - lin - 2) * L
                    else:
                        rows[op]["no exact shortcut: replayed whole"] += 1
                replayed[op][0] += kept; replayed[op][1] += len(stream)
                if cuts:      # the balanced passes skipped: the result must be the whole trace's, exactly
                    exact = skip_and_replay(t, cuts) == simulate(t, {e[3]: e[1] for e in t.events if e[0] == "a"})
                    rows[op]["skip verified exact" if exact else "SKIP CHANGED THE RESULT"] += 1
    for op in sorted(rows):
        r = replayed[op]
        print(f"{op} | {dict(rows[op])} | events still replayed: {100 * r[0] / max(1, r[1]):.1f}%")

{"qa": qa, "qd": qd, "qc": qc, "qsim": qsim, "ql": ql, "qdet": qdet, "qfix": qfix, "qb": qb}[question]()
