#!/usr/bin/env python3
"""The plan-paths test's analysis, live: reads the whole-trace files the daemon writes
([scheduler] plan_trace_dir) as they appear and prints, per op, the answers the plan-system design
rests on -- as soon as an op has enough builds to answer them, so a run can be stopped the moment
the design is shown to be the wrong direction.

  Q1 STRUCTURE   Do different job shapes run the same code? Builds of one op at different input
                 shapes are compared with every size taken out (operator names, allocation and free
                 order). One structure for many shapes: one template serves them. A split prints
                 where the two first differ and which input sizes changed.
  Q2 REGIONS     The same per trace (one alternative / tiling candidate). Whole builds may differ
                 only because a shape has more candidates while every candidate's trace is shared.
  Q3 FORMULAS    Within traces of one structure, is each allocation's size a formula of the input
                 sizes? Each allocation is fitted to K * product(size^e), e in 0..2, across >= 3 shapes;
                 the rest are listed with their operator.
  Q4 KEY         Do steps, CFG and prompt length change the structure? (steps should not; the
                 prompt's chunk count may, as a symbol.)
  Q5 REPLAY      Does replaying the file's allocations and frees give the peak the trace reported?

Usage: analyse.py <trace dir> <fixture jsonl> [--once]"""
import collections, itertools, json, math, pathlib, re, sys, time

trace_dir, fixture = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
once = "--once" in sys.argv
jobs = [json.loads(line) for line in fixture.read_text().splitlines() if line.strip()]

def job_of(stage):
    match = re.match(r"testset-[0-9a-f]+-(\d+)", stage)
    return jobs[int(match[1])] if match and int(match[1]) < len(jobs) else None

class Trace:
    __slots__ = ("ops", "allocs", "signature", "peak", "pool", "replay", "frees", "_live")
def parse(path):
    """-> list of builds: (header dict, [Trace])"""
    builds, names = [], {}
    header, traces, current = None, [], None
    open_allocs = {}
    for raw in path.read_text(errors="replace").splitlines():
        if raw.startswith("H "):
            if header is not None: builds.append((header, traces))
            header = dict(kv.split("=", 1) for kv in re.findall(r"(\w+=\[[^\]]*\]|\w+=\S+)", raw[2:]))
            traces, names, current = [], {}, None
        elif raw.startswith("D "):
            _, ident, text = raw.split(" ", 2)
            names[ident] = text
        elif raw.startswith("T "):
            current = Trace(); current.ops, current.allocs, current.frees = [], [], 0
            current.peak = current.pool = None; current.replay = 0
            live = [0]; current._live = live; traces.append(current); open_allocs = {}
        elif current is None:
            continue
        elif raw.startswith("E "):
            _, peak, pool = raw.split()
            current.peak, current.pool = int(peak), int(pool)
            current.signature = hash(tuple(current.ops))
        elif raw[0] == "a" or raw[0] == "r":
            asked, charged = raw[1:].split(";")[0].split("/")
            current.allocs.append((int(asked), current.ops[-1] if current.ops else "-"))
            current.ops.append("A")
            open_allocs[len(current.allocs) - 1] = int(charged)
            current._live[0] += int(charged); current.replay = max(current.replay, current._live[0])
        elif raw[0] in "fq":
            index = int(raw[1:])
            current.ops.append("F%d" % index); current.frees += 1
            current._live[0] -= open_allocs.pop(index, 0)
        elif raw[0] == "g":
            continue
        elif raw[0] == "x":
            continue
        else:
            text = names.get(raw, "?")
            current.ops.append(text.split("|", 1)[0])
    if header is not None: builds.append((header, traces))
    return builds

def dims(inputs, job=None):
    # The job's own size first (a stage such as SDXL denoise has no tensor inputs: it reads the job),
    # then the inputs' sizes.
    own = [int((job or {}).get(k, 0)) for k in ("width", "height", "frames", "_input_width", "_input_height")]
    return own + [int(v) for v in re.findall(r"\d+", inputs)]
def shape_of(e):
    return str(dims(e[1]["inputs"], e[0]))

def fit(samples):
    """samples: [(sizes vector, bytes)] -> exponent tuple or None. bytes == align512(K * prod(size^e))."""
    varying = [i for i in range(len(samples[0][0])) if len({s[0][i] for s in samples}) > 1]
    if not varying: return ()
    if len({tuple(s[0][i] for i in varying) for s in samples}) < 3: return "few"
    for e in itertools.product(range(3), repeat=min(len(varying), 4)):
        monomial = lambda s: math.prod(s[0][i] ** k for i, k in zip(varying, e))
        top = max(samples, key=monomial)
        if monomial(top) == 0: continue
        k = top[1] / monomial(top)
        if all(abs(s[1] - k * monomial(s)) <= 512 + 1e-9 * s[1] for s in samples): return e
    return None

seen, builds = {}, collections.defaultdict(list)    # op key -> [(job, header, traces)]
printed = {}
def key_of(header, job):
    model = (job or {}).get("model") or (job or {}).get("upscaler") or (job or {}).get("kind") or "?"
    return (model, header.get("op", "?"))

def report(key, entries):
    model, op = key
    base = [e for e in entries if e[0] and e[0].get("_case") in ("ladder", "size", "length", "largest", "format",
                                                                 "upscale", "bgremove", "tag", "embed", None)]
    shapes = {shape_of(e) for e in base}
    if len(shapes) < 3: return None
    lines = []
    by_whole = collections.defaultdict(list)
    for e in base: by_whole[tuple(t.signature for t in e[2])].append(e)
    per_trace = {t.signature for e in base for t in e[2]}
    counts = sorted({len(e[2]) for e in base})
    verdict = "ONE STRUCTURE" if len(by_whole) == 1 else f"{len(by_whole)} STRUCTURES"
    lines.append(f"== {model} / {op}: {len(shapes)} input shapes -> Q1 {verdict} (whole build); "
                 f"Q2 {len(per_trace)} distinct traces, {counts[0]}-{counts[-1]} traces a build")
    if len(by_whole) > 1:
        groups = sorted(by_whole.values(), key=len, reverse=True)
        for g in groups[:6]:
            lines.append(f"     {len(g)} builds: [w,h,frames,in_w,in_h,inputs..] {sorted({shape_of(e) for e in g})[:4]}"
                         f"{' ...' if len({shape_of(e) for e in g}) > 4 else ''}  traces/build {len(g[0][2])}")
        a, b = groups[0][0][2], groups[1][0][2]
        if len(a) == len(b):
            for ta, tb in zip(a, b):
                if ta.signature != tb.signature:
                    at = next((i for i, (x, y) in enumerate(zip(ta.ops, tb.ops)) if x != y), min(len(ta.ops), len(tb.ops)))
                    lines.append(f"     first difference at event {at} of {len(ta.ops)}/{len(tb.ops)}: "
                                 f"{ta.ops[max(0, at-3):at+3]} vs {tb.ops[max(0, at-3):at+3]}")
                    break
        else:
            lines.append(f"     they differ in the NUMBER of traces ({len(a)} vs {len(b)}): the alternatives list")
    # Q3: formulas, per trace structure with >= 3 shapes
    groups = collections.defaultdict(list)
    for e in base:
        for position, t in enumerate(e[2]): groups[(position, t.signature)].append((dims(e[1]["inputs"], e[0]), t))
    fitted = unfit = few = 0; unfit_ops = collections.Counter(); unfit_bytes = fitted_bytes = 0
    for samples in groups.values():
        if len({tuple(s[0]) for s in samples}) < 3: few += 1; continue
        if len({len(s[0]) for s in samples}) > 1: continue
        for k in range(len(samples[0][1].allocs)):
            values = [(s[0], s[1].allocs[k][0]) for s in samples]
            result = fit(values)
            if result is None:
                unfit += 1; unfit_ops[samples[0][1].allocs[k][1]] += 1; unfit_bytes += max(v for _, v in values)
            elif result != "few":
                fitted += 1; fitted_bytes += max(v for _, v in values)
    if fitted + unfit:
        lines.append(f"     Q3 {fitted}/{fitted + unfit} allocations ({100 * fitted_bytes / max(1, fitted_bytes + unfit_bytes):.1f}% "
                     f"of bytes) are K*prod(size^e); not fitted, by operator: {unfit_ops.most_common(6)}")
    else:
        lines.append(f"     Q3 not yet: no trace structure seen at 3 shapes")
    # Q4: settings against the same shape's base build
    for e in entries:
        case = (e[0] or {}).get("_case", "")
        if case in ("steps-12", "steps-8", "cfg-1", "prompt-medium", "prompt-long", "negative", "negative-long", "break", "and"):
            twin = next((b for b in base if dims("", b[0]) == dims("", e[0]) and b[0].get("model") == e[0].get("model")), None)
            same = [t.signature for t in e[2]] == [t.signature for t in twin[2]] if twin else None
            lines.append(f"     Q4 {case:14} {dims('', e[0])[:3]}: "
                         f"{'same structure as the base build' if same else 'DIFFERENT structure' if twin else 'no base build at its shape yet'}")
    # Q5
    bad = [(t.replay, t.peak) for e in base for t in e[2] if t.peak is not None and t.pool == 0 and t.replay != t.peak]
    lines.append(f"     Q5 replay of the file == traced peak: {'all' if not bad else f'{len(bad)} differ, e.g. {bad[:2]}'}")
    return "\n".join(lines)

while True:
    changed = set()
    for path in sorted(trace_dir.glob("*.trace")):
        size = path.stat().st_size
        if seen.get(path) == size: continue
        if time.time() - path.stat().st_mtime < 2 and not once: continue      # (still being written)
        seen[path] = size
        for header, traces in parse(path):
            job = job_of(header.get("stage", ""))
            key = key_of(header, job)
            entry = (job, header, traces)
            if any(e[1] == header and len(e[2]) == len(traces) for e in builds[key]): continue
            builds[key].append(entry); changed.add(key)
    for key in sorted(changed):
        text = report(key, builds[key])
        if text and text != printed.get(key):
            printed[key] = text
            print(time.strftime("[%H:%M:%S] ") + text, flush=True)
    if once: break
    time.sleep(10)
