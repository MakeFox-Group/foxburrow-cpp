"""The whole-trace files the daemon writes ([scheduler] plan_trace_dir), parsed once for every tool
(analyse.py, prove.py). Format: include/foxburrow/meta_allocation_trace.hpp, PlanStructureScope."""
import hashlib, os, pickle, re, tempfile

PARSER_VERSION = 3   # (part of the cache key: raise it whenever parse() changes)

class Trace:
    """One trace of a build. ops: operator names with "A" and "F<n>" for allocations and frees (the
    structure analyse.py compares); events: the full event list, each one of
      ("op", name, inputs)       an operator begins (inputs: its text after '|')
      ("end", outputs)           the innermost open operator ends (outputs: its text)
      ("a", asked, charged, k)   an allocation; k is the number its free names
      ("f", k)                   allocation k freed
    allocs: [(asked, operator name)], peak/pool: the E line, replay: the peak of the charged bytes."""
    __slots__ = ("ops", "events", "allocs", "charged", "frees", "peak", "pool", "replay", "signature", "_live",
                 "_open")

def tensors(text):
    """'1x77x2048:2!;i5;n' -> [((1, 77, 2048), 2)]: the tensors in an inputs or outputs text."""
    out = []
    for m in re.finditer(r"(?:^|[;{,])((?:\d+x)*\d+|s):(\d+)", text):
        sizes = () if m[1] == "s" else tuple(int(v) for v in m[1].split("x"))
        out.append((sizes, int(m[2])))
    return out

def parse(path):
    """-> [(header dict, [Trace])], one entry per build in the file."""
    builds, names = [], {}
    header, traces, current = None, [], None
    for raw in path.read_text(errors="replace").splitlines():
        if not raw: continue
        if raw.startswith("H "):
            if header is not None: builds.append((header, traces))
            header = dict(kv.split("=", 1) for kv in re.findall(r"(\w+=\[[^\]]*\]|\w+=\S+)", raw[2:]))
            traces, names, current = [], {}, None
        elif raw.startswith("D "):
            _, ident, *text = raw.split(" ", 2)
            names[ident] = text[0] if text else ""
        elif raw.startswith("T "):
            current = Trace()
            current.ops, current.events, current.allocs, current.charged = [], [], [], []
            current.frees, current.peak, current.pool, current.replay = 0, None, None, 0
            current._live, current._open = 0, {}
            traces.append(current)
        elif current is None:
            continue
        elif raw.startswith("E "):
            _, peak, pool = raw.split()
            current.peak, current.pool = int(peak), int(pool)
            # (stable across processes: Python's own string hash is randomised per process, and these
            # traces are cached and compared across runs)
            current.signature = hashlib.blake2b("\x1f".join(current.ops).encode(), digest_size=8).hexdigest()
        elif raw[0] == "a" or raw[0] == "r":
            asked, charged = (int(v) for v in raw[1:].split(";")[0].split("/"))
            # The number its free names: the Meta allocator counts from 1 (lora.cpp, the count is
            # raised before the Allocation takes it), ResourceLiveness from 0.
            k = len(current.allocs) + (1 if raw[0] == "a" else 0)
            current.allocs.append((asked, current.ops[-1] if current.ops else "-"))
            current.charged.append(charged)
            current.events.append(("a", asked, charged, k))
            current.ops.append("A")
            current._open[k] = charged
            current._live += charged; current.replay = max(current.replay, current._live)
        elif raw[0] in "fq":
            k = int(raw[1:])
            current.events.append(("f", k))
            current.ops.append("F%d" % k); current.frees += 1
            current._live -= current._open.pop(k, 0)
        elif raw[0] == "g":
            continue
        elif raw[0] == "x":
            current.events.append(("end", names.get(raw[1:], "")))
        else:
            text = names.get(raw, "?")
            name, _, inputs = text.partition("|")
            current.events.append(("op", name, inputs))
            current.ops.append(name)
    if header is not None: builds.append((header, traces))
    return builds

def parse_cached(path, cache_dir=None):
    """parse(), kept as a pickle beside nothing in the repo (the system temp directory) and reused while
    the trace file's size and modification time are unchanged."""
    st = path.stat()
    cache_dir = cache_dir or os.path.join(tempfile.gettempdir(), "plan_paths_cache")
    os.makedirs(cache_dir, exist_ok=True)
    key = hashlib.sha1(f"{PARSER_VERSION}|{path.resolve()}|{st.st_size}|{st.st_mtime_ns}".encode()).hexdigest()
    cached = os.path.join(cache_dir, key + ".pickle")
    if os.path.exists(cached):
        with open(cached, "rb") as f: return pickle.load(f)
    builds = parse(path)
    for _, traces in builds:
        for t in traces: t._open = None
    temporary = f"{cached}.{os.getpid()}.tmp"     # (two processes may parse one file at once)
    with open(temporary, "wb") as f: pickle.dump(builds, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(temporary, cached)
    return builds
