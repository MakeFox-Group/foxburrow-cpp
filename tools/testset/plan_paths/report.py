#!/usr/bin/env python3
"""Counts the code paths each op's plan took: reads the daemon's [plan-structure] lines.
Usage: report.py <daemon log> [<run dir with selected_jobs.jsonl>] [--since 'YYYY-MM-DD HH:MM:SS']

Per (model, op), over the plan builds that traced anything:
  builds          plan builds (a distinct job shape each, as today's caches key them)
  whole/exact     distinct structures of the whole build, exact order of operators, allocations and frees
  whole/loops     the same with loop counts ignored (set of operator triples)
  trace/exact     distinct structures of ONE trace (one alternative or candidate), over all builds
  trace/loops     the same with loop counts ignored
  traces          how many traces one build made (min-max): the number of alternatives it tried"""
import collections, json, pathlib, re, sys

args = [a for a in sys.argv[1:] if not a.startswith("--")]
since = sys.argv[sys.argv.index("--since") + 1] if "--since" in sys.argv else ""
if "--since" in sys.argv: args.remove(since)
log = pathlib.Path(args[0])
models = {}
if len(args) > 1:
    run = pathlib.Path(args[1])
    for line in (run / "jobs.jsonl").read_text().splitlines():
        record = json.loads(line)
        if record.get("job_id"): models[record["job_id"]] = record.get("model") or record.get("kind")
LINE = re.compile(r"^\[(\S+ \S+?)\].*\[plan-structure\] stage=\S+ op=(\S+) cuda=(\d+) job=(\S+) ahead=\d elapsed_ms=(\d+) "
                  r"inputs=\[(.*?)\] traces=(\d+) allocations=\d+ frees=\d+ operators=(\d+) sequence=(\w+) operator_set=(\w+) each=\[(.*)\]")
groups = collections.defaultdict(lambda: collections.defaultdict(set))
elapsed = collections.defaultdict(float)
for line in log.open(errors="replace"):
    match = LINE.match(line)
    if not match or (since and match[1][:19] < since): continue
    _, op, cuda, job, ms, inputs, traces, operators, sequence, operator_set, each = match.groups()
    model = models.get(job, "(other traffic)" if models else "(all)")
    g = groups[(model, op)]
    g["builds"].add((job, inputs, sequence)); g["whole_exact"].add(sequence); g["whole_loops"].add(operator_set)
    g["traces"].add(int(traces)); elapsed[(model, op)] += float(ms)
    for trace in each.split(","):
        if not trace: continue
        _, _, exact, loops = trace.split("/")
        g["trace_exact"].add(exact); g["trace_loops"].add(loops)
print(f"{'model':38} {'op':18} {'builds':>6} {'whole/exact':>11} {'whole/loops':>11} {'trace/exact':>11} {'trace/loops':>11} {'traces':>9} {'build s':>8}")
for (model, op), g in sorted(groups.items()):
    print(f"{model[:38]:38} {op:18} {len(g['builds']):6} {len(g['whole_exact']):11} {len(g['whole_loops']):11} "
          f"{len(g['trace_exact']):11} {len(g['trace_loops']):11} {min(g['traces']):4}-{max(g['traces']):<4} {elapsed[(model, op)]/1000:8.1f}")
