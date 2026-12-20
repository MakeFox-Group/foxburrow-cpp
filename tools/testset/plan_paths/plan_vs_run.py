#!/usr/bin/env python3
# E23: a stage's run trace (<owner>.cuda<N>.run.trace, the arena's execution pool) against its plan traces
# (<stage>.<op>.cuda<N>.trace, the Meta trace): do the allocation sequences match, size for size and in order?
import os, re, sys, collections
def blocks(path):
    cur = None; head = ''
    for line in open(path, errors='replace'):
        line = line.rstrip('\n')
        if line.startswith('H '): head = line; continue
        if line.startswith('T'):
            cur = {'head': head, 'a': [], 'f': 0}; continue
        if cur is None: continue
        m = re.fullmatch(r'a(\d+)/(\d+)', line)
        if m: cur['a'].append(int(m.group(1))); continue
        if re.fullmatch(r'f\d+', line): cur['f'] += 1; continue
        if line.startswith('E '):
            yield cur; cur = None
d = sys.argv[1]
files = os.listdir(d)
runs = [f for f in files if f.endswith('.run.trace')]
stats = collections.Counter()
for r in sorted(runs):
    m = re.match(r'(.+)\.cuda(\d+)\.run\.trace$', r)
    owner, cuda = m.group(1), m.group(2)
    # (the file keeps one block a retirement: the latest run is compared)
    run = None
    for run in blocks(os.path.join(d, r)): pass
    if not run or not run['a']: stats['run empty'] += 1; continue
    plans = [f for f in files if f.startswith(owner + '.') and f.endswith('.cuda' + cuda + '.trace') and not f.endswith('.run.trace') and '.ahead.' not in f]
    best = None
    for p in plans:
        for b in blocks(os.path.join(d, p)):
            if not b['a']: continue
            n = min(len(b['a']), len(run['a']))
            first = next((i for i in range(n) if b['a'][i] != run['a'][i]), None)
            same = first is None and len(b['a']) == len(run['a'])
            score = (same, first if first is not None else n)
            if best is None or score > best[0]: best = (score, p, b, first)
    if best is None: stats['no plan trace'] += 1; print(f"{r}: no plan trace"); continue
    (same, _), p, b, first = best
    op = re.search(r'\.([a-z0-9_]+)\.cuda', p); op = op.group(1) if op else '?'
    stats['equal' if same else 'differ'] += 1
    if same: print(f"{op:26} EQUAL   {len(run['a'])} allocations")
    else:
        i = first if first is not None else min(len(b['a']), len(run['a']))
        print(f"{op:26} DIFFER  plan {len(b['a'])} run {len(run['a'])} allocations; first difference at #{i+1}: "
              f"plan {b['a'][i] if i < len(b['a']) else '-'} run {run['a'][i] if i < len(run['a']) else '-'}")
print(dict(stats))
