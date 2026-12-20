import os, re, sys
exec(open(os.path.expanduser('~/dev/foxburrow-cpp/tools/testset/plan_paths/plan_vs_run.py')).read().split('d = sys.argv[1]')[0])
d = sys.argv[1]; files = os.listdir(d); want = re.compile(sys.argv[2])
def resync(plan, run, look=64):
    # the run's rule: an allocation equal to the next planned size (or one a little ahead) takes it; else fallback
    j = 0; matched = 0; extra = []
    for a in run:
        k = next((x for x in range(j, min(j + look, len(plan))) if plan[x] == a), None)
        if k is None: extra.append(a); continue
        matched += 1; j = k + 1
    return matched, extra
for r in sorted(f for f in files if f.endswith('.run.trace')):
    owner, cuda = re.match(r'(.+)\.cuda(\d+)\.run\.trace$', r).groups()
    run = None
    for run in blocks(os.path.join(d, r)): pass
    if not run or not run['a']: continue
    plans = [f for f in files if f.startswith(owner + '.') and f.endswith('.cuda' + cuda + '.trace') and '.ahead.' not in f and not f.endswith('run.trace') and want.search(f)]
    best = None
    for p in plans:
        for b in blocks(os.path.join(d, p)):
            if not b['a']: continue
            m, extra = resync(b['a'], run['a'])
            if best is None or m > best[0]: best = (m, extra, p, b)
    if not best: continue
    m, extra, p, b = best
    op = re.search(r'\.([a-z0-9_]+)\.cuda', p).group(1)
    print(f"{op:24} plan {len(b['a']):5} run {len(run['a']):5} matched {100*m/len(run['a']):5.1f}% run-only {len(extra)} ({sum(extra)} B)")
