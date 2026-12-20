#!/usr/bin/env python3
# E23 experiment: per plan structure trace, the live peak (floor), the never-split best-fit pool at the 4x reuse bound
# (today's arena), and greedy-by-size static offsets (TFLite / Pisarchyk & Lee): largest first, each at the lowest
# offset that overlaps no placed allocation alive at the same time. MiB per op: the largest trace of each op.
import bisect, collections, math, os, re, sys
sys.path.insert(0, '/tmp/claude-1001/s/531059757178/scratchpad')
import importlib.util
spec = importlib.util.spec_from_file_location('rr', '/tmp/claude-1001/s/531059757178/scratchpad/ratio_replay.py')

def traces(path):
    op = None; cur = None
    for line in open(path, errors='replace'):
        line = line.rstrip('\n')
        if line.startswith('H '):
            m = re.search(r' op=(\S+)', line); op = m.group(1) if m else '?'; continue
        if line.startswith('T '):
            cur = {'op': op, 'seq': [], 'n': 0}; continue
        if cur is None: continue
        m = re.fullmatch(r'a(\d+)/(\d+)', line)
        if m:
            cur['n'] += 1; cur['seq'].append(('a', int(m.group(1)), cur['n'])); continue
        m = re.fullmatch(r'f(\d+)', line)
        if m: cur['seq'].append(('f', int(m.group(1)), 0)); continue
        m = re.fullmatch(r'E (\d+) (\d+)', line)
        if m:
            cur['peak'], cur['pool'] = int(m.group(1)), int(m.group(2)); yield cur; cur = None

def best_fit(seq, ratio=4.0):
    free = []; charged = {}; pool = 0
    for kind, a, b in seq:
        if kind == 'a':
            i = bisect.bisect_left(free, a)
            if i < len(free) and free[i] <= a * ratio: charged[b] = free.pop(i)
            else: charged[b] = a; pool += a
        else:
            c = charged.pop(a, None)
            if c is not None: bisect.insort(free, c)
    return pool

def lifetimes(seq):
    # allocation n: (size, birth step, death step); an allocation never freed lives to the end
    born = {}; out = []; step = 0
    for kind, a, b in seq:
        step += 1
        if kind == 'a': born[b] = (a, step)
        else:
            if a in born: size, t0 = born.pop(a); out.append((size, t0, step))
    for size, t0 in born.values(): out.append((size, t0, step + 1))
    return out

def live_peak(lt):
    ev = []
    for s, t0, t1 in lt: ev.append((t0, s)); ev.append((t1, -s))
    ev.sort(key=lambda e: (e[0], e[1]))   # frees before allocations at the same step
    live = peak = 0
    for _, d in ev: live += d; peak = max(peak, live)
    return peak

def greedy_by_size(lt, bucket=512):
    # (placed allocations indexed by time buckets: a placement checks only the allocations alive in its buckets)
    buckets = collections.defaultdict(list)
    top = 0
    for s, t0, t1 in sorted(lt, key=lambda x: (-x[0], x[1])):
        seen = set(); busy = []
        for b in range(t0 // bucket, (t1 - 1) // bucket + 1):
            for item in buckets[b]:
                if id(item) in seen: continue
                seen.add(id(item))
                o, sz, a0, a1 = item
                if a0 < t1 and t0 < a1: busy.append((o, o + sz))
        busy.sort()
        off = 0
        for b0, b1 in busy:
            if off + s <= b0: break
            off = max(off, b1)
        item = (off, s, t0, t1)
        for b in range(t0 // bucket, (t1 - 1) // bucket + 1): buckets[b].append(item)
        top = max(top, off + s)
    return top

MiB = 1 << 20
res = collections.defaultdict(lambda: [0, 0, 0, 0])
for name in sorted(os.listdir(sys.argv[1])):
    for t in traces(os.path.join(sys.argv[1], name)):
        # (a trace with no graph pool, the weights' own, charges as asked and keeps nothing: not a pool's)
        if not t['seq'] or t['pool'] == 0: continue
        lt = lifetimes(t['seq'])
        if len(lt) > 20000: lt_g = None
        r = res[t['op']]
        vals = (live_peak(lt), best_fit(t['seq']), greedy_by_size(lt))
        if vals[1] > r[1]: res[t['op']] = [vals[0], vals[1], vals[2], len(lt)]
tot = [0, 0, 0]
print(f"{'op':28} {'allocs':>7} {'live peak':>10} {'4x pool':>9} {'greedy':>9}")
for op, (lp, bf, gs, n) in sorted(res.items(), key=lambda x: -x[1][1]):
    print(f"{op:28} {n:7} {lp/MiB:10.0f} {bf/MiB:9.0f} {gs/MiB if gs>=0 else -1:9.0f}")
    tot[0] += lp; tot[1] += bf; tot[2] += max(gs, 0)
print(f"{'total':28} {'':7} {tot[0]/MiB:10.0f} {tot[1]/MiB:9.0f} {tot[2]/MiB:9.0f}")
