#!/usr/bin/env python3
"""E45: replay THE ONE REUSE RULE (pool_simulation.hpp: a freed block serves a request only when it holds it and is at
most kPoolReuseRatio times it; the smallest such block; never split; otherwise the pool grows by the request) over a
stage's RUN trace (plan_trace_dir: <stage>.cuda<N>.run.trace -- `a<asked>/<block bytes>` per allocation, numbered
from 1 in order, `f<n>` when allocation n is freed), and print what the rule's pool would be for the run's own
sequence of allocations and frees: its size, its growths, and its live peak.

Read against the stage's [pool-refusals] line (the real pool's growths and bytes) and its plan:
  rule on the run's sequence == the real pool  -> the pool follows the rule; a gap to the plan is the run's
                                                  sequence (its frees' order), not the allocator;
  rule on the run's sequence == the plan       -> the sequence is the plan's; the real pool departed from the rule
                                                  (a free that did not return its block to the cache in time).
--growths prints the rule's growths in order (index, asked, live at the time), to set beside the real pool's.

usage: pool_replay.py <run trace> [--ratio 4] [--growths]
"""
import argparse
import bisect
import sys

ap = argparse.ArgumentParser()
ap.add_argument('trace')
ap.add_argument('--ratio', type=int, default=4, help='kPoolReuseRatio (pool_simulation.hpp)')
ap.add_argument('--growths', action='store_true', help='list the rule\'s growths in order')
a = ap.parse_args()

lines = open(a.trace, errors='replace').read().split('\n')
starts = [i for i, l in enumerate(lines) if l == 'T' or l.startswith('T ')]
lines = lines[starts[-1]:] if starts else lines
if 'truncated' in lines:
    sys.exit('the run trace is truncated (kRunTraceMaxLines): its replay would be wrong')

free = []            # the free blocks' sizes, ascending
held = {}            # allocation number -> the size of the block it holds
pool = live = peak = 0
growths = []
reused_larger = 0    # real allocations whose block was larger than asked (a reuse the run trace proves)
n = 0
for line in lines:
    if line.startswith('a') and '/' in line and line[1:2].isdigit():
        asked_text, block_text = line[1:].split('/', 1)
        asked, block = int(asked_text), int(block_text)
        n += 1
        if block > asked:
            reused_larger += 1
        i = bisect.bisect_left(free, asked)
        if i < len(free) and free[i] <= asked * a.ratio:
            size = free.pop(i)
        else:
            size = asked
            pool += asked
            growths.append((n, asked, live))
        held[n] = size
        live += size
        peak = max(peak, live)
    elif line.startswith('f') and line[1:].isdigit():
        k = int(line[1:])
        if k in held:
            size = held.pop(k)
            live -= size
            bisect.insort(free, size)

mib = lambda b: b / 1048576.0
print(f'allocations {n}, frees {n - len(held)}, never freed {len(held)} ({mib(sum(held.values())):.1f} MiB)')
print(f'rule on the run\'s sequence: pool {pool} B ({mib(pool):.1f} MiB), growths {len(growths)}, '
      f'live peak {mib(peak):.1f} MiB')
print(f'real allocations on a block larger than asked (proven reuses): {reused_larger}')
if a.growths:
    for index, asked, at_live in growths:
        print(f'  growth at allocation {index}: {asked} B ({mib(asked):.2f} MiB), live {mib(at_live):.1f} MiB')
