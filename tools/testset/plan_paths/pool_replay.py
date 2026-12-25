#!/usr/bin/env python3
"""E45: replay THE ONE REUSE RULE over a stage's RUN trace, allocation by allocation, beside the real pool's choices.

The rule (pool_simulation.hpp, PoolSimulation::allocate): a freed block serves a request only when it holds it and is
at most kPoolReuseRatio times it; the smallest such block; never split; otherwise the pool grows by the request.

The run trace (plan_trace_dir: <stage>.cuda<N>.run.trace, written by Arena::note_run_allocation_locked_ and
note_run_free_locked_) has `a<asked>/<block bytes>` per allocation, numbered from 1 in order, and `f<n>` when
allocation n is freed. The file is appended at every retirement: this replays its LAST segment (the last `T`), and
prints the segment count and its `H` line so the run can be matched with its [pool-refusals] line.

What the replay is: the rule applied with immediate, perfect frees -- every freed block back in the cache at its
`f` line. The real pool departs from that when a free is deferred (stream events: pending, another stream's, not
yet ready), a block is quarantined or retiring, a block of another class sits beside a region (E42), a load phase's
blocks are given back (E36), or a cache is drained; none of these leaves a line. So the replay is a LOWER BOUND on
the real pool's growth, and it is exact only where none of them happened. The per-allocation comparison says where:
at each allocation the block the rule chooses is set beside the block the real pool used (the logged block bytes).
  - every allocation agrees: the real pool followed the rule on this run's sequence; a gap to the plan is the
    sequence's (the run's frees in another order than the plan's), not the allocator's;
  - the first disagreement names the allocation where the real pool left the rule (it grew where the rule reused,
    or took another block): read that allocation's neighbourhood (its `o`/`c` lines) for the cause.

VALID ONLY FOR A STAGE WHOSE REGION DID NOT SERVE (its [plan-offsets-run] says served=0, as every shadow run does): a
served region's sub-spans are logged as `a` lines too, though they are carved from the region block and never touch
the pool. The script refuses a trace whose header says served (no such field is written today: pass --shadow to
assert it from the stage's [plan-offsets-run] line).

usage: pool_replay.py <run trace> --shadow [--ratio 4] [--growths]
"""
import argparse
import bisect
import re
import sys

RATIO = 4                       # kPoolReuseRatio (pool_simulation.hpp)
RUN_TRACE_MAX_LINES = 1 << 20   # kRunTraceMaxLines (cuda_arena)

ap = argparse.ArgumentParser()
ap.add_argument('trace')
ap.add_argument('--shadow', action='store_true',
                help='the stage\'s region did not serve (its [plan-offsets-run] says served=0); required')
ap.add_argument('--ratio', type=int, default=RATIO, help='kPoolReuseRatio (pool_simulation.hpp)')
ap.add_argument('--growths', action='store_true', help='list the rule\'s growths in order')
a = ap.parse_args()
if not a.shadow:
    sys.exit('pass --shadow once the stage\'s [plan-offsets-run] line says served=0: a served region\'s sub-spans '
             'are logged as allocations and would be replayed as pool traffic')
if a.ratio < 1:
    sys.exit('--ratio must be at least 1')

lines = open(a.trace, errors='replace').read().split('\n')
starts = [i for i, l in enumerate(lines) if l == 'T' or l.startswith('T ')]
header = next((lines[i - 1] for i in reversed(starts) if i > 0 and lines[i - 1].startswith('H ')), '(no H line)')
segment = lines[starts[-1]:] if starts else lines
print(f'segments {len(starts)}; replaying the last: {header}')
if 'truncated' in segment:
    sys.exit('the run trace is truncated (kRunTraceMaxLines): its replay would be wrong')
if len(segment) >= RUN_TRACE_MAX_LINES:
    print(f'WARNING: the segment holds {len(segment)} lines, the writer\'s cap: frees past it may be missing')

ALLOC = re.compile(r'a(\d+)/(\d+)')
FREE = re.compile(r'f(\d+)')
free = []            # the rule's free blocks' sizes, ascending
held = {}            # allocation number -> the size of the block the rule gave it
pool = live = peak = 0
growths = []
reused_larger = 0    # real allocations on a block larger than asked (a reuse the run trace proves)
unknown_frees = 0    # `f` lines naming no allocation the replay holds (numbering drift or a double free)
first_departure = None
departures = 0
n = 0
for line in segment:
    m = ALLOC.fullmatch(line)
    if m:
        asked, block = int(m.group(1)), int(m.group(2))
        n += 1
        if block > asked:
            reused_larger += 1
        i = bisect.bisect_left(free, asked)
        if i < len(free) and free[i] <= asked * a.ratio:
            size = free.pop(i)
            grew = False
        else:
            size = asked
            pool += asked
            grew = True
            growths.append((n, asked, live))
        # (a real growth's block is the aligned request itself; a reuse's is the block taken)
        if size != block:
            departures += 1
            if first_departure is None:
                first_departure = (n, asked, block, size, grew)
        held[n] = size
        live += size
        peak = max(peak, live)
        continue
    m = FREE.fullmatch(line)
    if m:
        k = int(m.group(1))
        if k in held:
            size = held.pop(k)
            live -= size
            bisect.insort(free, size)
        else:
            unknown_frees += 1

mib = lambda b: b / 1048576.0
print(f'allocations {n}, frees matched {n - len(held)}, never freed {len(held)} ({mib(sum(held.values())):.1f} MiB)')
if unknown_frees:
    print(f'WARNING: {unknown_frees} free(s) named no held allocation: the numbering or the trace is not the writer\'s')
print(f'rule on the run\'s sequence: pool {pool} B ({mib(pool):.1f} MiB), growths {len(growths)}, '
      f'live peak {mib(peak):.1f} MiB')
print(f'real allocations on a block larger than asked (proven reuses): {reused_larger}')
if first_departure is None:
    print('every allocation\'s real block is the rule\'s: the real pool followed the rule on this sequence')
else:
    index, asked, block, size, grew = first_departure
    print(f'the real pool left the rule at allocation {index}: asked {asked} B, the real block {block} B, the rule\'s '
          f'{size} B ({"a growth" if grew else "a reuse"} by the rule); {departures} allocation(s) differ in all')
if a.growths:
    for index, asked, at_live in growths:
        print(f'  growth at allocation {index}: {asked} B ({mib(asked):.2f} MiB), live {mib(at_live):.1f} MiB')
