#!/usr/bin/env python3
"""E45: replay THE ONE REUSE RULE over a stage's RUN trace, allocation by allocation, beside the real pool's choices.

The rule (pool_simulation.hpp, PoolSimulation::allocate): a freed block serves a request only when it holds it and is
at most kPoolReuseRatio times it; the smallest such block; never split; otherwise the pool grows by the request.

The run trace (plan_trace_dir: <stage>.cuda<N>.run.trace, written by Arena::note_run_allocation_locked_ and
note_run_free_locked_) has `a<asked>/<block bytes>` per allocation, numbered from 1 in order -- the block at the
bytes it was carved for (PoolBlock::carved, from 006d1246: the size the arena's reuse reads; a block lent whole
granules by the space is never its span here) --, a `g` line last among an allocation's lines when the pool grew for
it (from bf2eca39: a larger block reused and a growth read alike from the bytes alone), and `f<n>` when allocation
n is freed.
The file is appended at every retirement: this replays the LAST segment (the last `T`) and prints the segment count
and that segment's `H` line, so the run can be matched with its [pool-refusals] / [pool-growths] lines.

What the replay is: the rule applied with immediate, perfect frees -- every freed block back in the cache at its `f`
line (the user's free, not the cache's return). The real pool departs from that when a free is deferred (stream
events: pending, another stream's, not yet ready), a block is quarantined or retiring, a block of another class sits
beside a region (E42), a load phase's blocks are given back (E36), or a cache is drained; none of these leaves a
line. At every allocation the rule's choice (grow, or the block it takes) is set beside the real pool's (its `g`
line, its block's carved bytes):
  - none departs: the real pool followed the rule on this run's sequence; a gap to the plan is the sequence's (the
    run's frees in another order than the plan's), not the allocator's;
  - the FIRST departure names the allocation where the real pool left the rule: read that allocation's neighbourhood
    (its `o`/`c` lines) for the cause. After a departure the replay takes the real pool's choice (resynchronised),
    so later departures are counted against the real pool's choices; the resync cannot always restore the real free
    list (a real block the replay holds live is not taken from it), so a later departure MAY still be an echo, and
    only the first is evidence on its own.
A trace without `g` lines (written before them) can only be compared by block size. Before 006d1246 its second field
was the block's span, which a lent granule run rounds past the ask: such a growth reads as a departure, said as
ambiguous. Since 006d1246 the field is the carved bytes, so a growth's block equals its ask and a larger block is a
reuse.

The user asserts with --shadow that the stage's region did not serve (its [plan-offsets-run] says served=0, as every
shadow run does): a served region's sub-spans are logged as `a` lines too, though they are carved from the region
block and never touch the pool, and nothing in the trace says which.

An allocation undone by unnote_run_allocation_locked_ while another line followed it (rare: an OOM in the lane
accounting's insert) keeps its `a` line and never gets an `f`: it reads as never freed.

--growths prints the real pool's growths in the [pool-growths] line's form: `ordinal:asked`, `<holder` after one that
passed a held block within the rule's ratio (the smallest, the earliest of equal ones: the block the rule would have
taken had it been freed, by its allocation's number), then the holders' frees (`holder>the last allocation number at
its free`) and the holders never freed. The real line marks a free by another thread `x`, and `c` a holder gone at its
growth's commit (freed, or freed and taken again, while the arena's lock was dropped; its ordinal the growth's); a
trace can tell neither.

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
                help='assert the stage\'s region did not serve (its [plan-offsets-run] says served=0); required')
ap.add_argument('--ratio', type=int, default=RATIO, help='kPoolReuseRatio (pool_simulation.hpp)')
ap.add_argument('--growths', action='store_true',
                help='print the real pool\'s growths with their holders, the [pool-growths] line\'s form')
a = ap.parse_args()
if not a.shadow:
    sys.exit('pass --shadow once the stage\'s [plan-offsets-run] line says served=0: a served region\'s sub-spans '
             'are logged as allocations and would be replayed as pool traffic')
if a.ratio < 1:
    sys.exit('--ratio must be at least 1')

lines = open(a.trace, errors='replace').read().split('\n')
starts = [i for i, l in enumerate(lines) if l == 'T' or l.startswith('T ')]
header = lines[starts[-1] - 1] if starts and starts[-1] > 0 and lines[starts[-1] - 1].startswith('H ') else '(no H)'
segment = lines[starts[-1]:] if starts else lines
print(f'segments {len(starts)}; replaying the last: {header}')
if 'truncated' in segment:
    sys.exit('the run trace is truncated (kRunTraceMaxLines): its replay would be wrong')
if len(segment) >= RUN_TRACE_MAX_LINES - 3:
    sys.exit(f'the segment holds {len(segment)} lines, at the writer\'s cap: frees past it are missing unmarked')

ALLOC = re.compile(r'a(\d+)/(\d+)')
FREE = re.compile(r'f(\d+)')
# (each allocation's record: asked, real block's carved bytes, real grew -- grew is known once its `g` line is read
#  or not)
allocations = []
frees = []           # (position among the events, allocation number)
events = []          # ('a', number) / ('f', number), in order
has_growth_lines = False
for line in segment:
    m = ALLOC.fullmatch(line)
    if m:
        allocations.append([int(m.group(1)), int(m.group(2)), False])
        events.append(('a', len(allocations)))
    elif line == 'g' and allocations:
        allocations[-1][2] = True
        has_growth_lines = True
    else:
        m = FREE.fullmatch(line)
        if m:
            events.append(('f', int(m.group(1))))

free = []            # the replay's free blocks' sizes, ascending (the real pool's, resynchronised at departures)
held = {}            # allocation number -> the size of the block it holds
rule_pool = real_pool = live = peak = 0
real_growths = []    # (number, asked, holder number or 0)
holders = set()      # the growths' holders not yet freed
holder_freed = []    # (holder number, the last allocation number at its free)
last = 0
departures = []      # (number, asked, block, real grew, the rule's choice)
ambiguous = 0        # without `g` lines: a block larger than the ask where the rule grew (growth or reuse)
unknown_frees = 0
for kind, k in events:
    if kind == 'f':
        if k in held:
            size = held.pop(k)
            live -= size
            bisect.insort(free, size)
            if k in holders:
                holders.discard(k)
                holder_freed.append((k, last))
        else:
            unknown_frees += 1
        continue
    asked, block, grew = allocations[k - 1]
    if asked == 0:
        continue     # (no pool allocation is 0 bytes: VmmSpace refuses them; PoolSimulation charges nothing)
    last = k
    i = bisect.bisect_left(free, asked)
    rule_reuses = i < len(free) and free[i] <= asked * a.ratio
    rule_choice = free[i] if rule_reuses else None
    if not has_growth_lines:
        # (sizes only: a larger block where the rule grew is a larger block reused, or, in a trace before 006d1246,
        #  a growth on a span rounded to whole granules)
        grew = block == asked and not rule_reuses
        if not rule_reuses and block > asked:
            ambiguous += 1
    if not rule_reuses:
        rule_pool += asked
    departs = (grew != (not rule_reuses)) or (not grew and rule_choice != block)
    if departs:
        departures.append((k, asked, block, grew, rule_choice))
    # (the real pool's choice, which the replay follows from here: resynchronised)
    if grew:
        real_pool += block
        # ([pool-growths] says the ask, as the arena's growth_at keeps it, and the holder: the arena's census)
        holder = min(((size, h) for h, size in held.items() if asked <= size <= asked * a.ratio), default=(0, 0))[1]
        if holder:
            holders.add(holder)
        real_growths.append((k, asked, holder))
    else:
        # (a reused block the replay's free list lacks departed above already: the rule's choice is then None or
        #  a member of the free list, neither of which is that block)
        j = bisect.bisect_left(free, block)
        if j < len(free) and free[j] == block:
            free.pop(j)
    held[k] = block
    live += block
    peak = max(peak, live)

mib = lambda b: b / 1048576.0
n = len(allocations)
print(f'allocations {n}, never freed {len(held)} ({mib(sum(held.values())):.1f} MiB); growth lines: '
      f'{"yes" if has_growth_lines else "no (a trace before them: compared by size only)"}')
if unknown_frees:
    print(f'WARNING: {unknown_frees} free(s) named no held allocation: the numbering or the trace is not the writer\'s')
print(f'real pool: {real_pool} B ({mib(real_pool):.1f} MiB), growths {len(real_growths)}, live peak {mib(peak):.1f} '
      f'MiB; the rule\'s growth bytes at its own choices (each allocation from the resynchronised state), summed: '
      f'{mib(rule_pool):.1f} MiB')
if not departures:
    print('no departure: every allocation\'s real choice is the rule\'s -- the real pool followed the rule on this '
          'sequence')
else:
    k, asked, block, grew, choice = departures[0]
    rule = 'grow' if choice is None else choice if isinstance(choice, str) else f'reuse a {choice} B block'
    print(f'FIRST DEPARTURE at allocation {k}: asked {asked} B; the real pool '
          f'{"grew" if grew else "reused"} a {block} B block, the rule would {rule}. {len(departures)} departure(s) '
          f'in all, each counted against the real pool\'s state')
if ambiguous:
    print(f'{ambiguous} allocation(s) ambiguous without growth lines (a larger block where the rule grew)')
if a.growths:
    named = {h for _, _, h in real_growths if h}
    # (each holder's free recorded once: holder_freed takes a member of `holders` and discards it, so it is a subset
    #  of `named` with no repeats, and the difference is the holders never freed)
    print('growths:' + ''.join(f' {k}:{b}' + (f'<{h}' if h else '') for k, b, h in real_growths) +
          ('; holders freed:' + (''.join(f' {h}>{at}' for h, at in holder_freed) or ' none') +
           f'; unfreed at retirement {len(named) - len(holder_freed)}' if named else ''))
