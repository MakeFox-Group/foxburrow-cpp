#!/usr/bin/env python3
# 9.6 (c10'): a run trace's UNMATCHED allocations (no `m` line) by their callers. Each allocation's `c` line holds
# its native return addresses as module+offset (PIE / shared objects: the offset is the address addr2line takes);
# this resolves them with addr2line (-f -C, a return address less one: the call, not the instruction after it)
# against the objects found under the build directory, the system library directories or --lib, and prints, per
# caller chain, the count and the largest bytes -- the first resolved frames outside the allocator and LibTorch's
# dispatch, which name the code that made the allocation.
import argparse, collections, os, re, shutil, subprocess, sys
ap = argparse.ArgumentParser()
ap.add_argument('trace')
ap.add_argument('--build', default=os.path.expanduser('~/dev/foxburrow-cpp/build'))
ap.add_argument('--lib', action='append', default=[], help='another directory to find objects in')
ap.add_argument('--frames', type=int, default=4)
ap.add_argument('--all', action='store_true', help='matched allocations too')
a = ap.parse_args()
if not shutil.which('addr2line'): sys.exit('addr2line is not installed (binutils)')
lines = open(a.trace, errors='replace').read().split('\n')
starts = [i for i, l in enumerate(lines) if l == 'T' or l.startswith('T ')]
lines = lines[starts[-1]:] if starts else lines
allocs = []
for i, l in enumerate(lines):
    if not re.fullmatch(r'a\d+/\d+', l): continue
    op, matched, callers = '?', False, []
    j = i + 1
    while j < len(lines) and lines[j][:1] in ('o', 'm', 'c'):
        if lines[j].startswith('o '): op = lines[j][2:]
        elif lines[j].startswith('c'): callers = lines[j].split()[1:]
        elif lines[j].startswith('m'): matched = True
        j += 1
    if matched and not a.all: continue
    allocs.append((int(l.split('/')[1]), op, callers))
dirs = [a.build] + a.lib + ['/usr/lib64', '/usr/lib']
index = collections.defaultdict(list)   # (one walk: basename -> paths, in the directories' order)
for d in dirs:
    for root, _, files in os.walk(d):
        for f in files: index[f].append(os.path.join(root, f))
trace_time = os.path.getmtime(a.trace)
def find(mod):
    paths = index.get(mod)
    if not paths: return None
    if len(paths) > 1: print(f'note: {mod} found at {len(paths)} paths, {paths[0]} used', file=sys.stderr)
    if os.path.getmtime(paths[0]) > trace_time:
        print(f'WARNING: {paths[0]} is newer than the trace: its names may not be the run\'s', file=sys.stderr)
    return paths[0]
wanted = collections.defaultdict(set)
for _, _, cs in allocs:
    for c in cs:
        if '+' not in c: continue
        mod, off = c.rsplit('+', 1)
        wanted[mod].add(off)
names = {}
for mod, offs in wanted.items():
    path = find(mod) if mod != '?' else None
    if not path: continue   # (unresolved: left out of the chains, never crowding out the frames that name code)
    offs = sorted(offs)
    query = [hex(int(o, 16) - 1) for o in offs]   # (every frame a return address: the call is the byte before)
    out = subprocess.run(['addr2line', '-f', '-C', '-e', path] + query, capture_output=True, text=True).stdout
    out = out.split('\n')
    for k, o in enumerate(offs): names[(mod, o)] = out[2 * k] if 2 * k < len(out) else '??'
skip = re.compile(r'note_run_allocation|Arena::|FbCudaAllocator|c10::|at::native::empty|at::detail::empty|'
                  r'at::_ops::|at::empty|torch::autograd|__libc|backtrace|std::|wrapper_|at::\(anonymous|'
                  r'CUDACachingAllocator|\?\?')
chains = collections.Counter(); size = collections.Counter()
for b, op, cs in allocs:
    frames = []
    for c in cs:
        if '+' not in c: continue
        mod, off = c.rsplit('+', 1)
        f = names.get((mod, off))
        if f and not skip.search(f): frames.append(f)
    key = op + '  <-  ' + '  <-  '.join(frames[:a.frames])
    chains[key] += 1; size[key] = max(size[key], b)
for k, n in chains.most_common(25):
    print(f'{n:6d}  max {size[k] / 1048576:8.2f} MiB  {k}')
