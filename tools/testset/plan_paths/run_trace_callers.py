#!/usr/bin/env python3
# 9.6 (c10'): a run trace's UNMATCHED allocations (no `m` line) by their callers. Each allocation's `c` line holds
# its native return addresses as module+offset; this resolves them with addr2line (-f -C) against the objects in
# the build directory (or a path given per module), and prints, per caller chain, the count and bytes -- the first
# frames outside the allocator and LibTorch's dispatch, which name the code that made the allocation.
#   run_trace_callers.py <run.trace> [--build DIR] [--frames N] [--all]
import os, re, subprocess, sys, collections
args = [a for a in sys.argv[1:] if not a.startswith('--')]
opt = {a.split('=')[0]: (a.split('=')[1] if '=' in a else True) for a in sys.argv[1:] if a.startswith('--')}
build = opt.get('--build', os.path.expanduser('~/dev/foxburrow-cpp/build'))
nframes = int(opt.get('--frames', 4))
lines = open(args[0], errors='replace').read().split('\n')
starts = [i for i, l in enumerate(lines) if l == 'T' or l.startswith('T ')]
lines = lines[starts[-1]:] if starts else lines
allocs = []
for i, l in enumerate(lines):
    if not re.fullmatch(r'a\d+/\d+', l): continue
    op, matched, callers = '?', False, []
    j = i + 1
    while j < len(lines) and lines[j][:1] in ('o', 'm', 'c') and not re.fullmatch(r'a\d+/\d+', lines[j]):
        if lines[j].startswith('o '): op = lines[j][2:]
        elif lines[j].startswith('c'): callers = lines[j].split()[1:]
        elif lines[j].startswith('m'): matched = True
        j += 1
    if matched and '--all' not in opt: continue
    allocs.append((int(l.split('/')[1]), op, callers))
# resolve every distinct module+offset with one addr2line per module
wanted = collections.defaultdict(set)
for _, _, cs in allocs:
    for c in cs:
        mod, off = c.rsplit('+', 1); wanted[mod].add(off)
names = {}
def find(mod):
    for root, _, files in os.walk(build):
        if mod in files: return os.path.join(root, mod)
    for d in ('/usr/lib64', '/usr/lib', os.path.expanduser('~/.local/lib')):
        if os.path.exists(os.path.join(d, mod)): return os.path.join(d, mod)
    return None
for mod, offs in wanted.items():
    path = find(mod); offs = sorted(offs)
    if not path:
        for o in offs: names[mod + '+' + o] = mod + '+' + o
        continue
    out = subprocess.run(['addr2line', '-f', '-C', '-e', path] + offs, capture_output=True, text=True).stdout.split('\n')
    for k, o in enumerate(offs): names[mod + '+' + o] = (out[2 * k] if 2 * k < len(out) else '?')
skip = re.compile(r'note_run_allocation|Arena::|FbCudaAllocator|c10::|at::native::empty|at::detail::empty|'
                  r'at::_ops::|at::empty|c10::impl|torch::autograd|__libc|backtrace|operator\(\)\(\) const \[clone|'
                  r'std::|wrapper_|at::\(anonymous|CUDACachingAllocator|_PyEval|\?\?')
chains = collections.Counter(); size = collections.Counter()
for b, op, cs in allocs:
    frames = [names.get(c, c) for c in cs]
    keep = [f for f in frames if not skip.search(f)][:nframes]
    key = op + '  <-  ' + '  <-  '.join(keep)
    chains[key] += 1; size[key] = max(size[key], b)
for k, n in chains.most_common(25):
    print(f'{n:6d}  max {size[k] / 1048576:8.2f} MiB  {k}')
