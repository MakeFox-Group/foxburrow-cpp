#!/usr/bin/env python3
"""Is a split between two plan traces LOCAL? converge.py <file A> <file B> <trace n>
Aligns the two operator sequences (sizes removed) and reports the differing stretches: how many,
how long, and which operators they hold. Few short stretches that repeat = a local branch."""
import collections, difflib, sys
def load(path, which):
    names, traces, current = {}, [], None
    for raw in open(path, errors="replace"):
        raw = raw.rstrip("\n")
        if raw.startswith("D "):
            _, i, text = raw.split(" ", 2); names[i] = text.split("|")[0]
        elif raw.startswith("T "):
            current = []; traces.append(current)
        elif current is None or raw.startswith(("H ", "E ", "x", "g", "f", "q")):
            continue
        elif raw[0] in "ar":
            current.append("A")
        else:
            current.append(names.get(raw, "?"))
    return traces[which]
a, b = load(sys.argv[1], int(sys.argv[3])), load(sys.argv[2], int(sys.argv[3]))
matcher = difflib.SequenceMatcher(None, a, b, autojunk=False)
stretches = [op for op in matcher.get_opcodes() if op[0] != "equal"]
inserted = collections.Counter()
for tag, i1, i2, j1, j2 in stretches:
    inserted[(tuple(a[i1:i2][:6]), tuple(b[j1:j2][:6]))] += 1
same = sum(i2 - i1 for tag, i1, i2, j1, j2 in matcher.get_opcodes() if tag == "equal")
print(f"events {len(a)} vs {len(b)}; {same} line up ({100 * same / max(len(a), len(b)):.1f}%); "
      f"{len(stretches)} differing stretches, {len(inserted)} distinct kinds:")
for (x, y), n in inserted.most_common(6):
    print(f"   x{n}: {list(x)} -> {list(y)}")
