#!/usr/bin/env python3
"""Where two plan traces first differ, with the operators' shapes: diff.py <file A> <file B> [trace n]"""
import sys
def load(path, which):
    names, traces, current = {}, [], None
    for raw in open(path, errors="replace"):
        raw = raw.rstrip("\n")
        if raw.startswith("D "):
            _, i, text = raw.split(" ", 2); names[i] = text
        elif raw.startswith("T "):
            current = []; traces.append(current)
        elif current is None or raw.startswith(("H ", "E ", "x", "g")):
            continue
        elif raw[0] in "arfq":
            current.append(raw.split(";")[0] if raw[0] in "ar" else raw[0])
        else:
            current.append(names.get(raw, "?"))
    return traces[which] if which < len(traces) else []
n = int(sys.argv[3]) if len(sys.argv) > 3 else 0
a, b = load(sys.argv[1], n), load(sys.argv[2], n)
strip = lambda e: e.split("|")[0] if not e[0] in "arfq" else e[0]
at = next((i for i, (x, y) in enumerate(zip(a, b)) if strip(x) != strip(y)), min(len(a), len(b)))
print(f"events {len(a)} vs {len(b)}; first difference at {at}")
for i in range(max(0, at - 8), at + 8):
    print(f"{i:7} {a[i][:150] if i < len(a) else '':150} || {b[i][:150] if i < len(b) else ''}")
