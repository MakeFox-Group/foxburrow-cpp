#!/bin/sh
# Is a split between two plan traces LOCAL? converge.sh <file A> <file B> <trace n> <scratch dir>
# Writes each trace's operator names (sizes removed; allocations as A) one a line and diffs them:
# few short hunks that repeat = a local branch, one long hunk = the code diverged.
names() {
  awk -v want="$2" '
    /^D / { id=$2; t=$0; sub(/^D [0-9]+ /, "", t); sub(/\|.*/, "", t); name[id]=t; next }
    /^T / { n=$2; next }
    n != want || /^(H|E|x|g|f|q)/ { next }
    /^[ar]/ { print "A"; next }
    { print name[$0] }' "$1"
}
names "$1" "$3" > "$4/a.ops"; names "$2" "$3" > "$4/b.ops"
diff "$4/a.ops" "$4/b.ops" > "$4/ab.diff"
total_a=$(wc -l < "$4/a.ops"); total_b=$(wc -l < "$4/b.ops")
hunks=$(grep -c '^[0-9]' "$4/ab.diff"); changed=$(grep -c '^[<>]' "$4/ab.diff")
echo "events $total_a vs $total_b; $hunks differing stretches, $changed differing lines"
echo "commonest stretches (first lines of each, counted):"
awk '/^[0-9]/ { if (h != "") print h; h=""; k=0; next } /^[<>]/ && k < 4 { h = h " " $0; k++ } END { if (h != "") print h }' "$4/ab.diff" \
  | sort | uniq -c | sort -rn | head -6 | cut -c1-230
