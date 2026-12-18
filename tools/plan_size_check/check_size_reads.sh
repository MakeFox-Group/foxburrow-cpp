#!/usr/bin/env bash
# Runs the S1 size-read matcher over one traced source; fails (printing every read) when it finds one.
# usage: check_size_reads.sh <build dir with compile_commands.json> <query file> <source> [header regex]
# With a header regex, the matchers also cover the inline code of the headers whose paths match it.
set -euo pipefail
[ $# -ge 3 ] || { sed -n 3p "$0" | sed 's/^# //' >&2; exit 1; }
build="$1"; query="$2"; source="$3"; headers="${4:-}"
if [ -n "$headers" ]; then
    case "$headers" in *'"'*) echo "plan size check: a header regex cannot hold a double quote" >&2; exit 1;; esac
    # (escaped for sed's replacement text: \, & and the # delimiter are special there)
    replacement="$(printf '%s' "$headers" | sed -e 's/[\\&#]/\\&/g')"
    scratch="$(mktemp)"; trap 'rm -f "$scratch"' EXIT
    sed "s#isExpansionInMainFile()#anyOf(isExpansionInMainFile(), isExpansionInFileMatching(\"${replacement}\"))#g" \
        "$query" > "$scratch"
    query="$scratch"
fi
# A CUDA source is parsed as its host code (the traced side: Meta branches and launch set-up) with the toolkit
# that compiles it: CMAKE_CUDA_COMPILER's (passed as FB_CUDA_ROOT), else nvcc's on the PATH, else /usr/local/cuda's.
cuda_args=()
case "$source" in
    *.cu)
        root="${FB_CUDA_ROOT:-}"
        if [ -z "$root" ]; then
            nvcc="$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)"
            root="$(dirname "$(dirname "$(readlink -f "$nvcc")")")"
        fi
        cuda_args=(--extra-arg=--cuda-host-only "--extra-arg=--cuda-path=$root")
        # (CCCL's headers -- thrust, cub -- under the toolkit's target directory, whichever target it ships)
        for cccl in "$root"/targets/*/include/cccl; do
            if [ -d "$cccl" ]; then cuda_args+=("--extra-arg=-isystem$cccl"); fi   # (if, not &&: set -e)
        done;;
esac
out="$(clang-query -p "$build" --extra-arg=-Wno-error "${cuda_args[@]}" -f "$query" "$source" 2>&1)" || {
    echo "$out" >&2; echo "plan size check: clang-query failed on $source" >&2; exit 1; }
# (a source that does not parse is a failure, never an empty pass: clang-query reports 0 matches for it)
# (a here-string, not a pipe: grep -q leaving early would SIGPIPE printf, and pipefail would read that as no match)
# (an error at a line's start too: clang's driver prints its own that way. Two kinds are known and harmless,
# nvcc's own flags in compile_commands.json, which clang's driver reports and drops before the parse: an unknown
# argument, and "-Werror all-warnings"'s operand read as an input file)
errors="$(grep -E '(^| )(fatal )?error: ' <<<"$out" \
          | grep -vE "^error: (unknown argument: '|no such file or directory: 'all-warnings'$)" || true)"
if [ -n "$errors" ]; then
    printf '%s\n' "$errors" >&2
    echo "plan size check: $source does not parse" >&2; exit 1
fi
matches="$(printf '%s\n' "$out" | grep -c ': note: "root" binds here' || true)"
if [ "$matches" -ne 0 ]; then
    printf '%s\n' "$out" | grep -A2 ': note: "root" binds here' >&2
    echo "plan size check: $source reads $matches tensor size(s) outside fb:: (S1)" >&2
    exit 1
fi
