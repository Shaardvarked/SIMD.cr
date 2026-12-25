#!/usr/bin/env bash
# Times SIMD.cr against hand-written NEON C for the same work. Needs AArch64.
#
#   tools/benchmark-versus-C.sh [runs]
#
# The C is tools/versus-C/rows.c, search.c and short.c. These variables change the run:
#
#   IDEAS=0..5   how much of SIMD.cr's method the C uses, 0 by default. The
#                first two files list what every number adds.
#   ROWS_C=FILE, SEARCH_C=FILE, SHORT_C=FILE
#                other C with the same functions. Their signatures are in
#                tools/benchmark-versus-C.cr.
#   CFLAGS=...   more C compiler flags, such as -DLD1
#   CALLED=1     keeps SIMD.cr's functions out of the timed loop, as C is
#   BACKGROUND=1 runs on the slower cores, on macOS
#   CYCLES=1     cycles and instructions per call instead of times, on both
#                kinds of core of an Apple chip. Clock speed and other
#                programs hardly move them, so they show small differences
#                that times don't.
#
# Compare numbers only from one machine and one compiler. A chip with two kinds
# of core gives two sets of results, and a busy one can move a run between
# them. If short cases flip between runs, look at the 8 KiB ones: they show
# which core it was.
set -euo pipefail
cd "$(dirname "$0")/.."
runs="${1:-5}"
[[ "$runs" =~ ^[1-9][0-9]*$ ]] || { echo "usage: tools/benchmark-versus-C.sh [runs]" >&2; exit 2; }
rows="${ROWS_C:-tools/versus-C/rows.c}"
search="${SEARCH_C:-tools/versus-C/search.c}"
short="${SHORT_C:-tools/versus-C/short.c}"
out="$(mktemp -d "${TMPDIR:-/tmp}/simd-versus-c.XXXXXX")"
trap 'rm -rf "$out"' EXIT

for name in rows search short; do
  # shellcheck disable=SC2086
  "${CC:-cc}" -O3 -std=c11 "-DIDEAS=${IDEAS:-0}" ${CFLAGS:-} -c "${!name}" -o "$out/$name.o"
done
SIMD_VERSUS_C_OBJECTS="$out/rows.o $out/search.o $out/short.o" \
  crystal build --release --warnings all --error-on-warnings \
  ${CALLED:+-Dcalled} tools/benchmark-versus-C.cr -o "$out/benchmark"

files=()
for ((run = 1; run <= runs; run++)); do
  ${BACKGROUND:+taskpolicy -c background} "$out/benchmark" > "$out/run.$run"
  if [[ -n "${CYCLES:-}" ]]; then taskpolicy -c background "$out/benchmark" >> "$out/run.$run"; fi
  files+=("$out/run.$run")
done
"$out/benchmark" summary "${files[@]}"
