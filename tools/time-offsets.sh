#!/usr/bin/env bash
# Only on this bench branch. Times versions of SIMD.cr against C on one
# machine. Every function of every version starts at the same place in its cache
# line, at one place after the other, because the place alone changes some times
# by over 40%. Up to run 82 this script put `nop`s in front of the code instead,
# and an alignment inside a kernel undid that for the functions after it.
#
# BENCHMARK=FILE takes another program. variants/one-place.cr is that of main, which calls each search in one place.
#
#   tools/time-offsets.sh ROUNDS "NAME=TREE ..." OFFSET...    offsets in bytes, 0 to 63
set -euo pipefail
cd "$(dirname "$0")/.."
rounds=$1 trees=$2; shift 2
names=(); for tree in $trees; do names+=("${tree%%=*}"); done
out="$(mktemp -d "${TMPDIR:-/tmp}/simd-offsets.XXXXXX")"
trap 'rm -rf "$out"' EXIT
kind=; [[ "$(uname -m)" = x86_64 ]] && kind=-x86
# The C gets the same places as SIMD.cr.
for offset in "$@"; do
  mkdir "$out/c-$offset"
  for name in rows$kind search$kind short; do
    cc -O3 -std=c11 -DIDEAS=0 -S "tools/versus-C/$name.c" -o "$out/c-$offset/$name.s"
    python3 -I tools/place-functions.py "$out/c-$offset/$name.s" "$out/c-$offset/$name.placed.s" "$offset" | sed "s/^/C $name: /"
    cc -c "$out/c-$offset/$name.placed.s" -o "$out/c-$offset/$name.o"
  done
done
# LLVM's text for Arm does not say which functions use newer instructions.
march=; [[ "$(uname -m)" = aarch64 ]] && march=-march=armv9-a+sve2+sve2-aes+sve2-sha3+sve2-bitperm+aes+sha2+sha3+dotprod+i8mm+bf16+fp16+fp16fml+crypto
export out kind march
build() { # version tree offset
  set -euo pipefail
  mkdir -p "$out/$1-$3/tools"
  cp -R "$2/src" "$out/$1-$3/"
  cp "${BENCHMARK:-tools/benchmark-versus-C.cr}" "$out/$1-$3/tools/benchmark-versus-C.cr"
  export SIMD_VERSUS_C_OBJECTS="$out/c-$3/rows$kind.o $out/c-$3/search$kind.o $out/c-$3/short.o"
  link="$(CRYSTAL_CACHE_DIR="$out/cache-$1-$3" crystal build --release --emit asm --cross-compile "$out/$1-$3/tools/benchmark-versus-C.cr" -o "$out/$1-$3/run" | tail -1)"
  python3 -I tools/place-functions.py "$out/$1-$3/run.s" "$out/$1-$3/placed.s" "$3" | sed "s/^/place $1-$3 /"
  clang $march -c "$out/$1-$3/placed.s" -o "$out/$1-$3/run.o"
  eval "$link"
}
export -f build
for offset in "$@"; do for tree in $trees; do echo "${tree%%=*} ${tree#*=} $offset"; done; done | xargs -P 4 -L 1 bash -c 'build "$@"' _
# Only the rows per pass, with ROWS=1.
if [[ -n "${ROWS:-}" ]]; then
  cc -O2 -o "$out/counter" tools/branch-counter.c && "$out/counter" true
  for ((round = 1; round <= rounds; round++)); do
    for offset in "$@"; do for version in "${names[@]}"; do
      "$out/$version-$offset/run" rows | sed "s/^/$version-$offset /"
    done; done
  done
  for offset in "$@"; do for version in "${names[@]}"; do for count in 1 4 64; do
    echo "count $version-$offset 16 blocks, $count rows: $("$out/counter" "$out/$version-$offset/run" rows 16 $count)"
  done; done; done
  exit
fi
for ((round = 1; round <= rounds; round++)); do
  export SWAP=$((round % 2)) # the C and SIMD.cr change inputs, so use an even number of rounds
  for offset in "$@"; do
    for version in "${names[@]}"; do "$out/$version-$offset/run" > "$out/$version-$offset/$round"; done
  done
done
# Where the timed functions start in their cache lines: one number per version and offset, or the places differ.
for offset in "$@"; do for version in "${names[@]}"; do
  echo "address $version-$offset $(nm "$out/$version-$offset/run" | python3 -Ic 'import re, sys
print(sorted({int(l.split()[0], 16) % 64 for l in sys.stdin if re.search(r" [tT] (\*(\w+_simd<|short_\w+|SIMD::)|c_\w+$)", l)}))')"
done; done
python3 -I - "$out" "$rounds" "${names[*]}" "$@" <<'PY'
import statistics as st, sys
out, rounds, versions, offsets = sys.argv[1], int(sys.argv[2]), sys.argv[3].split(), sys.argv[4:]
times = {}
for version in versions:
    for offset in offsets:
        for n in range(1, rounds + 1):
            for line in open(f"{out}/{version}-{offset}/{n}"):
                name, c, simd = line.rstrip("\n").split("\t")[:3]
                case = times.setdefault(name, {})
                case.setdefault(("c", offset), ([], []))[n % 2].append(float(c))
                case.setdefault((version, offset), ([], []))[n % 2].append(float(simd))
middle = lambda halves: st.mean(st.median(half) for half in halves if half)
print("case | C | " + " | ".join(versions) + ", ns at each offset")
for name, case in times.items():
    row = [" ".join("%.2f" % middle(case[v, o]) for o in offsets) for v in versions]
    c = [middle(case["c", o]) for o in offsets]
    print(f"{name} | {st.mean(c):.2f} | " + " | ".join(row) + " | C " + " ".join("%.2f" % x for x in c))
PY
