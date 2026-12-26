#!/usr/bin/env bash
# Only on this bench branch. Times versions of SIMD.cr against C on one
# machine, each with its code moved by several offsets, because the address of a
# loop alone changes some times by 10% or more.
#
#   tools/time-offsets.sh ROUNDS "NAME=TREE ..." OFFSET...    offsets in `nop`s
set -euo pipefail
cd "$(dirname "$0")/.."
rounds=$1 trees=$2; shift 2
names=(); for tree in $trees; do names+=("${tree%%=*}"); done
out="$(mktemp -d "${TMPDIR:-/tmp}/simd-offsets.XXXXXX")"
trap 'rm -rf "$out"' EXIT
kind=; [[ "$(uname -m)" = x86_64 ]] && kind=-x86
for name in rows$kind search$kind short; do cc -O3 -std=c11 -DIDEAS=0 -c "tools/versus-C/$name.c" -o "$out/$name.o"; done
export SIMD_VERSUS_C_OBJECTS="$out/rows$kind.o $out/search$kind.o $out/short.o" out
build() { # version tree offset
  mkdir -p "$out/$1-$3/tools"
  cp -R "$2/src" "$out/$1-$3/"
  python3 -I - tools/benchmark-versus-C.cr "$out/$1-$3/tools/benchmark-versus-C.cr" "$3" <<'PY'
import sys
source, target, nops = sys.argv[1:]
text = open(source).read()
first = text.index("\n") + 1
shift = f'@[NoInline]\ndef code_shift : Nil\n  asm("b 1f\n.rept {nops}\nnop\n.endr\n1:" :::: "volatile")\nend\ncode_shift\n'
if sys.platform == "linux" and __import__("platform").machine() == "x86_64":
    shift = shift.replace('"b 1f', '"jmp 1f')
open(target, "w").write(text[:first] + shift + text[first:])
PY
  CRYSTAL_CACHE_DIR="$out/cache-$1-$3" crystal build --release "$out/$1-$3/tools/benchmark-versus-C.cr" -o "$out/$1-$3/run"
}
export -f build
for offset in "$@"; do for tree in $trees; do echo "${tree%%=*} ${tree#*=} $offset"; done; done | xargs -P 4 -L 1 bash -c 'build "$@"' _
for ((round = 1; round <= rounds; round++)); do
  for offset in "$@"; do
    for version in "${names[@]}"; do "$out/$version-$offset/run" > "$out/$version-$offset/$round"; done
  done
done
# Where the AVX2 comparison starts in its cache line, to go with its times.
for offset in "$@"; do for version in "${names[@]}"; do
  echo "address $version-$offset $(nm "$out/$version-$offset/run" | awk '/X86::AVX2::first_mismatch</ {print $1; exit}')"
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
                case.setdefault("c", []).append(float(c))
                case.setdefault((version, offset), []).append(float(simd))
print("case | C | " + " | ".join(versions) + ", ns at each offset")
for name, case in times.items():
    row = [" ".join("%.2f" % st.median(case[v, o]) for o in offsets) for v in versions]
    print(f"{name} | {st.median(case['c']):.2f} | " + " | ".join(row))
PY
