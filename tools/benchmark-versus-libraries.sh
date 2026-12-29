#!/usr/bin/env bash
# Times SIMD.cr against Rust's memchr crate and simdutf, and checks that they
# give the same answers.
#
#   tools/benchmark-versus-libraries.sh [runs]
#
# Needs cargo, a C++ compiler, curl and unzip. Downloads one release of each
# library into a temporary folder. Prints ns for SIMD.cr, ns for the library and
# the first divided by the second: below 1 SIMD.cr is faster.
set -euo pipefail
cd "$(dirname "$0")/.."
runs="${1:-5}"
[[ "$runs" =~ ^[1-9][0-9]*$ ]] || { echo "usage: tools/benchmark-versus-libraries.sh [runs]" >&2; exit 2; }
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

simdutf=v9.6.0
sum=80f15da5e637e1adf215a06771708eefed34924da2df1928b9d121d72e7b01ba
curl -sSfL --proto '=https' -o "$work/simdutf.zip" "https://github.com/simdutf/simdutf/releases/download/$simdutf/singleheader.zip"
if command -v sha256sum > /dev/null; then got="$(sha256sum "$work/simdutf.zip")"; else got="$(shasum -a 256 "$work/simdutf.zip")"; fi
[ "${got%% *}" = "$sum" ] || { echo "simdutf $simdutf has another checksum: $got" >&2; exit 1; }
unzip -q "$work/simdutf.zip" -d "$work/simdutf"
"${CXX:-c++}" -O3 -std=c++17 -c "$work/simdutf/simdutf.cpp" -o "$work/simdutf.o" &
CARGO_TARGET_DIR="$work/rust" cargo build --quiet --release --locked --manifest-path tools/versus-libraries/Cargo.toml
wait $!

LIBS="$work/rust/release/libmemchr_c.a $work/simdutf.o" crystal build --release tools/benchmark-versus-libraries.cr -o "$work/bench"
for ((i = 1; i <= runs; i++)); do "$work/bench" 2> /dev/null > "$work/$i.txt"; done
python3 -I - "$work"/[0-9]*.txt << 'TABLE'
import collections, statistics, sys
rows = collections.OrderedDict()
for path in sys.argv[1:]:
    for line in open(path):
        op, case, ours, theirs = line.split()
        rows.setdefault((op, case), []).append((float(ours), float(theirs)))
for (op, case), pairs in rows.items():
    ours, theirs = (statistics.median(p[i] for p in pairs) for i in (0, 1))
    print(f"LIB {op:7} {case:16} {ours:11.2f} {theirs:11.2f} {ours / theirs:6.2f}")
TABLE
