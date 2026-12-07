#!/usr/bin/env bash
# Runs `crystal spec` as x86-64 under Rosetta 2 (tools/rosetta_x86.sh) on an
# Apple-silicon Mac, and separates known Rosetta differences
# (tools/rosetta_known.txt) from real failures. Arguments go to `crystal spec`;
# SIMD_DISABLE_FEATURES and the other SIMD_* variables pass through.
#
#   tools/rosetta_spec.sh
#   SIMD_DISABLE_FEATURES=avx2 tools/rosetta_spec.sh spec/track3_utf8_spec.cr
#
# Exit status: 0 when every failure is a known difference, 1 when any other
# example fails, and the runner's own status when it fails without reporting
# failed examples (a compile error, a crash).
set -uo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"
# SIMD_ROSETTA_KNOWN overrides the list, to test this script.
known_file=${SIMD_ROSETTA_KNOWN:-$root/tools/rosetta_known.txt}
log=$(mktemp "${TMPDIR:-/tmp}/simd-rosetta-spec.XXXXXX")

export SIMD_SKIP_COMPILE_PROBES=${SIMD_SKIP_COMPILE_PROBES:-1}
"$root/tools/rosetta_x86.sh" crystal spec --no-color "$@" 2>&1 | tee "$log"
status=${PIPESTATUS[0]}

# `crystal spec` lists each failed example as "crystal spec <file>:<line> # ...".
failed=$(sed -nE 's/^crystal spec ([^ ]+:[0-9]+).*/\1/p' "$log" | sed -e "s#^$root/##" -e 's#^\./##' | sort -u)
known=$(sed -e 's/#.*//' "$known_file" | awk 'NF { print $1 }' | sort -u)

if [ "$status" -ne 0 ] && [ -z "$failed" ]; then
  echo "rosetta_spec: crystal spec exited $status without listing failed examples; log: $log" >&2
  exit "$status"
fi

unknown=$(comm -23 <(printf '%s\n' "$failed" | sed '/^$/d') <(printf '%s\n' "$known" | sed '/^$/d'))
matched=$(comm -12 <(printf '%s\n' "$failed" | sed '/^$/d') <(printf '%s\n' "$known" | sed '/^$/d'))

echo
if [ -n "$matched" ]; then
  echo "rosetta_spec: known Rosetta differences (tools/rosetta_known.txt):"
  printf '  %s\n' $matched
fi
# Only a whole, unmasked run can show that a known difference is gone.
if [ "$#" -eq 0 ] && [ -z "${SIMD_DISABLE_FEATURES:-}" ]; then
  stale=$(comm -13 <(printf '%s\n' "$failed" | sed '/^$/d') <(printf '%s\n' "$known" | sed '/^$/d'))
  if [ -n "$stale" ]; then
    echo "rosetta_spec: listed but passed in this whole unmasked run; remove from tools/rosetta_known.txt:"
    printf '  %s\n' $stale
  fi
fi
if [ -n "$unknown" ]; then
  echo "rosetta_spec: FAIL, failures not explained by tools/rosetta_known.txt:"
  printf '  %s\n' $unknown
  echo "rosetta_spec: log: $log"
  exit 1
fi
rm -f "$log"
echo "rosetta_spec: PASS (x86-64 under Rosetta 2; native x86-64 remains the authority)"
