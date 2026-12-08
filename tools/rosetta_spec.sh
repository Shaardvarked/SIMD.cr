#!/usr/bin/env bash
# Runs `crystal spec` as x86-64 under Rosetta 2 (tools/rosetta_x86.sh) on an
# Apple-silicon Mac, and separates known Rosetta differences
# (tools/rosetta_known.txt) from real failures. Arguments go to `crystal spec`;
# SIMD_DISABLE_FEATURES and the other SIMD_* variables pass through.
#
#   tools/rosetta_spec.sh
#   SIMD_DISABLE_FEATURES=avx2 tools/rosetta_spec.sh spec/track3_utf8_spec.cr
#   SIMD_ROSETTA_MASKS="none avx2 ssse3 all" tools/rosetta_spec.sh
#
# SIMD_ROSETTA_MASKS builds the specs once and runs the binary under each
# feature mask in parallel (`none` is unmasked); each mask replaces
# SIMD_DISABLE_FEATURES, which is read at run time. Spec files and
# directories in the arguments are built (default: spec/), every other
# argument goes to the spec runner, and each mask's result is reported in
# turn once all have finished.
#
# Exit status: 0 when every failure is a known difference, 1 when any other
# example fails, and the runner's own status when it fails without reporting
# failed examples (a compile error, a crash); with SIMD_ROSETTA_MASKS, 2 when
# the build fails and otherwise the worst mask's status.
set -uo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root" || exit 2
# SIMD_ROSETTA_KNOWN overrides the list, to test this script.
known_file=${SIMD_ROSETTA_KNOWN:-$root/tools/rosetta_known.txt}

export SIMD_SKIP_COMPILE_PROBES=${SIMD_SKIP_COMPILE_PROBES:-1}

# Checks one run's log against the known list and prints the verdict.
# Arguments: log, the run's exit status, its mask ("" when unmasked), whether
# it was a whole run (no arguments), and a label for the messages.
check() {
  local log=$1 status=$2 mask=$3 whole=$4 tag=$5
  local failed known unknown matched stale
  # The runner lists each failed example as "crystal spec <file>:<line> # ...".
  failed=$(sed -nE 's/^crystal spec ([^ ]+:[0-9]+).*/\1/p' "$log" | sed -e "s#^$root/##" -e 's#^\./##' | sort -u)
  known=$(sed -e 's/#.*//' "$known_file" | awk 'NF { print $1 }' | sort -u)

  if [ "$status" -ne 0 ] && [ -z "$failed" ]; then
    echo "$tag: the spec run exited $status without listing failed examples; log: $log" >&2
    return "$status"
  fi

  unknown=$(comm -23 <(printf '%s\n' "$failed" | sed '/^$/d') <(printf '%s\n' "$known" | sed '/^$/d'))
  matched=$(comm -12 <(printf '%s\n' "$failed" | sed '/^$/d') <(printf '%s\n' "$known" | sed '/^$/d'))

  if [ -n "$matched" ]; then
    echo "$tag: known Rosetta differences (tools/rosetta_known.txt):"
    printf '  %s\n' $matched
  fi
  # Only a whole, unmasked run can show that a known difference is gone.
  if [ "$whole" = 1 ] && [ -z "$mask" ]; then
    stale=$(comm -13 <(printf '%s\n' "$failed" | sed '/^$/d') <(printf '%s\n' "$known" | sed '/^$/d'))
    if [ -n "$stale" ]; then
      echo "$tag: listed but passed in this whole unmasked run; remove from tools/rosetta_known.txt:"
      printf '  %s\n' $stale
    fi
  fi
  if [ -n "$unknown" ]; then
    echo "$tag: FAIL, failures not explained by tools/rosetta_known.txt:"
    printf '  %s\n' $unknown
    echo "$tag: log: $log"
    return 1
  fi
  echo "$tag: PASS (x86-64 under Rosetta 2; native x86-64 remains the authority)"
  return 0
}

whole=0
[ "$#" -eq 0 ] && whole=1

if [ -z "${SIMD_ROSETTA_MASKS:-}" ]; then
  log=$(mktemp "${TMPDIR:-/tmp}/simd-rosetta-spec.XXXXXX")
  "$root/tools/rosetta_x86.sh" crystal spec --no-color "$@" 2>&1 | tee "$log"
  status=${PIPESTATUS[0]}
  echo
  check "$log" "$status" "${SIMD_DISABLE_FEATURES:-}" "$whole" rosetta_spec
  result=$?
  [ "$result" -eq 0 ] && rm -f "$log"
  exit "$result"
fi

files=()
runner_args=()
for arg in "$@"; do
  if [[ $arg == *.cr ]]; then
    files+=("$arg")
  elif [ -d "$arg" ]; then
    files+=("$arg"/*_spec.cr)
  else
    runner_args+=("$arg")
  fi
done
((${#files[@]} == 0)) && files=(spec/*_spec.cr)

work=$(mktemp -d "${TMPDIR:-/tmp}/simd-rosetta-masks.XXXXXX")
echo "rosetta_spec: building ${#files[@]} spec file(s) once, for masks: $SIMD_ROSETTA_MASKS"
if ! "$root/tools/rosetta_x86.sh" crystal build --no-color "${files[@]}" -o "$work/specs"; then
  echo "rosetta_spec: build failed" >&2
  exit 2
fi

# Each mask gets its own compiler cache for the probe programs the specs
# build: every Crystal build removes all but the 10 most recently changed
# directories in its cache, so runs sharing one can remove a directory that
# another run's build is about to write its object into.
for m in $SIMD_ROSETTA_MASKS; do
  mask=$m
  [ "$m" = none ] && mask=
  (
    SIMD_DISABLE_FEATURES=$mask SIMD_ROSETTA_CACHE_DIR="$work/cache-$m" \
      "$root/tools/rosetta_x86.sh" "$work/specs" --no-color \
      "${runner_args[@]+"${runner_args[@]}"}" >"$work/$m.log" 2>&1
    echo $? >"$work/$m.status"
  ) &
done
wait

worst=0
for m in $SIMD_ROSETTA_MASKS; do
  mask=$m
  [ "$m" = none ] && mask=
  echo
  echo "== mask $m: $(grep -E '^[0-9]+ examples, ' "$work/$m.log" | tail -1)"
  check "$work/$m.log" "$(cat "$work/$m.status")" "$mask" "$whole" "rosetta_spec [$m]"
  result=$?
  ((result > worst)) && worst=$result
done
[ "$worst" -eq 0 ] && rm -rf "$work"
exit "$worst"
