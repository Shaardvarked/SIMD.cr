#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"
expected=$(mktemp)
covered=$(mktemp)
names=$(mktemp)
trap 'rm -f "$expected" "$covered" "$names"' EXIT
find spec -maxdepth 1 -type f -name '*_spec.cr' | LC_ALL=C sort > "$expected"
while read -r name path extra || [[ -n "${name:-}" ]]; do
  [[ -n "${name:-}" ]] || continue
  [[ "${name:0:1}" != "#" ]] || continue
  [[ -n "${path:-}" && -z "${extra:-}" ]] || { echo "invalid partition row: $name $path $extra" >&2; exit 1; }
  [[ -f "$path" ]] || { echo "missing partition file $path" >&2; exit 1; }
  printf '%s\n' "$name" >> "$names"
  printf '%s\n' "$path" >> "$covered"
done < "$root/tools/spec-partitions.txt"
if [[ -n "$(LC_ALL=C sort "$names" | uniq -d)" ]]; then
  echo "duplicate partition name in release partitions" >&2
  exit 1
fi
if [[ -n "$(LC_ALL=C sort "$covered" | uniq -d)" ]]; then
  echo "duplicate spec entry in release partitions" >&2
  exit 1
fi
LC_ALL=C sort -o "$covered" "$covered"
if ! diff -u "$expected" "$covered"; then
  echo "release partitions do not exactly cover the current spec inventory" >&2
  exit 1
fi
printf '[partitions] all %s spec files covered exactly once\n' "$(wc -l < "$covered")"
