#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"
bash "$root/tools/verify_spec_inventory.sh"
matched=0
while read -r name path extra || [[ -n "${name:-}" ]]; do
  [[ -n "${name:-}" && "${name:0:1}" != "#" ]] || continue
  if [[ $# -gt 0 && "$name" != "$1" ]]; then
    continue
  fi
  matched=$((matched + 1))
  printf '[release partition] %s (%s)\n' "$name" "$path"
  crystal spec --release --error-trace "$path"
done < "$root/tools/spec-partitions.txt"
if [[ "$matched" -eq 0 ]]; then
  echo "unknown release partition: ${1:-<all>}" >&2
  exit 2
fi
