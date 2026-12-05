#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"

printf '\n[verify] compiler\n'
crystal --version
printf '\n[verify] dependencies + formatting\n'
shards check
crystal tool format --check
if [ -f "$root/tools/verify_spec_inventory.sh" ]; then
  bash "$root/tools/verify_spec_inventory.sh"
fi
if command -v node >/dev/null 2>&1; then
  node "$root/tools/kernel_compiler_fragments.mjs" --check
elif [ "${SIMD_ALLOW_SKIP_NODE:-0}" = "1" ]; then
  printf 'WARNING: node not found; skipping kernel_compiler_fragments.mjs --check (SIMD_ALLOW_SKIP_NODE=1)\n' >&2
else
  printf 'ERROR: node not found in PATH; set SIMD_ALLOW_SKIP_NODE=1 to explicitly skip kernel_compiler_fragments.mjs --check\n' >&2
  exit 1
fi
printf '\n[verify] debug specs\n'
crystal spec --warnings all --error-on-warnings --error-trace
printf '\n[verify] optimized specs\n'
crystal spec --release --warnings all --error-on-warnings --error-trace
printf '\n[verify] real consumer execution\n'
crystal run --release --warnings all --error-on-warnings examples/smoke.cr -- 1031
printf '\n[verify] independent path consumer\n'
"$root/tools/verify_consumer.sh"
printf '\n[verify] PASS\n'
