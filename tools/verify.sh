#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"

printf '\n[verify] compiler\n'
crystal --version
printf '\n[verify] dependencies + formatting\n'
shards check
# Historical review fixtures are preserved as they were measured.
crystal tool format --check src spec tools examples
printf '\n[verify] elementwise tools and compiler output\n'
python3 -I tools/test-check-vzeroupper-clobbers.py
python3 -I tools/test-check-Win64-epilogues.py
python3 -I tools/check-vzeroupper-clobbers.py
python3 -I -m unittest discover -s tools/elementwise
python3 -I tools/elementwise/check-code-generation.py
python3 -I tools/elementwise/check-adjacent.py
# These two compile for Linux without linking, so an Arm Mac can check x86-64 too.
if [ "$(uname -m)" = arm64 ]; then
  python3 -I tools/elementwise/check-code-generation.py --arch x86_64
  python3 -I tools/elementwise/check-adjacent.py --arch x86_64
  # LLVM rejects some assembly only for Windows on Arm, such as an alignment.
  windows=$(mktemp -d)
  crystal build --cross-compile --target aarch64-pc-windows-msvc examples/smoke.cr -o "$windows/smoke" >/dev/null
  rm -rf "$windows"
  # Windows on x64 has rules of its own, and optimizing hides some errors: a method that is
  # always inlined is then never compiled by itself.
  objdump=${LLVM_OBJDUMP:-$(command -v llvm-objdump || echo "$(brew --prefix llvm)/bin/llvm-objdump")}
  python3 -I tools/check-Win64-epilogues.py --debug --objdump "$objdump"
fi
if [ -f "$root/tools/verify-spec-inventory.sh" ]; then
  bash "$root/tools/verify-spec-inventory.sh"
fi
crystal run "$root/tools/x86-backend-layout.cr" -- --lint
if command -v node >/dev/null 2>&1; then
  node "$root/tools/kernel-compiler-fragments.mjs" --check
elif [ "${SIMD_ALLOW_SKIP_NODE:-0}" = "1" ]; then
  printf 'WARNING: node not found; skipping kernel-compiler-fragments.mjs --check (SIMD_ALLOW_SKIP_NODE=1)\n' >&2
else
  printf 'ERROR: node not found in PATH; set SIMD_ALLOW_SKIP_NODE=1 to explicitly skip kernel-compiler-fragments.mjs --check\n' >&2
  exit 1
fi
printf '\n[verify] debug and optimized specs (in parallel)\n'
# Two `crystal spec` runs sharing a cache directory would write the same
# temporary binary, so the optimized run gets its own cache root. It sits
# beside the default root, not inside it: every compile prunes its root to the
# most recently used entries, and the debug run's compile probes start enough
# nested compiles to prune a subdirectory away mid-build.
cache=$(crystal env CRYSTAL_CACHE_DIR)
logs=$(mktemp -d)
trap 'rm -rf "$logs"' EXIT
crystal spec --warnings all --error-on-warnings --error-trace >"$logs/debug.log" 2>&1 &
debug_pid=$!
# The compile probes assert compiler diagnostics from nested builds whose
# flags they set themselves, so the parent's build mode cannot change them;
# the debug run already runs them.
CRYSTAL_CACHE_DIR="${cache%/}-verify-release" SIMD_SKIP_COMPILE_PROBES=1 \
  crystal spec --release --warnings all --error-on-warnings --error-trace >"$logs/release.log" 2>&1 &
release_pid=$!
debug_status=0
release_status=0
wait "$debug_pid" || debug_status=$?
wait "$release_pid" || release_status=$?
printf '\n[verify] debug specs\n'
cat "$logs/debug.log"
printf '\n[verify] optimized specs (compile probes skipped)\n'
cat "$logs/release.log"
if [ "$debug_status" -ne 0 ] || [ "$release_status" -ne 0 ]; then
  printf '\n[verify] FAIL: debug specs exited %s, optimized specs exited %s\n' "$debug_status" "$release_status" >&2
  exit 1
fi
printf '\n[verify] real consumer execution\n'
crystal run --release --warnings all --error-on-warnings examples/smoke.cr -- 1031
printf '\n[verify] independent path consumer\n'
"$root/tools/verify-consumer.sh"
printf '\n[verify] PASS\n'
