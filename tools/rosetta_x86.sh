#!/usr/bin/env bash
# Runs a command on an Apple-silicon Mac with `crystal` replaced by the same
# compiler running as x86-64 under Rosetta 2, so x86-64 code (SSE2 to AVX2)
# builds and runs on the host. Scripts that call `crystal`, such as
# tools/verify_consumer.sh or the guard runners, work unchanged:
#
#   tools/rosetta_x86.sh crystal spec spec/track3_utf8_spec.cr
#   tools/rosetta_x86.sh bash tools/verify_consumer.sh
#
# Rosetta is development evidence, not the authority: it has no AVX-512, GFNI,
# VPCLMULQDQ or AVX-VNNI, and at least one known translation defect
# (tools/rosetta_known.txt). Native x86-64 (CI, tools/remote_check.mjs) decides.
# See docs/ARCHITECTURE.md, "Verification".
#
# Environment:
#   SIMD_ROSETTA_CRYSTAL     the compiler to run (default: `crystal` on PATH,
#                            resolved through mise when mise manages it)
#   SIMD_ROSETTA_CACHE_DIR   CRYSTAL_CACHE_DIR for x86-64 builds (default:
#                            $TMPDIR/simd-rosetta-cache, kept apart from the
#                            native cache)
set -euo pipefail

if [ "$#" -eq 0 ]; then
  echo "usage: tools/rosetta_x86.sh COMMAND [ARG...]" >&2
  exit 2
fi
if [ "$(uname -s)" != Darwin ] || [ "$(uname -m)" != arm64 ]; then
  echo "rosetta_x86.sh: needs an Apple-silicon Mac (this is $(uname -s) $(uname -m))" >&2
  exit 2
fi
if ! arch -x86_64 /usr/bin/true 2>/dev/null; then
  echo "rosetta_x86.sh: Rosetta 2 is not installed (softwareupdate --install-rosetta)" >&2
  exit 2
fi

real=${SIMD_ROSETTA_CRYSTAL:-}
if [ -z "$real" ]; then
  if command -v mise >/dev/null 2>&1 && mise which crystal >/dev/null 2>&1; then
    real=$(mise which crystal)
  else
    real=$(command -v crystal || true)
  fi
fi
if [ -z "$real" ] || [ ! -x "$real" ]; then
  echo "rosetta_x86.sh: no crystal compiler found (set SIMD_ROSETTA_CRYSTAL)" >&2
  exit 2
fi

shim=$(mktemp -d "${TMPDIR:-/tmp}/simd-rosetta-shim.XXXXXX")
trap 'rm -rf "$shim"' EXIT
cat >"$shim/crystal" <<EOF
#!/usr/bin/env bash
exec arch -x86_64 "$real" "\$@"
EOF
chmod +x "$shim/crystal"

# Without CC, cc links for arm64 and every build fails; a --link-flags
# setting would miss the specs that spawn their own `crystal build`.
export CC="cc -arch x86_64"
# Without it, Rosetta's CPUID stops at SSE4.2 and reports no AVX or AVX2.
export ROSETTA_ADVERTISE_AVX=1
export CRYSTAL_CACHE_DIR=${SIMD_ROSETTA_CACHE_DIR:-${TMPDIR:-/tmp}/simd-rosetta-cache}
export PATH="$shim:$PATH"

status=0
"$@" || status=$?
exit "$status"
