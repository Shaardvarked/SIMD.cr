#!/usr/bin/env bash
# Runs specs as AArch64 Linux with SVE and SVE2 under QEMU, at one or more
# vector lengths, in a throwaway arm64 Docker container (docs/PLAN.md D12).
# The host needs no SVE: `qemu-aarch64 -cpu max` emulates it, and reports
# SVE/SVE2 through HWCAP, so SIMD::CPU detects them. Spec files and
# directories in the arguments are built (default: spec/); every other
# argument goes to the spec runner.
#
#   tools/sve_spec.sh
#   SIMD_SVE_VL="256 2048" tools/sve_spec.sh spec/explicit_tier_spec.cr -e "Math"
#   SIMD_DISABLE_FEATURES=sve2 tools/sve_spec.sh spec/utf8_spec.cr
#
# Environment:
#   SIMD_SVE_VL            vector lengths in bits, multiples of 128 up to 2048
#                          (default "128 256 512 2048"); SME's streaming
#                          vector length is the largest power of two at or
#                          below each
#   SIMD_SVE_RELEASE=1     build the specs with --release
#   SIMD_SVE_BASE_IMAGE    the Crystal image the runner image is built from
#                          (default crystallang/crystal:1.22.3)
#   SIMD_DISABLE_FEATURES  passed through to the specs
#   SIMD_SVE_SERIAL=1      run the lengths one at a time, streaming output
#                          (default: all at once, each length's output shown
#                          in order when all have finished)
#
# The runner image (`simd-sve-dev:<base tag>`, the base plus qemu-user) is
# built on first use. The Crystal cache lives in the `simd-sve-cache` volume,
# one directory per checkout: every checkout is mounted at /src, so runs from
# two worktrees at once would otherwise share cache entries.
# Exit status: 0 when every length passes, 1 otherwise, 2 on a setup error.
set -uo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
base=${SIMD_SVE_BASE_IMAGE:-crystallang/crystal:1.22.3}
image="simd-sve-dev:${base##*:}"
lengths=${SIMD_SVE_VL:-128 256 512 2048}

command -v docker >/dev/null || { echo "sve_spec: docker is required" >&2; exit 2; }
for vl in $lengths; do
  if ! [[ $vl =~ ^[0-9]+$ ]] || ((vl < 128 || vl > 2048 || vl % 128 != 0)); then
    echo "sve_spec: vector length $vl is not a multiple of 128 between 128 and 2048" >&2
    exit 2
  fi
done

files=()
runner_args=()
for arg in "$@"; do
  if [[ $arg == *.cr || -d $root/$arg ]]; then files+=("$arg"); else runner_args+=("$arg"); fi
done
if ((${#files[@]} == 0)); then files=(spec); fi

if ! docker image inspect "$image" >/dev/null 2>&1; then
  echo "sve_spec: building $image from $base (once)" >&2
  printf 'FROM %s\nRUN apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq qemu-user >/dev/null && rm -rf /var/lib/apt/lists/*\n' "$base" |
    docker build --platform linux/arm64 -q -t "$image" - >/dev/null || { echo "sve_spec: image build failed" >&2; exit 2; }
fi

build_flags=()
[[ ${SIMD_SVE_RELEASE:-} == 1 ]] && build_flags+=(--release)
cache_dir=/cache/$(printf '%s' "$root" | cksum | cut -d' ' -f1)

# Inside the container: build once, then run the binary under QEMU at each
# length. A directory argument expands to its *_spec.cr files.
docker run --rm --platform linux/arm64 \
  -v "$root:/src" -w /src -v simd-sve-cache:/cache -e CRYSTAL_CACHE_DIR="$cache_dir" \
  -e SIMD_SKIP_COMPILE_PROBES=1 -e SIMD_DISABLE_FEATURES="${SIMD_DISABLE_FEATURES:-}" \
  -e SVE_LENGTHS="$lengths" -e SVE_SERIAL="${SIMD_SVE_SERIAL:-}" "$image" bash -c '
    set -uo pipefail
    inputs=()
    # qemu-aarch64 -cpu options for a length in bits: SVE at it, SME at the
    # largest power of two at or below it.
    cpu() {
      local sme=16
      while ((sme * 2 <= $1 / 8)); do sme=$((sme * 2)); done
      echo "max,sve-default-vector-length=$(($1 / 8)),sme-default-vector-length=$sme"
    }
    for f in "$@"; do
      [[ $f == -- ]] && { shift; break; }
      if [[ -d $f ]]; then inputs+=("$f"/*_spec.cr); else inputs+=("$f"); fi
      shift
    done
    crystal build '"${build_flags[*]:-}"' --no-color "${inputs[@]}" -o /tmp/sve_specs || exit 2
    status=0
    if [[ $SVE_SERIAL == 1 ]]; then
      for vl in $SVE_LENGTHS; do
        echo "== SVE vector length $vl bits"
        qemu-aarch64 -cpu "$(cpu "$vl")" /tmp/sve_specs --no-color "$@" || status=1
      done
      exit $status
    fi
    # Each length gets its own compiler cache for the probe programs the
    # specs build: every Crystal build removes all but the 10 most recently
    # changed directories in its cache, so runs sharing one can remove a
    # directory that another run is about to write its object into.
    for vl in $SVE_LENGTHS; do
      ( CRYSTAL_CACHE_DIR=/tmp/cache-vl$vl qemu-aarch64 -cpu "$(cpu "$vl")" /tmp/sve_specs --no-color "$@" >/tmp/vl$vl.log 2>&1
        echo $? >/tmp/vl$vl.status ) &
    done
    wait
    for vl in $SVE_LENGTHS; do
      echo "== SVE vector length $vl bits"
      cat /tmp/vl$vl.log
      [[ $(cat /tmp/vl$vl.status) == 0 ]] || status=1
    done
    exit $status
  ' sve_spec "${files[@]}" -- "${runner_args[@]+"${runner_args[@]}"}"
