#!/usr/bin/env bash
# Runs specs as AArch64 Linux with SVE and SVE2 under QEMU, at one or more
# vector lengths, in a throwaway arm64 Docker container (docs/PLAN.md D12).
# The host needs no SVE: `qemu-aarch64 -cpu max` emulates it, and reports
# SVE/SVE2 through HWCAP, so SIMD::CPU detects them. Spec files and
# directories in the arguments are built (default: spec/); every other
# argument goes to the spec runner.
#
#   tools/SVE-spec.sh
#   SIMD_SVE_VL="256 2048" tools/SVE-spec.sh spec/explicit-tier_spec.cr -e "Mathematics"
#   SIMD_SVE_VL=128 SIMD_SME_VL=512 tools/SVE-spec.sh spec/linear-algebra_spec.cr
#   SIMD_DISABLE_FEATURES=sve2 tools/SVE-spec.sh spec/UTF-8_spec.cr
#
# Environment:
#   SIMD_SVE_VL            space-separated SVE lengths in bits (128, 256, 512,
#                          1024 or 2048, default "128 256 512 2048")
#   SIMD_SME_VL            one streaming length in bits for all runs, same
#                          choices as SVE (default matches each SVE length)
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
streaming=${SIMD_SME_VL:-}

check_length() {
  case "$2" in
    128|256|512|1024|2048) ;;
    *) echo "SVE-spec: $1 must be 128, 256, 512, 1024 or 2048 bits (got '$2')" >&2; exit 2 ;;
  esac
}

[[ -z $streaming ]] || check_length SIMD_SME_VL "$streaming"
requested=${SIMD_SVE_VL:-128 256 512 2048}
read -r -a lengths <<< "${requested//$'\n'/ }"
[[ -n ${lengths[0]:-} ]] || { echo "SVE-spec: specify at least one SVE length" >&2; exit 2; }
seen=" "
for vl in "${lengths[@]}"; do
  check_length SIMD_SVE_VL "$vl"
  if [[ $seen == *" $vl "* ]]; then
    echo "SVE-spec: duplicate SVE length $vl would share an output path" >&2
    exit 2
  fi
  seen+="$vl "
done
command -v docker >/dev/null || { echo "SVE-spec: docker is required" >&2; exit 2; }

files=()
runner_args=()
for arg in "$@"; do
  if [[ $arg == *.cr || -d $root/$arg ]]; then files+=("$arg"); else runner_args+=("$arg"); fi
done
if ((${#files[@]} == 0)); then files=(spec); fi

if ! docker image inspect "$image" >/dev/null 2>&1; then
  echo "SVE-spec: building $image from $base (once)" >&2
  printf 'FROM %s\nRUN apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq qemu-user >/dev/null && rm -rf /var/lib/apt/lists/*\n' "$base" |
    docker build --platform linux/arm64 -q -t "$image" - >/dev/null || { echo "SVE-spec: image build failed" >&2; exit 2; }
fi

build_flags=()
[[ ${SIMD_SVE_RELEASE:-} == 1 ]] && build_flags+=(--release)
cache_dir=/cache/$(printf '%s' "$root" | cksum | cut -d' ' -f1)

# Inside the container: build once, then run the binary under QEMU at each
# length. A directory argument expands to its *_spec.cr files.
docker run --rm --platform linux/arm64 \
  -v "$root:/src" -w /src -v simd-sve-cache:/cache -e CRYSTAL_CACHE_DIR="$cache_dir" \
  -e SIMD_SKIP_COMPILE_PROBES=1 -e SIMD_DISABLE_FEATURES="${SIMD_DISABLE_FEATURES:-}" \
  -e SVE_LENGTHS="${lengths[*]}" -e SME_LENGTH="$streaming" -e SVE_SERIAL="${SIMD_SVE_SERIAL:-}" "$image" bash -c '
    set -uo pipefail
    inputs=(tools/check-SVE-lengths.cr)
    run_specs() {
      local sve=$1 sme=${SME_LENGTH:-$1}
      shift
      # QEMU takes bytes. The in-process check uses the requested bits.
      SIMD_EXPECT_SVE_BITS=$sve SIMD_EXPECT_SME_BITS=$sme \
        qemu-aarch64 -cpu "max,sve-default-vector-length=$((sve / 8)),sme-default-vector-length=$((sme / 8))" \
          /tmp/SVE-specs --no-color "$@"
    }
    for f in "$@"; do
      [[ $f == -- ]] && { shift; break; }
      if [[ -d $f ]]; then inputs+=("$f"/*_spec.cr); else inputs+=("$f"); fi
      shift
    done
    crystal build '"${build_flags[*]:-}"' --no-color "${inputs[@]}" -o /tmp/SVE-specs || exit 2
    status=0
    if [[ $SVE_SERIAL == 1 ]]; then
      for vl in $SVE_LENGTHS; do
        run_specs "$vl" "$@" || status=1
      done
      exit $status
    fi
    # Each length gets its own compiler cache for the probe programs the
    # specs build: every Crystal build removes all but the 10 most recently
    # changed directories in its cache, so runs sharing one can remove a
    # directory that another run is about to write its object into.
    for vl in $SVE_LENGTHS; do
      ( CRYSTAL_CACHE_DIR=/tmp/cache-vl$vl run_specs "$vl" "$@" >/tmp/vl$vl.log 2>&1
        echo $? >/tmp/vl$vl.status ) &
    done
    wait
    for vl in $SVE_LENGTHS; do
      cat /tmp/vl$vl.log
      [[ $(cat /tmp/vl$vl.status) == 0 ]] || status=1
    done
    exit $status
  ' SVE-spec "${files[@]}" -- "${runner_args[@]+"${runner_args[@]}"}"
