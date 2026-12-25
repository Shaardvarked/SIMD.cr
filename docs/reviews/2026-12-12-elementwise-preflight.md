# Elementwise baseline checks for the execution plan

**2026-12-12** · [Execution plan](../history/ELEMENTWISE-EXECUTION.md) ·
`6c19427e5876ed7c00a54367d3919d7b0e4eb896` ·
`src` tree `f7367ac585d1dd18fea575c76c3c04b2da09ab55`

## Win64 cross-compilation

Both compilers emitted a stack adjustment or pop followed by
`vzeroupper` and `retq` in every wide function inspected. Each matched
one unwind entry by symbol. These counts cover functions with at least
one matching return. The scan cannot establish whether Windows recovers
the caller at each instruction. [Step 1](../history/ELEMENTWISE-EXECUTION.md#1-establish-windows-unwind-correctness)
requires per-exit analysis and native Windows testing.

| Probe | Crystal 1.22.2 / LLVM 15.0.7 | Crystal 1.22.1 / LLVM 23.1.4 |
| --- | --- | --- |
| [Elementwise](../../tools/elementwise/code-generation.cr) | 149/149 AVX2, 66/66 AVX-512 | 149/149 AVX2, 66/66 AVX-512 |
| [Adjacent](../../tools/elementwise/adjacent.cr) | 14/14 AVX2, 3/3 AVX-512 | 14/14 AVX2, 3/3 AVX-512 |

On this ARM64 Mac, from the repo root, use the installed compilers and
LLVM 23.1.4 inspection tools. Keep the output stems free of dots to avoid
collisions when Crystal replaces a filename extension.

```sh
set -eu
export PATH="/opt/homebrew/bin:/opt/homebrew/opt/llvm/bin:$PATH"
unset SIMD_DISABLE_FEATURES SIMD_TRACE_DISPATCH CRYSTAL_PATH
out=$(mktemp -d)
for tag in llvm15 llvm23; do
  case "$tag" in
    llvm15) compiler="$HOME/.local/share/mise/installs/crystal/1.22.2/bin/crystal" ;;
    llvm23) compiler=/opt/homebrew/bin/crystal ;;
  esac
  "$compiler" --version
  for probe in adjacent codegen; do
    stem="$out/$tag-$probe"
    "$compiler" build "tools/elementwise/$probe.cr" --cross-compile \
      --target x86_64-pc-windows-msvc --single-module --release --no-debug \
      --emit asm,llvm-ir -o "$stem" > "$stem.log"
    llvm-objdump -dr --no-show-raw-insn "$stem.obj" > "$stem.dis"
    llvm-readobj --unwind "$stem.obj" > "$stem.unwind"
  done
done
python3 -I - "$out" <<'PY'
from collections import Counter
from pathlib import Path
import re, sys

def decode(s):
    return re.sub(r"\.([0-9A-F]{2})\.", lambda m: chr(int(m[1], 16)), s)

objects = sorted(Path(sys.argv[1]).glob("*.dis"))
assert len(objects) == 4
for path in objects:
    unwind = decode(path.with_suffix(".unwind").read_text())
    names = Counter(re.findall(r"StartAddress: (.+) \(0x", unwind))
    functions = re.findall(
        r"^[0-9a-f]+ <(\*SIMD::X86::(AVX2|AVX512)::[^\n]+)>:\n(.*?)(?=^[0-9a-f]+ <|\Z)",
        decode(path.read_text()), re.M | re.S)
    totals = Counter()
    for name, tier, body in functions:
        code = [" ".join(s.split()) for s in
                re.findall(r"^\s*[a-f0-9]+:\s+([^\n]+)", body, re.M)]
        found = any(re.match(r"popq |addq .*, %rsp$", code[i-2])
                    and code[i-1:i+1] == ["vzeroupper", "retq"]
                    for i in range(2, len(code)))
        totals[tier, names[name], found] += 1
    print(path.name, totals)
PY
```

Each output key gives the ISA, number of matching unwind entries and
whether the return pattern appeared. The counts above used only keys with
one entry and a match. Neither probe was linked or run on Windows.

## ARM64 specs

The default shell compiler uses LLVM 15. Use Homebrew Crystal for
[ARM64 builds](../../src/SIMD/core.cr). A first run produced macOS
deployment target warnings. The following clean-cache rerun passed with
65 examples, zero failures, zero errors and zero pending in each of
six configurations. The production ARM64 multiply path still uses Scalar.

```sh
set -eu
export PATH="/opt/homebrew/bin:/opt/homebrew/opt/llvm/bin:$PATH"
export MACOSX_DEPLOYMENT_TARGET=26.0
unset SIMD_DISABLE_FEATURES SIMD_TRACE_DISPATCH CRYSTAL_PATH
work=$(mktemp -d)
for mode in debug release; do
  export CRYSTAL_CACHE_DIR="$work/cache-$mode"
  set -- spec/elementwise-direct_spec.cr spec/explicit-tier_spec.cr
  if [ "$mode" = release ]; then set -- --release "$@"; fi
  crystal spec "$@"
  SIMD_DISABLE_FEATURES=neon crystal spec "$@"
  SIMD_DISABLE_FEATURES=all crystal spec "$@"
done
```

On Linux ARM64 use the native compiler and omit the macOS environment
settings. This baseline run covered Apple Silicon only.

## Tool checks

All 21 elementwise and five clobber tests passed. The checker inspected
509 assembly blocks. All 155 specs appeared once in the partitions.
The two Linux code generation targets each exposed 176 wrappers, with
150 inline NEON blocks on ARM64 and 222 pinned kernels on x86-64.

```sh
python3 -I -m unittest discover -s tools/elementwise
python3 -I tools/test-check-vzeroupper-clobbers.py
python3 -I tools/check-vzeroupper-clobbers.py
bash tools/verify-spec-inventory.sh
python3 -I tools/elementwise/check-code-generation.py --arch aarch64
python3 -I tools/elementwise/check-code-generation.py --arch x86_64
```

The existing reader also reproduced the archived equal-work, injection
and release target summaries. These ignored local fixtures cover the old
Float32 add case. Preserve a small format fixture in the new replay tests
so that a fresh checkout can test compatibility without this archive.

```sh
data=docs/reviews/.local-elementwise/current
python3 -I tools/elementwise/replay.py "$data/target-aa" "$data/target-inject" "$data/target-release"
```

No new timing comparisons, full verification suite or hosted jobs ran
during planning.
