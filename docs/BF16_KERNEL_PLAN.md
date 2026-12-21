# BF16 binary kernels — design and implementation plan

**Implemented locally · 2026-12-21 · Baseline `a5beb5c`**

Four backend loops and one private operation table now generate the 16
BFloat16 `add`, `sub`, `mul` and `div` methods. The five source files have
**715 fewer lines** after accounting for the comment on require order.
All [six release probe objects](#local-results) matched the baseline byte for byte.
The [FP16 kernels](#fp16-follow-up) and [public dispatchers](#public-binary-dispatch)
now share the same operation table.

## Why this family

[SVE2 byte search](../src/simd/backends/arm/sve/byte_search.cr) in `71eeba2`
prompted a review of [duplicated kernels](TECH_DEBT.md#2-handwritten-assembly-across-isa-tiers).
BF16 was a good first case because the four methods **within each tier**
are identical after substituting the operation name, arithmetic instruction
and scalar operator.

The eight AVX methods share five `finish_win64_avx` sites, down from 20.
This removes 15 of the 328 source sites added by the Win64 sweep.
The [whole-object scanner](../tools/check_win64_epilogues.py) still checks
exit placement across all emitted code. Templates only reduce the number
of places a maintainer has to edit.

| Backend source | Method suffix | Elements per block | Four bodies, lines | One body, lines |
| --- | --- | ---: | ---: | ---: |
| [AVX2](../src/simd/backends/x86/avx2/half_float.cr) | `avx2` | 8 | 244 | 61 |
| [SSE2](../src/simd/backends/x86/sse2/half_float.cr) | `sse2` | 4 | 272 | 68 |
| [AVX-512 BF16](../src/simd/backends/x86/avx512/half_float.cr) | `avx512bf16` | 16 | 172 | 43 |
| [NEON](../src/simd/backends/arm/neon/half_float.cr) | `neon` | 8 | 256 | 64 |
| **Total** | | | **944** | **236** |

Counts run from `def` through its closing `end`. All 16 method names remain
available on their respective architectures.

## Design

### Give the operation list one owner

In [`src/simd/half_float.cr`](../src/simd/half_float.cr), place this declaration
immediately after `require "./core"` and before the architecture-specific
requires. All four files reopen this module. Keep the existing require order.

```crystal
# :nodoc:
module SIMD::HalfFloatDetail
  # The FP16 and BF16 backends expand this table when required.
  private BINARY_OPS = {add: "+", sub: "-", mul: "*", div: "/"}
end
```

Each key supplies the method name and the instruction stem. Its value
supplies the infix operator in the scalar remainder. Keep the table literal
and internal. There is no runtime lookup, generated source file or extra
build step. A separate table in each file would repeat the same four
name/operator pairs. The [numeric kernels](../src/simd/backends/x86/avx2/numeric.cr)
already use Crystal expansion for related operations.

### Keep one loop in each backend

Replace the four consecutive definitions in place. Wrap the current `add`
definition, including its annotation, in `{% for op, token in BINARY_OPS %}`
and `{% end %}`. Make only the substitutions below, then remove the three
duplicate definitions. **No operation-specific branches or handwritten
overrides.** The SSE2 feature guard applies uniformly to all four operations.

| Site | Expansion inside the loop |
| --- | --- |
| Method name | `bf16_{{op.id}}_avx2`, with the file's own suffix |
| SSE2 instruction | `{{op.id}}ps` |
| AVX2 and AVX-512 instruction | `v{{op.id}}ps` |
| NEON instructions | `f{{op.id}}` in **both** halves of the block |
| Narrower kernel call | `bf16_{{op.id}}_sse2` or `bf16_{{op.id}}_avx2` |
| Scalar remainder | Replace only the infix `+` between the two `to_f32_scalar` calls with `{{token.id}}` |

For example, the AVX2 division expansion must contain `vdivps %ymm1, %ymm0, %ymm0`,
call `bf16_div_sse2` on a remainder of four or more, and evaluate `a / b` in
the scalar loop. Preserve operand order for subtraction and division.

### Contracts the templates must preserve

- **Public behavior.** Leave `SIMD::BF16` validation, dispatch, trace names and
  scalar reference implementations untouched. Allow exact in-place aliases.
  Reject partial overlap and read-only destinations. Validate before returning
  on empty input. `Auto` requires one full block. Explicit requests select the
  best supported kernel at or below the requested tier even for shorter
  nonempty inputs. AVX-512 arithmetic here still requires `CPU.avx512_bf16?`.
- **Arithmetic.** Widen by shifting the BF16 bits into Float32, perform the
  original operation, then narrow once. Preserve signed zero, flushing of
  subnormal results, round-to-nearest-even and quiet NaNs. Retain
  `vcvtneps2bf16` on AVX-512 and the existing software conversions elsewhere.
  The [spec oracle](../spec/bf16_arith_spec.cr) compares non-NaNs exactly and
  checks NaN quietness. Keep its expectations independent of the table.
- **Tails.** SSE2 and NEON use scalar tails. AVX2 delegates 4–7 elements to
  SSE2. AVX-512 delegates 8–15 to AVX2 and 4–7 to SSE2. Smaller remainders
  stay scalar. For 31 elements starting on AVX-512, the work splits into
  16 + 8 + 4 + 3. Every handoff advances all three pointers by the elements
  already processed and passes the remaining length.
- **Code generation.** Preserve signatures, target features, labels,
  constraints, clobbers, constants, loads, stores and arithmetic order. Keep
  the [LLVM 15 Win64 SSE2 guard](../src/simd/backends/x86/half_float.cr)
  in its shared file. Inside the SSE2 loop retain the conditional
  `@[TargetFeature("-avx")]` on each definition. Keep `vzeroupper` at the
  end of the AVX assembly. Keep [`finish_win64_avx`](../src/simd/core.cr)
  before each narrower transfer and after the scalar loop. Baseline NEON
  must still work without the optional ARM BF16 extension.

FMA has a third input and separate rounding semantics. Leave it, FP16,
reductions, the public wrappers, the `.crfrag` compiler and byte search
outside this change. Keeping the loops separate lets a reviewer see the
instructions, clobbers and tail calls for one tier together.

## Implementation and acceptance

1. **Prepare one candidate.** Record the starting commit. Keep the same
   baseline for all comparisons. Use the full prototype (`case.diff`) as a
   reference. Add the commented table and convert all four backend files
   together. Review subtraction and division operand order, both NEON
   halves, the SSE2 annotation and each AVX handoff.
2. **Verify once.** Run the [object comparison](#compare-the-complete-consumer-object)
   and [behavior and integration checks](#behavior-and-integration) below.
   Confirm the four operations are present for every supported tier. Require
   smaller authored source, equal objects and green default-target checks.
3. **Record the outcome with the implementation.** Recount the actual tree
   for [TECH_DEBT.md](TECH_DEBT.md), mark this family in [TRIAGE.md](TRIAGE.md)
   and add an [Unreleased entry](../CHANGELOG.md#unreleased). Leave the
   wider debt open. Report which architectures and CPU features ran natively.

**Stop** if a tier needs operation-specific branches, a check would need
weakening or objects differ unexpectedly. Check versions, flags and paths,
then inspect the first difference with `llvm-objdump -dr` and the Win64
records with `llvm-readobj --unwind`. Retain the handwritten implementation
if equality cannot be restored. Rerun affected checks after corrections.
Identical code needs no timing study. End the refactor when the checks pass.

## Verification

### Compare the complete consumer object

Run this Bash block from the candidate repository root with Crystal
(LLVM 16 or newer), Python 3 and LLVM tools. Override `BASE` if the starting
revision changed. For a versioned or keg-only LLVM installation, export
`LLVM_OBJDUMP` with the executable's absolute path. Export `CRYSTAL_LLVM15`
with the absolute path of a second Crystal compiler built with LLVM 15 for
the SSE2 guard. Without it, two of the six comparisons remain outstanding.

Require byte equality for each pair. The runtime selectors keep all four
calls reachable. On both Win64 compilers, require zero epilogue violations
at the [default CPU target](../README.md#verification). Use
`--mcpu=x86-64-v3` for comparison only. Its existing failures are documented
[below](#feasibility-check-at-a5beb5c).

```bash
set -euo pipefail
base=${BASE:-a5beb5ca1b011acbdce985076d198ccf55df5e1c}
dump=${LLVM_OBJDUMP:-llvm-objdump}
work=$(mktemp -d)
echo "Comparison files in $work"
mkdir "$work/before" "$work/after"
git archive "$base" src | tar -xf - -C "$work/before"
cp -R src "$work/after/"
cat > "$work/probe.cr" <<'CR'
require "./src/simd/half_float"

fun probe_bf16(dst : UInt16*, a : UInt16*, b : UInt16*, n : Int32, backend : SIMD::Backend, op : Int32) : Nil
  d = Slice.new(dst, n)
  x = Slice.new(a, n)
  y = Slice.new(b, n)
  case op
  when 0 then SIMD::BF16.add(d, x, y, backend: backend)
  when 1 then SIMD::BF16.sub(d, x, y, backend: backend)
  when 2 then SIMD::BF16.mul(d, x, y, backend: backend)
  when 3 then SIMD::BF16.div(d, x, y, backend: backend)
  end
end
CR

compare_target() {
  local compiler=$1 stem=$2 target=$3 ext=$4 side
  shift 4
  for side in before after; do
    cp "$work/probe.cr" "$work/$side/probe.cr"
    (
      cd "$work/$side"
      CRYSTAL_CACHE_DIR="$work/cache-$side-$stem" "$compiler" build \
        --single-module --release --no-debug --cross-compile --target="$target" \
        --error-trace --warnings all --error-on-warnings "$@" probe.cr -o "$stem"
    )
    test -s "$work/$side/$stem.$ext"
  done
  cmp "$work/before/$stem.$ext" "$work/after/$stem.$ext"
  "$dump" -dr "$work/after/$stem.$ext" > "$work/$stem.dis"
  echo "$stem objects match"
}

compare_win64() {
  local compiler=$1 label=$2 target=x86_64-pc-windows-msvc
  compare_target "$compiler" "$label-win" "$target" obj
  python3 -I tools/check_win64_epilogues.py --objdump "$dump" "$work/after/$label-win.obj"
  compare_target "$compiler" "$label-win-v3" "$target" obj --mcpu=x86-64-v3
}

crystal --version
compare_win64 crystal primary
compare_target crystal linux-x64 x86_64-unknown-linux-gnu o
compare_target crystal linux-arm64 aarch64-unknown-linux-gnu o
if [[ -n ${CRYSTAL_LLVM15:-} ]]; then
  "$CRYSTAL_LLVM15" --version
  compare_win64 "$CRYSTAL_LLVM15" llvm15
else
  echo "LLVM 15 comparisons outstanding" >&2
fi

for feature in +bf16 -bf16; do
  "$dump" -d --mattr="$feature" "$work/after/linux-arm64.o" > "$work/arm-$feature.dis"
done
cmp "$work/arm-+bf16.dis" "$work/arm--bf16.dis"
```

Inspect the disassembly for all four operations on XMM, YMM and ZMM and
both halves of each NEON block. Follow inlined copies into `probe_bf16`
and the traced callers. LLVM 23 can eliminate standalone SSE2 and NEON
symbols. For AArch64, check that the decoder honors `-bf16` and that
the binary paths contain no optional BF16 or undecoded instructions.
The [`arm_bf16` mask](../src/simd/runtime/cpu.cr) changes the library's
feature flags. These operations select baseline NEON independently of that
flag. Masking it cannot establish the minimum instruction set.

### Behavior and integration

The [arithmetic spec](../spec/bf16_arith_spec.cr) covers lengths 0–135 and
257, special values, aliasing, validation and guard pages at both ends.
The [tier spec](../spec/explicit_tier_spec.cr) independently checks selection.
Record actual AVX512BF16 availability. Use these focused commands for
isolated testing or diagnosis. Reuse results from the full suite where
it already covers them.

```bash
crystal tool format --check src spec tools examples
crystal spec --warnings all --error-on-warnings spec/bf16_arith_spec.cr spec/explicit_tier_spec.cr
crystal spec --release --warnings all --error-on-warnings spec/bf16_arith_spec.cr spec/explicit_tier_spec.cr
crystal run tools/x86_backend_layout.cr -- --lint
python3 -I tools/check_vzeroupper_clobbers.py
```

The [clobber checker](../tools/check_vzeroupper_clobbers.py) reads literal
assembly before expansion. It can miss a conditional omission of
`vzeroupper` for division alone. The [layout lint](../tools/x86_backend_layout.cr)
checks duplicate method signatures on explicit definitions and can miss
a handwritten method shadowing a generated one. Both changes passed these
checks and the epilogue scan in isolated tests. Both changed the Win64
consumer object. This is why the plan keeps `cmp` and prohibits per-operation
branches and duplicate definitions.

For integration run `bash tools/verify.sh`, which includes the scanner's
unit tests. Run `python3 -I tools/check_win64_epilogues.py` separately to scan
the cross-compiled spec suite. It honors `LLVM_OBJDUMP` or `--objdump PATH`.
Use the [CI matrix](../.github/workflows/ci.yml) for Crystal 1.20.0 and
platform coverage. Distinguish hardware execution from emulation and
cross-compilation. The routine Windows unwind job checks the elementwise
and adjacent probes. It gives no direct BF16 caller-recovery result.

### Local results

Expanding the four templates reproduced all 16 original bodies apart from
indentation. Crystal's documentation listed the same 922 names and signatures.

| Check | Result |
| --- | --- |
| macOS Arm64, Crystal 1.22.3 | `tools/verify.sh` passed 1,215 debug and 1,164 optimized examples on NEON hardware. |
| Linux Arm64 VM | Both guard runs passed. 55 release examples passed here and on a QEMU Cortex-A72 without BF16. |
| macOS x86-64, Rosetta | 56 examples passed in release and in debug with masks `none`, `avx2` and `all`. |
| Linux x86-64, emulated, Crystal 1.20.0 | 56 examples passed in debug and release. The Arm64 demo type-checked. |
| LLVM 23 release probes | Identical on Win64 default and `v3`, Linux x86-64 and Linux Arm64. |
| LLVM 15 release probes | Identical on Win64 default and `v3`. |
| Win64 default target | Zero violations in both probes and all 15,867 teardowns in the LLVM 23 build of 155 spec files. |

The two Win64 `v3` probes retained 38 findings each, including the four
traced callers. Follow the [default-target guidance](../README.md#verification).
Native x86-64, AVX-512 BF16 execution and Windows caller recovery remain
untested for this change. The local evidence archive is
`SIMD.cr-archive/2026-12-21-bf16-implementation.tar.gz` beside the checkout.

## Feasibility check at `a5beb5c`

The isolated AVX2 pilot removed 182 lines net. The complete prototype
removed 721 backend lines and added five lines in the shared entrypoint,
for a net reduction of **716**. The following counts describe the exact
prototype before the explanatory comment in this design.

| Source measure | Baseline | Full prototype |
| --- | ---: | ---: |
| Backend Crystal files | 97 | 97 |
| Backend lines | 42,104 | 41,383 |
| Literal backend `asm(` sites | 680 | 668 |
| Literal x86 assembly blocks checked for clobbers | 509 | 500 |

The original experiment used Crystal 1.22.3. Both the AVX2 pilot and
the full prototype matched the baseline byte for byte on all four default
builds (eight comparisons). LLVM 23.1.7 covered Win64, Linux x86-64 and
Linux AArch64. LLVM 15.0.7 covered Win64. Both stages passed the default
Win64 scans. On macOS Arm64 the full prototype passed 55 focused examples
in debug and release. The prototype did not cover native x86 execution or
the full suite.

The original archive is `2026-12-21-bf16-plan.tar.gz` in the sibling
`SIMD.cr-archive/` directory. It contains `pilot.diff`, `case.diff`, the
four objects and the original scripts and logs. The AArch64 `add: 4` in
`comparison.json` counts two `fadd v2.4s, v2.4s, v3.4s` instructions in
each of two inlined copies. The archive predates the extra `v3` comparisons.

Archive SHA-256
`e1007c17c558896856c09193dd3335bc97e4f005fcf39df6ac049cb9192344fc`

The revised recipe matched all **six** baseline and full-prototype pairs.
Separate diagnostic scans found 38 existing Win64 `v3` violations on each
compiler, unchanged in the prototype. Removing the conditional SSE2
annotation in a test copy changed the default LLVM 15 object even though
its scan stayed clean. On LLVM 15 `v3` the same removal added eight BF16
violations, one in each SSE2 and AVX2 binary operation. The known
whole-program `v3` issue remains outside this change.

## FP16 follow-up

The FP16 change starts at `9b07f0e`. The private table is now called
`BINARY_OPS` because both formats use it. Three loops generate 15 methods
from four bodies, removing 407 more lines. The SSE2 file only changes
the table name in its BF16 loop.

| Backend | Generated methods | Arithmetic |
| --- | --- | --- |
| [AVX2 and F16C](../src/simd/backends/x86/avx2/half_float.cr) | 8 | All four operations on 8 or 4 Float32 lanes |
| [NEON](../src/simd/backends/arm/neon/half_float.cr) | 4 | All four operations on two groups of 4 Float32 lanes |
| [AVX-512 FP16](../src/simd/backends/x86/avx512/half_float.cr) | 3 | Add, subtract and multiply on 32 FP16 lanes |

The AVX2 loop keeps the two F16C widths together. An 8-lane kernel hands
4–7 remaining elements to its 4-lane counterpart when F16C is available.
The AVX-512 loop lists its three keys explicitly and looks up their scalar
operators in the table. The handwritten `fp16_div_avx512fp16` still uses
a reciprocal estimate and FMA correction, falling back to `vdivph` for
special inputs. Expanding the templates reproduced all 15 original methods
apart from indentation. The division method was byte-for-byte unchanged.

All six FP16 release objects matched `9b07f0e`. The six BF16 builds also
matched the previous archive. Both default Win64 FP16 probes passed.
The identical FP16 `v3` builds retained 36 findings on LLVM 23 and 32 on
LLVM 15. No finding was in a converted kernel.

The full Arm64 macOS suite passed again. The FP16, BF16 and explicit-tier
specs passed on Linux Arm64, an emulated Cortex-A72, Rosetta with and
without F16C, and emulated Linux x86-64 on Crystal 1.20.0. Native x86-64,
AVX-512 FP16 execution and Windows caller recovery remain untested.
The sibling archive `SIMD.cr-archive/2026-12-21-fp16-implementation.tar.gz`
contains the FP16 probe, comparisons, dispatch traces and test logs.

## Public binary dispatch

At `3fc49b6`, each format repeated the same 53 lines for each of four
operations. [`HalfFloatDetail.define_binary_dispatch`](../src/simd/half_float.cr)
now generates each public method, its out-of-line trace helper and its
tier selector. The file shrank from 1,398 to 1,046 lines.

The macro reads only the keys of the private `BINARY_OPS` table. Each
format still owns its validation and handwritten scalar loops. Validation
precedes the empty return, and only valid, nonempty calls can emit an event.
The two x86 branches keep their different feature checks and block sizes.
At four elements, `Auto` can select F16C for FP16 and SSE2 for BF16.
On Arm64, both formats select NEON from eight elements. Explicit requests
retain their tier cap.

All 12 FP16 and BF16 release objects matched the previous builds. The
eight documented methods changed only in source location. A comparison
with `3fc49b6` matched 3,048 records across native Arm64 and Rosetta,
including 168 empty calls and 192 validation failures. The full default
Win64 scan passed.

An extra i386 cross-compile emitted identical objects but failed on both
revisions under `--error-on-warnings` due to two deprecations in Crystal
1.22.3's `libunwind.cr`. A second baseline build crashed in LLVM 23's
register allocator. The cause of that crash remains unknown.

The sibling archive `SIMD.cr-archive/2026-12-21-half-dispatch.tar.gz`
contains the comparison commands, dispatch records and test logs.

## Boundary for later work

Keep scalar references and test expectations independent of the table.
FMA, conversions and reductions have distinct arguments or feature checks.
Consider complex arithmetic or reductions only where signs, unrolling and
reduction order already match.
