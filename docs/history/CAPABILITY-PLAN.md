# SIMD capability design and implementation plan

> **Archived on 24 December 2026. This page is a record, not current advice.** Open designs are in [CAPABILITY-PLAN.md](../CAPABILITY-PLAN.md).

For implementation or review, use the selected ID’s design and acceptance
checks. [API.md](../API.md) and [OPERATIONS.md](../OPERATIONS.md) define current
contracts. See the [handoff](TRIAGE.md#work-queue) for open platform checks.

Local `b12569e` includes the [matrix fixes](#correctness-fixes),
[06 · Half storage](#numeric-graphs-and-layout), [08 · Arm FP16 FMA](#arm-half-precision)
and [12 · Reverse comparison](#byte-comparison-and-shard-integration).
Retain their regression checks.

## Choosing the next change

Local `09d4e18` adds [21 and 09](#parallel-implementation) to `b12569e`.
The [consumer trials](#private-consumer-trials) and [29](#29-static-lane-rearrangement)
are isolated experiments. See [the handoff](TRIAGE.md#work-queue) for
results and remaining platform checks. The next shared API sequence is
[03 · Gather, 04 · Scatter and 02 · Masked access](#memory-and-lane-order).
If work stalls, check [dependencies](#dependencies-and-follow-up-work)
and continue independent work within scope.

- For [43–49 · Additional operations](#additional-operations), start with neighbor
  loads and graph math. Design multiple results and stores with reductions
  together. Evaluate scans, sorting and indexed extrema separately.
- [12 · Reverse comparison](#neon-reverse-search-experiment) is complete.
  Keep the wrapper and NEON loop. The [caller experiment](#isolating-the-effect-of-the-forward-search)
  has concluded.
- For [01 and 23 · Scalable maps](#scalable-vector-compilation), compare a
  feature-targeted LLVM loop with NEON before adding an assembly emitter.
- For [matrix work](#matrix-compilation), start **17** with batched integer
  products. **07 and 27** can test panel generation separately against
  the existing Float32 GEMM.

Technical interest, completeness, performance and new Crystal capabilities
each justify work. A caller can raise priority. Lack of a caller carries
no penalty. Apply the same quality standards to every ID.

IDs 01–42 retain their original names and ratings. IDs 43–49 extend the
assessment beyond the instruction catalogue. **Value** rates the contribution
to SIMD.cr. **Effort** includes tests and maintenance. **Available** marks
an existing operation. **Low alone** rates a technique in isolation.

## Shared design

1. Check the current contract, callers and specs. Specify results, errors,
   empty inputs, aliases, overflow and rounding. Preserve existing guarantees.
   If a material contract decision remains open, ask and continue
   independent work.
2. Keep ready-made calls in `require "SIMD"` and graph generation in
   `require "SIMD/compiler"`. Expose slices and logical counts. Backends
   own hardware layout. Calling shards own protocol policy.
3. In checked calls, reject unsupported explicit backends first, even on
   empty input. Check lengths, writability, overlap and active indices
   before writing. Reuse [byte range checks](../../src/SIMD/runtime/validation.cr)
   and compatible [family validators](../../src/SIMD/runtime/family-validation.cr).
   Preserve [direct-kernel and streaming contracts](../API.md#2-shared-safety--error-contracts).
4. Honor [tier ceilings](../PLAN.md#d4-explicit-tiers) and [feature masks](../../src/SIMD/runtime/CPU.cr)
   through helpers and tails. Reserve performance thresholds for `Auto`.
   Compare with independent scalar results and [tier expectations](../../spec/explicit-tier_spec.cr).
   Record the original [dispatch events](../PLAN.md#d8-dispatch-trace).
5. The [integer and float compilers](../ARCHITECTURE.md#crfrag-compile-time-macro-compiler-pipeline)
   share expression desugaring and family dispatch. Keep layout rules
   consistent across both. Each compiler owns its typed graph, liveness,
   register allocation, lowering and tails. Use one eligibility rule to
   emit, reference and list a helper. Check features at runtime. Fall back
   for valid family graphs outside a specialization. Diagnose unsupported
   direct targets and operations at the offending input.
6. For simple maps, try a feature-targeted Crystal loop first. Inspect
   LLVM’s output by compiler version, target and alias case. Use explicit
   instructions when needed for semantics, exact access bounds or measured
   gains. Compare public calls with equivalent checks and dispatch.

## Parallel implementation

### Second wave

| Owner | First handoff | Follow-up |
| --- | --- | --- |
| Lead | Confirm the starting revisions, checks and shared public interfaces. | Review independently, coordinate native timing and integrate one accepted change at a time. Record the exact revision tested. |
| Worker 1 · [21](#21-native-binary-arithmetic) | Add explicit native `SIMD::FP16.add` with unchanged `Auto`. Show enabled and masked traces, guard checks and public timings against widened NEON and Scalar. | Evaluate `Auto` for `add` in a separate build. Test `sub`, `mul` and `div` together and decide separately for each. |
| Worker 2 · [09](#09-interleaved-float32-channels) | Set layout and tier rules first. Extract 33 results from 99 floats. Prove bounds, fused fallback and direct diagnostics. | Finish two- to four-channel loads, stores, round trips and routing checks. Then evaluate [29](#29-static-lane-rearrangement). |
| Worker 3 · [42](#private-consumer-trials) | Match the output in isolated builds of a private consumer. Report both revisions and whole-operation costs. | Evaluate [41](#private-consumer-trials). Decide on each use separately. |

### Dependencies and follow-up work

- **42 and 41** use the public API of the [pinned dependency](#private-consumer-trials).
  Only part of 42 needs the reverse endpoint. Either trial can proceed
  if the other stalls. Pending trials or hosted checks do not block 21 or 09.
- **21** reuses 08’s feature detection. **09** starts with Float32 slices
  throughout the graph. Retain **06** as a separate regression check.
  Schedule **29** with the same compiler author after 09 to avoid
  conflicting edits. A static permutation can be tested in isolation.
- **03** supplies the checked index traversal for 04 and indexed 02.
  Masked scatter also needs 04’s duplicate-index semantics. Contiguous
  masked operations can proceed independently.
- An isolated [SVE comparison](#scalable-vector-compilation) can run
  independently. Coordinate changes to shared family fragments with
  the compiler owner before adding a target or extending it to 24–26.
  Palettes (15) and histograms (16) are independent.

### Shared changes

- Worker 1 owns [binary dispatch](../../src/SIMD/half-precision.cr),
  [NEON helpers](../../src/SIMD/backends/ARM/NEON/half-precision.cr), FP16
  specs and benchmarks. Preserve the [scalar conversions](../../src/SIMD/runtime/half-precision.cr)
  and [different rounding points of 06 and 08](#numeric-graphs-and-layout).
- Worker 2 owns graph specs, buffer validation and compiler fragments from
  [inference](../../src/SIMD/compiler/kernel-family/10-options-infer.crfrag)
  through [tier detection](../../src/SIMD/compiler/kernel-family/20-tier-detect.crfrag),
  [dispatch emission](../../src/SIMD/compiler/kernel-family/30-emit-dispatch.crfrag)
  and lowering.
- Worker 3 owns the consumer adapter, parity fixtures and measurements.
  Keep protocol, layout and transport policy there. Report missing SIMD.cr
  contracts separately and keep the comparison dependency fixed.
- Each author supplies operation-specific tests and any required edits to
  the [tier oracle](../../spec/explicit-tier_spec.cr), [spec inventory](../../tools/spec-partitions.txt),
  [entry point](../../src/SIMD.cr), [API.md](../API.md), [OPERATIONS.md](../OPERATIONS.md)
  and [changelog](../../CHANGELOG.md). The lead reconciles shared edits.

### Execution and integration

1. **Prepare.** Pin a common SIMD.cr revision and the consumer revision
   for consumer work. Supply the current plan and uncommitted inputs.
   Give each worker a separate worktree, branch, temporary directory,
   outputs, `CRYSTAL_CACHE_DIR` and `SIMD_ROSETTA_CACHE_DIR`.
2. **Verify.** Run focused checks concurrently within host and Docker
   limits (48 GiB and about 16 GiB respectively on the reference Mac).
   [Verification](../../tools/verify.sh) already builds debug and release
   concurrently. Run one QEMU suite at a time. Set `SIMD_SVE_SERIAL=1`
   to serialize widths.
3. **Measure.** The lead schedules one native timing workload at a time.
   Pause competing builds, emulation and heavy tests. If the host remains
   busy, defer timing and continue independent checks.
4. **Hand off.** Supply one change per commit or patch with its baseline,
   contracts and [results](#selection-and-completion). Preserve evidence
   before removing task-owned scratch files.
5. **Integrate.** The lead rechecks the combined revision and applies the
   [rerun rules](#evidence-after-integration) and [completion criteria](#completing-a-change)
   before closing the selected milestone.

## Correctness fixes

**Implemented in `b12569e`.** Keep the [SME state](../../tools/check-SME-state.cr)
and [matrix endpoint](../../tools/check-matrix-endpoints.cr) checks when
extending matrix compilation. These IDs are separate from the x86
decisions in [PLAN.md](../PLAN.md).

**Assert the route as well as the result.** For every public operation in
D1–D3, predict the route from the request, shape, enabled features and
caller state independently of the selector under test. Check the
[dispatch event](../PLAN.md#d8-dispatch-trace) and compare exactly representable
results with Scalar or the known terminal result. An unconditional NEON
fallback can give correct answers while bypassing every SME loop. When
two helpers share a suffix, check actual helper entry in the test binary
using the [existing test pattern](../../spec/support/SSSE3-search.cr).

### D1. Live streaming length

[Linux lets each thread change its streaming vector length](https://docs.kernel.org/arch/arm64/sme.html#prctl-extensions).
After a change from 64 to 32 bytes under QEMU, the process cache still
reported 64. Scalar comparisons failed on 319/800 Float32 and 320/800
Float64 GEMM results and every tested row of both quantized GEMV layouts.

- [CPU.sme_vector_bytes](../../src/SIMD/runtime/CPU.cr) returns zero without
  enabled SME. Otherwise it reads the current thread's length with a
  volatile `rdsvl` on every query. [GEMM](../../src/SIMD/algebra/linear.cr)
  and [quantized GEMV](../../src/SIMD/quantization.cr) query the width per
  call. Ordinary SVE length is independent.
- Start three Linux processes at 64 bytes. In each process run clean
  products, then have the same thread request 64, 32 or 256 bytes with
  `PR_SME_SET_VL` and repeat. Doubling alone can miss stale sizing.
  Check the returned length, an independent live read and the public
  query before using the new geometry. Abort that case on disagreement.
- Use explicit `NEON` on an SME2 host with SME F64F64. For both float
  types use GEMM at `m=20, n=40, k=512` and require `neon_sme`. For
  quantized GEMV require `neon_sme2` at `m=128, k=128` and `m=80, k=1024`.
  At 256 bytes both shapes call `gemv_four_vectors`. The second processes
  64 rows there and the last 16 with I8MM on a fully enabled host. Include
  `m=256, k=128` at that width to exercise `gemv_four_rows` too.

### D2. Caller ZA state

ZA is the matrix register array used by SME. A
[private-ZA function](https://github.com/ARM-software/abi-aa/blob/47ff1c95a125e34ada367b497684e5b3fd4670a9/aapcs64/aapcs64.rst#L1853-L1884)
entered with dormant ZA must [preserve it or commit the save](https://github.com/ARM-software/abi-aa/blob/47ff1c95a125e34ada367b497684e5b3fd4670a9/aapcs64/aapcs64.rst#L1646-L1669).
The M5 Pro baseline produced correct numbers and lost caller state on
all eight paths tested.

[CPU.sme_za_available?](../../src/SIMD/runtime/CPU.cr) checks SME support
before reading `TPIDR2_EL0`. A nonzero value bypasses ZA-using kernels.
Feature masks, subfeature checks and thresholds still apply. A pending
save leaves `CPU.sme?`, `sme2?`, `sme_f64f64?` and the live width unchanged.
Committing the save remains a separate optimization.

The **six selection sites** cover eight cases. The table gives expected
suffixes for explicit `NEON` on a fully enabled test host. For masked runs
follow the remaining legal tiers.

| Selection site | Cases | Clean entry | Dormant ZA |
| --- | --- | --- | --- |
| [`gemm_f32_select`, `gemm_f64_select`](../../src/SIMD/algebra/linear.cr) | Both GEMM types | `neon_sme` | `neon` |
| [`dot_f32_by_tier`, `dot_f64_by_tier`](../../src/SIMD/distances.cr) | Both floating dots | `neon_sme2` | `neon` |
| [`dot_sme2?`](../../src/SIMD/quantization.cr) | UInt8 × Int8, Int8 × Int8 | `neon_sme2` | `neon_i8mm`, `neon_dotprod` respectively |
| [`gemv_sme2_layout`](../../src/SIMD/quantization.cr) | Quantized GEMV at `256×64` and `64×1024` | `neon_sme2` | `neon_i8mm` |

Include a no-call control. Set a [known ZA pattern](https://github.com/ARM-software/kleidiai/blob/34f4648ecff5089a034c66b22ec30c9b4666bed9/test/common/abi_checker.hpp#L124-L202).
Verify results, routes, streaming mode, ZA contents, save pointer and
block, feature predicates and width. Restore test state on every exit.
The [`sve` release job](../../.github/workflows/CI.yml) explicitly emulates
streaming lengths of **16, 64 and 256 bytes**. A native SVE runner may
lack SME. All eight cases passed locally on the M5 Pro and under QEMU,
including clean selection after the pending save was cleared.

### D3. Matrix endpoints

Use wide stride and size products. Compute
`block_end = start + min(step, limit - start)` and advance to that end.
Check `limit - cursor >= width` before full tiles and row groups.
At depth `Int32::MAX`, only 511 elements remain from 2,147,483,136.
Adding 512 overflows even after a correct last store.

**Permanent check.** [The endpoint tool](../../tools/check-matrix-endpoints.cr)
sets one dimension to `Int32::MAX` and the others to one. It reserves
sparse address space and makes only the terminal pages accessible.
The tool overrides the starting positions of the [shared iterators](../../src/SIMD/runtime/matrix-loops.cr)
in its own binary using `previous_def`. Public dispatch, address
calculations and loop exits run unchanged. Each case requires the
expected route, final value and normal return.

| Path | Required edge cases |
| --- | --- |
| SME GEMM | Rows and depth for both float types (4). |
| Ordinary GEMM | Rows, columns and depth for both types, including inner lookahead (6). |
| GEMV | Row groups for both float types and quantized GEMV (3). |

All 13 cases passed locally. The endpoint tool skips earlier iterations.
Keep full-size tests of transitions, tails and beta, and check both full
and partial tiles when measuring performance. The [M5 Pro measurements](BENCHMARKS.md#half-precision-matrix-endpoints-and-reverse-scans-on-the-m5-pro)
show some small GEMMs cost more after the fixes.

### Target coverage

Run the affected CPU, tier, linear algebra, distances and quantization
specs on Arm unmasked and with `sme2` and `sme` disabled separately.
Run the four SME endpoints with SME enabled and the nine ordinary cases
with `sme` masked. Repeat the ordinary cases on x86.

- **Quantized GEMV.** On capable Arm hardware use explicit `NEON` with
  `SIMD_DISABLE_FEATURES` set to `sme2`, `sme2,i8mm` and
  `sme2,i8mm,dotprod`. Require `neon_i8mm`, `neon_dotprod` and `neon`
  respectively. For both extensions exercise the ordinary loop at
  `m=7, k=16` and the masked loop at `m=7, k=18`. Check helper entry
  because both share a suffix. Include the generic path for five row loops.
  The maximum-row case has `k=1` and cannot reach a masked column tail.
- **x86.** Of 35 fixed-width lookahead checks in the linear algebra
  trial, 20 are x86-only. Exercise SSE2, AVX2 with and without FMA, and
  AVX-512 with FMA. Verify the floating-point suffixes `sse2`, `avx2_fma`,
  `avx2` and `avx512_fma` on the corresponding routes. Keep full and
  partial tiles in the [linear algebra specs](../../spec/linear-algebra_spec.cr).
  A maximum-column case with one row misses four-row kernels.
  The [`avx512` job](../../.github/workflows/CI.yml) runs natively or under
  SDE. Its `release 1/2` partition builds the tool separately because
  [spec discovery](../../tools/AVX-512-specs.mjs) only selects specs.

On the reference Mac the default Arm-only compiler fails to link for
Rosetta. Select the installed universal Crystal build, verify its
`x86_64` target and run the focused suite in fresh processes.

```sh
export SIMD_ROSETTA_CRYSTAL="$(mise where crystal@1.22.3)/bin/crystal"
tools/Rosetta-x86.sh crystal version
SIMD_ROSETTA_MASKS="none avx2 fma" tools/Rosetta-spec.sh \
  spec/linear-algebra_spec.cr spec/quantization_spec.cr
```

Build the endpoint tool separately with `tools/Rosetta-x86.sh crystal build`.
Check `avx2_fma avx2` unmasked, `sse2 sse2` with `avx2` masked and
`avx2 avx2` with `fma` masked on the reference Mac. Record the actual
features on other hosts. Native x86-64 execution remains open.

### Combined regression check

On the same thread in one QEMU process run both GEMM types and both
quantized GEMV layouts from D1 at each step. Use explicit `NEON`, check
live width, compare with Scalar and require the [D2 routes](#d2-caller-za-state).

1. Start clean at 64 bytes. Confirm the SME and SME2 routes.
2. Switch to 32 bytes. Check the new geometry and repeat.
3. Install dormant ZA at 32 bytes. Confirm the fallback routes and
   preserved caller state.
4. Clear the test state and repeat at 32 bytes. Require SME and SME2 again.

All four steps passed on the integrated implementation under QEMU.
A guard that always selects NEON must fail the clean steps even when
products match. Keep the separate fourfold growth test and all eight
D2 cases.

### Evidence after integration

Reuse results when the tested inputs, code paths, toolchain and target
remain valid. The table identifies what a later edit can invalidate.

| Change | Evidence still usable | Checks to repeat |
| --- | --- | --- |
| D1 | x86 results and unchanged 64-byte endpoint cases | Same-thread width transitions and both layouts |
| D2 | Unchanged x86 results | All caller-state cases, combined check and SME endpoints |
| D3 | Dot caller-state checks | Endpoint matrix, x86 specs, GEMM and GEMV caller state, combined check |
| Arm FP16 (08 or 21) | Matrix checks if feature detection is unchanged | Tier oracle, FP16 specs, guard pages and public timings with FP16 enabled and masked |
| Layout (09 or 29) | Ready-made kernels if the change is compiler-only | Affected family and direct kernels, shape and alias failures, half storage, fragment checks and guarded tails |
| Reverse comparison (12) | Correctness of unchanged helpers | [Test both callers at both code positions](#evaluating-a-new-reverse-search) on the integrated build. If the shared wrapper changes, recheck dispatch, masks and events on non-Arm targets too. |
| Private consumer (42 or 41) | SIMD.cr results at the pinned dependency | Affected consumer comparisons and measurements after any adapter, dependency or framing change |

## Arm half precision

| ID | Capability | Value | Effort | Acceptance |
| --- | --- | --- | --- | --- |
| 08 | Arm FP16 fused multiply-add | High | Medium | Verify both routes, guarded tails and all three exact input aliases against the [arithmetic spec](../../spec/FP16-arithmetic_spec.cr). |
| 21 | Native Arm FP16 arithmetic | Substantial | Medium | Check add, subtract, multiply and divide against separate oracles at subnormals, infinities and rounding boundaries. Time each public call. |
| 22 | Additional half conversions and complex arithmetic | Substantial | High | Specify result precision and rounding points. Check overflow, cancellation and extremes against a wider reference. |

### 08. Native FP16 FMA

**Implemented.** The AArch64 [`+fullfp16` helper](../../src/SIMD/backends/ARM/NEON/half-precision.cr)
processes eight lanes with `FMLA`, then four if they fit, then zero to
three half values with `FMADD`. It loads all three operands before each
store and accesses only the remaining lanes. The widened `fp16_fma_neon`
remains available.

Use the default [floating-point environment](https://support.arm.com/documentation/ddi0601/2024-12/AArch64-Registers/FPCR--Floating-point-Control-Register)
with nearest-even rounding, gradual underflow and IEEE half precision.
Leave FPCR unchanged. In isolated tests `FZ16` changed the native result
for the smallest subnormal times two, and `AHP` changed the widened
overflow result. Match the scalar oracle bitwise for non-NaNs, including
signed zero. Require quiet NaNs while allowing sign and payload variation.
Include the [rounding case shared with 06](#numeric-graphs-and-layout).

[FP16.fma_by_tier](../../src/SIMD/half-precision.cr) requires a tier
permitting NEON and `CPU.arm_fp16?`. The [independent oracle](../../spec/explicit-tier_spec.cr)
places `fp16` at tier 1 before `neon` for `FP16.fma`. The separate `fma`
argument to `fp16_rungs` also covers reductions. Keep those cases separate.

| Configuration | Expected behavior on a capable host |
| --- | --- |
| Explicit `NEON` or supported `SVE`, nonempty | Select `fp16` even below eight, where only the hardware remainder runs. |
| `SIMD_DISABLE_FEATURES=arm_fp16`, same requests | Select `neon` at every nonzero length. |
| `Auto`, NEON enabled | Select Scalar at 1–7 and the eligible native or widened helper from eight. |
| `SIMD_DISABLE_FEATURES=neon` | Nonempty `Auto` runs Scalar. Explicit `NEON` raises `ArgumentError` even on empty input. |
| Supported request, valid empty buffers | Return after validation with no selection event. |

The [integrated M5 Pro measurements](BENCHMARKS.md#fp16-fused-multiply-add)
gave 6.00×, 1.21×, 7.46× and 7.67× median paired speedups at 7, 8,
1,024 and 1,031 elements for explicit `NEON` with disjoint slices.
Both `Auto` builds used Scalar below eight. That cutoff remains unchanged.

### 21. Native binary arithmetic

**Implemented for explicit requests.** A shared [NEON helper template](../../src/SIMD/backends/ARM/NEON/half-precision.cr)
generates native `SIMD::FP16.add`, `sub`, `mul` and `div` with eight-,
four- and single-lane steps. [Public M5 Pro measurements](BENCHMARKS.md#arm-fp16-binary-arithmetic-on-the-m5-pro)
support retaining the previous `Auto` policy for all four. Use the
following checks when revisiting those decisions.

1. Gate native helpers on the NEON tier and `CPU.arm_fp16?` as in
   [08](#08-native-fp16-fma). Retain widened NEON in the [binary dispatcher](../../src/SIMD/half-precision.cr).
   Preserve FPCR, BF16, reductions, unaffected operations and x86 dispatch.
   Inspect eight-lane, four-lane and scalar half instructions and clobbers.
   Load both inputs before each store, including the final lane.
2. Compare with the [handwritten Scalar loops](../../src/SIMD/half-precision.cr)
   (widen to Float32, operate, narrow) and independent rounding cases.
   Require exact non-NaN bits and quiet NaNs. Cover signed zero, ties,
   cancellation, subnormals, overflow and infinities. For division include
   zero divisors and quotients on both sides of a rounding boundary.
   Resolve any disagreement before enabling the operation.
3. **Keep the current `Auto` route while testing explicit support.**
   The [tier oracle](../../spec/explicit-tier_spec.cr) marks the Arm rung
   `explicit_only` per binary operation. Keep 08’s FMA route independent.
   The [public benchmark](../../tools/benchmark-half-precision.cr) takes
   `--check-binary` to check values and traces or `--binary` to include
   timing. Match its expected suffix to the build’s intended policy,
   request, features and length.
4. Run the [arithmetic spec](../../spec/FP16-arithmetic_spec.cr) and tier oracle
   in fresh processes, first with `arm_fp16` enabled and then with
   `SIMD_DISABLE_FEATURES=arm_fp16`. Use the spec’s guarded starts and
   ends at lengths 0–135. The [numeric guard runner](../../tools/numeric-guard-pages.cr)
   skips binary FP16. Cover disjoint buffers, each exact alias including
   `dst == a == b`, and rejected partial overlaps and read-only outputs.
5. **Measure public calls.** Compare Scalar, explicit NEON with and
   without `arm_fp16`, and unchanged `Auto`. For each proposed route or
   cutoff, compare baseline and candidate `Auto` in separate release
   builds. Alternate process order across pairs. Use disjoint and aliased
   buffers. Outside timing, verify results against Scalar, check traces
   against each build’s policy and restore aliased inputs between calls.
   Include lengths `1..9, 15, 16, 32, 64, 1024, 1031, 4096, 65536`.
   Evaluate 1–7 as well as the transition at eight. For division report
   whether the timed inputs include zeros or subnormals.
6. Report gains and losses [per operation](#selection-and-completion).
   At 65,536 elements three disjoint slices occupy 384 KiB. For a
   main-memory bandwidth claim, rotate through buffers exceeding the
   relevant caches and report the working set. Check load scheduling on
   Neoverse before extrapolating [M5 results](BENCHMARKS.md#neon-elementwise-kernels-on-neon_loops-toolsbenchmark-elementwisecr).

| Request on capable Arm hardware | Expected result before changing `Auto` |
| --- | --- |
| Supported request, empty input | Validate first. Emit no event. |
| Explicit `NEON` or supported `SVE`, positive length | `fp16` with the feature enabled, `neon` with it masked, even for a tail alone. |
| `Auto`, NEON enabled, both runs | `scalar` at 1–7, `neon` from eight. Verify 7 and 8. |
| `SIMD_DISABLE_FEATURES=neon` | Reject explicit `NEON` even on empty input. Nonempty `Auto` uses `scalar`. |

## Numeric graphs and layout

| ID | Capability | Value | Effort | Acceptance |
| --- | --- | --- | --- | --- |
| 06 | FP16 and BF16 storage in Float32 graphs | High | High | Cover parsing, storage validation, lowering and scalar tails. Compare both formats with their oracles for subnormals, ties, signed zero and NaNs. |
| 09 | Interleaved floating-point channels | High | High | Check [two- to four-channel graphs](#09-interleaved-float32-channels), validation, bitwise order and logical counts. |
| 10 | Rounded and saturating fixed-point operations | High | Medium | Define intermediate width, negative ties and saturation order. Check rounded shifts, high products and narrowing against wide integer arithmetic. |
| 11 | Int64 and UInt64 conversions to and from floats | High | High | Specify truncation, rounding and invalid conversions both ways. Check 2²⁴ and 2⁵³ neighbors, limits, infinities and NaNs against a single-rounding oracle. Under nearest-even, 2⁶² + 2³⁸ + 1 converts to Float32 bits `0x5e800001`. Going via Float64 gives `0x5e800000`. |
| 14 | Unsigned and directed conversions | Substantial | Medium | Start with UInt32 and explicit rounding. Test negative fractions and extrema. Preserve the [default environment](COMPILER-AND-DISPATCH-FIXES.md#3-integer-stores-under-directed-rounding). |
| 28 | Packing and width changes | Substantial | Medium | Distinguish truncation, saturation and rounding. Check sign, order and exact access bounds across widths. |
| 29 | Static rearrangement and transposition | Substantial | Small | Verify labeled lane order across registers, inverse transforms and partial blocks. Compare with dynamic permutations. |
| 30 | Horizontal arithmetic and extrema | Substantial | Medium | Integer `min_reduce` and `max_reduce` already exist. Specify empty results, ties, signed zero, NaNs and order for additional reductions. Test odd tails and final folds. |
| 31 | Bit packing and specialized shifts | Substantial | Medium | Define bit order, lane crossings and oversized counts. Check round trips, partial words, overlap and boundaries against composed shifts. |

### 06. Half storage

**Implemented.** [Float32 graphs](../OPERATIONS.md#allowed-mixed-storage-types--converting-loads)
interpret `Slice(UInt16)` as FP16 or BF16 at `load_fp16`, `load_bf16`,
`store_fp16` and `store_bf16`. Plain `load` still converts UInt16
numerically. Arithmetic stays in Float32. Family calls specify
`element_type: Float32`. Each source role has one interpretation, even
when two roles read the same buffer. Other storage widths and Float64
graphs are rejected for these operations.

Preserve format and source role through [inference](../../src/SIMD/compiler/kernel-family/10-options-infer.crfrag),
[parsing](../../src/SIMD/compiler/floating-point-kernel-compiler/20-parse.crfrag)
and [liveness](../../src/SIMD/compiler/floating-point-kernel-compiler/30-liveness.crfrag).
Count logical elements, advance pointers by their storage width and keep
overlapping views of different widths out of stores. Load before storing
on permitted exact aliases. Keep the [scalar conversions](../../src/SIMD/runtime/half-precision.cr)
available to `require "SIMD/compiler"` independently of ready-made dispatch.

Test each direction in [the storage spec](../../spec/compiler-half-storage_spec.cr)
before combining them. A clamp can hide errors in signed zeros and NaNs.
Decode all 65,536 input patterns per format on each claimed tier. Check
narrowing midpoints and the adjacent Float32 values on both sides, following
[FP16’s interval tests](https://github.com/Maratyszcza/FP16/blob/782eea126dc5c755827be751a099eb01826175cf/test/ieee-from-fp32-value.cc#L422-L480).
Use the default floating-point environment.

| Case | Expected result |
| --- | --- |
| Decode `0x3c00` | 15,360 as UInt16, 1 as FP16 and 0.0078125 as BF16. |
| BF16 `0x0001` × 128 | `0x0080` after narrowing. An immediate round trip gives zero and misses premature flushing on load. |
| BF16 `0x007f` × 129/128 | Float32 bits `0x007ffe00` flush to zero before rounding. Rounding first would give `0x0080`. |
| FP16 inputs `0x3c01 × 0x3e00 + 0x8001` | 08 rounds once to `0x3e01`. 06 computes in Float32 and narrows to `0x3e02`. |
| 129/128 with Float32 scale and offset bits `0x3f7fffa0` and `0xbf80ffd0` | Separate multiply and add give +0. Explicit FMA gives −3 × 2⁻²⁶, stored as FP16 `0x8001` or BF16 `0xb340`. |

Use guard pages at lengths 3, 4, 15–17 and 31–33 with and without masked
tails where supported. For FP16 maps, explicit AVX2 with
`SIMD_DISABLE_FEATURES=f16c` must fall back to Scalar. Direct AVX2
kernels require F16C. On AArch64 the half-storage map processes each
complete four-lane vector. Test BF16 stores on the native `neon_bf16`
helper and on `neon` with `arm_bf16` masked. Direct NEON callers that
request `bf16: true` check the feature themselves. Keep fixed reduction
grouping unchanged.

[The storage benchmark](../../tools/benchmark-half-storage.cr) compares one
pass with decode, transform and encode using both fresh and reused scratch.
At equal rounding points the logical traffic falls from 20 to 4 bytes
per element. The [M5 Pro median](BENCHMARKS.md#half-storage-in-float32-graphs)
favored one pass at all 15 sampled lengths for each format.

### 09. Interleaved Float32 channels

**Implemented.** [Float32 channels](../OPERATIONS.md#interleaved-float32-channels)
use the integer channel syntax with `Slice(Float32)` for every buffer
and allow Float32 scalar parameters. Expansion rejects converting
storage, including 06’s half formats. Each Float32 graph still has
one final store or reduction.

**Layout and tier rules.** Keep these invariants in [channel lowering](../../src/SIMD/compiler/floating-point-kernel-compiler/42-lower-channels.crfrag)
and the [regression suite](../../spec/compiler-float-lanes_spec.cr).

1. **One layout per role.** In family and direct expansion reject counts
   outside 2–4, invalid indices, conflicting counts and plain or implicit
   reads mixed with lane reads in either order. Check for conflicts before
   assigning `lane_counts[role]` in [family detection](../../src/SIMD/compiler/kernel-family/20-tier-detect.crfrag).
   Distinguish channel picks from the same source. Keep every operand of
   `store_lanes(:dst, r, g, b)` live through that single store.
2. **Tier eligibility.** Support fused channel graphs. Require `!uses_fma`
   across all `use_sse41` alternatives, including `sse41_lanes`. Apply
   the [float tier rules](../OPERATIONS.md#1-baseline-size-policy-simdcpuresolve)
   to eligible helpers. Keep `sparse_lanes`, `store4_narrow` and the
   two- and four-plane AVX-512 exclusion specific to integers. Count
   all planes in the cache bounds. Measure before adding a Float32
   shortcut to `Auto`.
3. **Checked buffers.** Reuse [lane validation](../../src/SIMD/runtime/family-validation.cr).
   Derive `n` from complete input groups. Check each `channels * n` in
   wide arithmetic. Reject incomplete groups, inconsistent lengths,
   read-only outputs and illegal overlaps before writing. Exact aliases
   require matching layout and byte extent. Test invalid buffers only
   through the checked family.
4. **Addressing and tails.** Use logical `n` in dispatch and every
   [generated loop](../../src/SIMD/compiler/floating-point-kernel-compiler/60-method.crfrag).
   Advance each stream by its own stride. On x86, use advancing cursors
   or a separate scaled offset for 12- and 16-byte strides. Preserve the
   original bases for scalar indexing and check the [register budget](../../src/SIMD/compiler/floating-point-kernel-compiler/50-region-tail.crfrag).
   Read all inputs a store could overwrite before issuing it. Independent
   groups can run one vector chunk at a time. Disable `tail_mode` for
   channel loads and stores even with `masked_tail: 1`. Use a scalar
   remainder and preserve the [128-byte fold](../OPERATIONS.md#deterministic-128-byte-pairwise-summation-sum_float--dot_float).

**Bounds check.** Extract `load_lane(:input, 1, 3)` from 99 floats into
33 results. Guard both ends of both buffers. Check `input[3 * i + 1]`
bitwise at each output `i` for Scalar, the checked family and every
supported direct kernel. Require `n == 33` in the family trace. A correct
trace alone cannot establish the generated loop bound.

On x86-64 compare the tier lists from `trace: :family` and `trace: true`
with the expected helpers. Use `--no-codegen` for expansion and diagnostics.
Execute on x86-64 and AArch64 to verify results, bounds and the selected
route for `Auto` and explicit requests.

| Case | Required observation |
| --- | --- |
| Three-channel read feeding `mul_add_float` on x86 | Omit SSE4.1 from emission, dispatch and summaries. Direct `:sse41` diagnoses FMA. With `SIMD_DISABLE_FEATURES=fma`, supported AVX requests take Scalar. The SSE2 wrapper reports `sse2` and runs the scalar projection. |
| Two different counts for one role, or a half-storage operand | Both family and direct compilation diagnose the offending input. Include a valid control. |

**Regression checks.** Use the [integer specs](../../spec/compiler-store-lanes_spec.cr)
as a reference. Guard reads and writes at both ends for 0–35 groups,
including unaligned starts and the 31–33 block transition.

- Compare extraction and interleaving separately with scalar indexing.
  Round-trip two, three and four channels and swap RGB to BGR in place.
  Include unique labels, signed zeros and NaN payloads.
- Repeat the FMA checks with a three-plane store and `fuse_fma: true`
  expressions. Check `load_lane` feeding `sum_float` with default and
  numeric tail settings against the independent fold.
- Check `Auto` for single-channel extraction from pairs and quads and
  for four-plane stores from plain inputs. On an AVX2 host with
  `SIMD_DISABLE_FEATURES=avx512`, expect `avx2` at 32 groups and on
  both sides of `CPU.l1d_bytes // bytes_per_element`. Verify vector
  execution on a full block. Recheck integer routing and 06 before 29.

### 29. Static lane rearrangement

**Isolated prototype.** Each full block holds six 32-bit words. Forward
output positions read indices `[0, 3, 1, 4, 2, 5]` and the inverse reads
`[0, 2, 4, 1, 3, 5]`. Copy the final zero to five words unchanged.
Load the full block before writing to an identical view. Require
disjoint views otherwise. This operation crosses group boundaries,
unlike 09. Graph syntax and more general block shapes remain open.

1. Check a fixed rearrangement of labeled lanes and its inverse against a
   scalar index map. A 2×3 transpose of `[a, b, c]` and `[d, e, f]` yields
   `[a, d, b, e, c, f]` at every register width.
2. Test a transpose crossing a register boundary and a partial final block
   against a guard page. Require identical order and bits on every claimed tier.
3. Compare emitted code and time with a runtime index map using the
   same shape and tail rules. This comparison does not require the
   public permutation API (05).

## Byte comparison and shard integration

### 12. Reverse comparison

**Implemented.** [`SIMD.last_mismatch`](../../src/SIMD/operations/byte-search.cr) and
`SIMD.first_mismatch` accept two `Bytes` slices or two `String` values.
Each returns `Int32?`, a zero-based byte offset from the start or `nil`
on equality. Unequal byte lengths raise even if one length is zero.

The reverse scan works backwards through in-bounds blocks and the
remaining prefix. It returns the highest differing index in the first
block with a mismatch. Differences at bytes 2 and 11 give 11. For `xéy`
and `xèy` the offset is 2. A [scan counting from the end](https://github.com/xi-editor/xi-editor/blob/a2dea3059312795c77caadc639df49bf8a7008eb/rust/rope/src/compare.rs#L146-L185)
would give distance 1.

| ID | Capability | Value | Effort | Acceptance |
| --- | --- | --- | --- | --- |
| 12 | Last differing byte | High | Small | Compare with a reverse scalar scan. Test both ends, equality, unaligned buffers, guarded prefixes, long equal suffixes, embedded zeros and UTF-8 byte offsets. |

#### NEON reverse search experiment

**Keep the current wrapper, loop and dispatch.** The
[alignment shortcut](BENCHMARKS.md#alignment-shortcut-results) slowed
ordinary hot calls. The [two-word method](BENCHMARKS.md#bounded-suffix-experiments)
missed its timing limits at block boundaries. The [wrapper change](BENCHMARKS.md#reverse-search-after-a-forward-hit)
slowed some searches after a forward hit. The [wrapper protocol](../reviews/2026-12-22-neon-wrapper/protocol.md)
and [caller protocol](../reviews/2026-12-22-neon-wrapper/transfer-plan/protocol.md)
govern the wrapper study.

For a new patch, use the [implementation checks](#evaluating-a-new-reverse-search)
and preserve the [public contract](MISMATCH-BOUNDS.md#contract-that-stays-in-force).

##### Candidate R (not pursued)

The investigation is closed. The [return-expression change](../reviews/2026-12-23-neon-paths/result.patch)
remains untimed. No repeat pilot or candidate comparison is planned.

1. **The pilot already warmed each job.** The
   [unchanged-code pilot](../reviews/2026-12-23-neon-paths/README.md#why-there-is-no-candidate-time)
   ran one build at one code position per process. Each job had an
   unscored warm-up before its seven samples. Two-file priming cannot
   address the missed control. Under the [original protocol](../reviews/2026-12-23-neon-paths/protocol.md),
   one miss stopped the trial even though 27 of 28 controls passed.
   All 28 passed together in about 32% of 3,000 resamples of 48 whole rounds.
2. **Matching function entries leaves layout uncertainty.** In B and C,
   moving unchanged code by 44 bytes produced the following median
   elapsed-time ratios for repeated reverse-only hits at depth three.
   Each ratio compares +44 with +0 within the same build and round.

   | Input end offsets | Build B | Build C |
   | --- | ---: | ---: |
   | +0/+0 | 1.067 | 1.062 |
   | +131/+133 | 1.060 | 1.045 |

   R kept the helper entry fixed but moved both vector loads 12 bytes
   within it. The observed placement differences are comparable to the
   5% improvement required. The 44-byte comparison cannot predict the
   size or direction of a 12-byte shift.
3. **The instruction counts leave the time savings unknown.** R saved
   three instructions on each [traced hit](../reviews/2026-12-23-neon-paths/README.md#a-smaller-return-expression)
   and added three on the 17-byte equal input. The four required starting
   cases cover both input layouts above at both code positions. With
   an assumed 7% time reduction, all four cleared the 0.95 upper-bound
   requirement in 72% of simulated 96-round comparisons. At 6.5% the
   rate was 31%.

These pass rates are post hoc estimates from one pilot on one M5 Pro.
The [supplied analysis](../reviews/2026-12-24-neon-background/SYNTHESIS.md#source-record)
used [per-process medians](../reviews/2026-12-23-neon-paths/medians.csv) and
approximate interval ranks. The 96-round simulation sampled each case
independently and randomly used B/C or C/B for noise. The original
pilot used exact intervals. The 7% figure is a simulation input.
The [performance limits](#evaluating-a-new-reverse-search) remain unchanged.

**If R is ever reopened**, test more than two matched code positions.
Apply the [duplicate check](#matched-rounds-and-controls) to each case
at each position. A miss makes only that case at that position
inconclusive. Continue the other valid cases and retain all observations.
Any required case that remains inconclusive still blocks acceptance.
Require the repeated-hit
ratio upper bound below 0.95 at every tested position.

##### Isolating the effect of the forward search

**Completed on one M5 Pro.** The [four archived jobs](../reviews/2026-12-23-neon-paths/README.md)
tested both callers with shared and spread input offsets. Spreading
the offsets removed the observed slowdown after a forward hit. The
trace change still fails the shared-offset case. Both layouts remain
protected. Matching code addresses across builds preserved this result.

Retire the other 24 jobs and the order-only build. They are unnecessary
for this question. The other rows move bytes within the same cache lines.
The original harness shuffled pairs once per job and seed, then repeated
the cycle. It did not establish independence from every possible order.
A separate 14-job follow-up exceeded its limit on rounds with samples
observed on smaller-cache cores. Keep those results descriptive.

Compare each caller directly with its own unchanged build. Dividing the
conditional ratio by the reverse-only ratio can exaggerate a change in
the conditional caller when the reverse-only baseline is slow. Check
the duplicate intervals explicitly. Reading the samples does not test
the controls.

The [instruction traces](../reviews/2026-12-23-neon-paths/README.md#executed-instructions)
confirm that both layouts use the same sequence of search instructions
within each build. The [follow-up counts](../reviews/2026-12-23-neon-registers/README.md)
separate page crossings, the positions of the input pairs and a register
effect in a synthetic wrapper. The hardware mechanism remains open.
Those counts cannot qualify a patch. A new experiment needs an
independent change and a prediction that distinguishes it from these
results.

##### Matched rounds and controls

Use these rules for new implementations.

1. Freeze cases, order, seeds, sample counts, bootstrap settings and
   margins before comparing builds. Match inputs by seed. Run one fresh
   process per build and code position per round. Balance launch positions
   and ordered neighbors. The [wrapper study](../reviews/2026-12-22-neon-wrapper/protocol.md)
   used 64 rounds and seven samples after warmup. For a different set of
   executables use at least 12 rounds and complete the balanced rotation.
2. Keep each caller, working set, layout and code position separate.
   Take the median per job in each process. Within each round divide by
   the matching baseline time and compute the difference in ns (test
   minus baseline). Report the medians of these paired values and their
   individual 95% percentile bootstrap intervals. Resample whole rounds.
3. Check the unchanged duplicate against the baseline for each case
   and position first. Its entire ratio interval must lie in [0.95, 1.05].
   Otherwise mark the case inconclusive. Keep all observations, including
   noisy controls. Do not change cases or margins after seeing results.

For a comparison that alternates two files within a process, run one
full unscored batch of **each** file before every scored quartet. Warm
the other label first and the leading label last. Check the plan and
actual file receipts for the same job, loop and work per label.
For that design use the [scored-pair diagnostic and separate prime control](../reviews/2026-12-24-neon-background/EXECUTION.md).
The [first-batch analysis](../reviews/2026-12-24-neon-background/NEXT.md)
explains why a shared entry address and short conditioning do not suffice.

On macOS, check for suspension during collection. The
[M5 Pro calibration](../reviews/2026-12-24-neon-calibration/README.md#clock-checks)
found that the child timer counted sleep while the parent's uptime
clock did not. Bracket the child clock with uptime readings outside
timed batches and check that the last measured batch fits inside each
process lifetime. An inconsistent run cannot qualify a candidate.

##### Evaluating a new reverse search

Use these checks for a proposed wrapper or kernel change. Define `P` as
the host's page size in bytes and depth `d` as the number of equal bytes
after the highest mismatch. A hit at depth `d` returns `n − 1 − d`.

1. **Calibrate both callers.** Pin the source, compiler, target, page and
   line sizes. Use two independent unchanged builds at each code position
   for a separate pilot of the starting cases in step 5. Set the sample
   duration before timing candidates. Apply the [matched controls](#matched-rounds-and-controls)
   separately to each case and position. Exclude the pilot from the comparison.
2. **Isolate the change.** Vary trace placement, inlining and load sequence
   separately. The default is two matched code positions with equal total
   padding. The [conditions for reopening R](#candidate-r-not-pursued)
   require more positions.
   Check the addresses of the timing code, caller, wrapper and loop against
   4 KiB code boundaries. Inspect loads, branches, register saves and how
   the caller consumes results. Compare each candidate with unchanged
   code at the corresponding position.
3. **Verify results and tracing.** Compare both argument orders with an
   independent byte scan. Cover equality, single and multiple changes,
   every position through length 65, neighbors of 128, 512 and `P`, long
   equal suffixes and depths 0, 1, 7, 8, 14, 15, 16 and 17. Run the
   [position](../../spec/byte-scan-positions_spec.cr),
   [String](../../spec/string-byte-search_spec.cr), [API error](../../spec/API-edge-cases_spec.cr)
   and [tier](../../spec/explicit-tier_spec.cr) specs in fresh processes
   unmasked and with NEON disabled. Verify validation before events,
   callbacks before reads and exception propagation. For conditional calls
   check both indices on a hit and no reverse call on equality. If a
   candidate adds a scalar suffix scan, check hits there and continuation
   into the vector loop outside timing. Both can report `neon`.
4. **Verify memory access.** Use the [shared guard cases](../../spec/support/mismatch-guards.cr)
   in the [portable spec](../../spec/byte-scan-positions_spec.cr) and
   [Linux Arm runner](../../tools/NEON-guard-pages.cr). On Linux and macOS
   put each input independently against a start or end guard. Test all
   four combinations. In readable memory vary each exclusive end offset
   independently from 0 through 32. Cover ordinary unaligned ends,
   a split on just one input, unequal splits and internal 4 KiB
   crossings on larger pages. Pair a readable split on one input with
   a guard at the other's end, then swap. If the code queries page size,
   test invalid results and platforms without the query.
5. **Time both callers.** Apply the [matched controls](#matched-rounds-and-controls)
   to `last_mismatch` alone and to `first_mismatch` followed by
   `last_mismatch` on change. Keep the forward code fixed. Start at
   `n = P` and depth three with +0/+0, +131/+133 and +8/+8, on one
   repeated pair and 16 rotating pairs. For interior ends without page
   splits, add spread pairs with the same line offsets and page counts.
   Keep the fixed cases. Stop on a confirmed regression. Otherwise
   complete the table for both callers and working sets. On equality
   the conditional measurement covers only the caller and forward search.

| Group | Required native cases, with exclusive end offsets modulo `P` |
| --- | --- |
| Targeted splits | At `n = P`, change bytes 3 and `n - 4` (depth three). Test +8/+8, +0/+8 and +3/+5. |
| Ordinary calls | At 64, 256 and `P` bytes test +0/+0 with equality and depth three. At `P` repeat both with +16/+16 and +131/+133. Add +4099/+4101 at depth 15 on 16 KiB pages. |
| Boundaries | Protect lengths 15–17, 31–33 and 63–65. At `n = P` check depths 3 and 4 at +3/+5 and +131/+133, 15 at +8/+8 and 16 at +24/+24. At 256 bytes check depths 15–17 at +0/+0. Include both sides of each change in load width. |
| Longer scans | Cover first-only, last-only and interior differences, misses after the final block and long equal scans. Label forward and later reverse splits separately. |

**Decide per case after the duplicate passes.** Protect every case.
For a split optimization apply the split limit. For a wrapper improvement
apply the repeated-hit limit. A proposal claiming both gains must meet
both limits. Test a wrapper on its own before combining it with a guard.
A failed prerequisite rules out the combination.
The [old half-nanosecond allowance](BENCHMARKS.md#neon-reverse-search-on-the-m5-pro)
admitted a 15% aligned slowdown.

| Required result | Pass | Reject |
| --- | --- | --- |
| Every case | Ratio upper bound ≤ 1.05 | Ratio lower bound > 1.05 |
| Split improvement on each targeted split | Ratio upper bound < 0.80 **and** difference upper bound < −0.5 ns | Ratio lower bound ≥ 0.80 **or** difference lower bound ≥ −0.5 ns |
| Wrapper improvement on repeated reverse-only hits | Ratio upper bound < 0.95 | Ratio lower bound ≥ 0.95 |

The repeated hits cover `P` bytes at depth three with +0/+0 and +131/+133,
and 256 bytes at depths 15–17 with +0/+0. Reject on any confirmed failure.
Otherwise hold for missing evidence, a noisy control or an interval
crossing a limit. Advance only when every required case and prerequisite
passes.

**Before integration**, measure the frequencies of equality, immediate,
near and interior differences and their placements in representative
workloads. Freeze the mix and time it directly. Vary order and working
set through streaming sizes. Separate independent addresses from
correlated strides. Require a ratio upper bound below 1 on that mix
and retain every individual limit. Test native Arm with 4 KiB and
16 KiB pages before generalizing across both. Follow the
[verification ladder](TRIAGE.md#verification-ladder) and [rerun rules](#evidence-after-integration).
Consumer changes require [separate acceptance](#private-consumer-trials).

### Private consumer trials

Operations **41** (Base64) and **42** (first changed byte) were tried in a
private consumer, which keeps its own code for now. The protocol and results
are kept outside this repository.

## Memory and lane order

**03, 04 and 02.** Start with unmasked gather (03) and scatter (04).
Add the four masked forms under 02. Contiguous masked calls can proceed
independently of index traversal. Close the unmasked 04 milestone on
its own. Run 04’s masked duplicate case with 02. Across a block boundary,
mask the last duplicate and check that the previous active input wins.

- All six proposals take `dst` and `src` of type `Slice(UInt32)`, accept
  the keyword `backend : SIMD::Backend = SIMD::Backend::Auto` and return `Nil`.
- Indexed calls take `indices : Slice(Int32)` in elements.
- Masked calls require the keyword `mask : Bytes`. Only masked reads accept
  `fill : UInt32 = 0_u32`.

| Proposed call | Shape | Effect in increasing logical order |
| --- | --- | --- |
| `SIMD.gather(dst, src, indices)` | `dst.size == indices.size` | Copy `src[indices[i]]` to `dst[i]`, preserving repeats. |
| `SIMD.scatter(dst, src, indices)` | `src.size == indices.size` | Copy `src[i]` to `dst[indices[i]]`. Last input wins, including across blocks. |
| `SIMD.masked_load(dst, src, mask: bits, fill: value)` | `dst.size == src.size` | Copy active elements. Fill inactive outputs. |
| `SIMD.masked_store(dst, src, mask: bits)` | `dst.size == src.size` | Copy active elements. Preserve the others. |
| `SIMD.gather(dst, src, indices, mask: bits, fill: value)` | As for gather | Gather active elements. Fill inactive outputs. |
| `SIMD.scatter(dst, src, indices, mask: bits)` | As for scatter | Last active input wins. Preserve every untargeted slot. |

For 02–04 allow overlapping readers. Reject any destination overlap with
data, indices or mask, even an exact alias or an all-off call. Gathering
from `[42]` at `[0, 0]` needs two outputs. Gathering in place at `[1, 0]`
could overwrite an unread value.

Check every active index against the indexed slice before the first write.
A negative or out-of-range active index raises `ArgumentError` and leaves
all output unchanged. Test a final invalid active lane after a full block.
Widen before scaling. Index 2²⁹ for UInt32 maps to byte offset 2³¹.

**Mask storage.** Validate shapes and [packed masks](../../src/SIMD/runtime/validation.cr)
even with no active lanes. For `n` operations require `ceil(n/8)` bytes,
low bit first and zero unused high bits. Use equal source and destination
lengths for contiguous calls and the index count for indexed calls.

Require readable mask and index buffers. Guard the exact end of each.
For nine lanes, hex bytes `01 01` enable lanes 0 and 8. Reject `01 81`
before writing. Ignore inactive index values. If a helper
[requires eight readable bytes](https://github.com/google/highway/blob/63b07a61fa8db942df81ef573bff4400c5442986/g3doc/quick_reference.md#L1473-L1477),
copy the two bytes into zero-padded local storage or use a shorter read.

An inactive load writes the fill value (default zero) without reading its
source. Stores require readable input and suppress each inactive destination
access. An active lane may still access the same slot. Guard an inactive
address inside a full block. Where hardware cannot suppress access, process
active lanes individually.

- Gather `[10, 20, 30]` at `[2, -1, 0]` with mask `0b00000101` gives
  `[30, 0, 10]`. With `0b00000011` the final active index fails before
  any write. Test an all-off mask with an empty indexed source and nonzero fill.
- Scatter `[2, 5]` to `[3, 3]` leaves 5 at slot 3. Mask off the second
  operation and the result is 2. A histogram of the unmasked keys counts
  two occurrences. Test all-off scatter to an empty destination.

| ID | Capability | Value | Effort | Acceptance |
| --- | --- | --- | --- | --- |
| 03 | Checked indexed reads | High | Medium | Test order, repeats, empty input and an invalid last index. Verify unchanged output on every preflight failure. |
| 04 | Indexed writes | High | High | Test duplicates across and within blocks, masked duplicates and invalid final indices. Use ordered scalar stores if vector order is uncertain. |
| 02 | Caller-controlled masked reads and writes | High | High | Guard inactive addresses for contiguous and indexed calls. Check padding, all-off, alternating and partial masks. |
| 13 | Additional gather widths and index types | Substantial | Medium | Keep the same bounds rules. Check sign extension, large offsets and narrow elements at page ends. |
| 05 | Caller-selected lane permutation | High | Medium | Test one and two sources, repeats, partial blocks and cross-register moves such as swapping bytes 15 and 16 in a 32-byte block. |
| 15 | Runtime palette lookup | Substantial | Medium | Test first, last and missing entries, including index 255 with 255 and 256 entries. Measure table preparation and reuse separately. |
| 16 | Conflict detection and histograms | Substantial | High | Check both results below independently. Compare scalar and private bins for identical, repeated, uniform and skewed keys. Include clearing and merging. |

**03 · Cost.** Include preflight in public timings. Compare checked scalar
and contiguous-run implementations on Arm and x86. Report a plain loop
separately since it can write before discovering an invalid index. Test
sequential, repeated and random indices over small and large sources. For AVX2
`VPGATHERDD`, include a host with the [Intel gather mitigation](https://www.intel.com/content/www/us/en/developer/articles/technical/software-security-guidance/technical-documentation/gather-data-sampling.html)
active when available and report the configuration. The failure guarantee
applies at every speed.

**First cases for 05, 15 and 16**

- **05.** Fix logical width `B` independently of hardware. Start the second
  source at `B` even on a short tail. Zero-fill missing and out-of-range
  lanes. At `B = 4` with two lanes left per input, selectors `[4, 2]`
  give `[b[0], 0]`.
- **15.** Use each full unsigned byte to index up to 256 UInt32 entries
  and write disjoint output. Use zero for missing entries as in
  [lookup16_zero](../../src/SIMD/operations/lookup.cr). With 16 entries and
  a nonzero first entry, index 16 must yield zero. Keep codec policy separate.
- **16 · Histogram.** Count `Bytes` into 256 writable UInt32 bins disjoint
  from the input. Clear them even on empty input. The Int32 input length
  bounds each count and equals their sum, including repeats across blocks.
- **16 · Conflicts.** Fix the logical block width independently of hardware.
  Within each block set bit `j` of result `i` exactly when `j < i`, both
  lanes are active and their keys match. For `[3, 3, 3, 9]` with lanes 1–3
  enabled, expect `[0, 0, 2, 0]`. [Masking just the results](https://github.com/simd-everywhere/simde/blob/587e10c1bffef68b7d8691f8d35f1dbb7bb2568c/simde/x86/avx512/conflict.h#L43-L89)
  gives `[0, 1, 3, 0]`. Reset at block boundaries.

Define each checked operation before its graph form. For indexed graphs
preflight the actual indices and mask used by the accesses. If an earlier
store can change them or preflight cannot precede all writes, diagnose the
unsupported operation during expansion.

## Additional operations

These seven proposals describe operations that mnemonic counts miss.
Each rating is an initial judgment about the first testable case.

| ID | Capability | Value | Effort | Acceptance |
| --- | --- | --- | --- | --- |
| 43 | Neighbor loads for stencils and filters | High | Medium | Load Float32 at fixed offsets −1 and +1 with zero outside the slice. Keep `n` outputs. Check empty, singleton, page edges and cross-vector neighbors against a three-point filter. |
| 44 | Exponential and logarithm in floating-point graphs | High | High | Start with Float32 `exp_float`, then `log_float`. Compare domain boundaries, subnormals, infinities, NaNs and tails with a wider reference. Publish the error criterion for each. |
| 45 | Multiple floating-point destinations | Substantial | High | Start with two Float32 stores sharing a computed value. Validate both outputs before writing, reject output overlap and return `Nil`. Compare each result with an independent graph. |
| 46 | A floating-point store plus a reduction | High | High | Store a Float32 value and return its `sum_float` in the existing 128-byte fold order. Verify the entire destination and the returned bits against two separate passes. |
| 47 | Inclusive and exclusive prefix sums | High | Medium | Start with wrapping UInt32 addition and zero initial carry. Check exact in-place use, carry across vectors and blocks, overflow, empty input and partial tails. |
| 48 | Sorting | Substantial | Very high | Start with ascending in-place UInt32 sorting. Check ordering and multiplicities on duplicates, extrema, sorted, reversed and ragged inputs. Compare time and temporary storage with Crystal sorting. |
| 49 | Indexed extrema | High | Medium | Return the first minimum or maximum index for UInt32 and `nil` on empty input. Put tied winners in different blocks and the last lane. Compare with a scalar index scan. |

- **43.** A write can destroy a neighbor needed by the next iteration.
  Reject output overlap with shifted sources initially. Widen offset
  arithmetic and access only valid lanes.
- **44.** The [ready-made math kernels](../../src/SIMD/mathematics.cr) can
  round differently at tails. Preserve the compiler’s [non-NaN bit agreement](../OPERATIONS.md#float-operations-reference-float32--float64)
  across backends. Use consistent evaluation and rounding for the same
  graph, and report approximation error separately.
- **45 and 46.** Today a float graph has one final output. Extend the
  [float parser](../../src/SIMD/compiler/floating-point-kernel-compiler/20-parse.crfrag)
  and liveness to track each result, including shared inputs until their
  final use. Start with disjoint destinations and sources. Use `:dst` and
  `:dst_*` roles for 45. For 46, finish every store even when a reduction
  could otherwise exit early. Measure spills and passes as well as time.
- **47–49.** Start with checked slice operations. Preserve ordering across
  hardware widths. For example, `[UInt32::MAX, 1, 2]` yields
  `[UInt32::MAX, 0, 2]` inclusive and `[0, UInt32::MAX, 0]` exclusive.

## Scalable vector compilation

**01 and 23 · First experiment.** Keep the existing source of a wrapping
`UInt32` add graph. Establish the cost of a feature-targeted LLVM helper
before building an assembly emitter. On SVE the baseline example
prints `neon`. An integrated explicit SVE path should print `sve`.

```crystal
require "SIMD/compiler"

module Example::Scalable
  SIMD::Kernel::Compiler.compile_family :add,
    params: {dst: Slice(UInt32), input: Slice(UInt32), src_b: Slice(UInt32)} do
    a = load(:input)
    b = load(:src_b)
    store(:dst, add_wrap(a, b))
  end
end

n = 91
a = Slice(UInt32).new(n) { |i| UInt32::MAX - i.to_u32 }
b = Slice(UInt32).new(n) { |i| (2 * i + 1).to_u32 }
dst = Slice(UInt32).new(n, UInt32::MAX)
tier = SIMD::CPU.sve? ? SIMD::Backend::SVE : SIMD::Backend::Auto
events = SIMD::CPU.capture_dispatch do
  Example::Scalable.add(dst, a, b, backend: tier)
end
dst.each_with_index { |value, i| raise "wrong lane #{i}" unless value == i.to_u32 }
raise "expected one event" unless events.size == 1
event = events.first
raise "wrong dispatch" unless event.requested == tier && event.n == n && event.done.nil?
puts event.ran
```

Each sum wraps to its index. At [the five supported SVE widths](https://support.arm.com/documentation/102476/0100/Introducing-SVE)
of 128, 256, 512, 1,024 and 2,048 bits, 91 words leave 3, 3, 11, 27 and
27 lanes respectively. Keep 65 words as a separate one-lane case.
In the Linux Arm64 trial, LLVM 22 emitted scalable adds and the helper
passed under QEMU at all five widths. Native speed remains open.

1. Start with a baseline AArch64 target that excludes SVE2. Record the
   target, CPU and feature flags. Avoid `--mcpu native` on an SVE2 host.
   Generate the scalar expression loop in a helper with
   `@[TargetFeature("+sve")]` and a logical element count. Inspect the
   helper’s object code and alias paths. Confirm scalable work and reject
   SVE2 instructions even if QEMU accepts them. LLVM may use a scalar tail.
2. Compare NEON and the LLVM helper behind equivalent validation, alias
   checks and tracing. Include short calls and in-place inputs. Measure
   on native SVE hosts before changing `Auto`. [S1](BENCHMARKS.md#sve-exp_f32-and-softmax-on-cis-neoverse-runners-s1)
   measured softmax passes. Their results motivate measuring the add itself.
3. If LLVM misses the contract or measurements suggest a better loop,
   try explicit predication in an isolated helper first. Extend the
   [integer compiler](../../src/SIMD/compiler/kernel-compiler) only if the
   graph needs its own emitter. Keep runtime length separate from element
   size. Allocate Z and P registers separately and declare clobbers.
   Form a predicate from a wide word index and count. Exit when empty.
   Predicate both loads and the store, wrap the sum and advance by the
   runtime lane count. Process one word in place through the same loop.
   Skip the byte limit and scalar
   tail in the [fixed-width emitter](../../src/SIMD/compiler/kernel-compiler/90-method.crfrag).
   See the [SVE exponential](../../src/SIMD/backends/ARM/SVE/mathematics.cr)
   and [Arm’s predicated comparison](https://github.com/ARM-software/optimized-routines/blob/68a1beed7aee8de35121dd7409b0e3108d170bf7/string/aarch64/experimental/memcmp-sve.S#L18-L34).
4. Record the preferred lowering and evidence. End the experiment there
   if only a comparison was requested. Keep the existing default wherever
   the candidate loses or evidence is inconclusive. Explicit SVE support
   and additional SVE2 operations are separate milestones.

**Integrating a target.** Support direct `compile` with `:sve` and
`element_type: UInt32` for eligible graphs. Use the same rule for
[family detection](../../src/SIMD/compiler/kernel-family/20-tier-detect.crfrag),
[emission](../../src/SIMD/compiler/kernel-family/30-emit-dispatch.crfrag)
and compile-time summaries (`trace: :family` and `trace: true`).
`SVE` and `NEON` share a family. Check the original request and `CPU.sve?`.
`CPU.tier(Auto)` already permits SVE on Arm64, so a tier ceiling alone
cannot protect the default route.

| Request for this add graph | Expected route after explicit support |
| --- | --- |
| `Auto` with NEON enabled | `scalar` for 0–3 words, `neon` from four until a separate timing decision. |
| Explicit `NEON` | `neon` at every length. |
| Explicit `SVE` | `sve` at every length on a supported target, including when only `sve2` is masked. Masking `sve` rejects the request with `ArgumentError`. |

At [each width](#scalable-test-geometry), compare direct and family calls
with `a[i] &+ b[i]`. Guard both ends. Cover disjoint output, each exact
alias, zero, one, the 3/4 cutoff and lengths around one and two vectors.
Assert one event per valid checked call including empty calls, with the
original request, logical `n`, `done == nil` and the expected suffix.
Verify vector execution on a sufficiently long case independently of the trace.

Compile the positive direct add on the intended target first. For a valid
graph outside the subset, such as `sub_wrap` while only addition is enabled,
expect family fallback and omission of `sve` in its summaries. Direct
`:sve` must diagnose the unsupported operation. A generic ISA error fails
this check. Report only the operations covered. Gate SVE2 with `CPU.sve2?`.

| ID | Capability | Value | Effort | Acceptance |
| --- | --- | --- | --- | --- |
| 01 | SVE and SVE2 compiler target | High | Very high | Pass direct and family checks for the integrated map. Exercise a separately guarded SVE2 operation before claiming SVE2 support. |
| 23 | SVE memory, predicates and shuffles | High | High | Guard inactive lanes at page boundaries. Verify mixed widths and cross-register shuffles. |
| 24 | SVE integer and widening operations | Substantial | High | Compare signs, narrowing, carries and shifts at and beyond lane width against portable rules. |
| 25 | SVE arithmetic and reductions | Substantial | High | Extend the [float compiler](../../src/SIMD/compiler/floating-point-kernel-compiler). Preserve the [128-byte fold](../OPERATIONS.md#deterministic-128-byte-pairwise-summation-sum_float--dot_float) across vector widths. Round dot terms before addition. |
| 26 | SVE compaction, matching and selection | Substantial | Medium | Verify order, first match, output capacity and mask densities against [SVE2 matching](../../src/SIMD/backends/ARM/SVE/byte-search.cr) and fixed-width filters. |

## Matrix compilation

**17 · First new matrix operation.** Implement batched integer products
independently of panel generation. Use row-major UInt8 `A[m,k]`, Int8
`B[k,n]` and Int32 `C[m,n]`. Each column of C must match the corresponding
[quantized GEMV](../../src/SIMD/quantization.cr), including 32-bit wrapping.
Validate wide shape products and disjoint output first. Return for empty
output and zero C at zero depth. Test `n = 1`, small batches and odd depth.
Include column packing in each comparison. Choose among portable, I8MM
and tile paths by correctness and native evidence. Apply the
[D1–D3 checks](#correctness-fixes) to any SME path.

**07 and 27 · Internal panel experiment.** Retain the D1–D3 checks,
including the [combined regression](#combined-regression-check).
Use Float32 GEMM as a known reference for the generator. Keep this
experiment in a compiler fixture so [ready-made imports](../../tools/verify-consumer.sh)
remain compiler-free. [Linear algebra](../../src/SIMD/algebra/linear.cr)
owns shape, validation and numerical semantics. Defer a public matrix DSL.

1. Describe row-major `C = alpha * A * B + beta * C` with panel strides,
   reduction axis, types and active extents. Require C disjoint from A and
   B. After validation return for zero rows or columns. At `k == 0` scale
   or zero C. Only the first depth block applies beta. Skip reading the
   original C when beta is zero. Later blocks accumulate the partial result.
2. Stay within the NEON tier. Use D1’s live geometry, D2’s eligibility
   check and D3’s cursor rules. Check padded rows times rounded depth
   against scratch capacity in elements before assembly. Reduce the block
   or select a legal fallback if it cannot fit. Verify a pending save
   prevents panel entry.
3. Call the [existing panel](../../src/SIMD/backends/ARM/SME/algebra/linear.cr)
   and the generated panel in the fixture with streaming mode off, ZA off
   and no pending save. Verify the same exit state. Keep `smstart`,
   predicated edges and `smstop` inside one assembly block. Declare ZA
   and all Z and P clobbers.
4. Confirm the generated helper executes on a nonempty case. The
   `neon_sme` event identifies only the driver. Compare one-row, ragged
   and multi-block products with Scalar and the existing panel. Empty
   outputs bypass both panels. Measure packing, first use and reuse
   separately, including any work repeated inside the panel.

Close the experiment after validating [widths](#scalable-test-geometry),
feature masks, generated and fallback results and mode exits. State the
supported subset. Verify a separately gated operation before claiming SME2.
Keep the generator in the fixture until concrete kernels demonstrate
which packing, traversal or emission rules they can share.

| ID | Capability | Value | Effort | Acceptance |
| --- | --- | --- | --- | --- |
| 07 | SME and SME2 matrix compilation | High | Very high | Pass the generated panel checks for base SME. Verify a separately gated SME2 operation before claiming SME2 support. |
| 27 | SME tile operations and data movement | Substantial | High | Check packing, tile transposition, accumulation, clobbers and edge stores. Include mode transition costs across shapes. |
| 17 | Batched integer matrix multiply | Substantial | High | Compare batched UInt8 × Int8 products against repeated GEMV and a wide reference. Check packing, tails, repeated inputs and accumulator overflow. |
| 18 | BF16 and FP16 matrix operations | Substantial | High | Specify accumulator and rounding. Check odd depths, small panels and error against the precision contract. |
| 19 | Additional dot types and saturation | Substantial | Medium | Distinguish per-step and final saturation. Test cancellation, mixed signs, extremes and long sums. |
| 20 | Absolute-difference blocks and reductions | Substantial | Medium | Define windows, edges and accumulator bounds. Check maximum differences and partial windows against wide scalar and composed operations. |

## Implementation alternatives

Evaluate 32–36 against a named operation. Track 37–40 as implementation
techniques and catalogue variants. A spelling or encoding alone does not
justify a new dispatch route.

| ID | Backend option | Value | Effort | Acceptance |
| --- | --- | --- | --- | --- |
| 32 | Non-temporal memory access and prefetch | Incremental | High | Verify alignment, visibility and tails. Measure write-once streams, partial writes and immediate reuse including the next reader. |
| 33 | Reciprocal approximation and special functions | Incremental | High | Bound errors per operation. Sweep boundaries and exceptions, count refinement costs and preserve exact variants. |
| 34 | Fused complex arithmetic | Incremental | Medium | Test conjugation, interleaving, aliases and cancellation. Quantify overflow and last-bit changes against the arithmetic contract. |
| 35 | SSE4.2 packed-string operations | Incremental | Medium | Compare exact positions with current scans on short and long inputs, embedded zeros and page edges. |
| 36 | Specialist and additional extensions | Incremental | High | Identify the distinct technique. Document CPU and OS checks, fallback and native verification per extension. |
| 37 | A dedicated method for every dispatch tier | Low alone | High | Check parity and emitted code. Compare lengths, alignments and aliases before selecting a new method. |
| 38 | Float-specific compress and expand opcodes | Low alone | Small | Match [unsigned paths](../../src/SIMD/compress.cr) on NaN bits and signed zero. Compare features, code size and speed. |
| 39 | Alternate encodings and operand orders | Low alone | Small | Compare moves, spills, dependencies and features. Preserve signs and rounding across fused forms. |
| 40 | Scalar and memory catalogue entries | Low alone | Small | Inspect compiler-generated tails and ABI behavior. Test error exits and boundaries, including paths outside inline assembly. |

## Completing a change

For consumer-only changes follow [consumer acceptance](#private-consumer-trials).
For SIMD.cr use the [verification ladder](TRIAGE.md#verification-ladder)
and matching rows below. Reuse [valid results](#evidence-after-integration).

| Change | Check |
| --- | --- |
| Behavior or dispatch | Add regression and boundary cases. Verify results and selected routes under explicit backends and masks. Exercise the changed operation itself against guard pages. Compare failures with the starting revision. |
| Graph or fragment | Require a valid control and the expected operation-specific failure on the intended target. Run compile probes with `SIMD_SKIP_COMPILE_PROBES` unset or build a separate diagnostic fixture with `--no-codegen`. Run `node tools/kernel-compiler-fragments.mjs --check` for `.crfrag` edits. |
| Scalable code | [Exercise supported widths](#scalable-test-geometry) and inspect emitted instructions. QEMU establishes functional behavior. Reserve speed claims for native execution. |
| x86 assembly or AVX exits | Check [clobbers](../../tools/check-vzeroupper-clobbers.py) for x86 assembly and [Win64 epilogues](../../tools/check-Win64-epilogues.py) for changed AVX exits. |
| New top-level spec | Register it in [the partitions](../../tools/spec-partitions.txt) and run `bash tools/verify-spec-inventory.sh`. |

### Scalable test geometry

For scalable code, run the affected specs at all five widths with
`SIMD_SVE_VL="128 256 512 1024 2048" tools/SVE-spec.sh`. Record both
[observed lengths](../../tools/check-SVE-lengths.cr) and active feature masks.
Run affected compile diagnostics separately when the [runner](../../tools/SVE-spec.sh)
disables them.

The runner matches SME to SVE by default. If a change could confuse the
two lengths, set `SIMD_SME_VL` independently. Exercise the affected
operation with both unequal pairs below. Both variables use bits.
Substitute the affected specs for other operations.

For SME paths or shared detection changes, repeat the [affected checks](#evidence-after-integration),
including D1’s same-thread transitions for live width and D2’s caller-state
checks for ZA eligibility. Reuse unchanged matrix evidence for isolated
FP16 or SVE work.

```sh
SIMD_SVE_VL=128 SIMD_SME_VL=512 tools/SVE-spec.sh spec/linear-algebra_spec.cr spec/quantization_spec.cr
SIMD_SVE_VL=512 SIMD_SME_VL=128 tools/SVE-spec.sh spec/linear-algebra_spec.cr spec/quantization_spec.cr
```

### Selection and completion

**Automatic dispatch.** Compare native release builds at short, boundary,
tail-heavy and long sizes. Alternate order and include public-call and
temporary buffer costs. If performance regresses or is inconclusive, keep
the prior correct `Auto` route for those cases. Start new operations on
a verified portable path. Judge explicit support separately.

**Report each selected ID separately.**

- **Scope.** Give the tested revision or patch, delivered subset, types,
  contract, selected route and fallback.
- **Evidence.** Identify checks, results and evidence locations. Separate
  compilation, cross-compilation, emulation and native execution. List
  failures, skipped cases and unverified targets. An empty test selection
  leaves the claim open.
- **Decision.** Enable only contract-correct paths. If a required check
  fails or cannot run, identify the failure or missing prerequisite, keep
  that claim open and continue independent work. Close the milestone when
  its checks and the owning repository’s integration requirements pass.
  Apply [SIMD.cr completion](TRIAGE.md#definition-of-done-for-any-change-here)
  to library changes. Close a full ID only when all its criteria pass.

## Evidence behind the plan

The December 2026 inventory captured inline assembly across 155 specs at
`6f47323`. It records appearances in that sample. A compiler can emit
vector instructions without an inline assembly name, and an operation
can require a composition of instructions. All 20 Arm Scalar routes in a
176-signature sample had vector loops in separate LLVM 23 Linux Arm64
release builds. Inspect emitted code and operation contracts before
calling something missing.

| Counting unit | Result |
| --- | --- |
| Feature and encoding rows | 2,167 of 3,026 rows were unseen. Among those, 294 shared a mnemonic with an observed row on the same architecture. |
| Names within each primary scope | 331 x86 vector, 106 baseline NEON, 449 SVE/SVE2 and 108 SME/SME2, totaling 994. Of these, 89 were observed elsewhere on the same architecture. Arm FP16 is a separate extension. |
| Exact architecture and mnemonic pairs | The 994 entries give 900 distinct pairs. After excluding names seen elsewhere on the architecture, 825 remain. |

For example, shipping kernels use `LD1W` and `ST1W`. A missing encoding
can still be useful. Keep the catalogue separate from the assessment of
what programmers can express, including [43–49](#additional-operations).

The local archives are optional. `2026-12-21-capability-priorities.OW2HpaDm.zip`
contains the original catalogue, decisions and a consumer compatibility
probe. `2026-12-21-capability-Claude-review.M5fZNL9B.zip`
contains the reviewed plan, scratch comparisons, probes and public FP16
timings. `2026-12-22-SIMD-parallel-plan/` contains the split trial patches,
route observations, tier failures and replay instructions. Earlier width
assumptions and software-tail timings in the archives are historical.
Use the geometry and hardware remainder specified here.

The local archive `2026-12-22-SIMD-implementation.E7yfzzrs.zip` contains
the pre-commit inputs, checks and measurements for D1–D3, 06, 08 and 12.
Its SHA-256 is `9ab819e1518dea7db9ba6cabe2977e29be0bbdd2afc36de84b0538a9f62f849d`.
Of the 58 paths in `integrated/SHA256SUMS`, 57 match `b12569e` byte for
byte. Only table spacing and dividers in `docs/ARCHITECTURE.md` differ.
Use `checks/README.md` for replay and `bench/README.md` for timing methods.
The [handoff](TRIAGE.md#first-wave-verification) summarizes local coverage.

For the second wave, `2026-12-22-capability-review.Y7rw6N4u/` contains the
baseline FP16, guard and dependency probes. `2026-12-22-Gemini-followup.yYgYcgJH/`
records x86 expansion and consumer partition discovery. At `b12569e` the
family summary lists SSE4.1 for a fused channel graph before the parser
rejects Float32 lane syntax. These probes establish the starting behavior.
The local archive `2026-12-22-wave2.6wxlyliS/` contains the second-wave
patches and checks. See `09/` for guarded channel tests and vector
execution, `21/` for the FP16 policy comparison, `29/` for the standalone
transpose, `consumer/` for consumer trials and `checks/` for integration.
