# Follow-ups to the elementwise redesign

> **Archived on 24 December 2026. This page is a record, not current advice.** The work is finished. The two optimizations it held back are in [PLAN.md](../PLAN.md#held-and-deferred).

**Design proposal · Revision 5 · Baseline `e47410d` · 2026-12-12**

**Historical proposal.** The [qualification procedure](ELEMENTWISE-EXECUTION.md)
applied these rules at `6c19427`. The [report](../reviews/elementwise-followups/README.md)
records the Windows fix and the holds on ADV-1 and IA1.6. See the
[work queue](TRIAGE.md) for current priorities.

| Follow-up | Work | Acceptance |
| --- | --- | --- |
| [IA1.12](#ia112-alignment-and-feature-pinning) | Fix caller access, then pin x86 features | Public access and AVX2 checks pass, with no new or worsened Win64 unwind violations |
| [ADV-1](#adv-1-neon-32-bit-multiply) | Test two-vector multiply against checked Scalar | Both types qualify together on both ARM64 hosts |
| [IA1.6](#ia16-win64-register-saves) | Resolve Win64 unwind concerns before optimizing | Qualify AVX2 and AVX-512 separately |

For each implementation change, run `bash tools/verify.sh` from the
repository root and the affected native CI jobs. Correctness and ABI
checks take precedence over [performance](#performance-decisions).
IA1.12 needs no timing. See the [implementation record](ELEMENTWISE-PLAN.md),
[first audit](../reviews/2026-12-12-elementwise-followups-audit.md) and
[Revision 3 audit](../reviews/2026-12-12-elementwise-followups-r3-audit.md)
for prior evidence. Qualify each new candidate on its own results.

## IA1.12 Alignment and feature pinning

**Implemented locally.** The [verification record](../reviews/2026-12-12-ia112.md)
lists the compiler and runtime checks, the LLVM 20 scanner fix and the
remaining native checks.

### 1. Fix caller access

Follow caller buffers through validation, vector code, tails and Scalar
fallbacks. Check ranges and output writability before using
[`Unaligned.load` and `store`](../../src/SIMD/runtime/unaligned.cr).
Unary and binary `transform` accept a distinct output type. Index each
pointer in its own element type.

| Public transforms | Paths | Required behavior |
| --- | --- | --- |
| `mul_widened`, Int16 → Int32 and UInt16 → UInt32 | [Scalar](../../src/SIMD/operations/packed-integer.cr) and [SSE2/AVX2 tails](../../src/SIMD/backends/x86/packed-integer.cr) | Widen before multiplying. Inputs may overlap each other. Reject output overlap with either. |
| `narrow_saturating`, Int16 → Int8 and UInt16 → UInt8 | Scalar and SSE2/AVX2 tails, including the unsigned batch remainder | Clamp to the output range in input order. Reject any source/output overlap. |
| `pack_mask_u16` | [Scalar](../../src/SIMD/operations/packed-masks.cr), [x86](../../src/SIMD/backends/x86/packed-codec.cr) and [NEON](../../src/SIMD/backends/ARM/NEON/packed-masks.cr) validation and packing tails | Check backend, shape, writability and overlap, then trace once when enabled. Validate all lanes as zero or `0xffff` before writing. Pack low bit first and clear unused bits. |
| `unpack_mask_u16` and `select_mask_packed_u16` | Scalar, including explicit backend calls | Reject bad padding and packed/output overlap. Selection allows exact alias with either data input and rejects partial overlap. Emit no trace. |

Extend the [edge cases](../../spec/API-edge-cases_spec.cr) with byte fixtures,
aligned copies and independent reference arithmetic.

- Test empty slices, lengths immediately below, at and above 8, 16, 32
  and 128, and UInt16 narrowing at 161 (128 + 32 + 1). For these lengths
  offset each independent buffer by 1, 3 and 7 bytes and check surrounding
  sentinel bytes. Exact aliases share an offset. In separate fixtures,
  place each buffer end against a [guard page](../../spec/support/guard-page.cr).
  A whole number of multi-byte lanes ending there starts aligned.
- Cover extrema, read-only views, legal aliases and rejected overlaps.
  Check error order, messages, traces and unchanged output on rejection.
  With tracing enabled, a bad final `pack_mask_u16` lane raises after one event.
- At odd addresses, check [floating sums](../../src/SIMD/operations/floating-point-sum.cr)
  bitwise except for NaN payloads. Accumulate element `i` in input order
  into partial `i % 32` for Float32 or `i % 16` for Float64, then fold
  the 128-byte block pairwise.
- Check the [Int16 widened sum](../../src/SIMD/operations/shift-reduce.cr) against
  an Int64 reference at odd addresses with extrema and mixed signs.
  Test one lane below, at and above 262,144. Add 262,176 for the first
  full [AVX2 restart](../../src/SIMD/backends/x86/shift-reduce.cr)
  and 262,193 for another 16 lanes plus a scalar tail. Use byte buffers
  for these lengths. They exceed the guard helper's two writable pages.

### 2. Verify public access, then pin the AVX2 functions

Build the [separate probe](../../tools/elementwise/adjacent.cr) modeled on
the [compile-only consumer](../../tools/elementwise/code-generation.cr).
Use raw pointers of unknown alignment, runtime lengths and a runtime
backend. Keep results observable. Check these inventories independently
by signature, even though both total 14.

| Family | Public wrappers | AVX2 functions |
| --- | --- | --- |
| Widen and narrow | 4 transforms above | 4 corresponding kernels |
| UInt16 masks | 3 transforms above | 2 kernels, `pack_mask_u16` and `validate_mask_lanes!` |
| Reductions | 2 float sums and 2 widened sums | 2 [`sum_avx2`](../../src/SIMD/backends/x86/AVX2/numeric.cr) and 2 `sum_widened` (`Bytes` and Int16) |
| `Bytes` scans | `find_byte`, `count_byte`, `first_non_ascii` | [3 scan kernels](../../src/SIMD/backends/x86/AVX2.cr) plus [`short_count_byte_popcnt`](../../src/SIMD/backends/x86/AVX2/short-byte-search.cr) |

1. **Alignment.** Inspect optimized x86-64 and AArch64 IR and inline assembly.
   Follow derived pointers through public validators, Scalar consumers
   and outlined callees including `Indexable#[]`. Require `align 1` on
   caller loads, stores and caller operands of memory intrinsics. Allow
   natural alignment on local float scratch. Reject unknown pointer
   handoffs. Verify that a typed tail read and an outlined validator
   loading UInt16 with `align 2` each fail the check.
2. **Features.** Set `cpu: "x86-64"` and `+avx2` on all 14 functions.
   Only the short helper adds `+popcnt` (`+avx2,+popcnt`). Check generic
   x86-64, `--mattr=+popcnt` and `--mcpu=x86-64-v3 --mattr=-avx2`. Verify
   pins, instructions and calls recursively through hot helpers. Account
   for short SSE2 handoffs and cold errors. Reject missing overloads,
   missing pins and unclassified calls. Apply [runtime requirements](../API.md#backend-tiers--the-explicit-backend-rule)
   to hand kernels. Plain Crystal helpers may use the build CPU's features
   (e.g. BMI2 on v3). Verify the generic build works without them.
3. **POPCNT.** On AVX2 + POPCNT hardware, test `count_byte` under Auto and
   explicit AVX2 at 31, 32, 63 and 64 bytes. Expect short-helper entries
   of 0, 1, 1 and 0 per call respectively. In a fresh process with
   `SIMD_DISABLE_FEATURES=popcnt` expect all zeros. Instrument entry or
   prove the length and feature guards dominate the call in IR. Removing
   `&& CPU.popcnt?` must fail even if results and traces match. Exclude the three
   [AVX-512 scans](../../src/SIMD/backends/x86/AVX-512/byte-search.cr) from
   the AVX2 inventory. Pin their CPU to `x86-64` and preserve their
   separate feature requirements and runtime checks.
4. **Regression checks.** Run affected specs with Auto and each supported
   explicit tier. Repeat with `SIMD_DISABLE_FEATURES=all`. Check unsupported
   requests, results, errors and traces. Add the probe and negative tests
   to [verification](../../tools/verify.sh) alongside the unchanged
   [176-signature inventory](../../tools/elementwise/check-code-generation.py).

### 3. Compare Win64 unwind behavior

Build the same 14 public wrappers against the immediate base and the
candidate with LLVM 15 and 23. Use `--cross-compile --target x86_64-pc-windows-msvc`
and `--single-module --release --no-debug --emit asm,llvm-ir`. On each
COFF object, match `llvm-objdump -d --no-show-raw-insn` to
`llvm-readobj --unwind`. Use step 1 of the [Win64 checks](#1-check-the-baseline-and-each-proposed-variant)
to identify violations at every exit of the 14 AVX2 functions.

Compare by compiler, signature and exit. The [baseline audit](../reviews/2026-12-12-elementwise-followups-r3-audit.md#major--the-win64-unwind-check-also-applies-to-ia112)
found cleanup after stack restoration in all 14 functions on both compilers.
Match exits by path and compare the stack and saved-register state at
each teardown instruction. Hold IA1.12 for a new affected path or
instruction boundary, a new frame or register mismatch, or an incomplete
comparison, even if the function count stays at 14. Record unchanged
violations for native testing. IA1.12 can proceed with those recorded.
Leave cleanup and source-checker rules intact for these 14 functions.

## ADV-1 NEON 32-bit multiply

Keep checked Scalar until both types qualify.

Forward an optional unroll count from [`neon_binary_kernel`](../../src/SIMD/backends/ARM/NEON/numeric.cr)
to [`neon_loops`](../../src/SIMD/backends/ARM/NEON.cr). Default to four.
Use two only for `mul(Int32)` and `mul(UInt32)`. Keep the low 32 bits.
Load the overlapping final vector before conflicting stores and keep
the bounded wrapping tail for explicit short calls.

Check [ARM64 dispatch](../../src/SIMD/operations/packed-integer.cr) for both
omitted and runtime Auto. Verify [SVE mapping](../../src/SIMD/core.cr) on a
capable host. Leave x86 dispatch unchanged.

| Request | Current path | Candidate path |
| --- | --- | --- |
| Unsupported explicit backend | Raise before argument checks | Same error |
| Supported explicit NEON or SVE, including zero length | Scalar | NEON family |
| Auto with NEON and at least four lanes | Scalar | NEON |
| Remaining Auto cases and explicit Scalar | Scalar | Scalar |

1. Update the [tier oracle](../../spec/explicit-tier_spec.cr) for both 32-bit
   multiply types. Remove `neon: false` from their row, keeping
   `byte_search_rungs(4, tier2: sse41)`. In the [direct spec](../../spec/elementwise-direct_spec.cr)
   add `SIMD::ARM::NEON.mul` for each type under `flag?(:aarch64)` and
   `SIMD::CPU.features.neon?`. The [general guard suite](../../spec/support/elementwise-guard.cr)
   delegates both types to this spec.
2. Run both specs on ARM64 in debug and release. With NEON enabled,
   count direct calls per type and fail if either count is zero. Cover
   lengths 0–65, overflow and all five alias partitions. Exercise
   offsets 0, 1, 3 and 7 bytes separately from the guard-page cases.
   Repeat in fresh processes with `SIMD_DISABLE_FEATURES=neon` and
   `SIMD_DISABLE_FEATURES=all`. In those runs skip direct NEON calls and
   verify public Auto uses Scalar and explicit NEON and SVE raise.
3. In the [compiler check](../../tools/elementwise/check-code-generation.py), follow
   each public wrapper's eligible branch through optimized IR to the
   hand-written assembly, inline or outlined. Verify a full-vector call
   and its dispatch event. Deleting the handoff while retaining the trace
   must fail. Scalar can also emit `mul.4s`. Inspect the linked caller.
   If short calls regress, try an out-of-line kernel separately.

On Apple Silicon and native Linux ARM64, apply the [performance rules](#performance-decisions)
for each type at destination offsets +0 and +8 bytes. Use disjoint
buffers and omitted Auto. Keep the four-element floor. Update the
[API row](../API.md) if accepted.

| Role | Lengths in elements |
| --- | --- |
| Primary | 4 |
| Protected | `1, 2, 3, 16384` |
| Additional public samples | `5, 8, 9, 16, 33, 255, 1024` |

## IA1.6 Win64 register saves

**Hold the optimization until unwind correctness is established.** The
[audit](../reviews/2026-12-12-elementwise-followups-audit.md#ia16--win64-cleanup-and-unwinding)
found `vzeroupper` after stack restoration on both the baseline and
prototype with LLVM 15 and 23. Native unwind failure remains unconfirmed.

### 1. Check the baseline and each proposed variant

1. **Static checks.** Match disassembly to `.pdata` and `.xdata`. Check
   prologue offsets, stack adjustments, frame pointer, nonvolatile writes,
   spill and reload slots and every exit. Distinguish frameless leaves. Apply
   [Win64 epilog rules](https://learn.microsoft.com/en-us/cpp/build/prolog-and-epilog?view=msvc-170#epilog-code)
   with and without frame pointers. Reject `pop RSI`, `vzeroupper`, `ret`.
2. **Native checks.** On Windows x64, test each teardown instruction
   boundary of framed functions, including cleanup and return.
   Call [RtlVirtualUnwind](https://learn.microsoft.com/en-us/windows/win32/api/winnt/nf-winnt-rtlvirtualunwind)
   on a copy of each context. Compare recovered RIP, RSP and nonvolatile
   registers with the known caller frame.
3. Track and resolve baseline failures separately. If an ABI fix lands,
   compare performance against that revision. Hold any tier with an
   unresolved ABI check.

### 2. Evaluate compiler-managed cleanup

Where inline `vzeroupper` remains, retain full clobbers. Remove manual
cleanup and narrow clobbers together only at the six sites below.
Leave scans, reductions and unrelated blocks unchanged.

- [AVX2 numeric](../../src/SIMD/backends/x86/AVX2/numeric.cr) — `elementwise_loops`,
  `stream_loops` and UInt16 `greater_mask_avx2`.
- [AVX2 `xor!`](../../src/SIMD/backends/x86/AVX2.cr),
  [AVX2 `first_invalid_clamp_bound`](../../src/SIMD/backends/x86/range-arithmetic.cr)
  and [AVX-512 `elementwise_kernel`](../../src/SIMD/backends/x86/AVX-512/numeric.cr).

Before granting [source-checker](../../tools/check-vzeroupper-clobbers.py)
exceptions, run the emitted-code checks in verification and CI. Reject
every negative fixture. Test partial rollouts and reject exemptions
outside the selected sites.

| Check | Verify | Negative fixture |
| --- | --- | --- |
| Expansion | Match signatures and sites in the [consumer](../../tools/elementwise/code-generation.cr). The full trial has 217 blocks in 149 AVX2 and 66 AVX-512 functions. `xor!` and UInt16 `greater_mask_avx2` each have XMM and YMM blocks. | Remove an XMM block, clobber, flags, memory, volatility or early-clobber constraint. |
| Liveness | Check widths, aliases, masks, folded operands and scratch registers. Verify use of a live full-width value after the block in the same function. Exercise shifts with XMM15 and rotates with XMM14 too. | Omit the XMM15 clobber in a shift or insert cleanup before `vaddps` consumes its inputs. |
| Control flow | After wide use, clean up after the last live value and before calls, returns, tail jumps and legacy SSE transitions. Include cold clamp paths. Reject unknown transfers. | Write a wide register after final cleanup or omit cleanup on an exception path. Keep the LLVM 23 control with cleanup disabled. |
| Win64 ABI | Independently seed and compare low 128 bits of XMM6–15 across calls. Passing this check can still hide corruption of YMM15 inside a function. | Delete a reload, change a slot, move an unwind directive before the save or introduce an unsaved compiler-generated XMM write. |

Cover supported x86 toolchains including LLVM 15.

- For multi-module coverage, inspect native default and `-O3` cache objects
  or linked code. Omit `--single-module`, `--cross-compile` and `--emit`.
  Record module counts. [Crystal 1.22.1 release](https://github.com/crystal-lang/crystal/blob/1.22.1/src/compiler/crystal/compiler.cr#L280-L286)
  and [cross-compilation or emission](https://github.com/crystal-lang/crystal/blob/1.22.1/src/compiler/crystal/compiler.cr#L362-L365)
  force one module.
- Check single-module debug, `--release` and `--release --debug` separately.
  Run affected kernels in debug and release on native Linux, Intel Mac
  and Windows x64. Record executed and skipped tiers.

### 3. Decide separately for each Win64 tier

On capable native Windows hardware, time public Float32 add with disjoint
buffers, a constant explicit backend and destination offset +8 bytes.

| Tier | Primary length | Protected lengths in Float32 elements |
| --- | ---: | --- |
| AVX2 | 8 | `9, 16, 32, 64, 16384` |
| AVX-512 | 16 | `17, 32, 64, 16384` |

Count the AVX-512 64-byte case once as primary. Require the requested
kernel on both sides. Mask BMI2 and POPCNT separately and verify that
the [AVX2 fallback](../../src/SIMD/runtime/CPU.cr) is excluded from AVX-512
timings. Repeat each add length with omitted Auto as a separate public
regression sample. Record the actual route on each side. Only explicit
calls on the requested tier can qualify its primary target.

For AVX2 include **six additional public regression samples** in both
runs. Test each row at 8 and 9 elements with constant explicit AVX2,
disjoint buffers and destination offset +8 bytes. On each side verify
one full YMM iteration and, at 9, processing of the remaining lane.

| Public operation | Inputs | Verify before timing |
| --- | --- | --- |
| [`shift_left`](../../src/SIMD/operations/shift-reduce.cr) | UInt32, count `7_u32` | XMM15 holds the shift count |
| [`rotate_left`](../../src/SIMD/backends/x86/shift-reduce.cr) | UInt32, count `7_u32` | XMM15 and XMM14 hold 7 and 25 |
| [`clamp`](../../src/SIMD/backends/x86/range-arithmetic.cr) | Int32, valid varying bounds | Both `first_invalid_clamp_bound` and the clamp kernel process a full vector |

For clamp, the [worker's seed of 42](../../tools/elementwise/pilot.cr) first
exceeds the upper bound at index 8, outside the first vector. On both
sides set the first three values to `low[0] - 1`, `low[1] + 1` and
`high[2] + 1` before computing the reference. Verify below, strictly
inside and above the bounds in the first eight lanes before timing.

Check the linked code against the actual arguments. A trace alone can
report AVX2 without vector arithmetic. Use direct timings to explain
public results. Recheck ABI and [performance](#performance-decisions)
on the exact subset proposed for shipment.

## Performance decisions

Compare the final optimization with its immediate production base.
Keep native timing outside routine correctness CI.

1. **Before collecting data**, extend the pilot beyond `add 8 8 default`.
   Version the [driver](../../tools/elementwise/pilot.py), [worker](../../tools/elementwise/pilot.cr)
   and [replay](../../tools/elementwise/replay.py) together. Preserve historical
   replay. On Windows build, hash and run the same `pilot.exe`.
2. **Declare routes per side.** Bind each expected kernel to the source
   fingerprint, operation, type, length, placement, requested backend,
   call form, architecture and effective features. Include the shift or
   rotate count in the case identity, worker input, raw rows and replay.
   Check traced events before timing. Test base/base, base/candidate and
   candidate/candidate. Reject missing cases, changed counts, mismatched
   masks, build modes, flags, host labels or unexpected routes in replay,
   even if both sides fell back.
3. **Set the schedule after exploration.** Use two independent release
   comparisons with fresh builds under the [paired protocol](ELEMENTWISE-PLAN.md#reproducing-measurements).
   Keep debug separate. For each run and primary target, run both
   [controls](../reviews/elementwise-p0/README.md) on each source. Match host,
   compiler, flags, placement, order, durations and restart count. Use
   three independent build pairs of the same source and route per control.
   Compare equal work, then exactly 5% more timed calls on side B.
   Check actual counts and keep warm-up counts equal.
4. **Test the full control schedule before judging gains.** ADV-1 has
   64 pooled parity checks (2 hosts × 2 types × 2 offsets × 2 sources
   × 2 runs × 2 controls). A single successful pilot cannot establish
   feasibility. Report failures and hold the affected change or tier.
   Never replace individual failed controls with successful retries.

   For both equal work and injection normalized per actual call, require
   `0.96 ≤ lower ≤ 1 ≤ upper ≤ 1.04` for the pooled 95% interval.
   The raw injected interval must lie wholly above 1.
   Reject the [biased control](../reviews/2026-12-12-elementwise-followups-audit.md#shared-performance-decision)
   at 0.98 even though its raw injected ratio is 1.029.
5. **Replay the decision as a unit.** For each host and primary target,
   require two runs, each with one base/candidate comparison and four
   matching controls (two sources × two kinds). Match both runs to the
   declared source pair, routes, cases and schedule. Reject missing or
   duplicate observations and controls from a different configuration or
   source. Reject the same complete timing sample under two run IDs by
   comparing parsed rows in canonical order. Independent builds can
   produce identical binaries.

### Check for order and duration effects

Within each restart, take the median B/A ratio for each scheduled
combination of order (AB or BA) and duration. Also take the median of
those medians for each order across durations and for each duration
across orders. Use each distinct grouping once. Compute its 95% interval
with the same bootstrap draws of builds and whole restarts as the pooled
interval. Compare like groups across runs.

- **Controls.** Hold if both lower bounds exceed 1.04 or both upper
  bounds fall below 0.96 for the same source and control kind. Use
  per-call ratios for injection.
- **Public samples.** Hold if both candidate/base lower bounds exceed
  1.04 for any such pair, even when the pooled estimate shows a gain.

In driver and replay tests, isolate each [biased control](../reviews/2026-12-12-elementwise-followups-r3-audit.md#major--pooling-hides-a-repeatable-order-effect)
across both runs. With balanced controls, require **Hold** for both
candidate fixtures below. Repeat with order and duration interchanged.

| AB across both durations | BA by duration, run 1 | BA by duration, run 2 | Pooled | BA alone |
| --- | --- | --- | ---: | ---: |
| 0.90, 0.90 | 1.06, 1.06 | 1.06, 1.06 | 0.98 | 1.06 |
| 0.90, 0.90 | 1.14, 1.02 | 1.02, 1.14 | 0.96 | 1.08 |

### Decide from both runs

Apply these additional rules to the pooled 95% intervals for **the same
case**. Keep hosts, types, offsets and tiers separate. Any hold overrides
a gain.

| Scope | Hold the affected change or tier if |
| --- | --- |
| Required evidence | A check or control failed, or required evidence is missing or invalid. |
| Any sampled public case, including intermediate lengths | Both lower bounds exceed 1, confirming a regression of any size. |
| Protected length | Either upper bound exceeds 1.04, even if the interval contains 1. The proposed 4% limit applies to uncertainty. |
| Primary target | Either upper bound reaches or exceeds 1. Both runs must show a gain. |

## Report the result

For an implementation decision, report each requested item separately.
Split IA1.6 by tier. If only a review was requested, identify unmet
conditions and distinguish prior evidence from checks run during review.

- **Pass** when all required checks pass and no hold condition applies.
- **Hold** otherwise. Keep the production path. Name failed checks,
  unresolved results and missing evidence. Treat empty or skipped
  required checks as missing.

Include exact revisions, commands, compiler, CPU, flags, masks, route pairs,
checks run and coverage gaps. For optimizations include ratios and
intervals for both runs, pooled and by order and duration. List failed
controls and individual uncertain cases.

## Prior evidence

The [audit](../reviews/2026-12-12-elementwise-followups-audit.md#adv-1--neon-32-bit-multiplication)
replayed 132 cases. It tested two-vector correctness separately.

- **ARM64.** The four-vector trial grew the UInt32 caller frame from 48
  to 64 bytes. On M5 Pro with Crystal 1.22.1 and LLVM 23.1.4, the second
  release run used three build pairs and 11 restarts per pair. Omitted
  Auto ratios across both types and +0/+8 byte offsets were 1.107–1.326
  at 1–2 elements, 1.070–1.123 at 3, 0.770–0.777 at 4 and 1.065–1.101
  at 16,384. The first run omitted 1–2 and agreed in direction at the
  other lengths shown.
- **Win64.** Static XMM saves fell from 2,150 to 173 on LLVM 15 and 23.
  Moving cleanup before teardown with the LLVM intrinsic restored all
  2,150 saves. Disabling the LLVM 23 cleanup pass left all 215 functions
  missing cleanup on at least one exit. Native latency remains unknown.

The local archive under `docs/reviews/.local-elementwise/followups/` contains
`design-r1.md`, `design-r3.md`, `design-r4.md`, `neon-mul32/` and `win64-vzeroupper/`.
