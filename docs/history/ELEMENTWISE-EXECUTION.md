# Elementwise qualification procedure after IA1.12

> **Archived on 24 December 2026. This page is a record, not current advice.** The work is finished. The two optimizations it held back are in [PLAN.md](../PLAN.md#held-and-deferred).

**Starting revision** `6c19427e5876ed7c00a54367d3919d7b0e4eb896` · 2026-12-12

**Historical procedure.** IA1.12 passed [hosted verification](https://github.com/Shaardvarked/SIMD.cr/actions/runs/49057512244).
The [qualification report](../reviews/elementwise-followups/README.md) records
the integrated Windows unwind fix and the holds on NEON multiplication and
reduced Win64 register saves. The steps below reproduce the original
[revision 5](ELEMENTWISE-FOLLOWUPS.md) trials from the
[baseline checks](../reviews/2026-12-12-elementwise-preflight.md).
See the [work queue](TRIAGE.md) for current priorities.

## Work order

| Step | Deliverable | Requires | Completion test |
| --- | --- | --- | --- |
| 1 | Windows unwind test and baseline report | Current source, then Windows x64 | Classify each exit. Isolate any correctness fix from optimization. |
| 2 | Reproducible benchmark comparisons | Current source | Reject deliberately invalid runs and replay historical results. |
| 3 | ADV-1 two-vector trial | Step 2 for timing | Decide both types together on Apple Silicon and native Linux ARM64. |
| 4 | IA1.6 compiler-managed cleanup trials | Step 1 for correctness, step 2 for timing | Decide AVX2 and AVX-512 separately on capable Windows x64 hosts. |
| 5 | Decision record for each change | Results for that change | Recheck the exact proposed source and record Pass or Hold. |

Start with the Windows **test** because the concern exists in production.
While waiting for a Windows runner, continue steps 2 and 3. Keep the
optimization order from the design. A missing host holds only the decision
that needs it. Finish each change separately so that a failed trial can be
discarded without losing tests or an ABI fix.

## 1. Establish Windows unwind correctness

**First deliverable.** Add `tools/elementwise/check-Win64-unwind.py` and
`test-Win64-unwind.py` beside the existing compiler checks. Add the
native helper under `tools/probes/Win64-unwind/`. Start with AVX2
Float32 add from [code-generation.cr](../../tools/elementwise/code-generation.cr) and
AVX2 `count_byte` from [adjacent.cr](../../tools/elementwise/adjacent.cr).
Both returned through `popq %rsi`, `vzeroupper`, `retq` in the baseline
builds. Include a valid framed return and a frameless leaf as controls.

1. Generate a per-compiler inventory keyed by probe, signature, exit and
   instruction offset. Use LLVM 15 and 23 first. Map the object code to
   unwind entries, stack depth, frame register, saved slots and tail jumps.
   Compare against [Microsoft's epilog rules](https://learn.microsoft.com/en-us/cpp/build/prolog-and-epilog?view=msvc-170#epilog-code).
   Reject a displaced reload, an early save directive and an unrecognized exit.
2. On Windows x64, build and link the probes with a native test helper.
   Retain the tested functions and match the final image to its link map
   and disassembly. Derive test stacks and register states by following
   machine instructions from a known caller frame independently of the
   unwind records. Give saved registers distinct values. Verify the helper
   detects a deliberately incorrect expected caller. Report the image,
   function, exit, instruction offset, expected state and recovered state
   for the first mismatch, then retain a count for every remaining boundary.
3. At every teardown boundary, including cleanup, return and tail transfer,
   use the linked address with [RtlLookupFunctionEntry](https://learn.microsoft.com/en-us/windows/win32/api/winnt/nf-winnt-rtllookupfunctionentry)
   and [RtlVirtualUnwind](https://learn.microsoft.com/en-us/windows/win32/api/winnt/nf-winnt-rtlvirtualunwind)
   on a fresh copy of the context. Compare recovered RIP, RSP, nonvolatile
   integer registers and the low 128 bits of XMM6–15 with the caller.
   Validate frameless leaves separately. A missing entry for a framed
   function fails the test.
4. Expand to both inventories, keeping the 149 AVX2 and 66 AVX-512
   elementwise kernels separate from the 14 AVX2 and three AVX-512
   adjacent kernels. Reconcile every skipped or missing path. Add a
   dedicated correctness step to [native-win64](../../.github/workflows/CI.yml)
   that publishes per-boundary results, the image hash and toolchain.
   Record actual execution of each ISA separately from context simulation.

**Decision.** Report static violations, native mismatches and missing
coverage separately. Even a successful native sample leaves an invalid
epilog open. For a failure, reduce it to one function and boundary, add
a regression test and evaluate a correctness-only change that places
cleanup before teardown while preserving register declarations. Recheck
both probes. Keep any unresolved tier on hold. Use the corrected revision
as the comparison base if a fix lands.

## 2. Make the benchmark comparison reproducible

Change [pilot.py](../../tools/elementwise/pilot.py),
[pilot.cr](../../tools/elementwise/pilot.cr) and
[replay.py](../../tools/elementwise/replay.py) together. Version the new
format and keep the [historical control results](../reviews/elementwise-p0/README.md)
replayable. The current worker assumes Auto, the driver requires equal
routes and injection targets only `add 8 8 default`.

- Declare the grid and expected routes before timing. Bind each side to
  its source and worker hashes, compiler, flags, CPU, mask and effective
  features. Identify cases by operation, type, length, offset, backend,
  call form and shift or rotate count. Check dispatch against the declaration
  before timing. On Windows build, hash and run the same `pilot.exe`.
- Extend [test-pilot.py](../../tools/elementwise/test-pilot.py) with valid
  base/base, base/candidate and candidate/candidate pairs. Accept Scalar
  to NEON only when declared. Reject wrong masks, both sides falling back
  unexpectedly, changed counts, mismatched source or schedule, missing
  controls and duplicate samples even after row reordering or renaming.
- Recompute the two-run decision from raw rows. Test a balanced pass, a
  biased control and the [order and duration reversals](ELEMENTWISE-FOLLOWUPS.md#check-for-order-and-duration-effects).
  Resample whole restarts within builds with the same draws for each
  grouping. Confirm that replay reaches the same verdict as collection.

**Exit test.** Run `python3 -I -m unittest discover -s tools/elementwise`,
replay prior data and smoke-test each new native case before collecting
qualification data. Store host details, route declarations and the frozen
schedule alongside the raw rows. A successful pilot alone cannot approve a change.

## 3. ADV-1 on ARM64

1. Extend the [direct spec](../../spec/elementwise-direct_spec.cr) to count
   guarded NEON calls for each type and change the two multiply rows in
   the [tier oracle](../../spec/explicit-tier_spec.cr) to allow NEON at four
   elements. Establish that a missing kernel or missing handoff fails.
2. Forward an optional unroll argument from
   [neon_binary_kernel](../../src/SIMD/backends/ARM/NEON/numeric.cr) to
   [neon_loops](../../src/SIMD/backends/ARM/NEON.cr). The loop already accepts
   two or four. Default to four and select two only for Int32 and UInt32
   multiply. Preserve low 32 bits, safe overlapping final loads and the
   bounded tail. Change [dispatch](../../src/SIMD/operations/packed-integer.cr) and
   its trace together. Leave x86 unchanged.
3. Run the [focused commands](../reviews/2026-12-12-elementwise-preflight.md#arm64-specs)
   on both native hosts. Require direct execution for both types when
   enabled. Cover lengths 0–65, overflow, five alias layouts, guard pages
   and separate byte offsets 0, 1, 3 and 7. Check omitted and runtime Auto,
   explicit NEON and supported SVE including empty slices. Use a native
   SVE-capable host for the SVE check. With NEON or
   all features disabled, require Scalar Auto and explicit rejection.
4. Extend [check-code-generation.py](../../tools/elementwise/check-code-generation.py) to
   follow both eligible branches through optimized IR to the handwritten
   block, including outlined calls. Verify the linked caller. Removing
   the handoff while leaving the trace intact must fail.

**Timing.** Run the [12 lengths](ELEMENTWISE-FOLLOWUPS.md#adv-1-neon-32-bit-multiply)
with omitted Auto, disjoint inputs and destination offsets +0 and +8.
That is 48 public cases per host per run. Require a gain at four elements
for both types and offsets on both hosts. Protect 1, 2, 3 and 16,384.
If short calls regress, evaluate an outlined variant separately with fresh
controls. Keep both types on checked Scalar unless the same candidate passes
every required comparison.

## 4. IA1.6 on Windows x64

1. Before changing clobbers, add tests for the [six permitted sites and
   failure cases](ELEMENTWISE-FOLLOWUPS.md#2-evaluate-compiler-managed-cleanup).
   Connect the emitted-code checks to [verify.sh](../../tools/verify.sh)
   and CI. Match the full trial's 217 expanded blocks to 215 functions,
   including both XMM and YMM forms of `xor!` and UInt16 greater-mask.
   Require exact coverage for partial trials. Remove a block or a required
   constraint in a fixture and verify rejection.
2. Trial AVX2 and AVX-512 separately. Remove manual cleanup and narrow
   clobbers together at the chosen sites. Preserve full declarations
   wherever inline cleanup remains. Keep scans and reductions outside
   the optimization. Scope any [checker](../../tools/check-vzeroupper-clobbers.py)
   exception to the verified sites. Reject both premature cleanup of live
   values and missing cleanup on any exit, including cold calls. Retain
   the LLVM 23 disabled-cleanup control.
3. Repeat the [unwind checks](#1-establish-windows-unwind-correctness)
   on each candidate. Also test XMM6–15 preservation across
   actual calls and full-width values live across shifts and rotates inside
   a function. Exercise XMM15 and XMM14. For native default and `-O3`
   builds, omit `--emit`, `--cross-compile` and `--single-module`.
   Inspect cached objects or linked code and record the module count.
   Then check single-module debug, release and release with debug info.
   Cover supported toolchains including
   LLVM 15. Run debug and release on Linux x64, Intel macOS and Windows x64.
4. On native Windows hardware, verify the linked calls then time the
   [Win64 cases](ELEMENTWISE-FOLLOWUPS.md#3-decide-separately-for-each-win64-tier).
   Use disjoint buffers and a +8 byte destination offset. Verify the
   AVX-512 route on both sides. Mask BMI2 and POPCNT separately to exercise
   fallback and exclude those results from AVX-512 timing.

| Trial | Primary explicit Float32 add | Other explicit add lengths | Additional public cases |
| --- | ---: | --- | --- |
| AVX2 | 8 | 9, 16, 32, 64, 16384 | Repeat all six with omitted Auto. Also run explicit UInt32 shift and rotate by 7 and mixed-bound Int32 clamp at 8 and 9. |
| AVX-512 | 16 | 17, 32, 64, 16384 | Repeat all five with omitted Auto. |

Protect the other explicit add lengths. Check that the shift, rotate
and both clamp passes actually process a vector and handle the ninth
lane. Seed below, inside and above bounds in the first vector. If both
tiers pass separately, repeat ABI and timing checks on the combined
source before shipping them together.

## 5. Make and record each decision

Use the [performance rules](ELEMENTWISE-FOLLOWUPS.md#performance-decisions)
outside routine CI. Compare against the immediate production base using
the same worker on both trees. After exploration, freeze the schedule
and run two independent release comparisons with fresh builds. For each
primary case and run, pair the comparison with four controls, equal work
and 5% extra timed B calls on each source. Use three independent build
pairs per comparison and control, equal warm-ups and matched restarts.
Run the full controls before judging gains. ADV-1 has 64 control checks
across the two hosts. Each Windows tier has eight per host.

For each case use the 95% interval for candidate time divided by base
time. Apply the following rules separately by host, type, placement and
tier. Any Hold takes precedence.

| Check | Decision rule |
| --- | --- |
| Evidence | Hold on any missing, skipped, invalid or failed required check. Preserve failed controls and never substitute a successful retry. |
| Controls | Equal-work and normalized injection intervals must include 1 and fit inside [0.96, 1.04]. Raw injection must be wholly above 1. |
| Bias | Hold on [repeatable order or duration effects](ELEMENTWISE-FOLLOWUPS.md#check-for-order-and-duration-effects), even with a favorable pooled estimate. |
| Primary | Both runs must have upper bounds below 1. |
| Protected | Hold if either upper bound exceeds 1.04. |
| All public samples | Hold if both lower bounds exceed 1 for the same case, including intermediate lengths and Auto. |

Write a dated report in `docs/reviews/` with separate rows for baseline
unwinding, ADV-1, AVX2 and AVX-512. Include revisions, commands, native
host and ISA coverage, compiler versions, masks, observed routes, failures,
intervals by run and grouping, and links to relevant CI runs. Retain raw
rows, manifests and machine-code evidence under
`docs/reviews/.local-elementwise/followups/` in new revision-specific
directories. Never overwrite prior trials.

On **Hold**, keep the production path and identify the exact missing check
or regression. On **Pass**, update [benchmarks](BENCHMARKS.md), the
[API table](../API.md) where routing changes and the [changelog](../../CHANGELOG.md).
Run `bash tools/verify.sh` and affected native CI jobs for each implementation
change. Check the executed tiers in the logs. If the final source differs
from the tested subset, repeat the affected qualification before adoption.
