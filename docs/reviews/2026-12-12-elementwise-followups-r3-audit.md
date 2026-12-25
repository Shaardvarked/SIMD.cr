# Elementwise follow-ups review, Revision 3

Two reviewers checked the [design](../history/ELEMENTWISE-FOLLOWUPS.md) against
`e47410d`. Line numbers refer to design blob
`87d0efd8c56b88be27f066863bda779f8bab2637`. The
[earlier audit](2026-12-12-elementwise-followups-audit.md) covers Revision 1.

**Revise the performance decision before using it to approve either
optimization.** IA1.12 can proceed independently. Keep checked Scalar for
ADV-1 pending qualification. Keep the Win64 unwind hold for IA1.6.

## Major — the Win64 unwind check also applies to IA1.12

Lines 61–100 cover 14 AVX2 functions outside the six optimization sites
at lines 147–186. On the unchanged baseline, **all 14** had version 1
unwind records and at least one exit where `vzeroupper` followed the
final stack adjustment or pop and preceded `retq`. Two independent
cross-compilations reproduced the pattern with both compiler versions.

| Compiler | After a pop | After adding to RSP | Total |
| --- | ---: | ---: | ---: |
| Crystal 1.22.2 / LLVM 15.0.7 | 6 | 8 | 14 |
| Crystal 1.22.1 / LLVM 23.1.4 | 6 | 8 | 14 |

For example, [`count_byte`](../../src/SIMD/backends/x86/AVX2.cr) ends
with `popq %rsi`, `vzeroupper`, `retq`. This sequence falls outside
[Microsoft's x64 epilog rules](https://learn.microsoft.com/en-us/cpp/build/prolog-and-epilog?view=msvc-170#epilog-code).
The [unwind procedure](https://learn.microsoft.com/en-us/cpp/build/exception-handling-x64?view=msvc-170#unwind-procedure)
examines the remaining instructions at the current instruction pointer.
Native Windows unwind failure remains unconfirmed.

To reproduce, export the 14 public wrappers in the design table with
runtime lengths and backend, caller pointers and observable results.
Build with `--cross-compile --target x86_64-pc-windows-msvc` and
`--single-module --release --no-debug --emit asm,llvm-ir`. Match the AVX2 symbols in
`llvm-objdump -d --no-show-raw-insn` and `llvm-readobj --unwind` on
the same COFF object. Count each affected function once.

Compare these exits before and after IA1.12. Hold new or worsened
violations and track the existing cases for native unwind testing.
Keep the cleanup experiment and source-checker exceptions confined to
the original six sites.

## Major — pooling hides a repeatable order effect

Lines 235–256 compare intervals after [the pilot](../../tools/elementwise/pilot.py)
combines the order and duration medians within each restart. An apparent
gain can survive two runs even when the candidate loses in one order.

| Synthetic case | A first | B first | Pooled 95% interval for B/A |
| --- | ---: | ---: | ---: |
| Equal work, identical code | 0.900 | 1.100 | [1.00, 1.00] |
| 5% more calls on B | 0.945 | 1.155 | [1.05, 1.05] |
| Same injection per actual call | 0.900 | 1.100 | [1.00, 1.00] |
| Candidate | 0.900 | 1.060 | [0.98, 0.98] |

We reproduced these intervals with the [test fixture](../../tools/elementwise/test-pilot.py)
at three builds and nine restarts per build. Set the ratio in `rows` by
order for both durations. For injection multiply the B call count by
21/20 and run `summarize` with and without per-call normalization. The
controls pass. Repeating the candidate row satisfies the primary rule
despite a 6% loss with B first. The same candidate also passes with
perfectly balanced controls. This example tests the rule alone.

Before accepting a pooled gain, check for a repeated material reversal
by order or duration. For example, hold if the same order shows a loss
above 4% in both runs with both lower bounds above 1.04. Flag repeated
control bias outside the tolerance the same way. Keep the build and
restart as the resampling units. Add the table as a negative fixture.

**Feasibility check.** If each source gets both controls, ADV-1 requires
64 parity checks across two hosts, types, offsets, sources, runs and
control kinds. Under independent 95% coverage the probability that all
include parity would be `0.95^64 ≈ 3.75%`. Actual dependence and coverage
are unknown. Trial the complete schedule before relying on it. The
[historical 101-restart control](elementwise-p0/README.md) covered one add case.

## Moderate — the ARM64 multiply tests need two explicit edits

Lines 123–131 direct the implementer to run the tests. The [direct spec](../../spec/elementwise-direct_spec.cr)
at lines 238–252 calls only Scalar on ARM64 for these two types. The
[general guard suite](../../spec/support/elementwise-guard.cr) at lines
200–203 intentionally excludes them. The [tier oracle](../../spec/explicit-tier_spec.cr)
at line 1524 still declares `neon: false`.

Require direct, feature-guarded NEON calls for both Int32 and UInt32
and update the tier oracle with the four-element Auto floor. Record
execution for both types. When NEON is disabled, verify public fallback
and explicit rejection separately. A skipped direct call provides no
evidence about the hand kernel.

## Moderate — the Win64 supplemental cases can skip vector work

Lines 212–218 and 229–234 leave the AVX2 shift, rotate and clamp samples
open. [Shift dispatch](../../src/SIMD/operations/shift-reduce.cr) at lines 82–109
uses Scalar below 64 elements for Auto and bypasses the kernel for some
counts. [AVX2 clamp validation](../../src/SIMD/backends/x86/range-arithmetic.cr)
at lines 103–109 needs at least 32 bytes for a vector iteration.

Specify minimum public regression samples. For example, use explicit
AVX2 at 8 and 9 elements for UInt32 left shift and rotate by 7, plus
Int32 clamp with valid mixed bounds. Verify one full YMM iteration,
the shift and rotate setup registers, and both clamp passes. Include
the count in the recorded case and replay identity. Keep Auto separate.

## Verification scope

We checked the design against the source, earlier audit, archived
experiments, test coverage and CI configuration. The 17 elementwise
tool tests, five clobber tests, assembly check (509 blocks) and partition
check (154 spec files) passed. The new observations come from synthetic
timings and cross-compiled objects. No production changes, native
performance trials or hosted CI runs were part of this review.
