# Independent audit of the elementwise follow-ups

Three reviewers each audited one section of the [design](../history/ELEMENTWISE-FOLLOWUPS.md).
The library baseline was `e47410d`. Design line numbers refer to Git blob
`4d2e3d8836fea03aa156ea9ca0a72c419cd0fb77`.

| Section | Verdict | First action |
| --- | --- | --- |
| IA1.12, lines 15–71 | Begin the alignment fixes. Extend checks into outlined helpers. | Reproduce a load with excessive alignment through a public wrapper. |
| IA1.6, lines 73–117 | Hold the Win64 change. | Check Windows stack unwinding on both the baseline and the prototype. |
| ADV-1, lines 119–158 | Proceed with the two-vector experiment. Retain Scalar in production. | Verify the public call reaches the hand kernel and correct the timing controls. |

## Shared performance decision

**High priority. The proposed targets have no matching sensitivity controls.**
The [pilot](../../tools/elementwise/pilot.py) selects `add 8 8 default` for
injection (lines 25–30, 70, 202, 274–275). Its [worker](../../tools/elementwise/pilot.cr)
expects Auto and [replay](../../tools/elementwise/replay.py) requires the
same route on both sides. In a synthetic block, requesting injection added
5% more calls for the old target and zero for the new targets. Running
`--extra --inject` also fails before compilation.

Declare each benchmark target by operation, type, length, offset, backend
request and expected route on each side. Test explicit Float32 add at
8 lanes for AVX2 and 16 for AVX-512. Verify the actual tier, since a supported
AVX-512 request can still [fall back to AVX2](../../src/SIMD/runtime/CPU.cr)
with BMI2 or POPCNT masked. Exercise both masks separately. Exclude fallback
timings from the AVX-512 decision. Test both ARM multiply types at four
lanes and destination offsets +0 and +8 on Apple Silicon and Linux ARM64.
Use identical-code and injected controls on the same cases, host and schedule.
Keep the original pilot format replayable.

**High priority. A repeated bias can pass as a speedup.** Using the
[test fixture](../../tools/elementwise/test-pilot.py) with nine restarts,
both controls passed `control_ok` at lines 108–116 of the pilot.

| Synthetic observation | Nominal interval | Per-call interval | Current verdict |
| --- | --- | --- | --- |
| Identical code with a persistent 2% timing bias | [0.980, 0.980] | [0.980, 0.980] | Control passes |
| Same bias with 5% more calls on B | [1.029, 1.029] | [0.980, 0.980] | Control passes |
| Unchanged performance with that bias on two runs | [0.980, 0.980] | [0.980, 0.980] | Design lines 168–170 count a gain |

Require the A/A interval and the per-call interval after injection to include
parity and meet the existing precision limit. Keep the nominal injection
test. Add the table as a negative control. Choose the primary cases and
regression policy before timing. Confirm the final variant on fresh builds.
A noisy result at a protected length leaves its safety margin unresolved.
The example demonstrates a flaw in the proposed decision rule. It says
nothing about the size of any bias in the published measurements.

## IA1.12 — mixed widths, packed masks and CPU features

**High priority. Separate public coverage from the pin inventory.** The
seven mixed-width and packed signatures and 14 proposed AVX2 functions
reconcile. They cover different things. A probe of the attributed functions
alone misses Scalar validation, unpack and select. Use 14 public wrapper
cases with unknown-alignment input pointers and a runtime backend (seven
mixed-width and packed, four reductions, three scans). Check the 14 intended
AVX2 functions by identity separately. The public scans also instantiate
three AVX-512 functions.

The [current compiler checker](../../tools/elementwise/check-code-generation.py)
scans `check_*` and SIMD method bodies. In a pin-only LLVM 23 probe with
`--mattr=+popcnt`, UInt16 pack and validation tails and an Int16 sum tail
reached an outlined `Indexable#[]` containing `load i16, align 2`.
Follow caller pointers across these calls or fail on unclassified access
helpers. Test a typed read in an outlined validator. Accept a tail copy
from an alignment-1 caller into naturally aligned local float scratch.
In the [public packer](../../src/SIMD/operations/packed-masks.cr), shape, writability
and overlap checks precede tracing. A bad final lane still produces one
trace and leaves the output intact. Unpack and select remain silent.

**Clarify the ISA boundary.** The [API](../API.md#backend-tiers--the-explicit-backend-rule)
distinguishes hand kernels from plain Crystal compiled for the build CPU.
With `--mcpu=x86-64-v3 --mattr=-avx2`, the pins survived while some ordinary
helpers used BMI2. In particular, [packing](../../src/SIMD/backends/x86/packed-codec.cr)
called integer shift helpers. Inspect hot callees recursively, distinguish
approved SSE2 handoffs and cold errors, and test the generic build separately.
Scope the 32–63 byte POPCNT statement to the [AVX2 path](../../src/SIMD/backends/x86/AVX2.cr).
The [AVX-512 scanner](../../src/SIMD/backends/x86/AVX-512/byte-search.cr)
has its own POPCNT requirement.

**Prove the guard controls entry.** Removing only `&& CPU.popcnt?` from
the AVX2 path eliminated the feature test in IR. Counts and traces stayed
identical to the control under Rosetta with AVX enabled, on LLVM 15.
This held at 31, 32, 63 and 64 bytes for Auto and explicit AVX2 in fresh
processes with and without `SIMD_DISABLE_FEATURES=popcnt`. Require this
mutation to fail. Prove the guard dominates entry to the helper in IR
or count entries in a test build.

**Exercise the second accumulation block.** The [Int16 AVX2 loop](../../src/SIMD/backends/x86/shift-reduce.cr)
rounds its limit down to 32 lanes. At 262,145 only a scalar tail follows
the first block. Use 262,176 for the first full restart and 262,193 to
add 16 lanes and one scalar lane. Include odd addresses, extrema and mixed
signs. Use aligned reference copies for both floating sum widths as well.
For UInt16 narrowing, 161 lanes exercise 128 + 32 + 1 at an odd address.

## IA1.6 — Win64 cleanup and unwinding

**High priority. Normal returns and register saves leave an unwind gap.**
The auditor and a second independent build reproduced this AVX2 Float32
add epilog in the LLVM 23 prototype. The object has version 1 unwind data
describing a saved RSI.

```asm
popq %rsi
vzeroupper
retq
```

Microsoft's [x64 epilog rules](https://learn.microsoft.com/en-us/cpp/build/prolog-and-epilog?view=msvc-170#epilog-code)
restrict the instruction sequence after stack deallocation. A stack walk
at the intervening instruction risks applying the frame unwind after the
stack was already restored. The [unwind procedure](https://learn.microsoft.com/en-us/cpp/build/exception-handling-x64?view=msvc-170#unwind-procedure)
explains why instruction position matters. This pattern already exists at
`e47410d`. A native Windows unwind failure remains unconfirmed.

| Release COFF objects, 215 wide kernels | Static XMM saves, base → trial | Kernels with version 1 unwind data and cleanup after stack restoration, base → trial |
| --- | ---: | ---: |
| Crystal 1.22.2 / LLVM 15.0.7 | 2,150 → 173 | 215 → 215 |
| Crystal 1.22.1 / LLVM 23.1.4 | 2,150 → 173 | 215 → 214 |

Cross-compile [the consumer](../../tools/elementwise/code-generation.cr) for
`x86_64-pc-windows-msvc` with `--single-module --release --no-debug`.
Match `llvm-readobj --unwind` records to `llvm-objdump -d --no-show-raw-insn`
by function. Count functions with a stack adjustment or pop immediately
followed by `vzeroupper` and return. LLVM 23's trial `xor!` was frameless.
The prototype checker reported zero dirty exits in all four builds.

Add a native Win64 check using [RtlVirtualUnwind](https://learn.microsoft.com/en-us/windows/win32/api/winnt/nf-winnt-rtlvirtualunwind)
at each teardown boundary with a known caller frame. Verify the recovered
instruction pointer, stack pointer and preserved registers. Track baseline
failures separately. In a scratch variant, the LLVM cleanup intrinsic
moved cleanup before stack
restoration on both compilers, but brought back all 2,150 XMM saves.
Retain the current cleanup and clobbers until each candidate tier passes.
Native latency still needs measurement.

**High priority. Test early cleanup and live values inside a function.**
The prototype analyzer accepted an extra `vzeroupper` between vector loads
and their consuming `vaddps`. The final cleanup was still present. Keep
this as a negative test. Also keep a full-width value live across an
expanded [shift block](../../src/SIMD/backends/x86/shift-reduce.cr).
On LLVM 23, removing its XMM15 clobber lost the moves protecting a YMM15
value while the Win64 caller's XMM15 save and restore remained intact.
Check both properties independently. Include rotates for XMM14 and shifts
for XMM15. Across calls compare the [nonvolatile low 128 bits](https://learn.microsoft.com/en-us/cpp/build/x64-calling-convention?view=msvc-170#callercallee-saved-registers)
of XMM6 through XMM15.

**Count expansions and check actual instructions.** The trial has 217
assembly blocks in 215 functions. AVX2 `xor!` and UInt16 `greater_mask_avx2`
each have separate XMM and YMM blocks. The prototype caught a deleted
reload but accepted a missing XMM block, loss of flags, memory or
early-clobber constraints, a displaced XMM15 spill, an unwind directive
before its store and an unsaved XMM15 write outside inline assembly.
Use these examples to test the proposed checker. Match machine writes,
frame state, slots and instruction offsets to unwind data. Check partial
rollouts too. Add emitted checks to [verification](../../tools/verify.sh)
and CI alongside any exception to the current source rules.

**Make native qualification executable.** Crystal 1.22.1 [uses one module](https://github.com/crystal-lang/crystal/blob/1.22.1/src/compiler/crystal/compiler.cr#L280-L286)
for release and [forces one](https://github.com/crystal-lang/crystal/blob/1.22.1/src/compiler/crystal/compiler.cr#L362-L365)
when emitting IR or cross-compiling. Inspect ordinary native default and
`-O3` builds without those flags. Record actual module counts and native
execution counts per ISA. Keep `--release --debug` separate. The pilot
hashes an extensionless `pilot`, but [Crystal appends the target suffix](https://github.com/crystal-lang/crystal/blob/1.22.1/src/compiler/crystal/command.cr#L642-L659)
on Windows. Build, hash and launch the same `pilot.exe` in a native smoke
test. Include shifts, rotates and clamp alongside add. Repeat the exact
set of tiers proposed for shipment.

## ADV-1 — NEON 32-bit multiplication

**High priority. A valid trace can accompany a missing kernel call.**
In a scratch trial the reviewer removed only the NEON handoff from the
[public dispatcher](../../src/SIMD/operations/packed-integer.cr) while retaining
the new trace label. All 67 focused examples and the ARM64 compiler check
passed. The worker reported NEON even though Scalar ran. Check both public
types for a reachable hand-written block or a call to its outlined kernel.
The Scalar compiler output can also contain `mul.4s`. Keep the missing
handoff as a negative fixture.

**Replay should validate the comparison.** In an isolated copy, the
experimental replay accepted `mask=all` with 44 Scalar → NEON cases.
Declare the policy per source revision, including identical-source controls.
Cross-check the actual CPU features, mask, build mode and traced routes.
Reject conflicting host or build labels. Test old/old, old/new and
new/new pairs, masked runs and unchanged x86 dispatch.
Test supported explicit SVE as well as NEON, including zero length, since
[`Backend#family`](../../src/SIMD/core.cr) maps SVE to NEON.

**The reported ratios are accurate.** All 132 archived cases replayed.
Lengths 3, 4, 1,024 and 16,384 occurred in both release runs. Lengths 1 and
2 occurred only in the second. Label the table as second-run point estimates.
Include 5, 9, 255 and 1,024 in the new grid. State how a confirmed loss at
an intermediate length or disagreement across types and offsets affects
the decision.

The two-vector trial passed 67 debug examples on Apple Silicon and a
separate release check of lengths 0–65, all five exact alias partitions,
byte offsets 0, 1, 3 and 7 and all backend values. The release check used
default, NEON-disabled and all-disabled configurations. Native SVE execution,
Linux ARM64 and new timings remain open.

## Scope of verification

The review used isolated copies and the two local experiment directories
named in the design. The baseline's 17 elementwise tooling tests, five
clobber tests, 509-block assembly check and 154-file partition check passed.
These are focused audit results. No full hosted matrix was run.
