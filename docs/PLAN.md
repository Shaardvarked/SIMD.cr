# Engineering decisions

Decisions that still hold, with the reason for each. Source comments cite them as
"docs/PLAN.md D4" and so on, so the D numbers stay fixed. Current work is in
[TRIAGE.md](TRIAGE.md) and possible work in [CAPABILITY-PLAN.md](CAPABILITY-PLAN.md),
whose own D1 to D3 are separate.

## Byte comparison

**Keep `first_mismatch` and `last_mismatch` as two calls.** A caller that wants both
ends calls the first, stops on `nil`, then calls the second. A
[combined operation](history/BENCHMARKS.md#joint-mismatch-prototype) showed no
general gain. Reopen it only if it beats the pair on ordinary inputs and leaves equal
inputs and interior differences no slower.

**Keep the NEON loop in `last_mismatch`.** Faster versions of its first load lost
[elsewhere](history/BENCHMARKS.md#bounded-suffix-experiments), and moving tracing out
of the wrapper slowed [some callers](history/BENCHMARKS.md#reverse-search-after-a-forward-hit)
that had searched forward first. The last idea, candidate R, was closed untimed. A
new attempt needs the [acceptance checks](history/CAPABILITY-PLAN.md#evaluating-a-new-reverse-search)
and more than two code positions, because unchanged code moved by up to 7% between
two. This covers `last_mismatch` only. `first_mismatch` was rewritten on 24 December
2026 to match hand-written C.

The contract of `last_mismatch`, which any new kernel must keep:

- It returns the greatest byte offset that differs, counted from the start, or `nil`.
- Errors come in this order, before tracing or reading: unsupported backend, negative
  length, unequal lengths.
- It emits its trace event before it reads either input, so an exception from a trace
  sink means that nothing was searched.
- It never reads outside either slice. Identical, overlapping and read-only inputs are
  all allowed.

The [archived notes](history/MISMATCH-BOUNDS.md) explain which loads cross a page.

## UTF-8 validation

**A byte is judged by itself and the 3 bytes before it.** Vectors can therefore overlap
in any order and still give the right answer. The kernels end with a vector that ends
with the input, and load the bytes before a vector from memory. Only the SSSE3 kernel still
copies the last bytes to the stack, which costs more than the check itself on short inputs.

**Text decides the speed, so time several kinds.** Random text with an accent in 2% of
the words is the hardest: a branch on "is this block ASCII" is then often mispredicted.
CPUs learn a text that repeats, so give every sample its own.

- The NEON kernel for long inputs finds the first vector that is not ASCII and checks
  that one, without a branch. Only two or more in 64 bytes make it check all 64.
- From 80 to 130 bytes NEON checks every byte, because a mispredicted branch costs more.
- The AVX-512 kernel aligns its loads from 272 bytes. A load that crosses a cache line
  made ASCII text take up to twice as long on Intel.

**Each kernel has a smallest input.** The last block overlaps the one before it and reads
up to 16 bytes before its own start, so a shorter input would be read before its
beginning. The comments in the kernels give the limits. The spec places inputs of every
length next to a guard page, and that is how two wrong limits were found.

## Base64

**A kernel takes the whole input.** Scalar code for the last bytes cost more than all the
vectors before it on short inputs, and its length branches were mispredicted. Now the last
block ends where the input ends and overlaps the one before it. A last group that is not
complete is filled with zeros or "A" by a shuffle whose indexes depend on the length.

**A decoder says only yes or no.** After a no, scalar code decodes the input again to raise
the exact error. A kernel that wrongly says no would therefore still give the right
result, slowly. That is why the trace then reports `done` as 0, and a spec checks it at
every length.

- The choice between the short kernels and the loop is part of the caller, so an input
  costs one call. A second call took 1 ns.
- With AVX-512 up to 48 bytes or 64 characters use one masked load and one masked store.
- The SSSE3 and AVX2 decoders look up the lower and the upper four bits of a character in
  two tables. The character is bad when the entries share a bit. The usual method with a
  rounded average and a saturating addition needs fewer steps, but AMD runs both of those
  on two of its four vector units. Long texts took a quarter longer with it on Zen 3.
- Of two NEON encoders, the one with `st4` is as fast as the one with `tbl` on
  Neoverse N2 and up to 5% faster on V3.
- On Neoverse one length of 49 or 100 bytes again and again takes 1.5 times as long
  as with simdutf, whose branches the CPU then predicts. With lengths that change
  SIMD.cr is ahead.

## AVX2 addition

**Keep the handwritten `UInt8` and `Float32` kernels.** Replacing either body with a
Crystal loop [slowed short public calls](history/BENCHMARKS.md#avx2-addition-through-the-public-api)
on AMD EPYC 7763 runners.

## Elementwise kernels

These rules cover the same-width operations in
[API §4](API.md#element-wise-arithmetic--bitwise-logic) and `xor!`. The
[inventory](../tools/elementwise/inventory.cr) lists every signature.

- **AVX-512 needs AVX2, BMI2 and POPCNT as well.** Without BMI2 or POPCNT an explicit
  `AVX512` request runs AVX2. `Auto` also needs 256 bytes and either AVX-VNNI or
  AVX512-FP16, which leaves out Ice Lake, where AVX2 was faster.
- **Any alignment.** A typed slice can start at an odd address. Access single values
  through [`SIMD::Unaligned`](../src/SIMD/runtime/unaligned.cr).
- **Load before storing.** Each step loads all of its operands before it writes, so an
  exact alias works. Checked Scalar checks lengths and writability before its first
  store, and `clamp` checks every bound before it writes.
- **Mask inactive lanes in arithmetic as well as in memory.** An unmasked AVX-512
  divide in a tail raises an invalid-operation flag from 0/0.
- **Pin x86 kernels to the `x86-64` CPU** and enable the features they need. Keep the
  full vector clobbers, because `vzeroupper` changes registers that the kernel never
  names.
- **Build cost.** The median build time and size of a change must stay within 10% of
  each baseline. [`tools/elementwise/budget.py`](../tools/elementwise/budget.py)
  measures it on macOS ARM64.

## Held and deferred

| Item | State |
| --- | --- |
| Inline NEON 32-bit multiply for 1 to 3 elements (ADV-1) | **Held.** It slowed every such case on both ARM64 hosts. Those lengths stay on checked Scalar. [Details](reviews/elementwise-followups/README.md) |
| Saving fewer registers in Win64 AVX kernels (IA1.6) | **Held.** The trial brought back the unwinding failure fixed in `f014a04`. [Details](reviews/elementwise-followups/README.md) |
| Integer stores from float graphs under a directed rounding mode | **Deferred.** They follow the default rounding mode. [Design](history/COMPILER-AND-DISPATCH-FIXES.md#3-integer-stores-under-directed-rounding) |

## Tier layout and dispatch decisions

The x86 rollout, in two phases called A and B, finished at `6e3c766`. The [completion report](reports/2026-12-x86-tiers.md)
links the full plan and records the checks that ran. These identifiers remain
in source comments and tests. The [API](API.md#backend-tiers--the-explicit-backend-rule)
defines the public contract.

### D1. Layout

Shared x86 definitions live in `backends/x86/<domain>.cr`. The `SSE2`,
`AVX2` and `AVX-512` directories hold tier-specific code for each domain.

### D2. Placement

The [layout tool](../tools/x86-backend-layout.cr) uses these rules.

1. Enabled `avx512*` features select `AVX-512/`.
2. Otherwise `avx`, `avx2`, `fma`, `f16c` or `avxvnni` select `AVX2/`.
3. Baseline and legacy SSE annotations select `SSE2/`. A lone `-avx` stays here.
4. Annotated helpers follow their own features regardless of their callers.
5. Unannotated methods follow their tier suffix, then their sole referring
   tier. Shared helpers stay in the domain file.
6. Constants stay shared in definition order to preserve initialization.
7. Macro definitions follow their users. Invocations and top-level loops
   follow the generated features or names. Review ambiguous expansions.

### D3. Phase A

Base64 was the pilot for splitting the twelve x86 domains.

### D4. Explicit tiers

For an explicit backend request, apply these rules through every
handwritten kernel, helper and tail.

1. Reject unsupported requests even for empty inputs.
2. At each selection, check all required features and choose the first
   eligible implementation within the requested ceiling. A dispatch
   family can serve multiple tiers. Explicit `SSE41` can select tier-2
   kernels in the `SSE2` family. Explicit `SSE2` excludes them.
3. For `Scalar`, run no handwritten SIMD kernel. LLVM can still vectorize
   Crystal code for the chosen target.

### Size policies

Only `Auto` applies dispatch heuristics, including length windows, cache
limits and preferences for narrower kernels. Explicit requests retain all
safety checks. Phase B step 2 preserved and tested each existing Auto route.
A choice inside a kernel, such as I8MM against widening for a short row, stays
active for explicit requests too when every alternative respects the ceiling.

### D5. Independent oracle

In the [tier spec](../spec/explicit-tier_spec.cr), model features and
thresholds independently of the selector under test. Check the expected
route, tier ceiling, reported kernel progress and explicit Scalar behavior.

### D6. Move checks

Run the [layout tool](../tools/x86-backend-layout.cr) with `--lint` on
the current tree. For a split, use `--check DOMAIN --base REV` with the
unsplit revision to check that items and their order within each file
are preserved. These checks see templates before full expansion.
Phase A also compared emitted IR.

### D7. Coverage

Exercise supported explicit backends, feature masks, size boundaries and
tails. Guard pages catch reads or writes outside the permitted range.

### D8. Dispatch trace

Emit one event per selection point reached. Reuse the actual dispatch
decision and keep tracing off the fast path. For stderr output set
`SIMD_TRACE_DISPATCH=1`. In specs collect events with `SIMD::CPU.capture_dispatch`
and check the following fields.

- `op` identifies the operation or pass. `n` measures its work in bytes,
  elements, words, pairs, masks or a matrix dimension. For example, JSON
  classification counts input bytes and its prefix XOR counts one mask per
  64-byte block, including a partial block.
  GEMV reports `k` and GEMM reports the column count.
- `requested` (printed as `backend=`) preserves the original backend, including
  `Auto`. `ran` names the selected kernel suffix or `scalar`.
- `done` counts work reported by the kernel before a caller's scalar tail
  (source bytes for Base64). It is `nil` when no progress count is reported,
  including reductions.

A call can emit zero, one or several events. Empty Base64, JSON indexing and
softmax calls return before selection. For nonempty softmax, a non-finite
maximum ends the call after the max event. Otherwise it reports five
selections in order (max, subtract, exp, sum, scale). Nonempty RMSNorm and
LayerNorm report two and three respectively. Compression stops after the
mask count when it selects zero elements.

When tracing byte comparisons, emit the event before the selected search
reads the inputs. Moving the event to a separate return path can change the
registers saved when tracing is off. [Measure the effect](history/MISMATCH-BOUNDS.md#the-public-wrapper-and-its-caller)
for each operation and caller before changing other trace sites.

### D9–D11. Rollout and evidence

- **D9.** Distinguish native AVX-512 execution from Intel SDE. The separate
  remote report was deferred for Phase B.
- **D10.** The Phase B domain conversions (B3–B14) followed Phase A. Track 1,
  generated families and the final contract came last.
- **D11.** CI evidence applies to each tested stack tip. Intermediate commits
  had local checks.

### D12. SVE and SVE2

On AArch64, NEON is tier 1, including optional SME kernels. SVE is tier 2
and uses vector-length-agnostic kernels. SVE2 requires its own feature check.
`Auto` selects SVE `exp_f32` from 16 elements and SVE2 `MATCH` within the
measured byte-search windows. See the [exponential](history/BENCHMARKS.md#sve-exp_f32-and-softmax-on-cis-neoverse-runners-s1)
and [search](history/BENCHMARKS.md#sve2-match-byte-set-search-on-cis-neoverse-runners-b15)
measurements, including the effects on callers.
