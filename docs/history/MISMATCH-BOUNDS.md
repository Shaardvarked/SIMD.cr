# Byte mismatch bounds and NEON reverse search

> **Archived on 24 December 2026. This page is a record, not current advice.** The decision and the contract are in [PLAN.md](../PLAN.md#byte-comparison). They cover `last_mismatch`. The NEON `first_mismatch` was rewritten afterwards, so measurements here of a forward search followed by a reverse one describe the older forward kernel.

**Decision · 2026-12-23 · `05a022f`.** Keep `first_mismatch` and
`last_mismatch`, the current wrapper, NEON loop and `Auto` thresholds.
Close the `SIMD.mismatch_bounds` proposal. Leave consumer code unchanged.

On the M5 Pro, moving tracing to a separate return path sped up
`last_mismatch` alone on 16 rotating pairs of 16 KiB inputs ending at
+131/+133. The same change slowed the caller that searched forward first.
That loss persisted at both code positions even though neither reverse
load crossed a page. Repeating one pair at the same offsets gave a gain
instead. Test both callers and both working sets from the start.

[Caller measurements](BENCHMARKS.md#reverse-search-after-a-forward-hit) ·
[Placement results](CAPABILITY-PLAN.md#isolating-the-effect-of-the-forward-search) ·
[Acceptance checks](CAPABILITY-PLAN.md#evaluating-a-new-reverse-search) ·
[Consumer decision](TRIAGE.md#isolated-trials)

## Finding both ends today

For stable, equal-length inputs, call `SIMD.first_mismatch`. Stop on
`nil`. Otherwise call `SIMD.last_mismatch` for the inclusive upper bound.
This is the **conditional caller** throughout the study. A single change
at byte `i` gives bounds `[i, i]`. Bytes between two changes can still be
equal. The caller converts byte offsets to records and aggregates results.

A caller that has already established valid, nonempty, equal-length inputs
can check each outer byte independently. If the first bytes differ, the
lower bound is zero. If the last bytes differ, the upper bound is `n − 1`.
Answering directly skips public validation and tracing. The outer-byte
checks accounted for most of the immediate-hit gain in the
[joint prototype](BENCHMARKS.md#joint-mismatch-prototype). When the outer
bytes match, a difference just three bytes in can still make the first
reverse load dominate. Improving that load would also help reverse-only
callers with the same access pattern.

Sharing dispatch showed no general advantage. The prototype combined
byte and aligned-word probes, trimming and split detection. Trimming eight
bytes from the right can change whether the next 16-byte load crosses
a page. An end at +8 moves to +0 and avoids a split. An end at +16
moves to +8 and creates one. At depth three both word variants returned
before trimming. Their timings still differed with inlining.
Reopen the API only if it beats the existing pair and independent caller
checks on ordinary placements while protecting equal and interior scans.

## Contract that stays in force

The [public method](../../src/SIMD/operations/byte-search.cr) validates the
inputs, selects a backend and reports that selection when tracing is on.
The [NEON helper](../../src/SIMD/backends/ARM/NEON/byte-search.cr)
loads the bytes and converts the last differing lane to an index. Test
wrapper and kernel changes separately. A wrapper edit can affect every
target even if the NEON instructions stay identical.

- `SIMD.last_mismatch` returns `Int32?`. Return the greatest differing
  zero-based byte offset from the **start**, or `nil` for equality, including
  empty inputs. Strings delegate through `to_slice`. For `"xéy"` and
  `"xèy"` the answer is 2, inside the UTF-8 character.
- Preserve [error precedence](../../src/SIMD/runtime/CPU.cr). An unsupported
  explicit backend, negative left length and unequal byte lengths raise
  `ArgumentError` in that order, before tracing or reading either input.
- Each valid traced reverse call emits one [selection event](../PLAN.md#d8-dispatch-trace)
  for `SIMD.last_mismatch` with the original length and request, `ran`
  naming the selected kernel and `done = nil`. Scalar instructions
  inside NEON add no event.
  The conditional caller emits only the forward event on equality and
  both events in order on a hit.
- Emit the reverse event before that search reads either input. If a
  test sink changes the last byte of one of two equal, disjoint, nonempty
  slices, the search must return `n − 1`. Propagate a sink exception
  without searching. Restore the prior sink after nested capture or error.
- On Arm, `Auto` uses Scalar below 16 bytes and NEON from 16 when enabled.
  Explicit NEON and supported SVE requests select the NEON family here.
  Its helper handles lengths below 16 with Scalar. Retain Scalar, x86,
  `first_mismatch` and `equal_bytes?` unchanged.
- Accept identical, overlapping and read-only views. Keep each load within
  its slice. The search writes neither input and uses no heap allocation
  or scratch proportional to input length. The API takes no layout hints
  or page parameters.

## Which load crosses a page?

With `n >= 16` the reverse loop starts at `k = n - 16`. It loads one
16-byte vector from each slice, compares them and finds the highest
differing lane. On equality it steps back 16 bytes, clamping the last
block to byte zero. Any overlap with a previously examined block is equal.

Let `P` be the OS page size in bytes, `end` the **exclusive end address**
of a slice and `e = end mod P`. For `P >= 16`, the final vector crosses
a page exactly when `1 <= e <= 15`. Check each input independently.
The notation +131/+133 gives the left and right end offsets in bytes.
Depth counts equal bytes after the last difference.

| End offset on a 16 KiB host | Final 16 bytes | Fixed 4 KiB test |
| --- | --- | --- |
| +0 | Entirely on the preceding page | Clear |
| +1 through +15 | Span two pages | Fires |
| +16 | Entirely on the new page | Clear |
| +4099 | Span an internal 4 KiB boundary on one page | Fires incorrectly |

A load can legally span two readable pages inside a slice. A page-sized
stride can repeat that cost on every call. Inaccessible pages outside
the slice test for out-of-bounds reads.

For `n >= 32` the second reverse window is `[end − 32, end − 16)`.
On the tested page sizes it splits at end residues 17 through 31.
At +24/+24 a difference 16 bytes in reaches two split loads even with
a first-window guard. With +8/+24 a byte scan of the last 16 bytes
avoids the split on the left but can still reach one on the right.
At shorter lengths account for the clamp to byte zero.

The forward helper can start with a 64-byte load group. At `n = 64` the
forward and reverse loads can both split. Record the windows actually
reached in each direction. At `n = 16384` the start and exclusive end
can have the same page residue while lying on **different pages**.

## The public wrapper and its caller

The first [page experiment](#what-the-isolated-patch-tested) kept the
wrapper fixed. The [follow-up](../reviews/2026-12-22-neon-wrapper/README.md)
tested trace placement, kernel inlining and a page guard on the same M5 Pro.

| Change | What the compiled program did | Decision |
| --- | --- | --- |
| Move tracing to a separate return path (`leaf`) | The traced helper emitted the event and ran the search. The untraced stack frame shrank from 80 to 16 bytes. All 51 NEON helper instructions matched after address normalization. | Faster on all ten required repeated hits. Regressed on 22 conditional comparisons. |
| Force kernel inlining in `leaf` (`leafin`) | Moved the loop into the wrapper and eliminated the kernel call. | Nine equality regressions at the original code position. Moving the code changed the result. |
| Guard the first reverse loads in `leaf` (`cut`) | On Darwin, used a byte loop if either load would cross a page. | Recovered most of the split cost. Five conditional comparisons regressed. |
| Combine all three (`cutin`) | Kept the byte loop and inlined the vector loop. | Its prerequisite `leafin` failed. One `cutin` interval straddled the limit and another case had a noisy control. |

The guard assumed 16 KiB pages for this experiment. For `n >= 16` it
tested whether the last byte of either slice was in the first 15 bytes
of a page. With no split the vector loop began at `n − 16`. On a split
it searched backwards by byte, finishing the whole slice below 32 bytes.
For longer slices, after 16 equal bytes it resumed at `n − 32`. A
portable change would still need [valid page geometry](#alignment-shortcut).

The trace helper already had `@[NoInline]`. The wrapper still needed
both slices after the optional call, so it saved registers even with
tracing off. Returning through the traced helper removed those saves in
this build. Other operations need their own measurements.

### A loss without a page split

Take 16 rotating pairs of length `n = 16384` ending at +131/+133 with
differences at 3 and 16380. The first forward group reads offsets 131–194
and 133–196 on the respective starting pages. The reverse search reads
115–130 and 117–132 on the ending pages. Both reverse loads cross the
128-byte line boundary. Neither triggers the page guard.

The [conditional caller](../reviews/2026-12-22-neon-wrapper/README.md#what-can-be-attributed-to-the-compiled-caller)
had the same 144-instruction listing after normalizing addresses. Its
[modeled input loads](../reviews/2026-12-22-neon-wrapper/paired.csv) matched
across the baseline, `leaf` and `cut`. The model executed 131 instructions
for the baseline caller and searches and 111 for `leaf`. On hardware
`leaf` took 1.381 times as long as the baseline in the conditional test
and 0.410 times as long in the separate reverse-only test. Each ratio
uses its own baseline. Subtracting times across studies cannot isolate
the cost of the forward search. On equality the caller skips reverse
search entirely. [LLDB traces](../reviews/2026-12-23-neon-paths/README.md#executed-instructions)
confirmed the 131 and 111 counts for depth-three hits on both shared
and spread offsets. Only the wrapper changed its instruction count.

### Data addresses and code positions

- **Data.** The [two-word method](#choosing-the-first-load-width) lost at
  depth 16 on 256-byte inputs with 16 pairs sharing an interior end offset.
  It beat current code when those ends were spread 128 bytes apart.
  Moving only the right end by 32 bytes within the same line also roughly
  halved the baseline time in that experiment. Keep concentrated and
  spread layouts. Measure their frequency separately in real workloads.
- **Code.** Of [14 placements](../reviews/2026-12-22-neon-wrapper/placement/comparisons.csv)
  of one object, four put the 44-byte inlined loop across a 4 KiB
  boundary. All four were slower on 256 equal bytes than the other ten.
  The OS page size was 16 KiB. Relinking also moved surrounding code.
  A duplicate at the same address measures noise and cannot test placement.

The [matched builds](../reviews/2026-12-23-neon-paths/README.md) held
all 417 common function addresses fixed at each of four placements.
The conditional caller lost at shared offsets and gained at spread
offsets in all four comparisons. Redirecting one load destination in
a separate synthetic wrapper also changed the ranking. Instruction
counts alone cannot predict the timing here. Cache conflicts remain
a hypothesis. Code padding, address-based dispatch and a wider loop
for long equal scans would each need separate evidence.

The [M5 Pro counter study](../reviews/2026-12-23-neon-registers/README.md)
separated two costs. Moving a final load across a page increased cross-page
events with few L1 misses. At shared offsets inside the page, the slower
wrapper had fewer estimated L1 misses per search. The samples were
incomplete. They leave miss latency and overlap unresolved.

In the [input layout tests](../reviews/2026-12-23-neon-registers/README.md#which-line-positions-matter),
separating the line positions of the first and last reads helped both
builds. Moving the right input eight lines away as well still left
`leaf` using about 18% more cycles at both code positions.

With [16 rotating pairs](../reviews/2026-12-23-neon-registers/README.md#how-many-offsets-changed-the-result)
of fixed length, four distinct offsets per stream gave opposite rankings.
`leaf` used 22–24% more cycles after a forward hit and 17–20% fewer
when searching backward alone. With eight offsets both callers favored
`leaf`. Moving just one stream failed the conditional controls. The
number of distinct offsets depends on other calls, so the length and
addresses of one call cannot distinguish these workloads.

The [nested-call test](../reviews/2026-12-23-neon-registers/README.md#no-search-no-input-buffers)
reproduced the synthetic register effect without input buffers. `leaf`
has no corresponding inner save of `x25`. These counts do not change
the timing decision.

## What the isolated patch tested

The first experiment changed only the NEON helper. At `n >= 64` it
checked whether either final load would split. If neither would split,
the vector loop started at `k = n - 16` as usual. Otherwise it compared
bytes from `n - 1` down through `k` and returned the first unequal index.
After sixteen equal bytes it resumed at `k - 16`. This offset was
nonnegative, the skipped suffix was equal and both slice bases stayed
fixed. Public dispatch stayed unchanged.

The fixed 4 KiB check regressed on a false trigger. Using the OS page
size avoided that trigger but cost about 15% on one aligned hot call.
Long equal scans remained inconclusive. Neither patch qualified.

## Alignment shortcut

For `n >= 64`, the candidate tested both addresses at offset `k` before
loading the page mask. On pages divisible by 16, a 16-byte aligned
block cannot split. The test requires four zero low bits in **both**
addresses. Equal low bits alone do not suffice.

```text
both_aligned = ((left_block | right_block) & 15) == 0
```

With two aligned addresses the timed binary skipped the mask load and
entered the original vector loop. It still checked length, formed both
addresses and branched before loading the first vector. One unaligned
address triggered the full page check too. In the [standalone comparison](BENCHMARKS.md#alignment-shortcut-results)
the hot aligned call took 16.8% longer and the hot unaligned call took
24.6% longer than current code. The rotating cases passed. The hot
regressions ruled out the shortcut.

For a portable page check, query the page size once outside the call and
loop. Check the signed result before converting it. Derive a mask only
for a power of two of at least 16 bytes. If the query is unavailable,
fails or returns unsupported geometry, keep the original vector loop.
The feasibility probe raised on unsupported geometry for diagnosis.
The timed patch used a zero mask to disable the split check.

## Choosing the first load width

The [follow-up experiments](BENCHMARKS.md#bounded-suffix-experiments)
varied how many bytes to compare first. Arm's [AArch64 memcmp](https://github.com/ARM-software/optimized-routines/blob/68a1beed7aee8de35121dd7409b0e3108d170bf7/string/aarch64/memcmp.S#L32-L47)
starts with integer registers. A [backwards common-suffix search](https://github.com/ulikunitz/lz/blob/ddeac1e0080b50d6221427f8539e3744fd950f2a/olz/bytes.go#L99-L126)
shows how to recover a byte position directly from a word XOR. Arm's
[memrchr](https://github.com/ARM-software/optimized-routines/blob/68a1beed7aee8de35121dd7409b0e3108d170bf7/string/aarch64/memrchr.S#L44-L61)
aligns a load down from the last byte and masks excess bytes. That load
can extend beyond our slice. At an end offset of +3 it would read 13
extra bytes.

The two-word experiment keeps the public contract and the original
scalar path below 16 bytes. It inlines the NEON helper into the dispatcher.
For `n >= 16` on little-endian Arm64 it checks the alignment of both
exclusive ends. No page size or caller hint is required.

1. **Both ends divisible by eight.** Compare `[n−8, n)` as one word
   per input. On equality compare `[n−16, n−8)` the same way. Neither
   word can cross a page whose size is divisible by eight. With ends
   at +8 the page boundary falls exactly between the words.
2. **Either end unaligned.** At +3/+5 even an eight-byte word would
   split. Read the final four bytes individually on both sides. Pack
   each XOR into a 32-bit value with the final byte most significant.
   This avoids any split for differences at depths zero through three.
3. **Locating a hit.** Let `stop` be the exclusive end of the probe
   in bytes from the slice start (`n` or `n − 8`). For a nonzero XOR,
   return `stop − 1 − (clz(xor) >> 3)` using the probe's bit width.
   Each equal byte from the right contributes eight leading zero bits.
   The highest unequal byte contributes at most seven more.
4. **Continuing on equality.** After two equal words, return `nil` at
   length 16. Otherwise resume the existing NEON loop at
   `max(n − 32, 0)`. Any overlap touches proven equal bytes. After four
   equal individual bytes, resume at `n − 16` to keep the original
   vector placements. This path can still pay for a split at depth four
   or beyond.

Extending the word scan delayed some regressions until deeper hits.
Waiting for four equal bytes before checking the page avoided a real
split but slowed ordinary unaligned misses. For another design, explain
how the continuation avoids duplicate reads or extra setup. Apply the
[per-case checks](CAPABILITY-PLAN.md#evaluating-a-new-reverse-search)
to short calls, equal suffixes and both sides of each change in load
width. A split-load gain cannot offset a regression elsewhere.
