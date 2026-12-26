# Plan for masked access

The working plan for item **02** of the [capability plan](CAPABILITY-PLAN.md#next-indexed-and-masked-access):
reads and writes that skip the elements a mask turns off. Delete this page when the work
ends. Results go to [history/BENCHMARKS.md](history/BENCHMARKS.md).

**State:** nothing is built. Stage 1 is next. Update this line when a stage ends.

## How to use this page

- Do the stages in order. Do not start a stage before the one above it has produced its
  **Result**. Stages 3 and 4 are the exception: do them together, one call at a time.
- These need the owner's yes each time: every push, and starting Stage 2 or Stage 3. Local
  work, local commits and local timing do not.
- If two rules conflict, follow [AGENTS.md](../AGENTS.md) first, then the contract below, then
  the gates. Speed never justifies breaking the contract.
- If a step fails and this page does not say what to do, stop, keep the output, and tell the
  owner which step failed.
- Keep raw timing logs outside the checkout, and give the owner their path.

## Goal

Four calls. Each one is added only if it passes the [gates](#gate-1).

| Call | n | Effect, in increasing index order |
| --- | --- | --- |
| `SIMD.masked_load(dst, src, *, mask, fill = 0_u32, backend = Auto)` | `dst.size` | `dst[i] = src[i]` where the mask is on, `fill` elsewhere |
| `SIMD.masked_store(dst, src, *, mask, backend = Auto)` | `dst.size` | `dst[i] = src[i]` where on, `dst[i]` kept elsewhere |
| `SIMD.gather(dst, src, indices, *, mask, fill = 0_u32, backend = Auto)` | `dst.size` | `dst[i] = src[indices[i]]` where on, `fill` elsewhere |
| `SIMD.scatter(dst, src, indices, *, mask, backend = Auto)` | `src.size` | `dst[indices[i]] = src[i]` where on. The last active value stays where an index repeats |

A **lane** is one position i from 0 to n - 1. It is **active** if its mask bit is on.

## Contract

- **Types.** `dst` and `src` are `Slice(UInt32)`, `indices` is `Slice(Int32)`, `mask` is
  `Bytes`, `fill` is `UInt32`. All four return `Nil`.
- **Lengths.** `src.size == n` and `indices.size == n`, except that `src` in `gather` and
  `dst` in `scatter` may have any length.
- **Mask.** The [packed format](API.md#5-packed-boolean-masks--stream-compaction-require-simd--require-simdcompress):
  `ceil(n / 8)` bytes, low bit first, unused high bits zero. `validate_packed_mask!` checks it.
- **Overlap.** `dst` may not overlap `src`, `indices` or `mask`, even exactly or with the
  mask all off. [Decision 3](#decisions-for-the-owner) may allow one exact alias. Inputs may overlap
  each other. Text: `<call> destination overlaps source`, `indices` or `mask`, where `<call>` is
  `masked_load`, `masked_store`, `gather` or `scatter`.
- **Indices.** Every active index is checked before the first write. A bad one raises the
  `ArgumentError` that `gather` and `scatter` raise now, naming the first bad **active** index
  and its position. An inactive index may hold any value.
- **Empty and all off.** With the mask all off, `gather` succeeds on an empty `src` and
  `scatter` on an empty `dst`. One active lane then raises.
- **Order of checks.** Backend, matching lengths, negative lengths, writable output, mask,
  overlaps, trace, indices.
- **Trace.** One event for each call: `SIMD.masked_load`, `SIMD.masked_store`,
  `SIMD.gather/masked` or `SIMD.scatter/masked`.
- **Backends.** As for `gather` without a mask. A tier with no kernel of its own runs the scalar
  version, and an explicit backend is a ceiling.

### What a kernel may touch

| Elements inside the slices | Rule |
| --- | --- |
| `src` in `masked_store` and `scatter`, `indices` | May always be read |
| `src` in `masked_load` and `gather`, where no active lane asks for it | **Open.** See the [decisions](#decisions-for-the-owner) |
| `dst` in `masked_store` and `scatter`, where no active lane writes | **Never read or written.** Another thread may own it, or its page may be protected |

An address named by an inactive index is never used. Loading old `dst` values, blending and
storing them back is not allowed, because it could undo another thread's write.

## Decisions for the owner

The [capability plan](CAPABILITY-PLAN.md#next-indexed-and-masked-access) has two rules that these
questions would relax: "Never read or write an inactive element's address", and "Reject any overlap
between the destination and the data, indices or mask". Until the owner answers, both stand, and no kernel that breaks one is built.

1. **May `masked_load` read an inactive `src` element inside the slice?** Recommended: yes. The
   rule makes it 2.5 times as slow on NEON, which has no masked load.
2. **May `gather` read a `src` element that no active lane asks for?** Clearing inactive indices to
   0 reads `src[0]`. Decide after Stage 1. The rule costs 9% on the fast cores and 27% on the slower
   ones.
3. **May `dst` be exactly `src` in `masked_load`,** to clear elements in place? Recommended: yes.
   `compress`, `select_mask_packed` and the elementwise calls allow it.

Only a slice over unreadable memory could tell the difference in the first two. Cycles for 1,000
elements with a random mask half on, M5 Pro:

| Method | Keeps the read rule | `masked_load`, fast | slower | `gather`, fast | slower |
| --- | --- | ---: | ---: | ---: | ---: |
| Usual loop, with bounds checks | yes | 13,238 | 13,350 | 13,721 | 14,026 |
| Loop over set bits | yes | 3,590 | 3,842 | 6,953 | 7,447 |
| Conditional address | yes | 624 | 923 | 1,134 | 1,824 |
| Existing calls combined | no | 438 | 540 | 1,333 | 1,789 |
| Plain Crystal, eight loads and then eight selects | no | 359 | 510 | not timed | not timed |
| NEON, whole vectors and then select | no | 250 | 345 | 1,041 | 1,442 |

AVX-512 and SVE have masked loads that keep the rule. So does AVX2 in practice, but AMD's manual
lets a processor raise a page fault for elements that are masked off.

## Stage 1: time the methods on this Mac

Push nothing. On a new branch `bench/masked` from `main`, write
`tools/benchmark-masked-candidates.cr` and `.c`. Start from
`tools/benchmark-scatter-candidates.cr` at commit `b45de9a`. This branch never goes into
`main`.

### Opponents

| Opponent | What it is |
| --- | --- |
| Usual loop | Slices with bounds checks and one `if` for each element |
| Best plain Crystal | The fastest of: a loop over set bits, a select of the value or of the address one element a step, and the same with eight loads before eight stores |
| C | The same method and promise as each candidate, with NEON or AVX2 intrinsics, and the scalar loops. `clang -O3` with `restrict`. Judge against the best one, as defined under [Gate 1](#gate-1) |
| Existing calls | See below, with scratch buffers allocated before timing |

What a caller can combine today:

- `masked_load`: `unpack_mask`, then a generated `choose` kernel.
- `masked_store`: `compress` the values and an index array 0 to n - 1, then `scatter`.
- `gather`: `unpack_mask`, `choose` the index or 0, `gather`, then `choose` the value or `fill`.
- `scatter`: `compress` the values and the indices, then `scatter`.

### Candidates

| Call | NEON, timed in Stage 1 | Others, timed in Stage 2 |
| --- | --- | --- |
| `masked_load` | Whole vectors and `bsl`. Conditional address | `vpblendvb` and `vpmaskmovd` on AVX2, masked `vmovdqu32` on AVX-512, `ld1w` on SVE |
| `masked_store` | Conditional address: an inactive store goes to a local variable | `vpmaskmovd`, and a conditional address with `cmov`, on AVX2, masked `vmovdqu32` on AVX-512, `st1w` on SVE |
| `gather` | Clear inactive indices to 0, read as the unmasked kernel does, select `fill`. Conditional address: an inactive lane reads a local that holds `fill` | The same two on AVX2, `vpgatherdd` on AVX-512 |
| `scatter` | Conditional address | The same with `cmov`, `vpscatterdd` on AVX-512 |

- **Mask bits to lanes:** `dup` and `cmtst` on NEON, `vpbroadcastd`, `vpand` and `vpcmpeqd` on
  AVX2, a mask register on AVX-512. On SVE, `ldr` a predicate, which has one bit for each byte of
  the vector, then `punpklo` twice. It reads one mask byte for every 64 bits of vector, so copy the
  last bytes to a local first.
- **Index check:** clear inactive indices to 0, then find the largest.
- **Conditional address:** needs `csel` or `cmov` in assembly. LLVM turned the plain Crystal
  version into a branch, and it took as long as the `if`.

### Cases

- **Lengths** 1, 4, 8, 12, 16, 31, 64, 256, 1,000 and 4,096, and a mix of 1 to 31.
- **Masks:** random with 10%, 50% and 90% on, runs of about 64, all on and all off. Use all six
  at 64 and 1,000, and only the 50% one at other lengths.
- **Mask pool:** one for each length and mask, at least 1 MiB, in masks of `ceil(n / 8)` bytes
  with unused bits zero. A smaller pool lets the branch predictor learn it.
- **Indices:** random into 1,024 elements, and at n = 1,000 also into 262,144.

### Method

1. A `check` mode compares every version with a simple reference. It also runs every version that
   claims to keep the read or write rule with the inactive elements on an unreadable page. Nothing
   is timed until it passes, on this Mac and on each server.
2. Set the repeat count for each version by itself, to at least 100 µs a sample.
3. Alternate the versions. Take the median of 15 samples in each run, then of five runs. Keep
   all five runs under a minute.
4. On this Mac, count cycles with `counted` from `tools/benchmark-versus-C.cr`, and drop samples
   that moved between kinds of core. Repeat on the slower cores with `taskpolicy -c background`.
   Times there varied by up to three times between runs of the same code, and cycles by 3%.

**If `check` fails,** fix that version before timing it. Leave it out only if you name it and the
failing case in the Result.

### Gate 1

Judge each call by itself. While decisions 1 and 2 are open, judge `masked_load` and
`gather` twice: once with every version, and once with only the versions that keep the read rule, C
and plain Crystal included.

**Terms**

- **Judged cases:** 64 and 1,000 elements, indices into 1,024 elements, and every mask except all
  off, on both kinds of core. Record all off and the 262,144 range, but do not judge by them.
- **Slower:** A is slower than B if it takes more than 10% longer in any judged case, and by more
  than 0.8 cycles on this Mac or 0.2 ns on a server. If a single case decides a rule, time that case
  again before using it.
- **Best** of a group: the one version that takes the least time at 1,000 elements with 50% on, on
  the fast cores. Choose it once for each call and each judging, and use it in every case.
- **Mask all on:** compare only with the usual loop and the existing calls. A branch that is never
  wrong is the best case of a scalar loop. In a trial the kernels took up to 22% longer than C there,
  and C took 7 to 14 times as long as the kernels at 50%.
- **Beats the usual loop:** takes at least 20% less time at 50% on, at 64 and at 1,000 elements,
  on both kinds of core.

**Rules.** Take the first that fits.

1. The existing calls keep the contract and are not slower than the best candidate: do not add the
   call. Write a recipe in [COOKBOOK.md](COOKBOOK.md).
2. The best plain Crystal beats the usual loop, and is not slower than the best candidate, the best
   C or the usual loop: use plain Crystal.
3. The best candidate beats the usual loop, and is not slower than the best C, the best plain
   Crystal or the usual loop: build it.
4. None of these: do not add the call. Record the timings and the condition that failed.

A call **passes** if it ends in rule 2 or 3.

**Result:** one table for each call with every version at the judged cases, the rule each call ended
in, the open decisions, and the path of the logs. Give it to the owner and wait.

## Stage 2: time them on servers

Time all four calls, including any that failed Gate 1 on this Mac, unless the owner drops one. x86-64
and SVE have masked stores, which NEON lacks.

1. Add the candidates from the last column, and C with `-march=x86-64-v3` and with SVE2.
2. Replace `.github/workflows/benchmark.yml` on this branch with the one from `b45de9a`, set its
   trigger to `bench/masked`, and make it build, check and time the masked tool. The file on
   `main` would run other benchmarks. This one starts eight free jobs, six on x86-64 and two on
   Arm.
3. Pass the x86-64 `check` under Rosetta. Rosetta's timings mean nothing.
4. Search the patch for private names, then ask the owner for a yes to push `bench/masked`. If the
   answer is no, skip Gate 2, build for NEON only and use plain Crystal on x86-64.
5. Push, wait for all eight jobs, and save their logs.

### Gate 2

Apply Gate 1's rules on every CPU the run sampled. Read "on both kinds of core" and "on the fast
cores" as "on that CPU".

- Judge each AVX2 candidate by itself. Use the one that passes rule 3 on every sampled CPU. If
  several do, take the one whose worst ratio to the fastest candidate is smallest.
- If no AVX2 candidate does, judge plain Crystal by rule 2. If that fails on any CPU, x86-64 ends in
  rule 4: ask the owner, and show any candidate that beat the usual loop on every CPU.
- Do not time a deciding case again, because that needs another push. Compare the jobs that ran on
  the same CPU.
- Add an AVX-512 or SVE kernel only if it takes at least 10% less time than the AVX2 or NEON one
  in every judged case on every sampled CPU that has it. For AVX-512 the sample must include an
  AMD and an Intel CPU.
- If a call passes on one architecture and ends in rule 1 or 4 on the other, ask the owner.

**Result:** the same tables for each CPU, and for each call the kernel chosen on each architecture.
Give it to the owner and wait.

## Stage 3: build

Commit on local `main`, one commit for each call that passed, in this order: `masked_load`,
`masked_store`, `gather`, `scatter`. Each commit holds the code, its tests, its row in
`API.md` and its line in `CHANGELOG.md`.

| File | Change |
| --- | --- |
| `src/SIMD/operations/masked-access.cr`, new | `masked_load`, `masked_store` and their scalar versions |
| `src/SIMD/operations/indexed-access.cr` | The masked `gather` and `scatter`, their scalar versions and their validators. Leave the existing validators alone |
| `src/SIMD/backends/ARM/NEON/`, `src/SIMD/backends/x86/AVX2/` | Kernels. Files for other tiers only if Gate 2 passed them |
| `src/SIMD.cr` | `require` the new files |
| `spec/masked-access_spec.cr`, new | Listed in `tools/spec-partitions.txt` beside `indexed-access` |
| `spec/API-edge-cases_spec.cr`, `spec/explicit-tier_spec.cr`, `spec/guard-pages_spec.cr`, `spec/readonly_spec.cr`, `spec/validation-precedence_spec.cr` | A row for each call |
| `tools/NEON-guard-pages.cr`, `tools/byte-scan-guard-pages.cr` | The same guard cases, for Linux CI |
| `docs/ARCHITECTURE.md` | The new files and users of the mask helpers |

### Traps

- **Empty indexed slice.** Handle it before the index check and before any kernel. `0 >= 0`
  would reject an all-off mask, and indices cleared to 0 would read `src[0]`, which does not
  exist. The bad read would not show in the result.
- **Mask bytes.** A block of `w` lanes that starts at lane `s` needs bytes `s >> 3` to
  `(s + w - 1) >> 3`, which can be a single byte. Load only those and shift by `s & 7`. This
  also applies to 16-lane blocks, SVE steps and loops that take 64 bits at once.
- **Last block.** Writing its first lanes twice is safe only if they are written in order again.
- **Far indices.** Widen an index before scaling it. Element 2²⁹ is byte 2³¹.
- **Error text.** `reject_index` stops at the first bad index even if its lane is off. The masked
  calls need their own version.
- **Inlining.** Keep the public method small and put the rest in a positional `@[NoInline]`
  method. Crystal drops that annotation on methods with keyword arguments.
- **Unmasked calls.** `gather` and `scatter` without a mask must compile to the same machine code
  as before, on x86-64 and AArch64. Compare the disassembly of both before each commit.

**Result:** one local commit for each call, each with Stage 4 passing for that call.

## Stage 4: test

Write and run these with each call in Stage 3, before its commit. Run them on `Auto` and every
explicit backend, against a simple reference.

**Results**

- Every length from 0 to 70, then 127, 128, 129 and 1,000, at byte offsets 0, 1, 2 and 7, with
  masks all off, all on, alternating, one on, one off and random. In `gather` and `scatter`, every
  inactive index holds a bad value: -1, `Int32::MIN`, `Int32::MAX` or the slice's size.
- `gather` from `[10, 20, 30]` at `[2, -1, 0]` with mask `0b101` gives `[30, 0, 10]`.
- `scatter` of `[2, 5]` to `[3, 3]` leaves 5 in slot 3, and 2 with the second lane off. Repeat it
  with the two lanes in different blocks.
- Masked `gather` and `scatter` reach elements past 2 and 4 GiB in every lane of a partial mask.

**Errors.** Each one raises and leaves `dst` unchanged.

- At lengths 1 to 40, 64, 65, 100 and 129, with masks all on, alternating, the reverse and random, a
  bad index in each lane in turn raises where the lane is on and is ignored where it is off. Use the
  same four bad values.
- The message names the first bad active index when an inactive bad one comes before it.
- With an empty indexed slice, all off succeeds and one active lane raises. `gather` writes a
  nonzero `fill`.
- Each length mismatch, a mask one byte short or long, and nine lanes with mask bytes `01 81`.
- Every overlap of `dst` with `src`, `indices` and `mask`: exact, partial and with the mask off. If
  decision 3 is yes, `masked_load` onto itself gives the same result as into a separate output.

**Memory**

- Guard pages at both ends of every slice, `mask` included, at every length from 1 to 70.
  `Guard.with_both_guards` yields three pointers, and the indexed calls need a fourth.
- `masked_store` and `scatter` succeed when the `dst` elements they must not touch are on an
  unreadable page inside `dst`. Put the page edge after each lane from 1 to 16, with active lanes
  before it in the same block.
- `gather` and `scatter` succeed when an inactive index names an element on an unreadable page:
  index = size with the page after the slice, and index = -1 with the page before it.
- For each of decisions 1 and 2 that the owner answers with no, `masked_load` or `gather` succeeds
  when the `src` elements that no active lane asks for are on an unreadable page.

**Planted bugs.** Plant each of these, one at a time, in every kernel where it can occur. If all
tests still pass, add a test that fails, then remove the bug.

1. Mask bits read high bit first.
2. The last block's shift wrong in the copy, and separately in the index check.
3. An active index not checked in one lane, and an inactive one checked.
4. `fill` replaced by 0.
5. Repeated indices written out of order.
6. An inactive `dst` element loaded and stored back unchanged.
7. The empty slice not handled first.
8. One mask byte read past the end, and one before the start.
9. An index scaled in 32 bits.
10. A block other than the last reads the mask byte next to its own, in the copy, and separately in
    the index check.

Then run the matching rows of the [verification ladder](TRIAGE.md#verification-ladder), with the
x86-64 specs under Rosetta with AVX2 on and off.

**Result:** every check above has passed, or the report names each one that failed or was not run.

## Stage 5: finish

1. Time the public calls on this Mac as in Stage 1. To time them on the servers, merge local `main`
   into `bench/masked`, search the patch for private names, and ask the owner for a yes to a second
   push. Say that this push makes the commits on local `main` public.
2. Set the length where `Auto` starts from those timings. If a public call is slower than C at 64
   or 1,000, fix it, or report it before asking to push.
3. Update `README.md`, `BENCHMARKS.md`, `history/BENCHMARKS.md`, `CAPABILITY-PLAN.md` and
   `TRIAGE.md`. Change the rules in `CAPABILITY-PLAN.md` that the owner relaxed. Delete this page.
4. Run `bash tools/verify.sh` and search the patch for private names, then ask the owner for a yes
   to push `main`.

## Not in this work

Other element types ([item 13](CAPABILITY-PLAN.md#memory-lanes-and-lookups)), masked graphs in the
kernel compiler, and masks that are not packed bits.
