# Why a reverse byte search can take longer after moving eight bytes

> **The raw data is gone.** On 26 December 2026 the owner deleted most of the
> `SIMD.cr-archive/` folders that this page names. Their written reports are in
> `SIMD.cr-archive/2026-12-26-old-reports/`, under the same folder names.

Technical investigation and independent review record · 22 December 2026 · SIMD.cr `b12569ed15300e677d59effed4a44da294484a0a`

**Decision for this revision.** Keep `SIMD.last_mismatch` and its existing NEON loop. The evidence supports a large, repeatable penalty for the first reverse vector spanning two readable pages on this M5 Pro. Several bounded algorithms recover most of that time. Every one tested so far has a cost elsewhere that rules it out under the current criteria. Leave `Auto`, the public API and consumers unchanged.

**What remains open.** Can the first operation do useful comparison work at split addresses while preserving throughput on short equal inputs and on a hit just beyond the first block? Can we tell which losses follow from the algorithm and which depend on how this executable was compiled and exercised? Those are separate questions. The first may have a general solution even if the second requires a different experiment.

For an independent assessment, give a fresh reviewer the [review prompt](CLAUDE-REVIEW-PROMPT.md) and the evidence directory first. This report gives away the findings. The [complete results](checks.csv) include failures and inconclusive cases. The [additional comparisons](contrasts.csv) are retrospective. [Replay instructions](#reproducing-the-record) explain what can be verified without Arm hardware.

### Reading guide

| Question | Sections |
| --- | --- |
| Why did one caller suffer so much? | [Caller controls](#1-the-caller-symptom) and [address geometry](#geometry-with-endpoints-defined-precisely) |
| Which approaches have already been tried? | [Earlier studies](#3-what-the-earlier-studies-settled), [prior art](#4-prior-art-and-adaptations) and [all 16 variants](#6-what-each-variant-tried-and-where-it-stopped) |
| What can we infer from the timings? | [Method](#5-how-to-read-the-16-build-investigation), [stage ledger](#stage-ledger) and [new comparisons](#7-what-the-same-rounds-reveal-beyond-the-original-decisions) |
| What could change the decision? | [Correctness and limits](#8-correctness-and-what-remains-unverified) and [proposed tests](#9-questions-that-could-change-the-decision) |

## What changed our understanding

1. A replacement for two searches per row looked especially bad at one address offset. The effect survived extracting the loop, using direct NEON calls and changing only the outer bytes. Moving the same misalignment away from the page cut most of the cost.
2. A joint bounds routine appeared to solve the worst case. Caller checks also solved immediate hits. Several operations bundled into the routine could never execute on those hits. The result gave little reason to introduce an API.
3. A test for a split at the actual OS page size worked. The direct test added enough cost to ordinary short calls to matter. Testing alignment first also failed on the hot pair.
4. A prior-art search led to changing the first load itself. Two bounded scalar words on suitably aligned ends and four separate byte comparisons elsewhere cleared 68 of 72 distinct workloads. One extra byte of equal suffix on one path and one extra byte of input on another exposed losses.
5. Longer word scans, changes to inlining and a deferred page test each addressed part of the problem. The remaining losses differ across hot and rotating inputs. A new analysis of matched rounds below shows why a single explanation based on the transition to NEON is incomplete.

## 1. The caller symptom

The original caller needs the first and last changed positions in each changed row of a buffer, and skips the search when the whole buffers are equal. The dense fixture filled the second buffer with ones against a zero first buffer. Every row differed at its first and last byte. Consequently, the total row size says very little about the number of bytes that must be searched before obtaining an answer.

The original trials returned these median times for the complete operation. The old table reports microseconds and a throughput comparison. Here the medians are converted to ns. The controls were noisy and the original calls were classified inconclusive.

| Layout | 8-byte word searches | Public SIMD pair | Difference |
| --- | ---: | ---: | ---: |
| Dense, aligned | 47.18 | 123.13 | +75.95 |
| Dense, shifted | 48.59 | 875.48 | +826.89 |

The extra gap is 750.94 ns over 16 rows, about 47 ns per row in that executable. This subtraction includes compiler and loop effects. It cannot estimate the latency of a load. The trial assembly still had slice creation calls, public checks and a forward call, with the reverse path inlined. There was no evidence for an allocation per row.

### Replacing one endpoint at a time

A separate program held the row loop, views and final reduction constant. Three processes each supplied five randomized samples per cell. A sample timed 8,000 bounds calls or 400 for sparse data, alternating argument order. It checked coordinates before timing and consumed the accumulated result. This was a different binary. Compare only across columns or rows of this table, in ns per complete 16-row operation.

| Data, stride and starting offsets | Words both | Words front, SIMD back | SIMD front, words back | Public SIMD both | Direct NEON both | Outer bytes first |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense 16384 +0/+0 | 62.2 | 98.1 | 83.5 | 118.6 | 83.8 | 54.5 |
| Dense 16384 +0/+8 | 63.6 | 555.8 | 84.2 | 393.0 | 349.3 | 53.6 |
| Dense 16384 +8/+0 | 63.0 | 557.6 | 84.7 | 400.7 | 350.9 | 54.1 |
| Dense 16384 +8/+8 | 64.3 | 831.6 | 90.2 | 621.4 | 623.3 | 55.2 |
| Dense 16384 +24/+24 | 64.4 | 107.8 | 88.5 | 150.3 | 87.6 | 55.3 |
| Dense 16384 +136/+136 | 64.9 | 148.5 | 88.1 | 137.0 | 93.7 | 55.3 |
| Dense 16400 +8/+8 | 65.2 | 121.8 | 90.7 | 159.2 | 91.1 | 54.0 |
| Only outer bytes, 16384 +8/+8 | 64.8 | 835.7 | 88.4 | 632.4 | 620.6 | 55.7 |
| Sparse 16384 +8/+8 | 9429.3 | 9000.5 | 4969.7 | 5007.5 | 5044.5 | 4918.1 |

For the dense +8/+8 public pair the three process medians ranged from 612.45 to 628.36 ns. Moving one input produced an intermediate cost in either order. A direct call still paid the penalty. Replacing only reverse search with the word routine nearly removed it. Changing the stride by 16 stopped the repeated split. At +136 the reverse vectors span the same positions within 128-byte lines as +8, yet the entire access is in one OS page. A line crossing alone cannot explain the extreme result. The hybrid columns even exceed the both-SIMD column in places. They cannot be added to reconstruct independent forward and reverse costs.

The aligned difference has a simpler possible contributor. To find immediate endpoint changes in this fixture the word routine does one 8-byte comparison at each end, across both inputs, or 32 bytes of explicit loads. The NEON forward group reads 64 bytes per input and reverse reads 16 per input, or 160 bytes. Both searches also recover positions from comparisons. These are source-level widths, excluding the shared equality check. Cache traffic and execution cycles need separate evidence. On the sparse fixture thirteen rows were entirely clean and three had long equal suffixes. A universal switch to the word implementation would have nearly doubled this measurement.

The general library question concerns two byte ranges. It has no dependency on rows or on what the bytes mean.

## 2. The operation and its memory contract

Use the pinned source in `baseline/`. The public implementation is in `src/SIMD/operations/byte-search.cr` around lines 155–173. It resolves the backend with the length, checks for equal sizes, then traces the resolved call if enabled. On Arm with NEON available, `Auto` uses scalar below 16 bytes and NEON from 16 bytes in this harness. An explicit unsupported backend must still be rejected. Preserve exception order, operation name, requested backend, selected tier, original length and event count. An empty input or an alias must not bypass validation. A direct NEON call on fewer than 16 bytes has its own scalar fallback.

- For equal sizes, return the greatest differing zero-based byte index as `Int32?`, or `nil` for equality, including zero length. Unequal sizes raise. The String overload operates on raw UTF-8 bytes. Input data can contain zeroes, invalid text bytes or high bits.
- Inputs are stable readable slices. Exact aliases, partial overlap in either direction, read-only storage and arbitrary alignment are legal. Every access must fit inside its own slice. A masked result cannot undo an invalid load. A load spanning two valid pages can be legal and expensive.
- A caller asking for the pair calls `first_mismatch` first. If equal, it stops. Otherwise it can call `last_mismatch`. It must not assume a single mismatch until proved. Preserve the absence of a reverse trace for forward equality. A timing of the conditional pair on equal data exercises forward only.
- The experiments target little-endian AArch64. The register formulas depend on byte order. A future implementation needs a justified target guard or correct alternate byte ordering. Explicit unaligned machine loads avoid silently relying on typed pointer alignment. No caller-supplied padding, precomputed page flags or new CPU features were assumed.

### Baseline proof and cost

Read `src/SIMD/backends/ARM/NEON/byte-search.cr` lines 130–155 alongside `study/base.asm`. For `n ≥ 16` begin at `k = n − 16` and load exactly `[k, k + 16)` on each side. `cmeq` makes equality bytes, `mvn` inverts them and `shrn` by four packs adjacent differences into nibbles. `fmov` transfers the 64-bit result. For nonzero bits the greatest differing lane is `(63 − clz64(bits)) >> 2`. Return `k + lane`. On an equal block, return nil if `k = 0` or set `k = max(k − 16, 0)` and continue.

The invariant is that every byte to the right of the next block is equal and the block lies within both slices. A partial final step may overlap a proven-equal block. For 17 bytes the blocks begin at 1 and 0. For 65 bytes they begin at 49, 33, 17, 1 and 0. A correct replacement must account for the remaining left prefix even if the just-compared suffix is entirely equal. It must not form an address before byte zero, underflow a length or depend on the subtraction order of unsigned values.

### Geometry, with endpoints defined precisely

Let `E` be the exclusive address immediately after the slice, `P` a page length and `W ≤ P` the width. The load is `[E − W, E)`. It straddles a page exactly when `1 ≤ E mod P ≤ W − 1`. Equivalently, the final byte has residue below `W − 1`. For a power-of-two page the vector **start** residue must be strictly greater than `P − W`. Equality at that threshold is safe. Apply the predicate independently to both buffers.

| End modulo 16384 | Last 16 | Last 8 | Consequence |
| --- | --- | --- | --- |
| 0 | One page | One page | Both loads finish just before the boundary |
| 3 or 5 | Split | Split | A single unaligned word still spans the boundary |
| 8 | Split | One page | Two separate aligned words cover opposite sides |
| 15 | Split | One page | A word can fit even without natural alignment |
| 16 | One page | One page | The vector starts at the boundary |
| 131 or 133 | One page | One page | Both widths cross a 128-byte line |
| 4099 or 4101 | One page | One page | Internal 4 KiB crossing, also a line crossing |

For `+8` the vector uses relative byte positions −8 through +7. The final word uses 0 through +7 and the preceding word −8 through −1. The start offset of successive rows advances by the stride modulo `P`. A stride of `P` preserves every residue. This explains why a geometrically rare event can recur on every row. For independently uniform residues the chance of at least one split is `1 − (1 − 15/P)²`, about 0.1830% at 16 KiB. For identical uniform residues it is 0.09155%. Neither distribution was measured in production.

Only the initial reverse load has this predicate. A later block may split. For example, at `E mod P = 24`, the first vector fits, the second ends at +8. Removing eight verified bytes also moves the next end by eight. A +8 split becomes flush while +16 becomes +8. A forward group reading 64 bytes has a different start, footprint and direction. At `n = 64`, end +8, the forward group itself spans a page. At `n = 16384`, end +8, it starts at +8 and fits. The row fixture offsets are starting positions. All standalone tables below use **exclusive ends**.

## 3. What the earlier studies settled

### The combined bounds proposal

The experimental `mismatch_bounds` path combined shared validation and dispatch, tests of the outer bytes, word tests, removing verified bytes from the interior and boundary checks. The original design is preserved under `history/joint/`, separate from the later project design. The original plain study rotated 32 pairs. A separate row executable used 16 rows. Six processes provided three observations per cell each. There were 10,080 plain and 5,832 row observations. The earlier reconciliation reproduced 30/30 and 24/24 published values. A statement of zero discrepancies in a review refers to the number of incorrect values.

| Comparison | Outcome in the original grids |
| --- | --- |
| One dispatch over existing helpers versus public pair | Slower on 63/80 plain workloads |
| Full prototype versus public pair | Slower on 28/80 plain, including 11/12 equal, and 32/81 row workloads |
| Full prototype versus 8-byte word routine | Slower on 54/81 row workloads |
| Independent outer checks versus joint byte test | Faster on 44/80 plain workloads |
| Word before byte versus byte before word | Faster on 48/81 row workloads |

These are unweighted signs of median paired differences. The earlier study lacked a duplicate-build control and the row study omitted all-equal frames. Immediate differences at both ends of 16 KiB at +8/+8 took 57.593 ns with the public pair, 5.518 ns with caller endpoint checks and 5.162 ns with the prototype. At depth three, two paths answered from their word checks yet took 12.461 and 4.356 ns. Neither could reach the trim or boundary check. The generated calls differed despite source annotations. Depth seven to eight on aligned rows changed prototype/public from 1.002 to 1.551.

The first Claude and Gemini audits addressed this proposal. Both favored keeping the existing public operations. They differed on a fixed 4 KiB screen versus using the actual OS page size. Their independent verification is useful for the earlier contract. Neither audited the 16 variants in the later study. In particular, the old prototype's String, cross-target compilation, byte-order and unaligned typed-read issues must stay attached to that prototype. The new patches change a NEON helper only. A deliberate fault on an inaccessible page *inside* a claimed slice can localize an access. Only a valid slice with inaccessible memory outside it tests the public bounds guarantee.

### Isolating split detection in the existing reverse helper

In `history/pages/` two patches checked the first reverse vector for `n ≥ 64`. One used 4096 and the other the OS page size queried once. If either vector would straddle, compare the final 16 bytes individually right to left. Return on a hit or resume at `n − 32`. The forward implementation, selection and caller stayed unchanged. Here are selected 16 KiB cases with valid controls. Times are ns per invocation.

| Calls and inputs | Ends | Depth | Base | Fixed | OS |
| --- | --- | ---: | ---: | ---: | ---: |
| Conditional pair, rotating | +8/+8 | 3 | 37.80 | 11.69 | 11.49 |
| Reverse, rotating | +8/+8 | 3 | 35.83 | 3.65 | 3.74 |
| Reverse, rotating | +0/+8 | 3 | 26.16 | 3.41 | 3.56 |
| Reverse, hot | +8/+8 | 3 | 20.25 | 3.53 | 3.53 |
| Reverse, hot | +3/+5 | 3 | 20.65 | 3.53 | 3.47 |
| Reverse, hot | +0/+0 | 3 | 2.53 | 2.85 | 2.91 |
| Reverse, hot | +4099/+4101 | 15 | 2.62 | 6.49 | 2.87 |

At +4099/+4101 the fixed rule forced all 16 scalar comparisons. Its time ratio was 2.484 [2.432, 2.612]. Of the 60 residues a fixed rule would flag in one 16 KiB page, 45 were false triggers. The OS test avoided them. At +0/+0 it still cost a median paired +0.369 ns, ratio 1.147 [1.060, 1.174]. At +8/+8 it saved 16.576 ns. For those two hot calls only, the linear break-even fraction is `0.369 / (0.369 + 16.576) ≈ 2.18%`. That excludes branch-history effects, interleaving, other depths and working sets. It provides no default policy.

This earlier screen used 12 balanced rounds and order statistics 3 and 10 as limits. Rotating calls used three samples and hot calls five. Of 26 targeted rotating cases the OS version won all rounds in each, with 19 clearing and seven noisy. Of 134 protected rotating cases 101 were noisy, five unresolved and 28 cleared. Of 38 protected hot cases 25 were noisy. The old protection allowed either a ratio within 5% or a cost within 0.5 ns. It could therefore pass the aligned loss. The later experiments explicitly protect ratios. Preserve the old outcomes under their original rule.

### Skipping the page lookup on aligned inputs

When both last vectors are 16-byte aligned they cannot straddle a page whose size is a multiple of 16. The alignment patch jumped directly to NEON in that case. A preliminary 539,496-comparison correctness probe and then the timed disassembly confirmed a real bypass. In a four-build comparison against unchanged code, the shortcut still had these depth-three results at 16 KiB.

| End residues | Hot time ratio and interval | Rotating time ratio and interval |
| --- | --- | --- |
| +0/+0 | 1.168 [1.151, 1.186] | 0.958 [0.937, 0.970] |
| +131/+133 | 1.246 [1.220, 1.271] | 0.848 [0.834, 0.870] |
| +8/+8 | 0.190 [0.187, 0.193] | 0.105 [0.102, 0.106] |

Against the direct OS check, hot aligned time was 0.984 [0.976, 1.003] and hot unaligned time 1.055 [1.028, 1.072]. Skipping the lookup did not pay for the entire new entry path. Both ordinary hot cases lost all 64 rounds against the original. The next experiments tried to make the first operation answer the question directly.

## 4. Prior art and adaptations

Three independent investigations covered Arm and libc assembly, integer common-suffix search, and memory placement. Their contemporaneous source notes, queries, pins and arithmetic checks are under `study/libc/`, `study/words/` and `study/layout/`. `study/sources.md` records the follow-up source checks. Use the pinned sources for implementation details. These are precedents and hypotheses, with performance evaluated separately.

| Source | Relevant detail | Limit on the analogy |
| --- | --- | --- |
| [ulikunitz/lz, active olz implementation](https://github.com/ulikunitz/lz/blob/ddeac1e0080b50d6221427f8539e3744fd950f2a/olz/bytes.go#L99-L126) | Backward common suffix using bounded little-endian words, XOR and leading zeros | Returns a suffix length. The SIMD.cr caller needs an index or nil |
| [Arm optimized memcmp](https://github.com/ARM-software/optimized-routines/blob/68a1beed7aee8de35121dd7409b0e3108d170bf7/string/aarch64/memcmp.S#L32-L121) | Scalar comparisons on entry and end-relative accesses of several widths | Lexicographic forward comparison. A paired load may span a boundary |
| [Go Arm64 byte comparison](https://github.com/golang/go/blob/2524b5b355e52b095c722cd60349bee39fb76367/src/internal/bytealg/compare_arm64.s#L69-L101) | A final bounded word can overlap equal bytes | Reversing direction changes which overlap is safe |
| [Zstd common bytes](https://github.com/meta/zstd/blob/3286d257104f73fbce0b94b2277cf9e7fc8462a6/lib/compress/zstd_compress_internal.h#L871-L890) and [backward extension](https://github.com/meta/zstd/blob/3286d257104f73fbce0b94b2277cf9e7fc8462a6/lib/compress/zstd_fast.c#L381-L386) | Initial word followed by bulk work in the forward direction | The inspected backward extension is bytewise |
| [glibc address filter](https://sourceware.org/pipermail/glibc-cvs/2021q2/073156.html) | OR two start addresses to cheaply exclude some crossings | False positives require a precise second test. No speculative out-of-slice reads |
| [Firestorm M1 scalar measurements](https://github.com/ocxtal/insn_bench_aarch64/blob/2f093eb694b1c418c92641d6968604df7ed59313/results/apple_m1_firestorm.md#L13-L28) | A motivation to separate line and page crossings | Different core, instruction width and benchmark. No M5 Pro cycle estimate |

The optimized Apple routine was not established from the available generic source. An absence of search results cannot establish novelty. The archived algebra models verified selectors and byte-location formulas. They say nothing about instruction throughput.

For a nonzero 64-bit XOR of two little-endian words beginning at `j`, the answer within the word is `j + 7 − floor(clz64(xor)/8)`. Each equal byte at the high end contributes eight zeros. The highest unequal byte contributes zero to seven more. Test for zero separately. For four byte loads build `z = Σ ((a[n−4+i] xor b[n−4+i]) << (8i))` for `i = 0..3`. A nonzero value returns `n−1−floor(clz32(z)/8)`. This avoids a single multi-byte access across a page even when these four bytes live on both sides of it.

The OR filter uses starts `s,t` of the last vectors. If `((s | t) & 4095) > 4080`, perform the exact check on both starts against a valid page mask. OR cannot lower either low-12-bit unsigned residue. For power-of-two pages at least 4096 this cannot miss a real vector split. It can easily flag a pair in which neither vector splits. The model under independent uniform low bits visits the precise test 9.9722% of the time for a true split rate of 0.1830% at 16 KiB. With perfectly correlated offsets those figures are 0.3662% and 0.09155%. A false visit costs a check, without forcing the byte loop. A mask of zero disables the OS-specific detour in the relevant experimental builds.

## 5. How to read the 16-build investigation

### Build identity and scope

The reference is the Git archive of `src`, `spec`, `tools`, `shard.yml` and `shard.lock` at the full commit above. The uncommitted FP16 and compiler work in the live tree was excluded. `study/source.tar` SHA-256 is `7e81357bdd08615cceacc5503bca022b8612dcfc574fb4a9a46794e49c81262c`. The host was an Apple M5 Pro on macOS 27.2 build 26B123, 16,384-byte pages, reported 128-byte cache lines, Crystal 1.22.3 and LLVM 23.1.7, default target `aarch64-apple-macosx26.5`. Release builds used `--release --no-debug --warnings all --error-on-warnings --error-trace` and separate trees and caches.

`base` and `copy` are two separately built unchanged executables from the alignment calibration. Their captured assembly extracts match. For each new stage the same controls were run again. No pilot timing was reused. Each named patch applies independently to the original NEON byte-search file. A patch includes all earlier changes it needs. Applying a series of patches on top of each other would create a different candidate.

### Calibration, working sets and timing unit

The first unchanged/unchanged pilot cleared 15 of 16 cases. A hot 16 KiB equality case had two modes near 320 and 500 ns, with the builds on different sides of 405 ns in 37/64 rounds. Its duplicate interval was 0.8065–0.9979. A dedicated long-scan calibration used 480 batches instead of 160, seven samples, 160 rounds, and both working sets. It was interrupted after launch 153/320 and resumed at the next launch. The intervals became 0.9934–1.0205 hot and 0.9931–1.0384 rotating. Both data sets remain in `history/alignment/`. This established a duration for possible long scans. The new variants stopped before that stage.

`study/probe.cr` defines both the verification oracle and timed callers. Its seven case columns are `n,x,y,d,rotate,both,loops`. The result summaries rename `both` to `pair`.

- `x,y` are the two exclusive end residues. A nonnegative `d` changes indices `d` and `n−1−d`. At `n = 256, d = 16` those are 16 and 239. Distinct negative selectors mean equality (−1), first only (−2), last only (−3) or middle only (−4). Dense consumer inputs differ at *every* byte. These synthetic hits generally change only two.
- A page-aligned mapping uses a slot stride `S = (floor(n/P) + 2)P`. Left and right starts within consecutive slots are `(x−n) mod P` and `(y−n) mod P`. Successive pairs are `2S` apart. At 16 KiB, `S = 49,152` and `2S = 98,304` bytes. A 16-pair mapping spans 1,572,864 bytes, with 524,288 bytes of logical input. An immediate hit touches only a fraction of that. At both 17 and 256 bytes, `S = 32,768` and `2S = 65,536`. All these strides preserve low address bits.
- A batch of 16 calls repeats one pair or traverses a shuffled list of 16 distinct pairs. The same list is reused through warmup and samples for the case. Cases and lists are randomized with the round seed shared across builds. This is neither independent random memory on every call nor a measurement of streaming cache capacity. The stored CSV proves job order. Reconstructing the exact in-memory permutation uses the pinned probe and runtime RNG.
- Each process warms the public reverse path six times at 30,000 batches, warms each case for its own duration, then records seven samples. Dispatch capture and oracle checks occur outside timing. `Time.instant` brackets the batch loop. The timed wrapper includes iteration and signed checksum accumulation, using wrapping arithmetic. The final checksum is verified afterward. All 11 new stages used standalone reverse calls. Conditional calls are present in correctness tests and earlier experiments.
- Each matched round launches all builds separately. In the eight-build stage the first order is 0,1,7,2,6,3,5,4. Four-build stages use 0,1,3,2. Adding the round index modulo the build count balances positions and ordered within-round neighbors. A stage has 64 rounds. An individual case therefore has 64 paired units per comparison, regardless of how many calls appear in one sample.
- The launcher sampled process load before each launch, requiring total CPU below 480%, peak process below 205% and selected competing builds below 10%. It waited on busy readings, with interruptions during the boundary study. Independent verification work also paused launches. Preserved processes include partially completed rounds. These checks cannot establish exclusive use, core identity, stable frequency, temperature or unchanged load during a sample.

### Statistics and original decision rules

For each case in round `i` let `Bᵢ`, `Cᵢ` and `Tᵢ` be the medians of seven measured times for base, copy and candidate. The time columns show the medians of the respective process medians. Compute each ratio or difference **before** the outer median. The three series are `Cᵢ/Bᵢ`, `Tᵢ/Bᵢ` and `Tᵢ − Bᵢ` in ns for the last. `wins` counts rounds where `Tᵢ < Bᵢ`. Dividing the two printed time columns need not reproduce the paired ratio.

The percentile bootstrap enumerates all possible pairs of middle ranks for an even-sized resample of complete rounds with replacement. For 64 rounds each bootstrap median is the mean of order statistics 32 and 33. `quantiles.py` differences a joint cumulative count. `independent.py` counts rank pairs directly. Both require all weights to sum to `64^64`. Sorting the resulting means by value and accumulating their weights gives the 2.5th and 97.5th percentiles. This removes Monte Carlo variation. Dependence between successive rounds, code selection and many simultaneous comparisons still matter. There is no family-wide confidence guarantee.

1. The duplicate interval must fit entirely in [0.95, 1.05]. Otherwise record a noisy control and withhold the candidate decision.
2. At `n = 16384, d = 3` with ends +8/+8, +0/+8 or +3/+5, both upper limits must clear strict margins, ratio below 0.80 **and** delta below −0.5 ns. A lower limit at or above either threshold rules out the required gain.
3. Every other case needs an upper ratio at most 1.05. A lower ratio above 1.05 is a regression. A straddling interval stays unresolved. A protected case can be a substantial win. The term describes its rule.
4. One failure or hold stops advancement. A later diagnostic with changed code keeps its own identity and fresh observations. The extra inline build in `next3` served as a diagnostic only. The last three studies targeted weaknesses and could rule out candidates, without qualifying them for release.

### Stage ledger

Read each `study/NAME.run` for the first seed, number of rounds and ordered build list, `NAME.cases` for exact durations, `NAME.log` for launches, `NAME.sha256` for frozen inputs, `NAME/SEED-MODE.csv` for samples and `NAME.csv` for the original analysis. Every row below includes base and copy in addition to the variants listed.

| Stage | First seed | Variants | Cases | Processes | Samples | Purpose |
| --- | ---: | --- | ---: | ---: | ---: | --- |
| entry | 14001 | inline, page, filter, word, guard, bytes | 6 | 512 | 21,504 | Ordinary aligned, unaligned and +8/+8 |
| combo | 15001 | natural, line | 6 | 256 | 10,752 | Choose access width |
| split | 16001 | natural, line | 4 | 256 | 7,168 | +0/+8 and +3/+5 |
| ordinary | 17001 | natural, line | 12 | 256 | 21,504 | Equality, short hits, internal crossing |
| next0 | 25001 | twin, wide | 6 | 256 | 10,752 | Entry with new continuations |
| next1 | 26001 | twin, wide | 4 | 256 | 7,168 | Remaining split placements |
| next2 | 27001 | twin, wide | 12 | 256 | 21,504 | Ordinary grid |
| next3 | 28001 | twin, inline | 54 | 256 | 96,768 | Length, depth and dispatch boundaries |
| handover | 35001 | extend, scan | 32 | 256 | 57,344 | More scalar words |
| placement | 36001 | outline, tail | 32 | 256 | 57,344 | Call boundaries |
| delayed | 37001 | short, defer | 56 | 256 | 100,352 | Short prefix and deferred split test |
| Total | | | 224 | 3,072 | 412,160 | 472 candidate/control checks |

All 224 stage-case controls cleared. The 472 checks produced 62 targeted gains, 295 protected outcomes, 93 regressions, two insufficient gains and 20 unresolved intervals. These counts include diagnostics and shared cases. They are unsuitable as an estimate of how often any patch wins in use.

## 6. What each variant tried and where it stopped

### The first six

Only `entry` measured all six together in each of its 64 balanced rounds. These ratios are paired medians against `base` at depth three and 16 KiB. The two +8/+8 cells are targeted. The other four are protected. See the CSV for both interval endpoints, signed differences, baseline control limits and wins.

| Build | Change | Reason it stopped |
| --- | --- | --- |
| `inline` | Force the original NEON helper inline | Rotating aligned 1.165 and rotating +131/+133 1.184. Both targeted gains insufficient |
| `page` | Inline plus the OS test and 16 descending byte checks on a true split for `n ≥ 64` | Both ordinary rotating cases regressed, 1.117 and 1.197 |
| `filter` | Test the OR of low address bits before the exact OS test | Both ordinary rotating cases regressed, 1.131 and 1.206 |
| `word` | Compare the last eight bytes via explicit scalar loads and XOR | Rotating +131/+133 1.036 [1.013, 1.059], unresolved |
| `guard` | Use descending bytes if either eight-byte word would actually split, otherwise the word | Rotating +131/+133 1.063 [1.045, 1.083], unresolved |
| `bytes` | Assemble differences from the final four separate bytes of each input | Rotating +0/+0 1.338 [1.325, 1.355] |

The hot +8/+8 baseline was 20.526 ns. Inline alone took 19.917 ns. Page and filter took 3.078 and 3.040 ns. Word, guard and bytes took 1.892, 1.892 and 1.902 ns. There is a common property across otherwise quite different fast paths. On this hit they can answer without the split vector. The ungated word can still split at +3/+5. A word or four-byte miss in these variants goes back to the original vector. A target hit at depth three does not test that fallback.

### Two ways of choosing a load

`natural` selects the word if both exclusive ends are divisible by eight. With final byte addresses `p,q` this is `((p & q) & 7) == 7`. Otherwise it compares four bytes individually. `line` selects the word when both last-byte residues modulo 64 are at least seven. This granularity is conservative relative to the reported 128-byte line. Both reread the last vector on an equal probe.

Both cleared six entry and four further split checks. Both regressed on rotating equality at 64 and 256 bytes. At 64 bytes base took 3.799 ns, natural 5.735 and line 5.710, ratios 1.493 and 1.497. At 256 bytes base took 7.922 ns, natural 8.451 and line 8.503, ratios 1.079 and 1.071. Rechecking proven-equal bytes is a candidate explanation. No isolated measurement of its cost was made.

**An important limitation of this comparison.** On every one of those 22 timed cases the two selectors choose the same access width. +0, +8 and +16 are aligned. +3, +5, +131, +133, +4099 and +4101 force byte probes where they occur in pairs. That leaves predicate and code-generation differences, with no timed observation where an unaligned word is chosen by line alone. For example, +11/+13 would select two unaligned but contained words under line and four individual bytes per input under natural. +139/+141 provides the same line residues away from the page. This gap affects inference about *why* the selectors differ. The failures on aligned equality stand.

### Two ways to continue

`twin` keeps the natural selector. On aligned ends it compares `[n−8,n)` and, if equal, `[n−16,n−8)`. A hit on the second word gives `n−9−(clz64(xor) >> 3)`. If both words match, return nil at 16 or enter the existing NEON loop at `max(n−32,0)`. For 17 bytes the only new information needed is byte zero. The vector at zero also checks 15 bytes already known equal. On unaligned ends a missed four-byte probe still enters at `n−16`. Skipping 16 there would leave twelve unchecked bytes.

`wide` takes the natural probe, then for an available 64-byte group combines XOR differences with OR to test equality. A mismatch in that group uses the ordinary reverse search from its rightmost block to preserve ordering. Equal groups skip 64 bytes with bounded final handling. This can fetch much more than needed on a near hit. It passed the first ten checks then lost at rotating 64-byte equality, ratio 1.214 [1.199, 1.231], and hot +4099/+4101 at depth 15, ratio 1.259 [1.251, 1.265].

The following is the complete depth-three grid at 16 KiB for twin in `next0` and `next1`. All ten cleared. Times are ns per call.

| Ends | Hot base → twin | Hot ratio [95% interval] | Rotating base → twin | Rotating ratio [95% interval] |
| --- | ---: | --- | ---: | --- |
| +0/+0 | 2.64 → 2.08 | 0.787 [0.774, 0.794] | 5.63 → 4.13 | 0.737 [0.724, 0.749] |
| +131/+133 | 2.66 → 2.13 | 0.799 [0.792, 0.809] | 9.86 → 5.72 | 0.578 [0.567, 0.586] |
| +8/+8 | 20.23 → 2.06 | 0.101 [0.099, 0.102] | 37.61 → 4.12 | 0.110 [0.109, 0.112] |
| +0/+8 | 13.01 → 2.09 | 0.160 [0.157, 0.161] | 24.47 → 2.17 | 0.089 [0.088, 0.090] |
| +3/+5 | 20.21 → 2.13 | 0.104 [0.102, 0.105] | 37.83 → 5.81 | 0.153 [0.152, 0.155] |

All twelve `next2` checks also cleared. Rotating equal 64 and 256 bytes gave 0.973 [0.967, 0.990] and 0.988 [0.969, 1.007]. This success motivated the wider grid. Previous failures stayed in the record.

### The boundary that stopped twin

The 54 cases of `next3` included 15–17 and 63–65 bytes, first-only, last-only and middle hits, and several depths on aligned and split 256-byte calls. Four misses occurred, all on rotating +0/+0. Every hot counterpart cleared. Included below are reference points immediately before the failures.

| Case | Rotating base → twin, ns | Paired ratio [interval] | Outcome |
| --- | ---: | --- | --- |
| 16 equal | 3.105 → 2.724 | 0.880 [0.875, 0.886] | Protected |
| 17 equal | 4.277 → 4.938 | 1.157 [1.147, 1.166] | Regression |
| 64 equal | 3.923 → 3.757 | 0.972 [0.954, 0.994] | Protected |
| 65 equal | 5.143 → 5.432 | 1.054 [1.047, 1.062] | Unresolved |
| 256, depth 7 | 6.742 → 5.130 | 0.759 [0.749, 0.767] | Protected |
| 256, depth 8 | 6.779 → 6.380 | 0.945 [0.936, 0.948] | Protected |
| 256, depth 15 | 6.791 → 6.393 | 0.943 [0.934, 0.956] | Protected |
| 256, depth 16 | 7.083 → 8.589 | 1.205 [1.187, 1.223] | Regression |
| 256, depth 17 | 7.135 → 8.572 | 1.200 [1.172, 1.216] | Regression |

The count is 72 passing **checks** out of 76. The 64-byte equal and depth-three cases in each working set were repeated at different durations in `next2` and `next3`. All four passed twice. Deduplicating by `(n,x,y,d,rotate,pair)` leaves 68 passes in 72 distinct workloads. No timing observations are pooled. Repetition of a case across a grid is different from repeating a failed trial.

### Moving or removing the transition

`extend` and `scan` use the same aligned first two words. After those match, each compares additional eight-byte words toward lower addresses, clamping the last word to zero. The clamp can lose alignment but always stays inside the slice. Extend returns to NEON after up to 32 proven bytes. Scan continues to zero. Both leave the unaligned four-byte path in place.

In `handover` rotating 17-byte equality cleared at 1.027 and 1.038. At 256 bytes rotating depths 16 and 17 cleared for both at about 0.79–0.80. Extend lost on hot depths 31–33, including 1.192 [1.160, 1.202] at 32 and a 19.5% loss at 33. Scan lost badly on hot equal 256-byte inputs, 7.132 → 14.002 ns, ratio 1.946 [1.779, 1.979]. Rotating equality at 256 also lost, ratio 1.910.

On +3/+5 rotating at 16 KiB, extend took 5.99 ns against 39.44 at depth three. At four it took 44.09 against 39.33. The first four bytes had become equal, so the old split was still present and extra work had been added. Extending the aligned path cannot change this access pattern. Extend finished with nine regressions and one unresolved result, scan with eight regressions and one unresolved result, across 32 cases each.

### Moving the call and delaying the check

`outline` keeps the entire two-word helper out of line. `tail` inlines the initial comparisons and calls a private vector continuation. The assembly changes are visible in `study/outline.asm` and `study/tail.asm`, including the latter’s `bl` at address `0x1000431cc`. On the same 32 shapes in `placement`, outline had twelve regressions and two holds. Tail had two regressions and seven holds. Its regressions were rotating equal 17 bytes, 1.153 [1.143, 1.164], and rotating +3/+5 depth four, 1.110 [1.104, 1.137].

`short` and `defer` start from tail. After two equal aligned words, if one through eight bytes remain, both read `[0,8)` and handle equality or recover the greatest changed byte. The original length is 17–24 so the read is bounded and any overlap is equal. Defer also checks the real page only after four equal unaligned bytes. On a true split it checks the twelve unexamined bytes of the last block in descending order, then skips the whole verified block. Missing or invalid page geometry preserves the ordinary vector continuation. The aligned branch bypasses this test.

The 56-shape `delayed` study retained both working sets, short boundaries, actual and internal crossings, and hits either side of the new paths. Short had 19 regressions and two holds. Defer had 15 regressions and three holds. Both retained all six targeted gains. On rotating +3/+5 depth four, defer cut 39.556 to 3.531 ns, ratio 0.090 [0.089, 0.091]. On hot +131/+133 at the same depth it took 3.348 against 2.652 ns, ratio 1.264 [1.256, 1.270]. Rotating 17-byte equality was 1.416 [1.401, 1.468]. The short-prefix special case therefore gave no basis for an integration patch.

## 7. What the same rounds reveal beyond the original decisions

The original gates compare against the unchanged executable. The following **retrospective** comparisons ask whether a particular change explains an observed loss. They were calculated for this review from the existing raw files. No new timings were run. For each pair of experimental builds in a stage, divide their process medians for the same case and seed, then compute the median and the same exact percentile interval. There are 308 rows in [contrasts.csv](contrasts.csv). The numerator and denominator are explicit. `first32` and `last32` show the medians for the chronological halves as descriptive checks. No row changes a historical verdict.

### Does the scalar-to-vector transition explain the entire loss?

These are all from `next3`, rotating pairs, ends +0/+0. The inline-only build still runs the original vector algorithm. It appears in the same matched rounds as twin, so a third comparison is available without dividing summary statistics.

| Input | Twin/base | Inline/base | Twin/inline [interval] | Twin faster than inline |
| --- | ---: | ---: | --- | ---: |
| 17 equal | 1.157 | 0.977 | 1.190 [1.174, 1.199] | 1/64 |
| 65 equal | 1.054 | 1.024 | 1.026 [1.022, 1.033] | 7/64 |
| 256, depth 15 | 0.943 | 1.190 | 0.789 [0.787, 0.794] | 64/64 |
| 256, depth 16 | 1.205 | 1.246 | 0.971 [0.964, 0.976] | 59/64 |
| 256, depth 17 | 1.200 | 1.246 | 0.969 [0.958, 0.983] | 54/64 |

Depth 16 is the first opportunity to take the vector continuation in the aligned two-word algorithm. Its advantage over inline shrinks sharply. Yet inline alone already loses more to base at 16 and 17. At 16 the twin/inline medians by half are 0.972 and 0.969. The result gives no basis for assigning a 20% penalty solely to the two word operations. In contrast, 17-byte equality costs much more than inline. Treat these as separate failure mechanisms until an experiment links them.

Three additional comparisons put limits on single-cause stories.

- **Same algorithm, different working set.** For 256 aligned bytes at depth 16 twin/base is 0.860 [0.857, 0.865] hot but 1.205 rotating. At depth 17 the corresponding ratios are 0.867 and 1.200. For 17-byte equality they are 0.868 and 1.157. On the split +8/+8 rotating case at depth 16 twin/base is 0.246. Entering NEON after the two words can still be worthwhile when it avoids the original split.
- **Same comparison, different function boundary.** At aligned 256-byte depth 16 in `placement`, outline/tail is 1.111 [1.092, 1.161] hot, with zero wins, and 0.866 [0.849, 0.879] rotating, with 64 wins. The two generated binaries differ in layout, register allocation and branch structure. This reversal deserves a test that controls those factors.
- **Same branch semantics, costs in a different part of the binary.** At 17-byte rotating equality in `delayed`, defer/short is 1.002 [0.994, 1.008]. Neither reaches the page check. On rotating +3/+5 depth four it is 0.079 [0.078, 0.080]. Hot +131/+133 depth four is 1.080 [1.072, 1.084] while rotating there is 0.997 [0.990, 1.002]. The 26.4% hot loss against base includes a cost already present in short, which itself has ratio 1.166. Assigning all of it to consulting the page mask would overstate the evidence.

### Assembly landmarks for independent inspection

Use the actual extracts from this build. Addresses and line numbers can change on a rebuild. The `reverse` wrapper stays out of line even where the backend was inlined. Start with the first public `last_mismatch` symbol. The same extracts also include paired and forward code.

| File under `study/` | Location in captured extract | Check |
| --- | --- | --- |
| `base.asm` | Lines 10–16, 49, 90–117 | Public stack frame of 0x50 bytes, separate NEON call and the comparison sequence |
| `inline.asm` | Lines 10–14, 44 | Public frame of 0x30 bytes, vector loop in the public function |
| `twin.asm` | Lines 47–48, 93–114 | Separate `ldur` at −7 and −15 from last-byte pointers, XOR, zero tests, clamp and `ldr q` continuation |
| `tail.asm` | Lines 47–48, 98–99, 116 | Same word offsets, separate `reverse_vector_tail` call |
| `short.asm` and `defer.asm` | Search for scalar loads at index zero, the mask and the vector call | Check which instructions the 17-byte equal path can actually execute |

The alignment of the loop body in memory, register saves, prediction, scheduling and the relationship between the load streams could all matter. There are no hardware counters in this record. A fast or slow interval alone cannot identify TLB misses, page walks, cache-set conflicts, a specific instruction latency, a fault, a pipeline stall or a particular class of core. The observed intervention was to change which bytes a load spans.

## 8. Correctness and what remains unverified

The release verification path in `study/probe.cr` is distinct from its timed mode. It builds two guarded regions, computes the first and last difference by an independent byte loop, and checks direct and conditional results in both argument orders. It includes lengths 0–81, selected neighbors through two pages minus one, independently flush starts and ends, read-only views, partial overlap, all difference positions through 65 and selected depths farther in. It varies each end through 0–17 independently for lengths at least 63, plus a mix of one-sided splits and guard edges. These are counted input configurations, including deliberate repetition, rather than a count of unique possible byte strings.

| Evidence | Scope and result | What it establishes |
| --- | --- | --- |
| macOS guarded release probe | All 16 variants, 979,050 configurations each with NEON active and again masked. Four direct/paired order checks per configuration, 3,916,200 per run | Output and in-range behavior for the exercised data |
| Route checks | 24 standalone requests per run plus conditional call events. Timed workloads also check traces before measurement | Selection, rejected explicit NEON when disabled and no reverse after a forward equality |
| Instrumented copies | 1,264 cases per configuration for the first ten builds, 3,424 for the last six | Path coverage, injected page values and query-unavailable branches where applicable. Counters were absent from timed binaries |
| macOS focused specs | Natural and twin, 70 examples each for debug and release, each enabled and masked | Selected positions, Strings, errors and explicit tiers |
| Linux Arm64 VM | Natural and twin, 4 KiB pages, Crystal 1.22.3, LLVM 22.1.3. Intentional fault control confirmed. 84,804 checks unmasked and in each i8mm, sve2 and sve mask run, 56,252 with NEON masked. Separate 973,074-configuration probe in both settings | VM correctness for these two candidates on another page size |
| Model checks | `bounds.py` 3,024 length/width/continuation combinations and 32,768 selector placements. Further source-study models in the three research directories | Interval coverage, selected geometry and byte recovery identities, independent of emitted code |

The main probe sets up its own known-valid lengths. It cannot alone establish exception precedence for malformed calls. Preserve unsupported explicit tier before negative left length before length mismatch, before tracing or reading. Explicit NEON and supported SVE requests select the NEON family in the pinned Arm resolver for this operation. Ensure no writes, input-proportional scratch or heap allocations in a new implementation. Branch instrumentation proves entry to a block in that build. In wide, entering the assembly block can include the optional group path. Inspect the timed binary separately.

The last study did **not** time long full-page scans by candidates, the conditional pair, a representative mixture, or the consumer. The presence of `long.cases`, `pair.cases` and related grids indicates preparation only. There was no full-suite, native 4 KiB Arm timing, native x86 performance, Windows qualification, broad compiler matrix or big-endian verification. The early consumer study and earlier pair timings used different implementations. No performance number here certifies an integration.

## 9. Questions that could change the decision

These are proposed discriminating tests. They were not run. A fresh reviewer should first derive an independent design. The objective is to find an intervention with a different cost structure or to identify a measurement artifact, without accumulating length exceptions around the failures.

### A. Separate the address sequence from the comparison

Keep the same binaries, job schedule, order generation, result checking and endpoint distances if possible. For a new harness build, repeat the two-control pilot and capture assembly before interpreting timing. At +0/+0 test 17 and 65 equal, 256 at depths 15–17, and an immediate hit. Retain one hot pair and 16 rotating pairs. Keep the slot stride fixed. First place every exclusive end at +512. Then place both ends of pair number `i` at `512 + 128i` for `i = 0..15`. Each of these short inputs still occupies one page. Slot count, address reservation, alignment and line containment stay the same, while the repeating line position within each page changes. Record the actual addresses modulo page and line.

Moving all ends to one fixed interior residue first isolates ending on a page boundary. Varying line positions within pages next changes the address sequence. Changing the number of pairs from one through several intermediate counts tests whether there is a transition. If the losses follow the low-bit pattern more than the pair count, the current fixed-stride rotating grid is a special case that needs independent characterization. If they survive each layout, prioritize the instruction path. Merely packing the inputs also changes page count and locality. Document which factors remain coupled. No protected historical case disappears.

### B. Separate call layout from the first unequal block

Compare base, inline-only and a two-word implementation under matched call boundaries in **one** planned comparison with duplicate controls. Capture public frame size, register saves, alignment and actual load/branch sequence. Include a variant whose initial check and vector continuation stay together in the existing out-of-line backend, preserving the caller. The earlier outline comparison already tried a separate helper. Repeating it alone would add little. The informative addition is to cross the implementation choice with the call boundary in the same schedule and measure the interaction, including hot and rotating calls. Independent builds with recorded code placement test sensitivity. Retain the public-call measurement even if an auxiliary bare helper is used.

A useful hypothesis must predict both 17-byte equality and the 15→16 transition. For a genuinely new algorithm, show how the first successful vector group identifies the rightmost unequal byte without a second search through the same data, or how a split-only detour keeps the ordinary path cheap. Explain the fate of equal data and of suffixes just longer than each shortcut. An implementation that reissues the same split after checking only four bytes has a known counterexample.

### C. Distinguish widening from a smarter split test

Pair +11/+13 with +139/+141 to distinguish the selectors. Add +3/+5 and +131/+133 as controls, +0/+8 for one-sided crossing and +24/+24 for a second-vector split. Check equality and depths 3, 4, 7, 8, 15, 16 and 17. This separates the last byte, word, vector and subsequent block. A scalar word straddles at +3 even though its result could be correct. A wide load aligned down to the last byte can read thirteen bytes past an end at +3. Masking these lanes fails the safety contract. A proposed alternative needs an interval proof for each input, including unrelated offsets.

### D. Define what would warrant shipping

First demonstrate a correct, measurable mechanism that survives the existing protected cases. Freeze a new protocol, candidate source and decision rules before further timing. Keep duplicate controls, both targeted upper limits and the 5% protected margin. Require the full boundary, long and conditional grids before interpreting mixed throughput. Any proposed policy revision needs an independent justification and separate record. Maintain a distinction between a diagnostic result and eligibility to ship.

Only then obtain a representative distribution of equal, immediate, near and interior differences and correlated or independent placements. Measure a mixed sequence directly with its order and weights fixed ahead of time, including streaming sizes. Require an upper time ratio below one on that mix and retain individual protections. Establish native Arm behavior on both 4 and 16 KiB hosts before a broad claim. Rerun relevant project checks against the actual integrated tree. A consumer decision also needs the pinned change in that consumer against its word baseline, including all three rectangle paths, the whole-buffer precheck, ordinary and shifted layouts, equal and sparse workloads, output parity, allocation evidence and separate dependency review.

## Reproducing the record

The local portable directory and ZIP are siblings under `SIMD.cr-archive/2026-12-22-reverse-audit.RX2YuOFl/`. The extracted directory is named `neon-reverse-review`. It contains this report, the independent [prompt](CLAUDE-REVIEW-PROMPT.md), a neutral opening brief, pinned source, raw observations, scripts, disassembly extracts and earlier evidence. Read `INVENTORY.md` for exclusions and provenance. The original study remains unchanged in `SIMD.cr-archive/2026-12-22-reverse-search.kZ9XSbMd/`.

### Portable replay, no compilation or timing

After inspecting the included code, run from the root of the extracted directory with Python 3.10+ and assertions enabled. The replay uses the standard library. The first command prints one verification line per file.

```sh
shasum -a 256 -c SHA256SUMS
python3 -IB replay.py
python3 -IB study/bounds.py
python3 -IB study/libc/model.py
python3 -IB study/words/check.py
python3 -IB study/layout/filter.py
(cd history/joint && python3 -IB check.py evidence)
(cd history/alignment && python3 -IB audit.py)
```

[The replay program](replay.py) checks frozen nonbinary inputs and consistent executable identifiers. It invokes the original analyzer with the analysis action for each stage, including launch balance, input order and the two implementations of the percentile calculation. It compares the output byte for byte against the stage CSVs. A separate parser checks seven samples per job, recalculates process medians, paired point estimates and wins, and reconstructs both review tables. The archived executable hashes are provenance only in the export. The binaries stay in the original archive. If the original `bin/` directory is supplied as part of the original study, the replay verifies the executable digests too.

From the SIMD.cr checkout with the sibling archive present, the equivalent primary recheck is the following.

```sh
python3 -IB docs/reviews/2026-12-22-neon-reverse/replay.py \
  ../SIMD.cr-archive/2026-12-22-reverse-search.kZ9XSbMd
```

To audit one claim independently, take `next3.run` and filter each `next3/28001-base.csv` through `28064-base.csv` and the corresponding copy, twin and inline files to the same seven case fields. For aligned rotating depth 16 use `256,0,0,16,1,0,10000`. Within each file take the median of samples 0–6. Pair by seed. Compute copy/base before judging twin/base. Then change the denominator to inline and compare to the separate contrasts table. Repeat with `d = 15` and `17`, retaining the exact original loop counts. The relative order of the process files on disk carries no statistical meaning.

### Reconstructing a candidate for correctness work

The following optional commands are for a fresh, private directory on a matching Mac with Crystal, the original LLVM objdump path and standard build tools. They reproduce the build and correctness procedure for twin. They do not launch the timing suite. `build.sh` generates local executables, runs the oracle with NEON active and masked, and extracts assembly. `specs.sh` compiles the four focused spec configurations. The scripts assume the original tools and architecture. On other hosts use the source and recorded output for inspection.

```sh
packet="$PWD"
work="$(mktemp -d)"
cp "$packet"/study/{source.tar,probe.cr,twin.patch,build.sh,specs.sh} "$work/"
(cd "$work" && bash build.sh base copy twin && bash specs.sh twin)
```

Use a shell with brace expansion for that copy. The original first twelve experimental builds used `build.sh` and the last four used `build-placement.sh` to include the extra helper in the extract. For branch instrumentation the first ten use `paths.sh` and the last six use `late-paths.sh` with their matching Python and Crystal fixtures. Linux correctness used `linux.sh` with already-present Arm64 images by digest, networking disabled and `guards.patch`. No packaged executable is needed to inspect applicability. The two generator entry points `handoff.py` and `deferred.py` reconstruct the whole experimental patch set from the source tar and the other generation scripts in an isolated copy.

A new binary or compiler is a new experiment. Record its hashes and disassembly. Use separate timed and instrumented executables, calibrate controls and leave prior evidence intact. Avoid running the historical launcher inside this export. The portable replay verifies arithmetic and file consistency. It cannot recreate the original host conditions.
