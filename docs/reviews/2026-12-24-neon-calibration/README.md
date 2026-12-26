# How precisely can we time NEON reverse search?

> **The raw data is gone.** On 26 December 2026 the owner deleted most of the
> `SIMD.cr-archive/` folders that this page names. Their written reports are in
> `SIMD.cr-archive/2026-12-26-old-reports/`, under the same folder names.

24 December 2026 · Apple M5 Pro · macOS 27.2 · Crystal 1.22.3 · LLVM 23.1.7 · 16 KiB pages · 128-byte cache lines

**This calibration applies to an inlined loop at a matched address on one Mac.** The 28 checks describe how two statistics responded to extra traversals under a particular rule. Their pass counts do not measure the instrument's resolution or establish sensitivity to a code change. Both statistics passed every case at 5% additional work. The historical decisions below are unchanged.

The benchmark ran unchanged library code from `8bc5a06424cd6e72ad618321639b00bf01243148` in both arms. Adding visits changes the amount of work by a known fraction. The corresponding change in elapsed time is measured. A 5% increase in work does not establish the smallest code speedup we could detect. The [earlier wrapper decision](../2026-12-23-neon-paths/README.md) and the [requirements for a new implementation](../../history/CAPABILITY-PLAN.md#evaluating-a-new-reverse-search) stand.

## Which instructions ran

All eight installed copies of `slot.bundle` had the same bytes. In `sample_a` the compiler inlined the caller, public reverse wrapper and NEON comparison. The untraced hit bypasses the trace call. Each within-process file comparison held the sample entry fixed for that input. The address could differ across inputs and processes.

For a steady, nonfinal 16 KiB hit at depth three, the linked instructions give these counts. The [23 December trace](../2026-12-23-neon-paths/README.md#executed-instructions) measured the out-of-line path. Its published 69 counts the three called functions, excluding 15 instructions in the enclosing sample loop. The last two columns use the same boundary, from one descriptor load up to the next.

| Caller | Earlier trace inside calls | Out-of-line loop including sample | Inlined calibration loop |
| --- | ---: | ---: | ---: |
| Direct H3 | 7 + 40 + 22 = 69 | 84 | 44 |
| Conditional H3 | 69 + 40 + 22 = 131 | 146 | 78 |

The inlined counts are static walks through the archived linked image. In `images/D/slot.bundle.asm`, the inclusive direct ranges in execution order are `0x85c–0x89c`, `0x8b4–0x8d4`, `0x8e8–0x90c` and `0x83c–0x858`. They contribute 17, 9, 10 and 8 instructions. The earlier step traces covered 16 visits each. None of these counts includes batch setup or clock reads. Differences between sessions cannot isolate the speed effect of inlining.

## What buffer placement costs

D calls `SIMD.last_mismatch`. C calls `SIMD.first_mismatch` and then the reverse search only on a hit. All large pairs contain 16,384 bytes and differ at indices 3 and 16,380. Both searches hit in their first window. E17 contains 17 equal bytes, so **C on E17 never calls the reverse search**. These cases tell us little about scanning long equal suffixes.

The table gives **nanoseconds per pair** for equal work with separate files in the 2% schedule. Each process took eight measurements of 80,000 visits per input. For each of four assignments and builds, take the median within each process and then over 48 rounds. The ranges span those four medians. They describe throughput in a batch, including the caller.

| Input | Exclusive ends within a page | Direct D | Conditional C |
| --- | --- | ---: | ---: |
| E17, equal | +0 / +0 | 1.256–1.276 | 1.442–1.470 |
| H3, aligned, repeated | +0 / +0 | 1.035–1.066 | 2.410–2.460 |
| S3, split, repeated | +8 / +8 | 17.731–17.839 | 18.009–18.118 |
| H3r, aligned, rotating | +0 / +0 | 1.430–1.452 | 4.071–4.129 |
| S3r, split, rotating | +8 / +8 | 35.265–35.390 | 35.327–35.490 |
| I3, interior, repeated | +131 / +133 | 1.047–1.054 | 2.417–2.464 |
| I3r, shared, rotating | +131 / +133 | 5.203–5.255 | 6.493–6.559 |
| I3s, spread, rotating | Add 128 × pair index to both I3r offsets | 1.039–1.054 | 2.421–2.464 |

A repeated input uses one pair in all 16 positions. Rotating inputs cycle through 16 distinct pairs in a shuffled order. The [matched placement data](placements.csv) give a ratio **within each process** before taking medians.

- **Shared versus spread.** Neither initial reverse load crosses a page. Spreading the ends keeps the same offsets within cache lines and the same page counts. Shared offsets cost 4.88–5.02× as much directly and 2.63–2.73× after a forward hit.
- **Split versus aligned.** With both reverse loads crossing pages, the direct cost rose by 16.62–17.00× on a repeated pair and 24.24–24.56× on rotating pairs. The conditional ratios were 7.29–7.50× and 8.56–8.64×.

The sample entry address matched within each of the 3,456 layout comparisons across all three schedules. These differences arose without moving that entry. In the split comparison, alignment and line crossings also changed. The timings cannot identify a particular cache or address-translation mechanism.

The repeated and rotating versions of H3, I3 and S3 used different sample entry addresses in all 1,152 processes. A comparison such as S3r/S3 changes both the working set and code address. The matched contrasts above avoid that comparison.

## What improved precision

Two independently built hosts (D and E in the **last** letter of a role) each ran two file assignments. U maps A to X and B to Y. V reverses the assignment. Modes X and Y reload a single file for both labels. Mode AB reloads two byte-identical files at the same observed entry within each workload. A case passes only when all four roles pass in all three modes. Each has 48 rounds. The estimates were sealed before opening the assignment key. One account controlled the files and key.

Each condition has two primed sequences, ABBA and BAAB. Pair positions 1–2 and 3–4 within each sequence and divide B by A regardless of order. Compare the geometric mean of all four ratios with the geometric mean of the two middle ratios by rank. For signed differences use the mean and median respectively. No observation is removed from the original calculation.

| Extra work | Passing roles, all four | Passing roles, middle two | Complete cases, all four → middle two |
| --- | ---: | ---: | ---: |
| 1% | 39/192 | 98/192 | 0/16 → 0/16 |
| 2% | 165/192 | 183/192 | 4/16 → 8/16 |
| 5% | 192/192 | 192/192 | 16/16 → 16/16 |

A role must pass all 28 checks. For fractional increment p, the equal-work ratio must have its pointwise 95% median interval inside 1 ± p and its median inside 1 ± p/2. Scaling the lower endpoint by 1 + p must put it above one and scaling the upper endpoint by 1 − p must put it below one. The longer/shorter ratio must have a lower endpoint above one both before and after dividing by the corresponding equal-work ratio. Each sequence order and each chronological block of 16 rounds must also meet the equal-work band and both direction checks on its medians. The percentile bootstrap resamples whole rounds.

At 2%, **24 roles gained a pass and six lost one**. The [per-case results](screen.csv) show where the choice of statistic matters.

| Caller | Passed with both | Only all four | Only middle two | Neither |
| --- | --- | --- | --- | --- |
| Direct | S3 | — | E17, H3, H3r | I3, I3r, I3s, S3r |
| Conditional | I3r, S3 | S3r | H3, I3s | E17, H3r, I3 |

For the **rotating split** input S3r, the conditional caller lost a pass. Neither caller showed a reliable reduction in equal-work error in any two-file role on S3 or S3r. The size of the page-crossing penalty is clear even though measuring a small change to it remains difficult.

The primary direct H3 went from 11 to 12 of 12. Conditional E17 went from 9 to 11. In each of the eight primary AB roles the middle estimate was closer to equality in 32–41 of 48 rounds. The upper interval endpoint for the median paired error ratio was below one in all eight. For this check the error measure is `max(r, 1/r)`, compared as middle divided by original.

| Primary AB case | Signed interval width, all four | Width, middle two | Separate process comparisons within ±5% |
| --- | ---: | ---: | ---: |
| Direct H3 | 10.81–19.92 ps | 2.08–5.47 ps | 8/8 |
| Conditional E17 | 21.68–36.07 ps | 5.99–12.89 ps | 3/8 |

Widths are per-visit averages over large batches. A timestamp does not resolve picoseconds. Keep the full estimate alongside the middle one. With equal A times and ratios 1, 1, 1, 2, the total B/A is 1.25, the full geometric mean is 1.1892 and the middle estimate is 1. A real intermittent slowdown can disappear.

## Clock checks

An earlier session failed because the child's Darwin `CLOCK_MONOTONIC_RAW` counted sleep while the parent's uptime clock did not. Its complete records remain separate. The new session used fresh assignments and bracketed the raw clock with uptime readings outside timed batches. All 10,449 brackets admitted a common offset in a 3 ns interval. Every last native timestamp fit inside its process lifetime. Collection completed 1,152 serial launches and 442,368 scored batches without replacements in 760.606 seconds of uptime.

For E17 on Y, UD, the first block's raw median was 1.015400. After adjusting each round it was **0.996566**. Only seven of 16 adjusted ratios exceeded one. The full interval [1.000750, 1.019426] cannot override that block.

Three retrospective checks explain where to look next.

1. All ten misses of the middle estimate at 2% involved adjustment. Even moving **every** duration in the favorable direction by 84 ns, about one 24 MHz tick per endpoint, leaves eight misses. E17's block reaches only 0.999470. This bounds the arithmetic effect of perturbing recorded times. It says nothing about preemption.
2. Across 192 groups, the median correlation of the log work ratio and its log control was 0.0063. Subtracting the control raised variance in 190 groups, by a median factor of 2.093. Keep the control to expose bias.
3. Even the closest equal-work pairs with matching order, separated by a single prime, offered poor predictions. At the 2% setting the gaps were typically 0.782 ms for direct H3 and 0.894 ms for conditional E17. In each case using the prior log ratio as a correction reduced both root mean squared and median absolute error in 0/24 groups.

The proposed reversal of the longer label is retired. If B has a persistent cost factor `c` and the extra work multiplies time by `w`, the two ratios are `c × w` and `c / w`. Half the difference of their logs gives `log(w)`. The implementation effect disappears along with any stable label bias. The [displaced-duplicate protocol](../2026-12-24-neon-displacement/PROTOCOL.md) instead varies code position at equal work.

## Offline replay

From the repository root with Python 3.10 or newer, run

```sh
python3 -IB docs/reviews/2026-12-24-neon-calibration/replay.py
python3 -IB docs/reviews/2026-12-24-neon-calibration/resolution.py
```

- [replay.py](replay.py) checks [six digests](SHA256SUMS), rebuilds [48 group counts](screen.csv) from [576 summaries](comparisons.csv), and recomputes the 1,344 primary checks, error intervals and process comparisons from [18,432 integer durations](primary.csv). The placement columns hold twice the median batch ns so half-ns values stay exact.
- [resolution.py](resolution.py) adds [the other affected groups](missed.csv) and checks [all ten missed thresholds](limits.csv) with exact comparisons at the decision boundary.
- The local archive holds the full replay, raw records, disassembly, clock journals, guard results and secondary checks. The full replay regenerated both analyses byte for byte. An independent calculation from printed returns matched all 32,256 checks. The original held-out stage remains unrun. [Candidate R](../2026-12-23-neon-paths/README.md#why-there-is-no-candidate-time) remains untimed.

In the sibling `SIMD.cr-archive/`, open `2026-12-24-uptime-controls.kxZ4qgL0/intervals.html` for the interactive charts or `METHOD.md` in that folder for full reproduction. Each folder contains a `SHA256SUMS` manifest.

| Folder | SHA-256 of manifest |
| --- | --- |
| `2026-12-24-uptime-controls.kxZ4qgL0` | `771b43540e9bdadf1b04cba7e195dea1f0b36556725cec62a8ecb27a570d91f6` |
| `2026-12-24-caller-controls.zhSwnp1R` (invalid) | `744ecad432ae21d655b2312e7be53d2d050907280327dba07357ad90b6dbf45b` |
| `2026-12-24-pair-diagnostics.WK0zYGsZ` (exploratory) | `0ca330ba8eb2221465c1e0c84f45bb9f82c4fcdbbc26d57d3d24eb7c835bfe58` |
