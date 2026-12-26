# NEON displaced-duplicate control

> **The raw data is gone.** On 26 December 2026 the owner deleted most of the
> `SIMD.cr-archive/` folders that this page names. Their written reports are in
> `SIMD.cr-archive/2026-12-26-old-reports/`, under the same folder names.

**Frozen for review on 24 December 2026.** The [protocol](PROTOCOL.md) fixes the decision rules, 48-round schedule and 384-process budget. The two call shapes are built and statically verified. At freeze, no native guard, dry run, warmup or timing had started. No candidate was tested.

Use the sibling directory `SIMD.cr-archive/2026-12-24-displaced-duplicate.T7vEmtbF`. Its `HANDOFF.md` describes the controls, offline verification and the separate native phase. The Git copy of the protocol differs from the archive by one word, a private project's name. The hash below is for the archived original.

| Artifact | SHA-256 |
| --- | --- |
| `PROTOCOL.md` | `d8dc21f8b2b41a15001da72886a052a5d07629e82c9880751c3c883ae7c44999` |
| `displacement/FROZEN.json`, 766 inputs | `5608b1018a731c3d64868036066ffea91cece998fb884755d3c1a8a6ba1a6c91` |

## What changed after independent review

- **Call boundary.** I checked the linked calibration images and compared the earlier LLDB step events with the [selected paths](../2026-12-23-neon-paths/paths.csv). A direct hit used [44 instructions in the inlined loop and 84 in the earlier out-of-line loop](../2026-12-24-neon-calibration/README.md#which-instructions-ran). The earlier 69 omits the 15 instructions in the enclosing loop. For the conditional hit the matched counts are 78 and 146. The earlier step events repeated the same path across 16 visits. The new counts come from disassembly.
- **Placement.** Moving the unchanged code by 44 bytes in the [old pilot](../2026-12-23-neon-paths/medians.csv) gave the direct-hit ratios below. The archive contains the independent exact rank calculation in `evidence/verify_records.py`. Those were separate processes and a different layout. They motivate a controlled experiment without predicting its result.
- **Inputs.** The prior activation logs show zero entry matches in 1,152 comparisons for each of H3r/H3, I3r/I3 and S3r/S3. All 3,456 reported within-layout contrasts matched. For direct I3r, grouping by descriptor-array page offset accounted for 46.7% of the variance in log process medians at 5,000 traversals. Just five examples started at offset zero. The association also varies with job position. This motivates fixing the array offset without claiming a cache mechanism.
- **Caller.** Conditional E17 stops after checking equality. In the old data 7,194 of its 27,648 scored batches exceeded 1.25 times the case's tenth percentile of elapsed time per visit. The cause remains unknown. Conditional H3 exercises both searches.
- **Analysis.** Replaying the supplied synthesis scripts confirmed that changing the statistic changes the old pass counts. The historical screen still stands. It supplies no general resolution limit. A separate synthetic check increased every fourth round's numerator cost by 32%. The pooled median remained 1.00 while the total ratio reached 1.08. A real equal-work D-H3 example in role UE had a total ratio of 0.881481, or 1.010296 when the most influential round was omitted. Keep all observations and report influence separately.

| Previous direct case | First build, +44 / base | Second build, +44 / base |
| --- | ---: | ---: |
| H3 | 1.06739 | 1.06215 |
| H3r | 0.94086 | 0.94500 |
| I3r | 0.95478 | 0.97029 |

## What was checked before freezing

The [image table](images.csv) records the final entries, reverse-load instruction offsets and digests. In the first static layout, the out-of-line +44 loads landed at offsets 116 and 120 modulo 128. Before any native execution, I fixed the unshifted layout to preserve the low nine address bits of all five old entries. Those two instructions now land at 124 and 0. Across each set of shifts only 16 inlined or 22 out-of-line external call displacements changed. The verified hot-path instruction words stayed identical.

All 23 offline tests passed. Two calculations agreed on 96 synthetic cells and eight classifications. The [retrospective check](backcheck.csv) uses only old inlined 2% two-file records. Four of 16 historical controls missed the new bands, all on D-I3r. It cannot predict results with fixed geometry. The protocol keeps that case and voids every placement decision if any new control misses.

The four reports and scripts remain under `SIMD.cr-archive/2026-12-24-neon-review.pQhoFeUV/` beside `SYNTHESIS.md`. The [library acceptance criteria](../../history/CAPABILITY-PLAN.md#evaluating-a-new-reverse-search) and [prior candidate hold](../2026-12-23-neon-paths/README.md#why-there-is-no-candidate-time) are unchanged.
