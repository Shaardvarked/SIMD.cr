# Which code position gets most of the work?

> **The raw data is gone.** On 26 December 2026 the owner deleted most of the
> `SIMD.cr-archive/` folders that this page names. Their written reports are in
> `SIMD.cr-archive/2026-12-26-old-reports/`, under the same folder names.

## Addendum · 24 December 2026

**The background experiment is withdrawn.** I used the spread of Y/X ratios at scored positions 1 and 3 to argue that a first-batch explanation seemed incomplete. That comparison asks how two different files vary after each has just run. It never compared each file's first full batch of the job with its own next batch. It cannot answer the warm-up question. The original recommendation to move background work is superseded.

### Five batches per file

This is a **post hoc** analysis of one M5 Pro session, one boot. I C-H3 is the inlined caller that runs a forward search and then a reverse search after a hit. Each shifted condition has two quartets, one ABBA and one BAAB. V2 ran a full prime only for the leading label each time. Each file in the table therefore had five full batches of 80,000 visits, one prime and four scored. Sort them chronologically within the job and process, including the prime wherever it occurred.

The entries are medians of `100 × ln(earlier / later)` in log points. Positive means the earlier batch took longer. Brackets give pointwise 95% whole-round bootstrap intervals from the supplied replay, with 1,000 draws. The 768 shifted sequences include the 192 Y4 sequences. Repeated observations share rounds.

| File | Run 1 / 2 | Run 2 / 3 | Run 3 / 4 | Run 4 / 5 |
| --- | ---: | ---: | ---: | ---: |
| Shifted Y, slots 2–5 | **+4.73** [3.11, 6.42] | −0.08 [−0.36, 0.02] | +0.02 [−0.06, 0.21] | +0.02 [−0.02, 0.14] |
| Y4 at +44 | **+3.37** [1.54, 5.63] | −0.05 [−0.69, 0.12] | +0.35 [−0.05, 0.83] | +0.15 [−0.01, 0.50] |
| X4 at +0 | 0.00 [−0.18, 0.15] | −0.03 [−0.51, 0.21] | +0.11 [−0.04, 0.43] | −0.03 [−0.44, 0.02] |

The first shifted comparison corresponds to about **4.85% more elapsed time**. Its median was +5.13 log points when the file led with an unscored prime and +4.62 when it first appeared in scored position 2. The latter entered Y/X and could push it upward.

### What was already warm

Both files could first appear in scored position 2. Only Y could do so at a shifted loop position without any previous full batch there. In 384 of 768 shifted conditions Y occupied that position in the first quartet. In the other 384 it was X, whose +0 loop had already run through the two job warm-ups on slot 6. All activations still had 128 local conditioning traversals. Trace checks and conditioning are separate from scheduled full batches.

The process-wide 10.22× visit ratio at the shared entry mixes two loops. At +0 the conditional loop starts at image offset 1344, the direct loop at 2140. Before the first slot-4 prime in C-H3, the conditional loop had received 160,000–2,968,000 scheduled visits at +0 and zero at +44 across the 192 inlined processes. The draft could not separate a first full batch from low cumulative usage.

### What remains open

- The median run 1 / 2 difference was +1.35 log points when the shifted file was in the job's first condition and +4.61 to +7.63 in later conditions. Timing may depend on what ran just before. The four job-rank intervals overlap widely.
- In the second quartet at +44, the Y minus X median absolute gap was +2.88 points [0.47, 5.51] with builds pooled. Averaging the two build-specific differences gave +1.68 [−0.51, 4.59] in a separate 2,000-draw whole-round replay without the tick guard. The target pair remains unresolved.
- Removing pairs containing a file's first batch for diagnosis moved several Y/X medians toward 1. The median interval width across the eight shifted build-by-position cases went from 0.0234 to 0.0246. This deletion changes the sample. It cannot predict the precision of a two-prime run. No published v2 estimate or decision changes.

See the [combined review](SYNTHESIS.md), [closed v2 results](../2026-12-24-neon-displacement/V2.md) and [future comparison checks](EXECUTION.md). The original exposure note is `SIMD.cr-archive/2026-12-24-neon-exposure.29JVM43Q/NEXT.md`. The full annotated edition is `SIMD.cr-archive/2026-12-24-neon-priming.VpaG9k0w/NEXT.md`. Both archives sit beside this repository.
