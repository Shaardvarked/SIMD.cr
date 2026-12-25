# Does the less-used code position give less repeatable times?

**Withdrawn before implementation** · 24 December 2026

The [combined review](SYNTHESIS.md) found that the proposed contrast confounded the first full batch of a loop with the total number of visits. Swapping the two quartets leaves the primary statistic unchanged. Neither a reversal nor a same-side result can resolve the proposed cause.

Sections 1–5 record the withdrawn draft for review only. None of the instructions below authorize a build, installation, guard, dry run or timing. The [original packet](README.md#design-identities) and [closed v2 results](../2026-12-24-neon-displacement/V2.md) remain intact. The [original SYNTHESIS.md](../../../../SIMD.cr-archive/2026-12-24-neon-background-challenge.eEVCV1Hl/SYNTHESIS.md) and all three audit reports are in the local sibling archive.

## 1. Intervention

Use the original inlined driver and five linked positions for SIMD.cr `e1c78fe4787c43eedfcf32f2f8340936bf15eee0`. Both contexts execute the same inputs in the same order. H00 puts most work at +0. H44 moves the nine non-target +0 slots to +44. The table gives the offsets in bytes of the X and Y images, in that order.

| File suffix | Purpose | H00 X / Y | H44 X / Y | Files shared across contexts within a role |
| --- | --- | --- | --- | --- |
| 0 | Equal-work control | 0 / 0 | 44 / 44 | None |
| 1 | 2% extra-work control | 0 / 0 | 44 / 44 | None |
| 2 | Background | 0 / 4 | 44 / 4 | Y2 |
| 3 | Background | 0 / 16 | 44 / 16 | Y3 |
| **4** | **Target** | **0 / 44** | **0 / 44** | **X4, Y4** |
| 5 | Background | 0 / 64 | 44 / 64 | Y5 |
| 6 | Warmups | 0 / 0 | 44 / 44 | None |

Always orient the target elapsed-time ratio as Y4 / X4. In H00, Y4 runs at the less-used position. In H44, X4 does. The input permutation, work counts, order, label assignment, target inodes, relative instruction addresses and bytes stay fixed between paired processes. The intervention also changes the sequence of preceding instruction addresses, their recency and the backing files for changed slots. Absolute addresses across processes, physical placement, scheduling and the state of the processor are uncontrolled. The experiment can identify sensitivity to this background change. It cannot isolate frequency alone or establish a hardware mechanism.

## 2. Paired schedule and budget

The [draft generator](plan.py) and [archived inputs](README.md#design-identities) describe the following unexecuted plan. Each of 48 rounds (74001–74048) launches four adjacent pairs of fresh serial processes. A pair has the same round, host build and assignment. Run the listed context first, then its complement, with no intervening study process. Both are new measurements. Pair membership is immutable even if admission delays the second member.

- The four roles are `IaUD`, `IaVD`, `IaUE` and `IaVE`. D and E identify separately built hosts on the same Mac. Their verified executable bytes agree. U maps A to X and B to Y. V swaps those labels. Neither changes the physical X4 and Y4 offsets.
- Balance the four pair ranks and all ordered neighboring pairs in each four-round block. Within eight rounds every role × context occupies each absolute launch position once. Each round has one H00-first pair per host build and one per assignment. Neighbor balance applies between roles, since each pair must stay adjacent.
- Each round shares the job order, six-condition order per job, descriptor permutations, first quartet per condition, environment padding and all input bytes across its eight launches. Balance job positions and ordered neighbors every four rounds, and conditions within each job every six. Within each 16-round block use each padding length 0 through 240 in steps of 16 once. For each role, job and condition, use each combination of leading quartet and first context four times in that block.
- The separate `longer.json` assigns longer A to two jobs and longer B to two. Keep it fixed across builds, assignments, contexts and rounds. Store it apart from performance records. The deterministic plan is reproducible. It offers no secrecy guarantee.

Use all four inlined jobs to preserve the schedule. All slices have 16,384 bytes and differ at indices 3 and 16,380. D-H3 is one repeated reverse hit at page-aligned ends. D-H3r rotates 16 such pairs. D-I3r rotates 16 pairs with exclusive ends +131/+133 modulo 16 KiB. C-H3 calls forward search and then reverse search on a repeated page-aligned pair. Check 16,380 for direct results and `(3 << 32) | 16380` for the conditional pair. Use public Auto with NEON active, tracing off while scoring. The last three bytes agree. D-H3r is the prespecified descriptive contrast. The other jobs are descriptive too. None can replace C-H3. The out-of-line caller is outside this design.

Use the [v2 data geometry](../2026-12-24-neon-displacement/PROTOCOL-v2.md#2-what-stays-fixed). Each traversal visits 16 descriptors. Group 0 starts with D-H3 on slot 6, labels `ABABAB`, identity permutation `0..15` and 30,000 traversals each. Groups 1–4 each start with `AB` on slot 6 using the scheduled job permutation and 5,000 traversals each. Then run the six conditions, each with ABBA and BAAB in the scheduled order.

**Obsolete warm-up rule.** The draft primed only the first label at its full work count before each quartet. Use 5,000 traversals per batch, except 5,100 for the longer label in condition 1. Reload even consecutive same-file activations and condition each with 128 traversals outside its measured sample. Trace all 14 slots before startup and before each job.

| Quantity | Per process | Entire session |
| --- | ---: | ---: |
| Processes | — | 384 |
| Scored / prime / warmup batches | 192 / 48 / 14 | 73,728 / 18,432 / 5,376 |
| Scheduled batches | 254 | 97,536 |
| Scheduled descriptor visits | 22,752,000 | 8,736,768,000 |
| Additional conditioning visits | 520,192 | 199,753,728 |
| Additional single-pair traces | 70 | 26,880 |
| Loader receipts, including traces | 324 | 124,416 |

## 3. Proposed exposure check

**Review finding.** These totals combine separate loops. The two callers share an entry point. At +0 their inlined loop starts are 1344 and 2140 bytes into the image. The conditional loop had zero scheduled visits at +44 before the first slot-4 prime. Read the [exposure correction](NEXT.md) before interpreting the arithmetic below.

The draft counted planned and actual entries and visits. One visit means processing one descriptor. Scheduled visits include primes and warmups. Keep traces and local conditioning separate.

| Per process | H00 | H44 |
| --- | ---: | ---: |
| Scheduled visits at +0 | 16,352,000 | 1,600,000 |
| Scheduled visits at +44 | 1,600,000 | 16,352,000 |
| Visits at each of +4, +16 and +64 | 1,600,000 | 1,600,000 |
| Visits for each target file X4 and Y4 | 1,600,000 | 1,600,000 |

The common position has 174 scheduled batches and each other position has 20. Each job excluding startup gives the common position 3,368,000 visits and each other position 400,000. Each scored file has 16 scored batches per process. Conditioning contributes 356,352 visits at the common position and 40,960 at each other position. Trace counts are 50 and 5 respectively.

Count the preceding scheduled visits **before** each slot-4 prime. Define the lead as visits at the common position minus visits at the other target position, cumulatively from process start. The first prime of each job must have an identical positive lead `L` in both contexts. Compare all 768 matched first primes with the plan, whose leads range from 3,040,000 to 14,752,000. The first quartet adds two scored batches per side and one extra prime on its initial side. Put `s = +1` if that initial file is X4 and `−1` if it is Y4. The second prime must see `L + s × 80000` in H00 and `L − s × 80000` in H44. Equal totals alone do not establish exposure before the target.

## 4. Primary measurement

For each job, build, assignment, context and round, use **only scored positions 2 and 3** in each target quartet. ABBA supplies BB, BAAB supplies AA. Use physical slot receipts to recover one X4 pair and one Y4 pair. Both times in a pair must refer to the same file, entry address, descriptors and work count of 80,000 visits. The first activation follows the opposite file and the second follows its own file. The prime stays out of this statistic.

For positive integer batch times in ns let `a` be the shorter time and `b` the longer. The repeat gap is `g = 100 × (b − a) / a` percent. It can be zero. Never divide one gap by another. The first middle batch follows the other file. The second follows its own file. Both get the same local conditioning, so this gap can reflect a change in recent execution history.

1. In each context `h` and host build `bld` take the ordinary median gap **separately** for X4 and Y4 over 48 rounds × U/V = 96 processes. Average the two central values for even counts. Call them `X(h,bld)` and `Y(h,bld)`. Pool neither builds nor contexts. Taking a median of within-process gap differences changes the question.
2. Compute `Δ(h,bld) = Y(h,bld) − X(h,bld)` and `T(bld) = Δ(H00,bld) − Δ(H44,bld)`. Average D and E with equal weight to obtain `Δ00`, `Δ44` and the single primary contrast **`T = Δ00 − Δ44`**, in percentage points.
3. Report the two contributions `X(H44) − X(H00)` and `Y(H00) − Y(H44)` with the same equal weighting. Their sum must equal T. A positive T can come from just one file.
4. Repeat the calculation on the two equal-work slot-0 files for a specificity check `T_equal`. Both files in a given context execute at its common position. Use the same round draws as for the target. Do not subtract this check from T.

**Worked example.** If the X and Y medians are 2% and 5% in H00 and 3% and 4% in H44, then Δ00 is +3 points, Δ44 is +1 and T is +2. The gap narrowed. Its ordering did not reverse. If the H44 medians are 5% and 2%, then T is +6 and the point estimates reverse. The decision still needs the checks below.

## 5. Uncertainty and decisions

Use the same 2,000 draws of 48 zero-based whole-round indices with replacement for every quantity. The design fixes 96,000 calls to `randrange(48)` from one Python 3.15.2 `random.Random(74049001)` instance. Retain both contexts, host builds, U/V, jobs and orders whenever a round is drawn, including multiplicity. Recompute medians and contrasts **inside** each draw. Do not subtract endpoints of separate bootstrap intervals. Report the 50th smallest and 50th largest raw draw values as pointwise 95% percentile endpoints.

For clock sensitivity allow one nominal 24 MHz tick `t = 125/3` ns on each recorded duration. For each middle pair use

```text
low(g)  = 100 × max(0, (b − t)/(a + t) − 1)
high(g) = 100 × ((b + t)/(a − t) − 1)
```

If `a ≤ t` the affected job's gap decision is unresolved. Keep all raw records. Otherwise compute the lower and upper medians separately within each draw. For subtraction use lower minus upper and upper minus lower. For averages combine like endpoints. For the guarded interval select the 50th smallest lower draw and 50th largest upper draw. Use exact rational comparisons before rounding. Apply this to both contexts, T and T_equal. The guard is a sensitivity allowance. It does not guarantee coverage.

**Decision order.** Apply these rules to C-H3. Report the same checks for the three descriptive jobs without promoting a result. Retain every cell and all total-time summaries for any complete, intact session.

1. An integrity failure invalidates the entire session. Stop and preserve the evidence. No inference from a partial run.
2. In **each** context apply the v2 signed elapsed-time controls to this job, separately for D and E. Require both guarded equal-work intervals inside [0.995, 1.005] and both guarded 2% intervals inside [1.015, 1.025]. Include endpoints. One miss among these eight controls voids only this job's cross-context decision. Also report the tight v2 counts using [0.9975, 1.0025] and [1.0175, 1.0225]. There is no small-effect verdict here.
3. If the tick bound is undefined for a target or slot-0 middle pair, stop this job's decision as unresolved. If the guarded interval for T_equal excludes zero, flag a same-position difference and also stop this job's decision as unresolved. The two slot-0 files occupy one position within a context, but both their position and file identities change across contexts. An alarm cannot diagnose a cause. A quiet check cannot prove equivalence.
4. Call a **positive interaction** only if the guarded lower bound of T exceeds zero and both unrounded build-specific point contrasts are positive. Call a **negative interaction** only if the upper bound is below zero and both build contrasts are negative. Otherwise the result is undetermined. A bound touching zero or a build tie does not qualify.
5. Report ordering separately. Reserve **reversal toward the less-used position** for a positive interaction with guarded Δ00 wholly positive and guarded Δ44 wholly negative, with both builds' point differences agreeing in each context. The converse signs and a negative interaction support reversal toward the common position. If both guarded context differences and all four build-specific Δ points are strictly on the same side of zero, describe which file has the larger gap in both contexts, even when T is undetermined. Otherwise leave the ordering unresolved. A same-side observation can coexist with an interaction.

Only the C-H3 interaction decides the primary question. Pattern descriptions do not rescue an undetermined interaction. These intervals share rounds, and builds share a host. Report pointwise uncertainty without simultaneous-coverage, equivalence or minimum-speedup claims.

## 6. What to report

The proposed splits by first sequence and assignment separately hid the effect. For the [reanalysis](NEXT.md), keep the first and second quartets distinct, cross the initial ABBA/BAAB sequence with U/V and show signed times. A reversal alone cannot select a remedy. There was no H00/H44 session to classify.

Two issues also preclude copying the draft checks unchanged.

- Rule 5 permits a same-side ordering when the interaction is undetermined. The archived `check_decisions.py` returns early for a zero interaction and loses that information. For example, both context differences can be clearly positive and equal while T is zero.
- In the archived schedule slot 4 comes first in C-H3 in eight rounds per role. H00 first versus H44 first splits 1/7 in IaUD and IaVE, 7/1 in IaVD and IaUE. Pooling U and V within a build hides that imbalance.

Retain whole-round resampling, paired inputs, signed controls, the clock check, total-time summaries and the no-replacement rule in any applicable future work. See [two-file warm-ups](EXECUTION.md) for the checks that replace one-sided priming.
