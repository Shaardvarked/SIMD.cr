# NEON background experiment review

> **The raw data is gone.** On 26 December 2026 the owner deleted most of the
> `SIMD.cr-archive/` folders that this page names. Their written reports are in
> `SIMD.cr-archive/2026-12-26-old-reports/`, under the same folder names.

**Withdrawn before implementation** · 24 December 2026

Opus, Gemini and Fable independently recommended stopping. The proposed comparison would move both the background work and the position that receives its first full batch during scoring. A large interaction could appear even if cumulative use had no effect. No H00/H44 session took place.

This is the project edition of the [combined review and its source list](#source-record). It incorporates the offline checks below. The [exposure addendum](NEXT.md) gives the five-batch table. The [withdrawn protocol](PROTOCOL.md) describes the original question.

## What changed the decision

V2 alternated files in quartets of four scored batches. With order ABBA, it actually ran **A | A B B A**, with one unscored prime before the bar. B's first full batch could enter scoring. BAAB exchanged the roles. A and B were logical labels. U mapped A to file X and B to Y. V reversed the mapping. Two warm-ups on other files had already exercised X's +0 loop. The displaced Y loop had no such coverage.

In the inlined conditional caller, the first full shifted batch took about 4.85% longer than the next one. The three later median differences were each below 0.1 log point in magnitude. Within a quartet, the repeat gap is the absolute difference between the middle two times divided by the shorter time. Across the four shifts, the median gap on Y minus the median gap on X fell from **+6.07 points [4.09, 7.38]** in the first quartet to **+1.13 [−0.07, 2.30]** in the second. This split is post hoc. The result for +44 alone depends on the treatment of the two builds.

The old separate splits by starting order and assignment masked when Y first occupied the middle. These are the median gaps for Y's middle pair, grouped by the first sequence in each condition.

| First sequence | U | V | Pooled |
| --- | ---: | ---: | ---: |
| ABBA | **8.78%** | 3.01% | 5.61% |
| BAAB | 2.50% | **7.12%** | 4.78% |
| Pooled | 5.41% | 5.20% | — |

The two bold groups put Y in the middle of the first quartet. Grouping by the first sequence alone mixes them with cases in which Y led with an unscored prime.

## What remains variable

- A diagnostic deletion of adjacent pairs containing a first batch moves the build D ratio at +4 from 1.0191 to 1.0103. The median interval width across eight shifted cases goes from 0.0234 to 0.0246. These use a separate 1,000-draw analysis. The [official guarded v2 widths](../2026-12-24-neon-displacement/V2.md#what-moving-the-code-showed) range from 0.01653 to 0.04894, with median 0.02243. A typical half-width is a poor substitute for the interval at a particular position.
- Adjacent Y/X ratios across positions have about 7.5% dispersion in **both** quartets, compared with about 1.4% at the same position. Here dispersion is `100 × (exp(MAD(ln(Y/X))) − 1)`.
- Batches cluster near 197, 216 and 234 µs, with a slower tail. Grouping by cut points at 206, 224 and 250 µs, 73% of neighboring scored pairs in the second quartet share a group at the same position, against 41% across positions. Within the fastest group the medians were 197.3 and 197.7 µs. Those bins were chosen after inspection.
- All observations are from one boot on one Mac. The preceding work may matter. The data do not identify a cause for the speed levels. Power state varies with session time. Keeping images loaded between batches remains an untested hypothesis. No separate study is planned.

## Why even a reversal would be ambiguous

These are **saved simulations**, with different assumptions about what happens when the initial position changes. The denominator in each column is all simulated sessions for that row. The last two columns require the control and same-position checks to pass. A reversal is a subset of the positive calls.

| Model | Sessions | Positive before checks | Positive after checks | Reversal after checks |
| --- | ---: | ---: | ---: | ---: |
| Opus, full exchange of the v2 distributions | 1,000 | 98.2% | 92.4% | 56.2% |
| Gemini, change restricted to first quartet | 400 | 98.8% | ≈94.5% | 62.3% |
| Fable, resampled first-batch component | 300 | 80.0% | **76.0%** | 10.0% |
| Fable, transient slowdown model | 200 | 98.0% | 98.0% | 73.5% |

The original synthesis gives 80% for Fable's resampling. In the saved rows 240 of 300 interactions were positive, 228 remained positive after checks, and 30 of those were reversals. Opus's full exchange is a stronger assumption than moving only the first batch. The range across models is a sensitivity comparison. It gives no probability for an actual run. The saved Gemini output provides rounded categories. No simulations were rerun.

## Decision for SIMD.cr

The investigation is closed. [Candidate R is not pursued](../../history/CAPABILITY-PLAN.md#candidate-r-not-pursued). Its pilot ran one warmed build per process, so the [two-file correction](EXECUTION.md) does not address that pilot's miss. No repeat pilot or candidate timing is planned. The [performance limits](../../history/CAPABILITY-PLAN.md#evaluating-a-new-reverse-search), dispatch and v2 estimates stand.

## Source record

The original `SYNTHESIS.md` and its linked audits are in the local sibling archive `SIMD.cr-archive/2026-12-24-neon-background-challenge.eEVCV1Hl/`. The [withdrawal record](DESIGN.json) pins that file and the other original inputs.

| Source within that archive | Evidence |
| --- | --- |
| `run.5FC8NIwm/AUDIT.md` | Opus, design and statistics |
| `run.3UmwAPnU/AUDIT.md` | Gemini, hardware, compiler and harness |
| `run.11mhOE1t/AUDIT.md` | Fable, first-batch hypothesis and priming check |
| `synthesis-checks/` | `firstrun.py`, `claims.py` and `final.py` with saved outputs |
| `synthesis-checks/shift44.py` and `shift44.txt` | Subsequent R closure check using the [23 December pilot medians](../2026-12-23-neon-paths/medians.csv) |

The three v2 scripts reproduced the supplied text byte for byte on the closed `records.csv`. The independent replay matched the 97,536 exported rows to 124,416 loader receipts including traces, recomputed timing from the stored duration bits and counted the saved Opus and Fable simulation outcomes. Reproduction commands and the linked original reports are in `SIMD.cr-archive/2026-12-24-neon-priming.VpaG9k0w/README.md`. The [closed v2 record](../2026-12-24-neon-displacement/V2.md) retains all 48 rounds, including void cells.

The separate `shift44.py` replay matched its saved output byte for byte. The [R decision](../../history/CAPABILITY-PLAN.md#candidate-r-not-pursued) uses the pilot that ran one build per process. The closure checks and the original document versions for the earlier source hashes are in `SIMD.cr-archive/2026-12-24-neon-r-closure.WA5SBZ9D/README.md`.
