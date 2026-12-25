# Does a small code displacement change NEON reverse-search throughput?

24 December 2026 · Protocol v2 · Prospective control · Apple M5 Pro · SIMD.cr `e1c78fe4787c43eedfcf32f2f8340936bf15eee0`

**Scope.** Compare the same instructions at five positions, once. This tests sensitivity to code placement in two specific caller shapes. It cannot measure a candidate speedup, establish general resolution or qualify a release. Keep the library, dispatch, candidate R, consumers, historical verdicts and the separate held-out study untouched. Do not run the proposed longer-label reversal.

**Review point.** Stop after the static build and offline checks. Show the frozen protocol and its digest to the user before executing any native probe, including guard, dry and warmup modes. A change to a frozen decision or input requires a new version disclosed before its use. No discretionary sample extensions.

## 1. What moves

Use two independent release builds D and E of each path on macOS 27.2 arm64, Crystal 1.22.3, LLVM 23.1.7. Use the same 178 library source blobs in all builds. The experiment changes only the isolated driver and linked layout.

- **I** retains the inlined calibration sample. Require all 390 object words and 46 relocation records of its unpadded body to match the prior sample.
- **O** adds `@[NoInline]` to the driver's `reverse` and `paired`. Require actual calls from the sample to the selected caller, then the public reverse wrapper and NEON helper. The forward operation remains inside `paired`. Check the path in the final images. The annotation alone is insufficient.
- Place 0, 4, 16, 44 or 64 bytes of unreachable padding before the entire group of measured functions. Move the remaining padding after the group so the text extent and later addresses stay fixed within a path. Preserve the fixed gaps within each group. Every entry, local call and load loop must move by the specified displacement. The entire body at each position must fit inside one 4 KiB instruction region. Check the linker map, file bytes, relocation targets, data fields, literal contents and calls. Only re-encoded branch displacements to the same external destinations may differ. Require identical instruction words along each untraced hit path after shifting.
- Check both builds agree at every position. The steady nonfinal descriptor-to-descriptor instruction counts, including loop maintenance, must be 44 direct and 78 conditional for I, 84 direct and 146 conditional for O. O includes 69 and 131 respectively inside called functions. Exclude batch setup, the outer traversal transition and the timer. No debugger timings enter the study.

The unshifted I sample starts at `0x478`. For O, `reverse`, the wrapper, the helper, `paired` and the sample start at `0x524`, `0x540`, `0x6f8`, `0x7c4` and `0xa44`. Those offsets preserve the low nine bits of the earlier pilot entries. At +44 the two O reverse-load instructions lie at offsets 124 and 0 modulo 128, matching the pilot. This describes code addresses without assuming an instruction-fetch width. The original harness had different larger-scale spacing and launched separate processes. A small result here cannot rule out sensitivity to those differences. The I and O absolute times do not isolate the cost of inlining.

## 2. What stays fixed

Use exactly four jobs. Every slice has 16,384 bytes. Change indices 3 and 16,380. Check the direct answer 16,380 and the conditional pair (3, 16,380), packed as `(3 << 32) | 16380`. Both operations use public Auto dispatch, NEON active and tracing off while scoring. The conditional caller executes forward search first, then reverse search only after a hit.

| Job | Caller | Distinct pairs | Exclusive ends modulo 16 KiB |
| --- | --- | ---: | --- |
| D-H3 | Direct | 1 | +0 / +0 |
| D-H3r | Direct | 16 | +0 / +0 |
| D-I3r | Direct | 16 | +131 / +133 |
| C-H3 | Conditional | 1 | +0 / +0 |

Each traversal visits 16 descriptors. Repeat one pair 16 times or use a round-specific permutation of all 16. Use one 96-page data mapping per process, held across all jobs, with the left and right origins separated by three pages and successive pairs six pages apart. Keep the 16-entry descriptor buffer at offset 2,048 in a 16 KiB page and verify the actual pointer and stride. The initial reverse loads in I3r cross 128-byte lines inside a page. The control deliberately has no page-split or long-suffix job. C-H3 exercises the reverse call that conditional equality skips.

**Check the actual load addresses.** In each dry and scheduled process require one 16 KiB-aligned image base across every job and file, including trace checks. For each activation verify the entry equals that base plus the path's sample offset plus k, and the data symbol equals base plus `0x8000`. Require one arena base and one 16-element descriptor pointer throughout the process. The one-element trace input uses its own pointer. The separate guarded oracle deliberately holds two resident images and uses guarded storage. Keep full addresses by process. A violation invalidates the session. Equal allocation sizes alone do not prove address equality.

## 3. Six conditions and one fixed budget

Each role has its own X and Y files per condition. X always uses the base image from build D. Y uses the specified position from build E. Matching images from D and E must have identical bytes. Use separate files for both zero-displacement conditions and a seventh, unshifted warmup pair. This balances scored file exposure. Verify file identity, state reinitialization, feature bits, tracing state, arguments and unload receipts outside the inner clock. U/V swaps logical labels. File identities differ and physical backing pages are uncontrolled. Interpret a shift effect as an association with these placements in these files, without assigning a hardware cause.

| Condition | Y displacement | Scored traversals per batch | Numerator / denominator |
| --- | ---: | --- | --- |
| Equal | 0 | 5,000 each | Y / X |
| Extra | 0 | 5,100 versus 5,000 | Longer / shorter |
| Four displacement conditions | 4, 16, 44, 64 | 5,000 each | Shifted Y / base X |

U assigns A to X and B to Y. V swaps those labels. At freeze assign two jobs longer A and two longer B by a sealed random permutation, fixed across roles and rounds. Only the extra condition changes work. Label swaps balance order and never reverse the displacement contrast. Do not divide a work or shift observation by a separate equal-work measurement.

Use 48 rounds with seeds 73001–73048. Each round comprises eight serial fresh processes, one per path × host build × assignment. Balance launch position and ordered neighbors in blocks of eight rounds. Balance job order in blocks of four and condition order separately per job in blocks of six. Match these schedules, descriptors, first sequence and environment padding within the round. Use every padding length 0 through 240 in steps of 16 once per 16 rounds. For each job and condition, start ABBA eight times and BAAB eight times per 16 rounds. The actual schedule, assignment commitment, 384 process inputs and bootstrap draws are fixed before collection.

1. Start each process with six alternating direct H3 warmups of 30,000 traversals.
2. Start each job with two warmups at 5,000 traversals. Each condition then runs one ABBA and one BAAB quartet. Prime each quartet with its first label at its actual work count. Each scheduled untraced activation also runs 128 conditioning traversals outside the measured sample.
3. Before each of the five groups, verify dispatch on one pair through all fourteen files. Trace visits, load and unload, checksums and record writing are outside the scored interval.

| Population | Per process | Full session |
| --- | ---: | ---: |
| Fresh processes | — | 384, 192 per path |
| Warmups | 14 | 5,376 |
| Quartet primes | 48 | 18,432 |
| Scored batches | 192 | 73,728 |
| All scheduled batches | 254 | 97,536 |
| Scheduled pair visits | 22,752,000 | 8,736,768,000 |
| Additional conditioning visits | 520,192 | 199,753,728 |
| Additional single-pair dispatch checks | 70 | 26,880 |

## 4. Admission and integrity

- Before collection require the frozen hashes and installed file identities, static checks, synthetic recovery tests and a native guarded oracle on every distinct image with NEON active and disabled. Use the UD host per shape with the five distinct offsets and both masks (20 guard invocations). Independently verify byte identity of all duplicates. Run one dry process per installed role (8) on the first scheduled input through every file. Guards use no additional conditioning. Dry runs exercise the order with one conditioning traversal and one sample traversal per untraced call, suppressing durations. These 28 prerequisites supply no study observations and are separate from the 384 measured processes. If a prerequisite fails, do not start.
- Use one session on the recorded host. Keep AlDente and system settings unchanged. Require both configured power modes at 2 and record either source label before and after each launch. Prevent idle sleep for collection only. Poll before each launch. Require total CPU below 480%, peak process below 205% and build CPU below 10%. No competing build, active profiler or active CST job. Wait three seconds between rejected polls. After 120 rejections pause at the unstarted launch. Resume only after revalidating the exact prefix, hashes and clock continuity and observing four consecutive quiet polls.
- At each journal event record three parent uptime / Darwin raw clock / uptime brackets, in order. Allow 2 ns for rounding on each side. Intersect all offset bounds. Require monotone clocks, event uncertainty at most 1,000 ns and a nonempty session-wide intersection including pauses. Each child's final relative timestamp and sum of inner durations must fit within its parent wait. Check every inner duration against its enclosing bracket.
- Verify all returned integer durations against the decimal and bit representations, all scheduled labels, permutations, addresses, input counts, expected sums and receipts. Preserve raw records, admission waits, process resource use, power and failures. Keep the assignment key separate. Seal the complete input and raw output identities before evaluating any effect. This is procedural separation on one account.
- Never replace a started process or drop an observation. A child failure, malformed or incomplete launch, clock discontinuity, identity mismatch or other integrity violation invalidates the entire session. Keep its evidence. An admission pause is allowed only before a process starts. No performance-based early stopping or rerun.

## 5. Estimation frozen before collection

Report each path × host build × job × condition separately. There are 96 cells. For one cell, a round contains the two U and V processes. In each quartet pair positions 1–2 and 3–4, always orienting as in section 3. Use total integer batch nanoseconds. The work control deliberately changes the visit count. Normalizing by visits would remove its signal.

- **Primary.** Pool 48 rounds × 2 assignments × 2 orders × 2 pairs = 384 log ratios. Report the exponential of their median. For an even count this is the geometric mean of the two central ratios. Each round retains its eight adjacent pairs together. There is no preliminary within-round average, trimming, fastest-batch selection or division by another condition.
- **Intervals.** Resample 48 whole round indices with replacement 2,000 times using the same frozen matrix for all cells. Generate it in draw-major order with Python 3.15.2, one `random.Random(73049001)` instance and 96,000 calls to `randrange(48)`. Keep host builds separate. Recompute each statistic in each draw. Use the 50th smallest and 50th largest values for a pointwise 95% percentile interval. Show raw endpoints. For the primary decision widen outward on the log scale by one nominal 24 MHz tick relative to the median of the cell's 768 original batch durations. With `M` in ns and `g = 1 + (125/3)/M`, divide the lower ratio by `g` and multiply the upper by `g`. Decide using exact squared ratios. The tick allowance does not guarantee coverage.
- **Total time.** Report the ratio of summed numerator durations to summed denominator durations and its whole-round interval. Also report the geometric mean of the 96 per-process total ratios with its interval. Neither interval receives the tick allowance or determines a pass. Identify the three rounds with largest absolute change in log total ratio when omitted, with both sums and direction. Break ties by earlier round. Keep every round in the official results.
- **Diagnostics.** Report the share of all 384 ratios in [0.999, 1.001]. Also give separate pooled estimates by U/V assignment, by sequence order and by consecutive 16-round block. These summaries do not gate the placement decision. A typical result cannot certify protection against intermittent costs.
- Reconstruct the primary and total results with an independent implementation from the sealed integer records. A disagreement affecting classification leaves the session unresolved. Report pointwise intervals as such. The cells share rounds, and D and E replicate builds on one host. Do not claim simultaneous 95% coverage or generalize across machines.

## 6. Decisions

**Version change before native data.** V1 was never run. V2 changes only control eligibility for the eight placement decisions. The integrity requirements in section 4 still apply to the whole session. If integrity fails, stop and preserve the evidence. Otherwise, judge each path × job on its four controls, equal and extra work in each of D and E. A control miss has no effect on any other path × job. Report every estimate, including totals and void cells.

**Why the local gates.** Applying the frozen statistic to 96 historical inlined controls gave the following counts. Each job has equal work at the 1%, 2% and 5% doses and extra work at 2%, in X, Y and AB modes on both builds. Orient equal work by the U/V swap (B/A in U, A/B in V), including the single-file modes. Orient extra work longer over shorter.

| Historical job | Inside tight bands | Inside wider bands |
| --- | ---: | ---: |
| D-H3 | 24/24 | 24/24 |
| D-H3r | 18/24 | 24/24 |
| D-I3r | 0/24 | 19/24 |
| C-H3 | 24/24 | 24/24 |

On D-I3r the median guarded width was 0.006094 for the 18 equal-work controls and 0.006029 for all 24, against a tight band width of 0.0050. Descriptor offset tracked absolute batch time. The 576 historical equal-work processes showed no material association between offset and within-process pair noise. These historical observations explain the revision. They supply no study observations, correction or extra decision rule.

Use the entire guarded interval for each control. Both endpoints count. Assign the first applicable tier.

| Tier | Equal work in each build | Extra work in each build | Eligible outcomes |
| --- | --- | --- | --- |
| Tight | [0.9975, 1.0025] | [1.0175, 1.0225] | Small, placement-sensitive or undetermined |
| Wide only | [0.995, 1.005] | [1.015, 1.025] | Placement-sensitive or undetermined |
| Void | At least one of the four controls misses its wider band | | Void for this path × job, regardless of displacement |

For a nonvoid path × job, apply the following fixed rules.

| Classification | Criterion in both host builds | Implication |
| --- | --- | --- |
| Small at tested positions | Tight tier and for all four shifts each complete guarded interval is within [0.995, 1.005] | Matched-position comparisons are worth testing for that path and job. Validate the estimator prospectively on a separate study before using it to gate a candidate. |
| Placement-sensitive | For the same shift both lower bounds exceed 1.01 or both upper bounds are below 0.99 | A single layout cannot support a 1–2% claim there. Pin placement and revalidate or sample layouts as an experimental factor. |
| Undetermined | All other results, including disagreements or touching an outer threshold | Keep the question open. No extension or second attempt to chase a boundary. |

The small-position rule includes equality at its endpoints. The placement-sensitive rule is strict. Report total-time warnings and role disagreement even on a small result. A single sensitive path rules out a general single-layout claim. Only eight small results support the limited all-tested conclusion. No outcome authorizes a library change or candidate timing.

**Predictions to distinguish.** If close agreement survives moving the body, intervals stay near one. A repeated positive 44-byte effect on D-H3 with a negative one on D-H3r or D-I3r would reproduce the earlier direction in a different harness. If pair agreement breaks down, the mass near one can shrink while intervals widen. None establishes a unique microarchitectural cause. These finite shifts do not sample arbitrary link layouts.

**Additional prediction only.** In I the two direct reverse-load instructions occupy offsets 124 and 0 modulo 128 at +64. At +44 they occupy 104 and 108. If straddling that instruction boundary matters, I may show the corresponding effect at +64 while O shows it at +44. All four displacements retain identical decision rules.
