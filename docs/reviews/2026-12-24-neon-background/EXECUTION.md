# Warm both files before scoring

The [H00/H44 proposal](PROTOCOL.md) was **withdrawn before implementation**. This page records checks for the next separately approved comparison that uses paired quartets. It supplies no launch plan or permission to time anything. The [original execution draft](README.md#design-identities) remains archived.

## Prevent first batches from entering scoring

A quartet is four scored batches. Before **every** quartet, run the other label first, then the leading label, both unscored. Do this for controls and test cases alike.

| Scored order | Two full primes | Scored batches |
| --- | --- | --- |
| ABBA | B A | A B B A |
| BAAB | A B | B A A B |

Each prime uses its label's actual file, job, loop, inputs, descriptor order and full work count. In the v2 geometry that means 5,000 traversals of 16 descriptors, or 5,100 for the longer label in the extra-work control. Preserve the unscored durations and order. Warm-ups on other files, short conditioning and trace checks never substitute for these primes.

1. Before collection, check the complete proposed order against the predeclared inputs. After collection, check the complete receipt stream independently against the same inputs. Require the scheduled groups, files, counts, ordinals and phases exactly. No replacement, extension, reordering or selective deletion.
2. Verify the two primes and four scores as a contiguous block. A file's first full batch of the job must never be scored, even when another file shares its address. Reject a missing or mismatched prime as a schedule or receipt failure. Stop on integrity failure.
3. For each process, map the actual image base, measured entry and caller branch to the executed loop using the verified disassembly. Count prior scheduled visits by loop position and track each file's first batch within the job separately. Report local conditioning and trace traffic separately. The [v2 exposure correction](NEXT.md) shows why one shared entry is insufficient.

### Driver capacity

The archived driver cannot simply accept extra rows. `native/probe.cr` checks for 254 rows of 26 fields, `native/loader.c` fixes `N_BATCH = 254` and adds five traces per file, and `records.py` expects fixed record counts and offsets.

| Four jobs, six startup rows, two warm-ups per job | Scheduled rows | Loader receipts with 70 traces |
| --- | ---: | ---: |
| V2, six conditions, one prime | 254 | 324 |
| Six conditions, both labels primed | 302 | 372 |
| Five conditions, both labels primed | 254 | 324 |

The two-prime count is `6 + 4 × (2 + conditions × 2 × 6)`. To retain six conditions, rebuild the driver and update counts, parser, balance checks and fixtures together under a new manifest. Five conditions fit only if a shifted slot can be omitted prospectively while retaining the required coverage, both controls and the stated trace inventory. Matching the row count alone does not validate a driver. No slot was dropped and no driver changed here.

## Check whether priming worked

Specify the eligible panel, assignments, resampling and interpretation before data. For v2 comparability the reference panel is **I C-H3**, unchanged code, shifted Y files in slots 2–5 and their +0 partners, both builds and U/V. Analyze any other caller, geometry or implementation separately. If a future study lacks a comparable panel, record that limitation. Never use a candidate speedup as proof of priming.

- **Primary warm-up diagnostic Q.** Number the two quartets in actual chronological order within the same process, job and condition. For each, select only scored positions 2 and 3 when they are the same shifted file. Count a slow first batch when `25 × t2 > 26 × t3` using integer elapsed times for equal work. Exactly 4% does not count. Compute the share separately for each quartet, then subtract the second share from the first. Never include primes in Q.
- **Positive control.** In the first quartet only, when a shifted file leads, compare its unscored lead prime with its own scored position 1 using the same strict test. Compare the share with that for +0 leaders. The lead prime remains the file's first full batch of the job. If there is no detectable lead-prime excess, a small Q alone cannot establish that warming both files removed the effect.
- **Reporting.** Give counts, denominators, both shares, Q and the lead-prime contrast. Cross the initial ABBA/BAAB sequence with U/V. Show the signed `100 × ln(t2/t3)` alongside the indicator, signed adjacent Y/X ratios for positions 1/2 and 3/4, and both total-time measures. Keep the signed extra-work control oriented longer/shorter. Retain the [clock and integrity checks](../2026-12-24-neon-displacement/PROTOCOL-v2.md#4-admission-and-integrity) and the performance study's own controls.
- **Uncertainty.** Resample whole rounds together, recomputing shares and differences within each draw. Preserve assignments, builds, conditions and chronological order. Report pointwise intervals and keep the elapsed-time tick sensitivity analysis separate. Empty groups make the diagnostic unavailable. A clear residual first-quartet excess is a reason to question comparability. The diagnostic cannot qualify code, void a historical cell or repair an absent control.

For an unchanged, comparable I C-H3 panel, Fable proposed comparing Q with half the historical excess, 0.121. That is a possible interpretation for advance review, outside the library's performance gates. A positive lead-prime contrast and an upper bound on Q below 0.121 would support a reduction of the original excess. An interval spanning 0.121 would leave the size of the reduction open. Report any reversal in sign. No threshold for a new session has been approved.

### Historical reference

The [closed v2 records](../2026-12-24-neon-displacement/V2.md) give the following post hoc results with 2,000 archived draws. Bounds are the 50th smallest and 50th largest differences. The shifts are pooled for this diagnostic only.

| File class | First quartet | Second quartet | Q [95%] | First lead prime slower than position 1 by over 4% |
| --- | ---: | ---: | ---: | ---: |
| Shifted Y | 199/384 | 106/384 | +0.242 [0.167, 0.318] | 200/384 (52.1%) |
| X at +0 | 73/384 | 83/384 | −0.026 [−0.081, 0.029] | 77/384 (20.1%) |

One reviewer used `100 × ln(prime / t1) > 4` for the positive control. That slightly stricter threshold gives 75/384 (19.5%) on X. The table uses the same arithmetic 4% test for both columns and the prime control.

### Offline acceptance

[The checker](priming.py) accepts only predecoded batch descriptions. It has no timing, scheduling, installation or loader code. It checks one condition at a time after the caller validates the complete inventory and resolves the expected file identities and loop addresses. Run `python3 -IB test_priming.py` from this directory. The tests reject the archived one-prime pattern, check the exact 4% boundary and swap the chronological quartets in a synthetic example. Swapping must reverse Q for that example while leaving a pooled absolute gap unchanged. These checks cannot establish the effectiveness of priming on hardware.
