# NEON `last_mismatch` on Apple M5 Pro

> **The raw data is gone.** On 26 December 2026 the owner deleted most of the
> `SIMD.cr-archive/` folders that this page names. Their written reports are in
> `SIMD.cr-archive/2026-12-26-old-reports/`, under the same folder names.

22 December 2026 · Follow-up to Claude's independent review · SIMD.cr `b12569ed15300e677d59effed4a44da294484a0a`

**Keep the existing implementation.** Moving the trace call out of the untraced path really does remove work. The change by itself made all ten ordinary repeated-hit tests faster by more than the required margin. But with 16 pairs rotating at common offsets, searching forward before searching backward changed the result. That caller had 22 regressions with the tracing change alone and five with the tracing change plus a first-window page guard. Forcing the compiler to inline the kernel introduced a separate sensitivity to the position of the instructions.

### The case that decided it

The benchmark reads two 16 KiB slices on a machine with 16 KiB pages. Their exclusive ends are 131 and 133 bytes into their respective pages. The first difference is at byte 3, the last at byte 16380. The last 16 bytes of each input cross a 128-byte line. **Neither read crosses a page.** The same 16-pair layout was used for both forms of the public call, with baseline and variants matched within each study.

| Original link, ns per invocation | Current | Tracing moved out | Tracing moved out and guard added |
| --- | ---: | ---: | ---: |
| Reverse search alone | 10.569 | 4.343 | 4.272 |
| Forward search, then reverse on change | 10.173 | 14.184 | 13.817 |

The second row reverses the first row's ranking. Both regressions persisted after the code was shifted 44 bytes. On the concentrated `+8/+8` page-split layout a guarded conditional search did much better, falling from 39.294 to 7.461 ns. The library cannot choose between those outcomes using the input length. No new API, dispatch policy, wider implementation sweep or consumer change follows from this study.

### What the review established

| Question | Evidence and decision |
| --- | --- |
| Can the wrapper avoid register saves? | Yes. Its public stack frame fell from 80 to 16 bytes while the original NEON backend stayed out of line. |
| Is the shorter path enough? | No. A conditional call with fewer instructions and the same data loads still lost at both code positions. |
| Did the regular 16-pair layout matter? | Yes. The earlier two-word method went from slower to faster than the baseline at depth 16 when the ends were spread. Even a 32-byte move within one line helped. No single cache mechanism is established. |
| Was the equal-input slowdown a property of inlining? | It depended strongly on the linked position. All four tested placements where the 44-byte loop crossed a 4 KiB code division were slow on 256 equal bytes. The other ten were faster. |
| Does the guard solve the original split? | Yes for the first window on this machine. It spends most of the wrapper saving on ordinary repeated hits. A split confined to the second window remains. |

### How to read the evidence

`leaf` moves tracing to a separate return path. `leafin` also forces inlining of the NEON kernel. `cut` adds a Darwin page guard to `leaf`, and `cutin` adds it to `leafin`. Claude proposed `leafin` and `cutin`. I also tested their components to separate the effects. The suffix `_s` marks a second link position. `d3` means three equal bytes after the highest differing byte. `+x/+y` denotes the two exclusive end addresses modulo 16384. Repeated uses one pair, fixed rotates 16 pairs at common end residues, and spread rotates 16 pairs at distinct residues.

Times are medians across processes of the seven-sample medians, in ns per invocation. Ratios compare variant to reference in the same round. Smaller is faster. Intervals are individual 95% bootstrap intervals over matched rounds. The protection limit is 1.05. There is no averaging of regressions against wins.

| Evidence | What to inspect |
| --- | --- |
| [Main decisions](TABLES.md) and [protocol](protocol.md) | Both link positions, complete primary verdicts and duplicate controls |
| [Caller study](transfer-plan/protocol.md) and [measurements](transfer.csv) | 144 further jobs, including the deciding counterexamples |
| [Address concentration](offsets/protocol.md) and [comparisons](offsets/comparisons.csv) | 44 jobs that vary one address property at a time |
| [Code position](placement/protocol.md) and [comparisons](placement/comparisons.csv) | The same frozen object at 14 positions plus duplicate controls |
| [Reproduction](REPRODUCE.md) and [review brief](BRIEF.md) | Portable evidence, independent replay, limitations and review questions |

The benchmark percentages below apply to the recorded executable, workload and host. All patches were tested in isolated source copies. This report preserves unsuccessful and unresolved results along with the improvements.

## What happened in the 64-round comparison

All comparisons below refer to the original and shifted links of the same configuration. The [measurement tables](TABLES.md) include all decisions on the four variants with the tracing change, and the [primary CSV](screenlong.csv) includes every variant. Each build has 50 inputs at each of two code positions. The two positions count separately.

| Change | Protected | Regressions | Overlapping limit | Noisy control | Repeated gains out of 10 | Split gains out of 12 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Forced inlining only, `inline` | 78 | 18 | 3 | 1 | 10 | 0 |
| Trace change only, `leaf` | 99 | 0 | 0 | 1 | 10 | 0 |
| Trace change and forced inlining, `leafin` | 89 | 9 | 1 | 1 | 10 | 0 |
| Guard only, `guard` | 69 | 19 | 11 | 1 | 0 | 12 |
| Trace change and guard, `cut` | 99 | 0 | 0 | 1 | 0 | 12 |
| All three, `cutin` | 98 | 0 | 1 | 1 | 10 | 12 |

The last two columns test different claims. The wrapper rule requires ordinary repeated gains. The guard rule requires split gains while protecting the other cases. A fast guard cannot salvage a rejected prerequisite. In particular `cutin` depends on `leafin`, and `cut` depends on `leaf`. The numbers support separating the two source changes proposed together.

### How strong is the control?

The first 64-round calibration had one noisy duplicate comparison. Following the protocol, all 50 jobs doubled their loop counts in the longer calibration, with 128 new rounds. That cleared all 100 controls. The candidate run used these longer jobs and 64 new rounds. It had one noisy control at the other code position, again on the additional 16 KiB `+512/+640` rotating job. Its copy/base ratio was 1.010 [0.982, 1.067]. The original calibration, longer calibration and primary comparison contain 89,600, 179,200 and 358,400 observations respectively. They remain separate.

Both tracing variants without forced inlining had favorable estimates on that job. The median of the shifted duplicate times divided by the median of shifted baseline times was 1.052 there. Pairing each round first gave 1.010. [The control distributions](distribution.csv) make the distinction visible. Their intervals do not override the failed control. Dropping this row, using the longer calibration in place of its concurrent duplicate, narrowing the job list after measurement or rounding the `cutin_s` upper limit to make it pass would all change the rules. The latter interval on 65 equal bytes, `+0/+0` fixed, was [1.03086050, 1.05025128].

### Ordinary hits and equal inputs tell different stories

| 16 KiB unless specified | Position | Base ns | Variant ns | Variant ÷ base with 95% interval |
| --- | --- | ---: | ---: | ---: |
| `leaf`, ordinary `+0/+0` d3, repeated | Original | 2.669 | 2.390 | 0.880 [0.854, 0.896] |
| Same | Shifted | 2.835 | 2.601 | 0.926 [0.907, 0.933] |
| `leaf`, 256 B `+0/+0` d16, fixed rotation | Original | 7.610 | 2.834 | 0.380 [0.372, 0.389] |
| Same | Shifted | 7.046 | 3.021 | 0.431 [0.427, 0.438] |
| `leaf`, 256 B equal, repeated | Original | 7.179 | 6.986 | 0.971 [0.963, 0.976] |
| Same | Shifted | 7.362 | 7.127 | 0.962 [0.957, 0.967] |
| `leafin`, 256 B equal, repeated | Original | 7.179 | 10.323 | 1.433 [1.421, 1.449] |
| Same | Shifted | 7.362 | 6.666 | 0.905 [0.896, 0.911] |

The strongest result for the wrapper is `leaf`. All ten repeated-hit upper limits were at most 0.941. It also reduced the large fixed-offset penalty without changing the NEON algorithm. The public register traffic, calls, code generation and resulting code positions change together. We cannot assign a cost per register or claim identical effects in other dispatchers.

Forcing inlining is a different intervention. With the tracing change, all nine regressions in the main screen were on equal lengths 64, 65 or 256 at the original position. The very same object, linked 44 bytes farther along, took 0.647 [0.641, 0.653] of its original time on the repeated 256-byte equality test. That direct comparison uses the two `leafin` timings. It removes the denominator change due to the two baseline positions.

### What the guard buys, and what it spends

The following cases use `cut` against the original baseline, one repeated pair, 16384 bytes. At both code positions, every primary split target clears both gain limits. The least favorable upper ratio on these twelve comparisons was 0.2991 or less. The least favorable upper signed difference was below −9.72 ns.

| Ends | Depth | Base ns | `cut` ns | `cut` ÷ base with 95% interval |
| --- | ---: | ---: | ---: | ---: |
| +0/+0 | 3 | 2.669 | 2.621 | 0.966 [0.949, 0.987] |
| +131/+133 | 3 | 2.699 | 2.623 | 0.977 [0.951, 0.993] |
| +0/+8 | 3 | 13.956 | 3.659 | 0.265 [0.262, 0.267] |
| +8/+8 | 3 | 21.541 | 3.709 | 0.174 [0.170, 0.175] |
| +3/+5 | 4 | 21.495 | 3.897 | 0.182 [0.179, 0.184] |
| +8/+8 | 15 | 21.541 | 7.185 | 0.333 [0.330, 0.336] |
| +24/+24 | 16 | 21.497 | 20.760 | 0.963 [0.951, 0.968] |

**Which baseline matters?** Adding the guard to the simpler tracing change costs 0.236 ns on a repeated ordinary `+0/+0` d3 input at the first position and 0.243 ns at the second. The paired `cut/leaf` ratios are 1.103 [1.083, 1.130] and 1.094 [1.076, 1.110]. The guard spends most of the ordinary-hit saving. Against `leaf` alone the first position saves 9.574 ns for one split stream and 17.242 ns for two. See [the matched contrasts](screenlong-contrasts.csv).

A two-case calculation puts this in perspective. With the first-position cost and one-split saving, the fraction at which the weighted difference changes sign is `0.236 / (0.236 + 9.574)`, about 2.4%. With two split streams it is about 1.35%. Those estimates assume a linear mixture of constant-shape medians. They cannot set a dispatch threshold. Branch history, short equal inputs, other depths and other code placements can change them. An independent uniform-end model gives a much smaller fraction. A page-sized stride can give a much larger one.

### The address hypothesis has two parts

A layout can make all code faster or slower, and also change which implementation wins. The primary screen shows both. With 256 bytes at depth 16 the unchanged code took 7.568 ns on 16 fixed interior pairs and 3.013 ns on 16 spread pairs. Moving only the right stream by one line reduced the time to 4.472 ns. The staggered comparison has the same loop count here. For the 16 KiB, depth-three input, fixed `+515/+517` took 10.581 ns and spread took 2.653 ns. Those ends cross a line on the first reverse load in both layouts. Neither layout splits a page.

| 256 B, d16, interior | Fixed variant ÷ base | Spread variant ÷ base | Spread ratio ÷ fixed ratio |
| --- | ---: | ---: | ---: |
| `inline` | 1.180 | 0.736 | 0.630 [0.613, 0.642] |
| `inline_s` | 1.150 | 0.776 | 0.676 [0.670, 0.683] |
| `leaf` | 0.388 | 0.910 | 2.350 [2.297, 2.396] |
| `leaf_s` | 0.435 | 0.937 | 2.180 [2.151, 2.196] |

The old inlining loss reverses on spread pairs. It does more than fall inside a 5% equivalence band. Much of the tracing change's large relative advantage also disappears when the baseline no longer has that severe penalty. The [interaction table](screenlong-interactions.csv) computes all three quantities within matched rounds. It does not divide medians after the fact. None of these observations proves an exact L1 conflict, and they do not excuse a regression on a real workload where offsets are shared.

## Why the caller changes the decision

The tracing-only and tracing-plus-guard variants had no clear regression when timed as standalone reverse calls in the primary study. That left a consequential question open. Does this result transfer to a caller that first establishes whether anything changed?

The [additional experiment](transfer.csv) used **the exact primary binaries**, with no recompilation, and 144 previously unmeasured combinations. The six identifying fields include whether the forward operation runs. No earlier case was repeated with a different loop count. Of 144 jobs, 48 were standalone entries from the earlier ordinary and edge grids, 72 were conditional entries from their corresponding grids, 12 were one-sided first-window splits at lengths 16, 17, 24, 31, 32 and 33, and 12 covered changes at the two outermost bytes on page-sized inputs. The 64 rounds yielded 516,096 observations. One of 288 controls was noisy, on the standalone 16-byte equal fixed-rotation job at the original position.

The jobs measure two different operations. A standalone job calls `last_mismatch` and consumes its answer. A conditional job calls `first_mismatch`, returns immediately when equal, and otherwise calls `last_mismatch` and packs the two indices. For mirrored changes at depth three the forward answer is 3 and the reverse answer is `n - 4`. The timing of a conditional job includes both operations and their interaction. Data layouts, job lengths and measurement stages differ. Compare a variant to its own concurrent baseline. Subtracting two standalone times from a conditional time would not give a reliable call overhead.

| Test | Cases including both code positions | Protected | Regressions | Hold | Noisy |
| --- | ---: | ---: | ---: | ---: | ---: |
| `leaf` standalone | 132 | 131 | 0 | 0 | 1 |
| `leaf` conditional | 156 | 134 | 22 | 0 | 0 |
| `cut` standalone | 132 | 120 | 0 | 11 | 1 |
| `cut` conditional | 156 | 150 | 5 | 1 | 0 |

All 22 `leaf` failures were rotating, unequal pairs, the same 11 shapes at both code positions. For `cut`, four of the five failures were rotating, unequal inputs that cross a 128-byte line on the reverse load while staying inside a page. The fifth was an equal 17-byte repeated input at one position. The other position did not reproduce it. On equality the reverse method never runs. That failure is real for the compiled caller at the tested position, but cannot be a cost of executing the guard. Removing it would leave four failures across two shapes and two positions under the same rule.

### A counterexample with no page split

At 16384 bytes, ends `+131/+133` and depth three, the two forward windows start at offsets 131 and 133. The forward operation reads the first 64 bytes of each input. Both fit in one line each. The two reverse loads start at offsets 115 and 117. Both cross the line at 128 without leaving their page. No guard fires. Shifting both ends by 3968 bytes to `+4099/+4101` keeps these residues modulo 128 and moves them across a 4 KiB division within a 16 KiB OS page. The separate depth-15 comparison there fails too.

| 16 KiB input | Baseline ns | `leaf` ns, ratio [95% interval] | `cut` ns, ratio [95% interval] |
| --- | ---: | ---: | ---: |
| Reverse alone, +131/+133 d3, fixed | 10.569 | 4.343, 0.410 [0.407, 0.414] | 4.272, 0.405 [0.399, 0.411] |
| Conditional, +131/+133 d3, repeated | 4.614 | 4.201, 0.899 [0.893, 0.908] | 4.529, 0.965 [0.952, 0.996] |
| Conditional, +131/+133 d3, fixed | 10.173 | 14.184, 1.381 [1.360, 1.396] | 13.817, 1.356 [1.347, 1.369] |
| Conditional, +4099/+4101 d15, fixed | 10.392 | 14.548, 1.388 [1.372, 1.405] | 14.236, 1.361 [1.345, 1.381] |
| Conditional, +0/+0 d3, fixed | 6.140 | 5.782, 0.943 [0.934, 0.959] | 5.695, 0.926 [0.912, 0.945] |
| Conditional, +0/+8 d3, fixed | 22.212 | 31.682, 1.425 [1.413, 1.434] | 5.892, 0.266 [0.263, 0.267] |
| Conditional, +8/+8 d3, fixed | 39.294 | 51.736, 1.316 [1.307, 1.326] | 7.461, 0.190 [0.187, 0.192] |
| Conditional, +8/+8 d0, fixed | 39.573 | 51.605, 1.303 [1.298, 1.319] | 6.947, 0.175 [0.172, 0.182] |

The table uses the original links. On the shifted `+131/+133` conditional fixed case `leaf` still took 1.340 [1.331, 1.362] and `cut` 1.311 [1.296, 1.342] of base. The signs survive the code move. The wins on page splits are also substantial. A patch can solve that specific symptom and still make a different, ordinary no-page-split caller much slower.

### What can be attributed to the compiled caller

The [paired-path check](paired.csv) covers all 39 distinct conditional shapes at eight links. It compares the linked instructions of the non-inlined test function `paired`. The compiler inlined the forward search there and emitted a call to the reverse public method when needed. The same 144 instructions remain after normalizing addresses, including the address of the identical `length mismatch` string on the error path. The test verifies that literal in the locally preserved binaries. The caller's own 80-byte frame is unchanged.

The interpreter found the same forward accesses on every build. At `+131/+133` d3, the caller plus searches executed 131 modeled instructions on base, 111 on `leaf` and 119 on `cut`. Each modeled path read the same eight 16-byte chunks in the two forward vector loads and the same two 16-byte chunks in reverse. The last two loads crossed lines, never pages. Repeating one pair and rotating sixteen give different performance verdicts even with those same per-call paths. This rules out a larger number of compared bytes, an extra forward search, a triggered page detour or a larger dynamic instruction count as explanations for this case.

A plausible next question is whether the order and spacing of the forward and reverse loads across consecutive calls change how much work the processor can overlap. The timing and interpreter records cannot tell which loads were outstanding at a given cycle. A well-targeted follow-up would hold the consumer's two operations and code positions fixed, vary only the relative address of the two final windows inside the same lines, include a matched layout with both streams spread, and compare fixed order with independent permutations. It should report whether the joint loss survives before proposing further code. No data here identifies a particular Apple hardware queue or establishes that another caller will see the same penalty.

## Why the older word implementation lost when the inputs rotated

The first screen corroborated the layout concern for the inlining control. It did not include `twin`, the earlier method that tries two words before continuing with vectors on aligned ends. The separate [data-position study](offsets/comparisons.csv) uses the exact historical `twin.patch`, the original NEON code, an independent duplicate and the inlining-only control, each at two link positions. It changes how the addresses are prepared. The timed loop, caller and checksum code stay the same in source. These are fresh executables with their own listings and controls. The new endpoint is `+2112`, 64 bytes into a 128-byte line, on every pair's own pages.

In all 44 jobs the same 16 distinct pairs are shuffled. Only the distribution of addresses within pages changes. Every reverse read stays within the last 32 bytes of the input and within a single 128-byte line per input. The interpreter checked the same per-stream offsets, widths and dynamic instruction counts for every address variation of each job shape. The 64 rounds produced 157,696 samples in 512 processes. All 88 duplicate intervals passed.

### The loss changes sign

| Input | Link | `twin` ÷ base, concentrated | `twin` ÷ base, 16 positions | Change in ratio |
| --- | --- | ---: | ---: | ---: |
| 256 B d16 | Original | 1.168 [1.148, 1.198] | 0.883 [0.867, 0.916] | 0.761 [0.739, 0.789] |
| 256 B d16 | Shifted | 1.251 [1.242, 1.261] | 0.853 [0.834, 0.859] | 0.682 [0.666, 0.694] |
| 17 B equal | Original | 1.219 [1.200, 1.232] | 0.921 [0.906, 0.929] | 0.750 [0.728, 0.757] |
| 17 B equal | Shifted | 1.215 [1.203, 1.234] | 0.810 [0.800, 0.853] | 0.667 [0.653, 0.704] |

At 256 bytes and depth 15, `twin` reads two 8-byte words per stream. At depth 16 it adds the next vector. At 17 equal bytes it compares those two words and a vector at byte zero, revisiting 15 bytes. Those facts stay true in both columns. Neither the vector continuation nor the re-read alone explains why `twin` loses to the baseline. In the spread layout it can still lose to the inlining-only control. At depth 16 the three original-position medians were 2.919 ns for base, about 2.17 ns for `inline` and 2.663 ns for `twin`. A reversal against base does not prove that adding word probes helps.

### Address concentration is real. A particular cache mechanism remains unproven.

The denominator below is the unmodified code rotating all 16 pairs at the same interior endpoint, 7.674 ns. Each group moves both streams of a pair together by the stated step. In the last three rows only the right endpoints move. The inputs are still disjoint, and every pair takes the same path.

| 256 B, depth 16, original link | Median ns | Ratio to one position |
| --- | ---: | ---: |
| Two positions, 128 B apart | 5.139 | 0.680 [0.669, 0.692] |
| Three positions, 128 B apart | 5.664 | 0.746 [0.732, 0.766] |
| Four positions, 128 B apart | 2.931 | 0.392 [0.380, 0.406] |
| Sixteen positions, 128 B apart | 2.919 | 0.391 [0.379, 0.401] |
| Four positions, 4096 B apart | 3.062 | 0.401 [0.393, 0.406] |
| Right only, +32 B | 3.731 | 0.488 [0.483, 0.505] |
| Right only, +128 B | 3.797 | 0.501 [0.493, 0.513] |
| Right only, +4096 B | 3.768 | 0.500 [0.484, 0.507] |

The +32 intervention moves the right input's two vector reads from bytes 32–63 within its own final line to bytes 64–95 within that same line. It keeps the within-page line index fixed. That alone halves the observed time. A model based only on the number of streams with a common line index misses an important part of the effect. The +4096 intervention preserves the low twelve bits yet also roughly halves the time. A model based only on the low twelve bits cannot account for both results either. Two groups were faster than three, so even a monotonic rule based on the number of groups would mislead.

These interventions support an address-dependent throughput effect with a strong interaction with compiled code. They do not identify the physical mapping of the pages, cache associativity, bank conflicts, load scheduling or a specific prediction mechanism. The historical failures remain valid for those workloads. For general-purpose evaluation, keep a fixed-offset stress case and a matched distribution of interior ends, and collect realistic stride and offset frequencies before using either to predict application speed.

## A second boundary effect in the instructions

The largest equality regression of `leafin` depended on where the link placed its 11-instruction reverse loop. In the first link the two loads and compare start at `0x100042ff4`. The next eight instructions, including the branch back, are on the other side of `0x100043000`. That address divides 4 KiB regions inside one 16 KiB page. The shifted link starts the same loop at `0x100043020`.

To investigate, I relinked **one frozen object** 16 times, with 14 distinct positions and duplicates at offsets 0 and 44. The input ends stayed fixed at `+1856/+1856`, with a single repeated pair. All links contain the same 4160 bytes of unused text, split before and after the program. The [actual addresses](placement/listings.csv) and modeled access sequences were verified before timing. The original attempt to use a linker order file moved both padding objects to the front. The address check rejected it before timing. Natural input order produced the intended placements.

In the [position experiment](placement/comparisons.csv) **every tested loop spanning a 4 KiB instruction boundary was slow on 256 equal bytes**. Every tested placement contained within one 4 KiB region was faster. The denominator is the +44 link of `leafin` throughout this table. It is a separate experiment from the comparison to current code.

| Shift, B | Loop start | Spans 4 KiB | Median ns | Ratio to +44 |
| ---: | --- | --- | ---: | ---: |
| 0 | `0x100042ff4` | Yes | 10.089 | 1.535 [1.517, 1.548] |
| 4 | `0x100042ff8` | Yes | 9.892 | 1.503 [1.491, 1.517] |
| 8 | `0x100042ffc` | Yes | 10.115 | 1.542 [1.521, 1.553] |
| 12 | `0x100043000` | No | 6.453 | 0.986 [0.977, 1.004] |
| 16 | `0x100043004` | No | 6.798 | 1.025 [1.018, 1.037] |
| 44 | `0x100043020` | No | 6.547 | Reference |
| 64 | `0x100043034` | No | 6.522 | 0.992 [0.985, 1.005] |
| 128 | `0x100043074` | No | 6.477 | 0.993 [0.986, 1.001] |
| 256 | `0x1000430f4` | No | 6.549 | 0.998 [0.989, 1.004] |
| 512 | `0x1000431f4` | No | 6.502 | 0.997 [0.987, 1.001] |
| 1024 | `0x1000433f4` | No | 6.523 | 0.999 [0.987, 1.006] |
| 2048 | `0x1000437f4` | No | 6.479 | 0.994 [0.986, 0.998] |
| 4096 | `0x100043ff4` | Yes, also 16 KiB | 10.109 | 1.532 [1.523, 1.546] |
| 4108 | `0x100044000` | No | 6.592 | 1.000 [0.994, 1.011] |

The +128 through +2048 links keep the same residues modulo 64 and 128 as the original slow link. All of those loops also span both smaller divisions. Crossing those divisions alone is insufficient to explain the large penalty. Moving 12 bytes from the original or the +4096 link puts the first instruction on the boundary. The slowdown disappears in both examples. The +4 link is particularly instructive. A depth-three hit takes 1.003 [1.000, 1.011] times the +44 time there, while the equal 256-byte case takes 1.503 [1.491, 1.517]. Repeated trips through the loop matter.

The size of this effect does not extrapolate linearly. For 4096 equal bytes the original position took 1.031 [1.028, 1.038] times the +44 time. The 1024-byte job is held because one duplicate interval was [0.986, 1.082]. The other seven jobs had clear controls. All 57,344 observations across 1,024 processes are retained.

This is a strong empirical association with the code location, distinct from a split load of **data**. Whole-program relinking also moves surrounding code. The results do not identify which instruction-fetch mechanism is involved, establish a general 4 KiB hardware rule, or justify adding padding to library code. Even if the equality regression could be eliminated, that would leave the independently measured conditional-call losses.

## What the independent review changed

The earlier reverse-search study (`docs/reviews/2026-12-22-neon-reverse/README.md`) fixed the public wrapper and varied the NEON search. Claude proposed moving the dispatch event into a separate traced return path and forcing the compiler to inline the kernel. The review supplied two patches and instruction counts from an interpreter. It supplied no native elapsed times for either patch. Its original files are preserved in the local study under `claude/`. This follow-up builds from the pinned source, keeps the exact patches and separates the effects of each change.

Three observations are easy to conflate.

1. **An optional call has a cost while tracing is off.** In the public operation (`src/SIMD/operations/byte-search.cr:152`), the resolved backend and both slices must still be available after the possible event. The trace helper (`src/SIMD.cr:170`) already has `@[NoInline]`. Adding that annotation to it again would do nothing. The new shape returns from a traced helper that both emits the event and performs the operation. The untraced path can use the original argument registers directly.
2. **One ordinary NEON load can cross a page.** In the backend (`src/SIMD/backends/ARM/NEON/byte-search.cr:132`), the first read from each slice of at least 16 bytes is the final 16 bytes. Both pages can be readable and the load entirely legal. Removing register saves leaves those two addresses unchanged.
3. **A rotation of distinct pairs can have highly regular addresses.** The previous harness allocated each slice at a page-multiple stride. Thirty-two streams with the same low address bits are a real workload and a poor proxy for arbitrary rotation. Comparing the same streams with their endpoints spread within the page tests how far that result generalizes.

The original caller searched each changed row from both ends. The earlier medians were 47.18 ns for the word implementation and 123.13 ns for two public calls per row over a complete aligned 16-row operation. The corresponding shifted numbers were 48.59 and 875.48 ns. The original controls were noisy. The primary comparison times **one public reverse call**. The caller study separately times a forward search followed by a reverse search on change. Neither benchmark allocates per call, uses image types or computes a rectangle. The consumer remains unchanged. A faster reverse call alone cannot establish consumer parity.

## What the machine code does

The standalone test starts at the same non-inlined `reverse` caller in every binary. The public method resolves the backend and validates the left length, checks matching lengths and tests the trace sink (`src/SIMD/runtime/CPU.cr:819`). The original method may then emit the event and continue. In the proposed version the event path returns through its own function. The source shares one dispatch body via an inlined private helper. The compiler can still duplicate that body's instructions on the traced and untraced paths.

| Build | Tracing on its own return path | Forced NEON inline | First-window guard | Public frame, B | Selected code, B | Ordinary hit, instructions | Split hit, instructions |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| `base` and `copy` | No | No | No | 80 | 516 | 69 | 69 |
| `inline` | No | Yes | No | 48 | 312 | 50 | 50 |
| `leaf` | Yes | No | No | 16 | 676 | 49 | 49 |
| `leafin` | Yes | Yes | No | 16 | 636 | 43 | 43 |
| `guard` | No | No | Yes | 80 | 776 | 77 | 104 |
| `cut` | Yes | No | Yes | 16 | 936 | 57 | 84 |
| `cutin` | Yes | Yes | Yes | 16 | 968 | 51 | 77 |

`leafin` and `cutin` are the two proposals. The remaining builds distinguish parts of the changes. These are seven different source configurations including the baseline, plus a second build of the baseline. This is a partial factorial design. There is no guard-plus-inline build with the original trace arrangement.

The frame covers the public method alone. The baseline saves `x19` through `x26` and the frame pointer and link register. The 16-byte version still saves the last two. This build of `leaf` keeps the original kernel out of line, which is why it is a useful control. All 51 instructions in that backend listing match the baseline at each link after normalizing absolute addresses. Code sizes count four bytes per disassembled instruction in the public, backend and dedicated cold methods combined. They exclude shared runtime and trace helpers, the benchmark caller, padding and unrelated code. Removing hot-path instructions increases total selected code by 120 bytes for `leafin` and 452 bytes for `cutin` relative to `base`.

Instruction counts include the test caller through return in a software interpreter with NEON enabled and the sink absent. Both columns use 16 KiB and a mismatch at depth three. Ordinary ends are `+0/+0` and split ends are `+8/+8`. The counts are a model of this binary. They cannot establish cycles, frequency, physical cache placement or throughput. A different caller may already inline the kernel. The review's smaller caller is an example.

### Which loads the guard removes

Let `e` be an exclusive end address and `P = 16384`. Use `x = e mod P`. A hit at depth `d` means `d` equal bytes follow the highest mismatch, so the expected result is `n - 1 - d`. For `n >= 16`, the first window is `[e-16,e)`. It splits precisely for residues 1 through 15. The test `((e - 1) & 16383) < 15` expresses the same predicate. The check runs on either input. For `n >= 32`, the second regular window is `[e-32,e-16)` and splits for residues 17 through 31. At short lengths the final vector can be clamped to zero rather than stepping a whole window.

* At `+8/+8` and depth three, `cutin` reads four individual bytes per stream, in descending order. At depth 15 it reads 16 per stream and executes 161 modeled instructions. A byte never straddles a page.
* A split in either first window sends both streams to the byte path. For `16 <= n < 32` this path finishes the entire slice. For `n >= 32` an equal final 16 bytes leave `[0,n-16)`. The next vector starts at `n-32`. Later overlapping bytes were already equal. Each path returns the greatest unequal index or nil.
* At `+24/+24` and depth 16 the first two loads do not split. Both loads of the next window do. All builds pay this cost. With `+8/+24` a byte peel for the first input can still leave a split in the second input.
* The patch uses a Darwin compile-time assumption. A different page size changes which loads are expensive, while both scan paths stay within the slice. No page-size lookup was added to the operation.

For **independent uniformly distributed byte endpoints** the probability of at least one first-window split is `1 - (1 - 15/16384)^2`, about 0.183%. This is a conditional model. Equal offsets give 0.0916% under a uniform shared residue. Fixed page-sized strides can give 0% or 100% across a whole batch. A process that compares aligned allocations has its own distribution. No timing grid here estimates the fraction in real applications.

## Controls, layouts and interpretation

Source revision `b12569ed15300e677d59effed4a44da294484a0a`. Native Apple M5 Pro, macOS 27.2 build 26B123, 16 KiB pages, reported 128-byte lines, Crystal 1.22.3, LLVM 23.1.7 and Apple clang 21.0.0. Fresh caches, release, no debug information, warnings as errors. The library was extracted from a Git archive. Timing used the public `Auto` route with tracing off. Before timing each case the driver checked the chosen backend and event fields, validated the result against a scalar oracle and restored the sink.

* **Executable position.** Two links of each source object include the same unused 44 bytes of text. At the second position (`_s`), that padding comes first. The linked public and timing functions move 44 bytes. Address checks, opcode sequences and modeled loads agree after accounting for the move. This shifts other functions too. It is one test of placement sensitivity. It cannot exclude other placements or localize an effect to one instruction. The unchanged `base` and `copy` have identical selected listings at each position. They test measurement noise at fixed code positions.
* **Data position.** Layout 0 repeats one pair. Layout 1 rotates 16 pairs at fixed residues. Layout 2 rotates 16 pairs with the ith pair shifted by `128i`. The endpoints for the matched interior comparison begin at `+512/+512` or `+515/+517`, so both layouts cover the same number of pages per slice and keep the same residue within each line. The page-flush case by itself would change the number of pages occupied by a 16 KiB slice. The additional `+512/+640` case moves just the second stream by a line. Its 16 KiB job uses more loops than `+512/+512`, so use that comparison as supporting evidence. The 256-byte jobs have matching loop counts.
* **Order.** One fresh process per mode per round, run serially. The order balances each position and all distinct consecutive mode pairs within rounds. Seed-matched processes have the same shuffled job order. Each job repeats one shuffled list of 16 pairs with the same answer shape. The benchmark warms the process, checks results and dispatch outside timing, runs one unreported sample per case, then seven reported samples with consumed checksums. The unit is ns per call in a loop. There is no dependency from one answer to the next input address. The result includes call, iteration and checksum costs. It measures steady throughput with regular branches. No hardware counters, core pinning or exclusive-host guarantee.
* **Analysis.** Take a median of seven per job per process, then compute test/base and test minus base within each matched round. Report medians of those paired observations and individual 95% percentile bootstrap intervals. Two independent enumerations of the middle order statistics agree. A ratio below one is faster. Dividing two displayed time medians need not recover the paired median ratio. No outlier trimming, simultaneous confidence claim or pooling across cells. All comparisons use the matching baseline position except explicit placement tests.
* **Decision.** The [frozen protocol](protocol.md) requires the unchanged-build interval inside 0.95–1.05. A protected comparison needs an upper limit at most 1.05. A lower limit above 1.05 rejects it. A straddling interval holds it. The ordinary repeated hits additionally require an upper limit below 0.95 for wrapper credit. The original split targets at depth three need upper limits below both 0.80 and −0.5 ns for split credit. They cover `+8/+8`, `+0/+8` and `+3/+5`, both repeated and rotating. A fixed-layout loss still counts if spreading the same inputs erases it. The measurement plan can reject a patch. Passing it would require further qualification before a release.

## Correctness and verification limits

These experiments changed source copies outside the checkout. The primary source archive SHA-256 is `7e81357bdd08615cceacc5503bca022b8612dcfc574fb4a9a46794e49c81262c`. The primary, address and code-position experiments used 40 links in all, counting duplicates and alternate positions. The caller experiment reused eight primary links. The six timed series, including calibration, contain **1,358,336 observations from 3,840 serial processes**. Each observation is already a loop average. The bootstrap resamples complete rounds.

| Check | Verified scope |
| --- | --- |
| Native Apple Arm guarded oracle | Every timed link passed 979,050 configurations per feature state, with NEON enabled and separately disabled. Each configuration checked direct and conditional results in both argument orders. The probe also checked 24 dispatch cases per run. |
| Native public API and events | Base, `leaf`, `leafin`, `cut` and `cutin` passed separate traced and untraced checks. Per build, the unmasked test covered 9,024 valid pairs, 57 invalid calls, 24 order and exception cases, plus 1,800 sparse large-input pairs. Masked counts were 6,016, 59, 16 and 1,200. |
| Focused project specs | All four tracing variants passed 70 examples per configuration, debug and release with NEON enabled and masked. The four spec files cover byte scan positions, string byte search, API edge cases and explicit tiers. |
| Arm instruction model | Independently checked the window predicates for every one of 16,384 end residues. Checked exact per-input load offsets and widths on 12,100 emulated calls for each of five builds, including 1,360 virtual maximum or near-maximum inputs per build. Also compared the conditional caller and the position studies. |
| Arm64 Linux VM on this host | Crystal 1.22.3, LLVM 22.1.3 and 4096-byte pages. `leaf` and `cutin` passed the extended NEON guard runner with a positive fault control. Each passed 973,074 oracle configurations per feature state. The Darwin detour is compiled out there. Masking an unavailable feature exercises suppression logic only. |
| Rosetta 2 | Separate x86-64 Crystal 1.22.3, LLVM 15.0.7 translated builds of the baseline and four tracing variants passed the event, validation, string and sparse-length checks unmasked and with each of `bmi2`, `popcnt`, `ssse3`, `avx2`, `sse2` and `all` disabled. These are translated executions. |
| Cross-compilation | LLVM 23.1.7 produced both x86-64 and Arm64 Linux objects for all five. The x86-64 public prologue went from seven pushes to one. Extra pushes on the traced branch remained. No native x86-64 performance conclusion follows. |

The test hook changes the last byte in the event sink and verifies the subsequent search observes it. A throwing sink verifies propagation and restoration. Invalid backend precedence, negative lengths including `Int32::MIN`, unequal lengths, rejected calls producing no event, nested capture, embedded zero and UTF-8 byte offsets are covered. The large native test uses sparse mappings up to `Int32::MAX` with mismatches near the end. It does not time or read billions of equal bytes.

During harness development, a helper name collided with Crystal's `record` macro and an intermediate subtraction of an entire pointer address overflowed. The fixture now computes a bounded residue and asserts it. The first Rosetta attempt selected an Arm-only toolchain. The corrected run explicitly selected the universal compiler and verified its default target. These failures occurred outside the timed programs. The local archive retains their diagnostics.

The primary and additional tests ran on a shared machine with prelaunch load checks. They paused when competing workloads exceeded the thresholds and retained all measurements. Background work during an individual process remains possible. No physical cache counters, core assignment, full project test suite, native x86-64, AVX-512 execution, Windows, independent Linux timing or new consumer measurement is claimed. The two previous long grids remain unmeasured for these patches. There was no basis to proceed to a mixed adoption benchmark after the conditional failures.

## Reproduction and disposition

The [replay instructions](REPRODUCE.md) describe the raw files, manifests, compiler invocations and control calculations. The durable local study is `../SIMD.cr-archive/2026-12-22-neon-wrapper.rECsWDZY/` relative to the project root. It contains the original reviewer files under `claude/`, the five supplied patches, the prior inlining control, the new harnesses, linked binaries, logs and analysis. The portable `neon-wrapper-review.zip` in that study includes the pinned source, patches, disassembly, replay code and raw measurements. It omits the compiled binaries and workstation-specific scratch material. [The review brief](BRIEF.md) can be used to examine the evidence independently.

Keep the current reverse search. Retain the conditional caller, a layout that concentrates offsets, a matched spread layout and explicit code-position controls in future experiments. The evidence justifies testing those distinctions. It does not justify changing the remaining trace sites, adding a public bounds API or making a dependency decision for a consumer.
