# Why a shorter reverse search can cost more

> **The raw data is gone.** On 26 December 2026 the owner deleted most of the
> `SIMD.cr-archive/` folders that this page names. Their written reports are in
> `SIMD.cr-archive/2026-12-26-old-reports/`, under the same folder names.

23 December 2026 · Apple M5 Pro · macOS 27.2 · 16 KiB pages · 128-byte lines · Crystal 1.22.3 · LLVM 23.1.7 · Xcode 27.3

**Keep the existing public search, NEON code and dispatch.** Three effects need separate tests. A load can cross a page. Many independent buffers can use the same line positions within their pages. A change to a register in a nested call can be expensive even in a loop that never reads an input buffer.

The [earlier matched links](../2026-12-23-neon-paths/README.md) established the timing result. B is the original code. L moves tracing to a separate return path. The conditional caller runs `first_mismatch` and, on a hit, `last_mismatch`. L executes 20 fewer instructions on the depth-three hit. Across four code positions it took **1.366–1.388 times as long** when the 16 input pairs ended at the same offsets and **0.898–0.939 times as long** when successive pairs moved by 128 bytes. Neither case crossed a page.

The [new offset test](#how-many-offsets-changed-the-result) narrows the question. With four distinct offsets per stream, the two callers favored opposite wrappers. With eight, both favored L. These are cycle counts on a busy host. The separate Instruments recordings cover only part of the work. No new elapsed time qualifies a change.

## Actual page crossings

The repeated reverse-only case keeps exactly the same position in a 128-byte line. Moving an exclusive end from +136 to +8 makes the last 16-byte load cross a page. At both offsets the load crosses a line. The inputs differ three bytes from each end.

| Exclusive ends modulo 16,384 | Loads crossing a page | Cross-page micro-ops | Retired loads missing L1 | Full main-thread coverage |
| --- | ---: | ---: | ---: | ---: |
| +136 / +136 | 0 | .0000024 | .00034 | 49.6% |
| +8 / +136 | 1 | 1.0045 | .00034 | 84.6% |
| +8 / +8 | 2 | 2.0957 | .00105 | 69.5% |

The [sampled rates](pages.csv) use the central 80% of the main-thread observations whose stacks contain `sample`. Each rate is per modeled search. The coverage column counts instructions in **all** the main-thread observations divided by the modeled loop total. The selected observations covered 40.1%, 67.4% and 53.4% of that total. All seven page and placement recordings at position a missed the 95% coverage floor.

The cross-page event `LDST_XPG_UOP` counts micro-operations. Its rate can exceed the number of loads. It rises sharply here while L1 misses remain rare. With 16 rotating pairs ending at +131/+133, the opposite happens. The rate of cross-page events stays below .00001 and the estimated L1 misses are 8.69 in B and 7.79 in L. Spreading the pairs brings both below .001. **The slower build on shared offsets has fewer estimated misses per search.** Only 536 of L’s 2,087 main-thread observations entered that estimate, covering 17.4% of expected instructions. B’s 1,017 selected observations covered 60.4%. The central 80% of the whole main thread gives 8.69 versus 7.75. These partial samples do not support a simple increase in misses per search. Miss latency and overlap remain open.

## Which line positions matter?

For the same caller, can we remove the loss by separating **the start from the end**, or by separating **the two inputs**? All eight jobs below use 16 rotating pairs with the first mismatch at index 3 and the last at `n − 4`. Each first 64-byte read fits in a line. Each last 16-byte read crosses a line. None crosses a page.

The six C and F jobs keep the exclusive ends fixed relative to their mappings while changing the length. Each pair has a six-page region. The right stream starts three pages past the left stream’s base, plus the difference in their offsets.

- **C** ends at +643/+645. Both streams use line numbers 4 and 5 within their last pages.
- **F** keeps the left input fixed and moves the right input by 1,024 bytes. Its line numbers rise by eight. The two inputs then have no page-relative line numbers in common.
- **0, 1 and 2** add zero, one or two lines to the length of 16,384. The left forward read moves from line 5 to 4 to 3. The last read stays on 4 and 5. Only 2 completely separates the page-relative line numbers for the two directions. These are different addresses on different pages throughout.
- **H and W** repeat the earlier shared and spread layouts starting at +131/+133. Pair `i` in W adds `128i` to both offsets.

I added own-process counter snapshots around the timing loop. Linking them moved the code 80 bytes. Removing the same amount of unused prefix padding restored all five entry addresses. Every executed instruction in the modeled search paths and loop then agreed with the reference links. The two time calls outside the loop and references to constants in unexecuted paths changed. No other word in those five functions differed.

| Job | B cycles at a / c | L cycles at a / c | Paired L/B at a | Paired L/B at c |
| --- | ---: | ---: | ---: | ---: |
| H, shared | 49.28 / 51.56 | 67.96 / 68.30 | 1.383 | 1.363 |
| W, spread | 21.70 / 22.09 | 19.49 / 19.94 | 0.905 | 0.882 |
| C0 | 53.53 / 52.92 | 70.35 / 69.89 | 1.343 | 1.342 |
| C1 | 57.85 / 60.55 | 74.40 / 71.07 | 1.279 | 1.234 |
| C2 | 40.07 / 40.57 | 55.38 / 53.93 | 1.371 | 1.338 |
| F0 | 33.55 / 33.71 | 45.25 / 44.93 | 1.416 held | 1.387 |
| F1 | 33.63 / 34.85 | 44.34 / 45.91 | 1.315 | 1.307 held |
| F2 | 27.69 / 28.58 | 34.22 / 33.02 | 1.175 | 1.179 |

**Moving the start away from both final lines helped both builds about equally.** In C2 relative to C0 the paired B ratios were 0.776 and 0.787. The L ratios were 0.775 and 0.777. The change in L/B stayed inside the 5% band at both positions. The other primary comparison, separating the streams at length 16,384, failed a duplicate check at a and remained unresolved at c.

In the exploratory F2/C2 comparison at length 16,640, only the right input’s position changes among the geometry parameters. The harness shuffles the input pairs separately for each job. L gained more than B. Even with that separation, L still cost **17.5% and 17.9% more** than B. Having the forward and reverse reads share a page-relative line is unnecessary for the loss. So is placing the left and right streams at the same page offsets. F2 still concentrates every pair at one pair of offsets. W spreads them, but W and F2 also differ in length and stream separation.

All 64 instruction checks and 30 of 32 duplicate checks passed across 384 launches in 48 rounds balanced for executable order. The failing L copies were F0 at a and F1 at c. I fixed an import in a separate reader after collection. The original observations and decision rules are unchanged. A second reader reconstructed all 3,072 process medians and 102 comparisons directly from the logs.

## How many offsets changed the result?

**At four offsets per stream, L used 22–24% more cycles after a forward hit. At eight it used about 14% fewer.** At four offsets, testing `last_mismatch` alone would have given the opposite answer. This difference between callers survived both code placements.

These [paired observations](offsets.csv) hold the length at 16,384, with 16 distinct input pairs and the same depth-three hits. For `k` offsets per stream, pair `i` adds `128 × (i mod k)` to +131 and +133 before shuffling. At four offsets, four pairs use each position. At eight, two pairs do. The position within a line stays fixed. No search load crosses a page.

| Distinct offsets left / right | Conditional L/B at a | Conditional L/B at c | Reverse-only L/B at a | Reverse-only L/B at c |
| --- | ---: | ---: | ---: | ---: |
| 1 / 1 | 1.465 held | 1.394 | 0.594 held | 0.587 held |
| 2 / 2 | 1.357 | 1.353 | 0.594 | 0.593 held |
| 4 / 4 | **1.240** | **1.219** | 0.799 | 0.832 |
| 8 / 8 | **0.860** | **0.858** | 0.797 | 0.834 |
| 16 / 16 | 0.855 | 0.854 | 0.797 | 0.832 |
| 16 / 1 | 1.257 held | 1.272 held | 0.657 | 0.672 held |
| 1 / 16 | 1.270 held | 1.286 held | 0.692 held | 0.704 held |

At four offsets the conditional intervals were [1.209, 1.257] and [1.207, 1.239]. At eight they were [0.857, 0.862] and [0.853, 0.861]. Both builds used fewer cycles at eight. At a the conditional medians fell from 49.45 to 26.64 in B and from 60.96 to 22.87 in L. At c they fell from 49.17 to 26.73 and from 60.30 to 22.89.

**Limits.** Eight was the first tested count that favored L at both positions. Five through seven were untested. Varying the offsets changes reuse and the spacing between pairs. The result supplies no cache associativity or dispatch cutoff. Moving only the left or only the right input failed a required duplicate check in every conditional comparison. The one-offset B duplicate at a had an upper limit of 1.05322, so this series also falls short of repeating the entire earlier endpoint comparison. We kept those results on hold. Each study uses its own controls.

I reused the metered links unchanged for one and sixteen offsets. Each new link changes one instruction in the setup code, before any measured call. LLDB verified the offsets, contents at the two hits and shuffled order of 896 slice pairs in 28 separate inspections. All 3,136 count launches ran without a debugger. All 112 instruction checks passed. Of 56 duplicate intervals, 42 passed. An independent reader reconstructed the launch order, 6,272 process medians and 132 comparisons.

## Did the caller have to wait for the next pointer?

The benchmark loads the next pair of slices using a base in `x20` and a byte offset in `x26`. The conditional caller restores both just before returning. If L slowed because one of those loads delayed the next iteration, supplying the same address from independent registers might let L recover.

The experiment preserved the search code, addresses of all instructions, order of memory accesses, data and checksum. D sets up a second copy of the object pointer in `x28` outside the loop. To keep every address fixed it replaces `cmp` and `b.lt` with `mov` and `cbz` on a nonnegative array length. X reads the count and descriptor base through that copy. Y also replaces the offset in the address calculation with the existing index `x27` shifted by five. Each descriptor occupies 32 bytes. The original offset increment still runs. The changes affect which registers can delay progress.

| Driver, shared inputs | B cycles at a / c | L cycles at a / c | Paired L/B at a / c |
| --- | ---: | ---: | ---: |
| D, spare copy unused | 46.02 / 46.31 | 64.22 / 62.49 | 1.395 / 1.345 |
| X, use spare pointer | 47.98 / 47.75 | 63.24 / 63.04 | 1.313 / 1.329 |
| Y, also use shifted index | 50.80 / 50.73 | 63.64 / 62.58 | 1.254 / 1.240 |

**The smaller ratio came from slowing B.** Y/D in B was 1.117 [1.090, 1.130] and 1.092 [1.069, 1.108]. Y/D in L was 0.999 [0.978, 1.016] and 1.011 [0.984, 1.031]. The changed registers did not remove the loss.

The table uses separate medians of B and L costs and the median of paired L/B ratios. The ratios need not equal the quotient of the displayed medians. All 12 duplicate intervals for D, X and Y passed. The original unmodified driver O had a failed B duplicate at both positions. Its upper limits reached 1.070 and 1.110. This holds O and the comparison between D and O. The data support the result within the modified drivers. They do not establish that setting up the spare copy is neutral.

## A separate one-byte change in the wrapper

The [earlier instruction trace](../2026-12-23-neon-paths/README.md#executed-instructions) includes a synthetic wrapper S. It adds paired saves and restores around the NEON call. P changes the second destination of the load pair at wrapper offset `+0x78` from `x25` to `x14`. The helper preserves `x25` and the new destination is dead. S and P produce the same result. L has **no such inner save of x25**. The following tests explain a property of this synthetic sequence. They cannot establish the cause of the B/L result.

### Same bytes, different save source

On the **spread** inputs, P/S in a direct comparison was 2.492 and 2.489. Discarding the second result in `xzr` had a similar cost. Another pair of builds copied `x25` to `x14` before the save. Both restored `x14`. Only the source of the save differed, by one byte of machine code. The saved bytes and load instruction matched. Saving from `x25` added **35.74 counted cycles per search** at each code position. Changing both names together had little effect.

The same addresses are also accessible through the frame pointer. The next experiment changed the base and displacement used in the pair store and load. Here `[sp]` and `[x29, #-64]` name the same 16 bytes. The first half of each pair always uses `x26`.

| Store base / load base | Reload x25 at a / c | Reload x14 at a / c | Paired x14/x25 at a / c |
| --- | ---: | ---: | ---: |
| sp / sp | 24.32 / 24.61 | 60.34 / 59.67 | 2.454 / 2.439 |
| x29 / sp | 29.86 / 29.72 | 24.43 / 24.56 | 0.821 / 0.822 |
| sp / x29 | 60.14 / 60.16 | 60.06 / 59.82 | 1.001 / 0.998 |
| x29 / x29 | 23.86 / 24.43 | 24.07 / 24.56 | 0.994 / 1.000 |

The last two ratios look similar for different reasons. With one base change both paths cost about 60 cycles. With two they cost about 24. All eight duplicate intervals passed. The same stack data can have very different costs depending on the instructions addressing it.

### No search, no input buffers

The [standalone loop](stack-pairs.S) executes 39 instructions per iteration. It uses two nested stack frames and a leaf that increments a counter. There is no NEON, no data-dependent branch and no input load. The first version, comparing short and long launches, failed five of eight duplicate checks. A separate study used local before and after snapshots of the process's own instruction and cycle counts. Six images rotated the variants through six slots. We compare variants at the same address across processes and separately within one process at different addresses.

1. **Change the inner load.** The inner store writes `x25`. With the outer frame saving and restoring `x25`, redirecting the inner restore to `x14` cost **2.776×** [2.693, 2.875] at matching slots when the two saved values were both 3. With the outer frame saving and restoring `x13`, it cost **1.012×** [1.002, 1.020]. The change persisted with outer value 11 and inner value 3.
2. **Change the outer instructions independently.** Fix the inner save at `x25` and the inner restore at `x14`. Both `x13` and `x25` contain the outer value before the outer store. With both values 3, changing just the outer load from `x25` to `x13` took the count from **24.32 to 9.31** cycles with an outer save from `x25`, and from **24.34 to 9.13** with an outer save from `x13`. The loop overwrites both registers before their next use. Changing only the outer store had a much smaller effect. Two intervals straddled 1.05 and remain unresolved.

Each experiment retained 20,736 brackets in 144 processes. All eight aggregate duplicate intervals passed in each experiment. Three of 24 individual-slot controls failed in each. The supported fixed-slot comparisons and the separate within-process pairings agree about the large effect. This does not make every slot interchangeable or show that a particular register is generally slow.

An Apple patent describes checking the stack pointer and comparing a store's source register with a load's destination when predicting a dependency. That makes the register and addressing tests worth running. The measurements and the [patent](https://patents.google.com/patent/US10838729B1/en) leave the M5 Pro implementation unknown.

## What Instruments could see

The real-wrapper recordings used the O driver. A separate set used the synthetic S and P wrappers. The M5 event called `FLUSH_RESTART_OTHER_NONSPEC` rose alongside `MAP_RECOVERY` in two cases. The table shows the other-restart rate per modeled search. It uses the later observation of adjacent main-thread samples on the same CPU number, 90–110% of a sample period apart, in the central 80% of the main-thread sequence. Position a is shown first, then c. Every triple is reference / identical copy / changed build.

| Pairing | 1 ms at a | 1 ms at c | 100 µs at a | 100 µs at c |
| --- | --- | --- | --- | --- |
| B, copy, L on shared inputs | .008 / .008 / **.337** | .009 / .009 / **.335** | .082 / .164 / **.335** | .106 / .071 / **.328** |
| B, copy, L on spread inputs | All < .001 | All < .001 | All < .001 | All < .001 |
| S, copy, P on spread inputs | < .001 / < .001 / **.710** | < .001 / < .001 / **.712** | < .001 / < .001 / **.683** | < .001 / < .001 / **.647** |

For each estimate divide the event sum by the instruction sum in those same intervals, then multiply by the modeled instructions per search including the surrounding loop. The same direction held for both events using all central main-thread intervals and using only stacks that included the timer function. A restart category cannot identify a particular instruction or a processor's prediction mechanism.

**Sample pairs on one CPU still mix CPU classes across pairs.** At 100 µs on shared inputs at a, the S Core share of selected instructions was 58% for B and 92% for its copy. Checking the two labels separately gave the following other-restart rates. The change in both restart and recovery estimates exceeded the duplicate gap in each row. All four comparisons had at least 249 intervals per build. At 1 ms some S Core groups had too few observations.

| Instruments label | Position | B | Copy of B | L |
| --- | --- | ---: | ---: | ---: |
| P Core | a | .0064 | .0062 | .3271 |
| S Core | a | .1376 | .1770 | .3354 |
| P Core | c | .0069 | .0065 | .3075 |
| S Core | c | .1837 | .1475 | .3283 |

Across 18 matched recordings at each period, median coverage of expected main-thread instructions rose from 68.08% to 92.93%. Only five at the shorter period reached 95%. Coverage and the B control gap in the shared case show why these are directional observations. The larger 1 ms study had 36 recordings and two recorder warnings. The [portable subset](events.csv) contains all 18 jobs recorded at both periods, including the warning on the 1 ms spread copy of B at c. It excludes unrelated processes. These captures supply no wall-clock results.

## Reading and reproducing the evidence

All comparisons keep positions a and c separate. The selected functions at c are 44 bytes later. Cycle ratios are computed within a round before taking a median. A colon between two ratios in the replay means the first divided by the second, paired within the same unit. Each interval uses the exact 2.5th and 97.5th percentiles of the bootstrap distribution of the median across paired rounds. There is no simultaneous-coverage claim. Use unrounded values for decisions. A comparison is held if any required duplicate interval leaves [0.95, 1.05]. The cycle studies also require positive counts and instruction intervals within 2% of the modeled path. The surrounding loop adds 15.5 instructions per call to the [search counts](../2026-12-23-neon-paths/README.md#executed-instructions). That gives 146.5 for B and 126.5 for L after a forward hit, or 84.5 and 64.5 for reverse only.

Run the offline check from this directory with Python 3.10 or later.

```sh
python3 -IB replay.py
```

- [Calls](calls.csv) stores differences between 550,000-pass and 50,000-pass process totals. Each launch includes two samples of its job, so the difference represents 16 million extra searches. There were 24 rounds for each synthetic family and 32 for the caller. Taking the difference reduces the influence of setup. Differences in startup costs and CPU placement can still affect the estimates. The program column starts with the code position.
  - `caller` uses O/D/X/Y followed by B or L, with C and T as their respective copies. The instruction models are 146.5 and 126.5.
  - `base` uses S/F/L/B for the four store/load rows above, in order, then S/C/P for matching, duplicate and redirected. The instruction model is 136.5 for every synthetic variant.
  - `save` uses S/C/P in the first family. R and Z replace P's second destination with x13 and xzr. J and K redirect both destinations. In the second family A/T save and restore x25, F saves x25 and loads x14, G saves x14 and loads x25, H saves and loads x14. These labels are local to the test. The earlier [return-expression candidate](../2026-12-23-neon-paths/README.md#a-smaller-return-expression) remains untimed.
- [Layouts](layouts.csv) stores the median of seven 480,000-search measurements per process and job, in whole counts. C duplicates B and T duplicates L. The labels inside each layout name are independent of the executable name.
- [Offsets](offsets.csv) uses the same 480,000-search units and duplicate codes. The three characters in `program` are position, offset assignment and executable. The assignment codes `1`, `2`, `4`, `8`, `X`, `A`, `Z` follow the seven rows of the offset table in order. The `caller` column is 1 for the conditional search and 0 for reverse only. The 56 paired rounds use seeds 83001 through 83056.
- [Nested calls](nested.csv) stores per-iteration medians over 12 one-million-iteration calls per process and condition. E and V mean outer/inner values 3/3 and 11/3. N and D mean the outer load targets x25 and x13. S is the reference and C its duplicate. P changes the inner destination in the first experiment and the outer source in the second. The replay pairs within a slot or image, then takes the median across six units for each of 24 rounds.
- [Page calibration](pages.csv) and [restart events](events.csv) store event and instruction sums from the indicated selections. The three selections in each recording overlap. The additional 100 µs P and S Core rows sum to the corresponding pooled rows. They are another view of the same data.

### Run the standalone experiment on another Mac

The [runner](measure.py) needs arm64 macOS, a recent SDK with `RUSAGE_INFO_V6`, the developer command-line tools and an unused output directory. It builds the [assembly](stack-pairs.S) and [counter driver](within.c) directly. It verifies the 59 words of every slot, identical driver code between images, the exact two launch schedules and the returned values. Both experiments together launch 288 processes. The final command reads the new process medians. A held measurement remains held. Running a new experiment never changes the archived comparison.

```sh
python3 -IB measure.py "$HOME/neon-nested-run"
python3 -IB replay.py "$HOME/neon-nested-run/nested.csv"
```

**Command check on this Mac.** A separate run rebuilt all 12 executables byte for byte and verified 41,472 return values. The inner reload change cost 2.495× with x25 outside and 1.012× with x13 outside at fixed slots and equal values. All 16 aggregate controls passed. Two of 48 individual controls were unresolved. This run is stored separately under `SIMD.cr-archive/2026-12-23-neon-cli.w99Z9w78/`. None of its observations enter the tables above.

The complete private archive under the Crystal workspace is `SIMD.cr-archive/2026-12-23-neon-registers.JcpHDZNp/`. It contains the inputs, protocols, linked images, raw readings, target-only counter exports, hash manifests, independent checks and rebuild instructions. The earlier Instruments calibration is under `Evidence/cci-instruments-27-2026-12-23.TQTZbdDc/`. The starting revisions were SIMD.cr `6ebb7e8` and CCI `337633f`. This investigation leaves the [consumer decision](../../history/TRIAGE.md#isolated-trials) and [acceptance checks](../../history/CAPABILITY-PLAN.md#evaluating-a-new-reverse-search) in force.
