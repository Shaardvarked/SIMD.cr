# Elementwise qualification, 2026-12-12

The [execution plan](../../history/ELEMENTWISE-EXECUTION.md) started at
[`6c19427`](https://github.com/Shaardvarked/SIMD.cr/commit/6c19427e5876ed7c00a54367d3919d7b0e4eb896).
That revision passed [CI 436](https://github.com/Shaardvarked/SIMD.cr/actions/runs/49057512244).
The suite then had no check for Windows recovering a caller partway through
an AVX kernel's return sequence. This review adds that check and evaluates
the two optimization proposals under [revision 5](../../history/ELEMENTWISE-FOLLOWUPS.md).

| Decision | Result | Evidence |
| --- | --- | --- |
| Existing Win64 unwind sequences | Fail | Windows recovered the wrong caller at 519 of 3,385 boundaries in 232 functions. |
| Win64 cleanup in [`226485a`](https://github.com/Shaardvarked/SIMD.cr/commit/226485a) | Pass for the tested release probes | Zero late cleanups and zero native mismatches across 3,226 boundaries. The branch keeps the full clobber declarations. |
| IA1.6 AVX2 | Hold | The separate trial reintroduced the failure at 285 boundaries in 148 kernels. |
| IA1.6 AVX-512 | Hold | The separate trial reintroduced the failure at 66 boundaries in 66 kernels. |
| ADV-1 Int32 and UInt32 | Hold | In both runs, the inline trial slowed every 1–3 element case on both hosts. Keep both types on the checked Scalar path on ARM64. |

The Windows cleanup fix and x86 regression checks are integrated on
`main`. ARM64 dispatch and x86 register declarations are unchanged.
The trial patches, ARM route probe, paired timing changes and experiment
workflow remain in the [qualification checkout](https://github.com/Shaardvarked/SIMD.cr/tree/4c738f4aa2c44a8fe17902eec9b0010db0e95c75).
Use that revision in a disposable directory to reproduce the experiments.

## Windows x64

[Run 438](https://github.com/Shaardvarked/SIMD.cr/actions/runs/49069875439/job/150940780389)
built the same [native helper](../../../tools/probes/Win64-unwind/) twice,
first against the fix and then against the original source. The Windows
runner used Crystal 1.22.3 with LLVM 23.1.1 and Clang and LLVM tools 20.1.8.
The first attempt in run 437 failed at link time because the linker ran
from the compiler cache. [`5a0f12d`](https://github.com/Shaardvarked/SIMD.cr/commit/5a0f12d)
passed absolute object paths. The baseline comparison remains reproducible
at that commit. Routine CI checks only the proposed library.

| Linked image | Functions | Invalid exits | Mismatches / tested boundaries |
| --- | ---: | ---: | ---: |
| Original elementwise | 215 | 215 | 488 / 3,135 |
| Original adjacent | 17 | 17 | 31 / 250 |
| Fixed elementwise | 215 | 0 | 0 / 2,987 |
| Fixed adjacent | 17 | 0 | 0 / 239 |
| Isolated AVX2 trial, changed tier only | 149 | 154 | 285 / 768 |
| Isolated AVX-512 trial, changed tier only | 66 | 66 | 66 / 198 |

[Per-tier counts and hashes](Win64.csv) include the unchanged tiers and
adjacent probes. A boundary is the instruction pointer just before an
instruction in the return or tail sequence. Removing or moving cleanup
changes the number of boundaries. A single invalid exit can produce more
than one mismatch.

The [checker](../../../tools/elementwise/check-Win64-unwind.py) decodes
the prologue, saves, reloads, stack adjustments, jumps and returns in the
COFF object. It checks the unwind entries against those instructions. The
native driver locates each function relative to a linked probe symbol,
checks instruction bytes at each tested address and verifies the runtime
function's start. For a relocated tail jump it compares the opcode.
It constructs a fresh stack and register context from the instruction
sequence at each boundary. The Windows unwinder interprets the linked
image's metadata. The driver compares the resulting instruction and stack
pointers, eight nonvolatile integer registers and the low halves of XMM6–15.
It also checks a known framed function, a leaf without a function table
entry and a deliberately incorrect caller.

Every baseline mismatch included both RIP and RSP. Of the 519 mismatches,
287 occurred at a pop and 232 at `vzeroupper`. For AVX2 Float32 add the
original byte offsets were 407 and 408. For AVX2 `count_byte` they were
868 and 869 on the returning path. The tail transfer was clean. On the
fixed build the pop is followed immediately by return at offsets 410/411
and 865/866 respectively. These are synthetic contexts at real linked
addresses. They demonstrate incorrect recovery by Windows, without
measuring application crashes or requiring execution of wide instructions.

The inline assembly already clears upper lanes. LLVM could insert another
cleanup after stack restoration, interrupting the sequence recognized by
the [Windows x64 unwinder](https://learn.microsoft.com/en-us/cpp/build/prolog-and-epilog?view=msvc-170#epilog-code).
The Windows-only intrinsic makes cleanup visible to LLVM while the frame
is intact. The packed integer paths put it after the tail because the
compiler can vectorize the tail. All 2,150 low-half save sites remain in
the elementwise inventory. This fix makes no throughput claim.

### Independent compiler checks

The release gate uses a single module, `--release --no-debug`, targeting
`x86_64-pc-windows-msvc`. Cross-compilation on Apple Silicon used Crystal
1.22.2 / LLVM 15.0.7 and Crystal 1.22.1 / LLVM 23.1.4. Both compilers
produced late cleanup in all 232 original functions. With the fix, neither
produced any invalid exit across 3,293 and 3,226 boundaries respectively.
An additional `--release --debug` build introduced more wrappers and local
stack stores than the release gate accepts. A separate local analysis
matched the same 232 signatures and checked the additional stack access
widths. It found no late cleanup in 3,388 and 3,383 boundaries. This
supplementary check does not certify all debug wrappers.

The [AVX2](https://github.com/Shaardvarked/SIMD.cr/blob/4c738f4aa2c44a8fe17902eec9b0010db0e95c75/docs/reviews/elementwise-followups/avx2.patch) and [AVX-512](https://github.com/Shaardvarked/SIMD.cr/blob/4c738f4aa2c44a8fe17902eec9b0010db0e95c75/docs/reviews/elementwise-followups/avx512.patch) trials each start from
the corrected tree. The [expanded assembly checks](../../../tools/elementwise/check-code-generation.py)
covered 217 blocks in 215 wide kernels on both compilers for the unchanged
and two isolated x86 Linux targets. The checks cover both widths of `xor!`
and UInt16 greater-mask, register widths and masks, output constraints,
flags, memory, volatility and cleanup on branches including cold calls.
Negative tests include removing the XMM block, dropping a shift's XMM15,
consuming a wide source after cleanup and returning with dirty upper lanes.
As a negative control, lowering the Windows IR with LLVM 23
`llc --x86-use-vzeroupper=false` caused the exit check to flag all
149 changed functions in the AVX2 trial and all 66 in the AVX-512 trial.
Enabling the pass cleared those findings. Passing the exit check did not
guarantee valid Windows unwind sequences.

The AVX2 trial reduced the tier's XMM saves from 1,490 to 173. LLVM 15
emitted late cleanup on 155 exits, LLVM 23 on 154. The AVX-512 trial
eliminated all 660 such saves in its tier and broke 66 exits on each
compiler. [Windows AVX2](https://github.com/Shaardvarked/SIMD.cr/actions/runs/49070908440/job/150943990448)
confirmed incorrect recovery in all AVX2 elementwise kernels except
`xor!`. [Windows AVX-512](https://github.com/Shaardvarked/SIMD.cr/actions/runs/49070908440/job/150943990754)
confirmed the same 66 failures as the
[first AVX-512 job](https://github.com/Shaardvarked/SIMD.cr/actions/runs/49070205585/job/150941776807).
The trial jobs collect reports even on a negative result. A successful
job means the experiment ran.

The first AVX2 patch failed at a blank context line on Windows.
The next run exposed a two-push frame with no calls in UInt16 greater-mask.
The checker now accepts push-only frames without calls under the
[Windows stack rules](https://learn.microsoft.com/en-us/cpp/build/stack-usage?view=msvc-170#function-types)
and rejects an unaligned frame with calls. Both setup failures preceded
the completed trial and neither counted as a measurement.

Both tiers stopped at unwind correctness. No exemption was added to the
source checker. There was no timing, combined trial, native multi-module
inventory, complete GPR/XMM preservation test across actual trial calls,
or execution test of live full-width values across the narrowed blocks.
Those remain prerequisites for any future replacement. The release probe
covers the 215 elementwise and 17 adjacent kernels only.

### Execution on the qualification branch

All 23 jobs in [CI 441](https://github.com/Shaardvarked/SIMD.cr/actions/runs/49070908600)
passed at `4c738f4`. Earlier routine verification runs on this branch were
superseded as fixes were pushed. The [Windows job](https://github.com/Shaardvarked/SIMD.cr/actions/runs/49070908600/job/150944073198)
at `4c738f4` reproduced **0 / 3,226**. All 232 mapped functions matched the
fixed inventory from run 438. In separate execution tests Windows exposed
AVX2 and AVX-512 with BMI2 and POPCNT, passed the generated consumer and
ran 932 examples with no pending cases. The
[Linux x64 release job](https://github.com/Shaardvarked/SIMD.cr/actions/runs/49070908600/job/150944073406)
used LLVM 22.1.3, running natively except for AVX512-FP16 under Intel SDE.
The two [Intel Mac](https://github.com/Shaardvarked/SIMD.cr/actions/runs/49070908600/job/150944073183)
[partitions](https://github.com/Shaardvarked/SIMD.cr/actions/runs/49070908600/job/150944073264)
exposed AVX2 and used LLVM 15.0.7. They reported 474 and 457 examples
with zero failures or errors. Three ARM cross-compilation examples were
pending there. The local M5 Pro passed `bash tools/verify.sh`, including
1,215 debug and 1,164 optimized examples, 35 elementwise Python tests,
five source-checker tests and independent consumers.

## ARM64 multiplication

The [inline trial](https://github.com/Shaardvarked/SIMD.cr/blob/4c738f4aa2c44a8fe17902eec9b0010db0e95c75/docs/reviews/elementwise-followups/adv1.patch) adds two NEON vectors per iteration for
wrapping Int32 and UInt32 multiply, leaves other unroll factors at four
and routes omitted Auto to NEON from four elements. The
[outlined variant](https://github.com/Shaardvarked/SIMD.cr/blob/4c738f4aa2c44a8fe17902eec9b0010db0e95c75/docs/reviews/elementwise-followups/outline.patch) applies on top and moves just the two
new kernels out of line. Both compare to the same corrected source.

The [route probe](https://github.com/Shaardvarked/SIMD.cr/blob/4c738f4aa2c44a8fe17902eec9b0010db0e95c75/tools/elementwise/adv1_routes.cr) covers lengths
0–65 with omitted Auto, runtime Auto, explicit Scalar, NEON and SVE. With
NEON masked or all features disabled it requires Scalar for Auto and
rejection of unsupported requests. The focused specs also exercise aliases,
overflow, byte offsets and guard pages. On the M5 Pro each variant passed
67 examples per combination of debug or release and unmasked, `neon` or
`all` in separate processes. Both enabled builds made 3,298 direct calls
per type. This Mac has no SVE. The linked worker showed the two intended
`mul.4s` sequences. In the outlined variant both typed callers branch
to distinct `mul_neon` functions. Removing the ARM handoff while leaving
the trace in place failed the optimized IR check.

### Timing method

[All intervals](timings.csv) are B/A elapsed time ratios. Smaller favors
B. Each run covers 48 public cases and four controls per
primary case. All inputs are disjoint, use omitted Auto and place the
destination at byte offset 0 or 8. For each source the equal-work control
and the 5% additional B calls use separate builds. The injected control
reports both raw time and time normalized per actual call. During public
comparisons A always ran Scalar. B ran Scalar at 1–3 and NEON from 4.

Each collection used three fresh release build pairs, eleven matched
worker restarts per pair, a 500 µs calibration target and both AB and BA
order. Cases through 16 elements also ran at twice the calibrated count.
The 95% intervals resample builds and whole restarts with 2,001 draws.
CSV columns such as `AB-2` select an order and duration, `AB` pools
durations and `2` pools orders. Empty columns indicate an inapplicable
grouping. Decision flags preserve overlapping reasons. A confirmed loss or
persistent bias is a two-run result and appears on both affected rows.
The [acceptance rules](../../history/ELEMENTWISE-FOLLOWUPS.md#performance-decisions)
apply separately to each host. A failed control keeps the corresponding
trial exploratory, even if its primary cases look faster.

### Results

The [inline Linux job](https://github.com/Shaardvarked/SIMD.cr/actions/runs/49070205585/job/150941776861)
ran on a Neoverse N2 with SVE and SVE2. It used Crystal 1.22.3 and LLVM
22.1.3 on Ubuntu 24.04 ARM64, passed all six sets of 67 examples and
executed 3,288 direct calls per type in each enabled build. The linked
worker contained both handwritten multiply sequences. This job passed
within a workflow whose first AVX2 patch failed to apply. Its measurements
are from the Linux runner, independent of the local ARM64 container checks.

The M5 Pro used macOS 27.2, Crystal 1.22.1 and LLVM 23.1.4. It shared the
machine with other work during measurement. The failed controls are
retained. No individual run, case or control was replaced.

The [outlined Linux job](https://github.com/Shaardvarked/SIMD.cr/actions/runs/49070908440/job/150943990674)
used the same CPU model, compiler and features. It also passed all six
sets of 67 examples, ran the SVE requests natively, counted 3,288 direct
calls per enabled type and produced both linked multiply sequences.

The ranges below are point estimates across the two types and two byte
offsets, pooled over orders and durations within each case. Losses count
distinct public cases whose lower 95% bound exceeded 1 in both runs.
Controls count failed pooled checks out of 32 per host and variant.

| Host and kernel | Four elements, run 1 | Four elements, run 2 | 1–3 elements, both runs | Losses / 48 | Failed controls / 32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| M5 Pro inline | 0.759–0.771 | 0.750–0.762 | 1.068–1.206 | 12 | 1 |
| Linux inline | 0.841–0.842 | 0.841–0.842 | 1.066–1.084 | 12 | 1 |
| M5 Pro outlined | 0.850–0.891 | 0.874–0.893 | 1.066–1.238 | 19 | 4 |
| Linux outlined | 0.894–0.895 | 0.894–0.895 | 1.066–1.084 | 24 | 1 |

#### Failed controls

| Sample | Run | Source | Work | Case | 95% interval |
| --- | ---: | --- | --- | --- | ---: |
| M5 Pro inline | 2 | trial | 5% extra, per call | UInt32 +8 | 1.001700–1.013661 |
| Linux inline | 1 | base | equal work | UInt32 +0 | 0.998489–0.999687 |
| M5 Pro outlined | 1 | trial | equal work | Int32 +0 | 0.992772–0.999530 |
| M5 Pro outlined | 2 | base | equal work | Int32 +0 | 0.984099–1.071855 |
| M5 Pro outlined | 2 | base | equal work | Int32 +8 | 0.979948–1.056769 |
| M5 Pro outlined | 2 | base | 5% extra, per call | UInt32 +0 | 0.992760–0.998752 |
| Linux outlined | 1 | trial | equal work | Int32 +0 | 0.997586–0.999724 |

Both variants looked faster at four elements. Both also showed repeatable
losses at every shorter length on each host, and both missed the control
criteria. Outlining added losses at 8 elements on both hosts, at 16 and
16,384 in some M5 Pro cases and at 16 and 1,024 on Linux. Neither variant
qualifies. The inline and outlined trials failed two and five of their
respective 64 pooled control checks. All raw injection intervals detected
the extra work.

[Sample hashes and counts](samples.csv) cover 40 collections and 236,544
paired measurements. The M5 Pro repeated three short measurement blocks in
the second inline comparison and one in the first outlined comparison
under the predeclared minimum time rule. Each repeat included the entire
block with both orders. Linux required no repeats. Independent replay of
all four directories reproduced every interval and decision. The CSV
labels `apple` and `linux` refer to the inline variant, `outlined` and
`outlined-linux` to the respective out-of-line variants.

## Reproduction and evidence

Use [`4c738f4`](https://github.com/Shaardvarked/SIMD.cr/commit/4c738f4aa2c44a8fe17902eec9b0010db0e95c75)
for the library and tooling. The inline trial used
[`917770e`](https://github.com/Shaardvarked/SIMD.cr/commit/917770e)
with identical library and benchmark inputs. Start each trial in a
separate clean directory. Use a new output directory for each collection.

```sh
bash tools/verify.sh
python3 -I -m unittest discover -s tools/elementwise
python3 -I tools/elementwise/check-code-generation.py --arch x86_64
python3 -I tools/elementwise/check-Win64-unwind.py /path/to/new-static-results
```

The static check requires `llvm-objdump` and `llvm-readobj`. On Windows x64
with Crystal, Clang and the Windows SDK, run the native check. To reproduce
the original failure, use the same tools against `src` from `6c19427` in
an isolated directory. Use `--report-only` only when intentionally collecting
negative results. For a register-save experiment apply exactly one of
`avx2.patch` or `avx512.patch` to the corrected source, then add
`--compiler-cleanup AVX2` or `--compiler-cleanup AVX512` to the x86 code
generation check and run the native check on that tree.

```powershell
python -I tools/elementwise/check-Win64-unwind.py "$env:RUNNER_TEMP/unwind" --native
```

For the multiply trials the [experiment workflow](https://github.com/Shaardvarked/SIMD.cr/blob/4c738f4aa2c44a8fe17902eec9b0010db0e95c75/.github/workflows/elementwise-trials.yml)
contains the exact mask and spec commands. Start with `SIMD_DISABLE_FEATURES`,
`SIMD_TRACE_DISPATCH` and `CRYSTAL_OPTS` unset. Set `variant=inline` or
`variant=outlined` in a clean ARM64 checkout.

```sh
scratch=$(mktemp -d)
mkdir "$scratch/base"
cp -R src "$scratch/base/"
git apply docs/reviews/elementwise-followups/adv1.patch
if [ "$variant" = outlined ]; then
  git apply docs/reviews/elementwise-followups/outline.patch
fi
python3 -I tools/elementwise/check-code-generation.py --arch aarch64 --neon-mul32
python3 -I tools/elementwise/qualify.py adv1 "$scratch/results" \
  --base "$scratch/base" --candidate . --blocks 11 --us 500
python3 -I tools/elementwise/qualify.py replay "$scratch/results" \
  --base "$scratch/base" --candidate .
```

A timing Hold returns status 1 and prints the reasons. An error before
collection or replay completes is a failed experiment. Replay checks all
ten collections, their source and worker hashes, declared routes, compiler
commands, restart counts, paired rows and the recomputed decision. It
rejects a repeated sample even if its rows have been reordered. Historical
`target-aa`, `target-inject` and `target-release` also replayed successfully
under the original format.

The original local evidence directory is
`docs/reviews/.local-elementwise/followups/qualification-6c19427/`.
It contains the raw paired rows, manifests, decisions, replay logs, COFF
objects, native boundary reports and focused checks. It is excluded from
Git. The CSV summaries in this directory retain the per-run intervals,
flags and build hashes. The hosted artifacts have limited retention.
