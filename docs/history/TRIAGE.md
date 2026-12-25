# Triage and verification

> **Archived on 24 December 2026. This page is a record, not current advice.** The work queue and checks are in [TRIAGE.md](../TRIAGE.md).

## Work queue

**Handoff · 2026-12-23.** Use `b12569e` (based on
`6f47323`) as the first-wave baseline. It includes [D1–D3](CAPABILITY-PLAN.md#correctness-fixes),
[06 · Half storage](CAPABILITY-PLAN.md#numeric-graphs-and-layout),
[08 · Arm FP16 FMA](CAPABILITY-PLAN.md#arm-half-precision) and
[12 · Reverse comparison](CAPABILITY-PLAN.md#byte-comparison-and-shard-integration).
See [first-wave verification](#first-wave-verification) for those results.

### Second-wave verification

Local `09d4e18` adds [21 · Arm FP16 arithmetic](CAPABILITY-PLAN.md#21-native-binary-arithmetic)
and [09 · Float32 channels](CAPABILITY-PLAN.md#09-interleaved-float32-channels).
The local archive `2026-12-22-wave2.6wxlyliS/` holds the patches, raw
results and replay instructions. The [verification ladder](#verification-ladder)
still applies to further changes.

- **21** uses native FP16 for explicit NEON and supported SVE requests.
  The [M5 Pro comparison](BENCHMARKS.md#arm-fp16-binary-arithmetic-on-the-m5-pro)
  found a slowdown at eight for every operation and layout when enabling
  native `Auto` from one. Keep the existing automatic route.
- **09** supports two to four channels with Float32 buffers throughout.
  The [spec](../../spec/compiler-float-lanes_spec.cr) covers guarded layouts,
  aliases, FMA, sums and tier selection. An SSE2 packing test exposed
  an operand numbering error during development. Generated assembly
  now numbers all cursor outputs before untied inputs.

| Environment | Local evidence |
| --- | --- |
| M5 Pro, Crystal 1.22.3, LLVM 23.1.7 | `bash tools/verify.sh` passed 1,264 debug and 1,210 optimized examples including the new runtime cases. Debug included compile probes. Fresh consumer and granular imports passed. The FP16 and tier specs passed 58 examples per build with no mask, `arm_fp16` disabled or NEON disabled. |
| Linux Arm64 VM | NEON and numeric guard runners passed with fault controls. The release selection passed 82 examples unmasked and 82 with `arm_fp16` masked. |
| QEMU Arm64 | 97 release examples passed at each matching SVE and SME length of 128, 256, 512, 1,024 and 2,048 bits. The binary operations still run at the NEON tier. |
| Rosetta x86-64 | Crystal 1.20.0 and 1.22.3 passed 115–116 focused examples in each of six configurations. The 09 release selection passed eight per configuration on 1.22.3. A separate probe observed the vector loop offset on NEON, SSE4.1 and AVX2. |
| Emulated Linux x86-64 | Intel SDE passed all eight 09 runtime cases with high registers unmasked, with AVX-512 masked and with FMA masked. The independent FP16 rounding fixture also passed unmasked. |
| Cross-compiled Win64 | The LLVM 23 suite object and LLVM 15 focused object had zero epilogue violations over 3,540,981 and 244,210 instructions respectively. |

### Isolated trials

[42 and 41](CAPABILITY-PLAN.md#private-consumer-trials) were tried in a
private consumer. The results were inconclusive, so it keeps its own code and
dependency list.

[29 · Static rearrangement](CAPABILITY-PLAN.md#29-static-lane-rearrangement)
remains a standalone 2×3 transpose and inverse. NEON and translated
SSE2 passed both guard placements for lengths 0–67, in place and
disjoint. In one M5 Pro process, NEON achieved 1.98–1.99× the runtime
map’s throughput at 65,536 words and 0.40–0.52× at six or seven words
in place. Keep graph syntax open. See `29/summary.tsv` for every size.

[12 · Reverse comparison](CAPABILITY-PLAN.md#neon-reverse-search-experiment)
is implemented. Keep the wrapper, loop and `Auto` policy. The
[two-word experiment](BENCHMARKS.md#bounded-suffix-experiments) ran
slower at block boundaries. The [wrapper study](../reviews/2026-12-22-neon-wrapper/README.md)
found regressions after a forward hit even without a page split.
The [M5 Pro calibration](../reviews/2026-12-24-neon-calibration/README.md#which-instructions-ran)
tested extra work in an inlined loop at matched addresses. Its pass
counts give no resolution limit for comparing different implementations.
The [v2 code placement control](../reviews/2026-12-24-neon-displacement/V2.md)
left five cases undetermined and three void. It did not establish that
a single layout can resolve a 1–2% implementation difference.
The [background experiment](../reviews/2026-12-24-neon-background/README.md)
was withdrawn before implementation. It confused a loop's first full
batch with frequency of use.

**[Candidate R](CAPABILITY-PLAN.md#candidate-r-not-pursued) (not pursued).**
The investigation is closed. No repeat pilot or candidate timing is planned.
The [27/28 pilot](../reviews/2026-12-23-neon-paths/README.md#why-there-is-no-candidate-time)
warmed one build per process, so two-file priming cannot address its miss.
All 28 controls passed together in about 32% of resamples from that
one M5 Pro pilot. Repeated reverse hits took 4.5–6.7% longer at +44
than at +0 with unchanged code. R moves its loads by 12 bytes and saves
three instructions per traced hit. With an assumed 7% time reduction,
all four required cases passed in 72% of simulated 96-round comparisons.
If R is ever reopened, test more than two code positions. A missed
control makes only its case at that position inconclusive.

The [joint API proposal](MISMATCH-BOUNDS.md) remains closed. No changes
to other trace sites, code padding, consumers or dependencies are queued.

### Next work

The next shared API sequence is
[03 · Gather, 04 · Scatter and 02 · Masked access](CAPABILITY-PLAN.md#memory-and-lane-order).

The [archived caller comparison](CAPABILITY-PLAN.md#isolating-the-effect-of-the-forward-search)
is complete. The [instruction traces](../reviews/2026-12-23-neon-paths/README.md#executed-instructions)
verify the search path on shared and spread offsets. Keep both as
controls for any new kernel or wrapper.

### Open qualification

The full hosted [CI matrix](../../.github/workflows/CI.yml), native x86-64,
native Windows and native SVE remain open for both waves.

- When authorized to publish a candidate, use a separate `qualification/…`
  branch in SIMD.cr. Leave remote `main` and release tags unchanged.
- Record the tested SHA, run link, failures and emulated or skipped targets.
  The `native-win64` job checks caller recovery for its probe. The object
  scan checks instruction placement.

### First-wave verification

These local checks passed at `b12569e`. The [evidence notes](CAPABILITY-PLAN.md#evidence-behind-the-plan)
identify the archived inputs. [M5 Pro timings](BENCHMARKS.md#half-precision-matrix-endpoints-and-reverse-scans-on-the-m5-pro)
include the short matrix regressions and the reverse scan's alignment costs.

| Environment | Coverage |
| --- | --- |
| Apple M5 Pro, Crystal 1.22.3, LLVM 23.1.7 | `bash tools/verify.sh` passed 1,254 debug and 1,202 optimized examples. Debug included compile probes. Fresh consumer imports, SME state and matrix endpoints also passed. |
| Linux Arm64 | NEON and numeric guard pages passed in an Arm VM and under QEMU. QEMU passed 192 examples per [matching SVE/SME width](CAPABILITY-PLAN.md#scalable-test-geometry), 57 per unequal pair (128/512 and 512/128 bits) and 17 with `arm_bf16` masked. Native SVE remains open. |
| Translated or emulated x86-64 | Rosetta passed 195–196 focused examples in each of ten configurations across Crystal 1.20.0 and 1.22.3. Intel SDE in a QEMU guest passed 78 focused examples, 16 masked storage cases and a guarded FP16 case. Native x86-64 remains open. |
| Cross-compiled Win64 | Zero epilogue violations in the LLVM 23 suite object (3,493,919 instructions) and the focused LLVM 15 object (313,084). Native Windows execution remains open. |

For matrix regressions, assert the selected route and the result. A
fallback can produce the right answer while bypassing the affected loop.

| Fix | Regression coverage |
| --- | --- |
| [D1 · Live streaming length](CAPABILITY-PLAN.md#d1-live-streaming-length) | [SME state check](../../tools/check-SME-state.cr) in `sve`. Start at 64 bytes and request 64, 32 and 256 on the same thread in separate runs. |
| [D2 · Caller ZA state](CAPABILITY-PLAN.md#d2-caller-za-state) | The same tool checks clean entry, a pending save and recovery. Run on native SME2 and under QEMU, including the [combined check](CAPABILITY-PLAN.md#combined-regression-check). |
| [D3 · Matrix endpoints](CAPABILITY-PLAN.md#d3-matrix-endpoints) | [Endpoint check](../../tools/check-matrix-endpoints.cr) in `native-arm64`, `sve` and `avx512`. Cover all 13 endpoint cases and five quantized row loops. |

### Maintaining the queue

1. Classify defects as P0 for safety or data integrity, P1 for a broken
   supported use case or P2 for narrower defects with a workaround or
   limited impact.
2. Give each item a reproducer and a stopping condition. Split work across
   domains or file families into separate items. Keep one item per PR.
3. Apply the [kernel sharing rule](../TECHNICAL-DEBT.md#2-handwritten-assembly-across-isa-tiers)
   during maintenance. No further family conversions are queued.
4. When an item lands, remove it from the queue and record the outcome in
   [the changelog](../../CHANGELOG.md).

## P2-B2. SME integration reference

P2-B2 records the original SME integration. See the [work queue](#work-queue)
for current qualification.

The [SME kernels](../../src/SIMD/backends/ARM/SME) extend the NEON tier for
GEMM, quantized GEMV and dot products. Check each required feature and
streaming vector length. Declare every Z and P register clobbered at mode
changes, predicate edges and retain the NEON fallback. Check lengths under emulation
and measure on hardware. The [GEMM](BENCHMARKS.md#sme-gemm-on-the-m5-pro-fmopa-panels-in-neons-tier)
and [GEMV](BENCHMARKS.md#sme2-gemv-in-the-library-gemv_u8_i8_i32-toolsbenchmark-gemv-sme2cr)
results explain the dispatch choices.

## Verification ladder

Run the lowest applicable rung first, then cover the other triggers that
match the change. Before a push, run every rung the host supports.
CI covers both Linux-only rungs on branch pushes except `bench/**`, which
trigger the benchmark workflow.

Run commands from the SIMD.cr root. For capability work, also apply the
[operation-specific checks](CAPABILITY-PLAN.md#completing-a-change).

| Rung | Command | Use when |
| --- | --- | --- |
| Fast | `crystal build --no-codegen examples/demonstration.cr` | Any edit to `src/` |
| Cross-arch | `crystal build --no-codegen --target x86_64-unknown-linux-gnu examples/demonstration.cr` | Check ready-made x86 paths from another host. For compiler fragments use a graph that exercises the change, such as `examples/vector-mathematics.cr`, in place of the demonstration. |
| Format | `crystal tool format --check src spec examples tools` | Always |
| x86 layout | `crystal run tools/x86-backend-layout.cr -- --lint` | After moving or generating x86 backend methods |
| Win64 epilogues | `python3 -I tools/check-Win64-epilogues.py` | After changing AVX exit paths. Scans a cross-compiled x64 spec object. Native caller recovery is a separate test. |
| Asm clobbers | `python3 tools/check-vzeroupper-clobbers.py` | Any x86 inline-asm edit. Blocks ending in `vzeroupper` must clobber all ymm0-ymm15 (zmm0-zmm15 in AVX-512 code) because the instruction zeroes their upper halves. CI runs this in `verify`. |
| Fragments | `node tools/kernel-compiler-fragments.mjs --check` | Any `.crfrag` edit |
| Inventory | `bash tools/verify-spec-inventory.sh` | Adding, removing or renaming a top-level `spec/*_spec.cr` file |
| Suite | `SIMD_SKIP_COMPILE_PROBES=1 crystal spec --warnings all --error-on-warnings` | Any behavior change. Compare failures with the starting revision. |
| Consumer | `bash tools/verify-consumer.sh` | Any `require` path or public API change |
| Docs | Run the relative-link and anchor check in the `verify` job of `.github/workflows/CI.yml` | Any `*.md` edit |
| Full | `bash tools/verify.sh` | Before push or release, on any host |
| Full, x86-64 Linux only | `node tools/verify-checkpoint.mjs` runs `tools/fuzz-macro-graphs.cr` and the five x86 guard runners (`tools/run-byte-scan-guards.mjs`, `tools/run-compiler-guards.mjs`, `tools/run-bit-operations-guards.mjs`, `tools/run-encoding-guards.mjs`, `tools/run-numeric-guards.mjs`). The guards build with `--mcpu x86-64`. | Before a release on Linux x86-64. CI splits the gates across `checkpoint` and `verify` on `ubuntu-latest`. |
| Full, AArch64 Linux only | `node tools/run-NEON-guards.mjs` and `node tools/run-numeric-guards.mjs --release` | After a NEON or SVE kernel change. CI’s `native-arm64` job on `ubuntu-24.04-arm` runs them, and the `sve` job runs them under QEMU at each emulated SVE vector length |
| SVE and SME, any host with Docker | `tools/SVE-spec.sh [SPEC...]` builds once. `SIMD_SVE_VL` lists SVE lengths in bits. `SIMD_SME_VL` fixes one independent streaming length. | Exercise changed Arm dispatch or scalable kernels with the affected specs. Follow the [width and SME rerun rules](CAPABILITY-PLAN.md#scalable-test-geometry). The `sve` job also tests live streaming length changes and caller ZA state under QEMU. |
| x86-64 suite, Apple silicon only | `tools/Rosetta-spec.sh` runs SSE2–AVX2 under Rosetta 2. Set `SIMD_ROSETTA_MASKS="none avx2 ssse3 all"` for one build across masks. For other commands use `tools/Rosetta-x86.sh CMD`. | Any x86 backend or compiler-fragment change. Report known differences from `tools/Rosetta-known.txt` separately. Native x86-64 remains the authority. |
| Remote | `node tools/remote-check.mjs CHECK...` on another machine | When the host lacks required hardware and CI cannot reliably supply it, chiefly AVX-512. Return the printed report. |

## Definition of done for any change here

- Check the relevant results against the starting revision. Require the
  applicable checks to pass and no new suite failures. Report any failed,
  skipped or unavailable checks. Leave the corresponding claims open.
- Add a spec for new behavior. List each top-level `spec/*_spec.cr` exactly
  once in `tools/spec-partitions.txt` with a unique partition name.
  `verify-spec-inventory.sh` checks both conditions.
- Record the change in `CHANGELOG.md` under `[Unreleased]`. For public
  contracts update `README.md`, `docs/API.md` or `docs/OPERATIONS.md`.
- For structural changes update `docs/ARCHITECTURE.md`. For retired debt
  update `docs/TECHNICAL-DEBT.md` and remove any corresponding queue item.
