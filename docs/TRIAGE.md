# Triage and verification

## Work queue

There are no open P0 or P1 items. Priority sets the order of work.

**P2 · Compare AVX2 addition on native x86-64.** Start with
`SIMD_DISABLE_FEATURES=avx512 crystal run --release tools/bench_vs_autovec.cr`.
This checks large byte buffers. Follow the [comparison plan](PLAN.md#what-to-measure)
for the matched public calls. Record a keep or replace decision separately
for `UInt8` and `Float32`. Keep the current body unless a gain survives
reversing the run order and rebuilding.

Keep one item per PR. Split work that spans domains or file families.
Include a reproducer and a stopping condition for each item. When an item
lands, remove it here and record the outcome in
[the changelog](../CHANGELOG.md). Apply the [kernel sharing rule](TECH_DEBT.md#2-handwritten-assembly-across-isa-tiers)
during maintenance. No further family conversions are queued.

## P2-B2. SME integration reference

The [SME kernels](../src/simd/backends/arm/sme) extend the NEON tier for
GEMM, quantized GEMV and dot products. Check each required feature and
streaming vector length. Declare every Z and P register clobbered at mode
changes, predicate edges and retain the NEON fallback. Check lengths under emulation
and measure on hardware. The [GEMM](BENCHMARKS.md#sme-gemm-on-the-m5-pro-fmopa-panels-in-neons-tier)
and [GEMV](BENCHMARKS.md#sme2-gemv-in-the-library-gemv_u8_i8_i32-toolsbench_gemv_sme2cr)
results explain the dispatch choices.

## Verification ladder

Run the lowest rung that covers the change; before a push, run every rung your
host can run. Rows marked "only" run only on the host named; CI runs the two
Linux ones, so on other hosts they are covered at push time.

| Rung | Command | Use when |
| --- | --- | --- |
| Fast | `crystal build --no-codegen examples/demo.cr` | Any edit to `src/` |
| Cross-arch | `crystal build --no-codegen --target x86_64-unknown-linux-gnu examples/demo.cr` | Any edit to x86 backends or compiler fragments — an aarch64 host never compiles them |
| Format | `crystal tool format --check src spec examples tools` | Always |
| x86 layout | `crystal run tools/x86_backend_layout.cr -- --lint` | After moving or generating x86 backend methods |
| Win64 epilogues | `python3 -I tools/check_win64_epilogues.py` | After changing AVX exit paths. Scans a cross-compiled x64 spec object. Native caller recovery is a separate test. |
| Asm clobbers | `python3 tools/check_vzeroupper_clobbers.py` | Any x86 inline-asm edit: an asm block that ends in `vzeroupper` must clobber every one of ymm0-ymm15 (zmm0-zmm15 in AVX-512 code), since it zeroes their upper halves; CI's `verify` job runs it |
| Fragments | `node tools/kernel_compiler_fragments.mjs --check` | Any `.crfrag` edit |
| Inventory | `bash tools/verify_spec_inventory.sh` | Adding or removing a spec file |
| Suite | `SIMD_SKIP_COMPILE_PROBES=1 crystal spec --warnings all --error-on-warnings` | Any behavior change. Compare failures with the starting revision. |
| Consumer | `bash tools/verify_consumer.sh` | Any `require` path or public API change |
| Docs | Relative-link and anchor check from `.github/workflows/ci.yml` | Any `*.md` edit |
| Full | `bash tools/verify.sh` | Before push or release, on any host |
| Full, x86-64 only | `node tools/verify_checkpoint.mjs`, which also runs the five x86 guard-page runners (`tools/run_{byte_scan,compiler,bit_ops,encoding,numeric}_guards.mjs`, built with `--mcpu x86-64`) and `tools/fuzz_macro_graphs.cr` (its SSE2/AVX2 kernels refuse to compile elsewhere) | Before a release, on an x86-64 host; CI's `checkpoint` job runs it on `ubuntu-latest` |
| Full, AArch64 Linux only | `node tools/run_neon_guards.mjs` and `node tools/run_numeric_guards.mjs --release` | After a NEON or SVE kernel change; CI's `ubuntu-24.04-arm` job runs them, and the `sve` job runs them under QEMU at each SVE vector length |
| SVE, any host with Docker | `tools/sve_spec.sh [SPEC...]` (`SIMD_SVE_VL` picks the vector lengths) | Any SVE kernel or AArch64 dispatch change: builds the specs once and runs them as AArch64 Linux under `qemu-aarch64 -cpu max` at 128 to 2048 bits, every length at once, in an arm64 container; CI's `sve` job runs the whole suite natively at 128 bits and under QEMU at 256, 512 and 2048 |
| x86-64 suite, Apple silicon only | `tools/rosetta_spec.sh` (any command: `tools/rosetta_x86.sh CMD`); `SIMD_ROSETTA_MASKS="none avx2 ssse3 all"` builds once and runs every mask at once | Any x86 backend or compiler-fragment change: runs the SSE2–AVX2 code as x86-64 under Rosetta 2; failures listed in `tools/rosetta_known.txt` are reported as known, and native x86-64 remains the authority |
| Remote | `node tools/remote_check.mjs CHECK...` on another machine | A change to code that needs hardware CI does not reliably get and your host lacks, chiefly AVX-512; paste back the report it prints |

## Definition of done for any change here

- The relevant checks pass and the suite has no new failures relative to the
  starting revision.
- New behavior has a spec, and new specs are added to `tools/spec-partitions.txt`
  (`verify_spec_inventory.sh` enforces exact coverage).
- `CHANGELOG.md` `[Unreleased]` gains an entry; user-visible contracts also
  update `README.md`, `docs/API.md`, or `docs/OPS.md`.
- Structural changes update `docs/ARCHITECTURE.md`; retired debt updates
  `docs/TECH_DEBT.md` and, if it was queued here, is removed from this file.
