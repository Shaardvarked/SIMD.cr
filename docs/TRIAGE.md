# Triage Plan

An ordered work queue for `simd`. Unlike [TECH_DEBT.md](TECH_DEBT.md), which
records *why* structural compromises exist and what would retire them, this file
sequences the concrete next actions: what to fix first, what evidence justifies
the priority, and what "done" means for each item.

Each block of work gets a decision-complete implementation plan in [PLAN.md](PLAN.md) — exact edits, exact assembly, verification commands, and commit boundaries — which is rewritten when the next block starts. Items move here first, get pulled into a plan when work starts, and are deleted from this queue when they land.

**Rules for this queue**

1. One item per PR. If a fix grows past one domain or one file family, split it
   into sub-items here first.
2. Every item carries a **reproduction command**. An item without one is a
   suspicion, not a triage entry — go find the evidence first.
3. Priority means order of work, not severity. P0 items are ordered first
   because they block trustworthy signal from everything else.
4. When an item lands, delete it from this file and record the outcome in
   `CHANGELOG.md`. This queue should stay short enough to read in one sitting.

## Known-red baseline

The suite is green on aarch64 in both the masked and unmasked runs, and every
CI job passes as of run 47734628416: x86-64 Linux (one `verify` job on an
AVX-512 machine, the other and `checkpoint` on AVX2 only), macOS on Apple
Silicon (M1) and Intel, Windows x86-64, and AArch64 Linux.

On a dedicated AVX-512 machine (AMD EPYC 9B45, Zen 5, with VBMI2, VNNI,
BF16 and VP2INTERSECT; Crystal 1.22.3, LLVM 22.1.3), `tools/remote_check.mjs`
at 61c1187 plus the r18 fix (0c52b0e) also passes: `avx512` with both
register sets (495 examples each), and the checkpoint's `release` (all 19
feature masks), `debug:high-registers`, `fuzz:random-dags-high-reg` and every
`guards:*` step.

---

## P0 — Restore trustworthy signal

No P0 items are open.

---

## P1 — Make the tier interface honest

No P1 items are open: per-call tiers for every explicit backend (P1-1) and the
dispatch trace (P1-2) landed in Phase B (B0 to B17), recorded in `CHANGELOG.md`.

---

## P2 — Consistency and release hygiene

No P2 items are open.

## P2-B — AArch64 extensions the hardware has but the library does not use

### P2-B2. SME for matrix-shaped operations: gemm and gemv_u8_i8_i32 done

**Built (2026-12-09).** `gemm_f32` and `gemm_f64` run SME `fmopa` panels
(`src/simd/backends/arm/sme/linalg.cr`) as an extension of NEON's tier, as
DotProd and I8MM are (docs/PLAN.md D4): `SIMD::CPU.sme?` and
`sme_f64f64?` detect FEAT_SME and FEAT_SME_F64F64 on Linux (HWCAP2), macOS
(`hw.optional.arm.FEAT_*`) and Windows (`PF_ARM_SME*`), `sme_vector_bytes`
reads the streaming vector length, `SIMD_DISABLE_FEATURES` masks them with
`sme`, `sme_f64f64` or `neon`, and the dispatch trace names the set
`neon_sme`. `Auto` runs it on the shapes where it measured faster than
NEON's kernels on the M5 Pro, explicit `NEON` at every shape. On the M5 Pro
it took 0.12-0.27 of NEON's time for f32 from 64 x 64 x 64 and 0.19-0.43
for f64 (`docs/BENCHMARKS.md`). The kernels are vector-length agnostic and
predicated at every edge. AArch64 builds need LLVM 16 or later
(`src/simd/core.cr`), so the kernels use f64's LLVM 16 feature name,
`sme-f64f64`.

**Verification.** No GitHub-hosted runner has SME. The suite runs the
kernels on the M5 Pro (explicit `NEON` at every gemm shape, guard pages
included) and in CI's `sve` job under QEMU's `-cpu max`, which exposes SME
and which the job now requires; elsewhere CI only compiles them. Under QEMU
the linalg and tier specs also passed at streaming vector lengths of 128,
256, 512 and 2,048 bits.

**`Quant.gemv_u8_i8_i32` on SME2: built (2026-12-10).** Outer products waste
a gemv (one useful column of each tile), and streaming SVE `sdot` ran at
0.07-0.58 of NEON in the spike (`tools/probes/sme/gemv_u8_i8_spike.cr`).
SME2's multi-vector `usdot` into ZA vector groups, with the row sums reduced
inside ZA, is what the library runs (`src/simd/backends/arm/sme/quant.cr`):
two vector-length-agnostic layouts with a predicated last step of k, the
rows past the last whole pass on NEON, `SIMD::CPU.sme2?` on Linux (HWCAP2),
macOS (`hw.optional.arm.FEAT_SME2`) and Windows (`PF_ARM_SME2_*`), and the
`sme2` mask. On the M5 Pro `Auto` runs it from k = 1,024 at any m with a
pass, and otherwise from 64 rows, 64 columns and 16 KiB of A. At the shapes
it takes, `Auto` ran 1.0-4.1x as fast as NEON's I8MM kernels, except at
64 x 512 in runs slowed by other load (0.56). Explicit `NEON` runs it
wherever a pass fits (`docs/BENCHMARKS.md`). CI runs it in the `sve` job under QEMU
10.2 (FEAT_SME2 needs 10.1; Ubuntu 24.04 has 8.2) at streaming vector
lengths of 128 to 2,048 bits.

**`Quant.dot_u8_i8` and `dot_i8_i8` on SME2: built (2026-12-10).** The same
streaming loads with `usdot`/`sdot` into eight ZA vector groups in turn
(`SIMD::ARM::SMEQuant`), summed once at the end. On the M5 Pro they matched
NEON at 6 KiB and ran 1.2-1.3x as fast at 8 KiB, where `Auto` starts them,
and 6.2-7.8x from 256 KiB to 1 MiB (`docs/BENCHMARKS.md`).

**`SIMD.dot_f32` and `dot_f64` on SME2: built (2026-12-10).** The same loop
with `fmla` into the ZA groups (`SIMD::ARM::SMEDistances`; FEAT_SME_F64F64
for Float64). Against NEON's eight-accumulator kernels on the M5 Pro they
ran 1.12-1.14x as fast at 12 KiB of each input and 1.24-1.28x at 14 KiB,
where `Auto` starts them, and 6.9-7.8x at 1 MiB (`docs/BENCHMARKS.md`).
`l2_squared` stays on NEON: in a scratch spike that subtracts in streaming
mode before each `fmla`, SME2 took 1.5-3.2x NEON's time below 64 KiB,
matched it from 256 KiB to 1 MiB (0.96-1.07x as fast) and gained 1.18-1.24x
only from 4 MiB.

## P3 — Trigger-based, do not start early

- **Reduce repeated kernels within a tier** ([debt item 2](TECH_DEBT.md#2-handwritten-assembly-across-isa-tiers)).
  BF16 binary arithmetic is complete. When another family needs the same
  edit across several operations, compare the bodies first. FP16 is a
  candidate. Keep `fp16_div_avx512fp16` separate because its algorithm differs.
  Locate the definitions with
  `git grep -nE 'def self\.fp16_(add|sub|mul|div)_' -- src/simd/backends`.

The `.crfrag` pipeline is deliberately *not* listed here. It has no exit path,
and its legibility work (contract headers, `--interfaces`, the parse probe in
`--check`) is done; `TECH_DEBT.md` item 1 records it.

---

## Verification ladder

Run the lowest rung that covers the change; before a push, run every rung your
host can run. Rows marked "only" run only on the host named; CI runs the two
Linux ones, so on other hosts they are covered at push time.

| Rung | Command | Use when |
| --- | --- | --- |
| Fast | `crystal build --no-codegen examples/demo.cr` | Any edit to `src/` |
| Cross-arch | `crystal build --no-codegen --target x86_64-unknown-linux-gnu examples/demo.cr` | Any edit to x86 backends or compiler fragments — an aarch64 host never compiles them |
| Format | `crystal tool format --check src spec examples tools` | Always |
| Asm clobbers | `python3 tools/check_vzeroupper_clobbers.py` | Any x86 inline-asm edit: an asm block that ends in `vzeroupper` must clobber every one of ymm0-ymm15 (zmm0-zmm15 in AVX-512 code), since it zeroes their upper halves; CI's `verify` job runs it |
| Fragments | `node tools/kernel_compiler_fragments.mjs --check` | Any `.crfrag` edit |
| Inventory | `bash tools/verify_spec_inventory.sh` | Adding or removing a spec file |
| Suite | `SIMD_SKIP_COMPILE_PROBES=1 crystal spec --warnings all --error-on-warnings` | Any behavior change; compare against the known-red baseline above |
| Consumer | `bash tools/verify_consumer.sh` | Any `require` path or public API change |
| Docs | Relative-link and anchor check from `.github/workflows/ci.yml` | Any `*.md` edit |
| Full | `bash tools/verify.sh` | Before push or release, on any host |
| Full, x86-64 only | `node tools/verify_checkpoint.mjs`, which also runs the five x86 guard-page runners (`tools/run_{byte_scan,compiler,bit_ops,encoding,numeric}_guards.mjs`, built with `--mcpu x86-64`) and `tools/fuzz_macro_graphs.cr` (its SSE2/AVX2 kernels refuse to compile elsewhere) | Before a release, on an x86-64 host; CI's `checkpoint` job runs it on `ubuntu-latest` |
| Full, AArch64 Linux only | `node tools/run_neon_guards.mjs` and `node tools/run_numeric_guards.mjs --release` | After a NEON or SVE kernel change; CI's `ubuntu-24.04-arm` job runs them, and the `sve` job runs them under QEMU at each SVE vector length |
| SVE, any host with Docker | `tools/sve_spec.sh [SPEC...]` (`SIMD_SVE_VL` picks the vector lengths) | Any SVE kernel or AArch64 dispatch change: builds the specs once and runs them as AArch64 Linux under `qemu-aarch64 -cpu max` at 128 to 2048 bits, every length at once, in an arm64 container; CI's `sve` job runs the whole suite natively at 128 bits and under QEMU at 256, 512 and 2048 |
| x86-64 suite, Apple silicon only | `tools/rosetta_spec.sh` (any command: `tools/rosetta_x86.sh CMD`); `SIMD_ROSETTA_MASKS="none avx2 ssse3 all"` builds once and runs every mask at once | Any x86 backend or compiler-fragment change: runs the SSE2–AVX2 code as x86-64 under Rosetta 2; failures listed in `tools/rosetta_known.txt` are reported as known, and native x86-64 remains the authority |
| Remote | `node tools/remote_check.mjs CHECK...` on another machine | A change to code that needs hardware CI does not reliably get and your host lacks, chiefly AVX-512; paste back the report it prints |

## Definition of done for any change here

- The relevant ladder rungs pass, and the suite shows no *new* failures relative
  to the known-red baseline.
- New behavior has a spec, and new specs are added to `tools/spec-partitions.txt`
  (`verify_spec_inventory.sh` enforces exact coverage).
- `CHANGELOG.md` `[Unreleased]` gains an entry; user-visible contracts also
  update `README.md`, `docs/API.md`, or `docs/OPS.md`.
- Structural changes update `docs/ARCHITECTURE.md`; retired debt updates
  `docs/TECH_DEBT.md` and, if it was queued here, is removed from this file.
