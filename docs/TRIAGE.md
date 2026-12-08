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

### P1-1. Per-call AVX-512 for ready-made operations

Today `Backend::AVX512` on a ready-made op resolves to the AVX2 *family* and
runs the AVX2 kernel, because 64 of the 103 `@[TargetFeature("+avx512...")]`
methods are gated inside each dispatcher's `when .auto?` branch. Accepted,
validated, silently downgraded — the wart documented in
[TECH_DEBT.md](TECH_DEBT.md) item 3. UTF-8 validation (the Phase B pilot) and
all of `SIMD::Math`, RMSNorm and LayerNorm included, no longer do: their
explicit backends run their own tier's kernels.

Work is concentrated, so do it highest-density first, one domain per PR:

| Domain file | AVX-512 methods | Domain file | AVX-512 methods |
| --- | ---: | --- | ---: |
| `backends/x86/avx512/half_float.cr` | 18 | `backends/x86/avx512/quant.cr` | 6 |
| `backends/x86/avx512/distances.cr` | 10 | `backends/x86/avx512/clmul.cr` | 3 |
| `backends/x86/avx512/linalg.cr` | 10 | `backends/x86/avx512/base64.cr` | 2 |
| `backends/x86/avx512/compress.cr` | 8 | `backends/x86/avx512/json.cr` | 1 |
| `backends/x86/avx512/complex.cr` | 6 | | |

The first five domains cover 52 of the remaining 64 methods.

**Per-domain fix.** [PLAN.md](PLAN.md)'s Phase B procedure: every explicit
backend runs the best kernel at or below its tier, at every length (D4),
checked by `spec/explicit_tier_spec.cr` and the domain's specs and guard
runners at every explicit backend. Update `docs/API.md`'s backend column for
the op and remove the domain from this table as it lands.

**Constraint.** An explicit request skips `Auto`'s length conditions, which
exist for speed, but never CPU/OS feature validation. In the ready-made
domains those conditions are minimum lengths only: no domain caps AVX-512 at
L1-resident sizes, as this entry once said. Upper bounds exist only in
`compile_family` policies (PLAN.md, "Size policies").

**Hardware.** GitHub's `ubuntu-latest` runners vary per job. In run 47733417558
both `verify` jobs landed on AVX-512 machines (one with AVX512FP16, one
without) and the `checkpoint` job on one with AVX2 only; every job prints
`SIMD::CPU.features` first. CI's hardware therefore executes these kernels
only by chance; its `avx512` job runs them on every push, under Intel SDE
when the runner lacks them.
For a run on real hardware, use `node tools/remote_check.mjs avx512` on a
known AVX-512 machine.

**Done when:** `backend: SIMD::Backend::AVX512` runs an AVX-512 kernel for every
op in the domain, verified by disassembly or by a tier-reporting hook (P1-2).

### P1-2. Make the selected tier observable

Nothing currently answers "which kernel did that call run?" — the ready-made
path has no equivalent of the compiler's `trace:`. Without it, P1-1 can only be
verified by disassembly, and users cannot confirm a regression is a tier change.

**Fix.** Ship it alongside P1-1 rather than separately: where a domain gains a
`when .avx512?` branch, add an opt-in report of the chosen tier behind an env
token (e.g. `SIMD_TRACE_DISPATCH=1`) that writes one line to `STDERR`. A central
helper in `SIMD::CPU` cannot see the per-op AVX-512 gates, so this is inherently
per-site work — which is why it belongs in the same PRs.

**Done when:** each converted domain prints its selected tier under the env
token, and the README documents it next to `SIMD_DISABLE_FEATURES`.

---

## P2 — Consistency and release hygiene

| Item | Evidence / location | Fix |
| --- | --- | --- |
| `docs/BENCHMARKS.md` has no x86-64 numbers | Only an Apple M5 Pro environment header is recorded | Collect SSE2/AVX2/AVX-512 rows on real x86 hardware with the same header; P1-1 makes the AVX-512-vs-AVX2 comparison possible per call |

## P2-A — Remaining `.crfrag` ergonomics

The concatenation itself is forced by Crystal macro semantics and is not up for
redesign — see [TECH_DEBT.md](TECH_DEBT.md) item 1 for why no alternative exists.

Contract headers and their automatic derivation have landed: all 37 fragments
declare `# reads:` / `# emits:`, `--interfaces` prints the derived contract, and
`--check` fails on a missing header, an omitted name, or a read that resolves to
nothing. See
[ARCHITECTURE.md](ARCHITECTURE.md#fragment-contracts-what-each-phase-reads-and-emits)
for the derivation rules. The editor association and the `--join` CI artifact
have landed too; what remains is the parse-probe spike below.

### P2-A2. Spike: per-fragment parse probe

**Idea, not yet a plan.** The `--interfaces` scanner already carries the
`{% for %}` / `{% if %}` block stack across fragment boundaries, so it knows both
how many `{% end %}` a fragment leaves open and which loop variables are still
bound when it ends — currently three of them: `ir` (opened by `30_parse_ops`),
`node` (`60_lower_setup`) and `mode` (float `40_registers`).
Synthesizing a wrapper — openers binding exactly those names for the depth a
fragment starts at, closers for what it leaves open — and running
`crystal tool format` over it could catch a syntax error in one fragment instead
of at the end of a 4,500-line expansion.

**Risk.** A synthesized opener binds a name with no real collection behind it, so
the formatter may accept text that would not expand, and it is not yet clear that
`crystal tool format` parses macro bodies strictly enough to be worth wiring in.
Time-box the spike; if it is noisy, drop it and record the negative result in
`TECH_DEBT.md` item 1 so nobody retries it blind.

**Done when:** either the probe runs clean across all 37 fragments and is wired
into `--check`, or the spike's negative result is written down.

## P2-B — AArch64 extensions the hardware has but the library does not use

### P2-B2. Spike: SME/SME2 for matrix-shaped operations

**Idea, not yet a plan.** Measured on the Apple M5 Pro: FEAT_SME, SME2 and
SME2p1 with a 512-bit streaming vector length, and no FEAT_SME_FA64, so NEON is
illegal inside streaming mode and a kernel is pure streaming SVE + SME between
`smstart`/`smstop`. SME2 needs LLVM 16 or later: the official macOS Crystal
tarball bundles LLVM 15.0.7, which assembles SME but rejects `+sme2`, while
Homebrew's Crystal on LLVM 23.1.4 assembled and ran an SME2 multi-vector
`fmla` (the official Windows builds use LLVM 23.1.1). The shard is unreleased,
so develop on a current LLVM; if LLVM 15 is still a target at the first
release, gate SME2 code on `compare_versions(Crystal::LLVM_VERSION, "16.0.0") >= 0`.

Candidates are matrix-shaped only: `LinAlg.gemm_f32`/`gemm_f64` (`fmopa`; the
M5 Pro has SME_F64F64) and `Quant.gemv_u8_i8_i32` (8-bit outer products).

**Risk.** No GitHub-hosted ARM runner has SME, so the kernels would be
verified only on local hardware; `smstart`/`smstop` add a fixed cost per call;
float results differ from the NEON kernels within tolerance because the
accumulation order differs. A new tier also needs P1-2's tier reporting to
show which path ran.

**Done when:** one `fmopa` f32 `gemm` kernel has been measured against the NEON
`gemm` at a few sizes and the decision, positive or negative, is recorded in
`docs/BENCHMARKS.md` and `docs/TECH_DEBT.md`.

### P2-B3. AArch64 feature detection on Windows

`SIMD::CPU` detects DotProd, I8MM, PMULL, FP16 and BF16 only on Linux (HWCAP)
and macOS (sysctl); other AArch64 OSes keep baseline NEON. Crystal ships
official Windows ARM64 builds, so there the shard runs NEON-only kernels: no
PMULL CRC32C, no native BF16, no `sdot`/`usdot` quant. Reproduction:
`grep -n 'Windows / BSD' src/simd/runtime/cpu.cr`.

**Fix.** Query `IsProcessorFeaturePresent` (e.g.
`PF_ARM_V82_DP_INSTRUCTIONS_AVAILABLE` for DotProd); a feature Windows exposes
no flag for stays off. Add a Windows ARM64 runner to CI.

**Done when:** a Windows ARM64 CI job runs the suite and records the detected
features, as the Linux and macOS ARM64 jobs do.

### P2-B4. `dot_u8_i8` and `gemv_u8_i8_i32` on chips without I8MM

Without I8MM (Apple M1, which is also GitHub's `macos-15` runner) both ops keep
the widening NEON kernel, and on the M5 Pro that kernel is slower than the
`Scalar` backend's compiled loop at large sizes: `dot_u8_i8` at 1 Mi took
97,410 ns on explicit `NEON` against 62,860 ns on `Scalar`. Reproduction:
`SIMD_DISABLE_FEATURES=i8mm crystal run --release examples/benchmark.cr` and
compare the `Auto` and `Scalar` rows.

**Fix.** On DotProd-only chips use `sdot` with a bias: flip each `UInt8` lane's
top bit (`x ^ 0x80` is `x - 128` as `Int8`), then add `128 * sum(b)` back, so
the result stays the exact wrapping `Int32` sum. Re-measure the widening kernel
against `Scalar` afterwards and drop it where the compiled loop wins.

**Done when:** with `i8mm` masked, `Auto` is at least as fast as `Scalar` at
every benchmarked size, and parity specs pass with each feature masked.

## P3 — Trigger-based, do not start early

- **Generate per-tier kernels from one op spec** instead of hand-writing each
  (`TECH_DEBT.md` item 2). Trigger: adding AVX10 or SVE2, or a second LLVM
  encoding regression.

The `.crfrag` pipeline is deliberately *not* listed here. It has no exit path —
only the legibility work in P2-A.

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
| Fragments | `node tools/kernel_compiler_fragments.mjs --check` | Any `.crfrag` edit |
| Inventory | `bash tools/verify_spec_inventory.sh` | Adding or removing a spec file |
| Suite | `SIMD_SKIP_COMPILE_PROBES=1 crystal spec --warnings all --error-on-warnings` | Any behavior change; compare against the known-red baseline above |
| Consumer | `bash tools/verify_consumer.sh` | Any `require` path or public API change |
| Docs | Relative-link and anchor check from `.github/workflows/ci.yml` | Any `*.md` edit |
| Full | `bash tools/verify.sh` | Before push or release, on any host |
| Full, x86-64 only | `node tools/verify_checkpoint.mjs`, which also runs the five x86 guard-page runners (`tools/run_{p04b,r44_r72,track2,track3,track4}_guards.mjs`, built with `--mcpu x86-64`) and `tools/fuzz_macro_graphs.cr` (its SSE2/AVX2 kernels refuse to compile elsewhere) | Before a release, on an x86-64 host; CI's `checkpoint` job runs it on `ubuntu-latest` |
| Full, AArch64 Linux only | `node tools/run_r15_native_guards.mjs` and `node tools/run_track4_guards.mjs --release` | After a NEON or SVE kernel change; CI's `ubuntu-24.04-arm` job runs them, and the `sve` job runs them under QEMU at each SVE vector length |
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
