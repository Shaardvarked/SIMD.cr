# Triage Plan

An ordered work queue for `simd`. Unlike [TECH_DEBT.md](TECH_DEBT.md), which
records *why* structural compromises exist and what would retire them, this file
sequences the concrete next actions: what to fix first, what evidence justifies
the priority, and what "done" means for each item.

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

`crystal spec` on an aarch64 macOS host currently reports **907 examples, 3
failures**. All three are reproduced below and all three are P0. Until they are
fixed, "the suite is green" requires a host qualifier, and a genuine regression
can hide behind them.

```sh
SIMD_SKIP_COMPILE_PROBES=1 crystal spec --warnings all --error-on-warnings
```

| Spec | Host | Cause | Item |
| --- | --- | --- | --- |
| `spec/track4_half_float_spec.cr:250` | aarch64 **with** FEAT_BF16 | Native `bfcvtn` path does not flush F32 subnormal inputs | P0-1 |
| `spec/dispatch_spec.cr:163` | aarch64 | `crystal docs` with no source args pulls in x86-only files | P0-2 |
| `spec/r10_kernel_family_spec.cr:40` | aarch64 | Asserts `Backend::NEON` is unsupported, true only on x86 | P0-3 |

---

## P0 — Restore trustworthy signal

### P0-1. BF16 `from_f32` diverges from the FTZ contract on FEAT_BF16 hardware

**Severity: correctness.** Same public API, different bits, depending on CPU.

Evidence — the failure disappears when the BF16 extension is masked off, which
isolates it to the native kernel:

```sh
crystal spec spec/track4_half_float_spec.cr:250                            # FAILS
SIMD_DISABLE_FEATURES=arm_bf16 crystal spec spec/track4_half_float_spec.cr:250   # passes
SIMD_DISABLE_FEATURES=bf16     crystal spec spec/track4_half_float_spec.cr:250   # passes
```

Failing input: `0x007F_FFFF`, the largest F32 subnormal (~1.175e-38). The
documented contract (and the scalar, emulated-AVX2, and `vcvtneps2bf16` paths)
flush subnormal F32 inputs to signed zero, yielding BF16 `0x0000`. The native
path instead converts it normally; ~1.175e-38 sits at BF16's smallest normal,
so it rounds to `0x0080`.

Root cause: `bf16_from_f32_bf16` in
`src/simd/backends/arm/neon/half_float.cr` (`@[TargetFeature("+bf16")]`, the
`bfcvtn v2.4h` / `bfcvtn2 v2.8h` loop) issues the conversion bare. Arm's
`BFCVT`/`BFCVTN` flush subnormal inputs only when `FPCR.FZ` is set, and the
default is `FZ = 0`. Intel's `vcvtneps2bf16` flushes unconditionally. The
kernel inherits the Arm default and therefore the wrong contract.

**Fix.** Pre-flush subnormal F32 inputs inside the kernel, preserving sign —
do **not** touch `FPCR` (process-global, thread-unsafe). Per 4-lane vector,
roughly: extract the exponent field (`and` with `0x7F80_0000`), test for zero
(`cmeq`), select a sign-only word where the test matched (`and` with
`0x8000_0000` then `bsl`), and feed the result to `bfcvtn`. Budget ~4 extra
instructions per vector and re-measure; if the cost is material, keep a second
non-flushing entry point for callers that opt into raw hardware semantics, but
the default must match the scalar oracle.

**Scope check before closing.** Audit every other `+bf16` kernel in that file
(`add`, `sub`, `mul`, `div`, `fma`, `dot`) and the `+fp16` path for the same
subnormal-input assumption, and add cases to `spec/track4_half_float_spec.cr`
that run under both `bf16` and `arm_bf16` masks so the divergence cannot return
silently.

**Why CI missed it (hypothesis to confirm).** GitHub's `macos-15` runners are
Apple M1, which does not implement FEAT_BF16, so the unmasked ARM job never
takes the native path and the masked jobs pass by construction. Any BF16-capable
machine — Apple M3 and later, Graviton3, Neoverse V1/V2 — hits it. Confirm the
runner CPU before relying on this explanation, and consider adding a
BF16-capable ARM runner or a self-hosted job.

**Done when:** the spec passes with and without `bf16`/`arm_bf16` masks on
FEAT_BF16 hardware, and the BF16 arithmetic ops have explicit subnormal cases.

### P0-2. `dispatch_spec` docs probe cannot build on aarch64

Evidence:

```sh
crystal spec spec/dispatch_spec.cr:163
```

`spec/dispatch_spec.cr:167` runs `crystal docs --format=json` with `chdir:` set
to the repo root and **no source arguments**, so Crystal pulls in
`src/simd/backends/x86/generated_composition.cr`, which fails to compile off
x86-64 (`SIMD kernel: SSE2/AVX2 generated kernels require x86-64`). The
assertion that fails is `status.success?`, not the leak check itself.

**Fix.** Pass explicit sources, matching what CI already does in
`.github/workflows/ci.yml`: `crystal docs --format=json src/simd.cr
src/simd/compiler.cr`. That keeps the internal-API-leak assertions intact and
makes the probe architecture-independent. Do not gate the whole example behind
`flag?(:x86_64)` — the leak check is valuable on every host.

**Done when:** the example passes on aarch64 and x86-64, and still fails if an
internal constant leaks into `crystal docs`.

### P0-3. `r10` family spec asserts an x86-only backend contract

Evidence:

```sh
crystal spec spec/r10_kernel_family_spec.cr:40
```

`spec/r10_kernel_family_spec.cr:57` expects `ArgumentError` matching
`/unsupported/` when calling a generated family with `backend:
SIMD::Backend::NEON`. On aarch64 NEON *is* supported and the family emits a NEON
kernel, so nothing raises. The expectation is only true where NEON is absent.

**Fix.** Make the expectation conditional on the tier actually being
unsupported: assert the raise when `SIMD::CPU.supported?(SIMD::Backend::NEON)`
is false, and otherwise assert the call succeeds and matches the scalar oracle.
Prefer that over an `flag?(:x86_64)` guard so the example still exercises
something on ARM.

**Done when:** the example passes on both architectures and still catches a
family that accepts an unsupported tier.

### P0-4. Decide the compile-probe policy in `tools/verify.sh`

`tools/verify.sh` runs the full suite twice (debug and release) without
`SIMD_SKIP_COMPILE_PROBES=1`, while the masked jobs in `.github/workflows/ci.yml`
do set it. Compile probes spawn nested `crystal build` processes and assert on
x86-specific diagnostics, so they are slow and host-sensitive.

**Fix.** Pick one policy and write it down in `docs/OPS.md` or the verification
section of the README: either `verify.sh` exports `SIMD_SKIP_COMPILE_PROBES=1`
and a dedicated CI job runs the probes on x86-64 only, or the probes become
architecture-aware (see P0-3 for the pattern). The current split means local
`verify.sh` and CI verify different things.

**Done when:** `bash tools/verify.sh` on a clean aarch64 checkout exits 0, and
the probe coverage still runs somewhere in CI.

---

## P1 — Make the tier interface honest

### P1-1. Per-call AVX-512 for ready-made operations

Today `Backend::AVX512` on a ready-made op resolves to the AVX2 *family* and
runs the AVX2 kernel, because all 103 `@[TargetFeature("+avx512...")]` methods
are gated inside each dispatcher's `when .auto?` branch. Accepted, validated,
silently downgraded — the wart documented in [TECH_DEBT.md](TECH_DEBT.md) item 3.

Work is concentrated, so do it highest-density first, one domain per PR:

| Domain file | AVX-512 methods | Domain file | AVX-512 methods |
| --- | ---: | --- | ---: |
| `backends/x86/math.cr` | 20 | `backends/x86/complex.cr` | 6 |
| `backends/x86/norm.cr` | 18 | `backends/x86/quant.cr` | 6 |
| `backends/x86/half_float.cr` | 18 | `backends/x86/clmul.cr` | 3 |
| `backends/x86/distances.cr` | 10 | `backends/x86/base64.cr` | 2 |
| `backends/x86/linalg.cr` | 10 | `backends/x86/json.cr` | 1 |
| `backends/x86/compress.cr` | 8 | `backends/x86/utf8.cr` | 1 |

The first five domains cover 76 of 103 methods.

**Per-domain fix.** Add a `when .avx512?` branch (or promote the existing
`CPU.avx512?` check into the `.avx2?` branch guarded by
`backend.auto? || backend.avx512?`) in the domain's dispatch entrypoint, then
add: a parity assertion against the scalar oracle at the new tier, and a
guard-page case in the matching `tools/*_guard_pages.cr` so the AVX-512 tail
handling is checked for over-read. Update `docs/API.md`'s backend column for the
op and remove the domain from this table as it lands.

**Constraint.** Preserve the cache-bound policy: where `Auto` restricts AVX-512
to L1-resident sizes, an explicit `AVX512` request should bypass the *size*
threshold (that is what explicit means) but must not bypass CPU/OS feature
validation.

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
| Validation order differs by dispatch style | `define_numeric_operation` in `src/simd/ops/numeric.cr` resolves before validating; `abs_wrapping` validates first | One shared validate-then-resolve helper; pin precedence with a spec for each style |
| `bytesize_u64(slice : Slice)` infers element size by pointer arithmetic | `src/simd/runtime/validation.cr:13` | Pass `sizeof(T)` explicitly, or delete the overload if unreachable |
| `supported_backends` omits the exact tiers while `supported?` accepts them | `src/simd/core.cr` | Document the asymmetry, or add `SIMD.supported_tiers` |
| Version string lives in four places, only two are checked | `shard.yml`, `src/simd/core.cr`, `README.md`, `docs/API.md`; `spec/version_spec.cr` cross-checks only `shard.yml` | Extend the version spec to assert the README and API.md strings, so a release cannot ship stale docs |
| `docs/BENCHMARKS.md` has no x86-64 numbers | Only an Apple M5 Pro environment header is recorded | Collect SSE2/AVX2/AVX-512 rows on real x86 hardware with the same header; P1-1 makes the AVX-512-vs-AVX2 comparison possible per call |
| Owner roles are placeholders | `docs/TECH_DEBT.md` owner column | Add `.github/CODEOWNERS` with real handles and replace the role names |

## P2-A — Make the `.crfrag` pipeline legible

The concatenation itself is forced by Crystal macro semantics and is not up for
redesign — see [TECH_DEBT.md](TECH_DEBT.md) item 1 for why no alternative exists.
What *is* actionable is that 21 of the 37 fragments do not declare their
interface, so the pipeline can only be understood by reading all of it.

### P2-A1. Declare every fragment's read/emit contract

**Evidence.** Only 16 of the 37 fragments begin with a comment:

```sh
for f in src/simd/compiler/*/*.crfrag; do head -1 "$f" | grep -q '^[[:space:]]*#' || echo "$f"; done
```

`15_desugar.crfrag` is the model: it names what it reads (`block_stmts`,
`desugar_mode`, `signed_kind`, `fuse_fma`) and what it emits (`ir_stmts`).

**Fix.** Give each fragment a header of that shape — one line of purpose, then
`reads:` and `emits:` lists of the macro-local variables it consumes and
produces. Extend `tools/kernel_compiler_fragments.mjs --check` to require the
header. Do one compiler at a time (family: 4 fragments, float: 9, integer: 26);
writing an accurate contract means reading the fragment, so this cannot be
batched blindly.

**Done when:** `--check` fails on a headerless fragment, and each `emits:` list
matches what the fragment actually assigns.

### P2-A2. Derive the contracts and fail on drift

**Fix.** Add `--interfaces` to the same tool: scan each fragment's `{% ... %}`
tags for assignments (`{% x = ... %}`, `{% x << ... %}`) versus reads, and print
a producer/consumer table per compiler. Then have `--check` fail when a fragment
reads a macro-local name that no earlier fragment emits and the stub does not
declare. That is precisely the bug class concatenation hides today: a mis-spelled
variable surfaces as a baffling expansion error hundreds of lines from its cause.

**Caveat.** The scan is regex-based over macro tags, so expect false positives
around string interpolation and `{% for %}` loop variables. Ship it as a warning
first and promote it to an error once the noise is characterized.

**Done when:** `--interfaces` prints a table for all three compilers, and a
deliberately mis-spelled variable names both the reading and the producing
fragment.

### P2-A3. Editor and CI ergonomics

**Fix.** Commit an editor association so `.crfrag` gets Crystal highlighting
(`files.associations: {"*.crfrag": "crystal"}`), and publish `--join` output as
a CI artifact so an expanded-line-number error can be grepped without a local
checkout. A few lines each, no behavior change.

**Done when:** a CI run publishes the three joined files, and a fragment opened
in a fresh clone is highlighted.

### P2-A4. Spike: per-fragment parse probe

**Idea, not yet a plan.** `--check` already computes nesting depth per fragment
with a string/comment-aware scan, so it knows how many `{% end %}` a fragment
leaves open. Synthesizing a wrapper — openers for the depth it starts at, closers
for what it leaves open — and running `crystal tool format` over it could catch a
syntax error in one fragment instead of at the end of a 4,500-line expansion.

**Risk.** Fragments reference loop variables bound by earlier fragments
(`_dstmt`, `_df`), so a standalone parse may produce undefined-name noise rather
than syntax errors, and the formatter may not parse macro bodies as strictly as
this hopes. Time-box the spike; if it is noisy, drop it and record the negative
result in `TECH_DEBT.md` item 1 so nobody retries it blind.

**Done when:** either the probe runs clean across all 37 fragments and is wired
into `--check`, or the spike's negative result is written down.

## P3 — Trigger-based, do not start early

- **Generate per-tier kernels from one op spec** instead of hand-writing each
  (`TECH_DEBT.md` item 2). Trigger: adding AVX10 or SVE2, or a second LLVM
  encoding regression.

The `.crfrag` pipeline is deliberately *not* listed here. It has no exit path —
only the legibility work in P2-A.

---

## Verification ladder

Run the lowest rung that covers the change; run the full ladder before a push.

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
| Full | `bash tools/verify.sh`, `node tools/verify_checkpoint.mjs`, guard-page runners, `tools/fuzz_macro_graphs.cr` | Before push or release |

## Definition of done for any change here

- The relevant ladder rungs pass, and the suite shows no *new* failures relative
  to the known-red baseline.
- New behavior has a spec, and new specs are added to `tools/spec-partitions.txt`
  (`verify_spec_inventory.sh` enforces exact coverage).
- `CHANGELOG.md` `[Unreleased]` gains an entry; user-visible contracts also
  update `README.md`, `docs/API.md`, or `docs/OPS.md`.
- Structural changes update `docs/ARCHITECTURE.md`; retired debt updates
  `docs/TECH_DEBT.md` and, if it was queued here, is removed from this file.
