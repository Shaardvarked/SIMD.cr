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

The suite is green on aarch64 in both the masked and unmasked runs.

---

## P0 — Restore trustworthy signal

No P0 items are open.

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
| `bytesize_u64(slice : Slice)` infers element size by pointer arithmetic | `src/simd/runtime/validation.cr:13` | Pass `sizeof(T)` explicitly, or delete the overload if unreachable |
| `supported_backends` omits the exact tiers while `supported?` accepts them | `src/simd/core.cr` | Document the asymmetry, or add `SIMD.supported_tiers` |
| Version string lives in four places, only two are checked | `shard.yml`, `src/simd/core.cr`, `README.md`, `docs/API.md`; `spec/version_spec.cr` cross-checks only `shard.yml` | Extend the version spec to assert the README and API.md strings, so a release cannot ship stale docs |
| `docs/BENCHMARKS.md` has no x86-64 numbers | Only an Apple M5 Pro environment header is recorded | Collect SSE2/AVX2/AVX-512 rows on real x86 hardware with the same header; P1-1 makes the AVX-512-vs-AVX2 comparison possible per call |
| Owner roles are placeholders | `docs/TECH_DEBT.md` owner column | Add `.github/CODEOWNERS` with real handles and replace the role names |

## P2-A — Remaining `.crfrag` ergonomics

The concatenation itself is forced by Crystal macro semantics and is not up for
redesign — see [TECH_DEBT.md](TECH_DEBT.md) item 1 for why no alternative exists.

Contract headers and their automatic derivation have landed: all 37 fragments
declare `# reads:` / `# emits:`, `--interfaces` prints the derived contract, and
`--check` fails on a missing header, an omitted name, or a read that resolves to
nothing. See
[ARCHITECTURE.md](ARCHITECTURE.md#fragment-contracts-what-each-phase-reads-and-emits)
for the derivation rules. What remains is navigation and editor ergonomics.

### P2-A1. Editor and CI ergonomics

**Fix.** Commit an editor association so `.crfrag` gets Crystal highlighting
(`files.associations: {"*.crfrag": "crystal"}`), and publish `--join` output as
a CI artifact so an expanded-line-number error can be grepped without a local
checkout. A few lines each, no behavior change.

**Done when:** a CI run publishes the three joined files, and a fragment opened
in a fresh clone is highlighted.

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
