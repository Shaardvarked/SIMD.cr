# Current Execution Plan: x86 tier layout and per-call AVX-512

> **Status: draft for audit. No step has started.** Written on 2026-12-07
> against `main` at `fd28cc3`, then revised the same day with the owner's
> answers: the shard has no users (Q4), there is no dedicated x86 machine and
> the Gemini sandbox is the AVX-512 host (Q6), and CI time is to be cut, not
> accepted (Q10; three CI PRs are in flight, see
> [Hardware available](#hardware-available)). Every fact under [Current state](#current-state)
> was checked against that tree and carries the command that reproduces it.
> Decisions under [Proposed decisions](#proposed-decisions) are proposals: each
> names the alternatives considered and why it was not chosen. An auditor should
> start at [How to audit this plan](#how-to-audit-this-plan).

The executable plan for the next block. [TRIAGE.md](TRIAGE.md) is the queue it
is drawn from; [TECH_DEBT.md](TECH_DEBT.md) records why the structures it
touches exist. When the block lands, rewrite this file for the next one and
record outcomes in `CHANGELOG.md`, not here.

## How to audit this plan

The author is the agent that will carry it out, so the most valuable audit
attacks what that agent could not see from inside the repo. In priority order:

1. **Challenge the decisions.** For each of D1–D11, check that the rejected
   alternatives are rejected for the stated reason, and look for an alternative
   not listed. D1 (whether to split the files at all), D4 (what an explicit
   `AVX512` request means), and D6 (how the move is proven pure) carry the most
   risk.
2. **Re-derive the facts.** Run the commands under
   [Current state](#current-state) and report any number that differs.
3. **Look for missing work.** Anything the [Definition of done](TRIAGE.md#definition-of-done-for-any-change-here)
   requires that no step produces; any doc, tool, spec or CI file that names a
   path the plan moves; any consumer-visible behaviour change not in
   [Bookkeeping](#bookkeeping).
4. **Check the order.** [Sequence](#sequence) claims Phase A and Phase B are
   independent. Look for a dependency that breaks that claim.
5. **Answer the open questions** in [Questions for the auditor](#questions-for-the-auditor).

Report findings as: the section, what is wrong or missing, the evidence, and
the change you propose.

## Scope

In scope:

- **Phase A — x86 tier layout.** Split the 12 Track 2–4 x86 domain backend
  files by tier into `backends/x86/{sse2,avx2,avx512}/<domain>.cr`, as pure
  moves, one domain per PR, each proven by an LLVM IR identity gate.
- **Phase B — TRIAGE P1-1 and P1-2, generalised.** Give every explicit x86
  backend one meaning, the x86-64 level it names (D4): `AVX512` then runs the
  AVX-512 kernels (P1-1), `SSE2` stops promoting to SSSE3/SSE4.1 kernels, and
  `AVX2` uses the same v3 extensions in every domain. Make the selected kernel
  observable through an opt-in trace (P1-2) and enforce the rule with a spec
  (D5). One domain per PR, after the harness work that lets those PRs be
  verified; Track 1's two promoting dispatchers get their own PR.

Out of scope for this block, planned under [Later blocks](#later-blocks):

- TRIAGE P2 x86-64 benchmark rows, P2-B4 (biased `sdot`), P2-B3 (Windows ARM64
  detection), P2-B2 (SME spike), P2-A2 (fragment parse probe).

Out of scope, not planned:

- **AVX-512 for Track 1** (`SIMD.add`, `find_byte`, packed masks). No TRIAGE
  item asks for it and nothing measures a need.
- **The `compile_family` compiler.** It already pins exact tiers.
- **AArch64 backend layout.** `arm/neon/<domain>.cr` is already tier-first.

## Why this block, and why in this order

**P1-1 is the oldest open correctness wart in the queue.** `backend: AVX512`
is accepted, validated, and then runs the AVX2 kernel in every ready-made
domain (TECH_DEBT item 3). A caller who asks for AVX-512 to A/B it against AVX2
gets two AVX2 runs and no error. TRIAGE ranks it P1 because it is a lie in the
public interface, not because it is slow.

**P1-2 is what makes P1-1 verifiable.** Without a way to see which kernel ran,
"the AVX-512 kernel ran" can only be shown by disassembly or by timing, and the
author's host cannot execute x86 code at all (see
[Hardware available](#hardware-available)). TRIAGE already says to ship P1-2
inside the P1-1 PRs; this plan adds a small central piece first so each domain
PR only adds call sites.

**Phase A is hygiene that pays off later, not a prerequisite for Phase B.**
The owner asked whether the AVX-512 code could live in its own folders. It can,
cleanly (see D1). An earlier answer to the owner said the split makes P1-1
easier to review; that was only partly right. P1-1 edits the *dispatch* files
(`src/simd/<domain>.cr`), and the split moves the *kernel* files
(`src/simd/backends/x86/<domain>.cr`), so the split does not shorten P1-1's
diffs. What it does buy: AVX-512 coverage becomes visible as files
(`ls backends/x86/avx512/`), a reviewer of an AVX-512 kernel change sees only
AVX-512 code, the 4,283-line `math.cr` shrinks to four files, and the x86 tree
matches the AArch64 tree's `arm/neon/<domain>.cr` shape.

**The two phases can run side by side.** Phase A is verifiable on any host
(the IR gate cross-compiles), while Phase B needs AVX-512 hardware for every
domain, which means a remote run. Interleaving lets Phase A proceed while a
remote run is pending. They touch disjoint files except docs.

## Precedence

1. Facts under [Current state](#current-state) are checked against `fd28cc3`.
   If the tree differs when work starts, re-run the commands and update this
   file before editing code.
2. Where TRIAGE.md proposes a different fix for P1-1 or P1-2, follow this plan
   and correct TRIAGE in the same PR (this plan corrects one TRIAGE claim; see
   [No AVX-512 size cap exists](#no-avx-512-size-cap-exists-in-ready-made-domains)).
3. Code blocks in this file are **proposals**, not yet applied or run, unless
   the text says they were run. Each PR must make its own code compile and pass
   before it lands.
4. Locate every edit by quoted text; line numbers are hints.

## Current state

### Backend model

`SIMD::Backend` has seven values: `Auto`, `Scalar`, `SSE2`, `AVX2`, `NEON`, and
the exact-tier requests `SSE41` and `AVX512`. `Backend#family` maps `SSE41` to
`SSE2` and `AVX512` to `AVX2`; every other value maps to itself
(`src/simd/core.cr`).

`SIMD::CPU.supported?(AVX512)` is `CPU.avx512?`, which is
`FEATURES.avx512? && FEATURES.avx2?`, where the `AVX512` feature means
F + BW + DQ + VL with OS state enabled (`src/simd/runtime/cpu.cr`,
`def self.avx512?`). It does **not** imply VNNI, VBMI, VBMI2, VPOPCNTDQ, BF16,
FP16, VPCLMULQDQ or GFNI; each has its own predicate
(`avx512_vnni?`, `avx512_vbmi?`, `avx512_vbmi2?`, `avx512_popcnt?`,
`avx512_bf16?`, `avx512_fp16?`, `vpclmulqdq_avx512?`, `gfni_avx512?`).

`SIMD::CPU.validate!(backend)` raises `ArgumentError` unless `supported?`.
`SIMD.supported_backends` lists only `[Scalar, SSE2, AVX2, NEON]` that the CPU
supports, never `SSE41` or `AVX512`; `spec/tier_selection_spec.cr` pins that.

```sh
sed -n 1,30p src/simd/core.cr
grep -n 'def self.avx512?' -A3 src/simd/runtime/cpu.cr
grep -n 'def self.supported?' -A12 src/simd/runtime/cpu.cr
```

### How the 12 domains dispatch

Each domain's public entry points live in `src/simd/<domain>.cr` and dispatch
with `case backend.family`. Every AVX-512 kernel call sits inside the
`when .auto?` branch; the `when .avx2?` branch never checks for AVX-512. An
explicit `AVX512` request reaches `when .avx2?` through `family` and runs the
AVX2 kernel. Representative site, `define_unary_public` in `src/simd/math.cr`:

```crystal
case backend.family
when .auto?
  {% if flag?(:x86_64) %}
    if SIMD::CPU.avx512? && len >= 16
      done = {{name.id}}_f32_avx512(d, s, len)
    elsif SIMD::CPU.fma? && len >= 8
      done = {{name.id}}_f32_avx2_fma(d, s, len)
    # ... AVX2, SSE4.1, SSE2
  {% end %}
when .avx2?
  {% if flag?(:x86_64) %}
    done = SIMD::CPU.fma? ? {{name.id}}_f32_avx2_fma(d, s, len) : {{name.id}}_f32_avx2(d, s, len)
  {% end %}
```

AVX-512 gates per domain, with the predicates they use (86 gates, 103
`@[TargetFeature("+avx512…")]` methods):

| Domain | Dispatch file | `case backend` sites | AVX-512 gates and predicates | AVX-512 methods |
| --- | --- | ---: | --- | ---: |
| math | `src/simd/math.cr` | 14 | `avx512?` ×14 | 20 |
| norm | `src/simd/norm.cr` | 18 | `avx512?` ×18 | 18 |
| half_float | `src/simd/half_float.cr` | 18 | `avx512_bf16?` ×7, `avx512_fp16?` ×5, `avx512?` ×6 | 18 |
| distances | `src/simd/distances.cr` | 9 | `avx512?` ×9, `avx512_popcnt?` ×2 | 10 |
| linalg | `src/simd/linalg.cr` | 1 (`resolve_tier`) | `avx512?` ×1 (`TIER_AVX512_FMA`) | 10 |
| compress | `src/simd/compress.cr` | 2 | `avx512?` ×5, `avx512_vbmi2?` ×3 | 8 |
| complex | `src/simd/complex.cr` | 6 | `avx512?` ×6 | 6 |
| quant | `src/simd/quant.cr` | 2 (`resolve_dot_tier`, …) | `avx512_vnni?` ×1, `avx512?` ×1 | 6 |
| clmul | `src/simd/clmul.cr` | 6 | `vpclmulqdq_avx512?` ×2, `gfni_avx512?` ×2 | 3 |
| base64 | `src/simd/base64.cr` | 2 | `avx512_vbmi?` ×2 | 2 |
| json | `src/simd/json.cr` | 1 | `avx512?` ×1 | 1 |
| utf8 | `src/simd/utf8.cr` | 1 | `avx512?` ×1 | 1 |

```sh
for f in math norm half_float distances linalg compress complex quant clmul base64 json utf8; do
  printf '%s: ' $f
  grep -ohE 'CPU\.(avx512[a-z_0-9]*|vpclmulqdq_avx512|gfni_avx512)\?' src/simd/$f.cr | sort | uniq -c | tr '\n' ' '
  echo
done
grep -c 'TargetFeature("[^"]*avx512' src/simd/backends/x86/*.cr | grep -v ':0'
```

### No AVX-512 size cap exists in ready-made domains

TRIAGE P1-1's **Constraint** says Auto "restricts AVX-512 to L1-resident sizes"
and that an explicit request must bypass that size threshold. In the 12
ready-made domains no such cap exists: Auto gates AVX-512 on a *minimum* length
only (`len >= 16`, `len >= 8`, or none). The L1-cache bounds live in the kernel
compiler's `20_tier_detect.crfrag` and apply to `compile_family`, which already
pins exact tiers. The constraint is therefore vacuous for P1-1; the PR that
lands the first domain corrects TRIAGE.

```sh
grep -rnE 'avx512[a-z_]*\?[^#]*(<=|< )[^<]' src --include=*.cr | grep -v '<<'   # no output
sed -n 112,118p docs/ARCHITECTURE.md                                           # where the L1 bounds live
```

### Explicit backends are not uniform

For ready-made operations an explicit *family* backend is not an exact tier,
and the domains disagree about how far it promotes:

| Request | Math (`exp_f32`) | Distances (`hamming_bits`) | Quant (`resolve_dot_tier`) |
| --- | --- | --- | --- |
| `SSE2` | SSE4.1 kernel if `CPU.sse41?`, else SSE2 | SSSE3 kernel if `CPU.ssse3?` | `TIER_SSE2` |
| `AVX2` | AVX2+FMA kernel if `CPU.fma?`, else AVX2 | AVX2 (FMA variants elsewhere) | `TIER_AVX2`; never AVX-VNNI |

Counting the explicit branches that run a kernel from a higher x86-64 level
(D4's table) than the backend names, `SSE2` branches reaching SSSE3, SSE4.1,
POPCNT or PCLMULQDQ kernels, and `AVX2` branches reaching FMA, F16C, VNNI,
BMI2, GFNI or VPCLMULQDQ kernels:

| File | `SSE2` promotions | `AVX2` extension choices |
| --- | ---: | ---: |
| `src/simd/math.cr` | 3 | 6 |
| `src/simd/norm.cr` | 0 | 7 |
| `src/simd/half_float.cr` | 0 | 12 |
| `src/simd/distances.cr` | 5 | 7 |
| `src/simd/linalg.cr` | 0 | 1 |
| `src/simd/compress.cr` | 2 | 1 |
| `src/simd/complex.cr` | 0 | 4 |
| `src/simd/quant.cr` | 0 | 0 (never uses AVX-VNNI) |
| `src/simd/clmul.cr` | 8 | 4 |
| `src/simd/base64.cr`, `json.cr`, `utf8.cr` | 2, 1, 1 | 0 |
| `src/simd/ops/numeric.cr`, `ops/byte_search.cr` (Track 1) | 2, 2 | 0, 1 |

Under D4, the `AVX2` choices are legitimate (FMA, F16C, BMI2, AVX-VNNI are v3)
and only Quant's missing AVX-VNNI changes; every `SSE2` promotion moves to
`SSE41`. The counts come from a `grep -A4` heuristic; each Phase B PR
re-derives its domain's sites exactly.

```sh
for f in src/simd/ops/*.cr src/simd/{math,norm,half_float,distances,linalg,compress,complex,quant,clmul,base64,json,utf8}.cr; do
  printf '%s sse2=%s avx2=%s\n' $f \
    $(grep -A4 'when .sse2?' $f | grep -cE 'ssse3\?|sse41\?|popcnt\?|pclmul') \
    $(grep -A4 'when .avx2?' $f | grep -cE 'fma\?|vnni\?|bmi2\?|popcnt\?|f16c\?|gfni|vpclmul')
done
```

`compile_family` is stricter: per `docs/OPS.md` ("Tier Selection & Dispatch
Rules"), explicit family backends "never silently promote to SSE4.1, AVX-512,
VNNI, or DotProd/I8MM". `docs/API.md` (`SIMD.supported_backends` row) says only
that ready-made operations run exact tiers "on their family's kernels". No doc
states the ready-made promotion rule.

```sh
grep -n 'when .sse2?' -A3 src/simd/math.cr | head
grep -n 'when .avx2?' -A3 src/simd/quant.cr
grep -n 'never silently promote' docs/OPS.md
```

### Guard-page coverage of x86 kernels

The guard tools run each kernel against `PROT_NONE` pages at many lengths. They
build their backend list as `[Auto] + SIMD.supported_backends`, so they never
pass `AVX512` or `SSE41`; AVX-512 kernels are reached only through `Auto` on
AVX-512 hardware, and only above Auto's minimum length.

| Domain | x86 guard tool | Notes |
| --- | --- | --- |
| math, half_float (FP16/BF16), distances, complex | `tools/track4_guard_pages.cr` | lengths `0..68` plus 127, 128, 129, 257 |
| compress | `tools/track2_guard_pages.cr` | |
| clmul, base64, json, utf8 | `tools/track3_guard_pages.cr` | |
| quant | **none on x86** | `tools/r15_native_guard_pages.cr` runs only under `flag?(:linux) && flag?(:aarch64)` |
| norm (`layernorm_*`, `rmsnorm_*`) | **none** | |
| linalg (`axpy_*`, `gemv_*`, `gemm_*`) | **none** | |

```sh
grep -n 'backends = \[SIMD::Backend::Auto\]' -A3 tools/track4_guard_pages.cr
grep -n 'flag?' tools/r15_native_guard_pages.cr | head -2
for n in layernorm rmsnorm axpy gemv gemm; do grep -l "$n" tools/*guard_pages.cr; done   # no output
```

### Specs per domain

| Domain | Spec files |
| --- | --- |
| math | `track4_math_spec.cr`, `track4_math_f64_spec.cr` |
| norm | `track4_norm_spec.cr` |
| half_float | `track4_half_float_spec.cr`, `track4_fp16_arith_spec.cr`, `track4_bf16_arith_spec.cr` |
| distances | `track4_distances_spec.cr`, `track4_float_distances_spec.cr` |
| linalg | `track4_linalg_spec.cr` |
| compress | `track2_compress_expand_spec.cr` |
| complex | `track4_complex_spec.cr` |
| quant | `track4_quant_spec.cr` |
| clmul | `track3_clmul_gfni_spec.cr` |
| base64 / json / utf8 | `track3_base64_spec.cr` / `track3_json_spec.cr` / `track3_utf8_spec.cr` |

`node tools/remote_check.mjs avx512` runs every spec whose *text* mentions
AVX-512 (case-insensitive), so a spec that adds a `Backend::AVX512` case is
picked up with no tool change.

### Backend file anatomy

All 12 files open one module each (`SIMD::X86::<Domain>`, except
`SIMD::Math` for math and `SIMD::HalfFloatDetail` for half_float;
`distances.cr` opens its module twice). Almost every top-level item belongs to
exactly one tier family. The template macros that generate several kernels
stay within one family: `define_avx2_kernels(suffix, target_feat, use_fma)`
generates AVX2 with and without FMA, `define_sse_kernels(suffix, use_sse41)`
generates SSE2 and SSE4.1. The genuinely cross-tier items found so far:

| File | Lines | Cross-tier items (stay in the shared file) |
| --- | ---: | --- |
| `math.cr` | 4,283 | 4 top-level `{% %}` blocks (≈10 lines); `SIMD::MathDetail` tables live in `src/simd/math.cr` |
| `half_float.cr` | 2,757 | two tables; the `fp16_*_f16c_128` 128-bit F16C tail helpers (to be confirmed by caller analysis) |
| `distances.cr` | 2,157 | `LUT_POPCNT_4BIT_32`, `MASK_0F_32`, `popcnt64_hw`, `hamming_bits_popcnt` |
| `linalg.cr` | 2,118 | none found |
| `norm.cr` | 1,758 | none found |
| `compress.cr` | 1,535 | 5 constants and 5 macro invocations |
| `complex.cr` | 983 | 8 sign/index tables |
| `quant.cr` | 981 | none found |
| `clmul.cr` | 709 | 7 constants |
| `base64.cr` | 552 | alphabets, decode LUTs, 2 table-building macros |
| `utf8.cr` | 372 | 3 constants |
| `json.cr` | 242 | 1 macro invocation |

This table comes from a throwaway outline script used while drafting, which
classifies items by name and annotation; A0 replaces it with a checked
inventory tool, and A-phase PRs must not rely on this table.

Crystal allows the split: a module reopened in another file sees the first
file's `private` constants, `private` class methods and macros, provided the
defining file is required first. Verified with a two-file program on
Crystal 1.22.2 (a `private` constant, a `private def self.` and a macro defined
in `a.cr`, used from `sub/b.cr`; it compiled with `--warnings all
--error-on-warnings` and printed the expected value).

### The IR identity gate (prototyped)

A move that changes no code should leave the compiled program unchanged. Run
during drafting, on Crystal 1.22.1 / LLVM 23:

1. Two `--release --no-debug --emit llvm-ir` cross-builds
   (`--cross-compile --target x86_64-unknown-linux-gnu --mcpu x86-64`) of a
   small program using `simd/math` and `simd/base64`, from the same tree, were
   byte-identical.
2. The whole spec suite (one file requiring every `tools/spec-partitions.txt`
   entry, 180 MB of IR) was built from an unchanged tree and from a tree with
   base64's two AVX-512 kernels moved into a new
   `backends/x86/avx512/base64.cr` (plus one `require`). The two were
   **identical** once two path-derived differences were normalised; the trees
   sat in different directories, which is what produced them: absolute spec
   file paths in string constants, and the hash in macro temporaries
   (`%__temp_<hash>_1`). Building before and after at the same path, as D6
   prescribes, should remove both; that is untested.
3. Changing one register in one AVX-512 instruction (`vpermb %zmm6, %zmm0,
   %zmm0` to `… %zmm1`) produced a diff at that instruction.

The gate only proves what the build reaches: Crystal compiles only methods
that are called. A0 adds a reachability check (D6).

### Hardware available

| Where | x86 execution | AVX-512 | Notes |
| --- | --- | --- | --- |
| Author's host (Apple Silicon) | none | none | Can cross-compile x86-64 and run the IR gate; can run the AArch64 suite. Rosetta is untested (Q5). |
| CI `ubuntu-latest` | yes | by chance | Some jobs land on AVX-512 machines, others AVX2-only; every job prints `SIMD::CPU.features`. |
| CI `windows-2025`, `macos-15-intel` | yes | no | AVX2. |
| Gemini sandbox via `tools/remote_check.mjs` | yes | yes | The AVX-512 host for this block (the owner has no dedicated x86 machine, Q6). AMD EPYC 9B45 (Zen 5), full AVX-512 incl. VBMI2, VNNI, BF16, VP2INTERSECT; 2 vCPU, 7.8 GiB; Crystal 1.22.3, LLVM 22.1.3. Passed `avx512` and the checkpoint subset at `61c1187`. No AVX512-FP16. |

CI's `checkpoint` job took 58–72 minutes (runs 47734628416, 47742945857,
47751673408); the owner rejected that (Q10). Three PRs restructure it ahead of
this block (run 47766306680, all green: the whole run in 12.4 minutes, its longest job
`checkpoint (release)` at 12.3): the release masks run in parallel and only
the unmasked one repeats the compile probes; `verify.sh` runs its two suites
concurrently; the checkpoint is sharded across three runners; the verify job
stops duplicating checkpoint gates; and superseded runs are cancelled.

## Proposed decisions

### D1. Split the 12 domain files by tier, tier-first

**Proposal.** For each of the 12 domains:

```
src/simd/backends/x86/<domain>.cr          shared: tables, macros and helpers used by more than one tier
src/simd/backends/x86/sse2/<domain>.cr     SSE2, SSSE3, SSE3, SSE4.1 (legacy-encoded) kernels
src/simd/backends/x86/avx2/<domain>.cr     AVX, AVX2, FMA, F16C, AVX-VNNI (VEX-encoded) kernels
src/simd/backends/x86/avx512/<domain>.cr   every kernel whose @[TargetFeature] names an AVX-512 feature
```

Every file reopens the same module as today; no module, method, constant or
macro is renamed. `src/simd/<domain>.cr` requires the shared file first, then
`sse2/`, `avx2/`, `avx512/`. A domain with no kernels in a tier gets no file
for it.

**Why tier-first.** It matches both existing precedents: AArch64's
`arm/neon/<domain>.cr` (folder = tier, file = domain) and Track 1's
`x86/sse2/numeric.cr` / `x86/avx2/numeric.cr`. It makes AVX-512 coverage a
directory listing.

**Alternatives rejected.**

- *Domain-first* (`x86/math/{shared,sse2,avx2,avx512}.cr`): keeps a domain's
  tiers together, which helps an edit that touches one op at every tier, but
  breaks the tier-first convention both other trees use and gives no
  per-tier view.
- *Leave the files whole*, as the CHANGELOG entry for the Track 1 move
  recorded ("they hold several tiers per file"): zero churn, but the cost it
  avoids is small (the IR gate makes the move cheap to prove), and the owner
  asked for the split.
- *Split only AVX-512 out*: half the churn, but leaves SSE and AVX2 mixed in a
  file named for neither.

**Costs accepted.** Fixing one op at every tier now touches three files
instead of one block. `git blame` attributes moved lines to the move commit
unless run with `-C -C`; A-phase PRs add their commits to a
`.git-blame-ignore-revs` file (GitHub honours it). The ARCHITECTURE sentence
"AVX-512 has no directory and no module" becomes "no module".

**Not split:** the 17 smaller x86 files (45–398 lines, no AVX-512; Track 1
feature-area extensions and `shift_reduce`, `range_arithmetic`, …). Splitting
them would produce files of a few dozen lines.

### D2. Which folder a kernel goes in

Apply in order; the first rule that matches decides.

1. Its `@[TargetFeature]` string names any `avx512*` feature → `avx512/`.
2. Its string names `avx`, `avx2`, `fma`, `f16c` or `avxvnni` (VEX encoding;
   this includes `vpclmulqdq` or `gfni` combined with `avx`/`avx2`) →
   `avx2/`.
3. Its string names only legacy-SSE features (`sse*`, `ssse3`, `pclmulqdq`,
   `popcnt`, `gfni` alone) → `sse2/`.
4. A method with no annotation: its name's tier suffix decides (`_avx512*` →
   `avx512/`; `_avx2*`, `_fma`, `_avx_vnni` → `avx2/`; `_sse*`, `_ssse3` →
   `sse2/`; baseline SSE2 kernels carry no annotation because SSE2 is the
   x86-64 baseline). With no suffix, if every reference to it inside the
   backend file comes from items of one tier, it goes to that tier; otherwise
   the shared file.
5. Constants and macros follow rule 4's reference test. A macro moves with its
   invocations; a macro invoked from two tiers stays shared.

A comment block directly above an item moves with it. A section banner
(`# ====` style) that introduces a run of items moves with the first item of
the run and is re-checked by hand, since the base64 prototype showed a banner
for the AVX2 section sitting above the last AVX-512 kernel.

The A0 inventory tool encodes rules 1–5 and fails if a file under `avx512/`
holds a kernel without an AVX-512 feature, or a file outside `avx512/` holds
one with it. Wired into `tools/verify.sh`, it keeps the layout from drifting.

### D3. Phase A order: pilot small, then largest first

Order: base64 (pilot: tier-specific constants and two table macros, already
prototyped), json, utf8, then by size: math, half_float, distances, linalg,
norm, compress, complex, quant, clmul. The pilot shakes out the tooling on a
552-line file before it meets a 4,283-line one.

### D4. One rule for every explicit backend: the x86-64 levels

The owner has confirmed the shard has no users (Q4), so compatibility is not a
constraint: the plan fixes the semantics instead of documenting the current
inconsistencies.

**The rule.** An explicit backend names a tier, and the tiers are the x86-64
microarchitecture levels of the psABI:

| `Backend` | Level | Features the tier may use when the CPU has them |
| --- | --- | --- |
| `SSE2` | x86-64-v1 | SSE2 only (the x86-64 baseline) |
| `SSE41` | x86-64-v2 | adds SSE3, SSSE3, SSE4.1, SSE4.2, POPCNT, and the legacy-encoded optional extensions PCLMULQDQ and GFNI |
| `AVX2` | x86-64-v3 | adds AVX, AVX2, FMA, F16C, BMI1/BMI2, and the VEX-encoded optional extensions AVX-VNNI, VPCLMULQDQ and GFNI on `ymm` |
| `AVX512` | x86-64-v4 | adds AVX-512 F/BW/DQ/VL/CD, and the EVEX-encoded optional extensions VNNI, VBMI, VBMI2, VPOPCNTDQ/BITALG, BF16, FP16, VPCLMULQDQ and GFNI on `zmm` |

**An explicit backend X runs the kernel Auto would choose, on this CPU, for an
input large enough to clear every size threshold, if every feature above X's
level were disabled.** It ignores Auto's size thresholds (as `CPU.resolve`
already documents for explicit backends) and never runs a kernel from a level
above X. `Scalar` runs the scalar loop, `NEON` the AArch64 tier with its
optional extensions (DotProd, I8MM, FP16, BF16, PMULL), unchanged.

Consequences, all intended:

1. **`AVX512` runs AVX-512 kernels (TRIAGE P1-1).** Within the level it follows
   Auto's own feature ladder (half_float: the FP16 kernel if `avx512_fp16?`,
   else the AVX-512F kernel). Where every AVX-512 kernel of an operation needs
   an optional extension the CPU lacks (`avx512_vbmi2?` for compress,
   `avx512_vbmi?` for base64, `vpclmulqdq_avx512?`/`gfni_avx512?` for clmul,
   …), the rule picks the best v3 kernel, exactly as Auto does on that CPU.
2. **`SSE2` becomes exact.** Today it promotes to SSSE3, SSE4.1 or PCLMULQDQ
   kernels in math, distances, compress, clmul, base64, json and utf8, and in
   Track 1's `ops/numeric.cr` and `ops/byte_search.cr` (counted under
   [Explicit backends are not uniform](#explicit-backends-are-not-uniform)).
   Those kernels move under `SSE41`, which today is a synonym for `SSE2`.
3. **`AVX2` becomes uniform.** It keeps FMA and F16C (both v3) and gains
   AVX-VNNI where Auto uses it (Quant's `resolve_dot_tier` today returns
   `TIER_AVX2` for an explicit `AVX2` even when `avx_vnni?`).
4. **Explicit tiers bypass minimum lengths.** Every kernel is called at every
   length and returns 0 below one vector; the guard tools prove length safety
   at every explicit tier (D7). This makes the requested kernel the one that
   ran, so a differential test at length 15 tests it.
5. **Each tier is a superset of the one below.** `SIMD_DISABLE_FEATURES`
   keeps working as today; masking a feature removes it from every tier.

**Why the levels.** They are an existing, documented partition (the x86-64
psABI, `-march=x86-64-v3`), so the boundaries are not ours to argue about;
they match how CPUs ship (every v3 CPU has FMA and F16C); and they match
`compile_family`, whose explicit `SSE41` runs `_sse41` and explicit `SSE2`
never promotes (`docs/OPS.md`). The optional extensions outside the levels go
to the lowest level whose encoding they use, which is also where Auto already
gates them.

**Alternatives rejected.**

- *Raise `ArgumentError` when an explicit tier cannot use the operation's best
  kernel for that tier* (e.g. `AVX512` without VBMI2 on compress): makes a
  backend valid for some operations and not others on one CPU, contradicting
  `CPU.supported?` and `docs/API.md` section 2's validation order (backend,
  then arguments).
- *Keep Auto's minimum lengths for explicit requests:* would make explicit
  backends size-dependent, contradicting `CPU.resolve`'s contract. If a kernel
  turns out not to be length-safe, fix the kernel.
- *A `Backend` value per optional extension* (`FMA`, `VNNI`, …): explodes the
  enum; `SIMD_DISABLE_FEATURES` already serves that need for testing.
- *Document and keep today's per-domain promotion* (this plan's first draft):
  only worth it to protect existing callers, and there are none.

**Behaviour change.** A caller passing `SSE2`, `SSE41`, `AVX2` or `AVX512` may
get a different kernel after its domain converts. Integer and byte results
must be bit-identical (specs compare them exactly against the scalar oracle).
Float results may differ within each spec's existing tolerance, because FMA
and lane count change rounding and accumulation order. Each domain's
CHANGELOG entry says so under **Changed**.

### D5. The rule is enforced by a spec, not by review

Add `spec/explicit_tier_spec.cr` (and its partition): for each converted
operation it spawns one child per explicit backend the host supports with
`SIMD_TRACE_DISPATCH=1` (D8) and asserts that the reported kernel belongs to
that backend's level, using one table mapping kernel suffixes to levels
(`sse2` → v1; `ssse3`, `sse41`, `pclmul`, `gfni` → v2; `avx2`, `avx2_fma`,
`f16c`, `avx_vnni` → v3; `avx512*` → v4). Run under the release mask matrix,
it also proves the level ladder under every mask. A new kernel suffix missing
from the table fails the spec, so the table cannot silently fall behind.

### D6. Prove each Phase A move pure, three ways

1. **IR identity.** `tools/ir_identity.mjs BASE HEAD` (added in A0) checks out
   `BASE` into a fixed scratch worktree path, writes a file requiring every
   spec partition, cross-builds release LLVM IR for x86-64 Linux with
   `--no-debug`, saves it, checks out `HEAD` **at the same path**, rebuilds,
   and compares byte for byte. Same path removes both path-derived differences;
   the tool still normalises `__temp_<hash>_` as a fallback and reports when it
   had to.
2. **Reachability.** The same tool lists every method defined in the domain's
   backend files (from the A0 inventory) and fails if one does not appear in
   the IR. Unreached methods are proven only by rule 3.
3. **Text identity.** The multiset of non-blank, non-`module`/`end` lines
   across the shared and tier files equals the original file's, and within each
   tier file the items keep their original relative order.

Plus the normal gates: the suite on the host, CI on the PR, and the checkpoint.

**Alternatives rejected.** Disassembly comparison of the linked binary
(addresses shift; noisier than IR). Spec runs alone (would miss a moved kernel
that no spec reaches, and AVX-512 kernels never run on CI's AVX2-only jobs).

### D7. Build the verification harness before converting any domain

- **Guard tools accept exact tiers.** In each of `tools/track2_guard_pages.cr`,
  `track3_guard_pages.cr`, `track4_guard_pages.cr` (and `p04b`/`r44_r72`
  where they pass backends), append `SIMD::Backend::SSE41` and
  `SIMD::Backend::AVX512` to the backend list when `SIMD::CPU.supported?`
  accepts them. Before a domain converts, those runs repeat the family kernel
  (harmless); after, they exercise the exact tier at every guarded length,
  including lengths below Auto's minimum, which D4's consequence 4 needs.
- **x86 guard coverage for norm, linalg and quant.** A new
  `tools/track5_guard_pages.cr` (and `run_track5_guards.mjs`, wired into
  `verify_checkpoint.mjs` as `guards:track5-release`) covering
  `layernorm_f32/f64`, `rmsnorm_f32/f64`, `axpy_f32/f64`, `gemv_f32/f64`,
  `gemm_f32/f64` (small `m`, `n`, `k` so the arenas stay small), and
  `Quant.dot_u8_i8`, `dot_i8_i8`, `gemv_u8_i8_i32`,
  `quantize_sym_f32_to_i8`, `dequantize_sym_i8_to_f32`. Same
  shape as track4: lengths `0..68` plus 127, 128, 129, 257; must-fault negative
  controls; feature masks matching track4's.
- **Spec helper.** A shared `each_exact_backend` in `spec/spec_helper.cr`
  yielding the backends the CPU supports including `SSE41`/`AVX512`, so domain
  specs can loop over them without repeating the list.

### D8. P1-2 trace: one env token, one helper, per-site calls

**Proposal.** In `src/simd/runtime/cpu.cr`, beside `FEATURES`:

```crystal
# SIMD_TRACE_DISPATCH=1 makes converted ready-made operations report, on
# STDERR, which kernel each call ran. Read once at startup.
TRACE_DISPATCH = ENV["SIMD_TRACE_DISPATCH"]? == "1"

# :nodoc:
def self.trace_dispatch(op : String, n : Int, requested : SIMD::Backend, ran : String) : Nil
  STDERR.puts "simd: #{op} n=#{n} backend=#{requested} ran=#{ran}"
end
```

Each converted site calls it behind the constant:

```crystal
SIMD::CPU.trace_dispatch("Math.exp_f32", len, backend, "avx512") if SIMD::CPU::TRACE_DISPATCH
```

`ran` is the kernel suffix (`avx512`, `avx512_vnni`, `avx2_fma`, `sse41`,
`neon`, `neon_dotprod`, `scalar`). When a vector kernel processes a prefix and
the scalar tail finishes, `ran` names the vector kernel. The format is
diagnostic, not a stable interface; the README says so.

Cost when off: one load and branch per call. `op` is a literal, so nothing
allocates. Cover both architectures in each converted domain so the same token
serves P2-B4 and the SME spike later.

**Alternatives rejected.** A central hook inside `CPU.resolve` cannot see the
per-op sub-feature choices (TRIAGE P1-2 already notes this). A per-call
`trace:` argument would change every public signature. A compile-time flag
(`-Dsimd_trace`) would make the trace unavailable in the binary a user is
debugging.

### D9. Every Phase B domain PR carries an AVX-512 report

CI cannot be relied on to execute AVX-512 (some jobs get it by chance). Each
domain PR therefore lands only with a `tools/remote_check.mjs` report from an
AVX-512 machine, pasted into the PR, for the commit the PR lands or a later
commit that contains it. Since `tools/archive-commit-id`, a zip bundle made
with `git archive` names its commit in the report, so one remote run on a stack
tip can cover several domain PRs.

Required checks: `avx512` (every spec that mentions AVX-512, both register
files), and `checkpoint:guards:*` (all guard steps, including the new
`guards:track5-release`). Optionally `checkpoint:release` when the PR changes
anything beyond dispatch.

### D10. Phase B order follows TRIAGE's density order, after the harness

P1-0 harness and docs → P1-2 core → then one domain per PR: math, norm,
half_float, distances, linalg, compress, complex, quant, clmul, base64, json,
utf8. Norm, linalg and quant cannot start before `track5` lands (D7).

### D11. Landing mechanics

Keep `main` linear, as it has always been: for each PR, fast-forward `main` to
the PR's head once CI is green (`git push origin <sha>:main`), which GitHub
records as a merge of the PR. Stack dependent PRs and let the tip's CI run
cover the stack, as the 23-PR stack that preceded this plan did. Branch
protection is off; whether to enable it is Q7.

## Sequence

| # | PR | Phase | Needs | Verifiable on |
| --- | --- | --- | --- | --- |
| A0 | `tools/backend-layout`: inventory and layout lint (`tools/x86_backend_layout.mjs --check`), `tools/ir_identity.mjs`, `.git-blame-ignore-revs` | A | — | host |
| A1–A12 | `refactor/x86-tiers-<domain>`, D3 order | A | A0 | host (IR gate) + CI |
| B0 | `test/exact-tier-harness`: guard tools take `SSE41`/`AVX512`; `each_exact_backend`; API.md states D4's rule and level table; TRIAGE's L1 constraint corrected | B | — | CI + remote |
| B1 | `test/track5-guards`: norm, linalg, quant x86 guard coverage | B | B0 | CI + remote |
| B2 | `feat/trace-dispatch`: `TRACE_DISPATCH`, `trace_dispatch`, README; `spec/explicit_tier_spec.cr` with its suffix-to-level table (D5), initially covering no operation | B | — | host + CI |
| B3–B14 | `feat/explicit-tiers-<domain>`: D4's rule at every explicit branch of the domain, trace calls, the domain's rows in the D5 spec; D10 order | B | B0, B2 (and B1 for norm, linalg, quant) | CI + remote (D9) |
| B15 | `feat/explicit-tiers-track1`: `ops/numeric.cr` and `ops/byte_search.cr` stop promoting explicit `SSE2` | B | B0, B2 | CI |
| B16 | `docs/retire-p1`: delete P1-1/P1-2 from TRIAGE, retire TECH_DEBT item 3, final API.md pass | B | B3–B15 | — |

A and B touch disjoint source files (`backends/x86/**` vs `src/simd/<domain>.cr`,
`tools/*guard*`, `spec/**`). They share `CHANGELOG.md`, `docs/ARCHITECTURE.md`
and `docs/TRIAGE.md`; rebase conflicts there are textual.

## Phase A — per-domain procedure

For domain `D`, on a branch from the previous PR:

1. `node tools/x86_backend_layout.mjs --plan D` prints every top-level item of
   `src/simd/backends/x86/D.cr` with its destination under D2. Read it; fix any
   misclassification by adjusting the rule or adding a reviewed exception to the
   tool, never by hand-moving around the tool.
2. `node tools/x86_backend_layout.mjs --apply D` writes the shared and tier
   files, each wrapped in the original module line, and adds the `require`s to
   `src/simd/D.cr` in the order shared, `sse2`, `avx2`, `avx512`.
3. Review section banners and comments (D2) by eye; move a misplaced banner by
   hand.
4. `crystal tool format src/simd/backends/x86` and
   `crystal tool format --check src spec examples tools`.
5. `node tools/x86_backend_layout.mjs --check` (layout lint).
6. `node tools/ir_identity.mjs <previous-PR-sha> HEAD` → must print
   `IR IDENTICAL` and `reachability: all N methods reached` (or list the
   unreached methods, each then checked by D6 rule 3).
7. `crystal spec` on the host. On AArch64 this does not compile the moved
   files at all (they are behind `flag?(:x86_64)`); it only shows the new
   `require` lines did not break the AArch64 build. The x86 build is proven by
   step 6, and executed by CI.
8. Docs: `docs/ARCHITECTURE.md` (the layout table and the "Backend Directory
   Layout" table and the AVX-512 paragraph), `docs/TRIAGE.md` P1-1 table paths,
   `docs/TECH_DEBT.md` item 2's `math.cr` line count when math moves.
9. CHANGELOG `[Unreleased]` → **Changed**: "x86-64 `<domain>` backend split by
   tier into `backends/x86/{sse2,avx2,avx512}/<domain>.cr`; no code changed
   (LLVM IR identical)."
10. Add the commit to `.git-blame-ignore-revs` in the same PR (amend after the
    commit exists, or in the next PR).
11. Push; CI green; land (D11).

**Done when** all 12 domains are split, the layout lint runs in `verify.sh`,
and ARCHITECTURE describes the new layout.

## Phase B — per-domain procedure

For domain `D`, after B0, B2 (and B1 where D7 requires it):

1. In `src/simd/D.cr`, replace each site's `case backend.family` with **one
   ladder** that both Auto and the explicit backends walk, so they cannot
   drift apart. B0 adds the level function to `SIMD::CPU`:

   ```crystal
   # x86-64 level an x86 backend may use (D4): Scalar 0, SSE2 1, SSE41 2,
   # AVX2 3, AVX512 and Auto 4. validate!(backend) has already run.
   def self.x86_level(backend : SIMD::Backend) : Int32
   ```

   A site then reads (math's `define_unary_public`, abridged):

   ```crystal
   done, ran = 0, "scalar"
   {% if flag?(:x86_64) %}
     level = SIMD::CPU.x86_level(backend)
     sized = backend.auto?   # explicit backends ignore Auto's minimum lengths (D4.4)
     if level >= 4 && SIMD::CPU.avx512? && (!sized || len >= 16)
       done, ran = {{name.id}}_f32_avx512(d, s, len), "avx512"
     elsif level >= 3 && SIMD::CPU.fma? && (!sized || len >= 8)
       done, ran = {{name.id}}_f32_avx2_fma(d, s, len), "avx2_fma"
     elsif level >= 3 && SIMD::CPU.supported?(SIMD::Backend::AVX2) && (!sized || len >= 8)
       done, ran = {{name.id}}_f32_avx2(d, s, len), "avx2"
     elsif level >= 2 && SIMD::CPU.sse41? && (!sized || len >= 4)
       done, ran = {{name.id}}_f32_sse41(d, s, len), "sse41"
     elsif level >= 1 && SIMD::CPU.supported?(SIMD::Backend::SSE2) && (!sized || len >= 4)
       done, ran = {{name.id}}_f32_sse2(d, s, len), "sse2"
     end
   {% elsif flag?(:aarch64) %}
     sized = backend.auto?
     if !backend.scalar? && SIMD::CPU.supported?(SIMD::Backend::NEON) && (!sized || len >= 4)
       done, ran = {{name.id}}_f32_neon(d, s, len), "neon"
     end
   {% end %}
   SIMD::CPU.trace_dispatch("Math.{{name.id}}_f32", len, backend, ran) if SIMD::CPU::TRACE_DISPATCH
   ```

   The ladder keeps each rung's Auto threshold exactly as today, so Auto's
   choices do not change; that is checked by step 2's Auto cases and by the
   trace spec. Each rung's CPU predicate is the one Auto uses today, including
   optional extensions (`avx512_vbmi2?`, `avx_vnni?`, …), placed at the level
   D4's table assigns. Tier-number dispatchers (`linalg.resolve_tier`,
   `quant.resolve_dot_tier`) become the same ladder returning tier numbers;
   Quant's gains its missing `TIER_AVX_VNNI` rung at level 3.
2. Specs, in the domain's existing spec file, for each converted operation and
   each explicit backend the host supports (`each_exact_backend`, D7): compare
   against the scalar oracle at lengths `0..(2 * lanes + 1)` and one large
   length, with the tolerance the file already uses for that operation. For a
   backend the host lacks, assert `expect_raises(ArgumentError)` (validation
   precedence, API.md section 2). Keep the existing Auto cases unchanged.
3. Add the domain's operations to `spec/explicit_tier_spec.cr` (D5): one child
   per supported backend with `SIMD_TRACE_DISPATCH=1` and `len = 64`; every
   reported kernel must belong to the backend's level, and Auto's kernel must
   equal the highest level's.
4. `docs/API.md`: the domain's backend column lists each explicit tier the
   operation has a kernel for; `README.md` gains nothing per domain (B2
   documents the token).
5. `docs/TRIAGE.md`: remove the domain's row from the P1-1 table.
6. CHANGELOG **Changed**: "Explicit backends in `<domain>` now follow the
   x86-64 levels: `AVX512` runs the AVX-512 kernels (previously AVX2), `SSE2`
   runs only SSE2 kernels (previously SSSE3/SSE4.1 where available; those now
   run under `SSE41`) …; float results may differ within the documented
   tolerance." List only what changed for that domain.
7. Verify: host suite (AArch64); `crystal build --cross-compile --target
   x86_64-unknown-linux-gnu src/simd/D.cr` (compile check); CI; then the D9
   remote report.

**Done when** (TRIAGE P1-1 and P1-2, generalised by D4): in all 12 domains and
Track 1, every explicit x86 backend runs only kernels of its level, shown by
`spec/explicit_tier_spec.cr` on an AVX-512 machine and on CI's AVX2 runners;
`backend: SIMD::Backend::AVX512` runs an AVX-512 kernel wherever the CPU has
the extensions it needs; each converted site reports its kernel under
`SIMD_TRACE_DISPATCH=1`; API.md states the rule and the level table; the
README documents the token next to `SIMD_DISABLE_FEATURES`; TECH_DEBT item 3
is retired.

## Verification matrix

| Check | Host (AArch64) | CI x86 (AVX2, AVX-512 by chance) | Remote AVX-512 |
| --- | --- | --- | --- |
| IR identity (Phase A) | yes | — | — |
| Layout lint | yes | yes (`verify.sh`) | — |
| AArch64 suite, masked and unmasked | yes | arm64 jobs | — |
| x86 suite, debug and release | compile only | yes | `remote_check suite` |
| AVX-512 kernels executed | no | by chance | `remote_check avx512` |
| Guard pages at exact tiers | no | AVX2 / SSE41 | `checkpoint:guards:*` |
| Trace output | NEON | AVX2 | AVX-512 |

## Risks

| Risk | Likelihood | Mitigation |
| --- | --- | --- |
| A kernel misclassified into the wrong tier folder | medium | Layout lint (D2), IR gate cannot see it (placement has no codegen effect), so the lint is the guard |
| A kernel is unsafe below one vector once explicit backends skip Auto's minimum lengths (D4, consequence 4) | low–medium | Guard tools at every explicit tier for lengths `0..68` (D7) before each domain converts; if one fails, gate that site and record it |
| Float specs fail at explicit `AVX512` because their tolerance assumed AVX2 accumulation order | medium | Use the tolerance already used for `Auto` on AVX-512 hosts, where those kernels already run; widen only with a stated reason |
| Remote sandbox unavailable or slow | medium | Batch domain PRs into one stack tip per remote run (D9); the checkpoint subset takes ~53 min on 2 vCPU |
| No AVX512-FP16 hardware on demand | high | The FP16 kernels (`avx512_fp16?`, 5 gates in half_float) need Sapphire Rapids-class Intel; the Gemini machine (Zen 5) lacks FP16. CI landed on such a runner once (run 47733417558, one `verify` job), so they run by chance. Record them in the PR as verified only when a run's `SIMD::CPU.features` line shows `AVX512FP16` |
| Trace call sites add overhead | low | Constant check per call; measure one tight op (`exp_f32`, n=16) before and after B2 |
| IR gate false difference | low | Same worktree path; `__temp` normalisation fallback; report the first differing function |

## Failure handling

- **IR gate reports a difference:** do not land. Find the first differing
  function; if it is path- or hash-derived, fix the tool; otherwise the move
  changed code (a dropped line, a duplicated definition whose last copy now
  wins, a macro now expanded before its definition). Fix the move.
- **Layout lint and D2 disagree on an item:** stop and decide the rule, then
  update D2 in this file; do not add a silent exception.
- **A guard or parity check fails at explicit `AVX512`:** that is a kernel bug
  the old dispatch hid (or a length-safety gap). Fix it in its own PR before the
  domain converts, with a regression case in the guard tool.
- **Remote run fails for infrastructure reasons:** rerun; if it fails twice,
  land Phase A work only and leave Phase B PRs open.
- **CI red on an unrelated job:** follow the existing known-red procedure in
  TRIAGE (new failures block; pre-existing ones are recorded there).

## Bookkeeping

Per PR, as listed in each procedure, plus:

- `docs/ARCHITECTURE.md`: "Backend Directory Layout" table (new rows for
  `x86/avx512/`), the arch-guarded layout table (paths), the "AVX-512 has no
  directory and no module" paragraph, the verification section (IR gate,
  layout lint, `track5` guards).
- `docs/TRIAGE.md`: P1-1 table paths after each A-PR; rows removed after each
  B-PR; the L1 constraint corrected in B0; P1-1/P1-2 deleted in B16.
- `docs/TECH_DEBT.md`: item 2's line count; item 3 retired in B16.
- `docs/OPS.md`: the `compile_family` dispatch rules cite D4's level table, so
  the two layers state one rule.
- `docs/API.md`: the `supported_backends` row and the exact-tier wording (B0),
  per-domain backend columns (B3–B14).
- `README.md`: `SIMD_TRACE_DISPATCH` beside `SIMD_DISABLE_FEATURES` (B2).
- `tools/spec-partitions.txt`: any new spec file (the inventory check enforces it).
- `.github/workflows/ci.yml`: nothing required; `guards:track5-release` runs
  inside the existing `checkpoint` job.

## Later blocks

Ordered by the author's recommendation; each becomes its own plan.

1. **x86-64 benchmarks (TRIAGE P2).** Needs Phase B, so AVX-512 and AVX2 can be
   compared per call. Run `examples/benchmark_x86.cr` (and `benchmark.cr`) with
   explicit `AVX2` and `AVX512` on the same machine, recording the environment
   header `docs/BENCHMARKS.md` already uses. A 2-vCPU cloud sandbox gives
   ratios, not absolute numbers; report the median of several runs and the
   spread, and label the machine. A dedicated x86 machine is better (Q6).
2. **P2-B4: biased `sdot` for `dot_u8_i8`/`gemv_u8_i8_i32` on DotProd-only
   chips.** The concrete performance bug on M1 and CI's `macos-15` runner.
   Kernel: `u ^ 0x80` reinterpreted as `Int8` is `u - 128`, so
   `sum(u * b) = sdot(u ^ 0x80, b) + 128 * sum(b)`, exact in wrapping `Int32`
   arithmetic because both sides are congruent mod 2^32. `sum(b)` comes from
   `sdot(b, ones)`. For `gemv`, `128 * sum(x)` is the same for every row: compute
   it once per call. Verify bit-exact against the scalar oracle at extremes
   (`u = 255`, `b = -128`), lengths `0..67` and large, with `i8mm` masked on
   `ubuntu-24.04-arm` (which has I8MM) and natively on `macos-15` (M1). Measure
   with `SIMD_DISABLE_FEATURES=i8mm crystal run --release examples/benchmark.cr`;
   done when `Auto` is at least as fast as `Scalar` at every size.
3. **P2-B3: AArch64 feature detection on Windows.** Bind
   `IsProcessorFeaturePresent` (kernel32) and map `PF_ARM_V82_DP_INSTRUCTIONS_AVAILABLE`
   (43) → DotProd, `PF_ARM_V82_I8MM_INSTRUCTIONS_AVAILABLE` (66) → I8MM,
   `PF_ARM_V82_FP16_INSTRUCTIONS_AVAILABLE` (67) → FP16,
   `PF_ARM_V86_BF16_INSTRUCTIONS_AVAILABLE` (68) → BF16,
   `PF_ARM_SVE_INSTRUCTIONS_AVAILABLE` (46) / `PF_ARM_SVE2_INSTRUCTIONS_AVAILABLE`
   (47) → SVE/SVE2, and `PF_ARM_V8_CRYPTO_INSTRUCTIONS_AVAILABLE` (30) → PMULL.
   Windows documents 30 as "AES, SHA1 and SHA2" without naming PMULL; treating
   it as PMULL is an assumption to confirm (Q8). Flags 46–68 exist only on
   Windows 11 24H2 / Server 2025 and later; older Windows returns 0, leaving the
   feature off, which is safe. Add a `windows-11-arm` CI job if GitHub offers it
   to this repo and `crystal-lang/install-crystal` supports it (Q9).
4. **P2-B2: SME/SME2 spike.** As TRIAGE describes; it needs B2's trace to show
   which path ran. Time-boxed; the outcome is a measurement, positive or
   negative.
5. **P2-A2: fragment parse-probe spike.** As TRIAGE describes; independent of
   everything here.

## Questions for the auditor

Answered by the owner on 2026-12-07 (kept for the record):

- **Q4.** *Does anyone depend on today's explicit-backend behaviour?* No: the
  shard has no users. D4 therefore fixes the semantics rather than documenting
  them.
- **Q6.** *Is there a dedicated x86 machine?* No. The Gemini sandbox is the
  AVX-512 host (D9); it lacks AVX512-FP16 (see Q11).
- **Q10.** *Is a ~72-minute checkpoint acceptable?* No. Cut before this block
  starts (see [Hardware available](#hardware-available)).
- **Q2** (make explicit-family semantics uniform now, or only document?) is
  answered by Q4: uniform now (D4).

Open:

- **Q1 (D1).** Is the split worth its cost at all, given TECH_DEBT item 2's
  exit path (generate per-tier kernels from one op spec) would replace these
  files if it ever triggers? The author's answer: yes, because that trigger
  (AVX10/SVE2, or a second LLVM encoding regression) has not fired, the split
  is cheap to prove, and it does not make the generator harder.
- **Q3 (D4).** Are the x86-64 levels the right partition? In particular: is
  placing legacy-encoded PCLMULQDQ and GFNI at v2 (rather than treating them as
  usable from `SSE2`) right, given `SSE2` is meant to be the pure baseline?
- **Q5.** Does Rosetta 2 on the author's macOS host run x86-64 Crystal binaries
  that use AVX2? If so, the host could execute the v1–v3 paths locally.
  Untested.
- **Q7 (D11).** Should `main` get branch protection requiring CI now that work
  lands through PRs?
- **Q8.** Does any Windows-on-ARM device report
  `PF_ARM_V8_CRYPTO_INSTRUCTIONS_AVAILABLE` without implementing `PMULL`?
  (LLVM's and Rust's Windows detection are worth checking for how they map it.)
- **Q9.** Are `windows-11-arm` runners available to this repository, and does
  Crystal ship a Windows ARM64 toolchain `install-crystal` can install?
- **Q11.** Could Intel's Software Development Emulator (SDE) run the AVX512-FP16
  kernels (and, deterministically, every AVX-512 kernel) on an ordinary x86 CI
  runner or the Gemini sandbox? It emulates CPUID for chosen CPU models; whether
  it also reports the AVX-512 state in XGETBV, which `SIMD::CPU` checks, how
  slow the suite runs under it, and whether its licence allows CI downloads
  are all unverified.

## Completion report

When the block lands, report: the PRs in landing order with their CI run IDs;
for Phase A, each domain's IR gate output line and reachability count; for
Phase B, each domain's remote report (machine, commit, `avx512` and guard
results) and one trace line per converted operation family; anything
deferred, with the reason; and the TRIAGE, TECH_DEBT and API.md changes made.
