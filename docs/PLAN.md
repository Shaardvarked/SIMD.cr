# Current Execution Plan: x86 tier layout and explicit-tier dispatch

> **Status: complete. R0, A0, Phase A (all 12 domains split by tier, each a
> pure move), B0–B17, S0 (the SVE backend, D12) and S1 (the SVE pilot: go
> for `exp_f32`, no-go for softmax's other passes) are on `main`, the last at
> `6e3c766`. B3, the utf8 pilot, changed D8's call-site pattern (the trace
> runs out of line); B17 kept `Backend#family`, because `CPU.resolve` returns
> it. The [completion report](reports/2026-12-x86-tiers.md) lists the PRs and
> their CI runs, the evidence per stack, and what was deferred. The D9 remote
> report was not run for any Phase B stack. Next: rewrite this file for the
> next block ([Later blocks](#later-blocks)).**
> Drafted on 2026-12-07 against `main` at `fd28cc3`, revised the same day with
> the owner's answers (the shard has no users, Q4; the Gemini sandbox is the
> only AVX-512 host, Q6; CI time is to be cut, Q10), audited at `1b40442` by an
> independent agent, revised at `6aee83a`, and rechecked there by the same
> agent. Every finding was re-checked against the source before it changed
> this plan; the re-checks also found five things the audits did not (N1–N5).
> [Audit record](#audit-record) lists each finding and what changed. Facts
> under [Current state](#current-state) carry the command that reproduces them.
> The plan's commits were rebased onto `main` after the CI stack landed; the
> audited originals (`1b40442`, `6aee83a`) stay on branch `archive/plan-audits`.

The executable plan for the next block. [TRIAGE.md](TRIAGE.md) is the queue it
is drawn from; [TECH_DEBT.md](TECH_DEBT.md) records why the structures it
touches exist. When the block lands, rewrite this file for the next one and
record outcomes in `CHANGELOG.md`, not here.

## How to read this plan

The executing agent is the author. Before each PR, re-read the decision the PR
implements (D1–D12) and its procedure (Phase A or Phase B). Another audit is
welcome; the parts this revision rewrote are the highest-value targets: D5
(the rung table), D8 (event semantics) and [Phase B step 2](#phase-b--per-domain-procedure)
(the control-flow forms). Report findings as:
the section, what is wrong or missing, the evidence, and the change you
propose.

## Audit record

The audit's verdict: both goals reasonable, not ready as written. Its 14
findings, each re-checked:

| ID | Finding (audit severity) | Re-check | Change in this revision |
| --- | --- | --- | --- |
| F1 | D4 called the tiers the psABI levels, but `CPU.supported?` checks fewer features than a level requires and the levels do not place optional extensions (Blocker) | Confirmed: `supported?(SSE41)` is SSE2+SSSE3+SSE4.1, `supported?(AVX2)` is `FEATURES.avx2?`; the `avx2` mask leaves F16C, BMI2, POPCNT, PCLMULQDQ and GFNI on | D4 restated as project tier ceilings with a stated feature table; every kernel keeps its own predicate; no psABI claim |
| F2 | Phase A ran the IR gate on `HEAD` before the move was committed, so it could compare a tree with itself (Blocker) | Confirmed | The gate takes one commit and compares it with its parent; refuses identical trees; prints both tree hashes (D6) |
| F3 | A ladder that puts length in each rung's condition changes Auto where Auto selects by feature first (Quant) (Blocker) | Confirmed: with AVX512-VNNI at length 32, `dot_u8_i8` runs no vector kernel today | The conversion is a fixed substitution on Auto's existing code, keeping each site's shape, so Auto is unchanged by construction ([Phase B step 1](#phase-b--per-domain-procedure)) |
| F4 | The trace oracle was too weak ("at or below the level"), partly false (Auto ≠ the highest explicit tier when F16C survives the `avx2` mask), used one fixed length, and a label does not prove vector work (Blocker) | Confirmed | D5 rewritten: a declarative rung table, the exact expected kernel per backend, per-operation lengths, a `done` count, a negative control |
| F5 | The IR gate's scope was overstated; the line-multiset check discards structure; the same-path assumption was untested (Blocker) | Confirmed as limits; no failing move was found | D6 rewritten: a parser-based partition proof, consistent hash renaming, negative controls in A0, a stated scope |
| F6 | `lookup16_zero` and Int32/UInt32 `mul` are missing from Phase B; numeric's count was wrong; `compile_family` and Quant's NEON contract follow a different rule (Major) | Confirmed; also, explicit `NEON` already takes BF16 (keeping Auto's length floor) and PMULL | D4 applies to Track 1 (four files), `compile_family` and NEON; every behaviour change is listed |
| F7 | `count_mask_bits` runs the POPCNT kernel whatever backend was requested (Major) | Confirmed | D4: the ceiling covers helper kernels; Phase B inventories every CPU predicate a domain reaches |
| F8 | The vzeroupper/clobber checker scans only top-level `*.cr`, so moved kernels would silently leave it (Major) | Confirmed: `p.glob("*.cr")` | A0 makes it recursive and print counts; each move records equal counts |
| F9 | Remote checks run debug only and select specs by text; the guard runners cover a subset; guarded specs keep their own backend lists; `ml_activations_spec.cr` was missed (Major) | Confirmed | D7 and D9 rewritten: release remote checks over named files, SKIP is not PASS, guarded specs switch per domain, the planned `track5` runner is dropped |
| F10 | AVX512-FP16 has no deterministic verification route (Major) | Confirmed | D9: Intel SDE if the owner accepts its licence (Q12), otherwise a recorded exception that keeps Auto's length floor on FP16 rungs |
| F11 | The phases are not source-disjoint (Phase A edits the `require` lines of the files Phase B edits); stack-tip CI is not per-PR verification (Major) | Confirmed | D10: Phase A completes before the Phase B domain PRs; D11 states which evidence covers which commit |
| F12 | The harness's CI cost was unbounded, and `track5` would duplicate guarded specs (Major) | Confirmed | D5 runs in-process, with no child processes or compiles; D7 sets a measured budget |
| F13 | The `supported_backends`, `CPU.resolve` and `tier_selection_spec` contracts were left unresolved, and API.md would change before the code (Major) | Confirmed | The final PR (B17) settles them and writes the API.md rule |
| F14 | A commit cannot record its own hash by amendment (Minor) | Confirmed | The next PR records it |

Found while re-checking:

| ID | Finding | Evidence | Change |
| --- | --- | --- | --- |
| N1 | **Bug:** `compile_family`'s explicit `AVX512` branch calls `_avx512_vnni` with no `SIMD::CPU.avx512_vnni?` check. On an AVX-512 CPU without AVX512-VNNI (Skylake-SP/X) that is SIGILL; under `SIMD_DISABLE_FEATURES=avx512vnni` it runs a masked-off feature | `src/simd/compiler/kernel_family/30_emit_dispatch.crfrag`, `when .avx512?` → `{% if use_vnni %} {{avx512_vnni_call}}(...)`; `validate!(AVX512)` checks only `avx512?` | B2 fixes it, with a regression spec |
| N2 | Rosetta runs x86-64 Crystal binaries with AVX2 on the author's host (audit Q5 left this open) | See [Hardware available](#hardware-available) | R0 adds a runner; Phase A executes the moved SSE2–AVX2 kernels; Phase B is developed against v1–v3 locally |
| N3 | A comment in `src/simd/runtime/cpu.cr` cites `verify_r62_small_ops_trace.mjs`, which does not exist | `grep -rn verify_r62 tools src` | B1 removes the reference |
| N4 | Rosetta mistranslates AVX2 `vpsrlvq`/`vpsllvq`: it reads only the low 32 bits of each 64-bit count, so a count of `0x1_0000_0000` leaves the lane unshifted where x86 zeroes it. `bitops_shifts_spec.cr:508` (`i64_sar_var_reuse`) and `norm_spec.cr:714` (whose child re-runs it) fail under Rosetta only; native x86 CI passes both | A six-line inline-asm program, run under Rosetta: count `0x100000000` → `srl=0xf0f0f0f0f0f0f0f0` (x86: 0); counts `0x40` and `0x100` → 0, correct | R0's runner keeps a known-differences list with this reproducer; native x86 stays the authority |

The audit's fact check also corrected six counts and lists; they are fixed in
place below (predicate and annotation *occurrences*, not gates and methods;
numeric's promotions are Auto-only; Complex's guarded lengths; the
`neon_guard_pages.cr` match; the ML-activations spec; 18 other x86 files,
not 17).

**Recheck of `6aee83a`.** Verdict: substantially improved, not ready to execute
unchanged. Each finding was re-checked:

| ID | Finding (recheck severity) | Re-check | Change in this revision |
| --- | --- | --- | --- |
| R1 | D5 predicted Auto as "the first supported rung" at a long length, but generated families cap AVX-512 by size (a `Float32` sum uses it only up to 2,048 elements, a plain store only within L1), send some graphs to Scalar under Auto at every size, and detour short byte reductions to SSE; the oracle also ignored D9's FP16 floor (Blocker) | Confirmed: `avx512_bound`, `sparse_lanes`, `byte_cut` and `store4_narrow` in `20_tier_detect.crfrag` and `30_emit_dispatch.crfrag` | D5's rung table now records each rung's Auto length window, the site's shape, Auto-only detours and explicit floors; lengths straddle every boundary; Auto rows must pass on the unconverted code first ([Size policies](#size-policies)) |
| R2 | D8 derived `done` from kernel returns, but the UTF-8 pilot returns `Bool`, searches return indices, counts and reductions return the answer, and a `Nil` kernel can do everything in its scalar tail (Blocker) | Confirmed: `valid_avx512` returns `Bool`; `fp16_to_f32_avx512` with `n = 1` runs no vector block | D8: `ran` is the selection; `done` is `nil` unless the kernel's return value is its processed count; event semantics for passes, helpers and early exits; the oracle checks every event against the ceiling, with a helper-level negative control |
| R3 | Phase B's "exactly these edits" did not cover Quant's AArch64 resolver (a negated predicate that returns Scalar, then an unconditional NEON fallback, which explicit `Scalar` would reach) or generated families' upper bounds and Auto-only detours (Major) | Confirmed; today's explicit `Scalar` is correct, the recipe was incomplete | Phase B step 2 is a table of 13 control-flow forms, each with its edit; an unlisted form stops the PR; targeted Auto and Scalar checks |
| R4 | `compile_family`'s explicit `AVX512` branch runs a `count_match` kernel's `popcntq` without `SIMD::CPU.popcnt?`, which Auto checks; the `popcnt` mask leaves AVX-512 on (Major) | Confirmed; the scan below found no third unchecked feature | B2 fixes both N1 and R4 as one defect (the explicit branch skips the rung's predicate), with a required-feature table for every generated kernel |
| R5 | D6 and D11 extended IR identity to other consumers and targets from `require` order and the absence of `flag?`; that is an argument, not a proof (Major) | Confirmed as a limit; no failing move | D6 separates structural, code-generation and execution evidence and lists what each misses; each move also runs TRIAGE's Cross-arch and Consumer rungs; D11 no longer claims tip CI covers intermediate commits |

Smaller corrections from the recheck, fixed in place: base64 defines four
table-building macros, not two; half_float's explicit `SSE2` runs F16C
arithmetic (tier 3) in five operations, which the promotion inventory missed;
adding `avx512vnni` makes the release matrix 20 masks, not 19.

Found while re-checking the recheck:

| ID | Finding | Evidence | Change |
| --- | --- | --- | --- |
| N5 | README documents `require "simd/norm"`, `"simd/linalg"` and `"simd/quant"` as standalone entry points, but `tools/verify_consumer.sh` checks the other nine domains only; and on an AArch64 host its checks never compile x86 code | `for d in norm linalg quant; do grep -c "require \"simd/$d\"" tools/verify_consumer.sh; done` → 0 0 0 | A0 adds the three; Phase A runs the consumer check under Rosetta |

A scan for other feature-gated instructions in generated kernels found none
unchecked: VBMI, VPOPCNTDQ/BITALG, CD and VBMI2 are used only in `_avx512_ext`
kernels behind `ext_check`; `vpdpbusd` only in VNNI kernels (N1); FMA only in
graphs with `mul_add_float`, whose AVX2 branch checks `fma?` and whose AVX-512
kernels need AVX-512F, which the `fma` mask removes.

```sh
grep -n 'avx512_popcnt' src/simd/compiler/kernel_family/*.crfrag
grep -n 'popcntq' src/simd/compiler/kernel_compiler/64_lower_x86_outputs.crfrag
grep -n 'when .avx512?' -A8 src/simd/compiler/kernel_family/30_emit_dispatch.crfrag
grep -n 'ext_check =' src/simd/compiler/kernel_family/20_tier_detect.crfrag
```

## Scope

In scope:

- **Phase A — x86 tier layout.** Split the 12 Track 2–4 x86 domain backend
  files by tier into `backends/x86/{sse2,avx2,avx512}/<domain>.cr`, as pure
  moves, one domain per PR, each proven by a partition proof and an LLVM IR
  identity gate.
- **Phase B — TRIAGE P1-1 and P1-2, generalised.** Give every explicit backend
  one meaning across the shard: a tier ceiling (D4). `AVX512` then runs the
  AVX-512 kernels (P1-1); `SSE2` stops promoting; `SSE41` gains the SSSE3 and
  SSE4.1 kernels Auto uses; `AVX2` and `NEON` take the same extensions in every
  domain and in `compile_family`. Make the selected kernel observable through a
  dispatch trace (P1-2), enforce the rule with a spec (D5), and fix N1 and R4.

Out of scope for this block, planned under [Later blocks](#later-blocks):
TRIAGE P2 x86-64 benchmark rows, P2-B4 (biased `sdot`), P2-B3 (Windows ARM64
detection), P2-B2 (SME spike), P2-A2 (fragment parse probe).

Out of scope, not planned:

- **AVX-512 kernels for Track 1** (`SIMD.add`, `find_byte`, packed masks). No
  TRIAGE item asked for them. Since 2026-12-09 a spike measured a need
  (`docs/BENCHMARKS.md`), and `find_byte`, `count_byte`, `first_non_ascii` and
  `first_mismatch` have AVX-512 kernels; D4 covers them as any tier-4
  kernel. Track 1's other operations still run the AVX2 kernels for
  explicit `AVX512`.
- **AArch64 backend layout.** `arm/neon/<domain>.cr` is already tier-first.

## Why this block, and why in this order

**P1-1 is the oldest open correctness wart in the queue.** `backend: AVX512`
is accepted, validated, and then runs the AVX2 kernel in every ready-made
domain (TECH_DEBT item 3). The re-check showed the wart is wider than AVX-512:
explicit backends mean different things in different domains, and in
`compile_family` (see [Explicit backends today](#explicit-backends-today)).
With no users to protect (Q4), the right fix is one rule.

**P1-2 is what makes the rule testable.** Without a way to see which kernel
ran, "explicit `AVX512` ran the AVX-512 kernel" can only be shown by
disassembly or timing. The trace (D8) and the spec built on it (D5) make
the selection a checked fact.

**Phase A first.** The owner asked whether AVX-512 code could live in its own
folders. It can (D1). Phase A is verifiable on the author's host (the IR gate
cross-compiles, and Rosetta executes the SSE2–AVX2 tiers), so it can finish
quickly. It edits the `require` lines of the dispatch files that Phase B
rewrites (F11), so finishing it first avoids rebasing one phase across the
other. Phase B's harness PRs (R0, B0–B2) touch neither and proceed in parallel.

## Precedence

1. Facts under [Current state](#current-state) were checked against `fd28cc3`
   (and re-checked at `1b40442`, whose source is identical; the CI stack that
   landed at `a2c1abd` changed no `src/` or `spec/` file). If the tree
   differs when work starts, re-run the commands and update this file before
   editing code.
2. Where TRIAGE.md proposes a different fix for P1-1 or P1-2, follow this plan
   and correct TRIAGE in the same PR.
3. Code blocks in this file are **proposals**, not yet applied or run, unless
   the text says they were run. Each PR must make its own code compile and pass
   before it lands.
4. Locate every edit by quoted text; line numbers are hints.

## Current state

### Backend model and support predicates

`SIMD::Backend` has seven values: `Auto`, `Scalar`, `SSE2`, `AVX2`, `NEON`, and
the exact-tier requests `SSE41` and `AVX512`. `Backend#family` maps `SSE41` to
`SSE2` and `AVX512` to `AVX2`; every other value maps to itself
(`src/simd/core.cr`).

What `SIMD::CPU.supported?(backend)` checks (`src/simd/runtime/cpu.cr`):

| Backend | `supported?` is | Notably not checked |
| --- | --- | --- |
| `SSE2` | `FEATURES.sse2?` | |
| `SSE41` | `sse41?` = SSE4.1 + SSSE3 + SSE2 | SSE4.2, POPCNT, PCLMULQDQ |
| `AVX2` | `FEATURES.avx2?` | FMA, F16C, BMI1/2, LZCNT |
| `AVX512` | `avx512?` = AVX-512 F/BW/DQ/VL with OS state, + AVX2 | CD, VNNI, VBMI, VBMI2, VPOPCNTDQ, BF16, FP16, VPCLMULQDQ, GFNI; each has its own predicate |
| `NEON` | `FEATURES.neon?` | DotProd, I8MM, FP16, BF16, PMULL, SME (gemm; SME_F64F64 for f64 there and in dot_f64), SME2 (gemv_u8_i8_i32 and the 8-bit and float dot products) |

`SIMD_DISABLE_FEATURES` removes features after detection. The `avx2` token
clears AVX2, FMA and every AVX-512 feature, but leaves F16C, BMI2, POPCNT,
PCLMULQDQ and GFNI; `ssse3` and `sse41` deliberately do not cascade upward.
So a masked feature set need not be any real CPU's, and a tier rule must not
assume features are nested (F1, F4).

`SIMD::CPU.validate!(backend)` raises `ArgumentError` unless `supported?`.
`SIMD.supported_backends` lists only `[Scalar, SSE2, AVX2, NEON]` that the CPU
supports, never `SSE41` or `AVX512`, and its doc comment says why ("a
ready-made operation runs them on their family's kernels");
`spec/tier_selection_spec.cr` pins that, and pins `CPU.resolve` reducing an
exact tier to its family unless `exact: true`.

```sh
sed -n 1,30p src/simd/core.cr; sed -n 64,75p src/simd/core.cr
grep -n 'def self.sse41?' -A2 src/simd/runtime/cpu.cr
grep -n 'def self.avx512?' -A2 src/simd/runtime/cpu.cr
grep -n 'def self.supported?' -A12 src/simd/runtime/cpu.cr
grep -n 'when "avx2"' src/simd/runtime/cpu.cr
grep -n 'def self.resolve' -B8 -A16 src/simd/runtime/cpu.cr
```

### How the 12 domains dispatch

Each domain's public entry points live in `src/simd/<domain>.cr` and dispatch
with `case backend.family`. Every AVX-512 kernel call sits inside the
`when .auto?` branch; an explicit `AVX512` reaches `when .avx2?` through
`family` and runs AVX2 code.

Sites take four shapes, and Phase B must preserve each (F3):

| Shape | Example | Auto's behaviour |
| --- | --- | --- |
| Fall-through ladder, length in each rung | math `define_unary_public`: `if avx512? && len >= 16 … elsif fma? && len >= 8 …` | a short input falls to a lower rung |
| Select by feature, then guard the call | Quant `resolve_dot_tier`, then `when TIER_AVX512_VNNI … if len >= 64` | a short input runs **no** vector kernel; the scalar tail does everything |
| `CPU.resolve` | Track 1 (`ops/*.cr`): AVX2 only when `length >= 2 * minimum` | a size policy, then `backend.auto? && CPU.ssse3?`-style promotions |
| Extra eligibility conditions | `count_byte_class`: `input.size >= 4096 && !byte_class.ascii_digit? && CPU.popcnt?` | a length threshold and an input-class condition together |

AVX-512 predicate and annotation occurrences per domain (occurrences, not a
census of distinct gates or expanded methods: one compress condition names
both `avx512?` and `avx512_vbmi2?`, and math's trig macro expands one
annotation into three methods):

| Domain | Dispatch file | `case backend` sites | AVX-512 predicate occurrences | `@[TargetFeature("…avx512…")]` occurrences |
| --- | --- | ---: | --- | ---: |
| math | `src/simd/math.cr` | 14 | `avx512?` ×14 | 20 |
| norm | `src/simd/norm.cr` | 18 | `avx512?` ×18 | 18 |
| half_float | `src/simd/half_float.cr` | 18 | `avx512_bf16?` ×7, `avx512_fp16?` ×5, `avx512?` ×6 | 18 |
| distances | `src/simd/distances.cr` | 9 | `avx512?` ×9, `avx512_popcnt?` ×2 | 10 |
| linalg | `src/simd/linalg.cr` | 1 (`resolve_tier`) | `avx512?` ×1 | 10 |
| compress | `src/simd/compress.cr` | 2 | `avx512?` ×5, `avx512_vbmi2?` ×3 | 8 |
| complex | `src/simd/complex.cr` | 6 | `avx512?` ×6 | 6 |
| quant | `src/simd/quant.cr` | 2 | `avx512_vnni?` ×1, `avx512?` ×1 | 6 |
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

### Size policies

TRIAGE P1-1's **Constraint** says Auto "restricts AVX-512 to L1-resident sizes"
and that an explicit request must bypass that size threshold. In the 12
ready-made domains no such cap exists (the audit re-ran this): Auto gates
AVX-512 on a *minimum* length only. B3 corrects TRIAGE.

Generated families (`compile_family`) have richer policies, decided at macro
time per graph (R1). An oracle that knows only predicates and tier order
mispredicts them:

| Policy | Graphs | Auto's behaviour | Source |
| --- | --- | --- | --- |
| AVX-512 upper bound, fixed | float sums | AVX-512 up to 8 KiB of input (2,048 `Float32`), AVX2 beyond | `avx512_bytes = 8192` |
| AVX-512 upper bound, cache | integer and float plain stores | AVX-512 while the call's data fits in L1 (`SIMD::CPU.l1d_bytes`), AVX2 beyond | `avx512_bound` |
| Early AVX-512 | float sums, dots and integer-converting stores; counts and searches | AVX-512 from 1, 4, or the masked-tail minimum (2 or 6 elements) | `float_early`, `match_early` |
| Lower detour | byte reductions and byte dots | SSE2/SSE4.1 below 128 elements (dots below 64 unless AVX512-VNNI runs them) | `byte_cut` |
| Lower detour above L1 | four-plane interleaving stores from plain sources | the 16-byte kernel once data exceeds L1 | `store4_narrow` |
| Scalar at every size | graphs reading one lane of 2- or 4-lane interleaved sources | Scalar | `sparse_lanes` |
| VNNI windows | byte dots | AVX512-VNNI from 28 elements (16 for u8×i8), AVX-VNNI from 128 | `vnni_zmm_min`, `vnni_ymm_min`, `vnni_min` |
| FMA floor | graphs with `mul_add_float` | the FMA kernel from 1 element (reductions) or 3 (stores) | `fma_min` |

All of these are speed policies (each comment cites the measurement), so D4
has explicit requests skip them.

```sh
grep -rnE 'avx512[a-z_]*\?[^#]*(<=|< )[^<]' src --include=*.cr | grep -v '<<'   # no output: no cap in ready-made domains
grep -nE 'avx512_bytes|avx512_bound|float_early|match_early|byte_cut|store4_narrow|sparse_lanes|vnni_(zmm|ymm)_min|fma_min' \
  src/simd/compiler/kernel_family/{20_tier_detect,30_emit_dispatch}.crfrag
```

### Explicit backends today

The four layers disagree, and several domains disagree with each other:

| Layer | `SSE2` | `SSE41` | `AVX2` | `AVX512` | `NEON` |
| --- | --- | --- | --- | --- | --- |
| 12 ready-made domains | promotes to SSSE3/SSE4.1/POPCNT/PCLMULQDQ/GFNI kernels in some domains, and to F16C (tier 3) in half_float | = `SSE2` (via `family`) | FMA and F16C when present; never AVX-VNNI (Quant) | = `AVX2` (P1-1) | BF16 (keeping Auto's `n >= 8` floor) and PMULL when present; never DotProd/I8MM (Quant, by documented contract) |
| Track 1 (`ops/*.cr`) | exact; SSSE3 in `find_any_nibble_*` | = `SSE2`: misses the SSSE3/SSE4.1 kernels Auto uses (`abs_wrapping`, `min`/`max`, `lookup16_zero`, Int32/UInt32 `mul`) | AVX2 kernels | = `AVX2` | NEON |
| `compile_family` (`docs/OPS.md`) | exact | `_sse41` if emitted | FMA when present; never VNNI | `_avx512_ext`/`_avx512_vnni`/`_avx512`, **the VNNI call unchecked (N1), and a counting kernel's POPCNT unchecked (R4)** | never DotProd/I8MM |

Explicit `SSE2` branches that today run a higher-tier kernel, counted as
`when .sse2?` branches whose body names a feature predicate outside a
`backend.auto?` guard (each Phase B PR re-derives its domain's sites exactly):
math 3, half_float 5 (F16C, tier 3), distances 3, compress 2, clmul 6,
base64 2, json 1, utf8 1, `ops/byte_search.cr` 2. Numeric's promotions are
guarded by `backend.auto?` (F6).

```sh
for f in src/simd/ops/*.cr src/simd/{math,norm,half_float,distances,linalg,compress,complex,quant,clmul,base64,json,utf8}.cr; do
  awk -v F="$f" '/when \.sse2\?/ { if (s && h) n++; s = 1; h = 0; next }
    s { if ($0 ~ /when \.|^    end/) { if (h) n++; s = 0; h = 0; next }
        if ($0 ~ /(ssse3|sse41|popcnt|pclmulqdq|f16c|fma|gfni|bmi2|avx2)\?/ && $0 !~ /backend\.auto\?/) h = 1 }
    END { if (s && h) n++; if (n) print F, n }' "$f"
done
grep -rn 'backend.auto? && CPU\.' src/simd/ops/           # Auto-only promotions in Track 1
grep -n 'arm_bf16?\|pmull?' src/simd/half_float.cr src/simd/clmul.cr | head
grep -n 'when .avx512?' -A8 src/simd/compiler/kernel_family/30_emit_dispatch.crfrag
grep -n 'never silently promote' docs/OPS.md
```

Helpers outside the `case` sites also select kernels: `SIMD.count_mask_bits`
(`src/simd/compress.cr`) calls `X86::Compress.count_mask_bits_popcnt` whenever
`CPU.popcnt?`, for every backend including `Scalar` (F7). B9 fixed it: the
helper takes the call's tier and reports its own event.

### Guard-page coverage

Two mechanisms run kernels against `PROT_NONE` pages: standalone tools
(`tools/{bit_ops,encoding,numeric}_guard_pages.cr`, backend list `[Auto] +
SIMD.supported_backends`) and guarded specs, each with its own hand-written
backend list (e.g. `spec/math_f64_spec.cr`: Auto, Scalar, AVX2, SSE2,
NEON). Neither passes `SSE41` or `AVX512`, so AVX-512 kernels are reached only
through Auto on AVX-512 hardware, above Auto's minimum length.

| Domain | Standalone tool | Guarded specs |
| --- | --- | --- |
| math | track4: `exp/log/sin/cos/sincos/tanh/sigmoid_f32` | `math_f64_spec.cr`, `ml_activations_spec.cr` |
| half_float | track4: FP16/BF16 `to_f32`, `from_f32`, `dot_f32`, `l2_squared_f32` | `fp16_arith_spec.cr`, `bf16_arith_spec.cr` |
| distances | track4: Hamming/Jaccard/Tanimoto bits, `hamming_bytes` | `float_distances_spec.cr` |
| complex | track4: even lengths `0..68` plus 128, 130, 256 | — |
| compress | track2 | — |
| clmul, base64, json, utf8 | track3 | — |
| norm | — | `norm_spec.cr` |
| linalg | — | `linalg_spec.cr` |
| quant | — (`neon_guard_pages.cr` runs only on Linux AArch64) | — |

Quant has no guard-page coverage on x86 at all.

```sh
grep -lE 'GuardArena|PROT_NONE|mprotect|guard_page|GuardPage' spec/*.cr
sed -n 1,12p tools/numeric_guard_pages.cr tools/encoding_guard_pages.cr
grep -n 'Backend::' spec/math_f64_spec.cr | head -6
grep -n 'flag?' tools/neon_guard_pages.cr | head -2
```

### Specs per domain

| Domain | Spec files |
| --- | --- |
| math | `math_spec.cr`, `math_f64_spec.cr`, `ml_activations_spec.cr` |
| norm | `norm_spec.cr` |
| half_float | `half_float_spec.cr`, `fp16_arith_spec.cr`, `bf16_arith_spec.cr` |
| distances | `distances_spec.cr`, `float_distances_spec.cr` |
| linalg | `linalg_spec.cr` |
| compress | `compress_expand_spec.cr` |
| complex | `complex_spec.cr` |
| quant | `quant_spec.cr` |
| clmul | `clmul_gfni_spec.cr` |
| base64 / json / utf8 | `base64_spec.cr` / `json_spec.cr` / `utf8_spec.cr` |

`node tools/remote_check.mjs avx512` runs every spec whose *text* mentions
AVX-512, as a **debug** build; `spec:FILE` and `suite` are debug too. A
check that cannot run reports SKIP (F9).

### Backend file anatomy

All 12 files open one module each (`SIMD::X86::<Domain>`, except `SIMD::Math`
for math and `SIMD::HalfFloatDetail` for half_float; `distances.cr` opens its
module twice). None contains `flag?`. Every consumer reaches them only through
its domain's dispatch file (`src/simd/<domain>.cr`, or `src/simd.cr` for
Track 1), so the `require` order is the same for every program.

| File | Lines | Cross-tier items noted while drafting (informal; A0's inventory replaces this) |
| --- | ---: | --- |
| `math.cr` | 4,283 | 4 top-level `{% %}` blocks |
| `half_float.cr` | 2,757 | two tables |
| `distances.cr` | 2,157 | `LUT_POPCNT_4BIT_32`, `MASK_0F_32`, `popcnt64_hw`, `hamming_bits_popcnt` |
| `linalg.cr` | 2,118 | none found |
| `norm.cr` | 1,758 | none found |
| `compress.cr` | 1,535 | 5 constants, 5 macro invocations |
| `complex.cr` | 983 | 8 sign/index tables |
| `quant.cr` | 981 | none found |
| `clmul.cr` | 709 | 7 constants |
| `base64.cr` | 552 | alphabets, decode LUTs, 4 table-building macros (2 AVX-512 shuffle builders, 2 decode-LUT builders) |
| `utf8.cr` | 372 | 3 constants |
| `json.cr` | 242 | 1 macro invocation |

Total 18,447 lines (the audit reproduced every count). Besides these 12,
`src/simd/backends/x86/` holds 18 smaller top-level files (45–398 lines, no
AVX-512), including the two tier entry files `sse2.cr` and `avx2.cr`.

Crystal allows the split: a module reopened in another file sees the first
file's `private` constants, `private` class methods and macros, provided the
defining file is required first (checked with a two-file program on Crystal
1.22.2; the base64 pilot re-proves it on real code).

Crystal's own parser can drive the move: `require "compiler/crystal/syntax"`
and `Crystal::Parser.parse` read `backends/x86/base64.cr` into 30 top-level
items with exact start and end lines (run during this revision, Crystal 1.22.2).

```sh
grep -c 'flag?' src/simd/backends/x86/{math,norm,half_float,distances,linalg,compress,complex,quant,clmul,base64,json,utf8}.cr   # all 0
grep -rn 'require "[^"]*backends/x86/' src examples spec tools --include=*.cr | grep -v '^src/simd/backends/'
wc -l src/simd/backends/x86/{math,norm,half_float,distances,linalg,compress,complex,quant,clmul,base64,json,utf8}.cr
```

### The IR identity gate (prototyped)

Run during drafting, on Crystal 1.22.1 / LLVM 23:

1. Two `--release --no-debug --emit llvm-ir` cross-builds
   (`--cross-compile --target x86_64-unknown-linux-gnu --mcpu x86-64`) of a
   small program using `simd/math` and `simd/base64`, from the same tree, were
   byte-identical.
2. The whole spec suite (one file requiring every `tools/spec-partitions.txt`
   entry, 180 MB of IR) was built from an unchanged tree and from a tree with
   base64's two AVX-512 kernels moved into a new
   `backends/x86/avx512/base64.cr`. The two were identical once two
   path-derived differences were normalised; the trees sat in different
   directories, which produced them (absolute spec paths in string constants,
   and the hash in macro temporaries, `%__temp_<hash>_1`). That building both
   at one path removes them is **untested**; A0 tests it.
3. Changing one register in one AVX-512 instruction produced a diff at that
   instruction.

None of these runs was reproduced by the audit; A0 repeats them as recorded
negative controls. Crystal compiles only reachable methods, so the gate proves
nothing about methods no spec calls.

**A0's dry run (Crystal 1.22.2, LLVM 15).** `tools/x86_backend_layout.cr`
split all 12 domains at once, on a local commit, and every split passed the
partition proof. `tools/ir_identity.mjs` built both trees at one path, 189 MB
of IR each in about 3 minutes: with constants following rule 5, the IR
differed only in constant order (above); with D2 rule 6 as revised, it was
**byte-identical**, with no normalisation. 25 of the 284 methods defined in
the moved files have no definition of their own in the IR. They are called
(e.g. `dot_f32_sse2` from `distances.cr`), but a release build inlines small
private methods into their callers, so the list cannot tell an inlined method
from one nothing instantiates; it stays informational.

### Checkers that read the x86 backend directory

`tools/check_vzeroupper_clobbers.py` (CI's "Check x86 vzeroupper and ymm
clobbers" step) collects `Path(t).glob("*.cr")`, which is not recursive.
Moving kernels into tier subdirectories would drop them from the check without
failing it (F8). The verify job's disassembly checks read the guard-tool
binaries, not the source tree.

```sh
grep -n 'glob' tools/check_vzeroupper_clobbers.py
grep -n 'vzeroupper' .github/workflows/ci.yml
```

### Hardware available

| Where | x86 execution | AVX-512 | Notes |
| --- | --- | --- | --- |
| Author's host (Apple M5 Pro, macOS 27.2) | **yes, under Rosetta, up to AVX2** (N2) | no | Runs the AArch64 suite natively and cross-compiles x86-64 IR. Under Rosetta, see below. |
| CI `ubuntu-latest` | yes | by chance | Some jobs land on AVX-512 machines (once with FP16, run 47733417558); every job prints `SIMD::CPU.features`. |
| CI `windows-2025`, `macos-15-intel` | yes | no | AVX2. |
| CI `macos-15` (M1), `ubuntu-24.04-arm` | — | — | AArch64: DotProd on M1; I8MM, BF16, SVE2 on the Linux runner. |
| Gemini sandbox via `tools/remote_check.mjs` | yes | yes | The only AVX-512 host (Q6). AMD EPYC 9B45 (Zen 5): AVX-512 with VBMI2, VNNI, BF16, VP2INTERSECT; **no AVX512-FP16**; 2 vCPU, 7.8 GiB; Crystal 1.22.3, LLVM 22.1.3. Each run needs the owner to hand over a bundle. |

**Rosetta (checked during this revision).** The official Crystal 1.22.2 macOS
build (installed by mise) is universal, and its embedded `libgc.a` and
`libpcre2-8.a` hold both x86_64 and arm64. Three details make x86 runs work:

1. `arch -x86_64` on the `crystal` binary itself (`mise which crystal`).
2. `CC="cc -arch x86_64"`: without it, `cc` links for arm64 and fails (the
   failure the audit hit). `--link-flags "-arch x86_64"` fixes a single build
   but not the specs that spawn their own `crystal build`; `CC` reaches those.
3. `ROSETTA_ADVERTISE_AVX=1`: without it Rosetta's CPUID stops at SSE4.2 and
   `SIMD::CPU.features` is `SSE2 | SSSE3 | SSE41 | POPCNT | PCLMULQDQ`; with it,
   `SSE2 | SSSE3 | SSE41 | AVX2 | POPCNT | FMA | BMI2 | PCLMULQDQ | F16C`, and
   `SIMD.supported_backends` includes `AVX2`.

The whole debug suite (`SIMD_SKIP_COMPILE_PROBES=1`) under Rosetta: 1,219
examples, 2 failures, spec run time 1:57 (warm cache). Both failures are N4:
`bitops_shifts_spec.cr:508`, and `norm_spec.cr:714`, whose child
process re-ran that spec under masks (its `-e matches` selected every spec
file's "matches" examples; it now reruns only its own file's). Without `CC`, five more examples (the
ones that spawn `crystal build`) failed to link. Rosetta gives no AVX-512, GFNI, VPCLMULQDQ or AVX-VNNI,
and it is a translator with at least one defect (N4): native x86 (CI, the
sandbox) stays the authority, and Rosetta results are development evidence.

```sh
CC="cc -arch x86_64" ROSETTA_ADVERTISE_AVX=1 SIMD_SKIP_COMPILE_PROBES=1 \
  CRYSTAL_CACHE_DIR="$TMPDIR/rosetta-cache" arch -x86_64 "$(mise which crystal)" spec
```

**CI time.** CI's `checkpoint` job took 58–72 minutes (runs 47734628416,
47742945857, 47751673408); the owner rejected that (Q10). Three PRs restructure
it ahead of this block (`tools/checkpoint-parallel-release`,
`tools/verify-parallel-suites`, `ci/shard-checkpoint`; run 47766306680, all
13 jobs green, the whole run in 12.4 minutes, its longest job
`checkpoint (release)` at 12.3). They landed on 2026-12-07 as PRs #24–#26
(`main` at `a2c1abd`). Its `gates` shard (`--except
verify,release,debug`) picks up any new checkpoint gate without a workflow
change.

## Decisions

### D1. Split the 12 domain files by tier, tier-first, with a pilot stop point

**Proposal.** For each of the 12 domains:

```
src/simd/backends/x86/<domain>.cr          shared: every constant (D2 rule 6), the macros they use, helpers used by more than one tier
src/simd/backends/x86/sse2/<domain>.cr     tier 1–2 kernels (SSE2, SSSE3, SSE4.1, legacy-encoded extensions)
src/simd/backends/x86/avx2/<domain>.cr     tier 3 kernels (VEX: AVX, AVX2, FMA, F16C, AVX-VNNI, VEX VPCLMULQDQ/GFNI)
src/simd/backends/x86/avx512/<domain>.cr   tier 4 kernels (any AVX-512 feature)
```

Every file reopens the same module as today; nothing is renamed.
`src/simd/<domain>.cr` requires the shared file first, then `sse2/`, `avx2/`,
`avx512/`, at the line where it required the old file. A domain with no kernels
in a tier gets no file for it.

**Why tier-first.** It matches both existing precedents: AArch64's
`arm/neon/<domain>.cr` and Track 1's `x86/sse2/numeric.cr` /
`x86/avx2/numeric.cr`. AVX-512 coverage becomes a directory listing, a reviewer
of an AVX-512 change sees only AVX-512 code, and the 4,283-line `math.cr`
becomes four files.

**Why it is worth it (Q1).** The owner asked for it, and the benefit (browsing,
review, per-tier ownership) is real now, while TECH_DEBT item 2's generator
exit is untriggered. "Cheap to prove" is not yet shown: A0 builds the tooling
and the base64 pilot measures it. **Stop point:** if the pilot needs a
hand edit the tool cannot express, or the IR gate needs any normalisation
beyond consistent hash renaming, stop and bring the measured cost to the owner
with the two cheaper alternatives below.

**Alternatives considered.**

- *Domain-first* (`x86/math/{shared,sse2,avx2,avx512}.cr`): keeps a domain's
  tiers together, but breaks the convention both other trees use.
- *Split only AVX-512 out*: about half the churn; leaves SSE and AVX2 mixed in
  a file named for neither. The fallback if the pilot stops.
- *Split each domain when it is next modified*: spreads the cost, but leaves
  the tree mixed indefinitely and repeats the tooling setup.
- *Leave the files whole*: zero churn; rejected because the owner asked.

**Costs accepted.** Fixing one op at every tier touches three files. `git blame`
needs `.git-blame-ignore-revs` (GitHub honours it) or `-C -C`. ARCHITECTURE's
"AVX-512 has no directory and no module" becomes "no module".

**Not split:** the 18 smaller x86 files.

### D2. Which folder an item goes in

Apply these rules in order. Only enabled features count toward the tier.
For example, `-avx` alone leaves an SSE2 kernel in `sse2/`.

1. Its `@[TargetFeature]` string names any `avx512*` feature → `avx512/`.
2. Its string names `avx`, `avx2`, `fma`, `f16c` or `avxvnni` (VEX encoding,
   including `vpclmulqdq` or `gfni` combined with `avx`/`avx2`) → `avx2/`.
3. Its string names only legacy-SSE features (`sse*`, `ssse3`, `pclmulqdq`,
   `popcnt`, `gfni` alone) → `sse2/`.
4. An annotated helper follows its annotation even when other tiers call it
   (an `+f16c` tail helper called from AVX-512 kernels goes to `avx2/`, and the
   AVX-512 file, required later, can call it).
5. A method with no annotation: its name's tier suffix decides (`_avx512*` →
   `avx512/`; `_avx2*`, `_fma`, `_avx_vnni` → `avx2/`; `_sse*`, `_ssse3` →
   `sse2/`; baseline SSE2 kernels carry no annotation). With no suffix, if
   every reference to it comes from items of one tier, it goes to that tier;
   otherwise the shared file.
6. Constants stay in the shared file, in their original order (revised in
   A0). Crystal initialises constants in `__crystal_main` in definition
   order, so moving one past another changes the program's startup code.
   A0 measured it: with constants following rule 5, splitting all 12 domains
   moved compress's SSSE3 tables ahead of its AVX2 tables, and the IR differed
   there and only there (the same globals and functions, reordered, and the
   initialisation block moved in `__crystal_main`). With constants shared, the
   same split gave byte-identical IR. The macros those constants use stay
   shared by rule 7's reference test.
7. A macro *definition* used by one tier moves there; used by more, it stays
   shared. A macro *invocation* goes where the methods it generates belong:
   the tool reads the `@[TargetFeature]` strings inside the macro body after
   substituting the invocation's literal arguments (`define_avx2_kernels(suffix,
   target_feat, use_fma)` passes its feature string as an argument). If the
   generated methods span tiers, or the tool cannot decide, it stops and asks
   for a reviewed exception entry in the tool. An invocation whose expansion
   has no `@[TargetFeature]` (the baseline SSE2 macros) goes by its macro's
   name, as in rule 5. A top-level `{% %}` block goes by the
   `@[TargetFeature]` strings inside it, else by the names of the defs it
   holds (A0 found both forms in math).

Comments directly above an item belong to it. A section banner (`# ====`
style) is checked by eye, since the base64 prototype showed a banner for the
AVX2 section sitting above the last AVX-512 kernel.

### D3. Phase A order: pilot small, then largest first

Base64 (pilot: tier-specific constants and four table-building macros; the
move was prototyped), json, utf8, then by size: math, half_float, distances, linalg,
norm, compress, complex, quant, clmul.

### D4. One rule for every explicit backend: a tier ceiling

The owner confirmed the shard has no users (Q4), so the plan fixes the
semantics rather than documenting today's inconsistencies.

**Tiers.** Each kernel belongs to the lowest tier whose allowed feature set
contains every feature it uses. The tiers are this project's own: they follow
the order of the x86-64 microarchitecture levels, but they are **not** the
psABI levels (F1). `CPU.supported?` checks less than a level requires, masks
produce feature sets no level describes, and the levels say nothing about
optional extensions; placing those by encoding is this project's choice.

| `Backend` | Tier | Kernels at this tier may also use | `supported?` requires |
| --- | ---: | --- | --- |
| `Scalar` | 0 | no handwritten kernel | — |
| `SSE2` | 1 | SSE2 | SSE2 |
| `SSE41` | 2 | SSE3, SSSE3, SSE4.1, SSE4.2, POPCNT; legacy-encoded PCLMULQDQ and GFNI | SSE2, SSSE3, SSE4.1 |
| `AVX2` | 3 | AVX, AVX2, FMA, F16C, BMI1, BMI2, LZCNT; AVX-VNNI; VEX-encoded VPCLMULQDQ and GFNI | AVX2 |
| `AVX512` | 4 | AVX-512 F/BW/DQ/VL/CD and every EVEX extension (VNNI, VBMI, VBMI2, VPOPCNTDQ/BITALG, BF16, FP16, VPCLMULQDQ, GFNI) | AVX-512 F/BW/DQ/VL, AVX2 |
| `NEON` | 1 (AArch64's only tier) | NEON, DotProd, I8MM, FP16, BF16, PMULL; SME and SME_F64F64 in gemm, SME2 in gemv_u8_i8_i32 and the 8-bit and float dot products (with SME_F64F64 for dot_f64) | NEON |

`Auto` is the highest tier of the architecture (4 on x86-64, 1 on AArch64).

**The rule.** A call with backend X runs, at any input length, the first rung
of the operation's dispatch ladder whose tier is at most X's and whose own CPU
predicate holds. Auto walks the same ladder with its size policies. The
tiers only cap; every rung keeps its own predicate, so a kernel never runs
without the features it needs, whatever the mask or CPU. A rung's predicate is
the kernel's **complete** feature requirement, not its tier's: a generated
AVX-512 counting kernel needs `avx512? && popcnt?` (R4), a VNNI kernel
`avx512_vnni?` (N1).

1. **The ceiling covers the whole call.** It applies to every handwritten
   kernel a call runs, including helpers such as `count_mask_bits` (F7).
   `Scalar` (tier 0) runs no handwritten kernel. The ceiling does not
   constrain code LLVM generates from plain Crystal for the consumer's target
   CPU; the baseline build (`--mcpu x86-64`) keeps that at SSE2.
2. **Explicit requests drop speed policies, not eligibility.** Every
   condition that exists for speed is ignored by an explicit request: length
   floors, length ceilings (the AVX-512 bounds of [Size policies](#size-policies)),
   and Auto-only detours to a lower tier or to Scalar. A condition that decides
   whether a kernel can handle the input (`!byte_class.ascii_digit?`, an input
   class) is kept. Every kernel must be safe at every length; the guard pages
   at every explicit tier check that (D7). One exception: rungs whose kernels
   no available machine can execute (AVX512-FP16, D9) keep Auto's length floor
   until verified.
3. **Validation is unchanged.** `validate!(X)` raises before argument checks
   when `supported?(X)` is false. A supported backend runs every operation;
   where an operation has no kernel at X's tier, a lower tier's runs. The
   trace (D8) and API.md's per-operation backend column show which.

**Why a ceiling, not exact base kernels.** The alternative ("an explicit
backend runs only its tier's base kernel, never an optional extension") is
what `compile_family` does for `AVX2` and `NEON` today, and it keeps base
kernels reachable without masks. But base64's, clmul's and Quant's AVX-512
kernels, the BF16 and FP16 kernels, and compress's 8- and 16-bit AVX-512 kernels
all need an extension; under exact base kernels, explicit `AVX512` would run
AVX2 code for all of them, which is the defect P1-1 records. Under the
ceiling, base kernels on extension-rich CPUs stay reachable through
`SIMD_DISABLE_FEATURES`, which CI and the checkpoint already run (x86 release
matrix: `avx512`, `vnni`, `fma`, `popcnt`, `ssse3`, `f16c,…`, the BF16/FP16
masks; AArch64 CI: `dotprod`, `i8mm`, `dotprod,i8mm`, `arm_bf16`, `pmull`).

**One rule everywhere.** It applies to the 12 domains, Track 1,
`compile_family` and NEON. What changes, all intended:

1. **`AVX512` runs AVX-512 kernels** wherever their predicate holds (P1-1);
   otherwise the best tier-3 rung.
2. **`SSE2` becomes exact.** The promotions listed under
   [Explicit backends today](#explicit-backends-today) move to the tier of
   the features they use: SSSE3, SSE4.1, POPCNT, PCLMULQDQ and legacy GFNI to
   `SSE41`; half_float's F16C arithmetic to `AVX2`. On a CPU with F16C but
   no AVX2 (Ivy Bridge), only Auto then runs those F16C kernels.
3. **`SSE41` gains its tier's kernels**, including Track 1's Auto-only SSSE3
   and SSE4.1 paths (`abs_wrapping`, `min`/`max`, `lookup16_zero`, Int32/UInt32
   `mul`), which today run SSE2 code or, for `lookup16_zero`, scalar.
4. **`AVX2` becomes uniform.** It keeps FMA and F16C, gains AVX-VNNI in Quant
   and `compile_family`, and loses length floors (the half-float F16C minimums;
   `count_byte_class`'s 4096-byte POPCNT threshold).
5. **`NEON` takes its extensions everywhere.** It gains DotProd and I8MM in
   Quant and `compile_family`, and its BF16 path loses the `n >= 8` floor.
   `docs/OPS.md`'s "never silently promote to … VNNI, or DotProd/I8MM" rule is
   rewritten. SME, added later for gemm, follows the same rule: explicit
   `NEON` runs it at every shape, `Auto` from measured shapes.
6. **Masks keep working.** Masking a feature removes it from every tier.

**Alternatives rejected.**

- *Exact base kernels* (above).
- *Real psABI bundles* (`supported?(AVX2)` requiring FMA, F16C, BMI1/2,
  LZCNT, MOVBE): `SIMD_DISABLE_FEATURES=fma` would then make explicit `AVX2`
  unsupported, removing the masks' way to step down within a tier; and the
  bundles still would not place the optional extensions.
- *Raise when the operation has no kernel at X's tier*: possible (an
  operation-capability check can run before argument checks; the first draft
  was wrong to say otherwise), but it makes "is X usable?" depend on the
  operation, and generic loops over backends would need per-operation
  knowledge. The trace makes the fallback visible instead.
- *Keep Auto's length floors for explicit requests*: makes explicit results
  size-dependent and leaves short-input paths of high tiers untested. Kept only
  for the FP16 exception.
- *A `Backend` value per extension*: explodes the enum; masks already do this.

**Behaviour change.** A caller passing an explicit backend may get a different
kernel after its domain converts. Integer and byte results must stay
bit-identical (specs compare them exactly against the scalar oracle). Float
results may differ within each spec's existing tolerance, because FMA and lane
count change rounding and accumulation order. Each domain's CHANGELOG entry
says what changed under **Changed**.

### D5. The rule is enforced by a spec with an independent oracle

`spec/explicit_tier_spec.cr` (split into partitions if it grows) holds, for
each converted operation, a **rung table written in the spec** from the site's
documented policy, never generated from the dispatch code. Proposal:

```crystal
OpRow.new(
  op: "Math.exp_f32",
  shape: :fall_through, # or :select_then_guard, with its short result
  rungs: [
    # suffix, tier, complete predicate (D4), block width W in elements,
    # Auto window (nil = unbounded), explicit floor (nil except D9's FP16
    # exception), auto_only (an Auto detour, skipped by explicit requests)
    Rung.new("avx512", 4, -> { SIMD::CPU.avx512? }, w: 16, auto_min: 16),
    Rung.new("avx2_fma", 3, -> { SIMD::CPU.fma? }, w: 8, auto_min: 8),
    # … every rung, in the dispatcher's order, Auto detours included
  ],
  call: ->(n : Int32, backend : SIMD::Backend) { … }, # eligible input of length n
)
```

**Expected selection**, computed by one function from the row, the length
`n`, the backend and the live CPU predicates (so every mask is covered). Let
`t` be the backend's tier (Auto: the architecture's top); candidates are the
rungs with tier ≤ `t` whose predicate holds, in table order:

- **Auto, fall-through:** the first candidate, detours included, whose Auto
  window contains `n`; otherwise `scalar`.
- **Auto, select-then-guard:** the first candidate regardless of `n`; if `n`
  is outside its window, the row's short result (Quant: `scalar`, because the
  scalar tail does everything).
- **Explicit:** the first candidate that is not `auto_only` and whose explicit
  floor, if any, is at most `n`; windows are ignored (D4.2); otherwise
  `scalar`.

**Lengths.** 0, 1, each rung's window edges (`min − 1`, `min`, `max`,
`max + 1`; runtime bounds such as `SIMD::CPU.l1d_bytes // bytes_per_element`
are evaluated at run time), and a long length of at least twice the largest
`W` and above every `min`. Both sides of every boundary are tested (R1).
An operation that returns before dispatch on empty input (math, B4) has
`selects_empty: false`: at length 0 the spec requires that the call emits no
event at all.

**Assertions**, for each backend in `[Auto] + explicit_backends` (D7) and each
length, with the call inside `SIMD::CPU.capture_dispatch { … }` (D8):

1. **Selection.** The `ran` of the event named by the row's `op` **equals**
   the expected kernel (a multi-pass operation has one row per pass, D8).
   Equality, not "at or below", so a regression to a lower tier fails (F4).
2. **Ceiling over the whole call.** Every event the call emits, helpers
   included (D8), names a kernel whose tier, from the spec's suffix→tier
   table, is at most the requested backend's. A suffix missing from that
   table fails the spec.
3. **Progress, only where measured.** If the selected event has a `done`
   (D8), it is at least `W` at the long length. Where `done` is `nil` the
   spec claims selection only; that the kernel's vector loop runs at the long
   length rests on its structure (`n // W ≥ 2` blocks), which the row cites
   and the reviewer checks against the kernel (R2).
4. **Scalar.** Explicit `Scalar` emits exactly one event, `scalar`, at every
   length (R3).

**Independence, and its limit.** The table restates each site's policy, so a
wrong table could pull the dispatcher toward it and change Auto (R1). Two
rules stop that: each domain PR runs its Auto rows against the **unconverted**
dispatcher (with only trace calls added) before converting, and they must pass
there ([Phase B step 2](#phase-b--per-domain-procedure)); and when an Auto row
disagrees with the dispatcher, today's dispatcher wins: fix the table, never
Auto, unless a separate PR changes Auto with its own measurement.

The spec asserts nothing about Auto relative to the explicit tiers, so feature
sets that are not nested (F16C with AVX2 masked; Ivy Bridge's F16C without
AVX2) are handled by construction.

**Negative controls**, each recorded in the PR that adds it: B1 feeds the
checker synthetic events (an over-tier helper event; a lower-tier primary),
and both must fail; the pilot (B3) swaps two rungs in the dispatcher and the
spec must fail; the compress PR drops the tier argument from
`count_mask_bits`, and the spec must fail at explicit `Scalar` and `SSE2` on
a POPCNT host (F7's helper).

**`compile_family` rows** (B2, B16): at least one row per policy in
[Size policies](#size-policies) and per generated kernel kind (`_sse41`,
`_avx512`, counting `_avx512`, `_avx512_ext`, `_avx512_vnni`, `_avx2_vnni`,
`_neon_dotprod`, `_neon_i8mm`), on graphs from the existing compiler fixtures,
each row stating its graph's policy facts.

No child processes and no compiles, so the CI cost is the examples' own run
time (F12).

### D6. Prove each Phase A move pure

1. **Partition proof** (replaces the line multiset; F5). The layout tool
   (Crystal, using `Crystal::Parser`) splits the original module body into
   top-level items, each a byte range that includes its annotations and the
   comment lines above it. It checks that the ranges tile the body exactly,
   that each output file is the original module opener, its items in their
   original relative order, and `end`, and that concatenating every item in
   original order reproduces the original body byte for byte, with one
   normalisation: `crystal tool format` re-aligns `=` across neighbouring
   constants and adds or removes blank lines, and a moved item's neighbours
   change, so an item may differ from the original in horizontal whitespace
   and blank lines only, and then only if it parses to the same syntax tree
   (so whitespace inside a literal cannot change). The check reports how many
   items are byte-identical and how many were re-spaced. It also fails on
   a `flag?` in a moved file (the gate builds one target), on two definitions
   with the same signature in the domain's files (redefinition order would
   then matter), on a macro invoked before its definition in the new
   `require` order, and on any token whose meaning depends on the file it
   sits in (`__FILE__`, `__DIR__`, `__LINE__`, `__END_LINE__`, `read_file`,
   `run`; none of the 12 files uses one today).
2. **IR identity, per commit** (F2). `tools/ir_identity.mjs COMMIT` checks
   out `COMMIT^` into a fixed scratch worktree path, writes a file requiring
   every spec partition, cross-builds release LLVM IR (`--cross-compile
   --target x86_64-unknown-linux-gnu --mcpu x86-64 --release --no-debug`),
   then checks out `COMMIT` **at the same path**, rebuilds, and compares. It
   refuses a merge commit or a commit whose tree equals its parent's, and
   prints both tree hashes and both IR SHA-256s. By default it normalises
   nothing; if a difference is only `__temp_<hash>_` names, a
   `--rename-temps` mode renames them consistently (the first distinct hash
   becomes `T1`, the next `T2`, …), never by deletion, and the report says so.
3. **Negative controls** (run once in A0, recorded in its PR): a docs-only
   commit gives identical IR with no normalisation (testing the same-path
   assumption); a one-register change differs; swapping the order of two
   same-signature definitions differs when the swap changes what the program
   computes. (Run in A0: all three as stated. A first version of the third,
   whose spec checked only `> 0` of a value that was 1 or 2, gave identical
   IR, correctly: the comparison folded to a constant, so both programs were
   the same.)
4. **Reachability, informational.** The tool lists the domain's defined
   methods with no definition of their own in the IR. A release build
   inlines small private methods into their callers, so the list cannot tell
   an inlined method from an unreached one; neither is compared directly, and
   both rely on the partition proof, on their callers' IR and on compilation.
5. **Clobber checker counts.** The recursive checker (A0) prints files and
   asm blocks checked; the block count before and after a move must match.

**What the evidence shows, and what it does not** (R5). Three kinds, none a
proof of equivalence on its own:

| Evidence | Shows | Does not cover |
| --- | --- | --- |
| Partition proof and its lints (structural) | Every byte of the old file is in exactly one new file, in original order within each; no file-dependent token, `flag?`, duplicate signature or use-before-definition macro | Whether the compiler gives the reordered text the same meaning; that is argued (same module, lexical lookup, definitions before use), not proven |
| IR identity (code generation, bounded) | The same LLVM IR for one compiler and LLVM version, one target (`x86_64-unknown-linux-gnu`, `--mcpu x86-64`), release flags, and the methods the spec suite instantiates | Methods nothing instantiates (Crystal type-checks a method only when it is called, so those are only parsed); other compilers, LLVM versions and targets; debug builds (their metadata names files and lines, so they must differ); a program that requires one domain on its own |
| Execution | Rosetta (R0) runs the moved SSE2–AVX2 kernels on each commit; CI and the remote run execute the rest on the stack tip | Intermediate commits on native x86, Windows, macOS x86-64 and debug x86 builds |

So each move also runs TRIAGE's verification-ladder rungs for a `require`-path
change: **Cross-arch** (`crystal build --no-codegen --target
x86_64-unknown-linux-gnu examples/demo.cr`) and **Consumer**
(`tools/verify_consumer.sh`), the latter under Rosetta (R0), so that its
consumer programs build and run as x86-64 and its standalone
`require "simd/<domain>"` programs type-check the x86 code (`--no-codegen`).
A0 adds the three standalone checks the consumer script lacks (N5).

**Alternatives rejected.** Disassembly comparison of the linked binary
(addresses shift; noisier than IR, though useful for instruction spot checks).
Spec runs alone (would miss a moved kernel no spec reaches).

### D7. Build the verification harness before converting any domain

- **One list of backends.** `explicit_backends` in `spec/spec_helper.cr`:
  every explicit backend `CPU.supported?` accepts, including `SSE41` and
  `AVX512`. The standalone guard tools (which do not load `spec_helper`) build
  the same list inline, `[Auto]` plus every explicit backend `CPU.supported?`
  accepts, from B0; before a domain converts, its exact tiers repeat family kernels
  (harmless, and the cost is measured, below).
- **Guarded specs switch per domain.** Each domain PR changes its guarded
  specs' hand-written backend lists to `[Auto] + explicit_backends`
  (`math_f64_spec.cr`, `ml_activations_spec.cr`,
  `fp16_arith_spec.cr`, `bf16_arith_spec.cr`,
  `float_distances_spec.cr`, `norm_spec.cr`,
  `linalg_spec.cr`). These already run on CI's x86 jobs, under the
  release mask matrix and remotely, so the planned standalone `track5` runner
  is dropped (F9, F12).
- **Every converted operation has guard coverage at every explicit tier.**
  Each domain PR lists its public operations against the tool or spec that
  guards them and adds guarded-spec cases where one is missing. Quant has none
  on x86 today, so B0 adds guarded cases to `quant_spec.cr` for
  `dot_u8_i8`, `dot_i8_i8`, `gemv_u8_i8_i32`, `quantize_sym_f32_to_i8` and
  `dequantize_sym_i8_to_f32`, at lengths `0..68` plus 127, 128, 129, 257.
- **Masks.** The Quant PR adds `avx512vnni` to the release matrix (`vnni`
  already masks both) so the AVX-VNNI rung runs on hosts with both; the
  matrix grows from 19 masks to 20, and one more release run lands on the
  `checkpoint (release)` shard, which the budget below covers.
- **Remote checks** (`tools/remote_check.mjs`, B0): a `--release` flag for
  `avx512`, `spec:` and `suite`; the report lists every requested check, and a
  SKIP counts as not run in the verdict.
- **CI budget.** B0 measures the `gates` shard before and after the guard tools
  gain exact tiers; the Quant PR measures `checkpoint (release)` with the 20th
  mask. Budget: the whole CI run's wall time stays at or below its value when
  the CI stack lands (12.4 minutes in run 47766306680) plus one release mask's
  run time. If a change would exceed it, split the work across another shard
  rather than drop tiers or masks.

### D8. P1-2 trace: a sink, one env token, per-site calls

**Proposal.** In `src/simd/runtime/cpu.cr`:

```crystal
# A dispatch event: which kernel a selection point chose for one call.
# `done` is the number of elements that kernel reported processing, or nil
# where its return value is not that count.
record DispatchEvent, op : String, n : Int32, requested : SIMD::Backend, ran : String, done : Int32?

alias DispatchSink = Proc(DispatchEvent, Nil)

# SIMD_TRACE_DISPATCH=1 installs a sink that prints one line per event on STDERR.
@@dispatch_sink : DispatchSink? = ENV["SIMD_TRACE_DISPATCH"]? == "1" ? print_sink : nil

def self.trace? : Bool
  !@@dispatch_sink.nil?
end

# :nodoc: Called by converted selection points, only when trace? is true.
def self.trace_dispatch(op : String, n : Int, requested : SIMD::Backend, ran : String, done : Int? = nil) : Nil

# :nodoc: Spec helper: records the events of the block instead of printing them.
# Not thread-safe; specs run on one fiber.
def self.capture_dispatch(& : ->) : Array(DispatchEvent)
```

A converted site (B3's pattern). The ladder is a yielding method that yields
the suffix of the kernel it is about to call; the public method checks
`trace?` before the ladder and, while a sink is installed, runs an out-of-line
copy that records the suffix and reports after the kernel returns:

```crystal
def self.valid?(input : Bytes, *, backend : Backend = Backend::Auto) : Bool
  CPU.validate!(backend)
  # … argument checks
  return valid_traced(input.to_unsafe, len, backend) if CPU.trace?
  valid_by_tier(input.to_unsafe, len, backend) { }
end

@[NoInline]
private def self.valid_traced(ptr : Pointer(UInt8), len : Int32, backend : Backend) : Bool
  ran = "scalar"
  valid = valid_by_tier(ptr, len, backend) { |kernel| ran = kernel }
  CPU.trace_dispatch("UTF8.valid?", len, backend, ran)
  valid
end

private def self.valid_by_tier(ptr : Pointer(UInt8), len : Int32, backend : Backend, &) : Bool
  # the converted ladder (Phase B step 2); each rung yields its suffix, then
  # calls its kernel; the scalar path yields nothing
end
```

A site whose kernels report `done` has its traced copy report and return
`done`, and the scalar tail after it is shared:
`done = SIMD::CPU.trace? ? exp_f32_traced(d, s, len, backend) : exp_f32_by_tier(d, s, len, backend) { }`.

A multi-pass operation checks `trace?` once per call, not once per pass: its
passes run in one yielding method, which yields each selection point's op,
kernel and `done` after it runs; the public method calls it with an empty
block, or through one out-of-line copy that reports each event (B4's
`softmax_f32`). With a check per pass, softmax's five cost 0.95 ns per call
at 16 elements on CI's Emerald Rapids runner (22.38 to 23.34 ns).

**Why out of line** (measured in B3, `UTF8.valid?` at `n = 16`): with the
report after the kernel in the same method, the kernel call is no longer a
tail call, and the method keeps `len`, `backend` and `ran` in callee-saved
registers on every call, traced or not (four extra pushes on x86-64). On CI's
runners that cost 1.25 ns per call on x86-64 (AMD EPYC 7763: 7.80 ns before
conversion, 9.05 after) and 0.24 ns on AArch64 (4.87 to 5.11 ns); 2 ns under
Rosetta. Two inline copies of the ladder behind one `trace?` check, and a
report before each kernel call, kept the pushes: LLVM saves the registers on
entry whenever the method can reach a trace call. With the out-of-line copy
the untraced path saves the same registers as before conversion (on x86-64
only the frame pointer, and every kernel call is a tail call): 7.80 ns on
x86-64 and 4.83 ns on AArch64. (The conversion alone
ran at 7.18 and 4.42 ns; the `trace?` check takes that gain back.) In B4, over
five CI runners (Ice Lake, Zen 3, Zen 4, AArch64) at 16 elements, the check
cost `exp_f32` 0 to 0.3 ns and the once-per-call `softmax_f32` 0 to 0.8 ns
(2.6% on Ice Lake, none on Zen 4 or AArch64). The conversion alone, with no
check, moved `exp_f32` by +1.1 ns on Zen 3 and `softmax_f32` by -0.6 ns:
code placement in an inlined benchmark loop moves timings by as much as the
check does.

In B5 (RMSNorm and LayerNorm at 4 to 1,024 elements; runs 47971305518,
47971802546 and 47972340102 on `scratch/b5-trace-bench`, which never lands;
Zen 3, 4 and 5, Emerald Rapids, Granite Rapids, Neoverse N2 and V3):

- **Without the check**, the converted code ran at 0.87 to 1.05 of `main`'s
  time.
- **With it**, the check cost:
  - x86-64 at 4 and 16 elements: at most 0.35 ns (0.9 ns on Emerald
    Rapids, measured only with the pointer build below), except on Zen 3
    (below);
  - N2: 0.65 to 1.7 ns at 4 elements (1.06 to 1.23 times `main`), up to 6%
    at 16, and at most 2% from 64;
  - V3: up to 0.8 ns at 4 elements, and nothing from 16.
- **Larger x86-64 differences were code placement.** On Zen 3, `layernorm_f64`
  took 1.14 times `main`'s time at 16 elements, 1.55 at 64 and 1.09 at
  1,024. A build that differs only in passing weight and bias as pointers
  (1.18 at 64) ran at 1.00 to 1.01 of `main` once every norm kernel's loop was
  aligned to 64 bytes in both builds. The x86-64 kernels are
  `@[TargetFeature]` functions that LLVM cannot inline, and their loops are
  unaligned, so their speed moves with where the linker puts them. That
  alignment alone moved `main` by 2 to 13% at 4 elements on Zen 3 and by -4%
  to +8% on Emerald Rapids, so it is a separate change, not part of B5.
- **Rejected:** an out-of-line untraced path cost 1.1 to 1.5 times `main` at
  4 to 16 elements on every CPU; passing weight and bias as pointers changed
  nothing beyond placement.

In B6 to B8 (FP16 and BF16, the distances and linalg at 4 to 1,024
elements; run 47982083642 on `scratch/b678-trace-bench-2`, which never
lands, on Zen 3, 4 and 5, Ice Lake, Neoverse N2 and V3):

- **Without the check**, the converted code ran at a median 1.00 of
  `main`'s time. Most cases fell between 0.78 and 1.20, and placement
  swings on Zen 3 and Ice Lake reached 0.67 to 1.47.
- **The check cost:**
  - x86-64: a median of 0.05 ns at 4 elements, at most 1.25 ns;
  - AArch64: a median of 0.42 ns at 4 elements, at most 0.63 ns;
  - from 64 elements, at most 1.10 times `main` outside Zen 3 and Ice Lake.

  The shortest calls feel it most, up to 1.29 times `main`: `SIMD.dot_f32`
  and `hamming_bytes` at 4 elements take 1 to 3 ns.
- **`gemv_f32` at k = 4** took 1.09 to 1.23 times `main`, most of it the
  converted code itself on x86-64 (1.11 to 1.20 without the check), on a
  6 to 8 ns call. From k = 16 it took at most 1.08 times. `gemm_f32` took at
  most 1.03 at every size.
- **The first gemv and gemm structure was rejected.** It traced the whole
  call and moved the loops into a method that both the inline path and the
  traced copy called. LLVM stopped inlining it: `gemv_f32` at k = 4 took 1.33
  to 1.66 times `main`, and `gemm_f32` at 16 took 1.25 on Granite Rapids
  (run 47981467262). Their traced copies now cover only the selection, which
  is enough because neither reports `done`.

The line format is `simd: <op> n=<n> backend=<requested> ran=<suffix>
done=<count or ->`, diagnostic and not a stable interface (the README says
so). `DispatchEvent` is a struct, so an event allocates nothing.

**What an event means** (R2):

- **`ran` is the selection**: the kernel the selection point called, or
  `scalar`. It says nothing about how much of the input that kernel handled.
- **`done` is reported only where it is measured**: where the kernel's
  return value is the number of elements it processed before the caller's
  scalar tail (math's `done = …_f32_avx512(d, s, len)` pattern). Everywhere
  else it is `nil`, printed `-`: kernels returning `Bool` (UTF-8 validation),
  an index (searches, `first_match`), a match count, a reduction value, or
  `Nil`. A `Nil` kernel does not report `n`, because it may handle a short
  input entirely in its own scalar tail (`fp16_to_f32_avx512` with `n = 1`
  runs no vector block).
- **One event per selection point a call passes through.** A multi-pass
  operation emits one per pass, named `<op>/<pass>`, in order. A helper that
  selects a kernel by CPU predicate (`count_mask_bits`) emits its own event.
  A selection inside a kernel that can only choose a kernel at or below that
  kernel's tier (`fp16_to_f32_avx512`'s `f16c_avx2?` tail) emits none: it
  cannot break the ceiling, and Phase B's inventory lists it. One that could
  choose a higher tier is converted as a helper.
- **Emitted after the kernel returns**, so `done` is known. An early exit
  inside the kernel (an invalid UTF-8 byte, a found match) still returns
  normally and still emits; the event does not say where the kernel stopped.

So the trace proves selection, at every point that selects, and progress only
where a kernel measures it. D5 builds its assertions on exactly that.

Cost when off: a class-variable load and a nil check per call, before the
ladder; `op` is a literal, so nothing allocates. Each domain PR checks it with
a release micro-benchmark of a short op (`n = 16`) before and after, natively
(NEON), under Rosetta, and on CI's x86-64 and AArch64 runners when the host is
loaded. Budget: within run-to-run noise; the numbers go in the PR (B3's: in
the `feat/explicit-tiers-utf8` PR).

Cover both architectures in each converted domain, so the same token serves
P2-B4 and the SME spike later.

**Alternatives rejected.** A hook inside `CPU.resolve` cannot see the per-op
extension choices, and most sites do not call it. A per-call `trace:` argument
would change every public signature. A compile-time flag would make the trace
unavailable in the binary being debugged. Printing-only (the first draft)
forced the spec to spawn a child per backend.

**A public op called per block.** JSON's Stage-1 runs the one-word
`SIMD.prefix_xor` on every 64-byte block. Through the public op that cost a
`trace?` check per block (1.01 to 1.09 times `main`'s time at 4 KiB on an M5
Pro) and, when tracing, one event per block. JSON instead selects the kernel
once per call through clmul's `:nodoc:` `prefix_xor_word_kernel` and reports
one `SIMD.prefix_xor` event per call (B14). A domain that runs another
domain's op per block does the same.

**B9 to B14's trace cost.** Run 47993379725 on `scratch/b914-trace-bench`
(never lands): release builds, `Auto`, 4 to 1,024 elements, medians of 11
interleaved rounds, on Zen 3, 4 and 5, Emerald Rapids, Granite Rapids and
Neoverse N2. Without the check the converted code took a median 1.00 of
`main`'s time (mostly 0.95 to 1.05). The check cost a median +0.18 ns per
call on x86-64 and +0.44 ns on AArch64 at 4 elements; from 64 elements the
90th percentile was 1.10 of `main`'s time, apart from placement swings on
Zen 3 and Emerald Rapids. Two structures were measured further:

- **Quant's dot products** went through the shared selector on their
  untraced path too, and took 1.2 to 1.5 times `main`'s time at 16 to 64
  bytes on x86-64. With each kernel's floor back in its branch, as before
  the conversion, 0.95 to 1.25 (run 47993995730); the rest is the check on
  2 to 4 ns calls.
- **Compress and expand** take 1.06 times `main`'s time on Neoverse N2 at
  1,024 8-bit elements. Tracing only their selection did not remove that
  (it followed the build, with or without the check) and cost 1.13 to 1.40
  at 4 to 64 elements on Zen 3 and Emerald Rapids (run 47995934775), so the
  yielding `_passes` structure stays.

**Named arguments drop `@[NoInline]`.** Crystal inlines a `@[NoInline]`
method at a call that passes named arguments or leaves defaults to fill in
(B15 confirmed it with a minimal program), so a traced copy takes its
arguments positionally. B15's tracers do; no earlier traced copy was
affected.

**Track 1 traces before it resolves (B15).** Track 1's calls take 1 to
3 ns, and neither earlier shape fits them. Reporting after the selection
(`trace_resolved(..., selected) if CPU.trace?`, B15's first version) keeps
`selected` alive across a call that returns: LLVM stops folding
`CPU.resolve` into the `case`, saves three more callee-saved pairs on arm64
and dispatches twice (+0.6 ns per call on x86-64 and +0.4 ns on AArch64 on
CI, run 48005998680). The whole-call copy instantiates the body twice, so
the NEON kernels and argument checks it calls gain a second caller and
LLVM stops inlining them (0.7 to 1.2 ns over the untraced build for `add`,
`min`, `abs_wrapping` and `count_byte_class`). So each Track 1 operation
calls `trace_resolve(op, n, backend, minimum) if CPU.trace?` after its
argument checks, just before its own `CPU.resolve`: the out-of-line tracer
resolves again and reports. Only the arguments cross the call, and the body
exists once. A kernel name that depends on more than the family comes from
a predicate the dispatch and its tracer share (`ssse3_rung?`,
`sse41_rung?`, `count_byte_class_popcnt?`, `shift_resolve`,
`fused_mask?`).

**A generated dispatcher keeps its checks outside the traced copy (B16).**
Since B2, `compile_family`'s dispatchers reported from the dispatcher
itself, so the untraced path kept the kernel's name and result alive across
the report (`Family.sum_f32` at 4 elements on x86-64: 15.34 ns on `main`,
12.92 with every check folded to `false`). They now use the whole-call copy:
the public method runs its argument checks, then `return
_simd_<name>_traced(...) if SIMD::CPU.trace?`, then the yielding ladder
`_simd_<name>_by_tier`. The checks stay out of both copies: inside,
`validate_family_buffers!` had two callers and LLVM stopped inlining it.
The kernels that can inline (the scalar projection, `_sse2`, plain
`_neon`) gain a second caller, and LLVM stopped inlining `sum_f32`'s, so
`compile_family` generates them `@[AlwaysInline]` (an internal
`_family_inline` option of `compile` and `compile_float` that only it
sets) and both copies inline them. Track 1's shape, one ladder and a
tracer before the kernel, saved four to six callee-saved registers on
every call here and lost on `dot_u8`.

**B15 and B16's trace cost.** Runs 48005998680, 48013269590 and
48017213749 on `scratch/b1516-trace-bench*` (never lands): release
builds, `Auto`, 4 to 64 elements, medians of 11 interleaved rounds, on
Zen 3, 4 and 5, Ice Lake, Emerald Rapids, Granite Rapids and Neoverse N2
and V3. On the final code (the third run), the check cost a median +0.24
ns per call on x86-64 and +0.33 ns on AArch64 for Track 1, and +0.25 and
+0.29 ns for `compile_family`; +0.27 to +0.34 ns at 4 elements; the 90th
percentile was +0.58 to +0.78 ns. Per cell it moves with placement: the
last two runs share Track 1's code, yet on the same Zen 4 part
`count_byte_class` at 4 bytes went from +1.44 to +0.32 ns and
`abs_wrapping` at 4 from +0.12 to +1.22. CI's disassembly (Crystal
1.22.3, LLVM 22.1.3) matches the design: a generated dispatcher's
untraced path is the untraced build's plus the sink compare and its
branch, and a Track 1 operation also keeps its arguments in callee-saved
registers across the tracer call (three pushes on x86-64, one `stp` pair
on arm64). The first versions (the first run) cost a median +0.62 ns on
x86-64 and +0.38 ns on AArch64 for Track 1, and up to 3.4 ns for
`compile_family`, whose `sum_f32` at 4 elements now takes 0.85 of
`main`'s time on x86-64.

### D9. AVX-512 evidence per stack tip

No hosted runner is sure to have AVX-512, so CI's `avx512` job runs it on
every push, natively on a runner that has every AVX-512 extension the
kernels use and under Intel SDE (below) on any other; the sandbox is the
only AVX-512 hardware on demand. Every Phase B stack therefore lands only
with a passing `avx512` job on its tip and a `tools/remote_check.mjs` report from the AVX-512 sandbox
for the **exact tip commit** (the bundle names its commit). Required, each
PASS (a SKIP fails the requirement):

- `avx512` (debug; both register files),
- `--release spec:<the converted domains' spec files>,spec/explicit_tier_spec.cr`,
- `checkpoint:guards:*`,
- `checkpoint:release` (the release mask matrix, 19 masks, 20 after the Quant
  PR, including the guarded specs).

The report covers the stack as a whole. The completion report says, for each
PR, whether its own commit or only a later tip ran on AVX-512 hardware; every
pushed commit runs the `avx512` job.

**AVX512-FP16** (F10). The sandbox lacks it, and CI hardware has it only by
chance. Two routes, chosen before the half_float PR:

- **Intel SDE** (Q12: the owner approved it on 2026-12-07; it is free for
  any use under the Intel Simplified Software License, and is downloaded where
  it runs, never committed). Acceptance test, first as a CI job on
  `ubuntu-latest` (no hand-off), else on the sandbox: run with an
  FP16-capable CPU model (Sapphire Rapids), confirm `SIMD::CPU.features` shows
  `AVX512FP16` (CPUID and XGETBV under SDE), run the FP16 specs and guarded
  specs, confirm a must-fault control still faults, and record the run time.
  If all pass, FP16 rungs follow D4 fully. If SDE also runs the AVX-512 specs
  in acceptable time, a CI job under SDE gives every stack tip deterministic
  AVX-512 coverage, and D9's sandbox requirement can be revisited.

  **Passed** (CI runs 47881859276 and 47887162146, on `ubuntu-latest` hosts
  with AVX2 only, Crystal `latest`, SDE 10.13.1 `-spr`). `SIMD::CPU.features`
  under SDE lists `AVX512FP16` with every other AVX-512 extension the kernels
  use (VNNI, VBMI, VBMI2, VPOPCNTDQ, CD, BF16) and GFNI and VPCLMULQDQ. The
  FP16 and half-float specs pass (27 examples, 57 s). The track4 guard
  runner's three must-fault controls fault (Crystal's handler, exit 11), then
  its 31,240 guarded assertions pass. Every spec that names AVX-512 passes
  (481 examples): 23 minutes in a debug build, 7 in release (plus 2 to
  build). Of the 23, 9.4 were `norm_spec`'s fallback-tier child
  rerunning every spec file's "matches" examples, a leak now fixed; alone
  that file takes 10 seconds. So **FP16 rungs follow D4 fully**, and CI
  gains the `avx512` job: on every push it runs those specs in release with
  both register files and in debug in two shards of about 7 minutes
  (`tools/avx512_specs.mjs`), and the seven guard runs with all their
  masks, each part within the rest of CI's time, under SDE unless its runner
  has every extension natively. What SDE does not replace is
  `checkpoint:release` (19 masks over the whole suite would take hours under
  emulation) and the check on real hardware; whether the sandbox report
  should keep its `avx512` and `checkpoint:guards:*` items is Q13.
- **Otherwise, an exception.** FP16 rungs keep Auto's length floor for explicit
  requests, so explicit `AVX512` runs FP16 kernels only at lengths Auto already
  runs them. The PR, the completion report and TRIAGE record FP16 explicit
  selection as verified by reading and by CI's occasional FP16 runner only.

### D12. SVE and SVE2: a second AArch64 tier

The owner's decisions (2026-12-07), after a survey found the one other
general Crystal SIMD shard has SVE/SVE2 backends and this one has none:

1. **`Backend::SVE`, tier 2 on AArch64.** It allows everything NEON's tier
   allows, plus SVE, SVE2 and SVE2's optional extensions; each kernel's
   predicate names what it needs (`sve?`, `sve2?`). `supported?(SVE)` is
   `sve?`: Linux reports it (HWCAP), macOS has no SVE (Apple implements SME,
   whose streaming SVE is the separate P2-B2 spike), and Windows waits for
   P2-B3. `Auto` on AArch64 becomes tier 2. Explicit `NEON` stays NEON-only;
   explicit `SVE` runs the best kernel at or below tier 2 whose predicate
   holds, an SVE kernel where one exists and NEON's otherwise (D4).
   `family(SVE)` is `NEON`, so unconverted dispatchers run NEON for it, as
   `AVX512` ran AVX2; `compile_family`'s `when .neon?` also takes `.sve?`.
   SVE2 is not a backend of its own: it is to SVE what VNNI is to AVX-512.
2. **Foundation and pilot now, then per domain.** S0 adds the backend and
   its verification, S1 a pilot with a measured go/no-go per operation;
   after that each Phase B domain PR adds SVE rungs where S1's method shows
   a gain.
3. **Test hosts.** CI's `ubuntu-24.04-arm` runners report SVE and SVE2 with
   128-bit vectors (a job gets a Neoverse N2 or a Neoverse V3), so
   `native-arm64` runs every spec at explicit `SVE` natively. The `sve` job runs other lengths under
   `qemu-aarch64 -cpu max`, as the `avx512` job uses Intel SDE:
   - the whole release suite at 256, 512 and 2048 bits, and natively at 128;
   - the whole debug suite at 2048 bits;
   - the explicit-tier oracle under the `sve2` and `sve` masks;
   - the AArch64 guard runners (`tools/run_neon_guards.mjs` and
     `tools/run_numeric_guards.mjs`, through `SIMD_GUARD_EXEC`) at each length.

   It runs the whole suite, not a list of files like
   `tools/avx512_specs.mjs`'s, because a domain spec reaches explicit `SVE`
   through `explicit_backends` without naming it. QEMU costs 2.4 times native
   in release (34 s against 14 s for the suite, in an arm64 container on the
   M5 Pro) and 8 times in debug (198 s against 25 s), hence debug at one
   length. Locally (no SVE on the M5 Pro), `tools/sve_spec.sh` runs specs in
   that container under QEMU at chosen lengths.

**Kernels.** Vector-length agnostic: `whilelt`-predicated loops with no
scalar tail, correct at every multiple of 128 bits up to 2048.
`@[TargetFeature("+sve")]` (or `"+sve2"`), every `z`/`p` register named in
the clobbers. Predicated loads do not fault on inactive lanes, so the guard
pages hold by construction; the AArch64 guard runners check it at each
length: R15 covers `compile_family` and quant, and Track 4 (Linux AArch64
since S1) covers math, half floats, distances and complex. In inline
assembly, write a register list with plain braces (`{z0.s}`): LLVM marks
dialect alternatives with `$(`, `$|` and `$)`, and reads `${` as an operand.

**Auto policy.** `Auto` takes an SVE rung only at lengths where it measured
faster than what `Auto` ran before, on both SVE CPUs CI's runners have had
(Neoverse N2 and V3, 128-bit vectors), alone and inside every operation that
runs it. At 128 bits SVE's arithmetic is NEON's width, so the gain has to
come from predicated tails, shorter code or instructions NEON lacks
(`MATCH`, `COMPACT`, `HISTCNT`, gathers, first-fault loads). Measure the
callers too: S1's SVE exp was faster than NEON from 3 elements alone, yet
softmax, which runs it between NEON passes over the same freshly written
elements, ran up to 1.9 times slower below 16. A kernel no length favours is
dropped, so explicit `SVE` never runs a kernel slower than NEON's; the
oracle's `Rung#explicit_only` is for one worth keeping explicit-only. Wider
hardware (Graviton3: 256-bit) is unmeasured until the owner provides one.

**S1 results** (release builds on CI's `ubuntu-24.04-arm`, medians of 9 to
11 interleaved rounds; runs 47953759340, 47958399039, 47959195016 and
47959838850 on `scratch/s1-sve-bench`, which never lands):

- **`exp_f32`: go.** The SVE kernel matches NEON's bit for bit, its last
  partial vector included, where NEON leaves 1-3 elements to libm. `Auto`
  takes it from 16 elements. Against `main` (run 47959838850, four N2
  jobs), `Auto` takes 0.75-0.82 of the time from 16 to 4,099 elements
  (9,259 to 7,618 ns at 4,096); on V3, SVE took 0.84-0.87 of NEON's time
  there (run 47959195016). Below 16 it runs what `main` ran, at 1.00-1.03 of
  the time: the added length test and code placement, up to 0.7 ns.
- **Softmax's max, sub, sum and scale passes: no-go.** Two SVE designs per
  pass, a `whilelt` every iteration (A) and a two-vector main loop with a
  `whilelt` tail (B), against NEON at 4,096 elements on N2: sum 924 and 964
  ns against 609; sub 472 and 383 against 309; scale 477 and 346 against 368;
  max 599 and 309 against 602, B only through its second accumulator, which
  NEON can use too. V3 ranked them the same. The kernels were dropped;
  softmax gains through its exp pass, which is exp's selection point:
  0.85-0.92 of `main`'s time from 16 elements on N2 (11,139 to 9,476 ns at
  4,096) and 0.87-0.93 on V3; below 16, 0.99-1.02.
- **NEON follow-ups the measurements found** (not SVE work; a later NEON
  tuning PR):
  1. `exp_f32_neon` reloads nine constants every iteration. Hoisting them
     made it 12% faster from 64 elements on N2 and 6% slower at 4.
  2. `softmax_max_f32_neon` has one accumulator; a second would halve its
     time at large lengths, as SVE design B did (309 against 602 ns at
     4,096).
  3. The NEON sub and scale kernels lose to LLVM's own vectorized loop
     (explicit `Scalar`) from 16 elements: sub 277 against 309 ns and scale
     247 against 368 at 4,096 on N2; 240 against 330 for both on V3.

**Per-domain outcomes.**

- **B5 (norm): no SVE rung, not measured.** Its passes have the two shapes
  S1 dropped. The sums (plain, of squares, centered) widen to `Float64` and
  accumulate, as softmax's sum pass does (SVE took 1.5 times NEON's time on
  N2); the scale and affine passes are elementwise, like softmax's sub and
  scale passes (SVE slower than NEON on N2). Explicit `SVE` runs the NEON
  kernels.
- **B6 (half_float): no SVE rung, not measured.** The reductions accumulate
  in `Float32`, the shape S1 dropped. The conversions and arithmetic are
  elementwise, but their NEON kernels finish up to 7 elements with software
  half-float conversion, so a `whilelt`-predicated tail is the one gain to
  measure (FP16 `to_f32`, `from_f32` and `add` at 1 to 64 elements with odd
  remainders, on N2 and V3). Measure a NEON alternative first: FEAT_FP16's
  native 8-lane arithmetic (`arm_fp16?` is detected but unused). Explicit
  `SVE` runs the NEON kernels.
- **B7 (distances): no SVE rung, not measured.** The float distances are
  accumulating loops, the shape S1 dropped (`cosine_similarity_f32` widens to
  `Float64`, as softmax's sum did). Two candidates are worth measuring:
  `hamming_bytes`, which SVE can do with a compare into a predicate and
  `CNTP` plus a `whilelt` tail, where NEON compares, accumulates and finishes
  in scalar code; and the popcount ladders' tails, where SVE's `CNT` with a
  predicated tail would replace up to 15 bytes of SWAR. Explicit `SVE` runs
  the NEON kernels.
- **B8 (linalg): no SVE rung, not measured.** axpy is elementwise, like
  softmax's scale pass, and gemv's kernels are dot-product reductions, like
  its sum pass: the shapes S1 dropped. gemm is the one candidate. Its NEON
  tiles are 4x4 and its `n % 4` edges fall to scalar code, so a predicated
  SVE edge might gain; a larger tile is NEON tuning too, and SME's `fmopa`
  (TRIAGE P2-B2) is the bigger prize. Explicit `SVE` runs the NEON kernels.
- **B9 (compress): no SVE rung, not measured.** SVE's `COMPACT` with `CNTP`
  and a `whilelt` tail could replace NEON's lookup tables for 32- and 64-bit
  `compress`, though the packed mask must first become a predicate and at 128
  bits NEON already moves 4 lanes per lookup: worth measuring at 1 to 64 and
  1,024 elements on N2 and V3. The 8- and 16-bit forms and `expand` need
  SVE2.2's `COMPACT` and `EXPAND`, which neither has. Explicit `SVE` runs the
  NEON kernels.
- **B10 (complex): no SVE rung, not measured.** `mul`, `mul_conj` and
  `magnitude_sq` are elementwise, like softmax's sub and scale passes. Their
  NEON kernels leave up to 3 complex values to scalar code, so a
  `whilelt`-predicated tail is the one gain to measure (`mul_f32` and
  `magnitude_sq_f32` at 1 to 16 values with odd remainders, on N2 and V3).
  FCMLA is a second idea, but FEAT_FCMA has an AdvSIMD form too, so try NEON
  first. Explicit `SVE` runs the NEON kernels.
- **B11 (quant): no SVE rung, not measured.** The dot products and gemv are
  reductions, and quantization is a max reduction plus an elementwise pass:
  the shapes S1 dropped. SVE's `sdot`/`udot` match NEON's at 128 bits, and
  SVE2 adds no mixed-sign dot product beyond I8MM's `usdot`. The one
  candidate is the dot products' scalar tails (up to 15 bytes), which a
  `whilelt` tail could absorb. Explicit `SVE` runs the NEON kernels, DotProd
  and I8MM included.
- **B12 (clmul): no SVE rung, not measured.** At 128 bits SVE2's
  `PMULLB`/`PMULLT` (which also need FEAT_SVE_PMULL128) fold no wider than
  NEON's `PMULL`. `gf2p8affine`'s `tbl` tables and `bit_reverse_bytes`'s
  `rbit` finish up to 15 bytes in scalar code, so a predicated tail is the
  one candidate (1 to 64 bytes on N2 and V3). Explicit `SVE` runs the NEON
  kernels.
- **B13 (base64): no SVE rung, not measured.** NEON's 48-byte and
  64-character kernels (`ld3`/`st4`, `ld4`/`st3`, a four-register `tbl`)
  leave up to 47 bytes or 63 characters, and all of a shorter input, to
  scalar code; SVE's one-register `tbl` (two with SVE2) cannot beat that
  lookup at 128 bits. The candidate is a predicated tail (`whilelt` with
  `ld3b`/`st4b`), measured against a NEON kernel with smaller blocks first.
  Explicit `SVE` runs the NEON kernels.
- **B14 (json): no SVE rung, not measured.** NEON classifies each 64-byte
  block with `tbl` nibble lookups and builds its bit masks with narrowing
  adds, because NEON has no movemask. SVE2's `MATCH` could test the
  structural and whitespace sets directly, and a predicate stores as a bit
  mask (16 bits per 128-bit vector), avoiding the movemask emulation: the
  one shape worth measuring (per-block cost at 64 to 4,096 bytes on N2 and
  V3). The fixed 64-byte block is not vector-length agnostic. Explicit `SVE`
  runs the NEON classifier.
- **B15 (Track 1): an SVE2 rung for the byte-set searches (built
  2026-12-09); the rest not measured.** `find_any2`, `find_any3` and
  `find_any_of` up to 16 unique needles run one SVE2 `MATCH` kernel
  (`backends/arm/sve/byte_search.cr`): explicit `SVE` at every length,
  `Auto` inside measured windows. Alone, the kernel beat NEON's at every
  length and needle count on N2 and V3 (spike run 48229027330,
  `tools/probes/sve/byte_search_spike.cr`), but through the public API three
  costs showed, each found by an A/B against `main`: a needle table built in
  memory per call (the first version took up to 3.5 times `main`'s time at
  1 byte, and passing the needles in two general registers instead brought
  that to 1.7, most likely a store-to-load forwarding stall gone); the
  kernel's setup before its first compare, so it now tests the first vector
  before anything else; and the SVE2 test itself, which, placed before the
  family `case`, added about ten instructions to every NEON call (1.1 to
  1.2 times `main`'s time outside the windows on N2), so it now sits inside the
  NEON branch (`n >= high`) and the Scalar branch (`n >= low`). An
  out-of-line SVE2 call still loses to NEON's inlined loop over one to four
  16-byte vectors, and to the scalar loop below 6 bytes, so with two to four
  needles `Auto` takes it from 6 to 15 bytes and from 96 (two), 80 (three)
  or 56 (four) bytes; with five to 16 from 4 bytes. Inside the windows it
  took 0.40-0.88 of `main`'s time from 6 to 15 bytes and 0.29-0.44 from
  4 KiB; outside them, where `Auto` runs `main`'s kernels, N2 read 0.96-1.08
  and V3 up to 1.26, partly code placement and partly `find_any2` and
  `find_any3` no longer being inlined into their callers
  (`docs/BENCHMARKS.md`). With more than 16 needles NEON's verified nibble
  kernel runs. The packed masks remain a candidate: an SVE byte predicate
  stored to memory is the library's LSB-first one-bit-per-byte format
  (`pack_mask`, `range_mask_packed`, `unpack_mask` and `select_mask_packed`
  with `ldr`/`str` of a predicate and `sel`, at 16 to 4,096 bytes). The
  single-byte scans (`find_byte`, `count_byte`, `first_non_ascii`,
  `first_mismatch`) are another: the spike's gain from 64 bytes came mostly
  from four vectors per iteration and the predicated tail, not from `MATCH`.
  Explicit `SVE` runs the NEON kernels for the rest of Track 1.
- **B16 (compile_family): no SVE rung.** `compile_family` emits no SVE
  kernels, and adding them means a new lowering backend. The one shape worth
  measuring is `count_match`/`any_match`, with a compare into a predicate,
  `CNTP` and a `whilelt` tail in place of NEON's movemask emulation. Explicit
  `SVE` runs the NEON kernels, DotProd and I8MM included.

### D10. Order

1. **R0, then Phase A** (A0, A1–A12), on the host with Rosetta.
2. **Phase B harness in parallel:** B0 (harness), B1 (trace), B2 (N1 and R4
   fix).
3. **Phase B domains after Phase A has landed:** B3 pilot (utf8: one site, a
   plain `avx512?` rung, guarded by the track3 tool), then math, norm,
   half_float, distances, linalg, compress, complex, quant, clmul, base64,
   json (TRIAGE's density order); then Track 1 (B15), `compile_family` and
   NEON (B16), and the final contract PR (B17).

### D11. Landing and evidence

Keep `main` linear: fast-forward it to a stack's tip once the tip's CI is green
(`git push origin <sha>:main`); GitHub records each PR as merged. Evidence per
commit, stated in each PR body:

- **Phase A:** on **each** commit, locally: the partition proof and its
  lints, the IR gate, the Cross-arch and Consumer rungs (the Consumer rung
  under Rosetta), the host AArch64 suite and the Rosetta x86 suite. CI on the
  stack tip adds native Linux, macOS and Windows x86-64, debug x86 builds and
  the release mask matrix. Those are **not** run on intermediate commits; the
  per-commit evidence makes a failure there unlikely but does not exclude it
  (D6's table says what each check misses). The completion report says so.
- **Phase B:** the host AArch64 suite and the Rosetta x86 suite on each
  commit; CI and the remote report on the stack tip. Intermediate Phase B
  commits are not independently run on native x86 or AVX-512; the completion
  report says so.

Branch protection is Q7, the owner's decision. Requiring CI checks on `main` is
compatible with this method: the pushed head is the tip CI ran on.

## Sequence

| # | PR | Needs | Verified on |
| --- | --- | --- | --- |
| R0 | `tools/rosetta-x86`: `tools/rosetta_x86.sh CMD…` (runs any command with a `crystal` shim first on `PATH` that execs the real compiler as x86-64 under Rosetta with `CC="cc -arch x86_64"`, `ROSETTA_ADVERTISE_AVX=1` and its own cache dir, so scripts such as `tools/verify_consumer.sh` run unchanged); `tools/rosetta_spec.sh` (`crystal spec` through it, with `SIMD_SKIP_COMPILE_PROBES=1`, passing through `SIMD_DISABLE_FEATURES` and spec arguments); a known-differences list (`tools/rosetta_known.txt`: spec location, reason, reproducer; N4 is the first entry) so a listed failure is reported as known and any other failure fails the run, and a listed example that passes is reported for removal; tries one guard tool under Rosetta and records whether guard pages work there; docs (ARCHITECTURE verification section) | — | host |
| A0 | `tools/backend-layout`: layout tool (`--plan`, `--apply`, `--check`, partition proof and its lints; Crystal); `tools/ir_identity.mjs` with its negative controls; recursive clobber checker with counts; standalone `require "simd/norm"`, `"simd/linalg"` and `"simd/quant"` checks in `tools/verify_consumer.sh` (N5); `.git-blame-ignore-revs`; layout lint in `tools/verify.sh` | R0 | host + Rosetta |
| A1–A12 | `refactor/x86-tiers-<domain>`, D3 order; stop point after A1 | A0, R0 | host (gates + Rosetta) + CI |
| B0 | `test/exact-tier-harness`: `explicit_backends`; guard tools take exact tiers (CI time measured); Quant guarded specs; `remote_check --release` and SKIP handling | — | host + Rosetta + CI + remote |
| B1 | `feat/trace-dispatch`: `DispatchEvent`, sink, token, `capture_dispatch`, `CPU.tier`, README; `spec/explicit_tier_spec.cr` with the suffix→tier table, the expected-selection function and the ceiling checker, its synthetic-event negative controls, and no operation yet; removes the stale `verify_r62` comment (N3) | — | host + Rosetta + CI |
| B2 | `fix/compile-family-explicit-predicates` (N1, R4; one defect: the explicit `AVX512` branch skips the rung's own predicate): explicit `AVX512` runs `_avx512_vnni` only when `avx512_vnni?` and a counting `_avx512` only when `popcnt?`, else the next rung down; a required-feature table for every generated kernel kind, written into `docs/OPS.md`; trace calls in the generated dispatcher; `compile_family` rows for the affected kernels in `explicit_tier_spec.cr`, which fail before the fix under the release matrix's existing `vnni` and `popcnt` masks on an AVX-512 host; TRIAGE entry | B1 | host + Rosetta + CI + remote |
| B3 | `feat/explicit-tiers-utf8` (Phase B pilot: negative control, trace cost) | A12, B0, B1 | all, + remote |
| B4–B14 | `feat/explicit-tiers-<domain>`, D10 order | B3 | all, + remote per stack (D9) |
| B15 | `feat/explicit-tiers-track1`: `ops/numeric.cr`, `ops/byte_search.cr`, `ops/lookup.cr`, `ops/packed_integer.cr`, and any other `ops/` site the inventory finds | B3 | host + Rosetta + CI |
| B16 | `feat/explicit-tiers-compile-family`: explicit `AVX2` takes AVX-VNNI, explicit `NEON` takes DotProd/I8MM; `docs/OPS.md` rule rewritten | B2 | host + Rosetta + CI + remote |
| S0 | `feat/sve-backend` (D12): `Backend::SVE` (tier 2, family `NEON`, `supported?` is `sve?`, `Auto`'s top tier on AArch64 becomes 2); `compile_family` and Track 1 route `SVE` as `NEON`; `explicit_backends` and the guard tools gain it; the oracle's `explicit_only` rungs and `sve`/`sve2` suffixes; `tools/sve_spec.sh` (Docker + QEMU at chosen lengths); `run_neon_guards.mjs` honours `SIMD_GUARD_EXEC` and masks `sve2` and `sve`; a CI `sve` job (the whole suite natively and under QEMU at 256, 512 and 2048 bits, the oracle under the SVE masks, the AArch64 guard runner at each length); docs | B4 | host + Rosetta + local QEMU + CI |
| S1 | `feat/sve-pilot` (D12): an SVE kernel for `Math.exp_f32` (go: `Auto` from 16 elements) and, measured and dropped, SVE kernels for softmax's four `f32` passes; `tools/numeric_guard_pages.cr` and its runner on Linux AArch64, run natively by `native-arm64` and under QEMU by the `sve` job at each length; the Track 4 ARM64 probe runs `SVE` and softmax; the disassembly gate decodes SVE and counts z8-z15 as callee-saved; benchmarks on CI's N2 and V3 runners and the go/no-go recorded in D12 | S0 | host + Rosetta + local QEMU + CI (native + QEMU) |
| B17 | `refactor/explicit-backends-final` (F13): `supported_backends` lists every supported explicit backend (its doc comment and `tier_selection_spec.cr` rewritten); `CPU.resolve`'s `exact:` and `Backend#family` removed if nothing uses them; API.md states D4's rule and tier table; TRIAGE P1-1/P1-2 deleted; TECH_DEBT item 3 retired | B3–B16 | host + Rosetta + CI |

## Phase A — per-domain procedure

For domain `D`, on a branch from the previous PR:

1. `crystal run tools/x86_backend_layout.cr -- --plan D` prints every
   top-level item of `src/simd/backends/x86/D.cr` with its byte range and
   destination under D2. Read it; fix a misclassification by changing the rule
   or adding a reviewed exception to the tool, never by hand.
2. `… --apply D` writes the shared and tier files and replaces the old
   `require` in `src/simd/D.cr` with the new ones, in order shared, `sse2`,
   `avx2`, `avx512`.
3. Check section banners by eye (D2); move a misplaced banner by hand, then
   re-run `--check` (the partition proof treats a banner as part of an item,
   so a hand move must keep the tiling).
4. `crystal tool format src/simd/backends/x86 src/simd/D.cr`, then
   `crystal tool format --check src spec examples tools`.
5. `… --check` (layout lint and partition proof) and
   `python3 tools/check_vzeroupper_clobbers.py` (record the block count;
   it must equal the parent's).
6. Docs in the same commit: `docs/ARCHITECTURE.md` (the layout tables and the
   AVX-512 paragraph), `docs/TRIAGE.md` P1-1 table paths, `docs/TECH_DEBT.md`
   item 2's `math.cr` line count when math moves; CHANGELOG `[Unreleased]` →
   **Changed**: "x86-64 `<domain>` backend split by tier into
   `backends/x86/{sse2,avx2,avx512}/<domain>.cr`; no code changed (LLVM IR
   identical)."
7. **Commit.** Then `node tools/ir_identity.mjs HEAD` → must print the two tree
   hashes and `IR IDENTICAL` (and the unreached-method list, informational).
8. `crystal spec` on the host (AArch64; shows the new `require` lines did not
   break that build), `tools/rosetta_spec.sh` (executes the moved SSE2–AVX2
   kernels), the Cross-arch rung (`crystal build --no-codegen --target
   x86_64-unknown-linux-gnu examples/demo.cr`) and
   `tools/rosetta_x86.sh bash tools/verify_consumer.sh` (the standalone
   `require "simd/D"` program, among others, built as x86-64; D6).
9. Add the previous Phase A commit's hash to `.git-blame-ignore-revs` (a
   commit cannot contain its own; F14). The last one goes in B3.
10. Push; after a rebase, re-run steps 5, 7 and 8 on the rebased commit. Land
    per D11.

**After A1 (base64):** apply the D1 stop point.

**Done when** all 12 domains are split, the layout lint runs in `verify.sh`,
the clobber checker reports the same block total as before A1, and
ARCHITECTURE describes the new layout.

## Phase B — per-domain procedure

For domain `D`, after A12, B0 and B1:

1. **Inventory.** List every selection point a public operation of `D` passes
   through: its dispatch sites in `src/simd/D.cr`, the helpers they call, and
   selections inside kernels. For each, list every `SIMD::CPU.*?` predicate
   and every length or input condition, and classify each by the form table
   in step 2. The list goes in the PR body.
2. **Instrument, check Auto, then convert.**
   1. **Instrument only.** Assign `ran` (and `done` where D8 allows) in every
      branch of today's code and add the trace calls; change no condition.
   2. **Check Auto against today's code.** Add the domain's rows to
      `spec/explicit_tier_spec.cr` (step 4) and run their Auto rows on the
      host and under Rosetta, unmasked and with `SIMD_DISABLE_FEATURES=avx2`,
      `ssse3` and `all`. They must pass before any condition changes; a
      failure means the table is wrong (D5). Record the run in the PR body.
   3. **Convert by substitution, keeping each site's shape** (F3, R3). Let
      `t = SIMD::CPU.tier(backend)` and `exact = !backend.auto?`. Starting
      from today's Auto code, change each condition according to its form:

   | # | Form in today's Auto code | Example | Edit |
   | ---: | --- | --- | --- |
   | 1 | Positive predicate guarding a tier-T kernel | `CPU.avx512?` | `t >= T && CPU.avx512?` |
   | 2 | A rung for a tier-T kernel with no predicate | a NEON rung `if len >= 16` | `t >= T && …` |
   | 3 | Speed floor | `len >= k` | `(exact \|\| len >= k)` |
   | 4 | Speed ceiling | `n <= SIMD::CPU.l1d_bytes // 4` | `(exact \|\| n <= …)` |
   | 5 | Auto-only detour to a lower tier or Scalar | `backend.auto? && n < byte_cut` → SSE; `sparse_lanes` → Scalar; `store4_narrow` | unchanged: it stays Auto-only, so explicit requests skip it |
   | 6 | Auto-only promotion to a higher tier | `backend.auto? && SIMD::CPU.avx512?` inside `when .avx2?` | `t >= T && SIMD::CPU.avx512?` |
   | 7 | Eligibility condition | `!byte_class.ascii_digit?` | unchanged |
   | 8 | Negated support predicate that selects a lower tier | Quant AArch64: `if !supported?(NEON)` → `TIER_SCALAR` | `if t < T \|\| !supported?(NEON)` (a scalar short-circuit) |
   | 9 | Unconditional fallback to a tier-T kernel | Quant AArch64: final `else TIER_NEON` | unchanged when a form-8 short-circuit precedes it; otherwise guard it with `t >= T` and add a scalar `else` |
   | 10 | Select-then-guard | Quant `resolve_dot_tier`, then `if len >= 64` | the selector gets forms 1, 6, 8, 9; the guard gets form 3 |
   | 11 | `CPU.resolve` site | Track 1, `compile_family` | Auto keeps calling it; each exact-tier `when` branch merges into its family's (`when .avx2?, .avx512?`), whose body gets forms 1–6 |
   | 12 | Helper that selects a kernel | `count_mask_bits` | takes `t`; its rungs get form 1; it emits its own event (D8) |
   | 13 | Selection inside a kernel | `fp16_to_f32_avx512`'s tail calls `fp16_to_f32_avx2_f16c` if `f16c_avx2?` | unchanged if it can only reach its kernel's tier or lower (listed in the inventory); otherwise form 12 |
   | 14 | Empty-input return after a helper's selection | compress's `return 0 if src.size == 0` after `count_mask_bits` | move the return ahead of the helper when validation has already made the helper's input empty: the helper's result is fixed at 0 there, so Auto's results and errors are unchanged |

   Then delete the explicit `when` branches of `case backend.family`, so
   every backend walks the converted Auto code.

   **A form not in the table stops the PR**: add it here with its edit and
   the argument that Auto is unchanged, in the same PR, for review.

   **Why Auto cannot change.** For Auto, `t` is the architecture's top tier
   and `exact` is false: forms 1, 2 and 6 reduce to today's conditions, 3 and
   4 to today's thresholds, 8's `t < T` is false, and 5, 7, 9 and 13 are
   untouched; form 11 never receives an exact tier from Auto's `resolve`. The
   reviewer checks that every changed condition has one of these forms, and
   step 2.2's Auto rows re-run after conversion.

   **Why Scalar runs no kernel.** For `Scalar`, `t = 0`: forms 1, 2 and 6 are
   false, form 8 short-circuits, form 9 is guarded, helpers receive `t = 0`,
   and a kernel's inner selection (form 13) never runs. D5's Scalar assertion
   checks it at every length.

   Abridged example (math `define_unary_public`, a fall-through site):

   ```crystal
   # The ladder, in D8's pattern: the public method calls it with `{ }`, its
   # out-of-line traced copy with `{ |kernel| ran = kernel }`.
   private def self.{{name.id}}_f32_by_tier(d, s, len, backend, &) : Int32
     {% if flag?(:x86_64) %}
       t = SIMD::CPU.tier(backend)
       exact = !backend.auto?
       if t >= 4 && SIMD::CPU.avx512? && (exact || len >= 16)
         yield "avx512"
         {{name.id}}_f32_avx512(d, s, len)
       elsif t >= 3 && SIMD::CPU.fma? && (exact || len >= 8)
         yield "avx2_fma"
         {{name.id}}_f32_avx2_fma(d, s, len)
       # … each remaining rung of today's Auto ladder, edited the same way
       else
         0
       end
     {% elsif flag?(:aarch64) %}
       # NEON rungs edited the same way (t is 0 for Scalar, 1 otherwise)
     {% end %}
   end
   ```

3. **Specs**, in the domain's existing spec files, for each converted operation
   and each backend in `[Auto] + explicit_backends`: compare against the scalar
   oracle at lengths `0..(2 * lanes + 1)` and one large length, with the
   tolerance the file already uses. For a backend the host lacks, assert
   `expect_raises(ArgumentError)`. Switch the domain's guarded specs to the
   shared list (D7), and add guard coverage for any operation without it.
4. **Oracle rows** (D5), written in step 2.2: the domain's rows in
   `spec/explicit_tier_spec.cr`, covering every selection point the
   inventory found. After conversion every row passes, Auto and explicit.
5. **Docs**: `docs/API.md`, the domain's backend column (which tier runs for
   each explicit backend); `docs/TRIAGE.md`, the domain's P1-1 row removed;
   CHANGELOG **Changed**, listing only what changed for that domain.
6. **Verify**: host suite (AArch64); `tools/rosetta_spec.sh`, unmasked and
   with `SIMD_DISABLE_FEATURES=avx2`, `ssse3`, `all`; CI; the D9 report for the
   stack.

**Done when** (TRIAGE P1-1 and P1-2, generalised by D4): in all 12 domains,
Track 1 and `compile_family`, every explicit backend follows D4, shown by
`spec/explicit_tier_spec.cr` on the AVX-512 sandbox, CI's x86 and AArch64
runners and under Rosetta; N1 and R4 are fixed; each converted selection point reports its kernel
under `SIMD_TRACE_DISPATCH=1`; API.md states the rule and the tier table; the
README documents the token next to `SIMD_DISABLE_FEATURES`; the FP16 route
(D9) is recorded; TECH_DEBT item 3 is retired.

## Verification matrix

| Check | Host (AArch64) | Host, Rosetta (x86 up to AVX2) | CI x86 (AVX2 hardware; the `avx512` job) | Remote AVX-512 |
| --- | --- | --- | --- | --- |
| Partition proof, IR identity (Phase A) | yes | — | — | — |
| Layout lint, clobber checker | yes | — | yes | — |
| Consumer rung, standalone requires (D6) | AArch64 code only | yes (x86-64 build) | yes | — |
| AArch64 suite, masked and unmasked | yes | — | arm64 jobs | — |
| x86 suite, debug | compile only | yes (SSE2–AVX2) | yes | `avx512` |
| x86 suite, release, mask matrix (19; 20 after Quant) | — | — | `checkpoint (release)` | `checkpoint:release` |
| AVX-512 kernels executed | no | no | every push, `avx512` job (under SDE unless the runner has them; FP16 included) | yes (no FP16) |
| Guard pages at exact tiers | guarded specs (AArch64) | guarded specs only; the standalone guard tools require Linux (R0) | up to AVX2; AVX-512 in the `avx512` job | `checkpoint:guards:*` |
| Explicit-tier oracle (D5) | NEON | SSE2–AVX2 | AVX2; AVX-512 in the `avx512` job | AVX-512 |

## Risks

| Risk | Likelihood | Mitigation |
| --- | --- | --- |
| A kernel misclassified into the wrong tier folder | medium | Layout lint (D2); placement has no codegen effect, so the IR gate cannot see it |
| A kernel is unsafe below one vector once explicit requests drop length floors | low–medium | Guard pages at every explicit tier before each domain converts (D7); a failure is fixed in its own PR first |
| A substitution edit changes Auto | low | Every changed condition has one of the table's forms (Phase B step 2); the Auto rows pass on the unconverted code first and again after, at both sides of every boundary, under every mask |
| The rung table misstates a policy | medium | Its Auto rows must pass against today's dispatcher before conversion; on disagreement the dispatcher wins (D5) |
| A dispatch site has a control-flow form the table lacks | medium | The PR stops and adds the form with its Auto argument (Phase B step 2) |
| A generated kernel needs a feature its explicit rung does not check (as N1, R4) | low after B2 | B2's required-feature table; `compile_family` rows under the release matrix's masks |
| Float specs fail at explicit `AVX512` because their tolerance assumed AVX2 accumulation order | medium | Use the tolerance already used for Auto on AVX-512 hosts; widen only with a stated reason |
| Rosetta mistranslates or differs from native x86 | observed once (N4) | Rosetta is development evidence; CI and the sandbox stay the authority. A Rosetta-only failure gets a minimal reproducer and a `tools/rosetta_known.txt` entry only after native x86 passes the same example; a known entry hides that whole example under Rosetta, so native CI must stay green on it |
| Remote sandbox unavailable or slow | medium | One run per stack tip (D9); the checkpoint subset took ~53 minutes on 2 vCPU |
| No AVX512-FP16 hardware on demand | high | D9: the SDE route (approved, Q12), which passed its acceptance test; CI's `avx512` job runs FP16 kernels on every push |
| Trace call sites add overhead | low | Measured in B3 against a budget (D8) |
| The guard tools' exact tiers lengthen CI | medium | Measured in B0 against the budget (D7) |
| IR gate false difference | low | Same path; consistent renaming only; negative controls in A0 |

## Failure handling

- **IR gate reports a difference:** do not land. Find the first differing
  function; if it is path- or hash-derived, fix the tool and re-run its
  negative controls; otherwise the move changed code. Fix the move.
- **Partition proof fails:** the tool or a hand edit broke the tiling; fix the
  cause, never the check.
- **Layout lint and D2 disagree:** stop, decide the rule, update D2 here; no
  silent exception.
- **A guard or parity check fails at an explicit tier:** a kernel bug the old
  dispatch hid. Fix it in its own PR before the domain converts, with a
  regression case.
- **The oracle disagrees with the dispatcher:** for an Auto row, today's
  dispatcher wins: fix the table (D5). For an explicit row, decide which is
  wrong from D4, fix that one, and say which in the PR.
- **Remote run fails for infrastructure reasons:** rerun; if it fails twice,
  land Phase A work only and leave Phase B PRs open.
- **CI red on an unrelated job:** follow TRIAGE's known-red procedure.

## Bookkeeping

Per PR, as listed in each procedure, plus:

- `docs/ARCHITECTURE.md`: "Backend Directory Layout" (rows for `x86/avx512/`
  and the other tiers), the arch-guarded layout table, the "AVX-512 has no
  directory and no module" paragraph, the verification section (IR gate,
  partition proof, layout lint, Rosetta runner).
- `docs/TRIAGE.md`: P1-1 paths after each A-PR; rows removed after each
  B-PR; the L1 constraint corrected in B3; N1 recorded and closed in B2;
  P1-1/P1-2 deleted in B17.
- `docs/TECH_DEBT.md`: item 2's line count; item 3 retired in B17.
- `docs/OPS.md`: the generated kernels' required-feature table (B2); the
  `compile_family` explicit-backend rules (B16).
- `docs/API.md`: per-domain backend columns (B3–B15); the rule, the tier table
  and `supported_backends` (B17).
- `README.md`: `SIMD_TRACE_DISPATCH` beside `SIMD_DISABLE_FEATURES` (B1).
- `src/simd/core.cr`, `src/simd/runtime/cpu.cr`: the `supported_backends` and
  `CPU.resolve` doc comments (B17).
- `tools/spec-partitions.txt`: any new spec file (the inventory check enforces it).
- `.github/workflows/ci.yml`: only if B0's measurement requires moving guard
  steps between shards.

## Later blocks

Ordered by the author's recommendation; each becomes its own plan.

1. **x86-64 benchmarks (TRIAGE P2).** Needs Phase B, so tiers can be compared
   per call. Run `examples/benchmark_x86.cr` with explicit `AVX2` and `AVX512`
   on one machine, with the environment header `docs/BENCHMARKS.md` uses. A
   2-vCPU sandbox gives ratios, not absolute numbers: report the median of
   several runs and the spread. Rosetta numbers are not x86 performance and are
   not recorded.
2. **P2-B4: biased `sdot` for `dot_u8_i8`/`gemv_u8_i8_i32` on DotProd-only
   chips.** `u ^ 0x80` reinterpreted as `Int8` is `u - 128`, so
   `sum(u * b) = sdot(u ^ 0x80, b) + 128 * sum(b)`, exact in wrapping `Int32`
   arithmetic. `sum(b)` comes from `sdot(b, ones)`; for `gemv`, `128 * sum(x)`
   is computed once per call. Verify bit-exact against the scalar oracle at
   extremes (`u = 255`, `b = -128`), lengths `0..67` and large, with `i8mm`
   masked on `ubuntu-24.04-arm` and natively on `macos-15` (M1). Done when
   `Auto` is at least as fast as `Scalar` at every size.
3. **P2-B3: AArch64 feature detection on Windows.** Bind
   `IsProcessorFeaturePresent` and map 43 → DotProd, 66 → I8MM, 67 → FP16,
   68 → BF16, 46/47 → SVE/SVE2, and 30 → PMULL. Microsoft documents 30 as the
   ARMv8 crypto instructions with AES, SHA1 and SHA2 as examples; Rust's
   `std_detect` maps it to AES, PMULL and SHA2 (Q8). Flags 46 and up exist from
   Windows 11 24H2 / Server 2025; older Windows returns 0, leaving the feature
   off. Add a `windows-11-arm` CI job (Q9).
4. **P2-B2: SME/SME2 spike.** As TRIAGE describes; uses B1's trace.
   Time-boxed; the outcome is a measurement. Done 2026-12-08: positive, and
   TRIAGE P2-B2 listed what an SME tier for `gemm_f32` needed. Built
   2026-12-09 for `gemm_f32` and `gemm_f64` as an extension of NEON's tier
   (`backends/arm/sme/linalg.cr`; `docs/BENCHMARKS.md`). An SME2 spike for
   `gemv_u8_i8_i32` measured positive on 2026-12-10, and its kernels were
   built the same day (`backends/arm/sme/quant.cr`).
5. **P2-A2: fragment parse-probe spike.** As TRIAGE describes.

## Questions

Answered by the owner on 2026-12-07:

- **Q4.** No one depends on today's explicit-backend behaviour (no users).
- **Q6.** There is no dedicated x86 machine; the Gemini sandbox is the AVX-512
  host.
- **Q10.** A ~72-minute checkpoint is not acceptable; cut before this block.
- **Q2** (make explicit semantics uniform now?) follows from Q4: yes (D4).
- **Q12.** Use Intel SDE to verify the AVX512-FP16 paths: yes (D9).

Answered by the audit, with this revision's disposition:

- **Q1 (worth splitting?)** Conditionally: the benefit is real, the cost
  unproven. Adopted as D1's stop point after the pilot.
- **Q3 (are the x86-64 levels the right partition?)** Useful as an order, not
  as a contract. Adopted: D4's project tiers.
- **Q5 (Rosetta?)** The audit found Apple documents AVX/AVX2 translation but
  could not link. Settled by N2: it works with `CC="cc -arch x86_64"` and
  `ROSETTA_ADVERTISE_AVX=1`, with one translation defect found so far (N4).
- **Q8 (Windows flag 30 and PMULL)** No counterexample found; Rust's
  `std_detect` maps flag 30 to PMULL. Adopted in Later block 3, noted as
  following established practice.
- **Q9 (Windows ARM64 CI)** `windows-11-arm` runners are generally available
  for public repositories; Crystal 1.22.3 publishes a Windows AArch64 build
  (labelled unsupported); `install-crystal` accepts it from 1.22. Adopted in
  Later block 3.
- **Q11 (Intel SDE for FP16)** SDE emulates AVX512-FP16 (since 8.69.1) with a
  chosen CPU model; this shard's detection under it is unverified. Adopted as
  D9's acceptance test; Q12 approved it.

Open, for the owner:

- **Q7.** Protect `main`, requiring the CI checks? The audit recommends it;
  so does the author. It works with D11's fast-forward landing.
- **Q13.** CI's `avx512` job now runs the sandbox report's `avx512` and
  `checkpoint:guards:*` items on every push, mostly under emulation (D9). Keep them
  in the report too? The author's recommendation: keep them, since the report
  is the only run on real AVX-512 hardware.

## Completion report

When the block lands, report: the PRs in landing order with their CI run IDs;
for Phase A, each domain's IR gate line (tree hashes, `IR IDENTICAL`), its
clobber-checker block count, and the pilot's measured cost; for Phase B, each
stack's remote report (machine, commit, checks) and which PRs it covers, one
trace line per converted operation family, the trace-cost and CI-time
measurements, and the FP16 route taken; anything deferred, with the reason;
and the TRIAGE, TECH_DEBT, OPS and API.md changes made.
