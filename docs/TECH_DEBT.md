# Technical Debt & Exit Paths

This file records the known structural debt in `simd`, the smallest safe way to
work around each item today, and what would make the debt go away. It exists so
that a second maintainer does not have to rediscover the constraints — most of
them are load-bearing, and "simplifying" one without the exit path is how this
project regresses.

**Owner policy:** `.github/CODEOWNERS` assigns every path to @Shaardvarked for
now, so each item below is owned there until more maintainers join. A PR that
changes an item below must update its entry in the same PR.

This file records the debt; [TRIAGE.md](TRIAGE.md) sequences the work that
retires it. Item 1 is the exception: it is a constraint with no exit, and the
work queued against it buys legibility, not removal.

| #   | Item                                            | Owner                         | Risk   |
| --- | ----------------------------------------------- | ----------------------------- | ------ |
| 1   | `.crfrag` pipeline — forced by macro semantics   | @Shaardvarked                 | Medium (knowledge concentration; no architectural fix) |
| 2   | Hand-written asm per tier                       | @Shaardvarked                 | High   |

## 1. The `.crfrag` pipeline is a language constraint, not a choice

**What.** Each compiler stub (`src/simd/compiler/kernel_compiler.cr`,
`float_kernel_compiler.cr`, `kernel_family.cr`) concatenates ordered
`*.crfrag` fragments with `read_file` at read time into one macro definition:
26 + 9 + 4 fragments. Fragments are not valid Crystal on their own — one may
open a `{% for %}` that a later one closes.

**Why there is no alternative.** Crystal macros execute as a single lexical
expansion unit and cannot share a mutable compile-time IR hash across macro
calls. The pipeline (scan -> parse -> CSE -> liveness -> hoist -> pressure ->
allocate -> lower -> regions -> operands -> method) needs that shared state, so
it has to be one macro. As one file that is ~4,500 lines the formatter mangles
and no editor can navigate; as `.cr` files it breaks `require` globs and
formatting, because a `{% for %}` opened in one file is closed in another.
Concatenation hands Crystal the single contiguous macro it requires while
keeping author-sized files. This is the correct response to the constraint, not
debt waiting to be repaid.

**What it actually costs.** Knowledge concentration, not architecture: no
jump-to-definition, no formatter, no per-fragment tests, and a Crystal error line
only becomes meaningful through
`node tools/kernel_compiler_fragments.mjs --locate integer|float|family LINE`.
Each fragment now declares a machine-checked `# reads:` / `# emits:` contract, so
the data flow between phases is explicit and a misspelled variable fails at the
fragment that misspells it; what is still missing is navigation — a reader has to
open the files to follow the pipeline rather than click through it.

**Guardrails that exist.** `--check` (existence, stub listing, sort order,
LF-only, a string/comment-aware scan for unterminated `{%` tags and net nesting
depth, contract-header coverage, unresolved reads, and a parse probe that names
the fragment and line of a syntax error in any macro tag), `--interfaces` (the
derived per-fragment contract and any read that resolves to nothing), `--join`
(the single-file form, for grepping and diffing), `--compare REV` (byte-for-byte
against a historical revision). See
[ARCHITECTURE.md](ARCHITECTURE.md#fragment-contracts-what-each-phase-reads-and-emits)
for how the contracts are derived and enforced.

**Interim rules.** Never reorder fragments. Add a fragment to the stub's list
*before* adding the file. Do not add a `.crfrag` directory outside the three
compiler folders — `--check` rejects it.

**What has been improved.** Declaring the contracts, deriving them
automatically, the per-fragment parse probe in `--check`, highlighting
`.crfrag` as Crystal in VS Code, and publishing `--join` output as the
`joined-compilers` CI artifact. Nothing further is queued; errors in the
Crystal text between tags still surface only when a program expands the
compiler, located with `--locate`.

**Rejected alternatives, and why.** Upstreaming a compile-time-IR primitive to
Crystal would dissolve the problem, but it is not this project's to schedule —
that is a hope, not a plan. Regenerating fragments from a Crystal-syntax source
would trade a working compiler for a generator plus generated output, and stack
traces would point at generated files instead of authored ones: strictly worse
than today. Reimplementing the IR as ordinary runtime Crystal cannot work at
all, because the entire point is that it runs during macro expansion.

## 2. Handwritten assembly across ISA tiers

**Open.** After the BF16 and FP16 refactors, `src/simd/backends/` contains 97
Crystal files, 40,976 lines and 657 literal `asm(` sites before macro
expansion. Register widths, masks, instruction schedules and
tail handling differ by tier. Within a tier, copying the same body for
several operations multiplies the edits needed for a fix.

**BF16 binary arithmetic (2026-12-21).** The [operation table](../src/simd/half_float.cr)
drives one loop each in SSE2, AVX2, AVX-512 BF16 and NEON. The 16 methods
now share four bodies. Compared with `a5beb5c`, this removes 721 backend
lines and 12 literal assembly sites. The shared declaration adds six lines,
for **715 fewer lines overall**. The AVX templates contain five
`finish_win64_avx` calls, down from 20. The [Win64 scanner](../tools/check_win64_epilogues.py)
still checks the exits in emitted code.

**FP16 binary arithmetic (2026-12-21).** The [same table](BF16_KERNEL_PLAN.md#fp16-follow-up)
now drives both F16C widths, NEON and the three direct AVX-512 FP16
operations. Four bodies replace 15 definitions, saving another 407 lines
and 11 assembly sites compared with `9b07f0e`. The converted methods share
six `finish_win64_avx` calls, down from 21. AVX-512 FP16 division retains
its separate reciprocal correction and hardware fallback.

**Half-precision dispatch (2026-12-21).** The [binary dispatch macro](BF16_KERNEL_PLAN.md#public-binary-dispatch)
uses the operation names to generate eight public methods and their trace
and tier helpers. This removes another 352 lines from `src/simd/half_float.cr`.
The scalar loops remain handwritten so a wrong operator in the backend
table cannot change the reference result.

**Complex multiplication (2026-12-21).** The four public `mul` and `mul_conj`
methods share the same validation, tracing and tier selection. The private
[`define_complex_product` macro](../src/simd/complex.cr) generates those
methods and their helpers, removing 163 lines. All six release probe objects
matched `fd6814d` byte for byte.

Keep the 12 pairs of assembly kernels separate. Conjugation adds a sign
mask input on x86 and changes the SSE clobber lists. The Float64
AVX2+FMA kernels also unroll by four vectors for `mul` and two for `mul_conj`.
On NEON, the imaginary part starts with the rounded product `ar * bi`
for `mul` and `ai * br` for `mul_conj`. The fused step uses the other product.

Three isolated experiments reproduced the original object for their target.
The Float32 SSE2 pair needed five compile-time conditions and the layout
lint classified its loop as shared. The Float32 AVX2+FMA pair needed
four conditions to save 22 lines. The two NEON pairs saved 54 lines but
still needed separate arithmetic sequences. The sibling archive
`SIMD.cr-archive/2026-12-21-complex-mul.tar.gz` contains the comparison
scripts, trial patches and results.

**When to extend this.** Share a body within a tier when only names,
instruction stems and scalar operators change. Keep distinct algorithms,
such as AVX-512 FP16 division, handwritten. Preserve independent scalar
references and tests. Compare emitted objects because the source checks
cannot see every method a loop expands into.

**SME (TRIAGE P2-B2, decided 2026-12-08).** An SME `fmopa` f32 gemm spike
(`tools/probes/sme/gemm_f32_spike.cr`) ran 2.1-3.0x as fast as the 4 x 4 NEON
gemm at 64 x 64 and 15-18x at 1,024 on the Apple M5 Pro, and 6-9x as fast as
the 4 x 16 NEON gemm that replaced it at 1,024 (`docs/BENCHMARKS.md`), so an
SME tier for the matrix-shaped operations is worth its cost. That cost belongs
to this item: one more set of hand-written kernels, in a mode whose blocks
must clobber every Z and P register, that no GitHub-hosted runner can execute.
They would be verified on local hardware only, so the tier must stay small
(gemm, then gemv) and keep the NEON kernels as its tested fallback. Built
for gemm on 2026-12-09: two kernels (f32 and f64 panels), run by the suite
on the M5 Pro and under QEMU in CI's `sve` job, with NEON's kernels below
them for every CPU without SME and every masked run.
