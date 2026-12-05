# Technical Debt & Exit Paths

This file records the known structural debt in `simd`, the smallest safe way to
work around each item today, and what would make the debt go away. It exists so
that a second maintainer does not have to rediscover the constraints — most of
them are load-bearing, and "simplifying" one without the exit path is how this
project regresses.

**Owner policy:** each item names a role, not a person. Until `.github/CODEOWNERS`
assigns real reviewers, the role falls to whoever last touched the area, and a
PR that changes an item below must update its entry in the same PR. The first
open action is to replace these roles with actual handles.

This file records the debt; [TRIAGE.md](TRIAGE.md) sequences the work that
retires it. Item 1 is the exception: it is a constraint with no exit, and the
work queued against it buys legibility, not removal.

| #   | Item                                            | Owner role                    | Risk   |
| --- | ----------------------------------------------- | ----------------------------- | ------ |
| 1   | `.crfrag` pipeline — forced by macro semantics   | compiler-fragments maintainer | Medium (knowledge concentration; no architectural fix) |
| 2   | Hand-written asm per tier                       | backend maintainer            | High   |
| 3   | Ready-made ops cannot pin AVX-512               | dispatch maintainer           | Medium |
| 4   | Validation order differs across dispatch styles | dispatch maintainer           | Low    |
| 5   | `bytesize_u64` element-size inference           | runtime maintainer            | Low    |
| 6   | x86-only assertions run on ARM hosts            | verification maintainer       | Medium |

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
depth, contract-header coverage, and unresolved reads), `--interfaces` (the
derived per-fragment contract and any read that resolves to nothing), `--join`
(the single-file form, for grepping and diffing), `--compare REV` (byte-for-byte
against a historical revision). See
[ARCHITECTURE.md](ARCHITECTURE.md#fragment-contracts-what-each-phase-reads-and-emits)
for how the contracts are derived and enforced.

**Interim rules.** Never reorder fragments. Add a fragment to the stub's list
*before* adding the file. Do not add a `.crfrag` directory outside the three
compiler folders — `--check` rejects it.

**What can still be improved** — queued as P2-A in [TRIAGE.md](TRIAGE.md): treat
`.crfrag` as Crystal in editors, publish `--join` output as a CI artifact, and
spike a per-fragment parse probe on top of the nesting depth `--check` already
computes. Declaring the contracts and deriving them automatically are done.

**Rejected alternatives, and why.** Upstreaming a compile-time-IR primitive to
Crystal would dissolve the problem, but it is not this project's to schedule —
that is a hope, not a plan. Regenerating fragments from a Crystal-syntax source
would trade a working compiler for a generator plus generated output, and stack
traces would point at generated files instead of authored ones: strictly worse
than today. Reimplementing the IR as ordinary runtime Crystal cannot work at
all, because the entire point is that it runs during macro expansion.

## 2. Every operation is written by hand once per ISA tier

**What.** ~30.5k lines in `src/simd/backends/**` with 679 inline-`asm(` blocks.
`src/simd/backends/x86/math.cr` alone is 4,283 lines.

**Why.** Intrinsics are not available; each tier's register widths, masking,
and tail handling differ, and the kernels are the product.

**What it costs.** Every new op multiplies across Scalar/SSE2/SSSE3/SSE4.1/
AVX2/AVX-512/NEON, and every LLVM or encoding change lands on all of them.
The guard-page, register-poison, and feature-mask suites catch regressions but
do not make new code cheap.

**Exit path.** Template-generate per-tier kernels from one operation spec, the
same way the dispatch layer is already macro-generated (`define_numeric_operation`
in `src/simd/ops/numeric.cr` is the seam). Start with the Track 3/4 domains
that share a shape (hamming, distance, complex); leave the hand-tuned byte
search alone. Trigger: adding AVX10/SVE2, or the second time an LLVM update
invalidates a hand-written block.

## 3. Ready-made operations cannot pin AVX-512 per call

**What.** `Backend::AVX512` is validated and routed to the AVX2 *family*, but
in most domains the AVX-512 kernel is only reachable from the `.auto?` branch.
Only generated `compile_family` kernels pin the tier exactly (see the
`feat: per-call SSE4.1 and AVX-512 tier selection` commit).

**Why.** The 12 Track 2–4 domain files gate AVX-512 inside `when .auto?`; the
`.avx2?` branch has no AVX-512 check, so an explicit request cannot reach it.

**What it costs.** A/B testing AVX-512 against AVX2 for a ready-made op still
requires `SIMD_DISABLE_FEATURES` at process start, and `backend: AVX512` on
those ops is a no-op relative to `AVX2` rather than an error — which is
documented but easy to misread.

**Exit path.** Per domain, add `when .avx512?` (or promote the existing check
into the `.avx2?` branch guarded by `backend.auto? || backend.avx512?`), plus a
guard-page case and a parity assertion at the new tier. Do one domain per PR.
Trigger: the first user who needs per-call AVX-512 selection, or an AVX-512-only
kernel that Auto gates too conservatively.

## 4. Validation order differs between macro-generated and hand-written ops

**What.** `define_numeric_operation` in `src/simd/ops/numeric.cr` calls
`CPU.resolve` before `validate_numeric!`; hand-written entries such as
`abs_wrapping` validate buffers first. Both raise `ArgumentError`, but which
error wins depends on the op.

**What it costs.** Error precedence for "bad lengths *and* unsupported backend"
is inconsistent, which makes the message a test asserts on fragile.

**Exit path.** One helper that validates buffers then resolves, used by both
paths, plus a spec that pins the precedence for one macro-generated and one
hand-written op.

## 5. `bytesize_u64(slice : Slice)` infers the element size from pointer arithmetic

**What.** `src/simd/runtime/validation.cr` computes an element size as
`(slice.to_unsafe + 1).address - slice.to_unsafe.address` for the non-generic
`Slice` overload.

**What it costs.** It is correct but opaque, and it reads like something a
future cleanup would "simplify" into a bug. The generic overload usually wins
overload resolution, so the non-generic path is rarely exercised.

**Exit path.** Pass `sizeof(T)` explicitly at call sites and delete the
overload, or document why the virtual `Slice` case cannot carry the type.

## 6. x86-only assertions run (and fail) on ARM hosts

**What.** Three spec failures on an aarch64 macOS box were confirmed to be
host artifacts, not kernel bugs:

- `spec/r10_kernel_family_spec.cr` expects `Backend::NEON` to be *unsupported*,
  which is only true on x86.
- `spec/dispatch_spec.cr` compiles `src/simd/backends/x86/generated_composition.cr`,
  which cannot build for aarch64.
- `spec/track4_half_float_spec.cr` (BF16 `from_f32`) reports the largest F32
  subnormal (`0x007F_FFFF`) not flushing to zero through the `Auto`/NEON path on
  an Apple M5 Pro. Not yet determined whether the expectation is Intel-specific
  or the NEON path ignores the required FTZ.

**What it costs.** `crystal spec` is not green on an ARM developer machine, so
"the suite passes" needs a host qualifier, and a genuine ARM regression could
hide behind the three known failures.

**Exit path.** Gate the x86-only assertions with `flag?(:x86_64)`, then resolve
the BF16 question against the Arm FPCR/rounding contract and either fix the
kernel or scope the expectation. Until then, treat these three as known-red and
compare against this list before calling a new failure "pre-existing".
