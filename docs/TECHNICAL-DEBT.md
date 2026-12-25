# Technical Debt & Exit Paths

This file records the known structural debt in `SIMD`, the smallest safe way to
work around each item today, and what would make the debt go away. It exists so
that a second maintainer does not have to rediscover the constraints — most of
them are load-bearing, and "simplifying" one without the exit path is how this
project regresses.

**Owner policy:** `.github/CODEOWNERS` assigns every path to @Shaardvarked for
now, so each item below is owned there until more maintainers join. A PR that
changes an item below must update its entry in the same PR.

See [TRIAGE.md](TRIAGE.md) for active work. The fragment pipeline is a
language constraint. Revisit repeated assembly when a family needs an edit.

| #   | Item                                            | Owner                         | Risk   |
| --- | ----------------------------------------------- | ----------------------------- | ------ |
| 1   | `.crfrag` pipeline — forced by macro semantics   | @Shaardvarked                 | Medium (knowledge concentration; no architectural fix) |
| 2   | Hand-written asm per tier                       | @Shaardvarked                 | High   |

## 1. The `.crfrag` pipeline is a language constraint, not a choice

**What.** Each compiler stub (`src/SIMD/compiler/kernel-compiler.cr`,
`floating-point-kernel-compiler.cr`, `kernel-family.cr`) concatenates ordered
`*.crfrag` fragments with `read_file` into one macro definition at compile time.
The integer, float and family lists contain 26, 10 and 4 entries respectively,
each counting the shared `15-desugar` once. A fragment may open a `{% for %}`
that a later one closes.

**Why there is no alternative.** Crystal macros execute as a single lexical
expansion unit and cannot share a mutable compile-time IR hash across macro
calls. The pipeline (scan -> parse -> CSE -> liveness -> hoist -> pressure ->
allocate -> lower -> regions -> operands -> method) needs that shared state, so
it has to be one macro. The integer pipeline alone spans over 5,000 lines.
Splitting it into `.cr` files breaks `require` globs and formatting because
a `{% for %}` opened in one file is closed in another.
Concatenation hands Crystal the single contiguous macro it requires while
keeping author-sized files. This is the correct response to the constraint, not
debt waiting to be repaid.

**What it actually costs.** Knowledge concentration, not architecture: no
jump-to-definition, no formatter, no standalone execution of individual phases.
Locate expansion errors with
`node tools/kernel-compiler-fragments.mjs --locate integer|float|family LINE`.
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
against the single-file sources at a pre-split revision). See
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

**When to share a body.** Do this while editing a family for another reason
and only when at least three methods in one tier are identical after
substituting names, mnemonic stems and scalar operators. Keep per-operation
branches out of the assembly, operands and clobbers. Keep distinct algorithms
such as AVX-512 FP16 division explicit and scalar references independent.

The source checks see templates before expansion. Avoid shadowing generated
methods. Compare release objects from a probe that reaches each changed
method on the affected targets and run the [usual checks](TRIAGE.md#verification-ladder).
Investigate any difference. A machine-code change needs its own correctness
and performance evidence.
