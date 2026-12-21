# Elementwise performance check

**Proposed next step.** Does a handwritten kernel save time over a plain
Crystal loop once the caller pays for validation and dispatch? Start with
`UInt8` and `Float32` addition. Leave the production kernels and thresholds
in place while measuring.

## What to measure

1. Run these checks in release mode on a native AVX2 host. Record the CPU,
   enabled features, Crystal and LLVM versions, flags and revision. Report
   Arm results separately. The [NEON measurements](reviews/elementwise-p2/README.md#public-call-overhead)
   cover two operations on one machine. They establish no x86 cutoff.
   On a host with AVX-512, repeat with `SIMD_DISABLE_FEATURES=avx512` to
   isolate AVX2. Distinguish an `Auto` call that chose Scalar or SSE2.

   ```sh
   crystal run --release tools/bench_vs_autovec.cr
   LENS=8,16,32,33,256,4096 crystal run --release tools/bench_elementwise.cr
   crystal run --release tools/elementwise/overhead.cr -- 8 16 32 33 256 4096
   ```

2. Read each result within its scope. The first tool compares byte addition
   with a plain loop at two large sizes. Discard the
   [old ratios](BENCHMARKS.md#kernels-vs-llvm-auto-vectorization-toolsbench_vs_autoveccr)
   that included an extra sum. The second times public calls. The third pairs
   Float32 addition and UInt32 selection with the implementation selected by
   `Auto`, and with a plain loop only through 16 elements.
3. For a suspected crossover, compare the public call, its selected kernel
   and the plain loop in the same build at lengths on both sides. Trace once
   outside timing. Confirm the actual tier and inspect the emitted loop.
   Match inputs, offsets and observed stores. Check every output and alternate
   run order. Compare a proposed replacement through the same checked API.

**Stop** if the result depends on order or lacks a repeatable public benefit.
A win supports a change for that operation and tier only. Preserve explicit
backend behavior, validation, aliasing, tracing and tails. Run the
[relevant checks](TRIAGE.md#verification-ladder) for any candidate.

## Tier layout and dispatch decisions

The rollout finished at `6e3c766`. The [completion report](reports/2026-12-x86-tiers.md)
links the full plan and records the checks that ran. These identifiers remain
in source comments and tests. The [API](API.md#backend-tiers--the-explicit-backend-rule)
defines the public contract.

### D1. Layout

Shared x86 definitions live in `backends/x86/<domain>.cr`. The `sse2`,
`avx2` and `avx512` directories hold tier-specific code for each domain.

### D2. Placement

The [layout tool](../tools/x86_backend_layout.cr) uses these rules.

1. Enabled `avx512*` features select `avx512/`.
2. Otherwise `avx`, `avx2`, `fma`, `f16c` or `avxvnni` select `avx2/`.
3. Baseline and legacy SSE annotations select `sse2/`. A lone `-avx` stays here.
4. Annotated helpers follow their own features regardless of their callers.
5. Unannotated methods follow their tier suffix, then their sole referring
   tier. Shared helpers stay in the domain file.
6. Constants stay shared in definition order to preserve initialization.
7. Macro definitions follow their users. Invocations and top-level loops
   follow the generated features or names. Review ambiguous expansions.

### D3. Phase A

Base64 was the pilot for splitting the twelve x86 domains.

### D4. Explicit tiers

An explicit request caps every handwritten kernel, helper and tail. At each
selection, use the first eligible implementation within that ceiling. Check
all required features. `Scalar` runs no handwritten kernel. LLVM can still
vectorize Crystal code for the chosen target.

### Size policies

Only `Auto` applies dispatch heuristics, including length windows, cache
limits and preferences for narrower kernels. Explicit requests retain all
safety checks. Phase B step 2 preserved and tested each existing Auto route.
Under form 13, an internal choice such as I8MM versus widening stays active
when every alternative respects the ceiling.

### D5. Independent oracle

The [tier spec](../spec/explicit_tier_spec.cr) models features, thresholds
and expected routes independently. It checks selection, the ceiling, kernel
progress where reported and explicit Scalar behavior.

### D6. Move checks

`--check DOMAIN --base REV` proves a split preserves the original items
and order within each file. Phase A also compared emitted IR. Use `--lint`
on the current layout. Source checks see templates before full expansion.

### D7. Coverage

Exercise supported explicit backends, feature masks, size boundaries and
tails. Guard pages catch reads or writes outside the permitted range.

### D8. Dispatch trace

`SIMD_TRACE_DISPATCH=1` prints to stderr. `CPU.capture_dispatch` collects
events in specs. Record the operation, length, request and actual selection
once per selection point. Include `done` only for a processed count. Keep
trace handling off the fast path and reuse the actual dispatch decision.

### D9–D11. Rollout and evidence

- **D9.** Distinguish native AVX-512 execution from Intel SDE. The separate
  remote report was deferred for Phase B.
- **D10.** The Phase B domain conversions (B3–B14) followed Phase A. Track 1,
  generated families and the final contract came last.
- **D11.** CI evidence applies to each tested stack tip. Intermediate commits
  had local checks.

### D12. SVE and SVE2

On AArch64, NEON is tier 1, including optional SME kernels. SVE is tier 2
and uses vector-length-agnostic kernels. SVE2 requires its own feature check.
`Auto` selects SVE `exp_f32` from 16 elements and SVE2 `MATCH` within the
measured byte-search windows. See the [exponential](BENCHMARKS.md#sve-exp_f32-and-softmax-on-cis-neoverse-runners-s1)
and [search](BENCHMARKS.md#sve2-match-byte-set-search-on-cis-neoverse-runners-b15)
measurements, including the effects on callers.
