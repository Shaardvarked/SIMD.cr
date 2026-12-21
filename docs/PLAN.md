# Elementwise performance check

**Pending native x86-64 measurements.** Would replacing the AVX2 body of
`SIMD.add` with a Crystal loop make the checked public call faster? Decide
separately for `UInt8` and `Float32`. Leave dispatch thresholds unchanged.
The [NEON timings](reviews/elementwise-p2/README.md#public-call-overhead)
and local Arm64 command checks give no x86 cutoff.

## What to measure

Test whether call overhead dominates below 33 elements and whether LLVM
matches the AVX2 kernel by 256. Both are hypotheses. The first eligible
`Auto` lengths in **elements** follow from the [byte](../src/simd/ops/numeric.cr)
and [float](../src/simd.cr) overloads and the [resolver](../src/simd/runtime/cpu.cr).

| Addition | SSE2 | AVX2 | AVX-512 if eligible |
| --- | ---: | ---: | ---: |
| `UInt8` | 16 | 32 | 256 |
| `Float32` | 4 | 8 | 64 |

AVX-512 starts at **256 bytes** per input when the
[feature policy](ELEMENTWISE_PLAN.md#dispatch) allows it. At 256 elements
an unmasked run could therefore time AVX-512 for either type.

### Initial checks

Run from the repository root on a native AVX2 host. Record the revision,
CPU, OS, enabled features, Crystal and LLVM versions and build flags.
Keep unmasked timings separate.

```sh
(
  set -e
  unset SIMD_TRACE_DISPATCH
  export SIMD_DISABLE_FEATURES=avx512
  crystal run --release tools/bench_vs_autovec.cr
  GROUP=core BACKEND=Auto OFFSET=0 LENS=7,8,9,15,16,17,31,32,33,63,64,65,255,256,257,4096 \
    crystal run --release tools/bench_elementwise.cr
  crystal run --release tools/elementwise/overhead.cr -- 1 2 4 8 16 33 16384
)
```

- `bench_vs_autovec` compares byte addition at 4,096 and 1,048,576 elements
  in a fixed order. Use `6b60169` or later. The
  [old ratios](BENCHMARKS.md#kernels-vs-llvm-auto-vectorization-toolsbench_vs_autoveccr)
  included an extra sum in the plain loop.
- `bench_elementwise` times public calls with `backend: Auto`. Read `add_u8`
  and `add_f32` in ns/call. It has no plain-loop comparison.
- `overhead.cr` pairs Float32 addition with the selected implementation
  and, only through 16 elements, a plain loop. Use the `add` rows.
  Save only this command's stdout when collecting CSV.
  [The summary script](../tools/elementwise/overhead.py) expects the exact
  lengths in the last command from three independent builds.

### Decide per type

The missing comparison is a matched pair of **checked public calls**.

1. In an isolated build, substitute a Crystal loop for one AVX2 body.
   Retain the [pointer signature and target features](../src/simd/backends/x86/avx2/numeric.cr).
   Inspect the generated loop. A runtime mask leaves LLVM's target unchanged.
2. Time `SIMD.add(dst, a, b)` with the backend omitted in both builds.
   Use the same mask and capture the route once outside timing with
   `SIMD::CPU.capture_dispatch`. Estimate call overhead by subtracting
   direct kernel time from public time in each pair. Use only rows that
   selected AVX2 in both builds to judge the replacement.
3. Use the `LENS` values above, identical inputs and matching byte offsets.
   Make the same stores observable on both sides. Check every lane against
   independent wrapping byte sums or Float32 sums using the
   [comparison rules](../tools/elementwise/comparison.cr). If adapting the
   [arena](../tools/elementwise/arena.cr), replace `999` with a guard that
   fits in `UInt8` for both initialization and checking.
4. Alternate which build runs first and repeat promising pairs after a
   fresh build. Record ns/call by type, length, route and order with the
   commands and environment in [BENCHMARKS.md](BENCHMARKS.md).

**Keep the kernel** for a tie, a gain confined to direct calls, a result
that reverses with run order or a win that fails to reproduce. Report
regressions by length. A repeatable public win without offsetting losses
justifies a separate change for that type. Check explicit backends, tracing,
tails, exact aliases, odd addresses and rejected overlap with the
[regression checks](ELEMENTWISE_PLAN.md#regression-checks) before landing.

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
