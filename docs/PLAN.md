# SIMD engineering decisions

Use these decisions for tier layout, dispatch and tracing. D1–D3 here
refer to the x86 rollout. For current work see the [implementation handoff](TRIAGE.md#work-queue)
and [capability designs](CAPABILITY-PLAN.md#choosing-the-next-change),
which number the [matrix fixes](CAPABILITY-PLAN.md#correctness-fixes) separately.

## Byte comparison

**Keep the two searches, current wrapper, NEON loop and thresholds.**
Callers needing both bounds can stop when `first_mismatch` returns `nil`.
Otherwise they call `last_mismatch`. Each call validates its inputs and
reports its own selection when tracing is on. The [joint prototype](BENCHMARKS.md#joint-mismatch-prototype)
did not justify a combined operation or another dispatch policy.

On the M5 Pro, moving tracing to a separate return path reduced register
saves and sped up standalone hits. The [caller that searched forward first](BENCHMARKS.md#reverse-search-after-a-forward-hit)
slowed down on some rotating inputs at both tested code positions. A
guard recovered most of the cost of crossing a page but left regressions
where neither reverse load crossed one. The [two-word candidate](BENCHMARKS.md#bounded-suffix-experiments)
also lost on short equal inputs and just beyond the first two words.

The [matched links and traces](reviews/2026-12-23-neon-paths/README.md)
show that spreading the pairs across page offsets removed the observed
conditional slowdown without changing which search instructions ran.
Keep both layouts. Time `last_mismatch` alone and after a forward hit.
Verify code addresses and report each caller separately. See the
[access constraints](MISMATCH-BOUNDS.md) and [experiment plan](CAPABILITY-PLAN.md#neon-reverse-search-experiment).

## AVX2 addition

**Complete.** Keep the handwritten `UInt8` and `Float32` kernels and the
existing dispatch thresholds. The [native comparison](BENCHMARKS.md#avx2-addition-through-the-public-api)
found that replacing either body with a Crystal loop slowed short public
calls on the tested AMD EPYC 7763 runners. See the [work queue](TRIAGE.md)
for current priorities.

## Tier layout and dispatch decisions

The rollout finished at `6e3c766`. The [completion report](reports/2026-12-x86-tiers.md)
links the full plan and records the checks that ran. These identifiers remain
in source comments and tests. The [API](API.md#backend-tiers--the-explicit-backend-rule)
defines the public contract.

### D1. Layout

Shared x86 definitions live in `backends/x86/<domain>.cr`. The `SSE2`,
`AVX2` and `AVX-512` directories hold tier-specific code for each domain.

### D2. Placement

The [layout tool](../tools/x86-backend-layout.cr) uses these rules.

1. Enabled `avx512*` features select `AVX-512/`.
2. Otherwise `avx`, `avx2`, `fma`, `f16c` or `avxvnni` select `AVX2/`.
3. Baseline and legacy SSE annotations select `SSE2/`. A lone `-avx` stays here.
4. Annotated helpers follow their own features regardless of their callers.
5. Unannotated methods follow their tier suffix, then their sole referring
   tier. Shared helpers stay in the domain file.
6. Constants stay shared in definition order to preserve initialization.
7. Macro definitions follow their users. Invocations and top-level loops
   follow the generated features or names. Review ambiguous expansions.

### D3. Phase A

Base64 was the pilot for splitting the twelve x86 domains.

### D4. Explicit tiers

For an explicit backend request, apply these rules through every
handwritten kernel, helper and tail.

1. Reject unsupported requests even for empty inputs.
2. At each selection, check all required features and choose the first
   eligible implementation within the requested ceiling. A dispatch
   family can serve multiple tiers. Explicit `SSE41` can select tier-2
   kernels in the `SSE2` family. Explicit `SSE2` excludes them.
3. For `Scalar`, run no handwritten SIMD kernel. LLVM can still vectorize
   Crystal code for the chosen target.

### Size policies

Only `Auto` applies dispatch heuristics, including length windows, cache
limits and preferences for narrower kernels. Explicit requests retain all
safety checks. Phase B step 2 preserved and tested each existing Auto route.
Under form 13, an internal choice such as I8MM versus widening stays active
when every alternative respects the ceiling.

### D5. Independent oracle

In the [tier spec](../spec/explicit-tier_spec.cr), model features and
thresholds independently of the selector under test. Check the expected
route, tier ceiling, reported kernel progress and explicit Scalar behavior.

### D6. Move checks

Run the [layout tool](../tools/x86-backend-layout.cr) with `--lint` on
the current tree. For a split, use `--check DOMAIN --base REV` with the
unsplit revision to check that items and their order within each file
are preserved. These checks see templates before full expansion.
Phase A also compared emitted IR.

### D7. Coverage

Exercise supported explicit backends, feature masks, size boundaries and
tails. Guard pages catch reads or writes outside the permitted range.

### D8. Dispatch trace

Emit one event per selection point reached. Reuse the actual dispatch
decision and keep tracing off the fast path. For stderr output set
`SIMD_TRACE_DISPATCH=1`. In specs collect events with `SIMD::CPU.capture_dispatch`
and check the following fields.

- `op` identifies the operation or pass. `n` measures its work in bytes,
  elements, words, pairs, masks or a matrix dimension. For example, JSON
  classification counts input bytes and its prefix XOR counts one mask per
  64-byte block, including a partial block.
  GEMV reports `k` and GEMM reports the column count.
- `requested` (printed as `backend=`) preserves the original backend, including
  `Auto`. `ran` names the selected kernel suffix or `scalar`.
- `done` counts work reported by the kernel before a caller's scalar tail
  (source bytes for Base64). It is `nil` when no progress count is reported,
  including reductions.

A call can emit zero, one or several events. Empty Base64, JSON indexing and
softmax calls return before selection. For nonempty softmax, a non-finite
maximum ends the call after the max event. Otherwise it reports five
selections in order (max, subtract, exp, sum, scale). Nonempty RMSNorm and
LayerNorm report two and three respectively. Compression stops after the
mask count when it selects zero elements.

When tracing byte comparisons, emit the event before the selected search
reads the inputs. Moving the event to a separate return path can change the
registers saved when tracing is off. [Measure the effect](MISMATCH-BOUNDS.md#the-public-wrapper-and-its-caller)
for each operation and caller before changing other trace sites.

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
