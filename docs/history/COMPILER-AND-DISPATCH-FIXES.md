# Compiler and dispatch fixes

> **Archived on 24 December 2026. This page is a record, not current advice.** The work is finished. What it left open is in [PLAN.md](../PLAN.md#held-and-deferred).

**Implemented locally.** The two library fixes and four tooling changes
are complete. Directed rounding is deferred. The reproductions below
describe baseline `44c6381`. The fixes preserve validation order,
[tier ceilings](../PLAN.md#d4-explicit-tiers) and [trace semantics](../PLAN.md#d8-dispatch-trace).

## 1. Interleaved stores with byte dot products

**P1.** Save this reproducer as `pair.cr` in a disposable checkout.
The call forces Crystal to type-check the generated dispatcher.

```crystal
require "SIMD/compiler"

module Interleaved
  SIMD::Kernel::Compiler.compile_family :pair_dot,
    params: {dst: Bytes, input: Bytes, src_b: Bytes}, element_type: UInt8 do
    a = load(:input)
    b = load(:src_b)
    store_lanes(:dst, a, b)
    dot_widen(a, b)
  end
end

dst = Bytes.new(4)
result = Interleaved.pair_dot(dst, Bytes[2, 3], Bytes[5, 7])
raise "interleave" unless dst == Bytes[2, 5, 3, 7]
raise "dot" unless result == 31_u64
```

```sh
CRYSTAL_PATH="$PWD/src:$(crystal env CRYSTAL_PATH)" \
  crystal build --no-codegen --target=x86_64-unknown-linux-gnu pair.cr
```

At baseline, Crystal reported an undefined `pair_dot_avx512`. Two- and
four-plane stores failed with unsigned, signed and mixed-sign byte dots.
`vnni: false` worked around all six failures on x86-64. Three-plane
stores compiled. The [fixed families](../OPERATIONS.md#interleaved-lanes-load_lane--store_lanes)
compile with default options.

### Fix eligibility at emission

1. In [tier detection](../../src/SIMD/compiler/kernel-family/20-tier-detect.crfrag),
   require `use_avx512` for both `use_vnni` and `use_ext`. Keep the existing
   integer, operation and option checks. Leave the dispatcher unchanged.
2. If a family contains interleaved stores and none has three planes,
   omit `_avx512`, `_avx512_ext`, `_avx512_vnni` and `_avx2_vnni`.
   This also covers a `popcount` store without a dot. Preserve direct
   `compile`, store-free families and AArch64 DotProd and I8MM.
3. With `private_kernels: false`, callers could previously name the
   three optional helpers directly, even when the dispatcher could not
   use them. Migrate those calls to the checked family or explicitly
   compile the required tier.

On these graphs explicit `AVX512` reaches AVX2. For four-plane stores
from plain sources, `Auto` retains the SSE fallback when
`n > SIMD::CPU.l1d_bytes // bytes_per_element`. Interleaving disables
[masked tails](../../src/SIMD/compiler/kernel-compiler/70-region-setup-tail.crfrag).
The 16- and 21-element VNNI thresholds came from masked blocks. Require
native measurements of the combined workload before introducing a fast path.

### Acceptance checks

- In [the store-lanes specs](../../spec/compiler-store-lanes_spec.cr), invoke
  two- and four-plane families under default options for `UInt8 × UInt8`,
  `Int8 × Int8` and `UInt8 × Int8`. Check the interleave, guards and an
  independent dot on supported backends. Include empty and partial blocks.
- Assert helper absence, including `_avx512_ext` on a two-plane `popcount`
  graph. Keep a three-plane positive control and the existing store-free
  VNNI tests. Check `Auto` across the four-plane L1 boundary and explicit
  `AVX512` on a supporting host. Exercise x86-64 and AArch64.

## 2. SSSE3 masking in short byte searches

**P2.** On an AVX2 and SSSE3 host, request `AVX2` for a 23-byte haystack
with five or twelve distinct needles under `SIMD_DISABLE_FEATURES=ssse3`.
At baseline, the result and outer `avx2` trace were correct even though
the disabled helper ran.

- In both [AVX2 nibble searches](../../src/SIMD/backends/x86/AVX2/byte-search.cr),
  test `CPU.ssse3?` only for `haystack.size < WIDTH`. Delegate to the
  matching helper when enabled and `Scalar.find_any_of_bitmap` otherwise.
  The helper already handles fewer than 16 bytes. Preserve the full-width
  loops, `Auto` thresholds and one outer dispatch event.
- In the [isolated consumer](../../spec/support/SSSE3-search.cr), count helper
  entries with `previous_def`.
  Run it unmasked and with `ssse3` alone masked. Confirm AVX2 remains
  enabled. For raw and prepared sets, explicit `AVX2` and supported
  `AVX512`, require one matching entry at 16–31 bytes unmasked and zero
  entries at every tested length masked. Leave unmasked counts below
  16 unconstrained. Run the existing search and guard-page specs.

## 3. Integer stores under directed rounding

**Deferred.** Keep the [default rounding requirement](../OPERATIONS.md#float-stores--terminal-reductions)
for `store_round` and `store_sat`. Reopen if a consumer needs a different
rounding environment. Define the scope of scalar tails, earlier arithmetic,
exception flags and ready-made quantization against
[LLVM's floating-point assumptions](https://llvm.org/docs/LangRef.html#floating-point-environment).
Evaluate [embedded rounding](https://cdrdv2-public.intel.com/782156/325383-sdm-vol-2abcd.pdf#page=394)
with `{rn-sae}` for AVX-512 register conversions, accounting for suppressed
exceptions, and a per-call MXCSR check with scalar fallback elsewhere.
Measure the default-mode cost first.

## Landing and verification

Both regressions failed on the baseline. The focused suites passed on
macOS and Linux Arm64 and under Rosetta on macOS. `bash tools/verify.sh`
passed on macOS Arm64. The full Rosetta runs reproduced the
[known variable-shift failure](../../tools/Rosetta-known.txt) with AVX2
enabled. The explicit AVX-512 assertions still need a capable host or
emulation. See the [changelog](../../CHANGELOG.md) for the public helper
changes and [triage](TRIAGE.md#verification-ladder) for verification commands.

## Separate tooling corrections

| Tool | Change and acceptance check |
| --- | --- |
| [Code generation](../../tools/elementwise/check-code-generation.py) | Reject `--compiler-cleanup` before building unless the resolved architecture is `x86_64`. Preserve ordinary AArch64 checks. |
| [Build budget](../../tools/elementwise/budget.py) | Include `.crfrag` in the versioned fingerprint. Editing only a fragment must change it and reverting must restore it. |
| [Routing benchmark](../../tools/benchmark-automatic-routing.cr) | Honor the SSE2 mask and require POPCNT for AVX-512 counts. Neither VNNI dot kernel used BMI2 in the inspected x86-64 release assembly. Check eligible columns against Scalar. |
| [SME2 GEMV benchmark](../../tools/benchmark-GEMV-SME2.cr) | Share input generation with the masked NEON child, including endpoint overrides. Check each result against Scalar before timing. |
