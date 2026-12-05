# Current Execution Plan: P0 Signal Restoration

This is the executable plan for the block of work currently in flight.
[TRIAGE.md](TRIAGE.md) is the durable queue (what needs doing, in priority
order, with reproduction evidence); this file is the decision-complete plan for
one block pulled from it — exact edits, exact assembly, verification commands,
and commit boundaries. When a block lands, this file is rewritten for the next
one rather than accumulating history; outcomes go to `CHANGELOG.md`.

## Summary

`crystal spec` on aarch64 reports **907 examples, 3 failures**. Two are test bugs
that mask real regressions on every ARM host; one is a genuine cross-architecture
correctness bug. A fourth item is a policy inconsistency between
`tools/verify.sh` and CI.

Land as four commits in this order: **B → A → D → C**. B and A are mechanical and
take the suite to 907/1. D is a small gating change. C is the correctness fix and
goes last because it touches inline asm.

## Decisions already made

These are settled; do not re-litigate during implementation.

1. **BF16 FTZ is the contract, and there is one path.** `src/simd/half_float.cr:9`
   states R5 as "FTZ on F32 subnormals + RNE + NaN quieting across all backends".
   The scalar oracle and Intel's `vcvtneps2bf16` both flush. No second
   non-flushing entry point.
2. **`r10` asserts against a dynamically chosen unsupported tier**, not an
   architecture guard, so the example keeps testing something on both
   architectures.
3. **`dispatch_spec` keeps its leak assertions** and gains explicit doc sources;
   it is not gated by architecture.
4. **Compile probes get architecture gating inside the specs**; `tools/verify.sh`
   keeps running them unmasked. `SIMD_SKIP_COMPILE_PROBES` stays as CI's fast
   path for masked jobs.

## Change B — `r10` unsupported-tier assertion

`spec/r10_kernel_family_spec.cr:57-60` asserts `ArgumentError` matching
`/unsupported/` for `backend: SIMD::Backend::NEON`. On aarch64 NEON is supported,
the family emits a NEON kernel, and nothing raises.

Replace those four lines with a tier that is unsupported on the current host. The
file already uses `SIMD::CPU.supported?` at lines 33 and 71, so follow that idiom:

```crystal
unsupported = [SIMD::Backend::NEON, SIMD::Backend::SSE2, SIMD::Backend::AVX2,
               SIMD::Backend::SSE41, SIMD::Backend::AVX512].find { |b| !SIMD::CPU.supported?(b) }
if unsupported
  expect_raises(ArgumentError, /unsupported/) do
    SIMD::X86::GeneratedFamily.r10_byte_union(destination, input, 10_u8, 200_u8, yes, no, backend: unsupported)
  end
  destination.all?(&.== 0x77_u8).should be_true
end
```

The `if` guard matters: it keeps the example valid on a hypothetical host that
supports every tier. `destination` must stay `0x77` because lines 61-64 build a
read-only slice over it.

**Done when:** the example passes on aarch64 and x86-64, and still fails if
validation-before-write is removed from the generated dispatcher.

## Change A — `dispatch_spec` docs probe

`spec/dispatch_spec.cr:167` runs `crystal docs --format=json` with `chdir:
repo_root` and **no source arguments**, so Crystal pulls in
`src/simd/backends/x86/generated_composition.cr`, which cannot compile off
x86-64. The failing assertion is `status.success?` at line 168 — the leak checks
never run on ARM.

Pass the same two sources CI uses at `.github/workflows/ci.yml:113`:

```crystal
status = Process.run("crystal", ["docs", "--format=json", "src/simd.cr", "src/simd/compiler.cr"],
  chdir: repo_root, output: out_io, error: err_io)
```

Already verified on this host: that exact invocation exits 0 on aarch64, and
`SIMD::CPU` still exposes `features`/`hardware_features`/`l1d_bytes` while hiding
`FEATURES`/`HARDWARE_FEATURES`/`L1D_BYTES`, so every downstream assertion in the
example still has its subject.

**Done when:** the example passes on aarch64 and x86-64, and still fails if an
internal constant is made public.

## Change D — compile-probe architecture gating

`tools/verify.sh:23,25` runs the full suite twice without
`SIMD_SKIP_COMPILE_PROBES`, while every masked CI job
(`.github/workflows/ci.yml:343-367`) sets it. Local and CI therefore verify
different things.

1. Measure the real set: run `crystal spec --warnings all --error-on-warnings`
   with **no** skip variable and record every failure. One is already known —
   `spec/r76_core_ops_spec.cr:584`, where on aarch64 the compile raises
   "SSE2/AVX2 generated kernels require x86-64" before the expected `abs_wrap`
   diagnostic.
2. For each probe that asserts an x86-specific diagnostic, gate the *assertion*
   on architecture rather than skipping the whole example, so the probe still
   exercises the compiler on ARM:

   ```crystal
   {% if flag?(:x86_64) %}
     # existing x86 diagnostic expectation
   {% else %}
     pending!("x86-64-only compiler diagnostic")
   {% end %}
   ```

   Prefer `pending!` over a silent skip so the deferred count is visible in the
   suite summary.
3. Record the resulting policy in `docs/OPS.md` next to the existing verification
   documentation: probes always run; x86-only diagnostics are
   architecture-gated; `SIMD_SKIP_COMPILE_PROBES=1` remains the CI fast path for
   masked jobs where nested builds would dominate runtime.

**Done when:** `bash tools/verify.sh` exits 0 on a clean aarch64 checkout, and
`SIMD_SKIP_COMPILE_PROBES` no longer appears in `verify.sh`.

## Change C — BF16 FTZ on FEAT_BF16 hardware

### Root cause

`bf16_from_f32_bf16` (`src/simd/backends/arm/neon/half_float.cr:198-223`,
`@[TargetFeature("+bf16")]`) issues `bfcvtn v2.4h, v0.4s` / `bfcvtn2 v2.8h,
v1.4s` bare. Arm flushes subnormal inputs only when `FPCR.FZ == 1`; the default
is 0. Intel's `vcvtneps2bf16` flushes unconditionally.

Result: input `0x007F_FFFF` (largest F32 subnormal) returns BF16 `0x0080` instead
of the contracted `0x0000`. Confirmed by masking:
`SIMD_DISABLE_FEATURES=arm_bf16` turns `spec/track4_half_float_spec.cr:250`
green, which isolates the fault to this kernel. The scalar tail at lines 218-222
already calls `BF16.from_f32_scalar`, which flushes — so only the vector path
diverges, which is why tail-length cases pass.

### The fix

The emulated path `bf16_from_f32_neon` at lines 239-242 already implements
exactly this flush (`and` exponent mask → `cmeq #0` → `and` sign mask → `bsl`).
Mirror it in the FEAT_BF16 kernel, using logical immediates so no constant
registers need loading, and clearing the low 31 bits so the sign survives:

```text
         ldp q0, q1, [$1]
         and v3.4s, v0.4s, #0x7f800000
         cmeq v3.4s, v3.4s, #0
         and v3.4s, v3.4s, #0x7fffffff
         bic v0.16b, v0.16b, v3.16b
         and v3.4s, v1.4s, #0x7f800000
         cmeq v3.4s, v3.4s, #0
         and v3.4s, v3.4s, #0x7fffffff
         bic v1.16b, v1.16b, v3.16b
         bfcvtn v2.4h, v0.4s
         bfcvtn2 v2.8h, v1.4s
```

Add `"v3"` to the clobber list at line 217 (currently `"v0", "v1", "v2", "cc",
"memory"`).

Correctness cases to confirm by hand before running the suite: normal input →
exponent field non-zero → `cmeq` yields 0 → `bic` with 0 leaves the value
untouched; subnormal → mask `0x7FFFFFFF` clears bits 30-0 and keeps bit 31,
giving ±0.0; ±0.0 → unchanged; Inf/NaN → exponent `0xFF`, untouched.

Do **not** touch `FPCR`: it is process-global and thread-unsafe.

### Audit `bfdot` before assuming it is fine

`bf16_dot_f32_bf16` (lines 281-312) uses raw `bfdot v2.4s, v0.8h, v1.8h`, while
its scalar tail at line 308 calls `BF16.to_f32_daz_scalar` — an explicit DAZ.
`src/simd/half_float.cr:10` claims DAZ holds "across all backends to match
`vdpbf16ps`/`bfdot`", which assumes `bfdot` flushes unconditionally. That
assumption is untested: the suite passes on this host, which could mean `bfdot`
does flush, or that no case feeds it BF16 subnormals.

Settle it empirically before changing anything — a small probe feeding BF16
subnormal inputs (for example `0x0001`, `0x0040`, `0x8001`) to
`SIMD::BF16.dot_f32` with `backend: Auto` and `backend: Scalar` on this
BF16-capable machine, comparing bit-for-bit. If they agree, record the result in
the commit message and leave the kernel alone. If they disagree, apply the same
pre-flush to the 16-bit lanes before `bfdot` (the BF16 exponent field is bits
14-7: `and v3.8h, v0.8h, #0x7f80`, `cmeq`, `and #0x7fff`, `bic`).

### Make the ARM CI job able to catch this

`tools/probes/track4_arm64/native_conformance.cr` already compares
`BF16.from_f32` against Scalar (lines 111, 134) but uses random inputs, so it
never generates an F32 subnormal. Add the R5 boundary cases from
`spec/track4_half_float_spec.cr:252-261` — at minimum `0x0000_0001`,
`0x8000_0001`, `0x007F_FFFF`, `0x807F_FFFF`, `0x0040_0000`, `0x0080_0000` — to
the probe's input set.

Then add a step to the ARM job (`.github/workflows/ci.yml`, near line 445) that
prints the runner's detected features, so it is recorded which CI runners
actually have FEAT_BF16:

```yaml
      - name: Record ARM64 feature set
        run: crystal eval 'require "./src/simd/core"; puts SIMD::CPU.features'
```

This matters because `macos-15` runners are Apple M1, which lacks FEAT_BF16 and
can never exercise the native path. If neither `ubuntu-24.04-arm` nor `macos-15`
reports BF16, CI cannot regression-protect this fix; record that explicitly in
[TRIAGE.md](TRIAGE.md) rather than implying coverage that does not exist.

### Measure the cost

The loop goes from 2 loads + 2 converts + 1 store to that plus 8 ALU ops per 8
lanes. Measure `BF16.from_f32` over a 1 MiB buffer before and after
(`examples/benchmark.cr` pattern, or a targeted micro-benchmark), and put the
numbers in the commit message. If the regression exceeds roughly 20%, widen the
loop to 16 lanes per iteration to amortize the flush rather than abandoning it —
the contract is not negotiable.

**Done when:** `spec/track4_half_float_spec.cr:250` passes with and without
`SIMD_DISABLE_FEATURES=arm_bf16` / `bf16` on FEAT_BF16 hardware, the `bfdot`
question is answered in writing, and the ARM probe covers the boundary cases.

## Test plan

Per change, and again at the end:

```sh
node tools/kernel_compiler_fragments.mjs --check          # fragments untouched, but cheap
crystal build --no-codegen examples/demo.cr               # arm
crystal build --no-codegen --target x86_64-unknown-linux-gnu examples/demo.cr
crystal tool format --check src spec examples tools
SIMD_DISABLE_FEATURES=arm_bf16 crystal spec spec/track4_half_float_spec.cr
SIMD_SKIP_COMPILE_PROBES=1 crystal spec --warnings all --error-on-warnings
```

Expected end state on this host: **907 examples, 0 failures** after A, B and C.
After D, the unmasked `crystal spec` run also reaches 0 failures with a nonzero
pending count.

Change C additionally requires a native ARM run of
`tools/probes/track4_arm64/native_conformance.cr`, both unmasked and with
`SIMD_DISABLE_FEATURES=arm_bf16`.

`bash tools/verify_consumer.sh` once at the end.

## Out of scope

- P1 per-call AVX-512 for ready-made ops. On this host those kernels can only be
  compile-checked via `--target`, never executed, so the parity specs that would
  prove correctness cannot run. That work needs AVX-512 hardware.
- The BF16 arithmetic kernels (`bf16_add_neon` and friends, lines 642-972). These
  are emulated paths that already route through the scalar oracle's semantics;
  only the two `@[TargetFeature("+bf16")]` kernels are in scope.
- P2-A1 (`.crfrag` editor association and `--join` CI artifact) may ride along in
  any of these commits as a five-minute addition, but is not required by any of
  them.

## Assumptions

- The R5 FTZ contract in `src/simd/half_float.cr:9-10` is intentional and is the
  cross-backend truth. If the project ever decides the opposite — that
  hardware-native behavior wins and the scalar oracle should stop flushing —
  Change C inverts, but that is a contract change affecting Intel paths too and
  belongs in its own discussion.
- Removing the three failures is expected to leave the example count at 907; none
  of the fixes adds or removes an example. If the count moves, something was
  deleted rather than gated.
- Each change is independently revertable: none of them touches shared dispatch
  code.
