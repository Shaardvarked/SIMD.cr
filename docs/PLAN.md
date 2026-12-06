# Current Execution Plan: P0 Signal Restoration

> **Status: complete.** This block has landed; its outcomes are in the `### Fixed` section of `CHANGELOG.md`. Rewrite this file when the next block starts.

The executable plan for the block in flight: exact edits, commands, expected
results, and commit boundaries. [TRIAGE.md](TRIAGE.md) is the queue the block is
drawn from. When the block lands, rewrite this file for the next block; record
outcomes in `CHANGELOG.md`, not here.

## Scope

In scope: TRIAGE items P0-1, P0-2, P0-3 and P0-4.

Out of scope:

- P1 per-call AVX-512 for ready-made ops. On this host those kernels can only be
  compile-checked via `--target`, never executed; that work needs AVX-512
  hardware.
- Native kernels' remaining dependence on `FPCR`. `bfcvtn` still honours
  `FPCR.RMode` and `FPCR.DN`, and `bfdot` honours `FPCR.EBF` on FEAT_EBF16
  hosts.
- The three release-only `SIMD::Math` failures listed under
  [Current state](#current-state). D records them in TRIAGE.md as P0-5; this
  block does not fix them.
- P2-A1 (`.crfrag` editor association and `--join` CI artifact). It may ride
  along in any commit; no change requires it.

## Precedence

1. The settled decisions below are fixed. Do not reopen them during
   implementation.
2. Where [TRIAGE.md](TRIAGE.md) proposes a different fix for P0-1 to P0-4,
   follow this plan.
3. Line numbers refer to the tree at commit `b14794a`. Locate every edit by its
   quoted text; treat line numbers as hints.
4. Apply code blocks verbatim. Each was applied to the tree at `b14794a` and run
   on the reference host; the results quoted in this file come from those runs.

## Prerequisites and assumptions

- Host: aarch64. Change C additionally requires FEAT_BF16: the output of
  `crystal eval 'require "./src/simd/core"; puts SIMD::CPU.features'` must
  include `BF16`.
- Tools: Crystal 1.20.0 or later (the CI minimum) and `node` in `PATH`
  (`tools/verify.sh` requires it).
- Reference host for every expected result: Apple M5 Pro,
  `hw.optional.arm.FEAT_BF16: 1`, `hw.optional.arm.FEAT_EBF16: 1`, Crystal
  1.22.2 / LLVM 15.0.7.
- `FPCR` is at its default (`RMode` = round to nearest, `DN` = 0, `FZ` = 0,
  `EBF` = 0). The library never writes it. C1 is correct for either value of
  `FZ`.
- The R5 contract in `src/simd/half_float.cr`, as C2 states it, is the
  cross-backend truth. Making hardware behavior win over the scalar oracle
  would change Intel paths too and is out of scope.

## Current state

On aarch64 the suite is red in both configurations:

| Run | Command | Result |
| --- | --- | --- |
| Masked | `SIMD_SKIP_COMPILE_PROBES=1 crystal spec --warnings all --error-on-warnings` | 907 examples, 3 failures |
| Unmasked | `crystal spec --warnings all --error-on-warnings` (what `tools/verify.sh` runs) | 958 examples, 31 failures |

`SIMD_SKIP_COMPILE_PROBES=1` removes the compile-probe examples entirely (the
variable wraps their `it` definitions), so the masked run has 51 fewer examples
and hides 28 of the failures.

| Cause | Failing examples | Change |
| --- | --- | --- |
| Native BF16 conversion skips FTZ on FEAT_BF16 hardware (correctness bug) | `spec/track4_half_float_spec.cr:250` | C |
| `r10` asserts NEON is unsupported, true only on x86-64 | `spec/r10_kernel_family_spec.cr:40` | B |
| `crystal docs` with no source arguments compiles x86-only files | `spec/dispatch_spec.cr:163`, `spec/p04b_byte_search_spec.cr:119` | A |
| Compile probes assert x86-64 diagnostics but stop at the "require x86-64" guard | 26 examples: `spec/r74_ergonomics_spec.cr` (11), `spec/r75_scalars_literals_visibility_spec.cr` (6), `spec/r76_core_ops_spec.cr` (1), `spec/r77_expression_sugar_spec.cr` (6), `spec/r78_float_match_clamp_fma_spec.cr` (2) | D |
| NEON register-pressure probe sized for 16 registers; NEON allocates 32 | `spec/compiler_diagnostics_coverage_spec.cr:105` | D |

Separately, `crystal spec --release` (the second suite run in
`tools/verify.sh`) fails three examples that pass in debug. Each is a 1-ULP
mismatch, between `sincos` and separate `sin`/`cos` or against `::Math.cos`.
They reproduce on the untouched tree at `b14794a`:

```sh
crystal spec --release spec/track4_math_f64_spec.cr spec/track4_math_spec.cr   # 29 examples, 3 failures
crystal spec spec/track4_math_f64_spec.cr spec/track4_math_spec.cr             # 29 examples, 0 failures
```

| Failing example (release only) | Assertion |
| --- | --- |
| `spec/track4_math_f64_spec.cr:457` | line 480: `sincos_f64` sine bits differ from `sin_f64` by 1 |
| `spec/track4_math_spec.cr:228` | line 266: `sincos_f32` cosine bits differ from `cos_f32` by 1 |
| `spec/track4_math_spec.cr:273` | line 326: `sincos_f32` cosine is 1 ULP from `::Math.cos` |

No change in this block touches `SIMD::Math`. Because of these failures,
`tools/verify.sh` exits 1 at its release stage until P0-5 is fixed.

## Settled decisions

1. **`BF16.from_f32` is bit-exact FTZ on every backend, through one path.** The
   native FEAT_BF16 kernel pre-flushes subnormal inputs. Do not add a
   non-flushing entry point. Never write `FPCR`: it is process-global.
2. **`BF16.dot_f32` guarantees input DAZ bit-exactly; the rest of its result is
   specified to a tolerance.** Native `vdpbf16ps` and `bfdot` flush subnormal
   results to zero (Intel SDM: "Output denormals are always flushed to zero";
   Arm ARM: "Flushes denormalized inputs and results to zero" unless FEAT_EBF16
   is implemented and `FPCR.EBF` is 1). The scalar oracle and emulated kernels
   keep them. Document and test that difference; do not change
   `bf16_dot_f32_bf16`. Reason: dot products already differ across backends by
   summation order, a flushed result moves the sum by less than 2⁻¹²⁶, and
   bit-exact agreement with hardware flush points is unreachable.
3. **The flushed native conversion kernel must beat the emulated NEON kernel.**
   That is the only performance acceptance test. The unflushed kernel is wrong
   and is not a baseline. Reference numbers, 1 MiB of `Float32` input:
   unflushed 8.8 µs, flushed 15.5 µs, emulated 51.4 µs. Do not widen the loop
   to recover cost: 16 lanes per iteration measured the same 15.5 µs, because
   the loop is bound by SIMD throughput.
4. **`r10` asserts against an unsupported tier chosen at runtime**, matched on
   the CPU-validation message, so it tests something on every host.
5. **Docs probes keep their leak assertions and pass explicit sources**, the
   two CI documents at `.github/workflows/ci.yml:113`. Do not gate them by
   architecture.
6. **x86-64 compile probes cross-target `x86_64-unknown-linux-gnu` on other
   hosts.** They already build with `--no-codegen`, so the cross target yields
   the real x86 diagnostic on aarch64. Do not gate them or mark them pending.
   `tools/verify.sh` keeps running them; `SIMD_SKIP_COMPILE_PROBES=1` stays the
   fast path for CI's feature-masked jobs. A probe file that already picks its
   ISA per host, or a call that passes its own `--target`, keeps its target.

## Workflow

Process the changes in this order: **B → A → D → C → E**. For each change:

1. Apply the edits in its section.
2. Run the commands in [Verification](#verification), plus the change's own
   checks.
3. Confirm the suite results equal that change's row in the expected-results
   table exactly. If not, follow [Failure handling](#failure-handling).
4. Apply [Bookkeeping](#bookkeeping) for the change.
5. Commit: one commit per change.

After E, run the final gate in [Verification](#verification), then write the
[Completion report](#completion-report).

## Change B — `r10` unsupported-tier assertion

`spec/r10_kernel_family_spec.cr:57-59` expects `ArgumentError` for
`backend: SIMD::Backend::NEON`. On aarch64 NEON is supported, so nothing raises.

Replace those three lines (the `expect_raises` block; keep the
`destination.all?` check after it):

```crystal
    # NEON and the x86 tiers are mutually exclusive, so some tier is always unsupported.
    unsupported = SIMD::Backend.values.find { |b| !SIMD::CPU.supported?(b) }.not_nil!
    expect_raises(ArgumentError, /unsupported SIMD backend for this CPU/) do
      SIMD::X86::GeneratedFamily.r10_byte_union(destination, input, 10_u8, 200_u8, yes, no, backend: unsupported)
    end
```

Keep the full regex. It names the message from `SIMD::CPU.validate!`
(`src/simd/runtime/cpu.cr:557`). The generated dispatcher's fall-through arm
raises a different message ("SIMD family: unsupported backend for this
architecture"), so a bare `/unsupported/` still passes when CPU validation is
deleted. `destination` must stay `0x77`: the following lines build a read-only
slice over it.

**Done when:** the example passes on aarch64, and fails when
`validate!(requested)` is removed from `SIMD::CPU.resolve` (reference result:
"got ArgumentError with message: SIMD family: unsupported backend for this
architecture"). Restore `validate!` after the check.

## Change A — docs probes

`spec/dispatch_spec.cr:167` and `spec/p04b_byte_search_spec.cr:123` run
`crystal docs --format=json` with `chdir: repo_root` and no source arguments.
Crystal then requires all of `src/`, including
`src/simd/backends/x86/generated_composition.cr`, which cannot compile off
x86-64, and `status.success?` fails before the docs assertions run.

In both files, replace the start of the `Process.run` call with:

```crystal
Process.run("crystal", ["docs", "--format=json", "src/simd.cr", "src/simd/compiler.cr"], chdir: repo_root,
```

Reference results with these sources: `crystal docs` exits 0 and writes nothing
to `docs/` (`--format=json` goes to stdout); `SIMD::CPU` exposes `features`,
`hardware_features` and `l1d_bytes` and hides `FEATURES`, `HARDWARE_FEATURES`
and `L1D_BYTES`; `SIMD` has all 16 `String` overloads across the 14 methods
p04b expects.

**Done when:** both examples pass on aarch64, and the dispatch_spec example
fails when the `# :nodoc:` line above `FEATURES` (`src/simd/runtime/cpu.cr:338`)
is deleted. Restore the line after the check.

## Change D — compile probes on every host

### D1. Cross-target the x86-64 diagnostic probes

Add to `spec/spec_helper.cr`, after `require "../src/simd"`:

```crystal
# Nested compile probes assert x86-64 compiler diagnostics. Off x86-64 they
# cross-target x86-64 Linux (every caller passes --no-codegen), so the same
# assertions run on every host instead of stopping at the x86-64 guard. A
# caller that names its own --target keeps it.
module CompileProbe
  X86_TARGET = ["--target", "x86_64-unknown-linux-gnu"]

  def self.args(args : Array(String)) : Array(String)
    {% if flag?(:x86_64) %}
      args
    {% else %}
      args.includes?("--target") ? args : args + X86_TARGET
    {% end %}
  end
end
```

In each helper below, replace the argument array of the nested
`Process.run("crystal", ...)` build with the `CompileProbe.args(...)` form:

| File | Line | Replace with |
| --- | --- | --- |
| `spec/r74_ergonomics_spec.cr` | 196 | `CompileProbe.args(["build", "--no-codegen", path])` |
| `spec/r75_scalars_literals_visibility_spec.cr` | 480 | `CompileProbe.args(["build", "--no-codegen", "-o", out_bin, src])` |
| `spec/r76_core_ops_spec.cr` | 277 | `CompileProbe.args(["build", "--no-codegen", "-o", out_bin, src])` |
| `spec/r77_expression_sugar_spec.cr` | 190 | `CompileProbe.args(args + [path])` |
| `spec/r78_float_match_clamp_fma_spec.cr` | 270 | `CompileProbe.args(args + [path])` |

Every caller of the r77 and r78 helpers passes `--no-codegen`. The r77 example
at line 516 passes `--target aarch64-linux-gnu`; `CompileProbe.args` keeps it.

Do not change the helper in `spec/compiler_diagnostics_coverage_spec.cr`. That
file picks its ISA per host (`TARGET_ISA`, line 26) and mixes NEON cases into
one batch; an x86 target turns them into "NEON generated kernels require
AArch64".

### D2. Resize the NEON register-pressure probe

`pressure_alloc_fixed_neon_acc` in `spec/compiler_diagnostics_coverage_spec.cr`
(lines 558-584) expects "unsupported register pressure: reduction accumulator",
but its graph counts 16 registers and NEON allocates 32
(`src/simd/compiler/kernel_compiler/50_hoist_invariants.crfrag:33`), so the
compile succeeds. Use exactly 7 params and 6 lookup64 tables: on the reference
host, 8 params fail first on "shuffle constant" and 7 tables fail on the table
cap of `(32 - 8) // 4 = 6`.

Replace the comment and table definitions:

```crystal
        # NEON 54_alloc_fixed.crfrag (7 hoisted params + 6 lookup64 tables at 4 registers each
        # plus 1 shared = 7 + 25 = 32 NEON registers -> no register left for sum_acc)
        t64_0 = DiagnosticProbe.lookup64_table(0)
        t64_1 = DiagnosticProbe.lookup64_table(1)
        t64_2 = DiagnosticProbe.lookup64_table(2)
        t64_3 = DiagnosticProbe.lookup64_table(3)
        t64_4 = DiagnosticProbe.lookup64_table(4)
        t64_5 = DiagnosticProbe.lookup64_table(5)
```

Replace the tail of the kernel body:

```crystal
                a = lookup64(v6, #{t64_0})
                b = lookup64(a, #{t64_1})
                c = lookup64(b, #{t64_2})
                d = lookup64(c, #{t64_3})
                e = lookup64(d, #{t64_4})
                f = lookup64(e, #{t64_5})
                sum_widen(f)
```

### D3. Record the policy

Do not change `tools/verify.sh`. Add this paragraph to the `## Verification`
section of `README.md`, after its command block:

> Compile probes — specs that spawn a nested `crystal build --no-codegen` and
> assert a compiler diagnostic — run in `crystal spec` and `tools/verify.sh` on
> every host. Probes that assert x86-64 diagnostics cross-target
> `x86_64-unknown-linux-gnu` elsewhere (`CompileProbe.args` in
> `spec/spec_helper.cr`), so they check the same thing on every machine.
> `SIMD_SKIP_COMPILE_PROBES=1` removes them from a run; CI's feature-masked jobs
> set it because the probes do not depend on runtime CPU features and would
> dominate those jobs' runtime.

**Done when:** the unmasked suite reports 958 examples, 1 failure
(`spec/track4_half_float_spec.cr:250`), 0 pending; and `tools/verify.sh` does
not set `SIMD_SKIP_COMPILE_PROBES`.

## Change C — BF16 FTZ on FEAT_BF16 hardware

Requires a FEAT_BF16 host (see [Prerequisites](#prerequisites-and-assumptions)).

### Root cause

`bf16_from_f32_bf16` (`src/simd/backends/arm/neon/half_float.cr:198-223`,
`@[TargetFeature("+bf16")]`) issues `bfcvtn v2.4h, v0.4s` / `bfcvtn2 v2.8h,
v1.4s` with no flush. `bfcvtn` flushes subnormal inputs only when `FPCR.FZ` is
1, and the default is 0. Intel's `vcvtneps2bf16` flushes unconditionally.

Reference results through the public API: `BF16.from_f32` (Auto) returns
`0x0080` for `0x007F_FFFF`, `0x8080` for `0x807F_FFFF` and `0x0040` for
`0x0040_0000`; the contract value for all three is the signed zero. The scalar
tail (lines 218-222) calls `BF16.from_f32_scalar`, which flushes, so only lanes
in the vector body diverge.

### C1. Flush in the kernel

Replace lines 198-217 (the annotation through the `asm` clobber list) with:

```crystal
  # R5: `bfcvtn` flushes subnormal inputs only when FPCR.FZ is set, and the
  # default is FZ = 0. Each lane with |x| < FLT_MIN (zero or subnormal) is
  # flushed to its signed zero before conversion, so the result matches the
  # scalar oracle and `vcvtneps2bf16` whatever FPCR.FZ holds. FPCR is never
  # written: it is process-global.
  @[TargetFeature("+bf16")]
  def self.bf16_from_f32_bf16(dst : Pointer(UInt16), src : Pointer(Float32), n : Int32) : Nil
    blocks = (n // 8).to_u64
    d = dst
    s = src
    c = blocks
    asm("cbz $2, 2f
         movi v5.4s, #0x80, lsl #16
         1:
         ldp q0, q1, [$1]
         facgt v3.4s, v5.4s, v0.4s
         facgt v4.4s, v5.4s, v1.4s
         ushr v3.4s, v3.4s, #1
         ushr v4.4s, v4.4s, #1
         bic v0.16b, v0.16b, v3.16b
         bic v1.16b, v1.16b, v4.16b
         bfcvtn v2.4h, v0.4s
         bfcvtn2 v2.8h, v1.4s
         str q2, [$0]
         add $1, $1, #32
         add $0, $0, #16
         subs $2, $2, #1
         b.ne 1b
         2:"
            : "=r"(d), "=r"(s), "=r"(c)
            : "0"(dst), "1"(src), "2"(blocks)
            : "v0", "v1", "v2", "v3", "v4", "v5", "cc", "memory" : "volatile")
```

Keep the scalar tail after the `asm` unchanged.

How the sequence works:

- `movi v5.4s, #0x80, lsl #16` loads `FLT_MIN` (`0x0080_0000`) once, before the
  loop.
- `facgt v3, v5, v0` is all-ones where `|x| < FLT_MIN` (zeros and subnormals)
  and false for normals, infinities and NaN, which pass through untouched.
- `ushr #1` turns all-ones into `0x7FFF_FFFF`; `bic` clears the magnitude and
  keeps the sign, producing `±0.0`. With `FPCR.FZ` = 1 a subnormal compares as
  zero, which is still below `FLT_MIN`.

Do not replace the masks with `and` immediates: AdvSIMD `AND` has no immediate
form, and `and v3.4s, v0.4s, #0x7f800000` fails to assemble with "invalid
operand for instruction".

Reference result: compared with `BF16.from_f32_scalar` over all 2³² `Float32`
bit patterns, 0 mismatches.

### C2. State the contract

In `src/simd/half_float.cr`, replace R5 (lines 9-10) with:

```crystal
# - R5: `BF16.from_f32` enforces FTZ on F32 subnormals + RNE + NaN quieting, bit-exact on all backends.
#   `BF16.dot_f32` enforces DAZ on BF16 subnormal inputs, bit-exact on all backends. Its result is
#   otherwise specified to a tolerance: summation order differs by backend, and native
#   `vdpbf16ps`/`bfdot` also flush subnormal intermediate results to zero.
```

Replace the oracle's comment (lines 890-891) with:

```crystal
  # Float32 -> BFloat16 scalar oracle (R5: FTZ on F32 subnormals + RNE + NaN quieting).
  # Matches Intel `vcvtneps2bf16` bit-for-bit. ARM `bfcvtn` flushes only when FPCR.FZ is set,
  # so the native AArch64 kernel pre-flushes subnormal inputs to match.
```

### C3. Make the DAZ spec able to fail on the vector path

The example at `spec/track4_half_float_spec.cr:292` cannot detect a vector
kernel that skips DAZ: its two vector-body subnormals contribute +1.984375 and
−1.984375 without DAZ, which cancel exactly, and its third (index 33) reaches
only the scalar tail. Replace its input setup and expected value:

```crystal
    # 35 elements: indices 0..31 run in the vector body of every kernel (32 lanes for
    # AVX-512BF16, 8 for AVX2/NEON, 4 for SSE2) and 32..34 in the scalar tail.
    n = 35
    a = Slice(UInt16).new(n, 0x3F80_u16) # 1.0
    b = Slice(UInt16).new(n, 0x3F80_u16) # 1.0
    # Each BF16 subnormal is paired with a huge normal of the same sign, so without DAZ
    # every product is a positive O(1) value and no two contributions can cancel.
    a[0] = 0x007F_u16  # +subnormal
    b[0] = 0x7F00_u16  # +2^127      -> +1.984375 without DAZ
    a[15] = 0x807F_u16 # -subnormal
    b[15] = 0xFF00_u16 # -2^127      -> +1.984375 without DAZ
    a[20] = 0x0040_u16 # +subnormal
    b[20] = 0x7F00_u16 # +2^127      -> +1.0 without DAZ
    a[33] = 0x0040_u16 # tail
    b[33] = 0x7F00_u16

    # With DAZ the four subnormal lanes contribute 0.0, leaving 31 lanes of 1.0 * 1.0.
    expected = 31.0_f32
```

### C4. Pin the allowed outcomes for a subnormal product

Add this example directly after the DAZ example:

```crystal
  it "keeps subnormal products in the scalar oracle and allows native BF16 dot instructions to flush them (R5)" do
    # 0x0080 (2^-126) * 0x3F00 (0.5) = 2^-127, a subnormal product. Index 0 of 32 lanes is in
    # every kernel's vector body. IEEE F32 accumulation keeps it; vdpbf16ps and bfdot flush it.
    n = 32
    a = Slice(UInt16).new(n, 0_u16)
    b = Slice(UInt16).new(n, 0_u16)
    a[0] = 0x0080_u16
    b[0] = 0x3F00_u16
    exact = 0x0040_0000_u32 # 2^-127
    SIMD::BF16.dot_f32(a, b, backend: SIMD::Backend::Scalar).unsafe_as(UInt32).should eq(exact)
    active_half_float_backends.each do |backend|
      bits = SIMD::BF16.dot_f32(a, b, backend: backend).unsafe_as(UInt32)
      [exact, 0x0000_0000_u32, 0x8000_0000_u32].should contain(bits), "BF16.dot_f32 subnormal product backend=#{backend} got=0x#{bits.to_s(16)}"
    end
  end
```

Reference results: the native `bfdot` path returns `0x0000_0000`; the Scalar
and emulated NEON kernels return `0x0040_0000`; with
`SIMD_DISABLE_FEATURES=arm_bf16` every backend returns `0x0040_0000`.

### C5. Boundary cases in the ARM64 probe

`tools/probes/track4_arm64/native_conformance.cr` checks `BF16.from_f32` only
with `make_f32` inputs, which are never subnormal. Add inside
`Track4Arm64Check`, before `def self.run_wave3_math`:

```crystal
    # R5 boundary inputs. Each is placed at every position of 8-, 16- and 17-element
    # buffers, so it reaches every lane of the vector body as well as the scalar tail.
    BF16_FTZ_BOUNDARIES = [
      0x0000_0001_u32, 0x8000_0001_u32, # smallest subnormals
      0x007F_FFFF_u32, 0x807F_FFFF_u32, # largest subnormals (round to 0x0080 without FTZ)
      0x0040_0000_u32, 0x8040_0000_u32, # mid subnormals
      0x0080_0000_u32, 0x8080_0000_u32, # smallest normals (preserved)
    ]

    def self.run_bf16_ftz_boundaries : Nil
      BF16_FTZ_BOUNDARIES.each do |bits|
        {8, 16, 17}.each do |n|
          n.times do |pos|
            src = make_f32(n, pos)
            src[pos] = bits.unsafe_as(Float32)
            want = Slice(UInt16).new(n, 0_u16)
            SIMD::BF16.from_f32(want, src, backend: SIMD::Backend::Scalar)
            active_backends.each do |bk|
              got = Slice(UInt16).new(n, 0_u16)
              SIMD::BF16.from_f32(got, src, backend: bk)
              check(got, want, "BF16.from_f32 R5 boundary 0x#{bits.to_s(16)} n=#{n} pos=#{pos} #{bk}")
            end
          end
        end
      end
    end
```

Add this call after `Track4Arm64Check.run_wave2_half_float` at the bottom of
the file:

```crystal
  Track4Arm64Check.run_bf16_ftz_boundaries
```

Reference results: against the unflushed kernel the section fails with
"BF16.from_f32 R5 boundary 0x7fffff n=8 pos=0 NEON: got … 128 …, want … 0 …";
with C1 it passes.

### C6. Measure

Save this outside the repository as `bf16_bench.cr`:

```crystal
require "simd"
n = 256 * 1024 # 1 MiB of Float32
src = Slice(Float32).new(n) { |i| ((i.to_u64 * 2654435761_u64) & 0xFFFFFFFF_u64).to_u32.unsafe_as(Float32) }
dst = Slice(UInt16).new(n)
best = (1..7).min_of { t = Time.instant; 2000.times { SIMD::BF16.from_f32(dst, src) }; (Time.instant - t).total_microseconds / 2000 }
puts "BF16.from_f32 1 MiB: #{best.round(2)} us arm_bf16=#{SIMD::CPU.arm_bf16?}"
```

Run from the repository root:

```sh
export CRYSTAL_PATH="$PWD/src:$(crystal env CRYSTAL_PATH)"
crystal run --release /path/to/bf16_bench.cr
SIMD_DISABLE_FEATURES=arm_bf16 crystal run --release /path/to/bf16_bench.cr
```

The first time must be lower than the second (settled decision 3). Put both
lines of output in the commit message. Reference: 16.2 µs and 50.1 µs.

### Scope of C

`bf16_from_f32_bf16` and `bf16_dot_f32_bf16` are the only
`@[TargetFeature("+bf16")]` kernels in `src/`; only the first changes. The BF16
arithmetic ops (`BF16.add`, `sub`, `mul`, `div`, `fma`) have no `+bf16` kernel,
so the BF16 masks do not change their path, and their explicit subnormal cases
already exist in `spec/track4_bf16_arith_spec.cr:229` with n = 64, which
reaches the vector body. Do not edit them.

**Done when**, on FEAT_BF16 hardware:

- `spec/track4_half_float_spec.cr` passes unmasked, with
  `SIMD_DISABLE_FEATURES=arm_bf16`, with `SIMD_DISABLE_FEATURES=bf16`, and with
  `--release`;
- the ARM64 probe passes unmasked and with `SIMD_DISABLE_FEATURES=arm_bf16`;
- C6 shows the flushed native kernel faster than the emulated kernel.

## Change E — ARM64 CI coverage

The `r15-native-arm64` job (`.github/workflows/ci.yml:369`) runs probe scripts,
never `crystal spec`. On ARM64 the suite runs only in the `verify` job's
`macos-15` entry, which is expected to be an Apple M1 without FEAT_BF16. E
records each runner's actual feature set. The job's existing Track 4 probe
steps run C5's boundary section with no further edits.

Insert after the job's `Verify real ARM64 runner` step:

```yaml
      - name: Record ARM64 feature set
        run: crystal eval 'require "./src/simd/core"; puts SIMD::CPU.features'
      - name: Native ARM64 spec suite
        if: runner.os == 'Linux'
        run: SIMD_SKIP_COMPILE_PROBES=1 crystal spec --warnings all --error-on-warnings
      - name: Native ARM64 Track 4 specs (FEAT_BF16 masked)
        if: runner.os == 'Linux'
        run: SIMD_DISABLE_FEATURES=arm_bf16 SIMD_SKIP_COMPILE_PROBES=1 crystal spec spec/track4_*.cr --warnings all --error-on-warnings
```

The spec steps are Linux-only because the `verify` job already runs the full
suite on `macos-15`. On the reference host the feature-record command prints
`NEON | DOTPROD | I8MM | PMULL | FP16 | BF16`.

**Done when:** the three steps are in the workflow. After the first CI run, if
neither `ubuntu-24.04-arm` nor `macos-15` reports `BF16`, add a P1 item to
[TRIAGE.md](TRIAGE.md) stating that CI cannot exercise the native BF16 path and
needs a BF16-capable runner.

## Verification

Run after every change:

```sh
crystal tool format --check src spec examples tools
node tools/kernel_compiler_fragments.mjs --check
crystal build --no-codegen examples/demo.cr
crystal build --no-codegen --target x86_64-unknown-linux-gnu examples/demo.cr
SIMD_SKIP_COMPILE_PROBES=1 crystal spec --warnings all --error-on-warnings
crystal spec --warnings all --error-on-warnings
```

Expected suite results on aarch64 after each commit (0 pending in every row):

| After | Masked run | Unmasked run |
| --- | --- | --- |
| (start) | 907 examples, 3 failures | 958 examples, 31 failures |
| B | 907 examples, 2 failures | 958 examples, 30 failures |
| A | 907 examples, 1 failure | 958 examples, 28 failures |
| D | 907 examples, 1 failure | 958 examples, 1 failure |
| C | 908 examples, 0 failures | 959 examples, 0 failures |
| E | 908 examples, 0 failures | 959 examples, 0 failures |

C4 is the only new example.

C's own checks:

```sh
SIMD_DISABLE_FEATURES=arm_bf16 crystal spec spec/track4_half_float_spec.cr
SIMD_DISABLE_FEATURES=bf16 crystal spec spec/track4_half_float_spec.cr
crystal spec --release spec/track4_half_float_spec.cr
crystal run --release --warnings all --error-on-warnings tools/probes/track4_arm64/native_conformance.cr
SIMD_DISABLE_FEATURES=arm_bf16 crystal run --release --warnings all --error-on-warnings tools/probes/track4_arm64/native_conformance.cr
```

Run the `--release` spec for C: inline-assembly clobber and register-allocation
errors often appear only under optimization.

Final gate, after E. `tools/verify.sh` stops at its first failing stage, and
its release stage fails on the three P0-5 examples, so run its stages directly:

```sh
shards check
bash tools/verify_spec_inventory.sh
crystal spec --warnings all --error-on-warnings --error-trace
crystal spec --release --warnings all --error-on-warnings --error-trace
crystal run --release --warnings all --error-on-warnings examples/smoke.cr -- 1031
bash tools/verify_consumer.sh
```

Expected: every command exits 0 except the release suite, which must report
959 examples with exactly the three P0-5 failures. Reference results: debug
959 examples, 0 failures; release 959 examples, those 3 failures;
`SMOKE PASS: 1031 elements on NEON`; `FRESH COMPILER CONSUMER PASS` and
`STANDALONE GRANULAR IMPORTS PASS`; 143 spec files covered exactly once.

x86-64 results come from CI's `verify` job on `ubuntu-latest`. On x86-64,
`CompileProbe.args` returns its argument unchanged and C1 is not compiled, so
only B and A change x86-64 behavior.

## Bookkeeping

Include in each change's commit:

- [TRIAGE.md](TRIAGE.md): delete the change's item (B: P0-3, A: P0-2, D: P0-4,
  E: P0-1) and update the "Known-red baseline" section to the masked result
  after the commit. When no failures remain, replace that section's body with
  one line stating the suite is green on aarch64 in both runs. C leaves P0-1 in
  place, because P0-1 includes confirming which CI runners exercise the native
  BF16 path, which E does.
- `CHANGELOG.md`: add one line under `## [Unreleased]`, in a `### Fixed`
  section placed after `### Changed` (create it in the first commit that needs
  it), naming the user-visible effect. C's line states that `BF16.from_f32` now
  flushes subnormal inputs on FEAT_BF16 hardware and that `BF16.dot_f32`'s
  contract names the native result flush.
- D only: the `README.md` paragraph from D3, and a new TRIAGE item **P0-5.
  Release-only `SIMD::Math` sin/cos ULP divergence on aarch64**, placed after
  P0-4. Give it the reproduction commands and failure table from
  [Current state](#current-state), and the done-when "the release suite passes
  and `bash tools/verify.sh` exits 0 on aarch64". That done-when replaces
  P0-4's `verify.sh` criterion, which this block cannot meet.

## Failure handling

- **Quoted text not found:** stop the change. Report the file and the text that
  is missing. Do not write an equivalent edit from scratch.
- **Suite result differs from the expected row:** do not commit. Identify each
  unexpected failing example. Fix it only if the cause is inside the current
  change's edits; otherwise stop and report the example, the error message,
  and the command that produced it. Never edit the expected-results table to
  match an observed result.
- **Example count differs from the expected row:** an example was deleted,
  gated or duplicated. Stop and find it before continuing.
- **Host lacks FEAT_BF16:** complete B, A and D, then stop and report that C
  needs a FEAT_BF16 host.
- **C6 fails** (native time not lower than emulated): keep the flush, do not
  commit C, and report both numbers.
- **A final-gate command fails other than with the three P0-5 failures:** stop
  and report the command and its output. Do not edit `tools/verify.sh`, and do
  not fix P0-5 in this block.

## Completion report

After the final gate, or when stopping early, report:

- each commit made: hash, change letter, and its masked and unmasked suite
  results;
- C6's two numbers;
- each final-gate command's result;
- any change not made, with the failure-handling rule that stopped it.
