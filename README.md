# `SIMD` — Native Crystal SIMD & Macro Kernel Compiler

The kernels are written in Crystal with inline assembly. They require **no C implementation, external SIMD library or third-party shards**. Small Crystal bindings call OS functions for feature detection and LLVM intrinsics for code generation.

`SIMD` is organized into two layers:

1. **Ready-made operations (`require "SIMD"` or granular domain imports):** Checked buffer operations on caller-owned `Slice`s and UTF-8 `String`s—byte search, multi-needle scanning, numeric arithmetic, packed masks, masked `compress`/`expand`, carry-less/GF(2)/CRC32C, `SIMD::UTF8`, `SIMD::Base64`, `SIMD::JSON`, `SIMD::FP16`/`SIMD::BF16`, `SIMD::Mathematics`, bit/byte distances, and `SIMD::Complex`. Runtime dispatch selects among scalar, x86-64 and AArch64 kernels, including optional SVE, SVE2, SME and SME2 paths.
2. **Compile-time macro kernel compiler (`require "SIMD/compiler"`):** Write a fused multi-op graph using explicit ops or Crystal expression sugar inside `SIMD::Kernel::Compiler.compile_family`, and the macro emits a scalar implementation, the vector kernels and extension variants available for the graph and target, and a checked dispatcher. Supports 8-, 16-, 32-, and 64-bit signed/unsigned integers (`UInt8`–`Int64`) as well as `Float32` and `Float64`.

Requires **Crystal `>= 1.20.0`** for `@[TargetFeature]`. AArch64 builds also
require **LLVM 16 or later**. On Apple silicon, use a compatible Crystal
build such as Homebrew's `crystal`. The official macOS build with LLVM 15
works on Intel Macs.

The source declares `SIMD::VERSION = "0.3.0"`. See the [changelog](CHANGELOG.md)
for unreleased changes and [installation instructions](#installation--granular-imports)
for the development version.

SIMD is not always faster. LLVM already vectorizes simple loops, and on short
or memory-bound inputs a plain loop can win. Measure on your own CPU and input
sizes. [docs/BENCHMARKS.md](docs/BENCHMARKS.md) lists results, including losses.

**Where to go next:** [docs/API.md](docs/API.md) for the signature and rules of
every ready-made operation, [docs/COOKBOOK.md](docs/COOKBOOK.md) for worked
examples, [docs/OPERATIONS.md](docs/OPERATIONS.md) for writing a kernel, and
[AGENTS.md](AGENTS.md) before changing this repository.

---

## 30-Second Quickstart

```crystal
require "SIMD"
require "SIMD/compiler"

# 1. Checked operations with runtime dispatch. encode_to_string allocates its result.
SIMD.find_any_of("key=value;next", "=;&|\n") # => 3 (0-based UTF-8 byte offset)
SIMD::UTF8.valid?("hello 🌍")                 # => true
SIMD::Base64.encode_to_string("crystal".to_slice) # => "Y3J5c3RhbA=="

# 2. This FMA graph emits Scalar plus NEON on AArch64, or Scalar plus AVX2/FMA
# and AVX-512 on x86-64. The x86 SSE2 helper delegates to Scalar.
module Kernels
  SIMD::Kernel::Compiler.compile_family :affine_clamp,
    params: {dst: Slice(Float32), input: Slice(Float32), scale: Float32, bias: Float32},
    fuse_fma: true do
    x = load(:input)
    store(:dst, clamp(x * :scale + :bias, 0.0_f32, 1.0_f32))
  end
end

src = Slice[-0.5_f32, 0.25_f32, 0.8_f32, 2.0_f32]
dst = Slice(Float32).new(src.size)
Kernels.affine_clamp(dst, src, 2.0_f32, 0.1_f32)
# dst => Slice[0.0_f32, 0.6_f32, 1.0_f32, 1.0_f32]
```

---

## Installation & Granular Imports

Use `SIMD` as the dependency key and in `require "SIMD"`. Paths are
case-sensitive. Use full words with hyphens, as in `SIMD/integer-compiler`,
and keep the usual spelling of names such as `SIMD/JSON` and `SIMD/UTF-8`.
The linear algebra entrypoint is `require "SIMD/algebra/linear"`. Call its
operations through `SIMD::Algebra::Linear`.

Use a local checkout:

```yaml
dependencies:
  SIMD:
    path: /path/to/SIMD.cr
```

The GitHub form works only once the public `main` declares `name: SIMD` in
its `shard.yml`. It still has the older lowercase name, which `shards`
rejects under this key.

```yaml
dependencies:
  SIMD:
    github: Shaardvarked/SIMD.cr
    branch: main
```

Run `shards install`. With the GitHub form, commit `shard.lock` so later
installs use the same revision.

### Granular Imports & Compile-Time Trade-offs

Each domain loads `SIMD/core`. Choose a single domain to avoid compiling unrelated kernels.
The three compiler imports provide macros only on x86-64 and AArch64.

| Import                          | Provides                                                                                                                                                                                                  | Compile-Time Footprint                                                       |
| ------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------- |
| `require "SIMD"`                | Full ready-made surface (core byte search, numeric, packed masks and every domain below); excludes macro compiler                                                                                                    | Largest ready-made import; pulls every ready-made kernel                     |
| `require "SIMD/core"`           | `SIMD::VERSION`, `SIMD::Backend`, `SIMD::Byte::Class`, `SIMD::CPU`, `SIMD.backend`, `SIMD.supported_backends`                                                                                               | Minimal; no data kernels                                                     |
| `require "SIMD/compiler"`       | `SIMD::Kernel::Compiler` (`compile`, `compile_float`, `compile_family`)                                                                                                                                     | Standalone on `SIMD/core`; pays only for kernels you instantiate             |
| `require "SIMD/integer-compiler"`   | `SIMD::Kernel::Compiler.compile` (integer graphs only)                                                                                                                                                      | Standalone on `SIMD/core`; skips floating-point and family fragments   |
| `require "SIMD/floating-point-compiler"` | `SIMD::Kernel::Compiler.compile_float` (`Float32`/`Float64` graphs only)                                                                                                                                    | Standalone on `SIMD/core`; skips integer and family fragments |
| `require "SIMD/compress"`       | `SIMD.compress`, `SIMD.compress_copy`, `SIMD.expand`, `SIMD.expand_copy`                                                                                                                                  | Small; compaction and expansion only                                         |
| `require "SIMD/CLMUL"`          | `SIMD.clmul64`, `SIMD.prefix_xor`, `SIMD.crc32c`, `SIMD.gf2p8affine`, `SIMD.bit_reverse_bytes`                                                                                                            | Small; carry-less, GF(2), and CRC32C only                                    |
| `require "SIMD/UTF-8"`          | `SIMD::UTF8.valid?`, `SIMD.valid_utf8?`                                                                                                                                                                   | Small; RFC 3629 UTF-8 validator only                                         |
| `require "SIMD/Base64"`         | `SIMD::Base64` (`encode`, `encode_urlsafe`, `decode`, `decode_urlsafe`, `encode_to_string`, `decode_to_bytes`, `encoded_size`, `max_decoded_size`)                                                        | Small; RFC 4648 Base64 codec only                                            |
| `require "SIMD/JSON"`           | `SIMD::JSON` (`index_structural`, `index_structural_copy`)                                                                                                                                                | Small–medium; automatically loads `SIMD/UTF-8` and `SIMD/CLMUL`               |
| `require "SIMD/half-precision"`     | `SIMD::FP16` and `SIMD::BF16` (`to_f32`, `from_f32`, `add`, `sub`, `mul`, `div`, `fma`, `dot_f32`, `l2_squared_f32`, scalar helpers)                                                                      | Medium; binary16 & bfloat16 conversion, arithmetic, and dot/L2 kernels       |
| `require "SIMD/mathematics"`           | `SIMD::Mathematics` (`exp_f32/f64`, `log_f32/f64`, `sin_f32/f64`, `cos_f32/f64`, `sincos_f32/f64`, `tanh_f32/f64`, `sigmoid_f32/f64`, `softmax_f32/f64`, `gelu_f32/f64`, `rmsnorm_f32/f64`, `layernorm_f32/f64`) | Medium. Transcendentals, activations and normalization              |
| `require "SIMD/normalization"`           | `SIMD::Mathematics.rmsnorm_f32/f64`, `SIMD::Mathematics.layernorm_f32/f64`                                                                                                                                              | Small; RMSNorm & LayerNorm only (also included via `SIMD/mathematics`)              |
| `require "SIMD/distances"`      | `SIMD.hamming_bits`, `SIMD.hamming_bytes`, `SIMD.jaccard_bits`, `SIMD.tanimoto_distance_bits`, `dot_f32/f64`, `l2_squared_f32/f64`, `l2_f32/f64`, `cosine_similarity_f32/f64`, `cosine_distance_f32/f64`  | Small–medium; bit/byte and float vector distance reductions                  |
| `require "SIMD/complex"`        | `SIMD::Complex` (`mul_f32`, `mul_conj_f32`, `magnitude_sq_f32`, `mul_f64`, `mul_conj_f64`, `magnitude_sq_f64`)                                                                                            | Medium; interleaved complex arithmetic only                                  |
| `require "SIMD/algebra/linear"`         | `SIMD::Algebra::Linear` (`axpy_f32/f64`, `gemv_f32/f64`, `gemm_f32/f64`)                                                                                                                                           | Medium; row-major BLAS Level 1–3 FMA micro-kernels                           |
| `require "SIMD/quantization"`          | `SIMD::Quantization` (`dot_u8_i8`, `dot_i8_i8`, `quantize_sym_f32_to_i8`, `dequantize_sym_i8_to_f32`, `gemv_u8_i8_i32`)                                                                                          | Small–medium. INT8 inference with VNNI, I8MM, DotProd and optional SME2     |

---

## Supported Platforms & ISA Tiers

| Platform & Native CI                                                  | Ready-Made (`require "SIMD"`)                                                                                                                                | Kernel Compiler (`require "SIMD/compiler"`)                                                                                                  |
| --------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------- |
| **x86-64 Linux** (`ubuntu-latest`, Crystal 1.20 & latest)             | Scalar, SSE2, SSE3, SSSE3, SSE4.1, POPCNT, BMI2, PCLMULQDQ/VPCLMULQDQ, GFNI, F16C, AVX2, FMA3, AVX-VNNI, AVX-512 (F/BW/DQ/VL, VNNI, VBMI, VBMI2, CD, BITALG/VPOPCNTDQ, BF16, FP16) | Scalar, SSE2, SSE4.1, AVX2, FMA3, AVX-512 (F/BW/DQ/VL), AVX-VNNI, AVX512-VNNI, AVX512-VBMI, AVX512-VBMI2, AVX512-CD, AVX512-BITALG/VPOPCNTDQ, F16C for FP16 storage |
| **x86-64 Windows** (`windows-2025`, native CI)                        | Same x86-64 tiers with CPU and OS checks for AVX-512                                                                                            | Same x86-64 tiers with Win64 calling conventions                                                                                     |
| **x86-64 macOS** (`macos-26-intel`, native CI)                        | Same x86-64 ISA tiers + `sysctl hw.optional.avx512f` detection fallback                                                                                      | Same x86-64 ISA tiers                                                                                                                        |
| **AArch64 Linux & macOS** (`ubuntu-24.04-arm`, `macos-15`, native CI) | Scalar and NEON, including FP16 conversion. Optional PMULL, BF16, DotProd and I8MM. Linux also supports SVE `exp_f32` and SVE2 byte search. SME accelerates `gemm` and SME2 accelerates `gemv_u8_i8_i32`, `dot_u8_i8`, `dot_i8_i8`, `dot_f32` and `dot_f64` on eligible CPUs (including Apple M4 and M5) and under QEMU in CI. | Scalar, NEON integer (`UInt8`–`Int64`), native NEON `Float32`/`Float64`, plus DotProd (`dotprod`) and I8MM (`i8mm`) for `dot_widen`, and FP16 and BF16 storage (native BF16 rounding where available) |
| **AArch64 Windows** (`windows-11-arm`, native CI)                     | AArch64 kernels with `IsProcessorFeaturePresent` checks for DotProd, I8MM, PMULL, FP16, BF16, SVE, SVE2, SME, SME2 and SME_F64F64. SVE, I8MM, FP16 and BF16 flags require Windows 11 24H2 or later on desktop. Unrecognized flags count as absent.        | Same AArch64 kernels                                                                                                                         |
| **Other architectures**                                               | Checked Scalar fallback                                                                                                                                      | Unavailable                                                                                                                              |

---

## Generated Kernels (`require "SIMD/compiler"`)

`SIMD::Kernel::Compiler.compile_family` builds a checked, multi-tier dispatcher `self.<name>(..., *, backend : SIMD::Backend = SIMD::Backend::Auto)` that validates slice lengths, writability, and aliasing/overlap before dispatch. `Auto` considers CPU features and input length. A supported explicit `backend:` sets a tier ceiling and skips `Auto` size thresholds.

```crystal
require "SIMD/compiler"

module Example::Byte::Kernels
  # Inferred element_type (UInt8), inline ASCII literals, and expression sugar
  SIMD::Kernel::Compiler.compile_family :count_digits,
    params: {input: Bytes} do
    x = load(:input)
    count_match((x >= '0') & (x <= '9'))
  end

  # Two inputs: the first slice is `input`, any other is `src_<name>`
  SIMD::Kernel::Compiler.compile_family :add_with_floor,
    params: {dst: Bytes, input: Bytes, src_b: Bytes, floor: UInt8} do
    store(:dst, max_value(add_sat(load(:input), load(:src_b)), :floor))
  end

  # Interleaved RGBA channel processing with load_lane / store_lanes + add_sat
  SIMD::Kernel::Compiler.compile_family :brighten_rgb_keep_alpha,
    params: {dst: Bytes, input: Bytes, boost: UInt8} do
    r = add_sat(load_lane(:input, 0, 4), :boost)
    g = add_sat(load_lane(:input, 1, 4), :boost)
    b = add_sat(load_lane(:input, 2, 4), :boost)
    a = load_lane(:input, 3, 4)
    store_lanes(:dst, r, g, b, a)
  end
end

Example::Byte::Kernels.count_digits("a1b22".to_slice) # => 3

sums = Bytes.new(3)
Example::Byte::Kernels.add_with_floor(sums, Bytes[1, 200, 3], Bytes[4, 100, 6], 8_u8)
sums # => Bytes[8, 255, 9]
```

### Parameter names

The compiler reads a parameter's role from its name:

| Name                   | Role                                                                      |
| ---------------------- | ------------------------------------------------------------------------- |
| `input`                | The first input slice. Every kernel needs it.                             |
| `src_<name>`           | Any further input slice, such as `src_b`                                  |
| `dst`, `dst_<name>`    | Output slices. Leave them out when the kernel returns a count or an index. |
| Anything else          | A scalar, used in the block as a symbol: `floor: UInt8` becomes `:floor`  |

A slice under any other name does not compile. The full rules, with element
types, are in [docs/OPERATIONS.md](docs/OPERATIONS.md).

### Key Compiler Capabilities

- **`element_type:`** Leave it out when every slice and scalar in `params:` has the same element type, which can be `UInt8` to `Int64`, `Float32` or `Float64` (`Bytes` means `UInt8`). It is also inferred for `UInt8 × Int8` `dot_widen`. Give it when the types differ, as when a kernel reads `Int32` and writes `UInt8`.
- **FP16 and BF16 storage.** In a `Float32` graph, `load_fp16` and `load_bf16` decode `Slice(UInt16)` words. `store_fp16` and `store_bf16` round back to 16-bit storage. Specify `element_type: Float32` for these graphs. Plain `load` still converts the numeric value.
- **Unified runtime scalars & inline literals:** Pass runtime scalar parameters (`:scale`, `:lo`, `:boost`) or inline numeric / ASCII `Char` literals (`'0'`, `0x20_u8`, `1.0_f32`) directly as operands.
- **Expression sugar (single-source desugarer, max nesting depth 8):**
  - *Integer graphs:* `&+`, `&-`, `&*`, unary `&-` (`neg_wrap`), `&`, `|`, `^`, `~`, `!` (`mask_not`), `a & ~b` (auto-fused `bit_and_not` / `mask_and_not`), `<<`, `>>`, `==`, `!=`, `<`, `<=`, `>`, `>=`, and `clamp(x, lo, hi)`. Checked `+`, `-`, `*` are rejected on integer graphs so wrapping vs. saturating intent stays explicit.
  - *Bit, shift, and rotate ops:* `shl_const`/`shr_const`/`sar_const`, per-lane variable shifts (`shl_var`, `shr_var`, `sar_var`), constant/variable rotates (`rotl_const`, `rotr_const`, `rotl_var`, `rotr_var`), `lzcnt`, `tzcnt`, `popcount`, and `byte_swap`.
  - *Float graphs (`Float32`, `Float64`):* `+`, `-`, unary `-`, `*`, `/`, `==`, `!=`, `<`, `<=`, `>`, `>=`, mask `&`, `|`, `^`, `~`, `!`, and `clamp(x, lo, hi)`.
- **Opt-in FMA contraction (`fuse_fma: true`):** Contracts `(a * b) + c`, `(a * b) - c`, `c + (a * b)`, and `c - (a * b)` into `mul_add_float` / `mul_sub_float` / `neg_mul_add_float` (FMA3 on x86-64, fused NEON `fmla`/`fmls` on AArch64, with matching fused scalar remainder). Defaults to `false` to preserve strict IEEE two-rounding behavior unless requested.
- **Float reductions:** `any_match`, `first_match`, `all_match`, `sum_float` and `dot_float` work on `Float32` and `Float64` across Scalar, SSE2, AVX2, AVX-512 and NEON. Float `count_match` has no AVX-512 kernel, so on x86-64 it stops at AVX2. Float graphs have no horizontal minimum or maximum.
- **Deinterleaving & interleaving:** `load_lane(:input, lane, lanes)` and `store_lanes(:dst, p0, p1[, p2[, p3]])` support 2-, 3-, and 4-channel interleaved layouts, including [Float32 channels](docs/OPERATIONS.md#interleaved-float32-channels) for complex pairs, RGB and RGBA.
- **Single-tier kernels.** `compile` (integers) and `compile_float` build one kernel for the tier in `isa:`, which is required: `:sse2`, `:sse41`, `:avx2`, `:avx512` or `:neon`. They check nothing. See [the example](docs/OPERATIONS.md#one-kernel-for-one-tier).
- **Kernel visibility.** `private_kernels: true` (the default) exposes only the checked family dispatcher. Helpers exposed by `private_kernels: false` and single-tier kernels built with `compile` or `compile_float` are unchecked. Direct callers must satisfy buffer, range and CPU-feature requirements.
- **Tails and tracing.** `masked_tail:` (a Boolean or positive element threshold) controls eligible AVX-512 opmask tails. Compile-time tracing defaults to `false`. `trace: :family` lists emitted tiers, while `trace: true` adds per-kernel diagnostics including IR and register allocation.

See [docs/OPERATIONS.md](docs/OPERATIONS.md) for the complete DSL operation matrix and [docs/COOKBOOK.md](docs/COOKBOOK.md) for end-to-end recipes.

---

## Ready-Made (`require "SIMD"`) ↔ Compiler (`require "SIMD/compiler"`) Rosetta Stone

Ready-made operations take the output first, `SIMD.add(dst, a, b)`, and `dst`
must have the same length as the inputs. [docs/API.md](docs/API.md) has every
signature.

| Ready-Made API (`require "SIMD"`)                            | Compiler DSL Op (`require "SIMD/compiler"`)                                | Key Semantic / Type Notes                                                                                                                                                                                                                    |
| ------------------------------------------------------------ | -------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `SIMD.add` / `SIMD.sub` / `SIMD.mul`                         | `add_wrap` (`&+`) / `sub_wrap` (`&-`) / `mul_wrap` (`&*`)                  | Integer wrapping arithmetic. Floats use `add_float` (`+`), `sub_float` (`-`), `mul_float` (`*`), `div_float` (`/`).                                                                                                                          |
| `SIMD.add_saturating` / `SIMD.sub_saturating`                | `add_sat` / `sub_sat`                                                      | Compiler supports `UInt8`, `Int8`, `UInt16`, `Int16`; ready-made `SIMD.*` also emulates 32-bit saturation.                                                                                                                                   |
| `SIMD.bit_and` / `bit_or` / `bit_xor` / `bit_not`            | `bit_and` (`&`) / `bit_or` (`\|`) / `bit_xor` (`^`) / `bit_not` (`~`)       | Vector bitwise ops; masks use `mask_and` / `mask_or` / `mask_xor` (also `&`, `\|`, `^` in sugar).                                                                                                                                            |
| `SIMD.bit_andnot(dst, a, b)`                                 | `bit_and_not(a, b)` (`a & ~b`) / `mask_and_not(m, n)`                      | Both compute **`a & ~b`** / `m && !n` (opposite of x86 `pandn` operand order, handled internally).                                                                                                                                           |
| `SIMD.negate_wrapping` / `SIMD.abs_wrapping`                 | `neg_wrap(a)` (`&-a`) / `abs_wrap(a)`                                      | Modular two's-complement negation/abs (`MIN` stays `MIN`).                                                                                                                                                                                   |
| `SIMD.average_ceil`                                          | `avg_round`                                                                | `(a + b + 1) >> 1` for `UInt8`, `UInt16`.                                                                                                                                                                                                    |
| `SIMD.min` / `SIMD.max` (integer)                            | `min_value` / `max_value` (lane); `min_reduce` / `max_reduce` (horizontal) | Lane-wise extrema and horizontal reductions are distinct ops in the compiler.                                                                                                                                                                |
| `SIMD.min_num` / `SIMD.max_num` (float)                      | `min_float` / `max_float`                                                  | Ready-made extrema choose the number over a NaN, preserve the left operand’s bits for two NaNs and choose −0 for min or +0 for max on opposite zeros. Compiler extrema return `b` for ties or if either input is NaN. |
| `SIMD.clamp` (integer)                                       | `clamp_value(x, lo, hi)` / `clamp(x, lo, hi)`                              | Ready-made validates `low[i] <= high[i]` per lane; compiler `clamp` computes `min(max(x, lo), hi)` with runtime scalars or literals on integer and float graphs.                                                                             |
| `SIMD.abs_bits` / `SIMD.negate_bits` / `SIMD.sqrt`           | `abs_float` / `neg_float` / `sqrt_float`                                   | Bit-exact sign-bit ops; compiler `rsqrt_float` is exact `1.0 / sqrt(x)` (never approximate `rsqrtps`).                                                                                                                                       |
| `SIMD.shift_left` / `shift_right` / `shift_right_arithmetic` | `shl_const` (`<<`) / `shr_const` (`>>`) / `sar_const` (`>>`)               | Compile-time immediate `0..255` (`>>` selects `sar_const` for signed, `shr_const` for unsigned); per-lane variable shifts use `shl_var`/`shr_var`/`sar_var`.                                                                                 |
| `SIMD.sum_widened`                                           | `sum_widen`                                                                | Accumulates to `UInt64` (unsigned) or `Int64` (signed) without narrowing overflow.                                                                                                                                                           |
| `SIMD.sum` (float)                                           | `sum_float`                                                                | Both add element `i` to `p[i % B]`, then fold pairwise. `B = 128 / sizeof(T)` counts lanes (32 for `Float32`, 16 for `Float64`).                                                                                                                                                |
| `SIMD.select_byte_range` / `range_mask_packed`               | `between` + `choose` + `first_match` / `store_packed`                      | Fused into a single pass via `compile_family`.                                                                                                                                                                                               |

---

## Ready-Made Domains (`require "SIMD"`)

Use caller-owned buffers for allocation-free processing. `*_copy`, `*_to_string` and `*_to_bytes` allocate their results. Preparing a `SIMD::Byte::Set` allocates once for repeated searches. Where available, `backend:` defaults to `SIMD::Backend::Auto`.

### Core Byte Search & `String` UTF-8 Semantics

Pass a class such as `SIMD::Byte::Class::ASCIIDigit` to `SIMD.find_byte_class`
to locate the first matching ASCII byte.

- **Operations:** `find_byte`, `count_byte`, `first_non_ascii`, `find_any2`, `find_any3`, `find_any_of`, `first_mismatch`, `last_mismatch`, `equal_bytes?`, `find_byte_range`, `count_byte_range`, `find_byte_class`, `count_byte_class` (using `SIMD::Byte::Class`: `ASCIIDigit`, `ASCIIHexadecimalDigit`, `ASCIIWhitespace`, `ASCIIIdentifierStart`, `ASCIIIdentifierContinue`), `select_byte_range`, and in-place `xor!`.
- **Byte comparison.** `first_mismatch` and `last_mismatch` return offsets from the start of two equal-length inputs. Both return `nil` for equal inputs. For example, `SIMD.last_mismatch("xéy", "xèy")` returns `2` because the second byte of `é` differs.
- **Multi-needle `find_any_of`.** Raw inputs of 1–4 needles select by byte count before deduplication. Longer inputs and prepared sets select by distinct byte count. The SSSE3, AVX2 and NEON nibble kernels match 5–8 distinct bytes exactly (1–8 for a prepared set on NEON). For 9–255 they check candidates against a 256-bit bitmap, except for a prepared set whose tables are exact, such as `A` to `Z`. For repeated searches, build `delimiters = SIMD::Byte::Set.new(",;\t\n")` once and call `SIMD.find_any_of(line, delimiters)`.
- **`String` overloads:** Zero-copy over `String#to_slice`. **Raw UTF-8 byte semantics apply:** indices are 0-based byte offsets (not Unicode codepoint indices), counts are byte counts, and `find_any_of` matches each individual UTF-8 byte of `needles` independently.

### Numeric Arithmetic, Extrema, Shifts & Packed Masks

| Element Types                                                            | Operations                                                                                                                                        |
| ------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------- |
| `Int8`, `UInt8`, `Int16`, `UInt16`, `Int32`, `UInt32`, `Int64`, `UInt64` | Wrapping `add`, `sub`; bitwise `bit_and`, `bit_or`, `bit_xor`, `bit_not`, `bit_andnot`, `select_bits`; signed `negate_wrapping` |
| `Int8`, `UInt8`, `Int16`, `UInt16`, `Int32`, `UInt32`                    | `add_saturating`, `sub_saturating`, `min`, `max`, `clamp`, and lane-wise equality/ordering masks (`equal_mask`, `less_mask`, etc.)                |
| `Int16`, `UInt16`                                                        | Wrapping `mul`, `mul_high`, `mul_widened`, `narrow_saturating` and `abs_wrapping` (`Int16`) |
| `UInt8`, `Int16` | `sum_widened` (`UInt8` → `UInt64`, `Int16` → `Int64`)                                                   |
| `UInt8`, `UInt16`                                                        | `average_ceil`, `average_floor`, `abs_diff`                                                                                                       |
| `UInt8`                                                                  | `lookup16_zero` (16-entry table lookup)                                                                                                           |
| `UInt32`                                                                 | `gather` (`dst[i] = src[indices[i]]`) and `scatter` (`dst[indices[i]] = src[i]`), with every index checked before the first write. Both take a `mask:` |
| `UInt32`                                                                 | `masked_load` and `masked_store`, which copy the elements a packed mask turns on and never touch the others |
| `UInt32`, `Int32`                                                        | Wrapping `mul`. Uniform and per-lane `shift_left` and `shift_right` (`UInt32`), `shift_right_arithmetic` (`Int32`). Uniform `rotate_left` and `rotate_right` (`UInt32`)                                 |
| `Float32`, `Float64`                                                     | `add`, `sub`, `mul`, `div`, `min_num`/`max_num`, bit-exact `abs_bits`/`negate_bits`/`copy_sign_bits`, `sqrt`, fixed-order `sum`          |
| **Packed Boolean Masks** (`Bytes`, bit `i & 7` in byte `i >> 3`)         | `range_mask_packed`, `pack_mask`, `pack_mask_u16`, `unpack_mask`, `unpack_mask_u16`, `select_mask_packed`, `select_mask_packed_u16`, plus bytewise packed mask logic |

`clamp`, `min` and `max` take integers. For floats use `min_num` and `max_num`,
or a kernel with `clamp`. No ready-made operation returns the smallest or
largest value of a float slice.

On x86-64, wrapping `add` and `sub`, `bit_and`, `bit_or`, `bit_xor`, the 8- and 16-bit saturating `add`/`sub` and `min`/`max`, 16-bit `mul`, and float `add`, `sub`, `mul` and `div` also have AVX-512 kernels. The dispatcher requires AVX-512 F, BW, DQ and VL, AVX2, BMI2 and POPCNT for these paths. Explicit `AVX512` runs them at every length when eligible. `Auto` also requires AVX-VNNI or AVX512-FP16 and at least 256 bytes. Otherwise the usual lower-tier rules apply.

Same-width elementwise operations support odd byte offsets, including in
Scalar and in kernel tails. The same dispatch policy applies in debug,
release and `--release --debug` builds. See the [architecture notes](docs/ARCHITECTURE.md)
and [measurements](docs/reviews/elementwise-p2/README.md).

### Masked Stream Compaction & Expansion (`require "SIMD/compress"`)

- `SIMD.compress(dst, src, mask)` copies selected elements in order and returns the count written. `SIMD.compress_copy(src, mask)` returns a new slice of those elements.
- `SIMD.expand(dst, src, mask)` consumes consecutive elements at set bits, zeroes other destinations and returns the count consumed. `SIMD.expand_copy(src, mask, size: ...)` returns a new slice. Its default size is `8 * mask.size`.

Both support signed and unsigned 8-, 16-, 32- and 64-bit integers, `Float32` and `Float64`. Supply one packed bit per source lane for compression or destination lane for expansion, with unused high bits zero. Kernels include Scalar, SSSE3 (`SSE41` tier), AVX2 (optional BMI2 for byte compression), AVX-512 with POPCNT (also VBMI2 for 8- and 16-bit lanes) and NEON. An explicit `SSE2` request runs Scalar. On AVX-512, compression targets a register before storing for Zen 4 compatibility.

### CLMUL/GF(2), CRC32C, UTF-8, Base64 & JSON

- **Carry-less, GF(2), & CRC32C (`require "SIMD/CLMUL"`):** `SIMD.clmul64(a, b)` → `{lo, hi}`, `SIMD.prefix_xor(mask)` / `SIMD.prefix_xor(dst, src)`, `SIMD.crc32c(data, init = 0_u32)` (`Bytes` & `String`), `SIMD.gf2p8affine(dst, src, matrix, imm = 0_u8)`, and `SIMD.bit_reverse_bytes(dst, src)` with PCLMULQDQ/VPCLMULQDQ, GFNI, AVX2/SSSE3, ARM64 PMULL/NEON and Scalar paths. Legacy PCLMULQDQ, GFNI and SSSE3 start at the `SSE41` tier.
- **`SIMD::UTF8` (`require "SIMD/UTF-8"`):** Strict RFC 3629 UTF-8 validation via `SIMD::UTF8.valid?(input)` (alias `SIMD.valid_utf8?`) for `Bytes` and `String` across AVX-512 with VBMI, AVX2, SSSE3 (`SSE41` tier), NEON and Scalar. Explicit `SSE2` uses Scalar.
- **`SIMD::Base64` (`require "SIMD/Base64"`):** Strict RFC 4648 standard and URL-safe `encode`, `encode_urlsafe`, `decode`, `decode_urlsafe`, `encode_to_string`, `decode_to_bytes`, `encoded_size`, and `max_decoded_size` across AVX-512VBMI, AVX2, SSSE3, NEON, and Scalar.
- **`SIMD::JSON` (`require "SIMD/JSON"`):** Stage-1 structural indexer processing 64-byte blocks (`SIMD::JSON.index_structural`, `SIMD::JSON.index_structural_copy`) producing sorted `UInt32` byte offsets of structural tokens, string openings, and primitive starts, with upfront UTF-8 validation (`validate_utf8: true` by default) and `SIMD::JSON::Error` on unclosed strings or unescaped control characters.

### FP16/BF16, Transcendental Math, Bit/Byte Distances & Complex Arithmetic

- **`SIMD::FP16` & `SIMD::BF16` (`require "SIMD/half-precision"`).** Binary16 and bfloat16 conversions, arithmetic and `Float32`-accumulated `dot_f32` and `l2_squared_f32`. On AArch64, explicit NEON and SVE requests use native FP16 add, subtract, multiply, divide and FMA where available, including short tails. `Auto` uses native FP16 for FMA from eight elements. Masking `arm_fp16` retains the widened NEON fallback. FP16 conversions need only baseline NEON. Native BF16 conversion and dot paths require the BF16 extension. On x86-64, available extensions include F16C, AVX512-FP16 and AVX512-BF16.
- **`SIMD::Mathematics` (`require "SIMD/mathematics"`).** `Float32` and `Float64` transcendentals, GELU, softmax, RMSNorm and LayerNorm. Unary functions support exact in-place use. Either `sincos` output may coincide with the input, but the outputs must be disjoint.
- **Bit & Byte Distances (`require "SIMD/distances"`):** `SIMD.hamming_bits` (`Bytes` and `Slice(UInt64)`), `SIMD.jaccard_bits` and `SIMD.tanimoto_distance_bits` count bits, with AVX-512 VPOPCNTDQ/BITALG, AVX2, SSSE3, SWAR and NEON `CNT` kernels. `SIMD.hamming_bytes` counts differing bytes, with AVX-512BW, AVX2, SSE2 and NEON comparisons.
- **`SIMD::Complex` (`require "SIMD/complex"`).** For interleaved `Float32` and `Float64` pairs, `mul_f32`, `mul_f64`, `mul_conj_f32` and `mul_conj_f64` allow the destination to coincide exactly with either or both inputs. `magnitude_sq_f32` and `magnitude_sq_f64` write one real value per pair and require a disjoint destination. Kernels include Scalar, SSE2, SSE3 (`SSE41` tier), AVX2, AVX-512 and NEON.

---

## CPU Feature Dispatch & `SIMD_DISABLE_FEATURES`

`SIMD::CPU` detects hardware and OS support once at process startup (CPUID + OSXSAVE/XGETBV on x86-64, `sysctl hw.optional.avx512f` fallback on macOS, baseline NEON + DotProd/I8MM/PMULL/FP16/BF16/SVE/SVE2/SME/SME2/SME_F64F64 on AArch64, read from HWCAP on Linux, `sysctl` on macOS and `IsProcessorFeaturePresent` on Windows) and caches L1 data cache size (`SIMD::CPU.l1d_bytes`) for AVX-512 store routing.

For reproducible fallback testing, set `SIMD_DISABLE_FEATURES` to a comma-separated list of tokens before starting a process. It can only remove detected features (never enable unsupported instructions); unknown tokens raise `ArgumentError`.

Masks limit the kernels that dispatch can choose. `Auto` still applies size thresholds, and unsupported explicit backends raise `ArgumentError`. The following tokens are accepted by [`SIMD::CPU`](src/SIMD/runtime/CPU.cr).

| Category                         | Token(s) & Aliases                                                                                                 | Effect                                                                                              |
| -------------------------------- | ------------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------- |
| **Global**                       | `all`                                                                                                              | Clears all detected features. `Auto` uses Scalar.                                        |
| **x86-64 Baseline & AVX2**       | `sse2`                                                                                                             | Clears all x86 vector features including AVX-VNNI. Keeps `popcnt` and `bmi2`.               |
|                                  | `ssse3`                                                                                                            | Clears SSSE3 and SSE4.1                                                                             |
|                                  | `sse41`, `sse4.1`, `sse4_1`                                                                                        | Clears SSE4.1                                                                                       |
|                                  | `avx2`                                                                                                             | Clears AVX2, FMA3, AVX-VNNI, VPCLMULQDQ, and all AVX-512 tiers                                      |
|                                  | `vpmaskmov`, `vpmaskmovd`                                                                                          | Clears the `vpmaskmovd` instruction, which only `masked_load` and `masked_store` use. [Why](docs/API.md#the-vpmaskmov-switch) |
|                                  | `fma`                                                                                                              | Clears FMA3 and all AVX-512 tiers                                                                   |
| **x86-64 AVX-512**               | `avx512`, `avx512f`                                                                                                | Clears AVX-512 and all AVX-512 sub-extensions (VNNI, VBMI, POPCNT/BITALG, CD, VBMI2, BF16, FP16)    |
|                                  | `vnni`                                                                                                             | Clears both AVX512-VNNI and AVX-VNNI                                                                |
|                                  | `avx512vnni`, `avx512_vnni`                                                                                        | Clears AVX512-VNNI                                                                                  |
|                                  | `avxvnni`, `avx_vnni`                                                                                              | Clears AVX-VNNI                                                                                     |
|                                  | `vbmi`, `avx512vbmi`, `avx512_vbmi`                                                                                | Clears AVX512-VBMI                                                                                  |
|                                  | `vpopcnt`, `avx512popcnt`, `avx512_popcnt`, `avx512vpopcntdq`, `avx512_vpopcntdq`, `avx512bitalg`, `avx512_bitalg` | Clears AVX512-BITALG / VPOPCNTDQ                                                                    |
|                                  | `cd`, `avx512cd`, `avx512_cd`                                                                                      | Clears AVX-512CD (`vplzcnt`)                                                                        |
|                                  | `vbmi2`, `avx512vbmi2`, `avx512_vbmi2`                                                                             | Clears AVX-512VBMI2 (`vpcompressb`/`w`, `vpshld`/`vpshrd`)                                          |
|                                  | `avx512bf16`, `avx512_bf16`                                                                                        | Clears AVX-512BF16 (`vcvtneps2bf16`, `vdpbf16ps`)                                                   |
|                                  | `avx512fp16`, `avx512_fp16`                                                                                        | Clears AVX-512FP16                                                                                  |
| **x86-64 Scalar, Crypto & Half** | `popcnt`                                                                                                           | Clears scalar `POPCNT`                                                                              |
|                                  | `bmi2`                                                                                                             | Clears scalar `BMI2` (`pdep`/`pext`)                                                                |
|                                  | `pclmulqdq`, `clmul`, `pclmul`                                                                                     | Clears PCLMULQDQ and VPCLMULQDQ                                                                     |
|                                  | `vpclmulqdq`, `vpclmul`                                                                                            | Clears 256/512-bit VPCLMULQDQ                                                                       |
|                                  | `gfni`                                                                                                             | Clears x86 GFNI (`vgf2p8affineqb`)                                                                  |
|                                  | `f16c`                                                                                                             | Clears x86 F16C half-precision conversions                                                          |
| **AArch64 NEON & Extensions**    | `neon`                                                                                                             | Clears NEON and all dependent ARM64 vector extensions (DotProd, I8MM, SVE, SVE2, PMULL, FP16, BF16, SME, SME_F64F64, SME2) |
|                                  | `dotprod`, `asimddp`                                                                                               | Clears AArch64 DotProd (`udot`/`sdot`)                                                              |
|                                  | `i8mm`                                                                                                             | Clears AArch64 Int8 matrix multiply (`usdot`)                                                       |
|                                  | `pmull`                                                                                                            | Clears AArch64 polynomial multiply (`pmull`/`pmull2`)                                               |
|                                  | `arm_fp16`                                                                                                         | Clears the optional FP16 arithmetic flag. Baseline NEON conversion remains available.                                                                       |
|                                  | `arm_bf16`                                                                                                         | Clears AArch64 BF16 (`bfdot`/`bfcvtn`) extension                                                    |
|                                  | `sve`                                                                                                              | Clears AArch64 SVE and SVE2                                                                         |
|                                  | `sve2`                                                                                                             | Clears AArch64 SVE2                                                                                 |
|                                  | `sme`                                                                                                              | Clears AArch64 SME, SME_F64F64 and SME2 (every SME and SME2 kernel)                                 |
|                                  | `sme_f64f64`                                                                                                       | Clears AArch64 SME_F64F64 (f64 gemm on SME, `dot_f64` on SME2)                                      |
|                                  | `sme2`                                                                                                             | Clears AArch64 SME2 (gemv and the dot products on SME2)                                             |
| **Cross-Architecture**           | `fp16`                                                                                                             | Clears AVX-512FP16 and AArch64 FP16 flags. F16C and baseline NEON remain available.                                                            |
|                                  | `bf16`                                                                                                             | Clears both AVX-512BF16 and AArch64 BF16                                                            |

### Tracing which kernel runs (`SIMD_TRACE_DISPATCH`)

Set `SIMD_TRACE_DISPATCH=1` to print one line on STDERR each time an operation picks a kernel:

```text
simd: Mathematics.exp_f32 n=999 backend=AVX2 ran=avx2_fma done=992
```

`backend` is the caller’s request. `ran` names the selected kernel or `scalar`. `n` is the operation’s work size, such as source bytes for Base64 or columns for GEMV. `done` gives the work processed before a scalar tail (source bytes for Base64), or `-` when unreported. A call can report multiple passes. Empty Base64 and JSON inputs return before dispatch and emit nothing. Delegating operations report under the method they call. See [docs/API.md](docs/API.md) for names and units. This diagnostic format can change.

---

## Contracts & Safety Invariants

- **Checked buffers.** Ready-made buffer operations and `compile_family` dispatchers check required lengths, writability and overlap before writing. Violations raise `ArgumentError`. `equal_bytes?` returns `false` on unequal lengths. Variable-output APIs follow their own capacity rules. Late Base64 decoding errors and JSON indexing errors, including insufficient index capacity, can leave partial output. Treat those destination contents as unspecified.
- **Aliasing.** Where an operation permits in-place use, the destination may coincide exactly with an input or be disjoint. Partial destination/input overlap is rejected.
- **Bounds and dispatch.** Kernels handle unaligned slices within bounds. The verification tools below exercise boundary cases with guard pages. For calls reaching dispatch, an explicit `backend:` caps the [tier](docs/API.md#backend-tiers--the-explicit-backend-rule) and bypasses `Auto` size thresholds. Kernel eligibility still depends on the operation, input layout and CPU/OS support. `SIMD.supported_backends` lists accepted backends in tier order.
- **x86-64.** The AVX-512 tier requires AVX2, BMI1 and AVX-512 F/BW/DQ/VL. Wide byte scans and [elementwise operations](#numeric-arithmetic-extrema-shifts--packed-masks) also check BMI2 and POPCNT. `Auto` selects wide `find_byte`, `count_byte`, `first_non_ascii`, `first_mismatch` (also used by `equal_bytes?`) and `last_mismatch` from 512 bytes. `find_byte` starts at 65. `first_mismatch` uses AVX-512 at every length but 16 to 32. `find_any_of` uses AVX-512 from 64 bytes where the CPU has VBMI. See [Verification](#verification) for Win64 unwind checks.
- **AArch64.** NEON is tier 1. SVE is tier 2 where reported by Linux or Windows. `Auto` takes SVE `SIMD::Mathematics.exp_f32` from 16 elements and SVE2 `MATCH` at selected lengths for `find_any2`, `find_any3` and `find_any_of` (2–16 needles). Operations without an SVE path can use NEON and its extensions.
- **Integer arithmetic.** Integer `add`, `sub` and `mul` wrap modulo `2^bits`.
  Saturating operations clamp to the representable bounds.
- **[Floating-point results](docs/API.md#floating-point-reproducibility).**
  In the default floating-point environment, `Float32` and `Float64` element-wise `SIMD.add`, `sub`, `mul`, `div` and
  `sqrt` match non-NaN scalar results bit for bit, including signed zero.
  NaN results remain NaN, though sign and payload can vary. `SIMD.sum` uses a fixed reduction order. Splitting
  inputs into chunks can change results for `SIMD::Mathematics`, `axpy` and `gemv`
  even on the same CPU.
- **Internal namespaces:** `SIMD::X86::*`, `SIMD::ARM::*`, `SIMD::Scalar::*`, and `SIMD::Precision::Half` are `# :nodoc:` internal details and must not be called directly without public CPU gates.

---

## Verification

```sh
crystal spec --warnings all --error-on-warnings                  # full spec suite
bash tools/verify.sh                                             # format, fragments, debug/release specs, consumer
python3 -I tools/check-Win64-epilogues.py                         # cross-compile all specs and scan with llvm-objdump
node tools/migrate-private-kernels.mjs --check                   # find direct calls to tier helpers that private_kernels: true now hides
crystal run --release tools/benchmark-versus-autovectorization.cr                  # kernels vs LLVM auto-vectorization
tools/benchmark-versus-C.sh                                      # byte scans vs hand-written C
crystal run --release examples/benchmark-x86.cr                  # Scalar/SSE2/AVX2 timings; only Scalar runs off x86-64

# x86-64 Linux only (CI runs these on ubuntu-latest):
node tools/verify-checkpoint.mjs --out /tmp/simd-gate            # full multi-mask checkpoint gate
node tools/verify-checkpoint.mjs --only 'guards:*'               # a subset of its gates; --list names them
node tools/run-byte-scan-guards.mjs --release                         # PROT_NONE byte-search guard pages
node tools/run-compiler-guards.mjs --release                      # PROT_NONE compiler & find_any_of guard pages
crystal run --release tools/fuzz-macro-graphs.cr -- --seed 42    # 80-graph macro differential fuzzer

# AArch64 Linux only (CI runs them on ubuntu-24.04-arm, and under QEMU at SVE vector lengths up to 2048 bits):
node tools/run-NEON-guards.mjs                             # PROT_NONE native NEON guard pages
node tools/run-numeric-guards.mjs --release                       # PROT_NONE numeric guard pages (also on x86-64)

# Any host with Docker: specs as AArch64 Linux with SVE/SVE2 under QEMU (CI's sve job runs the suite this way):
SIMD_SVE_VL="256 2048" tools/SVE-spec.sh spec/explicit-tier_spec.cr  # vector lengths in bits, run at once; default 128 256 512 2048
SIMD_SVE_VL=128 SIMD_SME_VL=512 tools/SVE-spec.sh spec/linear-algebra_spec.cr  # independent SVE and streaming lengths

# On a machine you choose, e.g. one with AVX-512 (CI's runners mostly lack it and emulate it with Intel SDE); paste back its report:
node tools/remote-check.mjs avx512 'checkpoint:guards:*'         # checks are listed by --list
```

For Win64, keep the default x86-64 target and let SIMD dispatch AVX at runtime.
With a whole-program target such as `--mcpu=x86-64-v3`, LLVM can also emit
`vzeroupper` after stack teardown in callers and the Crystal standard library.
Pass one or more x64 COFF `.obj` files to `tools/check-Win64-epilogues.py` to
check the code emitted for a particular consumer. The scanner checks instruction
placement. The native Windows probe separately checks caller recovery.

Compile probes — specs that spawn a nested `crystal build --no-codegen` and
assert a compiler diagnostic — run in `crystal spec` and `tools/verify.sh` on
every host. Probes that assert x86-64 diagnostics cross-target
`x86_64-unknown-linux-gnu` elsewhere (`Test::Compilation.args` in
`spec/spec-helper.cr`), so they check the same thing on every machine.
`SIMD_SKIP_COMPILE_PROBES=1` skips the slowest of them. CI's feature-masked
jobs set it because diagnostics do not depend on the CPU's features. Some specs
still start the compiler under that flag, so a masked run needs `crystal` on
the path.

---

## Documentation Index

| Document                                             | Contents                                                                                                  |
| ---------------------------------------------------- | --------------------------------------------------------------------------------------------------------- |
| [AGENTS.md](AGENTS.md)                               | Start here to change this repository: what to read, which checks to run, what not to push                 |
| [docs/API.md](docs/API.md)                           | Every ready-made operation: signature, rules and which kernel runs                                        |
| [docs/OPERATIONS.md](docs/OPERATIONS.md)                           | Complete kernel compiler DSL operation matrix, expression sugar, options, and tier rules                  |
| [docs/COOKBOOK.md](docs/COOKBOOK.md)                 | Eight worked recipes: scanning, UTF-8 and Base64, images, float math, compaction, filtering, ML, testing |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)         | Where the code lives, how `Auto` picks a kernel, assembly rules, the macro pipeline and CPU detection     |
| [docs/ADDING-AN-OPERATION.md](docs/ADDING-AN-OPERATION.md) | A new operation from scalar code to documentation, step by step                                     |
| [docs/BENCHMARKS.md](docs/BENCHMARKS.md)             | Which operations are worth calling, from what size, and how to measure them on your machine               |
| [docs/WHY-IT-MATCHES-C.md](docs/WHY-IT-MATCHES-C.md) | Why byte comparison and search now run at the speed of hand-written C, and where they do not              |
| [docs/TECHNICAL-DEBT.md](docs/TECHNICAL-DEBT.md)               | Known structural debt, owner roles, and exit paths                                                       |
| [docs/TRIAGE.md](docs/TRIAGE.md)                     | Current work, what waits on the owner, every check and the definition of done                             |
| [docs/PLAN.md](docs/PLAN.md)                         | Decisions that still hold and the reason for each                                                         |
| [docs/CAPABILITY-PLAN.md](docs/CAPABILITY-PLAN.md)   | Operations that could come next and what each must prove                                                  |
| [docs/history/](docs/history/README.md)              | Archive: earlier measurements, full designs and the development log. Not current advice.                  |
| [CHANGELOG.md](CHANGELOG.md)                         | Release history, and the renames to make when upgrading from 0.2.0                                        |
| [tools/verify.sh](tools/verify.sh)                   | Local formatting, fragment integrity, debug/release spec, and consumer verification script                |
| [.github/workflows/CI.yml](.github/workflows/CI.yml) | Native CI matrix across x86-64 Linux/Windows and ARM64 Linux/Windows                                       |
| [.github/workflows/macOS.yml](.github/workflows/macOS.yml) | The same checks on Apple silicon and Intel Macs, when GitHub has one free. Also runs daily           |
