# `simd` — Native Crystal SIMD & Macro Kernel Compiler

Pure Crystal SIMD kernels written directly with inline assembly: **zero C, zero FFI, zero runtime dependencies**.

`simd` is organized into two layers:

1. **Ready-made operations (`require "simd"` or granular domain imports):** Checked, allocation-free operations on caller-owned `Slice`s and UTF-8 `String`s—byte search, multi-needle scanning, numeric arithmetic, packed masks, masked `compress`/`expand`, carry-less/GF(2)/CRC32C, `SIMD::UTF8`, `SIMD::Base64`, `SIMD::JSON`, `SIMD::FP16`/`SIMD::BF16`, `SIMD::Math`, bit/byte distances, and `SIMD::Complex`—with runtime CPU dispatch across Scalar, SSE2, SSSE3/SSE4.1, AVX2, AVX-512, and AArch64 NEON.
2. **Compile-time macro kernel compiler (`require "simd/compiler"`):** Write a fused multi-op graph using explicit ops or Crystal expression sugar inside `SIMD::KernelCompiler.compile_family`, and the macro emits one specialized inline-assembly kernel per supported ISA tier plus a checked runtime dispatcher. Supports 8-, 16-, 32-, and 64-bit signed/unsigned integers (`UInt8`–`Int64`) as well as `Float32` and `Float64`.

Requires **Crystal `>= 1.20.0`** for `@[TargetFeature]`. AArch64 builds also
require **LLVM 16 or later**. On Apple silicon, use a compatible Crystal
build such as Homebrew's `crystal`. The official macOS build with LLVM 15
works on Intel Macs.

The source declares `SIMD::VERSION = "0.3.0"`. See the [changelog](CHANGELOG.md)
for unreleased changes and [installation instructions](#installation--granular-imports)
for the development version.

---

## 30-Second Quickstart

```crystal
require "simd"
require "simd/compiler"

# 1. Ready-made checked operations (zero allocations, runtime CPU dispatch)
SIMD.find_any_of("key=value;next", "=;&|\n") # => 3 (0-based UTF-8 byte offset)
SIMD::UTF8.valid?("hello 🌍")                 # => true
SIMD::Base64.encode_to_string("crystal".to_slice) # => "Y3J5c3RhbA=="

# 2. Custom fused kernel compiled for SSE2, SSE4.1, AVX2, AVX-512, NEON, and Scalar
module Kernels
  SIMD::KernelCompiler.compile_family :affine_clamp,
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

The repository has no version tags yet. To install the development version,
add this dependency to `shard.yml`.

```yaml
dependencies:
  simd:
    github: Shaardvarked/SIMD.cr
    branch: main
```

To use a local checkout, specify its path instead.

```yaml
dependencies:
  simd:
    path: /path/to/SIMD.cr
```

Run `shards install`. For an application using the GitHub dependency,
commit `shard.lock` so subsequent installs use the same revision.

### Granular Imports & Compile-Time Trade-offs

Every domain entrypoint is standalone on top of `simd/core`. Requiring only the domain you need avoids parsing and codegen for unrelated inline-assembly kernels and keeps compile times fast.

| Import                          | Provides                                                                                                                                                                                                  | Compile-Time Footprint                                                       |
| ------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------- |
| `require "simd"`                | Full ready-made surface (core byte search, numeric, packed masks, Tracks 2–4); excludes macro compiler                                                                                                    | Largest ready-made import; pulls all Track 1–4 kernels                       |
| `require "simd/core"`           | `SIMD::VERSION`, `SIMD::Backend`, `SIMD::ByteClass`, `SIMD::CPU`, `SIMD.backend`, `SIMD.supported_backends`                                                                                               | Minimal; no data kernels                                                     |
| `require "simd/compiler"`       | `SIMD::KernelCompiler` (`compile`, `compile_float`, `compile_family`)                                                                                                                                     | Standalone on `simd/core`; pays only for kernels you instantiate             |
| `require "simd/int_compiler"`   | `SIMD::KernelCompiler.compile` (integer graphs only)                                                                                                                                                      | Standalone on `simd/core`; skips parsing float compiler & family fragments   |
| `require "simd/float_compiler"` | `SIMD::KernelCompiler.compile_float` (`Float32`/`Float64` graphs only)                                                                                                                                    | Standalone on `simd/core`; skips parsing integer compiler & family fragments |
| `require "simd/compress"`       | `SIMD.compress`, `SIMD.compress_copy`, `SIMD.expand`, `SIMD.expand_copy`                                                                                                                                  | Small; Track 2 compaction/expansion only                                     |
| `require "simd/clmul"`          | `SIMD.clmul64`, `SIMD.prefix_xor`, `SIMD.crc32c`, `SIMD.gf2p8affine`, `SIMD.bit_reverse_bytes`                                                                                                            | Small; carry-less, GF(2), and CRC32C only                                    |
| `require "simd/utf8"`           | `SIMD::UTF8.valid?`, `SIMD.valid_utf8?`                                                                                                                                                                   | Small; RFC 3629 UTF-8 validator only                                         |
| `require "simd/base64"`         | `SIMD::Base64` (`encode`, `encode_urlsafe`, `decode`, `decode_urlsafe`, `encode_to_string`, `decode_to_bytes`, `encoded_size`, `max_decoded_size`)                                                        | Small; RFC 4648 Base64 codec only                                            |
| `require "simd/json"`           | `SIMD::JSON` (`index_structural`, `index_structural_copy`)                                                                                                                                                | Small–medium; automatically loads `simd/utf8` and `simd/clmul`               |
| `require "simd/half_float"`     | `SIMD::FP16` and `SIMD::BF16` (`to_f32`, `from_f32`, `add`, `sub`, `mul`, `div`, `fma`, `dot_f32`, `l2_squared_f32`, scalar helpers)                                                                      | Medium; binary16 & bfloat16 conversion, arithmetic, and dot/L2 kernels       |
| `require "simd/math"`           | `SIMD::Math` (`exp_f32/f64`, `log_f32/f64`, `sin_f32/f64`, `cos_f32/f64`, `sincos_f32/f64`, `tanh_f32/f64`, `sigmoid_f32/f64`, `softmax_f32/f64`, `gelu_f32/f64`, `rmsnorm_f32/f64`, `layernorm_f32/f64`) | Medium; vectorized `Float32` and `Float64` transcendentals only              |
| `require "simd/norm"`           | `SIMD::Math.rmsnorm_f32/f64`, `SIMD::Math.layernorm_f32/f64`                                                                                                                                              | Small; RMSNorm & LayerNorm only (also included via `simd/math`)              |
| `require "simd/distances"`      | `SIMD.hamming_bits`, `SIMD.hamming_bytes`, `SIMD.jaccard_bits`, `SIMD.tanimoto_distance_bits`, `dot_f32/f64`, `l2_squared_f32/f64`, `l2_f32/f64`, `cosine_similarity_f32/f64`, `cosine_distance_f32/f64`  | Small–medium; bit/byte and float vector distance reductions                  |
| `require "simd/complex"`        | `SIMD::Complex` (`mul_f32`, `mul_conj_f32`, `magnitude_sq_f32`, `mul_f64`, `mul_conj_f64`, `magnitude_sq_f64`)                                                                                            | Medium; interleaved complex arithmetic only                                  |
| `require "simd/linalg"`         | `SIMD::LinAlg` (`axpy_f32/f64`, `gemv_f32/f64`, `gemm_f32/f64`)                                                                                                                                           | Medium; row-major BLAS Level 1–3 FMA micro-kernels                           |
| `require "simd/quant"`          | `SIMD::Quant` (`dot_u8_i8`, `dot_i8_i8`, `quantize_sym_f32_to_i8`, `dequantize_sym_i8_to_f32`, `gemv_u8_i8_i32`)                                                                                          | Small–medium; AVX-512 VNNI / AVX-VNNI / NEON I8MM/DotProd INT8 inference     |

---

## Supported Platforms & ISA Tiers

| Platform & Native CI                                                  | Ready-Made (`require "simd"`)                                                                                                                                | Kernel Compiler (`require "simd/compiler"`)                                                                                                  |
| --------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------- |
| **x86-64 Linux** (`ubuntu-latest`, Crystal 1.20 & latest)             | Scalar, SSE2, SSSE3, SSE4.1, POPCNT, BMI2, PCLMULQDQ/VPCLMULQDQ, GFNI, F16C, AVX2, FMA3, AVX-512 (F/BW/DQ/VL, VBMI, VBMI2, CD, BITALG/VPOPCNTDQ, BF16, FP16) | Scalar, SSE2, SSE4.1, AVX2, FMA3, AVX-512 (F/BW/DQ/VL), AVX-VNNI, AVX512-VNNI, AVX512-VBMI, AVX512-VBMI2, AVX512-CD, AVX512-BITALG/VPOPCNTDQ |
| **x86-64 Windows** (`windows-2025`, native CI)                        | Same x86-64 ISA tiers + Win64 ABI & unwind-safe AVX-512 detection                                                                                            | Same x86-64 ISA tiers + Win64-safe register preservation                                                                                     |
| **x86-64 macOS** (`macos-15-intel`, native CI)                        | Same x86-64 ISA tiers + `sysctl hw.optional.avx512f` detection fallback                                                                                      | Same x86-64 ISA tiers                                                                                                                        |
| **AArch64 Linux & macOS** (`ubuntu-24.04-arm`, `macos-15`, native CI) | Scalar + NEON core byte, integer, float, PMULL, `arm_fp16`, `arm_bf16`, and DotProd/I8MM `SIMD::Quant` kernels; SME `gemm` and SME2 `gemv_u8_i8_i32`, `dot_u8_i8`, `dot_i8_i8`, `dot_f32` and `dot_f64` kernels where the CPU has them (Apple M4 and M5; run in CI under QEMU) (plus Track 1–4 ARM64 conformance probes) | NEON integer (`UInt8`–`Int64`), native NEON `Float32`/`Float64`, plus DotProd (`dotprod`) and I8MM (`i8mm`) for `dot_widen`                  |
| **AArch64 Windows** (`windows-11-arm`, native CI)                     | Same AArch64 kernels; DotProd, I8MM, PMULL, FP16, BF16 and SVE/SVE2 read from `IsProcessorFeaturePresent` (Windows 11 24H2 for SVE, I8MM, FP16, BF16)        | Same AArch64 kernels                                                                                                                         |
| **Other architectures**                                               | Checked Scalar fallback                                                                                                                                      | Scalar fallback                                                                                                                              |

---

## Generated Kernels (`require "simd/compiler"`)

`SIMD::KernelCompiler.compile_family` builds a checked, multi-tier dispatcher `self.<name>(..., *, backend : SIMD::Backend = SIMD::Backend::Auto)` that validates slice lengths, writability, and aliasing/overlap before picking the best tier for the CPU and input length.

```crystal
require "simd/compiler"

module ByteKernels
  # Inferred element_type (UInt8), inline ASCII literals, and expression sugar
  SIMD::KernelCompiler.compile_family :count_digits,
    params: {input: Bytes} do
    x = load(:input)
    count_match((x >= '0') & (x <= '9'))
  end

  # Interleaved RGBA channel processing with load_lane / store_lanes + add_sat
  SIMD::KernelCompiler.compile_family :brighten_rgb_keep_alpha,
    params: {dst: Bytes, input: Bytes, boost: UInt8} do
    r = add_sat(load_lane(:input, 0, 4), :boost)
    g = add_sat(load_lane(:input, 1, 4), :boost)
    b = add_sat(load_lane(:input, 2, 4), :boost)
    a = load_lane(:input, 3, 4)
    store_lanes(:dst, r, g, b, a)
  end
end

ByteKernels.count_digits("a1b22".to_slice) # => 3
```

### Key Compiler Capabilities

- **Inferred `element_type` & `Bytes` support:** Omit `element_type:` whenever all slice/scalar `params:` share one element type (`Bytes` and `Slice(UInt8)` both infer `UInt8`, supporting `UInt8`–`Int64`, `Float32`, `Float64`) or for `u8 × i8` `dot_widen`. Specify `element_type:` explicitly for mixed-width widening/narrowing graphs.
- **Unified runtime scalars & inline literals:** Pass runtime scalar parameters (`:scale`, `:lo`, `:boost`) or inline numeric / ASCII `Char` literals (`'0'`, `0x20_u8`, `1.0_f32`) directly as operands.
- **Expression sugar (single-source desugarer, max nesting depth 8):**
  - *Integer graphs:* `&+`, `&-`, `&*`, unary `&-` (`neg_wrap`), `&`, `|`, `^`, `~`, `!` (`mask_not`), `a & ~b` (auto-fused `bit_and_not` / `mask_and_not`), `<<`, `>>`, `==`, `!=`, `<`, `<=`, `>`, `>=`, and `clamp(x, lo, hi)`. Checked `+`, `-`, `*` are rejected on integer graphs so wrapping vs. saturating intent stays explicit.
  - *Bit, shift, and rotate ops:* `shl_const`/`shr_const`/`sar_const`, per-lane variable shifts (`shl_var`, `shr_var`, `sar_var`), constant/variable rotates (`rotl_const`, `rotr_const`, `rotl_var`, `rotr_var`), `lzcnt`, `tzcnt`, `popcount`, and `byte_swap`.
  - *Float graphs (`Float32`, `Float64`):* `+`, `-`, unary `-`, `*`, `/`, `==`, `!=`, `<`, `<=`, `>`, `>=`, mask `&`, `|`, `^`, `~`, `!`, and `clamp(x, lo, hi)`.
- **Opt-in FMA contraction (`fuse_fma: true`):** Contracts `(a * b) + c`, `(a * b) - c`, `c + (a * b)`, and `c - (a * b)` into `mul_add_float` / `mul_sub_float` / `neg_mul_add_float` (FMA3 on x86-64, fused NEON `fmla`/`fmls` on AArch64, with matching fused scalar remainder). Defaults to `false` to preserve strict IEEE two-rounding behavior unless requested.
- **Float early-exit reductions:** `any_match`, `first_match`, and `all_match` work on `Float32` and `Float64` across Scalar, SSE2, AVX2, AVX-512 (including `masked_tail:`), and NEON, alongside `count_match`, `sum_float`, and `dot_float`.
- **Deinterleaving & interleaving:** `load_lane(:src, lane, lanes)` and `store_lanes(:dst, p0, p1[, p2[, p3]])` support 2-, 3-, and 4-channel interleaved layouts (e.g., complex pairs, RGB, RGBA).
- **Visibility, tails, and tracing:** `private_kernels:` defaults to `true` (hiding generated per-tier helpers so only the checked dispatcher is public; pass `private_kernels: false` to expose per-tier helpers publicly); `masked_tail:` (`Bool` or positive integer element threshold) controls AVX-512 opmask tails; `trace:` (`false`, `true`, or `:family`) prints compile-time IR, register allocation, and tier selection. Single-tier unchecked kernels remain available via `compile :name, :avx2, ...` and `compile_float :name, :avx2, ...`.

See [docs/OPS.md](docs/OPS.md) for the complete DSL operation matrix and [docs/COOKBOOK.md](docs/COOKBOOK.md) for end-to-end recipes.

---

## Ready-Made (`require "simd"`) ↔ Compiler (`require "simd/compiler"`) Rosetta Stone

| Ready-Made API (`require "simd"`)                            | Compiler DSL Op (`require "simd/compiler"`)                                | Key Semantic / Type Notes                                                                                                                                                                                                                    |
| ------------------------------------------------------------ | -------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `SIMD.add` / `SIMD.sub` / `SIMD.mul`                         | `add_wrap` (`&+`) / `sub_wrap` (`&-`) / `mul_wrap` (`&*`)                  | Integer wrapping arithmetic. Floats use `add_float` (`+`), `sub_float` (`-`), `mul_float` (`*`), `div_float` (`/`).                                                                                                                          |
| `SIMD.add_saturating` / `SIMD.sub_saturating`                | `add_sat` / `sub_sat`                                                      | Compiler supports `UInt8`, `Int8`, `UInt16`, `Int16`; ready-made `SIMD.*` also emulates 32-bit saturation.                                                                                                                                   |
| `SIMD.bit_and` / `bit_or` / `bit_xor`                        | `bit_and` (`&`) / `bit_or` (`\|`) / `bit_xor` (`^`)                        | Vector bitwise ops; masks use `mask_and` / `mask_or` / `mask_xor` (also `&`, `\|`, `^` in sugar).                                                                                                                                            |
| `SIMD.bit_andnot(dst, a, b)`                                 | `bit_and_not(a, b)` (`a & ~b`) / `mask_and_not(m, n)`                      | Both compute **`a & ~b`** / `m && !n` (opposite of x86 `pandn` operand order, handled internally).                                                                                                                                           |
| `SIMD.negate_wrapping` / `SIMD.abs_wrapping`                 | `neg_wrap(a)` (`&-a`) / `abs_wrap(a)`                                      | Modular two's-complement negation/abs (`MIN` stays `MIN`).                                                                                                                                                                                   |
| `SIMD.average_ceil`                                          | `avg_round`                                                                | `(a + b + 1) >> 1` for `UInt8`, `UInt16`.                                                                                                                                                                                                    |
| `SIMD.min` / `SIMD.max` (integer)                            | `min_value` / `max_value` (lane); `min_reduce` / `max_reduce` (horizontal) | Lane-wise extrema and horizontal reductions are distinct ops in the compiler.                                                                                                                                                                |
| `SIMD.min_num` / `SIMD.max_num` (float)                      | `min_float` / `max_float`                                                  | **NaN & ±0.0 difference:** `SIMD.min_num`/`max_num` follow IEEE 754 `minNum`/`maxNum`. Compiler `min_float(a, b)`/`max_float(a, b)` follow x86 `minps`/`maxps` (`a < b ? a : b`): if either operand is NaN or both are ±0.0, it returns `b`. |
| `SIMD.clamp`                                                 | `clamp_value(x, lo, hi)` / `clamp(x, lo, hi)`                              | Ready-made validates `low[i] <= high[i]` per lane; compiler `clamp` computes `min(max(x, lo), hi)` with runtime scalars or literals on integer and float graphs.                                                                             |
| `SIMD.abs_bits` / `SIMD.negate_bits` / `SIMD.sqrt`           | `abs_float` / `neg_float` / `sqrt_float`                                   | Bit-exact sign-bit ops; compiler `rsqrt_float` is exact `1.0 / sqrt(x)` (never approximate `rsqrtps`).                                                                                                                                       |
| `SIMD.shift_left` / `shift_right` / `shift_right_arithmetic` | `shl_const` (`<<`) / `shr_const` (`>>`) / `sar_const` (`>>`)               | Compile-time immediate `0..255` (`>>` selects `sar_const` for signed, `shr_const` for unsigned); per-lane variable shifts use `shl_var`/`shr_var`/`sar_var`.                                                                                 |
| `SIMD.sum_widened`                                           | `sum_widen`                                                                | Accumulates to `UInt64` (unsigned) or `Int64` (signed) without narrowing overflow.                                                                                                                                                           |
| `SIMD.sum` (float)                                           | `sum_float`                                                                | The same 128-byte order, so the same bits: the partial sums `p[i % B]`, then a pairwise fold.                                                                                                                                                |
| `SIMD.select_byte_range` / `range_mask_packed`               | `between` + `choose` + `first_match` / `store_packed`                      | Fused into a single pass via `compile_family`.                                                                                                                                                                                               |

---

## Ready-Made Domains (`require "simd"`)

All ready-made operations are buffer-oriented and allocation-free (`dst` is caller-owned; `*_copy` / `*_to_string` / `*_to_bytes` helpers are explicitly named). `backend: SIMD::Backend::Auto` is always the default.

### Core Byte Search & `String` UTF-8 Semantics

- **Operations:** `find_byte`, `count_byte`, `first_non_ascii`, `find_any2`, `find_any3`, `find_any_of`, `first_mismatch`, `equal_bytes?`, `find_byte_range`, `count_byte_range`, `find_byte_class`, `count_byte_class` (using `SIMD::ByteClass`: `AsciiDigit`, `AsciiHexDigit`, `AsciiWhitespace`, `AsciiIdentifierStart`, `AsciiIdentifierContinue`), `select_byte_range`, and in-place `xor!`.
- **Multi-needle `find_any_of`:** Dispatches to specialized 1–4 needle kernels, an exact SSSE3/AVX2 nibble-LUT kernel for 5–8 unique needles, and a verified nibble-LUT + 256-bit bitmap kernel for 9–255 unique needles. Each call builds those tables from `needles`; a `SIMD::ByteSet` builds them once for a scanner that searches for the same bytes many times (`SIMD.find_any_of(line, SIMD::ByteSet.new(",;\t\n"))`).
- **`String` overloads:** Zero-copy over `String#to_slice`. **Raw UTF-8 byte semantics apply:** indices are 0-based byte offsets (not Unicode codepoint indices), counts are byte counts, and `find_any_of` matches each individual UTF-8 byte of `needles` independently.

### Numeric Arithmetic, Extrema, Shifts & Packed Masks

| Element Types                                                            | Operations                                                                                                                                        |
| ------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------- |
| `Int8`, `UInt8`, `Int16`, `UInt16`, `Int32`, `UInt32`, `Int64`, `UInt64` | Wrapping `add`, `sub`; bitwise `bit_and`, `bit_or`, `bit_xor`, `bit_andnot`, `select_bits`; signed `negate_wrapping`                              |
| `Int8`, `UInt8`, `Int16`, `UInt16`, `Int32`, `UInt32`                    | `add_saturating`, `sub_saturating`, `min`, `max`, `clamp`, and lane-wise equality/ordering masks (`equal_mask`, `less_mask`, etc.)                |
| `Int16`, `UInt16`                                                        | Wrapping `mul`, `abs_wrapping` (`Int16`), `sum_widened` (`UInt8` → `UInt64`, `Int16` → `Int64`)                                                   |
| `UInt8`, `UInt16`                                                        | `average_ceil`, `average_floor`, `abs_diff`                                                                                                       |
| `UInt32`, `Int32`                                                        | Uniform `shift_left`, `shift_right`, `shift_right_arithmetic` (`Int32`), `rotate_left`, `rotate_right` (`UInt32`)                                 |
| `Float32`, `Float64`                                                     | `add`, `sub`, `mul`, `div`, IEEE 754 `min_num`/`max_num`, bit-exact `abs_bits`/`negate_bits`/`copy_sign_bits`, `sqrt`, fixed-order `sum`          |
| **Packed Boolean Masks** (`Bytes`, bit `i & 7` in byte `i >> 3`)         | `range_mask_packed`, `pack_mask`, `pack_mask_u16`, `unpack_mask`, `select_mask_packed`, `select_mask_packed_u16`, plus bytewise packed mask logic |

On x86-64, wrapping `add` and `sub`, `bit_and`, `bit_or`, `bit_xor`, the 8- and 16-bit saturating `add`/`sub` and `min`/`max`, 16-bit `mul`, and float `add`, `sub`, `mul` and `div` also have AVX-512 kernels. These require AVX-512 F, BW, DQ and VL, AVX2, BMI2 and POPCNT. Explicit `AVX512` runs them at every length when eligible. `Auto` also requires AVX-VNNI or AVX512-FP16 and at least 256 bytes. Otherwise the usual lower-tier rules apply.

Same-width elementwise operations support odd byte offsets, including in
Scalar and in kernel tails. The same dispatch policy applies in debug,
release and `--release --debug` builds. See the [architecture notes](docs/ARCHITECTURE.md)
and [measurements](docs/reviews/elementwise-p2/README.md).

### Track 2: Masked Stream Compaction & Expansion (`require "simd/compress"`)

- **`SIMD.compress(dst, src, mask, *, backend: ...)` / `SIMD.compress_copy(src, mask, ...)`:** Compacts lanes from `src` where the corresponding bit in packed `mask : Bytes` is `1` into `dst`, returning the element count written. Supports `UInt8`, `Int8`, `UInt16`, `Int16`, `UInt32`, `Int32`, `UInt64`, `Int64`, `Float32`, and `Float64` across Scalar, SSE2/SSSE3, AVX2/BMI2, AVX-512 (register-destination `vpcompress`/`vcompress` + store for Zen 4 safety, AVX-512VBMI2 for 8/16-bit), and NEON.
- **`SIMD.expand(dst, src, mask, *, backend: ...)` / `SIMD.expand_copy(src, mask, size: ..., ...)`:** Scatters consecutive elements from `src` into `dst` positions where the mask bit is `1` (zeroing masked-off lanes), returning the number of elements consumed.

### Track 3: CLMUL/GF(2), CRC32C, UTF-8, Base64 & JSON

- **Carry-less, GF(2), & CRC32C (`require "simd/clmul"`):** `SIMD.clmul64(a, b)` → `{lo, hi}`, `SIMD.prefix_xor(mask)` / `SIMD.prefix_xor(dst, src)`, `SIMD.crc32c(data, init = 0_u32)` (`Bytes` & `String`), `SIMD.gf2p8affine(dst, src, matrix, imm = 0_u8)`, and `SIMD.bit_reverse_bytes(dst, src)` across PCLMULQDQ/VPCLMULQDQ, GFNI, AVX2/SSSE3, ARM64 PMULL/NEON, and Scalar.
- **`SIMD::UTF8` (`require "simd/utf8"`):** Strict RFC 3629 UTF-8 validation via `SIMD::UTF8.valid?(input)` (alias `SIMD.valid_utf8?`) for `Bytes` and `String` across AVX-512, AVX2, SSSE3/SSE2, NEON, and Scalar.
- **`SIMD::Base64` (`require "simd/base64"`):** Strict RFC 4648 standard and URL-safe `encode`, `encode_urlsafe`, `decode`, `decode_urlsafe`, `encode_to_string`, `decode_to_bytes`, `encoded_size`, and `max_decoded_size` across AVX-512VBMI, AVX2, SSSE3, NEON, and Scalar.
- **`SIMD::JSON` (`require "simd/json"`):** Branchless 64-byte Stage-1 structural indexer (`SIMD::JSON.index_structural`, `SIMD::JSON.index_structural_copy`) producing sorted `UInt32` byte offsets of structural tokens, string openings, and primitive starts, with upfront UTF-8 validation (`validate_utf8: true` by default) and `SIMD::JSON::Error` on unclosed strings or unescaped control characters.

### Track 4: FP16/BF16, Transcendental Math, Bit/Byte Distances & Complex Arithmetic

- **`SIMD::FP16` & `SIMD::BF16` (`require "simd/half_float"`):** IEEE-754 binary16 and bfloat16 conversions (`to_f32`, `from_f32`), scalar helpers, and `Float32`-accumulated `dot_f32` and `l2_squared_f32` across Scalar, SSE2, AVX2/F16C/FMA, AVX-512F/AVX-512BF16, and ARM64 NEON (`arm_fp16`/`arm_bf16`).
- **`SIMD::Math` (`require "simd/math"`):** Vectorized `Float32` transcendentals (`exp_f32`, `log_f32`, `sin_f32`, `cos_f32`, `sincos_f32`, `tanh_f32`, `sigmoid_f32`) across SSE2, AVX2/FMA, AVX-512F, and NEON with full in-place aliasing (`dst == src`, `sin_dst == src`, `cos_dst == src`).
- **Bit & Byte Distances (`require "simd/distances"`):** `SIMD.hamming_bits` (`Bytes` and `Slice(UInt64)`), `SIMD.hamming_bytes`, `SIMD.jaccard_bits`, and `SIMD.tanimoto_distance_bits` across AVX-512 VPOPCNTDQ/BITALG, AVX2/SSSE3, hardware `POPCNT`, SWAR, and ARM64 NEON `CNT`.
- **`SIMD::Complex` (`require "simd/complex"`):** Interleaved `Float32`/`Float64` complex `mul_f32`, `mul_conj_f32`, `magnitude_sq_f32`, `mul_f64`, `mul_conj_f64`, and `magnitude_sq_f64` across Scalar, SSE2/SSE3, AVX2/FMA, AVX-512F, and ARM64 NEON with full in-place aliasing (`dst == a`, `dst == b`, `dst == a == b`).

---

## CPU Feature Dispatch & `SIMD_DISABLE_FEATURES`

`SIMD::CPU` detects hardware and OS support once at process startup (CPUID + OSXSAVE/XGETBV on x86-64, `sysctl hw.optional.avx512f` fallback on macOS, baseline NEON + DotProd/I8MM/PMULL/FP16/BF16/SVE/SVE2/SME/SME_F64F64 on AArch64, read from HWCAP on Linux, `sysctl` on macOS and `IsProcessorFeaturePresent` on Windows) and caches L1 data cache size (`SIMD::CPU.l1d_bytes`) for AVX-512 store routing.

For reproducible fallback testing, set `SIMD_DISABLE_FEATURES` to a comma-separated list of tokens before starting a process. It can only remove detected features (never enable unsupported instructions); unknown tokens raise `ArgumentError`.

All **57** supported tokens from `src/simd/runtime/cpu.cr`:

| Category                         | Token(s) & Aliases                                                                                                 | Effect                                                                                              |
| -------------------------------- | ------------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------- |
| **Global**                       | `all`                                                                                                              | Clears all hardware SIMD features (forces Scalar everywhere)                                        |
| **x86-64 Baseline & AVX2**       | `sse2`                                                                                                             | Clears SSE2 and all dependent x86 vector tiers (preserves scalar `popcnt` and `bmi2`)               |
|                                  | `ssse3`                                                                                                            | Clears SSSE3 and SSE4.1                                                                             |
|                                  | `sse41`, `sse4.1`, `sse4_1`                                                                                        | Clears SSE4.1                                                                                       |
|                                  | `avx2`                                                                                                             | Clears AVX2, FMA3, AVX-VNNI, VPCLMULQDQ, and all AVX-512 tiers                                      |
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
| **AArch64 NEON & Extensions**    | `neon`                                                                                                             | Clears NEON and all dependent ARM64 vector extensions (DotProd, I8MM, SVE, SVE2, PMULL, FP16, BF16, SME) |
|                                  | `dotprod`, `asimddp`                                                                                               | Clears AArch64 DotProd (`udot`/`sdot`)                                                              |
|                                  | `i8mm`                                                                                                             | Clears AArch64 Int8 matrix multiply (`usdot`)                                                       |
|                                  | `pmull`                                                                                                            | Clears AArch64 polynomial multiply (`pmull`/`pmull2`)                                               |
|                                  | `arm_fp16`                                                                                                         | Clears AArch64 FP16 extension                                                                       |
|                                  | `arm_bf16`                                                                                                         | Clears AArch64 BF16 (`bfdot`/`bfcvtn`) extension                                                    |
|                                  | `sve`                                                                                                              | Clears AArch64 SVE and SVE2                                                                         |
|                                  | `sve2`                                                                                                             | Clears AArch64 SVE2                                                                                 |
|                                  | `sme`                                                                                                              | Clears AArch64 SME, SME_F64F64 and SME2 (every SME and SME2 kernel)                                 |
|                                  | `sme_f64f64`                                                                                                       | Clears AArch64 SME_F64F64 (f64 gemm on SME, `dot_f64` on SME2)                                      |
|                                  | `sme2`                                                                                                             | Clears AArch64 SME2 (gemv and the dot products on SME2)                                             |
| **Cross-Architecture**           | `fp16`                                                                                                             | Clears both AVX-512FP16 and AArch64 FP16                                                            |
|                                  | `bf16`                                                                                                             | Clears both AVX-512BF16 and AArch64 BF16                                                            |

### Tracing which kernel runs (`SIMD_TRACE_DISPATCH`)

Set `SIMD_TRACE_DISPATCH=1` to print one line on STDERR each time an operation picks a kernel:

```text
simd: Math.exp_f32 n=1000 backend=AVX2 ran=avx2_fma done=992
```

`ran` names the kernel the operation chose, or `scalar`; `done` is how many elements that kernel processed before the scalar tail, or `-` where the kernel does not report it. The line is for diagnosis, not a stable interface. Every operation that selects a kernel reports it, `compile_family` dispatchers included; one that hands its work to another public operation reports as that one ([docs/API.md](docs/API.md) lists the names). With the variable unset, the check costs a class-variable load and a nil test per call.

---

## Contracts & Safety Invariants

- **Bounds, writability & aliasing:** Length mismatches raise `ArgumentError` before any write. Read-only destinations are rejected. Where in-place operation is supported, `dst` may alias an input **exactly** or be disjoint; *partial* destination/input overlap is rejected before writing. Inputs may overlap each other freely.
- **Unaligned-safe loads & CPU gating:** All x86-64 SSE2/AVX2/AVX-512 and AArch64 NEON kernels use unaligned-safe loads and never read past slice bounds (verified with `PROT_NONE` guard pages). An explicit `backend:` is a tier ceiling (`SIMD::CPU.tier`: `Scalar` 0; `SSE2` 1, `SSE41` 2, `AVX2` 3, `AVX512` 4; `NEON` 1, `SVE` 2): every operation, `compile_family` dispatchers included, runs its best kernel at or below that tier whose CPU features are present, at every length. It bypasses `Auto`'s size thresholds but never CPU/OS feature validation ([docs/API.md](docs/API.md#backend-tiers--the-explicit-backend-rule) has the rule and the tier table). Most of Track 1's x86 kernels (`src/simd/ops/`, `src/simd.cr`) stop at AVX2, so `AVX512` runs AVX2's there. Two groups have AVX-512 kernels: `find_byte`, `count_byte`, `first_non_ascii` and `first_mismatch` (and `equal_bytes?`), which `Auto` also takes from 512 bytes, and the elementwise operations listed under [Numeric Arithmetic](#numeric-arithmetic-extrema-shifts--packed-masks), which `Auto` takes from 256 bytes on CPUs with AVX-VNNI or AVX512-FP16. `SIMD.supported_backends` lists every explicit backend the CPU accepts, in tier order. `SVE` is AArch64's second tier, accepted where Linux or Windows reports SVE; `SIMD::Math.exp_f32` has a vector-length-agnostic SVE kernel, which `Auto` also takes from 16 elements; `find_any2`, `find_any3` and `find_any_of` (up to 16 unique needles) have an SVE2 `MATCH` kernel, which `Auto` takes at the lengths where it measured faster; other operations run NEON's for it.
- **Integer arithmetic.** Integer `add`, `sub` and `mul` wrap modulo `2^bits`.
  Saturating operations clamp to the representable bounds.
- **[Floating-point results](docs/API.md#floating-point-reproducibility).**
  For `Float32` and `Float64`, element-wise `SIMD.add`, `sub`, `mul`, `div` and
  `sqrt` match non-NaN scalar results bit for bit, including signed zero.
  NaN results remain NaN. `SIMD.sum` uses a fixed reduction order. Splitting
  inputs into chunks can change results for `SIMD::Math`, `axpy` and `gemv`
  even on the same CPU.
- **Internal namespaces:** `SIMD::X86::*`, `SIMD::ARM::*`, `SIMD::Scalar::*`, and `SIMD::HalfFloatDetail` are `# :nodoc:` internal details and must not be called directly without public CPU gates.

---

## Verification

```sh
crystal spec --warnings all --error-on-warnings                  # full spec suite
bash tools/verify.sh                                             # format, fragments, debug/release specs, consumer
python3 -I tools/check_win64_epilogues.py                         # cross-compile all specs and scan with llvm-objdump
node tools/migrate_private_kernels.mjs --check                   # audit direct per-tier calls for v0.2.0 private_kernels: true default
crystal run --release tools/bench_vs_autovec.cr                  # kernels vs LLVM auto-vectorization
crystal run --release examples/benchmark_x86.cr                  # Scalar/SSE2/AVX2 timings; only Scalar runs off x86-64

# x86-64 hosts only (CI runs these on ubuntu-latest):
node tools/verify_checkpoint.mjs --out /tmp/simd-gate            # full multi-mask checkpoint gate
node tools/verify_checkpoint.mjs --only 'guards:*'               # a subset of its gates; --list names them
node tools/run_byte_scan_guards.mjs --release                         # PROT_NONE byte-search guard pages
node tools/run_compiler_guards.mjs --release                      # PROT_NONE compiler & find_any_of guard pages
crystal run --release tools/fuzz_macro_graphs.cr -- --seed 42    # 80-graph macro differential fuzzer

# AArch64 Linux only (CI runs them on ubuntu-24.04-arm, and under QEMU at SVE vector lengths up to 2048 bits):
node tools/run_neon_guards.mjs                             # PROT_NONE native NEON guard pages
node tools/run_numeric_guards.mjs --release                       # PROT_NONE Track 4 guard pages (also on x86-64)

# Any host with Docker: specs as AArch64 Linux with SVE/SVE2 under QEMU (CI's sve job runs the suite this way):
SIMD_SVE_VL="256 2048" tools/sve_spec.sh spec/explicit_tier_spec.cr  # vector lengths in bits, run at once; default 128 256 512 2048

# On a machine you choose, e.g. one with AVX-512 (CI's runners mostly lack it and emulate it with Intel SDE); paste back its report:
node tools/remote_check.mjs avx512 'checkpoint:guards:*'         # checks are listed by --list
```

For Win64, keep the default x86-64 target and let SIMD dispatch AVX at runtime.
With a whole-program target such as `--mcpu=x86-64-v3`, LLVM can also emit
`vzeroupper` after stack teardown in callers and the Crystal standard library.
Pass one or more x64 COFF `.obj` files to `tools/check_win64_epilogues.py` to
check the code emitted for a particular consumer. The scanner checks instruction
placement. The native Windows probe separately checks caller recovery.

Compile probes — specs that spawn a nested `crystal build --no-codegen` and
assert a compiler diagnostic — run in `crystal spec` and `tools/verify.sh` on
every host. Probes that assert x86-64 diagnostics cross-target
`x86_64-unknown-linux-gnu` elsewhere (`CompileProbe.args` in
`spec/spec_helper.cr`), so they check the same thing on every machine.
`SIMD_SKIP_COMPILE_PROBES=1` removes them from a run; CI's feature-masked jobs
set it because the probes do not depend on runtime CPU features and would
dominate those jobs' runtime.

> **Benchmark on target hardware:** Explicit SIMD is not universally faster than LLVM auto-vectorization for every small or memory-bound loop. Always measure on your target CPU and payload sizes. Measured numbers for one Apple Silicon configuration are recorded in [docs/BENCHMARKS.md](docs/BENCHMARKS.md), including the cases where the kernel loses.

The shipping shard has zero C or FFI dependencies.

---

## Documentation Index

| Document                                             | Contents                                                                                                  |
| ---------------------------------------------------- | --------------------------------------------------------------------------------------------------------- |
| [docs/API.md](docs/API.md)                           | Complete ready-made public API reference across Core and Tracks 2–4                                       |
| [docs/OPS.md](docs/OPS.md)                           | Complete kernel compiler DSL operation matrix, expression sugar, options, and tier rules                  |
| [docs/COOKBOOK.md](docs/COOKBOOK.md)                 | 7 practical, copy-pasteable recipes for scanning, UTF-8/Base64, imaging, FMA, compaction, ML, and testing |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)         | Module layout, granular entrypoints, `.crfrag` macro pipeline, CPU detection, and ABI invariants          |
| [docs/BENCHMARKS.md](docs/BENCHMARKS.md)             | Measured numbers with an environment header, methodology, and the auto-vectorization comparison          |
| [docs/TECH_DEBT.md](docs/TECH_DEBT.md)               | Known structural debt, owner roles, and exit paths                                                       |
| [docs/TRIAGE.md](docs/TRIAGE.md)                     | Work queue, verification commands and completion criteria                                                 |
| [docs/PLAN.md](docs/PLAN.md)                         | Tier layout, dispatch decisions and completed elementwise comparison                                      |
| [CHANGELOG.md](CHANGELOG.md)                         | Release history and Track 1–4 feature highlights                                                          |
| [tools/verify.sh](tools/verify.sh)                   | Local formatting, fragment integrity, debug/release spec, and consumer verification script                |
| [.github/workflows/ci.yml](.github/workflows/ci.yml) | Native CI matrix across x86-64 Linux/Windows/macOS and ARM64 Linux/macOS/Windows                          |
