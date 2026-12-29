# Changelog

This file lists what changes for code that uses the shard. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Speeds are in
[BENCHMARKS.md](docs/BENCHMARKS.md). Every entry written while 0.3.0 was being
developed, including tests, tools and CI, is in the
[0.3.0 development log](docs/history/CHANGELOG-0.3.0-development.md).

## [Unreleased]

The next release is planned for `0.3.0`.

### Upgrading from 0.2.0

**Rename these.** The compiler reports each old name as undefined or as a file
it cannot find.

| 0.2.0 | Now |
| --- | --- |
| `simd:` in `shard.yml`, `require "simd"` | `SIMD:`, `require "SIMD"` |
| `simd/compiler`, `simd/core`, `simd/complex`, `simd/compress`, `simd/distances` | The same names under `SIMD/` |
| `simd/int_compiler`, `simd/float_compiler` | `SIMD/integer-compiler`, `SIMD/floating-point-compiler` |
| `simd/json`, `simd/utf8`, `simd/base64`, `simd/clmul`, `simd/half_float` | `SIMD/JSON`, `SIMD/UTF-8`, `SIMD/Base64`, `SIMD/CLMUL`, `SIMD/half-precision` |
| `simd/linalg`, `simd/math`, `simd/norm`, `simd/quant` | `SIMD/algebra/linear`, `SIMD/mathematics`, `SIMD/normalization`, `SIMD/quantization` |
| `SIMD::KernelCompiler` | `SIMD::Kernel::Compiler` |
| `SIMD::LinAlg`, `SIMD::Math`, `SIMD::Quant` | `SIMD::Algebra::Linear`, `SIMD::Mathematics`, `SIMD::Quantization` |
| `SIMD::ByteClass::AsciiDigit`, `AsciiHexDigit`, `AsciiWhitespace` | `SIMD::Byte::Class::ASCIIDigit`, `ASCIIHexadecimalDigit`, `ASCIIWhitespace` |
| `SIMD::ByteClass::AsciiIdentifierStart`, `AsciiIdentifierContinue` | `SIMD::Byte::Class::ASCIIIdentifierStart`, `ASCIIIdentifierContinue` |

**Building for AArch64 needs LLVM 16 or later.** The official macOS build of
Crystal bundles LLVM 15, so Apple silicon needs another build, such as
Homebrew's. x86-64 has no such floor.

**Behavior that changed without a new name:**

- `SIMD::Backend` has three more members, `SSE41`, `AVX512` and `SVE`. A `case`
  that lists every member needs them, and `SIMD.supported_backends` can return
  more values.
- An explicit backend is now a ceiling for each call. `SSE2` no longer uses
  SSE4.1 or SSSE3 kernels, so some operations run scalar code for it, and
  `AVX512` no longer stands for AVX2. Float results of an explicit request can
  differ from 0.2.0 in their last bits.
- An unsupported explicit backend raises before any other argument is checked,
  even for empty input.
- A generated family whose stores are interleaved, none of them with three
  planes, no longer has `_avx2_vnni`, `_avx512_vnni` or `_avx512_ext` helpers
  under `private_kernels: false`. Call the family, or generate one tier with
  `compile`.

### Added

- `SIMD.sum` for `Float32` and `Float64`, with the same bits on every backend.
- `SIMD.gather`, which copies `src[indices[i]]` to `dst[i]` for `UInt32` after
  checking every index. It has NEON and AVX2 kernels.
- `SIMD.scatter`, which copies `src[i]` to `dst[indices[i]]` for `UInt32` after
  checking every index with NEON or AVX2. Where an index repeats, the last
  value stays.
- `SIMD.masked_load` and `SIMD.masked_store`, which copy the `UInt32` elements
  that a packed mask turns on and never touch the others. They have AVX-512,
  AVX2 and SVE kernels, and `masked_load` has a NEON one.
- `mask:` for `SIMD.gather` and `SIMD.scatter`. An index whose bit is off is
  ignored and may hold any value.
- The `vpmaskmov` token in `SIMD_DISABLE_FEATURES`, and
  `SIMD::CPU.vpmaskmov?`. It keeps `masked_load` and `masked_store` from using
  that AVX2 instruction. `masked_store` never uses it on AMD CPUs without
  AVX-512, where another kernel is faster.
- `SIMD.last_mismatch`, the last byte that differs between two inputs.
- `SIMD::Byte::Set`, which prepares needles once for repeated `find_any_of` calls.
- Float32 graphs can read and write FP16 and BF16 slices, and can load and
  store two to four interleaved channels.
- `SIMD::Backend::SVE` on Linux and Windows, with SVE kernels for `exp_f32` and
  SVE2 kernels for `find_any2`, `find_any3` and `find_any_of`.
- AVX-512 kernels for elementwise operations and for `find_byte`, `find_any2`, `count_byte`,
  `first_non_ascii`, `first_mismatch` and `equal_bytes?`.
- SME kernels for `gemm_f32` and `gemm_f64`, and SME2 kernels for float and
  8-bit dot products and `gemv_u8_i8_i32`. Apple M4 and M5 have both.
- Dot product and I8MM kernels for `SIMD::Quantization` on AArch64, and native
  half-precision `add`, `sub`, `mul`, `div` and `fma` on Arm with FP16.
- AArch64 feature detection on Windows beyond NEON.
- Dispatch tracing with `SIMD_TRACE_DISPATCH=1` or `SIMD::CPU.capture_dispatch`,
  and `SIMD::CPU.tier`.
- `examples/changed-rectangle.cr`, the bounding box of the pixels that changed
  between two frames.

### Changed

- Most kernels are faster than in 0.2.0. Byte searches and counts, elementwise
  operations, dot products and distances, normalization, matrix products and
  half-precision reductions read more vectors per step, and most finish the
  last partial block without a scalar loop.
- On an Apple M5 Pro, `first_mismatch`, `equal_bytes?`, `find_byte` and
  searches with a `SIMD::Byte::Set` now run at the speed of hand-written NEON
  at the lengths tested, on its fast and its slower cores. The exceptions are
  comparisons of one fixed length under 16 bytes, which take up to 0.5 ns
  longer, and text with many matches, where a match takes up to 10% longer.
- `UTF8.valid?` has new AVX-512, AVX2 and NEON kernels, which also check inputs
  under 16 bytes. They take 0.2 to 0.9 times as long as before at most lengths.
  The exceptions are 4 bytes of Chinese or Japanese text, which take up to 1.6 ns
  longer, and 64 to 256 bytes with an accent here and there on Neoverse, up to
  2.5 ns longer. The AVX-512 kernel needs VBMI. CPUs that have AVX-512 without it
  run the AVX2 kernel.
- `SIMD::Base64` encodes and decodes the whole input with vectors, from the first
  byte to the last. On servers, inputs of 1 to 47 bytes whose length changes from
  call to call take 0.2 to 0.4 times as long to encode as before, and texts of 2 to
  64 characters 0.3 to 0.6 times as long to decode. Longer inputs take 0.4 to 1 times
  as long. The exceptions are inputs of one short length again and again: 1 byte,
  2 to 4 characters, and on Neoverse 49 and 100 bytes or 66 and 132 characters, which
  take up to 9 ns longer.
- `count_byte` and `count_byte_range` take inputs under 16 bytes as one or two words, in 0.25 to
  0.8 times the time from 4 bytes on. On ARM64 they and `count_byte_class` no longer count the last 1 to
  15 bytes one by one: 63 bytes take 0.3 to 0.5 times as long as before. When one length repeats, some
  take longer: 1 to 3 bytes up to 1.1 ns, and on Neoverse 65 or 200 bytes up to 2.5 ns, or 4.5 for a class.
- `find_byte`, `find_any2` and `find_any_of` with a prepared set always put their
  usual search into the caller. That is faster for short inputs and makes each
  call larger in the program, by 80 to 260 instructions on x86-64.
- `first_mismatch` and `equal_bytes?` compare inputs under 16 bytes as one or
  two words in place of byte by byte. On the M5 Pro, 15 equal bytes take 1 ns,
  down from 5 and 9.
- On x86-64 `first_mismatch` and `equal_bytes?` compare up to 32 bytes in the caller. With
  AVX-512, 1 to 15 bytes of unpredictable length take 1.2 to 1.7 ns, down from 5.7 to 8.6. Equal
  inputs of 16 to 32 bytes take about half as long on every CPU. `first_mismatch` under 16 bytes
  can take up to 0.7 ns longer without AVX-512. A trace under `Auto` now says `avx512` for up to
  15 bytes and `sse2` for 32.
- On x86-64 `first_mismatch` and `equal_bytes?` compare 33 to 128 bytes with fewer branches. When
  the length is unpredictable, equal inputs take 0.30 to 0.45 of the time with AVX-512 and 0.76 on
  Zen 3. With AVX-512, 129 to 512 bytes take 0.76 to 0.87 of the time then, but 6 to 31% longer when
  the same lengths keep repeating in the same order. `Auto` now uses AVX-512 from 33 bytes, and a
  trace says so.
- With AVX-512 `first_mismatch` on equal inputs of 33 to 64 bytes takes 0.86 to 0.93 of the time and on rows
  of 48 to 128 bytes 0.74 to 0.88. `equal_bytes?` there takes up to 9% longer on AMD and up to 17% less on
  Emerald Rapids.
- With AVX-512 `equal_bytes?` compares 33 to 128 bytes with 32-byte loads. It takes 12 to 32% less time on
  Zen 5 and 5 to 20% less for rows of 48 to 128 bytes on Zen 4 and Granite Rapids. Equal inputs of 33 to 64 bytes can take
  up to 18% longer on Intel CPUs.
- With AVX-512 `first_mismatch` and `equal_bytes?` on equal rows of 272 and 528 bytes take 0.81 to 0.95 of
  the time.
- With AVX-512 `first_mismatch` and `equal_bytes?` on equal inputs over 128 bytes take up to 16% less time, on
  Intel CPUs at almost every length and on AMD CPUs mostly up to 256 bytes.
- On Arm Linux with SVE, `first_mismatch` and `equal_bytes?` compare up to 16 bytes
  in one step that is the same for every length. On Neoverse, `equal_bytes?` on 1 to
  15 bytes of unpredictable length takes 1.4 to 1.8 ns, down from 5.2 to 5.6. At 32
  bytes `equal_bytes?` can take 0.2 to 0.6 ns longer. Explicit `SVE` uses it too.
- On Arm `first_mismatch` and `equal_bytes?` find a difference with fewer branches. When 16 to 64 bytes
  differ in any place and the lengths are new to the CPU, they take 36 to 69% less time on Neoverse and 69 to 79% less on an M5 Pro.
  When the CPU has learned the lengths and the places, `first_mismatch` takes up to 1.4 times as long on Neoverse.
- `first_mismatch` and `equal_bytes?` on two `String`s are inlined into the caller like
  those on `Bytes`.
- On x86-64, `first_mismatch`, `equal_bytes?`, `find_byte` and searches with a
  `SIMD::Byte::Set` whose tables are exact take 23 to 49% fewer instructions
  from 16 to 64 bytes. From 8 to 15 bytes `find_byte` and those sets take 44 to
  79% fewer, and `first_mismatch` takes 3 more. From 32 to 64 bytes `find_byte`
  runs in the caller and takes another 14 to 29% less time, and from 16 to 32 bytes
  those sets take another 14 to 40% less. `find_byte` uses AVX-512 from 65
  bytes and takes 68 to 75% less time on 64 to 255 bytes of unpredictable
  length, and up to 9% longer on inputs of 300 bytes. With VBMI, sets use it from the first byte and take 65 to 78% less time
  on 1 to 31 bytes of unpredictable length. Inputs of one fixed length from 16
  to 32 bytes can take up to 18% longer than with AVX2. Sets of two or more take
  another 46 to 62% less time on 129 to 255 bytes of unpredictable length. Sets of
  two compare with both bytes over 256 bytes, which takes another 10 to 35% less
  time from there to 1,023 bytes of unpredictable length. On four server
  CPUs the median time over the cases tested fell by 25 to 28%, next to the
  same C code.
- On x86-64 `find_any2` runs its usual searches in the caller, and with AVX-512 it uses that from the
  first byte. When the length is unpredictable, 1 to 31 bytes then take 70 to 82% less time, 64 to 255 bytes 60 to
  72% less and 256 to 1,023 bytes 28 to 66% less. Matches in text take 6 to 20% less, and more on Ice Lake, when the
  CPU has not seen the text before. Without AVX-512, 5 to 64 bytes take 4 to 52% less. An input of 1 or
  3 bytes whose length never changes can take up to 31% longer, at most 1 ns. On Zen 4 text that is searched again and
  again takes 9% longer. A trace under `Auto` now says `avx512`, or `sse2` under 16 bytes without it.
- On x86-64 the byte searches with AVX2 search inputs from 512 bytes in new steps. That is every search on CPUs without AVX-512, and
  `find_any3`, `find_byte_range` and `find_byte_class` on all of them. In source code, JSON, Markdown and JavaScript that the CPU has not seen
  before, finding line ends takes 8 to 15% less time, quotes 3 to 8% less, a set of three 9 to 31% less and white space about 8 to 24% less.
  Commas take 1% less to 3% more. `find_any2` and ranges take 9 to 25% less at 64 KiB, except on Zen 5. **The cost:** `find_byte` takes 4
  to 12% longer in a text of 8 KiB that is searched again and again, and the other searches up to 11% longer on 600 to 1,024 bytes without a
  match, 16% for ranges on Ice Lake.
- On Linux on Arm, `find_byte` reads from 16-byte boundaries from 1 KiB. On Neoverse N2 it takes 14 to 21% less time once the data
  no longer fits the first cache.
- On Arm CPUs with SVE2, searches with such a set use NEON up to 127 bytes, with
  24 to 85% fewer instructions from 8 to 64 bytes. On Neoverse N2 a set of six
  takes 3 ns at 16 bytes, down from 10.
- On NEON, `find_byte` searches 4 to 15 bytes as one vector and takes a third
  to a half of its old time. `find_any2`, `find_any3`, `find_byte_range` and
  `find_byte_class` are faster on text with many matches.
- A `SIMD::Byte::Set` of nine or more bytes is searched without a second check
  when its bytes form at most eight groups, as letters, digits or `A` to `Z`
  do. On the M5 Pro this takes 11% off long searches. x86-64 uses it too and
  has not been timed.
- Generated UInt8 and Int8 dot products use AVX512-VNNI from 21 elements, down
  from 32.
- Kernel compiler errors name the fix. A parameter with no input declaration
  gets the naming rule, a ternary or `if` points to `choose`, and `abs` or
  `min` called on a lane names the function to use.
- `tools/benchmark-versus-C.sh` brings its own C, in `tools/versus-C`, and its
  summary counts plain loops apart from SIMD kernels. `CYCLES=1` counts cycles
  and instructions on macOS.
- `tools/migrate-private-kernels.mjs --check` no longer reports a call to a
  family that the same file declares.

### Fixed

- Generated integer graphs without a store that end in `first_match`, `any_match` or `all_match` stop at the
  match, as float graphs already did. They used to read the whole input. A match at byte 50 of 1 MiB takes 2 to 4 ns on
  the x86-64 CPUs tested, down from 6,300 to 22,400. Inputs that do not fill their last vector no longer end in a scalar
  loop, except below one vector (below 8 bytes in graphs on 8-bit and 16-bit elements on x86-64) and with
  interleaved or narrow sources. After four vectors with a test each, four share one. On x86-64, `Auto` calls the kernel without the full
  dispatcher. When nothing matches there, the median case takes 22 to 44% less time on six server CPUs and inputs
  from 1 KiB take 0.32 to 1.04 of the time. `any_match` and `all_match` graphs on 2 or 3 elements of 32 bits take up to
  1.4 times as long there, at most 0.9 ns more.
- Windows x64 could lose the caller while unwinding through some AVX kernels.
- `cosine_similarity_f64` and `cosine_distance_f64` are correct for vectors whose
  squares underflow or overflow, which gave a similarity of 0.0 or NaN.
- `gemm` and `gemv` finish safely when a dimension reaches `Int32::MAX`.
- SME kernels follow a streaming vector length that changes between calls, and
  leave a caller's pending ZA state alone.
- Slices that start at an odd byte address work in elementwise operations,
  widening and narrowing, packed masks and sums.
- An explicit `AVX512` request to a generated family no longer runs a kernel
  whose extension the CPU lacks, which could stop the program.
- `SIMD_DISABLE_FEATURES` is honored for `ssse3` in short `find_any_of` calls and
  for `bmi2` and `popcnt` in AVX-512 kernels.
- Families with two- or four-plane `store_lanes` and a byte `dot_widen` compile
  on x86-64 under the default options.
- 64-bit `!=` in `compile_family` gets an SSE4.1 kernel, as `==` did.
- `BF16.from_f32` flushes subnormal inputs on every backend.
- `sincos_f32` and `sincos_f64` match separate `sin` and `cos` calls bit for bit
  in release builds.
- A graph that needs 15 general registers is rejected with a clear message on
  macOS x86-64.
- Float division on AVX-512 no longer sets the invalid-operation flag from
  unused lanes.

## [0.2.0] - 2026-12-03

### Breaking Changes
- **`compile_family` defaults to `private_kernels: true`:** Generated per-tier helper methods (`<name>_scalar`, `<name>_sse2`, `<name>_sse41`, `<name>_avx2`, `<name>_avx512`, `<name>_neon`, etc.) are now `private` by default so only the checked public dispatcher `self.<name>` is exposed in user modules and `crystal docs`. Pass `private_kernels: false` to opt out and export per-tier helpers publicly.
- **Migration codemod (`tools/migrate-private-kernels.mjs`):** Added `--check` and `--apply` codemod to scan `compile_family` declarations for direct external tier calls and automatically insert `private_kernels: false`.
- **Unconditional read-only destination rejection:** All mutating APIs now unconditionally raise `ArgumentError` on read-only destination slices even when `dst.size == 0`, matching Crystal stdlib `Slice#fill` / `Slice#copy_from`.

### Added
- **Track 4 ML & scientific expansion:**
  - Vectorized `Float32`/`Float64` distances in `SIMD/distances`: `SIMD.dot_f32/f64`, `l2_squared_f32/f64`, `l2_f32/f64`, `cosine_similarity_f32/f64`, and `cosine_distance_f32/f64` (AVX-512F+FMA, AVX2+FMA, AVX2, SSE2, AArch64 NEON, Scalar).
  - Native IEEE-754 binary16 arithmetic in `SIMD/half-precision`: `SIMD::FP16.add`, `sub`, `mul`, `div`, and `fma` using native AVX-512FP16 (`vaddph`/`vsubph`/`vmulph`/`vdivph`/`vfmadd213ph`) with AVX2+F16C, F16C-128, AArch64 NEON, and single-rounded Scalar fallbacks.
  - Vectorized `Float64` transcendentals in `SIMD/mathematics`: `SIMD::Mathematics.exp_f64`, `log_f64`, `sin_f64`, `cos_f64`, `sincos_f64`, `tanh_f64`, and `sigmoid_f64` (`<= 2–3 ULP`) across AVX-512, AVX2+FMA, AVX2, SSE2, AArch64 NEON, and Scalar.
  - Native BFloat16 arithmetic in `SIMD/half-precision`: `SIMD::BF16.add`, `sub`, `mul`, `div`, and `fma` using AVX-512BF16 (`vcvtneps2bf16`) with exact FTZ+RNE+NaN-quieting AVX2, SSE2, AArch64 NEON, and Scalar fallbacks.
  - Vectorized ML activations in `SIMD/mathematics`: zero-allocation `SIMD::Mathematics.softmax_f32/f64`, `gelu_f32/f64`, `rmsnorm_f32/f64`, and `layernorm_f32/f64` (also available standalone via `require "SIMD/normalization"`) across AVX-512, AVX2, SSE2, AArch64 NEON, and Scalar.
  - Pure-Crystal dense linear algebra (`require "SIMD/algebra/linear"`): `SIMD::Algebra::Linear.axpy_f32/f64`, 4-row-tiled `gemv_f32/f64`, and cache-blocked register-tiled `gemm_f32/f64` across AVX-512F+FMA, AVX2+FMA, AVX2, SSE2, AArch64 NEON, and Scalar.
  - Quantized INT8 inference (`require "SIMD/quantization"`): `SIMD::Quantization.dot_u8_i8`, `dot_i8_i8`, `quantize_sym_f32_to_i8`, `dequantize_sym_i8_to_f32`, and 4-row-tiled `gemv_u8_i8_i32` with live AVX-512 VNNI (`vpdpbusd`) and AVX-VNNI acceleration.
  - Macro compiler global type-path normalization: `compile_family`, `compile`, and `compile_float` now accept top-level `::`-qualified type paths (`::UInt8`, `::Bytes`, `::Slice(::Float32)`).
- **Granular domain entrypoints & `src/SIMD/core.cr`:** Extracted core types, CPU detection, and buffer validation into `src/SIMD/core.cr` so downstream shards can require individual domains (`SIMD/core`, `SIMD/UTF-8`, `SIMD/Base64`, `SIMD/JSON`, `SIMD/CLMUL`, `SIMD/compress`, `SIMD/half-precision`, `SIMD/mathematics`, `SIMD/distances`, `SIMD/complex`, `SIMD/compiler`) without pulling in the entire library.
- **NEON bank-aware 32-register allocator:** Upgraded AArch64 NEON register allocation to utilize the full 32-register `v0`–`v31` bank with bank-aware live-range tracking and scratch management.
- **CI guardrails:** Added automated checks for `shard.yml` YAML validity, GFM Markdown link/anchor integrity across docs, `crystal docs --format=json` internal-API leak detection (0 leaks), `examples/*.cr` `--no-codegen` verification, and live execution of all Crystal code blocks in `README.md` and `docs/COOKBOOK.md`.
- **Documentation suite:** Added comprehensive `README.md`, `docs/OPERATIONS.md` compiler DSL reference, and `docs/COOKBOOK.md` end-to-end recipes.

### Changed
- **Track 4 architecture split:** Split Track 4 domains (FP16/BF16, transcendentals, bit/byte distances, and complex arithmetic) into dedicated per-architecture x86, ARM64, and scalar implementation modules for cleaner compilation and maintenance.

## [0.1.0] - 2026-12-02

First minor release of `crystal-simd-native`: pure Crystal inline-assembly SIMD kernels and a compile-time macro kernel compiler with zero C/FFI or runtime dependencies (Crystal >= 1.20.0).

### Added
- **Track 1 — Native AArch64 NEON float, DotProd, & I8MM:**
  - Native NEON `Float32` and `Float64` codegen in `SIMD::Kernel::Compiler` (`compile_float` / `compile_family`) including fused multiply-add, early-exit float matches, converting stores, and pairwise reductions.
  - AArch64 DotProd (`udot`/`sdot`) and I8MM (`usdot`) `dot_widen` tiers with runtime `SIMD::CPU.dotprod?` / `SIMD::CPU.i8mm?` dispatch and native ARM64 CI jobs (`ubuntu-24.04-arm`, `macos-15`).
- **Track 2 — 64-bit integer compiler, bit/shift/rotate ops, & `SIMD.compress`/`expand`:**
  - `Int64` and `UInt64` graph support in `SIMD::Kernel::Compiler` alongside per-lane variable shifts (`shl_var`, `shr_var`, `sar_var`), constant and variable rotates (`rotl_const`, `rotr_const`, `rotl_var`, `rotr_var`), and leading/trailing zero counts (`lzcnt`, `tzcnt`) with AVX-512CD and AVX-512VBMI2 tiers.
  - Ready-made `SIMD.compress` and `SIMD.expand` masked stream compaction/expansion across 8/16/32/64-bit integer and `Float32`/`Float64` slices (including Zen 4-safe register-destination AVX-512 compress/expand and BMI2/NEON paths).
- **Track 3 — Carry-less/GF(2), CRC32C, UTF-8, Base64, & JSON structural indexing:**
  - `SIMD.clmul64`, `SIMD.prefix_xor`, `SIMD.crc32c`, `SIMD.gf2p8affine`, and `SIMD.bit_reverse_bytes` with runtime-gated PCLMULQDQ/VPCLMULQDQ, GFNI, and ARM64 PMULL backends.
  - `SIMD::UTF8` (`valid?`, `SIMD.valid_utf8?`), `SIMD::Base64` (`encode`/`decode`, URL-safe variants, `encode_to_string`/`decode_to_bytes`), and `SIMD::JSON` (`index_structural`, `index_structural_copy`).
- **Track 4 — FP16/BF16, transcendentals, bit/byte distances, & complex arithmetic:**
  - `SIMD::FP16` and `SIMD::BF16` conversions (`to_f32`, `from_f32`) and fused `Float32`-accumulated `dot_f32` / `l2_squared_f32` reductions (F16C, AVX-512BF16, ARM64 NEON with `arm_bf16` for BF16).
  - `SIMD::Mathematics` `Float32` transcendentals (`exp_f32`, `log_f32`, `sin_f32`, `cos_f32`, `sincos_f32`, `tanh_f32`, `sigmoid_f32`), bit/byte distances (`hamming_bits`, `hamming_bytes`, `jaccard_bits`, `tanimoto_distance_bits`), and `SIMD::Complex` interleaved `Float32`/`Float64` multiplication, conjugate multiplication, and squared magnitude.
- **DSL ergonomics & expression sugar:**
  - Automatic `element_type` inference in `SIMD::Kernel::Compiler.compile_family` for homogeneous `Bytes`/`Slice(T)`/`T` parameter tuples and `u8 × i8` `dot_widen` graphs.
  - Unified runtime scalar parameters and inline numeric/ASCII `Char` literals directly in kernel operations.
  - Expression sugar across integer graphs (`&+`, `&-`, `&*`, unary `&-`, `&`, `|`, `^`, `~`, `!`, auto-fused `a & ~b`, `<<`, `>>`, `==`, `!=`, `<`, `<=`, `>`, `>=`, `clamp(x, lo, hi)`) and float graphs (`+`, `-`, unary `-`, `*`, `/`, comparisons, mask `&`/`|`/`^`/`~`/`!`, `clamp(x, lo, hi)`), plus `bit_and_not`, `neg_wrap`, `abs_wrap`, and float `mask_xor`.
  - Visibility and tracing controls: `private_kernels: true` and `trace: :family` on `compile_family`, and `visibility: :private` on direct `compile` / `compile_float` kernels.
- **Float match, `clamp`, & opt-in FMA:**
  - Float early-exit reductions (`any_match`, `first_match`, `all_match`) for `Float32` and `Float64` across Scalar, SSE2, AVX2, AVX-512 (including `masked_tail:`), and NEON.
  - Native `mul_sub_float` and `neg_mul_add_float` FMA3/NEON lowering and opt-in `fuse_fma: true` contraction of `(a * b) ± c` and `c ± (a * b)`.
- **Vectorized `SIMD.find_any_of` & `String` byte-search overloads:**
  - `SIMD.find_any_of` across `Bytes`/`String` combinations with fast paths for 1–4 unique needles, exact SSSE3/AVX2 nibble-LUT for 5–8 unique needles, and verified nibble-LUT + 256-bit bitmap for 9–255 unique needles.
  - Zero-copy `String` overloads (`String#to_slice`, raw UTF-8 byte semantics) for `find_byte`, `count_byte`, `first_non_ascii`, `find_any2`, `find_any3`, `find_any_of`, `first_mismatch`, `equal_bytes?`, `find_byte_range`, `count_byte_range`, `find_byte_class`, and `count_byte_class`.
- **Public API isolation & metadata:**
  - `# :nodoc:` isolation on internal backend modules (`SIMD::Scalar`, `SIMD::X86::*`, `SIMD::ARM::*`, `SIMD::Kernel::Rounding`, `SIMD::Precision::Half`), internal macros in `SIMD::Mathematics`, internal helpers (`SIMD::UTF8.valid_scalar`, `validate_*`), usage docstrings on `compile`, `compile_float`, and `compile_family`, and `shard.yml` package description.
- **Adversarial hardening & verification suite:**
  - Five rounds of adversarial hardening covering inline-assembly register clobbers, CPU feature-mask dispatch, `PROT_NONE` guard-page boundaries (`tools/compiler-guard-pages.cr` and `tools/run-compiler-guards.mjs` with must-fault negative control), XMM/ZMM/opmask register-poisoning and canary-buffer spec utilities, and a seeded 80-graph macro differential fuzzer (`tools/fuzz-macro-graphs.cr`).

### Changed
- **Unified single-source desugarer & modularized compiler fragments:** Consolidated expression desugaring into `src/SIMD/compiler/kernel-compiler/15-desugar.crfrag` shared by `compile`, `compile_float`, and `compile_family`, and modularized compiler/family sources into ordered `.crfrag` fragments verified by `tools/kernel-compiler-fragments.mjs --check` (including macro-nesting balance verification).
- **Cross-platform & CI verification parity:** Upgraded `tools/verify-consumer.sh` for both `require "SIMD"` and `require "SIMD/compiler"` (integer + float FMA/`rsqrt_float`), redirected build outputs to temporary directories away from tracked `docs/evidence/`, hardened `tools/verify-checkpoint.mjs` for non-Git tarball checkouts, and verified Node 18 compatibility across tooling.

## [0.0.26] - R75–R78

### Added
- **Float early-exit reductions (R78):** `any_match`, `first_match`, and `all_match` in `Float32` and `Float64` macro graphs across Scalar, SSE2, AVX2, and AVX-512 (including `masked_tail: 1`).
- **`clamp` sugar and opt-in `fuse_fma: true` (R78):** `clamp(x, lo, hi)` expression sugar across integer and float graphs, native `mul_sub_float` / `neg_mul_add_float` FMA3 lowering, and opt-in `fuse_fma: true` contraction of `(a * b) ± c` and `c ± (a * b)`.
- **Multi-needle byte search and `String` overloads (R78):** `SIMD.find_any_of` across `Bytes`/`String` combinations (fast paths for 1–4 needles, exact SSSE3/AVX2 nibble-LUT for 5–8 unique needles, and verified nibble-LUT + 256-bit bitmap for 9–255 unique needles) plus zero-copy `String` overloads for `SIMD.first_mismatch` and `SIMD.equal_bytes?`.
- **DSL ergonomics (R75–R77):** Unified runtime scalar parameters and inline compile-time literals, `visibility: :private` / `private_kernels: true` isolation, `bit_and_not`, `neg_wrap`, `abs_wrap`, float `mask_xor`, and expression sugar (`&+`, `&-`, `&*`, `a & ~b`, comparisons, shifts, and post-store multi-output sugar).
- **Permanent R75–R78 verification coverage:** Expanded `tools/fuzz-macro-graphs.cr` from 61 to 72 graphs (`g62`–`g72`) and extended `tools/compiler-guard-pages.cr` with `PROT_NONE` head/tail boundary coverage for R75–R78 kernels and `SIMD.find_any_of`.

## [0.0.24] - Checkpoint 78 (through R73)

Development release with no C, FFI, or runtime dependencies (requires Crystal >= 1.20.0 for `@[TargetFeature]`).

### Ready-made Operations (`require "SIMD"`)
- **Byte search, counting, and comparison:** `find_byte`, `count_byte`, `first_non_ascii`, `find_any2`, `find_any3`, `first_mismatch`, `equal_bytes?`, `xor!`, and ASCII byte-class helpers.
- **Integer and float arithmetic:** wrapping `add`/`sub`/`bit_and`/`bit_or`/`bit_xor` across `Int8`–`UInt64`, saturating `add_saturating`/`sub_saturating` (`Int8`/`UInt8`/`Int16`/`UInt16`/`Int32`/`UInt32`), wrapping 16-bit `mul`, and `Float32`/`Float64` `add`/`sub`/`mul`/`div`, `sqrt`, IEEE sign-bit ops, and ordered extrema/clamps.
- **Predicates, shifts, and packed masks:** integer min/max, comparisons, uniform and variable shifts/rotations, fused byte-range selection (`select_byte_range`), and native bit-packed Boolean mask production, algebra, expansion, and selection.
- **Backends and runtime dispatch:** Scalar reference oracle, SSE2, SSSE3/SSE4.1, AVX2, and AArch64 NEON backends with runtime `SIMD::CPU` detection and explicit `backend:` selection (`Auto`, `Scalar`, `SSE2`, `AVX2`, `NEON`).

### Compile-time Kernel Compiler (`require "SIMD/compiler"`)
- **Macro graph compilers:** `SIMD::Kernel::Compiler.compile_family` (checked multi-tier dispatch with scalar fallback), `compile` (direct single-tier integer/routing kernel), and `compile_float` (direct single-tier float kernel).
- **Integer graphs (`UInt8`, `Int8`, `UInt16`, `Int16`, `UInt32`, `Int32`):** wrapping and saturating arithmetic, multiplies, averages, bitwise ops, shifts, `popcount`, `byte_swap`, 16- and 64-entry table lookups (`lookup64`), comparisons/masks, `choose`, clamps, mixed-width widening loads and truncating/saturating stores, multiple destination stores, interleaved `load_lane`/`store_lanes`, and reductions (`sum_wrap`, `sum_widen`, `dot_widen` including VNNI and `u8 × i8`, `min_reduce`, `max_reduce`, `first_match`, `count_match`, `any_match`, `all_match`).
- **Float graphs (`Float32`, `Float64`):** exact IEEE arithmetic (`add_float`, `sub_float`, `mul_float`, `div_float`, `sqrt_float`, `rsqrt_float`, `mul_add_float` FMA, `min_float`, `max_float`, `abs_float`, `neg_float`, `round_float`), comparisons/masks/`choose`, converting loads and stores (`store_sat`, `store_round`), and deterministic 128-byte pairwise `sum_float`, `dot_float`, and `count_match`.
- **Target tiers:** SSE2, SSE4.1, AVX2, AVX-512 (32 registers and masked tails), and AArch64 NEON integer codegen (cross-compiled), with compile-time fragment verification and full documentation through R73.
