# Changelog

All notable changes to `crystal-simd-native` are documented in this file.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added
- **Exact-tier backend requests:** `SIMD::Backend` gains `SSE41` and `AVX512` alongside `Auto`/`Scalar`/`SSE2`/`AVX2`/`NEON`. `SIMD::Backend#family` maps a request onto the dispatch family that carries it (`SSE41` -> `SSE2`, `AVX512` -> `AVX2`), so every existing dispatcher keeps its structure and all previously valid values behave exactly as before.
- **Per-call tier pinning for compiler kernels:** generated `compile_family` dispatchers pass `exact: true` to `SIMD::CPU.resolve` and gain `when .sse41?` / `when .avx512?` branches, running the highest kernel the graph emits at or below the requested tier instead of requiring a process-wide `SIMD_DISABLE_FEATURES` mask.
- **Fragment contract headers:** all 37 `.crfrag` fragments now open with machine-checked `# reads:` / `# emits:` lines naming the macro-local variables they consume from earlier phases and define for later ones; 21 of them previously had no header comment at all. Each header sits above the fragment's own prose, separated by a blank line, so the `macro compile...` doc comments that `crystal docs` publishes are unchanged.
- **`node tools/kernel_compiler_fragments.mjs --interfaces [integer|float|family]`:** derives those contracts rather than trusting them. It scans every `{% ... %}` and `{{ ... }}` body, keeping `#{...}` interpolations (real macro code) while stripping string, comment and regex literals; separates assignment targets from right-hand-side reads, so `{% body = body.gsub(...) %}` still counts as reading `body`; carries the `{% for %}` block stack across fragment boundaries, so the three loops that span fragments (`ir`, `node`, `mode`) resolve to their binding site; and attributes each read to the nearest earlier provider.

### Changed
- **Scalar backend layout:** `backends/scalar/scalar.cr` moves out to `backends/scalar.cr`, so all three backend trees follow one convention - a tier's shared base module file sits beside its folder (`scalar.cr`/`scalar/`, `arm/neon.cr`/`arm/neon/`, `x86/sse2.cr`/`x86/sse2/`, `x86/avx2.cr`/`x86/avx2/`).
- **x86-64 Track 1 backend layout:** `sse2_numeric.cr`, `sse2_byte_search.cr`, `avx2_numeric.cr`, `avx2_byte_search.cr`, and `avx2_short_byte_search.cr` move to `backends/x86/sse2/*.cr` and `backends/x86/avx2/*.cr` with the tier prefix dropped, mirroring the AArch64 layout. The shared `x86/sse2.cr` and `x86/avx2.cr` modules keep their names and location. Track 2–4 domain files and the feature-area files are unchanged, because they hold several tiers per file.
- **AArch64 backend layout:** the 15 `src/simd/backends/arm/neon_*.cr` files moved to `src/simd/backends/arm/neon/*.cr` with the `neon_` prefix dropped (`neon_math.cr` -> `neon/math.cr`), so a domain's AArch64 backend path now mirrors its x86-64 path (`backends/x86/math.cr` / `backends/arm/neon/math.cr`). The shared `arm/neon.cr` helpers stay in place. All `require`s are internal to this shard, so no consumer code changes; `docs/ARCHITECTURE.md` reflects the new layout.
- **Ready-made dispatch is family-based:** the 80 `case backend` dispatch sites in the Track 2-4 domains now switch on `backend.family`, so an exact-tier request can no longer fall into an `else`/`ArgumentError` branch. Behavior for `Auto`, `Scalar`, `SSE2`, `AVX2`, and `NEON` is unchanged; `SSE41`/`AVX512` run the `SSE2`/`AVX2` family kernel.
- **`kernel_compiler_fragments.mjs --check` is stricter:** it now fails on a missing contract header, on a header that omits a name the scan derives, and on a fragment reading a macro-local name that no earlier fragment defines and the macro signature does not declare. That last case catches a misspelled variable at the fragment that misspells it, instead of as an expansion error hundreds of lines away. Declaring a name the scan cannot find is a warning, not an error: the scan is lexical, and an over-declared header fails safe.
- **Version spec covers the docs:** `spec/version_spec.cr` now also checks the README's current-release line and install snippet and `docs/API.md`'s header and `SIMD::VERSION` row against `SIMD::VERSION`, so a release cannot ship stale version strings.
- **`.crfrag` ergonomics:** `.vscode/settings.json` maps `*.crfrag` to Crystal for highlighting, and CI's `verify` job publishes `kernel_compiler_fragments.mjs --join` output as the `joined-compilers` artifact before `verify.sh` runs, so a compiler-macro error's expanded line number can be looked up without a local checkout.

### Fixed
- **`r10` family spec:** now asserts against a tier that is genuinely unsupported on the host, clearing the aarch64-only `r10_kernel_family_spec` failure while still exercising the CPU-feature guard on every architecture.
- **`crystal docs` leak probes:** `dispatch_spec` and `p04b_byte_search_spec` now pass explicit sources (`src/simd.cr`, `src/simd/compiler.cr`), so the internal-API-leak checks build and run on aarch64 instead of failing on x86-only files.
- **Compile probes:** x86-64 diagnostic probes now cross-target `x86_64-unknown-linux-gnu` on other hosts via `CompileProbe.args` in `spec/spec_helper.cr`, and the NEON register-pressure probe is sized for the 32-register bank, so `crystal spec` and `tools/verify.sh` exercise the full probe suite on aarch64 instead of stopping at the x86-64 guard.
- **BF16 subnormal handling:** `BF16.from_f32` now flushes F32 subnormal inputs on FEAT_BF16 hardware, so the native `bfcvtn`/`bfcvtn2` kernel matches the scalar oracle and Intel `vcvtneps2bf16` bit-for-bit; `BF16.dot_f32`'s contract now names the native result flush (`vdpbf16ps`/`bfdot` flush subnormal intermediate results to zero).
- **ARM64 CI coverage:** the `r15-native-arm64` job now runs the spec suite natively on ARM64 Linux (masked, plus Track 4 with `arm_bf16` masked) and records each runner's CPU feature set, so CI runs the aarch64 suite, not just probe scripts, and its log shows whether the runner exercises the native BF16 path.
- **Release-mode sincos consistency:** `SIMD::Math.sincos_f32`/`sincos_f64` now stay bit-for-bit equal to separate `sin_*`/`cos_*` under `--release` on every platform; the fused scalar fallback routes each libm call through `@[NoInline]` wrappers so LLVM can no longer fold the adjacent `sin`/`cos` pair into libm's combined `sincos` (`__sincosf_stret`/`__sincos_stret` on macOS), whose result was 1 ULP from separate `sin`/`cos`. `crystal spec --release` and `tools/verify.sh` now pass on aarch64.
- **Uniform validation precedence:** every public entry point that dispatches to a kernel now rejects an unsupported explicit `backend` before any argument check, matching `docs/API.md` section 2. Previously the Track 1 hand-written and macro-generated ops (`abs_wrapping`, `clamp`, `select_bits`, the packed-mask and packed-integer families, and others), the Track 2 `compress`/`compress_copy`/`expand`/`expand_copy` and `Base64.encode`/`encode_urlsafe`/`decode`/`decode_urlsafe` families, and the generated `compile_family` dispatchers validated buffers first, so a call with both a bad argument and an unavailable backend reported the argument error from those ops but the backend error from `define_numeric_operation`, the `simd.cr` byte ops and the other Track 2-4 domains. `Backend::Auto` never raises for this reason and still reports the argument error, and no valid call changes kernel or tier; `pack_mask`/`pack_mask_u16` lose their unreachable "malformed mask before unavailable backend" special case, whose lane scan every kernel still performs. `spec/validation_precedence_spec.cr` pins every entry point the change reorders (one row per changed site or macro family, each carrying exactly one argument error), plus three entry points that were already backend-first (`SIMD.add`, `SIMD::FP16.to_f32`, `SIMD::Complex.mul_f32`) as controls.

### Documentation
- Added `.github/CODEOWNERS`, assigning every path to @Shaardvarked for now, and replaced the placeholder owner roles in `docs/TECH_DEBT.md`.
- `SIMD.supported_backends` now documents (in `docs/API.md` and its doc comment) why it lists only the dispatch families and never the exact tiers `SSE41`/`AVX512` that `SIMD::CPU.supported?` accepts; `spec/tier_selection_spec.cr` pins that contract.
- `SIMD::Validation.bytesize_u64` keeps its untyped `Slice` overload, now documented: family validation passes union-typed slices (a mixed-type `Tuple` iterated in a block), which cannot bind `Slice(T)`, and that overload's pointer arithmetic is what yields each member's element size. `spec/track3_cpu_features_spec.cr` pins the per-member result.
- Documented the exact-tier contract in `README.md`, `docs/API.md`, and `docs/OPS.md`.
- `docs/ARCHITECTURE.md` gained a "Fragment Contracts: What Each Phase Reads and Emits" section covering the header format, how the scan derives it, and why over-declaring warns instead of failing.
- `docs/ARCHITECTURE.md` gained a "Backend Directory Layout" section recording where each ISA tier actually lives, including that AVX-512 is a method-level tier (103 `@[TargetFeature]` methods with `_avx512` suffixes) with no directory, no `SIMD::X86::AVX512` module, and no Track 1 coverage.
- Added `docs/PLAN.md`, the decision-complete execution plan for the P0 signal block (the three known-red aarch64 specs, the compile-probe policy split, BF16 subnormal handling and ARM64 CI coverage), now marked complete, kept separate from the `docs/TRIAGE.md` queue it is drawn from.
- Added `docs/BENCHMARKS.md` (measured numbers with an environment header, methodology, and the LLVM auto-vectorization comparison), `docs/TECH_DEBT.md` (structural debt with owner roles, and exit paths where one exists — the `.crfrag` pipeline is recorded as a forced language constraint with no exit, only legibility work), and `docs/TRIAGE.md` (ordered work queue with reproduction commands, the known-red spec baseline, and the verification ladder).

## [0.2.0] - 2026-12-03

### Breaking Changes
- **`compile_family` defaults to `private_kernels: true`:** Generated per-tier helper methods (`<name>_scalar`, `<name>_sse2`, `<name>_sse41`, `<name>_avx2`, `<name>_avx512`, `<name>_neon`, etc.) are now `private` by default so only the checked public dispatcher `self.<name>` is exposed in user modules and `crystal docs`. Pass `private_kernels: false` to opt out and export per-tier helpers publicly.
- **Migration codemod (`tools/migrate_private_kernels.mjs`):** Added `--check` and `--apply` codemod to scan `compile_family` declarations for direct external tier calls and automatically insert `private_kernels: false`.
- **Unconditional read-only destination rejection:** All mutating APIs now unconditionally raise `ArgumentError` on read-only destination slices even when `dst.size == 0`, matching Crystal stdlib `Slice#fill` / `Slice#copy_from`.

### Added
- **Track 4 ML & scientific expansion:**
  - Vectorized `Float32`/`Float64` distances in `simd/distances`: `SIMD.dot_f32/f64`, `l2_squared_f32/f64`, `l2_f32/f64`, `cosine_similarity_f32/f64`, and `cosine_distance_f32/f64` (AVX-512F+FMA, AVX2+FMA, AVX2, SSE2, AArch64 NEON, Scalar).
  - Native IEEE-754 binary16 arithmetic in `simd/half_float`: `SIMD::FP16.add`, `sub`, `mul`, `div`, and `fma` using native AVX-512FP16 (`vaddph`/`vsubph`/`vmulph`/`vdivph`/`vfmadd213ph`) with AVX2+F16C, F16C-128, AArch64 NEON, and single-rounded Scalar fallbacks.
  - Vectorized `Float64` transcendentals in `simd/math`: `SIMD::Math.exp_f64`, `log_f64`, `sin_f64`, `cos_f64`, `sincos_f64`, `tanh_f64`, and `sigmoid_f64` (`<= 2–3 ULP`) across AVX-512, AVX2+FMA, AVX2, SSE2, AArch64 NEON, and Scalar.
  - Native BFloat16 arithmetic in `simd/half_float`: `SIMD::BF16.add`, `sub`, `mul`, `div`, and `fma` using AVX-512BF16 (`vcvtneps2bf16`) with exact FTZ+RNE+NaN-quieting AVX2, SSE2, AArch64 NEON, and Scalar fallbacks.
  - Vectorized ML activations in `simd/math`: zero-allocation `SIMD::Math.softmax_f32/f64`, `gelu_f32/f64`, `rmsnorm_f32/f64`, and `layernorm_f32/f64` (also available standalone via `require "simd/norm"`) across AVX-512, AVX2, SSE2, AArch64 NEON, and Scalar.
  - Pure-Crystal dense linear algebra (`require "simd/linalg"`): `SIMD::LinAlg.axpy_f32/f64`, 4-row-tiled `gemv_f32/f64`, and cache-blocked register-tiled `gemm_f32/f64` across AVX-512F+FMA, AVX2+FMA, AVX2, SSE2, AArch64 NEON, and Scalar.
  - Quantized INT8 inference (`require "simd/quant"`): `SIMD::Quant.dot_u8_i8`, `dot_i8_i8`, `quantize_sym_f32_to_i8`, `dequantize_sym_i8_to_f32`, and 4-row-tiled `gemv_u8_i8_i32` with live AVX-512 VNNI (`vpdpbusd`) and AVX-VNNI acceleration.
  - Macro compiler global type-path normalization: `compile_family`, `compile`, and `compile_float` now accept top-level `::`-qualified type paths (`::UInt8`, `::Bytes`, `::Slice(::Float32)`).
- **Granular domain entrypoints & `src/simd/core.cr`:** Extracted core types, CPU detection, and buffer validation into `src/simd/core.cr` so downstream shards can require individual domains (`simd/core`, `simd/utf8`, `simd/base64`, `simd/json`, `simd/clmul`, `simd/compress`, `simd/half_float`, `simd/math`, `simd/distances`, `simd/complex`, `simd/compiler`) without pulling in the entire library.
- **NEON bank-aware 32-register allocator:** Upgraded AArch64 NEON register allocation to utilize the full 32-register `v0`–`v31` bank with bank-aware live-range tracking and scratch management.
- **CI guardrails:** Added automated checks for `shard.yml` YAML validity, GFM Markdown link/anchor integrity across docs, `crystal docs --format=json` internal-API leak detection (0 leaks), `examples/*.cr` `--no-codegen` verification, and live execution of all Crystal code blocks in `README.md` and `docs/COOKBOOK.md`.
- **Documentation suite:** Added comprehensive `README.md`, `docs/OPS.md` compiler DSL reference, and `docs/COOKBOOK.md` end-to-end recipes.

### Changed
- **Track 4 architecture split:** Split Track 4 domains (FP16/BF16, transcendentals, bit/byte distances, and complex arithmetic) into dedicated per-architecture x86, ARM64, and scalar implementation modules for cleaner compilation and maintenance.

## [0.1.0] - 2026-12-02

First minor release of `crystal-simd-native`: pure Crystal inline-assembly SIMD kernels and a compile-time macro kernel compiler with zero C/FFI or runtime dependencies (Crystal >= 1.20.0).

### Added
- **Track 1 — Native AArch64 NEON float, DotProd, & I8MM:**
  - Native NEON `Float32` and `Float64` codegen in `SIMD::KernelCompiler` (`compile_float` / `compile_family`) including fused multiply-add, early-exit float matches, converting stores, and pairwise reductions.
  - AArch64 DotProd (`udot`/`sdot`) and I8MM (`usdot`) `dot_widen` tiers with runtime `SIMD::CPU.dotprod?` / `SIMD::CPU.i8mm?` dispatch and native ARM64 CI jobs (`ubuntu-24.04-arm`, `macos-15`).
- **Track 2 — 64-bit integer compiler, bit/shift/rotate ops, & `SIMD.compress`/`expand`:**
  - `Int64` and `UInt64` graph support in `SIMD::KernelCompiler` alongside per-lane variable shifts (`shl_var`, `shr_var`, `sar_var`), constant and variable rotates (`rotl_const`, `rotr_const`, `rotl_var`, `rotr_var`), and leading/trailing zero counts (`lzcnt`, `tzcnt`) with AVX-512CD and AVX-512VBMI2 tiers.
  - Ready-made `SIMD.compress` and `SIMD.expand` masked stream compaction/expansion across 8/16/32/64-bit integer and `Float32`/`Float64` slices (including Zen 4-safe register-destination AVX-512 compress/expand and BMI2/NEON paths).
- **Track 3 — Carry-less/GF(2), CRC32C, UTF-8, Base64, & JSON structural indexing:**
  - `SIMD.clmul64`, `SIMD.prefix_xor`, `SIMD.crc32c`, `SIMD.gf2p8affine`, and `SIMD.bit_reverse_bytes` with runtime-gated PCLMULQDQ/VPCLMULQDQ, GFNI, and ARM64 PMULL backends.
  - `SIMD::UTF8` (`valid?`, `SIMD.valid_utf8?`), `SIMD::Base64` (`encode`/`decode`, URL-safe variants, `encode_to_string`/`decode_to_bytes`), and `SIMD::JSON` (`index_structural`, `index_structural_copy`).
- **Track 4 — FP16/BF16, transcendentals, bit/byte distances, & complex arithmetic:**
  - `SIMD::FP16` and `SIMD::BF16` conversions (`to_f32`, `from_f32`) and fused `Float32`-accumulated `dot_f32` / `l2_squared_f32` reductions (F16C, AVX-512BF16, ARM64 `arm_fp16`/`arm_bf16`).
  - `SIMD::Math` `Float32` transcendentals (`exp_f32`, `log_f32`, `sin_f32`, `cos_f32`, `sincos_f32`, `tanh_f32`, `sigmoid_f32`), bit/byte distances (`hamming_bits`, `hamming_bytes`, `jaccard_bits`, `tanimoto_distance_bits`), and `SIMD::Complex` interleaved `Float32`/`Float64` multiplication, conjugate multiplication, and squared magnitude.
- **DSL ergonomics & expression sugar:**
  - Automatic `element_type` inference in `SIMD::KernelCompiler.compile_family` for homogeneous `Bytes`/`Slice(T)`/`T` parameter tuples and `u8 × i8` `dot_widen` graphs.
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
  - `# :nodoc:` isolation on internal backend modules (`SIMD::Scalar`, `SIMD::X86::*`, `SIMD::ARM::*`, `SIMD::FloatRoundEven`, `SIMD::HalfFloatDetail`), internal macros in `SIMD::Math`, internal helpers (`SIMD::UTF8.valid_scalar`, `validate_*`), usage docstrings on `compile`, `compile_float`, and `compile_family`, and `shard.yml` package description.
- **Adversarial hardening & verification suite:**
  - Five rounds of adversarial hardening covering inline-assembly register clobbers, CPU feature-mask dispatch, `PROT_NONE` guard-page boundaries (`tools/r44_r72_guard_pages.cr` and `tools/run_r44_r72_guards.mjs` with must-fault negative control), XMM/ZMM/opmask register-poisoning and canary-buffer spec utilities, and a seeded 80-graph macro differential fuzzer (`tools/fuzz_macro_graphs.cr`).

### Changed
- **Unified single-source desugarer & modularized compiler fragments:** Consolidated expression desugaring into `src/simd/kernel_compiler/15_desugar.crfrag` shared by `compile`, `compile_float`, and `compile_family`, and modularized compiler/family sources into ordered `.crfrag` fragments verified by `tools/kernel_compiler_fragments.mjs --check` (including macro-nesting balance verification).
- **Cross-platform & CI verification parity:** Upgraded `tools/verify_consumer.sh` for both `require "simd"` and `require "simd/compiler"` (integer + float FMA/`rsqrt_float`), redirected build outputs to temporary directories away from tracked `docs/evidence/`, hardened `tools/verify_checkpoint.mjs` for non-Git tarball checkouts, and verified Node 18 compatibility across tooling.

## [0.0.26] - R75–R78

### Added
- **Float early-exit reductions (R78):** `any_match`, `first_match`, and `all_match` in `Float32` and `Float64` macro graphs across Scalar, SSE2, AVX2, and AVX-512 (including `masked_tail: 1`).
- **`clamp` sugar and opt-in `fuse_fma: true` (R78):** `clamp(x, lo, hi)` expression sugar across integer and float graphs, native `mul_sub_float` / `neg_mul_add_float` FMA3 lowering, and opt-in `fuse_fma: true` contraction of `(a * b) ± c` and `c ± (a * b)`.
- **Multi-needle byte search and `String` overloads (R78):** `SIMD.find_any_of` across `Bytes`/`String` combinations (fast paths for 1–4 needles, exact SSSE3/AVX2 nibble-LUT for 5–8 unique needles, and verified nibble-LUT + 256-bit bitmap for 9–255 unique needles) plus zero-copy `String` overloads for `SIMD.first_mismatch` and `SIMD.equal_bytes?`.
- **DSL ergonomics (R75–R77):** Unified runtime scalar parameters and inline compile-time literals, `visibility: :private` / `private_kernels: true` isolation, `bit_and_not`, `neg_wrap`, `abs_wrap`, float `mask_xor`, and expression sugar (`&+`, `&-`, `&*`, `a & ~b`, comparisons, shifts, and post-store multi-output sugar).
- **Permanent R75–R78 verification coverage:** Expanded `tools/fuzz_macro_graphs.cr` from 61 to 72 graphs (`g62`–`g72`) and extended `tools/r44_r72_guard_pages.cr` with `PROT_NONE` head/tail boundary coverage for R75–R78 kernels and `SIMD.find_any_of`.

## [0.0.24] - Checkpoint 78 (through R73)

Development release with no C, FFI, or runtime dependencies (requires Crystal >= 1.20.0 for `@[TargetFeature]`).

### Ready-made Operations (`require "simd"`)
- **Byte search, counting, and comparison:** `find_byte`, `count_byte`, `first_non_ascii`, `find_any2`, `find_any3`, `first_mismatch`, `equal_bytes?`, `xor!`, and ASCII byte-class helpers.
- **Integer and float arithmetic:** wrapping `add`/`sub`/`bit_and`/`bit_or`/`bit_xor` across `Int8`–`UInt64`, saturating `add_saturating`/`sub_saturating` (`Int8`/`UInt8`/`Int16`/`UInt16`/`Int32`/`UInt32`), wrapping 16-bit `mul`, and `Float32`/`Float64` `add`/`sub`/`mul`/`div`, `sqrt`, IEEE sign-bit ops, and ordered extrema/clamps.
- **Predicates, shifts, and packed masks:** integer min/max, comparisons, uniform and variable shifts/rotations, fused byte-range selection (`select_byte_range`), and native bit-packed Boolean mask production, algebra, expansion, and selection.
- **Backends and runtime dispatch:** Scalar reference oracle, SSE2, SSSE3/SSE4.1, AVX2, and AArch64 NEON backends with runtime `SIMD::CPU` detection and explicit `backend:` selection (`Auto`, `Scalar`, `SSE2`, `AVX2`, `NEON`).

### Compile-time Kernel Compiler (`require "simd/compiler"`)
- **Macro graph compilers:** `SIMD::KernelCompiler.compile_family` (checked multi-tier dispatch with scalar fallback), `compile` (direct single-tier integer/routing kernel), and `compile_float` (direct single-tier float kernel).
- **Integer graphs (`UInt8`, `Int8`, `UInt16`, `Int16`, `UInt32`, `Int32`):** wrapping and saturating arithmetic, multiplies, averages, bitwise ops, shifts, `popcount`, `byte_swap`, 16- and 64-entry table lookups (`lookup64`), comparisons/masks, `choose`, clamps, mixed-width widening loads and truncating/saturating stores, multiple destination stores, interleaved `load_lane`/`store_lanes`, and reductions (`sum_wrap`, `sum_widen`, `dot_widen` including VNNI and `u8 × i8`, `min_reduce`, `max_reduce`, `first_match`, `count_match`, `any_match`, `all_match`).
- **Float graphs (`Float32`, `Float64`):** exact IEEE arithmetic (`add_float`, `sub_float`, `mul_float`, `div_float`, `sqrt_float`, `rsqrt_float`, `mul_add_float` FMA, `min_float`, `max_float`, `abs_float`, `neg_float`, `round_float`), comparisons/masks/`choose`, converting loads and stores (`store_sat`, `store_round`), and deterministic 128-byte pairwise `sum_float`, `dot_float`, and `count_match`.
- **Target tiers:** SSE2, SSE4.1, AVX2, AVX-512 (32 registers and masked tails), and AArch64 NEON integer codegen (cross-compiled), with compile-time fragment verification and full documentation through R73.
