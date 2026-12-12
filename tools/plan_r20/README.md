# Probes behind the elementwise plan's revision r20

Scratch only; this branch never lands. Round 16's findings (X16.1–X16.10),
round 11's reviewer re-checking r19. Crystal 1.22.1 (Homebrew, LLVM
23.1.4) on the M5 Pro; Rosetta runs use `mise`'s Crystal 1.22.2 (LLVM
15.0.7).

- `target_r20.cr` (X16.1): cross-compiled with `--emit llvm-ir` for
  `x86_64-pc-windows-msvc`, `x86_64-w64-windows-gnu`,
  `x86_64-unknown-linux-gnu` and `x86_64-unknown-linux-musl`. Both
  Windows triples set `win32`, both Linux triples `linux`; `gnu`, `msvc`
  and `musl` differ, and `Crystal::TARGET_TRIPLE`, read in a macro, gives
  each triple whole (`msvc_triple` is true for MSVC only). All four report
  LLVM 23.1.4.
- `trace_r20.cr` (X16.2, X16.4, X16.7): built `--release` natively and
  under Rosetta with the repository's `src` on `CRYSTAL_PATH`.
  - x86, `SIMD_DISABLE_FEATURES=avx2`: `clamp(Int32)` traces `scalar` at
    n = 0, 4, 64 and 1,024 (SSE4.1 stays; clamp has no SSE path for
    `Int32`). Unmasked: `scalar`, `scalar`, `avx2`, `avx2`.
  - `mul(UInt32)` at n = 1, 4, 8, 64 and 1,024: arm64 `scalar` at every
    length; x86 `scalar`, `sse41`, `avx2`, `avx2`, `avx2`.
  - n = 0: `add(UInt8)` traces `scalar` under `Auto`, `sse2` under
    explicit `SSE2` and `SSE41`, `avx2` under `AVX2`, `neon` under `NEON`.
    `not_equal_mask(UInt32)`: `Auto` emits `not_equal_mask:scalar`,
    `equal_mask:scalar`, `bit_not:scalar`; explicit `SSE2` and `SSE41`
    emit `scalar`, `sse2`, `sse2`; explicit `AVX2` and `NEON` one fused
    event.
  - Under the `avx2` mask the last call, explicit `AVX2`, raises
    `unsupported SIMD backend`, as it should; everything before it runs.
