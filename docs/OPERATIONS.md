# Compiler Operations Reference (`require "SIMD/compiler"`)

This reference covers the compile-time SIMD kernel DSL in `SIMD::Kernel::Compiler`. `require "SIMD/compiler"` defines the macros only on x86-64 and AArch64 targets. The scalar projection is part of those builds. For pipeline internals, ABI contracts, and register allocation, see [ARCHITECTURE.md](ARCHITECTURE.md).

## Table of Contents

1. [Compilation Entrypoints & Mental Model](#compilation-entrypoints--mental-model)
2. [Graph Structure, Parameter Roles & Hard Limits](#graph-structure-parameter-roles--hard-limits)
3. [Integer Operations Reference](#integer-operations-reference)
   - [Loads, Constants & Runtime Scalars](#loads-constants--runtime-scalars)
   - [Wrapping & Saturating Arithmetic](#wrapping--saturating-arithmetic)
   - [Multiplies & Widening](#multiplies--widening)
   - [Bitwise, Shifts, Rotates & Bit-Counts](#bitwise-shifts-rotates--bit-counts)
   - [Table Lookups & Byte Swaps](#table-lookups--byte-swaps)
   - [Comparisons & Mask Algebra](#comparisons--mask-algebra)
   - [Selection & Clamps](#selection--clamps)
   - [Interleaved Lanes (`load_lane` / `store_lanes`)](#interleaved-lanes-load_lane--store_lanes)
   - [Integer Stores & Terminal Reductions](#integer-stores--terminal-reductions)
4. [Float Operations Reference (`Float32` / `Float64`)](#float-operations-reference-float32--float64)
   - [Interleaved Float32 channels](#interleaved-float32-channels)
   - [Allowed Mixed Storage Types & Converting Loads](#allowed-mixed-storage-types--converting-loads)
   - [Arithmetic, FMA, Rounding & Math](#arithmetic-fma-rounding--math)
   - [Float Comparisons, Masks & Selection](#float-comparisons-masks--selection)
   - [Float Stores & Terminal Reductions](#float-stores--terminal-reductions)
   - [Deterministic 128-Byte Pairwise Summation (`sum_float` / `dot_float`)](#deterministic-128-byte-pairwise-summation-sum_float--dot_float)
5. [Expression Sugar & Auto-Fusion Reference](#expression-sugar--auto-fusion-reference)
   - [Integer Operator Sugar](#integer-operator-sugar)
   - [Float Operator Sugar & Opt-In FMA Contraction](#float-operator-sugar--opt-in-fma-contraction)
   - [Nesting Limits & Auto-Fusion Rules](#nesting-limits--auto-fusion-rules)
6. [Compiler Options Matrix](#compiler-options-matrix)
7. [Tier Selection & Dispatch Rules (`compile_family`)](#tier-selection--dispatch-rules-compile_family)
8. [Troubleshooting & Common Compile-Time Diagnostics](#troubleshooting--common-compile-time-diagnostics)

## Compilation Entrypoints & Mental Model

Most kernels need only `compile_family` and four naming rules: the first input slice is `input`, further input slices are `src_<name>`, output slices are `dst` or `dst_<name>`, and every other parameter is a scalar, used in the block as `:name`. Details are under [Parameter Naming & Roles](#parameter-naming--roles-params).

`SIMD::Kernel::Compiler` exposes three compile-time macros:

| Macro                                 | Purpose                                                                                                                                                                                                                                                                                  | Safety & Validation                                                                                                                                                                                | Typical Use                                                         |
| ------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------- |
| `SIMD::Kernel::Compiler.compile_family` | Generates all applicable ISA tier methods (`_scalar`, `_sse2`, `_sse41`, `_avx2`, `_avx512`, `_avx512_ext`, `_avx512_vnni`, `_avx2_vnni`, `_neon`, `_neon_bf16`, `_neon_dotprod`, `_neon_i8mm`) plus a public checked dispatcher `self.<name>(..., *, backend : SIMD::Backend = SIMD::Backend::Auto)`. | **Checked.** Validates lengths, writability (`read_only?`), partial overlap / disjoint destinations, inclusive `between` ranges (`lo <= hi`), and `SIMD::CPU.validate!(backend)` before any write. | Default entrypoint for production kernels.                          |
| `SIMD::Kernel::Compiler.compile`        | Generates a single unchecked integer kernel for one explicit `isa` (`:sse2`, `:sse41`, `:avx2`, `:avx512`, `:neon`). Automatically forwards `Float32`/`Float64` `element_type:` to `compile_float`.                                                                                      | **Unchecked.** Caller must uphold slice lengths, writability, aliasing, `lo <= hi` (when `range_lowering: :minmax`), and host CPU/OS ISA support.                                                  | Custom dispatchers, microbenchmarks, or explicit single-ISA builds. |
| `SIMD::Kernel::Compiler.compile_float`  | Generates a single unchecked `Float32` or `Float64` kernel for one explicit `isa`.                                                                                                                                                                                                       | **Unchecked.** Same caller responsibilities as `compile`.                                                                                                                                          | Direct single-ISA float kernels.                                    |

Direct compilation emits one method. For a native kernel, the compiler flattens expression sugar into a straight-line SSA graph, eliminates common subexpressions, analyzes liveness and allocates registers for an inline `asm` loop with a scalar or masked remainder. `scalar_only: true` runs the reference loop over the whole input. A family emits the scalar projection, target-specific helpers and a checked dispatcher. Some tier entries delegate to the scalar projection.

Direct methods are public by default. Family helpers are private by default. `private_kernels: false` lets you call them directly, **which skips every check the dispatcher makes**. Check lengths, destination writability, overlap, `between` bounds and all CPU/OS requirements for the selected kernel and its extensions before calling it.

### One Kernel for One Tier

`compile` and `compile_float` need `isa:`, one of `:sse2`, `:sse41`, `:avx2`, `:avx512` or `:neon`. The method exists only on that architecture, so guard the declaration:

```crystal
require "SIMD/compiler"

module Example::SingleTier
  {% if flag?(:aarch64) %}
    SIMD::Kernel::Compiler.compile :count_newlines, isa: :neon, params: {input: Bytes} do
      count_match(load(:input) == '\n')
    end
  {% elsif flag?(:x86_64) %}
    SIMD::Kernel::Compiler.compile :count_newlines, isa: :sse2, params: {input: Bytes} do
      count_match(load(:input) == '\n')
    end
  {% end %}
end

Example::SingleTier.count_newlines("a\nb\nc".to_slice) # => 2
```

SSE2 and NEON are baseline features. For any other `isa:`, test the matching `SIMD::CPU` predicate before the call.

## Graph Structure, Parameter Roles & Hard Limits

### Parameter Naming & Roles (`params:`)

- **Method names**: Must be a `SymbolLiteral` matching `/^[a-z][a-z0-9_]*$/`.
- **Reserved names**: `backend` (reserved in `compile_family`) and all Crystal keywords (`SIMD::Kernel::Compiler::RESERVED_PARAM_NAMES`) are rejected.
- **Primary input** — Every explicit `params:` declaration must include `input:` with type `Bytes` or `Slice(T)`.
- **Additional slice inputs**: `:src_<name>` (matching `/^src_[a-z][a-z0-9_]*$/`), plus the legacy `:yes` / `:no` pair on integer graphs. Declare both when using either.
- **Destinations**: `:dst` (required iff the graph has a store), plus `:dst_<name>` (matching `/^dst_[a-z][a-z0-9_]*$/`) for multi-destination integer graphs. Float graphs and `store_packed` graphs support `:dst` only.
- **Runtime scalars / bounds**: Any other declared lower-case identifier matching `element_type`. Referenced as `:param_name` inside the graph and broadcast once before the loop.

### Compile-Time Limits

| Limit                               | Integer Graphs (`compile`)                                                                                                                             | Float Graphs (`compile_float`)                                    |
| ----------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------- |
| Max normalized IR operations        | `128`                                                                                                                                                  | `64`                                                              |
| Max expression nesting depth        | `8` (`128` desugar worklist steps)                                                                                                                     | `8` (`128` desugar worklist steps)                                |
| Max terminal reductions             | `1` (must be the final statement)                                                                                                                      | `1` (mutually exclusive with store)                               |
| Stores per graph                    | `1` per declared `:dst` / `:dst_<name>` (`store_packed` must be the sole store); after the first store, only stores and one final reduction may follow | At most `1` (`:dst` only), mutually exclusive with reductions     |
| Vector register budget              | `16` (`:sse2`/`:sse41`/`:avx2`), `32` (`:avx512`, `:neon`)                                                                                             | `16` (`:sse2`/`:sse41`/`:avx2`), `32` (`:avx512`, `:neon`)        |
| Hoisted scalars + literals + bounds | `10` (16-reg ISAs) / `24` (`:avx512`, `:neon`), max `4` independent `between` bounds                                                                   | `12` on x86-64 or `20` on NEON, including internal constants |
| Distinct lookup tables              | Usually `5` `lookup16`/`lookup16_high` tables (see below). Up to `(nregs - 8) // 4` `lookup64` tables without `vbmi: true` (`2` in 16 regs, `6` in 32 regs)              | N/A                                                               |
| GPR asm operand limit | `15` on x86-64 (`14` on Darwin), `26` on AArch64 | `12` source slices on x86-64 or `20` on NEON, counting all scalar parameters together as one. Then the same operand limit as integer graphs |

The legacy shuffle check counts up to six distinct 16-byte constants. `lookup16` and `lookup16_high` share a nibble mask of sixteen `15` bytes, leaving room for five ordinary tables. A sixth table identical to that mask can pass this check because it reuses the same constant. The graph must still fit the available registers and operands.

## Integer Operations Reference

Supported `element_type` values: `UInt8`, `Int8`, `UInt16`, `Int16`, `UInt32`, `Int32`, `UInt64`, `Int64`.
(`Bytes` and `Slice(UInt8)` both map to `UInt8`.)

### Loads, Constants & Runtime Scalars

| Operation      | Signature & Arity                      | Supported `element_type`s                            | ISA Requirements | Semantics & Edge Cases                                                                                                                                                                                                                                                                                                                                                                      |
| -------------- | -------------------------------------- | ---------------------------------------------------- | ---------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `load`         | `load(:source)` (1)                    | All (`UInt8`–`Int64`)                                | All              | Loads contiguous lanes from `:input`, `:src_<name>`, `:yes`, or `:no`. In 16- or 32-bit graphs, narrower integer slices (`Bytes`/`Slice(UInt8)`/`Slice(Int8)`, plus `Slice(UInt16)`/`Slice(Int16)` for 32-bit) are automatically zero- or sign-extended according to the slice's own signedness. In `UInt8` graphs, a `Slice(Int8)` source is permitted only as one operand of `dot_widen`. |
| Runtime scalar | `:param` (operand)                     | All (`UInt8`–`Int64`)                                | All              | Any declared non-slice parameter matching `element_type`. Packed into a shared stack array (`_simd_ppar`) and broadcast once in the prologue. Requires explicit `params:`.                                                                                                                                                                                                                  |
| Inline literal | `42`, `0x20_u8`, `-1`, `'0'` (operand) | Integer literals: all; `Char` literals: `UInt8` only | All              | Checked against `[min, max]` of `element_type`. `Char` literals must be ASCII (`ord <= 127`). Float literals are rejected in integer graphs.                                                                                                                                                                                                                                                |

### Wrapping & Saturating Arithmetic

| Operation   | Signature & Arity     | Sugar    | Supported `element_type`s          | ISA Requirements                                  | Semantics & Edge Cases                                                              |
| ----------- | --------------------- | -------- | ---------------------------------- | ------------------------------------------------- | ----------------------------------------------------------------------------------- |
| `add_wrap`  | `add_wrap(a, b)` (2)  | `a &+ b` | All (`UInt8`–`Int64`)              | All                                               | Two's-complement modular addition. Commutative for CSE.                             |
| `sub_wrap`  | `sub_wrap(a, b)` (2)  | `a &- b` | All (`UInt8`–`Int64`)              | All                                               | Two's-complement modular subtraction.                                               |
| `add_sat`   | `add_sat(a, b)` (2)   | —        | `UInt8`, `Int8`, `UInt16`, `Int16` | All                                               | Saturating addition (clamps to type min/max). Rejected for 32- and 64-bit lanes.    |
| `sub_sat`   | `sub_sat(a, b)` (2)   | —        | `UInt8`, `Int8`, `UInt16`, `Int16` | All                                               | Saturating subtraction (clamps to type min/max). Rejected for 32- and 64-bit lanes. |
| `avg_round` | `avg_round(a, b)` (2) | —        | `UInt8`, `UInt16`                  | All                                               | Unsigned rounding average `(a + b + 1) >> 1` (`pavgb`/`pavgw`/`urhadd`).            |
| `neg_wrap`  | `neg_wrap(a)` (1)     | `&-a`    | All (`UInt8`–`Int64`)              | All                                               | Two's-complement modular negation (`0 &- a`); signed `MIN` wraps to `MIN`.          |
| `abs_wrap`  | `abs_wrap(a)` (1)     | —        | `Int8`, `Int16`, `Int32`, `Int64`  | All (`:sse41` accelerates `< 64`-bit via `pabs*`) | Signed wrapping absolute value; `MIN` stays `MIN`. Rejected for unsigned types.     |

### Multiplies & Widening

| Operation  | Signature & Arity    | Sugar    | Supported `element_type`s | ISA Requirements                                                             | Semantics & Edge Cases                                                                                 |
| ---------- | -------------------- | -------- | ------------------------- | ---------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------ |
| `mul_wrap` | `mul_wrap(a, b)` (2) | `a &* b` | All (`UInt8`–`Int64`)     | All (`:sse41` uses `pmulld` for 32-bit; `:avx512` uses `vpmullq` for 64-bit) | Low half of modular product. 8-bit and non-AVX-512 64-bit forms require 2 scratch registers on x86-64. |
| `mul_high` | `mul_high(a, b)` (2) | —        | `UInt16`, `Int16`         | All                                                                          | High 16 bits of 16×16→32 product (`pmulhuw`/`pmulhw`, or widening multiply + shift on NEON).           |

### Bitwise, Shifts, Rotates & Bit-Counts

Write immediate shift and rotate counts as unsuffixed decimal literals in `0..255`. The same literal syntax applies to the lane arguments of `load_lane`.

| Operation                   | Signature & Arity                                 | Sugar                 | Supported `element_type`s                               | ISA Requirements                                                                                                               | Semantics & Edge Cases                                                                                          |
| --------------------------- | ------------------------------------------------- | --------------------- | ------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------- |
| `bit_and`                   | `bit_and(a, b)` (2)                               | `a & b`               | All (`UInt8`–`Int64`)                                   | All                                                                                                                            | Lane-wise bitwise AND on vectors.                                                                               |
| `bit_or`                    | `bit_or(a, b)` (2)                                | `a \| b`              | All (`UInt8`–`Int64`)                                   | All                                                                                                                            | Lane-wise bitwise OR on vectors.                                                                                |
| `bit_xor`                   | `bit_xor(a, b)` (2)                               | `a ^ b`               | All (`UInt8`–`Int64`)                                   | All                                                                                                                            | Lane-wise bitwise XOR on vectors.                                                                               |
| `bit_not`                   | `bit_not(a)` (1)                                  | `~a`                  | All (`UInt8`–`Int64`)                                   | All                                                                                                                            | Lane-wise bitwise NOT on vectors.                                                                               |
| `bit_and_not`               | `bit_and_not(a, b)` (2)                           | `a & ~b`, `~b & a`    | All (`UInt8`–`Int64`)                                   | All                                                                                                                            | Computes `a & ~b`. Operand order is normalized internally from x86 `pandn(b, a)` (`~b & a`).                    |
| `shl_const`                 | `shl_const(v, imm)` (2)                           | `v << imm`            | `UInt16`, `Int16`, `UInt32`, `Int32`, `UInt64`, `Int64` | All                                                                                                                            | Logical left shift by compile-time integer literal `0..255` (shifts `>= width` yield `0`). Rejected for 8-bit.  |
| `shr_const`                 | `shr_const(v, imm)` (2)                           | `v >> imm` (unsigned) | `UInt16`, `UInt32`, `UInt64`                            | All                                                                                                                            | Logical right shift by compile-time integer literal `0..255`. Rejected for 8-bit or signed types.               |
| `sar_const`                 | `sar_const(v, imm)` (2)                           | `v >> imm` (signed)   | `Int16`, `Int32`, `Int64`                               | All                                                                                                                            | Arithmetic (sign-extending) right shift by compile-time literal `0..255`. Rejected for 8-bit or unsigned types. |
| `shl_var`                   | `shl_var(v, counts)` (2)                          | —                     | `UInt16`, `Int16`, `UInt32`, `Int32`, `UInt64`, `Int64` | `:avx2`, `:avx512`, `:neon` (rejected on `:sse2`/`:sse41`)                                                                     | Per-lane variable logical left shift; counts `>= lane_bits` produce `0`.                                        |
| `shr_var`                   | `shr_var(v, counts)` (2)                          | —                     | `UInt16`, `UInt32`, `UInt64`                            | `:avx2`, `:avx512`, `:neon`                                                                                                    | Per-lane variable logical right shift. Rejected for 8-bit or signed types.                                      |
| `sar_var`                   | `sar_var(v, counts)` (2)                          | —                     | `Int16`, `Int32`, `Int64`                               | `:avx2`, `:avx512`, `:neon`                                                                                                    | Per-lane variable arithmetic right shift. Rejected for 8-bit or unsigned types.                                 |
| `rotl_const` / `rotr_const` | `rotl_const(v, imm)` / `rotr_const(v, imm)` (2)   | —                     | `UInt16`, `Int16`, `UInt32`, `Int32`, `UInt64`, `Int64` | All (`vbmi2: true` on `:avx512` accelerates 16-bit)                                                                            | Constant bit rotation by literal `0..255` (taken modulo lane bit-width). Rejected for 8-bit.                    |
| `rotl_var` / `rotr_var`     | `rotl_var(v, counts)` / `rotr_var(v, counts)` (2) | —                     | `UInt16`, `Int16`, `UInt32`, `Int32`, `UInt64`, `Int64` | `:avx2`, `:avx512`, `:neon` (`vbmi2: true` accelerates 16-bit on `:avx512`)                                                    | Per-lane variable bit rotation (count taken modulo lane bit-width). Rejected on `:sse2`/`:sse41`.               |
| `popcount`                  | `popcount(a)` (1)                                 | —                     | All (`UInt8`–`Int64`)                                   | All (`vpopcnt: true` on `:avx512` uses BITALG/VPOPCNTDQ; `:neon` uses `cnt`; `:sse41`/`:avx2` use `pshufb`; `:sse2` uses SWAR) | Per-lane population count of set bits.                                                                          |
| `lzcnt`                     | `lzcnt(a)` (1)                                    | —                     | All (`UInt8`–`Int64`)                                   | All (`cd: true` on `:avx512` uses `vplzcntd`/`vplzcntq` for 32/64-bit; `vpopcnt: true` accelerates 8/16-bit)                   | Per-lane leading zero count (`lane_bits` for `0`).                                                              |
| `tzcnt`                     | `tzcnt(a)` (1)                                    | —                     | All (`UInt8`–`Int64`)                                   | All (`vpopcnt: true` on `:avx512` accelerates via BITALG/VPOPCNTDQ)                                                            | Per-lane trailing zero count (`lane_bits` for `0`).                                                             |

### Table Lookups & Byte Swaps

Use literal arrays for all three lookup operations. Each entry must be a byte value written in decimal or hexadecimal, optionally suffixed with `_u8`.

| Operation       | Signature & Arity                   | Supported `element_type`s                               | ISA Requirements                                                                       | Semantics & Edge Cases                                                                                                                                        |
| --------------- | ----------------------------------- | ------------------------------------------------------- | -------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `byte_swap`     | `byte_swap(a)` (1)                  | `UInt16`, `Int16`, `UInt32`, `Int32`, `UInt64`, `Int64` | All (`:sse41`+ uses `pshufb`)                                                          | Reverses byte order within each lane (endianness swap). Rejected for 8-bit.                                                                                   |
| `lookup16`      | `lookup16(idx, [b0..b15])` (2)      | `UInt8`                                                 | `:sse41`, `:avx2`, `:avx512`, `:neon` (rejected on `:sse2`)                            | 16-entry byte LUT indexed by low nibble `idx & 0x0F`. Table must be a literal `Array` of 16 integers `0..255`.                                                |
| `lookup16_high` | `lookup16_high(idx, [b0..b15])` (2) | `UInt8`                                                 | `:sse41`, `:avx2`, `:avx512`, `:neon` (rejected on `:sse2`)                            | 16-entry byte LUT indexed by high nibble `(idx >> 4) & 0x0F`.                                                                                                 |
| `lookup64`      | `lookup64(idx, [b0..b63])` (2)      | `UInt8`                                                 | `:sse41`, `:avx2`, `:avx512`, `:neon` (`vbmi: true` on `:avx512` uses single `vpermb`) | 64-entry byte LUT indexed by `idx & 63`. Holds 4 registers per table without `vbmi: true` (1 with `vbmi: true`; 4 consecutive NEON bank registers for `tbl`). |

### Comparisons & Mask Algebra

Comparisons produce `:mask` values (canonical all-ones / all-zeros lanes; lowered to opmasks `k1` on `:avx512`). Mixing `:vector` and `:mask` operands in bitwise operators is a compile-time error.

| Operation                             | Signature & Arity                   | Sugar                                  | Supported `element_type`s             | Semantics & Edge Cases                                                                                                                                                                                                                                                                                                    |
| ------------------------------------- | ----------------------------------- | -------------------------------------- | ------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `between`                             | `between(v, :lo, :hi)` (3)          | —                                      | All (`UInt8`–`Int64`)                 | Inclusive range predicate `lo <= v <= hi` using declared scalar bound symbols. `compile_family` checks `lo <= hi`. For direct `:minmax` calls, the caller must enforce this condition. See the options matrix for type restrictions. |
| `cmp_eq` / `cmp_ne`                   | `cmp_eq(a, b)` / `cmp_ne(a, b)` (2) | `a == b` / `a != b`                    | All (`UInt8`–`Int64`)                 | Lane-wise equality / inequality (`:sse41` accelerates 64-bit `pcmpeqq`).                                                                                                                                                                                                                                                  |
| `cmp_lt_unsigned` / `cmp_le_unsigned` | `cmp_*_unsigned(a, b)` (2)          | `a < b` / `a <= b` (unsigned)          | `UInt8`, `UInt16`, `UInt32`, `UInt64` | Unsigned less-than / less-or-equal. Rejected for signed `element_type`s.                                                                                                                                                                                                                                                  |
| `cmp_gt_unsigned` / `cmp_ge_unsigned` | `cmp_*_unsigned(a, b)` (2)          | `a > b` / `a >= b` (unsigned)          | `UInt8`, `UInt16`, `UInt32`, `UInt64` | Unsigned greater-than / greater-or-equal. Rejected for signed `element_type`s.                                                                                                                                                                                                                                            |
| `cmp_lt_signed` / `cmp_le_signed`     | `cmp_*_signed(a, b)` (2)            | `a < b` / `a <= b` (signed)            | `Int8`, `Int16`, `Int32`, `Int64`     | Signed less-than / less-or-equal. Rejected for unsigned `element_type`s.                                                                                                                                                                                                                                                  |
| `cmp_gt_signed` / `cmp_ge_signed`     | `cmp_*_signed(a, b)` (2)            | `a > b` / `a >= b` (signed)            | `Int8`, `Int16`, `Int32`, `Int64`     | Signed greater-than / greater-or-equal. Rejected for unsigned `element_type`s.                                                                                                                                                                                                                                            |
| `mask_and` / `mask_or` / `mask_xor`   | `mask_*(m, n)` (2)                  | `m & n`, `m \| n`, `m ^ n`             | All                                   | Lane-wise mask logic.                                                                                                                                                                                                                                                                                                     |
| `mask_not`                            | `mask_not(m)` (1)                   | `!m`, `~m`                             | All                                   | Lane-wise mask inversion.                                                                                                                                                                                                                                                                                                 |
| `mask_and_not`                        | `mask_and_not(m, n)` (2)            | `m & !n`, `!n & m`, `m & ~n`, `~n & m` | All                                   | Computes `m && !n`.                                                                                                                                                                                                                                                                                                       |

### Selection & Clamps

| Operation     | Signature & Arity            | Sugar              | Supported `element_type`s | ISA Requirements                                                                                   | Semantics & Edge Cases                                                                                                                                                                    |
| ------------- | ---------------------------- | ------------------ | ------------------------- | -------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `min_value`   | `min_value(a, b)` (2)        | —                  | All (`UInt8`–`Int64`)     | All (`:sse41` adds `pminsb`/`pminuw`/`pminsd`/`pminud`; `:avx512` adds 64-bit `vpminsq`/`vpminuq`) | Lane-wise minimum according to signedness of `element_type`.                                                                                                                              |
| `max_value`   | `max_value(a, b)` (2)        | —                  | All (`UInt8`–`Int64`)     | All (`:sse41` adds `pmaxsb`/`pmaxuw`/`pmaxsd`/`pmaxud`; `:avx512` adds 64-bit `vpmaxsq`/`vpmaxuq`) | Lane-wise maximum according to signedness of `element_type`.                                                                                                                              |
| `clamp_value` | `clamp_value(x, lo, hi)` (3) | `clamp(x, lo, hi)` | All (`UInt8`–`Int64`)     | All                                                                                                | Computes `min_value(max_value(x, lo), hi)` without pre-validating `lo <= hi`.                                                                                                             |
| `choose`      | `choose(mask, yes, no)` (3)  | —                  | All (`UInt8`–`Int64`)     | All                                                                                                | Lane-wise blend (`yes` where `mask` is true, else `no`). `yes`/`no` may be vectors, runtime scalar symbols, inline literals, or slice source symbols (`:input`, `:yes`, `:no`, `:src_*`). |

### Interleaved Lanes (`load_lane` / `store_lanes`)

| Operation     | Signature & Arity                             | Supported `element_type`s                                                   | ISA Requirements                                                                         | Semantics & Edge Cases                                                                                                                                                                                                                                                                                                                                             |
| ------------- | --------------------------------------------- | --------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `load_lane`   | `load_lane(:source, lane, lanes)` (3)         | All (`UInt8`–`Int64`)                                                       | `:sse41`, `:avx2`, `:avx512`, `:neon` (rejected on `:sse2`)                              | Deinterleaves plane `lane` (`0 <= lane < lanes`) from a `lanes` ∈ `{2, 3, 4}` interleaved source of length `lanes * n`. Use `:input` or `:src_<name>`. The source must match `element_type`, cannot be mixed with plain `load` on the same role, cannot be combined with `store_packed`, and must use one consistent `lanes` count per source. Uses `ld2`/`ld3`/`ld4` on NEON and `pshufb` on x86-64. |
| `store_lanes` | `store_lanes(:dst, p0, p1[, p2[, p3]])` (3–5) | `UInt8`, `Int8`, `UInt16`, `Int16`, `UInt32`, `Int32` (rejected for 64-bit) | 2 & 4 planes: all; 3 planes: `:sse41`, `:avx2`, `:avx512`, `:neon` (rejected on `:sse2`) | Interleaves `k` ∈ `{2, 3, 4}` planes into a destination of length `k * n` matching `element_type`. Uses `st2`/`st3`/`st4` on NEON; 2/4 planes use unpacks on x86-64, 3 planes use `pshufb`. Exact in-place aliasing is allowed only with an interleaved source of the same `k`.                                                                                    |

On x86-64, `compile_family` supports `store_lanes` with unsigned, signed and mixed-sign byte `dot_widen` under the default options. If at least one store interleaves planes and none interleaves three, the widest generated helper is `_avx2`. Explicit `AVX512` uses it as well. The [tier table](#1-baseline-size-policy-simdcpuresolve) lists the omitted variants. Direct `compile` kernels and AArch64 families keep their existing options.

### Integer Stores & Terminal Reductions

An integer graph may end with one reduction after its stores. The method returns the reduction result when present and `Nil` otherwise.

Without a store, `first_match`, `any_match` and `all_match` stop at the element that decides the answer. A vector kernel reads the rest of that block. With a store the graph reads the whole input, because it has to write the whole output.

| Operation                   | Signature & Arity                     | Return / Destination Type                                | Supported `element_type`s                                                   | ISA Requirements                                                                                                                          | Semantics & Edge Cases                                                                                                                                                      |
| --------------------------- | ------------------------------------- | -------------------------------------------------------- | --------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `store`                     | `store(:dst, v)` (2)                  | `Nil` (same-width slice `:dst` or `:dst_<name>`)         | All (`UInt8`–`Int64`)                                                       | All                                                                                                                                       | Full-width store. Multiple destinations (`:dst`, `:dst_<name>`) are allowed (each stored once, disjoint at runtime).                                                        |
| `store_packed`              | `store_packed(:dst, mask)` (2)        | `Nil` (`dst : Bytes` / `Slice(UInt8)`)                   | `UInt8`, `Int8`, `UInt16` (rejected for `Int16`, 32-bit, 64-bit)            | All (x86-64 or AArch64)                                                                                                                   | Writes canonical LSB-first bitmask (`ceil(n / 8)` bytes, zero high padding). Must be the graph's only store; `:dst` cannot alias any source; incompatible with `load_lane`. |
| `store_trunc`               | `store_trunc(:dst, v)` (2)            | `Nil` (narrower integer slice)                           | `UInt16`, `Int16`, `UInt32`, `Int32`                                        | All                                                                                                                                       | Truncating narrowing store (keeps low bits). Destination must be narrower than `element_type`.                                                                              |
| `store_sat`                 | `store_sat(:dst, v)` (2)              | `Nil` (narrower integer slice)                           | `UInt16`, `Int16`, `UInt32`, `Int32`                                        | All, except `UInt32 -> *` and `Int32 -> UInt16` require `:sse41`, `:avx2`, `:avx512`, or `:neon` (rejected on `:sse2`)                    | Saturating narrowing store. If multiple `store_sat` destinations appear in one graph, they must saturate to the same destination type (or use `store_trunc` for the other). |
| `first_match`               | `first_match(mask)` (1)               | `Int32?`                                                 | All (`UInt8`–`Int64`)                                                       | All                                                                                                                                       | 0-based index of first true lane, or `nil`. Stops there when the graph has no store.                                                                                                                      |
| `count_match`               | `count_match(mask)` (1)               | `Int32`                                                  | All (`UInt8`–`Int64`)                                                       | All (`:avx512` requires `CPU.popcnt?`)                                                                                               | Total count of true lanes.                                                                                                                                                  |
| `any_match`                 | `any_match(mask)` (1)                 | `Bool`                                                   | All (`UInt8`–`Int64`)                                                       | All                                                                                                                                       | `true` if any lane is true (`false` on empty input). Stops there when the graph has no store.                                                                                                             |
| `all_match`                 | `all_match(mask)` (1)                 | `Bool`                                                   | All (`UInt8`–`Int64`)                                                       | All                                                                                                                                       | `true` if every lane is true (`true` on empty input). Stops at the first false lane when the graph has no store.                                                                                                            |
| `sum_wrap`                  | `sum_wrap(v)` (1)                     | `element_type`                                           | All (`UInt8`–`Int64`)                                                       | All                                                                                                                                       | Wrapping modular sum across all lanes (`0` on empty input).                                                                                                                 |
| `sum_widen`                 | `sum_widen(v)` (1)                    | `UInt64` (unsigned) / `Int64` (signed)                   | `UInt8`, `Int8`, `UInt16`, `Int16`, `UInt32`, `Int32` (rejected for 64-bit) | All                                                                                                                                       | Exact widened sum with no narrow-accumulator overflow.                                                                                                                      |
| `dot_widen`                 | `dot_widen(a, b)` (2)                 | `UInt64` (unsigned) / `Int64` (signed or `UInt8 × Int8`) | `UInt8`, `Int8`, `UInt16`, `Int16`, `UInt32`, `Int32` (rejected for 64-bit) | All (`vnni: true` on `:avx2`/`:avx512` for 8-bit; `dotprod: true` for homogeneous 8-bit NEON; `i8mm: true` for mixed `UInt8 × Int8` NEON) | Exact widened products accumulate modulo 2⁶⁴. The sum is exact when it fits the result type. For `UInt8 × Int8`, use a `Slice(Int8)` source alongside the unsigned `:input`.                                                      |
| `min_reduce` / `max_reduce` | `min_reduce(v)` / `max_reduce(v)` (1) | `element_type?`                                          | All (`UInt8`–`Int64`)                                                       | All                                                                                                                                       | Horizontal minimum / maximum (`nil` for empty input).                                                                                                                       |

## Float Operations Reference (`Float32` / `Float64`)

Float graphs require an explicit `params:` named-tuple literal (with `input:`) and end with **exactly one output** (either one store to `:dst` or one terminal reduction) as the final statement.

For the same graph in the default floating-point environment, non-NaN results agree bit for bit across backends, including signed zeros. In general, compare NaNs by classification. Arithmetic such as `mul_add_float` can produce different NaN signs and payloads. Operations with explicit bit rules, including `abs_float` and `neg_float`, retain those guarantees.

### Interleaved Float32 channels

Use `load_lane(:input, c, k)` or `load_lane(:src_name, c, k)` to read
channel `c` of each group of `k` floats. At logical index `i` this reads
`source[i * k + c]`. Use unsuffixed decimal literals with `k` in 2–4 and
`0 <= c < k`. All reads of that source must use the same channel count.
Plain and implicit reads of other sources are allowed. Every buffer in
the graph must be a `Slice(Float32)`. Scalar parameters remain available.

`store_lanes(:dst, p0, p1[, p2[, p3]])` interleaves two to four plane
values in argument order. It counts as one output. A pure rearrangement
preserves every bit, including signed zeros and NaN payloads.

```crystal
require "SIMD/compiler"

module RGB
  SIMD::Kernel::Compiler.compile_family :reverse_channels,
    params: {dst: Slice(Float32), input: Slice(Float32)} do
    r = load_lane(:input, 0, 3)
    g = load_lane(:input, 1, 3)
    b = load_lane(:input, 2, 3)
    store_lanes(:dst, b, g, r)
  end
end

pixels = Slice(Float32).new(99) { |i| i.to_f32 }
RGB.reverse_channels(pixels, pixels)
raise "wrong pixel" unless pixels[96] == 98 && pixels[98] == 96
```

The checked family validates complete groups before writing. Each buffer
holds `n` groups, with one element per group for a plain slice. The example
traces `n == 33`. In-place operation requires the same view and channel
count. Partial overlaps and read-only destinations raise `ArgumentError`.
Direct kernels leave these checks to the caller.

Direct lane reads and three-plane stores use `:sse41`, `:avx2`, `:avx512`
or `:neon`. Two- and four-plane stores alone can also use `:sse2`.
Other operations retain their ISA requirements, including FMA. Scalar
projections support every layout. All tiers finish incomplete 32-group
blocks with the scalar loop, even with a numeric `masked_tail:` option.

### Allowed Mixed Storage Types & Converting Loads

- **`Float32` graphs**: `Slice(Float32)`, `Slice(Int32)`, `Slice(Int16)`, `Slice(UInt16)`, `Slice(UInt8)` / `Bytes`.
- **`Float64` graphs**: `Slice(Float64)`, `Slice(Float32)`, `Slice(Int32)`.

`load(:source)` converts any allowed narrower/integer slice into `Float32` or `Float64` lanes on the fly. Scalar parameters (`:alpha`) and numeric literals (`2.5`, `-0.0_f32`) are broadcast once before the loop (negative zero `-0.0` is preserved distinctly from `+0.0`).

In a Float32 graph, `load_fp16(:input)` and `load_bf16(:input)` decode
`Slice(UInt16)` storage. Either operation accepts a declared `:src_*` slice
as well. Give each source role one interpretation. Different roles may
read the same buffer. Family calls require `element_type: Float32` and
check lengths in elements. A Float32 destination must be disjoint from
each UInt16 source.

| Loading the word `0x3c00` | Float32 result | Conversion |
| --- | ---: | --- |
| `load(:input)` | 15360 | Numeric UInt16 value |
| `load_fp16(:input)` | 1 | IEEE binary16, preserving subnormals and quieting signaling NaNs |
| `load_bf16(:input)` | 0.0078125 | Copy the word into the upper 16 bits, preserving all NaN and subnormal bits |

The corresponding [stores](#float-stores--terminal-reductions) take a
Float32 result and write one UInt16 word per lane. Arithmetic between
loads and stores always runs in Float32. Use the default floating-point
environment with gradual underflow and nearest-even rounding.

Direct kernels with `load_fp16` or `store_fp16` use NEON, AVX2 with F16C,
or AVX-512. For direct SSE2 and SSE4.1 kernels, use `scalar_only: true`
for these operations. `load_bf16` and `store_bf16` need only the baseline
features of each tier. A direct NEON kernel that ends in `store_bf16`
can request `bf16: true` in `compile` or `compile_float`. Check
`SIMD::CPU.arm_bf16?` before calling that kernel. A checked family
selects the extension automatically.

A checked family can combine both directions. Declare the calculation
type explicitly, even when every slice stores UInt16. The destination can
be exactly the same view as a UInt16 source. Partial overlap is rejected.
Length and trace counts are logical elements, independent of byte width.

```crystal
require "SIMD/compiler"

module Tone
  SIMD::Kernel::Compiler.compile_family :adjust,
    params: {dst: Slice(UInt16), input: Slice(UInt16), scale: Float32, bias: Float32},
    element_type: Float32 do
    x = load_fp16(:input)
    store_fp16(:dst, clamp(x * :scale + :bias, -2.0_f32, 2.0_f32))
  end
end

words = Slice(UInt16).new(33, 0x3c00_u16)
Tone.adjust(words, words, 1.25_f32, 0.25_f32)
raise "unexpected result" unless words.all? { |h| h == 0x3e00_u16 }
```

`fuse_fma: true` contracts the multiply and add in Float32. Narrowing to
FP16 or BF16 is still a separate rounding step. For example, with FP16
inputs `0x3c01 × 0x3e00 + 0x8001`, Float32 FMA followed by FP16 storage
gives `0x3e02`. Direct half-precision FMA gives `0x3e01`.

The [half-storage benchmark](../tools/benchmark-half-storage.cr) compares this
graph shape with conversion, an in-place Float32 graph and narrowing.
It measures both reused and freshly allocated scratch. The graph reads
and writes four logical bytes per element in total. The staged version
moves twenty before any scratch initialization.

### Arithmetic, FMA, Rounding & Math

| Operation                                    | Signature & Arity                         | Sugar                                                | ISA Requirements                                                                 | Semantics & Edge Cases                                                                                                                                                |
| -------------------------------------------- | ----------------------------------------- | ---------------------------------------------------- | -------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `load`                                       | `load(:source)` (1)                       | —                                                    | All                                                                              | Loads `:input` or `:src_<name>` and converts to `Float32`/`Float64`.                                                                                                  |
| `add_float` / `sub_float`                    | `add_float(a, b)` / `sub_float(a, b)` (2) | `a + b` / `a - b`                                    | All                                                                              | Exact IEEE-754 addition / subtraction.                                                                                                                                |
| `mul_float` / `div_float`                    | `mul_float(a, b)` / `div_float(a, b)` (2) | `a * b` / `a / b`                                    | All (`div_float` caps x86-64 families at AVX2)                    | Exact IEEE-754 multiplication / division (never approximate reciprocal).                                                                                              |
| `mul_add_float`                              | `mul_add_float(a, b, c)` (3)              | `(a * b) + c`, `c + (a * b)` (when `fuse_fma: true`) | `:avx2` and `:avx512` (both require `CPU.fma?`), `:neon` (rejected on `:sse2`/`:sse41`) | Single-rounding FMA `a * b + c` (`vfmadd*` / `fmla` / scalar `::Math.fma`).                                                                                           |
| `mul_sub_float`                              | `mul_sub_float(a, b, c)` (3)              | `(a * b) - c` (when `fuse_fma: true`)                | `:avx2` and `:avx512` (both require `CPU.fma?`), `:neon` (rejected on `:sse2`/`:sse41`)          | Single-rounding `a * b - c` (`vfmsub*` / `::Math.fma(a, b, -c)`).                                                                                                     |
| `neg_mul_add_float`                          | `neg_mul_add_float(a, b, c)` (3)          | `c - (a * b)` (when `fuse_fma: true`)                | `:avx2` and `:avx512` (both require `CPU.fma?`), `:neon` (rejected on `:sse2`/`:sse41`)          | Single-rounding `-(a * b) + c` (`vfnmadd*` / `fmls` / `::Math.fma(-a, b, c)`).                                                                                        |
| `min_float` / `max_float`                    | `min_float(a, b)` / `max_float(a, b)` (2) | `clamp(x, lo, hi)`                                   | All                                                                              | **Non-commutative** x86 `minps`/`maxps` semantics (`a < b ? a : b` / `a > b ? a : b`): if either operand is `NaN` or both are `±0.0`, returns the second operand `b`. |
| `sqrt_float`                                 | `sqrt_float(a)` (1)                       | —                                                    | All (caps x86-64 families at AVX2)                                | Exact IEEE square root (`sqrtps`/`vsqrtps`/`fsqrt`).                                                                                                                  |
| `rsqrt_float`                                | `rsqrt_float(a)` (1)                      | —                                                    | All (caps x86-64 families at AVX2)                                | Exact `1.0 / sqrt(a)` (two separately rounded IEEE operations, never approximate `rsqrtps`/`vrsqrt14`).                                                               |
| `abs_float` / `neg_float`                    | `abs_float(a)` / `neg_float(a)` (1)       | `-a`                                                 | All                                                                              | Clear / flip only the sign bit, including for zeros and NaNs. All other bits are preserved.                                                                                                  |
| `floor_float` / `ceil_float` / `trunc_float` | `*_float(a)` (1)                          | —                                                    | `:sse41`, `:avx2`, `:avx512`, `:neon` (rejected on `:sse2`)                      | Exact IEEE rounding (`roundps`/`vroundps`/`vrndscaleps`/`frintm`/`frintp`/`frintz`).                                                                                  |
| `round_float`                                | `round_float(a)` (1)                      | —                                                    | `:sse41`, `:avx2`, `:avx512`, `:neon` (rejected on `:sse2`)                      | Round to nearest, ties to even, independent of the current rounding mode. Scalar code uses `SIMD::Kernel::Rounding.round_even`.                                                            |

### Float Comparisons, Masks & Selection

| Operation                                                                                      | Signature & Arity           | Sugar                            | Semantics & Edge Cases                                                                                                                   |
| ---------------------------------------------------------------------------------------------- | --------------------------- | -------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------- |
| `cmp_lt_float`, `cmp_le_float`, `cmp_gt_float`, `cmp_ge_float`, `cmp_eq_float`, `cmp_ne_float` | `cmp_*_float(a, b)` (2)     | `<`, `<=`, `>`, `>=`, `==`, `!=` | Produces a `:mask` value. `cmp_gt_float`/`cmp_ge_float` normalize to `cmp_lt_float`/`cmp_le_float` with swapped operands for CSE.        |
| `mask_and`, `mask_or`, `mask_xor`                                                              | `mask_*(m, n)` (2)          | `&`, `\|`, `^`                   | Lane-wise mask logic. (Note: `mask_and_not` is integer-only; on float graphs use `m & !n` which desugars to `mask_and(m, mask_not(n))`.) |
| `mask_not`                                                                                     | `mask_not(m)` (1)           | `!m`, `~m`                       | Lane-wise mask inversion.                                                                                                                |
| `choose`                                                                                       | `choose(mask, yes, no)` (3) | —                                | Lane-wise blend (`yes` where `mask` is true, else `no`). `choose(m, x, x)` folds to `x`.                                                 |

### Float Stores & Terminal Reductions

Use the default rounding mode (nearest, ties to even) for `store_round` and `store_sat`. On x86-64, vector conversions to integers follow MXCSR while the scalar path uses `round_even`. With downward rounding, for example, `1.5_f32` can become `1` in the vector body and `2` in the scalar tail.

| Operation                 | Signature & Arity                         | Return / Destination Type                                            | Semantics & Edge Cases                                                                                                  |
| ------------------------- | ----------------------------------------- | -------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------- |
| `store`                   | `store(:dst, v)` (2)                      | `Nil` (`Slice(Float32)` or `Slice(Float64)`)                         | Direct same-type store.                                                                                                 |
| `store_fp16`              | `store_fp16(:dst, v)` (2)                 | `Nil` (`Slice(UInt16)` from `Float32`) | IEEE binary16, nearest-even. Preserve signed zero and representable subnormals. Overflow rounds to signed infinity. Quiet NaNs and retain their sign and upper payload bits. |
| `store_bf16`              | `store_bf16(:dst, v)` (2)                 | `Nil` (`Slice(UInt16)` from `Float32`) | Flush Float32 subnormals to signed zero before nearest-even rounding. Quiet NaNs and retain their sign and upper payload bits. |
| `store_trunc`             | `store_trunc(:dst, v)` (2)                | `Nil` (`Slice(Int32)`)                                               | Truncate toward zero (`cvttps2dq`/`cvttpd2dq`). NaNs and truncated values outside the `Int32` range yield `Int32::MIN`. |
| `store_round`             | `store_round(:dst, v)` (2)                | `Nil` (`Slice(Int32)`, or `Slice(Float32)` from `Float64`)           | Round to nearest even (`cvtps2dq`/`cvtpd2dq`/`cvtpd2ps`). For `Int32` destinations, NaNs and out-of-range rounded values yield `Int32::MIN`. |
| `store_sat`               | `store_sat(:dst, v)` (2)                  | `Nil` (`Bytes`/`Slice(UInt8)` or `Slice(Int16)` from `Float32` only) | Clamps via `max(v, lo)` then `min(., hi)` (so `NaN` maps to `lo`: `0` or `-32768`), then rounds to nearest even.        |
| `sum_float`               | `sum_float(v)` (1)                        | `Float32` / `Float64`                                                | Deterministic 128-byte pairwise-folded sum (see below).                                                                 |
| `dot_float`               | `dot_float(a, b)` (2)                     | `Float32` / `Float64`                                                | Lowers to `mul_float(a, b)` + `sum_float` (two roundings, no FMA).                                                      |
| `count_match`             | `count_match(mask)` (1)                   | `Int32`                                                              | Total number of true lanes (x86-64 families top out at AVX2).                                              |
| `any_match` / `all_match` | `any_match(mask)` / `all_match(mask)` (1) | `Bool`                                                               | Early-exit match (`false` / `true` on empty input).                                                                     |
| `first_match`             | `first_match(mask)` (1)                   | `Int32?`                                                             | Early-exit 0-based index of first matching lane, or `nil`.                                                              |

### Deterministic 128-Byte Pairwise Summation (`sum_float` / `dot_float`)

`sum_float` and `dot_float` use the same reduction tree at every vector width.

1. A 128-byte block has `B = 128 // sizeof(T)` lanes (`32` for `Float32`, `16` for `Float64`). Initialize all `B` partial sums to positive zero.
2. Add element `i` to `p[i % B]` in increasing `i`. Full blocks use `128 // vector_bytes` accumulators (`2` ZMM, `4` YMM or `8` XMM/NEON), with stack storage for partials under register pressure. Generated AVX-512 sums and dots mask any nonempty remainder by default except for channel graphs. Interleaved graphs and other tiers finish in scalar code.
3. **Pairwise fold**: After all elements are accumulated, `p` is folded pairwise: `p[j] += p[j + h]` for `h = B/2, B/4, ..., 1`, returning `p[0]`.
4. **`dot_float`**: Computes rounded `mul_float(a, b)` first, then sums with the identical `B`-way tree (never implicitly fused with FMA).

The result follows the float comparison rules above and can differ from a left-to-right sum.

The ready-made `SIMD.sum` (`require "SIMD"`) uses the same order for `Float32` and `Float64`. Its explicit `AVX512` backend runs the handwritten AVX2 kernel.

## Expression Sugar & Auto-Fusion Reference

`src/SIMD/compiler/kernel-compiler/15-desugar.crfrag` is shared verbatim by `compile`, `compile_float`, and `compile_family`. Flat SSA statements with plain operands bypass the desugar worklist.

### Integer Operator Sugar

| Syntax                              | Desugared Op                                                  | Notes                                                                                                                             |
| ----------------------------------- | ------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------- |
| `a &+ b`, `a &- b`, `a &* b`, `&-a` | `add_wrap`, `sub_wrap`, `mul_wrap`, `neg_wrap`                | Wrapping modular arithmetic.                                                                                                      |
| `a + b`, `a - b`, `a * b`, `-a`     | **Compile-time error**                                        | Rejected intentionally so wrapping (`&+`/`&-`/`&*`/`&-`) vs. saturating (`add_sat`/`sub_sat`) overflow intent is always explicit. |
| `a & b`, `a \| b`, `a ^ b`, `~a`    | `bit_*` (on vectors) or `mask_*` (on masks)                   | Polymorphic by operand kind; mixing vector and mask raises a compile-time error.                                                  |
| `!m`                                | `mask_not(m)`                                                 | Mask negation.                                                                                                                    |
| `a & ~b`, `~b & a`                  | `bit_and_not(a, b)` (vectors) or `mask_and_not(a, b)` (masks) | Auto-fused before parsing.                                                                                                        |
| `m & !n`, `!n & m`                  | `mask_and_not(m, n)`                                          | Auto-fused before parsing.                                                                                                        |
| `a == b`, `a != b`                  | `cmp_eq`, `cmp_ne`                                            | Produces `:mask`.                                                                                                                 |
| `<`, `<=`, `>`, `>=`                | `cmp_*_signed` (signed) or `cmp_*_unsigned` (unsigned)        | Selected automatically from `element_type` signedness.                                                                            |
| `v << imm`, `v >> imm`              | `shl_const`, `sar_const` (signed) / `shr_const` (unsigned)    | `imm` must be a compile-time literal `0..255`.                                                                                    |
| `clamp(x, lo, hi)`                  | `clamp_value(x, lo, hi)`                                      | 3 arguments required.                                                                                                             |
| `&&`, `\|\|`                        | **Compile-time error**                                        | Use lane-wise `&` and `\|` with parenthesized comparisons (e.g. `(x >= '0') & (x <= '9')`).                                       |

### Float Operator Sugar & Opt-In FMA Contraction

| Syntax                                                      | Desugared Op (`fuse_fma: false`)                                | Desugared Op (`fuse_fma: true`)               |
| ----------------------------------------------------------- | --------------------------------------------------------------- | --------------------------------------------- |
| `a + b`, `a - b`, `a * b`, `a / b`, `-a`                    | `add_float`, `sub_float`, `mul_float`, `div_float`, `neg_float` | Same, except FMA patterns below               |
| `(a * b) + c` or `c + (a * b)` (also `mul_float(a, b) + c`) | `add_float(mul_float(a, b), c)`                                 | `mul_add_float(a, b, c)`                      |
| `(a * b) - c` (also `mul_float(a, b) - c`)                  | `sub_float(mul_float(a, b), c)`                                 | `mul_sub_float(a, b, c)`                      |
| `c - (a * b)` (also `c - mul_float(a, b)`)                  | `sub_float(c, mul_float(a, b))`                                 | `neg_mul_add_float(a, b, c)`                  |
| `clamp(x, lo, hi)`                                          | `min_float(max_float(x, lo), hi)`                               | `min_float(max_float(x, lo), hi)`             |
| `<`, `<=`, `>`, `>=`, `==`, `!=`                            | `cmp_*_float`                                                   | `cmp_*_float`                                 |
| `m & n`, `m \| n`, `m ^ n`, `!m`, `~m`                      | `mask_and`, `mask_or`, `mask_xor`, `mask_not`                   | `mask_and`, `mask_or`, `mask_xor`, `mask_not` |

### Nesting Limits & Auto-Fusion Rules

- **Nesting depth**: Up to **8 levels** of nested calls/operators (`128` worklist expansion steps per statement). Parenthesized expressions are unwrapped up to 8 layers deep.
- **Internal temporaries**: Desugared subexpressions bind to `.simd_t_<n>`. Passing a string literal starting with `.simd_t_` as an operand is rejected.
- **Pre-store hoisting** — Write loads before the first store. The desugar pass can move pure nested computations in later stores or a final reduction ahead of that store. A nested `load`, `load_lane` or `choose` that reads a slice prevents this hoist.

## Compiler Options Matrix

| Option                              | `compile_family`                                                     | `compile`                            | `compile_float`                | Allowed Values & Notes                                                                                                                                                                  |
| ----------------------------------- | -------------------------------------------------------------------- | ------------------------------------ | ------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `name`                              | required (`Symbol`)                                                  | required (`Symbol`)                  | required (`Symbol`)            | Lower-case symbol matching `/^[a-z][a-z0-9_]*$/`.                                                                                                                                       |
| `isa`                               | —                                                                    | required                             | required                       | `:sse2`, `:sse41`, `:avx2`, `:avx512`, or `:neon`.                                                                                                                                      |
| `params`                            | required (`NamedTupleLiteral`)                                       | `nil` (optional legacy `UInt8` only) | required (`NamedTupleLiteral`) | Sets positional order. Include `input:` whenever `params:` is supplied. Only direct `UInt8` graphs with a store can omit `params:`. |
| `element_type`                      | `nil` (auto-inferred when homogeneous or `UInt8 × Int8` `dot_widen`) | `UInt8`                              | `Float32`                      | `UInt8`, `Int8`, `UInt16`, `Int16`, `UInt32`, `Int32`, `UInt64`, `Int64`, `Float32`, `Float64`. Family inference ignores the `store_packed` destination and accepts `UInt8 × Int8` dots with unsigned `input:`. Specify the type for other mixed graphs. |
| `range_lowering`                    | `:saturating`                                                        | `:saturating`                        | —                              | `:saturating` or `:minmax` for `between(v, :lo, :hi)`. On x86-64, `:minmax` accepts `UInt8`, plus `UInt16`/`UInt32` for direct AVX2 or AVX-512 and `UInt64` for direct AVX-512. Families must also compile the SSE2 scalar projection. NEON accepts all integer types.                                                                                                                                  |
| `fold_linear`                       | `true`                                                               | `true`                               | —                              | Enables compile-time linear expression folding (`35-linear-fold.crfrag`) on integer graphs.                                                                                             |
| `masked_tail`                       | `true`                                                               | `true`                               | `true`                         | For eligible AVX-512 tails, `true` uses the graph default, `false` disables masking and a positive integer sets the minimum remainder in elements.                                                                                |
| `fuse_fma`                          | `false` (float only)                                                 | `false` (float only)                 | `false`                        | Opt-in FMA contraction for `(a * b) ± c` and `c - (a * b)` in float sugar. Raises on integer graphs.                                                                                    |
| `vnni`                              | `true`                                                               | `false`                              | —                              | Enables AVX512-VNNI / AVX-VNNI for byte `dot_widen`. On x86-64, `compile_family` emits VNNI helpers only alongside `_avx512`. On AArch64, `compile_family` enables DotProd / I8MM. |
| `vbmi` / `vpopcnt` / `cd` / `vbmi2` | auto-detected                                                        | `false` each                         | —                              | Direct `compile` flags for `:avx512` sub-extensions (`lookup64`, `popcount`/`tzcnt`/narrow `lzcnt`, 32/64-bit `lzcnt`, 16-bit rotates).                                                 |
| `dotprod` / `i8mm`                  | auto-detected                                                        | `false` each                         | —                              | Direct `compile` flags for `:neon` 8-bit `dot_widen`. Mutually exclusive (`dotprod` = homogeneous `u8`/`i8`, `i8mm` = mixed `u8 × i8`).                                                 |
| `scalar_only`                       | —                                                                    | `false`                              | `false`                        | Emits the reference scalar projection loop for the entire input.                                                                                                                        |
| `visibility`                        | —                                                                    | `:public`                            | `:public`                      | `:public` or `:private` on direct kernels.                                                                                                                                              |
| `private_kernels`                   | `true`                                                               | —                                    | —                              | Marks generated per-tier helper methods `private` by default, exposing only the checked dispatcher. Pass `private_kernels: false` to expose unchecked helpers publicly.                  |
| `trace`                             | `false` (`Bool` or `:family`)                                        | `false` (`Bool`)                     | `false` (`Bool`)               | `true` prints IR, allocation, and clobbers at compile time. Both `true` and `:family` list emitted family tiers. `:family` omits per-kernel details.                                                                     |

With `masked_tail: true`, generated AVX-512 float stores that convert to integers, FP16 or BF16, or load a different storage type mask from four remaining elements. Other float stores and float match reductions use scalar remainders by default. Integer packed stores, integer min/max reductions and all interleaved graphs use scalar remainders even with a numeric threshold. A threshold at least as large as the block disables masking.

For integer graphs, `true` picks these smallest masked remainders, in elements:

| Graph | 8-, 16- and 32-bit lanes | 64-bit lanes |
| --- | --- | --- |
| Stores | 8 per input slice | 2 per input slice, at most 6 |
| `first_match`, `count_match`, `any_match`, `all_match` | 6 | 2 |
| `sum_wrap`, `sum_widen`, `dot_widen` (only after a full block) | 8, or 20 for byte `dot_widen` | 2 |
| VNNI `dot_widen` | 1 | — |

## Tier Selection & Dispatch Rules (`compile_family`)

When `backend: SIMD::Backend::Auto` (the default), `compile_family` combines compile-time graph traits (`20-tier-detect.crfrag`) with runtime CPU/size checks (`30-emit-dispatch.crfrag`):

### 1. Baseline Size Policy (`SIMD::CPU.resolve`)

Let `lane_count = 16 // element_bytes` (`16` for 8-bit, `8` for 16-bit, `4` for 32-bit, `2` for 64-bit) and `n` be the logical element count (`input.size // lanes` when `:input` is interleaved). These baseline choices assume the required CPU features. If a feature is unavailable, `Auto` falls back to a lower eligible tier. Sections 2–4 describe graph-specific exceptions.

- For `n < lane_count`, the baseline is **Scalar**. On x86-64 a `first_match`, `any_match` or `all_match` graph without a store that reads whole slices of its element type starts **SSE2** at 8 elements of 8 bits or 4 of 16 bits instead. Its kernel tests the first and last 8 bytes in one vector.
- For `lane_count <= n < 2 * lane_count`, the baseline is **SSE2** (or eligible **SSE4.1**) on x86-64 and **NEON** on AArch64.
- For `n >= 2 * lane_count`, the baseline is **AVX2** on x86-64 and **NEON** on AArch64, with possible promotions below.
- **Explicit backends** (`Scalar`, `SSE2`, `SSE41`, `AVX2`, `AVX512`, `NEON`, `SVE`) are checked with `SIMD::CPU.validate!(backend)` before any buffer check, then run, at every length, the best kernel the graph emits at or below the backend's tier (`SIMD::CPU.tier`: `Scalar` 0; `SSE2` 1, `SSE41` 2, `AVX2` 3, `AVX512` 4; `NEON` 1, `SVE` 2) whose requirement in the table below holds. Validation checks only what the tier itself requires (`AVX2`: AVX2; `AVX512`: AVX-512 F/BW/DQ/VL), so each kernel's own requirement is checked at the call. Explicit requests skip every policy `Auto` applies for speed: the size thresholds above, the AVX-512 cache bounds and short-input routes, the VNNI windows, the FMA floor and the detours to SSE2/SSE4.1 or to the scalar projection (section 3). Each backend's kernels, best first:
  - `Scalar`: `_scalar`.
  - `SSE2`: `_sse2`.
  - `SSE41`: `_sse41` where the graph emits it, else `_sse2`.
  - `AVX2` prefers `_avx2_vnni` when emitted and supported, then `_avx2`. A graph with `load_fp16` or `store_fp16` falls back to `_scalar` when F16C is unavailable.
  - `AVX512` prefers `_avx512_vnni`, then `_avx512_ext`, then `_avx512` and finally `_avx2`, subject to emission and feature checks. Both AVX backends fall back to `_scalar` for fused graphs without `CPU.fma?`.
  - `NEON` and `SVE` prefer the graph's BF16, DotProd or I8MM variant when supported, then `_neon`.

The checked dispatcher enforces the requirements below. `Auto` also applies size policies. For runtime tracing, `SIMD_TRACE_DISPATCH=1` reports the selected entry after the kernel returns. An `sse2` entry can wrap the scalar projection.

| Kernel | Tier | Emitted for | Requires |
| --- | ---: | --- | --- |
| `_scalar` | 0 | every graph | — |
| `_sse2` | 1 | every graph on x86-64 (the scalar projection in the cases listed in section 2) | SSE2 |
| `_sse41` | 2 | graphs meeting the SSE4.1 emission rule in section 2 | SSE2, SSSE3, SSE4.1 (`CPU.sse41?`) |
| `_avx2` | 3 | every graph on x86-64 | AVX2 plus `CPU.fma?` for `mul_add_float`, `mul_sub_float` or `neg_mul_add_float`, and `CPU.f16c_avx2?` for `load_fp16` or `store_fp16` |
| `_avx2_vnni` | 3 | `UInt8` or `Int8` `dot_widen` with `vnni: true` and an emitted `_avx512` helper | AVX-VNNI (`CPU.avx_vnni?`) |
| `_avx512` | 4 | integer graphs except those whose interleaving stores all have two or four planes. Float graphs with one store or a `sum_float`, `dot_float`, `any_match`, `first_match` or `all_match` terminal, except those that use `div_float`, `sqrt_float` or `rsqrt_float` | AVX-512 F/BW/DQ/VL (`CPU.avx512?`). Add POPCNT (`CPU.popcnt?`) for a `count_match` graph, whose terminal uses `popcntq`. Add FMA (`CPU.fma?`) for a graph with a fused multiply-add (`mul_add_float`, `mul_sub_float`, `neg_mul_add_float`) |
| `_avx512_ext` | 4 | integer graphs that emit `_avx512` and use `lookup64`, a popcount, `tzcnt`, `lzcnt` or a 16-bit rotate | `_avx512`'s, and each extension the graph uses: VBMI (`lookup64`), BITALG/VPOPCNTDQ (popcount, `tzcnt`, 8- and 16-bit `lzcnt`), CD (32- and 64-bit `lzcnt`), VBMI2 (16-bit rotates) |
| `_avx512_vnni` | 4 | `UInt8` or `Int8` `dot_widen` with `vnni: true` and an emitted `_avx512` helper | AVX512-VNNI (`CPU.avx512_vnni?`) |
| `_neon` | 1 | every graph on AArch64 | NEON |
| `_neon_bf16` | 1 | Float32 graphs ending in `store_bf16` | FEAT_BF16 (`CPU.arm_bf16?`) |
| `_neon_dotprod` | 1 | `UInt8` or `Int8` `dot_widen` (same signedness) with `vnni: true` | DotProd (`CPU.dotprod?`) |
| `_neon_i8mm` | 1 | `UInt8` × `Int8` `dot_widen` with `vnni: true` | I8MM (`CPU.i8mm?`) |

### 2. x86-64 SSE2 & SSE4.1 Rules

- **`_sse2` delegates to `_scalar`** when the graph uses:
  - ops with no SSE2 lowering (`load_fp16`, `store_fp16`, `lookup16`, `lookup16_high`, `lookup64`, `floor/ceil/round/trunc_float`, variable shifts/rotates);
  - lane shuffling (`load_lane` or 3-plane `store_lanes` on integer or Float32 graphs);
  - FMA (`mul_add_float`/`mul_sub_float`/`neg_mul_add_float`);
  - SSE4.1-only saturating stores (`UInt32 -> *` or `Int32 -> UInt16`);
  - mixed-width integer plain `store`;
  - storing `popcount` / `tzcnt` / narrow `lzcnt`;
  - multi-destination stores (`:dst` + `:dst_<name>`).
- **`_sse41` emission** excludes variable shifts, rotates, FMA and FP16 conversions. Within that set, a lane read or three-plane store qualifies directly. Other graphs need an SSE4.1-accelerated operation or mixed-width integer parameters, excluding pure widening copies and multi-destination stores. SSE4.1-accelerated ops include `byte_swap`, `< 64`-bit `abs_wrap`, `popcount`, `lzcnt`, `tzcnt`, `lookup*`, float rounding, 32-bit `mul_wrap`, 64-bit `cmp_eq`/`cmp_ne`, `Int32` `dot_widen`, and `Int8`/`UInt16`/`Int32`/`UInt32` `min`/`max`/`clamp`.

### 3. x86-64 AVX-512, Extensions, VNNI & FMA Rules

- **AVX-512 eligibility**:
  - **Integer graphs** emit `_avx512` unless they use `store_lanes` and all such stores have two or four planes. For four-plane stores from plain sources, `Auto` drops from AVX2 to SSE2/SSE4.1 once `n > SIMD::CPU.l1d_bytes // bytes_per_element`.
  - **Float graphs** emit `_avx512` for stores, `sum_float`, `dot_float` and early-exit matches (`any_match`/`first_match`/`all_match`), unless the graph uses `div_float`, `sqrt_float` or `rsqrt_float`. Those operations and float `count_match` cap x86-64 family dispatch at AVX2.
  - **Cache bounds** apply to `Auto` after eligibility and size checks. Stores normally use AVX-512 only while `n <= SIMD::CPU.l1d_bytes // bytes_per_element`. `sum_float` uses `8192 // bytes_per_element` instead. Count the bytes of all slice parameters per logical element, including interleaved planes. Other eligible store-free reductions have no cache ceiling. The same applies to `store_packed`, float `store_sat` and `lookup64`. Integer `count_match` additionally requires `CPU.popcnt?`. A family that emits VNNI kernels also has no cache ceiling, even when it stores and even when it falls back to ordinary AVX-512.
  - **Short inputs** can reach AVX-512 before the usual AVX2 threshold under `Auto`. Integer matches without stores use the `masked_tail` minimum (`6` elements by default, `2` for 64-bit lanes). `false` disables this early route. See the sparse exception below. Eligible float sums and dots enter from `1` element and float stores converting to integers from `4`, subject to the separate FMA rule below.
- **AVX-512 extensions** — Where the dispatcher would select `_avx512`, it prefers `_avx512_ext` if all extension checks in the kernel table pass. These are `CPU.avx512_vbmi?`, `CPU.avx512_popcnt?`, `CPU.avx512_cd?` and `CPU.avx512_vbmi2?` for the respective operation groups.
- **Byte reductions** without stores take an SSE2/SSE4.1 detour in the `Auto` AVX2 branch below `64` elements for `dot_widen` and below `128` for `sum_wrap`, `sum_widen`, `min_reduce` and `max_reduce`.
- **VNNI** applies to byte `dot_widen` in families that emit `_avx512` and use `vnni: true`. `Auto` first checks for AVX512-VNNI from `21` elements (`16` for mixed `UInt8 × Int8`), ahead of the SSE detour. In the AVX2 branch, ordinary AVX-512 also takes precedence over AVX-VNNI. `_avx2_vnni` is eligible from `128` elements only if the earlier routes did not run. Explicit `AVX512` and `AVX2` prefer their respective VNNI variants at any length when supported.
- **FP16 conversions** use F16C only in `_avx2`. With `SIMD_DISABLE_FEATURES=f16c`, an eligible `_avx512` helper still uses the AVX-512F conversion. If AVX-512 is unavailable or outside the requested tier or size policy, the AVX2 branch uses the scalar projection.
- **FMA** covers `mul_add_float`, `mul_sub_float` and `neg_mul_add_float`, including contractions from `fuse_fma: true`. With `CPU.fma?`, `Auto` enters the AVX2 branch from `1` element for reductions and `3` for stores. The AVX-512 eligibility and cache checks still apply. Without FMA support the graph runs the scalar projection with `::Math.fma`. Selecting a vector kernel can still leave the entire input to its scalar tail.
- **Sparse deinterleave** applies when an integer graph reads one lane from each interleaved source and each has two or four lanes. After the early AVX-512 routes above, `Auto` uses `_avx2` from `32` elements if available for 8- or 16-bit stores and for store-free 8-, 16- or 32-bit matches. These matches skip the early AVX-512 route. Below that threshold, without AVX2 or for other sparse graphs, the fallback is the scalar projection. A 64-bit match can still take the early AVX-512 route.

### 4. AArch64 NEON Rules

- Emits `_neon` for all integer and float graphs.
- A map that reads or writes FP16 or BF16 processes four Float32 lanes
  per step on NEON. Its scalar remainder has at most three elements.
  Reductions retain their [128-byte grouping](#deterministic-128-byte-pairwise-summation-sum_float--dot_float).
- For `store_bf16`, `_neon_bf16` flushes Float32 subnormals to signed zero
  before `BFCVTN`. With `arm_bf16` masked or absent, `_neon` implements
  the same rounding in software. A BF16 load alone uses a widening shift.
- With `vnni: true`, 8-bit `dot_widen` emits `_neon_dotprod` for homogeneous `UInt8`/`Int8` dots and `_neon_i8mm` for mixed `UInt8 × Int8` dots. Once `Auto` reaches NEON (`n >= 16`), it prefers the variant if supported. Explicit `NEON` and `SVE` requests skip the size threshold.

## Troubleshooting & Common Compile-Time Diagnostics

| Compile-Time Error (Exact Pattern)                                                                                                        | Cause                                                                                                                                                                                              | Fix                                                                                                                                                  |
| ----------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------- |
| `SIMD kernel: integer graphs have no checked +` (or `-`, `*`)                                                                             | Used checked `+`, `-`, `*`, or unary `-` inside an integer graph.                                                                                                                                  | Use wrapping `&+`, `&-`, `&*`, unary `&-`, or explicit `add_sat` / `sub_sat`.                                                                        |
| `SIMD kernel: unsupported assignment or operand shape: use & or \| for lane-wise mask logic instead of && or \|\|`                        | Used short-circuit `&&` or `\|\|` in expression sugar.                                                                                                                                             | Replace with lane-wise `&` / `\|` and parenthesize comparisons: `(x >= '0') & (x <= '9')`.                                                           |
| `SIMD kernel: ... cannot mix vector and mask operands in bitwise/mask operator`                                                           | Combined a vector and a mask with `&`, `\|`, or `^` (often due to operator precedence).                                                                                                            | Parenthesize comparisons first, or use `choose(mask, yes, no)` to convert masks to vectors.                                                          |
| `SIMD kernel: ... unknown operation add_float` (or `store_round`, etc.)                                                                   | Used a float operation in an integer graph (default `element_type: UInt8`).                                                                                                                        | Pass `element_type: Float32` or `element_type: Float64`, or use `compile_family` with float slice params.                                            |
| `SIMD float kernel: add_wrap is not a Float32 graph operation`                                                                            | Used an integer operation inside a `Float32`/`Float64` graph.                                                                                                                                      | Use the float counterpart (`add_float`, `min_float`, etc.) or switch `element_type:` to an integer type.                                             |
| `SIMD kernel: unsupported register pressure: ...` / `no free SIMD register` / `no N consecutive free SIMD registers`                      | Graph live values + hoisted constants + scratch exceed the ISA's 16 (SSE/AVX2) or 32 (AVX-512/NEON) registers (no spill path), or NEON cannot find `k` consecutive free registers inside one bank. | Reduce live intermediates, reuse variables, limit distinct `lookup64` tables (or use `vbmi: true` on `:avx512`), or split the graph into two passes. |
| `SIMD kernel: N pointer/counter operands (...) exceed the 15 general registers available: split the graph`                                | Too many slice sources, destinations, lookup tables, and counters for x86-64's 15 allocatable GPRs (14 on macOS, whose ABI keeps `rbp` as the frame pointer; 26 on AArch64).                                                                                | Reduce simultaneous `src_*`/`dst_*` slices or split into smaller kernels.                                                                            |
| `SIMD float kernel: ... a graph reads at most 12 source slices` (`20` on NEON) | Too many slice inputs in a float graph. All scalar parameters together count as one. | Split the kernel, or compute part of it in a first pass. |
| `SIMD family: input declaration required` | The first input slice is not named `input`. | Rename it, and name further inputs `src_<name>`. |
| `SIMD kernel: ... if and ?: cannot choose per lane` | A Crystal ternary or `if` inside the block. | Use `choose(mask, yes, no)`. |
| `SIMD kernel: UInt16 SSE2 :minmax lowering unsupported` (or `UInt32 SSE2`, `UInt64`, or signed `:minmax`)                                 | The selected type and tier reject `:minmax`. The SSE2 check also covers `:sse41` and the x86-64 family scalar projection.                                                                                                                 | Use the default `range_lowering: :saturating` (supported on all types and ISAs).                                                                     |
| `SIMD kernel: lookup16 requires pshufb: compile it for :sse41, :avx2 or :avx512` (also `lookup64`, `load_lane`, 3-plane `store_lanes`)    | Compiled a `pshufb`-dependent op directly with `isa: :sse2`.                                                                                                                                       | Compile with `:sse41`, `:avx2`, `:avx512`, or `:neon` — or use `compile_family`, which routes `_sse2` to `_scalar` automatically.                    |
| `SIMD float kernel: mul_add_float needs FMA ...` / `floor_float needs SSE4.1 roundps ...`                                                 | Compiled FMA or float rounding directly with `isa: :sse2` (or `:sse41` for FMA).                                                                                                                   | Use `:avx2`/`:avx512`/`:neon` (or `:sse41`+ for rounding), or use `compile_family`.                                                                  |
| `SIMD kernel: store to a narrower destination: use store_trunc or store_sat` / `destination parameter dst is Bytes, narrower than UInt16` | Declared a narrower destination slice in a 16/32-bit mixed-width graph but called `store(:dst, v)`.                                                                                                | Replace `store` with `store_trunc(:dst, v)` or `store_sat(:dst, v)`.                                                                                 |
| `SIMD kernel: store_sat from UInt32 to UInt16 requires SSE4.1 (packusdw/pminud)`                                                          | Direct `compile` with `:sse2` on `UInt32 -> *` or `Int32 -> UInt16` saturating store.                                                                                                              | Compile for `:sse41`, `:avx2`, `:avx512`, or `:neon`, or use `compile_family`.                                                                       |
| `SIMD kernel: bound parameter foo requires UInt8 ... help: extra slice sources must be named src_<name>`                                  | Declared a slice parameter without the `src_` or `dst_` prefix (other than `input`, `dst`, `yes`, `no`).                                                                                           | Rename extra slice inputs to `src_<name>` and extra destinations to `dst_<name>`.                                                                    |
| `SIMD family: mixed parameter types (...); specify element_type: explicitly`                                                              | Omitted `element_type:` on `compile_family` when parameters have mixed widths/types (other than `UInt8 × Int8` `dot_widen`).                                                                       | Pass `element_type: UInt16` / `Int32` / `Float32` / `Float64` explicitly.                                                                            |
| `SIMD kernel: expression nesting exceeds maximum depth of 8`                                                                              | Expression tree nested deeper than 8 levels.                                                                                                                                                       | Break the expression into intermediate SSA `tmp = ...` assignments.                                                                                  |
| `SIMD kernel: graph exceeds 128 normalized operations` (or `64` for float)                                                                | Normalized IR exceeded the per-graph op cap.                                                                                                                                                       | Factor common subexpressions or split into two kernels.                                                                                              |
