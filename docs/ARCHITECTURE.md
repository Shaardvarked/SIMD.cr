# Architecture (`SIMD`)

`SIMD` implements its kernels in Crystal with inline assembly (`asm(...)`) and `@[TargetFeature]`. It needs no external SIMD library. Crystal `lib` declarations bind OS APIs for CPU detection and LLVM intrinsics. Before you change a kernel, read [how `Auto` picks one](#how-auto-picks-a-kernel) and the [assembly rules](#rules-for-hand-written-assembly). [ADDING-AN-OPERATION.md](ADDING-AN-OPERATION.md) walks through a complete change, and [OPERATIONS.md](OPERATIONS.md) covers the kernel compiler's operations.

## Table of Contents

1. [Modular `require` Dependency Graph](#modular-require-dependency-graph)
   - [Where the code lives](#where-the-code-lives)
   - [Backend directories](#backend-directories)
2. [How `Auto` picks a kernel](#how-auto-picks-a-kernel)
   - [AVX-512](#avx-512)
   - [Elementwise operations](#elementwise-operations)
   - [Shared dispatcher templates](#shared-dispatcher-templates)
3. [Rules for hand-written assembly](#rules-for-hand-written-assembly)
4. [`.crfrag` Compile-Time Macro Compiler Pipeline](#crfrag-compile-time-macro-compiler-pipeline)
   - [Why `.crfrag` Fragments Exist](#why-crfrag-fragments-exist)
   - [Integer, Float & Family Pipelines](#integer-float--family-pipelines)
   - [Fragment Contracts: What Each Phase Reads and Emits](#fragment-contracts-what-each-phase-reads-and-emits)
   - [Debugging & Validating Fragments (`kernel-compiler-fragments.mjs`)](#debugging--validating-fragments-kernel-compiler-fragmentsmjs)
5. [Runtime CPU Detection & `SIMD_DISABLE_FEATURES` Cascading](#runtime-cpu-detection--simd_disable_features-cascading)
6. [ABI, Register Allocation & Memory Safety](#abi-register-allocation--memory-safety)
   - [x86-64 ABI, Win64 `xmm6..xmm15`, and `vzeroupper`](#x86-64-abi-win64-xmm6xmm15-and-vzeroupper)
   - [AArch64 NEON Bank-Aware 32-Register Allocator](#aarch64-neon-bank-aware-32-register-allocator)
   - [Pre-Write Atomic Validation](#pre-write-atomic-validation)
7. [Multi-Layer Verification Strategy](#multi-layer-verification-strategy)

## Modular `require` Dependency Graph

`SIMD/core` defines `SIMD::Backend`, `SIMD::Byte::Class`, CPU detection,
dispatch events and validation. Each public entrypoint loads this shared
core. The ready-made operations and the optional kernel compiler can be
loaded independently. The compiler macros are available only on x86-64 and AArch64.

```text
require "SIMD"                            require "SIMD/compiler"
├── SIMD/core                             ├── SIMD/integer-compiler
├── SIMD/byte/set                         │   └── compiler/kernel-compiler
├── operations and their backends         ├── SIMD/floating-point-compiler
└── standalone domains                    │   └── compiler/floating-point-kernel-compiler
    ├── SIMD/JSON                         ├── compiler/kernel-family
    │   ├── SIMD/UTF-8                    └── backends/x86/generated-composition (x86-64)
    │   └── SIMD/CLMUL
    ├── SIMD/mathematics
    │   └── SIMD/normalization
    ├── SIMD/algebra/linear
    └── other domains listed below
```

### Where the code lives

Paths are relative to `src/`.

| Path | Contents |
| --- | --- |
| `SIMD.cr` | The byte scans `find_byte`, `count_byte` and `first_non_ascii`, `xor!`, the trace helpers and the `Auto` limits for AVX-512 |
| `SIMD/operations/*.cr` | The other operations on plain slices: byte searches, arithmetic, logic, shifts, masks, lookups and `sum`. Each file holds public methods and their dispatch. |
| `SIMD/<domain>.cr` | One file per domain that can be required alone, listed below |
| `SIMD/backends/` | The kernels, one folder per instruction set |
| `SIMD/runtime/CPU.cr` | CPU detection, `CPU.resolve`, tiers and tracing |
| `SIMD/runtime/validation.cr`, `family-validation.cr` | Buffer checks for ready-made operations and generated families |
| `SIMD/runtime/unaligned.cr`, `loops.cr`, `matrix-loops.cr` | Single-value access at any address, scalar remainders, and block loops that are safe at `Int32::MAX` |
| `SIMD/compiler/` | The kernel compiler |

### Standalone domains

Each domain selects backend files for the target architecture at compile
time. The table lists paths relative to `src/SIMD/`. The domain path also
appears under each applicable x86 tier, for example
`backends/x86/AVX2/algebra/linear.cr`.

| Import | x86-64 shared source | AArch64 NEON source |
| --- | --- | --- |
| `SIMD/compress` | `backends/x86/compress.cr` | `backends/ARM/NEON/compress.cr` |
| `SIMD/CLMUL` | `backends/x86/CLMUL.cr` | `backends/ARM/NEON/CLMUL.cr` |
| `SIMD/UTF-8` | `backends/x86/UTF-8.cr` | `backends/ARM/NEON/UTF-8.cr` |
| `SIMD/Base64` | `backends/x86/Base64.cr` | `backends/ARM/NEON/Base64.cr` |
| `SIMD/JSON` | `backends/x86/JSON.cr` | `backends/ARM/NEON/JSON.cr` |
| `SIMD/half-precision` | `backends/x86/half-precision.cr` | `backends/ARM/NEON/half-precision.cr` |
| `SIMD/mathematics` | `backends/x86/mathematics.cr` | `backends/ARM/NEON/mathematics.cr` |
| `SIMD/normalization` | `backends/x86/normalization.cr` | `backends/ARM/NEON/normalization.cr` |
| `SIMD/distances` | `backends/x86/distances.cr` | `backends/ARM/NEON/distances.cr` |
| `SIMD/complex` | `backends/x86/complex.cr` | `backends/ARM/NEON/complex.cr` |
| `SIMD/algebra/linear` | `backends/x86/algebra/linear.cr` | `backends/ARM/NEON/algebra/linear.cr` |
| `SIMD/quantization` | `backends/x86/quantization.cr` | `backends/ARM/NEON/quantization.cr` |

The ARM backends also include SVE for mathematics and SME for distances,
linear algebra and quantization. A consumer can load any row directly.
For example, `require "SIMD/algebra/linear"` loads `SIMD::Algebra::Linear`
and the distance kernels it uses.

### Backend directories

The three backend trees are organized differently because they carry different
numbers of tiers per file:

| Path | Organized by | Contents |
| --- | --- | --- |
| `backends/scalar.cr` + `backends/scalar/<area>.cr` | feature area | Trusted, architecture-independent reference oracle (`numeric.cr`, `byte-search.cr`); `scalar.cr` holds the core module. Some specs use independent oracles, such as the `Int128` reference in `spec/compiler-dot-widen_spec.cr`. |
| `backends/ARM/NEON.cr` + `backends/ARM/NEON/<domain>.cr` | domain | AArch64's NEON family; the folder *is* the family. Optional extensions are method-level `@[TargetFeature]` tiers inside the domain files: PMULL (`+aes`) in `CLMUL.cr`, BF16 (`+bf16`) in `half-precision.cr`, DotProd/I8MM (`+dotprod`/`+i8mm`) in `quantization.cr`. `NEON.cr` holds the shared helpers. Five files hold operations on plain slices instead of a domain: `byte-search.cr`, `numeric.cr`, `packed-masks.cr`, `indexed-access.cr` and `masked-access.cr`. |
| `backends/ARM/SME/<domain>.cr` | extension, then domain | AArch64's SME kernels, an extension of NEON's tier ([PLAN.md](PLAN.md) D4) kept apart because they run in streaming mode, where NEON instructions are illegal on CPUs without FEAT_SME_FA64: `@[TargetFeature("+sme")]` and `("+sme2")` kernels in their own modules (`SIMD::ARM::SME::Algebra::Linear`, `SIMD::ARM::SME::Quantization`, `SIMD::ARM::SME::Distances`). `algebra/linear.cr` (gemm's f32 and f64 panels), `quantization.cr` (`gemv_u8_i8_i32`, `dot_u8_i8` and `dot_i8_i8` on SME2) and `distances.cr` (`dot_f32` and `dot_f64` on SME2) so far. |
| `backends/ARM/SVE/<domain>.cr` | tier, then domain | AArch64's SVE tier ([PLAN.md](PLAN.md) D12): vector-length-agnostic `@[TargetFeature("+sve")]` (or `"+sve2"`) kernels that reopen the domain module, like `x86/AVX-512/`; no `sve.cr` beside it. `mathematics.cr` (`exp_f32`) and `byte-search.cr` (SVE2 `MATCH` for `find_any2`, `find_any3` and `find_any_of`, in `SIMD::ARM::SVE`), and `masked-access.cr`. |
| `backends/x86/SSE2.cr` + `backends/x86/SSE2/<area>.cr` | feature area | SSE2 kernels for operations on plain slices (`numeric.cr`, `byte-search.cr`); `SSE2.cr` holds the shared module. |
| `backends/x86/AVX2.cr` + `backends/x86/AVX2/<area>.cr` | feature area | AVX2 kernels for operations on plain slices (`numeric.cr`, `byte-search.cr`, `short-byte-search.cr`, `indexed-access.cr`, `masked-access.cr`). |
| `backends/x86/<domain>.cr` (12 files) | domain | `Base64`, `CLMUL`, `complex`, `compress`, `distances`, `half-precision`, `JSON`, `algebra/linear`, `mathematics`, `normalization`, `quantization`, `UTF-8`. Each opens one `SIMD::X86::<Domain>` module (`SIMD::Mathematics` for mathematics, `SIMD::Precision::Half` for half-precision). These files hold shared definitions such as constants, macros and helpers used by several tiers. |
| `backends/x86/{SSE2,AVX2,AVX-512}/<domain>.cr` | tier, then domain | The kernels of each of the 12 domains (`Base64`, `JSON`, `UTF-8`, `mathematics`, `half-precision`, `distances`, `algebra/linear`, `normalization`, `compress`, `complex`, `quantization`, `CLMUL`) split by tier, reopening the same module. `SSE2/` covers tiers 1–2 (baseline SSE2, then SSE3, SSSE3, SSE4.1, POPCNT and legacy PCLMULQDQ/GFNI). `AVX2/` covers tier 3 (AVX2 with optional FMA, F16C, AVX-VNNI, BMI2, POPCNT, VEX GFNI or VPCLMULQDQ). `AVX-512/` covers tier 4, and `masked-access.cr` there holds plain-slice kernels. Feature requirements vary by kernel. `tools/x86-backend-layout.cr` places each item and proves each split a pure move (see Multi-Layer Verification). |
| `backends/x86/<feature-area>.cr` (16 files) | feature area, tiers inside | More operations on plain slices. They reopen `SIMD::X86::SSE2`/`SSSE3`/`SSE41`/`AVX2` directly: `shift-reduce`, `predicates`, `packed-codec`, `packed-integer`, `packed-masks`, `packed-selection`, `logical`, `lookup`, `ordered-extrema`, `range-arithmetic`, `variable-shift`, `integer-helpers`, `extended-integer`, `floating-point-extensions`, `composition`, `generated-composition`. |

One convention holds across all three trees: a tier's shared base module file
sits **beside** its folder, never inside it — `scalar.cr`/`scalar/`,
`ARM/NEON.cr`/`ARM/NEON/`, `x86/SSE2.cr`/`x86/SSE2/`, `x86/AVX2.cr`/`x86/AVX2/`.
Crystal resolves `require "./backends/scalar"` to the file, so the base module
and its folder never collide.

**AVX-512 has a directory but no base module.** `x86/AVX-512/` holds the
AVX-512 kernels of the 12 domains, plus `byte-search.cr` and `numeric.cr`,
which define `SIMD::X86::AVX512` for byte scans and arithmetic. It
has no `AVX-512.cr` beside it. For the domains, AVX-512 is a *method-level* tier:
`@[TargetFeature("+avx512...")]` methods in each domain's own module, named
with an `_avx512` suffix (`SIMD::X86::Compress.compress_8_avx512`,
`SIMD::X86::CLMUL.crc32c_avx512`, `SIMD::X86::Complex.mul_f32_avx512`). Each
feature string names the sub-extensions its kernel needs
(`+avx512f,+avx512bw,+avx512dq,+avx512vl,+fma`,
`+avx512vbmi2,+popcnt`, `+avx512vnni`, `+vpclmulqdq`, `+avx512bf16`,
`+avx512fp16`, `+gfni`, ...). Call sites gate them with the matching
`SIMD::CPU.avx512?` / `avx512_vbmi2?` / `avx512_bf16?` predicate.

## How `Auto` picks a kernel

Most operations call `CPU.resolve(backend, length, minimum)`. An explicit backend skips the
size rules and runs the best kernel at or below its tier. `Auto` follows this order:

1. **Scalar** below `minimum`, which is one 16-byte vector for most operations. Generated matches on
   bytes use `CPU.resolve_half`, which starts SSE2 at 8 bytes.
2. **NEON or SSE2** from `minimum`.
3. **AVX2** from twice `minimum`.
4. **A faster extension** where one exists and measured faster:

| Extension | Operations | `Auto` starts at |
| --- | --- | --- |
| AVX-512 | `find_byte` | 65 bytes (`CPU::AVX512_SEARCH_MIN`) |
| AVX-512 | `first_mismatch`, `equal_bytes?` | 0 bytes, up to 15, and again 33 bytes (`CPU::AVX512_COMPARE_MIN`). SSE2 takes 16 to 32 on every CPU. |
| AVX-512 | `find_any2` | 1 byte. The caller holds the search up to 128 bytes. |
| AVX-512 | Other byte scans | 512 bytes (`AVX512_SCAN_MIN`) |
| AVX-512 VBMI | `find_any_of` | 64 bytes (`Byte::Set::AVX512_MIN`), and 1 byte with a prepared set. A set of one runs `find_byte` over 128 bytes. A set of two compares with both over 256 (`compare_two_over`). |
| AVX-512 | Elementwise operations | 256 bytes (`ELEMENTWISE_AVX512_MIN`), on CPUs that also have AVX-VNNI or AVX512-FP16 |
| DotProd, I8MM | 8-bit dot products | 32 bytes (`NEON_DOT_EXT_MIN`) |
| DotProd, I8MM | `gemv_u8_i8_i32` | 24 columns (`NEON_GEMV_EXT_MIN`) |
| SVE | `first_mismatch`, `equal_bytes?` | 0 bytes, up to 16, on Linux (`CPU::SVE_COMPARE_UNDER`). NEON takes longer inputs. |
| SVE | `exp_f32` | 16 elements |
| SVE2 | `find_any2`, `find_any3`, `find_any_of` | 4 or 6 bytes, with a gap where NEON is faster (`SVE2_*` in `operations/byte-search.cr`). Prepared sets whose tables are exact start at 128 (`SVE2_MIN` in `byte/set.cr`) |
| SME2 | 8-bit dot products | 8 KiB (`DOT_SME2_MIN`) |
| SME2 | `dot_f32`, `dot_f64` | 14 KiB (`DOT_F32_SME2_MIN`, `DOT_F64_SME2_MIN`) |
| SME2 | `gemv_u8_i8_i32` | A full pass of rows, and either 1,024 columns or 64 rows, 64 columns and 16 KiB |
| SME | `gemm_f32`, `gemm_f64` | From 8 rows, 32 columns and enough depth. Fewer rows need more columns (`gemm_sme_auto_f32?`, `gemm_sme_auto_f64?`). |

The constants are next to the dispatchers, with the measurement behind each. Operations with
other limits, such as shifts and `count_byte_class`, are described in [API.md](API.md).
Generated families have their own [size policy](OPERATIONS.md#1-baseline-size-policy-simdcpuresolve).
To see the choice for a call, run the program with `SIMD_TRACE_DISPATCH=1`.

**Five searches test `Auto`'s usual choice first.** `first_mismatch`, `equal_bytes?`, `find_byte`, `find_any2` and
`find_any_of` with a prepared set compare the length with one value and call the kernel. That
value also stands for the CPU's features and for tracing being off: `CPU.untraced_neon?`,
`CPU.direct_comparison`, `CPU.direct_sve_under`, `CPU.direct_avx2_max`, `CPU.direct_avx512_over`, the
same two for comparisons (`CPU.direct_avx2_comparison_max`, `CPU.direct_avx512_comparison_over`) and
`Byte::Set#exact_limit`, `#avx512_over`, `#avx512_short_max` and `#compare_over`. Every other call goes
through the dispatcher. Both must choose the same kernel, and the specs can check only the
dispatcher's choice, because tracing turns the first test off.

**Generated matches do the same on x86-64.** A graph on whole slices without a store that ends in `first_match`,
`any_match` or `all_match` reads `CPU.direct_match_tier` (3 for AVX-512, 2 for AVX2, 1 for SSE2) and calls that kernel. A call with
an explicit backend, sources of different lengths, an inverted range or no elements goes to the full dispatcher, which has the
checks and their errors.

Each of the five searches has a method without `backend:` for this, marked `@[AlwaysInline]`, and one with it.
Crystal drops that annotation from a method with named arguments. LLVM 22 on Linux had stopped inlining
`first_mismatch` when it grew by one test, while LLVM 23 on macOS still did. Both had stopped inlining the byte
searches in a program that calls them in several places.

**The three byte searches pass a position, not an `Int32?`.** Their kernels and dispatchers return an `Int64`, with -1 for
no match, and the public method makes the `Int32?` with `SIMD.position_or_nil`. That tells LLVM the range of the position, so
a caller that uses it as an index has no sign extension to wait for.
[What it is worth](WHY-IT-MATCHES-C.md#where-the-time-goes-in-text)

### AVX-512

`find_byte`, `count_byte`, `first_non_ascii`, `first_mismatch` and `last_mismatch` choose through
`CPU.resolve_wide`. So do wrapping `add` and `sub`, the bitwise operations, 8- and 16-bit saturating
`add` and `sub`, 8- and 16-bit `min` and `max`, 16-bit `mul`, and float `add`, `sub`, `mul` and `div`,
through its inlined form `CPU.resolve_wide_inline`. Both need AVX2, BMI2 and POPCNT as well, even for
an explicit request, which otherwise runs AVX2. The other operations on plain slices stop at AVX2.

### Elementwise operations

Each trace uses the selection its dispatcher already made. An inverse predicate that is composed from
two calls reports its own selection and theirs.

A typed slice can begin at an odd byte. [`SIMD::Unaligned`](../src/SIMD/runtime/unaligned.cr) copies one
value through a local with `LibIntrinsics.memcpy`, so the access is legal at alignment 1. Scalar code
checks all input extents and destination writability once, before its loop. `clamp` checks every bound
before it writes and reports the first invalid lane.

[`SIMD::Loops`](../src/SIMD/runtime/loops.cr) expands the scalar remainder inside a kernel. Its last step
is correct only when the loop before it leaves fewer elements than that step. AVX-512 masks tail loads,
stores and the floating divide. NEON finishes with one overlapping vector. [PLAN.md](PLAN.md#elementwise-kernels)
has the rules that a change must keep.

### Shared dispatcher templates

- **Half precision.** In [half-precision.cr](../src/SIMD/half-precision.cr), `define_binary_dispatch` expands once
  for FP16 and once for BF16. On x86-64 FP16 needs F16C, while BF16 falls back to SSE2. On AArch64 BF16
  uses baseline NEON. FP16 does too under `Auto`, and explicit `NEON` or `SVE` uses native FP16 where the
  CPU has it. The scalar loops are written by hand, as an independent reference.
- **Complex multiplication.** In [complex.cr](../src/SIMD/complex.cr), `define_complex_product` generates the
  public method, trace helper and tier selector for each operation and precision. Each kernel owns its
  scalar tail.

## Rules for hand-written assembly

**A kernel never loads or stores outside the slices it is given,** not even bytes it ignores. Guard-page
specs place each slice against an unreadable page to check this. Finish a partial block with an
overlapping vector, a masked access or scalar code.

**Tell LLVM everything the block does.** A missing clobber can pass every test and break a caller later.

| Rule | Detail |
| --- | --- |
| List every register written | All vector registers, plus `z` and `p` registers for SVE and SME, `k` registers for AVX-512, and `za` where SME uses it |
| `"cc"` | If any instruction changes the flags |
| `"memory"` | If the block reads or writes through a pointer |
| `"=&r"` | For an output written before the last input is read |
| `"0"(value)` | For an input that must start in output `$0` |
| `volatile` | If the block stores, or if its loads must not be moved or removed |
| Operands are locals | Crystal 1.22.3 passes the wrong address for an operand that calls a getter, such as `"r"(input.to_unsafe)`. Assign it first. |

**NEON.** Use `v0` to `v7` and `v16` to `v31`. The caller expects `v8` to `v15` back, so using them costs saves and
restores. Prefer fixed offsets and one pointer update per block over post-indexed loads, which were slower on
some cores.

Leave out `.p2align` on Windows, with `{% unless flag?(:win32) %}`. LLVM has to know a function's length there and stops
with "Failed to evaluate function length in SEH unwind info". Windows on x64 has no such limit.

LLVM counts every line of an AArch64 `asm` as 4 bytes. `.p2align 6` or `.fill` makes the function longer than that, and in a large
program the assembler then stops with "fixup value out of range", because a short branch cannot reach its target. Use `.p2align 5` at most and
write each `nop` on a line of its own.

Where a loop starts matters on Neoverse V3, which takes 10 to 12% longer for a two-byte search that starts at a multiple of 32. The loop of
`first_match` starts 24 bytes after one on Linux. macOS keeps it where it falls, because aligning it cost an Apple M5 Pro up to 38%.

A search for the first match uses the `first_match` macro in `src/SIMD/backends/ARM/NEON.cr`, which needs only the
instructions that classify a byte. Return its position through `found`, or LLVM adds about ten instructions to every
search that finds nothing.

**x86-64.** Load with `movdqu` or `vmovdqu`. End an AVX block with `vzeroupper` and clobber all of `ymm0` to `ymm15`, or
`zmm0` to `zmm15` in AVX-512 code, because `vzeroupper` changes them all. Kernels that return through
`SIMD::X86.finish_win64_avx` need that call for Windows unwinding, so keep it.

The AVX2 searches for several bytes, ranges and classes share the macro `return_first_match` in `AVX2/byte-search.cr`. A search gives it the
instructions that classify a vector. The macro also puts the loop at the start of a 64-byte line, which was the best single place on the five
kinds of CPU timed. If you change an instruction before the loop, check the place again.

**AVX in a caller.** LLVM accepts AVX instructions in the `asm` of a method without `@[TargetFeature]`, so a very short
search can sit in its caller (`return_position_to_64` in `src/SIMD/backends/x86/AVX2.cr`, `return_member_position_to_32` in
`AVX2/byte-search.cr`). In code built without AVX, LLVM
ignores a clobber of `ymm0` and gives no error. The caller's floating-point values are then overwritten. List `xmm0`,
`xmm1` and so on for every register the `asm` writes, and all of `ymm0` to `ymm15` as well for callers built with AVX.
Test it with values held in registers during the search, in an optimized build
(`spec/short-byte-scans_spec.cr`), and check that the test fails without the `xmm` clobbers. Leave it out on Windows, because `finish_win64_avx` does not compile without AVX. Give each block a test method of its own, because LLVM keeps values out of the registers that any block in the method lists.

**Features.** Give a kernel `@[TargetFeature]` with every extension it uses, and test the matching `CPU` predicate in the
dispatcher before calling it. LLVM cannot inline such a kernel into its dispatcher, so for very short input a baseline
kernel or AVX in the caller can win.

**Aliasing.** Load all operands of a step before its first store.

[ADDING-AN-OPERATION.md](ADDING-AN-OPERATION.md#2-write-the-kernel) has an annotated NEON loop.

### Generated AVX-512 kernels

The integer compiler lowers AVX-512 through a rewrite pass.
`62`–`65-lower-x86-*.crfrag` emit AVX2 (VEX) asm; `75-EVEX.crfrag` rewrites
VEX-only idioms into EVEX (`vpternlogd`, `vpcmp*` -> `k1` -> `vpmovm2*` with
dead round-trip elimination) and fails the compile if any unmapped VEX-only
mnemonic survives. For generated families, `20-tier-detect.crfrag` decides
which variants to emit, including `_avx512`, `_avx512_ext` (VBMI,
BITALG with VPOPCNTDQ, CD or VBMI2) and `_avx512_vnni`. The `Auto` size policy depends on
the graph. Many stores use an L1-based upper bound, while floating-point
`store_sat` and packed integer stores bypass it.

### Namespace isolation and compile time
- `src/SIMD/core.cr` declares `# :nodoc:` shells for `SIMD::Scalar`, `SIMD::X86`, and `SIMD::ARM`. Because every standalone domain loads `SIMD/core` first, reopening those internal namespaces never leaks implementation details into `crystal docs`.
- `src/SIMD/runtime/validation.cr` houses `SIMD::Validation` (`bytesize_u64`, `regions_overlap?`, `validate_writable!`) plus the shared `packed_byte_count` and `validate_packed_mask!` helpers used by `packed-masks.cr`, `masked-access.cr` and standalone `compress.cr`.
- On x86-64 and AArch64 the three macros on `SIMD::Kernel::Compiler` are opt-in. Load `SIMD/integer-compiler` for `compile`, `SIMD/floating-point-compiler` for `compile_float` or `SIMD/compiler` for both and `compile_family`.

## `.crfrag` Compile-Time Macro Compiler Pipeline

### Why `.crfrag` Fragments Exist

Crystal macros execute as a single lexical expansion unit and cannot share rich mutable compile-time IR hashes across separate macro calls. Putting the entire integer compiler in one file would create a macro of over 5,000 lines, while splitting it into `.cr` files would break `crystal tool format` and `require` globs because individual phases open `{% for %}` / `{% if %}` blocks that later phases close.

Instead, each compiler stub (`src/SIMD/compiler/kernel-compiler.cr`, `src/SIMD/compiler/floating-point-kernel-compiler.cr`, `src/SIMD/compiler/kernel-family.cr`) concatenates ordered `*.crfrag` files at read time with:

```crystal
{{ %w(...).map { |part| read_file("#{__DIR__}/.../#{part.id}.crfrag") }.join("").id }}
```

Crystal sees one contiguous macro definition — character-for-character identical to a single-file macro — while `crystal tool format` and `require` globs ignore `.crfrag` files cleanly.

### Integer, Float & Family Pipelines

#### Integer Pipeline (`src/SIMD/compiler/kernel-compiler.cr` — 26 fragments)

```text
  10-options → 15-desugar (shared) → 18-scan → 20-operation-tables
  ↓
  30-parse-operations → 31-parse-arguments → 32-parse-CSE → 35-linear-fold
  ↓
  40-liveness → 50-hoist-invariants → 52-pressure-estimate → 54-allocate-fixed
  ↓
  60-lower-setup
  ├── AArch64 → 61-lower-NEON
  └── x86-64  → 62-lower-x86-vector → 62b-lower-x86-bit-operations
                → 63-lower-x86-compare-mask → 64-lower-x86-outputs
                → 65-lower-x86-dot-sum
  ↓
  66-lower-finish → 70-region-setup-tail → 72-region-loops → 74-region-folds
  ↓
  75-EVEX → 80-operands (GPR budget and clobbers) → 90-method
```

- **Key passes**:
  - `15-desugar`: Single-source iterative desugarer (max depth 8, 128 steps) shared by all three macros; flat SSA bypasses the worklist.
  - `32-parse-CSE` / `35-linear-fold`: Pure value numbering / algebraic CSE and optional compile-time linear-expression folding (`fold_linear: true`).
  - `50-hoist-invariants` / `52-pressure-estimate` / `54-allocate-fixed`: Packs live scalars and inline literals into a single `_simd_ppar` `StaticArray(UInt64, N)`, hoists shuffle/sign/zero/bias constants, estimates peak register pressure, and reserves fixed reduction accumulators.
  - `70-region-setup-tail` / `72-region-loops` / `74-region-folds`: Build the loop and its tail. A graph without a store that ends in `first_match`, `any_match` or `all_match` tests every one of the first four blocks and leaves at label `7:` or, with AVX-512, `9:`. After those, four blocks share one test (label `2:`) when a register is free and the graph is short. On x86 that starts at eight blocks: up to seven run through the single loop (label `1:`), with a separate test for the last one, because a taken jump costs more there than a block. Label `1:` starts a 64-byte line and label `2:` lies 32 bytes into one. Zen 5 runs `2:` up to 50% slower from the start of a line. When that test finds something, the single loop goes over the same four again to find where. Its last block is the last whole vector of the input. It may overlap the block before, which had no match, so no scalar tail follows. The SSE2 kernel of a graph on 1-byte or 2-byte elements also takes 8 to 15 bytes, with the first and last 8 in one vector (label `5:`). Interleaved and narrow sources keep the scalar tail.
  - `75-EVEX`: Rewrites VEX-only AVX2 idioms into EVEX AVX-512 forms (`vpternlogd`, `vpcmp*` -> `k1` -> `vpmovm2*` with dead round-trip elimination, `vextracti32x4`/`vmovd`/`vmovq` for `zmm16..zmm31`) and fails compilation if any unmapped VEX-only mnemonic survives.

#### Float Pipeline (`src/SIMD/compiler/floating-point-kernel-compiler.cr` — 9 fragments + shared `15-desugar`)

```text
  10-options ──▶ 15-desugar (shared) ──▶ 20-parse (CSE + identities + ISA checks)
       ──▶ 30-liveness ──▶ 40-registers (register vs memory accumulator fallback)
       ──▶ 42-lower-channels ──▶ 45-lower-operations ──▶ 48-lower-outputs
       ──▶ 50-region-tail ──▶ 60-method
```

For [Float32 channels](OPERATIONS.md#interleaved-float32-channels), each
role has one stride. The first live pick loads all needed planes for a
vector chunk. The store consumes all its operands after the reads, so a
matching view can be rearranged in place. NEON uses structure loads and
stores. The x86 kernels transpose four groups per 128-bit segment with
shuffles and unpacks. Interleaved cursors advance by the full physical
chunk, independently of the logical index. Scalar tails index the
original base pointers and preserve the reduction order.

For [half storage](OPERATIONS.md#allowed-mixed-storage-types--converting-loads),
the parser records each source’s format separately from its physical
width. A UInt16 word can be a number, FP16 or BF16. A source role must
keep the same interpretation throughout the graph. Arithmetic and logical
lengths use Float32 elements, while each pointer advances by its storage
width. The [shared bit conversions](../src/SIMD/runtime/half-precision.cr)
serve scalar tails and the ready-made API without making the compiler
import ready-made dispatchers. Only the AVX2 binary16 helper needs F16C.

For NEON maps that use either half format, the compiler processes one
four-lane vector at a time. This leaves at most three conversions for the
scalar tail. The baseline BF16 store uses bit operations. A family with
`store_bf16` also emits a `+bf16` helper. It checks `CPU.arm_bf16?` before
calling the helper, which flushes subnormals to signed zero before
`BFCVTN`. A BF16 load by itself needs no extension.

`sum_float` and `dot_float` use a **128-byte canonical block**. Each input or rounded product at index `i` contributes to `p[i % B]`, where `B = 128 / sizeof(T)` lanes (32 for `Float32`, 16 for `Float64`). AVX-512 can process the remainder with a masked block. Shared Crystal code handles any remaining elements and the pairwise fold. This order gives bit-identical non-NaN results across tiers under the same default floating-point environment. NaN signs and payloads can differ.

In `40-registers`, if holding all `128 / vector_bytes` partial-sum accumulators in registers exceeds the vector register budget, the allocator automatically retries in `"memory"` accumulator mode rather than failing immediately.

#### Family Wrapper Pipeline (`src/SIMD/compiler/kernel-family.cr` — 3 fragments + shared `15-desugar`)

```text
  10-options-infer (validate options, infer element_type)
       ──▶ 15-desugar (shared, so tier detection sees sugar/nested ops)
       ──▶ 20-tier-detect (SSE2/SSE4.1/AVX2/AVX-512/Ext/VNNI/NEON traits & cutoffs)
       ──▶ 30-emit-dispatch (emit per-tier compile calls + checked self.<name>)
```

### Fragment Contracts: What Each Phase Reads and Emits

Every fragment opens with a machine-checked contract header:

```text
# reads: block_stmts, desugar_mode, signed_kind
# emits: ir_stmts
```

- `reads:` names the macro-local variables this fragment consumes that an earlier fragment provides.
- `emits:` names the variables it defines that a later fragment consumes.
- `(none)` is the expected value for the first fragment's `reads:` and the last fragment's `emits:`.
- Long lists wrap onto continuation lines: `#`, two or more spaces, then nothing but comma-separated names.
- Macro parameters are omitted *unless a fragment reassigns them* — `isa` and `element_type` are listed because `10-options` normalizes both, so downstream fragments read the normalized value rather than the caller's argument.

The header sits above the fragment's own prose, separated by a blank line, so it never becomes part of the `macro compile...` doc comment that `crystal docs` publishes.

`node tools/kernel-compiler-fragments.mjs --interfaces` derives both lists instead of trusting them. It scans every `{% ... %}` and `{{ ... }}` body, stripping string, comment and regex literals while *keeping* `#{...}` interpolations (those hold real macro code); it separates assignment targets from right-hand-side reads, so `{% body = body.gsub(...) %}` still counts as reading `body`; it carries the `{% for %}` block stack across fragment boundaries, so a loop variable bound in `60-lower-setup` and consumed in `66-lower-finish` resolves to its binding site; and it attributes each read to the nearest earlier provider, so a fragment only claims an emit that a later fragment actually takes from it.

`--check` then fails when a header is missing, when it omits a derived name, or when a fragment reads a name that nothing earlier defines and the macro signature does not declare. That last case is the point: a misspelled variable is caught at the fragment that misspells it, instead of surfacing as an expansion error hundreds of lines away. Declaring a name the scan cannot find is a *warning*, not an error — the scan is lexical, so it can miss a read behind an unusual spelling, and an over-declared header fails safe.

### Debugging & Validating Fragments (`kernel-compiler-fragments.mjs`)

`tools/kernel-compiler-fragments.mjs` maintains fragment hygiene and maps Crystal macro error line numbers back to source fragments:

- `node tools/kernel-compiler-fragments.mjs --check`: Verifies every listed fragment exists, no unlisted or stray files exist, fragments are in sorted order, end with LF (no CRLF), have balanced `{% ... %}` / `{% end %}` nesting across each compiler, no `*.crfrag` directory exists outside the three compiler folders, every fragment carries a `# reads:` / `# emits:` contract header covering what the scan derives, no fragment reads a name that nothing earlier defines, and every fragment parses. The parse probe wraps each fragment in a macro definition that opens the blocks open where the fragment starts (each `for` with its loop variables, each `if` or `unless` as itself, so an `{% else %}` stays legal) and closes those it leaves open, then runs `crystal tool format` over all the wrappers at once (about 0.1 s). A syntax error inside a `{% %}` or `{{ }}` tag, or a misplaced `{% else %}`/`{% elsif %}`, is reported as `<fragment>.crfrag:<line>, column <n>` before anything is built; a real compile reports it only when a program expands the compiler, as a line of the whole expansion. The Crystal text between tags is not parsed by the probe (the expansion parses it as code), so a compile still catches errors there. `--check` therefore needs `crystal` on the PATH.
- `node tools/kernel-compiler-fragments.mjs --interfaces [integer|float|family]`: Prints each fragment's derived contract (reads, emits, loop bindings left open) and any unresolved read. This is the report to read when `--check` flags header drift, and the data new headers are written from.
- `node tools/kernel-compiler-fragments.mjs --locate integer|float|family LINE`: Translates a Crystal compile error's expanded line number (`"Which expanded to:"`, 1-based from the first fragment) directly to `src/SIMD/.../<frag>.crfrag:<line>`.
- `node tools/kernel-compiler-fragments.mjs --join OUT_DIR`: Writes the concatenated single-file forms of all three compilers into `OUT_DIR` for grepping, reading, or diffing without modifying `src/`. CI's `verify` job publishes the same output as the `joined-compilers` artifact (ubuntu-latest, Crystal latest), so an expanded line number can be looked up without a local checkout. `.vscode/settings.json` maps `*.crfrag` to Crystal for highlighting.
- `node tools/kernel-compiler-fragments.mjs --compare REV`: Compares joined output byte-for-byte against the single-file compiler sources at a pre-split Git revision.

## Runtime CPU Detection & `SIMD_DISABLE_FEATURES` Cascading

`src/SIMD/runtime/CPU.cr` (`SIMD::CPU`) probes hardware **and OS** support once at startup, storing immutable constants `HARDWARE_FEATURES`, `FEATURES` (after `ENV["SIMD_DISABLE_FEATURES"]?`), and `L1D_BYTES` (clamped to `16–256 KiB`; defaults to `64 KiB` on AArch64, `32 KiB` elsewhere).

```text
  Process Startup (src/SIMD/runtime/CPU.cr)
  ┌─────────────────────────────────────────────────────────────────────┐
  │ 1. Hardware + OS Probe -> HARDWARE_FEATURES & L1D_BYTES             │
  │    x86-64:                                                          │
  │      • SSE2 baseline; CPUID(1,0) & CPUID(7,0) -> SSSE3, SSE41,      │
  │        POPCNT, PCLMULQDQ, BMI2, legacy GFNI                         │
  │      • AVX + OSXSAVE + xgetbv(0)&0x6==0x6 -> FMA, F16C, AVX2,       │
  │        VPCLMULQDQ, CPUID(7,1) AVXVNNI                               │
  │      • AVX2 + BMI1 + AVX512(F/DQ/BW/VL) + OS ZMM state              │
  │        (xgetbv&0xE6==0xE6 or macOS sysctl hw.optional.avx512f==1)   │
  │        -> AVX512, AVX512VNNI, AVX512VBMI, AVX512POPCNT              │
  │        (BITALG+VPOPCNTDQ), AVX512CD, AVX512VBMI2, AVX512BF16,       │
  │        AVX512FP16                                                   │
  │      • L1d: CPUID leaf 4 (Intel) / 0x8000001D (AMD)                 │
  │    AArch64:                                                         │
  │      • NEON baseline; Linux getauxval(AT_HWCAP/2), macOS            │
  │        sysctlbyname("hw.optional.arm.FEAT_*") or Windows            │
  │        IsProcessorFeaturePresent(PF_ARM_*) -> PMULL, DOTPROD,       │
  │        I8MM, FP16, BF16, SME, SME_F64F64, SME2 (+ SVE/SVE2 on Linux │
  │        and Windows)                                                 │
  │      • L1d: /sys/devices/system/cpu/cpu0/cache (Linux) or           │
  │        hw.l1dcachesize (macOS)                                      │
  └───────────────────────────────┬─────────────────────────────────────┘
                                  ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │ 2. Monotonic Masking (ENV["SIMD_DISABLE_FEATURES"]?) -> FEATURES    │
  │    (Can only clear bits; unknown token raises ArgumentError)        │
  │                                                                     │
  │    all ──▶ Feature::None                                            │
  │    sse2 ──▶ clears SSE2, SSSE3, SSE41, AVX2, FMA, F16C, PCLMULQDQ,  │
  │             VPCLMULQDQ, GFNI, AVXVNNI, all AVX512*                  │
  │             (preserves independent GPR features: POPCNT, BMI2)      │
  │    ssse3 ──▶ clears SSSE3, SSE41 (does NOT cascade to AVX2/AVX512)  │
  │    avx2  ──▶ clears AVX2, FMA, AVXVNNI, VPCLMULQDQ, all AVX512*     │
  │    fma   ──▶ clears FMA, all AVX512* (AVX-512F implies FMA3)        │
  │    avx512 ─▶ clears AVX512 + VNNI/VBMI/POPCNT/CD/VBMI2/BF16/FP16    │
  │    pclmulqdq ─▶ clears PCLMULQDQ, VPCLMULQDQ                        │
  │    neon  ──▶ clears NEON, DOTPROD, I8MM, SVE, SVE2, PMULL, FP16,    │
  │              BF16, SME, SME_F64F64, SME2                            │
  │    sve   ──▶ clears SVE, SVE2                                       │
  │    sme   ──▶ clears SME, SME_F64F64, SME2                           │
  └───────────────────────────────┬─────────────────────────────────────┘
                                  ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │ 3. Runtime Dispatch (CPU.resolve, CPU.tier & each dispatcher)       │
  │    • Explicit request -> validate! -> eligible kernel <= tier       │
  │    • Backend::Auto    -> size & L1d thresholds + CPU.* predicates   │
  └─────────────────────────────────────────────────────────────────────┘
```

An explicit backend sets a tier ceiling. Several tiers can share a dispatch branch.
For example, `Backend#family` maps `SSE41` to `SSE2`, `AVX512` to `AVX2` and
`SVE` to `NEON`. Within a family, the original request and available features
determine which kernels are eligible. The [dispatch trace](PLAN.md#d8-dispatch-trace)
reports the selected kernel at each selection point reached.

SME availability has two parts. The feature bits describe CPU and OS
support after masking. Each call that could use ZA also checks the
calling thread’s [pending save](API.md#sme-caller-state). When a caller
has left ZA dormant, dispatch uses the ordinary NEON tier, including
eligible DotProd or I8MM helpers. It leaves the save block untouched.
Matrix kernels read the thread’s current streaming vector length with
`rdsvl`. The process-wide feature cache stores neither thread property.

GEMM and GEMV share [block and row iterators](../src/SIMD/runtime/matrix-loops.cr).
They advance by the active extent and test the remaining length before
processing a group. The [endpoint test](../tools/check-matrix-endpoints.cr)
starts these iterators near `Int32::MAX` in its own binary. It uses sparse
mappings to exercise the dispatchers and final stores with bounded memory.

## ABI, Register Allocation & Memory Safety

### x86-64 ABI, Win64 `xmm6..xmm15`, and `vzeroupper`

- **Target-feature isolation.** Checked dispatchers gate optional `@[TargetFeature(...)]` methods on runtime support. Callers of direct compiler kernels must perform those checks themselves.
- **Unaligned-safe SSE2**: SSE2 kernels use `movdqu`/`movups`/`movupd` rather than alignment-trapping memory operands.
- **`vzeroupper` & clobbers**: Generated AVX2 and AVX-512 vector loops end with `vzeroupper` before returning to avoid AVX-SSE transition penalties. The integer and float emitters declare `ymm0..ymm15` / `zmm0..zmm15` in the asm clobber list (plus any used `zmm16..zmm31` and opmasks `k1..k3`, `"cc"`, `"memory"`).
- **Win64 callee-saved vector registers (`xmm6..xmm15`).** Explicit clobbers let LLVM preserve the low 128 bits. `SIMD::X86.finish_win64_avx` makes cleanup visible to LLVM so it can avoid inserting a late `vzeroupper` inside a restricted epilogue. CI scans cross-compiled x64 spec objects for epilogue violations. The separate `native-win64` job checks unwind records and caller recovery on selected probes. `--no-codegen` checks only compilation through semantic analysis.
- **AVX-512 32-register pool**: `:avx512` expands `nregs` from `16` to `32` (`zmm0..zmm31`). Setting `SIMD_TEST_HIGH_REGISTERS=1` at compile time rotates generated vector register numbers `r -> (r + 16) % 32` in the integer `75-EVEX.crfrag` and float `50-region-tail.crfrag` passes to exercise EVEX encodings on `zmm16..zmm31`.
- **Earlyclobber & GPR budgets**: All output GPRs written before inputs are fully consumed use `"=&r"`. The integer `80-operands.crfrag` and float `50-region-tail.crfrag` passes reject graphs exceeding 14 GPR operands on Darwin x86-64, 15 on other x86-64 targets or 26 on AArch64. A float graph can also read at most 12 source slices on x86-64 or 20 on NEON, counting all scalar parameters together as one.

### AArch64 NEON Bank-Aware 32-Register Allocator

Under AAPCS64, `v0..v7` and `v16..v31` are caller-saved, while `v8..v15` are callee-saved (low 64 bits `d8..d15`). At the same time, multi-register NEON instructions (`tbl` for 64-byte `lookup64`, `ld2`/`ld3`/`ld4` for `load_lane`, and `st2`/`st3`/`st4` for `store_lanes`) require **physically consecutive** register numbers (e.g., `{v16.16b, v17.16b, v18.16b, v19.16b}`).

Both `50-hoist-invariants.crfrag` / `60-lower-setup.crfrag` (integer) and `40-registers.crfrag` (float) implement a bank-aware 32-register allocation order:

```text
  Allocation preference order (reg_order):
    Bank 1 (caller-saved):  v0..v7    (8 regs)   ─┐ 24 caller-saved regs
    Bank 2 (caller-saved):  v16..v31  (16 regs)  ─┘ (zero callee-save spill)
    Bank 3 (callee-saved):  v8..v15   (8 regs)      last choice for a free register or tuple
```

- Single-register allocations scan `reg_order` (`[0..7] -> [16..31] -> [8..15]`), keeping typical kernels completely off callee-saved `v8..v15`.
- Multi-register NEON allocations (`lookup64`, `load_lane`, `store_lanes`) search `neon_banks = [{0, 7}, {16, 31}, {8, 15}]` in order so a contiguous `k`-register tuple **never straddles a bank boundary** (`7 -> 16` or `31 -> 8`).
- When a high-pressure compiled kernel spills into `v8..v15`, those registers appear in the inline-asm clobber list so LLVM emits `stp`/`str` saves for `d8..d15`. CI inspects the ARM64 numeric probe for unsaved uses of `v8..v15`.

### Pre-Write Atomic Validation

Checked ready-made operations and the dispatcher generated by `compile_family`
check backend support and applicable buffer constraints before writing
(`src/SIMD/runtime/family-validation.cr`, `src/SIMD/runtime/validation.cr`).
Length rules depend on the operation. For example, `equal_bytes?` returns
`false` for unequal lengths.

- `SIMD::CPU.validate!(backend)` rejects unsupported explicit backends even on empty slices.
- `validate_writable!(dst)` / `check_destination!` enforce Crystal's `Slice#read_only?` before raw pointer writes.
- `regions_overlap?` uses `UInt64` byte-size arithmetic (`bytesize_u64`) to prevent 32-bit overflow. Generated family validators reject partial source/destination overlap, cross-width overlap, and overlapping multi-destinations while permitting exact same-width in-place aliasing (and same-lane-count interleaved in-place transforms).
- `validate_packed_family_buffers!` verifies exact `ceil(n / 8)` byte length and rejects any source/destination overlap on packed bitmask outputs.

Preflight errors leave the destination unchanged. Base64 checks capacity
before decoding, but an invalid character discovered later can leave partial
output. JSON indexing can likewise fail mid-stream on malformed input or
insufficient capacity. Destination contents are unspecified on these late errors.

Kernels generated by `compile` and `compile_float` and tier helpers exposed by
`private_kernels: false` are unchecked. Direct callers must ensure CPU and OS
support, correct buffer lengths, writable destinations and valid aliasing.

## Multi-Layer Verification Strategy

A full local run of `tools/verify-checkpoint.mjs` requires Linux x86-64 for the guard binaries. The release matrix builds with `--mcpu x86-64`. Use `--list` to see the gates, `--only NAMES` to run a subset with dependencies or `--except NAMES` to omit gates. A group name such as `release` matches every step in it. `--release-shard K/N` keeps every N-th release mask starting at K. In `.github/workflows/CI.yml`, the `checkpoint` jobs run the same script on `ubuntu-latest`, one shard per runner.

CI runs the `avx512` job on branch pushes except `bench/**`, on pull requests from forks and on manual runs. Each part checks its `ubuntu-latest` runner against the workflow's `NEEDED` feature list.

- **All listed features.** The part runs natively.
- **All but AVX512-FP16** (Zen 4 and 5): the part runs natively. The regular release and debug shards also run their `--fp16` subset under Intel SDE (the Software Development Emulator) emulating Sapphire Rapids.
- **Any other runner:** the part runs under SDE.

Under SDE the job first checks that `SIMD::CPU.features` lists every one of those extensions, so the specs cannot pass on lower tiers unnoticed. The spec parts set `SIMD_SKIP_COMPILE_PROBES=1` and use `tools/AVX-512-specs.mjs` to select top-level spec files mentioning AVX-512, as `tools/remote-check.mjs avx512` does.

- Two release shards split the list.
- One release run sets `SIMD_TEST_HIGH_REGISTERS=1`. Its `--compiler` filter keeps files in that list whose text contains `SIMD/compiler`.
- Two debug shards split the list.

Under SDE a part leaves out the examples tagged `no-avx512-children` (`--tag '~no-avx512-children'`). Each starts child processes that need no AVX-512: the spec binary under masks that remove all of it, the compiler, or a probe of AArch64 features. SDE emulates every child too, and starting a debug part's binary takes it 18-38 s, so these few examples cost more than the rest of a part. A part run natively, and the `verify` jobs, still run them. Tag such an example only when none of its children needs AVX-512; one whose masks leave some of AVX-512 on (`avx512vnni`, `popcnt`) tests something only an AVX-512 CPU can, emulated or not.

A separate part runs the guards. When emulation is needed, `SIMD_GUARD_EXEC="sde64 -spr --"` runs the guard binaries under SDE after a native build. CI's `checkpoint` job splits the whole-suite release mask matrix across two runners. Use `tools/remote-check.mjs` to run checkpoint gates remotely or to check AVX-512 on real hardware. SDE results establish emulated coverage only.

CI's `sve` job ([PLAN.md](PLAN.md) D12) checks that QEMU exposes SVE, SVE2, SME, SME_F64F64 and SME2. It runs the release suite natively when the ARM64 runner has SVE, otherwise under QEMU at 128 bits. It also runs release at 256, 512 and 2048 bits and debug at 2048 under QEMU, with compile probes skipped. At 512 bits it repeats the explicit-tier oracle under the `sve2` and `sve` masks. The Linux `native-arm64` job runs the suite, the conformance probes, `tools/run-NEON-guards.mjs` and `tools/run-numeric-guards.mjs` natively. The `sve` job sets `SIMD_GUARD_EXEC` to the QEMU command at each emulated length.

The `sve` release run also exercises same-thread streaming length changes,
caller ZA preservation, recovery and matrix endpoints under QEMU. The
`avx512` job checks the x86 endpoints natively or under Intel SDE.
[The local SVE runner](../tools/SVE-spec.sh) builds once and runs the
requested SVE lengths in parallel. Set `SIMD_SVE_SERIAL=1` for sequential
runs or `SIMD_SME_VL` to fix the independent streaming length in bits.

`tools/remote-check.mjs` runs named checks (`avx512`, `spec:FILE[,FILE]`, `suite`, `checkpoint[:NAMES]`, and `bench:FILE`, whose output the report carries) on a machine with hardware the developer's host lacks, chiefly a real AVX-512 CPU. It records the commit (the Git dirty flag covers tracked changes only), host, toolchain and `SIMD::CPU.features`, then prints one Markdown report, with failure excerpts, to paste back. `--release` builds the `avx512`, `spec:` and `suite` checks in release. A skipped check such as `checkpoint` off x86-64 prevents a pass. The report gives `BLOCKED` (exit 2) if Crystal is missing or no check passed or failed. Otherwise any failure gives `FAIL` (1), passes with skips give `INCOMPLETE` (3), and the report gives `PASS` (0) only when all requested checks pass.

`.github/workflows/benchmark.yml` runs the `bench:` checks for `tools/benchmark-automatic-routing.cr` and `tools/benchmark-versus-autovectorization.cr` on four x86-64 GitHub runners, whose CPUs vary (some have AVX-512), and puts each report in the run summary; start it by hand or by pushing a `bench/**` branch, which `CI.yml` skips.

`tools/Rosetta-x86.sh` runs any command on an Apple-silicon Mac with `crystal` replaced by the same compiler running as x86-64 under Rosetta 2 (`CC="cc -arch x86_64"`, so links and the specs' own nested builds target x86-64; `ROSETTA_ADVERTISE_AVX=1`, without which Rosetta's CPUID stops at SSE4.2). The x86-64 code then builds and runs on the developer's host up to AVX2, with FMA, F16C, BMI2 and PCLMULQDQ; Rosetta offers no AVX-512, GFNI, VPCLMULQDQ or AVX-VNNI. `tools/Rosetta-spec.sh` runs `crystal spec` that way, or with `SIMD_ROSETTA_MASKS` builds the specs once and runs the binary under each feature mask at once (masks are read at run time), and reports the failures listed in `tools/Rosetta-known.txt` as known: Rosetta translation defects, each confirmed passing on native x86-64 and reproduced by a program under `tools/probes/Rosetta/`. The guarded specs run there (their `PROT_NONE` pages work on any Unix); the standalone guard runners require Linux. Rosetta results are development evidence; CI and `tools/remote-check.mjs` decide.

| Verification Layer                    | Mechanism / Tool                                                                                                                                                                                                                                                                                                                                                                                              | What It Catches                                                                                                               |
| ------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------- |
| **Fragment & Format Hygiene**         | `node tools/kernel-compiler-fragments.mjs --check`, `shards check`, `crystal tool format --check src spec tools examples`                                                                                                                                                                                                                                                                                                             | Missing/unlisted `.crfrag` files, unbalanced macro `{% end %}` nesting, formatting drift, use of `import.meta.dirname` in `.mjs` tools (incompatible with Node 18).              |
| **20 `SIMD_DISABLE_FEATURES` Masks**  | `tools/verify-checkpoint.mjs` builds the release spec binary once per run or shard (`release:build`), then runs one step per selected mask (`release:unmasked`, `release:avx2`, ...) with `SIMD_SKIP_COMPILE_PROBES=1`. The debug suite in `tools/verify.sh` runs the compile probes. The full release matrix covers 20 settings (`""`, `avx512`, `vnni`, `avx512vnni`, `avx2`, `sse41,avx2`, `ssse3,avx2`, `sse2`, `popcnt,avx2`, `sse41,popcnt,avx2`, `popcnt`, `fma`, `vbmi`, `vpopcnt`, `vbmi,vpopcnt`, `bmi2,avx512cd,avx512vbmi2`, `vpclmulqdq,gfni,avx512vbmi`, `pclmulqdq,gfni,avx2,ssse3`, `avx512bf16,avx512fp16,avx512vpopcntdq`, `f16c,fma,avx2,ssse3,popcnt`) | Mis-gated ISA dispatch, `SIGILL` on older CPUs, fallback divergence from scalar reference oracles.                            |
| **Register Poisoning**                | `spec/support/register-poison.cr` (`poison_xmm` / `poison_ymm` / `poison_zmm` fill `xmm0..xmm15`, `ymm0..ymm15`, or `zmm0..zmm31` + `k1..k7` with all-ones / NaN without `vzeroupper` before kernel calls)                                                                                                                                                                                                                                  | Uninitialized register reads, stale upper lanes, missing opmask initialization, broken `zmm16..zmm31` clobbers.               |
| **High-Register EVEX Stress**         | `SIMD_TEST_HIGH_REGISTERS=1` (shifts generated AVX-512 vector register numbers by `+16 mod 32`)                                                                                                                                                                                                                                                                                                                                   | VEX-only instructions accidentally emitted on `zmm16..zmm31` where only EVEX is legal.                                        |
| **`PROT_NONE` Guard Pages**           | `mmap` + `PROT_NONE` pages at the tested edge of each guarded slice (`tools/byte-scan-guard-pages.cr`, `tools/compiler-guard-pages.cr`, `tools/NEON-guard-pages.cr`, `tools/bit-operations-guard-pages.cr`, `tools/encoding-guard-pages.cr`, `tools/numeric-guard-pages.cr`); each runs `Auto` and every explicit backend the CPU accepts, as the guarded specs do with `explicit_backends` (`spec/spec-helper.cr`); CI also runs the x86-64 runners on AVX-512, natively or under Intel SDE, and the AArch64 runners natively and under QEMU at 256, 512 and 2048 bits (also 128 if native SVE is unavailable) | Reads or writes crossing a guarded edge (including unaligned and masked tails).                          |
| **Macro & Randomized DAG Fuzzers**    | 80-graph static macro fuzzer (`tools/fuzz-macro-graphs.cr --seed 42`) + 24-graph randomized DAG fuzzer (`tools/fuzz-random-DAGs.mjs`, normal & `--high-registers`)                                                                                                                                                                                                                                            | Register-allocator bugs, CSE/linear-fold semantic drift, backend disagreement across random graph topologies and edge values. |
| **Inline-asm Clobber Hygiene**       | `tools/check-vzeroupper-clobbers.py` (CI step "Check x86 vzeroupper and ymm clobbers"), over every `.cr` file under `src/SIMD/backends/x86`, tier folders included. Success reports counts of files and asm blocks | A `vzeroupper` block that omits `ymm0..ymm15` or `zmm0..zmm15` clobbers, or a `%ymm` block that clobbers only `xmmN`. |
| **Pure-Move Proofs**                  | `tools/x86-backend-layout.cr --check DOMAIN [--base REV]` (partition proof: every item of the old file in exactly one new file, in order, each byte-identical or re-spaced by `crystal tool format` with the same syntax tree; placement by tier; no `flag?` or file-dependent token in a tier file; no duplicate signature; macros defined before use), `--lint` in `tools/verify.sh`, and `node tools/IR-identity.mjs COMMIT` (release x86-64 LLVM IR of the whole spec suite at the commit and its parent, built at one path, compared byte for byte) | A code move that changes, drops, duplicates or reorders code, or puts a kernel in the wrong tier folder. Identical IR covers one compiler, target and flag set, and only the methods the specs instantiate. |
| **Explicit-Tier Oracle**              | `spec/explicit-tier_spec.cr`: for each covered operation, a ladder of its kernels written from its documented policy (never from the dispatch code); `SIMD::CPU.capture_dispatch` records the call's dispatch events, which must name the kernel the ladder predicts for that length, backend and CPU, and nothing above the requested tier | An explicit backend running a kernel above its tier (in the call or any helper), a regression to a lower tier, a kernel name with no tier, Scalar running a kernel. |
| **Disassembly & Cross-OS ABI Audits** | `llvm-objdump` checks in `.github/workflows/CI.yml` (Zen 4 zero memory-dest `vpcompress`, half-precision, math and distance instructions on x86-64 and ARM64 + unsaved `v8..v15` check) plus `tools/check-Win64-epilogues.py`, native Windows unwind probes and Win64 `--no-codegen` target checks                                                                                                                                                                                                                 | Accidental LLVM regressions, Zen 4 slow-path instructions, Win64/AAPCS64 callee-saved register violations.                    |
| **Native Multi-OS & Multi-Arch CI**   | `.github/workflows/CI.yml`: `verify` (`ubuntu-latest` × Crystal `1.20.0`/`latest`; the hardware varies per job, sometimes with AVX-512), `native-arm64` (`ubuntu-24.04-arm` × `1.20.0`/`latest`; native ARM64 with DotProd/I8MM/PMULL/FP16/BF16/NEON masks), `native-win64` (`windows-2025`, unwind probes, generated family, `byte-scan-positions`, `byte-set` and the specs from `spec/compiler-AVX-512_spec.cr` onward in `tools/spec-partitions.txt`), `native-win-arm64` (`windows-11-arm`: the suite natively, with the features `IsProcessorFeaturePresent` reports, and the numeric ARM64 probe under each mask), `checkpoint` (`ubuntu-latest`, `tools/verify-checkpoint.mjs` sharded across four runners: two halves of the release masks, `debug`, and every other gate except `verify`, which the `verify` job runs), `avx512` (`ubuntu-latest`, natively where the runner has every feature in `NEEDED`, or all but AVX512-FP16 (whose specs then run under Intel SDE `-spr`), else wholly under SDE: the AVX-512 specs in release in two shards, release with `SIMD_TEST_HIGH_REGISTERS=1` with the `--compiler` filter, and debug in two shards, and the guard runners); a newer push to a branch cancels the run in progress, and same-repository pull requests skip these jobs. `.github/workflows/macOS.yml`, also daily: `verify` and `native-arm64` with the same steps (`verify.yml` and `native-ARM64.yml`, which both workflows call) on `macos-15` with Homebrew's Crystal, because the official macOS build's LLVM 15 cannot build for AArch64, and `native-x64` (`macos-26-intel` on the official Crystal and its LLVM 15, three runners splitting every spec file and exercising the sysctl AVX-512 detection path). It is apart because GitHub often has no free Mac, gives the job up and marks the run as failed | Real hardware & OS behavior across Linux, macOS (Apple Silicon & Intel), and Windows (x86-64 & ARM64).                        |
| **Fresh Consumer & Granular Imports** | `tools/verify-consumer.sh` + standalone `--no-codegen` checks for every domain entrypoint                                                                                                                                                                                                                                                                                                                     | Accidental coupling between standalone domains or compiler leakage into `require "SIMD"`.                                     |
