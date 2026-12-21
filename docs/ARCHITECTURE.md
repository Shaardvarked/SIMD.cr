# Architecture (`crystal-simd-native`)

`crystal-simd-native` is a pure-Crystal SIMD shard built directly on inline assembly (`asm(...)`) and `@[TargetFeature]` — with no C libraries, no FFI, and no runtime dependencies. For the complete compiler DSL catalog and tier-routing rules, see [OPS.md](OPS.md).

## Table of Contents

1. [Modular `require` Dependency Graph](#modular-require-dependency-graph)
2. [`.crfrag` Compile-Time Macro Compiler Pipeline](#crfrag-compile-time-macro-compiler-pipeline)
   - [Why `.crfrag` Fragments Exist](#why-crfrag-fragments-exist)
   - [Integer, Float & Family Pipelines](#integer-float--family-pipelines)
   - [Fragment Contracts: What Each Phase Reads and Emits](#fragment-contracts-what-each-phase-reads-and-emits)
   - [Debugging & Validating Fragments (`kernel_compiler_fragments.mjs`)](#debugging--validating-fragments-kernel_compiler_fragmentsmjs)
3. [Runtime CPU Detection & `SIMD_DISABLE_FEATURES` Cascading](#runtime-cpu-detection--simd_disable_features-cascading)
4. [ABI, Register Allocation & Memory Safety](#abi-register-allocation--memory-safety)
   - [x86-64 ABI, Win64 `xmm6..xmm15`, and `vzeroupper`](#x86-64-abi-win64-xmm6xmm15-and-vzeroupper)
   - [AArch64 NEON Bank-Aware 32-Register Allocator](#aarch64-neon-bank-aware-32-register-allocator)
   - [Pre-Write Atomic Validation](#pre-write-atomic-validation)
5. [Multi-Layer Verification Strategy](#multi-layer-verification-strategy)

## Modular `require` Dependency Graph

The shard is organized around a tiny zero-kernel core (`src/simd/core.cr`), independent standalone domain entrypoints, an isolated opt-in macro compiler (`src/simd/compiler.cr`), and a 100% backward-compatible umbrella (`src/simd.cr`).

```text
                       +--------------------------------------+
                       |          src/simd/core.cr            |
                       | VERSION, Backend, ByteClass,         |
                       | # :nodoc: shells (Scalar/X86/ARM)    |
                       | ├── ./runtime/cpu (CPUID/auxv/sysctl)|
                       | └── ./runtime/validation (overlap/RO)|
                       +------------------+-------------------+
                                          |
          +-------------------------------+-------------------------------+
          |                               |                               |
          v                               v                               v
+-------------------+         +-----------------------+         +-------------------+
| Standalone Domain |         |    src/simd.cr        |         | src/simd/         |
| Entrypoints       |         |   (Umbrella API)      |         |   compiler.cr     |
| (import a la      |         |                       |         | (Opt-in DSL; NOT  |
|  carte, no full   |         |  ├── scalar + scalar/*|         |  loaded by        |
|  shard compile):  |         |  ├── x86/* or arm/*   |         |  require "simd")  |
|  • compress.cr    |         |  ├── ops/numeric,     |         |  ├── int_compiler |
|  • clmul.cr       |         |  │   byte_search,     |         |  ├── float_       |
|  • utf8.cr        |         |  │   shift_reduce,    |         |  │   compiler     |
|  • base64.cr      |         |  │   lookup, logical, |         |  │   (each loads  |
|  • json.cr ──┐    |         |  │   predicates, ...  |         |  │   core and a   |
|  • half_float│    |         |  └── requires all     |         |  │   compiler/*)  |
|  • math.cr   │    |         |      standalone       |         |  ├── compiler/    |
|  • distances │    |         |      domains          |         |  │   kernel_family|
|  • complex.cr│    |         +-----------------------+         |  └── x86/generated|
|  (json ->    v    |                                           |      _composition |
|   utf8 + clmul)   |  Each standalone domain loads its own     +-------------------+
|  (each loads      |  arch-guarded x86/<name>.cr (on x86_64)
|   x86/* or        |  or arm/neon/<name>.cr (on aarch64).
|   arm/neon/*)     |
+-------------------+
```

### Standalone Domain Arch-Guarded Backend Layout

Both Track 3 (`clmul.cr`, `utf8.cr`, `base64.cr`, `json.cr`) and Track 4 (`half_float.cr`, `math.cr`, `distances.cr`, `complex.cr`) — as well as `compress.cr` — follow the same arch-guarded split, loading only the active architecture's backend via `{% if flag?(:x86_64) %}` / `{% elsif flag?(:aarch64) %}`:

| Domain Entrypoint        | Track   | x86-64 Backend                        | AArch64 Backend                            |
| ------------------------ | ------- | ------------------------------------- | ------------------------------------------ |
| `src/simd/compress.cr`   | Track 2 | `src/simd/backends/x86/compress.cr`   | `src/simd/backends/arm/neon/compress.cr`   |
| `src/simd/clmul.cr`      | Track 3 | `src/simd/backends/x86/clmul.cr`      | `src/simd/backends/arm/neon/clmul.cr`      |
| `src/simd/utf8.cr`       | Track 3 | `src/simd/backends/x86/utf8.cr`       | `src/simd/backends/arm/neon/utf8.cr`       |
| `src/simd/base64.cr`     | Track 3 | `src/simd/backends/x86/base64.cr`     | `src/simd/backends/arm/neon/base64.cr`     |
| `src/simd/json.cr`       | Track 3 | `src/simd/backends/x86/json.cr`       | `src/simd/backends/arm/neon/json.cr`       |
| `src/simd/half_float.cr` | Track 4 | `src/simd/backends/x86/half_float.cr` | `src/simd/backends/arm/neon/half_float.cr` |
| `src/simd/math.cr`       | Track 4 | `src/simd/backends/x86/math.cr`       | `src/simd/backends/arm/neon/math.cr`       |
| `src/simd/distances.cr`  | Track 4 | `src/simd/backends/x86/distances.cr`  | `src/simd/backends/arm/neon/distances.cr`  |
| `src/simd/complex.cr`    | Track 4 | `src/simd/backends/x86/complex.cr`    | `src/simd/backends/arm/neon/complex.cr`    |

### Backend Directory Layout: Where Each ISA Tier Lives

The three backend trees are organized differently because they carry different
numbers of tiers per file:

| Path | Organized by | Contents |
| --- | --- | --- |
| `backends/scalar.cr` + `backends/scalar/<area>.cr` | feature area | Trusted, architecture-independent reference oracle (`numeric.cr`, `byte_search.cr`); `scalar.cr` holds the core module. Every differential test compares against this. |
| `backends/arm/neon.cr` + `backends/arm/neon/<domain>.cr` | domain | AArch64's NEON family; the folder *is* the family. Optional extensions are method-level `@[TargetFeature]` tiers inside the domain files: PMULL (`+aes`) in `clmul.cr`, BF16 (`+bf16`) in `half_float.cr`, DotProd/I8MM (`+dotprod`/`+i8mm`) in `quant.cr`. `neon.cr` holds the shared helpers. |
| `backends/arm/sme/<domain>.cr` | extension, then domain | AArch64's SME kernels, an extension of NEON's tier ([PLAN.md](PLAN.md) D4) kept apart because they run in streaming mode, where NEON instructions are illegal on CPUs without FEAT_SME_FA64: `@[TargetFeature("+sme")]` and `("+sme2")` kernels in their own modules (`SIMD::ARM::SMELinAlg`, `SIMD::ARM::SMEQuant`, `SIMD::ARM::SMEDistances`). `linalg.cr` (gemm's f32 and f64 panels), `quant.cr` (`gemv_u8_i8_i32`, `dot_u8_i8` and `dot_i8_i8` on SME2) and `distances.cr` (`dot_f32` and `dot_f64` on SME2) so far. |
| `backends/arm/sve/<domain>.cr` | tier, then domain | AArch64's SVE tier ([PLAN.md](PLAN.md) D12): vector-length-agnostic `@[TargetFeature("+sve")]` (or `"+sve2"`) kernels that reopen the domain module, like `x86/avx512/`; no `sve.cr` beside it. `math.cr` (`exp_f32`) and `byte_search.cr` (SVE2 `MATCH` for `find_any2`, `find_any3` and `find_any_of`, in `SIMD::ARM::SVE`, as Track 1's NEON kernels are in `SIMD::ARM::NEON`). |
| `backends/x86/sse2.cr` + `backends/x86/sse2/<area>.cr` | feature area | Track 1 SSE2 kernels (`numeric.cr`, `byte_search.cr`); `sse2.cr` holds the shared module. |
| `backends/x86/avx2.cr` + `backends/x86/avx2/<area>.cr` | feature area | Track 1 AVX2 kernels (`numeric.cr`, `byte_search.cr`, `short_byte_search.cr`). |
| `backends/x86/<domain>.cr` (12 files) | domain | Tracks 2–4: `base64`, `clmul`, `complex`, `compress`, `distances`, `half_float`, `json`, `linalg`, `math`, `norm`, `quant`, `utf8`. Each opens one `SIMD::X86::<Domain>` module (`SIMD::Math` for math, `SIMD::HalfFloatDetail` for half_float). A domain not yet split by tier holds its SSE2/SSSE3/SSE4.1/AVX2/AVX-512 kernels side by side; a split domain keeps here its constants, the macros they use and helpers several tiers share. |
| `backends/x86/{sse2,avx2,avx512}/<domain>.cr` | tier, then domain | The kernels of each of the 12 domains (`base64`, `json`, `utf8`, `math`, `half_float`, `distances`, `linalg`, `norm`, `compress`, `complex`, `quant`, `clmul`) split by tier, reopening the same module: `sse2/` tiers 1–2 (SSE2, SSSE3, SSE4.1, legacy PCLMULQDQ/GFNI), `avx2/` tier 3 (VEX: AVX2, FMA, F16C, AVX-VNNI), `avx512/` tier 4 (any AVX-512 feature). `tools/x86_backend_layout.cr` places each item and proves each split a pure move (see Multi-Layer Verification). |
| `backends/x86/<feature-area>.cr` (16 files) | feature area, tiers inside | Track 1 extensions that reopen `SIMD::X86::SSE2`/`SSSE3`/`SSE41`/`AVX2` directly: `shift_reduce`, `predicates`, `packed_codec`, `packed_integer`, `packed_masks`, `packed_selection`, `logical`, `lookup`, `ordered_extrema`, `range_arithmetic`, `variable_shift`, `integer_helpers`, `extended_integer`, `float_extensions`, `composition`, `generated_composition`. |

One convention holds across all three trees: a tier's shared base module file
sits **beside** its folder, never inside it — `scalar.cr`/`scalar/`,
`arm/neon.cr`/`arm/neon/`, `x86/sse2.cr`/`x86/sse2/`, `x86/avx2.cr`/`x86/avx2/`.
Crystal resolves `require "./backends/scalar"` to the file, so the base module
and its folder never collide.

**AVX-512 has a directory but no base module.** `x86/avx512/` holds the
AVX-512 kernels of the 12 domains, plus `byte_search.cr` and `numeric.cr`,
which define `SIMD::X86::AVX512` for Track 1's scans and arithmetic. It
has no `avx512.cr` beside it. For the domains, AVX-512 is a *method-level* tier:
`@[TargetFeature("+avx512...")]` methods in each domain's own module, named
with an `_avx512` suffix (`SIMD::X86::Compress.compress_8_avx512`,
`SIMD::X86::CLMUL.crc32c_avx512`, `SIMD::X86::Complex.mul_f32_avx512`). Each
feature string names the sub-extensions its kernel needs
(`+avx512f,+avx512bw,+avx512dq,+avx512vl,+fma`,
`+avx512vbmi2,+popcnt`, `+avx512vnni`, `+vpclmulqdq`, `+avx512bf16`,
`+avx512fp16`, `+gfni`, ...). Call sites gate them with the matching
`SIMD::CPU.avx512?` / `avx512_vbmi2?` / `avx512_bf16?` predicate. Every
dispatcher now runs them for `Auto` and explicit `AVX512` alike, since every
ready-made domain runs per-call tiers ([PLAN.md](PLAN.md) Phase B, B3 to B14);
before Phase B most gated them inside their `when .auto?` branch, so explicit
`AVX512` ran AVX2's kernels.

**Half-precision binary dispatch.** In [half_float.cr](../src/simd/half_float.cr),
`HalfFloatDetail.define_binary_dispatch` expands once per format. The public
methods, trace helpers and tier selectors use the names in `BINARY_OPS`.
The x86 selectors keep FP16's F16C requirements and BF16's SSE2 fallback
separate. Both formats use baseline NEON on Arm64. The handwritten scalar
loops supply an independent arithmetic reference.

**Complex multiplication.** In [complex.cr](../src/simd/complex.cr),
`define_complex_product` generates the public method, trace helper and
tier selector for each operation and precision. The caller supplies the
method name and float type. Selection starts at one complex value. Each
kernel owns its scalar tail and the order of its arithmetic.

**Track 1 has AVX-512 for four byte scans and the common elementwise
operations.** `find_byte`, `count_byte`, `first_non_ascii` and
`first_mismatch` have AVX-512 kernels (`backends/x86/avx512/byte_search.cr`,
`SIMD::X86::AVX512`), which their AVX2 branch runs for explicit `AVX512` at
every length and for `Auto` from `SIMD::AVX512_SCAN_MIN` bytes, on a CPU with
AVX-512. Wrapping `add`/`sub`, `bit_and`/`bit_or`/`bit_xor`, the 8- and 16-bit
saturating `add`/`sub` and `min`/`max`, 16-bit `mul` and float
`add`/`sub`/`mul`/`div` have AVX-512 kernels too
(`backends/x86/avx512/numeric.cr`). Their dispatchers choose with
`CPU.resolve_wide_inline`. These kernels require AVX-512, AVX2, BMI2 and
POPCNT. Explicit `AVX512` uses them at every length when available.
`Auto` also requires AVX-VNNI or AVX512-FP16 and at least 256 bytes.
The feature check is independent of length, including near 2 GiB.
Ice Lake ran these kernels slower than AVX2. Shifts, the other extrema and masks, `bit_andnot`, the
other packed-mask operations and the other byte operations top out at
256-bit AVX2; explicit `AVX512` runs their AVX2 kernels, the best at or
below its tier (B15).

**Elementwise dispatch.** The Auto resolvers compile the AVX2 and SSE2
checks on x86-64 and the NEON check on AArch64. Each elementwise trace
uses the selection already made by its dispatcher. An unfused inverse
predicate reports its outer selection and the two calls it delegates to.

**Elementwise memory access.** A typed slice can begin at an odd byte.
[`SIMD::Unaligned`](../src/simd/runtime/unaligned.cr) copies a lane
through a local value with `LibIntrinsics.memcpy`. Optimized accesses
to the caller's storage can then use LLVM alignment 1. Scalar checks
all input extents and destination writability once before the transform
loop and keeps its own arithmetic. Clamp validates
all bounds before writing, including when the destination aliases a
bound. Its failed-vector scan reports the first invalid lane.

[`SIMD::Loops`](../src/simd/runtime/loops.cr) expands primitive remainders
inside the kernels. Each step reads all operands before the store. The
final step size limits the remaining count. AVX-512 masks tail loads and
stores and the floating divide itself to avoid inactive 0/0. NEON retains
the overlapping final vector for full-vector inputs.
Attributed x86 elementwise kernels set the baseline CPU to `x86-64`
alongside their required features. The full vector clobbers include the
effects of `vzeroupper`. See the [implementation checks](reviews/elementwise-p2/README.md).

**In the compiler, AVX-512 is a rewrite pass, not a separate kernel.**
`62`–`65_lower_x86_*.crfrag` emit AVX2 (VEX) asm; `75_evex.crfrag` rewrites
VEX-only idioms into EVEX (`vpternlogd`, `vpcmp*` -> `k1` -> `vpmovm2*` with
dead round-trip elimination) and fails the compile if any unmapped VEX-only
mnemonic survives. `20_tier_detect.crfrag` decides which of `_avx512`,
`_avx512_ext` (VBMI/VPOPCNTDQ/CD/VBMI2), and `_avx512_vnni` are emitted, along
with the L1-cache bounds that keep wide stores out of memory-bound sizes.

### Namespace Isolation & Compile-Time Footprint
- `src/simd/core.cr` declares `# :nodoc:` shells for `SIMD::Scalar`, `SIMD::X86`, and `SIMD::ARM`. Because every standalone domain requires `./core` first, reopening those internal namespaces never leaks implementation details into `crystal docs`.
- `src/simd/runtime/validation.cr` houses `SIMD::Validation` (`bytesize_u64`, `regions_overlap?`, `validate_writable!`) plus the shared `packed_byte_count` and `validate_packed_mask!` helpers used by `packed_masks.cr` and standalone `compress.cr`.
- `src/simd/compiler.cr` loads `./core` through `int_compiler.cr` and `float_compiler.cr` (never `../simd`), keeping compiler-only consumers free of the ready-made kernel suite and ensuring `require "simd"` never parses the macro compiler.

## `.crfrag` Compile-Time Macro Compiler Pipeline

### Why `.crfrag` Fragments Exist

Crystal macros execute as a single lexical expansion unit and cannot share rich mutable compile-time IR hashes across separate macro calls. Putting the entire integer compiler in one file would create a ~4,500-line monolith, while splitting it into `.cr` files would break `crystal tool format` and `require` globs because individual phases open `{% for %}` / `{% if %}` blocks that later phases close.

Instead, each compiler stub (`src/simd/compiler/kernel_compiler.cr`, `src/simd/compiler/float_kernel_compiler.cr`, `src/simd/compiler/kernel_family.cr`) concatenates ordered `*.crfrag` files at read time with:

```crystal
{{ %w(...).map { |part| read_file("#{__DIR__}/.../#{part.id}.crfrag") }.join("").id }}
```

Crystal sees one contiguous macro definition — character-for-character identical to a single-file macro — while `crystal tool format` and `require` globs ignore `.crfrag` files cleanly.

### Integer, Float & Family Pipelines

#### Integer Pipeline (`src/simd/compiler/kernel_compiler.cr` — 26 fragments)

```text
  10_options ──▶ 15_desugar (shared) ──▶ 18_scan ──▶ 20_op_tables
                                                           │
  ┌────────────────────────────────────────────────────────┘
  ▼
  30_parse_ops ──▶ 31_parse_args ──▶ 32_parse_cse ──▶ 35_linear_fold
                                                           │
  ┌────────────────────────────────────────────────────────┘
  ▼
  40_liveness ──▶ 50_hoist_invariants ──▶ 52_pressure_est ──▶ 54_alloc_fixed
                                                                   │
  ┌────────────────────────────────────────────────────────────────┘
  ▼
  60_lower_setup ──┬──▶ 61_lower_neon (AArch64)
                   └──▶ 62_lower_x86_vector ──▶ 62b_lower_x86_bitops
                        ──▶ 63_lower_x86_compare_mask ──▶ 64_lower_x86_outputs
                        ──▶ 65_lower_x86_dot_sum
                                     │
  ┌──────────────────────────────────┴──▶ 66_lower_finish
  ▼
  70_region_setup_tail ──▶ 72_region_loops ──▶ 74_region_folds ──▶ 75_evex
                                                                      │
  ┌───────────────────────────────────────────────────────────────────┘
  ▼
  80_operands (GPR budget + clobbers) ──▶ 90_method (Crystal method + scalar tail)
```

- **Key passes**:
  - `15_desugar`: Single-source iterative desugarer (max depth 8, 128 steps) shared by all three macros; flat SSA bypasses the worklist.
  - `32_parse_cse` / `35_linear_fold`: Pure value numbering / algebraic CSE and optional compile-time linear-expression folding (`fold_linear: true`).
  - `50_hoist_invariants` / `52_pressure_est` / `54_alloc_fixed`: Packs live scalars and inline literals into a single `_simd_ppar` `StaticArray(UInt64, N)`, hoists shuffle/sign/zero/bias constants, estimates peak register pressure, and reserves fixed reduction accumulators.
  - `75_evex`: Rewrites VEX-only AVX2 idioms into EVEX AVX-512 forms (`vpternlogd`, `vpcmp*` -> `k1` -> `vpmovm2*` with dead round-trip elimination, `vextracti32x4`/`vmovd`/`vmovq` for `zmm16..zmm31`) and fails compilation if any unmapped VEX-only mnemonic survives.

#### Float Pipeline (`src/simd/compiler/float_kernel_compiler.cr` — 8 fragments + shared `15_desugar`)

```text
  10_options ──▶ 15_desugar (shared) ──▶ 20_parse (CSE + identities + ISA checks)
       ──▶ 30_liveness ──▶ 40_registers (register vs memory accumulator fallback)
       ──▶ 45_lower_ops ──▶ 48_lower_outputs ──▶ 50_region_tail ──▶ 60_method
```

Unlike the integer pipeline, the float pipeline is structured around a fixed **128-byte canonical block** (`32` `Float32` or `16` `Float64` lanes) so `sum_float` and `dot_float` return bit-identical results across every ISA. In `40_registers`, if holding all `128 / vector_bytes` partial-sum accumulators in registers exceeds the vector register budget, the allocator automatically retries in `"memory"` accumulator mode rather than failing immediately.

#### Family Wrapper Pipeline (`src/simd/compiler/kernel_family.cr` — 3 fragments + shared `15_desugar`)

```text
  10_options_infer (validate options, infer element_type)
       ──▶ 15_desugar (shared, so tier detection sees sugar/nested ops)
       ──▶ 20_tier_detect (SSE2/SSE4.1/AVX2/AVX-512/Ext/VNNI/NEON traits & cutoffs)
       ──▶ 30_emit_dispatch (emit per-tier compile calls + checked self.<name>)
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
- Macro parameters are omitted *unless a fragment reassigns them* — `isa` and `element_type` are listed because `10_options` normalizes both, so downstream fragments read the normalized value rather than the caller's argument.

The header sits above the fragment's own prose, separated by a blank line, so it never becomes part of the `macro compile...` doc comment that `crystal docs` publishes.

`node tools/kernel_compiler_fragments.mjs --interfaces` derives both lists instead of trusting them. It scans every `{% ... %}` and `{{ ... }}` body, stripping string, comment and regex literals while *keeping* `#{...}` interpolations (those hold real macro code); it separates assignment targets from right-hand-side reads, so `{% body = body.gsub(...) %}` still counts as reading `body`; it carries the `{% for %}` block stack across fragment boundaries, so a loop variable bound in `60_lower_setup` and consumed in `66_lower_finish` resolves to its binding site; and it attributes each read to the nearest earlier provider, so a fragment only claims an emit that a later fragment actually takes from it.

`--check` then fails when a header is missing, when it omits a derived name, or when a fragment reads a name that nothing earlier defines and the macro signature does not declare. That last case is the point: a misspelled variable is caught at the fragment that misspells it, instead of surfacing as an expansion error hundreds of lines away. Declaring a name the scan cannot find is a *warning*, not an error — the scan is lexical, so it can miss a read behind an unusual spelling, and an over-declared header fails safe.

### Debugging & Validating Fragments (`kernel_compiler_fragments.mjs`)

`tools/kernel_compiler_fragments.mjs` maintains fragment hygiene and maps Crystal macro error line numbers back to source fragments:

- `node tools/kernel_compiler_fragments.mjs --check`: Verifies every listed fragment exists, no unlisted or stray files exist, fragments are in sorted order, end with LF (no CRLF), have balanced `{% ... %}` / `{% end %}` nesting across each compiler, no `*.crfrag` directory exists outside the three compiler folders, every fragment carries a `# reads:` / `# emits:` contract header covering what the scan derives, no fragment reads a name that nothing earlier defines, and every fragment parses. The parse probe wraps each fragment in a macro definition that opens the blocks open where the fragment starts (each `for` with its loop variables, each `if` or `unless` as itself, so an `{% else %}` stays legal) and closes those it leaves open, then runs `crystal tool format` over all the wrappers at once (about 0.1 s). A syntax error inside a `{% %}` or `{{ }}` tag, or a misplaced `{% else %}`/`{% elsif %}`, is reported as `<fragment>.crfrag:<line>, column <n>` before anything is built; a real compile reports it only when a program expands the compiler, as a line of the whole expansion. The Crystal text between tags is not parsed by the probe (the expansion parses it as code), so a compile still catches errors there. `--check` therefore needs `crystal` on the PATH.
- `node tools/kernel_compiler_fragments.mjs --interfaces [integer|float|family]`: Prints each fragment's derived contract (reads, emits, loop bindings left open) and any unresolved read. This is the report to read when `--check` flags header drift, and the data new headers are written from.
- `node tools/kernel_compiler_fragments.mjs --locate integer|float|family LINE`: Translates a Crystal compile error's expanded line number (`"Which expanded to:"`, 1-based from the first fragment) directly to `src/simd/.../<frag>.crfrag:<line>`.
- `node tools/kernel_compiler_fragments.mjs --join OUT_DIR`: Writes the concatenated single-file forms of all three compilers into `OUT_DIR` for grepping, reading, or diffing without modifying `src/`. CI's `verify` job publishes the same output as the `joined-compilers` artifact (ubuntu-latest, Crystal latest), so an expanded line number can be looked up without a local checkout. `.vscode/settings.json` maps `*.crfrag` to Crystal for highlighting.
- `node tools/kernel_compiler_fragments.mjs --compare REV`: Compares joined output byte-for-byte against a historical Git revision.

## Runtime CPU Detection & `SIMD_DISABLE_FEATURES` Cascading

`src/simd/runtime/cpu.cr` (`SIMD::CPU`) probes hardware **and OS** support once at startup, storing immutable constants `HARDWARE_FEATURES`, `FEATURES` (after `ENV["SIMD_DISABLE_FEATURES"]?`), and `L1D_BYTES` (clamped to `16–256 KiB`; defaults to `64 KiB` on AArch64, `32 KiB` elsewhere).

```text
  Process Startup (src/simd/runtime/cpu.cr)
  ┌─────────────────────────────────────────────────────────────────────┐
  │ 1. Hardware + OS Probe -> HARDWARE_FEATURES & L1D_BYTES             │
  │    x86-64:                                                          │
  │      • SSE2 baseline; CPUID(1,0) & CPUID(7,0) -> SSSE3, SSE41,      │
  │        POPCNT, PCLMULQDQ, BMI2, legacy GFNI                         │
  │      • AVX + OSXSAVE + xgetbv(0)&0x6==0x6 -> FMA, F16C, AVX2,       │
  │        VPCLMULQDQ, CPUID(7,1) AVXVNNI                               │
  │      • AVX2 + AVX512(F/DQ/BW/VL) + OS ZMM state (xgetbv&0xE6==0xE6  │
  │        or macOS sysctl hw.optional.avx512f==1) -> AVX512,           │
  │        AVX512VNNI, AVX512VBMI, AVX512POPCNT (BITALG+VPOPCNTDQ),     │
  │        AVX512CD, AVX512VBMI2, AVX512BF16, AVX512FP16                │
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
  │    • Explicit Backend -> validate!(backend) -> best kernel <= tier  │
  │    • Backend::Auto    -> size & L1d thresholds + CPU.* predicates   │
  └─────────────────────────────────────────────────────────────────────┘
```

## ABI, Register Allocation & Memory Safety

### x86-64 ABI, Win64 `xmm6..xmm15`, and `vzeroupper`

- **Target-feature isolation**: Every optional-ISA kernel is placed in a `@[TargetFeature(...)]` method called only behind a runtime `SIMD::CPU.*` guard so baseline code never emits unguarded instructions.
- **Unaligned-safe SSE2**: SSE2 kernels use `movdqu`/`movups`/`movupd` rather than alignment-trapping memory operands.
- **`vzeroupper` & clobbers**: Every AVX2 and AVX-512 kernel executes `vzeroupper` before returning to avoid AVX-SSE transition penalties. In `80_operands.crfrag`, AVX2/AVX-512 kernels always declare `ymm0..ymm15` / `zmm0..zmm15` in the asm clobber list (plus any used `zmm16..zmm31` and opmasks `k1..k3`, `"cc"`, `"memory"`).
- **Win64 callee-saved vector registers (`xmm6..xmm15`)**: Because every used `xmm`/`ymm`/`zmm` register is explicitly listed in the asm clobber list, LLVM automatically saves and restores the low 128 bits of `xmm6..xmm15` in the Win64 prologue/epilogue and SEH unwind codes; native Windows execution (`native-win64`) and Win64 `--no-codegen` target checks in `.github/workflows/ci.yml` verify Win64 compatibility continuously.
- **AVX-512 32-register pool**: `:avx512` expands `nregs` from `16` to `32` (`zmm0..zmm31`). Setting `SIMD_TEST_HIGH_REGISTERS=1` at compile time rotates every register number `r -> (r + 16) % 32` in `75_evex.crfrag` so CI verifies that every emitted instruction has a valid EVEX encoding on `zmm16..zmm31`.
- **Earlyclobber & GPR budgets**: All output GPRs written before inputs are fully consumed use `"=&r"`. Graphs exceeding `15` GPR operands on x86-64 (`26` on AArch64) fail with a readable compile-time error in `80_operands.crfrag` instead of crashing LLVM register allocation.

### AArch64 NEON Bank-Aware 32-Register Allocator

Under AAPCS64, `v0..v7` and `v16..v31` are caller-saved, while `v8..v15` are callee-saved (low 64 bits `d8..d15`). At the same time, multi-register NEON instructions (`tbl` for 64-byte `lookup64`, `ld2`/`ld3`/`ld4` for `load_lane`, and `st2`/`st3`/`st4` for `store_lanes`) require **physically consecutive** register numbers (e.g., `{v16.16b, v17.16b, v18.16b, v19.16b}`).

Both `50_hoist_invariants.crfrag` / `60_lower_setup.crfrag` (integer) and `40_registers.crfrag` (float) implement a bank-aware 32-register allocation order:

```text
  Allocation preference order (reg_order):
    Bank 1 (caller-saved):  v0..v7    (8 regs)   ─┐ 24 caller-saved regs
    Bank 2 (caller-saved):  v16..v31  (16 regs)  ─┘ (zero callee-save spill)
    Bank 3 (callee-saved):  v8..v15   (8 regs)      only used when live > 24
```

- Single-register allocations scan `reg_order` (`[0..7] -> [16..31] -> [8..15]`), keeping typical kernels completely off callee-saved `v8..v15`.
- Multi-register NEON allocations (`lookup64`, `load_lane`, `store_lanes`) search `neon_banks = [{0, 7}, {16, 31}, {8, 15}]` in order so a contiguous `k`-register tuple **never straddles a bank boundary** (`7 -> 16` or `31 -> 8`).
- When a high-pressure compiled kernel spills into `v8..v15`, those registers appear in the inline-asm clobber list so LLVM emits `stp`/`str` saves for `d8..d15`. Hand-written NEON kernels use only `v0..v7` and `v16..v31`, verified in CI by disassembly inspection.

### Pre-Write Atomic Validation

All public APIs and `compile_family` dispatchers (`src/simd/runtime/family_validation.cr`, `src/simd/runtime/validation.cr`) validate all preconditions **before any destination write or `empty?` early return**:

- `SIMD::CPU.validate!(backend)` rejects unsupported explicit backends even on empty slices.
- `validate_writable!(dst)` / `check_destination!` enforce Crystal's `Slice#read_only?` before raw pointer writes.
- `regions_overlap?` uses `UInt64` byte-size arithmetic (`bytesize_u64`) to prevent 32-bit overflow, rejecting partial source/destination overlap, cross-width overlap, and overlapping multi-destinations while permitting exact same-width in-place aliasing (and same-lane-count interleaved in-place transforms).
- `validate_packed_family_buffers!` verifies exact `ceil(n / 8)` byte length and rejects any source/destination overlap on packed bitmask outputs.

## Multi-Layer Verification Strategy

Verification is orchestrated locally by `tools/verify_checkpoint.mjs` (x86-64 hosts only; its release matrix builds with `--mcpu x86-64`; `--only NAMES` runs a subset of its gates, with the steps they depend on, `--except NAMES` leaves some out, a bare group name such as `release` matches every step in it, `--release-shard K/N` keeps every N-th release mask from the K-th, and `--list` names them) and in GitHub Actions by `.github/workflows/ci.yml`, whose `checkpoint` jobs run that same script on `ubuntu-latest`, one shard of its gates each:

CI's `avx512` job runs AVX-512 on every push. Only some GitHub-hosted `ubuntu-latest` runners have AVX-512 and none is sure to have AVX512-FP16. So each part checks its runner:

- **Every AVX-512 extension the kernels use:** the part runs natively.
- **All but AVX512-FP16** (Zen 4 and 5): the part runs natively. Then it runs, under Intel SDE (the Software Development Emulator) emulating Sapphire Rapids, its spec files that call the FP16 arithmetic kernels, the only kernels that need FP16 (`tools/avx512_specs.mjs --fp16`).
- **Any other runner:** the part runs under SDE.

Under SDE the job first checks that `SIMD::CPU.features` lists every one of those extensions, so the specs cannot pass on lower tiers unnoticed. The parts run the specs that name AVX-512 (`tools/avx512_specs.mjs`, the same list as `tools/remote_check.mjs avx512`):

- in release, in two shards;
- in release with `SIMD_TEST_HIGH_REGISTERS=1`, only the files that build generated kernels (`--compiler`), the only kernels that variable changes;
- in debug, in two shards.

Under SDE a part leaves out the examples tagged `no-avx512-children` (`--tag '~no-avx512-children'`). Each starts child processes that need no AVX-512: the spec binary under masks that remove all of it, the compiler, or a probe of AArch64 features. SDE emulates every child too, and starting a debug part's binary takes it 18-38 s, so these few examples cost more than the rest of a part. A part run natively, and the `verify` jobs, still run them. Tag such an example only when none of its children needs AVX-512; one whose masks leave some of AVX-512 on (`avx512vnni`, `popcnt`) tests something only an AVX-512 CPU can, emulated or not.

A further part runs the guard runners, under SDE where needed, with `SIMD_GUARD_EXEC="sde64 -spr --"`, which runs each guard binary, but not its build, under that command. Emulation is not hardware: the release mask matrix over the whole suite, and the check on a real AVX-512 CPU, stay with `tools/remote_check.mjs`.

CI's `sve` job does the same for SVE and SVE2 ([PLAN.md](PLAN.md) D12). The `ubuntu-24.04-arm` runners have 128-bit SVE2 (Neoverse N2 or V3), so `native-arm64` already runs every spec, the Track 4 ARM64 probe and both AArch64 guard runners at explicit `SVE` natively; the `sve` job runs the whole suite under QEMU user-mode emulation (`qemu-aarch64 -cpu max`) at 256, 512 and 2048 bits, in release (and natively at 128) and in debug at 2048, the explicit-tier oracle under the `sve2` and `sve` masks, and `tools/run_neon_guards.mjs` and `tools/run_numeric_guards.mjs` with `SIMD_GUARD_EXEC` set to the QEMU command at each length. It first fails unless `SIMD::CPU.features` lists SVE and SVE2 under QEMU. `tools/sve_spec.sh` runs specs the same way on any host with Docker, in a throwaway arm64 container with Crystal and `qemu-user`: one build, then every vector length at once (`SIMD_SVE_SERIAL=1` runs them in turn).

`tools/remote_check.mjs` runs named checks (`avx512`, `spec:FILE[,FILE]`, `suite`, `checkpoint[:NAMES]`, and `bench:FILE`, whose output the report carries) on a machine with hardware the developer's host lacks, chiefly a real AVX-512 CPU. It records the commit, host, toolchain and `SIMD::CPU.features`, then prints one Markdown report, with failure excerpts, to paste back. `--release` builds the `avx512`, `spec:` and `suite` checks in release. The report lists every requested check, and a check that did not run (`avx512` on a host without it, `checkpoint` off x86-64) makes the verdict INCOMPLETE, exit status 3: a report passes only when every requested check ran and passed. `.github/workflows/bench.yml` runs the `bench:` checks for `tools/bench_auto_routing.cr` and `tools/bench_vs_autovec.cr` on four x86-64 GitHub runners, whose CPUs vary (some have AVX-512), and puts each report in the run summary; start it by hand or by pushing a `bench/**` branch, which `ci.yml` skips.

`tools/rosetta_x86.sh` runs any command on an Apple-silicon Mac with `crystal` replaced by the same compiler running as x86-64 under Rosetta 2 (`CC="cc -arch x86_64"`, so links and the specs' own nested builds target x86-64; `ROSETTA_ADVERTISE_AVX=1`, without which Rosetta's CPUID stops at SSE4.2). The x86-64 code then builds and runs on the developer's host up to AVX2, with FMA, F16C, BMI2 and PCLMULQDQ; Rosetta offers no AVX-512, GFNI, VPCLMULQDQ or AVX-VNNI. `tools/rosetta_spec.sh` runs `crystal spec` that way, or with `SIMD_ROSETTA_MASKS` builds the specs once and runs the binary under each feature mask at once (masks are read at run time), and reports the failures listed in `tools/rosetta_known.txt` as known: Rosetta translation defects, each confirmed passing on native x86-64 and reproduced by a program under `tools/probes/rosetta/`. The guarded specs run there (their `PROT_NONE` pages work on any Unix); the standalone guard runners require Linux. Rosetta results are development evidence; CI and `tools/remote_check.mjs` decide.

| Verification Layer                    | Mechanism / Tool                                                                                                                                                                                                                                                                                                                                                                                              | What It Catches                                                                                                               |
| ------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------- |
| **Fragment & Format Hygiene**         | `node tools/kernel_compiler_fragments.mjs --check`, `shards check`, `crystal tool format --check src spec tools examples`                                                                                                                                                                                                                                                                                                             | Missing/unlisted `.crfrag` files, unbalanced macro `{% end %}` nesting, formatting drift, Node 18 compatibility.              |
| **20 `SIMD_DISABLE_FEATURES` Masks**  | `tools/verify_checkpoint.mjs` builds the release spec binary once (`release:build`), then runs it under 20 feature masks in parallel, one step each (`release:unmasked`, `release:avx2`, ...; none runs the compile probes, whose nested builds set their own flags; the debug suite runs them) (`""`, `avx512`, `vnni`, `avx512vnni`, `avx2`, `sse41,avx2`, `ssse3,avx2`, `sse2`, `popcnt,avx2`, `sse41,popcnt,avx2`, `popcnt`, `fma`, `vbmi`, `vpopcnt`, `vbmi,vpopcnt`, `bmi2,avx512cd,avx512vbmi2`, `vpclmulqdq,gfni,avx512vbmi`, `pclmulqdq,gfni,avx2,ssse3`, `avx512bf16,avx512fp16,avx512vpopcntdq`, `f16c,fma,avx2,ssse3,popcnt`) | Mis-gated ISA dispatch, `SIGILL` on older CPUs, fallback divergence from scalar reference oracles.                            |
| **Register Poisoning**                | `spec/support/register_poison.cr` (`poison_xmm` / `poison_ymm` / `poison_zmm` fill `xmm0..xmm15`, `ymm0..ymm15`, or `zmm0..zmm31` + `k1..k7` with all-ones / NaN without `vzeroupper` before kernel calls)                                                                                                                                                                                                                                  | Uninitialized register reads, stale upper lanes, missing opmask initialization, broken `zmm16..zmm31` clobbers.               |
| **High-Register EVEX Stress**         | `SIMD_TEST_HIGH_REGISTERS=1` (shifts all AVX-512 registers by `+16 mod 32`)                                                                                                                                                                                                                                                                                                                                   | VEX-only instructions accidentally emitted on `zmm16..zmm31` where only EVEX is legal.                                        |
| **`PROT_NONE` Guard Pages**           | `mmap` + `PROT_NONE` pages placed immediately before and after every input/output slice (`tools/byte_scan_guard_pages.cr`, `tools/compiler_guard_pages.cr`, `tools/neon_guard_pages.cr`, `tools/bit_ops_guard_pages.cr`, `tools/encoding_guard_pages.cr`, `tools/numeric_guard_pages.cr`); each runs `Auto` and every explicit backend the CPU accepts, as the guarded specs do with `explicit_backends` (`spec/spec_helper.cr`); CI also runs the x86-64 runners on AVX-512, natively or under Intel SDE, so the AVX-512 tails are guarded on every push, and the AArch64 runners (R15 and Track 4) natively and under QEMU at SVE vector lengths of 256 to 2048 bits | Any 1-byte over-read or over-write past logical slice bounds (including unaligned and masked tails).                          |
| **Macro & Randomized DAG Fuzzers**    | 80-graph static macro fuzzer (`tools/fuzz_macro_graphs.cr --seed 42`) + 24-graph randomized DAG fuzzer (`tools/fuzz_random_dags.mjs`, normal & `--high-registers`)                                                                                                                                                                                                                                            | Register-allocator bugs, CSE/linear-fold semantic drift, backend disagreement across random graph topologies and edge values. |
| **Inline-asm Clobber Hygiene**       | `tools/check_vzeroupper_clobbers.py` (CI step "Check x86 vzeroupper and ymm clobbers"), over every `.cr` file under `src/simd/backends/x86`, tier folders included; it prints the files and asm blocks it checked | A `vzeroupper` block that omits `ymm0..ymm15` or `zmm0..zmm15` clobbers, or a `%ymm` block that clobbers only `xmmN`. |
| **Pure-Move Proofs**                  | `tools/x86_backend_layout.cr --check DOMAIN [--base REV]` (partition proof: every item of the old file in exactly one new file, in order, each byte-identical or re-spaced by `crystal tool format` with the same syntax tree; placement by tier; no `flag?` or file-dependent token in a tier file; no duplicate signature; macros defined before use), `--lint` in `tools/verify.sh`, and `node tools/ir_identity.mjs COMMIT` (release x86-64 LLVM IR of the whole spec suite at the commit and its parent, built at one path, compared byte for byte) | A code move that changes, drops, duplicates or reorders code, or puts a kernel in the wrong tier folder. Identical IR covers one compiler, target and flag set, and only the methods the specs instantiate. |
| **Explicit-Tier Oracle**              | `spec/explicit_tier_spec.cr`: for each operation, a ladder of its kernels written from its documented policy (never from the dispatch code); `SIMD::CPU.capture_dispatch` records the call's dispatch events, which must name the kernel the ladder predicts for that length, backend and CPU, and nothing above the requested tier | An explicit backend running a kernel above its tier (in the call or any helper), a regression to a lower tier, a kernel name with no tier, Scalar running a kernel. |
| **Disassembly & Cross-OS ABI Audits** | `llvm-objdump` checks in `.github/workflows/ci.yml` (Zen 4 zero memory-dest `vpcompress`, Track 4 x86-64/ARM64 instructions + unsaved `v8..v15` check) and Win64 `--no-codegen` target checks                                                                                                                                                                                                                 | Accidental LLVM regressions, Zen 4 slow-path instructions, Win64/AAPCS64 callee-saved register violations.                    |
| **Native Multi-OS & Multi-Arch CI**   | `.github/workflows/ci.yml`: `verify` (`ubuntu-latest` × Crystal `1.20.0`/`latest`, and `macos-15` on Homebrew's Crystal, because the official macOS build's LLVM 15 cannot build for AArch64; `ubuntu-latest` hardware varies per job, sometimes with AVX-512), `native-arm64` (`ubuntu-24.04-arm` × `1.20.0`/`latest`, `macos-15` on Homebrew's Crystal; native ARM64 with DotProd/I8MM/PMULL/FP16/BF16/NEON masks), `native-win64` (`windows-2025`), `native-win-arm64` (`windows-11-arm`: the suite natively, with the features `IsProcessorFeaturePresent` reports, and the Track 4 ARM64 probe under each mask), `native-macos-x64` (`macos-15-intel` on the official Crystal and its LLVM 15, two runners splitting the spec list: the sysctl AVX-512 detection path, which reports false there), `checkpoint` (`ubuntu-latest`, `tools/verify_checkpoint.mjs` sharded across four runners: two halves of the release masks, `debug`, and every other gate except `verify`, which the `verify` job runs), `avx512` (`ubuntu-latest`, natively where the runner has every AVX-512 extension the kernels use, or all but AVX512-FP16 (whose specs then run under Intel SDE `-spr`), else wholly under SDE: the AVX-512 specs in release in two shards, release with `SIMD_TEST_HIGH_REGISTERS=1` for the generated-kernel specs, and debug in two shards, and the guard runners); a newer push to a branch cancels the run in progress, and pull requests from this repository's own branches reuse the branch's push run | Real hardware & OS behavior across Linux, macOS (Apple Silicon & Intel), and Windows (x86-64 & ARM64).                        |
| **Fresh Consumer & Granular Imports** | `tools/verify_consumer.sh` + standalone `--no-codegen` checks for every domain entrypoint                                                                                                                                                                                                                                                                                                                     | Accidental coupling between standalone domains or compiler leakage into `require "simd"`.                                     |
