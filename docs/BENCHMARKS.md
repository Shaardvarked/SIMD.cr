# Benchmarks

Measured numbers, kept in the repository so claims can be checked instead of
taken on faith. Every table here was produced by a harness that verifies the
result against the scalar oracle **before** timing, so a speedup is never
reported for a workload that returns the wrong answer.

Reproduce with:

```sh
crystal run --release examples/benchmark.cr      # per-size, per-backend kernels (byte search, SIMD::Quant)
crystal run --release tools/bench_vs_autovec.cr  # kernels vs a plain auto-vectorizable loop
```

## Environment Recorded Here

| Field | Value |
| --- | --- |
| CPU | Apple M5 Pro (18 cores), `Mac17,8` |
| ISA detected | `NEON \| DOTPROD \| I8MM \| PMULL \| FP16 \| BF16` (no SVE) |
| L1 data cache | 64 KiB (`SIMD::CPU.l1d_bytes`) |
| OS | macOS 27.2, arm64 |
| Crystal | 1.22.2 (`1447d239f`) |
| LLVM | 15.0.7 |
| Build | `--release` (the same LLVM pipeline for kernels and baselines) |

These numbers describe this machine only. x86-64 (SSE2/SSE4.1/AVX2/AVX-512)
was **not** measured here; run the same two commands on the target CPU before
making a decision, and record a new environment header when you do.

## Methodology

- Every buffer is built once and reused; only the call under test is timed.
- Three untimed warm-up calls precede measurement (avoids timing first-call
  dispatch or page-fault costs).
- Five samples are taken per case and the **median** is reported, not the best.
- Results are checked against `SIMD::Scalar` (or the loop itself) before any
  timing runs; a mismatch raises instead of printing a number.
- `examples/benchmark.cr` reports nanoseconds per call at 19 sizes; the table
  below keeps four sizes (sub-vector, one/two vectors, cache-resident, 1 MiB).
  It runs the `SIMD::Quant` dot products at the same 19 sizes and
  `gemv_u8_i8_i32` at four shapes; that table keeps the same four sizes plus 16
  and 128 elements, either side of where `Auto` switches kernels.
- `tools/bench_vs_autovec.cr` reports nanoseconds per element for a 4 KiB and a
  1 MiB buffer.
- No CPU frequency pinning, no core isolation, no thread pinning: treat small
  differences as noise. Only large ratios are meaningful.

## Byte search and counting (`examples/benchmark.cr`)

`find last` searches a buffer of `0x41` for a single `0xCC` at the last byte;
`count` counts every `0x41`. Lower is better, ns per call.

| Buffer | Op | Auto | Scalar | NEON |
| --- | --- | ---: | ---: | ---: |
| 15 B | find last | 6.8 | 6.3 | 6.9 |
| 15 B | count | 6.5 | 6.8 | 10.8 |
| 64 B | find last | 4.0 | 17.8 | 3.5 |
| 64 B | count | 3.6 | 18.3 | 2.8 |
| 1 KiB | find last | 41.0 | 252.4 | 41.1 |
| 1 KiB | count | 18.1 | 262.2 | 17.9 |
| 1 MiB | find last | 28,083 | 247,098 | 22,206 |
| 1 MiB | count | 21,376 | 278,155 | 18,025 |

Two things this table shows on purpose:

- **Below one vector width the kernel loses.** At 15 bytes NEON `count` costs
  10.8 ns against 6.8 ns for the scalar loop: loading a table constant and
  reducing one partial vector is more work than 15 comparisons. `Auto` sits
  between them because `SIMD::CPU.resolve` keeps short inputs scalar.
- **Throughput is flat from L1 to 1 MiB**, which is what a streaming kernel
  should look like: about 0.02 ns/byte for `count` (~48 GB/s) and 0.027 ns/byte
  for `find last` on this core.

## 8-bit dot products and GEMV: DotProd and I8MM (`examples/benchmark.cr`)

`SIMD::Quant.dot_u8_i8` and `dot_i8_i8` take `n` elements per operand.
`gemv_u8_i8_i32` multiplies a 64-row `UInt8` matrix by an `Int8` vector of `k`
columns; at `k = 16,384` the matrix is 1 MiB. Lower is better, ns per call.

- **Auto before**: the parent commit, where `Auto` ran the widening
  `uxtl`/`sxtl` + `smlal` kernels.
- **Auto after**: `Auto` running FEAT_I8MM `usdot` (`dot_u8_i8`,
  `gemv_u8_i8_i32`) or FEAT_DotProd `sdot` (`dot_i8_i8`) from 64 bytes (dot) or
  32 columns (gemv) up, and the widening kernel below that.
- **NEON (widening)** and **Scalar**: explicit backends in the *after* build.
  In that build an explicit `NEON` never promoted to DotProd/I8MM, so it ran
  the widening kernel and should match *Auto before*. Since B11 it takes them
  too, at every length ([PLAN.md](PLAN.md) D4). *Scalar* is a plain loop
  that LLVM vectorizes on its own.

The before and after binaries were run alternately, five times each. Each
cell is the median of those five runs, and each run reports a median of five
samples.

| Size | Op | Scalar | NEON (widening) | Auto before | Auto after | Speedup |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 15 elements | `dot_u8_i8` | 4.1 | 4.2 | 4.2 | 4.2 | 1.0x |
| 16 elements | `dot_u8_i8` | 2.8 | 2.1 | 2.1 | 2.6 | 0.8x |
| 64 elements | `dot_u8_i8` | 4.3 | 3.5 | 3.6 | 3.3 | 1.1x |
| 128 elements | `dot_u8_i8` | 8.0 | 4.5 | 4.5 | 3.6 | 1.2x |
| 1 Ki elements | `dot_u8_i8` | 60.5 | 55.9 | 55.5 | 13.5 | 4.1x |
| 1 Mi elements | `dot_u8_i8` | 61,297 | 92,426 | 91,944 | 16,603 | 5.5x |
| 15 elements | `dot_i8_i8` | 4.5 | 4.3 | 4.4 | 4.2 | 1.0x |
| 16 elements | `dot_i8_i8` | 2.6 | 2.1 | 2.4 | 2.6 | 0.9x |
| 64 elements | `dot_i8_i8` | 3.5 | 3.5 | 3.8 | 3.5 | 1.1x |
| 128 elements | `dot_i8_i8` | 4.6 | 4.5 | 4.8 | 4.0 | 1.2x |
| 1 Ki elements | `dot_i8_i8` | 30.6 | 55.6 | 55.7 | 13.2 | 4.2x |
| 1 Mi elements | `dot_i8_i8` | 31,181 | 92,622 | 92,038 | 16,716 | 5.5x |
| 64 x 15 | `gemv_u8_i8_i32` | 88.1 | 93.0 | 92.4 | 92.0 | 1.0x |
| 64 x 64 | `gemv_u8_i8_i32` | 237.6 | 103.2 | 102.6 | 43.8 | 2.3x |
| 64 x 1,024 | `gemv_u8_i8_i32` | 3,314 | 2,549 | 2,550 | 455.1 | 5.6x |
| 64 x 16,384 | `gemv_u8_i8_i32` | 53,102 | 45,777 | 45,995 | 9,459 | 4.9x |

What this table shows:

- **From 1 Ki elements (or columns) up, `sdot`/`usdot` are 4.1-5.6x faster
  than the widening kernels.** One instruction replaces two widenings and four `smlal` per 16
  bytes, and four independent accumulators (two per row in gemv) keep
  consecutive dot instructions from waiting on each other.
- **The widening kernel lost to the plain loop for `Int8 x Int8`.** LLVM's own
  vectorization of the scalar `dot_i8_i8` loop (the *Scalar* column) ran 1.8x
  faster than the hand-written widening kernel at 1 KiB. The DotProd kernel is
  2.3x faster than that loop, and the I8MM `dot_u8_i8` kernel 4.5x.
- **Below 64 bytes the old kernel stays.** A `@[TargetFeature]` kernel cannot
  be inlined into the baseline dispatcher, but the widening kernel can, so a
  short call pays for the call. Measured against the widening kernel, the dot
  kernels mostly lost below 48 bytes (down to 0.74x), were roughly even at
  48-63, and won from 64 (1.1x and up). The gemv micro-kernel lost at 16
  columns (0.92x) and won from 32. `Auto` switches at those points, so short
  inputs run the same kernel as before.
- **The 16-element rows are dispatcher code placement, not the new kernel**,
  which they never reach. The effect is about two cycles and goes both ways: in
  the same builds, explicit `NEON` running the unchanged widening kernel got
  0.5 ns *faster* (2.6 to 2.1 ns for `dot_u8_i8`), and `Scalar` 0.7 ns faster.
- **The fallback is the old kernel.** With `SIMD_DISABLE_FEATURES=dotprod,i8mm`,
  the after build's `Auto` matched the before build within 0.97-1.04x from 128
  elements up, over five more interleaved runs.
- GitHub's `macos-15` runners (Apple M1) have DotProd but no I8MM: there
  `dot_i8_i8` takes the `sdot` kernel, and `dot_u8_i8` and `gemv_u8_i8_i32`
  now take a biased `sdot` kernel (below).

### Without I8MM, and without DotProd

On a chip with DotProd but not I8MM, `dot_u8_i8` and `gemv_u8_i8_i32` run
`sdot` on their `UInt8` lanes flipped by `^ 0x80` (`x - 128` read as `Int8`),
then add back `128 * sum` of the `Int8` operand. For gemv that sum is
computed once per call. On a chip with neither, the widening kernels run;
`dot_u8_i8_neon` and `dot_i8_i8_neon` now take 32 bytes per iteration into
eight accumulators from 64 bytes.

Measured on the M5 Pro, with the features masked by `SIMD_DISABLE_FEATURES`.
Each cell is a median of 11 interleaved rounds through the public API, in ns
per call. `Scalar` comes from the same run as `Auto`. Other processes kept
about eight cores busy, so differences under about 10% are noise.

| Size | Op | Mask | Scalar | Auto | Auto / Scalar |
| --- | --- | --- | ---: | ---: | ---: |
| 64 elements | `dot_u8_i8` | `i8mm` | 7.7 | 4.6 | 0.60 |
| 1 Ki elements | `dot_u8_i8` | `i8mm` | 73.0 | 18.6 | 0.26 |
| 1 Mi elements | `dot_u8_i8` | `i8mm` | 73,015 | 19,679 | 0.27 |
| 64 x 64 | `gemv_u8_i8_i32` | `i8mm` | 270.4 | 54.1 | 0.20 |
| 64 x 16,384 | `gemv_u8_i8_i32` | `i8mm` | 57,758 | 10,981 | 0.19 |
| 1 Ki elements | `dot_u8_i8` | `i8mm,dotprod` | 69.7 | 37.8 | 0.54 |
| 1 Mi elements | `dot_u8_i8` | `i8mm,dotprod` | 66,435 | 33,618 | 0.51 |
| 1 Ki elements | `dot_i8_i8` | `i8mm,dotprod` | 33.6 | 34.1 | 1.01 |
| 1 Mi elements | `dot_i8_i8` | `i8mm,dotprod` | 35,420 | 33,552 | 0.95 |
| 64 x 16,384 | `gemv_u8_i8_i32` | `i8mm,dotprod` | 62,129 | 47,249 | 0.76 |

What this table shows:

- **The biased `sdot` kernel costs about as much as `usdot`.** It adds one
  `eor` and one `sdot` (for the sum) per 16 bytes. Called directly, it took
  18.6 µs at 1 Mi against the I8MM kernel's 18.4. The old widening kernel
  took 94.5 µs, and the `Scalar` loop 73.5.
- **The gemv kernel is slower than the I8MM one while the matrix is in
  cache**, because each row block needs its own `eor`. Through the API it
  took 1.2x I8MM's time at 64 x 64 (54.1 against 45.1 ns) and 1.26x at
  64 x 1,024. Called directly, at 64 x 1,024, it took 1.55x. At 1 MiB
  (64 x 16,384) memory sets the pace, and both took about 11 µs. Called
  directly, it is 2.1x as fast as the widening gemv there.
- **The widening kernels no longer lose to the `Scalar` loop at large
  sizes.** Called directly, the eight-accumulator `dot_u8_i8_neon` took
  36.2 µs at 1 Mi, against 96.5 µs before and 74.1 µs for `Scalar`. Up to
  128 bytes it stays within 0.2 ns of the two-accumulator version.
  `dot_i8_i8` now matches LLVM's own loop at large sizes, where it was 2.8x
  slower.
- **Short inputs still favour the loop for `Int8 x Int8`.** From 16 to 63
  bytes, `Auto` runs the widening kernel there and took about 1.15x
  `Scalar`'s time at every mask (TRIAGE P2).

## Kernels vs LLVM auto-vectorization (`tools/bench_vs_autovec.cr`)

The baseline is a plain `while` loop over the same buffers, written so LLVM is
free to vectorize it (no virtual dispatch, no bounds checks). `add_u8` writes a
`Bytes` destination; `count_byte` returns a count; `dot_f32` accumulates into a
`Float64`. Lower is better, ns per element.

| Buffer | Workload | Auto-vec | SIMD | Ratio |
| --- | --- | ---: | ---: | ---: |
| 4 Ki elements | `count_byte` | 0.12 | 0.02 | 6.0x |
| 4 Ki elements | `add_u8` | 0.05 | 0.02 | 2.7x |
| 4 Ki elements | `dot_f32` | 0.55 | 0.10 | 5.5x |
| 1 Mi elements | `count_byte` | 0.12 | 0.02 | 6.8x |
| 1 Mi elements | `add_u8` | 0.05 | 0.02 | 2.6x |
| 1 Mi elements | `dot_f32` | 0.59 | 0.11 | 5.2x |

Read these ratios with the caveat that they are **not** equally hard baselines:

- `add_u8` is the honest comparison. LLVM does vectorize it, and the explicit
  kernel is still ~2.6x faster because the loop carries an accumulator that
  serializes the reduction; the kernel keeps the add in one register and
  reduces once.
- `count_byte` is also fair: the loop is vectorizable but LLVM emits a wider
  compare-and-accumulate sequence than the kernel's movemask-plus-popcount.
- `dot_f32` is **not** a fair fight. LLVM may not reassociate a floating-point
  reduction without `-ffast-math`, so the baseline stays scalar; most of the
  5.2x is vectorization itself, not kernel quality. Use `SIMD.dot_f32` for the
  ordering contract it documents, not for this ratio.
- `add_u8` at 0.02 ns/element is memory-bound on a 1 MiB buffer; expect the
  ratio to shrink on parts with more write bandwidth or larger vectors.

The general rule from the README still holds: explicit SIMD wins on long,
regular, reduction-shaped or byte-scanning loops, and loses on short inputs and
memory-bound copies. Measure on the CPU and payload size that you actually
ship.

## SVE `exp_f32` and softmax on CI's Neoverse runners (S1)

These numbers come from GitHub's `ubuntu-24.04-arm` runners, not the machine
above. A job gets a Neoverse N2 or a Neoverse V3; both report
`NEON | DOTPROD | I8MM | SVE | SVE2 | PMULL | FP16 | BF16` with 128-bit SVE
vectors. Crystal latest, `--release`. *Auto before* is `main` at `8a8397b`;
*Auto after* takes the SVE `exp_f32` kernel from 16 elements
([PLAN.md](PLAN.md) D12). The two builds ran alternately, nine times each, in
one job; each cell is the median, in ns per call. Every one of four jobs in
run 47959838850 drew an N2 and they agree within 1%; the table shows job 4.
The program and workflow are on the `scratch/s1-sve-bench` branch (commit
`824ca65`), which never lands.

| Elements | `exp_f32` before | `exp_f32` after | Ratio | softmax before | softmax after | Ratio |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 11.42 | 11.70 | 1.02 | 26.73 | 27.31 | 1.02 |
| 13 | 34.27 | 34.49 | 1.01 | 55.35 | 54.88 | 0.99 |
| 16 | 39.03 | 31.19 | 0.80 | 65.00 | 57.36 | 0.88 |
| 19 | 51.43 | 38.80 | 0.75 | 74.94 | 68.62 | 0.92 |
| 64 | 147.35 | 120.80 | 0.82 | 192.47 | 164.63 | 0.86 |
| 259 | 592.20 | 486.04 | 0.82 | 735.04 | 628.16 | 0.85 |
| 4096 | 9256.68 | 7617.68 | 0.82 | 11138.14 | 9476.51 | 0.85 |

Below 16 elements *after* runs the same kernels as *before*; the difference
there (up to 0.7 ns) is the added length test and code placement. On a V3
(run 47959195016), the SVE kernel took 0.84-0.87 of NEON's time for
`exp_f32` and 0.87-0.93 for softmax from 16 elements up.

At 1 to 15 elements, the SVE kernel alone beat NEON at most lengths, but
softmax, which runs it between NEON passes over the same freshly written
elements, slowed by up to 1.9 times (21.1 to 40.0 ns at 3 elements on a V3),
hence the 16-element threshold. S1 also measured SVE kernels for softmax's
other four passes; none beat NEON, and PLAN.md D12 records the numbers.
