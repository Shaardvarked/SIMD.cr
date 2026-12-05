# Benchmarks

Measured numbers, kept in the repository so claims can be checked instead of
taken on faith. Every table here was produced by a harness that verifies the
result against the scalar oracle **before** timing, so a speedup is never
reported for a workload that returns the wrong answer.

Reproduce with:

```sh
crystal run --release examples/benchmark.cr      # per-size, per-backend kernels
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
