# Benchmarks

What is worth calling, from what size, and how to check it on your own machine.
The numbers on this page were measured on 24 December 2026 unless a row names
another source. Every earlier study, with its method and rejected designs, is in
the [measurement log](history/BENCHMARKS.md).

**Measured on:** Apple M5 Pro, Crystal 1.22.3, LLVM 23.1.7, release builds, with
other programs running (load average about 10). Times are medians, in ns per call.
Other CPUs will differ, so run the programs below before relying on a ratio.

## Which operations are worth calling

| Operation | Verdict on Apple silicon |
| --- | --- |
| Byte searches and counts | **Use from 16 bytes.** Below that a plain loop or `memchr` is up to about 2 ns faster. |
| `first_mismatch`, `equal_bytes?` | **Use at any length.** From 4 bytes they match or beat a byte loop and `==`. Below that a byte loop is up to about 0.7 ns faster. |
| `find_any_of` with a prepared `SIMD::Byte::Set` | **Use at any length** when the set is reused. It matches hand-written C from 4 bytes. |
| `UTF8.valid?` | **Use at any length.** `Unicode.valid?` takes 1.6 to 3 times as long at 8 to 16 bytes of mostly ASCII text, and 4 to 18 times as long from 1 KiB. At 8 bytes of Chinese text it is up to 0.3 ns faster. Measured on 28 December 2026. |
| `sum`, `dot_f32` and the other float reductions | **Use from about 32 elements.** LLVM does not vectorize a float reduction, so the gap grows with length. Only `sum` and `dot_f32` were timed here. |
| `dot_u8_i8`, `dot_i8_i8` | **Use from 128 elements.** Below that a plain loop is up to 1.4 times as fast at multiples of 16 and up to 1.4 times as slow in between. |
| `gemv_u8_i8_i32` | **Use from 24 columns.** |
| `gather` | **Use from 4 indices** while the source fits in about 128 KiB or neighboring indices are close. From 16 indices a plain loop takes 2 to 4 times as long on the fast cores. With random indices into a larger source both wait for memory. On x86-64, see [below](#x86-64). |
| `scatter` | **Use from 4 indices** while the destination fits in about 128 KiB or neighboring indices are close. From 16 indices a plain loop takes 2 to 4 times as long on the fast cores. With random indices into a larger destination both wait for memory. On x86-64, see [below](#x86-64). |
| `masked_load`, `masked_store`, and `gather` and `scatter` with `mask:` | **Use from 4 elements.** From 16 elements with a random mask a plain loop takes 4 to 29 times as long, because it has to guess each bit. With the mask all on it takes 2 to 5 times as long from 64. [Log](history/BENCHMARKS.md#masked-access) |
| `add`, `sub`, bitwise, `min`, `max` and similar | **No faster than a plain loop.** LLVM vectorizes that loop itself. Call them for the checks or for identical results on every CPU. |

Several of these in a row are better as one [generated kernel](OPERATIONS.md).
Each ready-made call has a fixed cost of 1 to 3 ns and passes over the memory
again.

## Against a plain loop

From `tools/benchmark-versus-autovectorization.cr`, the median of three runs. The
searches look for a byte that occurs once, at the end.

| Bytes | `find_byte` | Plain loop | `memchr` |
| ---: | ---: | ---: | ---: |
| 8 | 3.5 | 2.6 | 1.9 |
| 16 | 1.7 | 5.0 | 1.9 |
| 32 | 1.9 | 9.0 | 2.1 |
| 64 | 2.3 | 20.8 | 2.6 |
| 256 | 3.7 | 70.1 | 6.1 |
| 1,024 | 9.3 | 250.9 | 17.6 |
| 4,096 | 34.4 | 976.0 | 79.0 |
| 1 MiB | 8,866 | 248,166 | 15,891 |

| Elements | `count_byte` | Loop | `add` on UInt8 | Loop | `dot_f32` | Loop |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 3.5 | 1.9 | 3.3 | 1.9 | 2.6 | 1.7 |
| 16 | 1.9 | 2.3 | 2.9 | 2.1 | 2.8 | 3.1 |
| 64 | 2.3 | 8.6 | 3.2 | 2.1 | 4.0 | 14.6 |
| 256 | 4.5 | 30.8 | 5.3 | 5.4 | 11.4 | 87.6 |
| 1,024 | 10.7 | 118.5 | 13.7 | 11.9 | 42.6 | 509.2 |
| 4,096 | 32.5 | 471.7 | 47.9 | 50.0 | 121.8 | 2,238 |

The `dot_f32` loop adds in Float64, as a loop written for accuracy would. From
`tools/benchmark-floating-point-sum.cr`, `SIMD.sum` of `Float32` took 3.5 ns against
1.2 for `Slice#sum` at 8 elements, 2.1 against 7.4 at 64, and 23.6 against 407
at 1,024.

`gather` with random indices into a 4 KiB source, measured on 25 December 2026. The
loop is `dst[i] = src[indices[i]]`, which can fail half done. *Checked first* is the
fastest plain Crystal found that checks every index before it writes.

| Indices | `gather` | Checked first | Loop |
| ---: | ---: | ---: | ---: |
| 1 | 3.3 | 1.4 | 1.0 |
| 4 | 2.7 | 2.4 | 2.7 |
| 16 | 3.5 | 3.1 | 9.0 |
| 64 | 9.5 | 11.2 | 34.6 |
| 256 | 32.8 | 40.6 | 128.1 |
| 1,000 | 129.9 | 157.5 | 474.8 |

The [log](history/BENCHMARKS.md#gather-before-and-after-writing-a-kernel) has both kinds of
core and larger sources.

`scatter`, measured the same way and on the same day. The loop is
`dst[indices[i]] = src[i]`.

| Indices | `scatter` | Checked first | Loop |
| ---: | ---: | ---: | ---: |
| 1 | 3.0 | 1.5 | 1.2 |
| 4 | 2.2 | 2.1 | 2.8 |
| 16 | 3.5 | 3.0 | 9.1 |
| 64 | 10.1 | 10.7 | 35.5 |
| 256 | 37.0 | 36.4 | 127.9 |
| 1,000 | 156.5 | 163.2 | 473.7 |

Nearly all the gain over the loop comes from checking first, which plain Crystal can do too.
The [log](history/BENCHMARKS.md#scatter-and-why-its-writes-are-scalar) says why.

8-bit dot products against the scalar version, from `examples/benchmark.cr`:

| Elements | `dot_u8_i8` | Scalar | `dot_i8_i8` | Scalar |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 3.9 | 3.3 | 4.1 | 3.0 |
| 64 | 4.5 | 3.7 | 4.0 | 3.5 |
| 128 | 4.3 | 5.1 | 4.1 | 4.4 |
| 256 | 4.9 | 7.6 | 4.6 | 6.4 |
| 1,024 | 12.7 | 28.4 | 12.6 | 21.6 |
| 4,096 | 49.2 | 118.8 | 48.3 | 93.0 |
| 1 MiB | 2,035 | 30,688 | 2,067 | 23,165 |

## Against hand-written C

`tools/benchmark-versus-C.sh` times `first_mismatch`, `equal_bytes?`, `find_byte` and
prepared-set searches against C with NEON on AArch64, and with SSE, AVX2 or AVX-512 on x86-64.
There it also times `find_byte` against the C library's `memchr`. A case counts as slower when
SIMD.cr takes over 10% and 0.2 ns longer.

On GitHub's servers on 28 December 2026, 1 to 8 of the 148 cases counted on six x86-64 CPUs,
and 1 to 3 of 135 on Neoverse N2 and V3. Two days earlier it was 55 to 91, and 48 to 49 on N2.
On Neoverse what is left is comparisons under 16 bytes. Inputs of 16 bytes and more that differ were added to the cases later.
At 16 to 128 bytes `first_mismatch` is ahead of the C there when lengths are new, and up to 3.7 ns behind on N2 when the CPU has learned them.
[The times, causes and changes](WHY-IT-MATCHES-C.md#on-servers)

Those counts leave out text that the CPU has not seen before, which was added last. On x86-64 `find_byte` is
2 to 29% ahead of the C there. Sets are level with it or ahead, by up to 36%. `find_any2` is
6 to 22% ahead. On Neoverse N2 `find_byte` is 5% ahead, and sets are 3 to 41% ahead.
The byte searches have become faster since the counts above were made.
[How](WHY-IT-MATCHES-C.md#where-the-time-goes-in-text)

On an M5 Pro none of the 123 cases from 16 bytes up, or in a set or byte search, counts on its
six fast cores. On its twelve slower ones sets at 160 bytes are at the limit, 3 cycles behind. Of the
18 comparisons under 16 bytes, 7 or 8 count on the fast cores, all of one fixed length and by up to
0.5 ns. With lengths mixed they are level. A case at the limit can cross it in one run and not in the next.

Sets take about a quarter of the C's time at 15 bytes, and 0.89 of it at 8 KiB. [Why it matches
C](WHY-IT-MATCHES-C.md) has the figures and the causes.

## Matrix extensions on Apple M4 and M5

`Auto` uses SME and SME2 where they measured faster than NEON on the M5 Pro.
[ARCHITECTURE.md](ARCHITECTURE.md#how-auto-picks-a-kernel) lists the sizes.

| Operation | Gain over NEON |
| --- | --- |
| `gemm_f32`, `gemm_f64` | About 4 times as fast over the shapes `Auto` takes, and up to 7.7 times from 128 × 128 × 128. Slower below 24 × 24 × 24. [Log](history/BENCHMARKS.md#sme-gemm-on-the-m5-pro-fmopa-panels-in-neons-tier) |
| `gemv_u8_i8_i32` | 1.0 to 4.1 times as fast. [Log](history/BENCHMARKS.md#sme2-gemv-in-the-library-gemv_u8_i8_i32-toolsbenchmark-gemv-sme2cr) |
| `dot_u8_i8`, `dot_i8_i8` | 1.2 times at 8 KiB, 6 to 8 times from 256 KiB. [Log](history/BENCHMARKS.md#sme2-dot-products-dot_u8_i8-dot_i8_i8-toolsbenchmark-dot-sme2cr) |
| `dot_f32`, `dot_f64` | 1.2 times at 14 KiB, 6 to 8 times from 256 KiB. [Log](history/BENCHMARKS.md#sme2-float-dot-products-dot_f32-dot_f64-toolsbenchmark-floating-point-dot-sme2cr) |

## x86-64

These come from GitHub's runners earlier in December 2026 and have not been rerun
since.

- **AVX2 byte searches** ran 15 to 33 times as fast as the scalar loop from 1 KiB.
  [Log](history/BENCHMARKS.md#byte-search-and-counting)
- **AVX-512 byte scans** took 0.46 to 0.99 of AVX2's time from 1 KiB on two Xeons and
  0.74 to 1.03 on Zen 4. `Auto` uses them from 512 bytes, `find_byte` from 65, and
  `first_mismatch` at every length but 16 to 32.
  [Log](history/BENCHMARKS.md#avx-512-byte-scans-find_byte-count_byte-first_non_ascii-first_mismatch)
- **AVX-512 elementwise operations** gained on Zen 5 and recent Xeons and lost on Ice
  Lake. `Auto` skips them there.
  [Log](history/BENCHMARKS.md#x86-64-elementwise-operations-on-avx-512-toolsbenchmark-elementwisecr)
- **`gather`** uses AVX2 from 8 indices, and from there it is level with or faster than the
  usual loop. For 1,000 random indices into 4 KiB it took 206 to 358 ns on Zen 3, 4 and 5 and
  Ice Lake, where the loop took 382 to 938. Below 8 the loop is 2 to 7 ns faster. With random
  indices into 64 MiB, the loop took about a quarter less time on Emerald and Granite Rapids.
  Measured on 25 December.
  [Log](history/BENCHMARKS.md#gather-on-x86-64-and-arm-servers)
- **`scatter`** checks its indices with AVX2 from 8 and beats the usual loop from 16 on a 4 KiB
  destination. For 1,000 random indices it took 302 to 345 ns on Zen 3, Zen 4 and Emerald
  Rapids, where the loop took 561 to 938. It is level with C for AVX2 or up to 9% faster. On two
  Intel servers the loop won from 64 KiB. Measured on 25 December.
  [Log](history/BENCHMARKS.md#scatter-on-x86-64-and-arm-servers)
- **Masked calls.** For 1,000 elements with half the mask on, all four are within 10% of the fastest
  C or ahead of it on Zen 3, Zen 5, Granite Rapids and Neoverse N2, except the indexed calls on
  Granite Rapids. `gather` takes 309 ns there against 180 and `scatter` 336 against 241, because the C
  uses AVX-512. Measured on 26 December. `masked_store` took 492 ns against 361 on Zen 3 that day, and
  has since moved to the kernel that took 371.
  [Log](history/BENCHMARKS.md#masked-access)
- **Plain loops** for `add` on UInt8 and Float32 matched the AVX2 kernels at longer
  lengths and lost on short calls. The kernels stay.
  [Log](history/BENCHMARKS.md#avx2-addition-through-the-public-api)

## Run them yourself

| Question | Command |
| --- | --- |
| Is a kernel faster than my loop here? | `crystal run --release tools/benchmark-versus-autovectorization.cr` |
| What does each backend do per size? | `crystal run --release examples/benchmark.cr` |
| Did a byte-search change fall behind C? | `tools/benchmark-versus-C.sh [runs]` |
| How does it compare with Rust's `memchr` crate and simdutf? | `tools/benchmark-versus-libraries.sh [runs]` |
| Is `gather` faster than my loop here? | `crystal run --release tools/benchmark-indexed-access.cr` |
| Is `scatter`? | `OPERATION=scatter crystal run --release tools/benchmark-indexed-access.cr` |
| Do elementwise dispatch and kernels still match? | `crystal run --release tools/benchmark-elementwise.cr` |
| Does `Auto` pick the best x86-64 kernel? | `crystal run --release tools/benchmark-automatic-routing.cr` |
| The same on GitHub's x86-64 runners | `gh workflow run benchmark.yml` |

The other `tools/benchmark-*.cr` programs cover one domain each and describe their
options at the top of the file. All but `benchmark-numeric.cr` check their results
before timing.

To judge a change, build both versions, alternate them for at least five runs and
compare medians. Time the public call, since dispatch is a large part of a short
one. Unchanged code can move by 5% when its address changes.
