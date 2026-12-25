# Why SIMD.cr now matches hand-written C

Until 24 December 2026, SIMD.cr was slower than hand-written NEON C at two jobs: finding the
first difference between two buffers, and finding any byte of a set. This page explains what
closed the gap and how we know.

**The method made the difference, not the assembly.** SIMD.cr wins where it handles short
inputs and leftover bytes better. When the same C got those methods, its set searches ran about
as fast. Comparisons of up to 96 bytes also gain from Crystal inlining the kernel, which it
cannot do with C. On most long inputs both sides do the same work and take the same time.

Everything here was measured on one Apple M5 Pro with Crystal 1.22.3 and LLVM 23.1.7. Times
are median ns per call on its six fastest cores, unless a section says otherwise.

## The result

The C is in [`tools/versus-C`](../tools/versus-C/). It uses NEON intrinsics and `-O3`.

| Case | C | SIMD.cr | Ratio | Main reason |
| --- | ---: | ---: | ---: | --- |
| Set of 4, 15 bytes | 5.36 | 1.69 | 0.31 | [One vector for a short input](#1-short-inputs-take-one-vector) |
| Set of 4, 24 bytes | 3.86 | 2.22 | 0.58 | [Overlapping last vector](#2-leftover-bytes-take-one-overlapping-vector) |
| Set of 1, 8 KiB | 210 | 71 | 0.33 | [Knowing the set has one member](#3-a-set-knows-what-is-in-it) |
| Set of 4, 8 KiB | 210 | 188 | 0.89 | [64 bytes per step](#4-long-searches-test-64-bytes-at-a-time) |
| First difference, 16 bytes | 1.52 | 1.40 | 0.92 | [No function call](#5-the-kernel-is-inlined) |
| First difference, 96 bytes | 2.75 | 1.75 | 0.64 | Overlapping vectors, and no function call |
| First difference, 3,200 bytes | 32.4 | 32.8 | 1.01 | Same work on both sides |
| Set of 26, 8 KiB | 212 | 211 | 1.00 | Same work on both sides |
| 60 rows of 3,200 bytes | 47.2 | 47.2 | 1.00 | Limited by memory |

## How the causes were separated

Two changes to the comparison isolate each cause:

- **Give the C our methods, one at a time.** `IDEAS=1` to `IDEAS=5` add them in order. If the
  C speeds up as much as SIMD.cr did, the method is the cause.
- **Take away our inlining.** `CALLED=1` puts SIMD.cr behind a function call, as C is.

| Case | C as it was | C with the method | SIMD.cr | SIMD.cr behind a call |
| --- | ---: | ---: | ---: | ---: |
| Set of 4, 15 bytes | 5.36 | 1.87 (`IDEAS=1`) | 1.69 | 1.89 |
| Set of 4, 24 bytes | 3.86 | 2.13 (`IDEAS=2`) | 2.22 | 2.57 |
| Set of 4, 1 to 31 bytes, mixed | 3.83 | 2.16 (`IDEAS=2`) | 2.31 | 2.50 |
| Set of 4, 8 KiB | 210 | 195 (`IDEAS=4`) | 188 | 187 |
| Set of 1, 8 KiB | 210 | 68 (`IDEAS=5`) | 71 | 71 |
| First difference, 16 bytes | 1.52 | 2.05 (`IDEAS=2`) | 1.40 | 2.01 |
| First difference, 96 bytes | 2.75 | 2.06 (`IDEAS=2`) | 1.75 | 2.54 |

## The causes

### 1. Short inputs take one vector

The C tests inputs under 16 bytes one byte at a time, so 15 bytes take 15 tests. SIMD.cr loads
8 bytes from the start and 8 from the end into one vector and tests them together. The two
halves overlap, which does no harm: the lower position is found first. From 4 to 7 bytes it
does the same with two 4-byte loads.

SIMD.cr had the same byte loop before and still lost to the C, probably because it had more
dispatch code in front of it. This is the largest gain on this page.

### 2. Leftover bytes take one overlapping vector

A 24-byte input is one full vector and 8 bytes over. The C handles those 8 one by one. SIMD.cr
moves the last vector back so that it ends at the input's end, and reads 8 bytes twice.

`first_mismatch` does the same with pairs of vectors up to 63 bytes. The C finishes with one
test and one branch per 16 bytes.

### 3. A set knows what is in it

The C receives a 32-byte bitmap and looks every byte up in it. `SIMD::Byte::Set` also stores
how many members it has, so above 128 bytes a set of one becomes a plain `find_byte`, which is
three times as fast.

### 4. Long searches test 64 bytes at a time

One test and branch per 64 bytes in place of four saved the C 7% at 8 KiB. **It has a cost:**
in text with a match every few bytes, that C took 10.2 ns per match, up from 8.5.

SIMD.cr is another 4% faster here than the C with the same step. We have not found out why.

### 5. The kernel is inlined

Crystal compiles the kernel into the caller's loop. C arrives as a compiled object, so every
search is a function call. Putting SIMD.cr behind a call added 0.2 to 0.9 ns to short searches.
That is most of its lead when comparing up to 96 bytes. On long inputs it does not matter.

Inlining can also hurt. The full `find_any_of` dispatcher was once inlined as well and slowed
its callers. Now only the usual NEON path is inlined, and the rest is a separate function.

### 6. The load instruction was our own mistake

`first_mismatch` loaded 64 bytes with one four-register `ld1`. Clang writes `ldp` pairs for the
same C, and `ldp` is faster here when two inputs are read at once. Changing it took 11% off
long comparisons. Forcing `ld1` on the C (`CFLAGS=-DLD1`) made it 12% slower, 37.0 ns
against 32.9 at 3,200 bytes.

It did not matter for searches that read one input, so most of those keep `ld1`.

## What did not help

- **Nibble tables alone.** They replace the 32-byte bitmap with two 16-byte tables and look
  like less work. In the C they changed nothing on long inputs and cost about 0.2 ns from 16 to
  32 bytes.
- **One test per 128 bytes in `first_mismatch`.** It was faster at 128 and 256 bytes and 0.5 ns
  slower when the difference came early.
- **Looking bytes up in the bitmap for large sets.** It took 9% off an 8 KiB miss and added 6 to
  10% when every match in a text was visited.

## Where SIMD.cr is still slower

**On the chip's slower cores.** The M5 Pro has six "Super" cores and twelve "Performance" cores,
and macOS decides where a program runs. On the slower ones, 22 of the 117 cases take over 10%
and 0.2 ns longer than the C:

| Case on a Performance core | SIMD.cr / C |
| --- | ---: |
| Sets, exactly 16, 32 or 64 bytes | 1.11-1.30 |
| `find_byte`, 64 and 160 bytes | 1.22-1.31 |
| First difference, 16 bytes | 1.46 |
| First difference, 128 and 160 bytes | 1.15 |
| `find_byte` at 12 bytes, and a difference in the first byte | 1.11-1.12 |

The gains on short and leftover bytes hold there too: a set of 4 at 15 bytes takes 0.26 of the
C's time. We have not found out why the other cases lose.

macOS cannot pin a program to a kind of core, so these runs used background priority, which
also slows them down. Most of the same cases lost by similar ratios in ordinary runs whose long
cases ran at the slower cores' speed.

**On the fast cores, a few cases sit at the limit.** Rows of 128 and 160 bytes and a set of one
at 160 bytes take 0.2 to 0.6 ns longer than one of the two C versions we tried, and cross the
10% line in some runs.

**One improvement is known and not made.** Sets of nine or more members run a 16-byte step that
checks each candidate again. For a set such as `A` to `Z` the tables could be exact, because its
members fill only two groups of high bits. The C that does this takes 195 ns at 8 KiB, against
211 for SIMD.cr.

## Lessons for the next kernel

1. Time 1 to 63 bytes first. Most of the gap was there.
2. Never finish with a byte loop if one overlapping vector can do it.
3. Compile the same loop as C and read what Clang writes. That would have found the `ld1`.
4. Move the method into the C before crediting the assembly.
5. Time the public call from more than one place in a program, because inlining changes it.
6. Check which kind of core a run used.

## Run it again

```sh
tools/benchmark-versus-C.sh 7                   # the C as it was
IDEAS=2 tools/benchmark-versus-C.sh 7           # the C with the first two methods
CFLAGS=-DLD1 IDEAS=2 tools/benchmark-versus-C.sh 7
CALLED=1 tools/benchmark-versus-C.sh 7          # SIMD.cr behind a call
BACKGROUND=1 tools/benchmark-versus-C.sh 7      # the slower cores
```

`ROWS_C` and `SEARCH_C` name other C files to compare with. The gap was first measured against
C kept outside this repository, which uses the same methods as `IDEAS=0`. Against it, 2 of 117
cases cross the limit on the fast cores and 22 on the slower ones.

The figures here are medians of 20 to 25 runs in alternation, leaving out runs whose 8 KiB cases
showed a slower core. Nine runs gave the slower-core figures. The
[measurement log](history/BENCHMARKS.md#neon-against-hand-written-c-on-the-m5-pro) has the
figures from before and after each change.
