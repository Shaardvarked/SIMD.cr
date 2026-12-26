# Benchmarks

> **Archived on 24 December 2026. This page is a record, not current advice.** Current results are in [BENCHMARKS.md](../BENCHMARKS.md). Each section below reports one change at one revision, and later sections often replace earlier ones. Many of the programs and commits behind the CI tables no longer exist, so those numbers cannot be rerun.

The tables record measurements for the revisions, machines and compilers
described in each section. To build this revision for AArch64, use Crystal
with LLVM 16 or later. The AArch64 results with LLVM 15 predate this requirement.

Reproduce with:

```sh
crystal run --release examples/benchmark.cr      # per-size, per-backend kernels (byte search, SIMD::Quantization)
crystal run --release tools/benchmark-versus-autovectorization.cr  # kernels vs a plain auto-vectorizable loop
tools/benchmark-versus-C.sh                               # byte scans vs hand-written C
crystal run --release tools/benchmark-automatic-routing.cr # x86-64 Auto vs individual compile_family kernels
```

On x86-64 runners: `gh workflow run benchmark.yml` (or push a `bench/<name>` branch) runs the automatic-routing and autovectorization programs on four GitHub-hosted machines and puts each report in the run summary.

## Arm FP16 binary arithmetic on the M5 Pro

The [public benchmark](../../tools/benchmark-half-precision.cr) with
`--binary` compares Scalar, explicit NEON and `Auto`. These results use
the binary arithmetic change over `b12569e`, Crystal 1.22.3, LLVM 23.1.7
and macOS 27.2. Each of six rounds ran three release processes in a
different order. The normal build ran with and without `arm_fp16`. A
separate build tried native arithmetic under `Auto` from one element.
All 11,016 result and dispatch checks passed outside the timed calls.

The explicit ratio divides widened time by native time. The automatic
ratio divides existing time by candidate time. Values above 1 favor the
new route. Each value summarizes the median of six paired ratios for
one operation, length and buffer layout.

| Operation | Explicit wins out of 51 | Lowest explicit ratio | Explicit range at 1,024–65,536 | Lowest candidate `Auto` ratio |
| --- | --- | --- | --- | --- |
| Add | 46 | 0.937× | 1.585–1.867× | 0.838× |
| Subtract | 45 | 0.945× | 1.553–1.825× | 0.866× |
| Multiply | 45 | 0.936× | 1.447–1.785× | 0.863× |
| Divide | 50 | 0.939× | 1.686–1.932× | 0.874× |

**Keep the current automatic route for all four operations.** The
candidate won every pairing at 1–7, 1,024, 1,031, 4,096 and 65,536
elements. It lost on the median in all twelve cases at eight, with
some losses at 16, 32 and 64. Only the cutoff at one was tested.

Each process timed 17 lengths with separate buffers and with the
destination equal to each input in turn. Aliased inputs were restored
between calls. Operands were normal values in [0.25, 2] even for division.
Reusing three disjoint buffers at 65,536 elements touches 384 KiB.
Main-memory performance and other CPUs remain open. The local archive
`2026-12-22-wave2.6wxlyliS/21/` contains the builds, replay instructions,
orders and per-case medians in `timing/explicit.tsv` and `timing/auto.tsv`.

## NEON against hand-written C on the M5 Pro

Two pieces of hand-written NEON C do work this library also does: one compares
buffers of whole 16-byte blocks and the other searches for any byte of a set.
Against both, SIMD.cr was slower on short and cached inputs. [Why it caught
up](../WHY-IT-MATCHES-C.md) explains the changes below. The programs and raw
results are in the local archive
`2026-12-24-direct-simd-comparison/`. All times are median ns per call over
seven alternating runs of each build (Crystal 1.22.3, LLVM 23.1.7), each run
the median of 31 timed loops. **They cover the M5 Pro only.** Other Arm
cores have not run this change.

**`first_mismatch`** loaded its 64-byte step with four-register `ld1`. It now
uses `ldp`, and finishes 33 to 63 remaining bytes with one overlapping step.
Steps of 128 bytes were no faster on long inputs and slower when the first
difference came early.
[A later change](#short-inputs-and-a-benchmark-to-repeat) closed the gaps
left in this table and the next.

| Input, 4 rows unless noted | C | Before | After | After / C |
| --- | ---: | ---: | ---: | ---: |
| 16 bytes, equal | 1.28 | 1.40 | 1.57 | 1.22 |
| 48 bytes, equal | 2.45 | 1.86 | 2.05 | 0.84 |
| 64 bytes, equal | 2.73 | 1.57 | 1.63 | 0.60 |
| 128 bytes, equal | 1.75 | 2.60 | 2.33 | 1.33 |
| 256 bytes, equal | 2.58 | 3.60 | 3.25 | 1.26 |
| 640 bytes, equal | 6.45 | 7.82 | 6.73 | 1.04 |
| 1,280 bytes, equal | 12.92 | 14.92 | 13.24 | 1.03 |
| 3,200 bytes, equal | 32.28 | 37.64 | 32.60 | 1.01 |
| 3,200 bytes, equal, 60 rows | 46.93 | 47.05 | 46.47 | 1.00 |
| 1,280 bytes, differ at 53 | 2.26 | 1.74 | 1.56 | 0.69 |
| 1,280 bytes, differ at 645 | 7.72 | 8.47 | 7.40 | 0.96 |
| 1,280 bytes, differ anywhere | 15.38 | 14.60 | 15.02 | 0.98 |

From 128 bytes to 3,200 in cache it took 0.86-0.95 of its old time. Rows of
16 and 48 bytes, whose instructions did not change, read 1.10-1.12. A 60-row
frame is limited by memory and did not change. C is still faster at 128 to
256 bytes.

**`find_any_of` with a `SIMD::Byte::Set`** ran kernels as fast as the C, but
its dispatcher brought every set size into the caller. The usual NEON search
is now tested first, and the full dispatcher is a separate function. Sets of
four use the nibble tables instead of four compares per vector. *One* and
*several* are the number of places the program calls `find_any_of`, which
changes what LLVM inlines. No byte matches.

| Members | Bytes | C | Before, one | After, one | Before, several | After, several |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 16 | 1.90 | 1.90 | 2.60 | 2.27 | 2.84 |
| 1 | 64 | 2.78 | 2.61 | 2.85 | 2.84 | 3.04 |
| 1 | 160 | 4.58 | 3.33 | 3.82 | 3.78 | 4.03 |
| 1 | 8,192 | 214.09 | 70.40 | 70.40 | 69.69 | 70.41 |
| 3 | 16 | 1.90 | 2.37 | 2.83 | 2.48 | 2.61 |
| 3 | 64 | 2.83 | 3.08 | 3.33 | 3.31 | 3.55 |
| 3 | 160 | 4.60 | 4.52 | 5.22 | 4.75 | 5.22 |
| 3 | 8,192 | 213.36 | 188.95 | 189.66 | 189.66 | 189.66 |
| 4 | 16 | 1.90 | 2.37 | 1.90 | 2.66 | 1.90 |
| 4 | 64 | 2.80 | 3.16 | 2.61 | 3.59 | 2.61 |
| 4 | 160 | 4.57 | 5.28 | 4.28 | 5.53 | 4.28 |
| 4 | 8,192 | 214.08 | 249.29 | 188.95 | 250.00 | 189.66 |
| 6 | 16 | 1.90 | 2.60 | 1.89 | 3.11 | 1.90 |
| 6 | 64 | 2.70 | 3.33 | 2.61 | 3.82 | 2.60 |
| 6 | 160 | 4.55 | 4.77 | 4.28 | 5.45 | 4.28 |
| 6 | 8,192 | 213.72 | 189.66 | 189.66 | 189.66 | 188.95 |
| 26 | 16 | 1.90 | 2.37 | 1.90 | 3.31 | 2.36 |
| 26 | 64 | 2.78 | 3.56 | 2.84 | 4.02 | 3.07 |
| 26 | 160 | 4.52 | 4.98 | 4.50 | 5.23 | 4.48 |
| 26 | 8,192 | 214.07 | 212.66 | 212.64 | 212.64 | 212.64 |

From 16 bytes, sets of 4 to 255 now take 0.88-1.04 of the C time
when the program calls `find_any_of` in one place, and up to 1.24 when it calls it in several. **Sets of
one to three pay for the extra call:** 0.1-0.7 ns more from 16 to 160 bytes,
0.2-1.2 ns at 8 bytes and nothing at 8 KiB. `find_byte`, `find_any2` and
`find_any3` avoid it. Below 16 bytes the scalar loop still takes 1.4-1.8
times the C.

An exact kernel that indexes the 32-byte bitmap, as the C does, was rejected.
It took 0.91 of the verified kernel's time on an 8 KiB miss but 1.06-1.10
when every match in 8 KiB of text was visited.

### Short inputs, and a benchmark to repeat

[`tools/benchmark-versus-C.sh`](../../tools/benchmark-versus-C.sh) compiled that
C and timed 117 cases, plus 6 plain-loop fills, in about six seconds. A case counts
as slower when SIMD.cr takes over 10% and 0.2 ns longer. It now brings its
own C, so its figures differ a little from these.

It found 34 slower cases in `472c796`, all rows up to 320 bytes and set
searches up to 32. The changes below left none in the 15 alternating runs on
the M5 Pro whose medians follow, in ns per call. Rows of 128 and 160 bytes are
close to the limit and crossed it by about 0.05 ns in an earlier set.

| Case | C | Before | After | After / C |
| --- | ---: | ---: | ---: | ---: |
| First change, 16 B row, equal | 1.27 | 1.52 | 1.40 | 1.09 |
| First change, 48 B row, equal | 1.98 | 1.71 | 1.46 | 0.74 |
| First change, 128 B row, equal | 1.77 | 2.15 | 1.83 | 1.03 |
| First change, 160 B row, equal | 2.09 | 2.69 | 2.22 | 1.08 |
| First change, 256 B row, equal | 2.55 | 3.26 | 2.74 | 1.07 |
| First change, 1,280 B row, equal | 12.86 | 13.07 | 13.10 | 1.02 |
| First change, 1,280 B row, at the start | 1.50 | 1.39 | 1.40 | 0.96 |
| First change, 1,280 B row, anywhere | 15.65 | 15.35 | 15.32 | 0.98 |
| Any change, 16 B row, equal | 0.98 | 1.30 | 1.11 | 1.15 |
| Any change, 160 B row, equal | 1.90 | 2.60 | 2.05 | 1.07 |
| Set of 1, 4 B | 2.10 | 3.25 | 1.89 | 0.91 |
| Set of 1, 15 B | 5.20 | 6.00 | 1.68 | 0.32 |
| Set of 1, 160 B | 4.44 | 3.95 | 4.86 | 1.05 |
| Set of 3, 8 B | 3.04 | 4.62 | 1.68 | 0.55 |
| Set of 3, 32 B | 2.32 | 3.01 | 2.21 | 0.95 |
| Set of 6, 4 B | 2.09 | 3.59 | 1.86 | 0.90 |
| Set of 6, 15 B | 5.38 | 6.62 | 1.66 | 0.31 |
| Set of 6, 1-31 B of text | 4.22 | 4.45 | 2.79 | 0.67 |
| Set of 26, 15 B | 5.38 | 6.84 | 1.64 | 0.30 |
| Set of 26, 8 KiB | 209.75 | 209.02 | 209.72 | 1.00 |
| `find_byte`, 1-31 B | 3.98 | 2.76 | 2.85 | 0.70 |

**`first_mismatch`** compares 16 to 32 bytes as one pair of overlapping
vectors, runs two 64-byte steps per iteration from 128 bytes, and leaves the
kernel by one exit. Each step is still tested on its own. One test per 128
bytes was faster at 128 and 256 bytes but took 0.5 ns longer when a row
changed at its start.

**Prepared sets under 16 bytes** were scalar. `Auto` on NEON now loads eight
or four bytes from each end into one vector and looks them up in the set's
bitmap, for any set. From 16 bytes sets of one to three also use the nibble
tables, but sets of one and two return to `find_byte` and `find_any2` above
128 bytes. **Those longer searches got slower:** by 0.9 ns at 160 bytes in the
table and 0.1-0.5 ns in a separate test of nine lengths. They are level with
the C or faster. Using the nibble tables there cost more from 192 bytes.

**A 16-byte fill needs no kernel.** The C fill and a plain Crystal
loop take the same time from 80 blocks. The loop is 0.7 ns slower at 10.

### The slower cores, and sets of nine or more

After the changes above, 22 of 117 cases still took over 10% and 0.2 ns longer
than the C on the M5 Pro's twelve slower cores, and none or two on its fast
ones. `proc_pid_rusage` reports instructions and cycles for a process and for
its time on the fast cores, which gave the counts below. They are medians
over 5 to 7 runs of 13 or 25 samples, in cycles per call, with instructions in
brackets. The loop around the call is included.

| Slower cores | C | Before | After |
| --- | ---: | ---: | ---: |
| Set of 4, 16 bytes | 9.2 (50) | 11.1 (72) | 8.4 (55) |
| Set of 4, 32 bytes | 10.2 (63) | 12.8 (87) | 10.0 (68) |
| Set of 4, 64 bytes | 13.8 (89) | 17.2 (96) | 13.6 (83) |
| Set of 26, 8 KiB | 1,242 (6,728) | 1,234 (6,235) | 1,147 (4,285) |
| `find_byte`, 12 bytes | 20.4 (109) | 21.2 (112) | 8.0 (49) |
| `find_byte`, 64 bytes | 9.2 (53) | 11.1 (69) | 9.7 (65) |
| `find_byte`, 160 bytes | 15.3 (89) | 17.5 (107) | 15.6 (106) |
| `first_mismatch`, 16 bytes | 6.9 (31) | 9.4 (46) | 7.2 (38) |
| `first_mismatch`, 160 bytes | 12.7 (78) | 13.8 (87) | 13.8 (85) |

One change at a time, for a set of 4 at 16 bytes on a slower core: a shorter
kernel took 11.1 cycles to 10.5, a branch on *found* in place of a select took
it to 9.4, and one flag for the feature and trace checks took it to 8.2.

The other NEON searches moved to the same macro. Set of 12 stands for sets
whose tables became exact.

| Cycles per call | Fast, before | Fast, after | Slower, before | Slower, after |
| --- | ---: | ---: | ---: | ---: |
| `find_any2`, text with matches | 30.4 | 15.8 | 30.7 | 22.4 |
| `find_any3`, text with matches | 31.8 | 16.5 | 32.7 | 24.6 |
| Whitespace class, the same text | 31.3 | 21.6 | 32.5 | 23.4 |
| `find_byte_range`, 8 KiB | not run | not run | 777 | 603 |
| Set of 12, 64 bytes | 18.2 | 13.3 | 23.3 | 18.8 |
| Set of 12, 8 KiB | 913 | 811 | 1,244 | 1,115 |

Between 16 and 48 bytes `find_any3`, the range and the whitespace class moved by
up to a cycle either way on the fast cores. Sets that still need the second
check took about 4 cycles longer at 16 bytes, before their dispatch was
shortened. That was not timed again.

**Tried and dropped.** Turning a 64-byte step into one 64-bit mask, to find the
position without branches, took 47.6 cycles per match in text against 38.7 on
the fast cores. Keeping the tables for sets of one above 128 bytes was slower
from 192 bytes on the fast cores and from 129 on the slower ones.

### Comparisons under 16 bytes

`first_mismatch` and `equal_bytes?` compared inputs under 16 bytes one byte at
a time. `Auto` now does it in general registers, on every CPU: 8 to 15 bytes
as two 8-byte words, 4 to 7 as two 4-byte words, and 1 to 3 as the first,
middle and last byte. The C in `tools/versus-C/short.c` does the same, with a
byte loop below 4. Timed on 25 December 2026, loop around the call included.
Times are medians of seven alternating runs, cycles of three.

| Equal inputs unless noted | C, ns | Before, ns | After, ns | Slower cores, cycles: C | Before | After |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `first_mismatch`, 1 byte | 0.94 | 1.18 | 1.41 | 5.9 | 7.5 | 9.9 |
| `first_mismatch`, 4 bytes | 0.94 | 1.89 | 1.17 | 6.2 | 10.1 | 8.1 |
| `first_mismatch`, 8 bytes | 0.74 | 3.03 | 1.04 | 6.9 | 15.8 | 8.5 |
| `first_mismatch`, 15 bytes | 0.75 | 5.16 | 1.04 | 6.8 | 24.0 | 7.5 |
| `first_mismatch`, 1 to 15, mixed | 1.49 | 3.82 | 1.47 | 7.9 | 22.2 | 8.8 |
| The same, one byte differs | 1.70 | 2.74 | 1.67 | 8.5 | 12.9 | 9.5 |
| `equal_bytes?`, 1 byte | 0.94 | 1.86 | 1.19 | 6.8 | 10.1 | 8.9 |
| `equal_bytes?`, 4 bytes | 0.73 | 3.07 | 1.17 | 5.9 | 15.7 | 7.6 |
| `equal_bytes?`, 8 bytes | 0.94 | 5.12 | 1.04 | 6.3 | 24.4 | 8.5 |
| `equal_bytes?`, 15 bytes | 0.94 | 9.00 | 1.03 | 5.9 | 41.4 | 7.4 |
| `equal_bytes?`, 1 to 15, mixed | 1.41 | 5.89 | 1.40 | 8.2 | 29.8 | 8.1 |
| The same, one byte differs | 1.37 | 4.05 | 1.46 | 8.0 | 20.3 | 8.5 |

In a separate test on the fast cores, equal inputs of 1 to 15 bytes took 6.5
cycles with this method, 12.3 with Crystal's `==`, 13.3 with a byte loop in C
and 13.9 with `memcmp`. At one byte the C loop took 3.2 cycles.

**The first version slowed longer inputs.** It made `first_mismatch` too large
for LLVM to inline, and rows of 16 bytes to 1,280 took up to 3 cycles longer
on the fast cores. With the general dispatch in a function of its own the
public method is inlined again. `equal_bytes?` had not been inlined before
either. Its equal rows of 16 to 320 bytes now take 1 to 2.5 cycles less.

**Tried and dropped.** For 1 to 3 bytes, a byte loop took 15.0 cycles when the
length varied, against 6.2. One byte or two overlapping pairs took 7.0. Keeping
the short comparison in its own function cost 0.5 to 3 cycles per call.

x86-64 runs the same code. Its specs passed under Rosetta, and it has not been
timed.

### Gather, before and after writing a kernel

`SIMD.gather` checks every index before it writes, so it makes two passes.
NEON has no gather instruction. Four versions were timed on 25 December 2026,
in cycles per call, medians of five runs with nine samples each. Indices are
random and the source is 4 KiB unless the row says otherwise.

- **Usual loop:** `dst[i] = src[indices[i]]`. It checks as it goes, so it can
  fail half done.
- **Best plain:** Crystal that finds the largest index, then copies eight
  elements a step from fixed offsets. No argument checks.
- **C:** the same two passes with `restrict`, from `clang -O3`. No argument
  checks.
- **`gather`:** the public call with its length, overlap and write checks.

| Indices | Usual loop, fast | Best plain, fast | C, fast | `gather`, fast | Usual loop, slower | Best plain, slower | C, slower | `gather`, slower |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4.4 | 6.1 | 7.1 | 14.1 | 7.5 | 10.3 | 10.7 | 20.2 |
| 4 | 11.6 | 10.1 | 10.1 | 11.6 | 12.2 | 15.6 | 11.6 | 16.0 |
| 8 | 22.0 | 9.1 | 11.1 | 11.1 | 19.2 | 12.7 | 13.9 | 16.0 |
| 16 | 38.8 | 13.2 | 15.1 | 14.9 | 39.3 | 19.0 | 19.5 | 21.4 |
| 31 | 68.6 | 26.2 | 28.5 | 21.9 | 70.0 | 39.8 | 44.0 | 31.8 |
| 1 to 31, mixed | 49.3 | 21.3 | 22.7 | 17.6 | 57.4 | 26.4 | 26.2 | 24.8 |
| 64 | 149 | 47.8 | 48.8 | 40.3 | 157 | 64.8 | 66.1 | 56.6 |
| 256 | 551 | 175 | 172 | 140 | 565 | 244 | 250 | 215 |
| 1,000 | 2,048 | 680 | 676 | 554 | 2,105 | 979 | 1,008 | 843 |
| 1,000 from 64 KiB | 2,050 | 720 | 718 | 557 | 2,239 | 1,414 | 1,424 | 1,221 |
| 1,000 from 128 KiB | 2,059 | 850 | 853 | 719 | 2,461 | 2,026 | 2,037 | 1,942 |
| 1,000 from 256 KiB | 2,061 | 1,451 | 1,409 | 1,489 | 2,429 | 2,098 | 2,106 | 2,048 |
| 1,000 from 1 MiB | 2,066 | 1,978 | 1,981 | 2,033 | 2,544 | 2,336 | 2,325 | 2,362 |
| 4,096 from 256 MiB, in short runs | 7,721 | 3,390 | 3,377 | 2,897 | 9,342 | 6,550 | 6,670 | 6,074 |

**How the plain loop is written matters more than SIMD.** Indexing with a
counter took 5.6 instructions per element, and unrolling that by hand still
took 5.3. Stepping the pointers took 3.6 and ran level with C. These counts
include the index check.

**What NEON adds.** The index check takes 0.10 cycles per index against 0.11
for the loop LLVM vectorizes, and 5 against 9 cycles at 24 indices, where
overlapped vectors replace a scalar tail. The copy stores 32 bytes at once
where plain code stores 8 at a time.

**Where it stops helping.** From a 256 KiB source with random indices all of
them wait for memory, and `gather` is level or up to 6% slower.

**Tried and dropped.** At 1,000 indices, storing pairs from general registers
took 15% longer on the fast cores and 8% on the slower ones. Loading each value
into its own vector was level. Testing each block for neighboring indices, to
copy them as whole vectors, took 22% off fully sequential indices and added 27%
to random ones, against the same copy without the test.

### Gather on x86-64 and Arm servers

Possible kernels were timed on GitHub's runners on 25 December 2026, in ns per
call, medians of five runs with 15 samples each. Indices are random and the
source is 4 KiB. Every version except the usual loop checks all indices first.
None has the argument checks of the public call.

- **C:** `clang -O3 -march=x86-64-v3`, the two passes of the section above.
- **AVX2 loads:** the index check with `vpmaxud`, then eight `vmovd` and
  `vpinsrd` loads and two stores a step. This is the kernel in the library.
- **AVX2 gather** and **AVX-512 gather:** the same check, then `vpgatherdd`.

| CPU | Indices | Usual loop | Best plain | C | AVX2 loads | AVX2 gather | AVX-512 gather |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Zen 3 (EPYC 7763) | 8 | 15.1 | 16.4 | 13.0 | 12.4 | 13.7 | none |
| | 31 | 36.4 | 28.7 | 22.2 | 19.8 | 24.9 | none |
| | 1,000 | 939 | 540 | 309 | 296 | 482 | none |
| Zen 4 (EPYC 9V74) | 8 | 10.8 | 13.0 | 10.8 | 10.6 | 11.7 | 14.9 |
| | 31 | 23.0 | 23.9 | 16.8 | 14.8 | 19.0 | 19.7 |
| | 1,000 | 554 | 457 | 241 | 241 | 397 | 396 |
| Zen 5 (EPYC 9V45) | 8 | 9.7 | 10.7 | 9.0 | 8.7 | 9.5 | 10.9 |
| | 31 | 16.1 | 17.8 | 12.4 | 11.1 | 14.2 | 13.3 |
| | 1,000 | 385 | 445 | 214 | 208 | 264 | 264 |
| Emerald Rapids (Xeon 8573C) | 8 | 10.9 | 12.8 | 11.4 | 10.6 | 10.6 | 11.5 |
| | 31 | 23.6 | 20.9 | 19.5 | 13.9 | 13.4 | 12.3 |
| | 1,000 | 577 | 382 | 223 | 214 | 172 | 177 |
| Granite Rapids (Xeon 6973P) | 8 | 9.8 | 11.0 | 10.0 | 9.5 | 9.3 | 9.8 |
| | 31 | 29.1 | 16.8 | 15.8 | 12.2 | 11.8 | 10.8 |
| | 1,000 | 502 | 344 | 196 | 194 | 154 | 158 |

**The finished call.** A second run the same day timed the public
`SIMD.gather`, with its argument checks. It cost no more than the test kernel.

| CPU | Indices | Usual loop | Best plain | C | `SIMD.gather` |
| --- | ---: | ---: | ---: | ---: | ---: |
| Zen 3 (EPYC 7763) | 4 | 11.4 | 15.2 | 12.7 | 18.2 |
| | 8 | 15.1 | 16.4 | 13.0 | 12.7 |
| | 16 | 22.5 | 20.4 | 15.6 | 14.5 |
| | 1,000 | 938 | 539 | 308 | 295 |
| Zen 4 (EPYC 9V74) | 4 | 9.8 | 11.9 | 10.3 | 14.2 |
| | 8 | 10.8 | 13.0 | 10.8 | 10.6 |
| | 16 | 14.9 | 16.0 | 11.7 | 11.4 |
| | 1,000 | 554 | 457 | 240 | 241 |
| Zen 5 (EPYC 9V45) | 4 | 8.5 | 9.9 | 8.5 | 11.4 |
| | 8 | 9.8 | 10.7 | 9.0 | 8.8 |
| | 16 | 12.0 | 12.4 | 9.8 | 9.6 |
| | 1,000 | 382 | 439 | 216 | 206 |
| Ice Lake (Xeon 8370C) | 4 | 11.2 | 15.6 | 12.1 | 17.3 |
| | 8 | 12.5 | 16.8 | 13.3 | 13.1 |
| | 16 | 17.3 | 21.2 | 16.1 | 15.6 |
| | 1,000 | 655 | 549 | 364 | 358 |

**Why not the gather instruction.** At 1,000 indices it took 27% to 65% longer
than the loads on the three AMD CPUs, and 19% to 21% less time on Emerald and
Granite Rapids. On Ice Lake it took 1,085 ns, three times as long as the
finished call and longer than the usual loop.

**Larger sources.** At 1,000 indices the loads took 0.52 to 0.80 of the best
plain time from 64 KiB, 0.63 to 0.85 from 1 MiB and 0.63 to 1.01 from 64 MiB.
With random indices into 64 MiB, the usual loop was the fastest on both Intel
CPUs, at 0.71 and 0.75 of the time the loads took.

**Arm servers (Neoverse N2, 128-bit SVE2).** The NEON kernel stays:

| Indices | Usual loop | Best plain | C | NEON | Best SVE |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 7.8 | 9.9 | 8.6 | 9.3 | 7.5 |
| 16 | 15.2 | 13.3 | 12.6 | 12.2 | 11.4 |
| 64 | 51.5 | 26.1 | 27.6 | 24.5 | 23.9 |
| 256 | 164 | 83.1 | 93.3 | 74.8 | 79.6 |
| 1,000 | 600 | 309 | 353 | 270 | 285 |

The best SVE version checks with NEON and copies with `ld1w` gathers. It saved
up to 2 ns below 64 indices and lost from 256. Checking with SVE too was slower.

### Scatter, and why its writes are scalar

`SIMD.scatter` checks every index, then writes in index order, so that the last
of a repeated index stays. Timed on an Apple M5 Pro on 25 December 2026 in
cycles per call, medians of 11 runs with nine samples each on the fast cores
and seven with five on the slower ones. Indices are random and the destination
is 4 KiB unless the row says otherwise. The columns are those of the gather
table above, and the usual loop is `dst[indices[i]] = src[i]`.

| Indices | Usual loop, fast | Best plain, fast | C, fast | `scatter`, fast | Usual loop, slower | Best plain, slower | C, slower | `scatter`, slower |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 5.0 | 6.6 | 7.1 | 13.1 | 7.3 | 9.6 | 10.7 | 16.2 |
| 4 | 12.1 | 9.1 | 9.2 | 9.4 | 12.2 | 12.9 | 12.0 | 12.8 |
| 8 | 22.1 | 9.6 | 11.2 | 11.4 | 21.4 | 14.8 | 14.5 | 14.9 |
| 16 | 39.3 | 13.1 | 15.1 | 15.1 | 39.7 | 19.0 | 19.4 | 20.5 |
| 31 | 69.5 | 25.3 | 29.1 | 24.5 | 70.7 | 37.6 | 44.7 | 31.5 |
| 1 to 31, mixed | 48.6 | 21.3 | 22.9 | 17.9 | 54.1 | 23.8 | 27.5 | 24.5 |
| 64 | 154 | 46.8 | 40.5 | 44.3 | 156 | 60.5 | 56.7 | 59.4 |
| 256 | 557 | 158 | 159 | 160 | 568 | 216 | 220 | 217 |
| 1,000 | 2,055 | 712 | 712 | 678 | 2,099 | 904 | 916 | 881 |
| 1,000 into 64 KiB | 2,055 | 711 | 711 | 678 | 2,181 | 1,810 | 1,835 | 1,629 |
| 1,000 into 128 KiB | 2,066 | 1,222 | 1,233 | 1,113 | 2,780 | 2,685 | 2,732 | 2,592 |
| 1,000 into 256 KiB | 2,170 | 2,168 | 2,199 | 2,113 | 3,015 | 2,720 | 2,747 | 2,680 |
| 1,000 into 1 MiB | 2,186 | 2,240 | 2,235 | 2,275 | 3,174 | 2,988 | 3,031 | 2,956 |
| 4,096 into 256 MiB, in short runs | 8,252 | 3,490 | 3,494 | 3,478 | 8,610 | 4,874 | 4,911 | 4,937 |

**The writes set the pace.** Scatter needs one store per element, and AArch64
code for it is already short: LLVM loads indices and values two at a time. With
the NEON index check, six ways to copy took 668 to 682 cycles for 1,000
elements on the fast cores: plain Crystal four or eight at a time, with and
without an overlapped end, indices and values two to a general register, values
in scalar vector registers, and lanes stored from full vectors. So `scatter`
shares the index check with `gather` and copies in plain Crystal. The check adds
up to 5% at 1,000 elements and up to 16% with mixed lengths.

**Two values to a register** took 16% longer at 256 elements on the fast cores.
On the slower ones it took 2% to 9% less from 64, and 14% less with sequential
indices. Not used.

**Inlining the copy** took 1 to 2 cycles off the public call from 4 to 16
elements, which brought it level with the C there.

### Scatter on x86-64 and Arm servers

Timed in three runs on GitHub's runners on 25 December 2026, in ns per call,
medians of five runs with 15 samples each. Indices are random and the
destination is 4 KiB. Every version except the usual loop checks all indices
first. C is `clang -O3 -march=x86-64-v3`, the two passes of the section above.
AVX-512 is the same check, then `vpscatterdd`, which writes in order.

| CPU | Indices | Usual loop | Best plain | C | `SIMD.scatter` | AVX-512 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Zen 3 (EPYC 7763) | 8 | 13.1 | 13.9 | 13.0 | 13.0 | none |
| | 31 | 27.9 | 25.7 | 22.1 | 20.4 | none |
| | 256 | 186 | 134 | 106 | 94 | none |
| | 1,000 | 685 | 514 | 378 | 343 | none |
| Zen 4 (EPYC 9V74) | 8 | 10.6 | 11.7 | 11.0 | 10.8 | 11.9 |
| | 31 | 22.7 | 22.5 | 18.2 | 18.2 | 21.7 |
| | 256 | 152 | 116 | 79 | 82 | 118 |
| | 1,000 | 561 | 453 | 304 | 302 | 449 |
| Emerald Rapids (Xeon 8573C) | 8 | 14.4 | 13.3 | 12.6 | 12.7 | 12.8 |
| | 31 | 37.6 | 24.3 | 23.5 | 19.9 | 20.8 |
| | 256 | 200 | 132 | 94 | 94 | 97 |
| | 1,000 | 809 | 529 | 341 | 345 | 357 |

The usual loop depends on where it lands in the program. In the two earlier
runs, 1,000 elements took it 938 ns on Zen 3 and 822 on Zen 4.

**How it got there.** At 1,000 elements, in ns:

| Copy | Zen 3 | Zen 4 | Zen 5 (EPYC 9V45) | Ice Lake (Xeon 8370C) |
| --- | ---: | ---: | ---: | ---: |
| One index and one value a load | 546 | not timed | 221 | 342 |
| Two a load | 383 | 330 to 336 | 206 | not timed |
| Two a load, one loop index | 343 | 302 | not timed | not timed |
| Two a load, in assembly | 337 to 344 | 289 to 303 | 204 to 216 | 321 |
| C, in the same runs | 355 to 378 | 293 to 304 | 214 to 224 | 324 |

- **Two a load.** An 8-byte load takes two indices or two values. Eight elements
  then make 16 memory accesses, not 24.
- **One loop index.** Moving two pointers and counting what was left cost seven
  instructions a step on x86-64, because LLVM kept the count twice. One index for
  both inputs costs three. Timed side by side, that took 9% to 10% off 1,000
  elements on Zen 3 and Zen 4 and nothing on Emerald Rapids.

AArch64 keeps the two pointers. There one index saves a single instruction. The
two forms were level from 64 elements, and at 8 to 32 one index took up to 8%
longer on Neoverse N2 and up to 15% on V3.

**What did not work.** Loading eight elements before writing them, as on
AArch64, made LLVM spill six values to the stack each step. Taking the values
out of a vector was level with 8-byte loads up to 64 elements and up to 14%
slower from 256. `vpscatterdd` took 49% longer than the library on Zen 4 at 1,000
elements, 27% to 29% longer on Zen 5 and 4% longer on Emerald Rapids.

**Larger destinations.** At 1,000 elements into 64 KiB, `SIMD.scatter` took 0.77
of the usual loop's time on Zen 3 and 0.79 on Zen 4. Into 1 MiB it was 0.76 and
1.00, and into 64 MiB 0.99 and 1.05. On Emerald Rapids and Ice Lake the loop took
3% to 13% less time at all three sizes.

**Arm servers (Neoverse N2 and V3).** `SIMD.scatter` took 6% to 9% less time than
C from 256 elements. For 1,000 it took 431 ns on N2, where the loop took 600 to
612, and 371 on V3, where the loop took 635. The SVE scatter instruction was
level, so there is no SVE kernel.

### Masked access

`masked_load`, `masked_store`, and `gather` and `scatter` with `mask:`, built on
25 December 2026. None of them may touch an element that is off, because its page
may be unreadable or another thread may be writing it. So AVX2 and NEON cannot
read a whole vector and blend it, except where the CPU has a masked instruction.

**How the versions skip an element.** Each lane picks an address, with `csel` or
`cmov`: that of its element, or that of a local variable. Nothing branches on the
mask, so a random one costs no more than a regular one. On NEON one `msr` puts
four mask bits in the condition flags and four `csel` read them.

**Candidates on servers.** Two runs on GitHub's runners, for 1,000 elements with
half the mask on, in ns per call, medians of at least five runs. The programs are
on the branch `bench/masked`, commit `7c27a0b`. C is the best of several loops
without AVX-512. Bold is what the library runs.

| Call | Version | Zen 3 | Zen 4 | Zen 5 | Granite Rapids |
| --- | --- | ---: | ---: | ---: | ---: |
| `masked_load` | Plain Crystal | 373 | 327 | 194 | 238 |
| | C | 73 | 48 | 36 | 66 |
| | `vpmaskmovd` | **70** | 46 | 36 | 66 |
| | AVX-512 masked move | | **46** | **25** | **32** |
| `masked_store` | Plain Crystal | 681 | 453 | 289 | 372 |
| | C | 345 | 267 | 36 | 54 |
| | `cmov` | 346 | 260 | 202 | 270 |
| | `vpmaskmovd` | **487** | 427 | 35 | 50 |
| | AVX-512 masked move | | **45** | **25** | **28** |
| `gather` | Plain Crystal | 790 | 683 | 484 | 540 |
| | C | 438 | 373 | 244 | 211 |
| | `cmov` | **403** | **313** | **225** | **324** |
| | `vpgatherdd` | 481 | 375 | 269 | 213 |
| | AVX-512 `vpgatherdd` | | 423 | 280 | 197 |
| `scatter` | Plain Crystal | 1,092 | 776 | 539 | 531 |
| | C | 515 | 378 | 255 | 320 |
| | `cmov` | **524** | **375** | **255** | **325** |
| | AVX-512 `vpscatterdd` | | 494 | 305 | 273 |

| Call | V3: plain | V3: NEON | V3: SVE | N2: plain | N2: NEON | N2: SVE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `masked_load` | 203 | 211 | **115** | 252 | 265 | **113** |
| `masked_store` | 260 | 248 | **115** | 246 | 258 | **113** |
| `gather` | **337** | 349 | 422 | **413** | 415 | 447 |
| `scatter` | 371 | **383** | 496 | 409 | **404** | 483 |

V3 and N2 are Neoverse CPUs with 128-bit SVE.

- **`vpmaskmovd` in `masked_store`** is slower than `cmov` on Zen 3 and five times
  as fast on the Intel CPU and on Zen 5. Zen 4, Zen 5 and Granite Rapids have
  AVX-512, so `Auto` uses neither there.
- **`vpmaskmovd` and page faults.** AMD's manual lets a processor fault on an
  element that is off. No Zen 3, 4 or 5 did, in loads or stores.
  `SIMD_DISABLE_FEATURES=vpmaskmov` avoids the instruction.
- **`vpgatherdd`** wins on Granite Rapids, but took three times as long as plain
  loads on Ice Lake in the run [above](#gather-on-x86-64-and-arm-servers).
- **Plain Crystal is slow on x86-64.** LLVM tests some mask bits in vectors, shifts
  each index by itself and runs out of registers. That is twice the instructions
  of the `cmov` kernels.
- **SVE below 32 elements** was no better than NEON or plain Crystal, except at
  exactly 16.

These are times of the kernels in the benchmark.

**The public calls on servers**, timed on 26 December 2026 with half the mask on, in
ns, medians of at least ten runs. The programs are on the branch `bench/masked`,
commit `cd5ec62`. C is the fastest version on that CPU, AVX-512 and SVE included.

| Call | Elements | Zen 3 | C | Zen 5 | C | Granite Rapids | C | Neoverse N2 | C |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `masked_load` | 64 | 20.6 | 21.6 | 11.3 | 12.2 | 12.4 | 13.8 | 18.2 | 21.3 |
|  | 1,000 | 70 | 71 | 26.5 | 24.7 | 34.1 | 32.6 | 115 | 209 |
| `masked_store` | 64 | 49.0 | 36.1 | 11.3 | 12.2 | 12.4 | 13.9 | 17.9 | 20.3 |
|  | 1,000 | 492 | 361 | 26.1 | 24.5 | 30.3 | 27.6 | 115 | 183 |
| `gather` | 64 | 49.2 | 47.4 | 27.4 | 24.3 | 31.7 | 20.1 | 44.0 | 40.1 |
|  | 1,000 | 410 | 452 | 231 | 242 | 309 | 180 | 426 | 454 |
| `scatter` | 64 | 53.3 | 47.1 | 29.1 | 26.2 | 33.6 | 26.9 | 42.2 | 41.5 |
|  | 1,000 | 525 | 513 | 258 | 250 | 336 | 241 | 409 | 455 |

- **`masked_store` on Zen 3** takes 371 ns for 1,000 elements with
  `SIMD_DISABLE_FEATURES=vpmaskmov`, against 494 without, both with
  `backend: SIMD::Backend::AVX2`. The two are level up to 24 elements. So it now runs
  without `vpmaskmovd` on AMD CPUs that have no AVX-512. The table is from before that.
  `masked_load` takes 381 ns with the switch off, against 73.
- **`gather` and `scatter` on Granite Rapids** lose to C with AVX-512. The library
  runs its AVX2 kernels there, because `vpgatherdd` was slow on Ice Lake, and AVX-512
  lost to `cmov` on Zen 5.
- **SVE from 32 elements** is the right place on N2. At 16 it takes as long as NEON,
  and at 31 it is 6% behind.

**The public calls on the M5 Pro**, in cycles, medians of five runs with 15 samples
each. Half the mask is on at random unless the table says otherwise, and the
indexed slice is 4 KiB. C picks addresses with four condition flags at a time, and
does not check its arguments. The loop is ordinary Crystal with a branch on each
mask bit.

| Call | Elements | Fast: library | C | Loop | Slower: library | C | Loop |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `masked_load` | 1 | 38 | 36 | 34 | 47 | 43 | 40 |
|  | 4 | 76 | 75 | 77 | 88 | 84 | 85 |
|  | 8 | 28 | 24 | 136 | 40 | 34 | 144 |
|  | 1 to 31, mixed | 63 | 106 | 260 | 88 | 129 | 279 |
|  | 64 | 56 | 54 | 901 | 81 | 78 | 945 |
|  | 64, all on | 52 | 48 | 160 | 78 | 70 | 210 |
|  | 1,000 | 465 | 477 | 13,382 | 727 | 737 | 13,855 |
|  | 1,000, all on | 448 | 429 | 2,092 | 736 | 718 | 2,693 |
| `masked_store` | 1 | 39 | 37 | 37 | 46 | 42 | 42 |
|  | 4 | 47 | 76 | 78 | 55 | 84 | 84 |
|  | 8 | 29 | 24 | 130 | 39 | 34 | 139 |
|  | 1 to 31, mixed | 52 | 104 | 251 | 72 | 141 | 286 |
|  | 64 | 59 | 58 | 877 | 78 | 73 | 937 |
|  | 64, all on | 56 | 48 | 124 | 77 | 72 | 178 |
|  | 1,000 | 589 | 538 | 13,079 | 668 | 755 | 13,505 |
|  | 1,000, all on | 581 | 524 | 1,772 | 680 | 747 | 2,472 |
| `gather` | 1 | 56 | 45 | 37 | 73 | 54 | 46 |
|  | 4 | 64 | 99 | 83 | 79 | 103 | 90 |
|  | 8 | 41 | 33 | 142 | 58 | 48 | 158 |
|  | 1 to 31, mixed | 72 | 153 | 268 | 105 | 192 | 292 |
|  | 64 | 83 | 75 | 940 | 121 | 123 | 995 |
|  | 64, all on | 82 | 74 | 194 | 123 | 118 | 290 |
|  | 1,000 | 836 | 881 | 13,988 | 1,242 | 1,308 | 14,524 |
|  | 1,000, all on | 830 | 864 | 2,570 | 1,199 | 1,273 | 3,701 |
| `scatter` | 1 | 48 | 45 | 37 | 62 | 55 | 48 |
|  | 4 | 57 | 95 | 80 | 81 | 106 | 93 |
|  | 8 | 41 | 33 | 135 | 57 | 48 | 147 |
|  | 1 to 31, mixed | 64 | 143 | 257 | 93 | 171 | 275 |
|  | 64 | 82 | 79 | 878 | 127 | 124 | 921 |
|  | 64, all on | 81 | 75 | 160 | 120 | 115 | 236 |
|  | 1,000 | 763 | 832 | 13,002 | 1,211 | 1,241 | 13,530 |
|  | 1,000, all on | 807 | 846 | 2,094 | 1,113 | 1,186 | 3,199 |

- **At 1,000 elements** `masked_load`, `gather` and `scatter` take from 5% longer than C
  to 8% less time. `masked_store` runs plain Crystal, which is 9% to 11% behind on the fast
  cores and 9% to 12% ahead on the slower ones.
- **At 64 elements** the calls are up to 8 cycles behind C on both kinds of core. Most of
  that is the argument checks and the choice of a kernel. With the mask all on, C's
  `masked_store` is also faster in itself on the fast cores.
- **The loop** guesses each bit of a random mask, and half the guesses are wrong.
- **A copy of the dispatcher for `Auto`.** The first version made two real calls in
  its checks, so it saved and restored 12 registers. A second copy without them took
  3 to 5 cycles off `masked_load` and `masked_store`.
- **8 to 15 elements.** `masked_store` and `gather` first went one element at a time
  there. Two overlapping blocks of 8 took 29% to 60% off.

### Counting loops and the other `ld1` loops

Ten more NEON loops loaded 64 bytes with four-register `ld1`. Changing them
all to `ldp` helped two, over three pairs of builds with nine alternating
runs each. `count_byte` took 0.78-0.95 of its time from 128 bytes to 4 KiB.
`count_byte_range` took 0.79 at 64 bytes and 0.86 at 128, and was level
elsewhere. Those two changed. The search loops and `count_byte_class` were
level from 1 KiB and moved both ways below it, as unchanged code did, so
they keep `ld1`.

### Changed rectangle of an image

One way to find the rectangle that changed between two RGBA frames is to
search each changed row from both ends. That loses on fully changed frames,
where every row takes two short searches.
[`examples/changed-rectangle.cr`](../../examples/changed-rectangle.cr) grows one
box instead, and stops once it is as wide as the frame.

The table gives median ns per call over seven alternating runs on the M5 Pro.
*Row scan* searches each changed row from both ends with 8-byte words. *Growing
box* uses the example's method. *Without SIMD.cr* is that method on 8-byte words
and `memcmp`. All three returned the same rectangles.

| Frame | Changed | Row scan | Growing box | Without SIMD.cr |
| --- | --- | ---: | ---: | ---: |
| 16 × 16 | unchanged | 18 | 12 | 18 |
| 16 × 16 | one pixel | 57 | 42 | 66 |
| 16 × 16 | small box | 51 | 62 | 69 |
| 16 × 16 | scattered | 50 | 69 | 69 |
| 16 × 16 | middle half | 43 | 130 | 123 |
| 16 × 16 | diagonal | 57 | 120 | 107 |
| 16 × 16 | every pixel | 25 | 12 | 10 |
| 128 × 128 | unchanged | 1,147 | 671 | 1,147 |
| 128 × 128 | one pixel | 3,505 | 847 | 2,738 |
| 128 × 128 | small box | 2,997 | 1,030 | 1,989 |
| 128 × 128 | scattered | 2,319 | 868 | 725 |
| 128 × 128 | middle half | 1,294 | 1,154 | 1,352 |
| 128 × 128 | diagonal | 2,854 | 1,155 | 2,592 |
| 128 × 128 | every pixel | 192 | 12 | 10 |
| 800 × 600 | unchanged | 35,264 | 32,319 | 35,667 |
| 800 × 600 | one pixel | 106,611 | 39,139 | 75,764 |
| 800 × 600 | small box | 86,583 | 39,250 | 64,111 |
| 800 × 600 | scattered | 92,014 | 1,278 | 1,320 |
| 800 × 600 | middle half | 53,070 | 23,139 | 26,819 |
| 800 × 600 | diagonal | 87,667 | 23,111 | 74,500 |
| 800 × 600 | every pixel | 1,004 | 12 | 10 |

From 128 × 128 the growing box was faster in every case, including 4,096
× 16 frames whose final loads cross pages. **On 16 × 16 frames it can be
slower,** by up to 88 ns. A caller with many tiny images should keep the row
scan for them.

## NEON reverse search on the M5 Pro

**Keep the current wrapper and loop.** A page check sped up short searches
when the first reverse load spanned two pages but slowed ordinary hot
calls. A [later wrapper change](#reverse-search-after-a-forward-hit)
improved reverse-only hits and slowed some callers after a forward hit.
The [matched links](#holding-the-caller-addresses-fixed) preserved that
loss. The [result-only trial](../reviews/2026-12-23-neon-paths/README.md)
stopped after an unchanged control failed, before candidate timing.
The original experiments used `b12569e` on an Apple M5 Pro with 16 KiB pages,
macOS 27.2, Crystal 1.22.3 and LLVM 23.1.7.
See the [design](MISMATCH-BOUNDS.md) and [current plan](CAPABILITY-PLAN.md#neon-reverse-search-experiment).

The first comparison changed only [NEON.last_mismatch](../../src/SIMD/backends/ARM/NEON/byte-search.cr).
One candidate used a fixed 4 KiB boundary. The other queried the OS page
size once. At lengths of at least 64 bytes, if either final load would
cross the chosen boundary, the kernel scanned the last 16 bytes one
byte at a time from right to left.
If all 16 matched, the original loop resumed at the preceding block.
Both candidates kept the public checks and dispatch.

Times below are median ns per call, including caller and loop overhead,
for 16,384-byte buffers. Offsets are the two **exclusive ends** modulo
the OS page size. Depth `d` changes only bytes `d` and `n - 1 - d`.
The pair calls `first_mismatch`, then `last_mismatch` only on a hit.
Compare within each row. Each shown baseline control passed.

| Inputs and public calls | Ends | Depth | Current | Fixed 4 KiB | OS page |
| --- | --- | ---: | ---: | ---: | ---: |
| 16 rotating pairs, first then last | +8/+8 | 0 | 37.76 | 11.84 | 11.56 |
| 16 rotating pairs, first then last | +8/+8 | 3 | 37.80 | 11.69 | 11.49 |
| 16 rotating pairs, last | +8/+8 | 3 | 35.83 | 3.65 | 3.74 |
| 16 rotating pairs, last | +0/+8 | 3 | 26.16 | 3.41 | 3.56 |
| One hot pair, last | +8/+8 | 3 | 20.25 | 3.53 | 3.53 |
| One hot pair, last | +3/+5 | 3 | 20.65 | 3.53 | 3.47 |
| One hot pair, last | +0/+0 | 3 | 2.53 | 2.85 | 2.91 |
| One hot pair, last | +4099/+4101 | 15 | 2.62 | 6.49 | 2.87 |

- **Real splits.** The rotating study targeted real initial reverse splits
  at lengths of at least 64 with changes at depths 0, 3 or 8 where sampled.
  The OS check won all 12 rounds on each of those 26 cases. Nineteen met
  the gain and noise requirements. Seven had noisy controls. At 64 bytes
  and +8/+8, depth three, the paired call fell from 54.61 to 37.39 ns.
  The forward 64-byte group also crossed and remained unchanged.
- **False triggers.** Only 15 of the 60 end offsets flagged by a fixed
  4 KiB rule actually split a page here. On the last row the fixed check
  forced a full scalar block. It lost all 12 rounds, with paired time ratio
  2.484 (interval 2.432–2.612). The OS check avoided that scalar block.
- **Ordinary cost.** At +0/+0, depth three, the OS check lost 11/12 hot
  rounds. The median paired cost was +0.369 ns, ratio 1.147 (1.060–1.174).
  The corresponding split at +8/+8 saved 16.576 ns. A linear mix of
  just these two hot cases breaks even at about 2.2% split calls. Two
  independent uniform end offsets would split at least one load about
  0.183% of the time. A page-sized stride can repeat a split every time.
  These illustrations supply neither a workload distribution nor a cutoff.

Each study balanced four release binaries over 12 rounds, including an
independent duplicate of the baseline. The rotating study took three
samples after warmup, the hot study five. The table takes the median of
process medians. Ratios and differences pair those medians by round
before summarizing. Intervals span the third through tenth ranked values.
The studies ran on a shared host. Treat these as directional results.

The original screen required a duplicate ratio interval within 0.95–1.05.
Targeted gains required upper bounds below 0.80 and −0.5 ns. Other cases
could clear with an upper ratio at most 1.05 **or** an upper cost at most
0.5 ns. That allowed the aligned slowdown above. For the OS check, 101 of
134 protected rotating cases were noisy, five were unresolved and 28
cleared. Of 38 protected hot cases, 25 were noisy and 13 cleared. Long
equal scans remain unresolved.

Each binary passed 217,406 guarded and ordinary cases in both argument
orders, plus 24 reverse dispatch checks, with NEON enabled and again with it
masked. Assembly inspection confirmed the timed wrappers consumed the
public results. These experiments did not rerun the full suite or other
platforms.

### Joint mismatch prototype

The earlier `mismatch_bounds` prototype combined dispatch, endpoint byte
and word checks, trimming and page checks. In the 32-pair plain study,
immediate differences at both ends of 16 KiB buffers at +8/+8 took
57.593 ns with the public pair, 5.518 ns with independent caller checks
and 5.162 ns with the prototype. With differences three bytes in, two
variants took the same word shortcut but measured 12.461 and 4.356 ns.
Inlining differed. Neither trimming nor the split check ran on that
shortcut.

Recomputing 10,080 plain and 5,832 row samples reproduced all 54 published
values in the original proposal. Counts below compare median paired time
ratios over six processes with three samples each. Each workload counts
once. The 16-row study used a separate binary and omitted all-equal frames.

| Comparison | Workloads where the first method was slower |
| --- | ---: |
| Shared dispatch over existing helpers vs public pair | 63/80 plain |
| Full prototype vs public pair | 28/80 plain, including 11/12 equal |
| Full prototype vs public pair | 32/81 row workloads |
| Full prototype vs 8-byte word scan | 54/81 row workloads |

The better order varied by workload. Independent endpoint checks beat
the joint byte check on 44/80 plain cases. The joint/independent time
ratio ranged from 0.903 to 1.247, with a median of 1.006. Word-first
beat byte-first on 48/81 row cases. The byte-first/word-first ratio
ranged from 0.759 to 1.233, with a median of 1.004. On aligned rows
the full prototype/public ratio rose from 1.002 at depth seven to 1.551
at eight. No ordering earned general adoption.

### Checks on the proposed alignment test

An isolated release probe on the same M5 Pro added the proposed alignment
test to the OS-page check. It passed 539,496 reverse comparisons with
NEON enabled and again with NEON masked. In this binary LLVM inlined the
helper. The aligned branch skipped the page-mask load. The probe did
**no timing**. It establishes feasibility for this caller and compiler.

The [alignment experiment](MISMATCH-BOUNDS.md#alignment-shortcut)
used a different interval method. Applied retrospectively to the original
12 rounds, 95% percentile bootstrap intervals for the median duplicate
ratio extended beyond the ±5% band in 96/160 rotating and 18/42 hot
cases. At +131/+133, depth three, the hot OS-page reference ratio interval
was 1.112–1.178 with a duplicate interval of 0.975–1.049. The aligned
shortcut cannot run on those addresses. This sensitivity check motivates
an early unaligned test and a pilot with unchanged code. The original
study still classifies this case as noisy.

### Alignment shortcut results

**Reject the shortcut.** With both final loads crossing a page, testing
alignment before the OS-page check preserved the large gain. On a single
hot pair the candidate lost all 64 rounds on both ordinary placements.
Even the lower bounds of the slowdowns exceeded the 5% limit.

These are standalone public `SIMD.last_mismatch` calls on the same M5 Pro
at `n = 16384`, differing at bytes 3 and 16380. Each time column gives
the median of process medians in ns. The OS column checks the page
directly. The shortcut checks 16-byte alignment first. Ratios and signed
differences compare the shortcut with current code within each round.
Brackets give per-case 95% percentile bootstrap intervals over matched
rounds.

| Pairs | End offsets | Current | OS | Shortcut | Time ratio | Difference (ns) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| One hot | +0/+0 | 2.64 | 3.15 | 3.11 | 1.168 [1.151, 1.186] | +0.46 [+0.41, +0.49] |
| One hot | +131/+133 | 2.67 | 3.17 | 3.34 | 1.246 [1.220, 1.271] | +0.66 [+0.59, +0.71] |
| One hot | +8/+8 | 20.41 | 3.94 | 3.90 | 0.190 [0.187, 0.193] | −16.55 [−16.74, −16.37] |
| 16 rotating | +0/+0 | 5.65 | 5.41 | 5.44 | 0.958 [0.937, 0.970] | −0.24 [−0.35, −0.17] |
| 16 rotating | +131/+133 | 10.14 | 8.80 | 8.50 | 0.848 [0.834, 0.870] | −1.51 [−1.69, −1.29] |
| 16 rotating | +8/+8 | 37.85 | 3.92 | 3.95 | 0.105 [0.102, 0.106] | −33.97 [−34.28, −33.52] |

The aligned branch skipped the mask load in the timed binary. Compared
with the OS check alone, its hot aligned ratio was 0.984 [0.976, 1.003].
The hot unaligned path still checked the page after the alignment test,
with ratio 1.055 [1.028, 1.072] against the OS check. At +8/+8 neither
working set showed a clear further gain over the OS check alone.

Two unchanged builds first cleared 15 of 16 calibration cases. A hot
16 KiB equal scan varied between two timing modes. A separate 160-round
calibration with three times as many calls per sample cleared both equal
scans. The comparison then used four release processes per round in
balanced order, seven samples after warmup, and no pilot samples. All six
duplicate/current intervals fit inside 0.95–1.05. The two regressions
stopped timing before broader placements, conditional pairs or mixed
workloads. The equal scans in calibration measured unchanged code only.

Each build passed 979,050 native cases in both argument orders for
standalone and paired calls, then passed again with NEON masked. The
shortcut passed 70 focused examples per debug/release and mask setting.
Extended Linux Arm64 VM guards passed on 4 KiB pages, including the
deliberate fault control. Linux performance was untested.

### Bounded suffix experiments

**Keep the existing loop.** The two-word variant passed 68 of 72 distinct
standalone workloads. Four passing 64-byte workloads appeared in both
the ordinary and boundary grids with different sample durations. Across
76 checks there were three regressions and one inconclusive result.
That stopped the comparison before long scans and conditional pairs.

The [two-word candidate](MISMATCH-BOUNDS.md#choosing-the-first-load-width)
cleared all ten depth-three cases, including two placements where an
unconditional 16-byte load can cross a page on both inputs. It also
cleared the following 12 ordinary calls. The table shows all ten
depth-three cases at 16 KiB from the first two stages, followed by the
two equal cases that stopped the previous variants. As above, times are
median ns per public `last_mismatch` call. Ratios compare process medians
within each round. Brackets show per-case 95% bootstrap intervals.

| Pairs | End offsets | Input | Current | Two words | Time ratio |
| --- | --- | --- | ---: | ---: | ---: |
| One hot | +0/+0 | Depth 3 | 2.64 | 2.08 | 0.787 [0.774, 0.794] |
| 16 rotating | +0/+0 | Depth 3 | 5.63 | 4.13 | 0.737 [0.724, 0.749] |
| One hot | +131/+133 | Depth 3 | 2.66 | 2.13 | 0.799 [0.792, 0.809] |
| 16 rotating | +131/+133 | Depth 3 | 9.86 | 5.72 | 0.578 [0.567, 0.586] |
| One hot | +8/+8 | Depth 3 | 20.23 | 2.06 | 0.101 [0.099, 0.102] |
| 16 rotating | +8/+8 | Depth 3 | 37.61 | 4.12 | 0.110 [0.109, 0.112] |
| One hot | +0/+8 | Depth 3 | 13.01 | 2.09 | 0.160 [0.157, 0.161] |
| 16 rotating | +0/+8 | Depth 3 | 24.47 | 2.17 | 0.089 [0.088, 0.090] |
| One hot | +3/+5 | Depth 3 | 20.21 | 2.13 | 0.104 [0.102, 0.105] |
| 16 rotating | +3/+5 | Depth 3 | 37.83 | 5.81 | 0.153 [0.152, 0.155] |
| 16 rotating | +0/+0 | Equal 64 B | 3.76 | 3.66 | 0.973 [0.967, 0.990] |
| 16 rotating | +0/+0 | Equal 256 B | 7.81 | 7.70 | 0.988 [0.969, 1.007] |

**What changed across the experiments**

- Inlining the NEON helper helped hot calls. Both the inlined page check
  and a [conservative address filter](https://sourceware.org/pipermail/glibc-cvs/2021q2/073156.html)
  regressed on ordinary rotating pairs. An eight-byte XOR probe cleared
  the aligned rotating case but left +131/+133 unresolved. Four individual
  byte loads per input had the opposite tradeoff, losing 33.8% on aligned
  rotation.
- Selecting the probe by alignment protected both placements. The variant
  that reread the final block after an equal word lost 49.3% at 64 bytes
  and 7.9% at 256 bytes on rotating equal inputs. A selector based on
  64-byte blocks also failed both cases.
- Comparing the preceding word on equality let the loop skip 16 verified
  bytes on aligned inputs. The separate experiment with a 64-byte vector
  comparison after the first probe lost 21.4% on rotating 64-byte equality
  and 25.9% on a hot depth-15 hit at +4099/+4101.

**Where the two-word candidate stopped.** All 54 boundary controls
cleared. The four misses were on 16 rotating pairs ending at +0/+0.
At 256 bytes, the last difference at depth 15 was inside the two words
and passed with a ratio of 0.943 [0.934, 0.956]. Moving one byte farther
required a return to the vector loop.

| Input | Current (ns) | Two words (ns) | Time ratio | Decision |
| --- | ---: | ---: | ---: | --- |
| Equal 17 B | 4.28 | 4.94 | 1.157 [1.147, 1.166] | Regression |
| Equal 65 B | 5.14 | 5.43 | 1.054 [1.047, 1.062] | Inconclusive |
| 256 B, depth 16 | 7.08 | 8.59 | 1.205 [1.187, 1.223] | Regression |
| 256 B, depth 17 | 7.13 | 8.57 | 1.200 [1.172, 1.216] | Regression |

**Extending the word scan.** Two new diagnostic builds kept the same
first 16 bytes on aligned ends. Returning to NEON after 32 equal bytes
cleared rotating depths 16 and 17, but hot hits at 32 and 33 lost 19.2%
and 19.5%. Keeping aligned ends on words for the entire scan lost 94.6%
on hot equal 256-byte inputs. Both variants retained the same unaligned
probe. At +3/+5 with rotating pairs, the 32-byte variant took 5.99 ns
against 39.44 ns at depth three. At depth four it took 44.09 ns against
39.33 ns. Four equal bytes left the original split load in its path.

**Call placement and a later page check.** Keeping the whole helper out
of line produced 12 regressions across 32 diagnostic cases. Moving only
the vector continuation out of line left two regressions and seven
unresolved cases. Two further builds checked a remaining prefix of one
to eight bytes with a word at byte zero. Both lost over 40% on rotating
17-byte equality. In one of these builds the OS-page check ran only after
four equal bytes on the unaligned path. This protected the rotating
+3/+5 depth-four case (39.56 to 3.53 ns) but lost 26.4% on a hot
+131/+133 call at the same depth. That build regressed in 15 of 56
cases. The benefit on page splits survived changes in which helpers
were inlined. The ordinary-call costs varied considerably. A later
[link experiment](#reverse-search-after-a-forward-hit) moved the compiled
code without changing the source.

The first comparison used eight builds, then four per stage including
two unchanged controls. Across 16 experimental builds, each of 11 stages
ran 64 balanced rounds with seven samples per process. All control
intervals passed. The runner paused between processes when it detected
competing builds and preserved every completed sample. This was a shared
host. The candidates evolved between stages.
These results describe the tested binaries and placements. They do not
isolate the latency of a single instruction or predict a consumer mix.

Each experimental binary passed 979,050 native cases with NEON enabled
and again masked. Both the one-word alignment selector and the two-word
candidate passed 70 focused examples in each of four macOS configurations,
then the 4 KiB Linux Arm64 VM guard suite with its deliberate fault
control. Linux performance and a full suite were outside these trials.

### Reverse search after a forward hit

On 16 rotating pairs ending at +131/+133, moving the trace call sped up
`last_mismatch` alone but slowed the caller that ran `first_mismatch`
first. In this [wrapper study](../reviews/2026-12-22-neon-wrapper/README.md)
on the M5 Pro, `leaf` put tracing on a separate return path. The untraced
stack frame shrank from 80 to 16 bytes and the NEON kernel stayed out
of line. `cut` added a Darwin guard for a split in either final 16-byte
load. Each build passed 99 of 100 initial standalone comparisons. The
remaining control was noisy.

The table uses 16 rotating pairs of 16 KiB slices differing at bytes 3
and 16380. Ends are exclusive offsets modulo 16384. Times are median ns
per invocation at the original code position. Each process supplied the
median of seven samples. Ratios are the medians of test/current over 64
matched rounds, with individual 95% bootstrap intervals. Compare within
rows. The [standalone](../reviews/2026-12-22-neon-wrapper/screenlong.csv)
and [conditional](../reviews/2026-12-22-neon-wrapper/transfer.csv) studies
used the same binaries in separate rounds.

| Public calls | Ends | Current | Trace moved (`leaf`) | `leaf` ratio | Also guarded (`cut`) | `cut` ratio |
| --- | --- | ---: | ---: | --- | ---: | --- |
| Last | +131/+133 | 10.569 | 4.343 | 0.410 [0.407, 0.414] | 4.272 | 0.405 [0.399, 0.411] |
| First, then last on a hit | +131/+133 | 10.173 | 14.184 | 1.381 [1.360, 1.396] | 13.817 | 1.356 [1.347, 1.369] |
| First, then last on a hit | +8/+8 | 39.294 | 51.736 | 1.316 [1.307, 1.326] | 7.461 | 0.190 [0.187, 0.192] |

Repeating **one pair** at +131/+133 changed the conditional `leaf`
ratio from 1.381 to 0.899 [0.893, 0.908] at the original code position.
With 16 rotating pairs ending at +0/+0, the same ratio was 0.943
[0.934, 0.959]. The slowdown depended on both working set and placement.

At +131/+133 both final loads cross 128-byte line boundaries within
their respective pages. The [modeled accesses](../reviews/2026-12-22-neon-wrapper/paired.csv)
matched across all three builds. Moving the code 44 bytes left the
conditional ratios at 1.340 for `leaf` and 1.311 for `cut`. At +8/+8
both final loads cross OS pages. The guard avoids both split loads.

The study ran 78 conditional jobs at each of two code positions. Under
the 5% rule, `leaf` regressed on the same 11 jobs at both positions
(22 of 156 comparisons). `cut` regressed on two unequal jobs at both
positions and one equal job at one position. The equal case never ran
the reverse search. One further `cut` interval straddled the limit.
The unequal cases alone rule out both variants.

Two experiments show why the placement matters.

- **Data position.** At 256 bytes and depth 16, the earlier two-word
  method took 1.168 and 1.251 times the baseline with common end offsets.
  [Spreading the offsets](../reviews/2026-12-22-neon-wrapper/offsets/comparisons.csv)
  by 128 bytes per pair gave ratios of 0.883 and 0.853 at the same links.
- **Code position.** Forcing inlining with the trace change (`leafin`)
  regressed on nine equality comparisons. In a [separate relink study](../reviews/2026-12-22-neon-wrapper/placement/comparisons.csv)
  of that object, 256 equal bytes took 9.892–10.115 ns in the four
  placements where the 44-byte loop crossed a 4 KiB boundary and
  6.453–6.798 ns in the ten others. Relinking also moved the surrounding
  code, so the timings cannot identify a single instruction or hardware
  mechanism responsible for the difference.

The shared-host timings measure throughput in these loops. The
[verification record](../reviews/2026-12-22-neon-wrapper/README.md#correctness-and-verification-limits)
separates native Apple Arm execution, Linux VM guards, translated x86-64
and cross-compilation. No new consumer timings were taken.

### Holding the caller addresses fixed

The [four-job experiment](../reviews/2026-12-23-neon-paths/README.md)
used the original executables at two placements. The trace change made
the conditional caller 34–36% slower when 16 pairs shared the same
offsets, but 7.5–9.5% faster when offsets were spread by 128 bytes per
pair. The jobs changed bytes 3 and 16,380 of 16 KiB inputs. Both
reverse loads crossed a cache line within a page in either layout.

The original links differed in where they put the helper and timing
code. A separate experiment matched all 417 common function entries
at each of four placements. The conditional slowdown persisted at all
four. The table gives the median paired time ratios over 96 rounds and
individual 95% bootstrap intervals for the two placements also traced
with CCI. A ratio above one means slower.

| Layout | Caller | Position a | Position c, shifted 44 bytes |
| --- | --- | ---: | ---: |
| Shared | After a forward hit | 1.374 [1.355, 1.399] | 1.387 [1.371, 1.411] |
| Spread | After a forward hit | 0.909 [0.899, 0.929] | 0.939 [0.912, 0.950] |
| Shared | Reverse only | 0.409 [0.405, 0.414] | 0.433 [0.427, 0.437] |
| Spread | Reverse only | 0.893 [0.864, 0.906] | 0.915 [0.904, 0.925] |

At a, [instruction traces](../reviews/2026-12-23-neon-paths/README.md#executed-instructions)
show the same reduction of 20 instructions per call in all four rows.
At c the trace covered the shared conditional row. The timing changes
do not follow from this count. No debugger timings enter the table.

### Reverse search evidence

The [M5 Pro calibration](../reviews/2026-12-24-neon-calibration/README.md) measured
unchanged code. On 16 rotating pairs, a direct hit in the first reverse
window took 4.88–5.02× as long at shared interior page offsets as at
spread offsets. Both initial loads stayed within pages. In a separate comparison,
splitting both initial loads across pages took 24.24–24.56× as long as
ending both slices on a page boundary. The [offline replay](../reviews/2026-12-24-neon-calibration/README.md#offline-replay)
keeps the direct search and the caller that searches forward first separate.

The [technical review](../reviews/2026-12-22-neon-reverse/README.md) connects
the first page-crossing result to the 16 NEON experiments and includes the
[full results](../reviews/2026-12-22-neon-reverse/checks.csv),
[same-round comparisons](../reviews/2026-12-22-neon-reverse/contrasts.csv)
and [independent review prompt](../reviews/2026-12-22-neon-reverse/CLAUDE-REVIEW-PROMPT.md).

The sibling `SIMD.cr-archive/` held the following local records. On 26 December
2026 the owner deleted all of them except `bounds-reconcile` and `bounds-audit`.
The written reports of the others are in `2026-12-26-old-reports/` there.

- `2026-12-22-neon-four-jobs.xk9wj4Mc/` holds the four archived jobs
  and the separate 14-job follow-up that exceeded its core-placement limit.
- `2026-12-22-neon-cci.VJuJZTNs/` holds the matched links and the
  synthetic register experiments. The [23 December review](../reviews/2026-12-23-neon-paths/README.md)
  includes the later CCI traces and a replay of the independent pilot.
- `2026-12-22-neon-wrapper.rECsWDZY/` holds the wrapper, caller,
  data-layout and code-position studies. The [replay instructions](../reviews/2026-12-22-neon-wrapper/REPRODUCE.md)
  cover both the full archive and `neon-wrapper-review.zip`. The
  [decision tables](../reviews/2026-12-22-neon-wrapper/TABLES.md) include
  held comparisons. The original executables are in the full archive.
- `2026-12-22-reverse-search.kZ9XSbMd/` contains the prior-art reports,
  isolated patches, per-stage controls, raw samples, assembly and replay
  instructions. See `README.md` for the run order and `sources.md` for
  source links. The tables use `next0.csv` through `next3.csv`. See
  `handover.csv` for the longer word scans, `placement.csv` for the call
  boundaries and `delayed.csv` for the final two builds.
- `2026-12-22-neon-align.IEXeqOGl/` holds the two calibration runs,
  the six-case comparison in `entry.csv`, source, patches, emitted code,
  guard logs and replay steps in `README.md`. Run `python3 -I audit.py`
  there to check the intervals and decisions from the raw samples.
- `2026-12-22-bounds-reconcile.AQtWPOHG/` contains the isolated patches,
  build logs, disassembly, protocols, raw CSVs and per-case decisions in
  `reverse/` and `hot/`. Run `python3 -I verify.py` there to check both.
- `2026-12-22-reverse-plan.chnTZecD/` contains the alignment probe,
  emitted code and page geometry checks in `design-review/`. See
  `evidence-review/` for the independent calculations and replay steps.
- `2026-12-22-bounds-audit.6nN7YSrp/` contains both independent reviews
  under `claude/output/` and `gemini/output/`. Each input includes the
  original design blob `8cf128656a5e03436982ef9e77e6aed45334b464`.
  To recheck the retired tables, run the following from the SIMD.cr root.
  The checker reads the proposal relative to its working directory.

```sh
archive=$(cd ../SIMD.cr-archive && pwd)
input="$archive/2026-12-22-bounds-audit.6nN7YSrp/gemini/input"
review="$archive/2026-12-22-bounds-reconcile.AQtWPOHG"
(cd "$input/repo" && python3 -I "$review/check.py" "$input/evidence")
```

## Half precision, matrix endpoints and reverse scans on the M5 Pro

These are local release measurements of the [first capability
wave](CAPABILITY-PLAN.md) over `6f47323` on an Apple M5 Pro, macOS 27.2,
Crystal 1.22.3 and LLVM 23.1.7. The machine was shared. Our builds and
emulators had stopped, but other tests were running. The host was 74%
idle before timing and 69% idle afterwards. Treat small differences as
exploratory. The local archive `2026-12-22-SIMD-implementation.E7yfzzrs/`
contains the probes in `bench/` and final results in `bench/integrated/`.

### FP16 fused multiply-add

[The public benchmark](../../tools/benchmark-half-precision.cr) alternated six
pairs of processes with `arm_fp16` masked and enabled. Each process reports
the median of seven samples. The table gives median nanoseconds per call
on disjoint slices with explicit `NEON` and median paired speedups.

| Elements | Widened | Native FP16 | Speedup |
| ---: | ---: | ---: | ---: |
| 7 | 27.60 | 4.63 | 6.00× |
| 8 | 5.03 | 4.16 | 1.21× |
| 1,024 | 363.26 | 48.92 | 7.46× |
| 1,031 | 383.18 | 50.25 | 7.67× |

Native FP16 won all six pairs for each row and each of the three exact
input aliases. The benchmark restores aliased buffers outside timing.
`Auto` still uses Scalar below eight. Both processes take that same path,
so this comparison alone cannot select a new cutoff.

### Half storage in Float32 graphs

[The storage benchmark](../../tools/benchmark-half-storage.cr) decodes,
scales, offsets, clamps and narrows with separate Float32 multiply and
add. The staged path performs three public calls. Each of three processes
measured all six orders of the variants. Values are median nanoseconds
per transform across those process medians.

| Format | Elements | One pass | Staged, reused scratch | Staged, fresh scratch |
| --- | ---: | ---: | ---: | ---: |
| FP16 | 16 | 4.01 | 5.90 | 35.77 |
| FP16 | 1,024 | 122.40 | 157.27 | 1,307.70 |
| BF16 | 16 | 4.73 | 6.27 | 29.59 |
| BF16 | 1,024 | 167.36 | 188.88 | 1,430.91 |

The one-pass median was lower at all 15 sampled lengths per format.
Both one pass and reused scratch reported zero bytes allocated per call.
Fresh scratch reported 4,112 bytes at 1,024 elements. With `arm_bf16`
disabled, the one-pass BF16 time there rose to 303.51 ns.

The initial NEON map sent up to 31 elements to a scalar loop. It took
28.10 ns at 16 FP16 elements. Processing each complete four-lane vector
leaves at most three scalar conversions. The fixed grouping of reductions
is unchanged.

```sh
out=$(mktemp -d)
crystal build --release --no-debug tools/benchmark-half-precision.cr -o "$out/half-precision"
"$out/half-precision" --fma
SIMD_DISABLE_FEATURES=arm_fp16 "$out/half-precision" --fma
crystal build --release --no-debug tools/benchmark-half-storage.cr -o "$out/half-storage"
"$out/half-storage"
SIMD_DISABLE_FEATURES=arm_bf16 "$out/half-storage"
```

### Matrix and byte operations

Six alternating process pairs compared 34 matrix and dot cases with the
baseline in each of two configurations, SME enabled and masked. All
routes matched within each configuration. Median
current-to-baseline time ratios across cases were 1.003 and 1.000,
respectively. The 4×4×5 GEMM cost more in all six unmasked pairs, from
13.79 to 14.63 ns for Float32 and 14.69 to 15.71 ns for Float64.
The 8×32×32 Float64 SME case rose from 137.89 to 144.07 ns. The 80×1,024
quantized SME2 GEMV ratios ranged from 0.86 to 1.74, too variable to infer
a stable effect. The endpoint fixes retain the existing shape thresholds.

On two unaligned 4,096-byte slices, `SIMD.last_mismatch` took 127 ns for
equal slices and 132 ns for a difference at byte zero. Explicit Scalar
took 989 and 1,025 ns. A difference at the very last byte favored Scalar
at 0.36 ns against 0.78 ns for `Auto`. These are repeated calls on the same
input in a fixed variant order, with three runs of five samples each.

Alignment matters for that last-byte case. With 65,536-byte inputs,
the median was 1.42 ns when both final NEON loads ended on a page
boundary and 19.87 ns when both straddled a 16 KiB boundary. A separate
trial checked the last byte before the vector loop. That helped last-byte
hits but raised the median paired cost of equal 16-byte inputs by 43%
and equal 32-byte inputs by 36%. The implementation retains the vector
loop without a separate last-byte check.

## Elementwise dispatch and byte-safe access

On Apple M5 Pro, macOS 27.2, Crystal 1.22.1 and LLVM 23.1.4, the
eight-element `SIMD.add(Float32)` call took **12.2% less time** in
release than at `835faa5`. This was the predeclared target, with the
backend omitted and the fresh destination at +8 bytes. The paired
time ratio was 0.878 with a 95% bootstrap interval of 0.874–0.891.
All 303 restarted comparisons favored the candidate across three build
pairs. The [matching controls](../reviews/elementwise-p0/README.md) measured
1.002 for identical code and 1.052 for 5% extra work.

In the shorter [56-case grid](../reviews/elementwise-p2/README.md), 48
release cases favored the candidate. All eight intervals at 16,384
elements included parity. The nine-restart identical-code control
missed its precision target. Treat the grid as exploratory. The
longer target check above used 101 restarts per build for both controls
and the candidate. These results cover the tested host and disjoint
inputs. They supersede the [earlier comparison](../reviews/elementwise-p1/README.md)
that grouped seven consistently slower add cases with other uncertain
results on an intermediate source snapshot.

The follow-up [32-bit multiply trials](../reviews/elementwise-followups/README.md)
tested a two-vector NEON kernel with both inline and out-of-line calls.
The inline version took less time at four elements on the M5 Pro but
regressed all twelve cases at lengths 1–3 in both runs. One control missed
parity. The library retains checked Scalar for both 32-bit integer types
on ARM64.

## AVX2 addition through the public API

**Keep both handwritten kernels.** Replacing one `SIMD.add` body with a
Crystal loop increased the cost of many short calls. With 63 bytes the
loop saved 0.34 ns, but with 64 bytes it cost 2.20 ns extra. At 4,096
elements both types were close to parity. Neither replacement delivered a
consistent public benefit. The measurements show no common crossover at
256 elements.

The decision rule required a repeatable improvement in the checked public
call without offsetting losses. A tie kept the existing kernel. The study
left open how much performance to trade for simpler code.

[Run 50888012416](https://github.com/Shaardvarked/SIMD.cr/actions/runs/50888012416)
used three native Linux x86-64 jobs. All reported AMD EPYC 7763 on Azure,
Ubuntu 26.04.1, Crystal 1.22.3 and LLVM 22.1.3. The workers ran on logical
CPU 0 with `SIMD_DISABLE_FEATURES=avx512`. They reused disjoint buffers
with destination offsets of 0 and 8 bytes. The builds used
`--release --no-debug --single-module --mcpu=x86-64`. Each trial retained
the AVX2 feature annotation, pointer signature, validation and dispatch.

The times are ns per public `SIMD.add(dst, a, b)` call. Ratios divide the
Crystal loop time by the handwritten time within each pair. **Above 1 means
the loop was slower.** The direct ratio times the selected implementation
without the public call. Ratios and times were summarized separately.

| Type | Elements | Hand ns | Loop ns | Public ratio | Direct ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| UInt8 | 32 | 7.23 | 8.50 | 1.175 | 1.448 |
| UInt8 | 63 | 12.94 | 12.60 | 0.974 | 0.891 |
| UInt8 | 64 | 7.55 | 9.75 | 1.293 | 1.549 |
| UInt8 | 65 | 8.19 | 10.69 | 1.306 | 1.588 |
| UInt8 | 256 | 9.42 | 9.74 | 1.033 | 1.000 |
| UInt8 | 257 | 9.75 | 10.69 | 1.097 | 1.198 |
| UInt8 | 4,096 | 56.96 | 56.90 | 0.998 | 0.997 |
| Float32 | 8 | 7.24 | 7.87 | 1.088 | 1.224 |
| Float32 | 31 | 8.49 | 10.38 | 1.226 | 1.814 |
| Float32 | 32 | 8.17 | 8.49 | 1.038 | 1.100 |
| Float32 | 256 | 17.21 | 17.35 | 1.013 | 1.041 |
| Float32 | 257 | 17.33 | 17.99 | 1.044 | 1.033 |
| Float32 | 4,096 | 466.04 | 469.27 | 1.001 | 1.003 |

**Where the code differs.** LLVM vectorized both replacement loops. The
linked code checks the distance between pointers and enters a four-vector
loop at 128 bytes for disjoint buffers. The hand kernels also handle
one 32-byte vector at a time, starting at 32 bytes or eight floats.
Both 63 and 64 bytes ran AVX2. The 31-to-32-byte boundary also changed
dispatch from SSE2 to AVX2, so it cannot isolate the cost of a tail.

**In-place calls were not timed.** In both LLVM 22.1.3 replacements, the
pointer checks send `dst == a` or `dst == b` to the scalar loop. The
handwritten kernels can still use vectors for these exact aliases. The
table gives no native in-place timing or estimate for other LLVM versions.

**Repeatability.** A case is one job, type, length and destination offset.
Only calls traced to AVX2 in both variants counted. A win or loss required
the same direction in both run orders across two fresh builds. The loop
was slower in 42 of 54 byte cases, faster in seven and mixed in five.
Six wins were at 63 bytes. For Float32 it was slower in 84 of 90 cases
and mixed in six. These are descriptive counts. The rebuilds reproduced
the same binary hashes, so they did not vary code placement.

**Call overhead.** Subtracting direct from public time gave 58–64% of the
handwritten public time for the tested AVX2 cases below 33 elements. This
estimate depends on the call site. At eight floats the paired worker gave
61%, while the separate [wrapper probe](../../tools/elementwise/overhead.cr)
gave 48%. Even the unchanged Scalar and SSE2 control cases ranged from
0.918 to 1.243 on direct calls, versus 0.996 to 1.005 on public calls.
There is no general 33-element cutoff here.

**Reproduction.** On an AVX2 Linux host, run
`python3 -I tools/elementwise/compare_add.py OUT` in a checkout of the
[benchmark commit](https://github.com/Shaardvarked/SIMD.cr/tree/5eb0473dfd91ace779aba4ca11cb02878ada2063).
Its [workflow](https://github.com/Shaardvarked/SIMD.cr/blob/5eb0473dfd91ace779aba4ca11cb02878ada2063/.github/workflows/bench.yml)
also ran the independent benchmarks and 60 release examples per variant
on each host. The [paired results](../reviews/elementwise-add/timings.csv)
cover 30,720 pairs. AB ran the hand kernel first and BA the loop first.
Each row takes the median of five worker restart medians, each based on
four pairs in that order. The table takes the median across both orders
and builds per case, then across the six cases per type and length.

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

These numbers describe this machine only. The x86-64 numbers (SSE2 to
AVX-512) are from GitHub's runners, with their own environment table, in
[x86-64 on CI runners](#x86-64-on-ci-runners-examplesbenchmarkcr-toolsbenchmark-versus-autovectorizationcr);
run the same two commands on the target CPU before making a decision, and
record a new environment header when you do.

## Methodology

The following procedure applies to `examples/benchmark.cr` and
`tools/benchmark-versus-autovectorization.cr`. Other drivers can use
different checks, warm-ups and sample statistics.

- The drivers build buffers once and reuse them across timed calls.
- Three untimed warm-up calls precede measurement (avoids timing first-call
  dispatch or page-fault costs).
- Five samples are taken per case and the **median** is reported, not the best.
- Before timing each case, the drivers check results against a scalar
  implementation, a plain loop or a Float64 reference sum. A mismatch raises.
- `examples/benchmark.cr` reports nanoseconds per call at 19 sizes; the table
  below keeps four sizes (sub-vector, one/two vectors, cache-resident, 1 MiB).
  It runs the `SIMD::Quantization` dot products at the same 19 sizes and
  `gemv_u8_i8_i32` at six shapes (64 rows by 15, 24, 64, 127, 1,024 and 16,384
  columns); that table keeps the same four sizes plus 16 and 128 elements,
  either side of where `Auto` switches kernels, and four of the gemv shapes.
- `tools/benchmark-versus-autovectorization.cr` reports nanoseconds per element for 4,096 and
  1,048,576 elements per input.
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

These runs predate SME2 support. On current SME2 hosts, set
`SIMD_DISABLE_FEATURES=sme2` to compare the NEON paths. For runs with
other features masked, add `sme2` to the comma-separated list.

`SIMD::Quantization.dot_u8_i8` and `dot_i8_i8` take `n` elements per operand.
`gemv_u8_i8_i32` multiplies a 64-row `UInt8` matrix by an `Int8` vector of `k`
columns; at `k = 16,384` the matrix is 1 MiB. Lower is better, ns per call.

- **Auto before**: the parent commit, where `Auto` ran the widening
  `uxtl`/`sxtl` + `smlal` kernels.
- **Auto after**: `Auto` running FEAT_I8MM `usdot` (`dot_u8_i8`,
  `gemv_u8_i8_i32`) or FEAT_DotProd `sdot` (`dot_i8_i8`) from 64 bytes (dot) or
  32 columns (gemv) up, and the widening kernel below that.
- **NEON (widening)** and **Scalar**: explicit backends in the *after* build.
  In that build an explicit `NEON` never promoted to DotProd/I8MM, so it ran
  the widening kernel and should match *Auto before*. B11 enabled these
  extensions for explicit `NEON` regardless of length ([PLAN.md](../PLAN.md) D4).
  *Scalar* is a plain loop that LLVM vectorizes on its own.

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
  `Scalar`'s time at every mask. Running `Scalar` below 64 bytes instead was
  measured and rejected (it lost at 48 bytes); the masked block of the next
  section shortens the tail instead.

### The last `len % 16` bytes: one masked block

Every AArch64 dot kernel stops at `len & ~15`. The last 1-15 bytes used to
run as a scalar loop of multiply-adds, which cost more than a whole 64-byte
block: `sdot` took 12.5 ns at 95 elements and 8.0 ns at 128 on a Neoverse
N2. Now, once one 16-byte block has run, a `_tail_` kernel finishes them
with one 16-byte block ending at `len`. That block overlaps what was summed,
and its first `16 - r` lanes of the `Int8` operand are masked to zero.

`Auto` on CI's Neoverse N2 runners (run 48165184005, three jobs, seven
alternating runs of each build per job), in ns per call. Below 64 bytes
`Auto` runs the widening kernel; from 64 it runs `usdot`/`sdot`, or the
widening kernel under the `dotprod,i8mm` mask.

| Mask | Length | `dot_u8_i8` before | after | Ratio | `dot_i8_i8` before | after | Ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| none | 31 | 11.64 | 8.58 | 0.74 | 11.87 | 9.25 | 0.78 |
| none | 47 | 12.58 | 9.87 | 0.79 | 12.82 | 10.19 | 0.79 |
| none | 63 | 13.83 | 10.63 | 0.77 | 13.86 | 11.54 | 0.83 |
| none | 64 | 6.79 | 7.08 | 1.04 | 6.78 | 6.88 | 1.01 |
| none | 95 | 12.69 | 9.01 | 0.71 | 12.21 | 8.83 | 0.72 |
| none | 127 | 13.26 | 9.61 | 0.72 | 13.35 | 9.35 | 0.70 |
| none | 128 | 7.96 | 8.11 | 1.02 | 7.96 | 7.96 | 1.00 |
| none | 255 | 15.29 | 11.57 | 0.76 | 15.25 | 11.62 | 0.76 |
| none | 1000 | 27.79 | 25.23 | 0.91 | 27.01 | 25.34 | 0.94 |
| none | 1024 | 23.43 | 24.13 | 1.03 | 23.39 | 23.97 | 1.02 |
| `dotprod,i8mm` | 95 | 17.07 | 14.73 | 0.86 | 16.39 | 14.15 | 0.86 |
| `dotprod,i8mm` | 127 | 19.49 | 17.97 | 0.92 | 19.50 | 16.84 | 0.86 |
| `dotprod,i8mm` | 255 | 30.16 | 28.09 | 0.93 | 29.93 | 27.22 | 0.91 |

- **Lengths with a 15-byte tail take 0.70-0.83 of their previous time.**
  That holds from 31 to 255 bytes on the default path. Under the widening
  fallback it is 0.86-0.93, since those kernels' main loop costs more per
  byte. At 1,000 bytes, with an 8-byte tail, it is 0.91-0.94.
- **Multiples of 16 run the same instructions as before**, with one compare
  where the scalar loop tested its bound. They measured 0.91-1.04 of their
  previous time. The untouched `Scalar` path moved by 5% between the same
  two builds, which is code placement, so this harness cannot resolve
  them further.
- **The tail stays out of the main kernels on purpose.** Two other designs
  were measured on N2 and V3 runners:
  - A tail block inside each kernel cost up to 21% at multiples of 16, and
    just the two-instruction check for one cost up to 10%.
  - Separate plain and tail kernel forms, picked by `len % 16`, kept the
    same tail gains and left 2-4% at multiples.
- **Running `Scalar` below 64 bytes was measured and rejected.** On N2, V3
  and the M5 Pro, it took 0.74-0.94 of the widening kernel's time at 24 and
  31 bytes, but 1.08-1.20 at 48. At the other lengths from 15 to 63 bytes it
  ranged 0.89-1.07.

### DotProd and I8MM from 32 bytes

`Auto` took the DotProd/I8MM dot kernels from 64 bytes, a floor set on the
M5 Pro before they had a masked tail. With the tail they beat the widening
kernel from 32 bytes, so `NEON_DOT_EXT_MIN` is now 32. gemv's rows past the
last multiple of four use the same floor.

Runs 48198093461 and 48198231662 (`scratch/arm-dot-ab`, never lands)
compared the code before and after: ten jobs on Neoverse N2 and two on V3,
seven alternating rounds each, with no mask and under `dotprod,i8mm`.
`Auto`'s time after over before:

| Length | `dot_u8_i8` and `dot_i8_i8`, N2 | V3 | M5 Pro | gemv, 5 rows, N2 |
| --- | ---: | ---: | ---: | ---: |
| 32 | 0.80-0.87 | 0.99-1.09 | 0.97-0.99 | 0.92-0.93 |
| 36-47 | 0.76-0.81 | 0.87-0.96 | 0.83-0.97 | 0.89-0.91 |
| 48-63 | 0.73-0.81 | 0.78-0.97 | 0.89-0.91 | 0.85-0.92 |

The M5 Pro column comes from seven local rounds while other work kept its
load average near 21.

- **Everything else measured 0.88-1.10** (1,992 cells: lengths below 32 and
  from 64, the `dotprod,i8mm` mask, and `Scalar`); 1,882 of them were within
  5%. gemv with 64 rows never reaches the row path and measured 0.97-1.05.
- **Exactly 32 bytes on V3** is the one cell that did not gain: 0.99-1.09
  in two jobs. From 36 bytes V3 took 0.78-0.97.
- **A floor below 32 would cost V3 and the M5 Pro.** Run 48200946393 (nine
  N2 and three V3 jobs, seven rounds) timed explicit `NEON`, which ran the
  DotProd/I8MM kernels at every measured length, against `Auto`, which ran the
  widening kernel below 32. From 16 to 31 bytes N2 took 0.91-1.02 for
  `dot_u8_i8` and 0.78-0.93 for `dot_i8_i8`, but V3 took 1.01-1.27 for
  `dot_u8_i8` (`usdot`) and 0.88-1.11 for `dot_i8_i8`. On the M5 Pro both
  took 1.24-1.48 at 16 bytes and 0.75-1.33 from 17 to 31, at load average
  near 20. From 32, where both run the same kernel, V3 still spread
  0.86-1.22, so its cells are wide.
- **Running `Scalar` below 32 bytes, where the extension exists, was
  measured and rejected** (run 48197696245). It took 0.69-1.00 of the
  widening kernel's time on N2, but 1.11-1.34 at 16, 20, 28 and 31 bytes on
  V3 and 1.06-1.27 at 28 and 31 on the M5 Pro. Its feature check also cost
  2-14% with the extensions masked.

### `gemv_u8_i8_i32`'s last `k % 16` columns: one masked block per row

The I8MM and biased-DotProd 4-row gemv kernels stop at `k & ~15`. The
columns left ran as a scalar loop over four rows: on the M5 Pro `Auto` took
152.9 ns at 64 x 127, against 44.8 at 64 x 64 and 463.2 at 64 x 1,024. Now
a `_masked` form of each path's row loop, picked once per call when 2 or
more columns are left (`GEMV_MASKED_MIN`), calls a `_tail` form of the
4-row kernel. That form adds one 16-byte block per row ending at column
`k`, whose `x` lanes for the columns already summed are zeroed with the dot
products' mask table. The plain paths keep their code. `Auto` now takes
these kernels from 24 columns instead of 32 (`NEON_GEMV_EXT_MIN`).

Run 48181195468, on five Neoverse N2 jobs and one V3 (`scratch/x86-bench`,
which never lands), ran each build seven times alternately. Each ratio is
`Auto`'s time over 64 rows against before; DotProd is the same build under
`SIMD_DISABLE_FEATURES=i8mm`, the path CPUs with DotProd but no I8MM take.
The N2 ranges span its five jobs.

| `k` | Columns past the last 16-column block | N2 I8MM | N2 DotProd | V3 I8MM | V3 DotProd |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 20 | 4 | 0.98-1.00 | 1.00 | 1.00 | 1.00 |
| 24 | 8 | 0.41 | 0.45-0.47 | 0.49 | 0.52 |
| 31 | 15 | 0.37 | 0.40-0.41 | 0.44 | 0.47 |
| 32 | 0 | 0.99-1.02 | 1.00-1.01 | 1.02 | 1.02 |
| 33 | 1 | 1.00 | 0.97-0.98 | 1.01 | 1.00 |
| 34 | 2 | 0.79-0.80 | 0.75-0.77 | 1.00 | 0.94 |
| 40 | 8 | 0.52 | 0.54 | 0.65 | 0.62 |
| 47 | 15 | 0.41 | 0.42 | 0.54 | 0.53 |
| 64 | 0 | 1.00-1.01 | 0.96 | 1.01 | 1.00 |
| 66 | 2 | 0.86 | 0.85 | 0.86 | 0.98 |
| 72 | 8 | 0.59-0.60 | 0.65 | 0.63 | 0.69 |
| 79 | 15 | 0.46 | 0.51 | 0.52 | 0.61 |
| 127 | 15 | 0.52 | 0.59-0.60 | 0.56 | 0.69 |
| 128 | 0 | 1.00-1.01 | 1.00-1.01 | 1.00 | 1.00 |
| 1,000 | 8 | 0.91-0.92 | 0.94 | 0.94 | 0.96 |
| 1,024 | 0 | 1.00-1.01 | 1.00 | 1.00 | 1.00 |

- **From 2 columns left, `Auto` takes 0.41-1.00 of its previous time**:
  0.41-0.69 with 8 or more left below 128 columns. At 127 columns, 362.8
  ns became 188.6 on one N2. With 5 rows the same lengths took 0.50-0.99.
- **From 24 to 31 columns, 0.37-0.52 with 64 rows and 0.59-0.94 with 5**,
  where `Auto` used to run the widening kernel; on an N2, 24 columns went
  from 226.9 to 93.6 ns.
- **Multiples of 16, and 1 column left, run the code they ran before**:
  0.95-1.02 with 64 rows and 0.95-1.06 with 5.
- **Three variants were measured and dropped** (runs 48179571378 and
  48180256925):
  - The masked block from 1 column left took 1.00-1.08 on N2 at 33 and 65.
  - A branch on the masked block inside one row loop per path, instead of
    a separate function: on the DotProd path it cost N2 1.11-1.38 at
    multiples of 16, which ran the same kernel as before. V3 took
    0.92-1.08 there.
  - A floor of 20 columns: 0.44-0.61 at 20-23 with 64 rows, but 0.96-1.12
    with 5 rows on the DotProd path.
- **On the M5 Pro** (local, five alternating runs; I8MM), `Auto` took 0.44
  at 127 columns, 0.81 at 1,000 and 0.31-0.53 from 24 to 31, and 0.99-1.01
  at multiples of 16 with 64 rows.

## Kernels vs LLVM auto-vectorization (`tools/benchmark-versus-autovectorization.cr`)

The baseline is a plain `while` loop over the same buffers. LLVM decides
whether to vectorize it. For `add_u8` the harness compares the entire
destination before timing. Each timed path stores the wrapping sums, passes
the destination to the same compiler barrier and reads the last byte.

**Historical results.** The `add_u8` rows here and in the x86-64 table
predate that correction. Only the plain loop also summed every byte into
an `Int64`. Those ratios cannot tell us whether to keep an addition kernel.

The table gives medians of three runs in ns per element with Homebrew
Crystal 1.22.1 (LLVM 23.1.4). NEON's `count_byte` processed 64 bytes per step
and `dot_f32` used eight accumulators. Before those changes, with Crystal
1.22.2 and LLVM 15.0.7, the ratios were 6.0x and 6.8x for `count_byte` and
5.5x and 5.2x for `dot_f32`.

| Buffer | Workload | Auto-vec | SIMD | Ratio |
| --- | --- | ---: | ---: | ---: |
| 4 Ki elements | `count_byte` | 0.12 | 0.01 | 13.7x |
| 4 Ki elements | `add_u8` | 0.05 | 0.02 | 2.5x |
| 4 Ki elements | `dot_f32` | 0.56 | 0.04 | 13.5x |
| 1 Mi elements | `count_byte` | 0.12 | 0.01 | 14.7x |
| 1 Mi elements | `add_u8` | 0.05 | 0.02 | 2.7x |
| 1 Mi elements | `dot_f32` | 0.57 | 0.12 | 4.6x |

- For `count_byte` LLVM emitted a wider compare-and-accumulate sequence
  than the kernel's, which subtracts each
  `cmeq` mask into byte-lane counters, 64 bytes per step, and widens them
  (`uaddlp`/`uadalp`) once per 16,320 bytes.
- The plain `dot_f32` loop accumulates in order in `Float64`. The kernel
  reduces `Float32` lanes in a different order. Its ratio includes the
  effects of precision and evaluation order.

## SVE `exp_f32` and softmax on CI's Neoverse runners (S1)

These numbers come from GitHub's `ubuntu-24.04-arm` runners, not the machine
above. A job gets a Neoverse N2 or a Neoverse V3; both report
`NEON | DOTPROD | I8MM | SVE | SVE2 | PMULL | FP16 | BF16` with 128-bit SVE
vectors. Crystal latest, `--release`. *Auto before* is `main` at `8a8397b`;
*Auto after* takes the SVE `exp_f32` kernel from 16 elements
([PLAN.md](../PLAN.md) D12). The two builds ran alternately, nine times each, in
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
hence the 16-element threshold.

S1 retained the other four NEON passes. At 4,096 elements on N2 the
trial compared predicating every iteration (A) with a two-vector loop
and a predicated tail (B). Times are ns per call.

| Pass | SVE A | SVE B | NEON |
| --- | ---: | ---: | ---: |
| Sum | 924 | 964 | 609 |
| Subtract | 472 | 383 | 309 |
| Scale | 477 | 346 | 368 |
| Maximum | 599 | 309 | 602 |

The largest gain, for maximum, used a second accumulator that NEON
could also use. The [tier decision](../PLAN.md#d12-sve-and-sve2) kept SVE
for the exponential pass. The S1 trials used runs 47953759340,
47958399039, 47959195016 and 47959838850.

## SVE2 `MATCH` byte-set search on CI's Neoverse runners (B15)

GitHub's `ubuntu-24.04-arm` runners again (Neoverse N2 or V3, 128-bit SVE2),
Crystal latest, `--release`. *Before* is `main` at `4d0ada8`; *after* runs
the SVE2 `MATCH` kernel (`src/SIMD/backends/ARM/SVE/byte-search.cr`) inside
`Auto`'s windows: two to four needles from 6 to 15 bytes and from 96 (two),
80 (three) or 56 (four) bytes, five to 16 needles from 4 bytes
([PLAN.md](../PLAN.md) D12). Each call goes through the public API with
`Auto`, on lowercase text with spaces that holds no needle, so it scans the
whole input: `find_any2` with `"` and `\`, `find_any3` adding `\n`, and
`find_any_of` with 4 (adding `\r`), 8 (`{}[]:,"\`) or 16 (adding
`\n\t\r/<>=;`) needles. In each of ten jobs (run 48232131729: eight N2, two
V3) the two builds ran alternately, five times each, and every run printed
the median of nine timed loops; a cell is the median of those, pooled across
the jobs of one CPU, in ns per call, *before → after (ratio)*. The program
and workflow are on the `scratch/sve-byte-search` branch (commit `80bb4bf`),
which never lands.

Neoverse N2:

| Bytes | `find_any2` | `find_any3` | `find_any_of`, 4 | `find_any_of`, 8 | `find_any_of`, 16 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 3.6 → 3.8 (1.07) | 5.3 → 5.3 (1.00) | 5.7 → 5.8 (1.02) | 19.6 → 19.7 (1.01) | 41.3 → 41.1 (0.99) |
| 6 | 5.2 → 4.4 (0.85) | 7.6 → 5.6 (0.74) | 7.8 → 6.2 (0.79) | 20.8 → 18.1 (0.87) | 42.8 → 27.8 (0.65) |
| 8 | 6.1 → 4.4 (0.72) | 8.9 → 5.6 (0.63) | 9.4 → 6.2 (0.66) | 21.8 → 18.1 (0.83) | 43.7 → 27.8 (0.64) |
| 15 | 9.8 → 4.4 (0.45) | 13.2 → 5.6 (0.42) | 14.4 → 6.2 (0.43) | 25.1 → 18.1 (0.72) | 47.2 → 27.7 (0.59) |
| 16 | 3.8 → 3.8 (1.00) | 5.3 → 5.1 (0.96) | 5.9 → 6.3 (1.07) | 23.9 → 18.4 (0.77) | 44.2 → 28.3 (0.64) |
| 64 | 6.0 → 6.0 (1.00) | 7.8 → 7.9 (1.01) | 9.1 → 8.3 (0.90) | 26.6 → 20.5 (0.77) | 46.7 → 29.9 (0.64) |
| 128 | 9.2 → 8.4 (0.91) | 11.5 → 9.4 (0.82) | 13.5 → 10.0 (0.74) | 30.9 → 22.3 (0.72) | 50.5 → 31.9 (0.63) |
| 256 | 16.6 → 12.4 (0.75) | 20.3 → 13.4 (0.66) | 24.3 → 13.5 (0.56) | 40.4 → 26.3 (0.65) | 60.6 → 35.5 (0.59) |
| 1,024 | 65.6 → 31.6 (0.48) | 72.3 → 32.7 (0.45) | 87.8 → 32.9 (0.37) | 96.9 → 45.3 (0.47) | 116.2 → 54.8 (0.47) |
| 4,096 | 262.4 → 110.5 (0.42) | 280.8 → 111.4 (0.40) | 342.7 → 112.1 (0.33) | 323.6 → 124.2 (0.38) | 339.7 → 133.8 (0.39) |
| 65,536 | 4203.9 → 1738.9 (0.41) | 4457.2 → 1770.2 (0.40) | 5458.8 → 1778.0 (0.33) | 4860.8 → 1776.4 (0.37) | 4850.7 → 1802.4 (0.37) |

Neoverse V3:

| Bytes | `find_any2` | `find_any3` | `find_any_of`, 4 | `find_any_of`, 8 | `find_any_of`, 16 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 2.8 → 2.8 (1.00) | 3.4 → 3.8 (1.12) | 4.0 → 4.7 (1.19) | 18.2 → 17.7 (0.97) | 36.1 → 36.4 (1.01) |
| 6 | 4.1 → 3.1 (0.77) | 4.6 → 4.1 (0.88) | 5.3 → 4.1 (0.77) | 18.8 → 11.5 (0.61) | 37.2 → 20.0 (0.54) |
| 8 | 4.7 → 3.1 (0.67) | 5.5 → 4.1 (0.74) | 6.3 → 4.1 (0.64) | 19.5 → 11.5 (0.59) | 37.9 → 20.1 (0.53) |
| 15 | 6.9 → 3.1 (0.45) | 8.5 → 4.1 (0.48) | 10.3 → 4.1 (0.40) | 21.6 → 11.5 (0.53) | 40.5 → 20.0 (0.50) |
| 16 | 3.1 → 3.5 (1.10) | 3.5 → 4.1 (1.18) | 4.2 → 4.1 (0.97) | 24.8 → 11.9 (0.48) | 37.2 → 20.2 (0.54) |
| 64 | 4.4 → 4.7 (1.07) | 5.3 → 5.3 (1.00) | 6.3 → 5.3 (0.84) | 26.6 → 12.9 (0.48) | 38.2 → 21.5 (0.56) |
| 128 | 6.7 → 5.7 (0.86) | 9.4 → 6.4 (0.68) | 12.0 → 6.6 (0.55) | 29.7 → 14.5 (0.49) | 40.5 → 23.0 (0.57) |
| 256 | 12.9 → 9.8 (0.76) | 18.1 → 10.1 (0.56) | 23.4 → 10.4 (0.44) | 38.5 → 17.9 (0.46) | 55.4 → 25.7 (0.46) |
| 1,024 | 57.5 → 30.0 (0.52) | 70.8 → 30.7 (0.43) | 91.0 → 30.8 (0.34) | 91.1 → 39.2 (0.43) | 108.5 → 48.5 (0.45) |
| 4,096 | 246.4 → 108.4 (0.44) | 281.4 → 109.3 (0.39) | 361.8 → 109.2 (0.30) | 301.9 → 117.8 (0.39) | 319.0 → 127.1 (0.40) |
| 65,536 | 4033.3 → 1682.6 (0.42) | 4492.3 → 1681.1 (0.37) | 5774.0 → 1682.7 (0.29) | 4513.5 → 1693.6 (0.38) | 4532.6 → 1705.8 (0.38) |

Inside the windows the SVE2 kernel took 0.40-0.88 of *before*'s time from 6
to 15 bytes with two to four needles, where *before* ran scalar code, and
0.29-0.44 from 4 KiB. With five to 16 needles it took 0.37-0.95 from 5 bytes
on N2 and 0.37-0.68 on V3, against NEON's nibble kernels and, below 16
bytes, the scalar bitmap.

Outside the windows *after* runs *before*'s kernels (the run also measured
1 and 5 bytes). On N2 those cells read 0.96-1.08; on V3, 0.97-1.26 from 1 to
5 bytes and 0.94-1.18 from 16 bytes to each upper bound. Part of that is code
placement: `find_byte`, which this change leaves alone, measured 0.94-1.22
on N2 and 1.00-1.56 on V3 in the same builds. Part is structural: with the
SVE2 call sites added, LLVM no longer inlines `find_any2` and `find_any3`
into their callers, as it did on `main`, so each of their calls pays a
function call. Neither explains `find_any_of` with four needles on V3 at 1
to 5 bytes (1.10-1.26, up to 1.2 ns), whose dispatcher was out of line on
`main` too and gains one compare there. `find_any_of` with 20 needles, which
still runs NEON's verified kernel, read 0.98-1.01.

The windows come from a run at finer lengths (run 48230811917). From 16 bytes
to the upper bound, NEON's inlined loop, one to a few 16-byte vectors per
call, beat the out-of-line SVE2 call; below 6 bytes the scalar loop did.
In earlier trials a per-call needle table cost up to 3.5 times `main`'s
time at one byte. Passing the needles in two registers reduced that to
1.7 times. Testing SVE2 before the family switch also slowed NEON calls
outside the windows by 10–20% on N2. The test now sits inside the
relevant branches. Alone, timed with the needle table built once
(`tools/probes/SVE/byte-search-spike.cr`, run 48229027330), the kernels beat
the NEON kernels at every length from 1 byte to 64 KiB and every needle
count from 2 to 16 on both CPUs.

## NEON byte counts: 64 bytes per step

`count_byte`, `count_byte_range` and `count_byte_class` (the NEON kernels,
which `Auto` runs from 16 bytes on every AArch64 CPU) used to reduce each
16-byte block before loading the next: `addv` and `umov` into a general
register for `count_byte`, `uaddlp` and `uadalp` into one 32-bit accumulator
for the others, so every block waited on the one before. They now take 64
bytes per step: four compares, each subtracted from its own byte-lane counter
(a match compares to -1), and widen the counters into 32-bit lanes once per
255 steps (16,320 bytes), the most a byte lane can count. Up to three 16-byte
steps follow, summed by one byte-wide `addv`; the scalar tail is unchanged.
`count_byte_range` tests `x - low <= high - low` (unsigned), one compare
instead of two and an `and`.

*Before* is `main` at `4d0ada8`; *after* is this change on top of the SVE2
byte-search change (which does not touch these operations). Public API,
`Auto`, on lowercase text with spaces: `count_byte` counts `e`,
`count_byte_range` `a` to `m`, and `count_byte_class` `ASCIIWhitespace`. In
each job (run 48233867039: four N2, two V3 and two `macos-15` M1 jobs) the
two builds ran alternately, five times each, each run printing the median of
nine timed loops; a cell is the median of those per CPU, in ns per call,
*before → after (ratio)*. The program and workflow are on the
`scratch/neon-byte-counts` branch (commit `f6a2462`), which never lands. The
M1 jobs run in virtual machines whose samples varied by up to 2.5 times
between runs, so read their short lengths loosely.

Neoverse N2:

| Bytes | `count_byte` | `count_byte_range` | `count_byte_class` |
| ---: | ---: | ---: | ---: |
| 16 | 2.7 → 2.8 (1.04) | 3.4 → 3.3 (0.96) | 3.8 → 3.8 (1.01) |
| 32 | 3.3 → 3.0 (0.89) | 4.2 → 3.8 (0.89) | 4.4 → 4.3 (0.99) |
| 64 | 4.4 → 4.4 (1.00) | 5.8 → 5.1 (0.89) | 6.3 → 6.5 (1.05) |
| 100 | 8.0 → 7.2 (0.90) | 9.1 → 8.1 (0.88) | 10.8 → 10.0 (0.92) |
| 256 | 14.4 → 7.6 (0.52) | 17.1 → 9.5 (0.56) | 21.9 → 17.1 (0.78) |
| 1,024 | 56.9 → 21.9 (0.39) | 65.5 → 30.5 (0.47) | 86.3 → 59.6 (0.69) |
| 4,096 | 226.7 → 78.3 (0.35) | 260.2 → 115.9 (0.45) | 355.4 → 229.4 (0.65) |
| 65,536 | 3,629.8 → 1,218.9 (0.34) | 4,164.3 → 1,820.6 (0.44) | 5,837.8 → 3,639.6 (0.62) |
| 1,048,576 | 58,812.1 → 22,423.0 (0.38) | 68,068.8 → 32,769.3 (0.48) | 94,176.8 → 59,191.9 (0.63) |

Neoverse V3:

| Bytes | `count_byte` | `count_byte_range` | `count_byte_class` |
| ---: | ---: | ---: | ---: |
| 16 | 2.5 → 2.8 (1.12) | 2.4 → 2.5 (1.07) | 2.5 → 2.8 (1.12) |
| 32 | 3.2 → 2.8 (0.89) | 2.9 → 2.8 (0.98) | 3.4 → 3.1 (0.92) |
| 64 | 4.4 → 3.5 (0.79) | 5.0 → 3.8 (0.76) | 6.4 → 5.6 (0.87) |
| 100 | 7.0 → 5.3 (0.76) | 7.0 → 5.6 (0.81) | 9.1 → 8.0 (0.87) |
| 256 | 12.8 → 6.7 (0.52) | 18.2 → 9.4 (0.52) | 23.8 → 16.9 (0.71) |
| 1,024 | 50.4 → 21.9 (0.43) | 71.6 → 31.9 (0.45) | 93.7 → 62.0 (0.66) |
| 4,096 | 200.8 → 81.7 (0.41) | 285.7 → 122.2 (0.43) | 374.0 → 242.3 (0.65) |
| 65,536 | 3,208.0 → 1,287.7 (0.40) | 4,570.1 → 1,927.2 (0.42) | 5,987.3 → 3,854.9 (0.64) |
| 1,048,576 | 51,313.4 → 20,601.8 (0.40) | 73,160.0 → 30,890.7 (0.42) | 95,926.8 → 61,636.6 (0.64) |

Apple M1 (`macos-15` runners):

| Bytes | `count_byte` | `count_byte_range` | `count_byte_class` |
| ---: | ---: | ---: | ---: |
| 16 | 3.7 → 4.0 (1.09) | 2.8 → 3.5 (1.23) | 3.1 → 3.3 (1.06) |
| 32 | 3.3 → 4.0 (1.19) | 3.5 → 3.3 (0.93) | 4.0 → 3.6 (0.90) |
| 64 | 4.8 → 4.7 (0.96) | 4.7 → 4.5 (0.96) | 4.7 → 5.8 (1.24) |
| 100 | 10.2 → 8.5 (0.84) | 9.3 → 7.8 (0.84) | 8.6 → 8.7 (1.01) |
| 256 | 9.1 → 6.4 (0.71) | 10.0 → 8.1 (0.81) | 13.9 → 13.2 (0.95) |
| 1,024 | 27.5 → 14.8 (0.54) | 45.0 → 20.6 (0.46) | 53.2 → 38.6 (0.73) |
| 4,096 | 118.8 → 50.1 (0.42) | 237.2 → 71.7 (0.30) | 248.1 → 143.4 (0.58) |
| 65,536 | 2,121.3 → 752.7 (0.35) | 4,608.9 → 1,117.1 (0.24) | 4,325.0 → 2,156.8 (0.50) |
| 1,048,576 | 36,360.4 → 13,521.9 (0.37) | 75,355.2 → 18,220.8 (0.24) | 72,100.0 → 34,524.0 (0.48) |

From 256 bytes every count took 0.24-0.95 of its previous time, and from
4 KiB 0.24-0.65 on all three CPUs. From 16 to 100 bytes, where a call is 2.5
to 11 ns, N2 read 0.88-1.05 and V3 0.76-1.12; the cost left at 16 bytes,
one block, is up to 0.3 ns. An earlier version reduced the 16-byte steps the
way it widens the 64-byte ones (`uaddlp`, `uadalp`, then a 32-bit `addv`) and
took 1.00-1.43 of the old time from 16 to 48 bytes; summing at most three
steps with one byte-wide `addv`, and skipping the 64-byte reduction when no
64-byte step ran, removed most of that. The *Byte search and counting* table
at the top predates this change.

## NEON byte scans: 64 bytes per step

The NEON find kernels (`find_byte`, `first_non_ascii`, `find_any2`,
`find_any3`, `find_any_of`, `find_byte_range`, `find_byte_class` and
`first_mismatch`) tested one 16-byte vector per iteration: classify it,
narrow the mask with `shrn`, move it to a general register and branch, so
every block waited on that chain before the next. From 64 bytes they now take
64 bytes per step: four loads, four classifications, the results or-ed and
folded by `umaxp` into one word to test; a match is then located vector by
vector with the old 16-byte test. The step returns to the 16-byte loop for
the last 16 to 63 bytes, overlapping bytes already searched, or to the
not-found exit when it consumed the whole input, and it sits after that exit.
`find_byte`, `first_non_ascii` and `find_byte_range` test the first vector
before anything else, so a match in the first 16 bytes runs no more
instructions than before; the others test whether 64 bytes remain first,
which measured as fast for them.

*Before* is the NEON byte-count change (`e309e91`, which does not touch these
kernels); *after* is this change. Public API, `Auto`, on haystacks of `g` to
`z` only, so every search reads the whole input: `find_byte` looks for `"`,
`first_non_ascii` for a byte above 127, `find_any2` for `"` and `\`,
`find_any3` for those and a newline, `find_any_of` for those, a newline and a
carriage return (4) or for `{}[]:,` (6), `find_byte_range` for `0` to `9`,
`find_byte_class` for `ASCIIWhitespace`, and `first_mismatch` compares two
equal copies. In each job (run 48236449377: six N2, four V3 and two
`macos-15` M1 jobs) the two builds ran alternately, four times each, each run
printing the median of nine timed loops. The Linux jobs then ran both builds
four more times with `SIMD_DISABLE_FEATURES=sve2`, so that `Auto` runs the
NEON kernel where it would otherwise run SVE2 `MATCH` (`find_any2` from 96
bytes, `find_any3` from 80, `find_any_of` from 56 or, with more than four
needles, from 4); the N2 and V3 tables are from those runs. A cell is the
median per CPU of *after / before*, with *before* in ns per call in
parentheses. The program and workflow are on the `scratch/neon-byte-scans`
branch (commit `9a6a5ee`), which never lands. The M1 jobs run in virtual
machines whose samples varied by up to 2.5 times between runs, so read their
short lengths loosely.

Neoverse N2, SVE2 disabled:

| Bytes | `find_byte` | `first_non_ascii` | `find_any2` | `find_any3` | `find_any_of`, 4 | `find_any_of`, 6 | `find_byte_range` | `find_byte_class` | `first_mismatch` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 1.16 (1.8) | 1.17 (1.8) | 0.88 (2.7) | 1.00 (2.6) | 1.00 (5.0) | 0.99 (13.1) | 0.94 (2.2) | 1.00 (2.7) | 0.93 (2.1) |
| 32 | 1.00 (2.4) | 1.04 (2.3) | 0.88 (3.7) | 1.00 (3.5) | 1.04 (5.7) | 0.99 (13.5) | 1.00 (2.9) | 0.98 (3.5) | 1.06 (2.5) |
| 48 | 1.01 (3.0) | 1.03 (2.9) | 0.84 (4.5) | 1.00 (4.4) | 1.00 (7.1) | 1.01 (13.8) | 1.00 (3.5) | 0.98 (4.4) | 1.02 (3.3) |
| 63 | 1.00 (3.7) | 1.00 (3.6) | 0.84 (5.3) | 1.00 (5.3) | 0.99 (8.3) | 0.99 (15.5) | 0.99 (4.3) | 0.99 (5.3) | 1.06 (4.0) |
| 64 | 0.88 (3.7) | 0.82 (3.6) | 0.69 (5.2) | 0.84 (5.3) | 0.90 (8.3) | 0.98 (15.5) | 0.94 (4.3) | 0.85 (5.3) | 0.74 (4.0) |
| 65 | 0.83 (4.5) | 0.81 (4.4) | 0.70 (6.1) | 0.86 (6.2) | 0.91 (9.3) | 1.01 (15.7) | 0.93 (5.1) | 0.90 (6.2) | 0.75 (4.7) |
| 96 | 0.81 (5.3) | 0.81 (5.1) | 0.73 (7.1) | 0.90 (7.5) | 0.92 (10.5) | 0.96 (17.0) | 0.94 (5.9) | 0.92 (7.1) | 0.78 (5.5) |
| 128 | 0.64 (6.6) | 0.63 (6.5) | 0.64 (9.0) | 0.85 (9.5) | 0.91 (13.1) | 0.94 (19.5) | 0.83 (7.6) | 0.85 (9.4) | 0.64 (6.9) |
| 256 | 0.49 (13.6) | 0.49 (13.2) | 0.65 (16.1) | 0.84 (18.2) | 0.89 (24.0) | 0.91 (28.0) | 0.73 (15.2) | 0.81 (18.9) | 0.55 (13.8) |
| 1,024 | 0.36 (63.4) | 0.37 (62.2) | 0.62 (64.7) | 0.84 (70.8) | 0.91 (87.8) | 0.83 (84.7) | 0.64 (64.1) | 0.79 (75.5) | 0.43 (63.3) |
| 4,096 | 0.33 (267.5) | 0.34 (263.9) | 0.61 (261.4) | 0.85 (278.9) | 0.91 (343.9) | 0.79 (311.3) | 0.62 (260.9) | 0.78 (302.0) | 0.40 (264.6) |
| 65,536 | 0.33 (4,340.9) | 0.32 (4,415.4) | 0.61 (4,202.0) | 0.85 (4,448.4) | 0.91 (5,465.6) | 0.78 (4,845.6) | 0.61 (4,203.1) | 0.78 (4,838.1) | 0.45 (4,257.1) |

Neoverse V3, SVE2 disabled:

| Bytes | `find_byte` | `first_non_ascii` | `find_any2` | `find_any3` | `find_any_of`, 4 | `find_any_of`, 6 | `find_byte_range` | `find_byte_class` | `first_mismatch` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 1.16 (1.9) | 1.16 (1.9) | 0.87 (2.5) | 1.00 (2.2) | 0.86 (3.5) | 0.99 (14.8) | 0.86 (2.2) | 1.00 (1.9) | 1.00 (1.9) |
| 32 | 1.00 (2.5) | 1.14 (2.2) | 0.89 (2.8) | 1.00 (2.6) | 0.93 (4.1) | 1.00 (15.3) | 0.88 (2.5) | 1.00 (2.7) | 1.00 (2.2) |
| 48 | 1.00 (2.8) | 1.12 (2.5) | 0.82 (3.4) | 1.00 (3.9) | 1.00 (4.8) | 0.99 (16.0) | 0.94 (2.8) | 1.00 (3.8) | 1.12 (2.5) |
| 63 | 0.91 (3.4) | 1.00 (3.1) | 0.79 (4.4) | 1.00 (5.0) | 1.01 (6.2) | 1.00 (16.5) | 1.06 (3.4) | 1.00 (4.8) | 1.20 (3.1) |
| 64 | 0.82 (3.4) | 0.90 (3.1) | 0.67 (4.4) | 0.90 (5.0) | 0.92 (6.2) | 1.01 (16.5) | 1.17 (3.4) | 0.90 (4.8) | 0.70 (3.1) |
| 65 | 0.83 (3.8) | 0.91 (3.4) | 0.72 (5.6) | 0.92 (6.1) | 0.94 (7.7) | 1.00 (17.3) | 1.05 (4.4) | 0.92 (6.0) | 0.79 (3.4) |
| 96 | 0.85 (4.1) | 0.92 (3.8) | 0.76 (6.2) | 0.94 (7.2) | 0.94 (9.2) | 0.97 (18.4) | 1.08 (5.2) | 0.93 (7.0) | 0.88 (3.8) |
| 128 | 0.80 (4.7) | 0.85 (4.4) | 0.78 (7.5) | 0.90 (9.4) | 0.93 (11.9) | 0.98 (20.2) | 0.99 (6.7) | 0.90 (9.2) | 0.69 (5.0) |
| 256 | 0.63 (10.1) | 0.60 (10.1) | 0.86 (13.0) | 0.90 (18.1) | 0.92 (23.2) | 0.95 (28.8) | 0.92 (12.9) | 0.89 (18.0) | 0.63 (10.6) |
| 1,024 | 0.41 (56.7) | 0.41 (56.5) | 0.76 (56.7) | 0.89 (70.8) | 0.92 (90.9) | 0.91 (81.4) | 0.78 (56.3) | 0.89 (70.7) | 0.48 (55.9) |
| 4,096 | 0.37 (246.9) | 0.37 (246.8) | 0.70 (245.4) | 0.89 (281.5) | 0.92 (361.7) | 0.90 (292.1) | 0.70 (245.2) | 0.89 (281.3) | 0.44 (244.2) |
| 65,536 | 0.36 (4,058.3) | 0.35 (4,059.5) | 0.68 (4,033.0) | 0.89 (4,491.8) | 0.92 (5,772.2) | 0.89 (4,501.1) | 0.68 (4,032.0) | 0.89 (4,491.5) | 0.43 (4,002.3) |

Apple M1 (`macos-15` runners):

| Bytes | `find_byte` | `first_non_ascii` | `find_any2` | `find_any3` | `find_any_of`, 4 | `find_any_of`, 6 | `find_byte_range` | `find_byte_class` | `first_mismatch` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 0.96 (2.5) | 1.00 (2.4) | 1.40 (2.5) | 1.08 (2.8) | 1.03 (6.2) | 0.85 (35.7) | 0.98 (2.5) | 1.12 (2.5) | 0.84 (2.5) |
| 32 | 1.01 (2.8) | 0.99 (2.8) | 0.97 (3.2) | 1.01 (3.1) | 0.97 (7.3) | 1.09 (30.7) | 0.88 (2.8) | 1.01 (2.8) | 0.97 (2.9) |
| 48 | 1.01 (3.8) | 0.83 (3.8) | 0.79 (5.3) | 1.02 (4.1) | 0.71 (10.9) | 1.04 (28.9) | 0.81 (3.8) | 0.99 (3.8) | 1.04 (3.9) |
| 63 | 1.05 (4.3) | 0.93 (4.4) | 0.94 (4.9) | 1.04 (4.5) | 0.99 (9.5) | 1.05 (29.9) | 0.97 (4.3) | 1.00 (4.2) | 0.98 (4.2) |
| 64 | 0.76 (4.2) | 0.76 (4.2) | 0.69 (4.6) | 0.92 (4.5) | 0.97 (9.3) | 0.98 (30.3) | 0.85 (4.2) | 1.00 (4.2) | 0.66 (4.7) |
| 65 | 0.71 (4.9) | 0.76 (4.5) | 0.71 (4.8) | 0.93 (4.9) | 0.96 (10.1) | 1.12 (31.4) | 0.84 (4.6) | 0.87 (4.8) | 0.74 (4.7) |
| 96 | 0.93 (4.8) | 0.94 (4.8) | 0.91 (4.9) | 1.02 (5.6) | 0.94 (10.8) | 0.87 (34.8) | 0.93 (4.8) | 0.90 (5.4) | 0.96 (4.8) |
| 128 | 0.79 (5.6) | 0.76 (5.5) | 0.82 (6.3) | 1.00 (6.9) | 1.03 (12.2) | 0.92 (35.0) | 0.85 (6.1) | 0.96 (6.5) | 0.79 (5.7) |
| 256 | 0.54 (11.5) | 0.51 (11.4) | 0.69 (12.1) | 0.89 (12.5) | 0.98 (18.2) | 0.99 (37.2) | 0.69 (11.9) | 0.74 (14.5) | 0.59 (11.6) |
| 1,024 | 0.24 (75.9) | 0.28 (63.5) | 0.41 (65.4) | 0.48 (79.2) | 0.76 (70.2) | 0.69 (94.2) | 0.42 (65.3) | 0.56 (66.5) | 0.36 (64.5) |
| 4,096 | 0.23 (293.0) | 0.23 (291.5) | 0.35 (290.6) | 0.48 (302.5) | 0.66 (305.1) | 0.50 (341.5) | 0.28 (375.3) | 0.52 (300.7) | 0.30 (299.9) |
| 65,536 | 0.20 (5,370.5) | 0.23 (4,547.7) | 0.32 (5,008.5) | 0.48 (4,833.0) | 0.69 (4,701.2) | 0.52 (4,712.1) | 0.45 (4,706.2) | 0.42 (5,542.0) | 0.31 (4,766.5) |

From 4 KiB, N2 and V3 took 0.32-0.37 of the old time for `find_byte` and
`first_non_ascii`, 0.40-0.45 for `first_mismatch`, 0.61-0.70 for `find_any2`
and `find_byte_range`, and 0.78-0.92 for `find_byte_class`, `find_any3` and
`find_any_of`, whose longer classification per vector left less to gain; M1
took 0.20-0.69. Where the CPU has SVE2, `Auto` runs `MATCH` at those lengths
for `find_any2`, `find_any3` and `find_any_of` instead, so for those three the
gain reaches CPUs without it, such as Apple's.

Below 64 bytes the kernels run as before, plus the first-vector test or the
64-byte test. N2 read 0.84-1.06 there, except `find_byte` and
`first_non_ascii` at 16 bytes: 1.16-1.17, 1.8 to 2.1 ns. V3 read the same
1.16 for those two at 16 bytes, 1.12-1.14 for `first_non_ascii` at 32 and 48,
and 1.12-1.20 for `first_mismatch` at 48 and 63 (1.13-1.26 from 32 to 63 in
the runs with SVE2 enabled, which run the same kernel); its
`find_byte_range` read 1.05-1.17 from 63 to 96 bytes, where the old 16-byte
loop ran four to six times in 3.4 to 5.2 ns. Two other layouts, the 64-byte
test first in every kernel and the step placed between the 16-byte loop and
its exits, measured no better at 16 bytes. On M1, `find_any2` read 1.40 at 16
bytes and `find_byte_class` 1.12; on the M5 Pro locally (five alternate runs
of each build) every operation read 0.90-1.05 at 16 bytes, `find_any2` 1.04.

`Auto` keeps the SVE2 windows that B15 set (the section above). Against the
new NEON kernels, through explicit backends interleaved at 17 lengths from 32
to 4,096 bytes (run 48236965779 on the same branch, commit `fbc48a0`: seven
N2 jobs and one V3), SVE2 `find_any2` took 0.95-1.07 of NEON's time on N2
from 96 to 256 bytes (1.04-1.07 at multiples of 64, 0.95-1.03 between them)
and 0.69-0.95 from 320; on V3 it took 0.87-0.96 from 96 to 256 and 0.65-0.84
from 320. `find_any3` from 80 bytes took 0.47-0.97 on N2 and 0.43-0.95 on
V3, and `find_any_of` with four needles from 64 took 0.35-0.98 and
0.33-0.74. Each call there includes the explicit backend's dispatch, which
adds about the same to both, so these ratios are closer to 1 than the
kernels alone. In the `Auto` runs above, which compare the two within one
build, N2's SVE2 `find_any2` took 1.10 and 1.23 of the new NEON kernel's
time at 96 and 128 bytes and 1.00 at 256, and V3's 0.79-0.86. Raising the
`find_any2` window to 320 would cost V3 more than it saves N2. The *Byte
search and counting* table at the top predates this change.

## x86-64 byte scans: 128 bytes per step, no scalar tail

The AVX2 find kernels (`find_byte`, `first_non_ascii`, `find_any2`,
`find_any3`, `find_any_of`, `find_byte_range`, `find_byte_class` and
`first_mismatch`, which `Auto` runs on every x86-64 CPU with AVX2, AVX-512
ones included) tested and branched on every 32-byte block, and finished the
last `len % 32` bytes, up to 31, with a scalar loop. Below 64 bytes most
handed the input to the SSE2 kernels, or to two-load helpers for `find_any3`
and `first_mismatch`. Now:

- They take 128 bytes per step: four compares or-ed into one mask to test,
  a match then located in the step.
- What is left, 1 to 127 bytes, or a whole input from 32 to 127 bytes, runs
  as one to four blocks with no loop: one up to 32 bytes, two up to 64,
  three up to 96, else four. The last block ends at the input's end and
  overlaps bytes already searched. Their compares are or-ed and tested once,
  and a match is located block by block, in order.
- They start at 32 bytes; the two-load helpers are removed.
- `find_byte_range` tests `x - low <= high - low` with `vpminub` and one
  compare, where it ran two saturating subtractions, two compares and an
  `and`.

*Before* is the NEON find change (`perf/neon-byte-scans`, whose x86-64 code
is `main`'s); *after* is this change. Public API, `Auto`, on the haystacks
and needles of the NEON section above. In each job (run 48241081044: five
Xeon 6975P-C, two Xeon Platinum 8573C, one Xeon 6973P-C, one Zen 4, one
Zen 5 and two `macos-15-intel` Core i7-8700B jobs) the builds ran
alternately, four times each, each run printing the median of nine timed
loops. A cell is the median per CPU of *after / before*, with *before* in ns
per call in parentheses. The Xeon 6973P-C read 0.02 from the 6975P-C on
average (at most 0.09) and is left out. The program and workflow are on the
`scratch/x86-byte-scans` branch (commit `4d66665`), which never lands. The
Core i7 jobs run in virtual machines whose samples varied the most, so read
them loosely.

Zen 4 (EPYC 9V74), 1 job:

| Bytes | `find_byte` | `first_non_ascii` | `find_any2` | `find_any3` | `find_any_of`, 4 | `find_any_of`, 6 | `find_byte_range` | `find_byte_class` | `first_mismatch` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 1.11 (3.3) | 1.22 (2.7) | 0.92 (3.8) | 0.65 (5.5) | 0.86 (7.4) | 1.00 (29.5) | 0.94 (4.4) | 0.80 (5.5) | 0.87 (4.1) |
| 40 | 0.74 (4.0) | 0.83 (3.3) | 0.60 (4.9) | 0.52 (6.8) | 0.55 (12.0) | 0.95 (31.7) | 0.64 (5.5) | 0.56 (8.8) | 0.60 (4.9) |
| 48 | 0.73 (4.1) | 0.83 (3.2) | 0.60 (4.9) | 0.51 (6.8) | 0.83 (7.9) | 0.89 (33.8) | 0.64 (5.5) | 0.75 (6.6) | 0.60 (4.9) |
| 63 | 0.61 (4.9) | 0.83 (3.2) | 0.49 (6.0) | 0.77 (4.6) | 0.39 (16.9) | 0.73 (41.3) | 0.54 (6.6) | 0.38 (13.0) | 0.92 (3.2) |
| 64 | 1.00 (3.0) | 0.83 (3.2) | 0.85 (3.5) | 0.81 (4.3) | 1.14 (5.8) | 0.98 (30.6) | 0.93 (3.8) | 0.94 (5.2) | 0.73 (4.1) |
| 65 | 1.16 (3.5) | 1.00 (3.8) | 0.93 (4.1) | 0.94 (4.6) | 1.18 (6.0) | 1.00 (30.6) | 1.07 (4.1) | 1.00 (5.8) | 0.88 (4.6) |
| 80 | 0.48 (8.5) | 1.00 (3.8) | 0.31 (12.3) | 0.33 (13.0) | 0.46 (15.5) | 0.89 (34.0) | 0.35 (12.3) | 0.55 (10.5) | 0.41 (9.8) |
| 96 | 1.16 (3.5) | 1.00 (3.8) | 1.00 (3.8) | 0.87 (5.0) | 1.13 (6.3) | 0.99 (30.7) | 1.07 (4.1) | 0.95 (6.0) | 0.88 (4.6) |
| 100 | 0.80 (4.7) | 0.81 (4.3) | 0.64 (6.0) | 0.62 (6.9) | 0.89 (8.2) | 0.97 (31.5) | 0.65 (6.3) | 0.84 (7.4) | 0.68 (6.0) |
| 127 | 0.25 (15.4) | 0.81 (4.3) | 0.18 (21.3) | 0.20 (21.7) | 0.28 (26.4) | 0.72 (42.4) | 0.19 (21.2) | 0.38 (16.5) | 0.25 (16.5) |
| 128 | 0.79 (3.8) | 0.63 (4.3) | 0.87 (4.1) | 0.74 (5.5) | 1.09 (6.8) | 0.98 (31.5) | 0.80 (4.7) | 0.92 (6.5) | 0.68 (5.1) |
| 129 | 0.90 (4.2) | 0.72 (4.9) | 0.88 (4.6) | 0.79 (5.8) | 1.15 (7.1) | 1.00 (31.5) | 0.89 (5.1) | 0.96 (7.0) | 0.76 (5.7) |
| 160 | 0.93 (4.1) | 0.72 (4.9) | 0.88 (4.6) | 0.77 (6.0) | 1.11 (7.3) | 0.99 (31.5) | 0.89 (5.1) | 0.93 (7.3) | 0.76 (5.7) |
| 200 | 0.64 (6.8) | 0.68 (6.0) | 0.51 (9.0) | 0.51 (10.7) | 0.73 (12.2) | 0.94 (33.6) | 0.49 (10.0) | 0.72 (10.8) | 0.56 (8.7) |
| 255 | 0.24 (16.6) | 0.58 (6.5) | 0.20 (22.5) | 0.24 (24.0) | 0.32 (28.7) | 0.72 (44.8) | 0.21 (23.5) | 0.42 (20.2) | 0.26 (19.0) |
| 256 | 0.80 (4.7) | 0.50 (6.5) | 0.81 (5.7) | 0.75 (7.6) | 1.03 (8.9) | 0.95 (33.8) | 0.71 (6.9) | 0.91 (9.2) | 0.59 (7.3) |
| 1,024 | 0.52 (16.5) | 0.21 (30.9) | 0.63 (17.3) | 0.68 (21.1) | 0.97 (21.9) | 0.93 (50.8) | 0.56 (19.9) | 1.00 (25.5) | 0.52 (20.9) |
| 4,096 | 0.42 (66.4) | 0.15 (129.8) | 0.55 (66.8) | 0.71 (73.1) | 0.99 (73.9) | 0.93 (111.0) | 0.52 (72.0) | 1.07 (90.6) | 0.47 (80.8) |
| 65,536 | 0.52 (1,074.6) | 0.26 (2,146.1) | 0.63 (1,073.2) | 0.78 (1,118.7) | 1.00 (1,121.5) | 0.92 (1,330.4) | 0.61 (1,117.7) | 1.09 (1,407.3) | 0.86 (1,301.2) |

Zen 5 (EPYC 9V45), 1 job:

| Bytes | `find_byte` | `first_non_ascii` | `find_any2` | `find_any3` | `find_any_of`, 4 | `find_any_of`, 6 | `find_byte_range` | `find_byte_class` | `first_mismatch` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 1.15 (2.2) | 1.21 (2.0) | 0.98 (2.8) | 0.74 (3.6) | 0.81 (5.2) | 0.93 (27.3) | 1.00 (3.0) | 0.85 (3.5) | 0.75 (3.5) |
| 40 | 0.86 (2.9) | 0.99 (2.5) | 0.66 (3.6) | 0.55 (4.6) | 0.55 (8.3) | 0.90 (29.2) | 0.78 (3.8) | 0.48 (6.2) | 0.63 (3.8) |
| 48 | 0.87 (2.8) | 0.99 (2.4) | 0.67 (3.6) | 0.55 (4.6) | 0.79 (5.7) | 0.84 (31.5) | 0.78 (3.8) | 0.68 (4.4) | 0.64 (3.8) |
| 63 | 0.69 (3.5) | 1.00 (2.4) | 0.53 (4.4) | 0.63 (4.0) | 0.37 (12.6) | 0.74 (35.7) | 0.62 (4.8) | 0.35 (8.8) | 0.88 (2.7) |
| 64 | 1.10 (2.2) | 1.01 (2.4) | 0.97 (2.5) | 0.72 (3.5) | 1.17 (3.8) | 0.95 (27.9) | 1.12 (2.6) | 0.86 (3.5) | 0.83 (2.9) |
| 65 | 1.20 (2.5) | 1.11 (2.7) | 1.02 (3.0) | 0.84 (3.7) | 1.13 (4.1) | 0.95 (28.1) | 1.09 (3.0) | 0.91 (4.2) | 1.02 (3.0) |
| 80 | 0.49 (6.1) | 1.11 (2.7) | 0.38 (8.2) | 0.38 (8.3) | 0.39 (11.8) | 0.83 (32.0) | 0.40 (8.2) | 0.45 (8.3) | 0.44 (6.8) |
| 96 | 1.22 (2.5) | 1.11 (2.7) | 1.15 (2.7) | 0.81 (3.9) | 1.13 (4.1) | 0.93 (28.6) | 1.10 (3.0) | 0.93 (4.1) | 0.92 (3.3) |
| 100 | 0.85 (3.5) | 0.77 (3.5) | 0.71 (4.3) | 0.65 (4.8) | 0.83 (6.0) | 0.91 (29.6) | 0.72 (4.4) | 0.73 (5.4) | 0.75 (4.0) |
| 127 | 0.29 (10.4) | 0.85 (3.2) | 0.24 (12.6) | 0.22 (14.5) | 0.24 (20.5) | 0.74 (36.9) | 0.25 (12.6) | 0.31 (12.6) | 0.26 (11.6) |
| 128 | 0.91 (2.7) | 0.75 (3.2) | 0.90 (3.0) | 0.70 (4.2) | 1.05 (4.7) | 0.94 (29.0) | 0.91 (3.3) | 0.86 (4.5) | 0.66 (3.8) |
| 129 | 0.84 (3.2) | 0.75 (3.6) | 0.90 (3.5) | 0.77 (4.6) | 1.11 (4.9) | 0.94 (29.7) | 0.88 (3.9) | 0.93 (4.9) | 0.80 (3.9) |
| 160 | 0.91 (3.0) | 0.75 (3.6) | 0.92 (3.4) | 0.78 (4.5) | 1.10 (5.0) | 0.93 (29.7) | 0.91 (3.6) | 0.89 (5.0) | 0.78 (4.0) |
| 200 | 0.67 (4.9) | 0.72 (4.5) | 0.60 (6.3) | 0.60 (6.8) | 0.60 (9.8) | 0.88 (31.9) | 0.53 (6.8) | 0.74 (7.9) | 0.55 (5.9) |
| 255 | 0.29 (11.2) | 0.55 (5.4) | 0.28 (13.6) | 0.28 (15.6) | 0.27 (22.5) | 0.74 (38.6) | 0.25 (13.8) | 0.46 (14.5) | 0.25 (12.9) |
| 256 | 0.74 (3.7) | 0.50 (5.4) | 0.83 (4.2) | 0.80 (5.4) | 0.95 (6.5) | 0.92 (30.9) | 0.78 (4.8) | 0.98 (6.7) | 0.67 (4.9) |
| 1,024 | 0.66 (8.9) | 0.19 (29.9) | 0.87 (10.8) | 0.73 (18.0) | 0.90 (19.1) | 0.91 (41.6) | 0.53 (17.7) | 1.09 (22.4) | 0.79 (11.7) |
| 4,096 | 0.57 (35.2) | 0.14 (135.6) | 0.92 (38.3) | 0.73 (69.5) | 0.95 (71.0) | 0.77 (111.6) | 0.51 (69.3) | 1.09 (87.2) | 0.86 (41.1) |
| 65,536 | 0.65 (591.2) | 0.17 (2,268.5) | 0.88 (641.3) | 0.73 (1,104.0) | 0.96 (1,123.2) | 0.62 (1,680.3) | 0.51 (1,107.6) | 1.08 (1,396.3) | 0.86 (754.3) |

Xeon 6975P-C, 5 jobs:

| Bytes | `find_byte` | `first_non_ascii` | `find_any2` | `find_any3` | `find_any_of`, 4 | `find_any_of`, 6 | `find_byte_range` | `find_byte_class` | `first_mismatch` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 0.96 (2.6) | 1.07 (2.1) | 0.78 (3.4) | 0.69 (4.2) | 0.86 (5.5) | 1.01 (26.1) | 0.72 (3.6) | 0.87 (3.9) | 0.81 (3.4) |
| 40 | 0.80 (3.1) | 0.86 (2.6) | 0.66 (4.2) | 0.61 (5.1) | 0.47 (10.5) | 0.96 (28.5) | 0.65 (4.4) | 0.49 (8.0) | 0.76 (3.9) |
| 48 | 0.81 (3.1) | 0.87 (2.5) | 0.66 (4.2) | 0.61 (5.1) | 0.80 (6.3) | 0.90 (30.3) | 0.65 (4.4) | 0.74 (5.3) | 0.77 (3.9) |
| 63 | 0.68 (3.6) | 0.85 (2.6) | 0.57 (4.7) | 0.71 (4.4) | 0.31 (15.8) | 0.78 (35.2) | 0.55 (5.1) | 0.40 (9.9) | 0.97 (3.1) |
| 64 | 0.90 (2.7) | 0.86 (2.5) | 0.89 (3.1) | 0.91 (3.4) | 1.19 (4.2) | 1.02 (26.7) | 0.86 (3.4) | 0.84 (4.6) | 0.96 (3.1) |
| 65 | 0.83 (3.1) | 0.82 (2.8) | 0.92 (3.3) | 0.74 (4.5) | 1.10 (5.0) | 1.03 (26.8) | 0.84 (3.6) | 0.87 (5.1) | 0.99 (3.2) |
| 80 | 0.25 (10.1) | 0.81 (2.9) | 0.25 (12.4) | 0.28 (11.9) | 0.36 (15.4) | 0.89 (30.8) | 0.25 (12.4) | 0.46 (9.6) | 0.28 (11.2) |
| 96 | 0.86 (3.0) | 0.80 (2.9) | 0.92 (3.3) | 0.69 (4.9) | 1.15 (4.7) | 1.01 (27.2) | 0.79 (3.9) | 0.86 (5.2) | 0.95 (3.3) |
| 100 | 0.73 (3.9) | 0.70 (3.5) | 0.47 (6.6) | 0.55 (6.5) | 0.74 (7.8) | 0.98 (28.2) | 0.51 (6.7) | 0.68 (7.4) | 0.56 (5.9) |
| 127 | 0.23 (12.4) | 0.73 (3.3) | 0.12 (26.7) | 0.18 (20.4) | 0.16 (35.6) | 0.73 (38.0) | 0.13 (26.3) | 0.36 (14.1) | 0.17 (19.4) |
| 128 | 0.86 (3.3) | 0.71 (3.4) | 0.86 (3.9) | 0.73 (5.3) | 1.12 (5.4) | 1.02 (27.6) | 0.76 (4.4) | 0.86 (5.9) | 0.66 (5.1) |
| 129 | 0.93 (3.6) | 0.53 (5.4) | 0.77 (4.7) | 0.78 (5.7) | 1.07 (6.2) | 1.03 (27.9) | 0.85 (5.1) | 0.92 (6.5) | 0.70 (5.5) |
| 160 | 0.93 (3.6) | 0.53 (5.4) | 0.84 (4.3) | 0.74 (6.0) | 1.10 (5.9) | 1.02 (28.1) | 0.90 (4.9) | 0.92 (6.5) | 0.69 (5.6) |
| 200 | 0.41 (8.2) | 0.44 (6.4) | 0.44 (9.3) | 0.50 (10.0) | 0.62 (11.8) | 0.96 (30.8) | 0.42 (10.4) | 0.76 (10.2) | 0.49 (9.1) |
| 255 | 0.23 (14.7) | 0.44 (6.9) | 0.15 (29.8) | 0.24 (22.4) | 0.20 (38.4) | 0.72 (41.5) | 0.16 (29.0) | 0.50 (17.8) | 0.21 (21.5) |
| 256 | 0.78 (4.6) | 0.44 (7.0) | 0.73 (6.0) | 0.72 (7.4) | 1.01 (7.6) | 1.02 (29.4) | 0.72 (6.4) | 0.95 (9.5) | 0.60 (7.0) |
| 1,024 | 0.39 (19.8) | 0.16 (41.3) | 0.81 (18.2) | 0.87 (21.2) | 0.83 (31.1) | 0.93 (45.0) | 0.45 (26.6) | 0.88 (37.2) | 0.48 (22.4) |
| 4,096 | 0.46 (64.0) | 0.22 (139.7) | 0.71 (67.0) | 0.92 (81.4) | 0.93 (104.3) | 0.89 (116.2) | 0.54 (89.5) | 0.96 (133.4) | 0.60 (63.8) |
| 65,536 | 0.65 (818.4) | 0.18 (2,372.5) | 0.86 (928.9) | 0.95 (1,197.0) | 0.98 (1,555.2) | 0.85 (1,584.4) | 0.57 (1,339.7) | 0.99 (2,032.4) | 0.82 (1,047.2) |

Xeon Platinum 8573C, 2 jobs:

| Bytes | `find_byte` | `first_non_ascii` | `find_any2` | `find_any3` | `find_any_of`, 4 | `find_any_of`, 6 | `find_byte_range` | `find_byte_class` | `first_mismatch` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 1.36 (3.1) | 1.24 (3.0) | 1.04 (3.9) | 0.83 (5.2) | 0.75 (7.4) | 0.98 (30.9) | 1.07 (4.3) | 0.77 (5.5) | 1.08 (4.1) |
| 40 | 0.84 (4.0) | 0.86 (3.8) | 0.71 (5.0) | 0.63 (6.4) | 0.53 (12.3) | 0.91 (33.6) | 0.70 (5.6) | 0.46 (9.8) | 0.70 (5.1) |
| 48 | 0.86 (4.1) | 0.84 (3.7) | 0.71 (5.0) | 0.63 (6.1) | 0.82 (8.0) | 0.85 (36.0) | 0.71 (5.5) | 0.71 (6.5) | 0.69 (5.1) |
| 63 | 0.67 (5.6) | 0.84 (3.6) | 0.62 (5.9) | 0.70 (5.6) | 0.35 (18.5) | 0.76 (40.5) | 0.59 (6.6) | 0.38 (12.4) | 1.05 (3.4) |
| 64 | 1.15 (3.1) | 0.85 (3.7) | 0.94 (3.8) | 0.79 (5.2) | 1.26 (5.2) | 0.98 (31.5) | 1.00 (3.9) | 0.83 (5.5) | 0.68 (5.1) |
| 65 | 1.28 (3.8) | 0.97 (4.5) | 0.91 (4.7) | 0.94 (5.2) | 1.04 (6.2) | 0.97 (32.1) | 1.05 (4.5) | 0.81 (6.4) | 0.88 (5.4) |
| 80 | 0.45 (11.1) | 0.94 (4.6) | 0.30 (14.8) | 0.35 (14.0) | 0.35 (18.3) | 0.85 (36.7) | 0.33 (14.4) | 0.45 (11.5) | 0.33 (14.2) |
| 96 | 1.16 (4.1) | 0.92 (4.7) | 1.01 (4.5) | 0.81 (6.2) | 1.10 (5.8) | 0.96 (32.2) | 1.07 (4.5) | 0.81 (6.5) | 0.82 (5.6) |
| 100 | 0.65 (6.6) | 0.62 (5.7) | 0.49 (8.2) | 0.56 (8.6) | 0.74 (9.6) | 0.93 (34.0) | 0.52 (8.4) | 0.58 (10.2) | 0.59 (8.0) |
| 127 | 0.30 (14.5) | 0.63 (5.7) | 0.18 (24.6) | 0.21 (23.6) | 0.22 (31.5) | 0.75 (42.2) | 0.18 (24.5) | 0.33 (17.4) | 0.21 (22.4) |
| 128 | 0.74 (4.5) | 0.54 (5.8) | 0.80 (4.9) | 0.68 (6.6) | 1.03 (6.7) | 0.97 (33.0) | 0.85 (5.0) | 0.81 (7.1) | 0.63 (6.5) |
| 129 | 0.80 (5.3) | 0.66 (6.3) | 0.85 (5.7) | 0.82 (7.0) | 0.99 (7.6) | 0.96 (33.9) | 0.85 (6.0) | 0.85 (8.3) | 0.73 (6.6) |
| 160 | 0.66 (6.3) | 0.66 (6.4) | 0.86 (5.6) | 0.70 (7.1) | 1.09 (7.0) | 0.96 (33.8) | 0.85 (6.0) | 0.90 (7.7) | 0.62 (7.4) |
| 200 | 0.50 (9.5) | 0.59 (7.7) | 0.44 (11.7) | 0.52 (11.5) | 0.60 (14.1) | 0.90 (37.0) | 0.42 (12.6) | 0.74 (12.2) | 0.44 (11.3) |
| 255 | 0.24 (18.0) | 0.49 (8.1) | 0.20 (26.3) | 0.23 (26.0) | 0.26 (33.3) | 0.75 (44.8) | 0.20 (26.7) | 0.53 (19.5) | 0.20 (25.3) |
| 256 | 0.84 (5.7) | 0.57 (8.3) | 0.78 (7.1) | 0.69 (8.9) | 0.96 (9.1) | 0.96 (35.6) | 0.76 (7.5) | 0.94 (11.0) | 0.58 (8.8) |
| 1,024 | 0.58 (16.3) | 0.25 (33.3) | 0.80 (22.6) | 0.91 (23.1) | 1.03 (29.3) | 0.90 (52.7) | 0.58 (24.7) | 0.99 (38.1) | 0.57 (22.2) |
| 4,096 | 0.55 (60.2) | 0.17 (152.7) | 0.76 (79.2) | 0.97 (85.0) | 0.98 (112.5) | 0.90 (130.5) | 0.54 (96.7) | 1.00 (146.5) | 0.59 (79.7) |
| 65,536 | 0.72 (962.3) | 0.21 (2,808.5) | 0.98 (1,134.8) | 0.87 (1,501.8) | 0.97 (1,805.5) | 0.81 (1,923.3) | 0.66 (1,558.1) | 1.00 (2,343.9) | 0.81 (1,342.5) |

Core i7-8700B (`macos-15-intel`), 2 jobs:

| Bytes | `find_byte` | `first_non_ascii` | `find_any2` | `find_any3` | `find_any_of`, 4 | `find_any_of`, 6 | `find_byte_range` | `find_byte_class` | `first_mismatch` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 0.73 (6.1) | 1.55 (3.0) | 0.66 (7.6) | 0.66 (8.9) | 0.72 (13.8) | 0.87 (61.1) | 0.73 (7.8) | 0.78 (9.8) | 0.81 (6.3) |
| 40 | 0.59 (7.0) | 1.21 (3.6) | 0.49 (10.3) | 0.50 (11.2) | 0.74 (19.3) | 0.82 (67.8) | 0.51 (10.2) | 0.47 (18.5) | 0.65 (7.2) |
| 48 | 0.60 (7.0) | 1.21 (3.6) | 0.48 (9.7) | 0.50 (11.3) | 0.67 (15.4) | 0.78 (68.8) | 0.48 (10.0) | 0.65 (11.9) | 0.70 (7.2) |
| 63 | 0.50 (8.3) | 1.20 (3.6) | 0.41 (11.9) | 0.75 (7.4) | 0.41 (25.1) | 0.75 (71.0) | 0.34 (13.3) | 0.38 (23.8) | 0.93 (5.7) |
| 64 | 0.80 (5.2) | 1.22 (3.6) | 0.93 (5.7) | 0.89 (6.7) | 1.06 (11.4) | 1.04 (53.7) | 0.66 (6.9) | 0.99 (7.2) | 0.95 (5.3) |
| 65 | 0.80 (6.1) | 1.10 (4.6) | 0.83 (7.6) | 0.81 (8.7) | 0.85 (13.0) | 1.00 (55.7) | 0.73 (7.6) | 1.03 (8.3) | 0.78 (6.5) |
| 80 | 0.26 (18.2) | 1.05 (4.6) | 0.16 (33.1) | 0.16 (39.6) | 0.33 (35.7) | 0.76 (74.4) | 0.20 (31.5) | 0.38 (21.0) | 0.17 (35.3) |
| 96 | 0.78 (6.0) | 0.83 (5.8) | 0.84 (6.3) | 0.88 (7.5) | 0.94 (12.1) | 0.88 (63.8) | 0.75 (7.7) | 1.20 (8.4) | 0.91 (6.0) |
| 100 | 0.46 (10.2) | 0.85 (6.0) | 0.39 (13.4) | 0.43 (15.6) | 0.64 (18.5) | 0.99 (57.7) | 0.46 (12.6) | 0.87 (12.4) | 0.37 (12.5) |
| 127 | 0.16 (30.0) | 0.81 (6.3) | 0.11 (58.9) | 0.10 (67.3) | 0.20 (59.0) | 0.66 (85.2) | 0.10 (54.7) | 0.34 (34.4) | 0.09 (51.9) |
| 128 | 0.68 (6.8) | 0.86 (6.0) | 0.95 (7.0) | 0.87 (8.0) | 0.87 (13.1) | 1.01 (55.8) | 0.73 (7.2) | 0.94 (9.7) | 0.70 (6.4) |
| 129 | 0.66 (7.6) | 0.80 (7.0) | 0.73 (9.0) | 0.82 (10.1) | 0.80 (15.2) | 0.99 (56.2) | 0.68 (8.8) | 0.88 (11.1) | 0.75 (7.4) |
| 160 | 0.70 (7.2) | 0.82 (6.8) | 0.86 (7.8) | 0.87 (9.1) | 0.91 (13.5) | 1.03 (56.7) | 0.77 (8.0) | 0.98 (12.4) | 0.77 (6.8) |
| 200 | 0.28 (18.5) | 0.67 (8.9) | 0.33 (22.4) | 0.31 (26.1) | 0.49 (27.1) | 0.86 (65.2) | 0.35 (20.8) | 0.63 (21.7) | 0.30 (21.3) |
| 255 | 0.17 (32.2) | 0.63 (10.1) | 0.12 (61.8) | 0.11 (77.0) | 0.23 (62.3) | 0.75 (76.2) | 0.12 (57.3) | 0.33 (45.0) | 0.11 (53.9) |
| 256 | 0.68 (8.5) | 0.58 (10.0) | 0.71 (9.9) | 0.70 (12.1) | 0.81 (17.0) | 0.99 (58.9) | 0.66 (10.6) | 0.86 (15.0) | 0.60 (9.7) |
| 1,024 | 0.45 (25.7) | 0.28 (35.5) | 0.44 (33.4) | 0.47 (41.3) | 0.72 (41.4) | 0.97 (81.3) | 0.45 (34.8) | 0.99 (38.4) | 0.63 (21.0) |
| 4,096 | 0.47 (73.3) | 0.17 (146.5) | 0.49 (104.2) | 0.51 (135.8) | 0.88 (110.5) | 0.81 (174.6) | 0.48 (106.9) | 0.94 (140.3) | 0.58 (73.2) |
| 65,536 | 0.58 (1,065.8) | 0.24 (2,331.6) | 0.67 (1,506.2) | 0.65 (2,035.6) | 0.83 (1,980.9) | 0.77 (2,280.5) | 0.60 (1,725.6) | 0.92 (2,360.2) | 0.98 (1,353.0) |

From 1 KiB, `first_non_ascii` took 0.14-0.28 of its old time, `find_byte`
0.39-0.72, `find_byte_range` 0.45-0.66, `find_any2` 0.44-0.98, `find_any3`
0.47-0.97, `first_mismatch` 0.47-0.98, `find_any_of` 0.62-1.04 and
`find_byte_class` 0.88-1.09. Below that the gain is largest where a partial
block is left: at 127 bytes, where the scalar loop ran 31 bytes, 0.09-0.38
for every operation except `first_non_ascii` (0.63-0.85, which already
overlapped its last block) and the six-needle `find_any_of` (0.66-0.75).
From 40 to 63 bytes, where the SSE2 kernels or the two-load helpers ran
before, the operations other than `first_non_ascii` took 0.31-0.96, except
`first_mismatch` on the Xeon Platinum 8573C at 56 and 63 bytes (1.05-1.10),
where its two-load helper ran.

The costs are at lengths where the old loop left no tail:

- `find_any_of` with four needles: 1.00-1.26 at multiples of 32 from 64 to
  192 bytes on every CPU but the Core i7 (0.85-1.06).
- `find_byte`: 1.11-1.36 at 32, 65 and 96 bytes on Zen 4, Zen 5 and the Xeon
  Platinum 8573C, 0.3 to 1.1 ns more; 0.73-0.96 on the others.
- `first_non_ascii`: 1.07-1.24 at 32 bytes (1.55 on the Core i7), and
  1.05-1.11 from 65 to 96 bytes on Zen 5 and the Core i7.
- `find_byte_class`: 1.07-1.09 on Zen 4 and Zen 5 from 4 KiB, and 1.09 on
  Zen 5 at 1 KiB; 0.92-1.00 on the Intel CPUs.

The same run timed a third build with 64-byte steps (two blocks). It read
within a few hundredths of these numbers on most CPUs, slightly better for
`find_byte_class` on Zen 4 and Zen 5 from 4 KiB (1.03-1.07), and much worse
for `find_byte` on the Core i7: 1.19-1.29 of the old time at multiples of 32
from 128 bytes and from 4 KiB, against 0.47-0.70 with 128-byte steps. Two
earlier layouts measured worse and were dropped: four blocks for every input
below 128 bytes and one overlapping 128-byte step for any remainder, which
classify some bytes twice (up to 1.51 for the four-needle `find_any_of` and
1.41 for `find_byte_class` from 64 to 192 bytes), and 32-byte steps after the
128-byte loop with no loop-free path below 128 bytes (`find_byte` 1.63-1.93
at 64 and 96 bytes). The
*Byte search and counting* table at the top predates this change.

## x86-64 byte counts: 128 bytes per step, no scalar tail

The AVX2 count kernels (`count_byte`, `count_byte_range` and
`count_byte_class`, which `Auto` runs on every x86-64 CPU with AVX2; from 4
KiB `count_byte_class` runs a separate POPCNT kernel, unchanged here) reduced
every 32-byte block with `vpsadbw` into 64-bit counters, and counted the last
`len % 32` bytes, up to 31, with a scalar loop. Below 64 bytes
`count_byte_range` and `count_byte_class` ran the SSE2 kernels. Now:

- They take 128 bytes per step: four compares, each match -1, added
  together and subtracted from one byte-lane counter, which `vpsadbw` widens
  into 64-bit totals once per 62 steps.
- What is left, 0 to 127 bytes, or a whole input from 32 to 127 bytes, runs
  as up to three whole blocks and, for the last 1 to 31 bytes, the block
  ending at the input's end with the bytes already counted cleared by a
  64-byte mask (`COUNT_TAIL_MASK`). No scalar tail runs.
- `count_byte_range` and `count_byte_class` start at 32 bytes. `count_byte`
  keeps the two-load POPCNT kernel from 32 to 63 bytes where the CPU has
  POPCNT.
- `count_byte_range` tests `x - low <= high - low` with `vpminub` and one
  compare.

*Before* is `main` at `533a1a8` (the find change above); *after* is this
change. Public API, `Auto`, on the lowercase text with spaces of the NEON
counts section: `count_byte` counts `e`, `count_byte_range` `a` to `m`, and
`count_byte_class` `ASCIIWhitespace`. The fourth column calls the AVX2
`count_byte_class` block kernel directly, the one `Auto` runs below 4 KiB.
In each job (run 48244942516: four Zen 3, two Zen 4, four Xeon 6975P-C and
two `macos-15-intel` Core i7-8700B jobs) the two builds ran alternately, four
times each, each run printing the median of nine timed loops; a cell is the
median per CPU of *after / before*, with *before* in ns per call in
parentheses. The program and workflow are on the `scratch/x86-byte-scans`
branch (commit `4bdfdb4`), which never lands. The unchanged POPCNT kernel,
timed alongside as a control, read 0.97-1.00 from 64 bytes on the Linux
runners and 0.82-1.07 on the Core i7.

Zen 3 (EPYC 7763), 4 jobs:

| Bytes | `count_byte` | `count_byte_range` | `count_byte_class` | class, block kernel |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 1.18 (3.5) | 0.64 (6.8) | 0.88 (7.8) | 0.85 (6.2) |
| 48 | 1.18 (3.4) | 0.46 (8.7) | 0.79 (9.0) | 0.75 (7.5) |
| 63 | 1.18 (3.4) | 0.17 (23.3) | 0.42 (16.9) | 0.37 (15.0) |
| 64 | 1.45 (3.4) | 1.08 (4.1) | 1.04 (7.2) | 1.06 (5.6) |
| 65 | 1.14 (4.4) | 0.83 (5.3) | 1.04 (7.8) | 1.05 (6.2) |
| 96 | 1.25 (3.8) | 0.88 (5.0) | 1.04 (7.8) | 1.03 (6.3) |
| 100 | 0.81 (6.2) | 0.56 (7.8) | 0.88 (9.9) | 0.85 (8.4) |
| 127 | 0.32 (15.7) | 0.16 (27.6) | 0.30 (28.8) | 0.26 (27.3) |
| 128 | 1.30 (4.1) | 0.89 (5.6) | 1.04 (8.7) | 1.00 (7.5) |
| 129 | 1.06 (5.0) | 0.76 (6.6) | 1.00 (9.3) | 1.04 (8.0) |
| 200 | 0.64 (9.2) | 0.45 (12.5) | 0.68 (15.6) | 0.74 (13.4) |
| 256 | 1.18 (5.2) | 0.74 (8.3) | 0.97 (12.2) | 0.91 (11.7) |
| 1,024 | 0.75 (15.7) | 0.56 (27.5) | 0.85 (40.2) | 0.86 (38.9) |
| 4,096 | 0.56 (62.7) | 0.43 (105.5) | 1.00 (120.0) | 0.79 (147.6) |
| 16,384 | 0.63 (231.9) | 0.46 (399.3) | 0.99 (439.8) | 0.80 (567.7) |
| 65,536 | 0.71 (914.7) | 0.51 (1,582.0) | 1.00 (1,730.1) | 0.79 (2,250.3) |
| 1,048,576 | 0.83 (24,368.8) | 0.78 (26,460.2) | 1.02 (28,276.3) | 0.83 (36,483.9) |

Zen 4 (EPYC 9V74), 2 jobs:

| Bytes | `count_byte` | `count_byte_range` | `count_byte_class` | class, block kernel |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 1.31 (2.8) | 0.52 (6.4) | 0.87 (6.3) | 0.90 (4.9) |
| 48 | 1.30 (2.8) | 0.43 (8.3) | 0.81 (7.4) | 0.82 (6.1) |
| 63 | 1.31 (2.8) | 0.17 (20.9) | 0.46 (13.2) | 0.40 (12.4) |
| 64 | 1.51 (2.8) | 0.99 (3.6) | 1.00 (6.0) | 1.06 (4.7) |
| 65 | 1.22 (3.4) | 0.93 (4.1) | 1.04 (6.3) | 1.12 (4.9) |
| 96 | 1.29 (3.0) | 0.86 (4.2) | 1.00 (6.6) | 1.06 (5.2) |
| 100 | 0.75 (5.2) | 0.59 (7.0) | 0.89 (8.0) | 0.93 (6.6) |
| 127 | 0.29 (13.4) | 0.19 (22.2) | 0.34 (20.9) | 0.29 (20.7) |
| 128 | 1.17 (3.6) | 0.89 (4.7) | 0.96 (7.5) | 0.99 (6.1) |
| 129 | 1.04 (4.0) | 0.84 (5.2) | 1.04 (7.7) | 1.09 (6.4) |
| 200 | 0.57 (7.7) | 0.46 (10.5) | 0.76 (12.1) | 0.81 (10.3) |
| 256 | 1.06 (4.7) | 0.72 (7.2) | 0.93 (10.5) | 0.89 (10.0) |
| 1,024 | 0.72 (13.7) | 0.52 (23.5) | 0.86 (34.0) | 0.83 (33.8) |
| 4,096 | 0.60 (49.8) | 0.44 (88.3) | 1.00 (99.1) | 0.79 (127.6) |
| 16,384 | 0.55 (200.3) | 0.41 (348.2) | 1.00 (393.1) | 0.79 (491.4) |
| 65,536 | 0.70 (807.0) | 0.48 (1,373.9) | 1.01 (1,513.9) | 0.79 (1,947.6) |
| 1,048,576 | 0.83 (14,334.2) | 0.56 (22,779.5) | 1.00 (24,997.5) | 0.80 (31,762.8) |

Xeon 6975P-C, 4 jobs:

| Bytes | `count_byte` | `count_byte_range` | `count_byte_class` | class, block kernel |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 1.26 (2.7) | 0.57 (5.0) | 0.87 (5.1) | 0.92 (3.9) |
| 48 | 1.26 (2.7) | 0.47 (6.7) | 0.92 (5.6) | 0.82 (5.0) |
| 63 | 1.26 (2.7) | 0.17 (18.6) | 0.36 (14.2) | 0.34 (12.1) |
| 64 | 1.39 (2.4) | 1.00 (3.1) | 1.00 (5.0) | 0.95 (4.3) |
| 65 | 1.21 (3.0) | 0.93 (3.6) | 1.05 (5.2) | 1.15 (4.3) |
| 96 | 1.33 (2.8) | 0.92 (3.6) | 0.98 (5.6) | 0.92 (5.3) |
| 100 | 0.92 (4.0) | 0.51 (7.1) | 0.82 (7.5) | 0.89 (6.5) |
| 127 | 0.23 (16.1) | 0.14 (26.1) | 0.29 (21.4) | 0.28 (20.7) |
| 128 | 1.18 (3.1) | 0.86 (4.2) | 0.94 (6.6) | 0.92 (6.2) |
| 129 | 1.08 (3.6) | 0.72 (5.4) | 1.09 (6.8) | 1.08 (6.3) |
| 200 | 0.60 (7.3) | 0.38 (11.7) | 0.78 (11.9) | 0.82 (10.8) |
| 256 | 1.13 (4.4) | 0.65 (7.1) | 0.88 (11.9) | 0.90 (11.2) |
| 1,024 | 0.61 (15.2) | 0.46 (27.6) | 0.80 (42.7) | 0.83 (40.8) |
| 4,096 | 0.50 (56.8) | 0.49 (99.0) | 1.00 (143.7) | 0.81 (158.7) |
| 16,384 | 0.50 (216.4) | 0.47 (382.1) | 1.00 (555.9) | 0.81 (619.6) |
| 65,536 | 0.68 (830.9) | 0.53 (1,524.6) | 1.00 (2,210.7) | 0.82 (2,461.5) |
| 1,048,576 | 0.68 (13,418.1) | 0.55 (24,451.6) | 1.00 (35,240.8) | 0.82 (39,377.3) |

Core i7-8700B (`macos-15-intel`), 2 jobs:

| Bytes | `count_byte` | `count_byte_range` | `count_byte_class` | class, block kernel |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 1.29 (4.8) | 0.49 (11.9) | 0.85 (9.8) | 0.71 (8.4) |
| 48 | 1.32 (5.0) | 0.38 (14.8) | 1.24 (10.0) | 0.78 (10.5) |
| 63 | 1.56 (4.8) | 0.26 (27.3) | 0.28 (39.3) | 0.19 (37.7) |
| 64 | 1.47 (5.1) | 1.03 (5.7) | 1.65 (8.1) | 1.05 (8.1) |
| 65 | 1.12 (6.0) | 0.77 (7.5) | 1.41 (8.2) | 1.03 (9.3) |
| 96 | 1.19 (5.7) | 0.71 (7.6) | 1.24 (8.5) | 0.99 (8.8) |
| 100 | 0.64 (11.7) | 0.41 (14.1) | 0.96 (12.6) | 0.71 (13.6) |
| 127 | 0.16 (43.9) | 0.11 (51.9) | 0.28 (40.8) | 0.21 (42.5) |
| 128 | 1.38 (5.9) | 0.81 (7.3) | 1.06 (11.2) | 0.92 (9.9) |
| 129 | 1.10 (7.4) | 0.63 (9.9) | 1.26 (10.3) | 0.99 (10.4) |
| 200 | 0.45 (18.5) | 0.30 (23.5) | 0.82 (21.6) | 0.57 (20.7) |
| 256 | 1.07 (8.4) | 0.73 (12.4) | 0.97 (14.9) | 0.90 (14.4) |
| 1,024 | 0.74 (22.9) | 0.51 (33.7) | 0.78 (51.3) | 0.83 (45.6) |
| 4,096 | 0.54 (89.4) | 0.45 (118.8) | 1.00 (166.2) | 0.77 (175.4) |
| 16,384 | 0.45 (320.1) | 0.46 (441.6) | 0.92 (677.8) | 0.78 (685.1) |
| 65,536 | 0.61 (1,214.0) | 0.50 (2,138.5) | 0.88 (3,177.3) | 0.74 (2,914.7) |
| 1,048,576 | 0.76 (27,228.2) | 0.58 (45,522.6) | 1.02 (53,627.1) | 0.79 (53,646.8) |

From 4 to 64 KiB, `count_byte` took 0.45-0.71 of its old time,
`count_byte_range` 0.41-0.53 and the class block kernel 0.74-0.82; at 1 MiB,
where memory bandwidth bounds them, 0.55-0.83. At 127 bytes, where the scalar
loop ran 31 bytes, all three took 0.11-0.34, and `count_byte_range` 0.17-0.64
from 32 to 63 bytes, where SSE2 ran.

The costs:

- `count_byte`: 1.06-1.51 at multiples of 32 from 64 to 256 bytes, where the
  old loop left no tail (2.4 to 8.4 ns before), and 1.04-1.22 at 65 and 129.
- `count_byte` from 32 to 63 bytes: 1.18-1.31 (up to 1.56 on the Core i7),
  though it runs the same POPCNT kernel as before; the path through
  `AVX2.count_byte` compiles to the same instructions in both builds, and the
  cause was not found.
- The class block kernel: 1.04-1.15 at 65 and 129 bytes. `count_byte_class`
  through `Auto` read up to 1.65 on the Core i7 at 64 to 129 bytes and
  0.94-1.09 on the others.

The POPCNT kernel stays `Auto`'s choice for `count_byte_class` from 4 KiB:
there the block kernel took 0.82-0.92 of its time on the Xeon 6975P-C and the
Core i7 but 0.99-1.07 on Zen 3 and Zen 4. An earlier version counted the
whole blocks left with a loop and popcounted the last block's mask in
Crystal, which compiles to a bit-twiddling sequence without POPCNT;
`count_byte` read 1.35-2.07 from 32 to 96 bytes (run 48242638825). The
*Byte search and counting* table at the top predates this change.

## x86-64 SSE2 byte scans: no scalar tail, 16 to 31 bytes without a loop

The SSE2 byte-scan kernels are what `Auto` runs from 16 to 31 bytes on every
x86-64 CPU (from 32 it runs AVX2 where the CPU has it) and at every length on
a CPU without AVX2. Eight of them (`find_byte`, `first_non_ascii`,
`find_any2`, `find_any3`, `find_byte_range`, `first_mismatch`, `count_byte`
and `count_byte_range`) were a Crystal loop around one asm block per 16-byte
block, the six with needles broadcasting them again for every block; the others
(`find_any_of`'s four-needle and nibble kernels, `find_byte_class` and
`count_byte_class`) were asm loops whose last 1 to 15 bytes ran in a scalar
loop, as the counts' did. Now:

- Each is one asm loop with its setup before it. The finds take the 16-byte
  block ending at the input's end last, which may overlap the one before it.
  The counts take that block with the bytes already counted cleared by a
  32-byte mask (`COUNT_TAIL_MASK`), and skip it when the length is a
  multiple of 16; they sum matches with `psadbw` against zero, 255 per byte.
- From 16 to 31 bytes there is no loop: the block at 0 and, unless the input
  is exactly 16 bytes, the block ending at the input's end. A find returns
  the first block's match when it has one.
- The kernels that need no SSSE3 are `@[AlwaysInline]`. LLVM inlined the
  per-block kernels into the dispatchers and not the larger new ones, and the
  call cost about a cycle at 16 bytes.
- `find_byte_range` and `count_byte_range` test `x - low` (wrapping) against
  `high - low` with one saturating subtract: three instructions where there
  were seven.
- The loops start on a 32-byte boundary.
- The AVX2 kernels hand inputs below 32 bytes, which only explicit `AVX2` and
  `AVX512` requests give them, to these kernels; they ran Scalar there.
  AVX2's verified nibble kernel (`find_any_of` with more than eight distinct
  needles) takes the block ending at the input's end last, where a scalar
  loop ran up to 31 bytes.

*Before* is `main` at `3332c0f`; *after* is this change and the next one
(tables passed by pointer), which changes only `find_any_of` with five or
more needles: those rows are in the next section. Public API on 20 letters
from `g` to `z` with no match: `find_byte` looks for `"`, `find_any2` for `"`
and `\`, `find_any3` and the four-needle `find_any_of` add newline (and
carriage return), `find_byte_range` looks for `0` to `9`, `find_byte_class`
and `count_byte_class` use `ASCIIWhitespace`, `first_mismatch` compares
equal slices, `count_byte` counts `j` and `count_byte_range` `a` to `m`. In
each job (run 48254806565: four Xeon 6975P-C, two Zen 3, four Zen 4 and two
`macos-15-intel` Core i7-8700B jobs) the two builds ran alternately, four
times each, each run printing the median of nine timed loops; a cell is the
median per CPU of *after / before*, with *before* in ns per call in
parentheses. The program and workflow are on the `scratch/x86-byte-scans`
branch (commit `d986cf2`), which never lands.

`Auto`, 16 to 31 bytes (bytes across the top):

Xeon 6975P-C, 4 jobs:

| Operation | 16 | 17 | 20 | 24 | 31 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `find_byte` | 1.17 (1.6) | 0.92 (2.2) | 0.92 (2.2) | 0.92 (2.2) | 0.91 (2.2) |
| `first_non_ascii` | 1.16 (1.6) | 0.90 (2.2) | 0.90 (2.2) | 0.90 (2.2) | 0.90 (2.2) |
| `find_any2` | 1.08 (1.8) | 0.78 (2.8) | 0.78 (2.8) | 0.76 (2.8) | 0.77 (2.8) |
| `find_any3` | 0.97 (2.2) | 0.75 (3.4) | 0.74 (3.4) | 0.75 (3.4) | 0.75 (3.4) |
| `find_any_of`, 4 needles | 0.98 (7.9) | 0.93 (8.6) | 0.76 (10.6) | 0.62 (13.1) | 0.46 (17.8) |
| `find_byte_range` | 1.17 (4.9) | 0.98 (5.5) | 0.99 (5.5) | 0.99 (5.4) | 0.99 (5.5) |
| `find_byte_class` | 0.95 (3.8) | 1.04 (3.9) | 0.75 (5.4) | 0.62 (6.7) | 0.40 (10.1) |
| `first_mismatch` | 0.96 (3.6) | 0.75 (5.1) | 0.76 (5.0) | 0.76 (5.0) | 0.75 (5.0) |
| `count_byte` | 0.79 (3.7) | 0.76 (4.1) | 0.53 (5.9) | 0.39 (8.0) | 0.27 (11.6) |
| `count_byte_range` | 0.78 (5.3) | 0.75 (6.0) | 0.50 (9.1) | 0.35 (12.9) | 0.22 (20.7) |
| `count_byte_class` | 1.00 (3.7) | 0.98 (4.6) | 0.73 (6.1) | 0.55 (8.1) | 0.38 (11.8) |

Zen 3 (EPYC 7763), 2 jobs:

| Operation | 16 | 17 | 20 | 24 | 31 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `find_byte` | 1.22 (2.8) | 0.91 (3.4) | 0.91 (3.4) | 0.91 (3.4) | 0.91 (3.4) |
| `first_non_ascii` | 1.12 (2.5) | 0.90 (3.1) | 0.90 (3.1) | 0.90 (3.1) | 0.90 (3.1) |
| `find_any2` | 1.10 (3.1) | 0.78 (4.4) | 0.78 (4.4) | 0.78 (4.4) | 0.78 (4.4) |
| `find_any3` | 1.18 (3.4) | 0.76 (5.3) | 0.76 (5.3) | 0.76 (5.3) | 0.76 (5.3) |
| `find_any_of`, 4 needles | 1.05 (11.8) | 0.98 (13.1) | 0.84 (15.3) | 0.69 (18.4) | 0.53 (24.0) |
| `find_byte_range` | 1.14 (6.9) | 0.96 (7.8) | 0.96 (7.8) | 0.96 (7.8) | 0.96 (7.8) |
| `find_byte_class` | 1.05 (6.2) | 1.05 (6.8) | 0.88 (8.1) | 0.75 (9.5) | 0.56 (12.8) |
| `first_mismatch` | 0.95 (6.5) | 0.82 (7.2) | 0.83 (7.2) | 0.83 (7.2) | 0.83 (7.2) |
| `count_byte` | 1.00 (4.4) | 0.83 (5.3) | 0.54 (8.1) | 0.42 (10.4) | 0.28 (15.8) |
| `count_byte_range` | 0.91 (6.9) | 0.84 (7.8) | 0.60 (10.9) | 0.44 (14.9) | 0.30 (21.5) |
| `count_byte_class` | 1.10 (6.2) | 1.14 (6.9) | 0.93 (8.4) | 0.76 (10.3) | 0.53 (14.7) |

Zen 4 (EPYC 9V74), 4 jobs:

| Operation | 16 | 17 | 20 | 24 | 31 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `find_byte` | 1.13 (1.9) | 0.84 (2.6) | 0.84 (2.6) | 0.84 (2.6) | 0.84 (2.6) |
| `first_non_ascii` | 1.26 (1.6) | 0.91 (2.1) | 0.93 (2.1) | 0.94 (2.1) | 0.93 (2.1) |
| `find_any2` | 1.21 (2.1) | 0.81 (3.0) | 0.81 (3.0) | 0.80 (3.0) | 0.81 (3.0) |
| `find_any3` | 1.20 (2.2) | 0.73 (3.7) | 0.72 (3.7) | 0.72 (3.7) | 0.72 (3.7) |
| `find_any_of`, 4 needles | 0.97 (7.6) | 0.99 (8.0) | 0.85 (9.2) | 0.69 (11.5) | 0.53 (15.1) |
| `find_byte_range` | 1.22 (4.3) | 1.03 (4.9) | 1.03 (4.9) | 1.03 (4.9) | 1.03 (4.9) |
| `find_byte_class` | 0.96 (4.2) | 1.07 (4.4) | 0.87 (5.4) | 0.72 (6.4) | 0.55 (8.5) |
| `first_mismatch` | 1.06 (3.9) | 0.90 (4.5) | 0.90 (4.5) | 0.90 (4.5) | 0.91 (4.5) |
| `count_byte` | 0.97 (3.0) | 0.82 (3.6) | 0.56 (5.3) | 0.42 (7.0) | 0.27 (11.1) |
| `count_byte_range` | 0.95 (4.3) | 0.84 (5.0) | 0.59 (7.2) | 0.42 (10.1) | 0.28 (15.2) |
| `count_byte_class` | 1.03 (3.9) | 1.12 (4.3) | 0.90 (5.5) | 0.73 (6.7) | 0.55 (9.0) |

Core i7-8700B (`macos-15-intel`), 2 jobs:

| Operation | 16 | 17 | 20 | 24 | 31 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `find_byte` | 0.78 (6.7) | 0.73 (8.0) | 0.74 (8.0) | 0.73 (8.1) | 0.73 (8.3) |
| `first_non_ascii` | 1.11 (2.5) | 0.86 (3.3) | 0.86 (3.3) | 0.85 (3.4) | 0.85 (3.3) |
| `find_any2` | 1.07 (5.3) | 0.93 (6.3) | 0.96 (6.3) | 0.93 (6.4) | 0.93 (6.5) |
| `find_any3` | 1.06 (6.8) | 0.90 (8.2) | 0.90 (8.4) | 0.91 (8.3) | 0.90 (8.4) |
| `find_any_of`, 4 needles | 0.91 (11.7) | 0.90 (12.9) | 0.70 (16.3) | 0.54 (21.7) | 0.38 (30.8) |
| `find_byte_range` | 1.08 (5.3) | 0.75 (8.0) | 0.74 (8.1) | 0.73 (8.1) | 0.82 (8.1) |
| `find_byte_class` | 1.25 (5.8) | 1.15 (7.0) | 0.87 (9.2) | 0.64 (12.2) | 0.44 (17.3) |
| `first_mismatch` | 0.80 (3.9) | 0.74 (4.4) | 0.69 (4.4) | 0.68 (4.4) | 0.68 (4.5) |
| `count_byte` | 0.70 (4.9) | 0.70 (5.1) | 0.54 (6.8) | 0.37 (9.9) | 0.25 (14.7) |
| `count_byte_range` | 1.13 (5.4) | 1.09 (5.9) | 0.82 (7.9) | 0.65 (10.6) | 0.40 (16.2) |
| `count_byte_class` | 1.10 (6.6) | 0.99 (8.4) | 0.65 (13.1) | 0.43 (20.2) | 0.28 (30.4) |

From 17 to 31 bytes `find_byte`, `first_non_ascii`, `find_any2`, `find_any3`
and `first_mismatch` took 0.68-0.96 of their time and `find_byte_range`
0.73-1.03. Where the scalar loop ran, the gain grows with the bytes it took:
at 31 bytes the four-needle `find_any_of`, `find_byte_class` and the counts
took 0.22-0.56.

Explicit `SSE2` (what a CPU without AVX2 runs), the range from 32 to 100
bytes / the range at 1 and 4 KiB, with *before* at 4 KiB in ns:

| Operation | Xeon 6975P-C | Zen 3 | Zen 4 | Core i7-8700B |
| --- | ---: | ---: | ---: | ---: |
| `find_byte` | 0.69-1.10 / 0.41-0.49 (271) | 0.76-1.00 / 0.49-0.55 (295) | 0.59-0.92 / 0.40 (253) | 0.56-0.84 / 0.25-0.34 (460) |
| `first_non_ascii` | 0.84-1.11 / 0.43-0.53 (267) | 0.74-1.00 / 0.50-0.51 (315) | 0.69-0.95 / 0.39-0.40 (246) | 0.69-1.09 / 0.39 (285) |
| `find_any2` | 0.60-0.94 / 0.38-0.45 (323) | 0.74-0.99 / 0.50-0.52 (325) | 0.55-0.89 / 0.39-0.40 (267) | 0.61-0.85 / 0.38-0.40 (424) |
| `find_any3` | 0.66-0.92 / 0.42-0.46 (380) | 0.54-0.87 / 0.35 (485) | 0.52-0.75 / 0.40 (351) | 0.64-0.91 / 0.41-0.43 (511) |
| `find_any_of`, 4 needles | 0.67-1.03 / 0.99-1.00 (201) | 0.76-1.08 / 1.01 (255) | 0.78-1.08 / 1.00-1.01 (216) | 0.71-1.11 / 1.11-1.21 (265) |
| `find_byte_range` | 0.92-1.40 / 0.37-0.45 (334) | 0.86-1.14 / 0.52-0.53 (328) | 0.76-1.18 / 0.46-0.48 (307) | 0.59-1.02 / 0.27-0.29 (789) |
| `find_byte_class` | 0.81-1.11 / 0.98-1.00 (259) | 0.90-1.09 / 1.00-1.01 (289) | 0.89-1.14 / 1.12-1.13 (223) | 0.70-1.01 / 0.99 (355) |
| `first_mismatch` | 0.99-1.34 / 0.36-0.47 (320) | 1.02-1.18 / 0.48 (354) | 0.98-1.11 / 0.49-0.50 (282) | 0.76-0.94 / 0.40-0.46 (360) |
| `count_byte` | 0.39-0.74 / 0.31 (370) | 0.37-0.83 / 0.19-0.21 (477) | 0.31-0.76 / 0.21-0.24 (378) | 0.35-0.71 / 0.21-0.24 (601) |
| `count_byte_range` | 0.35-0.79 / 0.26-0.30 (478) | 0.44-0.88 / 0.30-0.32 (569) | 0.40-0.78 / 0.32 (444) | 0.52-0.86 / 0.23-0.26 (646) |
| `count_byte_class` | 0.61-1.29 / 0.93 (312) | 0.80-1.09 / 1.00-1.01 (330) | 0.80-1.03 / 0.92 (245) | 0.50-0.98 / 0.89-0.92 (398) |

From 1 KiB the eight kernels that ran per block took 0.19-0.55 of their
time. The three that were asm loops already read 0.89-1.21 there: their
loops are the same instructions, placed elsewhere. The *Byte search and
counting* table at the top predates this change.

The costs:

- At exactly 16 bytes, where the old kernels ran one block and returned, the
  new ones also test the length and branch past the second block.
  `find_byte`, `first_non_ascii`, `find_any2`, `find_any3` and
  `find_byte_range` read 1.06-1.26 (1.6 to 6.9 ns before), except
  `find_byte` on the Core i7 (0.78) and `find_any3` on the Xeon (0.97); the
  others read 0.70-1.25.
- At 17 bytes, where the old kernels took one block and one byte,
  `find_byte_class` and `count_byte_class` read up to 1.15 and
  `count_byte_range` 1.09 on the Core i7.
- Explicit `SSE2` from 32 to 64 bytes: `find_byte_range` up to 1.40 (Xeon,
  at 32), `first_mismatch` up to 1.34 (Xeon, at 40) and `count_byte_class`
  up to 1.29 (Xeon, at 32); the others up to 1.11.
- The AVX2 kernels `Auto` runs from 64 bytes changed only in placement,
  except the verified nibble kernel (next section); they read 0.79-1.30, the
  top `count_byte_range` on the Core i7.

Considered and dropped:

- From 16 to 31 bytes, both blocks' masks joined without a branch
  (`head | tail << (n - 16)`), in kernels not yet inlined: at 16 bytes the
  finds read 1.24-1.56 on the Xeons (run 48251001834).
- Pinning the general registers of every SSE2 and AVX2 byte-scan loop and
  placing each so that no branch in it crosses or ends on a 32-byte boundary
  (the JCC erratum of Skylake-derived cores): the layout was then the same
  with LLVM 15 and 23, and every loop met the rule, but from 64 bytes
  the Core i7-8700B read 0.73-1.39 of `main`'s time where only placement
  differed, and Zen 4's explicit `SSE2` 0.54-1.67 of the same build without
  it (run 48253897689). The erratum is not all that placement
  decides on these cores.

## `find_any_of` with five or more needles: tables by pointer

For five or more distinct needles `find_any_of` builds two 16-byte nibble
tables and a 32-byte bitmap and passed them to its kernels by value, as
`StaticArray(UInt8, 16)` and `StaticArray(UInt64, 4)`. LLVM passes a
by-value `[16 x i8]` as sixteen separate byte arguments, which the callee
stores back to its stack one at a time: on the M5 Pro, NEON's exact nibble
kernel took 9.75 ns on 24 bytes through that signature and 1.42 ns given the
same tables by pointer. The SSSE3, AVX2 and NEON nibble kernels and
`Scalar.find_any_of_bitmap` now take pointers to the caller's arrays.

`Auto` on the 20-letter input of the previous section, 6 needles
(`{}[]:,`, the exact kernel) and 12 (whitespace, those six, `"` and `\`, the
verified kernel); *before* in ns per call in parentheses.

M5 Pro (NEON), *before* `3332c0f` and *after* this change built locally with
Crystal 1.22.2, run alternately five times each, each run the median of nine
timed loops:

| Bytes | 6 needles | 12 needles |
| ---: | ---: | ---: |
| 16 | 0.57 (16.6) | 0.62 (27.9) |
| 24 | 0.56 (16.6) | 0.68 (29.1) |
| 32 | 0.56 (16.6) | 0.63 (27.7) |
| 64 | 0.59 (16.8) | 0.69 (26.3) |
| 100 | 0.61 (17.5) | 0.67 (28.3) |
| 256 | 0.65 (19.1) | 0.71 (30.7) |
| 1,024 | 0.74 (31.8) | 0.74 (45.8) |
| 4,096 | 0.92 (102.3) | 0.93 (126.8) |

CI's x86-64 runners, run 48254806565 of the previous section (*before*
`3332c0f`, *after* this change and the previous one). The previous change
reaches these rows only from 17 to 31 bytes (the SSE2 kernels' scalar loop)
and, with 12 needles, through the AVX2 verified kernel's last block from 32
bytes; at 16 bytes and with 6 needles from 32 bytes the difference is this
change alone.

6 needles:

| Bytes | Xeon 6975P-C | Zen 3 | Zen 4 | Core i7-8700B |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 0.53 (33.6) | 0.58 (50.4) | 0.50 (33.5) | 0.63 (53.5) |
| 17 | 0.54 (34.2) | 0.60 (50.8) | 0.50 (33.7) | 0.59 (54.7) |
| 24 | 0.52 (35.4) | 0.57 (53.5) | 0.48 (35.9) | 0.59 (62.8) |
| 31 | 0.49 (37.4) | 0.53 (57.2) | 0.44 (38.5) | 0.53 (65.7) |
| 64 | 0.54 (35.4) | 0.57 (53.3) | 0.51 (34.0) | 0.53 (58.0) |
| 256 | 0.58 (38.1) | 0.59 (56.7) | 0.55 (36.2) | 0.56 (63.6) |
| 1,024 | 0.80 (54.9) | 0.71 (75.5) | 0.68 (49.7) | 0.69 (74.5) |
| 4,096 | 0.92 (118.6) | 0.82 (141.4) | 0.84 (97.7) | 0.76 (147.3) |

12 needles:

| Bytes | Xeon 6975P-C | Zen 3 | Zen 4 | Core i7-8700B |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 0.66 (43.2) | 0.69 (76.1) | 0.61 (44.0) | 0.69 (76.2) |
| 17 | 0.67 (43.8) | 0.70 (76.2) | 0.61 (44.2) | 0.71 (75.1) |
| 24 | 0.64 (45.8) | 0.67 (78.9) | 0.58 (46.3) | 0.69 (77.0) |
| 31 | 0.62 (47.4) | 0.65 (81.7) | 0.54 (49.4) | 0.62 (86.6) |
| 64 | 0.64 (44.6) | 0.68 (79.3) | 0.61 (45.0) | 0.71 (73.2) |
| 256 | 0.69 (49.9) | 0.67 (82.6) | 0.62 (48.3) | 0.79 (77.6) |
| 1,024 | 0.81 (72.4) | 0.76 (104.5) | 0.72 (63.7) | 0.96 (100.3) |
| 4,096 | 0.90 (142.6) | 0.88 (199.9) | 0.72 (138.8) | 1.22 (205.7) |

The saving, 7 to 31 ns a call, does not grow with the input, so the ratio
rises toward 1 as the scan grows. The one cost, 1.22 with 12 needles at 4
KiB on the Core i7, is AVX2's verified kernel, whose last block the previous
change rewrote and whose loop it left alone; the previous section's
unchanged AVX2 loops moved up to 1.30 on the same CPU.

Building the tables still takes most of the remaining time at these
lengths: `find_any_of` with 6 needles ran 9.3 ns at 16 and 24 bytes on the
M5 Pro, and the NEON kernel, called directly with the tables built once, 2.4
to 3.1 ns on 24 bytes. Building them in registers instead of in
stack arrays was measured and dropped: on the M5 Pro the bitmap took 7.5 ns
instead of 3.8 and the tables 5.0 instead of 3.2.

## NEON verified nibble kernel: no scalar tail

`find_any_of` with more than eight distinct needles runs a verified nibble
kernel: the tables flag candidate bytes and each candidate is checked against
the bitmap. NEON's ran 16-byte blocks and then the last 1 to 15 bytes in a
scalar loop. It now runs its loop over the blocks before the one ending at
the input's end and takes that block last (label 3), rescanning bytes already
checked; candidates there that already failed the bitmap fail again. A first
version clamped the offset inside the loop (`cmp`, `csel`), as the exact
kernel's short-input path does, and took 1.42-1.76 of its time from 1 KiB:
the clamp lengthened the loop's dependency chain on the offset.

M5 Pro, `Auto`, on the 20-letter input of the sections above with 9 needles
(whitespace and `{}[]:`) and 12 (those, `,`, `"` and `\`). *Before* is
`3a3263b` (the change above) and *after* this change, built locally with
Crystal 1.22.2 and run alternately five times each, each run the median of
nine timed loops; *before* in ns per call in parentheses:

| Bytes | 9 needles | 12 needles |
| ---: | ---: | ---: |
| 16 | 1.01 (12.6) | 1.00 (17.7) |
| 17 | 0.95 (13.6) | 0.96 (18.3) |
| 24 | 0.92 (14.2) | 0.86 (19.2) |
| 31 | 0.74 (17.4) | 0.76 (22.1) |
| 32 | 0.93 (14.3) | 0.96 (18.2) |
| 40 | 0.85 (15.7) | 0.83 (19.4) |
| 48 | 0.94 (14.3) | 0.89 (18.7) |
| 63 | 0.80 (17.4) | 0.77 (22.3) |
| 64 | 1.03 (13.7) | 0.90 (19.3) |
| 100 | 0.98 (15.2) | 0.90 (19.8) |
| 127 | 0.77 (19.1) | 0.80 (22.9) |
| 256 | 1.00 (17.3) | 0.91 (21.7) |
| 1,024 | 0.99 (31.4) | 0.98 (36.2) |
| 4,096 | 1.01 (114.2) | 0.97 (121.8) |

Where the scalar loop ran, at 17 to 127 bytes off a multiple of 16, the
kernel took 0.74-0.98 of its time; at multiples of 16 0.89-1.03.

## `SIMD::Byte::Set`: `find_any_of`'s tables built once

Two sections up, building its tables took most of a short `find_any_of`
call: the deduplicated needles, a 256-bit bitmap and, with five or more
distinct needles, two 16-byte nibble tables, on every call. A
`SIMD::Byte::Set` builds them once, and `find_any_of(haystack, set)` runs the
same kernel from them.

`Auto` on the 20-letter input of the previous sections (no byte matches, so
every byte is searched), with 5 needles (`{}[]:`), 6 (`{}[]:,`), 9
(space, tab, newline, carriage return and `{}[]:`) and 12 (those nine, `,`,
`"` and `\`); the first two run the exact nibble kernel and the others the
verified one. Each cell is the set's time over the needles' time, both in one
build, the needles' ns per call in parentheses. M5 Pro: built locally with
Crystal 1.22.2, five runs, each the median of nine timed loops. x86-64: CI
run 48257700514, four runs on each of four Xeon 6975P-C, six Zen 4 and two
Core i7-8700B jobs (no Zen 3 runner was assigned), the median of the jobs'
medians.

5 needles:

| Bytes | M5 Pro | Xeon 6975P-C | Zen 4 | Core i7-8700B |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 0.44 (7.7) | 0.35 (14.2) | 0.34 (16.0) | 0.28 (31.8) |
| 24 | 0.46 (7.8) | 0.33 (15.1) | 0.34 (16.4) | 0.33 (30.8) |
| 32 | 0.53 (7.6) | 0.35 (14.5) | 0.32 (16.2) | 0.40 (26.0) |
| 64 | 0.45 (7.8) | 0.31 (15.6) | 0.30 (16.9) | 0.35 (33.4) |
| 100 | 0.51 (8.7) | 0.34 (16.9) | 0.33 (17.9) | 0.39 (32.0) |
| 256 | 0.58 (10.6) | 0.37 (18.7) | 0.39 (19.3) | 0.45 (34.2) |
| 1,024 | 0.99 (23.6) | 0.63 (33.3) | 0.58 (37.8) | 0.57 (47.9) |
| 4,096 | 1.00 (93.6) | 0.87 (97.6) | 0.83 (92.5) | 0.84 (114.0) |

6 needles:

| Bytes | M5 Pro | Xeon 6975P-C | Zen 4 | Core i7-8700B |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 0.41 (8.0) | 0.32 (15.4) | 0.31 (17.6) | 0.29 (31.4) |
| 24 | 0.39 (8.4) | 0.31 (16.2) | 0.32 (17.5) | 0.25 (39.4) |
| 32 | 0.42 (8.4) | 0.33 (15.9) | 0.30 (17.2) | 0.34 (34.2) |
| 64 | 0.40 (8.7) | 0.29 (16.8) | 0.29 (17.7) | 0.36 (33.1) |
| 100 | 0.47 (9.6) | 0.31 (18.2) | 0.31 (18.6) | 0.35 (38.3) |
| 256 | 0.56 (11.3) | 0.35 (20.5) | 0.37 (20.3) | 0.38 (43.2) |
| 1,024 | 0.99 (23.8) | 0.60 (34.5) | 0.56 (39.2) | 0.54 (60.9) |
| 4,096 | 1.00 (94.3) | 0.85 (99.9) | 0.81 (94.7) | 0.74 (145.9) |

9 needles:

| Bytes | M5 Pro | Xeon 6975P-C | Zen 4 | Core i7-8700B |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 0.31 (11.4) | 0.25 (20.5) | 0.25 (22.9) | 0.25 (45.4) |
| 24 | 0.28 (11.6) | 0.28 (21.4) | 0.28 (23.6) | 0.25 (46.0) |
| 32 | 0.29 (11.9) | 0.25 (20.6) | 0.25 (23.0) | 0.19 (45.8) |
| 64 | 0.35 (12.5) | 0.29 (21.3) | 0.26 (23.7) | 0.23 (47.1) |
| 100 | 0.36 (12.9) | 0.33 (22.8) | 0.31 (25.0) | 0.33 (53.7) |
| 256 | 0.46 (15.2) | 0.35 (26.6) | 0.35 (27.0) | 0.33 (65.8) |
| 1,024 | 0.89 (29.7) | 0.68 (50.5) | 0.51 (47.0) | 0.70 (105.6) |
| 4,096 | 0.93 (113.5) | 0.86 (118.8) | 0.78 (108.2) | 0.73 (312.9) |

12 needles:

| Bytes | M5 Pro | Xeon 6975P-C | Zen 4 | Core i7-8700B |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 0.20 (15.4) | 0.20 (25.5) | 0.21 (27.9) | 0.20 (68.0) |
| 24 | 0.22 (15.2) | 0.22 (26.8) | 0.23 (28.7) | 0.20 (70.2) |
| 32 | 0.23 (15.3) | 0.21 (25.7) | 0.20 (28.5) | 0.17 (63.2) |
| 64 | 0.25 (16.2) | 0.23 (26.5) | 0.22 (29.0) | 0.20 (61.3) |
| 100 | 0.27 (17.8) | 0.26 (28.0) | 0.25 (30.1) | 0.24 (62.4) |
| 256 | 0.38 (19.4) | 0.29 (31.6) | 0.29 (32.3) | 0.32 (69.5) |
| 1,024 | 0.79 (33.3) | 0.64 (54.0) | 0.46 (52.5) | 0.59 (124.2) |
| 4,096 | 0.91 (116.2) | 0.83 (123.4) | 0.74 (114.4) | 0.78 (365.3) |

The set saves 4 ns a call (5 needles) to 12 ns (12) on the M5 Pro at 16
bytes, 9 to 20 ns on the Xeon, 11 to 22 ns on Zen 4 and 23 to 54 ns on the
Core i7. At 4 KiB it saves 13 to 21 ns on the Xeon, 16 to 30 ns on Zen 4 and
18 to 85 ns on the Core i7, mostly more than at 16 bytes, which building the
tables does not explain: both paths run the same kernel with the same
tables. On the M5 Pro the saving is gone from 1 KiB with five or six needles.

The per-call path now builds its tables with the set's code and runs the
set's selection. Against the previous section's tip (`7c5cafc`), in the same
runs, it took 0.80-1.00 of its time on the M5 Pro from 16 bytes to 1 KiB,
0.92-1.01 on the Xeon and 0.95-1.01 on Zen 4. The Core i7's medians, 0.81 to
1.23, do not separate the builds: single runs of one cell varied nearly twice
over in both (12 needles at 1,024 bytes: 90 to 133 ns before, 94 to 169
after).

## AVX-512 byte scans: `find_byte`, `count_byte`, `first_non_ascii`, `first_mismatch`

Track 1 had no AVX-512 kernel at the end of the
[tier rollout](../reports/2026-12-x86-tiers.md). A spike of an AVX-512 `find_byte` (scratch branch, CI run
48247575896) took 0.56-0.84 of the AVX2 kernel's time from 256 bytes on CI's
Xeon 6975P-C and Platinum 8573C runners and 0.92-1.10 on the EPYC 9V74 and
9V45. These four scans now have AVX-512 kernels: 256 bytes per step, the
finds combining four 64-byte blocks in vector registers and testing one
mask, the count adding each block's mask with `popcnt` (from 2 KiB into
byte-lane counters instead, which measured faster on Zen 4 from 4 KiB and
no faster anywhere below 2 KiB); the bytes left past the last step run with
no loop, and an input below 64 bytes is one block loaded under a length
mask.

Explicit `AVX512` against explicit `AVX2` in one build, alternating, CI run
48263841678 (five Xeon 6975P-C jobs, one Xeon Platinum 8370C, two Zen 4; Zen
3 has no AVX-512), each cell the median of the jobs' medians of four runs,
AVX2's ns per call in parentheses. The input is the 20-letter one of the
x86-64 sections above: `find_byte` and `first_non_ascii` find nothing,
`count_byte` counts one byte in 20 and `first_mismatch` compares equal
inputs.

`find_byte`:

| Bytes | Xeon 6975P-C | Xeon 8370C | Zen 4 |
| ---: | ---: | ---: | ---: |
| 32 | 0.99 (4.8) | 1.04 (5.6) | 1.23 (4.7) |
| 64 | 1.53 (3.4) | 1.18 (5.3) | 1.37 (4.4) |
| 128 | 1.05 (4.9) | 1.14 (5.7) | 1.23 (4.7) |
| 256 | 0.93 (6.0) | 0.87 (7.7) | 1.17 (5.7) |
| 512 | 0.87 (7.3) | 0.88 (9.4) | 1.02 (7.2) |
| 1,024 | 0.75 (10.3) | 0.64 (13.9) | 0.82 (10.3) |
| 4,096 | 0.71 (29.8) | 0.54 (42.2) | 0.74 (30.6) |
| 16,384 | 0.78 (108.8) | 0.56 (157.1) | 0.83 (108.6) |
| 65,536 | 0.72 (560.8) | 0.64 (645.1) | 1.00 (560.4) |

`count_byte`:

| Bytes | Xeon 6975P-C | Xeon 8370C | Zen 4 |
| ---: | ---: | ---: | ---: |
| 32 | 0.95 (4.9) | 1.04 (5.6) | 1.11 (5.2) |
| 64 | 0.85 (6.0) | 0.94 (6.8) | 1.04 (6.0) |
| 128 | 0.87 (6.2) | 0.99 (7.1) | 1.02 (6.3) |
| 256 | 0.89 (7.0) | 0.87 (8.6) | 1.06 (6.8) |
| 512 | 0.83 (8.2) | 0.85 (9.7) | 0.87 (8.4) |
| 1,024 | 0.80 (10.2) | 0.88 (13.0) | 0.80 (11.6) |
| 4,096 | 0.68 (35.8) | 0.84 (34.7) | 0.94 (31.3) |
| 16,384 | 0.93 (108.0) | 0.99 (120.2) | 0.96 (115.9) |
| 65,536 | 0.75 (569.8) | 0.75 (630.8) | 1.00 (560.6) |

`first_non_ascii`:

| Bytes | Xeon 6975P-C | Xeon 8370C | Zen 4 |
| ---: | ---: | ---: | ---: |
| 32 | 0.98 (5.6) | 1.04 (6.5) | 1.15 (5.5) |
| 64 | 1.14 (5.4) | 1.20 (6.2) | 1.31 (5.2) |
| 128 | 1.19 (5.3) | 1.24 (6.2) | 1.31 (5.2) |
| 256 | 1.03 (6.2) | 0.99 (7.8) | 1.20 (5.9) |
| 512 | 0.94 (7.4) | 1.07 (8.6) | 1.07 (7.1) |
| 1,024 | 0.89 (9.3) | 0.88 (12.4) | 0.93 (9.2) |
| 4,096 | 0.46 (34.1) | 0.58 (33.2) | 0.89 (22.7) |
| 16,384 | 0.68 (80.3) | 0.58 (118.6) | 1.03 (76.3) |
| 65,536 | 0.83 (420.2) | 0.66 (615.6) | 1.00 (559.2) |

`first_mismatch`:

| Bytes | Xeon 6975P-C | Xeon 8370C | Zen 4 |
| ---: | ---: | ---: | ---: |
| 32 | 0.80 (7.1) | 0.86 (8.2) | 0.89 (7.3) |
| 64 | 0.89 (6.6) | 0.94 (7.7) | 0.96 (6.8) |
| 128 | 0.89 (7.0) | 0.97 (8.0) | 0.96 (7.0) |
| 256 | 0.88 (7.6) | 0.88 (8.9) | 0.96 (7.5) |
| 512 | 0.88 (8.8) | 0.86 (11.2) | 0.86 (9.3) |
| 1,024 | 0.79 (12.1) | 0.72 (15.9) | 0.85 (13.0) |
| 4,096 | 0.62 (41.7) | 0.74 (48.8) | 1.00 (39.8) |
| 16,384 | 0.66 (148.2) | 0.74 (187.8) | 1.03 (155.8) |
| 65,536 | 0.87 (834.6) | 0.65 (1291.3) | 1.00 (1118.0) |

From 1 KiB the AVX-512 kernels took 0.46-0.99 of the AVX2 kernels' time on
the two Xeons and 0.74-1.03 on Zen 4, whose AVX-512 units execute 512-bit
operations as two 256-bit halves. The earlier round with the same kernels
(run 48262984563: two Xeon 6975P-C, six Zen 4 and one Zen 5 job) measured
0.53-0.96, 0.75-1.03 and, on the one Zen 5, 0.49-1.16 from 1 KiB.

`Auto` takes them from 512 bytes (`SIMD::AVX512_SCAN_MIN`). From 512 every
cell of both runs on the Xeons and Zen 4 lies between 0.46 and 1.07. From 256
to 511 the Xeons measured 0.78-1.04, but Zen 4 measured 0.85-1.00 at 256
bytes in one run and 0.96-1.20 in the other. Below 256 the AVX-512
`first_mismatch` and, on the Xeons, `count_byte` stay faster, while
`find_byte` and `first_non_ascii` mostly do not; explicit `AVX512` runs them
there anyway, as a tier ceiling (D4), at up to 1.53 (`find_byte`, 64 bytes,
Xeon 6975P-C).

The AVX-512 kernels are selected by `CPU.resolve_wide`, a copy of
`CPU.resolve` that returns `AVX512` where they run, so the dispatchers' AVX2
path is the jump-table entry and call it was. A first version tested the
rung inside the AVX2 branch, where `CPU.tier(backend)` became a second jump
table. Comparing builds below 1 KiB measured where unchanged code landed,
not the change: in run 48264287634 explicit `AVX2`, which runs the same AVX2
kernel in both builds through a selection one compare longer, took
0.74-1.65 of its time before from 32 to 1,023 bytes (0.74-0.93 for
`first_mismatch`, 1.00-1.65 for the others) and `Auto` 0.66-1.61; one run
earlier, without the explicit-`AVX2` timings in the benchmark, `Auto` read
0.82-1.44 below 256 bytes.

The four kernels were checked against `Scalar` at every length to 700 and
every match position to 300 (and the last 300 beyond), at offsets 0, 1 and
63 into a larger buffer, and on 2,000 random inputs to 5 KiB plus lengths around the
count's 2 KiB switch and its sums every 63 steps: 2.85 million cases per
runner, no failure, on Xeon 6975P-C and 8370C, Zen 4 and Zen 5.

## SME `fmopa` gemm spike on the M5 Pro (TRIAGE P2-B2)

This spike and its decision predate [SME integration](#sme-gemm-on-the-m5-pro-fmopa-panels-in-neons-tier).
Today `Auto` selects SME for eligible shapes. To keep the library's NEON
baseline, run the probe with `SIMD_DISABLE_FEATURES=sme`.

The standalone `tools/probes/SME/GEMM-float32-spike.cr` requires a 64-byte
streaming vector length. It compared one SME f32 gemm kernel with the
library's NEON gemm (`SIMD::Algebra::Linear.gemm_f32` under `Auto`) and
`Scalar` on square matrices with alpha 1 and beta 0. The kernel uses only
SME and streaming SVE instructions, which LLVM 15 assembles. The spike
was built with the official Crystal 1.22.2 on LLVM
15.0.7 and with Homebrew's Crystal 1.22.1 on LLVM 23.1.4, and the two
builds' timings did not differ beyond the noise. The M5 Pro reports
FEAT_SME and SME2 with a 64-byte streaming vector length (16 f32 lanes) and
no FEAT_SME_FA64, so NEON is illegal in streaming mode.

The kernel packs each 16-row panel of A, transposed, then, inside one
`smstart`/`smstop`, accumulates every 16 x 64 block of C in the four f32 ZA
tiles. Per step of `k` that is one load of the packed A column, four loads
of B's row and four `fmopa` (16 x 16 outer products, 256 multiply-adds each).
The spike needs `m % 16 == 0` and `n % 64 == 0`.

Eight runs (three on LLVM 23, then five alternating LLVM 15 and LLVM 23)
while other work kept the load average at 20-32. Each cell is the median of
seven samples; the load makes the ranges wide, and the absolute rates are
lower bounds:

| Size | `Scalar`, ms | NEON, ms | SME, ms | NEON GFLOP/s | SME GFLOP/s | SME / NEON |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 0.07-0.10 | 0.011-0.013 | 0.0039-0.0059 | 41-47 | 89-134 | 0.34-0.48 |
| 128 | 0.61-0.76 | 0.094-0.11 | 0.017-0.040 | 40-45 | 106-244 | 0.18-0.39 |
| 256 | 5.8-8.3 | 0.78-1.43 | 0.072-0.18 | 24-43 | 184-469 | 0.077-0.17 |
| 512 | 62-141 | 7.7-12.5 | 0.35-0.98 | 21-35 | 275-769 | 0.043-0.092 |
| 1,024 | - | 56.9-113.0 | 3.2-6.2 | 19-38 | 344-662 | 0.055-0.066 |

- **SME wins at every size in every run, by 2.1-3.0x at 64 and 15-18x at
  1,024.** The
  largest relative difference from `Scalar`'s result was 4.5e-6, from the
  different order of the sums.
- **Much of the gap is the NEON gemm's own.** Its 4 x 4 register tiles read
  A and B unpacked, and it falls from 41-47 GFLOP/s at 64 to 19-38 at 1,024. A
  packed NEON kernel would narrow the gap, but not past SME's 16 x 64 block
  per `k`.
- **`smstart` and `smstop` zero every Z and P register.** The first version
  listed only the five Z registers it used as clobbered. Floats the compiler
  kept in V registers across the call came back as zero, and the timings
  read infinite. A streaming block must clobber all of `z0`-`z31` and
  `p0`-`p15`.
- **Decision: positive.** An SME tier for `gemm_f32` is worth building; see
  `docs/TRIAGE.md` P2-B2 for what it needs. No GitHub-hosted runner has SME,
  so it would be verified on local hardware only (`docs/TECHNICAL-DEBT.md` item 2).
- **Against the 4 x 16 NEON gemm that replaced the 4 x 4 one** (next
  section), three runs at load average 23-31 gave SME / NEON 1.00-1.05 at
  64, 0.56-0.60 at 128, 0.29-0.34 at 256, 0.17-0.21 at 512 and 0.11-0.16
  at 1,024, with NEON at 63-97 GFLOP/s. SME no longer gains at 64, so the
  tier would start near 128; the decision stands for larger sizes.

## NEON gemm: 4 x 16 (f32) and 4 x 8 (f64) register tiles

`gemm_f32` and `gemm_f64` ran 4 x 4 register tiles on NEON, kept to v0-v7
so that the callee-saved v8-v15 stay untouched. That is four accumulators:
each step of `k` was one B load, four scalar A loads and four `fmla` that
waited on the previous step's, so the kernels were latency-bound. The new
tiles keep sixteen accumulators in v16-v31, which the procedure-call
standard leaves caller-saved: 4 x 16 for f32 and 4 x 8 for f64. Each `ldr q`
of an A row brings four (f32) or two (f64) of its `k` values, which `fmla`
by lane uses in turn, so a step of `k` is four B loads, a quarter or half
of a load per A row and sixteen `fmla`. The 4 x 4 kernels take the columns
the new tiles leave, in multiples of 4.

Each element still adds its products in `k` order, so the results are bit
for bit those of the 4 x 4 kernels: a hash of C over 1,008 shapes (m up
to 13, n up to 47, k up to 70), two alpha/beta pairs and `Auto`, `NEON` and
`Scalar` was the same before and after.

Run 48202641393 (`scratch/arm-gemm-ab`, never lands): ten Neoverse N2 jobs
and two V3, five alternating rounds each. `Auto`'s time after over before:

| Shape (m x n x k) | f32, N2 | f32, V3 | f64, N2 | f64, V3 |
| --- | ---: | ---: | ---: | ---: |
| 16 x 16 x 16 | 0.66-0.75 | 0.69-0.70 | 0.55-0.56 | 0.53-0.54 |
| 64 x 64 x 64 | 0.71-0.73 | 0.67-0.68 | 0.50 | 0.51 |
| 128 x 128 x 128 | 0.59-0.63 | 0.67-0.68 | 0.51-0.52 | 0.51 |
| 256 x 256 x 256 | 0.48-0.53 | 0.66-0.67 | 0.52-0.53 | 0.51 |
| 512 x 512 x 512 | 0.36-0.39 | 0.61 | 0.54-0.55 | 0.51 |
| 1,024 x 1,024 x 1,024 | 0.37-0.39 | 0.53-0.54 | 0.49-0.55 | 0.51-0.52 |
| 4 x 1,024 x 1,024 | 0.59-0.70 | 0.53-0.60 | 0.57-0.71 | 0.56-0.64 |
| 4 x 4,096 x 256 | 0.65-0.92 | 0.51-0.54 | 0.54-0.76 | 0.59-0.62 |
| 64 x 30 x 64 | 0.89-0.92 | 0.88 | 0.62-0.63 | 0.62 |
| 64 x 20 x 64 | 0.78-0.80 | 0.73-0.74 | 0.60-0.61 | 0.61 |
| 5 x 64 x 64 | 0.79-0.84 | 0.77-0.79 | 0.65-0.66 | 0.64 |
| 7 x 17 x 9 | 0.93-0.98 | 0.82-0.93 | 0.83-0.86 | 0.78-0.79 |

- **f32 now runs at 45-52 GFLOP/s on N2 at every square size from 32**,
  where it ran 37-38 at 64 and fell to 17-19 at 512 and 1,024. V3 reaches
  48-50, and f64 runs at 20-26 on both (11-13 before).
- **On the Apple M5 Pro**, in three local rounds at load average 20-22, f32
  took 0.32-0.64 of its previous time at every square size from 16 to
  1,024, at up to 123 GFLOP/s, and f64 0.43-0.74. The narrow f64 shapes,
  memory-bound and dominated by the machine's load, ranged 0.71-1.60 at
  4 x 1,024 x 1,024 over eight rounds and 0.45-1.20 at 4 x 4,096 x 256
  over five; N2 and V3 took 0.54-0.76 at both.
- **Shapes with columns left to scalar code gain least** (f32 64 x 30 x 64:
  0.88-0.92). There the two scalar columns cost more than the 28 tiled
  ones; the next section's change runs them four rows at a time.
- **`ld1r` broadcasts of A with vector `fmla`, instead of `fmla` by lane,
  were measured and rejected** (run 48209928612). They took 1.15-1.49 of
  the by-lane kernel's time on N2, 1.00-1.07 on V3 and 1.07-1.94 on the M5
  Pro. V3 stops near 49 GFLOP/s either way, so `fmla` by lane is not what
  limits it.

## gemm's columns left to scalar code: four rows at a time

After its register tiles and one-row kernels, gemm leaves the last columns
of each 4-row group to scalar code: up to 3 on NEON and up to `w - 1` on
x86, where `w` is the one-row kernel's width (15 columns with AVX-512 f32).
That code ran one row at a time, one element's sum of `k` products, each
add waiting on the one before. It now runs the group's four rows together,
four sums in flight per column, and explicit `Scalar` runs its four-row
groups the same way. Each sum still adds its products in `k` order, so the
results are bit for bit the same (the hash of the previous section was
unchanged).

Run 48203510171 (`scratch/gemm-tail-ab`, never lands): six ARM jobs (four
Neoverse N2, two V3) and six x86 (two Zen 3, three Zen 4, one Zen 5), five
alternating rounds each. The shapes leave columns to scalar code (64 x 17,
64 x 20 and 64 x 30 with k = 64, 33 x 33 x 33, 128 x 127 x 128 and 256 x
255 x 256), except the 64 x 64 x 64 control. Medians of each job's rounds,
time after over before:

| CPU (`Auto`'s set) | `Auto` f32 | `Auto` f64 | `Scalar` | `Auto` at 64 x 64 x 64 |
| --- | ---: | ---: | ---: | ---: |
| N2 (NEON) | 0.79-1.00 | 0.86-1.01 | 0.61-0.66 | 0.99-1.00 |
| V3 (NEON) | 0.84-1.00 | 0.89-1.00 | 0.68-0.77 | 1.00 |
| Zen 3 (AVX2) | 0.47-0.77 | 0.69-1.02 | 0.32-0.38 | 0.99-1.02 |
| Zen 4 (AVX-512) | 0.47-0.79 | 0.52-0.90 | 0.33-0.39 | 0.99-1.00 |
| Zen 5 (AVX-512) | 0.49-0.77 | 0.54-0.86 | 0.45-0.55 | 0.99 |

- **x86 gains most** because its one-row kernels are wider and leave more
  columns to scalar code.
- **The cells at 1.00 leave no scalar columns for that type**: f64 64 x 20
  is two 8-wide tiles and one 4-wide pass on NEON and AVX2.
- **Explicit `SSE2` and `SSE41`** measured 0.79-1.01 (job medians), with
  their own 64 x 64 x 64 controls at 0.97-1.07.

## NEON gemm: one-row kernels for small m

gemm runs the rows past its last group of four, and every row when m < 4,
one row at a time. NEON's one-row kernels were 1 x 4 (f32) and 1 x 2
(f64), with one accumulator, so every step of `k` waited on the last. At
m = 1, which computes x B for a row vector x (a batch-1 layer whose weights
are stored k x n, for example), the whole call ran that way. New 1 x 32 f32
and 1 x 16 f64 kernels hold eight accumulators and read four (f32) or two
(f64) `k` values per load of the A row. A 1 x 16 f32 kernel, with four,
takes 16 to 31 columns left, and the old kernels what remains. The results
are bit for bit the same (the hash above was unchanged).

Run 48210544511 (`scratch/arm-gemm-rows`, never lands): eight Neoverse N2
jobs and four V3, five alternating rounds each. `Auto`'s time after over
before:

| Shape (m x n x k) | f32, N2 | f32, V3 | f64, N2 | f64, V3 |
| --- | ---: | ---: | ---: | ---: |
| 1 x 64 x 64 | 0.33-0.34 | 0.47-0.49 | 0.32-0.33 | 0.47-0.48 |
| 1 x 1,024 x 1,024 | 0.50-0.61 | 0.26-0.29 | 0.46-0.57 | 0.27-0.29 |
| 1 x 4,096 x 512 | 0.52-0.63 | 0.27-0.29 | 0.46-0.62 | 0.27-0.33 |
| 2 x 512 x 512 | 0.31-0.40 | 0.33-0.34 | 0.38-0.45 | 0.22-0.25 |
| 3 x 128 x 128 | 0.34-0.35 | 0.46-0.48 | 0.43-0.44 | 0.45 |
| 1 x 17 x 9 | 0.62-0.71 | 0.51-0.67 | 0.66-0.69 | 0.59-0.75 |
| 1 x 31 x 64 | 0.75-0.78 | 0.78-0.81 | 0.68-0.70 | 0.74-0.75 |
| 5 x 64 x 64 | 0.68 | 0.78-0.79 | 0.68-0.69 | 0.77-0.78 |
| 5 x 24 x 64 | 0.79-0.81 | 0.86-0.88 | 0.79-0.80 | 0.84-0.85 |
| 65 x 64 x 64 | 0.95-0.97 | 0.97-0.98 | 0.96-0.97 | 0.97-0.98 |

- **f32 at 1 x 1,024 x 1,024 runs at 23-25 GFLOP/s on V3**, from 6.5, and
  at 9-11 on N2, from 5.5.
- **Shapes without such rows are unchanged**: 64 x 64 x 64 measured
  0.99-1.01, and 4 x 1,024 x 1,024, memory-bound, 0.83-1.19.
- **The first version had no 1 x 16 f32 kernel**, so a row with 16 to 31
  columns still ran the 1 x 4 kernel, after one more check: f32 1 x 17 x 9
  took 0.94-1.09 of its previous time on N2 and 1.02-1.07 on V3 (run
  48210233912). With it, 0.51-0.71.
- **On the Apple M5 Pro**, in three local rounds at load average 13, f32
  took 0.21-0.38 of its previous time at m from 1 to 3 (20-78 GFLOP/s,
  from 5-21) and f64 0.21-0.65.

## gemm: B tiles packed when B's rows are 4 KiB apart

gemm's register tiles read B in place, `kc` = 64 rows of a tile at B's row
stride. When that stride is a multiple of 4 KiB (n = 1,024 for f32, 512
for f64), a tile's 64 rows map to the same few L1 sets and evict each
other: Zen 5 ran f32 at 205-244 GFLOP/s up to 256 x 256 x 256 and at
112-120 at 1,024. gemm now packs the panel's full tiles (`kc` x `nr` each)
into a 32 KiB buffer on the stack, once per panel, and the tile kernels read
the copy; the edge paths still read B in place. It packs only at those
strides and when m >= 64 (`GEMM_PACK_MIN_M`), so that enough row groups
reuse the copy. The results are bit for bit the same.

Run 48212799094 (`scratch/gemm-pack`, never lands), 5 N2, 1 V3, 1 Zen 3,
3 Zen 4 and 2 Zen 5 jobs, five alternating rounds each. `Auto`'s time after
over before, at the shapes that pack:

| Shape (m x n x k) | Zen 3 | Zen 4 | Zen 5 | N2 | V3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| f32 1,024 x 1,024 x 1,024 | 0.60-0.61 | 0.72-0.79 | 0.53-0.56 | 0.91-0.96 | 1.00-1.01 |
| f32 64 x 1,024 x 1,024 | 0.62-0.65 | 0.79-0.84 | 0.58-0.62 | 0.94-0.99 | 1.03 |
| f64 512 x 512 x 512 | 0.61-0.63 | 0.77-0.82 | 0.45-0.56 | 0.92-0.95 | 1.00 |
| f64 1,024 x 1,024 x 1,024 | 0.63-0.65 | 0.73-0.82 | 0.53-0.57 | 0.89-0.95 | 1.00 |
| f64 64 x 1,024 x 1,024 | 0.65-0.66 | 0.74-0.88 | 0.58-0.65 | 0.94-1.02 | 1.03 |

- **Zen 5 runs f32 at 1,024 at about 210-220 GFLOP/s**, near its rate at
  256.
- **On the Apple M5 Pro** (three local rounds at load average about 10) f32
  at 1,024 took 0.92-0.98 and f64 0.86-0.92.
- **Packing at other strides or smaller m was measured and rejected**:
  - at a 1 KiB stride: Zen 4 took 1.02-1.10 of its previous time, and N2
    and V3 1.00-1.02;
  - at 2, 3 and 6 KiB: Zen 4 took 1.00-1.20, while Zen 3 and Zen 5 gained;
  - at every stride from m = 64 (run 48212303617): 1.03-1.46 at 64 x 64 x
    64 across the CPUs;
  - from m = 16: a Xeon 6975P-C took medians of 1.14 and 1.27 at 16 and 32
    rows;
  - from m = 8, on the M5 Pro: 1.68-1.90 at 8 x 1,024 x 1,024.
- **Two ways to keep B in cache without copying it were measured and
  rejected** (run 48211268003): running a column of tiles at a time, so each
  B tile stays in L1 across the row groups, took 1.05-1.20 of the previous
  time at 512 and 1,024 on N2 and x86; halving the B panel (`nc` 64 for f32,
  32 for f64) was neutral.

## AVX-512 gemm: the columns left run as masked blocks

The AVX-512 tiles are 4 x 32 (f32) and 4 x 16 (f64). The columns they leave
ran as each row's 1 x 16 or 1 x 8 kernel and then scalar code, up to 15
columns (f32) or 7 (f64) per row: at 128 x 127 x 128 Zen 5 ran f32 at 64-67
GFLOP/s, against 236-239 at 128 x 128 x 128. New `_mask` kernels (4 x 16 and
1 x 16 f32, 4 x 8 and 1 x 8 f64) take a column mask (`params[8]`, loaded by
`kmovw`) and load and store only the block's own columns: AVX-512 suppresses
faults on masked-off lanes, so they read nothing past the matrix. A row
group's columns left now run 16 (or 8) at a time, the last block masked, and
a row's last partial block too. One column stays with the scalar code: its
sum waits on an add per step of `k`, the masked kernel's on a longer FMA,
and f32 33 x 33 x 33 took 1.03-1.17 of its previous time on Zen 4 and Zen 5
when the masked kernel took it. Full one-row blocks keep the unmasked
kernels, since masked loads in every block cost Zen 5 1.10-1.19 at 1 x 1,000
x 256 (f64). The edge columns now use FMA, as the tiles do, so their last
bits can differ from before.

Runs 48213878524 and 48214649670 (`scratch/gemm-avx512-edges`, never
lands), five alternating rounds each; the Zen 5 column is from the first
run, at shapes whose code is the same in both. `Auto`'s time after over
before:

| Shape (m x n x k) | Zen 4 | Zen 5 | Xeon 6975P-C | Xeon 8573C |
| --- | ---: | ---: | ---: | ---: |
| f32 128 x 127 x 128 | 0.43-0.45 | 0.32-0.34 | 0.24-0.37 | 0.32-0.33 |
| f32 256 x 255 x 256 | 0.45-0.69 | 0.51-0.53 | 0.39-0.57 | 0.49-0.56 |
| f32 200 x 300 x 400 | 0.71-0.74 | 0.62-0.63 | 0.63-0.65 | 0.59-1.04 |
| f32 64 x 30 x 64 | 0.21-0.23 | 0.15-0.16 | 0.16-0.17 | 0.15-0.23 |
| f32 3 x 47 x 64 | 0.29-0.34 | - | 0.29-0.30 | 0.32-0.34 |
| f64 128 x 127 x 128 | 0.76-0.77 | 0.64-0.66 | 0.68-0.72 | 0.69-0.71 |
| f64 64 x 30 x 64 | 0.52-0.54 | 0.34-0.37 | 0.39-0.43 | 0.39-0.41 |

- **Zen 5 runs f32 128 x 127 x 128 at 195-202 GFLOP/s**, from 64-67.
- **Shapes without such columns are unchanged**: 128 x 128 x 128 measured
  0.92-1.13, 33 x 33 x 33 0.96-1.17, and Zen 3, which has no AVX-512,
  0.88-1.03 at each job's median.
- **The linalg spec passed natively in debug and release**: on Zen 4, a
  Xeon 6975P-C and a Xeon 8573C with this code, and on Zen 5 and a Xeon
  6973P-C with the first version, which used the same `_mask` kernels.
  Its guard-page cases include a 6 x 46 x 9 gemm, whose rows end in a
  masked block, against a protected page.

## AVX2 gemm: the columns left run as masked blocks too

The AVX2 tiles are 4 x 16 (f32) and 4 x 8 (f64), and their one-row kernels
8 and 4 wide, so up to 7 (f32) or 3 (f64) columns per row ran as scalar
code. With FMA, new `_mask` kernels (4 x 8 and 1 x 8 f32, 4 x 4 and 1 x 4
f64) take them as the AVX-512 ones do. AVX2 has no mask registers:
`vmaskmovps`/`vmaskmovpd` take a vector whose sign bits pick the lanes,
loaded from a table (`GEMM_AVX2_MASK`, `params[8]` points into it), and
they suppress faults on the other lanes too. The rules match AVX-512's: a
row group's columns left run 8 (or 4) at a time with the last block masked,
a row's last partial block runs masked after its full unmasked blocks, and
a single column stays scalar. Plain AVX2 without FMA keeps the scalar code.

Run 48215618523 (`scratch/gemm-avx2-edges`, never lands), five alternating
rounds: `Auto` on Zen 3 and explicit `AVX2` on the AVX-512 machines. Time
after over before:

| Shape (m x n x k) | Zen 3 | Zen 4 | Zen 5 | Xeon 6975P-C |
| --- | ---: | ---: | ---: | ---: |
| f32 128 x 127 x 128 | 0.59-0.63 | 0.63-0.64 | 0.62-0.69 | 0.61-0.64 |
| f32 256 x 255 x 256 | 0.74-0.79 | 0.76-0.79 | 0.76-0.82 | 0.74-0.77 |
| f32 64 x 30 x 64 | 0.35-0.37 | 0.39-0.40 | 0.39-0.46 | 0.35-0.38 |
| f32 3 x 47 x 64 | 0.62-0.65 | 0.63-0.64 | 0.67-0.75 | 0.60-0.69 |
| f64 128 x 127 x 128 | 0.83-0.87 | 0.82-0.87 | 0.85-1.05 | 0.85-0.87 |
| f64 64 x 20 x 64 | 0.58-0.60 | 0.62-0.65 | 0.49-0.72 | 0.66-0.68 |

- **Zen 3 runs f32 128 x 127 x 128 at 73-75 GFLOP/s**, from 44-47.
- **The masked stores did not cost the AMD cores**: Zen 3, 4 and 5 gained
  as much as the Xeon.
- **`Auto` on the AMD AVX-512 machines ran slower on shapes this change
  does not reach**: medians of 1.06-1.10 for f32 1 x 1000 x 256 and
  1.04-1.09 for f64 3 x 47 x 64 on Zen 4 and all three Zen 5 jobs, against
  0.98-0.99 on the Xeon. Those shapes run only the AVX-512 one-row kernels,
  which did not change; the row tail gained a branch they skip. The cause
  was not found. Those kernels keep a single FMA chain, so each k step
  waits out the FMA latency.
- **The linalg spec passed natively in debug and release** on all six
  runners, and under Rosetta, whose top tier is AVX2 with FMA; there a lane
  mask one column too wide fails two examples and writes into the guard
  page.

## x86 gemm: one-row kernels with 8, 4 or 2 accumulators

The rows past the last group of four, and every row when m is below four,
ran one vector of columns per call: AVX-512 1 x 16 (f32) and 1 x 8 (f64),
AVX2 1 x 8 and 1 x 4. One accumulator waits out the FMA latency at every
step of k. New kernels keep 8, 4 or 2 vectors, one accumulator each:
AVX-512 1 x 128, 1 x 64 and 1 x 32 f32 and 1 x 64, 1 x 32 and 1 x 16 f64,
and AVX2 with FMA half those widths. A row runs the widest that fits, then
the one-vector and masked kernels. Each column still adds its products in
k order, so the results are the same bits.

Run 48217217098 and its rerun (`scratch/gemm-x86-rows`, never lands), 12
jobs with five alternating rounds each: seven Zen 4, two Xeon 6975P-C and
one each of Zen 3, Zen 5 and Ice Lake (Xeon 8370C). `Auto`'s time after
over before:

| Shape (m x n x k) | Zen 3 | Zen 4 | Zen 5 | Ice Lake | Xeon 6975P-C |
| --- | ---: | ---: | ---: | ---: | ---: |
| f32 1 x 64 x 64 | 0.29-0.32 | 0.42-0.56 | 0.44-0.49 | 0.53-0.61 | 0.33-0.47 |
| f32 1 x 1024 x 1024 | 0.22-0.23 | 0.33-0.37 | 0.44-0.48 | 0.85-0.87 | 0.68-0.80 |
| f32 2 x 512 x 512 | 0.32-0.33 | 0.39-0.42 | 0.55-0.57 | 0.57-1.00 | 0.45-0.53 |
| f32 3 x 128 x 128 | 0.30-0.33 | 0.52-0.58 | 0.37-0.39 | 0.50-0.54 | 0.37-0.40 |
| f32 7 x 200 x 64 | 0.47-0.50 | 0.56-0.77 | 0.56-0.58 | 0.67-0.76 | 0.57-0.67 |
| f64 1 x 64 x 64 | 0.24-0.26 | 0.38-0.59 | 0.30-0.31 | 0.49-0.52 | 0.34-0.35 |
| f64 2 x 512 x 512 | 0.20-0.21 | 0.28-0.29 | 0.44-0.51 | 0.94-0.98 | 0.61-0.78 |
| f64 3 x 47 x 64 | 0.46-0.48 | 0.69-0.97 | 0.65-0.68 | 0.84-0.96 | 0.64-0.74 |

- **Zen 5 runs f32 3 x 128 x 128 at 146-151 GFLOP/s**, from 56-57, and Zen
  3 f32 1 x 1024 x 1024 at 23-24, from 5.
- **Explicit `AVX2` on the AVX-512 machines took 0.18-0.36** at f32 1 x 64
  x 64, 3 x 128 x 128 and 2 x 512 x 512 on Zen 4 and Zen 5.
- **Same bits:** a hash of C over 1,920 calls (m 1-7, n 1-200, k 1-70,
  f32 and f64, two alpha/beta pairs) matched the old code under `Auto`,
  `AVX512`, `AVX2`, `SSE2` and `Scalar` on all 12 jobs. The linalg spec
  passed in debug and release on every job.
- **Shapes without such rows hold:** 128 x 128 x 128 has job medians of
  0.98-1.02.
- **Eight accumulators or four:** both runs also timed 4 and 2. In job
  medians at f32 1 x 1024 x 1024, the AMD cores do better with eight: Zen
  3 0.23 against 0.35, Zen 4 0.34-0.36 against 0.46-0.47. The Intel cores'
  AVX-512 does better with four where B's rows are 4 KiB apart: the Xeon
  6975P-C 0.69 and 0.78 against 0.63 and 0.64, Ice Lake 0.86 against 0.81.
  AVX2's eight 32-byte accumulators read as much of each row as AVX-512's
  four and ran as fast on the Xeon.
- **Ice Lake gained nothing at 1 x 1000 x 256** (f32 0.90-1.04, f64
  0.94-1.05): it runs f64 there at 7-8 GFLOP/s either way.

## SME gemm on the M5 Pro: `fmopa` panels in NEON's tier

`gemm_f32` and `gemm_f64` run SME `fmopa` panels where the CPU has
FEAT_SME (and FEAT_SME_F64F64 for f64). For positive m, n and k,
`Auto` selects SME by shape. Explicit `NEON` and supported `SVE` skip
the shape check. One call computes a panel of one streaming
vector of rows (16 for f32 at the M5 Pro's 512 bits; two vectors, 16 rows,
for f64) across all columns, for a block of k: it transposes the panel's A
through ZA tile 0, then accumulates each block of four vectors of columns
in ZA's tiles (four 16 x 16 for f32, eight 8 x 8 for f64) and applies alpha
and beta row by row. The spike's kernel needed m a multiple of 16 and n of
64; these are predicated at every edge, vector-length agnostic, and block
k by 512 (f32) or 256 (f64). With NEON's blocks of 64 instead, a probe
matched the NEON tiles bit for bit, so `fmopa` rounds once per product;
the coarser blocks ran up to 1.6x as fast at 256 and above.

Measured on the Apple M5 Pro with official Crystal 1.22.2 (LLVM 15): one
benchmark binary run as two processes, with `SIMD_DISABLE_FEATURES=sme`
(NEON's kernels) and without, alternating for five rounds, at the user-
interactive QoS. Other work shared the machine (load average 13-27), so
single shapes vary: on 335 shapes where both sides ran NEON's kernels, the
ratios spread 0.69-1.34 around a median of 0.98. Explicit `NEON`, time
with SME over time without:

| Shape | f32 | f64 |
| --- | ---: | ---: |
| 16 x 16 x 16 | 1.78-2.22 | 1.19-1.46 |
| 24 x 24 x 24 | 0.67-0.91 | 0.79-1.00 |
| 32 x 32 x 32 | 0.37-0.92 | 0.44-0.57 |
| 64 x 64 x 64 | 0.23-0.40 | 0.35-0.72 |
| 128 x 128 x 128 | 0.13-0.20 | 0.19-0.37 |
| 256 x 256 x 256 | 0.15-0.17 | 0.11-0.37 |
| 512 x 512 x 512 | 0.13-0.26 | 0.12-0.46 |
| 1024 x 1024 x 1024 | 0.13-0.20 | 0.27-0.33 |

- **f32 runs at 228-470 GFLOP/s from 128**, against 53-85 for NEON; f64 at
  84-259, against 16-42, as an 8 x 8 `fmopa` does a quarter of a 16 x 16's
  work.
- **`Auto`'s rule comes from a grid** of m 1-32, n 16-1,024 and k 8-256 and
  60 random shapes up to 300 (`gemm_sme_auto_f32?` and
  `gemm_sme_auto_f64?` in `src/SIMD/algebra/linear.cr`). On the 194 f32 and 150
  f64 shapes it takes, SME took a median of 0.24 and 0.25 of the time,
  and at most 0.87 and 0.88.
- **Where it loses:** below 24 cubed, and on narrow or thin shapes where a
  panel's rows or columns are mostly padding. For f64, NEON's 4 x 8 tiles
  beat it at 4 rows (1.14-3.57); with 2 or 3 rows SME beats NEON's one-row
  kernels from n x k of about 16,384 and 4,096.
- **The fixed cost:** at 16 x 16 x 16, one panel, SME took 216-256 ns
  against 112-126 ns for NEON. `smstart`, `smstop` and the transpose are
  why small shapes stay on NEON.

## SME2 gemv spike on the M5 Pro (TRIAGE P2-B2, `gemv_u8_i8_i32`)

This spike predates the [library's SME2 kernels](#sme2-gemv-in-the-library-gemv_u8_i8_i32-toolsbenchmark-gemv-sme2cr).
Run the probe with `SIMD_DISABLE_FEATURES=sme2` to keep the NEON baseline
on shapes where `Auto` now selects SME2.

The standalone `tools/probes/SME/GEMV-uint8-int8-spike.cr` timed three
streaming kernels for `SIMD::Quantization.gemv_u8_i8_i32`
against the library's NEON kernel (`Auto`, I8MM `usdot` on the M5 Pro), each
checked against the library's result first, at u8 255 and i8 -128 included.
SME2 needs LLVM 16 or later to assemble, so it was built with Homebrew's
Crystal 1.22.1 (LLVM 23.1.4); on the official LLVM 15 build it stops at
compile time and says so.

gemv reads each byte of A once, so it is bounded by how fast A loads. NEON's
kernel already loads A as fast as `SIMD.count_byte` scans it (a separate run
of both over the same buffers, k = 1,024): 141 GB/s against 129 GB/s at
16-64 KiB, 0.85-0.97 of the scan's rate from 256 KiB to 64 MiB. Streaming `ld1b`, which the SME unit issues, read 450-541 GB/s up to
8 MiB and 155-272 GB/s at 16-64 MiB (the `read` column). The kernels:

- `ssve`: streaming SVE `sdot`, four rows at a time, each UInt8 biased by
  `^ 0x80`. Streaming vector arithmetic and moving the four row sums out of
  the SME unit made it 0.07-0.58 of NEON.
- `za64`: SME2 `usdot za.s[w, i, vgx4]`, four rows against one 64-byte chunk
  of x per instruction, 64 rows a pass. Row 16t + s accumulates in slice s
  of 32-bit tile t, so the sum of tile t's 16 vertical slices is 16
  consecutive outputs, stored at once.
- `za16x4`: SME2 four-vector loads (256 contiguous bytes of a row) and
  `usdot` with four vectors of x, 16 rows a pass.

A first `za` kernel that spilled the accumulators and summed them on the
core spent about 9 ns a row on the sums, which is why both keep the
reduction in ZA. Three runs, load average 4-6; each cell is NEON's time
over the kernel's (above 1 is faster than NEON), best of five samples:

| m | k | A, KiB | NEON, GB/s | `read`, GB/s | `ssve` | `za64` | `za16x4` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 1,024 | 16 | 140-143 | 450-454 | 0.17 | - | 0.67-0.77 |
| 64 | 1,024 | 64 | 144-145 | 513-515 | 0.17 | 0.82-0.83 | 1.11-1.12 |
| 256 | 256 | 64 | 124-127 | 514-515 | 0.07 | 1.12-1.23 | 0.28-0.42 |
| 1,024 | 256 | 256 | 107-108 | 529-535 | 0.08 | 1.58-1.60 | 0.57-0.60 |
| 256 | 1,024 | 256 | 114-117 | 534-535 | 0.21-0.22 | 1.06-1.13 | 1.05-1.56 |
| 1,024 | 1,024 | 1,024 | 113-115 | 539-540 | 0.22 | 1.15-1.21 | 1.63-1.65 |
| 4,096 | 1,024 | 4,096 | 94-95 | 489-500 | 0.26-0.30 | 1.43-1.46 | 1.97-2.01 |
| 16,384 | 512 | 8,192 | 94-96 | 498-501 | 0.14-0.16 | 1.29-1.36 | 1.18-1.23 |
| 1,024 | 2,048 | 2,048 | 98-99 | 534-541 | 0.37 | 1.34-1.40 | 2.66-2.69 |
| 256 | 4,096 | 1,024 | 110-111 | 534-539 | 0.42-0.43 | 1.24-1.27 | 3.21-3.24 |
| 16,384 | 1,024 | 16,384 | 81-84 | 210-234 | 0.28-0.29 | 1.25-1.30 | 1.56-1.68 |
| 4,096 | 4,096 | 16,384 | 81-84 | 220-272 | 0.54-0.58 | 1.16-1.26 | 1.79-2.43 |
| 65,536 | 1,024 | 65,536 | 78-79 | 155-161 | 0.20-0.24 | 0.93-0.96 | 1.57-1.67 |

So SME2 pays from about 64 KiB of A: `za16x4` from k = 1,024 (1.6-3.2x from
256 rows, with one sample of 1.05 at 256 x 1,024; 1.1x at 64), `za64` below
it (1.1-1.6x at k = 256 and 512). Under 64 rows NEON stays ahead: the
16 x 1,024 call took 150-175 ns against NEON's 115-117, where streaming
loads read its 16 KiB in about 36 ns, so most of it is entering and leaving
streaming mode. The spike's kernels assume a 64-byte streaming vector length
and need m and k multiples of 16 or 64 and 256 or 64; `docs/TRIAGE.md`
P2-B2 lists what a library kernel needs beyond that.

## SME2 gemv in the library (`gemv_u8_i8_i32`, `tools/benchmark-GEMV-SME2.cr`)

`src/SIMD/backends/ARM/SME/quantization.cr` has two vector-length-agnostic SME2
kernels for `SIMD::Quantization.gemv_u8_i8_i32` based on the spike above.
At the M5 Pro's 512-bit streaming vector length, `rows` (`gemv_four_rows`,
the spike's `za64`) handles 64 rows per pass and uses one vector from
each of four rows per `usdot`. The `vectors` kernel (`gemv_four_vectors`,
the spike's `za16x4`) handles 16 rows per pass and uses four vectors of
one row per `usdot`. Both handle any positive k with a predicated last
step and leave the rows past their last whole pass to the NEON kernels.

At the end of each pass the kernels sum ZA's vertical slices. The spike
moved them one `mova` at a time into one accumulator. The library moves
four slices per `mova` into two accumulators. In one process (Homebrew
Crystal 1.22.1, LLVM 23.1.4, `--release`, three runs, load average about
12), `vectors` took 0.66-0.72 of `za16x4`'s time at k = 1,024 (1,024 and
4,096 rows), 0.81-0.90 at 1,024 x 2,048 and 256 x 4,096, and 0.55-0.69 at
k = 256 and at 16,384 x 512. `rows` took 0.78-0.83 of `za64`'s time at
k = 256 and 0.91-1.02 at the other shapes. The k loop does not explain the
difference: `za16x4` given the library's `whilelt` k loop ran at its own
speed. The library kernel with one `mova` per slice and pairwise adds into
the moved registers was slower than `za16x4`.

The table records three earlier M5 Pro runs at a load average of 11–14.
In those runs the masked NEON child omitted the parent's endpoint
overrides for the matrix and vector and did not check its result against
Scalar. The current benchmark uses the same inputs in both processes and
checks each result before timing. The figures below predate that fix.

`neon` is the time in ns per call for `SIMD::Backend::NEON` with SME2
masked, which selects I8MM here. The other columns divide NEON's time by
the kernel's time, best of five samples. Values above 1 mean the kernel
was faster.

- `rows` and `vectors` call the kernels directly, on the rows their whole
  passes cover, with `neon` scaled to those rows.
- `auto` is the library under `Auto`: SME2's passes plus NEON's rows after
  them where the rule below takes SME2, NEON alone elsewhere.

| m | k | A, KiB | neon, ns | `rows` | `vectors` | `auto` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 32 | 0 | 13-13 | - | 0.07-0.09 | 0.93-1.03 |
| 16 | 64 | 1 | 14-15 | - | 0.10-0.17 | 0.98-1.00 |
| 16 | 128 | 2 | 19-19 | - | 0.15-0.19 | 1.00-1.01 |
| 16 | 256 | 4 | 37-39 | - | 0.13-0.33 | 1.01-1.05 |
| 16 | 512 | 8 | 67-70 | - | 1.38-1.44 | 1.02-1.08 |
| 16 | 1,024 | 16 | 115-119 | - | 0.73-1.86 | 1.11-1.82 |
| 16 | 2,048 | 32 | 234-242 | - | 1.89-2.24 | 2.10-2.30 |
| 16 | 4,096 | 64 | 454-466 | - | 2.48-2.61 | 2.56-2.65 |
| 32 | 32 | 1 | 20-21 | - | 0.03-0.12 | 0.96-1.00 |
| 32 | 64 | 2 | 24-24 | - | 0.05-0.19 | 0.94-1.01 |
| 32 | 128 | 4 | 35-36 | - | 0.10-0.25 | 0.99-1.02 |
| 32 | 256 | 8 | 71-73 | - | 0.37-0.70 | 0.70-1.06 |
| 32 | 512 | 16 | 133-144 | - | 0.34-1.34 | 0.75-1.01 |
| 32 | 1,024 | 32 | 238-241 | - | 1.67-2.00 | 1.37-1.98 |
| 32 | 2,048 | 64 | 457-465 | - | 1.60-2.32 | 1.41-2.17 |
| 32 | 4,096 | 128 | 974-990 | - | 2.78-2.87 | 2.86-2.99 |
| 64 | 32 | 2 | 35-36 | 0.17-0.36 | 0.04-0.10 | 0.97-1.00 |
| 64 | 64 | 4 | 42-43 | 0.30-0.99 | 0.06-0.17 | 0.98-1.00 |
| 64 | 128 | 8 | 67-68 | 0.78-1.31 | 0.11-0.42 | 0.99-1.01 |
| 64 | 256 | 16 | 145-148 | 1.75-1.89 | 0.25-0.97 | 1.75-1.88 |
| 64 | 512 | 32 | 269-280 | 0.93-1.02 | 0.33-1.43 | 0.56-1.06 |
| 64 | 1,024 | 64 | 462-475 | 0.92-0.95 | 1.84-1.86 | 1.21-1.89 |
| 64 | 2,048 | 128 | 968-976 | 0.87-0.92 | 2.22-2.31 | 2.22-2.39 |
| 64 | 4,096 | 256 | 2,360-2,506 | 1.07-1.25 | 3.05-3.46 | 3.27-3.56 |
| 128 | 32 | 4 | 71-72 | 0.63-0.90 | 0.09-0.11 | 0.99-1.02 |
| 128 | 64 | 8 | 85-86 | 0.87-1.23 | 0.11-0.20 | 0.98-1.00 |
| 128 | 128 | 16 | 141-143 | 1.43-1.45 | 0.36-0.47 | 1.42-1.44 |
| 128 | 256 | 32 | 280-289 | 1.77-1.83 | 0.38-0.96 | 1.79-1.90 |
| 128 | 512 | 64 | 530-539 | 0.98-1.04 | 0.62-1.41 | 1.18-1.44 |
| 128 | 1,024 | 128 | 983-1,023 | 0.94-1.00 | 1.53-2.02 | 1.98-2.06 |
| 128 | 2,048 | 256 | 2,384-2,452 | 1.13-1.24 | 2.72-2.89 | 2.42-2.94 |
| 128 | 4,096 | 512 | 4,717-4,884 | 1.14-1.22 | 3.35-3.54 | 3.39-3.50 |
| 256 | 32 | 8 | 130-134 | 0.99-1.02 | 0.15 | 1.00-1.03 |
| 256 | 64 | 16 | 160-163 | 1.16-1.18 | 0.19-0.22 | 1.15-1.20 |
| 256 | 128 | 32 | 274-291 | 1.38-1.49 | 0.36-0.42 | 1.38-1.47 |
| 256 | 256 | 64 | 554-582 | 1.73-1.86 | 0.64-0.69 | 1.78-1.89 |
| 256 | 512 | 128 | 1,155-1,185 | 1.07-1.14 | 1.34-1.51 | 1.42-1.59 |
| 256 | 1,024 | 256 | 2,321-2,377 | 1.13-1.20 | 2.23-2.34 | 2.20-2.37 |
| 256 | 2,048 | 512 | 4,795-4,945 | 1.16-1.19 | 2.69-2.86 | 2.58-2.86 |
| 256 | 4,096 | 1,024 | 9,504-10,018 | 1.14-1.21 | 2.99-3.51 | 3.30-3.51 |
| 1,024 | 32 | 32 | 497-507 | 0.96-0.99 | 0.19 | 1.00-1.02 |
| 1,024 | 64 | 64 | 607-615 | 1.10-1.11 | 0.24-0.25 | 1.09-1.11 |
| 1,024 | 128 | 128 | 1,205-1,352 | 1.53-1.72 | 0.48-0.50 | 1.55-1.73 |
| 1,024 | 256 | 256 | 2,486-2,642 | 2.04-2.10 | 1.07-1.11 | 2.08-2.11 |
| 1,024 | 512 | 512 | 4,914-4,974 | 1.16-1.20 | 1.60-1.64 | 1.58-1.65 |
| 1,024 | 1,024 | 1,024 | 9,206-9,505 | 1.14-1.18 | 2.34-2.36 | 2.27-2.35 |
| 1,024 | 2,048 | 2,048 | 21,533-21,864 | 1.25-1.33 | 3.09-3.31 | 2.98-3.24 |
| 1,024 | 4,096 | 4,096 | 44,112-47,202 | 1.23-1.39 | 3.32-3.88 | 3.22-4.09 |
| 4,096 | 32 | 128 | 1,946-2,014 | 0.92-0.97 | 0.18-0.20 | 0.96-1.03 |
| 4,096 | 64 | 256 | 2,505-2,516 | 1.10-1.16 | 0.22-0.25 | 1.07-1.15 |
| 4,096 | 128 | 512 | 4,813-4,924 | 1.42-1.55 | 0.45-0.50 | 1.50-1.56 |
| 4,096 | 256 | 1,024 | 10,924-11,098 | 2.13-2.24 | 1.05-1.16 | 2.20-2.24 |
| 4,096 | 512 | 2,048 | 20,529-21,462 | 1.20-1.30 | 1.57-1.77 | 1.48-1.78 |
| 4,096 | 1,024 | 4,096 | 47,409-48,840 | 1.43-1.53 | 2.34-2.86 | 2.68-2.74 |
| 4,096 | 2,048 | 8,192 | 96,933-103,601 | 1.28-1.34 | 2.67-2.81 | 2.73 |
| 4,096 | 4,096 | 16,384 | 204,034-239,314 | 1.03-1.16 | 1.62-2.12 | 1.61-2.03 |
| 16,384 | 1,024 | 16,384 | 209,811-269,095 | 0.95-1.50 | 1.36-1.88 | 1.23-1.93 |
| 65,536 | 256 | 16,384 | 196,867-281,205 | 1.38-2.35 | 0.90-1.44 | 1.43-2.35 |
| 48 | 1,024 | 48 | 349-501 | - | 1.83-2.58 | 1.81-2.66 |
| 96 | 512 | 48 | 395-511 | 0.98-1.30 | 1.38-1.76 | 1.34-1.78 |
| 100 | 1,000 | 97 | 710-777 | 1.97-2.20 | 1.51-1.95 | 1.01-1.61 |
| 300 | 300 | 87 | 693-720 | 1.70-1.77 | 0.78-0.82 | 1.36-1.54 |
| 1,000 | 1,500 | 1,464 | 16,048-16,735 | 2.99-3.12 | 2.83-3.14 | 2.79-3.17 |
| 200 | 3,000 | 585 | 5,546-5,607 | 2.87-3.01 | 3.49-3.63 | 2.46-2.56 |

- **Layout:** `rows` ran 1.4-2.4x as fast as NEON at k = 128 from 128 rows
  and at k = 256 from 64 rows. At k = 512, 1,024 and 2,048 it ran 0.9-1.5x,
  but 1.7-3.1x at k = 300, 1,000, 1,500 and 3,000. `vectors` ran 1.3-1.8x at
  k = 512 at 96 rows and from 256, but 0.33-1.43 at 64 rows and 0.62-1.41 at
  128 (see the last point). From k = 1,024 it ran 1.4-3.9x, except one run
  at 16 x 1,024 (0.73). For eligible shapes, `Auto` uses `vectors` from
  k = 512 (`GEMV_SME2_FOUR_VECTORS_K`) and `rows` below. Explicit `NEON`
  and `SVE` also use `vectors` below 512 when m fits a `vectors` pass
  but falls short of a `rows` pass.
- **`Auto` takes SME2** only when a whole pass fits. From k = 1,024,
  `gemv_sme2_auto?` allows any such m (2.1-2.7x at 16 rows from k = 2,048).
  Below that it also needs 64 rows, 64 columns and 16 KiB of A.
  At 64 x 128 (8 KiB) `rows` ran 0.8-1.3x, and
  at 128 x 64 0.9-1.2x.
- **Ranges:** the wide ranges (16 x 1,024, 64 x 512, 128 x 512) came from
  stretches of a run in which every SME2 call was slower, not from the
  inputs. In a separate test that placed A and x at offsets 0, 16, 32, 64
  and 128 from a 256-byte boundary, the same call took 183-197 ns at 64 x 512
  in two runs and up to 698 ns in a third, at offsets that were fast in the
  other runs. NEON's times at 16 x 1,024 and 64 x 512 moved by 4% or less.
  In five earlier runs of the same kernels under a lower load (about 8),
  `vectors` at 64 x 512 ran 0.69, 1.38, 1.43, 1.45 and 1.47, and at
  16 x 1,024 1.62-1.87. `Auto` keeps SME2 at 64 x 512, which ran 0.56, 0.56
  and 1.06 in these three runs.

## SME2 dot products (`dot_u8_i8`, `dot_i8_i8`, `tools/benchmark-dot-SME2.cr`)

`SIMD::ARM::SME::Quantization.dot_u8_i8` and `dot_i8_i8` load four vectors of each
input a step and accumulate `usdot` or `sdot` into one ZA vector group,
rotating over eight groups. Past the last whole round of eight steps they
run one predicated step at a time, then sum the groups and reduce once.

A scratch spike, one run on the M5 Pro, compared group counts against NEON.
From 16 KiB to 4 MiB, one group ran 1.6-4.2x as fast as NEON and two to
eight groups 2.0-7.3x. Eight was fastest at 4 MiB: 4.19x, against
2.73-3.69x with fewer groups.

The library's kernels, measured on the M5 Pro in three runs at a load
average of about 6 (Homebrew Crystal 1.22.1, LLVM 23.1.4, `--release`).
`neon` is the library with `SIMD::Backend::NEON` while SME2 is masked: I8MM's
`usdot` for `dot_u8_i8` and DotProd's `sdot` for `dot_i8_i8`, in ns per call.
`SME2` is NEON's time over the SME2 kernel's, best of five samples, so above
1 is faster:

| n | KiB | `dot_u8_i8` neon, ns | SME2 | `dot_i8_i8` neon, ns | SME2 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1,024 | 1 | 13 | 0.20-0.21 | 13 | 0.21 |
| 2,048 | 2 | 25 | 0.41 | 24-25 | 0.41-0.42 |
| 3,072 | 3 | 39-40 | 0.58-0.59 | 40 | 0.57-0.60 |
| 4,096 | 4 | 50 | 0.76-0.86 | 50 | 0.76-0.82 |
| 6,144 | 6 | 71-73 | 1.01-1.04 | 70-71 | 0.99-1.01 |
| 8,192 | 8 | 90-92 | 1.20-1.27 | 92-93 | 1.23-1.27 |
| 12,288 | 12 | 134 | 1.61-1.66 | 132-133 | 1.57-1.63 |
| 16,384 | 16 | 178-179 | 1.89-1.98 | 178-179 | 1.88-1.99 |
| 24,576 | 24 | 265-267 | 2.38-2.50 | 266 | 2.35-2.48 |
| 32,768 | 32 | 351-353 | 2.68-2.86 | 351-354 | 2.73-2.83 |
| 65,536 | 64 | 709-721 | 3.67-3.75 | 710-713 | 3.63-3.75 |
| 262,144 | 256 | 3,758-3,795 | 6.24-6.45 | 3,771-3,788 | 6.19-6.46 |
| 1,048,576 | 1,024 | 16,664-16,863 | 7.13-7.49 | 16,578-16,818 | 6.98-7.42 |
| 4,194,304 | 4,096 | 74,630-79,176 | 3.21-5.36 | 75,151-78,008 | 3.51-5.65 |
| 16,777,216 | 16,384 | 300,043-328,803 | 1.36-1.53 | 303,330-328,299 | 1.30-1.44 |
| 67,108,864 | 65,536 | 1,239,308-1,338,067 | 1.32-1.49 | 1,247,508-1,331,992 | 1.28-1.43 |
| 10,000 | 9 | 112-114 | 1.32-1.33 | 113-114 | 1.32-1.34 |
| 100,003 | 97 | 1,340-1,403 | 4.92-5.27 | 1,276-1,315 | 4.72-4.90 |
| 1,000,001 | 976 | 15,872-15,965 | 6.63-7.79 | 15,795-16,322 | 6.91-7.73 |

- **Floor:** SME2 matched NEON at 6 KiB (0.99-1.04) and ran 1.2-1.3x as fast
  at 8 KiB, so `Auto` takes it from 8,192 bytes (`DOT_SME2_MIN`). Below
  that, the call's fixed cost outweighs the faster loads: at 1 KiB the SME2
  kernel took about 62 ns, five times NEON's 13. Explicit `NEON` still runs
  it at every nonempty length.
- **Gains:** 1.9-2.0x at 16 KiB, 3.6-3.8x at 64 KiB, and 6.2-7.8x from
  256 KiB to 1 MiB. At 4 MiB the gain was 3.2-5.7x, and at 16 and 64 MiB
  1.3-1.5x.

## NEON float dot and L2: eight accumulators (`tools/benchmark-floating-point-distances.cr`)

NEON's `dot_f32`, `l2_squared_f32`, `dot_f64` and `l2_squared_f64` kernels
read 32 bytes of each input a step into two `fmla` accumulators, so each
`fmla` waited for the one before it into the same register. They now read
128 bytes a step into eight accumulators while 128 bytes remain, add the
eight into two, and finish with the old loop. Inputs under 128 bytes skip
the new loop with one `cbz`.

Measured on the M5 Pro in three runs, at a load average of about 7 (Homebrew
Crystal 1.22.1, LLVM 23.1.4, `--release`). Each run built the tool at the
parent commit and at this one and ran the two in turn. `ns` is the old
kernel's time per call with `Auto`, best of five samples; `x` is the old time
over the new, so above 1 is faster:

| n | `dot_f32` ns | x | `l2_squared_f32` ns | x | `dot_f64` ns | x | `l2_squared_f64` ns | x |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 1.2 | 0.94-0.97 | 1.2-1.3 | 0.84-1.00 | 1.5-1.6 | 0.94-1.02 | 1.5 | 0.96-0.97 |
| 31 | 2.7-3.0 | 0.96-1.07 | 2.6-2.7 | 0.99-1.01 | 3.5-3.6 | 0.98 | 3.6 | 0.94 |
| 32 | 2.1-2.3 | 0.96-1.06 | 2.1 | 0.96-0.97 | 3.4-3.6 | 0.98-1.01 | 3.5-3.6 | 0.97-1.02 |
| 100 | 4.9 | 0.99-1.00 | 5.7-5.8 | 1.03-1.13 | 9.8-10.0 | 1.09-1.11 | 12.0-12.3 | 1.19-1.20 |
| 256 | 13.3-13.5 | 1.19-1.21 | 16.7-17.0 | 1.28-1.33 | 32.5-33.2 | 1.50-1.52 | 38.5-39.0 | 1.64-1.68 |
| 1,024 | 74.1-74.3 | 1.76-1.77 | 82.7-84.3 | 1.80-1.82 | 180-182 | 2.13-2.16 | 195-196 | 2.21-2.24 |
| 4,096 | 402-409 | 2.44-2.48 | 419-420 | 2.43-2.45 | 849-850 | 2.54-2.60 | 865-871 | 2.55-2.57 |
| 16,384 | 1,718-1,737 | 2.49-2.63 | 1,764-1,766 | 2.58-2.59 | 3,422-3,542 | 1.78-1.91 | 3,563-3,597 | 1.87-1.93 |
| 65,536 | 7,017-7,154 | 1.85-1.88 | 7,148-7,194 | 1.88-1.89 | 13,675-14,324 | 1.79-1.88 | 14,304-14,450 | 1.85-1.89 |
| 262,144 | 27,133-27,341 | 1.63-1.64 | 28,747-29,234 | 1.71-1.75 | 54,057-56,189 | 1.53-1.60 | 57,764-58,321 | 1.62-1.66 |
| 1,048,576 | 109,209-114,042 | 1.47-1.55 | 115,653-118,268 | 1.56-1.61 | 217,644-220,589 | 1.42-1.46 | 230,433-232,559 | 1.49 |
| 4,194,304 | 432,943-444,951 | 1.40-1.44 | 463,091-464,508 | 1.45-1.52 | 875,314-888,595 | 1.38-1.42 | 923,807-932,125 | 1.35-1.50 |

- **Gains:** 1.2-1.7x at 256 elements, 1.8-2.2x at 1,024 and 2.4-2.6x at
  4,096. At 16,384 Float32 still gained 2.5-2.6x and Float64 1.8-1.9x;
  from 65,536 to 4 Mi elements both gained 1.35-1.9x.
- **Short inputs:** from 8 to 32 elements the calls took 1.2 to 3.8 ns, and
  the new kernels 0.84-1.07 of the old time: at most 0.25 ns slower. At 100
  elements, three steps of the new loop for Float32 and six for Float64,
  0.99-1.20.

## NEON cosine: twelve accumulators (`tools/benchmark-floating-point-distances.cr`)

NEON's cosine kernels, behind `cosine_similarity_*` and `cosine_distance_*`,
sum `a·b`, `a·a` and `b·b` in Float64 with two `fmla` accumulators each, so
every step waited one `fmla` latency for the step before. From 128 elements
they now read 32 bytes (Float32) or 64 bytes (Float64) of each input a step
into twelve accumulators, add them into six and finish with the old loop.

The kernels are also `@[NoInline]` now. Inline, their longer asm stopped LLVM
from inlining `cosine_similarity_f32` and `_f64` into the benchmark's loop,
which cost 0.1-0.7 ns per call from 8 to 100 elements; the out-of-line call
costs 0.1-0.3 ns at 8 and nothing measurable from 31. Moving only the new loop
out of line cost more (2.8 ns at 8 elements, against 2.6), because LLVM still
did not inline `cosine_similarity_*`.

Measured on the M5 Pro in four runs at a load average of about 8 (Homebrew
Crystal 1.22.1, LLVM 23.1.4, `--release`). Each run ran the tool built at the
parent commit and at this one in turn. `ns` is the old kernel's time per call
with `Auto`, best of five samples; `x` is the old time over the new, so above
1 is faster:

| n | `cosine_similarity_f32` ns | x | `cosine_similarity_f64` ns | x |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 2.5 | 0.89-0.96 | 2.3 | 0.83-0.90 |
| 31 | 7.2-7.5 | 0.96-1.03 | 5.8-6.1 | 0.96-1.04 |
| 32 | 6.6-7.1 | 0.96-1.05 | 5.8-5.9 | 0.96-1.01 |
| 100 | 18.5-19.4 | 0.97-1.03 | 16.8-17.4 | 0.98-1.03 |
| 256 | 49.0-50.2 | 1.09-1.15 | 45.4-46.9 | 1.21-1.29 |
| 1,024 | 221-229 | 1.34-1.43 | 213-219 | 1.71-1.80 |
| 4,096 | 917-951 | 1.43-1.54 | 890-921 | 1.79-1.96 |
| 16,384 | 3,670-3,762 | 1.43-1.52 | 3,629-3,809 | 1.83-1.95 |
| 65,536 | 14,555-15,109 | 1.45-1.52 | 13,820-14,983 | 1.78-1.89 |
| 262,144 | 59,272-62,886 | 1.47-1.57 | 58,604-61,869 | 1.53-1.65 |
| 1,048,576 | 237,647-253,986 | 1.46-1.55 | 236,410-250,887 | 1.42-1.54 |
| 4,194,304 | 944,530-984,951 | 1.38-1.52 | 950,564-1,042,773 | 1.34-1.59 |

- **Gains:** Float32 1.09-1.15x at 256 elements, 1.34-1.43x at 1,024 and
  1.38-1.57x from 4,096 to 4 Mi. Float64 1.21-1.29x at 256, 1.71-1.96x from
  1,024 to 65,536 and 1.34-1.65x beyond. Float32 gains less: each of its
  steps also runs eight `fcvtl` conversions beside the twelve `fmla`s.
- **Short inputs:** 0.96-1.05 from 31 to 100 elements, and 0.83-0.96 at 8,
  the out-of-line call's cost. In the same runs the unchanged dot and L2
  columns read 0.79-1.15 up to 16,384 elements and 0.59-1.54 beyond.
- **The floor:** in a scratch build that timed both kernels side by side,
  twelve accumulators gained at most 1.09x below 128 elements (Float64 at
  80-96) and lost up to 17% (both types at 8). Eighteen Float64 accumulators
  in 96-byte steps were another 1.1-1.2x faster from 1,024 to 16,384
  elements but slower below 768, and needed a step that is not a power of
  two.

## NEON gemv: two accumulators per row (`tools/benchmark-GEMV-floating-point.cr`)

`Algebra::Linear.gemv_f32` and `gemv_f64` run a 4-row kernel over each group of four
rows and a one-row dot kernel over the rest. On NEON both kept one `fmla`
accumulator per row, 16 bytes a step, so each `fmla` waited for the one
before it into the same register. From 384 bytes per row (96 Float32 or 48
Float64 columns) gemv now runs a 4-row kernel that reads 32 bytes of each row
a step into two accumulators per row, and the rows after the last four run
`NEON::Distances`' eight-accumulator dot kernels. Below 384 bytes it runs the
old kernels.

Measured on the M5 Pro in four runs at a load average of about 8 (Homebrew
Crystal 1.22.1, LLVM 23.1.4, `--release`). Each run ran the tool built at the
parent commit and at this one in turn. `ns` is the old time per call with
`Auto`, best of five samples; `x` is the old time over the new, so above 1 is
faster:

| m x k | `gemv_f32` ns | x | `gemv_f64` ns | x |
| --- | ---: | ---: | ---: | ---: |
| 1 x 16 | 4.6-4.8 | 0.92-0.99 | 5.3-5.4 | 0.89-0.97 |
| 1 x 1,024 | 140-149 | 3.17-3.42 | 351-405 | 4.10-4.37 |
| 3 x 96 | 24.2-28.1 | 1.56-1.81 | 45.5-52.5 | 1.74-1.97 |
| 3 x 4,096 | 2,293-2,410 | 4.52-4.62 | 4,842-5,010 | 4.31-4.60 |
| 4 x 16 | 5.2-5.4 | 0.92-0.99 | 6.1-6.8 | 0.93-1.05 |
| 4 x 64 | 9.8-9.9 | 0.99-1.02 | 18.4-19.2 | 1.12-1.18 |
| 4 x 96 | 15.0-15.2 | 1.11-1.14 | 31.8-32.9 | 1.30-1.32 |
| 4 x 256 | 42.3-44.0 | 1.35-1.41 | 89.4-95.8 | 1.50-1.62 |
| 4 x 1,024 | 203-227 | 1.78-1.96 | 429-437 | 1.86-1.94 |
| 16 x 16 | 10.7-11.2 | 0.93-1.00 | 16.5-17.0 | 0.99-1.01 |
| 64 x 64 | 127-131 | 0.98-1.02 | 267-277 | 1.20-1.25 |
| 64 x 128 | 268-271 | 1.18-1.21 | 625-662 | 1.41-1.51 |
| 64 x 512 | 1,402-1,491 | 1.50-1.61 | 3,264-3,404 | 1.32-1.41 |
| 256 x 256 | 2,580-2,648 | 1.10-1.15 | 6,026-6,568 | 1.21-1.36 |
| 256 x 1,024 | 13,429-14,689 | 1.31-1.48 | 28,455-31,796 | 1.31-1.53 |
| 1,024 x 1,024 | 55,963-66,835 | 1.17-1.36 | 127,717-139,818 | 1.01-1.27 |
| 1,024 x 4,096 | 285,932-344,742 | 0.97-1.27 | 556,814-667,375 | 0.93-1.18 |
| 4,096 x 4,096 | 1,489,292-1,620,320 | 1.02-1.27 | 2,482,903-2,716,375 | 1.04-1.19 |

- **Gains:** with fewer than four rows, 1.6-2.0x at 96 columns and
  3.2-4.6x at 1,024 and 4,096, where the old dot kernel ran one
  accumulator. From four rows and 384 bytes per row, 1.0-2.0x while A is
  at most 8 MiB, and 0.9-1.3x on the 16 to 128 MiB matrices, which stream
  from memory and varied most between runs.
- **Below 384 bytes per row:** the kernels are the parent's, and the calls
  read 0.89-1.05. A build of the parent that only moved code (it also
  called `axpy_f32` once) read medians of 0.95-1.08 against the parent on
  short shapes in the same session.
- **The floor:** with the new kernels from 256 bytes per row, 4 x 64
  Float32 and 4 x 32 Float64 read 0.93-0.97, so the floor is 384 bytes.
- **Keeping the short path's code:** with the choice made inside the 4-row
  kernel (a `cbz` past the new loop) or in the row loop, shapes that never
  ran the new loop got slower: 16 x 16 Float32 read 0.71-0.86. With the new
  kernel called out of line from the row loop, the disassembly showed the
  loop's values kept on the stack. `gemv_*` now picks a copy of the row
  loop once per call, and the new copy is out of line. Passing that choice
  as a named argument also cost: Crystal compiled the `@[AlwaysInline]` row
  loop with a named argument as a separate function, which LLVM did not
  inline.

## NEON `rmsnorm` and `layernorm`: eight-accumulator reductions (`tools/benchmark-normalization.cr`)

`rmsnorm` sums the squares of its input, and `layernorm` sums its input and
then the squares of its centered input, before a pass that writes the
output. NEON's reduction kernels kept two accumulators for Float32 (one per
half widened to Float64) and one for Float64, 16 bytes a step, so each
`fadd` or `fmla` waited for the one before it. From 128 Float32 or 16
Float64 elements they now run out-of-line versions that read 64 (Float32)
or 128 (Float64) bytes a step into eight accumulators. The kernels of
shorter inputs keep their code; only a length test is added.

Measured on the M5 Pro in four runs at a load average of about 6 (Homebrew
Crystal 1.22.1, LLVM 23.1.4, `--release`), each running the tool built at
the parent commit and at this one in turn; the 262,144 row comes from four
more runs. `ns` is the old time per call with `Auto`, no weight or bias,
best of five samples; `x` is the old time over the new:

| n | `rmsnorm_f32` ns | x | `rmsnorm_f64` ns | x | `layernorm_f32` ns | x | `layernorm_f64` ns | x |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 2.7-2.8 | 0.92-1.02 | 3.1-3.3 | 0.85-0.92 | 6.1-6.3 | 0.88-0.97 | 6.5-6.6 | 0.88-0.94 |
| 16 | 3.9-4.0 | 0.94-0.97 | 5.2-5.5 | 1.02-1.25 | 8.3-8.4 | 0.83-0.96 | 9.7-10.1 | 1.04-1.18 |
| 31 | 8.8-8.9 | 0.90-1.02 | 9.5-9.8 | 0.98-1.09 | 17.6-18.2 | 0.92-1.00 | 19.2-19.6 | 1.10-1.24 |
| 64 | 16.0-16.4 | 1.03-1.08 | 23.3-23.9 | 1.70-1.85 | 32.0-33.5 | 0.90-1.01 | 41.5-43.7 | 1.78-1.93 |
| 128 | 33.2-34.8 | 1.31-1.41 | 71.9-74.8 | 2.47-2.65 | 65.4-67.3 | 1.39-1.45 | 123-128 | 2.56-2.67 |
| 256 | 86.4-88.4 | 1.78-1.89 | 149-154 | 2.74-2.84 | 147-152 | 1.66-1.86 | 234-235 | 2.75-2.91 |
| 512 | 165-167 | 1.88-1.96 | 291-296 | 2.61-2.78 | 276-281 | 1.71-1.89 | 447-454 | 3.00-3.20 |
| 1,024 | 316-319 | 1.91-1.99 | 558-561 | 2.76-2.91 | 527-530 | 1.82-1.85 | 866-891 | 3.38-3.44 |
| 4,096 | 1,224-1,247 | 1.95-2.03 | 2,161-2,200 | 2.90-2.98 | 2,038-2,072 | 1.80-1.88 | 3,360-3,500 | 2.66-3.75 |
| 16,384 | 4,840-4,986 | 1.94-2.07 | 8,511-8,747 | 2.85-3.04 | 8,032-8,338 | 1.36-1.90 | 13,377-13,850 | 3.35-3.82 |
| 65,536 | 19,328-19,756 | 1.93-2.05 | 33,876-34,800 | 2.78-3.01 | 32,330-33,245 | 1.78-1.91 | 53,649-60,967 | 3.25-3.89 |
| 262,144 | 77,076-77,225 | 1.98-2.00 | 137,757-141,611 | 2.66-2.74 | 128,459-131,562 | 1.85-1.89 | 217,414-221,018 | 3.16-3.19 |

- **Gains:** from 128 elements, 1.31-2.07x for Float32 and 2.47-3.89x for
  Float64; Float64 also gained from 16 elements (0.98-1.93x at 16-64).
- **Below the floors:** 0.83-1.08 across runs, medians 0.89-1.07 per cell;
  `layernorm_f32`, which runs two reductions, lost most, a median 1.6 ns at
  64 elements (32 ns calls). A build of the parent that only moved code
  read medians of 0.95-1.03 against it in the same runs.
- **The kernels alone** (a scratch build timing both in one process): 64
  Float32 bytes a step into eight accumulators ran 2.0-3.5x as fast as the
  old kernels from 1,024 elements, 32 bytes into four 1.6-2.0x; 128 Float64
  bytes into eight 3.7-7.1x from 256 elements, 64 into four 3.1-4.1x.
  `sum_centered_sq_f32` with eight read 0.82-0.95 at 16 to 64 elements,
  which set the Float32 floor at 128.

## NEON half-float dot products and squared L2: more accumulators (`tools/benchmark-half-precision.cr`)

`FP16.dot_f32`, `FP16.l2_squared_f32`, `BF16.dot_f32` and
`BF16.l2_squared_f32` widen 16-bit inputs to Float32 and accumulate. NEON's
kernels kept two accumulators, one per widened half (the native BF16 dot
one `bfdot` chain), and read 16 bytes of each input a step, so each `fmla`
or `bfdot` waited for the one before it. From 128 elements (256 for
`bfdot`) they now run out-of-line versions: the FP16 dot reads 64 bytes of
each input a step into eight accumulators, `bfdot` 64 bytes into four and
the squared L2s 32 bytes into four. The kernels of shorter inputs keep
their code. The length test is marked unlikely (`SIMD::LLVM.expect_i1`), so
short inputs fall through it.

Measured on the M5 Pro in five runs at a load average of 5 to 8 (Homebrew
Crystal 1.22.1, LLVM 23.1.4, `--release`), each running the tool built at
the parent commit and at this one in turn. `ns` is the old time per call
with `Auto`, best of seven samples; `x` is the old time over the new:

| n | `FP16.dot_f32` ns | x | `FP16.l2_squared_f32` ns | x | `BF16.dot_f32` ns | x | `BF16.l2_squared_f32` ns | x |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 1.12-1.15 | 0.93-0.96 | 1.19-1.20 | 0.98-0.98 | 1.40-1.60 | 0.91-1.04 | 1.17-1.19 | 0.99-1.01 |
| 16 | 1.40-1.42 | 0.98-0.99 | 1.49-1.52 | 0.97-0.99 | 1.63-1.66 | 0.99-1.01 | 1.43-1.66 | 0.97-1.11 |
| 31 | 11.0-11.7 | 0.97-1.03 | 11.1-11.6 | 0.93-1.02 | 4.44-4.49 | 0.96-1.01 | 3.38-3.74 | 0.95-1.10 |
| 64 | 3.32-3.36 | 0.99-1.01 | 4.06-4.12 | 0.99-1.01 | 3.04-3.07 | 0.97-1.01 | 4.05-4.12 | 0.99-1.01 |
| 96 | 5.11-5.18 | 1.00-1.01 | 6.09-6.19 | 0.98-1.00 | 4.22-4.51 | 0.93-1.01 | 6.06-6.17 | 1.00-1.01 |
| 128 | 7.05-7.16 | 1.08-1.14 | 8.32-8.37 | 0.73-1.06 | 5.51-5.56 | 0.68-1.01 | 8.28-8.58 | 0.94-1.06 |
| 192 | 11.5-11.9 | 1.12-1.29 | 13.2-13.5 | 1.10-1.15 | 8.75-8.88 | 0.99-1.00 | 13.2-13.3 | 1.13-1.14 |
| 256 | 16.4-16.7 | 1.38-1.40 | 18.0-18.2 | 1.16-1.18 | 11.7-11.9 | 1.04-1.07 | 17.9-18.2 | 1.16-1.18 |
| 512 | 39.0-39.3 | 1.69-1.71 | 41.0-41.6 | 1.35-1.37 | 27.2-27.8 | 1.33-1.37 | 40.9-41.6 | 1.35-1.37 |
| 1,024 | 84.1-85.9 | 1.85-1.88 | 89.7-91.3 | 1.49-1.52 | 58.8-59.6 | 1.51-1.52 | 89.6-96.0 | 1.48-1.58 |
| 4,096 | 426-462 | 2.36-2.55 | 430-456 | 1.79-1.88 | 302-309 | 1.94-2.00 | 431-437 | 1.79-1.80 |
| 16,384 | 1,793-1,812 | 2.48-2.51 | 1,793-1,801 | 1.85-1.88 | 1,279-1,287 | 2.10-2.13 | 1,797-1,825 | 1.88-1.91 |
| 65,536 | 7,261-7,370 | 2.51-2.56 | 7,240-7,390 | 1.88-1.92 | 5,226-5,272 | 1.82-2.19 | 7,253-7,315 | 1.89-1.91 |

- **Gains:** from the floors, medians of 1.13-2.54x for the FP16 dot,
  1.05-1.89x for the FP16 squared L2, 1.07-2.17x for the BF16 dot and
  1.05-1.90x for the BF16 squared L2. The 128 row's lows (0.68-0.94) come
  from one run in which the new build slowed for three operations, the
  BF16 dot among them, which runs its old kernel at 128; the other four
  runs read 0.98-1.14 there.
- **Below the floors:** medians 0.94-1.01 per cell; the FP16 dot at 8
  elements (0.07 ns) and the BF16 dot at 96 (0.27 ns) lost most. A build of
  the parent that only moved code read medians of 0.97-1.03 in the same
  runs. Without the `llvm.expect` hint, short inputs took the branch, and the
  FP16 dot read medians of 0.95-0.96 at 64 elements in three sets of five
  runs, where it now reads 1.00. Aligning the old loops to 16 bytes instead
  did not help in five runs, and testing the length in the dispatchers
  slowed the BF16 dot to medians of 0.68-0.90 from 8 to 96 elements.
- **The kernels alone** (a scratch build timing both in one process): with
  eight accumulators the FP16 dot ran 2.38-2.50x as fast as the old kernel
  from 4,096 elements, with four 1.85-1.94x. The squared-L2 loops issue
  more instructions per element and ran 1.79-1.91x with four or eight, and
  `bfdot` 1.96-2.20x. With every floor at 64, the `bfdot` version read
  medians of 0.77-0.94 from 64 to 160 elements and 1.01-1.03 at 176 and
  192, which set its floor at 256 (1.06-1.09 there).

## NEON FP16 kernels: the last elements with the scalar `fcvt` (`tools/benchmark-half-precision.cr`)

NEON's FP16 kernels handle the elements after their last whole vector (up
to seven) one at a time. They converted each through
`SIMD::FP16.to_f32_scalar` and `from_f32_scalar`, the scalar oracles, which
branch on the exponent: `FP16.dot_f32` took 11-12 ns from 15 to 63
elements and 3.3 ns at 64. The kernels now convert those elements with the
scalar `fcvt` (`Precision::Half.fp16_to_f32_fcvt` and
`fp16_from_f32_fcvt`), which gives the oracles' results bit for bit:
`spec/half-precision_spec.cr` checks all 65,536 binary16 inputs and Float32
inputs around each binary16's image and across the bit patterns, and a
scratch run compared 615 million Float32 patterns. `dot_f32`,
`l2_squared_f32`, `to_f32`, `add`, `sub`, `mul` and `div` use them;
`from_f32` keeps the oracle (below).

Measured on the M5 Pro in five runs at a load average of about 7 (Homebrew
Crystal 1.22.1, LLVM 23.1.4, `--release`), each running the tool built at
the parent commit and at this one in turn. `ns` is the old time per call
with `Auto`, best of seven samples; `x` is the old time over the new:

| n | `FP16.dot_f32` ns | x | `FP16.l2_squared_f32` ns | x | `FP16.to_f32` ns | x | `FP16.add` ns | x |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 1.19-1.20 | 0.89-1.00 | 1.21-1.23 | 0.98-1.02 | 1.98-2.02 | 0.99-1.02 | 2.58-2.71 | 1.09-1.14 |
| 9 | 2.34-2.36 | 1.56-1.57 | 2.47-2.49 | 1.57-1.59 | 2.57-2.59 | 1.18-1.21 | 4.54-4.64 | 1.72-1.75 |
| 15 | 11.1-11.7 | 3.52-3.70 | 11.2-11.8 | 3.42-3.62 | 5.37-5.93 | 1.75-2.10 | 14.1-14.3 | 3.05-3.21 |
| 16 | 1.42-1.44 | 0.99-1.01 | 1.52 | 0.99-1.00 | 2.10-2.13 | 0.97-1.00 | 2.81-3.09 | 1.06-1.18 |
| 31 | 11.0-11.7 | 2.95-3.31 | 11.1-11.6 | 2.86-3.01 | 5.94-6.56 | 1.59-1.84 | 14.8-15.4 | 2.84-2.97 |
| 63 | 11.6-12.1 | 2.52-2.61 | 11.9-12.2 | 2.11-2.17 | 7.01-7.96 | 1.42-1.62 | 15.3-16.8 | 2.23-2.43 |
| 64 | 3.30-3.97 | 0.99-1.20 | 4.05-4.07 | 0.99-1.00 | 3.55-4.20 | 0.85-1.13 | 5.38-5.62 | 0.99-1.09 |
| 100 | 8.96-9.02 | 1.37-1.40 | 9.59-9.62 | 1.30-1.32 | 6.32-7.95 | 1.13-1.46 | 12.9-14.3 | 1.52-1.69 |
| 135 | 10.1-11.0 | 1.24-1.34 | 11.3-11.7 | 1.11-1.16 | 9.53-10.1 | 1.23-1.41 | 18.9-20.6 | 1.71-1.87 |
| 1,001 | 44.6-44.7 | 1.00-1.00 | 59.0-59.2 | 1.00-1.00 | 35.5-36.1 | 0.96-1.02 | 65.6-66.5 | 0.80-1.04 |
| 1,024 | 45.5-45.6 | 0.74-1.00 | 60.2-63.7 | 0.68-1.06 | 35.6-37.0 | 0.91-1.02 | 66.0-67.6 | 1.00-1.02 |

- **Gains:** with two to seven elements after the last vector, medians of
  1.31-3.64x for the dot product, 1.15-3.49x for the squared L2,
  1.20-1.95x for `to_f32` and 1.57-3.17x for `add`; `sub`, `mul` and
  `div` run the same code after their vectors and were not timed. One
  element after (1,001) read medians of 1.00-1.03.
- **Multiples of 8:** medians of 1.00-1.01 for the dot product and squared
  L2, 1.01-1.10 for `add`, whose kernel LLVM now inlines into `FP16.add`,
  and 0.90-1.01 for `to_f32`; at 64, where `to_f32` read 0.90, nine more
  runs read a median of 1.00. The 1,024 row's lows come from one run in
  which the new build's dot product and squared L2 took 61 and 88 ns
  rather than 45 and 60. A build of the parent that only moved code read
  medians of 0.96-1.11 in the same runs.
- **`from_f32` keeps the oracle:** with `fcvt` in its kernel's tail,
  `FP16.from_f32` read medians of 0.65-0.67 at 8 elements, where no tail
  runs, in four builds (the tail inline or out of line, the output read
  back or not), and 0.81-0.85 with the kernel kept out of line. The cause
  was not found; a build of the parent that only moved code read 1.00-1.01
  there.

## x86-64 half-float dot products and squared L2: four accumulators

The x86 kernels of `FP16.dot_f32`, `FP16.l2_squared_f32`, `BF16.dot_f32` and
`BF16.l2_squared_f32` kept one accumulator, so each FMA, `vdpbf16ps` or add
waited for the one before it. From a floor per kernel they now also run a
loop over four blocks a step (64 to 256 bytes of each input) into four
accumulators, added into the kernel's own before its loop finishes the rest.
The loop sits inside each kernel's asm behind a flag the kernel sets from
the floor, so shorter inputs run the old loop after one test.

Measured with a scratch tool on a `bench/` branch, which timed each kernel
against a copy with the loop added in one process, after checking both
agree; the copies ran the loop from four blocks. Eight runners took part:
Zen 4 (EPYC 9V74) and Zen 5 (EPYC 9V45) twice each, Zen 3 (EPYC 7763) and
Granite Rapids (Xeon 6975P-C) once each, and Coffee Lake (Core i7-8700B,
`macos-15-intel`) twice. Each cell is the old time over the new, lowest to
highest over the lengths from the floor (32 to 65,536 elements were timed)
and the CPU's runs; blank where the CPU lacks the kernel's features:

| kernel | floor | Zen 3 | Zen 4 | Zen 5 | Granite Rapids | Coffee Lake |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FP16 dot, AVX-512 | 512 |  | 1.01-1.24 | 1.36-2.52 | 1.13-1.69 |  |
| FP16 L2, AVX-512 | 512 |  | 0.99-1.02 | 1.24-2.17 | 1.05-1.34 |  |
| FP16 dot, AVX2+F16C+FMA | 64 | 1.14-3.55 | 0.99-3.67 | 1.00-3.97 | 1.10-3.31 | 1.06-2.44 |
| FP16 L2, AVX2+F16C+FMA | 64 | 1.16-2.66 | 1.00-2.65 | 1.00-2.77 | 1.11-3.18 | 1.05-1.92 |
| FP16 dot, AVX2+F16C | 512 | 1.26-2.00 | 1.35-2.00 | 1.24-1.73 | 1.21-1.31 | 1.29-1.86 |
| FP16 L2, AVX2+F16C | 512 | 1.29-1.50 | 1.20-1.50 | 1.07-1.24 | 1.10-1.17 | 1.40-2.35 |
| BF16 dot, AVX-512 BF16 | 512 |  | 1.23-1.98 | 1.68-3.20 | 1.48-2.86 |  |
| BF16 L2, AVX-512 | 512 |  | 1.00-1.02 | 1.26-2.15 | 1.06-1.37 |  |
| BF16 dot, AVX2+FMA | 512 | 1.09-1.18 | 1.13-1.22 | 1.09-1.29 | 1.17-1.27 | 1.02-1.23 |
| BF16 L2, AVX2+FMA | 128 | 1.02-1.80 | 1.08-1.89 | 1.09-2.17 | 1.20-2.20 | 1.11-1.84 |
| BF16 L2, SSE2 | 256 | 1.25-1.51 | 1.24-1.55 | 1.13-1.18 | 0.98-1.15 | 1.12-1.84 |
| BF16 dot, AVX2 (unchanged) | - | 0.90-1.04 | 0.91-1.00 | 0.96-1.01 | 0.94-1.02 | 0.81-1.28 |
| BF16 L2, AVX2 (unchanged) | - | 0.93-1.16 | 0.95-1.10 | 0.90-1.09 | 0.92-1.06 | 0.95-1.50 |
| BF16 dot, SSE2 (unchanged) | - | 0.92-1.04 | 0.91-1.11 | 0.99-1.02 | 0.95-1.06 | 0.85-1.32 |

- **Below the floors** the copies read 0.85-1.35 on the server CPUs, and
  lost most in AVX-512's squared L2s on Zen 4 (0.85-0.98); there the old
  loop runs after one test. Zen 4 also gained little from the floors up in
  AVX-512's FP16 kernels and squared L2s (0.99-1.24).
- **Kept as they were:** the AVX2 BF16 kernels without FMA and the SSE2 BF16
  dot, which read 0.81-1.50 with four accumulators (the rows marked
  unchanged cover every length).
- **Eight accumulators** ran more than 5% faster than four mainly on the two
  Coffee Lake runners, whose timings varied the most. Elsewhere that held
  in 13 cells from 64 elements, one of them in a changed kernel at or above
  its floor (`vdpbf16ps` on Zen 5 at 4,096).

## x86-64 FP16 dot products and squared L2: the last elements with F16C (`tools/benchmark-half-precision.cr`)

The x86 FP16 dot and squared-L2 kernels (AVX-512, and AVX2 with F16C, with
or without FMA) handle the up to 15 or 7 elements after their last whole
vector one at a time. They converted each with `SIMD::FP16.to_f32_scalar`,
which branches on the exponent, and now with F16C's `vcvtph2ps`
(`Precision::Half.fp16_to_f32_vcvtph2ps`), which gives the same values:
`spec/half-precision_spec.cr` checks all 65,536 inputs, and the scratch runs
compared them on each runner.

Measured end to end on eight runners, each running the tool built at the
parent commit and at this one in turn five times: Granite Rapids (Xeon
6975P-C) three times, Zen 3, Zen 4 and Zen 5 once each, and Coffee Lake
twice. `ns` is the parent's best-of-seven time per call, lowest to highest
over the runners; `x` is the median over the five runs of the old time over
the new, lowest to highest over the runners:

| n | `FP16.dot_f32` ns | x | `FP16.l2_squared_f32` ns | x |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 3.62-7.47 | 1.00-1.04 | 3.63-6.98 | 0.82-1.01 |
| 9 | 4.22-9.49 | 0.99-1.41 | 4.35-10.5 | 0.98-1.20 |
| 15 | 13.0-26.4 | 1.78-2.41 | 13.0-27.3 | 1.50-2.27 |
| 16 | 3.88-8.11 | 0.99-1.12 | 3.85-7.75 | 0.90-1.07 |
| 31 | 23.8-36.0 | 1.57-2.64 | 24.4-36.5 | 1.65-2.52 |
| 63 | 26.5-37.3 | 1.53-2.43 | 27.1-39.5 | 1.59-2.32 |
| 64 | 4.60-8.88 | 0.98-1.01 | 4.91-9.76 | 0.93-1.01 |
| 100 | 10.1-21.9 | 1.12-1.53 | 10.5-23.9 | 1.06-1.53 |
| 135 | 16.0-34.9 | 1.31-1.83 | 16.1-37.1 | 1.17-1.74 |
| 1,001 | 44.3-77.2 | 1.00-1.60 | 49.5-91.2 | 1.01-1.44 |
| 1,024 | 24.7-59.6 | 0.98-1.17 | 29.8-74.7 | 0.96-1.00 |

- **Gains:** with two to seven elements after the last vector, medians of
  1.12-2.64x for the dot product and 1.06-2.52x for the squared L2. At
  1,001 elements, nine after AVX-512's last vector and one after AVX2's,
  1.00-1.60x.
- **Multiples of 16:** the server CPUs read 0.98-1.01, the Coffee Lake
  runners 0.82-1.17.
- **The conversions and arithmetic keep the oracles.** With F16C in their
  tails too (`to_f32`, `from_f32`, `add`, `sub`, `mul`, `div`), a first
  end-to-end run read 1.06-2.46x where they converted elements one at a
  time, but 0.81-0.97 for `to_f32`
  at 64 and 1,024 elements and as low as 0.74 for `add` at 1,024 on
  Emerald Rapids and Granite Rapids, lengths where no tail runs. In the run
  above, with their code unchanged, the same operations read 0.86-1.24
  (`to_f32`) and 0.66-1.19 (`add`), Granite Rapids's `add` 0.66-0.78 at
  1,001 and 1,024: where the code lands moves them that much, so whether
  F16C would cost them anything is open.

## x86-64 `rmsnorm` and `layernorm`: four or eight accumulators (`tools/benchmark-normalization.cr`)

`rmsnorm` sums the squares of its input, and `layernorm` sums its input and
then the squares of its centered input, before a pass that writes the
output. The x86 kernels of those sums (AVX-512, AVX2 with and without FMA,
SSE2) kept one accumulator, so each add or FMA waited for the one before
it. From a floor per tier they now also run a loop over four vectors a step
for Float32 (each widened to Float64) or eight for Float64, into as many
accumulators, added into the kernel's own before its one-vector loop
finishes the rest. The floors are 128 elements for AVX-512, 64 for AVX2 and
SSE2, and 128 for AVX2's Float32 sums of squares without FMA. The loop sits
inside each kernel's asm behind a length the kernel sets from the floor, so
shorter inputs run the old loop after one test.

**The kernels alone.** A scratch tool on a `bench/` branch timed each kernel
against copies with four and with eight accumulators in one process, after
checking that they agree; the copies ran the loop from one step. Two runs
took 16 runners: Zen 3 (EPYC 7763) five times, Zen 4 (EPYC 9V74) four
times, Granite Rapids (Xeon 6973P-C and 6975P-C) twice, Zen 5 (EPYC 9V45)
once and Coffee Lake (Core i7-8700B, `macos-15-intel`) four times. Each
cell is the old time over the new, lowest to highest over the lengths from
the floor (16 to 65,536 elements were timed) and the CPU's runs; blank
where the CPU lacks AVX-512:

| kernel | accumulators | floor | Zen 3 | Zen 4 | Zen 5 | Granite Rapids | Coffee Lake |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `sum_f32`, AVX-512 | 4 | 128 |  | 0.98-1.67 | 1.35-2.33 | 1.13-2.38 |  |
| `sum_f64`, AVX-512 | 8 | 128 |  | 1.27-2.60 | 1.23-3.71 | 1.61-4.36 |  |
| `sum_sq_f32`, AVX-512 | 4 | 128 |  | 1.05-2.04 | 1.37-3.99 | 1.06-2.41 |  |
| `sum_sq_f64`, AVX-512 | 8 | 128 |  | 1.07-3.28 | 1.12-6.16 | 1.16-4.43 |  |
| `sum_centered_sq_f32`, AVX-512 | 4 | 128 |  | 1.01-1.95 | 1.36-3.41 | 1.05-2.04 |  |
| `sum_centered_sq_f64`, AVX-512 | 8 | 128 |  | 1.11-3.04 | 1.38-5.47 | 1.13-3.65 |  |
| `sum_f32`, AVX2 | 4 | 64 | 1.32-3.00 | 1.09-2.57 | 1.29-2.39 | 1.32-1.86 | 0.85-3.06 |
| `sum_f64`, AVX2 | 8 | 64 | 1.96-5.56 | 1.65-5.48 | 1.14-3.91 | 1.54-3.43 | 1.16-6.36 |
| `sum_sq_f32`, AVX2+FMA | 4 | 64 | 1.20-2.59 | 1.27-3.99 | 1.29-3.88 | 1.23-3.57 | 1.01-3.25 |
| `sum_sq_f32`, AVX2 | 4 | 128 | 1.14-1.90 | 1.21-2.04 | 1.24-1.87 | 1.05-1.36 | 1.09-2.57 |
| `sum_sq_f64`, AVX2+FMA | 8 | 64 | 2.04-7.06 | 1.74-6.84 | 1.43-6.99 | 1.72-6.02 | 1.23-4.96 |
| `sum_sq_f64`, AVX2 | 8 | 64 | 1.13-4.23 | 1.17-4.25 | 1.00-3.68 | 1.15-2.47 | 1.19-3.84 |
| `sum_centered_sq_f32`, AVX2+FMA | 4 | 64 | 1.20-2.67 | 1.16-2.76 | 1.39-3.40 | 1.18-3.22 | 0.88-2.59 |
| `sum_centered_sq_f32`, AVX2 | 4 | 128 | 1.05-1.83 | 1.06-1.54 | 1.26-1.51 | 1.01-1.37 | 1.10-1.92 |
| `sum_centered_sq_f64`, AVX2+FMA | 8 | 64 | 1.30-5.54 | 1.34-5.52 | 1.25-6.27 | 1.22-5.98 | 1.07-3.76 |
| `sum_centered_sq_f64`, AVX2 | 8 | 64 | 1.00-2.65 | 1.00-2.85 | 1.02-1.99 | 1.06-1.80 | 1.11-2.55 |
| `sum_f32`, SSE2 | 4 | 64 | 1.42-3.00 | 1.43-3.00 | 1.12-2.22 | 1.01-1.67 | 1.41-3.57 |
| `sum_f64`, SSE2 | 8 | 64 | 1.56-5.64 | 1.56-5.64 | 1.45-3.98 | 1.77-3.84 | 2.33-6.84 |
| `sum_sq_f32`, SSE2 | 4 | 64 | 1.41-2.98 | 1.46-3.00 | 1.23-2.32 | 0.99-1.36 | 1.53-2.79 |
| `sum_sq_f64`, SSE2 | 8 | 64 | 2.02-4.86 | 1.89-4.89 | 2.01-3.99 | 2.16-3.14 | 1.34-3.95 |
| `sum_centered_sq_f32`, SSE2 | 4 | 64 | 1.20-1.91 | 1.24-1.98 | 1.06-1.38 | 1.01-1.06 | 0.96-2.00 |
| `sum_centered_sq_f64`, SSE2 | 8 | 64 | 1.27-2.95 | 1.37-3.00 | 1.05-1.98 | 1.02-1.91 | 1.15-2.62 |

- **Four or eight:** on the server CPUs, eight Float64 accumulators ran
  0.97-1.83x as fast as four at 1,024-4,096 elements (median 1.25x) and a
  median 1.01x at 128-512 and from 16,384. Eight Float32 accumulators ran
  0.74-1.19x as fast as four (median 1.00), so Float32 keeps four.
- **The floors:** from them the server CPUs read below 1.00 twice: Zen 4's
  AVX-512 `sum_f32` at 128 elements (0.98; 0.94-0.95 at 64) and SSE2's
  `sum_sq_f32` on Granite Rapids at 64 (0.99). At 64, AVX2's Float32 sums
  of squares without FMA read 0.98-0.99 (plain, Zen 3) and 0.97-0.98
  (centered, Zen 4), so they start at 128.
- **Least gained** on the server CPUs: the Float32 centered sums of squares
  without FMA on Granite Rapids, 1.01-1.06x from 1,024 elements (AVX2 and
  SSE2).

**End to end.** `tools/benchmark-normalization.cr` was built at the parent commit and at
this one, and each runner ran the two in turn five times. Two runs took 16
runners: Zen 4 four times, Granite Rapids four times, Zen 3 twice, Zen 5
twice and Coffee Lake four times. Each cell is the lowest to the highest
median, over the runners, of the old time per call over the new (`Auto`,
no weight or bias, best of five samples):

| n | `rmsnorm_f32` | `rmsnorm_f64` | `layernorm_f32` | `layernorm_f64` |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 0.89-1.04 | 0.93-1.18 | 0.92-1.23 | 0.88-1.25 |
| 16 | 0.90-1.05 | 0.94-1.13 | 0.94-1.08 | 0.94-1.14 |
| 31 | 0.98-1.13 | 0.90-1.11 | 0.96-1.01 | 0.95-1.04 |
| 63 | 0.89-1.09 | 0.85-1.06 | 0.90-1.09 | 0.93-1.02 |
| 64 | 0.95-1.31 | 0.86-1.37 | 0.98-1.33 | 0.96-1.40 |
| 100 | 0.99-1.38 | 0.93-1.53 | 0.98-1.38 | 0.99-1.66 |
| 127 | 1.00-1.36 | 0.96-1.43 | 0.98-1.37 | 0.98-1.46 |
| 128 | 1.11-1.47 | 1.18-1.75 | 1.09-1.48 | 1.14-1.88 |
| 256 | 1.23-1.68 | 1.28-2.14 | 1.24-1.65 | 1.32-2.37 |
| 300 | 1.21-1.68 | 1.27-2.11 | 1.21-1.64 | 1.29-2.38 |
| 512 | 1.29-1.81 | 1.50-2.45 | 1.03-1.75 | 1.55-2.95 |
| 1,024 | 1.35-2.09 | 1.63-2.76 | 1.16-1.96 | 1.76-3.48 |
| 4,096 | 1.38-2.15 | 1.33-2.10 | 1.04-2.04 | 1.54-2.62 |
| 16,384 | 1.24-2.18 | 1.32-1.97 | 1.20-2.05 | 1.37-2.24 |
| 65,536 | 1.28-2.20 | 1.22-1.87 | 1.28-2.06 | 1.30-2.10 |

- **From 128 elements:** 1.11-3.48x on the server CPUs (1.11-2.20x for
  Float32, 1.14-3.48x for Float64) and 1.26-3.48x from 1,024; Coffee Lake
  1.03-2.72x.
- **64 to 127 elements:** Zen 3 gained 1.18-1.58x, as did one Zen 4 runner
  (1.28-1.54x). The other Zen 4 runners, Zen 5 and Granite Rapids read
  0.86-1.05, lowest for `rmsnorm_f64` at 64 elements (0.86-1.00).
- **Below 64 elements:** 0.88-1.09 on the server CPUs. At 8 elements the
  Zen 4, Zen 5 and Granite Rapids runners other than that one read
  0.89-0.98, 0.2-1.4 ns of 7-21 ns calls. Two identical builds of
  `tools/benchmark-half-precision.cr` run the same way read 0.96-1.04 in 455 of 462
  cells on these server CPUs (0.92-1.07 in all) and 0.92-1.16 on Coffee
  Lake.
- **Aligning the loops:** the second run also timed a build with each loop
  aligned to 32 bytes. It moved `rmsnorm_f64` at 64 elements from 0.90-0.92
  to 0.96-0.97 on Zen 4 and Granite Rapids, but from 0.91 to 0.87 on Zen 5,
  and moved no server cell at 8 elements by more than 0.02, so the loops
  keep their places.

## x86-64 VNNI byte dots: eight accumulators (`tools/benchmark-quantization-dot.cr`)

`SIMD::Quantization.dot_u8_i8` and `dot_i8_i8` run `vpdpbusd` where the CPU has
AVX-512 VNNI or AVX-VNNI. Those kernels kept two accumulators (`dot_i8_i8`
two for the products and two for the sums of `b` that correct for signed
`a`), so each `vpdpbusd` waited for the one before it into the same
register. From a floor in bytes they now also run a loop into eight
(`dot_i8_i8` four of each), added into the kernel's own before its loop
finishes the rest. The floors are 2,048 bytes for AVX-512 VNNI, 768 for
AVX-VNNI's `dot_u8_i8` and 512 for AVX-VNNI's `dot_i8_i8`. As in the norm
kernels, the loop sits inside the asm behind a length the kernel sets from
the floor, so shorter inputs run the old loop after one test.

**The kernels alone.** A scratch tool on a `bench/` branch timed each kernel
against copies with more accumulators in one process, called back to back,
after checking that they agree; the copies ran the loop from one step. Two
runs took 16 runners; those with VNNI were Zen 4 (EPYC 9V74) twice, Zen 5
(EPYC 9V45) three times and Granite Rapids (Xeon 6975P-C) twice. Each cell
is the old time over the new, lowest to highest over the lengths from the
floor to 65,536 bytes and the CPU's runs; blank where the CPU lacks
AVX-VNNI:

| kernel | accumulators | floor (bytes) | Zen 4 | Zen 5 | Granite Rapids |
| --- | ---: | ---: | ---: | ---: | ---: |
| `dot_u8_i8`, AVX-512 VNNI | 8 | 2,048 | 0.99-1.02 | 0.98-1.48 | 1.02-2.12 |
| `dot_i8_i8`, AVX-512 VNNI | 4 + 4 | 2,048 | 0.98-1.05 | 0.98-1.54 | 0.99-1.49 |
| `dot_u8_i8`, AVX-VNNI | 8 | 768 |  | 0.99-1.76 | 1.25-2.85 |
| `dot_i8_i8`, AVX-VNNI | 4 + 4 | 512 |  | 1.06-1.67 | 1.12-1.80 |

- **At 65,536 bytes** the AVX-512 VNNI copies read 0.98-1.06 and the
  AVX-VNNI ones 1.44-1.67.
- **Below the floors** the copies read 0.84-1.14 on these CPUs, so the
  kernels keep their old loop there.

**End to end.** `tools/benchmark-quantization-dot.cr` was built at the parent commit
and at this one, and each runner ran the two in turn five times, under
`Auto` and under `BACKEND=AVX2` (AVX-VNNI where the CPU has it). One run
took eight runners: Zen 4 twice, Granite Rapids (Xeon 6975P-C) twice,
Emerald Rapids (Xeon Platinum 8573C) once and Zen 3 three times. Each cell
is the lowest to the highest median, over the runners with the
instructions, of the old time per call over the new: the five with
AVX-512 VNNI under `Auto`, the three with AVX-VNNI under `AVX2`:

| bytes | `dot_u8_i8`, `Auto` | `dot_i8_i8`, `Auto` | `dot_u8_i8`, `AVX2` | `dot_i8_i8`, `AVX2` |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 0.91-0.96 | 0.90-0.96 | 0.95-0.97 | 0.96-1.01 |
| 128 | 0.96-1.00 | 0.91-0.97 | 0.96-0.97 | 0.95-0.99 |
| 256 | 0.93-1.00 | 0.89-1.04 | 0.93-0.96 | 0.94-0.98 |
| 512 | 0.93-1.00 | 0.90-1.00 | 0.94-1.01 | 0.99-1.02 |
| 768 | 0.97-1.00 | 0.93-1.01 | 1.06-1.16 | 1.02-1.04 |
| 1,024 | 0.97-1.05 | 0.96-0.99 | 1.00-1.25 | 1.15-1.19 |
| 2,048 | 0.99-1.27 | 0.99-1.22 | 1.45-1.53 | 1.34-1.38 |
| 4,096 | 0.99-1.59 | 0.99-1.30 | 1.95-1.97 | 1.47-1.61 |
| 8,192 | 1.01-1.79 | 0.98-1.49 | 2.34-2.51 | 1.62-1.79 |
| 16,384 | 1.00-2.22 | 1.00-1.65 | 2.70-2.88 | 1.70-1.85 |
| 65,536 | 0.97-1.10 | 0.99-1.05 | 1.53-1.56 | 1.51-1.52 |
| 262,144 | 0.99-1.12 | 0.98-1.04 | 1.56-1.60 | 1.52-1.53 |

- **From the floors:** under `Auto`, Granite Rapids and Emerald Rapids
  1.10-2.22x at 2,048-16,384 bytes and Zen 4 0.98-1.01; from 65,536 bytes
  0.97-1.12. Under `AVX2`, `dot_u8_i8` 1.00-2.88x from 768 bytes and
  `dot_i8_i8` 0.99-1.85x from 512, 1.51-1.60x from 65,536.
- **Below the floors:** 0.89-1.05. The runs whose kernels did not change
  (Zen 3 under both, Zen 4 under `AVX2`, which has no AVX-VNNI) read
  0.93-1.03, and 0.96-1.04 in 182 of their 192 cells.

## x86-64 elementwise operations: one resolve, four AVX2 vectors a step (`tools/benchmark-elementwise.cr`)

Two costs came before each elementwise call reached its kernel:
- **Two resolves.** The dispatchers resolved their backend twice, once before
  validating their arguments and once after the trace.
- **Nine arguments.** On x86 they then called an AVX2 kernel with three
  slices: nine arguments, some on the stack, into a function compiled for
  AVX2 that cannot be inlined into its caller.

The kernels ran one vector a step, each step in its own asm statement. The
dispatchers involved are `SIMD.add`, `sub`, `mul`, `div`, the bitwise,
saturating, 8- and 16-bit `min`/`max` and mask operations, and `xor!`. On
CI's runners, a call of `SIMD.add` (Float32, 8 elements) took 2.3-5.6 ns
longer than its AVX2 kernel called directly.

Three changes:
- **One resolve:** each of those dispatchers resolves once.
- **A thin AVX2 wrapper:** each AVX2 kernel is a slice method, inlined where
  it is called, around one compiled for AVX2 that takes the three pointers
  and the length in registers.
- **One asm statement for the loops:** four vectors a step, then one, then
  half of one, before the scalar tail.

Four vectors a step was needed, not only tidy. With the old one-vector loops
behind the new calls, `mul_f32` read as low as 0.70-0.74 at 256 or 1,024
elements on Zen 4, Granite Rapids and Emerald Rapids. Those were the same
instructions at new addresses.

**Method.** `tools/benchmark-elementwise.cr` times one call of eleven operations
at 4 to 16,384 elements after checking each against a scalar loop. The
operations are Float32 `add` and `mul`, Float64 `add`, `add` of UInt8,
UInt16 and UInt32, Int64 `sub`, UInt32 `bit_xor`, UInt8 `min` and
`add_saturating`, and UInt16 `greater_mask`. It was built at the parent
commit and at this one, and each runner ran the two in turn five times,
under `Auto` and under `BACKEND=AVX2`. The eight runners were Zen 4
(EPYC 9V74) three times, Zen 5 (EPYC 9V45) twice, and once each Zen 3
(EPYC 7763), Ice Lake (Xeon Platinum 8370C) and Emerald Rapids (Xeon
Platinum 8573C). Each cell is the lowest to the highest median, over the
operations and runners, of the old time per call over the new, with the
median of those medians. The M5 Pro column, where only the resolve changed,
is the same over seven rounds:

| n | `Auto` | median | `AVX2` | median | M5 Pro, `Auto` |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 1.06-1.57 | 1.15 | 1.16-3.20 | 1.51 | 1.03-1.28 |
| 8 | 1.04-1.54 | 1.27 | 1.18-2.55 | 1.45 | 1.10-1.37 |
| 16 | 1.09-1.68 | 1.36 | 1.22-1.74 | 1.41 | 1.10-1.39 |
| 32 | 1.21-1.70 | 1.44 | 1.23-1.79 | 1.40 | 1.10-1.27 |
| 64 | 1.17-1.92 | 1.44 | 1.12-1.97 | 1.41 | 1.09-1.25 |
| 128 | 1.16-1.93 | 1.45 | 1.12-2.00 | 1.43 | 1.06-1.17 |
| 256 | 1.06-1.94 | 1.46 | 1.01-1.97 | 1.43 | 1.03-1.10 |
| 1,024 | 0.95-2.02 | 1.51 | 0.94-2.02 | 1.57 | 1.01-1.05 |
| 4,096 | 0.98-2.18 | 1.14 | 0.94-2.19 | 1.13 | 1.00-1.06 |
| 16,384 | 0.97-2.19 | 1.02 | 0.97-2.14 | 1.02 | 0.98-1.01 |

- **Up to 256 elements** every x86 cell gained: 1.04-1.94x under `Auto`,
  1.01-3.20x under `AVX2`. At 16 elements a call took 0.6-6.0 ns less under
  `Auto` and 1.6-6.4 ns less under `AVX2`.
- **From 1,024 elements:** the medians are 1.02-1.57x. Below 1.00 were
  `bit_xor_u32` at 1,024 on Zen 5 (0.94-0.95) and, at 4,096 and 16,384, cells
  of 0.94-0.99, lowest for `min_u8` at 4,096 on Zen 5 under `AVX2`. Two
  identical builds read 0.92-1.07 the same way (the `rmsnorm` section above).

**The validators, inlined.** After the change above, the checks before each
kernel (`validate_floats!` and `validate_numeric!`: lengths, a read-only
destination, overlap) could still be calls that take the three slices as nine
arguments. In `tools/benchmark-elementwise.cr` built for x86-64, nine of the
eleven operations called them; Float64 `add` and Int64 `sub` had them inlined
already. They are now always inlined. Built at the commit before and at this
one, the tool ran the same way on eight runners: Zen 3, Zen 4 three times,
Zen 5 twice, Granite Rapids (Xeon 6975P-C) and Emerald Rapids.
- **The nine operations, 4 to 256 elements:** a median 1.18x as fast under
  `Auto` (0.84-1.46) and 1.17x under `AVX2` (0.81-1.37). Seven of their
  1,008 cells read below 1.00. The lowest were `greater_mask_u16` at 256
  elements on Granite Rapids (0.84; the other runners 1.05-1.10) and, under
  `AVX2`, `add_u8` at 8 elements on both Zen 5 runners (0.81-0.82, about
  2 ns). This change did not touch that kernel.
- **The nine operations, from 1,024 elements:** 0.91-1.21.
- **Float64 `add` and Int64 `sub`:** 0.91-1.07.
- **M5 Pro, seven rounds:** 0.97-1.35x up to 64 elements and 1.00-1.26x from
  128.

## x86-64 elementwise operations on AVX-512 (`tools/benchmark-elementwise.cr`)

These elementwise operations now have AVX-512 kernels
(`src/SIMD/backends/x86/AVX-512/numeric.cr`):
- wrapping `add` and `sub` of every integer type;
- `bit_and`, `bit_or` and `bit_xor`;
- the 8- and 16-bit `add_saturating`, `sub_saturating`, `min` and `max`;
- 16-bit `mul`;
- Float32 and Float64 `add`, `sub`, `mul` and `div`.

Like the AVX2 kernels above, each runs its loops in one asm statement: four
64-byte vectors a step, then one. The last 1 to 63 bytes are loaded and
stored under a mask of their length, so no element runs scalar code.
Explicit `AVX512` runs them at every length on a CPU with AVX-512, BMI2 and
POPCNT, as for the byte scans.

**The kernels against AVX2.** `tools/benchmark-elementwise.cr` ran under
`BACKEND=AVX2` and under `BACKEND=AVX512`, in turn, five times, in one build
on each CI runner with AVX-512. Each cell is the AVX2 time over the AVX-512
time, lowest to highest over ten operations and the CPU's runs, with the
median in parentheses. "Below 256 bytes" starts at 16 elements:

| CPU | runners | below 256 bytes | from 256 bytes | 1-16 KiB |
| --- | ---: | ---: | ---: | ---: |
| Zen 5 (EPYC 9V45) | 2 | 0.95-1.21 (1.06) | 0.99-2.08 (1.60) | 1.57-2.08 (1.74) |
| Emerald Rapids (Xeon Platinum 8573C) | 1 | 0.87-1.19 (1.04) | 0.94-1.76 (1.25) | 1.05-1.76 (1.46) |
| Granite Rapids (Xeon 6975P-C) | 1 | 0.87-1.11 (1.01) | 0.93-1.80 (1.25) | 1.14-1.80 (1.38) |
| Zen 4 (EPYC 9V74) | 2 | 0.96-1.11 (1.04) | 0.96-1.16 (1.01) | 0.96-1.06 (1.00) |
| Ice Lake (Xeon Platinum 8370C) | 2 | 0.97-1.15 (1.03) | 0.62-1.26 (0.91) | 0.62-1.09 (0.84) |

So `Auto` takes them from 256 bytes (`SIMD::ELEMENTWISE_AVX512_MIN`), and
only on a CPU with AVX-VNNI or AVX512-FP16:
- **Which CPUs.** Of these CPUs, Zen 5, Emerald Rapids and Granite Rapids
  have AVX-VNNI, and the Intel ones AVX512-FP16. Zen 4 and Ice Lake have
  neither.
- **Why AVX512-FP16 too.** Two Emerald Rapids runners in a later run reported
  no AVX-VNNI. That feature is in CPUID leaf 7, subleaf 1; AVX512-FP16 is in
  subleaf 0. Without that second feature, `Auto` ran AVX2 on those two
  runners.

**End to end.** The tool was built at the parent commit and at this one, and
each runner ran the two in turn five times under `Auto`. The twelve runners
were Zen 3 four times, Zen 4 three times, Zen 5 three times, and Emerald
Rapids and Granite Rapids once each. Each cell is the lowest to the highest
median of the old time per call over the new, over the ten operations, with
the median of those in parentheses:

| n | Zen 5 | Emerald Rapids | Granite Rapids |
| ---: | ---: | ---: | ---: |
| 64 | 0.90-1.54 (1.22) | 1.01-1.33 (1.15) | 1.01-1.38 (1.19) |
| 128 | 0.94-1.90 (1.52) | 0.99-1.49 (1.32) | 0.99-1.50 (1.33) |
| 256 | 1.19-1.86 (1.74) | 1.18-1.71 (1.48) | 1.14-1.56 (1.43) |
| 1,024 | 1.75-1.99 (1.89) | 1.49-1.78 (1.72) | 1.38-1.85 (1.55) |
| 4,096 | 0.95-2.07 (1.88) | 0.89-1.76 (1.24) | 0.93-1.64 (1.32) |
| 16,384 | 0.97-2.01 (1.01) | 0.99-1.27 (1.00) | 0.91-1.36 (0.96) |

- **From 256 bytes** on those three CPUs, the medians were 1.33-1.74x.
- **Below 256 bytes** they were 1.03-1.08x. These dispatchers now resolve
  with `CPU.resolve_wide_inline`, inlined where it is called. The run before
  that change, with `CPU.resolve_wide` as a call, read 0.96-0.97.
- **Zen 3 and Zen 4,** which run AVX2 as before: Zen 3 read 1.00-1.17 below
  256 bytes and 0.98-1.09 from it; Zen 4 read 0.96-1.19 at both.
- **Cells below 0.95:** 17 of 1,200. They are UInt8 `add` at 8 to 128 bytes
  on Zen 5, Granite Rapids and Emerald Rapids (0.88-0.95, 1 ns or less), and
  on the two Intel CPUs Float32, Float64 and Int64 operations of 16 KiB or
  more per operand (0.89-0.94).
- **Code placement.** UInt16 `greater_mask`, whose kernel did not change,
  read a median 1.08-1.14 per CPU, so differences of about 10% here include
  code placement.

## x86-64 Track 1's other elementwise kernels on `stream_loops` (`tools/benchmark-elementwise.cr`)

The one-resolve change above left most of Track 1's other AVX2 kernels in
the old shape:
- they took slices;
- they ran one vector per asm statement in a Crystal loop, and some rebuilt a
  constant for every vector;
- they finished through sub-slices.

`abs_bits` on Float32, one AND per vector, took 1.4-2.5x as long as `add`
at 256 elements on the runners below.

**What changed.** These kernels now run on one macro, `stream_loops`
(`AVX2/numeric.cr`):
- **The loop shape:** each kernel takes the pointers and the length behind an
  inlined slice wrapper, and runs its loops in one asm statement: four
  vectors a step, then one, then half of one.
- **The body:** the kernel's own instructions, as a template whose registers
  the macro assigns, so each vector of a step has its own.
- **Constants:** built once, before the loops.

The operations converted:
- Float: `abs_bits`, `negate_bits`, `copy_sign_bits`, `sqrt`, `min_num` and
  `max_num`.
- Integer arithmetic: the 32-bit `min`, `max` and `mul`, 16-bit `mul_high`,
  `abs_wrapping`, `negate_wrapping`, `average_ceil`, `average_floor` and
  `abs_diff`.
- Bitwise: `bit_not`, `bit_andnot` and `select_bits`.
- Range: `clamp`, and the 32-bit `add_saturating` and `sub_saturating`.
- Shifts: the uniform and per-lane shifts and the rotations.
- Masks: the 32-bit `equal_mask` and `greater_mask`, UInt8 `greater_mask`,
  and the fused `not_equal_mask` and `less_equal_mask` of 8- to 32-bit
  lanes.

`mul_widened`, `narrow_saturating` and `sum_widened` keep their kernels:
their inputs and outputs differ in width, or they reduce. The SSE2 kernels
are unchanged. The dispatchers now resolve once, as the ones above do.

**Folded loads.** A body that reads its second or third input once takes that
input as the instruction's memory operand (`%M`, `%N`) instead of loading it
first. Both shapes of `mul_high` and `bit_andnot` were built into one binary
and called directly under `AVX2` on twelve runners: Zen 3 and Zen 5 four
times each, Zen 4 three times, Ice Lake once. From 256 to 4,096 elements the
folded shape ran:
- 0.98-1.30x as fast on Zen 3, 4 and 5;
- 0.93-1.09x as fast on Ice Lake.

In a first end-to-end run without folding, those two operations read
0.79-1.03 against the parent at 1,024 and 4,096 elements on Zen, with 27 of
36 cells below 0.95. Folded, they read 0.86-1.06, with 10 of 32 below 0.95.

**End to end.** The tool's `GROUP=more` set times twenty of these operations.
It was built at the parent commit and at this one, and each of twelve
runners ran the two builds in turn five times under `Auto`:
- Zen 3 three times;
- Granite Rapids three times;
- Zen 5 three times;
- Zen 4 twice;
- Emerald Rapids once.

The runs placed the destinations two ways: as allocated, and moved 8
elements (`OFFSET=8`). `GROUP=core`'s eleven operations were timed in the
same jobs. Their code did not change, so they are the control.

Each cell is the lowest to the highest median, over the operations and
runners, of the old time per call over the new, with the median of those
medians:

| n | converted | median | moved 8, median | unchanged (control) | median |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 0.88-1.39 | 1.09 | 1.08 | 0.92-1.23 | 1.00 |
| 8 | 0.89-1.52 | 1.13 | 1.14 | 0.94-1.32 | 1.00 |
| 16 | 0.95-1.52 | 1.18 | 1.18 | 0.95-1.08 | 1.00 |
| 32 | 0.95-1.70 | 1.20 | 1.21 | 0.95-1.14 | 1.00 |
| 64 | 0.98-1.93 | 1.21 | 1.22 | 0.95-1.11 | 1.00 |
| 128 | 0.97-2.26 | 1.25 | 1.26 | 0.91-1.11 | 1.00 |
| 256 | 0.94-2.63 | 1.26 | 1.26 | 0.96-1.07 | 1.00 |
| 1,024 | 0.88-2.59 | 1.26 | 1.28 | 0.94-1.07 | 1.00 |
| 4,096 | 0.86-2.59 | 1.09 | 1.11 | 0.89-1.11 | 1.00 |
| 16,384 | 0.89-1.88 | 1.01 | 1.02 | 0.85-1.17 | 1.00 |

- **The largest gains** came where the old kernel rebuilt a constant for
  every vector, or where the body is one instruction. From 256 to 4,096
  elements, the median over the runners was:
  - 2.00x for `abs_wrapping` (up to 2.59x);
  - 1.89x for `abs_bits` (up to 2.55x);
  - 1.73x for `average_ceil`;
  - 1.71x for `negate_bits`;
  - 1.49x for `negate_wrapping`;
  - 1.41x for 32-bit `min` and `mul`.
- **`sqrt`** reads 0.97-1.02 from 64 elements, where the square-root unit
  bounds it.
- **Below 0.95:** 57 of the 2,400 converted cells (46 with the destinations
  moved), against 20 of the 1,320 control cells.
- **Below 0.90:** 13 converted cells at either placement, all on Zen,
  against 2 control cells. As allocated, they were:
  - `mul_high` at 4,096 elements on the three Zen 3 runners (0.86-0.87);
  - `not_equal_mask` (UInt32) at 1,024 on the three Zen 5 runners
    (0.88-0.89);
  - per-lane `shift_left` (UInt32) at 4 elements on the three Zen 3 runners
    (0.88), and `abs_diff` (UInt8) at 8 on one Zen 5 runner (0.89; 0.87-0.89
    on three with the destinations moved). At those lengths `Auto` runs
    Scalar code, so only the dispatcher changed;
  - single cells for `negate_bits` (Float64) and `abs_wrapping` at 16,384
    on Zen 5, and the uniform `shift_left` (UInt32) at 4,096 on Zen 4.

## NEON elementwise kernels on `neon_loops` (`tools/benchmark-elementwise.cr`)

NEON's elementwise kernels had the shape the x86 ones had before the two
sections above:
- they took slices;
- they ran one vector a step;
- they finished the last 1 to 15 bytes through `Scalar` or a Crystal loop.

**What changed.** They now run on one macro, `neon_loops`
(`backends/ARM/NEON.cr`), the counterpart of x86's `stream_loops`:
- **Over 64 bytes:** four vectors a step (`ldp`/`stp`), then two and one by
  the bits of what is left. The last 16 bytes are loaded before anything is
  stored, and stored last, over the end of what came before.
- **16 to 64 bytes:** two vectors up to 32 bytes, else four, one of them at
  the last 16 bytes. All are loaded before any is stored, with no branch
  between them.
- **Below 16 bytes:** `Scalar`, as before. `Auto` runs `Scalar` there.

Every element is computed from the inputs as they were before the call. An
element written twice gets the same value both times, and `dst` may still be
`a` or `b`. From 16 bytes nothing runs after the asm statement.

The operations converted:
- `add` and `sub`, the float and 16-bit `mul`, and `div`;
- the bitwise operations, `bit_not` and `bit_andnot`;
- saturating `add` and `sub`, and the 8- to 32-bit `min` and `max`;
- the comparison masks, the fused `not_equal_mask` and `less_equal_mask`
  included;
- `average_ceil`, `average_floor` and `abs_diff`;
- `abs_wrapping` and `negate_wrapping`;
- `clamp`, `min_num`, `max_num`, `select_bits`, `lookup16_zero` and `xor!`.

**Two shapes measured and dropped.**
- **Post-indexed loads and stores**, each pointer advanced by its `ldp` or
  `stp`. Called directly in one binary on Neoverse V3, from 256 bytes:
  - two-input kernels ran 0.81-0.84 of the old loop;
  - three-input kernels ran 0.75-0.90;
  - loads at offsets, with one `add` per pointer, ran 1.00-1.08 and
    0.98-1.01.

  On N2, two-input kernels gained 1.01-1.06 with writeback and 1.04-1.14
  without. The four-register `ld1`/`st1` lost on the M1: 0.93-1.11 for two
  inputs, against 1.24-1.44.
- **A loop, then bit tests for what was left, then a scalar tail.** On one
  V3 runner, Float32 `add` at 16 bytes, called directly, took 1.81 ns,
  against the old loop's 0.94 ns: the cost was the taken branches. Two
  vectors with no branch between them took 1.25 ns.

**End to end.** The tool was built at the parent commit and at this one, and
the two builds were run in turn:
- five times on ten of CI's arm64 runners: Neoverse N2 six times, Neoverse V3
  twice, Apple M1 (virtual) twice;
- seven times on the M5 Pro (Crystal 1.22.1, LLVM 23.1.4).

Each run timed `GROUP=core`, `GROUP=more`, and the eleven `core` operations
at odd lengths. Each cell is the median, over the rounds, of each round's
old time per call over the new. The table gives the median over the
operations converted and, for N2 and V3, the lowest. The seven operations
that run `Scalar` on AArch64 are the control (`mul_high`, 32-bit `mul`, the
two shifts, `abs_bits`, `negate_bits` and `sqrt`):

| n | N2 | lowest | V3 | lowest | M1 | M5 Pro |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 1.04 | 0.92 | 1.06 | 0.92 | 1.02 | 1.03 |
| 8 | 1.05 | 0.98 | 1.04 | 0.92 | 1.03 | 1.04 |
| 16 | 1.11 | 0.94 | 1.14 | 0.92 | 1.10 | 1.08 |
| 32 | 1.12 | 0.99 | 1.21 | 0.99 | 1.08 | 1.12 |
| 64 | 1.13 | 0.99 | 1.30 | 1.00 | 1.14 | 1.33 |
| 128 | 1.14 | 1.02 | 1.30 | 0.99 | 1.16 | 1.35 |
| 256 | 1.16 | 1.02 | 1.20 | 1.00 | 1.20 | 1.38 |
| 1,024 | 1.13 | 0.98 | 1.06 | 1.00 | 1.42 | 1.45 |
| 4,096 | 1.12 | 0.98 | 1.03 | 1.00 | 1.39 | 1.38 |
| 16,384 | 1.04 | 0.98 | 1.02 | 1.00 | 1.26 | 1.33 |

- **Odd lengths**, where the old kernels ran a scalar tail. Medians of the
  eleven operations at 5, 7, 15, 25, 100 and 1,000 elements:
  - N2: 1.22, 1.41, 2.10, 2.19, 1.32 and 1.15;
  - V3: 1.17, 1.41, 1.95, 2.19, 1.41 and 1.07;
  - M5 Pro: 1.17, 1.34, 2.07, 2.11, 1.47 and 1.54.
- **The most:** `abs_wrapping` and `negate_wrapping`, from 256 to 4,096
  elements: 2.06x and 2.01x on the M5 Pro, 1.45x and 1.39x on V3, 1.30x and
  1.36x on N2.
- **The least:**
  - `min_num` and `max_num`, twelve instructions a vector, so loads are not
    their limit: 1.04 on N2 and V3, 0.99 on the M5 Pro;
  - the three-input `clamp` and `select_bits`: 1.00 and 1.08 on N2, 1.01
    and 1.01 on V3, 1.03 and 1.12 on the M5 Pro.
- **Below 0.95:** 30 of N2's 1,440 cells (none of its 420 control cells),
  and 20 of V3's 480 (11 of its 140 control cells). None was below 0.90.
  The lowest, at 0.92, were:
  - on V3, `bit_andnot` at 16 bytes and Float32 `mul` at 4 elements;
  - on N2, `min_num` at 4 elements.
- **The M1 runners are virtual and noisy.** Their control cells read
  0.71-2.76, so their column gives medians only.
- **The M5 Pro** ran `clamp` at 4,096 elements at one of two speeds from
  round to round: 153-170 ns or 252-266 ns. At the same speed the new build
  was faster (153 against 166-170 ns, 252-255 against 264-266), but four of
  the seven rounds paired a fast old run with a slow new one, so the cell
  reads 0.67. Every other cell read 0.91 or more.

## `SIMD.sum`: a fixed-order float sum (`tools/benchmark-floating-point-sum.cr`)

`SIMD.sum(input)` sums a `Float32` or `Float64` slice in the order the
compiler's `sum_float` fixes. Element `i` goes to partial sum `p[i % B]`,
where `B = 128 / sizeof(T)` is the lane count (32 for `Float32`, 16 for
`Float64`). The partials are then folded pairwise. Under the default
floating-point environment, non-NaN results agree bit for bit across
backends. NaN signs and payloads can differ.

Each handwritten vector kernel works in three steps.

- **Whole blocks.** It keeps the 128 bytes of partials in registers: four YMM
  on AVX2, eight XMM or NEON registers otherwise.
- **The tail.** It adds the elements after the last whole block as one more
  block padded with +0.0. AVX2 reads them with masked loads; SSE2 and NEON
  read them from a copy.
- **The fold.** It folds the partials in registers.

Each partial is one chain of additions, so the loop runs at one block per
addition latency, whatever the register width. That is why AVX-512 has no
kernel here: two ZMM chains per block run no faster than four YMM ones.

**Against `Slice#sum`.** `tools/benchmark-floating-point-sum.cr` timed two things on each
of ten CI runners, three times:
- Crystal's `Slice#sum`, which adds left to right and so waits for each
  addition before the next;
- `SIMD.sum` under each backend and under `Auto`.

Each cell below is `Slice#sum`'s time over `Auto`'s. A runner's value is the
median of its three runs, and the range is over the CPU's runners. The Apple
M5 Pro row is the local machine, NEON, the median of two runs.

Float32:

| CPU | runners | 8 | 16 | 64 | 256 | 1,024 | 16,384 | 262,144 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Zen 3 (EPYC 7763) | 2 | 0.5 | 1.1 | 7.6 | 21.5-22.3 | 31.2 | 23.9-24.0 | 17.9-18.3 |
| Zen 4 (EPYC 9V74) | 3 | 0.7 | 1.2 | 8.6 | 24.0-24.7 | 33.3-33.5 | 23.9-24.0 | 19.8-21.2 |
| Zen 5 (EPYC 9V45) | 3 | 0.4-0.5 | 0.9-1.3 | 4.9-5.0 | 17.2-17.5 | 26.7-27.2 | 23.6 | 19.1-20.2 |
| Emerald Rapids (Xeon Platinum 8573C) | 1 | 0.9 | 1.4 | 4.7 | 15.9 | 22.3 | 20.6 | 20.6 |
| Granite Rapids (Xeon 6975P-C) | 1 | 0.5 | 1.2 | 6.2 | 16.5 | 17.7 | 20.6 | 20.6 |
| Apple M5 Pro | 1 | 0.2 | 0.5 | 3.1 | 8.3 | 18.1 | 22.8 | 17.1 |

Float64:

| CPU | runners | 8 | 16 | 64 | 256 | 1,024 | 16,384 | 262,144 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Zen 3 (EPYC 7763) | 2 | 0.6 | 1.4 | 7.2-7.3 | 14.1 | 15.9-16.0 | 12.0 | 9.0-9.2 |
| Zen 4 (EPYC 9V74) | 3 | 0.7 | 1.3 | 7.2-7.3 | 14.9-15.1 | 16.6 | 12.0 | 10.1-10.2 |
| Zen 5 (EPYC 9V45) | 3 | 0.6-0.7 | 0.8-1.3 | 4.8-4.9 | 10.5-10.6 | 13.9-14.2 | 11.8-12.1 | 6.9-7.1 |
| Emerald Rapids (Xeon Platinum 8573C) | 1 | 0.8 | 1.7 | 4.0 | 9.9 | 11.0 | 10.4 | 5.0 |
| Granite Rapids (Xeon 6975P-C) | 1 | 0.8 | 1.5 | 4.5 | 9.8 | 11.0 | 10.4 | 5.1 |
| Apple M5 Pro | 1 | 0.2 | 0.8 | 2.2 | 5.2 | 9.3 | 11.7 | 7.5 |

- **From 64 elements, `SIMD.sum` is the faster one everywhere.** At 1,024
  elements it is 17.7-33.5x as fast for Float32 and 9.3-16.6x for Float64.
- **At 8 elements, `Slice#sum` is faster.** `Auto` takes 2.9-5.1 ns there on
  x86 and 3.3-3.8 ns on the M5. Even with no other work, the fold is five
  dependent additions (four for Float64).
- **On the M5, inputs under one block cost more.** At 8 and 16 Float32
  elements `Auto` takes 3.8 ns, against 1.9 ns at 32. Under one block, the
  tail is first copied into the padded block; at 32 there is no tail.

**AVX2 against SSE2.** For each CPU, the AVX2 kernel's advantage over the
SSE2 kernel (SSE2's time over AVX2's) was:
- at 256 and 1,024 elements, 1.4-1.9x for Float32 and 1.5-2.0x for Float64;
- beyond that, where the input no longer fits in L1, 1.0-1.9x.

Both kernels have the same chain bound, one block per addition latency.
SSE2, though, issues eight loads and eight additions per block, against
AVX2's four additions with their loads folded in, so it reaches the issue
limit first.

### Generated NEON float sums

The float compiler used to advance a shared index after each of eight NEON
vectors. It now addresses each vector at a fixed byte offset and advances
each slice pointer once per block. The eight vectors of partial sums and
the order of the final fold stay the same.

Median nanoseconds per call on an Apple M5 Pro, Crystal 1.22.3 with LLVM
23.1.7. Both builds used the same `tools/benchmark-floating-point-sum.cr` with
`--release --no-debug` and `LENS=32,1024,1031,65536`. The table summarizes
12 paired runs with alternating build order. Each run checks the result
against the scalar implementation and reports the median of seven batches.

| Type | Elements | `sum_float` at `d5dc058` | `sum_float` now | `SIMD.sum` Auto |
| --- | ---: | ---: | ---: | ---: |
| Float32 | 32 | 4.1 | 3.9 | 2.3 |
| Float32 | 1,024 | 61.2 | 31.2 | 32.6 |
| Float32 | 1,031 | 64.0 | 34.0 | 34.3 |
| Float32 | 65,536 | 4,005.8 | 2,355.9 | 2,537.9 |
| Float64 | 32 | 4.7 | 4.1 | 2.9 |
| Float64 | 1,024 | 123.6 | 61.0 | 61.6 |
| Float64 | 1,031 | 124.9 | 63.0 | 47.6 |
| Float64 | 65,536 | 8,140.1 | 4,712.1 | 5,128.5 |

At 1,024 elements the generated loop takes about as long as `SIMD.sum`.
The hand-written sum is still faster at 32 elements and for the Float64
case with seven elements left over. These timings cover this CPU and
compiler build only.

## SME2 float dot products (`dot_f32`, `dot_f64`, `tools/benchmark-floating-point-dot-SME2.cr`)

`SIMD::ARM::SME::Distances.dot_f32` and `dot_f64` run the 8-bit dots' SME2
loop with `fmla`: four vectors of each input a step into one of eight ZA
vector groups in turn, then one predicated step at a time, then one
reduction.

Measured on the M5 Pro in three runs at a load average of about 5 (Homebrew
Crystal 1.22.1, LLVM 23.1.4, `--release`). `neon` is the library with
`SIMD::Backend::NEON` while SME2 is masked, so NEON's eight-accumulator
kernels, in ns per call; `SME2` is NEON's time over the SME2 kernel's, best
of five samples, so above 1 is faster. Lengths are bytes of each input:

| KiB | `dot_f32` neon, ns | SME2 | `dot_f64` neon, ns | SME2 |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 42 | 0.45 | 41-42 | 0.44-0.45 |
| 8 | 83-84 | 0.80-0.81 | 82-83 | 0.81-0.82 |
| 10 | 103-104 | 0.97-0.98 | 104-105 | 0.99 |
| 12 | 125-126 | 1.12-1.13 | 124-125 | 1.13-1.14 |
| 13 | 135-136 | 1.14-1.17 | 135 | 1.14-1.19 |
| 14 | 145-146 | 1.24-1.26 | 145-146 | 1.26-1.28 |
| 15 | 156-157 | 1.26-1.30 | 156 | 1.28-1.32 |
| 16 | 164 | 1.36-1.38 | 166-168 | 1.39-1.42 |
| 24 | 245-246 | 1.76-1.78 | 250 | 1.82-1.87 |
| 32 | 326-329 | 2.12-2.18 | 332 | 2.12-2.23 |
| 64 | 655-660 | 2.91-2.99 | 668-669 | 2.89-3.10 |
| 256 | 3,820-3,853 | 5.99-6.26 | 3,803-3,833 | 6.05-6.10 |
| 1,024 | 16,620-16,776 | 7.25-7.81 | 16,536-16,621 | 6.93-7.53 |
| 2,048 | 35,321-35,559 | 5.56-7.68 | 34,892-35,656 | 5.65-7.84 |
| 4,096 | 74,762-76,007 | 5.64-7.10 | 73,713-75,363 | 4.89-5.84 |
| 16,384 | 315,848-323,852 | 1.25-1.40 | 310,947-319,178 | 1.32-1.41 |
| 39.1 | 399-402 | 2.26-2.35 | 405 | 2.28-2.40 |
| 390.6 | 5,808-5,825 | 5.98-6.27 | 5,799-5,822 | 6.10-6.57 |

- **Floor:** SME2 matched NEON at 10 KiB (0.97-0.99), ran 1.12-1.14x as
  fast at 12 KiB and 1.24-1.28x at 14 KiB. `Auto` takes it from 14 KiB of
  each input (`DOT_F32_SME2_MIN`, 3,584 elements, and `DOT_F64_SME2_MIN`,
  1,792), the first length measured where it gained 1.2x, the gain at
  which the 8-bit dots' floor was set. At 4 KiB the SME2 kernel took about
  93 ns, NEON 42. Explicit `NEON` still runs it at every nonempty length.
- **Gains:** 2.1-2.2x at 32 KiB, 2.9-3.1x at 64 KiB, 5.6-7.8x from 256 KiB
  to 2 MiB, 4.9-7.1x at 4 MiB and 1.25-1.41x at 16 MiB.
- **`l2_squared` stays on NEON.** A scratch spike that subtracts the
  inputs in streaming mode before each `fmla` took 1.5-3.2x NEON's time
  below 64 KiB, matched it from 256 KiB to 1 MiB (0.96-1.07x as fast) and
  gained 1.18-1.24x only from 4 MiB, in two runs.

## x86-64 float dot and L2: more accumulators

The x86-64 `dot_f32`, `dot_f64`, `l2_squared_f32` and `l2_squared_f64`
kernels (SSE2, AVX2 with and without FMA, AVX-512 with FMA) read two vectors
of each input a step into two accumulators, so each add waited for the one
before it into the same register, as NEON's did. From 1 KiB of each input
they now read eight vectors a step into eight accumulators with AVX2 and
FMA, and four into four on the other tiers, add them into two, and finish
with the old loop. Below 1 KiB the new loops measured up to 18% slower
(SSE2 on Ice Lake at 8 `Float64` elements), so the old loop runs there.
With AVX2 and FMA, eight ran 1.02-1.15x as fast as four on Emerald Rapids
and Granite Rapids from 256 to 4,096 elements (geometric means per length)
and 0.98-1.06x on AMD; with AVX-512 and plain AVX2 they were never more than
4% faster than four, and often slower.

One job per runner timed the library's two-accumulator kernels against the
new ones in one process, alternating, best of five samples each (a scratch
tool on `bench/x86-float-acc`; runs 48648911187, three attempts, and
48650905303). A cell is the old time over the new, the lowest and highest
across the four operations and that CPU's jobs, at lengths in elements of
1 KiB or more. `Auto` runs `avx512_fma` on the AVX-512 CPUs here and
`avx2_fma` on Zen 3 and Coffee Lake; the other tiers run under explicit
backends.

| CPU (jobs) | tier | 128 | 256 | 512 | 1,024 | 4,096 | 16,384 | 65,536 | 262,144 | 1,048,576 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Zen 3 (EPYC 7763) (5) | avx2_fma | 1.12-1.28 | 1.21-1.27 | 1.18-1.57 | 1.47-1.76 | 1.00-1.85 | 0.98-1.00 | 0.97-1.02 | 0.85-1.33 | 0.98-1.03 |
| Zen 3 (EPYC 7763) (5) | avx2 | 1.05-1.13 | 1.01-1.14 | 1.03-1.27 | 1.17-1.38 | 1.00-1.44 | 0.99-1.00 | 0.91-1.04 | 0.99-1.02 | 0.99-1.02 |
| Zen 3 (EPYC 7763) (5) | sse2 | 1.09-1.17 | 1.06-1.31 | 1.21-1.38 | 1.32-1.43 | 1.21-1.47 | 1.20-1.35 | 0.99-1.28 | 0.99-1.19 | 0.97-1.20 |
| Zen 4 (EPYC 9V74) (9) | avx512_fma | 0.99-1.01 | 0.98-1.22 | 0.99-1.07 | 0.99-1.03 | 0.99-1.03 | 1.00-1.00 | 1.00-1.01 | 0.99-1.01 | 0.98-1.02 |
| Zen 4 (EPYC 9V74) (9) | avx2_fma | 1.09-1.27 | 1.14-1.37 | 1.18-1.54 | 1.45-1.74 | 1.00-1.78 | 1.00-1.01 | 0.96-1.00 | 0.95-0.99 | 0.93-1.00 |
| Zen 4 (EPYC 9V74) (9) | avx2 | 1.03-1.08 | 1.01-1.16 | 0.99-1.25 | 1.14-1.36 | 1.00-1.42 | 0.99-1.01 | 0.96-1.04 | 0.98-1.03 | 0.97-1.04 |
| Zen 4 (EPYC 9V74) (9) | sse2 | 1.07-1.18 | 1.05-1.28 | 1.08-1.36 | 1.30-1.43 | 1.27-1.44 | 1.25-1.37 | 1.10-1.37 | 1.17-1.31 | 1.17-1.31 |
| Zen 5 (EPYC 9V45) (2) | avx512_fma | 1.00-1.02 | 0.99-1.05 | 1.00-1.11 | 1.05-1.37 | 0.98-1.55 | 0.97-1.01 | 0.97-1.16 | 0.95-1.01 | 0.92-1.01 |
| Zen 5 (EPYC 9V45) (2) | avx2_fma | 1.01-1.11 | 1.00-1.18 | 1.01-1.44 | 1.19-1.74 | 1.68-1.93 | 1.43-1.97 | 1.20-1.93 | 0.99-1.07 | 0.97-1.10 |
| Zen 5 (EPYC 9V45) (2) | avx2 | 1.02-1.08 | 0.98-1.15 | 0.99-1.20 | 1.00-1.22 | 1.00-1.14 | 0.98-1.14 | 0.96-1.01 | 0.97-1.01 | 0.94-1.03 |
| Zen 5 (EPYC 9V45) (2) | sse2 | 1.00-1.02 | 1.00-1.03 | 1.00-1.12 | 1.00-1.03 | 0.99-1.02 | 1.00-1.01 | 1.00-1.01 | 1.00-1.00 | 1.00-1.07 |
| Ice Lake (Xeon 8370C) (1) | avx512_fma | 1.01-1.02 | 0.97-1.01 | 0.94-1.04 | 1.01-1.05 | 0.91-1.09 | 0.95-1.00 | 1.00-1.01 | 0.98-1.00 | 1.00-1.00 |
| Ice Lake (Xeon 8370C) (1) | avx2_fma | 1.09-1.15 | 1.03-1.29 | 1.10-1.42 | 1.34-1.64 | 0.90-1.80 | 0.94-0.96 | 0.95-0.96 | 1.01-1.01 | 1.01-1.01 |
| Ice Lake (Xeon 8370C) (1) | avx2 | 1.04-1.14 | 1.03-1.23 | 1.06-1.41 | 1.17-1.62 | 0.95-1.75 | 0.97-0.99 | 0.96-0.99 | 1.01-1.01 | 1.01-1.01 |
| Ice Lake (Xeon 8370C) (1) | sse2 | 1.11-1.33 | 1.06-1.49 | 1.18-1.73 | 1.26-1.87 | 0.97-1.89 | 0.97-0.98 | 0.96-0.97 | 0.99-1.00 | 1.00-1.00 |
| Emerald Rapids (Xeon 8573C) (1) | avx512_fma | 1.04-1.04 | 1.02-1.16 | 1.09-1.25 | 1.20-1.41 | 1.00-1.66 | 0.99-1.02 | 1.00-1.01 | 0.99-1.01 | 1.00-1.00 |
| Emerald Rapids (Xeon 8573C) (1) | avx2_fma | 1.07-1.18 | 1.16-1.36 | 1.41-1.73 | 1.54-2.02 | 1.23-2.29 | 1.25-1.49 | 1.28-1.54 | 1.00-1.08 | 1.00-1.01 |
| Emerald Rapids (Xeon 8573C) (1) | avx2 | 0.98-0.98 | 0.98-1.03 | 0.99-1.00 | 0.98-1.03 | 0.99-1.06 | 0.99-1.00 | 0.99-1.00 | 1.00-1.01 | 1.00-1.00 |
| Emerald Rapids (Xeon 8573C) (1) | sse2 | 1.06-1.16 | 0.99-1.19 | 0.99-1.18 | 1.01-1.21 | 0.99-1.22 | 0.99-1.03 | 0.99-1.03 | 1.00-1.01 | 0.99-1.01 |
| Granite Rapids (Xeon 6975P-C) (2) | avx512_fma | 1.02-1.08 | 1.00-1.15 | 1.09-1.24 | 1.12-1.40 | 0.99-1.61 | 0.99-1.01 | 0.98-1.01 | 0.99-1.02 | 1.00-1.00 |
| Granite Rapids (Xeon 6975P-C) (2) | avx2_fma | 1.17-1.29 | 1.15-1.67 | 1.44-1.87 | 1.71-2.12 | 1.24-2.36 | 1.26-1.60 | 1.28-1.61 | 1.00-1.50 | 1.00-1.00 |
| Granite Rapids (Xeon 6975P-C) (2) | avx2 | 0.98-0.99 | 0.98-1.07 | 0.98-1.30 | 0.98-1.14 | 0.98-1.04 | 1.00-1.03 | 1.00-1.02 | 1.00-1.02 | 1.00-1.00 |
| Granite Rapids (Xeon 6975P-C) (2) | sse2 | 1.05-1.28 | 0.97-1.57 | 1.06-1.37 | 1.03-1.23 | 0.99-1.28 | 0.99-1.03 | 0.99-1.03 | 1.00-1.01 | 1.00-1.00 |
| Coffee Lake (Core i7-8700B) (2) | avx2_fma | 1.21-1.31 | 1.09-1.25 | 0.96-1.51 | 1.25-1.78 | 1.00-1.71 | 0.85-1.06 | 0.99-1.14 | 1.03-1.56 | 0.96-1.13 |
| Coffee Lake (Core i7-8700B) (2) | avx2 | 1.03-1.37 | 0.78-1.15 | 0.88-1.38 | 1.10-1.67 | 0.95-1.80 | 0.95-1.30 | 0.97-1.20 | 0.70-1.20 | 0.93-1.18 |
| Coffee Lake (Core i7-8700B) (2) | sse2 | 1.07-1.44 | 1.08-1.73 | 1.12-1.85 | 1.01-2.63 | 0.90-1.80 | 0.38-3.92 | 0.82-1.17 | 0.91-1.16 | 0.93-1.08 |

- **Where `Auto` gains.** With AVX2 and FMA, Zen 3 ran 1.18-1.76x as fast
  from 256 to 1,024 elements, up to 1.85x at 4,096, and Coffee Lake
  1.25-1.78x at 1,024. With AVX-512, Zen 5, Emerald Rapids and Granite
  Rapids ran 1.05-1.41x as fast at 1,024 elements and up to 1.55-1.66x at
  4,096 (`Float32`).
- **Where it does not.** AVX-512 on Zen 4 read 0.98-1.22 and on Ice Lake
  0.91-1.09, its one job's lowest cells at 4,096 `Float64` elements.
- **Past the L1 data cache.** From 16,384 elements the AVX-512 cells read
  0.92-1.16. AVX2 with FMA kept gaining to 65,536 on Zen 5, Emerald Rapids
  and Granite Rapids (1.20-1.97) and read 0.93-1.07 elsewhere, apart from
  two outliers on Zen 3 at 262,144 (0.85 and 1.33; its other 18 cells
  there read 0.98-1.07).
- **Coffee Lake** is a `macos-15-intel` VM and its cells are noisy: at
  lengths where both kernels run the same loop, the comparison read
  0.60-1.35.

## x86-64 cosine: twelve accumulators, and gemv's last rows

The SSE2 cosine kernels kept one accumulator for each of the three sums
(`a·b`, `a·a`, `b·b`) and the AVX2 kernels, with and without FMA, two, so
each add waited for the one before it, as NEON's did. From 128
elements they now read four vectors of each input a step into twelve
accumulators, add them into the kernel's own and finish with the old loop.
gemv's one-row kernels, which run the rows after the last four (every row
when m is below four), kept one accumulator; from 128 columns those rows
now run the distances' dot kernels instead (four or eight accumulators from
1 KiB, from the x86 dot and L2 section above).

One job per runner timed the library kernels against the new ones in one
process, alternating, best of five samples each (a scratch tool on
`bench/x86-gemv-cos`, run 48661379678, eight jobs). A cell is the old time
over the new, the lowest and highest across `Float32`, `Float64` and that
CPU's jobs. `Auto` runs `avx512_fma` on the AVX-512 CPUs here and `avx2_fma`
on Zen 3 and Coffee Lake; the other tiers run under explicit backends.

Cosine, by length in elements:

| CPU (jobs) | tier | 128 | 256 | 512 | 1,024 | 4,096 | 16,384 | 65,536 | 262,144 | 1,048,576 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Zen 3 (EPYC 7763) (1) | avx2_fma | 0.99-1.61 | 1.12-1.83 | 1.19-1.97 | 1.27-2.08 | 1.02-2.14 | 1.02-2.17 | 1.01-2.16 | 0.99-1.99 | 1.00-1.93 |
| Zen 3 (EPYC 7763) (1) | avx2 | 1.00-1.27 | 1.05-1.29 | 1.22-1.31 | 1.31-1.32 | 1.01-1.32 | 1.01-1.32 | 1.00-1.32 | 1.00-1.31 | 1.00-1.31 |
| Zen 3 (EPYC 7763) (1) | sse2 | 1.10-1.38 | 1.14-1.61 | 1.17-1.72 | 1.18-1.77 | 1.19-1.78 | 1.19-1.83 | 1.19-1.71 | 1.19-1.72 | 1.19-1.71 |
| Zen 5 (EPYC 9V45) (2) | avx2_fma | 1.21-1.43 | 1.27-1.44 | 1.30-1.41 | 1.33-1.41 | 1.32-1.40 | 1.34-1.39 | 1.14-1.39 | 1.01-1.38 | 1.05-1.36 |
| Zen 5 (EPYC 9V45) (2) | avx2 | 0.99-1.10 | 0.99-1.12 | 1.00-1.14 | 1.00-1.15 | 1.03-1.16 | 1.00-1.16 | 1.01-1.17 | 1.00-1.39 | 1.00-1.17 |
| Zen 5 (EPYC 9V45) (2) | sse2 | 1.03-1.14 | 1.06-1.18 | 1.08-1.21 | 1.09-1.19 | 1.09-1.24 | 1.10-1.24 | 1.11-1.28 | 1.10-1.24 | 1.10-1.22 |
| Granite Rapids (Xeon 6975P-C) (2) | avx2_fma | 1.06-1.15 | 1.09-1.21 | 1.05-1.33 | 1.02-1.34 | 1.01-1.27 | 1.00-1.27 | 1.00-1.29 | 1.00-1.03 | 1.00-1.02 |
| Granite Rapids (Xeon 6975P-C) (2) | avx2 | 0.97-1.18 | 1.04-1.22 | 1.01-1.20 | 1.01-1.22 | 1.03-1.22 | 1.10-1.22 | 1.10-1.22 | 1.00-1.15 | 1.00-1.08 |
| Granite Rapids (Xeon 6975P-C) (2) | sse2 | 1.11-1.26 | 1.08-1.24 | 1.09-1.24 | 1.11-1.24 | 1.12-1.24 | 1.12-1.24 | 1.12-1.24 | 1.00-1.22 | 1.00-1.14 |
| Ice Lake (Xeon 8370C) (1) | avx2_fma | 1.05-1.10 | 1.08-1.19 | 1.04-1.25 | 1.02-1.31 | 1.00-1.01 | 1.00-1.01 | 0.99-1.00 | 1.01-1.02 | 1.00-1.02 |
| Ice Lake (Xeon 8370C) (1) | avx2 | 0.97-1.01 | 0.99-1.01 | 0.99-1.01 | 0.99-1.00 | 1.00-1.00 | 1.00-1.01 | 1.00-1.00 | 1.00-1.01 | 1.00-1.01 |
| Ice Lake (Xeon 8370C) (1) | sse2 | 0.99-1.11 | 0.99-1.22 | 1.01-1.29 | 1.00-1.31 | 1.00-1.33 | 1.00-1.33 | 1.00-1.34 | 1.01-1.10 | 1.01-1.12 |
| Coffee Lake (i7-8700B) (2) | avx2_fma | 1.06-1.39 | 1.06-1.20 | 0.98-2.82 | 1.02-1.41 | 0.94-1.08 | 1.01-1.33 | 1.00-1.09 | 1.03-1.23 | 0.89-1.13 |
| Coffee Lake (i7-8700B) (2) | avx2 | 0.91-1.16 | 0.98-1.05 | 0.99-1.09 | 1.00-1.06 | 0.91-1.09 | 0.99-1.10 | 0.75-1.05 | 0.97-1.12 | 1.01-1.67 |
| Coffee Lake (i7-8700B) (2) | sse2 | 1.04-1.20 | 1.03-1.50 | 1.03-1.31 | 1.03-1.30 | 1.02-1.29 | 1.00-1.23 | 1.09-1.18 | 1.05-1.23 | 1.01-1.26 |

gemv's rows after the last four, by columns (the distances' dot against
gemv's one-row dot):

| CPU (jobs) | tier | 128 | 256 | 512 | 1,024 | 4,096 | 16,384 | 65,536 | 262,144 | 1,048,576 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Zen 3 (EPYC 7763) (1) | avx2_fma | 1.59-1.94 | 1.95-2.15 | 2.13-2.50 | 2.85-3.36 | 1.93-3.67 | 1.98-1.99 | 1.19-1.95 | 1.18-1.20 | 1.19-1.19 |
| Zen 3 (EPYC 7763) (1) | avx2 | 1.09-1.57 | 1.50-1.59 | 1.52-2.18 | 2.09-2.55 | 1.47-2.73 | 1.49-1.49 | 1.00-1.36 | 1.00-1.00 | 1.00-1.00 |
| Zen 3 (EPYC 7763) (1) | sse2 | 1.40-1.58 | 1.47-2.09 | 2.05-2.50 | 2.47-2.75 | 2.63-2.82 | 2.67-2.68 | 1.73-2.51 | 1.72-1.77 | 1.67-1.77 |
| Zen 5 (EPYC 9V45) (2) | avx512_fma | 1.00-1.04 | 1.21-1.46 | 1.59-1.87 | 2.20-2.35 | 1.37-3.23 | 1.42-1.47 | 1.15-1.92 | 0.96-1.03 | 0.99-1.08 |
| Zen 5 (EPYC 9V45) (2) | avx2_fma | 1.34-1.52 | 1.70-2.27 | 2.29-2.52 | 2.65-2.97 | 3.58-3.67 | 2.92-2.95 | 2.26-3.29 | 1.55-1.87 | 1.53-1.74 |
| Zen 5 (EPYC 9V45) (2) | avx2 | 1.02-1.06 | 1.14-1.21 | 1.24-1.39 | 1.39-1.57 | 1.67-1.80 | 1.66-1.72 | 1.10-1.76 | 0.99-1.01 | 1.01-1.05 |
| Zen 5 (EPYC 9V45) (2) | sse2 | 1.17-1.26 | 1.31-1.40 | 1.43-1.63 | 1.64-1.82 | 1.88-1.93 | 1.95-1.98 | 1.86-1.99 | 1.63-1.64 | 1.50-1.58 |
| Granite Rapids (Xeon 6975P-C) (2) | avx512_fma | 1.28-1.30 | 1.38-1.58 | 1.55-2.13 | 2.00-2.28 | 1.42-2.86 | 1.50-1.53 | 1.54-1.55 | 1.00-1.03 | 1.00-1.00 |
| Granite Rapids (Xeon 6975P-C) (2) | avx2_fma | 1.69-1.79 | 2.06-2.43 | 2.36-3.22 | 3.26-3.88 | 2.43-4.48 | 2.48-2.54 | 2.55-2.56 | 1.00-1.40 | 1.00-1.00 |
| Granite Rapids (Xeon 6975P-C) (2) | avx2 | 1.05-1.17 | 1.14-1.51 | 1.29-1.48 | 1.47-1.66 | 1.26-1.78 | 1.27-1.29 | 1.27-1.29 | 1.00-1.17 | 1.00-1.00 |
| Granite Rapids (Xeon 6975P-C) (2) | sse2 | 1.15-1.81 | 1.61-1.92 | 1.77-2.11 | 2.11-2.32 | 1.60-2.49 | 1.43-1.44 | 1.44-1.45 | 1.00-1.41 | 1.00-1.00 |
| Ice Lake (Xeon 8370C) (1) | avx512_fma | 1.07-1.07 | 1.21-1.26 | 1.30-1.42 | 1.31-1.43 | 1.37-1.72 | 1.40-1.41 | 1.08-1.43 | 1.00-1.00 | 1.00-1.00 |
| Ice Lake (Xeon 8370C) (1) | avx2_fma | 1.34-1.62 | 1.56-2.08 | 2.00-2.45 | 2.39-3.15 | 1.75-3.46 | 1.79-1.81 | 1.55-1.82 | 0.99-1.00 | 1.00-1.00 |
| Ice Lake (Xeon 8370C) (1) | avx2 | 1.18-1.53 | 1.58-1.84 | 1.72-2.36 | 2.28-3.00 | 1.85-3.29 | 1.88-1.88 | 1.88-1.88 | 1.00-1.00 | 0.99-1.00 |
| Ice Lake (Xeon 8370C) (1) | sse2 | 1.39-2.11 | 1.94-2.57 | 2.45-3.27 | 3.17-3.58 | 1.93-3.71 | 1.94-1.95 | 1.93-1.93 | 1.14-1.15 | 1.14-1.15 |
| Coffee Lake (i7-8700B) (2) | avx2_fma | 1.04-1.63 | 1.41-1.89 | 1.73-2.63 | 2.54-3.26 | 1.68-3.18 | 1.26-1.67 | 1.03-1.16 | 1.01-1.19 | 0.96-1.12 |
| Coffee Lake (i7-8700B) (2) | avx2 | 1.15-1.69 | 1.27-1.90 | 1.64-2.43 | 2.18-2.79 | 1.61-2.97 | 1.26-1.59 | 1.07-1.25 | 0.95-1.18 | 0.99-1.15 |
| Coffee Lake (i7-8700B) (2) | sse2 | 1.66-2.06 | 1.85-2.68 | 2.09-3.00 | 2.11-3.21 | 1.58-3.26 | 1.55-1.86 | 1.35-1.65 | 1.26-1.52 | 1.07-1.29 |

- **Cosine below 128 elements:** the twelve-accumulator loops lost up to
  33% at 8 to 100 elements (SSE2 `Float64` at 8 on Coffee Lake read 0.67),
  so the old loops run there.
- **AVX-512 cosine keeps its loop:** twelve accumulators read 0.92-1.03
  for `Float32` and 0.83-1.31 for `Float64` from 128 elements, and 24 read
  0.82-1.29; both lost up to 24% from 32 to 256 elements.
- **gemv's 4-row kernels are unchanged on x86:** two accumulators per row
  ran 1.13-1.58x as fast with AVX2 and FMA (0.79-1.48x on Coffee Lake),
  and 1.00-1.49x with AVX-512, at 4 x 256 to 4 x 1,024, where A stays in
  L1; from 64 x 256 they read 0.86-1.16 on every tier (0.79-1.52 on Coffee
  Lake). On the M5 Pro the same
  change still gained 1.3-1.5x at 256 x 1,024.
- **gemv's last rows below 128 columns:** old over new was 0.60-2.03 from
  8 to 100 columns, lowest with AVX2 on Coffee Lake at 8 and 16 (0.60-0.69),
  so the one-row kernels run there.
- **Coffee Lake:** its two jobs varied most, as before: for AVX2 and FMA
  `Float32` cosine at 512 elements one read 0.98 and the other 2.82.

## x86-64 `Auto` routing: byte dots and sparse-lane graphs (`tools/benchmark-automatic-routing.cr`)

Measured on GitHub's `ubuntu-latest` runners through `.github/workflows/benchmark.yml`
(2026-12-09; the runner CPU varies by job). Every column of a table comes from one
build on one machine; ns per call, median of five samples. Each kernel was checked
against the scalar projection first.

**UInt8 `dot_widen`, `vnni: true`.** `Auto` ran SSE2 below 32 elements; the
AVX512-VNNI kernel (one masked block) is flat at about 4 ns. `Auto` now runs it from 21.

| n | Xeon 6973P SSE2 | Xeon 6973P AVX512-VNNI | EPYC 9V74 SSE2 | EPYC 9V74 AVX512-VNNI |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 1.9 | 3.7 | 2.2 | 4.1 |
| 20 | 4.2 | 4.5 | 3.8 | 4.0 |
| 21 | 5.2 | 3.9 | 4.4 | 4.0 |
| 24 | 6.2 | 4.0 | 6.6 | 4.0 |
| 28 | 9.6 | 3.7 | 9.0 | 4.0 |
| 31 | 9.9 | 3.7 | 9.8 | 4.0 |
| 32 | 3.1 | 3.7 | 3.3 | 4.1 |

Int8 (`rt_dot_i8`) measured the same way: AVX512-VNNI 4.2-4.3 ns (Xeon) and
4.4-4.9 ns (EPYC) from 16 to 48 elements, SSE2 4.5-9.7 and 4.1-10.6 ns from 20 to 31.

**Sparse-lane graphs** (one lane of each 2- or 4-lane interleaved source) ran the
scalar projection under `Auto`, and on AVX-512 hosts a count or search took the
AVX-512 kernel from 6 elements. EPYC 9V74 (AVX-512), 128 and 4,096 elements:

| graph | 128: scalar | 128: AVX2 | 128: AVX-512 | 4,096: scalar | 4,096: AVX2 | 4,096: AVX-512 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| one byte of four, counted | 38.6 | 13.5 | 16.8 | 1130.2 | 309.0 | 287.1 |
| one UInt16 of four, counted | 38.4 | 23.9 | 34.5 | 1143.7 | 620.9 | 599.9 |
| one UInt32 of two, searched | 94.1 | 20.0 | 44.4 | 3354.8 | 573.7 | 649.6 |
| one UInt64 of two, counted | 45.1 | 62.5 | 48.5 | 1354.9 | 1962.2 | 1253.7 |
| one byte of four plus a plain source, stored | 48.3 | 14.6 | 18.7 | 1619.1 | 281.0 | 293.8 |
| one UInt16 of two, stored | 13.6 | 12.3 | 18.9 | 390.3 | 258.9 | 283.5 |
| a plain UInt16 plus one UInt16 of four, stored | 51.0 | 26.2 | 30.1 | 1668.2 | 567.7 | 611.3 |
| one UInt32 of two, stored | 14.3 | 20.7 | 28.1 | 437.9 | 539.2 | 620.6 |
| one UInt64 of two, stored | 21.8 | 36.7 | 41.7 | 849.9 | 1079.2 | 1142.3 |

`Auto` now runs the AVX2 kernel from 32 elements for 8- and 16-bit graphs that
store or count/search and for 32-bit graphs that count/search, on AVX2 and
AVX-512 hosts alike. The UInt64 count can take AVX-512 with POPCNT from
two elements. The UInt32 and UInt64 stores use the scalar projection.
The AVX2-only EPYC 7763 agreed. Counting one byte of four at 4,096
elements took 1,283 ns with scalar and 356 ns with AVX2.
Inlined into `Auto`, the projection of one UInt16 of two took 1,623 ns at 4,096
elements on this CPU, 4x the same method called alone. After the change `Auto` took
260 ns there.

## x86-64 on CI runners (`examples/benchmark.cr`, `tools/benchmark-versus-autovectorization.cr`)

These numbers come from GitHub's `ubuntu-latest` runners, not the machine
above: run 48157011541, from the `scratch/x86-bench` branch (commit
`5c3f77b`), which never lands. Each job built both programs in release
with Crystal 1.22.3 (LLVM 22.1.3) and ran them three times. Each cell is
the median of the three runs, and each run reports a median of five samples.

The runners are 4-vCPU VMs on shared hosts. At 1 KiB and above, a cell's
three runs spanned 1-3% at the median. At the 90th percentile they spanned
9-11% on Zen 4 and 22% on the Xeon. Smaller cells move more: on the Xeon one
`Auto` cell measured 8.2 ns in one run and 12.2 ns in the other two. Read
only large ratios.

| Field | Zen 4 | Granite Rapids |
| --- | --- | --- |
| CPU | AMD EPYC 9V74 (Azure) | Intel Xeon 6975P-C (AWS) |
| ISA detected | AVX2, FMA, AVX-512 with VNNI, VBMI2, BITALG/VPOPCNTDQ, BF16, GFNI, VPCLMULQDQ; no AVX-VNNI, no AVX512-FP16 | the same plus AVX-VNNI and AVX512-FP16 |
| L1 data cache | 32 KiB | 48 KiB |
| OS | Linux 7.0 (Azure kernel) | Linux 7.0 (AWS kernel) |
| Crystal | 1.22.3, LLVM 22.1.3 | 1.22.3, LLVM 22.1.3 |

Four jobs drew three Zen 4 VMs and one Granite Rapids. Two of the Zen 4 VMs
agreed within 1% at the median cell, and the tables show one of them. The
third reported a Zen 3 feature set: no AVX-512, no GFNI, but VPCLMULQDQ. Its
hypervisor masks those features, because `SIMD::CPU` reads GFNI straight
from CPUID. Each column is an explicit backend, except `Auto`; ns per call,
lower is better.

### Byte search and counting

| CPU | Buffer | Op | Auto | Scalar | SSE2 | SSE41 | AVX2 | AVX512 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Zen 4 | 15 B | find last | 7.8 | 10.2 | 11.2 | 11.5 | 12.8 | 12.6 |
| Zen 4 | 15 B | count | 12.0 | 14.2 | 21.8 | 22.1 | 16.4 | 16.2 |
| Zen 4 | 64 B | find last | 8.4 | 23.6 | 11.6 | 10.7 | 10.5 | 10.4 |
| Zen 4 | 64 B | count | 7.0 | 45.9 | 10.0 | 10.3 | 10.0 | 9.8 |
| Zen 4 | 1 KiB | find last | 17.4 | 292.0 | 62.9 | 63.6 | 19.8 | 19.8 |
| Zen 4 | 1 KiB | count | 14.5 | 570.0 | 104.8 | 104.2 | 17.3 | 17.1 |
| Zen 4 | 1 MiB | find last | 17,962 | 287,212 | 64,382 | 64,292 | 17,923 | 17,930 |
| Zen 4 | 1 MiB | count | 14,135 | 573,063 | 105,382 | 105,261 | 14,245 | 14,082 |
| Xeon | 15 B | find last | 9.4 | 10.9 | 10.9 | 11.2 | 11.7 | 11.8 |
| Xeon | 15 B | count | 7.7 | 10.8 | 25.5 | 16.9 | 9.8 | 9.7 |
| Xeon | 64 B | find last | 6.1 | 30.5 | 7.5 | 7.3 | 7.8 | 7.9 |
| Xeon | 64 B | count | 5.4 | 37.5 | 8.8 | 8.8 | 6.3 | 6.5 |
| Xeon | 1 KiB | find last | 24.4 | 281.4 | 83.8 | 83.4 | 16.7 | 15.8 |
| Xeon | 1 KiB | count | 16.6 | 412.2 | 92.5 | 93.9 | 15.0 | 17.9 |
| Xeon | 1 MiB | find last | 13,133 | 273,300 | 73,162 | 73,144 | 13,098 | 13,091 |
| Xeon | 1 MiB | count | 13,486 | 409,052 | 91,452 | 91,746 | 13,953 | 14,889 |

### 8-bit dot products and GEMV

| CPU | Size | Op | Auto | Scalar | SSE2 | SSE41 | AVX2 | AVX512 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Zen 4 | 64 | `dot_u8_i8` | 11.1 | 13.2 | 12.2 | 11.3 | 11.6 | 10.9 |
| Zen 4 | 1 Ki | `dot_u8_i8` | 12.2 | 167.0 | 77.7 | 78.8 | 27.4 | 12.3 |
| Zen 4 | 1 Mi | `dot_u8_i8` | 21,576 | 161,200 | 71,981 | 72,282 | 24,823 | 21,592 |
| Zen 4 | 64 | `dot_i8_i8` | 12.2 | 14.9 | 12.5 | 12.2 | 12.4 | 11.8 |
| Zen 4 | 1 Ki | `dot_i8_i8` | 16.3 | 200.4 | 78.3 | 79.8 | 28.2 | 16.5 |
| Zen 4 | 1 Mi | `dot_i8_i8` | 21,628 | 196,527 | 72,233 | 72,144 | 24,710 | 21,577 |
| Zen 4 | 64 x 64 | `gemv_u8_i8_i32` | 111.6 | 500.2 | 221.8 | 222.0 | 141.5 | 110.9 |
| Zen 4 | 64 x 1,024 | `gemv_u8_i8_i32` | 593.0 | 6,782 | 2,354 | 2,356 | 1,285 | 594.3 |
| Zen 4 | 64 x 16,384 | `gemv_u8_i8_i32` | 12,922 | 109,397 | 37,314 | 37,433 | 19,969 | 12,804 |
| Xeon | 64 | `dot_u8_i8` | 5.3 | 11.2 | 9.6 | 10.6 | 6.5 | 6.4 |
| Xeon | 1 Ki | `dot_u8_i8` | 12.2 | 171.1 | 69.4 | 68.6 | 12.0 | 9.1 |
| Xeon | 1 Mi | `dot_u8_i8` | 32,142 | 172,804 | 67,396 | 66,920 | 30,698 | 28,322 |
| Xeon | 64 | `dot_i8_i8` | 7.6 | 12.7 | 9.9 | 10.0 | 6.9 | 7.8 |
| Xeon | 1 Ki | `dot_i8_i8` | 13.5 | 184.0 | 77.5 | 78.9 | 17.5 | 13.9 |
| Xeon | 1 Mi | `dot_i8_i8` | 30,908 | 186,949 | 76,214 | 76,298 | 35,900 | 30,157 |
| Xeon | 64 x 64 | `gemv_u8_i8_i32` | 104.7 | 505.5 | 207.0 | 207.9 | 104.3 | 104.3 |
| Xeon | 64 x 1,024 | `gemv_u8_i8_i32` | 452.7 | 7,324 | 2,747 | 2,727 | 613.4 | 459.9 |
| Xeon | 64 x 16,384 | `gemv_u8_i8_i32` | 7,945 | 117,205 | 42,493 | 42,414 | 10,723 | 7,442 |

Historical `tools/benchmark-versus-autovectorization.cr` ratios (plain loop time divided by
SIMD time, medians of three runs). The old `add_u8` loop also computed a
widening sum. Exclude that column from kernel decisions. The two `dot_f32`
paths use different accumulation precision.

| CPU | Elements | `count_byte` | `add_u8` | `dot_f32` |
| --- | ---: | ---: | ---: | ---: |
| Zen 4 | 4,096 | 28.1x | 33.5x | 21.0x |
| Zen 4 | 1,048,576 | 25.5x | 15.2x | 10.0x |
| Xeon | 4,096 | 23.7x | 26.1x | 20.7x |
| Xeon | 1,048,576 | 25.8x | 4.5x | 2.3x |

What these show:

- **The vector kernels win by 15-33x from 1 KiB.** At 1 KiB, the AVX2
  kernels run `count` 27-33x faster than `Scalar` and `find last` 15-17x.
  SSE2 runs them 3.4-5.4x faster. At 1 MiB AVX2 and AVX-512 stream at
  59-80 GB/s.
- **AVX-512 added nothing to byte search at this revision. [Later kernels](#avx-512-byte-scans-find_byte-count_byte-first_non_ascii-first_mismatch) did.** From 64 B up, `AVX512` and `AVX2`
  are within 2% of each other on Zen 4. On the Xeon they are within 20%,
  in either direction.
- **AVX512-VNNI is where AVX-512 pays.** On Zen 4, which has no AVX-VNNI,
  `AVX2` runs the widening `vpmaddubsw` kernels. There `AVX512` is 2.2x as
  fast for `dot_u8_i8` at 1 Ki elements and for gemv at 64 x 1,024, and 1.7x
  for `dot_i8_i8`. On the Xeon, `AVX2` is already AVX-VNNI, and `AVX512` is
  1.3x as fast.
- **At 1 Mi elements the dot products run at memory speed.** Their two
  operands are 2 MiB. On Zen 4, `AVX512` and `Auto` are equal there, and
  `AVX2` is within 15%.
- **Below 64 elements `Auto` ran the scalar loop on these CPUs.** In this
  run the AVX512-VNNI kernels started at 64 elements. On the Xeon, explicit
  `AVX2` (AVX-VNNI, which starts at 32) took 0.69-0.84 of `Auto`'s time at
  32-47 elements in every run. A masked block now starts `Auto` at 16 (next
  section).
- **At 15 bytes `Auto` beat every explicit backend for byte search**,
  explicit `Scalar` included: by 1.5-2.4 ns over the fastest of them on both CPUs. The difference is
  in the dispatch path, not the kernel; it has not been investigated.

### The last `len % 64` bytes, and inputs below 64: one masked block

The AVX512-VNNI dot kernels stop at `len & ~63`, and `Auto` started them at
64 bytes. So the last 1-63 bytes, or a whole input below 64 bytes, ran as a
scalar loop. That loop cost more than the vector work: in run 48157011541
above, `Auto` took 17.7 ns for a 127-element `dot_u8_i8` on the Xeon and
7.9 ns at 128. Now, once 16 or more bytes are left, one 64-byte block
finishes them: `vmovdqu8` loads it under a `k` mask of the bytes left, which
zeroes the rest, and AVX-512 suppresses faults on the bytes masked off. Fewer
than 16 bytes still run the scalar loop.

Run 48173014644, from the `scratch/x86-bench` branch, compared four builds;
the branch never lands. Each job ran the builds alternately seven times, and
each cell is the median of the seven runs; each run reports a median of
seven samples. The jobs drew two Xeon 6975P-C, two AMD EPYC 9V45 (Zen 5),
one EPYC 9V74 (Zen 4) and one EPYC 7763 (Zen 3, without AVX-512). Each ratio
is `Auto`'s time after over before, from one job per CPU; the second Xeon
agreed within 0.07, the second Zen 5 within 0.16.

| Length | Bytes past the last 64-byte block | Xeon `dot_u8_i8` | Xeon `dot_i8_i8` | Zen 5 `dot_u8_i8` | Zen 5 `dot_i8_i8` | Zen 4 `dot_u8_i8` | Zen 4 `dot_i8_i8` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 16 | 0.73 | 0.73 | 0.85 | 0.91 | 0.85 | 0.80 |
| 31 | 31 | 0.56 | 0.45 | 0.67 | 0.57 | 0.63 | 0.59 |
| 48 | 48 | 0.51 | 0.47 | 0.54 | 0.57 | 0.67 | 0.60 |
| 63 | 63 | 0.41 | 0.35 | 0.47 | 0.37 | 0.47 | 0.46 |
| 64 | 0 | 1.00 | 1.11 | 0.85 | 0.96 | 1.00 | 1.10 |
| 65 | 1 | 1.12 | 1.11 | 1.21 | 1.02 | 1.07 | 1.00 |
| 79 | 15 | 1.25 | 0.91 | 1.03 | 1.00 | 1.10 | 0.95 |
| 80 | 16 | 0.90 | 0.95 | 1.03 | 0.99 | 1.12 | 1.10 |
| 95 | 31 | 0.69 | 0.62 | 0.74 | 0.66 | 0.84 | 0.82 |
| 127 | 63 | 0.42 | 0.41 | 0.53 | 0.58 | 0.60 | 0.54 |
| 128 | 0 | 1.09 | 1.04 | 0.92 | 0.99 | 1.03 | 0.97 |
| 255 | 63 | 0.42 | 0.42 | 0.57 | 0.58 | 0.60 | 0.50 |
| 256 | 0 | 1.05 | 0.99 | 0.98 | 0.89 | 0.93 | 0.93 |
| 1000 | 40 | 0.63 | 0.69 | 0.70 | 0.67 | 0.74 | 0.66 |
| 1024 | 0 | 1.02 | 0.92 | 0.98 | 0.90 | 1.10 | 0.94 |

- **Below 64 bytes `Auto` takes 0.35-0.91 of its previous time.** One masked
  block costs about the same at every length from 16 to 63: 4.9-5.1 ns on
  the Xeon, where the scalar loop took 6.7-6.8 ns at 16 bytes and 12.1-14.2
  ns at 63. On the Xeon this also beats explicit AVX-VNNI, which took
  0.69-0.84 of the old `Auto` at 32-47 bytes in run 48157011541; the masked
  block took 0.54-0.62 at 32 and 40.
- **A remainder of 31 bytes or more takes 0.41-0.93.** At 16 bytes left the
  block about breaks even (0.90-1.12 at 80 and 144 bytes), which is why it
  starts there.
- **Multiples of 64, and remainders below 16, run the same instructions as
  before**, plus the compare of the bytes left against 16. They measured
  0.85-1.26, which is within this harness's code-placement noise:
  - On the Zen 3 runner, which has no AVX-512 and so runs none of this code,
    `Auto` moved 0.77-1.10 between the same builds.
  - At 65 and 79 bytes on the Xeon, a build that differed from this one only
    below 64 bytes measured 0.88-1.02.
  - So unchanged code measured up to 25% apart between builds whose
    layouts differ.
- **Two other designs were measured in the same run:**
  - A masked block for every remainder, from 1 byte, took 1.10-1.28 at 65
    bytes on all three CPUs. Below 16 bytes the scalar loop is cheaper.
  - The 16-byte floor without the block below 64 bytes matched this design
    above 64 bytes and left inputs below 64 to the scalar loop.

### `gemv_u8_i8_i32`'s last `k % 64` columns: one masked block per row

gemv's AVX512-VNNI kernels stop at `k & ~63` columns too. The columns left
ran as a scalar loop over four rows at a time, and below 64 columns `Auto`
ran only that loop. It costs more per column than the dot products' loop:
on the Xeon below, 15 columns left cost about 17 ns per four rows, one
masked block about 1.5 ns. Now a second form of the 4-row kernel ends with
one masked 64-byte block per row. `gemv_u8_i8_i32` picks it once per call:

- from 2 columns left after a 64-column block (`GEMV_MASKED_MIN`);
- from 16 columns below 64 (`DOT_MASKED_MIN`, as for the dot products).

The rows past the last multiple of four follow the dot products' rule.

Run 48176317140, also from `scratch/x86-bench`, drew an Intel Xeon Platinum
8573C (Emerald Rapids) and a Zen 4 with AVX512-VNNI, plus four controls
without AVX512-VNNI. It compared the code before this change with one that
started the block at 16 columns left. `Auto`, 64 rows, ns per call:

| `k` | Columns past the last 64-column block | Xeon 8573C before | after | Ratio | Zen 4 before | after | Ratio |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 16 | 199.2 | 134.7 | 0.68 | 173.9 | 119.8 | 0.69 |
| 31 | 31 | 341.9 | 133.9 | 0.39 | 295.2 | 126.0 | 0.43 |
| 48 | 48 | 490.2 | 133.8 | 0.27 | 377.8 | 122.5 | 0.32 |
| 63 | 63 | 636.8 | 134.0 | 0.21 | 554.7 | 124.1 | 0.22 |
| 64 | 0 | 117.6 | 118.3 | 1.01 | 107.9 | 109.7 | 1.02 |
| 80 | 16 | 383.7 | 142.3 | 0.37 | 259.8 | 143.6 | 0.55 |
| 95 | 31 | 601.9 | 146.9 | 0.24 | 470.5 | 154.3 | 0.33 |
| 127 | 63 | 872.9 | 144.9 | 0.17 | 666.8 | 159.2 | 0.24 |
| 128 | 0 | 129.2 | 129.3 | 1.00 | 134.0 | 136.6 | 1.02 |
| 255 | 63 | 959.3 | 178.6 | 0.19 | 782.8 | 221.6 | 0.28 |
| 256 | 0 | 154.4 | 155.9 | 1.01 | 165.4 | 171.3 | 1.04 |
| 1,000 | 40 | 1,321.3 | 892.8 | 0.68 | 1,116.8 | 728.8 | 0.65 |
| 1,024 | 0 | 502.0 | 507.6 | 1.01 | 595.3 | 593.0 | 1.00 |

Run 48177281067 drew five Zen 4 and one Zen 5. It compared starting the
block at 16 columns left with starting it at 1, so its ratios are the
block's time against the scalar loop's for the columns left:

| `k` | Columns past the last 64-column block | Zen 4 (5 jobs) | Zen 5 |
| ---: | ---: | ---: | ---: |
| 65 | 1 | 1.06-1.09 | 1.02 |
| 66 | 2 | 0.96-0.97 | 0.88 |
| 68 | 4 | 0.83-0.84 | 0.79 |
| 72 | 8 | 0.72-0.76 | 0.69 |
| 76 | 12 | 0.65 | 0.61 |
| 79 | 15 | 0.56 | 0.50 |
| 129 | 1 | 1.06-1.07 | 1.04 |
| 136 | 8 | 0.74-0.75 | 0.82 |

- **Below 64 columns `Auto` takes 0.21-0.69 of its previous time**, and
  0.17-0.68 with 16 or more columns left after the 64-column blocks. In
  the second run, on Zen 4 and Zen 5, a remainder from 2 to 15 columns
  took 0.50-0.97.
- **The block starts at 2 columns left.** With 1 column left it took
  1.02-1.09 of the scalar loop's time.
- **Below 64 columns it starts at 16.** The same run tried 8. At 8 columns
  the block took 0.92-1.06 of the scalar loop's time with 64 rows, where
  the scalar loop itself moved 0.91-1.00 between builds, and 1.09-1.25 with
  5 rows. At 12 it took 0.76-0.85 with 64 rows and 0.87-1.10 with 5.
- **Multiples of 64 run the plain kernel** and measured 1.00-1.04. On the
  control runners, code this change does not touch moved 0.98-1.08 between
  the same builds.
- **With 5 rows**, one 4-row block and one row through the dot products'
  path, `Auto` took 0.29-0.32 of its previous time at 63 columns and
  0.50-0.64 at 1,000.

### AVX-VNNI and AVX2 gemv: the last partial block, one overlapping block per row

Without AVX-512 the 4-row gemv kernels stop at `k & ~31` (AVX-VNNI) or
`k & ~15` (AVX2), and the columns left ran as the same scalar loop over four
rows. Now each kernel has a `_tail` form, picked once per call from 2
columns past the last full block (`GEMV_MASKED_MIN`). It adds one more block
per row that ends at column `k` and overlaps columns already summed. Their
`x` lanes are ANDed to zero with a 64-byte table (`GEMV_TAIL_MASK`), and
nothing past column `k` is read.

Run 48183060440 (`scratch/x86-bench`, never lands) compared the code before
and after, seven alternating runs per job. AVX2 ran natively on two Zen 3
jobs and, under `SIMD_DISABLE_FEATURES=avx512`, on two Zen 4 jobs.
AVX-VNNI ran under that mask on a Xeon 6973P-C and a Zen 5. `Auto`'s time
over 64 rows, after over before, one job per CPU:

| `k` | Columns past the last full block (AVX2, AVX-VNNI) | Zen 3 AVX2 | Zen 4 AVX2 | Xeon 6973P-C AVX-VNNI | Zen 5 AVX-VNNI |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 18 | 2, 18 | 0.84 | 0.83 | 1.00 | 1.01 |
| 24 | 8, 24 | 0.65 | 0.64 | 1.00 | 1.02 |
| 31 | 15, 31 | 0.45 | 0.44 | 1.00 | 1.01 |
| 32 | 0, 0 | 1.02 | 1.05 | 1.03 | 1.03 |
| 34 | 2, 2 | 0.88 | 0.84 | 0.90 | 0.83 |
| 40 | 8, 8 | 0.68 | 0.66 | 0.63 | 0.62 |
| 47 | 15, 15 | 0.48 | 0.47 | 0.43 | 0.40 |
| 48 | 0, 16 | 1.00 | 1.01 | 0.44 | 0.44 |
| 63 | 15, 31 | 0.52 | 0.52 | 0.28 | 0.31 |
| 64 | 0, 0 | 1.02 | 1.02 | 1.03 | 1.05 |
| 66 | 2, 2 | 0.90 | 0.91 | 0.87 | 0.82 |
| 72 | 8, 8 | 0.67 | 0.70 | 0.64 | 0.64 |
| 79 | 15, 15 | 0.53 | 0.54 | 0.43 | 0.44 |
| 80 | 0, 16 | 1.02 | 1.00 | 0.47 | 0.46 |
| 127 | 15, 31 | 0.60 | 0.59 | 0.28 | 0.36 |
| 128 | 0, 0 | 1.01 | 1.01 | 1.02 | 1.03 |
| 1,000 | 8, 8 | 0.95 | 0.95 | 0.91 | 0.96 |
| 1,024 | 0, 0 | 1.00 | 0.98 | 1.00 | 1.00 |

- **From 2 columns past a full block**, AVX2 took 0.44-0.95 of its
  previous time and AVX-VNNI 0.28-0.96 over 64 rows; with 5 rows,
  0.73-1.01 and 0.57-0.99. At 127 columns the Xeon went from 410.8 ns to
  116.0.
- **Multiples of the block run the plain kernels** and measured 0.98-1.05
  over 64 rows. On AVX-VNNI they sat at 1.02-1.05 on both CPUs, about
  0.15 ns per four rows. That is likely the per-block check that picks the
  form, which stays in the shared row loop. The untouched AVX-512 path
  measured 0.97-1.02 in the same jobs, apart from one 1.28 outlier. With 5
  rows, multiples measured 1.00-1.11, and the untouched path 0.94-1.11.
- **One column left runs the scalar loop as before** (0.97-1.06).
- **Below 32 columns AVX-VNNI CPUs still ran the scalar loop**, since the
  AVX-VNNI kernel starts at 32: 253.8 ns at 31 columns on the Xeon, where
  the AVX2 path took 0.44-0.45 of its old time. The next section covers
  the fix.

### AVX-VNNI CPUs: gemv from 16 to 31 columns runs the AVX2 kernels

`gemv_u8_i8_i32` selects its kernel set by CPU, and on a CPU with AVX-VNNI
but not AVX512-VNNI that set starts at 32 columns, so `Auto` ran the scalar
loop from 16 to 31. Now `Auto` steps down to the AVX2 set there, which
starts at one 16-column block and has the `_tail` form above. The check sits
in the AVX-VNNI branch of the selection, so other CPUs run the same
instructions as before. The dot products keep their floors: with AVX-VNNI
their AVX2 kernels took 1.03-1.13 of the scalar loop's time from 16 to 31
bytes on a Zen 5.

Run 48191327283 (`scratch/x86-bench`, never lands) compared the code before
and after on eight jobs: Zen 3, two Zen 4, two Zen 5, a Xeon 6973P-C
(Granite Rapids), a Xeon 8573C and a Xeon 8370C. Each ran seven alternating
rounds under no mask, `SIMD_DISABLE_FEATURES=avx512` and `avx512,avxvnni`.
AVX-VNNI is selected under the `avx512` mask on the Granite Rapids and Zen 5
jobs. `Auto`'s time after over before:

| `k` | Xeon 6973P-C, 64 rows | Zen 5, 64 rows | Xeon 6973P-C, 5 rows | Zen 5, 5 rows |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 0.68 | 0.59-0.60 | 0.85 | 0.87-0.89 |
| 20 | 0.66 | 0.58-0.59 | 0.82 | 0.88-0.89 |
| 24 | 0.57 | 0.50-0.51 | 0.81 | 0.83-0.84 |
| 31 | 0.45 | 0.40 | 0.70 | 0.73-0.74 |

- **At 31 columns** the Xeon went from 295.8 ns to 133.1 over 64 rows, and
  a Zen 5 from 205.3 to 83.1. At 32 columns, where AVX-VNNI runs, they took
  108.5 and 69.8.
- **Everything else measured 0.96-1.10 over 64 rows and 0.95-1.05 over 5**:
  the other CPUs, the other masks and the other column counts, 204 cells
  each. 195 of the 64-row cells were within 4%; the 1.10 was a Zen 4 cell
  where one of seven samples took 204 ns against about 140.
- **A first version measured 1.02-1.11 on 5-row calls at every column
  count** (run 48189325999). It added a parameter with a default value to
  the `@[NoInline]` traced selection, and gemv's untraced call left it out.
  Crystal routes such a call through a generated wrapper, and in an x86-64
  build LLVM inlined the wrapper, traced body included, into gemv, whose
  stack frame grew from 72 to 88 bytes. The selection helpers now take every
  argument explicitly.
- **Raising the AVX2 dot products' `Auto` floor from 16 to 32 bytes was
  measured and rejected.** Against each job's unchanged lengths it saved
  3-7% from 16 to 31 bytes on Zen 3 and Zen 5, 0-2% on Zen 4 and the Xeons
  6973P-C and 8573C, and cost about 5% on the Xeon 8370C (Ice Lake).
