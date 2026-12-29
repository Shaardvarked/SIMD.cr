# Why SIMD.cr now matches hand-written C

Until 24 December 2026, SIMD.cr was slower than hand-written NEON C at two jobs: finding the
first difference between two buffers, and finding any byte of a set. This page explains what
closed the gap and how we know.

**Two things made the difference, and neither is the assembly itself.**

- **The method.** SIMD.cr handles short inputs and leftover bytes better. When the same C got
  those methods, it came close.
- **Fewer instructions around the loop.** A search of 16 to 64 bytes spends about as much on
  checks and bookkeeping as on searching. A chip's fast cores hide that and its slower ones do
  not.

On most long inputs both sides do the same work and take the same time.

Everything here was measured on one Apple M5 Pro with Crystal 1.22.3 and LLVM 23.1.7. Times
are median ns per call on its six fastest cores, unless a section says otherwise.

## The result

The C is in [`tools/versus-C`](../tools/versus-C/). It uses NEON intrinsics and `-O3`. The files
that end in `-x86.c` are for x86-64, which has [its own section](#on-servers).

| Case | C | SIMD.cr | Ratio | Main reason |
| --- | ---: | ---: | ---: | --- |
| Set of 4, 15 bytes | 5.08 | 1.27 | 0.25 | [One vector for a short input](#1-short-inputs-take-one-vector) |
| `find_byte`, 12 bytes | 4.48 | 1.18 | 0.27 | The same |
| Set of 4, 24 bytes | 3.91 | 1.66 | 0.42 | [Overlapping last vector](#2-leftover-bytes-take-one-overlapping-vector) |
| Set of 4, 16 bytes | 2.13 | 1.42 | 0.67 | [Fewer instructions around the loop](#6-few-instructions-around-the-loop) |
| Set of 1, 8 KiB | 213 | 69 | 0.32 | [Knowing the set has one member](#3-a-set-knows-what-is-in-it) |
| Sets of 4 and 26, 8 KiB | 213 | 189 | 0.89 | [64 bytes per step](#4-long-searches-test-64-bytes-at-a-time) |
| First difference, 16 bytes | 1.36 | 1.01 | 0.74 | [No function call](#5-the-kernel-is-inlined) |
| First difference, 96 bytes | 2.89 | 2.24 | 0.75 | Overlapping vectors, and no function call |
| First difference, 3,200 bytes | 32.8 | 32.9 | 1.00 | Same work on both sides |
| 60 rows of 3,200 bytes | 47.4 | 47.2 | 1.00 | Limited by memory |
| First difference, 1 to 15 bytes, mixed | 1.49 | 1.47 | 0.99 | [Two overlapping words](#1-short-inputs-take-one-vector) on both sides |
| Equality, 1 to 15 bytes, mixed | 1.41 | 1.40 | 0.99 | The same |

A case counts as slower when SIMD.cr takes over 10% and 0.2 ns longer. Of the 123 cases from 16
bytes up, or in a set or byte search, none counts on the fast cores of the M5 Pro. On the slower
ones sets at 160 bytes are at the limit, 3 cycles behind. The 18 comparisons under 16 bytes came
later, on 25 December, against C that already has our method.
[Some of those are slower](#where-simdcr-is-still-slower).

In text that the CPU has not seen before, sets of three or more take up to 9% longer per match than the C,
and `find_byte` 5 to 10%. Sets of one are 8 to 16% ahead.
[Until 26 December sets were far behind there](#8-small-steps-before-large-ones).

## How the causes were separated

Two changes to the comparison isolate each cause:

- **Give the C our methods, one at a time.** `IDEAS=1` to `IDEAS=5` add them in order. If the
  C speeds up as much as SIMD.cr did, the method is the cause.
- **Take away our inlining.** `CALLED=1` puts SIMD.cr behind a function call, as C is.

| Case | C as it was | C with the method | SIMD.cr | SIMD.cr behind a call |
| --- | ---: | ---: | ---: | ---: |
| Set of 4, 15 bytes | 5.08 | 1.89 (`IDEAS=1`) | 1.27 | 1.66 |
| Set of 4, 24 bytes | 3.91 | 2.33 (`IDEAS=2`) | 1.66 | 2.13 |
| Set of 4, 1 to 31 bytes, mixed | 3.96 | 2.24 (`IDEAS=2`) | 2.04 | 2.39 |
| Set of 4, 8 KiB | 213 | 197 (`IDEAS=5`) | 189 | 189 |
| Set of 26, 8 KiB | 213 | 197 (`IDEAS=5`) | 189 | 189 |
| Set of 1, 8 KiB | 213 | 69 (`IDEAS=5`) | 69 | 70 |
| First difference, 16 bytes | 1.36 | 2.06 (`IDEAS=2`) | 1.01 | 1.54 |
| First difference, 96 bytes | 2.89 | 2.58 (`IDEAS=2`) | 2.24 | 2.77 |

**Counting instructions found the rest.** `CYCLES=1` prints cycles and instructions per call in
place of times, for each kind of core. macOS counts both for every process, without special
rights. Times had shown that the slower cores lost and could not show why.

## The causes

### 1. Short inputs take one vector

The C tests inputs under 16 bytes one byte at a time, so 15 bytes take 15 tests. SIMD.cr loads
8 bytes from the start and 8 from the end into one vector and tests them together. The two
halves overlap, which does no harm: the lower position is found first. From 4 to 7 bytes it
does the same with two 4-byte loads. `find_byte` works this way too.

SIMD.cr had the same byte loop before and still lost to the C, probably because it had more
dispatch code in front of it. This is the largest gain on this page.

`first_mismatch` and `equal_bytes?` use ordinary 8- and 4-byte words in place of a vector, except
where SVE or AVX-512 can load [exactly the bytes there are](#on-servers). One XOR shows which bits
differ, and the lowest of them is in the first differing byte. Comparing 15 equal bytes went from
5.2 ns to 1.0.

### 2. Leftover bytes take one overlapping vector

A 24-byte input is one full vector and 8 bytes over. The C handles those 8 one by one. SIMD.cr
moves the last vector back so that it ends at the input's end, and reads 8 bytes twice.

`first_mismatch` does the same with pairs of vectors up to 63 bytes. The C finishes with one
test and one branch per 16 bytes.

### 3. A set knows what is in it

The C receives a 32-byte bitmap and looks every byte up in it. `SIMD::Byte::Set` also stores
how many members it has, so above 128 bytes a set of one becomes a plain `find_byte`, which is
three times as fast.

It also knows when two 16-byte tables describe the set exactly. Each table entry has eight
bits, and the first eight members can take one each. Larger sets used to share bits, so every
candidate was checked again. Now all high halves of a byte that go with the same low halves
share one bit. `A` to `Z` needs two bits that way, and only a set with more than eight different
groups still needs the check. This took 11% off an 8 KiB search for `A` to `Z`.

### 4. Long searches test 64 bytes at a time

One test and branch per 64 bytes in place of four saved the C 7% at 8 KiB. **It has a cost:**
in the 8 KiB text that C took 10.2 ns per match, up from 8.5.

SIMD.cr is another 4% faster here than the C with the same step. We have not found out why.

### 5. The kernel is inlined

Crystal compiles the kernel into the caller's loop. C arrives as a compiled object, so every
search is a function call. Putting SIMD.cr behind a call added 0.2 to 0.5 ns to short searches.
That is most of its lead when comparing up to 96 bytes. On long inputs it does not matter.

Inlining can also hurt. The full `find_any_of` dispatcher was once inlined as well and slowed
its callers. Now only the usual NEON path is inlined, and the rest is a separate function.

**Code added for one length can slow every other length.** The first version of the short
comparison made `first_mismatch` too large for LLVM to inline, and rows of 16 bytes and more
took up to 3 cycles longer. `equal_bytes?` had been too large all along. Moving the rarely used
dispatch into its own function fixed the first and took 1 to 2.5 cycles off the second.

**A search that LLVM copies into one caller may be too large for several.** Until 28 December 2026 `find_byte` on Arm also held
the code for tracing and for other backends. The benchmark called it in one place, and LLVM copied all of it
there. In a program that calls it in several places LLVM kept one shared copy, which saved and restored five registers in
every search. With that code in its own function each caller gets the search itself:

| `find_byte`, called in several places | Time, or cycles on the M5 Pro |
| --- | ---: |
| Neoverse N2, up to 255 bytes | 0.74 to 0.92 |
| Neoverse V3, up to 128 bytes | 0.76 to 0.91 |
| M5 Pro, up to 128 bytes | 0.70 to 0.81 on the fast cores, 0.69 to 0.90 on the slower ones |

Since the same day `find_byte`, `find_any2` and `find_any_of` with a prepared set are marked `@[AlwaysInline]`, because LLVM still called them in a
program with four searches of each. A call takes about 80 instructions in its caller for `find_byte` on x86-64 and up to 260 for the others.

From 1,024 bytes up it makes no difference. **The cost** is for a program that calls it in one place: 4 to 16 bytes take up to 12% longer
on Neoverse, 0.1 to 0.2 ns, and up to 0.8 cycles longer on the M5 Pro.

### 6. Few instructions around the loop

After the changes above, SIMD.cr still lost 22 of the 117 cases on the M5 Pro's twelve slower
cores. Both kinds of core run the same instructions. On these short calls the fast ones
finish about ten per cycle and the slower ones about six, so there every extra instruction
costs time.

Cycles per call on a slower core:

| Case | C | Before | Now |
| --- | ---: | ---: | ---: |
| Set of 4, 16 bytes | 9.2 | 11.1 | 8.4 |
| Set of 4, 64 bytes | 13.8 | 17.2 | 13.6 |
| `find_byte`, 64 bytes | 9.5 | 11.5 | 9.7 |
| `find_byte`, 160 bytes | 15.6 | 17.7 | 15.6 |
| First difference, 16 bytes | 6.9 | 9.6 | 7.2 |
| First difference, 160 bytes | 12.7 | 13.9 | 13.8 |

A 16-byte set search went from 72 instructions to 55, loop overhead included:

- **A search that finds nothing now just leaves.** LLVM worked out the position first and then
  chose between it and `nil`, about ten instructions for nothing. An empty `asm` around the
  position stops that, because LLVM will not run `asm` ahead of the test
  (`found` in `src/SIMD/backends/ARM/NEON.cr`).
- **One check in place of several.** Every call tested the CPU's features and whether tracing
  was on, seven instructions. Both are now one value, `CPU.untraced_neon?`, which takes two.
- **Less bookkeeping in the kernel.** 33 to 64 bytes are one 64-byte step whose second half ends
  at the input's end. The common lengths come first and jump less.

All the NEON searches that stop at the first match now share one macro, `first_match`, so
`find_any2`, `find_any3`, byte ranges and byte classes gained as well. Text with many matches
gained most: `find_any2` and `find_any3` take about half the cycles there on the fast cores,
because the CPU can now go on before the position is known.

### 7. The load instruction was our own mistake

`first_mismatch` loaded 64 bytes with one four-register `ld1`. Clang writes `ldp` pairs for the
same C, and `ldp` is faster here when two inputs are read at once. Changing it took 11% off
long comparisons. Forcing `ld1` on the C (`CFLAGS=-DLD1`) made it 12% slower, 37.0 ns
against 32.9 at 3,200 bytes. For searches that read one input it made no difference.

### 8. Small steps before large ones

**A text that is searched again and again gives the wrong answer.** The CPU learns where its matches are and
guesses every branch right. The benchmark first had only a text of 8 KiB. A second one of 1 MiB was
meant to be too long to learn, but the M5 Pro knew it after a few passes: the first took 80 to 92 cycles
per match and later ones 44 to 48. Now every sample searches 256 KiB of its own, once.

That showed a gap that the other two had hidden. Sets of 3 to 26 members took 42 to 59% longer per
match than the C. A step of 64 bytes has two branches that the CPU can guess wrong: whether the step
has a match, and in which vector. The C tests one vector at a time and has one. In this text most matches
are less than 256 bytes away, so the large steps rarely paid.

Searches for two or more values then tested the first 512 bytes in steps of 32, each vector with a
branch of its own, and only after that took 64 at a time. On macOS it is 2,048 bytes since [the change below](#10-change-to-large-steps-late). Cycles per match, C / before / now:

| Case | Fast cores | Slower cores |
| --- | ---: | ---: |
| Set of 3 | 62 / 93 / 66 | 70 / 99 / 72 |
| Set of 4 | 57 / 90 / 61 | 62 / 95 / 64 |
| Set of 6 | 52 / 81 / 56 | 56 / 83 / 58 |
| Set of 26 | 61 / 93 / 66 | 69 / 100 / 72 |

`find_any2`, `find_any3` and byte ranges take 19 to 30% fewer cycles per match in the same text. A range
that matches every few bytes takes the same time as before.

**It has a cost.** A set search that finds nothing takes 10 to 19% more cycles at 160 and 256 bytes, 6 to 11%
at 1 KiB and 1 to 3% at 8 KiB. The other searches pay about the same number, 2 to 6 cycles up to 256 bytes,
which for a range is up to 38%. `find_byte` keeps the large steps, because small ones cost it up to 46% at
256 bytes and saved 12% in text.

### 9. Select the vector instead of branching to it

`find_byte` was still 4 to 7% behind the C in new text on the M5 Pro, although it ran fewer instructions. Timing texts whose
matches lie a set distance apart showed why: it lost about 6 cycles per match whether they were 30 bytes apart or 3,000. That
rules out the steps between matches. After a step with a match, the kernel tested one vector after the other, and
the CPU guessed one of those branches wrong in most searches. The C selects the position with `csel`. Now `find_byte` does too.
Cycles per match, C / before / now:

| Case | Fast cores | Slower cores |
| --- | ---: | ---: |
| New text, matches about 480 bytes apart | 89 / 94 / 85 | 97 / 101 / 92 |
| Matches 1 to 64 bytes apart | 33 / 39 / 32 | 34 / 40 / 32 |
| Matches 257 to 512 bytes apart | 83 / 90 / 80 | 91 / 95 / 87 |
| Matches 2,049 to 4,096 bytes apart | 266 / 271 / 259 | 327 / 332 / 330 |
| 8 KiB text, searched again and again | 40 / 35 / 38 | 57 / 46 / 54 |

On Neoverse N2 new text takes 0.93 of the time, which is 5% ahead of the C and not 2% behind. Matches 1 to 64 bytes apart take 0.88.

**It has a cost.** In a text that the CPU knows by heart, it guessed the position right and went on. Now it waits for it, which takes
11 to 24% longer on the fast cores and 17% on the slower ones. On N2 it takes 10% longer, and there that is 12% behind the C. Searches without a match take the same time. Searches for two or more
values gain nothing from the selection alone, as small steps already leave them one such branch.

### 10. Change to large steps late

Sets were still 16% behind the C on the M5 Pro where matches lie 513 to 1,024 bytes apart, just past the small steps. The CPU has to guess when
the small steps end, when the large steps end, and which vector has the match. The C has small steps only and guesses once. On macOS the small steps now go on for
2,048 bytes, and the vector is selected without a branch as in `find_byte`. Cycles for a set of 3, C / before / now:

| Case | Fast cores | Slower cores |
| --- | ---: | ---: |
| New text, matches about 160 bytes apart | 63 / 67 / 64 | 70 / 72 / 72 |
| Matches 257 to 512 bytes apart | 104 / 106 / 102 | 120 / 122 / 123 |
| Matches 513 to 1,024 bytes apart | 168 / 194 / 167 | 198 / 224 / 200 |
| Matches 1,025 to 2,048 bytes apart | 288 / 315 / 292 | 358 / 376 / 359 |
| Matches 2,049 to 4,096 bytes apart | 524 / 540 / 535 | 668 / 665 / 678 |
| 8 KiB text, searched again and again | 38 / 39 / 39 | 44 / 44 / 44 |
| 2 KiB without a match | 235 / 214 / 232 | 337 / 293 / 320 |
| 8 KiB without a match | 937 / 839 / 854 | 1,280 / 1,133 / 1,159 |

`find_any2` gains 16% at 513 to 1,024 bytes and 5% at 1,025 to 2,048.

**It has a cost.** Searches of 700 bytes to 2 KiB that find nothing take 2 to 12% longer, and of 8 KiB 2 to 5%. They stay ahead of the C. A change after 1,024 bytes costs less there,
but gains only 2% for sets at 1,025 to 2,048 bytes. After 4,096 bytes it gains no more, and 8 KiB takes 5 to 7% longer. Without small steps new text takes 22 to 27% longer.

**Arm servers still change after 512 bytes.** A set of 26 was 3 to 25% ahead of the C there before. With 2,048 bytes it took 0.93 to 0.96 of the time where matches lie 513 to 1,024
bytes apart, but on Neoverse N2 1.08 to 1.11 beyond that and up to 1.19 for 2 KiB without a match. Selecting the vector takes 0.97 to 1.00 for a set of 26, and
sets of 2 and 3 take 5% longer in texts of 16 to 64 bytes, at 0.69 of the C or less. `find_any2` and small sets use SVE2 for longer inputs and do not change.

## What did not help

- **Nibble tables alone.** They replace the 32-byte bitmap with two 16-byte tables and look
  like less work. In the C they changed nothing on long inputs and cost about 0.2 ns from 16 to
  32 bytes.
- **One test per 128 bytes in `first_mismatch`.** It was faster at 128 and 256 bytes and 0.5 ns
  slower when the difference came early.
- **Looking bytes up in the bitmap for large sets.** It took 9% off an 8 KiB miss and added 6 to
  10% when every match in a text was visited.
- **Finding the position in a 64-byte step without branches.** It looked better, as nothing can
  be mispredicted, and took 48 cycles per match in the 8 KiB text against 39. With branches the CPU
  guesses the position and goes on. Without them it has to wait for it. In text it has not seen
  before, sets took 2 to 5% fewer cycles that way, and [small steps](#8-small-steps-before-large-ones)
  save far more. `find_byte` has no small steps, and there [it does help](#9-select-the-vector-instead-of-branching-to-it).
- **One mask for all 64 bytes** in `find_byte`, made with `and` and three `addp`. It took 1 to 13% more cycles than the selection in new text.

## Where SIMD.cr is still slower

Never by more than about a nanosecond:

- **Comparing inputs of one fixed length under 16 bytes.** The C takes 0.7 to 1.2 ns and SIMD.cr
  up to 0.5 ns more, or 1 to 4 cycles on the slower cores. SIMD.cr also checks that both
  lengths are equal and not negative, and that tracing is off. When lengths vary the two are
  level on the fast cores, and SIMD.cr is about a cycle behind on the slower ones.
- **C that has every method** (`IDEAS=5`) wins at a set of one member and 160 bytes, 3.5 ns
  against 4.5. SIMD.cr took the full dispatcher there to reach `find_byte`. Now it goes straight there, in 14.6 cycles
  and not 17.6 on the fast cores, and has not been timed against this C since. Using the tables
  for longer inputs instead was slower on both kinds of core.
- **C that only reports which 16-byte block differs** wins at 16 and 128 bytes on the slower
  cores, and when the first byte of a long row differs, by about one cycle. SIMD.cr finds the
  exact byte.

One case moves across the 10% line from run to run, a long row whose first byte differs. `find_byte`
at 1,024 bytes did too, until its loop was aligned. The fast cores took 37 cycles when the loop began
at a multiple of 8 bytes and 41 at other addresses, which is half of all builds.

macOS cannot pin a program to a kind of core. Slower-core runs use background priority, and
`CYCLES=1` leaves out samples that moved between the two.

## On servers

On 26 December 2026 the same comparison ran on GitHub's servers, and SIMD.cr was slower than C in
many cases. The changes below followed. Which CPUs a run gets is up to GitHub, so some have no time from before.
"After" is from 28 December, on 24 machines. Every function of SIMD.cr and of the C started at the same place in its cache
line, at four places one after the other, and a second copy of SIMD.cr's code came out within 2%. The counts leave out
[text that is new to the CPU](#where-the-time-goes-in-text). For Neoverse they also leave out two cases of `find_byte` on each CPU, which
[a change of that day](#5-the-kernel-is-inlined) closed.

**Differences between versions in x86-64 comparisons from before 28 December 2026 can be position alone.** Those runs were meant to time each version at four
positions in memory, but an alignment inside a kernel put every comparison after it back at one position, and at another one in each version.
The same instructions came out up to 43% slower that way. Byte searches had two positions of the four, and all functions on Arm had
all four. The entries on [`first_mismatch` for Zen 5](#on-servers) are from after the correction.

| CPU | Cases slower than C, before | After | Time after / before |
| --- | ---: | ---: | ---: |
| Zen 3 (EPYC 7763) | 69 to 70 of 148 | 8 | 0.73 |
| Zen 4 (EPYC 9V74) | | 2 of 148 | |
| Zen 5 (EPYC 9V45) | 55 of 148 | 1 | 0.74 |
| Emerald Rapids (Xeon 8573C) | 84 of 148 | 1 | 0.75 |
| Granite Rapids (Xeon 6975P) | | 4 of 148 | |
| Ice Lake (Xeon 8370C) | 91 of 148 | 3 | 0.72 |
| Neoverse N2 | 48 to 49 of 135 | 3 | 0.90 to 0.94 |
| Neoverse V3 | | 1 of 135 | |

The last column is the median over all cases, from 26 December. Each time was first divided by the C's in the same run,
because two machines with the same CPU can differ in speed by a sixth. Some times in ns, C / before / after:

| Case | Zen 3 | Zen 5 | Emerald Rapids | Neoverse N2 |
| --- | ---: | ---: | ---: | ---: |
| `equal_bytes?`, 1 byte | 2.5 / 3.1 / 2.5 | 1.2 / 1.6 / 1.5 | 1.7 / 3.4 / 1.9 | 1.5 / 2.5 / 2.3 |
| `equal_bytes?`, 15 bytes | 2.2 / 2.3 / 2.0 | 1.4 / 1.2 / 1.2 | 1.4 / 2.3 / 1.5 | 1.8 / 2.1 / 1.9 |
| First difference, 32 bytes | 3.7 / 7.4 / 3.9 | 2.5 / 3.7 / 1.9 | 4.4 / 5.9 / 2.8 | 2.4 / 1.8 / 1.9 |
| First difference, 3,200 bytes | 33.9 / 37.9 / 34.2 | 13.2 / 13.1 / 12.4 | 17.2 / 24.4 / 18.2 | 93.9 / 80.6 / 80.7 |
| Set of 6, 15 bytes | 11.9 / 13.4 / 4.8 | 7.5 / 7.2 / 2.6 | 10.2 / 13.1 / 3.6 | 9.6 / 10.2 / 3.3 |
| Set of 6, 16 bytes | 5.6 / 7.7 / 5.6 | 2.8 / 3.7 / 3.1 | 3.9 / 6.7 / 4.3 | 3.5 / 10.2 / 3.1 |
| Set of 6, 1,024 bytes | 25.2 / 28.3 / 25.5 | 9.4 / 14.1 / 6.7 | 16.4 / 31.1 / 12.3 | 88.5 / 37.1 / 32.8 |
| `find_byte`, 32 bytes | 4.6 / 6.8 / 4.5 | 2.5 / 3.3 / 2.4 | 3.1 / 6.5 / 3.8 | 3.7 / 3.3 / 3.2 |
| `find_byte`, 8,192 bytes | 70.6 / 72.6 / 48.1 | 44.1 / 33.8 / 21.2 | 59.3 / 65.4 / 41.3 | 180 / 178 / 178 |

"C" and "after" here are from the twelfth run of 26 December and "before" is from the first. The Emerald Rapids machine of the
twelfth was a sixth faster than the one of the first. `find_byte` at 32 bytes and sets at 16 have since become
faster again, as described below.

**What is still slower:**

- **`first_mismatch` on inputs of 16 to 128 bytes that differ,** against C that compares word by word, but only when the CPU has
  learned the lengths and the places. Neoverse N2 is 1.4 to 3.7 ns behind that way and V3 0.4 to 1.5. At 16 to 32 bytes Ice Lake
  is 1.3 ns behind, Zen 5 0.6 and Emerald Rapids 0.4. With new lengths SIMD.cr is ahead.
  The benchmark got inputs of 16 bytes and more that differ after these runs, so the counts leave them out.
- **Comparisons under 16 bytes** whose lengths the CPU has learned. The first difference between inputs that
  differ takes 0.9 ns more than the C on Neoverse N2 and 0.4 on V3. Equal inputs of 1 byte are 0.1 to 0.3 behind on
  N2, Zen 5 and Granite Rapids and 0.3 to 0.4 on Zen 3. With new lengths in every
  sample SIMD.cr is level with the C or ahead on every CPU timed.
- **The first difference between equal inputs of 16 to 32 bytes** on Granite Rapids, by 0.3 ns against `memcmp`,
  which does not give the position.
- **Equal inputs of 33 to 64 bytes** against `memcmp` on Granite Rapids: `equal_bytes?` by 0.5 to 0.6 ns and `first_mismatch`
  by 0.3 to 0.8. `memcmp` uses two 32-byte loads here, after a branch on the length. The same
  branch took back about half of what new lengths gain from 33 to 128 bytes when it was tried with AVX2, so it is not in SIMD.cr.
- **`first_mismatch` on 33 to 64 bytes with new lengths**: by 2.1 to 2.5 ns on some Granite Rapids machines, the 6973P and one of
  fourteen with a 6975P, where the others are 0.6 to 1.3 behind, and by up to 0.7 on Emerald Rapids. With 32-byte loads the 6973P took
  2.6 to 3.1 ns in place of 4.6 to 4.8, so its 512-bit units are the likely cause. `first_mismatch` keeps the
  64-byte loads, as inputs that differ got slower.
- **`first_mismatch` on inputs of 33 to 128 bytes that differ** on Zen 5, by 0.2 to 0.5 ns when it has learned the lengths. With new lengths it is
  far ahead of the C. Equal inputs of 65 to 128 bytes were 0.1 to 0.2 behind when no shorter ones were among them, and have not been
  timed alone since the new loads.
- **Equal inputs of 129 to 512 bytes** against `memcmp`: with AVX-512 by up to 11% when the CPU has
  learned the lengths, and by 8 to 18% on Zen 3 when they are new. With AVX-512 and new lengths SIMD.cr is ahead.
- **`first_mismatch` on equal rows** with AVX-512: of 320, 448 and 576 bytes by 0.3 to 0.5 ns on Zen 4, where the versions that catch up
  cost other CPUs more, and of 272 to 320 and 576 by
  0.1 to 0.3 on Zen 5. Ice Lake is 0.7 behind on 576. Without AVX-512, of 256 to 384 on Zen 3 by 0.3 to 0.4.
- **`find_byte` in the 8 KiB text that is searched again and again,** by 6% on Neoverse N2, 14% on V3 and 18% on Zen 3, where it was 6% before
  [the last change](#steps-without-avx-512). In text that is new to the CPU it is ahead on every CPU timed, by 2 to 19% on four with AVX-512, 24%
  on Zen 3, 9% on N2 and 2% on V3.
  [Where that time goes](#where-the-time-goes-in-text)
- The benchmark first gave each side its own new text, and SIMD.cr's had 2.9% fewer bytes per match for one byte and 1.8% for two.
  Now they take turns. All CPUs above have been timed that way for one byte.
- **Sets of four and six in the 8 KiB text** on Zen 3, by 1.6 to 1.7 ns per match. In text that is new to the CPU sets of three
  or more are 14% ahead to 2% behind on Granite Rapids, 3 to 17% ahead on AMD, and 2 to 35% ahead on Neoverse.
- **`find_any2` on 1 byte again and again** on Granite Rapids, by 0.2 ns. In text that is new to the CPU `find_any2` and sets of two are 4 to 22% ahead on x86-64.
- **A set of three** on Zen 5 when matches lie 1,025 to 2,048 bytes apart, by 1 to 3%.
- **`memchr`** can read past the end of its input and SIMD.cr cannot, so it stays ahead at 32
  bytes and below on some CPUs. At 8 KiB SIMD.cr is ahead on Intel and Zen 5 and 7% behind on Zen 3.

Without AVX-512, a set of three uses the tables up to 512 bytes, and sets of one and two up to 256.
At 160 bytes on Zen 3 a set of three takes 7.4 ns that way, 11.8 when it changed to `find_any3` at 128,
and 8.7 before the changes.

Instructions per call:

| Case | C | Before | Now |
| --- | ---: | ---: | ---: |
| x86-64, first difference, 32 bytes | 43 | 91 | 50 |
| x86-64, `find_byte`, 15 bytes | 95 | 110 | 42 |
| x86-64, `find_byte`, 32 bytes | 39 | 77 | 33 |
| x86-64 without AVX-512, set of 6, 15 bytes | 174 | 211 | 58 |
| x86-64 without AVX-512, set of 6, 32 bytes | 59 | 103 | 45 |
| Neoverse, set of 6, 16 bytes | 34 | 157 | 32 |
| Neoverse, set of 26, 15 bytes | 147 | 211 | 32 |

Each cause belongs to some CPUs only, and so does each change:

- **x86-64: the dispatcher cost more than the kernel.** It took 46 of the 91 instructions in a
  32-byte comparison, and the kernel 30. The usual kernel is now called after comparing the length
  with one value, as on Apple's cores.
- **x86-64: a function between the call and the kernel costs time too.** `first_mismatch` and
  `equal_bytes?` first compared the length in a function of their own. The caller now does it for
  AVX2. Timed on one machine each, 16 bytes went from 4.0 to 3.2 ns on Zen 3, 3.1 to 2.6 on Zen 4,
  3.4 to 3.0 on Ice Lake, 3.9 to 3.3 on Emerald Rapids and 2.5 to 2.1 on Granite Rapids.
- **Zen 5: that function made short loops much slower.** With it, `first_mismatch` was up to 1.7 ns slower
  than before these changes. A pass over 3 to 16 rows of 16 bytes took 5 to 6 ns longer than the time per
  row in a pass over 1 or 2 explains. That fits one mispredicted branch at the end of each pass, but no
  counter was read to prove it. With the direct call the extra time starts at 24 rows, and in the C at 16.
  On three machines, 4 rows of 16 bytes went from 3.2 to 1.7 ns a row, and the C takes 2.1. Ice Lake had
  the same extra time from 3 rows to 16, and the direct call removed it there too.
- **x86-64: short comparisons jumped around a call they never made.** LLVM had put the call of the full
  dispatcher in the middle of the usual path. A 15-byte comparison took four jumps and a 1-byte one five.
  `llvm.expect` hints moved the call away, and they take two and three. Under 16 bytes that saved 8 to 15%
  on every CPU it was timed on, Neoverse included. LLVM ignores a hint inside an `&&`, so each hinted test
  has an `if` of its own.
- **Zen 3: the AVX2 comparison depended on where its loop landed.** The loop is 103 bytes, which is two
  cache lines from the start of one and three from the middle. In half of all builds it began in the
  middle, and 3,200 bytes took 41 ns instead of 34. It is now aligned to 64 bytes and takes 34 in all of
  them. An alignment to 32 bytes, tried first, had not prevented that. The time on Zen 4, Zen 5, Emerald
  Rapids and Granite Rapids changes by under 2%.
- **x86-64: inputs under 16 bytes ran a byte loop.** `find_byte` and prepared sets now read 4 to 15
  bytes as one vector.
- **x86-64: a 32-byte search jumped around inside the kernel.** The AVX2 `find_byte` had its loop first, and
  32 bytes took four jumps to get past it, to the last block and out. Short inputs now come first and take
  one jump, and inputs from 128 bytes jump to the loop. At 32 bytes that took 0.79 to 0.88 of the time on
  five kinds of x86-64 CPU. A match in text takes 4% more on Zen 3. No other case on any of them took over
  3% more, except 12 bytes on Emerald Rapids, where every version varied by 0.3 ns. Aligning the loop to 64 bytes
  instead of 32 was tried with it. It moved the code after the kernel to its slower place in every build, and
  12 bytes on Zen 4 always took 3.0 ns instead of 2.4 or 3.0.
- **x86-64: reaching the kernel took longer than searching 32 bytes.** The call, its stack frame, three tests of
  the length, a check of the result and a second `vzeroupper` from LLVM came to more instructions than the search.
  `SIMD.find_byte` now holds the search of 32 to 64 bytes itself and reads the vector at each end. That
  takes 0.71 to 0.86 of the time on Zen 3, Zen 4, Zen 5, Emerald Rapids and Granite Rapids, and the two Intel CPUs,
  which were up to a third behind the C at 32 bytes, are level with it or ahead. **The cost** is one more test for
  longer inputs. The kernel no longer tests for the short ones, which makes up for most of it. On Zen 3 and Zen 5 65
  to 511 bytes take up to 6% longer. Zen 4 took up to 9% longer in a version that still had one more jump from 129
  bytes on, and has not been timed without it. On Granite Rapids lengths from 65 to 160 bytes take 8 to 16% less,
  except 127, which takes 8% more. On Zen 5 a search of 4 bytes takes 0.5 ns longer and is now level with the C. The cause of that is not known.
- **x86-64: a set search of 16 bytes got ready for 32.** From 16 to 31 bytes the kernel tested one vector of 16 bytes
  at each end, one after the other, and prepared for both even when the first was enough. One AVX2 vector now holds
  both ends, and `SIMD.find_any_of` does the search itself. From 16 to 32 bytes that takes 0.60 to 0.86 of the time on
  Zen 3, Zen 4, Zen 5, Emerald Rapids and Granite Rapids. Zen 4 was 0.8 ns behind the C at 16 bytes and is now 0.6
  ahead. As a kernel of its own, which is how Windows has it, the search took 0.72 to 0.96. **The cost** is up to 7%
  at other lengths, mostly under 16 bytes and at 256 on Intel.
- **x86-64: the order of two tests of the length mattered.** The first version of that change asked for under 16
  bytes before it asked for up to 32, so longer inputs passed one more branch. On Zen 3 they took 4% longer. Inputs of 64 to
  127 bytes in an order that repeats took 51% longer, because the CPU no longer learned the order. Longer inputs now
  pass one test, as before, and both are gone.
- **The second `vzeroupper` stayed in the other kernels.** `-vzeroupper` in `@[TargetFeature]` turns it off. In all
  the search kernels that made 43 to 54 of 254 cases slower on Zen 4 and 13 to 14 faster, and on Granite Rapids 28
  slower and 32 faster.
- **x86-64: long scans started wherever the input did.** At an address that is not a multiple of 32
  or 64, loads cross cache lines and count twice. The C library's `memchr` moves to such an address
  first. `find_byte` and the AVX-512 set search now do so from 512 bytes. At 8 KiB this and
  comparing straight from memory took a third off `find_byte` on Zen 3.
- **CPUs with AVX-512 VBMI: sets used AVX2.** The C looks bytes up with `vpermb`, and at 1 KiB took
  0.6 to 0.7 of the time. SIMD.cr now has that search. It first used it from 128 bytes and the C from 64,
  which left sets 0.3 to 0.7 ns behind at 64 bytes. It then started at 64 too.
- **CPUs with AVX-512 VBMI: short set searches branched on the length.** Under 64 bytes they still used AVX2. A prepared
  set now uses `vpermb` from one byte, in the caller: up to 64 bytes two 32-byte loads that share one mask, and
  up to 128 bytes two loads of 64. Within each of these ranges no branch depends on the length. With new lengths 1 to 31 bytes take 0.22
  to 0.35 of the time, 16 to 96 bytes 0.66 to 0.77, and 64 to 127 bytes 0.31 to 0.41 for sets of one and two and 0.68 to
  0.84 for larger ones. Inputs of one length take 0.60 to 0.91 from 48 to 128 bytes. Sets of two now use `vpermb`
  over 128 bytes too, and take 0.57 to 0.92 up to 1,024 bytes. **The cost:** inputs of one length from 16 to 32 bytes take up to 18% longer
  on Zen 4, 15% on Zen 5 and 11% on Emerald Rapids. The same few pieces of text of 1 to 31 bytes, searched again and again,
  take up to 26% longer on Granite Rapids. Sets of two took 25 to 29% longer in 8 KiB on Zen 4, most of which a later change won back. All of these are
  still ahead of the C.
- **A set of one took a long way to `find_byte`.** Its longer inputs went through the full dispatcher, which saves registers before it
  tests anything. A function of jumps alone now sends them straight to the search that `find_byte` would choose. With AVX-512 a set
  of one takes 0.86 to 0.93 of the time at 136 and 160 bytes, 0.75 to 0.78 at 256, where it was 0.3 to 0.7 ns behind the C
  and is now ahead, and 0.74 to 0.93 from 300 to 1,024. On Zen 3 those from 300 to 1,024 take 0.86 to 0.88, and 0.96 when the lengths vary.
- **AVX-512 started too late.** `find_byte` and `first_mismatch` used it from 512 bytes and now do from 256.
  Zen 4, which splits each 512-bit instruction in two, first kept 512, because an earlier timing had AVX-512
  up to 17% slower there. Timed again, comparisons at six lengths from 256 to 496 bytes took 0.73 to 0.99 of
  the AVX2 time, and `find_byte` at four lengths from 256 to 511 and with mixed ones took 0.93 to 1.01.
  Comparisons have since moved on to 33 bytes and `find_byte` to 65, as described below.
- **AVX-512: `find_byte` on 65 to 256 bytes branched on the length.** It used AVX2 there. The caller now holds the search of
  65 to 128 bytes, as two blocks of 64 that overlap, and the kernel takes up to 256 as four. New lengths take 0.28 to
  0.31 of the time from 64 to 127 bytes and 0.25 to 0.32 from 129 to 255. Inputs of one length take 0.63 to 0.71 up to 128 bytes,
  0.82 to 0.94 from 136 to 192 and 0.76 to 0.93 up to 256. Sets of one gain as much from 136 bytes on. At 128 bytes Granite Rapids was
  0.5 ns behind the C and is now ahead. **The cost** is up to 9% at 300 bytes and 5% at 511 on Granite Rapids. In a first version it
  was 13%: LLVM had put the call of the kernel after the short search, two taken jumps further on. A hint puts it first.
  Two versions with a separate search for 129 to 256 bytes took 0.64 to 0.91 at 136 to 192 bytes, but up to 1.15 at 300.
- **AVX-512: sets branched on the length from 129 to 255 bytes** in the same way. The search for sets now takes 128 to 256 bytes as four blocks
  that overlap too. New lengths from 129 to 255 bytes take 0.38 to 0.54 of the time, and 0.48 to 0.62 when the only member is the last byte.
  Inputs of one length take 0.68 to 0.96 from 136 to 255 bytes and 0.90 to 0.99 at 256.
- **AVX-512: a set of two waited for the table.** Each block of 64 bytes goes through two `vpermb` and a shift. Comparing it with both members
  needs neither. Over 256 bytes `Auto` now does that. Text that is new to the CPU takes 0.94 to 0.96 of the time, which
  was 7 to 11% behind the C on Granite Rapids and Emerald Rapids and is now 1 to 5%. The 8 KiB text takes 0.90 to 0.93, and 8 KiB without a match
  0.81 to 0.93. New lengths from 256 to 511 bytes take 0.65 to 0.74 of the table's time and from 512 to 1,023 bytes 0.78 to 0.90.
  Inputs of one length from 300 to 1,024 bytes take 0.82 to 1.04. **The cost** is 14% at 700 bytes, 10% at 1,024 and 13% at 1,100 on Zen 5, and one more test for
  every set of two or more, which adds up to 6% from 300 to 511 bytes. All of these are still far ahead of the C. In a first form the search
  ended in steps of 64 bytes. From 512 to 1,024 bytes that took up to 22% longer than the table on Zen 4 and Zen 5. It now ends with the last 256 bytes in one step,
  or with the last 64 if no more are left.
- **x86-64: `find_any2` went through the full dispatcher, and never used AVX-512.** It now has the layout of `find_byte`. The caller holds the usual
  searches, and one function holds tracing and explicit backends. With AVX-512 up to 64 bytes are two masked loads of 32, up to 128 bytes two
  blocks of 64 that overlap, and longer inputs have the search that sets of two use. Without it 4 to 15 bytes are one SSE2 vector and 32 to 64 bytes two AVX2 vectors.
  - **With AVX-512** new lengths take 0.18 to 0.30 of the time up to 31 bytes, 0.28 to 0.40 from 64 to 255 and 0.34 to 0.72 from 256 to 1,023.
    Lengths on both sides of a limit gain less: 0.67 to 0.77 from 16 to 96 bytes and 0.74 to 0.83 from 200 to 400.
    Inputs of one length take 0.40 to 0.91 from 5 to 128 bytes. Text that is new to the CPU takes 0.80 to 0.84 on Granite Rapids,
    Emerald Rapids and Zen 5 and 0.94 on Zen 4. On the one Ice Lake machine it takes 0.38. The Granite Rapids machines were 26% behind the C there and are now 2%.
  - **Without AVX-512** inputs of one length take 0.48 to 0.98 from 5 bytes up, and new lengths 0.80 to 1.03.
  - **The cost** is 14 to 31% on 1 byte again and again, 0.4 to 0.8 ns. 3 bytes take 13% longer on Zen 4 and 27% without AVX-512, up to 1 ns.
    400 bytes take 12% longer on the Xeon 6973P. On Zen 4 the 8 KiB text takes 9% longer and 8 KiB without a match 5%. Of these only 1 byte on Granite Rapids is behind the C.
  - **What did not work.** One test for the length in front of the old dispatcher made 16 to 511 bytes 7 to 52% slower on every CPU. Without AVX-512, 1 to 3 bytes as
    one vector took up to 1.85 of the time at one length. A longer input that always ended with its last 256 bytes took 0.27 to 0.53 at new lengths from 256 to 511, where it now takes
    0.34 to 0.58. But 300 bytes took 0.94 to 1.17 and 1,024 bytes 0.76 to 1.02, where they now take 0.73 to 0.87 and 0.64 to 0.89.
- **Dropping the overflow checks on a position did not help.** They cannot fail, as a position is less than the length, and they are
  ten instructions of a search. Without them LLVM turned the test for a match into two `cmov`, and a match in the 8 KiB
  text took up to 6% longer. With a hint that keeps the branch text took 0.97 to 1.03 of the time, and 300 bytes up to 1.13.
- **CPUs with AVX-512 VBMI: a match was searched for twice.** From 512 bytes the set search tested one block of 64
  bytes and then 256 at a time. After a hit it went through those 256 again, block by block. The C tests one
  block at a time, and in text most matches are near. The first four blocks are now tested one by one, and
  the wide steps keep what they found. In text that is new to the CPU this takes 0.81 to 0.94 of the time on
  Zen 4, Zen 5 and Emerald Rapids, and a search without a match takes the same time as before. Testing eight
  blocks one by one saved up to 5% more on some of them, and cost 5 to 17% at 1 KiB on Emerald Rapids and Zen 5.
- **AVX2: `find_byte` did needless work after a match.** LLVM added a second `vzeroupper` and a stack frame, and the position had two
  overflow checks. Each alone was not worth removing. Without all of them text takes 2 to 3% less time on Zen 3, and
  65 to 256 bytes with new lengths 2 to 4% less. 192 and 255 bytes take 0.15 ns longer.
- **AVX-512: `find_byte` had the same needless work,** and it is gone since 28 December. 129 to 256 bytes with the match at the end take 0.89 to 0.94 of the
  time, and without a match 0.92 to 0.99. **The cost** is on Zen 4, for searches of 1 to 8 KiB that find nothing and all have one
  length. They take 5 to 13% longer, which is one step of about 3 ns, as long as one wrong guess of a branch takes. The code from before took that step too, at one
  of four places in memory. With lengths that change they take the same time as before. A first timing had only the one length, so
  the change was first turned down.
- **x86-64: `find_byte` guessed twice for each match.** In text that is new to the CPU it was 12% behind the C
  on Granite Rapids, 14 to 20% on Emerald Rapids, 33 to 34% on Zen 4 and 57 to 59% on Zen 5. The CPU had to guess
  when the wide steps end and then which vector has the match. With AVX-512 the first eight blocks are now tested
  one by one, and the position in a wide step is found without branches. Each of the two saved 14 to 21% on Zen 5
  and both together 30%, and on Zen 4 and Granite Rapids 19%. With AVX2 it was four blocks, which saved 13% on
  Zen 3, until [a pair of blocks](#steps-without-avx-512) did better. **The cost** is a search of 1 KiB that finds nothing. It takes 15 to 27% longer with AVX-512, where it
  stays 12 to 25% ahead of the C, and 3 to 4% with AVX2. Eight blocks with AVX2 saved 3% more in text and cost 10%.
- **AVX-512: `find_byte` takes two blocks per step after the first eight,** and four only after 4 KiB. That closed
  [what was left of the gap in new text](#where-the-time-goes-in-text).
- **AVX-512: sets and `find_any2` branched to the block with the match.** They now find the position without branches too, and
  [still take four blocks per step](#where-the-time-goes-in-text).
- **Sets on Zen 3 do not need small steps.** Three ways to test one 32-byte vector at a time took 0.80 to 1.01 of the
  time for sets of 4 and 26 in new text, and 1.11 to 1.13 for a set of 6. The kernel is 3 to 13% ahead
  of the C there as it is, so none of them was kept.
- **Arm with SVE: short comparisons had to guess the length.** Under 16 bytes there is one way to compare 8 to 15
  bytes, one for 4 to 7 and one for 1 to 3. A wrong guess costs about 4 ns, and with new lengths in every sample most
  guesses are wrong, in the C too. An SVE load reads only the bytes that a predicate names, so the same few
  instructions now do every length up to 16. `equal_bytes?` on 1 to 15 bytes with new lengths went from 5.6 to 1.8 ns on
  Neoverse N2 and from 5.2 to 1.4 on V3, where the C takes 5.8 and 5.6. At one fixed length it takes 0.73 to
  0.91 of the time on N2 and 0.69 to 0.86 on V3. `first_mismatch` takes 0.70 to 0.99 of the time for equal inputs of
  one length, and 0.26 to 0.46 with new lengths. **The cost** is one more test for longer inputs. On N2
  32 bytes take 6 to 14% longer, and 32% in one build with the same comparison, 48 and 64 up to 8%, and 160 up to 3%.
  All of them stay ahead of the C. V3 takes 10%
  longer for the first difference at 32 bytes and is level or faster at the other lengths. Short inputs that differ
  take 14% longer on N2 when the CPU has learned their lengths, because the position is searched for separately.
- **Arm with SVE: the position is worked out only when there is a difference.** The first version always did, and
  equal inputs of 8 to 15 bytes took 15% longer on N2 than without SVE. The search for the position loads and compares
  the input again, because Crystal's inline assembly cannot return a predicate. With lengths of 1 to 15 bytes that the N2 has learned, that is 1.92 ns for equal inputs and
  2.65 for inputs that differ. One comparison with a branch around the position took 2.26 and 2.51. The code for
  the position cannot go to the end of the code section either: a conditional branch reaches 1 MiB, and a larger program does not assemble.
- **x86-64: short comparisons had to guess the length too.** AVX-512 has loads that read only the bytes a mask
  names, and under 16 bytes one of them now does every length. The kernel is six instructions in the
  caller. It uses a register from 16 on, so the caller needs no `vzeroupper`. On 1 to 15 bytes with new lengths
  `equal_bytes?` went from 6.2 to 1.6 ns on Zen 4, 5.7 to 1.2 on Zen 5, 8.6 to 1.7 on Emerald Rapids and 6.5 to
  1.3 on Granite Rapids. The C takes 6.8 to 9.5. At one fixed length both comparisons take 0.68 to 1.05 of the
  time.
- **x86-64: 16 to 32 bytes called the AVX2 kernel.** The caller now compares the first and the last 16 bytes
  itself, on every CPU. Equal inputs take 0.41 to 0.60 of the time, whether the lengths are new or not. Inputs
  that differ had one more thing to guess, which half has the difference. The bits of both halves now go into
  one mask, and with new lengths the position takes 0.42 to 0.47 of the time, 3.7 ns in place of 7.9 on Zen 3.
  **The cost** is up to 8% for inputs of 16 to 32 bytes that differ when the CPU has learned their lengths, and
  up to 10% for some rows of 33 to 64 bytes on Granite Rapids and 8 on Zen 3. A learned list of 16 to 64 bytes
  took 38% longer in `equal_bytes?` on Emerald Rapids, where new lengths take 8% less. `first_mismatch` under 16
  bytes takes up to 0.7 ns longer on CPUs without AVX-512, which test for it in vain.
- **x86-64: 33 to 128 bytes had to guess the length as well.** The AVX2 kernel had branches at 64, 96 and 128 bytes.
  With AVX-512 one mask now serves two 64-byte loads, at the start and up to the end, so no branch depends on
  the length, and it runs in the caller. Equal inputs with new lengths take 0.30 to 0.45 of the time, 3.0 to 3.4 ns in
  place of 8 on Zen 5 and 3.8 to 5.5 in place of 11 to 12 on Emerald Rapids, where `memcmp` takes 5.8 and 7 to 8. Inputs that
  differ take 0.30 to 0.33. Without AVX-512 there is one branch, at 64 bytes, and on Zen 3 new lengths take 0.76 of
  the time, up to 4% behind `memcmp`. Rows of 128 bytes take 0.48 to 0.82 of the time with AVX-512, and of 256 0.65 to 0.81.
- **AVX-512: over 128 bytes the last step overlaps.** Four loads do 129 to 256 bytes. The loop takes 256 at a time and
  ends with the last 128 or 256, where it had branches for 128, 64 and the rest. With new lengths 129 to 512 bytes take
  0.76 to 0.87 of the time. Ending with 256 every time was not kept: a row of 272 bytes then loads 512 from each side.
- **AVX-512: a row of 272 or 528 bytes compared 128 bytes to finish 16.** The C loads just the 16. SIMD.cr now does so too when at most
  16 are left, for one more branch on the length. Equal rows of 272 bytes take 0.81 to 0.95 of the time, 4.1 ns in place of 5.0 on
  Zen 4, where the C takes 4.3, and rows of 528 bytes 0.84 to 0.90. **The cost** is up to 9%, or 0.3 ns, for equal rows of 288 to 384
  bytes, and 3 to 5% on Zen 5 for equal inputs of 129 to 512 bytes at learned lengths. With new lengths those take 0.97 to 1.03 of the
  time on average for each CPU and stay ahead of `memcmp`. Three other ends were timed and not kept. One block of 64 for up to 64 bytes left gained less and made rows of 576 bytes 18%
  slower on Granite Rapids. The same load under a mask gained less still. Blocks of 16 and 64 with a branch for each
  gained as much, but new lengths took up to 9% longer.
- **AVX-512: the loop used seven vector operations for 256 bytes, and the C six.** GCC merges an exclusive or and an or into one
  `vpternlogd`. SIMD.cr now needs five: each block adds its difference to that of the blocks before it, and the search for
  the position works on those sums as it did on the blocks. The kernels from 129 bytes up also return `nil` through a branch now.
  Equal rows of 160 bytes and more take 0.84 to 0.97 of the time on Granite Rapids and Emerald Rapids, except 496 bytes
  on Emerald Rapids (1.02). Rows of 1,280 and 3,200 bytes were 1 to 8% behind the C there and are now 5 to 14% ahead. On
  Zen 4 and Zen 5 rows of 160 to 256 bytes gain up to 16%, longer ones up to 6% and those from 448 bytes mostly nothing. `equal_bytes?`
  on rows of 1,280 bytes that differ in the middle takes 5% longer on Emerald Rapids.
- **AVX-512: `equal_bytes?` on 33 to 128 bytes waited for the 512-bit units.** It now uses four 32-byte loads, two from the start and two
  up to the end, still without a branch on the length. By CPU it takes 0.68 to 0.88 of the time on Zen 5. Rows of 48 to 128 bytes take 0.84 to
  0.95 on Zen 4 and 0.80 to 0.95 on Granite Rapids, and new lengths 0.79 to 0.96 on Emerald Rapids. **The cost** is up to 17% for equal inputs of
  33 to 64 bytes on Ice Lake, 12% on Granite Rapids, 15% on Emerald Rapids at learned lengths and 4% on Zen 4, and 18% for rows of 64 bytes on
  Emerald Rapids. `first_mismatch` did not get the same loads. Equal inputs took 0.85 to 1.12 of the time, but inputs that differ
  1.05 to 1.19 everywhere but on Zen 5 (0.84), because the position is in one of four blocks. Four ways to find
  it were timed. The last read it with `vpmovmskb` instead of mask registers: inputs that differ took 1.04 to 1.40 on Intel and
  1.22 to 1.26 on Zen 4, and rows of 48 to 128 bytes up to 1.36.
- **Zen 5: `first_mismatch` on 33 to 128 bytes now has loads of 32 bytes too.** Inputs of new or learned lengths take 0.70 to 0.88 of the
  time there, and rows of 48 to 128 bytes 0.89 to 0.96. The other CPUs keep the 64-byte loads. With 32-byte loads they
  took up to 24% longer when the inputs differ. **The cost** is one more test for them: equal inputs of 33 to 128 bytes take 6 to 9% longer on
  Zen 4, about a cycle, where they stay 28 to 51% ahead of the C. Intel's CPUs are within 6%.
- **Both comparisons had to be in one `asm`.** LLVM makes a loop of its own for rows of 33 bytes and more when all rows
  have one length, so that a row does not test it again. It does that only while the loop is small. With two `asm` blocks and a branch in Crystal it
  stopped, and rows that never reached the new code took up to 20% longer on Zen 4. LLVM counts an `asm` as
  one instruction, so the choice between the two is inside it. In a function of its own the new comparison took 24 to 35% longer
  for rows of 48 to 128 bytes on Zen 5, because of the call.
- **AVX-512: comparing only the blocks that are left was not kept.** Over 256 bytes the last step compares 256 bytes up to the end,
  even when 64 are left. Two versions compared one to four blocks of 64 instead, one with branches on what is left and one with a computed
  jump. Both bring rows of 320, 448 and 576 bytes on Zen 4 within 0.1 ns of the C or ahead, at 0.87 to 0.96 of the time. But equal inputs with
  new lengths took up to 10% longer, and rows of 576 and 640 bytes 7 to 30% on Granite Rapids. Timed again with every function placed.
- **Zen 5: a call in place of a jump cost 0.8 to 1.0 ns.** One version had the comparison of 129 to 256 bytes inline in
  the function that leads to the loop. LLVM then called the loop and returned, where before it had jumped to it, and
  rows of 272 to 384 bytes took 23 to 34% longer with the same loop. That function is now three jumps.
- **Zen 3: one AVX2 function could not serve both sides of 128 bytes.** With the test in the kernel, either rows of 48
  and 64 bytes or rows of 160 took 20% longer, depending on which side LLVM put first. The caller now
  chooses between two functions, and all rows take 0.87 to 1.07 of the time.
- **What these changes cost.** With AVX-512, 129 to 512 bytes take 6 to 31% longer when the CPU has learned their
  lengths. Rows of 272 bytes took 6 to 26% longer, but for Emerald Rapids, until the last step
  could be 16 bytes. Zen 5 takes 11 to 27% longer for equal
  inputs of 33 to 64 bytes, and 34% for inputs of 33 to 128 that differ at learned lengths. On Granite
  Rapids and Emerald Rapids `first_mismatch` on 33 to 64 bytes with new lengths took up to 48% longer on some machines and was level
  on others. Emerald Rapids took 0.3 to 0.4 ns longer under 16 bytes until the next change, which left the
  instructions for those lengths as they were.
- **AVX-512: equal inputs paid for a result they did not need.** For `at < 0 ? nil : at` LLVM selected the two halves of the
  result, 8 instructions more than a branch. With a hint it keeps the branch, and `first_mismatch` on 33 to 64 equal bytes
  takes 0.86 to 0.93 of the time and rows of 48 to 128 bytes 0.74 to 0.88. `equal_bytes?` worked out the
  position and threw it away. Without that it takes 0.83 to 0.95 of the time on Emerald Rapids, but 2 to 9% more on
  Zen 4, Zen 5 and Granite Rapids. On the one 6973P machine 33 to 128 bytes took 12% longer in `equal_bytes?` with learned
  lengths and 26% in `first_mismatch` with new ones. Zen 3 takes 6% longer in `first_mismatch`
  on 33 to 64 bytes, where it runs the same kernel as before.
- **Comparing sizes as unsigned numbers was not kept.** It saves one test before the comparison, but LLVM then lays out
  loops over rows of one length differently, and they took up to 37% longer.
- **x86-64: AVX-512 for all lengths to 32 was not kept.** It saved up to 0.3 ns more from 16 bytes on, and 1.1
  when the inputs differ, but does nothing for CPUs without it.
- **Arm with SVE2: every set search built a table for `MATCH` first.** Up to 127 bytes, sets whose
  tables are exact now use the same NEON search as on Apple's cores. Above that `MATCH` is faster, and
  the set holds its table.
- **Arm with SVE2: four vectors shared one test.** The `MATCH` search combined the results of four vectors,
  tested them once and then looked for the vector with the match. In text that is new to the CPU sets of 4 and 6 were
  4 to 15% behind the C. Each vector now has a branch of its own. `MATCH` sets the flags for that branch
  itself, so it takes no more instructions. A match takes 0.77 to 0.80 of the time on Neoverse N2 and 0.70 to 0.75
  on V3, and a search from 160 bytes that finds nothing 0.86 to 0.95 and 0.74 to 0.92. It is
  now faster than the tables from 128 bytes, not 160. Starting there saves 8 to 22% on N2 and 26 to 37% on V3.
- **Arm: inputs that differ had to guess where.** The NEON comparison looked for the difference vector by vector, with a branch
  after each, and 33 to 64 bytes took a branch on the length first. Now 33 to 64 bytes are one step of the first 32 bytes and the last 32,
  the place in a step is worked out without a branch, and `equal_bytes?` leaves that work out. Times in ns with new lengths, C / before / after:

  | Case | Neoverse N2 | Neoverse V3 | M5 Pro |
  | --- | ---: | ---: | ---: |
  | `first_mismatch`, 16 to 32 bytes | 7.8 / 6.6 / 4.2 | 8.3 / 5.9 / 3.0 | 5.6 / 4.2 / 1.3 |
  | `first_mismatch`, 33 to 64 bytes | 10.1 / 10.6 / 6.2 | 10.3 / 10.8 / 4.0 | 7.5 / 7.7 / 2.0 |
  | `first_mismatch`, 33 to 128 bytes | 11.4 / 14.9 / 11.0 | 12.0 / 15.2 / 9.5 | 8.4 / 11.6 / 6.7 |
  | `equal_bytes?`, 33 to 128 bytes | 12.3 / 14.6 / 9.4 | 12.5 / 14.8 / 8.7 | 10.2 / 11.5 / 6.1 |

  Equal inputs of 33 to 64 bytes take 0.88 to 0.97 of the time. **It has a cost:** when the CPU has learned the lengths and the places,
  `first_mismatch` takes 1.04 to 1.38 times as long on Neoverse, and rows that change in their first block 1.29 on N2 and 1.48 on V3.
  Such rows are still ahead of the C. Taking 65 to 128 bytes in one step as well made rows of 96 bytes 18 to 20% slower.

**A change that helps one CPU can slow another.** Moving the fallback of `find_byte` out of line
saves instructions on x86-64. On Apple's cores it cost 3 cycles at 1 KiB, wherever the code was
placed, so only x86-64 does it. The hints on short comparisons also change the loop around longer ones.
That saved Zen 3 about 4%, but in the benchmark 256 bytes on Granite Rapids went from 3.4 to about 5 ns.
The call itself is as fast as before: with 64 rows to a pass both versions take 3.4 to 3.6 ns a row. But
from a certain number of rows on, each pass costs about 6 ns extra, however long it is. Without the hints that
begins at 6 to 8 rows and with them at 4 or 5, and the benchmark has 4. In the C a pass costs about twice as
much extra. It is a mispredicted branch at the end of the pass. Over 10 million passes of 4 rows the CPU
counted 0.3 million mispredicted branches without the hints and 9 million with them. A hint on searches with
a prepared set cost Granite Rapids up to 12% and saved the others 2% at most, so it was removed.

**One test in place of three was slower.** Before a short comparison come tests for 16 bytes, a
negative length and tracing. One comparison with a variable that stood for all three saved 2
instructions under 16 bytes. But LLVM moves a test against the constant 16 out of a loop over inputs
of one length, and it cannot move one against a variable. At 16 bytes that took 0.5 ns more on Zen 4
and Emerald Rapids and 1.0 more on Zen 3, so the three tests are back.

**Fixed lengths can hide a branch.** `equal_bytes?` compared 2 and 3 bytes as two halfwords on x86-64
for a while. That saved time at each of those lengths, but needs a branch for 1 byte, and with
lengths from 1 to 15 mixed it took 0.2 to 0.3 ns more on Zen 3, Ice Lake and Emerald Rapids. Without
it, and with short lengths tested before long ones, equal inputs of mixed lengths went from 2.7 to 2.4
ns on Emerald Rapids and from 2.0 to 1.9 on Zen 4, and stayed at 1.3 on Zen 5.

### Where the time goes in text

Each search for `,` starts where the last match was, so the CPU cannot start it before it knows that position. A second loop does the same work but
reads the next position from a list, so it need not wait. In ns per match, in the 8 KiB text that repeats, before and after 28 December 2026:

| CPU | C | Before | Now | C, no wait | Before, no wait | Now, no wait |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Zen 3 | 9.76 | 10.96 | 10.29 | 6.15 | 7.66 | 7.21 |
| Zen 4 | 9.74 | 10.19 | 9.72 | 5.55 | 5.15 | 4.89 |
| Zen 5 | 6.78 | 6.93 | 6.48 | 3.83 | 3.48 | 3.37 |
| Ice Lake | 10.28 | 10.87 | 10.10 | 6.70 | 6.99 | 6.16 |
| Emerald Rapids | 10.89 | 11.74 | 11.08 | 5.83 | 6.10 | 5.63 |
| Granite Rapids | 8.57 | 8.98 | 8.48 | 4.51 | 4.47 | 4.16 |
| Neoverse N2 | 15.82 | 16.75 | 16.44 | 11.47 | 11.64 | 11.40 |

- **The next search waited for the form of the result.** The kernels returned an `Int32?`. A caller that used it as an index had to widen it, and
  one that turned `nil` into -1 as the C does had to choose between two values. The next search waited for both. Now the kernels return
  the position as an `Int64`, with -1 for no match, and `SIMD.position_or_nil` makes the `Int32?` in the caller. LLVM knows the range of the
  position there and needs neither step.
- **It helps short searches more.** Without a match `find_byte` takes 0.83 to 0.97 of the time up to 256 bytes on x86-64 and 0.90 to 0.98 on N2.
  `find_any2` and searches with a set return positions too, and on x86-64 sets take a median of 0.92 to 0.99 of the time.
- **It needs three things.** LLVM has to see one value, learn its range before the test for -1, and have a hint that the test is a branch. Without the
  first, LLVM 22 on the servers copied the search into the loop, followed each way out of it apart and forgot the range. The whole gain
  was lost, while LLVM 23 on the Mac kept it.
- **On Zen 3 the rest is work,** not the wait: 17% without the wait, in the text that repeats.
- **In text that the CPU has not seen before** a match takes 0.97 to 0.99 of the time.
- **What did not help.** The first block before any test of the length took 0.98 to 1.00 of the time in text, and up to 1.26 at 129 to 511
  bytes without a match. One test of the length for inputs from 512 bytes took as long in text and up to 1.09 there. In the wide step, a choice between
  whole positions, with no additions in between, took 0.98 on Zen 4 and Zen 5 and 1.01 on Granite Rapids, and new text took as long as
  before. `kortest` in the first eight blocks, so that only a match moves its mask, took 1.01 to 1.07.

**In new text the step size was the cause.** `find_byte` stayed 8 to 10% behind the C on Zen 5 and 4 to 5% on Zen 4. Texts whose matches lie a set distance
apart showed where. Up to 1 KiB apart it was level or ahead, and beyond that up to 13% behind. That is where it took four blocks per step. The CPU
has to load and combine all four before it knows that there is a match, and then test each again for the position. With two
blocks per step, compared straight into two masks, the position comes from the masks that ended the loop. In ns per match or search, C / before / now:

| Case | Zen 5 | Zen 4 | Emerald Rapids | Granite Rapids |
| --- | ---: | ---: | ---: | ---: |
| New text, matches about 480 bytes apart | 15.8 / 17.2 / 15.4 | 22.2 / 23.1 / 21.1 | 25.8 / 23.9 / 22.0 | 20.5 / 18.7 / 16.6 |
| Matches 1,025 to 2,048 bytes apart | 25.0 / 27.6 / 23.6 | 35.2 / 35.8 / 33.8 | 39.8 / 35.6 / 33.1 | 30.9 / 26.7 / 24.0 |
| Matches 2,049 to 4,096 bytes apart | 34.5 / 37.7 / 32.8 | 56.0 / 54.2 / 46.3 | 62.3 / 51.5 / 45.0 | 45.5 / 38.9 / 32.9 |
| 8 KiB text, searched again and again | 6.2 / 6.0 / 5.6 | 9.5 / 9.9 / 9.3 | 11.2 / 11.2 / 10.6 | 8.6 / 8.7 / 8.2 |
| 2 KiB without a match | 11.2 / 8.1 / 8.9 | 26.8 / 14.8 / 18.7 | 23.0 / 15.1 / 16.1 | 16.6 / 12.5 / 12.0 |
| 8 KiB without a match | 42.0 / 20.5 / 26.1 | 102.2 / 47.5 / 52.8 | 73.3 / 51.9 / 47.0 | 70.4 / 45.0 / 38.0 |
| 32 KiB without a match | 174 / 74 / 80 | 419 / 190 / 198 | 290 / 200 / 196 | 224 / 160 / 159 |

**The cost** is on AMD's CPUs, for searches that find nothing. 1 to 2 KiB take up to 26% longer on Zen 4 and 10% on Zen 5. Inputs of 8 KiB and more go back to four
blocks per step after 4 KiB. Without that, 32 KiB took 1.75 times as long on Zen 5. With it 8 KiB take 27% longer there and 32 KiB 8%. From 64 KiB, where the data
no longer comes from the first cache, there is no difference. All of these stay ahead of the C, and Intel's CPUs take 0.84 to 1.08 of the time.

Four other versions were timed. The C's own loop, one block per step, took 0.88 in new text on Zen 4, but 1.05 to 1.19 on Intel's CPUs and up to 1.89 without
a match. Sixteen blocks one by one took 0.93 to 0.98. One test for two blocks took 0.96 to 0.99, as the position then needs two more. Two blocks per
step up to 2 KiB and then four did as well in new text, but was 5 to 8% behind the C on Zen 5 where matches lie 2 to 4 KiB apart.

**Sets and `find_any2` keep four blocks per step** and only lost the branches after it. On the CPUs with AVX-512 they take 0.92 to 0.98 of the time in new text and
0.81 to 1.00 where matches lie 257 to 4,096 bytes apart. On Zen 5 they were up to 15% behind the C there and are now 3% behind at worst. Searches that find nothing
take as long as before. **The cost** is in the 8 KiB text that is searched again and again, at 2 to 11%, which leaves them 3 to 11% ahead of the C.

With two blocks per step, as in `find_byte`, new text took 0.88 to 0.92 for two bytes, and nothing was gained there for larger sets. On AMD's CPUs `find_any2` then took 1.15 to 1.70
of the time to find nothing in 1 to 8 KiB, and inputs of 256 to 511 bytes with new lengths took 1.51 to 1.75 everywhere.

### Steps without AVX-512

The AVX2 searches changed on 28 December 2026. They were timed on Zen 3, Zen 4, Zen 5, Emerald Rapids and Granite Rapids, with AVX-512 turned off on the
last four. `find_any3`, `find_byte_range` and `find_byte_class` have no AVX-512 kernel, so for them the change reaches those CPUs too.

**From 512 bytes a search now tests one pair of blocks and then four at a time.** `find_byte` used to test four blocks one by one, and the
other searches took pairs. We tried four single blocks, two pairs, one pair and no small step, on source code, JSON, Markdown and JavaScript that the CPU had not
seen. In ratios to the time before, over the five CPUs:

| Search | One pair | Four single blocks | No small step |
| --- | ---: | ---: | ---: |
| Commas | 0.99 to 1.03 | 0.99 to 1.02 | 0.96 to 1.07 |
| Line ends | 0.85 to 0.92 | 0.99 to 1.02 | 0.81 to 1.00 |
| Quotes and backslashes | 0.92 to 0.97 | 0.87 to 0.94 | 1.01 to 1.05 |
| A set of three | 0.69 to 0.91 | 0.75 to 0.96 | 0.76 to 1.06 |
| A set of six | 0.97 to 1.02 | 0.99 to 1.07 | 1.03 to 1.08 |
| Control characters | 0.96 to 1.03 | 1.06 to 1.14 | 0.95 to 1.07 |
| White space | 0.94 to 1.03 | 0.76 to 0.92 | 1.11 to 1.34 |

- **Single blocks lose when matches lie about 32 to 64 bytes apart,** because the CPU has to guess which block has the match. They win when nearly every
  match is in the first block, as with white space. So `find_byte_class` tests one single block before its loop. White
  space takes 0.74 to 0.93 of the time that a pair took and the starts of identifiers 0.72 to 0.91. Two or four single blocks were no better.
- **The cost is in text that is searched again and again.** The CPU learns which block has the match, and `find_byte` then takes 4 to 12% longer than
  before. In the new text of the comparison with C, where commas lie 480 bytes apart on average, it takes 1 to 6% longer and is 23 to 32% ahead of the C.
- **A set of three went through five functions** to reach its kernel over 512 bytes, about 7 ns on Zen 3. The call now goes there directly. At 600 to
  2,048 bytes it took 0.94 to 1.42 times as long as `memchr3` of Rust's `memchr` crate, and now takes 0.84 to 1.07 times as long.
- **The loop starts at the beginning of a 64-byte line.** Elsewhere `find_byte` took up to 28% longer on Zen 3 and 13% on Zen 4. Zen 5 prefers any other
  place, by 3%.
- **The loop moves to a 32-byte boundary of the input** from 768 bytes in `find_byte` and from 2,048 in the others. Before, only `find_byte` did.
  At 64 KiB `find_any2` and ranges take 9 to 25% less time on Zen 3, Zen 4 and Intel's CPUs. Zen 5 is no faster. **The cost** is at 600 to 1,024 bytes
  without a match, where the others take up to 11% longer and ranges 16% on Ice Lake.

**On Arm** `find_byte` moves to a 16-byte boundary from 1 KiB, on Linux only. Neoverse N2 takes 0.79 to 0.86 of the time once the data no longer
fits the first cache, and V3 as long as before. Aligning the other searches, or starting at 512 bytes, gained nothing.

## Lessons for the next kernel

1. Time 1 to 63 bytes first. Most of the gap was there.
2. Never finish with a byte loop if one overlapping vector can do it.
3. Compile the same loop as C and read what Clang writes. That would have found the `ld1`.
4. Move the method into the C before crediting the assembly.
5. Time the public call from more than one place in a program, because inlining changes it. The benchmark called `find_byte`
   in one place, and that hid 0.4 to 0.9 ns per search on Arm.
6. After adding a path for one length, time the others again, and check that the public method
   is still inlined.
7. Count instructions as well as time. Fast cores hide waste that slower ones pay for.
8. Read what LLVM does with the result of the `asm`, not only the `asm`. Read it from the compiler that your users have:
   LLVM 22 on Linux and LLVM 23 on macOS inline differently.
9. Count the loop's own instructions in plain Crystal too. In `scatter` on x86-64, moving two
   pointers and a count took seven a step and one index for both took three, which was worth
   10% on Zen 3 and Zen 4. On AArch64 the two pointers were the better form.
   [Log](history/BENCHMARKS.md#scatter-on-x86-64-and-arm-servers)
10. Time a change with the code at several addresses, in steps of 4 bytes on Arm and 16 on x86-64.
    `find_byte` seemed to lose 10% twice, in builds where its own code had not changed. Set the address of every
    function in the assembly and check it in the program. Padding in front of the code does not get past an alignment
    inside a kernel. Time a second copy of the old version too: what it differs by is noise.
11. For the shortest inputs of a kernel, count the instructions around the search too. A search of
    two vectors can sit in the caller.
    [How to do that safely](ARCHITECTURE.md#rules-for-hand-written-assembly)
12. Never time the same text twice. The CPU learns it, even at 1 MiB, and then a kernel with more
    branches to guess looks as good as one with fewer.
13. A list of lengths that repeats is learned as well. With new lengths in every sample, 1 to 31 bytes took two to four
    times as long as with 256 lengths in a fixed order, in the C too. Time both.
14. Read the machine code from the compiler that the servers use. Another version of LLVM can inline a method
    that this one calls.
15. For a handful of vectors, count the jumps that are taken before the instructions. Generated matches on 5 to 7 vectors took
    18 to 39% less time on machines with AVX-512 once a single short loop ran them, placed at the start of a 64-byte line,
    and the last vector had a test of its own.
16. Choose where a loop starts and time it at every 16 bytes of a 64-byte line. The start of a line is the usual choice. For the
    loop of four SSE2 or AVX2 vectors it is the only slow place on Zen 5, by 23 to 50%.
17. Look at what runs before a loop as well. On Intel's CPUs an AVX-512 loop took up to 19% longer with the same instructions at
    the same place, because the four vectors before it had a shorter test. We found that by putting the old test back, and do not
    know the reason. A second build of the old version showed that it was not noise.
18. Do not add a length test in front of a dispatcher. Every call pays for it: one that sent 8 to 15 bytes to a vector kernel made
    searches of 1 to 5 bytes take up to 73% longer. Lowering the limit of the test that was already there cost them nothing.
19. Read the plain loops too. When a loop returns only whether it found something, LLVM reuses the comparison as the answer and
    stores it for every element: eight instructions on x86-64, against five when the loop returns a position. Setting the answer in
    an empty `asm` where the loop stops took up to 42% off generated matches on 1 to 5 bytes. It is no gain on AArch64.
20. Time a call as callers write it. Our benchmark for generated matches passed a backend that is known only at run time, and LLVM
    then keeps the whole dispatcher: 3 to 8 ns for 32 bytes, against 2 to 5 ns without `backend:`. Choosing the kernel from
    one stored value took 36 to 53% off the first kind of call at 6 to 256 elements, and 10 to 26% off the second.
21. Time short inputs with lengths that change from call to call as well. With one length per row, `first_match` on 4 elements of
    16 bits took 1.2 to 1.8 times as long in one vector as in a loop when the first element matched: the CPU had learned when the
    loop ends. With 4 to 7 elements, a new length for every call and a match anywhere, the vector took 0.82 to 0.87 of the time, and 0.48 on Zen 3.
22. When you compare with another library, time its code from two programs. Rust's `memchr` crate took 1.3 to 1.5 times as long in one of ours
    on Zen 5 as in the other, from the same compiled code at another address. We compare with the faster of the two.

## Run it again

```sh
tools/benchmark-versus-C.sh 8                   # the C as it was
IDEAS=2 tools/benchmark-versus-C.sh 8           # the C with the first two methods
CFLAGS=-DLD1 IDEAS=2 tools/benchmark-versus-C.sh 8
CALLED=1 tools/benchmark-versus-C.sh 8          # SIMD.cr behind a call
BACKGROUND=1 tools/benchmark-versus-C.sh 8      # the slower cores
CYCLES=1 tools/benchmark-versus-C.sh 8          # cycles and instructions, both kinds of core
```

`ROWS_C`, `SEARCH_C` and `SHORT_C` name other C files to compare with. The gap was first measured against
C kept outside this repository, which uses the same methods as `IDEAS=0`.

The times here are medians of five to nine runs, and the cycles of seven. The
[measurement log](history/BENCHMARKS.md#neon-against-hand-written-c-on-the-m5-pro) has the
figures from before and after each change.
