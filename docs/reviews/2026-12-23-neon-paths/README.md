# NEON reverse search with matched callers

23 December 2026 · Apple M5 Pro · macOS 27.2 · Crystal 1.22.3 · LLVM 23.1.7 · 16 KiB pages · 128-byte cache lines

**Keep the public wrapper, kernel and dispatch unchanged.** The trace change still slows a conditional search at shared page offsets even after matching function addresses. The new [return expression](result.patch) is correct on the inputs tested. Its unchanged-build pilot failed one control before candidate timing. That leaves its speed unknown.

## What placement explains

The [earlier study](../2026-12-22-neon-wrapper/README.md) moved tracing into a separate return path. Call that build L and the unchanged build B. In four follow-up jobs the same 16 pairs of 16 KiB slices differed at bytes 3 and 16,380. One caller ran just `last_mismatch`. The conditional caller first ran `first_mismatch` and then searched backward if the inputs differed.

- **Shared.** Every pair ended at +131/+133 modulo the page size. The first backward loads crossed 128-byte lines inside a page.
- **Spread.** Pair `i` added `128i` to both offsets. The loads kept the same positions within the lines and touched the same number of pages.

Across 64 paired rounds on the two original links, the conditional L/B ratios were **1.363 and 1.338** on shared offsets and **0.905 and 0.925** with spread offsets. Both reverse-only jobs got faster. All eight unchanged controls passed. This answered the placement question. The other 24 proposed jobs moved bytes within the same lines. The probe already shuffled the order for each job and round. Neither those extra jobs nor a separate order build was needed. The distinct 14-job follow-up exceeded its limit of three rounds with observations on smaller-cache cores in every job (32–46 of 64). Its results stay on hold.

The smaller wrapper and its new helper had shifted downstream functions by 160 bytes. [Relinking at matched addresses](../../history/BENCHMARKS.md#holding-the-caller-addresses-fixed) preserved the loss at all four placements. At each placement all 417 common function entries matched. Conditional L/B ranged from 1.366 to 1.388 on shared inputs and 0.898 to 0.939 on spread inputs. These are separate 96-round measurements, taken before the debugger runs.

### Which bytes matched

The NEON helper matched in the compiler objects. In the original links its start moved from `0x1000432f8` in B to `0x100043398` in L. Three of its 204 bytes changed, one per `bl` instruction. Each call still reached the same destination. These are file-order bytes and unslid addresses from CCI's `compare-links` check.

| Helper offset | B | L | Destination in both |
| --- | --- | --- | --- |
| `+0xc0` | `c4 08 ff 97` | `9c 08 ff 97` | `0x1000056c8` |
| `+0xc4` | `62 0c ff 97` | `3a 0c ff 97` | `0x100006544` |
| `+0xc8` | `73 0c ff 97` | `4b 0c ff 97` | `0x10000658c` |

Shifting the original pair by another 44 bytes moved all three destinations by 44 bytes and preserved these encodings. In each of the four matched pairs, all 204 helper bytes agreed. Of the 417 common functions, only the public wrapper and program entry differed. The archive's `plan/core/links.py` checks the instruction bytes and destinations independently.

## Executed instructions

CCI `fc79c69` profiled the archived programs under LLDB on the main thread. At the seventh entry to `sample`, six warmup calls had finished. One pass through 16 pairs ended at entry eight. The raw step trace repeated the same ordered search path 16 times. Three separate block runs per side agreed with the trace at every selected instruction. The table counts instructions per call inside the caller, public reverse wrapper and NEON helper. The conditional caller contains the inlined forward search.

| Depth-three hit | Caller | Wrapper | NEON | Total |
| --- | ---: | ---: | ---: | ---: |
| B, reverse only | 7 | 40 | 22 | 69 |
| L, reverse only | 7 | 20 | 22 | 49 |
| B, conditional | 69 | 40 | 22 | 131 |
| L, conditional | 69 | 20 | 22 | 111 |
| Synthetic S or P, conditional | 69 | 30 | 22 | 121 |

At position a these B and L sequences held across shared, spread and +8/+8 split inputs. At c the shared conditional case repeated the result. The two loads in the first reverse window each ran 16 times. No call entered the continuation.

The synthetic S/P comparison at a reached the changed instruction at wrapper offset `+0x78` in every call. S reloaded `x26, x25` from `[sp]` and P reloaded `x26, x14` from the same address. The two versions had identical instruction offsets and counts. The earlier native conditional P/S ratios were **1.352** at a and **1.330** at c. This establishes sensitivity to the register choice in this example. The traces cannot identify a cache conflict or a processor resource responsible for it.

**Scope of the counts.** Each comparison used a fixed workload seed of 63001 and CCI's random process seed. CCI returned `partial_nonrepeatable_window` and withheld attribution. Its offline checker reproduced the receipts. In the eight archived comparisons, 26 of 48 block runs differed from the step trace at sites that normalize elapsed time in `sample`. No other in-image site differed. The [selected paths](paths.csv) exclude the timer and external code. No elapsed time under LLDB contributes to a speed comparison.

## A smaller return expression

The [patch](result.patch) replaces the test and checked arithmetic after the assembly loop in `ARM::NEON.last_mismatch`. Each differing lane sets four bits. A nonzero mask gives lane `15 − floor(clz64(mask) / 4)`. The starting offset is at most `n − 16`, so the index fits in `Int32`. A zero mask exits only at offset zero, where 64 leading zeros give −1. That result maps to `nil`.

The independent Crystal check covered all 65,536 masks at offset zero and every nonzero mask at offsets 1, 15 and `Int32::MAX − 16`. The three impossible zero-mask exits were excluded. All 262,141 cases passed.

The compiler shortened the helper from 204 to 200 bytes. At both link positions a four-byte gap after the candidate helper kept later functions fixed. The wrapper, both callers and timer matched byte for byte. All 417 common function entries matched. The two vector loads moved 12 bytes inside the helper. No tested loop crossed a 4 KiB boundary.

Three fresh LLDB comparisons at a confirmed a tradeoff. The candidate saved three instructions on each hit and added three on equality. The first row includes the forward search. These are dynamic counts for the tested paths, with the caller and wrapper included.

| Input | Caller | Vector windows | B | Candidate R |
| --- | --- | ---: | ---: | ---: |
| 16 KiB, shared +131/+133, depth 3 | Conditional | 1 | 131 | 128 |
| 256 bytes, aligned, depth 16 | Reverse | 2 | 80 | 77 |
| 17 equal bytes, aligned | Reverse | 2 | 75 | 78 |

## Why there is no candidate time

The [frozen rule](protocol.md) required each unchanged control interval to fit wholly in [0.95, 1.05]. Two independent unchanged builds linked to identical bytes at each position. Their 192 processes yielded 18,816 samples across 48 balanced rounds. **27 of 28 controls passed.** For reverse-only, 16 rotating pairs at +0/+0, unshifted, the paired median was 1.008049 and the 95% interval was **[0.9499694998928341, 1.0229400167333513]**. Rounding the lower end to 0.950 would reverse the decision.

Two long prelaunch waits in round 66009 came after the two unshifted observations in that round. All measurements were retained. The data do not establish what caused the spread. No candidate timing or combined guard trial followed.

## Correctness and replay

- At SIMD.cr `05a022f` the two independent baselines and the result candidate each passed the oracle at both link positions with NEON enabled and masked. Each run checked 979,050 configurations in both argument orders, reverse only and conditional. The candidate also passed 70 focused specs in debug and release under both feature settings. Separate checks covered sinks that modify inputs or raise, invalid calls, nested captures and sparse large slices.
- In an Arm64 Linux VM with 4 KiB pages, Crystal 1.22.3 and LLVM 22.1.3, the original and candidate each passed 973,074 configurations per feature state. The Linux guard runner passed its fault control and all five feature settings for each version. The new [shared guard cases](../../../spec/support/mismatch-guards.cr) exercise both operands at independent protected edges and all pairs of readable end residues from 0 to 32, including splits on the second reverse window.
- At `feba4e5` the unchanged implementation passed the five byte-scan specs under Rosetta with the x86-64 Crystal 1.22.3 compiler and LLVM 15.0.7. The release binary passed unmasked and with each of `avx2`, `sse2` and `all` disabled. This checks the guard harness on translated x86-64 code.
- Run `python3 -IB replay.py` in this directory with Python 3.10 or later. It recalculates the [control intervals](pilot.csv) from [per-process medians](medians.csv) and checks the [one-call sequences](paths.csv). Tokens following a function label in `unit` are hexadecimal byte offsets relative to that symbol. The portable excerpts do not contain raw debugger events.
- The local archive `Evidence/cci-next-2026-12-23.8OzVpRAI/` under the Crystal workspace contains the pinned inputs, receipt checks, actual links, all observations, logs and reproduction instructions. Earlier input archives are listed in [Benchmarks](../../history/BENCHMARKS.md#reverse-search-evidence). These measurements do not qualify other hosts or change the [consumer decision](../../history/TRIAGE.md#isolated-trials).
