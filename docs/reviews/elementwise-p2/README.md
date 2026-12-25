# Elementwise implementation and measurements

The implementation covers 176 public signatures, including 12 swapped
delegates, and keeps the existing ISA ladders. The [dispatch
record](../elementwise-p1/README.md) explains why the original release
summary was withdrawn. The [build budget](budget/README.md) uses fresh,
rotated measurements of both baselines and the candidate.

## Results on Apple M5 Pro

All rows compare the same source snapshots. The fingerprints cover
`src/**/*.cr` and the common pilot, arena and comparison files. The
[controls](../elementwise-p0/README.md) describe the environment.

- A, `835faa5` — `5476387f4ab7a509824b99fd2ad8667924181e8db10ec936a281373fe6b9b7fc`
- B, working tree — `a74fddc38cb91834ce496e602cfb2d7465badd82e0e6859399e68707244e7282`

Ratios are candidate time divided by `835faa5` time. Lower is faster.
The interval resamples build pairs and restarts within them. Each restart
keeps both orderings and durations together. These are individual,
exploratory 95% intervals with only three build pairs. There is no
simultaneous error guarantee. The grid and its target recheck are
reported separately.

**Float32 add with the backend omitted, eight elements, +8 bytes**

| Run | Time ratio [95% interval] | Faster restarts | AB/BA and duration medians |
| --- | --- | ---: | --- |
| 9 restarts/build | 0.8412 [0.8204, 0.8947] | 27/27 | 0.8338–0.8655 |
| 101 restarts/build | 0.8779 [0.8744, 0.8909] | 303/303 | 0.8754–0.8827 |

**Nine-restart grids**

| Build and mask | Cases | Faster | Slower | Interval includes 1 | B/A range across cases |
| --- | ---: | ---: | ---: | ---: | --- |
| Release | 56 | 48 | 0 | 8 | 0.727–1.004 |
| Release, multiply and clamp | 48 | 44 | 0 | 4 | 0.535–1.008 |
| Release, multiply and clamp, all masked | 48 | 46 | 0 | 2 | 0.534–1.006 |
| Release, all masked | 56 | 52 | 0 | 4 | 0.424–1.011 |
| Debug | 56 | 49 | 0 | 7 | 0.684–1.011 |
| `--release --debug` (optnone) | 56 | 48 | 0 | 8 | 0.700–1.006 |

The 56-case grid crosses add and select with seven lengths, two offsets
and both omitted and runtime Auto. The 48-case grid covers signed and
unsigned 32-bit multiply and signed 32-bit clamp with varied valid bounds.
Its eight lengths include n = 3 and it uses omitted Auto. Both grids use
fresh disjoint outputs. The `all` mask disables optional CPU features.
These data give no native x86, Windows, streaming or in-place speed claim.

All eight release intervals spanning parity were at 16,384 elements.
In the seven formerly slower add cases, the revised code took
0.841–0.900 of baseline time, with all 27 restarts faster in each case.
At eight and sixteen elements the four signed and four unsigned multiply
cases took 0.535–0.559 of baseline time. The two aligned 16,384-element
multiply intervals included one. There is no general long-input win.

The first release attempt had four add pairs at 16,384 elements with
a bracket below 500 µs. Its results are excluded. The driver now repeats
the entire affected block at double the count, with at most three
attempts and an explicit record of short blocks. The complete replacement
grid needed no retries. The short grids each used nine restarts per
build, a 150 µs calibration target and a higher floor for 16K inputs.
The longer target run used 101 restarts and 500 µs. A standard grid took
53–62 seconds including builds. The longer target took 47 seconds.

## Public call overhead

The [overhead probe](../../../tools/elementwise/overhead.cr) measures
public time minus the traced implementation time within each pair.
Across lengths 4, 8, 16 and 33 on NEON the following medians include
three builds. The range covers both orders and all three build medians
for that offset. All values are ns/call.

| Operation | Offset | Public first | Direct first | Range |
| --- | ---: | ---: | ---: | ---: |
| Float32 add | 0 | 1.169 | 1.167 | 1.147–1.226 |
| Float32 add | 8 | 1.137 | 1.129 | 1.122–1.142 |
| UInt32 select | 0 | 1.219 | 1.199 | 1.181–1.232 |
| UInt32 select | 8 | 1.217 | 1.241 | 1.164–1.254 |

At two elements the direct reference is Scalar. Medians by order and
offset were 1.177–1.202 ns for add and 1.351–1.566 ns for select.
For lengths 4, 8 and 16, doubling the bracket gave median differences
against the direct kernel of 1.170–1.195 ns for add and 1.214–1.247 ns
for select. Against a plain out-of-line Crystal loop, the medians over
these lengths ranged from 0.759 to 0.859 ns for add and 0.949 to
1.032 ns for select across orders, offsets and both durations.

The linked [M5 assembly check](../../../tools/elementwise/overhead.py)
found one call per timed iteration. Removing the direct callers left
each public wrapper's sequence of mnemonics unchanged across all
three builds (189 instructions for add and 225 for select).

## Verification and remaining scope

- The implementation changed the [resolvers](../../../src/SIMD/runtime/CPU.cr),
  tracing and [checked transforms](../../../src/SIMD/runtime/unaligned.cr).
  The unary, binary and ternary loops now validate whole ranges once.
  An undersized input cannot partially overwrite a direct Scalar result.
- The tests use independent reference arithmetic for odd byte
  offsets and exact aliases. All 15 ternary identities are exercised.
  The [extrema test](../../../spec/ordered-extrema_spec.cr) places each of
  196 special-value pairs at the end of lengths 1, 3, 5, 16 and 101 for
  each width. Reversing NaN precedence and changing the zero-sign rule in
  scratch each failed on explicit NEON at one element for both widths.
- The [code generation check](../../../tools/elementwise/check-code-generation.py)
  inspects optimized Linux output from external pointer arguments.
  It checks lane and memory-intrinsic alignment, fast math, x86 target
  pinning and selected ABI and ISA mistakes. It also requires a mask
  on the AVX-512 float divide tail. The
  [clobber check](../../../tools/check-vzeroupper-clobbers.py) tests wide
  register declarations and cleanup in source order. These screens do
  not prove every branch or all instruction requirements.
- The cleanup bounded the four NEON byte remainders, moved x86 extended integer
  stops to 64-bit counts, and bound pointer expressions once per tail.
  NEON setup consumes its extra input before writing any tied output.
- Windows spill reduction remains separate. In a scratch build of Float32 add, removing
  the inline cleanup and declaring registers 0–3 gave one compiler
  `vzeroupper` before return for AVX2 and AVX-512 on LLVM 15.0.7,
  debug and release, targeting Linux and Windows x64. Neither used
  XMM6–15. That test covers two kernels. The production code keeps full
  clobbers wherever inline cleanup remains. Shortening the list
  alone can corrupt live vector values.
- Byte scans, widening, narrowing, reductions and packed
  masks are outside this conversion. Their typed accesses and targeting
  need a separate review. Existing odd-address tests for them do not
  prove alignment in IR. A new NEON multiply kernel is also separate.

## Checks on the measured sources

The [local verification script](../../../tools/verify.sh) passed on ARM64
macOS with 1,207 debug and 1,156 optimized examples. The optimized run
skips the nested compilation probes already run in debug. The independent
consumer and granular imports passed. The script also ran 21 Python
tests, checked 509 inline assembly blocks and verified all 154 spec files
were assigned to a partition exactly once.

| Additional release checks | Configurations | Examples passing per run |
| --- | --- | ---: |
| macOS ARM64, Crystal 1.22.1 | Default, disable all, disable NEON | 195 |
| macOS x86-64 under Rosetta, Crystal 1.22.1 | AVX advertised, then separately disable all, AVX2, SSSE3, SSE4.1, BMI2 or POPCNT | 198 |
| Linux ARM64 containers, Crystal 1.21.0 and 1.22.3 | Default and disable all on each | 67 |

The Linux runs used the six elementwise spec files and ordered extrema.
The Mac runs added unaligned access, API edge cases, variable shift,
validation precedence and explicit tiers. The allocation probe measured
zero extra GC bytes in 56 add and select cases with each of two masks
(default and all disabled). Its allocating controls registered allocations.
On this Crystal 1.22.1 build, the mixed-mode worker's IR contained
`noinline optnone`. The mixed timing row describes that build mode.

The optimized Linux code checks covered all 176 wrappers on both ARM64
and x86-64 with LLVM 20.1.8, 22.1.3 and 23.1.4. Each x86 check found
222 pinned kernels. The x86 check also passed with LLVM 15.0.7 from
Crystal 1.20.3, 1.21.0 and 1.22.2. Linux and Windows x64 assembly
showed masked AVX-512 float divide tails for both widths. This leaves
native x86, AVX-512 execution, Windows runtime and hosted CI unverified.

Replay against the two source trees reproduced all seven candidate
comparisons and all four controls, including the failed short A/A check.
The public overhead summaries matched the saved pairs. The documentation
checks resolved 151 links and found no internal symbols in the public API.

## Reproduction

Use the setup in [P0](../elementwise-p0/README.md). On this shared Mac the
comparisons, overhead runs and build budget ran serially. Other applications
were active. The raw pairs, checks, earlier results and prototype patches
are retained locally under `docs/reviews/.local-elementwise/`.
They are excluded from the production change.

```sh
for mode in release debug mixed; do
  python3 -I tools/elementwise/pilot.py "$w/$mode" --base "$w/base" --candidate . --mode "$mode" --blocks 9 --us 150
done
python3 -I tools/elementwise/pilot.py "$w/extra" --base "$w/base" --candidate . --extra --blocks 9 --us 150
SIMD_DISABLE_FEATURES=all python3 -I tools/elementwise/pilot.py "$w/disabled" --base "$w/base" --candidate . --extra --blocks 9 --us 150
SIMD_DISABLE_FEATURES=all python3 -I tools/elementwise/pilot.py "$w/masked" --base "$w/base" --candidate . --blocks 9 --us 150
python3 -I tools/elementwise/pilot.py "$w/target-release" --base "$w/base" --candidate . --target-only --blocks 101 --us 500
python3 -I tools/elementwise/replay.py --base "$w/base" --candidate . "$w"/{release,extra,disabled,masked,debug,mixed,target-release}
CRYSTAL_CACHE_DIR="$w/cache-control" crystal build --release -Doverhead_control tools/elementwise/overhead.cr -o "$w/control"
for i in 1 2 3; do
  CRYSTAL_CACHE_DIR="$w/cache-$i" crystal build --release tools/elementwise/overhead.cr -o "$w/over-$i"
  "$w/over-$i" 1 2 4 8 16 33 16384 > "$w/raw-$i.csv"
done
python3 -I tools/elementwise/overhead.py --check-m5 "$w/control" "$w"/over-{1,2,3}
python3 -I tools/elementwise/overhead.py "$w"/raw-*.csv
bash tools/verify.sh
python3 -I tools/elementwise/check-code-generation.py --arch x86_64
crystal build --release tools/elementwise/allocation.cr -o "$w/alloc"
"$w/alloc"
SIMD_DISABLE_FEATURES=all "$w/alloc"
```
