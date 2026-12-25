# Elementwise dispatch, memory access and verification

> **Archived on 24 December 2026. This page is a record, not current advice.** The rules that still apply are in [PLAN.md](../PLAN.md#elementwise-kernels).

This record covers the 176 same-width elementwise signatures in
[API §4](../API.md#element-wise-arithmetic--bitwise-logic) and `xor!` in §3.
Twelve signatures swap operands and delegate, leaving 164 dispatchers.
The [inventory](../../tools/elementwise/inventory.cr) drives the consumer
and compile-only probes. Widening, narrowing, reductions, packed operations
and the kernel compiler are outside this change.

The [AVX2 measurements](BENCHMARKS.md#avx2-addition-through-the-public-api)
support keeping the handwritten `UInt8` and `Float32` addition kernels.
The [qualification report](../reviews/elementwise-followups/README.md) records
the earlier Windows fix and the decisions on NEON multiplication and Win64
register saves.

## Dispatch

[CPU resolution](../../src/SIMD/runtime/CPU.cr) compiles only the current
architecture's Auto feature checks. Auto uses checked Scalar below the
operation's minimum or when no vector family is available. A supported
explicit backend bypasses the size policy at every length. An unsupported
request raises `ArgumentError`. The operation-specific floors and
[explicit tier rule](../API.md#backend-tiers--the-explicit-backend-rule)
apply in debug and optimized builds. Hand kernels stay available in
both modes. Tracing reuses the dispatcher's decision. A composed
predicate can produce one outer event and two child events.

For operations with an AVX-512 kernel, the dispatcher requires AVX2,
AVX-512, BMI2 and POPCNT. A supported explicit `AVX512` request falls
back to AVX2 if BMI2 or POPCNT is missing. Auto additionally requires
at least 256 bytes and either AVX-VNNI or AVX512-FP16. Eligibility is a
separate Boolean because a valid slice can reach a sentinel near 2 GiB.
Byte scans keep their own 512-byte threshold. The
[policy tests](../../spec/elementwise-policy_spec.cr) check the arithmetic
at both boundaries without allocating giant buffers.

An unsupported explicit backend takes precedence over invalid resolver
arguments. The [shift tests](../../spec/elementwise-shift-validation_spec.cr)
pin error ordering, the separate counts-overlap message, mutation and
trace behavior. See the [dispatch decisions](../reviews/elementwise-p1/README.md)
for the alternatives measured on Apple Silicon.

## Memory and arithmetic

[Unaligned](../../src/SIMD/runtime/unaligned.cr) copies individual values
with constant-size LLVM memory intrinsics. This permits alignment 1
when a typed slice starts at an odd address. Checked Scalar validates
input extents and destination writability before its first store.
Each iteration loads all operands before writing, including for exact
aliases. Clamp checks every bound before modifying any input and reports
the first invalid index.

[Loops](../../src/SIMD/runtime/loops.cr) expands the scalar remainders
inside hand kernels. The mask for a power-of-two step is valid only
when the preceding loop leaves fewer than that many elements. AVX-512
masks tail loads and stores and masks floating division to keep inactive
lanes from evaluating zero divided by zero. NEON can overlap the last
full vector where the loads precede every overlapping store.

Attributed x86 kernels pin the CPU to `x86-64` and enable the features
they require. Inline `vzeroupper` also changes registers outside those
explicitly used for arithmetic. Keep the full clobbers until the
cleanup strategy itself changes.

## Regression checks

Run `bash tools/verify.sh` from the repository root. It runs both spec
modes, Python tests, the [clobber check](../../tools/check-vzeroupper-clobbers.py)
and the [compiler output check](../../tools/elementwise/check-code-generation.py).
For the latter, choose `--arch aarch64` or `--arch x86_64` to inspect
Linux output for a specific target. These checks screen for known
mistakes in memory alignment, feature pinning, instructions and calls.
Native tests remain necessary.

- [Alignment tests](../../spec/elementwise-alignment_spec.cr) compare
  misaligned and aliased calls with independent reference arithmetic.
  [Guard pages](../../spec/support/elementwise-guard.cr) check buffer ends.
- [Ordered extrema](../../spec/ordered-extrema_spec.cr) test both float
  widths, signed zeros and NaN payloads in vector and remainder lanes.
- The [allocation probe](../../tools/elementwise/allocation.cr) measures first
  and repeated calls with tracing disabled and allocating controls.

## Reproducing measurements

To reproduce the original dispatch measurements, start with the
[control setup](../reviews/elementwise-p0/README.md).
Use the same host, compiler, worker, placement, schedules and masks
for both trees. Compare three independently built pairs. Keep the
two orders and durations together inside each worker restart. The
[driver](../../tools/elementwise/pilot.py) requires brackets of at least
50 µs, or 500 µs at 16,384 elements, and retries the entire block if
one bracket is too short. Resample builds and then restarts within each
build for per-case intervals. Report failed controls and uncertain
results alongside any gains.

The [measurements and commands](../reviews/elementwise-p2/README.md) cover
the named host and workloads. They do not establish results for other
CPUs, operating systems or input layouts. The [build budget](../reviews/elementwise-p2/budget/README.md)
rotates the candidate, `835faa5` and `d58a4d1` through all positions.
Use an empty compiler cache each time. The median for every measured
time and size must stay within 10% of each baseline.
