# Capability plan

What SIMD.cr could do next, and what each item must prove. Operations already in
the library are in [API.md](API.md) and [OPERATIONS.md](OPERATIONS.md). Current
priorities are in [TRIAGE.md](TRIAGE.md).

The full designs, with worked cases and sources, are in the
[archived plan](history/CAPABILITY-PLAN.md). Read an item's section there before
you start it. IDs are the same in both.

**Parity comes first.** Close any gap between SIMD.cr and hand-written code on
operations it already has before adding new ones.

## Next: indexed and masked access

**03** (gather) is in the library with a NEON kernel. x86-64 and SVE have gather
instructions, which still need timing on such machines. Next build **04** (scatter),
then **02** (masks). The
[archived design](history/CAPABILITY-PLAN.md#memory-and-lane-order) has the test
cases.

| Proposed call | Shape | Effect, in increasing index order |
| --- | --- | --- |
| `SIMD.scatter(dst, src, indices)` | `src.size == indices.size` | Copy `src[i]` to `dst[indices[i]]`. The last input wins. |
| `SIMD.masked_load(dst, src, mask: bits, fill: value)` | `dst.size == src.size` | Copy active elements and fill the others. |
| `SIMD.masked_store(dst, src, mask: bits)` | `dst.size == src.size` | Copy active elements and keep the others. |
| `SIMD.gather(dst, src, indices, mask: bits, fill: value)` | As for gather | Gather active elements and fill the others. |
| `SIMD.scatter(dst, src, indices, mask: bits)` | As for scatter | The last active input wins. |

- `dst` and `src` are `Slice(UInt32)`, `indices` is `Slice(Int32)` in elements,
  and `mask` is packed bits, low bit first, with zero unused bits.
- Check every active index before the first write. An invalid one raises
  `ArgumentError` and leaves the output unchanged.
- Reject any overlap between the destination and the data, indices or mask.
- Never read or write an inactive element's address. Prove it with guard pages.
- Widen an index before scaling it. Element 2²⁹ is byte offset 2³¹.

## Backlog

**Value** is what the item adds to SIMD.cr. **Effort** includes tests and upkeep.

### Memory, lanes and lookups

[Design notes](history/CAPABILITY-PLAN.md#memory-and-lane-order)

| ID | Capability | Value | Effort |
| --- | --- | --- | --- |
| 03 | Checked indexed reads: x86-64 and SVE kernels | High | Medium |
| 04 | Indexed writes | High | High |
| 02 | Caller-controlled masked reads and writes | High | High |
| 13 | Additional gather widths and index types | Substantial | Medium |
| 05 | Caller-selected lane permutation | High | Medium |
| 15 | Runtime palette lookup | Substantial | Medium |
| 16 | Conflict detection and histograms | Substantial | High |

### Loops and graphs

[Design notes](history/CAPABILITY-PLAN.md#additional-operations)

| ID | Capability | Value | Effort |
| --- | --- | --- | --- |
| 43 | Neighbor loads for stencils and filters | High | Medium |
| 44 | Exponential and logarithm in floating-point graphs | High | High |
| 45 | Multiple floating-point destinations | Substantial | High |
| 46 | A floating-point store plus a reduction | High | High |
| 47 | Inclusive and exclusive prefix sums | High | Medium |
| 48 | Sorting | Substantial | Very high |
| 49 | Indexed extrema | High | Medium |

Start with **43** and **44**. Design **45** and **46** together, since both need more than one result per graph.

### Numeric conversions and layout

[Design notes](history/CAPABILITY-PLAN.md#numeric-graphs-and-layout)

| ID | Capability | Value | Effort |
| --- | --- | --- | --- |
| 10 | Rounded and saturating fixed-point operations | High | Medium |
| 11 | Int64 and UInt64 conversions to and from floats | High | High |
| 14 | Unsigned and directed conversions | Substantial | Medium |
| 22 | Additional half conversions and complex arithmetic | Substantial | High |
| 28 | Packing and width changes | Substantial | Medium |
| 30 | Horizontal arithmetic and extrema | Substantial | Medium |
| 31 | Bit packing and specialized shifts | Substantial | Medium |

### SVE compiler target

[Design notes](history/CAPABILITY-PLAN.md#scalable-vector-compilation)

| ID | Capability | Value | Effort |
| --- | --- | --- | --- |
| 01 | SVE and SVE2 compiler target | High | Very high |
| 23 | SVE memory, predicates and shuffles | High | High |
| 24 | SVE integer and widening operations | Substantial | High |
| 25 | SVE arithmetic and reductions | Substantial | High |
| 26 | SVE compaction, matching and selection | Substantial | Medium |

First compare a loop under `@[TargetFeature("+sve")]` with NEON for a wrapping UInt32 add. Write an assembly emitter only if that loop falls short.

### Matrices

[Design notes](history/CAPABILITY-PLAN.md#matrix-compilation)

| ID | Capability | Value | Effort |
| --- | --- | --- | --- |
| 17 | Batched integer matrix multiply | Substantial | High |
| 07 | SME and SME2 matrix compilation | High | Very high |
| 27 | SME tile operations and data movement | Substantial | High |
| 18 | BF16 and FP16 matrix operations | Substantial | High |
| 19 | Additional dot types and saturation | Substantial | Medium |
| 20 | Absolute-difference blocks and reductions | Substantial | Medium |

Start with **17**. Each column of its result must equal the matching `gemv_u8_i8_i32`.

### Low priority techniques

[Design notes](history/CAPABILITY-PLAN.md#implementation-alternatives)

| ID | Capability | Value | Effort |
| --- | --- | --- | --- |
| 32 | Non-temporal memory access and prefetch | Incremental | High |
| 33 | Reciprocal approximation and special functions | Incremental | High |
| 34 | Fused complex arithmetic | Incremental | Medium |
| 35 | SSE4.2 packed-string operations | Incremental | Medium |
| 36 | Specialist and additional extensions | Incremental | High |
| 37 | A dedicated method for every dispatch tier | Low alone | High |
| 38 | Float-specific compress and expand opcodes | Low alone | Small |
| 39 | Alternate encodings and operand orders | Low alone | Small |
| 40 | Scalar and memory catalogue entries | Low alone | Small |

Take one up only for a named operation that needs it.

## Done, tried or closed

| ID | Outcome |
| --- | --- |
| 06, 09 | FP16 and BF16 storage and interleaved channels work in Float32 graphs. See [OPERATIONS.md](OPERATIONS.md#interleaved-float32-channels). |
| 08 | `SIMD::FP16.fma` uses native half precision on Arm. `Auto` takes it from 8 elements. |
| 12 | `SIMD.last_mismatch` ships. The search for a faster NEON loop is [closed](PLAN.md#byte-comparison). |
| 21 | `SIMD::FP16.add`, `sub`, `mul` and `div` run natively on Arm for explicit requests. `Auto` keeps the widened kernels because native ones were slower at 8 elements. |
| 29 | A 2 × 3 transpose works as an isolated prototype. On an M5 Pro it was twice as fast as an index map at 65,536 words and slower at 6 or 7. The graph syntax is undecided. |
| 41, 42 | Tried in a private consumer, which keeps its own code. |

## Rules for every item

1. Write the contract first: results, errors, empty input, aliases, overflow and
   rounding.
2. Put ready-made calls behind `require "SIMD"` and graph features behind
   `require "SIMD/compiler"`. Policy about protocols or file formats belongs to the
   calling shard.
3. Keep the [explicit tier rules](PLAN.md#d4-explicit-tiers), feature masks and one
   [trace event](PLAN.md#d8-dispatch-trace) per selection.
4. Try a plain loop under `@[TargetFeature]` before writing assembly. Use explicit
   instructions for exact semantics, exact memory bounds or a measured gain.
5. Compare results with an independent scalar version, and time the public call
   against the best plain loop and against hand-written C where some exists.
6. Leave `Auto` on the old route wherever the new one loses or the timing is
   unclear.

## Permanent SME checks

Any kernel that uses ZA must pass these. Each asserts the route as well as the
result, because a fallback can be right while skipping the code under test.

| Rule | Check |
| --- | --- |
| **D1.** Read the streaming vector length on every call. Linux threads can change it. | [`tools/check-SME-state.cr`](../tools/check-SME-state.cr) |
| **D2.** If the caller has a pending ZA save, use a kernel without ZA and leave the save alone. | The same tool |
| **D3.** Compute a block's end as `start + min(step, limit - start)`, so `Int32::MAX` cannot overflow. | [`tools/check-matrix-endpoints.cr`](../tools/check-matrix-endpoints.cr) |

The [archived plan](history/CAPABILITY-PLAN.md#correctness-fixes) lists the shapes
and routes that each check covers. These D numbers are separate from the ones in
[PLAN.md](PLAN.md).
