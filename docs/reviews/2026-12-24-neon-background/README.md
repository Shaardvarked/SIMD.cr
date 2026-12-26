# NEON background experiment

> **The raw data is gone.** On 26 December 2026 the owner deleted most of the
> `SIMD.cr-archive/` folders that this page names. Their written reports are in
> `SIMD.cr-archive/2026-12-26-old-reports/`, under the same folder names.

**Withdrawn before implementation** · 24 December 2026

The [combined review](SYNTHESIS.md) found a simpler explanation for much of the gap in the [closed v2 data](../2026-12-24-neon-displacement/V2.md). In the inlined conditional caller, the first full batch at a shifted position was typically slower than the second. The next three comparisons were close to even. The proposal moved that first-batch effect along with the amount of background work. No H00/H44 controller, installation or native session followed.

[Exposure correction and five-batch table](NEXT.md) · [Withdrawn protocol](PROTOCOL.md) · [Checks for a future comparison](EXECUTION.md)

With the sibling archive installed, the [original SYNTHESIS.md](../../../../SIMD.cr-archive/2026-12-24-neon-background-challenge.eEVCV1Hl/SYNTHESIS.md) links all three independent audits and the supplied replay scripts.

## How to read the result

There is **no H00/H44 measurement**. The draft kept X4 at +0 and Y4 at +44, then moved the warm-ups and most other work between those positions. It compared each file's absolute gap between the middle two scored batches. Swapping the first and second quartets leaves those gaps unchanged. A reversal could therefore arise solely because the first full batch at one position entered scoring. It cannot establish that frequency of use caused the difference.

The [post hoc analysis](NEXT.md) separates the two quartets. Across four shifted positions the excess gap fell from 6.07 points in the first to 1.13 in the second. At +44 alone the answer depends on how builds are combined. Uncertainty across positions remains wide. These observations come from one session on one Mac.

## What changes

- In a two-file comparison, warm both labels before every quartet. Check chronological order, the actual file and the loop executed. There is no separate confirmation run.
- [Candidate R is not pursued](../../history/CAPABILITY-PLAN.md#candidate-r-not-pursued). Its [previous pilot](../2026-12-23-neon-paths/README.md#why-there-is-no-candidate-time) already warmed one build per process. The two-file correction cannot address its missed control.
- Leave the wrapper, kernel and `Auto` unchanged. No candidate timing or new placement study is authorized here.

## Design identities

The [withdrawal record](DESIGN.json) identifies the original review packet. The [draft generator](plan.py) is retained solely for provenance. Its single-prime assumptions are obsolete. The original schedule, exposures, rule examples and protocol remain in the sibling `SIMD.cr-archive/2026-12-24-neon-background-design.DD5NI20X/`. The following identities belong to that archive, before review.

| Archived input | SHA-256 |
| --- | --- |
| `DESIGN.json` | `99d95a68e2ec02f8bfdb40b66bdeabe7d3390b6f0543f139502269f4b4500aae` |
| `PROTOCOL.md` | `abc1b8e7b627c23f10e6da0c728c0959e2fa6f7866a0919510b5a5abe7b74e28` |
| `EXECUTION.md` | `6da80b304012dd5c90f97ffdaf3790795ff06139ff4b25402d8176f118c802ec` |
| Closed v2 inventory | `a67b2ae9e6dbb15260bdcd534efb28d686407a45cb24a0ddf33c3724921f817e` |
