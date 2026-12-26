# Archive

Finished plans, old measurements and the full development log. **Nothing here is current
advice.** Start from [AGENTS.md](../../AGENTS.md) instead.

| Page | What it records |
| --- | --- |
| [BENCHMARKS.md](BENCHMARKS.md) | Every measurement up to 24 December 2026, one section per change |
| [CAPABILITY-PLAN.md](CAPABILITY-PLAN.md) | Full designs and acceptance checks for operations 01 to 49 |
| [CHANGELOG-0.3.0-development.md](CHANGELOG-0.3.0-development.md) | Every changelog entry written while 0.3.0 was being developed |
| [COMPILER-AND-DISPATCH-FIXES.md](COMPILER-AND-DISPATCH-FIXES.md) | Interleaved stores with byte dots, SSSE3 masking and directed rounding |
| [ELEMENTWISE-PLAN.md](ELEMENTWISE-PLAN.md), [EXECUTION](ELEMENTWISE-EXECUTION.md), [FOLLOWUPS](ELEMENTWISE-FOLLOWUPS.md) | The elementwise dispatch redesign |
| [MISMATCH-BOUNDS.md](MISMATCH-BOUNDS.md) | Page-crossing loads in reverse byte comparison |
| [TRIAGE.md](TRIAGE.md) | The work queue as of 23 December 2026 |

[docs/reviews](../reviews) holds the raw studies behind some of these pages, and
[docs/reports](../reports) the report on the x86-64 tier rollout. Paths that start with
`SIMD.cr-archive/` are on the owner's machine, in a folder beside this repository. On
26 December 2026 the owner deleted the raw data of the elementwise, Win64 and NEON studies there.
The written reports of those studies are kept in `SIMD.cr-archive/2026-12-26-old-reports/`.
