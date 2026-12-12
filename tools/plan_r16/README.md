# Probes behind the elementwise plan's revision r16

Scratch only; this branch never lands. Round 13's findings (X13.1–X13.19),
round 11's reviewer re-checking r15 for the second time.

- `order_r16.py` (X13.1, X13.7): numbers, not timings. Three identical
  implementations timed once per round in a fixed order, a position
  costing 1, 1.05 and 1.1025: cyclic rotation gives the incumbent's ratio
  against one challenger a median of 1.05 (a win) and against the other
  0.952, over 5 rounds and over two full cycles. Following each order with
  its reverse gives 1.00000 with the median taken in log space, and
  1.00119 with an arithmetic median of an even count. Then a band with
  per-length ratios 0.94, 1.05, 1.05: E2 rejects it, while D3's median is
  1.05 with no length below 0.92. `python3 -I order_r16.py`.
- Windows ARM64 (X13.12, X13.17): `../plan_r15/probe_r15.cr` cross-compiled
  with `--release --cross-compile --target aarch64-pc-windows-msvc --emit
  asm` (Crystal 1.22.1, LLVM 23.1.4): `call_shl_base` zero-fills through a
  tail `b memset`, where the native Darwin build uses `_bzero`.
