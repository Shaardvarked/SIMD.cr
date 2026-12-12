# Probes behind the elementwise plan's revision r17

Scratch only; this branch never lands. Round 14's findings (X14.1–X14.13),
round 11's reviewer re-checking r16, its fourth pass. Crystal 1.22.1
(Homebrew, LLVM 23.1.4) on the M5 Pro.

- `order_r17.py` (X14.1): numbers, not timings. r16's rule, each order then
  its reverse, leaves four identical competitors with position costs 1.05,
  1, 1, 1.05 at a log-median of 1.05 for one pair over the review's six
  orders. Complete blocks, every cyclic rotation of a base order and the
  reverse of each (2N rounds), give 1.0 for every pair: to 1e-16 for 2 to
  8 competitors over 200 random cost sets each. It also prints the
  runner-minutes of 63,651 cells at 2, 3 and 4 implementations.
  `python3 -I order_r17.py`.
- `probe_r17.cr` (X14.12): `../plan_r15/probe_r15.cr` with the averages on
  `UInt16`. Cross-compiled for `x86_64-unknown-linux-gnu` with `--release
  --emit asm`: the pinned `avx512` `average_floor` uses `zmm` (56
  references, `vpaddw`, `vpsrlw`), and `average_ceil` `vpavgw` on `zmm`.
  The `UInt8` forms stay on `ymm` (r14).
- Windows prologues (X14.9): `../plan_r15/probe_r15.cr` cross-compiled for
  `x86_64-unknown-linux-gnu` and `x86_64-pc-windows-msvc`. On Windows
  `avgc_avx2` has 78 instructions against 76 (`push`/`pop %rsi`),
  `rotl_avx2` 185 against 174 (`rsi`, `rdi`, and `xmm6`, `xmm7` saved
  through the stack), `shl_avx2` 101 against 93; `call_avgc_base`, with no
  attribute, has 60 on both.
