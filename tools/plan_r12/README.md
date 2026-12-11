# Probes behind the elementwise plan's revision r12

Scratch only; this branch never lands. Round 10's findings (X10a.1–X10a.6
and X10b.1–X10b.28). Cross-compile the `.cr` files with `--release
--cross-compile --emit asm` (and `--emit llvm-ir` for `align_r12.cr`) for
`x86_64-unknown-linux-gnu` and, where noted, `aarch64-unknown-linux-gnu`;
read with `python3 -I scan_r12.py <file>.s <name>`.

- `scan_r12.py`: `plan_r10/scan_r10.py` with two fixes. Operands are split
  on any whitespace: LLVM separates them with a tab, and r10 looked for a
  space, so it missed a tail `jmp` to a symbol without a space in its name
  (X10b.19). And Darwin's local labels (`L...`) no longer start a function.
  Re-scanning r6–r11's probe output with it changes no probe's result.
- `scanfix_r12.cr` (X10b.19): the fixture. Under `--mattr=+popcnt` its
  `+avx2` loop ends in a tail `jmp` to `Pointer#+(Int32)`; `scan_r10.py`
  reports 0 calls, `scan_r12.py` 1.
- `cpupin_r12.cr` (X10b.1): build three ways: default, `--mcpu=x86-64-v3`,
  and `--mcpu=x86-64-v3 --mattr=-avx2`. In the last, the `+sse4.1` variant
  uses `ymm` (AVX2) while the baseline stays on `xmm`; with `cpu:
  "x86-64"` the variants compile to the same body in all three builds.
- `align_r12.cr` (X10b.2): `clamp`'s loop with typed loads and with loads
  through `llvm.memcpy`. The IR says `align 4` and `align 1`; the machine
  code is the same, with no call, at every tier, under `+popcnt` and on
  AArch64.
- `lengths_r12.py` (X10a.5, X10b.10): E4's lengths per band and element
  size, r11's list against r12's byte-based B5.
