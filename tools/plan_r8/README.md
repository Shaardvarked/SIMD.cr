# Probes behind the elementwise plan's revision r8

Scratch only; this branch never lands. Round 6's findings (X6.1–X6.7).

- `pin_r8.cr`: under `@[TargetFeature("+avx2")]`, each pair writes one
  expression with a stdlib method (`bad_*`: `~`, `T.zero`, `//`, `T.new`,
  `Pointer#==`) and with primitives (`good_*`); and four forms of an AVX2
  kernel's scalar tail (`kern_tail_*`): a call to an `@[AlwaysInline]`
  baseline loop, a loop bounded by `rem = (n &- i) & 7` counting up, the
  same counting `rem` down, and seven unrolled steps. Cross-compile with
  `--release --cross-compile --target x86_64-unknown-linux-gnu --emit asm`,
  with and without `--mattr=+popcnt`, and read with
  `python3 -I pinscan_r8.py <file>.s bad_ good_ kern_tail`.
- `pinscan_r8.py`: `plan_r7/pinscan_r7.py`, also counting a `jmp` to a
  symbol (an external tail call) as a call. r7's scanner missed those.
- `avx512_setup.cr`: today's AVX-512 kernel under `--mattr=+popcnt` (same
  cross-compile, with `SIMD_SKIP_COMPILE_PROBES=1`): its setup calls
  `Int#~` twice and `UInt64#<<` out of line.
