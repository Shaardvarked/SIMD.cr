# Probes behind the elementwise plan's revision r11

Scratch only; this branch never lands. Round 9's findings (X9.1–X9.5).
Cross-compile the `.cr` files with `--release --cross-compile --target
x86_64-unknown-linux-gnu --emit asm`, with `CRYSTAL_PATH` including the
library's `src`, and read with `python3 -I ../plan_r10/scan_r10.py
<file>.s <name>`.

- `stubs_r11.cr` (X9.2): `@[NoInline]` stubs around today's Slice-taking
  SSE2 kernels and around the `clamp` composition. Each SSE2 stub calls its
  kernel out of line, and so does `Auto` (its dispatchers inlined into
  `main`), since each kernel now has two callers. The two `clamp` stubs
  make one call per pass, to the bound check and to the clamp.
- `stubs_r11b.cr` (X9.2): `SIMD.add(Float32)` alone, from several sites, so
  the dispatcher is its own function: there `SSE2.add` is inlined into it.
  Whether a kernel without a feature string is inlined depends on the
  program, so a stub can't copy it unless an attribute pins it.
- `lengths_r11.py` (X9.1): E4's lengths per band and element size, r10's
  list against r11's byte-based one.
