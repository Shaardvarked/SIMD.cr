# Probes behind the elementwise plan's revision r6

Scratch only; this branch never lands. Round 4's findings (X4.1–X4.11).

- `floor_r6.cr`: C16 in a symmetric harness. Its table times today's
  `SIMD.add`, the prototype (`Floor.add`), the prototype with its traced path
  in one cold helper reached by `return` (`Floor2.add`), and the NEON kernel
  in its own `@[NoInline]` function (`kern`), each as one direct call from
  the timing loop. (r3's `w_*` wrappers are still defined, but nothing
  calls them.)
  Read `*Floor::add` and `*Floor2::add` in `objdump -d` for the register
  saves.
- `lanes.cr`: the per-lane shift as the Scalar source has it and with each
  element loaded once before the guard; `Float64` `min_num`; and
  `average_floor(UInt8)` at AVX-512. Cross-compile with `--release --emit asm`
  for `x86_64-unknown-linux-gnu` and `aarch64-unknown-linux-gnu`.
