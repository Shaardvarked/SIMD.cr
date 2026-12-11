# Probes behind the elementwise plan's revision r9

Scratch only; this branch never lands. Round 7's findings (X7.1–X7.3).
Cross-compile each with `--release --cross-compile --target
x86_64-unknown-linux-gnu --emit asm`, with and without `--mattr=+popcnt`
(`kernels_r9.cr` also with `SIMD_SKIP_COMPILE_PROBES=1`), and read with
`python3 -I ../plan_r8/pinscan_r8.py <file>.s <name>`.

- `pin_r9.cr`: `idx32_add` and `idx64_add` differ only in the index type.
  With `Int32`, `p + i` is the stdlib wrapper `Pointer#+(Int)`, so under
  `+popcnt` it makes 3 calls per element and no vector code; with `Int64`
  it is the `pointer_add` primitive. `tail_*` are count-down tails after a
  32-byte-only vector loop, with masks 15 and 31: they stay scalar.
- `kernels_r9.cr`: today's attributed kernels that X7.1 names, each
  reached through its explicit backend. Under `+popcnt` each calls stdlib
  methods out of line (`Pointer#+`, `Pointer#[]`, `Int#//`, `Int#~`,
  `Int#<<`, `Slice.new`) beyond its tail.
