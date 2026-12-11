# Probes behind the elementwise plan's revision r10

Scratch only; this branch never lands. Round 8's findings (X8.1–X8.8).
Cross-compile `probe_r10.cr` with `--release --cross-compile --emit asm`
for `x86_64-unknown-linux-gnu` (with and without `--mattr=+popcnt`) and
`aarch64-unknown-linux-gnu`, and read with
`python3 -I scan_r10.py <file>.s <name>`. `scan_r10.py` counts vector
instructions on both architectures, masked vector memory operations
(`vpmaskmov*`, `{%k}`), and calls, a `jmp` or `b` to another function
included.

- `clamp_nested_*` and `clamp_twostep_*` (X8.1): `clamp`'s body in D7's
  primitives, every element loaded first. The Scalar source's nested
  ternary stays scalar at the x86 baseline, at SSE4.1, on NEON, and for
  the 8- and 16-bit types at AVX2, and vectorizes only with masked loads
  (`vpmaskmovd`, `{%k}`) for the 32-bit types at AVX2 and every type at
  AVX-512. Max then min (`t = x < lo ? lo : x`, then `t > hi ? hi : t`)
  vectorizes at every tier for every type, with no masked operation.
- `mm_tern_*` and `mm_arms_*` (X8.3): `min_num` and `max_num` as one
  ternary stored once, and as an `if`/`elsif` with a store in each arm.
  The ternary vectorizes except for `Float64` at the x86 baseline and on
  NEON. The arms form stays scalar for `Float32` at the x86 baseline and
  on NEON, and for `Float64` at AVX2.
- `wrap_base` and `wrap_avx2` (X8.5): an unattributed `@[NoInline]`
  wrapper inlines the `@[AlwaysInline]` baseline loop, and reaches the
  `+avx2` loop through a one-instruction `jmp`.
