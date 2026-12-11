# Probes behind the elementwise plan's revision r5

Scratch only; this branch never lands. Round 3's findings (X29–X34).

- `guards.cr`: the one-count shift and rotate references with their guards
  inside the loop, as loop variants (X32), and a method nothing calls (X33).
  Build with `--release --cross-compile --emit asm --target
  x86_64-unknown-linux-gnu` (and `aarch64-unknown-linux-gnu`), then read the
  `*sra_*`, `*rotl_*` and `*shl_*` functions, and grep for
  `NEVER_CALLED_MARKER`.
