# Probes behind the elementwise plan's revision r2

Scratch only; this branch never lands. Each file states what it checks.

- `floor_r2.cr`: C16 re-measured. Every column runs through an identical
  `@[NoInline]` wrapper, and the prototype keeps the whole contract.
  `crystal build --release tools/plan_r2/floor_r2.cr -o f && ./f` on the M5 Pro.
- `pin_negative.cr`, `pin_shift.cr`: negative `@[TargetFeature]` strings
  under `--mcpu` (F1, X1). Build them with `--cross-compile --emit asm
  --target x86_64-unknown-linux-gnu --mcpu=x86-64-v4` (or
  `aarch64-unknown-linux-gnu --mcpu=neoverse-v2`), then run
  `python3 tools/plan_r2/pinscan.py pin_negative.s`.
- `pin_positive.cr`: positive-only strings with ordinary Crystal bodies,
  under the same targets.
- `llvm15_saturating.cr`, `llvm15_alias.cr`: LLVM 15.0.7 (mise Crystal
  1.22.2 under Rosetta), with `--emit asm` or `--emit llvm-ir` (F5, F6).
- `release_flag.cr`: `flag?(:release)` under `-O1`, `-O2`, `-O3`,
  `--release` and `-O3 --single-module` (F12, X10); also Crystal's
  `>>` at 32 and a negative-size `Slice`.
- `agg_c1c2.py`: C1 and C2 aggregated over (CPU, op) and over
  (runner, op), and C2 restricted to cells where `Auto` runs AVX2. Its
  input is the downloaded artifacts of CI run 48828585595.

- `fuzz/x86_stream_loops.cr`, `fuzz/neon_loops.cr`: the differential fuzzers
  behind C15 (95,095 checks) and the NEON elementwise work (81,510 checks),
  saved as they were; their `require` lines point at the worktrees they ran
  against. D8 and P0 turn them into `tools/fuzz_elementwise.cr`.
