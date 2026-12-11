# Probes behind the elementwise plan's revision r3

Scratch only; this branch never lands. Round 2's findings (X17–X28).

- `floor_r3.cr`: C16 again, now with `Auto`'s feature-mask check
  (`SIMD_DISABLE_FEATURES=neon` or `all` runs `loop_baseline`) and n = 2.
  Run it plain for the timings, and under each mask for the trace line.
- `clamp_bound_early_exit.cr`: the clamp bound check as an early-exit search.
  Scalar on LLVM 23 at every variant.
- `clamp_bound_or_reduction.cr`: the same check as an integer OR-reduction,
  then a scalar search only on failure. Vectorizes.
- `verbatim_references.cr`: the saturating add's and the average's Scalar
  bodies verbatim, at the baseline, `+avx2` and AVX-512 tiers. Build it on
  LLVM 15 (Rosetta, `mise`) and on LLVM 23 (`--cross-compile --target
  x86_64-unknown-linux-gnu`), with `--emit asm`.
- `agg_c1c2.py`: r2's script with `equal_mask` counted on the AVX-512 CPUs,
  which have no AVX-512 kernel for it (finding X22).

Cross-compile commands are as in `tools/plan_r2/README.md`. `pinscan.py` there
now knows `pin_positive.cr`'s functions (finding X28).
