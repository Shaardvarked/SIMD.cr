# Probes behind the elementwise plan's revision r7

Scratch only; this branch never lands. Round 5's findings (X5.1–X5.9).

- `floor_r7.cr`: C16 with every timed call out of line. r6's harness
  (`plan_r6/floor_r6.cr`) timed `Floor.add(d, a, b)`, which LLVM inlined
  into the timed loop, hoisting its checks. Here each prototype's body is
  also expanded into a positional `@[NoInline] add_auto(d, a, b)`, and the
  timing loop calls that. Build with `--release`, run three times, and
  check with `objdump -d --no-show-raw-insn` that `___crystal_main` holds
  two `bl`s (warmup and timed loop) to each of `Floor::add_auto`,
  `Floor2::add_auto`, `kern` and `SIMD::add<Slice(Float32), ...>`.
  `RT_BACKEND` sets the run-time backend of the `today_rt` column.
- `attr_probe.cr`: Crystal drops `@[NoInline]` on a method with a keyword
  or default argument. Build with `--release --emit llvm-ir`; only
  `P::pos` is still defined, with `noinline`.
- `pin_mattr.cr`, `pinscan_r7.py`, `summ_r7.py`: positive
  `@[TargetFeature]` strings under `--mattr` and `--mcpu`. Each op is
  written with ordinary Crystal (`ord_*`) and with primitives (`prim_*`).
  Cross-compile with `--release --cross-compile --target
  x86_64-unknown-linux-gnu --emit asm` and the settings `--mattr=+popcnt`,
  `+bmi2`, `+fma`, `+avx2`, `+avx512f,+avx512bw,+avx512dq,+avx512vl`,
  `--mcpu=x86-64-v4`, `--mcpu=x86-64-v4 --mattr=-prefer-256-bit` and
  `--mcpu=sapphirerapids`, each to `<dir>/<tag>.s`, then
  `python3 -I summ_r7.py <dir> <tag>...`.
- `tails.cr`: today's AVX2 kernels under `--mattr=+popcnt` (same
  cross-compile, with `SIMD_SKIP_COMPILE_PROBES=1`). Read the calls in
  `SIMD::X86::AVX2::add_avx2`: in the default build only cold `raise`
  paths call out; with `+popcnt`, `Int#~`, `Slice.new` and `Scalar.add` do.
  Its `IndexError` raise in the default build is the inlined bounds-checked
  Scalar tail: the macro's inline-tail branch (`name == :add`) is dead.
