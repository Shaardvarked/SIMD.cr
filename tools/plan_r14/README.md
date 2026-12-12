# Probes behind the elementwise plan's revision r14

Scratch only; this branch never lands. Round 11's findings (X11.1–X11.34).
Crystal 1.22.1 (Homebrew, LLVM 23.1.4) on the M5 Pro, with
`PATH="/opt/homebrew/bin:$PATH" MACOSX_DEPLOYMENT_TARGET=26.0`.

- `probe_r14.cr` (X11.18, X11.24, X11.27, X11.28): D7's bodies as written,
  `ld`/`st`, `Int64` index, guards inside the loop, tier variants pinned to
  `cpu: "x86-64"`: the one-count shift left, the rotate left, the `UInt8`
  averages and `clamp`. Build three ways with `--release --emit
  asm,llvm-ir`: natively (Darwin), and with `--cross-compile --target
  x86_64-unknown-linux-gnu` and `aarch64-unknown-linux-gnu`. Read with
  `python3 -I ../plan_r12/scan_r12.py <file>.s shl_ rotl_ avgf_ avgc_ clamp_`.
  - The shift left zero-fills through `memset` on Linux and `_bzero` on
    Darwin; `scan_r12.py` also lists the Darwin function's own local
    labels (`LBB342_8`) as calls, a scanner defect.
  - The rotate is `roll` at the x86 baseline, `vpsllvd`/`vpsrlvd` with
    AVX2, `vprolvd` with AVX-512, and `ushl` on the M5.
  - The pinned `avx512` `average_floor` and `average_ceil` use `ymm` and
    no `zmm`.
  - The `avx512` clamp's loads and stores are `align 1` in the IR.
  - The cross-compile emits an ELF relocatable object and prints the `cc`
    line that would link it; `llvm-size -A x86.o` reads its sections.
- `mixed_r14.cr` (X11.3): `--release` against `--release --debug`. Both
  print `release=true debug=true`; the second marks every function
  `noinline optnone` and its loop has no vector type. 16,384 floats: about
  0.88 µs per call against 10.4 µs.
- `ring_r14.cr` (X11.14): the review's probe, one NEON add at n = 16 in
  place over rings of 16 KiB to 64 MiB, reset outside the timed block.
  Three runs: the 64 MiB ring 4–23% slower than the 16 KiB one.
- `dbg_r14.cr` (X11.4, X11.5, X11.26): the review's probe, in a debug
  build: a negative size with explicit `AVX2` on arm64 raises the length
  error; explicit `NEON` at n = 0, 1, 3 and 4 runs `neon`; a plain loop
  takes 15–51x `Auto`'s time from 256 elements up, D7's body 7–24x.
