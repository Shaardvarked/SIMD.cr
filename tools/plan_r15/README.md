# Probes behind the elementwise plan's revision r15

Scratch only; this branch never lands. Round 12's findings (X12.1–X12.26),
round 11's reviewer re-checking r14. Crystal 1.22.1 (Homebrew, LLVM 23.1.4)
on the M5 Pro, with `PATH="/opt/homebrew/bin:$PATH"
MACOSX_DEPLOYMENT_TARGET=26.0`.

- `probe_r15.cr` (X12.14, X12.15, X12.21, X12.22): `../plan_r14/probe_r14.cr`
  with the `baseline` variants `@[AlwaysInline]`, as D7 makes them, each
  reached through its own positional `@[NoInline]` caller (`call_*_base`),
  deterministic inputs, and the final read through `ld`. Cross-compile
  with `--release --emit asm,llvm-ir` for `x86_64-unknown-linux-gnu`,
  `aarch64-unknown-linux-gnu` and `x86_64-pc-windows-msvc` (asm only).
  - No `*_base` function is defined in either `.ll`: an always-inlined
    variant has no body of its own to check. Each `call_*_base` holds it,
    with the same instructions as r14's out-of-line `*_base` on x86
    (`scan_r12.py x86.s call_`: `call_shl_base` 43 instructions and a
    `memset`).
  - `llvm-size -A x86.o`: besides `.text` and `.rodata`, the object has
    `.text.unlikely.` (16 bytes) and `.rodata.cst4`, `.cst8`, `.cst16` and
    `.cst32` (864 bytes).
  - `win.s`: COFF function labels start with `.`
    (`.2A.shl_avx2.3C.Pointer.28.UInt32.29...:`), and the shift's zero
    fill is a tail `jmp memset`. `scan_r12.py`'s label pattern doesn't
    match them, so it reports no such function.
