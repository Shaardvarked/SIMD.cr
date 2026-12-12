# Probes behind the elementwise plan's revision r19

Scratch only; this branch never lands. Round 15's findings (X15.1–X15.13),
round 11's reviewer re-checking r18. Crystal 1.22.1 (Homebrew, LLVM
23.1.4) on the M5 Pro; Rosetta runs use `mise`'s Crystal 1.22.2 (LLVM
15.0.7).

- `probe_r19.cr` (X15.8, X15.11, X15.13): `../plan_r17/probe_r17.cr` with
  the `UInt16` averages' inputs at `w + n + 1` and `w + 2 * n + 1`, so no
  input partially overlaps the destination, and `shl_base_cold`, a
  positional `@[NoInline]` wrapper around the `@[AlwaysInline]`
  `baseline` shift. Cross-compile with `--release --emit asm` for
  `x86_64-unknown-linux-gnu` and `x86_64-pc-windows-msvc`, then
  `python3 -I count_r19.py probe_r19.s`:
  - `avgf_avx512` 56 `zmm` references, `avgc_avx512` `vpavgw` on `zmm`
    (X14.12's widths hold with the overlap removed);
  - `call_clamp_base` 68 instructions on Linux, 77 on Windows (saves
    `rsi`, `rdi`, `xmm6`); `call_shl_base` 43 and 44; `call_avgc_base`
    (`UInt16`) 36 on both; `rotl_avx2` 174 and 185;
  - `shl_base_cold` holds the loop (`pslld`, 43 instructions) and makes
    no transfer but the permitted `memset` tail. With `@[NoInline]` on
    the `shl_base` body itself instead, `call_shl_base` is one `jmp` to
    it, which D7's checker rejects.
  - Built as objects without `--emit`: 10 `avx2`/`avx512` bodies in the
    x86-64 object, 0 in the `aarch64-unknown-linux-gnu` one (X15.9).
- `count_r19.py`: instruction counts, `zmm` references, saved registers
  and outgoing transfers per function in an `--emit asm` file.
- `target_r19.cr` (X15.4): cross-compiled with `--emit llvm-ir` for
  `x86_64-unknown-linux-gnu`, `x86_64-pc-windows-msvc` and
  `x86_64-unknown-freebsd`, all three report `llvm=23.1.4`; only
  `flag?(:linux)`, `flag?(:win32)` and `flag?(:freebsd)` separate them.
- `masks_r19.cr` (X15.3, X15.6): built `--release` under Rosetta with
  the repository's `src` on `CRYSTAL_PATH`, run with
  `SIMD_DISABLE_FEATURES` unset, `all` and `avx2`. Per-lane
  `shift_left(UInt32)`: n = 4 `scalar` under all three; n = 64 `avx2`,
  `scalar`, `scalar`. At n = 0, `shift_left`, `shift_right_arithmetic` and
  `rotate_left` with counts 0, 1 and 32 trace nothing; `add(UInt8)`, the
  per-lane shift and `clamp(Int32)` trace `scalar`.

Also re-checked without a file here: `spec/logical_spec.cr` cross-compiles
for `x86_64-unknown-linux-gnu` to a 4.4 MB object (X15.9), and a native
executable keeps 1 of its 432 defined symbols after `llvm-strip
--strip-all` (X15.12).
