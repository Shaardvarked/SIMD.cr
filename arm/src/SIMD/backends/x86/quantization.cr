# x86-64 SIMD quantization kernels (`dot_u8_i8`, `dot_i8_i8`,
# `quantize_sym_f32_to_i8`, `dequantize_sym_i8_to_f32`, `gemv_u8_i8_i32`), in
# AVX-512 VNNI, AVX-VNNI, AVX-512, AVX2 and SSE2 versions.
# - `dot_u8_i8` / `dot_i8_i8` / `gemv_u8_i8_i32` do not saturate at Int16: AVX2 widens
#   with `vpmovzxbw`/`vpmovsxbw` before `vpmaddwd`, SSE2 uses `punpcklbw`/`pmaddwd`,
#   and AVX-512 VNNI and AVX-VNNI use `vpdpbusd`. All accumulate modulo 2^32.
# - All AVX-512 / AVX2 kernels emit `vzeroupper` and clobber full `zmm0..zmm15`
#   / `ymm0..ymm15` plus `"cc", "memory"` and `"volatile"` for ABI safety.

# :nodoc:
module SIMD::X86::Quantization
  # From these lengths in bytes the VNNI dot kernels also run a loop into
  # eight `vpdpbusd` accumulators (in `dot_i8_i8`, four for the products and
  # four for the sums of `b`), added into the kernel's own before its loop
  # finishes the rest; each kept two (`dot_i8_i8` two of each). Against the
  # old kernels on CI's Zen 4, Zen 5 and Granite Rapids runners, called back
  # to back, the AVX-512 VNNI ones read 0.98-2.12x from 2,048 bytes (Zen 4
  # 0.98-1.05x) and the AVX-VNNI ones 0.99-2.85x from their floors
  # (`docs/history/BENCHMARKS.md`).
  private VNNI_ZMM_WIDE_MIN    = 2048
  private VNNI_YMM_U8_WIDE_MIN =  768
  private VNNI_YMM_I8_WIDE_MIN =  512

  # 32 zero bytes, then 32 of 0xFF. At `GEMV_TAIL_MASK.to_unsafe + r` the 32
  # bytes are `32 - r` zeros and `r` 0xFF; at `+ 16 + r`, the 16 bytes are
  # `16 - r` zeros and `r` 0xFF. The AVX-VNNI and AVX2 gemv `_tail` kernels
  # AND them into `x`.
  private GEMV_TAIL_MASK = StaticArray[
    0x00_u8, 0x00_u8, 0x00_u8, 0x00_u8, 0x00_u8, 0x00_u8, 0x00_u8, 0x00_u8,
    0x00_u8, 0x00_u8, 0x00_u8, 0x00_u8, 0x00_u8, 0x00_u8, 0x00_u8, 0x00_u8,
    0x00_u8, 0x00_u8, 0x00_u8, 0x00_u8, 0x00_u8, 0x00_u8, 0x00_u8, 0x00_u8,
    0x00_u8, 0x00_u8, 0x00_u8, 0x00_u8, 0x00_u8, 0x00_u8, 0x00_u8, 0x00_u8,
    0xFF_u8, 0xFF_u8, 0xFF_u8, 0xFF_u8, 0xFF_u8, 0xFF_u8, 0xFF_u8, 0xFF_u8,
    0xFF_u8, 0xFF_u8, 0xFF_u8, 0xFF_u8, 0xFF_u8, 0xFF_u8, 0xFF_u8, 0xFF_u8,
    0xFF_u8, 0xFF_u8, 0xFF_u8, 0xFF_u8, 0xFF_u8, 0xFF_u8, 0xFF_u8, 0xFF_u8,
    0xFF_u8, 0xFF_u8, 0xFF_u8, 0xFF_u8, 0xFF_u8, 0xFF_u8, 0xFF_u8, 0xFF_u8,
  ]
end
