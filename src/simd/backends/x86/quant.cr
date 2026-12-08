# Track 4: x86-64 SIMD Quantization Kernels (`dot_u8_i8`, `dot_i8_i8`,
# `quantize_sym_f32_to_i8`, `dequantize_sym_i8_to_f32`, `gemv_u8_i8_i32`).
#
# Provides AVX-512 VNNI, AVX-VNNI, AVX-512F/BW/VL, AVX2, and SSE2 kernels.
# - `dot_u8_i8` / `dot_i8_i8` / `gemv_u8_i8_i32`: zero Int16 saturation bugs
#   (widened `vpmovzxbw`/`vpmovsxbw` + `vpmaddwd` on AVX2, `punpcklbw`/`pmaddwd`
#   on SSE2, exact `vpdpbusd` on AVX-512 VNNI and AVX-VNNI).
# - All AVX-512 / AVX2 kernels emit `vzeroupper` and clobber full `zmm0..zmm15`
#   / `ymm0..ymm15` plus `"cc", "memory"` and `"volatile"` for ABI safety.

# :nodoc:
module SIMD::X86::Quant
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
