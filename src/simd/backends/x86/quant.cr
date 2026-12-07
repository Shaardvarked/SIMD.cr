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
end
