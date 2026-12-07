# Track 4 Wave 2: x86-64 IEEE 754 binary16 (FP16) & BFloat16 (BF16) SIMD kernels.
#
# Implements AVX-512F/BW/DQ/VL/BF16, AVX2+F16C+FMA, AVX2+FMA, AVX2, F16C-128, and SSE2.

# :nodoc:
module SIMD::HalfFloatDetail
  # Module-level constant tables (R14: zero runtime heap allocation).
  # Layout for 8xUInt32 (32-byte AVX2) / 4xUInt32 (16-byte SSE2) blocks:
  #   offset 0:   0x7F80_0000_u32 (F32 exponent mask)
  #   offset 32:  0x8000_0000_u32 (F32 sign mask)
  #   offset 64:  0x0000_7FFF_u32 (BF16 RNE rounding bias base)
  #   offset 96:  0x0000_0001_u32 (BF16 LSB mask)
  #   offset 128: 0x0000_0040_u32 (BF16 quiet NaN bit after >> 16)
  private BF16_CONSTS_AVX2 = StaticArray[
    0x7F80_0000_u32, 0x7F80_0000_u32, 0x7F80_0000_u32, 0x7F80_0000_u32,
    0x7F80_0000_u32, 0x7F80_0000_u32, 0x7F80_0000_u32, 0x7F80_0000_u32,
    0x8000_0000_u32, 0x8000_0000_u32, 0x8000_0000_u32, 0x8000_0000_u32,
    0x8000_0000_u32, 0x8000_0000_u32, 0x8000_0000_u32, 0x8000_0000_u32,
    0x0000_7FFF_u32, 0x0000_7FFF_u32, 0x0000_7FFF_u32, 0x0000_7FFF_u32,
    0x0000_7FFF_u32, 0x0000_7FFF_u32, 0x0000_7FFF_u32, 0x0000_7FFF_u32,
    0x0000_0001_u32, 0x0000_0001_u32, 0x0000_0001_u32, 0x0000_0001_u32,
    0x0000_0001_u32, 0x0000_0001_u32, 0x0000_0001_u32, 0x0000_0001_u32,
    0x0000_0040_u32, 0x0000_0040_u32, 0x0000_0040_u32, 0x0000_0040_u32,
    0x0000_0040_u32, 0x0000_0040_u32, 0x0000_0040_u32, 0x0000_0040_u32,
  ]

  # Module-level constant table for Boldo-Melquiond Round-to-Odd (F64 -> F32 -> FP16).
  # Layout for 4xUInt64 (32-byte AVX2) / 2xUInt64 (16-byte F16C-128) blocks:
  #   offset 0:  0x0000_0000_1FFF_FFFF_u64 (low 29 dropped F64 mantissa bits)
  #   offset 32: 0x0000_0000_2000_0000_u64 (bit 29 = LSB of F32 significand)
  private FP16_RTO_CONSTS_AVX2 = StaticArray[
    0x0000_0000_1FFF_FFFF_u64, 0x0000_0000_1FFF_FFFF_u64,
    0x0000_0000_1FFF_FFFF_u64, 0x0000_0000_1FFF_FFFF_u64,
    0x0000_0000_2000_0000_u64, 0x0000_0000_2000_0000_u64,
    0x0000_0000_2000_0000_u64, 0x0000_0000_2000_0000_u64,
  ]
end
