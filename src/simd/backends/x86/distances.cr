# Track 4 Wave 4: x86-64 SIMD Bit-Vector & Byte Hamming Distance Kernels.
#
# Implements AVX-512VPOPCNTDQ/BITALG/BW, AVX2 Mula nibble-LUT, SSSE3, SSE2, and POPCNT.

module SIMD::X86::Distances
  # Module-level zero-allocation StaticArray LUTs (R14).
  private LUT_POPCNT_4BIT_32 = StaticArray[
    0_u8, 1_u8, 1_u8, 2_u8, 1_u8, 2_u8, 2_u8, 3_u8,
    1_u8, 2_u8, 2_u8, 3_u8, 2_u8, 3_u8, 3_u8, 4_u8,
    0_u8, 1_u8, 1_u8, 2_u8, 1_u8, 2_u8, 2_u8, 3_u8,
    1_u8, 2_u8, 2_u8, 3_u8, 2_u8, 3_u8, 3_u8, 4_u8,
  ]

  private MASK_0F_32 = StaticArray[
    0x0f_u8, 0x0f_u8, 0x0f_u8, 0x0f_u8, 0x0f_u8, 0x0f_u8, 0x0f_u8, 0x0f_u8,
    0x0f_u8, 0x0f_u8, 0x0f_u8, 0x0f_u8, 0x0f_u8, 0x0f_u8, 0x0f_u8, 0x0f_u8,
    0x0f_u8, 0x0f_u8, 0x0f_u8, 0x0f_u8, 0x0f_u8, 0x0f_u8, 0x0f_u8, 0x0f_u8,
    0x0f_u8, 0x0f_u8, 0x0f_u8, 0x0f_u8, 0x0f_u8, 0x0f_u8, 0x0f_u8, 0x0f_u8,
  ]
end

# Track 4 Expansion · Lane 1: Vectorized Float32 & Float64 Distance Kernels.
#
# Implements AVX-512F+FMA (2x unrolled), AVX2+FMA (2x unrolled), AVX2 non-FMA,
# and SSE2 for dot product, squared L2 distance, and fused 3-accumulator cosine parts.
module SIMD::X86::Distances
end
