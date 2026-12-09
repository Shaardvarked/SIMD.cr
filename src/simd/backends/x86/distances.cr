# x86-64 kernels for bit-vector and byte Hamming distance.
#
# AVX-512VPOPCNTDQ/BITALG/BW, AVX2 Mula nibble-LUT, SSSE3, SSE2 and POPCNT versions.

module SIMD::X86::Distances
  # Module-level StaticArray LUTs; nothing is allocated at run time.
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

# x86-64 vectorized Float32 and Float64 distance kernels.
#
# AVX-512F+FMA (2x unrolled), AVX2+FMA (2x unrolled), AVX2 non-FMA and SSE2 versions
# of dot product, squared L2 distance, and fused cosine parts (dot, |a|^2, |b|^2 in one pass).
module SIMD::X86::Distances
end
