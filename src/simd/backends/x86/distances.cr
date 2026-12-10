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
  # From this many elements the SSE2 and AVX2 cosine kernels read four
  # vectors of each input a step into twelve accumulators (three per vector:
  # `a·b`, `a·a`, `b·b`), add them into the kernel's own and finish with its
  # loop. Before, SSE2 kept one accumulator per sum and AVX2 two, so each
  # add waited for the one before it. On CI's Zen 3, Zen 5, Ice Lake and
  # Granite Rapids runners, from 128 elements twelve ran 0.99-1.26x as fast
  # for SSE2 Float32, 1.00-1.83x for SSE2 Float64, 1.00-2.17x for AVX2+FMA
  # Float32, 0.99-1.34x for AVX2+FMA Float64 and 0.97-1.39x for AVX2 without
  # FMA, and on the noisier Coffee Lake runners 0.75-2.82x; below 128 they
  # lost up to 33%. AVX-512's kernels keep their loops: twelve or 24
  # accumulators read 0.82-1.31x there (`docs/BENCHMARKS.md`).
  private COSINE_WIDE_MIN = 128
end
