# x86-64 kernels for interleaved complex arithmetic.
#
# AVX-512 (F/BW/DQ/VL), AVX2+FMA, AVX2, SSE3 and SSE2 versions for Float32 and Float64.

module SIMD::X86::Complex
  # Module-level StaticArray constants; nothing is allocated at run time.
  private SIGN_ODD_F32_16 = StaticArray[
    0x0000_0000_u32, 0x8000_0000_u32, 0x0000_0000_u32, 0x8000_0000_u32,
    0x0000_0000_u32, 0x8000_0000_u32, 0x0000_0000_u32, 0x8000_0000_u32,
    0x0000_0000_u32, 0x8000_0000_u32, 0x0000_0000_u32, 0x8000_0000_u32,
    0x0000_0000_u32, 0x8000_0000_u32, 0x0000_0000_u32, 0x8000_0000_u32,
  ]

  private SIGN_EVEN_F32_4 = StaticArray[
    0x8000_0000_u32, 0x0000_0000_u32, 0x8000_0000_u32, 0x0000_0000_u32,
  ]

  private SIGN_ODD_F64_8 = StaticArray[
    0x0000_0000_0000_0000_u64, 0x8000_0000_0000_0000_u64,
    0x0000_0000_0000_0000_u64, 0x8000_0000_0000_0000_u64,
    0x0000_0000_0000_0000_u64, 0x8000_0000_0000_0000_u64,
    0x0000_0000_0000_0000_u64, 0x8000_0000_0000_0000_u64,
  ]

  private SIGN_EVEN_F64_2 = StaticArray[
    0x8000_0000_0000_0000_u64, 0x0000_0000_0000_0000_u64,
  ]

  private IDX_EVEN_F32_16 = StaticArray[
    0_u32, 2_u32, 4_u32, 6_u32, 8_u32, 10_u32, 12_u32, 14_u32,
    16_u32, 18_u32, 20_u32, 22_u32, 24_u32, 26_u32, 28_u32, 30_u32,
  ]

  private IDX_ODD_F32_16 = StaticArray[
    1_u32, 3_u32, 5_u32, 7_u32, 9_u32, 11_u32, 13_u32, 15_u32,
    17_u32, 19_u32, 21_u32, 23_u32, 25_u32, 27_u32, 29_u32, 31_u32,
  ]

  private IDX_EVEN_F64_8 = StaticArray[
    0_u64, 2_u64, 4_u64, 6_u64, 8_u64, 10_u64, 12_u64, 14_u64,
  ]

  private IDX_ODD_F64_8 = StaticArray[
    1_u64, 3_u64, 5_u64, 7_u64, 9_u64, 11_u64, 13_u64, 15_u64,
  ]
end
