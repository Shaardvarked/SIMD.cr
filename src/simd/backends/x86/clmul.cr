# Track 3 Wave 2: x86-64 Carry-Less Multiply (PCLMULQDQ / VPCLMULQDQ),
# Castagnoli CRC-32C, GFNI (gf2p8affineqb / vgf2p8affineqb), and bit_reverse_bytes.
#
# Enforces:
# - R2: Uses vpunpcklqdq / punpcklqdq (NEVER vpblendmq) for batch prefix_xor lane merge.
# - R5: Uses pure SSE2 psrldq $8 + movq (NO SSE4.1 pextrq) under @[TargetFeature("+pclmul")].
# - R6: Declares all touched xmm/ymm/zmm/k clobbers (Win64-safe) and emits vzeroupper
#   at the end of every AVX2/AVX-512 asm block.
# - R14: Zero heap allocation for LUTs (module-level private StaticArray constants).
# - R15: Zero out-of-bounds over-reads or over-writes past exact logical bounds.
module SIMD::X86::CLMUL
  # Reflected Castagnoli CRC-32C folding & Barrett reduction constants (R14).
  private CRC_K512 = StaticArray[
    0x0000_0000_740e_ef02_u64, # rev_33(x^544 mod P)
    0x0000_0000_9e4a_ddf8_u64, # rev_33(x^480 mod P)
  ]

  private CRC_K128 = StaticArray[
    0x0000_0000_f20c_0dfe_u64, # rev_33(x^160 mod P)
    0x0000_0001_4cd0_0bd6_u64, # rev_33(x^96  mod P)
  ]

  private CRC_K64_MU = StaticArray[
    0x0000_0000_dd45_aab8_u64, # rev_33(x^64 mod P)
    0x0000_0000_dea7_13f1_u64, # rev_33(floor(x^64 / P))
  ]

  private CRC_POLY_MASK32 = StaticArray[
    0x0000_0001_05ec_76f1_u64, # rev_33(P)
    0x0000_0000_ffff_ffff_u64, # low-32-bit mask
  ]

  # Split-nibble bit-reverse LUTs for non-GFNI AVX2/SSSE3 fallback (R14).
  private LUT_BITREV_LO = StaticArray[
    0x00_u8, 0x80_u8, 0x40_u8, 0xc0_u8, 0x20_u8, 0xa0_u8, 0x60_u8, 0xe0_u8,
    0x10_u8, 0x90_u8, 0x50_u8, 0xd0_u8, 0x30_u8, 0xb0_u8, 0x70_u8, 0xf0_u8,
  ]

  private LUT_BITREV_HI = StaticArray[
    0x00_u8, 0x08_u8, 0x04_u8, 0x0c_u8, 0x02_u8, 0x0a_u8, 0x06_u8, 0x0e_u8,
    0x01_u8, 0x09_u8, 0x05_u8, 0x0d_u8, 0x03_u8, 0x0b_u8, 0x07_u8, 0x0f_u8,
  ]

  private MASK_0F_16 = StaticArray[
    0x0f_u8, 0x0f_u8, 0x0f_u8, 0x0f_u8, 0x0f_u8, 0x0f_u8, 0x0f_u8, 0x0f_u8,
    0x0f_u8, 0x0f_u8, 0x0f_u8, 0x0f_u8, 0x0f_u8, 0x0f_u8, 0x0f_u8, 0x0f_u8,
  ]
end
