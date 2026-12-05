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

  # --- Scalar 64x64->128 Carry-Less Multiply (R5: pure SSE2 + PCLMULQDQ) ---

  @[TargetFeature("+pclmul")]
  def self.clmul64_pclmul(a : UInt64, b : UInt64) : {UInt64, UInt64}
    lo = 0_u64
    hi = 0_u64
    asm("movq $2, %xmm0
         movq $3, %xmm1
         pclmulqdq $$0x00, %xmm1, %xmm0
         movq %xmm0, $0
         psrldq $$8, %xmm0
         movq %xmm0, $1"
            : "=&r"(lo), "=&r"(hi)
            : "r"(a), "r"(b)
            : "xmm0", "xmm1" : "volatile")
    {lo, hi}
  end

  @[TargetFeature("+pclmul")]
  def self.prefix_xor_u64_pclmul(mask : UInt64) : UInt64
    res = 0_u64
    asm("movq $1, %xmm0
         pcmpeqd %xmm1, %xmm1
         pclmulqdq $$0x00, %xmm1, %xmm0
         movq %xmm0, $0"
            : "=&r"(res)
            : "r"(mask)
            : "xmm0", "xmm1" : "volatile")
    res
  end

  # --- Batch prefix_xor (R2: vpunpcklqdq / punpcklqdq, R6: clobbers + vzeroupper) ---

  @[TargetFeature("+avx512f,+avx512dq,+avx512vl,+vpclmulqdq")]
  def self.prefix_xor_avx512(dst : Pointer(UInt64), src : Pointer(UInt64), len : Int32) : Nil
    vec_limit = len & ~7
    if vec_limit > 0
      limit_i64 = vec_limit.to_i64
      idx = 0_i64
      asm("xorq $0, $0
         vpternlogd $$0xFF, %zmm3, %zmm3, %zmm3
           1:
           vmovdqu64 ($2, $0, 8), %zmm0
           vpclmulqdq $$0x00, %zmm3, %zmm0, %zmm1
           vpclmulqdq $$0x11, %zmm3, %zmm0, %zmm2
           vpunpcklqdq %zmm2, %zmm1, %zmm0
           vmovdqu64 %zmm0, ($1, $0, 8)
           addq $$8, $0
           cmpq $3, $0
           jl 1b
           vzeroupper"
              : "=&r"(idx)
              : "r"(dst), "r"(src), "r"(limit_i64)
              : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    end
    i = vec_limit
    while i < len
      dst[i] = prefix_xor_u64_pclmul(src[i])
      i += 1
    end
  end

  @[TargetFeature("+avx2,+vpclmulqdq")]
  def self.prefix_xor_avx2(dst : Pointer(UInt64), src : Pointer(UInt64), len : Int32) : Nil
    vec_limit = len & ~3
    if vec_limit > 0
      limit_i64 = vec_limit.to_i64
      idx = 0_i64
      asm("xorq $0, $0
         vpcmpeqd %ymm3, %ymm3, %ymm3
           1:
           vmovdqu ($2, $0, 8), %ymm0
           vpclmulqdq $$0x00, %ymm3, %ymm0, %ymm1
           vpclmulqdq $$0x11, %ymm3, %ymm0, %ymm2
           vpunpcklqdq %ymm2, %ymm1, %ymm0
           vmovdqu %ymm0, ($1, $0, 8)
           addq $$4, $0
           cmpq $3, $0
           jl 1b
           vzeroupper"
              : "=&r"(idx)
              : "r"(dst), "r"(src), "r"(limit_i64)
              : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    end
    i = vec_limit
    while i < len
      dst[i] = prefix_xor_u64_pclmul(src[i])
      i += 1
    end
  end

  @[TargetFeature("+pclmul")]
  def self.prefix_xor_pclmul(dst : Pointer(UInt64), src : Pointer(UInt64), len : Int32) : Nil
    vec_limit = len & ~1
    if vec_limit > 0
      limit_i64 = vec_limit.to_i64
      idx = 0_i64
      asm("xorq $0, $0
         pcmpeqd %xmm3, %xmm3
           1:
           movdqu ($2, $0, 8), %xmm0
           movdqa %xmm0, %xmm1
           pclmulqdq $$0x00, %xmm3, %xmm0
           pclmulqdq $$0x11, %xmm3, %xmm1
           punpcklqdq %xmm1, %xmm0
           movdqu %xmm0, ($1, $0, 8)
           addq $$2, $0
           cmpq $3, $0
           jl 1b"
              : "=&r"(idx)
              : "r"(dst), "r"(src), "r"(limit_i64)
              : "xmm0", "xmm1", "xmm3", "cc", "memory" : "volatile")
    end
    if vec_limit < len
      dst[vec_limit] = prefix_xor_u64_pclmul(src[vec_limit])
    end
  end

  # --- Castagnoli CRC-32C (AVX-512 VPCLMULQDQ, AVX2 VPCLMULQDQ, SSE PCLMULQDQ) ---

  @[TargetFeature("+avx512f,+avx512dq,+avx512vl,+vpclmulqdq")]
  def self.crc32c_avx512(data : Pointer(UInt8), len : Int32, init : UInt32) : UInt32
    return SIMD::Scalar.crc32c_raw(data, len, init) if len < 16
    return crc32c_pclmul(data, len, init) if len < 64

    crc_in = init ^ 0xFFFF_FFFF_u32
    crc_out = 0_u32
    k512 = CRC_K512.to_unsafe
    k128 = CRC_K128.to_unsafe
    k64_mu = CRC_K64_MU.to_unsafe
    poly_mask = CRC_POLY_MASK32.to_unsafe
    limit64 = (len & ~63).to_i64
    limit16 = (len & ~15).to_i64
    off = 64_i64

    asm("movq $$64, $1
         vmovdqu64 ($2), %zmm0
         vmovd $3, %xmm1
         vpxorq %zmm1, %zmm0, %zmm0
         vbroadcasti32x4 ($4), %zmm2
         cmpq $8, $1
         jge 2f
         1:
         vpclmulqdq $$0x00, %zmm2, %zmm0, %zmm3
         vpclmulqdq $$0x11, %zmm2, %zmm0, %zmm0
         vpxorq %zmm3, %zmm0, %zmm0
         vpxorq ($2, $1), %zmm0, %zmm0
         addq $$64, $1
         cmpq $8, $1
         jl 1b
         2:
         vmovdqu ($5), %xmm2
         vextracti32x4 $$1, %zmm0, %xmm1
         vextracti32x4 $$2, %zmm0, %xmm3
         vextracti32x4 $$3, %zmm0, %xmm4
         vpclmulqdq $$0x00, %xmm2, %xmm0, %xmm5
         vpclmulqdq $$0x11, %xmm2, %xmm0, %xmm0
         vpxor %xmm5, %xmm0, %xmm0
         vpxor %xmm1, %xmm0, %xmm0
         vpclmulqdq $$0x00, %xmm2, %xmm0, %xmm5
         vpclmulqdq $$0x11, %xmm2, %xmm0, %xmm0
         vpxor %xmm5, %xmm0, %xmm0
         vpxor %xmm3, %xmm0, %xmm0
         vpclmulqdq $$0x00, %xmm2, %xmm0, %xmm5
         vpclmulqdq $$0x11, %xmm2, %xmm0, %xmm0
         vpxor %xmm5, %xmm0, %xmm0
         vpxor %xmm4, %xmm0, %xmm0
         cmpq $9, $1
         jge 4f
         3:
         vpclmulqdq $$0x00, %xmm2, %xmm0, %xmm5
         vpclmulqdq $$0x11, %xmm2, %xmm0, %xmm0
         vpxor %xmm5, %xmm0, %xmm0
         vpxor ($2, $1), %xmm0, %xmm0
         addq $$16, $1
         cmpq $9, $1
         jl 3b
         4:
         vmovdqu ($6), %xmm3
         vmovdqu ($7), %xmm5
         vpsrldq $$8, %xmm5, %xmm4
         vpsrldq $$8, %xmm0, %xmm1
         vpclmulqdq $$0x10, %xmm2, %xmm0, %xmm0
         vpxor %xmm1, %xmm0, %xmm0
         vpsrldq $$4, %xmm0, %xmm1
         vpand %xmm4, %xmm0, %xmm0
         vpclmulqdq $$0x00, %xmm3, %xmm0, %xmm0
         vpxor %xmm1, %xmm0, %xmm0
         vpand %xmm4, %xmm0, %xmm1
         vpclmulqdq $$0x10, %xmm3, %xmm1, %xmm1
         vpand %xmm4, %xmm1, %xmm1
         vpclmulqdq $$0x00, %xmm5, %xmm1, %xmm1
         vpxor %xmm1, %xmm0, %xmm0
         vpsrldq $$4, %xmm0, %xmm0
         vmovd %xmm0, $0
         vzeroupper"
            : "=&r"(crc_out), "=&r"(off)
            : "r"(data), "r"(crc_in), "r"(k512), "r"(k128), "r"(k64_mu), "r"(poly_mask), "r"(limit64), "r"(limit16)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")

    rem = len - limit16.to_i32
    return crc_out ^ 0xFFFF_FFFF_u32 if rem == 0
    SIMD::Scalar.crc32c_raw(data + limit16.to_i32, rem, crc_out ^ 0xFFFF_FFFF_u32)
  end

  @[TargetFeature("+avx2,+vpclmulqdq")]
  def self.crc32c_avx2(data : Pointer(UInt8), len : Int32, init : UInt32) : UInt32
    return SIMD::Scalar.crc32c_raw(data, len, init) if len < 16
    return crc32c_pclmul(data, len, init) if len < 64

    crc_in = init ^ 0xFFFF_FFFF_u32
    crc_out = 0_u32
    k512 = CRC_K512.to_unsafe
    k128 = CRC_K128.to_unsafe
    k64_mu = CRC_K64_MU.to_unsafe
    poly_mask = CRC_POLY_MASK32.to_unsafe
    limit64 = (len & ~63).to_i64
    limit16 = (len & ~15).to_i64
    off = 64_i64

    asm("movq $$64, $1
         vmovdqu ($2), %ymm0
         vmovdqu 32($2), %ymm1
         vmovd $3, %xmm2
         vpxor %ymm2, %ymm0, %ymm0
         vbroadcasti128 ($4), %ymm2
         cmpq $8, $1
         jge 2f
         1:
         vpclmulqdq $$0x00, %ymm2, %ymm0, %ymm3
         vpclmulqdq $$0x11, %ymm2, %ymm0, %ymm0
         vpxor %ymm3, %ymm0, %ymm0
         vpxor ($2, $1), %ymm0, %ymm0
         vpclmulqdq $$0x00, %ymm2, %ymm1, %ymm4
         vpclmulqdq $$0x11, %ymm2, %ymm1, %ymm1
         vpxor %ymm4, %ymm1, %ymm1
         vpxor 32($2, $1), %ymm1, %ymm1
         addq $$64, $1
         cmpq $8, $1
         jl 1b
         2:
         vmovdqu ($5), %xmm2
         vextracti128 $$1, %ymm0, %xmm3
         vextracti128 $$1, %ymm1, %xmm4
         vpclmulqdq $$0x00, %xmm2, %xmm0, %xmm5
         vpclmulqdq $$0x11, %xmm2, %xmm0, %xmm0
         vpxor %xmm5, %xmm0, %xmm0
         vpxor %xmm3, %xmm0, %xmm0
         vpclmulqdq $$0x00, %xmm2, %xmm0, %xmm5
         vpclmulqdq $$0x11, %xmm2, %xmm0, %xmm0
         vpxor %xmm5, %xmm0, %xmm0
         vpxor %xmm1, %xmm0, %xmm0
         vpclmulqdq $$0x00, %xmm2, %xmm0, %xmm5
         vpclmulqdq $$0x11, %xmm2, %xmm0, %xmm0
         vpxor %xmm5, %xmm0, %xmm0
         vpxor %xmm4, %xmm0, %xmm0
         cmpq $9, $1
         jge 4f
         3:
         vpclmulqdq $$0x00, %xmm2, %xmm0, %xmm5
         vpclmulqdq $$0x11, %xmm2, %xmm0, %xmm0
         vpxor %xmm5, %xmm0, %xmm0
         vpxor ($2, $1), %xmm0, %xmm0
         addq $$16, $1
         cmpq $9, $1
         jl 3b
         4:
         vmovdqu ($6), %xmm3
         vmovdqu ($7), %xmm5
         vpsrldq $$8, %xmm5, %xmm4
         vpsrldq $$8, %xmm0, %xmm1
         vpclmulqdq $$0x10, %xmm2, %xmm0, %xmm0
         vpxor %xmm1, %xmm0, %xmm0
         vpsrldq $$4, %xmm0, %xmm1
         vpand %xmm4, %xmm0, %xmm0
         vpclmulqdq $$0x00, %xmm3, %xmm0, %xmm0
         vpxor %xmm1, %xmm0, %xmm0
         vpand %xmm4, %xmm0, %xmm1
         vpclmulqdq $$0x10, %xmm3, %xmm1, %xmm1
         vpand %xmm4, %xmm1, %xmm1
         vpclmulqdq $$0x00, %xmm5, %xmm1, %xmm1
         vpxor %xmm1, %xmm0, %xmm0
         vpsrldq $$4, %xmm0, %xmm0
         vmovd %xmm0, $0
         vzeroupper"
            : "=&r"(crc_out), "=&r"(off)
            : "r"(data), "r"(crc_in), "r"(k512), "r"(k128), "r"(k64_mu), "r"(poly_mask), "r"(limit64), "r"(limit16)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")

    rem = len - limit16.to_i32
    return crc_out ^ 0xFFFF_FFFF_u32 if rem == 0
    SIMD::Scalar.crc32c_raw(data + limit16.to_i32, rem, crc_out ^ 0xFFFF_FFFF_u32)
  end

  @[TargetFeature("+pclmul")]
  def self.crc32c_pclmul(data : Pointer(UInt8), len : Int32, init : UInt32) : UInt32
    return SIMD::Scalar.crc32c_raw(data, len, init) if len < 16

    crc_in = init ^ 0xFFFF_FFFF_u32
    crc_out = 0_u32
    k512 = CRC_K512.to_unsafe
    k128 = CRC_K128.to_unsafe
    k64_mu = CRC_K64_MU.to_unsafe
    poly_mask = CRC_POLY_MASK32.to_unsafe
    limit64 = (len & ~63).to_i64
    limit16 = (len & ~15).to_i64

    if len >= 64
      off = 64_i64
      asm("movq $$64, $1
           movdqu ($2), %xmm0
           movdqu 16($2), %xmm1
           movdqu 32($2), %xmm2
           movdqu 48($2), %xmm3
           movd $3, %xmm5
           pxor %xmm5, %xmm0
           movdqu ($4), %xmm4
           cmpq $8, $1
           jge 2f
           1:
           movdqa %xmm0, %xmm5
           pclmulqdq $$0x00, %xmm4, %xmm0
           pclmulqdq $$0x11, %xmm4, %xmm5
           movdqu ($2, $1), %xmm6
           pxor %xmm5, %xmm0
           pxor %xmm6, %xmm0
           movdqa %xmm1, %xmm5
           pclmulqdq $$0x00, %xmm4, %xmm1
           pclmulqdq $$0x11, %xmm4, %xmm5
           movdqu 16($2, $1), %xmm6
           pxor %xmm5, %xmm1
           pxor %xmm6, %xmm1
           movdqa %xmm2, %xmm5
           pclmulqdq $$0x00, %xmm4, %xmm2
           pclmulqdq $$0x11, %xmm4, %xmm5
           movdqu 32($2, $1), %xmm6
           pxor %xmm5, %xmm2
           pxor %xmm6, %xmm2
           movdqa %xmm3, %xmm5
           pclmulqdq $$0x00, %xmm4, %xmm3
           pclmulqdq $$0x11, %xmm4, %xmm5
           movdqu 48($2, $1), %xmm6
           pxor %xmm5, %xmm3
           pxor %xmm6, %xmm3
           addq $$64, $1
           cmpq $8, $1
           jl 1b
           2:
           movdqu ($5), %xmm4
           movdqa %xmm0, %xmm5
           pclmulqdq $$0x00, %xmm4, %xmm0
           pclmulqdq $$0x11, %xmm4, %xmm5
           pxor %xmm5, %xmm0
           pxor %xmm1, %xmm0
           movdqa %xmm0, %xmm5
           pclmulqdq $$0x00, %xmm4, %xmm0
           pclmulqdq $$0x11, %xmm4, %xmm5
           pxor %xmm5, %xmm0
           pxor %xmm2, %xmm0
           movdqa %xmm0, %xmm5
           pclmulqdq $$0x00, %xmm4, %xmm0
           pclmulqdq $$0x11, %xmm4, %xmm5
           pxor %xmm5, %xmm0
           pxor %xmm3, %xmm0
           cmpq $9, $1
           jge 4f
           3:
           movdqa %xmm0, %xmm5
           pclmulqdq $$0x00, %xmm4, %xmm0
           pclmulqdq $$0x11, %xmm4, %xmm5
           movdqu ($2, $1), %xmm6
           pxor %xmm5, %xmm0
           pxor %xmm6, %xmm0
           addq $$16, $1
           cmpq $9, $1
           jl 3b
           4:
           movdqu ($6), %xmm3
           movdqu ($7), %xmm5
           movdqa %xmm5, %xmm2
           psrldq $$8, %xmm2
           movdqa %xmm0, %xmm1
           psrldq $$8, %xmm1
           pclmulqdq $$0x10, %xmm4, %xmm0
           pxor %xmm1, %xmm0
           movdqa %xmm0, %xmm1
           psrldq $$4, %xmm1
           pand %xmm2, %xmm0
           pclmulqdq $$0x00, %xmm3, %xmm0
           pxor %xmm1, %xmm0
           movdqa %xmm0, %xmm1
           pand %xmm2, %xmm1
           pclmulqdq $$0x10, %xmm3, %xmm1
           pand %xmm2, %xmm1
           pclmulqdq $$0x00, %xmm5, %xmm1
           pxor %xmm1, %xmm0
           psrldq $$4, %xmm0
           movd %xmm0, $0"
              : "=&r"(crc_out), "=&r"(off)
              : "r"(data), "r"(crc_in), "r"(k512), "r"(k128), "r"(k64_mu), "r"(poly_mask), "r"(limit64), "r"(limit16)
              : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "cc", "memory" : "volatile")
    else
      off = 16_i64
      asm("movq $$16, $1
           movdqu ($2), %xmm0
           movd $3, %xmm5
           pxor %xmm5, %xmm0
           movdqu ($4), %xmm4
           cmpq $7, $1
           jge 4f
           3:
           movdqa %xmm0, %xmm5
           pclmulqdq $$0x00, %xmm4, %xmm0
           pclmulqdq $$0x11, %xmm4, %xmm5
           movdqu ($2, $1), %xmm1
           pxor %xmm5, %xmm0
           pxor %xmm1, %xmm0
           addq $$16, $1
           cmpq $7, $1
           jl 3b
           4:
           movdqu ($5), %xmm3
           movdqu ($6), %xmm5
           movdqa %xmm5, %xmm2
           psrldq $$8, %xmm2
           movdqa %xmm0, %xmm1
           psrldq $$8, %xmm1
           pclmulqdq $$0x10, %xmm4, %xmm0
           pxor %xmm1, %xmm0
           movdqa %xmm0, %xmm1
           psrldq $$4, %xmm1
           pand %xmm2, %xmm0
           pclmulqdq $$0x00, %xmm3, %xmm0
           pxor %xmm1, %xmm0
           movdqa %xmm0, %xmm1
           pand %xmm2, %xmm1
           pclmulqdq $$0x10, %xmm3, %xmm1
           pand %xmm2, %xmm1
           pclmulqdq $$0x00, %xmm5, %xmm1
           pxor %xmm1, %xmm0
           psrldq $$4, %xmm0
           movd %xmm0, $0"
              : "=&r"(crc_out), "=&r"(off)
              : "r"(data), "r"(crc_in), "r"(k128), "r"(k64_mu), "r"(poly_mask), "r"(limit16)
              : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "cc", "memory" : "volatile")
    end

    rem = len - limit16.to_i32
    return crc_out ^ 0xFFFF_FFFF_u32 if rem == 0
    SIMD::Scalar.crc32c_raw(data + limit16.to_i32, rem, crc_out ^ 0xFFFF_FFFF_u32)
  end

  # --- GFNI Byte-Wise Affine Transform (AVX-512 GFNI, AVX2 GFNI, Legacy SSE GFNI) ---

  @[TargetFeature("+avx512f,+avx512bw,+avx512vl,+gfni")]
  def self.gf2p8affine_avx512(dst : Pointer(UInt8), src : Pointer(UInt8), len : Int32, matrix : UInt64, imm : UInt8) : Nil
    imm_u32 = imm.to_u32
    vec_limit = (len & ~63).to_i64
    rem = len & 63
    tail_mask = rem == 0 ? 0_u64 : (~0_u64 >> (64 - rem))
    idx = 0_i64

    asm("xorq $0, $0
         vpbroadcastq $3, %zmm1
         vpbroadcastb $4, %zmm2
         cmpq $5, $0
         jge 2f
         1:
         vmovdqu8 ($2, $0), %zmm0
         vgf2p8affineqb $$0, %zmm1, %zmm0, %zmm0
         vpxorq %zmm2, %zmm0, %zmm0
         vmovdqu8 %zmm0, ($1, $0)
         addq $$64, $0
         cmpq $5, $0
         jl 1b
         2:
         testq $6, $6
         jz 3f
         kmovq $6, %k1
         vmovdqu8 ($2, $0), %zmm0{%k1}{z}
         vgf2p8affineqb $$0, %zmm1, %zmm0, %zmm0
         vpxorq %zmm2, %zmm0, %zmm0
         vmovdqu8 %zmm0, ($1, $0){%k1}
         3:
         vzeroupper"
            : "=&r"(idx)
            : "r"(dst), "r"(src), "r"(matrix), "r"(imm_u32), "r"(vec_limit), "r"(tail_mask)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "k1", "cc", "memory" : "volatile")
  end

  @[TargetFeature("+avx2,+gfni")]
  def self.gf2p8affine_avx2(dst : Pointer(UInt8), src : Pointer(UInt8), len : Int32, matrix : UInt64, imm : UInt8) : Nil
    imm_u32 = imm.to_u32
    vec_limit = len & ~31
    if vec_limit > 0
      limit_i64 = vec_limit.to_i64
      idx = 0_i64
      asm("xorq $0, $0
           vmovq $3, %xmm1
           vpbroadcastq %xmm1, %ymm1
           vmovd $4, %xmm2
           vpbroadcastb %xmm2, %ymm2
           1:
           vmovdqu ($2, $0), %ymm0
           vgf2p8affineqb $$0, %ymm1, %ymm0, %ymm0
           vpxor %ymm2, %ymm0, %ymm0
           vmovdqu %ymm0, ($1, $0)
           addq $$32, $0
           cmpq $5, $0
           jl 1b
           vzeroupper"
              : "=&r"(idx)
              : "r"(dst), "r"(src), "r"(matrix), "r"(imm_u32), "r"(limit_i64)
              : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    end
    rem = len - vec_limit
    if rem > 0
      gf2p8affine_sse_gfni(dst + vec_limit, src + vec_limit, rem, matrix, imm)
    end
  end

  @[TargetFeature("+gfni")]
  def self.gf2p8affine_sse_gfni(dst : Pointer(UInt8), src : Pointer(UInt8), len : Int32, matrix : UInt64, imm : UInt8) : Nil
    vec_limit = len & ~15
    if vec_limit > 0
      imm64 = imm.to_u64 &* 0x0101_0101_0101_0101_u64
      limit_i64 = vec_limit.to_i64
      idx = 0_i64
      asm("xorq $0, $0
           movq $3, %xmm1
           punpcklqdq %xmm1, %xmm1
           movq $4, %xmm2
           punpcklqdq %xmm2, %xmm2
           1:
           movdqu ($2, $0), %xmm0
           gf2p8affineqb $$0, %xmm1, %xmm0
           pxor %xmm2, %xmm0
           movdqu %xmm0, ($1, $0)
           addq $$16, $0
           cmpq $5, $0
           jl 1b"
              : "=&r"(idx)
              : "r"(dst), "r"(src), "r"(matrix), "r"(imm64), "r"(limit_i64)
              : "xmm0", "xmm1", "xmm2", "cc", "memory" : "volatile")
    end
    i = vec_limit
    while i < len
      dst[i] = SIMD::Scalar.gf2p8affine_byte(src[i], matrix, imm)
      i += 1
    end
  end

  # --- Split-Nibble LUT Kernels (Non-GFNI AVX2 / SSSE3 fallback for gf2p8affine & bit_reverse_bytes) ---

  @[TargetFeature("+avx2")]
  def self.nibble_lut_avx2(dst : Pointer(UInt8), src : Pointer(UInt8), len : Int32, lo_lut : Pointer(UInt8), hi_lut : Pointer(UInt8)) : Nil
    vec_limit = len & ~31
    if vec_limit > 0
      limit_i64 = vec_limit.to_i64
      mask_0f = MASK_0F_16.to_unsafe
      idx = 0_i64
      asm("xorq $0, $0
           vbroadcasti128 ($3), %ymm1
           vbroadcasti128 ($4), %ymm2
           vbroadcasti128 ($5), %ymm3
           1:
           vmovdqu ($2, $0), %ymm0
           vpand %ymm3, %ymm0, %ymm4
           vpsrlw $$4, %ymm0, %ymm5
           vpand %ymm3, %ymm5, %ymm5
           vpshufb %ymm4, %ymm1, %ymm4
           vpshufb %ymm5, %ymm2, %ymm5
           vpxor %ymm5, %ymm4, %ymm0
           vmovdqu %ymm0, ($1, $0)
           addq $$32, $0
           cmpq $6, $0
           jl 1b
           vzeroupper"
              : "=&r"(idx)
              : "r"(dst), "r"(src), "r"(lo_lut), "r"(hi_lut), "r"(mask_0f), "r"(limit_i64)
              : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    end
    i = vec_limit
    while i < len
      b = src[i]
      dst[i] = lo_lut[b & 0x0f_u8] ^ hi_lut[b >> 4]
      i += 1
    end
  end

  @[TargetFeature("+ssse3")]
  def self.nibble_lut_ssse3(dst : Pointer(UInt8), src : Pointer(UInt8), len : Int32, lo_lut : Pointer(UInt8), hi_lut : Pointer(UInt8)) : Nil
    vec_limit = len & ~15
    if vec_limit > 0
      limit_i64 = vec_limit.to_i64
      mask_0f = MASK_0F_16.to_unsafe
      idx = 0_i64
      asm("xorq $0, $0
           movdqu ($3), %xmm1
           movdqu ($4), %xmm2
           movdqu ($5), %xmm3
           1:
           movdqu ($2, $0), %xmm0
           movdqa %xmm0, %xmm4
           pand %xmm3, %xmm4
           movdqa %xmm0, %xmm5
           psrlw $$4, %xmm5
           pand %xmm3, %xmm5
           movdqa %xmm1, %xmm0
           pshufb %xmm4, %xmm0
           movdqa %xmm2, %xmm4
           pshufb %xmm5, %xmm4
           pxor %xmm4, %xmm0
           movdqu %xmm0, ($1, $0)
           addq $$16, $0
           cmpq $6, $0
           jl 1b"
              : "=&r"(idx)
              : "r"(dst), "r"(src), "r"(lo_lut), "r"(hi_lut), "r"(mask_0f), "r"(limit_i64)
              : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "cc", "memory" : "volatile")
    end
    i = vec_limit
    while i < len
      b = src[i]
      dst[i] = lo_lut[b & 0x0f_u8] ^ hi_lut[b >> 4]
      i += 1
    end
  end

  def self.gf2p8affine_avx2_lut(dst : Pointer(UInt8), src : Pointer(UInt8), len : Int32, matrix : UInt64, imm : UInt8) : Nil
    lo_lut = uninitialized StaticArray(UInt8, 16)
    hi_lut = uninitialized StaticArray(UInt8, 16)
    i = 0
    while i < 16
      lo_lut.to_unsafe[i] = SIMD::Scalar.gf2p8affine_byte(i.to_u8, matrix, imm)
      hi_lut.to_unsafe[i] = SIMD::Scalar.gf2p8affine_byte((i << 4).to_u8, matrix, 0_u8)
      i += 1
    end
    nibble_lut_avx2(dst, src, len, lo_lut.to_unsafe, hi_lut.to_unsafe)
  end

  def self.gf2p8affine_ssse3_lut(dst : Pointer(UInt8), src : Pointer(UInt8), len : Int32, matrix : UInt64, imm : UInt8) : Nil
    lo_lut = uninitialized StaticArray(UInt8, 16)
    hi_lut = uninitialized StaticArray(UInt8, 16)
    i = 0
    while i < 16
      lo_lut.to_unsafe[i] = SIMD::Scalar.gf2p8affine_byte(i.to_u8, matrix, imm)
      hi_lut.to_unsafe[i] = SIMD::Scalar.gf2p8affine_byte((i << 4).to_u8, matrix, 0_u8)
      i += 1
    end
    nibble_lut_ssse3(dst, src, len, lo_lut.to_unsafe, hi_lut.to_unsafe)
  end

  def self.bit_reverse_bytes_avx2_lut(dst : Pointer(UInt8), src : Pointer(UInt8), len : Int32) : Nil
    nibble_lut_avx2(dst, src, len, LUT_BITREV_LO.to_unsafe, LUT_BITREV_HI.to_unsafe)
  end

  def self.bit_reverse_bytes_ssse3_lut(dst : Pointer(UInt8), src : Pointer(UInt8), len : Int32) : Nil
    nibble_lut_ssse3(dst, src, len, LUT_BITREV_LO.to_unsafe, LUT_BITREV_HI.to_unsafe)
  end
end
