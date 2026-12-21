# x86-64 clmul kernels for the avx2 tier, originally split from
# backends/x86/clmul.cr by tools/x86_backend_layout.cr (see
# docs/ARCHITECTURE.md, "Backend Directory Layout").
module SIMD::X86::CLMUL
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
      SIMD::X86.finish_win64_avx
    end
    i = vec_limit
    while i < len
      dst[i] = prefix_xor_u64_pclmul(src[i])
      i += 1
    end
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
    SIMD::X86.finish_win64_avx

    rem = len - limit16.to_i32
    return crc_out ^ 0xFFFF_FFFF_u32 if rem == 0
    SIMD::Scalar.crc32c_raw(data + limit16.to_i32, rem, crc_out ^ 0xFFFF_FFFF_u32)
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
      SIMD::X86.finish_win64_avx
    end
    rem = len - vec_limit
    if rem > 0
      gf2p8affine_sse_gfni(dst + vec_limit, src + vec_limit, rem, matrix, imm)
    end
  end

  # --- Split-nibble LUT kernels (non-GFNI AVX2 / SSSE3 fallback for gf2p8affine and bit_reverse_bytes) ---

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
      SIMD::X86.finish_win64_avx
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

  def self.bit_reverse_bytes_avx2_lut(dst : Pointer(UInt8), src : Pointer(UInt8), len : Int32) : Nil
    nibble_lut_avx2(dst, src, len, LUT_BITREV_LO.to_unsafe, LUT_BITREV_HI.to_unsafe)
  end
end
