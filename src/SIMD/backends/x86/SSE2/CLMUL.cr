# x86-64 CLMUL kernels in SSE2/ (tiers 1–2, SSE2 and SSE41).
# Split from src/SIMD/backends/x86/CLMUL.cr by tools/x86-backend-layout.cr.
# See "Backend Directory Layout" in docs/ARCHITECTURE.md.
module SIMD::X86::CLMUL
  # --- Scalar 64x64->128 carry-less multiply (SSE2 and PCLMULQDQ only, no SSE4.1) ---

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

  def self.bit_reverse_bytes_ssse3_lut(dst : Pointer(UInt8), src : Pointer(UInt8), len : Int32) : Nil
    nibble_lut_ssse3(dst, src, len, LUT_BITREV_LO.to_unsafe, LUT_BITREV_HI.to_unsafe)
  end
end
