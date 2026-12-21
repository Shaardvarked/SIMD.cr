# x86-64 clmul kernels for the avx512 tier, originally split from
# backends/x86/clmul.cr by tools/x86_backend_layout.cr (see
# docs/ARCHITECTURE.md, "Backend Directory Layout").
module SIMD::X86::CLMUL
  # --- Batch prefix_xor (vpunpcklqdq / punpcklqdq lane merge; full clobbers and vzeroupper) ---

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
      SIMD::X86.finish_win64_avx
    end
    i = vec_limit
    while i < len
      dst[i] = prefix_xor_u64_pclmul(src[i])
      i += 1
    end
  end

  # --- Castagnoli CRC-32C (AVX-512 VPCLMULQDQ; AVX2 and SSE PCLMULQDQ in avx2/, sse2/) ---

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
    SIMD::X86.finish_win64_avx

    rem = len - limit16.to_i32
    return crc_out ^ 0xFFFF_FFFF_u32 if rem == 0
    SIMD::Scalar.crc32c_raw(data + limit16.to_i32, rem, crc_out ^ 0xFFFF_FFFF_u32)
  end

  # --- GFNI byte-wise affine transform (AVX-512; AVX2 and legacy SSE GFNI in avx2/, sse2/) ---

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
    SIMD::X86.finish_win64_avx
  end
end
