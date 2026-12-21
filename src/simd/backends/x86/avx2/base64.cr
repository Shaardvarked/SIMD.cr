# x86-64 base64 kernels for the avx2 tier, originally split from
# backends/x86/base64.cr by tools/x86_backend_layout.cr (see
# docs/ARCHITECTURE.md, "Backend Directory Layout").
module SIMD::X86::Base64
  # =========================================================================
  # AVX2 encode (24B -> 32B, two 16B loads under src_idx + 28 <= src_len)
  # =========================================================================

  @[TargetFeature("+avx2")]
  def self.encode_avx2(dst : Pointer(UInt8), src : Pointer(UInt8), src_len : Int32, urlsafe : Bool) : Tuple(Int32, Int32)
    return {0, 0} if src_len < 28
    limit = (src_len - 28).to_i64
    lut_ptr = urlsafe ? ENC_LUT_URL_32.to_unsafe : ENC_LUT_STD_32.to_unsafe
    consts_ptr = ENC_CONSTS_32.to_unsafe
    s_idx = 0_i64
    d_idx = 0_i64
    asm("xorq $0, $0
         xorq $1, $1
         vmovdqu ($5), %ymm2
         vmovdqu ($4), %ymm3
         vmovdqu 32($5), %ymm4
         vmovdqu 64($5), %ymm5
         vmovdqu 96($5), %ymm6
         vmovdqu 128($5), %ymm7
         vmovdqu 160($5), %ymm8
         vmovdqu 192($5), %ymm9
         vmovdqu 224($5), %ymm10
         1:
         vmovdqu ($3, $0), %xmm0
         vmovdqu 12($3, $0), %xmm1
         vinserti128 $$1, %xmm1, %ymm0, %ymm0
         vpshufb %ymm2, %ymm0, %ymm0
         vpand %ymm4, %ymm0, %ymm1
         vpmulhuw %ymm5, %ymm1, %ymm1
         vpand %ymm6, %ymm0, %ymm0
         vpmullw %ymm7, %ymm0, %ymm0
         vpor %ymm1, %ymm0, %ymm0
         vpsubusb %ymm8, %ymm0, %ymm1
         vpcmpgtb %ymm0, %ymm9, %ymm11
         vpand %ymm10, %ymm11, %ymm11
         vpor %ymm11, %ymm1, %ymm1
         vpshufb %ymm1, %ymm3, %ymm1
         vpaddb %ymm1, %ymm0, %ymm0
         vmovdqu %ymm0, ($2, $1)
         addq $$24, $0
         addq $$32, $1
         cmpq $6, $0
         jle 1b
         vzeroupper"
            : "=&r"(s_idx), "=&r"(d_idx)
            : "r"(dst), "r"(src), "r"(lut_ptr), "r"(consts_ptr), "r"(limit)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
    {s_idx.to_i32, d_idx.to_i32}
  end

  # =========================================================================
  # AVX2 decode (32B -> 24B, 24B stored as 16B + 8B, nothing written past it)
  # =========================================================================

  @[TargetFeature("+avx2")]
  def self.decode_avx2(dst : Pointer(UInt8), src : Pointer(UInt8), full_body_len : Int32, urlsafe : Bool) : Tuple(Int32, Int32, Bool)
    return {0, 0, true} if full_body_len < 32
    limit = (full_body_len - 32).to_i64
    tables_ptr = urlsafe ? DEC_URL_TABLES.to_unsafe : DEC_STD_TABLES.to_unsafe
    consts_ptr = DEC_CONSTS_32.to_unsafe
    s_idx = 0_i64
    d_idx = 0_i64
    err = 0_i32
    asm("xorq $0, $0
         xorq $1, $1
         xorl $2, $2
         vmovdqu ($5), %ymm3
         vmovdqu 32($5), %ymm4
         vmovdqu 64($5), %ymm5
         vmovdqu 96($5), %ymm11
         vmovdqu 128($5), %ymm12
         vmovdqu ($6), %ymm6
         vmovdqu 32($6), %ymm7
         vmovdqu 64($6), %ymm8
         vmovdqu 96($6), %ymm9
         vmovdqu 128($6), %ymm10
         1:
         vmovdqu ($4, $0), %ymm0
         vpand %ymm6, %ymm0, %ymm1
         vpsrld $$4, %ymm0, %ymm2
         vpand %ymm6, %ymm2, %ymm2
         vpshufb %ymm1, %ymm3, %ymm13
         vpshufb %ymm2, %ymm4, %ymm14
         vptest %ymm13, %ymm14
         jnz 2f
         vpshufb %ymm2, %ymm5, %ymm13
         vpcmpeqb %ymm11, %ymm0, %ymm14
         vpand %ymm12, %ymm14, %ymm14
         vpaddb %ymm14, %ymm13, %ymm13
         vpaddb %ymm13, %ymm0, %ymm0
         vpmaddubsw %ymm7, %ymm0, %ymm0
         vpmaddwd %ymm8, %ymm0, %ymm0
         vpshufb %ymm9, %ymm0, %ymm0
         vpermd %ymm0, %ymm10, %ymm0
         vmovdqu %xmm0, ($3, $1)
         vextracti128 $$1, %ymm0, %xmm1
         vmovq %xmm1, 16($3, $1)
         addq $$32, $0
         addq $$24, $1
         cmpq $7, $0
         jle 1b
         jmp 3f
         2:
         movl $$1, $2
         3:
         vzeroupper"
            : "=&r"(s_idx), "=&r"(d_idx), "=&r"(err)
            : "r"(dst), "r"(src), "r"(tables_ptr), "r"(consts_ptr), "r"(limit)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
    {s_idx.to_i32, d_idx.to_i32, err == 0}
  end
end
