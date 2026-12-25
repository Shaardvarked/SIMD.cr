# x86-64 Base64 kernels in SSE2/ (tiers 1–2, SSE2 and SSE41).
# Split from src/SIMD/backends/x86/Base64.cr by tools/x86-backend-layout.cr.
# See "Backend Directory Layout" in docs/ARCHITECTURE.md.
module SIMD::X86::Base64
  # =========================================================================
  # SSSE3 encode (12B -> 16B, guard src_idx + 16 <= src_len, no over-read)
  # =========================================================================

  @[TargetFeature("+ssse3")]
  def self.encode_ssse3(dst : Pointer(UInt8), src : Pointer(UInt8), src_len : Int32, urlsafe : Bool) : Tuple(Int32, Int32)
    return {0, 0} if src_len < 16
    limit = (src_len - 16).to_i64
    lut_ptr = urlsafe ? ENC_LUT_URL_32.to_unsafe : ENC_LUT_STD_32.to_unsafe
    consts_ptr = ENC_CONSTS_32.to_unsafe
    s_idx = 0_i64
    d_idx = 0_i64
    asm("xorq $0, $0
         xorq $1, $1
         movdqu ($5), %xmm2
         movdqu ($4), %xmm3
         movdqu 32($5), %xmm4
         movdqu 64($5), %xmm5
         movdqu 96($5), %xmm6
         movdqu 128($5), %xmm7
         movdqu 160($5), %xmm8
         movdqu 192($5), %xmm9
         movdqu 224($5), %xmm10
         1:
         movdqu ($3, $0), %xmm0
         pshufb %xmm2, %xmm0
         movdqa %xmm0, %xmm1
         pand %xmm4, %xmm1
         pmulhuw %xmm5, %xmm1
         pand %xmm6, %xmm0
         pmullw %xmm7, %xmm0
         por %xmm1, %xmm0
         movdqa %xmm0, %xmm1
         psubusb %xmm8, %xmm1
         movdqa %xmm9, %xmm11
         pcmpgtb %xmm0, %xmm11
         pand %xmm10, %xmm11
         por %xmm11, %xmm1
         movdqa %xmm3, %xmm11
         pshufb %xmm1, %xmm11
         paddb %xmm11, %xmm0
         movdqu %xmm0, ($2, $1)
         addq $$12, $0
         addq $$16, $1
         cmpq $6, $0
         jle 1b"
            : "=&r"(s_idx), "=&r"(d_idx)
            : "r"(dst), "r"(src), "r"(lut_ptr), "r"(consts_ptr), "r"(limit)
            : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7",
              "xmm8", "xmm9", "xmm10", "xmm11", "cc", "memory" : "volatile")
    {s_idx.to_i32, d_idx.to_i32}
  end

  # =========================================================================
  # SSSE3 decode (16B -> 12B, 12B stored with movq + psrldq + movd)
  # =========================================================================

  @[TargetFeature("+ssse3")]
  def self.decode_ssse3(dst : Pointer(UInt8), src : Pointer(UInt8), full_body_len : Int32, urlsafe : Bool) : Tuple(Int32, Int32, Bool)
    return {0, 0, true} if full_body_len < 16
    limit = (full_body_len - 16).to_i64
    tables_ptr = urlsafe ? DEC_URL_TABLES.to_unsafe : DEC_STD_TABLES.to_unsafe
    consts_ptr = DEC_CONSTS_32.to_unsafe
    s_idx = 0_i64
    d_idx = 0_i64
    err = 0_i32
    asm("xorq $0, $0
         xorq $1, $1
         xorl $2, $2
         movdqu ($5), %xmm3
         movdqu 32($5), %xmm4
         movdqu 64($5), %xmm5
         movdqu 96($5), %xmm10
         movdqu 128($5), %xmm11
         movdqu ($6), %xmm6
         movdqu 32($6), %xmm7
         movdqu 64($6), %xmm8
         movdqu 96($6), %xmm9
         pxor %xmm15, %xmm15
         1:
         movdqu ($4, $0), %xmm0
         movdqa %xmm0, %xmm1
         pand %xmm6, %xmm1
         movdqa %xmm0, %xmm2
         psrld $$4, %xmm2
         pand %xmm6, %xmm2
         movdqa %xmm3, %xmm12
         pshufb %xmm1, %xmm12
         movdqa %xmm4, %xmm13
         pshufb %xmm2, %xmm13
         pand %xmm13, %xmm12
         pcmpeqb %xmm15, %xmm12
         pmovmskb %xmm12, %eax
         cmpl $$0xFFFF, %eax
         jne 2f
         movdqa %xmm5, %xmm12
         pshufb %xmm2, %xmm12
         movdqa %xmm0, %xmm13
         pcmpeqb %xmm10, %xmm13
         pand %xmm11, %xmm13
         paddb %xmm13, %xmm12
         paddb %xmm12, %xmm0
         pmaddubsw %xmm7, %xmm0
         pmaddwd %xmm8, %xmm0
         pshufb %xmm9, %xmm0
         movq %xmm0, ($3, $1)
         psrldq $$8, %xmm0
         movd %xmm0, 8($3, $1)
         addq $$16, $0
         addq $$12, $1
         cmpq $7, $0
         jle 1b
         jmp 3f
         2:
         movl $$1, $2
         3:"
            : "=&r"(s_idx), "=&r"(d_idx), "=&r"(err)
            : "r"(dst), "r"(src), "r"(tables_ptr), "r"(consts_ptr), "r"(limit)
            : "rax", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7",
              "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm15", "cc", "memory" : "volatile")
    {s_idx.to_i32, d_idx.to_i32, err == 0}
  end
end
