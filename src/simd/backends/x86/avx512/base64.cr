# x86-64 base64 kernels for the avx512 tier, originally split from
# backends/x86/base64.cr by tools/x86_backend_layout.cr (see
# docs/ARCHITECTURE.md, "Backend Directory Layout").
module SIMD::X86::Base64
  # =========================================================================
  # AVX-512VBMI encode (48B -> 64B, exact masked load, single vpermb lookup)
  # =========================================================================

  @[TargetFeature("+avx512f,+avx512bw,+avx512vl,+avx512vbmi")]
  def self.encode_avx512vbmi(dst : Pointer(UInt8), src : Pointer(UInt8), src_len : Int32, urlsafe : Bool) : Tuple(Int32, Int32)
    return {0, 0} if src_len < 48
    limit = (src_len - 48).to_i64
    alpha_ptr = urlsafe ? URL_ALPHABET.to_unsafe : STD_ALPHABET.to_unsafe
    shuf_ptr = AVX512_ENC_SHUF.to_unsafe
    s_idx = 0_i64
    d_idx = 0_i64
    asm("xorq $0, $0
         xorq $1, $1
         movabsq $$0x0000FFFFFFFFFFFF, %rax
         kmovq %rax, %k1
         vmovdqu8 ($5), %zmm7
         vmovdqu8 ($4), %zmm6
         movl $$0x0FC0FC00, %eax
         vpbroadcastd %eax, %zmm2
         movl $$0x04000040, %eax
         vpbroadcastd %eax, %zmm3
         movl $$0x003F03F0, %eax
         vpbroadcastd %eax, %zmm4
         movl $$0x01000010, %eax
         vpbroadcastd %eax, %zmm5
         1:
         vmovdqu8 ($3, $0), %zmm0{%k1}{z}
         vpermb %zmm0, %zmm7, %zmm0
         vpandd %zmm2, %zmm0, %zmm1
         vpmulhuw %zmm3, %zmm1, %zmm1
         vpandd %zmm4, %zmm0, %zmm0
         vpmullw %zmm5, %zmm0, %zmm0
         vpord %zmm1, %zmm0, %zmm0
         vpermb %zmm6, %zmm0, %zmm0
         vmovdqu8 %zmm0, ($2, $1)
         addq $$48, $0
         addq $$64, $1
         cmpq $6, $0
         jle 1b
         vzeroupper"
            : "=&r"(s_idx), "=&r"(d_idx)
            : "r"(dst), "r"(src), "r"(alpha_ptr), "r"(shuf_ptr), "r"(limit)
            : "rax", "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "k1", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
    {s_idx.to_i32, d_idx.to_i32}
  end

  # =========================================================================
  # AVX-512VBMI decode (64B -> 48B, vpermi2b + raw bit-7 OR + masked store)
  # =========================================================================

  @[TargetFeature("+avx512f,+avx512bw,+avx512vl,+avx512vbmi")]
  def self.decode_avx512vbmi(dst : Pointer(UInt8), src : Pointer(UInt8), full_body_len : Int32, urlsafe : Bool) : Tuple(Int32, Int32, Bool)
    return {0, 0, true} if full_body_len < 64
    limit = (full_body_len - 64).to_i64
    lo_ptr = urlsafe ? DEC_LUT_URL_LO.to_unsafe : DEC_LUT_STD_LO.to_unsafe
    hi_ptr = urlsafe ? DEC_LUT_URL_HI.to_unsafe : DEC_LUT_STD_HI.to_unsafe
    pack_ptr = AVX512_DEC_PACK.to_unsafe
    s_idx = 0_i64
    d_idx = 0_i64
    err = 0_i32
    asm("xorq $0, $0
         xorq $1, $1
         xorl $2, $2
         movabsq $$0x0000FFFFFFFFFFFF, %rax
         kmovq %rax, %k1
         vmovdqu8 ($5), %zmm3
         vmovdqu8 ($6), %zmm4
         vmovdqu8 ($7), %zmm5
         movl $$0x01400140, %eax
         vpbroadcastd %eax, %zmm6
         movl $$0x00011000, %eax
         vpbroadcastd %eax, %zmm7
         1:
         vmovdqu8 ($4, $0), %zmm0
         vmovdqa64 %zmm0, %zmm1
         vpermi2b %zmm4, %zmm3, %zmm1
         vporq %zmm0, %zmm1, %zmm2
         vpmovb2m %zmm2, %k2
         kortestq %k2, %k2
         jnz 2f
         vpmaddubsw %zmm6, %zmm1, %zmm1
         vpmaddwd %zmm7, %zmm1, %zmm1
         vpermb %zmm1, %zmm5, %zmm1
         vmovdqu8 %zmm1, ($3, $1){%k1}
         addq $$64, $0
         addq $$48, $1
         cmpq $8, $0
         jle 1b
         jmp 3f
         2:
         movl $$1, $2
         3:
         vzeroupper"
            : "=&r"(s_idx), "=&r"(d_idx), "=&r"(err)
            : "r"(dst), "r"(src), "r"(lo_ptr), "r"(hi_ptr), "r"(pack_ptr), "r"(limit)
            : "rax", "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "k1", "k2", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
    {s_idx.to_i32, d_idx.to_i32, err == 0}
  end
end
