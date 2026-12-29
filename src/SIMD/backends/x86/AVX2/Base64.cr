# x86-64 Base64 kernels in AVX2/.
# Split from src/SIMD/backends/x86/Base64.cr by tools/x86-backend-layout.cr.
# See "Backend Directory Layout" in docs/ARCHITECTURE.md.
module SIMD::X86::Base64
  # =========================================================================
  # AVX2 encode (24B -> 32B, two 16B loads under src_idx + 28 <= src_len)
  # =========================================================================

  # Encodes all `n` bytes, at least 1, into `size` characters, which are fewer without padding. 96 bytes at a time while
  # more are left, and then the last 48 at least. Blocks overlap at the end. Up to 24 bytes the SSSE3 kernel is as fast.
  @[NoInline]
  @[TargetFeature("+avx2")]
  def self.encode_avx2(dst : Pointer(UInt8), src : Pointer(UInt8), n : UInt64, size : UInt64, urlsafe : Bool) : Nil
    return encode_ssse3(dst, src, n, size, urlsafe) if n <= 24
    tables = urlsafe ? URL_ENCODE.to_unsafe : STD_ENCODE.to_unsafe
    full = (n &+ 2).unsafe_div(3_u64) &* 4
    lack = full.unsafe_shr(2) &* 3 &- n
    at = 0_u64
    rest = 0_u64
    to = 0_u64
    {% begin %}
      {% at = ENCODE_256_AT.gsub(/PTR/, "$0").gsub(/LUT/, "$8") %}
      {% block = ENCODE_256.gsub(/IN/, "%ymm0").gsub(/IDX/, "%ymm8") %}
      asm({{(ENCODE_SETUP_256.gsub(/LUT/, "$8") + "
           cmpq $$48, $1
           jbe 3f
           cmpq $$96, $1
           jbe 2f
           vmovdqu 32($8), %ymm8" + at.gsub(/DSP/, "0") + "
           jmp 11f
           1:
           vmovdqu -4($0), %ymm0" + block + "
           11:
           vmovdqu %ymm0, ($2)
           vmovdqu 20($0), %ymm0" + block + "
           vmovdqu %ymm0, 32($2)
           vmovdqu 44($0), %ymm0" + block + "
           vmovdqu %ymm0, 64($2)" + at.gsub(/DSP/, "72") + "
           vmovdqu %ymm0, 96($2)
           addq $$96, $0
           subq $$-128, $2
           subq $$96, $1
           cmpq $$96, $1
           ja 1b
           cmpq $$48, $1
           jbe 3f
           2:" + at.gsub(/DSP/, "0") + "
           vmovdqu %ymm0, ($2)" + at.gsub(/DSP/, "24") + "
           vmovdqu %ymm0, 32($2)
           3:
           leaq -48($4, $7), $0
           cmpq $9, $0
           cmovbq $9, $0
           leaq -64($3, $6), $2
           cmpq $3, $2
           cmovbq $3, $2" + at.gsub(/DSP/, "0") + "
           vmovdqu %ymm0, ($2)
           movq $7, %rax
           shlq $$5, %rax
           vmovdqu -24($4, $7), %xmm0
           vinserti128 $$1, -16($4), %ymm0, %ymm0" + ENCODE_256.gsub(/IN/, "%ymm0").gsub(/IDX/, "336($8, %rax)") + "
           vextracti128 $$1, %ymm0, %xmm1
           vpxor 448($8, $7), %xmm1, %xmm1
           vmovdqu %xmm0, -32($3, $6)
           vmovq %xmm1, -16($3, $6)
           movq $5, %rax
           subq $6, %rax
           vpshufb 488($8, %rax), %xmm1, %xmm1
           vmovq %xmm1, -8($3, $5)
           vzeroupper").split("\n").map(&.strip).join("\n")}}
              : "=&r"(at), "=&r"(rest), "=&r"(to)
              : "r"(dst), "r"(src + n), "r"(size), "r"(full), "r"(lack), "r"(tables), "r"(src), "0"(src), "1"(n), "2"(dst)
              : "rax", "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    {% end %}
    SIMD::X86.finish_win64_avx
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
