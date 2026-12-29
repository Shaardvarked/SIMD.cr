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

  # Decodes all `n` characters like the SSSE3 kernel, which also takes up to 32. 128 at a time while more are left, and then
  # the last 64 at least. Blocks overlap at the end.
  @[NoInline]
  @[TargetFeature("+avx2")]
  def self.decode_avx2(dst : Pointer(UInt8), src : Pointer(UInt8), n : UInt64, size : UInt64, urlsafe : Bool) : Bool
    return decode_ssse3(dst, src, n, size, urlsafe) if n <= 32
    tables = urlsafe ? URL_DECODE.to_unsafe : STD_DECODE.to_unsafe
    lack = (0_u64 &- n) & 3
    at = 0_u64
    left = 0_u64
    to = 0_u64
    rest = 0_u64
    bad = 0_u32
    {% begin %}
      {% values = DECODE_VALUES_256.gsub(/IN/, "%ymm0") %}
      {% join = DECODE_JOIN_256.gsub(/IN/, "%ymm0") %}
      {% block = values + join + "\nvpermd %ymm0, %ymm4, %ymm0" %}
      asm({{(DECODE_SETUP_256.gsub(/LUT/, "$8") + "
           cmpq $$64, $1
           jbe 3f
           cmpq $$128, $1
           jbe 2f
           1:
           vmovdqu ($0), %ymm0" + block + "
           vmovdqu %ymm0, ($2)
           vmovdqu 32($0), %ymm0" + block + "
           vmovdqu %ymm0, 24($2)
           vmovdqu 64($0), %ymm0" + block + "
           vmovdqu %ymm0, 48($2)
           vmovdqu 96($0), %ymm0" + block + "
           vextracti128 $$1, %ymm0, %xmm1
           vmovdqu %xmm0, 72($2)
           vmovq %xmm1, 88($2)
           subq $$-128, $0
           addq $$96, $2
           addq $$-128, $1
           cmpq $$128, $1
           ja 1b
           cmpq $$64, $1
           jbe 3f
           2:
           vmovdqu ($0), %ymm0" + block + "
           vmovdqu %ymm0, ($2)
           vmovdqu 32($0), %ymm0" + block + "
           vextracti128 $$1, %ymm0, %xmm1
           vmovdqu %xmm0, 24($2)
           vmovq %xmm1, 40($2)
           3:
           leaq -64($6), $0
           cmpq $9, $0
           cmovbq $9, $0
           leaq -48($7), $2
           cmpq $5, $2
           cmovbq $5, $2
           vmovdqu ($0), %ymm0" + block + "
           vextracti128 $$1, %ymm0, %xmm1
           vmovdqu %xmm0, ($2)
           vmovq %xmm1, 16($2)
           vmovdqu -32($6), %xmm0
           vinserti128 $$1, ($10), %ymm0, %ymm0" + values + "
           vpshufb 256($8, $11), %ymm0, %ymm0" + join + "
           vextracti128 $$1, %ymm0, %xmm1
           vmovdqu %xmm0, -24($7)
           vmovq %xmm1, -12($7)
           vpsrldq $$4, %xmm1, %xmm1
           vmovq %xmm1, $3
           vpmovmskb %ymm15, $4
           vzeroupper").split("\n").map(&.strip).join("\n")}}
              : "=&r"(at), "=&r"(left), "=&r"(to), "=&r"(rest), "=&r"(bad)
              : "r"(dst), "r"(src + n + lack), "r"(dst + size + lack), "r"(tables), "r"(src), "r"(src + n - 16), "r"(lack &* 32), "0"(src), "1"(n), "2"(dst)
              : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    {% end %}
    result = decode_end?(dst + size, lack, rest, bad)
    SIMD::X86.finish_win64_avx
    result
  end
end
