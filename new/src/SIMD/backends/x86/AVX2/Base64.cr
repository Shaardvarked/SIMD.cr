# x86-64 Base64 kernels in AVX2/.
# Split from src/SIMD/backends/x86/Base64.cr by tools/x86-backend-layout.cr.
# See "Backend Directory Layout" in docs/ARCHITECTURE.md.
module SIMD::X86::Base64
  # Encodes all `n` bytes, at least 1, into `size` characters, which are fewer without padding. The choice by length is
  # part of the caller, so each input costs one call.
  @[AlwaysInline]
  def self.encode_avx2(dst : Pointer(UInt8), src : Pointer(UInt8), n : UInt64, size : UInt64, urlsafe : Bool) : Nil
    tables = urlsafe ? URL_ENCODE.to_unsafe : STD_ENCODE.to_unsafe
    return encode_under_12_avx2(dst, src, n, size, tables) if n < 12
    full = (n.to_u32! &+ 2).unsafe_div(3_u32).to_u64! &* 4
    return encode_to_24_avx2(dst, src, n, size, full, tables) if n <= 24
    encode_long_avx2(dst, src, n, size, full, tables)
  end

  # One vector with the first 12 bytes in its lower lane and the last 12 in the upper one.
  @[NoInline]
  @[TargetFeature("+avx2")]
  private def self.encode_to_24_avx2(dst : Pointer(UInt8), src : Pointer(UInt8), n : UInt64, size : UInt64, full : UInt64, tables : Pointer(UInt8)) : Nil
    lack = full.unsafe_shr(2) &* 3 &- n
    {% begin %}
      asm({{("vmovq ($1), %xmm0
           vpinsrd $$2, 8($1), %xmm0, %xmm0
           vmovq -12($2), %xmm1
           vpinsrd $$2, -4($2), %xmm1, %xmm1
           vinserti128 $$1, %xmm1, %ymm0, %ymm0
           vpshufb 288($6, $7), %ymm0, %ymm0" + ENCODE_ONCE_256.gsub(/LUT/, "$6").gsub(/IN/, "%ymm0") + "
           vextracti128 $$1, %ymm0, %xmm1
           vpxor 496($6, $5), %xmm1, %xmm1
           vmovdqu %xmm0, ($0)
           vmovq %xmm1, -16($0, $4)
           vpshufb 536($6, $8), %xmm1, %xmm1
           vmovq %xmm1, -8($0, $3)
           vzeroupper").split("\n").map(&.strip).join("\n")}}
              :: "r"(dst), "r"(src), "r"(src + n), "r"(size), "r"(full), "r"(lack), "r"(tables), "r"(lack &* 32), "r"(size &- full)
              : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    {% end %}
    SIMD::X86.finish_win64_avx
  end

  # The input, followed by zeros, in one vector.
  @[NoInline]
  @[TargetFeature("+avx2")]
  private def self.encode_under_12_avx2(dst : Pointer(UInt8), src : Pointer(UInt8), n : UInt64, size : UInt64, tables : Pointer(UInt8)) : Nil
    upper = 0_u64
    if n > 8
      lower = word(src, UInt64)
      upper = word(src + n - 8, UInt64).unsafe_shr((16_u64 &- n) &* 8)
    elsif n >= 4
      lower = word(src, UInt32).to_u64! | word(src + n - 4, UInt32).to_u64!.unsafe_shl((n &- 4) &* 8)
    else
      middle = n.unsafe_shr(1)
      lower = src[0].to_u64! | src[middle].to_u64!.unsafe_shl(middle &* 8) | src[n &- 1].to_u64!.unsafe_shl((n &- 1) &* 8)
    end
    letters = (n &* 4 &+ 2).unsafe_div(3_u64)
    {% begin %}
      asm({{("vmovq $0, %xmm0
           vpinsrq $$1, $1, %xmm0, %xmm0
           vpshufb ($4), %xmm0, %xmm0" + ENCODE_ONCE_256.gsub(/LUT/, "$4").gsub(/IN/, "%xmm0").gsub(/ymm/, "xmm") + "
           vpxor 512($5), %xmm0, %xmm0
           cmpq $$8, $3
           jb 1f
           vmovq %xmm0, ($2)
           vpshufb 520($4, $3), %xmm0, %xmm0
           vmovq %xmm0, -8($2, $3)
           jmp 3f
           1:
           cmpq $$4, $3
           jb 2f
           vmovd %xmm0, ($2)
           vpshufb 524($4, $3), %xmm0, %xmm0
           vmovd %xmm0, -4($2, $3)
           jmp 3f
           2:
           vpextrw $$0, %xmm0, ($2)
           vpshufb 526($4, $3), %xmm0, %xmm0
           vpextrw $$0, %xmm0, -2($2, $3)
           3:").split("\n").map(&.strip).join("\n")}}
              :: "r"(lower), "r"(upper), "r"(dst), "r"(size), "r"(tables), "r"(tables - letters)
              : "xmm0", "xmm5", "xmm6", "xmm7", "cc", "memory" : "volatile")
    {% end %}
  end

  # 96 bytes at a time while more are left, and then the last 48 at least. Blocks overlap at the end. `n` is at least 25.
  @[NoInline]
  @[TargetFeature("+avx2")]
  private def self.encode_long_avx2(dst : Pointer(UInt8), src : Pointer(UInt8), n : UInt64, size : UInt64, full : UInt64, tables : Pointer(UInt8)) : Nil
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
           .p2align 5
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
           vinserti128 $$1, -16($4), %ymm0, %ymm0" + ENCODE_256.gsub(/IN/, "%ymm0").gsub(/IDX/, "384($8, %rax)") + "
           vextracti128 $$1, %ymm0, %xmm1
           vpxor 496($8, $7), %xmm1, %xmm1
           vmovdqu %xmm0, -32($3, $6)
           vmovq %xmm1, -16($3, $6)
           movq $5, %rax
           subq $6, %rax
           vpshufb 536($8, %rax), %xmm1, %xmm1
           vmovq %xmm1, -8($3, $5)
           vzeroupper").split("\n").map(&.strip).join("\n")}}
              : "=&r"(at), "=&r"(rest), "=&r"(to)
              : "r"(dst), "r"(src + n), "r"(size), "r"(full), "r"(lack), "r"(tables), "r"(src), "0"(src), "1"(n), "2"(dst)
              : "rax", "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    {% end %}
    SIMD::X86.finish_win64_avx
  end

  # Decodes all `n` characters, at least 2 and without padding, into `size` bytes. False when one is not in the alphabet or
  # the last has bits that no byte takes. What it has written then has no meaning. The choice by length is part of the
  # caller, so each input costs one call.
  @[AlwaysInline]
  def self.decode_avx2(dst : Pointer(UInt8), src : Pointer(UInt8), n : UInt64, size : UInt64, urlsafe : Bool) : Bool
    tables = urlsafe ? URL_DECODE.to_unsafe : STD_DECODE.to_unsafe
    return decode_under_16_avx2?(dst, src, n, size, tables) if n < 16
    lack = (0_u64 &- n) & 3
    return decode_to_32_avx2?(dst, src, n, size, lack, tables) if n <= 32
    decode_long_avx2?(dst, src, n, size, lack, tables)
  end

  # One vector with the first 16 characters in its lower lane and the last 16 in the upper one.
  @[NoInline]
  @[TargetFeature("+avx2")]
  private def self.decode_to_32_avx2?(dst : Pointer(UInt8), src : Pointer(UInt8), n : UInt64, size : UInt64, lack : UInt64, tables : Pointer(UInt8)) : Bool
    rest = 0_u64
    bad = 0_u32
    {% begin %}
      asm({{("vmovdqu ($3), %xmm0
           vinserti128 $$1, -16($4), %ymm0, %ymm0" + DECODE_ONCE_256.gsub(/LUT/, "$6").gsub(/LACK/, "$7").gsub(/BAD/, "$1").gsub(/BYTE/, "${1:b}") + "
           vextracti128 $$1, %ymm0, %xmm1
           vmovq %xmm0, ($2)
           vpextrd $$2, %xmm0, 8($2)
           vmovq %xmm1, -12($5)
           vpsrldq $$4, %xmm1, %xmm1
           vmovq %xmm1, $0
           vzeroupper").split("\n").map(&.strip).join("\n")}}
              : "=&r"(rest), "=&q"(bad)
              : "r"(dst), "r"(src), "r"(src + n), "r"(dst + size + lack), "r"(tables), "r"(lack &* 32)
              : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    {% end %}
    result = decode_end?(dst + size, lack, rest, bad)
    SIMD::X86.finish_win64_avx
    result
  end

  # The characters, followed by as many "A" as 16 need, in one vector.
  @[NoInline]
  @[TargetFeature("+avx2")]
  private def self.decode_under_16_avx2?(dst : Pointer(UInt8), src : Pointer(UInt8), n : UInt64, size : UInt64, tables : Pointer(UInt8)) : Bool
    lower, upper = short_words(src, n)
    first = 0_u64
    rest = 0_u64
    bad = 0_u32
    {% begin %}
      asm({{("vmovq $3, %xmm0
           vpinsrq $$1, $4, %xmm0, %xmm0
           vpor 368($6), %xmm0, %xmm0" + DECODE_ONCE_256.gsub(/LUT, LACK/, "$5").gsub(/LUT/, "$5").gsub(/BAD/, "$2").gsub(/BYTE/, "${2:b}").gsub(/ymm/, "xmm") + "
           vmovq %xmm0, $0
           vpextrq $$1, %xmm0, $1").split("\n").map(&.strip).join("\n")}}
              : "=&r"(first), "=&r"(rest), "=&q"(bad)
              : "r"(lower), "r"(upper), "r"(tables), "r"(tables - n)
              : "xmm0", "xmm1", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "cc", "memory" : "volatile")
    {% end %}
    store_under_12?(dst, size, first, rest, bad)
  end

  # 128 characters at a time while more than 136 are left, then 64 while more are left, and then the last 64 at least.
  # Blocks overlap at the end. A lane of 12 bytes is written with 16, so the first loop needs 4 bytes after its last block:
  # that is why it stops early. `n` is at least 33.
  @[NoInline]
  @[TargetFeature("+avx2")]
  private def self.decode_long_avx2?(dst : Pointer(UInt8), src : Pointer(UInt8), n : UInt64, size : UInt64, lack : UInt64, tables : Pointer(UInt8)) : Bool
    at = 0_u64
    left = 0_u64
    to = 0_u64
    rest = 0_u64
    bad = 0_u32
    {% begin %}
      {% values = DECODE_VALUES_256.gsub(/IN/, "%ymm0") %}
      {% join = DECODE_JOIN_256.gsub(/IN/, "%ymm0") %}
      {% block = values + join %}
      asm({{(DECODE_SETUP_256.gsub(/LUT/, "$8") + "
           cmpq $$64, $1
           jbe 3f
           cmpq $$136, $1
           jbe 2f
           .p2align 5
           1:
           vmovdqu ($0), %ymm0" + block + "
           vmovdqu %xmm0, ($2)
           vextracti128 $$1, %ymm0, 12($2)
           vmovdqu 32($0), %ymm0" + block + "
           vmovdqu %xmm0, 24($2)
           vextracti128 $$1, %ymm0, 36($2)
           vmovdqu 64($0), %ymm0" + block + "
           vmovdqu %xmm0, 48($2)
           vextracti128 $$1, %ymm0, 60($2)
           vmovdqu 96($0), %ymm0" + block + "
           vmovdqu %xmm0, 72($2)
           vextracti128 $$1, %ymm0, 84($2)
           subq $$-128, $0
           addq $$96, $2
           addq $$-128, $1
           cmpq $$136, $1
           ja 1b
           cmpq $$64, $1
           jbe 3f
           2:
           vmovdqu ($0), %ymm0" + block + "
           vmovdqu %xmm0, ($2)
           vextracti128 $$1, %ymm0, 12($2)
           vmovdqu 32($0), %ymm0" + block + "
           vextracti128 $$1, %ymm0, %xmm1
           vmovdqu %xmm0, 24($2)
           vmovq %xmm1, 36($2)
           vpextrd $$2, %xmm1, 44($2)
           addq $$64, $0
           addq $$48, $2
           addq $$-64, $1
           cmpq $$64, $1
           ja 2b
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
           vmovq %xmm1, 12($2)
           vpextrd $$2, %xmm1, 20($2)
           vmovdqu -32($6), %xmm0
           vinserti128 $$1, ($10), %ymm0, %ymm0" + values + "
           vpshufb 256($8, $11), %ymm0, %ymm0" + join + "
           vextracti128 $$1, %ymm0, %xmm1
           vmovdqu %xmm0, -24($7)
           vmovq %xmm1, -12($7)
           vpsrldq $$4, %xmm1, %xmm1
           vmovq %xmm1, $3
           xorl $4, $4
           vptest %ymm15, %ymm15
           setnz ${4:b}
           vzeroupper").split("\n").map(&.strip).join("\n")}}
              : "=&r"(at), "=&r"(left), "=&r"(to), "=&r"(rest), "=&q"(bad)
              : "r"(dst), "r"(src + n + lack), "r"(dst + size + lack), "r"(tables), "r"(src), "r"(src + n - 16), "r"(lack &* 32), "0"(src), "1"(n), "2"(dst)
              : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    {% end %}
    result = decode_end?(dst + size, lack, rest, bad)
    SIMD::X86.finish_win64_avx
    result
  end
end
