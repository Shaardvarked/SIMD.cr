# x86-64 Base64 kernels in SSE2/ (tiers 1–2, SSE2 and SSE41).
# Split from src/SIMD/backends/x86/Base64.cr by tools/x86-backend-layout.cr.
# See "Backend Directory Layout" in docs/ARCHITECTURE.md.
module SIMD::X86::Base64
  # Encodes all `n` bytes, at least 1, into `size` characters, which are fewer without padding. The choice by length is
  # part of the caller, so each input costs one call.
  @[AlwaysInline]
  def self.encode_ssse3(dst : Pointer(UInt8), src : Pointer(UInt8), n : UInt64, size : UInt64, urlsafe : Bool) : Nil
    tables = urlsafe ? URL_ENCODE.to_unsafe : STD_ENCODE.to_unsafe
    return encode_under_12(dst, src, n, size, tables) if n < 12
    full = (n.to_u32! &+ 2).unsafe_div(3_u32).to_u64! &* 4
    return encode_to_24(dst, src, n, size, full, tables) if n <= 24
    encode_long(dst, src, n, size, full, tables)
  end

  # The first 12 bytes and the last 12.
  @[NoInline]
  @[TargetFeature("+ssse3")]
  private def self.encode_to_24(dst : Pointer(UInt8), src : Pointer(UInt8), n : UInt64, size : UInt64, full : UInt64, tables : Pointer(UInt8)) : Nil
    lack = full.unsafe_shr(2) &* 3 &- n
    {% begin %}
      asm({{(ENCODE_SETUP.gsub(/LUT/, "$6") + "
           movq ($1), %xmm0
           movd 8($1), %xmm1
           punpcklqdq %xmm1, %xmm0" + ENCODE.gsub(/IN/, "%xmm0").gsub(/IDX/, "%xmm8") + "
           movdqu %xmm0, ($0)" + ENCODE_END.gsub(/LUT/, "$6").gsub(/LACK/, "$5").gsub(/END/, "$2").gsub(/FULL/, "$4").gsub(/SIZE/, "$3").gsub(/DST/, "$0")).split("\n").map(&.strip).join("\n")}}
              :: "r"(dst), "r"(src), "r"(src + n), "r"(size), "r"(full), "r"(lack), "r"(tables)
              : "rax", "xmm0", "xmm1", "xmm3", "xmm4", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15", "cc", "memory" : "volatile")
    {% end %}
  end

  # The input, followed by zeros, in two registers.
  @[NoInline]
  @[TargetFeature("+ssse3")]
  private def self.encode_under_12(dst : Pointer(UInt8), src : Pointer(UInt8), n : UInt64, size : UInt64, tables : Pointer(UInt8)) : Nil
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
      asm({{(ENCODE_SETUP.gsub(/LUT/, "$4") + "
           movq $0, %xmm0
           movq $1, %xmm1
           punpcklqdq %xmm1, %xmm0" + ENCODE.gsub(/IN/, "%xmm0").gsub(/IDX/, "%xmm8") + "
           movdqu 512($5), %xmm3
           pxor %xmm3, %xmm0
           cmpq $$8, $3
           jb 1f
           movq %xmm0, ($2)
           movdqu 520($4, $3), %xmm3
           pshufb %xmm3, %xmm0
           movq %xmm0, -8($2, $3)
           jmp 3f
           1:
           movd %xmm0, %eax
           cmpq $$4, $3
           jb 2f
           movl %eax, ($2)
           movdqu 524($4, $3), %xmm3
           pshufb %xmm3, %xmm0
           movd %xmm0, -4($2, $3)
           jmp 3f
           2:
           movw %ax, ($2)
           movdqu 526($4, $3), %xmm3
           pshufb %xmm3, %xmm0
           movd %xmm0, %eax
           movw %ax, -2($2, $3)
           3:").split("\n").map(&.strip).join("\n")}}
              :: "r"(lower), "r"(upper), "r"(dst), "r"(size), "r"(tables), "r"(tables - letters)
              : "rax", "xmm0", "xmm1", "xmm3", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15", "cc", "memory" : "volatile")
    {% end %}
  end

  # Reads a word at any address.
  private macro word(address, type)
    begin
      %word = uninitialized {{type}}
      asm("mov{{type.resolve == UInt32 ? "l".id : "q".id}} ($1), $0" : "=r"(%word) : "r"({{address}}) : "memory" : "volatile")
      %word
    end
  end

  # 48 bytes at a time while more are left. Then the last 48, or the first 24 and the last 24 when there are fewer, which
  # overlap. `n` is at least 25.
  @[NoInline]
  @[TargetFeature("+ssse3")]
  private def self.encode_long(dst : Pointer(UInt8), src : Pointer(UInt8), n : UInt64, size : UInt64, full : UInt64, tables : Pointer(UInt8)) : Nil
    lack = full.unsafe_shr(2) &* 3 &- n
    at = 0_u64
    rest = 0_u64
    to = 0_u64
    {% begin %}
      {% block = ENCODE.gsub(/IN/, "%xmm0") %}
      asm({{(ENCODE_SETUP.gsub(/LUT/, "$8") + "
           movdqu 32($8), %xmm5
           cmpq $$48, $1
           jbe 1f
           2:
           movdqu ($0), %xmm0" + block.gsub(/IDX/, "%xmm8") + "
           movdqu %xmm0, ($2)
           movdqu 12($0), %xmm0" + block.gsub(/IDX/, "%xmm8") + "
           movdqu %xmm0, 16($2)
           movdqu 24($0), %xmm0" + block.gsub(/IDX/, "%xmm8") + "
           movdqu %xmm0, 32($2)
           movdqu 32($0), %xmm0" + block.gsub(/IDX/, "%xmm5") + "
           movdqu %xmm0, 48($2)
           addq $$48, $0
           addq $$64, $2
           subq $$48, $1
           cmpq $$48, $1
           ja 2b
           1:
           leaq -48($4, $7), $0
           cmpq $9, $0
           cmovbq $9, $0
           leaq -64($3, $6), $2
           cmpq $3, $2
           cmovbq $3, $2
           movdqu ($0), %xmm0" + block.gsub(/IDX/, "%xmm8") + "
           movdqu %xmm0, ($2)
           movdqu 8($0), %xmm0" + block.gsub(/IDX/, "%xmm5") + "
           movdqu %xmm0, 16($2)
           movdqu -24($4, $7), %xmm0" + block.gsub(/IDX/, "%xmm8") + "
           movdqu %xmm0, -32($3, $6)" + ENCODE_END.gsub(/LUT/, "$8").gsub(/LACK/, "$7").gsub(/END/, "$4").gsub(/FULL/, "$6").gsub(/SIZE/, "$5").gsub(/DST/, "$3")).split("\n").map(&.strip).join("\n")}}
              : "=&r"(at), "=&r"(rest), "=&r"(to)
              : "r"(dst), "r"(src + n), "r"(size), "r"(full), "r"(lack), "r"(tables), "r"(src), "0"(src), "1"(n), "2"(dst)
              : "rax", "xmm0", "xmm1", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15", "cc", "memory" : "volatile")
    {% end %}
  end

  # Decodes all `n` characters, at least 2 and without padding, into `size` bytes. False when one is not in the alphabet or
  # the last has bits that no byte takes. What it has written then has no meaning. The choice by length is part of the
  # caller, so each input costs one call.
  @[AlwaysInline]
  def self.decode_ssse3(dst : Pointer(UInt8), src : Pointer(UInt8), n : UInt64, size : UInt64, urlsafe : Bool) : Bool
    tables = urlsafe ? URL_DECODE.to_unsafe : STD_DECODE.to_unsafe
    return decode_under_16?(dst, src, n, size, tables) if n < 16
    lack = (0_u64 &- n) & 3
    return decode_to_32?(dst, src, n, size, lack, tables) if n <= 32
    decode_long?(dst, src, n, size, lack, tables)
  end

  # The first 16 characters and the last 16.
  @[NoInline]
  @[TargetFeature("+ssse3")]
  private def self.decode_to_32?(dst : Pointer(UInt8), src : Pointer(UInt8), n : UInt64, size : UInt64, lack : UInt64, tables : Pointer(UInt8)) : Bool
    rest = 0_u64
    bad = 0_u32
    {% begin %}
      {% values = DECODE_VALUES.gsub(/IN/, "%xmm0") %}
      {% join = DECODE_JOIN.gsub(/IN/, "%xmm0") %}
      asm({{(DECODE_SETUP.gsub(/LUT/, "$6") + "
           movdqu ($3), %xmm0" + values + join + "
           movq %xmm0, ($2)
           psrldq $$8, %xmm0
           movd %xmm0, 8($2)
           movdqu -16($4), %xmm0" + values + "
           movdqu 272($6, $7), %xmm1
           pshufb %xmm1, %xmm0" + join + "
           movq %xmm0, -12($5)
           psrldq $$4, %xmm0
           movq %xmm0, $0" + DECODE_BAD.gsub(/BAD/, "$1")).split("\n").map(&.strip).join("\n")}}
              : "=&r"(rest), "=&r"(bad)
              : "r"(dst), "r"(src), "r"(src + n), "r"(dst + size + lack), "r"(tables), "r"(lack &* 32)
              : "xmm0", "xmm1", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15", "cc", "memory" : "volatile")
    {% end %}
    decode_end?(dst + size, lack, rest, bad)
  end

  # The characters, followed by as many "A" as 16 need, in one vector.
  @[NoInline]
  @[TargetFeature("+ssse3")]
  private def self.decode_under_16?(dst : Pointer(UInt8), src : Pointer(UInt8), n : UInt64, size : UInt64, tables : Pointer(UInt8)) : Bool
    lower, upper = short_words(src, n)
    first = 0_u64
    rest = 0_u64
    bad = 0_u32
    {% begin %}
      asm({{(DECODE_SETUP.gsub(/LUT/, "$5") + "
           movq $3, %xmm0
           movq $4, %xmm1
           punpcklqdq %xmm1, %xmm0
           movdqu 368($6), %xmm1
           por %xmm1, %xmm0" + DECODE_VALUES.gsub(/IN/, "%xmm0") + DECODE_JOIN.gsub(/IN/, "%xmm0") + "
           movq %xmm0, $0
           psrldq $$8, %xmm0
           movq %xmm0, $1" + DECODE_BAD.gsub(/BAD/, "$2")).split("\n").map(&.strip).join("\n")}}
              : "=&r"(first), "=&r"(rest), "=&r"(bad)
              : "r"(lower), "r"(upper), "r"(tables), "r"(tables - n)
              : "xmm0", "xmm1", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15", "cc", "memory" : "volatile")
    {% end %}
    store_under_12?(dst, size, first, rest, bad)
  end

  # `n` characters, 2 to 15, in two registers, followed by zeros.
  @[AlwaysInline]
  private def self.short_words(src : Pointer(UInt8), n : UInt64) : Tuple(UInt64, UInt64)
    upper = 0_u64
    if n > 8
      lower = word(src, UInt64)
      upper = word(src + n - 8, UInt64).unsafe_shr((16_u64 &- n) &* 8)
    elsif n >= 4
      lower = word(src, UInt32).to_u64! | word(src + n - 4, UInt32).to_u64!.unsafe_shl((n &- 4) &* 8)
    else
      lower = src[0].to_u64! | src[1].to_u64!.unsafe_shl(8) | src[n &- 1].to_u64!.unsafe_shl((n &- 1) &* 8)
    end
    {lower, upper}
  end

  # Writes the first `size` of 12 bytes, 1 to 11. The others must be zero.
  @[AlwaysInline]
  private def self.store_under_12?(dst : Pointer(UInt8), size : UInt64, first : UInt64, rest : UInt64, bad : UInt32) : Bool
    if size >= 8
      store(dst, first)
      left = (size &- 8) &* 8
      store(dst + size - 4, (first.unsafe_shr(32) | rest.unsafe_shl(32)).unsafe_shr(left).to_u32!)
      over = rest.unsafe_shr(left)
    else
      if size >= 4
        store(dst, first.to_u32!)
        store(dst + size - 4, first.unsafe_shr((size &- 4) &* 8).to_u32!)
      else
        dst[0] = first.to_u8!
        middle = size.unsafe_shr(1)
        dst[middle] = first.unsafe_shr(middle &* 8).to_u8!
        dst[size &- 1] = first.unsafe_shr((size &- 1) &* 8).to_u8!
      end
      over = first.unsafe_shr(size &* 8)
    end
    (over | bad) == 0
  end

  # Writes a word at any address.
  private macro store(address, word)
    asm("mov $1, ($0)" :: "r"({{address}}), "r"({{word}}) : "memory" : "volatile")
  end

  # 64 characters at a time while more are left. Then the last 64, or the first 32 and the last 32 when there are fewer,
  # which overlap. `n` is at least 33.
  @[NoInline]
  @[TargetFeature("+ssse3")]
  private def self.decode_long?(dst : Pointer(UInt8), src : Pointer(UInt8), n : UInt64, size : UInt64, lack : UInt64, tables : Pointer(UInt8)) : Bool
    at = 0_u64
    left = 0_u64
    to = 0_u64
    rest = 0_u64
    bad = 0_u32
    {% begin %}
      {% values = DECODE_VALUES.gsub(/IN/, "%xmm0") %}
      {% block = values + DECODE_JOIN.gsub(/IN/, "%xmm0") %}
      asm({{(DECODE_SETUP.gsub(/LUT/, "$8") + "
           cmpq $$64, $1
           jbe 1f
           2:
           movdqu ($0), %xmm0" + block + "
           movdqu %xmm0, ($2)
           movdqu 16($0), %xmm0" + block + "
           movdqu %xmm0, 12($2)
           movdqu 32($0), %xmm0" + block + "
           movdqu %xmm0, 24($2)
           movdqu 48($0), %xmm0" + block + "
           movq %xmm0, 36($2)
           psrldq $$8, %xmm0
           movd %xmm0, 44($2)
           addq $$64, $0
           addq $$48, $2
           subq $$64, $1
           cmpq $$64, $1
           ja 2b
           1:
           leaq -64($6), $0
           cmpq $9, $0
           cmovbq $9, $0
           leaq -48($7), $2
           cmpq $5, $2
           cmovbq $5, $2
           movdqu ($0), %xmm0" + block + "
           movdqu %xmm0, ($2)
           movdqu 16($0), %xmm0" + block + "
           movq %xmm0, 12($2)
           psrldq $$8, %xmm0
           movd %xmm0, 20($2)
           movdqu -32($6), %xmm0" + block + "
           movdqu %xmm0, -24($7)
           movdqu ($10), %xmm0" + values + "
           movdqu 272($8, $11), %xmm1
           pshufb %xmm1, %xmm0" + DECODE_JOIN.gsub(/IN/, "%xmm0") + "
           movq %xmm0, -12($7)
           psrldq $$4, %xmm0
           movq %xmm0, $3" + DECODE_BAD.gsub(/BAD/, "$4")).split("\n").map(&.strip).join("\n")}}
              : "=&r"(at), "=&r"(left), "=&r"(to), "=&r"(rest), "=&r"(bad)
              : "r"(dst), "r"(src + n + lack), "r"(dst + size + lack), "r"(tables), "r"(src), "r"(src + n - 16), "r"(lack &* 32), "0"(src), "1"(n), "2"(dst)
              : "xmm0", "xmm1", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15", "cc", "memory" : "volatile")
    {% end %}
    decode_end?(dst + size, lack, rest, bad)
  end
end
