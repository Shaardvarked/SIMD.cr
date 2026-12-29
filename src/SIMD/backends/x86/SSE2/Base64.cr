# x86-64 Base64 kernels in SSE2/ (tiers 1–2, SSE2 and SSE41).
# Split from src/SIMD/backends/x86/Base64.cr by tools/x86-backend-layout.cr.
# See "Backend Directory Layout" in docs/ARCHITECTURE.md.
module SIMD::X86::Base64
  # =========================================================================
  # SSSE3 encode (12B -> 16B, guard src_idx + 16 <= src_len, no over-read)
  # =========================================================================

  # Encodes all `n` bytes, at least 1, into `size` characters, which are fewer without padding.
  @[NoInline]
  @[TargetFeature("+ssse3")]
  def self.encode_ssse3(dst : Pointer(UInt8), src : Pointer(UInt8), n : UInt64, size : UInt64, urlsafe : Bool) : Nil
    tables = urlsafe ? URL_ENCODE.to_unsafe : STD_ENCODE.to_unsafe
    return encode_under_12(dst, src, n, size, tables) if n < 12
    full = (n &+ 2).unsafe_div(3_u64) &* 4
    lack = full.unsafe_shr(2) &* 3 &- n
    return encode_long(dst, src, n, size, full, lack, tables) if n > 24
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
           movdqu 464($5), %xmm3
           pxor %xmm3, %xmm0
           cmpq $$8, $3
           jb 1f
           movq %xmm0, ($2)
           movdqu 472($4, $3), %xmm3
           pshufb %xmm3, %xmm0
           movq %xmm0, -8($2, $3)
           jmp 3f
           1:
           movd %xmm0, %eax
           cmpq $$4, $3
           jb 2f
           movl %eax, ($2)
           movdqu 476($4, $3), %xmm3
           pshufb %xmm3, %xmm0
           movd %xmm0, -4($2, $3)
           jmp 3f
           2:
           movw %ax, ($2)
           movdqu 478($4, $3), %xmm3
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
  private def self.encode_long(dst : Pointer(UInt8), src : Pointer(UInt8), n : UInt64, size : UInt64, full : UInt64, lack : UInt64, tables : Pointer(UInt8)) : Nil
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
