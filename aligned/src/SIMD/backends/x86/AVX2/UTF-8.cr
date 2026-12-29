# x86-64 UTF-8 kernels in AVX2/, with the three lookup tables described in ../UTF-8.cr.
module SIMD::X86::UTF8
  # True when 16 to 128 bytes are all ASCII.
  @[AlwaysInline]
  def self.ascii?(ptr : Pointer(UInt8), n : UInt64) : Bool
    bits = 0_u32
    last = ptr + n - 16
    if n <= 64
      step = n > 32 ? 16_u64 : 0_u64
      asm("movdqu ($1), %xmm0
           movdqu ($1, $2), %xmm1
           movdqu ($3), %xmm2
           movdqu ($4), %xmm3
           por %xmm1, %xmm0
           por %xmm3, %xmm2
           por %xmm2, %xmm0
           pmovmskb %xmm0, $0"
              : "=r"(bits) : "r"(ptr), "r"(step), "r"(last), "r"(last - step) : "xmm0", "xmm1", "xmm2", "xmm3", "memory" : "volatile")
    else
      asm("movdqu ($1), %xmm0
           movdqu 16($1), %xmm1
           movdqu 32($1), %xmm2
           movdqu 48($1), %xmm3
           por %xmm1, %xmm0
           por %xmm3, %xmm2
           movdqu -48($2), %xmm1
           movdqu -32($2), %xmm3
           por %xmm1, %xmm0
           por %xmm3, %xmm2
           movdqu -16($2), %xmm1
           movdqu ($2), %xmm3
           por %xmm1, %xmm0
           por %xmm3, %xmm2
           por %xmm2, %xmm0
           pmovmskb %xmm0, $0"
              : "=r"(bits) : "r"(ptr), "r"(last) : "xmm0", "xmm1", "xmm2", "xmm3", "memory" : "volatile")
    end
    bits == 0
  end

  private macro word(address, type)
    begin
      %value = uninitialized {{type}}
      pointerof(%value).as(UInt8*).copy_from({{address}}, sizeof({{type}}))
      %value
    end
  end

  def self.valid_avx2(ptr : Pointer(UInt8), len : Int32) : Bool
    n = len.to_u64!
    if len < 16
      upper = 0_u64
      if len > 8
        lower = word(ptr, UInt64)
        upper = word(ptr + n - 8, UInt64).unsafe_shr((16_u64 &- n) &* 8)
      elsif len >= 4
        lower = word(ptr, UInt32).to_u64! | word(ptr + n - 4, UInt32).to_u64!.unsafe_shl((n &- 4) &* 8)
      elsif len > 0
        middle = n.unsafe_shr(1)
        lower = ptr[0].to_u64! | ptr[middle].to_u64!.unsafe_shl(middle &* 8) | ptr[n &- 1].to_u64!.unsafe_shl((n &- 1) &* 8)
      else
        return true
      end
      return (lower | upper) & 0x8080808080808080_u64 == 0 || valid_under_16(lower, upper)
    end
    return true if len <= 128 && ascii?(ptr, n)
    return valid_short(ptr, n) if len < 67
    len <= 256 ? valid_blocks(ptr, n) : valid_long(ptr, n)
  end

  @[NoInline]
  @[TargetFeature("+avx2")]
  def self.valid_under_16(lower : UInt64, upper : UInt64) : Bool
    ok = 0_u32
    {% begin %}
      asm({{(SETUP_256.gsub(/LUT/, "$3").gsub(/ymm/, "xmm") + "
           vmovq $1, %xmm0
           vpinsrq $$1, $2, %xmm0, %xmm0
           vpslldq $$1, %xmm0, %xmm4
           vpslldq $$2, %xmm0, %xmm5
           vpslldq $$3, %xmm0, %xmm6" + CHECK_256.gsub(/ymm/, "xmm").gsub(/IN/, "%xmm0") + "
           xorl $0, $0
           vptest %xmm7, %xmm7
           sete ${0:b}").split("\n").map(&.strip).join("\n")}}
              : "=&q"(ok) : "r"(lower), "r"(upper), "r"(TABLES_256.to_unsafe)
              : "xmm0", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "cc", "memory" : "volatile")
    {% end %}
    ok != 0
  end

  # 16 bytes at a time. `n` is at least 16.
  @[NoInline]
  @[TargetFeature("+avx2")]
  def self.valid_short(ptr : Pointer(UInt8), n : UInt64) : Bool
    ok = 0_u32
    rest = n & 15
    {% begin %}
      {% check = "
           vpalignr $$15, %xmm1, %xmm0, %xmm4
           vpalignr $$14, %xmm1, %xmm0, %xmm5
           vpalignr $$13, %xmm1, %xmm0, %xmm6" + CHECK_256.gsub(/ymm/, "xmm").gsub(/IN/, "%xmm0") + "
           vmovdqa %xmm0, %xmm1" %}
      asm({{(SETUP_256.gsub(/LUT/, "$7").gsub(/ymm/, "xmm") + "
           vpxor %xmm1, %xmm1, %xmm1
           1:
           vmovdqu ($1), %xmm0
           addq $$16, $1" + check + "
           decq $2
           jnz 1b
           testq $3, $3
           jz 2f
           vmovdqu ($5), %xmm0
           vpshufb ($6), %xmm0, %xmm0" + check + "
           2:
           vpsubusb 224($7), %xmm1, %xmm1
           vpor %xmm1, %xmm7, %xmm7
           xorl $0, $0
           vptest %xmm7, %xmm7
           sete ${0:b}").split("\n").map(&.strip).join("\n")}}
              : "=&q"(ok), "=&r"(ptr), "=&r"(n)
              : "r"(rest), "1"(ptr), "r"(ptr + n - 16), "r"(TABLES_256.to_unsafe + 256 - rest), "r"(TABLES_256.to_unsafe), "2"(n >> 4)
              : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "cc", "memory" : "volatile")
    {% end %}
    ok != 0
  end

  # 64 bytes at a time, after a test for ASCII above 128 bytes. `n` is 67 to 256: the last block then has 3 bytes before
  # it, and the first and the last 128 bytes are all there are.
  @[NoInline]
  @[TargetFeature("+avx2")]
  def self.valid_blocks(ptr : Pointer(UInt8), n : UInt64) : Bool
    ok = 0_u32
    {% begin %}
      {% at = CHECK_256_AT.gsub(/PTR/, "$1") %}
      asm({{("
           cmpq $$128, $4
           jbe 3f
           vmovdqu ($1), %ymm0
           vmovdqu 32($1), %ymm1
           vpor 64($1), %ymm0, %ymm0
           vpor 96($1), %ymm1, %ymm1
           vpor -64($2), %ymm0, %ymm0
           vpor -32($2), %ymm1, %ymm1
           vpor ($2), %ymm0, %ymm0
           vpor 32($2), %ymm1, %ymm1
           vpor %ymm1, %ymm0, %ymm0
           vpmovmskb %ymm0, $0
           testl $0, $0
           jz 4f
           3:" + SETUP_256.gsub(/LUT/, "$3") + CHECK_256_FIRST.gsub(/PTR/, "$1") + at.gsub(/DSP/, "32") + "
           addq $$64, $1
           cmpq $2, $1
           jae 2f
           1:" + at.gsub(/DSP/, "0") + at.gsub(/DSP/, "32") + "
           addq $$64, $1
           cmpq $2, $1
           jb 1b
           2:
           movq $2, $1" + at.gsub(/DSP/, "0") + at.gsub(/DSP/, "32") + "
           vmovdqu 48($1), %xmm4
           vpsubusb 224($3), %xmm4, %xmm4
           vpor %ymm4, %ymm7, %ymm7
           xorl $0, $0
           vptest %ymm7, %ymm7
           4:
           sete ${0:b}
           vzeroupper").split("\n").map(&.strip).join("\n")}}
              : "=&q"(ok), "=&r"(ptr)
              : "r"(ptr + n - 64), "r"(TABLES_256.to_unsafe), "r"(n), "1"(ptr)
              : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    {% end %}
    SIMD::X86.finish_win64_avx
    ok != 0
  end

  # 128 bytes at a time, each time either all ASCII or not. The last 128 overlap those before them and look at the
  # 16 bytes before that, so `n` is at least 144.
  @[NoInline]
  @[TargetFeature("+avx2")]
  def self.valid_long(ptr : Pointer(UInt8), n : UInt64) : Bool
    ok = 0_u64
    left = 0_u64
    {% begin %}
      {% at = CHECK_256_AT.gsub(/PTR/, "$1") %}
      {% ascii = "
           vmovdqu ($1), %ymm0
           vmovdqu 64($1), %ymm1
           vpor 32($1), %ymm0, %ymm0
           vpor 96($1), %ymm1, %ymm1
           vpor %ymm1, %ymm0, %ymm0
           vpmovmskb %ymm0, ${0:k}
           testl ${0:k}, ${0:k}" %}
      asm({{(SETUP_256.gsub(/LUT/, "$4") + ascii + "
           jnz 3f
           subq $$-128, $1
           andq $$-32, $1
           movq $3, $2
           subq $1, $2
           cmpq $$128, $2
           jb 2f
           .p2align 4
           1:" + ascii + "
           jnz 5f
           subq $$-128, $1
           addq $$-128, $2
           cmpq $$128, $2
           jae 1b
           2:
           testq $2, $2
           jz 9f
           leaq -128($3), $1
           movl $$128, ${2:k}
           jmp 1b
           3:" + CHECK_256_FIRST.gsub(/PTR/, "$1") + at.gsub(/DSP/, "32") + "
           addq $$64, $1
           andq $$-32, $1
           movq $3, $2
           subq $1, $2
           cmpq $$128, $2
           jb 6f
           .p2align 4
           4:" + ascii + "
           jz 7f
           5:" + at.gsub(/DSP/, "0") + at.gsub(/DSP/, "32") + at.gsub(/DSP/, "64") + at.gsub(/DSP/, "96") + "
           subq $$-128, $1
           addq $$-128, $2
           testl $$0xf80, ${2:k}
           jz 8f
           cmpq $$128, $2
           jae 4b
           6:
           testq $2, $2
           jz 9f
           leaq -128($3), $1
           movl $$128, ${2:k}
           jmp 4b
           7:
           vmovdqu -16($1), %xmm4
           vpsubusb 224($4), %xmm4, %xmm4
           vpor %ymm4, %ymm7, %ymm7
           subq $$-128, $1
           addq $$-128, $2
           cmpq $$128, $2
           jae 1b
           jmp 2b
           8:
           vptest %ymm7, %ymm7
           jnz 9f
           cmpq $$128, $2
           jae 4b
           jmp 6b
           9:
           vmovdqu -16($3), %xmm4
           vpsubusb 224($4), %xmm4, %xmm4
           vpor %ymm4, %ymm7, %ymm7
           xorl ${0:k}, ${0:k}
           vptest %ymm7, %ymm7
           sete ${0:b}
           vzeroupper").split("\n").map(&.strip).join("\n")}}
              : "=&q"(ok), "=&r"(ptr), "=&r"(left)
              : "r"(ptr + n), "r"(TABLES_256.to_unsafe), "1"(ptr)
              : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    {% end %}
    SIMD::X86.finish_win64_avx
    ok != 0
  end
end
