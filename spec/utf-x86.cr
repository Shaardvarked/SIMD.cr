module SIMD::X86::UTF8
  # Offsets into TABLES. The first three are the tables of the check, twice each for the two lanes of AVX2.
  TABLES = begin
    b1h = StaticArray[0x02_u8, 0x02_u8, 0x02_u8, 0x02_u8, 0x02_u8, 0x02_u8, 0x02_u8, 0x02_u8, 0x80_u8, 0x80_u8, 0x80_u8, 0x80_u8, 0x21_u8, 0x01_u8, 0x15_u8, 0x49_u8]
    b1l = StaticArray[0xe7_u8, 0xa3_u8, 0x83_u8, 0x83_u8, 0x8b_u8, 0xcb_u8, 0xcb_u8, 0xcb_u8, 0xcb_u8, 0xcb_u8, 0xcb_u8, 0xcb_u8, 0xcb_u8, 0xdb_u8, 0xcb_u8, 0xcb_u8]
    b2h = StaticArray[0x01_u8, 0x01_u8, 0x01_u8, 0x01_u8, 0x01_u8, 0x01_u8, 0x01_u8, 0x01_u8, 0xe6_u8, 0xae_u8, 0xba_u8, 0xba_u8, 0x01_u8, 0x01_u8, 0x01_u8, 0x01_u8]
    StaticArray(UInt8, 272).new do |i|
      case i
      when 0...32    then b1h[i % 16]
      when 32...64   then b1l[i % 16]
      when 64...96   then b2h[i % 16]
      when 96...128  then 0x0f_u8
      when 128...160 then 0x60_u8
      when 160...192 then 0x70_u8
      when 192...224 then 0x80_u8
      when 224...240 then i == 237 ? 0xef_u8 : i == 238 ? 0xdf_u8 : i == 239 ? 0xbf_u8 : 0xff_u8
      when 240...256 then (i - 240).to_u8
      else                0x80_u8
      end
    end
  end

  # The vector IN, with the bytes 1, 2 and 3 places before it in registers 4, 5 and 6. Errors go to 7.
  private CHECK = "
    vpsrlw $$4, %ymm4, %ymm2
    vpand %ymm11, %ymm4, %ymm4
    vpand %ymm11, %ymm2, %ymm2
    vpshufb %ymm4, %ymm9, %ymm4
    vpshufb %ymm2, %ymm8, %ymm2
    vpsrlw $$4, IN, %ymm3
    vpand %ymm11, %ymm3, %ymm3
    vpand %ymm4, %ymm2, %ymm2
    vpshufb %ymm3, %ymm10, %ymm3
    vpsubusb %ymm12, %ymm5, %ymm5
    vpsubusb %ymm13, %ymm6, %ymm6
    vpand %ymm3, %ymm2, %ymm2
    vpor %ymm6, %ymm5, %ymm5
    vpand %ymm14, %ymm5, %ymm5
    vpxor %ymm5, %ymm2, %ymm2
    vpor %ymm2, %ymm7, %ymm7"

  private SETUP = "
    vmovdqu (LUT), %ymm8
    vmovdqu 32(LUT), %ymm9
    vmovdqu 64(LUT), %ymm10
    vmovdqu 96(LUT), %ymm11
    vmovdqu 128(LUT), %ymm12
    vmovdqu 160(LUT), %ymm13
    vmovdqu 192(LUT), %ymm14
    vpxor %xmm7, %xmm7, %xmm7"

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

  def self.valid2(ptr : Pointer(UInt8), len : Int32, avx512 : Int32) : Bool
    n = len.to_u64!
    if len < 16
      upper = 0_u64
      if len >= 8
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
    if len <= 128
      return true if ascii?(ptr, n)
      return valid_short(ptr, n) if len < 80
    end
    len >= avx512 ? valid_long_avx512(ptr, n) : valid_long(ptr, n)
  end

  @[NoInline]
  @[TargetFeature("+avx2")]
  def self.valid_under_16(lower : UInt64, upper : UInt64) : Bool
    ok = 0_u32
    {% begin %}
      asm({{(SETUP.gsub(/LUT/, "$3").gsub(/ymm/, "xmm") + "
           vmovq $1, %xmm0
           vpinsrq $$1, $2, %xmm0, %xmm0
           vpslldq $$1, %xmm0, %xmm4
           vpslldq $$2, %xmm0, %xmm5
           vpslldq $$3, %xmm0, %xmm6" + CHECK.gsub(/ymm/, "xmm").gsub(/IN/, "%xmm0") + "
           xorl $0, $0
           vptest %xmm7, %xmm7
           sete ${0:b}").split("\n").map(&.strip).join("\n")}}
              : "=&q"(ok) : "r"(lower), "r"(upper), "r"(TABLES.to_unsafe)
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
           vpalignr $$13, %xmm1, %xmm0, %xmm6" + CHECK.gsub(/ymm/, "xmm").gsub(/IN/, "%xmm0") + "
           vmovdqa %xmm0, %xmm1" %}
      asm({{(SETUP.gsub(/LUT/, "$7").gsub(/ymm/, "xmm") + "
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
              : "r"(rest), "1"(ptr), "r"(ptr + n - 16), "r"(TABLES.to_unsafe + 256 - rest), "r"(TABLES.to_unsafe), "2"(n >> 4)
              : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "cc", "memory" : "volatile")
    {% end %}
    ok != 0
  end

  # `n` is at least 80: the last 64 bytes then have 16 before them.
  @[NoInline]
  @[TargetFeature("+avx2")]
  def self.valid_long(ptr : Pointer(UInt8), n : UInt64) : Bool
    ok = 0_u64
    left = 0_u64
    {% begin %}
      asm({{(SETUP.gsub(/LUT/, "$4") + "
           1:
           movq $3, $2
           subq $1, $2
           cmpq $$128, $2
           jb 3f
           .p2align 4
           2:
           vmovdqu ($1), %ymm0
           vmovdqu 64($1), %ymm1
           vpor 32($1), %ymm0, %ymm0
           vpor 96($1), %ymm1, %ymm1
           vpor %ymm1, %ymm0, %ymm0
           vpmovmskb %ymm0, ${0:k}
           testl ${0:k}, ${0:k}
           jnz 4f
           subq $$-128, $1
           addq $$-128, $2
           cmpq $$128, $2
           jae 2b
           3:
           cmpq $$64, $2
           jae 4f
           testq $2, $2
           jz 8f
           leaq -64($3), $1
           movl $$64, ${2:k}
           .p2align 4
           4:
           vmovdqu ($1), %ymm0
           vmovdqu 32($1), %ymm1
           vpor %ymm0, %ymm1, %ymm4
           vpmovmskb %ymm4, ${0:k}
           testl ${0:k}, ${0:k}
           jz 7f
           cmpq $1, $5
           je 6f
           vmovdqu -1($1), %ymm4
           vmovdqu -2($1), %ymm5
           vmovdqu -3($1), %ymm6
           5:" + CHECK.gsub(/IN/, "%ymm0") + "
           vmovdqu 31($1), %ymm4
           vmovdqu 30($1), %ymm5
           vmovdqu 29($1), %ymm6" + CHECK.gsub(/IN/, "%ymm1") + "
           addq $$64, $1
           subq $$64, $2
           jz 8f
           cmpq $$64, $2
           jb 3b
           testl $$0x3c0, ${2:k}
           jnz 4b
           vptest %ymm7, %ymm7
           jz 4b
           jmp 9f
           6:
           vperm2i128 $$0x08, %ymm0, %ymm0, %ymm3
           vpalignr $$15, %ymm3, %ymm0, %ymm4
           vpalignr $$14, %ymm3, %ymm0, %ymm5
           vpalignr $$13, %ymm3, %ymm0, %ymm6
           jmp 5b
           7:
           cmpq $1, $5
           je 72f
           vmovdqu -16($1), %xmm4
           vpsubusb 224($4), %xmm4, %xmm4
           vpor %ymm4, %ymm7, %ymm7
           72:
           addq $$64, $1
           subq $$64, $2
           jnz 1b
           8:
           vmovdqu -16($3), %xmm4
           vpsubusb 224($4), %xmm4, %xmm4
           vpor %ymm4, %ymm7, %ymm7
           9:
           xorl ${0:k}, ${0:k}
           vptest %ymm7, %ymm7
           sete ${0:b}
           vzeroupper").split("\n").map(&.strip).join("\n")}}
              : "=&q"(ok), "=&r"(ptr), "=&r"(left)
              : "r"(ptr + n), "r"(TABLES.to_unsafe), "r"(ptr), "1"(ptr)
              : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14",
                "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "cc", "memory" : "volatile")
    {% end %}
    ok != 0
  end

  # The same with registers 16 and up only, which need no `vzeroupper`.
  @[NoInline]
  @[TargetFeature("+avx512f,+avx512bw,+avx512vl")]
  def self.valid_long_avx512(ptr : Pointer(UInt8), n : UInt64) : Bool
    ok = 0_u64
    left = 0_u64
    {% begin %}
      asm({{("vbroadcasti32x4 ($4), %zmm24
           vbroadcasti32x4 32($4), %zmm25
           vbroadcasti32x4 64($4), %zmm26
           vbroadcasti32x4 96($4), %zmm27
           vbroadcasti32x4 128($4), %zmm28
           vbroadcasti32x4 160($4), %zmm29
           vbroadcasti32x4 192($4), %zmm30
           vpxorq %xmm31, %xmm31, %xmm31
           1:
           movq $3, $2
           subq $1, $2
           cmpq $$256, $2
           jb 3f
           .p2align 4
           2:
           vmovdqu64 ($1), %zmm16
           vmovdqu64 128($1), %zmm17
           vporq 64($1), %zmm16, %zmm16
           vporq 192($1), %zmm17, %zmm17
           vporq %zmm17, %zmm16, %zmm16
           vpmovb2m %zmm16, %k1
           kortestq %k1, %k1
           jnz 4f
           addq $$256, $1
           subq $$256, $2
           cmpq $$256, $2
           jae 2b
           3:
           cmpq $$64, $2
           jae 4f
           testq $2, $2
           jz 8f
           leaq -64($3), $1
           movl $$64, ${2:k}
           .p2align 4
           4:
           vmovdqu64 ($1), %zmm16
           vpmovb2m %zmm16, %k1
           kortestq %k1, %k1
           jz 7f
           cmpq $1, $5
           je 6f
           vmovdqu64 -1($1), %zmm20
           vmovdqu64 -2($1), %zmm21
           vmovdqu64 -3($1), %zmm22
           5:
           vpsrlw $$4, %zmm20, %zmm18
           vpandq %zmm27, %zmm20, %zmm20
           vpsrlw $$4, %zmm16, %zmm19
           vpandq %zmm27, %zmm18, %zmm18
           vpandq %zmm27, %zmm19, %zmm19
           vpshufb %zmm20, %zmm25, %zmm20
           vpshufb %zmm18, %zmm24, %zmm18
           vpshufb %zmm19, %zmm26, %zmm19
           vpsubusb %zmm28, %zmm21, %zmm21
           vpsubusb %zmm29, %zmm22, %zmm22
           vpternlogq $$0x80, %zmm19, %zmm20, %zmm18
           vpternlogq $$0xa8, %zmm30, %zmm22, %zmm21
           vpternlogq $$0xf6, %zmm18, %zmm21, %zmm31
           addq $$64, $1
           subq $$64, $2
           jz 8f
           cmpq $$64, $2
           jb 3b
           testl $$0x3c0, ${2:k}
           jnz 4b
           vptestmb %zmm31, %zmm31, %k1
           kortestq %k1, %k1
           jz 4b
           jmp 9f
           6:
           vpxorq %xmm17, %xmm17, %xmm17
           valignd $$12, %zmm17, %zmm16, %zmm17
           vpalignr $$15, %zmm17, %zmm16, %zmm20
           vpalignr $$14, %zmm17, %zmm16, %zmm21
           vpalignr $$13, %zmm17, %zmm16, %zmm22
           jmp 5b
           7:
           cmpq $1, $5
           je 72f
           vmovdqu8 -16($1), %xmm17
           vpsubusb 224($4), %xmm17, %xmm17
           vporq %zmm17, %zmm31, %zmm31
           72:
           addq $$64, $1
           subq $$64, $2
           jnz 1b
           8:
           vmovdqu8 -16($3), %xmm17
           vpsubusb 224($4), %xmm17, %xmm17
           vporq %zmm17, %zmm31, %zmm31
           9:
           xorl ${0:k}, ${0:k}
           vptestmb %zmm31, %zmm31, %k1
           kortestq %k1, %k1
           sete ${0:b}").split("\n").map(&.strip).join("\n")}}
              : "=&q"(ok), "=&r"(ptr), "=&r"(left)
              : "r"(ptr + n), "r"(TABLES.to_unsafe), "r"(ptr), "1"(ptr)
              : "xmm16", "xmm17", "xmm18", "xmm19", "xmm20", "xmm21", "xmm22", "xmm24", "xmm25", "xmm26", "xmm27", "xmm28", "xmm29", "xmm30", "xmm31",
                "zmm16", "zmm17", "zmm18", "zmm19", "zmm20", "zmm21", "zmm22", "zmm24", "zmm25", "zmm26", "zmm27", "zmm28", "zmm29", "zmm30", "zmm31", "k1", "cc", "memory" : "volatile")
    {% end %}
    ok != 0
  end
end
