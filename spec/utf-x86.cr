module SIMD::X86::NewUTF8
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

  # The same for the vector at DSP from the input pointer PTR, which has 3 bytes before it.
  {% begin %}
    private CHECK_AT = {{"
    vmovdqu DSP-1(PTR), %ymm4
    vmovdqu DSP-2(PTR), %ymm5
    vmovdqu DSP-3(PTR), %ymm6
    vmovdqu DSP(PTR), %ymm3" + CHECK.gsub(/IN/, "%ymm3")}}
  {% end %}

  # The first vector of the input. Zeros stand for the bytes before it.
  {% begin %}
    private CHECK_FIRST = {{"
    vmovdqu (PTR), %ymm0
    vperm2i128 $$0x08, %ymm0, %ymm0, %ymm3
    vpalignr $$15, %ymm3, %ymm0, %ymm4
    vpalignr $$14, %ymm3, %ymm0, %ymm5
    vpalignr $$13, %ymm3, %ymm0, %ymm6" + CHECK.gsub(/IN/, "%ymm0")}}
  {% end %}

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

  def self.valid_avx2(ptr : Pointer(UInt8), len : Int32) : Bool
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
    return true if len <= 128 && ascii?(ptr, n)
    return valid_short(ptr, n) if len < 67
    len <= 256 ? valid_blocks(ptr, n) : valid_long(ptr, n)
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

  # 64 bytes at a time, after a test for ASCII above 128 bytes. `n` is 67 to 256: the last block then has 3 bytes before
  # it, and the first and the last 128 bytes are all there are.
  @[NoInline]
  @[TargetFeature("+avx2")]
  def self.valid_blocks(ptr : Pointer(UInt8), n : UInt64) : Bool
    ok = 0_u32
    {% begin %}
      {% at = CHECK_AT.gsub(/PTR/, "$1") %}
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
           3:" + SETUP.gsub(/LUT/, "$3") + CHECK_FIRST.gsub(/PTR/, "$1") + at.gsub(/DSP/, "32") + "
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
              : "r"(ptr + n - 64), "r"(TABLES.to_unsafe), "r"(n), "1"(ptr)
              : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14",
                "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "cc", "memory" : "volatile")
    {% end %}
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
      {% at = CHECK_AT.gsub(/PTR/, "$1") %}
      {% ascii = "
           vmovdqu ($1), %ymm0
           vmovdqu 64($1), %ymm1
           vpor 32($1), %ymm0, %ymm0
           vpor 96($1), %ymm1, %ymm1
           vpor %ymm1, %ymm0, %ymm0
           vpmovmskb %ymm0, ${0:k}
           testl ${0:k}, ${0:k}" %}
      asm({{(SETUP.gsub(/LUT/, "$4") + ascii + "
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
           3:" + CHECK_FIRST.gsub(/PTR/, "$1") + at.gsub(/DSP/, "32") + "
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
              : "r"(ptr + n), "r"(TABLES.to_unsafe), "1"(ptr)
              : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14",
                "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "cc", "memory" : "volatile")
    {% end %}
    ok != 0
  end

  # What to subtract from the byte after a lead byte, by the low 6 bits of the lead: the result is under 0x80 when that
  # byte may follow. Then the limits of the last 3 bytes, and the constants. The idea of this table comes from ffutf by
  # Peter Fors (MIT license), which simdutf uses too.
  TABLES_512 = StaticArray(UInt8, 140).new do |i|
    case i
    when 0, 1, 53..63 then 0xc0_u8
    when 32           then 0xa0_u8
    when 45           then 0x20_u8
    when 48           then 0x90_u8
    when 52           then 0x10_u8
    when 0...64       then 0x80_u8
    when 125          then 0x70_u8
    when 126          then 0x60_u8
    when 127          then 0x40_u8
    when 64...128     then 0xff_u8
    when 128...132    then 0x40_u8
    when 132...136    then 0x60_u8
    else                   0x70_u8
    end
  end

  private SETUP_512 = "
    vmovdqu64 (LUT), %zmm24
    vpbroadcastd 128(LUT), %zmm25
    vpbroadcastd 132(LUT), %zmm26
    vpbroadcastd 136(LUT), %zmm27"

  # The vector CUR, with the bytes 1, 2 and 3 places before it in 20, 22 and 23. Bit 7 of each byte of 22 says whether it
  # is wrong: it continues a character and must not, or the other way round, or it is out of the range after its lead byte.
  private CHECK_512 = "
    vpsubusb %zmm25, %zmm20, %zmm21
    vpermb %zmm24, %zmm20, %zmm20
    vpsubusb %zmm26, %zmm22, %zmm22
    vpsubusb %zmm27, %zmm23, %zmm23
    vpternlogq $$0xfe, %zmm21, %zmm23, %zmm22
    vpaddb %zmm25, CUR, %zmm23
    vpsubb %zmm20, CUR, %zmm20
    vpternlogq $$0x78, CUR, %zmm23, %zmm22
    vpternlogq $$0xf8, %zmm20, %zmm21, %zmm22"

  {% begin %}
    private CHECK_512_AT = {{"
    vmovdqu64 DSP-1(PTR), %zmm20
    vmovdqu64 DSP-2(PTR), %zmm22
    vmovdqu64 DSP-3(PTR), %zmm23" + CHECK_512 + "
    vporq %zmm22, %zmm31, %zmm31"}}
  {% end %}

  # The first 64 bytes, in CUR. Zeros stand for the bytes before them.
  {% begin %}
    private CHECK_512_FIRST = {{"
    vpxorq %xmm21, %xmm21, %xmm21
    valignd $$12, %zmm21, CUR, %zmm23
    vpalignr $$15, %zmm23, CUR, %zmm20
    vpalignr $$14, %zmm23, CUR, %zmm22
    vpalignr $$13, %zmm23, CUR, %zmm23" + CHECK_512}}
  {% end %}

  # Registers 16 and up need no `vzeroupper`.
  @[NoInline]
  @[TargetFeature("+avx512f,+avx512bw,+avx512vl,+avx512vbmi")]
  def self.valid_avx512(ptr : Pointer(UInt8), len : Int32) : Bool
    ok = 0_u64
    n = len.to_u64!
    if n &- 1 < 64
      # One masked load that ends with the input, whatever its length.
      {% begin %}
        asm({{("
             kmovq $2, %k1
             vmovdqu8 -64($1), %zmm16{%k1}{z}
             vpmovb2m %zmm16, %k2
             kortestq %k2, %k2
             jz 1f" + SETUP_512.gsub(/LUT/, "$3") + CHECK_512_FIRST.gsub(/CUR/, "%zmm16") + "
             vpsubusb 64($3), %zmm16, %zmm16
             vporq %zmm16, %zmm22, %zmm22
             vpmovb2m %zmm22, %k2
             kortestq %k2, %k2
             1:
             sete ${0:b}").split("\n").map(&.strip).join("\n")}}
                : "=q"(ok) : "r"(ptr + n), "r"(UInt64::MAX.unsafe_shl(64_u64 &- n)), "r"(TABLES_512.to_unsafe), "0"(0_u64)
                : "xmm16", "xmm17", "xmm18", "xmm19", "xmm20", "xmm21", "xmm22", "xmm23", "xmm24", "xmm25", "xmm26", "xmm27", "xmm31",
                "zmm16", "zmm17", "zmm18", "zmm19", "zmm20", "zmm21", "zmm22", "zmm23", "zmm24", "zmm25", "zmm26", "zmm27", "zmm31", "k1", "k2", "k3", "k4", "cc", "memory" : "volatile")
      {% end %}
      return ok != 0
    end
    return true if n == 0
    return valid_long_512(ptr, n) if n >= 272
    # The kernels for the other lengths would look at bytes before the input.
    return valid_avx2(ptr, len) if n < 67 || n > 256
    n <= 128 ? valid_two_512(ptr, n) : valid_four_512(ptr, n)
  end

  # 67 to 128 bytes: the first 64 and the last 64.
  @[NoInline]
  @[TargetFeature("+avx512f,+avx512bw,+avx512vl,+avx512vbmi")]
  def self.valid_two_512(ptr : Pointer(UInt8), n : UInt64) : Bool
    ok = 0_u64
    {% begin %}
      {% at = CHECK_512_AT.gsub(/DSP/, "0") %}
      asm({{("
           vmovdqu64 ($1), %zmm16
           vmovdqu64 ($2), %zmm17
           vporq %zmm16, %zmm17, %zmm20
           vpmovb2m %zmm20, %k1
           kortestq %k1, %k1
           jz 1f" + SETUP_512.gsub(/LUT/, "$3") + CHECK_512_FIRST.gsub(/CUR/, "%zmm16") + "
           vmovdqa64 %zmm22, %zmm31" + at.gsub(/PTR/, "$2").gsub(/CUR/, "%zmm17") + "
           vpsubusb 64($3), %zmm17, %zmm17
           vporq %zmm17, %zmm31, %zmm31
           vpmovb2m %zmm31, %k1
           kortestq %k1, %k1
           1:
           sete ${0:b}").split("\n").map(&.strip).join("\n")}}
              : "=q"(ok) : "r"(ptr), "r"(ptr + n - 64), "r"(TABLES_512.to_unsafe), "0"(0_u64)
              : "xmm16", "xmm17", "xmm18", "xmm19", "xmm20", "xmm21", "xmm22", "xmm23", "xmm24", "xmm25", "xmm26", "xmm27", "xmm31",
                "zmm16", "zmm17", "zmm18", "zmm19", "zmm20", "zmm21", "zmm22", "zmm23", "zmm24", "zmm25", "zmm26", "zmm27", "zmm31", "k1", "k2", "k3", "k4", "cc", "memory" : "volatile")
    {% end %}
    ok != 0
  end

  # 129 to 256 bytes: the first 128 and the last 128.
  @[NoInline]
  @[TargetFeature("+avx512f,+avx512bw,+avx512vl,+avx512vbmi")]
  def self.valid_four_512(ptr : Pointer(UInt8), n : UInt64) : Bool
    ok = 0_u64
    {% begin %}
      {% at = CHECK_512_AT %}
      asm({{("
           vmovdqu64 ($1), %zmm16
           vmovdqu64 64($1), %zmm17
           vmovdqu64 ($2), %zmm18
           vmovdqu64 64($2), %zmm19
           vporq %zmm16, %zmm17, %zmm20
           vpternlogq $$0xfe, %zmm18, %zmm19, %zmm20
           vpmovb2m %zmm20, %k1
           kortestq %k1, %k1
           jz 1f" + SETUP_512.gsub(/LUT/, "$3") + CHECK_512_FIRST.gsub(/CUR/, "%zmm16") + "
           vmovdqa64 %zmm22, %zmm31" + at.gsub(/PTR/, "$1").gsub(/DSP/, "64").gsub(/CUR/, "%zmm17") +
              at.gsub(/PTR/, "$2").gsub(/DSP/, "0").gsub(/CUR/, "%zmm18") + at.gsub(/PTR/, "$2").gsub(/DSP/, "64").gsub(/CUR/, "%zmm19") + "
           vpsubusb 64($3), %zmm19, %zmm19
           vporq %zmm19, %zmm31, %zmm31
           vpmovb2m %zmm31, %k1
           kortestq %k1, %k1
           1:
           sete ${0:b}").split("\n").map(&.strip).join("\n")}}
              : "=q"(ok) : "r"(ptr), "r"(ptr + n - 128), "r"(TABLES_512.to_unsafe), "0"(0_u64)
              : "xmm16", "xmm17", "xmm18", "xmm19", "xmm20", "xmm21", "xmm22", "xmm23", "xmm24", "xmm25", "xmm26", "xmm27", "xmm31",
                "zmm16", "zmm17", "zmm18", "zmm19", "zmm20", "zmm21", "zmm22", "zmm23", "zmm24", "zmm25", "zmm26", "zmm27", "zmm31", "k1", "k2", "k3", "k4", "cc", "memory" : "volatile")
    {% end %}
    ok != 0
  end

  # 256 bytes at a time, each time either all ASCII or not, from an address that is a multiple of 64. The last 256
  # overlap those before them and look at the 16 bytes before that, so `n` is at least 272.
  @[NoInline]
  @[TargetFeature("+avx512f,+avx512bw,+avx512vl,+avx512vbmi")]
  def self.valid_long_512(ptr : Pointer(UInt8), n : UInt64) : Bool
    ok = 0_u64
    left = 0_u64
    one = Pointer(UInt8).null
    two = Pointer(UInt8).null
    {% begin %}
      {% at = CHECK_512_AT.gsub(/PTR/, "$1") %}
      {% setup = SETUP_512.gsub(/LUT/, "$6") %}
      {% ascii = "
           vmovdqu64 ($1), %zmm16
           vmovdqu64 64($1), %zmm17
           vmovdqu64 128($1), %zmm18
           vmovdqu64 192($1), %zmm19
           vporq %zmm16, %zmm17, %zmm20
           vpternlogq $$0xfe, %zmm18, %zmm19, %zmm20
           vpmovb2m %zmm20, %k1
           kortestq %k1, %k1" %}
      asm({{("
           vpxorq %xmm31, %xmm31, %xmm31
           vmovdqu64 ($1), %zmm16
           vmovdqu64 64($1), %zmm17
           vporq %zmm16, %zmm17, %zmm20
           vpmovb2m %zmm20, %k1
           kortestq %k1, %k1
           jnz 3f
           subq $$-128, $1
           andq $$-64, $1
           movq $5, $2
           subq $1, $2
           cmpq $$256, $2
           jb 2f
           .p2align 4
           1:" + ascii + "
           jnz 50f
           addq $$256, $1
           subq $$256, $2
           cmpq $$256, $2
           jae 1b
           2:
           leaq -64($5), $2
           leaq 64($1), $3
           leaq 128($1), $4
           cmpq $2, $1
           cmovaq $2, $1
           cmpq $2, $3
           cmovaq $2, $3
           cmpq $2, $4
           cmovaq $2, $4
           vmovdqu64 ($1), %zmm16
           vporq ($3), %zmm16, %zmm16
           vmovdqu64 ($4), %zmm17
           vpternlogq $$0xfe, ($2), %zmm17, %zmm16
           vpmovb2m %zmm16, %k1
           kortestq %k1, %k1
           jz 10f
           leaq -256($5), $1
           movl $$256, ${2:k}" + ascii + "
           50:" + setup + "
           jmp 5f
           3:" + setup + CHECK_512_FIRST.gsub(/CUR/, "%zmm16") + "
           vmovdqa64 %zmm22, %zmm31" + at.gsub(/DSP/, "64").gsub(/CUR/, "%zmm17") + "
           subq $$-128, $1
           andq $$-64, $1
           movq $5, $2
           subq $1, $2
           cmpq $$256, $2
           jb 6f
           .p2align 4
           4:" + ascii + "
           jz 7f
           5:" + at.gsub(/DSP/, "0").gsub(/CUR/, "%zmm16") + at.gsub(/DSP/, "64").gsub(/CUR/, "%zmm17") +
              at.gsub(/DSP/, "128").gsub(/CUR/, "%zmm18") + at.gsub(/DSP/, "192").gsub(/CUR/, "%zmm19") + "
           addq $$256, $1
           subq $$256, $2
           testl $$0xf00, ${2:k}
           jz 8f
           cmpq $$256, $2
           jae 4b
           6:
           testq $2, $2
           jz 9f
           leaq -256($5), $1
           movl $$256, ${2:k}
           jmp 4b
           7:
           vmovdqu8 -16($1), %xmm20
           vpsubusb 112($6), %xmm20, %xmm20
           vporq %zmm20, %zmm31, %zmm31
           addq $$256, $1
           subq $$256, $2
           cmpq $$256, $2
           jae 1b
           jmp 2b
           8:
           vpmovb2m %zmm31, %k1
           kortestq %k1, %k1
           jnz 10f
           cmpq $$256, $2
           jae 4b
           jmp 6b
           9:
           vmovdqu8 -16($5), %xmm20
           vpsubusb 112($6), %xmm20, %xmm20
           vporq %zmm20, %zmm31, %zmm31
           10:
           xorl ${0:k}, ${0:k}
           vpmovb2m %zmm31, %k1
           kortestq %k1, %k1
           sete ${0:b}").split("\n").map(&.strip).join("\n")}}
              : "=&q"(ok), "=&r"(ptr), "=&r"(left), "=&r"(one), "=&r"(two)
              : "r"(ptr + n), "r"(TABLES_512.to_unsafe), "1"(ptr)
              : "xmm16", "xmm17", "xmm18", "xmm19", "xmm20", "xmm21", "xmm22", "xmm23", "xmm24", "xmm25", "xmm26", "xmm27", "xmm31",
                "zmm16", "zmm17", "zmm18", "zmm19", "zmm20", "zmm21", "zmm22", "zmm23", "zmm24", "zmm25", "zmm26", "zmm27", "zmm31", "k1", "k2", "k3", "k4", "cc", "memory" : "volatile")
    {% end %}
    ok != 0
  end
end
