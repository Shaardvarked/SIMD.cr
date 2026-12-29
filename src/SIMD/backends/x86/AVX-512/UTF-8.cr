# x86-64 UTF-8 kernels in AVX-512/. They need AVX-512 VBMI for `vpermb`. A CPU without it runs the AVX2 kernels.
module SIMD::X86::UTF8
  {% begin %}
    private TABLES_512 = StaticArray[
      # Offset 0: what to subtract from the byte after a lead byte, by the low 6 bits of the lead. The result is under
      # 0x80 when that byte may follow. The idea of this table comes from ffutf by Peter Fors (MIT license), which
      # simdutf uses too.
      {% for i in 0...64 %}
        {{i < 2 || i > 52 ? 0xc0 : i == 32 ? 0xa0 : i == 45 ? 0x20 : i == 48 ? 0x90 : i == 52 ? 0x10 : 0x80}}_u8,
      {% end %}
      # Offset 64: the same limits for the last 3 bytes of the input, which nothing follows
      {% for _ in 0...61 %} 0xff_u8, {% end %} 0x70_u8, 0x60_u8, 0x40_u8,
      # Offsets 128, 132 and 136: what turns lead bytes of at least 2, 3 and 4 bytes into 0x80 and up
      {% for byte in [0x40, 0x60, 0x70] %} {{byte}}_u8, {{byte}}_u8, {{byte}}_u8, {{byte}}_u8, {% end %}
    ]
  {% end %}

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
                : "zmm16", "zmm17", "zmm18", "zmm19", "zmm20", "zmm21", "zmm22", "zmm23", "zmm24", "zmm25", "zmm26", "zmm27", "zmm31", "k1", "k2", "k3", "k4", "cc", "memory" : "volatile")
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
              : "zmm16", "zmm17", "zmm18", "zmm19", "zmm20", "zmm21", "zmm22", "zmm23", "zmm24", "zmm25", "zmm26", "zmm27", "zmm31", "k1", "k2", "k3", "k4", "cc", "memory" : "volatile")
    {% end %}
    ok != 0
  end

  # 129 to 256 bytes: the first 128 and the last 128. Up to 192 the first 128 and the last 64 are enough, and the block
  # between them could have less than 3 bytes before it.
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
           vmovdqa64 %zmm22, %zmm31" + at.gsub(/PTR/, "$1").gsub(/DSP/, "64").gsub(/CUR/, "%zmm17") + "
           cmpq $$192, $4
           jbe 2f" + at.gsub(/PTR/, "$2").gsub(/DSP/, "0").gsub(/CUR/, "%zmm18") + "
           2:" + at.gsub(/PTR/, "$2").gsub(/DSP/, "64").gsub(/CUR/, "%zmm19") + "
           vpsubusb 64($3), %zmm19, %zmm19
           vporq %zmm19, %zmm31, %zmm31
           vpmovb2m %zmm31, %k1
           kortestq %k1, %k1
           1:
           sete ${0:b}").split("\n").map(&.strip).join("\n")}}
              : "=q"(ok) : "r"(ptr), "r"(ptr + n - 128), "r"(TABLES_512.to_unsafe), "r"(n), "0"(0_u64)
              : "zmm16", "zmm17", "zmm18", "zmm19", "zmm20", "zmm21", "zmm22", "zmm23", "zmm24", "zmm25", "zmm26", "zmm27", "zmm31", "k1", "k2", "k3", "k4", "cc", "memory" : "volatile")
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
              : "zmm16", "zmm17", "zmm18", "zmm19", "zmm20", "zmm21", "zmm22", "zmm23", "zmm24", "zmm25", "zmm26", "zmm27", "zmm31", "k1", "k2", "k3", "k4", "cc", "memory" : "volatile")
    {% end %}
    ok != 0
  end
end
