# The Base64 kernels of an earlier run, to time against.
# What the x86-64 Base64 kernels share: tables and the steps for one vector. The kernels are in SSE2/ (SSSE3), AVX2/ and
# AVX-512/.
#
# - A kernel takes the whole input. It has no scalar tail and reads and writes nothing outside the buffers: the last block
#   ends where the input ends and overlaps the one before it.
# - Up to 11 bytes (encoding) or 15 characters (decoding) are put together in two registers from loads that overlap.
# - The clobber lists name every vector register an `asm` uses, so Win64's xmm6 to xmm15 are saved. The AVX2 kernels end
#   with `vzeroupper`, and the AVX-512 ones use registers from 16 up, which need none.
module SIMD::X86::Run3Base64
  # --- Encoding ---
  # One table for each alphabet, with everything that the SSSE3 and AVX2 encoders load.
  private macro encode_tables(plus, slash)
    {% spread = [1, 0, 2, 1, 4, 3, 5, 4, 7, 6, 8, 7, 10, 9, 11, 10] %}
    StaticArray[
      # Offset 0: indexes that spread 12 bytes over 4 words, as 1, 0, 2, 1. The upper lane starts 4 bytes later
      {% for on in [0, 4] %} {% for i in spread %} {{i + on}}_u8, {% end %} {% end %}
      # Offset 32: the other way round
      {% for on in [4, 0] %} {% for i in spread %} {{i + on}}_u8, {% end %} {% end %}
      # Offsets 64 to 160: masks and factors that move the 6 bits of a character to a byte of their own
      {% for four in [[0x00, 0xfc, 0xc0, 0x0f], [0x40, 0x00, 0x00, 0x04], [0xf0, 0x03, 0x3f, 0x00], [0x10, 0x00, 0x00, 0x01]] %}
        {% for _ in 0...8 %} {% for byte in four %} {{byte}}_u8, {% end %} {% end %}
      {% end %}
      # Offsets 192 and 224
      {% for byte in [51, 25] %} {% for _ in 0...32 %} {{byte}}_u8, {% end %} {% end %}
      # Offset 256: what to add for A to Z, a to z, 0 to 9 and the last two characters
      {% for _ in 0...2 %}
        65_u8, 71_u8, {% for _ in 0...10 %} 252_u8, {% end %} {{plus}}_u8, {{slash}}_u8, 0_u8, 0_u8,
      {% end %}
      # Offset 288: for the last 12 bytes in the upper lane when they lack 0, 1 or 2 bytes. The lower lane spreads its first 12
      {% for lack in [0, 1, 2] %} {% for i in spread %} {{i}}_u8, {% end %} {% for i in spread %} {{i + lack}}_u8, {% end %} {% end %}
      # Offset 384: the same for a load of the last 16 bytes
      {% for lack in [0, 1, 2] %}
        {% for i in spread %} {{i}}_u8, {% end %} {% for i in spread %} {{i + lack + 4 > 15 ? 0x80 : i + lack + 4}}_u8, {% end %}
      {% end %}
      # Offset 480: 32 zeros, then what turns "A" into "="
      {% for _ in 0...32 %} 0_u8, {% end %} {% for _ in 0...16 %} 0x7c_u8, {% end %}
      # Offset 528: indexes that move the end of a vector to its start
      {% for i in 0...16 %} {{i}}_u8, {% end %} {% for _ in 0...16 %} 0x80_u8, {% end %}
    ]
  end

  # The offsets of "+" and "/", or "-" and "_", from 62 and 63
  private STD_ENCODE = encode_tables(237, 240)
  private URL_ENCODE = encode_tables(239, 32)

  private ENCODE_SETUP = "
    movdqu (LUT), %xmm8
    movdqu 64(LUT), %xmm9
    movdqu 96(LUT), %xmm10
    movdqu 128(LUT), %xmm11
    movdqu 160(LUT), %xmm12
    movdqu 192(LUT), %xmm13
    movdqu 224(LUT), %xmm14
    movdqu 256(LUT), %xmm15"

  # Turns 12 bytes of IN into 16 characters. IDX has the indexes for them. Uses the registers 6 and 7.
  private ENCODE = "
    pshufb IDX, IN
    movdqa IN, %xmm6
    pand %xmm9, %xmm6
    pmulhuw %xmm10, %xmm6
    pand %xmm11, IN
    pmullw %xmm12, IN
    por %xmm6, IN
    movdqa IN, %xmm6
    psubusb %xmm13, %xmm6
    movdqa IN, %xmm7
    pcmpgtb %xmm14, %xmm7
    psubb %xmm7, %xmm6
    movdqa %xmm15, %xmm7
    pshufb %xmm6, %xmm7
    paddb %xmm7, IN"

  # The last 4 groups of 3 bytes. LACK is how many bytes the last group lacks, FULL the number of characters with padding
  # and SIZE the number to write. Without padding fewer than 16 are left, which two stores write.
  {% begin %}
    private ENCODE_END = {{"
    movq LACK, %rax
    shlq $$5, %rax
    movdqu 304(LUT, %rax), %xmm3
    movdqu 496(LUT, LACK), %xmm4
    movq -12(END), %xmm0
    movd -4(END), %xmm1
    punpcklqdq %xmm1, %xmm0" + ENCODE.gsub(/IN/, "%xmm0").gsub(/IDX/, "%xmm3") + "
    pxor %xmm4, %xmm0
    movq %xmm0, -16(DST, FULL)
    movq SIZE, %rax
    subq FULL, %rax
    movdqu 536(LUT, %rax), %xmm3
    pshufb %xmm3, %xmm0
    movq %xmm0, -8(DST, SIZE)"}}
  {% end %}

  private ENCODE_SETUP_256 = "
    vmovdqu 64(LUT), %ymm9
    vmovdqu 96(LUT), %ymm10
    vmovdqu 128(LUT), %ymm11
    vmovdqu 160(LUT), %ymm12
    vmovdqu 192(LUT), %ymm13
    vmovdqu 224(LUT), %ymm14
    vmovdqu 256(LUT), %ymm15"

  # Turns 24 bytes of IN into 32 characters.
  private ENCODE_256 = "
    vpshufb IDX, IN, IN
    vpand %ymm9, IN, %ymm6
    vpmulhuw %ymm10, %ymm6, %ymm6
    vpand %ymm11, IN, IN
    vpmullw %ymm12, IN, IN
    vpor %ymm6, IN, IN
    vpsubusb %ymm13, IN, %ymm6
    vpcmpgtb %ymm14, IN, %ymm7
    vpsubb %ymm7, %ymm6, %ymm6
    vpshufb %ymm6, %ymm15, %ymm6
    vpaddb %ymm6, IN, IN"

  # The same for one vector only, with the constants from memory.
  {% begin %}
    private ENCODE_ONCE_256 = {{"
    vmovdqu 256(LUT), %ymm5" + ENCODE_256.lines[2..].join("\n").gsub(/%ymm9/, "64(LUT)").gsub(/%ymm10/, "96(LUT)").gsub(/%ymm11/, "128(LUT)")
                                  .gsub(/%ymm12/, "160(LUT)").gsub(/%ymm13/, "192(LUT)").gsub(/%ymm14/, "224(LUT)").gsub(/%ymm15/, "%ymm5").gsub(/^/, "\n")}}
  {% end %}

  # The 24 bytes at PTR, without reading any other
  {% begin %}
    private ENCODE_256_AT = {{"
    vmovdqu DSP(PTR), %xmm0
    vinserti128 $$1, DSP+8(PTR), %ymm0, %ymm0" + ENCODE_256.gsub(/IN/, "%ymm0").gsub(/IDX/, "(LUT)")}}
  {% end %}

  # The same for AVX-512 with VBMI.
  private macro encode_tables_512(last)
    StaticArray[
      # Offset 0: indexes that spread 48 bytes over 16 words, as 1, 0, 2, 1
      {% for i in 0...16 %} {{i * 3 + 1}}_u8, {{i * 3}}_u8, {{i * 3 + 2}}_u8, {{i * 3 + 1}}_u8, {% end %}
      # Offset 64: the alphabet
      {% for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789".chars + last %} {{c}}.ord.to_u8, {% end %}
      # Offset 128: the first bit of each character in two words
      10_u8, 4_u8, 22_u8, 16_u8, 42_u8, 36_u8, 54_u8, 48_u8,
      # Offset 136: the first indexes, 16 bytes on
      {% for i in 0...16 %} {{i * 3 + 17}}_u8, {{i * 3 + 16}}_u8, {{i * 3 + 18}}_u8, {{i * 3 + 17}}_u8, {% end %}
      # Offset 200
      '='.ord.to_u8,
    ]
  end

  private STD_ENCODE_512 = encode_tables_512(['+', '/'])
  private URL_ENCODE_512 = encode_tables_512(['-', '_'])

  # --- Decoding ---
  # One table for each alphabet, with everything that the SSSE3 and AVX2 decoders load. A character is bad when `by_low` for
  # its low 4 bits and `by_high` for the others share a bit. The upper 4 bits, plus 1 for characters above `limit`, are
  # the index of what to add to get a number from 0 to 63. `spec/Base64_spec.cr` tests all 256 bytes.
  private macro decode_tables(by_low, by_high, offsets, limit)
    {% pack = [2, 1, 0, 6, 5, 4, 10, 9, 8, 14, 13, 12, 128, 128, 128, 128] %}
    StaticArray[
      # Offsets 0, 32 and 64
      {% for lane in [by_low, by_low, by_high, by_high, offsets, offsets] %} {% for byte in lane %} {{byte}}_u8, {% end %} {% end %}
      # Offsets 96 and 128
      {% for byte in [limit, 15] %} {% for _ in 0...32 %} {{byte}}_u8, {% end %} {% end %}
      # Offsets 160 and 192: factors that join 4 numbers of 6 bits
      {% for four in [[0x40, 0x01, 0x40, 0x01], [0x00, 0x10, 0x01, 0x00]] %}
        {% for _ in 0...8 %} {% for byte in four %} {{byte}}_u8, {% end %} {% end %}
      {% end %}
      # Offset 224: indexes that put the 3 bytes of each word in order
      {% for lane in [pack, pack] %} {% for byte in lane %} {{byte}}_u8, {% end %} {% end %}
      # Offset 256: for a last group that lacks 0, 1 or 2 characters, indexes that move the upper lane by as many bytes
      {% for lack in [0, 1, 2] %}
        {% for i in 0...16 %} {{i}}_u8, {% end %} {% for i in 0...16 %} {{i + lack > 15 ? 128 : i + lack}}_u8, {% end %}
      {% end %}
      # Offset 352: 16 zeros, then the character for 0
      {% for _ in 0...16 %} 0_u8, {% end %} {% for _ in 0...16 %} 65_u8, {% end %}
    ]
  end

  private STD_DECODE = decode_tables(
    [11, 3, 3, 3, 3, 3, 3, 3, 3, 3, 7, 21, 23, 23, 23, 21],
    [1, 1, 2, 4, 8, 16, 8, 16, 1, 1, 1, 1, 1, 1, 1, 1],
    [0, 0, 19, 16, 4, 191, 191, 185, 185, 0, 0, 0, 0, 0, 0, 0],
    43)
  private URL_DECODE = decode_tables(
    [11, 3, 3, 3, 3, 3, 3, 3, 3, 3, 7, 55, 55, 53, 55, 39],
    [1, 1, 2, 4, 8, 16, 8, 32, 1, 1, 1, 1, 1, 1, 1, 1],
    [0, 0, 17, 4, 191, 191, 224, 185, 185, 0, 0, 0, 0, 0, 0, 0],
    90)

  private DECODE_SETUP = "
    movdqu (LUT), %xmm8
    movdqu 32(LUT), %xmm9
    movdqu 64(LUT), %xmm10
    movdqu 96(LUT), %xmm11
    movdqu 128(LUT), %xmm4
    movdqu 160(LUT), %xmm12
    movdqu 192(LUT), %xmm13
    movdqu 224(LUT), %xmm14
    pxor %xmm15, %xmm15"

  # Turns 16 characters of IN into numbers. Bad ones leave a bit in register 15. Uses the registers 5 to 7.
  private DECODE_VALUES = "
    movdqa IN, %xmm5
    psrld $$4, %xmm5
    pand %xmm4, %xmm5
    movdqa IN, %xmm6
    pand %xmm4, %xmm6
    movdqa %xmm8, %xmm7
    pshufb %xmm6, %xmm7
    movdqa %xmm9, %xmm6
    pshufb %xmm5, %xmm6
    pand %xmm6, %xmm7
    por %xmm7, %xmm15
    movdqa IN, %xmm6
    pcmpgtb %xmm11, %xmm6
    psubb %xmm6, %xmm5
    movdqa %xmm10, %xmm6
    pshufb %xmm5, %xmm6
    paddb %xmm6, IN"

  # Joins 16 numbers of IN into 12 bytes, followed by zeros.
  private DECODE_JOIN = "
    pmaddubsw %xmm12, IN
    pmaddwd %xmm13, IN
    pshufb %xmm14, IN"

  # Leaves 0 in BAD when no character was bad.
  private DECODE_BAD = "
    pxor %xmm5, %xmm5
    pcmpeqb %xmm5, %xmm15
    pmovmskb %xmm15, BAD
    xorl $$0xffff, BAD"

  private DECODE_SETUP_256 = "
    vmovdqu (LUT), %ymm8
    vmovdqu 32(LUT), %ymm9
    vmovdqu 64(LUT), %ymm10
    vmovdqu 96(LUT), %ymm11
    vmovdqu 128(LUT), %ymm4
    vmovdqu 160(LUT), %ymm12
    vmovdqu 192(LUT), %ymm13
    vmovdqu 224(LUT), %ymm14
    vpxor %xmm15, %xmm15, %xmm15"

  private DECODE_VALUES_256 = "
    vpsrld $$4, IN, %ymm5
    vpand %ymm4, %ymm5, %ymm5
    vpand %ymm4, IN, %ymm6
    vpshufb %ymm6, %ymm8, %ymm6
    vpshufb %ymm5, %ymm9, %ymm7
    vpand %ymm6, %ymm7, %ymm7
    vpor %ymm7, %ymm15, %ymm15
    vpcmpgtb %ymm11, IN, %ymm6
    vpsubb %ymm6, %ymm5, %ymm5
    vpshufb %ymm5, %ymm10, %ymm5
    vpaddb %ymm5, IN, IN"

  # Joins 16 numbers in each lane of IN into 12 bytes, followed by zeros.
  private DECODE_JOIN_256 = "
    vpmaddubsw %ymm12, IN, IN
    vpmaddwd %ymm13, IN, IN
    vpshufb %ymm14, IN, IN"

  # Both for one vector only, with the constants from memory. LACK, times 32, says how far to move the upper lane. Bad
  # characters set BAD to 1.
  private DECODE_ONCE_256 = "
    vmovdqu (LUT), %ymm8
    vmovdqu 32(LUT), %ymm9
    vmovdqu 64(LUT), %ymm10
    vmovdqu 128(LUT), %ymm4
    vpsrld $$4, %ymm0, %ymm5
    vpand %ymm4, %ymm5, %ymm5
    vpand %ymm4, %ymm0, %ymm6
    vpshufb %ymm6, %ymm8, %ymm6
    vpshufb %ymm5, %ymm9, %ymm7
    vpcmpgtb 96(LUT), %ymm0, %ymm1
    vpsubb %ymm1, %ymm5, %ymm5
    vpshufb %ymm5, %ymm10, %ymm5
    vpaddb %ymm5, %ymm0, %ymm0
    vpshufb 256(LUT, LACK), %ymm0, %ymm0
    vpmaddubsw 160(LUT), %ymm0, %ymm0
    vpmaddwd 192(LUT), %ymm0, %ymm0
    vpshufb 224(LUT), %ymm0, %ymm0
    xorl BAD, BAD
    vptest %ymm6, %ymm7
    setnz BYTE"

  # The end of a decoder. `rest` holds the last 8 of the 12 bytes of the last 4 groups, of which `lack` do not exist: they
  # must be zero. Writes the last 4 bytes that exist. The kernel has written those before.
  @[AlwaysInline]
  private def self.decode_end?(end_of_output : Pointer(UInt8), lack : UInt64, rest : UInt64, bad : UInt32) : Bool
    last = rest.unsafe_shr((4_u64 &- lack) &* 8).to_u32!
    asm("movl $1, ($0)" :: "r"(end_of_output - 4), "r"(last) : "memory" : "volatile")
    (rest.unsafe_shr(32).unsafe_shl(lack &* 8).unsafe_shr(32) | bad) == 0
  end

  # The same for AVX-512 with VBMI. A character is the index of its number. Others get 0x80, and so do bytes over 127 from
  # their own top bit.
  private macro decode_tables_512(alphabet)
    StaticArray[
      {% numbers = {} of Nil => Nil %}
      {% for char, i in alphabet.chars %} {% numbers[char.ord] = i %} {% end %}
      {% for c in 0...128 %} {{numbers[c] || 0x80}}_u8, {% end %}
      # Offset 128: indexes that put the 3 bytes of each word in order. Offset 192: factors that join 4 numbers of 6 bits
      {% for i in 0...16 %} {{i * 4 + 2}}_u8, {{i * 4 + 1}}_u8, {{i * 4}}_u8, {% end %} {% for _ in 0...16 %} 0_u8, {% end %}
      0x40_u8, 0x01_u8, 0x40_u8, 0x01_u8, 0x00_u8, 0x10_u8, 0x01_u8, 0x00_u8,
      # Offset 200: the character for 0
      65_u8,
    ]
  end

  private STD_DECODE_512 = decode_tables_512("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/")
  private URL_DECODE_512 = decode_tables_512("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_")
end

# x86-64 Base64 kernels in SSE2/ (tiers 1–2, SSE2 and SSE41).
# Split from src/SIMD/backends/x86/Base64.cr by tools/x86-backend-layout.cr.
# See "Backend Directory Layout" in docs/ARCHITECTURE.md.
module SIMD::X86::Run3Base64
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

  # Decodes all `n` characters, at least 2 and without padding, into `size` bytes. False when one is not in the alphabet or
  # the last has bits that no byte takes. What it has written then has no meaning.
  @[NoInline]
  @[TargetFeature("+ssse3")]
  def self.decode_ssse3(dst : Pointer(UInt8), src : Pointer(UInt8), n : UInt64, size : UInt64, urlsafe : Bool) : Bool
    tables = urlsafe ? URL_DECODE.to_unsafe : STD_DECODE.to_unsafe
    return decode_under_16?(dst, src, n, size, tables) if n < 16
    lack = (0_u64 &- n) & 3
    return decode_long?(dst, src, n, size, lack, tables) if n > 32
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

# x86-64 Base64 kernels in AVX2/.
# Split from src/SIMD/backends/x86/Base64.cr by tools/x86-backend-layout.cr.
# See "Backend Directory Layout" in docs/ARCHITECTURE.md.
module SIMD::X86::Run3Base64
  # Encodes all `n` bytes, at least 1, into `size` characters, which are fewer without padding. Up to 24 bytes take one
  # vector: the first 12 bytes are in its lower lane and the last 12 in the upper one.
  @[NoInline]
  @[TargetFeature("+avx2")]
  def self.encode_avx2(dst : Pointer(UInt8), src : Pointer(UInt8), n : UInt64, size : UInt64, urlsafe : Bool) : Nil
    tables = urlsafe ? URL_ENCODE.to_unsafe : STD_ENCODE.to_unsafe
    return encode_under_12_avx2(dst, src, n, size, tables) if n < 12
    full = (n &+ 2).unsafe_div(3_u64) &* 4
    lack = full.unsafe_shr(2) &* 3 &- n
    return encode_long_avx2(dst, src, n, size, full, lack, tables) if n > 24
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
           vpshufb ($4), %xmm0, %xmm0" + ENCODE_ONCE_256.gsub(/LUT/, "$4").gsub(/IN/, "%ymm0").gsub(/ymm/, "xmm") + "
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
  private def self.encode_long_avx2(dst : Pointer(UInt8), src : Pointer(UInt8), n : UInt64, size : UInt64, full : UInt64, lack : UInt64, tables : Pointer(UInt8)) : Nil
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
  # the last has bits that no byte takes. What it has written then has no meaning. 16 to 32 characters take one vector: the
  # first 16 are in its lower lane and the last 16 in the upper one.
  @[NoInline]
  @[TargetFeature("+avx2")]
  def self.decode_avx2(dst : Pointer(UInt8), src : Pointer(UInt8), n : UInt64, size : UInt64, urlsafe : Bool) : Bool
    tables = urlsafe ? URL_DECODE.to_unsafe : STD_DECODE.to_unsafe
    return decode_under_16_avx2?(dst, src, n, size, tables) if n < 16
    lack = (0_u64 &- n) & 3
    return decode_long_avx2?(dst, src, n, size, lack, tables) if n > 32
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

# x86-64 Base64 kernels in AVX-512/.
# Split from src/SIMD/backends/x86/Base64.cr by tools/x86-backend-layout.cr.
# See "Backend Directory Layout" in docs/ARCHITECTURE.md.
module SIMD::X86::Run3Base64
  # Encodes all `n` bytes, at least 1, into `size` characters, which are fewer without padding. 48 bytes make 64
  # characters. The last 1 to 48 bytes go through a masked load and a masked store. Registers 16 and up need no
  # `vzeroupper`.
  @[NoInline]
  @[TargetFeature("+avx512f,+avx512bw,+avx512vl,+avx512vbmi")]
  def self.encode_avx512vbmi(dst : Pointer(UInt8), src : Pointer(UInt8), n : UInt64, size : UInt64, urlsafe : Bool) : Nil
    tables = urlsafe ? URL_ENCODE_512.to_unsafe : STD_ENCODE_512.to_unsafe
    blocks = (n &- 1).unsafe_div(48_u64)
    last = n &- blocks &* 48
    letters = (last &* 4 &+ 2).unsafe_div(3_u64)
    write = size &- blocks &* 64
    at = 0_u64
    to = 0_u64
    left = 0_u64
    {% begin %}
      {% block = "
           vpermb REG, IDX, REG
           vpmultishiftqb REG, %zmm17, REG
           vpermb %zmm18, REG, REG" %}
      asm({{("
           vmovdqu64 ($7), %zmm16
           vpbroadcastq 128($7), %zmm17
           vmovdqu64 64($7), %zmm18
           subq $$4, $2
           jb 2f
           vmovdqu64 136($7), %zmm19
           1:
           vmovdqu64 ($0), %zmm20
           vmovdqu64 48($0), %zmm21
           vmovdqu64 96($0), %zmm22
           vmovdqu64 128($0), %zmm23" + block.gsub(/REG/, "%zmm20").gsub(/IDX/, "%zmm16") + block.gsub(/REG/, "%zmm21").gsub(/IDX/, "%zmm16") + block.gsub(/REG/, "%zmm22").gsub(/IDX/, "%zmm16") + block.gsub(/REG/, "%zmm23").gsub(/IDX/, "%zmm19") + "
           vmovdqu64 %zmm20, ($1)
           vmovdqu64 %zmm21, 64($1)
           vmovdqu64 %zmm22, 128($1)
           vmovdqu64 %zmm23, 192($1)
           addq $$192, $0
           addq $$256, $1
           subq $$4, $2
           jae 1b
           2:
           addq $$4, $2
           jz 4f
           kmovq $6, %k1
           3:
           vmovdqu8 ($0), %zmm20{%k1}{z}" + block.gsub(/REG/, "%zmm20").gsub(/IDX/, "%zmm16") + "
           vmovdqu64 %zmm20, ($1)
           addq $$48, $0
           addq $$64, $1
           decq $2
           jnz 3b
           4:
           kmovq $3, %k1
           kmovq $4, %k2
           kmovq $5, %k3
           vmovdqu8 ($0), %zmm20{%k1}{z}
           vpbroadcastb 200($7), %zmm21" + block.gsub(/REG/, "%zmm20").gsub(/IDX/, "%zmm16") + "
           vmovdqu8 %zmm20, %zmm21{%k2}
           vmovdqu8 %zmm21, ($1){%k3}").split("\n").map(&.strip).join("\n")}}
              : "=&r"(at), "=&r"(to), "=&r"(left)
              : "r"(UInt64::MAX.unsafe_shr(64_u64 &- last)), "r"(UInt64::MAX.unsafe_shr(64_u64 &- letters)), "r"(UInt64::MAX.unsafe_shr(64_u64 &- write)),
                "r"(0xffff_ffff_ffff_u64), "r"(tables), "0"(src), "1"(dst), "2"(blocks)
              : "zmm16", "zmm17", "zmm18", "zmm19", "zmm20", "zmm21", "zmm22", "zmm23", "k1", "k2", "k3", "cc", "memory" : "volatile")
    {% end %}
  end

  # Decodes all `n` characters, at least 2 and without padding, into `size` bytes. False when one is not in the alphabet or
  # the last has bits that no byte takes. What it has written then has no meaning. 64 characters make 48 bytes. The last 1 to
  # 64 go through a masked load, which leaves "A" after them, and a masked store.
  @[NoInline]
  @[TargetFeature("+avx512f,+avx512bw,+avx512vl,+avx512vbmi")]
  def self.decode_avx512vbmi(dst : Pointer(UInt8), src : Pointer(UInt8), n : UInt64, size : UInt64, urlsafe : Bool) : Bool
    tables = urlsafe ? URL_DECODE_512.to_unsafe : STD_DECODE_512.to_unsafe
    blocks = (n &- 1).unsafe_shr(6)
    write = size &- blocks &* 48
    lack = (0_u64 &- n) & 3
    at = 0_u64
    to = 0_u64
    left = 0_u64
    bad = 0_u64
    over = 0_u64
    {% begin %}
      {% block = "
           vmovdqa64 REG, %zmm24
           vpermi2b %zmm17, %zmm16, REG
           vpternlogd $$0xfe, REG, %zmm24, %zmm21
           vpmaddubsw %zmm19, REG, REG
           vpmaddwd %zmm20, REG, REG
           vpermb REG, %zmm18, REG" %}
      asm({{("
           vmovdqu64 ($9), %zmm16
           vmovdqu64 64($9), %zmm17
           vmovdqu64 128($9), %zmm18
           vpbroadcastd 192($9), %zmm19
           vpbroadcastd 196($9), %zmm20
           vpxord %xmm21, %xmm21, %xmm21
           kmovq $8, %k3
           subq $$4, $2
           jb 2f
           1:
           vmovdqu64 ($0), %zmm22" + block.gsub(/REG/, "%zmm22") + "
           vmovdqu64 %zmm22, ($1)
           vmovdqu64 64($0), %zmm23" + block.gsub(/REG/, "%zmm23") + "
           vmovdqu64 %zmm23, 48($1)
           vmovdqu64 128($0), %zmm22" + block.gsub(/REG/, "%zmm22") + "
           vmovdqu64 %zmm22, 96($1)
           vmovdqu64 192($0), %zmm23" + block.gsub(/REG/, "%zmm23") + "
           vmovdqu8 %zmm23, 144($1){%k3}
           addq $$256, $0
           addq $$192, $1
           subq $$4, $2
           jae 1b
           2:
           addq $$4, $2
           jz 4f
           3:
           vmovdqu64 ($0), %zmm22" + block.gsub(/REG/, "%zmm22") + "
           vmovdqu8 %zmm22, ($1){%k3}
           addq $$64, $0
           addq $$48, $1
           decq $2
           jnz 3b
           4:
           kmovq $5, %k1
           kmovq $6, %k2
           vpbroadcastb 200($9), %zmm22
           vmovdqu8 ($0), %zmm22{%k1}" + block.gsub(/REG/, "%zmm22") + "
           vmovdqu8 %zmm22, ($1){%k2}
           kmovq $7, %k1
           vptestmb %zmm22, %zmm22, %k2{%k1}
           vpmovb2m %zmm21, %k1
           kmovq %k1, $3
           kmovq %k2, $4").split("\n").map(&.strip).join("\n")}}
              : "=&r"(at), "=&r"(to), "=&r"(left), "=&r"(bad), "=&r"(over)
              : "r"(UInt64::MAX.unsafe_shr(63_u64 &- ((n &- 1) & 63))), "r"(UInt64::MAX.unsafe_shr(64_u64 &- write)),
                "r"(1_u64.unsafe_shl(lack).&-(1).unsafe_shl(write)), "r"(0xffff_ffff_ffff_u64), "r"(tables), "0"(src), "1"(dst), "2"(blocks)
              : "zmm16", "zmm17", "zmm18", "zmm19", "zmm20", "zmm21", "zmm22", "zmm23", "zmm24", "k1", "k2", "k3", "cc", "memory" : "volatile")
    {% end %}
    (bad | over) == 0
  end
end
