# What the x86-64 Base64 kernels share: tables and the steps for one vector. The kernels are in SSE2/ (SSSE3), AVX2/ and
# AVX-512/.
#
# - A kernel takes the whole input. It has no scalar tail and reads and writes nothing outside the buffers: the last block
#   ends where the input ends and overlaps the one before it.
# - Up to 11 bytes (encoding) or 15 characters (decoding) are put together in two registers from loads that overlap.
# - The clobber lists name every vector register an `asm` uses, so Win64's xmm6 to xmm15 are saved. The AVX2 kernels end
#   with `vzeroupper`, and the AVX-512 ones use registers from 16 up, which need none.
module SIMD::X86::Base64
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
      # Offset 224: indexes that put each 3 bytes in order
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
      # Offset 128: indexes that put each 3 bytes in order. Offset 192: factors that join 4 numbers of 6 bits
      {% for i in 0...16 %} {{i * 4 + 2}}_u8, {{i * 4 + 1}}_u8, {{i * 4}}_u8, {% end %} {% for _ in 0...16 %} 0_u8, {% end %}
      0x40_u8, 0x01_u8, 0x40_u8, 0x01_u8, 0x00_u8, 0x10_u8, 0x01_u8, 0x00_u8,
      # Offset 200: the character for 0
      65_u8,
    ]
  end

  private STD_DECODE_512 = decode_tables_512("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/")
  private URL_DECODE_512 = decode_tables_512("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_")

  # --- Words in general registers ---
  # Reads a word at any address.
  private macro word(address, type)
    begin
      %word = uninitialized {{type}}
      asm("mov{{type.resolve == UInt32 ? "l".id : "q".id}} ($1), $0" : "=r"(%word) : "r"({{address}}) : "memory" : "volatile")
      %word
    end
  end

  # Writes a word at any address.
  private macro store(address, word)
    asm("mov $1, ($0)" :: "r"({{address}}), "r"({{word}}) : "memory" : "volatile")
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
end
