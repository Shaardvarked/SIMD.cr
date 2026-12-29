# x86-64 SIMD Base64 encode and decode kernels
# (AVX-512VBMI, AVX2, and SSSE3).
#
# - Stores are sized to fit and never write past the end of the output.
# - AVX2 encode uses two 16-byte loads under `src_idx + 28 <= src_len`, so it reads
#   nothing before or past the input.
# - Clobbers name the vector registers each block touches (SSSE3) or all 16 (AVX2, AVX-512),
#   so Win64's callee-saved xmm6..xmm15 are covered, plus k1 (and k2 in AVX-512 decode), cc
#   and memory. Broadcasts read `%eax`. AVX2 and AVX-512 asm blocks end
#   with vzeroupper. Short inputs return before entering those blocks.
# - Verified bit-extraction constants (0x0FC0_FC00, 0x0400_0040, 0x003F_03F0,
#   0x0100_0010) and AVX-512VBMI vpermi2b + raw bit-7 OR decode validation.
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
      # Offset 288: for the last 12 bytes when they lack 0, 1 or 2 bytes, for a load of those 12 bytes
      {% for lack in [0, 1, 2] %} {% for i in spread %} {{i + lack}}_u8, {% end %} {% end %}
      # Offset 336: the same for a load of 16 bytes in the upper lane. The lower lane spreads its first 12 bytes
      {% for lack in [0, 1, 2] %}
        {% for i in spread %} {{i}}_u8, {% end %} {% for i in spread %} {{i + lack + 4 > 15 ? 0x80 : i + lack + 4}}_u8, {% end %}
      {% end %}
      # Offset 432: 32 zeros, then what turns "A" into "="
      {% for _ in 0...32 %} 0_u8, {% end %} {% for _ in 0...16 %} 0x7c_u8, {% end %}
      # Offset 480: indexes that move the end of a vector to its start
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
    shlq $$4, %rax
    movdqu 288(LUT, %rax), %xmm3
    movdqu 448(LUT, LACK), %xmm4
    movq -12(END), %xmm0
    movd -4(END), %xmm1
    punpcklqdq %xmm1, %xmm0" + ENCODE.gsub(/IN/, "%xmm0").gsub(/IDX/, "%xmm3") + "
    pxor %xmm4, %xmm0
    movq %xmm0, -16(DST, FULL)
    movq SIZE, %rax
    subq FULL, %rax
    movdqu 488(LUT, %rax), %xmm3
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
  # One table for each alphabet, with everything that the SSSE3 and AVX2 decoders load. `by_low` and `by_low_check` give,
  # for the low 4 bits of a character, a number to average with the character shifted right by 3. The average is the index
  # into `offsets`, whose entry makes the character a number from 0 to 63, and into `limits`, whose entry added to the
  # character is negative when the character is not in the alphabet. `spec/Base64_spec.cr` tests all 256 bytes.
  private macro decode_tables(by_low, by_low_check, offsets, limits)
    {% pack = [2, 1, 0, 6, 5, 4, 10, 9, 8, 14, 13, 12, 128, 128, 128, 128] %}
    StaticArray[
      # Offsets 0, 32, 64 and 96
      {% for lane in [by_low, by_low, by_low_check, by_low_check, offsets, offsets, limits, limits] %}
        {% for byte in lane %} {{byte}}_u8, {% end %}
      {% end %}
      # Offsets 128 and 160: factors that join 4 numbers of 6 bits
      {% for four in [[0x40, 0x01, 0x40, 0x01], [0x00, 0x10, 0x01, 0x00]] %}
        {% for _ in 0...8 %} {% for byte in four %} {{byte}}_u8, {% end %} {% end %}
      {% end %}
      # Offset 192: indexes that put the 3 bytes of each word in order, and offset 224 words that close the gap between lanes
      {% for lane in [pack, pack] %} {% for byte in lane %} {{byte}}_u8, {% end %} {% end %}
      {% for word in [0, 1, 2, 4, 5, 6, 3, 7] %} {{word}}_u8, 0_u8, 0_u8, 0_u8, {% end %}
      # Offset 256: for a last group that lacks 0, 1 or 2 characters, indexes that move the upper lane by as many bytes
      {% for lack in [0, 1, 2] %}
        {% for i in 0...16 %} {{i}}_u8, {% end %} {% for i in 0...16 %} {{i + lack > 15 ? 128 : i + lack}}_u8, {% end %}
      {% end %}
      # Offset 352: 16 zeros, then the character for 0
      {% for _ in 0...16 %} 0_u8, {% end %} {% for _ in 0...16 %} 65_u8, {% end %}
    ]
  end

  private STD_DECODE = decode_tables(
    [0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 12, 0, 0, 0, 14],
    [5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 6, 10, 10, 10, 6],
    [0, 0, 0, 4, 4, 191, 191, 185, 185, 19, 16, 191, 191, 185, 185, 0],
    [128, 128, 128, 207, 200, 184, 213, 166, 181, 134, 180, 128, 148, 128, 128, 128])
  private URL_DECODE = decode_tables(
    [0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 12, 0, 12],
    [5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 6, 6, 6, 14, 14],
    [0, 0, 0, 4, 4, 191, 191, 185, 185, 17, 0, 191, 224, 185, 0, 0],
    [128, 128, 128, 207, 200, 184, 211, 166, 181, 134, 149, 128, 178, 161, 146, 128])

  private DECODE_SETUP = "
    movdqu (LUT), %xmm8
    movdqu 32(LUT), %xmm9
    movdqu 64(LUT), %xmm10
    movdqu 96(LUT), %xmm11
    movdqu 128(LUT), %xmm12
    movdqu 160(LUT), %xmm13
    movdqu 192(LUT), %xmm14
    pxor %xmm15, %xmm15"

  # Turns 16 characters of IN into numbers. Bytes of register 15 turn negative for characters outside the alphabet. Uses
  # the registers 5 to 7.
  private DECODE_VALUES = "
    movdqa IN, %xmm5
    psrld $$3, %xmm5
    movdqa %xmm8, %xmm6
    pshufb IN, %xmm6
    pavgb %xmm5, %xmm6
    movdqa %xmm9, %xmm7
    pshufb IN, %xmm7
    pavgb %xmm5, %xmm7
    movdqa %xmm10, %xmm5
    pshufb %xmm6, %xmm5
    movdqa %xmm11, %xmm6
    pshufb %xmm7, %xmm6
    paddsb IN, %xmm6
    por %xmm6, %xmm15
    paddsb %xmm5, IN"

  # Joins 16 numbers of IN into 12 bytes, followed by zeros.
  private DECODE_JOIN = "
    pmaddubsw %xmm12, IN
    pmaddwd %xmm13, IN
    pshufb %xmm14, IN"

  private DECODE_SETUP_256 = "
    vmovdqu (LUT), %ymm8
    vmovdqu 32(LUT), %ymm9
    vmovdqu 64(LUT), %ymm10
    vmovdqu 96(LUT), %ymm11
    vmovdqu 128(LUT), %ymm12
    vmovdqu 160(LUT), %ymm13
    vmovdqu 192(LUT), %ymm14
    vmovdqu 224(LUT), %ymm4
    vpxor %xmm15, %xmm15, %xmm15"

  private DECODE_VALUES_256 = "
    vpsrld $$3, IN, %ymm5
    vpshufb IN, %ymm8, %ymm6
    vpavgb %ymm5, %ymm6, %ymm6
    vpshufb IN, %ymm9, %ymm7
    vpavgb %ymm5, %ymm7, %ymm7
    vpshufb %ymm6, %ymm10, %ymm6
    vpshufb %ymm7, %ymm11, %ymm7
    vpaddsb IN, %ymm7, %ymm7
    vpor %ymm7, %ymm15, %ymm15
    vpaddsb %ymm6, IN, IN"

  private DECODE_JOIN_256 = "
    vpmaddubsw %ymm12, IN, IN
    vpmaddwd %ymm13, IN, IN
    vpshufb %ymm14, IN, IN"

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
