# The Base64 kernels of the last run, to time against.
# What the x86-64 Base64 kernels share: tables and the steps for one vector. The kernels are in SSE2/ (SSSE3), AVX2/ and
# AVX-512/.
#
# - A kernel takes the whole input. It has no scalar tail and reads and writes nothing outside the buffers: the last block
#   ends where the input ends and overlaps the one before it.
# - Up to 11 bytes (encoding) or 15 characters (decoding) are put together in two registers from loads that overlap.
# - The clobber lists name every vector register an `asm` uses, so Win64's xmm6 to xmm15 are saved. The AVX2 kernels end
#   with `vzeroupper`, and the AVX-512 ones use registers from 16 up, which need none.
module SIMD::X86::Run2Base64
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

# x86-64 Base64 kernels in SSE2/ (tiers 1–2, SSE2 and SSE41).
# Split from src/SIMD/backends/x86/Base64.cr by tools/x86-backend-layout.cr.
# See "Backend Directory Layout" in docs/ARCHITECTURE.md.
module SIMD::X86::Run2Base64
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
           movq %xmm0, $0
           pmovmskb %xmm15, $1").split("\n").map(&.strip).join("\n")}}
              : "=&r"(rest), "=&r"(bad)
              : "r"(dst), "r"(src), "r"(src + n), "r"(dst + size + lack), "r"(tables), "r"(lack &* 32)
              : "xmm0", "xmm1", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15", "cc", "memory" : "volatile")
    {% end %}
    decode_end?(dst + size, lack, rest, bad)
  end

  # The characters, followed by as many "A" as 16 need, in one vector.
  @[NoInline]
  @[TargetFeature("+ssse3")]
  private def self.decode_under_16?(dst : Pointer(UInt8), src : Pointer(UInt8), n : UInt64, size : UInt64, tables : Pointer(UInt8)) : Bool
    upper = 0_u64
    if n > 8
      lower = word(src, UInt64)
      upper = word(src + n - 8, UInt64).unsafe_shr((16_u64 &- n) &* 8)
    elsif n >= 4
      lower = word(src, UInt32).to_u64! | word(src + n - 4, UInt32).to_u64!.unsafe_shl((n &- 4) &* 8)
    else
      lower = src[0].to_u64! | src[1].to_u64!.unsafe_shl(8) | src[n &- 1].to_u64!.unsafe_shl((n &- 1) &* 8)
    end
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
           movq %xmm0, $1
           pmovmskb %xmm15, $2").split("\n").map(&.strip).join("\n")}}
              : "=&r"(first), "=&r"(rest), "=&r"(bad)
              : "r"(lower), "r"(upper), "r"(tables), "r"(tables - n)
              : "xmm0", "xmm1", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15", "cc", "memory" : "volatile")
    {% end %}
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
           movq %xmm0, $3
           pmovmskb %xmm15, $4").split("\n").map(&.strip).join("\n")}}
              : "=&r"(at), "=&r"(left), "=&r"(to), "=&r"(rest), "=&r"(bad)
              : "r"(dst), "r"(src + n + lack), "r"(dst + size + lack), "r"(tables), "r"(src), "r"(src + n - 16), "r"(lack &* 32), "0"(src), "1"(n), "2"(dst)
              : "xmm0", "xmm1", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15", "cc", "memory" : "volatile")
    {% end %}
    decode_end?(dst + size, lack, rest, bad)
  end
end

# x86-64 Base64 kernels in AVX2/.
# Split from src/SIMD/backends/x86/Base64.cr by tools/x86-backend-layout.cr.
# See "Backend Directory Layout" in docs/ARCHITECTURE.md.
module SIMD::X86::Run2Base64
  # Encodes all `n` bytes, at least 1, into `size` characters, which are fewer without padding. 96 bytes at a time while
  # more are left, and then the last 48 at least. Blocks overlap at the end. Up to 24 bytes the SSSE3 kernel is as fast.
  @[NoInline]
  @[TargetFeature("+avx2")]
  def self.encode_avx2(dst : Pointer(UInt8), src : Pointer(UInt8), n : UInt64, size : UInt64, urlsafe : Bool) : Nil
    return encode_ssse3(dst, src, n, size, urlsafe) if n <= 24
    tables = urlsafe ? URL_ENCODE.to_unsafe : STD_ENCODE.to_unsafe
    full = (n &+ 2).unsafe_div(3_u64) &* 4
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
           vinserti128 $$1, -16($4), %ymm0, %ymm0" + ENCODE_256.gsub(/IN/, "%ymm0").gsub(/IDX/, "336($8, %rax)") + "
           vextracti128 $$1, %ymm0, %xmm1
           vpxor 448($8, $7), %xmm1, %xmm1
           vmovdqu %xmm0, -32($3, $6)
           vmovq %xmm1, -16($3, $6)
           movq $5, %rax
           subq $6, %rax
           vpshufb 488($8, %rax), %xmm1, %xmm1
           vmovq %xmm1, -8($3, $5)
           vzeroupper").split("\n").map(&.strip).join("\n")}}
              : "=&r"(at), "=&r"(rest), "=&r"(to)
              : "r"(dst), "r"(src + n), "r"(size), "r"(full), "r"(lack), "r"(tables), "r"(src), "0"(src), "1"(n), "2"(dst)
              : "rax", "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    {% end %}
    SIMD::X86.finish_win64_avx
  end

  # Decodes all `n` characters like the SSSE3 kernel, which also takes up to 32. 128 at a time while more are left, and then
  # the last 64 at least. Blocks overlap at the end.
  @[NoInline]
  @[TargetFeature("+avx2")]
  def self.decode_avx2(dst : Pointer(UInt8), src : Pointer(UInt8), n : UInt64, size : UInt64, urlsafe : Bool) : Bool
    return decode_ssse3(dst, src, n, size, urlsafe) if n <= 32
    tables = urlsafe ? URL_DECODE.to_unsafe : STD_DECODE.to_unsafe
    lack = (0_u64 &- n) & 3
    at = 0_u64
    left = 0_u64
    to = 0_u64
    rest = 0_u64
    bad = 0_u32
    {% begin %}
      {% values = DECODE_VALUES_256.gsub(/IN/, "%ymm0") %}
      {% join = DECODE_JOIN_256.gsub(/IN/, "%ymm0") %}
      {% block = values + join + "\nvpermd %ymm0, %ymm4, %ymm0" %}
      asm({{(DECODE_SETUP_256.gsub(/LUT/, "$8") + "
           cmpq $$64, $1
           jbe 3f
           cmpq $$128, $1
           jbe 2f
           1:
           vmovdqu ($0), %ymm0" + block + "
           vmovdqu %ymm0, ($2)
           vmovdqu 32($0), %ymm0" + block + "
           vmovdqu %ymm0, 24($2)
           vmovdqu 64($0), %ymm0" + block + "
           vmovdqu %ymm0, 48($2)
           vmovdqu 96($0), %ymm0" + block + "
           vextracti128 $$1, %ymm0, %xmm1
           vmovdqu %xmm0, 72($2)
           vmovq %xmm1, 88($2)
           subq $$-128, $0
           addq $$96, $2
           addq $$-128, $1
           cmpq $$128, $1
           ja 1b
           cmpq $$64, $1
           jbe 3f
           2:
           vmovdqu ($0), %ymm0" + block + "
           vmovdqu %ymm0, ($2)
           vmovdqu 32($0), %ymm0" + block + "
           vextracti128 $$1, %ymm0, %xmm1
           vmovdqu %xmm0, 24($2)
           vmovq %xmm1, 40($2)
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
           vmovq %xmm1, 16($2)
           vmovdqu -32($6), %xmm0
           vinserti128 $$1, ($10), %ymm0, %ymm0" + values + "
           vpshufb 256($8, $11), %ymm0, %ymm0" + join + "
           vextracti128 $$1, %ymm0, %xmm1
           vmovdqu %xmm0, -24($7)
           vmovq %xmm1, -12($7)
           vpsrldq $$4, %xmm1, %xmm1
           vmovq %xmm1, $3
           vpmovmskb %ymm15, $4
           vzeroupper").split("\n").map(&.strip).join("\n")}}
              : "=&r"(at), "=&r"(left), "=&r"(to), "=&r"(rest), "=&r"(bad)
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
module SIMD::X86::Run2Base64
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

module SIMD::Run2Base64
  class Error < ArgumentError; end

  private STD_ENCODE_TABLE = StaticArray[
    'A'.ord.to_u8, 'B'.ord.to_u8, 'C'.ord.to_u8, 'D'.ord.to_u8, 'E'.ord.to_u8, 'F'.ord.to_u8, 'G'.ord.to_u8, 'H'.ord.to_u8,
    'I'.ord.to_u8, 'J'.ord.to_u8, 'K'.ord.to_u8, 'L'.ord.to_u8, 'M'.ord.to_u8, 'N'.ord.to_u8, 'O'.ord.to_u8, 'P'.ord.to_u8,
    'Q'.ord.to_u8, 'R'.ord.to_u8, 'S'.ord.to_u8, 'T'.ord.to_u8, 'U'.ord.to_u8, 'V'.ord.to_u8, 'W'.ord.to_u8, 'X'.ord.to_u8,
    'Y'.ord.to_u8, 'Z'.ord.to_u8, 'a'.ord.to_u8, 'b'.ord.to_u8, 'c'.ord.to_u8, 'd'.ord.to_u8, 'e'.ord.to_u8, 'f'.ord.to_u8,
    'g'.ord.to_u8, 'h'.ord.to_u8, 'i'.ord.to_u8, 'j'.ord.to_u8, 'k'.ord.to_u8, 'l'.ord.to_u8, 'm'.ord.to_u8, 'n'.ord.to_u8,
    'o'.ord.to_u8, 'p'.ord.to_u8, 'q'.ord.to_u8, 'r'.ord.to_u8, 's'.ord.to_u8, 't'.ord.to_u8, 'u'.ord.to_u8, 'v'.ord.to_u8,
    'w'.ord.to_u8, 'x'.ord.to_u8, 'y'.ord.to_u8, 'z'.ord.to_u8, '0'.ord.to_u8, '1'.ord.to_u8, '2'.ord.to_u8, '3'.ord.to_u8,
    '4'.ord.to_u8, '5'.ord.to_u8, '6'.ord.to_u8, '7'.ord.to_u8, '8'.ord.to_u8, '9'.ord.to_u8, '+'.ord.to_u8, '/'.ord.to_u8,
  ]

  private URL_ENCODE_TABLE = StaticArray[
    'A'.ord.to_u8, 'B'.ord.to_u8, 'C'.ord.to_u8, 'D'.ord.to_u8, 'E'.ord.to_u8, 'F'.ord.to_u8, 'G'.ord.to_u8, 'H'.ord.to_u8,
    'I'.ord.to_u8, 'J'.ord.to_u8, 'K'.ord.to_u8, 'L'.ord.to_u8, 'M'.ord.to_u8, 'N'.ord.to_u8, 'O'.ord.to_u8, 'P'.ord.to_u8,
    'Q'.ord.to_u8, 'R'.ord.to_u8, 'S'.ord.to_u8, 'T'.ord.to_u8, 'U'.ord.to_u8, 'V'.ord.to_u8, 'W'.ord.to_u8, 'X'.ord.to_u8,
    'Y'.ord.to_u8, 'Z'.ord.to_u8, 'a'.ord.to_u8, 'b'.ord.to_u8, 'c'.ord.to_u8, 'd'.ord.to_u8, 'e'.ord.to_u8, 'f'.ord.to_u8,
    'g'.ord.to_u8, 'h'.ord.to_u8, 'i'.ord.to_u8, 'j'.ord.to_u8, 'k'.ord.to_u8, 'l'.ord.to_u8, 'm'.ord.to_u8, 'n'.ord.to_u8,
    'o'.ord.to_u8, 'p'.ord.to_u8, 'q'.ord.to_u8, 'r'.ord.to_u8, 's'.ord.to_u8, 't'.ord.to_u8, 'u'.ord.to_u8, 'v'.ord.to_u8,
    'w'.ord.to_u8, 'x'.ord.to_u8, 'y'.ord.to_u8, 'z'.ord.to_u8, '0'.ord.to_u8, '1'.ord.to_u8, '2'.ord.to_u8, '3'.ord.to_u8,
    '4'.ord.to_u8, '5'.ord.to_u8, '6'.ord.to_u8, '7'.ord.to_u8, '8'.ord.to_u8, '9'.ord.to_u8, '-'.ord.to_u8, '_'.ord.to_u8,
  ]

  private macro build_scalar_dec_table(urlsafe)
    StaticArray[
      {% for c in 0...256 %}
        {% if c >= 65 && c <= 90 %}
          {{c - 65}}_u8,
        {% elsif c >= 97 && c <= 122 %}
          {{c - 97 + 26}}_u8,
        {% elsif c >= 48 && c <= 57 %}
          {{c - 48 + 52}}_u8,
        {% elsif !urlsafe && c == 43 %}
          62_u8,
        {% elsif !urlsafe && c == 47 %}
          63_u8,
        {% elsif urlsafe && c == 45 %}
          62_u8,
        {% elsif urlsafe && c == 95 %}
          63_u8,
        {% else %}
          0x80_u8,
        {% end %}
      {% end %}
    ]
  end

  private STD_DECODE_TABLE = build_scalar_dec_table(false)
  private URL_DECODE_TABLE = build_scalar_dec_table(true)

  # Exact encoded byte length:
  # - Rejects src_len < 0 with ArgumentError.
  # - Computes in Int64 and raises OverflowError if result > Int32::MAX.
  def self.encoded_size(src_len : Int32, *, padding : Bool = true) : Int32
    raise ArgumentError.new("source length must be non-negative (got #{src_len})") if src_len < 0
    len64 = src_len.to_i64
    res = if padding
            ((len64 + 2_i64) // 3_i64) * 4_i64
          else
            rem = src_len % 3
            tail = rem == 0 ? 0_i64 : (rem == 1 ? 2_i64 : 3_i64)
            (len64 // 3_i64) * 4_i64 + tail
          end
    raise OverflowError.new("encoded size overflows Int32") if res > Int32::MAX.to_i64
    res.to_i32
  end

  # Upper bound on decoded bytes, allowing three bytes per group of up to
  # four input bytes. At `Int32::MAX` the bound is `1_610_612_736` bytes.
  # Raises `ArgumentError` for a negative `src_len`.
  def self.max_decoded_size(src_len : Int32) : Int32
    raise ArgumentError.new("source length must be non-negative (got #{src_len})") if src_len < 0
    res = ((src_len.to_i64 + 3_i64) // 4_i64) * 3_i64
    raise OverflowError.new("decoded size overflows Int32") if res > Int32::MAX.to_i64
    res.to_i32
  end

  def self.encode(dst : Bytes, src : Bytes, *, padding : Bool = true, backend : Backend = Backend::Auto) : Int32
    encode_impl(dst, src, urlsafe: false, padding: padding, backend: backend)
  end

  def self.encode_urlsafe(dst : Bytes, src : Bytes, *, padding : Bool = true, backend : Backend = Backend::Auto) : Int32
    encode_impl(dst, src, urlsafe: true, padding: padding, backend: backend)
  end

  # Strict RFC 4648 decode. Checks the buffers and rejects `src.size % 4 == 1`
  # before any write. Invalid input raises `SIMD::Base64::Error`.
  # Invalid characters (including whitespace and misplaced `=`) or nonzero
  # trailing pad bits can be detected after writes, leaving `dst` unspecified.
  def self.decode(dst : Bytes, src : Bytes, *, backend : Backend = Backend::Auto) : Int32
    decode_impl(dst, src, urlsafe: false, backend: backend)
  end

  # Strict RFC 4648 URL-safe (`-`/`_`) decode. Shares `decode`'s error contract,
  # including unspecified `dst` contents on late validation errors.
  def self.decode_urlsafe(dst : Bytes, src : Bytes, *, backend : Backend = Backend::Auto) : Int32
    decode_impl(dst, src, urlsafe: true, backend: backend)
  end

  # Allocating convenience wrappers:
  def self.encode_to_string(src : Bytes, *, urlsafe : Bool = false, padding : Bool = true, backend : Backend = Backend::Auto) : String
    CPU.validate!(backend)
    raise ArgumentError.new("slice length must be non-negative") if src.size < 0
    out_len = encoded_size(src.size, padding: padding)
    return "" if out_len == 0
    String.new(out_len) do |buf|
      slice = Bytes.new(buf, out_len)
      written = encode_impl(slice, src, urlsafe: urlsafe, padding: padding, backend: backend)
      {written, written}
    end
  end

  def self.decode_to_bytes(src : Bytes | String, *, urlsafe : Bool = false, backend : Backend = Backend::Auto) : Bytes
    bytes = src.is_a?(String) ? src.to_slice : src
    CPU.validate!(backend)
    raise ArgumentError.new("slice length must be non-negative") if bytes.size < 0
    return Bytes.empty if bytes.empty?
    _, out_len = decode_layout(bytes)
    dst = Bytes.new(out_len)
    written = decode_impl(dst, bytes, urlsafe: urlsafe, backend: backend)
    dst[0, written]
  end

  private def self.encode_impl(dst : Bytes, src : Bytes, *, urlsafe : Bool, padding : Bool, backend : Backend) : Int32
    CPU.validate!(backend)
    SIMD::Validation.validate_writable!(dst)
    raise ArgumentError.new("destination must not overlap source") if SIMD::Validation.regions_overlap?(dst, src)
    req = encoded_size(src.size, padding: padding)
    raise ArgumentError.new("destination buffer too small (need #{req}, got #{dst.size})") if dst.size < req
    return 0 if src.empty?

    dst_ptr = dst.to_unsafe
    src_ptr = src.to_unsafe
    src_len = src.size
    done = CPU.trace? ? encode_traced(dst_ptr, src_ptr, src_len, req, urlsafe, backend) : encode_by_tier(dst_ptr, src_ptr, src_len, req, urlsafe, backend) { }
    encode_scalar(dst_ptr, src_ptr, src_len, urlsafe: urlsafe, padding: padding) unless done
    req
  end

  # `encode_by_tier` while a dispatch sink is installed: reports the kernel
  # and the source bytes it consumed (docs/PLAN.md D8). Out of line, so the
  # untraced path stays as it was.
  @[NoInline]
  private def self.encode_traced(dst : Pointer(UInt8), src : Pointer(UInt8), src_len : Int32, size : Int32, urlsafe : Bool, backend : Backend) : Bool
    ran = "scalar"
    done = encode_by_tier(dst, src, src_len, size, urlsafe, backend) { |kernel| ran = kernel }
    CPU.trace_dispatch(urlsafe ? "Base64.encode_urlsafe" : "Base64.encode", src_len, backend, ran, done ? src_len : 0)
    done
  end

  # Yields the vector kernel's suffix before running it. A vector kernel encodes
  # all of the input. Returns false without yielding when only Scalar can run.
  private def self.encode_by_tier(dst : Pointer(UInt8), src : Pointer(UInt8), src_len : Int32, size : Int32, urlsafe : Bool, backend : Backend, &) : Bool
    t = CPU.tier(backend)
    {% if flag?(:x86_64) %}
      if t >= 4 && CPU.avx512_vbmi?
        yield "avx512vbmi"
        X86::Run2Base64.encode_avx512vbmi(dst, src, src_len.to_u64!, size.to_u64!, urlsafe)
      elsif t >= 3 && CPU.supported?(Backend::AVX2)
        yield "avx2"
        X86::Run2Base64.encode_avx2(dst, src, src_len.to_u64!, size.to_u64!, urlsafe)
      elsif t >= 2 && CPU.ssse3?
        yield "ssse3"
        X86::Run2Base64.encode_ssse3(dst, src, src_len.to_u64!, size.to_u64!, urlsafe)
      else
        return false
      end
      true
    {% elsif flag?(:aarch64) %}
      return false unless t >= 1 && CPU.supported?(Backend::NEON)
      yield "neon"
      ARM::NEON::Base64.encode(dst, src, src_len.to_u64!, size.to_u64!, urlsafe)
      true
    {% else %}
      false
    {% end %}
  end

  private def self.encode_scalar(dst : Pointer(UInt8), src : Pointer(UInt8), src_len : Int32, *, urlsafe : Bool, padding : Bool) : Nil
    tbl = urlsafe ? URL_ENCODE_TABLE.to_unsafe : STD_ENCODE_TABLE.to_unsafe
    s = 0
    d = 0
    while s + 3 <= src_len
      b0 = src[s].to_u32
      b1 = src[s + 1].to_u32
      b2 = src[s + 2].to_u32
      dst[d] = tbl[b0 >> 2]
      dst[d + 1] = tbl[((b0 & 0x03_u32) << 4) | (b1 >> 4)]
      dst[d + 2] = tbl[((b1 & 0x0F_u32) << 2) | (b2 >> 6)]
      dst[d + 3] = tbl[b2 & 0x3F_u32]
      s += 3
      d += 4
    end

    rem = src_len - s
    if rem == 1
      b0 = src[s].to_u32
      dst[d] = tbl[b0 >> 2]
      dst[d + 1] = tbl[(b0 & 0x03_u32) << 4]
      d += 2
      if padding
        dst[d] = '='.ord.to_u8
        dst[d + 1] = '='.ord.to_u8
      end
    elsif rem == 2
      b0 = src[s].to_u32
      b1 = src[s + 1].to_u32
      dst[d] = tbl[b0 >> 2]
      dst[d + 1] = tbl[((b0 & 0x03_u32) << 4) | (b1 >> 4)]
      dst[d + 2] = tbl[(b1 & 0x0F_u32) << 2]
      d += 3
      dst[d] = '='.ord.to_u8 if padding
    end
  end

  # Pre-parses input length and trailing '=' padding to compute:
  # {full_body_len, tail_chars, exact_out_len}.
  # How many characters there are without the padding, and how many bytes they make.
  private def self.decode_layout(src : Bytes) : Tuple(Int32, Int32)
    n = src.size
    raise ArgumentError.new("slice length must be non-negative") if n < 0
    raise Error.new("invalid base64 length: #{n} (mod 4 == 1)") if n & 3 == 1
    padding = 0
    if n & 3 == 0
      last = src.to_unsafe + n
      one = last[-1] == '='.ord.to_u8 ? 1 : 0
      padding = one &+ (last[-2] == '='.ord.to_u8 ? one : 0)
    end
    n &-= padding
    {n, n &- (n &+ 3).unsafe_shr(2)}
  end

  private def self.decode_impl(dst : Bytes, src : Bytes, *, urlsafe : Bool, backend : Backend) : Int32
    CPU.validate!(backend)
    SIMD::Validation.validate_writable!(dst)
    raise ArgumentError.new("destination must not overlap source") if SIMD::Validation.regions_overlap?(dst, src)
    return 0 if src.empty?

    n, size = decode_layout(src)
    raise ArgumentError.new("destination buffer too small (need #{size}, got #{dst.size})") if dst.size < size

    ok = CPU.trace? ? decode_traced(dst.to_unsafe, src.to_unsafe, src.size, n, size, urlsafe, backend) : decode_by_tier(dst.to_unsafe, src.to_unsafe, n, size, urlsafe, backend) { }
    decode_scalar(dst.to_unsafe, src.to_unsafe, n, urlsafe) unless ok
    size
  end

  # `decode_by_tier` while a dispatch sink is installed: reports the kernel
  # and the source bytes it consumed (docs/PLAN.md D8), before an invalid
  # character raises. Out of line, so the untraced path stays as it was.
  @[NoInline]
  private def self.decode_traced(dst : Pointer(UInt8), src : Pointer(UInt8), src_len : Int32, n : Int32, size : Int32, urlsafe : Bool, backend : Backend) : Bool
    ran = "scalar"
    ok = decode_by_tier(dst, src, n, size, urlsafe, backend) { |kernel| ran = kernel }
    CPU.trace_dispatch(urlsafe ? "Base64.decode_urlsafe" : "Base64.decode", src_len, backend, ran, ok ? src_len : 0)
    ok
  end

  # Yields the vector kernel's suffix. True when a kernel decoded everything. After false the scalar code decodes
  # everything, and raises the error if the kernel found one.
  private def self.decode_by_tier(dst : Pointer(UInt8), src : Pointer(UInt8), n : Int32, size : Int32, urlsafe : Bool, backend : Backend, &) : Bool
    t = CPU.tier(backend)
    {% if flag?(:x86_64) %}
      if t >= 4 && CPU.avx512_vbmi?
        yield "avx512vbmi"
        return X86::Run2Base64.decode_avx512vbmi(dst, src, n.to_u64!, size.to_u64!, urlsafe)
      elsif t >= 3 && CPU.supported?(Backend::AVX2)
        yield "avx2"
        return X86::Run2Base64.decode_avx2(dst, src, n.to_u64!, size.to_u64!, urlsafe)
      elsif t >= 2 && CPU.ssse3?
        yield "ssse3"
        return X86::Run2Base64.decode_ssse3(dst, src, n.to_u64!, size.to_u64!, urlsafe)
      end
    {% elsif flag?(:aarch64) %}
      if t >= 1 && CPU.supported?(Backend::NEON)
        yield "neon"
        return ARM::NEON::Base64.decode(dst, src, n.to_u64!, size.to_u64!, urlsafe)
      end
    {% end %}
    false
  end

  @[NoInline]
  private def self.decode_scalar(dst : Pointer(UInt8), src : Pointer(UInt8), n : Int32, urlsafe : Bool) : Nil
    tail_chars = n & 3
    full_body_len = n &- tail_chars
    tbl = urlsafe ? URL_DECODE_TABLE.to_unsafe : STD_DECODE_TABLE.to_unsafe
    s = 0
    d = 0
    while s < full_body_len
      v0 = tbl[src[s]]
      v1 = tbl[src[s + 1]]
      v2 = tbl[src[s + 2]]
      v3 = tbl[src[s + 3]]
      if ((v0 | v1 | v2 | v3) & 0x80_u8) != 0_u8
        raise Error.new("invalid base64 character")
      end
      dst[d] = ((v0 << 2) | (v1 >> 4)).to_u8
      dst[d + 1] = (((v1 & 0x0F_u8) << 4) | (v2 >> 2)).to_u8
      dst[d + 2] = (((v2 & 0x03_u8) << 6) | v3).to_u8
      s += 4
      d += 3
    end

    if tail_chars == 2
      v0 = tbl[src[s]]
      v1 = tbl[src[s + 1]]
      if ((v0 | v1) & 0x80_u8) != 0_u8
        raise Error.new("invalid base64 character")
      end
      if (v1 & 0x0F_u8) != 0_u8
        raise Error.new("non-canonical trailing base64 padding bits")
      end
      dst[d] = ((v0 << 2) | (v1 >> 4)).to_u8
      d += 1
    elsif tail_chars == 3
      v0 = tbl[src[s]]
      v1 = tbl[src[s + 1]]
      v2 = tbl[src[s + 2]]
      if ((v0 | v1 | v2) & 0x80_u8) != 0_u8
        raise Error.new("invalid base64 character")
      end
      if (v2 & 0x03_u8) != 0_u8
        raise Error.new("non-canonical trailing base64 padding bits")
      end
      dst[d] = ((v0 << 2) | (v1 >> 4)).to_u8
      dst[d + 1] = (((v1 & 0x0F_u8) << 4) | (v2 >> 2)).to_u8
      d += 2
    end
  end
end
