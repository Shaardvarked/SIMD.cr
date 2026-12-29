# AArch64 NEON Base64 encode and decode kernels.
#
# - Decode looks bytes up in two 4-register `tbl` tables in `v16..v23`: 0x00..0x3F
#   directly, 0x40..0x7F after `sub #0x40`, with an OR of the raw bytes checked at bit 7.
#   It does not use one 4-register `tbl` over 0x20..0x7F.
# - Post-increment `ld3`/`st4`/`ld4`/`st3` pass the pointer as `"=r"(ptr)` with a
#   matching `"0"(ptr)` input; `"+r"` segfaulted under Crystal 1.22.3.
# - Only caller-saved `v0..v7` and `v16..v28` are used, never `v8..v15`.
module SIMD::ARM::NEON::Base64
  private STD_ALPHABET = StaticArray[
    'A'.ord.to_u8, 'B'.ord.to_u8, 'C'.ord.to_u8, 'D'.ord.to_u8, 'E'.ord.to_u8, 'F'.ord.to_u8, 'G'.ord.to_u8, 'H'.ord.to_u8,
    'I'.ord.to_u8, 'J'.ord.to_u8, 'K'.ord.to_u8, 'L'.ord.to_u8, 'M'.ord.to_u8, 'N'.ord.to_u8, 'O'.ord.to_u8, 'P'.ord.to_u8,
    'Q'.ord.to_u8, 'R'.ord.to_u8, 'S'.ord.to_u8, 'T'.ord.to_u8, 'U'.ord.to_u8, 'V'.ord.to_u8, 'W'.ord.to_u8, 'X'.ord.to_u8,
    'Y'.ord.to_u8, 'Z'.ord.to_u8, 'a'.ord.to_u8, 'b'.ord.to_u8, 'c'.ord.to_u8, 'd'.ord.to_u8, 'e'.ord.to_u8, 'f'.ord.to_u8,
    'g'.ord.to_u8, 'h'.ord.to_u8, 'i'.ord.to_u8, 'j'.ord.to_u8, 'k'.ord.to_u8, 'l'.ord.to_u8, 'm'.ord.to_u8, 'n'.ord.to_u8,
    'o'.ord.to_u8, 'p'.ord.to_u8, 'q'.ord.to_u8, 'r'.ord.to_u8, 's'.ord.to_u8, 't'.ord.to_u8, 'u'.ord.to_u8, 'v'.ord.to_u8,
    'w'.ord.to_u8, 'x'.ord.to_u8, 'y'.ord.to_u8, 'z'.ord.to_u8, '0'.ord.to_u8, '1'.ord.to_u8, '2'.ord.to_u8, '3'.ord.to_u8,
    '4'.ord.to_u8, '5'.ord.to_u8, '6'.ord.to_u8, '7'.ord.to_u8, '8'.ord.to_u8, '9'.ord.to_u8, '+'.ord.to_u8, '/'.ord.to_u8,
  ]

  private URL_ALPHABET = StaticArray[
    'A'.ord.to_u8, 'B'.ord.to_u8, 'C'.ord.to_u8, 'D'.ord.to_u8, 'E'.ord.to_u8, 'F'.ord.to_u8, 'G'.ord.to_u8, 'H'.ord.to_u8,
    'I'.ord.to_u8, 'J'.ord.to_u8, 'K'.ord.to_u8, 'L'.ord.to_u8, 'M'.ord.to_u8, 'N'.ord.to_u8, 'O'.ord.to_u8, 'P'.ord.to_u8,
    'Q'.ord.to_u8, 'R'.ord.to_u8, 'S'.ord.to_u8, 'T'.ord.to_u8, 'U'.ord.to_u8, 'V'.ord.to_u8, 'W'.ord.to_u8, 'X'.ord.to_u8,
    'Y'.ord.to_u8, 'Z'.ord.to_u8, 'a'.ord.to_u8, 'b'.ord.to_u8, 'c'.ord.to_u8, 'd'.ord.to_u8, 'e'.ord.to_u8, 'f'.ord.to_u8,
    'g'.ord.to_u8, 'h'.ord.to_u8, 'i'.ord.to_u8, 'j'.ord.to_u8, 'k'.ord.to_u8, 'l'.ord.to_u8, 'm'.ord.to_u8, 'n'.ord.to_u8,
    'o'.ord.to_u8, 'p'.ord.to_u8, 'q'.ord.to_u8, 'r'.ord.to_u8, 's'.ord.to_u8, 't'.ord.to_u8, 'u'.ord.to_u8, 'v'.ord.to_u8,
    'w'.ord.to_u8, 'x'.ord.to_u8, 'y'.ord.to_u8, 'z'.ord.to_u8, '0'.ord.to_u8, '1'.ord.to_u8, '2'.ord.to_u8, '3'.ord.to_u8,
    '4'.ord.to_u8, '5'.ord.to_u8, '6'.ord.to_u8, '7'.ord.to_u8, '8'.ord.to_u8, '9'.ord.to_u8, '-'.ord.to_u8, '_'.ord.to_u8,
  ]

  private macro build_dec_lut_lo(urlsafe)
    StaticArray[
      {% for c in 0...64 %}
        {% if c >= 48 && c <= 57 %}
          {{c - 48 + 52}}_u8,
        {% elsif !urlsafe && c == 43 %}
          62_u8,
        {% elsif !urlsafe && c == 47 %}
          63_u8,
        {% elsif urlsafe && c == 45 %}
          62_u8,
        {% else %}
          0x80_u8,
        {% end %}
      {% end %}
    ]
  end

  private macro build_dec_lut_hi(urlsafe)
    StaticArray[
      {% for i in 0...64 %}
        {% c = i + 64 %}
        {% if c >= 65 && c <= 90 %}
          {{c - 65}}_u8,
        {% elsif c >= 97 && c <= 122 %}
          {{c - 97 + 26}}_u8,
        {% elsif urlsafe && c == 95 %}
          63_u8,
        {% else %}
          0x80_u8,
        {% end %}
      {% end %}
    ]
  end

  private DEC_LUT_STD_LO = build_dec_lut_lo(false)
  private DEC_LUT_STD_HI = build_dec_lut_hi(false)
  private DEC_LUT_URL_LO = build_dec_lut_lo(true)
  private DEC_LUT_URL_HI = build_dec_lut_hi(true)

  # Encodes `blocks * 48` input bytes into `blocks * 64` output bytes with
  # exact-length `ld3`, a 4-register `tbl` and `st4`; it reads and writes
  # nothing past those bytes.
  # One table for each alphabet, with everything that the encoder loads.
  private macro encode_tables(last)
    StaticArray[
      # Offset 0: the alphabet
      {% for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789".chars + last %} {{c}}.ord.to_u8, {% end %}
      # Offset 64: `tbl` indexes that spread 12 bytes over 4 words, as 1, 0, 2, 1. Then the same 1, 2 and 4 bytes on.
      {% for on in [0, 1, 2, 4] %}
        {% for i in [0, 3, 6, 9] %} {{i + on + 1}}_u8, {{i + on}}_u8, {{i + on + 2}}_u8, {{i + on + 1}}_u8, {% end %}
      {% end %}
      # Offset 128: how far to shift each half word for the characters 0 and 2. Offset 144: for 1 and 3
      {% for _ in 0...4 %} 0xf6_u8, 0xff_u8, 0xfa_u8, 0xff_u8, {% end %}
      {% for _ in 0...4 %} 0x04_u8, 0x00_u8, 0x08_u8, 0x00_u8, {% end %}
      # Offset 160: 16 zeros, then what turns "A" into "="
      {% for _ in 0...16 %} 0_u8, {% end %} {% for _ in 0...16 %} 0x7c_u8, {% end %}
      # Offset 192: `tbl` indexes that move the end of a vector to its start
      {% for i in 0...32 %} {{i}}_u8, {% end %}
    ]
  end

  private STD_ENCODE = encode_tables(['+', '/'])
  private URL_ENCODE = encode_tables(['-', '_'])

  private ENCODE_SETUP = "
    ldp q16, q17, [LUT]
    ldp q18, q19, [LUT, #32]
    ldr q21, [LUT, #64]
    ldp q22, q23, [LUT, #128]
    movi v20.16b, #0x3f
    movi v24.8h, #0xff"

  # Turns 12 bytes of vIN into 16 characters. IDX has the `tbl` indexes for them.
  private ENCODE = "
    tbl vIN.16b, {vIN.16b}, IDX.16b
    ushl v5.8h, vIN.8h, v22.8h
    ushl vIN.8h, vIN.8h, v23.8h
    bit vIN.16b, v5.16b, v24.16b
    and vIN.16b, vIN.16b, v20.16b
    tbl vIN.16b, {v16.16b, v17.16b, v18.16b, v19.16b}, vIN.16b"

  # The last 4 groups of 3 bytes. PAD is how many bytes the last group lacks, FULL the number of characters with padding
  # and SIZE the number to write. Without padding fewer than 16 are left, which two stores write.
  {% begin %}
    private ENCODE_END = {{"
    add x9, LUT, PAD, lsl #4
    ldr q25, [x9, #64]
    add x9, LUT, PAD
    ldur q26, [x9, #160]
    ldur d3, [END, #-12]
    sub x9, END, #4
    ld1 {v3.s}[2], [x9]" + ENCODE.gsub(/IN/, "3").gsub(/IDX/, "v25") + "
    eor v3.16b, v3.16b, v26.16b
    sub x9, SIZE, FULL
    add x9, x9, LUT
    ldur q25, [x9, #200]
    add x9, DST, FULL
    stur d3, [x9, #-16]
    tbl v3.16b, {v3.16b}, v25.16b
    add x9, DST, SIZE
    stur d3, [x9, #-8]"}}
  {% end %}

  # Encodes all `n` bytes, at least 1, into `size` characters, which are fewer without padding.
  @[NoInline]
  def self.encode(dst : Pointer(UInt8), src : Pointer(UInt8), n : UInt64, size : UInt64, urlsafe : Bool) : Nil
    tables = urlsafe ? URL_ENCODE.to_unsafe : STD_ENCODE.to_unsafe
    return encode_under_12(dst, src, n, size, tables) if n < 12
    full = (n &+ 2).unsafe_div(3_u64) &* 4
    pad = full.unsafe_shr(2) &* 3 &- n
    if n <= 24
      {% begin %}
        asm({{(ENCODE_SETUP.gsub(/LUT/, "$6") + "
             ldr d0, [$1]
             add x9, $1, #8
             ld1 {v0.s}[2], [x9]" + ENCODE.gsub(/IN/, "0").gsub(/IDX/, "v21") + "
             str q0, [$0]" + ENCODE_END.gsub(/LUT/, "$6").gsub(/PAD/, "$5").gsub(/END/, "$2").gsub(/FULL/, "$4").gsub(/SIZE/, "$3").gsub(/DST/, "$0")).split("\n").map(&.strip).join("\n")}}
                :: "r"(dst), "r"(src), "r"(src + n), "r"(size), "r"(full), "r"(pad), "r"(tables)
                : "x9", "v0", "v3", "v5", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "memory" : "volatile")
      {% end %}
    else
      encode_long(dst, src, n, size, full, pad, tables)
    end
  end

  # The input, followed by zeros, in two registers.
  @[NoInline]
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
           fmov d0, $0
           mov v0.d[1], $1" + ENCODE.gsub(/IN/, "0").gsub(/IDX/, "v21") + "
           ldur q26, [$5, #176]
           eor v0.16b, v0.16b, v26.16b
           add x9, $4, $3
           cmp $3, #8
           b.lo 1f
           str d0, [$2]
           ldur q25, [x9, #184]
           tbl v0.16b, {v0.16b}, v25.16b
           add x9, $2, $3
           stur d0, [x9, #-8]
           b 3f
           1:
           cmp $3, #4
           b.lo 2f
           str s0, [$2]
           ldur q25, [x9, #188]
           tbl v0.16b, {v0.16b}, v25.16b
           add x9, $2, $3
           stur s0, [x9, #-4]
           b 3f
           2:
           str h0, [$2]
           ldur q25, [x9, #190]
           tbl v0.16b, {v0.16b}, v25.16b
           add x9, $2, $3
           stur h0, [x9, #-2]
           3:").split("\n").map(&.strip).join("\n")}}
              :: "r"(lower), "r"(upper), "r"(dst), "r"(size), "r"(tables), "r"(tables - letters)
              : "x9", "v0", "v5", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "cc", "memory" : "volatile")
    {% end %}
  end

  # Reads a word at any address.
  private macro word(address, type)
    begin
      %word = uninitialized {{type}}
      asm("ldr ${0{% if type.resolve == UInt32 %}:w{% end %}}, [$1]" : "=r"(%word) : "r"({{address}}) : "memory" : "volatile")
      %word
    end
  end

  # 48 bytes at a time while more are left. Then the last 48, or the first 24 and the last 24 when there are fewer, which
  # overlap. `n` is at least 25.
  @[NoInline]
  private def self.encode_long(dst : Pointer(UInt8), src : Pointer(UInt8), n : UInt64, size : UInt64, full : UInt64, pad : UInt64, tables : Pointer(UInt8)) : Nil
    at = 0_u64
    rest = 0_u64
    to = 0_u64
    {% begin %}
      asm({{(ENCODE_SETUP.gsub(/LUT/, "$8") + "
           ldr q27, [$8, #112]
           cmp $1, #48
           b.ls 1f
           2:
           ld3 {v0.16b, v1.16b, v2.16b}, [$0]
           add $0, $0, #48
           sub $1, $1, #48
           ushr v4.16b, v0.16b, #2
           ushr v5.16b, v1.16b, #4
           sli v5.16b, v0.16b, #4
           ushr v6.16b, v2.16b, #6
           sli v6.16b, v1.16b, #2
           and v7.16b, v2.16b, v20.16b
           and v5.16b, v5.16b, v20.16b
           and v6.16b, v6.16b, v20.16b
           tbl v4.16b, {v16.16b, v17.16b, v18.16b, v19.16b}, v4.16b
           tbl v5.16b, {v16.16b, v17.16b, v18.16b, v19.16b}, v5.16b
           tbl v6.16b, {v16.16b, v17.16b, v18.16b, v19.16b}, v6.16b
           tbl v7.16b, {v16.16b, v17.16b, v18.16b, v19.16b}, v7.16b
           st4 {v4.16b, v5.16b, v6.16b, v7.16b}, [$2]
           add $2, $2, #64
           cmp $1, #48
           b.hi 2b
           1:
           add x9, $4, $7
           sub $0, x9, #48
           cmp $0, $9
           csel $0, $0, $9, hi
           add $2, $3, $6
           sub $2, $2, #64
           cmp $2, $3
           csel $2, $2, $3, hi
           ldr q0, [$0]
           ldr q1, [$0, #8]
           ldur q2, [x9, #-24]" + ENCODE.gsub(/IN/, "0").gsub(/IDX/, "v21") + ENCODE.gsub(/IN/, "1").gsub(/IDX/, "v27") + ENCODE.gsub(/IN/, "2").gsub(/IDX/, "v21") + "
           stp q0, q1, [$2]
           add x9, $3, $6
           stur q2, [x9, #-32]" + ENCODE_END.gsub(/LUT/, "$8").gsub(/PAD/, "$7").gsub(/END/, "$4").gsub(/FULL/, "$6").gsub(/SIZE/, "$5").gsub(/DST/, "$3")).split("\n").map(&.strip).join("\n")}}
              : "=&r"(at), "=&r"(rest), "=&r"(to)
              : "r"(dst), "r"(src + n), "r"(size), "r"(full), "r"(pad), "r"(tables), "r"(src), "0"(src), "1"(n), "2"(dst)
              : "x9", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "cc", "memory" : "volatile")
    {% end %}
  end

  # One table for each alphabet, with everything that the decoder loads.
  private macro decode_tables(alphabet)
    {% pack = [2, 1, 0, 6, 5, 4, 10, 9, 8, 14, 13, 12] %}
    StaticArray[
      {% numbers = {} of Nil => Nil %}
      {% for char, i in alphabet.chars %} {% numbers[char.ord] = i %} {% end %}
      # The number of each character plus 64, or 0
      {% for c in 0...128 %} {{numbers[c] ? numbers[c] + 64 : 0}}_u8, {% end %}
      # Offset 128: indexes that put the 3 bytes of each word in order. Offsets 144 and 160: the same for two vectors
      {% for i in pack %} {{i}}_u8, {% end %} 255_u8, 255_u8, 255_u8, 255_u8,
      {% for i in pack %} {{i}}_u8, {% end %} 18_u8, 17_u8, 16_u8, 22_u8,
      21_u8, 20_u8, 26_u8, 25_u8, 24_u8, 30_u8, 29_u8, 28_u8, {% for _ in 0...8 %} 255_u8, {% end %}
      # Offset 176: 16 zeros, then the character for 0
      {% for _ in 0...16 %} 0_u8, {% end %} {% for _ in 0...16 %} 65_u8, {% end %}
      # Offset 208: indexes that move a vector by as many bytes as are added to the address
      {% for i in 0...16 %} {{i}}_u8, {% end %} 255_u8, 255_u8, 255_u8, 255_u8,
    ]
  end

  private STD_DECODE = decode_tables("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/")
  private URL_DECODE = decode_tables("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_")

  private DECODE_SETUP = "
    ldp q16, q17, [LUT]
    ldp q18, q19, [LUT, #32]
    ldp q20, q21, [LUT, #64]
    ldp q22, q23, [LUT, #96]
    movi v24.16b, #0x40
    movi v25.16b, #255"

  # Turns 16 characters of vIN into numbers with bit 6 set. Others, also those over 127, turn into 0, which register 25
  # keeps as the least byte. Uses the registers 26 and 27.
  private DECODE_VALUES = "
    sub v27.16b, vIN.16b, v24.16b
    tbl v26.16b, {v16.16b, v17.16b, v18.16b, v19.16b}, vIN.16b
    tbl v27.16b, {v20.16b, v21.16b, v22.16b, v23.16b}, v27.16b
    orr vIN.16b, v26.16b, v27.16b
    umin v25.16b, v25.16b, vIN.16b"

  # Joins the 4 numbers in each word of vIN. The 3 low bytes are the result, the first of them on top. Bit 6 of the
  # numbers ends above them or gets lost. Uses register 26.
  private DECODE_JOIN = "
    ushr v26.8h, vIN.8h, #8
    sli v26.8h, vIN.8h, #6
    ushr vIN.4s, v26.4s, #16
    sli vIN.4s, v26.4s, #12"

  # The last 4 groups, of which LACK characters do not exist. Writes 8 of the 12 bytes and returns the last 8.
  {% begin %}
    private DECODE_END = {{"
    ldur q3, [END, #-16]
    add x9, LUT, LACK
    ldur q2, [x9, #208]" + DECODE_VALUES.gsub(/IN/, "3") + "
    tbl v3.16b, {v3.16b}, v2.16b" + DECODE_JOIN.gsub(/IN/, "3") + "
    ldr q2, [LUT, #128]
    tbl v3.16b, {v3.16b}, v2.16b
    stur d3, [TO, #-12]
    ext v3.16b, v3.16b, v3.16b, #4
    fmov REST, d3
    uminv b25, v25.16b
    fmov LEAST, s25"}}
  {% end %}

  # Decodes all `n` characters, at least 2 and without padding, into `size` bytes. False when one is not in the alphabet or
  # the last has bits that no byte takes. What it has written then has no meaning.
  @[NoInline]
  def self.decode(dst : Pointer(UInt8), src : Pointer(UInt8), n : UInt64, size : UInt64, urlsafe : Bool) : Bool
    tables = urlsafe ? URL_DECODE.to_unsafe : STD_DECODE.to_unsafe
    return decode_under_16?(dst, src, n, size, tables) if n < 16
    lack = (0_u64 &- n) & 3
    return decode_long?(dst, src, n, size, lack, tables) if n > 32
    rest = 0_u64
    least = 0_u32
    {% begin %}
      asm({{(DECODE_SETUP.gsub(/LUT/, "$6") + "
           ldr q0, [$3]" + DECODE_VALUES.gsub(/IN/, "0") + DECODE_JOIN.gsub(/IN/, "0") + "
           ldr q1, [$6, #128]
           tbl v0.16b, {v0.16b}, v1.16b
           str d0, [$2]
           add x9, $2, #8
           st1 {v0.s}[2], [x9]" + DECODE_END.gsub(/LUT/, "$6").gsub(/END/, "$4").gsub(/LACK/, "$7").gsub(/TO/, "$5").gsub(/REST/, "$0").gsub(/LEAST/, "${1:w}")).split("\n").map(&.strip).join("\n")}}
              : "=&r"(rest), "=&r"(least)
              : "r"(dst), "r"(src), "r"(src + n), "r"(dst + size + lack), "r"(tables), "r"(lack)
              : "x9", "v0", "v1", "v2", "v3", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "memory" : "volatile")
    {% end %}
    decode_end?(dst + size, lack, rest, least)
  end

  # The end of a decoder. `rest` holds the last 8 of the 12 bytes of the last 4 groups, of which `lack` do not exist: they
  # must be zero. `least` is 0 after a bad character. Writes the last 4 bytes that exist.
  @[AlwaysInline]
  private def self.decode_end?(end_of_output : Pointer(UInt8), lack : UInt64, rest : UInt64, least : UInt32) : Bool
    store(end_of_output - 4, rest.unsafe_shr((4_u64 &- lack) &* 8).to_u32!)
    least != 0 && rest.unsafe_shr(32).unsafe_shl(lack &* 8).unsafe_shr(32) == 0
  end

  # Writes a word at any address.
  private macro store(address, word)
    asm({{word.stringify.ends_with?("u32!") ? "str ${1:w}, [$0]" : "str $1, [$0]"}} :: "r"({{address}}), "r"({{word}}) : "memory" : "volatile")
  end

  # The characters, followed by as many "A" as 16 need, in one vector.
  @[NoInline]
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
    least = 0_u32
    {% begin %}
      asm({{(DECODE_SETUP.gsub(/LUT/, "$5") + "
           fmov d0, $3
           mov v0.d[1], $4
           ldr q1, [$6, #192]
           orr v0.16b, v0.16b, v1.16b" + DECODE_VALUES.gsub(/IN/, "0") + DECODE_JOIN.gsub(/IN/, "0") + "
           ldr q1, [$5, #128]
           tbl v0.16b, {v0.16b}, v1.16b
           fmov $0, d0
           mov $1, v0.d[1]
           uminv b25, v25.16b
           fmov ${2:w}, s25").split("\n").map(&.strip).join("\n")}}
              : "=&r"(first), "=&r"(rest), "=&r"(least)
              : "r"(lower), "r"(upper), "r"(tables), "r"(tables - n)
              : "v0", "v1", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "memory" : "volatile")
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
    least != 0 && over == 0
  end

  # 64 characters at a time while more are left. Then the last 64, or the first 32 and the last 32 when there are fewer,
  # which overlap. `n` is at least 33.
  @[NoInline]
  private def self.decode_long?(dst : Pointer(UInt8), src : Pointer(UInt8), n : UInt64, size : UInt64, lack : UInt64, tables : Pointer(UInt8)) : Bool
    at = 0_u64
    left = 0_u64
    to = 0_u64
    rest = 0_u64
    least = 0_u32
    {% begin %}
      asm({{(DECODE_SETUP.gsub(/LUT/, "$8") + "
           cmp $1, #64
           b.ls 1f
           2:
           ld4 {v3.16b, v4.16b, v5.16b, v6.16b}, [$0]
           add $0, $0, #64
           sub $1, $1, #64" + DECODE_VALUES.gsub(/IN/, "3") + DECODE_VALUES.gsub(/IN/, "4") + DECODE_VALUES.gsub(/IN/, "5") + DECODE_VALUES.gsub(/IN/, "6") + "
           sli v6.16b, v5.16b, #6
           ushr v5.16b, v5.16b, #2
           sli v5.16b, v4.16b, #4
           ushr v4.16b, v4.16b, #4
           sli v4.16b, v3.16b, #2
           st3 {v4.16b, v5.16b, v6.16b}, [$2]
           add $2, $2, #48
           cmp $1, #64
           b.hi 2b
           1:
           sub $0, $6, #64
           cmp $0, $9
           csel $0, $0, $9, hi
           sub $2, $7, #48
           cmp $2, $5
           csel $2, $2, $5, hi
           ldp q0, q1, [$0]
           ldur q4, [$6, #-32]" + DECODE_VALUES.gsub(/IN/, "0") + DECODE_JOIN.gsub(/IN/, "0") + DECODE_VALUES.gsub(/IN/, "1") + DECODE_JOIN.gsub(/IN/, "1") + DECODE_VALUES.gsub(/IN/, "4") + DECODE_JOIN.gsub(/IN/, "4") + "
           ldp q5, q6, [$8, #128]
           ldr q7, [$8, #160]
           tbl v6.16b, {v0.16b, v1.16b}, v6.16b
           tbl v7.16b, {v0.16b, v1.16b}, v7.16b
           tbl v4.16b, {v4.16b}, v5.16b
           str q6, [$2]
           str d7, [$2, #16]
           stur q4, [$7, #-24]" + DECODE_END.gsub(/LUT/, "$8").gsub(/END/, "$10").gsub(/LACK/, "$11").gsub(/TO/, "$7").gsub(/REST/, "$3").gsub(/LEAST/, "${4:w}")).split("\n").map(&.strip).join("\n")}}
              : "=&r"(at), "=&r"(left), "=&r"(to), "=&r"(rest), "=&r"(least)
              : "r"(dst), "r"(src + n + lack), "r"(dst + size + lack), "r"(tables), "r"(src), "r"(src + n), "r"(lack), "0"(src), "1"(n), "2"(dst)
              : "x9", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "cc", "memory" : "volatile")
    {% end %}
    decode_end?(dst + size, lack, rest, least)
  end
end
