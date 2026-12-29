# AArch64 NEON Base64 encode and decode kernels.
#
# - Decode looks bytes up in two 4-register `tbl` tables in `v16..v23`: 0x00..0x3F
#   directly, 0x40..0x7F after `sub #0x40`, with an OR of the raw bytes checked at bit 7.
#   It does not use one 4-register `tbl` over 0x20..0x7F.
# - Post-increment `ld3`/`st4`/`ld4`/`st3` pass the pointer as `"=r"(ptr)` with a
#   matching `"0"(ptr)` input; `"+r"` segfaulted under Crystal 1.22.3.
# - Only caller-saved `v0..v7` and `v16..v28` are used, never `v8..v15`.
module SIMD::ARM::NEON::OldBase64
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
  def self.encode(dst : Pointer(UInt8), src : Pointer(UInt8), src_len : Int32, urlsafe : Bool) : Tuple(Int32, Int32)
    blocks = (src_len // 48).to_i64
    return {0, 0} if blocks == 0
    alpha_ptr = urlsafe ? URL_ALPHABET.to_unsafe : STD_ALPHABET.to_unsafe
    s_ptr = src
    d_ptr = dst
    rem = blocks
    asm("ld1 {v16.16b, v17.16b, v18.16b, v19.16b}, [$3]
         movi v20.16b, #0x3f
         1:
         ld3 {v0.16b, v1.16b, v2.16b}, [$0], #48
         ushr v4.16b, v0.16b, #2
         ushr v5.16b, v1.16b, #4
         sli v5.16b, v0.16b, #4
         and v5.16b, v5.16b, v20.16b
         ushr v6.16b, v2.16b, #6
         sli v6.16b, v1.16b, #2
         and v6.16b, v6.16b, v20.16b
         and v7.16b, v2.16b, v20.16b
         tbl v4.16b, {v16.16b, v17.16b, v18.16b, v19.16b}, v4.16b
         tbl v5.16b, {v16.16b, v17.16b, v18.16b, v19.16b}, v5.16b
         tbl v6.16b, {v16.16b, v17.16b, v18.16b, v19.16b}, v6.16b
         tbl v7.16b, {v16.16b, v17.16b, v18.16b, v19.16b}, v7.16b
         st4 {v4.16b, v5.16b, v6.16b, v7.16b}, [$1], #64
         subs $2, $2, #1
         b.ne 1b"
            : "=r"(s_ptr), "=r"(d_ptr), "=r"(rem)
            : "r"(alpha_ptr), "0"(s_ptr), "1"(d_ptr), "2"(rem)
            : "v0", "v1", "v2", "v4", "v5", "v6", "v7",
              "v16", "v17", "v18", "v19", "v20", "cc", "memory" : "volatile")
    {(blocks * 48).to_i32, (blocks * 64).to_i32}
  end

  # Decodes `blocks * 64` full-body input bytes into `blocks * 48` output bytes
  # with `ld4`, the two 4-register `tbl` halves (`v16..v19` for 0x00..0x3F,
  # `v20..v23` for 0x40..0x7F), an OR of the raw bytes checked at bit 7, and `st3`.
  # The error check follows the last store. Even on invalid input the kernel
  # reports all `blocks * 64` source bytes consumed and writes `blocks * 48` bytes.
  def self.decode(dst : Pointer(UInt8), src : Pointer(UInt8), full_body_len : Int32, urlsafe : Bool) : Tuple(Int32, Int32, Bool)
    blocks = (full_body_len // 64).to_i64
    return {0, 0, true} if blocks == 0
    lo_ptr = urlsafe ? DEC_LUT_URL_LO.to_unsafe : DEC_LUT_STD_LO.to_unsafe
    hi_ptr = urlsafe ? DEC_LUT_URL_HI.to_unsafe : DEC_LUT_STD_HI.to_unsafe
    s_ptr = src
    d_ptr = dst
    rem = blocks
    err_byte = 0_u32
    asm("ld1 {v16.16b, v17.16b, v18.16b, v19.16b}, [$4]
         ld1 {v20.16b, v21.16b, v22.16b, v23.16b}, [$5]
         movi v24.16b, #0x40
         movi v25.16b, #0
         1:
         ld4 {v0.16b, v1.16b, v2.16b, v3.16b}, [$0], #64
         orr v25.16b, v25.16b, v0.16b
         orr v25.16b, v25.16b, v1.16b
         orr v25.16b, v25.16b, v2.16b
         orr v25.16b, v25.16b, v3.16b

         tbl v26.16b, {v16.16b, v17.16b, v18.16b, v19.16b}, v0.16b
         sub v27.16b, v0.16b, v24.16b
         tbl v28.16b, {v20.16b, v21.16b, v22.16b, v23.16b}, v27.16b
         orr v0.16b, v26.16b, v28.16b
         orr v25.16b, v25.16b, v0.16b

         tbl v26.16b, {v16.16b, v17.16b, v18.16b, v19.16b}, v1.16b
         sub v27.16b, v1.16b, v24.16b
         tbl v28.16b, {v20.16b, v21.16b, v22.16b, v23.16b}, v27.16b
         orr v1.16b, v26.16b, v28.16b
         orr v25.16b, v25.16b, v1.16b

         tbl v26.16b, {v16.16b, v17.16b, v18.16b, v19.16b}, v2.16b
         sub v27.16b, v2.16b, v24.16b
         tbl v28.16b, {v20.16b, v21.16b, v22.16b, v23.16b}, v27.16b
         orr v2.16b, v26.16b, v28.16b
         orr v25.16b, v25.16b, v2.16b

         tbl v26.16b, {v16.16b, v17.16b, v18.16b, v19.16b}, v3.16b
         sub v27.16b, v3.16b, v24.16b
         tbl v28.16b, {v20.16b, v21.16b, v22.16b, v23.16b}, v27.16b
         orr v3.16b, v26.16b, v28.16b
         orr v25.16b, v25.16b, v3.16b

         shl v4.16b, v0.16b, #2
         usra v4.16b, v1.16b, #4
         shl v5.16b, v1.16b, #4
         usra v5.16b, v2.16b, #2
         shl v6.16b, v2.16b, #6
         orr v6.16b, v6.16b, v3.16b

         st3 {v4.16b, v5.16b, v6.16b}, [$1], #48
         subs $2, $2, #1
         b.ne 1b
         umaxv b25, v25.16b
         umov ${3:w}, v25.b[0]"
            : "=r"(s_ptr), "=r"(d_ptr), "=r"(rem), "=r"(err_byte)
            : "r"(lo_ptr), "r"(hi_ptr), "0"(s_ptr), "1"(d_ptr), "2"(rem)
            : "v0", "v1", "v2", "v3", "v4", "v5", "v6",
              "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
              "v24", "v25", "v26", "v27", "v28", "cc", "memory" : "volatile")
    {(blocks * 64).to_i32, (blocks * 48).to_i32, (err_byte & 0x80_u32) == 0_u32}
  end
end

# AArch64 NEON Base64 encode and decode kernels.
#
# - Decode looks bytes up in two 4-register `tbl` tables in `v16..v23`: 0x00..0x3F
#   directly, 0x40..0x7F after `sub #0x40`, with an OR of the raw bytes checked at bit 7.
#   It does not use one 4-register `tbl` over 0x20..0x7F.
# - Post-increment `ld3`/`st4`/`ld4`/`st3` pass the pointer as `"=r"(ptr)` with a
#   matching `"0"(ptr)` input; `"+r"` segfaulted under Crystal 1.22.3.
# - Only caller-saved `v0..v7` and `v16..v28` are used, never `v8..v15`.
module SIMD::ARM::NEON::TblBase64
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
           ldr q0, [$0]
           ldur q1, [$0, #12]
           ldur q2, [$0, #24]
           ldr q3, [$0, #32]" + ENCODE.gsub(/IN/, "0").gsub(/IDX/, "v21") + ENCODE.gsub(/IN/, "1").gsub(/IDX/, "v21") + ENCODE.gsub(/IN/, "2").gsub(/IDX/, "v21") + ENCODE.gsub(/IN/, "3").gsub(/IDX/, "v27") + "
           add $0, $0, #48
           sub $1, $1, #48
           stp q0, q1, [$2]
           stp q2, q3, [$2, #32]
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

  # Decodes `blocks * 64` full-body input bytes into `blocks * 48` output bytes
  # with `ld4`, the two 4-register `tbl` halves (`v16..v19` for 0x00..0x3F,
  # `v20..v23` for 0x40..0x7F), an OR of the raw bytes checked at bit 7, and `st3`.
  # The error check follows the last store. Even on invalid input the kernel
  # reports all `blocks * 64` source bytes consumed and writes `blocks * 48` bytes.
  def self.decode(dst : Pointer(UInt8), src : Pointer(UInt8), full_body_len : Int32, urlsafe : Bool) : Tuple(Int32, Int32, Bool)
    blocks = (full_body_len // 64).to_i64
    return {0, 0, true} if blocks == 0
    lo_ptr = urlsafe ? DEC_LUT_URL_LO.to_unsafe : DEC_LUT_STD_LO.to_unsafe
    hi_ptr = urlsafe ? DEC_LUT_URL_HI.to_unsafe : DEC_LUT_STD_HI.to_unsafe
    s_ptr = src
    d_ptr = dst
    rem = blocks
    err_byte = 0_u32
    asm("ld1 {v16.16b, v17.16b, v18.16b, v19.16b}, [$4]
         ld1 {v20.16b, v21.16b, v22.16b, v23.16b}, [$5]
         movi v24.16b, #0x40
         movi v25.16b, #0
         1:
         ld4 {v0.16b, v1.16b, v2.16b, v3.16b}, [$0], #64
         orr v25.16b, v25.16b, v0.16b
         orr v25.16b, v25.16b, v1.16b
         orr v25.16b, v25.16b, v2.16b
         orr v25.16b, v25.16b, v3.16b

         tbl v26.16b, {v16.16b, v17.16b, v18.16b, v19.16b}, v0.16b
         sub v27.16b, v0.16b, v24.16b
         tbl v28.16b, {v20.16b, v21.16b, v22.16b, v23.16b}, v27.16b
         orr v0.16b, v26.16b, v28.16b
         orr v25.16b, v25.16b, v0.16b

         tbl v26.16b, {v16.16b, v17.16b, v18.16b, v19.16b}, v1.16b
         sub v27.16b, v1.16b, v24.16b
         tbl v28.16b, {v20.16b, v21.16b, v22.16b, v23.16b}, v27.16b
         orr v1.16b, v26.16b, v28.16b
         orr v25.16b, v25.16b, v1.16b

         tbl v26.16b, {v16.16b, v17.16b, v18.16b, v19.16b}, v2.16b
         sub v27.16b, v2.16b, v24.16b
         tbl v28.16b, {v20.16b, v21.16b, v22.16b, v23.16b}, v27.16b
         orr v2.16b, v26.16b, v28.16b
         orr v25.16b, v25.16b, v2.16b

         tbl v26.16b, {v16.16b, v17.16b, v18.16b, v19.16b}, v3.16b
         sub v27.16b, v3.16b, v24.16b
         tbl v28.16b, {v20.16b, v21.16b, v22.16b, v23.16b}, v27.16b
         orr v3.16b, v26.16b, v28.16b
         orr v25.16b, v25.16b, v3.16b

         shl v4.16b, v0.16b, #2
         usra v4.16b, v1.16b, #4
         shl v5.16b, v1.16b, #4
         usra v5.16b, v2.16b, #2
         shl v6.16b, v2.16b, #6
         orr v6.16b, v6.16b, v3.16b

         st3 {v4.16b, v5.16b, v6.16b}, [$1], #48
         subs $2, $2, #1
         b.ne 1b
         umaxv b25, v25.16b
         umov ${3:w}, v25.b[0]"
            : "=r"(s_ptr), "=r"(d_ptr), "=r"(rem), "=r"(err_byte)
            : "r"(lo_ptr), "r"(hi_ptr), "0"(s_ptr), "1"(d_ptr), "2"(rem)
            : "v0", "v1", "v2", "v3", "v4", "v5", "v6",
              "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
              "v24", "v25", "v26", "v27", "v28", "cc", "memory" : "volatile")
    {(blocks * 64).to_i32, (blocks * 48).to_i32, (err_byte & 0x80_u32) == 0_u32}
  end
end
