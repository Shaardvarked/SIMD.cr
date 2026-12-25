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
