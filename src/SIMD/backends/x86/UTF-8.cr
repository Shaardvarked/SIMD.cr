# x86-64 UTF-8 validation. One kernel per ISA:
# - AVX-512 with VBMI (`AVX-512/UTF-8.cr`): one table with a limit for each lead byte (`vpermb`)
# - AVX2 (`AVX2/UTF-8.cr`): the algorithm with three lookup tables by John Keiser and Daniel Lemire (`vpshufb`)
# - SSSE3 (`SSE2/UTF-8.cr`): the same with `pshufb`, 16 bytes at a time
#
# A byte is judged by itself and the 3 bytes before it, so any order of overlapping vectors gives the same answer. The
# AVX2 and AVX-512 kernels use that for the end of the input and for the bytes before a vector, which they load. Nothing
# outside the input is read. The SSSE3 kernel copies a tail under 16 bytes into a zeroed stack buffer.
module SIMD::X86::UTF8
  private BYTE_1_HIGH = StaticArray[
    0x02_u8, 0x02_u8, 0x02_u8, 0x02_u8, 0x02_u8, 0x02_u8, 0x02_u8, 0x02_u8,
    0x80_u8, 0x80_u8, 0x80_u8, 0x80_u8, 0x21_u8, 0x01_u8, 0x15_u8, 0x49_u8,
  ]

  private BYTE_1_LOW = StaticArray[
    0xe7_u8, 0xa3_u8, 0x83_u8, 0x83_u8, 0x8b_u8, 0xcb_u8, 0xcb_u8, 0xcb_u8,
    0xcb_u8, 0xcb_u8, 0xcb_u8, 0xcb_u8, 0xcb_u8, 0xdb_u8, 0xcb_u8, 0xcb_u8,
  ]

  private BYTE_2_HIGH = StaticArray[
    0x01_u8, 0x01_u8, 0x01_u8, 0x01_u8, 0x01_u8, 0x01_u8, 0x01_u8, 0x01_u8,
    0xe6_u8, 0xae_u8, 0xba_u8, 0xba_u8, 0x01_u8, 0x01_u8, 0x01_u8, 0x01_u8,
  ]

  private macro build_lut_block(lanes)
    {% b1h = [0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x80, 0x80, 0x80, 0x80, 0x21, 0x01, 0x15, 0x49] %}
    {% b1l = [0xe7, 0xa3, 0x83, 0x83, 0x8b, 0xcb, 0xcb, 0xcb, 0xcb, 0xcb, 0xcb, 0xcb, 0xcb, 0xdb, 0xcb, 0xcb] %}
    {% b2h = [0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0xe6, 0xae, 0xba, 0xba, 0x01, 0x01, 0x01, 0x01] %}
    {% vec_bytes = lanes * 16 %}
    StaticArray[
      # Offset 0 * vec_bytes: BYTE_1_HIGH
      {% for _ in 0...lanes %}{% for v in b1h %}{{v}}_u8, {% end %}{% end %}
      # Offset 1 * vec_bytes: BYTE_1_LOW
      {% for _ in 0...lanes %}{% for v in b1l %}{{v}}_u8, {% end %}{% end %}
      # Offset 2 * vec_bytes: BYTE_2_HIGH
      {% for _ in 0...lanes %}{% for v in b2h %}{{v}}_u8, {% end %}{% end %}
      # Offset 3 * vec_bytes: MASK_0F (0x0F)
      {% for _ in 0...vec_bytes %}0x0f_u8, {% end %}
      # Offset 4 * vec_bytes: THRESH_DF (0xDF)
      {% for _ in 0...vec_bytes %}0xdf_u8, {% end %}
      # Offset 5 * vec_bytes: THRESH_EF (0xEF)
      {% for _ in 0...vec_bytes %}0xef_u8, {% end %}
      # Offset 6 * vec_bytes: MASK_80 (0x80)
      {% for _ in 0...vec_bytes %}0x80_u8, {% end %}
      # Offset 7 * vec_bytes: INCOMPLETE_THRESHOLDS ([0xFF]*(vec_bytes-3), 0xEF, 0xDF, 0xBF)
      {% for _ in 0...(vec_bytes - 3) %}0xff_u8, {% end %}0xef_u8, 0xdf_u8, 0xbf_u8,
    ]
  end

  private LUT_SSSE3 = build_lut_block(1)
end
