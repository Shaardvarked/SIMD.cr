# x86-64 UTF-8 validation. One kernel per ISA:
# - AVX-512 with VBMI (`AVX-512/UTF-8.cr`): one table with a limit for each lead byte (`vpermb`)
# - AVX2 (`AVX2/UTF-8.cr`): the algorithm with three lookup tables by John Keiser and Daniel Lemire (`vpshufb`)
# - SSSE3 (`SSE2/UTF-8.cr`): the same with `pshufb`, 16 bytes at a time
#
# A byte is judged by itself and the 3 bytes before it, so any order of overlapping vectors gives the same answer. The
# AVX2 and AVX-512 kernels use that for the end of the input and for the bytes before a vector, which they load. Nothing
# outside the input is read. The SSSE3 kernel copies a tail under 16 bytes into a zeroed stack buffer.
module SIMD::X86::UTF8
  private LUT_SSSE3 = StaticArray[
    # Offset 0: BYTE_1_HIGH
    0x02_u8, 0x02_u8, 0x02_u8, 0x02_u8, 0x02_u8, 0x02_u8, 0x02_u8, 0x02_u8,
    0x80_u8, 0x80_u8, 0x80_u8, 0x80_u8, 0x21_u8, 0x01_u8, 0x15_u8, 0x49_u8,
    # Offset 16: BYTE_1_LOW
    0xe7_u8, 0xa3_u8, 0x83_u8, 0x83_u8, 0x8b_u8, 0xcb_u8, 0xcb_u8, 0xcb_u8,
    0xcb_u8, 0xcb_u8, 0xcb_u8, 0xcb_u8, 0xcb_u8, 0xdb_u8, 0xcb_u8, 0xcb_u8,
    # Offset 32: BYTE_2_HIGH
    0x01_u8, 0x01_u8, 0x01_u8, 0x01_u8, 0x01_u8, 0x01_u8, 0x01_u8, 0x01_u8,
    0xe6_u8, 0xae_u8, 0xba_u8, 0xba_u8, 0x01_u8, 0x01_u8, 0x01_u8, 0x01_u8,
    # Offset 48: the low 4 bits of a byte
    0x0f_u8, 0x0f_u8, 0x0f_u8, 0x0f_u8, 0x0f_u8, 0x0f_u8, 0x0f_u8, 0x0f_u8,
    0x0f_u8, 0x0f_u8, 0x0f_u8, 0x0f_u8, 0x0f_u8, 0x0f_u8, 0x0f_u8, 0x0f_u8,
    # Offset 64: the last byte that does not start a character of 3 bytes or more
    0xdf_u8, 0xdf_u8, 0xdf_u8, 0xdf_u8, 0xdf_u8, 0xdf_u8, 0xdf_u8, 0xdf_u8,
    0xdf_u8, 0xdf_u8, 0xdf_u8, 0xdf_u8, 0xdf_u8, 0xdf_u8, 0xdf_u8, 0xdf_u8,
    # Offset 80: the last byte that does not start a character of 4 bytes
    0xef_u8, 0xef_u8, 0xef_u8, 0xef_u8, 0xef_u8, 0xef_u8, 0xef_u8, 0xef_u8,
    0xef_u8, 0xef_u8, 0xef_u8, 0xef_u8, 0xef_u8, 0xef_u8, 0xef_u8, 0xef_u8,
    # Offset 96: bit 7
    0x80_u8, 0x80_u8, 0x80_u8, 0x80_u8, 0x80_u8, 0x80_u8, 0x80_u8, 0x80_u8,
    0x80_u8, 0x80_u8, 0x80_u8, 0x80_u8, 0x80_u8, 0x80_u8, 0x80_u8, 0x80_u8,
    # Offset 112: a byte above its limit starts a character that the vector cuts off
    0xff_u8, 0xff_u8, 0xff_u8, 0xff_u8, 0xff_u8, 0xff_u8, 0xff_u8, 0xff_u8,
    0xff_u8, 0xff_u8, 0xff_u8, 0xff_u8, 0xff_u8, 0xef_u8, 0xdf_u8, 0xbf_u8,
  ]

  # AVX2.
  {% begin %}
    private TABLES_256 = StaticArray[
      # Offsets 0, 32 and 64: the three lookup tables, once for each lane
      {% for table in [
                        [0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x80, 0x80, 0x80, 0x80, 0x21, 0x01, 0x15, 0x49],
                        [0xe7, 0xa3, 0x83, 0x83, 0x8b, 0xcb, 0xcb, 0xcb, 0xcb, 0xcb, 0xcb, 0xcb, 0xcb, 0xdb, 0xcb, 0xcb],
                        [0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0xe6, 0xae, 0xba, 0xba, 0x01, 0x01, 0x01, 0x01],
                      ] %}
        {% for byte in table + table %} {{byte}}_u8, {% end %}
      {% end %}
      # Offsets 96, 128, 160 and 192: the same byte 32 times
      {% for byte in [0x0f, 0x60, 0x70, 0x80] %}
        {% for _ in 0...32 %} {{byte}}_u8, {% end %}
      {% end %}
      # Offset 224: a byte above its limit starts a character that the vector cuts off
      {% for _ in 0...13 %} 0xff_u8, {% end %} 0xef_u8, 0xdf_u8, 0xbf_u8,
      # Offset 240: `vpshufb` indexes that move the end of a vector to its start. From 0x80 up they give 0.
      {% for i in 0...16 %} {{i}}_u8, {% end %}
      {% for _ in 0...16 %} 0x80_u8, {% end %}
    ]
  {% end %}

  # The vector IN, with the bytes 1, 2 and 3 places before it in registers 4, 5 and 6. Errors go to 7.
  private CHECK_256 = "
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
    private CHECK_256_AT = {{"
    vmovdqu DSP-1(PTR), %ymm4
    vmovdqu DSP-2(PTR), %ymm5
    vmovdqu DSP-3(PTR), %ymm6
    vmovdqu DSP(PTR), %ymm3" + CHECK_256.gsub(/IN/, "%ymm3")}}
  {% end %}

  # The first vector of the input. Zeros stand for the bytes before it.
  {% begin %}
    private CHECK_256_FIRST = {{"
    vmovdqu (PTR), %ymm0
    vperm2i128 $$0x08, %ymm0, %ymm0, %ymm3
    vpalignr $$15, %ymm3, %ymm0, %ymm4
    vpalignr $$14, %ymm3, %ymm0, %ymm5
    vpalignr $$13, %ymm3, %ymm0, %ymm6" + CHECK_256.gsub(/IN/, "%ymm0")}}
  {% end %}

  private SETUP_256 = "
    vmovdqu (LUT), %ymm8
    vmovdqu 32(LUT), %ymm9
    vmovdqu 64(LUT), %ymm10
    vmovdqu 96(LUT), %ymm11
    vmovdqu 128(LUT), %ymm12
    vmovdqu 160(LUT), %ymm13
    vmovdqu 192(LUT), %ymm14
    vpxor %xmm7, %xmm7, %xmm7"

  # AVX-512 with VBMI.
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
end
