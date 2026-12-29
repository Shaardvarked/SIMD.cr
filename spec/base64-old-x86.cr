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
module SIMD::X86::OldBase64
  # --- Static 64-byte alphabets (AVX-512VBMI vpermb) ---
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

  # AVX-512VBMI encode shuffle: expands 16 x 3-byte triplets (48B) into 16 x [b1, b0, b2, b1] dwords (64B).
  private macro build_avx512_enc_shuf
    StaticArray[
      {% for g in 0...16 %}
        {{g * 3 + 1}}_u8, {{g * 3}}_u8, {{g * 3 + 2}}_u8, {{g * 3 + 1}}_u8,
      {% end %}
    ]
  end

  # AVX-512VBMI decode compaction shuffle: extracts 16 x [b0, b1, b2] from 16 x [b2, b1, b0, 0] dwords.
  private macro build_avx512_dec_pack
    StaticArray[
      {% for g in 0...16 %}
        {{g * 4 + 2}}_u8, {{g * 4 + 1}}_u8, {{g * 4}}_u8,
      {% end %}
      {% for _ in 0...16 %}
        0_u8,
      {% end %}
    ]
  end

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

  private AVX512_ENC_SHUF = build_avx512_enc_shuf
  private AVX512_DEC_PACK = build_avx512_dec_pack
  private DEC_LUT_STD_LO  = build_dec_lut_lo(false)
  private DEC_LUT_STD_HI  = build_dec_lut_hi(false)
  private DEC_LUT_URL_LO  = build_dec_lut_lo(true)
  private DEC_LUT_URL_HI  = build_dec_lut_hi(true)

  # --- Packed AVX2 / SSSE3 encode tables (32B per vector, two identical 16B lanes) ---
  # Offset LUT for Muła-Lemire encoding:
  # idx 0 (26..51) -> +71, idx 1..10 (52..61) -> -4 (0xFC),
  # idx 11 (62) -> -19 (0xED std) / -17 (0xEF url),
  # idx 12 (63) -> -16 (0xF0 std) / +32 (0x20 url),
  # idx 13 (0..25) -> +65.
  private ENC_LUT_STD_32 = StaticArray[
    71_u8, 252_u8, 252_u8, 252_u8, 252_u8, 252_u8, 252_u8, 252_u8, 252_u8, 252_u8, 252_u8, 237_u8, 240_u8, 65_u8, 0_u8, 0_u8,
    71_u8, 252_u8, 252_u8, 252_u8, 252_u8, 252_u8, 252_u8, 252_u8, 252_u8, 252_u8, 252_u8, 237_u8, 240_u8, 65_u8, 0_u8, 0_u8,
  ]

  private ENC_LUT_URL_32 = StaticArray[
    71_u8, 252_u8, 252_u8, 252_u8, 252_u8, 252_u8, 252_u8, 252_u8, 252_u8, 252_u8, 252_u8, 239_u8, 32_u8, 65_u8, 0_u8, 0_u8,
    71_u8, 252_u8, 252_u8, 252_u8, 252_u8, 252_u8, 252_u8, 252_u8, 252_u8, 252_u8, 252_u8, 239_u8, 32_u8, 65_u8, 0_u8, 0_u8,
  ]

  # Contiguous 8 x 32B = 256B block for encode_avx2 and encode_ssse3 (single base GPR):
  #   0:   ENC_SHUF_32
  #   32:  MASK_02 = 0x0FC0_FC00
  #   64:  MUL_02  = 0x0400_0040
  #   96:  MASK_13 = 0x003F_03F0
  #   128: MUL_13  = 0x0100_0010
  #   160: 51 repeated x32
  #   192: 26 repeated x32
  #   224: 13 repeated x32
  private ENC_CONSTS_32 = StaticArray[
    # 0: ENC_SHUF_32
    1_u8, 0_u8, 2_u8, 1_u8, 4_u8, 3_u8, 5_u8, 4_u8, 7_u8, 6_u8, 8_u8, 7_u8, 10_u8, 9_u8, 11_u8, 10_u8,
    1_u8, 0_u8, 2_u8, 1_u8, 4_u8, 3_u8, 5_u8, 4_u8, 7_u8, 6_u8, 8_u8, 7_u8, 10_u8, 9_u8, 11_u8, 10_u8,
    # 32: MASK_02 = 0x0FC0_FC00
    0x00_u8, 0xFC_u8, 0xC0_u8, 0x0F_u8, 0x00_u8, 0xFC_u8, 0xC0_u8, 0x0F_u8, 0x00_u8, 0xFC_u8, 0xC0_u8, 0x0F_u8, 0x00_u8, 0xFC_u8, 0xC0_u8, 0x0F_u8,
    0x00_u8, 0xFC_u8, 0xC0_u8, 0x0F_u8, 0x00_u8, 0xFC_u8, 0xC0_u8, 0x0F_u8, 0x00_u8, 0xFC_u8, 0xC0_u8, 0x0F_u8, 0x00_u8, 0xFC_u8, 0xC0_u8, 0x0F_u8,
    # 64: MUL_02 = 0x0400_0040
    0x40_u8, 0x00_u8, 0x00_u8, 0x04_u8, 0x40_u8, 0x00_u8, 0x00_u8, 0x04_u8, 0x40_u8, 0x00_u8, 0x00_u8, 0x04_u8, 0x40_u8, 0x00_u8, 0x00_u8, 0x04_u8,
    0x40_u8, 0x00_u8, 0x00_u8, 0x04_u8, 0x40_u8, 0x00_u8, 0x00_u8, 0x04_u8, 0x40_u8, 0x00_u8, 0x00_u8, 0x04_u8, 0x40_u8, 0x00_u8, 0x00_u8, 0x04_u8,
    # 96: MASK_13 = 0x003F_03F0
    0xF0_u8, 0x03_u8, 0x3F_u8, 0x00_u8, 0xF0_u8, 0x03_u8, 0x3F_u8, 0x00_u8, 0xF0_u8, 0x03_u8, 0x3F_u8, 0x00_u8, 0xF0_u8, 0x03_u8, 0x3F_u8, 0x00_u8,
    0xF0_u8, 0x03_u8, 0x3F_u8, 0x00_u8, 0xF0_u8, 0x03_u8, 0x3F_u8, 0x00_u8, 0xF0_u8, 0x03_u8, 0x3F_u8, 0x00_u8, 0xF0_u8, 0x03_u8, 0x3F_u8, 0x00_u8,
    # 128: MUL_13 = 0x0100_0010
    0x10_u8, 0x00_u8, 0x00_u8, 0x01_u8, 0x10_u8, 0x00_u8, 0x00_u8, 0x01_u8, 0x10_u8, 0x00_u8, 0x00_u8, 0x01_u8, 0x10_u8, 0x00_u8, 0x00_u8, 0x01_u8,
    0x10_u8, 0x00_u8, 0x00_u8, 0x01_u8, 0x10_u8, 0x00_u8, 0x00_u8, 0x01_u8, 0x10_u8, 0x00_u8, 0x00_u8, 0x01_u8, 0x10_u8, 0x00_u8, 0x00_u8, 0x01_u8,
    # 160: 51
    51_u8, 51_u8, 51_u8, 51_u8, 51_u8, 51_u8, 51_u8, 51_u8, 51_u8, 51_u8, 51_u8, 51_u8, 51_u8, 51_u8, 51_u8, 51_u8,
    51_u8, 51_u8, 51_u8, 51_u8, 51_u8, 51_u8, 51_u8, 51_u8, 51_u8, 51_u8, 51_u8, 51_u8, 51_u8, 51_u8, 51_u8, 51_u8,
    # 192: 26
    26_u8, 26_u8, 26_u8, 26_u8, 26_u8, 26_u8, 26_u8, 26_u8, 26_u8, 26_u8, 26_u8, 26_u8, 26_u8, 26_u8, 26_u8, 26_u8,
    26_u8, 26_u8, 26_u8, 26_u8, 26_u8, 26_u8, 26_u8, 26_u8, 26_u8, 26_u8, 26_u8, 26_u8, 26_u8, 26_u8, 26_u8, 26_u8,
    # 224: 13
    13_u8, 13_u8, 13_u8, 13_u8, 13_u8, 13_u8, 13_u8, 13_u8, 13_u8, 13_u8, 13_u8, 13_u8, 13_u8, 13_u8, 13_u8, 13_u8,
    13_u8, 13_u8, 13_u8, 13_u8, 13_u8, 13_u8, 13_u8, 13_u8, 13_u8, 13_u8, 13_u8, 13_u8, 13_u8, 13_u8, 13_u8, 13_u8,
  ]

  # --- Packed AVX2 / SSSE3 decode alphabet tables (5 x 32B = 160B, single base GPR) ---
  #   0:   DEC_LO (lo-nibble invalid mask)
  #   32:  DEC_HI (hi-nibble invalid mask)
  #   64:  DEC_OFF (hi-nibble base offset)
  #   96:  special_ch (0x2F '/' for std, 0x5F '_' for url)
  #   128: special_delta (0xFD -3 for std, 0x21 +33 for url)
  private DEC_STD_TABLES = StaticArray[
    # 0: DEC_LO_STD
    0x15_u8, 0x11_u8, 0x11_u8, 0x11_u8, 0x11_u8, 0x11_u8, 0x11_u8, 0x11_u8, 0x11_u8, 0x11_u8, 0x13_u8, 0x1A_u8, 0x1B_u8, 0x1B_u8, 0x1B_u8, 0x1A_u8,
    0x15_u8, 0x11_u8, 0x11_u8, 0x11_u8, 0x11_u8, 0x11_u8, 0x11_u8, 0x11_u8, 0x11_u8, 0x11_u8, 0x13_u8, 0x1A_u8, 0x1B_u8, 0x1B_u8, 0x1B_u8, 0x1A_u8,
    # 32: DEC_HI_STD
    0x10_u8, 0x10_u8, 0x01_u8, 0x02_u8, 0x04_u8, 0x08_u8, 0x04_u8, 0x08_u8, 0x10_u8, 0x10_u8, 0x10_u8, 0x10_u8, 0x10_u8, 0x10_u8, 0x10_u8, 0x10_u8,
    0x10_u8, 0x10_u8, 0x01_u8, 0x02_u8, 0x04_u8, 0x08_u8, 0x04_u8, 0x08_u8, 0x10_u8, 0x10_u8, 0x10_u8, 0x10_u8, 0x10_u8, 0x10_u8, 0x10_u8, 0x10_u8,
    # 64: DEC_OFF_STD
    0_u8, 0_u8, 19_u8, 4_u8, 0xBF_u8, 0xBF_u8, 0xB9_u8, 0xB9_u8, 0_u8, 0_u8, 0_u8, 0_u8, 0_u8, 0_u8, 0_u8, 0_u8,
    0_u8, 0_u8, 19_u8, 4_u8, 0xBF_u8, 0xBF_u8, 0xB9_u8, 0xB9_u8, 0_u8, 0_u8, 0_u8, 0_u8, 0_u8, 0_u8, 0_u8, 0_u8,
    # 96: 0x2F ('/')
    0x2F_u8, 0x2F_u8, 0x2F_u8, 0x2F_u8, 0x2F_u8, 0x2F_u8, 0x2F_u8, 0x2F_u8, 0x2F_u8, 0x2F_u8, 0x2F_u8, 0x2F_u8, 0x2F_u8, 0x2F_u8, 0x2F_u8, 0x2F_u8,
    0x2F_u8, 0x2F_u8, 0x2F_u8, 0x2F_u8, 0x2F_u8, 0x2F_u8, 0x2F_u8, 0x2F_u8, 0x2F_u8, 0x2F_u8, 0x2F_u8, 0x2F_u8, 0x2F_u8, 0x2F_u8, 0x2F_u8, 0x2F_u8,
    # 128: 0xFD (-3)
    0xFD_u8, 0xFD_u8, 0xFD_u8, 0xFD_u8, 0xFD_u8, 0xFD_u8, 0xFD_u8, 0xFD_u8, 0xFD_u8, 0xFD_u8, 0xFD_u8, 0xFD_u8, 0xFD_u8, 0xFD_u8, 0xFD_u8, 0xFD_u8,
    0xFD_u8, 0xFD_u8, 0xFD_u8, 0xFD_u8, 0xFD_u8, 0xFD_u8, 0xFD_u8, 0xFD_u8, 0xFD_u8, 0xFD_u8, 0xFD_u8, 0xFD_u8, 0xFD_u8, 0xFD_u8, 0xFD_u8, 0xFD_u8,
  ]

  private DEC_URL_TABLES = StaticArray[
    # 0: DEC_LO_URL
    0x15_u8, 0x11_u8, 0x11_u8, 0x11_u8, 0x11_u8, 0x11_u8, 0x11_u8, 0x11_u8, 0x11_u8, 0x11_u8, 0x13_u8, 0x3B_u8, 0x3B_u8, 0x3A_u8, 0x3B_u8, 0x33_u8,
    0x15_u8, 0x11_u8, 0x11_u8, 0x11_u8, 0x11_u8, 0x11_u8, 0x11_u8, 0x11_u8, 0x11_u8, 0x11_u8, 0x13_u8, 0x3B_u8, 0x3B_u8, 0x3A_u8, 0x3B_u8, 0x33_u8,
    # 32: DEC_HI_URL
    0x10_u8, 0x10_u8, 0x01_u8, 0x02_u8, 0x04_u8, 0x08_u8, 0x04_u8, 0x20_u8, 0x10_u8, 0x10_u8, 0x10_u8, 0x10_u8, 0x10_u8, 0x10_u8, 0x10_u8, 0x10_u8,
    0x10_u8, 0x10_u8, 0x01_u8, 0x02_u8, 0x04_u8, 0x08_u8, 0x04_u8, 0x20_u8, 0x10_u8, 0x10_u8, 0x10_u8, 0x10_u8, 0x10_u8, 0x10_u8, 0x10_u8, 0x10_u8,
    # 64: DEC_OFF_URL
    0_u8, 0_u8, 17_u8, 4_u8, 0xBF_u8, 0xBF_u8, 0xB9_u8, 0xB9_u8, 0_u8, 0_u8, 0_u8, 0_u8, 0_u8, 0_u8, 0_u8, 0_u8,
    0_u8, 0_u8, 17_u8, 4_u8, 0xBF_u8, 0xBF_u8, 0xB9_u8, 0xB9_u8, 0_u8, 0_u8, 0_u8, 0_u8, 0_u8, 0_u8, 0_u8, 0_u8,
    # 96: 0x5F ('_')
    0x5F_u8, 0x5F_u8, 0x5F_u8, 0x5F_u8, 0x5F_u8, 0x5F_u8, 0x5F_u8, 0x5F_u8, 0x5F_u8, 0x5F_u8, 0x5F_u8, 0x5F_u8, 0x5F_u8, 0x5F_u8, 0x5F_u8, 0x5F_u8,
    0x5F_u8, 0x5F_u8, 0x5F_u8, 0x5F_u8, 0x5F_u8, 0x5F_u8, 0x5F_u8, 0x5F_u8, 0x5F_u8, 0x5F_u8, 0x5F_u8, 0x5F_u8, 0x5F_u8, 0x5F_u8, 0x5F_u8, 0x5F_u8,
    # 128: 0x21 (+33)
    0x21_u8, 0x21_u8, 0x21_u8, 0x21_u8, 0x21_u8, 0x21_u8, 0x21_u8, 0x21_u8, 0x21_u8, 0x21_u8, 0x21_u8, 0x21_u8, 0x21_u8, 0x21_u8, 0x21_u8, 0x21_u8,
    0x21_u8, 0x21_u8, 0x21_u8, 0x21_u8, 0x21_u8, 0x21_u8, 0x21_u8, 0x21_u8, 0x21_u8, 0x21_u8, 0x21_u8, 0x21_u8, 0x21_u8, 0x21_u8, 0x21_u8, 0x21_u8,
  ]

  # Contiguous 5 x 32B = 160B shared decode constants (single base GPR):
  #   0:   0x0F repeated x32
  #   32:  MADD1 = 0x0140_0140
  #   64:  MADD2 = 0x0001_1000
  #   96:  DEC_PACK_SHUF_32
  #   128: DEC_PERMD_32 = [0, 1, 2, 4, 5, 6, 3, 7] (u32 LE)
  private DEC_CONSTS_32 = StaticArray[
    # 0: 0x0F
    0x0F_u8, 0x0F_u8, 0x0F_u8, 0x0F_u8, 0x0F_u8, 0x0F_u8, 0x0F_u8, 0x0F_u8, 0x0F_u8, 0x0F_u8, 0x0F_u8, 0x0F_u8, 0x0F_u8, 0x0F_u8, 0x0F_u8, 0x0F_u8,
    0x0F_u8, 0x0F_u8, 0x0F_u8, 0x0F_u8, 0x0F_u8, 0x0F_u8, 0x0F_u8, 0x0F_u8, 0x0F_u8, 0x0F_u8, 0x0F_u8, 0x0F_u8, 0x0F_u8, 0x0F_u8, 0x0F_u8, 0x0F_u8,
    # 32: MADD1 = 0x0140_0140
    0x40_u8, 0x01_u8, 0x40_u8, 0x01_u8, 0x40_u8, 0x01_u8, 0x40_u8, 0x01_u8, 0x40_u8, 0x01_u8, 0x40_u8, 0x01_u8, 0x40_u8, 0x01_u8, 0x40_u8, 0x01_u8,
    0x40_u8, 0x01_u8, 0x40_u8, 0x01_u8, 0x40_u8, 0x01_u8, 0x40_u8, 0x01_u8, 0x40_u8, 0x01_u8, 0x40_u8, 0x01_u8, 0x40_u8, 0x01_u8, 0x40_u8, 0x01_u8,
    # 64: MADD2 = 0x0001_1000
    0x00_u8, 0x10_u8, 0x01_u8, 0x00_u8, 0x00_u8, 0x10_u8, 0x01_u8, 0x00_u8, 0x00_u8, 0x10_u8, 0x01_u8, 0x00_u8, 0x00_u8, 0x10_u8, 0x01_u8, 0x00_u8,
    0x00_u8, 0x10_u8, 0x01_u8, 0x00_u8, 0x00_u8, 0x10_u8, 0x01_u8, 0x00_u8, 0x00_u8, 0x10_u8, 0x01_u8, 0x00_u8, 0x00_u8, 0x10_u8, 0x01_u8, 0x00_u8,
    # 96: DEC_PACK_SHUF_32
    2_u8, 1_u8, 0_u8, 6_u8, 5_u8, 4_u8, 10_u8, 9_u8, 8_u8, 14_u8, 13_u8, 12_u8, 0x80_u8, 0x80_u8, 0x80_u8, 0x80_u8,
    2_u8, 1_u8, 0_u8, 6_u8, 5_u8, 4_u8, 10_u8, 9_u8, 8_u8, 14_u8, 13_u8, 12_u8, 0x80_u8, 0x80_u8, 0x80_u8, 0x80_u8,
    # 128: DEC_PERMD_32 = [0, 1, 2, 4, 5, 6, 3, 7]
    0_u8, 0_u8, 0_u8, 0_u8, 1_u8, 0_u8, 0_u8, 0_u8, 2_u8, 0_u8, 0_u8, 0_u8, 4_u8, 0_u8, 0_u8, 0_u8,
    5_u8, 0_u8, 0_u8, 0_u8, 6_u8, 0_u8, 0_u8, 0_u8, 3_u8, 0_u8, 0_u8, 0_u8, 7_u8, 0_u8, 0_u8, 0_u8,
  ]
end

# x86-64 Base64 kernels in SSE2/ (tiers 1–2, SSE2 and SSE41).
# Split from src/SIMD/backends/x86/Base64.cr by tools/x86-backend-layout.cr.
# See "Backend Directory Layout" in docs/ARCHITECTURE.md.
module SIMD::X86::OldBase64
  # =========================================================================
  # SSSE3 encode (12B -> 16B, guard src_idx + 16 <= src_len, no over-read)
  # =========================================================================

  @[TargetFeature("+ssse3")]
  def self.encode_ssse3(dst : Pointer(UInt8), src : Pointer(UInt8), src_len : Int32, urlsafe : Bool) : Tuple(Int32, Int32)
    return {0, 0} if src_len < 16
    limit = (src_len - 16).to_i64
    lut_ptr = urlsafe ? ENC_LUT_URL_32.to_unsafe : ENC_LUT_STD_32.to_unsafe
    consts_ptr = ENC_CONSTS_32.to_unsafe
    s_idx = 0_i64
    d_idx = 0_i64
    asm("xorq $0, $0
         xorq $1, $1
         movdqu ($5), %xmm2
         movdqu ($4), %xmm3
         movdqu 32($5), %xmm4
         movdqu 64($5), %xmm5
         movdqu 96($5), %xmm6
         movdqu 128($5), %xmm7
         movdqu 160($5), %xmm8
         movdqu 192($5), %xmm9
         movdqu 224($5), %xmm10
         1:
         movdqu ($3, $0), %xmm0
         pshufb %xmm2, %xmm0
         movdqa %xmm0, %xmm1
         pand %xmm4, %xmm1
         pmulhuw %xmm5, %xmm1
         pand %xmm6, %xmm0
         pmullw %xmm7, %xmm0
         por %xmm1, %xmm0
         movdqa %xmm0, %xmm1
         psubusb %xmm8, %xmm1
         movdqa %xmm9, %xmm11
         pcmpgtb %xmm0, %xmm11
         pand %xmm10, %xmm11
         por %xmm11, %xmm1
         movdqa %xmm3, %xmm11
         pshufb %xmm1, %xmm11
         paddb %xmm11, %xmm0
         movdqu %xmm0, ($2, $1)
         addq $$12, $0
         addq $$16, $1
         cmpq $6, $0
         jle 1b"
            : "=&r"(s_idx), "=&r"(d_idx)
            : "r"(dst), "r"(src), "r"(lut_ptr), "r"(consts_ptr), "r"(limit)
            : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7",
              "xmm8", "xmm9", "xmm10", "xmm11", "cc", "memory" : "volatile")
    {s_idx.to_i32, d_idx.to_i32}
  end

  # =========================================================================
  # SSSE3 decode (16B -> 12B, 12B stored with movq + psrldq + movd)
  # =========================================================================

  @[TargetFeature("+ssse3")]
  def self.decode_ssse3(dst : Pointer(UInt8), src : Pointer(UInt8), full_body_len : Int32, urlsafe : Bool) : Tuple(Int32, Int32, Bool)
    return {0, 0, true} if full_body_len < 16
    limit = (full_body_len - 16).to_i64
    tables_ptr = urlsafe ? DEC_URL_TABLES.to_unsafe : DEC_STD_TABLES.to_unsafe
    consts_ptr = DEC_CONSTS_32.to_unsafe
    s_idx = 0_i64
    d_idx = 0_i64
    err = 0_i32
    asm("xorq $0, $0
         xorq $1, $1
         xorl $2, $2
         movdqu ($5), %xmm3
         movdqu 32($5), %xmm4
         movdqu 64($5), %xmm5
         movdqu 96($5), %xmm10
         movdqu 128($5), %xmm11
         movdqu ($6), %xmm6
         movdqu 32($6), %xmm7
         movdqu 64($6), %xmm8
         movdqu 96($6), %xmm9
         pxor %xmm15, %xmm15
         1:
         movdqu ($4, $0), %xmm0
         movdqa %xmm0, %xmm1
         pand %xmm6, %xmm1
         movdqa %xmm0, %xmm2
         psrld $$4, %xmm2
         pand %xmm6, %xmm2
         movdqa %xmm3, %xmm12
         pshufb %xmm1, %xmm12
         movdqa %xmm4, %xmm13
         pshufb %xmm2, %xmm13
         pand %xmm13, %xmm12
         pcmpeqb %xmm15, %xmm12
         pmovmskb %xmm12, %eax
         cmpl $$0xFFFF, %eax
         jne 2f
         movdqa %xmm5, %xmm12
         pshufb %xmm2, %xmm12
         movdqa %xmm0, %xmm13
         pcmpeqb %xmm10, %xmm13
         pand %xmm11, %xmm13
         paddb %xmm13, %xmm12
         paddb %xmm12, %xmm0
         pmaddubsw %xmm7, %xmm0
         pmaddwd %xmm8, %xmm0
         pshufb %xmm9, %xmm0
         movq %xmm0, ($3, $1)
         psrldq $$8, %xmm0
         movd %xmm0, 8($3, $1)
         addq $$16, $0
         addq $$12, $1
         cmpq $7, $0
         jle 1b
         jmp 3f
         2:
         movl $$1, $2
         3:"
            : "=&r"(s_idx), "=&r"(d_idx), "=&r"(err)
            : "r"(dst), "r"(src), "r"(tables_ptr), "r"(consts_ptr), "r"(limit)
            : "rax", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7",
              "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm15", "cc", "memory" : "volatile")
    {s_idx.to_i32, d_idx.to_i32, err == 0}
  end
end

# x86-64 Base64 kernels in AVX2/.
# Split from src/SIMD/backends/x86/Base64.cr by tools/x86-backend-layout.cr.
# See "Backend Directory Layout" in docs/ARCHITECTURE.md.
module SIMD::X86::OldBase64
  # =========================================================================
  # AVX2 encode (24B -> 32B, two 16B loads under src_idx + 28 <= src_len)
  # =========================================================================

  @[TargetFeature("+avx2")]
  def self.encode_avx2(dst : Pointer(UInt8), src : Pointer(UInt8), src_len : Int32, urlsafe : Bool) : Tuple(Int32, Int32)
    return {0, 0} if src_len < 28
    limit = (src_len - 28).to_i64
    lut_ptr = urlsafe ? ENC_LUT_URL_32.to_unsafe : ENC_LUT_STD_32.to_unsafe
    consts_ptr = ENC_CONSTS_32.to_unsafe
    s_idx = 0_i64
    d_idx = 0_i64
    asm("xorq $0, $0
         xorq $1, $1
         vmovdqu ($5), %ymm2
         vmovdqu ($4), %ymm3
         vmovdqu 32($5), %ymm4
         vmovdqu 64($5), %ymm5
         vmovdqu 96($5), %ymm6
         vmovdqu 128($5), %ymm7
         vmovdqu 160($5), %ymm8
         vmovdqu 192($5), %ymm9
         vmovdqu 224($5), %ymm10
         1:
         vmovdqu ($3, $0), %xmm0
         vmovdqu 12($3, $0), %xmm1
         vinserti128 $$1, %xmm1, %ymm0, %ymm0
         vpshufb %ymm2, %ymm0, %ymm0
         vpand %ymm4, %ymm0, %ymm1
         vpmulhuw %ymm5, %ymm1, %ymm1
         vpand %ymm6, %ymm0, %ymm0
         vpmullw %ymm7, %ymm0, %ymm0
         vpor %ymm1, %ymm0, %ymm0
         vpsubusb %ymm8, %ymm0, %ymm1
         vpcmpgtb %ymm0, %ymm9, %ymm11
         vpand %ymm10, %ymm11, %ymm11
         vpor %ymm11, %ymm1, %ymm1
         vpshufb %ymm1, %ymm3, %ymm1
         vpaddb %ymm1, %ymm0, %ymm0
         vmovdqu %ymm0, ($2, $1)
         addq $$24, $0
         addq $$32, $1
         cmpq $6, $0
         jle 1b
         vzeroupper"
            : "=&r"(s_idx), "=&r"(d_idx)
            : "r"(dst), "r"(src), "r"(lut_ptr), "r"(consts_ptr), "r"(limit)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
    {s_idx.to_i32, d_idx.to_i32}
  end

  # =========================================================================
  # AVX2 decode (32B -> 24B, 24B stored as 16B + 8B, nothing written past it)
  # =========================================================================

  @[TargetFeature("+avx2")]
  def self.decode_avx2(dst : Pointer(UInt8), src : Pointer(UInt8), full_body_len : Int32, urlsafe : Bool) : Tuple(Int32, Int32, Bool)
    return {0, 0, true} if full_body_len < 32
    limit = (full_body_len - 32).to_i64
    tables_ptr = urlsafe ? DEC_URL_TABLES.to_unsafe : DEC_STD_TABLES.to_unsafe
    consts_ptr = DEC_CONSTS_32.to_unsafe
    s_idx = 0_i64
    d_idx = 0_i64
    err = 0_i32
    asm("xorq $0, $0
         xorq $1, $1
         xorl $2, $2
         vmovdqu ($5), %ymm3
         vmovdqu 32($5), %ymm4
         vmovdqu 64($5), %ymm5
         vmovdqu 96($5), %ymm11
         vmovdqu 128($5), %ymm12
         vmovdqu ($6), %ymm6
         vmovdqu 32($6), %ymm7
         vmovdqu 64($6), %ymm8
         vmovdqu 96($6), %ymm9
         vmovdqu 128($6), %ymm10
         1:
         vmovdqu ($4, $0), %ymm0
         vpand %ymm6, %ymm0, %ymm1
         vpsrld $$4, %ymm0, %ymm2
         vpand %ymm6, %ymm2, %ymm2
         vpshufb %ymm1, %ymm3, %ymm13
         vpshufb %ymm2, %ymm4, %ymm14
         vptest %ymm13, %ymm14
         jnz 2f
         vpshufb %ymm2, %ymm5, %ymm13
         vpcmpeqb %ymm11, %ymm0, %ymm14
         vpand %ymm12, %ymm14, %ymm14
         vpaddb %ymm14, %ymm13, %ymm13
         vpaddb %ymm13, %ymm0, %ymm0
         vpmaddubsw %ymm7, %ymm0, %ymm0
         vpmaddwd %ymm8, %ymm0, %ymm0
         vpshufb %ymm9, %ymm0, %ymm0
         vpermd %ymm0, %ymm10, %ymm0
         vmovdqu %xmm0, ($3, $1)
         vextracti128 $$1, %ymm0, %xmm1
         vmovq %xmm1, 16($3, $1)
         addq $$32, $0
         addq $$24, $1
         cmpq $7, $0
         jle 1b
         jmp 3f
         2:
         movl $$1, $2
         3:
         vzeroupper"
            : "=&r"(s_idx), "=&r"(d_idx), "=&r"(err)
            : "r"(dst), "r"(src), "r"(tables_ptr), "r"(consts_ptr), "r"(limit)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
    {s_idx.to_i32, d_idx.to_i32, err == 0}
  end
end

# x86-64 Base64 kernels in AVX-512/.
# Split from src/SIMD/backends/x86/Base64.cr by tools/x86-backend-layout.cr.
# See "Backend Directory Layout" in docs/ARCHITECTURE.md.
module SIMD::X86::OldBase64
  # =========================================================================
  # AVX-512VBMI encode (48B -> 64B, exact masked load, single vpermb lookup)
  # =========================================================================

  @[TargetFeature("+avx512f,+avx512bw,+avx512vl,+avx512vbmi")]
  def self.encode_avx512vbmi(dst : Pointer(UInt8), src : Pointer(UInt8), src_len : Int32, urlsafe : Bool) : Tuple(Int32, Int32)
    return {0, 0} if src_len < 48
    limit = (src_len - 48).to_i64
    alpha_ptr = urlsafe ? URL_ALPHABET.to_unsafe : STD_ALPHABET.to_unsafe
    shuf_ptr = AVX512_ENC_SHUF.to_unsafe
    s_idx = 0_i64
    d_idx = 0_i64
    asm("xorq $0, $0
         xorq $1, $1
         movabsq $$0x0000FFFFFFFFFFFF, %rax
         kmovq %rax, %k1
         vmovdqu8 ($5), %zmm7
         vmovdqu8 ($4), %zmm6
         movl $$0x0FC0FC00, %eax
         vpbroadcastd %eax, %zmm2
         movl $$0x04000040, %eax
         vpbroadcastd %eax, %zmm3
         movl $$0x003F03F0, %eax
         vpbroadcastd %eax, %zmm4
         movl $$0x01000010, %eax
         vpbroadcastd %eax, %zmm5
         1:
         vmovdqu8 ($3, $0), %zmm0{%k1}{z}
         vpermb %zmm0, %zmm7, %zmm0
         vpandd %zmm2, %zmm0, %zmm1
         vpmulhuw %zmm3, %zmm1, %zmm1
         vpandd %zmm4, %zmm0, %zmm0
         vpmullw %zmm5, %zmm0, %zmm0
         vpord %zmm1, %zmm0, %zmm0
         vpermb %zmm6, %zmm0, %zmm0
         vmovdqu8 %zmm0, ($2, $1)
         addq $$48, $0
         addq $$64, $1
         cmpq $6, $0
         jle 1b
         vzeroupper"
            : "=&r"(s_idx), "=&r"(d_idx)
            : "r"(dst), "r"(src), "r"(alpha_ptr), "r"(shuf_ptr), "r"(limit)
            : "rax", "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "k1", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
    {s_idx.to_i32, d_idx.to_i32}
  end

  # =========================================================================
  # AVX-512VBMI decode (64B -> 48B, vpermi2b + raw bit-7 OR + masked store)
  # =========================================================================

  @[TargetFeature("+avx512f,+avx512bw,+avx512vl,+avx512vbmi")]
  def self.decode_avx512vbmi(dst : Pointer(UInt8), src : Pointer(UInt8), full_body_len : Int32, urlsafe : Bool) : Tuple(Int32, Int32, Bool)
    return {0, 0, true} if full_body_len < 64
    limit = (full_body_len - 64).to_i64
    lo_ptr = urlsafe ? DEC_LUT_URL_LO.to_unsafe : DEC_LUT_STD_LO.to_unsafe
    hi_ptr = urlsafe ? DEC_LUT_URL_HI.to_unsafe : DEC_LUT_STD_HI.to_unsafe
    pack_ptr = AVX512_DEC_PACK.to_unsafe
    s_idx = 0_i64
    d_idx = 0_i64
    err = 0_i32
    asm("xorq $0, $0
         xorq $1, $1
         xorl $2, $2
         movabsq $$0x0000FFFFFFFFFFFF, %rax
         kmovq %rax, %k1
         vmovdqu8 ($5), %zmm3
         vmovdqu8 ($6), %zmm4
         vmovdqu8 ($7), %zmm5
         movl $$0x01400140, %eax
         vpbroadcastd %eax, %zmm6
         movl $$0x00011000, %eax
         vpbroadcastd %eax, %zmm7
         1:
         vmovdqu8 ($4, $0), %zmm0
         vmovdqa64 %zmm0, %zmm1
         vpermi2b %zmm4, %zmm3, %zmm1
         vporq %zmm0, %zmm1, %zmm2
         vpmovb2m %zmm2, %k2
         kortestq %k2, %k2
         jnz 2f
         vpmaddubsw %zmm6, %zmm1, %zmm1
         vpmaddwd %zmm7, %zmm1, %zmm1
         vpermb %zmm1, %zmm5, %zmm1
         vmovdqu8 %zmm1, ($3, $1){%k1}
         addq $$64, $0
         addq $$48, $1
         cmpq $8, $0
         jle 1b
         jmp 3f
         2:
         movl $$1, $2
         3:
         vzeroupper"
            : "=&r"(s_idx), "=&r"(d_idx), "=&r"(err)
            : "r"(dst), "r"(src), "r"(lo_ptr), "r"(hi_ptr), "r"(pack_ptr), "r"(limit)
            : "rax", "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "k1", "k2", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
    {s_idx.to_i32, d_idx.to_i32, err == 0}
  end
end
