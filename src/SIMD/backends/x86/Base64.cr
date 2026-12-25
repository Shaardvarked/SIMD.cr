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
