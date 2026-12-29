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
