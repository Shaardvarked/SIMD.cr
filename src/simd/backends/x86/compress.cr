# Track 2 Wave 4: x86-64 branchless stream compaction (compress) and expansion (expand).
#
# Enforces:
# - Zen 4 rule: NEVER emit memory-destination vpcompress{b,w,d,q} or vcompress{ps,pd}.
#   Always reg-to-reg vpcompress* %zmm0, %zmm1{%k1}{z} + plain or masked vmovdqu*.
# - R8: safe_dst_limit is bounded by `selected` (NOT dst.size), keeping dst[selected...] untouched.
# - R9: BMI2+AVX2 8-bit compress uses exact AT&T pdepq/imulq/pextq operand order with zero LUT.
# - R13: Exact AVX-512 @[TargetFeature], safe k_out = n == 0 ? 0 : (~0_u64 >> (64 - n)),
#   "k1"/"k2" clobbers, and vzeroupper at the end of every AVX2/AVX-512 asm block.
# - R14: All shuffle LUTs are module-level private StaticArray constants passed via .to_unsafe.
# - R15: Mask and tight-fit src loads never read past buffer bounds.
module SIMD::X86::Compress
  # --- Compile-time StaticArray LUT generators (R14: zero runtime allocation) ---

  private macro build_lut_popcnt_8
    StaticArray[
      {% for m in 0...256 %}
        {% c = 0 %}
        {% for b in 0...8 %}
          {% if (m & (1 << b)) != 0 %}{% c += 1 %}{% end %}
        {% end %}
        {{c}}_u8,
      {% end %}
    ]
  end

  private macro build_lut_compress_8
    StaticArray[
      {% for m in 0...256 %}
        {% rank = 0 %}
        {% for b in 0...8 %}
          {% if (m & (1 << b)) != 0 %}
            {{b}}_u8,
            {% rank += 1 %}
          {% end %}
        {% end %}
        {% for _ in rank...8 %}
          0x80_u8,
        {% end %}
      {% end %}
    ]
  end

  private macro build_lut_expand_8
    StaticArray[
      {% for m in 0...256 %}
        {% rank = 0 %}
        {% for b in 0...8 %}
          {% if (m & (1 << b)) != 0 %}
            {{rank}}_u8,
            {% rank += 1 %}
          {% else %}
            0x80_u8,
          {% end %}
        {% end %}
      {% end %}
    ]
  end

  private macro build_lut_compress_16
    StaticArray[
      {% for m in 0...256 %}
        {% rank = 0 %}
        {% for b in 0...8 %}
          {% if (m & (1 << b)) != 0 %}
            {{b * 2}}_u8, {{b * 2 + 1}}_u8,
            {% rank += 1 %}
          {% end %}
        {% end %}
        {% for _ in rank...8 %}
          0x80_u8, 0x80_u8,
        {% end %}
      {% end %}
    ]
  end

  private macro build_lut_expand_16
    StaticArray[
      {% for m in 0...256 %}
        {% rank = 0 %}
        {% for b in 0...8 %}
          {% if (m & (1 << b)) != 0 %}
            {{rank * 2}}_u8, {{rank * 2 + 1}}_u8,
            {% rank += 1 %}
          {% else %}
            0x80_u8, 0x80_u8,
          {% end %}
        {% end %}
      {% end %}
    ]
  end

  private macro build_lut_compress_32_avx2
    StaticArray[
      {% for m in 0...256 %}
        {% rank = 0 %}
        {% for b in 0...8 %}
          {% if (m & (1 << b)) != 0 %}
            {{b}}_u8,
            {% rank += 1 %}
          {% end %}
        {% end %}
        {% for _ in rank...8 %}
          0_u8,
        {% end %}
      {% end %}
    ]
  end

  private macro build_lut_expand_32_avx2
    StaticArray[
      {% for m in 0...256 %}
        {% rank = 0 %}
        {% for b in 0...8 %}
          {% if (m & (1 << b)) != 0 %}
            {{rank}}_u8,
            {% rank += 1 %}
          {% else %}
            0_u8,
          {% end %}
        {% end %}
      {% end %}
    ]
  end

  private macro build_lut_expand_32_mask_avx2
    StaticArray[
      {% for m in 0...256 %}
        {% for b in 0...8 %}
          {% if (m & (1 << b)) != 0 %}
            0xff_u8,
          {% else %}
            0x00_u8,
          {% end %}
        {% end %}
      {% end %}
    ]
  end

  private macro build_lut_compress_64_avx2
    StaticArray[
      {% for m in 0...16 %}
        {% rank = 0 %}
        {% for b in 0...4 %}
          {% if (m & (1 << b)) != 0 %}
            {{b * 2}}_u32, {{b * 2 + 1}}_u32,
            {% rank += 1 %}
          {% end %}
        {% end %}
        {% for _ in rank...4 %}
          0_u32, 0_u32,
        {% end %}
      {% end %}
    ]
  end

  private macro build_lut_expand_64_avx2
    StaticArray[
      {% for m in 0...16 %}
        {% rank = 0 %}
        {% for b in 0...4 %}
          {% if (m & (1 << b)) != 0 %}
            {{rank * 2}}_u32, {{rank * 2 + 1}}_u32,
            {% rank += 1 %}
          {% else %}
            0_u32, 0_u32,
          {% end %}
        {% end %}
      {% end %}
    ]
  end

  private macro build_lut_expand_64_mask_avx2
    StaticArray[
      {% for m in 0...16 %}
        {% for b in 0...4 %}
          {% if (m & (1 << b)) != 0 %}
            0xffffffff_u32, 0xffffffff_u32,
          {% else %}
            0_u32, 0_u32,
          {% end %}
        {% end %}
      {% end %}
    ]
  end

  private macro build_lut_compress_32_ssse3
    StaticArray[
      {% for m in 0...16 %}
        {% rank = 0 %}
        {% for b in 0...4 %}
          {% if (m & (1 << b)) != 0 %}
            {{b * 4}}_u8, {{b * 4 + 1}}_u8, {{b * 4 + 2}}_u8, {{b * 4 + 3}}_u8,
            {% rank += 1 %}
          {% end %}
        {% end %}
        {% for _ in rank...4 %}
          0x80_u8, 0x80_u8, 0x80_u8, 0x80_u8,
        {% end %}
      {% end %}
    ]
  end

  private macro build_lut_expand_32_ssse3
    StaticArray[
      {% for m in 0...16 %}
        {% rank = 0 %}
        {% for b in 0...4 %}
          {% if (m & (1 << b)) != 0 %}
            {{rank * 4}}_u8, {{rank * 4 + 1}}_u8, {{rank * 4 + 2}}_u8, {{rank * 4 + 3}}_u8,
            {% rank += 1 %}
          {% else %}
            0x80_u8, 0x80_u8, 0x80_u8, 0x80_u8,
          {% end %}
        {% end %}
      {% end %}
    ]
  end

  private macro build_lut_compress_64_ssse3
    StaticArray[
      {% for m in 0...4 %}
        {% rank = 0 %}
        {% for b in 0...2 %}
          {% if (m & (1 << b)) != 0 %}
            {{b * 8}}_u8, {{b * 8 + 1}}_u8, {{b * 8 + 2}}_u8, {{b * 8 + 3}}_u8,
            {{b * 8 + 4}}_u8, {{b * 8 + 5}}_u8, {{b * 8 + 6}}_u8, {{b * 8 + 7}}_u8,
            {% rank += 1 %}
          {% end %}
        {% end %}
        {% for _ in rank...2 %}
          0x80_u8, 0x80_u8, 0x80_u8, 0x80_u8, 0x80_u8, 0x80_u8, 0x80_u8, 0x80_u8,
        {% end %}
      {% end %}
    ]
  end

  private macro build_lut_expand_64_ssse3
    StaticArray[
      {% for m in 0...4 %}
        {% rank = 0 %}
        {% for b in 0...2 %}
          {% if (m & (1 << b)) != 0 %}
            {{rank * 8}}_u8, {{rank * 8 + 1}}_u8, {{rank * 8 + 2}}_u8, {{rank * 8 + 3}}_u8,
            {{rank * 8 + 4}}_u8, {{rank * 8 + 5}}_u8, {{rank * 8 + 6}}_u8, {{rank * 8 + 7}}_u8,
            {% rank += 1 %}
          {% else %}
            0x80_u8, 0x80_u8, 0x80_u8, 0x80_u8, 0x80_u8, 0x80_u8, 0x80_u8, 0x80_u8,
          {% end %}
        {% end %}
      {% end %}
    ]
  end

  private LUT_POPCNT_8            = build_lut_popcnt_8
  private LUT_COMPRESS_8          = build_lut_compress_8
  private LUT_EXPAND_8            = build_lut_expand_8
  private LUT_COMPRESS_16         = build_lut_compress_16
  private LUT_EXPAND_16           = build_lut_expand_16
  private LUT_COMPRESS_32_AVX2    = build_lut_compress_32_avx2
  private LUT_EXPAND_32_AVX2      = build_lut_expand_32_avx2
  private LUT_EXPAND_32_MASK_AVX2 = build_lut_expand_32_mask_avx2
  private LUT_COMPRESS_64_AVX2    = build_lut_compress_64_avx2
  private LUT_EXPAND_64_AVX2      = build_lut_expand_64_avx2
  private LUT_EXPAND_64_MASK_AVX2 = build_lut_expand_64_mask_avx2
  private LUT_COMPRESS_32_SSSE3   = build_lut_compress_32_ssse3
  private LUT_EXPAND_32_SSSE3     = build_lut_expand_32_ssse3
  private LUT_COMPRESS_64_SSSE3   = build_lut_compress_64_ssse3
  private LUT_EXPAND_64_SSSE3     = build_lut_expand_64_ssse3
end
