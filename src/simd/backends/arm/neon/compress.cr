# Track 2 Wave 4: AArch64 NEON branchless stream compaction (compress) and expansion (expand).
#
# Enforces:
# - R8: safe_dst_limit is bounded by `selected` (NOT dst.size), keeping dst[selected...] untouched.
# - R14: All shuffle LUTs are module-level private StaticArray constants passed via .to_unsafe.
# - R15: Mask and tight-fit src loads never read past buffer bounds.
module SIMD::ARM::NEONCompress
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
          0xff_u8,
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
            0xff_u8,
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
          0xff_u8, 0xff_u8,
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
            0xff_u8, 0xff_u8,
          {% end %}
        {% end %}
      {% end %}
    ]
  end

  private macro build_lut_compress_32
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
          0xff_u8, 0xff_u8, 0xff_u8, 0xff_u8,
        {% end %}
      {% end %}
    ]
  end

  private macro build_lut_expand_32
    StaticArray[
      {% for m in 0...16 %}
        {% rank = 0 %}
        {% for b in 0...4 %}
          {% if (m & (1 << b)) != 0 %}
            {{rank * 4}}_u8, {{rank * 4 + 1}}_u8, {{rank * 4 + 2}}_u8, {{rank * 4 + 3}}_u8,
            {% rank += 1 %}
          {% else %}
            0xff_u8, 0xff_u8, 0xff_u8, 0xff_u8,
          {% end %}
        {% end %}
      {% end %}
    ]
  end

  private macro build_lut_expand_64
    StaticArray[
      {% for m in 0...4 %}
        {% rank = 0 %}
        {% for b in 0...2 %}
          {% if (m & (1 << b)) != 0 %}
            {{rank * 8}}_u8, {{rank * 8 + 1}}_u8, {{rank * 8 + 2}}_u8, {{rank * 8 + 3}}_u8,
            {{rank * 8 + 4}}_u8, {{rank * 8 + 5}}_u8, {{rank * 8 + 6}}_u8, {{rank * 8 + 7}}_u8,
            {% rank += 1 %}
          {% else %}
            0xff_u8, 0xff_u8, 0xff_u8, 0xff_u8, 0xff_u8, 0xff_u8, 0xff_u8, 0xff_u8,
          {% end %}
        {% end %}
      {% end %}
    ]
  end

  private LUT_POPCNT_8    = build_lut_popcnt_8
  private LUT_COMPRESS_8  = build_lut_compress_8
  private LUT_EXPAND_8    = build_lut_expand_8
  private LUT_COMPRESS_16 = build_lut_compress_16
  private LUT_EXPAND_16   = build_lut_expand_16
  private LUT_COMPRESS_32 = build_lut_compress_32
  private LUT_EXPAND_32   = build_lut_expand_32
  private LUT_EXPAND_64   = build_lut_expand_64

  def self.compress_32(dst : Pointer(UInt32), src : Pointer(UInt32), mask : Pointer(UInt8), src_len : Int32, selected : Int32) : Int32
    vec_limit = (src_len & ~3).to_i64
    safe_dst_limit = selected >= 4 ? (selected - 4).to_i64 : -1_i64
    src_idx = 0_i64
    dst_idx = 0_i64
    if vec_limit > 0 && safe_dst_limit >= 0
      m_reg = 0_u64
      tmp_reg = 0_u64
      n_reg = 0_u64
      asm("mov $0, #0
           mov $1, #0
           1:
           cmp $1, $11
           b.gt 2f
           lsr $3, $0, #3
           ldrb ${2:w}, [$7, $3]
           tst $0, #4
           b.eq 3f
           lsr ${2:w}, ${2:w}, #4
           3:
           and ${2:w}, ${2:w}, #15
           lsl $3, $2, #4
           ldr q1, [$8, $3]
           lsl $3, $0, #2
           ldr q0, [$6, $3]
           tbl v0.16b, {v0.16b}, v1.16b
           lsl $3, $1, #2
           str q0, [$5, $3]
           ldrb ${4:w}, [$9, $2]
           add $1, $1, $4
           add $0, $0, #4
           cmp $0, $10
           b.lo 1b
           2:"
              : "=&r"(src_idx), "=&r"(dst_idx), "=&r"(m_reg), "=&r"(tmp_reg), "=&r"(n_reg)
              : "r"(dst), "r"(src), "r"(mask), "r"(LUT_COMPRESS_32.to_unsafe), "r"(LUT_POPCNT_8.to_unsafe), "r"(vec_limit), "r"(safe_dst_limit)
              : "v0", "v1", "cc", "memory" : "volatile")
    end
    i = src_idx.to_i32
    d = dst_idx.to_i32
    while i < src_len
      if (mask[i >> 3] & (1_u8 << (i & 7))) != 0
        dst[d] = src[i]
        d += 1
      end
      i += 1
    end
    d
  end

  def self.expand_32(dst : Pointer(UInt32), src : Pointer(UInt32), mask : Pointer(UInt8), dst_len : Int32, src_len : Int32) : Int32
    vec_limit = (dst_len & ~3).to_i64
    safe_src_limit = src_len >= 4 ? (src_len - 4).to_i64 : -1_i64
    dst_idx = 0_i64
    src_idx = 0_i64
    if vec_limit > 0 && safe_src_limit >= 0
      m_reg = 0_u64
      tmp_reg = 0_u64
      n_reg = 0_u64
      asm("mov $0, #0
           mov $1, #0
           1:
           cmp $1, $11
           b.gt 2f
           lsr $3, $0, #3
           ldrb ${2:w}, [$7, $3]
           tst $0, #4
           b.eq 3f
           lsr ${2:w}, ${2:w}, #4
           3:
           and ${2:w}, ${2:w}, #15
           lsl $3, $2, #4
           ldr q1, [$8, $3]
           lsl $3, $1, #2
           ldr q0, [$6, $3]
           tbl v0.16b, {v0.16b}, v1.16b
           lsl $3, $0, #2
           str q0, [$5, $3]
           ldrb ${4:w}, [$9, $2]
           add $1, $1, $4
           add $0, $0, #4
           cmp $0, $10
           b.lo 1b
           2:"
              : "=&r"(dst_idx), "=&r"(src_idx), "=&r"(m_reg), "=&r"(tmp_reg), "=&r"(n_reg)
              : "r"(dst), "r"(src), "r"(mask), "r"(LUT_EXPAND_32.to_unsafe), "r"(LUT_POPCNT_8.to_unsafe), "r"(vec_limit), "r"(safe_src_limit)
              : "v0", "v1", "cc", "memory" : "volatile")
    end
    i = dst_idx.to_i32
    s = src_idx.to_i32
    while i < dst_len
      if (mask[i >> 3] & (1_u8 << (i & 7))) != 0
        dst[i] = src[s]
        s += 1
      else
        dst[i] = 0_u32
      end
      i += 1
    end
    s
  end

  # 64-bit compress: uses ext + bsl when m == 2 (zero LUT needed for 2 lanes).
  def self.compress_64(dst : Pointer(UInt64), src : Pointer(UInt64), mask : Pointer(UInt8), src_len : Int32, selected : Int32) : Int32
    vec_limit = (src_len & ~1).to_i64
    safe_dst_limit = selected >= 2 ? (selected - 2).to_i64 : -1_i64
    src_idx = 0_i64
    dst_idx = 0_i64
    if vec_limit > 0 && safe_dst_limit >= 0
      m_reg = 0_u64
      tmp_reg = 0_u64
      n_reg = 0_u64
      asm("mov $0, #0
           mov $1, #0
           1:
           cmp $1, $10
           b.gt 2f
           lsr $3, $0, #3
           ldrb ${2:w}, [$7, $3]
           and $3, $0, #7
           lsr $2, $2, $3
           and ${2:w}, ${2:w}, #3
           lsl $3, $0, #3
           ldr q0, [$6, $3]
           ext v1.16b, v0.16b, v0.16b, #8
           cmp ${2:w}, #2
           csetm $3, eq
           dup v2.2d, $3
           bsl v2.16b, v1.16b, v0.16b
           lsl $3, $1, #3
           str q2, [$5, $3]
           ldrb ${4:w}, [$8, $2]
           add $1, $1, $4
           add $0, $0, #2
           cmp $0, $9
           b.lo 1b
           2:"
              : "=&r"(src_idx), "=&r"(dst_idx), "=&r"(m_reg), "=&r"(tmp_reg), "=&r"(n_reg)
              : "r"(dst), "r"(src), "r"(mask), "r"(LUT_POPCNT_8.to_unsafe), "r"(vec_limit), "r"(safe_dst_limit)
              : "v0", "v1", "v2", "cc", "memory" : "volatile")
    end
    i = src_idx.to_i32
    d = dst_idx.to_i32
    while i < src_len
      if (mask[i >> 3] & (1_u8 << (i & 7))) != 0
        dst[d] = src[i]
        d += 1
      end
      i += 1
    end
    d
  end

  def self.expand_64(dst : Pointer(UInt64), src : Pointer(UInt64), mask : Pointer(UInt8), dst_len : Int32, src_len : Int32) : Int32
    vec_limit = (dst_len & ~1).to_i64
    safe_src_limit = src_len >= 2 ? (src_len - 2).to_i64 : -1_i64
    dst_idx = 0_i64
    src_idx = 0_i64
    if vec_limit > 0 && safe_src_limit >= 0
      m_reg = 0_u64
      tmp_reg = 0_u64
      n_reg = 0_u64
      asm("mov $0, #0
           mov $1, #0
           1:
           cmp $1, $11
           b.gt 2f
           lsr $3, $0, #3
           ldrb ${2:w}, [$7, $3]
           and $3, $0, #7
           lsr $2, $2, $3
           and ${2:w}, ${2:w}, #3
           lsl $3, $2, #4
           ldr q1, [$8, $3]
           lsl $3, $1, #3
           ldr q0, [$6, $3]
           tbl v0.16b, {v0.16b}, v1.16b
           lsl $3, $0, #3
           str q0, [$5, $3]
           ldrb ${4:w}, [$9, $2]
           add $1, $1, $4
           add $0, $0, #2
           cmp $0, $10
           b.lo 1b
           2:"
              : "=&r"(dst_idx), "=&r"(src_idx), "=&r"(m_reg), "=&r"(tmp_reg), "=&r"(n_reg)
              : "r"(dst), "r"(src), "r"(mask), "r"(LUT_EXPAND_64.to_unsafe), "r"(LUT_POPCNT_8.to_unsafe), "r"(vec_limit), "r"(safe_src_limit)
              : "v0", "v1", "cc", "memory" : "volatile")
    end
    i = dst_idx.to_i32
    s = src_idx.to_i32
    while i < dst_len
      if (mask[i >> 3] & (1_u8 << (i & 7))) != 0
        dst[i] = src[s]
        s += 1
      else
        dst[i] = 0_u64
      end
      i += 1
    end
    s
  end

  def self.compress_16(dst : Pointer(UInt16), src : Pointer(UInt16), mask : Pointer(UInt8), src_len : Int32, selected : Int32) : Int32
    vec_limit = (src_len & ~7).to_i64
    safe_dst_limit = selected >= 8 ? (selected - 8).to_i64 : -1_i64
    src_idx = 0_i64
    dst_idx = 0_i64
    if vec_limit > 0 && safe_dst_limit >= 0
      mask_off = 0_i64
      m_reg = 0_u64
      tmp_reg = 0_u64
      n_reg = 0_u64
      asm("mov $0, #0
           mov $1, #0
           mov $2, #0
           1:
           cmp $1, $12
           b.gt 2f
           ldrb ${3:w}, [$8, $2]
           lsl $4, $3, #4
           ldr q1, [$9, $4]
           lsl $4, $0, #1
           ldr q0, [$7, $4]
           tbl v0.16b, {v0.16b}, v1.16b
           lsl $4, $1, #1
           str q0, [$6, $4]
           ldrb ${5:w}, [$10, $3]
           add $1, $1, $5
           add $0, $0, #8
           add $2, $2, #1
           cmp $0, $11
           b.lo 1b
           2:"
              : "=&r"(src_idx), "=&r"(dst_idx), "=&r"(mask_off), "=&r"(m_reg), "=&r"(tmp_reg), "=&r"(n_reg)
              : "r"(dst), "r"(src), "r"(mask), "r"(LUT_COMPRESS_16.to_unsafe), "r"(LUT_POPCNT_8.to_unsafe), "r"(vec_limit), "r"(safe_dst_limit)
              : "v0", "v1", "cc", "memory" : "volatile")
    end
    i = src_idx.to_i32
    d = dst_idx.to_i32
    while i < src_len
      if (mask[i >> 3] & (1_u8 << (i & 7))) != 0
        dst[d] = src[i]
        d += 1
      end
      i += 1
    end
    d
  end

  def self.expand_16(dst : Pointer(UInt16), src : Pointer(UInt16), mask : Pointer(UInt8), dst_len : Int32, src_len : Int32) : Int32
    vec_limit = (dst_len & ~7).to_i64
    safe_src_limit = src_len >= 8 ? (src_len - 8).to_i64 : -1_i64
    dst_idx = 0_i64
    src_idx = 0_i64
    if vec_limit > 0 && safe_src_limit >= 0
      mask_off = 0_i64
      m_reg = 0_u64
      tmp_reg = 0_u64
      n_reg = 0_u64
      asm("mov $0, #0
           mov $1, #0
           mov $2, #0
           1:
           cmp $1, $12
           b.gt 2f
           ldrb ${3:w}, [$8, $2]
           lsl $4, $3, #4
           ldr q1, [$9, $4]
           lsl $4, $1, #1
           ldr q0, [$7, $4]
           tbl v0.16b, {v0.16b}, v1.16b
           lsl $4, $0, #1
           str q0, [$6, $4]
           ldrb ${5:w}, [$10, $3]
           add $1, $1, $5
           add $0, $0, #8
           add $2, $2, #1
           cmp $0, $11
           b.lo 1b
           2:"
              : "=&r"(dst_idx), "=&r"(src_idx), "=&r"(mask_off), "=&r"(m_reg), "=&r"(tmp_reg), "=&r"(n_reg)
              : "r"(dst), "r"(src), "r"(mask), "r"(LUT_EXPAND_16.to_unsafe), "r"(LUT_POPCNT_8.to_unsafe), "r"(vec_limit), "r"(safe_src_limit)
              : "v0", "v1", "cc", "memory" : "volatile")
    end
    i = dst_idx.to_i32
    s = src_idx.to_i32
    while i < dst_len
      if (mask[i >> 3] & (1_u8 << (i & 7))) != 0
        dst[i] = src[s]
        s += 1
      else
        dst[i] = 0_u16
      end
      i += 1
    end
    s
  end

  def self.compress_8(dst : Pointer(UInt8), src : Pointer(UInt8), mask : Pointer(UInt8), src_len : Int32, selected : Int32) : Int32
    vec_limit = (src_len & ~7).to_i64
    safe_dst_limit = selected >= 8 ? (selected - 8).to_i64 : -1_i64
    src_idx = 0_i64
    dst_idx = 0_i64
    if vec_limit > 0 && safe_dst_limit >= 0
      mask_off = 0_i64
      m_reg = 0_u64
      tmp_reg = 0_u64
      n_reg = 0_u64
      asm("mov $0, #0
           mov $1, #0
           mov $2, #0
           1:
           cmp $1, $12
           b.gt 2f
           ldrb ${3:w}, [$8, $2]
           lsl $4, $3, #3
           ldr d1, [$9, $4]
           ldr d0, [$7, $0]
           tbl v0.8b, {v0.16b}, v1.8b
           str d0, [$6, $1]
           ldrb ${5:w}, [$10, $3]
           add $1, $1, $5
           add $0, $0, #8
           add $2, $2, #1
           cmp $0, $11
           b.lo 1b
           2:"
              : "=&r"(src_idx), "=&r"(dst_idx), "=&r"(mask_off), "=&r"(m_reg), "=&r"(tmp_reg), "=&r"(n_reg)
              : "r"(dst), "r"(src), "r"(mask), "r"(LUT_COMPRESS_8.to_unsafe), "r"(LUT_POPCNT_8.to_unsafe), "r"(vec_limit), "r"(safe_dst_limit)
              : "v0", "v1", "cc", "memory" : "volatile")
    end
    i = src_idx.to_i32
    d = dst_idx.to_i32
    while i < src_len
      if (mask[i >> 3] & (1_u8 << (i & 7))) != 0
        dst[d] = src[i]
        d += 1
      end
      i += 1
    end
    d
  end

  def self.expand_8(dst : Pointer(UInt8), src : Pointer(UInt8), mask : Pointer(UInt8), dst_len : Int32, src_len : Int32) : Int32
    vec_limit = (dst_len & ~7).to_i64
    safe_src_limit = src_len >= 8 ? (src_len - 8).to_i64 : -1_i64
    dst_idx = 0_i64
    src_idx = 0_i64
    if vec_limit > 0 && safe_src_limit >= 0
      mask_off = 0_i64
      m_reg = 0_u64
      tmp_reg = 0_u64
      n_reg = 0_u64
      asm("mov $0, #0
           mov $1, #0
           mov $2, #0
           1:
           cmp $1, $12
           b.gt 2f
           ldrb ${3:w}, [$8, $2]
           lsl $4, $3, #3
           ldr d1, [$9, $4]
           ldr d0, [$7, $1]
           tbl v0.8b, {v0.16b}, v1.8b
           str d0, [$6, $0]
           ldrb ${5:w}, [$10, $3]
           add $1, $1, $5
           add $0, $0, #8
           add $2, $2, #1
           cmp $0, $11
           b.lo 1b
           2:"
              : "=&r"(dst_idx), "=&r"(src_idx), "=&r"(mask_off), "=&r"(m_reg), "=&r"(tmp_reg), "=&r"(n_reg)
              : "r"(dst), "r"(src), "r"(mask), "r"(LUT_EXPAND_8.to_unsafe), "r"(LUT_POPCNT_8.to_unsafe), "r"(vec_limit), "r"(safe_src_limit)
              : "v0", "v1", "cc", "memory" : "volatile")
    end
    i = dst_idx.to_i32
    s = src_idx.to_i32
    while i < dst_len
      if (mask[i >> 3] & (1_u8 << (i & 7))) != 0
        dst[i] = src[s]
        s += 1
      else
        dst[i] = 0_u8
      end
      i += 1
    end
    s
  end
end
