# AArch64 NEON byte-set search, range search, ASCII class classification, and
# slice comparison. Every load is bounded by the input slice (guard-page safe).
module SIMD::ARM::NEON
  # 16-byte nibble-bitset LUTs for ASCII byte classes. hi_lut[8..15] == 0x00
  # ensures non-ASCII bytes (>= 0x80) never match.
  private WHITESPACE_HI_LUT = StaticArray[
    1_u8, 0_u8, 2_u8, 0_u8, 0_u8, 0_u8, 0_u8, 0_u8,
    0_u8, 0_u8, 0_u8, 0_u8, 0_u8, 0_u8, 0_u8, 0_u8,
  ]
  private WHITESPACE_LO_LUT = StaticArray[
    2_u8, 0_u8, 0_u8, 0_u8, 0_u8, 0_u8, 0_u8, 0_u8,
    0_u8, 1_u8, 1_u8, 1_u8, 1_u8, 1_u8, 0_u8, 0_u8,
  ]

  private HEX_HI_LUT = StaticArray[
    0_u8, 0_u8, 0_u8, 1_u8, 2_u8, 0_u8, 2_u8, 0_u8,
    0_u8, 0_u8, 0_u8, 0_u8, 0_u8, 0_u8, 0_u8, 0_u8,
  ]
  private HEX_LO_LUT = StaticArray[
    1_u8, 3_u8, 3_u8, 3_u8, 3_u8, 3_u8, 3_u8, 1_u8,
    1_u8, 1_u8, 0_u8, 0_u8, 0_u8, 0_u8, 0_u8, 0_u8,
  ]

  private ID_START_HI_LUT = StaticArray[
    0_u8, 0_u8, 0_u8, 0_u8, 1_u8, 6_u8, 1_u8, 2_u8,
    0_u8, 0_u8, 0_u8, 0_u8, 0_u8, 0_u8, 0_u8, 0_u8,
  ]
  private ID_START_LO_LUT = StaticArray[
    2_u8, 3_u8, 3_u8, 3_u8, 3_u8, 3_u8, 3_u8, 3_u8,
    3_u8, 3_u8, 3_u8, 1_u8, 1_u8, 1_u8, 1_u8, 5_u8,
  ]

  private ID_CONT_HI_LUT = StaticArray[
    0_u8, 0_u8, 0_u8, 8_u8, 1_u8, 6_u8, 1_u8, 2_u8,
    0_u8, 0_u8, 0_u8, 0_u8, 0_u8, 0_u8, 0_u8, 0_u8,
  ]
  private ID_CONT_LO_LUT = StaticArray[
    10_u8, 11_u8, 11_u8, 11_u8, 11_u8, 11_u8, 11_u8, 11_u8,
    11_u8, 11_u8, 3_u8, 1_u8, 1_u8, 1_u8, 1_u8, 5_u8,
  ]

  def self.first_mismatch(left : Bytes, right : Bytes) : Int32?
    return Scalar.first_mismatch(left, right) if left.size < WIDTH

    a = left.to_unsafe
    b = right.to_unsafe
    last = (left.size - WIDTH).to_i64
    match_offset = -1_i64
    bits = 0_u64
    asm("mov $0, #0
         1:
         ldr q0, [$2, $0]
         ldr q1, [$3, $0]
         cmeq v0.16b, v0.16b, v1.16b
         mvn v0.16b, v0.16b
         shrn v0.8b, v0.8h, #4
         fmov $1, d0
         cbnz $1, 2f
         cmp $0, $4
         b.hs 3f
         add $0, $0, #16
         cmp $0, $4
         csel $0, $4, $0, hi
         b 1b
         3:
         mov $0, #-1
         b 4f
         2:
         rbit $1, $1
         clz $1, $1
         add $0, $0, $1, lsr #2
         4:"
            : "=&r"(match_offset), "=&r"(bits)
            : "r"(a), "r"(b), "r"(last)
            : "v0", "v1", "cc", "memory"
            : "volatile")
    match_offset >= 0 ? match_offset.to_i32 : nil
  end

  def self.find_any2(input : Bytes, first : UInt8, second : UInt8) : Int32?
    return Scalar.find_any2(input, first, second) if input.size < WIDTH

    ptr = input.to_unsafe
    last = (input.size - WIDTH).to_i64
    v1 = first.to_u32
    v2 = second.to_u32
    match_offset = -1_i64
    bits = 0_u64
    asm("dup v1.16b, ${4:w}
         dup v2.16b, ${5:w}
         mov $0, #0
         1:
         ldr q0, [$2, $0]
         cmeq v3.16b, v0.16b, v1.16b
         cmeq v4.16b, v0.16b, v2.16b
         orr v0.16b, v3.16b, v4.16b
         shrn v0.8b, v0.8h, #4
         fmov $1, d0
         cbnz $1, 2f
         cmp $0, $3
         b.hs 3f
         add $0, $0, #16
         cmp $0, $3
         csel $0, $3, $0, hi
         b 1b
         3:
         mov $0, #-1
         b 4f
         2:
         rbit $1, $1
         clz $1, $1
         add $0, $0, $1, lsr #2
         4:"
            : "=&r"(match_offset), "=&r"(bits)
            : "r"(ptr), "r"(last), "r"(v1), "r"(v2)
            : "v0", "v1", "v2", "v3", "v4", "cc", "memory"
            : "volatile")
    match_offset >= 0 ? match_offset.to_i32 : nil
  end

  def self.find_any3(input : Bytes, first : UInt8, second : UInt8, third : UInt8) : Int32?
    return Scalar.find_any3(input, first, second, third) if input.size < WIDTH

    ptr = input.to_unsafe
    last = (input.size - WIDTH).to_i64
    v1 = first.to_u32
    v2 = second.to_u32
    v3 = third.to_u32
    match_offset = -1_i64
    bits = 0_u64
    asm("dup v1.16b, ${4:w}
         dup v2.16b, ${5:w}
         dup v3.16b, ${6:w}
         mov $0, #0
         1:
         ldr q0, [$2, $0]
         cmeq v4.16b, v0.16b, v1.16b
         cmeq v5.16b, v0.16b, v2.16b
         cmeq v6.16b, v0.16b, v3.16b
         orr v4.16b, v4.16b, v5.16b
         orr v0.16b, v4.16b, v6.16b
         shrn v0.8b, v0.8h, #4
         fmov $1, d0
         cbnz $1, 2f
         cmp $0, $3
         b.hs 3f
         add $0, $0, #16
         cmp $0, $3
         csel $0, $3, $0, hi
         b 1b
         3:
         mov $0, #-1
         b 4f
         2:
         rbit $1, $1
         clz $1, $1
         add $0, $0, $1, lsr #2
         4:"
            : "=&r"(match_offset), "=&r"(bits)
            : "r"(ptr), "r"(last), "r"(v1), "r"(v2), "r"(v3)
            : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "cc", "memory"
            : "volatile")
    match_offset >= 0 ? match_offset.to_i32 : nil
  end

  def self.find_any4(input : Bytes, n0 : UInt8, n1 : UInt8, n2 : UInt8, n3 : UInt8) : Int32?
    return Scalar.find_any4(input, n0, n1, n2, n3) if input.size < WIDTH

    ptr = input.to_unsafe
    last = (input.size - WIDTH).to_i64
    v1 = n0.to_u32
    v2 = n1.to_u32
    v3 = n2.to_u32
    v4 = n3.to_u32
    match_offset = -1_i64
    bits = 0_u64
    asm("dup v1.16b, ${4:w}
         dup v2.16b, ${5:w}
         dup v3.16b, ${6:w}
         dup v4.16b, ${7:w}
         mov $0, #0
         1:
         ldr q0, [$2, $0]
         cmeq v5.16b, v0.16b, v1.16b
         cmeq v6.16b, v0.16b, v2.16b
         cmeq v7.16b, v0.16b, v3.16b
         cmeq v0.16b, v0.16b, v4.16b
         orr v5.16b, v5.16b, v6.16b
         orr v7.16b, v7.16b, v0.16b
         orr v0.16b, v5.16b, v7.16b
         shrn v0.8b, v0.8h, #4
         fmov $1, d0
         cbnz $1, 2f
         cmp $0, $3
         b.hs 3f
         add $0, $0, #16
         cmp $0, $3
         csel $0, $3, $0, hi
         b 1b
         3:
         mov $0, #-1
         b 4f
         2:
         rbit $1, $1
         clz $1, $1
         add $0, $0, $1, lsr #2
         4:"
            : "=&r"(match_offset), "=&r"(bits)
            : "r"(ptr), "r"(last), "r"(v1), "r"(v2), "r"(v3), "r"(v4)
            : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "cc", "memory"
            : "volatile")
    match_offset >= 0 ? match_offset.to_i32 : nil
  end

  def self.find_byte_range(input : Bytes, low : UInt8, high : UInt8) : Int32?
    return Scalar.find_byte_range(input, low, high) if input.size < WIDTH

    ptr = input.to_unsafe
    last = (input.size - WIDTH).to_i64
    lo = low.to_u32
    hi = high.to_u32
    match_offset = -1_i64
    bits = 0_u64
    asm("dup v1.16b, ${4:w}
         dup v2.16b, ${5:w}
         mov $0, #0
         1:
         ldr q0, [$2, $0]
         cmhs v3.16b, v0.16b, v1.16b
         cmhs v4.16b, v2.16b, v0.16b
         and v0.16b, v3.16b, v4.16b
         shrn v0.8b, v0.8h, #4
         fmov $1, d0
         cbnz $1, 2f
         cmp $0, $3
         b.hs 3f
         add $0, $0, #16
         cmp $0, $3
         csel $0, $3, $0, hi
         b 1b
         3:
         mov $0, #-1
         b 4f
         2:
         rbit $1, $1
         clz $1, $1
         add $0, $0, $1, lsr #2
         4:"
            : "=&r"(match_offset), "=&r"(bits)
            : "r"(ptr), "r"(last), "r"(lo), "r"(hi)
            : "v0", "v1", "v2", "v3", "v4", "cc", "memory"
            : "volatile")
    match_offset >= 0 ? match_offset.to_i32 : nil
  end

  def self.count_byte_range(input : Bytes, low : UInt8, high : UInt8) : Int32
    ptr = input.to_unsafe
    lo = low.to_u32
    hi = high.to_u32
    limit = (input.size & ~15).to_i64
    count = 0
    if limit > 0
      total = 0_u64
      offset = 0_i64
      asm("dup v1.16b, ${4:w}
           dup v2.16b, ${5:w}
           movi v5.16b, #0
           mov $1, #0
           1:
           ldr q0, [$2, $1]
           cmhs v3.16b, v0.16b, v1.16b
           cmhs v4.16b, v2.16b, v0.16b
           and v0.16b, v3.16b, v4.16b
           ushr v0.16b, v0.16b, #7
           uaddlp v0.8h, v0.16b
           uadalp v5.4s, v0.8h
           add $1, $1, #16
           cmp $1, $3
           b.lo 1b
           uaddlv d5, v5.4s
           fmov $0, d5"
              : "=&r"(total), "=&r"(offset)
              : "r"(ptr), "r"(limit), "r"(lo), "r"(hi)
              : "v0", "v1", "v2", "v3", "v4", "v5", "cc", "memory"
              : "volatile")
      count = total.to_i32
    end
    i = limit.to_i32
    while i < input.size
      value = input.unsafe_fetch(i)
      count += 1 if value >= low && value <= high
      i += 1
    end
    count
  end

  private def self.find_nibble_lut_exact(input : Bytes, lo_ptr : Pointer(UInt8), hi_ptr : Pointer(UInt8)) : Int32?
    ptr = input.to_unsafe
    last = (input.size - WIDTH).to_i64
    match_offset = -1_i64
    bits = 0_u64
    asm("ldr q1, [$4]
         ldr q2, [$5]
         movi v3.16b, #0x0f
         mov $0, #0
         1:
         ldr q0, [$2, $0]
         and v4.16b, v0.16b, v3.16b
         ushr v5.16b, v0.16b, #4
         tbl v4.16b, {v1.16b}, v4.16b
         tbl v5.16b, {v2.16b}, v5.16b
         cmtst v0.16b, v4.16b, v5.16b
         shrn v0.8b, v0.8h, #4
         fmov $1, d0
         cbnz $1, 2f
         cmp $0, $3
         b.hs 3f
         add $0, $0, #16
         cmp $0, $3
         csel $0, $3, $0, hi
         b 1b
         3:
         mov $0, #-1
         b 4f
         2:
         rbit $1, $1
         clz $1, $1
         add $0, $0, $1, lsr #2
         4:"
            : "=&r"(match_offset), "=&r"(bits)
            : "r"(ptr), "r"(last), "r"(lo_ptr), "r"(hi_ptr)
            : "v0", "v1", "v2", "v3", "v4", "v5", "cc", "memory"
            : "volatile")
    match_offset >= 0 ? match_offset.to_i32 : nil
  end

  private def self.count_nibble_lut(input : Bytes, lo_ptr : Pointer(UInt8), hi_ptr : Pointer(UInt8), byte_class : SIMD::ByteClass) : Int32
    ptr = input.to_unsafe
    limit = (input.size & ~15).to_i64
    count = 0
    if limit > 0
      total = 0_u64
      offset = 0_i64
      asm("ldr q1, [$4]
           ldr q2, [$5]
           movi v3.16b, #0x0f
           movi v6.16b, #0
           mov $1, #0
           1:
           ldr q0, [$2, $1]
           and v4.16b, v0.16b, v3.16b
           ushr v5.16b, v0.16b, #4
           tbl v4.16b, {v1.16b}, v4.16b
           tbl v5.16b, {v2.16b}, v5.16b
           cmtst v0.16b, v4.16b, v5.16b
           ushr v0.16b, v0.16b, #7
           uaddlp v0.8h, v0.16b
           uadalp v6.4s, v0.8h
           add $1, $1, #16
           cmp $1, $3
           b.lo 1b
           uaddlv d6, v6.4s
           fmov $0, d6"
              : "=&r"(total), "=&r"(offset)
              : "r"(ptr), "r"(limit), "r"(lo_ptr), "r"(hi_ptr)
              : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "cc", "memory"
              : "volatile")
      count = total.to_i32
    end
    i = limit.to_i32
    while i < input.size
      count += 1 if Scalar.byte_class?(input.unsafe_fetch(i), byte_class)
      i += 1
    end
    count
  end

  def self.find_byte_class(input : Bytes, byte_class : SIMD::ByteClass) : Int32?
    return find_byte_range(input, 0x30_u8, 0x39_u8) if byte_class.ascii_digit?
    return Scalar.find_byte_class(input, byte_class) if input.size < WIDTH

    case byte_class
    when .ascii_whitespace?
      lo_lut = WHITESPACE_LO_LUT
      hi_lut = WHITESPACE_HI_LUT
      find_nibble_lut_exact(input, lo_lut.to_unsafe, hi_lut.to_unsafe)
    when .ascii_hex_digit?
      lo_lut = HEX_LO_LUT
      hi_lut = HEX_HI_LUT
      find_nibble_lut_exact(input, lo_lut.to_unsafe, hi_lut.to_unsafe)
    when .ascii_identifier_start?
      lo_lut = ID_START_LO_LUT
      hi_lut = ID_START_HI_LUT
      find_nibble_lut_exact(input, lo_lut.to_unsafe, hi_lut.to_unsafe)
    when .ascii_identifier_continue?
      lo_lut = ID_CONT_LO_LUT
      hi_lut = ID_CONT_HI_LUT
      find_nibble_lut_exact(input, lo_lut.to_unsafe, hi_lut.to_unsafe)
    else
      Scalar.find_byte_class(input, byte_class)
    end
  end

  def self.count_byte_class(input : Bytes, byte_class : SIMD::ByteClass) : Int32
    return count_byte_range(input, 0x30_u8, 0x39_u8) if byte_class.ascii_digit?
    return Scalar.count_byte_class(input, byte_class) if input.size < WIDTH

    case byte_class
    when .ascii_whitespace?
      lo_lut = WHITESPACE_LO_LUT
      hi_lut = WHITESPACE_HI_LUT
      count_nibble_lut(input, lo_lut.to_unsafe, hi_lut.to_unsafe, byte_class)
    when .ascii_hex_digit?
      lo_lut = HEX_LO_LUT
      hi_lut = HEX_HI_LUT
      count_nibble_lut(input, lo_lut.to_unsafe, hi_lut.to_unsafe, byte_class)
    when .ascii_identifier_start?
      lo_lut = ID_START_LO_LUT
      hi_lut = ID_START_HI_LUT
      count_nibble_lut(input, lo_lut.to_unsafe, hi_lut.to_unsafe, byte_class)
    when .ascii_identifier_continue?
      lo_lut = ID_CONT_LO_LUT
      hi_lut = ID_CONT_HI_LUT
      count_nibble_lut(input, lo_lut.to_unsafe, hi_lut.to_unsafe, byte_class)
    else
      Scalar.count_byte_class(input, byte_class)
    end
  end

  def self.find_any_nibble_exact(haystack : Bytes, lo_lut : StaticArray(UInt8, 16), hi_lut : StaticArray(UInt8, 16), bitmap : StaticArray(UInt64, 4)) : Int32?
    return Scalar.find_any_of_bitmap(haystack, bitmap) if haystack.size < WIDTH

    find_nibble_lut_exact(haystack, lo_lut.to_unsafe, hi_lut.to_unsafe)
  end

  def self.find_any_nibble_verified(haystack : Bytes, lo_lut : StaticArray(UInt8, 16), hi_lut : StaticArray(UInt8, 16), bitmap : StaticArray(UInt64, 4)) : Int32?
    return Scalar.find_any_of_bitmap(haystack, bitmap) if haystack.size < WIDTH

    ptr = haystack.to_unsafe
    limit = (haystack.size & ~15).to_i64
    lo_ptr = lo_lut.to_unsafe
    hi_ptr = hi_lut.to_unsafe
    offset = 0_i64
    while offset < limit
      cur_offset = offset
      next_offset = 0_i64
      bits = 0_u64
      asm("ldr q1, [$4]
           ldr q2, [$5]
           movi v3.16b, #0x0f
           mov $0, $6
           1:
           ldr q0, [$2, $0]
           and v4.16b, v0.16b, v3.16b
           ushr v5.16b, v0.16b, #4
           tbl v4.16b, {v1.16b}, v4.16b
           tbl v5.16b, {v2.16b}, v5.16b
           cmtst v0.16b, v4.16b, v5.16b
           shrn v0.8b, v0.8h, #4
           fmov $1, d0
           cbnz $1, 2f
           add $0, $0, #16
           cmp $0, $3
           b.lo 1b
           2:"
              : "=&r"(next_offset), "=&r"(bits)
              : "r"(ptr), "r"(limit), "r"(lo_ptr), "r"(hi_ptr), "r"(cur_offset)
              : "v0", "v1", "v2", "v3", "v4", "v5", "cc", "memory"
              : "volatile")
      offset = next_offset
      break if bits == 0_u64

      while bits != 0_u64
        lane = (bits.trailing_zeros_count >> 2).to_i32
        idx = offset.to_i32 + lane
        b = haystack.unsafe_fetch(idx)
        return idx if (bitmap.unsafe_fetch((b >> 6).to_i32) & (1_u64 << (b & 63))) != 0_u64
        bits &= ~(0xf_u64 << (lane << 2))
      end
      offset += WIDTH.to_i64
    end

    Scalar.find_any_of_bitmap(haystack, bitmap, limit.to_i32)
  end
end
