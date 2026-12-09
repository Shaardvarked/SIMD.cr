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
    tmp = 0_i64
    # The 64-byte step (label 8) compares four vector pairs with `eor`; a
    # differing step is located vector by vector, `cmtst` turning each
    # nonzero byte into a lane mask. See `NEON.find_byte` for the layout.
    asm("mov $0, #0
         cmp $5, #48
         b.ge 8f
         1:
         ldr q0, [$3, $0]
         ldr q1, [$4, $0]
         cmeq v0.16b, v0.16b, v1.16b
         mvn v0.16b, v0.16b
         shrn v0.8b, v0.8h, #4
         fmov $1, d0
         cbnz $1, 2f
         cmp $0, $5
         b.hs 3f
         add $0, $0, #16
         cmp $0, $5
         csel $0, $5, $0, hi
         b 1b
         3:
         mov $0, #-1
         b 4f
         8:
         add $2, $3, $0
         ld1 {v16.16b, v17.16b, v18.16b, v19.16b}, [$2]
         add $2, $4, $0
         ld1 {v24.16b, v25.16b, v26.16b, v27.16b}, [$2]
         eor v16.16b, v16.16b, v24.16b
         eor v17.16b, v17.16b, v25.16b
         eor v18.16b, v18.16b, v26.16b
         eor v19.16b, v19.16b, v27.16b
         orr v20.16b, v16.16b, v17.16b
         orr v21.16b, v18.16b, v19.16b
         orr v20.16b, v20.16b, v21.16b
         umaxp v20.16b, v20.16b, v20.16b
         fmov $1, d20
         cbnz $1, 9f
         add $0, $0, #64
         add $2, $0, #48
         cmp $2, $5
         b.le 8b
         add $2, $5, #16
         cmp $0, $2
         b.hs 3b
         cmp $0, $5
         csel $0, $5, $0, hi
         b 1b
         9:
         cmtst v16.16b, v16.16b, v16.16b
         shrn v16.8b, v16.8h, #4
         fmov $1, d16
         cbnz $1, 2f
         add $0, $0, #16
         cmtst v17.16b, v17.16b, v17.16b
         shrn v17.8b, v17.8h, #4
         fmov $1, d17
         cbnz $1, 2f
         add $0, $0, #16
         cmtst v18.16b, v18.16b, v18.16b
         shrn v18.8b, v18.8h, #4
         fmov $1, d18
         cbnz $1, 2f
         add $0, $0, #16
         cmtst v19.16b, v19.16b, v19.16b
         shrn v19.8b, v19.8h, #4
         fmov $1, d19
         2:
         rbit $1, $1
         clz $1, $1
         add $0, $0, $1, lsr #2
         4:"
            : "=&r"(match_offset), "=&r"(bits), "=&r"(tmp)
            : "r"(a), "r"(b), "r"(last)
            : "v0", "v1", "v16", "v17", "v18", "v19", "v20", "v21", "v24", "v25", "v26", "v27", "cc", "memory"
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
    tmp = 0_i64
    asm("dup v1.16b, ${5:w}
         dup v2.16b, ${6:w}
         mov $0, #0
         cmp $4, #48
         b.ge 8f
         1:
         ldr q0, [$3, $0]
         cmeq v3.16b, v0.16b, v1.16b
         cmeq v4.16b, v0.16b, v2.16b
         orr v0.16b, v3.16b, v4.16b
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
         8:
         add $2, $3, $0
         ld1 {v16.16b, v17.16b, v18.16b, v19.16b}, [$2]
         cmeq v3.16b, v16.16b, v1.16b
         cmeq v4.16b, v16.16b, v2.16b
         orr v16.16b, v3.16b, v4.16b
         cmeq v3.16b, v17.16b, v1.16b
         cmeq v4.16b, v17.16b, v2.16b
         orr v17.16b, v3.16b, v4.16b
         cmeq v3.16b, v18.16b, v1.16b
         cmeq v4.16b, v18.16b, v2.16b
         orr v18.16b, v3.16b, v4.16b
         cmeq v3.16b, v19.16b, v1.16b
         cmeq v4.16b, v19.16b, v2.16b
         orr v19.16b, v3.16b, v4.16b
         orr v20.16b, v16.16b, v17.16b
         orr v21.16b, v18.16b, v19.16b
         orr v20.16b, v20.16b, v21.16b
         umaxp v20.16b, v20.16b, v20.16b
         fmov $1, d20
         cbnz $1, 9f
         add $0, $0, #64
         add $2, $0, #48
         cmp $2, $4
         b.le 8b
         add $2, $4, #16
         cmp $0, $2
         b.hs 3b
         cmp $0, $4
         csel $0, $4, $0, hi
         b 1b
         9:
         shrn v16.8b, v16.8h, #4
         fmov $1, d16
         cbnz $1, 2f
         add $0, $0, #16
         shrn v17.8b, v17.8h, #4
         fmov $1, d17
         cbnz $1, 2f
         add $0, $0, #16
         shrn v18.8b, v18.8h, #4
         fmov $1, d18
         cbnz $1, 2f
         add $0, $0, #16
         shrn v19.8b, v19.8h, #4
         fmov $1, d19
         2:
         rbit $1, $1
         clz $1, $1
         add $0, $0, $1, lsr #2
         4:"
            : "=&r"(match_offset), "=&r"(bits), "=&r"(tmp)
            : "r"(ptr), "r"(last), "r"(v1), "r"(v2)
            : "v0", "v1", "v2", "v3", "v4", "v16", "v17", "v18", "v19", "v20", "v21", "cc", "memory"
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
    tmp = 0_i64
    asm("dup v1.16b, ${5:w}
         dup v2.16b, ${6:w}
         dup v3.16b, ${7:w}
         mov $0, #0
         cmp $4, #48
         b.ge 8f
         1:
         ldr q0, [$3, $0]
         cmeq v4.16b, v0.16b, v1.16b
         cmeq v5.16b, v0.16b, v2.16b
         cmeq v6.16b, v0.16b, v3.16b
         orr v4.16b, v4.16b, v5.16b
         orr v0.16b, v4.16b, v6.16b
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
         8:
         add $2, $3, $0
         ld1 {v16.16b, v17.16b, v18.16b, v19.16b}, [$2]
         cmeq v4.16b, v16.16b, v1.16b
         cmeq v5.16b, v16.16b, v2.16b
         cmeq v6.16b, v16.16b, v3.16b
         orr v4.16b, v4.16b, v5.16b
         orr v16.16b, v4.16b, v6.16b
         cmeq v4.16b, v17.16b, v1.16b
         cmeq v5.16b, v17.16b, v2.16b
         cmeq v6.16b, v17.16b, v3.16b
         orr v4.16b, v4.16b, v5.16b
         orr v17.16b, v4.16b, v6.16b
         cmeq v4.16b, v18.16b, v1.16b
         cmeq v5.16b, v18.16b, v2.16b
         cmeq v6.16b, v18.16b, v3.16b
         orr v4.16b, v4.16b, v5.16b
         orr v18.16b, v4.16b, v6.16b
         cmeq v4.16b, v19.16b, v1.16b
         cmeq v5.16b, v19.16b, v2.16b
         cmeq v6.16b, v19.16b, v3.16b
         orr v4.16b, v4.16b, v5.16b
         orr v19.16b, v4.16b, v6.16b
         orr v20.16b, v16.16b, v17.16b
         orr v21.16b, v18.16b, v19.16b
         orr v20.16b, v20.16b, v21.16b
         umaxp v20.16b, v20.16b, v20.16b
         fmov $1, d20
         cbnz $1, 9f
         add $0, $0, #64
         add $2, $0, #48
         cmp $2, $4
         b.le 8b
         add $2, $4, #16
         cmp $0, $2
         b.hs 3b
         cmp $0, $4
         csel $0, $4, $0, hi
         b 1b
         9:
         shrn v16.8b, v16.8h, #4
         fmov $1, d16
         cbnz $1, 2f
         add $0, $0, #16
         shrn v17.8b, v17.8h, #4
         fmov $1, d17
         cbnz $1, 2f
         add $0, $0, #16
         shrn v18.8b, v18.8h, #4
         fmov $1, d18
         cbnz $1, 2f
         add $0, $0, #16
         shrn v19.8b, v19.8h, #4
         fmov $1, d19
         2:
         rbit $1, $1
         clz $1, $1
         add $0, $0, $1, lsr #2
         4:"
            : "=&r"(match_offset), "=&r"(bits), "=&r"(tmp)
            : "r"(ptr), "r"(last), "r"(v1), "r"(v2), "r"(v3)
            : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v16", "v17", "v18", "v19", "v20", "v21", "cc", "memory"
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
    tmp = 0_i64
    asm("dup v1.16b, ${5:w}
         dup v2.16b, ${6:w}
         dup v3.16b, ${7:w}
         dup v4.16b, ${8:w}
         mov $0, #0
         cmp $4, #48
         b.ge 8f
         1:
         ldr q0, [$3, $0]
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
         cmp $0, $4
         b.hs 3f
         add $0, $0, #16
         cmp $0, $4
         csel $0, $4, $0, hi
         b 1b
         3:
         mov $0, #-1
         b 4f
         8:
         add $2, $3, $0
         ld1 {v16.16b, v17.16b, v18.16b, v19.16b}, [$2]
         cmeq v5.16b, v16.16b, v1.16b
         cmeq v6.16b, v16.16b, v2.16b
         cmeq v7.16b, v16.16b, v3.16b
         cmeq v16.16b, v16.16b, v4.16b
         orr v5.16b, v5.16b, v6.16b
         orr v7.16b, v7.16b, v16.16b
         orr v16.16b, v5.16b, v7.16b
         cmeq v5.16b, v17.16b, v1.16b
         cmeq v6.16b, v17.16b, v2.16b
         cmeq v7.16b, v17.16b, v3.16b
         cmeq v17.16b, v17.16b, v4.16b
         orr v5.16b, v5.16b, v6.16b
         orr v7.16b, v7.16b, v17.16b
         orr v17.16b, v5.16b, v7.16b
         cmeq v5.16b, v18.16b, v1.16b
         cmeq v6.16b, v18.16b, v2.16b
         cmeq v7.16b, v18.16b, v3.16b
         cmeq v18.16b, v18.16b, v4.16b
         orr v5.16b, v5.16b, v6.16b
         orr v7.16b, v7.16b, v18.16b
         orr v18.16b, v5.16b, v7.16b
         cmeq v5.16b, v19.16b, v1.16b
         cmeq v6.16b, v19.16b, v2.16b
         cmeq v7.16b, v19.16b, v3.16b
         cmeq v19.16b, v19.16b, v4.16b
         orr v5.16b, v5.16b, v6.16b
         orr v7.16b, v7.16b, v19.16b
         orr v19.16b, v5.16b, v7.16b
         orr v20.16b, v16.16b, v17.16b
         orr v21.16b, v18.16b, v19.16b
         orr v20.16b, v20.16b, v21.16b
         umaxp v20.16b, v20.16b, v20.16b
         fmov $1, d20
         cbnz $1, 9f
         add $0, $0, #64
         add $2, $0, #48
         cmp $2, $4
         b.le 8b
         add $2, $4, #16
         cmp $0, $2
         b.hs 3b
         cmp $0, $4
         csel $0, $4, $0, hi
         b 1b
         9:
         shrn v16.8b, v16.8h, #4
         fmov $1, d16
         cbnz $1, 2f
         add $0, $0, #16
         shrn v17.8b, v17.8h, #4
         fmov $1, d17
         cbnz $1, 2f
         add $0, $0, #16
         shrn v18.8b, v18.8h, #4
         fmov $1, d18
         cbnz $1, 2f
         add $0, $0, #16
         shrn v19.8b, v19.8h, #4
         fmov $1, d19
         2:
         rbit $1, $1
         clz $1, $1
         add $0, $0, $1, lsr #2
         4:"
            : "=&r"(match_offset), "=&r"(bits), "=&r"(tmp)
            : "r"(ptr), "r"(last), "r"(v1), "r"(v2), "r"(v3), "r"(v4)
            : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v16", "v17", "v18", "v19", "v20", "v21", "cc", "memory"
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
    tmp = 0_i64
    asm("dup v1.16b, ${5:w}
         dup v2.16b, ${6:w}
         mov $0, #0
         ldr q0, [$3]
         cmhs v3.16b, v0.16b, v1.16b
         cmhs v4.16b, v2.16b, v0.16b
         and v0.16b, v3.16b, v4.16b
         shrn v0.8b, v0.8h, #4
         fmov $1, d0
         cbnz $1, 2f
         cbz $4, 3f
         cmp $4, #48
         b.ge 8f
         mov $0, #16
         cmp $0, $4
         csel $0, $4, $0, hi
         1:
         ldr q0, [$3, $0]
         cmhs v3.16b, v0.16b, v1.16b
         cmhs v4.16b, v2.16b, v0.16b
         and v0.16b, v3.16b, v4.16b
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
         8:
         add $2, $3, $0
         ld1 {v16.16b, v17.16b, v18.16b, v19.16b}, [$2]
         cmhs v3.16b, v16.16b, v1.16b
         cmhs v4.16b, v2.16b, v16.16b
         and v16.16b, v3.16b, v4.16b
         cmhs v3.16b, v17.16b, v1.16b
         cmhs v4.16b, v2.16b, v17.16b
         and v17.16b, v3.16b, v4.16b
         cmhs v3.16b, v18.16b, v1.16b
         cmhs v4.16b, v2.16b, v18.16b
         and v18.16b, v3.16b, v4.16b
         cmhs v3.16b, v19.16b, v1.16b
         cmhs v4.16b, v2.16b, v19.16b
         and v19.16b, v3.16b, v4.16b
         orr v20.16b, v16.16b, v17.16b
         orr v21.16b, v18.16b, v19.16b
         orr v20.16b, v20.16b, v21.16b
         umaxp v20.16b, v20.16b, v20.16b
         fmov $1, d20
         cbnz $1, 9f
         add $0, $0, #64
         add $2, $0, #48
         cmp $2, $4
         b.le 8b
         add $2, $4, #16
         cmp $0, $2
         b.hs 3b
         cmp $0, $4
         csel $0, $4, $0, hi
         b 1b
         9:
         shrn v16.8b, v16.8h, #4
         fmov $1, d16
         cbnz $1, 2f
         add $0, $0, #16
         shrn v17.8b, v17.8h, #4
         fmov $1, d17
         cbnz $1, 2f
         add $0, $0, #16
         shrn v18.8b, v18.8h, #4
         fmov $1, d18
         cbnz $1, 2f
         add $0, $0, #16
         shrn v19.8b, v19.8h, #4
         fmov $1, d19
         2:
         rbit $1, $1
         clz $1, $1
         add $0, $0, $1, lsr #2
         4:"
            : "=&r"(match_offset), "=&r"(bits), "=&r"(tmp)
            : "r"(ptr), "r"(last), "r"(lo), "r"(hi)
            : "v0", "v1", "v2", "v3", "v4", "v16", "v17", "v18", "v19", "v20", "v21", "cc", "memory"
            : "volatile")
    match_offset >= 0 ? match_offset.to_i32 : nil
  end

  def self.count_byte_range(input : Bytes, low : UInt8, high : UInt8) : Int32
    ptr = input.to_unsafe
    lo = low.to_u32
    limit = (input.size & ~15).to_i64
    count = 0
    if limit > 0
      # As `count_equal_blocks` (neon.cr), with the range test
      # `x - low <= high - low` (unsigned): the dispatcher rejects
      # `low > high`, so `high - low` does not wrap.
      total = 0_u32
      cur = ptr
      chunk_end = ptr
      span = (high &- low).to_u32
      asm("dup v1.16b, ${6:w}
           dup v2.16b, ${7:w}
           mov $1, $3
           cmp $1, $4
           b.hs 4f
           movi v24.16b, #0
           1:
           mov $2, #16320
           add $2, $2, $1
           cmp $2, $4
           csel $2, $4, $2, hi
           movi v20.16b, #0
           movi v21.16b, #0
           movi v22.16b, #0
           movi v23.16b, #0
           2:
           ld1 {v16.16b, v17.16b, v18.16b, v19.16b}, [$1], #64
           sub v16.16b, v16.16b, v1.16b
           sub v17.16b, v17.16b, v1.16b
           sub v18.16b, v18.16b, v1.16b
           sub v19.16b, v19.16b, v1.16b
           cmhs v16.16b, v2.16b, v16.16b
           cmhs v17.16b, v2.16b, v17.16b
           cmhs v18.16b, v2.16b, v18.16b
           cmhs v19.16b, v2.16b, v19.16b
           sub v20.16b, v20.16b, v16.16b
           sub v21.16b, v21.16b, v17.16b
           sub v22.16b, v22.16b, v18.16b
           sub v23.16b, v23.16b, v19.16b
           cmp $1, $2
           b.lo 2b
           uaddlp v20.8h, v20.16b
           uadalp v20.8h, v21.16b
           uadalp v20.8h, v22.16b
           uadalp v20.8h, v23.16b
           uadalp v24.4s, v20.8h
           cmp $1, $4
           b.lo 1b
           addv s24, v24.4s
           fmov ${0:w}, s24
           b 5f
           4:
           mov ${0:w}, wzr
           5:
           cmp $1, $5
           b.hs 7f
           movi v20.16b, #0
           6:
           ldr q16, [$1], #16
           sub v16.16b, v16.16b, v1.16b
           cmhs v16.16b, v2.16b, v16.16b
           sub v20.16b, v20.16b, v16.16b
           cmp $1, $5
           b.lo 6b
           addv b20, v20.16b
           umov ${2:w}, v20.b[0]
           add ${0:w}, ${0:w}, ${2:w}
           7:"
              : "=&r"(total), "=&r"(cur), "=&r"(chunk_end)
              : "r"(ptr), "r"(ptr + (input.size & ~63)), "r"(ptr + limit), "r"(lo), "r"(span)
              : "v1", "v2", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "cc", "memory"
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
    tmp = 0_i64
    asm("ldr q1, [$5]
         ldr q2, [$6]
         movi v3.16b, #0x0f
         mov $0, #0
         cmp $4, #48
         b.ge 8f
         1:
         ldr q0, [$3, $0]
         and v4.16b, v0.16b, v3.16b
         ushr v5.16b, v0.16b, #4
         tbl v4.16b, {v1.16b}, v4.16b
         tbl v5.16b, {v2.16b}, v5.16b
         cmtst v0.16b, v4.16b, v5.16b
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
         8:
         add $2, $3, $0
         ld1 {v16.16b, v17.16b, v18.16b, v19.16b}, [$2]
         and v4.16b, v16.16b, v3.16b
         ushr v5.16b, v16.16b, #4
         tbl v4.16b, {v1.16b}, v4.16b
         tbl v5.16b, {v2.16b}, v5.16b
         cmtst v16.16b, v4.16b, v5.16b
         and v4.16b, v17.16b, v3.16b
         ushr v5.16b, v17.16b, #4
         tbl v4.16b, {v1.16b}, v4.16b
         tbl v5.16b, {v2.16b}, v5.16b
         cmtst v17.16b, v4.16b, v5.16b
         and v4.16b, v18.16b, v3.16b
         ushr v5.16b, v18.16b, #4
         tbl v4.16b, {v1.16b}, v4.16b
         tbl v5.16b, {v2.16b}, v5.16b
         cmtst v18.16b, v4.16b, v5.16b
         and v4.16b, v19.16b, v3.16b
         ushr v5.16b, v19.16b, #4
         tbl v4.16b, {v1.16b}, v4.16b
         tbl v5.16b, {v2.16b}, v5.16b
         cmtst v19.16b, v4.16b, v5.16b
         orr v20.16b, v16.16b, v17.16b
         orr v21.16b, v18.16b, v19.16b
         orr v20.16b, v20.16b, v21.16b
         umaxp v20.16b, v20.16b, v20.16b
         fmov $1, d20
         cbnz $1, 9f
         add $0, $0, #64
         add $2, $0, #48
         cmp $2, $4
         b.le 8b
         add $2, $4, #16
         cmp $0, $2
         b.hs 3b
         cmp $0, $4
         csel $0, $4, $0, hi
         b 1b
         9:
         shrn v16.8b, v16.8h, #4
         fmov $1, d16
         cbnz $1, 2f
         add $0, $0, #16
         shrn v17.8b, v17.8h, #4
         fmov $1, d17
         cbnz $1, 2f
         add $0, $0, #16
         shrn v18.8b, v18.8h, #4
         fmov $1, d18
         cbnz $1, 2f
         add $0, $0, #16
         shrn v19.8b, v19.8h, #4
         fmov $1, d19
         2:
         rbit $1, $1
         clz $1, $1
         add $0, $0, $1, lsr #2
         4:"
            : "=&r"(match_offset), "=&r"(bits), "=&r"(tmp)
            : "r"(ptr), "r"(last), "r"(lo_ptr), "r"(hi_ptr)
            : "v0", "v1", "v2", "v3", "v4", "v5", "v16", "v17", "v18", "v19", "v20", "v21", "cc", "memory"
            : "volatile")
    match_offset >= 0 ? match_offset.to_i32 : nil
  end

  private def self.count_nibble_lut(input : Bytes, lo_ptr : Pointer(UInt8), hi_ptr : Pointer(UInt8), byte_class : SIMD::ByteClass) : Int32
    ptr = input.to_unsafe
    limit = (input.size & ~15).to_i64
    count = 0
    if limit > 0
      # As `count_equal_blocks` (neon.cr): a byte is in the class when its
      # low- and high-nibble lookups share a bit (`cmtst`).
      total = 0_u32
      cur = ptr
      chunk_end = ptr
      asm("ldr q1, [$6]
           ldr q2, [$7]
           movi v3.16b, #0x0f
           mov $1, $3
           cmp $1, $4
           b.hs 4f
           movi v24.16b, #0
           1:
           mov $2, #16320
           add $2, $2, $1
           cmp $2, $4
           csel $2, $4, $2, hi
           movi v20.16b, #0
           movi v21.16b, #0
           movi v22.16b, #0
           movi v23.16b, #0
           2:
           ld1 {v16.16b, v17.16b, v18.16b, v19.16b}, [$1], #64
           and v4.16b, v16.16b, v3.16b
           and v5.16b, v17.16b, v3.16b
           and v6.16b, v18.16b, v3.16b
           and v7.16b, v19.16b, v3.16b
           ushr v16.16b, v16.16b, #4
           ushr v17.16b, v17.16b, #4
           ushr v18.16b, v18.16b, #4
           ushr v19.16b, v19.16b, #4
           tbl v4.16b, {v1.16b}, v4.16b
           tbl v5.16b, {v1.16b}, v5.16b
           tbl v6.16b, {v1.16b}, v6.16b
           tbl v7.16b, {v1.16b}, v7.16b
           tbl v16.16b, {v2.16b}, v16.16b
           tbl v17.16b, {v2.16b}, v17.16b
           tbl v18.16b, {v2.16b}, v18.16b
           tbl v19.16b, {v2.16b}, v19.16b
           cmtst v16.16b, v4.16b, v16.16b
           cmtst v17.16b, v5.16b, v17.16b
           cmtst v18.16b, v6.16b, v18.16b
           cmtst v19.16b, v7.16b, v19.16b
           sub v20.16b, v20.16b, v16.16b
           sub v21.16b, v21.16b, v17.16b
           sub v22.16b, v22.16b, v18.16b
           sub v23.16b, v23.16b, v19.16b
           cmp $1, $2
           b.lo 2b
           uaddlp v20.8h, v20.16b
           uadalp v20.8h, v21.16b
           uadalp v20.8h, v22.16b
           uadalp v20.8h, v23.16b
           uadalp v24.4s, v20.8h
           cmp $1, $4
           b.lo 1b
           addv s24, v24.4s
           fmov ${0:w}, s24
           b 5f
           4:
           mov ${0:w}, wzr
           5:
           cmp $1, $5
           b.hs 7f
           movi v20.16b, #0
           6:
           ldr q16, [$1], #16
           and v4.16b, v16.16b, v3.16b
           ushr v16.16b, v16.16b, #4
           tbl v4.16b, {v1.16b}, v4.16b
           tbl v16.16b, {v2.16b}, v16.16b
           cmtst v16.16b, v4.16b, v16.16b
           sub v20.16b, v20.16b, v16.16b
           cmp $1, $5
           b.lo 6b
           addv b20, v20.16b
           umov ${2:w}, v20.b[0]
           add ${0:w}, ${0:w}, ${2:w}
           7:"
              : "=&r"(total), "=&r"(cur), "=&r"(chunk_end)
              : "r"(ptr), "r"(ptr + (input.size & ~63)), "r"(ptr + limit), "r"(lo_ptr), "r"(hi_ptr)
              : "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v16", "v17", "v18", "v19",
                "v20", "v21", "v22", "v23", "v24", "cc", "memory"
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

  def self.find_any_nibble_exact(haystack : Bytes, lo_lut : Pointer(UInt8), hi_lut : Pointer(UInt8), bitmap : Pointer(UInt64)) : Int32?
    return Scalar.find_any_of_bitmap(haystack, bitmap) if haystack.size < WIDTH

    find_nibble_lut_exact(haystack, lo_lut, hi_lut)
  end

  def self.find_any_nibble_verified(haystack : Bytes, lo_lut : Pointer(UInt8), hi_lut : Pointer(UInt8), bitmap : Pointer(UInt64)) : Int32?
    return Scalar.find_any_of_bitmap(haystack, bitmap) if haystack.size < WIDTH

    # One 16-byte block per step (label 1) up to the block ending at the input's
    # end, which is taken last (label 3), so no scalar tail runs. A candidate
    # byte is checked against the bitmap and the scan resumes after its block
    # when none passes; the last block may then be scanned again from a
    # candidate block before it, and its candidates there already failed and
    # fail again.
    ptr = haystack.to_unsafe
    last = (haystack.size - WIDTH).to_i64
    start = 0_i64
    loop do
      offset = 0_i64
      bits = 0_u64
      asm("ldr q1, [$4]
           ldr q2, [$5]
           movi v3.16b, #0x0f
           mov $0, $6
           cmp $0, $3
           b.hs 3f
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
           3:
           mov $0, $3
           ldr q0, [$2, $0]
           and v4.16b, v0.16b, v3.16b
           ushr v5.16b, v0.16b, #4
           tbl v4.16b, {v1.16b}, v4.16b
           tbl v5.16b, {v2.16b}, v5.16b
           cmtst v0.16b, v4.16b, v5.16b
           shrn v0.8b, v0.8h, #4
           fmov $1, d0
           2:"
              : "=&r"(offset), "=&r"(bits)
              : "r"(ptr), "r"(last), "r"(lo_lut), "r"(hi_lut), "r"(start)
              : "v0", "v1", "v2", "v3", "v4", "v5", "cc", "memory"
              : "volatile")
      return nil if bits == 0_u64

      while bits != 0_u64
        lane = (bits.trailing_zeros_count >> 2).to_i32
        idx = offset.to_i32 + lane
        b = haystack.unsafe_fetch(idx)
        return idx if (bitmap[(b >> 6).to_i32] & (1_u64 << (b & 63))) != 0_u64
        bits &= ~(0xf_u64 << (lane << 2))
      end
      return nil if offset == last
      start = ::Math.min(offset + WIDTH, last)
    end
  end
end
