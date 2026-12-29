# AArch64 NEON byte-set search, range search, ASCII class classification, and
# slice comparison. Every load is bounded by the input slice (guard-page safe).
module SIMD::ARM::NEON
  # 16-byte nibble-bitset LUTs for ASCII byte classes. hi_lut[8..15] == 0x00
  # ensures non-ASCII bytes (>= 0x80) never match.
  private WHITESPACE_TABLES = StaticArray[
    2_u8, 0_u8, 0_u8, 0_u8, 0_u8, 0_u8, 0_u8, 0_u8,
    0_u8, 1_u8, 1_u8, 1_u8, 1_u8, 1_u8, 0_u8, 0_u8,
    1_u8, 0_u8, 2_u8, 0_u8, 0_u8, 0_u8, 0_u8, 0_u8,
    0_u8, 0_u8, 0_u8, 0_u8, 0_u8, 0_u8, 0_u8, 0_u8,
  ]

  private HEX_TABLES = StaticArray[
    1_u8, 3_u8, 3_u8, 3_u8, 3_u8, 3_u8, 3_u8, 1_u8,
    1_u8, 1_u8, 0_u8, 0_u8, 0_u8, 0_u8, 0_u8, 0_u8,
    0_u8, 0_u8, 0_u8, 1_u8, 2_u8, 0_u8, 2_u8, 0_u8,
    0_u8, 0_u8, 0_u8, 0_u8, 0_u8, 0_u8, 0_u8, 0_u8,
  ]

  private ID_START_TABLES = StaticArray[
    2_u8, 3_u8, 3_u8, 3_u8, 3_u8, 3_u8, 3_u8, 3_u8,
    3_u8, 3_u8, 3_u8, 1_u8, 1_u8, 1_u8, 1_u8, 5_u8,
    0_u8, 0_u8, 0_u8, 0_u8, 1_u8, 6_u8, 1_u8, 2_u8,
    0_u8, 0_u8, 0_u8, 0_u8, 0_u8, 0_u8, 0_u8, 0_u8,
  ]

  private ID_CONT_TABLES = StaticArray[
    10_u8, 11_u8, 11_u8, 11_u8, 11_u8, 11_u8, 11_u8, 11_u8,
    11_u8, 11_u8, 3_u8, 1_u8, 1_u8, 1_u8, 1_u8, 5_u8,
    0_u8, 0_u8, 0_u8, 8_u8, 1_u8, 6_u8, 1_u8, 2_u8,
    0_u8, 0_u8, 0_u8, 0_u8, 0_u8, 0_u8, 0_u8, 0_u8,
  ]

  def self.first_mismatch(left : Bytes, right : Bytes) : Int32?
    return Scalar.first_mismatch(left, right) if left.size < WIDTH

    offset, bits = first_difference(left, right)
    bits == 0_u64 ? nil : found(offset &+ (bits.trailing_zeros_count >> 2))
  end

  # Slices of equal size.
  def self.equal_bytes?(left : Bytes, right : Bytes) : Bool
    return Scalar.short_equal_bytes?(left, right) if left.size < WIDTH

    !difference?(left, right)
  end

  private BIT_OF_BYTE = StaticArray[
    1_u8, 2_u8, 4_u8, 8_u8, 16_u8, 32_u8, 64_u8, 128_u8,
    1_u8, 2_u8, 4_u8, 8_u8, 16_u8, 32_u8, 64_u8, 128_u8,
  ]

  # Both take slices of the same size, at least 16 bytes.
  # `first_difference` returns an offset and a mask. The first difference is a
  # quarter of the mask's trailing zeros after the offset, and there is none
  # when the mask is zero. `difference?` only says whether there is one.
  {% for position in [true, false] %}
  @[AlwaysInline]
  private def self.{{(position ? "first_difference" : "difference?").id}}(left : Bytes, right : Bytes) : {{(position ? "{Int64, UInt64}" : "Bool").id}}
    a = left.to_unsafe
    b = right.to_unsafe
    last = (left.size - WIDTH).to_i64
    offset = 0_i64
    bits = 0_u64
    left_step = 0_u64
    right_step = 0_u64
    # 16 to 32 bytes are one pair of vectors, the first and the last (label
    # 7). 33 to 64 are the first 32 bytes and the last 32 with one test (label
    # 13). 65 to 127 take a 64-byte step (label 6), and longer inputs two per
    # iteration (label 10), each tested on its own so that an early difference
    # still leaves after 64 bytes. What a full step leaves over is one more pair
    # up to 32 bytes, else a step ending at the input's end. Bytes read twice are
    # already known to be equal. Every exit reaches label 2 with zero in `bits`
    # if all is equal.
    #
    # Steps load with `ldp`: on the Apple M5 Pro four-register `ld1` took
    # 13-16% longer from 640 bytes to 3,200. The position is worked out without
    # a branch, because where inputs differ is hard to predict: `cmtst` makes a
    # lane mask of each nonzero byte, and label 9 gathers the 64 lanes into one
    # bit each.
    {% begin %}
      {% merge2 = "eor v16.16b, v16.16b, v24.16b
         eor v17.16b, v17.16b, v25.16b
         orr v20.16b, v16.16b, v17.16b
         umaxp v20.16b, v20.16b, v20.16b
         fmov $1, d20" %}
      {% merge4 = "eor v16.16b, v16.16b, v24.16b
         eor v17.16b, v17.16b, v25.16b
         eor v18.16b, v18.16b, v26.16b
         eor v19.16b, v19.16b, v27.16b
         orr v20.16b, v16.16b, v17.16b
         orr v21.16b, v18.16b, v19.16b
         orr v20.16b, v20.16b, v21.16b
         umaxp v20.16b, v20.16b, v20.16b
         fmov $1, d20" %}
      # The place of the first nonzero byte of v16 to v19, 0 to 63.
      {% position4 = "ldr q20, [$7]
         cmtst v16.16b, v16.16b, v16.16b
         cmtst v17.16b, v17.16b, v17.16b
         cmtst v18.16b, v18.16b, v18.16b
         cmtst v19.16b, v19.16b, v19.16b
         and v16.16b, v16.16b, v20.16b
         and v17.16b, v17.16b, v20.16b
         and v18.16b, v18.16b, v20.16b
         and v19.16b, v19.16b, v20.16b
         addp v16.16b, v16.16b, v17.16b
         addp v18.16b, v18.16b, v19.16b
         addp v16.16b, v16.16b, v18.16b
         addp v16.16b, v16.16b, v16.16b
         fmov $1, d16
         rbit $1, $1
         clz $1, $1" %}
    asm("mov $0, #0
         cmp $6, #16
         b.hi 5f
         7:
         ldr q16, [$4, $0]
         ldr q24, [$5, $0]
         ldr q17, [$4, $6]
         ldr q25, [$5, $6]
         {{merge2.id}}
         {% if position %}
           cbz $1, 2f
           cmtst v16.16b, v16.16b, v16.16b
           cmtst v17.16b, v17.16b, v17.16b
           shrn v16.8b, v16.8h, #4
           shrn v17.8b, v17.8h, #4
           fmov $1, d16
           fmov $2, d17
           cmp $1, #0
           csel $1, $1, $2, ne
           csel $0, $0, $6, ne
         {% end %}
         b 2f
         5:
         cmp $6, #112
         b.lt 13f
         10:
         add $2, $4, $0
         add $3, $5, $0
         ldp q16, q17, [$2]
         ldp q18, q19, [$2, #32]
         ldp q24, q25, [$3]
         ldp q26, q27, [$3, #32]
         {{merge4.id}}
         cbnz $1, {{(position ? "9f" : "2f").id}}
         ldp q16, q17, [$2, #64]
         ldp q18, q19, [$2, #96]
         ldp q24, q25, [$3, #64]
         ldp q26, q27, [$3, #96]
         {{merge4.id}}
         cbnz $1, {{(position ? "11f" : "2f").id}}
         add $0, $0, #128
         add $2, $0, #112
         cmp $2, $6
         b.le 10b
         add $2, $6, #16
         subs $1, $2, $0
         b.eq 2f
         cmp $1, #64
         b.hs 6f
         cmp $1, #32
         sub $2, $6, #48
         csel $0, $0, $2, ls
         b.hi 6f
         sub $0, $6, #16
         b 7b
         13:
         cmp $6, #48
         b.gt 6f
         add $2, $4, $6
         add $3, $5, $6
         ldp q16, q17, [$4]
         ldp q24, q25, [$5]
         ldp q18, q19, [$2, #-16]
         ldp q26, q27, [$3, #-16]
         {{merge4.id}}
         {% if position %}
           cbz $1, 2f
           {{position4.id}}
           sub $2, $6, #48
           add $2, $2, $1
           cmp $1, #32
           csel $0, $1, $2, lo
           mov $1, #1
         {% end %}
         b 2f
         6:
         add $2, $4, $0
         add $3, $5, $0
         ldp q16, q17, [$2]
         ldp q18, q19, [$2, #32]
         ldp q24, q25, [$3]
         ldp q26, q27, [$3, #32]
         {{merge4.id}}
         cbnz $1, {{(position ? "9f" : "2f").id}}
         add $0, $0, #64
         add $2, $6, #16
         subs $1, $2, $0
         b.eq 2f
         cmp $1, #32
         sub $2, $6, #48
         csel $0, $0, $2, ls
         b.hi 6b
         sub $0, $6, #16
         b 7b
         {% if position %}
           11:
           add $0, $0, #64
           9:
           {{position4.id}}
           add $0, $0, $1
           mov $1, #1
         {% end %}
         2:"
            : "=&r"(offset), "=&r"(bits), "=&r"(left_step), "=&r"(right_step)
            : "r"(a), "r"(b), "r"(last){% if position %}, "r"(BIT_OF_BYTE.to_unsafe){% end %}
            : "v16", "v17", "v18", "v19", "v20", "v21", "v24", "v25", "v26", "v27", "cc", "memory"
            : "volatile")
    {% end %}
    {% if position %}{offset, bits}{% else %}bits != 0_u64{% end %}
  end
  {% end %}

  # Scan from the right. Clamp the final block to byte zero. Any overlap
  # is already known equal. Each differing byte sets a four-bit nibble.
  def self.last_mismatch(left : Bytes, right : Bytes) : Int32?
    return Scalar.last_mismatch(left, right) if left.size < WIDTH
    base = left.to_unsafe
    other = right.to_unsafe
    offset = (left.size - WIDTH).to_u64
    bits = 0_u64
    asm("1:
         ldr q0, [$2, $0]
         ldr q1, [$3, $0]
         cmeq v0.16b, v0.16b, v1.16b
         mvn v0.16b, v0.16b
         shrn v0.8b, v0.8h, #4
         fmov $1, d0
         cbnz $1, 2f
         cbz $0, 2f
         subs $0, $0, #16
         csel $0, $0, xzr, hs
         b 1b
         2:"
            : "=&r"(offset), "=&r"(bits)
            : "r"(base), "r"(other), "0"(offset)
            : "v0", "v1", "cc", "memory" : "volatile")
    bits.zero? ? nil : offset.to_i + ((63 - bits.leading_zeros_count) >> 2)
  end

  def self.any2_position(input : Bytes, first : UInt8, second : UInt8) : Int64
    return SIMD.position_or_minus(Scalar.find_any2(input, first, second)) if input.size < WIDTH

    first_match(input,
      "dup v1.16b, ${7:w}
       dup v2.16b, ${8:w}",
      "cmeq v0.16b, @, v1.16b
       cmeq @, @, v2.16b
       orr @, v0.16b, @",
      [first.to_u32, second.to_u32], ["v0", "v1", "v2"], position: true)
  end

  def self.find_any2(input : Bytes, first : UInt8, second : UInt8) : Int32?
    SIMD.position_or_nil(any2_position(input, first, second))
  end

  def self.find_any3(input : Bytes, first : UInt8, second : UInt8, third : UInt8) : Int32?
    return Scalar.find_any3(input, first, second, third) if input.size < WIDTH

    first_match(input,
      "dup v1.16b, ${7:w}
       dup v2.16b, ${8:w}
       dup v3.16b, ${9:w}",
      "cmeq v0.16b, @, v1.16b
       cmeq v4.16b, @, v2.16b
       cmeq @, @, v3.16b
       orr v0.16b, v0.16b, v4.16b
       orr @, v0.16b, @",
      [first.to_u32, second.to_u32, third.to_u32], ["v0", "v1", "v2", "v3", "v4"])
  end

  def self.find_any4(input : Bytes, n0 : UInt8, n1 : UInt8, n2 : UInt8, n3 : UInt8) : Int32?
    return Scalar.find_any4(input, n0, n1, n2, n3) if input.size < WIDTH

    first_match(input,
      "dup v1.16b, ${7:w}
       dup v2.16b, ${8:w}
       dup v3.16b, ${9:w}
       dup v4.16b, ${10:w}",
      "cmeq v0.16b, @, v1.16b
       cmeq v5.16b, @, v2.16b
       cmeq v6.16b, @, v3.16b
       cmeq @, @, v4.16b
       orr v0.16b, v0.16b, v5.16b
       orr v6.16b, v6.16b, @
       orr @, v0.16b, v6.16b",
      [n0.to_u32, n1.to_u32, n2.to_u32, n3.to_u32], ["v0", "v1", "v2", "v3", "v4", "v5", "v6"])
  end

  def self.find_byte_range(input : Bytes, low : UInt8, high : UInt8) : Int32?
    return Scalar.find_byte_range(input, low, high) if input.size < WIDTH

    # `x - low <= high - low`, unsigned: the dispatcher rejects `low > high`,
    # so `high - low` does not wrap.
    first_match(input,
      "dup v1.16b, ${7:w}
       dup v2.16b, ${8:w}",
      "sub @, @, v1.16b
       cmhs @, v2.16b, @",
      [low.to_u32, (high &- low).to_u32], ["v1", "v2"])
  end

  def self.count_byte_range(input : Bytes, low : UInt8, high : UInt8) : Int32
    ptr = input.to_unsafe
    lo = low.to_u32
    limit = (input.size & ~15).to_i64
    count = 0
    if limit > 0
      # As `count_equal_blocks` (NEON.cr), with the range test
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
           ldp q16, q17, [$1]
           ldp q18, q19, [$1, #32]
           add $1, $1, #64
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

  # :nodoc: The first byte of an input under 16 bytes that is in the set whose
  # 256-bit membership bitmap is `bitmap`. From four bytes, a load from each
  # end fills one vector; where they overlap, the lower lane of a byte comes
  # first. Each byte `c` takes byte `c >> 3` of the bitmap and tests bit
  # `c & 7`, which is exact for every set.
  @[AlwaysInline]
  def self.short_bitmap_position(input : Bytes, bitmap : Pointer(UInt64)) : Int64
    return_short_match(input,
      "ldp q1, q2, [$3]
       movi v3.16b, #7
       movi v4.16b, #1",
      "and v3.16b, v0.16b, v3.16b
       ushr v0.16b, v0.16b, #3
       ushl v3.16b, v4.16b, v3.16b
       tbl v0.16b, {v1.16b, v2.16b}, v0.16b
       cmtst v0.16b, v0.16b, v3.16b",
      [bitmap], ["v1", "v2", "v3", "v4"], position: true)
    ptr = input.to_unsafe
    i = 0_i64
    while i < input.size
      byte = ptr[i]
      return i if bitmap[byte >> 6].bit(byte & 63) == 1
      i &+= 1
    end
    -1_i64
  end

  # :nodoc: The first byte of `input`, which has at least 16, whose two entries
  # in `tables` share a bit. The tables are 16 entries for a byte's low four
  # bits, then 16 for its high four.
  @[AlwaysInline]
  def self.exact_tables_position(input : Bytes, tables : Pointer(UInt8)) : Int64
    first_match(input,
      "ldp q1, q2, [$7]
       movi v3.16b, #0x0f",
      "and v0.16b, @, v3.16b
       ushr @, @, #4
       tbl v0.16b, {v1.16b}, v0.16b
       tbl @, {v2.16b}, @
       cmtst @, v0.16b, @",
      [tables], ["v0", "v1", "v2", "v3"], position: true)
  end

  private def self.count_nibble_lut(input : Bytes, tables : Pointer(UInt8), byte_class : SIMD::Byte::Class) : Int32
    ptr = input.to_unsafe
    limit = (input.size & ~15).to_i64
    count = 0
    if limit > 0
      # As `count_equal_blocks` (NEON.cr): a byte is in the class when its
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
              : "r"(ptr), "r"(ptr + (input.size & ~63)), "r"(ptr + limit), "r"(tables), "r"(tables + 16)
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

  def self.find_byte_class(input : Bytes, byte_class : SIMD::Byte::Class) : Int32?
    return find_byte_range(input, 0x30_u8, 0x39_u8) if byte_class.ascii_digit?
    return Scalar.find_byte_class(input, byte_class) if input.size < WIDTH

    case byte_class
    when .ascii_whitespace?
      tables = WHITESPACE_TABLES
      SIMD.position_or_nil(exact_tables_position(input, tables.to_unsafe))
    when .ascii_hexadecimal_digit?
      tables = HEX_TABLES
      SIMD.position_or_nil(exact_tables_position(input, tables.to_unsafe))
    when .ascii_identifier_start?
      tables = ID_START_TABLES
      SIMD.position_or_nil(exact_tables_position(input, tables.to_unsafe))
    when .ascii_identifier_continue?
      tables = ID_CONT_TABLES
      SIMD.position_or_nil(exact_tables_position(input, tables.to_unsafe))
    else
      Scalar.find_byte_class(input, byte_class)
    end
  end

  def self.count_byte_class(input : Bytes, byte_class : SIMD::Byte::Class) : Int32
    return count_byte_range(input, 0x30_u8, 0x39_u8) if byte_class.ascii_digit?
    return Scalar.count_byte_class(input, byte_class) if input.size < WIDTH

    case byte_class
    when .ascii_whitespace?
      tables = WHITESPACE_TABLES
      count_nibble_lut(input, tables.to_unsafe, byte_class)
    when .ascii_hexadecimal_digit?
      tables = HEX_TABLES
      count_nibble_lut(input, tables.to_unsafe, byte_class)
    when .ascii_identifier_start?
      tables = ID_START_TABLES
      count_nibble_lut(input, tables.to_unsafe, byte_class)
    when .ascii_identifier_continue?
      tables = ID_CONT_TABLES
      count_nibble_lut(input, tables.to_unsafe, byte_class)
    else
      Scalar.count_byte_class(input, byte_class)
    end
  end

  # `tables` as `exact_tables_position` takes them, for the set in `bitmap`.
  def self.nibble_exact_position(haystack : Bytes, tables : Pointer(UInt8), bitmap : Pointer(UInt64)) : Int64
    return short_bitmap_position(haystack, bitmap) if haystack.size < WIDTH

    exact_tables_position(haystack, tables)
  end

  def self.find_any_nibble_verified(haystack : Bytes, lo_lut : Pointer(UInt8), hi_lut : Pointer(UInt8), bitmap : Pointer(UInt64)) : Int32?
    return SIMD.position_or_nil(short_bitmap_position(haystack, bitmap)) if haystack.size < WIDTH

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
