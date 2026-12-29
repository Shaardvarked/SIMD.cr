# AArch64 NEON packed Boolean mask codecs, validation, selection, and range masking.
module SIMD::ARM::NEON
  private PACKED_BIT_WEIGHTS = Bytes[
    1_u8, 2_u8, 4_u8, 8_u8, 16_u8, 32_u8, 64_u8, 128_u8,
    1_u8, 2_u8, 4_u8, 8_u8, 16_u8, 32_u8, 64_u8, 128_u8,
  ]

  private PACKED_U16_WEIGHTS = Bytes[
    1_u8, 0_u8, 2_u8, 0_u8, 4_u8, 0_u8, 8_u8, 0_u8,
    16_u8, 0_u8, 32_u8, 0_u8, 64_u8, 0_u8, 128_u8, 0_u8,
  ]

  private PACKED_UNPACK_SHUF = Bytes[
    0_u8, 0_u8, 0_u8, 0_u8, 0_u8, 0_u8, 0_u8, 0_u8,
    1_u8, 1_u8, 1_u8, 1_u8, 1_u8, 1_u8, 1_u8, 1_u8,
  ]

  # Validates all byte-lane mask values (0x00 or 0xff), including the scalar
  # tail, before any destination write occurs.
  def self.validate_mask_lanes!(lanes : Bytes) : Nil
    limit = (lanes.size & ~15).to_i64
    if limit > 0
      src = lanes.to_unsafe
      offset = 0_i64
      valid = 1_u32
      asm("movi v2.16b, #0xff
           mov $0, #0
           mov ${1:w}, #1
           1:
           ldr q0, [$2, $0]
           cmeq v1.16b, v0.16b, #0
           cmeq v0.16b, v0.16b, v2.16b
           orr v1.16b, v1.16b, v0.16b
           uminv b1, v1.16b
           umov ${1:w}, v1.b[0]
           cbz ${1:w}, 2f
           add $0, $0, #16
           cmp $0, $3
           b.lo 1b
           2:"
              : "=&r"(offset), "=&r"(valid)
              : "r"(src), "r"(limit)
              : "v0", "v1", "v2", "cc", "memory"
              : "volatile")
      raise ArgumentError.new("noncanonical lane mask") if valid == 0_u32
    end
    i = limit.to_i32
    while i < lanes.size
      value = lanes.unsafe_fetch(i)
      raise ArgumentError.new("noncanonical lane mask") unless value == 0_u8 || value == 0xff_u8
      i += 1
    end
  end

  # Validates all UInt16-lane mask values (0x0000 or 0xffff), including the
  # scalar tail, before any destination write occurs.
  def self.validate_mask_lanes!(lanes : Slice(UInt16)) : Nil
    vec_elems = lanes.size & ~7
    if vec_elems > 0
      src = lanes.to_unsafe
      limit_bytes = vec_elems.to_i64 * 2
      offset = 0_i64
      valid = 1_u32
      asm("movi v2.16b, #0xff
           mov $0, #0
           mov ${1:w}, #1
           1:
           ldr q0, [$2, $0]
           cmeq v1.8h, v0.8h, #0
           cmeq v0.8h, v0.8h, v2.8h
           orr v1.16b, v1.16b, v0.16b
           uminv h1, v1.8h
           umov ${1:w}, v1.h[0]
           cbz ${1:w}, 2f
           add $0, $0, #16
           cmp $0, $3
           b.lo 1b
           2:"
              : "=&r"(offset), "=&r"(valid)
              : "r"(src), "r"(limit_bytes)
              : "v0", "v1", "v2", "cc", "memory"
              : "volatile")
      raise ArgumentError.new("noncanonical lane mask") if valid == 0_u32
    end
    i = vec_elems
    while i < lanes.size
      value = SIMD::Unaligned.load(lanes.to_unsafe + i, UInt16)
      raise ArgumentError.new("noncanonical lane mask") unless value == 0_u16 || value == 0xffff_u16
      i += 1
    end
  end

  def self.pack_mask(dst : Bytes, lanes : Bytes) : Nil
    limit = (lanes.size & ~15).to_i64
    if limit > 0
      dest = dst.to_unsafe
      src = lanes.to_unsafe
      w_ptr = PACKED_BIT_WEIGHTS.to_unsafe
      offset = 0_i64
      packed_off = 0_i64
      asm("ldr q1, [$4]
           mov $0, #0
           mov $1, #0
           1:
           ldr q0, [$3, $0]
           and v0.16b, v0.16b, v1.16b
           addp v0.16b, v0.16b, v0.16b
           addp v0.16b, v0.16b, v0.16b
           addp v0.16b, v0.16b, v0.16b
           str h0, [$2, $1]
           add $0, $0, #16
           add $1, $1, #2
           cmp $0, $5
           b.lo 1b"
              : "=&r"(offset), "=&r"(packed_off)
              : "r"(dest), "r"(src), "r"(w_ptr), "r"(limit)
              : "v0", "v1", "cc", "memory"
              : "volatile")
    end
    i = limit.to_i32
    tail = 0_u8
    while i < lanes.size
      tail |= 1_u8 << (i & 7) if lanes.unsafe_fetch(i) == 0xff_u8
      if (i & 7) == 7
        dst[i >> 3] = tail
        tail = 0_u8
      end
      i += 1
    end
    dst[lanes.size >> 3] = tail if (lanes.size & 7) != 0
  end

  def self.pack_mask_u16(dst : Bytes, lanes : Slice(UInt16)) : Nil
    vec_elems = lanes.size & ~7
    if vec_elems > 0
      dest = dst.to_unsafe
      src = lanes.to_unsafe
      w_ptr = PACKED_U16_WEIGHTS.to_unsafe
      limit_bytes = vec_elems.to_i64 * 2
      offset = 0_i64
      packed_off = 0_i64
      asm("ldr q1, [$4]
           mov $0, #0
           mov $1, #0
           1:
           ldr q0, [$3, $0]
           and v0.16b, v0.16b, v1.16b
           addv h0, v0.8h
           str b0, [$2, $1]
           add $0, $0, #16
           add $1, $1, #1
           cmp $0, $5
           b.lo 1b"
              : "=&r"(offset), "=&r"(packed_off)
              : "r"(dest), "r"(src), "r"(w_ptr), "r"(limit_bytes)
              : "v0", "v1", "cc", "memory"
              : "volatile")
    end
    i = vec_elems
    tail = 0_u8
    while i < lanes.size
      tail |= 1_u8 << (i & 7) if SIMD::Unaligned.load(lanes.to_unsafe + i, UInt16) == 0xffff_u16
      if (i & 7) == 7
        dst[i >> 3] = tail
        tail = 0_u8
      end
      i += 1
    end
    dst[lanes.size >> 3] = tail if (lanes.size & 7) != 0
  end

  def self.unpack_mask(dst : Bytes, packed : Bytes) : Nil
    limit = (dst.size & ~15).to_i64
    if limit > 0
      dest = dst.to_unsafe
      src = packed.to_unsafe
      shuf_ptr = PACKED_UNPACK_SHUF.to_unsafe
      bits_ptr = PACKED_BIT_WEIGHTS.to_unsafe
      offset = 0_i64
      packed_off = 0_i64
      asm("ldr q3, [$4]
           ldr q4, [$5]
           mov $0, #0
           mov $1, #0
           1:
           ldr h0, [$3, $1]
           tbl v0.16b, {v0.16b}, v3.16b
           cmtst v0.16b, v0.16b, v4.16b
           str q0, [$2, $0]
           add $0, $0, #16
           add $1, $1, #2
           cmp $0, $6
           b.lo 1b"
              : "=&r"(offset), "=&r"(packed_off)
              : "r"(dest), "r"(src), "r"(shuf_ptr), "r"(bits_ptr), "r"(limit)
              : "v0", "v3", "v4", "cc", "memory"
              : "volatile")
    end
    i = limit.to_i32
    while i < dst.size
      dst[i] = (packed.unsafe_fetch(i >> 3) & (1_u8 << (i & 7))) == 0 ? 0_u8 : 0xff_u8
      i += 1
    end
  end

  def self.select_mask_packed(dst : Bytes, packed : Bytes, yes : Bytes, no : Bytes) : Nil
    limit = (dst.size & ~15).to_i64
    if limit > 0
      dest = dst.to_unsafe
      p_ptr = packed.to_unsafe
      y_ptr = yes.to_unsafe
      n_ptr = no.to_unsafe
      shuf_ptr = PACKED_UNPACK_SHUF.to_unsafe
      bits_ptr = PACKED_BIT_WEIGHTS.to_unsafe
      offset = 0_i64
      packed_off = 0_i64
      asm("ldr q3, [$6]
           ldr q4, [$7]
           mov $0, #0
           mov $1, #0
           1:
           ldr h0, [$3, $1]
           tbl v0.16b, {v0.16b}, v3.16b
           cmtst v0.16b, v0.16b, v4.16b
           ldr q1, [$4, $0]
           ldr q2, [$5, $0]
           bsl v0.16b, v1.16b, v2.16b
           str q0, [$2, $0]
           add $0, $0, #16
           add $1, $1, #2
           cmp $0, $8
           b.lo 1b"
              : "=&r"(offset), "=&r"(packed_off)
              : "r"(dest), "r"(p_ptr), "r"(y_ptr), "r"(n_ptr), "r"(shuf_ptr), "r"(bits_ptr), "r"(limit)
              : "v0", "v1", "v2", "v3", "v4", "cc", "memory"
              : "volatile")
    end
    i = limit.to_i32
    while i < dst.size
      dst[i] = (packed.unsafe_fetch(i >> 3) & (1_u8 << (i & 7))) == 0 ? no.unsafe_fetch(i) : yes.unsafe_fetch(i)
      i += 1
    end
  end

  def self.range_mask_packed(dst : Bytes, input : Bytes, low : UInt8, high : UInt8) : Int32?
    limit = (input.size & ~15).to_i64
    first = nil.as(Int32?)
    if limit > 0
      dest = dst.to_unsafe
      src = input.to_unsafe
      w_ptr = PACKED_BIT_WEIGHTS.to_unsafe
      lo = low.to_u32
      hi = high.to_u32
      offset = 0_i64
      packed_off = 0_i64
      first_match = -1_i64
      tmp = 0_u64
      asm("dup v1.16b, ${7:w}
           dup v2.16b, ${8:w}
           ldr q3, [$6]
           mov $0, #0
           mov $1, #0
           mov $2, #-1
           1:
           ldr q0, [$5, $0]
           cmhs v4.16b, v0.16b, v1.16b
           cmhs v5.16b, v2.16b, v0.16b
           and v0.16b, v4.16b, v5.16b
           and v0.16b, v0.16b, v3.16b
           addp v0.16b, v0.16b, v0.16b
           addp v0.16b, v0.16b, v0.16b
           addp v0.16b, v0.16b, v0.16b
           str h0, [$4, $1]
           cmp $2, #0
           b.ge 2f
           umov ${3:w}, v0.h[0]
           cbz ${3:w}, 2f
           rbit ${3:w}, ${3:w}
           clz ${3:w}, ${3:w}
           add $2, $0, $3
           2:
           add $0, $0, #16
           add $1, $1, #2
           cmp $0, $9
           b.lo 1b"
              : "=&r"(offset), "=&r"(packed_off), "=&r"(first_match), "=&r"(tmp)
              : "r"(dest), "r"(src), "r"(w_ptr), "r"(lo), "r"(hi), "r"(limit)
              : "v0", "v1", "v2", "v3", "v4", "v5", "cc", "memory"
              : "volatile")
      first = first_match.to_i32 if first_match >= 0
    end
    i = limit.to_i32
    byte = 0_u8
    while i < input.size
      value = input.unsafe_fetch(i)
      if value >= low && value <= high
        byte |= 1_u8 << (i & 7)
        first ||= i
      end
      if (i & 7) == 7
        dst[i >> 3] = byte
        byte = 0_u8
      end
      i += 1
    end
    dst[input.size >> 3] = byte if (input.size & 7) != 0
    first
  end
end
