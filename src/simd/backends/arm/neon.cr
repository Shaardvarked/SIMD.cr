# AArch64 Advanced SIMD/NEON: baseline 128-bit kernels. No SVE/SVE2 code is
# emitted on platforms that do not support those optional instruction sets.

# :nodoc:
module SIMD::ARM
end

# :nodoc:
module SIMD::ARM::NEON
  WIDTH = 16

  def self.find_byte(input : Bytes, needle : UInt8) : Int32?
    ptr = input.to_unsafe
    value = needle.to_u32
    if input.size >= WIDTH
      last = (input.size - WIDTH).to_i64
      match_offset = -1_i64
      bits = 0_u64
      # Compress 16 byte-comparison masks into 4-bit nibbles via shrn, then
      # extract the earliest matching lane directly with rbit + clz + lsr #2.
      asm("dup v1.16b, ${4:w}
           mov $0, #0
           1:
           ldr q0, [$2, $0]
           cmeq v0.16b, v0.16b, v1.16b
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
              : "r"(ptr), "r"(last), "r"(value)
              : "v0", "v1", "cc", "memory"
              : "volatile")
      return match_offset >= 0 ? match_offset.to_i32 : nil
    end
    i = 0
    while i < input.size
      return i if input[i] == needle
      i += 1
    end
    nil
  end

  def self.count_byte(input : Bytes, needle : UInt8) : Int32
    ptr = input.to_unsafe
    value = needle.to_u32
    limit = (input.size & ~15).to_i64
    count = 0
    if limit > 0
      total = 0_i64
      offset = 0_i64
      block_count = 0_u64
      # Per-byte 0xff comparisons are shifted into zero-or-one lanes; addv
      # then sums at most 16, so the byte-lane reduction cannot overflow.
      asm("dup v1.16b, ${5:w}
           mov $0, #0
           mov $1, #0
           1:
           ldr q0, [$3, $1]
           cmeq v0.16b, v0.16b, v1.16b
           ushr v0.16b, v0.16b, #7
           addv b0, v0.16b
           umov ${2:w}, v0.b[0]
           add $0, $0, $2
           add $1, $1, #16
           cmp $1, $4
           b.lo 1b"
              : "=&r"(total), "=&r"(offset), "=&r"(block_count)
              : "r"(ptr), "r"(limit), "r"(value)
              : "v0", "v1", "cc", "memory"
              : "volatile")
      count = total.to_i32
    end
    i = limit.to_i32
    while i < input.size
      count += 1 if input[i] == needle
      i += 1
    end
    count
  end

  def self.first_non_ascii(input : Bytes) : Int32?
    ptr = input.to_unsafe
    if input.size >= WIDTH
      last = (input.size - WIDTH).to_i64
      match_offset = -1_i64
      bits = 0_u64
      asm("mov $0, #0
           1:
           ldr q0, [$2, $0]
           cmlt v0.16b, v0.16b, #0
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
              : "r"(ptr), "r"(last)
              : "v0", "cc", "memory"
              : "volatile")
      return match_offset >= 0 ? match_offset.to_i32 : nil
    end
    i = 0
    while i < input.size
      return i if input[i] >= 128_u8
      i += 1
    end
    nil
  end

  def self.xor!(input : Bytes, mask : UInt8) : Nil
    ptr = input.to_unsafe
    value = mask.to_u32
    limit = (input.size & ~15).to_i64
    if limit > 0
      offset = 0_i64
      asm("dup v1.16b, ${3:w}
           mov $0, #0
           1:
           ldr q0, [$1, $0]
           eor v0.16b, v0.16b, v1.16b
           str q0, [$1, $0]
           add $0, $0, #16
           cmp $0, $2
           b.lo 1b"
              : "=&r"(offset)
              : "r"(ptr), "r"(limit), "r"(value)
              : "v0", "v1", "cc", "memory"
              : "volatile")
    end
    i = limit.to_i32
    while i < input.size
      input[i] ^= mask
      i += 1
    end
  end

  def self.add(dst : Slice(Float32), a : Slice(Float32), b : Slice(Float32)) : Nil
    dest = dst.to_unsafe
    left = a.to_unsafe
    right = b.to_unsafe
    vec_elems = dst.size & ~3
    if vec_elems > 0
      limit_bytes = vec_elems.to_i64 * 4
      offset = 0_i64
      asm("mov $0, #0
           1:
           ldr q0, [$2, $0]
           ldr q1, [$3, $0]
           fadd v0.4s, v0.4s, v1.4s
           str q0, [$1, $0]
           add $0, $0, #16
           cmp $0, $4
           b.lo 1b"
              : "=&r"(offset)
              : "r"(dest), "r"(left), "r"(right), "r"(limit_bytes)
              : "v0", "v1", "cc", "memory"
              : "volatile")
    end
    i = vec_elems
    while i < dst.size
      dst[i] = a[i] + b[i]
      i += 1
    end
  end

  def self.mul(dst : Slice(Float32), a : Slice(Float32), b : Slice(Float32)) : Nil
    dest = dst.to_unsafe
    left = a.to_unsafe
    right = b.to_unsafe
    vec_elems = dst.size & ~3
    if vec_elems > 0
      limit_bytes = vec_elems.to_i64 * 4
      offset = 0_i64
      asm("mov $0, #0
           1:
           ldr q0, [$2, $0]
           ldr q1, [$3, $0]
           fmul v0.4s, v0.4s, v1.4s
           str q0, [$1, $0]
           add $0, $0, #16
           cmp $0, $4
           b.lo 1b"
              : "=&r"(offset)
              : "r"(dest), "r"(left), "r"(right), "r"(limit_bytes)
              : "v0", "v1", "cc", "memory"
              : "volatile")
    end
    i = vec_elems
    while i < dst.size
      dst[i] = a[i] * b[i]
      i += 1
    end
  end
end
