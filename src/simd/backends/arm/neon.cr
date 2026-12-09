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
      # From 64 bytes the 64-byte step (label 8) runs: four vectors, their
      # compares or-ed and folded by `umaxp` into one word to test, a match
      # then located vector by vector. It returns to the 16-byte loop for the
      # last 16 to 63 bytes, overlapping bytes already searched, or to the
      # not-found exit when it consumed the whole input. It sits after that
      # exit. The first vector is tested before anything else, so the 64-byte
      # step adds no instructions for a 16-byte input; from 64 bytes the step
      # starts at 0 and tests those 16 bytes again. The other NEON find
      # kernels (here and in neon/byte_search.cr) share the layout;
      # `first_mismatch`, `find_any2`/`3`/`4` and the nibble-LUT kernel test
      # `last >= 48` before the first vector instead, which measured as fast.
      tmp = 0_i64
      asm("dup v1.16b, ${5:w}
           mov $0, #0
           ldr q0, [$3]
           cmeq v0.16b, v0.16b, v1.16b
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
           cmeq v0.16b, v0.16b, v1.16b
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
           cmeq v16.16b, v16.16b, v1.16b
           cmeq v17.16b, v17.16b, v1.16b
           cmeq v18.16b, v18.16b, v1.16b
           cmeq v19.16b, v19.16b, v1.16b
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
              : "r"(ptr), "r"(last), "r"(value)
              : "v0", "v1", "v16", "v17", "v18", "v19", "v20", "v21", "cc", "memory"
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
    limit = (input.size & ~15).to_i64
    count = 0
    if limit > 0
      count = count_equal_blocks(ptr, (input.size & ~63).to_i64, limit, needle.to_u32)
    end
    i = limit.to_i32
    while i < input.size
      count += 1 if input[i] == needle
      i += 1
    end
    count
  end

  # Counts the bytes equal to `value` in the first `limit` bytes of `ptr`
  # (`limit` a multiple of 16, `limit64` of 64, `limit64 <= limit`). A
  # match compares to -1, so subtracting the comparison counts it in its byte
  # lane: four lanes per 64-byte step, at most 255 steps (16,320 bytes)
  # before they widen into 32-bit lanes, then 16-byte steps, at most three,
  # whose lanes (at most 3 each) one byte-wide `addv` sums. An `addv` and
  # `umov` every 16 bytes would chain each block to the last.
  @[AlwaysInline]
  private def self.count_equal_blocks(ptr : Pointer(UInt8), limit64 : Int64, limit : Int64, value : UInt32) : Int32
    total = 0_u32
    cur = ptr
    chunk_end = ptr
    asm("dup v1.16b, ${6:w}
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
         cmeq v16.16b, v16.16b, v1.16b
         cmeq v17.16b, v17.16b, v1.16b
         cmeq v18.16b, v18.16b, v1.16b
         cmeq v19.16b, v19.16b, v1.16b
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
         cmeq v16.16b, v16.16b, v1.16b
         sub v20.16b, v20.16b, v16.16b
         cmp $1, $5
         b.lo 6b
         addv b20, v20.16b
         umov ${2:w}, v20.b[0]
         add ${0:w}, ${0:w}, ${2:w}
         7:"
            : "=&r"(total), "=&r"(cur), "=&r"(chunk_end)
            : "r"(ptr), "r"(ptr + limit64), "r"(ptr + limit), "r"(value)
            : "v1", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "cc", "memory"
            : "volatile")
    total.to_i32
  end

  def self.first_non_ascii(input : Bytes) : Int32?
    ptr = input.to_unsafe
    if input.size >= WIDTH
      last = (input.size - WIDTH).to_i64
      match_offset = -1_i64
      bits = 0_u64
      tmp = 0_i64
      asm("mov $0, #0
           ldr q0, [$3]
           cmlt v0.16b, v0.16b, #0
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
           cmlt v0.16b, v0.16b, #0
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
           cmlt v16.16b, v16.16b, #0
           cmlt v17.16b, v17.16b, #0
           cmlt v18.16b, v18.16b, #0
           cmlt v19.16b, v19.16b, #0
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
              : "r"(ptr), "r"(last)
              : "v0", "v16", "v17", "v18", "v19", "v20", "v21", "cc", "memory"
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
