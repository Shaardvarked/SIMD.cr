# Indexed reads. NEON has no gather instruction, so the vector work is in the
# index check and in storing eight results at a time.
module SIMD::ARM::NEON
  # As `Scalar.max_index`. Reads the first and last vectors, which overlap,
  # instead of a scalar tail.
  @[AlwaysInline]
  def self.max_index(indices : Slice(Int32)) : UInt32
    return Scalar.max_index(indices) if indices.size < 4
    first = indices.to_unsafe
    left = indices.size.to_i64
    last = first + (left &- 4)
    max = 0_u32
    asm("cmp $2, #16
         b.hs 3f
         ldr q0, [$1]
         ldr q1, [$3]
         cmp $2, #8
         b.ls 2f                    // 4 to 8 indices
         ldr q2, [$1, #16]
         ldr q3, [$3, #-16]
         umax v0.4s, v0.4s, v2.4s
         umax v1.4s, v1.4s, v3.4s
         2:
         umax v0.4s, v0.4s, v1.4s
         b 6f
         3:
         ldp q0, q1, [$1]
         ldp q2, q3, [$1, #32]
         subs $2, $2, #32
         b.le 5f                    // the last 16 cover the rest
         4:
         ldp q4, q5, [$1, #64]
         ldp q6, q7, [$1, #96]
         add $1, $1, #64
         umax v0.4s, v0.4s, v4.4s
         umax v1.4s, v1.4s, v5.4s
         umax v2.4s, v2.4s, v6.4s
         umax v3.4s, v3.4s, v7.4s
         subs $2, $2, #16
         b.gt 4b
         5:
         ldp q4, q5, [$3, #-48]
         ldp q6, q7, [$3, #-16]
         umax v0.4s, v0.4s, v4.4s
         umax v1.4s, v1.4s, v5.4s
         umax v2.4s, v2.4s, v6.4s
         umax v3.4s, v3.4s, v7.4s
         umax v0.4s, v0.4s, v1.4s
         umax v2.4s, v2.4s, v3.4s
         umax v0.4s, v0.4s, v2.4s
         6:
         umaxv s0, v0.4s
         fmov ${0:w}, s0"
            : "=r"(max), "=&r"(first), "=&r"(left)
            : "r"(last), "1"(first), "2"(left)
            : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "cc", "memory" : "volatile")
    max
  end

  # As `Scalar.gather`, eight elements a step from eight elements. An 8-byte
  # load reads two indices, and the first of each pair goes to lane 0 of its
  # vector, the second to lane 1. That leaves one 32-byte store for eight
  # results, where plain code makes four of 8 bytes.
  @[AlwaysInline]
  def self.gather(dst : Slice(UInt32), src : Slice(UInt32), indices : Slice(Int32)) : Nil
    return Scalar.gather(dst, src, indices) if indices.size < 8
    to, from, at = dst.to_unsafe, src.to_unsafe, indices.to_unsafe
    left = indices.size.to_i64 &- 8 # those before the last block
    {% begin %}
      asm("cbz $2, 2f
           1:
           {% for last in [false, true] %}
             {% if last %}
               2:                       // the last eight, over the end of the others
               add $0, $0, $2, lsl #2
               add $1, $1, $2, lsl #2
             {% end %}
             ldp x8, x9, [$1]
             ldp x10, x11, [$1, #16]
             lsr x12, x8, #32
             lsr x13, x9, #32
             lsr x14, x10, #32
             lsr x15, x11, #32
             add x12, $3, x12, lsl #2
             add x13, $3, x13, lsl #2
             add x14, $3, x14, lsl #2
             add x15, $3, x15, lsl #2
             ldr s0, [$3, w8, uxtw #2]
             ldr s1, [$3, w9, uxtw #2]
             ldr s2, [$3, w10, uxtw #2]
             ldr s3, [$3, w11, uxtw #2]
             ld1 {v0.s}[1], [x12]
             ld1 {v1.s}[1], [x13]
             ld1 {v2.s}[1], [x14]
             ld1 {v3.s}[1], [x15]
             zip1 v0.2d, v0.2d, v1.2d
             zip1 v2.2d, v2.2d, v3.2d
             stp q0, q2, [$0]
             {% unless last %}
               add $0, $0, #32
               add $1, $1, #32
               subs $2, $2, #8
               b.hi 1b
             {% end %}
           {% end %}"
              : "=&r"(to), "=&r"(at), "=&r"(left)
              : "r"(from), "0"(to), "1"(at), "2"(left)
              : "x8", "x9", "x10", "x11", "x12", "x13", "x14", "x15", "v0", "v1", "v2", "v3", "cc", "memory" : "volatile")
    {% end %}
  end
end
