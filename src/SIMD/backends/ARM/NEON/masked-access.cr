# Masked loads and masked scatters. NEON has no masked access, so each lane gets
# the place of its element or, where it is off, of a local variable. One `msr` puts
# four mask bits in the condition flags, and four `csel` pick the places: lane 0
# by V, 1 by C, 2 by Z and 3 by N.
#
# `masked_store` runs plain Crystal, which was as fast, and so does the masked
# `gather` after `max_active_index` has checked its indices.
module SIMD::ARM::NEON
  # As `Scalar.masked_load`. Needs 8 lanes.
  @[AlwaysInline]
  def self.masked_load(dst : Slice(UInt32), src : Slice(UInt32), mask : Bytes, fill : UInt32) : Nil
    to, from, bits, n = dst.to_unsafe, src.to_unsafe, mask.to_unsafe, dst.size.to_i64
    room = uninitialized UInt32[16]
    spare = room.to_unsafe
    # For `StaticArray.new(fill)` LLVM can call `memset_pattern16` on macOS and copy
    # the result, which costs 5 to 10 cycles.
    asm("dup v0.4s, ${1:w}
         stp q0, q0, [$0]
         stp q0, q0, [$0, #32]" :: "r"(spare), "r"(fill) : "v0", "memory" : "volatile")
    if n < 16
      masked_blocks("load", to, from, spare, bits, n, spare, 8)
    else
      masked_blocks("load", to, from, spare, bits, n, spare, 16)
    end
  end

  # As `Scalar.scatter` with a mask. Needs 8 lanes, and every active index checked.
  @[AlwaysInline]
  def self.scatter(dst : Slice(UInt32), src : Slice(UInt32), indices : Slice(Int32), mask : Bytes) : Nil
    base, from, bits, n = dst.to_unsafe, src.to_unsafe, mask.to_unsafe, src.size.to_i64
    at = indices.to_unsafe.as(UInt32*)
    room = uninitialized UInt8[8]
    aside = Scalar.beside(room.to_unsafe, base)
    # In elements from `base`.
    other = (aside.address &- base.address).to_i64! >> 2
    if n < 16
      masked_blocks("scatter", at, from, base, bits, n, other, 8)
    else
      masked_blocks("scatter", at, from, base, bits, n, other, 16)
    end
  end

  # `width` lanes a block, 8 or 16. The last block overlaps the one before it.
  # `to` and `from` are what a block steps through: results and values for "load",
  # indices and values for "scatter".
  private macro masked_blocks(op, to, from, base, mask, n, other, width)
    {% begin %}
      %to, %from, %mask, %left = {{to}}, {{from}}, {{mask}}, {{n}} &- {{width}}
      %tail = Scalar.mask_bits({{mask}}, %left, {{width}}_i64)
      asm("cbz $3, 2f
           1:
           {% for last in [false, true] %}
             {% if last %}
               2:
               add $0, $0, $3, lsl #2
               add $1, $1, $3, lsl #2
               mov w8, ${4:w}
             {% else %}
               {{(width == 16 ? "ldrh" : "ldrb").id}} w8, [$2]
             {% end %}
             {% for four in (width == 16 ? [0, 4, 8, 12] : [0, 4]) %}
               {% if op == "scatter" %}
                 ldp w10, w11, [$0, {{4 * four}}]
                 ldp w12, w13, [$0, {{4 * four + 8}}]
               {% end %}
               lsl w9, w8, #28
               {% unless four + 4 == width %}
                 lsr w8, w8, #4
               {% end %}
               msr nzcv, x9
               {% for flag, j in %w(vs cs eq mi) %}
                 csel x{{10 + j}}, {{(op == "scatter" ? "x#{10 + j}" : "$1").id}}, $5, {{flag.id}}
               {% end %}
               {% if op == "load" %}
                 {% for j in 0...4 %}
                   ldr w{{10 + j}}, [x{{10 + j}}, {{4 * (four + j)}}]
                 {% end %}
                 stp w10, w11, [$0, {{4 * four}}]
                 stp w12, w13, [$0, {{4 * four + 8}}]
               {% else %}
                 ldp w14, w15, [$1, {{4 * four}}]
                 ldp w16, w17, [$1, {{4 * four + 8}}]
                 {% for j in 0...4 %}
                   str w{{14 + j}}, [$6, x{{10 + j}}, lsl #2]
                 {% end %}
               {% end %}
             {% end %}
             {% unless last %}
               add $2, $2, {{width // 8}}
               add $0, $0, {{4 * width}}
               add $1, $1, {{4 * width}}
               subs $3, $3, {{width}}
               b.hi 1b
             {% end %}
           {% end %}"
              : "=&r"(%to), "=&r"(%from), "=&r"(%mask), "=&r"(%left)
              : "r"(%tail), "r"({{other}}), "r"({{base}}), "0"(%to), "1"(%from), "2"(%mask), "3"(%left)
              : "x8", "x9", "x10", "x11", "x12", "x13", {% if op == "scatter" %} "x14", "x15", "x16", "x17", {% end %} "cc", "memory" : "volatile")
    {% end %}
  end

  # As `Scalar.max_active_index`. Needs 8 lanes.
  @[AlwaysInline]
  def self.max_active_index(indices : Slice(Int32), mask : Bytes) : UInt32
    if indices.size < 16
      max_active_8(indices.to_unsafe, mask.to_unsafe, indices.size.to_i64)
    else
      max_active_16(indices.to_unsafe, mask.to_unsafe, indices.size.to_i64)
    end
  end

  # 8 to 15 lanes, as the first 8 and the last 8.
  @[AlwaysInline]
  private def self.max_active_8(at : Int32*, mask : UInt8*, n : Int64) : UInt32
    head = mask[0].to_u32!
    tail = Scalar.mask_bits(mask, n &- 8, 8_i64)
    last = at + (n &- 8)
    max = 0_u32
    powers = 0x0008000400020001_u64 # bits 0 to 3, one for each lane of a vector
    asm("fmov d16, $5
         ushll v16.4s, v16.4h, #0
         shl v17.4s, v16.4s, #4
         dup v2.4s, ${3:w}
         dup v3.4s, ${4:w}
         ldp q4, q5, [$1]
         ldp q6, q7, [$2]
         cmtst v20.4s, v2.4s, v16.4s
         cmtst v21.4s, v2.4s, v17.4s
         cmtst v22.4s, v3.4s, v16.4s
         cmtst v23.4s, v3.4s, v17.4s
         and v4.16b, v4.16b, v20.16b
         and v5.16b, v5.16b, v21.16b
         and v6.16b, v6.16b, v22.16b
         and v7.16b, v7.16b, v23.16b
         umax v4.4s, v4.4s, v5.4s
         umax v6.4s, v6.4s, v7.4s
         umax v4.4s, v4.4s, v6.4s
         umaxv s0, v4.4s
         fmov ${0:w}, s0"
            : "=r"(max)
            : "r"(at), "r"(last), "r"(head), "r"(tail), "r"(powers)
            : "v0", "v2", "v3", "v4", "v5", "v6", "v7", "v16", "v17", "v20", "v21", "v22", "v23", "memory" : "volatile")
    max
  end

  # 16 lanes a step, and the last 16 again. Needs 16.
  @[AlwaysInline]
  private def self.max_active_16(at : Int32*, mask : UInt8*, n : Int64) : UInt32
    tail = Scalar.mask_bits(mask, n &- 16, 16_i64)
    last = at + (n &- 16)
    max = 0_u32
    powers = 0x0008000400020001_u64
    {% begin %}
      asm("fmov d16, $6
           movi v0.2d, #0
           movi v1.2d, #0
           ushll v16.4s, v16.4h, #0
           shl v17.4s, v16.4s, #4
           shl v18.4s, v16.4s, #8
           shl v19.4s, v16.4s, #12
           subs $3, $3, #16
           b.le 2f
           1:
           {% for last_step in [false, true] %}
             {% if last_step %}
               2:
               dup v2.4s, ${5:w}
               ldp q4, q5, [$4]
               ldp q6, q7, [$4, #32]
             {% else %}
               ld1r {v2.8h}, [$2]
               ldp q4, q5, [$1]
               ldp q6, q7, [$1, #32]
               add $2, $2, #2
               add $1, $1, #64
             {% end %}
             {% for g in 0...4 %}
               cmtst v{{20 + g}}.4s, v2.4s, v{{16 + g}}.4s
             {% end %}
             {% for g in 0...4 %}
               and v{{4 + g}}.16b, v{{4 + g}}.16b, v{{20 + g}}.16b
             {% end %}
             umax v4.4s, v4.4s, v5.4s
             umax v6.4s, v6.4s, v7.4s
             umax v0.4s, v0.4s, v4.4s
             umax v1.4s, v1.4s, v6.4s
             {% unless last_step %}
               subs $3, $3, #16
               b.gt 1b
             {% end %}
           {% end %}
           umax v0.4s, v0.4s, v1.4s
           umaxv s0, v0.4s
           fmov ${0:w}, s0"
              : "=r"(max), "=&r"(at), "=&r"(mask), "=&r"(n)
              : "r"(last), "r"(tail), "r"(powers), "1"(at), "2"(mask), "3"(n)
              : "v0", "v1", "v2", "v4", "v5", "v6", "v7", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "cc", "memory" : "volatile")
    {% end %}
    max
  end
end
