# NEON candidates for the masked calls. The `_flags` kernels need 16 lanes or
# more, the others 8. The last block overlaps the one before it, and its mask
# bits come in `tail`.
#
# Only the `_select` kernels touch an inactive element. The others pick the place
# of the element or of a local variable with `csel`, so nothing branches on the
# mask. In the indexed ones the local sits at the same distance from a 4-byte
# boundary as the slice, so that one scaled offset reaches both.
#
# `_flags` puts four mask bits in the condition flags with one `msr`: lane 0 in
# V, 1 in C, 2 in Z and 3 in N. `_offset` tests one bit for each lane.
module Kernels
  # The largest active index, 16 lanes a step.
  @[AlwaysInline]
  def self.max_16(idx : Int32*, mask : UInt8*, n : Int64) : UInt32
    return max_8(idx, mask, n) if n < 16
    tail = bits(mask, n &- 16, 16_i64)
    last = idx + (n &- 16)
    max = 0_u32
    powers = 0x0008000400020001_u64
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
         ld1r {v2.8h}, [$2]
         ldp q4, q5, [$1]
         ldp q6, q7, [$1, #32]
         add $2, $2, #2
         add $1, $1, #64
         cmtst v20.4s, v2.4s, v16.4s
         cmtst v21.4s, v2.4s, v17.4s
         cmtst v22.4s, v2.4s, v18.4s
         cmtst v23.4s, v2.4s, v19.4s
         and v4.16b, v4.16b, v20.16b
         and v5.16b, v5.16b, v21.16b
         and v6.16b, v6.16b, v22.16b
         and v7.16b, v7.16b, v23.16b
         umax v4.4s, v4.4s, v5.4s
         umax v6.4s, v6.4s, v7.4s
         umax v0.4s, v0.4s, v4.4s
         umax v1.4s, v1.4s, v6.4s
         subs $3, $3, #16
         b.gt 1b
         2:
         dup v2.4s, ${5:w}
         ldp q4, q5, [$4]
         ldp q6, q7, [$4, #32]
         cmtst v20.4s, v2.4s, v16.4s
         cmtst v21.4s, v2.4s, v17.4s
         cmtst v22.4s, v2.4s, v18.4s
         cmtst v23.4s, v2.4s, v19.4s
         and v4.16b, v4.16b, v20.16b
         and v5.16b, v5.16b, v21.16b
         and v6.16b, v6.16b, v22.16b
         and v7.16b, v7.16b, v23.16b
         umax v4.4s, v4.4s, v5.4s
         umax v6.4s, v6.4s, v7.4s
         umax v0.4s, v0.4s, v1.4s
         umax v4.4s, v4.4s, v6.4s
         umax v0.4s, v0.4s, v4.4s
         umaxv s0, v0.4s
         fmov ${0:w}, s0"
            : "=r"(max), "=&r"(idx), "=&r"(mask), "=&r"(n)
            : "r"(last), "r"(tail), "r"(powers), "1"(idx), "2"(mask), "3"(n)
            : "v0", "v1", "v2", "v4", "v5", "v6", "v7", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "cc", "memory" : "volatile")
    max
  end

  # As `max_16` for 8 to 15 lanes.
  @[AlwaysInline]
  def self.max_8(idx : Int32*, mask : UInt8*, n : Int64) : UInt32
    head = mask[0].to_u32!
    tail = bits(mask, n &- 8, 8_i64)
    last = idx + (n &- 8)
    max = 0_u32
    powers = 0x0008000400020001_u64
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
            : "r"(idx), "r"(last), "r"(head), "r"(tail), "r"(powers)
            : "v0", "v2", "v3", "v4", "v5", "v6", "v7", "v16", "v17", "v20", "v21", "v22", "v23", "memory" : "volatile")
    max
  end

  # Whole vectors, then a select. Reads inactive `src` elements.
  @[AlwaysInline]
  def self.load_select(to : UInt32*, from : UInt32*, mask : UInt8*, n : Int64, fill : UInt32) : Nil
    tail = bits(mask, n &- 8, 8_i64)
    left = n &- 8
    powers = 0x0008000400020001_u64
    asm("fmov d16, $6
         ushll v16.4s, v16.4h, #0
         shl v17.4s, v16.4s, #4
         dup v18.4s, ${5:w}
         cbz $3, 2f
         1:
         ld1r {v0.8b}, [$2]
         ldp q2, q3, [$1]
         add $2, $2, #1
         add $1, $1, #32
         dup v0.4s, v0.s[0]
         cmtst v4.4s, v0.4s, v16.4s
         cmtst v5.4s, v0.4s, v17.4s
         bif v2.16b, v18.16b, v4.16b
         bif v3.16b, v18.16b, v5.16b
         stp q2, q3, [$0]
         add $0, $0, #32
         subs $3, $3, #8
         b.hi 1b
         2:
         add $0, $0, $3, lsl #2
         add $1, $1, $3, lsl #2
         dup v0.4s, ${4:w}
         ldp q2, q3, [$1]
         cmtst v4.4s, v0.4s, v16.4s
         cmtst v5.4s, v0.4s, v17.4s
         bif v2.16b, v18.16b, v4.16b
         bif v3.16b, v18.16b, v5.16b
         stp q2, q3, [$0]"
            : "=&r"(to), "=&r"(from), "=&r"(mask), "=&r"(left)
            : "r"(tail), "r"(fill), "r"(powers), "0"(to), "1"(from), "2"(mask), "3"(left)
            : "v0", "v2", "v3", "v4", "v5", "v16", "v17", "v18", "cc", "memory" : "volatile")
  end

  # The offset of the element or of `aside` from `from`. Seven registers hold
  # the offsets 4 to 28.
  @[AlwaysInline]
  def self.load_offset(to : UInt32*, from : UInt32*, mask : UInt8*, n : Int64, fill : UInt32) : Nil
    tail = bits(mask, n &- 8, 8_i64)
    left = n &- 8
    kept = fill
    aside = pointerof(kept)
    {% begin %}
      asm("mov x9, #4
           mov x10, #8
           mov x11, #12
           mov x12, #16
           mov x13, #20
           mov x14, #24
           mov x15, #28
           cbz $3, 2f
           1:
           {% for last in [false, true] %}
             {% if last %}
               2:
               add $0, $0, $3, lsl #2
               add $1, $1, $3, lsl #2
               mov w8, ${4:w}
             {% else %}
               ldrb w8, [$2]
             {% end %}
             sub x6, $5, $1
             {% for k in [0, 2, 4, 6] %}
               tst w8, {{1 << k}}
               csel x16, {{k == 0 ? "xzr".id : "x#{k + 8}".id}}, x6, ne
               tst w8, {{2 << k}}
               csel x17, x{{k + 9}}, x6, ne
               ldr w16, [$1, x16]
               ldr w17, [$1, x17]
               stp w16, w17, [$0, {{4 * k}}]
             {% end %}
             {% unless last %}
               add $2, $2, #1
               add $0, $0, #32
               add $1, $1, #32
               subs $3, $3, #8
               b.hi 1b
             {% end %}
           {% end %}"
              : "=&r"(to), "=&r"(from), "=&r"(mask), "=&r"(left)
              : "r"(tail), "r"(aside), "0"(to), "1"(from), "2"(mask), "3"(left)
              : "x6", "x8", "x9", "x10", "x11", "x12", "x13", "x14", "x15", "x16", "x17", "cc", "memory" : "volatile")
    {% end %}
  end

  @[AlwaysInline]
  def self.store_offset(to : UInt32*, from : UInt32*, mask : UInt8*, n : Int64) : Nil
    tail = bits(mask, n &- 8, 8_i64)
    left = n &- 8
    spare = 0_u32
    aside = pointerof(spare)
    {% begin %}
      asm("mov x9, #4
           mov x10, #8
           mov x11, #12
           mov x12, #16
           mov x13, #20
           mov x14, #24
           mov x15, #28
           cbz $3, 2f
           1:
           {% for last in [false, true] %}
             {% if last %}
               2:
               add $0, $0, $3, lsl #2
               add $1, $1, $3, lsl #2
               mov w8, ${4:w}
             {% else %}
               ldrb w8, [$2]
             {% end %}
             sub x6, $5, $0
             {% for k in [0, 2, 4, 6] %}
               ldp w5, w7, [$1, {{4 * k}}]
               tst w8, {{1 << k}}
               csel x16, {{k == 0 ? "xzr".id : "x#{k + 8}".id}}, x6, ne
               tst w8, {{2 << k}}
               csel x17, x{{k + 9}}, x6, ne
               str w5, [$0, x16]
               str w7, [$0, x17]
             {% end %}
             {% unless last %}
               add $2, $2, #1
               add $0, $0, #32
               add $1, $1, #32
               subs $3, $3, #8
               b.hi 1b
             {% end %}
           {% end %}"
              : "=&r"(to), "=&r"(from), "=&r"(mask), "=&r"(left)
              : "r"(tail), "r"(aside), "0"(to), "1"(from), "2"(mask), "3"(left)
              : "x5", "x6", "x7", "x8", "x9", "x10", "x11", "x12", "x13", "x14", "x15", "x16", "x17", "cc", "memory" : "volatile")
    {% end %}
  end

  # Inactive indices cleared to 0, read as the unmasked kernel does, then a
  # select. Reads `src[0]` for an inactive lane.
  @[AlwaysInline]
  def self.gather_select(to : UInt32*, from : UInt32*, idx : Int32*, mask : UInt8*, n : Int64, fill : UInt32) : Nil
    tail = bits(mask, n &- 8, 8_i64)
    left = n &- 8
    powers = 0x0008000400020001_u64
    {% begin %}
      asm("fmov d16, $7
           ushll v16.4s, v16.4h, #0
           shl v17.4s, v16.4s, #4
           dup v18.4s, ${6:w}
           cbz $3, 2f
           1:
           {% for last in [false, true] %}
             {% if last %}
               2:
               add $0, $0, $3, lsl #2
               add $1, $1, $3, lsl #2
               dup v4.4s, ${5:w}
             {% else %}
               ld1r {v4.8b}, [$2]
               dup v4.4s, v4.s[0]
             {% end %}
             ldp q6, q7, [$1]
             cmtst v5.4s, v4.4s, v17.4s
             cmtst v4.4s, v4.4s, v16.4s
             and v6.16b, v6.16b, v4.16b
             and v7.16b, v7.16b, v5.16b
             fmov x8, d6
             mov x9, v6.d[1]
             fmov x10, d7
             mov x11, v7.d[1]
             lsr x12, x8, #32
             lsr x13, x9, #32
             lsr x14, x10, #32
             lsr x15, x11, #32
             add x12, $4, x12, lsl #2
             add x13, $4, x13, lsl #2
             add x14, $4, x14, lsl #2
             add x15, $4, x15, lsl #2
             ldr s0, [$4, w8, uxtw #2]
             ldr s1, [$4, w9, uxtw #2]
             ldr s2, [$4, w10, uxtw #2]
             ldr s3, [$4, w11, uxtw #2]
             ld1 {v0.s}[1], [x12]
             ld1 {v1.s}[1], [x13]
             ld1 {v2.s}[1], [x14]
             ld1 {v3.s}[1], [x15]
             zip1 v0.2d, v0.2d, v1.2d
             zip1 v2.2d, v2.2d, v3.2d
             bif v0.16b, v18.16b, v4.16b
             bif v2.16b, v18.16b, v5.16b
             stp q0, q2, [$0]
             {% unless last %}
               add $2, $2, #1
               add $0, $0, #32
               add $1, $1, #32
               subs $3, $3, #8
               b.hi 1b
             {% end %}
           {% end %}"
              : "=&r"(to), "=&r"(idx), "=&r"(mask), "=&r"(left)
              : "r"(from), "r"(tail), "r"(fill), "r"(powers), "0"(to), "1"(idx), "2"(mask), "3"(left)
              : "x8", "x9", "x10", "x11", "x12", "x13", "x14", "x15", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v16", "v17", "v18", "cc", "memory" : "volatile")
    {% end %}
  end

  @[AlwaysInline]
  def self.gather_offset(to : UInt32*, from : UInt32*, idx : Int32*, mask : UInt8*, n : Int64, fill : UInt32) : Nil
    tail = bits(mask, n &- 8, 8_i64)
    left = n &- 8
    room = uninitialized UInt8[8]
    aside = beside(room.to_unsafe, from)
    SIMD::Unaligned.store(aside, UInt32, fill)
    other = (aside.address &- from.address).to_i64! >> 2
    {% begin %}
      asm("cbz $3, 2f
           1:
           {% for last in [false, true] %}
             {% if last %}
               2:
               add $0, $0, $3, lsl #2
               add $1, $1, $3, lsl #2
               mov w8, ${5:w}
             {% else %}
               ldrb w8, [$2]
             {% end %}
             {% for k in [0, 2, 4, 6] %}
               ldp w16, w17, [$1, {{4 * k}}]
               tst w8, {{1 << k}}
               csel x16, x16, $6, ne
               tst w8, {{2 << k}}
               csel x17, x17, $6, ne
               ldr w16, [$4, x16, lsl #2]
               ldr w17, [$4, x17, lsl #2]
               stp w16, w17, [$0, {{4 * k}}]
             {% end %}
             {% unless last %}
               add $2, $2, #1
               add $0, $0, #32
               add $1, $1, #32
               subs $3, $3, #8
               b.hi 1b
             {% end %}
           {% end %}"
              : "=&r"(to), "=&r"(idx), "=&r"(mask), "=&r"(left)
              : "r"(from), "r"(tail), "r"(other), "0"(to), "1"(idx), "2"(mask), "3"(left)
              : "x8", "x16", "x17", "cc", "memory" : "volatile")
    {% end %}
  end

  @[AlwaysInline]
  def self.scatter_offset(to : UInt32*, from : UInt32*, idx : Int32*, mask : UInt8*, n : Int64) : Nil
    tail = bits(mask, n &- 8, 8_i64)
    left = n &- 8
    room = uninitialized UInt8[8]
    aside = beside(room.to_unsafe, to)
    other = (aside.address &- to.address).to_i64! >> 2
    {% begin %}
      asm("cbz $3, 2f
           1:
           {% for last in [false, true] %}
             {% if last %}
               2:
               add $0, $0, $3, lsl #2
               add $1, $1, $3, lsl #2
               mov w8, ${5:w}
             {% else %}
               ldrb w8, [$2]
             {% end %}
             {% for k in [0, 2, 4, 6] %}
               ldp w16, w17, [$1, {{4 * k}}]
               ldp w9, w10, [$0, {{4 * k}}]
               tst w8, {{1 << k}}
               csel x16, x16, $6, ne
               tst w8, {{2 << k}}
               csel x17, x17, $6, ne
               str w9, [$4, x16, lsl #2]
               str w10, [$4, x17, lsl #2]
             {% end %}
             {% unless last %}
               add $2, $2, #1
               add $0, $0, #32
               add $1, $1, #32
               subs $3, $3, #8
               b.hi 1b
             {% end %}
           {% end %}"
              : "=&r"(from), "=&r"(idx), "=&r"(mask), "=&r"(left)
              : "r"(to), "r"(tail), "r"(other), "0"(from), "1"(idx), "2"(mask), "3"(left)
              : "x8", "x9", "x10", "x16", "x17", "cc", "memory" : "volatile")
    {% end %}
  end

  # The four `_flags` kernels. `other` is the local variable: 16 of them, one
  # for each lane of a block, in load and store, and an offset in elements from
  # `base` in gather and scatter.
  {% for op in %w(load store gather scatter) %}
    {% indexed = op == "gather" || op == "scatter" %}
    {% reads = op == "load" || op == "gather" %}
    @[AlwaysInline]
    def self.{{op.id}}_flags(to : UInt32*, from : UInt32*, idx : Int32*, mask : UInt8*, n : Int64, fill : UInt32) : Nil
      tail = bits(mask, n &- 16, 16_i64)
      left = n &- 16
      {% if indexed %}
        base = {{(reads ? "from" : "to").id}}
        room = uninitialized UInt8[8]
        aside = beside(room.to_unsafe, base)
        {% if reads %}
          SIMD::Unaligned.store(aside, UInt32, fill)
        {% end %}
        other = (aside.address &- base.address).to_i64! >> 2
        # The cursors: indices with results, or with values.
        {{(reads ? "from" : "to").id}} = idx.as(UInt32*)
      {% else %}
        aside = uninitialized UInt32[16]
        base = other = aside.to_unsafe
        {% if reads %}
          # For `StaticArray.new(fill)` LLVM can call `memset_pattern16` on
          # macOS and copy the result, which costs 5 to 10 cycles.
          asm("dup v0.4s, ${1:w}
               stp q0, q0, [$0]
               stp q0, q0, [$0, #32]" :: "r"(other), "r"(fill) : "v0", "memory" : "volatile")
        {% end %}
      {% end %}
      asm("cbz $3, 2f
           1:
           {% for last in [false, true] %}
             {% if last %}
               2:
               add $0, $0, $3, lsl #2
               add $1, $1, $3, lsl #2
               mov w8, ${4:w}
             {% else %}
               ldrh w8, [$2]
             {% end %}
             {% for four in [0, 4, 8, 12] %}
               {% if indexed %}
                 ldp w10, w11, [{{(reads ? "$1" : "$0").id}}, {{4 * four}}]
                 ldp w12, w13, [{{(reads ? "$1" : "$0").id}}, {{4 * four + 8}}]
               {% end %}
               lsl w9, w8, #28
               {% unless four == 12 %}
                 lsr w8, w8, #4
               {% end %}
               msr nzcv, x9
               {% for flag, j in %w(vs cs eq mi) %}
                 csel x{{10 + j}}, {{(indexed ? "x#{10 + j}" : reads ? "$1" : "$0").id}}, $5, {{flag.id}}
               {% end %}
               {% if reads %}
                 {% for j in 0...4 %}
                   ldr w{{10 + j}}, [{{(indexed ? "$6, x#{10 + j}, lsl #2" : "x#{10 + j}, #{4 * (four + j)}").id}}]
                 {% end %}
                 stp w10, w11, [$0, {{4 * four}}]
                 stp w12, w13, [$0, {{4 * four + 8}}]
               {% else %}
                 ldp w14, w15, [$1, {{4 * four}}]
                 ldp w16, w17, [$1, {{4 * four + 8}}]
                 {% for j in 0...4 %}
                   str w{{14 + j}}, [{{(indexed ? "$6, x#{10 + j}, lsl #2" : "x#{10 + j}, #{4 * (four + j)}").id}}]
                 {% end %}
               {% end %}
             {% end %}
             {% unless last %}
               add $2, $2, #2
               add $0, $0, #64
               add $1, $1, #64
               subs $3, $3, #16
               b.hi 1b
             {% end %}
           {% end %}"
              : "=&r"(to), "=&r"(from), "=&r"(mask), "=&r"(left)
              : "r"(tail), "r"(other), "r"(base), "0"(to), "1"(from), "2"(mask), "3"(left)
              : "x8", "x9", "x10", "x11", "x12", "x13", {% unless reads %} "x14", "x15", "x16", "x17", {% end %} "cc", "memory" : "volatile")
    end
  {% end %}
end

module Sides
  {% for op in %w(load store gather scatter) %}
    {% indexed = op == "gather" || op == "scatter" %}
    {% reads = op == "load" || op == "gather" %}
    side({{op}}, "neon flags") do
      return {{op.id}}_neon_offset(dst, src, idx, mask) if n < 16
      {% if indexed %}
        reject(Kernels.max_16(x, m, n), {{(reads ? "src" : "dst").id}}.size)
      {% end %}
      Kernels.{{op.id}}_flags(d, s, x, m, n, fill)
    end
  {% end %}

  c_side("load", "c hand*", c_load_hand_any)
  side("load", "neon select*") do
    return load_plain_short(dst, src, idx, mask) if n < 8
    Kernels.load_select(d, s, m, n, fill)
  end
  side("load", "neon offset") do
    return load_plain_short(dst, src, idx, mask) if n < 8
    Kernels.load_offset(d, s, m, n, fill)
  end
  # The same code again, to show how far two copies of it differ.
  side("load", "neon offset again") do
    return load_plain_short(dst, src, idx, mask) if n < 8
    Kernels.load_offset(d, s, m, n, fill)
  end

  side("store", "neon offset") do
    return store_plain_bits(dst, src, idx, mask) if n < 8
    Kernels.store_offset(d, s, m, n)
  end

  c_side("gather", "c hand*", c_gather_hand_any)
  side("gather", "neon select*") do
    return gather_plain_bits(dst, src, idx, mask) if n < 8 || src.empty?
    reject(Kernels.max_16(x, m, n), src.size)
    Kernels.gather_select(d, s, x, m, n, fill)
  end
  side("gather", "neon offset") do
    return gather_plain_bits(dst, src, idx, mask) if n < 8
    reject(Kernels.max_16(x, m, n), src.size)
    Kernels.gather_offset(d, s, x, m, n, fill)
  end

  side("scatter", "neon offset") do
    return scatter_plain_bits(dst, src, idx, mask) if n < 8
    reject(Kernels.max_16(x, m, n), dst.size)
    Kernels.scatter_offset(d, s, x, m, n)
  end
end
