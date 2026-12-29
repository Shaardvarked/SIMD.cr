# AArch64 NEON numeric, predicate, range clamp, ordered extrema, logical,
# lookup, and integer helper kernels.
# add(Float32) and mul(Float32) live in NEON.cr and are left out here to avoid
# duplicate method definitions.
module SIMD::ARM::NEON
  # :nodoc:
  # A slice method, inlined where it is called, around a kernel that takes the
  # three pointers and the length (`neon_loops`, NEON.cr).
  macro neon_binary_kernel(name, type, lanes, shape, opcode)
    @[AlwaysInline]
    def self.{{name.id}}(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}})) : Nil
      {{name.id}}_neon(dst.to_unsafe, a.to_unsafe, b.to_unsafe, dst.size)
    end

    @[AlwaysInline]
    def self.{{name.id}}_neon(dest : Pointer({{type}}), left : Pointer({{type}}), right : Pointer({{type}}), n : Int32) : Nil
      i = 0_i64
      neon_loops {{type}}, {{shape}}, 2, "{{opcode.id}} %A.%S, %A.%S, %B.%S"
      if i < n
        SIMD::Loops.numeric_tail({{name.id}}, {{type}}, {{lanes}}, dest, left, right, i, n)
      end
    end
  end

  # Wrapping integer add/sub (8..64-bit).
  {% for entry in [
                    {Int8, 16, "16b"},
                    {UInt8, 16, "16b"},
                    {Int16, 8, "8h"},
                    {UInt16, 8, "8h"},
                    {Int32, 4, "4s"},
                    {UInt32, 4, "4s"},
                    {Int64, 2, "2d"},
                    {UInt64, 2, "2d"},
                  ] %}
    neon_binary_kernel add, {{entry[0]}}, {{entry[1]}}, {{entry[2]}}, add
    neon_binary_kernel sub, {{entry[0]}}, {{entry[1]}}, {{entry[2]}}, sub
  {% end %}

  # Floating-point arithmetic (add/mul for Float32 are already in NEON.cr).
  neon_binary_kernel sub, Float32, 4, "4s", fsub
  neon_binary_kernel div, Float32, 4, "4s", fdiv
  neon_binary_kernel add, Float64, 2, "2d", fadd
  neon_binary_kernel sub, Float64, 2, "2d", fsub
  neon_binary_kernel mul, Float64, 2, "2d", fmul
  neon_binary_kernel div, Float64, 2, "2d", fdiv

  # Integer multiplication (16-bit).
  neon_binary_kernel mul, Int16, 8, "8h", mul
  neon_binary_kernel mul, UInt16, 8, "8h", mul

  # Saturating integer add/sub (8, 16, and 32-bit).
  neon_binary_kernel add_saturating, Int8, 16, "16b", sqadd
  neon_binary_kernel sub_saturating, Int8, 16, "16b", sqsub
  neon_binary_kernel add_saturating, UInt8, 16, "16b", uqadd
  neon_binary_kernel sub_saturating, UInt8, 16, "16b", uqsub
  neon_binary_kernel add_saturating, Int16, 8, "8h", sqadd
  neon_binary_kernel sub_saturating, Int16, 8, "8h", sqsub
  neon_binary_kernel add_saturating, UInt16, 8, "8h", uqadd
  neon_binary_kernel sub_saturating, UInt16, 8, "8h", uqsub
  neon_binary_kernel add_saturating, Int32, 4, "4s", sqadd
  neon_binary_kernel sub_saturating, Int32, 4, "4s", sqsub
  neon_binary_kernel add_saturating, UInt32, 4, "4s", uqadd
  neon_binary_kernel sub_saturating, UInt32, 4, "4s", uqsub

  # Bitwise binary operations across all integer widths.
  {% for entry in [
                    {Int8, 16},
                    {UInt8, 16},
                    {Int16, 8},
                    {UInt16, 8},
                    {Int32, 4},
                    {UInt32, 4},
                    {Int64, 2},
                    {UInt64, 2},
                  ] %}
    neon_binary_kernel bit_and, {{entry[0]}}, {{entry[1]}}, "16b", and
    neon_binary_kernel bit_or, {{entry[0]}}, {{entry[1]}}, "16b", orr
    neon_binary_kernel bit_xor, {{entry[0]}}, {{entry[1]}}, "16b", eor
  {% end %}

  # Integer min/max (8, 16, and 32-bit).
  neon_binary_kernel min, Int8, 16, "16b", smin
  neon_binary_kernel max, Int8, 16, "16b", smax
  neon_binary_kernel min, UInt8, 16, "16b", umin
  neon_binary_kernel max, UInt8, 16, "16b", umax
  neon_binary_kernel min, Int16, 8, "8h", smin
  neon_binary_kernel max, Int16, 8, "8h", smax
  neon_binary_kernel min, UInt16, 8, "8h", umin
  neon_binary_kernel max, UInt16, 8, "8h", umax
  neon_binary_kernel min, Int32, 4, "4s", smin
  neon_binary_kernel max, Int32, 4, "4s", smax
  neon_binary_kernel min, UInt32, 4, "4s", umin
  neon_binary_kernel max, UInt32, 4, "4s", umax

  # Wrapping absolute value (Int16).
  @[AlwaysInline]
  def self.abs_wrapping(dst : Slice(Int16), src : Slice(Int16)) : Nil
    abs_wrapping_neon(dst.to_unsafe, src.to_unsafe, dst.size)
  end

  @[AlwaysInline]
  def self.abs_wrapping_neon(dest : Pointer(Int16), left : Pointer(Int16), n : Int32) : Nil
    right = left
    i = 0_i64
    neon_loops Int16, "8h", 1, "abs %A.%S, %A.%S"
    if i < n
      SIMD::Loops.unary_tail(abs_wrapping, Int16, 8, dest, left, i, n)
    end
  end

  # Full-lane equality, greater-than, not-equal, and less-or-equal predicates.
  {% for entry in [
                    {Int8, 16, "16b", "cmgt", "cmge"},
                    {UInt8, 16, "16b", "cmhi", "cmhs"},
                    {Int16, 8, "8h", "cmgt", "cmge"},
                    {UInt16, 8, "8h", "cmhi", "cmhs"},
                    {Int32, 4, "4s", "cmgt", "cmge"},
                    {UInt32, 4, "4s", "cmhi", "cmhs"},
                  ] %}
    {% type = entry[0] %}
    {% lanes = entry[1] %}
    {% shape = entry[2] %}
    {% gt_op = entry[3] %}
    {% ge_op = entry[4] %}

    neon_binary_kernel equal_mask, {{type}}, {{lanes}}, {{shape}}, cmeq
    neon_binary_kernel greater_mask, {{type}}, {{lanes}}, {{shape}}, {{gt_op}}

    @[AlwaysInline]
    def self.not_equal_mask(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}})) : Nil
      not_equal_mask_neon(dst.to_unsafe, a.to_unsafe, b.to_unsafe, dst.size)
    end

    @[AlwaysInline]
    def self.not_equal_mask_neon(dest : Pointer({{type}}), left : Pointer({{type}}), right : Pointer({{type}}), n : Int32) : Nil
      i = 0_i64
      neon_loops {{type}}, {{shape}}, 2, "cmeq %A.%S, %A.%S, %B.%S
                                          mvn %A.%SB, %A.%SB"
      if i < n
        SIMD::Loops.numeric_tail(not_equal_mask, {{type}}, {{lanes}}, dest, left, right, i, n)
      end
    end

    @[AlwaysInline]
    def self.less_equal_mask(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}})) : Nil
      less_equal_mask_neon(dst.to_unsafe, a.to_unsafe, b.to_unsafe, dst.size)
    end

    @[AlwaysInline]
    def self.less_equal_mask_neon(dest : Pointer({{type}}), left : Pointer({{type}}), right : Pointer({{type}}), n : Int32) : Nil
      i = 0_i64
      neon_loops {{type}}, {{shape}}, 2, "{{ge_op.id}} %A.%S, %B.%S, %A.%S"
      if i < n
        SIMD::Loops.numeric_tail(less_equal_mask, {{type}}, {{lanes}}, dest, left, right, i, n)
      end
    end
  {% end %}

  # Per-lane clamp bound validation (pre-write) and clamp execution.
  {% for entry in [
                    {Int8, 16, "16b", "cmgt", "smax", "smin", "shrn v0.8b, v0.8h, #4", "", "add $0, $0, $1, lsr #2"},
                    {UInt8, 16, "16b", "cmhi", "umax", "umin", "shrn v0.8b, v0.8h, #4", "", "add $0, $0, $1, lsr #2"},
                    {Int16, 8, "8h", "cmgt", "smax", "smin", "shrn v0.8b, v0.8h, #4", "lsr $0, $0, #1", "add $0, $0, $1, lsr #3"},
                    {UInt16, 8, "8h", "cmhi", "umax", "umin", "shrn v0.8b, v0.8h, #4", "lsr $0, $0, #1", "add $0, $0, $1, lsr #3"},
                    {Int32, 4, "4s", "cmgt", "smax", "smin", "shrn v0.4h, v0.4s, #16", "lsr $0, $0, #2", "add $0, $0, $1, lsr #4"},
                    {UInt32, 4, "4s", "cmhi", "umax", "umin", "shrn v0.4h, v0.4s, #16", "lsr $0, $0, #2", "add $0, $0, $1, lsr #4"},
                  ] %}
    {% type = entry[0] %}
    {% lanes = entry[1] %}
    {% shape = entry[2] %}
    {% cmp_op = entry[3] %}
    {% max_op = entry[4] %}
    {% min_op = entry[5] %}
    {% shrn_op = entry[6] %}
    {% elem_shift_op = entry[7] %}
    {% add_lane_op = entry[8] %}

    def self.first_invalid_clamp_bound(low : Slice({{type}}), high : Slice({{type}})) : Int32?
      if low.size >= {{lanes}}
        lo_ptr = low.to_unsafe
        hi_ptr = high.to_unsafe
        last_bytes = (low.size - {{lanes}}).to_i64 * sizeof({{type}})
        match_idx = -1_i64
        bits = 0_u64
        asm("mov $0, #0
             1:
             ldr q0, [$2, $0]
             ldr q1, [$3, $0]
             {{cmp_op.id}} v0.{{shape.id}}, v0.{{shape.id}}, v1.{{shape.id}}
             {{shrn_op.id}}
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
             {{elem_shift_op.id}}
             {{add_lane_op.id}}
             4:"
                : "=&r"(match_idx), "=&r"(bits)
                : "r"(lo_ptr), "r"(hi_ptr), "r"(last_bytes)
                : "v0", "v1", "cc", "memory"
                : "volatile")
        # The last vector ends at low.size, so a match fits Int32.
        return match_idx >= 0 ? match_idx.to_i32! : nil
      end
      i = 0_i64
      while i < low.size
        lo = SIMD::Unaligned.load(low.to_unsafe + i, {{type}})
        hi = SIMD::Unaligned.load(high.to_unsafe + i, {{type}})
        return i.to_i32! if lo > hi
        i &+= 1
      end
      nil
    end

    @[AlwaysInline]
    def self.clamp(dst : Slice({{type}}), values : Slice({{type}}), low : Slice({{type}}), high : Slice({{type}})) : Nil
      clamp_neon(dst.to_unsafe, values.to_unsafe, low.to_unsafe, high.to_unsafe, dst.size)
    end

    @[AlwaysInline]
    def self.clamp_neon(dest : Pointer({{type}}), left : Pointer({{type}}), right : Pointer({{type}}), third : Pointer({{type}}), n : Int32) : Nil
      i = 0_i64
      neon_loops {{type}}, {{shape}}, 3, "{{max_op.id}} %A.%S, %A.%S, %B.%S
                                          {{min_op.id}} %A.%S, %A.%S, %C.%S", third: third
      # neon_loops leaves less than one vector. Bound the remainder so
      # LLVM doesn't emit an unreachable second vector loop when inlined.
      remaining = i < n ? (n.to_i64 &- i) & {{lanes - 1}}_i64 : 0_i64
      while remaining > 0
        value = SIMD::Unaligned.load(left + i, {{type}})
        lo = SIMD::Unaligned.load(right + i, {{type}})
        hi = SIMD::Unaligned.load(third + i, {{type}})
        bounded = value < lo ? lo : value
        SIMD::Unaligned.store(dest + i, {{type}}, bounded > hi ? hi : bounded)
        i &+= 1
        remaining &-= 1
      end
    end
  {% end %}

  # Number-preferential extrema use comparisons and bit selection to
  # preserve the left operand's exact bits for two NaNs, select the number
  # for one NaN and resolve signed-zero ties deterministically.
  {% for entry in [{Float32, 4, "4s"}, {Float64, 2, "2d"}] %}
    {% type = entry[0] %}
    {% lanes = entry[1] %}
    {% shape = entry[2] %}
    {% for op in [:min_num, :max_num] %}
      @[AlwaysInline]
      def self.{{op.id}}(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}})) : Nil
        {{op.id}}_neon(dst.to_unsafe, a.to_unsafe, b.to_unsafe, dst.size)
      end

      # The mask in %T2 picks `b`: `b` is a number and `a` NaN, `b` is the
      # smaller (larger) number, or both are zeros and `b` (`a`) is -0.0.
      @[AlwaysInline]
      def self.{{op.id}}_neon(dest : Pointer({{type}}), left : Pointer({{type}}), right : Pointer({{type}}), n : Int32) : Nil
        i = 0_i64
        neon_loops {{type}}, {{shape}}, 2, "fcmeq %T0.%S, %A.%S, %A.%S
          fcmeq %T1.%S, %B.%S, %B.%S
          bic %T2.%SB, %T1.%SB, %T0.%SB
          {% if op == :min_num %}fcmgt %T3.%S, %A.%S, %B.%S{% else %}fcmgt %T3.%S, %B.%S, %A.%S{% end %}
          orr %T2.%SB, %T2.%SB, %T3.%SB
          fcmeq %T3.%S, %A.%S, #0.0
          fcmeq %T4.%S, %B.%S, #0.0
          and %T3.%SB, %T3.%SB, %T4.%SB
          {% if op == :min_num %}cmlt %T4.%S, %B.%S, #0{% else %}cmlt %T4.%S, %A.%S, #0{% end %}
          and %T3.%SB, %T3.%SB, %T4.%SB
          orr %T2.%SB, %T2.%SB, %T3.%SB
          bit %A.%SB, %B.%SB, %T2.%SB", unroll: 2, temps: 5
        if i < n
          SIMD::Loops.numeric_tail({{op.id}}, {{type}}, {{lanes}}, dest, left, right, i, n)
        end
      end
    {% end %}
  {% end %}

  # Width-agnostic logical byte kernels.
  @[AlwaysInline]
  def self.bit_not_bytes(dest : Pointer(UInt8), left : Pointer(UInt8), n : Int64) : Nil
    right = left
    i = 0_i64
    neon_loops UInt8, "16b", 1, "mvn %A.%SB, %A.%SB"
    remaining = (n.to_i64 &- i) & 15_i64
    while remaining > 0
      dest[i] = ~left[i]
      i &+= 1_i64
      remaining &-= 1_i64
    end
  end

  # dest = left & ~right: `bic` clears in its first operand the bits its
  # second has set.
  @[AlwaysInline]
  def self.bit_andnot_bytes(dest : Pointer(UInt8), left : Pointer(UInt8), right : Pointer(UInt8), n : Int64) : Nil
    i = 0_i64
    neon_loops UInt8, "16b", 2, "bic %A.%SB, %A.%SB, %B.%SB"
    remaining = (n.to_i64 &- i) & 15_i64
    while remaining > 0
      dest[i] = left[i] & ~right[i]
      i &+= 1_i64
      remaining &-= 1_i64
    end
  end

  # 16-entry byte table lookup; NEON tbl natively zeroes indices >= 16.
  @[AlwaysInline]
  def self.lookup16_zero(dst : Bytes, table : Bytes, indices : Bytes) : Nil
    lookup16_zero_neon(dst.to_unsafe, table.to_unsafe, indices.to_unsafe, dst.size)
  end

  @[AlwaysInline]
  def self.lookup16_zero_neon(dest : Pointer(UInt8), table : Pointer(UInt8), left : Pointer(UInt8), n : Int32) : Nil
    right = left
    i = 0_i64
    neon_loops UInt8, "16b", 1, "tbl %A.%SB, {%K0.16b}, %A.%SB", setup: "ldr q31, [%E]", extra: table.address.to_i64!
    while i < n
      index = left[i]
      dest[i] = index < 16_u8 ? table[index] : 0_u8
      i += 1
    end
  end

  # Integer helpers: average_ceil, average_floor, abs_diff, negate_wrapping, select_bits.
  {% for entry in [{UInt8, 16, "16b"}, {UInt16, 8, "8h"}] %}
    neon_binary_kernel average_ceil, {{entry[0]}}, {{entry[1]}}, {{entry[2]}}, urhadd
    neon_binary_kernel average_floor, {{entry[0]}}, {{entry[1]}}, {{entry[2]}}, uhadd
    neon_binary_kernel abs_diff, {{entry[0]}}, {{entry[1]}}, {{entry[2]}}, uabd
  {% end %}

  {% for entry in [{Int8, 16, "16b"}, {Int16, 8, "8h"}, {Int32, 4, "4s"}, {Int64, 2, "2d"}] %}
    {% type = entry[0] %}
    {% lanes = entry[1] %}
    {% shape = entry[2] %}
    @[AlwaysInline]
    def self.negate_wrapping(dst : Slice({{type}}), src : Slice({{type}})) : Nil
      negate_wrapping_neon(dst.to_unsafe, src.to_unsafe, dst.size)
    end

    @[AlwaysInline]
    def self.negate_wrapping_neon(dest : Pointer({{type}}), left : Pointer({{type}}), n : Int32) : Nil
      right = left
      i = 0_i64
      neon_loops {{type}}, {{shape}}, 1, "neg %A.%S, %A.%S"
      if i < n
        SIMD::Loops.unary_tail(negate_wrapping, {{type}}, {{lanes}}, dest, left, i, n)
      end
    end
  {% end %}

  # Per-bit selection: dst = (mask & a) | (~mask & b) via NEON bsl.
  # dest = (left & right) | (~left & third): `bsl` selects through the mask
  # in its destination, here `left`'s vector.
  @[AlwaysInline]
  def self.select_bits_bytes(dest : Pointer(UInt8), left : Pointer(UInt8), right : Pointer(UInt8), third : Pointer(UInt8), n : Int64) : Nil
    i = 0_i64
    neon_loops UInt8, "16b", 3, "bsl %A.%SB, %B.%SB, %C.%SB", third: third
    remaining = (n.to_i64 &- i) & 15_i64
    while remaining > 0
      m = left[i]
      dest[i] = (m & right[i]) | (~m & third[i])
      i &+= 1_i64
      remaining &-= 1_i64
    end
  end

  # `SIMD.sum` (src/SIMD/operations/floating-point-sum.cr): adds the first `limit` elements, a
  # whole number of 128-byte blocks, into eight accumulators that hold a
  # block's partial sums, element `j` of every block going to partial `j`;
  # then the block at `tail` unless it is null (the rest of the input, padded
  # with +0.0); then folds the partials pairwise in registers and stores the
  # sum to `total`.
  {% for entry in [{Float32, "4s", 32}, {Float64, "2d", 16}] %}
    def self.sum_neon(src : Pointer({{entry[0]}}), limit : Int64, tail : Pointer({{entry[0]}}), total : Pointer({{entry[0]}})) : Nil
      bytes = limit &* {{128 // entry[2]}}
      off = 0_i64
      asm("mov $0, #0
           movi v16.2d, #0
           movi v17.2d, #0
           movi v18.2d, #0
           movi v19.2d, #0
           movi v20.2d, #0
           movi v21.2d, #0
           movi v22.2d, #0
           movi v23.2d, #0
           cbz $2, 2f
           1:
           add x9, $1, $0
           ldp q24, q25, [x9]
           ldp q26, q27, [x9, #32]
           ldp q28, q29, [x9, #64]
           ldp q30, q31, [x9, #96]
           fadd v16.{{entry[1].id}}, v16.{{entry[1].id}}, v24.{{entry[1].id}}
           fadd v17.{{entry[1].id}}, v17.{{entry[1].id}}, v25.{{entry[1].id}}
           fadd v18.{{entry[1].id}}, v18.{{entry[1].id}}, v26.{{entry[1].id}}
           fadd v19.{{entry[1].id}}, v19.{{entry[1].id}}, v27.{{entry[1].id}}
           fadd v20.{{entry[1].id}}, v20.{{entry[1].id}}, v28.{{entry[1].id}}
           fadd v21.{{entry[1].id}}, v21.{{entry[1].id}}, v29.{{entry[1].id}}
           fadd v22.{{entry[1].id}}, v22.{{entry[1].id}}, v30.{{entry[1].id}}
           fadd v23.{{entry[1].id}}, v23.{{entry[1].id}}, v31.{{entry[1].id}}
           add $0, $0, #128
           cmp $0, $2
           b.lo 1b
           2:
           cbz $3, 3f
           ldp q24, q25, [$3]
           ldp q26, q27, [$3, #32]
           ldp q28, q29, [$3, #64]
           ldp q30, q31, [$3, #96]
           fadd v16.{{entry[1].id}}, v16.{{entry[1].id}}, v24.{{entry[1].id}}
           fadd v17.{{entry[1].id}}, v17.{{entry[1].id}}, v25.{{entry[1].id}}
           fadd v18.{{entry[1].id}}, v18.{{entry[1].id}}, v26.{{entry[1].id}}
           fadd v19.{{entry[1].id}}, v19.{{entry[1].id}}, v27.{{entry[1].id}}
           fadd v20.{{entry[1].id}}, v20.{{entry[1].id}}, v28.{{entry[1].id}}
           fadd v21.{{entry[1].id}}, v21.{{entry[1].id}}, v29.{{entry[1].id}}
           fadd v22.{{entry[1].id}}, v22.{{entry[1].id}}, v30.{{entry[1].id}}
           fadd v23.{{entry[1].id}}, v23.{{entry[1].id}}, v31.{{entry[1].id}}
           3:
           fadd v16.{{entry[1].id}}, v16.{{entry[1].id}}, v20.{{entry[1].id}}
           fadd v17.{{entry[1].id}}, v17.{{entry[1].id}}, v21.{{entry[1].id}}
           fadd v18.{{entry[1].id}}, v18.{{entry[1].id}}, v22.{{entry[1].id}}
           fadd v19.{{entry[1].id}}, v19.{{entry[1].id}}, v23.{{entry[1].id}}
           fadd v16.{{entry[1].id}}, v16.{{entry[1].id}}, v18.{{entry[1].id}}
           fadd v17.{{entry[1].id}}, v17.{{entry[1].id}}, v19.{{entry[1].id}}
           fadd v16.{{entry[1].id}}, v16.{{entry[1].id}}, v17.{{entry[1].id}}
           {% if entry[0].stringify == "Float32" %}
             ext v24.16b, v16.16b, v16.16b, #8
             fadd v16.2s, v16.2s, v24.2s
             faddp s24, v16.2s
             str s24, [$4]
           {% else %}
             faddp d24, v16.2d
             str d24, [$4]
           {% end %}"
              : "=&r"(off)
              : "r"(src), "r"(bytes), "r"(tail), "r"(total)
              : "x9", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", "cc", "memory"
              : "volatile")
    end
  {% end %}
end
