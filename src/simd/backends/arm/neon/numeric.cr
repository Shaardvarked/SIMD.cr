# AArch64 NEON numeric, predicate, range clamp, ordered extrema, logical,
# lookup, and integer helper kernels.
# add(Float32) and mul(Float32) live in neon.cr and are left out here to avoid
# duplicate method definitions.
module SIMD::ARM::NEON
  # :nodoc:
  macro neon_binary_kernel(name, type, lanes, shape, opcode)
    def self.{{name.id}}(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}})) : Nil
      dest = dst.to_unsafe
      left = a.to_unsafe
      right = b.to_unsafe
      vec_elems = dst.size & ~({{lanes}} - 1)
      if vec_elems > 0
        limit_bytes = vec_elems.to_i64 * sizeof({{type}})
        offset = 0_i64
        asm("mov $0, #0
             1:
             ldr q0, [$2, $0]
             ldr q1, [$3, $0]
             {{opcode.id}} v0.{{shape.id}}, v0.{{shape.id}}, v1.{{shape.id}}
             str q0, [$1, $0]
             add $0, $0, #16
             cmp $0, $4
             b.lo 1b"
                : "=&r"(offset)
                : "r"(dest), "r"(left), "r"(right), "r"(limit_bytes)
                : "v0", "v1", "cc", "memory"
                : "volatile")
      end
      if vec_elems < dst.size
        Scalar.{{name.id}}(dst[vec_elems, dst.size - vec_elems], a[vec_elems, a.size - vec_elems], b[vec_elems, b.size - vec_elems])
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

  # Floating-point arithmetic (add/mul for Float32 are already in neon.cr).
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
  def self.abs_wrapping(dst : Slice(Int16), src : Slice(Int16)) : Nil
    dest = dst.to_unsafe
    source = src.to_unsafe
    vec_elems = dst.size & ~7
    if vec_elems > 0
      limit_bytes = vec_elems.to_i64 * 2
      offset = 0_i64
      asm("mov $0, #0
           1:
           ldr q0, [$2, $0]
           abs v0.8h, v0.8h
           str q0, [$1, $0]
           add $0, $0, #16
           cmp $0, $3
           b.lo 1b"
              : "=&r"(offset)
              : "r"(dest), "r"(source), "r"(limit_bytes)
              : "v0", "cc", "memory"
              : "volatile")
    end
    if vec_elems < dst.size
      Scalar.abs_wrapping(dst[vec_elems, dst.size - vec_elems], src[vec_elems, src.size - vec_elems])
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

    def self.not_equal_mask(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}})) : Nil
      dest = dst.to_unsafe
      left = a.to_unsafe
      right = b.to_unsafe
      vec_elems = dst.size & ~({{lanes}} - 1)
      if vec_elems > 0
        limit_bytes = vec_elems.to_i64 * sizeof({{type}})
        offset = 0_i64
        asm("mov $0, #0
             1:
             ldr q0, [$2, $0]
             ldr q1, [$3, $0]
             cmeq v0.{{shape.id}}, v0.{{shape.id}}, v1.{{shape.id}}
             mvn v0.16b, v0.16b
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
        dst[i] = a[i] != b[i] ? {{type}}.new!(-1) : {{type}}.zero
        i += 1
      end
    end

    def self.less_equal_mask(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}})) : Nil
      dest = dst.to_unsafe
      left = a.to_unsafe
      right = b.to_unsafe
      vec_elems = dst.size & ~({{lanes}} - 1)
      if vec_elems > 0
        limit_bytes = vec_elems.to_i64 * sizeof({{type}})
        offset = 0_i64
        asm("mov $0, #0
             1:
             ldr q0, [$2, $0]
             ldr q1, [$3, $0]
             {{ge_op.id}} v0.{{shape.id}}, v1.{{shape.id}}, v0.{{shape.id}}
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
        dst[i] = a[i] <= b[i] ? {{type}}.new!(-1) : {{type}}.zero
        i += 1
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
        return match_idx >= 0 ? match_idx.to_i32 : nil
      end
      i = 0
      while i < low.size
        return i if low.unsafe_fetch(i) > high.unsafe_fetch(i)
        i += 1
      end
      nil
    end

    def self.clamp(dst : Slice({{type}}), values : Slice({{type}}), low : Slice({{type}}), high : Slice({{type}})) : Nil
      dest = dst.to_unsafe
      vals = values.to_unsafe
      lo = low.to_unsafe
      hi = high.to_unsafe
      vec_elems = dst.size & ~({{lanes}} - 1)
      if vec_elems > 0
        limit_bytes = vec_elems.to_i64 * sizeof({{type}})
        offset = 0_i64
        asm("mov $0, #0
             1:
             ldr q0, [$2, $0]
             ldr q1, [$3, $0]
             ldr q2, [$4, $0]
             {{max_op.id}} v0.{{shape.id}}, v0.{{shape.id}}, v1.{{shape.id}}
             {{min_op.id}} v0.{{shape.id}}, v0.{{shape.id}}, v2.{{shape.id}}
             str q0, [$1, $0]
             add $0, $0, #16
             cmp $0, $5
             b.lo 1b"
                : "=&r"(offset)
                : "r"(dest), "r"(vals), "r"(lo), "r"(hi), "r"(limit_bytes)
                : "v0", "v1", "v2", "cc", "memory"
                : "volatile")
      end
      if vec_elems < dst.size
        Scalar.clamp(
          dst[vec_elems, dst.size - vec_elems],
          values[vec_elems, values.size - vec_elems],
          low[vec_elems, low.size - vec_elems],
          high[vec_elems, high.size - vec_elems]
        )
      end
    end
  {% end %}

  # Bit-exact IEEE number-preferential floating extrema, not fminnm/fmaxnm.
  # Preserves left unquieted NaN bits on NaN-vs-NaN, returns the numeric value
  # on NaN-vs-number, and resolves ±0.0 ties deterministically.
  {% for entry in [{Float32, 4, "4s"}, {Float64, 2, "2d"}] %}
    {% type = entry[0] %}
    {% lanes = entry[1] %}
    {% shape = entry[2] %}
    {% for op in [:min_num, :max_num] %}
      def self.{{op.id}}(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}})) : Nil
        dest = dst.to_unsafe
        left = a.to_unsafe
        right = b.to_unsafe
        vec_elems = dst.size & ~({{lanes}} - 1)
        if vec_elems > 0
          limit_bytes = vec_elems.to_i64 * sizeof({{type}})
          offset = 0_i64
          asm("mov $0, #0
               1:
               ldr q0, [$2, $0]
               ldr q1, [$3, $0]
               fcmeq v3.{{shape.id}}, v0.{{shape.id}}, v0.{{shape.id}}
               fcmeq v4.{{shape.id}}, v1.{{shape.id}}, v1.{{shape.id}}
               bic v5.16b, v4.16b, v3.16b
               {% if op == :min_num %}fcmgt v6.{{shape.id}}, v0.{{shape.id}}, v1.{{shape.id}}{% else %}fcmgt v6.{{shape.id}}, v1.{{shape.id}}, v0.{{shape.id}}{% end %}
               orr v5.16b, v5.16b, v6.16b
               fcmeq v6.{{shape.id}}, v0.{{shape.id}}, #0.0
               fcmeq v7.{{shape.id}}, v1.{{shape.id}}, #0.0
               and v6.16b, v6.16b, v7.16b
               {% if op == :min_num %}cmlt v7.{{shape.id}}, v1.{{shape.id}}, #0{% else %}cmlt v7.{{shape.id}}, v0.{{shape.id}}, #0{% end %}
               and v6.16b, v6.16b, v7.16b
               orr v5.16b, v5.16b, v6.16b
               bsl v5.16b, v1.16b, v0.16b
               str q5, [$1, $0]
               add $0, $0, #16
               cmp $0, $4
               b.lo 1b"
                  : "=&r"(offset)
                  : "r"(dest), "r"(left), "r"(right), "r"(limit_bytes)
                  : "v0", "v1", "v3", "v4", "v5", "v6", "v7", "cc", "memory"
                  : "volatile")
        end
        if vec_elems < dst.size
          Scalar.{{op.id}}(dst[vec_elems, dst.size - vec_elems], a[vec_elems, a.size - vec_elems], b[vec_elems, b.size - vec_elems])
        end
      end
    {% end %}
  {% end %}

  # Width-agnostic logical byte kernels.
  def self.bit_not_bytes(dst : Pointer(UInt8), src : Pointer(UInt8), bytes : Int64) : Nil
    limit = bytes & ~15_i64
    if limit > 0
      offset = 0_i64
      asm("mov $0, #0
           1:
           ldr q0, [$2, $0]
           mvn v0.16b, v0.16b
           str q0, [$1, $0]
           add $0, $0, #16
           cmp $0, $3
           b.lo 1b"
              : "=&r"(offset)
              : "r"(dst), "r"(src), "r"(limit)
              : "v0", "cc", "memory"
              : "volatile")
    end
    i = limit
    while i < bytes
      dst[i] = ~src[i]
      i += 1
    end
  end

  # Computes dst = a & ~b using NEON bic (which computes op1 & ~op2 directly).
  def self.bit_andnot_bytes(dst : Pointer(UInt8), a : Pointer(UInt8), b : Pointer(UInt8), bytes : Int64) : Nil
    limit = bytes & ~15_i64
    if limit > 0
      offset = 0_i64
      asm("mov $0, #0
           1:
           ldr q0, [$2, $0]
           ldr q1, [$3, $0]
           bic v0.16b, v0.16b, v1.16b
           str q0, [$1, $0]
           add $0, $0, #16
           cmp $0, $4
           b.lo 1b"
              : "=&r"(offset)
              : "r"(dst), "r"(a), "r"(b), "r"(limit)
              : "v0", "v1", "cc", "memory"
              : "volatile")
    end
    i = limit
    while i < bytes
      dst[i] = a[i] & ~b[i]
      i += 1
    end
  end

  # 16-entry byte table lookup; NEON tbl natively zeroes indices >= 16.
  def self.lookup16_zero(dst : Bytes, table : Bytes, indices : Bytes) : Nil
    dest = dst.to_unsafe
    tbl_ptr = table.to_unsafe
    idx_ptr = indices.to_unsafe
    limit = (dst.size & ~15).to_i64
    if limit > 0
      offset = 0_i64
      asm("ldr q1, [$2]
           mov $0, #0
           1:
           ldr q0, [$3, $0]
           tbl v0.16b, {v1.16b}, v0.16b
           str q0, [$1, $0]
           add $0, $0, #16
           cmp $0, $4
           b.lo 1b"
              : "=&r"(offset)
              : "r"(dest), "r"(tbl_ptr), "r"(idx_ptr), "r"(limit)
              : "v0", "v1", "cc", "memory"
              : "volatile")
    end
    i = limit.to_i32
    while i < dst.size
      index = indices.unsafe_fetch(i)
      dst[i] = index < 16_u8 ? table.unsafe_fetch(index) : 0_u8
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
    def self.negate_wrapping(dst : Slice({{type}}), src : Slice({{type}})) : Nil
      dest = dst.to_unsafe
      source = src.to_unsafe
      vec_elems = dst.size & ~({{lanes}} - 1)
      if vec_elems > 0
        limit_bytes = vec_elems.to_i64 * sizeof({{type}})
        offset = 0_i64
        asm("mov $0, #0
             1:
             ldr q0, [$2, $0]
             neg v0.{{shape.id}}, v0.{{shape.id}}
             str q0, [$1, $0]
             add $0, $0, #16
             cmp $0, $3
             b.lo 1b"
                : "=&r"(offset)
                : "r"(dest), "r"(source), "r"(limit_bytes)
                : "v0", "cc", "memory"
                : "volatile")
      end
      if vec_elems < dst.size
        Scalar.negate_wrapping(dst[vec_elems, dst.size - vec_elems], src[vec_elems, src.size - vec_elems])
      end
    end
  {% end %}

  # Per-bit selection: dst = (mask & a) | (~mask & b) via NEON bsl.
  def self.select_bits_bytes(dst : Pointer(UInt8), mask : Pointer(UInt8), a : Pointer(UInt8), b : Pointer(UInt8), bytes : Int64) : Nil
    limit = bytes & ~15_i64
    if limit > 0
      offset = 0_i64
      asm("mov $0, #0
           1:
           ldr q0, [$2, $0]
           ldr q1, [$3, $0]
           ldr q2, [$4, $0]
           bsl v0.16b, v1.16b, v2.16b
           str q0, [$1, $0]
           add $0, $0, #16
           cmp $0, $5
           b.lo 1b"
              : "=&r"(offset)
              : "r"(dst), "r"(mask), "r"(a), "r"(b), "r"(limit)
              : "v0", "v1", "v2", "cc", "memory"
              : "volatile")
    end
    i = limit
    while i < bytes
      m = mask[i]
      dst[i] = (m & a[i]) | (~m & b[i])
      i += 1
    end
  end

  # `SIMD.sum` (src/simd/ops/float_sum.cr): adds the first `limit` elements, a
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
