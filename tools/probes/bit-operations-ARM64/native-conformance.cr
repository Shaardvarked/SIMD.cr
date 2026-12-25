# ARM64 native conformance harness for the 64-bit integer kernels, bit counts, variable shifts
# and rotates, compress/expand and float bit preservation.
# Run on real AArch64 hardware (Linux or macOS):
#   crystal run --release tools/probes/bit-operations-ARM64/native-conformance.cr
#   SIMD_DISABLE_FEATURES=neon crystal run --release tools/probes/bit-operations-ARM64/native-conformance.cr
#
# CI runs it natively on its Linux and macOS ARM64 runners.
require "../../../src/SIMD"
require "../../../src/SIMD/compiler"

{% if flag?(:aarch64) %}
  module ARM64::Bits::Families
    # 1. 64-bit integer kernel compiler (Int64 and UInt64)
    SIMD::Kernel::Compiler.compile_family :i64_arith_cmp,
      params: {dst: Slice(Int64), input: Slice(Int64), src_b: Slice(Int64), lo: Int64, hi: Int64},
      element_type: Int64 do
      a = load(:input)
      b = load(:src_b)
      m1 = between(a, :lo, :hi)
      m2 = cmp_lt_signed(a, b)
      v0 = mul_wrap(add_wrap(a, b), sub_wrap(a, b))
      v1 = clamp_value(abs_wrap(a), min_value(a, b), max_value(a, b))
      v2 = choose(mask_or(m1, m2), v0, neg_wrap(v1))
      store(:dst, bit_xor(v2, sar_const(a, 13)))
    end

    SIMD::Kernel::Compiler.compile_family :u64_ops,
      params: {dst: Slice(UInt64), input: Slice(UInt64), src_b: Slice(UInt64)},
      element_type: UInt64 do
      a = load(:input)
      b = load(:src_b)
      m = cmp_ge_unsigned(a, b)
      v0 = bit_and_not(byte_swap(a), shl_const(b, 7))
      v1 = add_wrap(popcount(a), shr_const(b, 19))
      store(:dst, choose(m, v0, v1))
    end

    SIMD::Kernel::Compiler.compile_family :i64_sum,
      params: {input: Slice(Int64)},
      element_type: Int64 do
      sum_wrap(load(:input))
    end

    SIMD::Kernel::Compiler.compile_family :i64_min,
      params: {input: Slice(Int64)},
      element_type: Int64 do
      min_reduce(load(:input))
    end

    SIMD::Kernel::Compiler.compile_family :u64_max,
      params: {input: Slice(UInt64)},
      element_type: UInt64 do
      max_reduce(load(:input))
    end

    SIMD::Kernel::Compiler.compile_family :i64_count,
      params: {input: Slice(Int64), src_b: Slice(Int64)},
      element_type: Int64 do
      count_match(cmp_gt_signed(load(:input), load(:src_b)))
    end

    # 2. lzcnt/tzcnt, variable shifts, and rotates across 8/16/32/64-bit types
    SIMD::Kernel::Compiler.compile_family :u8_lz_tz,
      params: {dst: Bytes, input: Bytes},
      element_type: UInt8 do
      a = load(:input)
      store(:dst, add_wrap(lzcnt(a), tzcnt(a)))
    end

    SIMD::Kernel::Compiler.compile_family :u16_w3,
      params: {dst: Slice(UInt16), input: Slice(UInt16), src_b: Slice(UInt16)},
      element_type: UInt16 do
      a = load(:input)
      b = load(:src_b)
      v0 = bit_xor(shl_var(a, b), shr_var(a, b))
      v1 = bit_xor(rotl_var(a, b), rotr_var(a, b))
      v2 = add_wrap(rotl_const(a, 5), rotr_const(b, 11))
      store(:dst, add_wrap(bit_xor(v0, v1), add_wrap(v2, add_wrap(lzcnt(a), tzcnt(b)))))
    end

    SIMD::Kernel::Compiler.compile_family :i16_sar_var,
      params: {dst: Slice(Int16), input: Slice(Int16), src_b: Slice(Int16)},
      element_type: Int16 do
      store(:dst, sar_var(load(:input), load(:src_b)))
    end

    SIMD::Kernel::Compiler.compile_family :u32_w3,
      params: {dst: Slice(UInt32), input: Slice(UInt32), src_b: Slice(UInt32)},
      element_type: UInt32 do
      a = load(:input)
      b = load(:src_b)
      v0 = bit_xor(shl_var(a, b), shr_var(a, b))
      v1 = bit_xor(rotl_var(a, b), rotr_var(a, b))
      v2 = add_wrap(rotl_const(a, 9), rotr_const(b, 23))
      store(:dst, add_wrap(bit_xor(v0, v1), add_wrap(v2, add_wrap(lzcnt(a), tzcnt(b)))))
    end

    SIMD::Kernel::Compiler.compile_family :i32_sar_var,
      params: {dst: Slice(Int32), input: Slice(Int32), src_b: Slice(Int32)},
      element_type: Int32 do
      store(:dst, sar_var(load(:input), load(:src_b)))
    end

    SIMD::Kernel::Compiler.compile_family :u64_w3,
      params: {dst: Slice(UInt64), input: Slice(UInt64), src_b: Slice(UInt64)},
      element_type: UInt64 do
      a = load(:input)
      b = load(:src_b)
      v0 = bit_xor(shl_var(a, b), shr_var(a, b))
      v1 = bit_xor(rotl_var(a, b), rotr_var(a, b))
      v2 = add_wrap(rotl_const(a, 17), rotr_const(b, 47))
      store(:dst, add_wrap(bit_xor(v0, v1), add_wrap(v2, add_wrap(lzcnt(a), tzcnt(b)))))
    end

    SIMD::Kernel::Compiler.compile_family :i64_sar_var,
      params: {dst: Slice(Int64), input: Slice(Int64), src_b: Slice(Int64)},
      element_type: Int64 do
      store(:dst, sar_var(load(:input), load(:src_b)))
    end
  end

  module ARM64::Bits::Check
    SIZES    = (0..68).to_a + [127, 128, 129, 257]
    BACKENDS = [SIMD::Backend::NEON, SIMD::Backend::Auto]
    class_property checks = 0_i64

    def self.check(actual, expected, what : String) : Nil
      raise "Bit ops ARM64 #{what}: got #{actual.inspect}, want #{expected.inspect}" unless actual == expected
      @@checks += 1
    end

    def self.active_backends : Array(SIMD::Backend)
      BACKENDS.select { |b| !b.neon? || SIMD::CPU.supported?(b) }
    end

    SHIFT_EDGES = [0, 1, 7, 15, 16, 31, 32, 63, 64, 200, 256, -1]

    def self.run_int64_and_bit_shifts : Nil
      SIZES.each do |n|
        u8_a = Bytes.new(n) { |i| i % 11 == 0 ? 0_u8 : ((i * 37 + 13) & 0xff).to_u8 }
        u16_a = Slice(UInt16).new(n) { |i| i % 13 == 0 ? 0_u16 : ((i * 1021 + 257) & 0xffff).to_u16 }
        u16_b = Slice(UInt16).new(n) { |i| SHIFT_EDGES[i % SHIFT_EDGES.size].to_u16! }
        i16_a = Slice(Int16).new(n) { |i| i % 13 == 0 ? Int16::MIN : (((i * 1021 + 257) & 0xffff) - 32768).to_i16 }
        i16_b = Slice(Int16).new(n) { |i| SHIFT_EDGES[i % SHIFT_EDGES.size].to_i16! }

        u32_a = Slice(UInt32).new(n) { |i| i % 13 == 0 ? 0_u32 : ((i.to_u32 &* 2654435761_u32) ^ 0x13579bdf_u32) }
        u32_b = Slice(UInt32).new(n) { |i| SHIFT_EDGES[i % SHIFT_EDGES.size].to_u32! }
        i32_a = Slice(Int32).new(n) { |i| i % 13 == 0 ? Int32::MIN : ((i.to_u32 &* 2654435761_u32) ^ 0x13579bdf_u32).unsafe_as(Int32) }
        i32_b = Slice(Int32).new(n) { |i| SHIFT_EDGES[i % SHIFT_EDGES.size].to_i32! }

        u64_a = Slice(UInt64).new(n) { |i| i % 11 == 0 ? 0_u64 : (i % 13 == 0 ? (1_u64 << 63) : ((i.to_u64 &* 0x9e3779b97f4a7c15_u64) ^ 0x0123456789abcdef_u64)) }
        u64_b = Slice(UInt64).new(n) { |i| SHIFT_EDGES[i % SHIFT_EDGES.size].to_u64! }
        i64_a = Slice(Int64).new(n) { |i| i % 11 == 0 ? Int64::MIN : (i % 13 == 0 ? Int64::MAX : ((i.to_u64 &* 0x9e3779b97f4a7c15_u64) ^ 0x0123456789abcdef_u64).unsafe_as(Int64)) }
        i64_b = Slice(Int64).new(n) { |i| SHIFT_EDGES[i % SHIFT_EDGES.size].to_i64 }

        sc = SIMD::Backend::Scalar
        w_i64 = Slice(Int64).new(n, 0_i64)
        ARM64::Bits::Families.i64_arith_cmp(w_i64, i64_a, i64_b, -500_000_000_000_i64, 500_000_000_000_i64, backend: sc)
        w_u64 = Slice(UInt64).new(n, 0_u64)
        ARM64::Bits::Families.u64_ops(w_u64, u64_a, u64_b, backend: sc)
        w_sum = ARM64::Bits::Families.i64_sum(i64_a, backend: sc)
        w_min = ARM64::Bits::Families.i64_min(i64_a, backend: sc)
        w_max = ARM64::Bits::Families.u64_max(u64_a, backend: sc)
        w_cnt = ARM64::Bits::Families.i64_count(i64_a, i64_b, backend: sc)

        w_u8_lz = Bytes.new(n, 0_u8)
        ARM64::Bits::Families.u8_lz_tz(w_u8_lz, u8_a, backend: sc)
        w_u16_w3 = Slice(UInt16).new(n, 0_u16)
        ARM64::Bits::Families.u16_w3(w_u16_w3, u16_a, u16_b, backend: sc)
        w_i16_sar = Slice(Int16).new(n, 0_i16)
        ARM64::Bits::Families.i16_sar_var(w_i16_sar, i16_a, i16_b, backend: sc)
        w_u32_w3 = Slice(UInt32).new(n, 0_u32)
        ARM64::Bits::Families.u32_w3(w_u32_w3, u32_a, u32_b, backend: sc)
        w_i32_sar = Slice(Int32).new(n, 0_i32)
        ARM64::Bits::Families.i32_sar_var(w_i32_sar, i32_a, i32_b, backend: sc)
        w_u64_w3 = Slice(UInt64).new(n, 0_u64)
        ARM64::Bits::Families.u64_w3(w_u64_w3, u64_a, u64_b, backend: sc)
        w_i64_sar = Slice(Int64).new(n, 0_i64)
        ARM64::Bits::Families.i64_sar_var(w_i64_sar, i64_a, i64_b, backend: sc)

        active_backends.each do |bk|
          g_i64 = Slice(Int64).new(n, canary(Int64))
          ARM64::Bits::Families.i64_arith_cmp(g_i64, i64_a, i64_b, -500_000_000_000_i64, 500_000_000_000_i64, backend: bk)
          check(g_i64, w_i64, "i64_arith_cmp n=#{n} #{bk}")

          g_u64 = Slice(UInt64).new(n, canary(UInt64))
          ARM64::Bits::Families.u64_ops(g_u64, u64_a, u64_b, backend: bk)
          check(g_u64, w_u64, "u64_ops n=#{n} #{bk}")

          check(ARM64::Bits::Families.i64_sum(i64_a, backend: bk), w_sum, "i64_sum n=#{n} #{bk}")
          check(ARM64::Bits::Families.i64_min(i64_a, backend: bk), w_min, "i64_min n=#{n} #{bk}")
          check(ARM64::Bits::Families.u64_max(u64_a, backend: bk), w_max, "u64_max n=#{n} #{bk}")
          check(ARM64::Bits::Families.i64_count(i64_a, i64_b, backend: bk), w_cnt, "i64_count n=#{n} #{bk}")

          g_u8_lz = Bytes.new(n, canary(UInt8))
          ARM64::Bits::Families.u8_lz_tz(g_u8_lz, u8_a, backend: bk)
          check(g_u8_lz, w_u8_lz, "u8_lz_tz n=#{n} #{bk}")

          g_u16_w3 = Slice(UInt16).new(n, canary(UInt16))
          ARM64::Bits::Families.u16_w3(g_u16_w3, u16_a, u16_b, backend: bk)
          check(g_u16_w3, w_u16_w3, "u16_w3 n=#{n} #{bk}")

          g_i16_sar = Slice(Int16).new(n, canary(Int16))
          ARM64::Bits::Families.i16_sar_var(g_i16_sar, i16_a, i16_b, backend: bk)
          check(g_i16_sar, w_i16_sar, "i16_sar_var n=#{n} #{bk}")

          g_u32_w3 = Slice(UInt32).new(n, canary(UInt32))
          ARM64::Bits::Families.u32_w3(g_u32_w3, u32_a, u32_b, backend: bk)
          check(g_u32_w3, w_u32_w3, "u32_w3 n=#{n} #{bk}")

          g_i32_sar = Slice(Int32).new(n, canary(Int32))
          ARM64::Bits::Families.i32_sar_var(g_i32_sar, i32_a, i32_b, backend: bk)
          check(g_i32_sar, w_i32_sar, "i32_sar_var n=#{n} #{bk}")

          g_u64_w3 = Slice(UInt64).new(n, canary(UInt64))
          ARM64::Bits::Families.u64_w3(g_u64_w3, u64_a, u64_b, backend: bk)
          check(g_u64_w3, w_u64_w3, "u64_w3 n=#{n} #{bk}")

          g_i64_sar = Slice(Int64).new(n, canary(Int64))
          ARM64::Bits::Families.i64_sar_var(g_i64_sar, i64_a, i64_b, backend: bk)
          check(g_i64_sar, w_i64_sar, "i64_sar_var n=#{n} #{bk}")
        end
      end
    end

    private def self.make_mask(len : Int32, seed : UInt64) : Bytes
      nbytes = (len + 7) // 8
      bytes = Bytes.new(nbytes, 0_u8)
      state = seed == 0_u64 ? 0x9e3779b97f4a7c15_u64 : seed
      nbytes.times do |i|
        state ^= state << 13
        state ^= state >> 7
        state ^= state << 17
        bytes[i] = (state & 0xff_u64).to_u8
      end
      rem = len & 7
      bytes[nbytes - 1] &= (0xff_u8 >> (8 - rem)) if rem != 0 && nbytes > 0
      bytes
    end

    private def self.make_elem(t : UInt8.class, i : Int32) : UInt8
      ((i * 37 + 13) & 0xff).to_u8
    end

    private def self.make_elem(t : Int8.class, i : Int32) : Int8
      (((i * 37 + 13) & 0xff) - 128).to_i8
    end

    private def self.make_elem(t : UInt16.class, i : Int32) : UInt16
      ((i * 1021 + 257) & 0xffff).to_u16
    end

    private def self.make_elem(t : Int16.class, i : Int32) : Int16
      (((i * 1021 + 257) & 0xffff) - 32768).to_i16
    end

    private def self.make_elem(t : UInt32.class, i : Int32) : UInt32
      (i.to_u32 &* 2654435761_u32) ^ 0x13579bdf_u32
    end

    private def self.make_elem(t : Int32.class, i : Int32) : Int32
      ((i.to_u32 &* 2654435761_u32) ^ 0x13579bdf_u32).unsafe_as(Int32)
    end

    private def self.make_elem(t : UInt64.class, i : Int32) : UInt64
      (i.to_u64 &* 0x9e3779b97f4a7c15_u64) ^ 0x0123456789abcdef_u64
    end

    private def self.make_elem(t : Int64.class, i : Int32) : Int64
      ((i.to_u64 &* 0x9e3779b97f4a7c15_u64) ^ 0x0123456789abcdef_u64).unsafe_as(Int64)
    end

    private def self.make_elem(t : Float32.class, i : Int32) : Float32
      ((i - 64) * 1.25_f32 + 0.125_f32)
    end

    private def self.make_elem(t : Float64.class, i : Int32) : Float64
      ((i - 64) * 1.25_f64 + 0.0625_f64)
    end

    private def self.canary(t : UInt8.class) : UInt8
      0x5a_u8
    end

    private def self.canary(t : Int8.class) : Int8
      0x5a_i8
    end

    private def self.canary(t : UInt16.class) : UInt16
      0x5a5a_u16
    end

    private def self.canary(t : Int16.class) : Int16
      0x5a5a_i16
    end

    private def self.canary(t : UInt32.class) : UInt32
      0x5a5a5a5a_u32
    end

    private def self.canary(t : Int32.class) : Int32
      0x5a5a5a5a_i32
    end

    private def self.canary(t : UInt64.class) : UInt64
      0x5a5a5a5a5a5a5a5a_u64
    end

    private def self.canary(t : Int64.class) : Int64
      0x5a5a5a5a5a5a5a5a_i64
    end

    private def self.canary(t : Float32.class) : Float32
      -12345.625_f32
    end

    private def self.canary(t : Float64.class) : Float64
      -987654321.125_f64
    end

    def self.run_compress_expand : Nil
      sc = SIMD::Backend::Scalar
      {% for elem_type in [UInt8, Int8, UInt16, Int16, UInt32, Int32, UInt64, Int64, Float32, Float64] %}
        cval = canary({{elem_type}})
        SIZES.each do |n|
          src = Slice({{elem_type}}).new(n) { |i| make_elem({{elem_type}}, i) }
          mask = make_mask(n, (n + 1).to_u64 &* 0x517cc1b727220a95_u64)
          selected = mask.sum { |b| b.popcount.to_i32 }

          w_comp = Slice({{elem_type}}).new(selected, cval)
          check(SIMD.compress(w_comp, src, mask, backend: sc), selected, "compress scalar count {{elem_type}} n=#{n}")

          w_exp = Slice({{elem_type}}).new(n, cval)
          check(SIMD.expand(w_exp, w_comp, mask, backend: sc), selected, "expand scalar count {{elem_type}} n=#{n}")

          active_backends.each do |bk|
            g_comp = Slice({{elem_type}}).new(selected, cval)
            check(SIMD.compress(g_comp, src, mask, backend: bk), selected, "compress count {{elem_type}} n=#{n} #{bk}")
            check(g_comp, w_comp, "compress data {{elem_type}} n=#{n} #{bk}")

            # Over-sized dst tail canary check
            extra = 19
            wide_comp = Slice({{elem_type}}).new(selected + extra, cval)
            check(SIMD.compress(wide_comp, src, mask, backend: bk), selected, "compress wide count {{elem_type}} n=#{n} #{bk}")
            check(wide_comp[0, selected], w_comp, "compress wide data {{elem_type}} n=#{n} #{bk}")
            extra.times do |j|
              check(wide_comp[selected + j], cval, "compress wide tail canary {{elem_type}} n=#{n} idx=#{selected + j} #{bk}")
            end

            # In-place compress (verifying both compacted prefix and untouched tail)
            inplace = Slice({{elem_type}}).new(n) { |i| src[i] }
            check(SIMD.compress(inplace, inplace, mask, backend: bk), selected, "compress inplace count {{elem_type}} n=#{n} #{bk}")
            check(inplace[0, selected], w_comp, "compress inplace data {{elem_type}} n=#{n} #{bk}")
            (selected...n).each do |j|
              check(inplace[j], src[j], "compress inplace tail {{elem_type}} n=#{n} idx=#{j} #{bk}")
            end

            # Expand into non-zero canary dst so unselected lanes must be actively zeroed
            g_exp = Slice({{elem_type}}).new(n, cval)
            check(SIMD.expand(g_exp, w_comp, mask, backend: bk), selected, "expand count {{elem_type}} n=#{n} #{bk}")
            check(g_exp, w_exp, "expand data {{elem_type}} n=#{n} #{bk}")
          end
        end
      {% end %}
    end

    def self.run_float_bit_preservation : Nil
      sc = SIMD::Backend::Scalar
      f32_patterns = [
        0x7fc01234_u32.unsafe_as(Float32), # quiet NaN with payload 0x1234
        0xffc05678_u32.unsafe_as(Float32), # negative quiet NaN with payload 0x5678
        0x80000000_u32.unsafe_as(Float32), # -0.0
        0x00000000_u32.unsafe_as(Float32), # +0.0
        0x00000001_u32.unsafe_as(Float32), # smallest subnormal
        -3.5_f32,
      ]
      f64_patterns = [
        0x7ff8000012345678_u64.unsafe_as(Float64), # quiet NaN with payload
        0xfff8000087654321_u64.unsafe_as(Float64), # negative quiet NaN with payload
        0x8000000000000000_u64.unsafe_as(Float64), # -0.0
        0x0000000000000000_u64.unsafe_as(Float64), # +0.0
        0x0000000000000001_u64.unsafe_as(Float64), # smallest subnormal
        -3.5_f64,
      ]

      [1, 3, 4, 7, 8, 15, 16, 17, 33, 65].each do |n|
        mask = make_mask(n, (n + 17).to_u64 &* 0x9e3779b97f4a7c15_u64)
        selected = mask.sum { |b| b.popcount.to_i32 }

        # Float32 bit preservation
        src32 = Slice(Float32).new(n) { |i| f32_patterns[i % f32_patterns.size] }
        c32 = canary(Float32)
        w_comp32 = Slice(Float32).new(selected, c32)
        check(SIMD.compress(w_comp32, src32, mask, backend: sc), selected, "f32 bits compress scalar n=#{n}")
        w_exp32 = Slice(Float32).new(n, c32)
        check(SIMD.expand(w_exp32, w_comp32, mask, backend: sc), selected, "f32 bits expand scalar n=#{n}")

        active_backends.each do |bk|
          g_comp32 = Slice(Float32).new(selected + 7, c32)
          check(SIMD.compress(g_comp32, src32, mask, backend: bk), selected, "f32 bits compress count n=#{n} #{bk}")
          selected.times do |i|
            check(g_comp32[i].unsafe_as(UInt32), w_comp32[i].unsafe_as(UInt32), "f32 bits compress payload n=#{n} i=#{i} #{bk}")
          end
          7.times do |j|
            check(g_comp32[selected + j].unsafe_as(UInt32), c32.unsafe_as(UInt32), "f32 bits compress tail n=#{n} j=#{j} #{bk}")
          end

          ip32 = Slice(Float32).new(n) { |i| src32[i] }
          check(SIMD.compress(ip32, ip32, mask, backend: bk), selected, "f32 bits inplace count n=#{n} #{bk}")
          selected.times do |i|
            check(ip32[i].unsafe_as(UInt32), w_comp32[i].unsafe_as(UInt32), "f32 bits inplace payload n=#{n} i=#{i} #{bk}")
          end
          (selected...n).each do |j|
            check(ip32[j].unsafe_as(UInt32), src32[j].unsafe_as(UInt32), "f32 bits inplace tail n=#{n} j=#{j} #{bk}")
          end

          g_exp32 = Slice(Float32).new(n, c32)
          check(SIMD.expand(g_exp32, w_comp32, mask, backend: bk), selected, "f32 bits expand count n=#{n} #{bk}")
          n.times do |i|
            check(g_exp32[i].unsafe_as(UInt32), w_exp32[i].unsafe_as(UInt32), "f32 bits expand payload n=#{n} i=#{i} #{bk}")
          end
        end

        # Float64 bit preservation
        src64 = Slice(Float64).new(n) { |i| f64_patterns[i % f64_patterns.size] }
        c64 = canary(Float64)
        w_comp64 = Slice(Float64).new(selected, c64)
        check(SIMD.compress(w_comp64, src64, mask, backend: sc), selected, "f64 bits compress scalar n=#{n}")
        w_exp64 = Slice(Float64).new(n, c64)
        check(SIMD.expand(w_exp64, w_comp64, mask, backend: sc), selected, "f64 bits expand scalar n=#{n}")

        active_backends.each do |bk|
          g_comp64 = Slice(Float64).new(selected + 7, c64)
          check(SIMD.compress(g_comp64, src64, mask, backend: bk), selected, "f64 bits compress count n=#{n} #{bk}")
          selected.times do |i|
            check(g_comp64[i].unsafe_as(UInt64), w_comp64[i].unsafe_as(UInt64), "f64 bits compress payload n=#{n} i=#{i} #{bk}")
          end
          7.times do |j|
            check(g_comp64[selected + j].unsafe_as(UInt64), c64.unsafe_as(UInt64), "f64 bits compress tail n=#{n} j=#{j} #{bk}")
          end

          ip64 = Slice(Float64).new(n) { |i| src64[i] }
          check(SIMD.compress(ip64, ip64, mask, backend: bk), selected, "f64 bits inplace count n=#{n} #{bk}")
          selected.times do |i|
            check(ip64[i].unsafe_as(UInt64), w_comp64[i].unsafe_as(UInt64), "f64 bits inplace payload n=#{n} i=#{i} #{bk}")
          end
          (selected...n).each do |j|
            check(ip64[j].unsafe_as(UInt64), src64[j].unsafe_as(UInt64), "f64 bits inplace tail n=#{n} j=#{j} #{bk}")
          end

          g_exp64 = Slice(Float64).new(n, c64)
          check(SIMD.expand(g_exp64, w_comp64, mask, backend: bk), selected, "f64 bits expand count n=#{n} #{bk}")
          n.times do |i|
            check(g_exp64[i].unsafe_as(UInt64), w_exp64[i].unsafe_as(UInt64), "f64 bits expand payload n=#{n} i=#{i} #{bk}")
          end
        end
      end
    end
  end

  ARM64::Bits::Check.run_int64_and_bit_shifts
  ARM64::Bits::Check.run_compress_expand
  ARM64::Bits::Check.run_float_bit_preservation
  puts "BIT OPS ARM64 NATIVE CONFORMANCE PASS: #{ARM64::Bits::Check.checks} checks; neon=#{SIMD::CPU.features.neon?}"
{% else %}
  abort "This ARM64 native conformance probe requires aarch64"
{% end %}
