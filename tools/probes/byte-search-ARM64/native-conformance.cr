# ARM64 native conformance harness for the core float and byte operations: float arithmetic,
# FMA, min/max, conversions and narrowing stores, sums and dots, byte search, store_packed and
# dot_widen.
# Run on real AArch64 hardware (Linux or macOS):
#   crystal run --release tools/probes/byte-search-ARM64/native-conformance.cr
#   SIMD_DISABLE_FEATURES=dotprod crystal run --release tools/probes/byte-search-ARM64/native-conformance.cr
#   SIMD_DISABLE_FEATURES=i8mm crystal run --release tools/probes/byte-search-ARM64/native-conformance.cr
#   SIMD_DISABLE_FEATURES=neon crystal run --release tools/probes/byte-search-ARM64/native-conformance.cr
#
# CI's `native-arm64` job runs all four on its native AArch64 runners.
require "../../../src/SIMD"
require "../../../src/SIMD/compiler"

{% if flag?(:aarch64) %}
  module ARM64::Search::Families
    # 1. Float32 and Float64 arithmetic, rounding, sqrt/rsqrt, FMA, and fuse_fma
    SIMD::Kernel::Compiler.compile_family :f32_arith,
      params: {dst: Slice(Float32), input: Slice(Float32), src_b: Slice(Float32), scale: Float32},
      element_type: Float32 do
      x = load(:input)
      y = load(:src_b)
      s = add_float(mul_float(x, :scale), sub_float(y, abs_float(neg_float(x))))
      store(:dst, round_float(s))
    end

    SIMD::Kernel::Compiler.compile_family :f64_arith,
      params: {dst: Slice(Float64), input: Slice(Float64), src_b: Slice(Float64), scale: Float64},
      element_type: Float64 do
      x = load(:input)
      y = load(:src_b)
      d = div_float(add_float(x, :scale), add_float(abs_float(y), :scale))
      store(:dst, floor_float(ceil_float(trunc_float(d))))
    end

    SIMD::Kernel::Compiler.compile_family :f32_sqrt_rsqrt,
      params: {dst: Slice(Float32), input: Slice(Float32), src_b: Slice(Float32)},
      element_type: Float32 do
      x = load(:input)
      y = load(:src_b)
      store(:dst, add_float(sqrt_float(x), rsqrt_float(y)))
    end

    SIMD::Kernel::Compiler.compile_family :f32_fma,
      params: {dst: Slice(Float32), input: Slice(Float32), src_b: Slice(Float32), src_c: Slice(Float32)},
      element_type: Float32,
      fuse_fma: true do
      x = load(:input)
      y = load(:src_b)
      z = load(:src_c)
      v0 = mul_add_float(x, y, z)
      v1 = mul_sub_float(v0, x, y)
      store(:dst, neg_mul_add_float(v1, y, z))
    end

    SIMD::Kernel::Compiler.compile_family :f64_fma,
      params: {dst: Slice(Float64), input: Slice(Float64), src_b: Slice(Float64), src_c: Slice(Float64)},
      element_type: Float64,
      fuse_fma: true do
      x = load(:input)
      y = load(:src_b)
      z = load(:src_c)
      store(:dst, mul_add_float(x, y, z))
    end

    # 2. NaN / signed-zero min_float and max_float
    SIMD::Kernel::Compiler.compile_family :f32_min,
      params: {dst: Slice(Float32), input: Slice(Float32), src_b: Slice(Float32)},
      element_type: Float32 do
      store(:dst, min_float(load(:input), load(:src_b)))
    end

    SIMD::Kernel::Compiler.compile_family :f32_max,
      params: {dst: Slice(Float32), input: Slice(Float32), src_b: Slice(Float32)},
      element_type: Float32 do
      store(:dst, max_float(load(:input), load(:src_b)))
    end

    SIMD::Kernel::Compiler.compile_family :f64_min,
      params: {dst: Slice(Float64), input: Slice(Float64), src_b: Slice(Float64)},
      element_type: Float64 do
      store(:dst, min_float(load(:input), load(:src_b)))
    end

    SIMD::Kernel::Compiler.compile_family :f64_max,
      params: {dst: Slice(Float64), input: Slice(Float64), src_b: Slice(Float64)},
      element_type: Float64 do
      store(:dst, max_float(load(:input), load(:src_b)))
    end

    # 3. store_trunc / store_round (including zero-user-param Float64 -> Int32) and store_sat
    SIMD::Kernel::Compiler.compile_family :f32_to_i32_trunc,
      params: {dst: Slice(Int32), input: Slice(Float32)},
      element_type: Float32 do
      store_trunc(:dst, load(:input))
    end

    SIMD::Kernel::Compiler.compile_family :f32_to_i32_round,
      params: {dst: Slice(Int32), input: Slice(Float32)},
      element_type: Float32 do
      store_round(:dst, load(:input))
    end

    # Zero-user-param Float64 -> Int32 (synthetic bound entries in _simd_params)
    SIMD::Kernel::Compiler.compile_family :f64_to_i32_trunc,
      params: {dst: Slice(Int32), input: Slice(Float64)},
      element_type: Float64 do
      store_trunc(:dst, load(:input))
    end

    SIMD::Kernel::Compiler.compile_family :f64_to_i32_round,
      params: {dst: Slice(Int32), input: Slice(Float64)},
      element_type: Float64 do
      store_round(:dst, load(:input))
    end

    SIMD::Kernel::Compiler.compile_family :f32_to_u8_sat,
      params: {dst: Bytes, input: Slice(Float32)},
      element_type: Float32 do
      store_sat(:dst, load(:input))
    end

    SIMD::Kernel::Compiler.compile_family :f32_to_i16_sat,
      params: {dst: Slice(Int16), input: Slice(Float32)},
      element_type: Float32 do
      store_sat(:dst, load(:input))
    end

    # 4. 128-byte pairwise sum_float / dot_float
    SIMD::Kernel::Compiler.compile_family :f32_sum,
      params: {input: Slice(Float32)},
      element_type: Float32 do
      sum_float(load(:input))
    end

    SIMD::Kernel::Compiler.compile_family :f32_dot,
      params: {input: Slice(Float32), src_b: Slice(Float32)},
      element_type: Float32 do
      dot_float(load(:input), load(:src_b))
    end

    SIMD::Kernel::Compiler.compile_family :f64_sum,
      params: {input: Slice(Float64)},
      element_type: Float64 do
      sum_float(load(:input))
    end

    SIMD::Kernel::Compiler.compile_family :f64_dot,
      params: {input: Slice(Float64), src_b: Slice(Float64)},
      element_type: Float64 do
      dot_float(load(:input), load(:src_b))
    end

    # 5. High-pressure (>24 live regs) graph triggering v8..v15 callee-saved clobbers
    SIMD::Kernel::Compiler.compile_family :high_pressure_f32,
      params: {
        dst: Slice(Float32), input: Slice(Float32), src_b: Slice(Float32), src_c: Slice(Float32),
        p0: Float32, p1: Float32, p2: Float32, p3: Float32,
        p4: Float32, p5: Float32, p6: Float32, p7: Float32,
        p8: Float32, p9: Float32, p10: Float32, p11: Float32,
        p12: Float32, p13: Float32, p14: Float32, p15: Float32,
        p16: Float32, p17: Float32,
      },
      element_type: Float32,
      private_kernels: false do
      x = load(:input)
      y = load(:src_b)
      z = load(:src_c)
      v0 = mul_add_float(x, :p0, :p1)
      v1 = mul_add_float(y, :p2, :p3)
      v2 = mul_add_float(z, :p4, :p5)
      v3 = add_float(mul_float(x, :p6), mul_float(y, :p7))
      v4 = sub_float(mul_float(y, :p8), mul_float(z, :p9))
      v5 = add_float(mul_float(z, :p10), mul_float(x, :p11))
      v6 = min_float(v0, v1)
      v7 = max_float(v2, v3)
      v8 = mul_add_float(v4, :p12, v5)
      v9 = mul_sub_float(v6, :p13, v7)
      v10 = neg_mul_add_float(v8, :p14, v9)
      v11 = add_float(add_float(v0, v1), add_float(v2, v3))
      v12 = add_float(add_float(v4, v5), add_float(v10, :p15))
      v13 = mul_add_float(v11, :p16, :p17)
      store(:dst, add_float(v13, v12))
    end

    # 6. store_packed (UInt8, Int8, UInt16) via compile_family
    SIMD::Kernel::Compiler.compile_family :packed_u8,
      params: {dst: Bytes, input: Bytes, low: UInt8, high: UInt8},
      element_type: UInt8,
      private_kernels: false do
      m = between(load(:input), :low, :high)
      store_packed(:dst, m)
    end

    SIMD::Kernel::Compiler.compile_family :packed_i8,
      params: {dst: Bytes, input: Slice(Int8), low: Int8, high: Int8},
      element_type: Int8,
      private_kernels: false do
      m = between(load(:input), :low, :high)
      store_packed(:dst, m)
    end

    SIMD::Kernel::Compiler.compile_family :packed_u16,
      params: {dst: Bytes, input: Slice(UInt16), low: UInt16, high: UInt16},
      element_type: UInt16,
      private_kernels: false do
      m = between(load(:input), :low, :high)
      store_packed(:dst, m)
    end

    # 7. dot_widen (UInt8, Int8, mixed u8 x i8) via compile_family
    #    Auto and Backend::NEON -> _neon_dotprod / _neon_i8mm when supported, else baseline _neon.
    SIMD::Kernel::Compiler.compile_family :dot_u8,
      params: {input: Bytes, src_b: Bytes},
      element_type: UInt8,
      private_kernels: false do
      dot_widen(load(:input), load(:src_b))
    end

    SIMD::Kernel::Compiler.compile_family :dot_i8,
      params: {input: Slice(Int8), src_b: Slice(Int8)},
      element_type: Int8,
      private_kernels: false do
      dot_widen(load(:input), load(:src_b))
    end

    SIMD::Kernel::Compiler.compile_family :dot_u8_i8,
      params: {input: Bytes, src_b: Slice(Int8)},
      element_type: UInt8 do
      dot_widen(load(:input), load(:src_b))
    end

    SIMD::Kernel::Compiler.compile_family :dot_i8_u8_rev,
      params: {input: Bytes, src_b: Slice(Int8)},
      element_type: UInt8 do
      dot_widen(load(:src_b), load(:input))
    end

    SIMD::Kernel::Compiler.compile_family :packed_first_u8,
      params: {dst: Bytes, input: Bytes, low: UInt8, high: UInt8},
      element_type: UInt8 do
      m = between(load(:input), :low, :high)
      store_packed(:dst, m)
      first_match(m)
    end
  end

  module ARM64::Search::Check
    SIZES    = (0..68).to_a + [127, 128, 129, 255, 256, 257, 511, 512, 513, 515]
    BACKENDS = [SIMD::Backend::NEON, SIMD::Backend::Auto]
    class_property checks = 0_i64

    def self.check(actual, expected, what : String) : Nil
      raise "Byte search ARM64 #{what}: got #{actual.inspect}, want #{expected.inspect}" unless actual == expected
      @@checks += 1
    end

    def self.check_f32_bits(actual : Float32, expected : Float32, what : String) : Nil
      a_bits = actual.unsafe_as(UInt32)
      e_bits = expected.unsafe_as(UInt32)
      if actual.nan? && expected.nan?
        @@checks += 1
        return
      end
      raise "Byte search ARM64 #{what}: got #{actual} (0x#{a_bits.to_s(16)}), want #{expected} (0x#{e_bits.to_s(16)})" unless a_bits == e_bits
      @@checks += 1
    end

    def self.check_f64_bits(actual : Float64, expected : Float64, what : String) : Nil
      a_bits = actual.unsafe_as(UInt64)
      e_bits = expected.unsafe_as(UInt64)
      if actual.nan? && expected.nan?
        @@checks += 1
        return
      end
      raise "Byte search ARM64 #{what}: got #{actual} (0x#{a_bits.to_s(16)}), want #{expected} (0x#{e_bits.to_s(16)})" unless a_bits == e_bits
      @@checks += 1
    end

    def self.check_f32_exact_bits(actual : Float32, expected : Float32, what : String) : Nil
      a_bits = actual.unsafe_as(UInt32)
      e_bits = expected.unsafe_as(UInt32)
      raise "Byte search ARM64 #{what}: got 0x#{a_bits.to_s(16)}, want 0x#{e_bits.to_s(16)}" unless a_bits == e_bits
      @@checks += 1
    end

    def self.check_f64_exact_bits(actual : Float64, expected : Float64, what : String) : Nil
      a_bits = actual.unsafe_as(UInt64)
      e_bits = expected.unsafe_as(UInt64)
      raise "Byte search ARM64 #{what}: got 0x#{a_bits.to_s(16)}, want 0x#{e_bits.to_s(16)}" unless a_bits == e_bits
      @@checks += 1
    end

    def self.check_f32_slice(actual : Slice(Float32), expected : Slice(Float32), what : String) : Nil
      check(actual.size, expected.size, "#{what} size")
      actual.size.times { |i| check_f32_bits(actual[i], expected[i], "#{what}[#{i}]") }
    end

    def self.check_f64_slice(actual : Slice(Float64), expected : Slice(Float64), what : String) : Nil
      check(actual.size, expected.size, "#{what} size")
      actual.size.times { |i| check_f64_bits(actual[i], expected[i], "#{what}[#{i}]") }
    end

    def self.check_raises(what : String, &block) : Nil
      raised = false
      begin
        yield
      rescue ArgumentError
        raised = true
      end
      raise "Byte search ARM64 #{what}: expected ArgumentError" unless raised
      @@checks += 1
    end

    def self.active_backends : Array(SIMD::Backend)
      BACKENDS.select { |b| !b.neon? || SIMD::CPU.supported?(b) }
    end

    def self.run_float_families : Nil
      SIZES.each do |n|
        a32 = Slice(Float32).new(n) { |i| ((i % 29) - 14).to_f32 * 0.75_f32 + 0.125_f32 }
        b32 = Slice(Float32).new(n) { |i| ((i % 19) - 9).to_f32 * 0.5_f32 - 0.25_f32 }
        c32 = Slice(Float32).new(n) { |i| ((i % 13) - 6).to_f32 * 0.25_f32 + 1.0_f32 }
        pos32 = Slice(Float32).new(n) { |i| (i % 64 + 1).to_f32 * 0.5_f32 }

        a64 = Slice(Float64).new(n) { |i| ((i % 29) - 14).to_f64 * 0.75 + 0.125 }
        b64 = Slice(Float64).new(n) { |i| ((i % 19) - 9).to_f64 * 0.5 - 0.25 }
        c64 = Slice(Float64).new(n) { |i| ((i % 13) - 6).to_f64 * 0.25 + 1.0 }

        # Arithmetic and FMA
        want_a32 = Slice(Float32).new(n, 0.0_f32)
        ARM64::Search::Families.f32_arith(want_a32, a32, b32, 1.5_f32, backend: SIMD::Backend::Scalar)
        want_a64 = Slice(Float64).new(n, 0.0)
        ARM64::Search::Families.f64_arith(want_a64, a64, b64, 1.5, backend: SIMD::Backend::Scalar)
        want_fma32 = Slice(Float32).new(n, 0.0_f32)
        ARM64::Search::Families.f32_fma(want_fma32, a32, b32, c32, backend: SIMD::Backend::Scalar)
        want_fma64 = Slice(Float64).new(n, 0.0)
        ARM64::Search::Families.f64_fma(want_fma64, a64, b64, c64, backend: SIMD::Backend::Scalar)
        want_sq32 = Slice(Float32).new(n, 0.0_f32)
        ARM64::Search::Families.f32_sqrt_rsqrt(want_sq32, pos32, pos32, backend: SIMD::Backend::Scalar)

        # Pairwise reductions (bit-exact against Scalar)
        want_sum32 = ARM64::Search::Families.f32_sum(a32, backend: SIMD::Backend::Scalar)
        want_dot32 = ARM64::Search::Families.f32_dot(a32, b32, backend: SIMD::Backend::Scalar)
        want_sum64 = ARM64::Search::Families.f64_sum(a64, backend: SIMD::Backend::Scalar)
        want_dot64 = ARM64::Search::Families.f64_dot(a64, b64, backend: SIMD::Backend::Scalar)

        # High-pressure >24 live regs (v8..v15 clobbers)
        want_hp = Slice(Float32).new(n, 0.0_f32)
        ARM64::Search::Families.high_pressure_f32(
          want_hp, a32, b32, c32,
          0.5_f32, 1.0_f32, 1.5_f32, 2.0_f32,
          2.5_f32, 3.0_f32, 3.5_f32, 4.0_f32,
          -0.5_f32, -1.0_f32, -1.5_f32, 0.25_f32,
          0.75_f32, -0.25_f32, 1.25_f32, -0.75_f32,
          0.5_f32, -0.125_f32,
          backend: SIMD::Backend::Scalar
        )

        active_backends.each do |backend|
          got_a32 = Slice(Float32).new(n, 0.0_f32)
          ARM64::Search::Families.f32_arith(got_a32, a32, b32, 1.5_f32, backend: backend)
          check_f32_slice(got_a32, want_a32, "f32_arith n=#{n} #{backend}")

          got_a64 = Slice(Float64).new(n, 0.0)
          ARM64::Search::Families.f64_arith(got_a64, a64, b64, 1.5, backend: backend)
          check_f64_slice(got_a64, want_a64, "f64_arith n=#{n} #{backend}")

          got_fma32 = Slice(Float32).new(n, 0.0_f32)
          ARM64::Search::Families.f32_fma(got_fma32, a32, b32, c32, backend: backend)
          check_f32_slice(got_fma32, want_fma32, "f32_fma n=#{n} #{backend}")

          got_fma64 = Slice(Float64).new(n, 0.0)
          ARM64::Search::Families.f64_fma(got_fma64, a64, b64, c64, backend: backend)
          check_f64_slice(got_fma64, want_fma64, "f64_fma n=#{n} #{backend}")

          got_sq32 = Slice(Float32).new(n, 0.0_f32)
          ARM64::Search::Families.f32_sqrt_rsqrt(got_sq32, pos32, pos32, backend: backend)
          n.times do |i|
            diff = (got_sq32[i] - want_sq32[i]).abs
            raise "Byte search ARM64 f32_sqrt_rsqrt n=#{n} [#{i}] #{backend}: diff=#{diff}" unless diff <= 1e-3_f32
            @@checks += 1
          end

          check_f32_bits(ARM64::Search::Families.f32_sum(a32, backend: backend), want_sum32, "f32_sum n=#{n} #{backend}")
          check_f32_bits(ARM64::Search::Families.f32_dot(a32, b32, backend: backend), want_dot32, "f32_dot n=#{n} #{backend}")
          check_f64_bits(ARM64::Search::Families.f64_sum(a64, backend: backend), want_sum64, "f64_sum n=#{n} #{backend}")
          check_f64_bits(ARM64::Search::Families.f64_dot(a64, b64, backend: backend), want_dot64, "f64_dot n=#{n} #{backend}")

          got_hp = Slice(Float32).new(n, 0.0_f32)
          ARM64::Search::Families.high_pressure_f32(
            got_hp, a32, b32, c32,
            0.5_f32, 1.0_f32, 1.5_f32, 2.0_f32,
            2.5_f32, 3.0_f32, 3.5_f32, 4.0_f32,
            -0.5_f32, -1.0_f32, -1.5_f32, 0.25_f32,
            0.75_f32, -0.25_f32, 1.25_f32, -0.75_f32,
          0.5_f32, -0.125_f32,
            backend: backend
          )
          check_f32_slice(got_hp, want_hp, "high_pressure_f32 n=#{n} #{backend}")
        end
      end

      # Edge cases: NaN, -0.0, +0.0, +-Inf, out-of-range conversions
      edge_f32_a = Slice[
        0.0_f32, -0.0_f32, Float32::NAN, 1.5_f32, -1.5_f32, 2.5_f32, -2.5_f32,
        Float32::INFINITY, -Float32::INFINITY, 1.0e20_f32, -1.0e20_f32,
        -2147483648.0_f32, 2147483520.0_f32, 255.4_f32, -10.0_f32, 300.0_f32,
        Float32::NAN, -0.0_f32, 0.0_f32,
      ]
      edge_f32_b = Slice[
        -0.0_f32, 0.0_f32, 3.0_f32, Float32::NAN, -1.5_f32, 2.0_f32, -3.0_f32,
        -Float32::INFINITY, Float32::INFINITY, 5.0_f32, -5.0_f32,
        0.0_f32, 0.0_f32, 100.0_f32, -20.0_f32, 127.0_f32,
        Float32::NAN, -0.0_f32, 0.0_f32,
      ]
      edge_f64_a = Slice[
        0.0, -0.0, Float64::NAN, 1.5, -1.5, 2.5, -2.5,
        Float64::INFINITY, -Float64::INFINITY, 1.0e20, -1.0e20,
        -2147483648.0, 2147483647.0, 2147483648.0, -2147483649.0, 40000.0,
        -40000.0, Float64::NAN, -0.0,
      ]
      edge_f64_b = Slice[
        -0.0, 0.0, 3.0, Float64::NAN, -1.5, 2.0, -3.0,
        -Float64::INFINITY, Float64::INFINITY, 5.0, -5.0,
        0.0, 0.0, 1.0, -1.0, 100.0,
        -100.0, Float64::NAN, 0.0,
      ]

      n32 = edge_f32_a.size
      n64 = edge_f64_a.size
      w_min32 = Slice(Float32).new(n32, 0.0_f32)
      w_max32 = Slice(Float32).new(n32, 0.0_f32)
      w_tr32 = Slice(Int32).new(n32, 0)
      w_rd32 = Slice(Int32).new(n32, 0)
      w_sat32 = Bytes.new(n32, 0_u8)
      ARM64::Search::Families.f32_min(w_min32, edge_f32_a, edge_f32_b, backend: SIMD::Backend::Scalar)
      ARM64::Search::Families.f32_max(w_max32, edge_f32_a, edge_f32_b, backend: SIMD::Backend::Scalar)
      ARM64::Search::Families.f32_to_i32_trunc(w_tr32, edge_f32_a, backend: SIMD::Backend::Scalar)
      ARM64::Search::Families.f32_to_i32_round(w_rd32, edge_f32_a, backend: SIMD::Backend::Scalar)
      ARM64::Search::Families.f32_to_u8_sat(w_sat32, edge_f32_a, backend: SIMD::Backend::Scalar)

      w_min64 = Slice(Float64).new(n64, 0.0)
      w_max64 = Slice(Float64).new(n64, 0.0)
      w_tr64 = Slice(Int32).new(n64, 0)
      w_rd64 = Slice(Int32).new(n64, 0)
      w_sat16 = Slice(Int16).new(n32, 0_i16)
      ARM64::Search::Families.f64_min(w_min64, edge_f64_a, edge_f64_b, backend: SIMD::Backend::Scalar)
      ARM64::Search::Families.f64_max(w_max64, edge_f64_a, edge_f64_b, backend: SIMD::Backend::Scalar)
      ARM64::Search::Families.f64_to_i32_trunc(w_tr64, edge_f64_a, backend: SIMD::Backend::Scalar)
      ARM64::Search::Families.f64_to_i32_round(w_rd64, edge_f64_a, backend: SIMD::Backend::Scalar)
      ARM64::Search::Families.f32_to_i16_sat(w_sat16, edge_f32_a, backend: SIMD::Backend::Scalar)

      active_backends.each do |backend|
        g_min32 = Slice(Float32).new(n32, 0.0_f32)
        g_max32 = Slice(Float32).new(n32, 0.0_f32)
        g_tr32 = Slice(Int32).new(n32, 0)
        g_rd32 = Slice(Int32).new(n32, 0)
        g_sat32 = Bytes.new(n32, 0_u8)
        ARM64::Search::Families.f32_min(g_min32, edge_f32_a, edge_f32_b, backend: backend)
        ARM64::Search::Families.f32_max(g_max32, edge_f32_a, edge_f32_b, backend: backend)
        ARM64::Search::Families.f32_to_i32_trunc(g_tr32, edge_f32_a, backend: backend)
        ARM64::Search::Families.f32_to_i32_round(g_rd32, edge_f32_a, backend: backend)
        ARM64::Search::Families.f32_to_u8_sat(g_sat32, edge_f32_a, backend: backend)
        check_f32_slice(g_min32, w_min32, "f32_min edges #{backend}")
        check_f32_slice(g_max32, w_max32, "f32_max edges #{backend}")
        check(g_tr32, w_tr32, "f32_to_i32_trunc edges #{backend}")
        check(g_rd32, w_rd32, "f32_to_i32_round edges #{backend}")
        check(g_sat32, w_sat32, "f32_to_u8_sat edges #{backend}")

        g_min64 = Slice(Float64).new(n64, 0.0)
        g_max64 = Slice(Float64).new(n64, 0.0)
        g_tr64 = Slice(Int32).new(n64, 0)
        g_rd64 = Slice(Int32).new(n64, 0)
        g_sat16 = Slice(Int16).new(n32, 0_i16)
        ARM64::Search::Families.f64_min(g_min64, edge_f64_a, edge_f64_b, backend: backend)
        ARM64::Search::Families.f64_max(g_max64, edge_f64_a, edge_f64_b, backend: backend)
        ARM64::Search::Families.f64_to_i32_trunc(g_tr64, edge_f64_a, backend: backend)
        ARM64::Search::Families.f64_to_i32_round(g_rd64, edge_f64_a, backend: backend)
        ARM64::Search::Families.f32_to_i16_sat(g_sat16, edge_f32_a, backend: backend)
        check_f64_slice(g_min64, w_min64, "f64_min edges #{backend}")
        check_f64_slice(g_max64, w_max64, "f64_max edges #{backend}")
        check(g_tr64, w_tr64, "f64_to_i32_trunc edges #{backend}")
        check(g_rd64, w_rd64, "f64_to_i32_round edges #{backend}")
        check(g_sat16, w_sat16, "f32_to_i16_sat edges #{backend}")
      end
    end

    def self.run_public_neon : Nil
      # 1. ordered_extrema: sNaN, qNaN, two-NaN ties (the left payload is kept), signed zeros
      snan32_a = 0x7F80_0011_u32.unsafe_as(Float32)
      snan32_b = 0x7F80_0022_u32.unsafe_as(Float32)
      qnan32_a = 0x7FC0_0033_u32.unsafe_as(Float32)
      qnan32_b = 0x7FC0_0044_u32.unsafe_as(Float32)
      oe_a32 = Slice[snan32_a, qnan32_a, snan32_a, 1.0_f32, 0.0_f32, -0.0_f32, -2.0_f32, 5.0_f32, snan32_b]
      oe_b32 = Slice[snan32_b, qnan32_b, 2.0_f32, qnan32_b, -0.0_f32, 0.0_f32, 3.0_f32, 1.0_f32, qnan32_a]
      w_omin32 = Slice(Float32).new(oe_a32.size, 0.0_f32)
      w_omax32 = Slice(Float32).new(oe_a32.size, 0.0_f32)
      SIMD.min_num(w_omin32, oe_a32, oe_b32, backend: SIMD::Backend::Scalar)
      SIMD.max_num(w_omax32, oe_a32, oe_b32, backend: SIMD::Backend::Scalar)

      snan64_a = 0x7FF0_0000_0000_0011_u64.unsafe_as(Float64)
      snan64_b = 0x7FF0_0000_0000_0022_u64.unsafe_as(Float64)
      qnan64_a = 0x7FF8_0000_0000_0033_u64.unsafe_as(Float64)
      qnan64_b = 0x7FF8_0000_0000_0044_u64.unsafe_as(Float64)
      oe_a64 = Slice[snan64_a, qnan64_a, snan64_a, 1.0, 0.0, -0.0, -2.0, 5.0, snan64_b]
      oe_b64 = Slice[snan64_b, qnan64_b, 2.0, qnan64_b, -0.0, 0.0, 3.0, 1.0, qnan64_a]
      w_omin64 = Slice(Float64).new(oe_a64.size, 0.0)
      w_omax64 = Slice(Float64).new(oe_a64.size, 0.0)
      SIMD.min_num(w_omin64, oe_a64, oe_b64, backend: SIMD::Backend::Scalar)
      SIMD.max_num(w_omax64, oe_a64, oe_b64, backend: SIMD::Backend::Scalar)

      active_backends.each do |backend|
        g_omin32 = Slice(Float32).new(oe_a32.size, 0.0_f32)
        g_omax32 = Slice(Float32).new(oe_a32.size, 0.0_f32)
        SIMD.min_num(g_omin32, oe_a32, oe_b32, backend: backend)
        SIMD.max_num(g_omax32, oe_a32, oe_b32, backend: backend)
        oe_a32.size.times do |i|
          check_f32_exact_bits(g_omin32[i], w_omin32[i], "min_num f32[#{i}] #{backend}")
          check_f32_exact_bits(g_omax32[i], w_omax32[i], "max_num f32[#{i}] #{backend}")
        end

        g_omin64 = Slice(Float64).new(oe_a64.size, 0.0)
        g_omax64 = Slice(Float64).new(oe_a64.size, 0.0)
        SIMD.min_num(g_omin64, oe_a64, oe_b64, backend: backend)
        SIMD.max_num(g_omax64, oe_a64, oe_b64, backend: backend)
        oe_a64.size.times do |i|
          check_f64_exact_bits(g_omin64[i], w_omin64[i], "min_num f64[#{i}] #{backend}")
          check_f64_exact_bits(g_omax64[i], w_omax64[i], "max_num f64[#{i}] #{backend}")
        end
      end

      # 2. byte_search, find_any_of (6 needles -> find_any_nibble_exact, or SVE2 MATCH), predicates,
      #    packed_masks, numeric, logical, lookup, integer_helpers, clamp
      SIZES.each do |n|
        a = Bytes.new(n) { |i| ((i * 37 + 11) & 0x7F).to_u8 }
        b = Bytes.new(n) { |i| ((i * 53 + 7) & 0xFF).to_u8 }
        a_copy = a.dup
        a_copy[n - 1] ^= 1_u8 if n > 0

        # Needles designed to trigger nibble-LUT false positives (0x12, 0x34 -> false pos 0x14, 0x32)
        needles_verified = Bytes[0x12_u8, 0x34_u8, 0x56_u8, 0x78_u8, 0x9A_u8, 0xBC_u8]
        hay = Bytes.new(n) { |i| i.even? ? 0x14_u8 : 0x32_u8 }
        hay[n - 1] = 0x9A_u8 if n > 0

        active_backends.each do |backend|
          check(SIMD.find_byte(a, 0x7F_u8, backend: backend), SIMD.find_byte(a, 0x7F_u8, backend: SIMD::Backend::Scalar), "find_byte n=#{n} #{backend}")
          check(SIMD.count_byte(a, 0x11_u8, backend: backend), SIMD.count_byte(a, 0x11_u8, backend: SIMD::Backend::Scalar), "count_byte n=#{n} #{backend}")
          check(SIMD.first_non_ascii(b, backend: backend), SIMD.first_non_ascii(b, backend: SIMD::Backend::Scalar), "first_non_ascii n=#{n} #{backend}")
          check(SIMD.find_any2(a, 0x22_u8, 0x33_u8, backend: backend), SIMD.find_any2(a, 0x22_u8, 0x33_u8, backend: SIMD::Backend::Scalar), "find_any2 n=#{n} #{backend}")
          check(SIMD.find_any3(a, 0x22_u8, 0x33_u8, 0x44_u8, backend: backend), SIMD.find_any3(a, 0x22_u8, 0x33_u8, 0x44_u8, backend: SIMD::Backend::Scalar), "find_any3 n=#{n} #{backend}")
          check(SIMD.first_mismatch(a, a_copy, backend: backend), SIMD.first_mismatch(a, a_copy, backend: SIMD::Backend::Scalar), "first_mismatch n=#{n} #{backend}")
          check(SIMD.equal_bytes?(a, a_copy, backend: backend), SIMD.equal_bytes?(a, a_copy, backend: SIMD::Backend::Scalar), "equal_bytes? n=#{n} #{backend}")
          check(SIMD.find_byte_range(a, 0x30_u8, 0x39_u8, backend: backend), SIMD.find_byte_range(a, 0x30_u8, 0x39_u8, backend: SIMD::Backend::Scalar), "find_byte_range n=#{n} #{backend}")
          check(SIMD.count_byte_range(a, 0x30_u8, 0x39_u8, backend: backend), SIMD.count_byte_range(a, 0x30_u8, 0x39_u8, backend: SIMD::Backend::Scalar), "count_byte_range n=#{n} #{backend}")
          check(SIMD.find_byte_class(a, SIMD::Byte::Class::ASCIIDigit, backend: backend), SIMD.find_byte_class(a, SIMD::Byte::Class::ASCIIDigit, backend: SIMD::Backend::Scalar), "find_byte_class n=#{n} #{backend}")
          check(SIMD.count_byte_class(a, SIMD::Byte::Class::ASCIIDigit, backend: backend), SIMD.count_byte_class(a, SIMD::Byte::Class::ASCIIDigit, backend: SIMD::Backend::Scalar), "count_byte_class n=#{n} #{backend}")
          check(SIMD.find_any_of(hay, needles_verified, backend: backend), SIMD.find_any_of(hay, needles_verified, backend: SIMD::Backend::Scalar), "find_any_of verified n=#{n} #{backend}")

          # Predicates
          w_eq = Bytes.new(n, 0_u8)
          g_eq = Bytes.new(n, 0_u8)
          SIMD.equal_mask(w_eq, a, b, backend: SIMD::Backend::Scalar)
          SIMD.equal_mask(g_eq, a, b, backend: backend)
          check(g_eq, w_eq, "equal_mask n=#{n} #{backend}")

          w_ne = Bytes.new(n, 0_u8)
          g_ne = Bytes.new(n, 0_u8)
          SIMD.not_equal_mask(w_ne, a, b, backend: SIMD::Backend::Scalar)
          SIMD.not_equal_mask(g_ne, a, b, backend: backend)
          check(g_ne, w_ne, "not_equal_mask n=#{n} #{backend}")

          w_le = Bytes.new(n, 0_u8)
          g_le = Bytes.new(n, 0_u8)
          SIMD.less_equal_mask(w_le, a, b, backend: SIMD::Backend::Scalar)
          SIMD.less_equal_mask(g_le, a, b, backend: backend)
          check(g_le, w_le, "less_equal_mask n=#{n} #{backend}")

          # Packed masks
          pbytes = (n + 7) // 8
          w_pk = Bytes.new(pbytes, 0_u8)
          g_pk = Bytes.new(pbytes, 0_u8)
          SIMD.pack_mask(w_pk, w_eq, backend: SIMD::Backend::Scalar)
          SIMD.pack_mask(g_pk, w_eq, backend: backend)
          check(g_pk, w_pk, "pack_mask n=#{n} #{backend}")

          w_un = Bytes.new(n, 0_u8)
          g_un = Bytes.new(n, 0_u8)
          SIMD.unpack_mask(w_un, w_pk, backend: SIMD::Backend::Scalar)
          SIMD.unpack_mask(g_un, g_pk, backend: backend)
          check(g_un, w_un, "unpack_mask n=#{n} #{backend}")

          w_sel = Bytes.new(n, 0_u8)
          g_sel = Bytes.new(n, 0_u8)
          SIMD.select_mask_packed(w_sel, w_pk, a, b, backend: SIMD::Backend::Scalar)
          SIMD.select_mask_packed(g_sel, g_pk, a, b, backend: backend)
          check(g_sel, w_sel, "select_mask_packed n=#{n} #{backend}")

          w_rng = Bytes.new(pbytes, 0_u8)
          g_rng = Bytes.new(pbytes, 0_u8)
          w_idx = SIMD.range_mask_packed(w_rng, a, 0x20_u8, 0x50_u8, backend: SIMD::Backend::Scalar)
          g_idx = SIMD.range_mask_packed(g_rng, a, 0x20_u8, 0x50_u8, backend: backend)
          check(g_idx, w_idx, "range_mask_packed idx n=#{n} #{backend}")
          check(g_rng, w_rng, "range_mask_packed bits n=#{n} #{backend}")

          # Logical, lookup, numeric, integer_helpers
          w_not = Bytes.new(n, 0_u8)
          g_not = Bytes.new(n, 0_u8)
          SIMD.bit_not(w_not, a, backend: SIMD::Backend::Scalar)
          SIMD.bit_not(g_not, a, backend: backend)
          check(g_not, w_not, "bit_not n=#{n} #{backend}")

          w_an = Bytes.new(n, 0_u8)
          g_an = Bytes.new(n, 0_u8)
          SIMD.bit_andnot(w_an, a, b, backend: SIMD::Backend::Scalar)
          SIMD.bit_andnot(g_an, a, b, backend: backend)
          check(g_an, w_an, "bit_andnot n=#{n} #{backend}")

          lut = Bytes.new(16) { |i| (0xF0 - i * 7).to_u8 }
          w_lu = Bytes.new(n, 0_u8)
          g_lu = Bytes.new(n, 0_u8)
          SIMD.lookup16_zero(w_lu, lut, b, backend: SIMD::Backend::Scalar)
          SIMD.lookup16_zero(g_lu, lut, b, backend: backend)
          check(g_lu, w_lu, "lookup16_zero n=#{n} #{backend}")

          w_avg = Bytes.new(n, 0_u8)
          g_avg = Bytes.new(n, 0_u8)
          SIMD.average_ceil(w_avg, a, b, backend: SIMD::Backend::Scalar)
          SIMD.average_ceil(g_avg, a, b, backend: backend)
          check(g_avg, w_avg, "average_ceil n=#{n} #{backend}")

          w_ad = Bytes.new(n, 0_u8)
          g_ad = Bytes.new(n, 0_u8)
          SIMD.abs_diff(w_ad, a, b, backend: SIMD::Backend::Scalar)
          SIMD.abs_diff(g_ad, a, b, backend: backend)
          check(g_ad, w_ad, "abs_diff n=#{n} #{backend}")

          w_sb = Bytes.new(n, 0_u8)
          g_sb = Bytes.new(n, 0_u8)
          SIMD.select_bits(w_sb, w_eq, a, b, backend: SIMD::Backend::Scalar)
          SIMD.select_bits(g_sb, w_eq, a, b, backend: backend)
          check(g_sb, w_sb, "select_bits n=#{n} #{backend}")

          w_sat = Bytes.new(n, 0_u8)
          g_sat = Bytes.new(n, 0_u8)
          SIMD.add_saturating(w_sat, a, b, backend: SIMD::Backend::Scalar)
          SIMD.add_saturating(g_sat, a, b, backend: backend)
          check(g_sat, w_sat, "add_saturating u8 n=#{n} #{backend}")
        end
      end

      # 3. Error contracts: validate_mask_lanes! with an invalid tail byte, and clamp with invalid
      #    8/16/32-bit bounds
      active_backends.each do |backend|
        # Invalid mask lane in the tail (index 33 of 35)
        bad_lanes = Bytes.new(35, 0_u8)
        bad_lanes[33] = 0x01_u8
        out_pk = Bytes.new(5, 0_u8)
        check_raises("validate_mask_lanes! tail #{backend}") do
          SIMD.pack_mask(out_pk, bad_lanes, backend: backend)
        end

        # Clamp invalid bounds (8-bit, 16-bit, 32-bit)
        {% for t in [UInt8, Int8, UInt16, Int16, UInt32, Int32] %}
          lo_t = Slice({{t}}).new(35, {{t}}.new!(10))
          hi_t = Slice({{t}}).new(35, {{t}}.new!(20))
          vals_t = Slice({{t}}).new(35, {{t}}.new!(15))
          dst_t = Slice({{t}}).new(35, {{t}}.new!(99))
          SIMD.clamp(dst_t, vals_t, lo_t, hi_t, backend: backend)
          check(dst_t.all? { |v| v == {{t}}.new!(15) }, true, "clamp valid {{t}} #{backend}")
          lo_t[33] = {{t}}.new!(25)
          check_raises("clamp invalid bound {{t}} #{backend}") do
            SIMD.clamp(dst_t, vals_t, lo_t, hi_t, backend: backend)
          end
        {% end %}

        # Aliasing error contract (partial overlap)
        buf = Bytes.new(40, 1_u8)
        check_raises("partial overlap add #{backend}") do
          SIMD.add(buf[1, 32], buf[0, 32], buf[0, 32], backend: backend)
        end
      end
    end

    def self.run_store_packed_and_dot_widen : Nil
      SIZES.each do |n|
        u8_a = Bytes.new(n) { |i| ((i * 29 + 3) & 0xFF).to_u8 }
        u8_b = Bytes.new(n) { |i| ((i * 41 + 17) & 0xFF).to_u8 }
        i8_a = Slice(Int8).new(n) { |i| Int8.new!(((i * 31 + 5) & 0xFF) - 128) }
        i8_b = Slice(Int8).new(n) { |i| Int8.new!(((i * 19 + 13) & 0xFF) - 128) }
        u16_a = Slice(UInt16).new(n) { |i| ((i * 257 + 19) & 0xFFFF).to_u16 }
        pbytes = (n + 7) // 8

        w_pu8 = Bytes.new(pbytes, 0_u8)
        w_pi8 = Bytes.new(pbytes, 0_u8)
        w_pu16 = Bytes.new(pbytes, 0_u8)
        ARM64::Search::Families.packed_u8(w_pu8, u8_a, 40_u8, 200_u8, backend: SIMD::Backend::Scalar)
        ARM64::Search::Families.packed_i8(w_pi8, i8_a, -50_i8, 60_i8, backend: SIMD::Backend::Scalar)
        ARM64::Search::Families.packed_u16(w_pu16, u16_a, 1000_u16, 40000_u16, backend: SIMD::Backend::Scalar)

        w_pf_dst = Bytes.new(pbytes, 0_u8)
        w_pf_idx = ARM64::Search::Families.packed_first_u8(w_pf_dst, u8_a, 40_u8, 200_u8, backend: SIMD::Backend::Scalar)
        w_pf_none_dst = Bytes.new(pbytes, 0_u8)
        w_pf_none_idx = ARM64::Search::Families.packed_first_u8(w_pf_none_dst, Bytes.new(n, 0_u8), 40_u8, 200_u8, backend: SIMD::Backend::Scalar)

        w_dot_u8 = ARM64::Search::Families.dot_u8(u8_a, u8_b, backend: SIMD::Backend::Scalar)
        w_dot_i8 = ARM64::Search::Families.dot_i8(i8_a, i8_b, backend: SIMD::Backend::Scalar)
        w_dot_mix = ARM64::Search::Families.dot_u8_i8(u8_a, i8_b, backend: SIMD::Backend::Scalar)
        w_dot_rev = ARM64::Search::Families.dot_i8_u8_rev(u8_a, i8_b, backend: SIMD::Backend::Scalar)

        active_backends.each do |backend|
          g_pu8 = Bytes.new(pbytes, 0_u8)
          g_pi8 = Bytes.new(pbytes, 0_u8)
          g_pu16 = Bytes.new(pbytes, 0_u8)
          ARM64::Search::Families.packed_u8(g_pu8, u8_a, 40_u8, 200_u8, backend: backend)
          ARM64::Search::Families.packed_i8(g_pi8, i8_a, -50_i8, 60_i8, backend: backend)
          ARM64::Search::Families.packed_u16(g_pu16, u16_a, 1000_u16, 40000_u16, backend: backend)
          check(g_pu8, w_pu8, "packed_u8 n=#{n} #{backend}")
          check(g_pi8, w_pi8, "packed_i8 n=#{n} #{backend}")
          check(g_pu16, w_pu16, "packed_u16 n=#{n} #{backend}")

          g_pf_dst = Bytes.new(pbytes, 0_u8)
          g_pf_idx = ARM64::Search::Families.packed_first_u8(g_pf_dst, u8_a, 40_u8, 200_u8, backend: backend)
          check(g_pf_idx, w_pf_idx, "packed_first_u8 idx n=#{n} #{backend}")
          check(g_pf_dst, w_pf_dst, "packed_first_u8 bits n=#{n} #{backend}")

          g_pf_none_dst = Bytes.new(pbytes, 0_u8)
          g_pf_none_idx = ARM64::Search::Families.packed_first_u8(g_pf_none_dst, Bytes.new(n, 0_u8), 40_u8, 200_u8, backend: backend)
          check(g_pf_none_idx, w_pf_none_idx, "packed_first_u8 none idx n=#{n} #{backend}")
          check(g_pf_none_dst, w_pf_none_dst, "packed_first_u8 none bits n=#{n} #{backend}")

          check(ARM64::Search::Families.dot_u8(u8_a, u8_b, backend: backend), w_dot_u8, "dot_u8 n=#{n} #{backend}")
          check(ARM64::Search::Families.dot_i8(i8_a, i8_b, backend: backend), w_dot_i8, "dot_i8 n=#{n} #{backend}")
          check(ARM64::Search::Families.dot_u8_i8(u8_a, i8_b, backend: backend), w_dot_mix, "dot_u8_i8 n=#{n} #{backend}")
          check(ARM64::Search::Families.dot_i8_u8_rev(u8_a, i8_b, backend: backend), w_dot_rev, "dot_i8_u8_rev n=#{n} #{backend}")
        end
      end

      # Multi-chunk strip-mining boundaries at maximum magnitudes (255_u8, -128_i8)
      [65_520, 65_536, 65_552, 65_568, 65_569, 131_072].each do |n|
        u8_max = Bytes.new(n, 255_u8)
        i8_min = Slice(Int8).new(n, -128_i8)

        w_dot_u8 = ARM64::Search::Families.dot_u8(u8_max, u8_max, backend: SIMD::Backend::Scalar)
        w_dot_i8 = ARM64::Search::Families.dot_i8(i8_min, i8_min, backend: SIMD::Backend::Scalar)
        w_dot_mix = ARM64::Search::Families.dot_u8_i8(u8_max, i8_min, backend: SIMD::Backend::Scalar)
        w_dot_rev = ARM64::Search::Families.dot_i8_u8_rev(u8_max, i8_min, backend: SIMD::Backend::Scalar)

        active_backends.each do |backend|
          check(ARM64::Search::Families.dot_u8(u8_max, u8_max, backend: backend), w_dot_u8, "dot_u8 strip-mine n=#{n} #{backend}")
          check(ARM64::Search::Families.dot_i8(i8_min, i8_min, backend: backend), w_dot_i8, "dot_i8 strip-mine n=#{n} #{backend}")
          check(ARM64::Search::Families.dot_u8_i8(u8_max, i8_min, backend: backend), w_dot_mix, "dot_u8_i8 strip-mine n=#{n} #{backend}")
          check(ARM64::Search::Families.dot_i8_u8_rev(u8_max, i8_min, backend: backend), w_dot_rev, "dot_i8_u8_rev strip-mine n=#{n} #{backend}")
        end
      end
    end
  end

  ARM64::Search::Check.run_float_families
  ARM64::Search::Check.run_public_neon
  ARM64::Search::Check.run_store_packed_and_dot_widen
  puts "BYTE SEARCH ARM64 NATIVE CONFORMANCE PASS: #{ARM64::Search::Check.checks} checks; neon=#{SIMD::CPU.features.neon?} dotprod=#{SIMD::CPU.dotprod?} i8mm=#{SIMD::CPU.i8mm?}"
{% end %}
