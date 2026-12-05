module FuzzMacroGraphs
  class Runner
    getter checks : Int64 = 0_i64
    getter mismatches : Int64 = 0_i64

    def initialize(@seed : UInt64)
      @rng = Random.new(@seed)
      @backends = [SIMD::Backend::Auto]
      @backends << SIMD::Backend::SSE2 if SIMD::CPU.supported?(SIMD::Backend::SSE2)
      @backends << SIMD::Backend::AVX2 if SIMD::CPU.supported?(SIMD::Backend::AVX2)
      @has_sse41 = SIMD::CPU.sse41?
      @has_avx512 = SIMD::CPU.avx512?
      @has_fma = SIMD::CPU.fma?
    end

    def same_bits?(a : Float32, b : Float32) : Bool
      return true if a.nan? && b.nan?
      a.unsafe_as(UInt32) == b.unsafe_as(UInt32)
    end

    def same_bits?(a : Float64, b : Float64) : Bool
      return true if a.nan? && b.nan?
      a.unsafe_as(UInt64) == b.unsafe_as(UInt64)
    end

    def same_slice?(a : Slice(Float32), b : Slice(Float32)) : Bool
      return false unless a.size == b.size
      a.size.times { |i| return false unless same_bits?(a[i], b[i]) }
      true
    end

    def same_slice?(a : Slice(Float64), b : Slice(Float64)) : Bool
      return false unless a.size == b.size
      a.size.times { |i| return false unless same_bits?(a[i], b[i]) }
      true
    end

    def same_slice?(a : Slice(T), b : Slice(T)) : Bool forall T
      a == b
    end

    def assert_eq(ok : Bool, label : String) : Nil
      @checks += 1
      unless ok
        @mismatches += 1
        STDERR.puts "MISMATCH: #{label}"
        raise "Fuzz mismatch on #{label}"
      end
    end

    def rand_u8(n : Int32, phase : Int32 = 0) : Bytes
      Bytes.new(n) { |i| (i + phase) % 19 == 0 ? 0_u8 : ((i + phase) % 23 == 0 ? 255_u8 : @rng.rand(256).to_u8) }
    end

    def rand_i8(n : Int32) : Slice(Int8)
      Slice(Int8).new(n) { |i| i % 17 == 0 ? -128_i8 : (i % 19 == 0 ? 127_i8 : (@rng.rand(256) - 128).to_i8!) }
    end

    def rand_u16(n : Int32) : Slice(UInt16)
      Slice(UInt16).new(n) { |i| i % 17 == 0 ? 0_u16 : (i % 19 == 0 ? UInt16::MAX : @rng.rand(65536).to_u16) }
    end

    def rand_i16(n : Int32) : Slice(Int16)
      Slice(Int16).new(n) { |i| i % 17 == 0 ? Int16::MIN : (i % 19 == 0 ? Int16::MAX : (@rng.rand(65536) - 32768).to_i16!) }
    end

    def rand_u32(n : Int32) : Slice(UInt32)
      Slice(UInt32).new(n) { |i| i % 17 == 0 ? 0_u32 : (i % 19 == 0 ? UInt32::MAX : @rng.next_u) }
    end

    def rand_i32(n : Int32) : Slice(Int32)
      Slice(Int32).new(n) { |i| i % 17 == 0 ? Int32::MIN : (i % 19 == 0 ? Int32::MAX : @rng.next_u.to_i32!) }
    end

    def rand_f32(n : Int32, positive : Bool = false) : Slice(Float32)
      Slice(Float32).new(n) do |i|
        if positive
          (@rng.rand * 64.0 + 0.125).to_f32
        elsif i % 29 == 0
          -0.0_f32
        elsif i % 31 == 0
          0.0_f32
        elsif i % 37 == 0
          Float32::NAN
        elsif i % 41 == 0
          Float32::INFINITY
        elsif i % 43 == 0
          -Float32::INFINITY
        elsif i % 47 == 0
          1.0e-40_f32
        elsif i % 53 == 0
          1.0e20_f32
        else
          ((@rng.rand - 0.5) * 200.0).to_f32
        end
      end
    end

    def rand_f64(n : Int32, positive : Bool = false) : Slice(Float64)
      Slice(Float64).new(n) do |i|
        if positive
          @rng.rand * 64.0 + 0.125
        elsif i % 29 == 0
          -0.0_f64
        elsif i % 31 == 0
          0.0_f64
        elsif i % 37 == 0
          Float64::NAN
        elsif i % 41 == 0
          Float64::INFINITY
        elsif i % 43 == 0
          -Float64::INFINITY
        elsif i % 47 == 0
          1.0e-315_f64
        elsif i % 53 == 0
          1.0e20_f64
        else
          (@rng.rand - 0.5) * 200.0
        end
      end
    end

    # RT6-03: Finite-only float generators (preserve -0.0, 0.0, and subnormals; omit NaN/±Inf).
    def rand_f32_finite(n : Int32) : Slice(Float32)
      Slice(Float32).new(n) do |i|
        if i % 29 == 0
          -0.0_f32
        elsif i % 31 == 0
          0.0_f32
        elsif i % 47 == 0
          1.0e-40_f32
        else
          ((@rng.rand - 0.5) * 200.0).to_f32
        end
      end
    end

    def rand_f64_finite(n : Int32) : Slice(Float64)
      Slice(Float64).new(n) do |i|
        if i % 29 == 0
          -0.0_f64
        elsif i % 31 == 0
          0.0_f64
        elsif i % 47 == 0
          1.0e-315_f64
        else
          (@rng.rand - 0.5) * 200.0
        end
      end
    end

    # Allocates a destination buffer with leading and trailing sentinel elements to catch OOB writes.
    def with_sentinel(type : T.class, n : Int32, sentinel : T, & : Slice(T) ->) : Nil forall T
      buf = Slice(T).new(n + 2, sentinel)
      yield buf[1, n]
      assert_eq(buf[0] == sentinel, "leading sentinel overwritten (T=#{T}, n=#{n})")
      assert_eq(buf[n + 1] == sentinel, "trailing sentinel overwritten (T=#{T}, n=#{n})")
    end

    def with_sentinel_f32(n : Int32, & : Slice(Float32) ->) : Nil
      sentinel = -12345.5_f32
      buf = Slice(Float32).new(n + 2, sentinel)
      yield buf[1, n]
      assert_eq(same_bits?(buf[0], sentinel), "leading f32 sentinel overwritten (n=#{n})")
      assert_eq(same_bits?(buf[n + 1], sentinel), "trailing f32 sentinel overwritten (n=#{n})")
    end

    def with_sentinel_f64(n : Int32, & : Slice(Float64) ->) : Nil
      sentinel = -12345.5_f64
      buf = Slice(Float64).new(n + 2, sentinel)
      yield buf[1, n]
      assert_eq(same_bits?(buf[0], sentinel), "leading f64 sentinel overwritten (n=#{n})")
      assert_eq(same_bits?(buf[n + 1], sentinel), "trailing f64 sentinel overwritten (n=#{n})")
    end

    def run_all : Nil
      k = Kernels
      sc = SIMD::Backend::Scalar

      ((0..131).to_a + [1025, 4097, 8193]).each do |n|
        # Prepare shared randomized inputs for this length
        u8a = rand_u8(n); u8b = rand_u8(n, 7); u8c = rand_u8(n, 13); u8d = rand_u8(n, 17)
        u8_3 = rand_u8(n * 3); u8_4 = rand_u8(n * 4)
        i8a = rand_i8(n); i8b = rand_i8(n)
        u16a = rand_u16(n); u16b = rand_u16(n)
        i16a = rand_i16(n); i16b = rand_i16(n); i16c = rand_i16(n); i16_2 = rand_i16(n * 2)
        u32a = rand_u32(n); u32b = rand_u32(n)
        i32a = rand_i32(n); i32b = rand_i32(n)
        f32a = rand_f32(n); f32b = rand_f32(n); f32c = rand_f32(n); f32pos = rand_f32(n, positive: true)
        f32_fin_a = rand_f32_finite(n); f32_fin_b = rand_f32_finite(n); f32_fin_c = rand_f32_finite(n)
        f64a = rand_f64(n); f64b = rand_f64(n); f64c = rand_f64(n); f64pos = rand_f64(n, positive: true)
        f64_fin_a = rand_f64_finite(n); f64_fin_b = rand_f64_finite(n); f64_fin_c = rand_f64_finite(n)

        # g01
        ref_u8 = Bytes.new(n)
        k.g01_u8_arith_cse(ref_u8, u8a, u8b, backend: sc)
        @backends.each { |bk| with_sentinel(UInt8, n, 0xA5_u8) { |d| k.g01_u8_arith_cse(d, u8a, u8b, backend: bk); assert_eq(d == ref_u8, "g01 n=#{n} bk=#{bk}") } }
        if @has_sse41
          with_sentinel(UInt8, n, 0xA5_u8) { |d| k.g01_u8_arith_cse_direct_sse41(d, u8a, u8b); assert_eq(d == ref_u8, "g01 n=#{n} sse41") }
        end
        if @has_avx512
          with_sentinel(UInt8, n, 0xA5_u8) { |d| k.g01_u8_arith_cse_direct_avx512(d, u8a, u8b); assert_eq(d == ref_u8, "g01 n=#{n} avx512") }
        end
        @backends.each do |bk|
          with_sentinel(UInt8, n, 0xA5_u8) do |d|
            d.copy_from(u8a)
            k.g01_u8_arith_cse(d, d, u8b, backend: bk)
            assert_eq(d == ref_u8, "g01 aliased n=#{n} bk=#{bk}")
          end
        end

        # g02
        k.g02_u8_sat_avg(ref_u8, u8a, u8b, u8c, backend: sc)
        @backends.each { |bk| with_sentinel(UInt8, n, 0xA5_u8) { |d| k.g02_u8_sat_avg(d, u8a, u8b, u8c, backend: bk); assert_eq(d == ref_u8, "g02 n=#{n} bk=#{bk}") } }
        if @has_sse41
          with_sentinel(UInt8, n, 0xA5_u8) { |d| k.g02_u8_sat_avg_direct_sse41(d, u8a, u8b, u8c); assert_eq(d == ref_u8, "g02 n=#{n} sse41") }
        end
        if @has_avx512
          with_sentinel(UInt8, n, 0xA5_u8) { |d| k.g02_u8_sat_avg_direct_avx512(d, u8a, u8b, u8c); assert_eq(d == ref_u8, "g02 n=#{n} avx512") }
        end

        # g03
        r_cnt = k.g03_u8_pred_choose(ref_u8, u8a, u8b, 40_u8, 180_u8, backend: sc)
        @backends.each { |bk| with_sentinel(UInt8, n, 0xA5_u8) { |d| assert_eq(k.g03_u8_pred_choose(d, u8a, u8b, 40_u8, 180_u8, backend: bk) == r_cnt && d == ref_u8, "g03 n=#{n} bk=#{bk}") } }
        if @has_sse41
          with_sentinel(UInt8, n, 0xA5_u8) { |d| assert_eq(k.g03_u8_pred_choose_direct_sse41(d, u8a, u8b, 40_u8, 180_u8) == r_cnt && d == ref_u8, "g03 n=#{n} sse41") }
        end
        if @has_avx512
          with_sentinel(UInt8, n, 0xA5_u8) { |d| assert_eq(k.g03_u8_pred_choose_direct_avx512(d, u8a, u8b, 40_u8, 180_u8) == r_cnt && d == ref_u8, "g03 n=#{n} avx512") }
        end

        # g04, g05
        r04 = k.g04_u8_first(u8a, 50_u8, 60_u8, backend: sc)
        r05 = k.g05_u8_any(u8a, u8b, backend: sc)
        @backends.each do |bk|
          assert_eq(k.g04_u8_first(u8a, 50_u8, 60_u8, backend: bk) == r04, "g04 n=#{n} bk=#{bk}")
          assert_eq(k.g05_u8_any(u8a, u8b, backend: bk) == r05, "g05 n=#{n} bk=#{bk}")
        end
        if @has_sse41
          assert_eq(k.g04_u8_first_direct_sse41(u8a, 50_u8, 60_u8) == r04, "g04 n=#{n} sse41")
          assert_eq(k.g05_u8_any_direct_sse41(u8a, u8b) == r05, "g05 n=#{n} sse41")
        end
        if @has_avx512
          assert_eq(k.g04_u8_first_direct_avx512(u8a, 50_u8, 60_u8) == r04, "g04 n=#{n} avx512")
          assert_eq(k.g05_u8_any_direct_avx512(u8a, u8b) == r05, "g05 n=#{n} avx512")
        end

        # g06
        k.g06_u8_lookup_pop(ref_u8, u8a, u8b, backend: sc)
        @backends.each { |bk| with_sentinel(UInt8, n, 0xA5_u8) { |d| k.g06_u8_lookup_pop(d, u8a, u8b, backend: bk); assert_eq(d == ref_u8, "g06 n=#{n} bk=#{bk}") } }
        if @has_sse41
          with_sentinel(UInt8, n, 0xA5_u8) { |d| k.g06_u8_lookup_pop_direct_sse41(d, u8a, u8b); assert_eq(d == ref_u8, "g06 n=#{n} sse41") }
        end
        if @has_avx512
          with_sentinel(UInt8, n, 0xA5_u8) { |d| k.g06_u8_lookup_pop_direct_avx512(d, u8a, u8b); assert_eq(d == ref_u8, "g06 n=#{n} avx512") }
        end

        # g07, g08, g09, g10, g11
        r07 = k.g07_u8_dot(u8a, u8b, backend: sc)
        r08 = k.g08_u8_linear_fold(u8a, u8b, u8c, backend: sc)
        r09 = k.g09_u8_linear_nofold(u8a, u8b, u8c, backend: sc)
        r10 = k.g10_i8_dot(i8a, i8b, backend: sc)
        r11 = k.g11_u8_i8_dot(u8a, i8b, backend: sc)
        @backends.each do |bk|
          assert_eq(k.g07_u8_dot(u8a, u8b, backend: bk) == r07, "g07 n=#{n} bk=#{bk}")
          assert_eq(k.g08_u8_linear_fold(u8a, u8b, u8c, backend: bk) == r08, "g08 n=#{n} bk=#{bk}")
          assert_eq(k.g09_u8_linear_nofold(u8a, u8b, u8c, backend: bk) == r09, "g09 n=#{n} bk=#{bk}")
          assert_eq(k.g10_i8_dot(i8a, i8b, backend: bk) == r10, "g10 n=#{n} bk=#{bk}")
          assert_eq(k.g11_u8_i8_dot(u8a, i8b, backend: bk) == r11, "g11 n=#{n} bk=#{bk}")
        end
        if @has_sse41
          assert_eq(k.g07_u8_dot_direct_sse41(u8a, u8b) == r07, "g07 n=#{n} sse41")
          assert_eq(k.g08_u8_linear_fold_direct_sse41(u8a, u8b, u8c) == r08, "g08 n=#{n} sse41")
          assert_eq(k.g09_u8_linear_nofold_direct_sse41(u8a, u8b, u8c) == r09, "g09 n=#{n} sse41")
          assert_eq(k.g10_i8_dot_direct_sse41(i8a, i8b) == r10, "g10 n=#{n} sse41")
          assert_eq(k.g11_u8_i8_dot_direct_sse41(u8a, i8b) == r11, "g11 n=#{n} sse41")
        end
        if @has_avx512
          assert_eq(k.g07_u8_dot_direct_avx512(u8a, u8b) == r07, "g07 n=#{n} avx512")
          assert_eq(k.g08_u8_linear_fold_direct_avx512(u8a, u8b, u8c) == r08, "g08 n=#{n} avx512")
          assert_eq(k.g09_u8_linear_nofold_direct_avx512(u8a, u8b, u8c) == r09, "g09 n=#{n} avx512")
          assert_eq(k.g10_i8_dot_direct_avx512(i8a, i8b) == r10, "g10 n=#{n} avx512")
          assert_eq(k.g11_u8_i8_dot_direct_avx512(u8a, i8b) == r11, "g11 n=#{n} avx512")
        end

        # g12, g13
        ref_i8 = Slice(Int8).new(n)
        r12 = k.g12_i8_sat_min(ref_i8, i8a, i8b, backend: sc)
        r13 = k.g13_i8_pop_sum(i8a, i8b, backend: sc)
        @backends.each do |bk|
          with_sentinel(Int8, n, -99_i8) { |d| assert_eq(k.g12_i8_sat_min(d, i8a, i8b, backend: bk) == r12 && d == ref_i8, "g12 n=#{n} bk=#{bk}") }
          assert_eq(k.g13_i8_pop_sum(i8a, i8b, backend: bk) == r13, "g13 n=#{n} bk=#{bk}")
        end
        if @has_sse41
          with_sentinel(Int8, n, -99_i8) { |d| assert_eq(k.g12_i8_sat_min_direct_sse41(d, i8a, i8b) == r12 && d == ref_i8, "g12 n=#{n} sse41") }
          assert_eq(k.g13_i8_pop_sum_direct_sse41(i8a, i8b) == r13, "g13 n=#{n} sse41")
        end
        if @has_avx512
          with_sentinel(Int8, n, -99_i8) { |d| assert_eq(k.g12_i8_sat_min_direct_avx512(d, i8a, i8b) == r12 && d == ref_i8, "g12 n=#{n} avx512") }
          assert_eq(k.g13_i8_pop_sum_direct_avx512(i8a, i8b) == r13, "g13 n=#{n} avx512")
        end

        # g14, g15
        ref_u16 = Slice(UInt16).new(n)
        k.g14_u16_mul_shift(ref_u16, u16a, u16b, backend: sc)
        r15 = k.g15_u16_dot_cse(u16a, u16b, backend: sc)
        @backends.each do |bk|
          with_sentinel(UInt16, n, 0xBEEF_u16) { |d| k.g14_u16_mul_shift(d, u16a, u16b, backend: bk); assert_eq(d == ref_u16, "g14 n=#{n} bk=#{bk}") }
          assert_eq(k.g15_u16_dot_cse(u16a, u16b, backend: bk) == r15, "g15 n=#{n} bk=#{bk}")
        end
        if @has_sse41
          with_sentinel(UInt16, n, 0xBEEF_u16) { |d| k.g14_u16_mul_shift_direct_sse41(d, u16a, u16b); assert_eq(d == ref_u16, "g14 n=#{n} sse41") }
          assert_eq(k.g15_u16_dot_cse_direct_sse41(u16a, u16b) == r15, "g15 n=#{n} sse41")
        end
        if @has_avx512
          with_sentinel(UInt16, n, 0xBEEF_u16) { |d| k.g14_u16_mul_shift_direct_avx512(d, u16a, u16b); assert_eq(d == ref_u16, "g14 n=#{n} avx512") }
          assert_eq(k.g15_u16_dot_cse_direct_avx512(u16a, u16b) == r15, "g15 n=#{n} avx512")
        end

        # g16, g17, g18
        ref_i16 = Slice(Int16).new(n)
        r16 = k.g16_i16_sat_clamp(ref_i16, i16a, i16b, i16c, backend: sc)
        ref_i16_2 = Slice(Int16).new(n)
        r17 = k.g17_i16_mulhigh_pop(ref_i16_2, i16a, i16b, backend: sc)
        r18 = k.g18_i16_linear_fold(i16a, i16b, backend: sc)
        @backends.each do |bk|
          with_sentinel(Int16, n, -12345_i16) { |d| assert_eq(k.g16_i16_sat_clamp(d, i16a, i16b, i16c, backend: bk) == r16 && d == ref_i16, "g16 n=#{n} bk=#{bk}") }
          with_sentinel(Int16, n, -12345_i16) { |d| assert_eq(k.g17_i16_mulhigh_pop(d, i16a, i16b, backend: bk) == r17 && d == ref_i16_2, "g17 n=#{n} bk=#{bk}") }
          assert_eq(k.g18_i16_linear_fold(i16a, i16b, backend: bk) == r18, "g18 n=#{n} bk=#{bk}")
        end
        if @has_sse41
          with_sentinel(Int16, n, -12345_i16) { |d| assert_eq(k.g16_i16_sat_clamp_direct_sse41(d, i16a, i16b, i16c) == r16 && d == ref_i16, "g16 n=#{n} sse41") }
          with_sentinel(Int16, n, -12345_i16) { |d| assert_eq(k.g17_i16_mulhigh_pop_direct_sse41(d, i16a, i16b) == r17 && d == ref_i16_2, "g17 n=#{n} sse41") }
          assert_eq(k.g18_i16_linear_fold_direct_sse41(i16a, i16b) == r18, "g18 n=#{n} sse41")
        end
        if @has_avx512
          with_sentinel(Int16, n, -12345_i16) { |d| assert_eq(k.g16_i16_sat_clamp_direct_avx512(d, i16a, i16b, i16c) == r16 && d == ref_i16, "g16 n=#{n} avx512") }
          with_sentinel(Int16, n, -12345_i16) { |d| assert_eq(k.g17_i16_mulhigh_pop_direct_avx512(d, i16a, i16b) == r17 && d == ref_i16_2, "g17 n=#{n} avx512") }
          assert_eq(k.g18_i16_linear_fold_direct_avx512(i16a, i16b) == r18, "g18 n=#{n} avx512")
        end

        # g19, g20, g21
        ref_u32 = Slice(UInt32).new(n)
        k.g19_u32_arith_cse(ref_u32, u32a, u32b, backend: sc)
        r20 = k.g20_u32_dot(u32a, u32b, backend: sc)
        r21 = k.g21_u32_shift_pop(u32a, u32b, backend: sc)
        @backends.each do |bk|
          with_sentinel(UInt32, n, 0xDEADBEEF_u32) { |d| k.g19_u32_arith_cse(d, u32a, u32b, backend: bk); assert_eq(d == ref_u32, "g19 n=#{n} bk=#{bk}") }
          assert_eq(k.g20_u32_dot(u32a, u32b, backend: bk) == r20, "g20 n=#{n} bk=#{bk}")
          assert_eq(k.g21_u32_shift_pop(u32a, u32b, backend: bk) == r21, "g21 n=#{n} bk=#{bk}")
        end
        if @has_sse41
          with_sentinel(UInt32, n, 0xDEADBEEF_u32) { |d| k.g19_u32_arith_cse_direct_sse41(d, u32a, u32b); assert_eq(d == ref_u32, "g19 n=#{n} sse41") }
          assert_eq(k.g20_u32_dot_direct_sse41(u32a, u32b) == r20, "g20 n=#{n} sse41")
          assert_eq(k.g21_u32_shift_pop_direct_sse41(u32a, u32b) == r21, "g21 n=#{n} sse41")
        end
        if @has_avx512
          with_sentinel(UInt32, n, 0xDEADBEEF_u32) { |d| k.g19_u32_arith_cse_direct_avx512(d, u32a, u32b); assert_eq(d == ref_u32, "g19 n=#{n} avx512") }
          assert_eq(k.g20_u32_dot_direct_avx512(u32a, u32b) == r20, "g20 n=#{n} avx512")
          assert_eq(k.g21_u32_shift_pop_direct_avx512(u32a, u32b) == r21, "g21 n=#{n} avx512")
        end

        # g22, g23, g24, g25
        ref_i32 = Slice(Int32).new(n)
        r22 = k.g22_i32_clamp_pred(ref_i32, i32a, i32b, -500_000_000, 500_000_000, backend: sc)
        r23 = k.g23_i32_dot_linear(i32a, i32b, backend: sc)
        ref_i32_hp = Slice(Int32).new(n)
        r24 = k.g24_i32_high_pressure(ref_i32_hp, i32a, i32b, backend: sc)
        ref_u8_hp = Bytes.new(n)
        r25 = k.g25_u8_high_pressure(ref_u8_hp, u8a, u8b, backend: sc)
        @backends.each do |bk|
          with_sentinel(Int32, n, -987654321) { |d| assert_eq(k.g22_i32_clamp_pred(d, i32a, i32b, -500_000_000, 500_000_000, backend: bk) == r22 && d == ref_i32, "g22 n=#{n} bk=#{bk}") }
          assert_eq(k.g23_i32_dot_linear(i32a, i32b, backend: bk) == r23, "g23 n=#{n} bk=#{bk}")
          with_sentinel(Int32, n, -987654321) { |d| assert_eq(k.g24_i32_high_pressure(d, i32a, i32b, backend: bk) == r24 && d == ref_i32_hp, "g24 n=#{n} bk=#{bk}") }
          with_sentinel(UInt8, n, 0xA5_u8) { |d| assert_eq(k.g25_u8_high_pressure(d, u8a, u8b, backend: bk) == r25 && d == ref_u8_hp, "g25 n=#{n} bk=#{bk}") }
        end
        if @has_sse41
          with_sentinel(Int32, n, -987654321) { |d| assert_eq(k.g22_i32_clamp_pred_direct_sse41(d, i32a, i32b, -500_000_000, 500_000_000) == r22 && d == ref_i32, "g22 n=#{n} sse41") }
          assert_eq(k.g23_i32_dot_linear_direct_sse41(i32a, i32b) == r23, "g23 n=#{n} sse41")
          with_sentinel(Int32, n, -987654321) { |d| assert_eq(k.g24_i32_high_pressure_direct_sse41(d, i32a, i32b) == r24 && d == ref_i32_hp, "g24 n=#{n} sse41") }
          with_sentinel(UInt8, n, 0xA5_u8) { |d| assert_eq(k.g25_u8_high_pressure_direct_sse41(d, u8a, u8b) == r25 && d == ref_u8_hp, "g25 n=#{n} sse41") }
        end
        if @has_avx512
          with_sentinel(Int32, n, -987654321) { |d| assert_eq(k.g22_i32_clamp_pred_direct_avx512(d, i32a, i32b, -500_000_000, 500_000_000) == r22 && d == ref_i32, "g22 n=#{n} avx512") }
          assert_eq(k.g23_i32_dot_linear_direct_avx512(i32a, i32b) == r23, "g23 n=#{n} avx512")
          with_sentinel(Int32, n, -987654321) { |d| assert_eq(k.g24_i32_high_pressure_direct_avx512(d, i32a, i32b) == r24 && d == ref_i32_hp, "g24 n=#{n} avx512") }
          with_sentinel(UInt8, n, 0xA5_u8) { |d| assert_eq(k.g25_u8_high_pressure_direct_avx512(d, u8a, u8b) == r25 && d == ref_u8_hp, "g25 n=#{n} avx512") }
        end

        # g26, g27, g28 (R61 mixed widths)
        k.g26_mix_u16_sat(ref_u8, u8a, i8a, backend: sc)
        k.g27_mix_i32_trunc(ref_i16, i16a, u8a, i8a, u16a, backend: sc)
        k.g28_mix_i32_sat_i8(ref_i8, i16a, i8a, backend: sc)
        @backends.each do |bk|
          with_sentinel(UInt8, n, 0xA5_u8) { |d| k.g26_mix_u16_sat(d, u8a, i8a, backend: bk); assert_eq(d == ref_u8, "g26 n=#{n} bk=#{bk}") }
          with_sentinel(Int16, n, -12345_i16) { |d| k.g27_mix_i32_trunc(d, i16a, u8a, i8a, u16a, backend: bk); assert_eq(d == ref_i16, "g27 n=#{n} bk=#{bk}") }
          with_sentinel(Int8, n, -99_i8) { |d| k.g28_mix_i32_sat_i8(d, i16a, i8a, backend: bk); assert_eq(d == ref_i8, "g28 n=#{n} bk=#{bk}") }
        end
        if @has_sse41
          with_sentinel(UInt8, n, 0xA5_u8) { |d| k.g26_mix_u16_sat_direct_sse41(d, u8a, i8a); assert_eq(d == ref_u8, "g26 n=#{n} sse41") }
          with_sentinel(Int16, n, -12345_i16) { |d| k.g27_mix_i32_trunc_direct_sse41(d, i16a, u8a, i8a, u16a); assert_eq(d == ref_i16, "g27 n=#{n} sse41") }
          with_sentinel(Int8, n, -99_i8) { |d| k.g28_mix_i32_sat_i8_direct_sse41(d, i16a, i8a); assert_eq(d == ref_i8, "g28 n=#{n} sse41") }
        end
        if @has_avx512
          with_sentinel(UInt8, n, 0xA5_u8) { |d| k.g26_mix_u16_sat_direct_avx512(d, u8a, i8a); assert_eq(d == ref_u8, "g26 n=#{n} avx512") }
          with_sentinel(Int16, n, -12345_i16) { |d| k.g27_mix_i32_trunc_direct_avx512(d, i16a, u8a, i8a, u16a); assert_eq(d == ref_i16, "g27 n=#{n} avx512") }
          with_sentinel(Int8, n, -99_i8) { |d| k.g28_mix_i32_sat_i8_direct_avx512(d, i16a, i8a); assert_eq(d == ref_i8, "g28 n=#{n} avx512") }
        end

        # g29, g30, g31 (R65 multi-output)
        r29_0 = Slice(UInt16).new(n); r29_1 = Slice(UInt16).new(n)
        k.g29_multi_out_2(r29_0, r29_1, u16a, u16b, backend: sc)
        r30_0 = Slice(UInt16).new(n); r30_1 = Bytes.new(n); r30_2 = Bytes.new(n)
        k.g30_multi_out_3_mix(r30_0, r30_1, r30_2, u8a, u8b, backend: sc)
        r31_0 = Slice(Int32).new(n); r31_1 = Slice(Int32).new(n); r31_2 = Slice(Int32).new(n); r31_3 = Slice(Int32).new(n)
        r31_s = k.g31_multi_out_4_sum(r31_0, r31_1, r31_2, r31_3, i32a, i32b, backend: sc)
        @backends.each do |bk|
          with_sentinel(UInt16, n, 0xBEEF_u16) do |d0|
            with_sentinel(UInt16, n, 0xBEEF_u16) do |d1|
              k.g29_multi_out_2(d0, d1, u16a, u16b, backend: bk)
              assert_eq(d0 == r29_0 && d1 == r29_1, "g29 n=#{n} bk=#{bk}")
            end
          end
          with_sentinel(UInt16, n, 0xBEEF_u16) do |d0|
            with_sentinel(UInt8, n, 0xA5_u8) do |d1|
              with_sentinel(UInt8, n, 0xA5_u8) do |d2|
                k.g30_multi_out_3_mix(d0, d1, d2, u8a, u8b, backend: bk)
                assert_eq(d0 == r30_0 && d1 == r30_1 && d2 == r30_2, "g30 n=#{n} bk=#{bk}")
              end
            end
          end
          with_sentinel(Int32, n, -987654321) { |d0| with_sentinel(Int32, n, -987654321) { |d1| with_sentinel(Int32, n, -987654321) { |d2| with_sentinel(Int32, n, -987654321) { |d3|
            assert_eq(k.g31_multi_out_4_sum(d0, d1, d2, d3, i32a, i32b, backend: bk) == r31_s && d0 == r31_0 && d1 == r31_1 && d2 == r31_2 && d3 == r31_3, "g31 n=#{n} bk=#{bk}")
          } } } }
        end
        if @has_sse41
          with_sentinel(UInt16, n, 0xBEEF_u16) { |d0| with_sentinel(UInt16, n, 0xBEEF_u16) { |d1| k.g29_multi_out_2_direct_sse41(d0, d1, u16a, u16b); assert_eq(d0 == r29_0 && d1 == r29_1, "g29 n=#{n} sse41") } }
          with_sentinel(UInt16, n, 0xBEEF_u16) { |m0| with_sentinel(UInt8, n, 0xA5_u8) { |m1| with_sentinel(UInt8, n, 0xA5_u8) { |m2| k.g30_multi_out_3_mix_direct_sse41(m0, m1, m2, u8a, u8b); assert_eq(m0 == r30_0 && m1 == r30_1 && m2 == r30_2, "g30 n=#{n} sse41") } } }
          with_sentinel(Int32, n, -987654321) { |q0| with_sentinel(Int32, n, -987654321) { |q1| with_sentinel(Int32, n, -987654321) { |q2| with_sentinel(Int32, n, -987654321) { |q3| assert_eq(k.g31_multi_out_4_sum_direct_sse41(q0, q1, q2, q3, i32a, i32b) == r31_s && q0 == r31_0 && q1 == r31_1 && q2 == r31_2 && q3 == r31_3, "g31 n=#{n} sse41") } } } }
        end
        if @has_avx512
          with_sentinel(UInt16, n, 0xBEEF_u16) { |d0| with_sentinel(UInt16, n, 0xBEEF_u16) { |d1| k.g29_multi_out_2_direct_avx512(d0, d1, u16a, u16b); assert_eq(d0 == r29_0 && d1 == r29_1, "g29 n=#{n} avx512") } }
          with_sentinel(UInt16, n, 0xBEEF_u16) { |m0| with_sentinel(UInt8, n, 0xA5_u8) { |m1| with_sentinel(UInt8, n, 0xA5_u8) { |m2| k.g30_multi_out_3_mix_direct_avx512(m0, m1, m2, u8a, u8b); assert_eq(m0 == r30_0 && m1 == r30_1 && m2 == r30_2, "g30 n=#{n} avx512") } } }
          with_sentinel(Int32, n, -987654321) { |q0| with_sentinel(Int32, n, -987654321) { |q1| with_sentinel(Int32, n, -987654321) { |q2| with_sentinel(Int32, n, -987654321) { |q3| assert_eq(k.g31_multi_out_4_sum_direct_avx512(q0, q1, q2, q3, i32a, i32b) == r31_s && q0 == r31_0 && q1 == r31_1 && q2 == r31_2 && q3 == r31_3, "g31 n=#{n} avx512") } } } }
        end

        # g32, g33, g34, g35, g36 (R66 load_lane & R68 store_lanes)
        r32_0 = Slice(Int16).new(n); r32_1 = Slice(Int16).new(n); r32_2 = Slice(Int16).new(n)
        k.g32_load_lane_2_i16(r32_0, r32_1, r32_2, i16_2, backend: sc)
        r33_0 = Bytes.new(n); r33_1 = Bytes.new(n); r33_2 = Bytes.new(n)
        k.g33_load_lane_3_u8(r33_0, r33_1, r33_2, u8_3, backend: sc)
        r34 = Bytes.new(n * 4)
        k.g34_store_lanes_swap(r34, u8_4, backend: sc)
        r35 = Bytes.new(n * 3)
        k.g35_store_lanes_3_u8(r35, u8a, u8b, u8c, u8d, backend: sc)
        r36 = Slice(Int16).new(n * 2)
        k.g36_store_lanes_2_i16(r36, i16a, i16b, backend: sc)
        @backends.each do |bk|
          with_sentinel(Int16, n, -12345_i16) { |d0| with_sentinel(Int16, n, -12345_i16) { |d1| with_sentinel(Int16, n, -12345_i16) { |d2|
            k.g32_load_lane_2_i16(d0, d1, d2, i16_2, backend: bk)
            assert_eq(d0 == r32_0 && d1 == r32_1 && d2 == r32_2, "g32 n=#{n} bk=#{bk}")
          } } }
          with_sentinel(UInt8, n, 0xA5_u8) { |b0| with_sentinel(UInt8, n, 0xA5_u8) { |b1| with_sentinel(UInt8, n, 0xA5_u8) { |b2|
            k.g33_load_lane_3_u8(b0, b1, b2, u8_3, backend: bk)
            assert_eq(b0 == r33_0 && b1 == r33_1 && b2 == r33_2, "g33 n=#{n} bk=#{bk}")
          } } }
          with_sentinel(UInt8, n * 4, 0xA5_u8) { |d| k.g34_store_lanes_swap(d, u8_4, backend: bk); assert_eq(d == r34, "g34 n=#{n} bk=#{bk}") }
          with_sentinel(UInt8, n * 3, 0xA5_u8) { |d| k.g35_store_lanes_3_u8(d, u8a, u8b, u8c, u8d, backend: bk); assert_eq(d == r35, "g35 n=#{n} bk=#{bk}") }
          with_sentinel(Int16, n * 2, -12345_i16) { |d| k.g36_store_lanes_2_i16(d, i16a, i16b, backend: bk); assert_eq(d == r36, "g36 n=#{n} bk=#{bk}") }
        end
        if @has_sse41
          with_sentinel(Int16, n, -12345_i16) { |d0| with_sentinel(Int16, n, -12345_i16) { |d1| with_sentinel(Int16, n, -12345_i16) { |d2| k.g32_load_lane_2_i16_direct_sse41(d0, d1, d2, i16_2); assert_eq(d0 == r32_0 && d1 == r32_1 && d2 == r32_2, "g32 n=#{n} sse41") } } }
          with_sentinel(UInt8, n, 0xA5_u8) { |b0| with_sentinel(UInt8, n, 0xA5_u8) { |b1| with_sentinel(UInt8, n, 0xA5_u8) { |b2| k.g33_load_lane_3_u8_direct_sse41(b0, b1, b2, u8_3); assert_eq(b0 == r33_0 && b1 == r33_1 && b2 == r33_2, "g33 n=#{n} sse41") } } }
          with_sentinel(UInt8, n * 4, 0xA5_u8) { |d| k.g34_store_lanes_swap_direct_sse41(d, u8_4); assert_eq(d == r34, "g34 n=#{n} sse41") }
          with_sentinel(UInt8, n * 3, 0xA5_u8) { |d| k.g35_store_lanes_3_u8_direct_sse41(d, u8a, u8b, u8c, u8d); assert_eq(d == r35, "g35 n=#{n} sse41") }
          with_sentinel(Int16, n * 2, -12345_i16) { |d| k.g36_store_lanes_2_i16_direct_sse41(d, i16a, i16b); assert_eq(d == r36, "g36 n=#{n} sse41") }
        end
        if @has_avx512
          with_sentinel(Int16, n, -12345_i16) { |d0| with_sentinel(Int16, n, -12345_i16) { |d1| with_sentinel(Int16, n, -12345_i16) { |d2| k.g32_load_lane_2_i16_direct_avx512(d0, d1, d2, i16_2); assert_eq(d0 == r32_0 && d1 == r32_1 && d2 == r32_2, "g32 n=#{n} avx512") } } }
          with_sentinel(UInt8, n, 0xA5_u8) { |b0| with_sentinel(UInt8, n, 0xA5_u8) { |b1| with_sentinel(UInt8, n, 0xA5_u8) { |b2| k.g33_load_lane_3_u8_direct_avx512(b0, b1, b2, u8_3); assert_eq(b0 == r33_0 && b1 == r33_1 && b2 == r33_2, "g33 n=#{n} avx512") } } }
          with_sentinel(UInt8, n * 4, 0xA5_u8) { |d| k.g34_store_lanes_swap_direct_avx512(d, u8_4); assert_eq(d == r34, "g34 n=#{n} avx512") }
          with_sentinel(UInt8, n * 3, 0xA5_u8) { |d| k.g35_store_lanes_3_u8_direct_avx512(d, u8a, u8b, u8c, u8d); assert_eq(d == r35, "g35 n=#{n} avx512") }
          with_sentinel(Int16, n * 2, -12345_i16) { |d| k.g36_store_lanes_2_i16_direct_avx512(d, i16a, i16b); assert_eq(d == r36, "g36 n=#{n} avx512") }
        end

        # --- Float graphs (g37..g50) ---
        ref_f32 = Slice(Float32).new(n)
        ref_f64 = Slice(Float64).new(n)

        # g37
        k.g37_f32_arith_cse(ref_f32, f32a, f32b, backend: sc)
        @backends.each { |bk| with_sentinel_f32(n) { |d| k.g37_f32_arith_cse(d, f32a, f32b, backend: bk); assert_eq(same_slice?(d, ref_f32), "g37 n=#{n} bk=#{bk}") } }
        if @has_sse41
          with_sentinel_f32(n) { |d| k.g37_f32_arith_cse_direct_sse41(d, f32a, f32b); assert_eq(same_slice?(d, ref_f32), "g37 n=#{n} sse41") }
        end
        if @has_avx512
          with_sentinel_f32(n) { |d| k.g37_f32_arith_cse_direct_avx512(d, f32a, f32b); assert_eq(same_slice?(d, ref_f32), "g37 n=#{n} avx512") }
        end
        @backends.each do |bk|
          with_sentinel_f32(n) do |d|
            d.copy_from(f32a)
            k.g37_f32_arith_cse(d, d, f32b, backend: bk)
            assert_eq(same_slice?(d, ref_f32), "g37 aliased n=#{n} bk=#{bk}")
          end
        end

        # g38
        k.g38_f32_div_sqrt(ref_f32, f32a, f32pos, backend: sc)
        @backends.each { |bk| with_sentinel_f32(n) { |d| k.g38_f32_div_sqrt(d, f32a, f32pos, backend: bk); assert_eq(same_slice?(d, ref_f32), "g38 n=#{n} bk=#{bk}") } }
        if @has_sse41
          with_sentinel_f32(n) { |d| k.g38_f32_div_sqrt_direct_sse41(d, f32a, f32pos); assert_eq(same_slice?(d, ref_f32), "g38 n=#{n} sse41") }
        end
        if @has_avx512
          with_sentinel_f32(n) { |d| k.g38_f32_div_sqrt_direct_avx512(d, f32a, f32pos); assert_eq(same_slice?(d, ref_f32), "g38 n=#{n} avx512") }
        end

        # g39, g40
        k.g39_f32_cmp_choose(ref_f32, f32a, f32b, backend: sc)
        r40 = k.g40_f32_cmp_count(f32a, f32b, backend: sc)
        @backends.each do |bk|
          with_sentinel_f32(n) { |d| k.g39_f32_cmp_choose(d, f32a, f32b, backend: bk); assert_eq(same_slice?(d, ref_f32), "g39 n=#{n} bk=#{bk}") }
          assert_eq(k.g40_f32_cmp_count(f32a, f32b, backend: bk) == r40, "g40 n=#{n} bk=#{bk}")
        end
        if @has_sse41
          with_sentinel_f32(n) { |d| k.g39_f32_cmp_choose_direct_sse41(d, f32a, f32b); assert_eq(same_slice?(d, ref_f32), "g39 n=#{n} sse41") }
          assert_eq(k.g40_f32_cmp_count_direct_sse41(f32a, f32b) == r40, "g40 n=#{n} sse41")
        end
        if @has_avx512
          with_sentinel_f32(n) { |d| k.g39_f32_cmp_choose_direct_avx512(d, f32a, f32b); assert_eq(same_slice?(d, ref_f32), "g39 n=#{n} avx512") }
          assert_eq(k.g40_f32_cmp_count_direct_avx512(f32a, f32b) == r40, "g40 n=#{n} avx512")
        end

        # g41, g42 (FMA; RT6-03: finite-only buffers for sum_float + explicit NaN propagation check)
        k.g41_f32_fma_chain(ref_f32, f32a, f32b, 1.375_f32, backend: sc)
        r42 = k.g42_f32_fma_sum(f32_fin_a, f32_fin_b, f32_fin_c, backend: sc)
        assert_eq(!r42.nan?, "g42 finite ref not NaN n=#{n}")
        @backends.each do |bk|
          with_sentinel_f32(n) { |d| k.g41_f32_fma_chain(d, f32a, f32b, 1.375_f32, backend: bk); assert_eq(same_slice?(d, ref_f32), "g41 n=#{n} bk=#{bk}") }
          assert_eq(same_bits?(k.g42_f32_fma_sum(f32_fin_a, f32_fin_b, f32_fin_c, backend: bk), r42), "g42 n=#{n} bk=#{bk}")
        end
        if @has_avx512 && @has_fma
          with_sentinel_f32(n) { |d| k.g41_f32_fma_chain_direct_avx512(d, f32a, f32b, 1.375_f32); assert_eq(same_slice?(d, ref_f32), "g41 n=#{n} avx512") }
          assert_eq(same_bits?(k.g42_f32_fma_sum_direct_avx512(f32_fin_a, f32_fin_b, f32_fin_c), r42), "g42 n=#{n} avx512")
        end
        if n == 40 || n == 65
          r42_nan = k.g42_f32_fma_sum(f32a, f32b, f32c, backend: sc)
          assert_eq(r42_nan.nan?, "g42 nan-prop ref NaN n=#{n}")
          @backends.each do |bk|
            assert_eq(same_bits?(k.g42_f32_fma_sum(f32a, f32b, f32c, backend: bk), r42_nan), "g42 nan-prop n=#{n} bk=#{bk}")
          end
          if @has_avx512 && @has_fma
            assert_eq(same_bits?(k.g42_f32_fma_sum_direct_avx512(f32a, f32b, f32c), r42_nan), "g42 nan-prop n=#{n} avx512")
          end
        end

        # g43 (float rounding)
        k.g43_f32_round_all(ref_f32, f32a, f32b, backend: sc)
        @backends.each { |bk| with_sentinel_f32(n) { |d| k.g43_f32_round_all(d, f32a, f32b, backend: bk); assert_eq(same_slice?(d, ref_f32), "g43 n=#{n} bk=#{bk}") } }
        if @has_sse41
          with_sentinel_f32(n) { |d| k.g43_f32_round_all_direct_sse41(d, f32a, f32b); assert_eq(same_slice?(d, ref_f32), "g43 n=#{n} sse41") }
        end
        if @has_avx512
          with_sentinel_f32(n) { |d| k.g43_f32_round_all_direct_avx512(d, f32a, f32b); assert_eq(same_slice?(d, ref_f32), "g43 n=#{n} avx512") }
        end

        # g44, g45 (R48 conversions)
        k.g44_f32_conv_pixel(ref_u8, u8a, i16a, 0.75_f32, backend: sc)
        k.g45_f32_conv_round_i32(ref_i32, f32a, f32b, backend: sc)
        @backends.each do |bk|
          with_sentinel(UInt8, n, 0xA5_u8) { |d| k.g44_f32_conv_pixel(d, u8a, i16a, 0.75_f32, backend: bk); assert_eq(d == ref_u8, "g44 n=#{n} bk=#{bk}") }
          with_sentinel(Int32, n, -987654321) { |d| k.g45_f32_conv_round_i32(d, f32a, f32b, backend: bk); assert_eq(d == ref_i32, "g45 n=#{n} bk=#{bk}") }
        end
        if @has_sse41
          with_sentinel(UInt8, n, 0xA5_u8) { |d| k.g44_f32_conv_pixel_direct_sse41(d, u8a, i16a, 0.75_f32); assert_eq(d == ref_u8, "g44 n=#{n} sse41") }
          with_sentinel(Int32, n, -987654321) { |d| k.g45_f32_conv_round_i32_direct_sse41(d, f32a, f32b); assert_eq(d == ref_i32, "g45 n=#{n} sse41") }
        end
        if @has_avx512
          with_sentinel(UInt8, n, 0xA5_u8) { |d| k.g44_f32_conv_pixel_direct_avx512(d, u8a, i16a, 0.75_f32); assert_eq(d == ref_u8, "g44 n=#{n} avx512") }
          with_sentinel(Int32, n, -987654321) { |d| k.g45_f32_conv_round_i32_direct_avx512(d, f32a, f32b); assert_eq(d == ref_i32, "g45 n=#{n} avx512") }
        end

        # g46, g47 (R72 rsqrt + high pressure)
        k.g46_f32_rsqrt_norm(ref_f32, f32pos, f32b, backend: sc)
        ref_f32_hp = Slice(Float32).new(n)
        k.g47_f32_high_pressure(ref_f32_hp, f32pos, f32b, f32c, backend: sc)
        @backends.each do |bk|
          with_sentinel_f32(n) { |d| k.g46_f32_rsqrt_norm(d, f32pos, f32b, backend: bk); assert_eq(same_slice?(d, ref_f32), "g46 n=#{n} bk=#{bk}") }
          with_sentinel_f32(n) { |d| k.g47_f32_high_pressure(d, f32pos, f32b, f32c, backend: bk); assert_eq(same_slice?(d, ref_f32_hp), "g47 n=#{n} bk=#{bk}") }
        end
        if @has_sse41
          with_sentinel_f32(n) { |d| k.g46_f32_rsqrt_norm_direct_sse41(d, f32pos, f32b); assert_eq(same_slice?(d, ref_f32), "g46 n=#{n} sse41") }
          with_sentinel_f32(n) { |d| k.g47_f32_high_pressure_direct_sse41(d, f32pos, f32b, f32c); assert_eq(same_slice?(d, ref_f32_hp), "g47 n=#{n} sse41") }
        end
        if @has_avx512
          with_sentinel_f32(n) { |d| k.g46_f32_rsqrt_norm_direct_avx512(d, f32pos, f32b); assert_eq(same_slice?(d, ref_f32), "g46 n=#{n} avx512") }
          with_sentinel_f32(n) { |d| k.g47_f32_high_pressure_direct_avx512(d, f32pos, f32b, f32c); assert_eq(same_slice?(d, ref_f32_hp), "g47 n=#{n} avx512") }
        end

        # g48, g49, g50 (Float64; RT6-03: finite-only buffers for dot_float + explicit NaN propagation checks)
        r48 = k.g48_f64_dot_cse(f64_fin_a, f64_fin_b, backend: sc)
        assert_eq(!r48.nan?, "g48 finite ref not NaN n=#{n}")
        k.g49_f64_fma_choose(ref_f64, f64a, f64b, -0.625_f64, backend: sc)
        r50 = k.g50_f64_rsqrt_sum(f64pos, backend: sc)
        assert_eq(!r50.nan?, "g50 finite ref not NaN n=#{n}")
        @backends.each do |bk|
          assert_eq(same_bits?(k.g48_f64_dot_cse(f64_fin_a, f64_fin_b, backend: bk), r48), "g48 n=#{n} bk=#{bk}")
          with_sentinel_f64(n) { |d| k.g49_f64_fma_choose(d, f64a, f64b, -0.625_f64, backend: bk); assert_eq(same_slice?(d, ref_f64), "g49 n=#{n} bk=#{bk}") }
          assert_eq(same_bits?(k.g50_f64_rsqrt_sum(f64pos, backend: bk), r50), "g50 n=#{n} bk=#{bk}")
        end
        if @has_sse41
          assert_eq(same_bits?(k.g48_f64_dot_cse_direct_sse41(f64_fin_a, f64_fin_b), r48), "g48 n=#{n} sse41")
          assert_eq(same_bits?(k.g50_f64_rsqrt_sum_direct_sse41(f64pos), r50), "g50 n=#{n} sse41")
        end
        if @has_avx512
          assert_eq(same_bits?(k.g48_f64_dot_cse_direct_avx512(f64_fin_a, f64_fin_b), r48), "g48 n=#{n} avx512")
          if @has_fma
            with_sentinel_f64(n) { |d| k.g49_f64_fma_choose_direct_avx512(d, f64a, f64b, -0.625_f64); assert_eq(same_slice?(d, ref_f64), "g49 n=#{n} avx512") }
          end
          assert_eq(same_bits?(k.g50_f64_rsqrt_sum_direct_avx512(f64pos), r50), "g50 n=#{n} avx512")
        end
        if n == 40 || n == 65
          r48_nan = k.g48_f64_dot_cse(f64a, f64b, backend: sc)
          r50_nan = k.g50_f64_rsqrt_sum(f64a, backend: sc)
          assert_eq(r48_nan.nan?, "g48 nan-prop ref NaN n=#{n}")
          assert_eq(r50_nan.nan?, "g50 nan-prop ref NaN n=#{n}")
          @backends.each do |bk|
            assert_eq(same_bits?(k.g48_f64_dot_cse(f64a, f64b, backend: bk), r48_nan), "g48 nan-prop n=#{n} bk=#{bk}")
            assert_eq(same_bits?(k.g50_f64_rsqrt_sum(f64a, backend: bk), r50_nan), "g50 nan-prop n=#{n} bk=#{bk}")
          end
          if @has_sse41
            assert_eq(same_bits?(k.g48_f64_dot_cse_direct_sse41(f64a, f64b), r48_nan), "g48 nan-prop n=#{n} sse41")
            assert_eq(same_bits?(k.g50_f64_rsqrt_sum_direct_sse41(f64a), r50_nan), "g50 nan-prop n=#{n} sse41")
          end
          if @has_avx512
            assert_eq(same_bits?(k.g48_f64_dot_cse_direct_avx512(f64a, f64b), r48_nan), "g48 nan-prop n=#{n} avx512")
            assert_eq(same_bits?(k.g50_f64_rsqrt_sum_direct_avx512(f64a), r50_nan), "g50 nan-prop n=#{n} avx512")
          end
        end

        # g51 (UInt8 all_match + mask_xor + mask_and_not + bit_not + cmp_ne)
        r51 = k.g51_u8_all_match_masks(u8a, u8b, backend: sc)
        @backends.each { |bk| assert_eq(k.g51_u8_all_match_masks(u8a, u8b, backend: bk) == r51, "g51 n=#{n} bk=#{bk}") }
        assert_eq(k.g51_u8_all_match_masks_direct_sse41(u8a, u8b) == r51, "g51 n=#{n} sse41") if @has_sse41
        assert_eq(k.g51_u8_all_match_masks_direct_avx512(u8a, u8b) == r51, "g51 n=#{n} avx512") if @has_avx512

        # RT4-13: g51 explicit all-true full-scan and last-lane-false passes
        g51_all_b = Bytes.new(n) { |i| u8a[i] ^ 0x55_u8 }
        r51_all = k.g51_u8_all_match_masks(u8a, g51_all_b, backend: sc)
        assert_eq(r51_all, "g51 all-true ref n=#{n}")
        @backends.each { |bk| assert_eq(k.g51_u8_all_match_masks(u8a, g51_all_b, backend: bk) == r51_all, "g51 all-true n=#{n} bk=#{bk}") }
        assert_eq(k.g51_u8_all_match_masks_direct_sse41(u8a, g51_all_b) == r51_all, "g51 all-true n=#{n} sse41") if @has_sse41
        assert_eq(k.g51_u8_all_match_masks_direct_avx512(u8a, g51_all_b) == r51_all, "g51 all-true n=#{n} avx512") if @has_avx512
        if n > 0
          g51_all_b[n - 1] = u8a[n - 1]
          r51_last = k.g51_u8_all_match_masks(u8a, g51_all_b, backend: sc)
          assert_eq(!r51_last, "g51 last-false ref n=#{n}")
          @backends.each { |bk| assert_eq(k.g51_u8_all_match_masks(u8a, g51_all_b, backend: bk) == r51_last, "g51 last-false n=#{n} bk=#{bk}") }
          assert_eq(k.g51_u8_all_match_masks_direct_sse41(u8a, g51_all_b) == r51_last, "g51 last-false n=#{n} sse41") if @has_sse41
          assert_eq(k.g51_u8_all_match_masks_direct_avx512(u8a, g51_all_b) == r51_last, "g51 last-false n=#{n} avx512") if @has_avx512
        end

        # g52 (UInt8 lookup16_high + cmp_le/ge_unsigned + store_packed)
        packed_n = (n + 7) // 8
        ref_pack = Bytes.new(packed_n)
        k.g52_u8_store_packed_lookup16hi(ref_pack, u8a, u8b, backend: sc)
        @backends.each { |bk| with_sentinel(UInt8, packed_n, 0xA5_u8) { |d| k.g52_u8_store_packed_lookup16hi(d, u8a, u8b, backend: bk); assert_eq(d == ref_pack, "g52 n=#{n} bk=#{bk}") } }
        if @has_sse41
          with_sentinel(UInt8, packed_n, 0xA5_u8) { |d| k.g52_u8_store_packed_lookup16hi_direct_sse41(d, u8a, u8b); assert_eq(d == ref_pack, "g52 n=#{n} sse41") }
        end
        if @has_avx512
          with_sentinel(UInt8, packed_n, 0xA5_u8) { |d| k.g52_u8_store_packed_lookup16hi_direct_avx512(d, u8a, u8b); assert_eq(d == ref_pack, "g52 n=#{n} avx512") }
        end

        # g53 (UInt16 unsigned comparisons + mask_xor)
        ref_u16_53 = Slice(UInt16).new(n)
        k.g53_u16_cmp_unsigned(ref_u16_53, u16a, u16b, backend: sc)
        @backends.each { |bk| with_sentinel(UInt16, n, 0xBEEF_u16) { |d| k.g53_u16_cmp_unsigned(d, u16a, u16b, backend: bk); assert_eq(d == ref_u16_53, "g53 n=#{n} bk=#{bk}") } }
        if @has_sse41
          with_sentinel(UInt16, n, 0xBEEF_u16) { |d| k.g53_u16_cmp_unsigned_direct_sse41(d, u16a, u16b); assert_eq(d == ref_u16_53, "g53 n=#{n} sse41") }
        end
        if @has_avx512
          with_sentinel(UInt16, n, 0xBEEF_u16) { |d| k.g53_u16_cmp_unsigned_direct_avx512(d, u16a, u16b); assert_eq(d == ref_u16_53, "g53 n=#{n} avx512") }
        end

        # g54 (Int16 signed comparisons + mask_and_not + bit_not)
        ref_i16_54 = Slice(Int16).new(n)
        k.g54_i16_cmp_signed(ref_i16_54, i16a, i16b, backend: sc)
        @backends.each { |bk| with_sentinel(Int16, n, -12345_i16) { |d| k.g54_i16_cmp_signed(d, i16a, i16b, backend: bk); assert_eq(d == ref_i16_54, "g54 n=#{n} bk=#{bk}") } }
        if @has_sse41
          with_sentinel(Int16, n, -12345_i16) { |d| k.g54_i16_cmp_signed_direct_sse41(d, i16a, i16b); assert_eq(d == ref_i16_54, "g54 n=#{n} sse41") }
        end
        if @has_avx512
          with_sentinel(Int16, n, -12345_i16) { |d| k.g54_i16_cmp_signed_direct_avx512(d, i16a, i16b); assert_eq(d == ref_i16_54, "g54 n=#{n} avx512") }
        end

        # g55 (Int32 cmp_ne + cmp_le/ge_signed + all_match)
        r55 = k.g55_i32_cmp_all_match(i32a, i32b, backend: sc)
        @backends.each { |bk| assert_eq(k.g55_i32_cmp_all_match(i32a, i32b, backend: bk) == r55, "g55 n=#{n} bk=#{bk}") }
        assert_eq(k.g55_i32_cmp_all_match_direct_sse41(i32a, i32b) == r55, "g55 n=#{n} sse41") if @has_sse41
        assert_eq(k.g55_i32_cmp_all_match_direct_avx512(i32a, i32b) == r55, "g55 n=#{n} avx512") if @has_avx512

        # RT4-13: g55 explicit all-true full-scan and last-lane-false passes
        g55_all_a = Slice(Int32).new(n) { |i| i % 7 == 0 ? 0 : (i32a[i] == 0 ? 1 : i32a[i]) }
        g55_all_b = Slice(Int32).new(n) { |i| i % 7 == 0 ? 42 : i32b[i] }
        r55_all = k.g55_i32_cmp_all_match(g55_all_a, g55_all_b, backend: sc)
        assert_eq(r55_all, "g55 all-true ref n=#{n}")
        @backends.each { |bk| assert_eq(k.g55_i32_cmp_all_match(g55_all_a, g55_all_b, backend: bk) == r55_all, "g55 all-true n=#{n} bk=#{bk}") }
        assert_eq(k.g55_i32_cmp_all_match_direct_sse41(g55_all_a, g55_all_b) == r55_all, "g55 all-true n=#{n} sse41") if @has_sse41
        assert_eq(k.g55_i32_cmp_all_match_direct_avx512(g55_all_a, g55_all_b) == r55_all, "g55 all-true n=#{n} avx512") if @has_avx512
        if n > 0
          g55_all_a[n - 1] = 0
          g55_all_b[n - 1] = -1
          r55_last = k.g55_i32_cmp_all_match(g55_all_a, g55_all_b, backend: sc)
          assert_eq(!r55_last, "g55 last-false ref n=#{n}")
          @backends.each { |bk| assert_eq(k.g55_i32_cmp_all_match(g55_all_a, g55_all_b, backend: bk) == r55_last, "g55 last-false n=#{n} bk=#{bk}") }
          assert_eq(k.g55_i32_cmp_all_match_direct_sse41(g55_all_a, g55_all_b) == r55_last, "g55 last-false n=#{n} sse41") if @has_sse41
          assert_eq(k.g55_i32_cmp_all_match_direct_avx512(g55_all_a, g55_all_b) == r55_last, "g55 last-false n=#{n} avx512") if @has_avx512
        end

        # g56 (Float32 cmp_le_float + cmp_ne_float + mask_or + mask_not)
        k.g56_f32_cmp_le_ne(ref_f32, f32a, f32b, backend: sc)
        @backends.each { |bk| with_sentinel_f32(n) { |d| k.g56_f32_cmp_le_ne(d, f32a, f32b, backend: bk); assert_eq(same_slice?(d, ref_f32), "g56 n=#{n} bk=#{bk}") } }
        if @has_sse41
          with_sentinel_f32(n) { |d| k.g56_f32_cmp_le_ne_direct_sse41(d, f32a, f32b); assert_eq(same_slice?(d, ref_f32), "g56 n=#{n} sse41") }
        end
        if @has_avx512
          with_sentinel_f32(n) { |d| k.g56_f32_cmp_le_ne_direct_avx512(d, f32a, f32b); assert_eq(same_slice?(d, ref_f32), "g56 n=#{n} avx512") }
        end

        # g57, g58, g59 (Float32/Float64 store_trunc & Float64 converting loads + store_round)
        f32_conv_a = Slice(Float32).new(n) { |i| ((@rng.rand - 0.5) * 20000.0).to_f32 }
        f32_conv_b = Slice(Float32).new(n) { |i| ((@rng.rand - 0.5) * 20000.0).to_f32 }
        f64_conv_a = Slice(Float64).new(n) { |i| (@rng.rand - 0.5) * 200000.0 }
        k.g57_f32_store_trunc_i32(ref_i32, f32_conv_a, f32_conv_b, backend: sc)
        k.g58_f64_conv_loads_store_f32(ref_f32, f32_conv_a, i32a, backend: sc)
        ref_i32_59 = Slice(Int32).new(n)
        k.g59_f64_store_trunc_i32(ref_i32_59, f64_conv_a, backend: sc)
        @backends.each do |bk|
          with_sentinel(Int32, n, -987654321) { |d| k.g57_f32_store_trunc_i32(d, f32_conv_a, f32_conv_b, backend: bk); assert_eq(d == ref_i32, "g57 n=#{n} bk=#{bk}") }
          with_sentinel_f32(n) { |d| k.g58_f64_conv_loads_store_f32(d, f32_conv_a, i32a, backend: bk); assert_eq(same_slice?(d, ref_f32), "g58 n=#{n} bk=#{bk}") }
          with_sentinel(Int32, n, -987654321) { |d| k.g59_f64_store_trunc_i32(d, f64_conv_a, backend: bk); assert_eq(d == ref_i32_59, "g59 n=#{n} bk=#{bk}") }
        end
        if @has_sse41
          with_sentinel(Int32, n, -987654321) { |d| k.g57_f32_store_trunc_i32_direct_sse41(d, f32_conv_a, f32_conv_b); assert_eq(d == ref_i32, "g57 n=#{n} sse41") }
          with_sentinel_f32(n) { |d| k.g58_f64_conv_loads_store_f32_direct_sse41(d, f32_conv_a, i32a); assert_eq(same_slice?(d, ref_f32), "g58 n=#{n} sse41") }
          with_sentinel(Int32, n, -987654321) { |d| k.g59_f64_store_trunc_i32_direct_sse41(d, f64_conv_a); assert_eq(d == ref_i32_59, "g59 n=#{n} sse41") }
        end
        if @has_avx512
          with_sentinel(Int32, n, -987654321) { |d| k.g57_f32_store_trunc_i32_direct_avx512(d, f32_conv_a, f32_conv_b); assert_eq(d == ref_i32, "g57 n=#{n} avx512") }
          with_sentinel_f32(n) { |d| k.g58_f64_conv_loads_store_f32_direct_avx512(d, f32_conv_a, i32a); assert_eq(same_slice?(d, ref_f32), "g58 n=#{n} avx512") }
          with_sentinel(Int32, n, -987654321) { |d| k.g59_f64_store_trunc_i32_direct_avx512(d, f64_conv_a); assert_eq(d == ref_i32_59, "g59 n=#{n} avx512") }
        end

        # g60, g61 (Float32 & Float64 IEEE-754 edge values for sqrt/rsqrt/div)
        edge32_vals = [0.0_f32, -0.0_f32, -1.0_f32, -4.0_f32, Float32::NAN, Float32::INFINITY, -Float32::INFINITY, 1.0e-40_f32, 1.0_f32, 4.0_f32]
        edge64_vals = [0.0_f64, -0.0_f64, -1.0_f64, -4.0_f64, Float64::NAN, Float64::INFINITY, -Float64::INFINITY, 1.0e-315_f64, 1.0_f64, 4.0_f64]
        e32a = Slice(Float32).new(n) { |i| edge32_vals[i % edge32_vals.size] }
        e32b = Slice(Float32).new(n) { |i| edge32_vals[(i + 3) % edge32_vals.size] }
        e64a = Slice(Float64).new(n) { |i| edge64_vals[i % edge64_vals.size] }
        e64b = Slice(Float64).new(n) { |i| edge64_vals[(i + 3) % edge64_vals.size] }
        k.g60_f32_edge_sqrt_rsqrt_div(ref_f32, e32a, e32b, backend: sc)
        k.g61_f64_edge_sqrt_rsqrt_div(ref_f64, e64a, e64b, backend: sc)
        @backends.each do |bk|
          with_sentinel_f32(n) { |d| k.g60_f32_edge_sqrt_rsqrt_div(d, e32a, e32b, backend: bk); assert_eq(same_slice?(d, ref_f32), "g60 n=#{n} bk=#{bk}") }
          with_sentinel_f64(n) { |d| k.g61_f64_edge_sqrt_rsqrt_div(d, e64a, e64b, backend: bk); assert_eq(same_slice?(d, ref_f64), "g61 n=#{n} bk=#{bk}") }
        end
        if @has_sse41
          with_sentinel_f32(n) { |d| k.g60_f32_edge_sqrt_rsqrt_div_direct_sse41(d, e32a, e32b); assert_eq(same_slice?(d, ref_f32), "g60 n=#{n} sse41") }
          with_sentinel_f64(n) { |d| k.g61_f64_edge_sqrt_rsqrt_div_direct_sse41(d, e64a, e64b); assert_eq(same_slice?(d, ref_f64), "g61 n=#{n} sse41") }
        end
        if @has_avx512
          with_sentinel_f32(n) { |d| k.g60_f32_edge_sqrt_rsqrt_div_direct_avx512(d, e32a, e32b); assert_eq(same_slice?(d, ref_f32), "g60 n=#{n} avx512") }
          with_sentinel_f64(n) { |d| k.g61_f64_edge_sqrt_rsqrt_div_direct_avx512(d, e64a, e64b); assert_eq(same_slice?(d, ref_f64), "g61 n=#{n} avx512") }
        end

        # g62 (UInt8 R75 runtime scalars + inline integer/char literals)
        k.g62_u8_r75_scalars_lits(ref_u8, u8a, 13_u8, 0xA5_u8, backend: sc)
        @backends.each { |bk| with_sentinel(UInt8, n, 0xA5_u8) { |d| k.g62_u8_r75_scalars_lits(d, u8a, 13_u8, 0xA5_u8, backend: bk); assert_eq(d == ref_u8, "g62 n=#{n} bk=#{bk}") } }
        if @has_sse41
          with_sentinel(UInt8, n, 0xA5_u8) { |d| k.g62_u8_r75_scalars_lits_direct_sse41(d, u8a, 13_u8, 0xA5_u8); assert_eq(d == ref_u8, "g62 n=#{n} sse41") }
        end
        if @has_avx512
          with_sentinel(UInt8, n, 0xA5_u8) { |d| k.g62_u8_r75_scalars_lits_direct_avx512(d, u8a, 13_u8, 0xA5_u8); assert_eq(d == ref_u8, "g62 n=#{n} avx512") }
        end

        # g63 (Int16 R75 signed runtime scalars + negative inline literals + sum_widen)
        r63 = k.g63_i16_r75_signed_lits(i16a, -4000_i16, 4000_i16, backend: sc)
        @backends.each { |bk| assert_eq(k.g63_i16_r75_signed_lits(i16a, -4000_i16, 4000_i16, backend: bk) == r63, "g63 n=#{n} bk=#{bk}") }
        assert_eq(k.g63_i16_r75_signed_lits_direct_sse41(i16a, -4000_i16, 4000_i16) == r63, "g63 n=#{n} sse41") if @has_sse41
        assert_eq(k.g63_i16_r75_signed_lits_direct_avx512(i16a, -4000_i16, 4000_i16) == r63, "g63 n=#{n} avx512") if @has_avx512

        # g64 (Float32 R75 inline float literals including -0.0_f32 + runtime scalar)
        k.g64_f32_r75_lits_neg_zero(ref_f32, f32a, 1.25_f32, backend: sc)
        @backends.each { |bk| with_sentinel_f32(n) { |d| k.g64_f32_r75_lits_neg_zero(d, f32a, 1.25_f32, backend: bk); assert_eq(same_slice?(d, ref_f32), "g64 n=#{n} bk=#{bk}") } }
        if @has_sse41
          with_sentinel_f32(n) { |d| k.g64_f32_r75_lits_neg_zero_direct_sse41(d, f32a, 1.25_f32); assert_eq(same_slice?(d, ref_f32), "g64 n=#{n} sse41") }
        end
        if @has_avx512
          with_sentinel_f32(n) { |d| k.g64_f32_r75_lits_neg_zero_direct_avx512(d, f32a, 1.25_f32); assert_eq(same_slice?(d, ref_f32), "g64 n=#{n} avx512") }
        end

        # g65 (UInt32 R76 bit_and_not + neg_wrap + clamp)
        ref_u32_65 = Slice(UInt32).new(n)
        k.g65_u32_r76_andnot_neg(ref_u32_65, u32a, u32b, 1000_u32, 0x7FFF_FFFF_u32, backend: sc)
        @backends.each { |bk| with_sentinel(UInt32, n, 0xDEAD_BEEF_u32) { |d| k.g65_u32_r76_andnot_neg(d, u32a, u32b, 1000_u32, 0x7FFF_FFFF_u32, backend: bk); assert_eq(d == ref_u32_65, "g65 n=#{n} bk=#{bk}") } }
        if @has_sse41
          with_sentinel(UInt32, n, 0xDEAD_BEEF_u32) { |d| k.g65_u32_r76_andnot_neg_direct_sse41(d, u32a, u32b, 1000_u32, 0x7FFF_FFFF_u32); assert_eq(d == ref_u32_65, "g65 n=#{n} sse41") }
        end
        if @has_avx512
          with_sentinel(UInt32, n, 0xDEAD_BEEF_u32) { |d| k.g65_u32_r76_andnot_neg_direct_avx512(d, u32a, u32b, 1000_u32, 0x7FFF_FFFF_u32); assert_eq(d == ref_u32_65, "g65 n=#{n} avx512") }
        end

        # g66 (Int32 R76 abs_wrap + neg_wrap + bit_and_not)
        ref_i32_66 = Slice(Int32).new(n)
        k.g66_i32_r76_abs_neg_andnot(ref_i32_66, i32a, i32b, backend: sc)
        @backends.each { |bk| with_sentinel(Int32, n, -987654321) { |d| k.g66_i32_r76_abs_neg_andnot(d, i32a, i32b, backend: bk); assert_eq(d == ref_i32_66, "g66 n=#{n} bk=#{bk}") } }
        if @has_sse41
          with_sentinel(Int32, n, -987654321) { |d| k.g66_i32_r76_abs_neg_andnot_direct_sse41(d, i32a, i32b); assert_eq(d == ref_i32_66, "g66 n=#{n} sse41") }
        end
        if @has_avx512
          with_sentinel(Int32, n, -987654321) { |d| k.g66_i32_r76_abs_neg_andnot_direct_avx512(d, i32a, i32b); assert_eq(d == ref_i32_66, "g66 n=#{n} avx512") }
        end

        # g67 (Float64 R76 float mask_xor + choose)
        k.g67_f64_r76_mask_xor(ref_f64, f64a, f64b, backend: sc)
        @backends.each { |bk| with_sentinel_f64(n) { |d| k.g67_f64_r76_mask_xor(d, f64a, f64b, backend: bk); assert_eq(same_slice?(d, ref_f64), "g67 n=#{n} bk=#{bk}") } }
        if @has_sse41
          with_sentinel_f64(n) { |d| k.g67_f64_r76_mask_xor_direct_sse41(d, f64a, f64b); assert_eq(same_slice?(d, ref_f64), "g67 n=#{n} sse41") }
        end
        if @has_avx512
          with_sentinel_f64(n) { |d| k.g67_f64_r76_mask_xor_direct_avx512(d, f64a, f64b); assert_eq(same_slice?(d, ref_f64), "g67 n=#{n} avx512") }
        end

        # g68 (UInt16 R77 expression sugar + a & ~b auto-fusion + multi-output + count_match)
        ref_u16_68a = Slice(UInt16).new(n)
        ref_u16_68b = Slice(UInt16).new(n)
        r68 = k.g68_u16_r77_sugar_multi_out(ref_u16_68a, ref_u16_68b, u16a, u16b, backend: sc)
        @backends.each do |bk|
          with_sentinel(UInt16, n, 0xBEEF_u16) do |d0|
            with_sentinel(UInt16, n, 0xCAFE_u16) do |d1|
              got = k.g68_u16_r77_sugar_multi_out(d0, d1, u16a, u16b, backend: bk)
              assert_eq(got == r68 && d0 == ref_u16_68a && d1 == ref_u16_68b, "g68 n=#{n} bk=#{bk}")
            end
          end
        end
        if @has_sse41
          with_sentinel(UInt16, n, 0xBEEF_u16) do |d0|
            with_sentinel(UInt16, n, 0xCAFE_u16) do |d1|
              got = k.g68_u16_r77_sugar_multi_out_direct_sse41(d0, d1, u16a, u16b)
              assert_eq(got == r68 && d0 == ref_u16_68a && d1 == ref_u16_68b, "g68 n=#{n} sse41")
            end
          end
        end
        if @has_avx512
          with_sentinel(UInt16, n, 0xBEEF_u16) do |d0|
            with_sentinel(UInt16, n, 0xCAFE_u16) do |d1|
              got = k.g68_u16_r77_sugar_multi_out_direct_avx512(d0, d1, u16a, u16b)
              assert_eq(got == r68 && d0 == ref_u16_68a && d1 == ref_u16_68b, "g68 n=#{n} avx512")
            end
          end
        end

        # g69 (Float32 R78 first_match)
        r69 = k.g69_f32_r78_first_match(f32a, f32b, 25.0_f32, backend: sc)
        @backends.each { |bk| assert_eq(k.g69_f32_r78_first_match(f32a, f32b, 25.0_f32, backend: bk) == r69, "g69 n=#{n} bk=#{bk}") }
        assert_eq(k.g69_f32_r78_first_match_direct_sse41(f32a, f32b, 25.0_f32) == r69, "g69 n=#{n} sse41") if @has_sse41
        assert_eq(k.g69_f32_r78_first_match_direct_avx512(f32a, f32b, 25.0_f32) == r69, "g69 n=#{n} avx512") if @has_avx512

        # g70 (Float64 R78 all_match)
        r70 = k.g70_f64_r78_all_match(f64a, f64b, backend: sc)
        @backends.each { |bk| assert_eq(k.g70_f64_r78_all_match(f64a, f64b, backend: bk) == r70, "g70 n=#{n} bk=#{bk}") }
        assert_eq(k.g70_f64_r78_all_match_direct_sse41(f64a, f64b) == r70, "g70 n=#{n} sse41") if @has_sse41
        assert_eq(k.g70_f64_r78_all_match_direct_avx512(f64a, f64b) == r70, "g70 n=#{n} avx512") if @has_avx512

        # g71 (Float32 R78 clamp + any_match)
        r71 = k.g71_f32_r78_clamp_any(f32a, 0.25_f32, 1.5_f32, backend: sc)
        @backends.each { |bk| assert_eq(k.g71_f32_r78_clamp_any(f32a, 0.25_f32, 1.5_f32, backend: bk) == r71, "g71 n=#{n} bk=#{bk}") }
        assert_eq(k.g71_f32_r78_clamp_any_direct_sse41(f32a, 0.25_f32, 1.5_f32) == r71, "g71 n=#{n} sse41") if @has_sse41
        assert_eq(k.g71_f32_r78_clamp_any_direct_avx512(f32a, 0.25_f32, 1.5_f32) == r71, "g71 n=#{n} avx512") if @has_avx512

        # g72 (Float32 R78 opt-in fuse_fma: true + clamp + store; gate direct :avx512 on @has_avx512 && @has_fma)
        k.g72_f32_r78_fuse_fma(ref_f32, f32a, f32b, f32c, backend: sc)
        @backends.each { |bk| with_sentinel_f32(n) { |d| k.g72_f32_r78_fuse_fma(d, f32a, f32b, f32c, backend: bk); assert_eq(same_slice?(d, ref_f32), "g72 n=#{n} bk=#{bk}") } }
        if @has_avx512 && @has_fma
          with_sentinel_f32(n) { |d| k.g72_f32_r78_fuse_fma_direct_avx512(d, f32a, f32b, f32c); assert_eq(same_slice?(d, ref_f32), "g72 n=#{n} avx512") }
        end

        # g73 (Int8 cmp_ne + mask_xor + store_packed)
        ref_pack73 = Bytes.new(packed_n)
        k.g73_i8_store_packed_matches(ref_pack73, i8a, i8b, backend: sc)
        @backends.each { |bk| with_sentinel(UInt8, packed_n, 0xA5_u8) { |d| k.g73_i8_store_packed_matches(d, i8a, i8b, backend: bk); assert_eq(d == ref_pack73, "g73 n=#{n} bk=#{bk}") } }
        if @has_sse41
          with_sentinel(UInt8, packed_n, 0xA5_u8) { |d| k.g73_i8_store_packed_matches_direct_sse41(d, i8a, i8b); assert_eq(d == ref_pack73, "g73 n=#{n} sse41") }
        end
        if @has_avx512
          with_sentinel(UInt8, packed_n, 0xA5_u8) { |d| k.g73_i8_store_packed_matches_direct_avx512(d, i8a, i8b); assert_eq(d == ref_pack73, "g73 n=#{n} avx512") }
        end

        # g74 (Int8 cmp_le_signed + any_match) & g75 (Int8 cmp_ge_signed + all_match)
        r74 = k.g74_i8_any_match(i8a, i8b, backend: sc)
        r75 = k.g75_i8_all_match(i8a, i8b, backend: sc)
        @backends.each do |bk|
          assert_eq(k.g74_i8_any_match(i8a, i8b, backend: bk) == r74, "g74 n=#{n} bk=#{bk}")
          assert_eq(k.g75_i8_all_match(i8a, i8b, backend: bk) == r75, "g75 n=#{n} bk=#{bk}")
        end
        if @has_sse41
          assert_eq(k.g74_i8_any_match_direct_sse41(i8a, i8b) == r74, "g74 n=#{n} sse41")
          assert_eq(k.g75_i8_all_match_direct_sse41(i8a, i8b) == r75, "g75 n=#{n} sse41")
        end
        if @has_avx512
          assert_eq(k.g74_i8_any_match_direct_avx512(i8a, i8b) == r74, "g74 n=#{n} avx512")
          assert_eq(k.g75_i8_all_match_direct_avx512(i8a, i8b) == r75, "g75 n=#{n} avx512")
        end

        # RT6-04: g74 explicit all-false full-scan and last-lane-true passes
        g74_a = Slice(Int8).new(n) { |i| i8a[i] == Int8::MIN ? -127_i8 : i8a[i] }
        g74_b = Slice(Int8).new(n) { |i| g74_a[i] - 1_i8 }
        r74_none = k.g74_i8_any_match(g74_a, g74_b, backend: sc)
        assert_eq(!r74_none, "g74 all-false ref n=#{n}")
        @backends.each { |bk| assert_eq(k.g74_i8_any_match(g74_a, g74_b, backend: bk) == r74_none, "g74 all-false n=#{n} bk=#{bk}") }
        assert_eq(k.g74_i8_any_match_direct_sse41(g74_a, g74_b) == r74_none, "g74 all-false n=#{n} sse41") if @has_sse41
        assert_eq(k.g74_i8_any_match_direct_avx512(g74_a, g74_b) == r74_none, "g74 all-false n=#{n} avx512") if @has_avx512
        if n > 0
          g74_b[n - 1] = g74_a[n - 1]
          r74_last = k.g74_i8_any_match(g74_a, g74_b, backend: sc)
          assert_eq(r74_last, "g74 last-true ref n=#{n}")
          @backends.each { |bk| assert_eq(k.g74_i8_any_match(g74_a, g74_b, backend: bk) == r74_last, "g74 last-true n=#{n} bk=#{bk}") }
          assert_eq(k.g74_i8_any_match_direct_sse41(g74_a, g74_b) == r74_last, "g74 last-true n=#{n} sse41") if @has_sse41
          assert_eq(k.g74_i8_any_match_direct_avx512(g74_a, g74_b) == r74_last, "g74 last-true n=#{n} avx512") if @has_avx512
        end

        # RT6-04: g75 explicit all-true full-scan and last-lane-false passes
        g75_a = Slice(Int8).new(n) { |i| i8a[i] == Int8::MAX ? 126_i8 : i8a[i] }
        g75_b = Slice(Int8).new(n) { |i| i % 2 == 0 ? g75_a[i] : (g75_a[i] == Int8::MIN ? Int8::MIN : g75_a[i] - 1_i8) }
        r75_all = k.g75_i8_all_match(g75_a, g75_b, backend: sc)
        assert_eq(r75_all, "g75 all-true ref n=#{n}")
        @backends.each { |bk| assert_eq(k.g75_i8_all_match(g75_a, g75_b, backend: bk) == r75_all, "g75 all-true n=#{n} bk=#{bk}") }
        assert_eq(k.g75_i8_all_match_direct_sse41(g75_a, g75_b) == r75_all, "g75 all-true n=#{n} sse41") if @has_sse41
        assert_eq(k.g75_i8_all_match_direct_avx512(g75_a, g75_b) == r75_all, "g75 all-true n=#{n} avx512") if @has_avx512
        if n > 0
          g75_b[n - 1] = g75_a[n - 1] + 1_i8
          r75_last = k.g75_i8_all_match(g75_a, g75_b, backend: sc)
          assert_eq(!r75_last, "g75 last-false ref n=#{n}")
          @backends.each { |bk| assert_eq(k.g75_i8_all_match(g75_a, g75_b, backend: bk) == r75_last, "g75 last-false n=#{n} bk=#{bk}") }
          assert_eq(k.g75_i8_all_match_direct_sse41(g75_a, g75_b) == r75_last, "g75 last-false n=#{n} sse41") if @has_sse41
          assert_eq(k.g75_i8_all_match_direct_avx512(g75_a, g75_b) == r75_last, "g75 last-false n=#{n} avx512") if @has_avx512
        end

        # g76 (UInt8 between with range_lowering: :minmax, fold_linear: false, masked_tail: false)
        ref_u8_76 = Bytes.new(n)
        r76 = k.g76_u8_minmax_nofold_nomask(ref_u8_76, u8a, u8b, 40_u8, 180_u8, backend: sc)
        @backends.each { |bk| with_sentinel(UInt8, n, 0xA5_u8) { |d| assert_eq(k.g76_u8_minmax_nofold_nomask(d, u8a, u8b, 40_u8, 180_u8, backend: bk) == r76 && d == ref_u8_76, "g76 n=#{n} bk=#{bk}") } }
        if @has_sse41
          with_sentinel(UInt8, n, 0xA5_u8) { |d| assert_eq(k.g76_u8_minmax_nofold_nomask_direct_sse41(d, u8a, u8b, 40_u8, 180_u8) == r76 && d == ref_u8_76, "g76 n=#{n} sse41") }
        end
        if @has_avx512
          with_sentinel(UInt8, n, 0xA5_u8) { |d| assert_eq(k.g76_u8_minmax_nofold_nomask_direct_avx512(d, u8a, u8b, 40_u8, 180_u8) == r76 && d == ref_u8_76, "g76 n=#{n} avx512") }
        end

        # g77 (Float64 neg_mul_add_float + mul_sub_float; direct_sse41: false)
        k.g77_f64_neg_mul_add_mul_sub(ref_f64, f64a, f64b, f64c, backend: sc)
        @backends.each { |bk| with_sentinel_f64(n) { |d| k.g77_f64_neg_mul_add_mul_sub(d, f64a, f64b, f64c, backend: bk); assert_eq(same_slice?(d, ref_f64), "g77 n=#{n} bk=#{bk}") } }
        if @has_avx512 && @has_fma
          with_sentinel_f64(n) { |d| k.g77_f64_neg_mul_add_mul_sub_direct_avx512(d, f64a, f64b, f64c); assert_eq(same_slice?(d, ref_f64), "g77 n=#{n} avx512") }
        end

        # g78 (Float64 mask_and(cmp_le_float, cmp_ne_float) + any_match, direct_k1 == false)
        r78 = k.g78_f64_any_match_direct_k1_false(f64a, f64b, backend: sc)
        @backends.each { |bk| assert_eq(k.g78_f64_any_match_direct_k1_false(f64a, f64b, backend: bk) == r78, "g78 n=#{n} bk=#{bk}") }
        assert_eq(k.g78_f64_any_match_direct_k1_false_direct_sse41(f64a, f64b) == r78, "g78 n=#{n} sse41") if @has_sse41
        assert_eq(k.g78_f64_any_match_direct_k1_false_direct_avx512(f64a, f64b) == r78, "g78 n=#{n} avx512") if @has_avx512

        # RT6-04: g78 explicit all-false full-scan and last-lane-true passes
        g78_a = Slice(Float64).new(n) { |i| i % 3 == 0 ? 0.0_f64 : (i % 3 == 1 ? -0.0_f64 : (f64_fin_a[i].abs + 1.0_f64)) }
        g78_b = Slice(Float64).new(n) { |i| i % 3 == 2 ? (g78_a[i] - 1.0_f64) : 1.0_f64 }
        r78_none = k.g78_f64_any_match_direct_k1_false(g78_a, g78_b, backend: sc)
        assert_eq(!r78_none, "g78 all-false ref n=#{n}")
        @backends.each { |bk| assert_eq(k.g78_f64_any_match_direct_k1_false(g78_a, g78_b, backend: bk) == r78_none, "g78 all-false n=#{n} bk=#{bk}") }
        assert_eq(k.g78_f64_any_match_direct_k1_false_direct_sse41(g78_a, g78_b) == r78_none, "g78 all-false n=#{n} sse41") if @has_sse41
        assert_eq(k.g78_f64_any_match_direct_k1_false_direct_avx512(g78_a, g78_b) == r78_none, "g78 all-false n=#{n} avx512") if @has_avx512
        if n > 0
          g78_a[n - 1] = 2.5_f64
          g78_b[n - 1] = 2.5_f64
          r78_last = k.g78_f64_any_match_direct_k1_false(g78_a, g78_b, backend: sc)
          assert_eq(r78_last, "g78 last-true ref n=#{n}")
          @backends.each { |bk| assert_eq(k.g78_f64_any_match_direct_k1_false(g78_a, g78_b, backend: bk) == r78_last, "g78 last-true n=#{n} bk=#{bk}") }
          assert_eq(k.g78_f64_any_match_direct_k1_false_direct_sse41(g78_a, g78_b) == r78_last, "g78 last-true n=#{n} sse41") if @has_sse41
          assert_eq(k.g78_f64_any_match_direct_k1_false_direct_avx512(g78_a, g78_b) == r78_last, "g78 last-true n=#{n} avx512") if @has_avx512
        end

        # g79 (Float64 min_float/max_float + cmp_ne_float + first_match)
        r79 = k.g79_f64_first_match_min_max(f64a, f64b, backend: sc)
        @backends.each { |bk| assert_eq(k.g79_f64_first_match_min_max(f64a, f64b, backend: bk) == r79, "g79 n=#{n} bk=#{bk}") }
        assert_eq(k.g79_f64_first_match_min_max_direct_sse41(f64a, f64b) == r79, "g79 n=#{n} sse41") if @has_sse41
        assert_eq(k.g79_f64_first_match_min_max_direct_avx512(f64a, f64b) == r79, "g79 n=#{n} avx512") if @has_avx512

        # RT6-04: g79 explicit equal-pair nil full-scan and last-lane mismatch passes
        g79_a = Slice(Float64).new(n) { |i| f64_fin_a[i] }
        g79_b = Slice(Float64).new(n) { |i| f64_fin_a[i] }
        r79_none = k.g79_f64_first_match_min_max(g79_a, g79_b, backend: sc)
        assert_eq(r79_none.nil?, "g79 equal-pair ref n=#{n}")
        @backends.each { |bk| assert_eq(k.g79_f64_first_match_min_max(g79_a, g79_b, backend: bk) == r79_none, "g79 equal-pair n=#{n} bk=#{bk}") }
        assert_eq(k.g79_f64_first_match_min_max_direct_sse41(g79_a, g79_b) == r79_none, "g79 equal-pair n=#{n} sse41") if @has_sse41
        assert_eq(k.g79_f64_first_match_min_max_direct_avx512(g79_a, g79_b) == r79_none, "g79 equal-pair n=#{n} avx512") if @has_avx512
        if n > 0
          g79_b[n - 1] = g79_a[n - 1] + 1.0_f64
          r79_last = k.g79_f64_first_match_min_max(g79_a, g79_b, backend: sc)
          assert_eq(r79_last == n - 1, "g79 last-match ref n=#{n}")
          @backends.each { |bk| assert_eq(k.g79_f64_first_match_min_max(g79_a, g79_b, backend: bk) == r79_last, "g79 last-match n=#{n} bk=#{bk}") }
          assert_eq(k.g79_f64_first_match_min_max_direct_sse41(g79_a, g79_b) == r79_last, "g79 last-match n=#{n} sse41") if @has_sse41
          assert_eq(k.g79_f64_first_match_min_max_direct_avx512(g79_a, g79_b) == r79_last, "g79 last-match n=#{n} avx512") if @has_avx512
        end

        # g80 (Float32 mul_add_float + store with masked_tail: false; direct_sse41: false)
        k.g80_f32_masked_tail_false(ref_f32, f32a, f32b, f32c, backend: sc)
        @backends.each { |bk| with_sentinel_f32(n) { |d| k.g80_f32_masked_tail_false(d, f32a, f32b, f32c, backend: bk); assert_eq(same_slice?(d, ref_f32), "g80 n=#{n} bk=#{bk}") } }
        if @has_avx512 && @has_fma
          with_sentinel_f32(n) { |d| k.g80_f32_masked_tail_false_direct_avx512(d, f32a, f32b, f32c); assert_eq(same_slice?(d, ref_f32), "g80 n=#{n} avx512") }
        end

        # RT2-17: In-place aliasing across Auto/SSE2/AVX2/direct :sse41/direct :avx512 + partial-overlap rejection
        exercise_aliasing(n, u8a, u8b, f32a, f32b, f64a, f64b)
        exercise_partial_overlap(n, u8b, f32b) if n >= 4
      end
    end

    # RT2-17 (Part B Redline #6): In-place aliasing (dst == input and dst == src_b) on g01, g39, g49.
    def exercise_aliasing(n : Int32, u8a : Bytes, u8b : Bytes, f32a : Slice(Float32), f32b : Slice(Float32), f64a : Slice(Float64), f64b : Slice(Float64)) : Nil
      k = Kernels
      sc = SIMD::Backend::Scalar

      ref01 = Bytes.new(n)
      k.g01_u8_arith_cse(ref01, u8a, u8b, backend: sc)
      ref39 = Slice(Float32).new(n)
      k.g39_f32_cmp_choose(ref39, f32a, f32b, backend: sc)
      ref49 = Slice(Float64).new(n)
      k.g49_f64_fma_choose(ref49, f64a, f64b, -0.625_f64, backend: sc)

      @backends.each do |bk|
        with_sentinel(UInt8, n, 0xA5_u8) { |d| d.copy_from(u8a); k.g01_u8_arith_cse(d, d, u8b, backend: bk); assert_eq(d == ref01, "alias-a g01 n=#{n} bk=#{bk}") }
        with_sentinel(UInt8, n, 0xA5_u8) { |d| d.copy_from(u8b); k.g01_u8_arith_cse(d, u8a, d, backend: bk); assert_eq(d == ref01, "alias-b g01 n=#{n} bk=#{bk}") }
        with_sentinel_f32(n) { |d| d.copy_from(f32a); k.g39_f32_cmp_choose(d, d, f32b, backend: bk); assert_eq(same_slice?(d, ref39), "alias-a g39 n=#{n} bk=#{bk}") }
        with_sentinel_f32(n) { |d| d.copy_from(f32b); k.g39_f32_cmp_choose(d, f32a, d, backend: bk); assert_eq(same_slice?(d, ref39), "alias-b g39 n=#{n} bk=#{bk}") }
        with_sentinel_f64(n) { |d| d.copy_from(f64a); k.g49_f64_fma_choose(d, d, f64b, -0.625_f64, backend: bk); assert_eq(same_slice?(d, ref49), "alias-a g49 n=#{n} bk=#{bk}") }
        with_sentinel_f64(n) { |d| d.copy_from(f64b); k.g49_f64_fma_choose(d, f64a, d, -0.625_f64, backend: bk); assert_eq(same_slice?(d, ref49), "alias-b g49 n=#{n} bk=#{bk}") }
      end

      if @has_sse41
        # g01 and g39 only (g49 has direct_sse41: false)
        with_sentinel(UInt8, n, 0xA5_u8) { |d| d.copy_from(u8a); k.g01_u8_arith_cse_direct_sse41(d, d, u8b); assert_eq(d == ref01, "alias-a g01 n=#{n} sse41") }
        with_sentinel(UInt8, n, 0xA5_u8) { |d| d.copy_from(u8b); k.g01_u8_arith_cse_direct_sse41(d, u8a, d); assert_eq(d == ref01, "alias-b g01 n=#{n} sse41") }
        with_sentinel_f32(n) { |d| d.copy_from(f32a); k.g39_f32_cmp_choose_direct_sse41(d, d, f32b); assert_eq(same_slice?(d, ref39), "alias-a g39 n=#{n} sse41") }
        with_sentinel_f32(n) { |d| d.copy_from(f32b); k.g39_f32_cmp_choose_direct_sse41(d, f32a, d); assert_eq(same_slice?(d, ref39), "alias-b g39 n=#{n} sse41") }
      end

      if @has_avx512
        with_sentinel(UInt8, n, 0xA5_u8) { |d| d.copy_from(u8a); k.g01_u8_arith_cse_direct_avx512(d, d, u8b); assert_eq(d == ref01, "alias-a g01 n=#{n} avx512") }
        with_sentinel(UInt8, n, 0xA5_u8) { |d| d.copy_from(u8b); k.g01_u8_arith_cse_direct_avx512(d, u8a, d); assert_eq(d == ref01, "alias-b g01 n=#{n} avx512") }
        with_sentinel_f32(n) { |d| d.copy_from(f32a); k.g39_f32_cmp_choose_direct_avx512(d, d, f32b); assert_eq(same_slice?(d, ref39), "alias-a g39 n=#{n} avx512") }
        with_sentinel_f32(n) { |d| d.copy_from(f32b); k.g39_f32_cmp_choose_direct_avx512(d, f32a, d); assert_eq(same_slice?(d, ref39), "alias-b g39 n=#{n} avx512") }
        if @has_fma
          with_sentinel_f64(n) { |d| d.copy_from(f64a); k.g49_f64_fma_choose_direct_avx512(d, d, f64b, -0.625_f64); assert_eq(same_slice?(d, ref49), "alias-a g49 n=#{n} avx512") }
          with_sentinel_f64(n) { |d| d.copy_from(f64b); k.g49_f64_fma_choose_direct_avx512(d, f64a, d, -0.625_f64); assert_eq(same_slice?(d, ref49), "alias-b g49 n=#{n} avx512") }
        end
      end
    end

    # RT2-17: Partial-overlap rejection checks (must raise ArgumentError containing "overlap").
    def exercise_partial_overlap(n : Int32, u8b : Bytes, f32b : Slice(Float32)) : Nil
      k = Kernels
      buf_u8 = Bytes.new(n + 8, 0x11_u8)
      buf_f32 = Slice(Float32).new(n + 8, 1.5_f32)
      @backends.each do |bk|
        ok_u8 = begin
          k.g01_u8_arith_cse(buf_u8[1, n], buf_u8[0, n], u8b, backend: bk)
          false
        rescue ex : ArgumentError
          ex.message.to_s.includes?("overlap")
        end
        assert_eq(ok_u8, "partial-overlap g01 n=#{n} bk=#{bk}")

        ok_f32 = begin
          k.g39_f32_cmp_choose(buf_f32[1, n], buf_f32[0, n], f32b, backend: bk)
          false
        rescue ex : ArgumentError
          ex.message.to_s.includes?("overlap")
        end
        assert_eq(ok_f32, "partial-overlap g39 n=#{n} bk=#{bk}")
      end
    end
  end
end
