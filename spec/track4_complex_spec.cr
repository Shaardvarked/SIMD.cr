require "./spec_helper"

private def active_complex_backends : Array(SIMD::Backend)
  backends = [SIMD::Backend::Auto, SIMD::Backend::Scalar]
  backends << SIMD::Backend::AVX2 if SIMD::CPU.supported?(SIMD::Backend::AVX2)
  backends << SIMD::Backend::SSE2 if SIMD::CPU.supported?(SIMD::Backend::SSE2)
  backends << SIMD::Backend::NEON if SIMD::CPU.supported?(SIMD::Backend::NEON)
  backends
end

private def f32_ulp_diff(a : Float32, b : Float32) : UInt32
  return 0_u32 if a.nan? && b.nan?
  return UInt32::MAX if a.nan? || b.nan?
  return 0_u32 if a == b
  return UInt32::MAX if a.infinite? || b.infinite?
  ua = a.unsafe_as(UInt32)
  ub = b.unsafe_as(UInt32)
  ia = (ua & 0x8000_0000_u32) != 0 ? (0x8000_0000_u32 &- ua).to_i32! : ua.to_i32!
  ib = (ub & 0x8000_0000_u32) != 0 ? (0x8000_0000_u32 &- ub).to_i32! : ub.to_i32!
  (ia.to_i64 - ib.to_i64).abs.to_u32
end

private def f64_ulp_diff(a : Float64, b : Float64) : UInt64
  return 0_u64 if a.nan? && b.nan?
  return UInt64::MAX if a.nan? || b.nan?
  return 0_u64 if a == b
  return UInt64::MAX if a.infinite? || b.infinite?
  ua = a.unsafe_as(UInt64)
  ub = b.unsafe_as(UInt64)
  ia = (ua & 0x8000_0000_0000_0000_u64) != 0 ? (0x8000_0000_0000_0000_u64 &- ua).to_i64! : ua.to_i64!
  ib = (ub & 0x8000_0000_0000_0000_u64) != 0 ? (0x8000_0000_0000_0000_u64 &- ub).to_i64! : ub.to_i64!
  (ia - ib).abs.to_u64
end

describe "Track 4 Wave 4: SIMD::Complex" do
  describe "exact dyadic & general accuracy across all active backends" do
    it "matches exact dyadic arithmetic bit-for-bit across all backends for F32 and F64" do
      lengths = [0, 2, 4, 6, 8, 10, 14, 16, 18, 30, 32, 34, 64, 66, 130]
      backends = active_complex_backends

      lengths.each do |n|
        a32 = Slice(Float32).new(n) { |i| (((i * 7 + 3) % 17) - 8).to_f32 * 0.25_f32 }
        b32 = Slice(Float32).new(n) { |i| (((i * 11 + 5) % 15) - 7).to_f32 * 0.5_f32 }
        exp_mul32 = Slice(Float32).new(n, 0.0_f32)
        exp_conj32 = Slice(Float32).new(n, 0.0_f32)
        exp_mag32 = Slice(Float32).new(n // 2, 0.0_f32)
        SIMD::Complex.mul_f32(exp_mul32, a32, b32, backend: SIMD::Backend::Scalar)
        SIMD::Complex.mul_conj_f32(exp_conj32, a32, b32, backend: SIMD::Backend::Scalar)
        SIMD::Complex.magnitude_sq_f32(exp_mag32, a32, backend: SIMD::Backend::Scalar)

        a64 = Slice(Float64).new(n) { |i| (((i * 7 + 3) % 17) - 8).to_f64 * 0.25_f64 }
        b64 = Slice(Float64).new(n) { |i| (((i * 11 + 5) % 15) - 7).to_f64 * 0.5_f64 }
        exp_mul64 = Slice(Float64).new(n, 0.0_f64)
        exp_conj64 = Slice(Float64).new(n, 0.0_f64)
        exp_mag64 = Slice(Float64).new(n // 2, 0.0_f64)
        SIMD::Complex.mul_f64(exp_mul64, a64, b64, backend: SIMD::Backend::Scalar)
        SIMD::Complex.mul_conj_f64(exp_conj64, a64, b64, backend: SIMD::Backend::Scalar)
        SIMD::Complex.magnitude_sq_f64(exp_mag64, a64, backend: SIMD::Backend::Scalar)

        backends.each do |bk|
          dst32 = Slice(Float32).new(n, -99.0_f32)
          SIMD::Complex.mul_f32(dst32, a32, b32, backend: bk)
          dst32.should eq(exp_mul32)

          SIMD::Complex.mul_conj_f32(dst32, a32, b32, backend: bk)
          dst32.should eq(exp_conj32)

          mag32 = Slice(Float32).new(n // 2, -99.0_f32)
          SIMD::Complex.magnitude_sq_f32(mag32, a32, backend: bk)
          mag32.should eq(exp_mag32)

          dst64 = Slice(Float64).new(n, -99.0_f64)
          SIMD::Complex.mul_f64(dst64, a64, b64, backend: bk)
          dst64.should eq(exp_mul64)

          SIMD::Complex.mul_conj_f64(dst64, a64, b64, backend: bk)
          dst64.should eq(exp_conj64)

          mag64 = Slice(Float64).new(n // 2, -99.0_f64)
          SIMD::Complex.magnitude_sq_f64(mag64, a64, backend: bk)
          mag64.should eq(exp_mag64)
        end
      end
    end

    it "agrees within FMA rounding tolerance on non-dyadic inputs" do
      n = 66
      a32 = Fixture.floats(n, 1)
      b32 = Fixture.floats(n, 73)
      exp_mul32 = Slice(Float32).new(n, 0.0_f32)
      exp_conj32 = Slice(Float32).new(n, 0.0_f32)
      exp_mag32 = Slice(Float32).new(n // 2, 0.0_f32)
      SIMD::Complex.mul_f32(exp_mul32, a32, b32, backend: SIMD::Backend::Scalar)
      SIMD::Complex.mul_conj_f32(exp_conj32, a32, b32, backend: SIMD::Backend::Scalar)
      SIMD::Complex.magnitude_sq_f32(exp_mag32, a32, backend: SIMD::Backend::Scalar)

      a64 = Slice(Float64).new(n) { |i| a32[i].to_f64 / 3.0_f64 }
      b64 = Slice(Float64).new(n) { |i| b32[i].to_f64 / 7.0_f64 }
      exp_mul64 = Slice(Float64).new(n, 0.0_f64)
      exp_conj64 = Slice(Float64).new(n, 0.0_f64)
      exp_mag64 = Slice(Float64).new(n // 2, 0.0_f64)
      SIMD::Complex.mul_f64(exp_mul64, a64, b64, backend: SIMD::Backend::Scalar)
      SIMD::Complex.mul_conj_f64(exp_conj64, a64, b64, backend: SIMD::Backend::Scalar)
      SIMD::Complex.magnitude_sq_f64(exp_mag64, a64, backend: SIMD::Backend::Scalar)

      active_complex_backends.each do |bk|
        dst32 = Slice(Float32).new(n, 0.0_f32)
        SIMD::Complex.mul_f32(dst32, a32, b32, backend: bk)
        n.times { |i| (dst32[i] - exp_mul32[i]).abs.should be <= 1e-5_f32 }

        SIMD::Complex.mul_conj_f32(dst32, a32, b32, backend: bk)
        n.times { |i| (dst32[i] - exp_conj32[i]).abs.should be <= 1e-5_f32 }

        mag32 = Slice(Float32).new(n // 2, 0.0_f32)
        SIMD::Complex.magnitude_sq_f32(mag32, a32, backend: bk)
        (n // 2).times { |i| f32_ulp_diff(mag32[i], exp_mag32[i]).should be <= 1_u32 }

        dst64 = Slice(Float64).new(n, 0.0_f64)
        SIMD::Complex.mul_f64(dst64, a64, b64, backend: bk)
        n.times { |i| (dst64[i] - exp_mul64[i]).abs.should be <= 1e-12_f64 }

        SIMD::Complex.mul_conj_f64(dst64, a64, b64, backend: bk)
        n.times { |i| (dst64[i] - exp_conj64[i]).abs.should be <= 1e-12_f64 }

        mag64 = Slice(Float64).new(n // 2, 0.0_f64)
        SIMD::Complex.magnitude_sq_f64(mag64, a64, backend: bk)
        (n // 2).times { |i| f64_ulp_diff(mag64[i], exp_mag64[i]).should be <= 1_u64 }
      end
    end
  end

  describe "special values (NaN, +/-Inf, +/-0.0)" do
    it "preserves NaN, +/-Inf, and +/-0.0 parity across all active backends" do
      a32 = Slice[
        0.0_f32, -0.0_f32,
        Float32::NAN, 1.0_f32,
        Float32::INFINITY, 0.0_f32,
        -Float32::INFINITY, 2.0_f32,
        1.5_f32, -2.5_f32,
        -0.0_f32, 0.0_f32,
        Float32::INFINITY, -Float32::INFINITY,
        2.0_f32, 3.0_f32,
      ]
      b32 = Slice[
        -0.0_f32, 0.0_f32,
        2.0_f32, 3.0_f32,
        1.0_f32, 0.0_f32,
        1.0_f32, 1.0_f32,
        Float32::NAN, 4.0_f32,
        0.0_f32, -0.0_f32,
        1.0_f32, 1.0_f32,
        -2.0_f32, 4.0_f32,
      ]
      exp_mul32 = Slice(Float32).new(a32.size, 0.0_f32)
      exp_conj32 = Slice(Float32).new(a32.size, 0.0_f32)
      exp_mag32 = Slice(Float32).new(a32.size // 2, 0.0_f32)
      SIMD::Complex.mul_f32(exp_mul32, a32, b32, backend: SIMD::Backend::Scalar)
      SIMD::Complex.mul_conj_f32(exp_conj32, a32, b32, backend: SIMD::Backend::Scalar)
      SIMD::Complex.magnitude_sq_f32(exp_mag32, a32, backend: SIMD::Backend::Scalar)

      active_complex_backends.each do |bk|
        dst32 = Slice(Float32).new(a32.size, 0.0_f32)
        SIMD::Complex.mul_f32(dst32, a32, b32, backend: bk)
        a32.size.times do |i|
          if exp_mul32[i].nan?
            dst32[i].nan?.should be_true
          else
            dst32[i].should eq(exp_mul32[i])
          end
        end

        SIMD::Complex.mul_conj_f32(dst32, a32, b32, backend: bk)
        a32.size.times do |i|
          if exp_conj32[i].nan?
            dst32[i].nan?.should be_true
          else
            dst32[i].should eq(exp_conj32[i])
          end
        end

        mag32 = Slice(Float32).new(a32.size // 2, 0.0_f32)
        SIMD::Complex.magnitude_sq_f32(mag32, a32, backend: bk)
        (a32.size // 2).times do |i|
          if exp_mag32[i].nan?
            mag32[i].nan?.should be_true
          else
            mag32[i].should eq(exp_mag32[i])
          end
        end
      end
    end
  end

  describe "explicit Backend::SSE2 isolation (R13)" do
    it "executes baseline SSE2 and matches scalar bit-for-bit on non-FMA arithmetic" do
      {% if flag?(:x86_64) %}
        if SIMD::CPU.supported?(SIMD::Backend::SSE2)
          a32 = Fixture.floats(34, 11)
          b32 = Fixture.floats(34, 29)
          dst32 = Slice(Float32).new(34, 0.0_f32)
          ref32 = Slice(Float32).new(34, 0.0_f32)
          SIMD::Complex.mul_f32(dst32, a32, b32, backend: SIMD::Backend::SSE2)
          SIMD::Complex.mul_f32(ref32, a32, b32, backend: SIMD::Backend::Scalar)
          dst32.should eq(ref32)

          SIMD::Complex.mul_conj_f32(dst32, a32, b32, backend: SIMD::Backend::SSE2)
          SIMD::Complex.mul_conj_f32(ref32, a32, b32, backend: SIMD::Backend::Scalar)
          dst32.should eq(ref32)

          a64 = Slice(Float64).new(18) { |i| a32[i].to_f64 }
          b64 = Slice(Float64).new(18) { |i| b32[i].to_f64 }
          dst64 = Slice(Float64).new(18, 0.0_f64)
          ref64 = Slice(Float64).new(18, 0.0_f64)
          SIMD::Complex.mul_f64(dst64, a64, b64, backend: SIMD::Backend::SSE2)
          SIMD::Complex.mul_f64(ref64, a64, b64, backend: SIMD::Backend::Scalar)
          dst64.should eq(ref64)

          SIMD::Complex.mul_conj_f64(dst64, a64, b64, backend: SIMD::Backend::SSE2)
          SIMD::Complex.mul_conj_f64(ref64, a64, b64, backend: SIMD::Backend::Scalar)
          dst64.should eq(ref64)
        end
      {% end %}
    end
  end

  describe "aliasing matrix" do
    it "allows exact in-place dst==a, dst==b, dst==a==b, and arbitrary a/b overlap on mul and mul_conj" do
      n = 34
      a0 = Slice(Float32).new(n) { |i| (((i * 5 + 1) % 13) - 6).to_f32 * 0.5_f32 }
      b0 = Slice(Float32).new(n) { |i| (((i * 9 + 2) % 11) - 5).to_f32 * 0.25_f32 }

      exp_mul = Slice(Float32).new(n, 0.0_f32)
      exp_sq = Slice(Float32).new(n, 0.0_f32)
      exp_conj = Slice(Float32).new(n, 0.0_f32)
      SIMD::Complex.mul_f32(exp_mul, a0, b0, backend: SIMD::Backend::Scalar)
      SIMD::Complex.mul_f32(exp_sq, a0, a0, backend: SIMD::Backend::Scalar)
      SIMD::Complex.mul_conj_f32(exp_conj, a0, b0, backend: SIMD::Backend::Scalar)

      active_complex_backends.each do |bk|
        # dst == a
        a_in = a0.dup
        SIMD::Complex.mul_f32(a_in, a_in, b0, backend: bk)
        a_in.should eq(exp_mul)

        # dst == b
        b_in = b0.dup
        SIMD::Complex.mul_f32(b_in, a0, b_in, backend: bk)
        b_in.should eq(exp_mul)

        # dst == a == b
        aa_in = a0.dup
        SIMD::Complex.mul_f32(aa_in, aa_in, aa_in, backend: bk)
        aa_in.should eq(exp_sq)

        # mul_conj dst == a
        ac_in = a0.dup
        SIMD::Complex.mul_conj_f32(ac_in, ac_in, b0, backend: bk)
        ac_in.should eq(exp_conj)

        # arbitrary a/b overlap (both read-only)
        buf = Slice(Float32).new(n + 4) { |i| ((i % 9) - 4).to_f32 * 0.5_f32 }
        sub_a = buf[0, n]
        sub_b = buf[2, n]
        dst_ov = Slice(Float32).new(n, 0.0_f32)
        ref_ov = Slice(Float32).new(n, 0.0_f32)
        SIMD::Complex.mul_f32(ref_ov, sub_a, sub_b, backend: SIMD::Backend::Scalar)
        SIMD::Complex.mul_f32(dst_ov, sub_a, sub_b, backend: bk)
        dst_ov.should eq(ref_ov)
      end
    end

    it "rejects partial dst overlap on mul/mul_conj and any overlap on magnitude_sq" do
      buf32 = Slice(Float32).new(24, 1.0_f32)
      expect_raises(ArgumentError, /overlap/) do
        SIMD::Complex.mul_f32(buf32[0, 16], buf32[2, 16], buf32[4, 16])
      end
      expect_raises(ArgumentError, /overlap/) do
        SIMD::Complex.mul_conj_f32(buf32[2, 16], buf32[0, 16], buf32[4, 16])
      end
      expect_raises(ArgumentError, /overlap/) do
        SIMD::Complex.magnitude_sq_f32(buf32[0, 8], buf32[0, 16])
      end
      expect_raises(ArgumentError, /overlap/) do
        SIMD::Complex.magnitude_sq_f32(buf32[4, 8], buf32[0, 16])
      end

      buf64 = Slice(Float64).new(24, 1.0_f64)
      expect_raises(ArgumentError, /overlap/) do
        SIMD::Complex.mul_f64(buf64[0, 16], buf64[2, 16], buf64[4, 16])
      end
      expect_raises(ArgumentError, /overlap/) do
        SIMD::Complex.magnitude_sq_f64(buf64[0, 8], buf64[0, 16])
      end
    end
  end

  describe "R16 validation order" do
    it "checks size < 0 before odd? and length mismatch" do
      neg = Slice(Float32).new(Pointer(Float32).null, -1)
      odd = Slice(Float32).new(3, 1.0_f32)
      expect_raises(ArgumentError, /non-negative/) { SIMD::Complex.mul_f32(neg, odd, odd) }
      expect_raises(ArgumentError, /non-negative/) { SIMD::Complex.magnitude_sq_f32(neg, odd) }
      expect_raises(ArgumentError, /non-negative/) { SIMD::Complex.magnitude_sq_f32(odd, neg) }
    end

    it "checks odd? BEFORE dst.size != a.size // 2 on magnitude_sq" do
      odd_a32 = Slice(Float32).new(5, 1.0_f32)
      wrong_dst32 = Slice(Float32).new(99, 0.0_f32)
      expect_raises(ArgumentError, /even length/) { SIMD::Complex.magnitude_sq_f32(wrong_dst32, odd_a32) }

      odd_a64 = Slice(Float64).new(5, 1.0_f64)
      wrong_dst64 = Slice(Float64).new(99, 0.0_f64)
      expect_raises(ArgumentError, /even length/) { SIMD::Complex.magnitude_sq_f64(wrong_dst64, odd_a64) }

      expect_raises(ArgumentError, /even length/) { SIMD::Complex.mul_f32(odd_a32, odd_a32, odd_a32) }
      expect_raises(ArgumentError, /even length/) { SIMD::Complex.mul_conj_f64(odd_a64, odd_a64, odd_a64) }
    end

    it "rejects length mismatch, read-only dst, and invalid backend" do
      a = Slice(Float32).new(8, 1.0_f32)
      b = Slice(Float32).new(6, 1.0_f32)
      dst = Slice(Float32).new(8, 0.0_f32)
      ro_dst = Slice(Float32).new(dst.to_unsafe, dst.size, read_only: true)
      invalid_backend = {% if flag?(:x86_64) %} SIMD::Backend::NEON {% else %} SIMD::Backend::AVX2 {% end %}

      expect_raises(ArgumentError, /mismatch/) { SIMD::Complex.mul_f32(dst, a, b) }
      expect_raises(ArgumentError, /mismatch/) { SIMD::Complex.magnitude_sq_f32(dst, a) }
      expect_raises(ArgumentError, /read-only/) { SIMD::Complex.mul_f32(ro_dst, a, a) }
      expect_raises(ArgumentError, /read-only/) { SIMD::Complex.magnitude_sq_f32(ro_dst[0, 4], a) }
      expect_raises(ArgumentError) { SIMD::Complex.mul_f32(Slice(Float32).empty, Slice(Float32).empty, Slice(Float32).empty, backend: invalid_backend) }
      expect_raises(ArgumentError) { SIMD::Complex.magnitude_sq_f64(Slice(Float64).empty, Slice(Float64).empty, backend: invalid_backend) }
    end
  end
end
