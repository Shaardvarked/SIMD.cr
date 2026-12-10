require "./spec_helper"
require "./support/guard_page"

# Auto and every explicit backend this CPU accepts, SSE41, AVX512 and SVE
# included: an explicit backend runs the best kernel at or below its tier, at
# every length (docs/PLAN.md D4).
private def active_half_float_backends : Array(SIMD::Backend)
  [SIMD::Backend::Auto] + explicit_backends
end

private def half_guard_slice(ptr : UInt8*, n : Int32, at_end : Bool, type : T.class) : Slice(T) forall T
  bytes = n * sizeof(T)
  Slice(T).new((at_end ? ptr - bytes : ptr).as(Pointer(T)), n)
end

# Three buffers that each start right after (at_end false) or end right
# before (at_end true) an inaccessible page.
private def with_half_guards(& : UInt8*, UInt8*, UInt8*, Bool ->)
  SIMDTestSupport.with_guarded_start do |p1|
    SIMDTestSupport.with_guarded_start do |p2|
      SIMDTestSupport.with_guarded_start do |p3|
        yield p1, p2, p3, false
      end
    end
  end
  SIMDTestSupport.with_guarded_end do |p1|
    SIMDTestSupport.with_guarded_end do |p2|
      SIMDTestSupport.with_guarded_end do |p3|
        yield p1, p2, p3, true
      end
    end
  end
end

private def assert_f32_bits_equal(actual : Float32, expected : Float32, context : String = "")
  a_bits = actual.unsafe_as(UInt32)
  e_bits = expected.unsafe_as(UInt32)
  if actual.nan? && expected.nan?
    # Both NaN: verify quiet NaN bit is set (bit 22) and sign preserved.
    (a_bits & 0x0040_0000_u32).should eq(0x0040_0000_u32), "#{context}: expected quiet NaN, got 0x#{a_bits.to_s(16)}"
  else
    a_bits.should eq(e_bits), "#{context}: expected 0x#{e_bits.to_s(16)}, got 0x#{a_bits.to_s(16)}"
  end
end

private def assert_f32_close(actual : Float32, expected : Float32, rel_tol : Float32 = 1e-4_f32, abs_tol : Float32 = 1e-4_f32, context : String = "")
  if expected.nan?
    actual.nan?.should be_true, "#{context}: expected NaN, got #{actual}"
  elsif expected.infinite?
    actual.should eq(expected), "#{context}: expected #{expected}, got #{actual}"
  else
    diff = (actual - expected).abs
    limit = abs_tol + rel_tol * expected.abs
    (diff <= limit).should be_true, "#{context}: expected #{expected}, got #{actual} (diff=#{diff}, limit=#{limit})"
  end
end

describe SIMD::FP16 do
  it "matches scalar oracle bit-for-bit across all 65,536 binary16 patterns (including all 2,046 subnormals)" do
    all_u16 = Slice(UInt16).new(65536) { |i| i.to_u16 }
    expected_f32 = Slice(Float32).new(65536, 0.0_f32)
    SIMD::FP16.to_f32(expected_f32, all_u16, backend: SIMD::Backend::Scalar)

    # Spot-check key IEEE 754 binary16 values (subnormal e = 113_u32).
    SIMD::FP16.to_f32_scalar(0x0000_u16).unsafe_as(UInt32).should eq(0x0000_0000_u32) # +0.0
    SIMD::FP16.to_f32_scalar(0x8000_u16).unsafe_as(UInt32).should eq(0x8000_0000_u32) # -0.0
    SIMD::FP16.to_f32_scalar(0x0001_u16).unsafe_as(UInt32).should eq(0x3380_0000_u32) # 2^-24 (smallest +subnormal)
    SIMD::FP16.to_f32_scalar(0x8001_u16).unsafe_as(UInt32).should eq(0xB380_0000_u32) # -2^-24
    SIMD::FP16.to_f32_scalar(0x03FF_u16).unsafe_as(UInt32).should eq(0x387F_C000_u32) # largest +subnormal
    SIMD::FP16.to_f32_scalar(0x0400_u16).unsafe_as(UInt32).should eq(0x3880_0000_u32) # 2^-14 (smallest +normal)
    SIMD::FP16.to_f32_scalar(0x3C00_u16).should eq(1.0_f32)
    SIMD::FP16.to_f32_scalar(0xBC00_u16).should eq(-1.0_f32)
    SIMD::FP16.to_f32_scalar(0x7BFF_u16).should eq(65504.0_f32)
    SIMD::FP16.to_f32_scalar(0x7C00_u16).should eq(Float32::INFINITY)
    SIMD::FP16.to_f32_scalar(0xFC00_u16).should eq(-Float32::INFINITY)
    SIMD::FP16.to_f32_scalar(0x7E00_u16).nan?.should be_true

    active_half_float_backends.each do |backend|
      got_f32 = Slice(Float32).new(65536, 0.0_f32)
      SIMD::FP16.to_f32(got_f32, all_u16, backend: backend)
      65536.times do |i|
        assert_f32_bits_equal(got_f32[i], expected_f32[i], "FP16.to_f32 backend=#{backend} h=0x#{i.to_s(16)}")
      end

      # Round-trip F32 -> FP16 across all 65,536 values.
      rt_u16 = Slice(UInt16).new(65536, 0_u16)
      SIMD::FP16.from_f32(rt_u16, got_f32, backend: backend)
      65536.times do |i|
        h = i.to_u16
        if (h & 0x7FFF_u16) > 0x7C00_u16
          # NaN: must remain a quiet NaN (exp=31, quiet bit set).
          (rt_u16[i] & 0x7E00_u16).should eq(0x7E00_u16), "FP16 round-trip NaN backend=#{backend} h=0x#{i.to_s(16)}"
        else
          rt_u16[i].should eq(h), "FP16 round-trip backend=#{backend} h=0x#{i.to_s(16)}"
        end
      end
    end
  end

  it "handles IEEE 754 F32 -> FP16 RNE tie-breaking, subnormal boundaries, overflow, and NaNs identically across backends" do
    test_cases = [
      {0x0000_0000_u32, 0x0000_u16}, # +0.0
      {0x8000_0000_u32, 0x8000_u16}, # -0.0
      {0x3300_0000_u32, 0x0000_u16}, # exact 0.5 * 2^-24 -> rounds to even (0x0000)
      {0x3300_0001_u32, 0x0001_u16}, # strictly > 0.5 * 2^-24 -> rounds up to 0x0001
      {0xB300_0000_u32, 0x8000_u16}, # -0.5 * 2^-24 -> -0.0
      {0xB300_0001_u32, 0x8001_u16}, # < -0.5 * 2^-24 -> -2^-24
      {0x3380_0000_u32, 0x0001_u16}, # exact 2^-24
      {0x33C0_0000_u32, 0x0002_u16}, # 1.5 * 2^-24 -> tie to even (0x0002)
      {0x3420_0000_u32, 0x0002_u16}, # 2.5 * 2^-24 -> tie to even (0x0002)
      {0x3460_0000_u32, 0x0004_u16}, # 3.5 * 2^-24 -> tie to even (0x0004)
      {0x387F_E000_u32, 0x0400_u16}, # subnormal rounding up into smallest normal 0x0400
      {0x387F_DFFF_u32, 0x03FF_u16}, # largest value staying subnormal 0x03FF
      {0x387F_F000_u32, 0x0400_u16}, # subnormal-to-normal carry
      {0x3F80_1000_u32, 0x3C00_u16}, # 1.0 + 0.5 ULP (even mantissa 0) -> rounds to even 0x3C00
      {0x3F80_3000_u32, 0x3C02_u16}, # 1.0 + 1.5 ULP (odd mantissa 1) -> rounds to even 0x3C02
      {0x477F_E000_u32, 0x7BFF_u16}, # max finite FP16 (65504.0)
      {0x477F_F000_u32, 0x7C00_u16}, # 65520.0 -> tie rounds to +Inf (0x7C00)
      {0xC77F_F000_u32, 0xFC00_u16}, # -65520.0 -> tie rounds to -Inf (0xFC00)
      {0x7F80_0000_u32, 0x7C00_u16}, # +Inf
      {0xFF80_0000_u32, 0xFC00_u16}, # -Inf
      {0x7FC0_0000_u32, 0x7E00_u16}, # quiet NaN
      {0x7F80_0001_u32, 0x7E00_u16}, # signaling NaN -> quiet NaN
      {0x0000_0001_u32, 0x0000_u16}, # tiny F32 subnormal -> +0.0
      {0x8000_0001_u32, 0x8000_u16}, # tiny -F32 subnormal -> -0.0
    ]

    # Pad to >= 32 elements so AVX-512 (16), AVX2 (8), F16C-128 (4), and NEON (8) loops all execute.
    padded_len = 48
    src = Slice(Float32).new(padded_len) { |i| test_cases[i % test_cases.size][0].unsafe_as(Float32) }
    expected = Slice(UInt16).new(padded_len) { |i| test_cases[i % test_cases.size][1] }

    active_half_float_backends.each do |backend|
      dst = Slice(UInt16).new(padded_len, 0_u16)
      SIMD::FP16.from_f32(dst, src, backend: backend)
      padded_len.times do |i|
        if src[i].nan?
          (dst[i] & 0x7E00_u16).should eq(0x7E00_u16), "FP16.from_f32 NaN backend=#{backend} i=#{i}"
        else
          dst[i].should eq(expected[i]), "FP16.from_f32 backend=#{backend} i=#{i} in=0x#{src[i].unsafe_as(UInt32).to_s(16)}"
        end
      end
    end
  end

  it "matches scalar at sizes 0..68, 127..129, 143, 257, 300, 600 and 1,100 for to_f32, from_f32, dot_f32, and l2_squared_f32" do
    lengths = (0..68).to_a + [127, 128, 129, 143, 257, 300, 600, 1100]
    max_n = 1100
    f_a = Slice(Float32).new(max_n) { |i| (((i * 37 + 11) % 211) - 105).to_f32 / 16.0_f32 }
    f_b = Slice(Float32).new(max_n) { |i| (((i * 53 + 7) % 199) - 99).to_f32 / 16.0_f32 }
    h_a = Slice(UInt16).new(max_n, 0_u16)
    h_b = Slice(UInt16).new(max_n, 0_u16)
    SIMD::FP16.from_f32(h_a, f_a, backend: SIMD::Backend::Scalar)
    SIMD::FP16.from_f32(h_b, f_b, backend: SIMD::Backend::Scalar)

    lengths.each do |n|
      sa = h_a[0, n]
      sb = h_b[0, n]
      sfa = f_a[0, n]

      ref_f32 = Slice(Float32).new(n, 0.0_f32)
      ref_u16 = Slice(UInt16).new(n, 0_u16)
      SIMD::FP16.to_f32(ref_f32, sa, backend: SIMD::Backend::Scalar)
      SIMD::FP16.from_f32(ref_u16, sfa, backend: SIMD::Backend::Scalar)
      ref_dot = SIMD::FP16.dot_f32(sa, sb, backend: SIMD::Backend::Scalar)
      ref_l2 = SIMD::FP16.l2_squared_f32(sa, sb, backend: SIMD::Backend::Scalar)

      if n == 0
        ref_dot.should eq(0.0_f32)
        ref_l2.should eq(0.0_f32)
      end

      active_half_float_backends.each do |backend|
        got_f32 = Slice(Float32).new(n, 0.0_f32)
        got_u16 = Slice(UInt16).new(n, 0_u16)
        SIMD::FP16.to_f32(got_f32, sa, backend: backend)
        SIMD::FP16.from_f32(got_u16, sfa, backend: backend)
        got_f32.should eq(ref_f32)
        got_u16.should eq(ref_u16)

        got_dot = SIMD::FP16.dot_f32(sa, sb, backend: backend)
        got_l2 = SIMD::FP16.l2_squared_f32(sa, sb, backend: backend)
        if n == 0
          got_dot.unsafe_as(UInt32).should eq(0_u32)
          got_l2.unsafe_as(UInt32).should eq(0_u32)
        else
          assert_f32_close(got_dot, ref_dot, 1e-4_f32, 1e-4_f32, "FP16.dot_f32 n=#{n} backend=#{backend}")
          assert_f32_close(got_l2, ref_l2, 1e-4_f32, 1e-4_f32, "FP16.l2_squared_f32 n=#{n} backend=#{backend}")
        end
      end
    end
  end

  it "propagates NaN, ±Inf, and ±0.0 in FP16 dot_f32 and l2_squared_f32" do
    n = 35
    active_half_float_backends.each do |backend|
      # All zeros (including -0.0)
      z_a = Slice(UInt16).new(n) { |i| i.even? ? 0x0000_u16 : 0x8000_u16 }
      z_b = Slice(UInt16).new(n, 0x3C00_u16) # 1.0
      SIMD::FP16.dot_f32(z_a, z_b, backend: backend).should eq(0.0_f32)

      # +Inf propagation
      inf_a = Slice(UInt16).new(n, 0x3C00_u16)
      inf_a[17] = 0x7C00_u16
      SIMD::FP16.dot_f32(inf_a, z_b, backend: backend).should eq(Float32::INFINITY)
      SIMD::FP16.l2_squared_f32(inf_a, z_b, backend: backend).should eq(Float32::INFINITY)

      # NaN propagation
      nan_a = Slice(UInt16).new(n, 0x3C00_u16)
      nan_a[19] = 0x7E00_u16
      SIMD::FP16.dot_f32(nan_a, z_b, backend: backend).nan?.should be_true
      SIMD::FP16.l2_squared_f32(nan_a, z_b, backend: backend).nan?.should be_true
    end
  end

  it "propagates NaN from each accumulator of the long dot_f32 and l2_squared_f32 loops" do
    # At 300 elements NEON's multi-accumulator loops cover the first 288, a
    # 16-byte loop the next 8 and the scalar tail the last 4; at 1,100 the
    # x86 kernels' four-block loops run too. Positions 0 to 28 in steps of 4
    # and 32 to 96 land in every accumulator of those loops, n - 10 in the
    # kernels' last blocks and n - 2 in the scalar tail.
    {300, 1100}.each do |n|
      ones = Slice(UInt16).new(n, 0x3C00_u16)
      [0, 4, 8, 12, 16, 20, 24, 28, 32, 48, 64, 96, n - 10, n - 2].each do |pos|
        a = Slice(UInt16).new(n, 0x3C00_u16)
        a[pos] = 0x7E00_u16
        active_half_float_backends.each do |backend|
          SIMD::FP16.dot_f32(a, ones, backend: backend).nan?.should be_true, "FP16.dot_f32 n=#{n} NaN at #{pos} backend=#{backend}"
          SIMD::FP16.l2_squared_f32(a, ones, backend: backend).nan?.should be_true, "FP16.l2_squared_f32 n=#{n} NaN at #{pos} backend=#{backend}"
        end
      end
    end
  end

  it "validates FP16 methods before any write (negative length, mismatch, read-only, overlap, invalid backend)" do
    f_buf = Slice(Float32).new(16, 1.0_f32)
    h_buf = Slice(UInt16).new(16, 0x3C00_u16)
    neg_f = Slice(Float32).new(f_buf.to_unsafe, -1)
    neg_h = Slice(UInt16).new(h_buf.to_unsafe, -1)
    ro_f = Slice(Float32).new(f_buf.to_unsafe, 16, read_only: true)
    ro_h = Slice(UInt16).new(h_buf.to_unsafe, 16, read_only: true)
    bad_backend = SIMD::Backend.new(99)

    # Invalid backend checked even on empty slices
    expect_raises(ArgumentError) { SIMD::FP16.to_f32(Slice(Float32).empty, Slice(UInt16).empty, backend: bad_backend) }
    expect_raises(ArgumentError) { SIMD::FP16.from_f32(Slice(UInt16).empty, Slice(Float32).empty, backend: bad_backend) }
    expect_raises(ArgumentError) { SIMD::FP16.dot_f32(Slice(UInt16).empty, Slice(UInt16).empty, backend: bad_backend) }
    expect_raises(ArgumentError) { SIMD::FP16.l2_squared_f32(Slice(UInt16).empty, Slice(UInt16).empty, backend: bad_backend) }

    # Negative length checked before mismatch/empty
    expect_raises(ArgumentError, /non-negative/) { SIMD::FP16.to_f32(neg_f, neg_h) }
    expect_raises(ArgumentError, /non-negative/) { SIMD::FP16.from_f32(neg_h, neg_f) }
    expect_raises(ArgumentError, /non-negative/) { SIMD::FP16.dot_f32(neg_h, neg_h) }
    expect_raises(ArgumentError, /non-negative/) { SIMD::FP16.l2_squared_f32(neg_h, neg_h) }

    # Length mismatch
    expect_raises(ArgumentError, /mismatch/) { SIMD::FP16.to_f32(f_buf[0, 8], h_buf[0, 16]) }
    expect_raises(ArgumentError, /mismatch/) { SIMD::FP16.from_f32(h_buf[0, 8], f_buf[0, 16]) }
    expect_raises(ArgumentError, /mismatch/) { SIMD::FP16.dot_f32(h_buf[0, 8], h_buf[0, 16]) }
    expect_raises(ArgumentError, /mismatch/) { SIMD::FP16.l2_squared_f32(h_buf[0, 8], h_buf[0, 16]) }

    # Read-only destination
    expect_raises(ArgumentError, /read-only/) { SIMD::FP16.to_f32(ro_f, h_buf) }
    expect_raises(ArgumentError, /read-only/) { SIMD::FP16.from_f32(ro_h, f_buf) }

    # Byte overlap (exact and partial) rejected on conversions
    raw = Bytes.new(64, 0_u8)
    ov_f = Slice(Float32).new(raw.to_unsafe.as(Pointer(Float32)), 8)
    ov_h_exact = Slice(UInt16).new(raw.to_unsafe.as(Pointer(UInt16)), 8)
    ov_h_partial = Slice(UInt16).new((raw.to_unsafe + 16).as(Pointer(UInt16)), 8)
    expect_raises(ArgumentError, /overlapping/) { SIMD::FP16.to_f32(ov_f, ov_h_exact) }
    expect_raises(ArgumentError, /overlapping/) { SIMD::FP16.to_f32(ov_f, ov_h_partial) }
    expect_raises(ArgumentError, /overlapping/) { SIMD::FP16.from_f32(ov_h_exact, ov_f) }
    expect_raises(ArgumentError, /overlapping/) { SIMD::FP16.from_f32(ov_h_partial, ov_f) }
  end
end

describe SIMD::BF16 do
  it "matches scalar oracle bit-for-bit across all 65,536 BFloat16 patterns for to_f32" do
    all_u16 = Slice(UInt16).new(65536) { |i| i.to_u16 }
    expected_f32 = Slice(Float32).new(65536, 0.0_f32)
    SIMD::BF16.to_f32(expected_f32, all_u16, backend: SIMD::Backend::Scalar)

    active_half_float_backends.each do |backend|
      got_f32 = Slice(Float32).new(65536, 0.0_f32)
      SIMD::BF16.to_f32(got_f32, all_u16, backend: backend)
      65536.times do |i|
        got_f32[i].unsafe_as(UInt32).should eq(expected_f32[i].unsafe_as(UInt32)), "BF16.to_f32 backend=#{backend} h=0x#{i.to_s(16)}"
      end
    end
  end

  it "enforces hardware-aligned FTZ on F32 subnormals, RNE ties, overflow, and NaN quieting across all backends" do
    test_cases = [
      {0x0000_0000_u32, 0x0000_u16}, # +0.0
      {0x8000_0000_u32, 0x8000_u16}, # -0.0
      {0x0000_0001_u32, 0x0000_u16}, # smallest +F32 subnormal -> FTZ +0.0
      {0x8000_0001_u32, 0x8000_u16}, # smallest -F32 subnormal -> FTZ -0.0
      {0x007F_FFFF_u32, 0x0000_u16}, # largest +F32 subnormal -> FTZ +0.0 (NOT 0x0080!)
      {0x807F_FFFF_u32, 0x8000_u16}, # largest -F32 subnormal -> FTZ -0.0 (NOT 0x8080!)
      {0x0040_0000_u32, 0x0000_u16}, # mid +F32 subnormal -> FTZ +0.0
      {0x8040_0000_u32, 0x8000_u16}, # mid -F32 subnormal -> FTZ -0.0
      {0x0080_0000_u32, 0x0080_u16}, # smallest +F32 normal -> preserved 0x0080
      {0x8080_0000_u32, 0x8080_u16}, # smallest -F32 normal -> preserved 0x8080
      {0x3F80_0000_u32, 0x3F80_u16}, # +1.0
      {0xBF80_0000_u32, 0xBF80_u16}, # -1.0
      {0x3F80_8000_u32, 0x3F80_u16}, # tie to even (0x3F80 is even) -> 0x3F80
      {0x3F80_8001_u32, 0x3F81_u16}, # strictly above tie -> 0x3F81
      {0x3F81_8000_u32, 0x3F82_u16}, # tie to even (0x3F81 is odd) -> 0x3F82
      {0x3F81_7FFF_u32, 0x3F81_u16}, # strictly below tie -> 0x3F81
      {0x7F7F_7FFF_u32, 0x7F7F_u16}, # max finite BF16
      {0x7F7F_8000_u32, 0x7F80_u16}, # tie above max finite -> +Inf
      {0xFF7F_8000_u32, 0xFF80_u16}, # tie below -max finite -> -Inf
      {0x7F80_0000_u32, 0x7F80_u16}, # +Inf
      {0xFF80_0000_u32, 0xFF80_u16}, # -Inf
      {0x7FC0_0000_u32, 0x7FC0_u16}, # quiet NaN
      {0x7F80_0001_u32, 0x7FC0_u16}, # signaling NaN -> quiet bit set
      {0x7F81_0000_u32, 0x7FC1_u16}, # signaling NaN with high payload -> quiet bit set
      {0xFF81_0000_u32, 0xFFC1_u16}, # negative signaling NaN -> sign preserved + quiet bit set
    ]

    padded_len = 64
    src = Slice(Float32).new(padded_len) { |i| test_cases[i % test_cases.size][0].unsafe_as(Float32) }
    expected = Slice(UInt16).new(padded_len) { |i| test_cases[i % test_cases.size][1] }

    active_half_float_backends.each do |backend|
      dst = Slice(UInt16).new(padded_len, 0_u16)
      SIMD::BF16.from_f32(dst, src, backend: backend)
      padded_len.times do |i|
        dst[i].should eq(expected[i]), "BF16.from_f32 backend=#{backend} i=#{i} in=0x#{src[i].unsafe_as(UInt32).to_s(16)}"
      end
    end
  end

  it "enforces hardware-aligned DAZ on BF16 subnormal inputs in dot_f32 across all backends" do
    # 35 elements: indices 0..31 run in the vector body of every kernel (32 lanes for
    # AVX-512BF16, 8 for AVX2/NEON, 4 for SSE2) and 32..34 in the scalar tail.
    n = 35
    a = Slice(UInt16).new(n, 0x3F80_u16) # 1.0
    b = Slice(UInt16).new(n, 0x3F80_u16) # 1.0
    # Each BF16 subnormal is paired with a huge normal of the same sign, so without DAZ
    # every product is a positive O(1) value and no two contributions can cancel.
    a[0] = 0x007F_u16  # +subnormal
    b[0] = 0x7F00_u16  # +2^127      -> +1.984375 without DAZ
    a[15] = 0x807F_u16 # -subnormal
    b[15] = 0xFF00_u16 # -2^127      -> +1.984375 without DAZ
    a[20] = 0x0040_u16 # +subnormal
    b[20] = 0x7F00_u16 # +2^127      -> +1.0 without DAZ
    a[33] = 0x0040_u16 # tail
    b[33] = 0x7F00_u16

    # With DAZ the four subnormal lanes contribute 0.0, leaving 31 lanes of 1.0 * 1.0.
    expected = 31.0_f32
    active_half_float_backends.each do |backend|
      got = SIMD::BF16.dot_f32(a, b, backend: backend)
      got.should eq(expected), "BF16.dot_f32 DAZ backend=#{backend}"
    end
  end

  it "keeps subnormal products in the scalar oracle and allows native BF16 dot instructions to flush them" do
    # 0x0080 (2^-126) * 0x3F00 (0.5) = 2^-127, a subnormal product. Index 0 of 32 lanes is in
    # every kernel's vector body. IEEE F32 accumulation keeps it; vdpbf16ps and bfdot flush it.
    n = 32
    a = Slice(UInt16).new(n, 0_u16)
    b = Slice(UInt16).new(n, 0_u16)
    a[0] = 0x0080_u16
    b[0] = 0x3F00_u16
    exact = 0x0040_0000_u32 # 2^-127
    SIMD::BF16.dot_f32(a, b, backend: SIMD::Backend::Scalar).unsafe_as(UInt32).should eq(exact)
    active_half_float_backends.each do |backend|
      bits = SIMD::BF16.dot_f32(a, b, backend: backend).unsafe_as(UInt32)
      [exact, 0x0000_0000_u32, 0x8000_0000_u32].should contain(bits), "BF16.dot_f32 subnormal product backend=#{backend} got=0x#{bits.to_s(16)}"
    end
  end

  it "matches scalar at sizes 0..68, 127..129, 143, 257, 300, 600 and 1,100 for to_f32, from_f32, dot_f32, and l2_squared_f32" do
    lengths = (0..68).to_a + [127, 128, 129, 143, 257, 300, 600, 1100]
    max_n = 1100
    f_a = Slice(Float32).new(max_n) { |i| (((i * 29 + 5) % 193) - 96).to_f32 / 8.0_f32 }
    f_b = Slice(Float32).new(max_n) { |i| (((i * 41 + 13) % 181) - 90).to_f32 / 8.0_f32 }
    b_a = Slice(UInt16).new(max_n, 0_u16)
    b_b = Slice(UInt16).new(max_n, 0_u16)
    SIMD::BF16.from_f32(b_a, f_a, backend: SIMD::Backend::Scalar)
    SIMD::BF16.from_f32(b_b, f_b, backend: SIMD::Backend::Scalar)

    lengths.each do |n|
      sa = b_a[0, n]
      sb = b_b[0, n]
      sfa = f_a[0, n]

      ref_f32 = Slice(Float32).new(n, 0.0_f32)
      ref_u16 = Slice(UInt16).new(n, 0_u16)
      SIMD::BF16.to_f32(ref_f32, sa, backend: SIMD::Backend::Scalar)
      SIMD::BF16.from_f32(ref_u16, sfa, backend: SIMD::Backend::Scalar)
      ref_dot = SIMD::BF16.dot_f32(sa, sb, backend: SIMD::Backend::Scalar)
      ref_l2 = SIMD::BF16.l2_squared_f32(sa, sb, backend: SIMD::Backend::Scalar)

      active_half_float_backends.each do |backend|
        got_f32 = Slice(Float32).new(n, 0.0_f32)
        got_u16 = Slice(UInt16).new(n, 0_u16)
        SIMD::BF16.to_f32(got_f32, sa, backend: backend)
        SIMD::BF16.from_f32(got_u16, sfa, backend: backend)
        got_f32.should eq(ref_f32)
        got_u16.should eq(ref_u16)

        got_dot = SIMD::BF16.dot_f32(sa, sb, backend: backend)
        got_l2 = SIMD::BF16.l2_squared_f32(sa, sb, backend: backend)
        if n == 0
          got_dot.unsafe_as(UInt32).should eq(0_u32)
          got_l2.unsafe_as(UInt32).should eq(0_u32)
        else
          assert_f32_close(got_dot, ref_dot, 1e-4_f32, 1e-4_f32, "BF16.dot_f32 n=#{n} backend=#{backend}")
          assert_f32_close(got_l2, ref_l2, 1e-4_f32, 1e-4_f32, "BF16.l2_squared_f32 n=#{n} backend=#{backend}")
        end
      end
    end
  end

  it "propagates NaN, ±Inf, and ±0.0 in BF16 dot_f32 and l2_squared_f32" do
    n = 35
    active_half_float_backends.each do |backend|
      z_a = Slice(UInt16).new(n) { |i| i.even? ? 0x0000_u16 : 0x8000_u16 }
      z_b = Slice(UInt16).new(n, 0x3F80_u16) # 1.0
      SIMD::BF16.dot_f32(z_a, z_b, backend: backend).should eq(0.0_f32)

      inf_a = Slice(UInt16).new(n, 0x3F80_u16)
      inf_a[17] = 0x7F80_u16
      SIMD::BF16.dot_f32(inf_a, z_b, backend: backend).should eq(Float32::INFINITY)
      SIMD::BF16.l2_squared_f32(inf_a, z_b, backend: backend).should eq(Float32::INFINITY)

      nan_a = Slice(UInt16).new(n, 0x3F80_u16)
      nan_a[19] = 0x7FC0_u16
      SIMD::BF16.dot_f32(nan_a, z_b, backend: backend).nan?.should be_true
      SIMD::BF16.l2_squared_f32(nan_a, z_b, backend: backend).nan?.should be_true
    end
  end

  it "propagates NaN from each accumulator of the long dot_f32 and l2_squared_f32 loops" do
    # As for FP16: at 300 and 1,100 elements positions 0 to 28 in steps of 4
    # and 32 to 96 land in every accumulator of the multi-accumulator loops,
    # n - 10 in the kernels' last blocks and n - 2 in the scalar tail.
    {300, 1100}.each do |n|
      ones = Slice(UInt16).new(n, 0x3F80_u16)
      [0, 4, 8, 12, 16, 20, 24, 28, 32, 48, 64, 96, n - 10, n - 2].each do |pos|
        a = Slice(UInt16).new(n, 0x3F80_u16)
        a[pos] = 0x7FC0_u16
        active_half_float_backends.each do |backend|
          SIMD::BF16.dot_f32(a, ones, backend: backend).nan?.should be_true, "BF16.dot_f32 n=#{n} NaN at #{pos} backend=#{backend}"
          SIMD::BF16.l2_squared_f32(a, ones, backend: backend).nan?.should be_true, "BF16.l2_squared_f32 n=#{n} NaN at #{pos} backend=#{backend}"
        end
      end
    end
  end

  it "flushes BF16 subnormal inputs in each accumulator of the long dot_f32 loops" do
    # Each subnormal is paired with +2^127, so a lane that kept it would add
    # 1.984375 rather than 0.0 (see the 35-element case above).
    {300, 1100}.each do |n|
      a = Slice(UInt16).new(n, 0x3F80_u16)
      b = Slice(UInt16).new(n, 0x3F80_u16)
      positions = [0, 4, 8, 12, 16, 20, 24, 28, 32, 48, 64, 96, n - 10, n - 2]
      positions.each do |pos|
        a[pos] = 0x007F_u16
        b[pos] = 0x7F00_u16
      end
      expected = (n - positions.size).to_f32
      active_half_float_backends.each do |backend|
        SIMD::BF16.dot_f32(a, b, backend: backend).should eq(expected), "BF16.dot_f32 DAZ n=#{n} backend=#{backend}"
      end
    end
  end

  it "validates BF16 methods before any write (negative length, mismatch, read-only, overlap, invalid backend)" do
    f_buf = Slice(Float32).new(16, 1.0_f32)
    b_buf = Slice(UInt16).new(16, 0x3F80_u16)
    neg_f = Slice(Float32).new(f_buf.to_unsafe, -1)
    neg_b = Slice(UInt16).new(b_buf.to_unsafe, -1)
    ro_f = Slice(Float32).new(f_buf.to_unsafe, 16, read_only: true)
    ro_b = Slice(UInt16).new(b_buf.to_unsafe, 16, read_only: true)
    bad_backend = SIMD::Backend.new(99)

    expect_raises(ArgumentError) { SIMD::BF16.to_f32(Slice(Float32).empty, Slice(UInt16).empty, backend: bad_backend) }
    expect_raises(ArgumentError) { SIMD::BF16.from_f32(Slice(UInt16).empty, Slice(Float32).empty, backend: bad_backend) }
    expect_raises(ArgumentError) { SIMD::BF16.dot_f32(Slice(UInt16).empty, Slice(UInt16).empty, backend: bad_backend) }
    expect_raises(ArgumentError) { SIMD::BF16.l2_squared_f32(Slice(UInt16).empty, Slice(UInt16).empty, backend: bad_backend) }

    expect_raises(ArgumentError, /non-negative/) { SIMD::BF16.to_f32(neg_f, neg_b) }
    expect_raises(ArgumentError, /non-negative/) { SIMD::BF16.from_f32(neg_b, neg_f) }
    expect_raises(ArgumentError, /non-negative/) { SIMD::BF16.dot_f32(neg_b, neg_b) }
    expect_raises(ArgumentError, /non-negative/) { SIMD::BF16.l2_squared_f32(neg_b, neg_b) }

    expect_raises(ArgumentError, /mismatch/) { SIMD::BF16.to_f32(f_buf[0, 8], b_buf[0, 16]) }
    expect_raises(ArgumentError, /mismatch/) { SIMD::BF16.from_f32(b_buf[0, 8], f_buf[0, 16]) }
    expect_raises(ArgumentError, /mismatch/) { SIMD::BF16.dot_f32(b_buf[0, 8], b_buf[0, 16]) }
    expect_raises(ArgumentError, /mismatch/) { SIMD::BF16.l2_squared_f32(b_buf[0, 8], b_buf[0, 16]) }

    expect_raises(ArgumentError, /read-only/) { SIMD::BF16.to_f32(ro_f, b_buf) }
    expect_raises(ArgumentError, /read-only/) { SIMD::BF16.from_f32(ro_b, f_buf) }

    raw = Bytes.new(64, 0_u8)
    ov_f = Slice(Float32).new(raw.to_unsafe.as(Pointer(Float32)), 8)
    ov_b_exact = Slice(UInt16).new(raw.to_unsafe.as(Pointer(UInt16)), 8)
    ov_b_partial = Slice(UInt16).new((raw.to_unsafe + 16).as(Pointer(UInt16)), 8)
    expect_raises(ArgumentError, /overlapping/) { SIMD::BF16.to_f32(ov_f, ov_b_exact) }
    expect_raises(ArgumentError, /overlapping/) { SIMD::BF16.to_f32(ov_f, ov_b_partial) }
    expect_raises(ArgumentError, /overlapping/) { SIMD::BF16.from_f32(ov_b_exact, ov_f) }
    expect_raises(ArgumentError, /overlapping/) { SIMD::BF16.from_f32(ov_b_partial, ov_f) }
  end
end

describe "direct scalar FP16 and BF16 conversion edge cases" do
  it "handles RNE ties, subnormals, overflow, -0.0, and NaN in SIMD::FP16.from_f32_scalar" do
    # Zeroes and sign preservation
    SIMD::FP16.from_f32_scalar(0.0_f32).should eq(0x0000_u16)
    SIMD::FP16.from_f32_scalar(-0.0_f32).should eq(0x8000_u16)

    # Normal values
    SIMD::FP16.from_f32_scalar(1.0_f32).should eq(0x3C00_u16)
    SIMD::FP16.from_f32_scalar(-1.0_f32).should eq(0xBC00_u16)
    SIMD::FP16.from_f32_scalar(65504.0_f32).should eq(0x7BFF_u16)

    # RNE ties on normal numbers: 1.0 + 0.5 ULP (even LSB -> round down to 0x3C00)
    # vs 1.0 + 1.5 ULP (odd LSB -> round up to 0x3C02)
    tie_even = 1.0_f32 + (1.0_f32 / 2048.0_f32)
    tie_odd = 1.0_f32 + (3.0_f32 / 2048.0_f32)
    SIMD::FP16.from_f32_scalar(tie_even).should eq(0x3C00_u16)
    SIMD::FP16.from_f32_scalar(tie_odd).should eq(0x3C02_u16)

    # Subnormals: smallest FP16 subnormal is 2^-24 (0x0001)
    smallest_sub = 2.0_f32 ** -24
    SIMD::FP16.from_f32_scalar(smallest_sub).should eq(0x0001_u16)
    SIMD::FP16.from_f32_scalar(-smallest_sub).should eq(0x8001_u16)
    # Half of smallest subnormal is an exact tie to even (0)
    SIMD::FP16.from_f32_scalar(2.0_f32 ** -25).should eq(0x0000_u16)
    SIMD::FP16.from_f32_scalar(-(2.0_f32 ** -25)).should eq(0x8000_u16)
    # Slightly above half of smallest subnormal rounds up to 0x0001
    SIMD::FP16.from_f32_scalar((2.0_f32 ** -25) * 1.5_f32).should eq(0x0001_u16)
    # Subnormal tie-to-even: 1.5 * 2^-24 -> rounds to 0x0002 (even)
    SIMD::FP16.from_f32_scalar(1.5_f32 * smallest_sub).should eq(0x0002_u16)
    # Largest subnormal 0x03FF = 1023 * 2^-24
    SIMD::FP16.from_f32_scalar(1023.0_f32 * smallest_sub).should eq(0x03FF_u16)

    # Overflow to +/-Inf (65520.0 is midpoint between max finite 65504 and 65536 -> rounds to Inf)
    SIMD::FP16.from_f32_scalar(65520.0_f32).should eq(0x7C00_u16)
    SIMD::FP16.from_f32_scalar(-65520.0_f32).should eq(0xFC00_u16)
    SIMD::FP16.from_f32_scalar(1.0e20_f32).should eq(0x7C00_u16)
    SIMD::FP16.from_f32_scalar(-1.0e20_f32).should eq(0xFC00_u16)
    SIMD::FP16.from_f32_scalar(Float32::INFINITY).should eq(0x7C00_u16)
    SIMD::FP16.from_f32_scalar(-Float32::INFINITY).should eq(0xFC00_u16)

    # NaN (qNaN and sNaN must produce quiet FP16 NaN: exp=0x1F, quiet bit 0x0200 set)
    qnan_h = SIMD::FP16.from_f32_scalar(0x7FC0_0001_u32.unsafe_as(Float32))
    (qnan_h & 0x7E00_u16).should eq(0x7E00_u16)
    snan_h = SIMD::FP16.from_f32_scalar(0x7F80_0001_u32.unsafe_as(Float32))
    (snan_h & 0x7E00_u16).should eq(0x7E00_u16)
  end

  it "handles exact bit expansion, subnormals, -0.0, +/-Inf, and NaN in SIMD::BF16.to_f32_scalar" do
    SIMD::BF16.to_f32_scalar(0x0000_u16).unsafe_as(UInt32).should eq(0x0000_0000_u32)
    SIMD::BF16.to_f32_scalar(0x8000_u16).unsafe_as(UInt32).should eq(0x8000_0000_u32)
    SIMD::BF16.to_f32_scalar(0x3F80_u16).should eq(1.0_f32)
    SIMD::BF16.to_f32_scalar(0xBF80_u16).should eq(-1.0_f32)
    # Subnormal BF16 (0x0001 -> 0x0001_0000)
    SIMD::BF16.to_f32_scalar(0x0001_u16).unsafe_as(UInt32).should eq(0x0001_0000_u32)
    SIMD::BF16.to_f32_scalar(0x807F_u16).unsafe_as(UInt32).should eq(0x807F_0000_u32)
    # +/-Inf
    SIMD::BF16.to_f32_scalar(0x7F80_u16).should eq(Float32::INFINITY)
    SIMD::BF16.to_f32_scalar(0xFF80_u16).should eq(-Float32::INFINITY)
    # NaN
    SIMD::BF16.to_f32_scalar(0x7FC0_u16).nan?.should be_true
    SIMD::BF16.to_f32_scalar(0x7FC1_u16).unsafe_as(UInt32).should eq(0x7FC1_0000_u32)
  end

  it "handles RNE ties, subnormals, overflow, -0.0, and NaN in SIMD::BF16.from_f32_scalar" do
    # Zeroes and sign preservation
    SIMD::BF16.from_f32_scalar(0.0_f32).should eq(0x0000_u16)
    SIMD::BF16.from_f32_scalar(-0.0_f32).should eq(0x8000_u16)

    # Normal values
    SIMD::BF16.from_f32_scalar(1.0_f32).should eq(0x3F80_u16)
    SIMD::BF16.from_f32_scalar(-1.0_f32).should eq(0xBF80_u16)

    # RNE ties:
    # 0x3F80_8000 has even upper LSB (0) and exact half-ULP -> rounds down to 0x3F80
    SIMD::BF16.from_f32_scalar(0x3F80_8000_u32.unsafe_as(Float32)).should eq(0x3F80_u16)
    # 0x3F80_8001 is strictly above half-ULP -> rounds up to 0x3F81
    SIMD::BF16.from_f32_scalar(0x3F80_8001_u32.unsafe_as(Float32)).should eq(0x3F81_u16)
    # 0x3F81_8000 has odd upper LSB (1) and exact half-ULP -> rounds up to 0x3F82
    SIMD::BF16.from_f32_scalar(0x3F81_8000_u32.unsafe_as(Float32)).should eq(0x3F82_u16)

    # Subnormals flush to signed zero (matching hardware VCVTNEPS2BF16 / BFCVT FTZ semantics)
    SIMD::BF16.from_f32_scalar(0x0001_0000_u32.unsafe_as(Float32)).should eq(0x0000_u16)
    SIMD::BF16.from_f32_scalar(0x007F_FFFF_u32.unsafe_as(Float32)).should eq(0x0000_u16)
    SIMD::BF16.from_f32_scalar(0x8001_0000_u32.unsafe_as(Float32)).should eq(0x8000_u16)
    SIMD::BF16.from_f32_scalar(0x807F_FFFF_u32.unsafe_as(Float32)).should eq(0x8000_u16)
    # Smallest normal Float32 (0x0080_0000) converts to smallest normal BF16 (0x0080)
    SIMD::BF16.from_f32_scalar(0x0080_0000_u32.unsafe_as(Float32)).should eq(0x0080_u16)
    SIMD::BF16.from_f32_scalar(0x8080_0000_u32.unsafe_as(Float32)).should eq(0x8080_u16)

    # Overflow to +/-Inf (0x7F7F_8000 is odd LSB 0x7F7F + exact half-ULP -> rounds up to 0x7F80 Inf)
    SIMD::BF16.from_f32_scalar(0x7F7F_8000_u32.unsafe_as(Float32)).should eq(0x7F80_u16)
    SIMD::BF16.from_f32_scalar(0xFF7F_8000_u32.unsafe_as(Float32)).should eq(0xFF80_u16)
    SIMD::BF16.from_f32_scalar(Float32::INFINITY).should eq(0x7F80_u16)
    SIMD::BF16.from_f32_scalar(-Float32::INFINITY).should eq(0xFF80_u16)

    # NaN (qNaN and sNaN must produce quiet BF16 NaN: exp=0xFF, quiet bit 0x0040 set)
    qnan_b = SIMD::BF16.from_f32_scalar(0x7FC0_0001_u32.unsafe_as(Float32))
    (qnan_b & 0x7FC0_u16).should eq(0x7FC0_u16)
    snan_b = SIMD::BF16.from_f32_scalar(0x7F80_0001_u32.unsafe_as(Float32))
    (snan_b & 0x7FC0_u16).should eq(0x7FC0_u16)
  end
end

# The conversions and reductions beside guard pages at every backend, so the
# kernels an explicit backend now runs below Auto's floors are checked on
# every host; tools/numeric_guard_pages.cr does the same on Linux under each
# feature mask. The arithmetic has its own guarded cases in
# fp16_arith_spec.cr and bf16_arith_spec.cr.
describe "FP16 and BF16 conversions and reductions beside guard pages" do
  it "never read or write past either end of their slices at any backend" do
    lengths = (0..68).to_a + [127, 128, 129, 143, 257, 300, 600, 1100]
    with_half_guards do |p1, p2, p3, at_end|
      lengths.each do |n|
        f_src = half_guard_slice(p1, n, at_end, Float32)
        h_a = half_guard_slice(p2, n, at_end, UInt16)
        f_dst = half_guard_slice(p3, n, at_end, Float32)
        h_b = half_guard_slice(p3, n, at_end, UInt16)
        n.times { |i| f_src[i] = ((i % 19) - 9).to_f32 * 0.25_f32 }
        {% for mod in %w(FP16 BF16) %}
          want_h = Slice(UInt16).new(n, 0_u16)
          SIMD::{{mod.id}}.from_f32(want_h, f_src, backend: SIMD::Backend::Scalar)
          want_f = Slice(Float32).new(n, 0.0_f32)
          SIMD::{{mod.id}}.to_f32(want_f, want_h, backend: SIMD::Backend::Scalar)
          other = Slice(UInt16).new(n) { |i| SIMD::{{mod.id}}.from_f32_scalar(((i % 7) - 3).to_f32 * 0.5_f32) }
          want_dot = SIMD::{{mod.id}}.dot_f32(want_h, other, backend: SIMD::Backend::Scalar)
          want_l2 = SIMD::{{mod.id}}.l2_squared_f32(want_h, other, backend: SIMD::Backend::Scalar)

          active_half_float_backends.each do |backend|
            context = "{{mod.id}} n=#{n} at_end=#{at_end} backend=#{backend}"
            SIMD::{{mod.id}}.from_f32(h_a, f_src, backend: backend)
            h_a.should eq(want_h), "#{context}: from_f32"
            SIMD::{{mod.id}}.to_f32(f_dst, h_a, backend: backend)
            f_dst.should eq(want_f), "#{context}: to_f32"
            other.each_with_index { |v, i| h_b[i] = v }
            assert_f32_close(SIMD::{{mod.id}}.dot_f32(h_a, h_b, backend: backend), want_dot, context: "#{context}: dot_f32")
            assert_f32_close(SIMD::{{mod.id}}.l2_squared_f32(h_a, h_b, backend: backend), want_l2, context: "#{context}: l2_squared_f32")
          end
        {% end %}
      end
    end
  end
end

# Float32 inputs around each binary16's Float32 image: the image, one Float32
# ulp either side, the rounding ties of a normal half (0x1000 ulps) and their
# neighbours, and a whole half ulp of a normal either side.
private def fp16_rounding_inputs : Array(Float32)
  inputs = [] of Float32
  65536.times do |i|
    image = SIMD::FP16.to_f32_scalar(i.to_u16).unsafe_as(UInt32).to_i64
    {0, 1, -1, 0xFFF, -0xFFF, 0x1000, -0x1000, 0x1001, -0x1001, 0x2000, -0x2000}.each do |d|
      inputs << ((image + d) & 0xFFFF_FFFF).to_u32.unsafe_as(Float32)
    end
  end
  inputs
end

describe "FP16 conversions of the elements after the last whole vector" do
  {% if flag?(:aarch64) %}
    it "converts as the scalar oracles do with the NEON kernels' scalar fcvt" do
      bad = [] of String
      65536.times do |i|
        h = i.to_u16
        got = SIMD::HalfFloatDetail.fp16_to_f32_fcvt(h).unsafe_as(UInt32)
        want = SIMD::FP16.to_f32_scalar(h).unsafe_as(UInt32)
        bad << "to_f32 0x#{i.to_s(16)}: 0x#{got.to_s(16)}, want 0x#{want.to_s(16)}" if got != want
      end
      inputs = fp16_rounding_inputs
      u = 0_u64
      while u < 0x1_0000_0000_u64
        inputs << u.to_u32.unsafe_as(Float32)
        u += 65_521
      end
      inputs.each do |v|
        got = SIMD::HalfFloatDetail.fp16_from_f32_fcvt(v)
        want = SIMD::FP16.from_f32_scalar(v)
        bad << "from_f32 0x#{v.unsafe_as(UInt32).to_s(16)}: 0x#{got.to_s(16)}, want 0x#{want.to_s(16)}" if got != want
      end
      bad.first(5).should eq([] of String)
    end
  {% end %}

  {% if flag?(:x86_64) %}
    it "converts as the scalar oracles do with the x86 kernels' F16C helpers" do
      if SIMD::CPU.f16c?
        bad = [] of String
        65536.times do |i|
          h = i.to_u16
          got = SIMD::HalfFloatDetail.fp16_to_f32_f16c_one(h).unsafe_as(UInt32)
          want = SIMD::FP16.to_f32_scalar(h).unsafe_as(UInt32)
          bad << "to_f32 0x#{i.to_s(16)}: 0x#{got.to_s(16)}, want 0x#{want.to_s(16)}" if got != want
        end
        inputs = fp16_rounding_inputs
        u = 0_u64
        while u < 0x1_0000_0000_u64
          inputs << u.to_u32.unsafe_as(Float32)
          u += 65_521
        end
        inputs.each do |v|
          got = SIMD::HalfFloatDetail.fp16_from_f32_f16c_one(v)
          want = SIMD::FP16.from_f32_scalar(v)
          bad << "from_f32 0x#{v.unsafe_as(UInt32).to_s(16)}: 0x#{got.to_s(16)}, want 0x#{want.to_s(16)}" if got != want
        end
        bad.first(5).should eq([] of String)
      end
    end
  {% end %}

  it "matches the scalar oracle bit for bit at every backend when all of a call's elements are in its tail" do
    # Seven elements a call: no kernel's vector loop runs, so explicit
    # backends convert every element in their scalar tails.
    halves = Slice(UInt16).new(65536) { |i| i.to_u16 }
    singles = fp16_rounding_inputs
    active_half_float_backends.each do |backend|
      (0...halves.size).step(7) do |i|
        n = Math.min(7, halves.size - i)
        src = halves[i, n]
        want = Slice(Float32).new(n) { |k| SIMD::FP16.to_f32_scalar(src[k]) }
        got = Slice(Float32).new(n, 0.0_f32)
        SIMD::FP16.to_f32(got, src, backend: backend)
        got.to_unsafe_bytes.should eq(want.to_unsafe_bytes), "FP16.to_f32 backend=#{backend} from 0x#{i.to_s(16)}"
      end
      (0...singles.size).step(7) do |i|
        n = Math.min(7, singles.size - i)
        src = Slice(Float32).new(n) { |k| singles[i + k] }
        want = Slice(UInt16).new(n) { |k| SIMD::FP16.from_f32_scalar(src[k]) }
        got = Slice(UInt16).new(n, 0_u16)
        SIMD::FP16.from_f32(got, src, backend: backend)
        got.should eq(want), "FP16.from_f32 backend=#{backend} at input #{i}"
      end
    end
  end
end
