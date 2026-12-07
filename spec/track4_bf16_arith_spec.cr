require "./spec_helper"
require "./support/guard_page"
require "file_utils"

private def active_bf16_arith_backends : Array(SIMD::Backend)
  backends = [SIMD::Backend::Auto, SIMD::Backend::Scalar]
  backends << SIMD::Backend::AVX2 if SIMD::CPU.supported?(SIMD::Backend::AVX2)
  backends << SIMD::Backend::SSE2 if SIMD::CPU.supported?(SIMD::Backend::SSE2)
  backends << SIMD::Backend::NEON if SIMD::CPU.supported?(SIMD::Backend::NEON)
  backends
end

private def bf16_nan?(h : UInt16) : Bool
  (h & 0x7FFF_u16) > 0x7F80_u16
end

private def bf16_ulp_diff(a : UInt16, b : UInt16) : Int32
  # Map BF16 bit patterns to signed lexicographic order (with +0/-0 adjacent at 0).
  ia = (a & 0x8000_u16) != 0_u16 ? -(a & 0x7FFF_u16).to_i32 : (a & 0x7FFF_u16).to_i32
  ib = (b & 0x8000_u16) != 0_u16 ? -(b & 0x7FFF_u16).to_i32 : (b & 0x7FFF_u16).to_i32
  (ia - ib).abs
end

private def assert_bf16_eq(actual : UInt16, expected : UInt16, context : String = "")
  if bf16_nan?(expected)
    bf16_nan?(actual).should be_true, "#{context}: expected NaN, got 0x#{actual.to_s(16)}"
    (actual & 0x7FC0_u16).should eq(0x7FC0_u16), "#{context}: expected quiet NaN, got 0x#{actual.to_s(16)}"
  else
    actual.should eq(expected), "#{context}: expected 0x#{expected.to_s(16)} (#{SIMD::BF16.to_f32_scalar(expected)}), got 0x#{actual.to_s(16)} (#{SIMD::BF16.to_f32_scalar(actual)})"
  end
end

private def assert_bf16_slice_eq(actual : Slice(UInt16), expected : Slice(UInt16), context : String = "")
  actual.size.should eq(expected.size)
  actual.size.times do |i|
    assert_bf16_eq(actual[i], expected[i], "#{context}[#{i}]")
  end
end

private def assert_bf16_fma_close(actual : UInt16, expected : UInt16, max_ulp : Int32 = 1, context : String = "")
  if bf16_nan?(expected)
    bf16_nan?(actual).should be_true, "#{context}: expected NaN, got 0x#{actual.to_s(16)}"
    (actual & 0x7FC0_u16).should eq(0x7FC0_u16), "#{context}: expected quiet NaN, got 0x#{actual.to_s(16)}"
  elsif (expected & 0x7FFF_u16) == 0x7F80_u16
    actual.should eq(expected), "#{context}: expected Inf 0x#{expected.to_s(16)}, got 0x#{actual.to_s(16)}"
  elsif (expected & 0x7FFF_u16) == 0_u16
    actual.should eq(expected), "#{context}: expected signed zero 0x#{expected.to_s(16)}, got 0x#{actual.to_s(16)}"
  else
    diff = bf16_ulp_diff(actual, expected)
    (diff <= max_ulp).should be_true, "#{context}: expected 0x#{expected.to_s(16)} (#{SIMD::BF16.to_f32_scalar(expected)}), got 0x#{actual.to_s(16)} (#{SIMD::BF16.to_f32_scalar(actual)}), ulp_diff=#{diff}"
  end
end

private def assert_bf16_fma_slice_close(actual : Slice(UInt16), expected : Slice(UInt16), max_ulp : Int32 = 1, context : String = "")
  actual.size.should eq(expected.size)
  actual.size.times do |i|
    assert_bf16_fma_close(actual[i], expected[i], max_ulp, "#{context}[#{i}]")
  end
end

private module BF16ArithGuardHelper
  def self.slice_at(ptr : UInt8*, n : Int32, at_end : Bool) : Slice(UInt16)
    bytes = n * sizeof(UInt16)
    base = at_end ? (ptr - bytes) : ptr
    Slice(UInt16).new(base.as(Pointer(UInt16)), n)
  end

  def self.with_four_guards(& : UInt8*, UInt8*, UInt8*, UInt8*, Bool ->)
    SIMDTestSupport.with_guarded_start do |p1|
      SIMDTestSupport.with_guarded_start do |p2|
        SIMDTestSupport.with_guarded_start do |p3|
          SIMDTestSupport.with_guarded_start do |p4|
            yield p1, p2, p3, p4, false
          end
        end
      end
    end
    SIMDTestSupport.with_guarded_end do |p1|
      SIMDTestSupport.with_guarded_end do |p2|
        SIMDTestSupport.with_guarded_end do |p3|
          SIMDTestSupport.with_guarded_end do |p4|
            yield p1, p2, p3, p4, true
          end
        end
      end
    end
  end
end

private BF16_FALLBACK_RUNNER_SRC = <<-CRYSTAL
require "simd"

if SIMD::CPU.avx512_bf16?
  STDERR.puts "FAIL: expected SIMD::CPU.avx512_bf16? to be false under SIMD_DISABLE_FEATURES=avx512bf16"
  exit 1
end

lengths = [0, 1, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 135, 257]
max_n = 257
a = Slice(UInt16).new(max_n) { |i| SIMD::BF16.from_f32_scalar((((i * 37 + 11) % 199) - 99).to_f32 / 8.0_f32) }
b = Slice(UInt16).new(max_n) do |i|
  v = (((i * 53 + 7) % 181) - 90).to_f32 / 8.0_f32
  v = 0.5_f32 if v == 0.0_f32
  SIMD::BF16.from_f32_scalar(v)
end
c = Slice(UInt16).new(max_n) { |i| SIMD::BF16.from_f32_scalar((((i * 29 + 13) % 173) - 86).to_f32 / 8.0_f32) }

lengths.each do |n|
  sa = a[0, n]
  sb = b[0, n]
  sc = c[0, n]

  got = Slice(UInt16).new(n, 0_u16)
  ref = Slice(UInt16).new(n, 0_u16)

  SIMD::BF16.add(got, sa, sb, backend: SIMD::Backend::Auto)
  SIMD::BF16.add(ref, sa, sb, backend: SIMD::Backend::Scalar)
  unless got == ref
    STDERR.puts "FAIL: add n=\#{n}"
    exit 1
  end

  SIMD::BF16.sub(got, sa, sb, backend: SIMD::Backend::Auto)
  SIMD::BF16.sub(ref, sa, sb, backend: SIMD::Backend::Scalar)
  unless got == ref
    STDERR.puts "FAIL: sub n=\#{n}"
    exit 1
  end

  SIMD::BF16.mul(got, sa, sb, backend: SIMD::Backend::Auto)
  SIMD::BF16.mul(ref, sa, sb, backend: SIMD::Backend::Scalar)
  unless got == ref
    STDERR.puts "FAIL: mul n=\#{n}"
    exit 1
  end

  SIMD::BF16.div(got, sa, sb, backend: SIMD::Backend::Auto)
  SIMD::BF16.div(ref, sa, sb, backend: SIMD::Backend::Scalar)
  unless got == ref
    STDERR.puts "FAIL: div n=\#{n}"
    exit 1
  end

  SIMD::BF16.fma(got, sa, sb, sc, backend: SIMD::Backend::Auto)
  SIMD::BF16.fma(ref, sa, sb, sc, backend: SIMD::Backend::Scalar)
  unless got == ref
    STDERR.puts "FAIL: fma n=\#{n}"
    exit 1
  end
end

fma_reproducers = [
  {0x7F00_u16, 0xC000_u16, 0x7F7E_u16, 0xFC00_u16},
  {0x3FC0_u16, 0x7F7E_u16, 0xFF7F_u16, 0x7EFC_u16},
  {0x7F7F_u16, 0x4000_u16, 0xFF80_u16, 0xFF80_u16},
  {0x8056_u16, 0x0077_u16, 0x0000_u16, 0x8000_u16},
]

[1, 4, 5, 7, 8, 12, 15, 16, 20].each do |n|
  fma_reproducers.each_with_index do |(va, vb, vc, expected), idx|
    sa = Slice(UInt16).new(n, va)
    sb = Slice(UInt16).new(n, vb)
    sc = Slice(UInt16).new(n, vc)
    got = Slice(UInt16).new(n, 0_u16)
    ref = Slice(UInt16).new(n, 0_u16)

    SIMD::BF16.fma(got, sa, sb, sc, backend: SIMD::Backend::Auto)
    SIMD::BF16.fma(ref, sa, sb, sc, backend: SIMD::Backend::Scalar)
    n.times do |i|
      if got[i] != expected || ref[i] != expected
        STDERR.puts "FAIL: fma reproducer \#{idx} n=\#{n} lane=\#{i} expected=0x\#{expected.to_s(16)} got=0x\#{got[i].to_s(16)} ref=0x\#{ref[i].to_s(16)}"
        exit 1
      end
    end
  end
end
CRYSTAL

describe "Track 4 Expansion · Lane 3: SIMD::BF16 arithmetic" do
  it "matches scalar oracle bit-for-bit on add/sub/mul/div and <= 1 ULP on fma across lengths 0..135 and 257" do
    lengths = (0..135).to_a + [257]
    max_n = 257
    b_a = Slice(UInt16).new(max_n) { |i| SIMD::BF16.from_f32_scalar((((i * 37 + 11) % 211) - 105).to_f32 / 16.0_f32) }
    b_b = Slice(UInt16).new(max_n) do |i|
      v = (((i * 53 + 7) % 199) - 99).to_f32 / 16.0_f32
      v = 0.5_f32 if v == 0.0_f32
      SIMD::BF16.from_f32_scalar(v)
    end
    b_c = Slice(UInt16).new(max_n) { |i| SIMD::BF16.from_f32_scalar((((i * 29 + 13) % 193) - 96).to_f32 / 16.0_f32) }

    lengths.each do |n|
      sa = b_a[0, n]
      sb = b_b[0, n]
      sc = b_c[0, n]

      ref_add = Slice(UInt16).new(n, 0_u16)
      ref_sub = Slice(UInt16).new(n, 0_u16)
      ref_mul = Slice(UInt16).new(n, 0_u16)
      ref_div = Slice(UInt16).new(n, 0_u16)
      ref_fma = Slice(UInt16).new(n, 0_u16)

      SIMD::BF16.add(ref_add, sa, sb, backend: SIMD::Backend::Scalar)
      SIMD::BF16.sub(ref_sub, sa, sb, backend: SIMD::Backend::Scalar)
      SIMD::BF16.mul(ref_mul, sa, sb, backend: SIMD::Backend::Scalar)
      SIMD::BF16.div(ref_div, sa, sb, backend: SIMD::Backend::Scalar)
      SIMD::BF16.fma(ref_fma, sa, sb, sc, backend: SIMD::Backend::Scalar)

      active_bf16_arith_backends.each do |backend|
        got = Slice(UInt16).new(n, 0_u16)

        SIMD::BF16.add(got, sa, sb, backend: backend)
        assert_bf16_slice_eq(got, ref_add, "BF16.add n=#{n} backend=#{backend}")

        SIMD::BF16.sub(got, sa, sb, backend: backend)
        assert_bf16_slice_eq(got, ref_sub, "BF16.sub n=#{n} backend=#{backend}")

        SIMD::BF16.mul(got, sa, sb, backend: backend)
        assert_bf16_slice_eq(got, ref_mul, "BF16.mul n=#{n} backend=#{backend}")

        SIMD::BF16.div(got, sa, sb, backend: backend)
        assert_bf16_slice_eq(got, ref_div, "BF16.div n=#{n} backend=#{backend}")

        SIMD::BF16.fma(got, sa, sb, sc, backend: backend)
        assert_bf16_fma_slice_close(got, ref_fma, 1, "BF16.fma n=#{n} backend=#{backend}")
      end
    end
  end

  it "handles special BF16 values (±0.0, subnormals with FTZ, ±Inf, sNaN/qNaN quieting, overflow, division by zero)" do
    # 64 lanes (> 32) so AVX-512BF16 (16x4), AVX2 (8x8), SSE2 (4x16), and NEON (8x8) all execute.
    specials_a = [
      0x0000_u16, # +0.0
      0x8000_u16, # -0.0
      0x0001_u16, # smallest +BF16 subnormal (result stays subnormal -> FTZ +0.0)
      0x8001_u16, # smallest -BF16 subnormal (result stays subnormal -> FTZ -0.0)
      0x007F_u16, # largest +BF16 subnormal (+ 0x0001 -> 0x0080 smallest normal!)
      0x0080_u16, # smallest +BF16 normal (2^-126)
      0x3F80_u16, # +1.0
      0xBF80_u16, # -1.0
      0x7F7F_u16, # max finite BF16
      0xFF7F_u16, # -max finite BF16
      0x7F80_u16, # +Inf
      0xFF80_u16, # -Inf
      0x7FC0_u16, # qNaN
      0x7F81_u16, # sNaN (must quiet to bit 0x0040 set)
      0xFF81_u16, # negative sNaN (must quiet to bit 0x0040 set)
      0x3F80_u16, # +1.0 (for / +0.0 -> +Inf)
      0xBF80_u16, # -1.0 (for / +0.0 -> -Inf)
      0x0000_u16, # +0.0 (for / +0.0 -> NaN)
      0x6000_u16, # 2^65 (for mul overflow -> +Inf)
      0xE000_u16, # -2^65 (for mul overflow -> -Inf)
    ]
    specials_b = [
      0x0000_u16, # +0.0
      0x8000_u16, # -0.0
      0x0001_u16, # smallest +subnormal (add = 0x0002 subnormal -> FTZ +0.0; mul -> FTZ +0.0)
      0x8001_u16, # smallest -subnormal (add = 0x8002 subnormal -> FTZ -0.0)
      0x0001_u16, # smallest +subnormal (0x007F + 0x0001 = 0x0080 normal!)
      0x3F80_u16, # +1.0
      0x3F80_u16, # +1.0
      0x3F80_u16, # +1.0
      0x7F7F_u16, # max finite (overflow on add/mul -> +Inf)
      0x7F7F_u16, # max finite (-max + max = +0.0; -max - max = -Inf)
      0x3F80_u16, # +1.0
      0x7F80_u16, # +Inf (-Inf + +Inf = NaN)
      0x3F80_u16, # +1.0 (qNaN propagates)
      0x3F80_u16, # +1.0 (sNaN quiets)
      0x3F80_u16, # +1.0 (-sNaN quiets)
      0x0000_u16, # +0.0 (1.0 / +0.0 = +Inf)
      0x0000_u16, # +0.0 (-1.0 / +0.0 = -Inf)
      0x0000_u16, # +0.0 (0.0 / 0.0 = NaN)
      0x6000_u16, # 2^65 (2^65 * 2^65 = 2^130 -> +Inf)
      0x6000_u16, # 2^65 (-2^65 * 2^65 = -2^130 -> -Inf)
    ]
    specials_c = [
      0x8000_u16, # -0.0
      0x0000_u16, # +0.0
      0x0001_u16, # +subnormal -> FTZ +0.0
      0x8001_u16, # -subnormal -> FTZ -0.0
      0x3F80_u16, # +1.0
      0x0000_u16, # +0.0
      0xBF80_u16, # -1.0 (1*1 + -1 = +0.0)
      0x3F80_u16, # +1.0 (-1*1 + 1 = +0.0)
      0x7F7F_u16, # max finite
      0x0000_u16, # +0.0
      0xFF80_u16, # -Inf (+Inf*1 + -Inf = NaN)
      0x3F80_u16, # +1.0
      0x3F80_u16, # +1.0
      0x3F80_u16, # +1.0
      0x3F80_u16, # +1.0
      0x3F80_u16, # +1.0
      0x3F80_u16, # +1.0
      0x3F80_u16, # +1.0
      0x3F80_u16, # +1.0
      0x3F80_u16, # +1.0
    ]

    n = 64
    a = Slice(UInt16).new(n) { |i| specials_a[i % specials_a.size] }
    b = Slice(UInt16).new(n) { |i| specials_b[i % specials_b.size] }
    c = Slice(UInt16).new(n) { |i| specials_c[i % specials_c.size] }

    ref_add = Slice(UInt16).new(n, 0_u16)
    ref_sub = Slice(UInt16).new(n, 0_u16)
    ref_mul = Slice(UInt16).new(n, 0_u16)
    ref_div = Slice(UInt16).new(n, 0_u16)
    ref_fma = Slice(UInt16).new(n, 0_u16)
    SIMD::BF16.add(ref_add, a, b, backend: SIMD::Backend::Scalar)
    SIMD::BF16.sub(ref_sub, a, b, backend: SIMD::Backend::Scalar)
    SIMD::BF16.mul(ref_mul, a, b, backend: SIMD::Backend::Scalar)
    SIMD::BF16.div(ref_div, a, b, backend: SIMD::Backend::Scalar)
    SIMD::BF16.fma(ref_fma, a, b, c, backend: SIMD::Backend::Scalar)

    # Spot-check key special outcomes on scalar oracle
    ref_add[0].should eq(0x0000_u16)                 # +0.0 + +0.0 = +0.0
    ref_add[1].should eq(0x8000_u16)                 # -0.0 + -0.0 = -0.0
    ref_add[2].should eq(0x0000_u16)                 # +subnormal + +subnormal -> FTZ +0.0
    ref_add[3].should eq(0x8000_u16)                 # -subnormal + -subnormal -> FTZ -0.0
    ref_add[4].should eq(0x0080_u16)                 # 0x007F + 0x0001 = 0x0080 (subnormal -> smallest normal)
    ref_add[8].should eq(0x7F80_u16)                 # max + max = +Inf
    ref_sub[9].should eq(0xFF80_u16)                 # -max - max = -Inf
    (ref_add[13] & 0x7FC0_u16).should eq(0x7FC0_u16) # sNaN quieted
    (ref_add[14] & 0x7FC0_u16).should eq(0x7FC0_u16) # -sNaN quieted
    ref_div[15].should eq(0x7F80_u16)                # +1.0 / +0.0 = +Inf
    ref_div[16].should eq(0xFF80_u16)                # -1.0 / +0.0 = -Inf
    bf16_nan?(ref_div[17]).should be_true
    ref_mul[18].should eq(0x7F80_u16) # 2^65 * 2^65 -> +Inf
    ref_mul[19].should eq(0xFF80_u16) # -2^65 * 2^65 -> -Inf

    active_bf16_arith_backends.each do |backend|
      got = Slice(UInt16).new(n, 0_u16)

      SIMD::BF16.add(got, a, b, backend: backend)
      assert_bf16_slice_eq(got, ref_add, "specials add backend=#{backend}")

      SIMD::BF16.sub(got, a, b, backend: backend)
      assert_bf16_slice_eq(got, ref_sub, "specials sub backend=#{backend}")

      SIMD::BF16.mul(got, a, b, backend: backend)
      assert_bf16_slice_eq(got, ref_mul, "specials mul backend=#{backend}")

      SIMD::BF16.div(got, a, b, backend: backend)
      assert_bf16_slice_eq(got, ref_div, "specials div backend=#{backend}")

      SIMD::BF16.fma(got, a, b, c, backend: backend)
      assert_bf16_fma_slice_close(got, ref_fma, 1, "specials fma backend=#{backend}")
    end
  end

  it "supports exact in-place aliasing (dst == a, dst == b, dst == c, dst == a == b, dst == a == b == c)" do
    n = 73 # exercises 16-lane AVX-512BF16 + 8-lane AVX2/NEON + 4-lane SSE2 + scalar tail
    base_a = Slice(UInt16).new(n) { |i| SIMD::BF16.from_f32_scalar((i % 19 - 9).to_f32 * 0.5_f32) }
    base_b = Slice(UInt16).new(n) { |i| SIMD::BF16.from_f32_scalar((i % 11 + 1).to_f32 * 0.25_f32) }
    base_c = Slice(UInt16).new(n) { |i| SIMD::BF16.from_f32_scalar((i % 13 - 6).to_f32 * 0.5_f32) }

    active_bf16_arith_backends.each do |backend|
      # add: dst == a, dst == b, dst == a == b
      ref = Slice(UInt16).new(n, 0_u16)
      SIMD::BF16.add(ref, base_a, base_b, backend: SIMD::Backend::Scalar)
      buf = base_a.dup
      SIMD::BF16.add(buf, buf, base_b, backend: backend)
      assert_bf16_slice_eq(buf, ref, "add dst==a backend=#{backend}")

      buf = base_b.dup
      SIMD::BF16.add(buf, base_a, buf, backend: backend)
      assert_bf16_slice_eq(buf, ref, "add dst==b backend=#{backend}")

      ref_aa = Slice(UInt16).new(n, 0_u16)
      SIMD::BF16.add(ref_aa, base_a, base_a, backend: SIMD::Backend::Scalar)
      buf = base_a.dup
      SIMD::BF16.add(buf, buf, buf, backend: backend)
      assert_bf16_slice_eq(buf, ref_aa, "add dst==a==b backend=#{backend}")

      # sub: dst == a, dst == b, dst == a == b
      SIMD::BF16.sub(ref, base_a, base_b, backend: SIMD::Backend::Scalar)
      buf = base_a.dup
      SIMD::BF16.sub(buf, buf, base_b, backend: backend)
      assert_bf16_slice_eq(buf, ref, "sub dst==a backend=#{backend}")

      buf = base_b.dup
      SIMD::BF16.sub(buf, base_a, buf, backend: backend)
      assert_bf16_slice_eq(buf, ref, "sub dst==b backend=#{backend}")

      SIMD::BF16.sub(ref_aa, base_a, base_a, backend: SIMD::Backend::Scalar)
      buf = base_a.dup
      SIMD::BF16.sub(buf, buf, buf, backend: backend)
      assert_bf16_slice_eq(buf, ref_aa, "sub dst==a==b backend=#{backend}")

      # mul: dst == a, dst == b, dst == a == b
      SIMD::BF16.mul(ref, base_a, base_b, backend: SIMD::Backend::Scalar)
      buf = base_a.dup
      SIMD::BF16.mul(buf, buf, base_b, backend: backend)
      assert_bf16_slice_eq(buf, ref, "mul dst==a backend=#{backend}")

      buf = base_b.dup
      SIMD::BF16.mul(buf, base_a, buf, backend: backend)
      assert_bf16_slice_eq(buf, ref, "mul dst==b backend=#{backend}")

      SIMD::BF16.mul(ref_aa, base_a, base_a, backend: SIMD::Backend::Scalar)
      buf = base_a.dup
      SIMD::BF16.mul(buf, buf, buf, backend: backend)
      assert_bf16_slice_eq(buf, ref_aa, "mul dst==a==b backend=#{backend}")

      # div: dst == a, dst == b, dst == a == b
      SIMD::BF16.div(ref, base_a, base_b, backend: SIMD::Backend::Scalar)
      buf = base_a.dup
      SIMD::BF16.div(buf, buf, base_b, backend: backend)
      assert_bf16_slice_eq(buf, ref, "div dst==a backend=#{backend}")

      buf = base_b.dup
      SIMD::BF16.div(buf, base_a, buf, backend: backend)
      assert_bf16_slice_eq(buf, ref, "div dst==b backend=#{backend}")

      SIMD::BF16.div(ref_aa, base_b, base_b, backend: SIMD::Backend::Scalar)
      buf = base_b.dup
      SIMD::BF16.div(buf, buf, buf, backend: backend)
      assert_bf16_slice_eq(buf, ref_aa, "div dst==a==b backend=#{backend}")

      # fma: dst == a, dst == b, dst == c, dst == a == b, dst == a == b == c
      SIMD::BF16.fma(ref, base_a, base_b, base_c, backend: SIMD::Backend::Scalar)

      buf = base_a.dup
      SIMD::BF16.fma(buf, buf, base_b, base_c, backend: backend)
      assert_bf16_fma_slice_close(buf, ref, 1, "fma dst==a backend=#{backend}")

      buf = base_b.dup
      SIMD::BF16.fma(buf, base_a, buf, base_c, backend: backend)
      assert_bf16_fma_slice_close(buf, ref, 1, "fma dst==b backend=#{backend}")

      buf = base_c.dup
      SIMD::BF16.fma(buf, base_a, base_b, buf, backend: backend)
      assert_bf16_fma_slice_close(buf, ref, 1, "fma dst==c backend=#{backend}")

      ref_aab = Slice(UInt16).new(n, 0_u16)
      SIMD::BF16.fma(ref_aab, base_a, base_a, base_c, backend: SIMD::Backend::Scalar)
      buf = base_a.dup
      SIMD::BF16.fma(buf, buf, buf, base_c, backend: backend)
      assert_bf16_fma_slice_close(buf, ref_aab, 1, "fma dst==a==b backend=#{backend}")

      ref_aaa = Slice(UInt16).new(n, 0_u16)
      SIMD::BF16.fma(ref_aaa, base_a, base_a, base_a, backend: SIMD::Backend::Scalar)
      buf = base_a.dup
      SIMD::BF16.fma(buf, buf, buf, buf, backend: backend)
      assert_bf16_fma_slice_close(buf, ref_aaa, 1, "fma dst==a==b==c backend=#{backend}")
    end
  end

  it "enforces validation (empty read-only dst, read-only dst, partial overlap, length mismatch, negative length, invalid backend)" do
    buf = Slice(UInt16).new(32, 0x3F80_u16)
    empty_w = Slice(UInt16).new(buf.to_unsafe, 0)
    empty_ro = Slice(UInt16).new(buf.to_unsafe, 0, read_only: true)
    ro = Slice(UInt16).new(buf.to_unsafe, 16, read_only: true)
    neg = Slice(UInt16).new(buf.to_unsafe, -1)
    bad_backend = SIMD::Backend.new(99)

    # Unconditional read-only rejection on empty dst
    expect_raises(ArgumentError, /read-only/) { SIMD::BF16.add(empty_ro, empty_w, empty_w) }
    expect_raises(ArgumentError, /read-only/) { SIMD::BF16.sub(empty_ro, empty_w, empty_w) }
    expect_raises(ArgumentError, /read-only/) { SIMD::BF16.mul(empty_ro, empty_w, empty_w) }
    expect_raises(ArgumentError, /read-only/) { SIMD::BF16.div(empty_ro, empty_w, empty_w) }
    expect_raises(ArgumentError, /read-only/) { SIMD::BF16.fma(empty_ro, empty_w, empty_w, empty_w) }

    # Non-empty read-only dst
    s16 = buf[0, 16]
    expect_raises(ArgumentError, /read-only/) { SIMD::BF16.add(ro, s16, s16) }
    expect_raises(ArgumentError, /read-only/) { SIMD::BF16.sub(ro, s16, s16) }
    expect_raises(ArgumentError, /read-only/) { SIMD::BF16.mul(ro, s16, s16) }
    expect_raises(ArgumentError, /read-only/) { SIMD::BF16.div(ro, s16, s16) }
    expect_raises(ArgumentError, /read-only/) { SIMD::BF16.fma(ro, s16, s16, s16) }

    # Invalid backend checked even on empty slices
    expect_raises(ArgumentError) { SIMD::BF16.add(empty_w, empty_w, empty_w, backend: bad_backend) }
    expect_raises(ArgumentError) { SIMD::BF16.sub(empty_w, empty_w, empty_w, backend: bad_backend) }
    expect_raises(ArgumentError) { SIMD::BF16.mul(empty_w, empty_w, empty_w, backend: bad_backend) }
    expect_raises(ArgumentError) { SIMD::BF16.div(empty_w, empty_w, empty_w, backend: bad_backend) }
    expect_raises(ArgumentError) { SIMD::BF16.fma(empty_w, empty_w, empty_w, empty_w, backend: bad_backend) }

    # Negative length
    expect_raises(ArgumentError, /non-negative/) { SIMD::BF16.add(neg, neg, neg) }
    expect_raises(ArgumentError, /non-negative/) { SIMD::BF16.sub(neg, neg, neg) }
    expect_raises(ArgumentError, /non-negative/) { SIMD::BF16.mul(neg, neg, neg) }
    expect_raises(ArgumentError, /non-negative/) { SIMD::BF16.div(neg, neg, neg) }
    expect_raises(ArgumentError, /non-negative/) { SIMD::BF16.fma(neg, neg, neg, neg) }

    # Length mismatch
    s8 = buf[0, 8]
    expect_raises(ArgumentError, /mismatch/) { SIMD::BF16.add(s8, s16, s16) }
    expect_raises(ArgumentError, /mismatch/) { SIMD::BF16.sub(s16, s8, s16) }
    expect_raises(ArgumentError, /mismatch/) { SIMD::BF16.mul(s16, s16, s8) }
    expect_raises(ArgumentError, /mismatch/) { SIMD::BF16.div(s8, s16, s8) }
    expect_raises(ArgumentError, /mismatch/) { SIMD::BF16.fma(s16, s16, s16, s8) }

    # Partial overlap rejected (both directions and every source operand)
    ov_dst = buf[0, 16]
    ov_src = buf[1, 16]
    disjoint = Slice(UInt16).new(16, 0x3F80_u16)
    expect_raises(ArgumentError, /partial overlap/) { SIMD::BF16.add(ov_dst, ov_src, disjoint) }
    expect_raises(ArgumentError, /partial overlap/) { SIMD::BF16.add(ov_src, ov_dst, disjoint) }
    expect_raises(ArgumentError, /partial overlap/) { SIMD::BF16.sub(ov_dst, disjoint, ov_src) }
    expect_raises(ArgumentError, /partial overlap/) { SIMD::BF16.mul(ov_dst, ov_src, disjoint) }
    expect_raises(ArgumentError, /partial overlap/) { SIMD::BF16.div(ov_dst, disjoint, ov_src) }
    expect_raises(ArgumentError, /partial overlap/) { SIMD::BF16.fma(ov_dst, ov_src, disjoint, disjoint) }
    expect_raises(ArgumentError, /partial overlap/) { SIMD::BF16.fma(ov_dst, disjoint, ov_src, disjoint) }
    expect_raises(ArgumentError, /partial overlap/) { SIMD::BF16.fma(ov_dst, disjoint, disjoint, ov_src) }
  end

  it "never over-reads or over-writes across guarded start and end pages for lengths 0..135" do
    BF16ArithGuardHelper.with_four_guards do |p1, p2, p3, p4, at_end|
      (0..135).each do |n|
        a = BF16ArithGuardHelper.slice_at(p1, n, at_end)
        b = BF16ArithGuardHelper.slice_at(p2, n, at_end)
        c = BF16ArithGuardHelper.slice_at(p3, n, at_end)
        dst = BF16ArithGuardHelper.slice_at(p4, n, at_end)

        n.times do |i|
          a[i] = SIMD::BF16.from_f32_scalar((i % 17 - 8).to_f32 * 0.5_f32)
          b[i] = SIMD::BF16.from_f32_scalar((i % 9 + 1).to_f32 * 0.5_f32)
          c[i] = SIMD::BF16.from_f32_scalar((i % 13 - 6).to_f32 * 0.25_f32)
        end

        active_bf16_arith_backends.each do |backend|
          SIMD::BF16.add(dst, a, b, backend: backend)
          SIMD::BF16.sub(dst, a, b, backend: backend)
          SIMD::BF16.mul(dst, a, b, backend: backend)
          SIMD::BF16.div(dst, a, b, backend: backend)
          SIMD::BF16.fma(dst, a, b, c, backend: backend)
        end
      end
    end
  end

  it "preserves exact fused FMA semantics without intermediate Float32 overflow/underflow across all backends and lengths" do
    reproducers = [
      {0x7F00_u16, 0xC000_u16, 0x7F7E_u16, 0xFC00_u16},
      {0x3FC0_u16, 0x7F7E_u16, 0xFF7F_u16, 0x7EFC_u16},
      {0x7F7F_u16, 0x4000_u16, 0xFF80_u16, 0xFF80_u16},
      {0x8056_u16, 0x0077_u16, 0x0000_u16, 0x8000_u16},
    ]
    lengths = [1, 4, 5, 7, 8, 12, 15, 16, 20]

    lengths.each do |n|
      # Uniform fill for each reproducer
      reproducers.each_with_index do |(va, vb, vc, expected), idx|
        a = Slice(UInt16).new(n, va)
        b = Slice(UInt16).new(n, vb)
        c = Slice(UInt16).new(n, vc)
        exp = Slice(UInt16).new(n, expected)

        active_bf16_arith_backends.each do |backend|
          got = Slice(UInt16).new(n, 0_u16)
          SIMD::BF16.fma(got, a, b, c, backend: backend)
          assert_bf16_slice_eq(got, exp, "BF16.fma reproducer=#{idx} n=#{n} backend=#{backend}")
        end
      end

      # Interleaved reproducers across lanes
      a = Slice(UInt16).new(n) { |i| reproducers[i % reproducers.size][0] }
      b = Slice(UInt16).new(n) { |i| reproducers[i % reproducers.size][1] }
      c = Slice(UInt16).new(n) { |i| reproducers[i % reproducers.size][2] }
      exp = Slice(UInt16).new(n) { |i| reproducers[i % reproducers.size][3] }

      active_bf16_arith_backends.each do |backend|
        got = Slice(UInt16).new(n, 0_u16)
        SIMD::BF16.fma(got, a, b, c, backend: backend)
        assert_bf16_slice_eq(got, exp, "BF16.fma interleaved n=#{n} backend=#{backend}")
      end
    end
  end

  {% if flag?(:x86_64) %}
    it "falls back cleanly across AVX2+FMA, AVX2, and SSE2 tiers via SIMD_DISABLE_FEATURES" do
      tmp_base = ENV["TMPDIR"]? || "/tmp"
      work_dir = File.join(tmp_base, "simd_bf16_arith_fallback_#{Process.pid}_#{Random.rand(1_000_000)}")
      Dir.mkdir_p(work_dir)
      src_path = File.join(work_dir, "runner.cr")
      bin_path = File.join(work_dir, "runner")
      begin
        File.write(src_path, BF16_FALLBACK_RUNNER_SRC)
        build_out = IO::Memory.new
        build_err = IO::Memory.new
        status = Process.run(
          "crystal",
          ["build", "--no-debug", "-o", bin_path, src_path],
          env: CompileProbe.crystal_path_env,
          output: build_out,
          error: build_err
        )
        status.success?.should be_true, "failed to compile fallback runner:\n#{build_err}"

        ["avx512bf16", "avx512bf16,fma", "avx512bf16,avx2"].each do |disabled|
          run_out = IO::Memory.new
          run_err = IO::Memory.new
          run_status = Process.run(
            bin_path,
            env: {"SIMD_DISABLE_FEATURES" => disabled},
            output: run_out,
            error: run_err
          )
          run_status.success?.should be_true, "fallback runner failed under SIMD_DISABLE_FEATURES=#{disabled}:\n#{run_err}"
        end
      ensure
        FileUtils.rm_rf(work_dir)
      end
    end
  {% end %}
end
