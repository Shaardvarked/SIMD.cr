require "./spec-helper"
require "./support/guard-page"
require "file_utils"

# Auto and every explicit backend this CPU accepts, SSE41, AVX512 and SVE
# included, even for guard-page cases. On nonempty inputs explicit requests
# select the best kernel at or below the requested tier (docs/PLAN.md D4).
private def active_fp16_arith_backends : Array(SIMD::Backend)
  [SIMD::Backend::Auto] + explicit_backends
end

private def fp16_nan?(h : UInt16) : Bool
  (h & 0x7FFF_u16) > 0x7C00_u16
end

private def assert_fp16_eq(actual : UInt16, expected : UInt16, context : String = "")
  if fp16_nan?(expected)
    fp16_nan?(actual).should be_true, "#{context}: expected NaN, got 0x#{actual.to_s(16)}"
    (actual & 0x7E00_u16).should eq(0x7E00_u16), "#{context}: expected quiet NaN, got 0x#{actual.to_s(16)}"
  else
    actual.should eq(expected), "#{context}: expected 0x#{expected.to_s(16)} (#{SIMD::FP16.to_f32_scalar(expected)}), got 0x#{actual.to_s(16)} (#{SIMD::FP16.to_f32_scalar(actual)})"
  end
end

private def assert_fp16_slice_eq(actual : Slice(UInt16), expected : Slice(UInt16), context : String = "")
  actual.size.should eq(expected.size)
  actual.size.times do |i|
    assert_fp16_eq(actual[i], expected[i], "#{context}[#{i}]")
  end
end

{% if flag?(:aarch64) %}
  private def fp16_control_register : UInt64
    register = 0_u64
    asm("mrs $0, fpcr" : "=r"(register) ::: "volatile")
    register
  end
{% end %}

private module Guard
  def self.slice_at(ptr : UInt8*, n : Int32, at_end : Bool) : Slice(UInt16)
    bytes = n * sizeof(UInt16)
    base = at_end ? (ptr - bytes) : ptr
    Slice(UInt16).new(base.as(Pointer(UInt16)), n)
  end

  def self.with_four_guards(& : UInt8*, UInt8*, UInt8*, UInt8*, Bool ->)
    Test::Support.with_guarded_start do |p1|
      Test::Support.with_guarded_start do |p2|
        Test::Support.with_guarded_start do |p3|
          Test::Support.with_guarded_start do |p4|
            yield p1, p2, p3, p4, false
          end
        end
      end
    end
    Test::Support.with_guarded_end do |p1|
      Test::Support.with_guarded_end do |p2|
        Test::Support.with_guarded_end do |p3|
          Test::Support.with_guarded_end do |p4|
            yield p1, p2, p3, p4, true
          end
        end
      end
    end
  end
end

private FP16_FALLBACK_RUNNER_SRC = <<-CRYSTAL
require "SIMD"

if SIMD::CPU.avx512_fp16?
  STDERR.puts "FAIL: expected SIMD::CPU.avx512_fp16? to be false under SIMD_DISABLE_FEATURES=avx512fp16"
  exit 1
end

lengths = [0, 1, 3, 4, 7, 8, 15, 16, 31, 32, 33, 63, 64, 65, 135, 257]
max_n = 257
a = Slice(UInt16).new(max_n) { |i| SIMD::FP16.from_f32_scalar((((i * 37 + 11) % 199) - 99).to_f32 / 8.0_f32) }
b = Slice(UInt16).new(max_n) { |i| SIMD::FP16.from_f32_scalar((((i * 53 + 7) % 181) - 90).to_f32 / 8.0_f32 + 0.25_f32) }
c = Slice(UInt16).new(max_n) { |i| SIMD::FP16.from_f32_scalar((((i * 29 + 13) % 173) - 86).to_f32 / 8.0_f32) }

lengths.each do |n|
  sa = a[0, n]
  sb = b[0, n]
  sc = c[0, n]

  got = Slice(UInt16).new(n, 0_u16)
  ref = Slice(UInt16).new(n, 0_u16)

  SIMD::FP16.add(got, sa, sb, backend: SIMD::Backend::Auto)
  SIMD::FP16.add(ref, sa, sb, backend: SIMD::Backend::Scalar)
  unless got == ref
    STDERR.puts "FAIL: add n=\#{n}"
    exit 1
  end

  SIMD::FP16.sub(got, sa, sb, backend: SIMD::Backend::Auto)
  SIMD::FP16.sub(ref, sa, sb, backend: SIMD::Backend::Scalar)
  unless got == ref
    STDERR.puts "FAIL: sub n=\#{n}"
    exit 1
  end

  SIMD::FP16.mul(got, sa, sb, backend: SIMD::Backend::Auto)
  SIMD::FP16.mul(ref, sa, sb, backend: SIMD::Backend::Scalar)
  unless got == ref
    STDERR.puts "FAIL: mul n=\#{n}"
    exit 1
  end

  SIMD::FP16.div(got, sa, sb, backend: SIMD::Backend::Auto)
  SIMD::FP16.div(ref, sa, sb, backend: SIMD::Backend::Scalar)
  unless got == ref
    STDERR.puts "FAIL: div n=\#{n}"
    exit 1
  end

  SIMD::FP16.fma(got, sa, sb, sc, backend: SIMD::Backend::Auto)
  SIMD::FP16.fma(ref, sa, sb, sc, backend: SIMD::Backend::Scalar)
  unless got == ref
    STDERR.puts "FAIL: fma n=\#{n}"
    exit 1
  end
end

# Exact single-rounded binary16 FMA double-rounding trap regression vectors (72 lanes)
trap_triples = [
  {0x3C01_u16, 0x3E00_u16, 0x8001_u16, 0x3E01_u16}, # (1+2^-10)*1.5 - 2^-24 -> 0x3E01 (not 0x3E02)
  {0xBC01_u16, 0x3E00_u16, 0x0001_u16, 0xBE01_u16}, # -(1+2^-10)*1.5 + 2^-24 -> 0xBE01
  {0x3C01_u16, 0xBE00_u16, 0x0001_u16, 0xBE01_u16}, # (1+2^-10)*(-1.5) + 2^-24 -> 0xBE01
  {0xBC01_u16, 0xBE00_u16, 0x8001_u16, 0x3E01_u16}, # (-1-2^-10)*(-1.5) - 2^-24 -> 0x3E01
  {0x3C01_u16, 0x3E00_u16, 0x0001_u16, 0x3E02_u16}, # (1+2^-10)*1.5 + 2^-24 -> 0x3E02
  {0xBC01_u16, 0x3E00_u16, 0x8001_u16, 0xBE02_u16}, # -(1+2^-10)*1.5 - 2^-24 -> 0xBE02
  {0x0400_u16, 0x1000_u16, 0x0000_u16, 0x0000_u16}, # 2^-25 exact midpoint -> +0.0
  {0x0401_u16, 0x1000_u16, 0x0000_u16, 0x0001_u16}, # 2^-25 + 2^-35 -> 2^-24
  {0x0400_u16, 0x1000_u16, 0x0001_u16, 0x0002_u16}, # 3*2^-25 exact midpoint -> 2*2^-24
  {0x0401_u16, 0x1000_u16, 0x8001_u16, 0x8000_u16}, # -2^-25 + 2^-35 -> -0.0
  {0x0401_u16, 0x1600_u16, 0x8001_u16, 0x0001_u16}, # subnormal midpoint + tiny -> 0x0001
  {0x0401_u16, 0x1600_u16, 0x0001_u16, 0x0003_u16}, # subnormal midpoint + 2^-24 -> 0x0003
]
trap_n = 72
ta = Slice(UInt16).new(trap_n) { |i| trap_triples[i % trap_triples.size][0] }
tb = Slice(UInt16).new(trap_n) { |i| trap_triples[i % trap_triples.size][1] }
tc = Slice(UInt16).new(trap_n) { |i| trap_triples[i % trap_triples.size][2] }
texp = Slice(UInt16).new(trap_n) { |i| trap_triples[i % trap_triples.size][3] }
tgot = Slice(UInt16).new(trap_n, 0_u16)
tref = Slice(UInt16).new(trap_n, 0_u16)

SIMD::FP16.fma(tgot, ta, tb, tc, backend: SIMD::Backend::Auto)
SIMD::FP16.fma(tref, ta, tb, tc, backend: SIMD::Backend::Scalar)
unless tgot == texp && tref == texp
  STDERR.puts "FAIL: fma double-rounding trap mismatch under SIMD_DISABLE_FEATURES=\#{ENV["SIMD_DISABLE_FEATURES"]?}"
  trap_n.times do |i|
    if tgot[i] != texp[i] || tref[i] != texp[i]
      STDERR.puts "  lane \#{i}: got=0x\#{tgot[i].to_s(16)} scalar=0x\#{tref[i].to_s(16)} expected=0x\#{texp[i].to_s(16)}"
      break
    end
  end
  exit 1
end
CRYSTAL

describe "SIMD::FP16 arithmetic" do
  it "matches scalar oracle bit-for-bit across lengths 0..135 and 257 for add, sub, mul, div, and fma" do
    lengths = (0..135).to_a + [257]
    max_n = 257
    h_a = Slice(UInt16).new(max_n) { |i| SIMD::FP16.from_f32_scalar((((i * 37 + 11) % 211) - 105).to_f32 / 16.0_f32) }
    h_b = Slice(UInt16).new(max_n) do |i|
      v = (((i * 53 + 7) % 199) - 99).to_f32 / 16.0_f32
      v = 0.5_f32 if v == 0.0_f32
      SIMD::FP16.from_f32_scalar(v)
    end
    h_c = Slice(UInt16).new(max_n) { |i| SIMD::FP16.from_f32_scalar((((i * 29 + 13) % 193) - 96).to_f32 / 16.0_f32) }

    lengths.each do |n|
      sa = h_a[0, n]
      sb = h_b[0, n]
      sc = h_c[0, n]

      ref_add = Slice(UInt16).new(n, 0_u16)
      ref_sub = Slice(UInt16).new(n, 0_u16)
      ref_mul = Slice(UInt16).new(n, 0_u16)
      ref_div = Slice(UInt16).new(n, 0_u16)
      ref_fma = Slice(UInt16).new(n, 0_u16)

      SIMD::FP16.add(ref_add, sa, sb, backend: SIMD::Backend::Scalar)
      SIMD::FP16.sub(ref_sub, sa, sb, backend: SIMD::Backend::Scalar)
      SIMD::FP16.mul(ref_mul, sa, sb, backend: SIMD::Backend::Scalar)
      SIMD::FP16.div(ref_div, sa, sb, backend: SIMD::Backend::Scalar)
      SIMD::FP16.fma(ref_fma, sa, sb, sc, backend: SIMD::Backend::Scalar)

      active_fp16_arith_backends.each do |backend|
        got = Slice(UInt16).new(n, 0_u16)

        SIMD::FP16.add(got, sa, sb, backend: backend)
        assert_fp16_slice_eq(got, ref_add, "FP16.add n=#{n} backend=#{backend}")

        SIMD::FP16.sub(got, sa, sb, backend: backend)
        assert_fp16_slice_eq(got, ref_sub, "FP16.sub n=#{n} backend=#{backend}")

        SIMD::FP16.mul(got, sa, sb, backend: backend)
        assert_fp16_slice_eq(got, ref_mul, "FP16.mul n=#{n} backend=#{backend}")

        SIMD::FP16.div(got, sa, sb, backend: backend)
        assert_fp16_slice_eq(got, ref_div, "FP16.div n=#{n} backend=#{backend}")

        SIMD::FP16.fma(got, sa, sb, sc, backend: backend)
        assert_fp16_slice_eq(got, ref_fma, "FP16.fma n=#{n} backend=#{backend}")
      end
    end
  end

  it "handles special IEEE 754 binary16 values (±0.0, subnormals, overflow to ±Inf, NaN, division by zero)" do
    # 72 lanes (> 64) so AVX-512FP16 (32x2 + 8), AVX2+F16C (8x9), F16C-128 (4x18), and NEON (8x9) all run.
    specials_a = [
      0x0000_u16, # +0.0
      0x8000_u16, # -0.0
      0x0001_u16, # smallest +subnormal (2^-24)
      0x8001_u16, # smallest -subnormal (-2^-24)
      0x03FF_u16, # largest +subnormal
      0x0400_u16, # smallest +normal (2^-14)
      0x3C00_u16, # +1.0
      0xBC00_u16, # -1.0
      0x7BFF_u16, # max finite (+65504.0)
      0xFBFF_u16, # -max finite (-65504.0)
      0x7C00_u16, # +Inf
      0xFC00_u16, # -Inf
      0x7E00_u16, # qNaN
      0x3C00_u16, # +1.0 (for / +0.0 -> +Inf)
      0xBC00_u16, # -1.0 (for / +0.0 -> -Inf)
      0x0000_u16, # +0.0 (for / +0.0 -> NaN)
      0x5800_u16, # 128.0 (for 128 * 1024 -> +Inf overflow)
      0xD800_u16, # -128.0 (for -128 * 1024 -> -Inf overflow)
    ]
    specials_b = [
      0x0000_u16, # +0.0
      0x8000_u16, # -0.0
      0x0001_u16, # smallest +subnormal
      0x03FF_u16, # largest +subnormal
      0x0001_u16, # smallest +subnormal (0x03FF + 0x0001 = 0x0400 carry to normal!)
      0x3C00_u16, # +1.0
      0x3C00_u16, # +1.0
      0x3C00_u16, # +1.0
      0x7BFF_u16, # +65504.0 (overflow to +Inf on add/mul)
      0x7BFF_u16, # +65504.0 (-65504 + 65504 = +0.0; -65504 - 65504 = -Inf)
      0x3C00_u16, # +1.0
      0x7C00_u16, # +Inf (-Inf + +Inf = NaN)
      0x3C00_u16, # +1.0 (NaN propagates)
      0x0000_u16, # +0.0 (1.0 / +0.0 = +Inf)
      0x0000_u16, # +0.0 (-1.0 / +0.0 = -Inf)
      0x0000_u16, # +0.0 (0.0 / 0.0 = NaN)
      0x6400_u16, # 1024.0
      0x6400_u16, # 1024.0
    ]
    specials_c = [
      0x8000_u16, # -0.0
      0x0000_u16, # +0.0
      0x0001_u16, # smallest +subnormal
      0x0001_u16, # smallest +subnormal
      0x3C00_u16, # +1.0
      0x8001_u16, # -smallest subnormal
      0xBC00_u16, # -1.0 (1*1 + -1 = +0.0)
      0x3C00_u16, # +1.0 (-1*1 + 1 = +0.0)
      0x7BFF_u16, # +65504.0
      0x0000_u16, # +0.0
      0xFC00_u16, # -Inf (+Inf*1 + -Inf = NaN)
      0x3C00_u16, # +1.0
      0x3C00_u16, # +1.0
      0x3C00_u16, # +1.0
      0x3C00_u16, # +1.0
      0x3C00_u16, # +1.0
      0x3C00_u16, # +1.0
      0x3C00_u16, # +1.0
    ]

    n = 72
    a = Slice(UInt16).new(n) { |i| specials_a[i % specials_a.size] }
    b = Slice(UInt16).new(n) { |i| specials_b[i % specials_b.size] }
    c = Slice(UInt16).new(n) { |i| specials_c[i % specials_c.size] }

    ref_add = Slice(UInt16).new(n, 0_u16)
    ref_sub = Slice(UInt16).new(n, 0_u16)
    ref_mul = Slice(UInt16).new(n, 0_u16)
    ref_div = Slice(UInt16).new(n, 0_u16)
    ref_fma = Slice(UInt16).new(n, 0_u16)
    SIMD::FP16.add(ref_add, a, b, backend: SIMD::Backend::Scalar)
    SIMD::FP16.sub(ref_sub, a, b, backend: SIMD::Backend::Scalar)
    SIMD::FP16.mul(ref_mul, a, b, backend: SIMD::Backend::Scalar)
    SIMD::FP16.div(ref_div, a, b, backend: SIMD::Backend::Scalar)
    SIMD::FP16.fma(ref_fma, a, b, c, backend: SIMD::Backend::Scalar)

    # Spot-check key special outcomes on scalar oracle
    ref_add[4].should eq(0x0400_u16)  # 0x03FF + 0x0001 = 0x0400 (subnormal -> normal)
    ref_add[8].should eq(0x7C00_u16)  # 65504 + 65504 = +Inf
    ref_sub[9].should eq(0xFC00_u16)  # -65504 - 65504 = -Inf
    ref_div[13].should eq(0x7C00_u16) # +1.0 / +0.0 = +Inf
    ref_div[14].should eq(0xFC00_u16) # -1.0 / +0.0 = -Inf
    fp16_nan?(ref_div[15]).should be_true
    ref_mul[16].should eq(0x7C00_u16) # 128 * 1024 -> +Inf
    ref_mul[17].should eq(0xFC00_u16) # -128 * 1024 -> -Inf

    active_fp16_arith_backends.each do |backend|
      got = Slice(UInt16).new(n, 0_u16)

      SIMD::FP16.add(got, a, b, backend: backend)
      assert_fp16_slice_eq(got, ref_add, "specials add backend=#{backend}")

      SIMD::FP16.sub(got, a, b, backend: backend)
      assert_fp16_slice_eq(got, ref_sub, "specials sub backend=#{backend}")

      SIMD::FP16.mul(got, a, b, backend: backend)
      assert_fp16_slice_eq(got, ref_mul, "specials mul backend=#{backend}")

      SIMD::FP16.div(got, a, b, backend: backend)
      assert_fp16_slice_eq(got, ref_div, "specials div backend=#{backend}")

      SIMD::FP16.fma(got, a, b, c, backend: backend)
      assert_fp16_slice_eq(got, ref_fma, "specials fma backend=#{backend}")
    end
  end

  it "supports exact in-place aliasing (dst == a, dst == b, dst == c, dst == a == b, dst == a == b == c)" do
    n = 73 # exercises 32-lane AVX-512FP16 + 8-lane AVX2 + 4-lane F16C + scalar tail
    base_a = Slice(UInt16).new(n) { |i| SIMD::FP16.from_f32_scalar((i % 19 - 9).to_f32 * 0.5_f32) }
    base_b = Slice(UInt16).new(n) { |i| SIMD::FP16.from_f32_scalar((i % 11 + 1).to_f32 * 0.25_f32) }
    base_c = Slice(UInt16).new(n) { |i| SIMD::FP16.from_f32_scalar((i % 13 - 6).to_f32 * 0.5_f32) }

    active_fp16_arith_backends.each do |backend|
      # add: dst == a, dst == b, dst == a == b
      ref = Slice(UInt16).new(n, 0_u16)
      SIMD::FP16.add(ref, base_a, base_b, backend: SIMD::Backend::Scalar)
      buf = base_a.dup
      SIMD::FP16.add(buf, buf, base_b, backend: backend)
      assert_fp16_slice_eq(buf, ref, "add dst==a backend=#{backend}")

      buf = base_b.dup
      SIMD::FP16.add(buf, base_a, buf, backend: backend)
      assert_fp16_slice_eq(buf, ref, "add dst==b backend=#{backend}")

      ref_aa = Slice(UInt16).new(n, 0_u16)
      SIMD::FP16.add(ref_aa, base_a, base_a, backend: SIMD::Backend::Scalar)
      buf = base_a.dup
      SIMD::FP16.add(buf, buf, buf, backend: backend)
      assert_fp16_slice_eq(buf, ref_aa, "add dst==a==b backend=#{backend}")

      # sub: dst == a, dst == b, dst == a == b
      SIMD::FP16.sub(ref, base_a, base_b, backend: SIMD::Backend::Scalar)
      buf = base_a.dup
      SIMD::FP16.sub(buf, buf, base_b, backend: backend)
      assert_fp16_slice_eq(buf, ref, "sub dst==a backend=#{backend}")

      buf = base_b.dup
      SIMD::FP16.sub(buf, base_a, buf, backend: backend)
      assert_fp16_slice_eq(buf, ref, "sub dst==b backend=#{backend}")

      SIMD::FP16.sub(ref_aa, base_a, base_a, backend: SIMD::Backend::Scalar)
      buf = base_a.dup
      SIMD::FP16.sub(buf, buf, buf, backend: backend)
      assert_fp16_slice_eq(buf, ref_aa, "sub dst==a==b backend=#{backend}")

      # mul: dst == a, dst == b, dst == a == b
      SIMD::FP16.mul(ref, base_a, base_b, backend: SIMD::Backend::Scalar)
      buf = base_a.dup
      SIMD::FP16.mul(buf, buf, base_b, backend: backend)
      assert_fp16_slice_eq(buf, ref, "mul dst==a backend=#{backend}")

      buf = base_b.dup
      SIMD::FP16.mul(buf, base_a, buf, backend: backend)
      assert_fp16_slice_eq(buf, ref, "mul dst==b backend=#{backend}")

      SIMD::FP16.mul(ref_aa, base_a, base_a, backend: SIMD::Backend::Scalar)
      buf = base_a.dup
      SIMD::FP16.mul(buf, buf, buf, backend: backend)
      assert_fp16_slice_eq(buf, ref_aa, "mul dst==a==b backend=#{backend}")

      # div: dst == a, dst == b, dst == a == b
      SIMD::FP16.div(ref, base_a, base_b, backend: SIMD::Backend::Scalar)
      buf = base_a.dup
      SIMD::FP16.div(buf, buf, base_b, backend: backend)
      assert_fp16_slice_eq(buf, ref, "div dst==a backend=#{backend}")

      buf = base_b.dup
      SIMD::FP16.div(buf, base_a, buf, backend: backend)
      assert_fp16_slice_eq(buf, ref, "div dst==b backend=#{backend}")

      SIMD::FP16.div(ref_aa, base_b, base_b, backend: SIMD::Backend::Scalar)
      buf = base_b.dup
      SIMD::FP16.div(buf, buf, buf, backend: backend)
      assert_fp16_slice_eq(buf, ref_aa, "div dst==a==b backend=#{backend}")

      # fma: dst == a, dst == b, dst == c, dst == a == b, dst == a == b == c
      SIMD::FP16.fma(ref, base_a, base_b, base_c, backend: SIMD::Backend::Scalar)

      buf = base_a.dup
      SIMD::FP16.fma(buf, buf, base_b, base_c, backend: backend)
      assert_fp16_slice_eq(buf, ref, "fma dst==a backend=#{backend}")

      buf = base_b.dup
      SIMD::FP16.fma(buf, base_a, buf, base_c, backend: backend)
      assert_fp16_slice_eq(buf, ref, "fma dst==b backend=#{backend}")

      buf = base_c.dup
      SIMD::FP16.fma(buf, base_a, base_b, buf, backend: backend)
      assert_fp16_slice_eq(buf, ref, "fma dst==c backend=#{backend}")

      ref_aab = Slice(UInt16).new(n, 0_u16)
      SIMD::FP16.fma(ref_aab, base_a, base_a, base_c, backend: SIMD::Backend::Scalar)
      buf = base_a.dup
      SIMD::FP16.fma(buf, buf, buf, base_c, backend: backend)
      assert_fp16_slice_eq(buf, ref_aab, "fma dst==a==b backend=#{backend}")

      ref_aaa = Slice(UInt16).new(n, 0_u16)
      SIMD::FP16.fma(ref_aaa, base_a, base_a, base_a, backend: SIMD::Backend::Scalar)
      buf = base_a.dup
      SIMD::FP16.fma(buf, buf, buf, buf, backend: backend)
      assert_fp16_slice_eq(buf, ref_aaa, "fma dst==a==b==c backend=#{backend}")
    end
  end

  it "enforces validation (empty read-only dst, read-only dst, partial overlap, length mismatch, negative length, invalid backend)" do
    buf = Slice(UInt16).new(32, 0x3C00_u16)
    empty_w = Slice(UInt16).new(buf.to_unsafe, 0)
    empty_ro = Slice(UInt16).new(buf.to_unsafe, 0, read_only: true)
    ro = Slice(UInt16).new(buf.to_unsafe, 16, read_only: true)
    neg = Slice(UInt16).new(buf.to_unsafe, -1)
    bad_backend = SIMD::Backend.new(99)

    # Unconditional read-only rejection on empty dst
    expect_raises(ArgumentError, /read-only/) { SIMD::FP16.add(empty_ro, empty_w, empty_w) }
    expect_raises(ArgumentError, /read-only/) { SIMD::FP16.sub(empty_ro, empty_w, empty_w) }
    expect_raises(ArgumentError, /read-only/) { SIMD::FP16.mul(empty_ro, empty_w, empty_w) }
    expect_raises(ArgumentError, /read-only/) { SIMD::FP16.div(empty_ro, empty_w, empty_w) }
    expect_raises(ArgumentError, /read-only/) { SIMD::FP16.fma(empty_ro, empty_w, empty_w, empty_w) }

    # Non-empty read-only dst
    s16 = buf[0, 16]
    expect_raises(ArgumentError, /read-only/) { SIMD::FP16.add(ro, s16, s16) }
    expect_raises(ArgumentError, /read-only/) { SIMD::FP16.sub(ro, s16, s16) }
    expect_raises(ArgumentError, /read-only/) { SIMD::FP16.mul(ro, s16, s16) }
    expect_raises(ArgumentError, /read-only/) { SIMD::FP16.div(ro, s16, s16) }
    expect_raises(ArgumentError, /read-only/) { SIMD::FP16.fma(ro, s16, s16, s16) }

    # Invalid backend checked even on empty slices
    expect_raises(ArgumentError) { SIMD::FP16.add(empty_w, empty_w, empty_w, backend: bad_backend) }
    expect_raises(ArgumentError) { SIMD::FP16.sub(empty_w, empty_w, empty_w, backend: bad_backend) }
    expect_raises(ArgumentError) { SIMD::FP16.mul(empty_w, empty_w, empty_w, backend: bad_backend) }
    expect_raises(ArgumentError) { SIMD::FP16.div(empty_w, empty_w, empty_w, backend: bad_backend) }
    expect_raises(ArgumentError) { SIMD::FP16.fma(empty_w, empty_w, empty_w, empty_w, backend: bad_backend) }

    unless SIMD::CPU.supported?(SIMD::Backend::NEON)
      {% for op in %w(add sub mul div) %}
        expect_raises(ArgumentError) { SIMD::FP16.{{op.id}}(empty_w, empty_w, empty_w, backend: SIMD::Backend::NEON) }
      {% end %}
      expect_raises(ArgumentError) { SIMD::FP16.fma(empty_w, empty_w, empty_w, empty_w, backend: SIMD::Backend::NEON) }
    end

    # Negative length
    expect_raises(ArgumentError, /non-negative/) { SIMD::FP16.add(neg, neg, neg) }
    expect_raises(ArgumentError, /non-negative/) { SIMD::FP16.sub(neg, neg, neg) }
    expect_raises(ArgumentError, /non-negative/) { SIMD::FP16.mul(neg, neg, neg) }
    expect_raises(ArgumentError, /non-negative/) { SIMD::FP16.div(neg, neg, neg) }
    expect_raises(ArgumentError, /non-negative/) { SIMD::FP16.fma(neg, neg, neg, neg) }

    # Length mismatch
    s8 = buf[0, 8]
    expect_raises(ArgumentError, /mismatch/) { SIMD::FP16.add(s8, s16, s16) }
    expect_raises(ArgumentError, /mismatch/) { SIMD::FP16.sub(s16, s8, s16) }
    expect_raises(ArgumentError, /mismatch/) { SIMD::FP16.mul(s16, s16, s8) }
    expect_raises(ArgumentError, /mismatch/) { SIMD::FP16.div(s8, s16, s8) }
    expect_raises(ArgumentError, /mismatch/) { SIMD::FP16.fma(s16, s16, s16, s8) }

    # Partial overlap rejected (both directions and every source operand)
    ov_dst = buf[0, 16]
    ov_src = buf[1, 16]
    disjoint = Slice(UInt16).new(16, 0x3C00_u16)
    expect_raises(ArgumentError, /partial overlap/) { SIMD::FP16.add(ov_dst, ov_src, disjoint) }
    expect_raises(ArgumentError, /partial overlap/) { SIMD::FP16.add(ov_src, ov_dst, disjoint) }
    expect_raises(ArgumentError, /partial overlap/) { SIMD::FP16.sub(ov_dst, disjoint, ov_src) }
    expect_raises(ArgumentError, /partial overlap/) { SIMD::FP16.mul(ov_dst, ov_src, disjoint) }
    expect_raises(ArgumentError, /partial overlap/) { SIMD::FP16.div(ov_dst, disjoint, ov_src) }
    expect_raises(ArgumentError, /partial overlap/) { SIMD::FP16.fma(ov_dst, ov_src, disjoint, disjoint) }
    expect_raises(ArgumentError, /partial overlap/) { SIMD::FP16.fma(ov_dst, disjoint, ov_src, disjoint) }
    expect_raises(ArgumentError, /partial overlap/) { SIMD::FP16.fma(ov_dst, disjoint, disjoint, ov_src) }
  end

  it "never over-reads or over-writes across guarded start and end pages for lengths 0..135" do
    Guard.with_four_guards do |p1, p2, p3, p4, at_end|
      (0..135).each do |n|
        a = Guard.slice_at(p1, n, at_end)
        b = Guard.slice_at(p2, n, at_end)
        c = Guard.slice_at(p3, n, at_end)
        dst = Guard.slice_at(p4, n, at_end)

        n.times do |i|
          a[i] = SIMD::FP16.from_f32_scalar((i % 17 - 8).to_f32 * 0.5_f32)
          b[i] = SIMD::FP16.from_f32_scalar((i % 9 + 1).to_f32 * 0.5_f32)
          c[i] = SIMD::FP16.from_f32_scalar((i % 13 - 6).to_f32 * 0.25_f32)
        end

        active_fp16_arith_backends.each do |backend|
          SIMD::FP16.add(dst, a, b, backend: backend)
          SIMD::FP16.sub(dst, a, b, backend: backend)
          SIMD::FP16.mul(dst, a, b, backend: backend)
          SIMD::FP16.div(dst, a, b, backend: backend)
          SIMD::FP16.fma(dst, a, b, c, backend: backend)
        end
      end
    end
  end

  it "rounds binary operations at halfway points across eight, four and single lanes" do
    # Independent binary16 expectations, including both sides of the
    # division midpoint 2^-25 between zero and the smallest subnormal.
    cases = {
      # a, b, add, sub, mul, div
      {0x3C00_u16, 0x1000_u16, 0x3C00_u16, 0x3BFF_u16, 0x1000_u16, 0x6800_u16},
      {0x3C01_u16, 0x1000_u16, 0x3C02_u16, 0x3C00_u16, 0x1001_u16, 0x6801_u16},
      {0x3C00_u16, 0x0C00_u16, 0x3C00_u16, 0x3C00_u16, 0x0C00_u16, 0x6C00_u16},
      {0x3C01_u16, 0x3E00_u16, 0x4100_u16, 0xB7FC_u16, 0x3E02_u16, 0x3957_u16},
      {0x0001_u16, 0x3FFF_u16, 0x3FFF_u16, 0xBFFF_u16, 0x0002_u16, 0x0001_u16},
      {0x0001_u16, 0x4000_u16, 0x4000_u16, 0xC000_u16, 0x0002_u16, 0x0000_u16},
      {0x0001_u16, 0x4001_u16, 0x4001_u16, 0xC001_u16, 0x0002_u16, 0x0000_u16},
      {0x7BFF_u16, 0x7BFF_u16, 0x7C00_u16, 0x0000_u16, 0x7C00_u16, 0x3C00_u16},
      {0x8000_u16, 0x8000_u16, 0x8000_u16, 0x0000_u16, 0x0000_u16, 0x7E00_u16},
      {0xBC00_u16, 0x0000_u16, 0xBC00_u16, 0xBC00_u16, 0x8000_u16, 0xFC00_u16},
      {0x7C00_u16, 0xFC00_u16, 0x7E00_u16, 0x7C00_u16, 0xFC00_u16, 0x7E00_u16},
      {0x7C01_u16, 0x3C00_u16, 0x7E00_u16, 0x7E00_u16, 0x7E00_u16, 0x7E00_u16},
    }
    {% if flag?(:aarch64) %}
      before = fp16_control_register
    {% end %}
    # A length of 15 exercises all three widths in one call.
    a = Slice(UInt16).new(15)
    b = Slice(UInt16).new(15)
    dst = Slice(UInt16).new(15)
    active_fp16_arith_backends.each do |backend|
      cases.each do |row|
        a.fill(row[0])
        b.fill(row[1])
        {% for op, i in %w(add sub mul div) %}
          SIMD::FP16.{{op.id}}(dst, a, b, backend: backend)
          dst.each { |h| assert_fp16_eq(h, row[{{i + 2}}], "FP16.{{op.id}} #{row[0]},#{row[1]} backend=#{backend}") }
        {% end %}
      end
    end
    {% if flag?(:aarch64) %}
      fp16_control_register.should eq(before)
    {% end %}
  end

  it "rounds FP16 FMA once through four-lane and scalar tails at either guarded edge" do
    # Every case visits the 8 + 4 + 3 split as well as calls with only a tail.
    cases = {
      {0x3C01_u16, 0x3E00_u16, 0x8001_u16, 0x3E01_u16}, # Float32 would double-round
      {0x0001_u16, 0x4000_u16, 0x0000_u16, 0x0002_u16}, # smallest subnormal times two
      {0x8000_u16, 0x3C00_u16, 0x8000_u16, 0x8000_u16}, # -0 * 1 + -0
      {0x7C01_u16, 0x3C00_u16, 0x0000_u16, 0x7E00_u16}, # signaling NaN becomes quiet
    }
    {% if flag?(:aarch64) %}
      before = fp16_control_register
    {% end %}
    Guard.with_four_guards do |p1, p2, p3, p4, at_end|
      {1, 2, 3, 4, 7, 8, 15}.each do |n|
        a = Guard.slice_at(p1, n, at_end)
        b = Guard.slice_at(p2, n, at_end)
        c = Guard.slice_at(p3, n, at_end)
        dst = Guard.slice_at(p4, n, at_end)
        active_fp16_arith_backends.each do |backend|
          cases.each do |x, y, z, expected|
            {dst, a, b, c}.each do |destination|
              a.fill(x)
              b.fill(y)
              c.fill(z)
              SIMD::FP16.fma(destination, a, b, c, backend: backend)
              destination.each { |h| assert_fp16_eq(h, expected, "guarded FMA n=#{n} backend=#{backend}") }
            end
          end
        end
      end
    end
    {% if flag?(:aarch64) %}
      fp16_control_register.should eq(before)
    {% end %}
  end

  it "eliminates binary16 FMA double-rounding across all backends (midpoint and subnormal traps)" do
    traps = [
      # Primary P1 reproducer: (1 + 2^-10) * 1.5 - 2^-24 = 0x3E01 (F32 double-rounds to 0x3E02)
      {0x3C01_u16, 0x3E00_u16, 0x8001_u16, 0x3E01_u16},
      # Negations of the primary reproducer
      {0xBC01_u16, 0x3E00_u16, 0x0001_u16, 0xBE01_u16},
      {0x3C01_u16, 0xBE00_u16, 0x0001_u16, 0xBE01_u16},
      {0xBC01_u16, 0xBE00_u16, 0x8001_u16, 0x3E01_u16},
      # Positive +2^-24 nudges above midpoint -> 0x3E02 / 0xBE02
      {0x3C01_u16, 0x3E00_u16, 0x0001_u16, 0x3E02_u16},
      {0xBC01_u16, 0x3E00_u16, 0x8001_u16, 0xBE02_u16},
      # Subnormal midpoint traps
      {0x0400_u16, 0x1000_u16, 0x0000_u16, 0x0000_u16}, # 2^-25 exact midpoint -> +0.0 (RNE even)
      {0x0401_u16, 0x1000_u16, 0x0000_u16, 0x0001_u16}, # 2^-25 + 2^-35 -> 2^-24
      {0x0400_u16, 0x1000_u16, 0x0001_u16, 0x0002_u16}, # 3*2^-25 exact midpoint -> 2*2^-24
      {0x0401_u16, 0x1000_u16, 0x8001_u16, 0x8000_u16}, # -2^-25 + 2^-35 -> -0.0
      {0x0401_u16, 0x1600_u16, 0x8001_u16, 0x0001_u16}, # (1+2^-10)*2^-14 * 1.5*2^-10 - 2^-24
      {0x0401_u16, 0x1600_u16, 0x0001_u16, 0x0003_u16}, # (1+2^-10)*2^-14 * 1.5*2^-10 + 2^-24
      # Normal/subnormal boundary and overflow threshold midpoint traps
      {0x0401_u16, 0x3A00_u16, 0x8001_u16, 0x0300_u16},
      {0x0401_u16, 0x3A00_u16, 0x0001_u16, 0x0302_u16},
      {0x7BFF_u16, 0x3C00_u16, 0x4C00_u16, 0x7C00_u16}, # 65504 + 16 = 65520 -> +Inf
      {0x7BFF_u16, 0x3C00_u16, 0x4BFF_u16, 0x7BFF_u16}, # 65504 + 15.9921875 < 65520 -> 65504
    ]

    # 73 lanes exercises 32-lane AVX-512FP16, 8-lane AVX2/NEON, 4-lane F16C-128, and scalar tail.
    n = 73
    a = Slice(UInt16).new(n) { |i| traps[i % traps.size][0] }
    b = Slice(UInt16).new(n) { |i| traps[i % traps.size][1] }
    c = Slice(UInt16).new(n) { |i| traps[i % traps.size][2] }
    expected = Slice(UInt16).new(n) { |i| traps[i % traps.size][3] }

    active_fp16_arith_backends.each do |backend|
      got = Slice(UInt16).new(n, 0_u16)
      SIMD::FP16.fma(got, a, b, c, backend: backend)
      assert_fp16_slice_eq(got, expected, "FP16.fma double-rounding traps backend=#{backend}")
    end
  end

  it "matches scalar oracle bit-for-bit on 50,000+ random and midpoint-trap FP16 FMA triples" do
    rng = Random.new(0xF16C_F4A0_u64)
    n = 50_005
    a = Slice(UInt16).new(n) do |i|
      if i < 10_000
        # Midpoint-biased normal values of magnitude [1, 2), so a * b lies in [1, 4)
        (0x3C00_u16 + (rng.rand(1024).to_u16)) | (rng.rand(2) == 0 ? 0_u16 : 0x8000_u16)
      else
        rng.rand(0x10000).to_u16
      end
    end
    b = Slice(UInt16).new(n) do |i|
      if i < 10_000
        (0x3C00_u16 + (rng.rand(1024).to_u16)) | (rng.rand(2) == 0 ? 0_u16 : 0x8000_u16)
      else
        rng.rand(0x10000).to_u16
      end
    end
    c = Slice(UInt16).new(n) do |i|
      if i < 10_000
        # Tiny subnormals (±2^-24..±16*2^-24) that trigger double-rounding when added to exact midpoints
        (1_u16 + rng.rand(16).to_u16) | (rng.rand(2) == 0 ? 0_u16 : 0x8000_u16)
      else
        rng.rand(0x10000).to_u16
      end
    end

    ref = Slice(UInt16).new(n, 0_u16)
    SIMD::FP16.fma(ref, a, b, c, backend: SIMD::Backend::Scalar)

    active_fp16_arith_backends.each do |backend|
      next if backend.scalar?
      got = Slice(UInt16).new(n, 0_u16)
      SIMD::FP16.fma(got, a, b, c, backend: backend)
      assert_fp16_slice_eq(got, ref, "FP16.fma 50k stress backend=#{backend}")
    end
  end

  {% if flag?(:x86_64) %}
    it "falls back cleanly across AVX2+F16C+FMA, AVX2+F16C, and F16C-128 tiers via SIMD_DISABLE_FEATURES" do
      tmp_base = ENV["TMPDIR"]? || "/tmp"
      work_dir = File.join(tmp_base, "simd_fp16_arith_fallback_#{Process.pid}_#{Random.rand(1_000_000)}")
      Dir.mkdir_p(work_dir)
      src_path = File.join(work_dir, "runner.cr")
      bin_path = File.join(work_dir, "runner")
      begin
        File.write(src_path, FP16_FALLBACK_RUNNER_SRC)
        build_out = IO::Memory.new
        build_err = IO::Memory.new
        status = Process.run(
          "crystal",
          ["build", "--no-debug", "-o", bin_path, src_path],
          env: Test::Compilation.crystal_path_env,
          output: build_out,
          error: build_err
        )
        status.success?.should be_true, "failed to compile fallback runner:\n#{build_err}"

        ["avx512fp16", "avx512fp16,fma", "avx512fp16,avx2"].each do |disabled|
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
