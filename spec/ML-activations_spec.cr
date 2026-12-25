require "./spec-helper"
require "./support/guard-page"

private def ulp_diff_f32_ml(actual : Float32, expected : Float32) : UInt32
  if expected.nan?
    return actual.nan? ? 0_u32 : UInt32::MAX
  end
  return UInt32::MAX if actual.nan?
  if expected.infinite?
    return (actual.infinite? && actual.sign_bit == expected.sign_bit) ? 0_u32 : UInt32::MAX
  end
  return UInt32::MAX if actual.infinite?
  a_bits = actual.unsafe_as(UInt32)
  e_bits = expected.unsafe_as(UInt32)
  if (a_bits & 0x7FFF_FFFF_u32) == 0_u32 && (e_bits & 0x7FFF_FFFF_u32) == 0_u32
    return 0_u32
  end
  a_ord = (a_bits & 0x8000_0000_u32) != 0_u32 ? ~a_bits : (a_bits | 0x8000_0000_u32)
  e_ord = (e_bits & 0x8000_0000_u32) != 0_u32 ? ~e_bits : (e_bits | 0x8000_0000_u32)
  a_ord >= e_ord ? (a_ord - e_ord) : (e_ord - a_ord)
end

private def ulp_diff_f64_ml(actual : Float64, expected : Float64) : UInt64
  if expected.nan?
    return actual.nan? ? 0_u64 : UInt64::MAX
  end
  return UInt64::MAX if actual.nan?
  if expected.infinite?
    return (actual.infinite? && actual.sign_bit == expected.sign_bit) ? 0_u64 : UInt64::MAX
  end
  return UInt64::MAX if actual.infinite?
  a_bits = actual.unsafe_as(UInt64)
  e_bits = expected.unsafe_as(UInt64)
  if (a_bits & 0x7FFF_FFFF_FFFF_FFFF_u64) == 0_u64 && (e_bits & 0x7FFF_FFFF_FFFF_FFFF_u64) == 0_u64
    return 0_u64
  end
  a_ord = (a_bits & 0x8000_0000_0000_0000_u64) != 0_u64 ? ~a_bits : (a_bits | 0x8000_0000_0000_0000_u64)
  e_ord = (e_bits & 0x8000_0000_0000_0000_u64) != 0_u64 ? ~e_bits : (e_bits | 0x8000_0000_0000_0000_u64)
  a_ord >= e_ord ? (a_ord - e_ord) : (e_ord - a_ord)
end

private def quiet_nan_f32?(x : Float32) : Bool
  x.nan? && (x.unsafe_as(UInt32) & 0x0040_0000_u32) != 0_u32
end

private def quiet_nan_f64?(x : Float64) : Bool
  x.nan? && (x.unsafe_as(UInt64) & 0x0008_0000_0000_0000_u64) != 0_u64
end

private def ref_gelu_f64(x : Float64) : Float64
  return x + x if x.nan?
  return x if x >= 20.0_f64
  return 0.0_f64 if x <= -20.0_f64
  u = 0.79788456080286535587989211986876_f64 * (x + 0.044715_f64 * x * x * x)
  if u >= 0.0_f64
    x / (1.0_f64 + ::Math.exp(-2.0_f64 * u))
  else
    e = ::Math.exp(2.0_f64 * u)
    (x * e) / (1.0_f64 + e)
  end
end

private def ref_softmax_f64(src : Slice(Float64)) : Array(Float64)
  return [] of Float64 if src.empty?
  max_val = -Float64::INFINITY
  src.each do |v|
    return Array(Float64).new(src.size, Float64::NAN) if v.nan?
    max_val = v if v > max_val
  end
  return Array(Float64).new(src.size, Float64::NAN) unless max_val.finite?
  exps = Array(Float64).new(src.size) { |i| ::Math.exp(src[i] - max_val) }
  sum = 0.0_f64
  exps.each { |e| sum += e }
  inv = 1.0_f64 / sum
  Array(Float64).new(src.size) { |i| exps[i] * inv }
end

# Auto and every explicit backend this CPU accepts. For nonempty inputs,
# explicit requests select the best kernel at or below the requested tier
# (docs/PLAN.md D4).
private def active_ml_backends : Array(SIMD::Backend)
  [SIMD::Backend::Auto] + explicit_backends
end

describe SIMD::Mathematics do
  describe "softmax_f32" do
    it "produces accurate sum-to-1 probabilities across lengths 0..135 and 1025 on all backends" do
      canary = 0x5A5A_5A5A_u32.unsafe_as(Float32)
      lengths = (0..135).to_a + [1025]

      lengths.each do |n|
        src = Slice(Float32).new(n) { |i| (((i * 37) % 101) - 50).to_f32 * 0.17_f32 }
        ref_in = Slice(Float64).new(n) { |i| src[i].to_f64 }
        ref = ref_softmax_f64(ref_in)

        active_ml_backends.each do |backend|
          buf = Slice(Float32).new(n + 1, canary)
          dst = buf[0, n]
          SIMD::Mathematics.softmax_f32(dst, src, backend: backend)
          buf[n].unsafe_as(UInt32).should eq(canary.unsafe_as(UInt32))
          next if n == 0

          sum = 0.0_f64
          n.times do |i|
            dst[i].should be >= 0.0_f32
            dst[i].should be <= 1.0_f32
            (dst[i].to_f64 - ref[i]).abs.should be <= 1.0e-6_f64
            sum += dst[i].to_f64
          end
          (sum - 1.0_f64).abs.should be <= 2.0e-6_f64
        end
      end
    end

    it "is shift-invariant (softmax(x + 1000) == softmax(x)) and handles -Inf masked lanes" do
      n = 39
      src = Slice(Float32).new(n) { |i| -4.0_f32 + i.to_f32 * 0.25_f32 }
      shifted = Slice(Float32).new(n) { |i| src[i] + 1000.0_f32 }
      masked = Slice(Float32).new(n) { |i| (i % 5 == 0) ? -Float32::INFINITY : src[i] }

      dst_base = Slice(Float32).new(n, 0.0_f32)
      dst_shift = Slice(Float32).new(n, 0.0_f32)
      dst_mask = Slice(Float32).new(n, 0.0_f32)

      active_ml_backends.each do |backend|
        SIMD::Mathematics.softmax_f32(dst_base, src, backend: backend)
        SIMD::Mathematics.softmax_f32(dst_shift, shifted, backend: backend)
        n.times do |i|
          (dst_base[i] - dst_shift[i]).abs.should be <= 1.0e-6_f32
        end

        SIMD::Mathematics.softmax_f32(dst_mask, masked, backend: backend)
        sum = 0.0_f64
        n.times do |i|
          if i % 5 == 0
            dst_mask[i].should eq(0.0_f32)
          else
            dst_mask[i].should be > 0.0_f32
          end
          sum += dst_mask[i].to_f64
        end
        (sum - 1.0_f64).abs.should be <= 1.0e-6_f64
      end
    end

    it "fills dst with quiet NaN when src contains NaN, +Inf, or all -Inf" do
      pos_snan = 0x7f80_0001_u32.unsafe_as(Float32)
      cases = [
        {35, 0, Float32::NAN},
        {35, 17, pos_snan},
        {35, 34, Float32::NAN},
        {35, 19, Float32::INFINITY},
        {35, -1, -Float32::INFINITY}, # all -Inf
      ]

      cases.each do |n, pos, val|
        src = Slice(Float32).new(n) { |i| pos == -1 ? -Float32::INFINITY : (i == pos ? val : (i.to_f32 * 0.1_f32)) }
        dst = Slice(Float32).new(n, 0.0_f32)

        active_ml_backends.each do |backend|
          SIMD::Mathematics.softmax_f32(dst, src, backend: backend)
          n.times { |i| quiet_nan_f32?(dst[i]).should be_true }
        end
      end
    end

    it "supports exact in-place dst == src" do
      n = 67
      orig = Slice(Float32).new(n) { |i| -3.0_f32 + i.to_f32 * 0.11_f32 }
      ref = Slice(Float32).new(n, 0.0_f32)

      active_ml_backends.each do |backend|
        SIMD::Mathematics.softmax_f32(ref, orig, backend: backend)
        work = orig.dup
        SIMD::Mathematics.softmax_f32(work, work, backend: backend)
        n.times { |i| work[i].unsafe_as(UInt32).should eq(ref[i].unsafe_as(UInt32)) }
      end
    end

    it "enforces validation, read-only dst rejection, and partial-overlap rejection" do
      buf = Slice(Float32).new(24, 1.0_f32)
      ro = Slice(Float32).new(buf.to_unsafe, 8, read_only: true)
      empty_ro = Slice(Float32).new(buf.to_unsafe, 0, read_only: true)
      empty_rw = Slice(Float32).empty
      neg = Slice(Float32).new(buf.to_unsafe, -1)
      a = buf[0, 8]
      b = buf[4, 8]
      c = buf[12, 8]
      d = Slice(Float32).new(4, 1.0_f32)

      expect_raises(ArgumentError) { SIMD::Mathematics.softmax_f32(empty_ro, empty_rw) }
      expect_raises(ArgumentError) { SIMD::Mathematics.softmax_f32(ro, c) }
      expect_raises(ArgumentError) { SIMD::Mathematics.softmax_f32(neg, neg) }
      expect_raises(ArgumentError) { SIMD::Mathematics.softmax_f32(a, d) }
      expect_raises(ArgumentError) { SIMD::Mathematics.softmax_f32(a, b) }

      {% if flag?(:x86_64) %}
        expect_raises(ArgumentError) { SIMD::Mathematics.softmax_f32(empty_rw, empty_rw, backend: SIMD::Backend::NEON) }
      {% elsif flag?(:aarch64) %}
        expect_raises(ArgumentError) { SIMD::Mathematics.softmax_f32(empty_rw, empty_rw, backend: SIMD::Backend::AVX2) }
      {% end %}
    end

    it "never over-reads or over-writes past guarded page boundaries (start and end)" do
      sizes = [0, 1, 3, 4, 7, 8, 15, 16, 17, 31, 33, 65]

      Test::Support.with_guarded_start do |src_start|
        Test::Support.with_guarded_start do |dst_start|
          sizes.each do |n|
            src = Slice(Float32).new(src_start.as(Float32*), n)
            dst = Slice(Float32).new(dst_start.as(Float32*), n)
            n.times { |i| src[i] = -2.0_f32 + i.to_f32 * 0.1_f32 }
            active_ml_backends.each do |backend|
              SIMD::Mathematics.softmax_f32(dst, src, backend: backend)
            end
          end
        end
      end

      Test::Support.with_guarded_end do |src_end|
        Test::Support.with_guarded_end do |dst_end|
          sizes.each do |n|
            bytes = n * sizeof(Float32)
            src = Slice(Float32).new((src_end - bytes).as(Float32*), n)
            dst = Slice(Float32).new((dst_end - bytes).as(Float32*), n)
            n.times { |i| src[i] = -2.0_f32 + i.to_f32 * 0.1_f32 }
            active_ml_backends.each do |backend|
              SIMD::Mathematics.softmax_f32(dst, src, backend: backend)
            end
          end
        end
      end
    end
  end

  describe "softmax_f64" do
    it "produces accurate sum-to-1 probabilities across lengths 0..135 and 1025 on all backends" do
      canary = 0x5A5A_5A5A_5A5A_5A5A_u64.unsafe_as(Float64)
      lengths = (0..135).to_a + [1025]

      lengths.each do |n|
        src = Slice(Float64).new(n) { |i| (((i * 37) % 101) - 50).to_f64 * 0.17_f64 }
        ref = ref_softmax_f64(src)

        active_ml_backends.each do |backend|
          buf = Slice(Float64).new(n + 1, canary)
          dst = buf[0, n]
          SIMD::Mathematics.softmax_f64(dst, src, backend: backend)
          buf[n].unsafe_as(UInt64).should eq(canary.unsafe_as(UInt64))
          next if n == 0

          sum = 0.0_f64
          n.times do |i|
            dst[i].should be >= 0.0_f64
            dst[i].should be <= 1.0_f64
            (dst[i] - ref[i]).abs.should be <= 1.0e-14_f64
            sum += dst[i]
          end
          (sum - 1.0_f64).abs.should be <= 1.0e-13_f64
        end
      end
    end

    it "is shift-invariant (softmax(x + 1000) == softmax(x)) and handles -Inf masked lanes" do
      n = 39
      src = Slice(Float64).new(n) { |i| -4.0_f64 + i.to_f64 * 0.23_f64 }
      shifted = Slice(Float64).new(n) { |i| src[i] + 1000.0_f64 }
      masked = Slice(Float64).new(n) { |i| (i % 5 == 0) ? -Float64::INFINITY : src[i] }

      dst_base = Slice(Float64).new(n, 0.0_f64)
      dst_shift = Slice(Float64).new(n, 0.0_f64)
      dst_mask = Slice(Float64).new(n, 0.0_f64)

      active_ml_backends.each do |backend|
        SIMD::Mathematics.softmax_f64(dst_base, src, backend: backend)
        SIMD::Mathematics.softmax_f64(dst_shift, shifted, backend: backend)
        n.times do |i|
          (dst_base[i] - dst_shift[i]).abs.should be <= 1.0e-14_f64
        end

        SIMD::Mathematics.softmax_f64(dst_mask, masked, backend: backend)
        sum = 0.0_f64
        n.times do |i|
          if i % 5 == 0
            dst_mask[i].should eq(0.0_f64)
          else
            dst_mask[i].should be > 0.0_f64
          end
          sum += dst_mask[i]
        end
        (sum - 1.0_f64).abs.should be <= 1.0e-13_f64
      end
    end

    it "fills dst with quiet NaN when src contains NaN, +Inf, or all -Inf" do
      pos_snan = 0x7ff0_0000_0000_0001_u64.unsafe_as(Float64)
      cases = [
        {23, 0, Float64::NAN},
        {23, 11, pos_snan},
        {23, 22, Float64::NAN},
        {23, 9, Float64::INFINITY},
        {23, -1, -Float64::INFINITY},
      ]

      cases.each do |n, pos, val|
        src = Slice(Float64).new(n) { |i| pos == -1 ? -Float64::INFINITY : (i == pos ? val : (i.to_f64 * 0.1_f64)) }
        dst = Slice(Float64).new(n, 0.0_f64)

        active_ml_backends.each do |backend|
          SIMD::Mathematics.softmax_f64(dst, src, backend: backend)
          n.times { |i| quiet_nan_f64?(dst[i]).should be_true }
        end
      end
    end

    it "supports exact in-place dst == src" do
      n = 67
      orig = Slice(Float64).new(n) { |i| -3.0_f64 + i.to_f64 * 0.11_f64 }
      ref = Slice(Float64).new(n, 0.0_f64)

      active_ml_backends.each do |backend|
        SIMD::Mathematics.softmax_f64(ref, orig, backend: backend)
        work = orig.dup
        SIMD::Mathematics.softmax_f64(work, work, backend: backend)
        n.times { |i| work[i].unsafe_as(UInt64).should eq(ref[i].unsafe_as(UInt64)) }
      end
    end

    it "enforces validation, read-only dst rejection, and partial-overlap rejection" do
      buf = Slice(Float64).new(24, 1.0_f64)
      ro = Slice(Float64).new(buf.to_unsafe, 8, read_only: true)
      empty_ro = Slice(Float64).new(buf.to_unsafe, 0, read_only: true)
      empty_rw = Slice(Float64).empty
      neg = Slice(Float64).new(buf.to_unsafe, -1)
      a = buf[0, 8]
      b = buf[4, 8]
      c = buf[12, 8]
      d = Slice(Float64).new(4, 1.0_f64)

      expect_raises(ArgumentError) { SIMD::Mathematics.softmax_f64(empty_ro, empty_rw) }
      expect_raises(ArgumentError) { SIMD::Mathematics.softmax_f64(ro, c) }
      expect_raises(ArgumentError) { SIMD::Mathematics.softmax_f64(neg, neg) }
      expect_raises(ArgumentError) { SIMD::Mathematics.softmax_f64(a, d) }
      expect_raises(ArgumentError) { SIMD::Mathematics.softmax_f64(a, b) }

      {% if flag?(:x86_64) %}
        expect_raises(ArgumentError) { SIMD::Mathematics.softmax_f64(empty_rw, empty_rw, backend: SIMD::Backend::NEON) }
      {% elsif flag?(:aarch64) %}
        expect_raises(ArgumentError) { SIMD::Mathematics.softmax_f64(empty_rw, empty_rw, backend: SIMD::Backend::AVX2) }
      {% end %}
    end

    it "never over-reads or over-writes past guarded page boundaries (start and end)" do
      sizes = [0, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 33]

      Test::Support.with_guarded_start do |src_start|
        Test::Support.with_guarded_start do |dst_start|
          sizes.each do |n|
            src = Slice(Float64).new(src_start.as(Float64*), n)
            dst = Slice(Float64).new(dst_start.as(Float64*), n)
            n.times { |i| src[i] = -2.0_f64 + i.to_f64 * 0.1_f64 }
            active_ml_backends.each do |backend|
              SIMD::Mathematics.softmax_f64(dst, src, backend: backend)
            end
          end
        end
      end

      Test::Support.with_guarded_end do |src_end|
        Test::Support.with_guarded_end do |dst_end|
          sizes.each do |n|
            bytes = n * sizeof(Float64)
            src = Slice(Float64).new((src_end - bytes).as(Float64*), n)
            dst = Slice(Float64).new((dst_end - bytes).as(Float64*), n)
            n.times { |i| src[i] = -2.0_f64 + i.to_f64 * 0.1_f64 }
            active_ml_backends.each do |backend|
              SIMD::Mathematics.softmax_f64(dst, src, backend: backend)
            end
          end
        end
      end
    end
  end

  describe "gelu_f32" do
    it "gelu_f32 dense sweep matches reference across [-15, 15] on all backends" do
      n = 8192
      src = Slice(Float32).new(n) { |i| -15.0_f32 + (30.0_f32 * i.to_f32) / (n - 1).to_f32 }
      dst = Slice(Float32).new(n, 0.0_f32)

      active_ml_backends.each do |backend|
        SIMD::Mathematics.gelu_f32(dst, src, backend: backend)
        max_abs = 0.0_f64
        n.times do |i|
          ref = ref_gelu_f64(src[i].to_f64)
          diff = (dst[i].to_f64 - ref).abs
          max_abs = diff if diff > max_abs
        end
        max_abs.should be <= 2.0e-6_f64
      end
    end

    it "handles +/-0.0 sign preservation, large magnitudes, +/-Inf, and +/-sNaN/qNaN quieting" do
      pos_snan = 0x7f80_0001_u32.unsafe_as(Float32)
      neg_snan = 0xff80_0001_u32.unsafe_as(Float32)
      inputs = [
        0.0_f32, -0.0_f32,
        12.0_f32, -12.0_f32,
        100.0_f32, -100.0_f32,
        1.0e20_f32, -1.0e20_f32,
        Float32::INFINITY, -Float32::INFINITY,
        pos_snan, neg_snan, Float32::NAN,
        -1.0_f32, 1.0_f32, 0.5_f32,
        -5.0_f32, 5.0_f32, -11.5_f32, 11.5_f32,
      ]
      src = Slice(Float32).new(inputs.size) { |i| inputs[i] }
      dst = Slice(Float32).new(inputs.size, 0.0_f32)

      active_ml_backends.each do |backend|
        SIMD::Mathematics.gelu_f32(dst, src, backend: backend)
        dst[0].unsafe_as(UInt32).should eq(0x0000_0000_u32)
        dst[1].unsafe_as(UInt32).should eq(0x8000_0000_u32)
        dst[2].should eq(12.0_f32)
        dst[3].unsafe_as(UInt32).should eq(0x0000_0000_u32)
        dst[4].should eq(100.0_f32)
        dst[5].unsafe_as(UInt32).should eq(0x0000_0000_u32)
        dst[6].should eq(1.0e20_f32)
        dst[7].unsafe_as(UInt32).should eq(0x0000_0000_u32)
        dst[8].should eq(Float32::INFINITY)
        dst[9].unsafe_as(UInt32).should eq(0x0000_0000_u32)
        quiet_nan_f32?(dst[10]).should be_true
        quiet_nan_f32?(dst[11]).should be_true
        quiet_nan_f32?(dst[12]).should be_true
        (13...inputs.size).each do |idx|
          (dst[idx].to_f64 - ref_gelu_f64(src[idx].to_f64)).abs.should be <= 2.0e-6_f64
        end
      end
    end

    it "handles lengths 0..135 without tail corruption and supports in-place dst == src" do
      canary = 0x5A5A_5A5A_u32.unsafe_as(Float32)

      (0..135).each do |n|
        src = Slice(Float32).new(n) { |i| -6.0_f32 + (i.to_f32 * 0.13_f32) }
        active_ml_backends.each do |backend|
          buf = Slice(Float32).new(n + 1, canary)
          dst = buf[0, n]
          SIMD::Mathematics.gelu_f32(dst, src, backend: backend)
          buf[n].unsafe_as(UInt32).should eq(canary.unsafe_as(UInt32))
          n.times do |i|
            (dst[i].to_f64 - ref_gelu_f64(src[i].to_f64)).abs.should be <= 2.0e-6_f64
          end

          work = src.dup
          SIMD::Mathematics.gelu_f32(work, work, backend: backend)
          n.times { |i| work[i].unsafe_as(UInt32).should eq(dst[i].unsafe_as(UInt32)) }
        end
      end
    end

    it "enforces validation and never over-reads/over-writes guarded pages" do
      buf = Slice(Float32).new(24, 1.0_f32)
      ro = Slice(Float32).new(buf.to_unsafe, 8, read_only: true)
      empty_ro = Slice(Float32).new(buf.to_unsafe, 0, read_only: true)
      empty_rw = Slice(Float32).empty
      neg = Slice(Float32).new(buf.to_unsafe, -1)
      a = buf[0, 8]
      b = buf[4, 8]
      c = buf[12, 8]
      d = Slice(Float32).new(4, 1.0_f32)

      expect_raises(ArgumentError) { SIMD::Mathematics.gelu_f32(empty_ro, empty_rw) }
      expect_raises(ArgumentError) { SIMD::Mathematics.gelu_f32(ro, c) }
      expect_raises(ArgumentError) { SIMD::Mathematics.gelu_f32(neg, neg) }
      expect_raises(ArgumentError) { SIMD::Mathematics.gelu_f32(a, d) }
      expect_raises(ArgumentError) { SIMD::Mathematics.gelu_f32(a, b) }

      sizes = [0, 1, 3, 4, 7, 8, 15, 16, 17, 31, 33, 65]
      Test::Support.with_guarded_start do |src_start|
        Test::Support.with_guarded_start do |dst_start|
          sizes.each do |n|
            src = Slice(Float32).new(src_start.as(Float32*), n)
            dst = Slice(Float32).new(dst_start.as(Float32*), n)
            n.times { |i| src[i] = -3.0_f32 + i.to_f32 * 0.1_f32 }
            active_ml_backends.each { |backend| SIMD::Mathematics.gelu_f32(dst, src, backend: backend) }
          end
        end
      end

      Test::Support.with_guarded_end do |src_end|
        Test::Support.with_guarded_end do |dst_end|
          sizes.each do |n|
            bytes = n * sizeof(Float32)
            src = Slice(Float32).new((src_end - bytes).as(Float32*), n)
            dst = Slice(Float32).new((dst_end - bytes).as(Float32*), n)
            n.times { |i| src[i] = -3.0_f32 + i.to_f32 * 0.1_f32 }
            active_ml_backends.each { |backend| SIMD::Mathematics.gelu_f32(dst, src, backend: backend) }
          end
        end
      end
    end
  end

  describe "gelu_f64" do
    it "gelu_f64 dense sweep matches reference across [-15, 15] on all backends" do
      n = 8192
      src = Slice(Float64).new(n) { |i| -15.0_f64 + (30.0_f64 * i.to_f64) / (n - 1).to_f64 }
      dst = Slice(Float64).new(n, 0.0_f64)

      active_ml_backends.each do |backend|
        SIMD::Mathematics.gelu_f64(dst, src, backend: backend)
        max_abs = 0.0_f64
        n.times do |i|
          ref = ref_gelu_f64(src[i])
          diff = (dst[i] - ref).abs
          max_abs = diff if diff > max_abs
        end
        max_abs.should be <= 1.0e-13_f64
      end
    end

    it "handles +/-0.0 sign preservation, large magnitudes, +/-Inf, and +/-sNaN/qNaN quieting" do
      pos_snan = 0x7ff0_0000_0000_0001_u64.unsafe_as(Float64)
      neg_snan = 0xfff0_0000_0000_0001_u64.unsafe_as(Float64)
      inputs = [
        0.0_f64, -0.0_f64,
        20.0_f64, -20.0_f64,
        100.0_f64, -100.0_f64,
        1.0e20_f64, -1.0e20_f64,
        Float64::INFINITY, -Float64::INFINITY,
        pos_snan, neg_snan, Float64::NAN,
        -1.0_f64, 1.0_f64, 0.5_f64,
        -5.0_f64, 5.0_f64, -19.5_f64, 19.5_f64,
      ]
      src = Slice(Float64).new(inputs.size) { |i| inputs[i] }
      dst = Slice(Float64).new(inputs.size, 0.0_f64)

      active_ml_backends.each do |backend|
        SIMD::Mathematics.gelu_f64(dst, src, backend: backend)
        dst[0].unsafe_as(UInt64).should eq(0x0000_0000_0000_0000_u64)
        dst[1].unsafe_as(UInt64).should eq(0x8000_0000_0000_0000_u64)
        dst[2].should eq(20.0_f64)
        dst[3].unsafe_as(UInt64).should eq(0x0000_0000_0000_0000_u64)
        dst[4].should eq(100.0_f64)
        dst[5].unsafe_as(UInt64).should eq(0x0000_0000_0000_0000_u64)
        dst[6].should eq(1.0e20_f64)
        dst[7].unsafe_as(UInt64).should eq(0x0000_0000_0000_0000_u64)
        dst[8].should eq(Float64::INFINITY)
        dst[9].unsafe_as(UInt64).should eq(0x0000_0000_0000_0000_u64)
        quiet_nan_f64?(dst[10]).should be_true
        quiet_nan_f64?(dst[11]).should be_true
        quiet_nan_f64?(dst[12]).should be_true
        (13...inputs.size).each do |idx|
          ulp_diff_f64_ml(dst[idx], ref_gelu_f64(src[idx])).should be <= 6_u64
        end
      end
    end

    it "handles lengths 0..135 without tail corruption and supports in-place dst == src" do
      canary = 0x5A5A_5A5A_5A5A_5A5A_u64.unsafe_as(Float64)

      (0..135).each do |n|
        src = Slice(Float64).new(n) { |i| -6.0_f64 + (i.to_f64 * 0.13_f64) }
        active_ml_backends.each do |backend|
          buf = Slice(Float64).new(n + 1, canary)
          dst = buf[0, n]
          SIMD::Mathematics.gelu_f64(dst, src, backend: backend)
          buf[n].unsafe_as(UInt64).should eq(canary.unsafe_as(UInt64))
          n.times do |i|
            (dst[i] - ref_gelu_f64(src[i])).abs.should be <= 1.0e-13_f64
          end

          work = src.dup
          SIMD::Mathematics.gelu_f64(work, work, backend: backend)
          n.times { |i| work[i].unsafe_as(UInt64).should eq(dst[i].unsafe_as(UInt64)) }
        end
      end
    end

    it "enforces validation and never over-reads/over-writes guarded pages" do
      buf = Slice(Float64).new(24, 1.0_f64)
      ro = Slice(Float64).new(buf.to_unsafe, 8, read_only: true)
      empty_ro = Slice(Float64).new(buf.to_unsafe, 0, read_only: true)
      empty_rw = Slice(Float64).empty
      neg = Slice(Float64).new(buf.to_unsafe, -1)
      a = buf[0, 8]
      b = buf[4, 8]
      c = buf[12, 8]
      d = Slice(Float64).new(4, 1.0_f64)

      expect_raises(ArgumentError) { SIMD::Mathematics.gelu_f64(empty_ro, empty_rw) }
      expect_raises(ArgumentError) { SIMD::Mathematics.gelu_f64(ro, c) }
      expect_raises(ArgumentError) { SIMD::Mathematics.gelu_f64(neg, neg) }
      expect_raises(ArgumentError) { SIMD::Mathematics.gelu_f64(a, d) }
      expect_raises(ArgumentError) { SIMD::Mathematics.gelu_f64(a, b) }

      sizes = [0, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 33]
      Test::Support.with_guarded_start do |src_start|
        Test::Support.with_guarded_start do |dst_start|
          sizes.each do |n|
            src = Slice(Float64).new(src_start.as(Float64*), n)
            dst = Slice(Float64).new(dst_start.as(Float64*), n)
            n.times { |i| src[i] = -3.0_f64 + i.to_f64 * 0.1_f64 }
            active_ml_backends.each { |backend| SIMD::Mathematics.gelu_f64(dst, src, backend: backend) }
          end
        end
      end

      Test::Support.with_guarded_end do |src_end|
        Test::Support.with_guarded_end do |dst_end|
          sizes.each do |n|
            bytes = n * sizeof(Float64)
            src = Slice(Float64).new((src_end - bytes).as(Float64*), n)
            dst = Slice(Float64).new((dst_end - bytes).as(Float64*), n)
            n.times { |i| src[i] = -3.0_f64 + i.to_f64 * 0.1_f64 }
            active_ml_backends.each { |backend| SIMD::Mathematics.gelu_f64(dst, src, backend: backend) }
          end
        end
      end
    end
  end

  {% if flag?(:x86_64) %}
    describe "SIMD_DISABLE_FEATURES fallback tiers" do
      # Tagged `no-avx512-children`: its masks remove all of AVX-512, so the
      # children run what a CPU without it runs; CI skips it under Intel SDE.
      it "passes gelu_f32 and gelu_f64 under SIMD_DISABLE_FEATURES=avx512 and fma", tags: "no-avx512-children" do
        next if ENV["ML_ACTIVATIONS_SUBPROC"]? == "1"
        exe = Process.executable_path
        next unless exe

        ["avx512", "fma", "avx512,fma"].each do |mask|
          out_io = IO::Memory.new
          err_io = IO::Memory.new
          status = Process.run(
            exe,
            args: ["-e", "gelu_f32 dense sweep"],
            env: {"SIMD_DISABLE_FEATURES" => mask, "ML_ACTIVATIONS_SUBPROC" => "1"},
            output: out_io,
            error: err_io
          )
          status.success?.should be_true, "gelu_f32 failed under SIMD_DISABLE_FEATURES=#{mask}: #{out_io} #{err_io}"

          out_io.clear
          err_io.clear
          status = Process.run(
            exe,
            args: ["-e", "gelu_f64 dense sweep"],
            env: {"SIMD_DISABLE_FEATURES" => mask, "ML_ACTIVATIONS_SUBPROC" => "1"},
            output: out_io,
            error: err_io
          )
          status.success?.should be_true, "gelu_f64 failed under SIMD_DISABLE_FEATURES=#{mask}: #{out_io} #{err_io}"
        end
      end
    end
  {% end %}
end
