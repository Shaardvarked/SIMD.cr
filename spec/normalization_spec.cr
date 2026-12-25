require "../src/SIMD/normalization"
require "./spec-helper"
require "./support/guard-page"

# Auto and every explicit backend this CPU accepts, SSE41, AVX512 and SVE
# included. For nonempty inputs, explicit requests select the best kernel
# at or below the requested tier (docs/PLAN.md D4).
private def norm_active_backends : Array(SIMD::Backend)
  [SIMD::Backend::Auto] + explicit_backends
end

private def norm_quiet_nan_f32?(x : Float32) : Bool
  x.nan? && (x.unsafe_as(UInt32) & 0x0040_0000_u32) != 0_u32
end

private def norm_quiet_nan_f64?(x : Float64) : Bool
  x.nan? && (x.unsafe_as(UInt64) & 0x0008_0000_0000_0000_u64) != 0_u64
end

private def ref_rmsnorm_f64(src : Slice(Float64), weight : Slice(Float64)?, eps : Float64) : Array(Float64)
  n = src.size
  return [] of Float64 if n == 0
  sum_sq = 0.0_f64
  src.each { |v| sum_sq += v * v }
  inv_rms = 1.0_f64 / ::Math.sqrt(sum_sq / n.to_f64 + eps)
  Array(Float64).new(n) do |i|
    val = src[i] * inv_rms
    weight ? val * weight[i] : val
  end
end

private def ref_layernorm_f64(src : Slice(Float64), weight : Slice(Float64)?, bias : Slice(Float64)?, eps : Float64) : Array(Float64)
  n = src.size
  return [] of Float64 if n == 0
  sum = 0.0_f64
  src.each { |v| sum += v }
  mean = sum / n.to_f64
  var_sum = 0.0_f64
  src.each do |v|
    d = v - mean
    var_sum += d * d
  end
  inv_std = 1.0_f64 / ::Math.sqrt(var_sum / n.to_f64 + eps)
  Array(Float64).new(n) do |i|
    val = (src[i] - mean) * inv_std
    val *= weight[i] if weight
    val += bias[i] if bias
    val
  end
end

# The fallback-tier example at the end reruns this binary on this file's
# "matches" examples. `-e matches` alone would also select every "matches"
# example of the other spec files built with this one (a whole-suite run).
private TRACK4_NORM_SPEC_LINE = __LINE__ + 1
describe SIMD::Mathematics do
  describe "rmsnorm_f32" do
    it "matches Float64 reference across lengths 0..135, 300 and 1025 on all backends with and without weight" do
      canary = 0x5A5A_5A5A_u32.unsafe_as(Float32)
      lengths = (0..135).to_a + [300, 1025]
      eps = 1.0e-5_f32

      lengths.each do |n|
        src = Slice(Float32).new(n) { |i| (((i * 37) % 101) - 50).to_f32 * 0.13_f32 }
        weight = Slice(Float32).new(n) { |i| 0.5_f32 + ((i * 17) % 29).to_f32 * 0.07_f32 }
        ref_src = Slice(Float64).new(n) { |i| src[i].to_f64 }
        ref_w = Slice(Float64).new(n) { |i| weight[i].to_f64 }

        [false, true].each do |use_w|
          w_arg = use_w ? weight : nil
          ref = ref_rmsnorm_f64(ref_src, use_w ? ref_w : nil, eps.to_f64)

          norm_active_backends.each do |backend|
            buf = Slice(Float32).new(n + 1, canary)
            dst = buf[0, n]
            SIMD::Mathematics.rmsnorm_f32(dst, src, w_arg, eps: eps, backend: backend)
            buf[n].unsafe_as(UInt32).should eq(canary.unsafe_as(UInt32))
            n.times do |i|
              (dst[i].to_f64 - ref[i]).abs.should be <= 1.0e-5_f64
            end
          end
        end
      end
    end

    it "never overflows on 1e20_f32 and never underflows on 1e-25_f32" do
      n = 39
      large = Slice(Float32).new(n) { |i| (i.even? ? 1.0e20_f32 : -1.0e20_f32) }
      tiny = Slice(Float32).new(n) { |i| (i.even? ? 1.0e-25_f32 : -1.0e-25_f32) }
      dst = Slice(Float32).new(n, 0.0_f32)

      norm_active_backends.each do |backend|
        SIMD::Mathematics.rmsnorm_f32(dst, large, eps: 1.0e-5_f32, backend: backend)
        n.times do |i|
          expected = i.even? ? 1.0_f32 : -1.0_f32
          dst[i].finite?.should be_true
          (dst[i] - expected).abs.should be <= 1.0e-5_f32
        end

        SIMD::Mathematics.rmsnorm_f32(dst, tiny, eps: 0.0_f32, backend: backend)
        n.times do |i|
          expected = i.even? ? 1.0_f32 : -1.0_f32
          dst[i].finite?.should be_true
          (dst[i] - expected).abs.should be <= 1.0e-5_f32
        end
      end
    end

    it "handles constant vectors, eps == 0, NaN/sNaN, and +/-Inf" do
      n = 19
      zeros = Slice(Float32).new(n, 0.0_f32)
      const_v = Slice(Float32).new(n, 4.0_f32)
      dst = Slice(Float32).new(n, 0.0_f32)

      norm_active_backends.each do |backend|
        SIMD::Mathematics.rmsnorm_f32(dst, const_v, eps: 0.0_f32, backend: backend)
        n.times { |i| (dst[i] - 1.0_f32).abs.should be <= 1.0e-6_f32 }

        SIMD::Mathematics.rmsnorm_f32(dst, zeros, eps: 1.0e-5_f32, backend: backend)
        n.times { |i| dst[i].should eq(0.0_f32) }

        SIMD::Mathematics.rmsnorm_f32(dst, zeros, eps: 0.0_f32, backend: backend)
        n.times { |i| norm_quiet_nan_f32?(dst[i]).should be_true }

        snan = 0x7f80_0001_u32.unsafe_as(Float32)
        with_snan = Slice(Float32).new(n) { |i| i == 11 ? snan : 1.0_f32 }
        SIMD::Mathematics.rmsnorm_f32(dst, with_snan, backend: backend)
        n.times { |i| norm_quiet_nan_f32?(dst[i]).should be_true }

        with_inf = Slice(Float32).new(n) { |i| i == 5 ? Float32::INFINITY : (i == 9 ? -Float32::INFINITY : 2.0_f32) }
        SIMD::Mathematics.rmsnorm_f32(dst, with_inf, backend: backend)
        n.times do |i|
          if i == 5 || i == 9
            norm_quiet_nan_f32?(dst[i]).should be_true
          else
            dst[i].should eq(0.0_f32)
          end
        end
      end
    end

    it "supports exact in-place aliasing (dst == src, dst == weight)" do
      n = 37
      src_orig = Slice(Float32).new(n) { |i| -2.0_f32 + i.to_f32 * 0.15_f32 }
      w_orig = Slice(Float32).new(n) { |i| 0.7_f32 + (i % 5).to_f32 * 0.2_f32 }
      expected = Slice(Float32).new(n, 0.0_f32)
      SIMD::Mathematics.rmsnorm_f32(expected, src_orig, w_orig, backend: SIMD::Backend::Scalar)

      norm_active_backends.each do |backend|
        inplace_src = src_orig.dup
        SIMD::Mathematics.rmsnorm_f32(inplace_src, inplace_src, w_orig, backend: backend)
        n.times { |i| (inplace_src[i] - expected[i]).abs.should be <= 1.0e-5_f32 }

        inplace_w = w_orig.dup
        SIMD::Mathematics.rmsnorm_f32(inplace_w, src_orig, inplace_w, backend: backend)
        n.times { |i| (inplace_w[i] - expected[i]).abs.should be <= 1.0e-5_f32 }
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
      short = Slice(Float32).new(4, 1.0_f32)

      expect_raises(ArgumentError) { SIMD::Mathematics.rmsnorm_f32(empty_ro, empty_rw) }
      expect_raises(ArgumentError) { SIMD::Mathematics.rmsnorm_f32(ro, c) }
      expect_raises(ArgumentError) { SIMD::Mathematics.rmsnorm_f32(empty_rw, empty_rw, eps: -1.0e-5_f32) }
      expect_raises(ArgumentError) { SIMD::Mathematics.rmsnorm_f32(empty_rw, empty_rw, eps: Float32::NAN) }
      expect_raises(ArgumentError) { SIMD::Mathematics.rmsnorm_f32(neg, neg) }
      expect_raises(ArgumentError) { SIMD::Mathematics.rmsnorm_f32(a, short) }
      expect_raises(ArgumentError) { SIMD::Mathematics.rmsnorm_f32(a, c, short) }
      expect_raises(ArgumentError) { SIMD::Mathematics.rmsnorm_f32(a, b) }
      expect_raises(ArgumentError) { SIMD::Mathematics.rmsnorm_f32(a, c, b) }

      sizes = [0, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 33, 143]
      Test::Support.with_guarded_start do |src_start|
        Test::Support.with_guarded_start do |dst_start|
          Test::Support.with_guarded_start do |w_start|
            sizes.each do |n|
              src = Slice(Float32).new(src_start.as(Float32*), n)
              dst = Slice(Float32).new(dst_start.as(Float32*), n)
              w = Slice(Float32).new(w_start.as(Float32*), n)
              n.times do |i|
                src[i] = -2.0_f32 + i.to_f32 * 0.25_f32
                w[i] = 1.25_f32
              end
              norm_active_backends.each do |backend|
                SIMD::Mathematics.rmsnorm_f32(dst, src, nil, backend: backend)
                SIMD::Mathematics.rmsnorm_f32(dst, src, w, backend: backend)
              end
            end
          end
        end
      end

      Test::Support.with_guarded_end do |src_end|
        Test::Support.with_guarded_end do |dst_end|
          Test::Support.with_guarded_end do |w_end|
            sizes.each do |n|
              bytes = n * sizeof(Float32)
              src = Slice(Float32).new((src_end - bytes).as(Float32*), n)
              dst = Slice(Float32).new((dst_end - bytes).as(Float32*), n)
              w = Slice(Float32).new((w_end - bytes).as(Float32*), n)
              n.times do |i|
                src[i] = -2.0_f32 + i.to_f32 * 0.25_f32
                w[i] = 1.25_f32
              end
              norm_active_backends.each do |backend|
                SIMD::Mathematics.rmsnorm_f32(dst, src, nil, backend: backend)
                SIMD::Mathematics.rmsnorm_f32(dst, src, w, backend: backend)
              end
            end
          end
        end
      end
    end
  end

  describe "rmsnorm_f64" do
    it "matches reference across lengths 0..135, 300 and 1025 on all backends with and without weight" do
      canary = 0x5A5A_5A5A_5A5A_5A5A_u64.unsafe_as(Float64)
      lengths = (0..135).to_a + [300, 1025]
      eps = 1.0e-5_f64

      lengths.each do |n|
        src = Slice(Float64).new(n) { |i| (((i * 37) % 101) - 50).to_f64 * 0.13_f64 }
        weight = Slice(Float64).new(n) { |i| 0.5_f64 + ((i * 17) % 29).to_f64 * 0.07_f64 }

        [false, true].each do |use_w|
          w_arg = use_w ? weight : nil
          ref = ref_rmsnorm_f64(src, w_arg, eps)

          norm_active_backends.each do |backend|
            buf = Slice(Float64).new(n + 1, canary)
            dst = buf[0, n]
            SIMD::Mathematics.rmsnorm_f64(dst, src, w_arg, eps: eps, backend: backend)
            buf[n].unsafe_as(UInt64).should eq(canary.unsafe_as(UInt64))
            n.times do |i|
              (dst[i] - ref[i]).abs.should be <= 1.0e-12_f64
            end
          end
        end
      end
    end

    it "handles constant vectors, eps == 0, NaN/sNaN, +/-Inf, and exact in-place aliasing" do
      n = 21
      zeros = Slice(Float64).new(n, 0.0_f64)
      const_v = Slice(Float64).new(n, -5.0_f64)
      dst = Slice(Float64).new(n, 0.0_f64)

      norm_active_backends.each do |backend|
        SIMD::Mathematics.rmsnorm_f64(dst, const_v, eps: 0.0_f64, backend: backend)
        n.times { |i| (dst[i] + 1.0_f64).abs.should be <= 1.0e-14_f64 }

        SIMD::Mathematics.rmsnorm_f64(dst, zeros, eps: 0.0_f64, backend: backend)
        n.times { |i| norm_quiet_nan_f64?(dst[i]).should be_true }

        snan = 0x7ff0_0000_0000_0001_u64.unsafe_as(Float64)
        with_snan = Slice(Float64).new(n) { |i| i == 13 ? snan : 1.0_f64 }
        SIMD::Mathematics.rmsnorm_f64(dst, with_snan, backend: backend)
        n.times { |i| norm_quiet_nan_f64?(dst[i]).should be_true }

        with_inf = Slice(Float64).new(n) { |i| i == 7 ? Float64::INFINITY : 2.0_f64 }
        SIMD::Mathematics.rmsnorm_f64(dst, with_inf, backend: backend)
        n.times do |i|
          if i == 7
            norm_quiet_nan_f64?(dst[i]).should be_true
          else
            dst[i].should eq(0.0_f64)
          end
        end
      end

      src_orig = Slice(Float64).new(n) { |i| -1.5_f64 + i.to_f64 * 0.2_f64 }
      w_orig = Slice(Float64).new(n) { |i| 0.8_f64 + (i % 4).to_f64 * 0.3_f64 }
      expected = Slice(Float64).new(n, 0.0_f64)
      SIMD::Mathematics.rmsnorm_f64(expected, src_orig, w_orig, backend: SIMD::Backend::Scalar)

      norm_active_backends.each do |backend|
        inplace_src = src_orig.dup
        SIMD::Mathematics.rmsnorm_f64(inplace_src, inplace_src, w_orig, backend: backend)
        n.times { |i| (inplace_src[i] - expected[i]).abs.should be <= 1.0e-13_f64 }

        inplace_w = w_orig.dup
        SIMD::Mathematics.rmsnorm_f64(inplace_w, src_orig, inplace_w, backend: backend)
        n.times { |i| (inplace_w[i] - expected[i]).abs.should be <= 1.0e-13_f64 }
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
      short = Slice(Float64).new(4, 1.0_f64)

      expect_raises(ArgumentError) { SIMD::Mathematics.rmsnorm_f64(empty_ro, empty_rw) }
      expect_raises(ArgumentError) { SIMD::Mathematics.rmsnorm_f64(ro, c) }
      expect_raises(ArgumentError) { SIMD::Mathematics.rmsnorm_f64(empty_rw, empty_rw, eps: -1.0e-5_f64) }
      expect_raises(ArgumentError) { SIMD::Mathematics.rmsnorm_f64(empty_rw, empty_rw, eps: Float64::NAN) }
      expect_raises(ArgumentError) { SIMD::Mathematics.rmsnorm_f64(neg, neg) }
      expect_raises(ArgumentError) { SIMD::Mathematics.rmsnorm_f64(a, short) }
      expect_raises(ArgumentError) { SIMD::Mathematics.rmsnorm_f64(a, c, short) }
      expect_raises(ArgumentError) { SIMD::Mathematics.rmsnorm_f64(a, b) }
      expect_raises(ArgumentError) { SIMD::Mathematics.rmsnorm_f64(a, c, b) }

      sizes = [0, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 33, 143]
      Test::Support.with_guarded_start do |src_start|
        Test::Support.with_guarded_start do |dst_start|
          Test::Support.with_guarded_start do |w_start|
            sizes.each do |n|
              src = Slice(Float64).new(src_start.as(Float64*), n)
              dst = Slice(Float64).new(dst_start.as(Float64*), n)
              w = Slice(Float64).new(w_start.as(Float64*), n)
              n.times do |i|
                src[i] = -2.0_f64 + i.to_f64 * 0.25_f64
                w[i] = 1.25_f64
              end
              norm_active_backends.each do |backend|
                SIMD::Mathematics.rmsnorm_f64(dst, src, nil, backend: backend)
                SIMD::Mathematics.rmsnorm_f64(dst, src, w, backend: backend)
              end
            end
          end
        end
      end

      Test::Support.with_guarded_end do |src_end|
        Test::Support.with_guarded_end do |dst_end|
          Test::Support.with_guarded_end do |w_end|
            sizes.each do |n|
              bytes = n * sizeof(Float64)
              src = Slice(Float64).new((src_end - bytes).as(Float64*), n)
              dst = Slice(Float64).new((dst_end - bytes).as(Float64*), n)
              w = Slice(Float64).new((w_end - bytes).as(Float64*), n)
              n.times do |i|
                src[i] = -2.0_f64 + i.to_f64 * 0.25_f64
                w[i] = 1.25_f64
              end
              norm_active_backends.each do |backend|
                SIMD::Mathematics.rmsnorm_f64(dst, src, nil, backend: backend)
                SIMD::Mathematics.rmsnorm_f64(dst, src, w, backend: backend)
              end
            end
          end
        end
      end
    end
  end

  describe "layernorm_f32" do
    it "matches Float64 reference across lengths 0..135, 300 and 1025, all 4 affine combos, and all backends" do
      canary = 0x5A5A_5A5A_u32.unsafe_as(Float32)
      lengths = (0..135).to_a + [300, 1025]
      eps = 1.0e-5_f32

      lengths.each do |n|
        src = Slice(Float32).new(n) { |i| (((i * 31) % 97) - 48).to_f32 * 0.19_f32 }
        weight = Slice(Float32).new(n) { |i| 0.6_f32 + ((i * 13) % 23).to_f32 * 0.09_f32 }
        bias = Slice(Float32).new(n) { |i| -0.5_f32 + ((i * 19) % 29).to_f32 * 0.04_f32 }
        ref_src = Slice(Float64).new(n) { |i| src[i].to_f64 }
        ref_w = Slice(Float64).new(n) { |i| weight[i].to_f64 }
        ref_b = Slice(Float64).new(n) { |i| bias[i].to_f64 }

        [{false, false}, {true, false}, {false, true}, {true, true}].each do |use_w, use_b|
          w_arg = use_w ? weight : nil
          b_arg = use_b ? bias : nil
          ref = ref_layernorm_f64(ref_src, use_w ? ref_w : nil, use_b ? ref_b : nil, eps.to_f64)

          norm_active_backends.each do |backend|
            buf = Slice(Float32).new(n + 1, canary)
            dst = buf[0, n]
            SIMD::Mathematics.layernorm_f32(dst, src, w_arg, b_arg, eps: eps, backend: backend)
            buf[n].unsafe_as(UInt32).should eq(canary.unsafe_as(UInt32))
            n.times do |i|
              (dst[i].to_f64 - ref[i]).abs.should be <= 1.0e-5_f64
            end
          end
        end
      end
    end

    it "avoids catastrophic cancellation on large mean offset (1e6 + x) and handles extreme magnitudes" do
      n = 41
      x = Slice(Float32).new(n) { |i| ((i % 9) - 4).to_f32 * 0.25_f32 }
      shifted = Slice(Float32).new(n) { |i| 1.0e6_f32 + x[i] }
      ref_src = Slice(Float64).new(n) { |i| shifted[i].to_f64 }
      ref = ref_layernorm_f64(ref_src, nil, nil, 1.0e-5_f64)
      dst = Slice(Float32).new(n, 0.0_f32)

      norm_active_backends.each do |backend|
        SIMD::Mathematics.layernorm_f32(dst, shifted, eps: 1.0e-5_f32, backend: backend)
        n.times do |i|
          (dst[i].to_f64 - ref[i]).abs.should be <= 1.0e-5_f64
        end
      end

      large = Slice(Float32).new(n) { |i| i.even? ? 1.0e20_f32 : -1.0e20_f32 }
      ref_large = ref_layernorm_f64(Slice(Float64).new(n) { |i| large[i].to_f64 }, nil, nil, 1.0e-5_f64)
      tiny = Slice(Float32).new(n) { |i| i.even? ? 1.0e-25_f32 : -1.0e-25_f32 }
      ref_tiny = ref_layernorm_f64(Slice(Float64).new(n) { |i| tiny[i].to_f64 }, nil, nil, 0.0_f64)

      norm_active_backends.each do |backend|
        SIMD::Mathematics.layernorm_f32(dst, large, eps: 1.0e-5_f32, backend: backend)
        n.times do |i|
          dst[i].finite?.should be_true
          (dst[i].to_f64 - ref_large[i]).abs.should be <= 1.0e-5_f64
        end

        SIMD::Mathematics.layernorm_f32(dst, tiny, eps: 0.0_f32, backend: backend)
        n.times do |i|
          dst[i].finite?.should be_true
          (dst[i].to_f64 - ref_tiny[i]).abs.should be <= 1.0e-5_f64
        end
      end
    end

    it "handles constant vectors (var == 0), eps == 0, NaN/sNaN, +/-Inf, and exact in-place aliasing" do
      n = 23
      const_v = Slice(Float32).new(n, 7.25_f32)
      bias = Slice(Float32).new(n) { |i| -1.0_f32 + i.to_f32 * 0.1_f32 }
      dst = Slice(Float32).new(n, 0.0_f32)

      norm_active_backends.each do |backend|
        SIMD::Mathematics.layernorm_f32(dst, const_v, nil, bias, eps: 1.0e-5_f32, backend: backend)
        n.times { |i| (dst[i] - bias[i]).abs.should be <= 1.0e-6_f32 }

        SIMD::Mathematics.layernorm_f32(dst, const_v, eps: 0.0_f32, backend: backend)
        n.times { |i| norm_quiet_nan_f32?(dst[i]).should be_true }

        snan = 0x7f80_0001_u32.unsafe_as(Float32)
        with_snan = Slice(Float32).new(n) { |i| i == 10 ? snan : 2.0_f32 }
        SIMD::Mathematics.layernorm_f32(dst, with_snan, backend: backend)
        n.times { |i| norm_quiet_nan_f32?(dst[i]).should be_true }

        with_inf = Slice(Float32).new(n) { |i| i == 4 ? Float32::INFINITY : 1.0_f32 }
        SIMD::Mathematics.layernorm_f32(dst, with_inf, backend: backend)
        n.times { |i| norm_quiet_nan_f32?(dst[i]).should be_true }
      end

      src_orig = Slice(Float32).new(n) { |i| -3.0_f32 + i.to_f32 * 0.3_f32 }
      w_orig = Slice(Float32).new(n) { |i| 0.5_f32 + (i % 7).to_f32 * 0.15_f32 }
      b_orig = Slice(Float32).new(n) { |i| -0.4_f32 + (i % 5).to_f32 * 0.2_f32 }
      expected = Slice(Float32).new(n, 0.0_f32)
      SIMD::Mathematics.layernorm_f32(expected, src_orig, w_orig, b_orig, backend: SIMD::Backend::Scalar)

      norm_active_backends.each do |backend|
        in_src = src_orig.dup
        SIMD::Mathematics.layernorm_f32(in_src, in_src, w_orig, b_orig, backend: backend)
        n.times { |i| (in_src[i] - expected[i]).abs.should be <= 1.0e-5_f32 }

        in_w = w_orig.dup
        SIMD::Mathematics.layernorm_f32(in_w, src_orig, in_w, b_orig, backend: backend)
        n.times { |i| (in_w[i] - expected[i]).abs.should be <= 1.0e-5_f32 }

        in_b = b_orig.dup
        SIMD::Mathematics.layernorm_f32(in_b, src_orig, w_orig, in_b, backend: backend)
        n.times { |i| (in_b[i] - expected[i]).abs.should be <= 1.0e-5_f32 }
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
      short = Slice(Float32).new(4, 1.0_f32)

      expect_raises(ArgumentError) { SIMD::Mathematics.layernorm_f32(empty_ro, empty_rw) }
      expect_raises(ArgumentError) { SIMD::Mathematics.layernorm_f32(ro, c) }
      expect_raises(ArgumentError) { SIMD::Mathematics.layernorm_f32(empty_rw, empty_rw, eps: -1.0e-5_f32) }
      expect_raises(ArgumentError) { SIMD::Mathematics.layernorm_f32(empty_rw, empty_rw, eps: Float32::NAN) }
      expect_raises(ArgumentError) { SIMD::Mathematics.layernorm_f32(neg, neg) }
      expect_raises(ArgumentError) { SIMD::Mathematics.layernorm_f32(a, short) }
      expect_raises(ArgumentError) { SIMD::Mathematics.layernorm_f32(a, c, short, nil) }
      expect_raises(ArgumentError) { SIMD::Mathematics.layernorm_f32(a, c, nil, short) }
      expect_raises(ArgumentError) { SIMD::Mathematics.layernorm_f32(a, b) }
      expect_raises(ArgumentError) { SIMD::Mathematics.layernorm_f32(a, c, b, nil) }
      expect_raises(ArgumentError) { SIMD::Mathematics.layernorm_f32(a, c, nil, b) }

      sizes = [0, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 33, 143]
      Test::Support.with_guarded_start do |src_start|
        Test::Support.with_guarded_start do |dst_start|
          Test::Support.with_guarded_start do |w_start|
            Test::Support.with_guarded_start do |b_start|
              sizes.each do |n|
                src = Slice(Float32).new(src_start.as(Float32*), n)
                dst = Slice(Float32).new(dst_start.as(Float32*), n)
                w = Slice(Float32).new(w_start.as(Float32*), n)
                bi = Slice(Float32).new(b_start.as(Float32*), n)
                n.times do |i|
                  src[i] = -2.0_f32 + i.to_f32 * 0.25_f32
                  w[i] = 1.25_f32
                  bi[i] = -0.5_f32
                end
                norm_active_backends.each do |backend|
                  SIMD::Mathematics.layernorm_f32(dst, src, nil, nil, backend: backend)
                  SIMD::Mathematics.layernorm_f32(dst, src, w, nil, backend: backend)
                  SIMD::Mathematics.layernorm_f32(dst, src, nil, bi, backend: backend)
                  SIMD::Mathematics.layernorm_f32(dst, src, w, bi, backend: backend)
                end
              end
            end
          end
        end
      end

      Test::Support.with_guarded_end do |src_end|
        Test::Support.with_guarded_end do |dst_end|
          Test::Support.with_guarded_end do |w_end|
            Test::Support.with_guarded_end do |b_end|
              sizes.each do |n|
                bytes = n * sizeof(Float32)
                src = Slice(Float32).new((src_end - bytes).as(Float32*), n)
                dst = Slice(Float32).new((dst_end - bytes).as(Float32*), n)
                w = Slice(Float32).new((w_end - bytes).as(Float32*), n)
                bi = Slice(Float32).new((b_end - bytes).as(Float32*), n)
                n.times do |i|
                  src[i] = -2.0_f32 + i.to_f32 * 0.25_f32
                  w[i] = 1.25_f32
                  bi[i] = -0.5_f32
                end
                norm_active_backends.each do |backend|
                  SIMD::Mathematics.layernorm_f32(dst, src, nil, nil, backend: backend)
                  SIMD::Mathematics.layernorm_f32(dst, src, w, nil, backend: backend)
                  SIMD::Mathematics.layernorm_f32(dst, src, nil, bi, backend: backend)
                  SIMD::Mathematics.layernorm_f32(dst, src, w, bi, backend: backend)
                end
              end
            end
          end
        end
      end
    end
  end

  describe "layernorm_f64" do
    it "matches reference across lengths 0..135, 300 and 1025, all 4 affine combos, and all backends" do
      canary = 0x5A5A_5A5A_5A5A_5A5A_u64.unsafe_as(Float64)
      lengths = (0..135).to_a + [300, 1025]
      eps = 1.0e-5_f64

      lengths.each do |n|
        src = Slice(Float64).new(n) { |i| (((i * 31) % 97) - 48).to_f64 * 0.19_f64 }
        weight = Slice(Float64).new(n) { |i| 0.6_f64 + ((i * 13) % 23).to_f64 * 0.09_f64 }
        bias = Slice(Float64).new(n) { |i| -0.5_f64 + ((i * 19) % 29).to_f64 * 0.04_f64 }

        [{false, false}, {true, false}, {false, true}, {true, true}].each do |use_w, use_b|
          w_arg = use_w ? weight : nil
          b_arg = use_b ? bias : nil
          ref = ref_layernorm_f64(src, w_arg, b_arg, eps)

          norm_active_backends.each do |backend|
            buf = Slice(Float64).new(n + 1, canary)
            dst = buf[0, n]
            SIMD::Mathematics.layernorm_f64(dst, src, w_arg, b_arg, eps: eps, backend: backend)
            buf[n].unsafe_as(UInt64).should eq(canary.unsafe_as(UInt64))
            n.times do |i|
              (dst[i] - ref[i]).abs.should be <= 1.0e-12_f64
            end
          end
        end
      end
    end

    it "avoids catastrophic cancellation on large mean offset (1e6 + x), handles constant/NaN/Inf, and in-place aliasing" do
      n = 41
      x = Slice(Float64).new(n) { |i| ((i % 9) - 4).to_f64 * 0.25_f64 }
      shifted = Slice(Float64).new(n) { |i| 1.0e6_f64 + x[i] }
      ref = ref_layernorm_f64(x, nil, nil, 1.0e-5_f64)
      dst = Slice(Float64).new(n, 0.0_f64)

      norm_active_backends.each do |backend|
        SIMD::Mathematics.layernorm_f64(dst, shifted, eps: 1.0e-5_f64, backend: backend)
        n.times do |i|
          (dst[i] - ref[i]).abs.should be <= 1.0e-9_f64
        end
      end

      const_v = Slice(Float64).new(n, 9.5_f64)
      bias = Slice(Float64).new(n) { |i| -1.0_f64 + i.to_f64 * 0.1_f64 }
      norm_active_backends.each do |backend|
        SIMD::Mathematics.layernorm_f64(dst, const_v, nil, bias, eps: 1.0e-5_f64, backend: backend)
        n.times { |i| (dst[i] - bias[i]).abs.should be <= 1.0e-14_f64 }

        SIMD::Mathematics.layernorm_f64(dst, const_v, eps: 0.0_f64, backend: backend)
        n.times { |i| norm_quiet_nan_f64?(dst[i]).should be_true }

        snan = 0x7ff0_0000_0000_0001_u64.unsafe_as(Float64)
        with_snan = Slice(Float64).new(n) { |i| i == 19 ? snan : 2.0_f64 }
        SIMD::Mathematics.layernorm_f64(dst, with_snan, backend: backend)
        n.times { |i| norm_quiet_nan_f64?(dst[i]).should be_true }

        with_inf = Slice(Float64).new(n) { |i| i == 6 ? -Float64::INFINITY : 1.0_f64 }
        SIMD::Mathematics.layernorm_f64(dst, with_inf, backend: backend)
        n.times { |i| norm_quiet_nan_f64?(dst[i]).should be_true }
      end

      src_orig = Slice(Float64).new(n) { |i| -3.0_f64 + i.to_f64 * 0.3_f64 }
      w_orig = Slice(Float64).new(n) { |i| 0.5_f64 + (i % 7).to_f64 * 0.15_f64 }
      b_orig = Slice(Float64).new(n) { |i| -0.4_f64 + (i % 5).to_f64 * 0.2_f64 }
      expected = Slice(Float64).new(n, 0.0_f64)
      SIMD::Mathematics.layernorm_f64(expected, src_orig, w_orig, b_orig, backend: SIMD::Backend::Scalar)

      norm_active_backends.each do |backend|
        in_src = src_orig.dup
        SIMD::Mathematics.layernorm_f64(in_src, in_src, w_orig, b_orig, backend: backend)
        n.times { |i| (in_src[i] - expected[i]).abs.should be <= 1.0e-12_f64 }

        in_w = w_orig.dup
        SIMD::Mathematics.layernorm_f64(in_w, src_orig, in_w, b_orig, backend: backend)
        n.times { |i| (in_w[i] - expected[i]).abs.should be <= 1.0e-12_f64 }

        in_b = b_orig.dup
        SIMD::Mathematics.layernorm_f64(in_b, src_orig, w_orig, in_b, backend: backend)
        n.times { |i| (in_b[i] - expected[i]).abs.should be <= 1.0e-12_f64 }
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
      short = Slice(Float64).new(4, 1.0_f64)

      expect_raises(ArgumentError) { SIMD::Mathematics.layernorm_f64(empty_ro, empty_rw) }
      expect_raises(ArgumentError) { SIMD::Mathematics.layernorm_f64(ro, c) }
      expect_raises(ArgumentError) { SIMD::Mathematics.layernorm_f64(empty_rw, empty_rw, eps: -1.0e-5_f64) }
      expect_raises(ArgumentError) { SIMD::Mathematics.layernorm_f64(empty_rw, empty_rw, eps: Float64::NAN) }
      expect_raises(ArgumentError) { SIMD::Mathematics.layernorm_f64(neg, neg) }
      expect_raises(ArgumentError) { SIMD::Mathematics.layernorm_f64(a, short) }
      expect_raises(ArgumentError) { SIMD::Mathematics.layernorm_f64(a, c, short, nil) }
      expect_raises(ArgumentError) { SIMD::Mathematics.layernorm_f64(a, c, nil, short) }
      expect_raises(ArgumentError) { SIMD::Mathematics.layernorm_f64(a, b) }
      expect_raises(ArgumentError) { SIMD::Mathematics.layernorm_f64(a, c, b, nil) }
      expect_raises(ArgumentError) { SIMD::Mathematics.layernorm_f64(a, c, nil, b) }

      sizes = [0, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 33, 143]
      Test::Support.with_guarded_start do |src_start|
        Test::Support.with_guarded_start do |dst_start|
          Test::Support.with_guarded_start do |w_start|
            Test::Support.with_guarded_start do |b_start|
              sizes.each do |n|
                src = Slice(Float64).new(src_start.as(Float64*), n)
                dst = Slice(Float64).new(dst_start.as(Float64*), n)
                w = Slice(Float64).new(w_start.as(Float64*), n)
                bi = Slice(Float64).new(b_start.as(Float64*), n)
                n.times do |i|
                  src[i] = -2.0_f64 + i.to_f64 * 0.25_f64
                  w[i] = 1.25_f64
                  bi[i] = -0.5_f64
                end
                norm_active_backends.each do |backend|
                  SIMD::Mathematics.layernorm_f64(dst, src, nil, nil, backend: backend)
                  SIMD::Mathematics.layernorm_f64(dst, src, w, nil, backend: backend)
                  SIMD::Mathematics.layernorm_f64(dst, src, nil, bi, backend: backend)
                  SIMD::Mathematics.layernorm_f64(dst, src, w, bi, backend: backend)
                end
              end
            end
          end
        end
      end

      Test::Support.with_guarded_end do |src_end|
        Test::Support.with_guarded_end do |dst_end|
          Test::Support.with_guarded_end do |w_end|
            Test::Support.with_guarded_end do |b_end|
              sizes.each do |n|
                bytes = n * sizeof(Float64)
                src = Slice(Float64).new((src_end - bytes).as(Float64*), n)
                dst = Slice(Float64).new((dst_end - bytes).as(Float64*), n)
                w = Slice(Float64).new((w_end - bytes).as(Float64*), n)
                bi = Slice(Float64).new((b_end - bytes).as(Float64*), n)
                n.times do |i|
                  src[i] = -2.0_f64 + i.to_f64 * 0.25_f64
                  w[i] = 1.25_f64
                  bi[i] = -0.5_f64
                end
                norm_active_backends.each do |backend|
                  SIMD::Mathematics.layernorm_f64(dst, src, nil, nil, backend: backend)
                  SIMD::Mathematics.layernorm_f64(dst, src, w, nil, backend: backend)
                  SIMD::Mathematics.layernorm_f64(dst, src, nil, bi, backend: backend)
                  SIMD::Mathematics.layernorm_f64(dst, src, w, bi, backend: backend)
                end
              end
            end
          end
        end
      end
    end
  end

  # NEON's reductions run eight accumulators from 128 Float32 or 16 Float64
  # elements, x86's four (Float32) or eight (Float64) vectors a step from 64
  # or 128. At 141 the positions below 64 reach every accumulator of every
  # tier's first step; 70, 139 and 140 reach the later steps, the one-vector
  # loops and the scalar tail.
  describe "NaN inside the long reduction loops" do
    it "makes every rmsnorm and layernorm output NaN" do
      n = 141
      [0, 2, 4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32, 40, 48, 56, 70, 139, 140].each do |pos|
        s32 = Slice(Float32).new(n) { |i| i == pos ? Float32::NAN : 0.5_f32 + (i % 5).to_f32 }
        s64 = Slice(Float64).new(n) { |i| i == pos ? Float64::NAN : 0.5_f64 + (i % 5).to_f64 }
        d32 = Slice(Float32).new(n, 0.0_f32)
        d64 = Slice(Float64).new(n, 0.0_f64)
        norm_active_backends.each do |backend|
          SIMD::Mathematics.rmsnorm_f32(d32, s32, backend: backend)
          d32.all?(&.nan?).should be_true
          SIMD::Mathematics.layernorm_f32(d32, s32, backend: backend)
          d32.all?(&.nan?).should be_true
          SIMD::Mathematics.rmsnorm_f64(d64, s64, backend: backend)
          d64.all?(&.nan?).should be_true
          SIMD::Mathematics.layernorm_f64(d64, s64, backend: backend)
          d64.all?(&.nan?).should be_true
        end
      end
    end
  end

  {% if flag?(:x86_64) %}
    describe "SIMD_DISABLE_FEATURES fallback tiers" do
      # Tagged `no-avx512-children`: its masks remove all of AVX-512, so the
      # children run what a CPU without it runs; CI skips it under Intel SDE.
      it "passes rmsnorm and layernorm under SIMD_DISABLE_FEATURES=avx512, fma, and avx512,fma", tags: "no-avx512-children" do
        next if ENV["TRACK4_NORM_SUBPROC"]? == "1"
        exe = Process.executable_path
        next unless exe

        ["avx512", "fma", "avx512,fma"].each do |mask|
          out_io = IO::Memory.new
          err_io = IO::Memory.new
          status = Process.run(
            exe,
            args: ["--location", "#{__FILE__}:#{TRACK4_NORM_SPEC_LINE}", "-e", "matches"],
            env: {"SIMD_DISABLE_FEATURES" => mask, "TRACK4_NORM_SUBPROC" => "1"},
            output: out_io,
            error: err_io
          )
          status.success?.should be_true, "norm specs failed under SIMD_DISABLE_FEATURES=#{mask}: #{out_io} #{err_io}"
        end
      end
    end
  {% end %}
end
