require "./spec-helper"
require "./support/guard-page"

private def ulp_diff_f64(actual : Float64, expected : Float64) : UInt64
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

private def quiet_nan?(x : Float64) : Bool
  x.nan? && (x.unsafe_as(UInt64) & 0x0008_0000_0000_0000_u64) != 0_u64
end

private def ref_sigmoid_f64(x : Float64) : Float64
  return x + x if x.nan?
  if x >= 0.0_f64
    1.0_f64 / (1.0_f64 + ::Math.exp(-x))
  else
    e = ::Math.exp(x)
    e / (1.0_f64 + e)
  end
end

# Auto and all supported explicit backends, including SSE41 and AVX512.
# For nonempty inputs, explicit requests select the best eligible kernel
# at or below the requested tier (docs/PLAN.md D4).
private def active_math_f64_backends : Array(SIMD::Backend)
  [SIMD::Backend::Auto] + explicit_backends
end

describe SIMD::Mathematics do
  describe "exp_f64" do
    it "meets <= 2 ULP across dense [-746, +710] sweep including subnormals" do
      n = 8192
      src = Slice(Float64).new(n) do |i|
        -746.0_f64 + (1456.0_f64 * i.to_f64) / (n - 1).to_f64
      end
      dst = Slice(Float64).new(n, 0.0_f64)

      active_math_f64_backends.each do |backend|
        SIMD::Mathematics.exp_f64(dst, src, backend: backend)
        max_ulp = 0_u64
        n.times do |i|
          u = ulp_diff_f64(dst[i], ::Math.exp(src[i]))
          max_ulp = u if u > max_ulp
        end
        max_ulp.should be <= 2_u64
      end
    end

    it "handles exact overflow/underflow boundaries, +/-0.0, +/-Inf, +/-sNaN, qNaN, and subnormals" do
      pos_snan = 0x7ff0_0000_0000_0001_u64.unsafe_as(Float64)
      neg_snan = 0xfff0_0000_0000_0001_u64.unsafe_as(Float64)
      inputs = [
        0.0_f64,
        -0.0_f64,
        Float64::MIN_POSITIVE / 16.0_f64,
        -(Float64::MIN_POSITIVE / 16.0_f64),
        0x4086_2e42_fefa_39ef_u64.unsafe_as(Float64), # largest finite exp input (~709.7827)
        0x4086_2e42_fefa_39f0_u64.unsafe_as(Float64), # exact overflow boundary -> +Inf
        709.78_f64,
        710.0_f64,
        1000.0_f64,
        Float64::INFINITY,
        0xc087_4910_d52d_3051_u64.unsafe_as(Float64), # smallest subnormal-producing input (~-745.1332)
        0xc087_4910_d52d_3052_u64.unsafe_as(Float64), # exact underflow boundary -> +0.0
        -745.13_f64,
        -746.0_f64,
        -1000.0_f64,
        -Float64::INFINITY,
        pos_snan,
        neg_snan,
        Float64::NAN,
        -720.0_f64, # subnormal output
      ]
      src = Slice(Float64).new(inputs.size) { |i| inputs[i] }
      dst = Slice(Float64).new(inputs.size, 0.0_f64)

      active_math_f64_backends.each do |backend|
        SIMD::Mathematics.exp_f64(dst, src, backend: backend)
        dst[0].should eq(1.0_f64)
        dst[1].should eq(1.0_f64)
        dst[5].should eq(Float64::INFINITY)
        dst[7].should eq(Float64::INFINITY)
        dst[8].should eq(Float64::INFINITY)
        dst[9].should eq(Float64::INFINITY)
        dst[11].unsafe_as(UInt64).should eq(0x0000_0000_0000_0000_u64)
        dst[13].unsafe_as(UInt64).should eq(0x0000_0000_0000_0000_u64)
        dst[14].unsafe_as(UInt64).should eq(0x0000_0000_0000_0000_u64)
        dst[15].unsafe_as(UInt64).should eq(0x0000_0000_0000_0000_u64)
        quiet_nan?(dst[16]).should be_true
        quiet_nan?(dst[17]).should be_true
        quiet_nan?(dst[18]).should be_true
        [2, 3, 4, 6, 10, 12, 19].each do |idx|
          ulp_diff_f64(dst[idx], ::Math.exp(src[idx])).should be <= 2_u64
        end
      end
    end
  end

  describe "log_f64" do
    it "meets <= 2 ULP across dense normal, subnormal, and near-1.0 sweeps" do
      vals = Array(Float64).new(8192)
      # Subnormals
      512.times do |i|
        bits = 1_u64 + (i.to_u64 * 0x000f_ffff_ffff_ffff_u64 // 512_u64)
        vals << bits.unsafe_as(Float64)
      end
      # Near 1.0
      512.times do |i|
        delta = i.to_i64 - 256_i64
        bits = (0x3ff0_0000_0000_0000_u64.to_i64 + delta).to_u64
        vals << bits.unsafe_as(Float64)
      end
      # Full positive normal range
      7168.times do |i|
        e = 1_u64 + ((i.to_u64 * 2045_u64) // 7168_u64)
        m_hi = (i.to_u64 &* 2654435761_u64) & 0xFFFF_FFFF_u64
        m_lo = (i.to_u64 &* 1013904223_u64) & 0x000F_FFFF_u64
        m = (m_hi << 20) | m_lo
        vals << ((e << 52) | m).unsafe_as(Float64)
      end
      src = Slice(Float64).new(vals.size) { |i| vals[i] }
      dst = Slice(Float64).new(vals.size, 0.0_f64)

      active_math_f64_backends.each do |backend|
        SIMD::Mathematics.log_f64(dst, src, backend: backend)
        max_ulp = 0_u64
        vals.size.times do |i|
          u = ulp_diff_f64(dst[i], ::Math.log(src[i]))
          max_ulp = u if u > max_ulp
        end
        max_ulp.should be <= 2_u64
      end
    end

    it "handles +/-0.0 -> -Inf, < 0 -> qNaN, +Inf -> +Inf, +/-sNaN/qNaN -> qNaN, subnormals" do
      pos_snan = 0x7ff0_0000_0000_0001_u64.unsafe_as(Float64)
      neg_snan = 0xfff0_0000_0000_0001_u64.unsafe_as(Float64)
      inputs = [
        0.0_f64,
        -0.0_f64,
        -Float64::MIN_POSITIVE / 16.0_f64,
        -1.0_f64,
        -Float64::INFINITY,
        Float64::INFINITY,
        pos_snan,
        neg_snan,
        Float64::NAN,
        1.0_f64,
        Float64::MIN_POSITIVE,
        Float64::MIN_POSITIVE / 16.0_f64,
        0x0000_0000_0000_0001_u64.unsafe_as(Float64), # smallest positive subnormal
        Float64::MAX,
        0.5_f64,
        2.0_f64,
        ::Math::E,
        0.7071067811865476_f64,
      ]
      src = Slice(Float64).new(inputs.size) { |i| inputs[i] }
      dst = Slice(Float64).new(inputs.size, 0.0_f64)

      active_math_f64_backends.each do |backend|
        SIMD::Mathematics.log_f64(dst, src, backend: backend)
        dst[0].should eq(-Float64::INFINITY)
        dst[1].should eq(-Float64::INFINITY)
        quiet_nan?(dst[2]).should be_true
        quiet_nan?(dst[3]).should be_true
        quiet_nan?(dst[4]).should be_true
        dst[5].should eq(Float64::INFINITY)
        quiet_nan?(dst[6]).should be_true
        quiet_nan?(dst[7]).should be_true
        quiet_nan?(dst[8]).should be_true
        dst[9].should eq(0.0_f64)
        (10...inputs.size).each do |idx|
          ulp_diff_f64(dst[idx], ::Math.log(src[idx])).should be <= 2_u64
        end
      end
    end
  end

  describe "tanh_f64" do
    it "meets <= 3 ULP across [-22, +22] and preserves -0.0, +/-1.0 saturation, +/-Inf, +/-sNaN/qNaN" do
      n = 8192
      src = Slice(Float64).new(n) do |i|
        -22.0_f64 + (44.0_f64 * i.to_f64) / (n - 1).to_f64
      end
      dst = Slice(Float64).new(n, 0.0_f64)

      active_math_f64_backends.each do |backend|
        SIMD::Mathematics.tanh_f64(dst, src, backend: backend)
        max_ulp = 0_u64
        n.times do |i|
          u = ulp_diff_f64(dst[i], ::Math.tanh(src[i]))
          max_ulp = u if u > max_ulp
        end
        max_ulp.should be <= 3_u64
      end

      pos_snan = 0x7ff0_0000_0000_0001_u64.unsafe_as(Float64)
      neg_snan = 0xfff0_0000_0000_0001_u64.unsafe_as(Float64)
      specials = [
        0.0_f64, -0.0_f64,
        Float64::MIN_POSITIVE / 16.0_f64, -(Float64::MIN_POSITIVE / 16.0_f64),
        0.4999999999999999_f64, -0.4999999999999999_f64,
        0.5_f64, -0.5_f64,
        19.5_f64, -19.5_f64,
        20.0_f64, -20.0_f64,
        1000.0_f64, -1000.0_f64,
        Float64::INFINITY, -Float64::INFINITY,
        pos_snan, neg_snan, Float64::NAN,
        1.25_f64,
      ]
      sp_src = Slice(Float64).new(specials.size) { |i| specials[i] }
      sp_dst = Slice(Float64).new(specials.size, 0.0_f64)

      active_math_f64_backends.each do |backend|
        SIMD::Mathematics.tanh_f64(sp_dst, sp_src, backend: backend)
        sp_dst[0].unsafe_as(UInt64).should eq(0x0000_0000_0000_0000_u64)
        sp_dst[1].unsafe_as(UInt64).should eq(0x8000_0000_0000_0000_u64)
        sp_dst[10].should eq(1.0_f64)
        sp_dst[11].should eq(-1.0_f64)
        sp_dst[12].should eq(1.0_f64)
        sp_dst[13].should eq(-1.0_f64)
        sp_dst[14].should eq(1.0_f64)
        sp_dst[15].should eq(-1.0_f64)
        quiet_nan?(sp_dst[16]).should be_true
        quiet_nan?(sp_dst[17]).should be_true
        quiet_nan?(sp_dst[18]).should be_true
        [2, 3, 4, 5, 6, 7, 8, 9, 19].each do |idx|
          ulp_diff_f64(sp_dst[idx], ::Math.tanh(sp_src[idx])).should be <= 3_u64
        end
      end
    end
  end

  describe "sigmoid_f64" do
    it "meets <= 3 ULP across [-1000, +1000] without overflow and handles +/-Inf, +/-sNaN/qNaN" do
      n = 8192
      src = Slice(Float64).new(n) do |i|
        -1000.0_f64 + (2000.0_f64 * i.to_f64) / (n - 1).to_f64
      end
      dst = Slice(Float64).new(n, 0.0_f64)

      active_math_f64_backends.each do |backend|
        SIMD::Mathematics.sigmoid_f64(dst, src, backend: backend)
        max_ulp = 0_u64
        n.times do |i|
          u = ulp_diff_f64(dst[i], ref_sigmoid_f64(src[i]))
          max_ulp = u if u > max_ulp
        end
        max_ulp.should be <= 3_u64
      end

      pos_snan = 0x7ff0_0000_0000_0001_u64.unsafe_as(Float64)
      neg_snan = 0xfff0_0000_0000_0001_u64.unsafe_as(Float64)
      specials = [
        0.0_f64, -0.0_f64,
        40.0_f64, 709.78_f64, 1000.0_f64, Float64::INFINITY,
        -720.0_f64, -745.13_f64, -746.0_f64, -1000.0_f64, -Float64::INFINITY,
        pos_snan, neg_snan, Float64::NAN,
        1.0_f64, -1.0_f64,
      ]
      sp_src = Slice(Float64).new(specials.size) { |i| specials[i] }
      sp_dst = Slice(Float64).new(specials.size, 0.0_f64)

      active_math_f64_backends.each do |backend|
        SIMD::Mathematics.sigmoid_f64(sp_dst, sp_src, backend: backend)
        sp_dst[0].should eq(0.5_f64)
        sp_dst[1].should eq(0.5_f64)
        sp_dst[2].should eq(1.0_f64)
        sp_dst[3].should eq(1.0_f64)
        sp_dst[4].should eq(1.0_f64)
        sp_dst[5].should eq(1.0_f64)
        sp_dst[8].unsafe_as(UInt64).should eq(0x0000_0000_0000_0000_u64)
        sp_dst[9].unsafe_as(UInt64).should eq(0x0000_0000_0000_0000_u64)
        sp_dst[10].unsafe_as(UInt64).should eq(0x0000_0000_0000_0000_u64)
        quiet_nan?(sp_dst[11]).should be_true
        quiet_nan?(sp_dst[12]).should be_true
        quiet_nan?(sp_dst[13]).should be_true
        [6, 7, 14, 15].each do |idx|
          ulp_diff_f64(sp_dst[idx], ref_sigmoid_f64(sp_src[idx])).should be <= 3_u64
        end
      end
    end
  end

  describe "size sweeps 0..135 and in-place aliasing" do
    it "produces accurate results across all sizes 0..135 with trailing canary across all backends" do
      canary = 0x7FEF_1234_5678_9ABC_u64.unsafe_as(Float64)
      (0..135).each do |n|
        src = Slice(Float64).new(n) { |i| ((i % 29) - 14).to_f64 * 0.37_f64 }
        pos_src = Slice(Float64).new(n) { |i| 0.05_f64 + (i.to_f64 + 1.0_f64) * 0.25_f64 }
        buf = Slice(Float64).new(n + 1, canary)
        dst = buf[0, n]

        active_math_f64_backends.each do |backend|
          SIMD::Mathematics.exp_f64(dst, src, backend: backend)
          buf[n].unsafe_as(UInt64).should eq(canary.unsafe_as(UInt64))
          n.times { |i| ulp_diff_f64(dst[i], ::Math.exp(src[i])).should be <= 2_u64 }

          SIMD::Mathematics.log_f64(dst, pos_src, backend: backend)
          buf[n].unsafe_as(UInt64).should eq(canary.unsafe_as(UInt64))
          n.times { |i| ulp_diff_f64(dst[i], ::Math.log(pos_src[i])).should be <= 2_u64 }

          SIMD::Mathematics.tanh_f64(dst, src, backend: backend)
          buf[n].unsafe_as(UInt64).should eq(canary.unsafe_as(UInt64))
          n.times { |i| ulp_diff_f64(dst[i], ::Math.tanh(src[i])).should be <= 3_u64 }

          SIMD::Mathematics.sigmoid_f64(dst, src, backend: backend)
          buf[n].unsafe_as(UInt64).should eq(canary.unsafe_as(UInt64))
          n.times { |i| ulp_diff_f64(dst[i], ref_sigmoid_f64(src[i])).should be <= 3_u64 }
        end
      end
    end

    it "supports exact in-place dst == src for all 4 functions" do
      n = 39
      orig = Slice(Float64).new(n) { |i| 0.1_f64 + i.to_f64 * 0.35_f64 }
      ref_out = Slice(Float64).new(n, 0.0_f64)

      active_math_f64_backends.each do |backend|
        work = orig.dup
        SIMD::Mathematics.exp_f64(ref_out, orig, backend: backend)
        SIMD::Mathematics.exp_f64(work, work, backend: backend)
        n.times { |i| work[i].unsafe_as(UInt64).should eq(ref_out[i].unsafe_as(UInt64)) }

        work = orig.dup
        SIMD::Mathematics.log_f64(ref_out, orig, backend: backend)
        SIMD::Mathematics.log_f64(work, work, backend: backend)
        n.times { |i| work[i].unsafe_as(UInt64).should eq(ref_out[i].unsafe_as(UInt64)) }

        work = orig.dup
        SIMD::Mathematics.tanh_f64(ref_out, orig, backend: backend)
        SIMD::Mathematics.tanh_f64(work, work, backend: backend)
        n.times { |i| work[i].unsafe_as(UInt64).should eq(ref_out[i].unsafe_as(UInt64)) }

        work = orig.dup
        SIMD::Mathematics.sigmoid_f64(ref_out, orig, backend: backend)
        SIMD::Mathematics.sigmoid_f64(work, work, backend: backend)
        n.times { |i| work[i].unsafe_as(UInt64).should eq(ref_out[i].unsafe_as(UInt64)) }
      end
    end
  end

  describe "validation, empty read-only dst rejection, and guard pages" do
    it "rejects negative lengths, length mismatches, read-only dst (including empty), partial overlaps, and invalid backends" do
      buf = Slice(Float64).new(16, 1.0_f64)
      ro = Slice(Float64).new(buf.to_unsafe, 16, read_only: true)
      empty_ro = Slice(Float64).new(buf.to_unsafe, 0, read_only: true)
      empty_rw = Slice(Float64).empty
      neg = Slice(Float64).new(buf.to_unsafe, -1)
      a = buf[0, 8]
      b = buf[4, 8]
      d = Slice(Float64).new(4, 1.0_f64)

      # Empty read-only dst rejected
      expect_raises(ArgumentError) { SIMD::Mathematics.exp_f64(empty_ro, empty_rw) }
      expect_raises(ArgumentError) { SIMD::Mathematics.log_f64(empty_ro, empty_rw) }
      expect_raises(ArgumentError) { SIMD::Mathematics.tanh_f64(empty_ro, empty_rw) }
      expect_raises(ArgumentError) { SIMD::Mathematics.sigmoid_f64(empty_ro, empty_rw) }

      # Non-empty read-only dst rejected
      expect_raises(ArgumentError) { SIMD::Mathematics.exp_f64(ro, buf) }
      expect_raises(ArgumentError) { SIMD::Mathematics.log_f64(ro, buf) }
      expect_raises(ArgumentError) { SIMD::Mathematics.tanh_f64(ro, buf) }
      expect_raises(ArgumentError) { SIMD::Mathematics.sigmoid_f64(ro, buf) }

      # Negative length
      expect_raises(ArgumentError) { SIMD::Mathematics.exp_f64(neg, neg) }
      expect_raises(ArgumentError) { SIMD::Mathematics.log_f64(neg, a) }
      expect_raises(ArgumentError) { SIMD::Mathematics.tanh_f64(a, neg) }
      expect_raises(ArgumentError) { SIMD::Mathematics.sigmoid_f64(neg, neg) }

      # Length mismatch
      expect_raises(ArgumentError) { SIMD::Mathematics.exp_f64(a, d) }
      expect_raises(ArgumentError) { SIMD::Mathematics.log_f64(a, d) }
      expect_raises(ArgumentError) { SIMD::Mathematics.tanh_f64(a, d) }
      expect_raises(ArgumentError) { SIMD::Mathematics.sigmoid_f64(a, d) }

      # Partial overlap
      expect_raises(ArgumentError) { SIMD::Mathematics.exp_f64(a, b) }
      expect_raises(ArgumentError) { SIMD::Mathematics.log_f64(a, b) }
      expect_raises(ArgumentError) { SIMD::Mathematics.tanh_f64(a, b) }
      expect_raises(ArgumentError) { SIMD::Mathematics.sigmoid_f64(a, b) }

      # Invalid backend validated even on empty slices
      {% if flag?(:x86_64) %}
        expect_raises(ArgumentError) { SIMD::Mathematics.exp_f64(empty_rw, empty_rw, backend: SIMD::Backend::NEON) }
        expect_raises(ArgumentError) { SIMD::Mathematics.log_f64(empty_rw, empty_rw, backend: SIMD::Backend::NEON) }
        expect_raises(ArgumentError) { SIMD::Mathematics.tanh_f64(empty_rw, empty_rw, backend: SIMD::Backend::NEON) }
        expect_raises(ArgumentError) { SIMD::Mathematics.sigmoid_f64(empty_rw, empty_rw, backend: SIMD::Backend::NEON) }
      {% elsif flag?(:aarch64) %}
        expect_raises(ArgumentError) { SIMD::Mathematics.exp_f64(empty_rw, empty_rw, backend: SIMD::Backend::AVX2) }
        expect_raises(ArgumentError) { SIMD::Mathematics.log_f64(empty_rw, empty_rw, backend: SIMD::Backend::AVX2) }
        expect_raises(ArgumentError) { SIMD::Mathematics.tanh_f64(empty_rw, empty_rw, backend: SIMD::Backend::AVX2) }
        expect_raises(ArgumentError) { SIMD::Mathematics.sigmoid_f64(empty_rw, empty_rw, backend: SIMD::Backend::AVX2) }
      {% end %}
    end

    it "never over-reads or over-writes past guarded page boundaries (start and end)" do
      sizes = [0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 33]

      Test::Support.with_guarded_start do |src_start|
        Test::Support.with_guarded_start do |dst_start|
          sizes.each do |n|
            src = Slice(Float64).new(src_start.as(Float64*), n)
            dst = Slice(Float64).new(dst_start.as(Float64*), n)
            n.times { |i| src[i] = 0.25_f64 + i.to_f64 * 0.15_f64 }
            active_math_f64_backends.each do |backend|
              SIMD::Mathematics.exp_f64(dst, src, backend: backend)
              SIMD::Mathematics.log_f64(dst, src, backend: backend)
              SIMD::Mathematics.tanh_f64(dst, src, backend: backend)
              SIMD::Mathematics.sigmoid_f64(dst, src, backend: backend)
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
            n.times { |i| src[i] = 0.25_f64 + i.to_f64 * 0.15_f64 }
            active_math_f64_backends.each do |backend|
              SIMD::Mathematics.exp_f64(dst, src, backend: backend)
              SIMD::Mathematics.log_f64(dst, src, backend: backend)
              SIMD::Mathematics.tanh_f64(dst, src, backend: backend)
              SIMD::Mathematics.sigmoid_f64(dst, src, backend: backend)
            end
          end
        end
      end
    end
  end

  describe "sin_f64, cos_f64, and sincos_f64" do
    it "meets <= 2 ULP across dense [-100, +100] sweep" do
      n = 8192
      src = Slice(Float64).new(n) do |i|
        -100.0_f64 + (200.0_f64 * i.to_f64) / (n - 1).to_f64
      end
      s_dst = Slice(Float64).new(n, 0.0_f64)
      c_dst = Slice(Float64).new(n, 0.0_f64)
      sc_s = Slice(Float64).new(n, 0.0_f64)
      sc_c = Slice(Float64).new(n, 0.0_f64)

      active_math_f64_backends.each do |backend|
        SIMD::Mathematics.sin_f64(s_dst, src, backend: backend)
        SIMD::Mathematics.cos_f64(c_dst, src, backend: backend)
        SIMD::Mathematics.sincos_f64(sc_s, sc_c, src, backend: backend)
        max_s = 0_u64
        max_c = 0_u64
        n.times do |i|
          rs = ::Math.sin(src[i])
          rc = ::Math.cos(src[i])
          us = ulp_diff_f64(s_dst[i], rs)
          uc = ulp_diff_f64(c_dst[i], rc)
          max_s = us if us > max_s
          max_c = uc if uc > max_c
          sc_s[i].unsafe_as(UInt64).should eq(s_dst[i].unsafe_as(UInt64))
          sc_c[i].unsafe_as(UInt64).should eq(c_dst[i].unsafe_as(UInt64))
        end
        max_s.should be <= 2_u64
        max_c.should be <= 2_u64
      end
    end

    it "meets <= 2 ULP near multiples of pi/2 up to 16384.0 and handles large arguments 1e5, 1e9" do
      vals = Array(Float64).new
      pio2 = ::Math::PI / 2.0_f64
      [1, 2, 3, 4, 7, 15, 31, 63, 127, 255, 511, 1023, 2047, 4095, 8191, 10429, 10430].each do |k|
        base = k.to_f64 * pio2
        ubase = base.unsafe_as(UInt64)
        (-2_i64..2_i64).each do |delta|
          v = (ubase.to_i64 + delta).to_u64.unsafe_as(Float64)
          vals << v
          vals << -v
        end
      end
      # Boundary around 16384.0 and large arguments (Payne-Hanek scalar fallback)
      vals.concat([
        16383.999999999998_f64, -16383.999999999998_f64,
        16384.0_f64, -16384.0_f64,
        16384.000000000004_f64, -16384.000000000004_f64,
        1.0e5_f64, -1.0e5_f64,
        1.0e9_f64, -1.0e9_f64,
        1.0e12_f64, -1.0e12_f64,
      ])
      src = Slice(Float64).new(vals.size) { |i| vals[i] }
      s_dst = Slice(Float64).new(vals.size, 0.0_f64)
      c_dst = Slice(Float64).new(vals.size, 0.0_f64)
      sc_s = Slice(Float64).new(vals.size, 0.0_f64)
      sc_c = Slice(Float64).new(vals.size, 0.0_f64)

      active_math_f64_backends.each do |backend|
        SIMD::Mathematics.sin_f64(s_dst, src, backend: backend)
        SIMD::Mathematics.cos_f64(c_dst, src, backend: backend)
        SIMD::Mathematics.sincos_f64(sc_s, sc_c, src, backend: backend)
        vals.size.times do |i|
          rs = ::Math.sin(src[i])
          rc = ::Math.cos(src[i])
          ulp_diff_f64(s_dst[i], rs).should be <= 2_u64
          ulp_diff_f64(c_dst[i], rc).should be <= 2_u64
          ulp_diff_f64(sc_s[i], rs).should be <= 2_u64
          ulp_diff_f64(sc_c[i], rc).should be <= 2_u64
        end
      end
    end

    it "preserves +/-0.0 sign, handles subnormals, +/-Inf -> qNaN, and quiets +/-sNaN/qNaN" do
      pos_snan = 0x7ff0_0000_0000_0001_u64.unsafe_as(Float64)
      neg_snan = 0xfff0_0000_0000_0001_u64.unsafe_as(Float64)
      sub_pos = Float64::MIN_POSITIVE / 16.0_f64
      sub_neg = -sub_pos
      min_sub = 0x0000_0000_0000_0001_u64.unsafe_as(Float64)
      inputs = [
        0.0_f64, -0.0_f64,
        sub_pos, sub_neg,
        min_sub, -min_sub,
        0.5_f64, -0.5_f64,
        Float64::INFINITY, -Float64::INFINITY,
        pos_snan, neg_snan, Float64::NAN,
        1.25_f64, -1.25_f64,
        1.0e5_f64,
      ]
      src = Slice(Float64).new(inputs.size) { |i| inputs[i] }
      s_dst = Slice(Float64).new(inputs.size, 0.0_f64)
      c_dst = Slice(Float64).new(inputs.size, 0.0_f64)
      sc_s = Slice(Float64).new(inputs.size, 0.0_f64)
      sc_c = Slice(Float64).new(inputs.size, 0.0_f64)

      active_math_f64_backends.each do |backend|
        SIMD::Mathematics.sin_f64(s_dst, src, backend: backend)
        SIMD::Mathematics.cos_f64(c_dst, src, backend: backend)
        SIMD::Mathematics.sincos_f64(sc_s, sc_c, src, backend: backend)

        # +0.0 and -0.0 exact bit patterns
        s_dst[0].unsafe_as(UInt64).should eq(0x0000_0000_0000_0000_u64)
        s_dst[1].unsafe_as(UInt64).should eq(0x8000_0000_0000_0000_u64)
        sc_s[0].unsafe_as(UInt64).should eq(0x0000_0000_0000_0000_u64)
        sc_s[1].unsafe_as(UInt64).should eq(0x8000_0000_0000_0000_u64)
        c_dst[0].should eq(1.0_f64)
        c_dst[1].should eq(1.0_f64)
        sc_c[0].should eq(1.0_f64)
        sc_c[1].should eq(1.0_f64)

        # Subnormals and finite normals (+/-0.5, +/-1.25, 1e5)
        [2, 3, 4, 5, 6, 7, 13, 14, 15].each do |idx|
          ulp_diff_f64(s_dst[idx], ::Math.sin(src[idx])).should be <= 2_u64
          ulp_diff_f64(c_dst[idx], ::Math.cos(src[idx])).should be <= 2_u64
          ulp_diff_f64(sc_s[idx], ::Math.sin(src[idx])).should be <= 2_u64
          ulp_diff_f64(sc_c[idx], ::Math.cos(src[idx])).should be <= 2_u64
        end

        # +/-Inf, +/-sNaN, qNaN -> quieted qNaN
        [8, 9, 10, 11, 12].each do |idx|
          quiet_nan?(s_dst[idx]).should be_true
          quiet_nan?(c_dst[idx]).should be_true
          quiet_nan?(sc_s[idx]).should be_true
          quiet_nan?(sc_c[idx]).should be_true
        end
      end
    end

    it "passes size sweep 0..135 with trailing canary across all backends" do
      canary = 0x7FEF_1234_5678_9ABC_u64.unsafe_as(Float64)
      (0..135).each do |n|
        src = Slice(Float64).new(n) do |i|
          i == 19 ? 1.0e5_f64 : (((i % 37) - 18).to_f64 * 0.43_f64)
        end
        s_buf = Slice(Float64).new(n + 1, canary)
        c_buf = Slice(Float64).new(n + 1, canary)
        s_dst = s_buf[0, n]
        c_dst = c_buf[0, n]

        active_math_f64_backends.each do |backend|
          SIMD::Mathematics.sin_f64(s_dst, src, backend: backend)
          s_buf[n].unsafe_as(UInt64).should eq(canary.unsafe_as(UInt64))
          n.times { |i| ulp_diff_f64(s_dst[i], ::Math.sin(src[i])).should be <= 2_u64 }

          SIMD::Mathematics.cos_f64(c_dst, src, backend: backend)
          c_buf[n].unsafe_as(UInt64).should eq(canary.unsafe_as(UInt64))
          n.times { |i| ulp_diff_f64(c_dst[i], ::Math.cos(src[i])).should be <= 2_u64 }

          SIMD::Mathematics.sincos_f64(s_dst, c_dst, src, backend: backend)
          s_buf[n].unsafe_as(UInt64).should eq(canary.unsafe_as(UInt64))
          c_buf[n].unsafe_as(UInt64).should eq(canary.unsafe_as(UInt64))
          n.times do |i|
            ulp_diff_f64(s_dst[i], ::Math.sin(src[i])).should be <= 2_u64
            ulp_diff_f64(c_dst[i], ::Math.cos(src[i])).should be <= 2_u64
          end
        end
      end
    end

    it "supports exact in-place aliasing for sin_f64, cos_f64, and sincos_f64" do
      n = 39
      orig = Slice(Float64).new(n) { |i| i == 11 ? 1.0e5_f64 : (-3.5_f64 + i.to_f64 * 0.27_f64) }
      ref_s = Slice(Float64).new(n, 0.0_f64)
      ref_c = Slice(Float64).new(n, 0.0_f64)

      active_math_f64_backends.each do |backend|
        SIMD::Mathematics.sincos_f64(ref_s, ref_c, orig, backend: backend)

        work = orig.dup
        SIMD::Mathematics.sin_f64(work, work, backend: backend)
        n.times { |i| work[i].unsafe_as(UInt64).should eq(ref_s[i].unsafe_as(UInt64)) }

        work = orig.dup
        SIMD::Mathematics.cos_f64(work, work, backend: backend)
        n.times { |i| work[i].unsafe_as(UInt64).should eq(ref_c[i].unsafe_as(UInt64)) }

        # sincos_f64 with sin_dst == src
        sin_in = orig.dup
        cos_out = Slice(Float64).new(n, 0.0_f64)
        SIMD::Mathematics.sincos_f64(sin_in, cos_out, sin_in, backend: backend)
        n.times do |i|
          sin_in[i].unsafe_as(UInt64).should eq(ref_s[i].unsafe_as(UInt64))
          cos_out[i].unsafe_as(UInt64).should eq(ref_c[i].unsafe_as(UInt64))
        end

        # sincos_f64 with cos_dst == src
        sin_out = Slice(Float64).new(n, 0.0_f64)
        cos_in = orig.dup
        SIMD::Mathematics.sincos_f64(sin_out, cos_in, cos_in, backend: backend)
        n.times do |i|
          sin_out[i].unsafe_as(UInt64).should eq(ref_s[i].unsafe_as(UInt64))
          cos_in[i].unsafe_as(UInt64).should eq(ref_c[i].unsafe_as(UInt64))
        end
      end
    end

    it "enforces validation, read-only dst rejection, and sincos_f64 overlap rules" do
      buf = Slice(Float64).new(24, 1.0_f64)
      ro = Slice(Float64).new(buf.to_unsafe, 8, read_only: true)
      empty_ro = Slice(Float64).new(buf.to_unsafe, 0, read_only: true)
      empty_rw = Slice(Float64).empty
      neg = Slice(Float64).new(buf.to_unsafe, -1)
      a = buf[0, 8]
      b = buf[4, 8]
      c = buf[12, 8]
      d = Slice(Float64).new(4, 1.0_f64)

      # Empty read-only dst rejected
      expect_raises(ArgumentError) { SIMD::Mathematics.sin_f64(empty_ro, empty_rw) }
      expect_raises(ArgumentError) { SIMD::Mathematics.cos_f64(empty_ro, empty_rw) }
      expect_raises(ArgumentError) { SIMD::Mathematics.sincos_f64(empty_ro, empty_rw, empty_rw) }
      expect_raises(ArgumentError) { SIMD::Mathematics.sincos_f64(empty_rw, empty_ro, empty_rw) }

      # Non-empty read-only dst rejected
      expect_raises(ArgumentError) { SIMD::Mathematics.sin_f64(ro, c) }
      expect_raises(ArgumentError) { SIMD::Mathematics.cos_f64(ro, c) }
      expect_raises(ArgumentError) { SIMD::Mathematics.sincos_f64(ro, a, c) }
      expect_raises(ArgumentError) { SIMD::Mathematics.sincos_f64(a, ro, c) }

      # Negative length
      expect_raises(ArgumentError) { SIMD::Mathematics.sin_f64(neg, neg) }
      expect_raises(ArgumentError) { SIMD::Mathematics.cos_f64(neg, neg) }
      expect_raises(ArgumentError) { SIMD::Mathematics.sincos_f64(neg, neg, neg) }

      # Length mismatch
      expect_raises(ArgumentError) { SIMD::Mathematics.sin_f64(a, d) }
      expect_raises(ArgumentError) { SIMD::Mathematics.cos_f64(a, d) }
      expect_raises(ArgumentError) { SIMD::Mathematics.sincos_f64(a, c, d) }
      expect_raises(ArgumentError) { SIMD::Mathematics.sincos_f64(a, d, c) }
      expect_raises(ArgumentError) { SIMD::Mathematics.sincos_f64(d, a, c) }

      # Partial overlap
      expect_raises(ArgumentError) { SIMD::Mathematics.sin_f64(a, b) }
      expect_raises(ArgumentError) { SIMD::Mathematics.cos_f64(a, b) }
      expect_raises(ArgumentError) { SIMD::Mathematics.sincos_f64(a, c, b) }
      expect_raises(ArgumentError) { SIMD::Mathematics.sincos_f64(c, a, b) }

      # Any overlap between sin_dst and cos_dst rejected (exact and partial)
      expect_raises(ArgumentError) { SIMD::Mathematics.sincos_f64(a, a, c) }
      expect_raises(ArgumentError) { SIMD::Mathematics.sincos_f64(a, b, c) }

      # Invalid backend validated even on empty slices
      {% if flag?(:x86_64) %}
        expect_raises(ArgumentError) { SIMD::Mathematics.sin_f64(empty_rw, empty_rw, backend: SIMD::Backend::NEON) }
        expect_raises(ArgumentError) { SIMD::Mathematics.cos_f64(empty_rw, empty_rw, backend: SIMD::Backend::NEON) }
        expect_raises(ArgumentError) { SIMD::Mathematics.sincos_f64(empty_rw, empty_rw, empty_rw, backend: SIMD::Backend::NEON) }
      {% elsif flag?(:aarch64) %}
        expect_raises(ArgumentError) { SIMD::Mathematics.sin_f64(empty_rw, empty_rw, backend: SIMD::Backend::AVX2) }
        expect_raises(ArgumentError) { SIMD::Mathematics.cos_f64(empty_rw, empty_rw, backend: SIMD::Backend::AVX2) }
        expect_raises(ArgumentError) { SIMD::Mathematics.sincos_f64(empty_rw, empty_rw, empty_rw, backend: SIMD::Backend::AVX2) }
      {% end %}
    end

    it "never over-reads or over-writes past guarded page boundaries (start and end)" do
      sizes = [0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 33]

      Test::Support.with_guarded_start do |src_start|
        Test::Support.with_guarded_start do |sin_start|
          Test::Support.with_guarded_start do |cos_start|
            sizes.each do |n|
              src = Slice(Float64).new(src_start.as(Float64*), n)
              sin_dst = Slice(Float64).new(sin_start.as(Float64*), n)
              cos_dst = Slice(Float64).new(cos_start.as(Float64*), n)
              n.times { |i| src[i] = i == 9 ? 1.0e5_f64 : (0.25_f64 + i.to_f64 * 0.15_f64) }
              active_math_f64_backends.each do |backend|
                SIMD::Mathematics.sin_f64(sin_dst, src, backend: backend)
                SIMD::Mathematics.cos_f64(cos_dst, src, backend: backend)
                SIMD::Mathematics.sincos_f64(sin_dst, cos_dst, src, backend: backend)
              end
            end
          end
        end
      end

      Test::Support.with_guarded_end do |src_end|
        Test::Support.with_guarded_end do |sin_end|
          Test::Support.with_guarded_end do |cos_end|
            sizes.each do |n|
              bytes = n * sizeof(Float64)
              src = Slice(Float64).new((src_end - bytes).as(Float64*), n)
              sin_dst = Slice(Float64).new((sin_end - bytes).as(Float64*), n)
              cos_dst = Slice(Float64).new((cos_end - bytes).as(Float64*), n)
              n.times { |i| src[i] = i == 9 ? 1.0e5_f64 : (0.25_f64 + i.to_f64 * 0.15_f64) }
              active_math_f64_backends.each do |backend|
                SIMD::Mathematics.sin_f64(sin_dst, src, backend: backend)
                SIMD::Mathematics.cos_f64(cos_dst, src, backend: backend)
                SIMD::Mathematics.sincos_f64(sin_dst, cos_dst, src, backend: backend)
              end
            end
          end
        end
      end
    end
  end
end
