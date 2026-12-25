require "./spec-helper"

private def ulp_diff_f32(actual : Float32, expected : Float32) : UInt32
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
  # Treat +0.0 and -0.0 as 0 ULP apart unless sign is explicitly checked.
  if (a_bits & 0x7FFF_FFFF_u32) == 0_u32 && (e_bits & 0x7FFF_FFFF_u32) == 0_u32
    return 0_u32
  end
  a_ord = (a_bits & 0x8000_0000_u32) != 0_u32 ? ~a_bits : (a_bits | 0x8000_0000_u32)
  e_ord = (e_bits & 0x8000_0000_u32) != 0_u32 ? ~e_bits : (e_bits | 0x8000_0000_u32)
  a_ord >= e_ord ? (a_ord - e_ord) : (e_ord - a_ord)
end

private def ref_exp_f32(x : Float32) : Float32
  ::Math.exp(x.to_f64).to_f32!
end

private def ref_log_f32(x : Float32) : Float32
  ::Math.log(x.to_f64).to_f32
end

private def ref_sin_f32(x : Float32) : Float32
  ::Math.sin(x.to_f64).to_f32
end

private def ref_cos_f32(x : Float32) : Float32
  ::Math.cos(x.to_f64).to_f32
end

private def ref_tanh_f32(x : Float32) : Float32
  ::Math.tanh(x.to_f64).to_f32
end

private def ref_sigmoid_f32(x : Float32) : Float32
  return x if x.nan?
  xd = x.to_f64
  if xd >= 0.0_f64
    (1.0_f64 / (1.0_f64 + ::Math.exp(-xd))).to_f32
  else
    e = ::Math.exp(xd)
    (e / (1.0_f64 + e)).to_f32
  end
end

# Auto and every explicit backend this CPU accepts. For nonempty inputs,
# explicit requests select the best kernel at or below the requested tier
# (docs/PLAN.md D4).
private def active_math_backends : Array(SIMD::Backend)
  [SIMD::Backend::Auto] + explicit_backends
end

private def exp_log_ulp_limit(backend : SIMD::Backend) : UInt32
  return 1_u32 if backend.scalar?
  {% if flag?(:x86_64) %}
    if backend.auto? || backend.avx512?
      return SIMD::CPU.avx512? || SIMD::CPU.fma? ? 1_u32 : 3_u32
    elsif backend.avx2?
      return SIMD::CPU.fma? ? 1_u32 : 3_u32
    else
      return 3_u32
    end
  {% else %}
    1_u32
  {% end %}
end

# These sweep tolerances allow 3 ULP on non-FMA x86 vector paths and 2 elsewhere.
private def tanh_sigmoid_ulp_limit(backend : SIMD::Backend) : UInt32
  return 2_u32 if backend.scalar?
  {% if flag?(:x86_64) %}
    if backend.auto? || backend.avx512?
      return SIMD::CPU.avx512? || SIMD::CPU.fma? ? 2_u32 : 3_u32
    elsif backend.avx2?
      return SIMD::CPU.fma? ? 2_u32 : 3_u32
    else
      return 3_u32
    end
  {% else %}
    2_u32
  {% end %}
end

describe SIMD::Mathematics do
  describe "exp_f32" do
    it "meets ULP bounds across dense [-105, +90] sweep including subnormals" do
      n = 4096
      src = Slice(Float32).new(n) do |i|
        -105.0_f32 + (195.0_f32 * i.to_f32) / (n - 1).to_f32
      end
      dst = Slice(Float32).new(n, 0.0_f32)

      active_math_backends.each do |backend|
        SIMD::Mathematics.exp_f32(dst, src, backend: backend)
        limit = exp_log_ulp_limit(backend)
        max_ulp = 0_u32
        n.times do |i|
          u = ulp_diff_f32(dst[i], ref_exp_f32(src[i]))
          max_ulp = u if u > max_ulp
        end
        max_ulp.should be <= limit
      end
    end

    it "handles exact overflow/underflow boundaries, +/-0.0, +/-Inf, NaN, and subnormal inputs" do
      inputs = [
        0.0_f32,
        -0.0_f32,
        Float32::MIN_POSITIVE / 16.0_f32,
        -(Float32::MIN_POSITIVE / 16.0_f32),
        0x42b17217_u32.unsafe_as(Float32), # largest finite exp input
        0x42b17218_u32.unsafe_as(Float32), # exact overflow boundary -> +Inf
        89.0_f32,
        1000.0_f32,
        Float32::INFINITY,
        0xc2cff1b4_u32.unsafe_as(Float32), # smallest subnormal-producing input
        0xc2cff1b5_u32.unsafe_as(Float32), # exact underflow boundary -> +0.0
        -104.0_f32,
        -1000.0_f32,
        -Float32::INFINITY,
        Float32::NAN,
        1.0_f32,
        -1.0_f32,
        -95.0_f32, # subnormal output
      ]
      src = Slice(Float32).new(inputs.size) { |i| inputs[i] }
      dst = Slice(Float32).new(inputs.size, 0.0_f32)

      active_math_backends.each do |backend|
        SIMD::Mathematics.exp_f32(dst, src, backend: backend)
        dst[0].should eq(1.0_f32)
        dst[1].should eq(1.0_f32)
        dst[5].should eq(Float32::INFINITY)
        dst[6].should eq(Float32::INFINITY)
        dst[7].should eq(Float32::INFINITY)
        dst[8].should eq(Float32::INFINITY)
        dst[10].unsafe_as(UInt32).should eq(0x0000_0000_u32)
        dst[11].unsafe_as(UInt32).should eq(0x0000_0000_u32)
        dst[12].unsafe_as(UInt32).should eq(0x0000_0000_u32)
        dst[13].unsafe_as(UInt32).should eq(0x0000_0000_u32)
        dst[14].nan?.should be_true
        ulp_diff_f32(dst[4], ref_exp_f32(src[4])).should be <= exp_log_ulp_limit(backend)
        ulp_diff_f32(dst[17], ref_exp_f32(src[17])).should be <= exp_log_ulp_limit(backend)
      end
    end

    # The SVE kernel computes what the NEON kernel does on every element,
    # the last partial vector included (docs/PLAN.md D12). NEON leaves a
    # length's last 1-3 elements to libm, so it runs on the input padded to a
    # multiple of 4 and the first `n` results are compared. The inputs cycle
    # through the edge cases above and a dense sweep.
    it "matches padded NEON vector results bit for bit at explicit SVE, including partial vectors (D12)" do
      {% if flag?(:aarch64) %}
        if SIMD::CPU.supported?(SIMD::Backend::SVE)
          edges = [0.0_f32, -0.0_f32, Float32::MIN_POSITIVE / 16.0_f32, 0x42b17217_u32.unsafe_as(Float32),
                   0x42b17218_u32.unsafe_as(Float32), Float32::INFINITY, 0xc2cff1b4_u32.unsafe_as(Float32),
                   0xc2cff1b5_u32.unsafe_as(Float32), -Float32::INFINITY, Float32::NAN, -95.0_f32, 1000.0_f32]
          ((0..70).to_a + [127, 128, 129, 255, 257, 1023, 1025]).each do |n|
            padded = (n + 3) & ~3
            src = Slice(Float32).new(padded) do |i|
              i % 3 == 0 ? edges[(i // 3) % edges.size] : -105.0_f32 + (i * 7919 % 1951).to_f32 * 0.1_f32
            end
            neon = Slice(Float32).new(padded, 0.0_f32)
            sve = Slice(Float32).new(n, 0.0_f32)
            SIMD::Mathematics.exp_f32(neon, src, backend: SIMD::Backend::NEON)
            SIMD::Mathematics.exp_f32(sve, src[0, n], backend: SIMD::Backend::SVE)
            n.times do |i|
              next if sve[i].unsafe_as(UInt32) == neon[i].unsafe_as(UInt32)
              fail "n=#{n} i=#{i} x=#{src[i]}: SVE #{sve[i]} (0x#{sve[i].unsafe_as(UInt32).to_s(16)}), NEON #{neon[i]} (0x#{neon[i].unsafe_as(UInt32).to_s(16)})"
            end
          end
        end
      {% end %}
    end
  end

  describe "log_f32" do
    it "meets ULP bounds across dense log-spaced normal and subnormal sweep" do
      vals = Array(Float32).new(4096)
      # Subnormals
      256.times do |i|
        bits = (1_u32 + (i.to_u32 * 32767_u32)) & 0x007F_FFFF_u32
        vals << (bits == 0_u32 ? 1_u32 : bits).unsafe_as(Float32)
      end
      # Full positive normal range
      3840.times do |i|
        e = 1_u32 + ((i.to_u32 * 253_u32) // 3840_u32)
        m = (i.to_u32 &* 2654435761_u32) & 0x007F_FFFF_u32
        vals << ((e << 23) | m).unsafe_as(Float32)
      end
      src = Slice(Float32).new(vals.size) { |i| vals[i] }
      dst = Slice(Float32).new(vals.size, 0.0_f32)

      active_math_backends.each do |backend|
        SIMD::Mathematics.log_f32(dst, src, backend: backend)
        limit = exp_log_ulp_limit(backend)
        max_ulp = 0_u32
        vals.size.times do |i|
          u = ulp_diff_f32(dst[i], ref_log_f32(src[i]))
          max_ulp = u if u > max_ulp
        end
        max_ulp.should be <= limit
      end
    end

    it "handles +/-0.0 -> -Inf, < 0 -> NaN, +Inf -> +Inf, NaN -> NaN, 1.0 -> 0.0" do
      inputs = [
        0.0_f32,
        -0.0_f32,
        -1.0e-30_f32,
        -1.0_f32,
        -Float32::INFINITY,
        Float32::INFINITY,
        Float32::NAN,
        1.0_f32,
        Float32::MIN_POSITIVE,
        Float32::MIN_POSITIVE / 16.0_f32,
        0x0000_0001_u32.unsafe_as(Float32), # smallest subnormal
        Float32::MAX,
        0.5_f32,
        2.0_f32,
        ::Math::E.to_f32,
        0.70710677_f32,
      ]
      src = Slice(Float32).new(inputs.size) { |i| inputs[i] }
      dst = Slice(Float32).new(inputs.size, 0.0_f32)

      active_math_backends.each do |backend|
        SIMD::Mathematics.log_f32(dst, src, backend: backend)
        dst[0].should eq(-Float32::INFINITY)
        dst[1].should eq(-Float32::INFINITY)
        dst[2].nan?.should be_true
        dst[3].nan?.should be_true
        dst[4].nan?.should be_true
        dst[5].should eq(Float32::INFINITY)
        dst[6].nan?.should be_true
        dst[7].should eq(0.0_f32)
        [8, 9, 10, 11, 12, 13, 14, 15].each do |idx|
          ulp_diff_f32(dst[idx], ref_log_f32(src[idx])).should be <= exp_log_ulp_limit(backend)
        end
      end
    end
  end

  describe "sin_f32, cos_f32, and sincos_f32" do
    it "stays within 2 ULP on a dense sweep and near multiples of pi/2 up to 16384.0" do
      vals = Array(Float32).new
      # Dense sweep in [-100, +100]
      2048.times do |i|
        vals << (-100.0_f32 + (200.0_f32 * i.to_f32) / 2047.0_f32)
      end
      # Exact and perturbed multiples of pi/2 up to 16384.0 (tests the 4-part Cody-Waite reduction)
      pio2 = ::Math::PI / 2.0_f64
      [1, 2, 3, 4, 10, 50, 100, 500, 1000, 4000, 10000, 10430].each do |k|
        base = (k * pio2).to_f32
        [-base, base].each do |v|
          vals << v
          vals << (v.unsafe_as(UInt32) &+ 1_u32).unsafe_as(Float32)
          vals << (v.unsafe_as(UInt32) &- 1_u32).unsafe_as(Float32)
        end
      end
      vals << 16384.0_f32
      vals << -16384.0_f32

      src = Slice(Float32).new(vals.size) { |i| vals[i] }
      sin_out = Slice(Float32).new(vals.size, 0.0_f32)
      cos_out = Slice(Float32).new(vals.size, 0.0_f32)
      sc_sin = Slice(Float32).new(vals.size, 0.0_f32)
      sc_cos = Slice(Float32).new(vals.size, 0.0_f32)

      active_math_backends.each do |backend|
        SIMD::Mathematics.sin_f32(sin_out, src, backend: backend)
        SIMD::Mathematics.cos_f32(cos_out, src, backend: backend)
        SIMD::Mathematics.sincos_f32(sc_sin, sc_cos, src, backend: backend)

        max_sin = 0_u32
        max_cos = 0_u32
        vals.size.times do |i|
          us = ulp_diff_f32(sin_out[i], ref_sin_f32(src[i]))
          uc = ulp_diff_f32(cos_out[i], ref_cos_f32(src[i]))
          max_sin = us if us > max_sin
          max_cos = uc if uc > max_cos
          sc_sin[i].unsafe_as(UInt32).should eq(sin_out[i].unsafe_as(UInt32))
          sc_cos[i].unsafe_as(UInt32).should eq(cos_out[i].unsafe_as(UInt32))
        end
        max_sin.should be <= 2_u32
        max_cos.should be <= 2_u32
      end
    end

    it "preserves sin(-0.0) == -0.0 and handles |x| > 16384.0, +/-Inf, NaN via ::Math fallback" do
      inputs = [
        0.0_f32,
        -0.0_f32,
        16384.0_f32,
        -16384.0_f32,
        16385.0_f32,
        -16385.0_f32,
        1.0e6_f32,
        -1.0e6_f32,
        1.0e10_f32,
        -1.0e10_f32,
        Float32::INFINITY,
        -Float32::INFINITY,
        Float32::NAN,
        Float32::MIN_POSITIVE / 16.0_f32,
        -(Float32::MIN_POSITIVE / 16.0_f32),
        1.25_f32,
        -1.25_f32,
        3.1415927_f32,
      ]
      src = Slice(Float32).new(inputs.size) { |i| inputs[i] }
      sin_out = Slice(Float32).new(inputs.size, 0.0_f32)
      cos_out = Slice(Float32).new(inputs.size, 0.0_f32)
      sc_sin = Slice(Float32).new(inputs.size, 0.0_f32)
      sc_cos = Slice(Float32).new(inputs.size, 0.0_f32)

      active_math_backends.each do |backend|
        SIMD::Mathematics.sin_f32(sin_out, src, backend: backend)
        SIMD::Mathematics.cos_f32(cos_out, src, backend: backend)
        SIMD::Mathematics.sincos_f32(sc_sin, sc_cos, src, backend: backend)

        # Exact signed-zero preservation
        sin_out[0].unsafe_as(UInt32).should eq(0x0000_0000_u32)
        sin_out[1].unsafe_as(UInt32).should eq(0x8000_0000_u32)
        sc_sin[1].unsafe_as(UInt32).should eq(0x8000_0000_u32)
        cos_out[0].should eq(1.0_f32)
        cos_out[1].should eq(1.0_f32)
        sc_cos[1].should eq(1.0_f32)

        # +/-Inf and NaN -> NaN
        [10, 11, 12].each do |idx|
          sin_out[idx].nan?.should be_true
          cos_out[idx].nan?.should be_true
          sc_sin[idx].nan?.should be_true
          sc_cos[idx].nan?.should be_true
        end

        # Large arguments > 16384.0 match ::Math fallback
        [4, 5, 6, 7, 8, 9].each do |idx|
          ulp_diff_f32(sin_out[idx], ::Math.sin(src[idx])).should eq(0_u32)
          ulp_diff_f32(cos_out[idx], ::Math.cos(src[idx])).should eq(0_u32)
          ulp_diff_f32(sc_sin[idx], ::Math.sin(src[idx])).should eq(0_u32)
          ulp_diff_f32(sc_cos[idx], ::Math.cos(src[idx])).should eq(0_u32)
        end
      end
    end
  end

  describe "tanh_f32" do
    it "meets ULP bounds across all 3 regions and preserves tanh(-0.0) == -0.0" do
      n = 4096
      src = Slice(Float32).new(n) do |i|
        -12.0_f32 + (24.0_f32 * i.to_f32) / (n - 1).to_f32
      end
      dst = Slice(Float32).new(n, 0.0_f32)

      active_math_backends.each do |backend|
        SIMD::Mathematics.tanh_f32(dst, src, backend: backend)
        limit = tanh_sigmoid_ulp_limit(backend)
        max_ulp = 0_u32
        n.times do |i|
          u = ulp_diff_f32(dst[i], ref_tanh_f32(src[i]))
          max_ulp = u if u > max_ulp
        end
        max_ulp.should be <= limit
      end

      specials = [
        0.0_f32, -0.0_f32,
        Float32::MIN_POSITIVE / 16.0_f32, -(Float32::MIN_POSITIVE / 16.0_f32),
        0.4999999_f32, -0.4999999_f32, 0.5_f32, -0.5_f32,
        9.0_f32, -9.0_f32, 9.02_f32, -9.02_f32,
        100.0_f32, -100.0_f32,
        Float32::INFINITY, -Float32::INFINITY,
        Float32::NAN, 1.0_f32,
      ]
      sp_src = Slice(Float32).new(specials.size) { |i| specials[i] }
      sp_dst = Slice(Float32).new(specials.size, 0.0_f32)

      active_math_backends.each do |backend|
        SIMD::Mathematics.tanh_f32(sp_dst, sp_src, backend: backend)
        sp_dst[0].unsafe_as(UInt32).should eq(0x0000_0000_u32)
        sp_dst[1].unsafe_as(UInt32).should eq(0x8000_0000_u32)
        sp_dst[10].should eq(1.0_f32)
        sp_dst[11].should eq(-1.0_f32)
        sp_dst[12].should eq(1.0_f32)
        sp_dst[13].should eq(-1.0_f32)
        sp_dst[14].should eq(1.0_f32)
        sp_dst[15].should eq(-1.0_f32)
        sp_dst[16].nan?.should be_true
      end
    end
  end

  describe "sigmoid_f32" do
    it "meets the ULP limit on a sweep of [-110, +110] and handles infinities and NaN" do
      n = 4096
      src = Slice(Float32).new(n) do |i|
        -110.0_f32 + (220.0_f32 * i.to_f32) / (n - 1).to_f32
      end
      dst = Slice(Float32).new(n, 0.0_f32)

      active_math_backends.each do |backend|
        SIMD::Mathematics.sigmoid_f32(dst, src, backend: backend)
        limit = tanh_sigmoid_ulp_limit(backend)
        max_ulp = 0_u32
        n.times do |i|
          u = ulp_diff_f32(dst[i], ref_sigmoid_f32(src[i]))
          max_ulp = u if u > max_ulp
        end
        max_ulp.should be <= limit
      end

      specials = [
        0.0_f32, -0.0_f32, 16.64_f32, 110.0_f32, Float32::INFINITY,
        -95.0_f32, -104.0_f32, -110.0_f32, -Float32::INFINITY, Float32::NAN,
        1.0_f32, -1.0_f32, 2.5_f32, -2.5_f32, 8.0_f32, -8.0_f32,
      ]
      sp_src = Slice(Float32).new(specials.size) { |i| specials[i] }
      sp_dst = Slice(Float32).new(specials.size, 0.0_f32)

      active_math_backends.each do |backend|
        SIMD::Mathematics.sigmoid_f32(sp_dst, sp_src, backend: backend)
        sp_dst[0].should eq(0.5_f32)
        sp_dst[1].should eq(0.5_f32)
        sp_dst[2].should eq(1.0_f32)
        sp_dst[3].should eq(1.0_f32)
        sp_dst[4].should eq(1.0_f32)
        ulp_diff_f32(sp_dst[5], ref_sigmoid_f32(sp_src[5])).should be <= tanh_sigmoid_ulp_limit(backend)
        sp_dst[6].unsafe_as(UInt32).should eq(0x0000_0000_u32)
        sp_dst[7].unsafe_as(UInt32).should eq(0x0000_0000_u32)
        sp_dst[8].unsafe_as(UInt32).should eq(0x0000_0000_u32)
        sp_dst[9].nan?.should be_true
      end
    end
  end

  describe "size sweeps 0..129 and in-place aliasing" do
    it "produces accurate results across all sizes 0..129 with trailing canary protection" do
      canary = 0x7F7F_1234_u32.unsafe_as(Float32)
      (0..129).each do |n|
        src = Slice(Float32).new(n) { |i| ((i % 29) - 14).to_f32 * 0.37_f32 }
        pos_src = Slice(Float32).new(n) { |i| 0.05_f32 + (i.to_f32 + 1.0_f32) * 0.25_f32 }
        buf = Slice(Float32).new(n + 1, canary)
        dst = buf[0, n]
        buf2 = Slice(Float32).new(n + 1, canary)
        dst2 = buf2[0, n]

        SIMD::Mathematics.exp_f32(dst, src)
        buf[n].unsafe_as(UInt32).should eq(canary.unsafe_as(UInt32))
        n.times { |i| ulp_diff_f32(dst[i], ref_exp_f32(src[i])).should be <= exp_log_ulp_limit(SIMD::Backend::Auto) }

        SIMD::Mathematics.log_f32(dst, pos_src)
        buf[n].unsafe_as(UInt32).should eq(canary.unsafe_as(UInt32))
        n.times { |i| ulp_diff_f32(dst[i], ref_log_f32(pos_src[i])).should be <= exp_log_ulp_limit(SIMD::Backend::Auto) }

        SIMD::Mathematics.sincos_f32(dst, dst2, src)
        buf[n].unsafe_as(UInt32).should eq(canary.unsafe_as(UInt32))
        buf2[n].unsafe_as(UInt32).should eq(canary.unsafe_as(UInt32))
        n.times do |i|
          ulp_diff_f32(dst[i], ref_sin_f32(src[i])).should be <= 2_u32
          ulp_diff_f32(dst2[i], ref_cos_f32(src[i])).should be <= 2_u32
        end

        SIMD::Mathematics.tanh_f32(dst, src)
        buf[n].unsafe_as(UInt32).should eq(canary.unsafe_as(UInt32))
        n.times { |i| ulp_diff_f32(dst[i], ref_tanh_f32(src[i])).should be <= tanh_sigmoid_ulp_limit(SIMD::Backend::Auto) }

        SIMD::Mathematics.sigmoid_f32(dst, src)
        buf[n].unsafe_as(UInt32).should eq(canary.unsafe_as(UInt32))
        n.times { |i| ulp_diff_f32(dst[i], ref_sigmoid_f32(src[i])).should be <= tanh_sigmoid_ulp_limit(SIMD::Backend::Auto) }
      end
    end

    it "supports exact in-place dst == src for all 7 functions including fallback lanes" do
      n = 37
      orig = Slice(Float32).new(n) { |i| i == 19 ? 20000.0_f32 : (0.1_f32 + i.to_f32 * 0.2_f32) }
      ref_out = Slice(Float32).new(n, 0.0_f32)
      ref_out2 = Slice(Float32).new(n, 0.0_f32)

      active_math_backends.each do |backend|
        # Unary ops in-place
        work = orig.dup
        SIMD::Mathematics.exp_f32(ref_out, orig, backend: backend)
        SIMD::Mathematics.exp_f32(work, work, backend: backend)
        n.times { |i| work[i].unsafe_as(UInt32).should eq(ref_out[i].unsafe_as(UInt32)) }

        work = orig.dup
        SIMD::Mathematics.log_f32(ref_out, orig, backend: backend)
        SIMD::Mathematics.log_f32(work, work, backend: backend)
        n.times { |i| work[i].unsafe_as(UInt32).should eq(ref_out[i].unsafe_as(UInt32)) }

        work = orig.dup
        SIMD::Mathematics.sin_f32(ref_out, orig, backend: backend)
        SIMD::Mathematics.sin_f32(work, work, backend: backend)
        n.times { |i| work[i].unsafe_as(UInt32).should eq(ref_out[i].unsafe_as(UInt32)) }

        work = orig.dup
        SIMD::Mathematics.cos_f32(ref_out, orig, backend: backend)
        SIMD::Mathematics.cos_f32(work, work, backend: backend)
        n.times { |i| work[i].unsafe_as(UInt32).should eq(ref_out[i].unsafe_as(UInt32)) }

        work = orig.dup
        SIMD::Mathematics.tanh_f32(ref_out, orig, backend: backend)
        SIMD::Mathematics.tanh_f32(work, work, backend: backend)
        n.times { |i| work[i].unsafe_as(UInt32).should eq(ref_out[i].unsafe_as(UInt32)) }

        work = orig.dup
        SIMD::Mathematics.sigmoid_f32(ref_out, orig, backend: backend)
        SIMD::Mathematics.sigmoid_f32(work, work, backend: backend)
        n.times { |i| work[i].unsafe_as(UInt32).should eq(ref_out[i].unsafe_as(UInt32)) }

        # sincos_f32: sin_dst == src (disjoint cos_dst)
        SIMD::Mathematics.sincos_f32(ref_out, ref_out2, orig, backend: backend)
        work = orig.dup
        other = Slice(Float32).new(n, 0.0_f32)
        SIMD::Mathematics.sincos_f32(work, other, work, backend: backend)
        n.times do |i|
          work[i].unsafe_as(UInt32).should eq(ref_out[i].unsafe_as(UInt32))
          other[i].unsafe_as(UInt32).should eq(ref_out2[i].unsafe_as(UInt32))
        end

        # sincos_f32: cos_dst == src (disjoint sin_dst)
        work = orig.dup
        other = Slice(Float32).new(n, 0.0_f32)
        SIMD::Mathematics.sincos_f32(other, work, work, backend: backend)
        n.times do |i|
          other[i].unsafe_as(UInt32).should eq(ref_out[i].unsafe_as(UInt32))
          work[i].unsafe_as(UInt32).should eq(ref_out2[i].unsafe_as(UInt32))
        end
      end
    end
  end

  describe "validation and overlap checks before any write" do
    it "rejects negative lengths, length mismatches, read-only dst, and partial overlaps" do
      buf = Slice(Float32).new(16, 1.0_f32)
      ro = Slice(Float32).new(buf.to_unsafe, 16, read_only: true)
      neg = Slice(Float32).new(buf.to_unsafe, -1)
      a = buf[0, 8]
      b = buf[4, 8] # partial overlap with a
      c = Slice(Float32).new(8, 1.0_f32)
      d = Slice(Float32).new(4, 1.0_f32)

      # Negative length
      expect_raises(ArgumentError) { SIMD::Mathematics.exp_f32(neg, neg) }
      expect_raises(ArgumentError) { SIMD::Mathematics.log_f32(neg, a) }
      expect_raises(ArgumentError) { SIMD::Mathematics.sin_f32(a, neg) }
      expect_raises(ArgumentError) { SIMD::Mathematics.cos_f32(neg, neg) }
      expect_raises(ArgumentError) { SIMD::Mathematics.tanh_f32(neg, neg) }
      expect_raises(ArgumentError) { SIMD::Mathematics.sigmoid_f32(neg, neg) }
      expect_raises(ArgumentError) { SIMD::Mathematics.sincos_f32(neg, neg, neg) }

      # Length mismatch
      expect_raises(ArgumentError) { SIMD::Mathematics.exp_f32(a, d) }
      expect_raises(ArgumentError) { SIMD::Mathematics.sincos_f32(a, d, c) }
      expect_raises(ArgumentError) { SIMD::Mathematics.sincos_f32(d, a, c) }

      # Read-only destination
      expect_raises(ArgumentError) { SIMD::Mathematics.exp_f32(ro, buf) }
      expect_raises(ArgumentError) { SIMD::Mathematics.log_f32(ro, buf) }
      expect_raises(ArgumentError) { SIMD::Mathematics.sin_f32(ro, buf) }
      expect_raises(ArgumentError) { SIMD::Mathematics.cos_f32(ro, buf) }
      expect_raises(ArgumentError) { SIMD::Mathematics.tanh_f32(ro, buf) }
      expect_raises(ArgumentError) { SIMD::Mathematics.sigmoid_f32(ro, buf) }
      expect_raises(ArgumentError) { SIMD::Mathematics.sincos_f32(ro, buf, buf) }
      expect_raises(ArgumentError) { SIMD::Mathematics.sincos_f32(buf, ro, buf) }

      # Partial overlap for unary ops
      expect_raises(ArgumentError) { SIMD::Mathematics.exp_f32(a, b) }
      expect_raises(ArgumentError) { SIMD::Mathematics.log_f32(a, b) }
      expect_raises(ArgumentError) { SIMD::Mathematics.sin_f32(a, b) }
      expect_raises(ArgumentError) { SIMD::Mathematics.cos_f32(a, b) }
      expect_raises(ArgumentError) { SIMD::Mathematics.tanh_f32(a, b) }
      expect_raises(ArgumentError) { SIMD::Mathematics.sigmoid_f32(a, b) }

      # sincos_f32: sin_dst and cos_dst must not overlap (exactly or partially)
      expect_raises(ArgumentError) { SIMD::Mathematics.sincos_f32(a, a, c) }
      expect_raises(ArgumentError) { SIMD::Mathematics.sincos_f32(a, b, c) }
      # sincos_f32: partial overlap with src rejected
      expect_raises(ArgumentError) { SIMD::Mathematics.sincos_f32(a, c, b) }
      expect_raises(ArgumentError) { SIMD::Mathematics.sincos_f32(c, a, b) }
    end

    it "validates backend even on empty slices" do
      empty = Slice(Float32).empty
      {% if flag?(:x86_64) %}
        expect_raises(ArgumentError) { SIMD::Mathematics.exp_f32(empty, empty, backend: SIMD::Backend::NEON) }
        expect_raises(ArgumentError) { SIMD::Mathematics.sincos_f32(empty, empty, empty, backend: SIMD::Backend::NEON) }
      {% elsif flag?(:aarch64) %}
        expect_raises(ArgumentError) { SIMD::Mathematics.exp_f32(empty, empty, backend: SIMD::Backend::AVX2) }
        expect_raises(ArgumentError) { SIMD::Mathematics.sincos_f32(empty, empty, empty, backend: SIMD::Backend::AVX2) }
      {% end %}
    end
  end
end
