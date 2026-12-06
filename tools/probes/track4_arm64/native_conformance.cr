# Track 4 ARM64 Native Conformance Harness.
# Run on real AArch64 hardware (Linux or macOS):
#   crystal run --release tools/probes/track4_arm64/native_conformance.cr
#   SIMD_DISABLE_FEATURES=arm_fp16 crystal run --release tools/probes/track4_arm64/native_conformance.cr
#   SIMD_DISABLE_FEATURES=arm_bf16 crystal run --release tools/probes/track4_arm64/native_conformance.cr
#   SIMD_DISABLE_FEATURES=neon crystal run --release tools/probes/track4_arm64/native_conformance.cr
#
# Also cross-compiled in local verification for aarch64-unknown-linux-gnu.
require "../../../src/simd"

{% if flag?(:aarch64) %}
  module Track4Arm64Check
    SIZES         = (0..68).to_a + [127, 128, 129, 257]
    COMPLEX_SIZES = (0..68).step(2).to_a + [128, 130, 256]
    BACKENDS      = [SIMD::Backend::NEON, SIMD::Backend::Auto]
    class_property checks = 0_i64

    def self.check(actual, expected, what : String) : Nil
      raise "Track4 ARM64 #{what}: got #{actual.inspect}, want #{expected.inspect}" unless actual == expected
      @@checks += 1
    end

    def self.check_close_f32(actual : Float32, expected : Float32, what : String, rtol : Float32 = 1e-4_f32, atol : Float32 = 1e-5_f32) : Nil
      unless actual == expected || (!actual.nan? && !expected.nan? && (actual - expected).abs <= atol + rtol * (expected.abs > 1.0_f32 ? expected.abs : 1.0_f32))
        raise "Track4 ARM64 #{what}: got #{actual}, want #{expected}"
      end
      @@checks += 1
    end

    def self.check_close_f64(actual : Float64, expected : Float64, what : String, rtol : Float64 = 1e-11_f64, atol : Float64 = 1e-12_f64) : Nil
      unless actual == expected || (!actual.nan? && !expected.nan? && (actual - expected).abs <= atol + rtol * (expected.abs > 1.0_f64 ? expected.abs : 1.0_f64))
        raise "Track4 ARM64 #{what}: got #{actual}, want #{expected}"
      end
      @@checks += 1
    end

    def self.check_slice_f32(actual : Slice(Float32), expected : Slice(Float32), what : String) : Nil
      raise "Track4 ARM64 #{what}: size mismatch #{actual.size} != #{expected.size}" unless actual.size == expected.size
      actual.size.times { |i| check_close_f32(actual[i], expected[i], "#{what}[#{i}]") }
    end

    def self.check_slice_f64(actual : Slice(Float64), expected : Slice(Float64), what : String) : Nil
      raise "Track4 ARM64 #{what}: size mismatch #{actual.size} != #{expected.size}" unless actual.size == expected.size
      actual.size.times { |i| check_close_f64(actual[i], expected[i], "#{what}[#{i}]") }
    end

    def self.check_raises(error_class : E.class, what : String, & : ->) : Nil forall E
      raised = false
      begin
        yield
      rescue E
        raised = true
      end
      raise "Track4 ARM64 #{what}: expected #{E} to be raised" unless raised
      @@checks += 1
    end

    def self.active_backends : Array(SIMD::Backend)
      BACKENDS.select { |b| !b.neon? || SIMD::CPU.supported?(b) }
    end

    private def self.make_f32(len : Int32, seed : Int32 = 0) : Slice(Float32)
      Slice(Float32).new(len) do |i|
        v = (((i * 37 + seed * 13 + 7) % 200) - 100).to_f32 * 0.03125_f32
        v == 0.0_f32 ? 0.125_f32 : v
      end
    end

    private def self.make_pos_f32(len : Int32) : Slice(Float32)
      Slice(Float32).new(len) do |i|
        0.25_f32 + ((i * 29 + 5) % 120).to_f32 * 0.0625_f32
      end
    end

    private def self.make_f64(len : Int32, seed : Int32 = 0) : Slice(Float64)
      Slice(Float64).new(len) do |i|
        v = (((i * 41 + seed * 17 + 11) % 200) - 100).to_f64 * 0.03125_f64
        v == 0.0_f64 ? 0.125_f64 : v
      end
    end

    private def self.make_bytes(len : Int32, seed : UInt32 = 0_u32) : Bytes
      Bytes.new(len) { |i| ((i.to_u32 &* 73_u32 &+ 19_u32 &+ seed) & 0xff_u32).to_u8 }
    end

    private def self.make_u64s(len : Int32, seed : UInt64 = 0_u64) : Slice(UInt64)
      Slice(UInt64).new(len) { |i| (i.to_u64 &* 0x9e3779b97f4a7c15_u64) ^ (0x0123456789abcdef_u64 &+ seed) }
    end

    def self.run_wave2_half_float : Nil
      sc = SIMD::Backend::Scalar
      extra = 13
      f32_canary = -7654.25_f32
      u16_canary = 0xa55a_u16

      SIZES.each do |n|
        a_f32 = make_f32(n, 1)
        b_f32 = make_f32(n, 2)

        fp16_a = Slice(UInt16).new(n, 0_u16)
        fp16_b = Slice(UInt16).new(n, 0_u16)
        SIMD::FP16.from_f32(fp16_a, a_f32, backend: sc)
        SIMD::FP16.from_f32(fp16_b, b_f32, backend: sc)
        want_fp16_to = Slice(Float32).new(n, 0.0_f32)
        SIMD::FP16.to_f32(want_fp16_to, fp16_a, backend: sc)
        want_fp16_dot = SIMD::FP16.dot_f32(fp16_a, fp16_b, backend: sc)
        want_fp16_l2 = SIMD::FP16.l2_squared_f32(fp16_a, fp16_b, backend: sc)

        bf16_a = Slice(UInt16).new(n, 0_u16)
        bf16_b = Slice(UInt16).new(n, 0_u16)
        SIMD::BF16.from_f32(bf16_a, a_f32, backend: sc)
        SIMD::BF16.from_f32(bf16_b, b_f32, backend: sc)
        want_bf16_to = Slice(Float32).new(n, 0.0_f32)
        SIMD::BF16.to_f32(want_bf16_to, bf16_a, backend: sc)
        want_bf16_dot = SIMD::BF16.dot_f32(bf16_a, bf16_b, backend: sc)
        want_bf16_l2 = SIMD::BF16.l2_squared_f32(bf16_a, bf16_b, backend: sc)

        active_backends.each do |bk|
          # FP16.from_f32 + canary tail
          buf_h = Slice(UInt16).new(n + extra, u16_canary)
          SIMD::FP16.from_f32(buf_h[0, n], a_f32, backend: bk)
          check(buf_h[0, n], fp16_a, "FP16.from_f32 n=#{n} #{bk}")
          extra.times { |j| check(buf_h[n + j], u16_canary, "FP16.from_f32 canary n=#{n} j=#{j} #{bk}") }

          # FP16.to_f32 + canary tail
          buf_f = Slice(Float32).new(n + extra, f32_canary)
          SIMD::FP16.to_f32(buf_f[0, n], fp16_a, backend: bk)
          check(buf_f[0, n], want_fp16_to, "FP16.to_f32 n=#{n} #{bk}")
          extra.times { |j| check(buf_f[n + j], f32_canary, "FP16.to_f32 canary n=#{n} j=#{j} #{bk}") }

          check_close_f32(SIMD::FP16.dot_f32(fp16_a, fp16_b, backend: bk), want_fp16_dot, "FP16.dot_f32 n=#{n} #{bk}", 5e-4_f32, 1e-4_f32)
          check_close_f32(SIMD::FP16.l2_squared_f32(fp16_a, fp16_b, backend: bk), want_fp16_l2, "FP16.l2_squared_f32 n=#{n} #{bk}", 5e-4_f32, 1e-4_f32)

          # BF16.from_f32 + canary tail
          buf_h2 = Slice(UInt16).new(n + extra, u16_canary)
          SIMD::BF16.from_f32(buf_h2[0, n], a_f32, backend: bk)
          check(buf_h2[0, n], bf16_a, "BF16.from_f32 n=#{n} #{bk}")
          extra.times { |j| check(buf_h2[n + j], u16_canary, "BF16.from_f32 canary n=#{n} j=#{j} #{bk}") }

          # BF16.to_f32 + canary tail
          buf_f2 = Slice(Float32).new(n + extra, f32_canary)
          SIMD::BF16.to_f32(buf_f2[0, n], bf16_a, backend: bk)
          check(buf_f2[0, n], want_bf16_to, "BF16.to_f32 n=#{n} #{bk}")
          extra.times { |j| check(buf_f2[n + j], f32_canary, "BF16.to_f32 canary n=#{n} j=#{j} #{bk}") }

          check_close_f32(SIMD::BF16.dot_f32(bf16_a, bf16_b, backend: bk), want_bf16_dot, "BF16.dot_f32 n=#{n} #{bk}", 5e-4_f32, 1e-4_f32)
          check_close_f32(SIMD::BF16.l2_squared_f32(bf16_a, bf16_b, backend: bk), want_bf16_l2, "BF16.l2_squared_f32 n=#{n} #{bk}", 5e-4_f32, 1e-4_f32)
        end
      end

      # Error paths
      check_raises(ArgumentError, "FP16 length mismatch") do
        SIMD::FP16.to_f32(Slice(Float32).new(4, 0.0_f32), Slice(UInt16).new(3, 0_u16))
      end
      check_raises(ArgumentError, "BF16 dot length mismatch") do
        SIMD::BF16.dot_f32(Slice(UInt16).new(4, 0_u16), Slice(UInt16).new(5, 0_u16))
      end
    end

    # R5 boundary inputs. Each is placed at every position of 8-, 16- and 17-element
    # buffers, so it reaches every lane of the vector body as well as the scalar tail.
    BF16_FTZ_BOUNDARIES = [
      0x0000_0001_u32, 0x8000_0001_u32, # smallest subnormals
      0x007F_FFFF_u32, 0x807F_FFFF_u32, # largest subnormals (round to 0x0080 without FTZ)
      0x0040_0000_u32, 0x8040_0000_u32, # mid subnormals
      0x0080_0000_u32, 0x8080_0000_u32, # smallest normals (preserved)
    ]

    def self.run_bf16_ftz_boundaries : Nil
      BF16_FTZ_BOUNDARIES.each do |bits|
        {8, 16, 17}.each do |n|
          n.times do |pos|
            src = make_f32(n, pos)
            src[pos] = bits.unsafe_as(Float32)
            want = Slice(UInt16).new(n, 0_u16)
            SIMD::BF16.from_f32(want, src, backend: SIMD::Backend::Scalar)
            active_backends.each do |bk|
              got = Slice(UInt16).new(n, 0_u16)
              SIMD::BF16.from_f32(got, src, backend: bk)
              check(got, want, "BF16.from_f32 R5 boundary 0x#{bits.to_s(16)} n=#{n} pos=#{pos} #{bk}")
            end
          end
        end
      end
    end

    def self.run_wave3_math : Nil
      sc = SIMD::Backend::Scalar
      extra = 13
      canary = -7654.25_f32

      SIZES.each do |n|
        src_s = make_f32(n, 3)
        src_p = make_pos_f32(n)

        want_exp = Slice(Float32).new(n, 0.0_f32)
        want_log = Slice(Float32).new(n, 0.0_f32)
        want_sin = Slice(Float32).new(n, 0.0_f32)
        want_cos = Slice(Float32).new(n, 0.0_f32)
        want_tanh = Slice(Float32).new(n, 0.0_f32)
        want_sig = Slice(Float32).new(n, 0.0_f32)

        SIMD::Math.exp_f32(want_exp, src_s, backend: sc)
        SIMD::Math.log_f32(want_log, src_p, backend: sc)
        SIMD::Math.sin_f32(want_sin, src_s, backend: sc)
        SIMD::Math.cos_f32(want_cos, src_s, backend: sc)
        SIMD::Math.tanh_f32(want_tanh, src_s, backend: sc)
        SIMD::Math.sigmoid_f32(want_sig, src_s, backend: sc)

        active_backends.each do |bk|
          # exp_f32 + canary + in-place
          dst = Slice(Float32).new(n + extra, canary)
          SIMD::Math.exp_f32(dst[0, n], src_s, backend: bk)
          check_slice_f32(dst[0, n], want_exp, "exp_f32 n=#{n} #{bk}")
          extra.times { |j| check(dst[n + j], canary, "exp_f32 canary n=#{n} j=#{j} #{bk}") }
          ip = Slice(Float32).new(n) { |i| src_s[i] }
          SIMD::Math.exp_f32(ip, ip, backend: bk)
          check_slice_f32(ip, want_exp, "exp_f32 inplace n=#{n} #{bk}")

          # log_f32 + canary + in-place
          dst = Slice(Float32).new(n + extra, canary)
          SIMD::Math.log_f32(dst[0, n], src_p, backend: bk)
          check_slice_f32(dst[0, n], want_log, "log_f32 n=#{n} #{bk}")
          extra.times { |j| check(dst[n + j], canary, "log_f32 canary n=#{n} j=#{j} #{bk}") }
          ip = Slice(Float32).new(n) { |i| src_p[i] }
          SIMD::Math.log_f32(ip, ip, backend: bk)
          check_slice_f32(ip, want_log, "log_f32 inplace n=#{n} #{bk}")

          # sin_f32 + canary + in-place
          dst = Slice(Float32).new(n + extra, canary)
          SIMD::Math.sin_f32(dst[0, n], src_s, backend: bk)
          check_slice_f32(dst[0, n], want_sin, "sin_f32 n=#{n} #{bk}")
          extra.times { |j| check(dst[n + j], canary, "sin_f32 canary n=#{n} j=#{j} #{bk}") }

          # cos_f32 + canary + in-place
          dst = Slice(Float32).new(n + extra, canary)
          SIMD::Math.cos_f32(dst[0, n], src_s, backend: bk)
          check_slice_f32(dst[0, n], want_cos, "cos_f32 n=#{n} #{bk}")
          extra.times { |j| check(dst[n + j], canary, "cos_f32 canary n=#{n} j=#{j} #{bk}") }

          # sincos_f32 + canary + in-place sin==src & cos==src
          s_dst = Slice(Float32).new(n + extra, canary)
          c_dst = Slice(Float32).new(n + extra, canary)
          SIMD::Math.sincos_f32(s_dst[0, n], c_dst[0, n], src_s, backend: bk)
          check_slice_f32(s_dst[0, n], want_sin, "sincos_f32 sin n=#{n} #{bk}")
          check_slice_f32(c_dst[0, n], want_cos, "sincos_f32 cos n=#{n} #{bk}")
          extra.times do |j|
            check(s_dst[n + j], canary, "sincos_f32 sin canary n=#{n} j=#{j} #{bk}")
            check(c_dst[n + j], canary, "sincos_f32 cos canary n=#{n} j=#{j} #{bk}")
          end

          ip_s = Slice(Float32).new(n) { |i| src_s[i] }
          out_c = Slice(Float32).new(n, canary)
          SIMD::Math.sincos_f32(ip_s, out_c, ip_s, backend: bk)
          check_slice_f32(ip_s, want_sin, "sincos_f32 sin==src n=#{n} #{bk}")
          check_slice_f32(out_c, want_cos, "sincos_f32 sin==src cos n=#{n} #{bk}")

          # tanh_f32 + canary
          dst = Slice(Float32).new(n + extra, canary)
          SIMD::Math.tanh_f32(dst[0, n], src_s, backend: bk)
          check_slice_f32(dst[0, n], want_tanh, "tanh_f32 n=#{n} #{bk}")
          extra.times { |j| check(dst[n + j], canary, "tanh_f32 canary n=#{n} j=#{j} #{bk}") }

          # sigmoid_f32 + canary
          dst = Slice(Float32).new(n + extra, canary)
          SIMD::Math.sigmoid_f32(dst[0, n], src_s, backend: bk)
          check_slice_f32(dst[0, n], want_sig, "sigmoid_f32 n=#{n} #{bk}")
          extra.times { |j| check(dst[n + j], canary, "sigmoid_f32 canary n=#{n} j=#{j} #{bk}") }
        end
      end

      check_raises(ArgumentError, "Math.sincos_f32 sin==cos alias") do
        buf = Slice(Float32).new(8, 1.0_f32)
        SIMD::Math.sincos_f32(buf, buf, buf)
      end
    end

    def self.run_wave4_distances : Nil
      sc = SIMD::Backend::Scalar
      SIZES.each do |n|
        a_b = make_bytes(n, 11_u32)
        b_b = make_bytes(n, 47_u32)
        want_hb = SIMD.hamming_bits(a_b, b_b, backend: sc)
        want_hbytes = SIMD.hamming_bytes(a_b, b_b, backend: sc)
        want_jac_b = SIMD.jaccard_bits(a_b, b_b, backend: sc)
        want_tan_b = SIMD.tanimoto_distance_bits(a_b, b_b, backend: sc)

        a_u = make_u64s(n, 1_u64)
        b_u = make_u64s(n, 99_u64)
        want_hb_u = SIMD.hamming_bits(a_u, b_u, backend: sc)
        want_jac_u = SIMD.jaccard_bits(a_u, b_u, backend: sc)
        want_tan_u = SIMD.tanimoto_distance_bits(a_u, b_u, backend: sc)

        active_backends.each do |bk|
          check(SIMD.hamming_bits(a_b, b_b, backend: bk), want_hb, "hamming_bits(Bytes) n=#{n} #{bk}")
          check(SIMD.hamming_bytes(a_b, b_b, backend: bk), want_hbytes, "hamming_bytes n=#{n} #{bk}")
          check(SIMD.jaccard_bits(a_b, b_b, backend: bk), want_jac_b, "jaccard_bits(Bytes) n=#{n} #{bk}")
          check(SIMD.tanimoto_distance_bits(a_b, b_b, backend: bk), want_tan_b, "tanimoto(Bytes) n=#{n} #{bk}")

          check(SIMD.hamming_bits(a_u, b_u, backend: bk), want_hb_u, "hamming_bits(UInt64) n=#{n} #{bk}")
          check(SIMD.jaccard_bits(a_u, b_u, backend: bk), want_jac_u, "jaccard_bits(UInt64) n=#{n} #{bk}")
          check(SIMD.tanimoto_distance_bits(a_u, b_u, backend: bk), want_tan_u, "tanimoto(UInt64) n=#{n} #{bk}")
        end
      end

      check_raises(ArgumentError, "hamming_bits length mismatch") do
        SIMD.hamming_bits(Bytes.new(4), Bytes.new(5))
      end
    end

    def self.run_wave4_complex : Nil
      sc = SIMD::Backend::Scalar
      extra = 13
      f32_canary = -7654.25_f32
      f64_canary = -7654.25_f64

      COMPLEX_SIZES.each do |n|
        pairs = n // 2
        a32 = make_f32(n, 5)
        b32 = make_f32(n, 9)
        w_mul32 = Slice(Float32).new(n, 0.0_f32)
        w_mulc32 = Slice(Float32).new(n, 0.0_f32)
        w_sq32 = Slice(Float32).new(n, 0.0_f32)
        w_mag32 = Slice(Float32).new(pairs, 0.0_f32)
        SIMD::Complex.mul_f32(w_mul32, a32, b32, backend: sc)
        SIMD::Complex.mul_conj_f32(w_mulc32, a32, b32, backend: sc)
        SIMD::Complex.mul_f32(w_sq32, a32, a32, backend: sc)
        SIMD::Complex.magnitude_sq_f32(w_mag32, a32, backend: sc)

        a64 = make_f64(n, 5)
        b64 = make_f64(n, 9)
        w_mul64 = Slice(Float64).new(n, 0.0_f64)
        w_mulc64 = Slice(Float64).new(n, 0.0_f64)
        w_sq64 = Slice(Float64).new(n, 0.0_f64)
        w_mag64 = Slice(Float64).new(pairs, 0.0_f64)
        SIMD::Complex.mul_f64(w_mul64, a64, b64, backend: sc)
        SIMD::Complex.mul_conj_f64(w_mulc64, a64, b64, backend: sc)
        SIMD::Complex.mul_f64(w_sq64, a64, a64, backend: sc)
        SIMD::Complex.magnitude_sq_f64(w_mag64, a64, backend: sc)

        active_backends.each do |bk|
          # f32
          dst = Slice(Float32).new(n + extra, f32_canary)
          SIMD::Complex.mul_f32(dst[0, n], a32, b32, backend: bk)
          check_slice_f32(dst[0, n], w_mul32, "Complex.mul_f32 n=#{n} #{bk}")
          extra.times { |j| check(dst[n + j], f32_canary, "Complex.mul_f32 canary n=#{n} j=#{j} #{bk}") }

          ip = Slice(Float32).new(n) { |i| a32[i] }
          SIMD::Complex.mul_f32(ip, ip, ip, backend: bk)
          check_slice_f32(ip, w_sq32, "Complex.mul_f32 inplace n=#{n} #{bk}")

          dst = Slice(Float32).new(n + extra, f32_canary)
          SIMD::Complex.mul_conj_f32(dst[0, n], a32, b32, backend: bk)
          check_slice_f32(dst[0, n], w_mulc32, "Complex.mul_conj_f32 n=#{n} #{bk}")
          extra.times { |j| check(dst[n + j], f32_canary, "Complex.mul_conj_f32 canary n=#{n} j=#{j} #{bk}") }

          mdst = Slice(Float32).new(pairs + extra, f32_canary)
          SIMD::Complex.magnitude_sq_f32(mdst[0, pairs], a32, backend: bk)
          check_slice_f32(mdst[0, pairs], w_mag32, "Complex.magnitude_sq_f32 n=#{n} #{bk}")
          extra.times { |j| check(mdst[pairs + j], f32_canary, "Complex.magnitude_sq_f32 canary n=#{n} j=#{j} #{bk}") }

          # f64
          dst64 = Slice(Float64).new(n + extra, f64_canary)
          SIMD::Complex.mul_f64(dst64[0, n], a64, b64, backend: bk)
          check_slice_f64(dst64[0, n], w_mul64, "Complex.mul_f64 n=#{n} #{bk}")
          extra.times { |j| check(dst64[n + j], f64_canary, "Complex.mul_f64 canary n=#{n} j=#{j} #{bk}") }

          ip64 = Slice(Float64).new(n) { |i| a64[i] }
          SIMD::Complex.mul_f64(ip64, ip64, ip64, backend: bk)
          check_slice_f64(ip64, w_sq64, "Complex.mul_f64 inplace n=#{n} #{bk}")

          dst64 = Slice(Float64).new(n + extra, f64_canary)
          SIMD::Complex.mul_conj_f64(dst64[0, n], a64, b64, backend: bk)
          check_slice_f64(dst64[0, n], w_mulc64, "Complex.mul_conj_f64 n=#{n} #{bk}")
          extra.times { |j| check(dst64[n + j], f64_canary, "Complex.mul_conj_f64 canary n=#{n} j=#{j} #{bk}") }

          mdst64 = Slice(Float64).new(pairs + extra, f64_canary)
          SIMD::Complex.magnitude_sq_f64(mdst64[0, pairs], a64, backend: bk)
          check_slice_f64(mdst64[0, pairs], w_mag64, "Complex.magnitude_sq_f64 n=#{n} #{bk}")
          extra.times { |j| check(mdst64[pairs + j], f64_canary, "Complex.magnitude_sq_f64 canary n=#{n} j=#{j} #{bk}") }
        end
      end

      check_raises(ArgumentError, "Complex.mul_f32 odd length") do
        a = Slice(Float32).new(3, 1.0_f32)
        SIMD::Complex.mul_f32(a, a, a)
      end
    end
  end

  Track4Arm64Check.run_wave2_half_float
  Track4Arm64Check.run_bf16_ftz_boundaries
  Track4Arm64Check.run_wave3_math
  Track4Arm64Check.run_wave4_distances
  Track4Arm64Check.run_wave4_complex
  puts "TRACK4 ARM64 NATIVE CONFORMANCE PASS: #{Track4Arm64Check.checks} checks; neon=#{SIMD::CPU.features.neon?} arm_fp16=#{SIMD::CPU.arm_fp16?} arm_bf16=#{SIMD::CPU.arm_bf16?}"
{% else %}
  abort "Track 4 ARM64 native conformance requires aarch64"
{% end %}
