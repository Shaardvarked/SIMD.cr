# ARM64 native conformance harness for FP16/BF16, SIMD::Mathematics, bit/byte distances, SIMD::Complex
# and SIMD::Quantization.
# Run on real AArch64 hardware (Linux or macOS):
#   crystal run --release tools/probes/numeric-ARM64/native-conformance.cr
#   SIMD_DISABLE_FEATURES=arm_fp16 crystal run --release tools/probes/numeric-ARM64/native-conformance.cr
#   SIMD_DISABLE_FEATURES=arm_bf16 crystal run --release tools/probes/numeric-ARM64/native-conformance.cr
#   SIMD_DISABLE_FEATURES=dotprod crystal run --release tools/probes/numeric-ARM64/native-conformance.cr
#   SIMD_DISABLE_FEATURES=i8mm crystal run --release tools/probes/numeric-ARM64/native-conformance.cr
#   SIMD_DISABLE_FEATURES=neon crystal run --release tools/probes/numeric-ARM64/native-conformance.cr
#
# CI runs it natively on its Linux and macOS ARM64 runners, and its verify job cross-compiles
# it for aarch64-unknown-linux-gnu to check the disassembly.
require "../../../src/SIMD"

{% if flag?(:aarch64) %}
  module ARM64::Numeric::Check
    SIZES         = (0..68).to_a + [127, 128, 129, 257]
    COMPLEX_SIZES = (0..68).step(2).to_a + [128, 130, 256]
    BACKENDS      = [SIMD::Backend::NEON, SIMD::Backend::SVE, SIMD::Backend::Auto]
    class_property checks = 0_i64

    def self.check(actual, expected, what : String) : Nil
      raise "Numeric ARM64 #{what}: got #{actual.inspect}, want #{expected.inspect}" unless actual == expected
      @@checks += 1
    end

    def self.check_close_f32(actual : Float32, expected : Float32, what : String, rtol : Float32 = 1e-4_f32, atol : Float32 = 1e-5_f32) : Nil
      unless actual == expected || (!actual.nan? && !expected.nan? && (actual - expected).abs <= atol + rtol * (expected.abs > 1.0_f32 ? expected.abs : 1.0_f32))
        raise "Numeric ARM64 #{what}: got #{actual}, want #{expected}"
      end
      @@checks += 1
    end

    def self.check_close_f64(actual : Float64, expected : Float64, what : String, rtol : Float64 = 1e-11_f64, atol : Float64 = 1e-12_f64) : Nil
      unless actual == expected || (!actual.nan? && !expected.nan? && (actual - expected).abs <= atol + rtol * (expected.abs > 1.0_f64 ? expected.abs : 1.0_f64))
        raise "Numeric ARM64 #{what}: got #{actual}, want #{expected}"
      end
      @@checks += 1
    end

    def self.check_slice_f32(actual : Slice(Float32), expected : Slice(Float32), what : String) : Nil
      raise "Numeric ARM64 #{what}: size mismatch #{actual.size} != #{expected.size}" unless actual.size == expected.size
      actual.size.times { |i| check_close_f32(actual[i], expected[i], "#{what}[#{i}]") }
    end

    def self.check_slice_f64(actual : Slice(Float64), expected : Slice(Float64), what : String) : Nil
      raise "Numeric ARM64 #{what}: size mismatch #{actual.size} != #{expected.size}" unless actual.size == expected.size
      actual.size.times { |i| check_close_f64(actual[i], expected[i], "#{what}[#{i}]") }
    end

    def self.check_raises(error_class : E.class, what : String, & : ->) : Nil forall E
      raised = false
      begin
        yield
      rescue E
        raised = true
      end
      raise "Numeric ARM64 #{what}: expected #{E} to be raised" unless raised
      @@checks += 1
    end

    def self.active_backends : Array(SIMD::Backend)
      BACKENDS.select { |b| b.auto? || SIMD::CPU.supported?(b) }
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

    def self.run_half_float : Nil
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

    # Flush-to-zero boundary inputs: BF16.from_f32 flushes Float32 subnormals to zero on every
    # backend, as the hardware conversion does. Each is placed at every position of 8-, 16- and
    # 17-element buffers, so it reaches every lane of the vector body as well as the scalar tail.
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

    def self.run_math : Nil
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
        want_soft = Slice(Float32).new(n, 0.0_f32)

        SIMD::Mathematics.exp_f32(want_exp, src_s, backend: sc)
        SIMD::Mathematics.log_f32(want_log, src_p, backend: sc)
        SIMD::Mathematics.sin_f32(want_sin, src_s, backend: sc)
        SIMD::Mathematics.cos_f32(want_cos, src_s, backend: sc)
        SIMD::Mathematics.tanh_f32(want_tanh, src_s, backend: sc)
        SIMD::Mathematics.sigmoid_f32(want_sig, src_s, backend: sc)
        SIMD::Mathematics.softmax_f32(want_soft, src_s, backend: sc)

        active_backends.each do |bk|
          # exp_f32 + canary + in-place
          dst = Slice(Float32).new(n + extra, canary)
          SIMD::Mathematics.exp_f32(dst[0, n], src_s, backend: bk)
          check_slice_f32(dst[0, n], want_exp, "exp_f32 n=#{n} #{bk}")
          extra.times { |j| check(dst[n + j], canary, "exp_f32 canary n=#{n} j=#{j} #{bk}") }
          ip = Slice(Float32).new(n) { |i| src_s[i] }
          SIMD::Mathematics.exp_f32(ip, ip, backend: bk)
          check_slice_f32(ip, want_exp, "exp_f32 inplace n=#{n} #{bk}")

          # log_f32 + canary + in-place
          dst = Slice(Float32).new(n + extra, canary)
          SIMD::Mathematics.log_f32(dst[0, n], src_p, backend: bk)
          check_slice_f32(dst[0, n], want_log, "log_f32 n=#{n} #{bk}")
          extra.times { |j| check(dst[n + j], canary, "log_f32 canary n=#{n} j=#{j} #{bk}") }
          ip = Slice(Float32).new(n) { |i| src_p[i] }
          SIMD::Mathematics.log_f32(ip, ip, backend: bk)
          check_slice_f32(ip, want_log, "log_f32 inplace n=#{n} #{bk}")

          # sin_f32 + canary + in-place
          dst = Slice(Float32).new(n + extra, canary)
          SIMD::Mathematics.sin_f32(dst[0, n], src_s, backend: bk)
          check_slice_f32(dst[0, n], want_sin, "sin_f32 n=#{n} #{bk}")
          extra.times { |j| check(dst[n + j], canary, "sin_f32 canary n=#{n} j=#{j} #{bk}") }
          ip = Slice(Float32).new(n) { |i| src_s[i] }
          SIMD::Mathematics.sin_f32(ip, ip, backend: bk)
          check_slice_f32(ip, want_sin, "sin_f32 inplace n=#{n} #{bk}")

          # cos_f32 + canary + in-place
          dst = Slice(Float32).new(n + extra, canary)
          SIMD::Mathematics.cos_f32(dst[0, n], src_s, backend: bk)
          check_slice_f32(dst[0, n], want_cos, "cos_f32 n=#{n} #{bk}")
          extra.times { |j| check(dst[n + j], canary, "cos_f32 canary n=#{n} j=#{j} #{bk}") }
          ip = Slice(Float32).new(n) { |i| src_s[i] }
          SIMD::Mathematics.cos_f32(ip, ip, backend: bk)
          check_slice_f32(ip, want_cos, "cos_f32 inplace n=#{n} #{bk}")

          # sincos_f32 + canary + in-place sin==src
          s_dst = Slice(Float32).new(n + extra, canary)
          c_dst = Slice(Float32).new(n + extra, canary)
          SIMD::Mathematics.sincos_f32(s_dst[0, n], c_dst[0, n], src_s, backend: bk)
          check_slice_f32(s_dst[0, n], want_sin, "sincos_f32 sin n=#{n} #{bk}")
          check_slice_f32(c_dst[0, n], want_cos, "sincos_f32 cos n=#{n} #{bk}")
          extra.times do |j|
            check(s_dst[n + j], canary, "sincos_f32 sin canary n=#{n} j=#{j} #{bk}")
            check(c_dst[n + j], canary, "sincos_f32 cos canary n=#{n} j=#{j} #{bk}")
          end

          ip_s = Slice(Float32).new(n) { |i| src_s[i] }
          out_c = Slice(Float32).new(n, canary)
          SIMD::Mathematics.sincos_f32(ip_s, out_c, ip_s, backend: bk)
          check_slice_f32(ip_s, want_sin, "sincos_f32 sin==src n=#{n} #{bk}")
          check_slice_f32(out_c, want_cos, "sincos_f32 sin==src cos n=#{n} #{bk}")

          # tanh_f32 + canary
          dst = Slice(Float32).new(n + extra, canary)
          SIMD::Mathematics.tanh_f32(dst[0, n], src_s, backend: bk)
          check_slice_f32(dst[0, n], want_tanh, "tanh_f32 n=#{n} #{bk}")
          extra.times { |j| check(dst[n + j], canary, "tanh_f32 canary n=#{n} j=#{j} #{bk}") }

          # sigmoid_f32 + canary
          dst = Slice(Float32).new(n + extra, canary)
          SIMD::Mathematics.sigmoid_f32(dst[0, n], src_s, backend: bk)
          check_slice_f32(dst[0, n], want_sig, "sigmoid_f32 n=#{n} #{bk}")
          extra.times { |j| check(dst[n + j], canary, "sigmoid_f32 canary n=#{n} j=#{j} #{bk}") }

          # softmax_f32 + canary + in-place
          dst = Slice(Float32).new(n + extra, canary)
          SIMD::Mathematics.softmax_f32(dst[0, n], src_s, backend: bk)
          check_slice_f32(dst[0, n], want_soft, "softmax_f32 n=#{n} #{bk}")
          extra.times { |j| check(dst[n + j], canary, "softmax_f32 canary n=#{n} j=#{j} #{bk}") }
          ip = Slice(Float32).new(n) { |i| src_s[i] }
          SIMD::Mathematics.softmax_f32(ip, ip, backend: bk)
          check_slice_f32(ip, want_soft, "softmax_f32 inplace n=#{n} #{bk}")
        end
      end

      check_raises(ArgumentError, "Mathematics.sincos_f32 sin==cos alias") do
        buf = Slice(Float32).new(8, 1.0_f32)
        SIMD::Mathematics.sincos_f32(buf, buf, buf)
      end
    end

    def self.run_distances : Nil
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

    def self.run_complex : Nil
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

    # Every length to 130 covers the switch from the widening kernels to
    # DotProd/I8MM at 32 bytes (dot) and each 16-byte remainder count after
    # one and two 64-byte iterations. QUANT_GEMV_K covers each 32/16/tail
    # split of the I8MM gemv micro-kernel and steps over gemv's 24-column
    # switch (17 to 31).
    QUANT_SIZES  = (0..130).to_a + [191, 192, 193, 255, 256, 257, 1023, 1024, 1025, 4111]
    QUANT_GEMV_K = [0, 1, 15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64, 65, 80, 95, 96, 97, 129, 255, 257]

    # Independent wrapping Int32 oracle; does not call SIMD::Quantization.
    def self.oracle_dot(a : Slice(UInt8) | Slice(Int8), b : Slice(Int8)) : Int32
      acc = 0_i32
      a.size.times { |i| acc = acc &+ (a[i].to_i32 &* b[i].to_i32) }
      acc
    end

    private def self.make_i8(len : Int32, seed : UInt32) : Slice(Int8)
      Slice(Int8).new(len) { |i| (((i.to_u32 &* 151_u32 &+ seed) & 0xff_u32).to_i32 - 128).to_i8 }
    end

    # SIMD::Quantization 8-bit dot products and gemv on the DotProd (`sdot`) and
    # I8MM (`usdot`) tiers where the CPU has them (under Auto only from the
    # floors above), the widening kernels elsewhere, and the scalar path,
    # against an independent oracle. Run once unmasked and once each with
    # `dotprod` and `i8mm` masked.
    def self.run_quant : Nil
      backends = [SIMD::Backend::Scalar] + active_backends
      QUANT_SIZES.each do |n|
        u8_full = make_bytes(n + 3, 5_u32)
        a_full = make_i8(n + 3, 17_u32)
        b_full = make_i8(n + 3, 91_u32)
        {0, 3}.each do |off|
          u8 = u8_full[off, n]
          a = a_full[off, n]
          b = b_full[off, n]
          want_u8 = oracle_dot(u8, b)
          want_i8 = oracle_dot(a, b)
          backends.each do |bk|
            check(SIMD::Quantization.dot_u8_i8(u8, b, backend: bk), want_u8, "Quantization.dot_u8_i8 n=#{n} off=#{off} #{bk}")
            check(SIMD::Quantization.dot_i8_i8(a, b, backend: bk), want_i8, "Quantization.dot_i8_i8 n=#{n} off=#{off} #{bk}")
          end
        end

        # Extremes 0/255 x -128/127 cycled with coprime periods.
        u8_ext = Slice(UInt8).new(n) { |i| i % 3 == 0 ? 0_u8 : 255_u8 }
        i8_ext = Slice(Int8).new(n) { |i| i % 5 < 2 ? -128_i8 : 127_i8 }
        i8_ext2 = Slice(Int8).new(n) { |i| i % 7 < 3 ? 127_i8 : -128_i8 }
        want_u8 = oracle_dot(u8_ext, i8_ext)
        want_i8 = oracle_dot(i8_ext, i8_ext2)
        backends.each do |bk|
          check(SIMD::Quantization.dot_u8_i8(u8_ext, i8_ext, backend: bk), want_u8, "Quantization.dot_u8_i8 extremes n=#{n} #{bk}")
          check(SIMD::Quantization.dot_i8_i8(i8_ext, i8_ext2, backend: bk), want_i8, "Quantization.dot_i8_i8 extremes n=#{n} #{bk}")
        end
      end

      # Past 2^32 inside every 32-bit accumulator lane, plus a scalar tail.
      big = 4_194_319
      u8_max = Slice(UInt8).new(big, 255_u8)
      i8_min = Slice(Int8).new(big, -128_i8)
      backends.each do |bk|
        check(SIMD::Quantization.dot_u8_i8(u8_max, i8_min, backend: bk), (big.to_i64 * -32_640_i64).to_i32!, "Quantization.dot_u8_i8 lane wrap #{bk}")
        check(SIMD::Quantization.dot_i8_i8(i8_min, i8_min, backend: bk), (big.to_i64 * 16_384_i64).to_i32!, "Quantization.dot_i8_i8 lane wrap #{bk}")
      end

      canary = 0x1357_2468_i32
      {1, 3, 4, 5, 8, 9}.each do |m|
        QUANT_GEMV_K.each do |k|
          mat = make_bytes(m * k, (m * 31 + k).to_u32)
          x = make_i8(k, k.to_u32)
          want = Array(Int32).new(m) { |r| oracle_dot(mat[r * k, k], x) }
          backends.each do |bk|
            buf = Slice(Int32).new(m + 1, canary)
            SIMD::Quantization.gemv_u8_i8_i32(buf[0, m], mat, x, m, k, backend: bk)
            m.times { |r| check(buf[r], want[r], "Quantization.gemv_u8_i8_i32 #{m}x#{k} row #{r} #{bk}") }
            check(buf[m], canary, "Quantization.gemv_u8_i8_i32 #{m}x#{k} canary #{bk}")
          end
        end
      end

      check_raises(ArgumentError, "Quantization.dot_u8_i8 length mismatch") do
        SIMD::Quantization.dot_u8_i8(Bytes.new(4), Slice(Int8).new(5, 0_i8))
      end

      run_quant_direct_kernels
    end

    # `Auto` enters the DotProd/I8MM kernels only from 32 bytes (dot) and 24
    # columns (gemv), so call them directly at every length too: their
    # shorter paths stay correct if those thresholds change.
    def self.run_quant_direct_kernels : Nil
      QUANT_SIZES.each do |n|
        u8 = make_bytes(n, 29_u32)
        a = make_i8(n, 53_u32)
        b = make_i8(n, 211_u32)
        if SIMD::CPU.i8mm?
          sum, done = SIMD::ARM::NEON::Quantization.dot_u8_i8_neon_i8mm(u8.to_unsafe, b.to_unsafe, n)
          check(done, n & ~15, "NEON::Quantization.dot_u8_i8_neon_i8mm done n=#{n}")
          check(sum, oracle_dot(u8[0, done], b[0, done]), "NEON::Quantization.dot_u8_i8_neon_i8mm n=#{n}")
        end
        if SIMD::CPU.dotprod?
          sum, done = SIMD::ARM::NEON::Quantization.dot_i8_i8_neon_dotprod(a.to_unsafe, b.to_unsafe, n)
          check(done, n & ~15, "NEON::Quantization.dot_i8_i8_neon_dotprod done n=#{n}")
          check(sum, oracle_dot(a[0, done], b[0, done]), "NEON::Quantization.dot_i8_i8_neon_dotprod n=#{n}")
        end
      end

      return unless SIMD::CPU.i8mm?
      out4 = StaticArray(Int32, 4).new(0_i32)
      (16..256).step(16).each do |k|
        mat = make_bytes(4 * k, k.to_u32)
        x = make_i8(k, (k * 7).to_u32)
        p = mat.to_unsafe
        SIMD::ARM::NEON::Quantization.gemv4_u8_i8_neon_i8mm(p, p + k, p + 2 * k, p + 3 * k, x.to_unsafe, k.to_i64, out4.to_unsafe)
        4.times { |r| check(out4[r], oracle_dot(mat[r * k, k], x), "NEON::Quantization.gemv4_u8_i8_neon_i8mm k=#{k} row #{r}") }
      end
    end
  end

  ARM64::Numeric::Check.run_half_float
  ARM64::Numeric::Check.run_bf16_ftz_boundaries
  ARM64::Numeric::Check.run_math
  ARM64::Numeric::Check.run_distances
  ARM64::Numeric::Check.run_complex
  ARM64::Numeric::Check.run_quant
  puts "NUMERIC ARM64 NATIVE CONFORMANCE PASS: #{ARM64::Numeric::Check.checks} checks; neon=#{SIMD::CPU.features.neon?} arm_fp16=#{SIMD::CPU.arm_fp16?} arm_bf16=#{SIMD::CPU.arm_bf16?} dotprod=#{SIMD::CPU.dotprod?} i8mm=#{SIMD::CPU.i8mm?} sve=#{SIMD::CPU.sve?}"
{% else %}
  abort "This ARM64 native conformance probe requires aarch64"
{% end %}
