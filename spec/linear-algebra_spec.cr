require "../src/SIMD/algebra/linear"
require "./spec-helper"
require "./support/guard-page"

# Auto and every explicit backend this CPU accepts, SSE41, AVX512 and SVE
# included. For nonempty inputs, explicit requests select the best kernel
# at or below the requested tier (docs/PLAN.md D4).
private def linalg_active_backends : Array(SIMD::Backend)
  [SIMD::Backend::Auto] + explicit_backends
end

private def ref_gemv_f64(a : Slice(Float64), x : Slice(Float64), y_init : Slice(Float64), m : Int32, k : Int32, alpha : Float64, beta : Float64) : Array(Float64)
  Array(Float64).new(m) do |i|
    sum = 0.0_f64
    k.times { |j| sum += a[i * k + j] * x[j] }
    beta == 0.0_f64 ? (alpha * sum) : (alpha * sum + beta * y_init[i])
  end
end

private def ref_gemm_f64(a : Slice(Float64), b : Slice(Float64), c_init : Slice(Float64), m : Int32, n : Int32, k : Int32, alpha : Float64, beta : Float64) : Array(Float64)
  Array(Float64).new(m * n) do |idx|
    i = idx // n
    j = idx % n
    sum = 0.0_f64
    k.times { |p| sum += a[i * k + p] * b[p * n + j] }
    beta == 0.0_f64 ? (alpha * sum) : (alpha * sum + beta * c_init[idx])
  end
end

private def make_f32_data(len : Int32, seed : Int32) : Slice(Float32)
  Slice(Float32).new(len) { |i| (((i * 37 + seed * 17) % 101) - 50).to_f32 * 0.05_f32 }
end

private def make_f64_data(len : Int32, seed : Int32) : Slice(Float64)
  Slice(Float64).new(len) { |i| (((i * 41 + seed * 19) % 103) - 51).to_f64 * 0.05_f64 }
end

describe SIMD::Algebra::Linear do
  it "finishes partial blocks and four-row groups at the Int32 dimension limit" do
    limit = Int32::MAX
    blocks = [] of Tuple(Int32, Int32)
    SIMD::Loops.each_matrix_block(limit - 129, limit, 64) { |first, stop| blocks << {first, stop} }
    blocks.should eq([{limit - 129, limit - 65}, {limit - 65, limit - 1}, {limit - 1, limit}])

    groups = [] of Int32
    tail = SIMD::Loops.each_four_rows(limit - 7, limit) { |i| groups << i }
    groups.should eq([limit - 7])
    tail.should eq(limit - 3)
    SIMD::Loops.each_four_rows(limit - 4, limit) { |i| i.should eq(limit - 4) }.should eq(limit)
  end

  describe "backends" do
    # Each call also has a bad argument (a length mismatch or a negative
    # dimension); the backend is reported first.
    it "rejects every explicit backend this CPU lacks, before any argument check" do
      [SIMD::Backend::SSE2, SIMD::Backend::SSE41, SIMD::Backend::AVX2, SIMD::Backend::AVX512, SIMD::Backend::NEON, SIMD::Backend::SVE].each do |backend|
        next if SIMD::CPU.supported?(backend)
        one = Slice(Float32).new(1, 0.0_f32)
        one_d = Slice(Float64).new(1, 0.0_f64)
        f32 = Slice(Float32).empty
        f64 = Slice(Float64).empty
        expect_raises(ArgumentError, /unsupported SIMD backend/) { SIMD::Algebra::Linear.axpy_f32(one, 1.0_f32, f32, backend: backend) }
        expect_raises(ArgumentError, /unsupported SIMD backend/) { SIMD::Algebra::Linear.axpy_f64(one_d, 1.0_f64, f64, backend: backend) }
        expect_raises(ArgumentError, /unsupported SIMD backend/) { SIMD::Algebra::Linear.gemv_f32(f32, f32, f32, -1, 0, backend: backend) }
        expect_raises(ArgumentError, /unsupported SIMD backend/) { SIMD::Algebra::Linear.gemv_f64(f64, f64, f64, -1, 0, backend: backend) }
        expect_raises(ArgumentError, /unsupported SIMD backend/) { SIMD::Algebra::Linear.gemm_f32(f32, f32, f32, -1, 0, 0, backend: backend) }
        expect_raises(ArgumentError, /unsupported SIMD backend/) { SIMD::Algebra::Linear.gemm_f64(f64, f64, f64, -1, 0, 0, backend: backend) }
      end
    end

    # Below one vector of input (axpy) or of `x` (gemv), an explicit backend
    # now calls its kernel, which handles no element, so the scalar loop
    # still computes every result: bit for bit what Scalar computes. Lengths
    # below the narrowest vector (4 Float32, 2 Float64) hold that at every
    # backend.
    it "computes Scalar's result, bit for bit, below one vector" do
      linalg_active_backends.each do |backend|
        {1, 2, 3}.each do |n|
          x = make_f32_data(n, 30)
          want = make_f32_data(n, 31)
          got = want.dup
          SIMD::Algebra::Linear.axpy_f32(want, -1.25_f32, x, backend: SIMD::Backend::Scalar)
          SIMD::Algebra::Linear.axpy_f32(got, -1.25_f32, x, backend: backend)
          got.map(&.unsafe_as(UInt32)).should eq(want.map(&.unsafe_as(UInt32)))

          {1, 4, 5}.each do |m|
            a = make_f32_data(m * n, 32)
            want = Slice(Float32).new(m, 0.0_f32)
            got = Slice(Float32).new(m, 0.0_f32)
            SIMD::Algebra::Linear.gemv_f32(want, a, x, m, n, alpha: 1.5_f32, backend: SIMD::Backend::Scalar)
            SIMD::Algebra::Linear.gemv_f32(got, a, x, m, n, alpha: 1.5_f32, backend: backend)
            got.map(&.unsafe_as(UInt32)).should eq(want.map(&.unsafe_as(UInt32)))
          end
        end

        xd = make_f64_data(1, 33)
        want_d = make_f64_data(1, 34)
        got_d = want_d.dup
        SIMD::Algebra::Linear.axpy_f64(want_d, -1.25_f64, xd, backend: SIMD::Backend::Scalar)
        SIMD::Algebra::Linear.axpy_f64(got_d, -1.25_f64, xd, backend: backend)
        got_d[0].unsafe_as(UInt64).should eq(want_d[0].unsafe_as(UInt64))
        {1, 4, 5}.each do |m|
          ad = make_f64_data(m, 35)
          want_d = Slice(Float64).new(m, 0.0_f64)
          got_d = Slice(Float64).new(m, 0.0_f64)
          SIMD::Algebra::Linear.gemv_f64(want_d, ad, xd, m, 1, alpha: 1.5_f64, backend: SIMD::Backend::Scalar)
          SIMD::Algebra::Linear.gemv_f64(got_d, ad, xd, m, 1, alpha: 1.5_f64, backend: backend)
          got_d.map(&.unsafe_as(UInt64)).should eq(want_d.map(&.unsafe_as(UInt64)))
        end
      end
    end
  end

  describe "axpy_f32" do
    it "matches Float64 reference across lengths and alpha values on all backends" do
      canary = 0x5A5A_5A5A_u32.unsafe_as(Float32)
      lengths = [0, 1, 3, 5, 7, 15, 16, 17, 33, 64, 97, 129]
      alphas = [0.0_f32, 1.0_f32, -1.0_f32, 2.5_f32, -0.75_f32]

      lengths.each do |n|
        x = make_f32_data(n, 1)
        y_init = make_f32_data(n, 2)
        alphas.each do |alpha|
          linalg_active_backends.each do |backend|
            buf = Slice(Float32).new(n + 1, canary)
            y = buf[0, n]
            y_init.copy_to(y)
            SIMD::Algebra::Linear.axpy_f32(y, alpha, x, backend: backend)
            buf[n].unsafe_as(UInt32).should eq(canary.unsafe_as(UInt32))
            n.times do |i|
              expected = alpha.to_f64 * x[i].to_f64 + y_init[i].to_f64
              (y[i].to_f64 - expected).abs.should be <= 1.0e-5_f64
            end
          end
        end
      end
    end

    it "supports exact in-place aliasing (y == x)" do
      n = 37
      orig = make_f32_data(n, 3)
      expected = orig.dup
      SIMD::Algebra::Linear.axpy_f32(expected, -1.75_f32, expected, backend: SIMD::Backend::Scalar)

      linalg_active_backends.each do |backend|
        y = orig.dup
        SIMD::Algebra::Linear.axpy_f32(y, -1.75_f32, y, backend: backend)
        n.times do |i|
          (y[i] - expected[i]).abs.should be <= 1.0e-5_f32
        end
      end
    end

    it "validates writable empty dst, length mismatch, and partial overlap" do
      ro_empty = Slice(Float32).new(Pointer(Float32).null, 0, read_only: true)
      empty = Slice(Float32).empty
      expect_raises(ArgumentError) { SIMD::Algebra::Linear.axpy_f32(ro_empty, 1.0_f32, empty) }

      expect_raises(ArgumentError) { SIMD::Algebra::Linear.axpy_f32(Slice(Float32).new(4, 0.0_f32), 1.0_f32, Slice(Float32).new(5, 0.0_f32)) }

      buf = Slice(Float32).new(16, 1.0_f32)
      expect_raises(ArgumentError) { SIMD::Algebra::Linear.axpy_f32(buf[0, 12], 2.0_f32, buf[4, 12]) }
      expect_raises(ArgumentError) { SIMD::Algebra::Linear.axpy_f32(buf[4, 12], 2.0_f32, buf[0, 12]) }
    end
  end

  describe "axpy_f64" do
    it "matches reference across lengths and alpha values on all backends" do
      canary = 0x5A5A_5A5A_5A5A_5A5A_u64.unsafe_as(Float64)
      lengths = [0, 1, 3, 5, 7, 15, 16, 17, 33, 64, 97, 129]
      alphas = [0.0_f64, 1.0_f64, -1.0_f64, 2.5_f64, -0.75_f64]

      lengths.each do |n|
        x = make_f64_data(n, 4)
        y_init = make_f64_data(n, 5)
        alphas.each do |alpha|
          linalg_active_backends.each do |backend|
            buf = Slice(Float64).new(n + 1, canary)
            y = buf[0, n]
            y_init.copy_to(y)
            SIMD::Algebra::Linear.axpy_f64(y, alpha, x, backend: backend)
            buf[n].unsafe_as(UInt64).should eq(canary.unsafe_as(UInt64))
            n.times do |i|
              expected = alpha * x[i] + y_init[i]
              (y[i] - expected).abs.should be <= 1.0e-12_f64
            end
          end
        end
      end
    end

    it "supports exact in-place aliasing (y == x) and rejects partial overlap and read-only empty dst" do
      n = 37
      orig = make_f64_data(n, 6)
      expected = orig.dup
      SIMD::Algebra::Linear.axpy_f64(expected, 2.25_f64, expected, backend: SIMD::Backend::Scalar)

      linalg_active_backends.each do |backend|
        y = orig.dup
        SIMD::Algebra::Linear.axpy_f64(y, 2.25_f64, y, backend: backend)
        n.times { |i| (y[i] - expected[i]).abs.should be <= 1.0e-12_f64 }
      end

      ro_empty = Slice(Float64).new(Pointer(Float64).null, 0, read_only: true)
      expect_raises(ArgumentError) { SIMD::Algebra::Linear.axpy_f64(ro_empty, 1.0_f64, Slice(Float64).empty) }

      buf = Slice(Float64).new(16, 1.0_f64)
      expect_raises(ArgumentError) { SIMD::Algebra::Linear.axpy_f64(buf[0, 10], 1.0_f64, buf[2, 10]) }
    end
  end

  describe "gemv_f32" do
    it "matches Float64 reference across rectangular, prime, zero, and large dimensions" do
      canary = 0x5A5A_5A5A_u32.unsafe_as(Float32)
      shapes = [
        {0, 0}, {0, 5}, {5, 0}, {1, 1}, {1, 17}, {3, 7},
        {4, 16}, {5, 33}, {7, 15}, {16, 17}, {17, 33}, {33, 64}, {64, 97},
        {5, 40}, {6, 143}, {3, 263},
      ]
      params = [
        {1.0_f32, 0.0_f32},
        {1.0_f32, 1.0_f32},
        {0.0_f32, 1.0_f32},
        {-1.5_f32, 2.25_f32},
        {0.5_f32, -0.75_f32},
      ]

      shapes.each do |m, k|
        a = make_f32_data(m * k, 7)
        x = make_f32_data(k, 8)
        y_init = make_f32_data(m, 9)
        a_f64 = Slice(Float64).new(m * k) { |i| a[i].to_f64 }
        x_f64 = Slice(Float64).new(k) { |i| x[i].to_f64 }
        y_f64 = Slice(Float64).new(m) { |i| y_init[i].to_f64 }

        params.each do |alpha, beta|
          ref = ref_gemv_f64(a_f64, x_f64, y_f64, m, k, alpha.to_f64, beta.to_f64)
          linalg_active_backends.each do |backend|
            buf = Slice(Float32).new(m + 1, canary)
            y = buf[0, m]
            y_init.copy_to(y)
            SIMD::Algebra::Linear.gemv_f32(y, a, x, m, k, alpha: alpha, beta: beta, backend: backend)
            buf[m].unsafe_as(UInt32).should eq(canary.unsafe_as(UInt32))
            m.times do |i|
              tol = 1.0e-3_f64 + 1.0e-4_f64 * ref[i].abs
              (y[i].to_f64 - ref[i]).abs.should be <= tol
            end
          end
        end
      end
    end

    it "overwrites NaN in y cleanly when beta == 0.0 (including k == 0)" do
      [{9, 35}, {7, 0}].each do |m, k|
        a = make_f32_data(m * k, 10)
        x = make_f32_data(k, 11)
        a_f64 = Slice(Float64).new(m * k) { |i| a[i].to_f64 }
        x_f64 = Slice(Float64).new(k) { |i| x[i].to_f64 }
        y_zero = Slice(Float64).new(m, 0.0_f64)
        ref = ref_gemv_f64(a_f64, x_f64, y_zero, m, k, 1.5_f64, 0.0_f64)

        linalg_active_backends.each do |backend|
          y = Slice(Float32).new(m, Float32::NAN)
          SIMD::Algebra::Linear.gemv_f32(y, a, x, m, k, alpha: 1.5_f32, beta: 0.0_f32, backend: backend)
          m.times do |i|
            y[i].nan?.should be_false
            (y[i].to_f64 - ref[i]).abs.should be <= 1.0e-3_f64
          end
        end
      end
    end

    it "validates writable empty y, negative dims, dimension mismatch, overflow, and overlap" do
      ro_empty = Slice(Float32).new(Pointer(Float32).null, 0, read_only: true)
      empty = Slice(Float32).empty
      expect_raises(ArgumentError) { SIMD::Algebra::Linear.gemv_f32(ro_empty, empty, empty, 0, 0) }
      expect_raises(ArgumentError) { SIMD::Algebra::Linear.gemv_f32(empty, empty, empty, -1, 0) }
      expect_raises(ArgumentError) { SIMD::Algebra::Linear.gemv_f32(empty, empty, empty, 0, -1) }
      expect_raises(ArgumentError) { SIMD::Algebra::Linear.gemv_f32(Slice(Float32).new(2, 0.0_f32), Slice(Float32).new(5, 0.0_f32), Slice(Float32).new(3, 0.0_f32), 2, 3) }
      # Int32 overflow guard: 65536 * 65536 wraps to 0 in Int32
      expect_raises(ArgumentError) { SIMD::Algebra::Linear.gemv_f32(Slice(Float32).new(65536, 0.0_f32), empty, Slice(Float32).new(65536, 0.0_f32), 65536, 65536) }

      buf = Slice(Float32).new(20, 1.0_f32)
      expect_raises(ArgumentError) { SIMD::Algebra::Linear.gemv_f32(buf[0, 4], buf[0, 16], Slice(Float32).new(4, 1.0_f32), 4, 4) }
      expect_raises(ArgumentError) { SIMD::Algebra::Linear.gemv_f32(buf[0, 4], Slice(Float32).new(16, 1.0_f32), buf[0, 4], 4, 4) }
    end
  end

  describe "gemv_f64" do
    it "matches reference across rectangular, prime, zero, and large dimensions" do
      canary = 0x5A5A_5A5A_5A5A_5A5A_u64.unsafe_as(Float64)
      shapes = [
        {0, 0}, {0, 5}, {5, 0}, {1, 1}, {1, 17}, {3, 7},
        {4, 16}, {5, 33}, {7, 15}, {16, 17}, {17, 33}, {33, 64}, {64, 97},
        {5, 40}, {6, 143}, {3, 263},
      ]
      params = [
        {1.0_f64, 0.0_f64},
        {1.0_f64, 1.0_f64},
        {0.0_f64, 1.0_f64},
        {-1.5_f64, 2.25_f64},
        {0.5_f64, -0.75_f64},
      ]

      shapes.each do |m, k|
        a = make_f64_data(m * k, 12)
        x = make_f64_data(k, 13)
        y_init = make_f64_data(m, 14)

        params.each do |alpha, beta|
          ref = ref_gemv_f64(a, x, y_init, m, k, alpha, beta)
          linalg_active_backends.each do |backend|
            buf = Slice(Float64).new(m + 1, canary)
            y = buf[0, m]
            y_init.copy_to(y)
            SIMD::Algebra::Linear.gemv_f64(y, a, x, m, k, alpha: alpha, beta: beta, backend: backend)
            buf[m].unsafe_as(UInt64).should eq(canary.unsafe_as(UInt64))
            m.times do |i|
              tol = 1.0e-11_f64 + 1.0e-12_f64 * ref[i].abs
              (y[i] - ref[i]).abs.should be <= tol
            end
          end
        end
      end
    end

    it "overwrites NaN in y cleanly when beta == 0.0 (including k == 0)" do
      [{9, 35}, {7, 0}].each do |m, k|
        a = make_f64_data(m * k, 15)
        x = make_f64_data(k, 16)
        y_zero = Slice(Float64).new(m, 0.0_f64)
        ref = ref_gemv_f64(a, x, y_zero, m, k, -2.0_f64, 0.0_f64)

        linalg_active_backends.each do |backend|
          y = Slice(Float64).new(m, Float64::NAN)
          SIMD::Algebra::Linear.gemv_f64(y, a, x, m, k, alpha: -2.0_f64, beta: 0.0_f64, backend: backend)
          m.times do |i|
            y[i].nan?.should be_false
            (y[i] - ref[i]).abs.should be <= 1.0e-11_f64
          end
        end
      end
    end

    it "validates writable empty y, negative dims, dimension mismatch, and overlap" do
      ro_empty = Slice(Float64).new(Pointer(Float64).null, 0, read_only: true)
      empty = Slice(Float64).empty
      expect_raises(ArgumentError) { SIMD::Algebra::Linear.gemv_f64(ro_empty, empty, empty, 0, 0) }
      expect_raises(ArgumentError) { SIMD::Algebra::Linear.gemv_f64(empty, empty, empty, -1, 0) }
      buf = Slice(Float64).new(20, 1.0_f64)
      expect_raises(ArgumentError) { SIMD::Algebra::Linear.gemv_f64(buf[0, 4], buf[2, 16], Slice(Float64).new(4, 1.0_f64), 4, 4) }
    end
  end

  describe "gemm_f32" do
    it "matches Float64 reference across rectangular, prime, zero, and multi-block dimensions" do
      canary = 0x5A5A_5A5A_u32.unsafe_as(Float32)
      shapes = [
        {0, 0, 0}, {0, 5, 3}, {5, 0, 3}, {5, 3, 0},
        {1, 1, 1}, {1, 17, 7}, {3, 5, 7}, {4, 16, 8},
        {4, 32, 5}, {5, 17, 33}, {7, 33, 15}, {17, 33, 19},
        {33, 64, 17}, {64, 97, 65}, {70, 130, 68},
        # 4 to 15 columns past NEON's 4 x 16 tiles, for its 4 x 4 kernel.
        {8, 28, 13}, {9, 44, 23}, {6, 23, 70},
        # B's rows 4 KiB apart and m >= 64: gemm packs B's tiles.
        {66, 1024, 70},
        # Over SME's 512 steps of k a block, which then adds to C.
        {19, 70, 530},
      ]
      params = [
        {1.0_f32, 0.0_f32},
        {1.0_f32, 1.0_f32},
        {0.0_f32, 1.0_f32},
        {-1.25_f32, 0.75_f32},
      ]

      shapes.each do |m, n, k|
        a = make_f32_data(m * k, 20)
        b = make_f32_data(k * n, 21)
        c_init = make_f32_data(m * n, 22)
        a_f64 = Slice(Float64).new(m * k) { |i| a[i].to_f64 }
        b_f64 = Slice(Float64).new(k * n) { |i| b[i].to_f64 }
        c_f64 = Slice(Float64).new(m * n) { |i| c_init[i].to_f64 }

        params.each do |alpha, beta|
          ref = ref_gemm_f64(a_f64, b_f64, c_f64, m, n, k, alpha.to_f64, beta.to_f64)
          linalg_active_backends.each do |backend|
            buf = Slice(Float32).new(m * n + 1, canary)
            c = buf[0, m * n]
            c_init.copy_to(c)
            SIMD::Algebra::Linear.gemm_f32(c, a, b, m, n, k, alpha: alpha, beta: beta, backend: backend)
            buf[m * n].unsafe_as(UInt32).should eq(canary.unsafe_as(UInt32))
            (m * n).times do |idx|
              tol = 2.0e-3_f64 + 1.0e-4_f64 * ref[idx].abs
              (c[idx].to_f64 - ref[idx]).abs.should be <= tol
            end
          end
        end
      end
    end

    it "overwrites NaN in C cleanly when beta == 0.0 (single-block, multi-block k > 64, and k == 0)" do
      [{9, 35, 19}, {9, 35, 70}, {5, 17, 0}].each do |m, n, k|
        a = make_f32_data(m * k, 23)
        b = make_f32_data(k * n, 24)
        a_f64 = Slice(Float64).new(m * k) { |i| a[i].to_f64 }
        b_f64 = Slice(Float64).new(k * n) { |i| b[i].to_f64 }
        c_zero = Slice(Float64).new(m * n, 0.0_f64)
        ref = ref_gemm_f64(a_f64, b_f64, c_zero, m, n, k, 1.5_f64, 0.0_f64)

        linalg_active_backends.each do |backend|
          c = Slice(Float32).new(m * n, Float32::NAN)
          SIMD::Algebra::Linear.gemm_f32(c, a, b, m, n, k, alpha: 1.5_f32, beta: 0.0_f32, backend: backend)
          (m * n).times do |idx|
            c[idx].nan?.should be_false
            tol = 2.0e-3_f64 + 1.0e-4_f64 * ref[idx].abs
            (c[idx].to_f64 - ref[idx]).abs.should be <= tol
          end
        end
      end
    end

    it "validates writable empty C, negative dims, dimension mismatch, overflow, and overlap" do
      ro_empty = Slice(Float32).new(Pointer(Float32).null, 0, read_only: true)
      empty = Slice(Float32).empty
      expect_raises(ArgumentError) { SIMD::Algebra::Linear.gemm_f32(ro_empty, empty, empty, 0, 0, 0) }
      expect_raises(ArgumentError) { SIMD::Algebra::Linear.gemm_f32(empty, empty, empty, -1, 0, 0) }
      expect_raises(ArgumentError) { SIMD::Algebra::Linear.gemm_f32(empty, empty, empty, 0, -1, 0) }
      expect_raises(ArgumentError) { SIMD::Algebra::Linear.gemm_f32(empty, empty, empty, 0, 0, -1) }
      expect_raises(ArgumentError) { SIMD::Algebra::Linear.gemm_f32(Slice(Float32).new(3, 0.0_f32), Slice(Float32).new(4, 0.0_f32), Slice(Float32).new(4, 0.0_f32), 2, 2, 2) }
      # Int32 overflow guard: 65536 * 65536 wraps to 0 in Int32
      expect_raises(ArgumentError) { SIMD::Algebra::Linear.gemm_f32(empty, Slice(Float32).new(65536, 0.0_f32), Slice(Float32).new(65536, 0.0_f32), 65536, 65536, 1) }

      buf = Slice(Float32).new(32, 1.0_f32)
      other = Slice(Float32).new(16, 1.0_f32)
      expect_raises(ArgumentError) { SIMD::Algebra::Linear.gemm_f32(buf[0, 16], buf[4, 16], other, 4, 4, 4) }
      expect_raises(ArgumentError) { SIMD::Algebra::Linear.gemm_f32(buf[0, 16], other, buf[4, 16], 4, 4, 4) }
    end
  end

  describe "gemm_f64" do
    it "matches reference across rectangular, prime, zero, and multi-block dimensions" do
      canary = 0x5A5A_5A5A_5A5A_5A5A_u64.unsafe_as(Float64)
      shapes = [
        {0, 0, 0}, {0, 5, 3}, {5, 0, 3}, {5, 3, 0},
        {1, 1, 1}, {1, 17, 7}, {3, 5, 7}, {4, 16, 8},
        {4, 32, 5}, {5, 17, 33}, {7, 33, 15}, {17, 33, 19},
        {33, 64, 17}, {64, 97, 65},
        # 4 to 7 columns past NEON's 4 x 8 tiles, for its 4 x 4 kernel.
        {8, 28, 13}, {9, 44, 23}, {6, 23, 70},
        # B's rows 4 KiB apart and m >= 64: gemm packs B's tiles.
        {66, 512, 70},
        # Over SME's 256 steps of k a block (f64), which then adds to C.
        {19, 70, 270},
      ]
      params = [
        {1.0_f64, 0.0_f64},
        {1.0_f64, 1.0_f64},
        {0.0_f64, 1.0_f64},
        {-1.25_f64, 0.75_f64},
      ]

      shapes.each do |m, n, k|
        a = make_f64_data(m * k, 30)
        b = make_f64_data(k * n, 31)
        c_init = make_f64_data(m * n, 32)

        params.each do |alpha, beta|
          ref = ref_gemm_f64(a, b, c_init, m, n, k, alpha, beta)
          linalg_active_backends.each do |backend|
            buf = Slice(Float64).new(m * n + 1, canary)
            c = buf[0, m * n]
            c_init.copy_to(c)
            SIMD::Algebra::Linear.gemm_f64(c, a, b, m, n, k, alpha: alpha, beta: beta, backend: backend)
            buf[m * n].unsafe_as(UInt64).should eq(canary.unsafe_as(UInt64))
            (m * n).times do |idx|
              tol = 1.0e-11_f64 + 1.0e-12_f64 * ref[idx].abs
              (c[idx] - ref[idx]).abs.should be <= tol
            end
          end
        end
      end
    end

    it "overwrites NaN in C cleanly when beta == 0.0 (single-block, multi-block k > 64, and k == 0)" do
      [{9, 19, 17}, {9, 19, 70}, {5, 9, 0}].each do |m, n, k|
        a = make_f64_data(m * k, 33)
        b = make_f64_data(k * n, 34)
        c_zero = Slice(Float64).new(m * n, 0.0_f64)
        ref = ref_gemm_f64(a, b, c_zero, m, n, k, -1.5_f64, 0.0_f64)

        linalg_active_backends.each do |backend|
          c = Slice(Float64).new(m * n, Float64::NAN)
          SIMD::Algebra::Linear.gemm_f64(c, a, b, m, n, k, alpha: -1.5_f64, beta: 0.0_f64, backend: backend)
          (m * n).times do |idx|
            c[idx].nan?.should be_false
            tol = 1.0e-11_f64 + 1.0e-12_f64 * ref[idx].abs
            (c[idx] - ref[idx]).abs.should be <= tol
          end
        end
      end
    end

    it "validates writable empty C, negative dims, dimension mismatch, and overlap" do
      ro_empty = Slice(Float64).new(Pointer(Float64).null, 0, read_only: true)
      empty = Slice(Float64).empty
      expect_raises(ArgumentError) { SIMD::Algebra::Linear.gemm_f64(ro_empty, empty, empty, 0, 0, 0) }
      expect_raises(ArgumentError) { SIMD::Algebra::Linear.gemm_f64(empty, empty, empty, -1, 0, 0) }
      buf = Slice(Float64).new(32, 1.0_f64)
      other = Slice(Float64).new(16, 1.0_f64)
      expect_raises(ArgumentError) { SIMD::Algebra::Linear.gemm_f64(buf[0, 16], buf[0, 16], other, 4, 4, 4) }
    end
  end

  describe "guard pages" do
    it "never reads or writes before start or past end of guarded pages for axpy, gemv, and gemm" do
      Test::Support.with_guarded_start do |y_start|
        Test::Support.with_guarded_end do |y_end|
          Test::Support.with_guarded_start do |a_start|
            Test::Support.with_guarded_end do |a_end|
              Test::Support.with_guarded_start do |b_start|
                Test::Support.with_guarded_end do |b_end|
                  linalg_active_backends.each do |backend|
                    # AXPY f32 and f64 at start and end boundaries
                    [1, 3, 7, 15, 17, 33].each do |n|
                      # f32
                      y_s = Slice(Float32).new(y_start.as(Float32*), n)
                      x_s = Slice(Float32).new(a_start.as(Float32*), n)
                      n.times { |i| y_s[i] = 1.0_f32; x_s[i] = 2.0_f32 }
                      SIMD::Algebra::Linear.axpy_f32(y_s, 3.0_f32, x_s, backend: backend)
                      y_s[n - 1].should eq(7.0_f32)

                      y_e = Slice(Float32).new((y_end - n * 4).as(Float32*), n)
                      x_e = Slice(Float32).new((a_end - n * 4).as(Float32*), n)
                      n.times { |i| y_e[i] = 1.0_f32; x_e[i] = 2.0_f32 }
                      SIMD::Algebra::Linear.axpy_f32(y_e, 3.0_f32, x_e, backend: backend)
                      y_e[0].should eq(7.0_f32)

                      # f64
                      yd_s = Slice(Float64).new(y_start.as(Float64*), n)
                      xd_s = Slice(Float64).new(a_start.as(Float64*), n)
                      n.times { |i| yd_s[i] = 1.0_f64; xd_s[i] = 2.0_f64 }
                      SIMD::Algebra::Linear.axpy_f64(yd_s, 3.0_f64, xd_s, backend: backend)
                      yd_s[n - 1].should eq(7.0_f64)

                      yd_e = Slice(Float64).new((y_end - n * 8).as(Float64*), n)
                      xd_e = Slice(Float64).new((a_end - n * 8).as(Float64*), n)
                      n.times { |i| yd_e[i] = 1.0_f64; xd_e[i] = 2.0_f64 }
                      SIMD::Algebra::Linear.axpy_f64(yd_e, 3.0_f64, xd_e, backend: backend)
                      yd_e[0].should eq(7.0_f64)
                    end

                    # GEMV f32 and f64 at start and end boundaries; k = 3 is
                    # below one Float32 vector, where explicit backends call
                    # their kernels with no full vector, and k = 135 runs
                    # NEON's two-accumulator 4-row loop and its 16-byte step,
                    # and on every set the distances' dot on the fifth row.
                    [{5, 3}, {5, 17}, {7, 33}, {5, 135}].each do |m, k|
                      # f32
                      y_s = Slice(Float32).new(y_start.as(Float32*), m)
                      a_s = Slice(Float32).new(a_start.as(Float32*), m * k)
                      x_s = Slice(Float32).new(b_start.as(Float32*), k)
                      a_s.fill(1.0_f32)
                      x_s.fill(1.0_f32)
                      SIMD::Algebra::Linear.gemv_f32(y_s, a_s, x_s, m, k, alpha: 1.0_f32, beta: 0.0_f32, backend: backend)
                      y_s[m - 1].should eq(k.to_f32)

                      y_e = Slice(Float32).new((y_end - m * 4).as(Float32*), m)
                      a_e = Slice(Float32).new((a_end - m * k * 4).as(Float32*), m * k)
                      x_e = Slice(Float32).new((b_end - k * 4).as(Float32*), k)
                      a_e.fill(1.0_f32)
                      x_e.fill(1.0_f32)
                      SIMD::Algebra::Linear.gemv_f32(y_e, a_e, x_e, m, k, alpha: 1.0_f32, beta: 0.0_f32, backend: backend)
                      y_e[0].should eq(k.to_f32)

                      # f64
                      yd_s = Slice(Float64).new(y_start.as(Float64*), m)
                      ad_s = Slice(Float64).new(a_start.as(Float64*), m * k)
                      xd_s = Slice(Float64).new(b_start.as(Float64*), k)
                      ad_s.fill(1.0_f64)
                      xd_s.fill(1.0_f64)
                      SIMD::Algebra::Linear.gemv_f64(yd_s, ad_s, xd_s, m, k, alpha: 1.0_f64, beta: 0.0_f64, backend: backend)
                      yd_s[m - 1].should eq(k.to_f64)

                      yd_e = Slice(Float64).new((y_end - m * 8).as(Float64*), m)
                      ad_e = Slice(Float64).new((a_end - m * k * 8).as(Float64*), m * k)
                      xd_e = Slice(Float64).new((b_end - k * 8).as(Float64*), k)
                      ad_e.fill(1.0_f64)
                      xd_e.fill(1.0_f64)
                      SIMD::Algebra::Linear.gemv_f64(yd_e, ad_e, xd_e, m, k, alpha: 1.0_f64, beta: 0.0_f64, backend: backend)
                      yd_e[0].should eq(k.to_f64)
                    end

                    # GEMM f32 and f64 at start and end boundaries; n = 46
                    # ends each row with a partial masked block on AVX-512.
                    [{5, 33, 7}, {7, 17, 9}, {6, 46, 9}].each do |m, n, k|
                      # f32
                      c_s = Slice(Float32).new(y_start.as(Float32*), m * n)
                      a_s = Slice(Float32).new(a_start.as(Float32*), m * k)
                      b_s = Slice(Float32).new(b_start.as(Float32*), k * n)
                      a_s.fill(1.0_f32)
                      b_s.fill(1.0_f32)
                      SIMD::Algebra::Linear.gemm_f32(c_s, a_s, b_s, m, n, k, alpha: 1.0_f32, beta: 0.0_f32, backend: backend)
                      c_s[m * n - 1].should eq(k.to_f32)

                      c_e = Slice(Float32).new((y_end - m * n * 4).as(Float32*), m * n)
                      a_e = Slice(Float32).new((a_end - m * k * 4).as(Float32*), m * k)
                      b_e = Slice(Float32).new((b_end - k * n * 4).as(Float32*), k * n)
                      a_e.fill(1.0_f32)
                      b_e.fill(1.0_f32)
                      SIMD::Algebra::Linear.gemm_f32(c_e, a_e, b_e, m, n, k, alpha: 1.0_f32, beta: 0.0_f32, backend: backend)
                      c_e[0].should eq(k.to_f32)

                      # f64
                      cd_s = Slice(Float64).new(y_start.as(Float64*), m * n)
                      ad_s = Slice(Float64).new(a_start.as(Float64*), m * k)
                      bd_s = Slice(Float64).new(b_start.as(Float64*), k * n)
                      ad_s.fill(1.0_f64)
                      bd_s.fill(1.0_f64)
                      SIMD::Algebra::Linear.gemm_f64(cd_s, ad_s, bd_s, m, n, k, alpha: 1.0_f64, beta: 0.0_f64, backend: backend)
                      cd_s[m * n - 1].should eq(k.to_f64)

                      cd_e = Slice(Float64).new((y_end - m * n * 8).as(Float64*), m * n)
                      ad_e = Slice(Float64).new((a_end - m * k * 8).as(Float64*), m * k)
                      bd_e = Slice(Float64).new((b_end - k * n * 8).as(Float64*), k * n)
                      ad_e.fill(1.0_f64)
                      bd_e.fill(1.0_f64)
                      SIMD::Algebra::Linear.gemm_f64(cd_e, ad_e, bd_e, m, n, k, alpha: 1.0_f64, beta: 0.0_f64, backend: backend)
                      cd_e[0].should eq(k.to_f64)
                    end
                  end
                end
              end
            end
          end
        end
      end
    end
  end
end
