require "./spec-helper"
require "./support/guard-page"

# Auto and every explicit backend this CPU accepts, SSE41, AVX512 and SVE
# included. For nonempty inputs, explicit requests select the best kernel
# at or below the requested tier (docs/PLAN.md D4).
private def active_float_distance_backends : Array(SIMD::Backend)
  [SIMD::Backend::Auto] + explicit_backends
end

private def ref_dot_f64(a : Slice(Float32) | Slice(Float64), b : Slice(Float32) | Slice(Float64)) : Float64
  acc = 0.0_f64
  a.size.times { |i| acc += a[i].to_f64 * b[i].to_f64 }
  acc
end

private def ref_l2_sq_f64(a : Slice(Float32) | Slice(Float64), b : Slice(Float32) | Slice(Float64)) : Float64
  acc = 0.0_f64
  a.size.times do |i|
    d = a[i].to_f64 - b[i].to_f64
    acc += d * d
  end
  acc
end

private def ref_cosine_f64(a : Slice(Float32) | Slice(Float64), b : Slice(Float32) | Slice(Float64)) : Float64
  return 0.0_f64 if a.empty?
  dot = 0.0_f64
  na = 0.0_f64
  nb = 0.0_f64
  a.size.times do |i|
    va = a[i].to_f64
    vb = b[i].to_f64
    dot += va * vb
    na += va * va
    nb += vb * vb
  end
  return Float64::NAN if dot.nan? || na.nan? || nb.nan?
  return 0.0_f64 if na == 0.0_f64 || nb == 0.0_f64
  dot / (Math.sqrt(na) * Math.sqrt(nb))
end

private def assert_close_f32(actual : Float32, expected : Float64, rel_tol : Float64 = 1e-4, abs_tol : Float64 = 1e-4) : Nil
  diff = (actual.to_f64 - expected).abs
  bound = abs_tol + rel_tol * expected.abs
  diff.should be <= bound
end

private def assert_close_f64(actual : Float64, expected : Float64, rel_tol : Float64 = 1e-11, abs_tol : Float64 = 1e-11) : Nil
  diff = (actual - expected).abs
  bound = abs_tol + rel_tol * expected.abs
  diff.should be <= bound
end

private def guard_slice(ptr : UInt8*, n : Int32, at_end : Bool, _type : T.class) : Slice(T) forall T
  bytes = n * sizeof(T)
  base = at_end ? (ptr - bytes) : ptr
  Slice(T).new(base.as(Pointer(T)), n)
end

describe "Float32 and Float64 distances" do
  describe "empty and zero-vector semantics" do
    it "returns 0.0 for dot/l2/cosine_similarity and 1.0 for cosine_distance on empty slices" do
      e32 = Slice(Float32).empty
      e64 = Slice(Float64).empty
      active_float_distance_backends.each do |bk|
        SIMD.dot_f32(e32, e32, backend: bk).should eq(0.0_f32)
        SIMD.dot_f64(e64, e64, backend: bk).should eq(0.0_f64)
        SIMD.l2_squared_f32(e32, e32, backend: bk).should eq(0.0_f32)
        SIMD.l2_squared_f64(e64, e64, backend: bk).should eq(0.0_f64)
        SIMD.l2_f32(e32, e32, backend: bk).should eq(0.0_f32)
        SIMD.l2_f64(e64, e64, backend: bk).should eq(0.0_f64)
        SIMD.cosine_similarity_f32(e32, e32, backend: bk).should eq(0.0_f64)
        SIMD.cosine_similarity_f64(e64, e64, backend: bk).should eq(0.0_f64)
        SIMD.cosine_distance_f32(e32, e32, backend: bk).should eq(1.0_f64)
        SIMD.cosine_distance_f64(e64, e64, backend: bk).should eq(1.0_f64)
      end
    end

    it "handles all-zero and one-zero vectors cleanly" do
      [1, 3, 4, 8, 16, 33, 65].each do |n|
        z32 = Slice(Float32).new(n, 0.0_f32)
        v32 = Slice(Float32).new(n) { |i| (i + 1).to_f32 * 0.5_f32 }
        z64 = Slice(Float64).new(n, 0.0_f64)
        v64 = Slice(Float64).new(n) { |i| (i + 1).to_f64 * 0.5_f64 }

        active_float_distance_backends.each do |bk|
          SIMD.dot_f32(z32, z32, backend: bk).should eq(0.0_f32)
          SIMD.dot_f32(z32, v32, backend: bk).should eq(0.0_f32)
          SIMD.dot_f32(v32, z32, backend: bk).should eq(0.0_f32)
          SIMD.l2_squared_f32(z32, z32, backend: bk).should eq(0.0_f32)
          SIMD.l2_f32(z32, z32, backend: bk).should eq(0.0_f32)
          SIMD.cosine_similarity_f32(z32, z32, backend: bk).should eq(0.0_f64)
          SIMD.cosine_similarity_f32(z32, v32, backend: bk).should eq(0.0_f64)
          SIMD.cosine_similarity_f32(v32, z32, backend: bk).should eq(0.0_f64)
          SIMD.cosine_distance_f32(z32, z32, backend: bk).should eq(1.0_f64)
          SIMD.cosine_distance_f32(z32, v32, backend: bk).should eq(1.0_f64)
          SIMD.cosine_distance_f32(v32, z32, backend: bk).should eq(1.0_f64)

          SIMD.dot_f64(z64, z64, backend: bk).should eq(0.0_f64)
          SIMD.dot_f64(z64, v64, backend: bk).should eq(0.0_f64)
          SIMD.dot_f64(v64, z64, backend: bk).should eq(0.0_f64)
          SIMD.l2_squared_f64(z64, z64, backend: bk).should eq(0.0_f64)
          SIMD.l2_f64(z64, z64, backend: bk).should eq(0.0_f64)
          SIMD.cosine_similarity_f64(z64, z64, backend: bk).should eq(0.0_f64)
          SIMD.cosine_similarity_f64(z64, v64, backend: bk).should eq(0.0_f64)
          SIMD.cosine_similarity_f64(v64, z64, backend: bk).should eq(0.0_f64)
          SIMD.cosine_distance_f64(z64, z64, backend: bk).should eq(1.0_f64)
          SIMD.cosine_distance_f64(z64, v64, backend: bk).should eq(1.0_f64)
          SIMD.cosine_distance_f64(v64, z64, backend: bk).should eq(1.0_f64)
        end
      end
    end
  end

  describe "geometric identities (identical, opposite, orthogonal, negative)" do
    it "satisfies exact geometric identities across all backends" do
      [2, 4, 8, 16, 34, 66].each do |n|
        a32 = Slice(Float32).new(n) { |i| ((i % 7) - 3).to_f32 + 0.25_f32 }
        neg_a32 = Slice(Float32).new(n) { |i| -a32[i] }
        orth_a32 = Slice(Float32).new(n) { |i| i.even? ? (i + 1).to_f32 : 0.0_f32 }
        orth_b32 = Slice(Float32).new(n) { |i| i.odd? ? -(i + 1).to_f32 : 0.0_f32 }

        a64 = Slice(Float64).new(n) { |i| ((i % 7) - 3).to_f64 + 0.25_f64 }
        neg_a64 = Slice(Float64).new(n) { |i| -a64[i] }
        orth_a64 = Slice(Float64).new(n) { |i| i.even? ? (i + 1).to_f64 : 0.0_f64 }
        orth_b64 = Slice(Float64).new(n) { |i| i.odd? ? -(i + 1).to_f64 : 0.0_f64 }

        active_float_distance_backends.each do |bk|
          # Identical vectors
          SIMD.l2_squared_f32(a32, a32, backend: bk).should eq(0.0_f32)
          SIMD.l2_f32(a32, a32, backend: bk).should eq(0.0_f32)
          assert_close_f64(SIMD.cosine_similarity_f32(a32, a32, backend: bk), 1.0_f64, rel_tol: 1e-6, abs_tol: 1e-6)
          assert_close_f64(SIMD.cosine_distance_f32(a32, a32, backend: bk), 0.0_f64, rel_tol: 1e-6, abs_tol: 1e-6)

          SIMD.l2_squared_f64(a64, a64, backend: bk).should eq(0.0_f64)
          SIMD.l2_f64(a64, a64, backend: bk).should eq(0.0_f64)
          assert_close_f64(SIMD.cosine_similarity_f64(a64, a64, backend: bk), 1.0_f64)
          assert_close_f64(SIMD.cosine_distance_f64(a64, a64, backend: bk), 0.0_f64)

          # Opposite vectors
          assert_close_f64(SIMD.cosine_similarity_f32(a32, neg_a32, backend: bk), -1.0_f64, rel_tol: 1e-6, abs_tol: 1e-6)
          assert_close_f64(SIMD.cosine_distance_f32(a32, neg_a32, backend: bk), 2.0_f64, rel_tol: 1e-6, abs_tol: 1e-6)
          assert_close_f32(SIMD.dot_f32(a32, neg_a32, backend: bk), -ref_dot_f64(a32, a32))

          assert_close_f64(SIMD.cosine_similarity_f64(a64, neg_a64, backend: bk), -1.0_f64)
          assert_close_f64(SIMD.cosine_distance_f64(a64, neg_a64, backend: bk), 2.0_f64)
          assert_close_f64(SIMD.dot_f64(a64, neg_a64, backend: bk), -ref_dot_f64(a64, a64))

          # Orthogonal vectors
          SIMD.dot_f32(orth_a32, orth_b32, backend: bk).should eq(0.0_f32)
          SIMD.cosine_similarity_f32(orth_a32, orth_b32, backend: bk).should eq(0.0_f64)
          SIMD.cosine_distance_f32(orth_a32, orth_b32, backend: bk).should eq(1.0_f64)

          SIMD.dot_f64(orth_a64, orth_b64, backend: bk).should eq(0.0_f64)
          SIMD.cosine_similarity_f64(orth_a64, orth_b64, backend: bk).should eq(0.0_f64)
          SIMD.cosine_distance_f64(orth_a64, orth_b64, backend: bk).should eq(1.0_f64)
        end
      end
    end
  end

  describe "NaN propagation" do
    it "propagates NaN in vector body, tail, and even when paired with a zero vector" do
      [1, 5, 17, 35, 141].each do |n|
        [0, n // 2, n - 1].uniq.each do |pos|
          a32 = Slice(Float32).new(n) { |i| (i + 1).to_f32 }
          b32 = Slice(Float32).new(n) { |i| (i + 2).to_f32 }
          z32 = Slice(Float32).new(n, 0.0_f32)
          a32[pos] = Float32::NAN

          a64 = Slice(Float64).new(n) { |i| (i + 1).to_f64 }
          b64 = Slice(Float64).new(n) { |i| (i + 2).to_f64 }
          z64 = Slice(Float64).new(n, 0.0_f64)
          a64[pos] = Float64::NAN

          active_float_distance_backends.each do |bk|
            SIMD.dot_f32(a32, b32, backend: bk).nan?.should be_true
            SIMD.l2_squared_f32(a32, b32, backend: bk).nan?.should be_true
            SIMD.l2_f32(a32, b32, backend: bk).nan?.should be_true
            SIMD.cosine_similarity_f32(a32, b32, backend: bk).nan?.should be_true
            SIMD.cosine_distance_f32(a32, b32, backend: bk).nan?.should be_true
            SIMD.cosine_similarity_f32(a32, z32, backend: bk).nan?.should be_true
            SIMD.cosine_distance_f32(a32, z32, backend: bk).nan?.should be_true

            SIMD.dot_f64(a64, b64, backend: bk).nan?.should be_true
            SIMD.l2_squared_f64(a64, b64, backend: bk).nan?.should be_true
            SIMD.l2_f64(a64, b64, backend: bk).nan?.should be_true
            SIMD.cosine_similarity_f64(a64, b64, backend: bk).nan?.should be_true
            SIMD.cosine_distance_f64(a64, b64, backend: bk).nan?.should be_true
            SIMD.cosine_similarity_f64(a64, z64, backend: bk).nan?.should be_true
            SIMD.cosine_distance_f64(a64, z64, backend: bk).nan?.should be_true
          end
        end
      end
    end
  end

  describe "length sweeps 0..135 and 1025 across all active backends" do
    it "matches reference for all 10 Float32/Float64 distance methods" do
      lengths = (0..135).to_a + [1025]
      backends = active_float_distance_backends

      lengths.each do |n|
        a32 = Fixture.floats(n, 17)
        b32 = Fixture.floats(n, 89)
        a64 = Slice(Float64).new(n) { |i| (((i * 37 + 13) % 311) - 155).to_f64 / 23.0_f64 }
        b64 = Slice(Float64).new(n) { |i| (((i * 53 + 71) % 313) - 156).to_f64 / 29.0_f64 }

        exp_dot32 = ref_dot_f64(a32, b32)
        exp_l2sq32 = ref_l2_sq_f64(a32, b32)
        exp_l2_32 = Math.sqrt(exp_l2sq32)
        exp_cos32 = ref_cosine_f64(a32, b32)
        exp_cdist32 = 1.0_f64 - exp_cos32

        exp_dot64 = ref_dot_f64(a64, b64)
        exp_l2sq64 = ref_l2_sq_f64(a64, b64)
        exp_l2_64 = Math.sqrt(exp_l2sq64)
        exp_cos64 = ref_cosine_f64(a64, b64)
        exp_cdist64 = 1.0_f64 - exp_cos64

        backends.each do |bk|
          assert_close_f32(SIMD.dot_f32(a32, b32, backend: bk), exp_dot32)
          assert_close_f32(SIMD.l2_squared_f32(a32, b32, backend: bk), exp_l2sq32)
          assert_close_f32(SIMD.l2_f32(a32, b32, backend: bk), exp_l2_32)
          assert_close_f64(SIMD.cosine_similarity_f32(a32, b32, backend: bk), exp_cos32, rel_tol: 1e-4, abs_tol: 1e-4)
          assert_close_f64(SIMD.cosine_distance_f32(a32, b32, backend: bk), exp_cdist32, rel_tol: 1e-4, abs_tol: 1e-4)

          assert_close_f64(SIMD.dot_f64(a64, b64, backend: bk), exp_dot64)
          assert_close_f64(SIMD.l2_squared_f64(a64, b64, backend: bk), exp_l2sq64)
          assert_close_f64(SIMD.l2_f64(a64, b64, backend: bk), exp_l2_64)
          assert_close_f64(SIMD.cosine_similarity_f64(a64, b64, backend: bk), exp_cos64)
          assert_close_f64(SIMD.cosine_distance_f64(a64, b64, backend: bk), exp_cdist64)
        end
      end
    end
  end

  describe "entry validation (negative length, length mismatch, unsupported backend)" do
    it "raises ArgumentError on length mismatch for all 10 methods" do
      a32 = Slice(Float32).new(8, 1.0_f32)
      b32 = Slice(Float32).new(9, 1.0_f32)
      a64 = Slice(Float64).new(8, 1.0_f64)
      b64 = Slice(Float64).new(9, 1.0_f64)

      expect_raises(ArgumentError, /mismatch/) { SIMD.dot_f32(a32, b32) }
      expect_raises(ArgumentError, /mismatch/) { SIMD.dot_f64(a64, b64) }
      expect_raises(ArgumentError, /mismatch/) { SIMD.l2_squared_f32(a32, b32) }
      expect_raises(ArgumentError, /mismatch/) { SIMD.l2_squared_f64(a64, b64) }
      expect_raises(ArgumentError, /mismatch/) { SIMD.l2_f32(a32, b32) }
      expect_raises(ArgumentError, /mismatch/) { SIMD.l2_f64(a64, b64) }
      expect_raises(ArgumentError, /mismatch/) { SIMD.cosine_similarity_f32(a32, b32) }
      expect_raises(ArgumentError, /mismatch/) { SIMD.cosine_similarity_f64(a64, b64) }
      expect_raises(ArgumentError, /mismatch/) { SIMD.cosine_distance_f32(a32, b32) }
      expect_raises(ArgumentError, /mismatch/) { SIMD.cosine_distance_f64(a64, b64) }
    end

    it "checks negative length before length mismatch" do
      neg32 = Slice(Float32).new(Pointer(Float32).null, -1)
      pos32 = Slice(Float32).new(4, 1.0_f32)
      neg64 = Slice(Float64).new(Pointer(Float64).null, -1)
      pos64 = Slice(Float64).new(4, 1.0_f64)

      expect_raises(ArgumentError, /non-negative/) { SIMD.dot_f32(neg32, pos32) }
      expect_raises(ArgumentError, /non-negative/) { SIMD.dot_f64(neg64, pos64) }
      expect_raises(ArgumentError, /non-negative/) { SIMD.l2_squared_f32(neg32, pos32) }
      expect_raises(ArgumentError, /non-negative/) { SIMD.l2_squared_f64(neg64, pos64) }
      expect_raises(ArgumentError, /non-negative/) { SIMD.l2_f32(neg32, pos32) }
      expect_raises(ArgumentError, /non-negative/) { SIMD.l2_f64(neg64, pos64) }
      expect_raises(ArgumentError, /non-negative/) { SIMD.cosine_similarity_f32(neg32, pos32) }
      expect_raises(ArgumentError, /non-negative/) { SIMD.cosine_similarity_f64(neg64, pos64) }
      expect_raises(ArgumentError, /non-negative/) { SIMD.cosine_distance_f32(neg32, pos32) }
      expect_raises(ArgumentError, /non-negative/) { SIMD.cosine_distance_f64(neg64, pos64) }
    end

    it "validates unsupported backend unconditionally even on empty slices" do
      invalid_backend = {% if flag?(:x86_64) %} SIMD::Backend::NEON {% else %} SIMD::Backend::AVX2 {% end %}
      e32 = Slice(Float32).empty
      e64 = Slice(Float64).empty

      expect_raises(ArgumentError) { SIMD.dot_f32(e32, e32, backend: invalid_backend) }
      expect_raises(ArgumentError) { SIMD.dot_f64(e64, e64, backend: invalid_backend) }
      expect_raises(ArgumentError) { SIMD.l2_squared_f32(e32, e32, backend: invalid_backend) }
      expect_raises(ArgumentError) { SIMD.l2_squared_f64(e64, e64, backend: invalid_backend) }
      expect_raises(ArgumentError) { SIMD.l2_f32(e32, e32, backend: invalid_backend) }
      expect_raises(ArgumentError) { SIMD.l2_f64(e64, e64, backend: invalid_backend) }
      expect_raises(ArgumentError) { SIMD.cosine_similarity_f32(e32, e32, backend: invalid_backend) }
      expect_raises(ArgumentError) { SIMD.cosine_similarity_f64(e64, e64, backend: invalid_backend) }
      expect_raises(ArgumentError) { SIMD.cosine_distance_f32(e32, e32, backend: invalid_backend) }
      expect_raises(ArgumentError) { SIMD.cosine_distance_f64(e64, e64, backend: invalid_backend) }
    end
  end

  describe "guard-page safety (with_guarded_start + with_guarded_end)" do
    it "never under-reads or over-reads across lengths 0..135 on all active backends" do
      backends = active_float_distance_backends

      [false, true].each do |at_end|
        run_pair = ->(p1 : UInt8*, p2 : UInt8*) do
          (0..135).each do |n|
            a32 = guard_slice(p1, n, at_end, Float32)
            b32 = guard_slice(p2, n, at_end, Float32)
            n.times do |i|
              a32[i] = ((i % 11) - 5).to_f32 + 0.5_f32
              b32[i] = ((i % 13) - 6).to_f32 - 0.25_f32
            end

            exp_dot32 = ref_dot_f64(a32, b32)
            exp_l2sq32 = ref_l2_sq_f64(a32, b32)
            exp_cos32 = ref_cosine_f64(a32, b32)

            backends.each do |bk|
              assert_close_f32(SIMD.dot_f32(a32, b32, backend: bk), exp_dot32)
              assert_close_f32(SIMD.l2_squared_f32(a32, b32, backend: bk), exp_l2sq32)
              assert_close_f32(SIMD.l2_f32(a32, b32, backend: bk), Math.sqrt(exp_l2sq32))
              assert_close_f64(SIMD.cosine_similarity_f32(a32, b32, backend: bk), exp_cos32, rel_tol: 1e-4, abs_tol: 1e-4)
              assert_close_f64(SIMD.cosine_distance_f32(a32, b32, backend: bk), 1.0_f64 - exp_cos32, rel_tol: 1e-4, abs_tol: 1e-4)
            end

            a64 = guard_slice(p1, n, at_end, Float64)
            b64 = guard_slice(p2, n, at_end, Float64)
            n.times do |i|
              a64[i] = ((i % 11) - 5).to_f64 + 0.5_f64
              b64[i] = ((i % 13) - 6).to_f64 - 0.25_f64
            end

            exp_dot64 = ref_dot_f64(a64, b64)
            exp_l2sq64 = ref_l2_sq_f64(a64, b64)
            exp_cos64 = ref_cosine_f64(a64, b64)

            backends.each do |bk|
              assert_close_f64(SIMD.dot_f64(a64, b64, backend: bk), exp_dot64)
              assert_close_f64(SIMD.l2_squared_f64(a64, b64, backend: bk), exp_l2sq64)
              assert_close_f64(SIMD.l2_f64(a64, b64, backend: bk), Math.sqrt(exp_l2sq64))
              assert_close_f64(SIMD.cosine_similarity_f64(a64, b64, backend: bk), exp_cos64)
              assert_close_f64(SIMD.cosine_distance_f64(a64, b64, backend: bk), 1.0_f64 - exp_cos64)
            end
          end
        end

        if at_end
          Test::Support.with_guarded_end do |p1|
            Test::Support.with_guarded_end do |p2|
              run_pair.call(p1, p2)
            end
          end
        else
          Test::Support.with_guarded_start do |p1|
            Test::Support.with_guarded_start do |p2|
              run_pair.call(p1, p2)
            end
          end
        end
      end
    end
  end

  # Explicit NEON and SVE use SME2 for nonempty dots where supported.
  # Float64 also needs FEAT_SME_F64F64. Auto starts at 14 KiB per input
  # (3,584 or 1,792 elements). A step spans four streaming vectors and
  # a round takes eight steps. That gives 16 and 128
  # Float32 elements at a 128-bit streaming vector length, 256 and 2,048 at
  # 2,048 bits. These lengths cross rounds at every length CI runs, and both
  # floors, the 1 KiB at which the x86 kernels start their four- and
  # eight-accumulator loops (256 and 128 elements), and the 128 elements at
  # which NEON's cosine kernels start twelve. Every product and square is
  # a multiple of 1/256 and every squared difference too, and every
  # partial sum stays under 2^16, so each sum is exact in Float32 whatever
  # its order, and a missed or repeated element cannot hide in rounding.
  describe "dot products, L2 and cosine across the kernels' steps, rounds and floors" do
    lengths = [127, 128, 129, 255, 256, 257, 511, 512, 513, 1023, 1024, 1025, 1791, 1792, 1793,
               2047, 2048, 2049, 3583, 3584, 3585, 4095, 4096, 4097, 16_385]
    fill_a = ->(i : Int32) { ((i % 7) - 3) * 0.125 + 0.0625 }
    fill_b = ->(i : Int32) { ((i % 5) - 2) * 0.25 + 0.125 }

    it "matches the exact sum on every backend" do
      lengths.each do |n|
        a32 = Slice(Float32).new(n) { |i| fill_a.call(i).to_f32 }
        b32 = Slice(Float32).new(n) { |i| fill_b.call(i).to_f32 }
        a64 = Slice(Float64).new(n) { |i| fill_a.call(i) }
        b64 = Slice(Float64).new(n) { |i| fill_b.call(i) }
        exact = ref_dot_f64(a64, b64)
        exact_l2 = ref_l2_sq_f64(a64, b64)
        exact_cos = ref_cosine_f64(a64, b64)
        active_float_distance_backends.each do |bk|
          SIMD.dot_f32(a32, b32, backend: bk).should eq(exact.to_f32)
          SIMD.dot_f64(a64, b64, backend: bk).should eq(exact)
          SIMD.l2_squared_f32(a32, b32, backend: bk).should eq(exact_l2.to_f32)
          SIMD.l2_squared_f64(a64, b64, backend: bk).should eq(exact_l2)
          SIMD.cosine_similarity_f32(a32, b32, backend: bk).should eq(exact_cos)
          SIMD.cosine_similarity_f64(a64, b64, backend: bk).should eq(exact_cos)
        end
      end
    end

    it "never reads past either end of the inputs" do
      [false, true].each do |at_end|
        run_pair = ->(p1 : UInt8*, p2 : UInt8*) do
          lengths.each do |n|
            {% for t in %w(Float32 Float64) %}
              if n * sizeof({{t.id}}) <= Test::Support.guarded_bytes
                a = guard_slice(p1, n, at_end, {{t.id}})
                b = guard_slice(p2, n, at_end, {{t.id}})
                n.times do |i|
                  a[i] = {{t.id}}.new(fill_a.call(i))
                  b[i] = {{t.id}}.new(fill_b.call(i))
                end
                exact = ref_dot_f64(a, b)
                exact_l2 = ref_l2_sq_f64(a, b)
                exact_cos = ref_cosine_f64(a, b)
                active_float_distance_backends.each do |bk|
                  SIMD.{{t == "Float32" ? "dot_f32".id : "dot_f64".id}}(a, b, backend: bk).should eq({{t.id}}.new(exact))
                  SIMD.{{t == "Float32" ? "l2_squared_f32".id : "l2_squared_f64".id}}(a, b, backend: bk).should eq({{t.id}}.new(exact_l2))
                  SIMD.{{t == "Float32" ? "cosine_similarity_f32".id : "cosine_similarity_f64".id}}(a, b, backend: bk).should eq(exact_cos)
                end
              end
            {% end %}
          end
        end

        if at_end
          Test::Support.with_guarded_end do |p1|
            Test::Support.with_guarded_end { |p2| run_pair.call(p1, p2) }
          end
        else
          Test::Support.with_guarded_start do |p1|
            Test::Support.with_guarded_start { |p2| run_pair.call(p1, p2) }
          end
        end
      end
    end
  end

  # Squares leave Float64's range long before the elements do: below about
  # 1e-162 they are zero, above about 1e154 infinite, and they lose digits before
  # that. A power of two changes no digits, so scaling the inputs must not
  # change one bit of the result.
  describe "cosine_similarity_f64 beyond the range of squared Float64 values" do
    fill_a = ->(i : Int32) { ((i % 7) - 3) * 0.125 + 0.0625 }
    fill_b = ->(i : Int32) { ((i % 5) - 2) * 0.25 + 0.125 }
    # The ends, both sides of the limits on the squared norms, and ordinary values.
    exponents = [-1065, -1022, -700, -540, -500, -470, -460, -300, 0, 300, 460, 470, 511, 512, 700, 1023]

    it "gives the same bits at every scale on every backend" do
      [1, 2, 3, 5, 8, 17, 127, 128, 129, 1025].each do |n|
        a = Slice(Float64).new(n) { |i| fill_a.call(i) }
        b = Slice(Float64).new(n) { |i| fill_b.call(i) }
        expected = ref_cosine_f64(a, b)
        exponents.each do |exponent_a|
          scaled_a = a.map { |x| Math.ldexp(x, exponent_a) }
          [exponent_a, -exponent_a.clamp(-1023, 1065), 0].each do |exponent_b|
            scaled_b = b.map { |x| Math.ldexp(x, exponent_b) }
            active_float_distance_backends.each do |bk|
              SIMD.cosine_similarity_f64(scaled_a, scaled_b, backend: bk).should eq(expected)
              SIMD.cosine_distance_f64(scaled_a, scaled_b, backend: bk).should eq(1.0_f64 - expected)
            end
          end
        end
      end
    end

    it "handles huge and tiny elements in one vector" do
      a = Slice[1.0e200, 1.0, 1.0e-200]
      b = Slice[1.0e200, -1.0e200, 3.0]
      largest = Slice(Float64).new(17, Float64::MAX)
      smallest = Slice(Float64).new(17, 5.0e-324)
      active_float_distance_backends.each do |bk|
        assert_close_f64(SIMD.cosine_similarity_f64(a, b, backend: bk), Math.sqrt(0.5))
        assert_close_f64(SIMD.cosine_similarity_f64(largest, largest, backend: bk), 1.0)
        assert_close_f64(SIMD.cosine_similarity_f64(smallest, smallest, backend: bk), 1.0)
        assert_close_f64(SIMD.cosine_similarity_f64(largest, smallest, backend: bk), 1.0)
      end
    end

    it "still returns 0.0 for a zero vector and NaN for NaN or infinite elements" do
      [1, 5, 17, 141].each do |n|
        zero = Slice(Float64).new(n, 0.0)
        [1.0e-200, 1.0, 1.0e200].each do |magnitude|
          a = Slice(Float64).new(n, magnitude)
          [0, n - 1].uniq.each do |pos|
            {Float64::NAN, Float64::INFINITY, -Float64::INFINITY}.each do |special|
              bad = a.dup
              bad[pos] = special
              active_float_distance_backends.each do |bk|
                SIMD.cosine_similarity_f64(zero, a, backend: bk).should eq(0.0)
                SIMD.cosine_similarity_f64(a, zero, backend: bk).should eq(0.0)
                SIMD.cosine_similarity_f64(bad, a, backend: bk).nan?.should be_true
                SIMD.cosine_similarity_f64(a, bad, backend: bk).nan?.should be_true
                SIMD.cosine_similarity_f64(bad, zero, backend: bk).nan?.should be_true
              end
            end
          end
        end
      end
    end

    it "never reads past either end of the inputs" do
      [false, true].each do |at_end|
        run_pair = ->(p1 : UInt8*, p2 : UInt8*) do
          (1..35).each do |n|
            {-700, 700}.each do |exponent|
              a = guard_slice(p1, n, at_end, Float64)
              b = guard_slice(p2, n, at_end, Float64)
              n.times { |i| a[i] = fill_a.call(i); b[i] = fill_b.call(i) }
              expected = ref_cosine_f64(a, b)
              n.times { |i| a[i] = Math.ldexp(a[i], exponent); b[i] = Math.ldexp(b[i], exponent) }
              active_float_distance_backends.each do |bk|
                SIMD.cosine_similarity_f64(a, b, backend: bk).should eq(expected)
              end
            end
          end
        end

        if at_end
          Test::Support.with_guarded_end do |p1|
            Test::Support.with_guarded_end { |p2| run_pair.call(p1, p2) }
          end
        else
          Test::Support.with_guarded_start do |p1|
            Test::Support.with_guarded_start { |p2| run_pair.call(p1, p2) }
          end
        end
      end
    end
  end

  describe "Float64 widening accumulation in cosine_parts_f32 (extreme magnitude regression)" do
    it "avoids Float32 overflow to NaN on 1.0e20_f32 vectors across all backends" do
      a = Slice(Float32).new(16, 1.0e20_f32)
      b = Slice(Float32).new(16, 1.0e20_f32)

      active_float_distance_backends.each do |bk|
        SIMD.cosine_similarity_f32(a, b, backend: bk).should eq(1.0_f64)
        SIMD.cosine_distance_f32(a, b, backend: bk).should eq(0.0_f64)
      end
    end

    it "avoids Float32 underflow to 0.0 on 1.0e-25_f32 vectors across all backends" do
      a = Slice(Float32).new(16, 1.0e-25_f32)
      b = Slice(Float32).new(16, 1.0e-25_f32)

      active_float_distance_backends.each do |bk|
        SIMD.cosine_similarity_f32(a, b, backend: bk).should eq(1.0_f64)
        SIMD.cosine_distance_f32(a, b, backend: bk).should eq(0.0_f64)
      end
    end

    it "avoids mixed-precision tail sign flip on len=17 1.0e-25_f32 vectors across all backends" do
      a = Slice(Float32).new(17, 1.0e-25_f32)
      b = Slice(Float32).new(17, 1.0e-25_f32)
      b[16] = -1.0e-25_f32
      expected = 15.0_f64 / 17.0_f64

      active_float_distance_backends.each do |bk|
        (SIMD.cosine_similarity_f32(a, b, backend: bk) - expected).abs.should be <= 1e-12
      end
    end
  end
end
