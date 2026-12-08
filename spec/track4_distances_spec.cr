require "./spec_helper"
require "./support/guard_page"

# Auto and every explicit backend this CPU accepts, SSE41, AVX512 and SVE
# included: an explicit backend runs the best kernel at or below its tier, at
# every length (docs/PLAN.md D4).
private def active_distance_backends : Array(SIMD::Backend)
  [SIMD::Backend::Auto] + explicit_backends
end

private def ref_hamming_bits(a : Bytes, b : Bytes) : UInt64
  total = 0_u64
  a.size.times { |i| total &+= (a[i] ^ b[i]).popcount.to_u64 }
  total
end

private def ref_hamming_bytes(a : Bytes, b : Bytes) : UInt64
  total = 0_u64
  a.size.times { |i| total &+= 1_u64 if a[i] != b[i] }
  total
end

private def ref_bit_counts(a : Bytes, b : Bytes) : {UInt64, UInt64}
  inter = 0_u64
  uni = 0_u64
  a.size.times do |i|
    inter &+= (a[i] & b[i]).popcount.to_u64
    uni &+= (a[i] | b[i]).popcount.to_u64
  end
  {inter, uni}
end

private def distance_guard_slice(ptr : UInt8*, n : Int32, at_end : Bool, _type : T.class) : Slice(T) forall T
  bytes = n * sizeof(T)
  base = at_end ? (ptr - bytes) : ptr
  Slice(T).new(base.as(Pointer(T)), n)
end

describe "Track 4 Wave 4: Bit-Vector Distances" do
  describe "empty and all-zero semantics" do
    it "returns 0 for hamming_bits/hamming_bytes, 1.0 for jaccard_bits, 0.0 for tanimoto_distance_bits on empty inputs" do
      empty_b = Bytes.empty
      empty_u = Slice(UInt64).empty
      active_distance_backends.each do |bk|
        SIMD.hamming_bits(empty_b, empty_b, backend: bk).should eq(0_u64)
        SIMD.hamming_bits(empty_u, empty_u, backend: bk).should eq(0_u64)
        SIMD.hamming_bytes(empty_b, empty_b, backend: bk).should eq(0_u64)
        SIMD.jaccard_bits(empty_b, empty_b, backend: bk).should eq(1.0_f64)
        SIMD.jaccard_bits(empty_u, empty_u, backend: bk).should eq(1.0_f64)
        SIMD.tanimoto_distance_bits(empty_b, empty_b, backend: bk).should eq(0.0_f64)
        SIMD.tanimoto_distance_bits(empty_u, empty_u, backend: bk).should eq(0.0_f64)
      end
    end

    it "returns 1.0 for jaccard_bits and 0.0 for tanimoto_distance_bits on all-zero buffers" do
      [1, 15, 16, 32, 64, 129].each do |n|
        z1 = Bytes.new(n, 0_u8)
        z2 = Bytes.new(n, 0_u8)
        active_distance_backends.each do |bk|
          SIMD.hamming_bits(z1, z2, backend: bk).should eq(0_u64)
          SIMD.hamming_bytes(z1, z2, backend: bk).should eq(0_u64)
          SIMD.jaccard_bits(z1, z2, backend: bk).should eq(1.0_f64)
          SIMD.tanimoto_distance_bits(z1, z2, backend: bk).should eq(0.0_f64)
        end
      end
    end
  end

  describe "accumulator overflow resistance (>31 vectors of 0xFF)" do
    it "computes exact bit counts without UInt8/UInt16 overflow on 512B, 1056B, 2048B, and 4128B all-0xFF inputs" do
      [512, 1056, 2048, 4128].each do |n|
        all_ones = Bytes.new(n, 0xFF_u8)
        all_zeros = Bytes.new(n, 0x00_u8)
        expected_bits = n.to_u64 * 8_u64

        active_distance_backends.each do |bk|
          SIMD.hamming_bits(all_ones, all_zeros, backend: bk).should eq(expected_bits)
          SIMD.hamming_bits(all_ones, all_ones, backend: bk).should eq(0_u64)
          SIMD.hamming_bytes(all_ones, all_zeros, backend: bk).should eq(n.to_u64)
          SIMD.jaccard_bits(all_ones, all_ones, backend: bk).should eq(1.0_f64)
          SIMD.jaccard_bits(all_ones, all_zeros, backend: bk).should eq(0.0_f64)
          SIMD.tanimoto_distance_bits(all_ones, all_ones, backend: bk).should eq(0.0_f64)
          SIMD.tanimoto_distance_bits(all_ones, all_zeros, backend: bk).should eq(1.0_f64)
        end

        u_ones = Slice(UInt64).new(n // 8, UInt64::MAX)
        u_zeros = Slice(UInt64).new(n // 8, 0_u64)
        active_distance_backends.each do |bk|
          SIMD.hamming_bits(u_ones, u_zeros, backend: bk).should eq(expected_bits)
          SIMD.jaccard_bits(u_ones, u_ones, backend: bk).should eq(1.0_f64)
          SIMD.tanimoto_distance_bits(u_ones, u_zeros, backend: bk).should eq(1.0_f64)
        end
      end
    end
  end

  describe "near-1.0 Jaccard / near-0.0 Tanimoto cancellation accuracy (A4)" do
    it "avoids 1.0 - jaccard_bits cancellation when 1 bit differs out of 65,536 set bits" do
      n = 8192 # 65,536 bits
      a = Bytes.new(n, 0xFF_u8)
      b = Bytes.new(n, 0xFF_u8)
      b[4095] = 0xFE_u8 # 1 bit cleared

      expected_jaccard = 65535.0_f64 / 65536.0_f64
      expected_tanimoto = 1.0_f64 / 65536.0_f64

      active_distance_backends.each do |bk|
        SIMD.hamming_bits(a, b, backend: bk).should eq(1_u64)
        SIMD.hamming_bytes(a, b, backend: bk).should eq(1_u64)
        SIMD.jaccard_bits(a, b, backend: bk).should eq(expected_jaccard)
        SIMD.tanimoto_distance_bits(a, b, backend: bk).should eq(expected_tanimoto)
      end

      ua = Slice(UInt64).new(1024, UInt64::MAX)
      ub = Slice(UInt64).new(1024, UInt64::MAX)
      ub[511] = UInt64::MAX ^ 1_u64
      active_distance_backends.each do |bk|
        SIMD.hamming_bits(ua, ub, backend: bk).should eq(1_u64)
        SIMD.jaccard_bits(ua, ub, backend: bk).should eq(expected_jaccard)
        SIMD.tanimoto_distance_bits(ua, ub, backend: bk).should eq(expected_tanimoto)
      end
    end
  end

  describe "length sweeps across all active backends" do
    it "matches scalar reference across Bytes lengths 0..130, 512, 1056, 4128" do
      lengths = (0..130).to_a + [512, 1056, 4128]
      backends = active_distance_backends

      lengths.each do |n|
        a = Fixture.bytes(n, 0x1122_3344_u32 &+ n.to_u32)
        b = Fixture.bytes(n, 0x5566_7788_u32 &+ n.to_u32)
        # Ensure some matching bytes for hamming_bytes
        (0...n).step(5) { |i| b[i] = a[i] }

        exp_hbits = ref_hamming_bits(a, b)
        exp_hbytes = ref_hamming_bytes(a, b)
        inter, uni = ref_bit_counts(a, b)
        exp_jaccard = uni == 0_u64 ? 1.0_f64 : inter.to_f64 / uni.to_f64
        exp_tanimoto = uni == 0_u64 ? 0.0_f64 : (uni - inter).to_f64 / uni.to_f64

        backends.each do |bk|
          SIMD.hamming_bits(a, b, backend: bk).should eq(exp_hbits)
          SIMD.hamming_bytes(a, b, backend: bk).should eq(exp_hbytes)
          SIMD.jaccard_bits(a, b, backend: bk).should eq(exp_jaccard)
          SIMD.tanimoto_distance_bits(a, b, backend: bk).should eq(exp_tanimoto)
        end
      end
    end

    it "matches scalar reference across Slice(UInt64) lengths 0..20, 64, 132, 516" do
      lengths = (0..20).to_a + [64, 132, 516]
      backends = active_distance_backends

      lengths.each do |n|
        a = Slice(UInt64).new(n) { |i| (i.to_u64 &* 0x9E37_79B9_7F4A_7C15_u64) ^ 0xA5A5_5A5A_F0F0_0F0F_u64 }
        b = Slice(UInt64).new(n) { |i| (i.to_u64 &* 0xBF58_476D_1CE4_E5B9_u64) ^ 0x5A5A_A5A5_0F0F_F0F0_u64 }

        exp_hbits = 0_u64
        inter = 0_u64
        uni = 0_u64
        n.times do |i|
          exp_hbits &+= (a[i] ^ b[i]).popcount.to_u64
          inter &+= (a[i] & b[i]).popcount.to_u64
          uni &+= (a[i] | b[i]).popcount.to_u64
        end
        exp_jaccard = uni == 0_u64 ? 1.0_f64 : inter.to_f64 / uni.to_f64
        exp_tanimoto = uni == 0_u64 ? 0.0_f64 : (uni - inter).to_f64 / uni.to_f64

        backends.each do |bk|
          SIMD.hamming_bits(a, b, backend: bk).should eq(exp_hbits)
          SIMD.jaccard_bits(a, b, backend: bk).should eq(exp_jaccard)
          SIMD.tanimoto_distance_bits(a, b, backend: bk).should eq(exp_tanimoto)
        end
      end
    end
  end

  describe "guard-page safety (with_guarded_start + with_guarded_end)" do
    it "never under-reads or over-reads across Bytes lengths 0..130 and Slice(UInt64) lengths 0..40 on every backend" do
      backends = active_distance_backends

      [false, true].each do |at_end|
        run_pair = ->(p1 : UInt8*, p2 : UInt8*) do
          (0..130).each do |n|
            a = distance_guard_slice(p1, n, at_end, UInt8)
            b = distance_guard_slice(p2, n, at_end, UInt8)
            n.times do |i|
              a[i] = (i &* 37 &+ 11).to_u8!
              b[i] = i % 5 == 0 ? a[i] : (i &* 101 &+ 7).to_u8!
            end

            exp_hbits = ref_hamming_bits(a, b)
            exp_hbytes = ref_hamming_bytes(a, b)
            inter, uni = ref_bit_counts(a, b)
            exp_jaccard = uni == 0_u64 ? 1.0_f64 : inter.to_f64 / uni.to_f64
            exp_tanimoto = uni == 0_u64 ? 0.0_f64 : (uni - inter).to_f64 / uni.to_f64

            backends.each do |bk|
              SIMD.hamming_bits(a, b, backend: bk).should eq(exp_hbits)
              SIMD.hamming_bytes(a, b, backend: bk).should eq(exp_hbytes)
              SIMD.jaccard_bits(a, b, backend: bk).should eq(exp_jaccard)
              SIMD.tanimoto_distance_bits(a, b, backend: bk).should eq(exp_tanimoto)
            end
          end

          (0..40).each do |n|
            ua = distance_guard_slice(p1, n, at_end, UInt64)
            ub = distance_guard_slice(p2, n, at_end, UInt64)
            exp_hbits = 0_u64
            inter = 0_u64
            uni = 0_u64
            n.times do |i|
              ua[i] = (i.to_u64 &+ 1_u64) &* 0x9E37_79B9_7F4A_7C15_u64
              ub[i] = (i.to_u64 &+ 7_u64) &* 0xBF58_476D_1CE4_E5B9_u64
              exp_hbits &+= (ua[i] ^ ub[i]).popcount.to_u64
              inter &+= (ua[i] & ub[i]).popcount.to_u64
              uni &+= (ua[i] | ub[i]).popcount.to_u64
            end
            exp_jaccard = uni == 0_u64 ? 1.0_f64 : inter.to_f64 / uni.to_f64
            exp_tanimoto = uni == 0_u64 ? 0.0_f64 : (uni - inter).to_f64 / uni.to_f64

            backends.each do |bk|
              SIMD.hamming_bits(ua, ub, backend: bk).should eq(exp_hbits)
              SIMD.jaccard_bits(ua, ub, backend: bk).should eq(exp_jaccard)
              SIMD.tanimoto_distance_bits(ua, ub, backend: bk).should eq(exp_tanimoto)
            end
          end
        end

        if at_end
          SIMDTestSupport.with_guarded_end do |p1|
            SIMDTestSupport.with_guarded_end do |p2|
              run_pair.call(p1, p2)
            end
          end
        else
          SIMDTestSupport.with_guarded_start do |p1|
            SIMDTestSupport.with_guarded_start do |p2|
              run_pair.call(p1, p2)
            end
          end
        end
      end
    end
  end

  describe "R16 pre-write / entry validation" do
    it "checks negative length before length mismatch and empty?" do
      neg_b = Slice(UInt8).new(Pointer(UInt8).null, -1)
      pos_b = Bytes.new(4, 0_u8)
      neg_u = Slice(UInt64).new(Pointer(UInt64).null, -1)
      pos_u = Slice(UInt64).new(2, 0_u64)

      expect_raises(ArgumentError, /non-negative/) { SIMD.hamming_bits(neg_b, pos_b) }
      expect_raises(ArgumentError, /non-negative/) { SIMD.hamming_bits(pos_b, neg_b) }
      expect_raises(ArgumentError, /non-negative/) { SIMD.hamming_bits(neg_b, neg_b) }
      expect_raises(ArgumentError, /non-negative/) { SIMD.hamming_bits(neg_u, pos_u) }
      expect_raises(ArgumentError, /non-negative/) { SIMD.hamming_bytes(neg_b, pos_b) }
      expect_raises(ArgumentError, /non-negative/) { SIMD.jaccard_bits(neg_b, pos_b) }
      expect_raises(ArgumentError, /non-negative/) { SIMD.jaccard_bits(neg_u, pos_u) }
      expect_raises(ArgumentError, /non-negative/) { SIMD.tanimoto_distance_bits(neg_b, pos_b) }
      expect_raises(ArgumentError, /non-negative/) { SIMD.tanimoto_distance_bits(neg_u, pos_u) }
    end

    it "raises ArgumentError on length mismatch" do
      a = Bytes.new(16, 1_u8)
      b = Bytes.new(17, 1_u8)
      ua = Slice(UInt64).new(2, 1_u64)
      ub = Slice(UInt64).new(3, 1_u64)

      expect_raises(ArgumentError, /mismatch/) { SIMD.hamming_bits(a, b) }
      expect_raises(ArgumentError, /mismatch/) { SIMD.hamming_bits(ua, ub) }
      expect_raises(ArgumentError, /mismatch/) { SIMD.hamming_bytes(a, b) }
      expect_raises(ArgumentError, /mismatch/) { SIMD.jaccard_bits(a, b) }
      expect_raises(ArgumentError, /mismatch/) { SIMD.jaccard_bits(ua, ub) }
      expect_raises(ArgumentError, /mismatch/) { SIMD.tanimoto_distance_bits(a, b) }
      expect_raises(ArgumentError, /mismatch/) { SIMD.tanimoto_distance_bits(ua, ub) }
    end

    it "validates backend unconditionally even on empty slices" do
      invalid_backend = {% if flag?(:x86_64) %} SIMD::Backend::NEON {% else %} SIMD::Backend::AVX2 {% end %}
      empty_b = Bytes.empty
      empty_u = Slice(UInt64).empty

      expect_raises(ArgumentError) { SIMD.hamming_bits(empty_b, empty_b, backend: invalid_backend) }
      expect_raises(ArgumentError) { SIMD.hamming_bits(empty_u, empty_u, backend: invalid_backend) }
      expect_raises(ArgumentError) { SIMD.hamming_bytes(empty_b, empty_b, backend: invalid_backend) }
      expect_raises(ArgumentError) { SIMD.jaccard_bits(empty_b, empty_b, backend: invalid_backend) }
      expect_raises(ArgumentError) { SIMD.jaccard_bits(empty_u, empty_u, backend: invalid_backend) }
      expect_raises(ArgumentError) { SIMD.tanimoto_distance_bits(empty_b, empty_b, backend: invalid_backend) }
      expect_raises(ArgumentError) { SIMD.tanimoto_distance_bits(empty_u, empty_u, backend: invalid_backend) }
    end
  end
end
