require "./spec_helper"

# 49..63 SSE2/AVX2 mismatch uses one opaque ASM block with only in-bounds
# unaligned loads. Every possible mismatch position must return the first hit.
describe "P04-C short first_mismatch" do
  {% if flag?(:x86_64) %}
    it "matches scalar across 32..63 lengths and unaligned offsets" do
      (32..63).each do |n|
        8.times do |offset|
          raw = Bytes.new(n + offset + 32, 0xee_u8)
          left = raw[offset, n]
          left.fill(0x31_u8)
          right_raw = Bytes.new(n + offset + 32, 0xdd_u8)
          right = right_raw[offset, n]
          right.fill(0x31_u8)
          backends = [SIMD::Backend::Scalar, SIMD::Backend::Auto, SIMD::Backend::SSE2, SIMD::Backend::AVX2].select { |backend| SIMD::CPU.supported?(backend) }
          backends.each do |backend|
            SIMD.first_mismatch(left, right, backend: backend).should be_nil
            SIMD.equal_bytes?(left, right, backend: backend).should be_true
          end
          n.times do |index|
            right[index] = 0x32_u8
            backends.each do |backend|
              SIMD.first_mismatch(left, right, backend: backend).should eq(index)
              SIMD.equal_bytes?(left, right, backend: backend).should be_false
            end
            right[index] = 0x31_u8
          end
          right[n - 1] = 0x32_u8
          right[0] = 0x34_u8
          backends.each do |backend|
            SIMD.first_mismatch(left, right, backend: backend).should eq(0)
          end
          raw[0, offset].all?(0xee_u8).should be_true
          raw[offset + n, 32].all?(0xee_u8).should be_true
          right_raw[0, offset].all?(0xdd_u8).should be_true
          right_raw[offset + n, 32].all?(0xdd_u8).should be_true
        end
      end
    end

    it "leaves the outside sizes on their original implementations" do
      [0, 1, 15, 16, 17, 31, 64, 65, 96, 127, 128].each do |n|
        a = Bytes.new(n, 0x10_u8)
        b = a.dup
        backends = [SIMD::Backend::Scalar, SIMD::Backend::Auto, SIMD::Backend::SSE2, SIMD::Backend::AVX2].select { |backend| SIMD::CPU.supported?(backend) }
        backends.each { |backend| SIMD.first_mismatch(a, b, backend: backend).should be_nil }
        next if n == 0
        [0, n // 2, n - 1].uniq.each do |index|
          b[index] = 0x11_u8
          backends.each { |backend| SIMD.first_mismatch(a, b, backend: backend).should eq(index) }
          b[index] = 0x10_u8
        end
      end
    end

    it "rejects unequal input lengths" do
      expect_raises(ArgumentError) { SIMD.first_mismatch(Bytes[1, 2, 3], Bytes[1, 2], backend: SIMD::Backend::Scalar) }
    end
  {% end %}
end
