require "./spec_helper"

# P03-C: uniform unsigned shifts and rotate-left (not per-lane variable shifts).
describe "P03-C unsigned 32-bit shifts and rotations" do
  it "matches scalar at every vector edge, including counts above lane width" do
    counts = [0_u32, 1_u32, 2_u32, 7_u32, 15_u32, 16_u32, 30_u32, 31_u32,
              32_u32, 33_u32, 63_u32, 64_u32, 255_u32, UInt32::MAX]
    lengths = [0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 129, 1025]
    lengths.each do |length|
      (0..3).each do |offset|
        storage = Slice(UInt32).new(length + offset + 8) { |i| ((i.to_u32 &* 0x9e3779b9_u32) ^ 0xdeadbeef_u32) }
        values = storage[offset, length]
        counts.each do |count|
          {% for operation in [:shift_left, :shift_right, :rotate_left] %}
            expected = Slice(UInt32).new(length)
            SIMD::Scalar.{{operation.id}}(expected, values, count)
            (SIMD.supported_backends + [SIMD::Backend::Auto]).each do |backend|
              actual = Slice(UInt32).new(length, 0xa5a5a5a5_u32)
              SIMD.{{operation.id}}(actual, values, count, backend: backend)
              actual.should eq(expected), "{{operation.id}} length=#{length} offset=#{offset} count=#{count} backend=#{backend}"
            end
          {% end %}
        end
      end
    end
  end

  it "preserves in-place aliases and never writes beyond destination" do
    (SIMD.supported_backends + [SIMD::Backend::Auto]).each do |backend|
      [0_u32, 1_u32, 13_u32, 31_u32, 32_u32, 33_u32, UInt32::MAX].each do |count|
        [0, 1, 3, 4, 5, 7, 8, 9, 16, 17, 64].each do |length|
          data = Slice(UInt32).new(length + 8) { |i| i.to_u32 &* 198491317_u32 }
          {% for operation in [:shift_left, :shift_right, :rotate_left] %}
            expected = Slice(UInt32).new(length)
            SIMD::Scalar.{{operation.id}}(expected, data[2, length], count)
            actual = data.dup
            SIMD.{{operation.id}}(actual[2, length], actual[2, length], count, backend: backend)
            actual[2, length].should eq(expected)
            actual[0, 2].should eq(data[0, 2])
            actual[2 + length, actual.size - 2 - length].should eq(data[2 + length, data.size - 2 - length])
          {% end %}
        end
      end
    end
  end

  it "rejects size mismatches and partial overlaps before writing" do
    block = Slice(UInt32).new(40) { |i| i.to_u32 }
    before = block.dup
    {% for operation in [:shift_left, :shift_right, :rotate_left] %}
      expect_raises(ArgumentError, /length mismatch/) { SIMD.{{operation.id}}(block[1, 16], block[0, 15], 3_u32) }
      expect_raises(ArgumentError, /partial overlap/) { SIMD.{{operation.id}}(block[1, 16], block[0, 16], 3_u32) }
      block.should eq(before)
    {% end %}
  end
end

describe "P03-C widened byte sum" do
  it "matches scalar on empty, misaligned, tails and large extreme-value buffers" do
    [0, 1, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 255, 256, 257, 4096, 65537, 1_048_577].each do |length|
      [0_u8, 1_u8, 255_u8].each do |fill|
        storage = Bytes.new(length + 19, 0xc7_u8)
        (0..3).each do |offset|
          input = storage[offset, length]
          input.fill(fill)
          expected = SIMD::Scalar.sum_widened(input)
          (SIMD.supported_backends + [SIMD::Backend::Auto]).each do |backend|
            SIMD.sum_widened(input, backend: backend).should eq(expected), "length=#{length} fill=#{fill} backend=#{backend}"
          end
        end
      end
    end
  end

  it "matches scalar on patterned data without mutating the source" do
    [17, 63, 65, 1025, 262145].each do |length|
      input = Bytes.new(length) { |i| ((i &* 71 + 89) & 255).to_u8 }
      before = input.dup
      expected = SIMD::Scalar.sum_widened(input)
      (SIMD.supported_backends + [SIMD::Backend::Auto]).each do |backend|
        SIMD.sum_widened(input, backend: backend).should eq(expected)
      end
      input.should eq(before)
    end
  end
end
