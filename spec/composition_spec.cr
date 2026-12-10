require "./spec_helper"

private def composition_reference(dst : Bytes, input : Bytes, low : UInt8, high : UInt8, yes : Bytes, no : Bytes) : Int32?
  first = nil.as(Int32?)
  input.size.times do |i|
    match = (input[i] >= low && input[i] <= high)
    first ||= i if match
    dst[i] = match ? yes[i] : no[i]
  end
  first
end

describe "one-pass buffer composition" do
  it "matches the independent scalar oracle over page-sized, short, misaligned and unaligned buffers" do
    [0, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 255, 256, 4096, 4097].each do |len|
      3.times do |offset|
        original = Bytes.new(len + 32) { |i| ((i * 53 + len * 11 + offset * 17) & 255).to_u8 }
        input = original[offset, len]
        yes = Bytes.new(len + 18) { |i| ((i * 17 + 63) & 255).to_u8 }[3, len]
        no = Bytes.new(len + 19) { |i| ((i * 119 + 13) & 255).to_u8 }[5, len]
        [{0_u8, 255_u8}, {48_u8, 57_u8}, {128_u8, 240_u8}, {0_u8, 0_u8}, {255_u8, 255_u8}].each do |low, high|
          expected = Bytes.new(len, 0_u8)
          expected_first = composition_reference(expected, input, low, high, yes, no)
          ([SIMD::Backend::Auto] + explicit_backends).each do |backend|
            dst_buf = Bytes.new(len + 40, 0xe2_u8)
            dst = dst_buf[7, len]
            found = SIMD.select_byte_range(dst, input, low, high, yes, no, backend: backend)
            found.should eq(expected_first)
            dst.should eq(expected)
            dst_buf[0, 7].all?(&.== 0xe2_u8).should be_true
            dst_buf[7 + len, 33].all?(&.== 0xe2_u8).should be_true
          end
        end
      end
    end
  end

  it "permits exact dst aliases with every input and rejects partial overlap before writing" do
    src = Bytes.new(65) { |i| ((i * 7 + 30) & 255).to_u8 }
    yes = Bytes.new(65) { |i| ((i * 9 + 24) & 255).to_u8 }
    no = Bytes.new(65) { |i| ((i * 3 + 42) & 255).to_u8 }
    ([SIMD::Backend::Auto] + explicit_backends).each do |backend|
      [0, 1, 2].each do |alias_index|
        parts = {src.dup, yes.dup, no.dup}
        expected = Bytes.new(65)
        first = composition_reference(expected, parts[0], 33_u8, 200_u8, parts[1], parts[2])
        output = parts[alias_index]
        SIMD.select_byte_range(output, parts[0], 33_u8, 200_u8, parts[1], parts[2], backend: backend).should eq(first)
        output.should eq(expected)
      end
    end
    buf = Bytes.new(100, 0x88_u8)
    before = buf.dup
    expect_raises(ArgumentError, /partial overlap/) do
      SIMD.select_byte_range(buf[0, 60], buf[1, 60], 0_u8, 255_u8, buf[0, 60], buf[0, 60])
    end
    buf.should eq(before)
  end

  it "prevalidates range, lengths, writability, and unsupported backends" do
    input = Bytes[0x19, 0x30, 0x39, 0x90]
    yes = Bytes[1, 2, 3, 4]
    no = Bytes[10, 20, 30, 40]
    dst = Bytes.new(4, 0xa5_u8)
    expect_raises(ArgumentError, /invalid byte range/) { SIMD.select_byte_range(dst, input, 60_u8, 30_u8, yes, no) }
    expect_raises(ArgumentError, /length mismatch/) { SIMD.select_byte_range(dst, input, 0_u8, 30_u8, yes[0, 3], no) }
    expect_raises(ArgumentError, /read-only/) { SIMD.select_byte_range(Slice(UInt8).new(dst.to_unsafe, dst.size, read_only: true), input, 0_u8, 30_u8, yes, no) }
    unless SIMD::CPU.supported?(SIMD::Backend::NEON)
      expect_raises(ArgumentError, /unsupported/) { SIMD.select_byte_range(dst, input, 0_u8, 255_u8, yes, no, backend: SIMD::Backend::NEON) }
    end
    dst.should eq(Bytes.new(4, 0xa5_u8))
  end
end
