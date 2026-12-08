require "./spec_helper"

describe "SIMD byte range operations" do
  it "matches scalar find and count over ranges, offsets, tails and dense inputs" do
    sizes = (0..80).to_a + [95, 96, 97, 127, 128, 129, 255, 256, 257, 1023, 1024, 1025, 65_537]
    ranges = [
      {0_u8, 0_u8},
      {0_u8, 9_u8},
      {0x30_u8, 0x39_u8},
      {0x41_u8, 0x5a_u8},
      {0x61_u8, 0x7a_u8},
      {0x80_u8, 0xff_u8},
      {0_u8, 0xff_u8},
      {0x7f_u8, 0x80_u8},
    ]
    ([SIMD::Backend::Auto] + explicit_backends).each do |backend|
      sizes.each do |size|
        7.times do |offset|
          storage = Bytes.new(size + offset + 64, 0xee_u8)
          input = storage[offset, size]
          input.copy_from(Fixture.bytes(size, (size * 271 + offset * 13).to_u32))
          ranges.each do |low, high|
            SIMD.find_byte_range(input, low, high, backend: backend).should eq(SIMD::Scalar.find_byte_range(input, low, high))
            SIMD.count_byte_range(input, low, high, backend: backend).should eq(SIMD::Scalar.count_byte_range(input, low, high))
          end
          storage[0, offset].all? { |byte| byte == 0xee_u8 }.should be_true
          storage[offset + size, 64].all? { |byte| byte == 0xee_u8 }.should be_true
        end
      end
    end
  end

  it "returns the first range member at SIMD boundaries" do
    ([SIMD::Backend::Auto] + explicit_backends).each do |backend|
      [16, 17, 31, 32, 33, 47, 48, 49, 63, 64, 65, 127, 128, 129].each do |size|
        input = Bytes.new(size, 0x2f_u8)
        [0, 1, 15, 16, 31, 32, 33, 63, 64, size - 1].each do |i|
          next if i < 0 || i >= size
          input[i] = 0x35_u8
          SIMD.find_byte_range(input, 0x30_u8, 0x39_u8, backend: backend).should eq(i)
          SIMD.count_byte_range(input, 0x30_u8, 0x39_u8, backend: backend).should eq(1)
          input[i] = 0x2f_u8
        end
      end
    end
  end

  it "handles full and singleton ranges through public shortcuts" do
    ([SIMD::Backend::Auto] + explicit_backends).each do |backend|
      input = Bytes[0_u8, 1_u8, 7_u8, 7_u8, 255_u8]
      SIMD.find_byte_range(input, 0_u8, 255_u8, backend: backend).should eq(0)
      SIMD.count_byte_range(input, 0_u8, 255_u8, backend: backend).should eq(input.size)
      SIMD.find_byte_range(input, 7_u8, 7_u8, backend: backend).should eq(2)
      SIMD.count_byte_range(input, 7_u8, 7_u8, backend: backend).should eq(2)
      SIMD.find_byte_range(Bytes.empty, 0_u8, 255_u8, backend: backend).should be_nil
      SIMD.count_byte_range(Bytes.empty, 0_u8, 255_u8, backend: backend).should eq(0)
    end
  end

  it "rejects invalid non-wrapping ranges before dispatch" do
    ([SIMD::Backend::Auto] + explicit_backends).each do |backend|
      expect_raises(ArgumentError, /invalid byte range/) do
        SIMD.find_byte_range(Bytes[1_u8, 2_u8], 9_u8, 8_u8, backend: backend)
      end
      expect_raises(ArgumentError, /invalid byte range/) do
        SIMD.count_byte_range(Bytes[1_u8, 2_u8], 9_u8, 8_u8, backend: backend)
      end
    end
  end
end
