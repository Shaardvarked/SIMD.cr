require "./spec_helper"

describe "SIMD multi-needle byte operations" do
  it "matches scalar for two and three needles across every prefix, tail and offset" do
    sizes = (0..80).to_a + [95, 96, 97, 127, 128, 129, 255, 256, 257, 1023, 1024, 1025]
    needles = [{0_u8, 0xff_u8, 127_u8}, {0x41_u8, 0x42_u8, 0x43_u8},
               {0x80_u8, 0x80_u8, 0x80_u8}, {0x01_u8, 0xfe_u8, 0x01_u8}]
    ([SIMD::Backend::Auto] + explicit_backends).each do |backend|
      sizes.each do |size|
        5.times do |offset|
          storage = Bytes.new(size + offset + 64, 0xa5_u8)
          input = storage[offset, size]
          input.copy_from(Fixture.bytes(size, (size * 137 + offset).to_u32))
          needles.each do |a, b, c|
            SIMD.find_any2(input, a, b, backend: backend).should eq(SIMD::Scalar.find_any2(input, a, b))
            SIMD.find_any3(input, a, b, c, backend: backend).should eq(SIMD::Scalar.find_any3(input, a, b, c))
          end
          storage[0, offset].all? { |byte| byte == 0xa5_u8 }.should be_true
          storage[offset + size, 64].all? { |byte| byte == 0xa5_u8 }.should be_true
        end
      end
    end
  end

  it "returns the first occurrence when matches straddle SIMD boundaries" do
    ([SIMD::Backend::Auto] + explicit_backends).each do |backend|
      [16, 17, 31, 32, 33, 47, 48, 49, 63, 64, 65, 127, 128].each do |size|
        input = Bytes.new(size, 0x31_u8)
        [0, size // 2, size - 1].each do |i|
          input[i] = 0xaa_u8
          SIMD.find_any2(input, 0xaa_u8, 0xbb_u8, backend: backend).should eq(i)
          SIMD.find_any3(input, 0xbb_u8, 0xcc_u8, 0xaa_u8, backend: backend).should eq(i)
          input[i] = 0x31_u8
        end
      end
    end
  end

  it "finds the earliest byte mismatch including overlapping and identical slices" do
    sizes = (0..73).to_a + [95, 96, 97, 127, 128, 129, 1024, 4097]
    ([SIMD::Backend::Auto] + explicit_backends).each do |backend|
      sizes.each do |size|
        first = Fixture.bytes(size, 0x16273748_u32)
        second = first.dup
        SIMD.first_mismatch(first, second, backend: backend).should be_nil
        SIMD.equal_bytes?(first, second, backend: backend).should be_true
        SIMD.first_mismatch(first, first, backend: backend).should be_nil
        [0, 1, 15, 16, 17, 31, 32, 33, 63, size - 1].each do |i|
          next if i < 0 || i >= size
          second[i] ^= 0xff_u8
          SIMD.first_mismatch(first, second, backend: backend).should eq(i)
          SIMD.equal_bytes?(first, second, backend: backend).should be_false
          second[i] ^= 0xff_u8
        end
      end
    end
  end

  it "rejects unequal comparison lengths without reading past either buffer" do
    ([SIMD::Backend::Auto] + explicit_backends).each do |backend|
      expect_raises(ArgumentError, /length mismatch/) do
        SIMD.first_mismatch(Bytes[3_u8, 4_u8], Bytes[3_u8], backend: backend)
      end
      SIMD.equal_bytes?(Bytes[3_u8, 4_u8], Bytes[3_u8], backend: backend).should be_false
    end
  end
end
