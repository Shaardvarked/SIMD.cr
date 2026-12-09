require "./spec_helper"

# Every example runs each explicit backend the CPU accepts, AVX512 included:
# find_byte, count_byte and first_non_ascii have AVX-512 kernels.
describe "SIMD byte operations" do
  it "finds first byte accurately through every offset, length and backend" do
    sizes = (0..74).to_a + [95, 96, 97, 127, 128, 129, 255, 256, 257, 1023, 1024, 1025]
    ([SIMD::Backend::Auto] + explicit_backends).each do |backend|
      sizes.each do |size|
        # When no hit exists, the search must never observe bytes beyond its slice.
        storage = Bytes.new(size + 41, 0xEF_u8)
        input = storage[13, size]
        input.fill(0x31_u8)
        SIMD.find_byte(input, 0xEF_u8, backend: backend).should be_nil
        size.times do |position|
          input[position] = 0xEF_u8
          SIMD.find_byte(input, 0xEF_u8, backend: backend).should eq(position)
          input[position] = 0x31_u8
        end
        storage[0, 13].all? { |v| v == 0xEF_u8 }.should be_true
        storage[13 + size, 28].all? { |v| v == 0xEF_u8 }.should be_true
      end
    end
  end

  it "counts bytes and classifies ASCII correctly at vector boundaries" do
    sizes = [0, 1, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 1024, 4097, 65_537]
    ([SIMD::Backend::Auto] + explicit_backends).each do |backend|
      sizes.each do |size|
        input = Bytes.new(size, 0x80_u8)
        [0_u8, 0x80_u8, 0xff_u8].each do |needle|
          SIMD.count_byte(input, needle, backend: backend).should eq(SIMD::Scalar.count_byte(input, needle))
        end
        SIMD.first_non_ascii(input, backend: backend).should eq(size == 0 ? nil : 0)
        input.fill(0x7f_u8)
        SIMD.first_non_ascii(input, backend: backend).should be_nil
        size.times do |i|
          next unless i < 96 || i == size - 1
          input[i] = 0xFF_u8
          SIMD.first_non_ascii(input, backend: backend).should eq(i)
          input[i] = 0x7F_u8
        end
      end
    end
  end

  it "matches a seeded oracle for random and high-density inputs" do
    ([SIMD::Backend::Auto] + explicit_backends).each do |backend|
      96.times do |trial|
        size = (trial * 701 + 17) % 12_001
        bytes = Fixture.bytes(size, (trial.to_u32 &+ 37_u32) &* 13_u32)
        [0_u8, 1_u8, 127_u8, 128_u8, 255_u8, bytes.empty? ? 0_u8 : bytes[size // 2]].each do |byte|
          SIMD.find_byte(bytes, byte, backend: backend).should eq(SIMD::Scalar.find_byte(bytes, byte))
          SIMD.count_byte(bytes, byte, backend: backend).should eq(SIMD::Scalar.count_byte(bytes, byte))
        end
        SIMD.first_non_ascii(bytes, backend: backend).should eq(SIMD::Scalar.first_non_ascii(bytes))
      end
    end
  end

  it "xor-modifies exactly the slice, including in-place and odd alignments" do
    ([SIMD::Backend::Auto] + explicit_backends).each do |backend|
      [0, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 95, 127, 1024].each do |size|
        [0_u8, 0x55_u8, 0x80_u8, 0xff_u8].each do |mask|
          5.times do |offset|
            storage = Bytes.new(size + offset + 19, 0xCC_u8)
            slice = storage[offset, size]
            original = Fixture.bytes(size)
            slice.copy_from(original)
            expected = original.dup
            SIMD::Scalar.xor!(expected, mask)
            SIMD.xor!(slice, mask, backend: backend)
            slice.should eq(expected)
            storage[0, offset].all? { |v| v == 0xCC_u8 }.should be_true
            storage[offset + size, 19].all? { |v| v == 0xCC_u8 }.should be_true
          end
        end
      end
    end
  end
end
