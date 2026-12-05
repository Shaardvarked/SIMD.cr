require "./spec_helper"

# Run native AVX2 explicitly so an Auto backend does not quietly route to a
# scalar/SSE implementation on small buffers. The scalar path remains the
# semantic oracle; FFI differential evidence lives in tools/simde_compare.
describe "x86 AVX2 byte scan kernels" do
  {% if flag?(:x86_64) %}
    if SIMD::CPU.supported?(SIMD::Backend::AVX2)
      it "preserves first-match and first-mismatch semantics across unaligned blocks" do
        sizes = [0, 1, 15, 16, 31, 32, 33, 63, 64, 65, 95, 96, 97, 127, 128, 129, 255, 256, 257, 1023, 1024, 1025, 4097, 65_537]
        sizes.each do |size|
          8.times do |offset|
            raw = Bytes.new(size + offset + 64, 0xf8_u8)
            input = raw[offset, size]
            input.fill(0x11_u8)
            # No match: the padding intentionally contains the needle.
            SIMD::X86::AVX2.find_byte(input, 0xf8_u8).should be_nil
            SIMD::X86::AVX2.find_any2(input, 0xf8_u8, 0xfd_u8).should be_nil
            SIMD::X86::AVX2.find_any3(input, 0xf8_u8, 0xfd_u8, 0xee_u8).should be_nil
            probe = input.dup
            SIMD::X86::AVX2.first_mismatch(input, probe).should be_nil
            [0, 1, 15, 16, 31, 32, 33, 63, 64, size - 1].each do |i|
              next if i < 0 || i >= size
              input[i] = 0xfd_u8
              SIMD::X86::AVX2.find_byte(input, 0xfd_u8).should eq(i)
              SIMD::X86::AVX2.find_any2(input, 0xfd_u8, 0xee_u8).should eq(i)
              SIMD::X86::AVX2.find_any3(input, 0xf8_u8, 0xfd_u8, 0xee_u8).should eq(i)
              SIMD::X86::AVX2.first_mismatch(input, probe).should eq(i)
              input[i] = 0x11_u8
            end
            raw[0, offset].all? { |v| v == 0xf8_u8 }.should be_true
            raw[offset + size, 64].all? { |v| v == 0xf8_u8 }.should be_true
          end
        end
      end

      it "counts dense and sparse data without narrow-lane overflow" do
        sizes = [0, 1, 16, 31, 32, 33, 63, 64, 65, 127, 255, 256, 257, 4097, 65_537, 1_048_577]
        sizes.each do |size|
          8.times do |offset|
            storage = Bytes.new(size + offset + 32, 0xa3_u8)
            input = storage[offset, size]
            input.fill(0x7b_u8)
            SIMD::X86::AVX2.count_byte(input, 0x7b_u8).should eq(size)
            SIMD::X86::AVX2.count_byte(input, 0x33_u8).should eq(0)
            input.size.times { |i| input[i] = (i % 5 == 0 ? 0x33_u8 : 0x7b_u8) }
            SIMD::X86::AVX2.count_byte(input, 0x33_u8).should eq(SIMD::Scalar.count_byte(input, 0x33_u8))
            SIMD::X86::AVX2.count_byte(input, 0x7b_u8).should eq(SIMD::Scalar.count_byte(input, 0x7b_u8))
            storage[0, offset].all? { |v| v == 0xa3_u8 }.should be_true
            storage[offset + size, 32].all? { |v| v == 0xa3_u8 }.should be_true
          end
        end
      end
    end
  {% end %}
end
