require "./spec_helper"

describe "P03-C2 signed right shifts and right rotations" do
  it "matches scalar across vector boundaries, offsets, sign extremes and all count classes" do
    values = [Int32::MIN, Int32::MAX, -1_i32, 0_i32, 1_i32, -123456789_i32, 123456789_i32]
    counts = [0_u32, 1_u32, 7_u32, 15_u32, 16_u32, 30_u32, 31_u32, 32_u32, 33_u32, 63_u32, UInt32::MAX]
    [0, 1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 257].each do |length|
      (0..3).each do |offset|
        signed = Slice(Int32).new(length + offset + 8) { |i| values[(i &* 11 + offset) % values.size] }
        source = signed[offset, length]
        unsigned = Slice(UInt32).new(length + offset + 8) { |i| ((i.to_u32 &* 0x9e3779b9_u32) ^ 0x80000001_u32) }
        bits = unsigned[offset, length]
        counts.each do |count|
          expected_signed = Slice(Int32).new(length)
          SIMD::Scalar.shift_right_arithmetic(expected_signed, source, count)
          expected_bits = Slice(UInt32).new(length)
          SIMD::Scalar.rotate_right(expected_bits, bits, count)
          (SIMD.supported_backends + [SIMD::Backend::Auto]).each do |backend|
            actual_signed = Slice(Int32).new(length, 0x1357_i32)
            SIMD.shift_right_arithmetic(actual_signed, source, count, backend: backend)
            actual_signed.should eq(expected_signed), "arithmetic length=#{length} count=#{count} backend=#{backend}"
            actual_bits = Slice(UInt32).new(length, 0xfedcba98_u32)
            SIMD.rotate_right(actual_bits, bits, count, backend: backend)
            actual_bits.should eq(expected_bits), "rotate_right length=#{length} count=#{count} backend=#{backend}"
          end
        end
      end
    end
  end

  it "preserves aliases and destination canaries" do
    [0_u32, 1_u32, 31_u32, 32_u32, 33_u32, UInt32::MAX].each do |count|
      [0, 3, 4, 5, 7, 8, 9, 16, 17, 65].each do |length|
        (SIMD.supported_backends + [SIMD::Backend::Auto]).each do |backend|
          signed = Slice(Int32).new(length + 9) { |i| i.odd? ? Int32::MIN : Int32::MAX }
          expected_signed = Slice(Int32).new(length)
          SIMD::Scalar.shift_right_arithmetic(expected_signed, signed[3, length], count)
          original = signed.dup
          SIMD.shift_right_arithmetic(signed[3, length], signed[3, length], count, backend: backend)
          signed[3, length].should eq(expected_signed)
          signed[0, 3].should eq(original[0, 3])
          signed[3 + length, 6].should eq(original[3 + length, 6])

          bits = Slice(UInt32).new(length + 9) { |i| i.to_u32 &* 0x80000001_u32 }
          expected_bits = Slice(UInt32).new(length)
          SIMD::Scalar.rotate_right(expected_bits, bits[3, length], count)
          before = bits.dup
          SIMD.rotate_right(bits[3, length], bits[3, length], count, backend: backend)
          bits[3, length].should eq(expected_bits)
          bits[0, 3].should eq(before[0, 3])
          bits[3 + length, 6].should eq(before[3 + length, 6])
        end
      end
    end
  end

  it "rejects partial overlap and size mismatch before mutation" do
    signed = Slice(Int32).new(40) { |i| i.to_i32 - 20 }
    bits = Slice(UInt32).new(40) { |i| i.to_u32 }
    before_signed, before_bits = signed.dup, bits.dup
    expect_raises(ArgumentError, /partial overlap/) { SIMD.shift_right_arithmetic(signed[1, 16], signed[0, 16], 7_u32) }
    expect_raises(ArgumentError, /length mismatch/) { SIMD.shift_right_arithmetic(signed[1, 15], signed[0, 16], 7_u32) }
    expect_raises(ArgumentError, /partial overlap/) { SIMD.rotate_right(bits[1, 16], bits[0, 16], 7_u32) }
    expect_raises(ArgumentError, /length mismatch/) { SIMD.rotate_right(bits[1, 15], bits[0, 16], 7_u32) }
    signed.should eq(before_signed)
    bits.should eq(before_bits)
  end
end

describe "P03-C2 signed Int16 widened sum" do
  it "matches independent Int64 arithmetic at tails, offsets and large extremes" do
    lengths = [0, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 255, 256, 257, 4097, 131_073]
    lengths.each do |length|
      (0..3).each do |offset|
        [Int16::MIN, Int16::MAX, 0_i16].each do |fill|
          storage = Slice(Int16).new(length + offset + 6, 12345_i16)
          values = storage[offset, length]
          values.fill(fill)
          expected = fill.to_i64 * length
          (SIMD.supported_backends + [SIMD::Backend::Auto]).each do |backend|
            SIMD.sum_widened(values, backend: backend).should eq(expected), "len=#{length}, fill=#{fill}, backend=#{backend}"
          end
          storage[0, offset].all?(&.==(12345_i16)).should be_true
          storage[offset + length, 6].all?(&.==(12345_i16)).should be_true
        end
      end
      mixed = Slice(Int16).new(length) { |i| ((i &* 983 + 711) & 65535).to_u16.unsafe_as(Int16) }
      expected = mixed.reduce(0_i64) { |sum, value| sum + value.to_i64 }
      (SIMD.supported_backends + [SIMD::Backend::Auto]).each do |backend|
        SIMD.sum_widened(mixed, backend: backend).should eq(expected)
      end
    end
  end
end

{% if flag?(:x86_64) %}
  describe "P03-C2 direct AVX2 tails" do
    it "matches the scalar oracle for every 4..135 element length, unaligned slice and shift class" do
      if SIMD::CPU.supported?(SIMD::Backend::AVX2)
        counts = [0_u32, 1_u32, 13_u32, 31_u32, 32_u32, 33_u32, UInt32::MAX]
        (4..135).each do |length|
          (0..3).each do |offset|
            signed = Slice(Int32).new(length + offset + 4) { |i| ((i.to_u32 &* 0x9e3779b9_u32) ^ 0x80000001_u32).unsafe_as(Int32) }
            bits = Slice(UInt32).new(length + offset + 4) { |i| (i.to_u32 &* 0x81020304_u32) ^ 0xdeadbeef_u32 }
            input_signed = signed[offset, length]
            input_bits = bits[offset, length]
            counts.each do |count|
              expected_signed = Slice(Int32).new(length)
              expected_bits = Slice(UInt32).new(length)
              SIMD::Scalar.shift_right_arithmetic(expected_signed, input_signed, count)
              SIMD::Scalar.rotate_right(expected_bits, input_bits, count)

              dst_signed = Slice(Int32).new(length + 4, 0x1357_i32)
              dst_bits = Slice(UInt32).new(length + 4, 0xfedcba98_u32)
              SIMD::X86::AVX2.shift_right_arithmetic(dst_signed[2, length], input_signed, count)
              SIMD::X86::AVX2.rotate_right(dst_bits[2, length], input_bits, count)
              dst_signed[2, length].should eq(expected_signed)
              dst_bits[2, length].should eq(expected_bits)
              dst_signed[0, 2].should eq(Slice(Int32).new(2, 0x1357_i32))
              dst_signed[length + 2, 2].should eq(Slice(Int32).new(2, 0x1357_i32))
              dst_bits[0, 2].should eq(Slice(UInt32).new(2, 0xfedcba98_u32))
              dst_bits[length + 2, 2].should eq(Slice(UInt32).new(2, 0xfedcba98_u32))

              aliased_signed = input_signed.dup
              aliased_bits = input_bits.dup
              SIMD::X86::AVX2.shift_right_arithmetic(aliased_signed, aliased_signed, count)
              SIMD::X86::AVX2.rotate_right(aliased_bits, aliased_bits, count)
              aliased_signed.should eq(expected_signed)
              aliased_bits.should eq(expected_bits)
            end
          end
        end
      end
    end
  end
{% end %}
