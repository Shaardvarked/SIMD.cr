require "./spec-helper"

private def expected_byte_class?(value : UInt8, byte_class : SIMD::Byte::Class) : Bool
  case byte_class
  when .ascii_digit?
    value >= 0x30_u8 && value <= 0x39_u8
  when .ascii_hexadecimal_digit?
    (value >= 0x30_u8 && value <= 0x39_u8) ||
      (value >= 0x41_u8 && value <= 0x46_u8) ||
      (value >= 0x61_u8 && value <= 0x66_u8)
  when .ascii_whitespace?
    value == 0x20_u8 || (value >= 0x09_u8 && value <= 0x0d_u8)
  when .ascii_identifier_start?
    value == 0x5f_u8 ||
      (value >= 0x41_u8 && value <= 0x5a_u8) ||
      (value >= 0x61_u8 && value <= 0x7a_u8)
  when .ascii_identifier_continue?
    value == 0x5f_u8 ||
      (value >= 0x30_u8 && value <= 0x39_u8) ||
      (value >= 0x41_u8 && value <= 0x5a_u8) ||
      (value >= 0x61_u8 && value <= 0x7a_u8)
  else
    false
  end
end

private def expected_find_class(input : Bytes, byte_class : SIMD::Byte::Class) : Int32?
  input.each_with_index { |value, i| return i if expected_byte_class?(value, byte_class) }
  nil
end

private def expected_count_class(input : Bytes, byte_class : SIMD::Byte::Class) : Int32
  input.count { |value| expected_byte_class?(value, byte_class) }
end

BYTE_CLASSES = SIMD::Byte::Class.values

private def deterministic_class_bytes(length : Int32, seed : Int32) : Bytes
  Bytes.new(length) { |i| ((i * 73 + seed * 29 + (i >> 2) * 11) & 255).to_u8 }
end

describe "scanner byte classes" do
  it "defines exact ASCII membership for every byte value" do
    BYTE_CLASSES.each do |byte_class|
      256.times do |value|
        byte = value.to_u8
        SIMD::Scalar.byte_class?(byte, byte_class).should eq(expected_byte_class?(byte, byte_class))
      end
    end
  end

  it "keeps non-ASCII bytes outside every class" do
    BYTE_CLASSES.each do |byte_class|
      (0x80..0xff).each do |value|
        SIMD::Scalar.byte_class?(value.to_u8, byte_class).should be_false
      end
    end
  end

  it "matches scalar find/count across boundaries, offsets and backends" do
    lengths = [0, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 255, 4096]
    lengths.each do |length|
      4.times do |offset|
        storage = Bytes.new(length + offset + 32, 0xe7_u8)
        input = storage[offset, length]
        generated = deterministic_class_bytes(length, offset + length)
        input.copy_from(generated)
        before = storage.dup
        BYTE_CLASSES.each do |byte_class|
          expected_find = expected_find_class(input, byte_class)
          expected_count = expected_count_class(input, byte_class)
          ([SIMD::Backend::Auto] + explicit_backends).each do |backend|
            SIMD.find_byte_class(input, byte_class, backend: backend).should eq(expected_find)
            SIMD.count_byte_class(input, byte_class, backend: backend).should eq(expected_count)
          end
        end
        storage.should eq(before)
      end
    end
  end

  it "handles scanner-oriented boundary strings" do
    bytes = "\t A9_fF-\n\x7f".to_slice
    SIMD.find_byte_class(bytes, SIMD::Byte::Class::ASCIIWhitespace).should eq(0)
    SIMD.count_byte_class(bytes, SIMD::Byte::Class::ASCIIWhitespace).should eq(3)
    SIMD.find_byte_class(bytes, SIMD::Byte::Class::ASCIIDigit).should eq(3)
    SIMD.count_byte_class(bytes, SIMD::Byte::Class::ASCIIDigit).should eq(1)
    SIMD.find_byte_class(bytes, SIMD::Byte::Class::ASCIIHexadecimalDigit).should eq(2)
    SIMD.count_byte_class(bytes, SIMD::Byte::Class::ASCIIHexadecimalDigit).should eq(4)
    SIMD.find_byte_class(bytes, SIMD::Byte::Class::ASCIIIdentifierStart).should eq(2)
    SIMD.count_byte_class(bytes, SIMD::Byte::Class::ASCIIIdentifierStart).should eq(4)
    SIMD.find_byte_class(bytes, SIMD::Byte::Class::ASCIIIdentifierContinue).should eq(2)
    SIMD.count_byte_class(bytes, SIMD::Byte::Class::ASCIIIdentifierContinue).should eq(5)
  end

  # The NEON class-count kernel keeps per-lane byte counts for at most 255
  # steps of 64 bytes (16,320 bytes) before widening them; with every byte
  # in the class, each lane reaches 255.
  it "counts every byte of long all-matching inputs across the NEON widening step" do
    [16_319, 16_320, 16_335, 16_336, 16_384, 32_640, 32_719, 49_031].each do |size|
      letters = Bytes.new(size, 0x61_u8)
      mixed = Bytes.new(size) { |i| i % 3 == 0 ? 0x20_u8 : 0x5f_u8 }
      ([SIMD::Backend::Auto] + explicit_backends).each do |backend|
        SIMD::Byte::Class.each do |byte_class|
          SIMD.count_byte_class(letters, byte_class, backend: backend).should eq(expected_byte_class?(0x61_u8, byte_class) ? size : 0)
        end
        SIMD.count_byte_class(mixed, SIMD::Byte::Class::ASCIIWhitespace, backend: backend).should eq((size + 2) // 3)
        SIMD.count_byte_class(mixed, SIMD::Byte::Class::ASCIIIdentifierContinue, backend: backend).should eq(size - (size + 2) // 3)
      end
    end
  end
end
