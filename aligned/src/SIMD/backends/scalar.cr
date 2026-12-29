# Trusted, architecture-independent behavioral oracle. Preserve this path.

# :nodoc:
module SIMD::Scalar
  def self.find_byte(input : Bytes, needle : UInt8) : Int32?
    input.each_with_index { |byte, i| return i if byte == needle }
    nil
  end

  def self.count_byte(input : Bytes, needle : UInt8) : Int32
    count = 0
    input.each { |byte| count += 1 if byte == needle }
    count
  end

  def self.first_non_ascii(input : Bytes) : Int32?
    input.each_with_index { |byte, i| return i if byte >= 128_u8 }
    nil
  end

  def self.xor!(input : Bytes, mask : UInt8) : Nil
    input.size.times { |i| input[i] ^= mask }
  end

  def self.add(dst : Slice(Float32), a : Slice(Float32), b : Slice(Float32)) : Nil
    SIMD::Unaligned.transform(dst, a, b) do |x, y|
      x + y
    end
  end

  def self.mul(dst : Slice(Float32), a : Slice(Float32), b : Slice(Float32)) : Nil
    SIMD::Unaligned.transform(dst, a, b) { |x, y| x * y }
  end
end

macro finished
  # :nodoc:
  module ::SIMD::Scalar
  end
end
