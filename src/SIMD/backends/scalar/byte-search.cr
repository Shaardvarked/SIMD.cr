module SIMD::Scalar
  def self.find_any2(input : Bytes, first : UInt8, second : UInt8) : Int32?
    input.each_with_index do |value, i|
      return i if value == first || value == second
    end
    nil
  end

  def self.find_any3(input : Bytes, first : UInt8, second : UInt8, third : UInt8) : Int32?
    input.each_with_index do |value, i|
      return i if value == first || value == second || value == third
    end
    nil
  end

  def self.find_any4(input : Bytes, n0 : UInt8, n1 : UInt8, n2 : UInt8, n3 : UInt8) : Int32?
    input.each_with_index do |value, i|
      return i if value == n0 || value == n1 || value == n2 || value == n3
    end
    nil
  end

  def self.find_any_of_bitmap(haystack : Bytes, bitmap : Pointer(UInt64), start : Int32 = 0) : Int32?
    i = start
    while i < haystack.size
      b = haystack.unsafe_fetch(i)
      return i if (bitmap[(b >> 6).to_i32] & (1_u64 << (b & 63))) != 0_u64
      i += 1
    end
    nil
  end

  def self.find_any_of(haystack : Bytes, needles : Bytes) : Int32?
    return nil if haystack.empty? || needles.empty?
    bitmap = StaticArray(UInt64, 4).new(0_u64)
    needles.each { |b| bitmap[(b >> 6).to_i32] |= (1_u64 << (b & 63)) }
    find_any_of_bitmap(haystack, bitmap.to_unsafe)
  end

  def self.first_mismatch(left : Bytes, right : Bytes) : Int32?
    left.size.times do |i|
      return i if left[i] != right[i]
    end
    nil
  end

  def self.last_mismatch(left : Bytes, right : Bytes) : Int32?
    (left.size - 1).downto(0) do |i|
      return i if left[i] != right[i]
    end
    nil
  end

  def self.find_byte_range(input : Bytes, low : UInt8, high : UInt8) : Int32?
    input.each_with_index do |value, i|
      return i if value >= low && value <= high
    end
    nil
  end

  def self.count_byte_range(input : Bytes, low : UInt8, high : UInt8) : Int32
    count = 0
    input.each do |value|
      count += 1 if value >= low && value <= high
    end
    count
  end
end

module SIMD::Scalar
  private def self.ascii_alpha?(value : UInt8) : Bool
    folded = value | 0x20_u8
    folded >= 0x61_u8 && folded <= 0x7a_u8
  end

  def self.validate_byte_class!(byte_class : SIMD::Byte::Class) : Nil
    case byte_class
    when .ascii_digit?, .ascii_hexadecimal_digit?, .ascii_whitespace?, .ascii_identifier_start?, .ascii_identifier_continue?
      nil
    else
      raise ArgumentError.new("unsupported byte class")
    end
  end

  def self.byte_class?(value : UInt8, byte_class : SIMD::Byte::Class) : Bool
    case byte_class
    when .ascii_digit?
      value >= 0x30_u8 && value <= 0x39_u8
    when .ascii_hexadecimal_digit?
      folded = value | 0x20_u8
      (value >= 0x30_u8 && value <= 0x39_u8) || (folded >= 0x61_u8 && folded <= 0x66_u8)
    when .ascii_whitespace?
      value == 0x20_u8 || (value >= 0x09_u8 && value <= 0x0d_u8)
    when .ascii_identifier_start?
      value == 0x5f_u8 || ascii_alpha?(value)
    when .ascii_identifier_continue?
      value == 0x5f_u8 || ascii_alpha?(value) || (value >= 0x30_u8 && value <= 0x39_u8)
    else
      raise ArgumentError.new("unsupported byte class")
    end
  end

  def self.find_byte_class(input : Bytes, byte_class : SIMD::Byte::Class) : Int32?
    validate_byte_class!(byte_class)
    input.each_with_index do |value, i|
      return i if byte_class?(value, byte_class)
    end
    nil
  end

  def self.count_byte_class(input : Bytes, byte_class : SIMD::Byte::Class) : Int32
    validate_byte_class!(byte_class)
    count = 0
    input.each { |value| count += 1 if byte_class?(value, byte_class) }
    count
  end
end
