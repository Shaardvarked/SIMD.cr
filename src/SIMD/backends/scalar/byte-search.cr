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

  # The bits that differ between two words `at` bytes into each input.
  private macro word_difference(a, b, at, type)
    (Unaligned.load(({{a}} + ({{at}})).as(Pointer({{type}})), {{type}}) ^ Unaligned.load(({{b}} + ({{at}})).as(Pointer({{type}})), {{type}}))
  end

  # `first_mismatch` for slices of one size under 16 bytes. Two words that can
  # overlap cover the input. Every supported CPU is little-endian, so the
  # lowest differing bit is in the first differing byte.
  @[AlwaysInline]
  def self.short_first_mismatch(left : Bytes, right : Bytes) : Int32?
    a, b, n = left.to_unsafe, right.to_unsafe, left.size
    if n >= 8
      bits = word_difference(a, b, 0, UInt64)
      return (bits.trailing_zeros_count >> 3).to_i32! unless bits == 0
      bits = word_difference(a, b, n &- 8, UInt64)
      return n &- 8 &+ (bits.trailing_zeros_count >> 3).to_i32! unless bits == 0
    elsif n >= 4
      # Bytes 4 to 7 of this word are the last four of the input.
      bits = word_difference(a, b, 0, UInt32).to_u64! | word_difference(a, b, n &- 4, UInt32).to_u64!.unsafe_shl(32)
      unless bits == 0
        index = (bits.trailing_zeros_count >> 3).to_i32!
        return index < 4 ? index : index &+ n &- 8
      end
    elsif n >= 2
      # Two halfwords, the second one byte further on for three bytes.
      bits = word_difference(a, b, 0, UInt16).to_u32! | word_difference(a, b, n &- 2, UInt16).to_u32!.unsafe_shl((n &- 2) &* 8)
      return (bits.trailing_zeros_count >> 3).to_i32! unless bits == 0
    elsif n > 0
      return 0 if a[0] != b[0]
    end
    nil
  end

  # As `short_first_mismatch`, without working out where the difference is.
  @[AlwaysInline]
  def self.short_equal_bytes?(left : Bytes, right : Bytes) : Bool
    a, b, n = left.to_unsafe, right.to_unsafe, left.size
    if n >= 8
      (word_difference(a, b, 0, UInt64) | word_difference(a, b, n &- 8, UInt64)) == 0
    elsif n >= 4
      (word_difference(a, b, 0, UInt32) | word_difference(a, b, n &- 4, UInt32)) == 0
    elsif n > 0
      {% if flag?(:aarch64) %}
        # The form below took 7.6 cycles and this one 6.3 on Apple's fast cores,
        # with lengths from 1 to 15 mixed.
        ((a[0] ^ b[0]) | (a[n >> 1] ^ b[n >> 1]) | (a[n &- 1] ^ b[n &- 1])) == 0
      {% else %}
        return a[0] == b[0] if n == 1
        (word_difference(a, b, 0, UInt16) | word_difference(a, b, n &- 2, UInt16)) == 0
      {% end %}
    else
      true
    end
  end

  def self.first_mismatch(left : Bytes, right : Bytes) : Int32?
    return short_first_mismatch(left, right) if left.size < 16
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
