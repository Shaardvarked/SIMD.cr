# Independent reference behavior. Integer add/sub/mul wrap modulo 2^bits.
# Saturating arithmetic clamps mathematically before conversion.
module SIMD::Scalar
  macro integer_reference(type)
    def self.add(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}})) : Nil
      SIMD::Unaligned.transform(dst, a, b) { |x, y| x &+ y }
    end

    def self.sub(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}})) : Nil
      SIMD::Unaligned.transform(dst, a, b) { |x, y| x &- y }
    end
  end

  macro bitwise_reference(type)
    def self.bit_and(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}})) : Nil
      SIMD::Unaligned.transform(dst, a, b) { |x, y| x & y }
    end

    def self.bit_or(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}})) : Nil
      SIMD::Unaligned.transform(dst, a, b) { |x, y| x | y }
    end

    def self.bit_xor(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}})) : Nil
      SIMD::Unaligned.transform(dst, a, b) { |x, y| x ^ y }
    end
  end

  integer_reference Int8
  integer_reference UInt8
  integer_reference Int16
  integer_reference UInt16
  integer_reference Int32
  integer_reference UInt32
  integer_reference Int64
  integer_reference UInt64

  bitwise_reference Int8
  bitwise_reference UInt8
  bitwise_reference Int16
  bitwise_reference UInt16
  bitwise_reference Int32
  bitwise_reference UInt32
  bitwise_reference Int64
  bitwise_reference UInt64

  # Canonical masks use the complete lane width, matching PCMPEQ/PCMPGT.
  {% for type in [Int8, UInt8, Int16, UInt16, Int32, UInt32] %}
    def self.min(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}})) : Nil
      SIMD::Unaligned.transform(dst, a, b) { |x, y| x < y ? x : y }
    end

    def self.max(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}})) : Nil
      SIMD::Unaligned.transform(dst, a, b) { |x, y| x > y ? x : y }
    end

    def self.equal_mask(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}})) : Nil
      # Deliberate signed/unsigned lane bit pattern, not boolean 1.
      on = {{type}}.new!(-1)
      off = {{type}}.zero
      SIMD::Unaligned.transform(dst, a, b) { |x, y| x == y ? on : off }
    end
  {% end %}

  def self.abs_wrapping(dst : Slice(Int16), src : Slice(Int16)) : Nil
    SIMD::Unaligned.transform(dst, src) do |x|
      value = x
      value < 0 ? (0_i16 &- value) : value
    end
  end

  {% for type in [Int8, Int16, UInt16] %}
    def self.greater_mask(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}})) : Nil
      on = {% if type == UInt16 %} 65535_u16 {% elsif type == Int8 %} -1_i8 {% else %} -1_i16 {% end %}
      off = {% if type == UInt16 %} 0_u16 {% elsif type == Int8 %} 0_i8 {% else %} 0_i16 {% end %}
      SIMD::Unaligned.transform(dst, a, b) { |x, y| x > y ? on : off }
    end
  {% end %}

  macro saturating_reference(type, cast)
    def self.add_saturating(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}})) : Nil
      SIMD::Unaligned.transform(dst, a, b) do |x, y|
        sum = x.to_i32 + y.to_i32
        sum.clamp({{type}}::MIN.to_i32, {{type}}::MAX.to_i32).{{cast.id}}
      end
    end

    def self.sub_saturating(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}})) : Nil
      SIMD::Unaligned.transform(dst, a, b) do |x, y|
        difference = x.to_i32 - y.to_i32
        difference.clamp({{type}}::MIN.to_i32, {{type}}::MAX.to_i32).{{cast.id}}
      end
    end
  end

  saturating_reference Int8, to_i8
  saturating_reference UInt8, to_u8
  saturating_reference Int16, to_i16
  saturating_reference UInt16, to_u16

  def self.mul(dst : Slice(Int16), a : Slice(Int16), b : Slice(Int16)) : Nil
    SIMD::Unaligned.transform(dst, a, b) { |x, y| x &* y }
  end

  def self.mul(dst : Slice(UInt16), a : Slice(UInt16), b : Slice(UInt16)) : Nil
    SIMD::Unaligned.transform(dst, a, b) { |x, y| x &* y }
  end

  def self.sub(dst : Slice(Float32), a : Slice(Float32), b : Slice(Float32)) : Nil
    SIMD::Unaligned.transform(dst, a, b) { |x, y| x - y }
  end

  def self.div(dst : Slice(Float32), a : Slice(Float32), b : Slice(Float32)) : Nil
    SIMD::Unaligned.transform(dst, a, b) { |x, y| x / y }
  end

  {% for type in [Float64] %}
    def self.add(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}})) : Nil
      SIMD::Unaligned.transform(dst, a, b) { |x, y| x + y }
    end
    def self.sub(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}})) : Nil
      SIMD::Unaligned.transform(dst, a, b) { |x, y| x - y }
    end
    def self.mul(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}})) : Nil
      SIMD::Unaligned.transform(dst, a, b) { |x, y| x * y }
    end
    def self.div(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}})) : Nil
      SIMD::Unaligned.transform(dst, a, b) { |x, y| x / y }
    end
  {% end %}
end
