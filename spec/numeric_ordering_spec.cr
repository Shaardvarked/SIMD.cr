require "./spec_helper"

# The SSE2 implementation is deliberately synthesized from SSE2 instructions.
# Exercise sign boundaries, all-one mask encoding and exact alias semantics.
macro ordering_suite(type)
  describe "{{type}} ordering and equality" do
    it "matches scalar across vector and tail boundaries" do
      values = [{{type}}::MIN, {{type}}::MIN &+ 1, {{type}}::MIN &+ 127,
                {{type}}::MAX &- 127, {{type}}::MAX &- 1, {{type}}::MAX]
      (0..70).to_a.concat([95, 96, 97, 127, 128, 129, 255, 256, 257, 4096, 4097]).each do |length|
        a = Slice({{type}}).new(length) { |i| values[(i * 3 + length) % values.size] }
        b = Slice({{type}}).new(length) { |i| values[(i * 5 + 2) % values.size] }
        ([SIMD::Backend::Auto] + explicit_backends).each do |backend|
          {% for operation in [:min, :max, :equal_mask, :greater_mask] %}
            expected = Slice({{type}}).new(length)
            actual = Slice({{type}}).new(length)
            SIMD::Scalar.{{operation.id}}(expected, a, b)
            SIMD.{{operation.id}}(actual, a, b, backend: backend)
            actual.should eq(expected), "{{type}} {{operation.id}} length=#{length} backend=#{backend}"
          {% end %}
        end
      end
    end

    it "preserves exact in-place aliases and rejects partial overlaps atomically" do
      ([SIMD::Backend::Auto] + explicit_backends).each do |backend|
        [0, 1, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 129, 257].each do |length|
          a = Slice({{type}}).new(length) { |i| i.odd? ? {{type}}::MIN : {{type}}::MAX }
          b = Slice({{type}}).new(length) { |i| i.even? ? {{type}}::MIN : {{type}}::MAX }
          {% for operation in [:min, :max, :equal_mask, :greater_mask] %}
            expected = Slice({{type}}).new(length)
            SIMD::Scalar.{{operation.id}}(expected, a, b)
            left, right = a.dup, b.dup
            SIMD.{{operation.id}}(left, left, b, backend: backend)
            SIMD.{{operation.id}}(right, a, right, backend: backend)
            left.should eq(expected)
            right.should eq(expected)
          {% end %}
        end
        mem = Slice({{type}}).new(80, {{type}}::MAX)
        preserved = mem.dup
        b = Slice({{type}}).new(32, {{type}}::MIN)
        {% for operation in [:min, :max, :equal_mask, :greater_mask] %}
          expect_raises(ArgumentError, /partial overlap/) do
            SIMD.{{operation.id}}(mem[1, 32], mem[0, 32], b, backend: backend)
          end
          expect_raises(ArgumentError, /length mismatch/) do
            SIMD.{{operation.id}}(mem[1, 32], mem[0, 31], b, backend: backend)
          end
          mem.should eq(preserved)
        {% end %}
      end
    end

    it "does not overwrite canaries on unaligned independent slices" do
      ([SIMD::Backend::Auto] + explicit_backends).each do |backend|
        [0, 1, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 129, 257].each do |length|
          (1..5).each do |offset|
            aa = Slice({{type}}).new(length + 20, {{type}}::MAX)
            bb = Slice({{type}}).new(length + 20, {{type}}::MAX)
            dd = Slice({{type}}).new(length + 20, {{type}}::MAX)
            a, b, dst = aa[offset, length], bb[offset + 1, length], dd[offset + 2, length]
            length.times do |i|
              a[i] = i.odd? ? {{type}}::MIN : {{type}}::MAX
              b[i] = (i % 3 == 0) ? {{type}}::MAX : {{type}}::MIN
            end
            {% for operation in [:min, :max, :equal_mask, :greater_mask] %}
              expected = Slice({{type}}).new(length)
              SIMD::Scalar.{{operation.id}}(expected, a, b)
              SIMD.{{operation.id}}(dst, a, b, backend: backend)
              dst.should eq(expected)
            {% end %}
            dd[0, offset + 2].all?(&.==({{type}}::MAX)).should be_true
            dd[offset + 2 + length, dd.size - offset - 2 - length].all?(&.==({{type}}::MAX)).should be_true
          end
        end
      end
    end
  end
end

ordering_suite Int8
ordering_suite UInt16

it "uses all bits one for true and zero for false" do
  a8 = Slice[-128_i8, -1_i8, 0_i8, 127_i8]
  b8 = Slice[-128_i8, 127_i8, -1_i8, -128_i8]
  out8 = Slice(Int8).new(4)
  SIMD.equal_mask(out8, a8, b8)
  out8.should eq(Slice[-1_i8, 0_i8, 0_i8, 0_i8])
  SIMD.greater_mask(out8, a8, b8)
  out8.should eq(Slice[0_i8, 0_i8, -1_i8, -1_i8])

  a16 = Slice[0_u16, 32768_u16, 65535_u16, 1_u16]
  b16 = Slice[0_u16, 32767_u16, 65534_u16, 65535_u16]
  out16 = Slice(UInt16).new(4)
  SIMD.equal_mask(out16, a16, b16)
  out16.should eq(Slice[65535_u16, 0_u16, 0_u16, 0_u16])
  SIMD.greater_mask(out16, a16, b16)
  out16.should eq(Slice[0_u16, 65535_u16, 65535_u16, 0_u16])
end

it "exhaustively checks every pair of signed byte operands" do
  n = 65_536
  a = Slice(Int8).new(n) { |i| (i >> 8).to_u8.unsafe_as(Int8) }
  b = Slice(Int8).new(n) { |i| (i & 255).to_u8.unsafe_as(Int8) }
  ([SIMD::Backend::Auto] + explicit_backends).each do |backend|
    {% for operation in [:min, :max, :equal_mask, :greater_mask] %}
      expected = Slice(Int8).new(n)
      actual = Slice(Int8).new(n)
      SIMD::Scalar.{{operation.id}}(expected, a, b)
      SIMD.{{operation.id}}(actual, a, b, backend: backend)
      actual.should eq(expected), "Int8 exhaustive {{operation.id}} backend=#{backend}"
    {% end %}
  end
end

it "checks the UInt16 ordering boundary over every 16-bit input value" do
  n = 65_536
  a = Slice(UInt16).new(n) { |i| i.to_u16 }
  b = Slice(UInt16).new(n, 32_768_u16)
  ([SIMD::Backend::Auto] + explicit_backends).each do |backend|
    {% for operation in [:min, :max, :equal_mask, :greater_mask] %}
      expected = Slice(UInt16).new(n)
      actual = Slice(UInt16).new(n)
      SIMD::Scalar.{{operation.id}}(expected, a, b)
      SIMD.{{operation.id}}(actual, a, b, backend: backend)
      actual.should eq(expected), "UInt16 full range {{operation.id}} backend=#{backend}"
      SIMD::Scalar.{{operation.id}}(expected, b, a)
      SIMD.{{operation.id}}(actual, b, a, backend: backend)
      actual.should eq(expected), "UInt16 reversed full range {{operation.id}} backend=#{backend}"
    {% end %}
  end
end
