require "./spec_helper"

# Canonical lane masks use every bit set for true, zero for false.
# These signed/unsigned types have native SSE2 min/max instructions.
macro predicate_suite(type)
  describe "SIMD P03 integer predicates {{type}}" do
    it "matches the scalar reference at short, vector, and long boundaries" do
      values = [{{type}}::MIN, {{type}}::MAX, ({{type}}::MIN ^ {{type}}::MIN),
                {{type}}::MIN &+ 1, {{type}}::MAX &- 1,
                {{type}}::MIN &+ 17, {{type}}::MAX &- 19]
      sizes = (0..70).to_a + [95, 96, 97, 127, 128, 129, 255, 256, 257, 1024, 2049]
      ([SIMD::Backend::Auto] + explicit_backends).each do |backend|
        sizes.each do |size|
          a = Slice({{type}}).new(size) { |i| values[(i * 7 + size) % values.size] }
          b = Slice({{type}}).new(size) { |i| values[(i * 11 + 3) % values.size] }
          {% for operation in [:min, :max, :equal_mask] %}
            expected = Slice({{type}}).new(size)
            actual = Slice({{type}}).new(size)
            SIMD::Scalar.{{operation.id}}(expected, a, b)
            SIMD.{{operation.id}}(actual, a, b, backend: backend)
            actual.should eq(expected), "{{operation.id}} {{type}} size=#{size} backend=#{backend}"
          {% end %}
          {% if type == Int16 %}
            expected = Slice(Int16).new(size)
            actual = Slice(Int16).new(size)
            SIMD::Scalar.greater_mask(expected, a, b)
            SIMD.greater_mask(actual, a, b, backend: backend)
            actual.should eq(expected), "greater_mask Int16 size=#{size} backend=#{backend}"
          {% end %}
        end
      end
    end

    it "supports exact aliases and rejects partial overlaps before any write" do
      ([SIMD::Backend::Auto] + explicit_backends).each do |backend|
        [0, 1, 7, 15, 16, 17, 31, 32, 33, 65, 129].each do |size|
          a = Slice({{type}}).new(size) { |i| i.even? ? {{type}}::MAX : {{type}}::MIN }
          b = Slice({{type}}).new(size) { |i| i.odd? ? {{type}}::MAX : {{type}}::MIN }
          {% for operation in [:min, :max, :equal_mask] %}
            expected = Slice({{type}}).new(size)
            SIMD::Scalar.{{operation.id}}(expected, a, b)
            first = a.dup
            second = b.dup
            SIMD.{{operation.id}}(first, first, b, backend: backend)
            SIMD.{{operation.id}}(second, a, second, backend: backend)
            first.should eq(expected)
            second.should eq(expected)
          {% end %}
        end

        storage = Slice({{type}}).new(80, {{type}}::MAX)
        before = storage.dup
        rhs = Slice({{type}}).new(32, {{type}}::MIN)
        {% for operation in [:min, :max, :equal_mask] %}
          expect_raises(ArgumentError, /partial overlap/) do
            SIMD.{{operation.id}}(storage[1, 32], storage[0, 32], rhs, backend: backend)
          end
          expect_raises(ArgumentError, /length mismatch/) do
            SIMD.{{operation.id}}(storage[1, 32], storage[0, 31], rhs, backend: backend)
          end
        {% end %}
        storage.should eq(before)
      end
    end

    it "does not read or write past offset slices" do
      ([SIMD::Backend::Auto] + explicit_backends).each do |backend|
        [0, 1, 7, 8, 15, 16, 17, 31, 32, 33, 63, 65, 127, 129, 257].each do |size|
          (1..5).each do |offset|
            aa = Slice({{type}}).new(size + 20, {{type}}::MAX)
            bb = Slice({{type}}).new(size + 20, {{type}}::MAX)
            dd = Slice({{type}}).new(size + 20, {{type}}::MAX)
            a, b, d = aa[offset, size], bb[offset + 1, size], dd[offset + 2, size]
            size.times do |i|
              a[i] = (i & 1) == 0 ? {{type}}::MIN : {{type}}::MAX
              b[i] = (i & 3) == 0 ? {{type}}::MIN : {{type}}::MAX
            end
            {% for operation in [:min, :max, :equal_mask] %}
              expected = Slice({{type}}).new(size)
              SIMD::Scalar.{{operation.id}}(expected, a, b)
              SIMD.{{operation.id}}(d, a, b, backend: backend)
              d.should eq(expected)
            {% end %}
            dd[0, offset + 2].all?(&.==({{type}}::MAX)).should be_true
            dd[offset + 2 + size, dd.size - offset - 2 - size].all?(&.==({{type}}::MAX)).should be_true
          end
        end
      end
    end
  end
end

predicate_suite UInt8
predicate_suite Int16

it "gives all-one true lane masks, including signed negative one" do
  a8 = Slice[0_u8, 1_u8, 255_u8, 128_u8]
  b8 = Slice[0_u8, 2_u8, 255_u8, 127_u8]
  out8 = Slice(UInt8).new(4)
  SIMD.equal_mask(out8, a8, b8)
  out8.should eq(Slice[255_u8, 0_u8, 255_u8, 0_u8])

  a16 = Slice[-32768_i16, -1_i16, 1_i16, 32767_i16]
  b16 = Slice[-32768_i16, 0_i16, 1_i16, -32768_i16]
  out16 = Slice(Int16).new(4)
  SIMD.equal_mask(out16, a16, b16)
  out16.should eq(Slice[-1_i16, 0_i16, -1_i16, 0_i16])
  SIMD.greater_mask(out16, a16, b16)
  out16.should eq(Slice[0_i16, 0_i16, 0_i16, -1_i16])
end

it "handles signed greater-than masks with unaligned aliased buffers and failure atomicity" do
  ([SIMD::Backend::Auto] + explicit_backends).each do |backend|
    [0, 1, 2, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 65, 257].each do |length|
      backing = Slice(Int16).new(length + 24, 137_i16)
      a = backing[2, length]
      right_store = Slice(Int16).new(length + 24, -137_i16)
      b = right_store[3, length]
      length.times do |i|
        a[i] = (i % 3 == 0) ? Int16::MIN : Int16::MAX
        b[i] = (i % 2 == 0) ? Int16::MAX : Int16::MIN
      end
      expected = Slice(Int16).new(length)
      SIMD::Scalar.greater_mask(expected, a, b)
      SIMD.greater_mask(a, a, b, backend: backend)
      a.should eq(expected)
      backing[0, 2].all? { |v| v == 137_i16 }.should be_true
      backing[length + 2, 22].all? { |v| v == 137_i16 }.should be_true
    end
    storage = Slice(Int16).new(65, 71_i16)
    snapshot = storage.dup
    other = Slice(Int16).new(32, 0_i16)
    expect_raises(ArgumentError, /partial overlap/) do
      SIMD.greater_mask(storage[1, 32], storage[0, 32], other, backend: backend)
    end
    expect_raises(ArgumentError, /length mismatch/) do
      SIMD.greater_mask(storage[1, 32], storage[0, 31], other, backend: backend)
    end
    storage.should eq(snapshot)
  end
end
