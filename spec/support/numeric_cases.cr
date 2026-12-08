require "../spec_helper"

macro numeric_integer_case(type)
  describe "SIMD arithmetic {{type}}" do
    it "agrees with the independent scalar oracle at every boundary in release and debug" do
      sizes = (0..71).to_a + [95, 96, 97, 127, 128, 129, 255, 256, 257, 1023, 1024, 1025]
      values = [{{type}}::MIN, {{type}}::MAX, {{type}}::MIN &+ 1, {{type}}::MAX &- 1,
                {{type}}::MAX &- 17, {{type}}::MIN &+ 23, {{type}}::MAX &- 101]
      ([SIMD::Backend::Auto] + explicit_backends).each do |backend|
        sizes.each do |size|
          a = Slice({{type}}).new(size) { |i| values[(i * 13 + size) % values.size] }
          b = Slice({{type}}).new(size) { |i| values[(i * 5 + 2) % values.size] }
          [:add, :sub, :bit_and, :bit_or, :bit_xor].each do |op|
            expected = Slice({{type}}).new(size)
            actual = Slice({{type}}).new(size)
            if op == :add
              SIMD::Scalar.add(expected, a, b)
              SIMD.add(actual, a, b, backend: backend)
            elsif op == :sub
              SIMD::Scalar.sub(expected, a, b)
              SIMD.sub(actual, a, b, backend: backend)
            elsif op == :bit_and
              SIMD::Scalar.bit_and(expected, a, b)
              SIMD.bit_and(actual, a, b, backend: backend)
            elsif op == :bit_or
              SIMD::Scalar.bit_or(expected, a, b)
              SIMD.bit_or(actual, a, b, backend: backend)
            else
              SIMD::Scalar.bit_xor(expected, a, b)
              SIMD.bit_xor(actual, a, b, backend: backend)
            end
            actual.should eq(expected), "{{type}} #{op} size=#{size} backend=#{backend}"
          end
        end
      end
    end

    it "supports exact destination aliases and refuses partial aliases and mismatched lengths" do
      ([SIMD::Backend::Auto] + explicit_backends).each do |backend|
        [0, 1, 7, 15, 16, 17, 31, 32, 33, 65, 129].each do |size|
          a = Slice({{type}}).new(size, {{type}}::MAX)
          b = Slice({{type}}).new(size, {{type}}::MIN &+ 1)
          expected = Slice({{type}}).new(size)
          SIMD::Scalar.add(expected, a, b)
          in_a = a.dup
          in_b = b.dup
          SIMD.add(in_a, in_a, b, backend: backend)
          SIMD.add(in_b, a, in_b, backend: backend)
          in_a.should eq(expected)
          in_b.should eq(expected)
        end
        backing = Slice({{type}}).new(48, {{type}}::MAX)
        snapshot = backing.dup
        output_slice = backing[1, 32]
        left = backing[0, 32]
        rhs = Slice({{type}}).new(32, {{type}}::MIN)
        expect_raises(ArgumentError, /partial overlap/) { SIMD.add(output_slice, left, rhs, backend: backend) }
        expect_raises(ArgumentError, /partial overlap/) { SIMD.sub(output_slice, left, rhs, backend: backend) }
        expect_raises(ArgumentError, /length mismatch/) { SIMD.add(output_slice, left[0, 31], rhs, backend: backend) }
        backing.should eq(snapshot)
      end
    end
  end
end

macro numeric_sat_case(type)
  describe "SIMD saturating {{type}}" do
    it "clamps positive and negative extremes without wrapping" do
      values = [{{type}}::MIN, {{type}}::MAX, {{type}}::MIN &+ 1, {{type}}::MAX &- 1,
                {{type}}::MAX &- 17, {{type}}::MIN &+ 23]
      ([SIMD::Backend::Auto] + explicit_backends).each do |backend|
        ((0..67).to_a + [95, 96, 97, 127, 1024]).each do |size|
          a = Slice({{type}}).new(size) { |i| values[(i * 17 + 3) % values.size] }
          b = Slice({{type}}).new(size) { |i| values[(i * 11 + 1) % values.size] }
          [:add_saturating, :sub_saturating].each do |op|
            expected = Slice({{type}}).new(size)
            actual = Slice({{type}}).new(size)
            if op == :add_saturating
              SIMD::Scalar.add_saturating(expected, a, b)
              SIMD.add_saturating(actual, a, b, backend: backend)
            else
              SIMD::Scalar.sub_saturating(expected, a, b)
              SIMD.sub_saturating(actual, a, b, backend: backend)
            end
            actual.should eq(expected), "{{type}} #{op} size=#{size} backend=#{backend}"
          end
        end
      end
    end
  end
end

def numeric_assert_floating_value(expected : Float64, actual : Float64)
  if expected.nan?
    actual.nan?.should be_true
  else
    actual.unsafe_as(UInt64).should eq(expected.unsafe_as(UInt64))
  end
end

def numeric_assert_floating_value(expected : Float32, actual : Float32)
  if expected.nan?
    actual.nan?.should be_true
  else
    actual.unsafe_as(UInt32).should eq(expected.unsafe_as(UInt32))
  end
end

macro numeric_float_case(type, cast, operations)
  describe "SIMD floating {{type}}" do
    it "agrees with scalar on finite, nonfinite, signed-zero and odd tails" do
      values = [{{type}}::MIN_POSITIVE, {{type}}::INFINITY, -{{type}}::INFINITY,
                {{type}}::NAN, 0.0.{{cast.id}}, -0.0.{{cast.id}},
                1.5.{{cast.id}}, -3.25.{{cast.id}}]
      ([SIMD::Backend::Auto] + explicit_backends).each do |backend|
        ((0..69).to_a + [127, 128, 129, 1024]).each do |size|
          a = Slice({{type}}).new(size) { |i| values[(i * 11 + 5) % values.size] }
          b = Slice({{type}}).new(size) { |i| values[(i * 7 + 1) % values.size] }
          {% for op in operations %}
            expected = Slice({{type}}).new(size)
            actual = Slice({{type}}).new(size)
            SIMD::Scalar.{{op.id}}(expected, a, b)
            SIMD.{{op.id}}(actual, a, b, backend: backend)
            size.times { |i| numeric_assert_floating_value(expected[i], actual[i]) }
          {% end %}
        end
      end
    end
  end
end
