require "./spec_helper"

private def assert_float_equivalence(expected : Float32, actual : Float32)
  if expected.nan?
    actual.nan?.should be_true
  else
    actual.unsafe_as(UInt32).should eq(expected.unsafe_as(UInt32))
  end
end

describe "SIMD Float32 operations" do
  it "matches scalar bit-for-bit on finite and exceptional values" do
    specials = [0.0_f32, -0.0_f32, Float32::INFINITY, -Float32::INFINITY, Float32::NAN, 1.0_f32, -7.0_f32]
    ([SIMD::Backend::Auto] + explicit_backends).each do |backend|
      ((0..69).to_a + [95, 96, 97, 1023, 1024, 1025]).each do |size|
        a = Fixture.floats(size, 12)
        b = Fixture.floats(size, 27)
        size.times do |i|
          a[i] = specials[i % specials.size] if i % 13 == 0
          b[i] = specials[(i + 3) % specials.size] if i % 17 == 0
        end
        [:add, :mul].each do |operation|
          expected = Slice(Float32).new(size, -83.0_f32)
          dst = Slice(Float32).new(size, -81.0_f32)
          if operation == :add
            SIMD::Scalar.add(expected, a, b)
            SIMD.add(dst, a, b, backend: backend)
          else
            SIMD::Scalar.mul(expected, a, b)
            SIMD.mul(dst, a, b, backend: backend)
          end
          size.times { |i| assert_float_equivalence(expected[i], dst[i]) }
        end
      end
    end
  end

  it "allows exact in-place aliases for either operand" do
    ([SIMD::Backend::Auto] + explicit_backends).each do |backend|
      [0, 1, 3, 4, 5, 7, 8, 9, 16, 17, 71, 1025].each do |size|
        a = Fixture.floats(size, 1)
        b = Fixture.floats(size, 9)
        [:add, :mul].each do |op|
          ref = Slice(Float32).new(size)
          op == :add ? SIMD::Scalar.add(ref, a, b) : SIMD::Scalar.mul(ref, a, b)
          for_a = a.dup
          for_b = b.dup
          if op == :add
            SIMD.add(for_a, for_a, b, backend: backend)
            SIMD.add(for_b, a, for_b, backend: backend)
          else
            SIMD.mul(for_a, for_a, b, backend: backend)
            SIMD.mul(for_b, a, for_b, backend: backend)
          end
          size.times do |i|
            assert_float_equivalence(ref[i], for_a[i])
            assert_float_equivalence(ref[i], for_b[i])
          end
        end
      end
    end
  end

  it "rejects inconsistent lengths and partial overlap before touching memory" do
    storage = Slice(Float32).new(20) { |i| i.to_f32 }
    dst = storage[1, 8]
    source = storage[0, 8]
    rhs = Slice(Float32).new(8, 10.0_f32)
    ([SIMD::Backend::Auto] + explicit_backends).each do |backend|
      snapshot = storage.dup
      expect_raises(ArgumentError, /partial overlap/) { SIMD.add(dst, source, rhs, backend: backend) }
      expect_raises(ArgumentError, /partial overlap/) { SIMD.mul(dst, source, rhs, backend: backend) }
      storage.should eq(snapshot)
      expect_raises(ArgumentError, /length mismatch/) do
        SIMD.add(dst, source[0, 7], rhs, backend: backend)
      end
    end
  end
end

# Keep independent scalar FP values live around SIMD calls. This is a focused
# optimizer/register-allocation regression guard for x86 inline-asm clobbers.
private def pressure_test_value(backend : SIMD::Backend, scalar : Float32) : Float32
  left = Slice(Float32).new(129) { |i| (i % 29).to_f32 * 0.375_f32 }
  right = Slice(Float32).new(129) { |i| (i % 13).to_f32 * -0.625_f32 }
  dst = Slice(Float32).new(129)
  live = (scalar * 31.125_f32) + 0.125_f32
  SIMD.add(dst, left, right, backend: backend)
  live = live * 7.25_f32 + dst[127]
  SIMD.mul(dst, left, right, backend: backend)
  live + dst[128]
end

describe "SIMD assembly register lifetime" do
  it "preserves unrelated scalar Float32 state across repeated vector calls" do
    ([SIMD::Backend::Auto] + explicit_backends).each do |backend|
      [-13.25_f32, -0.0_f32, 0.25_f32, 28.5_f32].each do |scalar|
        expected = pressure_test_value(SIMD::Backend::Scalar, scalar)
        100.times do
          actual = pressure_test_value(backend, scalar)
          assert_float_equivalence(expected, actual)
        end
      end
    end
  end
end
