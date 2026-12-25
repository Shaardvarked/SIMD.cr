require "./spec-helper"
require "../tools/elementwise/comparison"

# The x86 SSE/AVX instructions differ in whether 128-bit memory operands may
# be unaligned. These are deliberate offset views, not freshly aligned slices.
macro verify_unaligned_integer(type)
  describe "SIMD unaligned {{type}} arithmetic" do
    it "uses unaligned-safe loads and stores across all selected backends" do
      operands = [{{type}}::MIN, {{type}}::MAX, {{type}}::MIN &+ 1, {{type}}::MAX &- 3]
      ([SIMD::Backend::Auto] + explicit_backends).each do |backend|
        [0, 1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 47, 63, 64, 65, 127, 129, 511].each do |length|
          (1..7).each do |offset|
            a_storage = Slice({{type}}).new(length + 24, {{type}}::MAX)
            b_storage = Slice({{type}}).new(length + 24, {{type}}::MAX)
            dst_storage = Slice({{type}}).new(length + 24, {{type}}::MAX)
            a = a_storage[offset, length]
            b = b_storage[offset + 1, length]
            dst = dst_storage[offset + 2, length]
            length.times do |i|
              a[i] = operands[(i * 5 + offset) % operands.size]
              b[i] = operands[(i * 7 + 2) % operands.size]
            end
            [:add, :sub, :bit_and, :bit_or, :bit_xor].each do |operation|
              expected = Slice({{type}}).new(length)
              case operation
              when :add
                SIMD::Scalar.add(expected, a, b)
                SIMD.add(dst, a, b, backend: backend)
              when :sub
                SIMD::Scalar.sub(expected, a, b)
                SIMD.sub(dst, a, b, backend: backend)
              when :bit_and
                SIMD::Scalar.bit_and(expected, a, b)
                SIMD.bit_and(dst, a, b, backend: backend)
              when :bit_or
                SIMD::Scalar.bit_or(expected, a, b)
                SIMD.bit_or(dst, a, b, backend: backend)
              else
                SIMD::Scalar.bit_xor(expected, a, b)
                SIMD.bit_xor(dst, a, b, backend: backend)
              end
              dst.should eq(expected), "{{type}} #{operation} size=#{length} offset=#{offset} backend=#{backend}"
            end
            dst_storage[0, offset + 2].all? { |v| v == {{type}}::MAX }.should be_true
            dst_storage[offset + length + 2, 22 - offset].all? { |v| v == {{type}}::MAX }.should be_true
          end
        end
      end
    end
  end
end

verify_unaligned_integer Int8
verify_unaligned_integer UInt8
verify_unaligned_integer Int16
verify_unaligned_integer UInt16
verify_unaligned_integer Int32
verify_unaligned_integer UInt32
verify_unaligned_integer Int64
verify_unaligned_integer UInt64

macro verify_unaligned_float(type, cast, ops)
  describe "SIMD unaligned {{type}}" do
    it "matches reference with offset operands including exact output aliases" do
      ([SIMD::Backend::Auto] + explicit_backends).each do |backend|
        [0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 65, 128].each do |length|
          (1..7).each do |offset|
            a_storage = Slice({{type}}).new(length + 24, 19.0.{{cast.id}})
            b_storage = Slice({{type}}).new(length + 24, 19.0.{{cast.id}})
            dst_storage = Slice({{type}}).new(length + 24, 19.0.{{cast.id}})
            a = a_storage[offset, length]
            b = b_storage[offset + 1, length]
            dst = dst_storage[offset + 2, length]
            length.times do |i|
              a[i] = ((i * 7 + offset) % 41 - 20).{{cast.id}} / 7.0.{{cast.id}}
              b[i] = ((i * 11 + offset) % 31 - 15).{{cast.id}} / 9.0.{{cast.id}}
            end
            {% for op in ops %}
              expected = Slice({{type}}).new(length)
              SIMD::Scalar.{{op.id}}(expected, a, b)
              SIMD.{{op.id}}(dst, a, b, backend: backend)
              ::Elementwise::Comparison.same_slice?(:{{op.id}}, dst, expected).should be_true
              dst.copy_from(a)
              SIMD.{{op.id}}(dst, dst, b, backend: backend)
              ::Elementwise::Comparison.same_slice?(:{{op.id}}, dst, expected).should be_true
              dst.copy_from(b)
              SIMD.{{op.id}}(dst, a, dst, backend: backend)
              ::Elementwise::Comparison.same_slice?(:{{op.id}}, dst, expected).should be_true
            {% end %}
            dst_storage[0, offset + 2].all? { |v| v == 19.0.{{cast.id}} }.should be_true
            dst_storage[offset + length + 2, 22 - offset].all? { |v| v == 19.0.{{cast.id}} }.should be_true
          end
        end
      end
    end
  end
end

verify_unaligned_float Float32, to_f32, [add, sub, mul, div]
verify_unaligned_float Float64, to_f64, [add, sub, mul, div]
