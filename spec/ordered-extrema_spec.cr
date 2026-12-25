require "./spec-helper"
require "./support/elementwise-guard"

describe "number-preferential IEEE floating extrema" do
  {% for entry in [{Float32, UInt32, 0x8000_0000_u32, 0x7f80_0000_u32, 0x7fc0_1357_u32, 0x7fc0_abcd_u32}, {Float64, UInt64, 0x8000_0000_0000_0000_u64, 0x7ff0_0000_0000_0000_u64, 0x7ff8_0000_0000_1357_u64, 0x7ff8_0000_0000_abcd_u64}] %}
    {% type = entry[0] %}
    {% bits = entry[1] %}
    it "implements {{type}} NaN, signed-zero and finite extrema bit-exactly" do
      patterns = [{{bits}}.zero, {{entry[2]}}, {{bits}}.new(1), {{entry[2]}} | {{bits}}.new(1),
                  {{type}}.new(1).unsafe_as({{bits}}), {{type}}.new(-1).unsafe_as({{bits}}),
                  {{type}}.new(3).unsafe_as({{bits}}), {{type}}.new(-3).unsafe_as({{bits}}),
                  {{entry[3]}}, {{entry[2]}} | {{entry[3]}}, {{entry[4]}}, {{entry[5]}},
                  {{entry[2]}} | {{entry[4]}}, {{entry[2]}} | {{entry[5]}}, {{entry[3]}} | {{bits}}.new(0x1234)]
      [0, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 4096].each do |n|
        [0, 1, 3].each do |offset|
          a = Slice({{type}}).new(n + offset + 5) { |i| patterns[(i + offset) % patterns.size].unsafe_as({{type}}) }[offset, n]
          b = Slice({{type}}).new(n + offset + 5) { |i| patterns[(i * 3 + 1 + offset) % patterns.size].unsafe_as({{type}}) }[offset + 1, n]
          ([SIMD::Backend::Auto] + explicit_backends).each do |backend|
            {% for operation in [:min_num, :max_num] %}
              expected = Slice({{type}}).new(n) { |i| Test::Elementwise::Guard.extremum({{operation}}, a[i], b[i]) }
              dst_all = Slice({{type}}).new(n + 2) { {{entry[5]}}.unsafe_as({{type}}) }
              SIMD.{{operation.id}}(dst_all[1, n], a, b, backend: backend)
              n.times { |i| dst_all[1 + i].unsafe_as({{bits}}).should eq(expected[i].unsafe_as({{bits}})) }
              dst_all.first.unsafe_as({{bits}}).should eq({{entry[5]}})
              dst_all.last.unsafe_as({{bits}}).should eq({{entry[5]}})
              x = a.dup
              SIMD.{{operation.id}}(x, x, b, backend: backend)
              n.times { |i| x[i].unsafe_as({{bits}}).should eq(expected[i].unsafe_as({{bits}})) }
              y = b.dup
              SIMD.{{operation.id}}(y, a, y, backend: backend)
              n.times { |i| y[i].unsafe_as({{bits}}).should eq(expected[i].unsafe_as({{bits}})) }
            {% end %}
          end
        end
      end
    end

    it "places every pair of {{type}} special values in vector and remainder lanes" do
      snan = {{entry[3]}} | {{bits}}.new(42)
      values = [{{bits}}.zero, {{entry[2]}}, {{bits}}.new(1), {{entry[2]}} | {{bits}}.new(1),
                {{entry[3]}}, {{entry[3]}} | {{entry[2]}}, {{entry[4]}}, {{entry[5]}},
                {{entry[4]}} | {{entry[2]}}, {{entry[5]}} | {{entry[2]}}, snan, snan | {{entry[2]}},
                {{type}}.new(1).unsafe_as({{bits}}), {{type}}.new(-1).unsafe_as({{bits}})]
      # Explicit short calls enter the hand kernels even below Auto's floor.
      # A longer odd length exercises the cleanup after full vectors on x86.
      [1, 3, 5, 16, 101].each do |n|
        a = Slice({{type}}).new(n, {{type}}.new(1))
        b = Slice({{type}}).new(n, {{type}}.new(-1))
        result = Slice({{type}}).new(n)
        ([SIMD::Backend::Auto] + explicit_backends).each do |backend|
          values.each do |left|
            values.each do |right|
              a[n - 1] = left.unsafe_as({{type}})
              b[n - 1] = right.unsafe_as({{type}})
              {% for name in [:min_num, :max_num] %}
                expected = Test::Elementwise::Guard.extremum({{name}}, a.last, b.last).unsafe_as({{bits}})
                result[n - 1] = (~expected).unsafe_as({{type}})
                SIMD.{{name.id}}(result, a, b, backend: backend)
                result.last.unsafe_as({{bits}}).should eq(expected), "{{name.id}} #{backend} n=#{n} lhs=#{left} rhs=#{right}"
              {% end %}
            end
          end
        end
      end
    end

    it "rejects {{type}} alias/length/read-only failures without mutation" do
      values = Slice({{type}}).new(48) { |i| {{type}}.new(i) }
      original = values.dup
      backends = [SIMD::Backend::Auto] + explicit_backends
      backends.each do |backend|
        expect_raises(ArgumentError, /length/) { SIMD.min_num(values[0, 8], values[0, 9], values[10, 8], backend: backend) }
        expect_raises(ArgumentError, /partial overlap/) { SIMD.max_num(values[1, 8], values[0, 8], values[20, 8], backend: backend) }
        readonly = Slice({{type}}).new(values.to_unsafe, values.size, read_only: true)
        expect_raises(ArgumentError, /read-only/) { SIMD.min_num(readonly, values, values, backend: backend) }
      end
      values.should eq(original)
    end
  {% end %}
end
