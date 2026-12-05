require "./spec_helper"

describe "P07 IEEE sign operations and square root" do
  {% for entry in [{Float32, UInt32, 0x8000_0000_u32, 0x7f80_0000_u32, 0x7fc0_1234_u32, 0x7f80_1234_u32}, {Float64, UInt64, 0x8000_0000_0000_0000_u64, 0x7ff0_0000_0000_0000_u64, 0x7ff8_0000_0000_1234_u64, 0x7ff0_0000_0000_1234_u64}] %}
    {% type = entry[0] %}
    {% bits = entry[1] %}
    {% sign = entry[2] %}
    it "preserves exact {{type}} sign/payload bits across all backends" do
      patterns = [{{bits}}.zero, {{sign}}, {{bits}}.new(1), {{sign}} | {{bits}}.new(1), {{entry[3]}}, {{entry[3]}} | {{sign}}, {{entry[4]}}, {{entry[4]}} | {{sign}}, {{entry[5]}}, {{entry[5]}} | {{sign}}, {{bits}}::MAX]
      lengths = [0, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 1024, 4096]
      lengths.each do |n|
        [0, 1, 3].each do |offset|
          src = Slice({{type}}).new(n + offset + 4) { |i| patterns[(i * 7 + offset) % patterns.size].unsafe_as({{type}}) }[offset, n]
          other = Slice({{type}}).new(n + offset + 4) { |i| patterns[(i * 3 + 2 + offset) % patterns.size].unsafe_as({{type}}) }[offset + 1, n]
          ([SIMD::Backend::Auto] + SIMD.supported_backends).each do |backend|
            {% for operation in [:abs_bits, :negate_bits] %}
              expected = Slice({{type}}).new(n) do |i|
                {% if operation == :abs_bits %}
                  (src[i].unsafe_as({{bits}}) & ~{{sign}}).unsafe_as({{type}})
                {% else %}
                  (src[i].unsafe_as({{bits}}) ^ {{sign}}).unsafe_as({{type}})
                {% end %}
              end
              guard = Slice({{type}}).new(n + 2) { {{entry[4]}}.unsafe_as({{type}}) }
              SIMD.{{operation.id}}(guard[1, n], src, backend: backend)
              n.times { |i| guard[1 + i].unsafe_as({{bits}}).should eq(expected[i].unsafe_as({{bits}})) }
              guard[0].unsafe_as({{bits}}).should eq({{entry[4]}})
              guard[-1].unsafe_as({{bits}}).should eq({{entry[4]}})
              alias_dst = src.dup
              SIMD.{{operation.id}}(alias_dst, alias_dst, backend: backend)
              n.times { |i| alias_dst[i].unsafe_as({{bits}}).should eq(expected[i].unsafe_as({{bits}})) }
            {% end %}
            expected_copy = Slice({{type}}).new(n) do |i|
              ((src[i].unsafe_as({{bits}}) & ~{{sign}}) | (other[i].unsafe_as({{bits}}) & {{sign}})).unsafe_as({{type}})
            end
            dst = Slice({{type}}).new(n)
            SIMD.copy_sign_bits(dst, src, other, backend: backend)
            n.times { |i| dst[i].unsafe_as({{bits}}).should eq(expected_copy[i].unsafe_as({{bits}})) }
            left_alias = src.dup
            SIMD.copy_sign_bits(left_alias, left_alias, other, backend: backend)
            n.times { |i| left_alias[i].unsafe_as({{bits}}).should eq(expected_copy[i].unsafe_as({{bits}})) }
            right_alias = other.dup
            SIMD.copy_sign_bits(right_alias, src, right_alias, backend: backend)
            n.times { |i| right_alias[i].unsafe_as({{bits}}).should eq(expected_copy[i].unsafe_as({{bits}})) }
          end
        end
      end
    end

    it "matches scalar {{type}} square root on normal and special values" do
      bits = [{{bits}}.zero, {{sign}}, {{bits}}.new(1), {{bits}}.new(8), {{type}}.new(0.25).unsafe_as({{bits}}), {{type}}.new(1.0).unsafe_as({{bits}}), {{type}}.new(2.0).unsafe_as({{bits}}), {{type}}.new(3.0).unsafe_as({{bits}}), {{type}}.new(4.0).unsafe_as({{bits}}), {{entry[3]}}, {{entry[4]}}, ({{sign}} | {{type}}.new(1.0).unsafe_as({{bits}}))]
      [0, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 128, 129, 4096].each do |n|
        a = Slice({{type}}).new(n) { |i| bits[(i * 7) % bits.size].unsafe_as({{type}}) }
        ([SIMD::Backend::Auto] + SIMD.supported_backends).each do |backend|
          result = Slice({{type}}).new(n)
          SIMD.sqrt(result, a, backend: backend)
          n.times do |i|
            expected = Math.sqrt(a[i])
            if expected.nan?
              result[i].nan?.should be_true
            else
              result[i].unsafe_as({{bits}}).should eq(expected.unsafe_as({{bits}}))
            end
          end
          alias_dst = a.dup
          SIMD.sqrt(alias_dst, alias_dst, backend: backend)
          n.times do |i|
            expected = Math.sqrt(a[i])
            if expected.nan?
              alias_dst[i].nan?.should be_true
            else
              alias_dst[i].unsafe_as({{bits}}).should eq(expected.unsafe_as({{bits}}))
            end
          end
        end
      end
    end

    it "rejects {{type}} invalid lengths, overlaps and read-only destinations before writes" do
      buf = Slice({{type}}).new(40) { |i| {{type}}.new(i) }
      snapshot = buf.dup
      (SIMD.supported_backends + [SIMD::Backend::Auto]).each do |backend|
        expect_raises(ArgumentError, /length mismatch/) { SIMD.abs_bits(buf[1, 16], buf[0, 15], backend: backend) }
        expect_raises(ArgumentError, /partial overlap/) { SIMD.sqrt(buf[1, 16], buf[0, 16], backend: backend) }
        expect_raises(ArgumentError, /partial overlap/) { SIMD.copy_sign_bits(buf[1, 16], buf[0, 16], buf[20, 16], backend: backend) }
        readonly = Slice({{type}}).new(buf.to_unsafe, buf.size, read_only: true)
        expect_raises(ArgumentError, /read-only/) { SIMD.negate_bits(readonly, buf, backend: backend) }
        expect_raises(ArgumentError, /read-only/) { SIMD.copy_sign_bits(readonly, buf, buf, backend: backend) }
      end
      buf.should eq(snapshot)
    end
  {% end %}
end
