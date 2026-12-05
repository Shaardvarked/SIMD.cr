require "./spec_helper"

describe "portable integer helper families" do
  {% for type in [UInt8, UInt16] %}
    it "defines exact rounded averages and unsigned absolute distance for {{type}}" do
      values = [{{type}}::MIN, {{type}}::MAX, {{type}}.new(1), {{type}}.new(2), {{type}}.new(3), {{type}}.new(7), {{type}}.new(127), {{type}}.new(128), {{type}}.new(255), {{type}}.new!(0xffff)]
      ((0..67).to_a + [95, 96, 97, 127, 128, 129, 255, 256, 257, 4096]).each do |n|
        [0, 1, 3].each do |offset|
          a = Slice({{type}}).new(n + offset + 3) { |i| values[(i * 3 + 1) % values.size] }[offset, n]
          b = Slice({{type}}).new(n + offset + 3) { |i| values[(i * 7 + 2) % values.size] }[offset + 2, n]
          {% for name in [:average_ceil, :average_floor, :abs_diff] %}
            expected = Slice({{type}}).new(n) do |i|
              x, y = a[i].to_u32, b[i].to_u32
              {% if name == :average_ceil %}
                {{type}}.new((x + y + 1_u32) // 2_u32)
              {% elsif name == :average_floor %}
                {{type}}.new((x + y) // 2_u32)
              {% else %}
                {{type}}.new(x > y ? x - y : y - x)
              {% end %}
            end
            ([SIMD::Backend::Auto] + SIMD.supported_backends).each do |backend|
              storage = Slice({{type}}).new(n + 2, {{type}}::MAX)
              output = storage[1, n]
              SIMD.{{name.id}}(output, a, b, backend: backend)
              output.should eq(expected), "{{type}} {{name.id}} #{backend} n=#{n} offset=#{offset}"
              storage[0].should eq({{type}}::MAX)
              storage[-1].should eq({{type}}::MAX)
              left_alias = a.dup
              SIMD.{{name.id}}(left_alias, left_alias, b, backend: backend)
              left_alias.should eq(expected)
              right_alias = b.dup
              SIMD.{{name.id}}(right_alias, a, right_alias, backend: backend)
              right_alias.should eq(expected)
            end
          {% end %}
        end
      end
    end
  {% end %}

  it "exhaustively handles every unsigned byte pair" do
    a = Bytes.new(65_536) { |i| (i & 255).to_u8 }
    b = Bytes.new(65_536) { |i| (i >> 8).to_u8 }
    {% for name in [:average_ceil, :average_floor, :abs_diff] %}
      expected = Bytes.new(a.size) do |i|
        x, y = a[i].to_u32, b[i].to_u32
        {% if name == :average_ceil %}
          ((x + y + 1_u32) // 2_u32).to_u8
        {% elsif name == :average_floor %}
          ((x + y) // 2_u32).to_u8
        {% else %}
          (x > y ? x - y : y - x).to_u8
        {% end %}
      end
      ([SIMD::Backend::Auto] + SIMD.supported_backends).each do |backend|
        output = Bytes.new(a.size)
        SIMD.{{name.id}}(output, a, b, backend: backend)
        output.should eq(expected)
      end
    {% end %}
  end

  {% for type in [Int8, Int16, Int32, Int64] %}
    it "negates {{type}} modulo lane width, including MIN" do
      ((0..67).to_a + [95, 96, 97, 127, 128, 129, 4096]).each do |n|
        [0, 1, 3].each do |offset|
          a = Slice({{type}}).new(n + offset) { |i| {{type}}.new!(i.to_u64 &* 11_400_714_819_323_198_485_u64) }[offset, n]
          a[0] = {{type}}::MIN unless a.empty?
          expected = Slice({{type}}).new(n) { |i| {{type}}.zero &- a[i] }
          ([SIMD::Backend::Auto] + SIMD.supported_backends).each do |backend|
            storage = Slice({{type}}).new(n + 2, {{type}}::MAX)
            SIMD.negate_wrapping(storage[1, n], a, backend: backend)
            storage[1, n].should eq(expected)
            storage[0].should eq({{type}}::MAX)
            storage[-1].should eq({{type}}::MAX)
            inplace = a.dup
            SIMD.negate_wrapping(inplace, inplace, backend: backend)
            inplace.should eq(expected)
          end
        end
      end
    end
  {% end %}

  {% for type in [Int8, UInt8, Int16, UInt16, Int32, UInt32, Int64, UInt64] %}
    it "selects arbitrary individual bits of {{type}}, preserving exact aliases" do
      ((0..67).to_a + [95, 96, 97, 127, 128, 129, 255, 256, 4096]).each do |n|
        [0, 1, 3].each do |offset|
          a = Slice({{type}}).new(n + offset + 3) { |i| {{type}}.new!(i.to_u64 &* 11_400_714_819_323_198_485_u64) }[offset, n]
          b = Slice({{type}}).new(n + offset + 3) { |i| {{type}}.new!(i.to_u64 &* 6_364_136_223_846_793_005_u64) }[offset + 2, n]
          mask = Slice({{type}}).new(n + offset + 3) { |i| {{type}}.new!(i.to_u64 &* 0x5555_3333_aaaa_ffff_u64) }[offset + 1, n]
          expected = Slice({{type}}).new(n) { |i| (mask[i] & a[i]) | (~mask[i] & b[i]) }
          ([SIMD::Backend::Auto] + SIMD.supported_backends).each do |backend|
            storage = Slice({{type}}).new(n + 2, {{type}}::MAX)
            SIMD.select_bits(storage[1, n], mask, a, b, backend: backend)
            storage[1, n].should eq(expected)
            storage[0].should eq({{type}}::MAX)
            storage[-1].should eq({{type}}::MAX)
            ma, aa, bb = mask.dup, a.dup, b.dup
            SIMD.select_bits(ma, ma, a, b, backend: backend)
            ma.should eq(expected)
            SIMD.select_bits(aa, mask, aa, b, backend: backend)
            aa.should eq(expected)
            SIMD.select_bits(bb, mask, a, bb, backend: backend)
            bb.should eq(expected)
          end
        end
      end
    end
  {% end %}

  it "validates lengths, overlap and read-only destinations before mutation" do
    x = Slice(UInt16).new(34) { |i| i.to_u16 }
    before = x.dup
    mask = Slice(UInt16).new(16, 1_u16)
    (SIMD.supported_backends + [SIMD::Backend::Auto]).each do |backend|
      expect_raises(ArgumentError, /partial overlap/) { SIMD.average_ceil(x[1, 16], x[0, 16], x[18, 16], backend: backend) }
      expect_raises(ArgumentError, /partial overlap/) { SIMD.abs_diff(x[1, 16], x[0, 16], x[18, 16], backend: backend) }
      expect_raises(ArgumentError, /partial overlap/) { SIMD.select_bits(x[1, 16], x[0, 16], x[18, 16], mask, backend: backend) }
      expect_raises(ArgumentError, /length mismatch/) { SIMD.average_floor(x[1, 16], x[0, 15], x[18, 16], backend: backend) }
      expect_raises(ArgumentError, /length mismatch/) { SIMD.select_bits(x[1, 16], mask[0, 15], x[18, 16], mask, backend: backend) }
      read_only = Slice(UInt16).new(x.to_unsafe, x.size, read_only: true)
      expect_raises(ArgumentError, /read-only/) { SIMD.average_floor(read_only, x, x, backend: backend) }
      expect_raises(ArgumentError, /read-only/) { SIMD.select_bits(read_only, x, x, x, backend: backend) }
    end
    x.should eq(before)
    s = Slice(Int32).new(34) { |i| i.to_i32 }
    snapshot = s.dup
    expect_raises(ArgumentError, /partial overlap/) { SIMD.negate_wrapping(s[1, 16], s[0, 16]) }
    expect_raises(ArgumentError, /length mismatch/) { SIMD.negate_wrapping(s, s[0, 16]) }
    expect_raises(ArgumentError, /read-only/) { SIMD.negate_wrapping(Slice(Int32).new(s.to_unsafe, s.size, read_only: true), s) }
    s.should eq(snapshot)
  end
end
