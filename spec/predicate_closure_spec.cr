require "./spec_helper"

describe "full 8/16/32-bit comparison relation matrix" do
  {% for type in [Int8, UInt8, Int16, UInt16, Int32, UInt32] %}
    it "matches independent ordering and full-lane masks for {{type}}" do
      ((0..65).to_a + [95, 96, 97, 127, 128, 129, 255, 256, 257, 511, 512, 513, 4096]).each do |n|
        [0, 1, 3, 7].each do |offset|
          values = [{{type}}::MIN, {{type}}::MAX, {{type}}.zero, {{type}}.new!(1), {{type}}.new!(-1), {{type}}.new!(127), {{type}}.new!(128), {{type}}.new!(32_768), {{type}}.new!(0x8000_0000)]
          a = Slice({{type}}).new(n + offset) { |i| values[i % values.size] }[offset, n]
          b = Slice({{type}}).new(n + offset) { |i| values[(i // values.size) % values.size] }[offset, n]
          {% for method, operator in {equal_mask: "==", not_equal_mask: "!=", less_mask: "<", less_equal_mask: "<=", greater_mask: ">", greater_equal_mask: ">="} %}
            expected = Slice({{type}}).new(n) { |i| a[i].to_i64 {{operator.id}} b[i].to_i64 ? {{type}}.new!(-1) : {{type}}.zero }
            (SIMD.supported_backends + [SIMD::Backend::Auto]).each do |backend|
              storage = Slice({{type}}).new(n + 2, {{type}}.new!(91))
              output = storage[1, n]
              SIMD.{{method.id}}(output, a, b, backend: backend)
              output.should eq(expected)
              storage[0].should eq({{type}}.new!(91))
              storage[-1].should eq({{type}}.new!(91))
              inplace = b.dup
              SIMD.{{method.id}}(inplace, a, inplace, backend: backend)
              inplace.should eq(expected)
              left_alias = a.dup
              SIMD.{{method.id}}(left_alias, left_alias, b, backend: backend)
              left_alias.should eq(expected)
            end
          {% end %}
        end
      end
    end
  {% end %}
  {% for type in [Int8, UInt8] %}
    it "exhausts all 65,536 byte pairs for {{type}}" do
      a = Slice({{type}}).new(65_536) { |i| {{type}}.new!(i & 255) }
      b = Slice({{type}}).new(65_536) { |i| {{type}}.new!(i >> 8) }
      {% for method, operator in {equal_mask: "==", not_equal_mask: "!=", less_mask: "<", less_equal_mask: "<=", greater_mask: ">", greater_equal_mask: ">="} %}
        expected = Slice({{type}}).new(a.size) { |i| a[i].to_i64 {{operator.id}} b[i].to_i64 ? {{type}}.new!(-1) : {{type}}.zero }
        output = Slice({{type}}).new(a.size)
        (SIMD.supported_backends + [SIMD::Backend::Auto]).each do |backend|
          SIMD.{{method.id}}(output, a, b, backend: backend)
          output.should eq(expected)
        end
      {% end %}
    end
  {% end %}
  it "validates derived predicates before mutation" do
    input = Slice(UInt32).new(33) { |i| i.to_u32 }
    before = input.dup
    {% for method in [:equal_mask, :greater_mask, :less_mask, :less_equal_mask, :greater_equal_mask, :not_equal_mask] %}
      expect_raises(ArgumentError) { SIMD.{{method.id}}(input[1, 32], input[0, 32], input[1, 32]) }
      expect_raises(ArgumentError) { SIMD.{{method.id}}(input, input[0, 32], input) }
      input.should eq(before)
    {% end %}
  end
end
