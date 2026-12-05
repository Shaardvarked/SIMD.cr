require "./spec_helper"

describe "P08 portable integer clamp and 32-bit saturation" do
  {% for type in [Int32, UInt32] %}
    it "implements {{type}} saturating add/sub across the full range" do
      values = [{{type}}::MIN, {{type}}::MAX, {{type}}.new(0), {{type}}.new(1), {{type}}.new(7)]
      {% if type == Int32 %}
        values += [-1_i32, -7_i32]
      {% end %}
      a = Slice({{type}}).new(values.size * values.size) { |i| values[i // values.size] }
      b = Slice({{type}}).new(values.size * values.size) { |i| values[i % values.size] }
      [0, 1, 2, 3, 8, 15, 16, 17, 63, 64, 65, 4096].each do |n|
        left = Slice({{type}}).new(n) { |i| a[i % a.size] }
        right = Slice({{type}}).new(n) { |i| b[(i * 7) % b.size] }
        ([SIMD::Backend::Auto] + SIMD.supported_backends).each do |backend|
          {% for name in [:add_saturating, :sub_saturating] %}
            expected = Slice({{type}}).new(n)
            n.times do |i|
              {% if type == Int32 %}
                sum = {% if name == :add_saturating %}left[i].to_i64 + right[i].to_i64{% else %}left[i].to_i64 - right[i].to_i64{% end %}
                expected[i] = sum.clamp(Int32::MIN.to_i64, Int32::MAX.to_i64).to_i32
              {% else %}
                {% if name == :add_saturating %}
                  sum = left[i].to_u64 + right[i].to_u64
                  expected[i] = sum.clamp(0_u64, UInt32::MAX.to_u64).to_u32
                {% else %}
                  expected[i] = left[i] >= right[i] ? left[i] - right[i] : 0_u32
                {% end %}
              {% end %}
            end
            dst = Slice({{type}}).new(n)
            SIMD.{{name.id}}(dst, left, right, backend: backend)
            dst.should eq(expected)
            inplace = left.dup
            SIMD.{{name.id}}(inplace, inplace, right, backend: backend)
            inplace.should eq(expected)
          {% end %}
        end
      end
    end
  {% end %}

  {% for type in [Int32, UInt32] %}
    it "matches independent {{type}} overflow oracle with offsets and destination/right-input aliasing" do
      choices = [{{type}}::MIN, {{type}}::MAX, {{type}}.new(0), {{type}}.new(1), {{type}}.new(31), {{type}}.new(100)]
      {% if type == Int32 %}
        choices += [-1_i32, -31_i32, -100_i32]
      {% end %}
      [0, 1, 3, 4, 7, 8, 9, 31, 32, 33, 63, 64, 65, 127, 129, 4096].each do |n|
        left = Slice({{type}}).new(n + 3) { |i| choices[(i * 7 + 2) % choices.size] }[1, n]
        right = Slice({{type}}).new(n + 4) { |i| choices[(i * 13 + 5) % choices.size] }[2, n]
        {% for op in [:add_saturating, :sub_saturating] %}
          expected = Slice({{type}}).new(n)
          n.times do |i|
            wide = {% if op == :add_saturating %}left[i].to_i64 + right[i].to_i64{% else %}left[i].to_i64 - right[i].to_i64{% end %}
            {% if type == Int32 %}
              expected[i] = wide.clamp(Int32::MIN.to_i64, Int32::MAX.to_i64).to_i32
            {% else %}
              expected[i] = wide.clamp(0_i64, UInt32::MAX.to_i64).to_u32
            {% end %}
          end
          ([SIMD::Backend::Auto] + SIMD.supported_backends).each do |backend|
            output = Slice({{type}}).new(n + 2) { {{type}}.new(111) }
            SIMD.{{op.id}}(output[1, n], left, right, backend: backend)
            output[1, n].should eq(expected)
            output.first.should eq({{type}}.new(111))
            output.last.should eq({{type}}.new(111))
            alias_right = right.dup
            SIMD.{{op.id}}(alias_right, left, alias_right, backend: backend)
            alias_right.should eq(expected)
          end
        {% end %}
      end
    end
  {% end %}
end
