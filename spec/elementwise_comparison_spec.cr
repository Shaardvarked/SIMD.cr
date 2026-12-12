require "./spec_helper"
require "../tools/elementwise/comparison"

describe ElementwiseComparison do
  {% for row in [{Float32, 0x7f80_002a_u32, 0xffc0_0001_u32}, {Float64, 0x7ff0_0000_0000_002a_u64, 0xfff8_0000_0000_0001_u64}] %}
    {% t = row[0] %}
    {% snan_bits = row[1] %}
    {% qnan_bits = row[2] %}
    it "permits NaN variation only for arithmetic and sqrt on {{t}}" do
      snan = {{snan_bits}}.unsafe_as({{t}})
      qnan = {{qnan_bits}}.unsafe_as({{t}})
      zero = {{t}}.new(0.0)
      [:add, :sub, :mul, :div, :sqrt].each do |op|
        ElementwiseComparison.same?(op, qnan, snan).should be_true
        ElementwiseComparison.same?(op, zero, snan).should be_false
        ElementwiseComparison.same?(op, qnan, zero).should be_false
        ElementwiseComparison.same?(op, -zero, zero).should be_false
      end
      [:min_num, :max_num, :abs_bits, :negate_bits, :copy_sign_bits].each do |op|
        ElementwiseComparison.same?(op, snan, snan).should be_true
        ElementwiseComparison.same?(op, qnan, snan).should be_false
        ElementwiseComparison.same?(op, -zero, zero).should be_false
      end
    end

    it "compares an odd-address {{t}} result without changing payloads" do
      expected = Slice[{{snan_bits}}.unsafe_as({{t}}), {{t}}.new(-0.0)]
      backing = Bytes.new(1 + expected.bytesize)
      backing[1..].copy_from(expected.to_unsafe_bytes)
      got = Slice({{t}}).new((backing.to_unsafe + 1).as(Pointer({{t}})), 2)
      ElementwiseComparison.same_slice?(:min_num, got, expected).should be_true
      expected[0] = {{qnan_bits}}.unsafe_as({{t}})
      ElementwiseComparison.same_slice?(:min_num, got, expected).should be_false
      ElementwiseComparison.same_slice?(:div, got, expected).should be_true
      expected[1] = {{t}}.new(0.0)
      ElementwiseComparison.same_slice?(:div, got, expected).should be_false
    end
  {% end %}

  it "rejects different integer results and different lengths" do
    ElementwiseComparison.same?(:add, -1, 1).should be_false
    ElementwiseComparison.same_slice?(:add, Slice[1, 3], Slice[1, 2]).should be_false
    ElementwiseComparison.same_slice?(:add, Slice[1], Slice[1, 2]).should be_false
  end
end
