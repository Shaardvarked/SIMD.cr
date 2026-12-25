require "./spec-helper"
require "../tools/elementwise/arena"
require "../tools/elementwise/comparison"

describe "elementwise benchmark buffers" do
  it "keeps byte buffers at the requested offsets with intact guards" do
    # Two 16-byte guards and the 8-byte displacement just fit at 16,344.
    {16344, 16345}.each do |n|
      arena = Pilot::Arena(UInt8).new(n, 3)
      left, dst, right = arena.buffer(0), arena.buffer(1, 8), arena.buffer(2)
      {left, dst, right}.each_with_index do |buffer, i|
        (buffer.data.to_unsafe.address % 16384).should eq(i == 1 ? 8 : 0)
        buffer.data.fill(i.to_u8)
      end
      (right.data.to_unsafe - dst.data.to_unsafe).should be >= n + 32
      {left, dst, right}.each(&.check_guards)
      # An overlapping view of the same slot reaches the leading guard.
      arena.buffer(1).data[7] = 0_u8
      expect_raises(Exception, "overrun") { dst.check_guards }
    end
  end
end

describe ::Elementwise::Comparison do
  {% for row in [{Float32, 0x7f80_002a_u32, 0xffc0_0001_u32}, {Float64, 0x7ff0_0000_0000_002a_u64, 0xfff8_0000_0000_0001_u64}] %}
    {% t = row[0] %}
    {% snan_bits = row[1] %}
    {% qnan_bits = row[2] %}
    it "permits NaN variation only for arithmetic and sqrt on {{t}}" do
      snan = {{snan_bits}}.unsafe_as({{t}})
      qnan = {{qnan_bits}}.unsafe_as({{t}})
      zero = {{t}}.new(0.0)
      [:add, :sub, :mul, :div, :sqrt].each do |op|
        ::Elementwise::Comparison.same?(op, qnan, snan).should be_true
        ::Elementwise::Comparison.same?(op, zero, snan).should be_false
        ::Elementwise::Comparison.same?(op, qnan, zero).should be_false
        ::Elementwise::Comparison.same?(op, -zero, zero).should be_false
      end
      [:min_num, :max_num, :abs_bits, :negate_bits, :copy_sign_bits].each do |op|
        ::Elementwise::Comparison.same?(op, snan, snan).should be_true
        ::Elementwise::Comparison.same?(op, qnan, snan).should be_false
        ::Elementwise::Comparison.same?(op, -zero, zero).should be_false
      end
    end

    it "compares an odd-address {{t}} result without changing payloads" do
      expected = Slice[{{snan_bits}}.unsafe_as({{t}}), {{t}}.new(-0.0)]
      backing = Bytes.new(1 + expected.bytesize)
      backing[1..].copy_from(expected.to_unsafe_bytes)
      got = Slice({{t}}).new((backing.to_unsafe + 1).as(Pointer({{t}})), 2)
      ::Elementwise::Comparison.same_slice?(:min_num, got, expected).should be_true
      expected[0] = {{qnan_bits}}.unsafe_as({{t}})
      ::Elementwise::Comparison.same_slice?(:min_num, got, expected).should be_false
      ::Elementwise::Comparison.same_slice?(:div, got, expected).should be_true
      expected[1] = {{t}}.new(0.0)
      ::Elementwise::Comparison.same_slice?(:div, got, expected).should be_false
    end
  {% end %}

  it "rejects different integer results and different lengths" do
    ::Elementwise::Comparison.same?(:add, -1, 1).should be_false
    ::Elementwise::Comparison.same_slice?(:add, Slice[1, 3], Slice[1, 2]).should be_false
    ::Elementwise::Comparison.same_slice?(:add, Slice[1], Slice[1, 2]).should be_false
  end
end
