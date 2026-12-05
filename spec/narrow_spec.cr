require "./spec_helper"

describe "saturating 16-bit to 8-bit narrowing" do
  {% for source, target in {Int16 => Int8, UInt16 => UInt8} %}
    it "clamps every {{source}} value and keeps stable byte order across AVX2 halves" do
      values = Slice({{source}}).new(65536) { |i| {{source}}.new!(i) }
      expected = Slice({{target}}).new(values.size) { |i| {{target}}.new(values[i].to_i32.clamp({{target}}::MIN.to_i32, {{target}}::MAX.to_i32)) }
      ([SIMD::Backend::Auto] + SIMD.supported_backends).each do |backend|
        dst = Slice({{target}}).new(values.size)
        SIMD.narrow_saturating(dst, values, backend: backend)
        dst.should eq(expected)
      end
      ((0..73).to_a + [95, 96, 97, 127, 128, 129, 159, 160, 161, 191, 192, 193, 223, 224, 225, 255, 256, 257, 383, 384, 385, 4096]).each do |n|
        (0..7).each do |offset|
          # Many non-clamped values make any AVX2 64-bit-group transposition visible.
          input = Slice({{source}}).new(n + 8) { |i| {{source}}.new!((i * 7 + 3) % 260 - {% if source == Int16 %}130{% else %}0{% end %}) }[offset, n]
          expect = Slice({{target}}).new(n) { |i| {{target}}.new(input[i].to_i32.clamp({{target}}::MIN.to_i32, {{target}}::MAX.to_i32)) }
          ([SIMD::Backend::Auto] + SIMD.supported_backends).each do |backend|
            storage = Slice({{target}}).new(n + 8, {{target}}::MAX)
            SIMD.narrow_saturating(storage[3, n], input, backend: backend)
            storage[3, n].should eq(expect), "{{source}} #{backend} n=#{n} offset=#{offset}"
            storage[0, 3].all?(&.==({{target}}::MAX)).should be_true
            storage[n + 3, 5].all?(&.==({{target}}::MAX)).should be_true
          end
        end
      end
    end
  {% end %}

  it "rejects every overlapping byte interval and mismatched counts before mutation" do
    memory = Bytes.new(128, 8_u8)
    src = Slice(UInt16).new(memory.to_unsafe.as(UInt16*), 16)
    before = memory.dup
    expect_raises(ArgumentError, /overlaps input/) { SIMD.narrow_saturating(memory[0, 16], src) }
    expect_raises(ArgumentError, /overlaps input/) { SIMD.narrow_saturating(memory[31, 16], src) }
    expect_raises(ArgumentError, /length mismatch/) { SIMD.narrow_saturating(memory[64, 15], src) }
    memory.should eq(before)
    SIMD.narrow_saturating(memory[32, 16], src)
    memory[32, 16].all?(&.==(255_u8)).should be_true
  end
end
