require "./spec_helper"

describe "per-element shift counts" do
  {% for method, type in {shift_left: UInt32, shift_right: UInt32, shift_right_arithmetic: Int32} %}
    it "defines every count and exact alias for {{method}}" do
      amounts = [0_u32, 1_u32, 7_u32, 16_u32, 30_u32, 31_u32, 32_u32, 33_u32, 63_u32, 127_u32, 0x8000_0000_u32, UInt32::MAX]
      ((0..73).to_a + [127, 128, 129, 255, 256, 257, 4096, 4097]).each do |n|
        [0, 1, 3, 7].each do |offset|
          input = Slice({{type}}).new(n + offset) { |i| {{type}}.new!(i.to_i64 * 2_654_435_761 + 0x8000_0000) }[offset, n]
          counts = Slice(UInt32).new(n + offset) { |i| amounts[i % amounts.size] }[offset, n]
          expected = Slice({{type}}).new(n) do |i|
            c = counts[i]
            {% if method == :shift_right_arithmetic %}
              c >= 32 ? (input[i] < 0 ? -1_i32 : 0_i32) : (input[i].to_i64 // (1_i64 << c)).to_i32
            {% elsif method == :shift_left %}
              c >= 32 ? 0_u32 : UInt32.new!(input[i].to_u64 * (1_u64 << c))
            {% else %}
              c >= 32 ? 0_u32 : (input[i].to_u64 // (1_u64 << c)).to_u32
            {% end %}
          end
          (SIMD.supported_backends + [SIMD::Backend::Auto]).each do |backend|
            storage = Slice({{type}}).new(n + 2, {{type}}.new!(91))
            output = storage[1, n]
            SIMD.{{method.id}}(output, input, counts, backend: backend)
            output.should eq(expected)
            storage[0].should eq({{type}}.new!(91))
            storage[-1].should eq({{type}}.new!(91))
            inplace = input.dup
            SIMD.{{method.id}}(inplace, inplace, counts, backend: backend)
            inplace.should eq(expected)
            count_alias = counts.dup
            destination_alias = Slice({{type}}).new(count_alias.to_unsafe.as(Pointer({{type}})), n)
            SIMD.{{method.id}}(destination_alias, input, count_alias, backend: backend)
            destination_alias.should eq(expected)
          end
        end
      end
    end
  {% end %}
  it "rejects length and partial count alias before mutation" do
    storage = Slice(UInt32).new(33) { |i| i.to_u32 }
    before = storage.dup
    expect_raises(ArgumentError) { SIMD.shift_left(storage[1, 32], storage[1, 32], storage[0, 32]) }
    expect_raises(ArgumentError) { SIMD.shift_right(storage, storage, storage[0, 32]) }
    signed = Slice(Int32).new(storage.to_unsafe.as(Pointer(Int32)), storage.size)
    expect_raises(ArgumentError) { SIMD.shift_right_arithmetic(signed[1, 32], signed[1, 32], storage[0, 32]) }
    storage.should eq(before)
  end
end
