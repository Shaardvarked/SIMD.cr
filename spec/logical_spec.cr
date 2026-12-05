require "./spec_helper"

describe "complete integer bitwise operations" do
  {% for type in [Int8, UInt8, Int16, UInt16, Int32, UInt32, Int64, UInt64] %}
    it "preserves bit patterns and exact aliases for {{type}}" do
      ((0..65).to_a + [127, 128, 129, 4096]).each do |n|
        [0, 1, 3, 7].each do |offset|
          a = Slice({{type}}).new(n + offset) { |i| {{type}}.new!(i.to_u64 &* 11_400_714_819_323_198_485_u64) }[offset, n]
          b = Slice({{type}}).new(n + offset) { |i| {{type}}.new!(i.to_u64 &* 6_364_136_223_846_793_005_u64 &+ 0xaaaa_aaaa_aaaa_aaaa_u64) }[offset, n]
          complement = Slice({{type}}).new(n) { |i| {{type}}.new!(a[i].to_i128 ^ ((1_i128 << (sizeof({{type}}) * 8)) - 1)) }
          difference = Slice({{type}}).new(n) { |i| a[i] ^ (a[i] & b[i]) }
          (SIMD.supported_backends + [SIMD::Backend::Auto]).each do |backend|
            storage = Slice({{type}}).new(n + 2, {{type}}.new!(91))
            output = storage[1, n]
            SIMD.bit_not(output, a, backend: backend)
            output.should eq(complement)
            SIMD.bit_not(output, output, backend: backend)
            output.should eq(a)
            SIMD.bit_andnot(output, a, b, backend: backend)
            output.should eq(difference)
            inplace = b.dup
            SIMD.bit_andnot(inplace, a, inplace, backend: backend)
            inplace.should eq(difference)
            storage[0].should eq({{type}}.new!(91))
            storage[-1].should eq({{type}}.new!(91))
          end
        end
      end
    end
  {% end %}
  it "rejects partial overlap and invalid lengths before writes" do
    storage = Slice(UInt32).new(17) { |i| i.to_u32 }
    before = storage.dup
    expect_raises(ArgumentError) { SIMD.bit_not(storage[1, 16], storage[0, 16]) }
    expect_raises(ArgumentError) { SIMD.bit_andnot(storage[1, 16], storage[0, 16], storage[1, 16]) }
    expect_raises(ArgumentError) { SIMD.bit_not(storage, storage[0, 16]) }
    storage.should eq(before)
  end
end
