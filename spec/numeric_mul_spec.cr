require "./support/numeric_cases"

describe "SIMD packed 16-bit multiplication" do
  it "matches signed and unsigned wraparound" do
    ([SIMD::Backend::Auto] + explicit_backends).each do |backend|
      [0, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 129, 1023].each do |size|
        a = Slice(Int16).new(size) { |i| (i * 271).to_i16! }
        b = Slice(Int16).new(size) { |i| ((i * 719) &- 32768).to_i16! }
        expected = Slice(Int16).new(size)
        actual = Slice(Int16).new(size)
        SIMD::Scalar.mul(expected, a, b)
        SIMD.mul(actual, a, b, backend: backend)
        actual.should eq(expected)

        unsigned_a = Slice(UInt16).new(size) { |i| ((i * 257) % 65536).to_u16 }
        unsigned_b = Slice(UInt16).new(size) { |i| ((i * 997) % 65536).to_u16 }
        u_expected = Slice(UInt16).new(size)
        u_actual = Slice(UInt16).new(size)
        SIMD::Scalar.mul(u_expected, unsigned_a, unsigned_b)
        SIMD.mul(u_actual, unsigned_a, unsigned_b, backend: backend)
        u_actual.should eq(u_expected)
      end
    end
  end
end
