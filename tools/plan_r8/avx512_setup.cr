require "../../src/simd"
n = ARGV.size + 40
a = Slice(UInt8).new(n) { |i| i.to_u8! }
d = Slice(UInt8).new(n)
SIMD.add(d, a, a, backend: SIMD::Backend::AVX512)
puts d[0]
