require "../../src/simd"
n = ARGV.size + 40
a = Slice(UInt8).new(n) { |i| i.to_u8! }
d = Slice(UInt8).new(n)
SIMD.add(d, a, a, backend: SIMD::Backend::AVX2)
f = Slice(Float32).new(n) { |i| i.to_f32 }
g = Slice(Float32).new(n)
SIMD.add(g, f, f, backend: SIMD::Backend::AVX2)
puts d[0], g[0]
