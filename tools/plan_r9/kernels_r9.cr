# Round 7 (X7.1): today's attributed x86 kernels that X7.1 names, built
# under --mattr=+popcnt. Each call reaches the kernel through its explicit
# backend.
require "../../src/simd"

n = ARGV.size + 40
u8 = Slice(UInt8).new(n) { |i| i.to_u8! }
u8b = Slice(UInt8).new(n) { |i| (i * 3).to_u8! }
d8 = Slice(UInt8).new(n)
i16 = Slice(Int16).new(n) { |i| (i - 20).to_i16 }
d16 = Slice(Int16).new(n)
u16 = Slice(UInt16).new(n) { |i| i.to_u16 }
du16 = Slice(UInt16).new(n)
i32 = Slice(Int32).new(n) { |i| i - 20 }
i32b = Slice(Int32).new(n) { |i| 20 - i }
d32 = Slice(Int32).new(n)
u32 = Slice(UInt32).new(n) { |i| i.to_u32 }
du32 = Slice(UInt32).new(n)
lo = Slice(Int32).new(n) { |i| i - 30 }
hi = Slice(Int32).new(n) { |i| i + 30 }

SIMD.xor!(d8, 0x5a_u8, backend: SIMD::Backend::AVX2)
SIMD.abs_wrapping(d16, i16, backend: SIMD::Backend::SSE41)
SIMD.min(d32, i32, i32b, backend: SIMD::Backend::SSE41)
SIMD.max(d32, i32, i32b, backend: SIMD::Backend::SSE41)
SIMD.mul(d32, i32, i32b, backend: SIMD::Backend::SSE41)
SIMD.greater_mask(du16, u16, u16, backend: SIMD::Backend::AVX2)
SIMD.clamp(d32, i32, lo, hi, backend: SIMD::Backend::AVX2)
SIMD.rotate_left(du32, u32, 5_u32, backend: SIMD::Backend::AVX2)
SIMD.not_equal_mask(d8, u8, u8b, backend: SIMD::Backend::AVX2)
SIMD.less_equal_mask(d8, u8, u8b, backend: SIMD::Backend::AVX2)
puts d8[0], d16[0], d32[0], du16[0], du32[0]
