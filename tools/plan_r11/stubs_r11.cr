# Round 9 (X9.2): how an unattributed @[NoInline] stub reaches today's
# Slice-taking SSE2 kernels and the clamp composition, against how the
# public dispatchers reach the same kernels in the same build.
# Cross-compile for x86_64-unknown-linux-gnu with --release --emit asm and
# read with plan_r10/scan_r10.py (names: stub_, SIMD::add, SIMD::min,
# SIMD::equal_mask, SIMD::clamp).
require "simd"

@[NoInline]
def stub_sse2_add_f32(d : Slice(Float32), a : Slice(Float32), b : Slice(Float32)) : Nil
  SIMD::X86::SSE2.add(d, a, b)
end

@[NoInline]
def stub_sse2_add_u8(d : Slice(UInt8), a : Slice(UInt8), b : Slice(UInt8)) : Nil
  SIMD::X86::SSE2.add(d, a, b)
end

@[NoInline]
def stub_sse2_min_u8(d : Slice(UInt8), a : Slice(UInt8), b : Slice(UInt8)) : Nil
  SIMD::X86::SSE2.min(d, a, b)
end

@[NoInline]
def stub_sse2_equal_u8(d : Slice(UInt8), a : Slice(UInt8), b : Slice(UInt8)) : Nil
  SIMD::X86::SSE2.equal_mask(d, a, b)
end

@[NoInline]
def stub_sse2_clamp_u8(d : Slice(UInt8), v : Slice(UInt8), l : Slice(UInt8), h : Slice(UInt8)) : Nil
  invalid = SIMD::X86::SSE2.first_invalid_clamp_bound(l, h)
  raise ArgumentError.new("bad bound at #{invalid}") unless invalid.nil?
  SIMD::X86::SSE2.clamp(d, v, l, h)
end

@[NoInline]
def stub_avx2_clamp_u8(d : Slice(UInt8), v : Slice(UInt8), l : Slice(UInt8), h : Slice(UInt8)) : Nil
  invalid = SIMD::X86::AVX2.first_invalid_clamp_bound(l, h)
  raise ArgumentError.new("bad bound at #{invalid}") unless invalid.nil?
  SIMD::X86::AVX2.clamp(d, v, l, h)
end

n = ARGV.size + 64
f = Slice(Float32).new(n) { |i| i.to_f32 }
fd = Slice(Float32).new(n)
u = Slice(UInt8).new(n) { |i| i.to_u8! }
ud = Slice(UInt8).new(n)
lo = Slice(UInt8).new(n, 10_u8)
hi = Slice(UInt8).new(n, 200_u8)

stub_sse2_add_f32(fd, f, f)
stub_sse2_add_u8(ud, u, u)
stub_sse2_min_u8(ud, u, u)
stub_sse2_equal_u8(ud, u, u)
stub_sse2_clamp_u8(ud, u, lo, hi)
stub_avx2_clamp_u8(ud, u, lo, hi)
SIMD.add(fd, f, f)
SIMD.add(ud, u, u)
SIMD.min(ud, u, u)
SIMD.equal_mask(ud, u, u)
SIMD.clamp(ud, u, lo, hi)
puts fd[1], ud[1]
