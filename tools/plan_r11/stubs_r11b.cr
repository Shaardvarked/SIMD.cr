# Round 9 (X9.2), second program: SIMD.add(Float32) called from two
# sites, so LLVM keeps the dispatcher as its own function. Does it inline
# SSE2.add there? Compare with stubs_r11.cr, where the dispatcher was
# inlined into main and called SSE2.add out of line.
require "simd"

n = ARGV.size + 64
f = Slice(Float32).new(n) { |i| i.to_f32 }
fd = Slice(Float32).new(n)
SIMD.add(fd, f, f)
k = 0
while k < ARGV.size + 3
  SIMD.add(fd, fd, f)
  k += 1
end
SIMD.add(f, fd, f)
puts fd[1], f[1]
