# Spike (docs/TRIAGE.md P2-B2): one SME `fmopa` f32 gemm kernel, measured against the
# library's NEON gemm (`SIMD::Algebra::Linear.gemm_f32`, `Auto`) and `Scalar`.
#
# Not part of the library. It needs a CPU with FEAT_SME and, like the library
# on AArch64, a Crystal built on LLVM 16 or later (src/SIMD/core.cr); on macOS
# that is Homebrew's (1.22.1, LLVM 23.1.4, which needs
# MACOSX_DEPLOYMENT_TARGET=26.0 to link on this Mac):
#
#   SIMD_DISABLE_FEATURES=sme crystal run --release tools/probes/SME/GEMM-float32-spike.cr
#
# The library now runs gemm on SME itself (`src/SIMD/backends/ARM/SME/`), so
# `Auto` takes SME at these sizes: mask it, as above, to compare the spike's
# kernel with NEON's.
#
# The kernel computes C = A * B (alpha 1, beta 0) for row-major A (m x k),
# B (k x n) and C (m x n), with m a multiple of 16 and n a multiple of 64. For
# each 16-row panel it packs A's columns (16 floats per k), then, inside one
# smstart/smstop, accumulates each 16 x 64 block of C in the four f32 ZA tiles:
# per k, one load of the packed A column, four loads of B's row and four
# `fmopa` outer products (16 x 16 each). It then stores the tiles row by row.
# NEON is illegal in streaming mode on the M5 Pro (no FEAT_SME_FA64), so all
# streaming code stays inside one asm block. `smstart` and `smstop` zero every
# Z and P register, so the block clobbers all of them: with only the five it
# uses listed, floats the compiler kept in V registers across the call (the
# timing code's) came back as zero.
require "../../../src/SIMD/algebra/linear"

lib LibC
  fun sysctlbyname(name : UInt8*, oldp : Void*, oldlenp : LibC::SizeT*, newp : Void*, newlen : LibC::SizeT) : Int32
end

module Probe::SME
  def self.sysctl(name : String) : Int64
    value = 0_i64
    len = LibC::SizeT.new(8)
    LibC.sysctlbyname(name, pointerof(value).as(Void*), pointerof(len), Pointer(Void).null, 0) == 0 ? value : -1_i64
  end

  @[TargetFeature("+sme")]
  def self.svl_bytes : Int64
    bytes = 0_i64
    asm("rdsvl $0, #1" : "=r"(bytes))
    bytes
  end

  # One 16-row panel: `at` holds A's 16 rows transposed (16 floats per k),
  # `b` and `c` point at column 0 of B and of the panel's first row of C.
  @[TargetFeature("+sme")]
  def self.panel(at : Pointer(Float32), b : Pointer(Float32), c : Pointer(Float32), k : Int64, n : Int64) : Nil
    row_bytes = n * 4
    asm("smstart
         ptrue p0.s
         mov x9, $1
         mov x15, $2
         mov x16, #0
         mov x14, #16
         mov x6, #32
         mov x7, #48
         10:
         zero {za}
         mov x10, $0
         mov x11, x9
         mov x17, $3
         1:
         ld1w {z0.s}, p0/z, [x10]
         ld1w {z1.s}, p0/z, [x11]
         ld1w {z2.s}, p0/z, [x11, #1, mul vl]
         ld1w {z3.s}, p0/z, [x11, #2, mul vl]
         ld1w {z4.s}, p0/z, [x11, #3, mul vl]
         fmopa za0.s, p0/m, p0/m, z0.s, z1.s
         fmopa za1.s, p0/m, p0/m, z0.s, z2.s
         fmopa za2.s, p0/m, p0/m, z0.s, z3.s
         fmopa za3.s, p0/m, p0/m, z0.s, z4.s
         add x10, x10, #64
         add x11, x11, $4
         subs x17, x17, #1
         b.ne 1b
         mov w12, #0
         mov x13, x15
         2:
         st1w {za0h.s[w12, 0]}, p0, [x13]
         st1w {za1h.s[w12, 0]}, p0, [x13, x14, lsl #2]
         st1w {za2h.s[w12, 0]}, p0, [x13, x6, lsl #2]
         st1w {za3h.s[w12, 0]}, p0, [x13, x7, lsl #2]
         add x13, x13, $4
         add w12, w12, #1
         cmp w12, #16
         b.lt 2b
         add x9, x9, #256
         add x15, x15, #256
         add x16, x16, #64
         cmp x16, $5
         b.lt 10b
         smstop"
            :: "r"(at), "r"(b), "r"(c), "r"(k), "r"(row_bytes), "r"(n)
            : "x6", "x7", "x9", "x10", "x11", "x12", "x13", "x14", "x15", "x16", "x17",
              "z0", "z1", "z2", "z3", "z4", "z5", "z6", "z7", "z8", "z9", "z10", "z11", "z12", "z13", "z14", "z15", "z16", "z17", "z18", "z19", "z20", "z21", "z22", "z23", "z24", "z25", "z26", "z27", "z28", "z29", "z30", "z31",
              "p0", "p1", "p2", "p3", "p4", "p5", "p6", "p7", "p8", "p9", "p10", "p11", "p12", "p13", "p14", "p15",
              "za", "cc", "memory" : "volatile")
  end

  def self.gemm(c : Slice(Float32), a : Slice(Float32), b : Slice(Float32), m : Int32, n : Int32, k : Int32, at : Slice(Float32)) : Nil
    raise ArgumentError.new("spike shape: m % 16 and n % 64 must be 0") unless m % 16 == 0 && n % 64 == 0 && k > 0
    i = 0
    while i < m
      p = 0
      while p < k
        r = 0
        while r < 16
          at[p * 16 + r] = a[(i + r) * k + p]
          r += 1
        end
        p += 1
      end
      panel(at.to_unsafe, b.to_unsafe, c.to_unsafe + i.to_i64 * n, k.to_i64, n.to_i64)
      i += 16
    end
  end
end

def median_ns(iters : Int32, &block : -> Nil) : Float64
  2.times { block.call }
  samples = Array(Float64).new
  7.times do
    t = Time.instant
    iters.times { block.call }
    samples << (Time.instant - t).total_nanoseconds / iters
  end
  samples.sort![samples.size // 2]
end

puts "FEAT_SME=#{Probe::SME.sysctl("hw.optional.arm.FEAT_SME")} FEAT_SME2=#{Probe::SME.sysctl("hw.optional.arm.FEAT_SME2")} SVL=#{Probe::SME.svl_bytes} bytes"
abort "this spike needs a 64-byte streaming vector length" unless Probe::SME.svl_bytes == 64

puts "size | Scalar | NEON (Auto) | SME | NEON GFLOP/s | SME GFLOP/s | SME / NEON | max rel err"
[64, 128, 256, 512, 1024].each do |size|
  m = n = k = size
  a = Slice(Float32).new(m * k) { |i| ((i &* 37 &+ 11) % 97).to_f32 / 97.0_f32 - 0.5_f32 }
  b = Slice(Float32).new(k * n) { |i| ((i &* 53 &+ 7) % 89).to_f32 / 89.0_f32 - 0.5_f32 }
  want = Slice(Float32).new(m * n, 0.0_f32)
  got = Slice(Float32).new(m * n, 0.0_f32)
  neon = Slice(Float32).new(m * n, 0.0_f32)
  at = Slice(Float32).new(k * 16, 0.0_f32)
  SIMD::Algebra::Linear.gemm_f32(want, a, b, m, n, k, backend: SIMD::Backend::Scalar)
  Probe::SME.gemm(got, a, b, m, n, k, at)
  err = 0.0
  (m * n).times do |i|
    denom = Math.max(want[i].abs.to_f64, 1.0)
    err = Math.max(err, (got[i] - want[i]).abs.to_f64 / denom)
  end
  iters = size <= 128 ? 200 : (size <= 256 ? 30 : (size <= 512 ? 5 : 1))
  scalar_ns = size <= 512 ? median_ns(Math.max(iters // 4, 1)) { SIMD::Algebra::Linear.gemm_f32(want, a, b, m, n, k, backend: SIMD::Backend::Scalar) } : Float64::NAN
  neon_ns = median_ns(iters) { SIMD::Algebra::Linear.gemm_f32(neon, a, b, m, n, k) }
  sme_ns = median_ns(iters) { Probe::SME.gemm(got, a, b, m, n, k, at) }
  flops = 2.0 * m * n * k
  printf("%4d | %.0f | %.0f | %.0f | %.1f | %.1f | %.3f | %.2e\n", size, scalar_ns, neon_ns, sme_ns, flops / neon_ns, flops / sme_ns, sme_ns / neon_ns, err)
end
