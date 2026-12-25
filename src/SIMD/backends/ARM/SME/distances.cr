# AArch64 SME2 kernels for `SIMD.dot_f32` and `SIMD.dot_f64`: an extension
# of NEON's tier, as the SME2 quant kernels are (src/SIMD/backends/ARM/SME/quantization.cr),
# requiring available ZA, SME2 and, for Float64, SME_F64F64. The loads
# that streaming mode issues to the SME unit read several times as fast as
# NEON's on the M5 Pro, and a dot product does little but load.
#
# Each kernel loads four vectors of `a` and of `b` a step and accumulates
# their products with `fmla` into one of eight ZA vector groups in turn, so
# consecutive steps do not wait on the same accumulators, then runs one
# predicated step at a time for the rest: `whilelt` covers the last elements,
# so loads touch the inputs' own bytes only and the lanes past the end add
# zero. The end adds up the groups' vectors (at a 128-bit streaming vector
# length groups 4 to 7 are groups 0 to 3 again, so only those are read) and
# reduces them with `faddv`. The sums add in another order than NEON's, so
# the results can differ from NEON's in the last bits.
#
# Streaming mode: NEON instructions are illegal in it on CPUs without
# FEAT_SME_FA64 (the Apple M4 and M5), so everything between `smstart` and
# `smstop` is SME or streaming SVE, inside one asm block. `smstart` and
# `smstop` zero every Z and P register, so each block clobbers all of them.

# :nodoc:
module SIMD::ARM::SME::Distances
  @[TargetFeature("+sme2")]
  def self.dot_f32(a : Pointer(Float32), b : Pointer(Float32), len : Int64) : Float32
    bits = 0_u32
    asm("smstart
         ptrue pn8.s
         zero {za}
         mov x9, #0
         mov w8, #0
         cntw x11, all, mul #4
         lsl x12, x11, #3
         cntw x13
         10:
         add x10, x9, x12
         cmp x10, $3
         b.gt 20f
         ld1w {z0.s - z3.s}, pn8/z, [$1, x9, lsl #2]
         ld1w {z4.s - z7.s}, pn8/z, [$2, x9, lsl #2]
         fmla za.s[w8, 0, vgx4], {z0.s - z3.s}, {z4.s - z7.s}
         add x9, x9, x11
         ld1w {z8.s - z11.s}, pn8/z, [$1, x9, lsl #2]
         ld1w {z12.s - z15.s}, pn8/z, [$2, x9, lsl #2]
         fmla za.s[w8, 1, vgx4], {z8.s - z11.s}, {z12.s - z15.s}
         add x9, x9, x11
         ld1w {z0.s - z3.s}, pn8/z, [$1, x9, lsl #2]
         ld1w {z4.s - z7.s}, pn8/z, [$2, x9, lsl #2]
         fmla za.s[w8, 2, vgx4], {z0.s - z3.s}, {z4.s - z7.s}
         add x9, x9, x11
         ld1w {z8.s - z11.s}, pn8/z, [$1, x9, lsl #2]
         ld1w {z12.s - z15.s}, pn8/z, [$2, x9, lsl #2]
         fmla za.s[w8, 3, vgx4], {z8.s - z11.s}, {z12.s - z15.s}
         add x9, x9, x11
         ld1w {z0.s - z3.s}, pn8/z, [$1, x9, lsl #2]
         ld1w {z4.s - z7.s}, pn8/z, [$2, x9, lsl #2]
         fmla za.s[w8, 4, vgx4], {z0.s - z3.s}, {z4.s - z7.s}
         add x9, x9, x11
         ld1w {z8.s - z11.s}, pn8/z, [$1, x9, lsl #2]
         ld1w {z12.s - z15.s}, pn8/z, [$2, x9, lsl #2]
         fmla za.s[w8, 5, vgx4], {z8.s - z11.s}, {z12.s - z15.s}
         add x9, x9, x11
         ld1w {z0.s - z3.s}, pn8/z, [$1, x9, lsl #2]
         ld1w {z4.s - z7.s}, pn8/z, [$2, x9, lsl #2]
         fmla za.s[w8, 6, vgx4], {z0.s - z3.s}, {z4.s - z7.s}
         add x9, x9, x11
         ld1w {z8.s - z11.s}, pn8/z, [$1, x9, lsl #2]
         ld1w {z12.s - z15.s}, pn8/z, [$2, x9, lsl #2]
         fmla za.s[w8, 7, vgx4], {z8.s - z11.s}, {z12.s - z15.s}
         add x9, x9, x11
         b 10b
         20:
         cmp x9, $3
         b.ge 40f
         whilelt pn9.s, x9, $3, vlx4
         ld1w {z0.s - z3.s}, pn9/z, [$1, x9, lsl #2]
         ld1w {z4.s - z7.s}, pn9/z, [$2, x9, lsl #2]
         fmla za.s[w8, 0, vgx4], {z0.s - z3.s}, {z4.s - z7.s}
         add x9, x9, x11
         b 20b
         40:
         mova {z24.d - z27.d}, za.d[w8, 0, vgx4]
         mova {z0.d - z3.d}, za.d[w8, 1, vgx4]
         fadd z24.s, z24.s, z0.s
         fadd z25.s, z25.s, z1.s
         fadd z26.s, z26.s, z2.s
         fadd z27.s, z27.s, z3.s
         mova {z0.d - z3.d}, za.d[w8, 2, vgx4]
         fadd z24.s, z24.s, z0.s
         fadd z25.s, z25.s, z1.s
         fadd z26.s, z26.s, z2.s
         fadd z27.s, z27.s, z3.s
         mova {z0.d - z3.d}, za.d[w8, 3, vgx4]
         fadd z24.s, z24.s, z0.s
         fadd z25.s, z25.s, z1.s
         fadd z26.s, z26.s, z2.s
         fadd z27.s, z27.s, z3.s
         cmp x13, #8
         b.lt 50f
         mova {z0.d - z3.d}, za.d[w8, 4, vgx4]
         fadd z24.s, z24.s, z0.s
         fadd z25.s, z25.s, z1.s
         fadd z26.s, z26.s, z2.s
         fadd z27.s, z27.s, z3.s
         mova {z0.d - z3.d}, za.d[w8, 5, vgx4]
         fadd z24.s, z24.s, z0.s
         fadd z25.s, z25.s, z1.s
         fadd z26.s, z26.s, z2.s
         fadd z27.s, z27.s, z3.s
         mova {z0.d - z3.d}, za.d[w8, 6, vgx4]
         fadd z24.s, z24.s, z0.s
         fadd z25.s, z25.s, z1.s
         fadd z26.s, z26.s, z2.s
         fadd z27.s, z27.s, z3.s
         mova {z0.d - z3.d}, za.d[w8, 7, vgx4]
         fadd z24.s, z24.s, z0.s
         fadd z25.s, z25.s, z1.s
         fadd z26.s, z26.s, z2.s
         fadd z27.s, z27.s, z3.s
         50:
         fadd z24.s, z24.s, z25.s
         fadd z26.s, z26.s, z27.s
         fadd z24.s, z24.s, z26.s
         ptrue p1.s
         faddv s0, p1, z24.s
         fmov ${0:w}, s0
         smstop"
            : "=r"(bits)
            : "r"(a), "r"(b), "r"(len)
            : "x8", "x9", "x10", "x11", "x12", "x13",
              "z0", "z1", "z2", "z3", "z4", "z5", "z6", "z7", "z8", "z9", "z10", "z11", "z12", "z13", "z14", "z15", "z16", "z17", "z18", "z19", "z20", "z21", "z22", "z23", "z24", "z25", "z26", "z27", "z28", "z29", "z30", "z31",
              "p0", "p1", "p2", "p3", "p4", "p5", "p6", "p7", "p8", "p9", "p10", "p11", "p12", "p13", "p14", "p15",
              "za", "cc", "memory" : "volatile")
    bits.unsafe_as(Float32)
  end

  @[TargetFeature("+sme2,+sme-f64f64")]
  def self.dot_f64(a : Pointer(Float64), b : Pointer(Float64), len : Int64) : Float64
    bits = 0_u64
    asm("smstart
         ptrue pn8.d
         zero {za}
         mov x9, #0
         mov w8, #0
         cntd x11, all, mul #4
         lsl x12, x11, #3
         cntw x13
         10:
         add x10, x9, x12
         cmp x10, $3
         b.gt 20f
         ld1d {z0.d - z3.d}, pn8/z, [$1, x9, lsl #3]
         ld1d {z4.d - z7.d}, pn8/z, [$2, x9, lsl #3]
         fmla za.d[w8, 0, vgx4], {z0.d - z3.d}, {z4.d - z7.d}
         add x9, x9, x11
         ld1d {z8.d - z11.d}, pn8/z, [$1, x9, lsl #3]
         ld1d {z12.d - z15.d}, pn8/z, [$2, x9, lsl #3]
         fmla za.d[w8, 1, vgx4], {z8.d - z11.d}, {z12.d - z15.d}
         add x9, x9, x11
         ld1d {z0.d - z3.d}, pn8/z, [$1, x9, lsl #3]
         ld1d {z4.d - z7.d}, pn8/z, [$2, x9, lsl #3]
         fmla za.d[w8, 2, vgx4], {z0.d - z3.d}, {z4.d - z7.d}
         add x9, x9, x11
         ld1d {z8.d - z11.d}, pn8/z, [$1, x9, lsl #3]
         ld1d {z12.d - z15.d}, pn8/z, [$2, x9, lsl #3]
         fmla za.d[w8, 3, vgx4], {z8.d - z11.d}, {z12.d - z15.d}
         add x9, x9, x11
         ld1d {z0.d - z3.d}, pn8/z, [$1, x9, lsl #3]
         ld1d {z4.d - z7.d}, pn8/z, [$2, x9, lsl #3]
         fmla za.d[w8, 4, vgx4], {z0.d - z3.d}, {z4.d - z7.d}
         add x9, x9, x11
         ld1d {z8.d - z11.d}, pn8/z, [$1, x9, lsl #3]
         ld1d {z12.d - z15.d}, pn8/z, [$2, x9, lsl #3]
         fmla za.d[w8, 5, vgx4], {z8.d - z11.d}, {z12.d - z15.d}
         add x9, x9, x11
         ld1d {z0.d - z3.d}, pn8/z, [$1, x9, lsl #3]
         ld1d {z4.d - z7.d}, pn8/z, [$2, x9, lsl #3]
         fmla za.d[w8, 6, vgx4], {z0.d - z3.d}, {z4.d - z7.d}
         add x9, x9, x11
         ld1d {z8.d - z11.d}, pn8/z, [$1, x9, lsl #3]
         ld1d {z12.d - z15.d}, pn8/z, [$2, x9, lsl #3]
         fmla za.d[w8, 7, vgx4], {z8.d - z11.d}, {z12.d - z15.d}
         add x9, x9, x11
         b 10b
         20:
         cmp x9, $3
         b.ge 40f
         whilelt pn9.d, x9, $3, vlx4
         ld1d {z0.d - z3.d}, pn9/z, [$1, x9, lsl #3]
         ld1d {z4.d - z7.d}, pn9/z, [$2, x9, lsl #3]
         fmla za.d[w8, 0, vgx4], {z0.d - z3.d}, {z4.d - z7.d}
         add x9, x9, x11
         b 20b
         40:
         mova {z24.d - z27.d}, za.d[w8, 0, vgx4]
         mova {z0.d - z3.d}, za.d[w8, 1, vgx4]
         fadd z24.d, z24.d, z0.d
         fadd z25.d, z25.d, z1.d
         fadd z26.d, z26.d, z2.d
         fadd z27.d, z27.d, z3.d
         mova {z0.d - z3.d}, za.d[w8, 2, vgx4]
         fadd z24.d, z24.d, z0.d
         fadd z25.d, z25.d, z1.d
         fadd z26.d, z26.d, z2.d
         fadd z27.d, z27.d, z3.d
         mova {z0.d - z3.d}, za.d[w8, 3, vgx4]
         fadd z24.d, z24.d, z0.d
         fadd z25.d, z25.d, z1.d
         fadd z26.d, z26.d, z2.d
         fadd z27.d, z27.d, z3.d
         cmp x13, #8
         b.lt 50f
         mova {z0.d - z3.d}, za.d[w8, 4, vgx4]
         fadd z24.d, z24.d, z0.d
         fadd z25.d, z25.d, z1.d
         fadd z26.d, z26.d, z2.d
         fadd z27.d, z27.d, z3.d
         mova {z0.d - z3.d}, za.d[w8, 5, vgx4]
         fadd z24.d, z24.d, z0.d
         fadd z25.d, z25.d, z1.d
         fadd z26.d, z26.d, z2.d
         fadd z27.d, z27.d, z3.d
         mova {z0.d - z3.d}, za.d[w8, 6, vgx4]
         fadd z24.d, z24.d, z0.d
         fadd z25.d, z25.d, z1.d
         fadd z26.d, z26.d, z2.d
         fadd z27.d, z27.d, z3.d
         mova {z0.d - z3.d}, za.d[w8, 7, vgx4]
         fadd z24.d, z24.d, z0.d
         fadd z25.d, z25.d, z1.d
         fadd z26.d, z26.d, z2.d
         fadd z27.d, z27.d, z3.d
         50:
         fadd z24.d, z24.d, z25.d
         fadd z26.d, z26.d, z27.d
         fadd z24.d, z24.d, z26.d
         ptrue p1.d
         faddv d0, p1, z24.d
         fmov $0, d0
         smstop"
            : "=r"(bits)
            : "r"(a), "r"(b), "r"(len)
            : "x8", "x9", "x10", "x11", "x12", "x13",
              "z0", "z1", "z2", "z3", "z4", "z5", "z6", "z7", "z8", "z9", "z10", "z11", "z12", "z13", "z14", "z15", "z16", "z17", "z18", "z19", "z20", "z21", "z22", "z23", "z24", "z25", "z26", "z27", "z28", "z29", "z30", "z31",
              "p0", "p1", "p2", "p3", "p4", "p5", "p6", "p7", "p8", "p9", "p10", "p11", "p12", "p13", "p14", "p15",
              "za", "cc", "memory" : "volatile")
    bits.unsafe_as(Float64)
  end
end
