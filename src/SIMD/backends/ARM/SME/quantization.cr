# AArch64 SME2 kernels for `SIMD::Quantization.gemv_u8_i8_i32`, `dot_u8_i8` and
# `dot_i8_i8` (docs/TRIAGE.md P2-B2): an extension of NEON's tier, as
# DotProd and I8MM are (docs/PLAN.md D4). They require SME2 and available ZA.
# Streaming-mode loads, which the SME unit issues, read several times as
# fast as NEON's on the M5 Pro, and these kernels do little but load.
#
# Each gemv kernel runs whole passes of rows inside one `smstart`/`smstop`,
# with every partial sum kept in ZA: SME2's `usdot` into ZA vector groups
# accumulates 32-bit lanes of row x column dot products, and at the end of a
# pass the sums of each 32-bit tile's vertical slices give the rows' totals,
# so nothing moves out of the SME unit row by row. Each `mova` moves four
# vertical slices into registers that two accumulators then add up: on the M5
# Pro the whole gemv ran 1.2-1.8x as fast that way as with one `mova` per
# slice and pairwise adds into the moved registers.
#
# L is the streaming vector length in 32-bit lanes (16 on the M5 Pro): ZA has
# 4L vectors, vector v is horizontal slice v / 4 of tile v % 4, and the
# vector group `za.s[w8, t, vgx4]` with w8 = 4q is vectors 4q + t + iL
# (i = 0..3), slices q + iL/4 of tile t.
#
# - `gemv_four_rows`: 4L rows a pass, one vector of k a step. Each `usdot`
#   takes one vector from each of four rows against one vector of x, so the
#   group for q and t holds rows tL + q + iL/4: slice s of tile t is row
#   tL + s, and the sum of tile t's vertical slices is y[tL, L], one store.
# - `gemv_four_vectors`: L rows a pass, four vectors (one contiguous load) of
#   each row a step against four of x. The group for q and t holds one row,
#   tL/4 + q, whose four partial sums land in lanes q + iL/4 of tile t's
#   vertical sum; two rotations fold them into lane q, and the first L/4
#   lanes are y[tL/4, L/4].
#
# Vector-length agnostic: `cntw` gives L, and `whilelt` predicates cover the
# last step of k, so loads touch the rows' and x's own bytes only and the
# lanes past k add zero. The rows past the last whole pass are left to the
# NEON kernels. Every sum wraps at 32 bits, as NEON's do, so the results
# match them exactly.
#
# Streaming mode: NEON instructions are illegal in it on CPUs without
# FEAT_SME_FA64 (the Apple M4 and M5), so everything between `smstart` and
# `smstop` is SME or streaming SVE, inside one asm block. `smstart` and
# `smstop` zero every Z and P register, so each block clobbers all of them.
#
# params: [0] y at the first row, [1] A at the first row (advanced a pass
# at a time), [2] x, [3] passes (at least 1), [4] k (at least 1), [5] steps
# of k (k rounded up to a step, over the step).

# :nodoc:
module SIMD::ARM::SME::Quantization
  # Registers: x9 the group's first row at the step's column; x5, x6, x7 one,
  # two and three L/4 rows; x3 L rows, the next tile's group; x4 a pass;
  # x22 the column, x25 k; w8 4q.
  @[TargetFeature("+sme2")]
  def self.gemv_four_rows(params : Pointer(UInt64)) : Nil
    asm("ldr x15, [$0]
         ldr x10, [$0, #24]
         ldr x25, [$0, #32]
         ldr x26, [$0, #40]
         smstart
         ptrue p0.b
         cntw x2
         lsr x2, x2, #2
         mul x5, x2, x25
         add x6, x5, x5
         add x7, x6, x5
         lsl x3, x5, #2
         lsl x4, x5, #4
         10:
         zero {za}
         ldr x24, [$0, #8]
         add x13, x24, x4
         str x13, [$0, #8]
         ldr x21, [$0, #16]
         mov x22, #0
         mov x23, x26
         20:
         whilelt p1.b, x22, x25
         ld1b {z7.b}, p1/z, [x21, x22]
         add x9, x24, x22
         mov w8, #0
         mov x27, x2
         30:
         add x12, x9, x3
         add x13, x12, x3
         add x14, x13, x3
         ld1b {z0.b}, p1/z, [x9]
         ld1b {z1.b}, p1/z, [x9, x5]
         ld1b {z2.b}, p1/z, [x9, x6]
         ld1b {z3.b}, p1/z, [x9, x7]
         usdot za.s[w8, 0, vgx4], {z0.b - z3.b}, z7.b
         ld1b {z8.b}, p1/z, [x12]
         ld1b {z9.b}, p1/z, [x12, x5]
         ld1b {z10.b}, p1/z, [x12, x6]
         ld1b {z11.b}, p1/z, [x12, x7]
         usdot za.s[w8, 1, vgx4], {z8.b - z11.b}, z7.b
         ld1b {z12.b}, p1/z, [x13]
         ld1b {z13.b}, p1/z, [x13, x5]
         ld1b {z14.b}, p1/z, [x13, x6]
         ld1b {z15.b}, p1/z, [x13, x7]
         usdot za.s[w8, 2, vgx4], {z12.b - z15.b}, z7.b
         ld1b {z16.b}, p1/z, [x14]
         ld1b {z17.b}, p1/z, [x14, x5]
         ld1b {z18.b}, p1/z, [x14, x6]
         ld1b {z19.b}, p1/z, [x14, x7]
         usdot za.s[w8, 3, vgx4], {z16.b - z19.b}, z7.b
         add w8, w8, #4
         add x9, x9, x25
         subs x27, x27, #1
         b.ne 30b
         incb x22
         subs x23, x23, #1
         b.ne 20b
         mov z28.s, #0
         mov z29.s, #0
         mov w12, #0
         mov x27, x2
         40:
         mova {z0.s - z3.s}, za0v.s[w12, 0:3]
         add z28.s, z28.s, z0.s
         add z29.s, z29.s, z1.s
         add z28.s, z28.s, z2.s
         add z29.s, z29.s, z3.s
         add w12, w12, #4
         subs x27, x27, #1
         b.ne 40b
         add z28.s, z28.s, z29.s
         st1w {z28.s}, p0, [x15]
         addvl x15, x15, #1
         mov z28.s, #0
         mov z29.s, #0
         mov w12, #0
         mov x27, x2
         40:
         mova {z0.s - z3.s}, za1v.s[w12, 0:3]
         add z28.s, z28.s, z0.s
         add z29.s, z29.s, z1.s
         add z28.s, z28.s, z2.s
         add z29.s, z29.s, z3.s
         add w12, w12, #4
         subs x27, x27, #1
         b.ne 40b
         add z28.s, z28.s, z29.s
         st1w {z28.s}, p0, [x15]
         addvl x15, x15, #1
         mov z28.s, #0
         mov z29.s, #0
         mov w12, #0
         mov x27, x2
         40:
         mova {z0.s - z3.s}, za2v.s[w12, 0:3]
         add z28.s, z28.s, z0.s
         add z29.s, z29.s, z1.s
         add z28.s, z28.s, z2.s
         add z29.s, z29.s, z3.s
         add w12, w12, #4
         subs x27, x27, #1
         b.ne 40b
         add z28.s, z28.s, z29.s
         st1w {z28.s}, p0, [x15]
         addvl x15, x15, #1
         mov z28.s, #0
         mov z29.s, #0
         mov w12, #0
         mov x27, x2
         40:
         mova {z0.s - z3.s}, za3v.s[w12, 0:3]
         add z28.s, z28.s, z0.s
         add z29.s, z29.s, z1.s
         add z28.s, z28.s, z2.s
         add z29.s, z29.s, z3.s
         add w12, w12, #4
         subs x27, x27, #1
         b.ne 40b
         add z28.s, z28.s, z29.s
         st1w {z28.s}, p0, [x15]
         addvl x15, x15, #1
         subs x10, x10, #1
         b.ne 10b
         smstop"
            :: "r"(params)
            : "x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7", "x8", "x9", "x10", "x12", "x13", "x14", "x15", "x21", "x22", "x23", "x24", "x25", "x26", "x27",
              "z0", "z1", "z2", "z3", "z4", "z5", "z6", "z7", "z8", "z9", "z10", "z11", "z12", "z13", "z14", "z15", "z16", "z17", "z18", "z19", "z20", "z21", "z22", "z23", "z24", "z25", "z26", "z27", "z28", "z29", "z30", "z31",
              "p0", "p1", "p2", "p3", "p4", "p5", "p6", "p7", "p8", "p9", "p10", "p11", "p12", "p13", "p14", "p15",
              "za", "cc", "memory" : "volatile")
  end

  # As `gemv_four_rows`, with x4 a pass of L rows and x3 L (bytes of y a
  # tile stores). p4 and p5 hold the lanes from L/2 and from L/4, which
  # `splice` rotates to the front; p7 the first L/4, which are stored.
  @[TargetFeature("+sme2")]
  def self.gemv_four_vectors(params : Pointer(UInt64)) : Nil
    asm("ldr x15, [$0]
         ldr x10, [$0, #24]
         ldr x25, [$0, #32]
         ldr x26, [$0, #40]
         smstart
         ptrue p0.b
         ptrue p6.s
         cntw x3
         lsr x0, x3, #1
         lsr x2, x3, #2
         whilelo p4.s, xzr, x0
         bic p4.b, p6/z, p6.b, p4.b
         whilelo p7.s, xzr, x2
         bic p5.b, p6/z, p6.b, p7.b
         mul x5, x2, x25
         add x6, x5, x5
         add x7, x6, x5
         lsl x4, x5, #2
         10:
         zero {za}
         ldr x24, [$0, #8]
         add x13, x24, x4
         str x13, [$0, #8]
         ldr x21, [$0, #16]
         mov x22, #0
         mov x23, x26
         20:
         whilelt pn8.b, x22, x25, vlx4
         ld1b {z4.b - z7.b}, pn8/z, [x21, x22]
         add x9, x24, x22
         mov w8, #0
         mov x27, x2
         30:
         ld1b {z0.b - z3.b}, pn8/z, [x9]
         usdot za.s[w8, 0, vgx4], {z0.b - z3.b}, {z4.b - z7.b}
         ld1b {z8.b - z11.b}, pn8/z, [x9, x5]
         usdot za.s[w8, 1, vgx4], {z8.b - z11.b}, {z4.b - z7.b}
         ld1b {z12.b - z15.b}, pn8/z, [x9, x6]
         usdot za.s[w8, 2, vgx4], {z12.b - z15.b}, {z4.b - z7.b}
         ld1b {z16.b - z19.b}, pn8/z, [x9, x7]
         usdot za.s[w8, 3, vgx4], {z16.b - z19.b}, {z4.b - z7.b}
         add w8, w8, #4
         add x9, x9, x25
         subs x27, x27, #1
         b.ne 30b
         addvl x22, x22, #4
         subs x23, x23, #1
         b.ne 20b
         mov z28.s, #0
         mov z29.s, #0
         mov w12, #0
         mov x27, x2
         40:
         mova {z0.s - z3.s}, za0v.s[w12, 0:3]
         add z28.s, z28.s, z0.s
         add z29.s, z29.s, z1.s
         add z28.s, z28.s, z2.s
         add z29.s, z29.s, z3.s
         add w12, w12, #4
         subs x27, x27, #1
         b.ne 40b
         add z28.s, z28.s, z29.s
         mov z29.d, z28.d
         splice z29.s, p4, z29.s, z28.s
         add z28.s, z28.s, z29.s
         mov z29.d, z28.d
         splice z29.s, p5, z29.s, z28.s
         add z28.s, z28.s, z29.s
         st1w {z28.s}, p7, [x15]
         add x15, x15, x3
         mov z28.s, #0
         mov z29.s, #0
         mov w12, #0
         mov x27, x2
         40:
         mova {z0.s - z3.s}, za1v.s[w12, 0:3]
         add z28.s, z28.s, z0.s
         add z29.s, z29.s, z1.s
         add z28.s, z28.s, z2.s
         add z29.s, z29.s, z3.s
         add w12, w12, #4
         subs x27, x27, #1
         b.ne 40b
         add z28.s, z28.s, z29.s
         mov z29.d, z28.d
         splice z29.s, p4, z29.s, z28.s
         add z28.s, z28.s, z29.s
         mov z29.d, z28.d
         splice z29.s, p5, z29.s, z28.s
         add z28.s, z28.s, z29.s
         st1w {z28.s}, p7, [x15]
         add x15, x15, x3
         mov z28.s, #0
         mov z29.s, #0
         mov w12, #0
         mov x27, x2
         40:
         mova {z0.s - z3.s}, za2v.s[w12, 0:3]
         add z28.s, z28.s, z0.s
         add z29.s, z29.s, z1.s
         add z28.s, z28.s, z2.s
         add z29.s, z29.s, z3.s
         add w12, w12, #4
         subs x27, x27, #1
         b.ne 40b
         add z28.s, z28.s, z29.s
         mov z29.d, z28.d
         splice z29.s, p4, z29.s, z28.s
         add z28.s, z28.s, z29.s
         mov z29.d, z28.d
         splice z29.s, p5, z29.s, z28.s
         add z28.s, z28.s, z29.s
         st1w {z28.s}, p7, [x15]
         add x15, x15, x3
         mov z28.s, #0
         mov z29.s, #0
         mov w12, #0
         mov x27, x2
         40:
         mova {z0.s - z3.s}, za3v.s[w12, 0:3]
         add z28.s, z28.s, z0.s
         add z29.s, z29.s, z1.s
         add z28.s, z28.s, z2.s
         add z29.s, z29.s, z3.s
         add w12, w12, #4
         subs x27, x27, #1
         b.ne 40b
         add z28.s, z28.s, z29.s
         mov z29.d, z28.d
         splice z29.s, p4, z29.s, z28.s
         add z28.s, z28.s, z29.s
         mov z29.d, z28.d
         splice z29.s, p5, z29.s, z28.s
         add z28.s, z28.s, z29.s
         st1w {z28.s}, p7, [x15]
         add x15, x15, x3
         subs x10, x10, #1
         b.ne 10b
         smstop"
            :: "r"(params)
            : "x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7", "x8", "x9", "x10", "x12", "x13", "x14", "x15", "x21", "x22", "x23", "x24", "x25", "x26", "x27",
              "z0", "z1", "z2", "z3", "z4", "z5", "z6", "z7", "z8", "z9", "z10", "z11", "z12", "z13", "z14", "z15", "z16", "z17", "z18", "z19", "z20", "z21", "z22", "z23", "z24", "z25", "z26", "z27", "z28", "z29", "z30", "z31",
              "p0", "p1", "p2", "p3", "p4", "p5", "p6", "p7", "p8", "p9", "p10", "p11", "p12", "p13", "p14", "p15",
              "za", "cc", "memory" : "volatile")
  end

  # The dot products: four vectors of `a` and of `b` a step (`usdot` for
  # UInt8 x Int8, `sdot` for Int8 x Int8) into one of eight ZA vector
  # groups in turn, so consecutive steps do not wait on the same
  # accumulators, then one predicated step at a time for the rest. The end
  # sums the groups' vectors (at a 128-bit streaming vector length groups
  # 4 to 7 are groups 0 to 3 again, so only those are read) and reduces
  # them to one 64-bit sum, whose low 32 bits are the wrapping result.
  @[TargetFeature("+sme2")]
  def self.dot_u8_i8(a : Pointer(UInt8), b : Pointer(Int8), len : Int64) : Int32
    sum = 0_i64
    asm("smstart
         ptrue pn8.b
         zero {za}
         mov x9, #0
         mov w8, #0
         rdsvl x11, #4
         lsl x12, x11, #3
         cntw x13
         10:
         add x10, x9, x12
         cmp x10, $3
         b.gt 20f
         ld1b {z0.b - z3.b}, pn8/z, [$1, x9]
         ld1b {z4.b - z7.b}, pn8/z, [$2, x9]
         usdot za.s[w8, 0, vgx4], {z0.b - z3.b}, {z4.b - z7.b}
         add x9, x9, x11
         ld1b {z8.b - z11.b}, pn8/z, [$1, x9]
         ld1b {z12.b - z15.b}, pn8/z, [$2, x9]
         usdot za.s[w8, 1, vgx4], {z8.b - z11.b}, {z12.b - z15.b}
         add x9, x9, x11
         ld1b {z0.b - z3.b}, pn8/z, [$1, x9]
         ld1b {z4.b - z7.b}, pn8/z, [$2, x9]
         usdot za.s[w8, 2, vgx4], {z0.b - z3.b}, {z4.b - z7.b}
         add x9, x9, x11
         ld1b {z8.b - z11.b}, pn8/z, [$1, x9]
         ld1b {z12.b - z15.b}, pn8/z, [$2, x9]
         usdot za.s[w8, 3, vgx4], {z8.b - z11.b}, {z12.b - z15.b}
         add x9, x9, x11
         ld1b {z0.b - z3.b}, pn8/z, [$1, x9]
         ld1b {z4.b - z7.b}, pn8/z, [$2, x9]
         usdot za.s[w8, 4, vgx4], {z0.b - z3.b}, {z4.b - z7.b}
         add x9, x9, x11
         ld1b {z8.b - z11.b}, pn8/z, [$1, x9]
         ld1b {z12.b - z15.b}, pn8/z, [$2, x9]
         usdot za.s[w8, 5, vgx4], {z8.b - z11.b}, {z12.b - z15.b}
         add x9, x9, x11
         ld1b {z0.b - z3.b}, pn8/z, [$1, x9]
         ld1b {z4.b - z7.b}, pn8/z, [$2, x9]
         usdot za.s[w8, 6, vgx4], {z0.b - z3.b}, {z4.b - z7.b}
         add x9, x9, x11
         ld1b {z8.b - z11.b}, pn8/z, [$1, x9]
         ld1b {z12.b - z15.b}, pn8/z, [$2, x9]
         usdot za.s[w8, 7, vgx4], {z8.b - z11.b}, {z12.b - z15.b}
         add x9, x9, x11
         b 10b
         20:
         cmp x9, $3
         b.ge 40f
         whilelt pn9.b, x9, $3, vlx4
         ld1b {z0.b - z3.b}, pn9/z, [$1, x9]
         ld1b {z4.b - z7.b}, pn9/z, [$2, x9]
         usdot za.s[w8, 0, vgx4], {z0.b - z3.b}, {z4.b - z7.b}
         add x9, x9, x11
         b 20b
         40:
         mov z24.s, #0
         mov z25.s, #0
         mov z26.s, #0
         mov z27.s, #0
         mova {z0.d - z3.d}, za.d[w8, 0, vgx4]
         add z24.s, z24.s, z0.s
         add z25.s, z25.s, z1.s
         add z26.s, z26.s, z2.s
         add z27.s, z27.s, z3.s
         mova {z0.d - z3.d}, za.d[w8, 1, vgx4]
         add z24.s, z24.s, z0.s
         add z25.s, z25.s, z1.s
         add z26.s, z26.s, z2.s
         add z27.s, z27.s, z3.s
         mova {z0.d - z3.d}, za.d[w8, 2, vgx4]
         add z24.s, z24.s, z0.s
         add z25.s, z25.s, z1.s
         add z26.s, z26.s, z2.s
         add z27.s, z27.s, z3.s
         mova {z0.d - z3.d}, za.d[w8, 3, vgx4]
         add z24.s, z24.s, z0.s
         add z25.s, z25.s, z1.s
         add z26.s, z26.s, z2.s
         add z27.s, z27.s, z3.s
         cmp x13, #8
         b.lt 50f
         mova {z0.d - z3.d}, za.d[w8, 4, vgx4]
         add z24.s, z24.s, z0.s
         add z25.s, z25.s, z1.s
         add z26.s, z26.s, z2.s
         add z27.s, z27.s, z3.s
         mova {z0.d - z3.d}, za.d[w8, 5, vgx4]
         add z24.s, z24.s, z0.s
         add z25.s, z25.s, z1.s
         add z26.s, z26.s, z2.s
         add z27.s, z27.s, z3.s
         mova {z0.d - z3.d}, za.d[w8, 6, vgx4]
         add z24.s, z24.s, z0.s
         add z25.s, z25.s, z1.s
         add z26.s, z26.s, z2.s
         add z27.s, z27.s, z3.s
         mova {z0.d - z3.d}, za.d[w8, 7, vgx4]
         add z24.s, z24.s, z0.s
         add z25.s, z25.s, z1.s
         add z26.s, z26.s, z2.s
         add z27.s, z27.s, z3.s
         50:
         add z24.s, z24.s, z25.s
         add z26.s, z26.s, z27.s
         add z24.s, z24.s, z26.s
         ptrue p1.s
         saddv d0, p1, z24.s
         fmov $0, d0
         smstop"
            : "=r"(sum)
            : "r"(a), "r"(b), "r"(len)
            : "x8", "x9", "x10", "x11", "x12", "x13",
              "z0", "z1", "z2", "z3", "z4", "z5", "z6", "z7", "z8", "z9", "z10", "z11", "z12", "z13", "z14", "z15", "z16", "z17", "z18", "z19", "z20", "z21", "z22", "z23", "z24", "z25", "z26", "z27", "z28", "z29", "z30", "z31",
              "p0", "p1", "p2", "p3", "p4", "p5", "p6", "p7", "p8", "p9", "p10", "p11", "p12", "p13", "p14", "p15",
              "za", "cc", "memory" : "volatile")
    sum.to_i32!
  end

  @[TargetFeature("+sme2")]
  def self.dot_i8_i8(a : Pointer(Int8), b : Pointer(Int8), len : Int64) : Int32
    sum = 0_i64
    asm("smstart
         ptrue pn8.b
         zero {za}
         mov x9, #0
         mov w8, #0
         rdsvl x11, #4
         lsl x12, x11, #3
         cntw x13
         10:
         add x10, x9, x12
         cmp x10, $3
         b.gt 20f
         ld1b {z0.b - z3.b}, pn8/z, [$1, x9]
         ld1b {z4.b - z7.b}, pn8/z, [$2, x9]
         sdot za.s[w8, 0, vgx4], {z0.b - z3.b}, {z4.b - z7.b}
         add x9, x9, x11
         ld1b {z8.b - z11.b}, pn8/z, [$1, x9]
         ld1b {z12.b - z15.b}, pn8/z, [$2, x9]
         sdot za.s[w8, 1, vgx4], {z8.b - z11.b}, {z12.b - z15.b}
         add x9, x9, x11
         ld1b {z0.b - z3.b}, pn8/z, [$1, x9]
         ld1b {z4.b - z7.b}, pn8/z, [$2, x9]
         sdot za.s[w8, 2, vgx4], {z0.b - z3.b}, {z4.b - z7.b}
         add x9, x9, x11
         ld1b {z8.b - z11.b}, pn8/z, [$1, x9]
         ld1b {z12.b - z15.b}, pn8/z, [$2, x9]
         sdot za.s[w8, 3, vgx4], {z8.b - z11.b}, {z12.b - z15.b}
         add x9, x9, x11
         ld1b {z0.b - z3.b}, pn8/z, [$1, x9]
         ld1b {z4.b - z7.b}, pn8/z, [$2, x9]
         sdot za.s[w8, 4, vgx4], {z0.b - z3.b}, {z4.b - z7.b}
         add x9, x9, x11
         ld1b {z8.b - z11.b}, pn8/z, [$1, x9]
         ld1b {z12.b - z15.b}, pn8/z, [$2, x9]
         sdot za.s[w8, 5, vgx4], {z8.b - z11.b}, {z12.b - z15.b}
         add x9, x9, x11
         ld1b {z0.b - z3.b}, pn8/z, [$1, x9]
         ld1b {z4.b - z7.b}, pn8/z, [$2, x9]
         sdot za.s[w8, 6, vgx4], {z0.b - z3.b}, {z4.b - z7.b}
         add x9, x9, x11
         ld1b {z8.b - z11.b}, pn8/z, [$1, x9]
         ld1b {z12.b - z15.b}, pn8/z, [$2, x9]
         sdot za.s[w8, 7, vgx4], {z8.b - z11.b}, {z12.b - z15.b}
         add x9, x9, x11
         b 10b
         20:
         cmp x9, $3
         b.ge 40f
         whilelt pn9.b, x9, $3, vlx4
         ld1b {z0.b - z3.b}, pn9/z, [$1, x9]
         ld1b {z4.b - z7.b}, pn9/z, [$2, x9]
         sdot za.s[w8, 0, vgx4], {z0.b - z3.b}, {z4.b - z7.b}
         add x9, x9, x11
         b 20b
         40:
         mov z24.s, #0
         mov z25.s, #0
         mov z26.s, #0
         mov z27.s, #0
         mova {z0.d - z3.d}, za.d[w8, 0, vgx4]
         add z24.s, z24.s, z0.s
         add z25.s, z25.s, z1.s
         add z26.s, z26.s, z2.s
         add z27.s, z27.s, z3.s
         mova {z0.d - z3.d}, za.d[w8, 1, vgx4]
         add z24.s, z24.s, z0.s
         add z25.s, z25.s, z1.s
         add z26.s, z26.s, z2.s
         add z27.s, z27.s, z3.s
         mova {z0.d - z3.d}, za.d[w8, 2, vgx4]
         add z24.s, z24.s, z0.s
         add z25.s, z25.s, z1.s
         add z26.s, z26.s, z2.s
         add z27.s, z27.s, z3.s
         mova {z0.d - z3.d}, za.d[w8, 3, vgx4]
         add z24.s, z24.s, z0.s
         add z25.s, z25.s, z1.s
         add z26.s, z26.s, z2.s
         add z27.s, z27.s, z3.s
         cmp x13, #8
         b.lt 50f
         mova {z0.d - z3.d}, za.d[w8, 4, vgx4]
         add z24.s, z24.s, z0.s
         add z25.s, z25.s, z1.s
         add z26.s, z26.s, z2.s
         add z27.s, z27.s, z3.s
         mova {z0.d - z3.d}, za.d[w8, 5, vgx4]
         add z24.s, z24.s, z0.s
         add z25.s, z25.s, z1.s
         add z26.s, z26.s, z2.s
         add z27.s, z27.s, z3.s
         mova {z0.d - z3.d}, za.d[w8, 6, vgx4]
         add z24.s, z24.s, z0.s
         add z25.s, z25.s, z1.s
         add z26.s, z26.s, z2.s
         add z27.s, z27.s, z3.s
         mova {z0.d - z3.d}, za.d[w8, 7, vgx4]
         add z24.s, z24.s, z0.s
         add z25.s, z25.s, z1.s
         add z26.s, z26.s, z2.s
         add z27.s, z27.s, z3.s
         50:
         add z24.s, z24.s, z25.s
         add z26.s, z26.s, z27.s
         add z24.s, z24.s, z26.s
         ptrue p1.s
         saddv d0, p1, z24.s
         fmov $0, d0
         smstop"
            : "=r"(sum)
            : "r"(a), "r"(b), "r"(len)
            : "x8", "x9", "x10", "x11", "x12", "x13",
              "z0", "z1", "z2", "z3", "z4", "z5", "z6", "z7", "z8", "z9", "z10", "z11", "z12", "z13", "z14", "z15", "z16", "z17", "z18", "z19", "z20", "z21", "z22", "z23", "z24", "z25", "z26", "z27", "z28", "z29", "z30", "z31",
              "p0", "p1", "p2", "p3", "p4", "p5", "p6", "p7", "p8", "p9", "p10", "p11", "p12", "p13", "p14", "p15",
              "za", "cc", "memory" : "volatile")
    sum.to_i32!
  end
end
