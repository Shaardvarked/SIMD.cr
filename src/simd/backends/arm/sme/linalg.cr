# AArch64 SME kernels for `SIMD::LinAlg.gemm_f32` and `gemm_f64`
# (docs/TRIAGE.md P2-B2): an extension of NEON's tier, as DotProd and I8MM
# are (docs/PLAN.md D4), selected by `SIMD::CPU.sme?` and
# `SIMD::CPU.sme_f64f64?`.
#
# Each call computes one panel of C: up to one streaming vector of rows
# (f32), or two (f64), across all n columns, for one block of k. Inside one
# `smstart`/`smstop` it first transposes the panel's block of A through ZA
# tile 0, and tile 1 for f64's second vector of rows (rows in as horizontal
# slices, columns out as vertical ones) into
# `params[9]`, then runs each block of four vectors of columns: per step of
# k, one load of the packed A column (two for f64), four loads of B's row
# and four `fmopa` outer products (eight for f64, over ZA's eight 64-bit
# tiles). Last it applies alpha and beta row by row from the tiles, as the
# NEON kernels do: `C = alpha * acc + beta * C`.
#
# Vector-length agnostic: `cntw`/`cntd` give the streaming vector length,
# and predicates (`whilelt`) cover the rows, columns and steps of k past
# the matrix, so loads and stores touch the matrix's own elements only.
# `fmopa` adds each product with one rounding, in k order, so with the same
# blocking of k the results match the NEON tiles' bit for bit; the driver
# blocks k more coarsely, for speed.
#
# Streaming mode: NEON instructions are illegal in it on CPUs without
# FEAT_SME_FA64 (the Apple M4 and M5), so everything between `smstart` and
# `smstop` is SME or streaming SVE, inside one asm block. `smstart` and
# `smstop` zero every Z and P register, so each block clobbers all of them:
# the compiler then saves d8-d15 where it keeps values there.
#
# params: [0] A at the panel's first row and the block's first column,
# [1] A's row stride in bytes, [2] B at the block's first row, [3] B's row
# stride in bytes, [4] C at the panel's first row, [5] C's row stride in
# bytes, [6] the block's steps of k (at least 1), [7] the panel's rows,
# [8] n, [9] the transposed panel buffer (rows x block, the block rounded up
# to a vector), [10] 0 when C is not read (beta 0 on the first block).
# `ab_ptr` holds alpha and the block's beta.

# :nodoc:
module SIMD::ARM::SMELinAlg
  @[TargetFeature("+sme")]
  def self.gemm_panel_f32_sme(params : Pointer(UInt64), ab_ptr : Pointer(Float32)) : Nil
    asm("smstart
         ldr x0, [$0]
         ldr x1, [$0, #8]
         ldr x2, [$0, #16]
         ldr x3, [$0, #24]
         ldr x4, [$0, #32]
         ldr x5, [$0, #40]
         ldr x6, [$0, #48]
         ldr x7, [$0, #56]
         ldr x8, [$0, #64]
         ldr x9, [$0, #72]
         ldr x10, [$0, #80]
         cntw x11
         ptrue p0.s
         mov x13, #0
         1:
         whilelt p1.s, x13, x6
         add x14, x0, x13, lsl #2
         mov w12, #0
         2:
         ld1w {za0h.s[w12, 0]}, p1/z, [x14]
         add x14, x14, x1
         add w12, w12, #1
         cmp w12, w7
         b.lt 2b
         mul x15, x13, x11
         add x15, x9, x15, lsl #2
         mov w12, #0
         3:
         st1w {za0v.s[w12, 0]}, p0, [x15]
         add x15, x15, x11, lsl #2
         add w12, w12, #1
         cmp w12, w11
         b.lt 3b
         add x13, x13, x11
         cmp x13, x6
         b.lt 1b
         whilelt p2.s, xzr, x7
         ld1rw {z30.s}, p0/z, [$1]
         ld1rw {z31.s}, p0/z, [$1, #4]
         mov x16, #0
         10:
         whilelt p3.s, x16, x8
         add x13, x16, x11
         whilelt p4.s, x13, x8
         add x13, x13, x11
         whilelt p5.s, x13, x8
         add x13, x13, x11
         whilelt p6.s, x13, x8
         zero {za}
         mov x14, x9
         add x15, x2, x16, lsl #2
         mov x13, x6
         11:
         ld1w {z0.s}, p0/z, [x14]
         ld1w {z1.s}, p3/z, [x15]
         ld1w {z2.s}, p4/z, [x15, #1, mul vl]
         ld1w {z3.s}, p5/z, [x15, #2, mul vl]
         ld1w {z4.s}, p6/z, [x15, #3, mul vl]
         fmopa za0.s, p2/m, p3/m, z0.s, z1.s
         fmopa za1.s, p2/m, p4/m, z0.s, z2.s
         fmopa za2.s, p2/m, p5/m, z0.s, z3.s
         fmopa za3.s, p2/m, p6/m, z0.s, z4.s
         add x14, x14, x11, lsl #2
         add x15, x15, x3
         subs x13, x13, #1
         b.ne 11b
         add x15, x4, x16, lsl #2
         mov w12, #0
         20:
         mova z0.s, p0/m, za0h.s[w12, 0]
         mova z1.s, p0/m, za1h.s[w12, 0]
         mova z2.s, p0/m, za2h.s[w12, 0]
         mova z3.s, p0/m, za3h.s[w12, 0]
         fmul z0.s, z0.s, z30.s
         fmul z1.s, z1.s, z30.s
         fmul z2.s, z2.s, z30.s
         fmul z3.s, z3.s, z30.s
         cbz x10, 21f
         ld1w {z4.s}, p3/z, [x15]
         ld1w {z5.s}, p4/z, [x15, #1, mul vl]
         ld1w {z6.s}, p5/z, [x15, #2, mul vl]
         ld1w {z7.s}, p6/z, [x15, #3, mul vl]
         fmla z0.s, p0/m, z4.s, z31.s
         fmla z1.s, p0/m, z5.s, z31.s
         fmla z2.s, p0/m, z6.s, z31.s
         fmla z3.s, p0/m, z7.s, z31.s
         21:
         st1w {z0.s}, p3, [x15]
         st1w {z1.s}, p4, [x15, #1, mul vl]
         st1w {z2.s}, p5, [x15, #2, mul vl]
         st1w {z3.s}, p6, [x15, #3, mul vl]
         add x15, x15, x5
         add w12, w12, #1
         cmp w12, w7
         b.lt 20b
         add x16, x16, x11, lsl #2
         cmp x16, x8
         b.lt 10b
         smstop"
            :: "r"(params), "r"(ab_ptr)
            : "x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7", "x8", "x9", "x10", "x11", "x12", "x13", "x14", "x15", "x16",
              "z0", "z1", "z2", "z3", "z4", "z5", "z6", "z7", "z8", "z9", "z10", "z11", "z12", "z13", "z14", "z15", "z16", "z17", "z18", "z19", "z20", "z21", "z22", "z23", "z24", "z25", "z26", "z27", "z28", "z29", "z30", "z31",
              "p0", "p1", "p2", "p3", "p4", "p5", "p6", "p7", "p8", "p9", "p10", "p11", "p12", "p13", "p14", "p15",
              "za", "cc", "memory" : "volatile")
  end

  # FEAT_SME_F64F64's LLVM feature was `sme-f64` before LLVM 16.
  {% if compare_versions(Crystal::LLVM_VERSION, "16.0.0") >= 0 %}
    @[TargetFeature("+sme,+sme-f64f64")]
  {% else %}
    @[TargetFeature("+sme,+sme-f64")]
  {% end %}
  def self.gemm_panel_f64_sme(params : Pointer(UInt64), ab_ptr : Pointer(Float64)) : Nil
    asm("smstart
         ldr x0, [$0]
         ldr x1, [$0, #8]
         ldr x2, [$0, #16]
         ldr x3, [$0, #24]
         ldr x4, [$0, #32]
         ldr x5, [$0, #40]
         ldr x6, [$0, #48]
         ldr x7, [$0, #56]
         ldr x8, [$0, #64]
         ldr x9, [$0, #72]
         ldr x10, [$0, #80]
         cntd x11
         ptrue p0.d
         cmp x7, x11
         csel x17, x7, x11, lt
         sub x19, x7, x17
         mov x13, #0
         1:
         whilelt p1.d, x13, x6
         add x14, x0, x13, lsl #3
         mov w12, #0
         2:
         ld1d {za0h.d[w12, 0]}, p1/z, [x14]
         add x14, x14, x1
         add w12, w12, #1
         cmp w12, w17
         b.lt 2b
         cbz x19, 4f
         mov w12, #0
         3:
         ld1d {za1h.d[w12, 0]}, p1/z, [x14]
         add x14, x14, x1
         add w12, w12, #1
         cmp w12, w19
         b.lt 3b
         4:
         mul x15, x13, x11
         add x15, x9, x15, lsl #4
         mov w12, #0
         5:
         st1d {za0v.d[w12, 0]}, p0, [x15]
         st1d {za1v.d[w12, 0]}, p0, [x15, x11, lsl #3]
         add x15, x15, x11, lsl #4
         add w12, w12, #1
         cmp w12, w11
         b.lt 5b
         add x13, x13, x11
         cmp x13, x6
         b.lt 1b
         whilelt p2.d, xzr, x7
         whilelt p7.d, x11, x7
         ld1rd {z30.d}, p0/z, [$1]
         ld1rd {z31.d}, p0/z, [$1, #8]
         mov x16, #0
         10:
         whilelt p3.d, x16, x8
         add x13, x16, x11
         whilelt p4.d, x13, x8
         add x13, x13, x11
         whilelt p5.d, x13, x8
         add x13, x13, x11
         whilelt p6.d, x13, x8
         zero {za}
         mov x14, x9
         add x15, x2, x16, lsl #3
         mov x13, x6
         11:
         ld1d {z0.d}, p0/z, [x14]
         ld1d {z1.d}, p0/z, [x14, #1, mul vl]
         ld1d {z2.d}, p3/z, [x15]
         ld1d {z3.d}, p4/z, [x15, #1, mul vl]
         ld1d {z4.d}, p5/z, [x15, #2, mul vl]
         ld1d {z5.d}, p6/z, [x15, #3, mul vl]
         fmopa za0.d, p2/m, p3/m, z0.d, z2.d
         fmopa za1.d, p2/m, p4/m, z0.d, z3.d
         fmopa za2.d, p2/m, p5/m, z0.d, z4.d
         fmopa za3.d, p2/m, p6/m, z0.d, z5.d
         fmopa za4.d, p7/m, p3/m, z1.d, z2.d
         fmopa za5.d, p7/m, p4/m, z1.d, z3.d
         fmopa za6.d, p7/m, p5/m, z1.d, z4.d
         fmopa za7.d, p7/m, p6/m, z1.d, z5.d
         add x14, x14, x11, lsl #4
         add x15, x15, x3
         subs x13, x13, #1
         b.ne 11b
         add x15, x4, x16, lsl #3
         mov w12, #0
         20:
         mova z0.d, p0/m, za0h.d[w12, 0]
         mova z1.d, p0/m, za1h.d[w12, 0]
         mova z2.d, p0/m, za2h.d[w12, 0]
         mova z3.d, p0/m, za3h.d[w12, 0]
         fmul z0.d, z0.d, z30.d
         fmul z1.d, z1.d, z30.d
         fmul z2.d, z2.d, z30.d
         fmul z3.d, z3.d, z30.d
         cbz x10, 21f
         ld1d {z4.d}, p3/z, [x15]
         ld1d {z5.d}, p4/z, [x15, #1, mul vl]
         ld1d {z6.d}, p5/z, [x15, #2, mul vl]
         ld1d {z7.d}, p6/z, [x15, #3, mul vl]
         fmla z0.d, p0/m, z4.d, z31.d
         fmla z1.d, p0/m, z5.d, z31.d
         fmla z2.d, p0/m, z6.d, z31.d
         fmla z3.d, p0/m, z7.d, z31.d
         21:
         st1d {z0.d}, p3, [x15]
         st1d {z1.d}, p4, [x15, #1, mul vl]
         st1d {z2.d}, p5, [x15, #2, mul vl]
         st1d {z3.d}, p6, [x15, #3, mul vl]
         add x15, x15, x5
         add w12, w12, #1
         cmp w12, w17
         b.lt 20b
         cbz x19, 23f
         mov w12, #0
         22:
         mova z0.d, p0/m, za4h.d[w12, 0]
         mova z1.d, p0/m, za5h.d[w12, 0]
         mova z2.d, p0/m, za6h.d[w12, 0]
         mova z3.d, p0/m, za7h.d[w12, 0]
         fmul z0.d, z0.d, z30.d
         fmul z1.d, z1.d, z30.d
         fmul z2.d, z2.d, z30.d
         fmul z3.d, z3.d, z30.d
         cbz x10, 24f
         ld1d {z4.d}, p3/z, [x15]
         ld1d {z5.d}, p4/z, [x15, #1, mul vl]
         ld1d {z6.d}, p5/z, [x15, #2, mul vl]
         ld1d {z7.d}, p6/z, [x15, #3, mul vl]
         fmla z0.d, p0/m, z4.d, z31.d
         fmla z1.d, p0/m, z5.d, z31.d
         fmla z2.d, p0/m, z6.d, z31.d
         fmla z3.d, p0/m, z7.d, z31.d
         24:
         st1d {z0.d}, p3, [x15]
         st1d {z1.d}, p4, [x15, #1, mul vl]
         st1d {z2.d}, p5, [x15, #2, mul vl]
         st1d {z3.d}, p6, [x15, #3, mul vl]
         add x15, x15, x5
         add w12, w12, #1
         cmp w12, w19
         b.lt 22b
         23:
         add x16, x16, x11, lsl #2
         cmp x16, x8
         b.lt 10b
         smstop"
            :: "r"(params), "r"(ab_ptr)
            : "x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7", "x8", "x9", "x10", "x11", "x12", "x13", "x14", "x15", "x16", "x17", "x19",
              "z0", "z1", "z2", "z3", "z4", "z5", "z6", "z7", "z8", "z9", "z10", "z11", "z12", "z13", "z14", "z15", "z16", "z17", "z18", "z19", "z20", "z21", "z22", "z23", "z24", "z25", "z26", "z27", "z28", "z29", "z30", "z31",
              "p0", "p1", "p2", "p3", "p4", "p5", "p6", "p7", "p8", "p9", "p10", "p11", "p12", "p13", "p14", "p15",
              "za", "cc", "memory" : "volatile")
  end
end
