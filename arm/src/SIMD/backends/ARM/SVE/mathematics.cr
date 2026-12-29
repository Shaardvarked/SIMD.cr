# AArch64 SVE kernels for `SIMD::Mathematics` (docs/PLAN.md D12): `exp_f32`.
#
# Vector-length agnostic: the loop runs `whilelt`-predicated over the whole
# slice, so the kernel has no scalar tail and returns `len`. Predicated loads
# and stores touch active lanes only, so a partial last vector never reads or
# writes past the slice. Every active lane matches the NEON vector algorithm
# bit for bit, including the last partial vector. The parity spec pads NEON's
# input to a multiple of four so its last 1–3 elements also run as vector
# lanes. Without padding the NEON path leaves those elements to libm.
#
# The SVE pilot also measured SVE kernels for softmax's max, sub, sum and scale
# passes, on Neoverse N2 and V3 (128-bit SVE): none beat NEON, so they were dropped.
#
# Registers: z0-z6, z16-z31 and p0-p2. AAPCS64 preserves only the low 64
# bits of v8-v15, which the kernel never touches; every z and p register it
# uses is caller-saved for a function without SVE arguments.

module SIMD::Mathematics
  # `exp_f32_neon`'s algorithm: clamp, n = round(x / ln 2), r = x - n ln 2
  # (two-part), a degree-7 polynomial, scale by 2^n in two halves, then +Inf,
  # +0.0 and NaN handling. `frintn` + `fcvtzs` stands in for NEON's `fcvtns`
  # (same result on the clamped range). The constants stay in z16-z31.
  @[TargetFeature("+sve")]
  private def self.exp_f32_sve(dst : Pointer(Float32), src : Pointer(Float32), len : Int32) : Int32
    lut = SIMD::Mathematics::Detail::LUT_EXP.to_unsafe
    n = len.to_i64
    i = 0_i64
    asm("mov $0, #0
         ptrue p1.s
         ld1rw {z16.s}, p1/z, [$4, #0]
         ld1rw {z17.s}, p1/z, [$4, #4]
         ld1rw {z18.s}, p1/z, [$4, #8]
         ld1rw {z19.s}, p1/z, [$4, #40]
         ld1rw {z20.s}, p1/z, [$4, #44]
         ld1rw {z21.s}, p1/z, [$4, #60]
         ld1rw {z22.s}, p1/z, [$4, #36]
         ld1rw {z23.s}, p1/z, [$4, #12]
         ld1rw {z24.s}, p1/z, [$4, #16]
         ld1rw {z25.s}, p1/z, [$4, #20]
         ld1rw {z26.s}, p1/z, [$4, #24]
         ld1rw {z27.s}, p1/z, [$4, #28]
         ld1rw {z28.s}, p1/z, [$4, #32]
         ld1rw {z29.s}, p1/z, [$4, #48]
         ld1rw {z30.s}, p1/z, [$4, #56]
         ld1rw {z31.s}, p1/z, [$4, #52]
         whilelt p0.s, $0, $3
         b.none 2f
         1:
         ld1w {z0.s}, p0/z, [$2, $0, lsl #2]
         movprfx z1, z0
         fmaxnm z1.s, p1/m, z1.s, z19.s
         fminnm z1.s, p1/m, z1.s, z20.s
         fmul z2.s, z1.s, z16.s
         frintn z2.s, p1/m, z2.s
         fcvtzs z3.s, p1/m, z2.s
         fmls z1.s, p1/m, z2.s, z17.s
         fmls z1.s, p1/m, z2.s, z18.s
         mov z5.d, z24.d
         fmla z5.s, p1/m, z23.s, z1.s
         mov z4.d, z25.d
         fmla z4.s, p1/m, z5.s, z1.s
         mov z5.d, z26.d
         fmla z5.s, p1/m, z4.s, z1.s
         mov z4.d, z27.d
         fmla z4.s, p1/m, z5.s, z1.s
         mov z5.d, z28.d
         fmla z5.s, p1/m, z4.s, z1.s
         fmul z6.s, z1.s, z1.s
         mov z4.d, z1.d
         fmla z4.s, p1/m, z5.s, z6.s
         fadd z4.s, z4.s, z22.s
         asr z5.s, z3.s, #1
         sub z6.s, z3.s, z5.s
         add z5.s, z5.s, z21.s
         add z6.s, z6.s, z21.s
         lsl z5.s, z5.s, #23
         lsl z6.s, z6.s, #23
         fmul z4.s, z4.s, z5.s
         fmul z4.s, z4.s, z6.s
         fcmge p2.s, p1/z, z0.s, z29.s
         sel z4.s, p2, z30.s, z4.s
         fcmge p2.s, p1/z, z31.s, z0.s
         mov z4.s, p2/m, #0
         fcmuo p2.s, p1/z, z0.s, z0.s
         fadd z5.s, z0.s, z0.s
         sel z4.s, p2, z5.s, z4.s
         st1w {z4.s}, p0, [$1, $0, lsl #2]
         incw $0
         whilelt p0.s, $0, $3
         b.first 1b
         2:"
            : "=&r"(i)
            : "r"(dst), "r"(src), "r"(n), "r"(lut)
            : "z0", "z1", "z2", "z3", "z4", "z5", "z6",
              "z16", "z17", "z18", "z19", "z20", "z21", "z22", "z23",
              "z24", "z25", "z26", "z27", "z28", "z29", "z30", "z31",
              "p0", "p1", "p2", "cc", "memory" : "volatile")
    len
  end
end
