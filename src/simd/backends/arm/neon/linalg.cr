# Track 4: AArch64 NEON Linear Algebra Kernels (`axpy_f32/f64`, `gemv_f32/f64`, `gemm_f32/f64`).
#
# Strictly uses AAPCS64 caller-saved vector registers `v0..v7` and `v16..v20`
# (ZERO `v8..v15` touches), earlyclobber `"=&r"` scratch/index registers,
# and `"cc", "memory" : "volatile"`.

# :nodoc:
module SIMD::ARM::NEONLinAlg
  # =========================================================================
  # AXPY: y[i] = alpha * x[i] + y[i]
  # =========================================================================

  def self.axpy_f32_neon(y : Pointer(Float32), alpha : Float32, x : Pointer(Float32), len : Int32) : Int32
    vec_limit = (len & ~3).to_i64 * 4_i64
    return 0 if vec_limit == 0
    a = alpha
    a_ptr = pointerof(a)
    off = 0_i64
    asm("mov $0, #0
         ldr s0, [$3]
         dup v0.4s, v0.s[0]
         1:
         ldr q1, [$2, $0]
         ldr q2, [$1, $0]
         fmla v2.4s, v1.4s, v0.4s
         str q2, [$1, $0]
         add $0, $0, #16
         cmp $0, $4
         b.lo 1b"
            : "=&r"(off)
            : "r"(y), "r"(x), "r"(a_ptr), "r"(vec_limit)
            : "v0", "v1", "v2", "cc", "memory" : "volatile")
    (len & ~3)
  end

  def self.axpy_f64_neon(y : Pointer(Float64), alpha : Float64, x : Pointer(Float64), len : Int32) : Int32
    vec_limit = (len & ~1).to_i64 * 8_i64
    return 0 if vec_limit == 0
    a = alpha
    a_ptr = pointerof(a)
    off = 0_i64
    asm("mov $0, #0
         ldr d0, [$3]
         dup v0.2d, v0.d[0]
         1:
         ldr q1, [$2, $0]
         ldr q2, [$1, $0]
         fmla v2.2d, v1.2d, v0.2d
         str q2, [$1, $0]
         add $0, $0, #16
         cmp $0, $4
         b.lo 1b"
            : "=&r"(off)
            : "r"(y), "r"(x), "r"(a_ptr), "r"(vec_limit)
            : "v0", "v1", "v2", "cc", "memory" : "volatile")
    (len & ~1)
  end

  # =========================================================================
  # GEMV: 4-row-at-a-time micro-kernels (reuses loaded x across 4 rows of A)
  # =========================================================================

  def self.gemv4_f32_neon(
    a0 : Pointer(Float32),
    a1 : Pointer(Float32),
    a2 : Pointer(Float32),
    a3 : Pointer(Float32),
    x : Pointer(Float32),
    vec_limit_elems : Int64,
    out_ptr : Pointer(Float32),
  ) : Nil
    vec_limit = vec_limit_elems * 4_i64
    return if vec_limit == 0
    off = 0_i64
    asm("mov $0, #0
         movi v0.4s, #0
         movi v1.4s, #0
         movi v2.4s, #0
         movi v3.4s, #0
         1:
         ldr q4, [$5, $0]
         ldr q5, [$1, $0]
         fmla v0.4s, v5.4s, v4.4s
         ldr q5, [$2, $0]
         fmla v1.4s, v5.4s, v4.4s
         ldr q5, [$3, $0]
         fmla v2.4s, v5.4s, v4.4s
         ldr q5, [$4, $0]
         fmla v3.4s, v5.4s, v4.4s
         add $0, $0, #16
         cmp $0, $6
         b.lo 1b
         faddp v0.4s, v0.4s, v0.4s
         faddp s0, v0.2s
         str s0, [$7, #0]
         faddp v1.4s, v1.4s, v1.4s
         faddp s1, v1.2s
         str s1, [$7, #4]
         faddp v2.4s, v2.4s, v2.4s
         faddp s2, v2.2s
         str s2, [$7, #8]
         faddp v3.4s, v3.4s, v3.4s
         faddp s3, v3.2s
         str s3, [$7, #12]"
            : "=&r"(off)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(x), "r"(vec_limit), "r"(out_ptr)
            : "v0", "v1", "v2", "v3", "v4", "v5", "cc", "memory" : "volatile")
  end

  def self.gemv4_f64_neon(
    a0 : Pointer(Float64),
    a1 : Pointer(Float64),
    a2 : Pointer(Float64),
    a3 : Pointer(Float64),
    x : Pointer(Float64),
    vec_limit_elems : Int64,
    out_ptr : Pointer(Float64),
  ) : Nil
    vec_limit = vec_limit_elems * 8_i64
    return if vec_limit == 0
    off = 0_i64
    asm("mov $0, #0
         movi v0.2d, #0
         movi v1.2d, #0
         movi v2.2d, #0
         movi v3.2d, #0
         1:
         ldr q4, [$5, $0]
         ldr q5, [$1, $0]
         fmla v0.2d, v5.2d, v4.2d
         ldr q5, [$2, $0]
         fmla v1.2d, v5.2d, v4.2d
         ldr q5, [$3, $0]
         fmla v2.2d, v5.2d, v4.2d
         ldr q5, [$4, $0]
         fmla v3.2d, v5.2d, v4.2d
         add $0, $0, #16
         cmp $0, $6
         b.lo 1b
         faddp d0, v0.2d
         str d0, [$7, #0]
         faddp d1, v1.2d
         str d1, [$7, #8]
         faddp d2, v2.2d
         str d2, [$7, #16]
         faddp d3, v3.2d
         str d3, [$7, #24]"
            : "=&r"(off)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(x), "r"(vec_limit), "r"(out_ptr)
            : "v0", "v1", "v2", "v3", "v4", "v5", "cc", "memory" : "volatile")
  end

  # =========================================================================
  # GEMV: 1-row dot micro-kernels (for m % 4 tail rows)
  # =========================================================================

  def self.dot_f32_neon(a : Pointer(Float32), x : Pointer(Float32), vec_limit_elems : Int64) : Float32
    vec_limit = vec_limit_elems * 4_i64
    return 0.0_f32 if vec_limit == 0
    out_val = 0.0_f32
    out_ptr = pointerof(out_val)
    off = 0_i64
    asm("mov $0, #0
         movi v0.4s, #0
         1:
         ldr q1, [$1, $0]
         ldr q2, [$2, $0]
         fmla v0.4s, v1.4s, v2.4s
         add $0, $0, #16
         cmp $0, $3
         b.lo 1b
         faddp v0.4s, v0.4s, v0.4s
         faddp s0, v0.2s
         str s0, [$4]"
            : "=&r"(off)
            : "r"(a), "r"(x), "r"(vec_limit), "r"(out_ptr)
            : "v0", "v1", "v2", "cc", "memory" : "volatile")
    out_val
  end

  def self.dot_f64_neon(a : Pointer(Float64), x : Pointer(Float64), vec_limit_elems : Int64) : Float64
    vec_limit = vec_limit_elems * 8_i64
    return 0.0_f64 if vec_limit == 0
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    off = 0_i64
    asm("mov $0, #0
         movi v0.2d, #0
         1:
         ldr q1, [$1, $0]
         ldr q2, [$2, $0]
         fmla v0.2d, v1.2d, v2.2d
         add $0, $0, #16
         cmp $0, $3
         b.lo 1b
         faddp d0, v0.2d
         str d0, [$4]"
            : "=&r"(off)
            : "r"(a), "r"(x), "r"(vec_limit), "r"(out_ptr)
            : "v0", "v1", "v2", "cc", "memory" : "volatile")
    out_val
  end

  # =========================================================================
  # GEMM: Register-tiled 4x4 and 1xW micro-kernels (ZERO v8..v15 touches)
  # =========================================================================

  def self.gemm_4x4_f32_neon(params : Pointer(UInt64), ab_ptr : Pointer(Float32)) : Nil
    a0 = 0_u64
    a1 = 0_u64
    a2 = 0_u64
    a3 = 0_u64
    bptr = 0_u64
    ldb = 0_u64
    pcnt = 0_u64
    asm("ldr $0, [$7, #0]
         ldr $5, [$7, #8]
         add $1, $0, $5
         add $2, $1, $5
         add $3, $2, $5
         ldr $4, [$7, #16]
         ldr $5, [$7, #24]
         ldr $6, [$7, #48]
         movi v0.4s, #0
         movi v1.4s, #0
         movi v2.4s, #0
         movi v3.4s, #0
         1:
         ldr q4, [$4]
         ldr s5, [$0], #4
         fmla v0.4s, v4.4s, v5.s[0]
         ldr s5, [$1], #4
         fmla v1.4s, v4.4s, v5.s[0]
         ldr s5, [$2], #4
         fmla v2.4s, v4.4s, v5.s[0]
         ldr s5, [$3], #4
         fmla v3.4s, v4.4s, v5.s[0]
         add $4, $4, $5
         subs $6, $6, #1
         b.ne 1b
         ldr s6, [$8, #0]
         fmul v0.4s, v0.4s, v6.s[0]
         fmul v1.4s, v1.4s, v6.s[0]
         fmul v2.4s, v2.4s, v6.s[0]
         fmul v3.4s, v3.4s, v6.s[0]
         ldr $0, [$7, #32]
         ldr $5, [$7, #40]
         ldr $6, [$7, #56]
         cbz $6, 2f
         ldr s6, [$8, #4]
         ldr q7, [$0]
         fmla v0.4s, v7.4s, v6.s[0]
         str q0, [$0]
         add $0, $0, $5
         ldr q7, [$0]
         fmla v1.4s, v7.4s, v6.s[0]
         str q1, [$0]
         add $0, $0, $5
         ldr q7, [$0]
         fmla v2.4s, v7.4s, v6.s[0]
         str q2, [$0]
         add $0, $0, $5
         ldr q7, [$0]
         fmla v3.4s, v7.4s, v6.s[0]
         str q3, [$0]
         b 3f
         2:
         str q0, [$0]
         add $0, $0, $5
         str q1, [$0]
         add $0, $0, $5
         str q2, [$0]
         add $0, $0, $5
         str q3, [$0]
         3:"
            : "=&r"(a0), "=&r"(a1), "=&r"(a2), "=&r"(a3), "=&r"(bptr), "=&r"(ldb), "=&r"(pcnt)
            : "r"(params), "r"(ab_ptr)
            : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "cc", "memory" : "volatile")
  end

  def self.gemm_1x4_f32_neon(params : Pointer(UInt64), ab_ptr : Pointer(Float32)) : Nil
    a0 = 0_u64
    bptr = 0_u64
    ldb = 0_u64
    pcnt = 0_u64
    asm("ldr $0, [$4, #0]
         ldr $1, [$4, #16]
         ldr $2, [$4, #24]
         ldr $3, [$4, #48]
         movi v0.4s, #0
         1:
         ldr q1, [$1]
         ldr s2, [$0], #4
         fmla v0.4s, v1.4s, v2.s[0]
         add $1, $1, $2
         subs $3, $3, #1
         b.ne 1b
         ldr s2, [$5, #0]
         fmul v0.4s, v0.4s, v2.s[0]
         ldr $0, [$4, #32]
         ldr $3, [$4, #56]
         cbz $3, 2f
         ldr s2, [$5, #4]
         ldr q1, [$0]
         fmla v0.4s, v1.4s, v2.s[0]
         2:
         str q0, [$0]"
            : "=&r"(a0), "=&r"(bptr), "=&r"(ldb), "=&r"(pcnt)
            : "r"(params), "r"(ab_ptr)
            : "v0", "v1", "v2", "cc", "memory" : "volatile")
  end

  def self.gemm_4x4_f64_neon(params : Pointer(UInt64), ab_ptr : Pointer(Float64)) : Nil
    a0 = 0_u64
    a1 = 0_u64
    a2 = 0_u64
    a3 = 0_u64
    bptr = 0_u64
    ldb = 0_u64
    pcnt = 0_u64
    asm("ldr $0, [$7, #0]
         ldr $5, [$7, #8]
         add $1, $0, $5
         add $2, $1, $5
         add $3, $2, $5
         ldr $4, [$7, #16]
         ldr $5, [$7, #24]
         ldr $6, [$7, #48]
         movi v0.2d, #0
         movi v1.2d, #0
         movi v2.2d, #0
         movi v3.2d, #0
         movi v4.2d, #0
         movi v5.2d, #0
         movi v6.2d, #0
         movi v7.2d, #0
         1:
         ldr q16, [$4, #0]
         ldr q17, [$4, #16]
         ldr d18, [$0], #8
         dup v18.2d, v18.d[0]
         fmla v0.2d, v16.2d, v18.2d
         fmla v1.2d, v17.2d, v18.2d
         ldr d18, [$1], #8
         dup v18.2d, v18.d[0]
         fmla v2.2d, v16.2d, v18.2d
         fmla v3.2d, v17.2d, v18.2d
         ldr d18, [$2], #8
         dup v18.2d, v18.d[0]
         fmla v4.2d, v16.2d, v18.2d
         fmla v5.2d, v17.2d, v18.2d
         ldr d18, [$3], #8
         dup v18.2d, v18.d[0]
         fmla v6.2d, v16.2d, v18.2d
         fmla v7.2d, v17.2d, v18.2d
         add $4, $4, $5
         subs $6, $6, #1
         b.ne 1b
         ldr d19, [$8, #0]
         dup v19.2d, v19.d[0]
         fmul v0.2d, v0.2d, v19.2d
         fmul v1.2d, v1.2d, v19.2d
         fmul v2.2d, v2.2d, v19.2d
         fmul v3.2d, v3.2d, v19.2d
         fmul v4.2d, v4.2d, v19.2d
         fmul v5.2d, v5.2d, v19.2d
         fmul v6.2d, v6.2d, v19.2d
         fmul v7.2d, v7.2d, v19.2d
         ldr $0, [$7, #32]
         ldr $5, [$7, #40]
         ldr $6, [$7, #56]
         cbz $6, 2f
         ldr d19, [$8, #8]
         dup v19.2d, v19.d[0]
         ldr q20, [$0, #0]
         fmla v0.2d, v20.2d, v19.2d
         str q0, [$0, #0]
         ldr q20, [$0, #16]
         fmla v1.2d, v20.2d, v19.2d
         str q1, [$0, #16]
         add $0, $0, $5
         ldr q20, [$0, #0]
         fmla v2.2d, v20.2d, v19.2d
         str q2, [$0, #0]
         ldr q20, [$0, #16]
         fmla v3.2d, v20.2d, v19.2d
         str q3, [$0, #16]
         add $0, $0, $5
         ldr q20, [$0, #0]
         fmla v4.2d, v20.2d, v19.2d
         str q4, [$0, #0]
         ldr q20, [$0, #16]
         fmla v5.2d, v20.2d, v19.2d
         str q5, [$0, #16]
         add $0, $0, $5
         ldr q20, [$0, #0]
         fmla v6.2d, v20.2d, v19.2d
         str q6, [$0, #0]
         ldr q20, [$0, #16]
         fmla v7.2d, v20.2d, v19.2d
         str q7, [$0, #16]
         b 3f
         2:
         str q0, [$0, #0]
         str q1, [$0, #16]
         add $0, $0, $5
         str q2, [$0, #0]
         str q3, [$0, #16]
         add $0, $0, $5
         str q4, [$0, #0]
         str q5, [$0, #16]
         add $0, $0, $5
         str q6, [$0, #0]
         str q7, [$0, #16]
         3:"
            : "=&r"(a0), "=&r"(a1), "=&r"(a2), "=&r"(a3), "=&r"(bptr), "=&r"(ldb), "=&r"(pcnt)
            : "r"(params), "r"(ab_ptr)
            : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v16", "v17", "v18", "v19", "v20", "cc", "memory" : "volatile")
  end

  def self.gemm_1x2_f64_neon(params : Pointer(UInt64), ab_ptr : Pointer(Float64)) : Nil
    a0 = 0_u64
    bptr = 0_u64
    ldb = 0_u64
    pcnt = 0_u64
    asm("ldr $0, [$4, #0]
         ldr $1, [$4, #16]
         ldr $2, [$4, #24]
         ldr $3, [$4, #48]
         movi v0.2d, #0
         1:
         ldr q1, [$1]
         ldr d2, [$0], #8
         dup v2.2d, v2.d[0]
         fmla v0.2d, v1.2d, v2.2d
         add $1, $1, $2
         subs $3, $3, #1
         b.ne 1b
         ldr d2, [$5, #0]
         dup v2.2d, v2.d[0]
         fmul v0.2d, v0.2d, v2.2d
         ldr $0, [$4, #32]
         ldr $3, [$4, #56]
         cbz $3, 2f
         ldr d2, [$5, #8]
         dup v2.2d, v2.d[0]
         ldr q1, [$0]
         fmla v0.2d, v1.2d, v2.2d
         2:
         str q0, [$0]"
            : "=&r"(a0), "=&r"(bptr), "=&r"(ldb), "=&r"(pcnt)
            : "r"(params), "r"(ab_ptr)
            : "v0", "v1", "v2", "cc", "memory" : "volatile")
  end
end
