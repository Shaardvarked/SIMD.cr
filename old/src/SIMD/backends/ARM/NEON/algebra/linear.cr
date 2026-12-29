# AArch64 NEON linear algebra kernels (`axpy_f32/f64`, `gemv_f32/f64`, `gemm_f32/f64`).
#
# Uses AAPCS64 caller-saved vector registers `v0..v7` and `v16..v31`, never `v8..v15`,
# earlyclobber `"=&r"` scratch/index registers, and `"cc", "memory" : "volatile"`.

# :nodoc:
module SIMD::ARM::NEON::Algebra::Linear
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

  # gemv runs the two-accumulator 4-row kernels from this many bytes of each
  # row (`SIMD::Algebra::Linear.gemv_f32` and `gemv_f64`), and the rows after the last
  # four on `NEON::Distances`' eight-accumulator dot kernels. With one
  # accumulator per row each `fmla` waited for the one before it into the
  # same register. On the M5 Pro gemv ran 1.0-2.0x as fast from 384 bytes per
  # row with up to 8 MiB of A, 0.9-1.3x on larger A, and 1.6-4.6x with fewer
  # than four rows; at 256 bytes per row or less two accumulators per row
  # gained nothing (`docs/history/BENCHMARKS.md`).
  GEMV_WIDE_MIN_BYTES = 384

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

  # `gemv4_f32_neon` with 32 bytes of each row a step into two accumulators
  # per row, then at most one 16-byte step. `vec_limit_elems` must be a
  # multiple of 4.
  def self.gemv4_f32_neon_wide(
    a0 : Pointer(Float32),
    a1 : Pointer(Float32),
    a2 : Pointer(Float32),
    a3 : Pointer(Float32),
    x : Pointer(Float32),
    vec_limit_elems : Int64,
    out_ptr : Pointer(Float32),
  ) : Nil
    vec_limit = vec_limit_elems * 4_i64
    big = vec_limit & ~31_i64
    off = 0_i64
    asm("mov $0, #0
         movi v0.4s, #0
         movi v1.4s, #0
         movi v2.4s, #0
         movi v3.4s, #0
         movi v16.4s, #0
         movi v17.4s, #0
         movi v18.4s, #0
         movi v19.4s, #0
         1:
         add x9, $5, $0
         ldp q4, q5, [x9]
         add x10, $1, $0
         ldp q28, q29, [x10]
         fmla v0.4s, v28.4s, v4.4s
         fmla v16.4s, v29.4s, v5.4s
         add x10, $2, $0
         ldp q28, q29, [x10]
         fmla v1.4s, v28.4s, v4.4s
         fmla v17.4s, v29.4s, v5.4s
         add x10, $3, $0
         ldp q28, q29, [x10]
         fmla v2.4s, v28.4s, v4.4s
         fmla v18.4s, v29.4s, v5.4s
         add x10, $4, $0
         ldp q28, q29, [x10]
         fmla v3.4s, v28.4s, v4.4s
         fmla v19.4s, v29.4s, v5.4s
         add $0, $0, #32
         cmp $0, $8
         b.lo 1b
         fadd v0.4s, v0.4s, v16.4s
         fadd v1.4s, v1.4s, v17.4s
         fadd v2.4s, v2.4s, v18.4s
         fadd v3.4s, v3.4s, v19.4s
         cmp $0, $6
         b.hs 2f
         ldr q4, [$5, $0]
         ldr q5, [$1, $0]
         fmla v0.4s, v5.4s, v4.4s
         ldr q5, [$2, $0]
         fmla v1.4s, v5.4s, v4.4s
         ldr q5, [$3, $0]
         fmla v2.4s, v5.4s, v4.4s
         ldr q5, [$4, $0]
         fmla v3.4s, v5.4s, v4.4s
         2:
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
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(x), "r"(vec_limit), "r"(out_ptr), "r"(big)
            : "x9", "x10", "v0", "v1", "v2", "v3", "v4", "v5", "v16", "v17", "v18", "v19", "v28", "v29", "cc", "memory" : "volatile")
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

  # `gemv4_f64_neon` with 32 bytes of each row a step into two accumulators
  # per row, then at most one 16-byte step. `vec_limit_elems` must be a
  # multiple of 2.
  def self.gemv4_f64_neon_wide(
    a0 : Pointer(Float64),
    a1 : Pointer(Float64),
    a2 : Pointer(Float64),
    a3 : Pointer(Float64),
    x : Pointer(Float64),
    vec_limit_elems : Int64,
    out_ptr : Pointer(Float64),
  ) : Nil
    vec_limit = vec_limit_elems * 8_i64
    big = vec_limit & ~31_i64
    off = 0_i64
    asm("mov $0, #0
         movi v0.2d, #0
         movi v1.2d, #0
         movi v2.2d, #0
         movi v3.2d, #0
         movi v16.2d, #0
         movi v17.2d, #0
         movi v18.2d, #0
         movi v19.2d, #0
         1:
         add x9, $5, $0
         ldp q4, q5, [x9]
         add x10, $1, $0
         ldp q28, q29, [x10]
         fmla v0.2d, v28.2d, v4.2d
         fmla v16.2d, v29.2d, v5.2d
         add x10, $2, $0
         ldp q28, q29, [x10]
         fmla v1.2d, v28.2d, v4.2d
         fmla v17.2d, v29.2d, v5.2d
         add x10, $3, $0
         ldp q28, q29, [x10]
         fmla v2.2d, v28.2d, v4.2d
         fmla v18.2d, v29.2d, v5.2d
         add x10, $4, $0
         ldp q28, q29, [x10]
         fmla v3.2d, v28.2d, v4.2d
         fmla v19.2d, v29.2d, v5.2d
         add $0, $0, #32
         cmp $0, $8
         b.lo 1b
         fadd v0.2d, v0.2d, v16.2d
         fadd v1.2d, v1.2d, v17.2d
         fadd v2.2d, v2.2d, v18.2d
         fadd v3.2d, v3.2d, v19.2d
         cmp $0, $6
         b.hs 2f
         ldr q4, [$5, $0]
         ldr q5, [$1, $0]
         fmla v0.2d, v5.2d, v4.2d
         ldr q5, [$2, $0]
         fmla v1.2d, v5.2d, v4.2d
         ldr q5, [$3, $0]
         fmla v2.2d, v5.2d, v4.2d
         ldr q5, [$4, $0]
         fmla v3.2d, v5.2d, v4.2d
         2:
         faddp d0, v0.2d
         str d0, [$7, #0]
         faddp d1, v1.2d
         str d1, [$7, #8]
         faddp d2, v2.2d
         str d2, [$7, #16]
         faddp d3, v3.2d
         str d3, [$7, #24]"
            : "=&r"(off)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(x), "r"(vec_limit), "r"(out_ptr), "r"(big)
            : "x9", "x10", "v0", "v1", "v2", "v3", "v4", "v5", "v16", "v17", "v18", "v19", "v28", "v29", "cc", "memory" : "volatile")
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
  # GEMM: register-tiled 4x4 and 1xW micro-kernels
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

  # 4 x 16 tile: sixteen accumulators in v16-v31 (caller-saved, so v8-v15
  # stay untouched). Each `ldr q` of an A row holds four of its k values, and
  # `fmla` by lane uses them in turn, so per k it is four B loads (one row of
  # 16 floats), a quarter of the four A loads and sixteen `fmla`. Each
  # element accumulates in k order, as in the 4 x 4 kernel.
  def self.gemm_4x16_f32_neon(params : Pointer(UInt64), ab_ptr : Pointer(Float32)) : Nil
    a0 = 0_u64
    a1 = 0_u64
    a2 = 0_u64
    a3 = 0_u64
    bptr = 0_u64
    ld = 0_u64
    pcnt = 0_u64
    groups = 0_u64
    asm("ldr $0, [$8, #0]
         ldr $5, [$8, #8]
         add $1, $0, $5
         add $2, $1, $5
         add $3, $2, $5
         ldr $4, [$8, #16]
         ldr $5, [$8, #24]
         ldr $6, [$8, #48]
         movi v16.4s, #0
         movi v17.4s, #0
         movi v18.4s, #0
         movi v19.4s, #0
         movi v20.4s, #0
         movi v21.4s, #0
         movi v22.4s, #0
         movi v23.4s, #0
         movi v24.4s, #0
         movi v25.4s, #0
         movi v26.4s, #0
         movi v27.4s, #0
         movi v28.4s, #0
         movi v29.4s, #0
         movi v30.4s, #0
         movi v31.4s, #0
         lsr $7, $6, #2
         cbz $7, 2f
         1:
         ldr q0, [$0], #16
         ldr q1, [$1], #16
         ldr q2, [$2], #16
         ldr q3, [$3], #16
         ldp q4, q5, [$4]
         ldp q6, q7, [$4, #32]
         add $4, $4, $5
         fmla v16.4s, v4.4s, v0.s[0]
         fmla v17.4s, v5.4s, v0.s[0]
         fmla v18.4s, v6.4s, v0.s[0]
         fmla v19.4s, v7.4s, v0.s[0]
         fmla v20.4s, v4.4s, v1.s[0]
         fmla v21.4s, v5.4s, v1.s[0]
         fmla v22.4s, v6.4s, v1.s[0]
         fmla v23.4s, v7.4s, v1.s[0]
         fmla v24.4s, v4.4s, v2.s[0]
         fmla v25.4s, v5.4s, v2.s[0]
         fmla v26.4s, v6.4s, v2.s[0]
         fmla v27.4s, v7.4s, v2.s[0]
         fmla v28.4s, v4.4s, v3.s[0]
         fmla v29.4s, v5.4s, v3.s[0]
         fmla v30.4s, v6.4s, v3.s[0]
         fmla v31.4s, v7.4s, v3.s[0]
         ldp q4, q5, [$4]
         ldp q6, q7, [$4, #32]
         add $4, $4, $5
         fmla v16.4s, v4.4s, v0.s[1]
         fmla v17.4s, v5.4s, v0.s[1]
         fmla v18.4s, v6.4s, v0.s[1]
         fmla v19.4s, v7.4s, v0.s[1]
         fmla v20.4s, v4.4s, v1.s[1]
         fmla v21.4s, v5.4s, v1.s[1]
         fmla v22.4s, v6.4s, v1.s[1]
         fmla v23.4s, v7.4s, v1.s[1]
         fmla v24.4s, v4.4s, v2.s[1]
         fmla v25.4s, v5.4s, v2.s[1]
         fmla v26.4s, v6.4s, v2.s[1]
         fmla v27.4s, v7.4s, v2.s[1]
         fmla v28.4s, v4.4s, v3.s[1]
         fmla v29.4s, v5.4s, v3.s[1]
         fmla v30.4s, v6.4s, v3.s[1]
         fmla v31.4s, v7.4s, v3.s[1]
         ldp q4, q5, [$4]
         ldp q6, q7, [$4, #32]
         add $4, $4, $5
         fmla v16.4s, v4.4s, v0.s[2]
         fmla v17.4s, v5.4s, v0.s[2]
         fmla v18.4s, v6.4s, v0.s[2]
         fmla v19.4s, v7.4s, v0.s[2]
         fmla v20.4s, v4.4s, v1.s[2]
         fmla v21.4s, v5.4s, v1.s[2]
         fmla v22.4s, v6.4s, v1.s[2]
         fmla v23.4s, v7.4s, v1.s[2]
         fmla v24.4s, v4.4s, v2.s[2]
         fmla v25.4s, v5.4s, v2.s[2]
         fmla v26.4s, v6.4s, v2.s[2]
         fmla v27.4s, v7.4s, v2.s[2]
         fmla v28.4s, v4.4s, v3.s[2]
         fmla v29.4s, v5.4s, v3.s[2]
         fmla v30.4s, v6.4s, v3.s[2]
         fmla v31.4s, v7.4s, v3.s[2]
         ldp q4, q5, [$4]
         ldp q6, q7, [$4, #32]
         add $4, $4, $5
         fmla v16.4s, v4.4s, v0.s[3]
         fmla v17.4s, v5.4s, v0.s[3]
         fmla v18.4s, v6.4s, v0.s[3]
         fmla v19.4s, v7.4s, v0.s[3]
         fmla v20.4s, v4.4s, v1.s[3]
         fmla v21.4s, v5.4s, v1.s[3]
         fmla v22.4s, v6.4s, v1.s[3]
         fmla v23.4s, v7.4s, v1.s[3]
         fmla v24.4s, v4.4s, v2.s[3]
         fmla v25.4s, v5.4s, v2.s[3]
         fmla v26.4s, v6.4s, v2.s[3]
         fmla v27.4s, v7.4s, v2.s[3]
         fmla v28.4s, v4.4s, v3.s[3]
         fmla v29.4s, v5.4s, v3.s[3]
         fmla v30.4s, v6.4s, v3.s[3]
         fmla v31.4s, v7.4s, v3.s[3]
         subs $7, $7, #1
         b.ne 1b
         2:
         ands $6, $6, #3
         b.eq 4f
         3:
         ldr s0, [$0], #4
         ldr s1, [$1], #4
         ldr s2, [$2], #4
         ldr s3, [$3], #4
         ldp q4, q5, [$4]
         ldp q6, q7, [$4, #32]
         add $4, $4, $5
         fmla v16.4s, v4.4s, v0.s[0]
         fmla v17.4s, v5.4s, v0.s[0]
         fmla v18.4s, v6.4s, v0.s[0]
         fmla v19.4s, v7.4s, v0.s[0]
         fmla v20.4s, v4.4s, v1.s[0]
         fmla v21.4s, v5.4s, v1.s[0]
         fmla v22.4s, v6.4s, v1.s[0]
         fmla v23.4s, v7.4s, v1.s[0]
         fmla v24.4s, v4.4s, v2.s[0]
         fmla v25.4s, v5.4s, v2.s[0]
         fmla v26.4s, v6.4s, v2.s[0]
         fmla v27.4s, v7.4s, v2.s[0]
         fmla v28.4s, v4.4s, v3.s[0]
         fmla v29.4s, v5.4s, v3.s[0]
         fmla v30.4s, v6.4s, v3.s[0]
         fmla v31.4s, v7.4s, v3.s[0]
         subs $6, $6, #1
         b.ne 3b
         4:
         ldr s0, [$9, #0]
         fmul v16.4s, v16.4s, v0.s[0]
         fmul v17.4s, v17.4s, v0.s[0]
         fmul v18.4s, v18.4s, v0.s[0]
         fmul v19.4s, v19.4s, v0.s[0]
         fmul v20.4s, v20.4s, v0.s[0]
         fmul v21.4s, v21.4s, v0.s[0]
         fmul v22.4s, v22.4s, v0.s[0]
         fmul v23.4s, v23.4s, v0.s[0]
         fmul v24.4s, v24.4s, v0.s[0]
         fmul v25.4s, v25.4s, v0.s[0]
         fmul v26.4s, v26.4s, v0.s[0]
         fmul v27.4s, v27.4s, v0.s[0]
         fmul v28.4s, v28.4s, v0.s[0]
         fmul v29.4s, v29.4s, v0.s[0]
         fmul v30.4s, v30.4s, v0.s[0]
         fmul v31.4s, v31.4s, v0.s[0]
         ldr $0, [$8, #32]
         ldr $5, [$8, #40]
         ldr $6, [$8, #56]
         cbz $6, 5f
         ldr s1, [$9, #4]
         ldp q4, q5, [$0]
         ldp q6, q7, [$0, #32]
         fmla v16.4s, v4.4s, v1.s[0]
         fmla v17.4s, v5.4s, v1.s[0]
         fmla v18.4s, v6.4s, v1.s[0]
         fmla v19.4s, v7.4s, v1.s[0]
         stp q16, q17, [$0]
         stp q18, q19, [$0, #32]
         add $0, $0, $5
         ldp q4, q5, [$0]
         ldp q6, q7, [$0, #32]
         fmla v20.4s, v4.4s, v1.s[0]
         fmla v21.4s, v5.4s, v1.s[0]
         fmla v22.4s, v6.4s, v1.s[0]
         fmla v23.4s, v7.4s, v1.s[0]
         stp q20, q21, [$0]
         stp q22, q23, [$0, #32]
         add $0, $0, $5
         ldp q4, q5, [$0]
         ldp q6, q7, [$0, #32]
         fmla v24.4s, v4.4s, v1.s[0]
         fmla v25.4s, v5.4s, v1.s[0]
         fmla v26.4s, v6.4s, v1.s[0]
         fmla v27.4s, v7.4s, v1.s[0]
         stp q24, q25, [$0]
         stp q26, q27, [$0, #32]
         add $0, $0, $5
         ldp q4, q5, [$0]
         ldp q6, q7, [$0, #32]
         fmla v28.4s, v4.4s, v1.s[0]
         fmla v29.4s, v5.4s, v1.s[0]
         fmla v30.4s, v6.4s, v1.s[0]
         fmla v31.4s, v7.4s, v1.s[0]
         stp q28, q29, [$0]
         stp q30, q31, [$0, #32]
         add $0, $0, $5
         b 6f
         5:
         stp q16, q17, [$0]
         stp q18, q19, [$0, #32]
         add $0, $0, $5
         stp q20, q21, [$0]
         stp q22, q23, [$0, #32]
         add $0, $0, $5
         stp q24, q25, [$0]
         stp q26, q27, [$0, #32]
         add $0, $0, $5
         stp q28, q29, [$0]
         stp q30, q31, [$0, #32]
         add $0, $0, $5
         6:"
            : "=&r"(a0), "=&r"(a1), "=&r"(a2), "=&r"(a3), "=&r"(bptr), "=&r"(ld), "=&r"(pcnt), "=&r"(groups)
            : "r"(params), "r"(ab_ptr)
            : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", "cc", "memory" : "volatile")
  end

  # One row by 32 columns: eight accumulators in v16-v23, and each `ldr q`
  # of the A row brings four of its k values for `fmla` by lane, so per k it
  # is eight B loads (one row of 32 floats) and eight `fmla`. It runs the
  # rows past the last 4-row group, and every row when m < 4, where the 1 x 4
  # kernel's one accumulator made each step wait on the last.
  def self.gemm_1x32_f32_neon(params : Pointer(UInt64), ab_ptr : Pointer(Float32)) : Nil
    a0 = 0_u64
    bptr = 0_u64
    ldb = 0_u64
    pcnt = 0_u64
    groups = 0_u64
    asm("ldr $0, [$5, #0]
         ldr $1, [$5, #16]
         ldr $2, [$5, #24]
         ldr $3, [$5, #48]
         movi v16.4s, #0
         movi v17.4s, #0
         movi v18.4s, #0
         movi v19.4s, #0
         movi v20.4s, #0
         movi v21.4s, #0
         movi v22.4s, #0
         movi v23.4s, #0
         lsr $4, $3, #2
         cbz $4, 2f
         1:
         ldr q0, [$0], #16
         ldp q4, q5, [$1]
         ldp q6, q7, [$1, #32]
         ldp q1, q2, [$1, #64]
         ldp q3, q24, [$1, #96]
         add $1, $1, $2
         fmla v16.4s, v4.4s, v0.s[0]
         fmla v17.4s, v5.4s, v0.s[0]
         fmla v18.4s, v6.4s, v0.s[0]
         fmla v19.4s, v7.4s, v0.s[0]
         fmla v20.4s, v1.4s, v0.s[0]
         fmla v21.4s, v2.4s, v0.s[0]
         fmla v22.4s, v3.4s, v0.s[0]
         fmla v23.4s, v24.4s, v0.s[0]
         ldp q4, q5, [$1]
         ldp q6, q7, [$1, #32]
         ldp q1, q2, [$1, #64]
         ldp q3, q24, [$1, #96]
         add $1, $1, $2
         fmla v16.4s, v4.4s, v0.s[1]
         fmla v17.4s, v5.4s, v0.s[1]
         fmla v18.4s, v6.4s, v0.s[1]
         fmla v19.4s, v7.4s, v0.s[1]
         fmla v20.4s, v1.4s, v0.s[1]
         fmla v21.4s, v2.4s, v0.s[1]
         fmla v22.4s, v3.4s, v0.s[1]
         fmla v23.4s, v24.4s, v0.s[1]
         ldp q4, q5, [$1]
         ldp q6, q7, [$1, #32]
         ldp q1, q2, [$1, #64]
         ldp q3, q24, [$1, #96]
         add $1, $1, $2
         fmla v16.4s, v4.4s, v0.s[2]
         fmla v17.4s, v5.4s, v0.s[2]
         fmla v18.4s, v6.4s, v0.s[2]
         fmla v19.4s, v7.4s, v0.s[2]
         fmla v20.4s, v1.4s, v0.s[2]
         fmla v21.4s, v2.4s, v0.s[2]
         fmla v22.4s, v3.4s, v0.s[2]
         fmla v23.4s, v24.4s, v0.s[2]
         ldp q4, q5, [$1]
         ldp q6, q7, [$1, #32]
         ldp q1, q2, [$1, #64]
         ldp q3, q24, [$1, #96]
         add $1, $1, $2
         fmla v16.4s, v4.4s, v0.s[3]
         fmla v17.4s, v5.4s, v0.s[3]
         fmla v18.4s, v6.4s, v0.s[3]
         fmla v19.4s, v7.4s, v0.s[3]
         fmla v20.4s, v1.4s, v0.s[3]
         fmla v21.4s, v2.4s, v0.s[3]
         fmla v22.4s, v3.4s, v0.s[3]
         fmla v23.4s, v24.4s, v0.s[3]
         subs $4, $4, #1
         b.ne 1b
         2:
         ands $3, $3, #3
         b.eq 4f
         3:
         ldr s0, [$0], #4
         ldp q4, q5, [$1]
         ldp q6, q7, [$1, #32]
         ldp q1, q2, [$1, #64]
         ldp q3, q24, [$1, #96]
         add $1, $1, $2
         fmla v16.4s, v4.4s, v0.s[0]
         fmla v17.4s, v5.4s, v0.s[0]
         fmla v18.4s, v6.4s, v0.s[0]
         fmla v19.4s, v7.4s, v0.s[0]
         fmla v20.4s, v1.4s, v0.s[0]
         fmla v21.4s, v2.4s, v0.s[0]
         fmla v22.4s, v3.4s, v0.s[0]
         fmla v23.4s, v24.4s, v0.s[0]
         subs $3, $3, #1
         b.ne 3b
         4:
         ldr s0, [$6, #0]
         fmul v16.4s, v16.4s, v0.s[0]
         fmul v17.4s, v17.4s, v0.s[0]
         fmul v18.4s, v18.4s, v0.s[0]
         fmul v19.4s, v19.4s, v0.s[0]
         fmul v20.4s, v20.4s, v0.s[0]
         fmul v21.4s, v21.4s, v0.s[0]
         fmul v22.4s, v22.4s, v0.s[0]
         fmul v23.4s, v23.4s, v0.s[0]
         ldr $0, [$5, #32]
         ldr $3, [$5, #56]
         cbz $3, 5f
         ldr s1, [$6, #4]
         ldp q4, q5, [$0]
         ldp q6, q7, [$0, #32]
         ldp q2, q3, [$0, #64]
         ldp q24, q25, [$0, #96]
         fmla v16.4s, v4.4s, v1.s[0]
         fmla v17.4s, v5.4s, v1.s[0]
         fmla v18.4s, v6.4s, v1.s[0]
         fmla v19.4s, v7.4s, v1.s[0]
         fmla v20.4s, v2.4s, v1.s[0]
         fmla v21.4s, v3.4s, v1.s[0]
         fmla v22.4s, v24.4s, v1.s[0]
         fmla v23.4s, v25.4s, v1.s[0]
         5:
         stp q16, q17, [$0]
         stp q18, q19, [$0, #32]
         stp q20, q21, [$0, #64]
         stp q22, q23, [$0, #96]"
            : "=&r"(a0), "=&r"(bptr), "=&r"(ldb), "=&r"(pcnt), "=&r"(groups)
            : "r"(params), "r"(ab_ptr)
            : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "cc", "memory" : "volatile")
  end

  # One row by 16 columns, for the 16 to 31 columns `gemm_1x32_f32_neon`
  # leaves: four accumulators, four k values per `ldr q` of the A row.
  def self.gemm_1x16_f32_neon(params : Pointer(UInt64), ab_ptr : Pointer(Float32)) : Nil
    a0 = 0_u64
    bptr = 0_u64
    ldb = 0_u64
    pcnt = 0_u64
    groups = 0_u64
    asm("ldr $0, [$5, #0]
         ldr $1, [$5, #16]
         ldr $2, [$5, #24]
         ldr $3, [$5, #48]
         movi v16.4s, #0
         movi v17.4s, #0
         movi v18.4s, #0
         movi v19.4s, #0
         lsr $4, $3, #2
         cbz $4, 2f
         1:
         ldr q0, [$0], #16
         ldp q4, q5, [$1]
         ldp q6, q7, [$1, #32]
         add $1, $1, $2
         fmla v16.4s, v4.4s, v0.s[0]
         fmla v17.4s, v5.4s, v0.s[0]
         fmla v18.4s, v6.4s, v0.s[0]
         fmla v19.4s, v7.4s, v0.s[0]
         ldp q4, q5, [$1]
         ldp q6, q7, [$1, #32]
         add $1, $1, $2
         fmla v16.4s, v4.4s, v0.s[1]
         fmla v17.4s, v5.4s, v0.s[1]
         fmla v18.4s, v6.4s, v0.s[1]
         fmla v19.4s, v7.4s, v0.s[1]
         ldp q4, q5, [$1]
         ldp q6, q7, [$1, #32]
         add $1, $1, $2
         fmla v16.4s, v4.4s, v0.s[2]
         fmla v17.4s, v5.4s, v0.s[2]
         fmla v18.4s, v6.4s, v0.s[2]
         fmla v19.4s, v7.4s, v0.s[2]
         ldp q4, q5, [$1]
         ldp q6, q7, [$1, #32]
         add $1, $1, $2
         fmla v16.4s, v4.4s, v0.s[3]
         fmla v17.4s, v5.4s, v0.s[3]
         fmla v18.4s, v6.4s, v0.s[3]
         fmla v19.4s, v7.4s, v0.s[3]
         subs $4, $4, #1
         b.ne 1b
         2:
         ands $3, $3, #3
         b.eq 4f
         3:
         ldr s0, [$0], #4
         ldp q4, q5, [$1]
         ldp q6, q7, [$1, #32]
         add $1, $1, $2
         fmla v16.4s, v4.4s, v0.s[0]
         fmla v17.4s, v5.4s, v0.s[0]
         fmla v18.4s, v6.4s, v0.s[0]
         fmla v19.4s, v7.4s, v0.s[0]
         subs $3, $3, #1
         b.ne 3b
         4:
         ldr s0, [$6, #0]
         fmul v16.4s, v16.4s, v0.s[0]
         fmul v17.4s, v17.4s, v0.s[0]
         fmul v18.4s, v18.4s, v0.s[0]
         fmul v19.4s, v19.4s, v0.s[0]
         ldr $0, [$5, #32]
         ldr $3, [$5, #56]
         cbz $3, 5f
         ldr s1, [$6, #4]
         ldp q4, q5, [$0]
         ldp q6, q7, [$0, #32]
         fmla v16.4s, v4.4s, v1.s[0]
         fmla v17.4s, v5.4s, v1.s[0]
         fmla v18.4s, v6.4s, v1.s[0]
         fmla v19.4s, v7.4s, v1.s[0]
         5:
         stp q16, q17, [$0]
         stp q18, q19, [$0, #32]"
            : "=&r"(a0), "=&r"(bptr), "=&r"(ldb), "=&r"(pcnt), "=&r"(groups)
            : "r"(params), "r"(ab_ptr)
            : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v16", "v17", "v18", "v19", "cc", "memory" : "volatile")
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

  # 4 x 8 tile, the f64 form of `gemm_4x16_f32_neon`: sixteen accumulators
  # in v16-v31, two k values per `ldr q` of an A row, and per k four B loads
  # (one row of 8 doubles) and sixteen `fmla`, in k order.
  def self.gemm_4x8_f64_neon(params : Pointer(UInt64), ab_ptr : Pointer(Float64)) : Nil
    a0 = 0_u64
    a1 = 0_u64
    a2 = 0_u64
    a3 = 0_u64
    bptr = 0_u64
    ld = 0_u64
    pcnt = 0_u64
    groups = 0_u64
    asm("ldr $0, [$8, #0]
         ldr $5, [$8, #8]
         add $1, $0, $5
         add $2, $1, $5
         add $3, $2, $5
         ldr $4, [$8, #16]
         ldr $5, [$8, #24]
         ldr $6, [$8, #48]
         movi v16.2d, #0
         movi v17.2d, #0
         movi v18.2d, #0
         movi v19.2d, #0
         movi v20.2d, #0
         movi v21.2d, #0
         movi v22.2d, #0
         movi v23.2d, #0
         movi v24.2d, #0
         movi v25.2d, #0
         movi v26.2d, #0
         movi v27.2d, #0
         movi v28.2d, #0
         movi v29.2d, #0
         movi v30.2d, #0
         movi v31.2d, #0
         lsr $7, $6, #1
         cbz $7, 2f
         1:
         ldr q0, [$0], #16
         ldr q1, [$1], #16
         ldr q2, [$2], #16
         ldr q3, [$3], #16
         ldp q4, q5, [$4]
         ldp q6, q7, [$4, #32]
         add $4, $4, $5
         fmla v16.2d, v4.2d, v0.d[0]
         fmla v17.2d, v5.2d, v0.d[0]
         fmla v18.2d, v6.2d, v0.d[0]
         fmla v19.2d, v7.2d, v0.d[0]
         fmla v20.2d, v4.2d, v1.d[0]
         fmla v21.2d, v5.2d, v1.d[0]
         fmla v22.2d, v6.2d, v1.d[0]
         fmla v23.2d, v7.2d, v1.d[0]
         fmla v24.2d, v4.2d, v2.d[0]
         fmla v25.2d, v5.2d, v2.d[0]
         fmla v26.2d, v6.2d, v2.d[0]
         fmla v27.2d, v7.2d, v2.d[0]
         fmla v28.2d, v4.2d, v3.d[0]
         fmla v29.2d, v5.2d, v3.d[0]
         fmla v30.2d, v6.2d, v3.d[0]
         fmla v31.2d, v7.2d, v3.d[0]
         ldp q4, q5, [$4]
         ldp q6, q7, [$4, #32]
         add $4, $4, $5
         fmla v16.2d, v4.2d, v0.d[1]
         fmla v17.2d, v5.2d, v0.d[1]
         fmla v18.2d, v6.2d, v0.d[1]
         fmla v19.2d, v7.2d, v0.d[1]
         fmla v20.2d, v4.2d, v1.d[1]
         fmla v21.2d, v5.2d, v1.d[1]
         fmla v22.2d, v6.2d, v1.d[1]
         fmla v23.2d, v7.2d, v1.d[1]
         fmla v24.2d, v4.2d, v2.d[1]
         fmla v25.2d, v5.2d, v2.d[1]
         fmla v26.2d, v6.2d, v2.d[1]
         fmla v27.2d, v7.2d, v2.d[1]
         fmla v28.2d, v4.2d, v3.d[1]
         fmla v29.2d, v5.2d, v3.d[1]
         fmla v30.2d, v6.2d, v3.d[1]
         fmla v31.2d, v7.2d, v3.d[1]
         subs $7, $7, #1
         b.ne 1b
         2:
         tbz $6, #0, 4f
         ldr d0, [$0], #8
         ldr d1, [$1], #8
         ldr d2, [$2], #8
         ldr d3, [$3], #8
         ldp q4, q5, [$4]
         ldp q6, q7, [$4, #32]
         add $4, $4, $5
         fmla v16.2d, v4.2d, v0.d[0]
         fmla v17.2d, v5.2d, v0.d[0]
         fmla v18.2d, v6.2d, v0.d[0]
         fmla v19.2d, v7.2d, v0.d[0]
         fmla v20.2d, v4.2d, v1.d[0]
         fmla v21.2d, v5.2d, v1.d[0]
         fmla v22.2d, v6.2d, v1.d[0]
         fmla v23.2d, v7.2d, v1.d[0]
         fmla v24.2d, v4.2d, v2.d[0]
         fmla v25.2d, v5.2d, v2.d[0]
         fmla v26.2d, v6.2d, v2.d[0]
         fmla v27.2d, v7.2d, v2.d[0]
         fmla v28.2d, v4.2d, v3.d[0]
         fmla v29.2d, v5.2d, v3.d[0]
         fmla v30.2d, v6.2d, v3.d[0]
         fmla v31.2d, v7.2d, v3.d[0]
         4:
         ldr d0, [$9, #0]
         fmul v16.2d, v16.2d, v0.d[0]
         fmul v17.2d, v17.2d, v0.d[0]
         fmul v18.2d, v18.2d, v0.d[0]
         fmul v19.2d, v19.2d, v0.d[0]
         fmul v20.2d, v20.2d, v0.d[0]
         fmul v21.2d, v21.2d, v0.d[0]
         fmul v22.2d, v22.2d, v0.d[0]
         fmul v23.2d, v23.2d, v0.d[0]
         fmul v24.2d, v24.2d, v0.d[0]
         fmul v25.2d, v25.2d, v0.d[0]
         fmul v26.2d, v26.2d, v0.d[0]
         fmul v27.2d, v27.2d, v0.d[0]
         fmul v28.2d, v28.2d, v0.d[0]
         fmul v29.2d, v29.2d, v0.d[0]
         fmul v30.2d, v30.2d, v0.d[0]
         fmul v31.2d, v31.2d, v0.d[0]
         ldr $0, [$8, #32]
         ldr $5, [$8, #40]
         ldr $6, [$8, #56]
         cbz $6, 5f
         ldr d1, [$9, #8]
         ldp q4, q5, [$0]
         ldp q6, q7, [$0, #32]
         fmla v16.2d, v4.2d, v1.d[0]
         fmla v17.2d, v5.2d, v1.d[0]
         fmla v18.2d, v6.2d, v1.d[0]
         fmla v19.2d, v7.2d, v1.d[0]
         stp q16, q17, [$0]
         stp q18, q19, [$0, #32]
         add $0, $0, $5
         ldp q4, q5, [$0]
         ldp q6, q7, [$0, #32]
         fmla v20.2d, v4.2d, v1.d[0]
         fmla v21.2d, v5.2d, v1.d[0]
         fmla v22.2d, v6.2d, v1.d[0]
         fmla v23.2d, v7.2d, v1.d[0]
         stp q20, q21, [$0]
         stp q22, q23, [$0, #32]
         add $0, $0, $5
         ldp q4, q5, [$0]
         ldp q6, q7, [$0, #32]
         fmla v24.2d, v4.2d, v1.d[0]
         fmla v25.2d, v5.2d, v1.d[0]
         fmla v26.2d, v6.2d, v1.d[0]
         fmla v27.2d, v7.2d, v1.d[0]
         stp q24, q25, [$0]
         stp q26, q27, [$0, #32]
         add $0, $0, $5
         ldp q4, q5, [$0]
         ldp q6, q7, [$0, #32]
         fmla v28.2d, v4.2d, v1.d[0]
         fmla v29.2d, v5.2d, v1.d[0]
         fmla v30.2d, v6.2d, v1.d[0]
         fmla v31.2d, v7.2d, v1.d[0]
         stp q28, q29, [$0]
         stp q30, q31, [$0, #32]
         add $0, $0, $5
         b 6f
         5:
         stp q16, q17, [$0]
         stp q18, q19, [$0, #32]
         add $0, $0, $5
         stp q20, q21, [$0]
         stp q22, q23, [$0, #32]
         add $0, $0, $5
         stp q24, q25, [$0]
         stp q26, q27, [$0, #32]
         add $0, $0, $5
         stp q28, q29, [$0]
         stp q30, q31, [$0, #32]
         add $0, $0, $5
         6:"
            : "=&r"(a0), "=&r"(a1), "=&r"(a2), "=&r"(a3), "=&r"(bptr), "=&r"(ld), "=&r"(pcnt), "=&r"(groups)
            : "r"(params), "r"(ab_ptr)
            : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", "cc", "memory" : "volatile")
  end

  # One row by 16 columns, the f64 form of `gemm_1x32_f32_neon`: eight
  # accumulators, two k values per `ldr q` of the A row.
  def self.gemm_1x16_f64_neon(params : Pointer(UInt64), ab_ptr : Pointer(Float64)) : Nil
    a0 = 0_u64
    bptr = 0_u64
    ldb = 0_u64
    pcnt = 0_u64
    groups = 0_u64
    asm("ldr $0, [$5, #0]
         ldr $1, [$5, #16]
         ldr $2, [$5, #24]
         ldr $3, [$5, #48]
         movi v16.2d, #0
         movi v17.2d, #0
         movi v18.2d, #0
         movi v19.2d, #0
         movi v20.2d, #0
         movi v21.2d, #0
         movi v22.2d, #0
         movi v23.2d, #0
         lsr $4, $3, #1
         cbz $4, 2f
         1:
         ldr q0, [$0], #16
         ldp q4, q5, [$1]
         ldp q6, q7, [$1, #32]
         ldp q1, q2, [$1, #64]
         ldp q3, q24, [$1, #96]
         add $1, $1, $2
         fmla v16.2d, v4.2d, v0.d[0]
         fmla v17.2d, v5.2d, v0.d[0]
         fmla v18.2d, v6.2d, v0.d[0]
         fmla v19.2d, v7.2d, v0.d[0]
         fmla v20.2d, v1.2d, v0.d[0]
         fmla v21.2d, v2.2d, v0.d[0]
         fmla v22.2d, v3.2d, v0.d[0]
         fmla v23.2d, v24.2d, v0.d[0]
         ldp q4, q5, [$1]
         ldp q6, q7, [$1, #32]
         ldp q1, q2, [$1, #64]
         ldp q3, q24, [$1, #96]
         add $1, $1, $2
         fmla v16.2d, v4.2d, v0.d[1]
         fmla v17.2d, v5.2d, v0.d[1]
         fmla v18.2d, v6.2d, v0.d[1]
         fmla v19.2d, v7.2d, v0.d[1]
         fmla v20.2d, v1.2d, v0.d[1]
         fmla v21.2d, v2.2d, v0.d[1]
         fmla v22.2d, v3.2d, v0.d[1]
         fmla v23.2d, v24.2d, v0.d[1]
         subs $4, $4, #1
         b.ne 1b
         2:
         tbz $3, #0, 4f
         ldr d0, [$0], #8
         ldp q4, q5, [$1]
         ldp q6, q7, [$1, #32]
         ldp q1, q2, [$1, #64]
         ldp q3, q24, [$1, #96]
         add $1, $1, $2
         fmla v16.2d, v4.2d, v0.d[0]
         fmla v17.2d, v5.2d, v0.d[0]
         fmla v18.2d, v6.2d, v0.d[0]
         fmla v19.2d, v7.2d, v0.d[0]
         fmla v20.2d, v1.2d, v0.d[0]
         fmla v21.2d, v2.2d, v0.d[0]
         fmla v22.2d, v3.2d, v0.d[0]
         fmla v23.2d, v24.2d, v0.d[0]
         4:
         ldr d0, [$6, #0]
         fmul v16.2d, v16.2d, v0.d[0]
         fmul v17.2d, v17.2d, v0.d[0]
         fmul v18.2d, v18.2d, v0.d[0]
         fmul v19.2d, v19.2d, v0.d[0]
         fmul v20.2d, v20.2d, v0.d[0]
         fmul v21.2d, v21.2d, v0.d[0]
         fmul v22.2d, v22.2d, v0.d[0]
         fmul v23.2d, v23.2d, v0.d[0]
         ldr $0, [$5, #32]
         ldr $3, [$5, #56]
         cbz $3, 5f
         ldr d1, [$6, #8]
         ldp q4, q5, [$0]
         ldp q6, q7, [$0, #32]
         ldp q2, q3, [$0, #64]
         ldp q24, q25, [$0, #96]
         fmla v16.2d, v4.2d, v1.d[0]
         fmla v17.2d, v5.2d, v1.d[0]
         fmla v18.2d, v6.2d, v1.d[0]
         fmla v19.2d, v7.2d, v1.d[0]
         fmla v20.2d, v2.2d, v1.d[0]
         fmla v21.2d, v3.2d, v1.d[0]
         fmla v22.2d, v24.2d, v1.d[0]
         fmla v23.2d, v25.2d, v1.d[0]
         5:
         stp q16, q17, [$0]
         stp q18, q19, [$0, #32]
         stp q20, q21, [$0, #64]
         stp q22, q23, [$0, #96]"
            : "=&r"(a0), "=&r"(bptr), "=&r"(ldb), "=&r"(pcnt), "=&r"(groups)
            : "r"(params), "r"(ab_ptr)
            : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "cc", "memory" : "volatile")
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
