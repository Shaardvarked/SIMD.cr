# AArch64 NEON normalization kernels (`rmsnorm_f32/f64`, `layernorm_f32/f64`).
#
# Uses AAPCS64 caller-saved registers `v0..v7` and `v16..v31`, never `v8..v15`, earlyclobber `"=&r"`
# loop indices, and `"cc", "memory" : "volatile"`.

# :nodoc:
module SIMD::ARM::NEON::Normalization
  # From these lengths the sum, sum-of-squares and centered sum-of-squares
  # kernels run their eight-accumulator versions (`*_wide`), out of line so
  # that the inlined kernels of shorter inputs keep their code. The kernels
  # below keep two accumulators (Float32, one per widened half) or one
  # (Float64), so each `fadd` or `fmla` waited for the one before it. On the
  # M5 Pro `rmsnorm` and `layernorm` ran 1.31-2.07x as fast from 128 Float32
  # elements and 2.47-3.89x from 128 Float64; below the floors the medians
  # read 0.89-1.07, `layernorm_f32` at 64 elements 1.6 ns slower
  # (`docs/history/BENCHMARKS.md`).
  private NORM_WIDE_MIN_F32 = 128
  private NORM_WIDE_MIN_F64 =  16

  # =========================================================================
  # Reductions: sum_f32 (widened to Float64), sum_f64
  # =========================================================================

  def self.sum_f32_neon(src : Pointer(Float32), len : Int32) : Float64
    return sum_f32_neon_wide(src, len) if len >= NORM_WIDE_MIN_F32
    vec_limit = (len & ~3).to_i64 * 4_i64
    return 0.0_f64 if vec_limit == 0
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    off = 0_i64
    asm("mov $0, #0
         movi v0.2d, #0
         movi v4.2d, #0
         1:
         ldr q1, [$1, $0]
         fcvtl v2.2d, v1.2s
         fcvtl2 v3.2d, v1.4s
         fadd v0.2d, v0.2d, v2.2d
         fadd v4.2d, v4.2d, v3.2d
         add $0, $0, #16
         cmp $0, $2
         b.lo 1b
         fadd v0.2d, v0.2d, v4.2d
         faddp d0, v0.2d
         str d0, [$3]"
            : "=&r"(off)
            : "r"(src), "r"(vec_limit), "r"(out_ptr)
            : "v0", "v1", "v2", "v3", "v4", "cc", "memory" : "volatile")
    out_val
  end

  # `sum_f32_neon` from `NORM_WIDE_MIN_F32` elements: 64 bytes a step
  # into eight accumulators, then 16 bytes a step into one.
  @[NoInline]
  def self.sum_f32_neon_wide(src : Pointer(Float32), len : Int32) : Float64
    vec_limit = (len & ~3).to_i64 * 4_i64
    big = vec_limit & ~63_i64
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    off = 0_i64
    asm("mov $0, #0
         movi v16.2d, #0
         movi v17.2d, #0
         movi v18.2d, #0
         movi v19.2d, #0
         movi v20.2d, #0
         movi v21.2d, #0
         movi v22.2d, #0
         movi v23.2d, #0
         cbz $3, 2f
         1:
         add x9, $1, $0
         ldp q24, q25, [x9]
         ldp q26, q27, [x9, #32]
         fcvtl v0.2d, v24.2s
         fadd v16.2d, v16.2d, v0.2d
         fcvtl2 v1.2d, v24.4s
         fadd v17.2d, v17.2d, v1.2d
         fcvtl v2.2d, v25.2s
         fadd v18.2d, v18.2d, v2.2d
         fcvtl2 v3.2d, v25.4s
         fadd v19.2d, v19.2d, v3.2d
         fcvtl v4.2d, v26.2s
         fadd v20.2d, v20.2d, v4.2d
         fcvtl2 v5.2d, v26.4s
         fadd v21.2d, v21.2d, v5.2d
         fcvtl v0.2d, v27.2s
         fadd v22.2d, v22.2d, v0.2d
         fcvtl2 v1.2d, v27.4s
         fadd v23.2d, v23.2d, v1.2d
         add $0, $0, #64
         cmp $0, $3
         b.lo 1b
         fadd v16.2d, v16.2d, v20.2d
         fadd v17.2d, v17.2d, v21.2d
         fadd v18.2d, v18.2d, v22.2d
         fadd v19.2d, v19.2d, v23.2d
         fadd v16.2d, v16.2d, v18.2d
         fadd v17.2d, v17.2d, v19.2d
         fadd v16.2d, v16.2d, v17.2d
         2:
         cmp $0, $2
         b.hs 4f
         3:
         ldr q24, [$1, $0]
         fcvtl v0.2d, v24.2s
         fcvtl2 v1.2d, v24.4s
         fadd v16.2d, v16.2d, v0.2d
         fadd v16.2d, v16.2d, v1.2d
         add $0, $0, #16
         cmp $0, $2
         b.lo 3b
         4:
         faddp d16, v16.2d
         str d16, [$4]"
            : "=&r"(off)
            : "r"(src), "r"(vec_limit), "r"(big), "r"(out_ptr)
            : "x9", "v0", "v1", "v2", "v3", "v4", "v5", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "cc", "memory" : "volatile")
    out_val
  end

  def self.sum_f64_neon(src : Pointer(Float64), len : Int32) : Float64
    return sum_f64_neon_wide(src, len) if len >= NORM_WIDE_MIN_F64
    vec_limit = (len & ~1).to_i64 * 8_i64
    return 0.0_f64 if vec_limit == 0
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    off = 0_i64
    asm("mov $0, #0
         movi v0.2d, #0
         1:
         ldr q1, [$1, $0]
         fadd v0.2d, v0.2d, v1.2d
         add $0, $0, #16
         cmp $0, $2
         b.lo 1b
         faddp d0, v0.2d
         str d0, [$3]"
            : "=&r"(off)
            : "r"(src), "r"(vec_limit), "r"(out_ptr)
            : "v0", "v1", "cc", "memory" : "volatile")
    out_val
  end

  # `sum_f64_neon` from `NORM_WIDE_MIN_F64` elements: 128 bytes a step
  # into eight accumulators, then 16 bytes a step into one.
  @[NoInline]
  def self.sum_f64_neon_wide(src : Pointer(Float64), len : Int32) : Float64
    vec_limit = (len & ~1).to_i64 * 8_i64
    big = vec_limit & ~127_i64
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    off = 0_i64
    asm("mov $0, #0
         movi v16.2d, #0
         movi v17.2d, #0
         movi v18.2d, #0
         movi v19.2d, #0
         movi v20.2d, #0
         movi v21.2d, #0
         movi v22.2d, #0
         movi v23.2d, #0
         cbz $3, 2f
         1:
         add x9, $1, $0
         ldp q24, q25, [x9]
         ldp q26, q27, [x9, #32]
         ldp q28, q29, [x9, #64]
         ldp q30, q31, [x9, #96]
         fadd v16.2d, v16.2d, v24.2d
         fadd v17.2d, v17.2d, v25.2d
         fadd v18.2d, v18.2d, v26.2d
         fadd v19.2d, v19.2d, v27.2d
         fadd v20.2d, v20.2d, v28.2d
         fadd v21.2d, v21.2d, v29.2d
         fadd v22.2d, v22.2d, v30.2d
         fadd v23.2d, v23.2d, v31.2d
         add $0, $0, #128
         cmp $0, $3
         b.lo 1b
         fadd v16.2d, v16.2d, v20.2d
         fadd v17.2d, v17.2d, v21.2d
         fadd v18.2d, v18.2d, v22.2d
         fadd v19.2d, v19.2d, v23.2d
         fadd v16.2d, v16.2d, v18.2d
         fadd v17.2d, v17.2d, v19.2d
         fadd v16.2d, v16.2d, v17.2d
         2:
         cmp $0, $2
         b.hs 4f
         3:
         ldr q24, [$1, $0]
         fadd v16.2d, v16.2d, v24.2d
         add $0, $0, #16
         cmp $0, $2
         b.lo 3b
         4:
         faddp d16, v16.2d
         str d16, [$4]"
            : "=&r"(off)
            : "r"(src), "r"(vec_limit), "r"(big), "r"(out_ptr)
            : "x9", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", "cc", "memory" : "volatile")
    out_val
  end

  # =========================================================================
  # Reductions: sum_sq_f32 (widened to Float64), sum_sq_f64
  # =========================================================================

  def self.sum_sq_f32_neon(src : Pointer(Float32), len : Int32) : Float64
    return sum_sq_f32_neon_wide(src, len) if len >= NORM_WIDE_MIN_F32
    vec_limit = (len & ~3).to_i64 * 4_i64
    return 0.0_f64 if vec_limit == 0
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    off = 0_i64
    asm("mov $0, #0
         movi v0.2d, #0
         movi v4.2d, #0
         1:
         ldr q1, [$1, $0]
         fcvtl v2.2d, v1.2s
         fcvtl2 v3.2d, v1.4s
         fmla v0.2d, v2.2d, v2.2d
         fmla v4.2d, v3.2d, v3.2d
         add $0, $0, #16
         cmp $0, $2
         b.lo 1b
         fadd v0.2d, v0.2d, v4.2d
         faddp d0, v0.2d
         str d0, [$3]"
            : "=&r"(off)
            : "r"(src), "r"(vec_limit), "r"(out_ptr)
            : "v0", "v1", "v2", "v3", "v4", "cc", "memory" : "volatile")
    out_val
  end

  # `sum_sq_f32_neon` from `NORM_WIDE_MIN_F32` elements: 64 bytes a step
  # into eight accumulators, then 16 bytes a step into one.
  @[NoInline]
  def self.sum_sq_f32_neon_wide(src : Pointer(Float32), len : Int32) : Float64
    vec_limit = (len & ~3).to_i64 * 4_i64
    big = vec_limit & ~63_i64
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    off = 0_i64
    asm("mov $0, #0
         movi v16.2d, #0
         movi v17.2d, #0
         movi v18.2d, #0
         movi v19.2d, #0
         movi v20.2d, #0
         movi v21.2d, #0
         movi v22.2d, #0
         movi v23.2d, #0
         cbz $3, 2f
         1:
         add x9, $1, $0
         ldp q24, q25, [x9]
         ldp q26, q27, [x9, #32]
         fcvtl v0.2d, v24.2s
         fmla v16.2d, v0.2d, v0.2d
         fcvtl2 v1.2d, v24.4s
         fmla v17.2d, v1.2d, v1.2d
         fcvtl v2.2d, v25.2s
         fmla v18.2d, v2.2d, v2.2d
         fcvtl2 v3.2d, v25.4s
         fmla v19.2d, v3.2d, v3.2d
         fcvtl v4.2d, v26.2s
         fmla v20.2d, v4.2d, v4.2d
         fcvtl2 v5.2d, v26.4s
         fmla v21.2d, v5.2d, v5.2d
         fcvtl v0.2d, v27.2s
         fmla v22.2d, v0.2d, v0.2d
         fcvtl2 v1.2d, v27.4s
         fmla v23.2d, v1.2d, v1.2d
         add $0, $0, #64
         cmp $0, $3
         b.lo 1b
         fadd v16.2d, v16.2d, v20.2d
         fadd v17.2d, v17.2d, v21.2d
         fadd v18.2d, v18.2d, v22.2d
         fadd v19.2d, v19.2d, v23.2d
         fadd v16.2d, v16.2d, v18.2d
         fadd v17.2d, v17.2d, v19.2d
         fadd v16.2d, v16.2d, v17.2d
         2:
         cmp $0, $2
         b.hs 4f
         3:
         ldr q24, [$1, $0]
         fcvtl v0.2d, v24.2s
         fcvtl2 v1.2d, v24.4s
         fmla v16.2d, v0.2d, v0.2d
         fmla v16.2d, v1.2d, v1.2d
         add $0, $0, #16
         cmp $0, $2
         b.lo 3b
         4:
         faddp d16, v16.2d
         str d16, [$4]"
            : "=&r"(off)
            : "r"(src), "r"(vec_limit), "r"(big), "r"(out_ptr)
            : "x9", "v0", "v1", "v2", "v3", "v4", "v5", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "cc", "memory" : "volatile")
    out_val
  end

  def self.sum_sq_f64_neon(src : Pointer(Float64), len : Int32) : Float64
    return sum_sq_f64_neon_wide(src, len) if len >= NORM_WIDE_MIN_F64
    vec_limit = (len & ~1).to_i64 * 8_i64
    return 0.0_f64 if vec_limit == 0
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    off = 0_i64
    asm("mov $0, #0
         movi v0.2d, #0
         1:
         ldr q1, [$1, $0]
         fmla v0.2d, v1.2d, v1.2d
         add $0, $0, #16
         cmp $0, $2
         b.lo 1b
         faddp d0, v0.2d
         str d0, [$3]"
            : "=&r"(off)
            : "r"(src), "r"(vec_limit), "r"(out_ptr)
            : "v0", "v1", "cc", "memory" : "volatile")
    out_val
  end

  # `sum_sq_f64_neon` from `NORM_WIDE_MIN_F64` elements: 128 bytes a step
  # into eight accumulators, then 16 bytes a step into one.
  @[NoInline]
  def self.sum_sq_f64_neon_wide(src : Pointer(Float64), len : Int32) : Float64
    vec_limit = (len & ~1).to_i64 * 8_i64
    big = vec_limit & ~127_i64
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    off = 0_i64
    asm("mov $0, #0
         movi v16.2d, #0
         movi v17.2d, #0
         movi v18.2d, #0
         movi v19.2d, #0
         movi v20.2d, #0
         movi v21.2d, #0
         movi v22.2d, #0
         movi v23.2d, #0
         cbz $3, 2f
         1:
         add x9, $1, $0
         ldp q24, q25, [x9]
         ldp q26, q27, [x9, #32]
         ldp q28, q29, [x9, #64]
         ldp q30, q31, [x9, #96]
         fmla v16.2d, v24.2d, v24.2d
         fmla v17.2d, v25.2d, v25.2d
         fmla v18.2d, v26.2d, v26.2d
         fmla v19.2d, v27.2d, v27.2d
         fmla v20.2d, v28.2d, v28.2d
         fmla v21.2d, v29.2d, v29.2d
         fmla v22.2d, v30.2d, v30.2d
         fmla v23.2d, v31.2d, v31.2d
         add $0, $0, #128
         cmp $0, $3
         b.lo 1b
         fadd v16.2d, v16.2d, v20.2d
         fadd v17.2d, v17.2d, v21.2d
         fadd v18.2d, v18.2d, v22.2d
         fadd v19.2d, v19.2d, v23.2d
         fadd v16.2d, v16.2d, v18.2d
         fadd v17.2d, v17.2d, v19.2d
         fadd v16.2d, v16.2d, v17.2d
         2:
         cmp $0, $2
         b.hs 4f
         3:
         ldr q24, [$1, $0]
         fmla v16.2d, v24.2d, v24.2d
         add $0, $0, #16
         cmp $0, $2
         b.lo 3b
         4:
         faddp d16, v16.2d
         str d16, [$4]"
            : "=&r"(off)
            : "r"(src), "r"(vec_limit), "r"(big), "r"(out_ptr)
            : "x9", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", "cc", "memory" : "volatile")
    out_val
  end

  # =========================================================================
  # Reductions: sum_centered_sq_f32 (widened to Float64), sum_centered_sq_f64
  # =========================================================================

  def self.sum_centered_sq_f32_neon(src : Pointer(Float32), len : Int32, mean : Float64) : Float64
    return sum_centered_sq_f32_neon_wide(src, len, mean) if len >= NORM_WIDE_MIN_F32
    vec_limit = (len & ~3).to_i64 * 4_i64
    return 0.0_f64 if vec_limit == 0
    m = mean
    m_ptr = pointerof(m)
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    off = 0_i64
    asm("mov $0, #0
         movi v0.2d, #0
         movi v4.2d, #0
         ldr d5, [$3]
         dup v5.2d, v5.d[0]
         1:
         ldr q1, [$1, $0]
         fcvtl v2.2d, v1.2s
         fcvtl2 v3.2d, v1.4s
         fsub v2.2d, v2.2d, v5.2d
         fsub v3.2d, v3.2d, v5.2d
         fmla v0.2d, v2.2d, v2.2d
         fmla v4.2d, v3.2d, v3.2d
         add $0, $0, #16
         cmp $0, $2
         b.lo 1b
         fadd v0.2d, v0.2d, v4.2d
         faddp d0, v0.2d
         str d0, [$4]"
            : "=&r"(off)
            : "r"(src), "r"(vec_limit), "r"(m_ptr), "r"(out_ptr)
            : "v0", "v1", "v2", "v3", "v4", "v5", "cc", "memory" : "volatile")
    out_val
  end

  # `sum_centered_sq_f32_neon` from `NORM_WIDE_MIN_F32` elements: 64 bytes a step
  # into eight accumulators, then 16 bytes a step into one.
  @[NoInline]
  def self.sum_centered_sq_f32_neon_wide(src : Pointer(Float32), len : Int32, mean : Float64) : Float64
    vec_limit = (len & ~3).to_i64 * 4_i64
    big = vec_limit & ~63_i64
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    m = mean
    m_ptr = pointerof(m)
    off = 0_i64
    asm("mov $0, #0
         movi v16.2d, #0
         movi v17.2d, #0
         movi v18.2d, #0
         movi v19.2d, #0
         movi v20.2d, #0
         movi v21.2d, #0
         movi v22.2d, #0
         movi v23.2d, #0
         ldr d7, [$4]
         dup v7.2d, v7.d[0]
         cbz $3, 2f
         1:
         add x9, $1, $0
         ldp q24, q25, [x9]
         ldp q26, q27, [x9, #32]
         fcvtl v0.2d, v24.2s
         fsub v0.2d, v0.2d, v7.2d
         fmla v16.2d, v0.2d, v0.2d
         fcvtl2 v1.2d, v24.4s
         fsub v1.2d, v1.2d, v7.2d
         fmla v17.2d, v1.2d, v1.2d
         fcvtl v2.2d, v25.2s
         fsub v2.2d, v2.2d, v7.2d
         fmla v18.2d, v2.2d, v2.2d
         fcvtl2 v3.2d, v25.4s
         fsub v3.2d, v3.2d, v7.2d
         fmla v19.2d, v3.2d, v3.2d
         fcvtl v4.2d, v26.2s
         fsub v4.2d, v4.2d, v7.2d
         fmla v20.2d, v4.2d, v4.2d
         fcvtl2 v5.2d, v26.4s
         fsub v5.2d, v5.2d, v7.2d
         fmla v21.2d, v5.2d, v5.2d
         fcvtl v0.2d, v27.2s
         fsub v0.2d, v0.2d, v7.2d
         fmla v22.2d, v0.2d, v0.2d
         fcvtl2 v1.2d, v27.4s
         fsub v1.2d, v1.2d, v7.2d
         fmla v23.2d, v1.2d, v1.2d
         add $0, $0, #64
         cmp $0, $3
         b.lo 1b
         fadd v16.2d, v16.2d, v20.2d
         fadd v17.2d, v17.2d, v21.2d
         fadd v18.2d, v18.2d, v22.2d
         fadd v19.2d, v19.2d, v23.2d
         fadd v16.2d, v16.2d, v18.2d
         fadd v17.2d, v17.2d, v19.2d
         fadd v16.2d, v16.2d, v17.2d
         2:
         cmp $0, $2
         b.hs 4f
         3:
         ldr q24, [$1, $0]
         fcvtl v0.2d, v24.2s
         fcvtl2 v1.2d, v24.4s
         fsub v0.2d, v0.2d, v7.2d
         fmla v16.2d, v0.2d, v0.2d
         fsub v1.2d, v1.2d, v7.2d
         fmla v16.2d, v1.2d, v1.2d
         add $0, $0, #16
         cmp $0, $2
         b.lo 3b
         4:
         faddp d16, v16.2d
         str d16, [$5]"
            : "=&r"(off)
            : "r"(src), "r"(vec_limit), "r"(big), "r"(m_ptr), "r"(out_ptr)
            : "x9", "v0", "v1", "v2", "v3", "v4", "v5", "v7", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "cc", "memory" : "volatile")
    out_val
  end

  def self.sum_centered_sq_f64_neon(src : Pointer(Float64), len : Int32, mean : Float64) : Float64
    return sum_centered_sq_f64_neon_wide(src, len, mean) if len >= NORM_WIDE_MIN_F64
    vec_limit = (len & ~1).to_i64 * 8_i64
    return 0.0_f64 if vec_limit == 0
    m = mean
    m_ptr = pointerof(m)
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    off = 0_i64
    asm("mov $0, #0
         movi v0.2d, #0
         ldr d2, [$3]
         dup v2.2d, v2.d[0]
         1:
         ldr q1, [$1, $0]
         fsub v1.2d, v1.2d, v2.2d
         fmla v0.2d, v1.2d, v1.2d
         add $0, $0, #16
         cmp $0, $2
         b.lo 1b
         faddp d0, v0.2d
         str d0, [$4]"
            : "=&r"(off)
            : "r"(src), "r"(vec_limit), "r"(m_ptr), "r"(out_ptr)
            : "v0", "v1", "v2", "cc", "memory" : "volatile")
    out_val
  end

  # `sum_centered_sq_f64_neon` from `NORM_WIDE_MIN_F64` elements: 128 bytes a step
  # into eight accumulators, then 16 bytes a step into one.
  @[NoInline]
  def self.sum_centered_sq_f64_neon_wide(src : Pointer(Float64), len : Int32, mean : Float64) : Float64
    vec_limit = (len & ~1).to_i64 * 8_i64
    big = vec_limit & ~127_i64
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    m = mean
    m_ptr = pointerof(m)
    off = 0_i64
    asm("mov $0, #0
         movi v16.2d, #0
         movi v17.2d, #0
         movi v18.2d, #0
         movi v19.2d, #0
         movi v20.2d, #0
         movi v21.2d, #0
         movi v22.2d, #0
         movi v23.2d, #0
         ldr d7, [$4]
         dup v7.2d, v7.d[0]
         cbz $3, 2f
         1:
         add x9, $1, $0
         ldp q24, q25, [x9]
         ldp q26, q27, [x9, #32]
         ldp q28, q29, [x9, #64]
         ldp q30, q31, [x9, #96]
         fsub v24.2d, v24.2d, v7.2d
         fmla v16.2d, v24.2d, v24.2d
         fsub v25.2d, v25.2d, v7.2d
         fmla v17.2d, v25.2d, v25.2d
         fsub v26.2d, v26.2d, v7.2d
         fmla v18.2d, v26.2d, v26.2d
         fsub v27.2d, v27.2d, v7.2d
         fmla v19.2d, v27.2d, v27.2d
         fsub v28.2d, v28.2d, v7.2d
         fmla v20.2d, v28.2d, v28.2d
         fsub v29.2d, v29.2d, v7.2d
         fmla v21.2d, v29.2d, v29.2d
         fsub v30.2d, v30.2d, v7.2d
         fmla v22.2d, v30.2d, v30.2d
         fsub v31.2d, v31.2d, v7.2d
         fmla v23.2d, v31.2d, v31.2d
         add $0, $0, #128
         cmp $0, $3
         b.lo 1b
         fadd v16.2d, v16.2d, v20.2d
         fadd v17.2d, v17.2d, v21.2d
         fadd v18.2d, v18.2d, v22.2d
         fadd v19.2d, v19.2d, v23.2d
         fadd v16.2d, v16.2d, v18.2d
         fadd v17.2d, v17.2d, v19.2d
         fadd v16.2d, v16.2d, v17.2d
         2:
         cmp $0, $2
         b.hs 4f
         3:
         ldr q24, [$1, $0]
         fsub v24.2d, v24.2d, v7.2d
         fmla v16.2d, v24.2d, v24.2d
         add $0, $0, #16
         cmp $0, $2
         b.lo 3b
         4:
         faddp d16, v16.2d
         str d16, [$5]"
            : "=&r"(off)
            : "r"(src), "r"(vec_limit), "r"(big), "r"(m_ptr), "r"(out_ptr)
            : "x9", "v7", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", "cc", "memory" : "volatile")
    out_val
  end

  # =========================================================================
  # RMSNorm scale passes: Float32 and Float64
  # =========================================================================

  def self.rmsnorm_scale_f32_neon(dst : Pointer(Float32), src : Pointer(Float32), len : Int32, inv_rms : Float64) : Int32
    vec_count = len & ~3
    return 0 if vec_count == 0
    vec_bytes = vec_count.to_i64 * 4_i64
    sc = inv_rms
    sc_ptr = pointerof(sc)
    off = 0_i64
    asm("mov $0, #0
         ldr d1, [$4]
         dup v1.2d, v1.d[0]
         1:
         ldr q0, [$2, $0]
         fcvtl v2.2d, v0.2s
         fcvtl2 v3.2d, v0.4s
         fmul v2.2d, v2.2d, v1.2d
         fmul v3.2d, v3.2d, v1.2d
         fcvtn v0.2s, v2.2d
         fcvtn2 v0.4s, v3.2d
         str q0, [$1, $0]
         add $0, $0, #16
         cmp $0, $3
         b.lo 1b"
            : "=&r"(off)
            : "r"(dst), "r"(src), "r"(vec_bytes), "r"(sc_ptr)
            : "v0", "v1", "v2", "v3", "cc", "memory" : "volatile")
    vec_count
  end

  def self.rmsnorm_scale_w_f32_neon(dst : Pointer(Float32), src : Pointer(Float32), weight : Pointer(Float32), len : Int32, inv_rms : Float64) : Int32
    vec_count = len & ~3
    return 0 if vec_count == 0
    vec_bytes = vec_count.to_i64 * 4_i64
    sc = inv_rms
    sc_ptr = pointerof(sc)
    off = 0_i64
    asm("mov $0, #0
         ldr d1, [$5]
         dup v1.2d, v1.d[0]
         1:
         ldr q0, [$2, $0]
         fcvtl v2.2d, v0.2s
         fcvtl2 v3.2d, v0.4s
         fmul v2.2d, v2.2d, v1.2d
         fmul v3.2d, v3.2d, v1.2d
         fcvtn v0.2s, v2.2d
         fcvtn2 v0.4s, v3.2d
         ldr q4, [$3, $0]
         fmul v0.4s, v0.4s, v4.4s
         str q0, [$1, $0]
         add $0, $0, #16
         cmp $0, $4
         b.lo 1b"
            : "=&r"(off)
            : "r"(dst), "r"(src), "r"(weight), "r"(vec_bytes), "r"(sc_ptr)
            : "v0", "v1", "v2", "v3", "v4", "cc", "memory" : "volatile")
    vec_count
  end

  def self.rmsnorm_scale_f64_neon(dst : Pointer(Float64), src : Pointer(Float64), len : Int32, inv_rms : Float64) : Int32
    vec_count = len & ~1
    return 0 if vec_count == 0
    vec_bytes = vec_count.to_i64 * 8_i64
    sc = inv_rms
    sc_ptr = pointerof(sc)
    off = 0_i64
    asm("mov $0, #0
         ldr d1, [$4]
         dup v1.2d, v1.d[0]
         1:
         ldr q0, [$2, $0]
         fmul v0.2d, v0.2d, v1.2d
         str q0, [$1, $0]
         add $0, $0, #16
         cmp $0, $3
         b.lo 1b"
            : "=&r"(off)
            : "r"(dst), "r"(src), "r"(vec_bytes), "r"(sc_ptr)
            : "v0", "v1", "cc", "memory" : "volatile")
    vec_count
  end

  def self.rmsnorm_scale_w_f64_neon(dst : Pointer(Float64), src : Pointer(Float64), weight : Pointer(Float64), len : Int32, inv_rms : Float64) : Int32
    vec_count = len & ~1
    return 0 if vec_count == 0
    vec_bytes = vec_count.to_i64 * 8_i64
    sc = inv_rms
    sc_ptr = pointerof(sc)
    off = 0_i64
    asm("mov $0, #0
         ldr d1, [$5]
         dup v1.2d, v1.d[0]
         1:
         ldr q0, [$2, $0]
         fmul v0.2d, v0.2d, v1.2d
         ldr q2, [$3, $0]
         fmul v0.2d, v0.2d, v2.2d
         str q0, [$1, $0]
         add $0, $0, #16
         cmp $0, $4
         b.lo 1b"
            : "=&r"(off)
            : "r"(dst), "r"(src), "r"(weight), "r"(vec_bytes), "r"(sc_ptr)
            : "v0", "v1", "v2", "cc", "memory" : "volatile")
    vec_count
  end

  # =========================================================================
  # LayerNorm affine passes: Float32
  # =========================================================================

  def self.layernorm_affine_f32_neon(dst : Pointer(Float32), src : Pointer(Float32), len : Int32, mean : Float64, inv_std : Float64) : Int32
    vec_count = len & ~3
    return 0 if vec_count == 0
    vec_bytes = vec_count.to_i64 * 4_i64
    params = StaticArray[mean, inv_std]
    p_ptr = params.to_unsafe
    off = 0_i64
    asm("mov $0, #0
         ldr q4, [$4]
         dup v5.2d, v4.d[1]
         dup v4.2d, v4.d[0]
         1:
         ldr q0, [$2, $0]
         fcvtl v2.2d, v0.2s
         fcvtl2 v3.2d, v0.4s
         fsub v2.2d, v2.2d, v4.2d
         fsub v3.2d, v3.2d, v4.2d
         fmul v2.2d, v2.2d, v5.2d
         fmul v3.2d, v3.2d, v5.2d
         fcvtn v0.2s, v2.2d
         fcvtn2 v0.4s, v3.2d
         str q0, [$1, $0]
         add $0, $0, #16
         cmp $0, $3
         b.lo 1b"
            : "=&r"(off)
            : "r"(dst), "r"(src), "r"(vec_bytes), "r"(p_ptr)
            : "v0", "v2", "v3", "v4", "v5", "cc", "memory" : "volatile")
    vec_count
  end

  def self.layernorm_affine_w_f32_neon(dst : Pointer(Float32), src : Pointer(Float32), weight : Pointer(Float32), len : Int32, mean : Float64, inv_std : Float64) : Int32
    vec_count = len & ~3
    return 0 if vec_count == 0
    vec_bytes = vec_count.to_i64 * 4_i64
    params = StaticArray[mean, inv_std]
    p_ptr = params.to_unsafe
    off = 0_i64
    asm("mov $0, #0
         ldr q4, [$5]
         dup v5.2d, v4.d[1]
         dup v4.2d, v4.d[0]
         1:
         ldr q0, [$2, $0]
         fcvtl v2.2d, v0.2s
         fcvtl2 v3.2d, v0.4s
         fsub v2.2d, v2.2d, v4.2d
         fsub v3.2d, v3.2d, v4.2d
         fmul v2.2d, v2.2d, v5.2d
         fmul v3.2d, v3.2d, v5.2d
         fcvtn v0.2s, v2.2d
         fcvtn2 v0.4s, v3.2d
         ldr q6, [$3, $0]
         fmul v0.4s, v0.4s, v6.4s
         str q0, [$1, $0]
         add $0, $0, #16
         cmp $0, $4
         b.lo 1b"
            : "=&r"(off)
            : "r"(dst), "r"(src), "r"(weight), "r"(vec_bytes), "r"(p_ptr)
            : "v0", "v2", "v3", "v4", "v5", "v6", "cc", "memory" : "volatile")
    vec_count
  end

  def self.layernorm_affine_b_f32_neon(dst : Pointer(Float32), src : Pointer(Float32), bias : Pointer(Float32), len : Int32, mean : Float64, inv_std : Float64) : Int32
    vec_count = len & ~3
    return 0 if vec_count == 0
    vec_bytes = vec_count.to_i64 * 4_i64
    params = StaticArray[mean, inv_std]
    p_ptr = params.to_unsafe
    off = 0_i64
    asm("mov $0, #0
         ldr q4, [$5]
         dup v5.2d, v4.d[1]
         dup v4.2d, v4.d[0]
         1:
         ldr q0, [$2, $0]
         fcvtl v2.2d, v0.2s
         fcvtl2 v3.2d, v0.4s
         fsub v2.2d, v2.2d, v4.2d
         fsub v3.2d, v3.2d, v4.2d
         fmul v2.2d, v2.2d, v5.2d
         fmul v3.2d, v3.2d, v5.2d
         fcvtn v0.2s, v2.2d
         fcvtn2 v0.4s, v3.2d
         ldr q6, [$3, $0]
         fadd v0.4s, v0.4s, v6.4s
         str q0, [$1, $0]
         add $0, $0, #16
         cmp $0, $4
         b.lo 1b"
            : "=&r"(off)
            : "r"(dst), "r"(src), "r"(bias), "r"(vec_bytes), "r"(p_ptr)
            : "v0", "v2", "v3", "v4", "v5", "v6", "cc", "memory" : "volatile")
    vec_count
  end

  def self.layernorm_affine_wb_f32_neon(dst : Pointer(Float32), src : Pointer(Float32), weight : Pointer(Float32), bias : Pointer(Float32), len : Int32, mean : Float64, inv_std : Float64) : Int32
    vec_count = len & ~3
    return 0 if vec_count == 0
    vec_bytes = vec_count.to_i64 * 4_i64
    params = StaticArray[mean, inv_std]
    p_ptr = params.to_unsafe
    off = 0_i64
    asm("mov $0, #0
         ldr q4, [$6]
         dup v5.2d, v4.d[1]
         dup v4.2d, v4.d[0]
         1:
         ldr q0, [$2, $0]
         fcvtl v2.2d, v0.2s
         fcvtl2 v3.2d, v0.4s
         fsub v2.2d, v2.2d, v4.2d
         fsub v3.2d, v3.2d, v4.2d
         fmul v2.2d, v2.2d, v5.2d
         fmul v3.2d, v3.2d, v5.2d
         fcvtn v0.2s, v2.2d
         fcvtn2 v0.4s, v3.2d
         ldr q6, [$3, $0]
         ldr q7, [$4, $0]
         fmla v7.4s, v0.4s, v6.4s
         str q7, [$1, $0]
         add $0, $0, #16
         cmp $0, $5
         b.lo 1b"
            : "=&r"(off)
            : "r"(dst), "r"(src), "r"(weight), "r"(bias), "r"(vec_bytes), "r"(p_ptr)
            : "v0", "v2", "v3", "v4", "v5", "v6", "v7", "cc", "memory" : "volatile")
    vec_count
  end

  # =========================================================================
  # LayerNorm affine passes: Float64
  # =========================================================================

  def self.layernorm_affine_f64_neon(dst : Pointer(Float64), src : Pointer(Float64), len : Int32, mean : Float64, inv_std : Float64) : Int32
    vec_count = len & ~1
    return 0 if vec_count == 0
    vec_bytes = vec_count.to_i64 * 8_i64
    params = StaticArray[mean, inv_std]
    p_ptr = params.to_unsafe
    off = 0_i64
    asm("mov $0, #0
         ldr q1, [$4]
         dup v2.2d, v1.d[1]
         dup v1.2d, v1.d[0]
         1:
         ldr q0, [$2, $0]
         fsub v0.2d, v0.2d, v1.2d
         fmul v0.2d, v0.2d, v2.2d
         str q0, [$1, $0]
         add $0, $0, #16
         cmp $0, $3
         b.lo 1b"
            : "=&r"(off)
            : "r"(dst), "r"(src), "r"(vec_bytes), "r"(p_ptr)
            : "v0", "v1", "v2", "cc", "memory" : "volatile")
    vec_count
  end

  def self.layernorm_affine_w_f64_neon(dst : Pointer(Float64), src : Pointer(Float64), weight : Pointer(Float64), len : Int32, mean : Float64, inv_std : Float64) : Int32
    vec_count = len & ~1
    return 0 if vec_count == 0
    vec_bytes = vec_count.to_i64 * 8_i64
    params = StaticArray[mean, inv_std]
    p_ptr = params.to_unsafe
    off = 0_i64
    asm("mov $0, #0
         ldr q1, [$5]
         dup v2.2d, v1.d[1]
         dup v1.2d, v1.d[0]
         1:
         ldr q0, [$2, $0]
         fsub v0.2d, v0.2d, v1.2d
         fmul v0.2d, v0.2d, v2.2d
         ldr q3, [$3, $0]
         fmul v0.2d, v0.2d, v3.2d
         str q0, [$1, $0]
         add $0, $0, #16
         cmp $0, $4
         b.lo 1b"
            : "=&r"(off)
            : "r"(dst), "r"(src), "r"(weight), "r"(vec_bytes), "r"(p_ptr)
            : "v0", "v1", "v2", "v3", "cc", "memory" : "volatile")
    vec_count
  end

  def self.layernorm_affine_b_f64_neon(dst : Pointer(Float64), src : Pointer(Float64), bias : Pointer(Float64), len : Int32, mean : Float64, inv_std : Float64) : Int32
    vec_count = len & ~1
    return 0 if vec_count == 0
    vec_bytes = vec_count.to_i64 * 8_i64
    params = StaticArray[mean, inv_std]
    p_ptr = params.to_unsafe
    off = 0_i64
    asm("mov $0, #0
         ldr q1, [$5]
         dup v2.2d, v1.d[1]
         dup v1.2d, v1.d[0]
         1:
         ldr q0, [$2, $0]
         fsub v0.2d, v0.2d, v1.2d
         ldr q3, [$3, $0]
         fmla v3.2d, v0.2d, v2.2d
         str q3, [$1, $0]
         add $0, $0, #16
         cmp $0, $4
         b.lo 1b"
            : "=&r"(off)
            : "r"(dst), "r"(src), "r"(bias), "r"(vec_bytes), "r"(p_ptr)
            : "v0", "v1", "v2", "v3", "cc", "memory" : "volatile")
    vec_count
  end

  def self.layernorm_affine_wb_f64_neon(dst : Pointer(Float64), src : Pointer(Float64), weight : Pointer(Float64), bias : Pointer(Float64), len : Int32, mean : Float64, inv_std : Float64) : Int32
    vec_count = len & ~1
    return 0 if vec_count == 0
    vec_bytes = vec_count.to_i64 * 8_i64
    params = StaticArray[mean, inv_std]
    p_ptr = params.to_unsafe
    off = 0_i64
    asm("mov $0, #0
         ldr q1, [$6]
         dup v2.2d, v1.d[1]
         dup v1.2d, v1.d[0]
         1:
         ldr q0, [$2, $0]
         fsub v0.2d, v0.2d, v1.2d
         fmul v0.2d, v0.2d, v2.2d
         ldr q3, [$3, $0]
         ldr q4, [$4, $0]
         fmla v4.2d, v0.2d, v3.2d
         str q4, [$1, $0]
         add $0, $0, #16
         cmp $0, $5
         b.lo 1b"
            : "=&r"(off)
            : "r"(dst), "r"(src), "r"(weight), "r"(bias), "r"(vec_bytes), "r"(p_ptr)
            : "v0", "v1", "v2", "v3", "v4", "cc", "memory" : "volatile")
    vec_count
  end
end
