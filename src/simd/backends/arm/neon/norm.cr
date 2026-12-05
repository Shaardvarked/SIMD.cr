# Track 4: AArch64 NEON Normalization Kernels (`rmsnorm_f32/f64`, `layernorm_f32/f64`).
#
# Strictly uses AAPCS64 caller-saved registers `v0..v7` (ZERO `v8..v15` touches),
# earlyclobber `"=&r"` loop indices, and `"cc", "memory" : "volatile"`.

# :nodoc:
module SIMD::ARM::NEONNorm
  # =========================================================================
  # Reductions: sum_f32 (widened to Float64), sum_f64
  # =========================================================================

  def self.sum_f32_neon(src : Pointer(Float32), len : Int32) : Float64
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

  def self.sum_f64_neon(src : Pointer(Float64), len : Int32) : Float64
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

  # =========================================================================
  # Reductions: sum_sq_f32 (widened to Float64), sum_sq_f64
  # =========================================================================

  def self.sum_sq_f32_neon(src : Pointer(Float32), len : Int32) : Float64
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

  def self.sum_sq_f64_neon(src : Pointer(Float64), len : Int32) : Float64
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

  # =========================================================================
  # Reductions: sum_centered_sq_f32 (widened to Float64), sum_centered_sq_f64
  # =========================================================================

  def self.sum_centered_sq_f32_neon(src : Pointer(Float32), len : Int32, mean : Float64) : Float64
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

  def self.sum_centered_sq_f64_neon(src : Pointer(Float64), len : Int32, mean : Float64) : Float64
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

  # =========================================================================
  # RMSNorm Scale Passes: Float32 & Float64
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
  # LayerNorm Affine Passes: Float32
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
  # LayerNorm Affine Passes: Float64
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
