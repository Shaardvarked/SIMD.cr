# x86-64 norm kernels for the avx512 tier, moved unchanged from
# backends/x86/norm.cr by tools/x86_backend_layout.cr (see
# docs/ARCHITECTURE.md, "Backend Directory Layout").
module SIMD::X86::Norm
  # =========================================================================
  # Reductions: sum_f32 (widened to Float64)
  # =========================================================================

  @[TargetFeature("+avx512f,+avx512dq")]
  def self.sum_f32_avx512(src : Pointer(Float32), len : Int32) : Float64
    vec_limit = (len & ~7).to_i64
    return 0.0_f64 if vec_limit == 0
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    idx = 0_i64
    asm("xorq $0, $0
         vxorpd %zmm0, %zmm0, %zmm0
         1:
         vmovups ($1, $0, 4), %ymm1
         vcvtps2pd %ymm1, %zmm1
         vaddpd %zmm1, %zmm0, %zmm0
         addq $$8, $0
         cmpq $2, $0
         jl 1b
         vextractf64x4 $$1, %zmm0, %ymm1
         vaddpd %ymm1, %ymm0, %ymm0
         vextractf128 $$1, %ymm0, %xmm1
         vaddpd %xmm1, %xmm0, %xmm0
         vunpckhpd %xmm0, %xmm0, %xmm1
         vaddsd %xmm1, %xmm0, %xmm0
         vmovsd %xmm0, ($3)
         vzeroupper"
            : "=&r"(idx)
            : "r"(src), "r"(vec_limit), "r"(out_ptr)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    out_val
  end

  # =========================================================================
  # Reductions: sum_f64
  # =========================================================================

  @[TargetFeature("+avx512f,+avx512dq")]
  def self.sum_f64_avx512(src : Pointer(Float64), len : Int32) : Float64
    vec_limit = (len & ~7).to_i64
    return 0.0_f64 if vec_limit == 0
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    idx = 0_i64
    asm("xorq $0, $0
         vxorpd %zmm0, %zmm0, %zmm0
         1:
         vaddpd ($1, $0, 8), %zmm0, %zmm0
         addq $$8, $0
         cmpq $2, $0
         jl 1b
         vextractf64x4 $$1, %zmm0, %ymm1
         vaddpd %ymm1, %ymm0, %ymm0
         vextractf128 $$1, %ymm0, %xmm1
         vaddpd %xmm1, %xmm0, %xmm0
         vunpckhpd %xmm0, %xmm0, %xmm1
         vaddsd %xmm1, %xmm0, %xmm0
         vmovsd %xmm0, ($3)
         vzeroupper"
            : "=&r"(idx)
            : "r"(src), "r"(vec_limit), "r"(out_ptr)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    out_val
  end

  # =========================================================================
  # Reductions: sum_sq_f32 (widened to Float64)
  # =========================================================================

  @[TargetFeature("+avx512f,+avx512dq,+fma")]
  def self.sum_sq_f32_avx512_fma(src : Pointer(Float32), len : Int32) : Float64
    vec_limit = (len & ~7).to_i64
    return 0.0_f64 if vec_limit == 0
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    idx = 0_i64
    asm("xorq $0, $0
         vxorpd %zmm0, %zmm0, %zmm0
         1:
         vmovups ($1, $0, 4), %ymm1
         vcvtps2pd %ymm1, %zmm1
         vfmadd231pd %zmm1, %zmm1, %zmm0
         addq $$8, $0
         cmpq $2, $0
         jl 1b
         vextractf64x4 $$1, %zmm0, %ymm1
         vaddpd %ymm1, %ymm0, %ymm0
         vextractf128 $$1, %ymm0, %xmm1
         vaddpd %xmm1, %xmm0, %xmm0
         vunpckhpd %xmm0, %xmm0, %xmm1
         vaddsd %xmm1, %xmm0, %xmm0
         vmovsd %xmm0, ($3)
         vzeroupper"
            : "=&r"(idx)
            : "r"(src), "r"(vec_limit), "r"(out_ptr)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    out_val
  end

  # =========================================================================
  # Reductions: sum_sq_f64
  # =========================================================================

  @[TargetFeature("+avx512f,+avx512dq,+fma")]
  def self.sum_sq_f64_avx512_fma(src : Pointer(Float64), len : Int32) : Float64
    vec_limit = (len & ~7).to_i64
    return 0.0_f64 if vec_limit == 0
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    idx = 0_i64
    asm("xorq $0, $0
         vxorpd %zmm0, %zmm0, %zmm0
         1:
         vmovupd ($1, $0, 8), %zmm1
         vfmadd231pd %zmm1, %zmm1, %zmm0
         addq $$8, $0
         cmpq $2, $0
         jl 1b
         vextractf64x4 $$1, %zmm0, %ymm1
         vaddpd %ymm1, %ymm0, %ymm0
         vextractf128 $$1, %ymm0, %xmm1
         vaddpd %xmm1, %xmm0, %xmm0
         vunpckhpd %xmm0, %xmm0, %xmm1
         vaddsd %xmm1, %xmm0, %xmm0
         vmovsd %xmm0, ($3)
         vzeroupper"
            : "=&r"(idx)
            : "r"(src), "r"(vec_limit), "r"(out_ptr)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    out_val
  end

  # =========================================================================
  # Reductions: sum_centered_sq_f32 (widened to Float64)
  # =========================================================================

  @[TargetFeature("+avx512f,+avx512dq,+fma")]
  def self.sum_centered_sq_f32_avx512_fma(src : Pointer(Float32), len : Int32, mean : Float64) : Float64
    vec_limit = (len & ~7).to_i64
    return 0.0_f64 if vec_limit == 0
    m = mean
    m_ptr = pointerof(m)
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    idx = 0_i64
    asm("xorq $0, $0
         vxorpd %zmm0, %zmm0, %zmm0
         vbroadcastsd ($3), %zmm2
         1:
         vmovups ($1, $0, 4), %ymm1
         vcvtps2pd %ymm1, %zmm1
         vsubpd %zmm2, %zmm1, %zmm1
         vfmadd231pd %zmm1, %zmm1, %zmm0
         addq $$8, $0
         cmpq $2, $0
         jl 1b
         vextractf64x4 $$1, %zmm0, %ymm1
         vaddpd %ymm1, %ymm0, %ymm0
         vextractf128 $$1, %ymm0, %xmm1
         vaddpd %xmm1, %xmm0, %xmm0
         vunpckhpd %xmm0, %xmm0, %xmm1
         vaddsd %xmm1, %xmm0, %xmm0
         vmovsd %xmm0, ($4)
         vzeroupper"
            : "=&r"(idx)
            : "r"(src), "r"(vec_limit), "r"(m_ptr), "r"(out_ptr)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    out_val
  end

  # =========================================================================
  # Reductions: sum_centered_sq_f64
  # =========================================================================

  @[TargetFeature("+avx512f,+avx512dq,+fma")]
  def self.sum_centered_sq_f64_avx512_fma(src : Pointer(Float64), len : Int32, mean : Float64) : Float64
    vec_limit = (len & ~7).to_i64
    return 0.0_f64 if vec_limit == 0
    m = mean
    m_ptr = pointerof(m)
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    idx = 0_i64
    asm("xorq $0, $0
         vxorpd %zmm0, %zmm0, %zmm0
         vbroadcastsd ($3), %zmm2
         1:
         vmovupd ($1, $0, 8), %zmm1
         vsubpd %zmm2, %zmm1, %zmm1
         vfmadd231pd %zmm1, %zmm1, %zmm0
         addq $$8, $0
         cmpq $2, $0
         jl 1b
         vextractf64x4 $$1, %zmm0, %ymm1
         vaddpd %ymm1, %ymm0, %ymm0
         vextractf128 $$1, %ymm0, %xmm1
         vaddpd %xmm1, %xmm0, %xmm0
         vunpckhpd %xmm0, %xmm0, %xmm1
         vaddsd %xmm1, %xmm0, %xmm0
         vmovsd %xmm0, ($4)
         vzeroupper"
            : "=&r"(idx)
            : "r"(src), "r"(vec_limit), "r"(m_ptr), "r"(out_ptr)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    out_val
  end

  # =========================================================================
  # RMSNorm scale passes: Float32 (widened multiply in Float64)
  # =========================================================================

  @[TargetFeature("+avx512f")]
  def self.rmsnorm_scale_f32_avx512(dst : Pointer(Float32), src : Pointer(Float32), len : Int32, inv_rms : Float64) : Int32
    vec_limit = (len & ~7).to_i64
    return 0 if vec_limit == 0
    sc = inv_rms
    sc_ptr = pointerof(sc)
    idx = 0_i64
    asm("xorq $0, $0
         vbroadcastsd ($4), %zmm1
         1:
         vmovups ($2, $0, 4), %ymm0
         vcvtps2pd %ymm0, %zmm0
         vmulpd %zmm1, %zmm0, %zmm0
         vcvtpd2ps %zmm0, %ymm0
         vmovups %ymm0, ($1, $0, 4)
         addq $$8, $0
         cmpq $3, $0
         jl 1b
         vzeroupper"
            : "=&r"(idx)
            : "r"(dst), "r"(src), "r"(vec_limit), "r"(sc_ptr)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    vec_limit.to_i32
  end

  @[TargetFeature("+avx512f")]
  def self.rmsnorm_scale_w_f32_avx512(dst : Pointer(Float32), src : Pointer(Float32), weight : Pointer(Float32), len : Int32, inv_rms : Float64) : Int32
    vec_limit = (len & ~7).to_i64
    return 0 if vec_limit == 0
    sc = inv_rms
    sc_ptr = pointerof(sc)
    idx = 0_i64
    asm("xorq $0, $0
         vbroadcastsd ($5), %zmm1
         1:
         vmovups ($2, $0, 4), %ymm0
         vcvtps2pd %ymm0, %zmm0
         vmulpd %zmm1, %zmm0, %zmm0
         vcvtpd2ps %zmm0, %ymm0
         vmulps ($3, $0, 4), %ymm0, %ymm0
         vmovups %ymm0, ($1, $0, 4)
         addq $$8, $0
         cmpq $4, $0
         jl 1b
         vzeroupper"
            : "=&r"(idx)
            : "r"(dst), "r"(src), "r"(weight), "r"(vec_limit), "r"(sc_ptr)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    vec_limit.to_i32
  end

  # =========================================================================
  # RMSNorm scale passes: Float64
  # =========================================================================

  @[TargetFeature("+avx512f")]
  def self.rmsnorm_scale_f64_avx512(dst : Pointer(Float64), src : Pointer(Float64), len : Int32, inv_rms : Float64) : Int32
    vec_limit = (len & ~7).to_i64
    return 0 if vec_limit == 0
    sc = inv_rms
    sc_ptr = pointerof(sc)
    idx = 0_i64
    asm("xorq $0, $0
         vbroadcastsd ($4), %zmm1
         1:
         vmovupd ($2, $0, 8), %zmm0
         vmulpd %zmm1, %zmm0, %zmm0
         vmovupd %zmm0, ($1, $0, 8)
         addq $$8, $0
         cmpq $3, $0
         jl 1b
         vzeroupper"
            : "=&r"(idx)
            : "r"(dst), "r"(src), "r"(vec_limit), "r"(sc_ptr)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    vec_limit.to_i32
  end

  @[TargetFeature("+avx512f")]
  def self.rmsnorm_scale_w_f64_avx512(dst : Pointer(Float64), src : Pointer(Float64), weight : Pointer(Float64), len : Int32, inv_rms : Float64) : Int32
    vec_limit = (len & ~7).to_i64
    return 0 if vec_limit == 0
    sc = inv_rms
    sc_ptr = pointerof(sc)
    idx = 0_i64
    asm("xorq $0, $0
         vbroadcastsd ($5), %zmm1
         1:
         vmovupd ($2, $0, 8), %zmm0
         vmulpd %zmm1, %zmm0, %zmm0
         vmulpd ($3, $0, 8), %zmm0, %zmm0
         vmovupd %zmm0, ($1, $0, 8)
         addq $$8, $0
         cmpq $4, $0
         jl 1b
         vzeroupper"
            : "=&r"(idx)
            : "r"(dst), "r"(src), "r"(weight), "r"(vec_limit), "r"(sc_ptr)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    vec_limit.to_i32
  end

  # =========================================================================
  # LayerNorm affine passes: Float32 (centered and scaled in Float64)
  # =========================================================================

  @[TargetFeature("+avx512f")]
  def self.layernorm_affine_f32_avx512(dst : Pointer(Float32), src : Pointer(Float32), len : Int32, mean : Float64, inv_std : Float64) : Int32
    vec_limit = (len & ~7).to_i64
    return 0 if vec_limit == 0
    m = mean
    s = inv_std
    m_ptr = pointerof(m)
    s_ptr = pointerof(s)
    idx = 0_i64
    asm("xorq $0, $0
         vbroadcastsd ($4), %zmm1
         vbroadcastsd ($5), %zmm2
         1:
         vmovups ($2, $0, 4), %ymm0
         vcvtps2pd %ymm0, %zmm0
         vsubpd %zmm1, %zmm0, %zmm0
         vmulpd %zmm2, %zmm0, %zmm0
         vcvtpd2ps %zmm0, %ymm0
         vmovups %ymm0, ($1, $0, 4)
         addq $$8, $0
         cmpq $3, $0
         jl 1b
         vzeroupper"
            : "=&r"(idx)
            : "r"(dst), "r"(src), "r"(vec_limit), "r"(m_ptr), "r"(s_ptr)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    vec_limit.to_i32
  end

  @[TargetFeature("+avx512f")]
  def self.layernorm_affine_w_f32_avx512(dst : Pointer(Float32), src : Pointer(Float32), weight : Pointer(Float32), len : Int32, mean : Float64, inv_std : Float64) : Int32
    vec_limit = (len & ~7).to_i64
    return 0 if vec_limit == 0
    m = mean
    s = inv_std
    m_ptr = pointerof(m)
    s_ptr = pointerof(s)
    idx = 0_i64
    asm("xorq $0, $0
         vbroadcastsd ($5), %zmm1
         vbroadcastsd ($6), %zmm2
         1:
         vmovups ($2, $0, 4), %ymm0
         vcvtps2pd %ymm0, %zmm0
         vsubpd %zmm1, %zmm0, %zmm0
         vmulpd %zmm2, %zmm0, %zmm0
         vcvtpd2ps %zmm0, %ymm0
         vmulps ($3, $0, 4), %ymm0, %ymm0
         vmovups %ymm0, ($1, $0, 4)
         addq $$8, $0
         cmpq $4, $0
         jl 1b
         vzeroupper"
            : "=&r"(idx)
            : "r"(dst), "r"(src), "r"(weight), "r"(vec_limit), "r"(m_ptr), "r"(s_ptr)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    vec_limit.to_i32
  end

  @[TargetFeature("+avx512f")]
  def self.layernorm_affine_b_f32_avx512(dst : Pointer(Float32), src : Pointer(Float32), bias : Pointer(Float32), len : Int32, mean : Float64, inv_std : Float64) : Int32
    vec_limit = (len & ~7).to_i64
    return 0 if vec_limit == 0
    m = mean
    s = inv_std
    m_ptr = pointerof(m)
    s_ptr = pointerof(s)
    idx = 0_i64
    asm("xorq $0, $0
         vbroadcastsd ($5), %zmm1
         vbroadcastsd ($6), %zmm2
         1:
         vmovups ($2, $0, 4), %ymm0
         vcvtps2pd %ymm0, %zmm0
         vsubpd %zmm1, %zmm0, %zmm0
         vmulpd %zmm2, %zmm0, %zmm0
         vcvtpd2ps %zmm0, %ymm0
         vaddps ($3, $0, 4), %ymm0, %ymm0
         vmovups %ymm0, ($1, $0, 4)
         addq $$8, $0
         cmpq $4, $0
         jl 1b
         vzeroupper"
            : "=&r"(idx)
            : "r"(dst), "r"(src), "r"(bias), "r"(vec_limit), "r"(m_ptr), "r"(s_ptr)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    vec_limit.to_i32
  end

  @[TargetFeature("+avx512f,+fma")]
  def self.layernorm_affine_wb_f32_avx512_fma(dst : Pointer(Float32), src : Pointer(Float32), weight : Pointer(Float32), bias : Pointer(Float32), len : Int32, mean : Float64, inv_std : Float64) : Int32
    vec_limit = (len & ~7).to_i64
    return 0 if vec_limit == 0
    params = StaticArray[mean, inv_std]
    p_ptr = params.to_unsafe
    idx = 0_i64
    asm("xorq $0, $0
         vbroadcastsd ($6), %zmm1
         vbroadcastsd 8($6), %zmm2
         1:
         vmovups ($2, $0, 4), %ymm0
         vcvtps2pd %ymm0, %zmm0
         vsubpd %zmm1, %zmm0, %zmm0
         vmulpd %zmm2, %zmm0, %zmm0
         vcvtpd2ps %zmm0, %ymm0
         vmovups ($3, $0, 4), %ymm3
         vfmadd213ps ($4, $0, 4), %ymm3, %ymm0
         vmovups %ymm0, ($1, $0, 4)
         addq $$8, $0
         cmpq $5, $0
         jl 1b
         vzeroupper"
            : "=&r"(idx)
            : "r"(dst), "r"(src), "r"(weight), "r"(bias), "r"(vec_limit), "r"(p_ptr)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    vec_limit.to_i32
  end

  # =========================================================================
  # LayerNorm affine passes: Float64
  # =========================================================================

  @[TargetFeature("+avx512f")]
  def self.layernorm_affine_f64_avx512(dst : Pointer(Float64), src : Pointer(Float64), len : Int32, mean : Float64, inv_std : Float64) : Int32
    vec_limit = (len & ~7).to_i64
    return 0 if vec_limit == 0
    m = mean
    s = inv_std
    m_ptr = pointerof(m)
    s_ptr = pointerof(s)
    idx = 0_i64
    asm("xorq $0, $0
         vbroadcastsd ($4), %zmm1
         vbroadcastsd ($5), %zmm2
         1:
         vmovupd ($2, $0, 8), %zmm0
         vsubpd %zmm1, %zmm0, %zmm0
         vmulpd %zmm2, %zmm0, %zmm0
         vmovupd %zmm0, ($1, $0, 8)
         addq $$8, $0
         cmpq $3, $0
         jl 1b
         vzeroupper"
            : "=&r"(idx)
            : "r"(dst), "r"(src), "r"(vec_limit), "r"(m_ptr), "r"(s_ptr)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    vec_limit.to_i32
  end

  @[TargetFeature("+avx512f")]
  def self.layernorm_affine_w_f64_avx512(dst : Pointer(Float64), src : Pointer(Float64), weight : Pointer(Float64), len : Int32, mean : Float64, inv_std : Float64) : Int32
    vec_limit = (len & ~7).to_i64
    return 0 if vec_limit == 0
    m = mean
    s = inv_std
    m_ptr = pointerof(m)
    s_ptr = pointerof(s)
    idx = 0_i64
    asm("xorq $0, $0
         vbroadcastsd ($5), %zmm1
         vbroadcastsd ($6), %zmm2
         1:
         vmovupd ($2, $0, 8), %zmm0
         vsubpd %zmm1, %zmm0, %zmm0
         vmulpd %zmm2, %zmm0, %zmm0
         vmulpd ($3, $0, 8), %zmm0, %zmm0
         vmovupd %zmm0, ($1, $0, 8)
         addq $$8, $0
         cmpq $4, $0
         jl 1b
         vzeroupper"
            : "=&r"(idx)
            : "r"(dst), "r"(src), "r"(weight), "r"(vec_limit), "r"(m_ptr), "r"(s_ptr)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    vec_limit.to_i32
  end

  @[TargetFeature("+avx512f,+fma")]
  def self.layernorm_affine_b_f64_avx512_fma(dst : Pointer(Float64), src : Pointer(Float64), bias : Pointer(Float64), len : Int32, mean : Float64, inv_std : Float64) : Int32
    vec_limit = (len & ~7).to_i64
    return 0 if vec_limit == 0
    m = mean
    s = inv_std
    m_ptr = pointerof(m)
    s_ptr = pointerof(s)
    idx = 0_i64
    asm("xorq $0, $0
         vbroadcastsd ($5), %zmm1
         vbroadcastsd ($6), %zmm2
         1:
         vmovupd ($2, $0, 8), %zmm0
         vsubpd %zmm1, %zmm0, %zmm0
         vfmadd213pd ($3, $0, 8), %zmm2, %zmm0
         vmovupd %zmm0, ($1, $0, 8)
         addq $$8, $0
         cmpq $4, $0
         jl 1b
         vzeroupper"
            : "=&r"(idx)
            : "r"(dst), "r"(src), "r"(bias), "r"(vec_limit), "r"(m_ptr), "r"(s_ptr)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    vec_limit.to_i32
  end

  @[TargetFeature("+avx512f,+fma")]
  def self.layernorm_affine_wb_f64_avx512_fma(dst : Pointer(Float64), src : Pointer(Float64), weight : Pointer(Float64), bias : Pointer(Float64), len : Int32, mean : Float64, inv_std : Float64) : Int32
    vec_limit = (len & ~7).to_i64
    return 0 if vec_limit == 0
    params = StaticArray[mean, inv_std]
    p_ptr = params.to_unsafe
    idx = 0_i64
    asm("xorq $0, $0
         vbroadcastsd ($6), %zmm1
         vbroadcastsd 8($6), %zmm2
         1:
         vmovupd ($2, $0, 8), %zmm0
         vsubpd %zmm1, %zmm0, %zmm0
         vmulpd %zmm2, %zmm0, %zmm0
         vmovupd ($3, $0, 8), %zmm3
         vfmadd213pd ($4, $0, 8), %zmm3, %zmm0
         vmovupd %zmm0, ($1, $0, 8)
         addq $$8, $0
         cmpq $5, $0
         jl 1b
         vzeroupper"
            : "=&r"(idx)
            : "r"(dst), "r"(src), "r"(weight), "r"(bias), "r"(vec_limit), "r"(p_ptr)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    vec_limit.to_i32
  end
end
