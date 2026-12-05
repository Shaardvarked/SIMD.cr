# Track 4: x86-64 SIMD Normalization Kernels (`rmsnorm_f32/f64`, `layernorm_f32/f64`).
#
# Provides AVX-512F(+FMA), AVX2(+FMA), and SSE2 kernels for:
# - Float64-widened reductions (`sum_f32`, `sum_sq_f32`, `sum_centered_sq_f32`)
# - Float64 reductions (`sum_f64`, `sum_sq_f64`, `sum_centered_sq_f64`)
# - RMSNorm scale passes (`rmsnorm_scale_f32`, `rmsnorm_scale_w_f32`, `rmsnorm_scale_f64`, `rmsnorm_scale_w_f64`)
# - LayerNorm affine passes (`layernorm_affine_{nil,w,b,wb}_{f32,f64}`)
#
# All AVX-512 / AVX2 kernels emit `vzeroupper` and clobber full `zmm0..zmm15` / `ymm0..ymm15`
# plus `"cc", "memory"` and `"volatile"` for Win64/SysV ABI safety.

# :nodoc:
module SIMD::X86::Norm
  # =========================================================================
  # Reductions: sum_f32 (widened to Float64)
  # =========================================================================

  @[TargetFeature("+avx512f")]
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

  @[TargetFeature("+avx2")]
  def self.sum_f32_avx2(src : Pointer(Float32), len : Int32) : Float64
    vec_limit = (len & ~3).to_i64
    return 0.0_f64 if vec_limit == 0
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    idx = 0_i64
    asm("xorq $0, $0
         vxorpd %ymm0, %ymm0, %ymm0
         1:
         vmovups ($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vaddpd %ymm1, %ymm0, %ymm0
         addq $$4, $0
         cmpq $2, $0
         jl 1b
         vextractf128 $$1, %ymm0, %xmm1
         vaddpd %xmm1, %xmm0, %xmm0
         vunpckhpd %xmm0, %xmm0, %xmm1
         vaddsd %xmm1, %xmm0, %xmm0
         vmovsd %xmm0, ($3)
         vzeroupper"
            : "=&r"(idx)
            : "r"(src), "r"(vec_limit), "r"(out_ptr)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    out_val
  end

  def self.sum_f32_sse2(src : Pointer(Float32), len : Int32) : Float64
    vec_limit = (len & ~1).to_i64
    return 0.0_f64 if vec_limit == 0
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    idx = 0_i64
    asm("xorq $0, $0
         xorpd %xmm0, %xmm0
         1:
         movsd ($1, $0, 4), %xmm1
         cvtps2pd %xmm1, %xmm1
         addpd %xmm1, %xmm0
         addq $$2, $0
         cmpq $2, $0
         jl 1b
         movapd %xmm0, %xmm1
         unpckhpd %xmm1, %xmm1
         addsd %xmm1, %xmm0
         movsd %xmm0, ($3)"
            : "=&r"(idx)
            : "r"(src), "r"(vec_limit), "r"(out_ptr)
            : "xmm0", "xmm1", "cc", "memory" : "volatile")
    out_val
  end

  # =========================================================================
  # Reductions: sum_f64
  # =========================================================================

  @[TargetFeature("+avx512f")]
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

  @[TargetFeature("+avx2")]
  def self.sum_f64_avx2(src : Pointer(Float64), len : Int32) : Float64
    vec_limit = (len & ~3).to_i64
    return 0.0_f64 if vec_limit == 0
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    idx = 0_i64
    asm("xorq $0, $0
         vxorpd %ymm0, %ymm0, %ymm0
         1:
         vaddpd ($1, $0, 8), %ymm0, %ymm0
         addq $$4, $0
         cmpq $2, $0
         jl 1b
         vextractf128 $$1, %ymm0, %xmm1
         vaddpd %xmm1, %xmm0, %xmm0
         vunpckhpd %xmm0, %xmm0, %xmm1
         vaddsd %xmm1, %xmm0, %xmm0
         vmovsd %xmm0, ($3)
         vzeroupper"
            : "=&r"(idx)
            : "r"(src), "r"(vec_limit), "r"(out_ptr)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    out_val
  end

  def self.sum_f64_sse2(src : Pointer(Float64), len : Int32) : Float64
    vec_limit = (len & ~1).to_i64
    return 0.0_f64 if vec_limit == 0
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    idx = 0_i64
    asm("xorq $0, $0
         xorpd %xmm0, %xmm0
         1:
         movupd ($1, $0, 8), %xmm1
         addpd %xmm1, %xmm0
         addq $$2, $0
         cmpq $2, $0
         jl 1b
         movapd %xmm0, %xmm1
         unpckhpd %xmm1, %xmm1
         addsd %xmm1, %xmm0
         movsd %xmm0, ($3)"
            : "=&r"(idx)
            : "r"(src), "r"(vec_limit), "r"(out_ptr)
            : "xmm0", "xmm1", "cc", "memory" : "volatile")
    out_val
  end

  # =========================================================================
  # Reductions: sum_sq_f32 (widened to Float64)
  # =========================================================================

  @[TargetFeature("+avx512f,+fma")]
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

  @[TargetFeature("+avx2,+fma")]
  def self.sum_sq_f32_avx2_fma(src : Pointer(Float32), len : Int32) : Float64
    vec_limit = (len & ~3).to_i64
    return 0.0_f64 if vec_limit == 0
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    idx = 0_i64
    asm("xorq $0, $0
         vxorpd %ymm0, %ymm0, %ymm0
         1:
         vmovups ($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vfmadd231pd %ymm1, %ymm1, %ymm0
         addq $$4, $0
         cmpq $2, $0
         jl 1b
         vextractf128 $$1, %ymm0, %xmm1
         vaddpd %xmm1, %xmm0, %xmm0
         vunpckhpd %xmm0, %xmm0, %xmm1
         vaddsd %xmm1, %xmm0, %xmm0
         vmovsd %xmm0, ($3)
         vzeroupper"
            : "=&r"(idx)
            : "r"(src), "r"(vec_limit), "r"(out_ptr)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    out_val
  end

  @[TargetFeature("+avx2")]
  def self.sum_sq_f32_avx2(src : Pointer(Float32), len : Int32) : Float64
    vec_limit = (len & ~3).to_i64
    return 0.0_f64 if vec_limit == 0
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    idx = 0_i64
    asm("xorq $0, $0
         vxorpd %ymm0, %ymm0, %ymm0
         1:
         vmovups ($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vmulpd %ymm1, %ymm1, %ymm1
         vaddpd %ymm1, %ymm0, %ymm0
         addq $$4, $0
         cmpq $2, $0
         jl 1b
         vextractf128 $$1, %ymm0, %xmm1
         vaddpd %xmm1, %xmm0, %xmm0
         vunpckhpd %xmm0, %xmm0, %xmm1
         vaddsd %xmm1, %xmm0, %xmm0
         vmovsd %xmm0, ($3)
         vzeroupper"
            : "=&r"(idx)
            : "r"(src), "r"(vec_limit), "r"(out_ptr)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    out_val
  end

  def self.sum_sq_f32_sse2(src : Pointer(Float32), len : Int32) : Float64
    vec_limit = (len & ~1).to_i64
    return 0.0_f64 if vec_limit == 0
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    idx = 0_i64
    asm("xorq $0, $0
         xorpd %xmm0, %xmm0
         1:
         movsd ($1, $0, 4), %xmm1
         cvtps2pd %xmm1, %xmm1
         mulpd %xmm1, %xmm1
         addpd %xmm1, %xmm0
         addq $$2, $0
         cmpq $2, $0
         jl 1b
         movapd %xmm0, %xmm1
         unpckhpd %xmm1, %xmm1
         addsd %xmm1, %xmm0
         movsd %xmm0, ($3)"
            : "=&r"(idx)
            : "r"(src), "r"(vec_limit), "r"(out_ptr)
            : "xmm0", "xmm1", "cc", "memory" : "volatile")
    out_val
  end

  # =========================================================================
  # Reductions: sum_sq_f64
  # =========================================================================

  @[TargetFeature("+avx512f,+fma")]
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

  @[TargetFeature("+avx2,+fma")]
  def self.sum_sq_f64_avx2_fma(src : Pointer(Float64), len : Int32) : Float64
    vec_limit = (len & ~3).to_i64
    return 0.0_f64 if vec_limit == 0
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    idx = 0_i64
    asm("xorq $0, $0
         vxorpd %ymm0, %ymm0, %ymm0
         1:
         vmovupd ($1, $0, 8), %ymm1
         vfmadd231pd %ymm1, %ymm1, %ymm0
         addq $$4, $0
         cmpq $2, $0
         jl 1b
         vextractf128 $$1, %ymm0, %xmm1
         vaddpd %xmm1, %xmm0, %xmm0
         vunpckhpd %xmm0, %xmm0, %xmm1
         vaddsd %xmm1, %xmm0, %xmm0
         vmovsd %xmm0, ($3)
         vzeroupper"
            : "=&r"(idx)
            : "r"(src), "r"(vec_limit), "r"(out_ptr)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    out_val
  end

  @[TargetFeature("+avx2")]
  def self.sum_sq_f64_avx2(src : Pointer(Float64), len : Int32) : Float64
    vec_limit = (len & ~3).to_i64
    return 0.0_f64 if vec_limit == 0
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    idx = 0_i64
    asm("xorq $0, $0
         vxorpd %ymm0, %ymm0, %ymm0
         1:
         vmovupd ($1, $0, 8), %ymm1
         vmulpd %ymm1, %ymm1, %ymm1
         vaddpd %ymm1, %ymm0, %ymm0
         addq $$4, $0
         cmpq $2, $0
         jl 1b
         vextractf128 $$1, %ymm0, %xmm1
         vaddpd %xmm1, %xmm0, %xmm0
         vunpckhpd %xmm0, %xmm0, %xmm1
         vaddsd %xmm1, %xmm0, %xmm0
         vmovsd %xmm0, ($3)
         vzeroupper"
            : "=&r"(idx)
            : "r"(src), "r"(vec_limit), "r"(out_ptr)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    out_val
  end

  def self.sum_sq_f64_sse2(src : Pointer(Float64), len : Int32) : Float64
    vec_limit = (len & ~1).to_i64
    return 0.0_f64 if vec_limit == 0
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    idx = 0_i64
    asm("xorq $0, $0
         xorpd %xmm0, %xmm0
         1:
         movupd ($1, $0, 8), %xmm1
         mulpd %xmm1, %xmm1
         addpd %xmm1, %xmm0
         addq $$2, $0
         cmpq $2, $0
         jl 1b
         movapd %xmm0, %xmm1
         unpckhpd %xmm1, %xmm1
         addsd %xmm1, %xmm0
         movsd %xmm0, ($3)"
            : "=&r"(idx)
            : "r"(src), "r"(vec_limit), "r"(out_ptr)
            : "xmm0", "xmm1", "cc", "memory" : "volatile")
    out_val
  end

  # =========================================================================
  # Reductions: sum_centered_sq_f32 (widened to Float64)
  # =========================================================================

  @[TargetFeature("+avx512f,+fma")]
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

  @[TargetFeature("+avx2,+fma")]
  def self.sum_centered_sq_f32_avx2_fma(src : Pointer(Float32), len : Int32, mean : Float64) : Float64
    vec_limit = (len & ~3).to_i64
    return 0.0_f64 if vec_limit == 0
    m = mean
    m_ptr = pointerof(m)
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    idx = 0_i64
    asm("xorq $0, $0
         vxorpd %ymm0, %ymm0, %ymm0
         vbroadcastsd ($3), %ymm2
         1:
         vmovups ($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vsubpd %ymm2, %ymm1, %ymm1
         vfmadd231pd %ymm1, %ymm1, %ymm0
         addq $$4, $0
         cmpq $2, $0
         jl 1b
         vextractf128 $$1, %ymm0, %xmm1
         vaddpd %xmm1, %xmm0, %xmm0
         vunpckhpd %xmm0, %xmm0, %xmm1
         vaddsd %xmm1, %xmm0, %xmm0
         vmovsd %xmm0, ($4)
         vzeroupper"
            : "=&r"(idx)
            : "r"(src), "r"(vec_limit), "r"(m_ptr), "r"(out_ptr)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    out_val
  end

  @[TargetFeature("+avx2")]
  def self.sum_centered_sq_f32_avx2(src : Pointer(Float32), len : Int32, mean : Float64) : Float64
    vec_limit = (len & ~3).to_i64
    return 0.0_f64 if vec_limit == 0
    m = mean
    m_ptr = pointerof(m)
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    idx = 0_i64
    asm("xorq $0, $0
         vxorpd %ymm0, %ymm0, %ymm0
         vbroadcastsd ($3), %ymm2
         1:
         vmovups ($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vsubpd %ymm2, %ymm1, %ymm1
         vmulpd %ymm1, %ymm1, %ymm1
         vaddpd %ymm1, %ymm0, %ymm0
         addq $$4, $0
         cmpq $2, $0
         jl 1b
         vextractf128 $$1, %ymm0, %xmm1
         vaddpd %xmm1, %xmm0, %xmm0
         vunpckhpd %xmm0, %xmm0, %xmm1
         vaddsd %xmm1, %xmm0, %xmm0
         vmovsd %xmm0, ($4)
         vzeroupper"
            : "=&r"(idx)
            : "r"(src), "r"(vec_limit), "r"(m_ptr), "r"(out_ptr)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    out_val
  end

  def self.sum_centered_sq_f32_sse2(src : Pointer(Float32), len : Int32, mean : Float64) : Float64
    vec_limit = (len & ~1).to_i64
    return 0.0_f64 if vec_limit == 0
    m = mean
    m_ptr = pointerof(m)
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    idx = 0_i64
    asm("xorq $0, $0
         xorpd %xmm0, %xmm0
         movsd ($3), %xmm2
         unpcklpd %xmm2, %xmm2
         1:
         movsd ($1, $0, 4), %xmm1
         cvtps2pd %xmm1, %xmm1
         subpd %xmm2, %xmm1
         mulpd %xmm1, %xmm1
         addpd %xmm1, %xmm0
         addq $$2, $0
         cmpq $2, $0
         jl 1b
         movapd %xmm0, %xmm1
         unpckhpd %xmm1, %xmm1
         addsd %xmm1, %xmm0
         movsd %xmm0, ($4)"
            : "=&r"(idx)
            : "r"(src), "r"(vec_limit), "r"(m_ptr), "r"(out_ptr)
            : "xmm0", "xmm1", "xmm2", "cc", "memory" : "volatile")
    out_val
  end

  # =========================================================================
  # Reductions: sum_centered_sq_f64
  # =========================================================================

  @[TargetFeature("+avx512f,+fma")]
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

  @[TargetFeature("+avx2,+fma")]
  def self.sum_centered_sq_f64_avx2_fma(src : Pointer(Float64), len : Int32, mean : Float64) : Float64
    vec_limit = (len & ~3).to_i64
    return 0.0_f64 if vec_limit == 0
    m = mean
    m_ptr = pointerof(m)
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    idx = 0_i64
    asm("xorq $0, $0
         vxorpd %ymm0, %ymm0, %ymm0
         vbroadcastsd ($3), %ymm2
         1:
         vmovupd ($1, $0, 8), %ymm1
         vsubpd %ymm2, %ymm1, %ymm1
         vfmadd231pd %ymm1, %ymm1, %ymm0
         addq $$4, $0
         cmpq $2, $0
         jl 1b
         vextractf128 $$1, %ymm0, %xmm1
         vaddpd %xmm1, %xmm0, %xmm0
         vunpckhpd %xmm0, %xmm0, %xmm1
         vaddsd %xmm1, %xmm0, %xmm0
         vmovsd %xmm0, ($4)
         vzeroupper"
            : "=&r"(idx)
            : "r"(src), "r"(vec_limit), "r"(m_ptr), "r"(out_ptr)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    out_val
  end

  @[TargetFeature("+avx2")]
  def self.sum_centered_sq_f64_avx2(src : Pointer(Float64), len : Int32, mean : Float64) : Float64
    vec_limit = (len & ~3).to_i64
    return 0.0_f64 if vec_limit == 0
    m = mean
    m_ptr = pointerof(m)
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    idx = 0_i64
    asm("xorq $0, $0
         vxorpd %ymm0, %ymm0, %ymm0
         vbroadcastsd ($3), %ymm2
         1:
         vmovupd ($1, $0, 8), %ymm1
         vsubpd %ymm2, %ymm1, %ymm1
         vmulpd %ymm1, %ymm1, %ymm1
         vaddpd %ymm1, %ymm0, %ymm0
         addq $$4, $0
         cmpq $2, $0
         jl 1b
         vextractf128 $$1, %ymm0, %xmm1
         vaddpd %xmm1, %xmm0, %xmm0
         vunpckhpd %xmm0, %xmm0, %xmm1
         vaddsd %xmm1, %xmm0, %xmm0
         vmovsd %xmm0, ($4)
         vzeroupper"
            : "=&r"(idx)
            : "r"(src), "r"(vec_limit), "r"(m_ptr), "r"(out_ptr)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    out_val
  end

  def self.sum_centered_sq_f64_sse2(src : Pointer(Float64), len : Int32, mean : Float64) : Float64
    vec_limit = (len & ~1).to_i64
    return 0.0_f64 if vec_limit == 0
    m = mean
    m_ptr = pointerof(m)
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    idx = 0_i64
    asm("xorq $0, $0
         xorpd %xmm0, %xmm0
         movsd ($3), %xmm2
         unpcklpd %xmm2, %xmm2
         1:
         movupd ($1, $0, 8), %xmm1
         subpd %xmm2, %xmm1
         mulpd %xmm1, %xmm1
         addpd %xmm1, %xmm0
         addq $$2, $0
         cmpq $2, $0
         jl 1b
         movapd %xmm0, %xmm1
         unpckhpd %xmm1, %xmm1
         addsd %xmm1, %xmm0
         movsd %xmm0, ($4)"
            : "=&r"(idx)
            : "r"(src), "r"(vec_limit), "r"(m_ptr), "r"(out_ptr)
            : "xmm0", "xmm1", "xmm2", "cc", "memory" : "volatile")
    out_val
  end

  # =========================================================================
  # RMSNorm Scale Passes: Float32 (widened multiply in Float64)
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

  @[TargetFeature("+avx2")]
  def self.rmsnorm_scale_f32_avx2(dst : Pointer(Float32), src : Pointer(Float32), len : Int32, inv_rms : Float64) : Int32
    vec_limit = (len & ~3).to_i64
    return 0 if vec_limit == 0
    sc = inv_rms
    sc_ptr = pointerof(sc)
    idx = 0_i64
    asm("xorq $0, $0
         vbroadcastsd ($4), %ymm1
         1:
         vmovups ($2, $0, 4), %xmm0
         vcvtps2pd %xmm0, %ymm0
         vmulpd %ymm1, %ymm0, %ymm0
         vcvtpd2ps %ymm0, %xmm0
         vmovups %xmm0, ($1, $0, 4)
         addq $$4, $0
         cmpq $3, $0
         jl 1b
         vzeroupper"
            : "=&r"(idx)
            : "r"(dst), "r"(src), "r"(vec_limit), "r"(sc_ptr)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    vec_limit.to_i32
  end

  def self.rmsnorm_scale_f32_sse2(dst : Pointer(Float32), src : Pointer(Float32), len : Int32, inv_rms : Float64) : Int32
    vec_limit = (len & ~1).to_i64
    return 0 if vec_limit == 0
    sc = inv_rms
    sc_ptr = pointerof(sc)
    idx = 0_i64
    asm("xorq $0, $0
         movsd ($4), %xmm1
         unpcklpd %xmm1, %xmm1
         1:
         movsd ($2, $0, 4), %xmm0
         cvtps2pd %xmm0, %xmm0
         mulpd %xmm1, %xmm0
         cvtpd2ps %xmm0, %xmm0
         movsd %xmm0, ($1, $0, 4)
         addq $$2, $0
         cmpq $3, $0
         jl 1b"
            : "=&r"(idx)
            : "r"(dst), "r"(src), "r"(vec_limit), "r"(sc_ptr)
            : "xmm0", "xmm1", "cc", "memory" : "volatile")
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

  @[TargetFeature("+avx2")]
  def self.rmsnorm_scale_w_f32_avx2(dst : Pointer(Float32), src : Pointer(Float32), weight : Pointer(Float32), len : Int32, inv_rms : Float64) : Int32
    vec_limit = (len & ~3).to_i64
    return 0 if vec_limit == 0
    sc = inv_rms
    sc_ptr = pointerof(sc)
    idx = 0_i64
    asm("xorq $0, $0
         vbroadcastsd ($5), %ymm1
         1:
         vmovups ($2, $0, 4), %xmm0
         vcvtps2pd %xmm0, %ymm0
         vmulpd %ymm1, %ymm0, %ymm0
         vcvtpd2ps %ymm0, %xmm0
         vmulps ($3, $0, 4), %xmm0, %xmm0
         vmovups %xmm0, ($1, $0, 4)
         addq $$4, $0
         cmpq $4, $0
         jl 1b
         vzeroupper"
            : "=&r"(idx)
            : "r"(dst), "r"(src), "r"(weight), "r"(vec_limit), "r"(sc_ptr)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    vec_limit.to_i32
  end

  def self.rmsnorm_scale_w_f32_sse2(dst : Pointer(Float32), src : Pointer(Float32), weight : Pointer(Float32), len : Int32, inv_rms : Float64) : Int32
    vec_limit = (len & ~1).to_i64
    return 0 if vec_limit == 0
    sc = inv_rms
    sc_ptr = pointerof(sc)
    idx = 0_i64
    asm("xorq $0, $0
         movsd ($5), %xmm1
         unpcklpd %xmm1, %xmm1
         1:
         movsd ($2, $0, 4), %xmm0
         cvtps2pd %xmm0, %xmm0
         mulpd %xmm1, %xmm0
         cvtpd2ps %xmm0, %xmm0
         movsd ($3, $0, 4), %xmm2
         mulps %xmm2, %xmm0
         movsd %xmm0, ($1, $0, 4)
         addq $$2, $0
         cmpq $4, $0
         jl 1b"
            : "=&r"(idx)
            : "r"(dst), "r"(src), "r"(weight), "r"(vec_limit), "r"(sc_ptr)
            : "xmm0", "xmm1", "xmm2", "cc", "memory" : "volatile")
    vec_limit.to_i32
  end

  # =========================================================================
  # RMSNorm Scale Passes: Float64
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

  @[TargetFeature("+avx2")]
  def self.rmsnorm_scale_f64_avx2(dst : Pointer(Float64), src : Pointer(Float64), len : Int32, inv_rms : Float64) : Int32
    vec_limit = (len & ~3).to_i64
    return 0 if vec_limit == 0
    sc = inv_rms
    sc_ptr = pointerof(sc)
    idx = 0_i64
    asm("xorq $0, $0
         vbroadcastsd ($4), %ymm1
         1:
         vmovupd ($2, $0, 8), %ymm0
         vmulpd %ymm1, %ymm0, %ymm0
         vmovupd %ymm0, ($1, $0, 8)
         addq $$4, $0
         cmpq $3, $0
         jl 1b
         vzeroupper"
            : "=&r"(idx)
            : "r"(dst), "r"(src), "r"(vec_limit), "r"(sc_ptr)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    vec_limit.to_i32
  end

  def self.rmsnorm_scale_f64_sse2(dst : Pointer(Float64), src : Pointer(Float64), len : Int32, inv_rms : Float64) : Int32
    vec_limit = (len & ~1).to_i64
    return 0 if vec_limit == 0
    sc = inv_rms
    sc_ptr = pointerof(sc)
    idx = 0_i64
    asm("xorq $0, $0
         movsd ($4), %xmm1
         unpcklpd %xmm1, %xmm1
         1:
         movupd ($2, $0, 8), %xmm0
         mulpd %xmm1, %xmm0
         movupd %xmm0, ($1, $0, 8)
         addq $$2, $0
         cmpq $3, $0
         jl 1b"
            : "=&r"(idx)
            : "r"(dst), "r"(src), "r"(vec_limit), "r"(sc_ptr)
            : "xmm0", "xmm1", "cc", "memory" : "volatile")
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

  @[TargetFeature("+avx2")]
  def self.rmsnorm_scale_w_f64_avx2(dst : Pointer(Float64), src : Pointer(Float64), weight : Pointer(Float64), len : Int32, inv_rms : Float64) : Int32
    vec_limit = (len & ~3).to_i64
    return 0 if vec_limit == 0
    sc = inv_rms
    sc_ptr = pointerof(sc)
    idx = 0_i64
    asm("xorq $0, $0
         vbroadcastsd ($5), %ymm1
         1:
         vmovupd ($2, $0, 8), %ymm0
         vmulpd %ymm1, %ymm0, %ymm0
         vmulpd ($3, $0, 8), %ymm0, %ymm0
         vmovupd %ymm0, ($1, $0, 8)
         addq $$4, $0
         cmpq $4, $0
         jl 1b
         vzeroupper"
            : "=&r"(idx)
            : "r"(dst), "r"(src), "r"(weight), "r"(vec_limit), "r"(sc_ptr)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    vec_limit.to_i32
  end

  def self.rmsnorm_scale_w_f64_sse2(dst : Pointer(Float64), src : Pointer(Float64), weight : Pointer(Float64), len : Int32, inv_rms : Float64) : Int32
    vec_limit = (len & ~1).to_i64
    return 0 if vec_limit == 0
    sc = inv_rms
    sc_ptr = pointerof(sc)
    idx = 0_i64
    asm("xorq $0, $0
         movsd ($5), %xmm1
         unpcklpd %xmm1, %xmm1
         1:
         movupd ($2, $0, 8), %xmm0
         mulpd %xmm1, %xmm0
         movupd ($3, $0, 8), %xmm2
         mulpd %xmm2, %xmm0
         movupd %xmm0, ($1, $0, 8)
         addq $$2, $0
         cmpq $4, $0
         jl 1b"
            : "=&r"(idx)
            : "r"(dst), "r"(src), "r"(weight), "r"(vec_limit), "r"(sc_ptr)
            : "xmm0", "xmm1", "xmm2", "cc", "memory" : "volatile")
    vec_limit.to_i32
  end

  # =========================================================================
  # LayerNorm Affine Passes: Float32 (centered & scaled in Float64)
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

  @[TargetFeature("+avx2")]
  def self.layernorm_affine_f32_avx2(dst : Pointer(Float32), src : Pointer(Float32), len : Int32, mean : Float64, inv_std : Float64) : Int32
    vec_limit = (len & ~3).to_i64
    return 0 if vec_limit == 0
    m = mean
    s = inv_std
    m_ptr = pointerof(m)
    s_ptr = pointerof(s)
    idx = 0_i64
    asm("xorq $0, $0
         vbroadcastsd ($4), %ymm1
         vbroadcastsd ($5), %ymm2
         1:
         vmovups ($2, $0, 4), %xmm0
         vcvtps2pd %xmm0, %ymm0
         vsubpd %ymm1, %ymm0, %ymm0
         vmulpd %ymm2, %ymm0, %ymm0
         vcvtpd2ps %ymm0, %xmm0
         vmovups %xmm0, ($1, $0, 4)
         addq $$4, $0
         cmpq $3, $0
         jl 1b
         vzeroupper"
            : "=&r"(idx)
            : "r"(dst), "r"(src), "r"(vec_limit), "r"(m_ptr), "r"(s_ptr)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    vec_limit.to_i32
  end

  def self.layernorm_affine_f32_sse2(dst : Pointer(Float32), src : Pointer(Float32), len : Int32, mean : Float64, inv_std : Float64) : Int32
    vec_limit = (len & ~1).to_i64
    return 0 if vec_limit == 0
    m = mean
    s = inv_std
    m_ptr = pointerof(m)
    s_ptr = pointerof(s)
    idx = 0_i64
    asm("xorq $0, $0
         movsd ($4), %xmm1
         unpcklpd %xmm1, %xmm1
         movsd ($5), %xmm2
         unpcklpd %xmm2, %xmm2
         1:
         movsd ($2, $0, 4), %xmm0
         cvtps2pd %xmm0, %xmm0
         subpd %xmm1, %xmm0
         mulpd %xmm2, %xmm0
         cvtpd2ps %xmm0, %xmm0
         movsd %xmm0, ($1, $0, 4)
         addq $$2, $0
         cmpq $3, $0
         jl 1b"
            : "=&r"(idx)
            : "r"(dst), "r"(src), "r"(vec_limit), "r"(m_ptr), "r"(s_ptr)
            : "xmm0", "xmm1", "xmm2", "cc", "memory" : "volatile")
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

  @[TargetFeature("+avx2")]
  def self.layernorm_affine_w_f32_avx2(dst : Pointer(Float32), src : Pointer(Float32), weight : Pointer(Float32), len : Int32, mean : Float64, inv_std : Float64) : Int32
    vec_limit = (len & ~3).to_i64
    return 0 if vec_limit == 0
    m = mean
    s = inv_std
    m_ptr = pointerof(m)
    s_ptr = pointerof(s)
    idx = 0_i64
    asm("xorq $0, $0
         vbroadcastsd ($5), %ymm1
         vbroadcastsd ($6), %ymm2
         1:
         vmovups ($2, $0, 4), %xmm0
         vcvtps2pd %xmm0, %ymm0
         vsubpd %ymm1, %ymm0, %ymm0
         vmulpd %ymm2, %ymm0, %ymm0
         vcvtpd2ps %ymm0, %xmm0
         vmulps ($3, $0, 4), %xmm0, %xmm0
         vmovups %xmm0, ($1, $0, 4)
         addq $$4, $0
         cmpq $4, $0
         jl 1b
         vzeroupper"
            : "=&r"(idx)
            : "r"(dst), "r"(src), "r"(weight), "r"(vec_limit), "r"(m_ptr), "r"(s_ptr)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    vec_limit.to_i32
  end

  def self.layernorm_affine_w_f32_sse2(dst : Pointer(Float32), src : Pointer(Float32), weight : Pointer(Float32), len : Int32, mean : Float64, inv_std : Float64) : Int32
    vec_limit = (len & ~1).to_i64
    return 0 if vec_limit == 0
    m = mean
    s = inv_std
    m_ptr = pointerof(m)
    s_ptr = pointerof(s)
    idx = 0_i64
    asm("xorq $0, $0
         movsd ($5), %xmm1
         unpcklpd %xmm1, %xmm1
         movsd ($6), %xmm2
         unpcklpd %xmm2, %xmm2
         1:
         movsd ($2, $0, 4), %xmm0
         cvtps2pd %xmm0, %xmm0
         subpd %xmm1, %xmm0
         mulpd %xmm2, %xmm0
         cvtpd2ps %xmm0, %xmm0
         movsd ($3, $0, 4), %xmm3
         mulps %xmm3, %xmm0
         movsd %xmm0, ($1, $0, 4)
         addq $$2, $0
         cmpq $4, $0
         jl 1b"
            : "=&r"(idx)
            : "r"(dst), "r"(src), "r"(weight), "r"(vec_limit), "r"(m_ptr), "r"(s_ptr)
            : "xmm0", "xmm1", "xmm2", "xmm3", "cc", "memory" : "volatile")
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

  @[TargetFeature("+avx2")]
  def self.layernorm_affine_b_f32_avx2(dst : Pointer(Float32), src : Pointer(Float32), bias : Pointer(Float32), len : Int32, mean : Float64, inv_std : Float64) : Int32
    vec_limit = (len & ~3).to_i64
    return 0 if vec_limit == 0
    m = mean
    s = inv_std
    m_ptr = pointerof(m)
    s_ptr = pointerof(s)
    idx = 0_i64
    asm("xorq $0, $0
         vbroadcastsd ($5), %ymm1
         vbroadcastsd ($6), %ymm2
         1:
         vmovups ($2, $0, 4), %xmm0
         vcvtps2pd %xmm0, %ymm0
         vsubpd %ymm1, %ymm0, %ymm0
         vmulpd %ymm2, %ymm0, %ymm0
         vcvtpd2ps %ymm0, %xmm0
         vaddps ($3, $0, 4), %xmm0, %xmm0
         vmovups %xmm0, ($1, $0, 4)
         addq $$4, $0
         cmpq $4, $0
         jl 1b
         vzeroupper"
            : "=&r"(idx)
            : "r"(dst), "r"(src), "r"(bias), "r"(vec_limit), "r"(m_ptr), "r"(s_ptr)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    vec_limit.to_i32
  end

  def self.layernorm_affine_b_f32_sse2(dst : Pointer(Float32), src : Pointer(Float32), bias : Pointer(Float32), len : Int32, mean : Float64, inv_std : Float64) : Int32
    vec_limit = (len & ~1).to_i64
    return 0 if vec_limit == 0
    m = mean
    s = inv_std
    m_ptr = pointerof(m)
    s_ptr = pointerof(s)
    idx = 0_i64
    asm("xorq $0, $0
         movsd ($5), %xmm1
         unpcklpd %xmm1, %xmm1
         movsd ($6), %xmm2
         unpcklpd %xmm2, %xmm2
         1:
         movsd ($2, $0, 4), %xmm0
         cvtps2pd %xmm0, %xmm0
         subpd %xmm1, %xmm0
         mulpd %xmm2, %xmm0
         cvtpd2ps %xmm0, %xmm0
         movsd ($3, $0, 4), %xmm3
         addps %xmm3, %xmm0
         movsd %xmm0, ($1, $0, 4)
         addq $$2, $0
         cmpq $4, $0
         jl 1b"
            : "=&r"(idx)
            : "r"(dst), "r"(src), "r"(bias), "r"(vec_limit), "r"(m_ptr), "r"(s_ptr)
            : "xmm0", "xmm1", "xmm2", "xmm3", "cc", "memory" : "volatile")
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

  @[TargetFeature("+avx2,+fma")]
  def self.layernorm_affine_wb_f32_avx2_fma(dst : Pointer(Float32), src : Pointer(Float32), weight : Pointer(Float32), bias : Pointer(Float32), len : Int32, mean : Float64, inv_std : Float64) : Int32
    vec_limit = (len & ~3).to_i64
    return 0 if vec_limit == 0
    params = StaticArray[mean, inv_std]
    p_ptr = params.to_unsafe
    idx = 0_i64
    asm("xorq $0, $0
         vbroadcastsd ($6), %ymm1
         vbroadcastsd 8($6), %ymm2
         1:
         vmovups ($2, $0, 4), %xmm0
         vcvtps2pd %xmm0, %ymm0
         vsubpd %ymm1, %ymm0, %ymm0
         vmulpd %ymm2, %ymm0, %ymm0
         vcvtpd2ps %ymm0, %xmm0
         vmovups ($3, $0, 4), %xmm3
         vfmadd213ps ($4, $0, 4), %xmm3, %xmm0
         vmovups %xmm0, ($1, $0, 4)
         addq $$4, $0
         cmpq $5, $0
         jl 1b
         vzeroupper"
            : "=&r"(idx)
            : "r"(dst), "r"(src), "r"(weight), "r"(bias), "r"(vec_limit), "r"(p_ptr)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    vec_limit.to_i32
  end

  @[TargetFeature("+avx2")]
  def self.layernorm_affine_wb_f32_avx2(dst : Pointer(Float32), src : Pointer(Float32), weight : Pointer(Float32), bias : Pointer(Float32), len : Int32, mean : Float64, inv_std : Float64) : Int32
    vec_limit = (len & ~3).to_i64
    return 0 if vec_limit == 0
    params = StaticArray[mean, inv_std]
    p_ptr = params.to_unsafe
    idx = 0_i64
    asm("xorq $0, $0
         vbroadcastsd ($6), %ymm1
         vbroadcastsd 8($6), %ymm2
         1:
         vmovups ($2, $0, 4), %xmm0
         vcvtps2pd %xmm0, %ymm0
         vsubpd %ymm1, %ymm0, %ymm0
         vmulpd %ymm2, %ymm0, %ymm0
         vcvtpd2ps %ymm0, %xmm0
         vmulps ($3, $0, 4), %xmm0, %xmm0
         vaddps ($4, $0, 4), %xmm0, %xmm0
         vmovups %xmm0, ($1, $0, 4)
         addq $$4, $0
         cmpq $5, $0
         jl 1b
         vzeroupper"
            : "=&r"(idx)
            : "r"(dst), "r"(src), "r"(weight), "r"(bias), "r"(vec_limit), "r"(p_ptr)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    vec_limit.to_i32
  end

  def self.layernorm_affine_wb_f32_sse2(dst : Pointer(Float32), src : Pointer(Float32), weight : Pointer(Float32), bias : Pointer(Float32), len : Int32, mean : Float64, inv_std : Float64) : Int32
    vec_limit = (len & ~1).to_i64
    return 0 if vec_limit == 0
    params = StaticArray[mean, inv_std]
    p_ptr = params.to_unsafe
    idx = 0_i64
    asm("xorq $0, $0
         movsd ($6), %xmm1
         unpcklpd %xmm1, %xmm1
         movsd 8($6), %xmm2
         unpcklpd %xmm2, %xmm2
         1:
         movsd ($2, $0, 4), %xmm0
         cvtps2pd %xmm0, %xmm0
         subpd %xmm1, %xmm0
         mulpd %xmm2, %xmm0
         cvtpd2ps %xmm0, %xmm0
         movsd ($3, $0, 4), %xmm3
         mulps %xmm3, %xmm0
         movsd ($4, $0, 4), %xmm4
         addps %xmm4, %xmm0
         movsd %xmm0, ($1, $0, 4)
         addq $$2, $0
         cmpq $5, $0
         jl 1b"
            : "=&r"(idx)
            : "r"(dst), "r"(src), "r"(weight), "r"(bias), "r"(vec_limit), "r"(p_ptr)
            : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "cc", "memory" : "volatile")
    vec_limit.to_i32
  end

  # =========================================================================
  # LayerNorm Affine Passes: Float64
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

  @[TargetFeature("+avx2")]
  def self.layernorm_affine_f64_avx2(dst : Pointer(Float64), src : Pointer(Float64), len : Int32, mean : Float64, inv_std : Float64) : Int32
    vec_limit = (len & ~3).to_i64
    return 0 if vec_limit == 0
    m = mean
    s = inv_std
    m_ptr = pointerof(m)
    s_ptr = pointerof(s)
    idx = 0_i64
    asm("xorq $0, $0
         vbroadcastsd ($4), %ymm1
         vbroadcastsd ($5), %ymm2
         1:
         vmovupd ($2, $0, 8), %ymm0
         vsubpd %ymm1, %ymm0, %ymm0
         vmulpd %ymm2, %ymm0, %ymm0
         vmovupd %ymm0, ($1, $0, 8)
         addq $$4, $0
         cmpq $3, $0
         jl 1b
         vzeroupper"
            : "=&r"(idx)
            : "r"(dst), "r"(src), "r"(vec_limit), "r"(m_ptr), "r"(s_ptr)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    vec_limit.to_i32
  end

  def self.layernorm_affine_f64_sse2(dst : Pointer(Float64), src : Pointer(Float64), len : Int32, mean : Float64, inv_std : Float64) : Int32
    vec_limit = (len & ~1).to_i64
    return 0 if vec_limit == 0
    m = mean
    s = inv_std
    m_ptr = pointerof(m)
    s_ptr = pointerof(s)
    idx = 0_i64
    asm("xorq $0, $0
         movsd ($4), %xmm1
         unpcklpd %xmm1, %xmm1
         movsd ($5), %xmm2
         unpcklpd %xmm2, %xmm2
         1:
         movupd ($2, $0, 8), %xmm0
         subpd %xmm1, %xmm0
         mulpd %xmm2, %xmm0
         movupd %xmm0, ($1, $0, 8)
         addq $$2, $0
         cmpq $3, $0
         jl 1b"
            : "=&r"(idx)
            : "r"(dst), "r"(src), "r"(vec_limit), "r"(m_ptr), "r"(s_ptr)
            : "xmm0", "xmm1", "xmm2", "cc", "memory" : "volatile")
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

  @[TargetFeature("+avx2")]
  def self.layernorm_affine_w_f64_avx2(dst : Pointer(Float64), src : Pointer(Float64), weight : Pointer(Float64), len : Int32, mean : Float64, inv_std : Float64) : Int32
    vec_limit = (len & ~3).to_i64
    return 0 if vec_limit == 0
    m = mean
    s = inv_std
    m_ptr = pointerof(m)
    s_ptr = pointerof(s)
    idx = 0_i64
    asm("xorq $0, $0
         vbroadcastsd ($5), %ymm1
         vbroadcastsd ($6), %ymm2
         1:
         vmovupd ($2, $0, 8), %ymm0
         vsubpd %ymm1, %ymm0, %ymm0
         vmulpd %ymm2, %ymm0, %ymm0
         vmulpd ($3, $0, 8), %ymm0, %ymm0
         vmovupd %ymm0, ($1, $0, 8)
         addq $$4, $0
         cmpq $4, $0
         jl 1b
         vzeroupper"
            : "=&r"(idx)
            : "r"(dst), "r"(src), "r"(weight), "r"(vec_limit), "r"(m_ptr), "r"(s_ptr)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    vec_limit.to_i32
  end

  def self.layernorm_affine_w_f64_sse2(dst : Pointer(Float64), src : Pointer(Float64), weight : Pointer(Float64), len : Int32, mean : Float64, inv_std : Float64) : Int32
    vec_limit = (len & ~1).to_i64
    return 0 if vec_limit == 0
    m = mean
    s = inv_std
    m_ptr = pointerof(m)
    s_ptr = pointerof(s)
    idx = 0_i64
    asm("xorq $0, $0
         movsd ($5), %xmm1
         unpcklpd %xmm1, %xmm1
         movsd ($6), %xmm2
         unpcklpd %xmm2, %xmm2
         1:
         movupd ($2, $0, 8), %xmm0
         subpd %xmm1, %xmm0
         mulpd %xmm2, %xmm0
         movupd ($3, $0, 8), %xmm3
         mulpd %xmm3, %xmm0
         movupd %xmm0, ($1, $0, 8)
         addq $$2, $0
         cmpq $4, $0
         jl 1b"
            : "=&r"(idx)
            : "r"(dst), "r"(src), "r"(weight), "r"(vec_limit), "r"(m_ptr), "r"(s_ptr)
            : "xmm0", "xmm1", "xmm2", "xmm3", "cc", "memory" : "volatile")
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

  @[TargetFeature("+avx2,+fma")]
  def self.layernorm_affine_b_f64_avx2_fma(dst : Pointer(Float64), src : Pointer(Float64), bias : Pointer(Float64), len : Int32, mean : Float64, inv_std : Float64) : Int32
    vec_limit = (len & ~3).to_i64
    return 0 if vec_limit == 0
    m = mean
    s = inv_std
    m_ptr = pointerof(m)
    s_ptr = pointerof(s)
    idx = 0_i64
    asm("xorq $0, $0
         vbroadcastsd ($5), %ymm1
         vbroadcastsd ($6), %ymm2
         1:
         vmovupd ($2, $0, 8), %ymm0
         vsubpd %ymm1, %ymm0, %ymm0
         vfmadd213pd ($3, $0, 8), %ymm2, %ymm0
         vmovupd %ymm0, ($1, $0, 8)
         addq $$4, $0
         cmpq $4, $0
         jl 1b
         vzeroupper"
            : "=&r"(idx)
            : "r"(dst), "r"(src), "r"(bias), "r"(vec_limit), "r"(m_ptr), "r"(s_ptr)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    vec_limit.to_i32
  end

  @[TargetFeature("+avx2")]
  def self.layernorm_affine_b_f64_avx2(dst : Pointer(Float64), src : Pointer(Float64), bias : Pointer(Float64), len : Int32, mean : Float64, inv_std : Float64) : Int32
    vec_limit = (len & ~3).to_i64
    return 0 if vec_limit == 0
    m = mean
    s = inv_std
    m_ptr = pointerof(m)
    s_ptr = pointerof(s)
    idx = 0_i64
    asm("xorq $0, $0
         vbroadcastsd ($5), %ymm1
         vbroadcastsd ($6), %ymm2
         1:
         vmovupd ($2, $0, 8), %ymm0
         vsubpd %ymm1, %ymm0, %ymm0
         vmulpd %ymm2, %ymm0, %ymm0
         vaddpd ($3, $0, 8), %ymm0, %ymm0
         vmovupd %ymm0, ($1, $0, 8)
         addq $$4, $0
         cmpq $4, $0
         jl 1b
         vzeroupper"
            : "=&r"(idx)
            : "r"(dst), "r"(src), "r"(bias), "r"(vec_limit), "r"(m_ptr), "r"(s_ptr)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    vec_limit.to_i32
  end

  def self.layernorm_affine_b_f64_sse2(dst : Pointer(Float64), src : Pointer(Float64), bias : Pointer(Float64), len : Int32, mean : Float64, inv_std : Float64) : Int32
    vec_limit = (len & ~1).to_i64
    return 0 if vec_limit == 0
    m = mean
    s = inv_std
    m_ptr = pointerof(m)
    s_ptr = pointerof(s)
    idx = 0_i64
    asm("xorq $0, $0
         movsd ($5), %xmm1
         unpcklpd %xmm1, %xmm1
         movsd ($6), %xmm2
         unpcklpd %xmm2, %xmm2
         1:
         movupd ($2, $0, 8), %xmm0
         subpd %xmm1, %xmm0
         mulpd %xmm2, %xmm0
         movupd ($3, $0, 8), %xmm3
         addpd %xmm3, %xmm0
         movupd %xmm0, ($1, $0, 8)
         addq $$2, $0
         cmpq $4, $0
         jl 1b"
            : "=&r"(idx)
            : "r"(dst), "r"(src), "r"(bias), "r"(vec_limit), "r"(m_ptr), "r"(s_ptr)
            : "xmm0", "xmm1", "xmm2", "xmm3", "cc", "memory" : "volatile")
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

  @[TargetFeature("+avx2,+fma")]
  def self.layernorm_affine_wb_f64_avx2_fma(dst : Pointer(Float64), src : Pointer(Float64), weight : Pointer(Float64), bias : Pointer(Float64), len : Int32, mean : Float64, inv_std : Float64) : Int32
    vec_limit = (len & ~3).to_i64
    return 0 if vec_limit == 0
    params = StaticArray[mean, inv_std]
    p_ptr = params.to_unsafe
    idx = 0_i64
    asm("xorq $0, $0
         vbroadcastsd ($6), %ymm1
         vbroadcastsd 8($6), %ymm2
         1:
         vmovupd ($2, $0, 8), %ymm0
         vsubpd %ymm1, %ymm0, %ymm0
         vmulpd %ymm2, %ymm0, %ymm0
         vmovupd ($3, $0, 8), %ymm3
         vfmadd213pd ($4, $0, 8), %ymm3, %ymm0
         vmovupd %ymm0, ($1, $0, 8)
         addq $$4, $0
         cmpq $5, $0
         jl 1b
         vzeroupper"
            : "=&r"(idx)
            : "r"(dst), "r"(src), "r"(weight), "r"(bias), "r"(vec_limit), "r"(p_ptr)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    vec_limit.to_i32
  end

  @[TargetFeature("+avx2")]
  def self.layernorm_affine_wb_f64_avx2(dst : Pointer(Float64), src : Pointer(Float64), weight : Pointer(Float64), bias : Pointer(Float64), len : Int32, mean : Float64, inv_std : Float64) : Int32
    vec_limit = (len & ~3).to_i64
    return 0 if vec_limit == 0
    params = StaticArray[mean, inv_std]
    p_ptr = params.to_unsafe
    idx = 0_i64
    asm("xorq $0, $0
         vbroadcastsd ($6), %ymm1
         vbroadcastsd 8($6), %ymm2
         1:
         vmovupd ($2, $0, 8), %ymm0
         vsubpd %ymm1, %ymm0, %ymm0
         vmulpd %ymm2, %ymm0, %ymm0
         vmulpd ($3, $0, 8), %ymm0, %ymm0
         vaddpd ($4, $0, 8), %ymm0, %ymm0
         vmovupd %ymm0, ($1, $0, 8)
         addq $$4, $0
         cmpq $5, $0
         jl 1b
         vzeroupper"
            : "=&r"(idx)
            : "r"(dst), "r"(src), "r"(weight), "r"(bias), "r"(vec_limit), "r"(p_ptr)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    vec_limit.to_i32
  end

  def self.layernorm_affine_wb_f64_sse2(dst : Pointer(Float64), src : Pointer(Float64), weight : Pointer(Float64), bias : Pointer(Float64), len : Int32, mean : Float64, inv_std : Float64) : Int32
    vec_limit = (len & ~1).to_i64
    return 0 if vec_limit == 0
    params = StaticArray[mean, inv_std]
    p_ptr = params.to_unsafe
    idx = 0_i64
    asm("xorq $0, $0
         movsd ($6), %xmm1
         unpcklpd %xmm1, %xmm1
         movsd 8($6), %xmm2
         unpcklpd %xmm2, %xmm2
         1:
         movupd ($2, $0, 8), %xmm0
         subpd %xmm1, %xmm0
         mulpd %xmm2, %xmm0
         movupd ($3, $0, 8), %xmm3
         mulpd %xmm3, %xmm0
         movupd ($4, $0, 8), %xmm4
         addpd %xmm4, %xmm0
         movupd %xmm0, ($1, $0, 8)
         addq $$2, $0
         cmpq $5, $0
         jl 1b"
            : "=&r"(idx)
            : "r"(dst), "r"(src), "r"(weight), "r"(bias), "r"(vec_limit), "r"(p_ptr)
            : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "cc", "memory" : "volatile")
    vec_limit.to_i32
  end
end
