# x86-64 normalization kernels in AVX-512/.
# Split from src/SIMD/backends/x86/normalization.cr by tools/x86-backend-layout.cr.
# See "Backend Directory Layout" in docs/ARCHITECTURE.md.
module SIMD::X86::Normalization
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
    wide = len >= NORM_AVX512_WIDE_MIN ? (len & ~31).to_i64 : 0_i64
    asm("xorq $0, $0
         vxorpd %zmm0, %zmm0, %zmm0
         testq $4, $4
         jz 3f
         vxorpd %xmm3, %xmm3, %xmm3
         vxorpd %xmm4, %xmm4, %xmm4
         vxorpd %xmm5, %xmm5, %xmm5
         4:
         vmovups ($1, $0, 4), %ymm1
         vcvtps2pd %ymm1, %zmm1
         vaddpd %zmm1, %zmm0, %zmm0
         vmovups 32($1, $0, 4), %ymm1
         vcvtps2pd %ymm1, %zmm1
         vaddpd %zmm1, %zmm3, %zmm3
         vmovups 64($1, $0, 4), %ymm1
         vcvtps2pd %ymm1, %zmm1
         vaddpd %zmm1, %zmm4, %zmm4
         vmovups 96($1, $0, 4), %ymm1
         vcvtps2pd %ymm1, %zmm1
         vaddpd %zmm1, %zmm5, %zmm5
         addq $$32, $0
         cmpq $4, $0
         jl 4b
         vaddpd %zmm4, %zmm0, %zmm0
         vaddpd %zmm5, %zmm3, %zmm3
         vaddpd %zmm3, %zmm0, %zmm0
         cmpq $2, $0
         jge 2f
         3:
         1:
         vmovups ($1, $0, 4), %ymm1
         vcvtps2pd %ymm1, %zmm1
         vaddpd %zmm1, %zmm0, %zmm0
         addq $$8, $0
         cmpq $2, $0
         jl 1b
         2:
         vextractf64x4 $$1, %zmm0, %ymm1
         vaddpd %ymm1, %ymm0, %ymm0
         vextractf128 $$1, %ymm0, %xmm1
         vaddpd %xmm1, %xmm0, %xmm0
         vunpckhpd %xmm0, %xmm0, %xmm1
         vaddsd %xmm1, %xmm0, %xmm0
         vmovsd %xmm0, ($3)
         vzeroupper"
            : "=&r"(idx)
            : "r"(src), "r"(vec_limit), "r"(out_ptr), "r"(wide)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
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
    wide = len >= NORM_AVX512_WIDE_MIN ? (len & ~63).to_i64 : 0_i64
    asm("xorq $0, $0
         vxorpd %zmm0, %zmm0, %zmm0
         testq $4, $4
         jz 3f
         vxorpd %xmm3, %xmm3, %xmm3
         vxorpd %xmm4, %xmm4, %xmm4
         vxorpd %xmm5, %xmm5, %xmm5
         vxorpd %xmm6, %xmm6, %xmm6
         vxorpd %xmm7, %xmm7, %xmm7
         vxorpd %xmm8, %xmm8, %xmm8
         vxorpd %xmm9, %xmm9, %xmm9
         4:
         vaddpd ($1, $0, 8), %zmm0, %zmm0
         vaddpd 64($1, $0, 8), %zmm3, %zmm3
         vaddpd 128($1, $0, 8), %zmm4, %zmm4
         vaddpd 192($1, $0, 8), %zmm5, %zmm5
         vaddpd 256($1, $0, 8), %zmm6, %zmm6
         vaddpd 320($1, $0, 8), %zmm7, %zmm7
         vaddpd 384($1, $0, 8), %zmm8, %zmm8
         vaddpd 448($1, $0, 8), %zmm9, %zmm9
         addq $$64, $0
         cmpq $4, $0
         jl 4b
         vaddpd %zmm6, %zmm0, %zmm0
         vaddpd %zmm7, %zmm3, %zmm3
         vaddpd %zmm8, %zmm4, %zmm4
         vaddpd %zmm9, %zmm5, %zmm5
         vaddpd %zmm4, %zmm0, %zmm0
         vaddpd %zmm5, %zmm3, %zmm3
         vaddpd %zmm3, %zmm0, %zmm0
         cmpq $2, $0
         jge 2f
         3:
         1:
         vaddpd ($1, $0, 8), %zmm0, %zmm0
         addq $$8, $0
         cmpq $2, $0
         jl 1b
         2:
         vextractf64x4 $$1, %zmm0, %ymm1
         vaddpd %ymm1, %ymm0, %ymm0
         vextractf128 $$1, %ymm0, %xmm1
         vaddpd %xmm1, %xmm0, %xmm0
         vunpckhpd %xmm0, %xmm0, %xmm1
         vaddsd %xmm1, %xmm0, %xmm0
         vmovsd %xmm0, ($3)
         vzeroupper"
            : "=&r"(idx)
            : "r"(src), "r"(vec_limit), "r"(out_ptr), "r"(wide)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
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
    wide = len >= NORM_AVX512_WIDE_MIN ? (len & ~31).to_i64 : 0_i64
    asm("xorq $0, $0
         vxorpd %zmm0, %zmm0, %zmm0
         testq $4, $4
         jz 3f
         vxorpd %xmm3, %xmm3, %xmm3
         vxorpd %xmm4, %xmm4, %xmm4
         vxorpd %xmm5, %xmm5, %xmm5
         4:
         vmovups ($1, $0, 4), %ymm1
         vcvtps2pd %ymm1, %zmm1
         vfmadd231pd %zmm1, %zmm1, %zmm0
         vmovups 32($1, $0, 4), %ymm1
         vcvtps2pd %ymm1, %zmm1
         vfmadd231pd %zmm1, %zmm1, %zmm3
         vmovups 64($1, $0, 4), %ymm1
         vcvtps2pd %ymm1, %zmm1
         vfmadd231pd %zmm1, %zmm1, %zmm4
         vmovups 96($1, $0, 4), %ymm1
         vcvtps2pd %ymm1, %zmm1
         vfmadd231pd %zmm1, %zmm1, %zmm5
         addq $$32, $0
         cmpq $4, $0
         jl 4b
         vaddpd %zmm4, %zmm0, %zmm0
         vaddpd %zmm5, %zmm3, %zmm3
         vaddpd %zmm3, %zmm0, %zmm0
         cmpq $2, $0
         jge 2f
         3:
         1:
         vmovups ($1, $0, 4), %ymm1
         vcvtps2pd %ymm1, %zmm1
         vfmadd231pd %zmm1, %zmm1, %zmm0
         addq $$8, $0
         cmpq $2, $0
         jl 1b
         2:
         vextractf64x4 $$1, %zmm0, %ymm1
         vaddpd %ymm1, %ymm0, %ymm0
         vextractf128 $$1, %ymm0, %xmm1
         vaddpd %xmm1, %xmm0, %xmm0
         vunpckhpd %xmm0, %xmm0, %xmm1
         vaddsd %xmm1, %xmm0, %xmm0
         vmovsd %xmm0, ($3)
         vzeroupper"
            : "=&r"(idx)
            : "r"(src), "r"(vec_limit), "r"(out_ptr), "r"(wide)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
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
    wide = len >= NORM_AVX512_WIDE_MIN ? (len & ~63).to_i64 : 0_i64
    asm("xorq $0, $0
         vxorpd %zmm0, %zmm0, %zmm0
         testq $4, $4
         jz 3f
         vxorpd %xmm3, %xmm3, %xmm3
         vxorpd %xmm4, %xmm4, %xmm4
         vxorpd %xmm5, %xmm5, %xmm5
         vxorpd %xmm6, %xmm6, %xmm6
         vxorpd %xmm7, %xmm7, %xmm7
         vxorpd %xmm8, %xmm8, %xmm8
         vxorpd %xmm9, %xmm9, %xmm9
         4:
         vmovupd ($1, $0, 8), %zmm1
         vfmadd231pd %zmm1, %zmm1, %zmm0
         vmovupd 64($1, $0, 8), %zmm1
         vfmadd231pd %zmm1, %zmm1, %zmm3
         vmovupd 128($1, $0, 8), %zmm1
         vfmadd231pd %zmm1, %zmm1, %zmm4
         vmovupd 192($1, $0, 8), %zmm1
         vfmadd231pd %zmm1, %zmm1, %zmm5
         vmovupd 256($1, $0, 8), %zmm1
         vfmadd231pd %zmm1, %zmm1, %zmm6
         vmovupd 320($1, $0, 8), %zmm1
         vfmadd231pd %zmm1, %zmm1, %zmm7
         vmovupd 384($1, $0, 8), %zmm1
         vfmadd231pd %zmm1, %zmm1, %zmm8
         vmovupd 448($1, $0, 8), %zmm1
         vfmadd231pd %zmm1, %zmm1, %zmm9
         addq $$64, $0
         cmpq $4, $0
         jl 4b
         vaddpd %zmm6, %zmm0, %zmm0
         vaddpd %zmm7, %zmm3, %zmm3
         vaddpd %zmm8, %zmm4, %zmm4
         vaddpd %zmm9, %zmm5, %zmm5
         vaddpd %zmm4, %zmm0, %zmm0
         vaddpd %zmm5, %zmm3, %zmm3
         vaddpd %zmm3, %zmm0, %zmm0
         cmpq $2, $0
         jge 2f
         3:
         1:
         vmovupd ($1, $0, 8), %zmm1
         vfmadd231pd %zmm1, %zmm1, %zmm0
         addq $$8, $0
         cmpq $2, $0
         jl 1b
         2:
         vextractf64x4 $$1, %zmm0, %ymm1
         vaddpd %ymm1, %ymm0, %ymm0
         vextractf128 $$1, %ymm0, %xmm1
         vaddpd %xmm1, %xmm0, %xmm0
         vunpckhpd %xmm0, %xmm0, %xmm1
         vaddsd %xmm1, %xmm0, %xmm0
         vmovsd %xmm0, ($3)
         vzeroupper"
            : "=&r"(idx)
            : "r"(src), "r"(vec_limit), "r"(out_ptr), "r"(wide)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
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
    wide = len >= NORM_AVX512_WIDE_MIN ? (len & ~31).to_i64 : 0_i64
    asm("xorq $0, $0
         vxorpd %zmm0, %zmm0, %zmm0
         vbroadcastsd ($3), %zmm2
         testq $5, $5
         jz 3f
         vxorpd %xmm3, %xmm3, %xmm3
         vxorpd %xmm4, %xmm4, %xmm4
         vxorpd %xmm5, %xmm5, %xmm5
         4:
         vmovups ($1, $0, 4), %ymm1
         vcvtps2pd %ymm1, %zmm1
         vsubpd %zmm2, %zmm1, %zmm1
         vfmadd231pd %zmm1, %zmm1, %zmm0
         vmovups 32($1, $0, 4), %ymm1
         vcvtps2pd %ymm1, %zmm1
         vsubpd %zmm2, %zmm1, %zmm1
         vfmadd231pd %zmm1, %zmm1, %zmm3
         vmovups 64($1, $0, 4), %ymm1
         vcvtps2pd %ymm1, %zmm1
         vsubpd %zmm2, %zmm1, %zmm1
         vfmadd231pd %zmm1, %zmm1, %zmm4
         vmovups 96($1, $0, 4), %ymm1
         vcvtps2pd %ymm1, %zmm1
         vsubpd %zmm2, %zmm1, %zmm1
         vfmadd231pd %zmm1, %zmm1, %zmm5
         addq $$32, $0
         cmpq $5, $0
         jl 4b
         vaddpd %zmm4, %zmm0, %zmm0
         vaddpd %zmm5, %zmm3, %zmm3
         vaddpd %zmm3, %zmm0, %zmm0
         cmpq $2, $0
         jge 2f
         3:
         1:
         vmovups ($1, $0, 4), %ymm1
         vcvtps2pd %ymm1, %zmm1
         vsubpd %zmm2, %zmm1, %zmm1
         vfmadd231pd %zmm1, %zmm1, %zmm0
         addq $$8, $0
         cmpq $2, $0
         jl 1b
         2:
         vextractf64x4 $$1, %zmm0, %ymm1
         vaddpd %ymm1, %ymm0, %ymm0
         vextractf128 $$1, %ymm0, %xmm1
         vaddpd %xmm1, %xmm0, %xmm0
         vunpckhpd %xmm0, %xmm0, %xmm1
         vaddsd %xmm1, %xmm0, %xmm0
         vmovsd %xmm0, ($4)
         vzeroupper"
            : "=&r"(idx)
            : "r"(src), "r"(vec_limit), "r"(m_ptr), "r"(out_ptr), "r"(wide)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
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
    wide = len >= NORM_AVX512_WIDE_MIN ? (len & ~63).to_i64 : 0_i64
    asm("xorq $0, $0
         vxorpd %zmm0, %zmm0, %zmm0
         vbroadcastsd ($3), %zmm2
         testq $5, $5
         jz 3f
         vxorpd %xmm3, %xmm3, %xmm3
         vxorpd %xmm4, %xmm4, %xmm4
         vxorpd %xmm5, %xmm5, %xmm5
         vxorpd %xmm6, %xmm6, %xmm6
         vxorpd %xmm7, %xmm7, %xmm7
         vxorpd %xmm8, %xmm8, %xmm8
         vxorpd %xmm9, %xmm9, %xmm9
         4:
         vmovupd ($1, $0, 8), %zmm1
         vsubpd %zmm2, %zmm1, %zmm1
         vfmadd231pd %zmm1, %zmm1, %zmm0
         vmovupd 64($1, $0, 8), %zmm1
         vsubpd %zmm2, %zmm1, %zmm1
         vfmadd231pd %zmm1, %zmm1, %zmm3
         vmovupd 128($1, $0, 8), %zmm1
         vsubpd %zmm2, %zmm1, %zmm1
         vfmadd231pd %zmm1, %zmm1, %zmm4
         vmovupd 192($1, $0, 8), %zmm1
         vsubpd %zmm2, %zmm1, %zmm1
         vfmadd231pd %zmm1, %zmm1, %zmm5
         vmovupd 256($1, $0, 8), %zmm1
         vsubpd %zmm2, %zmm1, %zmm1
         vfmadd231pd %zmm1, %zmm1, %zmm6
         vmovupd 320($1, $0, 8), %zmm1
         vsubpd %zmm2, %zmm1, %zmm1
         vfmadd231pd %zmm1, %zmm1, %zmm7
         vmovupd 384($1, $0, 8), %zmm1
         vsubpd %zmm2, %zmm1, %zmm1
         vfmadd231pd %zmm1, %zmm1, %zmm8
         vmovupd 448($1, $0, 8), %zmm1
         vsubpd %zmm2, %zmm1, %zmm1
         vfmadd231pd %zmm1, %zmm1, %zmm9
         addq $$64, $0
         cmpq $5, $0
         jl 4b
         vaddpd %zmm6, %zmm0, %zmm0
         vaddpd %zmm7, %zmm3, %zmm3
         vaddpd %zmm8, %zmm4, %zmm4
         vaddpd %zmm9, %zmm5, %zmm5
         vaddpd %zmm4, %zmm0, %zmm0
         vaddpd %zmm5, %zmm3, %zmm3
         vaddpd %zmm3, %zmm0, %zmm0
         cmpq $2, $0
         jge 2f
         3:
         1:
         vmovupd ($1, $0, 8), %zmm1
         vsubpd %zmm2, %zmm1, %zmm1
         vfmadd231pd %zmm1, %zmm1, %zmm0
         addq $$8, $0
         cmpq $2, $0
         jl 1b
         2:
         vextractf64x4 $$1, %zmm0, %ymm1
         vaddpd %ymm1, %ymm0, %ymm0
         vextractf128 $$1, %ymm0, %xmm1
         vaddpd %xmm1, %xmm0, %xmm0
         vunpckhpd %xmm0, %xmm0, %xmm1
         vaddsd %xmm1, %xmm0, %xmm0
         vmovsd %xmm0, ($4)
         vzeroupper"
            : "=&r"(idx)
            : "r"(src), "r"(vec_limit), "r"(m_ptr), "r"(out_ptr), "r"(wide)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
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
    SIMD::X86.finish_win64_avx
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
    SIMD::X86.finish_win64_avx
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
    SIMD::X86.finish_win64_avx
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
    SIMD::X86.finish_win64_avx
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
    SIMD::X86.finish_win64_avx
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
    SIMD::X86.finish_win64_avx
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
    SIMD::X86.finish_win64_avx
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
    SIMD::X86.finish_win64_avx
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
    SIMD::X86.finish_win64_avx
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
    SIMD::X86.finish_win64_avx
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
    SIMD::X86.finish_win64_avx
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
    SIMD::X86.finish_win64_avx
    vec_limit.to_i32
  end
end
