# x86-64 normalization kernels in AVX2/.
# Split from src/SIMD/backends/x86/normalization.cr by tools/x86-backend-layout.cr.
# See "Backend Directory Layout" in docs/ARCHITECTURE.md.
module SIMD::X86::Normalization
  @[TargetFeature("+avx2")]
  def self.sum_f32_avx2(src : Pointer(Float32), len : Int32) : Float64
    vec_limit = (len & ~3).to_i64
    return 0.0_f64 if vec_limit == 0
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    idx = 0_i64
    wide = len >= NORM_AVX2_WIDE_MIN ? (len & ~15).to_i64 : 0_i64
    asm("xorq $0, $0
         vxorpd %ymm0, %ymm0, %ymm0
         testq $4, $4
         jz 3f
         vxorpd %xmm3, %xmm3, %xmm3
         vxorpd %xmm4, %xmm4, %xmm4
         vxorpd %xmm5, %xmm5, %xmm5
         4:
         vmovups ($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vaddpd %ymm1, %ymm0, %ymm0
         vmovups 16($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vaddpd %ymm1, %ymm3, %ymm3
         vmovups 32($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vaddpd %ymm1, %ymm4, %ymm4
         vmovups 48($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vaddpd %ymm1, %ymm5, %ymm5
         addq $$16, $0
         cmpq $4, $0
         jl 4b
         vaddpd %ymm4, %ymm0, %ymm0
         vaddpd %ymm5, %ymm3, %ymm3
         vaddpd %ymm3, %ymm0, %ymm0
         cmpq $2, $0
         jge 2f
         3:
         1:
         vmovups ($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vaddpd %ymm1, %ymm0, %ymm0
         addq $$4, $0
         cmpq $2, $0
         jl 1b
         2:
         vextractf128 $$1, %ymm0, %xmm1
         vaddpd %xmm1, %xmm0, %xmm0
         vunpckhpd %xmm0, %xmm0, %xmm1
         vaddsd %xmm1, %xmm0, %xmm0
         vmovsd %xmm0, ($3)
         vzeroupper"
            : "=&r"(idx)
            : "r"(src), "r"(vec_limit), "r"(out_ptr), "r"(wide)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
    out_val
  end

  @[TargetFeature("+avx2")]
  def self.sum_f64_avx2(src : Pointer(Float64), len : Int32) : Float64
    vec_limit = (len & ~3).to_i64
    return 0.0_f64 if vec_limit == 0
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    idx = 0_i64
    wide = len >= NORM_AVX2_WIDE_MIN ? (len & ~31).to_i64 : 0_i64
    asm("xorq $0, $0
         vxorpd %ymm0, %ymm0, %ymm0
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
         vaddpd ($1, $0, 8), %ymm0, %ymm0
         vaddpd 32($1, $0, 8), %ymm3, %ymm3
         vaddpd 64($1, $0, 8), %ymm4, %ymm4
         vaddpd 96($1, $0, 8), %ymm5, %ymm5
         vaddpd 128($1, $0, 8), %ymm6, %ymm6
         vaddpd 160($1, $0, 8), %ymm7, %ymm7
         vaddpd 192($1, $0, 8), %ymm8, %ymm8
         vaddpd 224($1, $0, 8), %ymm9, %ymm9
         addq $$32, $0
         cmpq $4, $0
         jl 4b
         vaddpd %ymm6, %ymm0, %ymm0
         vaddpd %ymm7, %ymm3, %ymm3
         vaddpd %ymm8, %ymm4, %ymm4
         vaddpd %ymm9, %ymm5, %ymm5
         vaddpd %ymm4, %ymm0, %ymm0
         vaddpd %ymm5, %ymm3, %ymm3
         vaddpd %ymm3, %ymm0, %ymm0
         cmpq $2, $0
         jge 2f
         3:
         1:
         vaddpd ($1, $0, 8), %ymm0, %ymm0
         addq $$4, $0
         cmpq $2, $0
         jl 1b
         2:
         vextractf128 $$1, %ymm0, %xmm1
         vaddpd %xmm1, %xmm0, %xmm0
         vunpckhpd %xmm0, %xmm0, %xmm1
         vaddsd %xmm1, %xmm0, %xmm0
         vmovsd %xmm0, ($3)
         vzeroupper"
            : "=&r"(idx)
            : "r"(src), "r"(vec_limit), "r"(out_ptr), "r"(wide)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
    out_val
  end

  @[TargetFeature("+avx2,+fma")]
  def self.sum_sq_f32_avx2_fma(src : Pointer(Float32), len : Int32) : Float64
    vec_limit = (len & ~3).to_i64
    return 0.0_f64 if vec_limit == 0
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    idx = 0_i64
    wide = len >= NORM_AVX2_WIDE_MIN ? (len & ~15).to_i64 : 0_i64
    asm("xorq $0, $0
         vxorpd %ymm0, %ymm0, %ymm0
         testq $4, $4
         jz 3f
         vxorpd %xmm3, %xmm3, %xmm3
         vxorpd %xmm4, %xmm4, %xmm4
         vxorpd %xmm5, %xmm5, %xmm5
         4:
         vmovups ($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vfmadd231pd %ymm1, %ymm1, %ymm0
         vmovups 16($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vfmadd231pd %ymm1, %ymm1, %ymm3
         vmovups 32($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vfmadd231pd %ymm1, %ymm1, %ymm4
         vmovups 48($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vfmadd231pd %ymm1, %ymm1, %ymm5
         addq $$16, $0
         cmpq $4, $0
         jl 4b
         vaddpd %ymm4, %ymm0, %ymm0
         vaddpd %ymm5, %ymm3, %ymm3
         vaddpd %ymm3, %ymm0, %ymm0
         cmpq $2, $0
         jge 2f
         3:
         1:
         vmovups ($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vfmadd231pd %ymm1, %ymm1, %ymm0
         addq $$4, $0
         cmpq $2, $0
         jl 1b
         2:
         vextractf128 $$1, %ymm0, %xmm1
         vaddpd %xmm1, %xmm0, %xmm0
         vunpckhpd %xmm0, %xmm0, %xmm1
         vaddsd %xmm1, %xmm0, %xmm0
         vmovsd %xmm0, ($3)
         vzeroupper"
            : "=&r"(idx)
            : "r"(src), "r"(vec_limit), "r"(out_ptr), "r"(wide)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
    out_val
  end

  @[TargetFeature("+avx2")]
  def self.sum_sq_f32_avx2(src : Pointer(Float32), len : Int32) : Float64
    vec_limit = (len & ~3).to_i64
    return 0.0_f64 if vec_limit == 0
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    idx = 0_i64
    wide = len >= NORM_AVX2_F32_MUL_ADD_WIDE_MIN ? (len & ~15).to_i64 : 0_i64
    asm("xorq $0, $0
         vxorpd %ymm0, %ymm0, %ymm0
         testq $4, $4
         jz 3f
         vxorpd %xmm3, %xmm3, %xmm3
         vxorpd %xmm4, %xmm4, %xmm4
         vxorpd %xmm5, %xmm5, %xmm5
         4:
         vmovups ($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vmulpd %ymm1, %ymm1, %ymm1
         vaddpd %ymm1, %ymm0, %ymm0
         vmovups 16($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vmulpd %ymm1, %ymm1, %ymm1
         vaddpd %ymm1, %ymm3, %ymm3
         vmovups 32($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vmulpd %ymm1, %ymm1, %ymm1
         vaddpd %ymm1, %ymm4, %ymm4
         vmovups 48($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vmulpd %ymm1, %ymm1, %ymm1
         vaddpd %ymm1, %ymm5, %ymm5
         addq $$16, $0
         cmpq $4, $0
         jl 4b
         vaddpd %ymm4, %ymm0, %ymm0
         vaddpd %ymm5, %ymm3, %ymm3
         vaddpd %ymm3, %ymm0, %ymm0
         cmpq $2, $0
         jge 2f
         3:
         1:
         vmovups ($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vmulpd %ymm1, %ymm1, %ymm1
         vaddpd %ymm1, %ymm0, %ymm0
         addq $$4, $0
         cmpq $2, $0
         jl 1b
         2:
         vextractf128 $$1, %ymm0, %xmm1
         vaddpd %xmm1, %xmm0, %xmm0
         vunpckhpd %xmm0, %xmm0, %xmm1
         vaddsd %xmm1, %xmm0, %xmm0
         vmovsd %xmm0, ($3)
         vzeroupper"
            : "=&r"(idx)
            : "r"(src), "r"(vec_limit), "r"(out_ptr), "r"(wide)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
    out_val
  end

  @[TargetFeature("+avx2,+fma")]
  def self.sum_sq_f64_avx2_fma(src : Pointer(Float64), len : Int32) : Float64
    vec_limit = (len & ~3).to_i64
    return 0.0_f64 if vec_limit == 0
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    idx = 0_i64
    wide = len >= NORM_AVX2_WIDE_MIN ? (len & ~31).to_i64 : 0_i64
    asm("xorq $0, $0
         vxorpd %ymm0, %ymm0, %ymm0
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
         vmovupd ($1, $0, 8), %ymm1
         vfmadd231pd %ymm1, %ymm1, %ymm0
         vmovupd 32($1, $0, 8), %ymm1
         vfmadd231pd %ymm1, %ymm1, %ymm3
         vmovupd 64($1, $0, 8), %ymm1
         vfmadd231pd %ymm1, %ymm1, %ymm4
         vmovupd 96($1, $0, 8), %ymm1
         vfmadd231pd %ymm1, %ymm1, %ymm5
         vmovupd 128($1, $0, 8), %ymm1
         vfmadd231pd %ymm1, %ymm1, %ymm6
         vmovupd 160($1, $0, 8), %ymm1
         vfmadd231pd %ymm1, %ymm1, %ymm7
         vmovupd 192($1, $0, 8), %ymm1
         vfmadd231pd %ymm1, %ymm1, %ymm8
         vmovupd 224($1, $0, 8), %ymm1
         vfmadd231pd %ymm1, %ymm1, %ymm9
         addq $$32, $0
         cmpq $4, $0
         jl 4b
         vaddpd %ymm6, %ymm0, %ymm0
         vaddpd %ymm7, %ymm3, %ymm3
         vaddpd %ymm8, %ymm4, %ymm4
         vaddpd %ymm9, %ymm5, %ymm5
         vaddpd %ymm4, %ymm0, %ymm0
         vaddpd %ymm5, %ymm3, %ymm3
         vaddpd %ymm3, %ymm0, %ymm0
         cmpq $2, $0
         jge 2f
         3:
         1:
         vmovupd ($1, $0, 8), %ymm1
         vfmadd231pd %ymm1, %ymm1, %ymm0
         addq $$4, $0
         cmpq $2, $0
         jl 1b
         2:
         vextractf128 $$1, %ymm0, %xmm1
         vaddpd %xmm1, %xmm0, %xmm0
         vunpckhpd %xmm0, %xmm0, %xmm1
         vaddsd %xmm1, %xmm0, %xmm0
         vmovsd %xmm0, ($3)
         vzeroupper"
            : "=&r"(idx)
            : "r"(src), "r"(vec_limit), "r"(out_ptr), "r"(wide)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
    out_val
  end

  @[TargetFeature("+avx2")]
  def self.sum_sq_f64_avx2(src : Pointer(Float64), len : Int32) : Float64
    vec_limit = (len & ~3).to_i64
    return 0.0_f64 if vec_limit == 0
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    idx = 0_i64
    wide = len >= NORM_AVX2_WIDE_MIN ? (len & ~31).to_i64 : 0_i64
    asm("xorq $0, $0
         vxorpd %ymm0, %ymm0, %ymm0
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
         vmovupd ($1, $0, 8), %ymm1
         vmulpd %ymm1, %ymm1, %ymm1
         vaddpd %ymm1, %ymm0, %ymm0
         vmovupd 32($1, $0, 8), %ymm1
         vmulpd %ymm1, %ymm1, %ymm1
         vaddpd %ymm1, %ymm3, %ymm3
         vmovupd 64($1, $0, 8), %ymm1
         vmulpd %ymm1, %ymm1, %ymm1
         vaddpd %ymm1, %ymm4, %ymm4
         vmovupd 96($1, $0, 8), %ymm1
         vmulpd %ymm1, %ymm1, %ymm1
         vaddpd %ymm1, %ymm5, %ymm5
         vmovupd 128($1, $0, 8), %ymm1
         vmulpd %ymm1, %ymm1, %ymm1
         vaddpd %ymm1, %ymm6, %ymm6
         vmovupd 160($1, $0, 8), %ymm1
         vmulpd %ymm1, %ymm1, %ymm1
         vaddpd %ymm1, %ymm7, %ymm7
         vmovupd 192($1, $0, 8), %ymm1
         vmulpd %ymm1, %ymm1, %ymm1
         vaddpd %ymm1, %ymm8, %ymm8
         vmovupd 224($1, $0, 8), %ymm1
         vmulpd %ymm1, %ymm1, %ymm1
         vaddpd %ymm1, %ymm9, %ymm9
         addq $$32, $0
         cmpq $4, $0
         jl 4b
         vaddpd %ymm6, %ymm0, %ymm0
         vaddpd %ymm7, %ymm3, %ymm3
         vaddpd %ymm8, %ymm4, %ymm4
         vaddpd %ymm9, %ymm5, %ymm5
         vaddpd %ymm4, %ymm0, %ymm0
         vaddpd %ymm5, %ymm3, %ymm3
         vaddpd %ymm3, %ymm0, %ymm0
         cmpq $2, $0
         jge 2f
         3:
         1:
         vmovupd ($1, $0, 8), %ymm1
         vmulpd %ymm1, %ymm1, %ymm1
         vaddpd %ymm1, %ymm0, %ymm0
         addq $$4, $0
         cmpq $2, $0
         jl 1b
         2:
         vextractf128 $$1, %ymm0, %xmm1
         vaddpd %xmm1, %xmm0, %xmm0
         vunpckhpd %xmm0, %xmm0, %xmm1
         vaddsd %xmm1, %xmm0, %xmm0
         vmovsd %xmm0, ($3)
         vzeroupper"
            : "=&r"(idx)
            : "r"(src), "r"(vec_limit), "r"(out_ptr), "r"(wide)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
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
    wide = len >= NORM_AVX2_WIDE_MIN ? (len & ~15).to_i64 : 0_i64
    asm("xorq $0, $0
         vxorpd %ymm0, %ymm0, %ymm0
         vbroadcastsd ($3), %ymm2
         testq $5, $5
         jz 3f
         vxorpd %xmm3, %xmm3, %xmm3
         vxorpd %xmm4, %xmm4, %xmm4
         vxorpd %xmm5, %xmm5, %xmm5
         4:
         vmovups ($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vsubpd %ymm2, %ymm1, %ymm1
         vfmadd231pd %ymm1, %ymm1, %ymm0
         vmovups 16($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vsubpd %ymm2, %ymm1, %ymm1
         vfmadd231pd %ymm1, %ymm1, %ymm3
         vmovups 32($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vsubpd %ymm2, %ymm1, %ymm1
         vfmadd231pd %ymm1, %ymm1, %ymm4
         vmovups 48($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vsubpd %ymm2, %ymm1, %ymm1
         vfmadd231pd %ymm1, %ymm1, %ymm5
         addq $$16, $0
         cmpq $5, $0
         jl 4b
         vaddpd %ymm4, %ymm0, %ymm0
         vaddpd %ymm5, %ymm3, %ymm3
         vaddpd %ymm3, %ymm0, %ymm0
         cmpq $2, $0
         jge 2f
         3:
         1:
         vmovups ($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vsubpd %ymm2, %ymm1, %ymm1
         vfmadd231pd %ymm1, %ymm1, %ymm0
         addq $$4, $0
         cmpq $2, $0
         jl 1b
         2:
         vextractf128 $$1, %ymm0, %xmm1
         vaddpd %xmm1, %xmm0, %xmm0
         vunpckhpd %xmm0, %xmm0, %xmm1
         vaddsd %xmm1, %xmm0, %xmm0
         vmovsd %xmm0, ($4)
         vzeroupper"
            : "=&r"(idx)
            : "r"(src), "r"(vec_limit), "r"(m_ptr), "r"(out_ptr), "r"(wide)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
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
    wide = len >= NORM_AVX2_F32_MUL_ADD_WIDE_MIN ? (len & ~15).to_i64 : 0_i64
    asm("xorq $0, $0
         vxorpd %ymm0, %ymm0, %ymm0
         vbroadcastsd ($3), %ymm2
         testq $5, $5
         jz 3f
         vxorpd %xmm3, %xmm3, %xmm3
         vxorpd %xmm4, %xmm4, %xmm4
         vxorpd %xmm5, %xmm5, %xmm5
         4:
         vmovups ($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vsubpd %ymm2, %ymm1, %ymm1
         vmulpd %ymm1, %ymm1, %ymm1
         vaddpd %ymm1, %ymm0, %ymm0
         vmovups 16($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vsubpd %ymm2, %ymm1, %ymm1
         vmulpd %ymm1, %ymm1, %ymm1
         vaddpd %ymm1, %ymm3, %ymm3
         vmovups 32($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vsubpd %ymm2, %ymm1, %ymm1
         vmulpd %ymm1, %ymm1, %ymm1
         vaddpd %ymm1, %ymm4, %ymm4
         vmovups 48($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vsubpd %ymm2, %ymm1, %ymm1
         vmulpd %ymm1, %ymm1, %ymm1
         vaddpd %ymm1, %ymm5, %ymm5
         addq $$16, $0
         cmpq $5, $0
         jl 4b
         vaddpd %ymm4, %ymm0, %ymm0
         vaddpd %ymm5, %ymm3, %ymm3
         vaddpd %ymm3, %ymm0, %ymm0
         cmpq $2, $0
         jge 2f
         3:
         1:
         vmovups ($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vsubpd %ymm2, %ymm1, %ymm1
         vmulpd %ymm1, %ymm1, %ymm1
         vaddpd %ymm1, %ymm0, %ymm0
         addq $$4, $0
         cmpq $2, $0
         jl 1b
         2:
         vextractf128 $$1, %ymm0, %xmm1
         vaddpd %xmm1, %xmm0, %xmm0
         vunpckhpd %xmm0, %xmm0, %xmm1
         vaddsd %xmm1, %xmm0, %xmm0
         vmovsd %xmm0, ($4)
         vzeroupper"
            : "=&r"(idx)
            : "r"(src), "r"(vec_limit), "r"(m_ptr), "r"(out_ptr), "r"(wide)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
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
    wide = len >= NORM_AVX2_WIDE_MIN ? (len & ~31).to_i64 : 0_i64
    asm("xorq $0, $0
         vxorpd %ymm0, %ymm0, %ymm0
         vbroadcastsd ($3), %ymm2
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
         vmovupd ($1, $0, 8), %ymm1
         vsubpd %ymm2, %ymm1, %ymm1
         vfmadd231pd %ymm1, %ymm1, %ymm0
         vmovupd 32($1, $0, 8), %ymm1
         vsubpd %ymm2, %ymm1, %ymm1
         vfmadd231pd %ymm1, %ymm1, %ymm3
         vmovupd 64($1, $0, 8), %ymm1
         vsubpd %ymm2, %ymm1, %ymm1
         vfmadd231pd %ymm1, %ymm1, %ymm4
         vmovupd 96($1, $0, 8), %ymm1
         vsubpd %ymm2, %ymm1, %ymm1
         vfmadd231pd %ymm1, %ymm1, %ymm5
         vmovupd 128($1, $0, 8), %ymm1
         vsubpd %ymm2, %ymm1, %ymm1
         vfmadd231pd %ymm1, %ymm1, %ymm6
         vmovupd 160($1, $0, 8), %ymm1
         vsubpd %ymm2, %ymm1, %ymm1
         vfmadd231pd %ymm1, %ymm1, %ymm7
         vmovupd 192($1, $0, 8), %ymm1
         vsubpd %ymm2, %ymm1, %ymm1
         vfmadd231pd %ymm1, %ymm1, %ymm8
         vmovupd 224($1, $0, 8), %ymm1
         vsubpd %ymm2, %ymm1, %ymm1
         vfmadd231pd %ymm1, %ymm1, %ymm9
         addq $$32, $0
         cmpq $5, $0
         jl 4b
         vaddpd %ymm6, %ymm0, %ymm0
         vaddpd %ymm7, %ymm3, %ymm3
         vaddpd %ymm8, %ymm4, %ymm4
         vaddpd %ymm9, %ymm5, %ymm5
         vaddpd %ymm4, %ymm0, %ymm0
         vaddpd %ymm5, %ymm3, %ymm3
         vaddpd %ymm3, %ymm0, %ymm0
         cmpq $2, $0
         jge 2f
         3:
         1:
         vmovupd ($1, $0, 8), %ymm1
         vsubpd %ymm2, %ymm1, %ymm1
         vfmadd231pd %ymm1, %ymm1, %ymm0
         addq $$4, $0
         cmpq $2, $0
         jl 1b
         2:
         vextractf128 $$1, %ymm0, %xmm1
         vaddpd %xmm1, %xmm0, %xmm0
         vunpckhpd %xmm0, %xmm0, %xmm1
         vaddsd %xmm1, %xmm0, %xmm0
         vmovsd %xmm0, ($4)
         vzeroupper"
            : "=&r"(idx)
            : "r"(src), "r"(vec_limit), "r"(m_ptr), "r"(out_ptr), "r"(wide)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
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
    wide = len >= NORM_AVX2_WIDE_MIN ? (len & ~31).to_i64 : 0_i64
    asm("xorq $0, $0
         vxorpd %ymm0, %ymm0, %ymm0
         vbroadcastsd ($3), %ymm2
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
         vmovupd ($1, $0, 8), %ymm1
         vsubpd %ymm2, %ymm1, %ymm1
         vmulpd %ymm1, %ymm1, %ymm1
         vaddpd %ymm1, %ymm0, %ymm0
         vmovupd 32($1, $0, 8), %ymm1
         vsubpd %ymm2, %ymm1, %ymm1
         vmulpd %ymm1, %ymm1, %ymm1
         vaddpd %ymm1, %ymm3, %ymm3
         vmovupd 64($1, $0, 8), %ymm1
         vsubpd %ymm2, %ymm1, %ymm1
         vmulpd %ymm1, %ymm1, %ymm1
         vaddpd %ymm1, %ymm4, %ymm4
         vmovupd 96($1, $0, 8), %ymm1
         vsubpd %ymm2, %ymm1, %ymm1
         vmulpd %ymm1, %ymm1, %ymm1
         vaddpd %ymm1, %ymm5, %ymm5
         vmovupd 128($1, $0, 8), %ymm1
         vsubpd %ymm2, %ymm1, %ymm1
         vmulpd %ymm1, %ymm1, %ymm1
         vaddpd %ymm1, %ymm6, %ymm6
         vmovupd 160($1, $0, 8), %ymm1
         vsubpd %ymm2, %ymm1, %ymm1
         vmulpd %ymm1, %ymm1, %ymm1
         vaddpd %ymm1, %ymm7, %ymm7
         vmovupd 192($1, $0, 8), %ymm1
         vsubpd %ymm2, %ymm1, %ymm1
         vmulpd %ymm1, %ymm1, %ymm1
         vaddpd %ymm1, %ymm8, %ymm8
         vmovupd 224($1, $0, 8), %ymm1
         vsubpd %ymm2, %ymm1, %ymm1
         vmulpd %ymm1, %ymm1, %ymm1
         vaddpd %ymm1, %ymm9, %ymm9
         addq $$32, $0
         cmpq $5, $0
         jl 4b
         vaddpd %ymm6, %ymm0, %ymm0
         vaddpd %ymm7, %ymm3, %ymm3
         vaddpd %ymm8, %ymm4, %ymm4
         vaddpd %ymm9, %ymm5, %ymm5
         vaddpd %ymm4, %ymm0, %ymm0
         vaddpd %ymm5, %ymm3, %ymm3
         vaddpd %ymm3, %ymm0, %ymm0
         cmpq $2, $0
         jge 2f
         3:
         1:
         vmovupd ($1, $0, 8), %ymm1
         vsubpd %ymm2, %ymm1, %ymm1
         vmulpd %ymm1, %ymm1, %ymm1
         vaddpd %ymm1, %ymm0, %ymm0
         addq $$4, $0
         cmpq $2, $0
         jl 1b
         2:
         vextractf128 $$1, %ymm0, %xmm1
         vaddpd %xmm1, %xmm0, %xmm0
         vunpckhpd %xmm0, %xmm0, %xmm1
         vaddsd %xmm1, %xmm0, %xmm0
         vmovsd %xmm0, ($4)
         vzeroupper"
            : "=&r"(idx)
            : "r"(src), "r"(vec_limit), "r"(m_ptr), "r"(out_ptr), "r"(wide)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
    out_val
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
    SIMD::X86.finish_win64_avx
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
    SIMD::X86.finish_win64_avx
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
    SIMD::X86.finish_win64_avx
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
    SIMD::X86.finish_win64_avx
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
    SIMD::X86.finish_win64_avx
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
    SIMD::X86.finish_win64_avx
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
    SIMD::X86.finish_win64_avx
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
    SIMD::X86.finish_win64_avx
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
    SIMD::X86.finish_win64_avx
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
    SIMD::X86.finish_win64_avx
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
    SIMD::X86.finish_win64_avx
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
    SIMD::X86.finish_win64_avx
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
    SIMD::X86.finish_win64_avx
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
    SIMD::X86.finish_win64_avx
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
    SIMD::X86.finish_win64_avx
    vec_limit.to_i32
  end
end
