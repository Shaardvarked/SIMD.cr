# Track 4: x86-64 SIMD Linear Algebra Kernels (`axpy_f32/f64`, `gemv_f32/f64`, `gemm_f32/f64`).
#
# Provides AVX-512F+FMA, AVX2+FMA, AVX2, and SSE2 kernels for:
# - AXPY: `y[i] = alpha * x[i] + y[i]`
# - GEMV: 4-row-at-a-time micro-kernels (reusing loaded `x` vectors across 4 rows of `A`)
#         and 1-row dot micro-kernels for tail rows
# - GEMM: register-tiled `4xNR` micro-kernels (`4x32` f32 / `4x16` f64 on AVX-512,
#         `4x16` f32 / `4x8` f64 on AVX2, `4x4` f32 / `4x4` f64 on SSE2) plus `1xW` edge kernels
#
# All AVX-512 / AVX2 kernels emit `vzeroupper` and clobber full `zmm0..zmm15` / `ymm0..ymm15`
# plus `"cc", "memory"` and `"volatile"` for Win64/SysV ABI safety.

# :nodoc:
module SIMD::X86::LinAlg
  # =========================================================================
  # AXPY: y[i] = alpha * x[i] + y[i]
  # =========================================================================

  @[TargetFeature("+avx512f,+fma")]
  def self.axpy_f32_avx512_fma(y : Pointer(Float32), alpha : Float32, x : Pointer(Float32), len : Int32) : Int32
    vec_limit = (len & ~15).to_i64
    return 0 if vec_limit == 0
    a = alpha
    a_ptr = pointerof(a)
    idx = 0_i64
    asm("xorq $0, $0
         vbroadcastss ($3), %zmm0
         1:
         vmovups ($1, $0, 4), %zmm1
         vfmadd231ps ($2, $0, 4), %zmm0, %zmm1
         vmovups %zmm1, ($1, $0, 4)
         addq $$16, $0
         cmpq $4, $0
         jl 1b
         vzeroupper"
            : "=&r"(idx)
            : "r"(y), "r"(x), "r"(a_ptr), "r"(vec_limit)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    vec_limit.to_i32
  end

  @[TargetFeature("+avx2,+fma")]
  def self.axpy_f32_avx2_fma(y : Pointer(Float32), alpha : Float32, x : Pointer(Float32), len : Int32) : Int32
    vec_limit = (len & ~7).to_i64
    return 0 if vec_limit == 0
    a = alpha
    a_ptr = pointerof(a)
    idx = 0_i64
    asm("xorq $0, $0
         vbroadcastss ($3), %ymm0
         1:
         vmovups ($1, $0, 4), %ymm1
         vfmadd231ps ($2, $0, 4), %ymm0, %ymm1
         vmovups %ymm1, ($1, $0, 4)
         addq $$8, $0
         cmpq $4, $0
         jl 1b
         vzeroupper"
            : "=&r"(idx)
            : "r"(y), "r"(x), "r"(a_ptr), "r"(vec_limit)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    vec_limit.to_i32
  end

  @[TargetFeature("+avx2")]
  def self.axpy_f32_avx2(y : Pointer(Float32), alpha : Float32, x : Pointer(Float32), len : Int32) : Int32
    vec_limit = (len & ~7).to_i64
    return 0 if vec_limit == 0
    a = alpha
    a_ptr = pointerof(a)
    idx = 0_i64
    asm("xorq $0, $0
         vbroadcastss ($3), %ymm0
         1:
         vmulps ($2, $0, 4), %ymm0, %ymm1
         vaddps ($1, $0, 4), %ymm1, %ymm1
         vmovups %ymm1, ($1, $0, 4)
         addq $$8, $0
         cmpq $4, $0
         jl 1b
         vzeroupper"
            : "=&r"(idx)
            : "r"(y), "r"(x), "r"(a_ptr), "r"(vec_limit)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    vec_limit.to_i32
  end

  def self.axpy_f32_sse2(y : Pointer(Float32), alpha : Float32, x : Pointer(Float32), len : Int32) : Int32
    vec_limit = (len & ~3).to_i64
    return 0 if vec_limit == 0
    a = alpha
    a_ptr = pointerof(a)
    idx = 0_i64
    asm("xorq $0, $0
         movss ($3), %xmm0
         shufps $$0, %xmm0, %xmm0
         1:
         movups ($2, $0, 4), %xmm1
         mulps %xmm0, %xmm1
         movups ($1, $0, 4), %xmm2
         addps %xmm2, %xmm1
         movups %xmm1, ($1, $0, 4)
         addq $$4, $0
         cmpq $4, $0
         jl 1b"
            : "=&r"(idx)
            : "r"(y), "r"(x), "r"(a_ptr), "r"(vec_limit)
            : "xmm0", "xmm1", "xmm2", "cc", "memory" : "volatile")
    vec_limit.to_i32
  end

  @[TargetFeature("+avx512f,+fma")]
  def self.axpy_f64_avx512_fma(y : Pointer(Float64), alpha : Float64, x : Pointer(Float64), len : Int32) : Int32
    vec_limit = (len & ~7).to_i64
    return 0 if vec_limit == 0
    a = alpha
    a_ptr = pointerof(a)
    idx = 0_i64
    asm("xorq $0, $0
         vbroadcastsd ($3), %zmm0
         1:
         vmovupd ($1, $0, 8), %zmm1
         vfmadd231pd ($2, $0, 8), %zmm0, %zmm1
         vmovupd %zmm1, ($1, $0, 8)
         addq $$8, $0
         cmpq $4, $0
         jl 1b
         vzeroupper"
            : "=&r"(idx)
            : "r"(y), "r"(x), "r"(a_ptr), "r"(vec_limit)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    vec_limit.to_i32
  end

  @[TargetFeature("+avx2,+fma")]
  def self.axpy_f64_avx2_fma(y : Pointer(Float64), alpha : Float64, x : Pointer(Float64), len : Int32) : Int32
    vec_limit = (len & ~3).to_i64
    return 0 if vec_limit == 0
    a = alpha
    a_ptr = pointerof(a)
    idx = 0_i64
    asm("xorq $0, $0
         vbroadcastsd ($3), %ymm0
         1:
         vmovupd ($1, $0, 8), %ymm1
         vfmadd231pd ($2, $0, 8), %ymm0, %ymm1
         vmovupd %ymm1, ($1, $0, 8)
         addq $$4, $0
         cmpq $4, $0
         jl 1b
         vzeroupper"
            : "=&r"(idx)
            : "r"(y), "r"(x), "r"(a_ptr), "r"(vec_limit)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    vec_limit.to_i32
  end

  @[TargetFeature("+avx2")]
  def self.axpy_f64_avx2(y : Pointer(Float64), alpha : Float64, x : Pointer(Float64), len : Int32) : Int32
    vec_limit = (len & ~3).to_i64
    return 0 if vec_limit == 0
    a = alpha
    a_ptr = pointerof(a)
    idx = 0_i64
    asm("xorq $0, $0
         vbroadcastsd ($3), %ymm0
         1:
         vmulpd ($2, $0, 8), %ymm0, %ymm1
         vaddpd ($1, $0, 8), %ymm1, %ymm1
         vmovupd %ymm1, ($1, $0, 8)
         addq $$4, $0
         cmpq $4, $0
         jl 1b
         vzeroupper"
            : "=&r"(idx)
            : "r"(y), "r"(x), "r"(a_ptr), "r"(vec_limit)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    vec_limit.to_i32
  end

  def self.axpy_f64_sse2(y : Pointer(Float64), alpha : Float64, x : Pointer(Float64), len : Int32) : Int32
    vec_limit = (len & ~1).to_i64
    return 0 if vec_limit == 0
    a = alpha
    a_ptr = pointerof(a)
    idx = 0_i64
    asm("xorq $0, $0
         movsd ($3), %xmm0
         unpcklpd %xmm0, %xmm0
         1:
         movupd ($2, $0, 8), %xmm1
         mulpd %xmm0, %xmm1
         movupd ($1, $0, 8), %xmm2
         addpd %xmm2, %xmm1
         movupd %xmm1, ($1, $0, 8)
         addq $$2, $0
         cmpq $4, $0
         jl 1b"
            : "=&r"(idx)
            : "r"(y), "r"(x), "r"(a_ptr), "r"(vec_limit)
            : "xmm0", "xmm1", "xmm2", "cc", "memory" : "volatile")
    vec_limit.to_i32
  end

  # =========================================================================
  # GEMV: 4-row-at-a-time micro-kernels (reuses loaded x across 4 rows of A)
  # =========================================================================

  @[TargetFeature("+avx512f,+fma")]
  def self.gemv4_f32_avx512_fma(
    a0 : Pointer(Float32),
    a1 : Pointer(Float32),
    a2 : Pointer(Float32),
    a3 : Pointer(Float32),
    x : Pointer(Float32),
    vec_limit : Int64,
    out_ptr : Pointer(Float32),
  ) : Nil
    return if vec_limit == 0
    idx = 0_i64
    asm("xorq $0, $0
         vxorps %zmm0, %zmm0, %zmm0
         vxorps %zmm1, %zmm1, %zmm1
         vxorps %zmm2, %zmm2, %zmm2
         vxorps %zmm3, %zmm3, %zmm3
         1:
         vmovups ($5, $0, 4), %zmm4
         vfmadd231ps ($1, $0, 4), %zmm4, %zmm0
         vfmadd231ps ($2, $0, 4), %zmm4, %zmm1
         vfmadd231ps ($3, $0, 4), %zmm4, %zmm2
         vfmadd231ps ($4, $0, 4), %zmm4, %zmm3
         addq $$16, $0
         cmpq $6, $0
         jl 1b
         vextractf64x4 $$1, %zmm0, %ymm5
         vaddps %ymm5, %ymm0, %ymm0
         vextractf128 $$1, %ymm0, %xmm5
         vaddps %xmm5, %xmm0, %xmm0
         vmovhlps %xmm0, %xmm0, %xmm5
         vaddps %xmm5, %xmm0, %xmm0
         vshufps $$1, %xmm0, %xmm0, %xmm5
         vaddss %xmm5, %xmm0, %xmm0
         vmovss %xmm0, 0($7)
         vextractf64x4 $$1, %zmm1, %ymm5
         vaddps %ymm5, %ymm1, %ymm1
         vextractf128 $$1, %ymm1, %xmm5
         vaddps %xmm5, %xmm1, %xmm1
         vmovhlps %xmm1, %xmm1, %xmm5
         vaddps %xmm5, %xmm1, %xmm1
         vshufps $$1, %xmm1, %xmm1, %xmm5
         vaddss %xmm5, %xmm1, %xmm1
         vmovss %xmm1, 4($7)
         vextractf64x4 $$1, %zmm2, %ymm5
         vaddps %ymm5, %ymm2, %ymm2
         vextractf128 $$1, %ymm2, %xmm5
         vaddps %xmm5, %xmm2, %xmm2
         vmovhlps %xmm2, %xmm2, %xmm5
         vaddps %xmm5, %xmm2, %xmm2
         vshufps $$1, %xmm2, %xmm2, %xmm5
         vaddss %xmm5, %xmm2, %xmm2
         vmovss %xmm2, 8($7)
         vextractf64x4 $$1, %zmm3, %ymm5
         vaddps %ymm5, %ymm3, %ymm3
         vextractf128 $$1, %ymm3, %xmm5
         vaddps %xmm5, %xmm3, %xmm3
         vmovhlps %xmm3, %xmm3, %xmm5
         vaddps %xmm5, %xmm3, %xmm3
         vshufps $$1, %xmm3, %xmm3, %xmm5
         vaddss %xmm5, %xmm3, %xmm3
         vmovss %xmm3, 12($7)
         vzeroupper"
            : "=&r"(idx)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(x), "r"(vec_limit), "r"(out_ptr)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
  end

  @[TargetFeature("+avx2,+fma")]
  def self.gemv4_f32_avx2_fma(
    a0 : Pointer(Float32),
    a1 : Pointer(Float32),
    a2 : Pointer(Float32),
    a3 : Pointer(Float32),
    x : Pointer(Float32),
    vec_limit : Int64,
    out_ptr : Pointer(Float32),
  ) : Nil
    return if vec_limit == 0
    idx = 0_i64
    asm("xorq $0, $0
         vxorps %ymm0, %ymm0, %ymm0
         vxorps %ymm1, %ymm1, %ymm1
         vxorps %ymm2, %ymm2, %ymm2
         vxorps %ymm3, %ymm3, %ymm3
         1:
         vmovups ($5, $0, 4), %ymm4
         vfmadd231ps ($1, $0, 4), %ymm4, %ymm0
         vfmadd231ps ($2, $0, 4), %ymm4, %ymm1
         vfmadd231ps ($3, $0, 4), %ymm4, %ymm2
         vfmadd231ps ($4, $0, 4), %ymm4, %ymm3
         addq $$8, $0
         cmpq $6, $0
         jl 1b
         vextractf128 $$1, %ymm0, %xmm5
         vaddps %xmm5, %xmm0, %xmm0
         vmovhlps %xmm0, %xmm0, %xmm5
         vaddps %xmm5, %xmm0, %xmm0
         vshufps $$1, %xmm0, %xmm0, %xmm5
         vaddss %xmm5, %xmm0, %xmm0
         vmovss %xmm0, 0($7)
         vextractf128 $$1, %ymm1, %xmm5
         vaddps %xmm5, %xmm1, %xmm1
         vmovhlps %xmm1, %xmm1, %xmm5
         vaddps %xmm5, %xmm1, %xmm1
         vshufps $$1, %xmm1, %xmm1, %xmm5
         vaddss %xmm5, %xmm1, %xmm1
         vmovss %xmm1, 4($7)
         vextractf128 $$1, %ymm2, %xmm5
         vaddps %xmm5, %xmm2, %xmm2
         vmovhlps %xmm2, %xmm2, %xmm5
         vaddps %xmm5, %xmm2, %xmm2
         vshufps $$1, %xmm2, %xmm2, %xmm5
         vaddss %xmm5, %xmm2, %xmm2
         vmovss %xmm2, 8($7)
         vextractf128 $$1, %ymm3, %xmm5
         vaddps %xmm5, %xmm3, %xmm3
         vmovhlps %xmm3, %xmm3, %xmm5
         vaddps %xmm5, %xmm3, %xmm3
         vshufps $$1, %xmm3, %xmm3, %xmm5
         vaddss %xmm5, %xmm3, %xmm3
         vmovss %xmm3, 12($7)
         vzeroupper"
            : "=&r"(idx)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(x), "r"(vec_limit), "r"(out_ptr)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
  end

  @[TargetFeature("+avx2")]
  def self.gemv4_f32_avx2(
    a0 : Pointer(Float32),
    a1 : Pointer(Float32),
    a2 : Pointer(Float32),
    a3 : Pointer(Float32),
    x : Pointer(Float32),
    vec_limit : Int64,
    out_ptr : Pointer(Float32),
  ) : Nil
    return if vec_limit == 0
    idx = 0_i64
    asm("xorq $0, $0
         vxorps %ymm0, %ymm0, %ymm0
         vxorps %ymm1, %ymm1, %ymm1
         vxorps %ymm2, %ymm2, %ymm2
         vxorps %ymm3, %ymm3, %ymm3
         1:
         vmovups ($5, $0, 4), %ymm4
         vmulps ($1, $0, 4), %ymm4, %ymm5
         vaddps %ymm5, %ymm0, %ymm0
         vmulps ($2, $0, 4), %ymm4, %ymm5
         vaddps %ymm5, %ymm1, %ymm1
         vmulps ($3, $0, 4), %ymm4, %ymm5
         vaddps %ymm5, %ymm2, %ymm2
         vmulps ($4, $0, 4), %ymm4, %ymm5
         vaddps %ymm5, %ymm3, %ymm3
         addq $$8, $0
         cmpq $6, $0
         jl 1b
         vextractf128 $$1, %ymm0, %xmm5
         vaddps %xmm5, %xmm0, %xmm0
         vmovhlps %xmm0, %xmm0, %xmm5
         vaddps %xmm5, %xmm0, %xmm0
         vshufps $$1, %xmm0, %xmm0, %xmm5
         vaddss %xmm5, %xmm0, %xmm0
         vmovss %xmm0, 0($7)
         vextractf128 $$1, %ymm1, %xmm5
         vaddps %xmm5, %xmm1, %xmm1
         vmovhlps %xmm1, %xmm1, %xmm5
         vaddps %xmm5, %xmm1, %xmm1
         vshufps $$1, %xmm1, %xmm1, %xmm5
         vaddss %xmm5, %xmm1, %xmm1
         vmovss %xmm1, 4($7)
         vextractf128 $$1, %ymm2, %xmm5
         vaddps %xmm5, %xmm2, %xmm2
         vmovhlps %xmm2, %xmm2, %xmm5
         vaddps %xmm5, %xmm2, %xmm2
         vshufps $$1, %xmm2, %xmm2, %xmm5
         vaddss %xmm5, %xmm2, %xmm2
         vmovss %xmm2, 8($7)
         vextractf128 $$1, %ymm3, %xmm5
         vaddps %xmm5, %xmm3, %xmm3
         vmovhlps %xmm3, %xmm3, %xmm5
         vaddps %xmm5, %xmm3, %xmm3
         vshufps $$1, %xmm3, %xmm3, %xmm5
         vaddss %xmm5, %xmm3, %xmm3
         vmovss %xmm3, 12($7)
         vzeroupper"
            : "=&r"(idx)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(x), "r"(vec_limit), "r"(out_ptr)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
  end

  def self.gemv4_f32_sse2(
    a0 : Pointer(Float32),
    a1 : Pointer(Float32),
    a2 : Pointer(Float32),
    a3 : Pointer(Float32),
    x : Pointer(Float32),
    vec_limit : Int64,
    out_ptr : Pointer(Float32),
  ) : Nil
    return if vec_limit == 0
    idx = 0_i64
    asm("xorq $0, $0
         xorps %xmm0, %xmm0
         xorps %xmm1, %xmm1
         xorps %xmm2, %xmm2
         xorps %xmm3, %xmm3
         1:
         movups ($5, $0, 4), %xmm4
         movups ($1, $0, 4), %xmm5
         mulps %xmm4, %xmm5
         addps %xmm5, %xmm0
         movups ($2, $0, 4), %xmm5
         mulps %xmm4, %xmm5
         addps %xmm5, %xmm1
         movups ($3, $0, 4), %xmm5
         mulps %xmm4, %xmm5
         addps %xmm5, %xmm2
         movups ($4, $0, 4), %xmm5
         mulps %xmm4, %xmm5
         addps %xmm5, %xmm3
         addq $$4, $0
         cmpq $6, $0
         jl 1b
         movhlps %xmm0, %xmm5
         addps %xmm5, %xmm0
         movaps %xmm0, %xmm5
         shufps $$1, %xmm5, %xmm5
         addss %xmm5, %xmm0
         movss %xmm0, 0($7)
         movhlps %xmm1, %xmm5
         addps %xmm5, %xmm1
         movaps %xmm1, %xmm5
         shufps $$1, %xmm5, %xmm5
         addss %xmm5, %xmm1
         movss %xmm1, 4($7)
         movhlps %xmm2, %xmm5
         addps %xmm5, %xmm2
         movaps %xmm2, %xmm5
         shufps $$1, %xmm5, %xmm5
         addss %xmm5, %xmm2
         movss %xmm2, 8($7)
         movhlps %xmm3, %xmm5
         addps %xmm5, %xmm3
         movaps %xmm3, %xmm5
         shufps $$1, %xmm5, %xmm5
         addss %xmm5, %xmm3
         movss %xmm3, 12($7)"
            : "=&r"(idx)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(x), "r"(vec_limit), "r"(out_ptr)
            : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "cc", "memory" : "volatile")
  end

  @[TargetFeature("+avx512f,+fma")]
  def self.gemv4_f64_avx512_fma(
    a0 : Pointer(Float64),
    a1 : Pointer(Float64),
    a2 : Pointer(Float64),
    a3 : Pointer(Float64),
    x : Pointer(Float64),
    vec_limit : Int64,
    out_ptr : Pointer(Float64),
  ) : Nil
    return if vec_limit == 0
    idx = 0_i64
    asm("xorq $0, $0
         vxorpd %zmm0, %zmm0, %zmm0
         vxorpd %zmm1, %zmm1, %zmm1
         vxorpd %zmm2, %zmm2, %zmm2
         vxorpd %zmm3, %zmm3, %zmm3
         1:
         vmovupd ($5, $0, 8), %zmm4
         vfmadd231pd ($1, $0, 8), %zmm4, %zmm0
         vfmadd231pd ($2, $0, 8), %zmm4, %zmm1
         vfmadd231pd ($3, $0, 8), %zmm4, %zmm2
         vfmadd231pd ($4, $0, 8), %zmm4, %zmm3
         addq $$8, $0
         cmpq $6, $0
         jl 1b
         vextractf64x4 $$1, %zmm0, %ymm5
         vaddpd %ymm5, %ymm0, %ymm0
         vextractf128 $$1, %ymm0, %xmm5
         vaddpd %xmm5, %xmm0, %xmm0
         vunpckhpd %xmm0, %xmm0, %xmm5
         vaddsd %xmm5, %xmm0, %xmm0
         vmovsd %xmm0, 0($7)
         vextractf64x4 $$1, %zmm1, %ymm5
         vaddpd %ymm5, %ymm1, %ymm1
         vextractf128 $$1, %ymm1, %xmm5
         vaddpd %xmm5, %xmm1, %xmm1
         vunpckhpd %xmm1, %xmm1, %xmm5
         vaddsd %xmm5, %xmm1, %xmm1
         vmovsd %xmm1, 8($7)
         vextractf64x4 $$1, %zmm2, %ymm5
         vaddpd %ymm5, %ymm2, %ymm2
         vextractf128 $$1, %ymm2, %xmm5
         vaddpd %xmm5, %xmm2, %xmm2
         vunpckhpd %xmm2, %xmm2, %xmm5
         vaddsd %xmm5, %xmm2, %xmm2
         vmovsd %xmm2, 16($7)
         vextractf64x4 $$1, %zmm3, %ymm5
         vaddpd %ymm5, %ymm3, %ymm3
         vextractf128 $$1, %ymm3, %xmm5
         vaddpd %xmm5, %xmm3, %xmm3
         vunpckhpd %xmm3, %xmm3, %xmm5
         vaddsd %xmm5, %xmm3, %xmm3
         vmovsd %xmm3, 24($7)
         vzeroupper"
            : "=&r"(idx)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(x), "r"(vec_limit), "r"(out_ptr)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
  end

  @[TargetFeature("+avx2,+fma")]
  def self.gemv4_f64_avx2_fma(
    a0 : Pointer(Float64),
    a1 : Pointer(Float64),
    a2 : Pointer(Float64),
    a3 : Pointer(Float64),
    x : Pointer(Float64),
    vec_limit : Int64,
    out_ptr : Pointer(Float64),
  ) : Nil
    return if vec_limit == 0
    idx = 0_i64
    asm("xorq $0, $0
         vxorpd %ymm0, %ymm0, %ymm0
         vxorpd %ymm1, %ymm1, %ymm1
         vxorpd %ymm2, %ymm2, %ymm2
         vxorpd %ymm3, %ymm3, %ymm3
         1:
         vmovupd ($5, $0, 8), %ymm4
         vfmadd231pd ($1, $0, 8), %ymm4, %ymm0
         vfmadd231pd ($2, $0, 8), %ymm4, %ymm1
         vfmadd231pd ($3, $0, 8), %ymm4, %ymm2
         vfmadd231pd ($4, $0, 8), %ymm4, %ymm3
         addq $$4, $0
         cmpq $6, $0
         jl 1b
         vextractf128 $$1, %ymm0, %xmm5
         vaddpd %xmm5, %xmm0, %xmm0
         vunpckhpd %xmm0, %xmm0, %xmm5
         vaddsd %xmm5, %xmm0, %xmm0
         vmovsd %xmm0, 0($7)
         vextractf128 $$1, %ymm1, %xmm5
         vaddpd %xmm5, %xmm1, %xmm1
         vunpckhpd %xmm1, %xmm1, %xmm5
         vaddsd %xmm5, %xmm1, %xmm1
         vmovsd %xmm1, 8($7)
         vextractf128 $$1, %ymm2, %xmm5
         vaddpd %xmm5, %xmm2, %xmm2
         vunpckhpd %xmm2, %xmm2, %xmm5
         vaddsd %xmm5, %xmm2, %xmm2
         vmovsd %xmm2, 16($7)
         vextractf128 $$1, %ymm3, %xmm5
         vaddpd %xmm5, %xmm3, %xmm3
         vunpckhpd %xmm3, %xmm3, %xmm5
         vaddsd %xmm5, %xmm3, %xmm3
         vmovsd %xmm3, 24($7)
         vzeroupper"
            : "=&r"(idx)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(x), "r"(vec_limit), "r"(out_ptr)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
  end

  @[TargetFeature("+avx2")]
  def self.gemv4_f64_avx2(
    a0 : Pointer(Float64),
    a1 : Pointer(Float64),
    a2 : Pointer(Float64),
    a3 : Pointer(Float64),
    x : Pointer(Float64),
    vec_limit : Int64,
    out_ptr : Pointer(Float64),
  ) : Nil
    return if vec_limit == 0
    idx = 0_i64
    asm("xorq $0, $0
         vxorpd %ymm0, %ymm0, %ymm0
         vxorpd %ymm1, %ymm1, %ymm1
         vxorpd %ymm2, %ymm2, %ymm2
         vxorpd %ymm3, %ymm3, %ymm3
         1:
         vmovupd ($5, $0, 8), %ymm4
         vmulpd ($1, $0, 8), %ymm4, %ymm5
         vaddpd %ymm5, %ymm0, %ymm0
         vmulpd ($2, $0, 8), %ymm4, %ymm5
         vaddpd %ymm5, %ymm1, %ymm1
         vmulpd ($3, $0, 8), %ymm4, %ymm5
         vaddpd %ymm5, %ymm2, %ymm2
         vmulpd ($4, $0, 8), %ymm4, %ymm5
         vaddpd %ymm5, %ymm3, %ymm3
         addq $$4, $0
         cmpq $6, $0
         jl 1b
         vextractf128 $$1, %ymm0, %xmm5
         vaddpd %xmm5, %xmm0, %xmm0
         vunpckhpd %xmm0, %xmm0, %xmm5
         vaddsd %xmm5, %xmm0, %xmm0
         vmovsd %xmm0, 0($7)
         vextractf128 $$1, %ymm1, %xmm5
         vaddpd %xmm5, %xmm1, %xmm1
         vunpckhpd %xmm1, %xmm1, %xmm5
         vaddsd %xmm5, %xmm1, %xmm1
         vmovsd %xmm1, 8($7)
         vextractf128 $$1, %ymm2, %xmm5
         vaddpd %xmm5, %xmm2, %xmm2
         vunpckhpd %xmm2, %xmm2, %xmm5
         vaddsd %xmm5, %xmm2, %xmm2
         vmovsd %xmm2, 16($7)
         vextractf128 $$1, %ymm3, %xmm5
         vaddpd %xmm5, %xmm3, %xmm3
         vunpckhpd %xmm3, %xmm3, %xmm5
         vaddsd %xmm5, %xmm3, %xmm3
         vmovsd %xmm3, 24($7)
         vzeroupper"
            : "=&r"(idx)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(x), "r"(vec_limit), "r"(out_ptr)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
  end

  def self.gemv4_f64_sse2(
    a0 : Pointer(Float64),
    a1 : Pointer(Float64),
    a2 : Pointer(Float64),
    a3 : Pointer(Float64),
    x : Pointer(Float64),
    vec_limit : Int64,
    out_ptr : Pointer(Float64),
  ) : Nil
    return if vec_limit == 0
    idx = 0_i64
    asm("xorq $0, $0
         xorpd %xmm0, %xmm0
         xorpd %xmm1, %xmm1
         xorpd %xmm2, %xmm2
         xorpd %xmm3, %xmm3
         1:
         movupd ($5, $0, 8), %xmm4
         movupd ($1, $0, 8), %xmm5
         mulpd %xmm4, %xmm5
         addpd %xmm5, %xmm0
         movupd ($2, $0, 8), %xmm5
         mulpd %xmm4, %xmm5
         addpd %xmm5, %xmm1
         movupd ($3, $0, 8), %xmm5
         mulpd %xmm4, %xmm5
         addpd %xmm5, %xmm2
         movupd ($4, $0, 8), %xmm5
         mulpd %xmm4, %xmm5
         addpd %xmm5, %xmm3
         addq $$2, $0
         cmpq $6, $0
         jl 1b
         movapd %xmm0, %xmm5
         unpckhpd %xmm5, %xmm5
         addsd %xmm5, %xmm0
         movsd %xmm0, 0($7)
         movapd %xmm1, %xmm5
         unpckhpd %xmm5, %xmm5
         addsd %xmm5, %xmm1
         movsd %xmm1, 8($7)
         movapd %xmm2, %xmm5
         unpckhpd %xmm5, %xmm5
         addsd %xmm5, %xmm2
         movsd %xmm2, 16($7)
         movapd %xmm3, %xmm5
         unpckhpd %xmm5, %xmm5
         addsd %xmm5, %xmm3
         movsd %xmm3, 24($7)"
            : "=&r"(idx)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(x), "r"(vec_limit), "r"(out_ptr)
            : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "cc", "memory" : "volatile")
  end

  # =========================================================================
  # GEMV: 1-row dot micro-kernels (for m % 4 tail rows)
  # =========================================================================

  @[TargetFeature("+avx512f,+fma")]
  def self.dot_f32_avx512_fma(a : Pointer(Float32), x : Pointer(Float32), vec_limit : Int64) : Float32
    return 0.0_f32 if vec_limit == 0
    out_val = 0.0_f32
    out_ptr = pointerof(out_val)
    idx = 0_i64
    asm("xorq $0, $0
         vxorps %zmm0, %zmm0, %zmm0
         1:
         vmovups ($2, $0, 4), %zmm1
         vfmadd231ps ($1, $0, 4), %zmm1, %zmm0
         addq $$16, $0
         cmpq $3, $0
         jl 1b
         vextractf64x4 $$1, %zmm0, %ymm1
         vaddps %ymm1, %ymm0, %ymm0
         vextractf128 $$1, %ymm0, %xmm1
         vaddps %xmm1, %xmm0, %xmm0
         vmovhlps %xmm0, %xmm0, %xmm1
         vaddps %xmm1, %xmm0, %xmm0
         vshufps $$1, %xmm0, %xmm0, %xmm1
         vaddss %xmm1, %xmm0, %xmm0
         vmovss %xmm0, ($4)
         vzeroupper"
            : "=&r"(idx)
            : "r"(a), "r"(x), "r"(vec_limit), "r"(out_ptr)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    out_val
  end

  @[TargetFeature("+avx2,+fma")]
  def self.dot_f32_avx2_fma(a : Pointer(Float32), x : Pointer(Float32), vec_limit : Int64) : Float32
    return 0.0_f32 if vec_limit == 0
    out_val = 0.0_f32
    out_ptr = pointerof(out_val)
    idx = 0_i64
    asm("xorq $0, $0
         vxorps %ymm0, %ymm0, %ymm0
         1:
         vmovups ($2, $0, 4), %ymm1
         vfmadd231ps ($1, $0, 4), %ymm1, %ymm0
         addq $$8, $0
         cmpq $3, $0
         jl 1b
         vextractf128 $$1, %ymm0, %xmm1
         vaddps %xmm1, %xmm0, %xmm0
         vmovhlps %xmm0, %xmm0, %xmm1
         vaddps %xmm1, %xmm0, %xmm0
         vshufps $$1, %xmm0, %xmm0, %xmm1
         vaddss %xmm1, %xmm0, %xmm0
         vmovss %xmm0, ($4)
         vzeroupper"
            : "=&r"(idx)
            : "r"(a), "r"(x), "r"(vec_limit), "r"(out_ptr)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    out_val
  end

  @[TargetFeature("+avx2")]
  def self.dot_f32_avx2(a : Pointer(Float32), x : Pointer(Float32), vec_limit : Int64) : Float32
    return 0.0_f32 if vec_limit == 0
    out_val = 0.0_f32
    out_ptr = pointerof(out_val)
    idx = 0_i64
    asm("xorq $0, $0
         vxorps %ymm0, %ymm0, %ymm0
         1:
         vmovups ($2, $0, 4), %ymm1
         vmulps ($1, $0, 4), %ymm1, %ymm1
         vaddps %ymm1, %ymm0, %ymm0
         addq $$8, $0
         cmpq $3, $0
         jl 1b
         vextractf128 $$1, %ymm0, %xmm1
         vaddps %xmm1, %xmm0, %xmm0
         vmovhlps %xmm0, %xmm0, %xmm1
         vaddps %xmm1, %xmm0, %xmm0
         vshufps $$1, %xmm0, %xmm0, %xmm1
         vaddss %xmm1, %xmm0, %xmm0
         vmovss %xmm0, ($4)
         vzeroupper"
            : "=&r"(idx)
            : "r"(a), "r"(x), "r"(vec_limit), "r"(out_ptr)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    out_val
  end

  def self.dot_f32_sse2(a : Pointer(Float32), x : Pointer(Float32), vec_limit : Int64) : Float32
    return 0.0_f32 if vec_limit == 0
    out_val = 0.0_f32
    out_ptr = pointerof(out_val)
    idx = 0_i64
    asm("xorq $0, $0
         xorps %xmm0, %xmm0
         1:
         movups ($1, $0, 4), %xmm1
         movups ($2, $0, 4), %xmm2
         mulps %xmm2, %xmm1
         addps %xmm1, %xmm0
         addq $$4, $0
         cmpq $3, $0
         jl 1b
         movhlps %xmm0, %xmm1
         addps %xmm1, %xmm0
         movaps %xmm0, %xmm1
         shufps $$1, %xmm1, %xmm1
         addss %xmm1, %xmm0
         movss %xmm0, ($4)"
            : "=&r"(idx)
            : "r"(a), "r"(x), "r"(vec_limit), "r"(out_ptr)
            : "xmm0", "xmm1", "xmm2", "cc", "memory" : "volatile")
    out_val
  end

  @[TargetFeature("+avx512f,+fma")]
  def self.dot_f64_avx512_fma(a : Pointer(Float64), x : Pointer(Float64), vec_limit : Int64) : Float64
    return 0.0_f64 if vec_limit == 0
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    idx = 0_i64
    asm("xorq $0, $0
         vxorpd %zmm0, %zmm0, %zmm0
         1:
         vmovupd ($2, $0, 8), %zmm1
         vfmadd231pd ($1, $0, 8), %zmm1, %zmm0
         addq $$8, $0
         cmpq $3, $0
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
            : "r"(a), "r"(x), "r"(vec_limit), "r"(out_ptr)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    out_val
  end

  @[TargetFeature("+avx2,+fma")]
  def self.dot_f64_avx2_fma(a : Pointer(Float64), x : Pointer(Float64), vec_limit : Int64) : Float64
    return 0.0_f64 if vec_limit == 0
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    idx = 0_i64
    asm("xorq $0, $0
         vxorpd %ymm0, %ymm0, %ymm0
         1:
         vmovupd ($2, $0, 8), %ymm1
         vfmadd231pd ($1, $0, 8), %ymm1, %ymm0
         addq $$4, $0
         cmpq $3, $0
         jl 1b
         vextractf128 $$1, %ymm0, %xmm1
         vaddpd %xmm1, %xmm0, %xmm0
         vunpckhpd %xmm0, %xmm0, %xmm1
         vaddsd %xmm1, %xmm0, %xmm0
         vmovsd %xmm0, ($4)
         vzeroupper"
            : "=&r"(idx)
            : "r"(a), "r"(x), "r"(vec_limit), "r"(out_ptr)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    out_val
  end

  @[TargetFeature("+avx2")]
  def self.dot_f64_avx2(a : Pointer(Float64), x : Pointer(Float64), vec_limit : Int64) : Float64
    return 0.0_f64 if vec_limit == 0
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    idx = 0_i64
    asm("xorq $0, $0
         vxorpd %ymm0, %ymm0, %ymm0
         1:
         vmovupd ($2, $0, 8), %ymm1
         vmulpd ($1, $0, 8), %ymm1, %ymm1
         vaddpd %ymm1, %ymm0, %ymm0
         addq $$4, $0
         cmpq $3, $0
         jl 1b
         vextractf128 $$1, %ymm0, %xmm1
         vaddpd %xmm1, %xmm0, %xmm0
         vunpckhpd %xmm0, %xmm0, %xmm1
         vaddsd %xmm1, %xmm0, %xmm0
         vmovsd %xmm0, ($4)
         vzeroupper"
            : "=&r"(idx)
            : "r"(a), "r"(x), "r"(vec_limit), "r"(out_ptr)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    out_val
  end

  def self.dot_f64_sse2(a : Pointer(Float64), x : Pointer(Float64), vec_limit : Int64) : Float64
    return 0.0_f64 if vec_limit == 0
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    idx = 0_i64
    asm("xorq $0, $0
         xorpd %xmm0, %xmm0
         1:
         movupd ($1, $0, 8), %xmm1
         movupd ($2, $0, 8), %xmm2
         mulpd %xmm2, %xmm1
         addpd %xmm1, %xmm0
         addq $$2, $0
         cmpq $3, $0
         jl 1b
         movapd %xmm0, %xmm1
         unpckhpd %xmm1, %xmm1
         addsd %xmm1, %xmm0
         movsd %xmm0, ($4)"
            : "=&r"(idx)
            : "r"(a), "r"(x), "r"(vec_limit), "r"(out_ptr)
            : "xmm0", "xmm1", "xmm2", "cc", "memory" : "volatile")
    out_val
  end

  # =========================================================================
  # GEMM: Register-tiled 4xNR and 1xW micro-kernels
  #
  # Parameter block `params : Pointer(UInt64)` (8 x UInt64 on caller's stack):
  #   [0] = a0 address
  #   [1] = lda_bytes
  #   [2] = b0 address
  #   [3] = ldb_bytes
  #   [4] = c0 address
  #   [5] = ldc_bytes
  #   [6] = kc_len (> 0)
  #   [7] = load_c (0 => overwrite C without reading; 1 => accumulate beta * C)
  # `ab_ptr` points to 2 scalars: [alpha, eff_beta].
  # =========================================================================

  @[TargetFeature("+avx512f,+fma")]
  def self.gemm_4x32_f32_avx512_fma(params : Pointer(UInt64), ab_ptr : Pointer(Float32)) : Nil
    a0 = 0_u64
    a1 = 0_u64
    a2 = 0_u64
    a3 = 0_u64
    bptr = 0_u64
    ldb = 0_u64
    pcnt = 0_u64
    asm("movq 0($7), $0
         movq 8($7), $5
         leaq ($0, $5, 1), $1
         leaq ($1, $5, 1), $2
         leaq ($2, $5, 1), $3
         movq 16($7), $4
         movq 24($7), $5
         movq 48($7), $6
         vxorps %zmm0, %zmm0, %zmm0
         vxorps %zmm1, %zmm1, %zmm1
         vxorps %zmm2, %zmm2, %zmm2
         vxorps %zmm3, %zmm3, %zmm3
         vxorps %zmm4, %zmm4, %zmm4
         vxorps %zmm5, %zmm5, %zmm5
         vxorps %zmm6, %zmm6, %zmm6
         vxorps %zmm7, %zmm7, %zmm7
         1:
         vmovups 0($4), %zmm8
         vmovups 64($4), %zmm9
         vbroadcastss ($0), %zmm10
         vfmadd231ps %zmm8, %zmm10, %zmm0
         vfmadd231ps %zmm9, %zmm10, %zmm1
         vbroadcastss ($1), %zmm10
         vfmadd231ps %zmm8, %zmm10, %zmm2
         vfmadd231ps %zmm9, %zmm10, %zmm3
         vbroadcastss ($2), %zmm10
         vfmadd231ps %zmm8, %zmm10, %zmm4
         vfmadd231ps %zmm9, %zmm10, %zmm5
         vbroadcastss ($3), %zmm10
         vfmadd231ps %zmm8, %zmm10, %zmm6
         vfmadd231ps %zmm9, %zmm10, %zmm7
         addq $$4, $0
         addq $$4, $1
         addq $$4, $2
         addq $$4, $3
         addq $5, $4
         decq $6
         jnz 1b
         vbroadcastss 0($8), %zmm10
         vmulps %zmm10, %zmm0, %zmm0
         vmulps %zmm10, %zmm1, %zmm1
         vmulps %zmm10, %zmm2, %zmm2
         vmulps %zmm10, %zmm3, %zmm3
         vmulps %zmm10, %zmm4, %zmm4
         vmulps %zmm10, %zmm5, %zmm5
         vmulps %zmm10, %zmm6, %zmm6
         vmulps %zmm10, %zmm7, %zmm7
         movq 32($7), $0
         movq 40($7), $5
         movq 56($7), $6
         testq $6, $6
         jz 2f
         vbroadcastss 4($8), %zmm11
         vmovups 0($0), %zmm8
         vfmadd231ps %zmm11, %zmm8, %zmm0
         vmovups %zmm0, 0($0)
         vmovups 64($0), %zmm9
         vfmadd231ps %zmm11, %zmm9, %zmm1
         vmovups %zmm1, 64($0)
         addq $5, $0
         vmovups 0($0), %zmm8
         vfmadd231ps %zmm11, %zmm8, %zmm2
         vmovups %zmm2, 0($0)
         vmovups 64($0), %zmm9
         vfmadd231ps %zmm11, %zmm9, %zmm3
         vmovups %zmm3, 64($0)
         addq $5, $0
         vmovups 0($0), %zmm8
         vfmadd231ps %zmm11, %zmm8, %zmm4
         vmovups %zmm4, 0($0)
         vmovups 64($0), %zmm9
         vfmadd231ps %zmm11, %zmm9, %zmm5
         vmovups %zmm5, 64($0)
         addq $5, $0
         vmovups 0($0), %zmm8
         vfmadd231ps %zmm11, %zmm8, %zmm6
         vmovups %zmm6, 0($0)
         vmovups 64($0), %zmm9
         vfmadd231ps %zmm11, %zmm9, %zmm7
         vmovups %zmm7, 64($0)
         jmp 3f
         2:
         vmovups %zmm0, 0($0)
         vmovups %zmm1, 64($0)
         addq $5, $0
         vmovups %zmm2, 0($0)
         vmovups %zmm3, 64($0)
         addq $5, $0
         vmovups %zmm4, 0($0)
         vmovups %zmm5, 64($0)
         addq $5, $0
         vmovups %zmm6, 0($0)
         vmovups %zmm7, 64($0)
         3:
         vzeroupper"
            : "=&r"(a0), "=&r"(a1), "=&r"(a2), "=&r"(a3), "=&r"(bptr), "=&r"(ldb), "=&r"(pcnt)
            : "r"(params), "r"(ab_ptr)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
  end

  @[TargetFeature("+avx512f,+fma")]
  def self.gemm_1x16_f32_avx512_fma(params : Pointer(UInt64), ab_ptr : Pointer(Float32)) : Nil
    a0 = 0_u64
    bptr = 0_u64
    ldb = 0_u64
    pcnt = 0_u64
    asm("movq 0($4), $0
         movq 16($4), $1
         movq 24($4), $2
         movq 48($4), $3
         vxorps %zmm0, %zmm0, %zmm0
         1:
         vmovups 0($1), %zmm1
         vbroadcastss ($0), %zmm2
         vfmadd231ps %zmm1, %zmm2, %zmm0
         addq $$4, $0
         addq $2, $1
         decq $3
         jnz 1b
         vbroadcastss 0($5), %zmm2
         vmulps %zmm2, %zmm0, %zmm0
         movq 32($4), $0
         movq 56($4), $3
         testq $3, $3
         jz 2f
         vbroadcastss 4($5), %zmm2
         vmovups 0($0), %zmm1
         vfmadd231ps %zmm2, %zmm1, %zmm0
         2:
         vmovups %zmm0, 0($0)
         vzeroupper"
            : "=&r"(a0), "=&r"(bptr), "=&r"(ldb), "=&r"(pcnt)
            : "r"(params), "r"(ab_ptr)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
  end

  @[TargetFeature("+avx512f,+fma")]
  def self.gemm_4x16_f64_avx512_fma(params : Pointer(UInt64), ab_ptr : Pointer(Float64)) : Nil
    a0 = 0_u64
    a1 = 0_u64
    a2 = 0_u64
    a3 = 0_u64
    bptr = 0_u64
    ldb = 0_u64
    pcnt = 0_u64
    asm("movq 0($7), $0
         movq 8($7), $5
         leaq ($0, $5, 1), $1
         leaq ($1, $5, 1), $2
         leaq ($2, $5, 1), $3
         movq 16($7), $4
         movq 24($7), $5
         movq 48($7), $6
         vxorpd %zmm0, %zmm0, %zmm0
         vxorpd %zmm1, %zmm1, %zmm1
         vxorpd %zmm2, %zmm2, %zmm2
         vxorpd %zmm3, %zmm3, %zmm3
         vxorpd %zmm4, %zmm4, %zmm4
         vxorpd %zmm5, %zmm5, %zmm5
         vxorpd %zmm6, %zmm6, %zmm6
         vxorpd %zmm7, %zmm7, %zmm7
         1:
         vmovupd 0($4), %zmm8
         vmovupd 64($4), %zmm9
         vbroadcastsd ($0), %zmm10
         vfmadd231pd %zmm8, %zmm10, %zmm0
         vfmadd231pd %zmm9, %zmm10, %zmm1
         vbroadcastsd ($1), %zmm10
         vfmadd231pd %zmm8, %zmm10, %zmm2
         vfmadd231pd %zmm9, %zmm10, %zmm3
         vbroadcastsd ($2), %zmm10
         vfmadd231pd %zmm8, %zmm10, %zmm4
         vfmadd231pd %zmm9, %zmm10, %zmm5
         vbroadcastsd ($3), %zmm10
         vfmadd231pd %zmm8, %zmm10, %zmm6
         vfmadd231pd %zmm9, %zmm10, %zmm7
         addq $$8, $0
         addq $$8, $1
         addq $$8, $2
         addq $$8, $3
         addq $5, $4
         decq $6
         jnz 1b
         vbroadcastsd 0($8), %zmm10
         vmulpd %zmm10, %zmm0, %zmm0
         vmulpd %zmm10, %zmm1, %zmm1
         vmulpd %zmm10, %zmm2, %zmm2
         vmulpd %zmm10, %zmm3, %zmm3
         vmulpd %zmm10, %zmm4, %zmm4
         vmulpd %zmm10, %zmm5, %zmm5
         vmulpd %zmm10, %zmm6, %zmm6
         vmulpd %zmm10, %zmm7, %zmm7
         movq 32($7), $0
         movq 40($7), $5
         movq 56($7), $6
         testq $6, $6
         jz 2f
         vbroadcastsd 8($8), %zmm11
         vmovupd 0($0), %zmm8
         vfmadd231pd %zmm11, %zmm8, %zmm0
         vmovupd %zmm0, 0($0)
         vmovupd 64($0), %zmm9
         vfmadd231pd %zmm11, %zmm9, %zmm1
         vmovupd %zmm1, 64($0)
         addq $5, $0
         vmovupd 0($0), %zmm8
         vfmadd231pd %zmm11, %zmm8, %zmm2
         vmovupd %zmm2, 0($0)
         vmovupd 64($0), %zmm9
         vfmadd231pd %zmm11, %zmm9, %zmm3
         vmovupd %zmm3, 64($0)
         addq $5, $0
         vmovupd 0($0), %zmm8
         vfmadd231pd %zmm11, %zmm8, %zmm4
         vmovupd %zmm4, 0($0)
         vmovupd 64($0), %zmm9
         vfmadd231pd %zmm11, %zmm9, %zmm5
         vmovupd %zmm5, 64($0)
         addq $5, $0
         vmovupd 0($0), %zmm8
         vfmadd231pd %zmm11, %zmm8, %zmm6
         vmovupd %zmm6, 0($0)
         vmovupd 64($0), %zmm9
         vfmadd231pd %zmm11, %zmm9, %zmm7
         vmovupd %zmm7, 64($0)
         jmp 3f
         2:
         vmovupd %zmm0, 0($0)
         vmovupd %zmm1, 64($0)
         addq $5, $0
         vmovupd %zmm2, 0($0)
         vmovupd %zmm3, 64($0)
         addq $5, $0
         vmovupd %zmm4, 0($0)
         vmovupd %zmm5, 64($0)
         addq $5, $0
         vmovupd %zmm6, 0($0)
         vmovupd %zmm7, 64($0)
         3:
         vzeroupper"
            : "=&r"(a0), "=&r"(a1), "=&r"(a2), "=&r"(a3), "=&r"(bptr), "=&r"(ldb), "=&r"(pcnt)
            : "r"(params), "r"(ab_ptr)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
  end

  @[TargetFeature("+avx512f,+fma")]
  def self.gemm_1x8_f64_avx512_fma(params : Pointer(UInt64), ab_ptr : Pointer(Float64)) : Nil
    a0 = 0_u64
    bptr = 0_u64
    ldb = 0_u64
    pcnt = 0_u64
    asm("movq 0($4), $0
         movq 16($4), $1
         movq 24($4), $2
         movq 48($4), $3
         vxorpd %zmm0, %zmm0, %zmm0
         1:
         vmovupd 0($1), %zmm1
         vbroadcastsd ($0), %zmm2
         vfmadd231pd %zmm1, %zmm2, %zmm0
         addq $$8, $0
         addq $2, $1
         decq $3
         jnz 1b
         vbroadcastsd 0($5), %zmm2
         vmulpd %zmm2, %zmm0, %zmm0
         movq 32($4), $0
         movq 56($4), $3
         testq $3, $3
         jz 2f
         vbroadcastsd 8($5), %zmm2
         vmovupd 0($0), %zmm1
         vfmadd231pd %zmm2, %zmm1, %zmm0
         2:
         vmovupd %zmm0, 0($0)
         vzeroupper"
            : "=&r"(a0), "=&r"(bptr), "=&r"(ldb), "=&r"(pcnt)
            : "r"(params), "r"(ab_ptr)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
  end

  @[TargetFeature("+avx2,+fma")]
  def self.gemm_4x16_f32_avx2_fma(params : Pointer(UInt64), ab_ptr : Pointer(Float32)) : Nil
    a0 = 0_u64
    a1 = 0_u64
    a2 = 0_u64
    a3 = 0_u64
    bptr = 0_u64
    ldb = 0_u64
    pcnt = 0_u64
    asm("movq 0($7), $0
         movq 8($7), $5
         leaq ($0, $5, 1), $1
         leaq ($1, $5, 1), $2
         leaq ($2, $5, 1), $3
         movq 16($7), $4
         movq 24($7), $5
         movq 48($7), $6
         vxorps %ymm0, %ymm0, %ymm0
         vxorps %ymm1, %ymm1, %ymm1
         vxorps %ymm2, %ymm2, %ymm2
         vxorps %ymm3, %ymm3, %ymm3
         vxorps %ymm4, %ymm4, %ymm4
         vxorps %ymm5, %ymm5, %ymm5
         vxorps %ymm6, %ymm6, %ymm6
         vxorps %ymm7, %ymm7, %ymm7
         1:
         vmovups 0($4), %ymm8
         vmovups 32($4), %ymm9
         vbroadcastss ($0), %ymm10
         vfmadd231ps %ymm8, %ymm10, %ymm0
         vfmadd231ps %ymm9, %ymm10, %ymm1
         vbroadcastss ($1), %ymm10
         vfmadd231ps %ymm8, %ymm10, %ymm2
         vfmadd231ps %ymm9, %ymm10, %ymm3
         vbroadcastss ($2), %ymm10
         vfmadd231ps %ymm8, %ymm10, %ymm4
         vfmadd231ps %ymm9, %ymm10, %ymm5
         vbroadcastss ($3), %ymm10
         vfmadd231ps %ymm8, %ymm10, %ymm6
         vfmadd231ps %ymm9, %ymm10, %ymm7
         addq $$4, $0
         addq $$4, $1
         addq $$4, $2
         addq $$4, $3
         addq $5, $4
         decq $6
         jnz 1b
         vbroadcastss 0($8), %ymm10
         vmulps %ymm10, %ymm0, %ymm0
         vmulps %ymm10, %ymm1, %ymm1
         vmulps %ymm10, %ymm2, %ymm2
         vmulps %ymm10, %ymm3, %ymm3
         vmulps %ymm10, %ymm4, %ymm4
         vmulps %ymm10, %ymm5, %ymm5
         vmulps %ymm10, %ymm6, %ymm6
         vmulps %ymm10, %ymm7, %ymm7
         movq 32($7), $0
         movq 40($7), $5
         movq 56($7), $6
         testq $6, $6
         jz 2f
         vbroadcastss 4($8), %ymm11
         vmovups 0($0), %ymm8
         vfmadd231ps %ymm11, %ymm8, %ymm0
         vmovups %ymm0, 0($0)
         vmovups 32($0), %ymm9
         vfmadd231ps %ymm11, %ymm9, %ymm1
         vmovups %ymm1, 32($0)
         addq $5, $0
         vmovups 0($0), %ymm8
         vfmadd231ps %ymm11, %ymm8, %ymm2
         vmovups %ymm2, 0($0)
         vmovups 32($0), %ymm9
         vfmadd231ps %ymm11, %ymm9, %ymm3
         vmovups %ymm3, 32($0)
         addq $5, $0
         vmovups 0($0), %ymm8
         vfmadd231ps %ymm11, %ymm8, %ymm4
         vmovups %ymm4, 0($0)
         vmovups 32($0), %ymm9
         vfmadd231ps %ymm11, %ymm9, %ymm5
         vmovups %ymm5, 32($0)
         addq $5, $0
         vmovups 0($0), %ymm8
         vfmadd231ps %ymm11, %ymm8, %ymm6
         vmovups %ymm6, 0($0)
         vmovups 32($0), %ymm9
         vfmadd231ps %ymm11, %ymm9, %ymm7
         vmovups %ymm7, 32($0)
         jmp 3f
         2:
         vmovups %ymm0, 0($0)
         vmovups %ymm1, 32($0)
         addq $5, $0
         vmovups %ymm2, 0($0)
         vmovups %ymm3, 32($0)
         addq $5, $0
         vmovups %ymm4, 0($0)
         vmovups %ymm5, 32($0)
         addq $5, $0
         vmovups %ymm6, 0($0)
         vmovups %ymm7, 32($0)
         3:
         vzeroupper"
            : "=&r"(a0), "=&r"(a1), "=&r"(a2), "=&r"(a3), "=&r"(bptr), "=&r"(ldb), "=&r"(pcnt)
            : "r"(params), "r"(ab_ptr)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
  end

  @[TargetFeature("+avx2,+fma")]
  def self.gemm_1x8_f32_avx2_fma(params : Pointer(UInt64), ab_ptr : Pointer(Float32)) : Nil
    a0 = 0_u64
    bptr = 0_u64
    ldb = 0_u64
    pcnt = 0_u64
    asm("movq 0($4), $0
         movq 16($4), $1
         movq 24($4), $2
         movq 48($4), $3
         vxorps %ymm0, %ymm0, %ymm0
         1:
         vmovups 0($1), %ymm1
         vbroadcastss ($0), %ymm2
         vfmadd231ps %ymm1, %ymm2, %ymm0
         addq $$4, $0
         addq $2, $1
         decq $3
         jnz 1b
         vbroadcastss 0($5), %ymm2
         vmulps %ymm2, %ymm0, %ymm0
         movq 32($4), $0
         movq 56($4), $3
         testq $3, $3
         jz 2f
         vbroadcastss 4($5), %ymm2
         vmovups 0($0), %ymm1
         vfmadd231ps %ymm2, %ymm1, %ymm0
         2:
         vmovups %ymm0, 0($0)
         vzeroupper"
            : "=&r"(a0), "=&r"(bptr), "=&r"(ldb), "=&r"(pcnt)
            : "r"(params), "r"(ab_ptr)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
  end

  @[TargetFeature("+avx2,+fma")]
  def self.gemm_4x8_f64_avx2_fma(params : Pointer(UInt64), ab_ptr : Pointer(Float64)) : Nil
    a0 = 0_u64
    a1 = 0_u64
    a2 = 0_u64
    a3 = 0_u64
    bptr = 0_u64
    ldb = 0_u64
    pcnt = 0_u64
    asm("movq 0($7), $0
         movq 8($7), $5
         leaq ($0, $5, 1), $1
         leaq ($1, $5, 1), $2
         leaq ($2, $5, 1), $3
         movq 16($7), $4
         movq 24($7), $5
         movq 48($7), $6
         vxorpd %ymm0, %ymm0, %ymm0
         vxorpd %ymm1, %ymm1, %ymm1
         vxorpd %ymm2, %ymm2, %ymm2
         vxorpd %ymm3, %ymm3, %ymm3
         vxorpd %ymm4, %ymm4, %ymm4
         vxorpd %ymm5, %ymm5, %ymm5
         vxorpd %ymm6, %ymm6, %ymm6
         vxorpd %ymm7, %ymm7, %ymm7
         1:
         vmovupd 0($4), %ymm8
         vmovupd 32($4), %ymm9
         vbroadcastsd ($0), %ymm10
         vfmadd231pd %ymm8, %ymm10, %ymm0
         vfmadd231pd %ymm9, %ymm10, %ymm1
         vbroadcastsd ($1), %ymm10
         vfmadd231pd %ymm8, %ymm10, %ymm2
         vfmadd231pd %ymm9, %ymm10, %ymm3
         vbroadcastsd ($2), %ymm10
         vfmadd231pd %ymm8, %ymm10, %ymm4
         vfmadd231pd %ymm9, %ymm10, %ymm5
         vbroadcastsd ($3), %ymm10
         vfmadd231pd %ymm8, %ymm10, %ymm6
         vfmadd231pd %ymm9, %ymm10, %ymm7
         addq $$8, $0
         addq $$8, $1
         addq $$8, $2
         addq $$8, $3
         addq $5, $4
         decq $6
         jnz 1b
         vbroadcastsd 0($8), %ymm10
         vmulpd %ymm10, %ymm0, %ymm0
         vmulpd %ymm10, %ymm1, %ymm1
         vmulpd %ymm10, %ymm2, %ymm2
         vmulpd %ymm10, %ymm3, %ymm3
         vmulpd %ymm10, %ymm4, %ymm4
         vmulpd %ymm10, %ymm5, %ymm5
         vmulpd %ymm10, %ymm6, %ymm6
         vmulpd %ymm10, %ymm7, %ymm7
         movq 32($7), $0
         movq 40($7), $5
         movq 56($7), $6
         testq $6, $6
         jz 2f
         vbroadcastsd 8($8), %ymm11
         vmovupd 0($0), %ymm8
         vfmadd231pd %ymm11, %ymm8, %ymm0
         vmovupd %ymm0, 0($0)
         vmovupd 32($0), %ymm9
         vfmadd231pd %ymm11, %ymm9, %ymm1
         vmovupd %ymm1, 32($0)
         addq $5, $0
         vmovupd 0($0), %ymm8
         vfmadd231pd %ymm11, %ymm8, %ymm2
         vmovupd %ymm2, 0($0)
         vmovupd 32($0), %ymm9
         vfmadd231pd %ymm11, %ymm9, %ymm3
         vmovupd %ymm3, 32($0)
         addq $5, $0
         vmovupd 0($0), %ymm8
         vfmadd231pd %ymm11, %ymm8, %ymm4
         vmovupd %ymm4, 0($0)
         vmovupd 32($0), %ymm9
         vfmadd231pd %ymm11, %ymm9, %ymm5
         vmovupd %ymm5, 32($0)
         addq $5, $0
         vmovupd 0($0), %ymm8
         vfmadd231pd %ymm11, %ymm8, %ymm6
         vmovupd %ymm6, 0($0)
         vmovupd 32($0), %ymm9
         vfmadd231pd %ymm11, %ymm9, %ymm7
         vmovupd %ymm7, 32($0)
         jmp 3f
         2:
         vmovupd %ymm0, 0($0)
         vmovupd %ymm1, 32($0)
         addq $5, $0
         vmovupd %ymm2, 0($0)
         vmovupd %ymm3, 32($0)
         addq $5, $0
         vmovupd %ymm4, 0($0)
         vmovupd %ymm5, 32($0)
         addq $5, $0
         vmovupd %ymm6, 0($0)
         vmovupd %ymm7, 32($0)
         3:
         vzeroupper"
            : "=&r"(a0), "=&r"(a1), "=&r"(a2), "=&r"(a3), "=&r"(bptr), "=&r"(ldb), "=&r"(pcnt)
            : "r"(params), "r"(ab_ptr)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
  end

  @[TargetFeature("+avx2,+fma")]
  def self.gemm_1x4_f64_avx2_fma(params : Pointer(UInt64), ab_ptr : Pointer(Float64)) : Nil
    a0 = 0_u64
    bptr = 0_u64
    ldb = 0_u64
    pcnt = 0_u64
    asm("movq 0($4), $0
         movq 16($4), $1
         movq 24($4), $2
         movq 48($4), $3
         vxorpd %ymm0, %ymm0, %ymm0
         1:
         vmovupd 0($1), %ymm1
         vbroadcastsd ($0), %ymm2
         vfmadd231pd %ymm1, %ymm2, %ymm0
         addq $$8, $0
         addq $2, $1
         decq $3
         jnz 1b
         vbroadcastsd 0($5), %ymm2
         vmulpd %ymm2, %ymm0, %ymm0
         movq 32($4), $0
         movq 56($4), $3
         testq $3, $3
         jz 2f
         vbroadcastsd 8($5), %ymm2
         vmovupd 0($0), %ymm1
         vfmadd231pd %ymm2, %ymm1, %ymm0
         2:
         vmovupd %ymm0, 0($0)
         vzeroupper"
            : "=&r"(a0), "=&r"(bptr), "=&r"(ldb), "=&r"(pcnt)
            : "r"(params), "r"(ab_ptr)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
  end

  @[TargetFeature("+avx2")]
  def self.gemm_4x16_f32_avx2(params : Pointer(UInt64), ab_ptr : Pointer(Float32)) : Nil
    a0 = 0_u64
    a1 = 0_u64
    a2 = 0_u64
    a3 = 0_u64
    bptr = 0_u64
    ldb = 0_u64
    pcnt = 0_u64
    asm("movq 0($7), $0
         movq 8($7), $5
         leaq ($0, $5, 1), $1
         leaq ($1, $5, 1), $2
         leaq ($2, $5, 1), $3
         movq 16($7), $4
         movq 24($7), $5
         movq 48($7), $6
         vxorps %ymm0, %ymm0, %ymm0
         vxorps %ymm1, %ymm1, %ymm1
         vxorps %ymm2, %ymm2, %ymm2
         vxorps %ymm3, %ymm3, %ymm3
         vxorps %ymm4, %ymm4, %ymm4
         vxorps %ymm5, %ymm5, %ymm5
         vxorps %ymm6, %ymm6, %ymm6
         vxorps %ymm7, %ymm7, %ymm7
         1:
         vmovups 0($4), %ymm8
         vmovups 32($4), %ymm9
         vbroadcastss ($0), %ymm10
         vmulps %ymm8, %ymm10, %ymm11
         vaddps %ymm11, %ymm0, %ymm0
         vmulps %ymm9, %ymm10, %ymm11
         vaddps %ymm11, %ymm1, %ymm1
         vbroadcastss ($1), %ymm10
         vmulps %ymm8, %ymm10, %ymm11
         vaddps %ymm11, %ymm2, %ymm2
         vmulps %ymm9, %ymm10, %ymm11
         vaddps %ymm11, %ymm3, %ymm3
         vbroadcastss ($2), %ymm10
         vmulps %ymm8, %ymm10, %ymm11
         vaddps %ymm11, %ymm4, %ymm4
         vmulps %ymm9, %ymm10, %ymm11
         vaddps %ymm11, %ymm5, %ymm5
         vbroadcastss ($3), %ymm10
         vmulps %ymm8, %ymm10, %ymm11
         vaddps %ymm11, %ymm6, %ymm6
         vmulps %ymm9, %ymm10, %ymm11
         vaddps %ymm11, %ymm7, %ymm7
         addq $$4, $0
         addq $$4, $1
         addq $$4, $2
         addq $$4, $3
         addq $5, $4
         decq $6
         jnz 1b
         vbroadcastss 0($8), %ymm10
         vmulps %ymm10, %ymm0, %ymm0
         vmulps %ymm10, %ymm1, %ymm1
         vmulps %ymm10, %ymm2, %ymm2
         vmulps %ymm10, %ymm3, %ymm3
         vmulps %ymm10, %ymm4, %ymm4
         vmulps %ymm10, %ymm5, %ymm5
         vmulps %ymm10, %ymm6, %ymm6
         vmulps %ymm10, %ymm7, %ymm7
         movq 32($7), $0
         movq 40($7), $5
         movq 56($7), $6
         testq $6, $6
         jz 2f
         vbroadcastss 4($8), %ymm11
         vmulps 0($0), %ymm11, %ymm8
         vaddps %ymm8, %ymm0, %ymm0
         vmovups %ymm0, 0($0)
         vmulps 32($0), %ymm11, %ymm9
         vaddps %ymm9, %ymm1, %ymm1
         vmovups %ymm1, 32($0)
         addq $5, $0
         vmulps 0($0), %ymm11, %ymm8
         vaddps %ymm8, %ymm2, %ymm2
         vmovups %ymm2, 0($0)
         vmulps 32($0), %ymm11, %ymm9
         vaddps %ymm9, %ymm3, %ymm3
         vmovups %ymm3, 32($0)
         addq $5, $0
         vmulps 0($0), %ymm11, %ymm8
         vaddps %ymm8, %ymm4, %ymm4
         vmovups %ymm4, 0($0)
         vmulps 32($0), %ymm11, %ymm9
         vaddps %ymm9, %ymm5, %ymm5
         vmovups %ymm5, 32($0)
         addq $5, $0
         vmulps 0($0), %ymm11, %ymm8
         vaddps %ymm8, %ymm6, %ymm6
         vmovups %ymm6, 0($0)
         vmulps 32($0), %ymm11, %ymm9
         vaddps %ymm9, %ymm7, %ymm7
         vmovups %ymm7, 32($0)
         jmp 3f
         2:
         vmovups %ymm0, 0($0)
         vmovups %ymm1, 32($0)
         addq $5, $0
         vmovups %ymm2, 0($0)
         vmovups %ymm3, 32($0)
         addq $5, $0
         vmovups %ymm4, 0($0)
         vmovups %ymm5, 32($0)
         addq $5, $0
         vmovups %ymm6, 0($0)
         vmovups %ymm7, 32($0)
         3:
         vzeroupper"
            : "=&r"(a0), "=&r"(a1), "=&r"(a2), "=&r"(a3), "=&r"(bptr), "=&r"(ldb), "=&r"(pcnt)
            : "r"(params), "r"(ab_ptr)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
  end

  @[TargetFeature("+avx2")]
  def self.gemm_1x8_f32_avx2(params : Pointer(UInt64), ab_ptr : Pointer(Float32)) : Nil
    a0 = 0_u64
    bptr = 0_u64
    ldb = 0_u64
    pcnt = 0_u64
    asm("movq 0($4), $0
         movq 16($4), $1
         movq 24($4), $2
         movq 48($4), $3
         vxorps %ymm0, %ymm0, %ymm0
         1:
         vmovups 0($1), %ymm1
         vbroadcastss ($0), %ymm2
         vmulps %ymm1, %ymm2, %ymm1
         vaddps %ymm1, %ymm0, %ymm0
         addq $$4, $0
         addq $2, $1
         decq $3
         jnz 1b
         vbroadcastss 0($5), %ymm2
         vmulps %ymm2, %ymm0, %ymm0
         movq 32($4), $0
         movq 56($4), $3
         testq $3, $3
         jz 2f
         vbroadcastss 4($5), %ymm2
         vmulps 0($0), %ymm2, %ymm1
         vaddps %ymm1, %ymm0, %ymm0
         2:
         vmovups %ymm0, 0($0)
         vzeroupper"
            : "=&r"(a0), "=&r"(bptr), "=&r"(ldb), "=&r"(pcnt)
            : "r"(params), "r"(ab_ptr)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
  end

  @[TargetFeature("+avx2")]
  def self.gemm_4x8_f64_avx2(params : Pointer(UInt64), ab_ptr : Pointer(Float64)) : Nil
    a0 = 0_u64
    a1 = 0_u64
    a2 = 0_u64
    a3 = 0_u64
    bptr = 0_u64
    ldb = 0_u64
    pcnt = 0_u64
    asm("movq 0($7), $0
         movq 8($7), $5
         leaq ($0, $5, 1), $1
         leaq ($1, $5, 1), $2
         leaq ($2, $5, 1), $3
         movq 16($7), $4
         movq 24($7), $5
         movq 48($7), $6
         vxorpd %ymm0, %ymm0, %ymm0
         vxorpd %ymm1, %ymm1, %ymm1
         vxorpd %ymm2, %ymm2, %ymm2
         vxorpd %ymm3, %ymm3, %ymm3
         vxorpd %ymm4, %ymm4, %ymm4
         vxorpd %ymm5, %ymm5, %ymm5
         vxorpd %ymm6, %ymm6, %ymm6
         vxorpd %ymm7, %ymm7, %ymm7
         1:
         vmovupd 0($4), %ymm8
         vmovupd 32($4), %ymm9
         vbroadcastsd ($0), %ymm10
         vmulpd %ymm8, %ymm10, %ymm11
         vaddpd %ymm11, %ymm0, %ymm0
         vmulpd %ymm9, %ymm10, %ymm11
         vaddpd %ymm11, %ymm1, %ymm1
         vbroadcastsd ($1), %ymm10
         vmulpd %ymm8, %ymm10, %ymm11
         vaddpd %ymm11, %ymm2, %ymm2
         vmulpd %ymm9, %ymm10, %ymm11
         vaddpd %ymm11, %ymm3, %ymm3
         vbroadcastsd ($2), %ymm10
         vmulpd %ymm8, %ymm10, %ymm11
         vaddpd %ymm11, %ymm4, %ymm4
         vmulpd %ymm9, %ymm10, %ymm11
         vaddpd %ymm11, %ymm5, %ymm5
         vbroadcastsd ($3), %ymm10
         vmulpd %ymm8, %ymm10, %ymm11
         vaddpd %ymm11, %ymm6, %ymm6
         vmulpd %ymm9, %ymm10, %ymm11
         vaddpd %ymm11, %ymm7, %ymm7
         addq $$8, $0
         addq $$8, $1
         addq $$8, $2
         addq $$8, $3
         addq $5, $4
         decq $6
         jnz 1b
         vbroadcastsd 0($8), %ymm10
         vmulpd %ymm10, %ymm0, %ymm0
         vmulpd %ymm10, %ymm1, %ymm1
         vmulpd %ymm10, %ymm2, %ymm2
         vmulpd %ymm10, %ymm3, %ymm3
         vmulpd %ymm10, %ymm4, %ymm4
         vmulpd %ymm10, %ymm5, %ymm5
         vmulpd %ymm10, %ymm6, %ymm6
         vmulpd %ymm10, %ymm7, %ymm7
         movq 32($7), $0
         movq 40($7), $5
         movq 56($7), $6
         testq $6, $6
         jz 2f
         vbroadcastsd 8($8), %ymm11
         vmulpd 0($0), %ymm11, %ymm8
         vaddpd %ymm8, %ymm0, %ymm0
         vmovupd %ymm0, 0($0)
         vmulpd 32($0), %ymm11, %ymm9
         vaddpd %ymm9, %ymm1, %ymm1
         vmovupd %ymm1, 32($0)
         addq $5, $0
         vmulpd 0($0), %ymm11, %ymm8
         vaddpd %ymm8, %ymm2, %ymm2
         vmovupd %ymm2, 0($0)
         vmulpd 32($0), %ymm11, %ymm9
         vaddpd %ymm9, %ymm3, %ymm3
         vmovupd %ymm3, 32($0)
         addq $5, $0
         vmulpd 0($0), %ymm11, %ymm8
         vaddpd %ymm8, %ymm4, %ymm4
         vmovupd %ymm4, 0($0)
         vmulpd 32($0), %ymm11, %ymm9
         vaddpd %ymm9, %ymm5, %ymm5
         vmovupd %ymm5, 32($0)
         addq $5, $0
         vmulpd 0($0), %ymm11, %ymm8
         vaddpd %ymm8, %ymm6, %ymm6
         vmovupd %ymm6, 0($0)
         vmulpd 32($0), %ymm11, %ymm9
         vaddpd %ymm9, %ymm7, %ymm7
         vmovupd %ymm7, 32($0)
         jmp 3f
         2:
         vmovupd %ymm0, 0($0)
         vmovupd %ymm1, 32($0)
         addq $5, $0
         vmovupd %ymm2, 0($0)
         vmovupd %ymm3, 32($0)
         addq $5, $0
         vmovupd %ymm4, 0($0)
         vmovupd %ymm5, 32($0)
         addq $5, $0
         vmovupd %ymm6, 0($0)
         vmovupd %ymm7, 32($0)
         3:
         vzeroupper"
            : "=&r"(a0), "=&r"(a1), "=&r"(a2), "=&r"(a3), "=&r"(bptr), "=&r"(ldb), "=&r"(pcnt)
            : "r"(params), "r"(ab_ptr)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
  end

  @[TargetFeature("+avx2")]
  def self.gemm_1x4_f64_avx2(params : Pointer(UInt64), ab_ptr : Pointer(Float64)) : Nil
    a0 = 0_u64
    bptr = 0_u64
    ldb = 0_u64
    pcnt = 0_u64
    asm("movq 0($4), $0
         movq 16($4), $1
         movq 24($4), $2
         movq 48($4), $3
         vxorpd %ymm0, %ymm0, %ymm0
         1:
         vmovupd 0($1), %ymm1
         vbroadcastsd ($0), %ymm2
         vmulpd %ymm1, %ymm2, %ymm1
         vaddpd %ymm1, %ymm0, %ymm0
         addq $$8, $0
         addq $2, $1
         decq $3
         jnz 1b
         vbroadcastsd 0($5), %ymm2
         vmulpd %ymm2, %ymm0, %ymm0
         movq 32($4), $0
         movq 56($4), $3
         testq $3, $3
         jz 2f
         vbroadcastsd 8($5), %ymm2
         vmulpd 0($0), %ymm2, %ymm1
         vaddpd %ymm1, %ymm0, %ymm0
         2:
         vmovupd %ymm0, 0($0)
         vzeroupper"
            : "=&r"(a0), "=&r"(bptr), "=&r"(ldb), "=&r"(pcnt)
            : "r"(params), "r"(ab_ptr)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
  end

  def self.gemm_4x4_f32_sse2(params : Pointer(UInt64), ab_ptr : Pointer(Float32)) : Nil
    a0 = 0_u64
    a1 = 0_u64
    a2 = 0_u64
    a3 = 0_u64
    bptr = 0_u64
    ldb = 0_u64
    pcnt = 0_u64
    asm("movq 0($7), $0
         movq 8($7), $5
         leaq ($0, $5, 1), $1
         leaq ($1, $5, 1), $2
         leaq ($2, $5, 1), $3
         movq 16($7), $4
         movq 24($7), $5
         movq 48($7), $6
         xorps %xmm0, %xmm0
         xorps %xmm1, %xmm1
         xorps %xmm2, %xmm2
         xorps %xmm3, %xmm3
         1:
         movups 0($4), %xmm4
         movss ($0), %xmm5
         shufps $$0, %xmm5, %xmm5
         mulps %xmm4, %xmm5
         addps %xmm5, %xmm0
         movss ($1), %xmm5
         shufps $$0, %xmm5, %xmm5
         mulps %xmm4, %xmm5
         addps %xmm5, %xmm1
         movss ($2), %xmm5
         shufps $$0, %xmm5, %xmm5
         mulps %xmm4, %xmm5
         addps %xmm5, %xmm2
         movss ($3), %xmm5
         shufps $$0, %xmm5, %xmm5
         mulps %xmm4, %xmm5
         addps %xmm5, %xmm3
         addq $$4, $0
         addq $$4, $1
         addq $$4, $2
         addq $$4, $3
         addq $5, $4
         decq $6
         jnz 1b
         movss 0($8), %xmm5
         shufps $$0, %xmm5, %xmm5
         mulps %xmm5, %xmm0
         mulps %xmm5, %xmm1
         mulps %xmm5, %xmm2
         mulps %xmm5, %xmm3
         movq 32($7), $0
         movq 40($7), $5
         movq 56($7), $6
         testq $6, $6
         jz 2f
         movss 4($8), %xmm5
         shufps $$0, %xmm5, %xmm5
         movups 0($0), %xmm4
         mulps %xmm5, %xmm4
         addps %xmm4, %xmm0
         movups %xmm0, 0($0)
         addq $5, $0
         movups 0($0), %xmm4
         mulps %xmm5, %xmm4
         addps %xmm4, %xmm1
         movups %xmm1, 0($0)
         addq $5, $0
         movups 0($0), %xmm4
         mulps %xmm5, %xmm4
         addps %xmm4, %xmm2
         movups %xmm2, 0($0)
         addq $5, $0
         movups 0($0), %xmm4
         mulps %xmm5, %xmm4
         addps %xmm4, %xmm3
         movups %xmm3, 0($0)
         jmp 3f
         2:
         movups %xmm0, 0($0)
         addq $5, $0
         movups %xmm1, 0($0)
         addq $5, $0
         movups %xmm2, 0($0)
         addq $5, $0
         movups %xmm3, 0($0)
         3:"
            : "=&r"(a0), "=&r"(a1), "=&r"(a2), "=&r"(a3), "=&r"(bptr), "=&r"(ldb), "=&r"(pcnt)
            : "r"(params), "r"(ab_ptr)
            : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "cc", "memory" : "volatile")
  end

  def self.gemm_1x4_f32_sse2(params : Pointer(UInt64), ab_ptr : Pointer(Float32)) : Nil
    a0 = 0_u64
    bptr = 0_u64
    ldb = 0_u64
    pcnt = 0_u64
    asm("movq 0($4), $0
         movq 16($4), $1
         movq 24($4), $2
         movq 48($4), $3
         xorps %xmm0, %xmm0
         1:
         movups 0($1), %xmm1
         movss ($0), %xmm2
         shufps $$0, %xmm2, %xmm2
         mulps %xmm2, %xmm1
         addps %xmm1, %xmm0
         addq $$4, $0
         addq $2, $1
         decq $3
         jnz 1b
         movss 0($5), %xmm2
         shufps $$0, %xmm2, %xmm2
         mulps %xmm2, %xmm0
         movq 32($4), $0
         movq 56($4), $3
         testq $3, $3
         jz 2f
         movss 4($5), %xmm2
         shufps $$0, %xmm2, %xmm2
         movups 0($0), %xmm1
         mulps %xmm2, %xmm1
         addps %xmm1, %xmm0
         2:
         movups %xmm0, 0($0)"
            : "=&r"(a0), "=&r"(bptr), "=&r"(ldb), "=&r"(pcnt)
            : "r"(params), "r"(ab_ptr)
            : "xmm0", "xmm1", "xmm2", "cc", "memory" : "volatile")
  end

  def self.gemm_4x4_f64_sse2(params : Pointer(UInt64), ab_ptr : Pointer(Float64)) : Nil
    a0 = 0_u64
    a1 = 0_u64
    a2 = 0_u64
    a3 = 0_u64
    bptr = 0_u64
    ldb = 0_u64
    pcnt = 0_u64
    asm("movq 0($7), $0
         movq 8($7), $5
         leaq ($0, $5, 1), $1
         leaq ($1, $5, 1), $2
         leaq ($2, $5, 1), $3
         movq 16($7), $4
         movq 24($7), $5
         movq 48($7), $6
         xorpd %xmm0, %xmm0
         xorpd %xmm1, %xmm1
         xorpd %xmm2, %xmm2
         xorpd %xmm3, %xmm3
         xorpd %xmm4, %xmm4
         xorpd %xmm5, %xmm5
         xorpd %xmm6, %xmm6
         xorpd %xmm7, %xmm7
         1:
         movupd 0($4), %xmm8
         movupd 16($4), %xmm9
         movsd ($0), %xmm10
         unpcklpd %xmm10, %xmm10
         movapd %xmm8, %xmm11
         mulpd %xmm10, %xmm11
         addpd %xmm11, %xmm0
         movapd %xmm9, %xmm11
         mulpd %xmm10, %xmm11
         addpd %xmm11, %xmm1
         movsd ($1), %xmm10
         unpcklpd %xmm10, %xmm10
         movapd %xmm8, %xmm11
         mulpd %xmm10, %xmm11
         addpd %xmm11, %xmm2
         movapd %xmm9, %xmm11
         mulpd %xmm10, %xmm11
         addpd %xmm11, %xmm3
         movsd ($2), %xmm10
         unpcklpd %xmm10, %xmm10
         movapd %xmm8, %xmm11
         mulpd %xmm10, %xmm11
         addpd %xmm11, %xmm4
         movapd %xmm9, %xmm11
         mulpd %xmm10, %xmm11
         addpd %xmm11, %xmm5
         movsd ($3), %xmm10
         unpcklpd %xmm10, %xmm10
         movapd %xmm8, %xmm11
         mulpd %xmm10, %xmm11
         addpd %xmm11, %xmm6
         movapd %xmm9, %xmm11
         mulpd %xmm10, %xmm11
         addpd %xmm11, %xmm7
         addq $$8, $0
         addq $$8, $1
         addq $$8, $2
         addq $$8, $3
         addq $5, $4
         decq $6
         jnz 1b
         movsd 0($8), %xmm10
         unpcklpd %xmm10, %xmm10
         mulpd %xmm10, %xmm0
         mulpd %xmm10, %xmm1
         mulpd %xmm10, %xmm2
         mulpd %xmm10, %xmm3
         mulpd %xmm10, %xmm4
         mulpd %xmm10, %xmm5
         mulpd %xmm10, %xmm6
         mulpd %xmm10, %xmm7
         movq 32($7), $0
         movq 40($7), $5
         movq 56($7), $6
         testq $6, $6
         jz 2f
         movsd 8($8), %xmm10
         unpcklpd %xmm10, %xmm10
         movupd 0($0), %xmm8
         mulpd %xmm10, %xmm8
         addpd %xmm8, %xmm0
         movupd %xmm0, 0($0)
         movupd 16($0), %xmm9
         mulpd %xmm10, %xmm9
         addpd %xmm9, %xmm1
         movupd %xmm1, 16($0)
         addq $5, $0
         movupd 0($0), %xmm8
         mulpd %xmm10, %xmm8
         addpd %xmm8, %xmm2
         movupd %xmm2, 0($0)
         movupd 16($0), %xmm9
         mulpd %xmm10, %xmm9
         addpd %xmm9, %xmm3
         movupd %xmm3, 16($0)
         addq $5, $0
         movupd 0($0), %xmm8
         mulpd %xmm10, %xmm8
         addpd %xmm8, %xmm4
         movupd %xmm4, 0($0)
         movupd 16($0), %xmm9
         mulpd %xmm10, %xmm9
         addpd %xmm9, %xmm5
         movupd %xmm5, 16($0)
         addq $5, $0
         movupd 0($0), %xmm8
         mulpd %xmm10, %xmm8
         addpd %xmm8, %xmm6
         movupd %xmm6, 0($0)
         movupd 16($0), %xmm9
         mulpd %xmm10, %xmm9
         addpd %xmm9, %xmm7
         movupd %xmm7, 16($0)
         jmp 3f
         2:
         movupd %xmm0, 0($0)
         movupd %xmm1, 16($0)
         addq $5, $0
         movupd %xmm2, 0($0)
         movupd %xmm3, 16($0)
         addq $5, $0
         movupd %xmm4, 0($0)
         movupd %xmm5, 16($0)
         addq $5, $0
         movupd %xmm6, 0($0)
         movupd %xmm7, 16($0)
         3:"
            : "=&r"(a0), "=&r"(a1), "=&r"(a2), "=&r"(a3), "=&r"(bptr), "=&r"(ldb), "=&r"(pcnt)
            : "r"(params), "r"(ab_ptr)
            : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "cc", "memory" : "volatile")
  end

  def self.gemm_1x2_f64_sse2(params : Pointer(UInt64), ab_ptr : Pointer(Float64)) : Nil
    a0 = 0_u64
    bptr = 0_u64
    ldb = 0_u64
    pcnt = 0_u64
    asm("movq 0($4), $0
         movq 16($4), $1
         movq 24($4), $2
         movq 48($4), $3
         xorpd %xmm0, %xmm0
         1:
         movupd 0($1), %xmm1
         movsd ($0), %xmm2
         unpcklpd %xmm2, %xmm2
         mulpd %xmm2, %xmm1
         addpd %xmm1, %xmm0
         addq $$8, $0
         addq $2, $1
         decq $3
         jnz 1b
         movsd 0($5), %xmm2
         unpcklpd %xmm2, %xmm2
         mulpd %xmm2, %xmm0
         movq 32($4), $0
         movq 56($4), $3
         testq $3, $3
         jz 2f
         movsd 8($5), %xmm2
         unpcklpd %xmm2, %xmm2
         movupd 0($0), %xmm1
         mulpd %xmm2, %xmm1
         addpd %xmm1, %xmm0
         2:
         movupd %xmm0, 0($0)"
            : "=&r"(a0), "=&r"(bptr), "=&r"(ldb), "=&r"(pcnt)
            : "r"(params), "r"(ab_ptr)
            : "xmm0", "xmm1", "xmm2", "cc", "memory" : "volatile")
  end
end
