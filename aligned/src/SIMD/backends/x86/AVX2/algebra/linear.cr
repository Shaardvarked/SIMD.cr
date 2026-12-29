# x86-64 linear algebra kernels in AVX2/.
# Split from src/SIMD/backends/x86/algebra/linear.cr by tools/x86-backend-layout.cr.
# See "Backend Directory Layout" in docs/ARCHITECTURE.md.
module SIMD::X86::Algebra::Linear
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
    SIMD::X86.finish_win64_avx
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
    SIMD::X86.finish_win64_avx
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
    SIMD::X86.finish_win64_avx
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
    SIMD::X86.finish_win64_avx
    vec_limit.to_i32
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
    SIMD::X86.finish_win64_avx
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
    SIMD::X86.finish_win64_avx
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
    SIMD::X86.finish_win64_avx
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
    SIMD::X86.finish_win64_avx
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
    SIMD::X86.finish_win64_avx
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
    SIMD::X86.finish_win64_avx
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
    SIMD::X86.finish_win64_avx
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
    SIMD::X86.finish_win64_avx
    out_val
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
    SIMD::X86.finish_win64_avx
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
    SIMD::X86.finish_win64_avx
  end

  # One row by 64 columns in 8 accumulators, so 8 FMA chains run at
  # once; each column still adds its products in k order.
  @[TargetFeature("+avx2,+fma")]
  def self.gemm_1x64_f32_avx2_fma(params : Pointer(UInt64), ab_ptr : Pointer(Float32)) : Nil
    a0 = 0_u64
    bptr = 0_u64
    ldb = 0_u64
    pcnt = 0_u64
    asm("movq 0($4), $0
         movq 16($4), $1
         movq 24($4), $2
         movq 48($4), $3
         vxorps %ymm0, %ymm0, %ymm0
         vxorps %ymm1, %ymm1, %ymm1
         vxorps %ymm2, %ymm2, %ymm2
         vxorps %ymm3, %ymm3, %ymm3
         vxorps %ymm4, %ymm4, %ymm4
         vxorps %ymm5, %ymm5, %ymm5
         vxorps %ymm6, %ymm6, %ymm6
         vxorps %ymm7, %ymm7, %ymm7
         1:
         vbroadcastss ($0), %ymm15
         vfmadd231ps 0($1), %ymm15, %ymm0
         vfmadd231ps 32($1), %ymm15, %ymm1
         vfmadd231ps 64($1), %ymm15, %ymm2
         vfmadd231ps 96($1), %ymm15, %ymm3
         vfmadd231ps 128($1), %ymm15, %ymm4
         vfmadd231ps 160($1), %ymm15, %ymm5
         vfmadd231ps 192($1), %ymm15, %ymm6
         vfmadd231ps 224($1), %ymm15, %ymm7
         addq $$4, $0
         addq $2, $1
         decq $3
         jnz 1b
         vbroadcastss 0($5), %ymm15
         vmulps %ymm15, %ymm0, %ymm0
         vmulps %ymm15, %ymm1, %ymm1
         vmulps %ymm15, %ymm2, %ymm2
         vmulps %ymm15, %ymm3, %ymm3
         vmulps %ymm15, %ymm4, %ymm4
         vmulps %ymm15, %ymm5, %ymm5
         vmulps %ymm15, %ymm6, %ymm6
         vmulps %ymm15, %ymm7, %ymm7
         movq 32($4), $0
         movq 56($4), $3
         testq $3, $3
         jz 2f
         vbroadcastss 4($5), %ymm15
         vfmadd231ps 0($0), %ymm15, %ymm0
         vfmadd231ps 32($0), %ymm15, %ymm1
         vfmadd231ps 64($0), %ymm15, %ymm2
         vfmadd231ps 96($0), %ymm15, %ymm3
         vfmadd231ps 128($0), %ymm15, %ymm4
         vfmadd231ps 160($0), %ymm15, %ymm5
         vfmadd231ps 192($0), %ymm15, %ymm6
         vfmadd231ps 224($0), %ymm15, %ymm7
         2:
         vmovups %ymm0, 0($0)
         vmovups %ymm1, 32($0)
         vmovups %ymm2, 64($0)
         vmovups %ymm3, 96($0)
         vmovups %ymm4, 128($0)
         vmovups %ymm5, 160($0)
         vmovups %ymm6, 192($0)
         vmovups %ymm7, 224($0)
         vzeroupper"
            : "=&r"(a0), "=&r"(bptr), "=&r"(ldb), "=&r"(pcnt)
            : "r"(params), "r"(ab_ptr)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
  end

  # One row by 32 columns in 4 accumulators, so 4 FMA chains run at
  # once; each column still adds its products in k order.
  @[TargetFeature("+avx2,+fma")]
  def self.gemm_1x32_f32_avx2_fma(params : Pointer(UInt64), ab_ptr : Pointer(Float32)) : Nil
    a0 = 0_u64
    bptr = 0_u64
    ldb = 0_u64
    pcnt = 0_u64
    asm("movq 0($4), $0
         movq 16($4), $1
         movq 24($4), $2
         movq 48($4), $3
         vxorps %ymm0, %ymm0, %ymm0
         vxorps %ymm1, %ymm1, %ymm1
         vxorps %ymm2, %ymm2, %ymm2
         vxorps %ymm3, %ymm3, %ymm3
         1:
         vbroadcastss ($0), %ymm15
         vfmadd231ps 0($1), %ymm15, %ymm0
         vfmadd231ps 32($1), %ymm15, %ymm1
         vfmadd231ps 64($1), %ymm15, %ymm2
         vfmadd231ps 96($1), %ymm15, %ymm3
         addq $$4, $0
         addq $2, $1
         decq $3
         jnz 1b
         vbroadcastss 0($5), %ymm15
         vmulps %ymm15, %ymm0, %ymm0
         vmulps %ymm15, %ymm1, %ymm1
         vmulps %ymm15, %ymm2, %ymm2
         vmulps %ymm15, %ymm3, %ymm3
         movq 32($4), $0
         movq 56($4), $3
         testq $3, $3
         jz 2f
         vbroadcastss 4($5), %ymm15
         vfmadd231ps 0($0), %ymm15, %ymm0
         vfmadd231ps 32($0), %ymm15, %ymm1
         vfmadd231ps 64($0), %ymm15, %ymm2
         vfmadd231ps 96($0), %ymm15, %ymm3
         2:
         vmovups %ymm0, 0($0)
         vmovups %ymm1, 32($0)
         vmovups %ymm2, 64($0)
         vmovups %ymm3, 96($0)
         vzeroupper"
            : "=&r"(a0), "=&r"(bptr), "=&r"(ldb), "=&r"(pcnt)
            : "r"(params), "r"(ab_ptr)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
  end

  # One row by 16 columns in 2 accumulators, so 2 FMA chains run at
  # once; each column still adds its products in k order.
  @[TargetFeature("+avx2,+fma")]
  def self.gemm_1x16_f32_avx2_fma(params : Pointer(UInt64), ab_ptr : Pointer(Float32)) : Nil
    a0 = 0_u64
    bptr = 0_u64
    ldb = 0_u64
    pcnt = 0_u64
    asm("movq 0($4), $0
         movq 16($4), $1
         movq 24($4), $2
         movq 48($4), $3
         vxorps %ymm0, %ymm0, %ymm0
         vxorps %ymm1, %ymm1, %ymm1
         1:
         vbroadcastss ($0), %ymm15
         vfmadd231ps 0($1), %ymm15, %ymm0
         vfmadd231ps 32($1), %ymm15, %ymm1
         addq $$4, $0
         addq $2, $1
         decq $3
         jnz 1b
         vbroadcastss 0($5), %ymm15
         vmulps %ymm15, %ymm0, %ymm0
         vmulps %ymm15, %ymm1, %ymm1
         movq 32($4), $0
         movq 56($4), $3
         testq $3, $3
         jz 2f
         vbroadcastss 4($5), %ymm15
         vfmadd231ps 0($0), %ymm15, %ymm0
         vfmadd231ps 32($0), %ymm15, %ymm1
         2:
         vmovups %ymm0, 0($0)
         vmovups %ymm1, 32($0)
         vzeroupper"
            : "=&r"(a0), "=&r"(bptr), "=&r"(ldb), "=&r"(pcnt)
            : "r"(params), "r"(ab_ptr)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
  end

  # One row by up to 8 columns under the lane mask at `params[8]`.
  @[TargetFeature("+avx2,+fma")]
  def self.gemm_1x8_f32_avx2_fma_mask(params : Pointer(UInt64), ab_ptr : Pointer(Float32)) : Nil
    a0 = 0_u64
    bptr = 0_u64
    ldb = 0_u64
    pcnt = 0_u64
    asm("movq 0($4), $0
         movq 16($4), $1
         movq 64($4), $3
         vmovdqu ($3), %ymm15
         movq 24($4), $2
         movq 48($4), $3
         vxorps %ymm0, %ymm0, %ymm0
         1:
         vmaskmovps 0($1), %ymm15, %ymm1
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
         vmaskmovps 0($0), %ymm15, %ymm1
         vfmadd231ps %ymm2, %ymm1, %ymm0
         2:
         vmaskmovps %ymm0, %ymm15, 0($0)
         vzeroupper"
            : "=&r"(a0), "=&r"(bptr), "=&r"(ldb), "=&r"(pcnt)
            : "r"(params), "r"(ab_ptr)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
  end

  # Four rows by up to 8 columns under a lane mask: `params[8]` points at
  # 8 lanes whose sign bits pick the block's columns. `vmaskmovps` neither
  # loads nor stores the other lanes, so it reads nothing past the matrix.
  @[TargetFeature("+avx2,+fma")]
  def self.gemm_4x8_f32_avx2_fma_mask(params : Pointer(UInt64), ab_ptr : Pointer(Float32)) : Nil
    a0 = 0_u64
    a1 = 0_u64
    a2 = 0_u64
    a3 = 0_u64
    bptr = 0_u64
    ld = 0_u64
    pcnt = 0_u64
    asm("movq 0($7), $0
         movq 8($7), $5
         leaq ($0, $5, 1), $1
         leaq ($1, $5, 1), $2
         leaq ($2, $5, 1), $3
         movq 16($7), $4
         movq 64($7), $6
         vmovdqu ($6), %ymm15
         movq 24($7), $5
         movq 48($7), $6
         vxorps %ymm0, %ymm0, %ymm0
         vxorps %ymm1, %ymm1, %ymm1
         vxorps %ymm2, %ymm2, %ymm2
         vxorps %ymm3, %ymm3, %ymm3
         1:
         vmaskmovps 0($4), %ymm15, %ymm8
         vbroadcastss ($0), %ymm10
         vfmadd231ps %ymm8, %ymm10, %ymm0
         vbroadcastss ($1), %ymm11
         vfmadd231ps %ymm8, %ymm11, %ymm1
         vbroadcastss ($2), %ymm12
         vfmadd231ps %ymm8, %ymm12, %ymm2
         vbroadcastss ($3), %ymm13
         vfmadd231ps %ymm8, %ymm13, %ymm3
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
         movq 32($7), $0
         movq 40($7), $5
         movq 56($7), $6
         testq $6, $6
         jz 2f
         vbroadcastss 4($8), %ymm11
         vmaskmovps 0($0), %ymm15, %ymm8
         vfmadd231ps %ymm11, %ymm8, %ymm0
         vmaskmovps %ymm0, %ymm15, 0($0)
         addq $5, $0
         vmaskmovps 0($0), %ymm15, %ymm8
         vfmadd231ps %ymm11, %ymm8, %ymm1
         vmaskmovps %ymm1, %ymm15, 0($0)
         addq $5, $0
         vmaskmovps 0($0), %ymm15, %ymm8
         vfmadd231ps %ymm11, %ymm8, %ymm2
         vmaskmovps %ymm2, %ymm15, 0($0)
         addq $5, $0
         vmaskmovps 0($0), %ymm15, %ymm8
         vfmadd231ps %ymm11, %ymm8, %ymm3
         vmaskmovps %ymm3, %ymm15, 0($0)
         jmp 3f
         2:
         vmaskmovps %ymm0, %ymm15, 0($0)
         addq $5, $0
         vmaskmovps %ymm1, %ymm15, 0($0)
         addq $5, $0
         vmaskmovps %ymm2, %ymm15, 0($0)
         addq $5, $0
         vmaskmovps %ymm3, %ymm15, 0($0)
         3:
         vzeroupper"
            : "=&r"(a0), "=&r"(a1), "=&r"(a2), "=&r"(a3), "=&r"(bptr), "=&r"(ld), "=&r"(pcnt)
            : "r"(params), "r"(ab_ptr)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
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
    SIMD::X86.finish_win64_avx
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
    SIMD::X86.finish_win64_avx
  end

  # One row by 32 columns in 8 accumulators, so 8 FMA chains run at
  # once; each column still adds its products in k order.
  @[TargetFeature("+avx2,+fma")]
  def self.gemm_1x32_f64_avx2_fma(params : Pointer(UInt64), ab_ptr : Pointer(Float64)) : Nil
    a0 = 0_u64
    bptr = 0_u64
    ldb = 0_u64
    pcnt = 0_u64
    asm("movq 0($4), $0
         movq 16($4), $1
         movq 24($4), $2
         movq 48($4), $3
         vxorpd %ymm0, %ymm0, %ymm0
         vxorpd %ymm1, %ymm1, %ymm1
         vxorpd %ymm2, %ymm2, %ymm2
         vxorpd %ymm3, %ymm3, %ymm3
         vxorpd %ymm4, %ymm4, %ymm4
         vxorpd %ymm5, %ymm5, %ymm5
         vxorpd %ymm6, %ymm6, %ymm6
         vxorpd %ymm7, %ymm7, %ymm7
         1:
         vbroadcastsd ($0), %ymm15
         vfmadd231pd 0($1), %ymm15, %ymm0
         vfmadd231pd 32($1), %ymm15, %ymm1
         vfmadd231pd 64($1), %ymm15, %ymm2
         vfmadd231pd 96($1), %ymm15, %ymm3
         vfmadd231pd 128($1), %ymm15, %ymm4
         vfmadd231pd 160($1), %ymm15, %ymm5
         vfmadd231pd 192($1), %ymm15, %ymm6
         vfmadd231pd 224($1), %ymm15, %ymm7
         addq $$8, $0
         addq $2, $1
         decq $3
         jnz 1b
         vbroadcastsd 0($5), %ymm15
         vmulpd %ymm15, %ymm0, %ymm0
         vmulpd %ymm15, %ymm1, %ymm1
         vmulpd %ymm15, %ymm2, %ymm2
         vmulpd %ymm15, %ymm3, %ymm3
         vmulpd %ymm15, %ymm4, %ymm4
         vmulpd %ymm15, %ymm5, %ymm5
         vmulpd %ymm15, %ymm6, %ymm6
         vmulpd %ymm15, %ymm7, %ymm7
         movq 32($4), $0
         movq 56($4), $3
         testq $3, $3
         jz 2f
         vbroadcastsd 8($5), %ymm15
         vfmadd231pd 0($0), %ymm15, %ymm0
         vfmadd231pd 32($0), %ymm15, %ymm1
         vfmadd231pd 64($0), %ymm15, %ymm2
         vfmadd231pd 96($0), %ymm15, %ymm3
         vfmadd231pd 128($0), %ymm15, %ymm4
         vfmadd231pd 160($0), %ymm15, %ymm5
         vfmadd231pd 192($0), %ymm15, %ymm6
         vfmadd231pd 224($0), %ymm15, %ymm7
         2:
         vmovupd %ymm0, 0($0)
         vmovupd %ymm1, 32($0)
         vmovupd %ymm2, 64($0)
         vmovupd %ymm3, 96($0)
         vmovupd %ymm4, 128($0)
         vmovupd %ymm5, 160($0)
         vmovupd %ymm6, 192($0)
         vmovupd %ymm7, 224($0)
         vzeroupper"
            : "=&r"(a0), "=&r"(bptr), "=&r"(ldb), "=&r"(pcnt)
            : "r"(params), "r"(ab_ptr)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
  end

  # One row by 16 columns in 4 accumulators, so 4 FMA chains run at
  # once; each column still adds its products in k order.
  @[TargetFeature("+avx2,+fma")]
  def self.gemm_1x16_f64_avx2_fma(params : Pointer(UInt64), ab_ptr : Pointer(Float64)) : Nil
    a0 = 0_u64
    bptr = 0_u64
    ldb = 0_u64
    pcnt = 0_u64
    asm("movq 0($4), $0
         movq 16($4), $1
         movq 24($4), $2
         movq 48($4), $3
         vxorpd %ymm0, %ymm0, %ymm0
         vxorpd %ymm1, %ymm1, %ymm1
         vxorpd %ymm2, %ymm2, %ymm2
         vxorpd %ymm3, %ymm3, %ymm3
         1:
         vbroadcastsd ($0), %ymm15
         vfmadd231pd 0($1), %ymm15, %ymm0
         vfmadd231pd 32($1), %ymm15, %ymm1
         vfmadd231pd 64($1), %ymm15, %ymm2
         vfmadd231pd 96($1), %ymm15, %ymm3
         addq $$8, $0
         addq $2, $1
         decq $3
         jnz 1b
         vbroadcastsd 0($5), %ymm15
         vmulpd %ymm15, %ymm0, %ymm0
         vmulpd %ymm15, %ymm1, %ymm1
         vmulpd %ymm15, %ymm2, %ymm2
         vmulpd %ymm15, %ymm3, %ymm3
         movq 32($4), $0
         movq 56($4), $3
         testq $3, $3
         jz 2f
         vbroadcastsd 8($5), %ymm15
         vfmadd231pd 0($0), %ymm15, %ymm0
         vfmadd231pd 32($0), %ymm15, %ymm1
         vfmadd231pd 64($0), %ymm15, %ymm2
         vfmadd231pd 96($0), %ymm15, %ymm3
         2:
         vmovupd %ymm0, 0($0)
         vmovupd %ymm1, 32($0)
         vmovupd %ymm2, 64($0)
         vmovupd %ymm3, 96($0)
         vzeroupper"
            : "=&r"(a0), "=&r"(bptr), "=&r"(ldb), "=&r"(pcnt)
            : "r"(params), "r"(ab_ptr)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
  end

  # One row by 8 columns in 2 accumulators, so 2 FMA chains run at
  # once; each column still adds its products in k order.
  @[TargetFeature("+avx2,+fma")]
  def self.gemm_1x8_f64_avx2_fma(params : Pointer(UInt64), ab_ptr : Pointer(Float64)) : Nil
    a0 = 0_u64
    bptr = 0_u64
    ldb = 0_u64
    pcnt = 0_u64
    asm("movq 0($4), $0
         movq 16($4), $1
         movq 24($4), $2
         movq 48($4), $3
         vxorpd %ymm0, %ymm0, %ymm0
         vxorpd %ymm1, %ymm1, %ymm1
         1:
         vbroadcastsd ($0), %ymm15
         vfmadd231pd 0($1), %ymm15, %ymm0
         vfmadd231pd 32($1), %ymm15, %ymm1
         addq $$8, $0
         addq $2, $1
         decq $3
         jnz 1b
         vbroadcastsd 0($5), %ymm15
         vmulpd %ymm15, %ymm0, %ymm0
         vmulpd %ymm15, %ymm1, %ymm1
         movq 32($4), $0
         movq 56($4), $3
         testq $3, $3
         jz 2f
         vbroadcastsd 8($5), %ymm15
         vfmadd231pd 0($0), %ymm15, %ymm0
         vfmadd231pd 32($0), %ymm15, %ymm1
         2:
         vmovupd %ymm0, 0($0)
         vmovupd %ymm1, 32($0)
         vzeroupper"
            : "=&r"(a0), "=&r"(bptr), "=&r"(ldb), "=&r"(pcnt)
            : "r"(params), "r"(ab_ptr)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
  end

  # One row by up to 4 columns under the lane mask at `params[8]`.
  @[TargetFeature("+avx2,+fma")]
  def self.gemm_1x4_f64_avx2_fma_mask(params : Pointer(UInt64), ab_ptr : Pointer(Float64)) : Nil
    a0 = 0_u64
    bptr = 0_u64
    ldb = 0_u64
    pcnt = 0_u64
    asm("movq 0($4), $0
         movq 16($4), $1
         movq 64($4), $3
         vmovdqu ($3), %ymm15
         movq 24($4), $2
         movq 48($4), $3
         vxorpd %ymm0, %ymm0, %ymm0
         1:
         vmaskmovpd 0($1), %ymm15, %ymm1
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
         vmaskmovpd 0($0), %ymm15, %ymm1
         vfmadd231pd %ymm2, %ymm1, %ymm0
         2:
         vmaskmovpd %ymm0, %ymm15, 0($0)
         vzeroupper"
            : "=&r"(a0), "=&r"(bptr), "=&r"(ldb), "=&r"(pcnt)
            : "r"(params), "r"(ab_ptr)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
  end

  # Four rows by up to 4 columns under a lane mask: `params[8]` points at
  # 4 lanes whose sign bits pick the block's columns. `vmaskmovpd` neither
  # loads nor stores the other lanes, so it reads nothing past the matrix.
  @[TargetFeature("+avx2,+fma")]
  def self.gemm_4x4_f64_avx2_fma_mask(params : Pointer(UInt64), ab_ptr : Pointer(Float64)) : Nil
    a0 = 0_u64
    a1 = 0_u64
    a2 = 0_u64
    a3 = 0_u64
    bptr = 0_u64
    ld = 0_u64
    pcnt = 0_u64
    asm("movq 0($7), $0
         movq 8($7), $5
         leaq ($0, $5, 1), $1
         leaq ($1, $5, 1), $2
         leaq ($2, $5, 1), $3
         movq 16($7), $4
         movq 64($7), $6
         vmovdqu ($6), %ymm15
         movq 24($7), $5
         movq 48($7), $6
         vxorpd %ymm0, %ymm0, %ymm0
         vxorpd %ymm1, %ymm1, %ymm1
         vxorpd %ymm2, %ymm2, %ymm2
         vxorpd %ymm3, %ymm3, %ymm3
         1:
         vmaskmovpd 0($4), %ymm15, %ymm8
         vbroadcastsd ($0), %ymm10
         vfmadd231pd %ymm8, %ymm10, %ymm0
         vbroadcastsd ($1), %ymm11
         vfmadd231pd %ymm8, %ymm11, %ymm1
         vbroadcastsd ($2), %ymm12
         vfmadd231pd %ymm8, %ymm12, %ymm2
         vbroadcastsd ($3), %ymm13
         vfmadd231pd %ymm8, %ymm13, %ymm3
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
         movq 32($7), $0
         movq 40($7), $5
         movq 56($7), $6
         testq $6, $6
         jz 2f
         vbroadcastsd 8($8), %ymm11
         vmaskmovpd 0($0), %ymm15, %ymm8
         vfmadd231pd %ymm11, %ymm8, %ymm0
         vmaskmovpd %ymm0, %ymm15, 0($0)
         addq $5, $0
         vmaskmovpd 0($0), %ymm15, %ymm8
         vfmadd231pd %ymm11, %ymm8, %ymm1
         vmaskmovpd %ymm1, %ymm15, 0($0)
         addq $5, $0
         vmaskmovpd 0($0), %ymm15, %ymm8
         vfmadd231pd %ymm11, %ymm8, %ymm2
         vmaskmovpd %ymm2, %ymm15, 0($0)
         addq $5, $0
         vmaskmovpd 0($0), %ymm15, %ymm8
         vfmadd231pd %ymm11, %ymm8, %ymm3
         vmaskmovpd %ymm3, %ymm15, 0($0)
         jmp 3f
         2:
         vmaskmovpd %ymm0, %ymm15, 0($0)
         addq $5, $0
         vmaskmovpd %ymm1, %ymm15, 0($0)
         addq $5, $0
         vmaskmovpd %ymm2, %ymm15, 0($0)
         addq $5, $0
         vmaskmovpd %ymm3, %ymm15, 0($0)
         3:
         vzeroupper"
            : "=&r"(a0), "=&r"(a1), "=&r"(a2), "=&r"(a3), "=&r"(bptr), "=&r"(ld), "=&r"(pcnt)
            : "r"(params), "r"(ab_ptr)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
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
    SIMD::X86.finish_win64_avx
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
    SIMD::X86.finish_win64_avx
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
    SIMD::X86.finish_win64_avx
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
    SIMD::X86.finish_win64_avx
  end
end
