# x86-64 linear algebra kernels in AVX-512/.
# Split from src/SIMD/backends/x86/algebra/linear.cr by tools/x86-backend-layout.cr.
# See "Backend Directory Layout" in docs/ARCHITECTURE.md.
module SIMD::X86::Algebra::Linear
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
    SIMD::X86.finish_win64_avx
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
    SIMD::X86.finish_win64_avx
    vec_limit.to_i32
  end

  # =========================================================================
  # GEMV: 4-row-at-a-time micro-kernels (reuses loaded x across 4 rows of A)
  # =========================================================================

  @[TargetFeature("+avx512f,+avx512dq,+fma")]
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
    SIMD::X86.finish_win64_avx
  end

  @[TargetFeature("+avx512f,+avx512dq,+fma")]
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
    SIMD::X86.finish_win64_avx
  end

  # =========================================================================
  # GEMV: 1-row dot micro-kernels (for m % 4 tail rows)
  # =========================================================================

  @[TargetFeature("+avx512f,+avx512dq,+fma")]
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
    SIMD::X86.finish_win64_avx
    out_val
  end

  @[TargetFeature("+avx512f,+avx512dq,+fma")]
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
    SIMD::X86.finish_win64_avx
    out_val
  end

  # =========================================================================
  # GEMM: register-tiled 4xNR and 1xW micro-kernels
  #
  # Parameter block `params : Pointer(UInt64)` (9 x UInt64 on caller's stack):
  #   [0] = a0 address
  #   [1] = lda_bytes
  #   [2] = b0 address
  #   [3] = ldb_bytes
  #   [4] = c0 address
  #   [5] = ldc_bytes
  #   [6] = kc_len (> 0)
  #   [7] = load_c (0 => overwrite C without reading; 1 => accumulate beta * C)
  #   [8] = column mask, for the `_mask` kernels (bit j set: column j is used)
  # `ab_ptr` points to 2 scalars: [alpha, eff_beta].
  # =========================================================================

  @[TargetFeature("+avx512f,+avx512dq,+fma")]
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
    SIMD::X86.finish_win64_avx
  end

  @[TargetFeature("+avx512f,+avx512dq,+fma")]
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
    SIMD::X86.finish_win64_avx
  end

  # One row by 128 columns in 8 accumulators, so 8 FMA chains run at
  # once; each column still adds its products in k order.
  @[TargetFeature("+avx512f,+avx512dq,+fma")]
  def self.gemm_1x128_f32_avx512_fma(params : Pointer(UInt64), ab_ptr : Pointer(Float32)) : Nil
    a0 = 0_u64
    bptr = 0_u64
    ldb = 0_u64
    pcnt = 0_u64
    asm("movq 0($4), $0
         movq 16($4), $1
         movq 24($4), $2
         movq 48($4), $3
         vxorps %zmm0, %zmm0, %zmm0
         vxorps %zmm1, %zmm1, %zmm1
         vxorps %zmm2, %zmm2, %zmm2
         vxorps %zmm3, %zmm3, %zmm3
         vxorps %zmm4, %zmm4, %zmm4
         vxorps %zmm5, %zmm5, %zmm5
         vxorps %zmm6, %zmm6, %zmm6
         vxorps %zmm7, %zmm7, %zmm7
         1:
         vbroadcastss ($0), %zmm15
         vfmadd231ps 0($1), %zmm15, %zmm0
         vfmadd231ps 64($1), %zmm15, %zmm1
         vfmadd231ps 128($1), %zmm15, %zmm2
         vfmadd231ps 192($1), %zmm15, %zmm3
         vfmadd231ps 256($1), %zmm15, %zmm4
         vfmadd231ps 320($1), %zmm15, %zmm5
         vfmadd231ps 384($1), %zmm15, %zmm6
         vfmadd231ps 448($1), %zmm15, %zmm7
         addq $$4, $0
         addq $2, $1
         decq $3
         jnz 1b
         vbroadcastss 0($5), %zmm15
         vmulps %zmm15, %zmm0, %zmm0
         vmulps %zmm15, %zmm1, %zmm1
         vmulps %zmm15, %zmm2, %zmm2
         vmulps %zmm15, %zmm3, %zmm3
         vmulps %zmm15, %zmm4, %zmm4
         vmulps %zmm15, %zmm5, %zmm5
         vmulps %zmm15, %zmm6, %zmm6
         vmulps %zmm15, %zmm7, %zmm7
         movq 32($4), $0
         movq 56($4), $3
         testq $3, $3
         jz 2f
         vbroadcastss 4($5), %zmm15
         vfmadd231ps 0($0), %zmm15, %zmm0
         vfmadd231ps 64($0), %zmm15, %zmm1
         vfmadd231ps 128($0), %zmm15, %zmm2
         vfmadd231ps 192($0), %zmm15, %zmm3
         vfmadd231ps 256($0), %zmm15, %zmm4
         vfmadd231ps 320($0), %zmm15, %zmm5
         vfmadd231ps 384($0), %zmm15, %zmm6
         vfmadd231ps 448($0), %zmm15, %zmm7
         2:
         vmovups %zmm0, 0($0)
         vmovups %zmm1, 64($0)
         vmovups %zmm2, 128($0)
         vmovups %zmm3, 192($0)
         vmovups %zmm4, 256($0)
         vmovups %zmm5, 320($0)
         vmovups %zmm6, 384($0)
         vmovups %zmm7, 448($0)
         vzeroupper"
            : "=&r"(a0), "=&r"(bptr), "=&r"(ldb), "=&r"(pcnt)
            : "r"(params), "r"(ab_ptr)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
  end

  # One row by 64 columns in 4 accumulators, so 4 FMA chains run at
  # once; each column still adds its products in k order.
  @[TargetFeature("+avx512f,+avx512dq,+fma")]
  def self.gemm_1x64_f32_avx512_fma(params : Pointer(UInt64), ab_ptr : Pointer(Float32)) : Nil
    a0 = 0_u64
    bptr = 0_u64
    ldb = 0_u64
    pcnt = 0_u64
    asm("movq 0($4), $0
         movq 16($4), $1
         movq 24($4), $2
         movq 48($4), $3
         vxorps %zmm0, %zmm0, %zmm0
         vxorps %zmm1, %zmm1, %zmm1
         vxorps %zmm2, %zmm2, %zmm2
         vxorps %zmm3, %zmm3, %zmm3
         1:
         vbroadcastss ($0), %zmm15
         vfmadd231ps 0($1), %zmm15, %zmm0
         vfmadd231ps 64($1), %zmm15, %zmm1
         vfmadd231ps 128($1), %zmm15, %zmm2
         vfmadd231ps 192($1), %zmm15, %zmm3
         addq $$4, $0
         addq $2, $1
         decq $3
         jnz 1b
         vbroadcastss 0($5), %zmm15
         vmulps %zmm15, %zmm0, %zmm0
         vmulps %zmm15, %zmm1, %zmm1
         vmulps %zmm15, %zmm2, %zmm2
         vmulps %zmm15, %zmm3, %zmm3
         movq 32($4), $0
         movq 56($4), $3
         testq $3, $3
         jz 2f
         vbroadcastss 4($5), %zmm15
         vfmadd231ps 0($0), %zmm15, %zmm0
         vfmadd231ps 64($0), %zmm15, %zmm1
         vfmadd231ps 128($0), %zmm15, %zmm2
         vfmadd231ps 192($0), %zmm15, %zmm3
         2:
         vmovups %zmm0, 0($0)
         vmovups %zmm1, 64($0)
         vmovups %zmm2, 128($0)
         vmovups %zmm3, 192($0)
         vzeroupper"
            : "=&r"(a0), "=&r"(bptr), "=&r"(ldb), "=&r"(pcnt)
            : "r"(params), "r"(ab_ptr)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
  end

  # One row by 32 columns in 2 accumulators, so 2 FMA chains run at
  # once; each column still adds its products in k order.
  @[TargetFeature("+avx512f,+avx512dq,+fma")]
  def self.gemm_1x32_f32_avx512_fma(params : Pointer(UInt64), ab_ptr : Pointer(Float32)) : Nil
    a0 = 0_u64
    bptr = 0_u64
    ldb = 0_u64
    pcnt = 0_u64
    asm("movq 0($4), $0
         movq 16($4), $1
         movq 24($4), $2
         movq 48($4), $3
         vxorps %zmm0, %zmm0, %zmm0
         vxorps %zmm1, %zmm1, %zmm1
         1:
         vbroadcastss ($0), %zmm15
         vfmadd231ps 0($1), %zmm15, %zmm0
         vfmadd231ps 64($1), %zmm15, %zmm1
         addq $$4, $0
         addq $2, $1
         decq $3
         jnz 1b
         vbroadcastss 0($5), %zmm15
         vmulps %zmm15, %zmm0, %zmm0
         vmulps %zmm15, %zmm1, %zmm1
         movq 32($4), $0
         movq 56($4), $3
         testq $3, $3
         jz 2f
         vbroadcastss 4($5), %zmm15
         vfmadd231ps 0($0), %zmm15, %zmm0
         vfmadd231ps 64($0), %zmm15, %zmm1
         2:
         vmovups %zmm0, 0($0)
         vmovups %zmm1, 64($0)
         vzeroupper"
            : "=&r"(a0), "=&r"(bptr), "=&r"(ldb), "=&r"(pcnt)
            : "r"(params), "r"(ab_ptr)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
  end

  # One row by up to 16 columns, under the column mask in params[8].
  @[TargetFeature("+avx512f,+avx512dq,+fma")]
  def self.gemm_1x16_f32_avx512_fma_mask(params : Pointer(UInt64), ab_ptr : Pointer(Float32)) : Nil
    a0 = 0_u64
    bptr = 0_u64
    ldb = 0_u64
    pcnt = 0_u64
    asm("movq 0($4), $0
         movq 16($4), $1
         movq 24($4), $2
         movq 48($4), $3
         kmovw 64($4), %k1
         vxorps %zmm0, %zmm0, %zmm0
         1:
         vmovups 0($1), %zmm1{%k1}{z}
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
         vmovups 0($0), %zmm1{%k1}{z}
         vfmadd231ps %zmm2, %zmm1, %zmm0
         2:
         vmovups %zmm0, 0($0){%k1}
         vzeroupper"
            : "=&r"(a0), "=&r"(bptr), "=&r"(ldb), "=&r"(pcnt)
            : "r"(params), "r"(ab_ptr)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "k1", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
  end

  # Four rows by up to 16 columns, under the column mask in params[8]: the
  # columns the 4 x 32 tiles leave, 16 at a time and the last block
  # masked. Masked-off lanes are neither loaded nor stored, so it reads and
  # writes only the block's own columns.
  @[TargetFeature("+avx512f,+avx512dq,+fma")]
  def self.gemm_4x16_f32_avx512_fma_mask(params : Pointer(UInt64), ab_ptr : Pointer(Float32)) : Nil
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
         movq 24($7), $5
         movq 48($7), $6
         kmovw 64($7), %k1
         vxorps %zmm0, %zmm0, %zmm0
         vxorps %zmm1, %zmm1, %zmm1
         vxorps %zmm2, %zmm2, %zmm2
         vxorps %zmm3, %zmm3, %zmm3
         1:
         vmovups 0($4), %zmm8{%k1}{z}
         vbroadcastss ($0), %zmm10
         vfmadd231ps %zmm8, %zmm10, %zmm0
         vbroadcastss ($1), %zmm11
         vfmadd231ps %zmm8, %zmm11, %zmm1
         vbroadcastss ($2), %zmm12
         vfmadd231ps %zmm8, %zmm12, %zmm2
         vbroadcastss ($3), %zmm13
         vfmadd231ps %zmm8, %zmm13, %zmm3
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
         movq 32($7), $0
         movq 40($7), $5
         movq 56($7), $6
         testq $6, $6
         jz 2f
         vbroadcastss 4($8), %zmm11
         vmovups 0($0), %zmm8{%k1}{z}
         vfmadd231ps %zmm11, %zmm8, %zmm0
         vmovups %zmm0, 0($0){%k1}
         addq $5, $0
         vmovups 0($0), %zmm8{%k1}{z}
         vfmadd231ps %zmm11, %zmm8, %zmm1
         vmovups %zmm1, 0($0){%k1}
         addq $5, $0
         vmovups 0($0), %zmm8{%k1}{z}
         vfmadd231ps %zmm11, %zmm8, %zmm2
         vmovups %zmm2, 0($0){%k1}
         addq $5, $0
         vmovups 0($0), %zmm8{%k1}{z}
         vfmadd231ps %zmm11, %zmm8, %zmm3
         vmovups %zmm3, 0($0){%k1}
         jmp 3f
         2:
         vmovups %zmm0, 0($0){%k1}
         addq $5, $0
         vmovups %zmm1, 0($0){%k1}
         addq $5, $0
         vmovups %zmm2, 0($0){%k1}
         addq $5, $0
         vmovups %zmm3, 0($0){%k1}
         3:
         vzeroupper"
            : "=&r"(a0), "=&r"(a1), "=&r"(a2), "=&r"(a3), "=&r"(bptr), "=&r"(ld), "=&r"(pcnt)
            : "r"(params), "r"(ab_ptr)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "k1", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
  end

  @[TargetFeature("+avx512f,+avx512dq,+fma")]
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
    SIMD::X86.finish_win64_avx
  end

  @[TargetFeature("+avx512f,+avx512dq,+fma")]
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
    SIMD::X86.finish_win64_avx
  end

  # One row by 64 columns in 8 accumulators, so 8 FMA chains run at
  # once; each column still adds its products in k order.
  @[TargetFeature("+avx512f,+avx512dq,+fma")]
  def self.gemm_1x64_f64_avx512_fma(params : Pointer(UInt64), ab_ptr : Pointer(Float64)) : Nil
    a0 = 0_u64
    bptr = 0_u64
    ldb = 0_u64
    pcnt = 0_u64
    asm("movq 0($4), $0
         movq 16($4), $1
         movq 24($4), $2
         movq 48($4), $3
         vxorpd %zmm0, %zmm0, %zmm0
         vxorpd %zmm1, %zmm1, %zmm1
         vxorpd %zmm2, %zmm2, %zmm2
         vxorpd %zmm3, %zmm3, %zmm3
         vxorpd %zmm4, %zmm4, %zmm4
         vxorpd %zmm5, %zmm5, %zmm5
         vxorpd %zmm6, %zmm6, %zmm6
         vxorpd %zmm7, %zmm7, %zmm7
         1:
         vbroadcastsd ($0), %zmm15
         vfmadd231pd 0($1), %zmm15, %zmm0
         vfmadd231pd 64($1), %zmm15, %zmm1
         vfmadd231pd 128($1), %zmm15, %zmm2
         vfmadd231pd 192($1), %zmm15, %zmm3
         vfmadd231pd 256($1), %zmm15, %zmm4
         vfmadd231pd 320($1), %zmm15, %zmm5
         vfmadd231pd 384($1), %zmm15, %zmm6
         vfmadd231pd 448($1), %zmm15, %zmm7
         addq $$8, $0
         addq $2, $1
         decq $3
         jnz 1b
         vbroadcastsd 0($5), %zmm15
         vmulpd %zmm15, %zmm0, %zmm0
         vmulpd %zmm15, %zmm1, %zmm1
         vmulpd %zmm15, %zmm2, %zmm2
         vmulpd %zmm15, %zmm3, %zmm3
         vmulpd %zmm15, %zmm4, %zmm4
         vmulpd %zmm15, %zmm5, %zmm5
         vmulpd %zmm15, %zmm6, %zmm6
         vmulpd %zmm15, %zmm7, %zmm7
         movq 32($4), $0
         movq 56($4), $3
         testq $3, $3
         jz 2f
         vbroadcastsd 8($5), %zmm15
         vfmadd231pd 0($0), %zmm15, %zmm0
         vfmadd231pd 64($0), %zmm15, %zmm1
         vfmadd231pd 128($0), %zmm15, %zmm2
         vfmadd231pd 192($0), %zmm15, %zmm3
         vfmadd231pd 256($0), %zmm15, %zmm4
         vfmadd231pd 320($0), %zmm15, %zmm5
         vfmadd231pd 384($0), %zmm15, %zmm6
         vfmadd231pd 448($0), %zmm15, %zmm7
         2:
         vmovupd %zmm0, 0($0)
         vmovupd %zmm1, 64($0)
         vmovupd %zmm2, 128($0)
         vmovupd %zmm3, 192($0)
         vmovupd %zmm4, 256($0)
         vmovupd %zmm5, 320($0)
         vmovupd %zmm6, 384($0)
         vmovupd %zmm7, 448($0)
         vzeroupper"
            : "=&r"(a0), "=&r"(bptr), "=&r"(ldb), "=&r"(pcnt)
            : "r"(params), "r"(ab_ptr)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
  end

  # One row by 32 columns in 4 accumulators, so 4 FMA chains run at
  # once; each column still adds its products in k order.
  @[TargetFeature("+avx512f,+avx512dq,+fma")]
  def self.gemm_1x32_f64_avx512_fma(params : Pointer(UInt64), ab_ptr : Pointer(Float64)) : Nil
    a0 = 0_u64
    bptr = 0_u64
    ldb = 0_u64
    pcnt = 0_u64
    asm("movq 0($4), $0
         movq 16($4), $1
         movq 24($4), $2
         movq 48($4), $3
         vxorpd %zmm0, %zmm0, %zmm0
         vxorpd %zmm1, %zmm1, %zmm1
         vxorpd %zmm2, %zmm2, %zmm2
         vxorpd %zmm3, %zmm3, %zmm3
         1:
         vbroadcastsd ($0), %zmm15
         vfmadd231pd 0($1), %zmm15, %zmm0
         vfmadd231pd 64($1), %zmm15, %zmm1
         vfmadd231pd 128($1), %zmm15, %zmm2
         vfmadd231pd 192($1), %zmm15, %zmm3
         addq $$8, $0
         addq $2, $1
         decq $3
         jnz 1b
         vbroadcastsd 0($5), %zmm15
         vmulpd %zmm15, %zmm0, %zmm0
         vmulpd %zmm15, %zmm1, %zmm1
         vmulpd %zmm15, %zmm2, %zmm2
         vmulpd %zmm15, %zmm3, %zmm3
         movq 32($4), $0
         movq 56($4), $3
         testq $3, $3
         jz 2f
         vbroadcastsd 8($5), %zmm15
         vfmadd231pd 0($0), %zmm15, %zmm0
         vfmadd231pd 64($0), %zmm15, %zmm1
         vfmadd231pd 128($0), %zmm15, %zmm2
         vfmadd231pd 192($0), %zmm15, %zmm3
         2:
         vmovupd %zmm0, 0($0)
         vmovupd %zmm1, 64($0)
         vmovupd %zmm2, 128($0)
         vmovupd %zmm3, 192($0)
         vzeroupper"
            : "=&r"(a0), "=&r"(bptr), "=&r"(ldb), "=&r"(pcnt)
            : "r"(params), "r"(ab_ptr)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
  end

  # One row by 16 columns in 2 accumulators, so 2 FMA chains run at
  # once; each column still adds its products in k order.
  @[TargetFeature("+avx512f,+avx512dq,+fma")]
  def self.gemm_1x16_f64_avx512_fma(params : Pointer(UInt64), ab_ptr : Pointer(Float64)) : Nil
    a0 = 0_u64
    bptr = 0_u64
    ldb = 0_u64
    pcnt = 0_u64
    asm("movq 0($4), $0
         movq 16($4), $1
         movq 24($4), $2
         movq 48($4), $3
         vxorpd %zmm0, %zmm0, %zmm0
         vxorpd %zmm1, %zmm1, %zmm1
         1:
         vbroadcastsd ($0), %zmm15
         vfmadd231pd 0($1), %zmm15, %zmm0
         vfmadd231pd 64($1), %zmm15, %zmm1
         addq $$8, $0
         addq $2, $1
         decq $3
         jnz 1b
         vbroadcastsd 0($5), %zmm15
         vmulpd %zmm15, %zmm0, %zmm0
         vmulpd %zmm15, %zmm1, %zmm1
         movq 32($4), $0
         movq 56($4), $3
         testq $3, $3
         jz 2f
         vbroadcastsd 8($5), %zmm15
         vfmadd231pd 0($0), %zmm15, %zmm0
         vfmadd231pd 64($0), %zmm15, %zmm1
         2:
         vmovupd %zmm0, 0($0)
         vmovupd %zmm1, 64($0)
         vzeroupper"
            : "=&r"(a0), "=&r"(bptr), "=&r"(ldb), "=&r"(pcnt)
            : "r"(params), "r"(ab_ptr)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
  end

  # One row by up to 8 columns, under the column mask in params[8].
  @[TargetFeature("+avx512f,+avx512dq,+fma")]
  def self.gemm_1x8_f64_avx512_fma_mask(params : Pointer(UInt64), ab_ptr : Pointer(Float64)) : Nil
    a0 = 0_u64
    bptr = 0_u64
    ldb = 0_u64
    pcnt = 0_u64
    asm("movq 0($4), $0
         movq 16($4), $1
         movq 24($4), $2
         movq 48($4), $3
         kmovw 64($4), %k1
         vxorpd %zmm0, %zmm0, %zmm0
         1:
         vmovupd 0($1), %zmm1{%k1}{z}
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
         vmovupd 0($0), %zmm1{%k1}{z}
         vfmadd231pd %zmm2, %zmm1, %zmm0
         2:
         vmovupd %zmm0, 0($0){%k1}
         vzeroupper"
            : "=&r"(a0), "=&r"(bptr), "=&r"(ldb), "=&r"(pcnt)
            : "r"(params), "r"(ab_ptr)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "k1", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
  end

  # Four rows by up to 8 columns, under the column mask in params[8]: the
  # columns the 4 x 16 tiles leave, 8 at a time and the last block
  # masked. Masked-off lanes are neither loaded nor stored, so it reads and
  # writes only the block's own columns.
  @[TargetFeature("+avx512f,+avx512dq,+fma")]
  def self.gemm_4x8_f64_avx512_fma_mask(params : Pointer(UInt64), ab_ptr : Pointer(Float64)) : Nil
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
         movq 24($7), $5
         movq 48($7), $6
         kmovw 64($7), %k1
         vxorpd %zmm0, %zmm0, %zmm0
         vxorpd %zmm1, %zmm1, %zmm1
         vxorpd %zmm2, %zmm2, %zmm2
         vxorpd %zmm3, %zmm3, %zmm3
         1:
         vmovupd 0($4), %zmm8{%k1}{z}
         vbroadcastsd ($0), %zmm10
         vfmadd231pd %zmm8, %zmm10, %zmm0
         vbroadcastsd ($1), %zmm11
         vfmadd231pd %zmm8, %zmm11, %zmm1
         vbroadcastsd ($2), %zmm12
         vfmadd231pd %zmm8, %zmm12, %zmm2
         vbroadcastsd ($3), %zmm13
         vfmadd231pd %zmm8, %zmm13, %zmm3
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
         movq 32($7), $0
         movq 40($7), $5
         movq 56($7), $6
         testq $6, $6
         jz 2f
         vbroadcastsd 8($8), %zmm11
         vmovupd 0($0), %zmm8{%k1}{z}
         vfmadd231pd %zmm11, %zmm8, %zmm0
         vmovupd %zmm0, 0($0){%k1}
         addq $5, $0
         vmovupd 0($0), %zmm8{%k1}{z}
         vfmadd231pd %zmm11, %zmm8, %zmm1
         vmovupd %zmm1, 0($0){%k1}
         addq $5, $0
         vmovupd 0($0), %zmm8{%k1}{z}
         vfmadd231pd %zmm11, %zmm8, %zmm2
         vmovupd %zmm2, 0($0){%k1}
         addq $5, $0
         vmovupd 0($0), %zmm8{%k1}{z}
         vfmadd231pd %zmm11, %zmm8, %zmm3
         vmovupd %zmm3, 0($0){%k1}
         jmp 3f
         2:
         vmovupd %zmm0, 0($0){%k1}
         addq $5, $0
         vmovupd %zmm1, 0($0){%k1}
         addq $5, $0
         vmovupd %zmm2, 0($0){%k1}
         addq $5, $0
         vmovupd %zmm3, 0($0){%k1}
         3:
         vzeroupper"
            : "=&r"(a0), "=&r"(a1), "=&r"(a2), "=&r"(a3), "=&r"(bptr), "=&r"(ld), "=&r"(pcnt)
            : "r"(params), "r"(ab_ptr)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "k1", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
  end
end
