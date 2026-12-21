# x86-64 complex kernels for the avx2 tier, originally split from
# backends/x86/complex.cr by tools/x86_backend_layout.cr (see
# docs/ARCHITECTURE.md, "Backend Directory Layout").
module SIMD::X86::Complex
  @[TargetFeature("+avx2,+fma")]
  def self.mul_f32_avx2_fma(dst : Pointer(Float32), a : Pointer(Float32), b : Pointer(Float32), len : Int32) : Nil
    vec_limit = len & ~7
    if vec_limit > 0
      limit_i64 = vec_limit.to_i64
      idx = 0_i64
      asm("xorq $0, $0
           1:
           vmovups ($2, $0, 4), %ymm0
           vmovups ($3, $0, 4), %ymm1
           vmovsldup %ymm0, %ymm2
           vmovshdup %ymm0, %ymm3
           vpermilps $$0xB1, %ymm1, %ymm4
           vmulps %ymm4, %ymm3, %ymm3
           vfmaddsub231ps %ymm1, %ymm2, %ymm3
           vmovups %ymm3, ($1, $0, 4)
           addq $$8, $0
           cmpq $4, $0
           jl 1b
           vzeroupper"
              : "=&r"(idx)
              : "r"(dst), "r"(a), "r"(b), "r"(limit_i64)
              : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    end
    if vec_limit < len
      SIMD::Scalar::Complex.mul_f32(dst + vec_limit, a + vec_limit, b + vec_limit, len - vec_limit)
    end
    SIMD::X86.finish_win64_avx
  end

  @[TargetFeature("+avx2,+fma")]
  def self.mul_conj_f32_avx2_fma(dst : Pointer(Float32), a : Pointer(Float32), b : Pointer(Float32), len : Int32) : Nil
    vec_limit = len & ~7
    if vec_limit > 0
      limit_i64 = vec_limit.to_i64
      sign_odd = SIGN_ODD_F32_16.to_unsafe
      idx = 0_i64
      asm("vmovups ($5), %ymm5
           xorq $0, $0
           1:
           vmovups ($2, $0, 4), %ymm0
           vmovups ($3, $0, 4), %ymm1
           vxorps %ymm5, %ymm1, %ymm1
           vmovsldup %ymm0, %ymm2
           vmovshdup %ymm0, %ymm3
           vpermilps $$0xB1, %ymm1, %ymm4
           vmulps %ymm4, %ymm3, %ymm3
           vfmaddsub231ps %ymm1, %ymm2, %ymm3
           vmovups %ymm3, ($1, $0, 4)
           addq $$8, $0
           cmpq $4, $0
           jl 1b
           vzeroupper"
              : "=&r"(idx)
              : "r"(dst), "r"(a), "r"(b), "r"(limit_i64), "r"(sign_odd)
              : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    end
    if vec_limit < len
      SIMD::Scalar::Complex.mul_conj_f32(dst + vec_limit, a + vec_limit, b + vec_limit, len - vec_limit)
    end
    SIMD::X86.finish_win64_avx
  end

  @[TargetFeature("+avx2")]
  def self.mul_f32_avx2(dst : Pointer(Float32), a : Pointer(Float32), b : Pointer(Float32), len : Int32) : Nil
    vec_limit = len & ~7
    if vec_limit > 0
      limit_i64 = vec_limit.to_i64
      idx = 0_i64
      asm("xorq $0, $0
           1:
           vmovups ($2, $0, 4), %ymm0
           vmovups ($3, $0, 4), %ymm1
           vmovsldup %ymm0, %ymm2
           vmovshdup %ymm0, %ymm3
           vpermilps $$0xB1, %ymm1, %ymm4
           vmulps %ymm1, %ymm2, %ymm2
           vmulps %ymm4, %ymm3, %ymm3
           vaddsubps %ymm3, %ymm2, %ymm2
           vmovups %ymm2, ($1, $0, 4)
           addq $$8, $0
           cmpq $4, $0
           jl 1b
           vzeroupper"
              : "=&r"(idx)
              : "r"(dst), "r"(a), "r"(b), "r"(limit_i64)
              : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    end
    if vec_limit < len
      SIMD::Scalar::Complex.mul_f32(dst + vec_limit, a + vec_limit, b + vec_limit, len - vec_limit)
    end
    SIMD::X86.finish_win64_avx
  end

  @[TargetFeature("+avx2")]
  def self.mul_conj_f32_avx2(dst : Pointer(Float32), a : Pointer(Float32), b : Pointer(Float32), len : Int32) : Nil
    vec_limit = len & ~7
    if vec_limit > 0
      limit_i64 = vec_limit.to_i64
      sign_odd = SIGN_ODD_F32_16.to_unsafe
      idx = 0_i64
      asm("vmovups ($5), %ymm5
           xorq $0, $0
           1:
           vmovups ($2, $0, 4), %ymm0
           vmovups ($3, $0, 4), %ymm1
           vxorps %ymm5, %ymm1, %ymm1
           vmovsldup %ymm0, %ymm2
           vmovshdup %ymm0, %ymm3
           vpermilps $$0xB1, %ymm1, %ymm4
           vmulps %ymm1, %ymm2, %ymm2
           vmulps %ymm4, %ymm3, %ymm3
           vaddsubps %ymm3, %ymm2, %ymm2
           vmovups %ymm2, ($1, $0, 4)
           addq $$8, $0
           cmpq $4, $0
           jl 1b
           vzeroupper"
              : "=&r"(idx)
              : "r"(dst), "r"(a), "r"(b), "r"(limit_i64), "r"(sign_odd)
              : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    end
    if vec_limit < len
      SIMD::Scalar::Complex.mul_conj_f32(dst + vec_limit, a + vec_limit, b + vec_limit, len - vec_limit)
    end
    SIMD::X86.finish_win64_avx
  end

  @[TargetFeature("+avx2,+fma")]
  def self.mul_f64_avx2_fma(dst : Pointer(Float64), a : Pointer(Float64), b : Pointer(Float64), len : Int32) : Nil
    vec_limit = len & ~3
    if vec_limit > 0
      unroll_limit = (len & ~15).to_i64
      limit_i64 = vec_limit.to_i64
      idx = 0_i64
      # Memory-operand vmovddup executes on the load port instead of Port 5, cutting
      # Port 5 shuffle pressure from 3 to 2 uops per 2 complex elements; 4x unroll
      # (two independent 2x pairs) maximizes L1/L2 throughput.
      asm("xorq $0, $0
           cmpq $4, $0
           jge 2f
           1:
           vmovddup ($2, $0, 8), %ymm2
           vmovddup 32($2, $0, 8), %ymm6
           vpermilpd $$0x0F, ($2, $0, 8), %ymm3
           vpermilpd $$0x0F, 32($2, $0, 8), %ymm7
           vmovupd ($3, $0, 8), %ymm1
           vmovupd 32($3, $0, 8), %ymm5
           vpermilpd $$0x05, %ymm1, %ymm4
           vpermilpd $$0x05, %ymm5, %ymm8
           vmulpd %ymm4, %ymm3, %ymm3
           vmulpd %ymm8, %ymm7, %ymm7
           vfmaddsub231pd %ymm1, %ymm2, %ymm3
           vfmaddsub231pd %ymm5, %ymm6, %ymm7
           vmovupd %ymm3, ($1, $0, 8)
           vmovupd %ymm7, 32($1, $0, 8)
           vmovddup 64($2, $0, 8), %ymm2
           vmovddup 96($2, $0, 8), %ymm6
           vpermilpd $$0x0F, 64($2, $0, 8), %ymm3
           vpermilpd $$0x0F, 96($2, $0, 8), %ymm7
           vmovupd 64($3, $0, 8), %ymm1
           vmovupd 96($3, $0, 8), %ymm5
           vpermilpd $$0x05, %ymm1, %ymm4
           vpermilpd $$0x05, %ymm5, %ymm8
           vmulpd %ymm4, %ymm3, %ymm3
           vmulpd %ymm8, %ymm7, %ymm7
           vfmaddsub231pd %ymm1, %ymm2, %ymm3
           vfmaddsub231pd %ymm5, %ymm6, %ymm7
           vmovupd %ymm3, 64($1, $0, 8)
           vmovupd %ymm7, 96($1, $0, 8)
           addq $$16, $0
           cmpq $4, $0
           jl 1b
           2:
           cmpq $5, $0
           jge 4f
           3:
           vmovddup ($2, $0, 8), %ymm2
           vpermilpd $$0x0F, ($2, $0, 8), %ymm3
           vmovupd ($3, $0, 8), %ymm1
           vpermilpd $$0x05, %ymm1, %ymm4
           vmulpd %ymm4, %ymm3, %ymm3
           vfmaddsub231pd %ymm1, %ymm2, %ymm3
           vmovupd %ymm3, ($1, $0, 8)
           addq $$4, $0
           cmpq $5, $0
           jl 3b
           4:
           vzeroupper"
              : "=&r"(idx)
              : "r"(dst), "r"(a), "r"(b), "r"(unroll_limit), "r"(limit_i64)
              : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    end
    if vec_limit < len
      SIMD::Scalar::Complex.mul_f64(dst + vec_limit, a + vec_limit, b + vec_limit, len - vec_limit)
    end
    SIMD::X86.finish_win64_avx
  end

  @[TargetFeature("+avx2,+fma")]
  def self.mul_conj_f64_avx2_fma(dst : Pointer(Float64), a : Pointer(Float64), b : Pointer(Float64), len : Int32) : Nil
    vec_limit = len & ~3
    if vec_limit > 0
      unroll_limit = (len & ~7).to_i64
      limit_i64 = vec_limit.to_i64
      sign_odd = SIGN_ODD_F64_8.to_unsafe
      idx = 0_i64
      asm("vmovupd ($6), %ymm9
           xorq $0, $0
           cmpq $4, $0
           jge 2f
           1:
           vmovddup ($2, $0, 8), %ymm2
           vmovddup 32($2, $0, 8), %ymm6
           vpermilpd $$0x0F, ($2, $0, 8), %ymm3
           vpermilpd $$0x0F, 32($2, $0, 8), %ymm7
           vmovupd ($3, $0, 8), %ymm1
           vmovupd 32($3, $0, 8), %ymm5
           vxorpd %ymm9, %ymm1, %ymm1
           vxorpd %ymm9, %ymm5, %ymm5
           vpermilpd $$0x05, %ymm1, %ymm4
           vpermilpd $$0x05, %ymm5, %ymm8
           vmulpd %ymm4, %ymm3, %ymm3
           vmulpd %ymm8, %ymm7, %ymm7
           vfmaddsub231pd %ymm1, %ymm2, %ymm3
           vfmaddsub231pd %ymm5, %ymm6, %ymm7
           vmovupd %ymm3, ($1, $0, 8)
           vmovupd %ymm7, 32($1, $0, 8)
           addq $$8, $0
           cmpq $4, $0
           jl 1b
           2:
           cmpq $5, $0
           jge 3f
           vmovddup ($2, $0, 8), %ymm2
           vpermilpd $$0x0F, ($2, $0, 8), %ymm3
           vmovupd ($3, $0, 8), %ymm1
           vxorpd %ymm9, %ymm1, %ymm1
           vpermilpd $$0x05, %ymm1, %ymm4
           vmulpd %ymm4, %ymm3, %ymm3
           vfmaddsub231pd %ymm1, %ymm2, %ymm3
           vmovupd %ymm3, ($1, $0, 8)
           3:
           vzeroupper"
              : "=&r"(idx)
              : "r"(dst), "r"(a), "r"(b), "r"(unroll_limit), "r"(limit_i64), "r"(sign_odd)
              : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    end
    if vec_limit < len
      SIMD::Scalar::Complex.mul_conj_f64(dst + vec_limit, a + vec_limit, b + vec_limit, len - vec_limit)
    end
    SIMD::X86.finish_win64_avx
  end

  @[TargetFeature("+avx2")]
  def self.mul_f64_avx2(dst : Pointer(Float64), a : Pointer(Float64), b : Pointer(Float64), len : Int32) : Nil
    vec_limit = len & ~3
    if vec_limit > 0
      limit_i64 = vec_limit.to_i64
      idx = 0_i64
      asm("xorq $0, $0
           1:
           vmovupd ($2, $0, 8), %ymm0
           vmovupd ($3, $0, 8), %ymm1
           vmovddup %ymm0, %ymm2
           vpermilpd $$0x0F, %ymm0, %ymm3
           vpermilpd $$0x05, %ymm1, %ymm4
           vmulpd %ymm1, %ymm2, %ymm2
           vmulpd %ymm4, %ymm3, %ymm3
           vaddsubpd %ymm3, %ymm2, %ymm2
           vmovupd %ymm2, ($1, $0, 8)
           addq $$4, $0
           cmpq $4, $0
           jl 1b
           vzeroupper"
              : "=&r"(idx)
              : "r"(dst), "r"(a), "r"(b), "r"(limit_i64)
              : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    end
    if vec_limit < len
      SIMD::Scalar::Complex.mul_f64(dst + vec_limit, a + vec_limit, b + vec_limit, len - vec_limit)
    end
    SIMD::X86.finish_win64_avx
  end

  @[TargetFeature("+avx2")]
  def self.mul_conj_f64_avx2(dst : Pointer(Float64), a : Pointer(Float64), b : Pointer(Float64), len : Int32) : Nil
    vec_limit = len & ~3
    if vec_limit > 0
      limit_i64 = vec_limit.to_i64
      sign_odd = SIGN_ODD_F64_8.to_unsafe
      idx = 0_i64
      asm("vmovupd ($5), %ymm5
           xorq $0, $0
           1:
           vmovupd ($2, $0, 8), %ymm0
           vmovupd ($3, $0, 8), %ymm1
           vxorpd %ymm5, %ymm1, %ymm1
           vmovddup %ymm0, %ymm2
           vpermilpd $$0x0F, %ymm0, %ymm3
           vpermilpd $$0x05, %ymm1, %ymm4
           vmulpd %ymm1, %ymm2, %ymm2
           vmulpd %ymm4, %ymm3, %ymm3
           vaddsubpd %ymm3, %ymm2, %ymm2
           vmovupd %ymm2, ($1, $0, 8)
           addq $$4, $0
           cmpq $4, $0
           jl 1b
           vzeroupper"
              : "=&r"(idx)
              : "r"(dst), "r"(a), "r"(b), "r"(limit_i64), "r"(sign_odd)
              : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    end
    if vec_limit < len
      SIMD::Scalar::Complex.mul_conj_f64(dst + vec_limit, a + vec_limit, b + vec_limit, len - vec_limit)
    end
    SIMD::X86.finish_win64_avx
  end

  @[TargetFeature("+avx2")]
  def self.magnitude_sq_f32_avx2(dst : Pointer(Float32), a : Pointer(Float32), pairs : Int32) : Nil
    vec_pairs = pairs & ~7
    if vec_pairs > 0
      limit_i64 = vec_pairs.to_i64
      k = 0_i64
      asm("xorq $0, $0
           1:
           vmovups ($2, $0, 8), %ymm0
           vmovups 32($2, $0, 8), %ymm1
           vmulps %ymm0, %ymm0, %ymm0
           vmulps %ymm1, %ymm1, %ymm1
           vshufps $$0x88, %ymm1, %ymm0, %ymm2
           vshufps $$0xDD, %ymm1, %ymm0, %ymm3
           vaddps %ymm3, %ymm2, %ymm2
           vpermq $$0xD8, %ymm2, %ymm2
           vmovups %ymm2, ($1, $0, 4)
           addq $$8, $0
           cmpq $3, $0
           jl 1b
           vzeroupper"
              : "=&r"(k)
              : "r"(dst), "r"(a), "r"(limit_i64)
              : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    end
    if vec_pairs < pairs
      SIMD::Scalar::Complex.magnitude_sq_f32(dst + vec_pairs, a + vec_pairs * 2, pairs - vec_pairs)
    end
    SIMD::X86.finish_win64_avx
  end

  @[TargetFeature("+avx2")]
  def self.magnitude_sq_f64_avx2(dst : Pointer(Float64), a : Pointer(Float64), pairs : Int32) : Nil
    vec_pairs = pairs & ~3
    if vec_pairs > 0
      limit_i64 = vec_pairs.to_i64
      k = 0_i64
      a_idx = 0_i64
      asm("xorq $0, $0
           xorq $1, $1
           1:
           vmovupd ($3, $1, 8), %ymm0
           vmovupd 32($3, $1, 8), %ymm1
           vmulpd %ymm0, %ymm0, %ymm0
           vmulpd %ymm1, %ymm1, %ymm1
           vunpcklpd %ymm1, %ymm0, %ymm2
           vunpckhpd %ymm1, %ymm0, %ymm3
           vaddpd %ymm3, %ymm2, %ymm2
           vpermq $$0xD8, %ymm2, %ymm2
           vmovupd %ymm2, ($2, $0, 8)
           addq $$4, $0
           addq $$8, $1
           cmpq $4, $0
           jl 1b
           vzeroupper"
              : "=&r"(k), "=&r"(a_idx)
              : "r"(dst), "r"(a), "r"(limit_i64)
              : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    end
    if vec_pairs < pairs
      SIMD::Scalar::Complex.magnitude_sq_f64(dst + vec_pairs, a + vec_pairs * 2, pairs - vec_pairs)
    end
    SIMD::X86.finish_win64_avx
  end
end
