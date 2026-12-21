# x86-64 complex kernels for the avx512 tier, originally split from
# backends/x86/complex.cr by tools/x86_backend_layout.cr (see
# docs/ARCHITECTURE.md, "Backend Directory Layout").
module SIMD::X86::Complex
  # --- mul_f32 / mul_conj_f32 ---

  @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl")]
  def self.mul_f32_avx512(dst : Pointer(Float32), a : Pointer(Float32), b : Pointer(Float32), len : Int32) : Nil
    vec_limit = len & ~15
    if vec_limit > 0
      limit_i64 = vec_limit.to_i64
      idx = 0_i64
      asm("xorq $0, $0
           1:
           vmovups ($2, $0, 4), %zmm0
           vmovups ($3, $0, 4), %zmm1
           vmovsldup %zmm0, %zmm2
           vmovshdup %zmm0, %zmm3
           vpermilps $$0xB1, %zmm1, %zmm4
           vmulps %zmm4, %zmm3, %zmm3
           vfmaddsub231ps %zmm1, %zmm2, %zmm3
           vmovups %zmm3, ($1, $0, 4)
           addq $$16, $0
           cmpq $4, $0
           jl 1b
           vzeroupper"
              : "=&r"(idx)
              : "r"(dst), "r"(a), "r"(b), "r"(limit_i64)
              : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    end
    if vec_limit < len
      SIMD::Scalar::Complex.mul_f32(dst + vec_limit, a + vec_limit, b + vec_limit, len - vec_limit)
    end
    SIMD::X86.finish_win64_avx
  end

  @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl")]
  def self.mul_conj_f32_avx512(dst : Pointer(Float32), a : Pointer(Float32), b : Pointer(Float32), len : Int32) : Nil
    vec_limit = len & ~15
    if vec_limit > 0
      limit_i64 = vec_limit.to_i64
      sign_odd = SIGN_ODD_F32_16.to_unsafe
      idx = 0_i64
      asm("vmovups ($5), %zmm5
           xorq $0, $0
           1:
           vmovups ($2, $0, 4), %zmm0
           vmovups ($3, $0, 4), %zmm1
           vxorps %zmm5, %zmm1, %zmm1
           vmovsldup %zmm0, %zmm2
           vmovshdup %zmm0, %zmm3
           vpermilps $$0xB1, %zmm1, %zmm4
           vmulps %zmm4, %zmm3, %zmm3
           vfmaddsub231ps %zmm1, %zmm2, %zmm3
           vmovups %zmm3, ($1, $0, 4)
           addq $$16, $0
           cmpq $4, $0
           jl 1b
           vzeroupper"
              : "=&r"(idx)
              : "r"(dst), "r"(a), "r"(b), "r"(limit_i64), "r"(sign_odd)
              : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    end
    if vec_limit < len
      SIMD::Scalar::Complex.mul_conj_f32(dst + vec_limit, a + vec_limit, b + vec_limit, len - vec_limit)
    end
    SIMD::X86.finish_win64_avx
  end

  # --- mul_f64 / mul_conj_f64 ---

  @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl")]
  def self.mul_f64_avx512(dst : Pointer(Float64), a : Pointer(Float64), b : Pointer(Float64), len : Int32) : Nil
    vec_limit = len & ~7
    if vec_limit > 0
      unroll_limit = (len & ~15).to_i64
      limit_i64 = vec_limit.to_i64
      idx = 0_i64
      # Memory-operand vmovddup executes on the load port instead of Port 5, cutting
      # Port 5 shuffle pressure from 3 to 2 uops per 4 complex elements; 2x unroll
      # overlaps independent blocks. All loads complete before stores (aliasing-safe).
      asm("xorq $0, $0
           cmpq $4, $0
           jge 2f
           1:
           vmovddup ($2, $0, 8), %zmm2
           vmovddup 64($2, $0, 8), %zmm6
           vpermilpd $$0xFF, ($2, $0, 8), %zmm3
           vpermilpd $$0xFF, 64($2, $0, 8), %zmm7
           vmovupd ($3, $0, 8), %zmm1
           vmovupd 64($3, $0, 8), %zmm5
           vpermilpd $$0x55, %zmm1, %zmm4
           vpermilpd $$0x55, %zmm5, %zmm8
           vmulpd %zmm4, %zmm3, %zmm3
           vmulpd %zmm8, %zmm7, %zmm7
           vfmaddsub231pd %zmm1, %zmm2, %zmm3
           vfmaddsub231pd %zmm5, %zmm6, %zmm7
           vmovupd %zmm3, ($1, $0, 8)
           vmovupd %zmm7, 64($1, $0, 8)
           addq $$16, $0
           cmpq $4, $0
           jl 1b
           2:
           cmpq $5, $0
           jge 3f
           vmovddup ($2, $0, 8), %zmm2
           vpermilpd $$0xFF, ($2, $0, 8), %zmm3
           vmovupd ($3, $0, 8), %zmm1
           vpermilpd $$0x55, %zmm1, %zmm4
           vmulpd %zmm4, %zmm3, %zmm3
           vfmaddsub231pd %zmm1, %zmm2, %zmm3
           vmovupd %zmm3, ($1, $0, 8)
           3:
           vzeroupper"
              : "=&r"(idx)
              : "r"(dst), "r"(a), "r"(b), "r"(unroll_limit), "r"(limit_i64)
              : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    end
    if vec_limit < len
      SIMD::Scalar::Complex.mul_f64(dst + vec_limit, a + vec_limit, b + vec_limit, len - vec_limit)
    end
    SIMD::X86.finish_win64_avx
  end

  @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl")]
  def self.mul_conj_f64_avx512(dst : Pointer(Float64), a : Pointer(Float64), b : Pointer(Float64), len : Int32) : Nil
    vec_limit = len & ~7
    if vec_limit > 0
      unroll_limit = (len & ~15).to_i64
      limit_i64 = vec_limit.to_i64
      sign_odd = SIGN_ODD_F64_8.to_unsafe
      idx = 0_i64
      asm("vmovupd ($6), %zmm9
           xorq $0, $0
           cmpq $4, $0
           jge 2f
           1:
           vmovddup ($2, $0, 8), %zmm2
           vmovddup 64($2, $0, 8), %zmm6
           vpermilpd $$0xFF, ($2, $0, 8), %zmm3
           vpermilpd $$0xFF, 64($2, $0, 8), %zmm7
           vmovupd ($3, $0, 8), %zmm1
           vmovupd 64($3, $0, 8), %zmm5
           vxorpd %zmm9, %zmm1, %zmm1
           vxorpd %zmm9, %zmm5, %zmm5
           vpermilpd $$0x55, %zmm1, %zmm4
           vpermilpd $$0x55, %zmm5, %zmm8
           vmulpd %zmm4, %zmm3, %zmm3
           vmulpd %zmm8, %zmm7, %zmm7
           vfmaddsub231pd %zmm1, %zmm2, %zmm3
           vfmaddsub231pd %zmm5, %zmm6, %zmm7
           vmovupd %zmm3, ($1, $0, 8)
           vmovupd %zmm7, 64($1, $0, 8)
           addq $$16, $0
           cmpq $4, $0
           jl 1b
           2:
           cmpq $5, $0
           jge 3f
           vmovddup ($2, $0, 8), %zmm2
           vpermilpd $$0xFF, ($2, $0, 8), %zmm3
           vmovupd ($3, $0, 8), %zmm1
           vxorpd %zmm9, %zmm1, %zmm1
           vpermilpd $$0x55, %zmm1, %zmm4
           vmulpd %zmm4, %zmm3, %zmm3
           vfmaddsub231pd %zmm1, %zmm2, %zmm3
           vmovupd %zmm3, ($1, $0, 8)
           3:
           vzeroupper"
              : "=&r"(idx)
              : "r"(dst), "r"(a), "r"(b), "r"(unroll_limit), "r"(limit_i64), "r"(sign_odd)
              : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    end
    if vec_limit < len
      SIMD::Scalar::Complex.mul_conj_f64(dst + vec_limit, a + vec_limit, b + vec_limit, len - vec_limit)
    end
    SIMD::X86.finish_win64_avx
  end

  # --- magnitude_sq_f32 / magnitude_sq_f64 ---

  @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl")]
  def self.magnitude_sq_f32_avx512(dst : Pointer(Float32), a : Pointer(Float32), pairs : Int32) : Nil
    vec_pairs = pairs & ~15
    if vec_pairs > 0
      limit_i64 = vec_pairs.to_i64
      idx_even = IDX_EVEN_F32_16.to_unsafe
      idx_odd = IDX_ODD_F32_16.to_unsafe
      k = 0_i64
      asm("vmovdqu32 ($4), %zmm4
           vmovdqu32 ($5), %zmm5
           xorq $0, $0
           1:
           vmovups ($2, $0, 8), %zmm0
           vmovups 64($2, $0, 8), %zmm1
           vmulps %zmm0, %zmm0, %zmm0
           vmulps %zmm1, %zmm1, %zmm1
           vmovaps %zmm0, %zmm2
           vmovaps %zmm0, %zmm3
           vpermt2ps %zmm1, %zmm4, %zmm2
           vpermt2ps %zmm1, %zmm5, %zmm3
           vaddps %zmm3, %zmm2, %zmm2
           vmovups %zmm2, ($1, $0, 4)
           addq $$16, $0
           cmpq $3, $0
           jl 1b
           vzeroupper"
              : "=&r"(k)
              : "r"(dst), "r"(a), "r"(limit_i64), "r"(idx_even), "r"(idx_odd)
              : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    end
    if vec_pairs < pairs
      SIMD::Scalar::Complex.magnitude_sq_f32(dst + vec_pairs, a + vec_pairs * 2, pairs - vec_pairs)
    end
    SIMD::X86.finish_win64_avx
  end

  @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl")]
  def self.magnitude_sq_f64_avx512(dst : Pointer(Float64), a : Pointer(Float64), pairs : Int32) : Nil
    vec_pairs = pairs & ~7
    if vec_pairs > 0
      limit_i64 = vec_pairs.to_i64
      idx_even = IDX_EVEN_F64_8.to_unsafe
      idx_odd = IDX_ODD_F64_8.to_unsafe
      k = 0_i64
      a_idx = 0_i64
      asm("vmovdqu64 ($5), %zmm4
           vmovdqu64 ($6), %zmm5
           xorq $0, $0
           xorq $1, $1
           1:
           vmovupd ($3, $1, 8), %zmm0
           vmovupd 64($3, $1, 8), %zmm1
           vmulpd %zmm0, %zmm0, %zmm0
           vmulpd %zmm1, %zmm1, %zmm1
           vmovapd %zmm0, %zmm2
           vmovapd %zmm0, %zmm3
           vpermt2pd %zmm1, %zmm4, %zmm2
           vpermt2pd %zmm1, %zmm5, %zmm3
           vaddpd %zmm3, %zmm2, %zmm2
           vmovupd %zmm2, ($2, $0, 8)
           addq $$8, $0
           addq $$16, $1
           cmpq $4, $0
           jl 1b
           vzeroupper"
              : "=&r"(k), "=&r"(a_idx)
              : "r"(dst), "r"(a), "r"(limit_i64), "r"(idx_even), "r"(idx_odd)
              : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    end
    if vec_pairs < pairs
      SIMD::Scalar::Complex.magnitude_sq_f64(dst + vec_pairs, a + vec_pairs * 2, pairs - vec_pairs)
    end
    SIMD::X86.finish_win64_avx
  end
end
