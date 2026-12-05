# Track 4 Wave 4: x86-64 SIMD Interleaved Complex Arithmetic Kernels.
#
# Implements AVX-512F, AVX2+FMA, AVX2, SSE3, and SSE2 for Float32 and Float64.

module SIMD::X86::Complex
  # Module-level zero-allocation StaticArray constants (R14).
  private SIGN_ODD_F32_16 = StaticArray[
    0x0000_0000_u32, 0x8000_0000_u32, 0x0000_0000_u32, 0x8000_0000_u32,
    0x0000_0000_u32, 0x8000_0000_u32, 0x0000_0000_u32, 0x8000_0000_u32,
    0x0000_0000_u32, 0x8000_0000_u32, 0x0000_0000_u32, 0x8000_0000_u32,
    0x0000_0000_u32, 0x8000_0000_u32, 0x0000_0000_u32, 0x8000_0000_u32,
  ]

  private SIGN_EVEN_F32_4 = StaticArray[
    0x8000_0000_u32, 0x0000_0000_u32, 0x8000_0000_u32, 0x0000_0000_u32,
  ]

  private SIGN_ODD_F64_8 = StaticArray[
    0x0000_0000_0000_0000_u64, 0x8000_0000_0000_0000_u64,
    0x0000_0000_0000_0000_u64, 0x8000_0000_0000_0000_u64,
    0x0000_0000_0000_0000_u64, 0x8000_0000_0000_0000_u64,
    0x0000_0000_0000_0000_u64, 0x8000_0000_0000_0000_u64,
  ]

  private SIGN_EVEN_F64_2 = StaticArray[
    0x8000_0000_0000_0000_u64, 0x0000_0000_0000_0000_u64,
  ]

  private IDX_EVEN_F32_16 = StaticArray[
    0_u32, 2_u32, 4_u32, 6_u32, 8_u32, 10_u32, 12_u32, 14_u32,
    16_u32, 18_u32, 20_u32, 22_u32, 24_u32, 26_u32, 28_u32, 30_u32,
  ]

  private IDX_ODD_F32_16 = StaticArray[
    1_u32, 3_u32, 5_u32, 7_u32, 9_u32, 11_u32, 13_u32, 15_u32,
    17_u32, 19_u32, 21_u32, 23_u32, 25_u32, 27_u32, 29_u32, 31_u32,
  ]

  private IDX_EVEN_F64_8 = StaticArray[
    0_u64, 2_u64, 4_u64, 6_u64, 8_u64, 10_u64, 12_u64, 14_u64,
  ]

  private IDX_ODD_F64_8 = StaticArray[
    1_u64, 3_u64, 5_u64, 7_u64, 9_u64, 11_u64, 13_u64, 15_u64,
  ]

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
  end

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
  end

  # R13: SSE3 (`addsubps`) ONLY dispatched on `backend.auto? && CPU.ssse3?`.
  @[TargetFeature("+sse3")]
  def self.mul_f32_sse3(dst : Pointer(Float32), a : Pointer(Float32), b : Pointer(Float32), len : Int32) : Nil
    vec_limit = len & ~3
    if vec_limit > 0
      limit_i64 = vec_limit.to_i64
      idx = 0_i64
      asm("xorq $0, $0
           1:
           movups ($2, $0, 4), %xmm0
           movups ($3, $0, 4), %xmm1
           movsldup %xmm0, %xmm2
           movshdup %xmm0, %xmm3
           movaps %xmm1, %xmm4
           shufps $$0xB1, %xmm4, %xmm4
           mulps %xmm1, %xmm2
           mulps %xmm4, %xmm3
           addsubps %xmm3, %xmm2
           movups %xmm2, ($1, $0, 4)
           addq $$4, $0
           cmpq $4, $0
           jl 1b"
              : "=&r"(idx)
              : "r"(dst), "r"(a), "r"(b), "r"(limit_i64)
              : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "cc", "memory" : "volatile")
    end
    if vec_limit < len
      SIMD::Scalar::Complex.mul_f32(dst + vec_limit, a + vec_limit, b + vec_limit, len - vec_limit)
    end
  end

  @[TargetFeature("+sse3")]
  def self.mul_conj_f32_sse3(dst : Pointer(Float32), a : Pointer(Float32), b : Pointer(Float32), len : Int32) : Nil
    vec_limit = len & ~3
    if vec_limit > 0
      limit_i64 = vec_limit.to_i64
      sign_odd = SIGN_ODD_F32_16.to_unsafe
      idx = 0_i64
      asm("movups ($5), %xmm5
           xorq $0, $0
           1:
           movups ($2, $0, 4), %xmm0
           movups ($3, $0, 4), %xmm1
           xorps %xmm5, %xmm1
           movsldup %xmm0, %xmm2
           movshdup %xmm0, %xmm3
           movaps %xmm1, %xmm4
           shufps $$0xB1, %xmm4, %xmm4
           mulps %xmm1, %xmm2
           mulps %xmm4, %xmm3
           addsubps %xmm3, %xmm2
           movups %xmm2, ($1, $0, 4)
           addq $$4, $0
           cmpq $4, $0
           jl 1b"
              : "=&r"(idx)
              : "r"(dst), "r"(a), "r"(b), "r"(limit_i64), "r"(sign_odd)
              : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "cc", "memory" : "volatile")
    end
    if vec_limit < len
      SIMD::Scalar::Complex.mul_conj_f32(dst + vec_limit, a + vec_limit, b + vec_limit, len - vec_limit)
    end
  end

  # Baseline SSE2 (zero SSE3 instructions; used by explicit Backend::SSE2 and non-SSSE3 CPUs).
  def self.mul_f32_sse2(dst : Pointer(Float32), a : Pointer(Float32), b : Pointer(Float32), len : Int32) : Nil
    vec_limit = len & ~3
    if vec_limit > 0
      limit_i64 = vec_limit.to_i64
      sign_even = SIGN_EVEN_F32_4.to_unsafe
      idx = 0_i64
      asm("movups ($5), %xmm5
           xorq $0, $0
           1:
           movups ($2, $0, 4), %xmm0
           movups ($3, $0, 4), %xmm1
           movaps %xmm0, %xmm2
           shufps $$0xA0, %xmm2, %xmm2
           movaps %xmm0, %xmm3
           shufps $$0xF5, %xmm3, %xmm3
           movaps %xmm1, %xmm4
           shufps $$0xB1, %xmm4, %xmm4
           mulps %xmm1, %xmm2
           mulps %xmm4, %xmm3
           xorps %xmm5, %xmm3
           addps %xmm3, %xmm2
           movups %xmm2, ($1, $0, 4)
           addq $$4, $0
           cmpq $4, $0
           jl 1b"
              : "=&r"(idx)
              : "r"(dst), "r"(a), "r"(b), "r"(limit_i64), "r"(sign_even)
              : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "cc", "memory" : "volatile")
    end
    if vec_limit < len
      SIMD::Scalar::Complex.mul_f32(dst + vec_limit, a + vec_limit, b + vec_limit, len - vec_limit)
    end
  end

  def self.mul_conj_f32_sse2(dst : Pointer(Float32), a : Pointer(Float32), b : Pointer(Float32), len : Int32) : Nil
    vec_limit = len & ~3
    if vec_limit > 0
      limit_i64 = vec_limit.to_i64
      sign_even = SIGN_EVEN_F32_4.to_unsafe
      sign_odd = SIGN_ODD_F32_16.to_unsafe
      idx = 0_i64
      asm("movups ($5), %xmm5
           movups ($6), %xmm6
           xorq $0, $0
           1:
           movups ($2, $0, 4), %xmm0
           movups ($3, $0, 4), %xmm1
           xorps %xmm6, %xmm1
           movaps %xmm0, %xmm2
           shufps $$0xA0, %xmm2, %xmm2
           movaps %xmm0, %xmm3
           shufps $$0xF5, %xmm3, %xmm3
           movaps %xmm1, %xmm4
           shufps $$0xB1, %xmm4, %xmm4
           mulps %xmm1, %xmm2
           mulps %xmm4, %xmm3
           xorps %xmm5, %xmm3
           addps %xmm3, %xmm2
           movups %xmm2, ($1, $0, 4)
           addq $$4, $0
           cmpq $4, $0
           jl 1b"
              : "=&r"(idx)
              : "r"(dst), "r"(a), "r"(b), "r"(limit_i64), "r"(sign_even), "r"(sign_odd)
              : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "cc", "memory" : "volatile")
    end
    if vec_limit < len
      SIMD::Scalar::Complex.mul_conj_f32(dst + vec_limit, a + vec_limit, b + vec_limit, len - vec_limit)
    end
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
  end

  # R13: SSE3 (`addsubpd`) ONLY dispatched on `backend.auto? && CPU.ssse3?`.
  @[TargetFeature("+sse3")]
  def self.mul_f64_sse3(dst : Pointer(Float64), a : Pointer(Float64), b : Pointer(Float64), len : Int32) : Nil
    if len > 0
      limit_i64 = len.to_i64
      idx = 0_i64
      asm("xorq $0, $0
           1:
           movupd ($2, $0, 8), %xmm0
           movupd ($3, $0, 8), %xmm1
           movddup %xmm0, %xmm2
           movapd %xmm0, %xmm3
           shufpd $$3, %xmm3, %xmm3
           movapd %xmm1, %xmm4
           shufpd $$1, %xmm4, %xmm4
           mulpd %xmm1, %xmm2
           mulpd %xmm4, %xmm3
           addsubpd %xmm3, %xmm2
           movupd %xmm2, ($1, $0, 8)
           addq $$2, $0
           cmpq $4, $0
           jl 1b"
              : "=&r"(idx)
              : "r"(dst), "r"(a), "r"(b), "r"(limit_i64)
              : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "cc", "memory" : "volatile")
    end
  end

  @[TargetFeature("+sse3")]
  def self.mul_conj_f64_sse3(dst : Pointer(Float64), a : Pointer(Float64), b : Pointer(Float64), len : Int32) : Nil
    if len > 0
      limit_i64 = len.to_i64
      sign_odd = SIGN_ODD_F64_8.to_unsafe
      idx = 0_i64
      asm("movupd ($5), %xmm5
           xorq $0, $0
           1:
           movupd ($2, $0, 8), %xmm0
           movupd ($3, $0, 8), %xmm1
           xorpd %xmm5, %xmm1
           movddup %xmm0, %xmm2
           movapd %xmm0, %xmm3
           shufpd $$3, %xmm3, %xmm3
           movapd %xmm1, %xmm4
           shufpd $$1, %xmm4, %xmm4
           mulpd %xmm1, %xmm2
           mulpd %xmm4, %xmm3
           addsubpd %xmm3, %xmm2
           movupd %xmm2, ($1, $0, 8)
           addq $$2, $0
           cmpq $4, $0
           jl 1b"
              : "=&r"(idx)
              : "r"(dst), "r"(a), "r"(b), "r"(limit_i64), "r"(sign_odd)
              : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "cc", "memory" : "volatile")
    end
  end

  # Baseline SSE2 (zero SSE3 instructions).
  def self.mul_f64_sse2(dst : Pointer(Float64), a : Pointer(Float64), b : Pointer(Float64), len : Int32) : Nil
    if len > 0
      limit_i64 = len.to_i64
      sign_even = SIGN_EVEN_F64_2.to_unsafe
      idx = 0_i64
      asm("movupd ($5), %xmm5
           xorq $0, $0
           1:
           movupd ($2, $0, 8), %xmm0
           movupd ($3, $0, 8), %xmm1
           movapd %xmm0, %xmm2
           shufpd $$0, %xmm2, %xmm2
           movapd %xmm0, %xmm3
           shufpd $$3, %xmm3, %xmm3
           movapd %xmm1, %xmm4
           shufpd $$1, %xmm4, %xmm4
           mulpd %xmm1, %xmm2
           mulpd %xmm4, %xmm3
           xorpd %xmm5, %xmm3
           addpd %xmm3, %xmm2
           movupd %xmm2, ($1, $0, 8)
           addq $$2, $0
           cmpq $4, $0
           jl 1b"
              : "=&r"(idx)
              : "r"(dst), "r"(a), "r"(b), "r"(limit_i64), "r"(sign_even)
              : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "cc", "memory" : "volatile")
    end
  end

  def self.mul_conj_f64_sse2(dst : Pointer(Float64), a : Pointer(Float64), b : Pointer(Float64), len : Int32) : Nil
    if len > 0
      limit_i64 = len.to_i64
      sign_even = SIGN_EVEN_F64_2.to_unsafe
      sign_odd = SIGN_ODD_F64_8.to_unsafe
      idx = 0_i64
      asm("movupd ($5), %xmm5
           movupd ($6), %xmm6
           xorq $0, $0
           1:
           movupd ($2, $0, 8), %xmm0
           movupd ($3, $0, 8), %xmm1
           xorpd %xmm6, %xmm1
           movapd %xmm0, %xmm2
           shufpd $$0, %xmm2, %xmm2
           movapd %xmm0, %xmm3
           shufpd $$3, %xmm3, %xmm3
           movapd %xmm1, %xmm4
           shufpd $$1, %xmm4, %xmm4
           mulpd %xmm1, %xmm2
           mulpd %xmm4, %xmm3
           xorpd %xmm5, %xmm3
           addpd %xmm3, %xmm2
           movupd %xmm2, ($1, $0, 8)
           addq $$2, $0
           cmpq $4, $0
           jl 1b"
              : "=&r"(idx)
              : "r"(dst), "r"(a), "r"(b), "r"(limit_i64), "r"(sign_even), "r"(sign_odd)
              : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "cc", "memory" : "volatile")
    end
  end

  # --- magnitude_sq_f32 / magnitude_sq_f64 (A10) ---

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
  end

  def self.magnitude_sq_f32_sse2(dst : Pointer(Float32), a : Pointer(Float32), pairs : Int32) : Nil
    vec_pairs = pairs & ~3
    if vec_pairs > 0
      limit_i64 = vec_pairs.to_i64
      k = 0_i64
      asm("xorq $0, $0
           1:
           movups ($2, $0, 8), %xmm0
           movups 16($2, $0, 8), %xmm1
           mulps %xmm0, %xmm0
           mulps %xmm1, %xmm1
           movaps %xmm0, %xmm2
           shufps $$0x88, %xmm1, %xmm0
           shufps $$0xDD, %xmm1, %xmm2
           addps %xmm2, %xmm0
           movups %xmm0, ($1, $0, 4)
           addq $$4, $0
           cmpq $3, $0
           jl 1b"
              : "=&r"(k)
              : "r"(dst), "r"(a), "r"(limit_i64)
              : "xmm0", "xmm1", "xmm2", "cc", "memory" : "volatile")
    end
    if vec_pairs < pairs
      SIMD::Scalar::Complex.magnitude_sq_f32(dst + vec_pairs, a + vec_pairs * 2, pairs - vec_pairs)
    end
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
  end

  def self.magnitude_sq_f64_sse2(dst : Pointer(Float64), a : Pointer(Float64), pairs : Int32) : Nil
    vec_pairs = pairs & ~1
    if vec_pairs > 0
      limit_i64 = vec_pairs.to_i64
      k = 0_i64
      a_idx = 0_i64
      asm("xorq $0, $0
           xorq $1, $1
           1:
           movupd ($3, $1, 8), %xmm0
           movupd 16($3, $1, 8), %xmm1
           mulpd %xmm0, %xmm0
           mulpd %xmm1, %xmm1
           movapd %xmm0, %xmm2
           shufpd $$0, %xmm1, %xmm0
           shufpd $$3, %xmm1, %xmm2
           addpd %xmm2, %xmm0
           movupd %xmm0, ($2, $0, 8)
           addq $$2, $0
           addq $$4, $1
           cmpq $4, $0
           jl 1b"
              : "=&r"(k), "=&r"(a_idx)
              : "r"(dst), "r"(a), "r"(limit_i64)
              : "xmm0", "xmm1", "xmm2", "cc", "memory" : "volatile")
    end
    if vec_pairs < pairs
      SIMD::Scalar::Complex.magnitude_sq_f64(dst + vec_pairs, a + vec_pairs * 2, pairs - vec_pairs)
    end
  end
end
