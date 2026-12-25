# x86-64 complex kernels in SSE2/ (tiers 1–2, SSE2 and SSE41).
# Split from src/SIMD/backends/x86/complex.cr by tools/x86-backend-layout.cr.
# See "Backend Directory Layout" in docs/ARCHITECTURE.md.
module SIMD::X86::Complex
  # SSE3 (`addsubps`) runs only under `Auto` and explicit `SSE41` and above, gated
  # on `CPU.ssse3?` (SSE3 is a tier-2 feature, docs/PLAN.md D4); explicit `SSE2`
  # never runs it.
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

  # Baseline SSE2 (no SSE3 instructions; used by explicit Backend::SSE2 and non-SSSE3 CPUs).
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

  # SSE3 (`addsubpd`) runs only under `Auto` and explicit `SSE41` and above, gated
  # on `CPU.ssse3?` (SSE3 is a tier-2 feature, docs/PLAN.md D4); explicit `SSE2`
  # never runs it.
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

  # Baseline SSE2 (no SSE3 instructions).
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
