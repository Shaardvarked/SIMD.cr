# x86-64 linear algebra kernels in SSE2/ (tiers 1–2, SSE2 and SSE41).
# Split from src/SIMD/backends/x86/algebra/linear.cr by tools/x86-backend-layout.cr.
# See "Backend Directory Layout" in docs/ARCHITECTURE.md.
module SIMD::X86::Algebra::Linear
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
