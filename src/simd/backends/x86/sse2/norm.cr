# x86-64 norm kernels for the sse2 tier, moved unchanged from
# backends/x86/norm.cr by tools/x86_backend_layout.cr (see
# docs/ARCHITECTURE.md, "Backend Directory Layout").
module SIMD::X86::Norm
  def self.sum_f32_sse2(src : Pointer(Float32), len : Int32) : Float64
    vec_limit = (len & ~1).to_i64
    return 0.0_f64 if vec_limit == 0
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    idx = 0_i64
    wide = len >= NORM_SSE2_WIDE_MIN ? (len & ~7).to_i64 : 0_i64
    asm("xorq $0, $0
         xorpd %xmm0, %xmm0
         testq $4, $4
         jz 3f
         xorpd %xmm3, %xmm3
         xorpd %xmm4, %xmm4
         xorpd %xmm5, %xmm5
         .p2align 5
         4:
         movsd ($1, $0, 4), %xmm1
         cvtps2pd %xmm1, %xmm1
         addpd %xmm1, %xmm0
         movsd 8($1, $0, 4), %xmm1
         cvtps2pd %xmm1, %xmm1
         addpd %xmm1, %xmm3
         movsd 16($1, $0, 4), %xmm1
         cvtps2pd %xmm1, %xmm1
         addpd %xmm1, %xmm4
         movsd 24($1, $0, 4), %xmm1
         cvtps2pd %xmm1, %xmm1
         addpd %xmm1, %xmm5
         addq $$8, $0
         cmpq $4, $0
         jl 4b
         addpd %xmm4, %xmm0
         addpd %xmm5, %xmm3
         addpd %xmm3, %xmm0
         cmpq $2, $0
         jge 2f
         .p2align 5
         3:
         1:
         movsd ($1, $0, 4), %xmm1
         cvtps2pd %xmm1, %xmm1
         addpd %xmm1, %xmm0
         addq $$2, $0
         cmpq $2, $0
         jl 1b
         2:
         movapd %xmm0, %xmm1
         unpckhpd %xmm1, %xmm1
         addsd %xmm1, %xmm0
         movsd %xmm0, ($3)"
            : "=&r"(idx)
            : "r"(src), "r"(vec_limit), "r"(out_ptr), "r"(wide)
            : "xmm0", "xmm1", "xmm3", "xmm4", "xmm5", "cc", "memory" : "volatile")
    out_val
  end

  def self.sum_f64_sse2(src : Pointer(Float64), len : Int32) : Float64
    vec_limit = (len & ~1).to_i64
    return 0.0_f64 if vec_limit == 0
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    idx = 0_i64
    wide = len >= NORM_SSE2_WIDE_MIN ? (len & ~15).to_i64 : 0_i64
    asm("xorq $0, $0
         xorpd %xmm0, %xmm0
         testq $4, $4
         jz 3f
         xorpd %xmm3, %xmm3
         xorpd %xmm4, %xmm4
         xorpd %xmm5, %xmm5
         xorpd %xmm6, %xmm6
         xorpd %xmm7, %xmm7
         xorpd %xmm8, %xmm8
         xorpd %xmm9, %xmm9
         .p2align 5
         4:
         movupd ($1, $0, 8), %xmm1
         addpd %xmm1, %xmm0
         movupd 16($1, $0, 8), %xmm1
         addpd %xmm1, %xmm3
         movupd 32($1, $0, 8), %xmm1
         addpd %xmm1, %xmm4
         movupd 48($1, $0, 8), %xmm1
         addpd %xmm1, %xmm5
         movupd 64($1, $0, 8), %xmm1
         addpd %xmm1, %xmm6
         movupd 80($1, $0, 8), %xmm1
         addpd %xmm1, %xmm7
         movupd 96($1, $0, 8), %xmm1
         addpd %xmm1, %xmm8
         movupd 112($1, $0, 8), %xmm1
         addpd %xmm1, %xmm9
         addq $$16, $0
         cmpq $4, $0
         jl 4b
         addpd %xmm6, %xmm0
         addpd %xmm7, %xmm3
         addpd %xmm8, %xmm4
         addpd %xmm9, %xmm5
         addpd %xmm4, %xmm0
         addpd %xmm5, %xmm3
         addpd %xmm3, %xmm0
         cmpq $2, $0
         jge 2f
         .p2align 5
         3:
         1:
         movupd ($1, $0, 8), %xmm1
         addpd %xmm1, %xmm0
         addq $$2, $0
         cmpq $2, $0
         jl 1b
         2:
         movapd %xmm0, %xmm1
         unpckhpd %xmm1, %xmm1
         addsd %xmm1, %xmm0
         movsd %xmm0, ($3)"
            : "=&r"(idx)
            : "r"(src), "r"(vec_limit), "r"(out_ptr), "r"(wide)
            : "xmm0", "xmm1", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "cc", "memory" : "volatile")
    out_val
  end

  def self.sum_sq_f32_sse2(src : Pointer(Float32), len : Int32) : Float64
    vec_limit = (len & ~1).to_i64
    return 0.0_f64 if vec_limit == 0
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    idx = 0_i64
    wide = len >= NORM_SSE2_WIDE_MIN ? (len & ~7).to_i64 : 0_i64
    asm("xorq $0, $0
         xorpd %xmm0, %xmm0
         testq $4, $4
         jz 3f
         xorpd %xmm3, %xmm3
         xorpd %xmm4, %xmm4
         xorpd %xmm5, %xmm5
         .p2align 5
         4:
         movsd ($1, $0, 4), %xmm1
         cvtps2pd %xmm1, %xmm1
         mulpd %xmm1, %xmm1
         addpd %xmm1, %xmm0
         movsd 8($1, $0, 4), %xmm1
         cvtps2pd %xmm1, %xmm1
         mulpd %xmm1, %xmm1
         addpd %xmm1, %xmm3
         movsd 16($1, $0, 4), %xmm1
         cvtps2pd %xmm1, %xmm1
         mulpd %xmm1, %xmm1
         addpd %xmm1, %xmm4
         movsd 24($1, $0, 4), %xmm1
         cvtps2pd %xmm1, %xmm1
         mulpd %xmm1, %xmm1
         addpd %xmm1, %xmm5
         addq $$8, $0
         cmpq $4, $0
         jl 4b
         addpd %xmm4, %xmm0
         addpd %xmm5, %xmm3
         addpd %xmm3, %xmm0
         cmpq $2, $0
         jge 2f
         .p2align 5
         3:
         1:
         movsd ($1, $0, 4), %xmm1
         cvtps2pd %xmm1, %xmm1
         mulpd %xmm1, %xmm1
         addpd %xmm1, %xmm0
         addq $$2, $0
         cmpq $2, $0
         jl 1b
         2:
         movapd %xmm0, %xmm1
         unpckhpd %xmm1, %xmm1
         addsd %xmm1, %xmm0
         movsd %xmm0, ($3)"
            : "=&r"(idx)
            : "r"(src), "r"(vec_limit), "r"(out_ptr), "r"(wide)
            : "xmm0", "xmm1", "xmm3", "xmm4", "xmm5", "cc", "memory" : "volatile")
    out_val
  end

  def self.sum_sq_f64_sse2(src : Pointer(Float64), len : Int32) : Float64
    vec_limit = (len & ~1).to_i64
    return 0.0_f64 if vec_limit == 0
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    idx = 0_i64
    wide = len >= NORM_SSE2_WIDE_MIN ? (len & ~15).to_i64 : 0_i64
    asm("xorq $0, $0
         xorpd %xmm0, %xmm0
         testq $4, $4
         jz 3f
         xorpd %xmm3, %xmm3
         xorpd %xmm4, %xmm4
         xorpd %xmm5, %xmm5
         xorpd %xmm6, %xmm6
         xorpd %xmm7, %xmm7
         xorpd %xmm8, %xmm8
         xorpd %xmm9, %xmm9
         .p2align 5
         4:
         movupd ($1, $0, 8), %xmm1
         mulpd %xmm1, %xmm1
         addpd %xmm1, %xmm0
         movupd 16($1, $0, 8), %xmm1
         mulpd %xmm1, %xmm1
         addpd %xmm1, %xmm3
         movupd 32($1, $0, 8), %xmm1
         mulpd %xmm1, %xmm1
         addpd %xmm1, %xmm4
         movupd 48($1, $0, 8), %xmm1
         mulpd %xmm1, %xmm1
         addpd %xmm1, %xmm5
         movupd 64($1, $0, 8), %xmm1
         mulpd %xmm1, %xmm1
         addpd %xmm1, %xmm6
         movupd 80($1, $0, 8), %xmm1
         mulpd %xmm1, %xmm1
         addpd %xmm1, %xmm7
         movupd 96($1, $0, 8), %xmm1
         mulpd %xmm1, %xmm1
         addpd %xmm1, %xmm8
         movupd 112($1, $0, 8), %xmm1
         mulpd %xmm1, %xmm1
         addpd %xmm1, %xmm9
         addq $$16, $0
         cmpq $4, $0
         jl 4b
         addpd %xmm6, %xmm0
         addpd %xmm7, %xmm3
         addpd %xmm8, %xmm4
         addpd %xmm9, %xmm5
         addpd %xmm4, %xmm0
         addpd %xmm5, %xmm3
         addpd %xmm3, %xmm0
         cmpq $2, $0
         jge 2f
         .p2align 5
         3:
         1:
         movupd ($1, $0, 8), %xmm1
         mulpd %xmm1, %xmm1
         addpd %xmm1, %xmm0
         addq $$2, $0
         cmpq $2, $0
         jl 1b
         2:
         movapd %xmm0, %xmm1
         unpckhpd %xmm1, %xmm1
         addsd %xmm1, %xmm0
         movsd %xmm0, ($3)"
            : "=&r"(idx)
            : "r"(src), "r"(vec_limit), "r"(out_ptr), "r"(wide)
            : "xmm0", "xmm1", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "cc", "memory" : "volatile")
    out_val
  end

  def self.sum_centered_sq_f32_sse2(src : Pointer(Float32), len : Int32, mean : Float64) : Float64
    vec_limit = (len & ~1).to_i64
    return 0.0_f64 if vec_limit == 0
    m = mean
    m_ptr = pointerof(m)
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    idx = 0_i64
    wide = len >= NORM_SSE2_WIDE_MIN ? (len & ~7).to_i64 : 0_i64
    asm("xorq $0, $0
         xorpd %xmm0, %xmm0
         movsd ($3), %xmm2
         unpcklpd %xmm2, %xmm2
         testq $5, $5
         jz 3f
         xorpd %xmm3, %xmm3
         xorpd %xmm4, %xmm4
         xorpd %xmm5, %xmm5
         .p2align 5
         4:
         movsd ($1, $0, 4), %xmm1
         cvtps2pd %xmm1, %xmm1
         subpd %xmm2, %xmm1
         mulpd %xmm1, %xmm1
         addpd %xmm1, %xmm0
         movsd 8($1, $0, 4), %xmm1
         cvtps2pd %xmm1, %xmm1
         subpd %xmm2, %xmm1
         mulpd %xmm1, %xmm1
         addpd %xmm1, %xmm3
         movsd 16($1, $0, 4), %xmm1
         cvtps2pd %xmm1, %xmm1
         subpd %xmm2, %xmm1
         mulpd %xmm1, %xmm1
         addpd %xmm1, %xmm4
         movsd 24($1, $0, 4), %xmm1
         cvtps2pd %xmm1, %xmm1
         subpd %xmm2, %xmm1
         mulpd %xmm1, %xmm1
         addpd %xmm1, %xmm5
         addq $$8, $0
         cmpq $5, $0
         jl 4b
         addpd %xmm4, %xmm0
         addpd %xmm5, %xmm3
         addpd %xmm3, %xmm0
         cmpq $2, $0
         jge 2f
         .p2align 5
         3:
         1:
         movsd ($1, $0, 4), %xmm1
         cvtps2pd %xmm1, %xmm1
         subpd %xmm2, %xmm1
         mulpd %xmm1, %xmm1
         addpd %xmm1, %xmm0
         addq $$2, $0
         cmpq $2, $0
         jl 1b
         2:
         movapd %xmm0, %xmm1
         unpckhpd %xmm1, %xmm1
         addsd %xmm1, %xmm0
         movsd %xmm0, ($4)"
            : "=&r"(idx)
            : "r"(src), "r"(vec_limit), "r"(m_ptr), "r"(out_ptr), "r"(wide)
            : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "cc", "memory" : "volatile")
    out_val
  end

  def self.sum_centered_sq_f64_sse2(src : Pointer(Float64), len : Int32, mean : Float64) : Float64
    vec_limit = (len & ~1).to_i64
    return 0.0_f64 if vec_limit == 0
    m = mean
    m_ptr = pointerof(m)
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    idx = 0_i64
    wide = len >= NORM_SSE2_WIDE_MIN ? (len & ~15).to_i64 : 0_i64
    asm("xorq $0, $0
         xorpd %xmm0, %xmm0
         movsd ($3), %xmm2
         unpcklpd %xmm2, %xmm2
         testq $5, $5
         jz 3f
         xorpd %xmm3, %xmm3
         xorpd %xmm4, %xmm4
         xorpd %xmm5, %xmm5
         xorpd %xmm6, %xmm6
         xorpd %xmm7, %xmm7
         xorpd %xmm8, %xmm8
         xorpd %xmm9, %xmm9
         .p2align 5
         4:
         movupd ($1, $0, 8), %xmm1
         subpd %xmm2, %xmm1
         mulpd %xmm1, %xmm1
         addpd %xmm1, %xmm0
         movupd 16($1, $0, 8), %xmm1
         subpd %xmm2, %xmm1
         mulpd %xmm1, %xmm1
         addpd %xmm1, %xmm3
         movupd 32($1, $0, 8), %xmm1
         subpd %xmm2, %xmm1
         mulpd %xmm1, %xmm1
         addpd %xmm1, %xmm4
         movupd 48($1, $0, 8), %xmm1
         subpd %xmm2, %xmm1
         mulpd %xmm1, %xmm1
         addpd %xmm1, %xmm5
         movupd 64($1, $0, 8), %xmm1
         subpd %xmm2, %xmm1
         mulpd %xmm1, %xmm1
         addpd %xmm1, %xmm6
         movupd 80($1, $0, 8), %xmm1
         subpd %xmm2, %xmm1
         mulpd %xmm1, %xmm1
         addpd %xmm1, %xmm7
         movupd 96($1, $0, 8), %xmm1
         subpd %xmm2, %xmm1
         mulpd %xmm1, %xmm1
         addpd %xmm1, %xmm8
         movupd 112($1, $0, 8), %xmm1
         subpd %xmm2, %xmm1
         mulpd %xmm1, %xmm1
         addpd %xmm1, %xmm9
         addq $$16, $0
         cmpq $5, $0
         jl 4b
         addpd %xmm6, %xmm0
         addpd %xmm7, %xmm3
         addpd %xmm8, %xmm4
         addpd %xmm9, %xmm5
         addpd %xmm4, %xmm0
         addpd %xmm5, %xmm3
         addpd %xmm3, %xmm0
         cmpq $2, $0
         jge 2f
         .p2align 5
         3:
         1:
         movupd ($1, $0, 8), %xmm1
         subpd %xmm2, %xmm1
         mulpd %xmm1, %xmm1
         addpd %xmm1, %xmm0
         addq $$2, $0
         cmpq $2, $0
         jl 1b
         2:
         movapd %xmm0, %xmm1
         unpckhpd %xmm1, %xmm1
         addsd %xmm1, %xmm0
         movsd %xmm0, ($4)"
            : "=&r"(idx)
            : "r"(src), "r"(vec_limit), "r"(m_ptr), "r"(out_ptr), "r"(wide)
            : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "cc", "memory" : "volatile")
    out_val
  end

  def self.rmsnorm_scale_f32_sse2(dst : Pointer(Float32), src : Pointer(Float32), len : Int32, inv_rms : Float64) : Int32
    vec_limit = (len & ~1).to_i64
    return 0 if vec_limit == 0
    sc = inv_rms
    sc_ptr = pointerof(sc)
    idx = 0_i64
    asm("xorq $0, $0
         movsd ($4), %xmm1
         unpcklpd %xmm1, %xmm1
         1:
         movsd ($2, $0, 4), %xmm0
         cvtps2pd %xmm0, %xmm0
         mulpd %xmm1, %xmm0
         cvtpd2ps %xmm0, %xmm0
         movsd %xmm0, ($1, $0, 4)
         addq $$2, $0
         cmpq $3, $0
         jl 1b"
            : "=&r"(idx)
            : "r"(dst), "r"(src), "r"(vec_limit), "r"(sc_ptr)
            : "xmm0", "xmm1", "cc", "memory" : "volatile")
    vec_limit.to_i32
  end

  def self.rmsnorm_scale_w_f32_sse2(dst : Pointer(Float32), src : Pointer(Float32), weight : Pointer(Float32), len : Int32, inv_rms : Float64) : Int32
    vec_limit = (len & ~1).to_i64
    return 0 if vec_limit == 0
    sc = inv_rms
    sc_ptr = pointerof(sc)
    idx = 0_i64
    asm("xorq $0, $0
         movsd ($5), %xmm1
         unpcklpd %xmm1, %xmm1
         1:
         movsd ($2, $0, 4), %xmm0
         cvtps2pd %xmm0, %xmm0
         mulpd %xmm1, %xmm0
         cvtpd2ps %xmm0, %xmm0
         movsd ($3, $0, 4), %xmm2
         mulps %xmm2, %xmm0
         movsd %xmm0, ($1, $0, 4)
         addq $$2, $0
         cmpq $4, $0
         jl 1b"
            : "=&r"(idx)
            : "r"(dst), "r"(src), "r"(weight), "r"(vec_limit), "r"(sc_ptr)
            : "xmm0", "xmm1", "xmm2", "cc", "memory" : "volatile")
    vec_limit.to_i32
  end

  def self.rmsnorm_scale_f64_sse2(dst : Pointer(Float64), src : Pointer(Float64), len : Int32, inv_rms : Float64) : Int32
    vec_limit = (len & ~1).to_i64
    return 0 if vec_limit == 0
    sc = inv_rms
    sc_ptr = pointerof(sc)
    idx = 0_i64
    asm("xorq $0, $0
         movsd ($4), %xmm1
         unpcklpd %xmm1, %xmm1
         1:
         movupd ($2, $0, 8), %xmm0
         mulpd %xmm1, %xmm0
         movupd %xmm0, ($1, $0, 8)
         addq $$2, $0
         cmpq $3, $0
         jl 1b"
            : "=&r"(idx)
            : "r"(dst), "r"(src), "r"(vec_limit), "r"(sc_ptr)
            : "xmm0", "xmm1", "cc", "memory" : "volatile")
    vec_limit.to_i32
  end

  def self.rmsnorm_scale_w_f64_sse2(dst : Pointer(Float64), src : Pointer(Float64), weight : Pointer(Float64), len : Int32, inv_rms : Float64) : Int32
    vec_limit = (len & ~1).to_i64
    return 0 if vec_limit == 0
    sc = inv_rms
    sc_ptr = pointerof(sc)
    idx = 0_i64
    asm("xorq $0, $0
         movsd ($5), %xmm1
         unpcklpd %xmm1, %xmm1
         1:
         movupd ($2, $0, 8), %xmm0
         mulpd %xmm1, %xmm0
         movupd ($3, $0, 8), %xmm2
         mulpd %xmm2, %xmm0
         movupd %xmm0, ($1, $0, 8)
         addq $$2, $0
         cmpq $4, $0
         jl 1b"
            : "=&r"(idx)
            : "r"(dst), "r"(src), "r"(weight), "r"(vec_limit), "r"(sc_ptr)
            : "xmm0", "xmm1", "xmm2", "cc", "memory" : "volatile")
    vec_limit.to_i32
  end

  def self.layernorm_affine_f32_sse2(dst : Pointer(Float32), src : Pointer(Float32), len : Int32, mean : Float64, inv_std : Float64) : Int32
    vec_limit = (len & ~1).to_i64
    return 0 if vec_limit == 0
    m = mean
    s = inv_std
    m_ptr = pointerof(m)
    s_ptr = pointerof(s)
    idx = 0_i64
    asm("xorq $0, $0
         movsd ($4), %xmm1
         unpcklpd %xmm1, %xmm1
         movsd ($5), %xmm2
         unpcklpd %xmm2, %xmm2
         1:
         movsd ($2, $0, 4), %xmm0
         cvtps2pd %xmm0, %xmm0
         subpd %xmm1, %xmm0
         mulpd %xmm2, %xmm0
         cvtpd2ps %xmm0, %xmm0
         movsd %xmm0, ($1, $0, 4)
         addq $$2, $0
         cmpq $3, $0
         jl 1b"
            : "=&r"(idx)
            : "r"(dst), "r"(src), "r"(vec_limit), "r"(m_ptr), "r"(s_ptr)
            : "xmm0", "xmm1", "xmm2", "cc", "memory" : "volatile")
    vec_limit.to_i32
  end

  def self.layernorm_affine_w_f32_sse2(dst : Pointer(Float32), src : Pointer(Float32), weight : Pointer(Float32), len : Int32, mean : Float64, inv_std : Float64) : Int32
    vec_limit = (len & ~1).to_i64
    return 0 if vec_limit == 0
    m = mean
    s = inv_std
    m_ptr = pointerof(m)
    s_ptr = pointerof(s)
    idx = 0_i64
    asm("xorq $0, $0
         movsd ($5), %xmm1
         unpcklpd %xmm1, %xmm1
         movsd ($6), %xmm2
         unpcklpd %xmm2, %xmm2
         1:
         movsd ($2, $0, 4), %xmm0
         cvtps2pd %xmm0, %xmm0
         subpd %xmm1, %xmm0
         mulpd %xmm2, %xmm0
         cvtpd2ps %xmm0, %xmm0
         movsd ($3, $0, 4), %xmm3
         mulps %xmm3, %xmm0
         movsd %xmm0, ($1, $0, 4)
         addq $$2, $0
         cmpq $4, $0
         jl 1b"
            : "=&r"(idx)
            : "r"(dst), "r"(src), "r"(weight), "r"(vec_limit), "r"(m_ptr), "r"(s_ptr)
            : "xmm0", "xmm1", "xmm2", "xmm3", "cc", "memory" : "volatile")
    vec_limit.to_i32
  end

  def self.layernorm_affine_b_f32_sse2(dst : Pointer(Float32), src : Pointer(Float32), bias : Pointer(Float32), len : Int32, mean : Float64, inv_std : Float64) : Int32
    vec_limit = (len & ~1).to_i64
    return 0 if vec_limit == 0
    m = mean
    s = inv_std
    m_ptr = pointerof(m)
    s_ptr = pointerof(s)
    idx = 0_i64
    asm("xorq $0, $0
         movsd ($5), %xmm1
         unpcklpd %xmm1, %xmm1
         movsd ($6), %xmm2
         unpcklpd %xmm2, %xmm2
         1:
         movsd ($2, $0, 4), %xmm0
         cvtps2pd %xmm0, %xmm0
         subpd %xmm1, %xmm0
         mulpd %xmm2, %xmm0
         cvtpd2ps %xmm0, %xmm0
         movsd ($3, $0, 4), %xmm3
         addps %xmm3, %xmm0
         movsd %xmm0, ($1, $0, 4)
         addq $$2, $0
         cmpq $4, $0
         jl 1b"
            : "=&r"(idx)
            : "r"(dst), "r"(src), "r"(bias), "r"(vec_limit), "r"(m_ptr), "r"(s_ptr)
            : "xmm0", "xmm1", "xmm2", "xmm3", "cc", "memory" : "volatile")
    vec_limit.to_i32
  end

  def self.layernorm_affine_wb_f32_sse2(dst : Pointer(Float32), src : Pointer(Float32), weight : Pointer(Float32), bias : Pointer(Float32), len : Int32, mean : Float64, inv_std : Float64) : Int32
    vec_limit = (len & ~1).to_i64
    return 0 if vec_limit == 0
    params = StaticArray[mean, inv_std]
    p_ptr = params.to_unsafe
    idx = 0_i64
    asm("xorq $0, $0
         movsd ($6), %xmm1
         unpcklpd %xmm1, %xmm1
         movsd 8($6), %xmm2
         unpcklpd %xmm2, %xmm2
         1:
         movsd ($2, $0, 4), %xmm0
         cvtps2pd %xmm0, %xmm0
         subpd %xmm1, %xmm0
         mulpd %xmm2, %xmm0
         cvtpd2ps %xmm0, %xmm0
         movsd ($3, $0, 4), %xmm3
         mulps %xmm3, %xmm0
         movsd ($4, $0, 4), %xmm4
         addps %xmm4, %xmm0
         movsd %xmm0, ($1, $0, 4)
         addq $$2, $0
         cmpq $5, $0
         jl 1b"
            : "=&r"(idx)
            : "r"(dst), "r"(src), "r"(weight), "r"(bias), "r"(vec_limit), "r"(p_ptr)
            : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "cc", "memory" : "volatile")
    vec_limit.to_i32
  end

  def self.layernorm_affine_f64_sse2(dst : Pointer(Float64), src : Pointer(Float64), len : Int32, mean : Float64, inv_std : Float64) : Int32
    vec_limit = (len & ~1).to_i64
    return 0 if vec_limit == 0
    m = mean
    s = inv_std
    m_ptr = pointerof(m)
    s_ptr = pointerof(s)
    idx = 0_i64
    asm("xorq $0, $0
         movsd ($4), %xmm1
         unpcklpd %xmm1, %xmm1
         movsd ($5), %xmm2
         unpcklpd %xmm2, %xmm2
         1:
         movupd ($2, $0, 8), %xmm0
         subpd %xmm1, %xmm0
         mulpd %xmm2, %xmm0
         movupd %xmm0, ($1, $0, 8)
         addq $$2, $0
         cmpq $3, $0
         jl 1b"
            : "=&r"(idx)
            : "r"(dst), "r"(src), "r"(vec_limit), "r"(m_ptr), "r"(s_ptr)
            : "xmm0", "xmm1", "xmm2", "cc", "memory" : "volatile")
    vec_limit.to_i32
  end

  def self.layernorm_affine_w_f64_sse2(dst : Pointer(Float64), src : Pointer(Float64), weight : Pointer(Float64), len : Int32, mean : Float64, inv_std : Float64) : Int32
    vec_limit = (len & ~1).to_i64
    return 0 if vec_limit == 0
    m = mean
    s = inv_std
    m_ptr = pointerof(m)
    s_ptr = pointerof(s)
    idx = 0_i64
    asm("xorq $0, $0
         movsd ($5), %xmm1
         unpcklpd %xmm1, %xmm1
         movsd ($6), %xmm2
         unpcklpd %xmm2, %xmm2
         1:
         movupd ($2, $0, 8), %xmm0
         subpd %xmm1, %xmm0
         mulpd %xmm2, %xmm0
         movupd ($3, $0, 8), %xmm3
         mulpd %xmm3, %xmm0
         movupd %xmm0, ($1, $0, 8)
         addq $$2, $0
         cmpq $4, $0
         jl 1b"
            : "=&r"(idx)
            : "r"(dst), "r"(src), "r"(weight), "r"(vec_limit), "r"(m_ptr), "r"(s_ptr)
            : "xmm0", "xmm1", "xmm2", "xmm3", "cc", "memory" : "volatile")
    vec_limit.to_i32
  end

  def self.layernorm_affine_b_f64_sse2(dst : Pointer(Float64), src : Pointer(Float64), bias : Pointer(Float64), len : Int32, mean : Float64, inv_std : Float64) : Int32
    vec_limit = (len & ~1).to_i64
    return 0 if vec_limit == 0
    m = mean
    s = inv_std
    m_ptr = pointerof(m)
    s_ptr = pointerof(s)
    idx = 0_i64
    asm("xorq $0, $0
         movsd ($5), %xmm1
         unpcklpd %xmm1, %xmm1
         movsd ($6), %xmm2
         unpcklpd %xmm2, %xmm2
         1:
         movupd ($2, $0, 8), %xmm0
         subpd %xmm1, %xmm0
         mulpd %xmm2, %xmm0
         movupd ($3, $0, 8), %xmm3
         addpd %xmm3, %xmm0
         movupd %xmm0, ($1, $0, 8)
         addq $$2, $0
         cmpq $4, $0
         jl 1b"
            : "=&r"(idx)
            : "r"(dst), "r"(src), "r"(bias), "r"(vec_limit), "r"(m_ptr), "r"(s_ptr)
            : "xmm0", "xmm1", "xmm2", "xmm3", "cc", "memory" : "volatile")
    vec_limit.to_i32
  end

  def self.layernorm_affine_wb_f64_sse2(dst : Pointer(Float64), src : Pointer(Float64), weight : Pointer(Float64), bias : Pointer(Float64), len : Int32, mean : Float64, inv_std : Float64) : Int32
    vec_limit = (len & ~1).to_i64
    return 0 if vec_limit == 0
    params = StaticArray[mean, inv_std]
    p_ptr = params.to_unsafe
    idx = 0_i64
    asm("xorq $0, $0
         movsd ($6), %xmm1
         unpcklpd %xmm1, %xmm1
         movsd 8($6), %xmm2
         unpcklpd %xmm2, %xmm2
         1:
         movupd ($2, $0, 8), %xmm0
         subpd %xmm1, %xmm0
         mulpd %xmm2, %xmm0
         movupd ($3, $0, 8), %xmm3
         mulpd %xmm3, %xmm0
         movupd ($4, $0, 8), %xmm4
         addpd %xmm4, %xmm0
         movupd %xmm0, ($1, $0, 8)
         addq $$2, $0
         cmpq $5, $0
         jl 1b"
            : "=&r"(idx)
            : "r"(dst), "r"(src), "r"(weight), "r"(bias), "r"(vec_limit), "r"(p_ptr)
            : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "cc", "memory" : "volatile")
    vec_limit.to_i32
  end
end
