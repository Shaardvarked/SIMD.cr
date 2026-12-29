# x86-64 quantization kernels in SSE2/ (tiers 1–2, SSE2 and SSE41).
# Split from src/SIMD/backends/x86/quantization.cr by tools/x86-backend-layout.cr.
# See "Backend Directory Layout" in docs/ARCHITECTURE.md.
module SIMD::X86::Quantization
  def self.dot_u8_i8_sse2(a : Pointer(UInt8), b : Pointer(Int8), len : Int32) : Tuple(Int32, Int32)
    vec_limit = (len & ~7).to_i64
    return {0_i32, 0} if vec_limit == 0
    out_val = 0_i32
    out_ptr = pointerof(out_val)
    idx = 0_i64
    asm("xorq $0, $0
         pxor %xmm0, %xmm0
         pxor %xmm7, %xmm7
         1:
         movq ($1, $0, 1), %xmm1
         punpcklbw %xmm7, %xmm1
         movq ($2, $0, 1), %xmm2
         punpcklbw %xmm2, %xmm2
         psraw $$8, %xmm2
         pmaddwd %xmm2, %xmm1
         paddd %xmm1, %xmm0
         addq $$8, $0
         cmpq $3, $0
         jl 1b
         pshufd $$0x4E, %xmm0, %xmm1
         paddd %xmm1, %xmm0
         pshufd $$0xB1, %xmm0, %xmm1
         paddd %xmm1, %xmm0
         movd %xmm0, ($4)"
            : "=&r"(idx)
            : "r"(a), "r"(b), "r"(vec_limit), "r"(out_ptr)
            : "xmm0", "xmm1", "xmm2", "xmm7", "cc", "memory" : "volatile")
    {out_val, vec_limit.to_i32}
  end

  def self.dot_i8_i8_sse2(a : Pointer(Int8), b : Pointer(Int8), len : Int32) : Tuple(Int32, Int32)
    vec_limit = (len & ~7).to_i64
    return {0_i32, 0} if vec_limit == 0
    out_val = 0_i32
    out_ptr = pointerof(out_val)
    idx = 0_i64
    asm("xorq $0, $0
         pxor %xmm0, %xmm0
         1:
         movq ($1, $0, 1), %xmm1
         punpcklbw %xmm1, %xmm1
         psraw $$8, %xmm1
         movq ($2, $0, 1), %xmm2
         punpcklbw %xmm2, %xmm2
         psraw $$8, %xmm2
         pmaddwd %xmm2, %xmm1
         paddd %xmm1, %xmm0
         addq $$8, $0
         cmpq $3, $0
         jl 1b
         pshufd $$0x4E, %xmm0, %xmm1
         paddd %xmm1, %xmm0
         pshufd $$0xB1, %xmm0, %xmm1
         paddd %xmm1, %xmm0
         movd %xmm0, ($4)"
            : "=&r"(idx)
            : "r"(a), "r"(b), "r"(vec_limit), "r"(out_ptr)
            : "xmm0", "xmm1", "xmm2", "cc", "memory" : "volatile")
    {out_val, vec_limit.to_i32}
  end

  def self.max_abs_bits_f32_sse2(src : Pointer(Float32), len : Int32) : Tuple(UInt32, Int32)
    vec_limit = (len & ~3).to_i64
    return {0_u32, 0} if vec_limit == 0
    mask = 0x7FFF_FFFF_u32
    mask_ptr = pointerof(mask)
    out_val = 0_u32
    out_ptr = pointerof(out_val)
    idx = 0_i64
    asm("xorq $0, $0
         movd ($3), %xmm7
         pshufd $$0, %xmm7, %xmm7
         pxor %xmm0, %xmm0
         1:
         movups ($1, $0, 4), %xmm1
         pand %xmm7, %xmm1
         movdqa %xmm1, %xmm2
         pcmpgtd %xmm0, %xmm2
         pand %xmm2, %xmm1
         pandn %xmm0, %xmm2
         por %xmm1, %xmm2
         movdqa %xmm2, %xmm0
         addq $$4, $0
         cmpq $2, $0
         jl 1b
         pshufd $$0x4E, %xmm0, %xmm1
         movdqa %xmm1, %xmm2
         pcmpgtd %xmm0, %xmm2
         pand %xmm2, %xmm1
         pandn %xmm0, %xmm2
         por %xmm1, %xmm2
         movdqa %xmm2, %xmm0
         pshufd $$0xB1, %xmm0, %xmm1
         movdqa %xmm1, %xmm2
         pcmpgtd %xmm0, %xmm2
         pand %xmm2, %xmm1
         pandn %xmm0, %xmm2
         por %xmm1, %xmm2
         movd %xmm2, ($4)"
            : "=&r"(idx)
            : "r"(src), "r"(vec_limit), "r"(mask_ptr), "r"(out_ptr)
            : "xmm0", "xmm1", "xmm2", "xmm7", "cc", "memory" : "volatile")
    {out_val, vec_limit.to_i32}
  end

  def self.quantize_sym_f32_to_i8_sse2(dst : Pointer(Int8), src : Pointer(Float32), inv_scale : Float32, len : Int32) : Int32
    vec_limit = (len & ~15).to_i64
    return 0 if vec_limit == 0
    inv_s = inv_scale
    lo = -127.0_f32
    hi = 127.0_f32
    inv_s_ptr = pointerof(inv_s)
    lo_ptr = pointerof(lo)
    hi_ptr = pointerof(hi)
    idx = 0_i64
    asm("xorq $0, $0
         movss ($4), %xmm5
         shufps $$0, %xmm5, %xmm5
         movss ($5), %xmm6
         shufps $$0, %xmm6, %xmm6
         movss ($6), %xmm7
         shufps $$0, %xmm7, %xmm7
         1:
         movups ($2, $0, 4), %xmm0
         mulps %xmm5, %xmm0
         maxps %xmm6, %xmm0
         minps %xmm7, %xmm0
         cvtps2dq %xmm0, %xmm0
         movups 16($2, $0, 4), %xmm1
         mulps %xmm5, %xmm1
         maxps %xmm6, %xmm1
         minps %xmm7, %xmm1
         cvtps2dq %xmm1, %xmm1
         packssdw %xmm1, %xmm0
         movups 32($2, $0, 4), %xmm2
         mulps %xmm5, %xmm2
         maxps %xmm6, %xmm2
         minps %xmm7, %xmm2
         cvtps2dq %xmm2, %xmm2
         movups 48($2, $0, 4), %xmm3
         mulps %xmm5, %xmm3
         maxps %xmm6, %xmm3
         minps %xmm7, %xmm3
         cvtps2dq %xmm3, %xmm3
         packssdw %xmm3, %xmm2
         packsswb %xmm2, %xmm0
         movdqu %xmm0, ($1, $0, 1)
         addq $$16, $0
         cmpq $3, $0
         jl 1b"
            : "=&r"(idx)
            : "r"(dst), "r"(src), "r"(vec_limit), "r"(inv_s_ptr), "r"(lo_ptr), "r"(hi_ptr)
            : "xmm0", "xmm1", "xmm2", "xmm3", "xmm5", "xmm6", "xmm7", "cc", "memory" : "volatile")
    vec_limit.to_i32
  end

  def self.dequantize_sym_i8_to_f32_sse2(dst : Pointer(Float32), src : Pointer(Int8), scale : Float32, len : Int32) : Int32
    vec_limit = (len & ~3).to_i64
    return 0 if vec_limit == 0
    s = scale
    s_ptr = pointerof(s)
    idx = 0_i64
    asm("xorq $0, $0
         movss ($4), %xmm0
         shufps $$0, %xmm0, %xmm0
         1:
         movd ($2, $0, 1), %xmm1
         punpcklbw %xmm1, %xmm1
         punpcklwd %xmm1, %xmm1
         psrad $$24, %xmm1
         cvtdq2ps %xmm1, %xmm1
         mulps %xmm0, %xmm1
         movups %xmm1, ($1, $0, 4)
         addq $$4, $0
         cmpq $3, $0
         jl 1b"
            : "=&r"(idx)
            : "r"(dst), "r"(src), "r"(vec_limit), "r"(s_ptr)
            : "xmm0", "xmm1", "cc", "memory" : "volatile")
    vec_limit.to_i32
  end

  def self.gemv4_u8_i8_sse2(
    a0 : Pointer(UInt8),
    a1 : Pointer(UInt8),
    a2 : Pointer(UInt8),
    a3 : Pointer(UInt8),
    x : Pointer(Int8),
    vec_limit : Int64,
    out_ptr : Pointer(Int32),
  ) : Nil
    return if vec_limit == 0
    idx = 0_i64
    asm("xorq $0, $0
         pxor %xmm0, %xmm0
         pxor %xmm1, %xmm1
         pxor %xmm2, %xmm2
         pxor %xmm3, %xmm3
         pxor %xmm7, %xmm7
         1:
         movq ($5, $0, 1), %xmm4
         punpcklbw %xmm4, %xmm4
         psraw $$8, %xmm4
         movq ($1, $0, 1), %xmm5
         punpcklbw %xmm7, %xmm5
         pmaddwd %xmm4, %xmm5
         paddd %xmm5, %xmm0
         movq ($2, $0, 1), %xmm5
         punpcklbw %xmm7, %xmm5
         pmaddwd %xmm4, %xmm5
         paddd %xmm5, %xmm1
         movq ($3, $0, 1), %xmm5
         punpcklbw %xmm7, %xmm5
         pmaddwd %xmm4, %xmm5
         paddd %xmm5, %xmm2
         movq ($4, $0, 1), %xmm5
         punpcklbw %xmm7, %xmm5
         pmaddwd %xmm4, %xmm5
         paddd %xmm5, %xmm3
         addq $$8, $0
         cmpq $6, $0
         jl 1b
         pshufd $$0x4E, %xmm0, %xmm5
         paddd %xmm5, %xmm0
         pshufd $$0xB1, %xmm0, %xmm5
         paddd %xmm5, %xmm0
         movd %xmm0, 0($7)
         pshufd $$0x4E, %xmm1, %xmm5
         paddd %xmm5, %xmm1
         pshufd $$0xB1, %xmm1, %xmm5
         paddd %xmm5, %xmm1
         movd %xmm1, 4($7)
         pshufd $$0x4E, %xmm2, %xmm5
         paddd %xmm5, %xmm2
         pshufd $$0xB1, %xmm2, %xmm5
         paddd %xmm5, %xmm2
         movd %xmm2, 8($7)
         pshufd $$0x4E, %xmm3, %xmm5
         paddd %xmm5, %xmm3
         pshufd $$0xB1, %xmm3, %xmm5
         paddd %xmm5, %xmm3
         movd %xmm3, 12($7)"
            : "=&r"(idx)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(x), "r"(vec_limit), "r"(out_ptr)
            : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm7", "cc", "memory" : "volatile")
  end
end
