# x86-64 quantization kernels in AVX2/.
# Split from src/SIMD/backends/x86/quantization.cr by tools/x86-backend-layout.cr.
# See "Backend Directory Layout" in docs/ARCHITECTURE.md.
module SIMD::X86::Quantization
  @[TargetFeature("+avx2,+avxvnni")]
  def self.dot_u8_i8_avx_vnni(a : Pointer(UInt8), b : Pointer(Int8), len : Int32) : Tuple(Int32, Int32)
    vec_limit32 = (len & ~31).to_i64
    return {0_i32, 0} if vec_limit32 == 0
    vec_limit64 = (len & ~63).to_i64
    out_val = 0_i32
    out_ptr = pointerof(out_val)
    idx = 0_i64
    wide = len >= VNNI_YMM_U8_WIDE_MIN ? (len & ~255).to_i64 : 0_i64
    asm("xorq $0, $0
         vpxor %ymm0, %ymm0, %ymm0
         vpxor %ymm1, %ymm1, %ymm1
         cmpq $6, $0
         jge 5f
         vpxor %ymm6, %ymm6, %ymm6
         vpxor %ymm7, %ymm7, %ymm7
         vpxor %ymm8, %ymm8, %ymm8
         vpxor %ymm9, %ymm9, %ymm9
         vpxor %ymm10, %ymm10, %ymm10
         vpxor %ymm11, %ymm11, %ymm11
         6:
         vmovdqu ($1, $0, 1), %ymm2
         vmovdqu 32($1, $0, 1), %ymm3
         {vex} vpdpbusd ($2, $0, 1), %ymm2, %ymm0
         {vex} vpdpbusd 32($2, $0, 1), %ymm3, %ymm1
         vmovdqu 64($1, $0, 1), %ymm2
         vmovdqu 96($1, $0, 1), %ymm3
         {vex} vpdpbusd 64($2, $0, 1), %ymm2, %ymm6
         {vex} vpdpbusd 96($2, $0, 1), %ymm3, %ymm7
         vmovdqu 128($1, $0, 1), %ymm2
         vmovdqu 160($1, $0, 1), %ymm3
         {vex} vpdpbusd 128($2, $0, 1), %ymm2, %ymm8
         {vex} vpdpbusd 160($2, $0, 1), %ymm3, %ymm9
         vmovdqu 192($1, $0, 1), %ymm2
         vmovdqu 224($1, $0, 1), %ymm3
         {vex} vpdpbusd 192($2, $0, 1), %ymm2, %ymm10
         {vex} vpdpbusd 224($2, $0, 1), %ymm3, %ymm11
         addq $$256, $0
         cmpq $6, $0
         jl 6b
         vpaddd %ymm6, %ymm0, %ymm0
         vpaddd %ymm7, %ymm1, %ymm1
         vpaddd %ymm8, %ymm0, %ymm0
         vpaddd %ymm9, %ymm1, %ymm1
         vpaddd %ymm10, %ymm0, %ymm0
         vpaddd %ymm11, %ymm1, %ymm1
         5:
         cmpq $3, $0
         jge 2f
         1:
         vmovdqu ($1, $0, 1), %ymm2
         vmovdqu 32($1, $0, 1), %ymm3
         {vex} vpdpbusd ($2, $0, 1), %ymm2, %ymm0
         {vex} vpdpbusd 32($2, $0, 1), %ymm3, %ymm1
         addq $$64, $0
         cmpq $3, $0
         jl 1b
         2:
         vpaddd %ymm1, %ymm0, %ymm0
         cmpq $4, $0
         jge 3f
         vmovdqu ($1, $0, 1), %ymm2
         {vex} vpdpbusd ($2, $0, 1), %ymm2, %ymm0
         3:
         vextracti128 $$1, %ymm0, %xmm1
         vpaddd %xmm1, %xmm0, %xmm0
         vpshufd $$0x4E, %xmm0, %xmm1
         vpaddd %xmm1, %xmm0, %xmm0
         vpshufd $$0xB1, %xmm0, %xmm1
         vpaddd %xmm1, %xmm0, %xmm0
         vmovd %xmm0, ($5)
         vzeroupper"
            : "=&r"(idx)
            : "r"(a), "r"(b), "r"(vec_limit64), "r"(vec_limit32), "r"(out_ptr), "r"(wide)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
    {out_val, vec_limit32.to_i32}
  end

  @[TargetFeature("+avx2")]
  def self.dot_u8_i8_avx2(a : Pointer(UInt8), b : Pointer(Int8), len : Int32) : Tuple(Int32, Int32)
    vec_limit16 = (len & ~15).to_i64
    return {0_i32, 0} if vec_limit16 == 0
    vec_limit32 = (len & ~31).to_i64
    out_val = 0_i32
    out_ptr = pointerof(out_val)
    idx = 0_i64
    asm("xorq $0, $0
         vpxor %ymm0, %ymm0, %ymm0
         vpxor %ymm1, %ymm1, %ymm1
         cmpq $3, $0
         jge 2f
         1:
         vpmovzxbw ($1, $0, 1), %ymm2
         vpmovsxbw ($2, $0, 1), %ymm3
         vpmaddwd %ymm3, %ymm2, %ymm2
         vpaddd %ymm2, %ymm0, %ymm0
         vpmovzxbw 16($1, $0, 1), %ymm4
         vpmovsxbw 16($2, $0, 1), %ymm5
         vpmaddwd %ymm5, %ymm4, %ymm4
         vpaddd %ymm4, %ymm1, %ymm1
         addq $$32, $0
         cmpq $3, $0
         jl 1b
         2:
         vpaddd %ymm1, %ymm0, %ymm0
         cmpq $4, $0
         jge 3f
         vpmovzxbw ($1, $0, 1), %ymm2
         vpmovsxbw ($2, $0, 1), %ymm3
         vpmaddwd %ymm3, %ymm2, %ymm2
         vpaddd %ymm2, %ymm0, %ymm0
         3:
         vextracti128 $$1, %ymm0, %xmm1
         vpaddd %xmm1, %xmm0, %xmm0
         vpshufd $$0x4E, %xmm0, %xmm1
         vpaddd %xmm1, %xmm0, %xmm0
         vpshufd $$0xB1, %xmm0, %xmm1
         vpaddd %xmm1, %xmm0, %xmm0
         vmovd %xmm0, ($5)
         vzeroupper"
            : "=&r"(idx)
            : "r"(a), "r"(b), "r"(vec_limit32), "r"(vec_limit16), "r"(out_ptr)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
    {out_val, vec_limit16.to_i32}
  end

  @[TargetFeature("+avx2,+avxvnni")]
  def self.dot_i8_i8_avx_vnni(a : Pointer(Int8), b : Pointer(Int8), len : Int32) : Tuple(Int32, Int32)
    vec_limit32 = (len & ~31).to_i64
    return {0_i32, 0} if vec_limit32 == 0
    vec_limit64 = (len & ~63).to_i64
    bias = 0x8080_8080_u32
    bias_ptr = pointerof(bias)
    out_val = 0_i32
    out_ptr = pointerof(out_val)
    idx = 0_i64
    wide = len >= VNNI_YMM_I8_WIDE_MIN ? (len & ~127).to_i64 : 0_i64
    asm("xorq $0, $0
         vpbroadcastd ($6), %ymm7
         vpxor %ymm0, %ymm0, %ymm0
         vpxor %ymm1, %ymm1, %ymm1
         vpxor %ymm2, %ymm2, %ymm2
         vpxor %ymm3, %ymm3, %ymm3
         cmpq $7, $0
         jge 5f
         vpxor %ymm6, %ymm6, %ymm6
         vpxor %ymm8, %ymm8, %ymm8
         vpxor %ymm9, %ymm9, %ymm9
         vpxor %ymm10, %ymm10, %ymm10
         6:
         vmovdqu ($1, $0, 1), %ymm4
         vmovdqu ($2, $0, 1), %ymm5
         vpxor %ymm7, %ymm4, %ymm4
         {vex} vpdpbusd %ymm5, %ymm4, %ymm0
         {vex} vpdpbusd %ymm5, %ymm7, %ymm2
         vmovdqu 32($1, $0, 1), %ymm4
         vmovdqu 32($2, $0, 1), %ymm5
         vpxor %ymm7, %ymm4, %ymm4
         {vex} vpdpbusd %ymm5, %ymm4, %ymm1
         {vex} vpdpbusd %ymm5, %ymm7, %ymm3
         vmovdqu 64($1, $0, 1), %ymm4
         vmovdqu 64($2, $0, 1), %ymm5
         vpxor %ymm7, %ymm4, %ymm4
         {vex} vpdpbusd %ymm5, %ymm4, %ymm6
         {vex} vpdpbusd %ymm5, %ymm7, %ymm8
         vmovdqu 96($1, $0, 1), %ymm4
         vmovdqu 96($2, $0, 1), %ymm5
         vpxor %ymm7, %ymm4, %ymm4
         {vex} vpdpbusd %ymm5, %ymm4, %ymm9
         {vex} vpdpbusd %ymm5, %ymm7, %ymm10
         addq $$128, $0
         cmpq $7, $0
         jl 6b
         vpaddd %ymm6, %ymm0, %ymm0
         vpaddd %ymm8, %ymm2, %ymm2
         vpaddd %ymm9, %ymm1, %ymm1
         vpaddd %ymm10, %ymm3, %ymm3
         5:
         cmpq $3, $0
         jge 2f
         1:
         vmovdqu ($1, $0, 1), %ymm4
         vmovdqu ($2, $0, 1), %ymm5
         vpxor %ymm7, %ymm4, %ymm4
         {vex} vpdpbusd %ymm5, %ymm4, %ymm0
         {vex} vpdpbusd %ymm5, %ymm7, %ymm2
         vmovdqu 32($1, $0, 1), %ymm4
         vmovdqu 32($2, $0, 1), %ymm5
         vpxor %ymm7, %ymm4, %ymm4
         {vex} vpdpbusd %ymm5, %ymm4, %ymm1
         {vex} vpdpbusd %ymm5, %ymm7, %ymm3
         addq $$64, $0
         cmpq $3, $0
         jl 1b
         2:
         vpaddd %ymm1, %ymm0, %ymm0
         vpaddd %ymm3, %ymm2, %ymm2
         cmpq $4, $0
         jge 3f
         vmovdqu ($1, $0, 1), %ymm4
         vmovdqu ($2, $0, 1), %ymm5
         vpxor %ymm7, %ymm4, %ymm4
         {vex} vpdpbusd %ymm5, %ymm4, %ymm0
         {vex} vpdpbusd %ymm5, %ymm7, %ymm2
         3:
         vpsubd %ymm2, %ymm0, %ymm0
         vextracti128 $$1, %ymm0, %xmm1
         vpaddd %xmm1, %xmm0, %xmm0
         vpshufd $$0x4E, %xmm0, %xmm1
         vpaddd %xmm1, %xmm0, %xmm0
         vpshufd $$0xB1, %xmm0, %xmm1
         vpaddd %xmm1, %xmm0, %xmm0
         vmovd %xmm0, ($5)
         vzeroupper"
            : "=&r"(idx)
            : "r"(a), "r"(b), "r"(vec_limit64), "r"(vec_limit32), "r"(out_ptr), "r"(bias_ptr), "r"(wide)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
    {out_val, vec_limit32.to_i32}
  end

  @[TargetFeature("+avx2")]
  def self.dot_i8_i8_avx2(a : Pointer(Int8), b : Pointer(Int8), len : Int32) : Tuple(Int32, Int32)
    vec_limit16 = (len & ~15).to_i64
    return {0_i32, 0} if vec_limit16 == 0
    vec_limit32 = (len & ~31).to_i64
    out_val = 0_i32
    out_ptr = pointerof(out_val)
    idx = 0_i64
    asm("xorq $0, $0
         vpxor %ymm0, %ymm0, %ymm0
         vpxor %ymm1, %ymm1, %ymm1
         cmpq $3, $0
         jge 2f
         1:
         vpmovsxbw ($1, $0, 1), %ymm2
         vpmovsxbw ($2, $0, 1), %ymm3
         vpmaddwd %ymm3, %ymm2, %ymm2
         vpaddd %ymm2, %ymm0, %ymm0
         vpmovsxbw 16($1, $0, 1), %ymm4
         vpmovsxbw 16($2, $0, 1), %ymm5
         vpmaddwd %ymm5, %ymm4, %ymm4
         vpaddd %ymm4, %ymm1, %ymm1
         addq $$32, $0
         cmpq $3, $0
         jl 1b
         2:
         vpaddd %ymm1, %ymm0, %ymm0
         cmpq $4, $0
         jge 3f
         vpmovsxbw ($1, $0, 1), %ymm2
         vpmovsxbw ($2, $0, 1), %ymm3
         vpmaddwd %ymm3, %ymm2, %ymm2
         vpaddd %ymm2, %ymm0, %ymm0
         3:
         vextracti128 $$1, %ymm0, %xmm1
         vpaddd %xmm1, %xmm0, %xmm0
         vpshufd $$0x4E, %xmm0, %xmm1
         vpaddd %xmm1, %xmm0, %xmm0
         vpshufd $$0xB1, %xmm0, %xmm1
         vpaddd %xmm1, %xmm0, %xmm0
         vmovd %xmm0, ($5)
         vzeroupper"
            : "=&r"(idx)
            : "r"(a), "r"(b), "r"(vec_limit32), "r"(vec_limit16), "r"(out_ptr)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
    {out_val, vec_limit16.to_i32}
  end

  @[TargetFeature("+avx2")]
  def self.max_abs_bits_f32_avx2(src : Pointer(Float32), len : Int32) : Tuple(UInt32, Int32)
    vec_limit = (len & ~7).to_i64
    return {0_u32, 0} if vec_limit == 0
    mask = 0x7FFF_FFFF_u32
    mask_ptr = pointerof(mask)
    out_val = 0_u32
    out_ptr = pointerof(out_val)
    idx = 0_i64
    asm("xorq $0, $0
         vpbroadcastd ($3), %ymm7
         vpxor %ymm0, %ymm0, %ymm0
         1:
         vmovups ($1, $0, 4), %ymm1
         vpand %ymm7, %ymm1, %ymm1
         vpmaxud %ymm1, %ymm0, %ymm0
         addq $$8, $0
         cmpq $2, $0
         jl 1b
         vextracti128 $$1, %ymm0, %xmm1
         vpmaxud %xmm1, %xmm0, %xmm0
         vpshufd $$0x4E, %xmm0, %xmm1
         vpmaxud %xmm1, %xmm0, %xmm0
         vpshufd $$0xB1, %xmm0, %xmm1
         vpmaxud %xmm1, %xmm0, %xmm0
         vmovd %xmm0, ($4)
         vzeroupper"
            : "=&r"(idx)
            : "r"(src), "r"(vec_limit), "r"(mask_ptr), "r"(out_ptr)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
    {out_val, vec_limit.to_i32}
  end

  @[TargetFeature("+avx2")]
  def self.quantize_sym_f32_to_i8_avx2(dst : Pointer(Int8), src : Pointer(Float32), inv_scale : Float32, len : Int32) : Int32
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
         vbroadcastss ($4), %ymm5
         vbroadcastss ($5), %ymm6
         vbroadcastss ($6), %ymm7
         1:
         vmovups ($2, $0, 4), %ymm0
         vmulps %ymm5, %ymm0, %ymm0
         vmaxps %ymm6, %ymm0, %ymm0
         vminps %ymm7, %ymm0, %ymm0
         vcvtps2dq %ymm0, %ymm0
         vmovups 32($2, $0, 4), %ymm1
         vmulps %ymm5, %ymm1, %ymm1
         vmaxps %ymm6, %ymm1, %ymm1
         vminps %ymm7, %ymm1, %ymm1
         vcvtps2dq %ymm1, %ymm1
         vpackssdw %ymm1, %ymm0, %ymm0
         vpermq $$0xD8, %ymm0, %ymm0
         vextracti128 $$1, %ymm0, %xmm1
         vpacksswb %xmm1, %xmm0, %xmm0
         vmovdqu %xmm0, ($1, $0, 1)
         addq $$16, $0
         cmpq $3, $0
         jl 1b
         vzeroupper"
            : "=&r"(idx)
            : "r"(dst), "r"(src), "r"(vec_limit), "r"(inv_s_ptr), "r"(lo_ptr), "r"(hi_ptr)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
    vec_limit.to_i32
  end

  @[TargetFeature("+avx2")]
  def self.dequantize_sym_i8_to_f32_avx2(dst : Pointer(Float32), src : Pointer(Int8), scale : Float32, len : Int32) : Int32
    vec_limit = (len & ~7).to_i64
    return 0 if vec_limit == 0
    s = scale
    s_ptr = pointerof(s)
    idx = 0_i64
    asm("xorq $0, $0
         vbroadcastss ($4), %ymm0
         1:
         vpmovsxbd ($2, $0, 1), %ymm1
         vcvtdq2ps %ymm1, %ymm1
         vmulps %ymm0, %ymm1, %ymm1
         vmovups %ymm1, ($1, $0, 4)
         addq $$8, $0
         cmpq $3, $0
         jl 1b
         vzeroupper"
            : "=&r"(idx)
            : "r"(dst), "r"(src), "r"(vec_limit), "r"(s_ptr)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
    vec_limit.to_i32
  end

  @[TargetFeature("+avx2,+avxvnni")]
  def self.gemv4_u8_i8_avx_vnni(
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
         vpxor %ymm0, %ymm0, %ymm0
         vpxor %ymm1, %ymm1, %ymm1
         vpxor %ymm2, %ymm2, %ymm2
         vpxor %ymm3, %ymm3, %ymm3
         1:
         vmovdqu ($5, $0, 1), %ymm4
         vmovdqu ($1, $0, 1), %ymm5
         {vex} vpdpbusd %ymm4, %ymm5, %ymm0
         vmovdqu ($2, $0, 1), %ymm5
         {vex} vpdpbusd %ymm4, %ymm5, %ymm1
         vmovdqu ($3, $0, 1), %ymm5
         {vex} vpdpbusd %ymm4, %ymm5, %ymm2
         vmovdqu ($4, $0, 1), %ymm5
         {vex} vpdpbusd %ymm4, %ymm5, %ymm3
         addq $$32, $0
         cmpq $6, $0
         jl 1b
         vextracti128 $$1, %ymm0, %xmm5
         vpaddd %xmm5, %xmm0, %xmm0
         vpshufd $$0x4E, %xmm0, %xmm5
         vpaddd %xmm5, %xmm0, %xmm0
         vpshufd $$0xB1, %xmm0, %xmm5
         vpaddd %xmm5, %xmm0, %xmm0
         vmovd %xmm0, 0($7)
         vextracti128 $$1, %ymm1, %xmm5
         vpaddd %xmm5, %xmm1, %xmm1
         vpshufd $$0x4E, %xmm1, %xmm5
         vpaddd %xmm5, %xmm1, %xmm1
         vpshufd $$0xB1, %xmm1, %xmm5
         vpaddd %xmm5, %xmm1, %xmm1
         vmovd %xmm1, 4($7)
         vextracti128 $$1, %ymm2, %xmm5
         vpaddd %xmm5, %xmm2, %xmm2
         vpshufd $$0x4E, %xmm2, %xmm5
         vpaddd %xmm5, %xmm2, %xmm2
         vpshufd $$0xB1, %xmm2, %xmm5
         vpaddd %xmm5, %xmm2, %xmm2
         vmovd %xmm2, 8($7)
         vextracti128 $$1, %ymm3, %xmm5
         vpaddd %xmm5, %xmm3, %xmm3
         vpshufd $$0x4E, %xmm3, %xmm5
         vpaddd %xmm5, %xmm3, %xmm3
         vpshufd $$0xB1, %xmm3, %xmm5
         vpaddd %xmm5, %xmm3, %xmm3
         vmovd %xmm3, 12($7)
         vzeroupper"
            : "=&r"(idx)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(x), "r"(vec_limit), "r"(out_ptr)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
  end

  # `gemv4_u8_i8_avx_vnni` followed by one 32-column block per row that ends
  # at column `k = vec_limit + r` (`vec_limit` at least 32, `r` 1 to 31). The
  # block overlaps columns already summed, so their `x` lanes are ANDed to
  # zero with `GEMV_TAIL_MASK`; it reads nothing past column `k`.
  # `SIMD::Quantization.gemv_u8_i8_i32` picks this form once per call
  # (`GEMV_MASKED_MIN`), so the plain kernel keeps its instructions.
  @[TargetFeature("+avx2,+avxvnni")]
  def self.gemv4_u8_i8_avx_vnni_tail(
    a0 : Pointer(UInt8),
    a1 : Pointer(UInt8),
    a2 : Pointer(UInt8),
    a3 : Pointer(UInt8),
    x : Pointer(Int8),
    vec_limit : Int64,
    r : Int32,
    out_ptr : Pointer(Int32),
  ) : Nil
    tail_off = vec_limit &+ r &- 32
    mask = GEMV_TAIL_MASK.to_unsafe + r
    idx = 0_i64
    asm("xorq $0, $0
         vpxor %ymm0, %ymm0, %ymm0
         vpxor %ymm1, %ymm1, %ymm1
         vpxor %ymm2, %ymm2, %ymm2
         vpxor %ymm3, %ymm3, %ymm3
         1:
         vmovdqu ($5, $0, 1), %ymm4
         vmovdqu ($1, $0, 1), %ymm5
         {vex} vpdpbusd %ymm4, %ymm5, %ymm0
         vmovdqu ($2, $0, 1), %ymm5
         {vex} vpdpbusd %ymm4, %ymm5, %ymm1
         vmovdqu ($3, $0, 1), %ymm5
         {vex} vpdpbusd %ymm4, %ymm5, %ymm2
         vmovdqu ($4, $0, 1), %ymm5
         {vex} vpdpbusd %ymm4, %ymm5, %ymm3
         addq $$32, $0
         cmpq $6, $0
         jl 1b
         vmovdqu ($5, $8, 1), %ymm4
         vpand ($9), %ymm4, %ymm4
         vmovdqu ($1, $8, 1), %ymm5
         {vex} vpdpbusd %ymm4, %ymm5, %ymm0
         vmovdqu ($2, $8, 1), %ymm5
         {vex} vpdpbusd %ymm4, %ymm5, %ymm1
         vmovdqu ($3, $8, 1), %ymm5
         {vex} vpdpbusd %ymm4, %ymm5, %ymm2
         vmovdqu ($4, $8, 1), %ymm5
         {vex} vpdpbusd %ymm4, %ymm5, %ymm3
         vextracti128 $$1, %ymm0, %xmm5
         vpaddd %xmm5, %xmm0, %xmm0
         vpshufd $$0x4E, %xmm0, %xmm5
         vpaddd %xmm5, %xmm0, %xmm0
         vpshufd $$0xB1, %xmm0, %xmm5
         vpaddd %xmm5, %xmm0, %xmm0
         vmovd %xmm0, 0($7)
         vextracti128 $$1, %ymm1, %xmm5
         vpaddd %xmm5, %xmm1, %xmm1
         vpshufd $$0x4E, %xmm1, %xmm5
         vpaddd %xmm5, %xmm1, %xmm1
         vpshufd $$0xB1, %xmm1, %xmm5
         vpaddd %xmm5, %xmm1, %xmm1
         vmovd %xmm1, 4($7)
         vextracti128 $$1, %ymm2, %xmm5
         vpaddd %xmm5, %xmm2, %xmm2
         vpshufd $$0x4E, %xmm2, %xmm5
         vpaddd %xmm5, %xmm2, %xmm2
         vpshufd $$0xB1, %xmm2, %xmm5
         vpaddd %xmm5, %xmm2, %xmm2
         vmovd %xmm2, 8($7)
         vextracti128 $$1, %ymm3, %xmm5
         vpaddd %xmm5, %xmm3, %xmm3
         vpshufd $$0x4E, %xmm3, %xmm5
         vpaddd %xmm5, %xmm3, %xmm3
         vpshufd $$0xB1, %xmm3, %xmm5
         vpaddd %xmm5, %xmm3, %xmm3
         vmovd %xmm3, 12($7)
         vzeroupper"
            : "=&r"(idx)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(x), "r"(vec_limit), "r"(out_ptr), "r"(tail_off), "r"(mask)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
  end

  @[TargetFeature("+avx2")]
  def self.gemv4_u8_i8_avx2(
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
         vpxor %ymm0, %ymm0, %ymm0
         vpxor %ymm1, %ymm1, %ymm1
         vpxor %ymm2, %ymm2, %ymm2
         vpxor %ymm3, %ymm3, %ymm3
         1:
         vpmovsxbw ($5, $0, 1), %ymm4
         vpmovzxbw ($1, $0, 1), %ymm5
         vpmaddwd %ymm4, %ymm5, %ymm5
         vpaddd %ymm5, %ymm0, %ymm0
         vpmovzxbw ($2, $0, 1), %ymm5
         vpmaddwd %ymm4, %ymm5, %ymm5
         vpaddd %ymm5, %ymm1, %ymm1
         vpmovzxbw ($3, $0, 1), %ymm5
         vpmaddwd %ymm4, %ymm5, %ymm5
         vpaddd %ymm5, %ymm2, %ymm2
         vpmovzxbw ($4, $0, 1), %ymm5
         vpmaddwd %ymm4, %ymm5, %ymm5
         vpaddd %ymm5, %ymm3, %ymm3
         addq $$16, $0
         cmpq $6, $0
         jl 1b
         vextracti128 $$1, %ymm0, %xmm5
         vpaddd %xmm5, %xmm0, %xmm0
         vpshufd $$0x4E, %xmm0, %xmm5
         vpaddd %xmm5, %xmm0, %xmm0
         vpshufd $$0xB1, %xmm0, %xmm5
         vpaddd %xmm5, %xmm0, %xmm0
         vmovd %xmm0, 0($7)
         vextracti128 $$1, %ymm1, %xmm5
         vpaddd %xmm5, %xmm1, %xmm1
         vpshufd $$0x4E, %xmm1, %xmm5
         vpaddd %xmm5, %xmm1, %xmm1
         vpshufd $$0xB1, %xmm1, %xmm5
         vpaddd %xmm5, %xmm1, %xmm1
         vmovd %xmm1, 4($7)
         vextracti128 $$1, %ymm2, %xmm5
         vpaddd %xmm5, %xmm2, %xmm2
         vpshufd $$0x4E, %xmm2, %xmm5
         vpaddd %xmm5, %xmm2, %xmm2
         vpshufd $$0xB1, %xmm2, %xmm5
         vpaddd %xmm5, %xmm2, %xmm2
         vmovd %xmm2, 8($7)
         vextracti128 $$1, %ymm3, %xmm5
         vpaddd %xmm5, %xmm3, %xmm3
         vpshufd $$0x4E, %xmm3, %xmm5
         vpaddd %xmm5, %xmm3, %xmm3
         vpshufd $$0xB1, %xmm3, %xmm5
         vpaddd %xmm5, %xmm3, %xmm3
         vmovd %xmm3, 12($7)
         vzeroupper"
            : "=&r"(idx)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(x), "r"(vec_limit), "r"(out_ptr)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
  end

  # `gemv4_u8_i8_avx2` followed by one 16-column block per row that ends at
  # column `k = vec_limit + r` (`vec_limit` at least 16, `r` 1 to 15), with
  # the `x` lanes of columns already summed zeroed before they are widened,
  # as in `gemv4_u8_i8_avx_vnni_tail`.
  @[TargetFeature("+avx2")]
  def self.gemv4_u8_i8_avx2_tail(
    a0 : Pointer(UInt8),
    a1 : Pointer(UInt8),
    a2 : Pointer(UInt8),
    a3 : Pointer(UInt8),
    x : Pointer(Int8),
    vec_limit : Int64,
    r : Int32,
    out_ptr : Pointer(Int32),
  ) : Nil
    tail_off = vec_limit &+ r &- 16
    mask = GEMV_TAIL_MASK.to_unsafe + 16 + r
    idx = 0_i64
    asm("xorq $0, $0
         vpxor %ymm0, %ymm0, %ymm0
         vpxor %ymm1, %ymm1, %ymm1
         vpxor %ymm2, %ymm2, %ymm2
         vpxor %ymm3, %ymm3, %ymm3
         1:
         vpmovsxbw ($5, $0, 1), %ymm4
         vpmovzxbw ($1, $0, 1), %ymm5
         vpmaddwd %ymm4, %ymm5, %ymm5
         vpaddd %ymm5, %ymm0, %ymm0
         vpmovzxbw ($2, $0, 1), %ymm5
         vpmaddwd %ymm4, %ymm5, %ymm5
         vpaddd %ymm5, %ymm1, %ymm1
         vpmovzxbw ($3, $0, 1), %ymm5
         vpmaddwd %ymm4, %ymm5, %ymm5
         vpaddd %ymm5, %ymm2, %ymm2
         vpmovzxbw ($4, $0, 1), %ymm5
         vpmaddwd %ymm4, %ymm5, %ymm5
         vpaddd %ymm5, %ymm3, %ymm3
         addq $$16, $0
         cmpq $6, $0
         jl 1b
         vmovdqu ($5, $8, 1), %xmm4
         vpand ($9), %xmm4, %xmm4
         vpmovsxbw %xmm4, %ymm4
         vpmovzxbw ($1, $8, 1), %ymm5
         vpmaddwd %ymm4, %ymm5, %ymm5
         vpaddd %ymm5, %ymm0, %ymm0
         vpmovzxbw ($2, $8, 1), %ymm5
         vpmaddwd %ymm4, %ymm5, %ymm5
         vpaddd %ymm5, %ymm1, %ymm1
         vpmovzxbw ($3, $8, 1), %ymm5
         vpmaddwd %ymm4, %ymm5, %ymm5
         vpaddd %ymm5, %ymm2, %ymm2
         vpmovzxbw ($4, $8, 1), %ymm5
         vpmaddwd %ymm4, %ymm5, %ymm5
         vpaddd %ymm5, %ymm3, %ymm3
         vextracti128 $$1, %ymm0, %xmm5
         vpaddd %xmm5, %xmm0, %xmm0
         vpshufd $$0x4E, %xmm0, %xmm5
         vpaddd %xmm5, %xmm0, %xmm0
         vpshufd $$0xB1, %xmm0, %xmm5
         vpaddd %xmm5, %xmm0, %xmm0
         vmovd %xmm0, 0($7)
         vextracti128 $$1, %ymm1, %xmm5
         vpaddd %xmm5, %xmm1, %xmm1
         vpshufd $$0x4E, %xmm1, %xmm5
         vpaddd %xmm5, %xmm1, %xmm1
         vpshufd $$0xB1, %xmm1, %xmm5
         vpaddd %xmm5, %xmm1, %xmm1
         vmovd %xmm1, 4($7)
         vextracti128 $$1, %ymm2, %xmm5
         vpaddd %xmm5, %xmm2, %xmm2
         vpshufd $$0x4E, %xmm2, %xmm5
         vpaddd %xmm5, %xmm2, %xmm2
         vpshufd $$0xB1, %xmm2, %xmm5
         vpaddd %xmm5, %xmm2, %xmm2
         vmovd %xmm2, 8($7)
         vextracti128 $$1, %ymm3, %xmm5
         vpaddd %xmm5, %xmm3, %xmm3
         vpshufd $$0x4E, %xmm3, %xmm5
         vpaddd %xmm5, %xmm3, %xmm3
         vpshufd $$0xB1, %xmm3, %xmm5
         vpaddd %xmm5, %xmm3, %xmm3
         vmovd %xmm3, 12($7)
         vzeroupper"
            : "=&r"(idx)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(x), "r"(vec_limit), "r"(out_ptr), "r"(tail_off), "r"(mask)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
  end
end
