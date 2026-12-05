# Track 4: x86-64 SIMD Quantization Kernels (`dot_u8_i8`, `dot_i8_i8`,
# `quantize_sym_f32_to_i8`, `dequantize_sym_i8_to_f32`, `gemv_u8_i8_i32`).
#
# Provides AVX-512 VNNI, AVX-VNNI, AVX-512F/BW/VL, AVX2, and SSE2 kernels.
# - `dot_u8_i8` / `dot_i8_i8` / `gemv_u8_i8_i32`: zero Int16 saturation bugs
#   (widened `vpmovzxbw`/`vpmovsxbw` + `vpmaddwd` on AVX2, `punpcklbw`/`pmaddwd`
#   on SSE2, exact `vpdpbusd` on AVX-512 VNNI and AVX-VNNI).
# - All AVX-512 / AVX2 kernels emit `vzeroupper` and clobber full `zmm0..zmm15`
#   / `ymm0..ymm15` plus `"cc", "memory"` and `"volatile"` for ABI safety.

# :nodoc:
module SIMD::X86::Quant
  # =========================================================================
  # dot_u8_i8: wrapping Int32 dot product of UInt8 and Int8
  # =========================================================================

  @[TargetFeature("+avx512f,+avx512bw,+avx512vl,+avx512vnni")]
  def self.dot_u8_i8_avx512_vnni(a : Pointer(UInt8), b : Pointer(Int8), len : Int32) : Tuple(Int32, Int32)
    vec_limit64 = (len & ~63).to_i64
    return {0_i32, 0} if vec_limit64 == 0
    vec_limit128 = (len & ~127).to_i64
    out_val = 0_i32
    out_ptr = pointerof(out_val)
    idx = 0_i64
    asm("xorq $0, $0
         vpxord %zmm0, %zmm0, %zmm0
         vpxord %zmm1, %zmm1, %zmm1
         cmpq $3, $0
         jge 2f
         1:
         vmovdqu64 ($1, $0, 1), %zmm2
         vmovdqu64 64($1, $0, 1), %zmm3
         vpdpbusd ($2, $0, 1), %zmm2, %zmm0
         vpdpbusd 64($2, $0, 1), %zmm3, %zmm1
         addq $$128, $0
         cmpq $3, $0
         jl 1b
         2:
         vpaddd %zmm1, %zmm0, %zmm0
         cmpq $4, $0
         jge 3f
         vmovdqu64 ($1, $0, 1), %zmm2
         vpdpbusd ($2, $0, 1), %zmm2, %zmm0
         3:
         vextracti32x8 $$1, %zmm0, %ymm1
         vpaddd %ymm1, %ymm0, %ymm0
         vextracti128 $$1, %ymm0, %xmm1
         vpaddd %xmm1, %xmm0, %xmm0
         vpshufd $$0x4E, %xmm0, %xmm1
         vpaddd %xmm1, %xmm0, %xmm0
         vpshufd $$0xB1, %xmm0, %xmm1
         vpaddd %xmm1, %xmm0, %xmm0
         vmovd %xmm0, ($5)
         vzeroupper"
            : "=&r"(idx)
            : "r"(a), "r"(b), "r"(vec_limit128), "r"(vec_limit64), "r"(out_ptr)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    {out_val, vec_limit64.to_i32}
  end

  @[TargetFeature("+avx2,+avxvnni")]
  def self.dot_u8_i8_avx_vnni(a : Pointer(UInt8), b : Pointer(Int8), len : Int32) : Tuple(Int32, Int32)
    vec_limit32 = (len & ~31).to_i64
    return {0_i32, 0} if vec_limit32 == 0
    vec_limit64 = (len & ~63).to_i64
    out_val = 0_i32
    out_ptr = pointerof(out_val)
    idx = 0_i64
    asm("xorq $0, $0
         vpxor %ymm0, %ymm0, %ymm0
         vpxor %ymm1, %ymm1, %ymm1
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
            : "r"(a), "r"(b), "r"(vec_limit64), "r"(vec_limit32), "r"(out_ptr)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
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
    {out_val, vec_limit16.to_i32}
  end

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

  # =========================================================================
  # dot_i8_i8: wrapping Int32 dot product of Int8 and Int8
  # =========================================================================

  @[TargetFeature("+avx512f,+avx512bw,+avx512vl,+avx512vnni")]
  def self.dot_i8_i8_avx512_vnni(a : Pointer(Int8), b : Pointer(Int8), len : Int32) : Tuple(Int32, Int32)
    vec_limit64 = (len & ~63).to_i64
    return {0_i32, 0} if vec_limit64 == 0
    vec_limit128 = (len & ~127).to_i64
    bias = 0x8080_8080_u32
    bias_ptr = pointerof(bias)
    out_val = 0_i32
    out_ptr = pointerof(out_val)
    idx = 0_i64
    asm("xorq $0, $0
         vpbroadcastd ($6), %zmm7
         vpxord %zmm0, %zmm0, %zmm0
         vpxord %zmm1, %zmm1, %zmm1
         vpxord %zmm2, %zmm2, %zmm2
         vpxord %zmm3, %zmm3, %zmm3
         cmpq $3, $0
         jge 2f
         1:
         vmovdqu64 ($1, $0, 1), %zmm4
         vmovdqu64 ($2, $0, 1), %zmm5
         vpxord %zmm7, %zmm4, %zmm4
         vpdpbusd %zmm5, %zmm4, %zmm0
         vpdpbusd %zmm5, %zmm7, %zmm2
         vmovdqu64 64($1, $0, 1), %zmm4
         vmovdqu64 64($2, $0, 1), %zmm5
         vpxord %zmm7, %zmm4, %zmm4
         vpdpbusd %zmm5, %zmm4, %zmm1
         vpdpbusd %zmm5, %zmm7, %zmm3
         addq $$128, $0
         cmpq $3, $0
         jl 1b
         2:
         vpaddd %zmm1, %zmm0, %zmm0
         vpaddd %zmm3, %zmm2, %zmm2
         cmpq $4, $0
         jge 3f
         vmovdqu64 ($1, $0, 1), %zmm4
         vmovdqu64 ($2, $0, 1), %zmm5
         vpxord %zmm7, %zmm4, %zmm4
         vpdpbusd %zmm5, %zmm4, %zmm0
         vpdpbusd %zmm5, %zmm7, %zmm2
         3:
         vpsubd %zmm2, %zmm0, %zmm0
         vextracti32x8 $$1, %zmm0, %ymm1
         vpaddd %ymm1, %ymm0, %ymm0
         vextracti128 $$1, %ymm0, %xmm1
         vpaddd %xmm1, %xmm0, %xmm0
         vpshufd $$0x4E, %xmm0, %xmm1
         vpaddd %xmm1, %xmm0, %xmm0
         vpshufd $$0xB1, %xmm0, %xmm1
         vpaddd %xmm1, %xmm0, %xmm0
         vmovd %xmm0, ($5)
         vzeroupper"
            : "=&r"(idx)
            : "r"(a), "r"(b), "r"(vec_limit128), "r"(vec_limit64), "r"(out_ptr), "r"(bias_ptr)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    {out_val, vec_limit64.to_i32}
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
    asm("xorq $0, $0
         vpbroadcastd ($6), %ymm7
         vpxor %ymm0, %ymm0, %ymm0
         vpxor %ymm1, %ymm1, %ymm1
         vpxor %ymm2, %ymm2, %ymm2
         vpxor %ymm3, %ymm3, %ymm3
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
            : "r"(a), "r"(b), "r"(vec_limit64), "r"(vec_limit32), "r"(out_ptr), "r"(bias_ptr)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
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
    {out_val, vec_limit16.to_i32}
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

  # =========================================================================
  # quantize_sym_f32_to_i8 Pass 1: max_u32(abs_bits(src[i]))
  # Using unsigned integer max on (bits & 0x7FFF_FFFF) preserves exact
  # monotonic order of |f32| AND guarantees Inf (0x7F80_0000) / NaN (>0x7F80_0000)
  # can never be swallowed by any finite lane.
  # =========================================================================

  @[TargetFeature("+avx512f,+avx512bw,+avx512vl")]
  def self.max_abs_bits_f32_avx512(src : Pointer(Float32), len : Int32) : Tuple(UInt32, Int32)
    vec_limit = (len & ~15).to_i64
    return {0_u32, 0} if vec_limit == 0
    mask = 0x7FFF_FFFF_u32
    mask_ptr = pointerof(mask)
    out_val = 0_u32
    out_ptr = pointerof(out_val)
    idx = 0_i64
    asm("xorq $0, $0
         vpbroadcastd ($3), %zmm7
         vpxord %zmm0, %zmm0, %zmm0
         1:
         vmovups ($1, $0, 4), %zmm1
         vpandd %zmm7, %zmm1, %zmm1
         vpmaxud %zmm1, %zmm0, %zmm0
         addq $$16, $0
         cmpq $2, $0
         jl 1b
         vextracti32x8 $$1, %zmm0, %ymm1
         vpmaxud %ymm1, %ymm0, %ymm0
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
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    {out_val, vec_limit.to_i32}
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

  # =========================================================================
  # quantize_sym_f32_to_i8 Pass 2: clamp(round_nearest_even(src * inv_scale), -127, 127)
  # =========================================================================

  @[TargetFeature("+avx512f,+avx512bw,+avx512vl")]
  def self.quantize_sym_f32_to_i8_avx512(dst : Pointer(Int8), src : Pointer(Float32), inv_scale : Float32, len : Int32) : Int32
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
         vbroadcastss ($4), %zmm5
         vbroadcastss ($5), %zmm6
         vbroadcastss ($6), %zmm7
         1:
         vmovups ($2, $0, 4), %zmm0
         vmulps %zmm5, %zmm0, %zmm0
         vmaxps %zmm6, %zmm0, %zmm0
         vminps %zmm7, %zmm0, %zmm0
         vcvtps2dq %zmm0, %zmm0
         vpmovsdb %zmm0, %xmm0
         vmovdqu %xmm0, ($1, $0, 1)
         addq $$16, $0
         cmpq $3, $0
         jl 1b
         vzeroupper"
            : "=&r"(idx)
            : "r"(dst), "r"(src), "r"(vec_limit), "r"(inv_s_ptr), "r"(lo_ptr), "r"(hi_ptr)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    vec_limit.to_i32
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
    vec_limit.to_i32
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

  # =========================================================================
  # dequantize_sym_i8_to_f32: dst[i] = src[i].to_f32 * scale
  # =========================================================================

  @[TargetFeature("+avx512f,+avx512bw,+avx512vl")]
  def self.dequantize_sym_i8_to_f32_avx512(dst : Pointer(Float32), src : Pointer(Int8), scale : Float32, len : Int32) : Int32
    vec_limit = (len & ~15).to_i64
    return 0 if vec_limit == 0
    s = scale
    s_ptr = pointerof(s)
    idx = 0_i64
    asm("xorq $0, $0
         vbroadcastss ($4), %zmm0
         1:
         vpmovsxbd ($2, $0, 1), %zmm1
         vcvtdq2ps %zmm1, %zmm1
         vmulps %zmm0, %zmm1, %zmm1
         vmovups %zmm1, ($1, $0, 4)
         addq $$16, $0
         cmpq $3, $0
         jl 1b
         vzeroupper"
            : "=&r"(idx)
            : "r"(dst), "r"(src), "r"(vec_limit), "r"(s_ptr)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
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

  # =========================================================================
  # gemv_u8_i8_i32: 4-row-at-a-time micro-kernels reusing loaded x vectors
  # =========================================================================

  @[TargetFeature("+avx512f,+avx512bw,+avx512vl,+avx512vnni")]
  def self.gemv4_u8_i8_avx512_vnni(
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
         vpxord %zmm0, %zmm0, %zmm0
         vpxord %zmm1, %zmm1, %zmm1
         vpxord %zmm2, %zmm2, %zmm2
         vpxord %zmm3, %zmm3, %zmm3
         1:
         vmovdqu64 ($5, $0, 1), %zmm4
         vmovdqu64 ($1, $0, 1), %zmm5
         vpdpbusd %zmm4, %zmm5, %zmm0
         vmovdqu64 ($2, $0, 1), %zmm5
         vpdpbusd %zmm4, %zmm5, %zmm1
         vmovdqu64 ($3, $0, 1), %zmm5
         vpdpbusd %zmm4, %zmm5, %zmm2
         vmovdqu64 ($4, $0, 1), %zmm5
         vpdpbusd %zmm4, %zmm5, %zmm3
         addq $$64, $0
         cmpq $6, $0
         jl 1b
         vextracti32x8 $$1, %zmm0, %ymm5
         vpaddd %ymm5, %ymm0, %ymm0
         vextracti128 $$1, %ymm0, %xmm5
         vpaddd %xmm5, %xmm0, %xmm0
         vpshufd $$0x4E, %xmm0, %xmm5
         vpaddd %xmm5, %xmm0, %xmm0
         vpshufd $$0xB1, %xmm0, %xmm5
         vpaddd %xmm5, %xmm0, %xmm0
         vmovd %xmm0, 0($7)
         vextracti32x8 $$1, %zmm1, %ymm5
         vpaddd %ymm5, %ymm1, %ymm1
         vextracti128 $$1, %ymm1, %xmm5
         vpaddd %xmm5, %xmm1, %xmm1
         vpshufd $$0x4E, %xmm1, %xmm5
         vpaddd %xmm5, %xmm1, %xmm1
         vpshufd $$0xB1, %xmm1, %xmm5
         vpaddd %xmm5, %xmm1, %xmm1
         vmovd %xmm1, 4($7)
         vextracti32x8 $$1, %zmm2, %ymm5
         vpaddd %ymm5, %ymm2, %ymm2
         vextracti128 $$1, %ymm2, %xmm5
         vpaddd %xmm5, %xmm2, %xmm2
         vpshufd $$0x4E, %xmm2, %xmm5
         vpaddd %xmm5, %xmm2, %xmm2
         vpshufd $$0xB1, %xmm2, %xmm5
         vpaddd %xmm5, %xmm2, %xmm2
         vmovd %xmm2, 8($7)
         vextracti32x8 $$1, %zmm3, %ymm5
         vpaddd %ymm5, %ymm3, %ymm3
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
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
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
