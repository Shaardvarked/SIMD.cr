# x86-64 quantization kernels in AVX-512/.
# Split from src/SIMD/backends/x86/quantization.cr by tools/x86-backend-layout.cr.
# See "Backend Directory Layout" in docs/ARCHITECTURE.md.
module SIMD::X86::Quantization
  # =========================================================================
  # dot_u8_i8: wrapping Int32 dot product of UInt8 and Int8
  # =========================================================================

  @[TargetFeature("+avx512f,+avx512dq,+avx512bw,+avx512vl,+avx512vnni")]
  def self.dot_u8_i8_avx512_vnni(a : Pointer(UInt8), b : Pointer(Int8), len : Int32) : Tuple(Int32, Int32)
    vec_limit64 = (len & ~63).to_i64
    return {0_i32, 0} if vec_limit64 == 0
    vec_limit128 = (len & ~127).to_i64
    out_val = 0_i32
    out_ptr = pointerof(out_val)
    idx = 0_i64
    wide = len >= VNNI_ZMM_WIDE_MIN ? (len & ~511).to_i64 : 0_i64
    asm("xorq $0, $0
         vpxord %zmm0, %zmm0, %zmm0
         vpxord %zmm1, %zmm1, %zmm1
         cmpq $6, $0
         jge 5f
         vpxord %zmm6, %zmm6, %zmm6
         vpxord %zmm7, %zmm7, %zmm7
         vpxord %zmm8, %zmm8, %zmm8
         vpxord %zmm9, %zmm9, %zmm9
         vpxord %zmm10, %zmm10, %zmm10
         vpxord %zmm11, %zmm11, %zmm11
         6:
         vmovdqu64 ($1, $0, 1), %zmm2
         vmovdqu64 64($1, $0, 1), %zmm3
         vpdpbusd ($2, $0, 1), %zmm2, %zmm0
         vpdpbusd 64($2, $0, 1), %zmm3, %zmm1
         vmovdqu64 128($1, $0, 1), %zmm2
         vmovdqu64 192($1, $0, 1), %zmm3
         vpdpbusd 128($2, $0, 1), %zmm2, %zmm6
         vpdpbusd 192($2, $0, 1), %zmm3, %zmm7
         vmovdqu64 256($1, $0, 1), %zmm2
         vmovdqu64 320($1, $0, 1), %zmm3
         vpdpbusd 256($2, $0, 1), %zmm2, %zmm8
         vpdpbusd 320($2, $0, 1), %zmm3, %zmm9
         vmovdqu64 384($1, $0, 1), %zmm2
         vmovdqu64 448($1, $0, 1), %zmm3
         vpdpbusd 384($2, $0, 1), %zmm2, %zmm10
         vpdpbusd 448($2, $0, 1), %zmm3, %zmm11
         addq $$512, $0
         cmpq $6, $0
         jl 6b
         vpaddd %zmm6, %zmm0, %zmm0
         vpaddd %zmm7, %zmm1, %zmm1
         vpaddd %zmm8, %zmm0, %zmm0
         vpaddd %zmm9, %zmm1, %zmm1
         vpaddd %zmm10, %zmm0, %zmm0
         vpaddd %zmm11, %zmm1, %zmm1
         5:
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
            : "r"(a), "r"(b), "r"(vec_limit128), "r"(vec_limit64), "r"(out_ptr), "r"(wide)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
    {out_val, vec_limit64.to_i32}
  end

  # =========================================================================
  # dot_i8_i8: wrapping Int32 dot product of Int8 and Int8
  # =========================================================================

  @[TargetFeature("+avx512f,+avx512dq,+avx512bw,+avx512vl,+avx512vnni")]
  def self.dot_i8_i8_avx512_vnni(a : Pointer(Int8), b : Pointer(Int8), len : Int32) : Tuple(Int32, Int32)
    vec_limit64 = (len & ~63).to_i64
    return {0_i32, 0} if vec_limit64 == 0
    vec_limit128 = (len & ~127).to_i64
    bias = 0x8080_8080_u32
    bias_ptr = pointerof(bias)
    out_val = 0_i32
    out_ptr = pointerof(out_val)
    idx = 0_i64
    wide = len >= VNNI_ZMM_WIDE_MIN ? (len & ~255).to_i64 : 0_i64
    asm("xorq $0, $0
         vpbroadcastd ($6), %zmm7
         vpxord %zmm0, %zmm0, %zmm0
         vpxord %zmm1, %zmm1, %zmm1
         vpxord %zmm2, %zmm2, %zmm2
         vpxord %zmm3, %zmm3, %zmm3
         cmpq $7, $0
         jge 5f
         vpxord %zmm6, %zmm6, %zmm6
         vpxord %zmm8, %zmm8, %zmm8
         vpxord %zmm9, %zmm9, %zmm9
         vpxord %zmm10, %zmm10, %zmm10
         6:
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
         vmovdqu64 128($1, $0, 1), %zmm4
         vmovdqu64 128($2, $0, 1), %zmm5
         vpxord %zmm7, %zmm4, %zmm4
         vpdpbusd %zmm5, %zmm4, %zmm6
         vpdpbusd %zmm5, %zmm7, %zmm8
         vmovdqu64 192($1, $0, 1), %zmm4
         vmovdqu64 192($2, $0, 1), %zmm5
         vpxord %zmm7, %zmm4, %zmm4
         vpdpbusd %zmm5, %zmm4, %zmm9
         vpdpbusd %zmm5, %zmm7, %zmm10
         addq $$256, $0
         cmpq $7, $0
         jl 6b
         vpaddd %zmm6, %zmm0, %zmm0
         vpaddd %zmm8, %zmm2, %zmm2
         vpaddd %zmm9, %zmm1, %zmm1
         vpaddd %zmm10, %zmm3, %zmm3
         5:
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
            : "r"(a), "r"(b), "r"(vec_limit128), "r"(vec_limit64), "r"(out_ptr), "r"(bias_ptr), "r"(wide)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
    {out_val, vec_limit64.to_i32}
  end

  # =========================================================================
  # Tails: the last `len % 64` bytes of a dot product
  # =========================================================================
  #
  # The two kernels above stop at `len & ~63`. When `r` bytes remain after
  # them, or make up the whole input, and `r` is from `DOT_MASKED_MIN` (16)
  # to 63, `SIMD::Quantization` calls one of these with `a` and `b` at the first of
  # them: one 64-byte block loaded by `vmovdqu8` under a zeroing mask of the
  # low `r` bits (`bzhi` of all ones). The bytes past the first `r` load as
  # 0, and a 0 byte adds 0 to every `vpdpbusd` sum: in `dot_i8_i8` the `b`
  # operand is 0 there, so its lanes drop out of both the biased sum and
  # `128 * sum(b)`. AVX-512 suppresses faults on masked-out bytes, so the
  # block may reach past the slice into an unmapped page. One block replaces
  # a scalar loop of up to 63 multiply-adds.

  @[TargetFeature("+avx512f,+avx512dq,+avx512bw,+avx512vl,+avx512vnni,+bmi2")]
  def self.dot_u8_i8_tail_avx512_vnni(a : Pointer(UInt8), b : Pointer(Int8), r : Int32) : Int32
    count = r.to_i64
    out_val = 0_i32
    out_ptr = pointerof(out_val)
    bits = 0_i64
    asm("movq $$-1, $0
         bzhiq $3, $0, $0
         kmovq $0, %k1
         vmovdqu8 ($1), %zmm2{%k1}{z}
         vmovdqu8 ($2), %zmm3{%k1}{z}
         vpxord %zmm0, %zmm0, %zmm0
         vpdpbusd %zmm3, %zmm2, %zmm0
         vextracti32x8 $$1, %zmm0, %ymm1
         vpaddd %ymm1, %ymm0, %ymm0
         vextracti128 $$1, %ymm0, %xmm1
         vpaddd %xmm1, %xmm0, %xmm0
         vpshufd $$0x4E, %xmm0, %xmm1
         vpaddd %xmm1, %xmm0, %xmm0
         vpshufd $$0xB1, %xmm0, %xmm1
         vpaddd %xmm1, %xmm0, %xmm0
         vmovd %xmm0, ($4)
         vzeroupper"
            : "=&r"(bits)
            : "r"(a), "r"(b), "r"(count), "r"(out_ptr)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "k1", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
    out_val
  end

  @[TargetFeature("+avx512f,+avx512dq,+avx512bw,+avx512vl,+avx512vnni,+bmi2")]
  def self.dot_i8_i8_tail_avx512_vnni(a : Pointer(Int8), b : Pointer(Int8), r : Int32) : Int32
    count = r.to_i64
    bias = 0x8080_8080_u32
    bias_ptr = pointerof(bias)
    out_val = 0_i32
    out_ptr = pointerof(out_val)
    bits = 0_i64
    asm("movq $$-1, $0
         bzhiq $3, $0, $0
         kmovq $0, %k1
         vpbroadcastd ($5), %zmm7
         vmovdqu8 ($1), %zmm4{%k1}{z}
         vmovdqu8 ($2), %zmm5{%k1}{z}
         vpxord %zmm7, %zmm4, %zmm4
         vpxord %zmm0, %zmm0, %zmm0
         vpxord %zmm2, %zmm2, %zmm2
         vpdpbusd %zmm5, %zmm4, %zmm0
         vpdpbusd %zmm5, %zmm7, %zmm2
         vpsubd %zmm2, %zmm0, %zmm0
         vextracti32x8 $$1, %zmm0, %ymm1
         vpaddd %ymm1, %ymm0, %ymm0
         vextracti128 $$1, %ymm0, %xmm1
         vpaddd %xmm1, %xmm0, %xmm0
         vpshufd $$0x4E, %xmm0, %xmm1
         vpaddd %xmm1, %xmm0, %xmm0
         vpshufd $$0xB1, %xmm0, %xmm1
         vpaddd %xmm1, %xmm0, %xmm0
         vmovd %xmm0, ($4)
         vzeroupper"
            : "=&r"(bits)
            : "r"(a), "r"(b), "r"(count), "r"(out_ptr), "r"(bias_ptr)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "k1", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
    out_val
  end

  # =========================================================================
  # quantize_sym_f32_to_i8 Pass 1: max_u32(abs_bits(src[i]))
  # Unsigned integer max on (bits & 0x7FFF_FFFF) keeps the monotonic order of |f32|,
  # and an Inf (0x7F80_0000) or NaN (>0x7F80_0000) lane always beats every finite lane.
  # =========================================================================

  @[TargetFeature("+avx512f,+avx512dq,+avx512bw,+avx512vl")]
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
    SIMD::X86.finish_win64_avx
    {out_val, vec_limit.to_i32}
  end

  # =========================================================================
  # `quantize_sym_f32_to_i8` pass 2 clamps the scaled value to [-127, 127]
  # before `vcvtps2dq` rounds according to MXCSR (nearest even by default).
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
    SIMD::X86.finish_win64_avx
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
    SIMD::X86.finish_win64_avx
    vec_limit.to_i32
  end

  # =========================================================================
  # gemv_u8_i8_i32: 4-row-at-a-time micro-kernels reusing loaded x vectors
  # =========================================================================

  @[TargetFeature("+avx512f,+avx512dq,+avx512bw,+avx512vl,+avx512vnni")]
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
    SIMD::X86.finish_win64_avx
  end

  # `gemv4_u8_i8_avx512_vnni` followed by one masked block: after the
  # `vec_limit` columns (a multiple of 64, possibly 0), it sums the next
  # `r` columns (1 to 63) of the four rows as one 64-byte block per row,
  # loaded by `vmovdqu8` under a zeroing mask of the low `r` bits, as the
  # dot products' tail kernels do. `SIMD::Quantization.gemv_u8_i8_i32` picks this
  # form once per call (`GEMV_MASKED_MIN`), so the plain kernel above keeps
  # its instructions for every other `k`.
  @[TargetFeature("+avx512f,+avx512dq,+avx512bw,+avx512vl,+avx512vnni,+bmi2")]
  def self.gemv4_u8_i8_tail_avx512_vnni(
    a0 : Pointer(UInt8),
    a1 : Pointer(UInt8),
    a2 : Pointer(UInt8),
    a3 : Pointer(UInt8),
    x : Pointer(Int8),
    vec_limit : Int64,
    r : Int32,
    out_ptr : Pointer(Int32),
  ) : Nil
    count = r.to_i64
    idx = 0_i64
    bits = 0_i64
    asm("xorq $0, $0
         vpxord %zmm0, %zmm0, %zmm0
         vpxord %zmm1, %zmm1, %zmm1
         vpxord %zmm2, %zmm2, %zmm2
         vpxord %zmm3, %zmm3, %zmm3
         testq $7, $7
         jz 2f
         1:
         vmovdqu64 ($6, $0, 1), %zmm4
         vmovdqu64 ($2, $0, 1), %zmm5
         vpdpbusd %zmm4, %zmm5, %zmm0
         vmovdqu64 ($3, $0, 1), %zmm5
         vpdpbusd %zmm4, %zmm5, %zmm1
         vmovdqu64 ($4, $0, 1), %zmm5
         vpdpbusd %zmm4, %zmm5, %zmm2
         vmovdqu64 ($5, $0, 1), %zmm5
         vpdpbusd %zmm4, %zmm5, %zmm3
         addq $$64, $0
         cmpq $7, $0
         jl 1b
         2:
         movq $$-1, $1
         bzhiq $8, $1, $1
         kmovq $1, %k1
         vmovdqu8 ($6, $0, 1), %zmm4{%k1}{z}
         vmovdqu8 ($2, $0, 1), %zmm5{%k1}{z}
         vpdpbusd %zmm4, %zmm5, %zmm0
         vmovdqu8 ($3, $0, 1), %zmm5{%k1}{z}
         vpdpbusd %zmm4, %zmm5, %zmm1
         vmovdqu8 ($4, $0, 1), %zmm5{%k1}{z}
         vpdpbusd %zmm4, %zmm5, %zmm2
         vmovdqu8 ($5, $0, 1), %zmm5{%k1}{z}
         vpdpbusd %zmm4, %zmm5, %zmm3
         vextracti32x8 $$1, %zmm0, %ymm5
         vpaddd %ymm5, %ymm0, %ymm0
         vextracti128 $$1, %ymm0, %xmm5
         vpaddd %xmm5, %xmm0, %xmm0
         vpshufd $$0x4E, %xmm0, %xmm5
         vpaddd %xmm5, %xmm0, %xmm0
         vpshufd $$0xB1, %xmm0, %xmm5
         vpaddd %xmm5, %xmm0, %xmm0
         vmovd %xmm0, 0($9)
         vextracti32x8 $$1, %zmm1, %ymm5
         vpaddd %ymm5, %ymm1, %ymm1
         vextracti128 $$1, %ymm1, %xmm5
         vpaddd %xmm5, %xmm1, %xmm1
         vpshufd $$0x4E, %xmm1, %xmm5
         vpaddd %xmm5, %xmm1, %xmm1
         vpshufd $$0xB1, %xmm1, %xmm5
         vpaddd %xmm5, %xmm1, %xmm1
         vmovd %xmm1, 4($9)
         vextracti32x8 $$1, %zmm2, %ymm5
         vpaddd %ymm5, %ymm2, %ymm2
         vextracti128 $$1, %ymm2, %xmm5
         vpaddd %xmm5, %xmm2, %xmm2
         vpshufd $$0x4E, %xmm2, %xmm5
         vpaddd %xmm5, %xmm2, %xmm2
         vpshufd $$0xB1, %xmm2, %xmm5
         vpaddd %xmm5, %xmm2, %xmm2
         vmovd %xmm2, 8($9)
         vextracti32x8 $$1, %zmm3, %ymm5
         vpaddd %ymm5, %ymm3, %ymm3
         vextracti128 $$1, %ymm3, %xmm5
         vpaddd %xmm5, %xmm3, %xmm3
         vpshufd $$0x4E, %xmm3, %xmm5
         vpaddd %xmm5, %xmm3, %xmm3
         vpshufd $$0xB1, %xmm3, %xmm5
         vpaddd %xmm5, %xmm3, %xmm3
         vmovd %xmm3, 12($9)
         vzeroupper"
            : "=&r"(idx), "=&r"(bits)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(x), "r"(vec_limit), "r"(count), "r"(out_ptr)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "k1", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
  end
end
