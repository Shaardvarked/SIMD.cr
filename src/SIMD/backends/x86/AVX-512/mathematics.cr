# x86-64 mathematics kernels in AVX-512/.
# Split from src/SIMD/backends/x86/mathematics.cr by tools/x86-backend-layout.cr.
# See "Backend Directory Layout" in docs/ARCHITECTURE.md.
module SIMD::Mathematics
  # :nodoc:
  macro define_trig_avx512(fn_name, mode)
    @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl,+fma")]
    private def self.{{fn_name.id}}({% if mode == 2 %}sin_dst : Pointer(Float32), cos_dst : Pointer(Float32){% else %}dst : Pointer(Float32){% end %}, src : Pointer(Float32), start_idx : Int32, vec_limit : Int32) : Int32
      lut = SIMD::Mathematics::Detail::LUT_TRIG.to_unsafe
      start_i64 = start_idx.to_i64
      idx = 0_i64
      limit_i64 = vec_limit.to_i64
      mask_tmp = 0_u32
      asm("movq $6, $0
           vbroadcastss 0($5), %zmm8
           vbroadcastss 4($5), %zmm9
           vbroadcastss 8($5), %zmm10
           vbroadcastss 12($5), %zmm11
           vbroadcastss 16($5), %zmm12
           vbroadcastss 20($5), %zmm13
           vbroadcastss 24($5), %zmm14
           vbroadcastss 28($5), %zmm15
           1:
           cmpq $4, $0
           jge 2f
           vmovups ($3, $0, 4), %zmm0
           vpandd %zmm8, %zmm0, %zmm1
           vcmpps $$2, %zmm10, %zmm1, %k1
           kmovw %k1, $1
           cmpl $$0xFFFF, $1
           jne 2f
           vmulps %zmm11, %zmm1, %zmm2
           vcvtps2dq %zmm2, %zmm3
           vcvtdq2ps %zmm3, %zmm2
           vfnmadd231ps %zmm12, %zmm2, %zmm1
           vfnmadd231ps %zmm13, %zmm2, %zmm1
           vfnmadd231ps %zmm14, %zmm2, %zmm1
           vfnmadd231ps %zmm15, %zmm2, %zmm1
           vmulps %zmm1, %zmm1, %zmm2
           vbroadcastss 44($5), %zmm4
           vbroadcastss 40($5), %zmm5
           vfmadd213ps %zmm5, %zmm2, %zmm4
           vbroadcastss 36($5), %zmm5
           vfmadd213ps %zmm5, %zmm2, %zmm4
           vbroadcastss 32($5), %zmm5
           vfmadd213ps %zmm5, %zmm2, %zmm4
           vmulps %zmm2, %zmm1, %zmm5
           vfmadd213ps %zmm1, %zmm5, %zmm4
           vbroadcastss 60($5), %zmm5
           vbroadcastss 56($5), %zmm6
           vfmadd213ps %zmm6, %zmm2, %zmm5
           vbroadcastss 52($5), %zmm6
           vfmadd213ps %zmm6, %zmm2, %zmm5
           vbroadcastss 48($5), %zmm6
           vfmadd213ps %zmm6, %zmm2, %zmm5
           vbroadcastss 64($5), %zmm6
           vfmadd213ps %zmm6, %zmm2, %zmm5
           vbroadcastss 68($5), %zmm6
           vfmadd213ps %zmm6, %zmm2, %zmm5
           vbroadcastss 72($5), %zmm6
           vptestmd %zmm6, %zmm3, %k1
           {% if mode == 0 || mode == 2 %}
             vblendmps %zmm5, %zmm4, %zmm7{{ "{".id }}%k1}
             vbroadcastss 76($5), %zmm1
             vpandd %zmm1, %zmm3, %zmm2
             vpslld $$30, %zmm2, %zmm2
             vpandd %zmm9, %zmm0, %zmm0
             vpxord %zmm0, %zmm2, %zmm2
             vpxord %zmm2, %zmm7, %zmm7
             vmovups %zmm7, ($2, $0, 4)
           {% end %}
           {% if mode == 1 || mode == 2 %}
             vblendmps %zmm4, %zmm5, %zmm7{{ "{".id }}%k1}
             vpaddd %zmm6, %zmm3, %zmm2
             vbroadcastss 76($5), %zmm1
             vpandd %zmm1, %zmm2, %zmm2
             vpslld $$30, %zmm2, %zmm2
             vpxord %zmm2, %zmm7, %zmm7
             {% if mode == 2 %}
               vmovups %zmm7, ($7, $0, 4)
             {% else %}
               vmovups %zmm7, ($2, $0, 4)
             {% end %}
           {% end %}
           addq $$16, $0
           jmp 1b
           2:
           vzeroupper"
              : "=&r"(idx), "=&r"(mask_tmp)
              : "r"({% if mode == 2 %}sin_dst{% else %}dst{% end %}), "r"(src), "r"(limit_i64), "r"(lut), "r"(start_i64){% if mode == 2 %}, "r"(cos_dst){% end %}
              : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "k1", "cc", "memory" : "volatile")
      SIMD::X86.finish_win64_avx
      idx.to_i32
    end
  end

  # ============================ AVX-512F (16xF32) ============================

  @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl,+fma")]
  private def self.exp_f32_avx512(dst : Pointer(Float32), src : Pointer(Float32), len : Int32) : Int32
    vec_limit = (len & ~15).to_i64
    return 0 if vec_limit == 0
    lut = SIMD::Mathematics::Detail::LUT_EXP.to_unsafe
    idx = 0_i64
    asm("xorq $0, $0
         vbroadcastss 0($4), %zmm8
         vbroadcastss 4($4), %zmm9
         vbroadcastss 8($4), %zmm10
         vbroadcastss 40($4), %zmm11
         vbroadcastss 44($4), %zmm12
         vbroadcastss 60($4), %zmm13
         vbroadcastss 36($4), %zmm14
         1:
         vmovups ($2, $0, 4), %zmm0
         vmaxps %zmm11, %zmm0, %zmm1
         vminps %zmm12, %zmm1, %zmm1
         vmulps %zmm8, %zmm1, %zmm2
         vcvtps2dq %zmm2, %zmm3
         vcvtdq2ps %zmm3, %zmm2
         vfnmadd231ps %zmm9, %zmm2, %zmm1
         vfnmadd231ps %zmm10, %zmm2, %zmm1
         vbroadcastss 12($4), %zmm4
         vbroadcastss 16($4), %zmm5
         vfmadd213ps %zmm5, %zmm1, %zmm4
         vbroadcastss 20($4), %zmm5
         vfmadd213ps %zmm5, %zmm1, %zmm4
         vbroadcastss 24($4), %zmm5
         vfmadd213ps %zmm5, %zmm1, %zmm4
         vbroadcastss 28($4), %zmm5
         vfmadd213ps %zmm5, %zmm1, %zmm4
         vbroadcastss 32($4), %zmm5
         vfmadd213ps %zmm5, %zmm1, %zmm4
         vmulps %zmm1, %zmm1, %zmm6
         vfmadd213ps %zmm1, %zmm6, %zmm4
         vaddps %zmm14, %zmm4, %zmm4
         vpsrad $$1, %zmm3, %zmm5
         vpsubd %zmm5, %zmm3, %zmm6
         vpaddd %zmm13, %zmm5, %zmm5
         vpaddd %zmm13, %zmm6, %zmm6
         vpslld $$23, %zmm5, %zmm5
         vpslld $$23, %zmm6, %zmm6
         vmulps %zmm5, %zmm4, %zmm4
         vmulps %zmm6, %zmm4, %zmm4
         vbroadcastss 48($4), %zmm5
         vbroadcastss 56($4), %zmm6
         vcmpps $$2, %zmm0, %zmm5, %k1
         vblendmps %zmm6, %zmm4, %zmm4{%k1}
         vbroadcastss 52($4), %zmm5
         vpxord %zmm6, %zmm6, %zmm6
         vcmpps $$2, %zmm5, %zmm0, %k1
         vblendmps %zmm6, %zmm4, %zmm4{%k1}
         vcmpps $$3, %zmm0, %zmm0, %k1
         vaddps %zmm0, %zmm0, %zmm5
         vblendmps %zmm5, %zmm4, %zmm4{%k1}
         vmovups %zmm4, ($1, $0, 4)
         addq $$16, $0
         cmpq $3, $0
         jl 1b
         vzeroupper"
            : "=&r"(idx)
            : "r"(dst), "r"(src), "r"(vec_limit), "r"(lut)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "k1", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
    vec_limit.to_i32
  end

  @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl,+fma")]
  private def self.log_f32_avx512(dst : Pointer(Float32), src : Pointer(Float32), len : Int32) : Int32
    vec_limit = (len & ~15).to_i64
    return 0 if vec_limit == 0
    lut = SIMD::Mathematics::Detail::LUT_LOG.to_unsafe
    idx = 0_i64
    asm("xorq $0, $0
         vbroadcastss 0($4), %zmm8
         vbroadcastss 4($4), %zmm9
         vbroadcastss 8($4), %zmm10
         vbroadcastss 12($4), %zmm11
         vbroadcastss 16($4), %zmm12
         vbroadcastss 20($4), %zmm13
         vbroadcastss 24($4), %zmm14
         1:
         vmovups ($2, $0, 4), %zmm0
         vcmpps $$1, %zmm8, %zmm0, %k1
         vmulps %zmm9, %zmm0, %zmm1
         vblendmps %zmm1, %zmm0, %zmm1{%k1}
         vpxord %zmm2, %zmm2, %zmm2
         vpblendmd %zmm10, %zmm2, %zmm2{%k1}
         vpsubd %zmm11, %zmm1, %zmm3
         vpsrad $$23, %zmm3, %zmm4
         vpaddd %zmm2, %zmm4, %zmm4
         vcvtdq2ps %zmm4, %zmm4
         vpandd %zmm12, %zmm3, %zmm3
         vpaddd %zmm11, %zmm3, %zmm3
         vsubps %zmm13, %zmm3, %zmm1
         vbroadcastss 28($4), %zmm5
         vbroadcastss 32($4), %zmm6
         vfmadd213ps %zmm6, %zmm1, %zmm5
         vbroadcastss 36($4), %zmm6
         vfmadd213ps %zmm6, %zmm1, %zmm5
         vbroadcastss 40($4), %zmm6
         vfmadd213ps %zmm6, %zmm1, %zmm5
         vbroadcastss 44($4), %zmm6
         vfmadd213ps %zmm6, %zmm1, %zmm5
         vbroadcastss 48($4), %zmm6
         vfmadd213ps %zmm6, %zmm1, %zmm5
         vbroadcastss 52($4), %zmm6
         vfmadd213ps %zmm6, %zmm1, %zmm5
         vbroadcastss 56($4), %zmm6
         vfmadd213ps %zmm6, %zmm1, %zmm5
         vbroadcastss 60($4), %zmm6
         vfmadd213ps %zmm6, %zmm1, %zmm5
         vmulps %zmm1, %zmm1, %zmm2
         vmulps %zmm2, %zmm1, %zmm3
         vmulps %zmm3, %zmm5, %zmm5
         vbroadcastss 68($4), %zmm6
         vfmadd231ps %zmm6, %zmm4, %zmm5
         vfmadd231ps %zmm14, %zmm2, %zmm5
         vaddps %zmm1, %zmm5, %zmm5
         vbroadcastss 64($4), %zmm6
         vfmadd231ps %zmm6, %zmm4, %zmm5
         vbroadcastss 76($4), %zmm6
         vcmpps $$0, %zmm6, %zmm0, %k1
         vblendmps %zmm6, %zmm5, %zmm5{%k1}
         vpxord %zmm6, %zmm6, %zmm6
         vbroadcastss 72($4), %zmm7
         vcmpps $$0, %zmm6, %zmm0, %k1
         vblendmps %zmm7, %zmm5, %zmm5{%k1}
         vbroadcastss 80($4), %zmm7
         vcmpps $$1, %zmm6, %zmm0, %k1
         vblendmps %zmm7, %zmm5, %zmm5{%k1}
         vcmpps $$3, %zmm0, %zmm0, %k1
         vblendmps %zmm7, %zmm5, %zmm5{%k1}
         vmovups %zmm5, ($1, $0, 4)
         addq $$16, $0
         cmpq $3, $0
         jl 1b
         vzeroupper"
            : "=&r"(idx)
            : "r"(dst), "r"(src), "r"(vec_limit), "r"(lut)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "k1", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
    vec_limit.to_i32
  end

  # Mode: 0 = sin, 1 = cos, 2 = sincos. Returns index reached (stops early on |x| > 16384 or non-finite).

  define_trig_avx512 sin_f32_avx512_chunk, 0
  define_trig_avx512 cos_f32_avx512_chunk, 1
  define_trig_avx512 sincos_f32_avx512_chunk, 2

  @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl,+fma")]
  private def self.sigmoid_f32_avx512(dst : Pointer(Float32), src : Pointer(Float32), len : Int32) : Int32
    vec_limit = (len & ~15).to_i64
    return 0 if vec_limit == 0
    lut = SIMD::Mathematics::Detail::LUT_EXP.to_unsafe
    idx = 0_i64
    asm("xorq $0, $0
         vbroadcastss 0($4), %zmm8
         vbroadcastss 4($4), %zmm9
         vbroadcastss 8($4), %zmm10
         vbroadcastss 40($4), %zmm11
         vbroadcastss 60($4), %zmm13
         vbroadcastss 36($4), %zmm14
         vbroadcastss 68($4), %zmm15
         1:
         vmovups ($2, $0, 4), %zmm0
         vpord %zmm15, %zmm0, %zmm7
         vmaxps %zmm11, %zmm7, %zmm1
         vmulps %zmm8, %zmm1, %zmm2
         vcvtps2dq %zmm2, %zmm3
         vcvtdq2ps %zmm3, %zmm2
         vfnmadd231ps %zmm9, %zmm2, %zmm1
         vfnmadd231ps %zmm10, %zmm2, %zmm1
         vbroadcastss 12($4), %zmm4
         vbroadcastss 16($4), %zmm5
         vfmadd213ps %zmm5, %zmm1, %zmm4
         vbroadcastss 20($4), %zmm5
         vfmadd213ps %zmm5, %zmm1, %zmm4
         vbroadcastss 24($4), %zmm5
         vfmadd213ps %zmm5, %zmm1, %zmm4
         vbroadcastss 28($4), %zmm5
         vfmadd213ps %zmm5, %zmm1, %zmm4
         vbroadcastss 32($4), %zmm5
         vfmadd213ps %zmm5, %zmm1, %zmm4
         vmulps %zmm1, %zmm1, %zmm6
         vfmadd213ps %zmm1, %zmm6, %zmm4
         vaddps %zmm14, %zmm4, %zmm4
         vpsrad $$1, %zmm3, %zmm5
         vpsubd %zmm5, %zmm3, %zmm6
         vpaddd %zmm13, %zmm5, %zmm5
         vpaddd %zmm13, %zmm6, %zmm6
         vpslld $$23, %zmm5, %zmm5
         vpslld $$23, %zmm6, %zmm6
         vmulps %zmm5, %zmm4, %zmm4
         vmulps %zmm6, %zmm4, %zmm4
         vbroadcastss 52($4), %zmm5
         vpxord %zmm6, %zmm6, %zmm6
         vcmpps $$2, %zmm5, %zmm7, %k1
         vblendmps %zmm6, %zmm4, %zmm4{%k1}
         vcmpps $$3, %zmm0, %zmm0, %k1
         vblendmps %zmm0, %zmm4, %zmm4{%k1}
         vaddps %zmm14, %zmm4, %zmm5
         vcmpps $$2, %zmm0, %zmm6, %k1
         vblendmps %zmm14, %zmm4, %zmm4{%k1}
         vdivps %zmm5, %zmm4, %zmm4
         vmovups %zmm4, ($1, $0, 4)
         addq $$16, $0
         cmpq $3, $0
         jl 1b
         vzeroupper"
            : "=&r"(idx)
            : "r"(dst), "r"(src), "r"(vec_limit), "r"(lut)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "k1", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
    vec_limit.to_i32
  end

  @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl,+fma")]
  private def self.tanh_f32_avx512(dst : Pointer(Float32), src : Pointer(Float32), len : Int32) : Int32
    vec_limit = (len & ~15).to_i64
    return 0 if vec_limit == 0
    lut = SIMD::Mathematics::Detail::LUT_EXP.to_unsafe
    idx = 0_i64
    asm("xorq $0, $0
         vbroadcastss 0($4), %zmm8
         vbroadcastss 4($4), %zmm9
         vbroadcastss 8($4), %zmm10
         vbroadcastss 40($4), %zmm11
         vbroadcastss 64($4), %zmm12
         vbroadcastss 60($4), %zmm13
         vbroadcastss 36($4), %zmm14
         vbroadcastss 68($4), %zmm15
         1:
         vmovups ($2, $0, 4), %zmm0
         vpandd %zmm12, %zmm0, %zmm7
         vbroadcastss 76($4), %zmm1
         vmulps %zmm7, %zmm1, %zmm1
         vmaxps %zmm11, %zmm1, %zmm1
         vmulps %zmm8, %zmm1, %zmm2
         vcvtps2dq %zmm2, %zmm3
         vcvtdq2ps %zmm3, %zmm2
         vfnmadd231ps %zmm9, %zmm2, %zmm1
         vfnmadd231ps %zmm10, %zmm2, %zmm1
         vbroadcastss 12($4), %zmm4
         vbroadcastss 16($4), %zmm5
         vfmadd213ps %zmm5, %zmm1, %zmm4
         vbroadcastss 20($4), %zmm5
         vfmadd213ps %zmm5, %zmm1, %zmm4
         vbroadcastss 24($4), %zmm5
         vfmadd213ps %zmm5, %zmm1, %zmm4
         vbroadcastss 28($4), %zmm5
         vfmadd213ps %zmm5, %zmm1, %zmm4
         vbroadcastss 32($4), %zmm5
         vfmadd213ps %zmm5, %zmm1, %zmm4
         vmulps %zmm1, %zmm1, %zmm6
         vfmadd213ps %zmm1, %zmm6, %zmm4
         vaddps %zmm14, %zmm4, %zmm4
         vpsrad $$1, %zmm3, %zmm5
         vpsubd %zmm5, %zmm3, %zmm6
         vpaddd %zmm13, %zmm5, %zmm5
         vpaddd %zmm13, %zmm6, %zmm6
         vpslld $$23, %zmm5, %zmm5
         vpslld $$23, %zmm6, %zmm6
         vmulps %zmm5, %zmm4, %zmm4
         vmulps %zmm6, %zmm4, %zmm4
         vsubps %zmm4, %zmm14, %zmm5
         vaddps %zmm4, %zmm14, %zmm6
         vdivps %zmm6, %zmm5, %zmm4
         vmulps %zmm7, %zmm7, %zmm1
         vbroadcastss 108($4), %zmm2
         vbroadcastss 104($4), %zmm3
         vfmadd213ps %zmm3, %zmm1, %zmm2
         vbroadcastss 100($4), %zmm3
         vfmadd213ps %zmm3, %zmm1, %zmm2
         vbroadcastss 96($4), %zmm3
         vfmadd213ps %zmm3, %zmm1, %zmm2
         vbroadcastss 92($4), %zmm3
         vfmadd213ps %zmm3, %zmm1, %zmm2
         vbroadcastss 88($4), %zmm3
         vfmadd213ps %zmm3, %zmm1, %zmm2
         vbroadcastss 84($4), %zmm3
         vfmadd213ps %zmm3, %zmm1, %zmm2
         vmulps %zmm1, %zmm7, %zmm3
         vfmadd213ps %zmm7, %zmm3, %zmm2
         vbroadcastss 32($4), %zmm5
         vcmpps $$1, %zmm5, %zmm7, %k1
         vblendmps %zmm2, %zmm4, %zmm4{%k1}
         vbroadcastss 80($4), %zmm5
         vcmpps $$2, %zmm7, %zmm5, %k1
         vblendmps %zmm14, %zmm4, %zmm4{%k1}
         vpandd %zmm15, %zmm0, %zmm5
         vpord %zmm5, %zmm4, %zmm4
         vcmpps $$3, %zmm0, %zmm0, %k1
         vaddps %zmm0, %zmm0, %zmm5
         vblendmps %zmm5, %zmm4, %zmm4{%k1}
         vmovups %zmm4, ($1, $0, 4)
         addq $$16, $0
         cmpq $3, $0
         jl 1b
         vzeroupper"
            : "=&r"(idx)
            : "r"(dst), "r"(src), "r"(vec_limit), "r"(lut)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "k1", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
    vec_limit.to_i32
  end

  # ===========================================================================
  # x86-64 vectorized Float64 transcendental kernels
  # ===========================================================================

  # ============================ AVX-512F (8xF64) =============================

  {% begin %}

  @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl,+fma")]
  private def self.exp_f64_avx512(dst : Pointer(Float64), src : Pointer(Float64), len : Int32) : Int32
    vec_limit = (len & ~7).to_i64
    return 0 if vec_limit == 0
    lut = SIMD::Mathematics::Detail::LUT_EXP_F64.to_unsafe
    idx = 0_i64
    asm("xorq $0, $0
         vbroadcastsd 0($4), %zmm8
         vbroadcastsd 8($4), %zmm9
         vbroadcastsd 16($4), %zmm10
         vbroadcastsd 144($4), %zmm11
         vbroadcastsd 152($4), %zmm12
         vbroadcastsd 24($4), %zmm13
         vbroadcastsd 136($4), %zmm14
         1:
         vmovupd ($2, $0, 8), %zmm0
         vmaxpd %zmm11, %zmm0, %zmm1
         vminpd %zmm12, %zmm1, %zmm1
         vmovapd %zmm1, %zmm2
         vfmadd213pd %zmm13, %zmm8, %zmm2
         vbroadcastsd 32($4), %zmm5
         vpsubq %zmm5, %zmm2, %zmm3
         vsubpd %zmm13, %zmm2, %zmm2
         vfnmadd231pd %zmm9, %zmm2, %zmm1
         vfnmadd231pd %zmm10, %zmm2, %zmm1
         vbroadcastsd 40($4), %zmm4
         {% for off in [48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128] %}
           vbroadcastsd {{off}}($4), %zmm5
           vfmadd213pd %zmm5, %zmm1, %zmm4
         {% end %}
         vmulpd %zmm1, %zmm1, %zmm6
         vfmadd213pd %zmm1, %zmm6, %zmm4
         vaddpd %zmm14, %zmm4, %zmm4
         vpsrlq $$1, %zmm3, %zmm5
         vpsubq %zmm5, %zmm3, %zmm6
         vpsllq $$52, %zmm5, %zmm5
         vpsllq $$52, %zmm6, %zmm6
         vmulpd %zmm5, %zmm4, %zmm4
         vmulpd %zmm6, %zmm4, %zmm4
         vbroadcastsd 160($4), %zmm5
         vbroadcastsd 176($4), %zmm6
         vcmppd $$2, %zmm0, %zmm5, %k1
         vblendmpd %zmm6, %zmm4, %zmm4{{ "{".id }}%k1}
         vbroadcastsd 168($4), %zmm5
         vpxorq %zmm6, %zmm6, %zmm6
         vcmppd $$2, %zmm5, %zmm0, %k1
         vblendmpd %zmm6, %zmm4, %zmm4{{ "{".id }}%k1}
         vcmppd $$3, %zmm0, %zmm0, %k1
         vaddpd %zmm0, %zmm0, %zmm5
         vblendmpd %zmm5, %zmm4, %zmm4{{ "{".id }}%k1}
         vmovupd %zmm4, ($1, $0, 8)
         addq $$8, $0
         cmpq $3, $0
         jl 1b
         vzeroupper"
            : "=&r"(idx)
            : "r"(dst), "r"(src), "r"(vec_limit), "r"(lut)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "k1", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
    vec_limit.to_i32
  end

  @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl,+fma")]
  private def self.log_f64_avx512(dst : Pointer(Float64), src : Pointer(Float64), len : Int32) : Int32
    vec_limit = (len & ~7).to_i64
    return 0 if vec_limit == 0
    lut = SIMD::Mathematics::Detail::LUT_LOG_F64.to_unsafe
    idx = 0_i64
    asm("xorq $0, $0
         vbroadcastsd 0($4), %zmm8
         vbroadcastsd 8($4), %zmm9
         vbroadcastsd 24($4), %zmm10
         vbroadcastsd 32($4), %zmm11
         vbroadcastsd 40($4), %zmm12
         vbroadcastsd 64($4), %zmm13
         vbroadcastsd 80($4), %zmm14
         1:
         vmovupd ($2, $0, 8), %zmm0
         vcmppd $$1, %zmm8, %zmm0, %k1
         vmulpd %zmm9, %zmm0, %zmm1
         vblendmpd %zmm1, %zmm0, %zmm1{{ "{".id }}%k1}
         vpxorq %zmm2, %zmm2, %zmm2
         vbroadcastsd 16($4), %zmm5
         vblendmpd %zmm5, %zmm2, %zmm2{{ "{".id }}%k1}
         vpaddq %zmm10, %zmm1, %zmm3
         vpsrlq $$52, %zmm3, %zmm4
         vbroadcastsd 48($4), %zmm5
         vporq %zmm5, %zmm4, %zmm4
         vbroadcastsd 56($4), %zmm5
         vsubpd %zmm5, %zmm4, %zmm4
         vsubpd %zmm2, %zmm4, %zmm4
         vpandq %zmm12, %zmm3, %zmm3
         vpaddq %zmm11, %zmm3, %zmm3
         vsubpd %zmm13, %zmm3, %zmm1
         vbroadcastsd 72($4), %zmm2
         vaddpd %zmm1, %zmm2, %zmm2
         vdivpd %zmm2, %zmm1, %zmm2
         vmulpd %zmm2, %zmm2, %zmm3
         vbroadcastsd 88($4), %zmm5
         {% for off in [96, 104, 112, 120, 128, 136, 144, 152] %}
           vbroadcastsd {{off}}($4), %zmm6
           vfmadd213pd %zmm6, %zmm3, %zmm5
         {% end %}
         vmulpd %zmm3, %zmm5, %zmm5
         vmulpd %zmm1, %zmm1, %zmm6
         vmulpd %zmm14, %zmm6, %zmm6
         vaddpd %zmm6, %zmm5, %zmm5
         vmulpd %zmm2, %zmm5, %zmm5
         vbroadcastsd 168($4), %zmm3
         vfmadd231pd %zmm3, %zmm4, %zmm5
         vsubpd %zmm5, %zmm6, %zmm5
         vsubpd %zmm5, %zmm1, %zmm5
         vbroadcastsd 160($4), %zmm3
         vfmadd231pd %zmm3, %zmm4, %zmm5
         vbroadcastsd 184($4), %zmm6
         vcmppd $$0, %zmm6, %zmm0, %k1
         vblendmpd %zmm6, %zmm5, %zmm5{{ "{".id }}%k1}
         vpxorq %zmm6, %zmm6, %zmm6
         vbroadcastsd 176($4), %zmm7
         vcmppd $$0, %zmm6, %zmm0, %k1
         vblendmpd %zmm7, %zmm5, %zmm5{{ "{".id }}%k1}
         vbroadcastsd 192($4), %zmm7
         vcmppd $$1, %zmm6, %zmm0, %k1
         vblendmpd %zmm7, %zmm5, %zmm5{{ "{".id }}%k1}
         vcmppd $$3, %zmm0, %zmm0, %k1
         vblendmpd %zmm7, %zmm5, %zmm5{{ "{".id }}%k1}
         vmovupd %zmm5, ($1, $0, 8)
         addq $$8, $0
         cmpq $3, $0
         jl 1b
         vzeroupper"
            : "=&r"(idx)
            : "r"(dst), "r"(src), "r"(vec_limit), "r"(lut)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "k1", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
    vec_limit.to_i32
  end

  @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl,+fma")]
  private def self.sigmoid_f64_avx512(dst : Pointer(Float64), src : Pointer(Float64), len : Int32) : Int32
    vec_limit = (len & ~7).to_i64
    return 0 if vec_limit == 0
    lut = SIMD::Mathematics::Detail::LUT_EXP_F64.to_unsafe
    idx = 0_i64
    asm("xorq $0, $0
         vbroadcastsd 0($4), %zmm8
         vbroadcastsd 8($4), %zmm9
         vbroadcastsd 16($4), %zmm10
         vbroadcastsd 144($4), %zmm11
         vbroadcastsd 24($4), %zmm13
         vbroadcastsd 136($4), %zmm14
         vbroadcastsd 192($4), %zmm15
         1:
         vmovupd ($2, $0, 8), %zmm0
         vporq %zmm15, %zmm0, %zmm7
         vmaxpd %zmm11, %zmm7, %zmm1
         vmovapd %zmm1, %zmm2
         vfmadd213pd %zmm13, %zmm8, %zmm2
         vbroadcastsd 32($4), %zmm5
         vpsubq %zmm5, %zmm2, %zmm3
         vsubpd %zmm13, %zmm2, %zmm2
         vfnmadd231pd %zmm9, %zmm2, %zmm1
         vfnmadd231pd %zmm10, %zmm2, %zmm1
         vbroadcastsd 40($4), %zmm4
         {% for off in [48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128] %}
           vbroadcastsd {{off}}($4), %zmm5
           vfmadd213pd %zmm5, %zmm1, %zmm4
         {% end %}
         vmulpd %zmm1, %zmm1, %zmm6
         vfmadd213pd %zmm1, %zmm6, %zmm4
         vaddpd %zmm14, %zmm4, %zmm4
         vpsrlq $$1, %zmm3, %zmm5
         vpsubq %zmm5, %zmm3, %zmm6
         vpsllq $$52, %zmm5, %zmm5
         vpsllq $$52, %zmm6, %zmm6
         vmulpd %zmm5, %zmm4, %zmm4
         vmulpd %zmm6, %zmm4, %zmm4
         vbroadcastsd 168($4), %zmm5
         vpxorq %zmm6, %zmm6, %zmm6
         vcmppd $$2, %zmm5, %zmm7, %k1
         vblendmpd %zmm6, %zmm4, %zmm4{{ "{".id }}%k1}
         vcmppd $$3, %zmm0, %zmm0, %k1
         vaddpd %zmm0, %zmm0, %zmm5
         vblendmpd %zmm5, %zmm4, %zmm4{{ "{".id }}%k1}
         vaddpd %zmm14, %zmm4, %zmm5
         vcmppd $$2, %zmm0, %zmm6, %k1
         vblendmpd %zmm14, %zmm4, %zmm4{{ "{".id }}%k1}
         vdivpd %zmm5, %zmm4, %zmm4
         vmovupd %zmm4, ($1, $0, 8)
         addq $$8, $0
         cmpq $3, $0
         jl 1b
         vzeroupper"
            : "=&r"(idx)
            : "r"(dst), "r"(src), "r"(vec_limit), "r"(lut)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "k1", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
    vec_limit.to_i32
  end

  @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl,+fma")]
  private def self.tanh_f64_avx512(dst : Pointer(Float64), src : Pointer(Float64), len : Int32) : Int32
    vec_limit = (len & ~7).to_i64
    return 0 if vec_limit == 0
    lut = SIMD::Mathematics::Detail::LUT_EXP_F64.to_unsafe
    idx = 0_i64
    asm("xorq $0, $0
         vbroadcastsd 0($4), %zmm8
         vbroadcastsd 8($4), %zmm9
         vbroadcastsd 16($4), %zmm10
         vbroadcastsd 144($4), %zmm11
         vbroadcastsd 184($4), %zmm12
         vbroadcastsd 24($4), %zmm13
         vbroadcastsd 136($4), %zmm14
         vbroadcastsd 192($4), %zmm15
         1:
         vmovupd ($2, $0, 8), %zmm0
         vpandq %zmm12, %zmm0, %zmm7
         vbroadcastsd 200($4), %zmm1
         vmulpd %zmm7, %zmm1, %zmm1
         vmaxpd %zmm11, %zmm1, %zmm1
         vmovapd %zmm1, %zmm2
         vfmadd213pd %zmm13, %zmm8, %zmm2
         vbroadcastsd 32($4), %zmm5
         vpsubq %zmm5, %zmm2, %zmm3
         vsubpd %zmm13, %zmm2, %zmm2
         vfnmadd231pd %zmm9, %zmm2, %zmm1
         vfnmadd231pd %zmm10, %zmm2, %zmm1
         vbroadcastsd 40($4), %zmm4
         {% for off in [48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128] %}
           vbroadcastsd {{off}}($4), %zmm5
           vfmadd213pd %zmm5, %zmm1, %zmm4
         {% end %}
         vmulpd %zmm1, %zmm1, %zmm6
         vfmadd213pd %zmm1, %zmm6, %zmm4
         vaddpd %zmm14, %zmm4, %zmm4
         vpsrlq $$1, %zmm3, %zmm5
         vpsubq %zmm5, %zmm3, %zmm6
         vpsllq $$52, %zmm5, %zmm5
         vpsllq $$52, %zmm6, %zmm6
         vmulpd %zmm5, %zmm4, %zmm4
         vmulpd %zmm6, %zmm4, %zmm4
         vsubpd %zmm4, %zmm14, %zmm5
         vaddpd %zmm4, %zmm14, %zmm6
         vdivpd %zmm6, %zmm5, %zmm4
         vmulpd %zmm7, %zmm7, %zmm1
         vbroadcastsd 216($4), %zmm2
         {% for off in [224, 232, 240] %}
           vbroadcastsd {{off}}($4), %zmm5
           vfmadd213pd %zmm5, %zmm1, %zmm2
         {% end %}
         vmovapd %zmm14, %zmm3
         {% for off in [248, 256, 264, 272] %}
           vbroadcastsd {{off}}($4), %zmm5
           vfmadd213pd %zmm5, %zmm1, %zmm3
         {% end %}
         vdivpd %zmm3, %zmm2, %zmm2
         vmulpd %zmm1, %zmm7, %zmm3
         vfmadd213pd %zmm7, %zmm3, %zmm2
         vbroadcastsd 128($4), %zmm5
         vcmppd $$1, %zmm5, %zmm7, %k1
         vblendmpd %zmm2, %zmm4, %zmm4{{ "{".id }}%k1}
         vbroadcastsd 208($4), %zmm5
         vcmppd $$2, %zmm7, %zmm5, %k1
         vblendmpd %zmm14, %zmm4, %zmm4{{ "{".id }}%k1}
         vpandq %zmm15, %zmm0, %zmm5
         vporq %zmm5, %zmm4, %zmm4
         vcmppd $$3, %zmm0, %zmm0, %k1
         vaddpd %zmm0, %zmm0, %zmm5
         vblendmpd %zmm5, %zmm4, %zmm4{{ "{".id }}%k1}
         vmovupd %zmm4, ($1, $0, 8)
         addq $$8, $0
         cmpq $3, $0
         jl 1b
         vzeroupper"
            : "=&r"(idx)
            : "r"(dst), "r"(src), "r"(vec_limit), "r"(lut)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "k1", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
    vec_limit.to_i32
  end

  {% end %}

  # ===================== Float64 trig kernels (AVX-512) ======================

  # :nodoc:
  macro define_trig_f64_avx512(fn_name, mode)
    @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl,+fma")]
    private def self.{{fn_name.id}}({% if mode == 2 %}sin_dst : Pointer(Float64), cos_dst : Pointer(Float64){% else %}dst : Pointer(Float64){% end %}, src : Pointer(Float64), start_idx : Int32, vec_limit : Int32) : Int32
      lut = SIMD::Mathematics::Detail::LUT_TRIG_F64.to_unsafe
      start_i64 = start_idx.to_i64
      idx = 0_i64
      limit_i64 = vec_limit.to_i64
      mask_tmp = 0_u32
      asm("movq $6, $0
           vbroadcastsd 0($5), %zmm8
           vbroadcastsd 8($5), %zmm9
           vbroadcastsd 16($5), %zmm10
           vbroadcastsd 24($5), %zmm11
           vbroadcastsd 32($5), %zmm12
           vbroadcastsd 40($5), %zmm13
           vbroadcastsd 48($5), %zmm14
           vbroadcastsd 56($5), %zmm15
           1:
           cmpq $4, $0
           jge 2f
           vmovupd ($3, $0, 8), %zmm0
           vpandq %zmm8, %zmm0, %zmm1
           vcmppd $$2, %zmm10, %zmm1, %k1
           kmovw %k1, $1
           cmpl $$0xFF, $1
           jne 2f
           vmovapd %zmm1, %zmm2
           vfmadd213pd %zmm12, %zmm11, %zmm2
           vmovdqa64 %zmm2, %zmm3
           vsubpd %zmm12, %zmm2, %zmm2
           vfnmadd231pd %zmm13, %zmm2, %zmm1
           vfnmadd231pd %zmm14, %zmm2, %zmm1
           vfnmadd231pd %zmm15, %zmm2, %zmm1
           vmulpd %zmm1, %zmm1, %zmm2
           vbroadcastsd 120($5), %zmm4
           {% for off in [112, 104, 96, 88, 80, 72, 64] %}
             vbroadcastsd {{off}}($5), %zmm5
             vfmadd213pd %zmm5, %zmm2, %zmm4
           {% end %}
           vmulpd %zmm2, %zmm1, %zmm5
           vfmadd213pd %zmm1, %zmm5, %zmm4
           vbroadcastsd 184($5), %zmm5
           {% for off in [176, 168, 160, 152, 144, 136, 128, 192, 200] %}
             vbroadcastsd {{off}}($5), %zmm6
             vfmadd213pd %zmm6, %zmm2, %zmm5
           {% end %}
           vbroadcastsd 208($5), %zmm6
           vptestmq %zmm6, %zmm3, %k1
           {% if mode == 0 || mode == 2 %}
             vblendmpd %zmm5, %zmm4, %zmm7{{ "{".id }}%k1}
             vbroadcastsd 216($5), %zmm1
             vpandq %zmm1, %zmm3, %zmm2
             vpsllq $$62, %zmm2, %zmm2
             vpandq %zmm9, %zmm0, %zmm0
             vpxorq %zmm0, %zmm2, %zmm2
             vpxorq %zmm2, %zmm7, %zmm7
             vmovupd %zmm7, ($2, $0, 8)
           {% end %}
           {% if mode == 1 || mode == 2 %}
             vblendmpd %zmm4, %zmm5, %zmm7{{ "{".id }}%k1}
             vpaddq %zmm6, %zmm3, %zmm2
             vbroadcastsd 216($5), %zmm1
             vpandq %zmm1, %zmm2, %zmm2
             vpsllq $$62, %zmm2, %zmm2
             vpxorq %zmm2, %zmm7, %zmm7
             {% if mode == 2 %}
               vmovupd %zmm7, ($7, $0, 8)
             {% else %}
               vmovupd %zmm7, ($2, $0, 8)
             {% end %}
           {% end %}
           addq $$8, $0
           jmp 1b
           2:
           vzeroupper"
              : "=&r"(idx), "=&r"(mask_tmp)
              : "r"({% if mode == 2 %}sin_dst{% else %}dst{% end %}), "r"(src), "r"(limit_i64), "r"(lut), "r"(start_i64){% if mode == 2 %}, "r"(cos_dst){% end %}
              : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "k1", "cc", "memory" : "volatile")
      SIMD::X86.finish_win64_avx
      idx.to_i32
    end
  end

  define_trig_f64_avx512 sin_f64_avx512_chunk, 0
  define_trig_f64_avx512 cos_f64_avx512_chunk, 1
  define_trig_f64_avx512 sincos_f64_avx512_chunk, 2

  # ===========================================================================
  # x86-64 ML activations: GELU (f32/f64) and softmax pass kernels
  # ===========================================================================

  # ========================== GELU Float32 ===================================

  @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl,+fma")]
  private def self.gelu_f32_avx512(dst : Pointer(Float32), src : Pointer(Float32), len : Int32) : Int32
    vec_limit = (len & ~15).to_i64
    return 0 if vec_limit == 0
    lut = SIMD::Mathematics::Detail::LUT_EXP.to_unsafe
    idx = 0_i64
    asm("xorq $0, $0
         vbroadcastss 0($4), %zmm8
         vbroadcastss 4($4), %zmm9
         vbroadcastss 8($4), %zmm10
         vbroadcastss 40($4), %zmm11
         vbroadcastss 64($4), %zmm12
         vbroadcastss 60($4), %zmm13
         vbroadcastss 36($4), %zmm14
         vbroadcastss 112($4), %zmm15
         1:
         vmovups ($2, $0, 4), %zmm0
         vpandd %zmm12, %zmm0, %zmm7
         vmulps %zmm7, %zmm7, %zmm1
         vmulps %zmm7, %zmm1, %zmm1
         vbroadcastss 116($4), %zmm2
         vfmadd231ps %zmm2, %zmm1, %zmm7
         vmulps %zmm15, %zmm7, %zmm7
         vmaxps %zmm11, %zmm7, %zmm1
         vmulps %zmm8, %zmm1, %zmm2
         vcvtps2dq %zmm2, %zmm3
         vcvtdq2ps %zmm3, %zmm2
         vfnmadd231ps %zmm9, %zmm2, %zmm1
         vfnmadd231ps %zmm10, %zmm2, %zmm1
         vbroadcastss 12($4), %zmm4
         vbroadcastss 16($4), %zmm5
         vfmadd213ps %zmm5, %zmm1, %zmm4
         vbroadcastss 20($4), %zmm5
         vfmadd213ps %zmm5, %zmm1, %zmm4
         vbroadcastss 24($4), %zmm5
         vfmadd213ps %zmm5, %zmm1, %zmm4
         vbroadcastss 28($4), %zmm5
         vfmadd213ps %zmm5, %zmm1, %zmm4
         vbroadcastss 32($4), %zmm5
         vfmadd213ps %zmm5, %zmm1, %zmm4
         vmulps %zmm1, %zmm1, %zmm6
         vfmadd213ps %zmm1, %zmm6, %zmm4
         vaddps %zmm14, %zmm4, %zmm4
         vpsrad $$1, %zmm3, %zmm5
         vpsubd %zmm5, %zmm3, %zmm6
         vpaddd %zmm13, %zmm5, %zmm5
         vpaddd %zmm13, %zmm6, %zmm6
         vpslld $$23, %zmm5, %zmm5
         vpslld $$23, %zmm6, %zmm6
         vmulps %zmm5, %zmm4, %zmm4
         vmulps %zmm6, %zmm4, %zmm4
         vbroadcastss 52($4), %zmm5
         vpxord %zmm6, %zmm6, %zmm6
         vcmpps $$2, %zmm5, %zmm7, %k1
         vblendmps %zmm6, %zmm4, %zmm4{%k1}
         vaddps %zmm14, %zmm4, %zmm5
         vmulps %zmm0, %zmm4, %zmm4
         vcmpps $$2, %zmm0, %zmm6, %k1
         vblendmps %zmm0, %zmm4, %zmm4{%k1}
         vdivps %zmm5, %zmm4, %zmm4
         vbroadcastss 120($4), %zmm5
         vcmpps $$2, %zmm0, %zmm5, %k1
         vblendmps %zmm0, %zmm4, %zmm4{%k1}
         vbroadcastss 124($4), %zmm5
         vcmpps $$2, %zmm5, %zmm0, %k1
         vblendmps %zmm6, %zmm4, %zmm4{%k1}
         vcmpps $$3, %zmm0, %zmm0, %k1
         vaddps %zmm0, %zmm0, %zmm5
         vblendmps %zmm5, %zmm4, %zmm4{%k1}
         vmovups %zmm4, ($1, $0, 4)
         addq $$16, $0
         cmpq $3, $0
         jl 1b
         vzeroupper"
            : "=&r"(idx)
            : "r"(dst), "r"(src), "r"(vec_limit), "r"(lut)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "k1", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
    vec_limit.to_i32
  end

  # ========================== GELU Float64 ===================================

  {% begin %}

  @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl,+fma")]
  private def self.gelu_f64_avx512(dst : Pointer(Float64), src : Pointer(Float64), len : Int32) : Int32
    vec_limit = (len & ~7).to_i64
    return 0 if vec_limit == 0
    lut = SIMD::Mathematics::Detail::LUT_EXP_F64.to_unsafe
    idx = 0_i64
    asm("xorq $0, $0
         vbroadcastsd 0($4), %zmm8
         vbroadcastsd 8($4), %zmm9
         vbroadcastsd 16($4), %zmm10
         vbroadcastsd 144($4), %zmm11
         vbroadcastsd 184($4), %zmm12
         vbroadcastsd 24($4), %zmm13
         vbroadcastsd 136($4), %zmm14
         vbroadcastsd 280($4), %zmm15
         1:
         vmovupd ($2, $0, 8), %zmm0
         vpandq %zmm12, %zmm0, %zmm7
         vmulpd %zmm7, %zmm7, %zmm1
         vmulpd %zmm7, %zmm1, %zmm1
         vbroadcastsd 288($4), %zmm2
         vfmadd231pd %zmm2, %zmm1, %zmm7
         vmulpd %zmm15, %zmm7, %zmm7
         vmaxpd %zmm11, %zmm7, %zmm1
         vmovapd %zmm1, %zmm2
         vfmadd213pd %zmm13, %zmm8, %zmm2
         vbroadcastsd 32($4), %zmm5
         vpsubq %zmm5, %zmm2, %zmm3
         vsubpd %zmm13, %zmm2, %zmm2
         vfnmadd231pd %zmm9, %zmm2, %zmm1
         vfnmadd231pd %zmm10, %zmm2, %zmm1
         vbroadcastsd 40($4), %zmm4
         {% for off in [48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128] %}
           vbroadcastsd {{off}}($4), %zmm5
           vfmadd213pd %zmm5, %zmm1, %zmm4
         {% end %}
         vmulpd %zmm1, %zmm1, %zmm6
         vfmadd213pd %zmm1, %zmm6, %zmm4
         vaddpd %zmm14, %zmm4, %zmm4
         vpsrlq $$1, %zmm3, %zmm5
         vpsubq %zmm5, %zmm3, %zmm6
         vpsllq $$52, %zmm5, %zmm5
         vpsllq $$52, %zmm6, %zmm6
         vmulpd %zmm5, %zmm4, %zmm4
         vmulpd %zmm6, %zmm4, %zmm4
         vbroadcastsd 168($4), %zmm5
         vpxorq %zmm6, %zmm6, %zmm6
         vcmppd $$2, %zmm5, %zmm7, %k1
         vblendmpd %zmm6, %zmm4, %zmm4{{ "{".id }}%k1}
         vaddpd %zmm14, %zmm4, %zmm5
         vmulpd %zmm0, %zmm4, %zmm4
         vcmppd $$2, %zmm0, %zmm6, %k1
         vblendmpd %zmm0, %zmm4, %zmm4{{ "{".id }}%k1}
         vdivpd %zmm5, %zmm4, %zmm4
         vbroadcastsd 296($4), %zmm5
         vcmppd $$2, %zmm0, %zmm5, %k1
         vblendmpd %zmm0, %zmm4, %zmm4{{ "{".id }}%k1}
         vbroadcastsd 304($4), %zmm5
         vcmppd $$2, %zmm5, %zmm0, %k1
         vblendmpd %zmm6, %zmm4, %zmm4{{ "{".id }}%k1}
         vcmppd $$3, %zmm0, %zmm0, %k1
         vaddpd %zmm0, %zmm0, %zmm5
         vblendmpd %zmm5, %zmm4, %zmm4{{ "{".id }}%k1}
         vmovupd %zmm4, ($1, $0, 8)
         addq $$8, $0
         cmpq $3, $0
         jl 1b
         vzeroupper"
            : "=&r"(idx)
            : "r"(dst), "r"(src), "r"(vec_limit), "r"(lut)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "k1", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
    vec_limit.to_i32
  end

  {% end %}

  # ===================== Softmax Float32 pass kernels ========================

  @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl")]
  private def self.softmax_max_f32_avx512(src : Pointer(Float32), len : Int32) : Float32
    vec_limit = (len & ~15).to_i64
    return -Float32::INFINITY if vec_limit == 0
    out_val = -Float32::INFINITY
    out_ptr = pointerof(out_val)
    idx = 0_i64
    nan_mask = 0_u32
    asm("vmovups ($2), %zmm0
         vcmpps $$3, %zmm0, %zmm0, %k2
         movq $$16, $0
         1:
         cmpq $3, $0
         jge 2f
         vmovups ($2, $0, 4), %zmm1
         vcmpps $$3, %zmm1, %zmm1, %k1
         korw %k1, %k2, %k2
         vmaxps %zmm1, %zmm0, %zmm0
         addq $$16, $0
         jmp 1b
         2:
         vextractf64x4 $$1, %zmm0, %ymm1
         vmaxps %ymm1, %ymm0, %ymm0
         vextractf128 $$1, %ymm0, %xmm1
         vmaxps %xmm1, %xmm0, %xmm0
         vmovhlps %xmm0, %xmm0, %xmm1
         vmaxps %xmm1, %xmm0, %xmm0
         vshufps $$1, %xmm0, %xmm0, %xmm1
         vmaxss %xmm1, %xmm0, %xmm0
         vmovss %xmm0, ($4)
         kmovw %k2, $1
         vzeroupper"
            : "=&r"(idx), "=&r"(nan_mask)
            : "r"(src), "r"(vec_limit), "r"(out_ptr)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "k1", "k2", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
    nan_mask != 0_u32 ? Float32::NAN : out_val
  end

  @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl")]
  private def self.softmax_sub_f32_avx512(dst : Pointer(Float32), src : Pointer(Float32), len : Int32, val : Float32) : Int32
    vec_limit = (len & ~15).to_i64
    return 0 if vec_limit == 0
    v = val
    v_ptr = pointerof(v)
    idx = 0_i64
    asm("xorq $0, $0
         vbroadcastss ($4), %zmm1
         1:
         vmovups ($2, $0, 4), %zmm0
         vsubps %zmm1, %zmm0, %zmm0
         vmovups %zmm0, ($1, $0, 4)
         addq $$16, $0
         cmpq $3, $0
         jl 1b
         vzeroupper"
            : "=&r"(idx)
            : "r"(dst), "r"(src), "r"(vec_limit), "r"(v_ptr)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
    vec_limit.to_i32
  end

  @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl")]
  private def self.softmax_sum_f32_avx512(src : Pointer(Float32), len : Int32) : Float64
    vec_limit = (len & ~15).to_i64
    return 0.0_f64 if vec_limit == 0
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    idx = 0_i64
    asm("xorq $0, $0
         vxorpd %zmm3, %zmm3, %zmm3
         vxorpd %zmm4, %zmm4, %zmm4
         1:
         vmovups ($1, $0, 4), %ymm0
         vcvtps2pd %ymm0, %zmm1
         vaddpd %zmm1, %zmm3, %zmm3
         vmovups 32($1, $0, 4), %ymm0
         vcvtps2pd %ymm0, %zmm2
         vaddpd %zmm2, %zmm4, %zmm4
         addq $$16, $0
         cmpq $2, $0
         jl 1b
         vaddpd %zmm4, %zmm3, %zmm0
         vextractf64x4 $$1, %zmm0, %ymm1
         vaddpd %ymm1, %ymm0, %ymm0
         vextractf128 $$1, %ymm0, %xmm1
         vaddpd %xmm1, %xmm0, %xmm0
         vunpckhpd %xmm0, %xmm0, %xmm1
         vaddsd %xmm1, %xmm0, %xmm0
         vmovsd %xmm0, ($3)
         vzeroupper"
            : "=&r"(idx)
            : "r"(src), "r"(vec_limit), "r"(out_ptr)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
    out_val
  end

  @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl")]
  private def self.softmax_scale_f32_avx512(dst : Pointer(Float32), len : Int32, scale : Float32) : Int32
    vec_limit = (len & ~15).to_i64
    return 0 if vec_limit == 0
    sc = scale
    sc_ptr = pointerof(sc)
    idx = 0_i64
    asm("xorq $0, $0
         vbroadcastss ($3), %zmm1
         1:
         vmovups ($1, $0, 4), %zmm0
         vmulps %zmm1, %zmm0, %zmm0
         vmovups %zmm0, ($1, $0, 4)
         addq $$16, $0
         cmpq $2, $0
         jl 1b
         vzeroupper"
            : "=&r"(idx)
            : "r"(dst), "r"(vec_limit), "r"(sc_ptr)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
    vec_limit.to_i32
  end

  # ===================== Softmax Float64 pass kernels ========================

  @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl")]
  private def self.softmax_max_f64_avx512(src : Pointer(Float64), len : Int32) : Float64
    vec_limit = (len & ~7).to_i64
    return -Float64::INFINITY if vec_limit == 0
    out_val = -Float64::INFINITY
    out_ptr = pointerof(out_val)
    idx = 0_i64
    nan_mask = 0_u32
    asm("vmovupd ($2), %zmm0
         vcmppd $$3, %zmm0, %zmm0, %k2
         movq $$8, $0
         1:
         cmpq $3, $0
         jge 2f
         vmovupd ($2, $0, 8), %zmm1
         vcmppd $$3, %zmm1, %zmm1, %k1
         korw %k1, %k2, %k2
         vmaxpd %zmm1, %zmm0, %zmm0
         addq $$8, $0
         jmp 1b
         2:
         vextractf64x4 $$1, %zmm0, %ymm1
         vmaxpd %ymm1, %ymm0, %ymm0
         vextractf128 $$1, %ymm0, %xmm1
         vmaxpd %xmm1, %xmm0, %xmm0
         vunpckhpd %xmm0, %xmm0, %xmm1
         vmaxsd %xmm1, %xmm0, %xmm0
         vmovsd %xmm0, ($4)
         kmovw %k2, $1
         vzeroupper"
            : "=&r"(idx), "=&r"(nan_mask)
            : "r"(src), "r"(vec_limit), "r"(out_ptr)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "k1", "k2", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
    nan_mask != 0_u32 ? Float64::NAN : out_val
  end

  @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl")]
  private def self.softmax_sub_f64_avx512(dst : Pointer(Float64), src : Pointer(Float64), len : Int32, val : Float64) : Int32
    vec_limit = (len & ~7).to_i64
    return 0 if vec_limit == 0
    v = val
    v_ptr = pointerof(v)
    idx = 0_i64
    asm("xorq $0, $0
         vbroadcastsd ($4), %zmm1
         1:
         vmovupd ($2, $0, 8), %zmm0
         vsubpd %zmm1, %zmm0, %zmm0
         vmovupd %zmm0, ($1, $0, 8)
         addq $$8, $0
         cmpq $3, $0
         jl 1b
         vzeroupper"
            : "=&r"(idx)
            : "r"(dst), "r"(src), "r"(vec_limit), "r"(v_ptr)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
    vec_limit.to_i32
  end

  @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl")]
  private def self.softmax_sum_f64_avx512(src : Pointer(Float64), len : Int32) : Float64
    vec_limit = (len & ~7).to_i64
    return 0.0_f64 if vec_limit == 0
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    idx = 0_i64
    asm("xorq $0, $0
         vxorpd %zmm0, %zmm0, %zmm0
         1:
         vaddpd ($1, $0, 8), %zmm0, %zmm0
         addq $$8, $0
         cmpq $2, $0
         jl 1b
         vextractf64x4 $$1, %zmm0, %ymm1
         vaddpd %ymm1, %ymm0, %ymm0
         vextractf128 $$1, %ymm0, %xmm1
         vaddpd %xmm1, %xmm0, %xmm0
         vunpckhpd %xmm0, %xmm0, %xmm1
         vaddsd %xmm1, %xmm0, %xmm0
         vmovsd %xmm0, ($3)
         vzeroupper"
            : "=&r"(idx)
            : "r"(src), "r"(vec_limit), "r"(out_ptr)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
    out_val
  end

  @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl")]
  private def self.softmax_scale_f64_avx512(dst : Pointer(Float64), len : Int32, scale : Float64) : Int32
    vec_limit = (len & ~7).to_i64
    return 0 if vec_limit == 0
    sc = scale
    sc_ptr = pointerof(sc)
    idx = 0_i64
    asm("xorq $0, $0
         vbroadcastsd ($3), %zmm1
         1:
         vmovupd ($1, $0, 8), %zmm0
         vmulpd %zmm1, %zmm0, %zmm0
         vmovupd %zmm0, ($1, $0, 8)
         addq $$8, $0
         cmpq $2, $0
         jl 1b
         vzeroupper"
            : "=&r"(idx)
            : "r"(dst), "r"(vec_limit), "r"(sc_ptr)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
    vec_limit.to_i32
  end
end
