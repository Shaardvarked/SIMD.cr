# Track 4 Wave 3: x86-64 Vectorized Float32 Transcendental Kernels (`SIMD::Math`).
#
# Implements AVX-512F (16xF32), AVX2+FMA / AVX2 (8xF32), and SSE4.1 / SSE2 (4xF32).

module SIMD::Math
  # :nodoc:
  macro define_trig_avx512(fn_name, mode)
    @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl,+fma")]
    private def self.{{fn_name.id}}({% if mode == 2 %}sin_dst : Pointer(Float32), cos_dst : Pointer(Float32){% else %}dst : Pointer(Float32){% end %}, src : Pointer(Float32), start_idx : Int32, vec_limit : Int32) : Int32
      lut = SIMD::MathDetail::LUT_TRIG.to_unsafe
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
      idx.to_i32
    end
  end

  # :nodoc:
  macro define_avx2_kernels(suffix, target_feat, use_fma)
    @[TargetFeature({{target_feat}})]
    private def self.exp_f32_{{suffix.id}}(dst : Pointer(Float32), src : Pointer(Float32), len : Int32) : Int32
      vec_limit = (len & ~7).to_i64
      return 0 if vec_limit == 0
      lut = SIMD::MathDetail::LUT_EXP.to_unsafe
      idx = 0_i64
      asm("xorq $0, $0
           vbroadcastss 0($4), %ymm8
           vbroadcastss 4($4), %ymm9
           vbroadcastss 8($4), %ymm10
           vbroadcastss 40($4), %ymm11
           vbroadcastss 44($4), %ymm12
           vbroadcastss 60($4), %ymm13
           vbroadcastss 36($4), %ymm14
           1:
           vmovups ($2, $0, 4), %ymm0
           vmaxps %ymm11, %ymm0, %ymm1
           vminps %ymm12, %ymm1, %ymm1
           vmulps %ymm8, %ymm1, %ymm2
           vcvtps2dq %ymm2, %ymm3
           vcvtdq2ps %ymm3, %ymm2
           {% if use_fma %}
             vfnmadd231ps %ymm9, %ymm2, %ymm1
             vfnmadd231ps %ymm10, %ymm2, %ymm1
             vbroadcastss 12($4), %ymm4
             vbroadcastss 16($4), %ymm5
             vfmadd213ps %ymm5, %ymm1, %ymm4
             vbroadcastss 20($4), %ymm5
             vfmadd213ps %ymm5, %ymm1, %ymm4
             vbroadcastss 24($4), %ymm5
             vfmadd213ps %ymm5, %ymm1, %ymm4
             vbroadcastss 28($4), %ymm5
             vfmadd213ps %ymm5, %ymm1, %ymm4
             vbroadcastss 32($4), %ymm5
             vfmadd213ps %ymm5, %ymm1, %ymm4
             vmulps %ymm1, %ymm1, %ymm6
             vfmadd213ps %ymm1, %ymm6, %ymm4
           {% else %}
             vmulps %ymm9, %ymm2, %ymm5
             vsubps %ymm5, %ymm1, %ymm1
             vmulps %ymm10, %ymm2, %ymm5
             vsubps %ymm5, %ymm1, %ymm1
             vbroadcastss 12($4), %ymm4
             vbroadcastss 16($4), %ymm5
             vmulps %ymm1, %ymm4, %ymm4
             vaddps %ymm5, %ymm4, %ymm4
             vbroadcastss 20($4), %ymm5
             vmulps %ymm1, %ymm4, %ymm4
             vaddps %ymm5, %ymm4, %ymm4
             vbroadcastss 24($4), %ymm5
             vmulps %ymm1, %ymm4, %ymm4
             vaddps %ymm5, %ymm4, %ymm4
             vbroadcastss 28($4), %ymm5
             vmulps %ymm1, %ymm4, %ymm4
             vaddps %ymm5, %ymm4, %ymm4
             vbroadcastss 32($4), %ymm5
             vmulps %ymm1, %ymm4, %ymm4
             vaddps %ymm5, %ymm4, %ymm4
             vmulps %ymm1, %ymm1, %ymm6
             vmulps %ymm6, %ymm4, %ymm4
             vaddps %ymm1, %ymm4, %ymm4
           {% end %}
           vaddps %ymm14, %ymm4, %ymm4
           vpsrad $$1, %ymm3, %ymm5
           vpsubd %ymm5, %ymm3, %ymm6
           vpaddd %ymm13, %ymm5, %ymm5
           vpaddd %ymm13, %ymm6, %ymm6
           vpslld $$23, %ymm5, %ymm5
           vpslld $$23, %ymm6, %ymm6
           vmulps %ymm5, %ymm4, %ymm4
           vmulps %ymm6, %ymm4, %ymm4
           vbroadcastss 48($4), %ymm5
           vbroadcastss 56($4), %ymm6
           vcmpps $$2, %ymm0, %ymm5, %ymm7
           vblendvps %ymm7, %ymm6, %ymm4, %ymm4
           vbroadcastss 52($4), %ymm5
           vpxor %ymm6, %ymm6, %ymm6
           vcmpps $$2, %ymm5, %ymm0, %ymm7
           vblendvps %ymm7, %ymm6, %ymm4, %ymm4
           vcmpps $$3, %ymm0, %ymm0, %ymm7
           vaddps %ymm0, %ymm0, %ymm5
           vblendvps %ymm7, %ymm5, %ymm4, %ymm4
           vmovups %ymm4, ($1, $0, 4)
           addq $$8, $0
           cmpq $3, $0
           jl 1b
           vzeroupper"
              : "=&r"(idx)
              : "r"(dst), "r"(src), "r"(vec_limit), "r"(lut)
              : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
      vec_limit.to_i32
    end


    @[TargetFeature({{target_feat}})]
    private def self.log_f32_{{suffix.id}}(dst : Pointer(Float32), src : Pointer(Float32), len : Int32) : Int32
      vec_limit = (len & ~7).to_i64
      return 0 if vec_limit == 0
      lut = SIMD::MathDetail::LUT_LOG.to_unsafe
      idx = 0_i64
      asm("xorq $0, $0
           vbroadcastss 0($4), %ymm8
           vbroadcastss 4($4), %ymm9
           vbroadcastss 8($4), %ymm10
           vbroadcastss 12($4), %ymm11
           vbroadcastss 16($4), %ymm12
           vbroadcastss 20($4), %ymm13
           vbroadcastss 24($4), %ymm14
           1:
           vmovups ($2, $0, 4), %ymm0
           vcmpps $$1, %ymm8, %ymm0, %ymm7
           vmulps %ymm9, %ymm0, %ymm1
           vblendvps %ymm7, %ymm1, %ymm0, %ymm1
           vpand %ymm7, %ymm10, %ymm2
           vpsubd %ymm11, %ymm1, %ymm3
           vpsrad $$23, %ymm3, %ymm4
           vpaddd %ymm2, %ymm4, %ymm4
           vcvtdq2ps %ymm4, %ymm4
           vpand %ymm12, %ymm3, %ymm3
           vpaddd %ymm11, %ymm3, %ymm3
           vsubps %ymm13, %ymm3, %ymm1
           vbroadcastss 28($4), %ymm5
           {% for off in [32, 36, 40, 44, 48, 52, 56, 60] %}
             vbroadcastss {{off}}($4), %ymm6
             {% if use_fma %}
               vfmadd213ps %ymm6, %ymm1, %ymm5
             {% else %}
               vmulps %ymm1, %ymm5, %ymm5
               vaddps %ymm6, %ymm5, %ymm5
             {% end %}
           {% end %}
           vmulps %ymm1, %ymm1, %ymm2
           vmulps %ymm2, %ymm1, %ymm3
           vmulps %ymm3, %ymm5, %ymm5
           vbroadcastss 68($4), %ymm6
           {% if use_fma %}
             vfmadd231ps %ymm6, %ymm4, %ymm5
             vfmadd231ps %ymm14, %ymm2, %ymm5
             vaddps %ymm1, %ymm5, %ymm5
             vbroadcastss 64($4), %ymm6
             vfmadd231ps %ymm6, %ymm4, %ymm5
           {% else %}
             vmulps %ymm6, %ymm4, %ymm6
             vaddps %ymm6, %ymm5, %ymm5
             vmulps %ymm14, %ymm2, %ymm6
             vaddps %ymm6, %ymm5, %ymm5
             vaddps %ymm1, %ymm5, %ymm5
             vbroadcastss 64($4), %ymm6
             vmulps %ymm6, %ymm4, %ymm6
             vaddps %ymm6, %ymm5, %ymm5
           {% end %}
           vbroadcastss 76($4), %ymm6
           vcmpps $$0, %ymm6, %ymm0, %ymm7
           vblendvps %ymm7, %ymm6, %ymm5, %ymm5
           vpxor %ymm6, %ymm6, %ymm6
           vbroadcastss 72($4), %ymm3
           vcmpps $$0, %ymm6, %ymm0, %ymm7
           vblendvps %ymm7, %ymm3, %ymm5, %ymm5
           vbroadcastss 80($4), %ymm3
           vcmpps $$1, %ymm6, %ymm0, %ymm7
           vblendvps %ymm7, %ymm3, %ymm5, %ymm5
           vcmpps $$3, %ymm0, %ymm0, %ymm7
           vblendvps %ymm7, %ymm3, %ymm5, %ymm5
           vmovups %ymm5, ($1, $0, 4)
           addq $$8, $0
           cmpq $3, $0
           jl 1b
           vzeroupper"
              : "=&r"(idx)
              : "r"(dst), "r"(src), "r"(vec_limit), "r"(lut)
              : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
      vec_limit.to_i32
    end

    {% for trig_cfg in [{:sin, 0}, {:cos, 1}, {:sincos, 2}] %}
      {% tname = trig_cfg[0] %}
      {% mode = trig_cfg[1] %}
      @[TargetFeature({{target_feat}})]
      private def self.{{tname.id}}_f32_{{suffix.id}}_chunk({% if mode == 2 %}sin_dst : Pointer(Float32), cos_dst : Pointer(Float32){% else %}dst : Pointer(Float32){% end %}, src : Pointer(Float32), start_idx : Int32, vec_limit : Int32) : Int32
        lut = SIMD::MathDetail::LUT_TRIG.to_unsafe
        start_i64 = start_idx.to_i64
        idx = 0_i64
        limit_i64 = vec_limit.to_i64
        mask_tmp = 0_u32
        asm("movq $6, $0
             vbroadcastss 0($5), %ymm8
             vbroadcastss 4($5), %ymm9
             vbroadcastss 8($5), %ymm10
             vbroadcastss 12($5), %ymm11
             vbroadcastss 16($5), %ymm12
             vbroadcastss 20($5), %ymm13
             vbroadcastss 24($5), %ymm14
             vbroadcastss 28($5), %ymm15
             1:
             cmpq $4, $0
             jge 2f
             vmovups ($3, $0, 4), %ymm0
             vpand %ymm8, %ymm0, %ymm1
             vcmpps $$2, %ymm10, %ymm1, %ymm2
             vmovmskps %ymm2, $1
             cmpl $$0xFF, $1
             jne 2f
             vmulps %ymm11, %ymm1, %ymm2
             vcvtps2dq %ymm2, %ymm3
             vcvtdq2ps %ymm3, %ymm2
             {% if use_fma %}
               vfnmadd231ps %ymm12, %ymm2, %ymm1
               vfnmadd231ps %ymm13, %ymm2, %ymm1
               vfnmadd231ps %ymm14, %ymm2, %ymm1
               vfnmadd231ps %ymm15, %ymm2, %ymm1
             {% else %}
               vmulps %ymm12, %ymm2, %ymm4
               vsubps %ymm4, %ymm1, %ymm1
               vmulps %ymm13, %ymm2, %ymm4
               vsubps %ymm4, %ymm1, %ymm1
               vmulps %ymm14, %ymm2, %ymm4
               vsubps %ymm4, %ymm1, %ymm1
               vmulps %ymm15, %ymm2, %ymm4
               vsubps %ymm4, %ymm1, %ymm1
             {% end %}
             vmulps %ymm1, %ymm1, %ymm2
             vbroadcastss 44($5), %ymm4
             {% for off in [40, 36, 32] %}
               vbroadcastss {{off}}($5), %ymm5
               {% if use_fma %}
                 vfmadd213ps %ymm5, %ymm2, %ymm4
               {% else %}
                 vmulps %ymm2, %ymm4, %ymm4
                 vaddps %ymm5, %ymm4, %ymm4
               {% end %}
             {% end %}
             vmulps %ymm2, %ymm1, %ymm5
             {% if use_fma %}
               vfmadd213ps %ymm1, %ymm5, %ymm4
             {% else %}
               vmulps %ymm5, %ymm4, %ymm4
               vaddps %ymm1, %ymm4, %ymm4
             {% end %}
             vbroadcastss 60($5), %ymm5
             {% for off in [56, 52, 48, 64, 68] %}
               vbroadcastss {{off}}($5), %ymm6
               {% if use_fma %}
                 vfmadd213ps %ymm6, %ymm2, %ymm5
               {% else %}
                 vmulps %ymm2, %ymm5, %ymm5
                 vaddps %ymm6, %ymm5, %ymm5
               {% end %}
             {% end %}
             vbroadcastss 72($5), %ymm6
             vpand %ymm6, %ymm3, %ymm2
             vpslld $$31, %ymm2, %ymm2
             {% if mode == 0 || mode == 2 %}
               vblendvps %ymm2, %ymm5, %ymm4, %ymm7
               vbroadcastss 76($5), %ymm1
               vpand %ymm1, %ymm3, %ymm1
               vpslld $$30, %ymm1, %ymm1
               vpand %ymm9, %ymm0, %ymm0
               vpxor %ymm0, %ymm1, %ymm1
               vpxor %ymm1, %ymm7, %ymm7
               vmovups %ymm7, ($2, $0, 4)
             {% end %}
             {% if mode == 1 || mode == 2 %}
               vblendvps %ymm2, %ymm4, %ymm5, %ymm7
               vpaddd %ymm6, %ymm3, %ymm1
               vbroadcastss 76($5), %ymm6
               vpand %ymm6, %ymm1, %ymm1
               vpslld $$30, %ymm1, %ymm1
               vpxor %ymm1, %ymm7, %ymm7
               {% if mode == 2 %}
                 vmovups %ymm7, ($7, $0, 4)
               {% else %}
                 vmovups %ymm7, ($2, $0, 4)
               {% end %}
             {% end %}
             addq $$8, $0
             jmp 1b
             2:
             vzeroupper"
                : "=&r"(idx), "=&r"(mask_tmp)
                : "r"({% if mode == 2 %}sin_dst{% else %}dst{% end %}), "r"(src), "r"(limit_i64), "r"(lut), "r"(start_i64){% if mode == 2 %}, "r"(cos_dst){% end %}
                : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
        idx.to_i32
      end
    {% end %}

    @[TargetFeature({{target_feat}})]
    private def self.sigmoid_f32_{{suffix.id}}(dst : Pointer(Float32), src : Pointer(Float32), len : Int32) : Int32
      vec_limit = (len & ~7).to_i64
      return 0 if vec_limit == 0
      lut = SIMD::MathDetail::LUT_EXP.to_unsafe
      idx = 0_i64
      asm("xorq $0, $0
           vbroadcastss 0($4), %ymm8
           vbroadcastss 4($4), %ymm9
           vbroadcastss 8($4), %ymm10
           vbroadcastss 40($4), %ymm11
           vbroadcastss 60($4), %ymm13
           vbroadcastss 36($4), %ymm14
           vbroadcastss 68($4), %ymm15
           1:
           vmovups ($2, $0, 4), %ymm0
           vpor %ymm15, %ymm0, %ymm7
           vmaxps %ymm11, %ymm7, %ymm1
           vmulps %ymm8, %ymm1, %ymm2
           vcvtps2dq %ymm2, %ymm3
           vcvtdq2ps %ymm3, %ymm2
           {% if use_fma %}
             vfnmadd231ps %ymm9, %ymm2, %ymm1
             vfnmadd231ps %ymm10, %ymm2, %ymm1
             vbroadcastss 12($4), %ymm4
             {% for off in [16, 20, 24, 28, 32] %}
               vbroadcastss {{off}}($4), %ymm5
               vfmadd213ps %ymm5, %ymm1, %ymm4
             {% end %}
             vmulps %ymm1, %ymm1, %ymm6
             vfmadd213ps %ymm1, %ymm6, %ymm4
           {% else %}
             vmulps %ymm9, %ymm2, %ymm5
             vsubps %ymm5, %ymm1, %ymm1
             vmulps %ymm10, %ymm2, %ymm5
             vsubps %ymm5, %ymm1, %ymm1
             vbroadcastss 12($4), %ymm4
             {% for off in [16, 20, 24, 28, 32] %}
               vbroadcastss {{off}}($4), %ymm5
               vmulps %ymm1, %ymm4, %ymm4
               vaddps %ymm5, %ymm4, %ymm4
             {% end %}
             vmulps %ymm1, %ymm1, %ymm6
             vmulps %ymm6, %ymm4, %ymm4
             vaddps %ymm1, %ymm4, %ymm4
           {% end %}
           vaddps %ymm14, %ymm4, %ymm4
           vpsrad $$1, %ymm3, %ymm5
           vpsubd %ymm5, %ymm3, %ymm6
           vpaddd %ymm13, %ymm5, %ymm5
           vpaddd %ymm13, %ymm6, %ymm6
           vpslld $$23, %ymm5, %ymm5
           vpslld $$23, %ymm6, %ymm6
           vmulps %ymm5, %ymm4, %ymm4
           vmulps %ymm6, %ymm4, %ymm4
           vbroadcastss 52($4), %ymm5
           vpxor %ymm6, %ymm6, %ymm6
           vcmpps $$2, %ymm5, %ymm7, %ymm2
           vblendvps %ymm2, %ymm6, %ymm4, %ymm4
           vcmpps $$3, %ymm0, %ymm0, %ymm2
           vblendvps %ymm2, %ymm0, %ymm4, %ymm4
           vaddps %ymm14, %ymm4, %ymm5
           vcmpps $$2, %ymm0, %ymm6, %ymm2
           vblendvps %ymm2, %ymm14, %ymm4, %ymm4
           vdivps %ymm5, %ymm4, %ymm4
           vmovups %ymm4, ($1, $0, 4)
           addq $$8, $0
           cmpq $3, $0
           jl 1b
           vzeroupper"
              : "=&r"(idx)
              : "r"(dst), "r"(src), "r"(vec_limit), "r"(lut)
              : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
      vec_limit.to_i32
    end

    @[TargetFeature({{target_feat}})]
    private def self.tanh_f32_{{suffix.id}}(dst : Pointer(Float32), src : Pointer(Float32), len : Int32) : Int32
      vec_limit = (len & ~7).to_i64
      return 0 if vec_limit == 0
      lut = SIMD::MathDetail::LUT_EXP.to_unsafe
      idx = 0_i64
      asm("xorq $0, $0
           vbroadcastss 0($4), %ymm8
           vbroadcastss 4($4), %ymm9
           vbroadcastss 8($4), %ymm10
           vbroadcastss 40($4), %ymm11
           vbroadcastss 64($4), %ymm12
           vbroadcastss 60($4), %ymm13
           vbroadcastss 36($4), %ymm14
           vbroadcastss 68($4), %ymm15
           1:
           vmovups ($2, $0, 4), %ymm0
           vpand %ymm12, %ymm0, %ymm7
           vbroadcastss 76($4), %ymm1
           vmulps %ymm7, %ymm1, %ymm1
           vmaxps %ymm11, %ymm1, %ymm1
           vmulps %ymm8, %ymm1, %ymm2
           vcvtps2dq %ymm2, %ymm3
           vcvtdq2ps %ymm3, %ymm2
           {% if use_fma %}
             vfnmadd231ps %ymm9, %ymm2, %ymm1
             vfnmadd231ps %ymm10, %ymm2, %ymm1
             vbroadcastss 12($4), %ymm4
             {% for off in [16, 20, 24, 28, 32] %}
               vbroadcastss {{off}}($4), %ymm5
               vfmadd213ps %ymm5, %ymm1, %ymm4
             {% end %}
             vmulps %ymm1, %ymm1, %ymm6
             vfmadd213ps %ymm1, %ymm6, %ymm4
           {% else %}
             vmulps %ymm9, %ymm2, %ymm5
             vsubps %ymm5, %ymm1, %ymm1
             vmulps %ymm10, %ymm2, %ymm5
             vsubps %ymm5, %ymm1, %ymm1
             vbroadcastss 12($4), %ymm4
             {% for off in [16, 20, 24, 28, 32] %}
               vbroadcastss {{off}}($4), %ymm5
               vmulps %ymm1, %ymm4, %ymm4
               vaddps %ymm5, %ymm4, %ymm4
             {% end %}
             vmulps %ymm1, %ymm1, %ymm6
             vmulps %ymm6, %ymm4, %ymm4
             vaddps %ymm1, %ymm4, %ymm4
           {% end %}
           vaddps %ymm14, %ymm4, %ymm4
           vpsrad $$1, %ymm3, %ymm5
           vpsubd %ymm5, %ymm3, %ymm6
           vpaddd %ymm13, %ymm5, %ymm5
           vpaddd %ymm13, %ymm6, %ymm6
           vpslld $$23, %ymm5, %ymm5
           vpslld $$23, %ymm6, %ymm6
           vmulps %ymm5, %ymm4, %ymm4
           vmulps %ymm6, %ymm4, %ymm4
           vsubps %ymm4, %ymm14, %ymm5
           vaddps %ymm4, %ymm14, %ymm6
           vdivps %ymm6, %ymm5, %ymm4
           vmulps %ymm7, %ymm7, %ymm1
           vbroadcastss 108($4), %ymm2
           {% for off in [104, 100, 96, 92, 88, 84] %}
             vbroadcastss {{off}}($4), %ymm3
             {% if use_fma %}
               vfmadd213ps %ymm3, %ymm1, %ymm2
             {% else %}
               vmulps %ymm1, %ymm2, %ymm2
               vaddps %ymm3, %ymm2, %ymm2
             {% end %}
           {% end %}
           vmulps %ymm1, %ymm7, %ymm3
           {% if use_fma %}
             vfmadd213ps %ymm7, %ymm3, %ymm2
           {% else %}
             vmulps %ymm3, %ymm2, %ymm2
             vaddps %ymm7, %ymm2, %ymm2
           {% end %}
           vbroadcastss 32($4), %ymm5
           vcmpps $$1, %ymm5, %ymm7, %ymm6
           vblendvps %ymm6, %ymm2, %ymm4, %ymm4
           vbroadcastss 80($4), %ymm5
           vcmpps $$2, %ymm7, %ymm5, %ymm6
           vblendvps %ymm6, %ymm14, %ymm4, %ymm4
           vpand %ymm15, %ymm0, %ymm5
           vpor %ymm5, %ymm4, %ymm4
           vcmpps $$3, %ymm0, %ymm0, %ymm6
           vaddps %ymm0, %ymm0, %ymm5
           vblendvps %ymm6, %ymm5, %ymm4, %ymm4
           vmovups %ymm4, ($1, $0, 4)
           addq $$8, $0
           cmpq $3, $0
           jl 1b
           vzeroupper"
              : "=&r"(idx)
              : "r"(dst), "r"(src), "r"(vec_limit), "r"(lut)
              : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
      vec_limit.to_i32
    end

  end

  # :nodoc:
  macro define_sse_kernels(suffix, use_sse41)
    {% if use_sse41 %}@[TargetFeature("+sse4.1")]{% end %}
    private def self.exp_f32_{{suffix.id}}(dst : Pointer(Float32), src : Pointer(Float32), len : Int32) : Int32
      vec_limit = (len & ~3).to_i64
      return 0 if vec_limit == 0
      lut = SIMD::MathDetail::LUT_EXP.to_unsafe
      idx = 0_i64
      asm("xorq $0, $0
           movss 0($4), %xmm8
           pshufd $$0, %xmm8, %xmm8
           movss 4($4), %xmm9
           pshufd $$0, %xmm9, %xmm9
           movss 8($4), %xmm10
           pshufd $$0, %xmm10, %xmm10
           movss 40($4), %xmm11
           pshufd $$0, %xmm11, %xmm11
           movss 44($4), %xmm12
           pshufd $$0, %xmm12, %xmm12
           movss 60($4), %xmm13
           pshufd $$0, %xmm13, %xmm13
           movss 36($4), %xmm14
           pshufd $$0, %xmm14, %xmm14
           1:
           movups ($2, $0, 4), %xmm7
           movaps %xmm7, %xmm1
           maxps %xmm11, %xmm1
           minps %xmm12, %xmm1
           movaps %xmm1, %xmm2
           mulps %xmm8, %xmm2
           cvtps2dq %xmm2, %xmm3
           cvtdq2ps %xmm3, %xmm2
           movaps %xmm2, %xmm5
           mulps %xmm9, %xmm5
           subps %xmm5, %xmm1
           movaps %xmm2, %xmm5
           mulps %xmm10, %xmm5
           subps %xmm5, %xmm1
           movss 12($4), %xmm4
           pshufd $$0, %xmm4, %xmm4
           {% for off in [16, 20, 24, 28, 32] %}
             movss {{off}}($4), %xmm5
             pshufd $$0, %xmm5, %xmm5
             mulps %xmm1, %xmm4
             addps %xmm5, %xmm4
           {% end %}
           movaps %xmm1, %xmm6
           mulps %xmm1, %xmm6
           mulps %xmm6, %xmm4
           addps %xmm1, %xmm4
           addps %xmm14, %xmm4
           movdqa %xmm3, %xmm5
           psrad $$1, %xmm5
           movdqa %xmm3, %xmm6
           psubd %xmm5, %xmm6
           paddd %xmm13, %xmm5
           paddd %xmm13, %xmm6
           pslld $$23, %xmm5
           pslld $$23, %xmm6
           mulps %xmm5, %xmm4
           mulps %xmm6, %xmm4
           movss 48($4), %xmm0
           pshufd $$0, %xmm0, %xmm0
           cmpps $$2, %xmm7, %xmm0
           movss 56($4), %xmm6
           pshufd $$0, %xmm6, %xmm6
           {% if use_sse41 %}
           blendvps %xmm0, %xmm6, %xmm4
           {% else %}
           movaps %xmm0, %xmm15
           andps %xmm6, %xmm15
           andnps %xmm4, %xmm0
           orps %xmm15, %xmm0
           movaps %xmm0, %xmm4
           {% end %}
           movaps %xmm7, %xmm0
           movss 52($4), %xmm5
           pshufd $$0, %xmm5, %xmm5
           cmpps $$2, %xmm5, %xmm0
           pxor %xmm6, %xmm6
           {% if use_sse41 %}
           blendvps %xmm0, %xmm6, %xmm4
           {% else %}
           movaps %xmm0, %xmm15
           andps %xmm6, %xmm15
           andnps %xmm4, %xmm0
           orps %xmm15, %xmm0
           movaps %xmm0, %xmm4
           {% end %}
           movaps %xmm7, %xmm0
           cmpps $$3, %xmm7, %xmm0
           addps %xmm7, %xmm7
           {% if use_sse41 %}
           blendvps %xmm0, %xmm7, %xmm4
           {% else %}
           movaps %xmm0, %xmm15
           andps %xmm7, %xmm15
           andnps %xmm4, %xmm0
           orps %xmm15, %xmm0
           movaps %xmm0, %xmm4
           {% end %}
           movups %xmm4, ($1, $0, 4)
           addq $$4, $0
           cmpq $3, $0
           jl 1b"
              : "=&r"(idx)
              : "r"(dst), "r"(src), "r"(vec_limit), "r"(lut)
              : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15", "cc", "memory" : "volatile")
      vec_limit.to_i32
    end


    {% if use_sse41 %}@[TargetFeature("+sse4.1")]{% end %}
    private def self.log_f32_{{suffix.id}}(dst : Pointer(Float32), src : Pointer(Float32), len : Int32) : Int32
      vec_limit = (len & ~3).to_i64
      return 0 if vec_limit == 0
      lut = SIMD::MathDetail::LUT_LOG.to_unsafe
      idx = 0_i64
      asm("xorq $0, $0
           movss 0($4), %xmm8
           pshufd $$0, %xmm8, %xmm8
           movss 4($4), %xmm9
           pshufd $$0, %xmm9, %xmm9
           movss 8($4), %xmm10
           pshufd $$0, %xmm10, %xmm10
           movss 12($4), %xmm11
           pshufd $$0, %xmm11, %xmm11
           movss 16($4), %xmm12
           pshufd $$0, %xmm12, %xmm12
           movss 20($4), %xmm13
           pshufd $$0, %xmm13, %xmm13
           movss 24($4), %xmm14
           pshufd $$0, %xmm14, %xmm14
           1:
           movups ($2, $0, 4), %xmm7
           movaps %xmm7, %xmm0
           cmpps $$1, %xmm8, %xmm0
           movaps %xmm7, %xmm1
           mulps %xmm9, %xmm1
           movaps %xmm7, %xmm2
           {% if use_sse41 %}
           blendvps %xmm0, %xmm1, %xmm2
           {% else %}
           movaps %xmm0, %xmm15
           andps %xmm1, %xmm15
           andnps %xmm2, %xmm0
           orps %xmm15, %xmm0
           movaps %xmm0, %xmm2
           {% end %}
           movaps %xmm7, %xmm0
           cmpps $$1, %xmm8, %xmm0
           movdqa %xmm0, %xmm3
           pand %xmm10, %xmm3
           psubd %xmm11, %xmm2
           movdqa %xmm2, %xmm4
           psrad $$23, %xmm4
           paddd %xmm3, %xmm4
           cvtdq2ps %xmm4, %xmm4
           pand %xmm12, %xmm2
           paddd %xmm11, %xmm2
           subps %xmm13, %xmm2
           movaps %xmm2, %xmm1
           movss 28($4), %xmm5
           pshufd $$0, %xmm5, %xmm5
           {% for off in [32, 36, 40, 44, 48, 52, 56, 60] %}
             movss {{off}}($4), %xmm6
             pshufd $$0, %xmm6, %xmm6
             mulps %xmm1, %xmm5
             addps %xmm6, %xmm5
           {% end %}
           movaps %xmm1, %xmm2
           mulps %xmm1, %xmm2
           movaps %xmm2, %xmm3
           mulps %xmm1, %xmm3
           mulps %xmm3, %xmm5
           movss 68($4), %xmm6
           pshufd $$0, %xmm6, %xmm6
           mulps %xmm4, %xmm6
           addps %xmm6, %xmm5
           movaps %xmm2, %xmm6
           mulps %xmm14, %xmm6
           addps %xmm6, %xmm5
           addps %xmm1, %xmm5
           movss 64($4), %xmm6
           pshufd $$0, %xmm6, %xmm6
           mulps %xmm4, %xmm6
           addps %xmm6, %xmm5
           movss 76($4), %xmm6
           pshufd $$0, %xmm6, %xmm6
           movaps %xmm7, %xmm0
           cmpps $$0, %xmm6, %xmm0
           {% if use_sse41 %}
           blendvps %xmm0, %xmm6, %xmm5
           {% else %}
           movaps %xmm0, %xmm15
           andps %xmm6, %xmm15
           andnps %xmm5, %xmm0
           orps %xmm15, %xmm0
           movaps %xmm0, %xmm5
           {% end %}
           pxor %xmm6, %xmm6
           movss 72($4), %xmm3
           pshufd $$0, %xmm3, %xmm3
           movaps %xmm7, %xmm0
           cmpps $$0, %xmm6, %xmm0
           {% if use_sse41 %}
           blendvps %xmm0, %xmm3, %xmm5
           {% else %}
           movaps %xmm0, %xmm15
           andps %xmm3, %xmm15
           andnps %xmm5, %xmm0
           orps %xmm15, %xmm0
           movaps %xmm0, %xmm5
           {% end %}
           movss 80($4), %xmm3
           pshufd $$0, %xmm3, %xmm3
           movaps %xmm7, %xmm0
           cmpps $$1, %xmm6, %xmm0
           {% if use_sse41 %}
           blendvps %xmm0, %xmm3, %xmm5
           {% else %}
           movaps %xmm0, %xmm15
           andps %xmm3, %xmm15
           andnps %xmm5, %xmm0
           orps %xmm15, %xmm0
           movaps %xmm0, %xmm5
           {% end %}
           movaps %xmm7, %xmm0
           cmpps $$3, %xmm7, %xmm0
           {% if use_sse41 %}
           blendvps %xmm0, %xmm3, %xmm5
           {% else %}
           movaps %xmm0, %xmm15
           andps %xmm3, %xmm15
           andnps %xmm5, %xmm0
           orps %xmm15, %xmm0
           movaps %xmm0, %xmm5
           {% end %}
           movups %xmm5, ($1, $0, 4)
           addq $$4, $0
           cmpq $3, $0
           jl 1b"
              : "=&r"(idx)
              : "r"(dst), "r"(src), "r"(vec_limit), "r"(lut)
              : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15", "cc", "memory" : "volatile")
      vec_limit.to_i32
    end

    {% for trig_cfg in [{:sin, 0}, {:cos, 1}, {:sincos, 2}] %}
      {% tname = trig_cfg[0] %}
      {% mode = trig_cfg[1] %}
      {% if use_sse41 %}@[TargetFeature("+sse4.1")]{% end %}
      private def self.{{tname.id}}_f32_{{suffix.id}}_chunk({% if mode == 2 %}sin_dst : Pointer(Float32), cos_dst : Pointer(Float32){% else %}dst : Pointer(Float32){% end %}, src : Pointer(Float32), start_idx : Int32, vec_limit : Int32) : Int32
        lut = SIMD::MathDetail::LUT_TRIG.to_unsafe
        start_i64 = start_idx.to_i64
        idx = 0_i64
        limit_i64 = vec_limit.to_i64
        mask_tmp = 0_u32
        asm("movq $6, $0
             movss 0($5), %xmm8
             pshufd $$0, %xmm8, %xmm8
             movss 4($5), %xmm9
             pshufd $$0, %xmm9, %xmm9
             movss 8($5), %xmm10
             pshufd $$0, %xmm10, %xmm10
             movss 12($5), %xmm11
             pshufd $$0, %xmm11, %xmm11
             movss 16($5), %xmm12
             pshufd $$0, %xmm12, %xmm12
             movss 20($5), %xmm13
             pshufd $$0, %xmm13, %xmm13
             movss 24($5), %xmm14
             pshufd $$0, %xmm14, %xmm14
             1:
             cmpq $4, $0
             jge 2f
             movups ($3, $0, 4), %xmm7
             movaps %xmm7, %xmm1
             andps %xmm8, %xmm1
             movaps %xmm1, %xmm0
             cmpps $$2, %xmm10, %xmm0
             movmskps %xmm0, $1
             cmpl $$0xF, $1
             jne 2f
             movaps %xmm1, %xmm2
             mulps %xmm11, %xmm2
             cvtps2dq %xmm2, %xmm3
             cvtdq2ps %xmm3, %xmm2
             movaps %xmm2, %xmm4
             mulps %xmm12, %xmm4
             subps %xmm4, %xmm1
             movaps %xmm2, %xmm4
             mulps %xmm13, %xmm4
             subps %xmm4, %xmm1
             movaps %xmm2, %xmm4
             mulps %xmm14, %xmm4
             subps %xmm4, %xmm1
             movss 28($5), %xmm4
             pshufd $$0, %xmm4, %xmm4
             mulps %xmm2, %xmm4
             subps %xmm4, %xmm1
             movaps %xmm1, %xmm2
             mulps %xmm1, %xmm2
             movss 44($5), %xmm4
             pshufd $$0, %xmm4, %xmm4
             {% for off in [40, 36, 32] %}
               movss {{off}}($5), %xmm5
               pshufd $$0, %xmm5, %xmm5
               mulps %xmm2, %xmm4
               addps %xmm5, %xmm4
             {% end %}
             movaps %xmm2, %xmm5
             mulps %xmm1, %xmm5
             mulps %xmm5, %xmm4
             addps %xmm1, %xmm4
             movss 60($5), %xmm5
             pshufd $$0, %xmm5, %xmm5
             {% for off in [56, 52, 48, 64, 68] %}
               movss {{off}}($5), %xmm6
               pshufd $$0, %xmm6, %xmm6
               mulps %xmm2, %xmm5
               addps %xmm6, %xmm5
             {% end %}
             movss 72($5), %xmm6
             pshufd $$0, %xmm6, %xmm6
             {% if mode == 0 || mode == 2 %}
               movdqa %xmm3, %xmm0
               pand %xmm6, %xmm0
               pslld $$31, %xmm0
               {% if !use_sse41 %}
                 psrad $$31, %xmm0
               {% end %}
               movaps %xmm4, %xmm2
               {% if use_sse41 %}
           blendvps %xmm0, %xmm5, %xmm2
           {% else %}
           movaps %xmm0, %xmm15
           andps %xmm5, %xmm15
           andnps %xmm2, %xmm0
           orps %xmm15, %xmm0
           movaps %xmm0, %xmm2
           {% end %}
               movss 76($5), %xmm1
               pshufd $$0, %xmm1, %xmm1
               pand %xmm3, %xmm1
               pslld $$30, %xmm1
               movaps %xmm7, %xmm0
               andps %xmm9, %xmm0
               xorps %xmm0, %xmm1
               xorps %xmm1, %xmm2
               movups %xmm2, ($2, $0, 4)
             {% end %}
             {% if mode == 1 || mode == 2 %}
               movdqa %xmm3, %xmm0
               pand %xmm6, %xmm0
               pslld $$31, %xmm0
               {% if !use_sse41 %}
                 psrad $$31, %xmm0
               {% end %}
               movaps %xmm5, %xmm2
               {% if use_sse41 %}
           blendvps %xmm0, %xmm4, %xmm2
           {% else %}
           movaps %xmm0, %xmm15
           andps %xmm4, %xmm15
           andnps %xmm2, %xmm0
           orps %xmm15, %xmm0
           movaps %xmm0, %xmm2
           {% end %}
               movdqa %xmm3, %xmm1
               paddd %xmm6, %xmm1
               movss 76($5), %xmm0
               pshufd $$0, %xmm0, %xmm0
               pand %xmm0, %xmm1
               pslld $$30, %xmm1
               xorps %xmm1, %xmm2
               {% if mode == 2 %}
                 movups %xmm2, ($7, $0, 4)
               {% else %}
                 movups %xmm2, ($2, $0, 4)
               {% end %}
             {% end %}
             addq $$4, $0
             jmp 1b
             2:"
                : "=&r"(idx), "=&r"(mask_tmp)
                : "r"({% if mode == 2 %}sin_dst{% else %}dst{% end %}), "r"(src), "r"(limit_i64), "r"(lut), "r"(start_i64){% if mode == 2 %}, "r"(cos_dst){% end %}
                : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15", "cc", "memory" : "volatile")
        idx.to_i32
      end
    {% end %}

    {% if use_sse41 %}@[TargetFeature("+sse4.1")]{% end %}
    private def self.sigmoid_f32_{{suffix.id}}(dst : Pointer(Float32), src : Pointer(Float32), len : Int32) : Int32
      vec_limit = (len & ~3).to_i64
      return 0 if vec_limit == 0
      lut = SIMD::MathDetail::LUT_EXP.to_unsafe
      idx = 0_i64
      asm("xorq $0, $0
           movss 0($4), %xmm8
           pshufd $$0, %xmm8, %xmm8
           movss 4($4), %xmm9
           pshufd $$0, %xmm9, %xmm9
           movss 8($4), %xmm10
           pshufd $$0, %xmm10, %xmm10
           movss 40($4), %xmm11
           pshufd $$0, %xmm11, %xmm11
           movss 68($4), %xmm12
           pshufd $$0, %xmm12, %xmm12
           movss 60($4), %xmm13
           pshufd $$0, %xmm13, %xmm13
           movss 36($4), %xmm14
           pshufd $$0, %xmm14, %xmm14
           1:
           movups ($2, $0, 4), %xmm7
           movaps %xmm7, %xmm1
           orps %xmm12, %xmm1
           movaps %xmm1, %xmm2
           maxps %xmm11, %xmm1
           movaps %xmm1, %xmm3
           mulps %xmm8, %xmm3
           cvtps2dq %xmm3, %xmm3
           cvtdq2ps %xmm3, %xmm5
           movaps %xmm5, %xmm6
           mulps %xmm9, %xmm6
           subps %xmm6, %xmm1
           mulps %xmm10, %xmm5
           subps %xmm5, %xmm1
           movss 12($4), %xmm4
           pshufd $$0, %xmm4, %xmm4
           {% for off in [16, 20, 24, 28, 32] %}
             movss {{off}}($4), %xmm5
             pshufd $$0, %xmm5, %xmm5
             mulps %xmm1, %xmm4
             addps %xmm5, %xmm4
           {% end %}
           movaps %xmm1, %xmm6
           mulps %xmm1, %xmm6
           mulps %xmm6, %xmm4
           addps %xmm1, %xmm4
           addps %xmm14, %xmm4
           movdqa %xmm3, %xmm5
           psrad $$1, %xmm5
           movdqa %xmm3, %xmm6
           psubd %xmm5, %xmm6
           paddd %xmm13, %xmm5
           paddd %xmm13, %xmm6
           pslld $$23, %xmm5
           pslld $$23, %xmm6
           mulps %xmm5, %xmm4
           mulps %xmm6, %xmm4
           movaps %xmm2, %xmm0
           movss 52($4), %xmm5
           pshufd $$0, %xmm5, %xmm5
           cmpps $$2, %xmm5, %xmm0
           pxor %xmm6, %xmm6
           {% if use_sse41 %}
           blendvps %xmm0, %xmm6, %xmm4
           {% else %}
           movaps %xmm0, %xmm15
           andps %xmm6, %xmm15
           andnps %xmm4, %xmm0
           orps %xmm15, %xmm0
           movaps %xmm0, %xmm4
           {% end %}
           movaps %xmm7, %xmm0
           cmpps $$3, %xmm7, %xmm0
           {% if use_sse41 %}
           blendvps %xmm0, %xmm7, %xmm4
           {% else %}
           movaps %xmm0, %xmm15
           andps %xmm7, %xmm15
           andnps %xmm4, %xmm0
           orps %xmm15, %xmm0
           movaps %xmm0, %xmm4
           {% end %}
           movaps %xmm4, %xmm5
           addps %xmm14, %xmm5
           pxor %xmm0, %xmm0
           cmpps $$2, %xmm7, %xmm0
           {% if use_sse41 %}
           blendvps %xmm0, %xmm14, %xmm4
           {% else %}
           movaps %xmm0, %xmm15
           andps %xmm14, %xmm15
           andnps %xmm4, %xmm0
           orps %xmm15, %xmm0
           movaps %xmm0, %xmm4
           {% end %}
           divps %xmm5, %xmm4
           movups %xmm4, ($1, $0, 4)
           addq $$4, $0
           cmpq $3, $0
           jl 1b"
              : "=&r"(idx)
              : "r"(dst), "r"(src), "r"(vec_limit), "r"(lut)
              : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15", "cc", "memory" : "volatile")
      vec_limit.to_i32
    end

    {% if use_sse41 %}@[TargetFeature("+sse4.1")]{% end %}
    private def self.tanh_f32_{{suffix.id}}(dst : Pointer(Float32), src : Pointer(Float32), len : Int32) : Int32
      vec_limit = (len & ~3).to_i64
      return 0 if vec_limit == 0
      lut = SIMD::MathDetail::LUT_EXP.to_unsafe
      idx = 0_i64
      asm("xorq $0, $0
           movss 0($4), %xmm8
           pshufd $$0, %xmm8, %xmm8
           movss 4($4), %xmm9
           pshufd $$0, %xmm9, %xmm9
           movss 8($4), %xmm10
           pshufd $$0, %xmm10, %xmm10
           movss 40($4), %xmm11
           pshufd $$0, %xmm11, %xmm11
           movss 64($4), %xmm12
           pshufd $$0, %xmm12, %xmm12
           movss 60($4), %xmm13
           pshufd $$0, %xmm13, %xmm13
           movss 36($4), %xmm14
           pshufd $$0, %xmm14, %xmm14
           1:
           movups ($2, $0, 4), %xmm7
           movaps %xmm7, %xmm2
           andps %xmm12, %xmm2
           movss 76($4), %xmm1
           pshufd $$0, %xmm1, %xmm1
           mulps %xmm2, %xmm1
           maxps %xmm11, %xmm1
           movaps %xmm1, %xmm3
           mulps %xmm8, %xmm3
           cvtps2dq %xmm3, %xmm3
           cvtdq2ps %xmm3, %xmm5
           movaps %xmm5, %xmm6
           mulps %xmm9, %xmm6
           subps %xmm6, %xmm1
           mulps %xmm10, %xmm5
           subps %xmm5, %xmm1
           movss 12($4), %xmm4
           pshufd $$0, %xmm4, %xmm4
           {% for off in [16, 20, 24, 28, 32] %}
             movss {{off}}($4), %xmm5
             pshufd $$0, %xmm5, %xmm5
             mulps %xmm1, %xmm4
             addps %xmm5, %xmm4
           {% end %}
           movaps %xmm1, %xmm6
           mulps %xmm1, %xmm6
           mulps %xmm6, %xmm4
           addps %xmm1, %xmm4
           addps %xmm14, %xmm4
           movdqa %xmm3, %xmm5
           psrad $$1, %xmm5
           movdqa %xmm3, %xmm6
           psubd %xmm5, %xmm6
           paddd %xmm13, %xmm5
           paddd %xmm13, %xmm6
           pslld $$23, %xmm5
           pslld $$23, %xmm6
           mulps %xmm5, %xmm4
           mulps %xmm6, %xmm4
           movaps %xmm14, %xmm5
           subps %xmm4, %xmm5
           addps %xmm14, %xmm4
           divps %xmm4, %xmm5
           movaps %xmm5, %xmm4
           movaps %xmm2, %xmm1
           mulps %xmm2, %xmm1
           movss 108($4), %xmm3
           pshufd $$0, %xmm3, %xmm3
           {% for off in [104, 100, 96, 92, 88, 84] %}
             movss {{off}}($4), %xmm5
             pshufd $$0, %xmm5, %xmm5
             mulps %xmm1, %xmm3
             addps %xmm5, %xmm3
           {% end %}
           mulps %xmm2, %xmm1
           mulps %xmm1, %xmm3
           addps %xmm2, %xmm3
           movaps %xmm2, %xmm0
           movss 32($4), %xmm5
           pshufd $$0, %xmm5, %xmm5
           cmpps $$1, %xmm5, %xmm0
           {% if use_sse41 %}
           blendvps %xmm0, %xmm3, %xmm4
           {% else %}
           movaps %xmm0, %xmm15
           andps %xmm3, %xmm15
           andnps %xmm4, %xmm0
           orps %xmm15, %xmm0
           movaps %xmm0, %xmm4
           {% end %}
           movss 80($4), %xmm0
           pshufd $$0, %xmm0, %xmm0
           cmpps $$2, %xmm2, %xmm0
           {% if use_sse41 %}
           blendvps %xmm0, %xmm14, %xmm4
           {% else %}
           movaps %xmm0, %xmm15
           andps %xmm14, %xmm15
           andnps %xmm4, %xmm0
           orps %xmm15, %xmm0
           movaps %xmm0, %xmm4
           {% end %}
           movss 68($4), %xmm5
           pshufd $$0, %xmm5, %xmm5
           andps %xmm7, %xmm5
           orps %xmm5, %xmm4
           movaps %xmm7, %xmm0
           cmpps $$3, %xmm7, %xmm0
           addps %xmm7, %xmm7
           {% if use_sse41 %}
           blendvps %xmm0, %xmm7, %xmm4
           {% else %}
           movaps %xmm0, %xmm15
           andps %xmm7, %xmm15
           andnps %xmm4, %xmm0
           orps %xmm15, %xmm0
           movaps %xmm0, %xmm4
           {% end %}
           movups %xmm4, ($1, $0, 4)
           addq $$4, $0
           cmpq $3, $0
           jl 1b"
              : "=&r"(idx)
              : "r"(dst), "r"(src), "r"(vec_limit), "r"(lut)
              : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15", "cc", "memory" : "volatile")
      vec_limit.to_i32
    end

  end

  # ============================ AVX-512F (16xF32) ============================

  @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl,+fma")]
  private def self.exp_f32_avx512(dst : Pointer(Float32), src : Pointer(Float32), len : Int32) : Int32
    vec_limit = (len & ~15).to_i64
    return 0 if vec_limit == 0
    lut = SIMD::MathDetail::LUT_EXP.to_unsafe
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
    vec_limit.to_i32
  end

  @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl,+fma")]
  private def self.log_f32_avx512(dst : Pointer(Float32), src : Pointer(Float32), len : Int32) : Int32
    vec_limit = (len & ~15).to_i64
    return 0 if vec_limit == 0
    lut = SIMD::MathDetail::LUT_LOG.to_unsafe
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
    lut = SIMD::MathDetail::LUT_EXP.to_unsafe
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
    vec_limit.to_i32
  end

  @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl,+fma")]
  private def self.tanh_f32_avx512(dst : Pointer(Float32), src : Pointer(Float32), len : Int32) : Int32
    vec_limit = (len & ~15).to_i64
    return 0 if vec_limit == 0
    lut = SIMD::MathDetail::LUT_EXP.to_unsafe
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
    vec_limit.to_i32
  end

  # ===================== AVX2+FMA & AVX2 (8xF32) =============================
  define_avx2_kernels avx2_fma, "+avx2,+fma", true
  define_avx2_kernels avx2, "+avx2", false

  # ===================== SSE4.1 & SSE2 (4xF32) ===============================
  define_sse_kernels sse41, true
  define_sse_kernels sse2, false

  # ===========================================================================
  # Track 4 Expansion: x86-64 Vectorized Float64 Transcendental Kernels
  # ===========================================================================

  # ============================ AVX-512F (8xF64) =============================

  {% begin %}

  @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl,+fma")]
  private def self.exp_f64_avx512(dst : Pointer(Float64), src : Pointer(Float64), len : Int32) : Int32
    vec_limit = (len & ~7).to_i64
    return 0 if vec_limit == 0
    lut = SIMD::MathDetail::LUT_EXP_F64.to_unsafe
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
    vec_limit.to_i32
  end

  @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl,+fma")]
  private def self.log_f64_avx512(dst : Pointer(Float64), src : Pointer(Float64), len : Int32) : Int32
    vec_limit = (len & ~7).to_i64
    return 0 if vec_limit == 0
    lut = SIMD::MathDetail::LUT_LOG_F64.to_unsafe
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
    vec_limit.to_i32
  end

  @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl,+fma")]
  private def self.sigmoid_f64_avx512(dst : Pointer(Float64), src : Pointer(Float64), len : Int32) : Int32
    vec_limit = (len & ~7).to_i64
    return 0 if vec_limit == 0
    lut = SIMD::MathDetail::LUT_EXP_F64.to_unsafe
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
    vec_limit.to_i32
  end

  @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl,+fma")]
  private def self.tanh_f64_avx512(dst : Pointer(Float64), src : Pointer(Float64), len : Int32) : Int32
    vec_limit = (len & ~7).to_i64
    return 0 if vec_limit == 0
    lut = SIMD::MathDetail::LUT_EXP_F64.to_unsafe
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
    vec_limit.to_i32
  end

  {% end %}

  # ===================== AVX2+FMA & AVX2 (4xF64) =============================

  # :nodoc:
  macro define_avx2_f64_kernels(suffix, target_feat, use_fma)
    @[TargetFeature({{target_feat}})]
    private def self.exp_f64_{{suffix.id}}(dst : Pointer(Float64), src : Pointer(Float64), len : Int32) : Int32
      vec_limit = (len & ~3).to_i64
      return 0 if vec_limit == 0
      lut = SIMD::MathDetail::LUT_EXP_F64.to_unsafe
      idx = 0_i64
      asm("xorq $0, $0
           vbroadcastsd 0($4), %ymm8
           vbroadcastsd 8($4), %ymm9
           vbroadcastsd 16($4), %ymm10
           vbroadcastsd 144($4), %ymm11
           vbroadcastsd 152($4), %ymm12
           vbroadcastsd 24($4), %ymm13
           vbroadcastsd 136($4), %ymm14
           1:
           vmovupd ($2, $0, 8), %ymm0
           vmaxpd %ymm11, %ymm0, %ymm1
           vminpd %ymm12, %ymm1, %ymm1
           {% if use_fma %}
             vmovapd %ymm1, %ymm2
             vfmadd213pd %ymm13, %ymm8, %ymm2
           {% else %}
             vmulpd %ymm8, %ymm1, %ymm2
             vaddpd %ymm13, %ymm2, %ymm2
           {% end %}
           vbroadcastsd 32($4), %ymm5
           vpsubq %ymm5, %ymm2, %ymm3
           vsubpd %ymm13, %ymm2, %ymm2
           {% if use_fma %}
             vfnmadd231pd %ymm9, %ymm2, %ymm1
             vfnmadd231pd %ymm10, %ymm2, %ymm1
             vbroadcastsd 40($4), %ymm4
             {% for off in [48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128] %}
               vbroadcastsd {{off}}($4), %ymm5
               vfmadd213pd %ymm5, %ymm1, %ymm4
             {% end %}
             vmulpd %ymm1, %ymm1, %ymm6
             vfmadd213pd %ymm1, %ymm6, %ymm4
           {% else %}
             vmulpd %ymm9, %ymm2, %ymm5
             vsubpd %ymm5, %ymm1, %ymm1
             vmulpd %ymm10, %ymm2, %ymm5
             vsubpd %ymm5, %ymm1, %ymm1
             vbroadcastsd 40($4), %ymm4
             {% for off in [48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128] %}
               vbroadcastsd {{off}}($4), %ymm5
               vmulpd %ymm1, %ymm4, %ymm4
               vaddpd %ymm5, %ymm4, %ymm4
             {% end %}
             vmulpd %ymm1, %ymm1, %ymm6
             vmulpd %ymm6, %ymm4, %ymm4
             vaddpd %ymm1, %ymm4, %ymm4
           {% end %}
           vaddpd %ymm14, %ymm4, %ymm4
           vpsrlq $$1, %ymm3, %ymm5
           vpsubq %ymm5, %ymm3, %ymm6
           vpsllq $$52, %ymm5, %ymm5
           vpsllq $$52, %ymm6, %ymm6
           vmulpd %ymm5, %ymm4, %ymm4
           vmulpd %ymm6, %ymm4, %ymm4
           vbroadcastsd 160($4), %ymm5
           vbroadcastsd 176($4), %ymm6
           vcmppd $$2, %ymm0, %ymm5, %ymm7
           vblendvpd %ymm7, %ymm6, %ymm4, %ymm4
           vbroadcastsd 168($4), %ymm5
           vpxor %ymm6, %ymm6, %ymm6
           vcmppd $$2, %ymm5, %ymm0, %ymm7
           vblendvpd %ymm7, %ymm6, %ymm4, %ymm4
           vcmppd $$3, %ymm0, %ymm0, %ymm7
           vaddpd %ymm0, %ymm0, %ymm5
           vblendvpd %ymm7, %ymm5, %ymm4, %ymm4
           vmovupd %ymm4, ($1, $0, 8)
           addq $$4, $0
           cmpq $3, $0
           jl 1b
           vzeroupper"
              : "=&r"(idx)
              : "r"(dst), "r"(src), "r"(vec_limit), "r"(lut)
              : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
      vec_limit.to_i32
    end

    @[TargetFeature({{target_feat}})]
    private def self.log_f64_{{suffix.id}}(dst : Pointer(Float64), src : Pointer(Float64), len : Int32) : Int32
      vec_limit = (len & ~3).to_i64
      return 0 if vec_limit == 0
      lut = SIMD::MathDetail::LUT_LOG_F64.to_unsafe
      idx = 0_i64
      asm("xorq $0, $0
           vbroadcastsd 0($4), %ymm8
           vbroadcastsd 8($4), %ymm9
           vbroadcastsd 24($4), %ymm10
           vbroadcastsd 32($4), %ymm11
           vbroadcastsd 40($4), %ymm12
           vbroadcastsd 64($4), %ymm13
           vbroadcastsd 80($4), %ymm14
           1:
           vmovupd ($2, $0, 8), %ymm0
           vcmppd $$1, %ymm8, %ymm0, %ymm7
           vmulpd %ymm9, %ymm0, %ymm1
           vblendvpd %ymm7, %ymm1, %ymm0, %ymm1
           vbroadcastsd 16($4), %ymm5
           vpand %ymm7, %ymm5, %ymm2
           vpaddq %ymm10, %ymm1, %ymm3
           vpsrlq $$52, %ymm3, %ymm4
           vbroadcastsd 48($4), %ymm5
           vpor %ymm5, %ymm4, %ymm4
           vbroadcastsd 56($4), %ymm5
           vsubpd %ymm5, %ymm4, %ymm4
           vsubpd %ymm2, %ymm4, %ymm4
           vpand %ymm12, %ymm3, %ymm3
           vpaddq %ymm11, %ymm3, %ymm3
           vsubpd %ymm13, %ymm3, %ymm1
           vbroadcastsd 72($4), %ymm2
           vaddpd %ymm1, %ymm2, %ymm2
           vdivpd %ymm2, %ymm1, %ymm2
           vmulpd %ymm2, %ymm2, %ymm3
           vbroadcastsd 88($4), %ymm5
           {% for off in [96, 104, 112, 120, 128, 136, 144, 152] %}
             vbroadcastsd {{off}}($4), %ymm6
             {% if use_fma %}
               vfmadd213pd %ymm6, %ymm3, %ymm5
             {% else %}
               vmulpd %ymm3, %ymm5, %ymm5
               vaddpd %ymm6, %ymm5, %ymm5
             {% end %}
           {% end %}
           vmulpd %ymm3, %ymm5, %ymm5
           vmulpd %ymm1, %ymm1, %ymm6
           vmulpd %ymm14, %ymm6, %ymm6
           vaddpd %ymm6, %ymm5, %ymm5
           vmulpd %ymm2, %ymm5, %ymm5
           vbroadcastsd 168($4), %ymm3
           {% if use_fma %}
             vfmadd231pd %ymm3, %ymm4, %ymm5
             vsubpd %ymm5, %ymm6, %ymm5
             vsubpd %ymm5, %ymm1, %ymm5
             vbroadcastsd 160($4), %ymm3
             vfmadd231pd %ymm3, %ymm4, %ymm5
           {% else %}
             vmulpd %ymm4, %ymm3, %ymm3
             vaddpd %ymm3, %ymm5, %ymm5
             vsubpd %ymm5, %ymm6, %ymm5
             vsubpd %ymm5, %ymm1, %ymm5
             vbroadcastsd 160($4), %ymm3
             vmulpd %ymm4, %ymm3, %ymm3
             vaddpd %ymm3, %ymm5, %ymm5
           {% end %}
           vbroadcastsd 184($4), %ymm6
           vcmppd $$0, %ymm6, %ymm0, %ymm7
           vblendvpd %ymm7, %ymm6, %ymm5, %ymm5
           vpxor %ymm6, %ymm6, %ymm6
           vbroadcastsd 176($4), %ymm3
           vcmppd $$0, %ymm6, %ymm0, %ymm7
           vblendvpd %ymm7, %ymm3, %ymm5, %ymm5
           vbroadcastsd 192($4), %ymm3
           vcmppd $$1, %ymm6, %ymm0, %ymm7
           vblendvpd %ymm7, %ymm3, %ymm5, %ymm5
           vcmppd $$3, %ymm0, %ymm0, %ymm7
           vblendvpd %ymm7, %ymm3, %ymm5, %ymm5
           vmovupd %ymm5, ($1, $0, 8)
           addq $$4, $0
           cmpq $3, $0
           jl 1b
           vzeroupper"
              : "=&r"(idx)
              : "r"(dst), "r"(src), "r"(vec_limit), "r"(lut)
              : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
      vec_limit.to_i32
    end

    @[TargetFeature({{target_feat}})]
    private def self.sigmoid_f64_{{suffix.id}}(dst : Pointer(Float64), src : Pointer(Float64), len : Int32) : Int32
      vec_limit = (len & ~3).to_i64
      return 0 if vec_limit == 0
      lut = SIMD::MathDetail::LUT_EXP_F64.to_unsafe
      idx = 0_i64
      asm("xorq $0, $0
           vbroadcastsd 0($4), %ymm8
           vbroadcastsd 8($4), %ymm9
           vbroadcastsd 16($4), %ymm10
           vbroadcastsd 144($4), %ymm11
           vbroadcastsd 24($4), %ymm13
           vbroadcastsd 136($4), %ymm14
           vbroadcastsd 192($4), %ymm15
           1:
           vmovupd ($2, $0, 8), %ymm0
           vpor %ymm15, %ymm0, %ymm7
           vmaxpd %ymm11, %ymm7, %ymm1
           {% if use_fma %}
             vmovapd %ymm1, %ymm2
             vfmadd213pd %ymm13, %ymm8, %ymm2
           {% else %}
             vmulpd %ymm8, %ymm1, %ymm2
             vaddpd %ymm13, %ymm2, %ymm2
           {% end %}
           vbroadcastsd 32($4), %ymm5
           vpsubq %ymm5, %ymm2, %ymm3
           vsubpd %ymm13, %ymm2, %ymm2
           {% if use_fma %}
             vfnmadd231pd %ymm9, %ymm2, %ymm1
             vfnmadd231pd %ymm10, %ymm2, %ymm1
             vbroadcastsd 40($4), %ymm4
             {% for off in [48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128] %}
               vbroadcastsd {{off}}($4), %ymm5
               vfmadd213pd %ymm5, %ymm1, %ymm4
             {% end %}
             vmulpd %ymm1, %ymm1, %ymm6
             vfmadd213pd %ymm1, %ymm6, %ymm4
           {% else %}
             vmulpd %ymm9, %ymm2, %ymm5
             vsubpd %ymm5, %ymm1, %ymm1
             vmulpd %ymm10, %ymm2, %ymm5
             vsubpd %ymm5, %ymm1, %ymm1
             vbroadcastsd 40($4), %ymm4
             {% for off in [48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128] %}
               vbroadcastsd {{off}}($4), %ymm5
               vmulpd %ymm1, %ymm4, %ymm4
               vaddpd %ymm5, %ymm4, %ymm4
             {% end %}
             vmulpd %ymm1, %ymm1, %ymm6
             vmulpd %ymm6, %ymm4, %ymm4
             vaddpd %ymm1, %ymm4, %ymm4
           {% end %}
           vaddpd %ymm14, %ymm4, %ymm4
           vpsrlq $$1, %ymm3, %ymm5
           vpsubq %ymm5, %ymm3, %ymm6
           vpsllq $$52, %ymm5, %ymm5
           vpsllq $$52, %ymm6, %ymm6
           vmulpd %ymm5, %ymm4, %ymm4
           vmulpd %ymm6, %ymm4, %ymm4
           vbroadcastsd 168($4), %ymm5
           vpxor %ymm6, %ymm6, %ymm6
           vcmppd $$2, %ymm5, %ymm7, %ymm2
           vblendvpd %ymm2, %ymm6, %ymm4, %ymm4
           vcmppd $$3, %ymm0, %ymm0, %ymm2
           vaddpd %ymm0, %ymm0, %ymm5
           vblendvpd %ymm2, %ymm5, %ymm4, %ymm4
           vaddpd %ymm14, %ymm4, %ymm5
           vcmppd $$2, %ymm0, %ymm6, %ymm2
           vblendvpd %ymm2, %ymm14, %ymm4, %ymm4
           vdivpd %ymm5, %ymm4, %ymm4
           vmovupd %ymm4, ($1, $0, 8)
           addq $$4, $0
           cmpq $3, $0
           jl 1b
           vzeroupper"
              : "=&r"(idx)
              : "r"(dst), "r"(src), "r"(vec_limit), "r"(lut)
              : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
      vec_limit.to_i32
    end

    @[TargetFeature({{target_feat}})]
    private def self.tanh_f64_{{suffix.id}}(dst : Pointer(Float64), src : Pointer(Float64), len : Int32) : Int32
      vec_limit = (len & ~3).to_i64
      return 0 if vec_limit == 0
      lut = SIMD::MathDetail::LUT_EXP_F64.to_unsafe
      idx = 0_i64
      asm("xorq $0, $0
           vbroadcastsd 0($4), %ymm8
           vbroadcastsd 8($4), %ymm9
           vbroadcastsd 16($4), %ymm10
           vbroadcastsd 144($4), %ymm11
           vbroadcastsd 184($4), %ymm12
           vbroadcastsd 24($4), %ymm13
           vbroadcastsd 136($4), %ymm14
           vbroadcastsd 192($4), %ymm15
           1:
           vmovupd ($2, $0, 8), %ymm0
           vpand %ymm12, %ymm0, %ymm7
           vbroadcastsd 200($4), %ymm1
           vmulpd %ymm7, %ymm1, %ymm1
           vmaxpd %ymm11, %ymm1, %ymm1
           {% if use_fma %}
             vmovapd %ymm1, %ymm2
             vfmadd213pd %ymm13, %ymm8, %ymm2
           {% else %}
             vmulpd %ymm8, %ymm1, %ymm2
             vaddpd %ymm13, %ymm2, %ymm2
           {% end %}
           vbroadcastsd 32($4), %ymm5
           vpsubq %ymm5, %ymm2, %ymm3
           vsubpd %ymm13, %ymm2, %ymm2
           {% if use_fma %}
             vfnmadd231pd %ymm9, %ymm2, %ymm1
             vfnmadd231pd %ymm10, %ymm2, %ymm1
             vbroadcastsd 40($4), %ymm4
             {% for off in [48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128] %}
               vbroadcastsd {{off}}($4), %ymm5
               vfmadd213pd %ymm5, %ymm1, %ymm4
             {% end %}
             vmulpd %ymm1, %ymm1, %ymm6
             vfmadd213pd %ymm1, %ymm6, %ymm4
           {% else %}
             vmulpd %ymm9, %ymm2, %ymm5
             vsubpd %ymm5, %ymm1, %ymm1
             vmulpd %ymm10, %ymm2, %ymm5
             vsubpd %ymm5, %ymm1, %ymm1
             vbroadcastsd 40($4), %ymm4
             {% for off in [48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128] %}
               vbroadcastsd {{off}}($4), %ymm5
               vmulpd %ymm1, %ymm4, %ymm4
               vaddpd %ymm5, %ymm4, %ymm4
             {% end %}
             vmulpd %ymm1, %ymm1, %ymm6
             vmulpd %ymm6, %ymm4, %ymm4
             vaddpd %ymm1, %ymm4, %ymm4
           {% end %}
           vaddpd %ymm14, %ymm4, %ymm4
           vpsrlq $$1, %ymm3, %ymm5
           vpsubq %ymm5, %ymm3, %ymm6
           vpsllq $$52, %ymm5, %ymm5
           vpsllq $$52, %ymm6, %ymm6
           vmulpd %ymm5, %ymm4, %ymm4
           vmulpd %ymm6, %ymm4, %ymm4
           vsubpd %ymm4, %ymm14, %ymm5
           vaddpd %ymm4, %ymm14, %ymm6
           vdivpd %ymm6, %ymm5, %ymm4
           vmulpd %ymm7, %ymm7, %ymm1
           vbroadcastsd 216($4), %ymm2
           {% for off in [224, 232, 240] %}
             vbroadcastsd {{off}}($4), %ymm5
             {% if use_fma %}
               vfmadd213pd %ymm5, %ymm1, %ymm2
             {% else %}
               vmulpd %ymm1, %ymm2, %ymm2
               vaddpd %ymm5, %ymm2, %ymm2
             {% end %}
           {% end %}
           vmovapd %ymm14, %ymm3
           {% for off in [248, 256, 264, 272] %}
             vbroadcastsd {{off}}($4), %ymm5
             {% if use_fma %}
               vfmadd213pd %ymm5, %ymm1, %ymm3
             {% else %}
               vmulpd %ymm1, %ymm3, %ymm3
               vaddpd %ymm5, %ymm3, %ymm3
             {% end %}
           {% end %}
           vdivpd %ymm3, %ymm2, %ymm2
           vmulpd %ymm1, %ymm7, %ymm3
           {% if use_fma %}
             vfmadd213pd %ymm7, %ymm3, %ymm2
           {% else %}
             vmulpd %ymm3, %ymm2, %ymm2
             vaddpd %ymm7, %ymm2, %ymm2
           {% end %}
           vbroadcastsd 128($4), %ymm5
           vcmppd $$1, %ymm5, %ymm7, %ymm6
           vblendvpd %ymm6, %ymm2, %ymm4, %ymm4
           vbroadcastsd 208($4), %ymm5
           vcmppd $$2, %ymm7, %ymm5, %ymm6
           vblendvpd %ymm6, %ymm14, %ymm4, %ymm4
           vpand %ymm15, %ymm0, %ymm5
           vpor %ymm5, %ymm4, %ymm4
           vcmppd $$3, %ymm0, %ymm0, %ymm6
           vaddpd %ymm0, %ymm0, %ymm5
           vblendvpd %ymm6, %ymm5, %ymm4, %ymm4
           vmovupd %ymm4, ($1, $0, 8)
           addq $$4, $0
           cmpq $3, $0
           jl 1b
           vzeroupper"
              : "=&r"(idx)
              : "r"(dst), "r"(src), "r"(vec_limit), "r"(lut)
              : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
      vec_limit.to_i32
    end
  end

  define_avx2_f64_kernels avx2_fma, "+avx2,+fma", true
  define_avx2_f64_kernels avx2, "+avx2", false

  # ============================ SSE2 (2xF64) =================================

  {% begin %}

  private def self.exp_f64_sse2(dst : Pointer(Float64), src : Pointer(Float64), len : Int32) : Int32
    vec_limit = (len & ~1).to_i64
    return 0 if vec_limit == 0
    lut = SIMD::MathDetail::LUT_EXP_F64.to_unsafe
    idx = 0_i64
    asm("xorq $0, $0
         movsd 0($4), %xmm8
         unpcklpd %xmm8, %xmm8
         movsd 8($4), %xmm9
         unpcklpd %xmm9, %xmm9
         movsd 16($4), %xmm10
         unpcklpd %xmm10, %xmm10
         movsd 144($4), %xmm11
         unpcklpd %xmm11, %xmm11
         movsd 152($4), %xmm12
         unpcklpd %xmm12, %xmm12
         movsd 24($4), %xmm13
         unpcklpd %xmm13, %xmm13
         movsd 136($4), %xmm14
         unpcklpd %xmm14, %xmm14
         1:
         movupd ($2, $0, 8), %xmm7
         movapd %xmm7, %xmm1
         maxpd %xmm11, %xmm1
         minpd %xmm12, %xmm1
         movapd %xmm1, %xmm2
         mulpd %xmm8, %xmm2
         addpd %xmm13, %xmm2
         movsd 32($4), %xmm5
         unpcklpd %xmm5, %xmm5
         movdqa %xmm2, %xmm3
         psubq %xmm5, %xmm3
         subpd %xmm13, %xmm2
         movapd %xmm2, %xmm5
         mulpd %xmm9, %xmm5
         subpd %xmm5, %xmm1
         movapd %xmm2, %xmm5
         mulpd %xmm10, %xmm5
         subpd %xmm5, %xmm1
         movsd 40($4), %xmm4
         unpcklpd %xmm4, %xmm4
         {% for off in [48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128] %}
           movsd {{off}}($4), %xmm5
           unpcklpd %xmm5, %xmm5
           mulpd %xmm1, %xmm4
           addpd %xmm5, %xmm4
         {% end %}
         movapd %xmm1, %xmm6
         mulpd %xmm1, %xmm6
         mulpd %xmm6, %xmm4
         addpd %xmm1, %xmm4
         addpd %xmm14, %xmm4
         movdqa %xmm3, %xmm5
         psrlq $$1, %xmm5
         movdqa %xmm3, %xmm6
         psubq %xmm5, %xmm6
         psllq $$52, %xmm5
         psllq $$52, %xmm6
         mulpd %xmm5, %xmm4
         mulpd %xmm6, %xmm4
         movsd 160($4), %xmm0
         unpcklpd %xmm0, %xmm0
         cmppd $$2, %xmm7, %xmm0
         movsd 176($4), %xmm6
         unpcklpd %xmm6, %xmm6
         movapd %xmm0, %xmm15
         andpd %xmm6, %xmm15
         andnpd %xmm4, %xmm0
         orpd %xmm15, %xmm0
         movapd %xmm0, %xmm4
         movapd %xmm7, %xmm0
         movsd 168($4), %xmm5
         unpcklpd %xmm5, %xmm5
         cmppd $$2, %xmm5, %xmm0
         pxor %xmm6, %xmm6
         movapd %xmm0, %xmm15
         andpd %xmm6, %xmm15
         andnpd %xmm4, %xmm0
         orpd %xmm15, %xmm0
         movapd %xmm0, %xmm4
         movapd %xmm7, %xmm0
         cmppd $$3, %xmm7, %xmm0
         addpd %xmm7, %xmm7
         movapd %xmm0, %xmm15
         andpd %xmm7, %xmm15
         andnpd %xmm4, %xmm0
         orpd %xmm15, %xmm0
         movupd %xmm0, ($1, $0, 8)
         addq $$2, $0
         cmpq $3, $0
         jl 1b"
            : "=&r"(idx)
            : "r"(dst), "r"(src), "r"(vec_limit), "r"(lut)
            : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15", "cc", "memory" : "volatile")
    vec_limit.to_i32
  end

  private def self.log_f64_sse2(dst : Pointer(Float64), src : Pointer(Float64), len : Int32) : Int32
    vec_limit = (len & ~1).to_i64
    return 0 if vec_limit == 0
    lut = SIMD::MathDetail::LUT_LOG_F64.to_unsafe
    idx = 0_i64
    asm("xorq $0, $0
         movsd 0($4), %xmm8
         unpcklpd %xmm8, %xmm8
         movsd 8($4), %xmm9
         unpcklpd %xmm9, %xmm9
         movsd 24($4), %xmm10
         unpcklpd %xmm10, %xmm10
         movsd 32($4), %xmm11
         unpcklpd %xmm11, %xmm11
         movsd 40($4), %xmm12
         unpcklpd %xmm12, %xmm12
         movsd 64($4), %xmm13
         unpcklpd %xmm13, %xmm13
         movsd 80($4), %xmm14
         unpcklpd %xmm14, %xmm14
         1:
         movupd ($2, $0, 8), %xmm7
         movapd %xmm7, %xmm0
         cmppd $$1, %xmm8, %xmm0
         movapd %xmm7, %xmm1
         mulpd %xmm9, %xmm1
         movapd %xmm0, %xmm15
         andpd %xmm1, %xmm15
         movapd %xmm0, %xmm2
         andnpd %xmm7, %xmm2
         orpd %xmm15, %xmm2
         movsd 16($4), %xmm5
         unpcklpd %xmm5, %xmm5
         movapd %xmm0, %xmm1
         andpd %xmm5, %xmm1
         movdqa %xmm2, %xmm3
         paddq %xmm10, %xmm3
         movdqa %xmm3, %xmm4
         psrlq $$52, %xmm4
         movsd 48($4), %xmm5
         unpcklpd %xmm5, %xmm5
         por %xmm5, %xmm4
         movsd 56($4), %xmm5
         unpcklpd %xmm5, %xmm5
         subpd %xmm5, %xmm4
         subpd %xmm1, %xmm4
         pand %xmm12, %xmm3
         paddq %xmm11, %xmm3
         subpd %xmm13, %xmm3
         movapd %xmm3, %xmm1
         movsd 72($4), %xmm2
         unpcklpd %xmm2, %xmm2
         addpd %xmm1, %xmm2
         movapd %xmm1, %xmm3
         divpd %xmm2, %xmm3
         movapd %xmm3, %xmm2
         mulpd %xmm2, %xmm3
         movsd 88($4), %xmm5
         unpcklpd %xmm5, %xmm5
         {% for off in [96, 104, 112, 120, 128, 136, 144, 152] %}
           movsd {{off}}($4), %xmm6
           unpcklpd %xmm6, %xmm6
           mulpd %xmm3, %xmm5
           addpd %xmm6, %xmm5
         {% end %}
         mulpd %xmm3, %xmm5
         movapd %xmm1, %xmm6
         mulpd %xmm1, %xmm6
         mulpd %xmm14, %xmm6
         addpd %xmm6, %xmm5
         mulpd %xmm2, %xmm5
         movsd 168($4), %xmm3
         unpcklpd %xmm3, %xmm3
         mulpd %xmm4, %xmm3
         addpd %xmm3, %xmm5
         subpd %xmm5, %xmm6
         movapd %xmm1, %xmm5
         subpd %xmm6, %xmm5
         movsd 160($4), %xmm3
         unpcklpd %xmm3, %xmm3
         mulpd %xmm4, %xmm3
         addpd %xmm3, %xmm5
         movsd 184($4), %xmm6
         unpcklpd %xmm6, %xmm6
         movapd %xmm7, %xmm0
         cmppd $$0, %xmm6, %xmm0
         movapd %xmm0, %xmm15
         andpd %xmm6, %xmm15
         andnpd %xmm5, %xmm0
         orpd %xmm15, %xmm0
         movapd %xmm0, %xmm5
         pxor %xmm6, %xmm6
         movsd 176($4), %xmm3
         unpcklpd %xmm3, %xmm3
         movapd %xmm7, %xmm0
         cmppd $$0, %xmm6, %xmm0
         movapd %xmm0, %xmm15
         andpd %xmm3, %xmm15
         andnpd %xmm5, %xmm0
         orpd %xmm15, %xmm0
         movapd %xmm0, %xmm5
         movsd 192($4), %xmm3
         unpcklpd %xmm3, %xmm3
         movapd %xmm7, %xmm0
         cmppd $$1, %xmm6, %xmm0
         movapd %xmm0, %xmm15
         andpd %xmm3, %xmm15
         andnpd %xmm5, %xmm0
         orpd %xmm15, %xmm0
         movapd %xmm0, %xmm5
         movapd %xmm7, %xmm0
         cmppd $$3, %xmm7, %xmm0
         movapd %xmm0, %xmm15
         andpd %xmm3, %xmm15
         andnpd %xmm5, %xmm0
         orpd %xmm15, %xmm0
         movupd %xmm0, ($1, $0, 8)
         addq $$2, $0
         cmpq $3, $0
         jl 1b"
            : "=&r"(idx)
            : "r"(dst), "r"(src), "r"(vec_limit), "r"(lut)
            : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15", "cc", "memory" : "volatile")
    vec_limit.to_i32
  end

  private def self.sigmoid_f64_sse2(dst : Pointer(Float64), src : Pointer(Float64), len : Int32) : Int32
    vec_limit = (len & ~1).to_i64
    return 0 if vec_limit == 0
    lut = SIMD::MathDetail::LUT_EXP_F64.to_unsafe
    idx = 0_i64
    asm("xorq $0, $0
         movsd 0($4), %xmm8
         unpcklpd %xmm8, %xmm8
         movsd 8($4), %xmm9
         unpcklpd %xmm9, %xmm9
         movsd 16($4), %xmm10
         unpcklpd %xmm10, %xmm10
         movsd 144($4), %xmm11
         unpcklpd %xmm11, %xmm11
         movsd 192($4), %xmm12
         unpcklpd %xmm12, %xmm12
         movsd 24($4), %xmm13
         unpcklpd %xmm13, %xmm13
         movsd 136($4), %xmm14
         unpcklpd %xmm14, %xmm14
         1:
         movupd ($2, $0, 8), %xmm7
         movapd %xmm7, %xmm1
         orpd %xmm12, %xmm1
         movapd %xmm1, %xmm2
         maxpd %xmm11, %xmm1
         movapd %xmm1, %xmm3
         mulpd %xmm8, %xmm3
         addpd %xmm13, %xmm3
         movsd 32($4), %xmm5
         unpcklpd %xmm5, %xmm5
         movdqa %xmm3, %xmm0
         psubq %xmm5, %xmm0
         subpd %xmm13, %xmm3
         movapd %xmm3, %xmm5
         mulpd %xmm9, %xmm5
         subpd %xmm5, %xmm1
         mulpd %xmm10, %xmm3
         subpd %xmm3, %xmm1
         movdqa %xmm0, %xmm3
         movsd 40($4), %xmm4
         unpcklpd %xmm4, %xmm4
         {% for off in [48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128] %}
           movsd {{off}}($4), %xmm5
           unpcklpd %xmm5, %xmm5
           mulpd %xmm1, %xmm4
           addpd %xmm5, %xmm4
         {% end %}
         movapd %xmm1, %xmm6
         mulpd %xmm1, %xmm6
         mulpd %xmm6, %xmm4
         addpd %xmm1, %xmm4
         addpd %xmm14, %xmm4
         movdqa %xmm3, %xmm5
         psrlq $$1, %xmm5
         movdqa %xmm3, %xmm6
         psubq %xmm5, %xmm6
         psllq $$52, %xmm5
         psllq $$52, %xmm6
         mulpd %xmm5, %xmm4
         mulpd %xmm6, %xmm4
         movapd %xmm2, %xmm0
         movsd 168($4), %xmm5
         unpcklpd %xmm5, %xmm5
         cmppd $$2, %xmm5, %xmm0
         pxor %xmm6, %xmm6
         movapd %xmm0, %xmm15
         andpd %xmm6, %xmm15
         andnpd %xmm4, %xmm0
         orpd %xmm15, %xmm0
         movapd %xmm0, %xmm4
         movapd %xmm7, %xmm0
         cmppd $$3, %xmm7, %xmm0
         movapd %xmm7, %xmm5
         addpd %xmm7, %xmm5
         movapd %xmm0, %xmm15
         andpd %xmm5, %xmm15
         andnpd %xmm4, %xmm0
         orpd %xmm15, %xmm0
         movapd %xmm0, %xmm4
         movapd %xmm4, %xmm5
         addpd %xmm14, %xmm5
         pxor %xmm0, %xmm0
         cmppd $$2, %xmm7, %xmm0
         movapd %xmm0, %xmm15
         andpd %xmm14, %xmm15
         andnpd %xmm4, %xmm0
         orpd %xmm15, %xmm0
         divpd %xmm5, %xmm0
         movupd %xmm0, ($1, $0, 8)
         addq $$2, $0
         cmpq $3, $0
         jl 1b"
            : "=&r"(idx)
            : "r"(dst), "r"(src), "r"(vec_limit), "r"(lut)
            : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15", "cc", "memory" : "volatile")
    vec_limit.to_i32
  end

  private def self.tanh_f64_sse2(dst : Pointer(Float64), src : Pointer(Float64), len : Int32) : Int32
    vec_limit = (len & ~1).to_i64
    return 0 if vec_limit == 0
    lut = SIMD::MathDetail::LUT_EXP_F64.to_unsafe
    idx = 0_i64
    asm("xorq $0, $0
         movsd 0($4), %xmm8
         unpcklpd %xmm8, %xmm8
         movsd 8($4), %xmm9
         unpcklpd %xmm9, %xmm9
         movsd 16($4), %xmm10
         unpcklpd %xmm10, %xmm10
         movsd 144($4), %xmm11
         unpcklpd %xmm11, %xmm11
         movsd 24($4), %xmm13
         unpcklpd %xmm13, %xmm13
         movsd 136($4), %xmm14
         unpcklpd %xmm14, %xmm14
         1:
         movupd ($2, $0, 8), %xmm7
         movsd 184($4), %xmm12
         unpcklpd %xmm12, %xmm12
         andpd %xmm7, %xmm12
         movsd 200($4), %xmm1
         unpcklpd %xmm1, %xmm1
         mulpd %xmm12, %xmm1
         maxpd %xmm11, %xmm1
         movapd %xmm1, %xmm2
         mulpd %xmm8, %xmm2
         addpd %xmm13, %xmm2
         movsd 32($4), %xmm5
         unpcklpd %xmm5, %xmm5
         movdqa %xmm2, %xmm3
         psubq %xmm5, %xmm3
         subpd %xmm13, %xmm2
         movapd %xmm2, %xmm5
         mulpd %xmm9, %xmm5
         subpd %xmm5, %xmm1
         mulpd %xmm10, %xmm2
         subpd %xmm2, %xmm1
         movsd 40($4), %xmm4
         unpcklpd %xmm4, %xmm4
         {% for off in [48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128] %}
           movsd {{off}}($4), %xmm5
           unpcklpd %xmm5, %xmm5
           mulpd %xmm1, %xmm4
           addpd %xmm5, %xmm4
         {% end %}
         movapd %xmm1, %xmm6
         mulpd %xmm1, %xmm6
         mulpd %xmm6, %xmm4
         addpd %xmm1, %xmm4
         addpd %xmm14, %xmm4
         movdqa %xmm3, %xmm5
         psrlq $$1, %xmm5
         movdqa %xmm3, %xmm6
         psubq %xmm5, %xmm6
         psllq $$52, %xmm5
         psllq $$52, %xmm6
         mulpd %xmm5, %xmm4
         mulpd %xmm6, %xmm4
         movapd %xmm14, %xmm5
         subpd %xmm4, %xmm5
         addpd %xmm14, %xmm4
         divpd %xmm4, %xmm5
         movapd %xmm5, %xmm4
         movapd %xmm12, %xmm1
         mulpd %xmm12, %xmm1
         movsd 216($4), %xmm2
         unpcklpd %xmm2, %xmm2
         {% for off in [224, 232, 240] %}
           movsd {{off}}($4), %xmm5
           unpcklpd %xmm5, %xmm5
           mulpd %xmm1, %xmm2
           addpd %xmm5, %xmm2
         {% end %}
         movapd %xmm14, %xmm3
         {% for off in [248, 256, 264, 272] %}
           movsd {{off}}($4), %xmm5
           unpcklpd %xmm5, %xmm5
           mulpd %xmm1, %xmm3
           addpd %xmm5, %xmm3
         {% end %}
         divpd %xmm3, %xmm2
         mulpd %xmm12, %xmm1
         mulpd %xmm1, %xmm2
         addpd %xmm12, %xmm2
         movapd %xmm12, %xmm0
         movsd 128($4), %xmm5
         unpcklpd %xmm5, %xmm5
         cmppd $$1, %xmm5, %xmm0
         movapd %xmm0, %xmm15
         andpd %xmm2, %xmm15
         andnpd %xmm4, %xmm0
         orpd %xmm15, %xmm0
         movapd %xmm0, %xmm4
         movsd 208($4), %xmm0
         unpcklpd %xmm0, %xmm0
         cmppd $$2, %xmm12, %xmm0
         movapd %xmm0, %xmm15
         andpd %xmm14, %xmm15
         andnpd %xmm4, %xmm0
         orpd %xmm15, %xmm0
         movapd %xmm0, %xmm4
         movsd 192($4), %xmm5
         unpcklpd %xmm5, %xmm5
         andpd %xmm7, %xmm5
         orpd %xmm5, %xmm4
         movapd %xmm7, %xmm0
         cmppd $$3, %xmm7, %xmm0
         addpd %xmm7, %xmm7
         movapd %xmm0, %xmm15
         andpd %xmm7, %xmm15
         andnpd %xmm4, %xmm0
         orpd %xmm15, %xmm0
         movupd %xmm0, ($1, $0, 8)
         addq $$2, $0
         cmpq $3, $0
         jl 1b"
            : "=&r"(idx)
            : "r"(dst), "r"(src), "r"(vec_limit), "r"(lut)
            : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15", "cc", "memory" : "volatile")
    vec_limit.to_i32
  end
  {% end %}

  # ===================== Float64 Trig Kernels (AVX-512 / AVX2 / SSE2) ========

  # :nodoc:
  macro define_trig_f64_avx512(fn_name, mode)
    @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl,+fma")]
    private def self.{{fn_name.id}}({% if mode == 2 %}sin_dst : Pointer(Float64), cos_dst : Pointer(Float64){% else %}dst : Pointer(Float64){% end %}, src : Pointer(Float64), start_idx : Int32, vec_limit : Int32) : Int32
      lut = SIMD::MathDetail::LUT_TRIG_F64.to_unsafe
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
      idx.to_i32
    end
  end

  define_trig_f64_avx512 sin_f64_avx512_chunk, 0
  define_trig_f64_avx512 cos_f64_avx512_chunk, 1
  define_trig_f64_avx512 sincos_f64_avx512_chunk, 2

  # :nodoc:
  macro define_trig_f64_avx2_kernels(suffix, target_feat, use_fma)
    {% for trig_cfg in [{:sin, 0}, {:cos, 1}, {:sincos, 2}] %}
      {% tname = trig_cfg[0] %}
      {% mode = trig_cfg[1] %}
      @[TargetFeature({{target_feat}})]
      private def self.{{tname.id}}_f64_{{suffix.id}}_chunk({% if mode == 2 %}sin_dst : Pointer(Float64), cos_dst : Pointer(Float64){% else %}dst : Pointer(Float64){% end %}, src : Pointer(Float64), start_idx : Int32, vec_limit : Int32) : Int32
        lut = SIMD::MathDetail::LUT_TRIG_F64.to_unsafe
        start_i64 = start_idx.to_i64
        idx = 0_i64
        limit_i64 = vec_limit.to_i64
        mask_tmp = 0_u32
        asm("movq $6, $0
             vbroadcastsd 0($5), %ymm8
             vbroadcastsd 8($5), %ymm9
             vbroadcastsd 16($5), %ymm10
             vbroadcastsd 24($5), %ymm11
             vbroadcastsd 32($5), %ymm12
             vbroadcastsd 40($5), %ymm13
             vbroadcastsd 48($5), %ymm14
             vbroadcastsd 56($5), %ymm15
             1:
             cmpq $4, $0
             jge 2f
             vmovupd ($3, $0, 8), %ymm0
             vpand %ymm8, %ymm0, %ymm1
             vcmppd $$2, %ymm10, %ymm1, %ymm2
             vmovmskpd %ymm2, $1
             cmpl $$0xF, $1
             jne 2f
             {% if use_fma %}
               vmovapd %ymm1, %ymm2
               vfmadd213pd %ymm12, %ymm11, %ymm2
             {% else %}
               vmulpd %ymm11, %ymm1, %ymm2
               vaddpd %ymm12, %ymm2, %ymm2
             {% end %}
             vmovdqa %ymm2, %ymm3
             vsubpd %ymm12, %ymm2, %ymm2
             {% if use_fma %}
               vfnmadd231pd %ymm13, %ymm2, %ymm1
               vfnmadd231pd %ymm14, %ymm2, %ymm1
               vfnmadd231pd %ymm15, %ymm2, %ymm1
             {% else %}
               vmulpd %ymm13, %ymm2, %ymm4
               vsubpd %ymm4, %ymm1, %ymm1
               vmulpd %ymm14, %ymm2, %ymm4
               vsubpd %ymm4, %ymm1, %ymm1
               vmulpd %ymm15, %ymm2, %ymm4
               vsubpd %ymm4, %ymm1, %ymm1
             {% end %}
             vmulpd %ymm1, %ymm1, %ymm2
             vbroadcastsd 120($5), %ymm4
             {% for off in [112, 104, 96, 88, 80, 72, 64] %}
               vbroadcastsd {{off}}($5), %ymm5
               {% if use_fma %}
                 vfmadd213pd %ymm5, %ymm2, %ymm4
               {% else %}
                 vmulpd %ymm2, %ymm4, %ymm4
                 vaddpd %ymm5, %ymm4, %ymm4
               {% end %}
             {% end %}
             vmulpd %ymm2, %ymm1, %ymm5
             {% if use_fma %}
               vfmadd213pd %ymm1, %ymm5, %ymm4
             {% else %}
               vmulpd %ymm5, %ymm4, %ymm4
               vaddpd %ymm1, %ymm4, %ymm4
             {% end %}
             vbroadcastsd 184($5), %ymm5
             {% for off in [176, 168, 160, 152, 144, 136, 128, 192, 200] %}
               vbroadcastsd {{off}}($5), %ymm6
               {% if use_fma %}
                 vfmadd213pd %ymm6, %ymm2, %ymm5
               {% else %}
                 vmulpd %ymm2, %ymm5, %ymm5
                 vaddpd %ymm6, %ymm5, %ymm5
               {% end %}
             {% end %}
             vbroadcastsd 208($5), %ymm6
             vpand %ymm6, %ymm3, %ymm2
             vpsllq $$63, %ymm2, %ymm2
             {% if mode == 0 || mode == 2 %}
               vblendvpd %ymm2, %ymm5, %ymm4, %ymm7
               vbroadcastsd 216($5), %ymm1
               vpand %ymm1, %ymm3, %ymm1
               vpsllq $$62, %ymm1, %ymm1
               vpand %ymm9, %ymm0, %ymm0
               vpxor %ymm0, %ymm1, %ymm1
               vpxor %ymm1, %ymm7, %ymm7
               vmovupd %ymm7, ($2, $0, 8)
             {% end %}
             {% if mode == 1 || mode == 2 %}
               vblendvpd %ymm2, %ymm4, %ymm5, %ymm7
               vpaddq %ymm6, %ymm3, %ymm1
               vbroadcastsd 216($5), %ymm6
               vpand %ymm6, %ymm1, %ymm1
               vpsllq $$62, %ymm1, %ymm1
               vpxor %ymm1, %ymm7, %ymm7
               {% if mode == 2 %}
                 vmovupd %ymm7, ($7, $0, 8)
               {% else %}
                 vmovupd %ymm7, ($2, $0, 8)
               {% end %}
             {% end %}
             addq $$4, $0
             jmp 1b
             2:
             vzeroupper"
                : "=&r"(idx), "=&r"(mask_tmp)
                : "r"({% if mode == 2 %}sin_dst{% else %}dst{% end %}), "r"(src), "r"(limit_i64), "r"(lut), "r"(start_i64){% if mode == 2 %}, "r"(cos_dst){% end %}
                : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
        idx.to_i32
      end
    {% end %}
  end

  define_trig_f64_avx2_kernels avx2_fma, "+avx2,+fma", true
  define_trig_f64_avx2_kernels avx2, "+avx2", false

  # :nodoc:
  macro define_trig_f64_sse2(fn_name, mode)
    private def self.{{fn_name.id}}({% if mode == 2 %}sin_dst : Pointer(Float64), cos_dst : Pointer(Float64){% else %}dst : Pointer(Float64){% end %}, src : Pointer(Float64), start_idx : Int32, vec_limit : Int32) : Int32
      lut = SIMD::MathDetail::LUT_TRIG_F64.to_unsafe
      start_i64 = start_idx.to_i64
      idx = 0_i64
      limit_i64 = vec_limit.to_i64
      mask_tmp = 0_u32
      asm("movq $6, $0
           movsd 0($5), %xmm8
           unpcklpd %xmm8, %xmm8
           movsd 8($5), %xmm9
           unpcklpd %xmm9, %xmm9
           movsd 16($5), %xmm10
           unpcklpd %xmm10, %xmm10
           movsd 24($5), %xmm11
           unpcklpd %xmm11, %xmm11
           movsd 32($5), %xmm12
           unpcklpd %xmm12, %xmm12
           movsd 40($5), %xmm13
           unpcklpd %xmm13, %xmm13
           movsd 48($5), %xmm14
           unpcklpd %xmm14, %xmm14
           1:
           cmpq $4, $0
           jge 2f
           movupd ($3, $0, 8), %xmm7
           movapd %xmm7, %xmm1
           andpd %xmm8, %xmm1
           movapd %xmm1, %xmm0
           cmppd $$2, %xmm10, %xmm0
           movmskpd %xmm0, $1
           cmpl $$0x3, $1
           jne 2f
           movapd %xmm1, %xmm2
           mulpd %xmm11, %xmm2
           addpd %xmm12, %xmm2
           movdqa %xmm2, %xmm3
           subpd %xmm12, %xmm2
           movapd %xmm2, %xmm4
           mulpd %xmm13, %xmm4
           subpd %xmm4, %xmm1
           movapd %xmm2, %xmm4
           mulpd %xmm14, %xmm4
           subpd %xmm4, %xmm1
           movsd 56($5), %xmm4
           unpcklpd %xmm4, %xmm4
           mulpd %xmm2, %xmm4
           subpd %xmm4, %xmm1
           movapd %xmm1, %xmm2
           mulpd %xmm1, %xmm2
           movsd 120($5), %xmm4
           unpcklpd %xmm4, %xmm4
           {% for off in [112, 104, 96, 88, 80, 72, 64] %}
             movsd {{off}}($5), %xmm5
             unpcklpd %xmm5, %xmm5
             mulpd %xmm2, %xmm4
             addpd %xmm5, %xmm4
           {% end %}
           movapd %xmm2, %xmm5
           mulpd %xmm1, %xmm5
           mulpd %xmm5, %xmm4
           addpd %xmm1, %xmm4
           movsd 184($5), %xmm5
           unpcklpd %xmm5, %xmm5
           {% for off in [176, 168, 160, 152, 144, 136, 128, 192, 200] %}
             movsd {{off}}($5), %xmm6
             unpcklpd %xmm6, %xmm6
             mulpd %xmm2, %xmm5
             addpd %xmm6, %xmm5
           {% end %}
           movsd 208($5), %xmm6
           unpcklpd %xmm6, %xmm6
           movdqa %xmm3, %xmm1
           pand %xmm6, %xmm1
           pxor %xmm2, %xmm2
           psubq %xmm1, %xmm2
           {% if mode == 0 || mode == 2 %}
             movapd %xmm2, %xmm0
             movapd %xmm2, %xmm15
             andpd %xmm5, %xmm15
             andnpd %xmm4, %xmm0
             orpd %xmm15, %xmm0
             movsd 216($5), %xmm1
             unpcklpd %xmm1, %xmm1
             pand %xmm3, %xmm1
             psllq $$62, %xmm1
             movapd %xmm7, %xmm15
             andpd %xmm9, %xmm15
             xorpd %xmm15, %xmm1
             xorpd %xmm1, %xmm0
             movupd %xmm0, ($2, $0, 8)
           {% end %}
           {% if mode == 1 || mode == 2 %}
             movapd %xmm2, %xmm0
             movapd %xmm2, %xmm15
             andpd %xmm4, %xmm15
             andnpd %xmm5, %xmm0
             orpd %xmm15, %xmm0
             movdqa %xmm3, %xmm1
             paddq %xmm6, %xmm1
             movsd 216($5), %xmm15
             unpcklpd %xmm15, %xmm15
             pand %xmm15, %xmm1
             psllq $$62, %xmm1
             xorpd %xmm1, %xmm0
             {% if mode == 2 %}
               movupd %xmm0, ($7, $0, 8)
             {% else %}
               movupd %xmm0, ($2, $0, 8)
             {% end %}
           {% end %}
           addq $$2, $0
           jmp 1b
           2:"
              : "=&r"(idx), "=&r"(mask_tmp)
              : "r"({% if mode == 2 %}sin_dst{% else %}dst{% end %}), "r"(src), "r"(limit_i64), "r"(lut), "r"(start_i64){% if mode == 2 %}, "r"(cos_dst){% end %}
              : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15", "cc", "memory" : "volatile")
      idx.to_i32
    end
  end

  define_trig_f64_sse2 sin_f64_sse2_chunk, 0
  define_trig_f64_sse2 cos_f64_sse2_chunk, 1
  define_trig_f64_sse2 sincos_f64_sse2_chunk, 2

  # ===========================================================================
  # Track 4 ML Activations: x86-64 GELU (f32/f64) & Softmax Pass Kernels
  # ===========================================================================

  # ========================== GELU Float32 ===================================

  @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl,+fma")]
  private def self.gelu_f32_avx512(dst : Pointer(Float32), src : Pointer(Float32), len : Int32) : Int32
    vec_limit = (len & ~15).to_i64
    return 0 if vec_limit == 0
    lut = SIMD::MathDetail::LUT_EXP.to_unsafe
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
    vec_limit.to_i32
  end

  # :nodoc:
  macro define_gelu_f32_avx2(suffix, target_feat, use_fma)
    @[TargetFeature({{target_feat}})]
    private def self.gelu_f32_{{suffix.id}}(dst : Pointer(Float32), src : Pointer(Float32), len : Int32) : Int32
      vec_limit = (len & ~7).to_i64
      return 0 if vec_limit == 0
      lut = SIMD::MathDetail::LUT_EXP.to_unsafe
      idx = 0_i64
      asm("xorq $0, $0
           vbroadcastss 0($4), %ymm8
           vbroadcastss 4($4), %ymm9
           vbroadcastss 8($4), %ymm10
           vbroadcastss 40($4), %ymm11
           vbroadcastss 64($4), %ymm12
           vbroadcastss 60($4), %ymm13
           vbroadcastss 36($4), %ymm14
           vbroadcastss 112($4), %ymm15
           1:
           vmovups ($2, $0, 4), %ymm0
           vpand %ymm12, %ymm0, %ymm7
           vmulps %ymm7, %ymm7, %ymm1
           vmulps %ymm7, %ymm1, %ymm1
           vbroadcastss 116($4), %ymm2
           {% if use_fma %}
             vfmadd231ps %ymm2, %ymm1, %ymm7
           {% else %}
             vmulps %ymm2, %ymm1, %ymm1
             vaddps %ymm1, %ymm7, %ymm7
           {% end %}
           vmulps %ymm15, %ymm7, %ymm7
           vmaxps %ymm11, %ymm7, %ymm1
           vmulps %ymm8, %ymm1, %ymm2
           vcvtps2dq %ymm2, %ymm3
           vcvtdq2ps %ymm3, %ymm2
           {% if use_fma %}
             vfnmadd231ps %ymm9, %ymm2, %ymm1
             vfnmadd231ps %ymm10, %ymm2, %ymm1
             vbroadcastss 12($4), %ymm4
             {% for off in [16, 20, 24, 28, 32] %}
               vbroadcastss {{off}}($4), %ymm5
               vfmadd213ps %ymm5, %ymm1, %ymm4
             {% end %}
             vmulps %ymm1, %ymm1, %ymm6
             vfmadd213ps %ymm1, %ymm6, %ymm4
           {% else %}
             vmulps %ymm9, %ymm2, %ymm5
             vsubps %ymm5, %ymm1, %ymm1
             vmulps %ymm10, %ymm2, %ymm5
             vsubps %ymm5, %ymm1, %ymm1
             vbroadcastss 12($4), %ymm4
             {% for off in [16, 20, 24, 28, 32] %}
               vbroadcastss {{off}}($4), %ymm5
               vmulps %ymm1, %ymm4, %ymm4
               vaddps %ymm5, %ymm4, %ymm4
             {% end %}
             vmulps %ymm1, %ymm1, %ymm6
             vmulps %ymm6, %ymm4, %ymm4
             vaddps %ymm1, %ymm4, %ymm4
           {% end %}
           vaddps %ymm14, %ymm4, %ymm4
           vpsrad $$1, %ymm3, %ymm5
           vpsubd %ymm5, %ymm3, %ymm6
           vpaddd %ymm13, %ymm5, %ymm5
           vpaddd %ymm13, %ymm6, %ymm6
           vpslld $$23, %ymm5, %ymm5
           vpslld $$23, %ymm6, %ymm6
           vmulps %ymm5, %ymm4, %ymm4
           vmulps %ymm6, %ymm4, %ymm4
           vbroadcastss 52($4), %ymm5
           vpxor %ymm6, %ymm6, %ymm6
           vcmpps $$2, %ymm5, %ymm7, %ymm2
           vblendvps %ymm2, %ymm6, %ymm4, %ymm4
           vaddps %ymm14, %ymm4, %ymm5
           vmulps %ymm0, %ymm4, %ymm4
           vcmpps $$2, %ymm0, %ymm6, %ymm2
           vblendvps %ymm2, %ymm0, %ymm4, %ymm4
           vdivps %ymm5, %ymm4, %ymm4
           vbroadcastss 120($4), %ymm5
           vcmpps $$2, %ymm0, %ymm5, %ymm2
           vblendvps %ymm2, %ymm0, %ymm4, %ymm4
           vbroadcastss 124($4), %ymm5
           vcmpps $$2, %ymm5, %ymm0, %ymm2
           vblendvps %ymm2, %ymm6, %ymm4, %ymm4
           vcmpps $$3, %ymm0, %ymm0, %ymm2
           vaddps %ymm0, %ymm0, %ymm5
           vblendvps %ymm2, %ymm5, %ymm4, %ymm4
           vmovups %ymm4, ($1, $0, 4)
           addq $$8, $0
           cmpq $3, $0
           jl 1b
           vzeroupper"
              : "=&r"(idx)
              : "r"(dst), "r"(src), "r"(vec_limit), "r"(lut)
              : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
      vec_limit.to_i32
    end
  end

  define_gelu_f32_avx2 avx2_fma, "+avx2,+fma", true
  define_gelu_f32_avx2 avx2, "+avx2", false

  # :nodoc:
  macro define_gelu_f32_sse(suffix, use_sse41)
    {% if use_sse41 %}@[TargetFeature("+sse4.1")]{% end %}
    private def self.gelu_f32_{{suffix.id}}(dst : Pointer(Float32), src : Pointer(Float32), len : Int32) : Int32
      vec_limit = (len & ~3).to_i64
      return 0 if vec_limit == 0
      lut = SIMD::MathDetail::LUT_EXP.to_unsafe
      idx = 0_i64
      asm("xorq $0, $0
           movss 0($4), %xmm8
           pshufd $$0, %xmm8, %xmm8
           movss 4($4), %xmm9
           pshufd $$0, %xmm9, %xmm9
           movss 8($4), %xmm10
           pshufd $$0, %xmm10, %xmm10
           movss 40($4), %xmm11
           pshufd $$0, %xmm11, %xmm11
           movss 64($4), %xmm12
           pshufd $$0, %xmm12, %xmm12
           movss 60($4), %xmm13
           pshufd $$0, %xmm13, %xmm13
           movss 36($4), %xmm14
           pshufd $$0, %xmm14, %xmm14
           1:
           movups ($2, $0, 4), %xmm7
           movaps %xmm7, %xmm2
           andps %xmm12, %xmm2
           movaps %xmm2, %xmm1
           mulps %xmm2, %xmm1
           mulps %xmm2, %xmm1
           movss 116($4), %xmm3
           pshufd $$0, %xmm3, %xmm3
           mulps %xmm3, %xmm1
           addps %xmm1, %xmm2
           movss 112($4), %xmm3
           pshufd $$0, %xmm3, %xmm3
           mulps %xmm3, %xmm2
           movaps %xmm2, %xmm1
           maxps %xmm11, %xmm1
           movaps %xmm1, %xmm3
           mulps %xmm8, %xmm3
           cvtps2dq %xmm3, %xmm3
           cvtdq2ps %xmm3, %xmm5
           movaps %xmm5, %xmm6
           mulps %xmm9, %xmm6
           subps %xmm6, %xmm1
           mulps %xmm10, %xmm5
           subps %xmm5, %xmm1
           movss 12($4), %xmm4
           pshufd $$0, %xmm4, %xmm4
           {% for off in [16, 20, 24, 28, 32] %}
             movss {{off}}($4), %xmm5
             pshufd $$0, %xmm5, %xmm5
             mulps %xmm1, %xmm4
             addps %xmm5, %xmm4
           {% end %}
           movaps %xmm1, %xmm6
           mulps %xmm1, %xmm6
           mulps %xmm6, %xmm4
           addps %xmm1, %xmm4
           addps %xmm14, %xmm4
           movdqa %xmm3, %xmm5
           psrad $$1, %xmm5
           movdqa %xmm3, %xmm6
           psubd %xmm5, %xmm6
           paddd %xmm13, %xmm5
           paddd %xmm13, %xmm6
           pslld $$23, %xmm5
           pslld $$23, %xmm6
           mulps %xmm5, %xmm4
           mulps %xmm6, %xmm4
           movaps %xmm2, %xmm0
           movss 52($4), %xmm5
           pshufd $$0, %xmm5, %xmm5
           cmpps $$2, %xmm5, %xmm0
           pxor %xmm6, %xmm6
           {% if use_sse41 %}
           blendvps %xmm0, %xmm6, %xmm4
           {% else %}
           movaps %xmm0, %xmm15
           andps %xmm6, %xmm15
           andnps %xmm4, %xmm0
           orps %xmm15, %xmm0
           movaps %xmm0, %xmm4
           {% end %}
           movaps %xmm4, %xmm5
           addps %xmm14, %xmm5
           mulps %xmm7, %xmm4
           pxor %xmm0, %xmm0
           cmpps $$2, %xmm7, %xmm0
           {% if use_sse41 %}
           blendvps %xmm0, %xmm7, %xmm4
           {% else %}
           movaps %xmm0, %xmm15
           andps %xmm7, %xmm15
           andnps %xmm4, %xmm0
           orps %xmm15, %xmm0
           movaps %xmm0, %xmm4
           {% end %}
           divps %xmm5, %xmm4
           movss 120($4), %xmm0
           pshufd $$0, %xmm0, %xmm0
           cmpps $$2, %xmm7, %xmm0
           {% if use_sse41 %}
           blendvps %xmm0, %xmm7, %xmm4
           {% else %}
           movaps %xmm0, %xmm15
           andps %xmm7, %xmm15
           andnps %xmm4, %xmm0
           orps %xmm15, %xmm0
           movaps %xmm0, %xmm4
           {% end %}
           movaps %xmm7, %xmm0
           movss 124($4), %xmm5
           pshufd $$0, %xmm5, %xmm5
           cmpps $$2, %xmm5, %xmm0
           {% if use_sse41 %}
           blendvps %xmm0, %xmm6, %xmm4
           {% else %}
           movaps %xmm0, %xmm15
           andps %xmm6, %xmm15
           andnps %xmm4, %xmm0
           orps %xmm15, %xmm0
           movaps %xmm0, %xmm4
           {% end %}
           movaps %xmm7, %xmm0
           cmpps $$3, %xmm7, %xmm0
           movaps %xmm7, %xmm5
           addps %xmm7, %xmm5
           {% if use_sse41 %}
           blendvps %xmm0, %xmm5, %xmm4
           {% else %}
           movaps %xmm0, %xmm15
           andps %xmm5, %xmm15
           andnps %xmm4, %xmm0
           orps %xmm15, %xmm0
           movaps %xmm0, %xmm4
           {% end %}
           movups %xmm4, ($1, $0, 4)
           addq $$4, $0
           cmpq $3, $0
           jl 1b"
              : "=&r"(idx)
              : "r"(dst), "r"(src), "r"(vec_limit), "r"(lut)
              : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15", "cc", "memory" : "volatile")
      vec_limit.to_i32
    end
  end

  define_gelu_f32_sse sse41, true
  define_gelu_f32_sse sse2, false

  # ========================== GELU Float64 ===================================

  {% begin %}

  @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl,+fma")]
  private def self.gelu_f64_avx512(dst : Pointer(Float64), src : Pointer(Float64), len : Int32) : Int32
    vec_limit = (len & ~7).to_i64
    return 0 if vec_limit == 0
    lut = SIMD::MathDetail::LUT_EXP_F64.to_unsafe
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
    vec_limit.to_i32
  end

  {% end %}

  # :nodoc:
  macro define_gelu_f64_avx2(suffix, target_feat, use_fma)
    @[TargetFeature({{target_feat}})]
    private def self.gelu_f64_{{suffix.id}}(dst : Pointer(Float64), src : Pointer(Float64), len : Int32) : Int32
      vec_limit = (len & ~3).to_i64
      return 0 if vec_limit == 0
      lut = SIMD::MathDetail::LUT_EXP_F64.to_unsafe
      idx = 0_i64
      asm("xorq $0, $0
           vbroadcastsd 0($4), %ymm8
           vbroadcastsd 8($4), %ymm9
           vbroadcastsd 16($4), %ymm10
           vbroadcastsd 144($4), %ymm11
           vbroadcastsd 184($4), %ymm12
           vbroadcastsd 24($4), %ymm13
           vbroadcastsd 136($4), %ymm14
           vbroadcastsd 280($4), %ymm15
           1:
           vmovupd ($2, $0, 8), %ymm0
           vpand %ymm12, %ymm0, %ymm7
           vmulpd %ymm7, %ymm7, %ymm1
           vmulpd %ymm7, %ymm1, %ymm1
           vbroadcastsd 288($4), %ymm2
           {% if use_fma %}
             vfmadd231pd %ymm2, %ymm1, %ymm7
           {% else %}
             vmulpd %ymm2, %ymm1, %ymm1
             vaddpd %ymm1, %ymm7, %ymm7
           {% end %}
           vmulpd %ymm15, %ymm7, %ymm7
           vmaxpd %ymm11, %ymm7, %ymm1
           {% if use_fma %}
             vmovapd %ymm1, %ymm2
             vfmadd213pd %ymm13, %ymm8, %ymm2
           {% else %}
             vmulpd %ymm8, %ymm1, %ymm2
             vaddpd %ymm13, %ymm2, %ymm2
           {% end %}
           vbroadcastsd 32($4), %ymm5
           vpsubq %ymm5, %ymm2, %ymm3
           vsubpd %ymm13, %ymm2, %ymm2
           {% if use_fma %}
             vfnmadd231pd %ymm9, %ymm2, %ymm1
             vfnmadd231pd %ymm10, %ymm2, %ymm1
             vbroadcastsd 40($4), %ymm4
             {% for off in [48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128] %}
               vbroadcastsd {{off}}($4), %ymm5
               vfmadd213pd %ymm5, %ymm1, %ymm4
             {% end %}
             vmulpd %ymm1, %ymm1, %ymm6
             vfmadd213pd %ymm1, %ymm6, %ymm4
           {% else %}
             vmulpd %ymm9, %ymm2, %ymm5
             vsubpd %ymm5, %ymm1, %ymm1
             vmulpd %ymm10, %ymm2, %ymm5
             vsubpd %ymm5, %ymm1, %ymm1
             vbroadcastsd 40($4), %ymm4
             {% for off in [48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128] %}
               vbroadcastsd {{off}}($4), %ymm5
               vmulpd %ymm1, %ymm4, %ymm4
               vaddpd %ymm5, %ymm4, %ymm4
             {% end %}
             vmulpd %ymm1, %ymm1, %ymm6
             vmulpd %ymm6, %ymm4, %ymm4
             vaddpd %ymm1, %ymm4, %ymm4
           {% end %}
           vaddpd %ymm14, %ymm4, %ymm4
           vpsrlq $$1, %ymm3, %ymm5
           vpsubq %ymm5, %ymm3, %ymm6
           vpsllq $$52, %ymm5, %ymm5
           vpsllq $$52, %ymm6, %ymm6
           vmulpd %ymm5, %ymm4, %ymm4
           vmulpd %ymm6, %ymm4, %ymm4
           vbroadcastsd 168($4), %ymm5
           vpxor %ymm6, %ymm6, %ymm6
           vcmppd $$2, %ymm5, %ymm7, %ymm2
           vblendvpd %ymm2, %ymm6, %ymm4, %ymm4
           vaddpd %ymm14, %ymm4, %ymm5
           vmulpd %ymm0, %ymm4, %ymm4
           vcmppd $$2, %ymm0, %ymm6, %ymm2
           vblendvpd %ymm2, %ymm0, %ymm4, %ymm4
           vdivpd %ymm5, %ymm4, %ymm4
           vbroadcastsd 296($4), %ymm5
           vcmppd $$2, %ymm0, %ymm5, %ymm2
           vblendvpd %ymm2, %ymm0, %ymm4, %ymm4
           vbroadcastsd 304($4), %ymm5
           vcmppd $$2, %ymm5, %ymm0, %ymm2
           vblendvpd %ymm2, %ymm6, %ymm4, %ymm4
           vcmppd $$3, %ymm0, %ymm0, %ymm2
           vaddpd %ymm0, %ymm0, %ymm5
           vblendvpd %ymm2, %ymm5, %ymm4, %ymm4
           vmovupd %ymm4, ($1, $0, 8)
           addq $$4, $0
           cmpq $3, $0
           jl 1b
           vzeroupper"
              : "=&r"(idx)
              : "r"(dst), "r"(src), "r"(vec_limit), "r"(lut)
              : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
      vec_limit.to_i32
    end
  end

  define_gelu_f64_avx2 avx2_fma, "+avx2,+fma", true
  define_gelu_f64_avx2 avx2, "+avx2", false

  {% begin %}

  private def self.gelu_f64_sse2(dst : Pointer(Float64), src : Pointer(Float64), len : Int32) : Int32
    vec_limit = (len & ~1).to_i64
    return 0 if vec_limit == 0
    lut = SIMD::MathDetail::LUT_EXP_F64.to_unsafe
    idx = 0_i64
    asm("xorq $0, $0
         movsd 0($4), %xmm8
         unpcklpd %xmm8, %xmm8
         movsd 8($4), %xmm9
         unpcklpd %xmm9, %xmm9
         movsd 16($4), %xmm10
         unpcklpd %xmm10, %xmm10
         movsd 144($4), %xmm11
         unpcklpd %xmm11, %xmm11
         movsd 184($4), %xmm12
         unpcklpd %xmm12, %xmm12
         movsd 24($4), %xmm13
         unpcklpd %xmm13, %xmm13
         movsd 136($4), %xmm14
         unpcklpd %xmm14, %xmm14
         1:
         movupd ($2, $0, 8), %xmm7
         movapd %xmm7, %xmm2
         andpd %xmm12, %xmm2
         movapd %xmm2, %xmm1
         mulpd %xmm2, %xmm1
         mulpd %xmm2, %xmm1
         movsd 288($4), %xmm3
         unpcklpd %xmm3, %xmm3
         mulpd %xmm3, %xmm1
         addpd %xmm1, %xmm2
         movsd 280($4), %xmm3
         unpcklpd %xmm3, %xmm3
         mulpd %xmm3, %xmm2
         movapd %xmm2, %xmm1
         maxpd %xmm11, %xmm1
         movapd %xmm1, %xmm3
         mulpd %xmm8, %xmm3
         addpd %xmm13, %xmm3
         movsd 32($4), %xmm5
         unpcklpd %xmm5, %xmm5
         movdqa %xmm3, %xmm0
         psubq %xmm5, %xmm0
         subpd %xmm13, %xmm3
         movapd %xmm3, %xmm5
         mulpd %xmm9, %xmm5
         subpd %xmm5, %xmm1
         mulpd %xmm10, %xmm3
         subpd %xmm3, %xmm1
         movdqa %xmm0, %xmm3
         movsd 40($4), %xmm4
         unpcklpd %xmm4, %xmm4
         {% for off in [48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128] %}
           movsd {{off}}($4), %xmm5
           unpcklpd %xmm5, %xmm5
           mulpd %xmm1, %xmm4
           addpd %xmm5, %xmm4
         {% end %}
         movapd %xmm1, %xmm6
         mulpd %xmm1, %xmm6
         mulpd %xmm6, %xmm4
         addpd %xmm1, %xmm4
         addpd %xmm14, %xmm4
         movdqa %xmm3, %xmm5
         psrlq $$1, %xmm5
         movdqa %xmm3, %xmm6
         psubq %xmm5, %xmm6
         psllq $$52, %xmm5
         psllq $$52, %xmm6
         mulpd %xmm5, %xmm4
         mulpd %xmm6, %xmm4
         movapd %xmm2, %xmm0
         movsd 168($4), %xmm5
         unpcklpd %xmm5, %xmm5
         cmppd $$2, %xmm5, %xmm0
         pxor %xmm6, %xmm6
         movapd %xmm0, %xmm15
         andpd %xmm6, %xmm15
         andnpd %xmm4, %xmm0
         orpd %xmm15, %xmm0
         movapd %xmm0, %xmm4
         movapd %xmm4, %xmm5
         addpd %xmm14, %xmm5
         mulpd %xmm7, %xmm4
         pxor %xmm0, %xmm0
         cmppd $$2, %xmm7, %xmm0
         movapd %xmm0, %xmm15
         andpd %xmm7, %xmm15
         andnpd %xmm4, %xmm0
         orpd %xmm15, %xmm0
         divpd %xmm5, %xmm0
         movapd %xmm0, %xmm4
         movsd 296($4), %xmm0
         unpcklpd %xmm0, %xmm0
         cmppd $$2, %xmm7, %xmm0
         movapd %xmm0, %xmm15
         andpd %xmm7, %xmm15
         andnpd %xmm4, %xmm0
         orpd %xmm15, %xmm0
         movapd %xmm0, %xmm4
         movapd %xmm7, %xmm0
         movsd 304($4), %xmm5
         unpcklpd %xmm5, %xmm5
         cmppd $$2, %xmm5, %xmm0
         movapd %xmm0, %xmm15
         andpd %xmm6, %xmm15
         andnpd %xmm4, %xmm0
         orpd %xmm15, %xmm0
         movapd %xmm0, %xmm4
         movapd %xmm7, %xmm0
         cmppd $$3, %xmm7, %xmm0
         movapd %xmm7, %xmm5
         addpd %xmm7, %xmm5
         movapd %xmm0, %xmm15
         andpd %xmm5, %xmm15
         andnpd %xmm4, %xmm0
         orpd %xmm15, %xmm0
         movupd %xmm0, ($1, $0, 8)
         addq $$2, $0
         cmpq $3, $0
         jl 1b"
            : "=&r"(idx)
            : "r"(dst), "r"(src), "r"(vec_limit), "r"(lut)
            : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15", "cc", "memory" : "volatile")
    vec_limit.to_i32
  end

  {% end %}

  # ===================== Softmax Float32 Pass Kernels ========================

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
    nan_mask != 0_u32 ? Float32::NAN : out_val
  end

  @[TargetFeature("+avx2")]
  private def self.softmax_max_f32_avx2(src : Pointer(Float32), len : Int32) : Float32
    vec_limit = (len & ~7).to_i64
    return -Float32::INFINITY if vec_limit == 0
    out_val = -Float32::INFINITY
    out_ptr = pointerof(out_val)
    idx = 0_i64
    nan_mask = 0_i32
    asm("vmovups ($2), %ymm0
         vcmpps $$3, %ymm0, %ymm0, %ymm2
         movq $$8, $0
         1:
         cmpq $3, $0
         jge 2f
         vmovups ($2, $0, 4), %ymm1
         vcmpps $$3, %ymm1, %ymm1, %ymm3
         vorps %ymm3, %ymm2, %ymm2
         vmaxps %ymm1, %ymm0, %ymm0
         addq $$8, $0
         jmp 1b
         2:
         vextractf128 $$1, %ymm0, %xmm1
         vmaxps %xmm1, %xmm0, %xmm0
         vmovhlps %xmm0, %xmm0, %xmm1
         vmaxps %xmm1, %xmm0, %xmm0
         vshufps $$1, %xmm0, %xmm0, %xmm1
         vmaxss %xmm1, %xmm0, %xmm0
         vmovss %xmm0, ($4)
         vmovmskps %ymm2, $1
         vzeroupper"
            : "=&r"(idx), "=&r"(nan_mask)
            : "r"(src), "r"(vec_limit), "r"(out_ptr)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    nan_mask != 0 ? Float32::NAN : out_val
  end

  private def self.softmax_max_f32_sse2(src : Pointer(Float32), len : Int32) : Float32
    vec_limit = (len & ~3).to_i64
    return -Float32::INFINITY if vec_limit == 0
    out_val = -Float32::INFINITY
    out_ptr = pointerof(out_val)
    idx = 0_i64
    nan_mask = 0_i32
    asm("movups ($2), %xmm0
         movaps %xmm0, %xmm2
         cmpps $$3, %xmm0, %xmm2
         movq $$4, $0
         1:
         cmpq $3, $0
         jge 2f
         movups ($2, $0, 4), %xmm1
         movaps %xmm1, %xmm3
         cmpps $$3, %xmm1, %xmm3
         orps %xmm3, %xmm2
         maxps %xmm1, %xmm0
         addq $$4, $0
         jmp 1b
         2:
         movaps %xmm0, %xmm1
         movhlps %xmm0, %xmm1
         maxps %xmm1, %xmm0
         movaps %xmm0, %xmm1
         shufps $$1, %xmm0, %xmm1
         maxss %xmm1, %xmm0
         movss %xmm0, ($4)
         movmskps %xmm2, $1"
            : "=&r"(idx), "=&r"(nan_mask)
            : "r"(src), "r"(vec_limit), "r"(out_ptr)
            : "xmm0", "xmm1", "xmm2", "xmm3", "cc", "memory" : "volatile")
    nan_mask != 0 ? Float32::NAN : out_val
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
    vec_limit.to_i32
  end

  @[TargetFeature("+avx2")]
  private def self.softmax_sub_f32_avx2(dst : Pointer(Float32), src : Pointer(Float32), len : Int32, val : Float32) : Int32
    vec_limit = (len & ~7).to_i64
    return 0 if vec_limit == 0
    v = val
    v_ptr = pointerof(v)
    idx = 0_i64
    asm("xorq $0, $0
         vbroadcastss ($4), %ymm1
         1:
         vmovups ($2, $0, 4), %ymm0
         vsubps %ymm1, %ymm0, %ymm0
         vmovups %ymm0, ($1, $0, 4)
         addq $$8, $0
         cmpq $3, $0
         jl 1b
         vzeroupper"
            : "=&r"(idx)
            : "r"(dst), "r"(src), "r"(vec_limit), "r"(v_ptr)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    vec_limit.to_i32
  end

  private def self.softmax_sub_f32_sse2(dst : Pointer(Float32), src : Pointer(Float32), len : Int32, val : Float32) : Int32
    vec_limit = (len & ~3).to_i64
    return 0 if vec_limit == 0
    v = val
    v_ptr = pointerof(v)
    idx = 0_i64
    asm("xorq $0, $0
         movss ($4), %xmm1
         pshufd $$0, %xmm1, %xmm1
         1:
         movups ($2, $0, 4), %xmm0
         subps %xmm1, %xmm0
         movups %xmm0, ($1, $0, 4)
         addq $$4, $0
         cmpq $3, $0
         jl 1b"
            : "=&r"(idx)
            : "r"(dst), "r"(src), "r"(vec_limit), "r"(v_ptr)
            : "xmm0", "xmm1", "cc", "memory" : "volatile")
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
    out_val
  end

  @[TargetFeature("+avx2")]
  private def self.softmax_sum_f32_avx2(src : Pointer(Float32), len : Int32) : Float64
    vec_limit = (len & ~7).to_i64
    return 0.0_f64 if vec_limit == 0
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    idx = 0_i64
    asm("xorq $0, $0
         vxorpd %ymm3, %ymm3, %ymm3
         vxorpd %ymm4, %ymm4, %ymm4
         1:
         vmovups ($1, $0, 4), %ymm0
         vcvtps2pd %xmm0, %ymm1
         vextractf128 $$1, %ymm0, %xmm2
         vcvtps2pd %xmm2, %ymm2
         vaddpd %ymm1, %ymm3, %ymm3
         vaddpd %ymm2, %ymm4, %ymm4
         addq $$8, $0
         cmpq $2, $0
         jl 1b
         vaddpd %ymm4, %ymm3, %ymm0
         vextractf128 $$1, %ymm0, %xmm1
         vaddpd %xmm1, %xmm0, %xmm0
         vunpckhpd %xmm0, %xmm0, %xmm1
         vaddsd %xmm1, %xmm0, %xmm0
         vmovsd %xmm0, ($3)
         vzeroupper"
            : "=&r"(idx)
            : "r"(src), "r"(vec_limit), "r"(out_ptr)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    out_val
  end

  private def self.softmax_sum_f32_sse2(src : Pointer(Float32), len : Int32) : Float64
    vec_limit = (len & ~3).to_i64
    return 0.0_f64 if vec_limit == 0
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    idx = 0_i64
    asm("xorq $0, $0
         xorpd %xmm3, %xmm3
         xorpd %xmm4, %xmm4
         1:
         movups ($1, $0, 4), %xmm0
         cvtps2pd %xmm0, %xmm1
         movhlps %xmm0, %xmm2
         cvtps2pd %xmm2, %xmm2
         addpd %xmm1, %xmm3
         addpd %xmm2, %xmm4
         addq $$4, $0
         cmpq $2, $0
         jl 1b
         addpd %xmm4, %xmm3
         movapd %xmm3, %xmm1
         unpckhpd %xmm1, %xmm1
         addsd %xmm1, %xmm3
         movsd %xmm3, ($3)"
            : "=&r"(idx)
            : "r"(src), "r"(vec_limit), "r"(out_ptr)
            : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "cc", "memory" : "volatile")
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
    vec_limit.to_i32
  end

  @[TargetFeature("+avx2")]
  private def self.softmax_scale_f32_avx2(dst : Pointer(Float32), len : Int32, scale : Float32) : Int32
    vec_limit = (len & ~7).to_i64
    return 0 if vec_limit == 0
    sc = scale
    sc_ptr = pointerof(sc)
    idx = 0_i64
    asm("xorq $0, $0
         vbroadcastss ($3), %ymm1
         1:
         vmovups ($1, $0, 4), %ymm0
         vmulps %ymm1, %ymm0, %ymm0
         vmovups %ymm0, ($1, $0, 4)
         addq $$8, $0
         cmpq $2, $0
         jl 1b
         vzeroupper"
            : "=&r"(idx)
            : "r"(dst), "r"(vec_limit), "r"(sc_ptr)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    vec_limit.to_i32
  end

  private def self.softmax_scale_f32_sse2(dst : Pointer(Float32), len : Int32, scale : Float32) : Int32
    vec_limit = (len & ~3).to_i64
    return 0 if vec_limit == 0
    sc = scale
    sc_ptr = pointerof(sc)
    idx = 0_i64
    asm("xorq $0, $0
         movss ($3), %xmm1
         pshufd $$0, %xmm1, %xmm1
         1:
         movups ($1, $0, 4), %xmm0
         mulps %xmm1, %xmm0
         movups %xmm0, ($1, $0, 4)
         addq $$4, $0
         cmpq $2, $0
         jl 1b"
            : "=&r"(idx)
            : "r"(dst), "r"(vec_limit), "r"(sc_ptr)
            : "xmm0", "xmm1", "cc", "memory" : "volatile")
    vec_limit.to_i32
  end

  # ===================== Softmax Float64 Pass Kernels ========================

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
    nan_mask != 0_u32 ? Float64::NAN : out_val
  end

  @[TargetFeature("+avx2")]
  private def self.softmax_max_f64_avx2(src : Pointer(Float64), len : Int32) : Float64
    vec_limit = (len & ~3).to_i64
    return -Float64::INFINITY if vec_limit == 0
    out_val = -Float64::INFINITY
    out_ptr = pointerof(out_val)
    idx = 0_i64
    nan_mask = 0_i32
    asm("vmovupd ($2), %ymm0
         vcmppd $$3, %ymm0, %ymm0, %ymm2
         movq $$4, $0
         1:
         cmpq $3, $0
         jge 2f
         vmovupd ($2, $0, 8), %ymm1
         vcmppd $$3, %ymm1, %ymm1, %ymm3
         vorpd %ymm3, %ymm2, %ymm2
         vmaxpd %ymm1, %ymm0, %ymm0
         addq $$4, $0
         jmp 1b
         2:
         vextractf128 $$1, %ymm0, %xmm1
         vmaxpd %xmm1, %xmm0, %xmm0
         vunpckhpd %xmm0, %xmm0, %xmm1
         vmaxsd %xmm1, %xmm0, %xmm0
         vmovsd %xmm0, ($4)
         vmovmskpd %ymm2, $1
         vzeroupper"
            : "=&r"(idx), "=&r"(nan_mask)
            : "r"(src), "r"(vec_limit), "r"(out_ptr)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    nan_mask != 0 ? Float64::NAN : out_val
  end

  private def self.softmax_max_f64_sse2(src : Pointer(Float64), len : Int32) : Float64
    vec_limit = (len & ~1).to_i64
    return -Float64::INFINITY if vec_limit == 0
    out_val = -Float64::INFINITY
    out_ptr = pointerof(out_val)
    idx = 0_i64
    nan_mask = 0_i32
    asm("movupd ($2), %xmm0
         movapd %xmm0, %xmm2
         cmppd $$3, %xmm0, %xmm2
         movq $$2, $0
         1:
         cmpq $3, $0
         jge 2f
         movupd ($2, $0, 8), %xmm1
         movapd %xmm1, %xmm3
         cmppd $$3, %xmm1, %xmm3
         orpd %xmm3, %xmm2
         maxpd %xmm1, %xmm0
         addq $$2, $0
         jmp 1b
         2:
         movapd %xmm0, %xmm1
         unpckhpd %xmm1, %xmm1
         maxsd %xmm1, %xmm0
         movsd %xmm0, ($4)
         movmskpd %xmm2, $1"
            : "=&r"(idx), "=&r"(nan_mask)
            : "r"(src), "r"(vec_limit), "r"(out_ptr)
            : "xmm0", "xmm1", "xmm2", "xmm3", "cc", "memory" : "volatile")
    nan_mask != 0 ? Float64::NAN : out_val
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
    vec_limit.to_i32
  end

  @[TargetFeature("+avx2")]
  private def self.softmax_sub_f64_avx2(dst : Pointer(Float64), src : Pointer(Float64), len : Int32, val : Float64) : Int32
    vec_limit = (len & ~3).to_i64
    return 0 if vec_limit == 0
    v = val
    v_ptr = pointerof(v)
    idx = 0_i64
    asm("xorq $0, $0
         vbroadcastsd ($4), %ymm1
         1:
         vmovupd ($2, $0, 8), %ymm0
         vsubpd %ymm1, %ymm0, %ymm0
         vmovupd %ymm0, ($1, $0, 8)
         addq $$4, $0
         cmpq $3, $0
         jl 1b
         vzeroupper"
            : "=&r"(idx)
            : "r"(dst), "r"(src), "r"(vec_limit), "r"(v_ptr)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    vec_limit.to_i32
  end

  private def self.softmax_sub_f64_sse2(dst : Pointer(Float64), src : Pointer(Float64), len : Int32, val : Float64) : Int32
    vec_limit = (len & ~1).to_i64
    return 0 if vec_limit == 0
    v = val
    v_ptr = pointerof(v)
    idx = 0_i64
    asm("xorq $0, $0
         movsd ($4), %xmm1
         unpcklpd %xmm1, %xmm1
         1:
         movupd ($2, $0, 8), %xmm0
         subpd %xmm1, %xmm0
         movupd %xmm0, ($1, $0, 8)
         addq $$2, $0
         cmpq $3, $0
         jl 1b"
            : "=&r"(idx)
            : "r"(dst), "r"(src), "r"(vec_limit), "r"(v_ptr)
            : "xmm0", "xmm1", "cc", "memory" : "volatile")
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
    out_val
  end

  @[TargetFeature("+avx2")]
  private def self.softmax_sum_f64_avx2(src : Pointer(Float64), len : Int32) : Float64
    vec_limit = (len & ~3).to_i64
    return 0.0_f64 if vec_limit == 0
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    idx = 0_i64
    asm("xorq $0, $0
         vxorpd %ymm0, %ymm0, %ymm0
         1:
         vaddpd ($1, $0, 8), %ymm0, %ymm0
         addq $$4, $0
         cmpq $2, $0
         jl 1b
         vextractf128 $$1, %ymm0, %xmm1
         vaddpd %xmm1, %xmm0, %xmm0
         vunpckhpd %xmm0, %xmm0, %xmm1
         vaddsd %xmm1, %xmm0, %xmm0
         vmovsd %xmm0, ($3)
         vzeroupper"
            : "=&r"(idx)
            : "r"(src), "r"(vec_limit), "r"(out_ptr)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    out_val
  end

  private def self.softmax_sum_f64_sse2(src : Pointer(Float64), len : Int32) : Float64
    vec_limit = (len & ~1).to_i64
    return 0.0_f64 if vec_limit == 0
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    idx = 0_i64
    asm("xorq $0, $0
         xorpd %xmm0, %xmm0
         1:
         movupd ($1, $0, 8), %xmm1
         addpd %xmm1, %xmm0
         addq $$2, $0
         cmpq $2, $0
         jl 1b
         movapd %xmm0, %xmm1
         unpckhpd %xmm1, %xmm1
         addsd %xmm1, %xmm0
         movsd %xmm0, ($3)"
            : "=&r"(idx)
            : "r"(src), "r"(vec_limit), "r"(out_ptr)
            : "xmm0", "xmm1", "cc", "memory" : "volatile")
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
    vec_limit.to_i32
  end

  @[TargetFeature("+avx2")]
  private def self.softmax_scale_f64_avx2(dst : Pointer(Float64), len : Int32, scale : Float64) : Int32
    vec_limit = (len & ~3).to_i64
    return 0 if vec_limit == 0
    sc = scale
    sc_ptr = pointerof(sc)
    idx = 0_i64
    asm("xorq $0, $0
         vbroadcastsd ($3), %ymm1
         1:
         vmovupd ($1, $0, 8), %ymm0
         vmulpd %ymm1, %ymm0, %ymm0
         vmovupd %ymm0, ($1, $0, 8)
         addq $$4, $0
         cmpq $2, $0
         jl 1b
         vzeroupper"
            : "=&r"(idx)
            : "r"(dst), "r"(vec_limit), "r"(sc_ptr)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    vec_limit.to_i32
  end

  private def self.softmax_scale_f64_sse2(dst : Pointer(Float64), len : Int32, scale : Float64) : Int32
    vec_limit = (len & ~1).to_i64
    return 0 if vec_limit == 0
    sc = scale
    sc_ptr = pointerof(sc)
    idx = 0_i64
    asm("xorq $0, $0
         movsd ($3), %xmm1
         unpcklpd %xmm1, %xmm1
         1:
         movupd ($1, $0, 8), %xmm0
         mulpd %xmm1, %xmm0
         movupd %xmm0, ($1, $0, 8)
         addq $$2, $0
         cmpq $2, $0
         jl 1b"
            : "=&r"(idx)
            : "r"(dst), "r"(vec_limit), "r"(sc_ptr)
            : "xmm0", "xmm1", "cc", "memory" : "volatile")
    vec_limit.to_i32
  end
end
