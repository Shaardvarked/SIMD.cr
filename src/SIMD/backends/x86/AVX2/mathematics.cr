# x86-64 mathematics kernels in AVX2/.
# Split from src/SIMD/backends/x86/mathematics.cr by tools/x86-backend-layout.cr.
# See "Backend Directory Layout" in docs/ARCHITECTURE.md.
module SIMD::Mathematics
  # :nodoc:
  macro define_avx2_kernels(suffix, target_feat, use_fma)
    @[TargetFeature({{target_feat}})]
    private def self.exp_f32_{{suffix.id}}(dst : Pointer(Float32), src : Pointer(Float32), len : Int32) : Int32
      vec_limit = (len & ~7).to_i64
      return 0 if vec_limit == 0
      lut = SIMD::Mathematics::Detail::LUT_EXP.to_unsafe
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
      SIMD::X86.finish_win64_avx
      vec_limit.to_i32
    end


    @[TargetFeature({{target_feat}})]
    private def self.log_f32_{{suffix.id}}(dst : Pointer(Float32), src : Pointer(Float32), len : Int32) : Int32
      vec_limit = (len & ~7).to_i64
      return 0 if vec_limit == 0
      lut = SIMD::Mathematics::Detail::LUT_LOG.to_unsafe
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
      SIMD::X86.finish_win64_avx
      vec_limit.to_i32
    end

    {% for trig_cfg in [{:sin, 0}, {:cos, 1}, {:sincos, 2}] %}
      {% tname = trig_cfg[0] %}
      {% mode = trig_cfg[1] %}
      @[TargetFeature({{target_feat}})]
      private def self.{{tname.id}}_f32_{{suffix.id}}_chunk({% if mode == 2 %}sin_dst : Pointer(Float32), cos_dst : Pointer(Float32){% else %}dst : Pointer(Float32){% end %}, src : Pointer(Float32), start_idx : Int32, vec_limit : Int32) : Int32
        lut = SIMD::Mathematics::Detail::LUT_TRIG.to_unsafe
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
        SIMD::X86.finish_win64_avx
        idx.to_i32
      end
    {% end %}

    @[TargetFeature({{target_feat}})]
    private def self.sigmoid_f32_{{suffix.id}}(dst : Pointer(Float32), src : Pointer(Float32), len : Int32) : Int32
      vec_limit = (len & ~7).to_i64
      return 0 if vec_limit == 0
      lut = SIMD::Mathematics::Detail::LUT_EXP.to_unsafe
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
      SIMD::X86.finish_win64_avx
      vec_limit.to_i32
    end

    @[TargetFeature({{target_feat}})]
    private def self.tanh_f32_{{suffix.id}}(dst : Pointer(Float32), src : Pointer(Float32), len : Int32) : Int32
      vec_limit = (len & ~7).to_i64
      return 0 if vec_limit == 0
      lut = SIMD::Mathematics::Detail::LUT_EXP.to_unsafe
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
      SIMD::X86.finish_win64_avx
      vec_limit.to_i32
    end

  end

  # ==================== AVX2+FMA and AVX2 (8xF32) ============================
  define_avx2_kernels avx2_fma, "+avx2,+fma", true
  define_avx2_kernels avx2, "+avx2", false

  # ==================== AVX2+FMA and AVX2 (4xF64) ============================

  # :nodoc:
  macro define_avx2_f64_kernels(suffix, target_feat, use_fma)
    @[TargetFeature({{target_feat}})]
    private def self.exp_f64_{{suffix.id}}(dst : Pointer(Float64), src : Pointer(Float64), len : Int32) : Int32
      vec_limit = (len & ~3).to_i64
      return 0 if vec_limit == 0
      lut = SIMD::Mathematics::Detail::LUT_EXP_F64.to_unsafe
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
      SIMD::X86.finish_win64_avx
      vec_limit.to_i32
    end

    @[TargetFeature({{target_feat}})]
    private def self.log_f64_{{suffix.id}}(dst : Pointer(Float64), src : Pointer(Float64), len : Int32) : Int32
      vec_limit = (len & ~3).to_i64
      return 0 if vec_limit == 0
      lut = SIMD::Mathematics::Detail::LUT_LOG_F64.to_unsafe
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
      SIMD::X86.finish_win64_avx
      vec_limit.to_i32
    end

    @[TargetFeature({{target_feat}})]
    private def self.sigmoid_f64_{{suffix.id}}(dst : Pointer(Float64), src : Pointer(Float64), len : Int32) : Int32
      vec_limit = (len & ~3).to_i64
      return 0 if vec_limit == 0
      lut = SIMD::Mathematics::Detail::LUT_EXP_F64.to_unsafe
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
      SIMD::X86.finish_win64_avx
      vec_limit.to_i32
    end

    @[TargetFeature({{target_feat}})]
    private def self.tanh_f64_{{suffix.id}}(dst : Pointer(Float64), src : Pointer(Float64), len : Int32) : Int32
      vec_limit = (len & ~3).to_i64
      return 0 if vec_limit == 0
      lut = SIMD::Mathematics::Detail::LUT_EXP_F64.to_unsafe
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
      SIMD::X86.finish_win64_avx
      vec_limit.to_i32
    end
  end

  define_avx2_f64_kernels avx2_fma, "+avx2,+fma", true
  define_avx2_f64_kernels avx2, "+avx2", false

  # :nodoc:
  macro define_trig_f64_avx2_kernels(suffix, target_feat, use_fma)
    {% for trig_cfg in [{:sin, 0}, {:cos, 1}, {:sincos, 2}] %}
      {% tname = trig_cfg[0] %}
      {% mode = trig_cfg[1] %}
      @[TargetFeature({{target_feat}})]
      private def self.{{tname.id}}_f64_{{suffix.id}}_chunk({% if mode == 2 %}sin_dst : Pointer(Float64), cos_dst : Pointer(Float64){% else %}dst : Pointer(Float64){% end %}, src : Pointer(Float64), start_idx : Int32, vec_limit : Int32) : Int32
        lut = SIMD::Mathematics::Detail::LUT_TRIG_F64.to_unsafe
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
        SIMD::X86.finish_win64_avx
        idx.to_i32
      end
    {% end %}
  end

  define_trig_f64_avx2_kernels avx2_fma, "+avx2,+fma", true
  define_trig_f64_avx2_kernels avx2, "+avx2", false

  # ==================== GELU: AVX2+FMA and AVX2 (8xF32, 4xF64) ================

  # :nodoc:
  macro define_gelu_f32_avx2(suffix, target_feat, use_fma)
    @[TargetFeature({{target_feat}})]
    private def self.gelu_f32_{{suffix.id}}(dst : Pointer(Float32), src : Pointer(Float32), len : Int32) : Int32
      vec_limit = (len & ~7).to_i64
      return 0 if vec_limit == 0
      lut = SIMD::Mathematics::Detail::LUT_EXP.to_unsafe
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
      SIMD::X86.finish_win64_avx
      vec_limit.to_i32
    end
  end

  define_gelu_f32_avx2 avx2_fma, "+avx2,+fma", true
  define_gelu_f32_avx2 avx2, "+avx2", false

  # :nodoc:
  macro define_gelu_f64_avx2(suffix, target_feat, use_fma)
    @[TargetFeature({{target_feat}})]
    private def self.gelu_f64_{{suffix.id}}(dst : Pointer(Float64), src : Pointer(Float64), len : Int32) : Int32
      vec_limit = (len & ~3).to_i64
      return 0 if vec_limit == 0
      lut = SIMD::Mathematics::Detail::LUT_EXP_F64.to_unsafe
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
      SIMD::X86.finish_win64_avx
      vec_limit.to_i32
    end
  end

  define_gelu_f64_avx2 avx2_fma, "+avx2,+fma", true
  define_gelu_f64_avx2 avx2, "+avx2", false

  # ==================== Softmax passes: AVX2 (8xF32 and 4xF64) ================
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
    SIMD::X86.finish_win64_avx
    nan_mask != 0 ? Float32::NAN : out_val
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
    SIMD::X86.finish_win64_avx
    vec_limit.to_i32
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
    SIMD::X86.finish_win64_avx
    out_val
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
    SIMD::X86.finish_win64_avx
    vec_limit.to_i32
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
    SIMD::X86.finish_win64_avx
    nan_mask != 0 ? Float64::NAN : out_val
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
    SIMD::X86.finish_win64_avx
    vec_limit.to_i32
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
    SIMD::X86.finish_win64_avx
    out_val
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
    SIMD::X86.finish_win64_avx
    vec_limit.to_i32
  end
end
