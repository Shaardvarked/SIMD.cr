# x86-64 mathematics kernels in SSE2/ (tiers 1–2, SSE2 and SSE41).
# Split from src/SIMD/backends/x86/mathematics.cr by tools/x86-backend-layout.cr.
# See "Backend Directory Layout" in docs/ARCHITECTURE.md.
module SIMD::Mathematics
  # :nodoc:
  macro define_sse_kernels(suffix, use_sse41)
    {% if use_sse41 %}@[TargetFeature("+sse4.1")]{% end %}
    private def self.exp_f32_{{suffix.id}}(dst : Pointer(Float32), src : Pointer(Float32), len : Int32) : Int32
      vec_limit = (len & ~3).to_i64
      return 0 if vec_limit == 0
      lut = SIMD::Mathematics::Detail::LUT_EXP.to_unsafe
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
      lut = SIMD::Mathematics::Detail::LUT_LOG.to_unsafe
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
        lut = SIMD::Mathematics::Detail::LUT_TRIG.to_unsafe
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
      lut = SIMD::Mathematics::Detail::LUT_EXP.to_unsafe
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
      lut = SIMD::Mathematics::Detail::LUT_EXP.to_unsafe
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

  # ==================== SSE4.1 and SSE2 (4xF32) ==============================
  define_sse_kernels sse41, true
  define_sse_kernels sse2, false

  # ============================ SSE2 (2xF64) =================================

  {% begin %}

  private def self.exp_f64_sse2(dst : Pointer(Float64), src : Pointer(Float64), len : Int32) : Int32
    vec_limit = (len & ~1).to_i64
    return 0 if vec_limit == 0
    lut = SIMD::Mathematics::Detail::LUT_EXP_F64.to_unsafe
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
    lut = SIMD::Mathematics::Detail::LUT_LOG_F64.to_unsafe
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
    lut = SIMD::Mathematics::Detail::LUT_EXP_F64.to_unsafe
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
    lut = SIMD::Mathematics::Detail::LUT_EXP_F64.to_unsafe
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

  # :nodoc:
  macro define_trig_f64_sse2(fn_name, mode)
    private def self.{{fn_name.id}}({% if mode == 2 %}sin_dst : Pointer(Float64), cos_dst : Pointer(Float64){% else %}dst : Pointer(Float64){% end %}, src : Pointer(Float64), start_idx : Int32, vec_limit : Int32) : Int32
      lut = SIMD::Mathematics::Detail::LUT_TRIG_F64.to_unsafe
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

  # ==================== GELU: SSE4.1 and SSE2 (4xF32), SSE2 (2xF64) ===========

  # :nodoc:
  macro define_gelu_f32_sse(suffix, use_sse41)
    {% if use_sse41 %}@[TargetFeature("+sse4.1")]{% end %}
    private def self.gelu_f32_{{suffix.id}}(dst : Pointer(Float32), src : Pointer(Float32), len : Int32) : Int32
      vec_limit = (len & ~3).to_i64
      return 0 if vec_limit == 0
      lut = SIMD::Mathematics::Detail::LUT_EXP.to_unsafe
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

  {% begin %}

  private def self.gelu_f64_sse2(dst : Pointer(Float64), src : Pointer(Float64), len : Int32) : Int32
    vec_limit = (len & ~1).to_i64
    return 0 if vec_limit == 0
    lut = SIMD::Mathematics::Detail::LUT_EXP_F64.to_unsafe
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

  # ==================== Softmax passes: SSE2 (4xF32 and 2xF64) ================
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
