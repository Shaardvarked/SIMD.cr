# Track 4 Wave 3: AArch64 NEON Vectorized Float32 Transcendental Kernels (`SIMD::Math`).
#
# Strictly uses AAPCS64 caller-saved v0-v7 / v16-v31 registers.

module SIMD::Math
  # :nodoc:
  macro define_trig_neon(fn_name, mode)
    private def self.{{fn_name.id}}({% if mode == 2 %}sin_dst : Pointer(Float32), cos_dst : Pointer(Float32){% else %}dst : Pointer(Float32){% end %}, src : Pointer(Float32), start_idx : Int32, vec_limit : Int32) : Int32
      lut = SIMD::MathDetail::LUT_TRIG.to_unsafe
      start_bytes = start_idx.to_i64 * 4_i64
      off = 0_i64
      limit_bytes = vec_limit.to_i64 * 4_i64
      mask_tmp = 0_u64
      asm("mov $0, $6
           ldr s16, [$5, #0]
           dup v16.4s, v16.s[0]
           ldr s17, [$5, #4]
           dup v17.4s, v17.s[0]
           ldr s18, [$5, #8]
           dup v18.4s, v18.s[0]
           ldr s19, [$5, #12]
           dup v19.4s, v19.s[0]
           ldr s20, [$5, #16]
           dup v20.4s, v20.s[0]
           ldr s21, [$5, #20]
           dup v21.4s, v21.s[0]
           ldr s22, [$5, #24]
           dup v22.4s, v22.s[0]
           ldr s23, [$5, #28]
           dup v23.4s, v23.s[0]
           1:
           cmp $0, $4
           b.ge 2f
           ldr q0, [$3, $0]
           and v1.16b, v0.16b, v16.16b
           fcmge v2.4s, v18.4s, v1.4s
           uminv s2, v2.4s
           fmov $1, d2
           cbz $1, 2f
           fmul v2.4s, v1.4s, v19.4s
           fcvtns v3.4s, v2.4s
           scvtf v2.4s, v3.4s
           fmls v1.4s, v2.4s, v20.4s
           fmls v1.4s, v2.4s, v21.4s
           fmls v1.4s, v2.4s, v22.4s
           fmls v1.4s, v2.4s, v23.4s
           fmul v2.4s, v1.4s, v1.4s
           ldr s4, [$5, #44]
           dup v4.4s, v4.s[0]
           {% for c_off in [40, 36, 32] %}
             ldr s5, [$5, {{ ("#" + c_off.stringify).id }}]
             dup v5.4s, v5.s[0]
             fmla v5.4s, v4.4s, v2.4s
             mov v4.16b, v5.16b
           {% end %}
           fmul v5.4s, v2.4s, v1.4s
           mov v6.16b, v1.16b
           fmla v6.4s, v4.4s, v5.4s
           mov v4.16b, v6.16b
           ldr s5, [$5, #60]
           dup v5.4s, v5.s[0]
           {% for c_off in [56, 52, 48, 64, 68] %}
             ldr s6, [$5, {{ ("#" + c_off.stringify).id }}]
             dup v6.4s, v6.s[0]
             fmla v6.4s, v5.4s, v2.4s
             mov v5.16b, v6.16b
           {% end %}
           ldr s6, [$5, #72]
           dup v6.4s, v6.s[0]
           ldr s24, [$5, #76]
           dup v24.4s, v24.s[0]
           cmtst v25.4s, v3.4s, v6.4s
           {% if mode == 0 || mode == 2 %}
             mov v7.16b, v25.16b
             bsl v7.16b, v5.16b, v4.16b
             and v1.16b, v3.16b, v24.16b
             shl v1.4s, v1.4s, #30
             and v2.16b, v0.16b, v17.16b
             eor v1.16b, v1.16b, v2.16b
             eor v7.16b, v7.16b, v1.16b
             str q7, [$2, $0]
           {% end %}
           {% if mode == 1 || mode == 2 %}
             mov v7.16b, v25.16b
             bsl v7.16b, v4.16b, v5.16b
             add v1.4s, v3.4s, v6.4s
             and v1.16b, v1.16b, v24.16b
             shl v1.4s, v1.4s, #30
             eor v7.16b, v7.16b, v1.16b
             {% if mode == 2 %}
               str q7, [$7, $0]
             {% else %}
               str q7, [$2, $0]
             {% end %}
           {% end %}
           add $0, $0, #16
           b 1b
           2:"
              : "=&r"(off), "=&r"(mask_tmp)
              : "r"({% if mode == 2 %}sin_dst{% else %}dst{% end %}), "r"(src), "r"(limit_bytes), "r"(lut), "r"(start_bytes){% if mode == 2 %}, "r"(cos_dst){% end %}
              : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "cc", "memory" : "volatile")
      (off // 4_i64).to_i32
    end
  end

  {% begin %}
  # ===================== AArch64 Baseline NEON (4xF32) =======================
  # Strictly caller-saved v0-v7 / v16-v31 (zero v8-v15 clobbers, AAPCS64 safe).

  private def self.exp_f32_neon(dst : Pointer(Float32), src : Pointer(Float32), len : Int32) : Int32
    vec_limit = (len & ~3).to_i64 * 4_i64
    return 0 if vec_limit == 0
    lut = SIMD::MathDetail::LUT_EXP.to_unsafe
    off = 0_i64
    asm("mov $0, #0
         ldr s16, [$4, #0]
         dup v16.4s, v16.s[0]
         ldr s17, [$4, #4]
         dup v17.4s, v17.s[0]
         ldr s18, [$4, #8]
         dup v18.4s, v18.s[0]
         ldr s19, [$4, #40]
         dup v19.4s, v19.s[0]
         ldr s20, [$4, #44]
         dup v20.4s, v20.s[0]
         ldr s21, [$4, #60]
         dup v21.4s, v21.s[0]
         ldr s22, [$4, #36]
         dup v22.4s, v22.s[0]
         1:
         ldr q0, [$2, $0]
         fmaxnm v1.4s, v0.4s, v19.4s
         fminnm v1.4s, v1.4s, v20.4s
         fmul v2.4s, v1.4s, v16.4s
         fcvtns v3.4s, v2.4s
         scvtf v2.4s, v3.4s
         fmls v1.4s, v2.4s, v17.4s
         fmls v1.4s, v2.4s, v18.4s
         ldr s4, [$4, #12]
         dup v4.4s, v4.s[0]
         ldr s5, [$4, #16]
         dup v5.4s, v5.s[0]
         fmla v5.4s, v4.4s, v1.4s
         ldr s4, [$4, #20]
         dup v4.4s, v4.s[0]
         fmla v4.4s, v5.4s, v1.4s
         ldr s5, [$4, #24]
         dup v5.4s, v5.s[0]
         fmla v5.4s, v4.4s, v1.4s
         ldr s4, [$4, #28]
         dup v4.4s, v4.s[0]
         fmla v4.4s, v5.4s, v1.4s
         ldr s5, [$4, #32]
         dup v5.4s, v5.s[0]
         fmla v5.4s, v4.4s, v1.4s
         fmul v6.4s, v1.4s, v1.4s
         mov v4.16b, v1.16b
         fmla v4.4s, v5.4s, v6.4s
         fadd v4.4s, v4.4s, v22.4s
         sshr v5.4s, v3.4s, #1
         sub v6.4s, v3.4s, v5.4s
         add v5.4s, v5.4s, v21.4s
         add v6.4s, v6.4s, v21.4s
         shl v5.4s, v5.4s, #23
         shl v6.4s, v6.4s, #23
         fmul v4.4s, v4.4s, v5.4s
         fmul v4.4s, v4.4s, v6.4s
         ldr s5, [$4, #48]
         dup v5.4s, v5.s[0]
         ldr s6, [$4, #56]
         dup v6.4s, v6.s[0]
         fcmge v7.4s, v0.4s, v5.4s
         bsl v7.16b, v6.16b, v4.16b
         mov v4.16b, v7.16b
         ldr s5, [$4, #52]
         dup v5.4s, v5.s[0]
         movi v6.4s, #0
         fcmge v7.4s, v5.4s, v0.4s
         bsl v7.16b, v6.16b, v4.16b
         mov v4.16b, v7.16b
         fcmeq v7.4s, v0.4s, v0.4s
         fadd v5.4s, v0.4s, v0.4s
         bsl v7.16b, v4.16b, v5.16b
         str q7, [$1, $0]
         add $0, $0, #16
         cmp $0, $3
         b.lo 1b"
            : "=&r"(off)
            : "r"(dst), "r"(src), "r"(vec_limit), "r"(lut)
            : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "cc", "memory" : "volatile")
    (len & ~3)
  end

  private def self.log_f32_neon(dst : Pointer(Float32), src : Pointer(Float32), len : Int32) : Int32
    vec_limit = (len & ~3).to_i64 * 4_i64
    return 0 if vec_limit == 0
    lut = SIMD::MathDetail::LUT_LOG.to_unsafe
    off = 0_i64
    asm("mov $0, #0
         ldr s16, [$4, #0]
         dup v16.4s, v16.s[0]
         ldr s17, [$4, #4]
         dup v17.4s, v17.s[0]
         ldr s18, [$4, #8]
         dup v18.4s, v18.s[0]
         ldr s19, [$4, #12]
         dup v19.4s, v19.s[0]
         ldr s20, [$4, #16]
         dup v20.4s, v20.s[0]
         ldr s21, [$4, #20]
         dup v21.4s, v21.s[0]
         ldr s22, [$4, #24]
         dup v22.4s, v22.s[0]
         1:
         ldr q0, [$2, $0]
         fcmgt v7.4s, v16.4s, v0.4s
         fmul v1.4s, v0.4s, v17.4s
         mov v2.16b, v7.16b
         bsl v2.16b, v1.16b, v0.16b
         and v3.16b, v7.16b, v18.16b
         sub v2.4s, v2.4s, v19.4s
         sshr v4.4s, v2.4s, #23
         add v4.4s, v4.4s, v3.4s
         scvtf v4.4s, v4.4s
         and v2.16b, v2.16b, v20.16b
         add v2.4s, v2.4s, v19.4s
         fsub v1.4s, v2.4s, v21.4s
         ldr s5, [$4, #28]
         dup v5.4s, v5.s[0]
         {% for c_off in [32, 36, 40, 44, 48, 52, 56, 60] %}
           ldr s6, [$4, {{ ("#" + c_off.stringify).id }}]
           dup v6.4s, v6.s[0]
           fmla v6.4s, v5.4s, v1.4s
           mov v5.16b, v6.16b
         {% end %}
         fmul v2.4s, v1.4s, v1.4s
         fmul v3.4s, v2.4s, v1.4s
         fmul v5.4s, v5.4s, v3.4s
         ldr s6, [$4, #68]
         dup v6.4s, v6.s[0]
         fmla v5.4s, v4.4s, v6.4s
         fmla v5.4s, v2.4s, v22.4s
         fadd v5.4s, v5.4s, v1.4s
         ldr s6, [$4, #64]
         dup v6.4s, v6.s[0]
         fmla v5.4s, v4.4s, v6.4s
         ldr s6, [$4, #76]
         dup v6.4s, v6.s[0]
         fcmeq v7.4s, v0.4s, v6.4s
         bsl v7.16b, v6.16b, v5.16b
         mov v5.16b, v7.16b
         movi v6.4s, #0
         ldr s3, [$4, #72]
         dup v3.4s, v3.s[0]
         fcmeq v7.4s, v0.4s, v6.4s
         bsl v7.16b, v3.16b, v5.16b
         mov v5.16b, v7.16b
         ldr s3, [$4, #80]
         dup v3.4s, v3.s[0]
         fcmge v7.4s, v0.4s, v6.4s
         bsl v7.16b, v5.16b, v3.16b
         str q7, [$1, $0]
         add $0, $0, #16
         cmp $0, $3
         b.lo 1b"
            : "=&r"(off)
            : "r"(dst), "r"(src), "r"(vec_limit), "r"(lut)
            : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "cc", "memory" : "volatile")
    (len & ~3)
  end


  define_trig_neon sin_f32_neon_chunk, 0
  define_trig_neon cos_f32_neon_chunk, 1
  define_trig_neon sincos_f32_neon_chunk, 2

  private def self.sigmoid_f32_neon(dst : Pointer(Float32), src : Pointer(Float32), len : Int32) : Int32
    vec_limit = (len & ~3).to_i64 * 4_i64
    return 0 if vec_limit == 0
    lut = SIMD::MathDetail::LUT_EXP.to_unsafe
    off = 0_i64
    asm("mov $0, #0
         ldr s16, [$4, #0]
         dup v16.4s, v16.s[0]
         ldr s17, [$4, #4]
         dup v17.4s, v17.s[0]
         ldr s18, [$4, #8]
         dup v18.4s, v18.s[0]
         ldr s19, [$4, #40]
         dup v19.4s, v19.s[0]
         ldr s21, [$4, #60]
         dup v21.4s, v21.s[0]
         ldr s22, [$4, #36]
         dup v22.4s, v22.s[0]
         ldr s23, [$4, #68]
         dup v23.4s, v23.s[0]
         1:
         ldr q0, [$2, $0]
         orr v24.16b, v0.16b, v23.16b
         fmaxnm v1.4s, v24.4s, v19.4s
         fmul v2.4s, v1.4s, v16.4s
         fcvtns v3.4s, v2.4s
         scvtf v2.4s, v3.4s
         fmls v1.4s, v2.4s, v17.4s
         fmls v1.4s, v2.4s, v18.4s
         ldr s4, [$4, #12]
         dup v4.4s, v4.s[0]
         {% for c_off in [16, 20, 24, 28, 32] %}
           ldr s5, [$4, {{ ("#" + c_off.stringify).id }}]
           dup v5.4s, v5.s[0]
           fmla v5.4s, v4.4s, v1.4s
           mov v4.16b, v5.16b
         {% end %}
         fmul v6.4s, v1.4s, v1.4s
         mov v5.16b, v1.16b
         fmla v5.4s, v4.4s, v6.4s
         fadd v4.4s, v5.4s, v22.4s
         sshr v5.4s, v3.4s, #1
         sub v6.4s, v3.4s, v5.4s
         add v5.4s, v5.4s, v21.4s
         add v6.4s, v6.4s, v21.4s
         shl v5.4s, v5.4s, #23
         shl v6.4s, v6.4s, #23
         fmul v4.4s, v4.4s, v5.4s
         fmul v4.4s, v4.4s, v6.4s
         ldr s5, [$4, #52]
         dup v5.4s, v5.s[0]
         movi v6.4s, #0
         fcmge v7.4s, v5.4s, v24.4s
         bsl v7.16b, v6.16b, v4.16b
         mov v4.16b, v7.16b
         fcmeq v7.4s, v0.4s, v0.4s
         bsl v7.16b, v4.16b, v0.16b
         mov v4.16b, v7.16b
         fadd v5.4s, v4.4s, v22.4s
         fcmge v7.4s, v0.4s, v6.4s
         bsl v7.16b, v22.16b, v4.16b
         fdiv v4.4s, v7.4s, v5.4s
         str q4, [$1, $0]
         add $0, $0, #16
         cmp $0, $3
         b.lo 1b"
            : "=&r"(off)
            : "r"(dst), "r"(src), "r"(vec_limit), "r"(lut)
            : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v16", "v17", "v18", "v19", "v21", "v22", "v23", "v24", "cc", "memory" : "volatile")
    (len & ~3)
  end

  private def self.tanh_f32_neon(dst : Pointer(Float32), src : Pointer(Float32), len : Int32) : Int32
    vec_limit = (len & ~3).to_i64 * 4_i64
    return 0 if vec_limit == 0
    lut = SIMD::MathDetail::LUT_EXP.to_unsafe
    off = 0_i64
    asm("mov $0, #0
         ldr s16, [$4, #0]
         dup v16.4s, v16.s[0]
         ldr s17, [$4, #4]
         dup v17.4s, v17.s[0]
         ldr s18, [$4, #8]
         dup v18.4s, v18.s[0]
         ldr s19, [$4, #40]
         dup v19.4s, v19.s[0]
         ldr s20, [$4, #64]
         dup v20.4s, v20.s[0]
         ldr s21, [$4, #60]
         dup v21.4s, v21.s[0]
         ldr s22, [$4, #36]
         dup v22.4s, v22.s[0]
         ldr s23, [$4, #68]
         dup v23.4s, v23.s[0]
         1:
         ldr q0, [$2, $0]
         and v24.16b, v0.16b, v20.16b
         ldr s1, [$4, #76]
         dup v1.4s, v1.s[0]
         fmul v1.4s, v24.4s, v1.4s
         fmaxnm v1.4s, v1.4s, v19.4s
         fmul v2.4s, v1.4s, v16.4s
         fcvtns v3.4s, v2.4s
         scvtf v2.4s, v3.4s
         fmls v1.4s, v2.4s, v17.4s
         fmls v1.4s, v2.4s, v18.4s
         ldr s4, [$4, #12]
         dup v4.4s, v4.s[0]
         {% for c_off in [16, 20, 24, 28, 32] %}
           ldr s5, [$4, {{ ("#" + c_off.stringify).id }}]
           dup v5.4s, v5.s[0]
           fmla v5.4s, v4.4s, v1.4s
           mov v4.16b, v5.16b
         {% end %}
         fmul v6.4s, v1.4s, v1.4s
         mov v5.16b, v1.16b
         fmla v5.4s, v4.4s, v6.4s
         fadd v4.4s, v5.4s, v22.4s
         sshr v5.4s, v3.4s, #1
         sub v6.4s, v3.4s, v5.4s
         add v5.4s, v5.4s, v21.4s
         add v6.4s, v6.4s, v21.4s
         shl v5.4s, v5.4s, #23
         shl v6.4s, v6.4s, #23
         fmul v4.4s, v4.4s, v5.4s
         fmul v4.4s, v4.4s, v6.4s
         fsub v5.4s, v22.4s, v4.4s
         fadd v6.4s, v22.4s, v4.4s
         fdiv v4.4s, v5.4s, v6.4s
         fmul v1.4s, v24.4s, v24.4s
         ldr s2, [$4, #108]
         dup v2.4s, v2.s[0]
         {% for c_off in [104, 100, 96, 92, 88, 84] %}
           ldr s3, [$4, {{ ("#" + c_off.stringify).id }}]
           dup v3.4s, v3.s[0]
           fmla v3.4s, v2.4s, v1.4s
           mov v2.16b, v3.16b
         {% end %}
         fmul v3.4s, v1.4s, v24.4s
         mov v5.16b, v24.16b
         fmla v5.4s, v2.4s, v3.4s
         ldr s6, [$4, #32]
         dup v6.4s, v6.s[0]
         fcmgt v7.4s, v6.4s, v24.4s
         bsl v7.16b, v5.16b, v4.16b
         mov v4.16b, v7.16b
         ldr s6, [$4, #80]
         dup v6.4s, v6.s[0]
         fcmge v7.4s, v24.4s, v6.4s
         bsl v7.16b, v22.16b, v4.16b
         and v5.16b, v0.16b, v23.16b
         orr v7.16b, v7.16b, v5.16b
         fcmeq v6.4s, v0.4s, v0.4s
         fadd v5.4s, v0.4s, v0.4s
         bsl v6.16b, v7.16b, v5.16b
         str q6, [$1, $0]
         add $0, $0, #16
         cmp $0, $3
         b.lo 1b"
            : "=&r"(off)
            : "r"(dst), "r"(src), "r"(vec_limit), "r"(lut)
            : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "cc", "memory" : "volatile")
    (len & ~3)
  end

  # ===================== AArch64 Baseline NEON (2xF64) =======================
  # Strictly caller-saved v0-v7 / v16-v31 (zero v8-v15 clobbers, AAPCS64 safe).

  private def self.exp_f64_neon(dst : Pointer(Float64), src : Pointer(Float64), len : Int32) : Int32
    vec_limit = (len & ~1).to_i64 * 8_i64
    return 0 if vec_limit == 0
    lut = SIMD::MathDetail::LUT_EXP_F64.to_unsafe
    off = 0_i64
    asm("mov $0, #0
         ldr d16, [$4, #0]
         dup v16.2d, v16.d[0]
         ldr d17, [$4, #8]
         dup v17.2d, v17.d[0]
         ldr d18, [$4, #16]
         dup v18.2d, v18.d[0]
         ldr d19, [$4, #144]
         dup v19.2d, v19.d[0]
         ldr d20, [$4, #152]
         dup v20.2d, v20.d[0]
         ldr d21, [$4, #24]
         dup v21.2d, v21.d[0]
         ldr d22, [$4, #136]
         dup v22.2d, v22.d[0]
         ldr d23, [$4, #32]
         dup v23.2d, v23.d[0]
         1:
         ldr q0, [$2, $0]
         fmaxnm v1.2d, v0.2d, v19.2d
         fminnm v1.2d, v1.2d, v20.2d
         mov v2.16b, v21.16b
         fmla v2.2d, v1.2d, v16.2d
         sub v3.2d, v2.2d, v23.2d
         fsub v2.2d, v2.2d, v21.2d
         fmls v1.2d, v2.2d, v17.2d
         fmls v1.2d, v2.2d, v18.2d
         ldr d4, [$4, #40]
         dup v4.2d, v4.d[0]
         {% for c_off in [48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128] %}
           ldr d5, [$4, {{ ("#" + c_off.stringify).id }}]
           dup v5.2d, v5.d[0]
           fmla v5.2d, v4.2d, v1.2d
           mov v4.16b, v5.16b
         {% end %}
         fmul v6.2d, v1.2d, v1.2d
         mov v5.16b, v1.16b
         fmla v5.2d, v4.2d, v6.2d
         fadd v4.2d, v5.2d, v22.2d
         ushr v5.2d, v3.2d, #1
         sub v6.2d, v3.2d, v5.2d
         shl v5.2d, v5.2d, #52
         shl v6.2d, v6.2d, #52
         fmul v4.2d, v4.2d, v5.2d
         fmul v4.2d, v4.2d, v6.2d
         ldr d5, [$4, #160]
         dup v5.2d, v5.d[0]
         ldr d6, [$4, #176]
         dup v6.2d, v6.d[0]
         fcmge v7.2d, v0.2d, v5.2d
         bsl v7.16b, v6.16b, v4.16b
         mov v4.16b, v7.16b
         ldr d5, [$4, #168]
         dup v5.2d, v5.d[0]
         movi v6.2d, #0
         fcmge v7.2d, v5.2d, v0.2d
         bsl v7.16b, v6.16b, v4.16b
         mov v4.16b, v7.16b
         fcmeq v7.2d, v0.2d, v0.2d
         fadd v5.2d, v0.2d, v0.2d
         bsl v7.16b, v4.16b, v5.16b
         str q7, [$1, $0]
         add $0, $0, #16
         cmp $0, $3
         b.lo 1b"
            : "=&r"(off)
            : "r"(dst), "r"(src), "r"(vec_limit), "r"(lut)
            : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "cc", "memory" : "volatile")
    (len & ~1)
  end

  private def self.log_f64_neon(dst : Pointer(Float64), src : Pointer(Float64), len : Int32) : Int32
    vec_limit = (len & ~1).to_i64 * 8_i64
    return 0 if vec_limit == 0
    lut = SIMD::MathDetail::LUT_LOG_F64.to_unsafe
    off = 0_i64
    asm("mov $0, #0
         ldr d16, [$4, #0]
         dup v16.2d, v16.d[0]
         ldr d17, [$4, #8]
         dup v17.2d, v17.d[0]
         ldr d18, [$4, #24]
         dup v18.2d, v18.d[0]
         ldr d19, [$4, #32]
         dup v19.2d, v19.d[0]
         ldr d20, [$4, #40]
         dup v20.2d, v20.d[0]
         ldr d21, [$4, #64]
         dup v21.2d, v21.d[0]
         ldr d22, [$4, #80]
         dup v22.2d, v22.d[0]
         1:
         ldr q0, [$2, $0]
         fcmgt v7.2d, v16.2d, v0.2d
         fmul v1.2d, v0.2d, v17.2d
         mov v2.16b, v7.16b
         bsl v2.16b, v1.16b, v0.16b
         ldr d5, [$4, #16]
         dup v5.2d, v5.d[0]
         and v3.16b, v7.16b, v5.16b
         add v2.2d, v2.2d, v18.2d
         ushr v4.2d, v2.2d, #52
         ldr d5, [$4, #48]
         dup v5.2d, v5.d[0]
         orr v4.16b, v4.16b, v5.16b
         ldr d5, [$4, #56]
         dup v5.2d, v5.d[0]
         fsub v4.2d, v4.2d, v5.2d
         fsub v4.2d, v4.2d, v3.2d
         and v2.16b, v2.16b, v20.16b
         add v2.2d, v2.2d, v19.2d
         fsub v1.2d, v2.2d, v21.2d
         ldr d2, [$4, #72]
         dup v2.2d, v2.d[0]
         fadd v2.2d, v2.2d, v1.2d
         fdiv v2.2d, v1.2d, v2.2d
         fmul v3.2d, v2.2d, v2.2d
         ldr d5, [$4, #88]
         dup v5.2d, v5.d[0]
         {% for c_off in [96, 104, 112, 120, 128, 136, 144, 152] %}
           ldr d6, [$4, {{ ("#" + c_off.stringify).id }}]
           dup v6.2d, v6.d[0]
           fmla v6.2d, v5.2d, v3.2d
           mov v5.16b, v6.16b
         {% end %}
         fmul v5.2d, v5.2d, v3.2d
         fmul v6.2d, v1.2d, v1.2d
         fmul v6.2d, v6.2d, v22.2d
         fadd v5.2d, v5.2d, v6.2d
         fmul v5.2d, v5.2d, v2.2d
         ldr d3, [$4, #168]
         dup v3.2d, v3.d[0]
         fmla v5.2d, v4.2d, v3.2d
         fsub v5.2d, v6.2d, v5.2d
         fsub v5.2d, v1.2d, v5.2d
         ldr d3, [$4, #160]
         dup v3.2d, v3.d[0]
         fmla v5.2d, v4.2d, v3.2d
         ldr d6, [$4, #184]
         dup v6.2d, v6.d[0]
         fcmeq v7.2d, v0.2d, v6.2d
         bsl v7.16b, v6.16b, v5.16b
         mov v5.16b, v7.16b
         movi v6.2d, #0
         ldr d3, [$4, #176]
         dup v3.2d, v3.d[0]
         fcmeq v7.2d, v0.2d, v6.2d
         bsl v7.16b, v3.16b, v5.16b
         mov v5.16b, v7.16b
         ldr d3, [$4, #192]
         dup v3.2d, v3.d[0]
         fcmge v7.2d, v0.2d, v6.2d
         bsl v7.16b, v5.16b, v3.16b
         str q7, [$1, $0]
         add $0, $0, #16
         cmp $0, $3
         b.lo 1b"
            : "=&r"(off)
            : "r"(dst), "r"(src), "r"(vec_limit), "r"(lut)
            : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "cc", "memory" : "volatile")
    (len & ~1)
  end

  private def self.sigmoid_f64_neon(dst : Pointer(Float64), src : Pointer(Float64), len : Int32) : Int32
    vec_limit = (len & ~1).to_i64 * 8_i64
    return 0 if vec_limit == 0
    lut = SIMD::MathDetail::LUT_EXP_F64.to_unsafe
    off = 0_i64
    asm("mov $0, #0
         ldr d16, [$4, #0]
         dup v16.2d, v16.d[0]
         ldr d17, [$4, #8]
         dup v17.2d, v17.d[0]
         ldr d18, [$4, #16]
         dup v18.2d, v18.d[0]
         ldr d19, [$4, #144]
         dup v19.2d, v19.d[0]
         ldr d20, [$4, #32]
         dup v20.2d, v20.d[0]
         ldr d21, [$4, #24]
         dup v21.2d, v21.d[0]
         ldr d22, [$4, #136]
         dup v22.2d, v22.d[0]
         ldr d23, [$4, #192]
         dup v23.2d, v23.d[0]
         1:
         ldr q0, [$2, $0]
         orr v24.16b, v0.16b, v23.16b
         fmaxnm v1.2d, v24.2d, v19.2d
         mov v2.16b, v21.16b
         fmla v2.2d, v1.2d, v16.2d
         sub v3.2d, v2.2d, v20.2d
         fsub v2.2d, v2.2d, v21.2d
         fmls v1.2d, v2.2d, v17.2d
         fmls v1.2d, v2.2d, v18.2d
         ldr d4, [$4, #40]
         dup v4.2d, v4.d[0]
         {% for c_off in [48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128] %}
           ldr d5, [$4, {{ ("#" + c_off.stringify).id }}]
           dup v5.2d, v5.d[0]
           fmla v5.2d, v4.2d, v1.2d
           mov v4.16b, v5.16b
         {% end %}
         fmul v6.2d, v1.2d, v1.2d
         mov v5.16b, v1.16b
         fmla v5.2d, v4.2d, v6.2d
         fadd v4.2d, v5.2d, v22.2d
         ushr v5.2d, v3.2d, #1
         sub v6.2d, v3.2d, v5.2d
         shl v5.2d, v5.2d, #52
         shl v6.2d, v6.2d, #52
         fmul v4.2d, v4.2d, v5.2d
         fmul v4.2d, v4.2d, v6.2d
         ldr d5, [$4, #168]
         dup v5.2d, v5.d[0]
         movi v6.2d, #0
         fcmge v7.2d, v5.2d, v24.2d
         bsl v7.16b, v6.16b, v4.16b
         mov v4.16b, v7.16b
         fcmeq v7.2d, v0.2d, v0.2d
         fadd v5.2d, v0.2d, v0.2d
         bsl v7.16b, v4.16b, v5.16b
         mov v4.16b, v7.16b
         fadd v5.2d, v4.2d, v22.2d
         fcmge v7.2d, v0.2d, v6.2d
         bsl v7.16b, v22.16b, v4.16b
         fdiv v4.2d, v7.2d, v5.2d
         str q4, [$1, $0]
         add $0, $0, #16
         cmp $0, $3
         b.lo 1b"
            : "=&r"(off)
            : "r"(dst), "r"(src), "r"(vec_limit), "r"(lut)
            : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "cc", "memory" : "volatile")
    (len & ~1)
  end

  private def self.tanh_f64_neon(dst : Pointer(Float64), src : Pointer(Float64), len : Int32) : Int32
    vec_limit = (len & ~1).to_i64 * 8_i64
    return 0 if vec_limit == 0
    lut = SIMD::MathDetail::LUT_EXP_F64.to_unsafe
    off = 0_i64
    asm("mov $0, #0
         ldr d16, [$4, #0]
         dup v16.2d, v16.d[0]
         ldr d17, [$4, #8]
         dup v17.2d, v17.d[0]
         ldr d18, [$4, #16]
         dup v18.2d, v18.d[0]
         ldr d19, [$4, #144]
         dup v19.2d, v19.d[0]
         ldr d20, [$4, #184]
         dup v20.2d, v20.d[0]
         ldr d21, [$4, #24]
         dup v21.2d, v21.d[0]
         ldr d22, [$4, #136]
         dup v22.2d, v22.d[0]
         ldr d23, [$4, #192]
         dup v23.2d, v23.d[0]
         ldr d25, [$4, #32]
         dup v25.2d, v25.d[0]
         1:
         ldr q0, [$2, $0]
         and v24.16b, v0.16b, v20.16b
         ldr d1, [$4, #200]
         dup v1.2d, v1.d[0]
         fmul v1.2d, v24.2d, v1.2d
         fmaxnm v1.2d, v1.2d, v19.2d
         mov v2.16b, v21.16b
         fmla v2.2d, v1.2d, v16.2d
         sub v3.2d, v2.2d, v25.2d
         fsub v2.2d, v2.2d, v21.2d
         fmls v1.2d, v2.2d, v17.2d
         fmls v1.2d, v2.2d, v18.2d
         ldr d4, [$4, #40]
         dup v4.2d, v4.d[0]
         {% for c_off in [48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128] %}
           ldr d5, [$4, {{ ("#" + c_off.stringify).id }}]
           dup v5.2d, v5.d[0]
           fmla v5.2d, v4.2d, v1.2d
           mov v4.16b, v5.16b
         {% end %}
         fmul v6.2d, v1.2d, v1.2d
         mov v5.16b, v1.16b
         fmla v5.2d, v4.2d, v6.2d
         fadd v4.2d, v5.2d, v22.2d
         ushr v5.2d, v3.2d, #1
         sub v6.2d, v3.2d, v5.2d
         shl v5.2d, v5.2d, #52
         shl v6.2d, v6.2d, #52
         fmul v4.2d, v4.2d, v5.2d
         fmul v4.2d, v4.2d, v6.2d
         fsub v5.2d, v22.2d, v4.2d
         fadd v6.2d, v22.2d, v4.2d
         fdiv v4.2d, v5.2d, v6.2d
         fmul v1.2d, v24.2d, v24.2d
         ldr d2, [$4, #216]
         dup v2.2d, v2.d[0]
         {% for c_off in [224, 232, 240] %}
           ldr d5, [$4, {{ ("#" + c_off.stringify).id }}]
           dup v5.2d, v5.d[0]
           fmla v5.2d, v2.2d, v1.2d
           mov v2.16b, v5.16b
         {% end %}
         mov v3.16b, v22.16b
         {% for c_off in [248, 256, 264, 272] %}
           ldr d5, [$4, {{ ("#" + c_off.stringify).id }}]
           dup v5.2d, v5.d[0]
           fmla v5.2d, v3.2d, v1.2d
           mov v3.16b, v5.16b
         {% end %}
         fdiv v2.2d, v2.2d, v3.2d
         fmul v3.2d, v1.2d, v24.2d
         mov v5.16b, v24.16b
         fmla v5.2d, v2.2d, v3.2d
         ldr d6, [$4, #128]
         dup v6.2d, v6.d[0]
         fcmgt v7.2d, v6.2d, v24.2d
         bsl v7.16b, v5.16b, v4.16b
         mov v4.16b, v7.16b
         ldr d6, [$4, #208]
         dup v6.2d, v6.d[0]
         fcmge v7.2d, v24.2d, v6.2d
         bsl v7.16b, v22.16b, v4.16b
         and v5.16b, v0.16b, v23.16b
         orr v7.16b, v7.16b, v5.16b
         fcmeq v6.2d, v0.2d, v0.2d
         fadd v5.2d, v0.2d, v0.2d
         bsl v6.16b, v7.16b, v5.16b
         str q6, [$1, $0]
         add $0, $0, #16
         cmp $0, $3
         b.lo 1b"
            : "=&r"(off)
            : "r"(dst), "r"(src), "r"(vec_limit), "r"(lut)
            : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "cc", "memory" : "volatile")
    (len & ~1)
  end
  {% end %}

  # :nodoc:
  macro define_trig_f64_neon(fn_name, mode)
    private def self.{{fn_name.id}}({% if mode == 2 %}sin_dst : Pointer(Float64), cos_dst : Pointer(Float64){% else %}dst : Pointer(Float64){% end %}, src : Pointer(Float64), start_idx : Int32, vec_limit : Int32) : Int32
      lut = SIMD::MathDetail::LUT_TRIG_F64.to_unsafe
      start_bytes = start_idx.to_i64 * 8_i64
      off = 0_i64
      limit_bytes = vec_limit.to_i64 * 8_i64
      mask_tmp = 0_u64
      asm("mov $0, $6
           ldr d16, [$5, #0]
           dup v16.2d, v16.d[0]
           ldr d17, [$5, #8]
           dup v17.2d, v17.d[0]
           ldr d18, [$5, #16]
           dup v18.2d, v18.d[0]
           ldr d19, [$5, #24]
           dup v19.2d, v19.d[0]
           ldr d20, [$5, #32]
           dup v20.2d, v20.d[0]
           ldr d21, [$5, #40]
           dup v21.2d, v21.d[0]
           ldr d22, [$5, #48]
           dup v22.2d, v22.d[0]
           ldr d23, [$5, #56]
           dup v23.2d, v23.d[0]
           1:
           cmp $0, $4
           b.ge 2f
           ldr q0, [$3, $0]
           and v1.16b, v0.16b, v16.16b
           fcmge v2.2d, v18.2d, v1.2d
           uminv s2, v2.4s
           fmov $1, d2
           cbz $1, 2f
           mov v2.16b, v20.16b
           fmla v2.2d, v1.2d, v19.2d
           mov v3.16b, v2.16b
           fsub v2.2d, v2.2d, v20.2d
           fmls v1.2d, v2.2d, v21.2d
           fmls v1.2d, v2.2d, v22.2d
           fmls v1.2d, v2.2d, v23.2d
           fmul v2.2d, v1.2d, v1.2d
           ldr d4, [$5, #120]
           dup v4.2d, v4.d[0]
           {% for c_off in [112, 104, 96, 88, 80, 72, 64] %}
             ldr d5, [$5, {{ ("#" + c_off.stringify).id }}]
             dup v5.2d, v5.d[0]
             fmla v5.2d, v4.2d, v2.2d
             mov v4.16b, v5.16b
           {% end %}
           fmul v5.2d, v2.2d, v1.2d
           mov v6.16b, v1.16b
           fmla v6.2d, v4.2d, v5.2d
           mov v4.16b, v6.16b
           ldr d5, [$5, #184]
           dup v5.2d, v5.d[0]
           {% for c_off in [176, 168, 160, 152, 144, 136, 128, 192, 200] %}
             ldr d6, [$5, {{ ("#" + c_off.stringify).id }}]
             dup v6.2d, v6.d[0]
             fmla v6.2d, v5.2d, v2.2d
             mov v5.16b, v6.16b
           {% end %}
           ldr d6, [$5, #208]
           dup v6.2d, v6.d[0]
           ldr d24, [$5, #216]
           dup v24.2d, v24.d[0]
           cmtst v25.2d, v3.2d, v6.2d
           {% if mode == 0 || mode == 2 %}
             mov v7.16b, v25.16b
             bsl v7.16b, v5.16b, v4.16b
             and v1.16b, v3.16b, v24.16b
             shl v1.2d, v1.2d, #62
             and v2.16b, v0.16b, v17.16b
             eor v1.16b, v1.16b, v2.16b
             eor v7.16b, v7.16b, v1.16b
             str q7, [$2, $0]
           {% end %}
           {% if mode == 1 || mode == 2 %}
             mov v7.16b, v25.16b
             bsl v7.16b, v4.16b, v5.16b
             add v1.2d, v3.2d, v6.2d
             and v1.16b, v1.16b, v24.16b
             shl v1.2d, v1.2d, #62
             eor v7.16b, v7.16b, v1.16b
             {% if mode == 2 %}
               str q7, [$7, $0]
             {% else %}
               str q7, [$2, $0]
             {% end %}
           {% end %}
           add $0, $0, #16
           b 1b
           2:"
              : "=&r"(off), "=&r"(mask_tmp)
              : "r"({% if mode == 2 %}sin_dst{% else %}dst{% end %}), "r"(src), "r"(limit_bytes), "r"(lut), "r"(start_bytes){% if mode == 2 %}, "r"(cos_dst){% end %}
              : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "cc", "memory" : "volatile")
      (off // 8_i64).to_i32
    end
  end

  define_trig_f64_neon sin_f64_neon_chunk, 0
  define_trig_f64_neon cos_f64_neon_chunk, 1
  define_trig_f64_neon sincos_f64_neon_chunk, 2

  # ===========================================================================
  # Track 4 ML Activations: AArch64 NEON GELU (f32/f64) & Softmax Pass Kernels
  # Strictly caller-saved v0-v7 / v16-v31 (zero v8-v15 clobbers, AAPCS64 safe).
  # ===========================================================================

  {% begin %}

  private def self.gelu_f32_neon(dst : Pointer(Float32), src : Pointer(Float32), len : Int32) : Int32
    vec_limit = (len & ~3).to_i64 * 4_i64
    return 0 if vec_limit == 0
    lut = SIMD::MathDetail::LUT_EXP.to_unsafe
    off = 0_i64
    asm("mov $0, #0
         ldr s16, [$4, #0]
         dup v16.4s, v16.s[0]
         ldr s17, [$4, #4]
         dup v17.4s, v17.s[0]
         ldr s18, [$4, #8]
         dup v18.4s, v18.s[0]
         ldr s19, [$4, #40]
         dup v19.4s, v19.s[0]
         ldr s20, [$4, #64]
         dup v20.4s, v20.s[0]
         ldr s21, [$4, #60]
         dup v21.4s, v21.s[0]
         ldr s22, [$4, #36]
         dup v22.4s, v22.s[0]
         ldr s23, [$4, #112]
         dup v23.4s, v23.s[0]
         ldr s25, [$4, #116]
         dup v25.4s, v25.s[0]
         1:
         ldr q0, [$2, $0]
         and v24.16b, v0.16b, v20.16b
         fmul v1.4s, v24.4s, v24.4s
         fmul v1.4s, v1.4s, v24.4s
         fmla v24.4s, v1.4s, v25.4s
         fmul v24.4s, v24.4s, v23.4s
         fmaxnm v1.4s, v24.4s, v19.4s
         fmul v2.4s, v1.4s, v16.4s
         fcvtns v3.4s, v2.4s
         scvtf v2.4s, v3.4s
         fmls v1.4s, v2.4s, v17.4s
         fmls v1.4s, v2.4s, v18.4s
         ldr s4, [$4, #12]
         dup v4.4s, v4.s[0]
         {% for c_off in [16, 20, 24, 28, 32] %}
           ldr s5, [$4, {{ ("#" + c_off.stringify).id }}]
           dup v5.4s, v5.s[0]
           fmla v5.4s, v4.4s, v1.4s
           mov v4.16b, v5.16b
         {% end %}
         fmul v6.4s, v1.4s, v1.4s
         mov v5.16b, v1.16b
         fmla v5.4s, v4.4s, v6.4s
         fadd v4.4s, v5.4s, v22.4s
         sshr v5.4s, v3.4s, #1
         sub v6.4s, v3.4s, v5.4s
         add v5.4s, v5.4s, v21.4s
         add v6.4s, v6.4s, v21.4s
         shl v5.4s, v5.4s, #23
         shl v6.4s, v6.4s, #23
         fmul v4.4s, v4.4s, v5.4s
         fmul v4.4s, v4.4s, v6.4s
         ldr s5, [$4, #52]
         dup v5.4s, v5.s[0]
         movi v6.4s, #0
         fcmge v7.4s, v5.4s, v24.4s
         bsl v7.16b, v6.16b, v4.16b
         mov v4.16b, v7.16b
         fadd v5.4s, v4.4s, v22.4s
         fmul v4.4s, v0.4s, v4.4s
         fcmge v7.4s, v0.4s, v6.4s
         bsl v7.16b, v0.16b, v4.16b
         fdiv v4.4s, v7.4s, v5.4s
         ldr s5, [$4, #120]
         dup v5.4s, v5.s[0]
         fcmge v7.4s, v0.4s, v5.4s
         bsl v7.16b, v0.16b, v4.16b
         mov v4.16b, v7.16b
         ldr s5, [$4, #124]
         dup v5.4s, v5.s[0]
         fcmge v7.4s, v5.4s, v0.4s
         bsl v7.16b, v6.16b, v4.16b
         mov v4.16b, v7.16b
         fcmeq v7.4s, v0.4s, v0.4s
         fadd v5.4s, v0.4s, v0.4s
         bsl v7.16b, v4.16b, v5.16b
         str q7, [$1, $0]
         add $0, $0, #16
         cmp $0, $3
         b.lo 1b"
            : "=&r"(off)
            : "r"(dst), "r"(src), "r"(vec_limit), "r"(lut)
            : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "cc", "memory" : "volatile")
    (len & ~3)
  end

  private def self.gelu_f64_neon(dst : Pointer(Float64), src : Pointer(Float64), len : Int32) : Int32
    vec_limit = (len & ~1).to_i64 * 8_i64
    return 0 if vec_limit == 0
    lut = SIMD::MathDetail::LUT_EXP_F64.to_unsafe
    off = 0_i64
    asm("mov $0, #0
         ldr d16, [$4, #0]
         dup v16.2d, v16.d[0]
         ldr d17, [$4, #8]
         dup v17.2d, v17.d[0]
         ldr d18, [$4, #16]
         dup v18.2d, v18.d[0]
         ldr d19, [$4, #144]
         dup v19.2d, v19.d[0]
         ldr d20, [$4, #32]
         dup v20.2d, v20.d[0]
         ldr d21, [$4, #24]
         dup v21.2d, v21.d[0]
         ldr d22, [$4, #136]
         dup v22.2d, v22.d[0]
         ldr d23, [$4, #184]
         dup v23.2d, v23.d[0]
         ldr d25, [$4, #280]
         dup v25.2d, v25.d[0]
         ldr d26, [$4, #288]
         dup v26.2d, v26.d[0]
         1:
         ldr q0, [$2, $0]
         and v24.16b, v0.16b, v23.16b
         fmul v1.2d, v24.2d, v24.2d
         fmul v1.2d, v1.2d, v24.2d
         fmla v24.2d, v1.2d, v26.2d
         fmul v24.2d, v24.2d, v25.2d
         fmaxnm v1.2d, v24.2d, v19.2d
         mov v2.16b, v21.16b
         fmla v2.2d, v1.2d, v16.2d
         sub v3.2d, v2.2d, v20.2d
         fsub v2.2d, v2.2d, v21.2d
         fmls v1.2d, v2.2d, v17.2d
         fmls v1.2d, v2.2d, v18.2d
         ldr d4, [$4, #40]
         dup v4.2d, v4.d[0]
         {% for c_off in [48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128] %}
           ldr d5, [$4, {{ ("#" + c_off.stringify).id }}]
           dup v5.2d, v5.d[0]
           fmla v5.2d, v4.2d, v1.2d
           mov v4.16b, v5.16b
         {% end %}
         fmul v6.2d, v1.2d, v1.2d
         mov v5.16b, v1.16b
         fmla v5.2d, v4.2d, v6.2d
         fadd v4.2d, v5.2d, v22.2d
         ushr v5.2d, v3.2d, #1
         sub v6.2d, v3.2d, v5.2d
         shl v5.2d, v5.2d, #52
         shl v6.2d, v6.2d, #52
         fmul v4.2d, v4.2d, v5.2d
         fmul v4.2d, v4.2d, v6.2d
         ldr d5, [$4, #168]
         dup v5.2d, v5.d[0]
         movi v6.2d, #0
         fcmge v7.2d, v5.2d, v24.2d
         bsl v7.16b, v6.16b, v4.16b
         mov v4.16b, v7.16b
         fadd v5.2d, v4.2d, v22.2d
         fmul v4.2d, v0.2d, v4.2d
         fcmge v7.2d, v0.2d, v6.2d
         bsl v7.16b, v0.16b, v4.16b
         fdiv v4.2d, v7.2d, v5.2d
         ldr d5, [$4, #296]
         dup v5.2d, v5.d[0]
         fcmge v7.2d, v0.2d, v5.2d
         bsl v7.16b, v0.16b, v4.16b
         mov v4.16b, v7.16b
         ldr d5, [$4, #304]
         dup v5.2d, v5.d[0]
         fcmge v7.2d, v5.2d, v0.2d
         bsl v7.16b, v6.16b, v4.16b
         mov v4.16b, v7.16b
         fcmeq v7.2d, v0.2d, v0.2d
         fadd v5.2d, v0.2d, v0.2d
         bsl v7.16b, v4.16b, v5.16b
         str q7, [$1, $0]
         add $0, $0, #16
         cmp $0, $3
         b.lo 1b"
            : "=&r"(off)
            : "r"(dst), "r"(src), "r"(vec_limit), "r"(lut)
            : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "cc", "memory" : "volatile")
    (len & ~1)
  end

  {% end %}

  # ===================== Softmax Float32 NEON Kernels ========================

  private def self.softmax_max_f32_neon(src : Pointer(Float32), len : Int32) : Float32
    vec_limit = (len & ~3).to_i64 * 4_i64
    return -Float32::INFINITY if vec_limit == 0
    out_val = -Float32::INFINITY
    out_ptr = pointerof(out_val)
    off = 0_i64
    asm("ldr q0, [$1]
         mov $0, #16
         1:
         cmp $0, $2
         b.ge 2f
         ldr q1, [$1, $0]
         fmax v0.4s, v0.4s, v1.4s
         add $0, $0, #16
         b 1b
         2:
         fmaxv s0, v0.4s
         str s0, [$3]"
            : "=&r"(off)
            : "r"(src), "r"(vec_limit), "r"(out_ptr)
            : "v0", "v1", "cc", "memory" : "volatile")
    out_val
  end

  private def self.softmax_sub_f32_neon(dst : Pointer(Float32), src : Pointer(Float32), len : Int32, val : Float32) : Int32
    vec_limit = (len & ~3).to_i64 * 4_i64
    return 0 if vec_limit == 0
    v = val
    v_ptr = pointerof(v)
    off = 0_i64
    asm("mov $0, #0
         ldr s1, [$4]
         dup v1.4s, v1.s[0]
         1:
         ldr q0, [$2, $0]
         fsub v0.4s, v0.4s, v1.4s
         str q0, [$1, $0]
         add $0, $0, #16
         cmp $0, $3
         b.lo 1b"
            : "=&r"(off)
            : "r"(dst), "r"(src), "r"(vec_limit), "r"(v_ptr)
            : "v0", "v1", "cc", "memory" : "volatile")
    (len & ~3)
  end

  private def self.softmax_sum_f32_neon(src : Pointer(Float32), len : Int32) : Float64
    vec_limit = (len & ~3).to_i64 * 4_i64
    return 0.0_f64 if vec_limit == 0
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    off = 0_i64
    asm("mov $0, #0
         movi v3.2d, #0
         movi v4.2d, #0
         1:
         ldr q0, [$1, $0]
         fcvtl v1.2d, v0.2s
         fcvtl2 v2.2d, v0.4s
         fadd v3.2d, v3.2d, v1.2d
         fadd v4.2d, v4.2d, v2.2d
         add $0, $0, #16
         cmp $0, $2
         b.lo 1b
         fadd v3.2d, v3.2d, v4.2d
         faddp d0, v3.2d
         str d0, [$3]"
            : "=&r"(off)
            : "r"(src), "r"(vec_limit), "r"(out_ptr)
            : "v0", "v1", "v2", "v3", "v4", "cc", "memory" : "volatile")
    out_val
  end

  private def self.softmax_scale_f32_neon(dst : Pointer(Float32), len : Int32, scale : Float32) : Int32
    vec_limit = (len & ~3).to_i64 * 4_i64
    return 0 if vec_limit == 0
    sc = scale
    sc_ptr = pointerof(sc)
    off = 0_i64
    asm("mov $0, #0
         ldr s1, [$3]
         dup v1.4s, v1.s[0]
         1:
         ldr q0, [$1, $0]
         fmul v0.4s, v0.4s, v1.4s
         str q0, [$1, $0]
         add $0, $0, #16
         cmp $0, $2
         b.lo 1b"
            : "=&r"(off)
            : "r"(dst), "r"(vec_limit), "r"(sc_ptr)
            : "v0", "v1", "cc", "memory" : "volatile")
    (len & ~3)
  end

  # ===================== Softmax Float64 NEON Kernels ========================

  private def self.softmax_max_f64_neon(src : Pointer(Float64), len : Int32) : Float64
    vec_limit = (len & ~1).to_i64 * 8_i64
    return -Float64::INFINITY if vec_limit == 0
    out_val = -Float64::INFINITY
    out_ptr = pointerof(out_val)
    off = 0_i64
    asm("ldr q0, [$1]
         mov $0, #16
         1:
         cmp $0, $2
         b.ge 2f
         ldr q1, [$1, $0]
         fmax v0.2d, v0.2d, v1.2d
         add $0, $0, #16
         b 1b
         2:
         fmaxp d0, v0.2d
         str d0, [$3]"
            : "=&r"(off)
            : "r"(src), "r"(vec_limit), "r"(out_ptr)
            : "v0", "v1", "cc", "memory" : "volatile")
    out_val
  end

  private def self.softmax_sub_f64_neon(dst : Pointer(Float64), src : Pointer(Float64), len : Int32, val : Float64) : Int32
    vec_limit = (len & ~1).to_i64 * 8_i64
    return 0 if vec_limit == 0
    v = val
    v_ptr = pointerof(v)
    off = 0_i64
    asm("mov $0, #0
         ldr d1, [$4]
         dup v1.2d, v1.d[0]
         1:
         ldr q0, [$2, $0]
         fsub v0.2d, v0.2d, v1.2d
         str q0, [$1, $0]
         add $0, $0, #16
         cmp $0, $3
         b.lo 1b"
            : "=&r"(off)
            : "r"(dst), "r"(src), "r"(vec_limit), "r"(v_ptr)
            : "v0", "v1", "cc", "memory" : "volatile")
    (len & ~1)
  end

  private def self.softmax_sum_f64_neon(src : Pointer(Float64), len : Int32) : Float64
    vec_limit = (len & ~1).to_i64 * 8_i64
    return 0.0_f64 if vec_limit == 0
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    off = 0_i64
    asm("mov $0, #0
         movi v0.2d, #0
         1:
         ldr q1, [$1, $0]
         fadd v0.2d, v0.2d, v1.2d
         add $0, $0, #16
         cmp $0, $2
         b.lo 1b
         faddp d0, v0.2d
         str d0, [$3]"
            : "=&r"(off)
            : "r"(src), "r"(vec_limit), "r"(out_ptr)
            : "v0", "v1", "cc", "memory" : "volatile")
    out_val
  end

  private def self.softmax_scale_f64_neon(dst : Pointer(Float64), len : Int32, scale : Float64) : Int32
    vec_limit = (len & ~1).to_i64 * 8_i64
    return 0 if vec_limit == 0
    sc = scale
    sc_ptr = pointerof(sc)
    off = 0_i64
    asm("mov $0, #0
         ldr d1, [$3]
         dup v1.2d, v1.d[0]
         1:
         ldr q0, [$1, $0]
         fmul v0.2d, v0.2d, v1.2d
         str q0, [$1, $0]
         add $0, $0, #16
         cmp $0, $2
         b.lo 1b"
            : "=&r"(off)
            : "r"(dst), "r"(vec_limit), "r"(sc_ptr)
            : "v0", "v1", "cc", "memory" : "volatile")
    (len & ~1)
  end
end
