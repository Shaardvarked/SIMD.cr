require "../src/simd/norm"

# Scratch benchmark (bench/ branch only): the x86 norm reductions with 4 and
# 8 accumulators against the library's kernels, in one process. Ratios are
# the library kernel's time over the variant's.

{% if flag?(:x86_64) %}
module SIMD::X86::Norm
  @[TargetFeature("+avx512f,+avx512dq")]
  def self.sum_f32_avx512_k4(src : Pointer(Float32), len : Int32) : Float64
    vec_limit = (len & ~7).to_i64
    return 0.0_f64 if vec_limit == 0
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    idx = 0_i64
    wide = len >= 32 ? (len & ~31).to_i64 : 0_i64
    asm("xorq $0, $0
         vxorpd %zmm0, %zmm0, %zmm0
         testq $4, $4
         jz 3f
         vxorpd %xmm3, %xmm3, %xmm3
         vxorpd %xmm4, %xmm4, %xmm4
         vxorpd %xmm5, %xmm5, %xmm5
         4:
         vmovups ($1, $0, 4), %ymm1
         vcvtps2pd %ymm1, %zmm1
         vaddpd %zmm1, %zmm0, %zmm0
         vmovups 32($1, $0, 4), %ymm1
         vcvtps2pd %ymm1, %zmm1
         vaddpd %zmm1, %zmm3, %zmm3
         vmovups 64($1, $0, 4), %ymm1
         vcvtps2pd %ymm1, %zmm1
         vaddpd %zmm1, %zmm4, %zmm4
         vmovups 96($1, $0, 4), %ymm1
         vcvtps2pd %ymm1, %zmm1
         vaddpd %zmm1, %zmm5, %zmm5
         addq $$32, $0
         cmpq $4, $0
         jl 4b
         vaddpd %zmm4, %zmm0, %zmm0
         vaddpd %zmm5, %zmm3, %zmm3
         vaddpd %zmm3, %zmm0, %zmm0
         cmpq $2, $0
         jge 2f
         3:
         1:
         vmovups ($1, $0, 4), %ymm1
         vcvtps2pd %ymm1, %zmm1
         vaddpd %zmm1, %zmm0, %zmm0
         addq $$8, $0
         cmpq $2, $0
         jl 1b
         2:
         vextractf64x4 $$1, %zmm0, %ymm1
         vaddpd %ymm1, %ymm0, %ymm0
         vextractf128 $$1, %ymm0, %xmm1
         vaddpd %xmm1, %xmm0, %xmm0
         vunpckhpd %xmm0, %xmm0, %xmm1
         vaddsd %xmm1, %xmm0, %xmm0
         vmovsd %xmm0, ($3)
         vzeroupper"
            : "=&r"(idx)
            : "r"(src), "r"(vec_limit), "r"(out_ptr), "r"(wide)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    out_val
  end

  @[TargetFeature("+avx512f,+avx512dq")]
  def self.sum_f32_avx512_k8(src : Pointer(Float32), len : Int32) : Float64
    vec_limit = (len & ~7).to_i64
    return 0.0_f64 if vec_limit == 0
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    idx = 0_i64
    wide = len >= 64 ? (len & ~63).to_i64 : 0_i64
    asm("xorq $0, $0
         vxorpd %zmm0, %zmm0, %zmm0
         testq $4, $4
         jz 3f
         vxorpd %xmm3, %xmm3, %xmm3
         vxorpd %xmm4, %xmm4, %xmm4
         vxorpd %xmm5, %xmm5, %xmm5
         vxorpd %xmm6, %xmm6, %xmm6
         vxorpd %xmm7, %xmm7, %xmm7
         vxorpd %xmm8, %xmm8, %xmm8
         vxorpd %xmm9, %xmm9, %xmm9
         4:
         vmovups ($1, $0, 4), %ymm1
         vcvtps2pd %ymm1, %zmm1
         vaddpd %zmm1, %zmm0, %zmm0
         vmovups 32($1, $0, 4), %ymm1
         vcvtps2pd %ymm1, %zmm1
         vaddpd %zmm1, %zmm3, %zmm3
         vmovups 64($1, $0, 4), %ymm1
         vcvtps2pd %ymm1, %zmm1
         vaddpd %zmm1, %zmm4, %zmm4
         vmovups 96($1, $0, 4), %ymm1
         vcvtps2pd %ymm1, %zmm1
         vaddpd %zmm1, %zmm5, %zmm5
         vmovups 128($1, $0, 4), %ymm1
         vcvtps2pd %ymm1, %zmm1
         vaddpd %zmm1, %zmm6, %zmm6
         vmovups 160($1, $0, 4), %ymm1
         vcvtps2pd %ymm1, %zmm1
         vaddpd %zmm1, %zmm7, %zmm7
         vmovups 192($1, $0, 4), %ymm1
         vcvtps2pd %ymm1, %zmm1
         vaddpd %zmm1, %zmm8, %zmm8
         vmovups 224($1, $0, 4), %ymm1
         vcvtps2pd %ymm1, %zmm1
         vaddpd %zmm1, %zmm9, %zmm9
         addq $$64, $0
         cmpq $4, $0
         jl 4b
         vaddpd %zmm6, %zmm0, %zmm0
         vaddpd %zmm7, %zmm3, %zmm3
         vaddpd %zmm8, %zmm4, %zmm4
         vaddpd %zmm9, %zmm5, %zmm5
         vaddpd %zmm4, %zmm0, %zmm0
         vaddpd %zmm5, %zmm3, %zmm3
         vaddpd %zmm3, %zmm0, %zmm0
         cmpq $2, $0
         jge 2f
         3:
         1:
         vmovups ($1, $0, 4), %ymm1
         vcvtps2pd %ymm1, %zmm1
         vaddpd %zmm1, %zmm0, %zmm0
         addq $$8, $0
         cmpq $2, $0
         jl 1b
         2:
         vextractf64x4 $$1, %zmm0, %ymm1
         vaddpd %ymm1, %ymm0, %ymm0
         vextractf128 $$1, %ymm0, %xmm1
         vaddpd %xmm1, %xmm0, %xmm0
         vunpckhpd %xmm0, %xmm0, %xmm1
         vaddsd %xmm1, %xmm0, %xmm0
         vmovsd %xmm0, ($3)
         vzeroupper"
            : "=&r"(idx)
            : "r"(src), "r"(vec_limit), "r"(out_ptr), "r"(wide)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    out_val
  end

  @[TargetFeature("+avx512f,+avx512dq")]
  def self.sum_f64_avx512_k4(src : Pointer(Float64), len : Int32) : Float64
    vec_limit = (len & ~7).to_i64
    return 0.0_f64 if vec_limit == 0
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    idx = 0_i64
    wide = len >= 32 ? (len & ~31).to_i64 : 0_i64
    asm("xorq $0, $0
         vxorpd %zmm0, %zmm0, %zmm0
         testq $4, $4
         jz 3f
         vxorpd %xmm3, %xmm3, %xmm3
         vxorpd %xmm4, %xmm4, %xmm4
         vxorpd %xmm5, %xmm5, %xmm5
         4:
         vaddpd ($1, $0, 8), %zmm0, %zmm0
         vaddpd 64($1, $0, 8), %zmm3, %zmm3
         vaddpd 128($1, $0, 8), %zmm4, %zmm4
         vaddpd 192($1, $0, 8), %zmm5, %zmm5
         addq $$32, $0
         cmpq $4, $0
         jl 4b
         vaddpd %zmm4, %zmm0, %zmm0
         vaddpd %zmm5, %zmm3, %zmm3
         vaddpd %zmm3, %zmm0, %zmm0
         cmpq $2, $0
         jge 2f
         3:
         1:
         vaddpd ($1, $0, 8), %zmm0, %zmm0
         addq $$8, $0
         cmpq $2, $0
         jl 1b
         2:
         vextractf64x4 $$1, %zmm0, %ymm1
         vaddpd %ymm1, %ymm0, %ymm0
         vextractf128 $$1, %ymm0, %xmm1
         vaddpd %xmm1, %xmm0, %xmm0
         vunpckhpd %xmm0, %xmm0, %xmm1
         vaddsd %xmm1, %xmm0, %xmm0
         vmovsd %xmm0, ($3)
         vzeroupper"
            : "=&r"(idx)
            : "r"(src), "r"(vec_limit), "r"(out_ptr), "r"(wide)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    out_val
  end

  @[TargetFeature("+avx512f,+avx512dq")]
  def self.sum_f64_avx512_k8(src : Pointer(Float64), len : Int32) : Float64
    vec_limit = (len & ~7).to_i64
    return 0.0_f64 if vec_limit == 0
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    idx = 0_i64
    wide = len >= 64 ? (len & ~63).to_i64 : 0_i64
    asm("xorq $0, $0
         vxorpd %zmm0, %zmm0, %zmm0
         testq $4, $4
         jz 3f
         vxorpd %xmm3, %xmm3, %xmm3
         vxorpd %xmm4, %xmm4, %xmm4
         vxorpd %xmm5, %xmm5, %xmm5
         vxorpd %xmm6, %xmm6, %xmm6
         vxorpd %xmm7, %xmm7, %xmm7
         vxorpd %xmm8, %xmm8, %xmm8
         vxorpd %xmm9, %xmm9, %xmm9
         4:
         vaddpd ($1, $0, 8), %zmm0, %zmm0
         vaddpd 64($1, $0, 8), %zmm3, %zmm3
         vaddpd 128($1, $0, 8), %zmm4, %zmm4
         vaddpd 192($1, $0, 8), %zmm5, %zmm5
         vaddpd 256($1, $0, 8), %zmm6, %zmm6
         vaddpd 320($1, $0, 8), %zmm7, %zmm7
         vaddpd 384($1, $0, 8), %zmm8, %zmm8
         vaddpd 448($1, $0, 8), %zmm9, %zmm9
         addq $$64, $0
         cmpq $4, $0
         jl 4b
         vaddpd %zmm6, %zmm0, %zmm0
         vaddpd %zmm7, %zmm3, %zmm3
         vaddpd %zmm8, %zmm4, %zmm4
         vaddpd %zmm9, %zmm5, %zmm5
         vaddpd %zmm4, %zmm0, %zmm0
         vaddpd %zmm5, %zmm3, %zmm3
         vaddpd %zmm3, %zmm0, %zmm0
         cmpq $2, $0
         jge 2f
         3:
         1:
         vaddpd ($1, $0, 8), %zmm0, %zmm0
         addq $$8, $0
         cmpq $2, $0
         jl 1b
         2:
         vextractf64x4 $$1, %zmm0, %ymm1
         vaddpd %ymm1, %ymm0, %ymm0
         vextractf128 $$1, %ymm0, %xmm1
         vaddpd %xmm1, %xmm0, %xmm0
         vunpckhpd %xmm0, %xmm0, %xmm1
         vaddsd %xmm1, %xmm0, %xmm0
         vmovsd %xmm0, ($3)
         vzeroupper"
            : "=&r"(idx)
            : "r"(src), "r"(vec_limit), "r"(out_ptr), "r"(wide)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    out_val
  end

  @[TargetFeature("+avx512f,+avx512dq,+fma")]
  def self.sum_sq_f32_avx512_fma_k4(src : Pointer(Float32), len : Int32) : Float64
    vec_limit = (len & ~7).to_i64
    return 0.0_f64 if vec_limit == 0
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    idx = 0_i64
    wide = len >= 32 ? (len & ~31).to_i64 : 0_i64
    asm("xorq $0, $0
         vxorpd %zmm0, %zmm0, %zmm0
         testq $4, $4
         jz 3f
         vxorpd %xmm3, %xmm3, %xmm3
         vxorpd %xmm4, %xmm4, %xmm4
         vxorpd %xmm5, %xmm5, %xmm5
         4:
         vmovups ($1, $0, 4), %ymm1
         vcvtps2pd %ymm1, %zmm1
         vfmadd231pd %zmm1, %zmm1, %zmm0
         vmovups 32($1, $0, 4), %ymm1
         vcvtps2pd %ymm1, %zmm1
         vfmadd231pd %zmm1, %zmm1, %zmm3
         vmovups 64($1, $0, 4), %ymm1
         vcvtps2pd %ymm1, %zmm1
         vfmadd231pd %zmm1, %zmm1, %zmm4
         vmovups 96($1, $0, 4), %ymm1
         vcvtps2pd %ymm1, %zmm1
         vfmadd231pd %zmm1, %zmm1, %zmm5
         addq $$32, $0
         cmpq $4, $0
         jl 4b
         vaddpd %zmm4, %zmm0, %zmm0
         vaddpd %zmm5, %zmm3, %zmm3
         vaddpd %zmm3, %zmm0, %zmm0
         cmpq $2, $0
         jge 2f
         3:
         1:
         vmovups ($1, $0, 4), %ymm1
         vcvtps2pd %ymm1, %zmm1
         vfmadd231pd %zmm1, %zmm1, %zmm0
         addq $$8, $0
         cmpq $2, $0
         jl 1b
         2:
         vextractf64x4 $$1, %zmm0, %ymm1
         vaddpd %ymm1, %ymm0, %ymm0
         vextractf128 $$1, %ymm0, %xmm1
         vaddpd %xmm1, %xmm0, %xmm0
         vunpckhpd %xmm0, %xmm0, %xmm1
         vaddsd %xmm1, %xmm0, %xmm0
         vmovsd %xmm0, ($3)
         vzeroupper"
            : "=&r"(idx)
            : "r"(src), "r"(vec_limit), "r"(out_ptr), "r"(wide)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    out_val
  end

  @[TargetFeature("+avx512f,+avx512dq,+fma")]
  def self.sum_sq_f32_avx512_fma_k8(src : Pointer(Float32), len : Int32) : Float64
    vec_limit = (len & ~7).to_i64
    return 0.0_f64 if vec_limit == 0
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    idx = 0_i64
    wide = len >= 64 ? (len & ~63).to_i64 : 0_i64
    asm("xorq $0, $0
         vxorpd %zmm0, %zmm0, %zmm0
         testq $4, $4
         jz 3f
         vxorpd %xmm3, %xmm3, %xmm3
         vxorpd %xmm4, %xmm4, %xmm4
         vxorpd %xmm5, %xmm5, %xmm5
         vxorpd %xmm6, %xmm6, %xmm6
         vxorpd %xmm7, %xmm7, %xmm7
         vxorpd %xmm8, %xmm8, %xmm8
         vxorpd %xmm9, %xmm9, %xmm9
         4:
         vmovups ($1, $0, 4), %ymm1
         vcvtps2pd %ymm1, %zmm1
         vfmadd231pd %zmm1, %zmm1, %zmm0
         vmovups 32($1, $0, 4), %ymm1
         vcvtps2pd %ymm1, %zmm1
         vfmadd231pd %zmm1, %zmm1, %zmm3
         vmovups 64($1, $0, 4), %ymm1
         vcvtps2pd %ymm1, %zmm1
         vfmadd231pd %zmm1, %zmm1, %zmm4
         vmovups 96($1, $0, 4), %ymm1
         vcvtps2pd %ymm1, %zmm1
         vfmadd231pd %zmm1, %zmm1, %zmm5
         vmovups 128($1, $0, 4), %ymm1
         vcvtps2pd %ymm1, %zmm1
         vfmadd231pd %zmm1, %zmm1, %zmm6
         vmovups 160($1, $0, 4), %ymm1
         vcvtps2pd %ymm1, %zmm1
         vfmadd231pd %zmm1, %zmm1, %zmm7
         vmovups 192($1, $0, 4), %ymm1
         vcvtps2pd %ymm1, %zmm1
         vfmadd231pd %zmm1, %zmm1, %zmm8
         vmovups 224($1, $0, 4), %ymm1
         vcvtps2pd %ymm1, %zmm1
         vfmadd231pd %zmm1, %zmm1, %zmm9
         addq $$64, $0
         cmpq $4, $0
         jl 4b
         vaddpd %zmm6, %zmm0, %zmm0
         vaddpd %zmm7, %zmm3, %zmm3
         vaddpd %zmm8, %zmm4, %zmm4
         vaddpd %zmm9, %zmm5, %zmm5
         vaddpd %zmm4, %zmm0, %zmm0
         vaddpd %zmm5, %zmm3, %zmm3
         vaddpd %zmm3, %zmm0, %zmm0
         cmpq $2, $0
         jge 2f
         3:
         1:
         vmovups ($1, $0, 4), %ymm1
         vcvtps2pd %ymm1, %zmm1
         vfmadd231pd %zmm1, %zmm1, %zmm0
         addq $$8, $0
         cmpq $2, $0
         jl 1b
         2:
         vextractf64x4 $$1, %zmm0, %ymm1
         vaddpd %ymm1, %ymm0, %ymm0
         vextractf128 $$1, %ymm0, %xmm1
         vaddpd %xmm1, %xmm0, %xmm0
         vunpckhpd %xmm0, %xmm0, %xmm1
         vaddsd %xmm1, %xmm0, %xmm0
         vmovsd %xmm0, ($3)
         vzeroupper"
            : "=&r"(idx)
            : "r"(src), "r"(vec_limit), "r"(out_ptr), "r"(wide)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    out_val
  end

  @[TargetFeature("+avx512f,+avx512dq,+fma")]
  def self.sum_sq_f64_avx512_fma_k4(src : Pointer(Float64), len : Int32) : Float64
    vec_limit = (len & ~7).to_i64
    return 0.0_f64 if vec_limit == 0
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    idx = 0_i64
    wide = len >= 32 ? (len & ~31).to_i64 : 0_i64
    asm("xorq $0, $0
         vxorpd %zmm0, %zmm0, %zmm0
         testq $4, $4
         jz 3f
         vxorpd %xmm3, %xmm3, %xmm3
         vxorpd %xmm4, %xmm4, %xmm4
         vxorpd %xmm5, %xmm5, %xmm5
         4:
         vmovupd ($1, $0, 8), %zmm1
         vfmadd231pd %zmm1, %zmm1, %zmm0
         vmovupd 64($1, $0, 8), %zmm1
         vfmadd231pd %zmm1, %zmm1, %zmm3
         vmovupd 128($1, $0, 8), %zmm1
         vfmadd231pd %zmm1, %zmm1, %zmm4
         vmovupd 192($1, $0, 8), %zmm1
         vfmadd231pd %zmm1, %zmm1, %zmm5
         addq $$32, $0
         cmpq $4, $0
         jl 4b
         vaddpd %zmm4, %zmm0, %zmm0
         vaddpd %zmm5, %zmm3, %zmm3
         vaddpd %zmm3, %zmm0, %zmm0
         cmpq $2, $0
         jge 2f
         3:
         1:
         vmovupd ($1, $0, 8), %zmm1
         vfmadd231pd %zmm1, %zmm1, %zmm0
         addq $$8, $0
         cmpq $2, $0
         jl 1b
         2:
         vextractf64x4 $$1, %zmm0, %ymm1
         vaddpd %ymm1, %ymm0, %ymm0
         vextractf128 $$1, %ymm0, %xmm1
         vaddpd %xmm1, %xmm0, %xmm0
         vunpckhpd %xmm0, %xmm0, %xmm1
         vaddsd %xmm1, %xmm0, %xmm0
         vmovsd %xmm0, ($3)
         vzeroupper"
            : "=&r"(idx)
            : "r"(src), "r"(vec_limit), "r"(out_ptr), "r"(wide)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    out_val
  end

  @[TargetFeature("+avx512f,+avx512dq,+fma")]
  def self.sum_sq_f64_avx512_fma_k8(src : Pointer(Float64), len : Int32) : Float64
    vec_limit = (len & ~7).to_i64
    return 0.0_f64 if vec_limit == 0
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    idx = 0_i64
    wide = len >= 64 ? (len & ~63).to_i64 : 0_i64
    asm("xorq $0, $0
         vxorpd %zmm0, %zmm0, %zmm0
         testq $4, $4
         jz 3f
         vxorpd %xmm3, %xmm3, %xmm3
         vxorpd %xmm4, %xmm4, %xmm4
         vxorpd %xmm5, %xmm5, %xmm5
         vxorpd %xmm6, %xmm6, %xmm6
         vxorpd %xmm7, %xmm7, %xmm7
         vxorpd %xmm8, %xmm8, %xmm8
         vxorpd %xmm9, %xmm9, %xmm9
         4:
         vmovupd ($1, $0, 8), %zmm1
         vfmadd231pd %zmm1, %zmm1, %zmm0
         vmovupd 64($1, $0, 8), %zmm1
         vfmadd231pd %zmm1, %zmm1, %zmm3
         vmovupd 128($1, $0, 8), %zmm1
         vfmadd231pd %zmm1, %zmm1, %zmm4
         vmovupd 192($1, $0, 8), %zmm1
         vfmadd231pd %zmm1, %zmm1, %zmm5
         vmovupd 256($1, $0, 8), %zmm1
         vfmadd231pd %zmm1, %zmm1, %zmm6
         vmovupd 320($1, $0, 8), %zmm1
         vfmadd231pd %zmm1, %zmm1, %zmm7
         vmovupd 384($1, $0, 8), %zmm1
         vfmadd231pd %zmm1, %zmm1, %zmm8
         vmovupd 448($1, $0, 8), %zmm1
         vfmadd231pd %zmm1, %zmm1, %zmm9
         addq $$64, $0
         cmpq $4, $0
         jl 4b
         vaddpd %zmm6, %zmm0, %zmm0
         vaddpd %zmm7, %zmm3, %zmm3
         vaddpd %zmm8, %zmm4, %zmm4
         vaddpd %zmm9, %zmm5, %zmm5
         vaddpd %zmm4, %zmm0, %zmm0
         vaddpd %zmm5, %zmm3, %zmm3
         vaddpd %zmm3, %zmm0, %zmm0
         cmpq $2, $0
         jge 2f
         3:
         1:
         vmovupd ($1, $0, 8), %zmm1
         vfmadd231pd %zmm1, %zmm1, %zmm0
         addq $$8, $0
         cmpq $2, $0
         jl 1b
         2:
         vextractf64x4 $$1, %zmm0, %ymm1
         vaddpd %ymm1, %ymm0, %ymm0
         vextractf128 $$1, %ymm0, %xmm1
         vaddpd %xmm1, %xmm0, %xmm0
         vunpckhpd %xmm0, %xmm0, %xmm1
         vaddsd %xmm1, %xmm0, %xmm0
         vmovsd %xmm0, ($3)
         vzeroupper"
            : "=&r"(idx)
            : "r"(src), "r"(vec_limit), "r"(out_ptr), "r"(wide)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    out_val
  end

  @[TargetFeature("+avx512f,+avx512dq,+fma")]
  def self.sum_centered_sq_f32_avx512_fma_k4(src : Pointer(Float32), len : Int32, mean : Float64) : Float64
    vec_limit = (len & ~7).to_i64
    return 0.0_f64 if vec_limit == 0
    m = mean
    m_ptr = pointerof(m)
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    idx = 0_i64
    wide = len >= 32 ? (len & ~31).to_i64 : 0_i64
    asm("xorq $0, $0
         vxorpd %zmm0, %zmm0, %zmm0
         vbroadcastsd ($3), %zmm2
         testq $5, $5
         jz 3f
         vxorpd %xmm3, %xmm3, %xmm3
         vxorpd %xmm4, %xmm4, %xmm4
         vxorpd %xmm5, %xmm5, %xmm5
         4:
         vmovups ($1, $0, 4), %ymm1
         vcvtps2pd %ymm1, %zmm1
         vsubpd %zmm2, %zmm1, %zmm1
         vfmadd231pd %zmm1, %zmm1, %zmm0
         vmovups 32($1, $0, 4), %ymm1
         vcvtps2pd %ymm1, %zmm1
         vsubpd %zmm2, %zmm1, %zmm1
         vfmadd231pd %zmm1, %zmm1, %zmm3
         vmovups 64($1, $0, 4), %ymm1
         vcvtps2pd %ymm1, %zmm1
         vsubpd %zmm2, %zmm1, %zmm1
         vfmadd231pd %zmm1, %zmm1, %zmm4
         vmovups 96($1, $0, 4), %ymm1
         vcvtps2pd %ymm1, %zmm1
         vsubpd %zmm2, %zmm1, %zmm1
         vfmadd231pd %zmm1, %zmm1, %zmm5
         addq $$32, $0
         cmpq $5, $0
         jl 4b
         vaddpd %zmm4, %zmm0, %zmm0
         vaddpd %zmm5, %zmm3, %zmm3
         vaddpd %zmm3, %zmm0, %zmm0
         cmpq $2, $0
         jge 2f
         3:
         1:
         vmovups ($1, $0, 4), %ymm1
         vcvtps2pd %ymm1, %zmm1
         vsubpd %zmm2, %zmm1, %zmm1
         vfmadd231pd %zmm1, %zmm1, %zmm0
         addq $$8, $0
         cmpq $2, $0
         jl 1b
         2:
         vextractf64x4 $$1, %zmm0, %ymm1
         vaddpd %ymm1, %ymm0, %ymm0
         vextractf128 $$1, %ymm0, %xmm1
         vaddpd %xmm1, %xmm0, %xmm0
         vunpckhpd %xmm0, %xmm0, %xmm1
         vaddsd %xmm1, %xmm0, %xmm0
         vmovsd %xmm0, ($4)
         vzeroupper"
            : "=&r"(idx)
            : "r"(src), "r"(vec_limit), "r"(m_ptr), "r"(out_ptr), "r"(wide)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    out_val
  end

  @[TargetFeature("+avx512f,+avx512dq,+fma")]
  def self.sum_centered_sq_f32_avx512_fma_k8(src : Pointer(Float32), len : Int32, mean : Float64) : Float64
    vec_limit = (len & ~7).to_i64
    return 0.0_f64 if vec_limit == 0
    m = mean
    m_ptr = pointerof(m)
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    idx = 0_i64
    wide = len >= 64 ? (len & ~63).to_i64 : 0_i64
    asm("xorq $0, $0
         vxorpd %zmm0, %zmm0, %zmm0
         vbroadcastsd ($3), %zmm2
         testq $5, $5
         jz 3f
         vxorpd %xmm3, %xmm3, %xmm3
         vxorpd %xmm4, %xmm4, %xmm4
         vxorpd %xmm5, %xmm5, %xmm5
         vxorpd %xmm6, %xmm6, %xmm6
         vxorpd %xmm7, %xmm7, %xmm7
         vxorpd %xmm8, %xmm8, %xmm8
         vxorpd %xmm9, %xmm9, %xmm9
         4:
         vmovups ($1, $0, 4), %ymm1
         vcvtps2pd %ymm1, %zmm1
         vsubpd %zmm2, %zmm1, %zmm1
         vfmadd231pd %zmm1, %zmm1, %zmm0
         vmovups 32($1, $0, 4), %ymm1
         vcvtps2pd %ymm1, %zmm1
         vsubpd %zmm2, %zmm1, %zmm1
         vfmadd231pd %zmm1, %zmm1, %zmm3
         vmovups 64($1, $0, 4), %ymm1
         vcvtps2pd %ymm1, %zmm1
         vsubpd %zmm2, %zmm1, %zmm1
         vfmadd231pd %zmm1, %zmm1, %zmm4
         vmovups 96($1, $0, 4), %ymm1
         vcvtps2pd %ymm1, %zmm1
         vsubpd %zmm2, %zmm1, %zmm1
         vfmadd231pd %zmm1, %zmm1, %zmm5
         vmovups 128($1, $0, 4), %ymm1
         vcvtps2pd %ymm1, %zmm1
         vsubpd %zmm2, %zmm1, %zmm1
         vfmadd231pd %zmm1, %zmm1, %zmm6
         vmovups 160($1, $0, 4), %ymm1
         vcvtps2pd %ymm1, %zmm1
         vsubpd %zmm2, %zmm1, %zmm1
         vfmadd231pd %zmm1, %zmm1, %zmm7
         vmovups 192($1, $0, 4), %ymm1
         vcvtps2pd %ymm1, %zmm1
         vsubpd %zmm2, %zmm1, %zmm1
         vfmadd231pd %zmm1, %zmm1, %zmm8
         vmovups 224($1, $0, 4), %ymm1
         vcvtps2pd %ymm1, %zmm1
         vsubpd %zmm2, %zmm1, %zmm1
         vfmadd231pd %zmm1, %zmm1, %zmm9
         addq $$64, $0
         cmpq $5, $0
         jl 4b
         vaddpd %zmm6, %zmm0, %zmm0
         vaddpd %zmm7, %zmm3, %zmm3
         vaddpd %zmm8, %zmm4, %zmm4
         vaddpd %zmm9, %zmm5, %zmm5
         vaddpd %zmm4, %zmm0, %zmm0
         vaddpd %zmm5, %zmm3, %zmm3
         vaddpd %zmm3, %zmm0, %zmm0
         cmpq $2, $0
         jge 2f
         3:
         1:
         vmovups ($1, $0, 4), %ymm1
         vcvtps2pd %ymm1, %zmm1
         vsubpd %zmm2, %zmm1, %zmm1
         vfmadd231pd %zmm1, %zmm1, %zmm0
         addq $$8, $0
         cmpq $2, $0
         jl 1b
         2:
         vextractf64x4 $$1, %zmm0, %ymm1
         vaddpd %ymm1, %ymm0, %ymm0
         vextractf128 $$1, %ymm0, %xmm1
         vaddpd %xmm1, %xmm0, %xmm0
         vunpckhpd %xmm0, %xmm0, %xmm1
         vaddsd %xmm1, %xmm0, %xmm0
         vmovsd %xmm0, ($4)
         vzeroupper"
            : "=&r"(idx)
            : "r"(src), "r"(vec_limit), "r"(m_ptr), "r"(out_ptr), "r"(wide)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    out_val
  end

  @[TargetFeature("+avx512f,+avx512dq,+fma")]
  def self.sum_centered_sq_f64_avx512_fma_k4(src : Pointer(Float64), len : Int32, mean : Float64) : Float64
    vec_limit = (len & ~7).to_i64
    return 0.0_f64 if vec_limit == 0
    m = mean
    m_ptr = pointerof(m)
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    idx = 0_i64
    wide = len >= 32 ? (len & ~31).to_i64 : 0_i64
    asm("xorq $0, $0
         vxorpd %zmm0, %zmm0, %zmm0
         vbroadcastsd ($3), %zmm2
         testq $5, $5
         jz 3f
         vxorpd %xmm3, %xmm3, %xmm3
         vxorpd %xmm4, %xmm4, %xmm4
         vxorpd %xmm5, %xmm5, %xmm5
         4:
         vmovupd ($1, $0, 8), %zmm1
         vsubpd %zmm2, %zmm1, %zmm1
         vfmadd231pd %zmm1, %zmm1, %zmm0
         vmovupd 64($1, $0, 8), %zmm1
         vsubpd %zmm2, %zmm1, %zmm1
         vfmadd231pd %zmm1, %zmm1, %zmm3
         vmovupd 128($1, $0, 8), %zmm1
         vsubpd %zmm2, %zmm1, %zmm1
         vfmadd231pd %zmm1, %zmm1, %zmm4
         vmovupd 192($1, $0, 8), %zmm1
         vsubpd %zmm2, %zmm1, %zmm1
         vfmadd231pd %zmm1, %zmm1, %zmm5
         addq $$32, $0
         cmpq $5, $0
         jl 4b
         vaddpd %zmm4, %zmm0, %zmm0
         vaddpd %zmm5, %zmm3, %zmm3
         vaddpd %zmm3, %zmm0, %zmm0
         cmpq $2, $0
         jge 2f
         3:
         1:
         vmovupd ($1, $0, 8), %zmm1
         vsubpd %zmm2, %zmm1, %zmm1
         vfmadd231pd %zmm1, %zmm1, %zmm0
         addq $$8, $0
         cmpq $2, $0
         jl 1b
         2:
         vextractf64x4 $$1, %zmm0, %ymm1
         vaddpd %ymm1, %ymm0, %ymm0
         vextractf128 $$1, %ymm0, %xmm1
         vaddpd %xmm1, %xmm0, %xmm0
         vunpckhpd %xmm0, %xmm0, %xmm1
         vaddsd %xmm1, %xmm0, %xmm0
         vmovsd %xmm0, ($4)
         vzeroupper"
            : "=&r"(idx)
            : "r"(src), "r"(vec_limit), "r"(m_ptr), "r"(out_ptr), "r"(wide)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    out_val
  end

  @[TargetFeature("+avx512f,+avx512dq,+fma")]
  def self.sum_centered_sq_f64_avx512_fma_k8(src : Pointer(Float64), len : Int32, mean : Float64) : Float64
    vec_limit = (len & ~7).to_i64
    return 0.0_f64 if vec_limit == 0
    m = mean
    m_ptr = pointerof(m)
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    idx = 0_i64
    wide = len >= 64 ? (len & ~63).to_i64 : 0_i64
    asm("xorq $0, $0
         vxorpd %zmm0, %zmm0, %zmm0
         vbroadcastsd ($3), %zmm2
         testq $5, $5
         jz 3f
         vxorpd %xmm3, %xmm3, %xmm3
         vxorpd %xmm4, %xmm4, %xmm4
         vxorpd %xmm5, %xmm5, %xmm5
         vxorpd %xmm6, %xmm6, %xmm6
         vxorpd %xmm7, %xmm7, %xmm7
         vxorpd %xmm8, %xmm8, %xmm8
         vxorpd %xmm9, %xmm9, %xmm9
         4:
         vmovupd ($1, $0, 8), %zmm1
         vsubpd %zmm2, %zmm1, %zmm1
         vfmadd231pd %zmm1, %zmm1, %zmm0
         vmovupd 64($1, $0, 8), %zmm1
         vsubpd %zmm2, %zmm1, %zmm1
         vfmadd231pd %zmm1, %zmm1, %zmm3
         vmovupd 128($1, $0, 8), %zmm1
         vsubpd %zmm2, %zmm1, %zmm1
         vfmadd231pd %zmm1, %zmm1, %zmm4
         vmovupd 192($1, $0, 8), %zmm1
         vsubpd %zmm2, %zmm1, %zmm1
         vfmadd231pd %zmm1, %zmm1, %zmm5
         vmovupd 256($1, $0, 8), %zmm1
         vsubpd %zmm2, %zmm1, %zmm1
         vfmadd231pd %zmm1, %zmm1, %zmm6
         vmovupd 320($1, $0, 8), %zmm1
         vsubpd %zmm2, %zmm1, %zmm1
         vfmadd231pd %zmm1, %zmm1, %zmm7
         vmovupd 384($1, $0, 8), %zmm1
         vsubpd %zmm2, %zmm1, %zmm1
         vfmadd231pd %zmm1, %zmm1, %zmm8
         vmovupd 448($1, $0, 8), %zmm1
         vsubpd %zmm2, %zmm1, %zmm1
         vfmadd231pd %zmm1, %zmm1, %zmm9
         addq $$64, $0
         cmpq $5, $0
         jl 4b
         vaddpd %zmm6, %zmm0, %zmm0
         vaddpd %zmm7, %zmm3, %zmm3
         vaddpd %zmm8, %zmm4, %zmm4
         vaddpd %zmm9, %zmm5, %zmm5
         vaddpd %zmm4, %zmm0, %zmm0
         vaddpd %zmm5, %zmm3, %zmm3
         vaddpd %zmm3, %zmm0, %zmm0
         cmpq $2, $0
         jge 2f
         3:
         1:
         vmovupd ($1, $0, 8), %zmm1
         vsubpd %zmm2, %zmm1, %zmm1
         vfmadd231pd %zmm1, %zmm1, %zmm0
         addq $$8, $0
         cmpq $2, $0
         jl 1b
         2:
         vextractf64x4 $$1, %zmm0, %ymm1
         vaddpd %ymm1, %ymm0, %ymm0
         vextractf128 $$1, %ymm0, %xmm1
         vaddpd %xmm1, %xmm0, %xmm0
         vunpckhpd %xmm0, %xmm0, %xmm1
         vaddsd %xmm1, %xmm0, %xmm0
         vmovsd %xmm0, ($4)
         vzeroupper"
            : "=&r"(idx)
            : "r"(src), "r"(vec_limit), "r"(m_ptr), "r"(out_ptr), "r"(wide)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    out_val
  end

  @[TargetFeature("+avx2")]
  def self.sum_f32_avx2_k4(src : Pointer(Float32), len : Int32) : Float64
    vec_limit = (len & ~3).to_i64
    return 0.0_f64 if vec_limit == 0
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    idx = 0_i64
    wide = len >= 16 ? (len & ~15).to_i64 : 0_i64
    asm("xorq $0, $0
         vxorpd %ymm0, %ymm0, %ymm0
         testq $4, $4
         jz 3f
         vxorpd %xmm3, %xmm3, %xmm3
         vxorpd %xmm4, %xmm4, %xmm4
         vxorpd %xmm5, %xmm5, %xmm5
         4:
         vmovups ($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vaddpd %ymm1, %ymm0, %ymm0
         vmovups 16($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vaddpd %ymm1, %ymm3, %ymm3
         vmovups 32($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vaddpd %ymm1, %ymm4, %ymm4
         vmovups 48($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vaddpd %ymm1, %ymm5, %ymm5
         addq $$16, $0
         cmpq $4, $0
         jl 4b
         vaddpd %ymm4, %ymm0, %ymm0
         vaddpd %ymm5, %ymm3, %ymm3
         vaddpd %ymm3, %ymm0, %ymm0
         cmpq $2, $0
         jge 2f
         3:
         1:
         vmovups ($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vaddpd %ymm1, %ymm0, %ymm0
         addq $$4, $0
         cmpq $2, $0
         jl 1b
         2:
         vextractf128 $$1, %ymm0, %xmm1
         vaddpd %xmm1, %xmm0, %xmm0
         vunpckhpd %xmm0, %xmm0, %xmm1
         vaddsd %xmm1, %xmm0, %xmm0
         vmovsd %xmm0, ($3)
         vzeroupper"
            : "=&r"(idx)
            : "r"(src), "r"(vec_limit), "r"(out_ptr), "r"(wide)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    out_val
  end

  @[TargetFeature("+avx2")]
  def self.sum_f32_avx2_k8(src : Pointer(Float32), len : Int32) : Float64
    vec_limit = (len & ~3).to_i64
    return 0.0_f64 if vec_limit == 0
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    idx = 0_i64
    wide = len >= 32 ? (len & ~31).to_i64 : 0_i64
    asm("xorq $0, $0
         vxorpd %ymm0, %ymm0, %ymm0
         testq $4, $4
         jz 3f
         vxorpd %xmm3, %xmm3, %xmm3
         vxorpd %xmm4, %xmm4, %xmm4
         vxorpd %xmm5, %xmm5, %xmm5
         vxorpd %xmm6, %xmm6, %xmm6
         vxorpd %xmm7, %xmm7, %xmm7
         vxorpd %xmm8, %xmm8, %xmm8
         vxorpd %xmm9, %xmm9, %xmm9
         4:
         vmovups ($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vaddpd %ymm1, %ymm0, %ymm0
         vmovups 16($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vaddpd %ymm1, %ymm3, %ymm3
         vmovups 32($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vaddpd %ymm1, %ymm4, %ymm4
         vmovups 48($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vaddpd %ymm1, %ymm5, %ymm5
         vmovups 64($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vaddpd %ymm1, %ymm6, %ymm6
         vmovups 80($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vaddpd %ymm1, %ymm7, %ymm7
         vmovups 96($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vaddpd %ymm1, %ymm8, %ymm8
         vmovups 112($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vaddpd %ymm1, %ymm9, %ymm9
         addq $$32, $0
         cmpq $4, $0
         jl 4b
         vaddpd %ymm6, %ymm0, %ymm0
         vaddpd %ymm7, %ymm3, %ymm3
         vaddpd %ymm8, %ymm4, %ymm4
         vaddpd %ymm9, %ymm5, %ymm5
         vaddpd %ymm4, %ymm0, %ymm0
         vaddpd %ymm5, %ymm3, %ymm3
         vaddpd %ymm3, %ymm0, %ymm0
         cmpq $2, $0
         jge 2f
         3:
         1:
         vmovups ($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vaddpd %ymm1, %ymm0, %ymm0
         addq $$4, $0
         cmpq $2, $0
         jl 1b
         2:
         vextractf128 $$1, %ymm0, %xmm1
         vaddpd %xmm1, %xmm0, %xmm0
         vunpckhpd %xmm0, %xmm0, %xmm1
         vaddsd %xmm1, %xmm0, %xmm0
         vmovsd %xmm0, ($3)
         vzeroupper"
            : "=&r"(idx)
            : "r"(src), "r"(vec_limit), "r"(out_ptr), "r"(wide)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    out_val
  end

  @[TargetFeature("+avx2")]
  def self.sum_f64_avx2_k4(src : Pointer(Float64), len : Int32) : Float64
    vec_limit = (len & ~3).to_i64
    return 0.0_f64 if vec_limit == 0
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    idx = 0_i64
    wide = len >= 16 ? (len & ~15).to_i64 : 0_i64
    asm("xorq $0, $0
         vxorpd %ymm0, %ymm0, %ymm0
         testq $4, $4
         jz 3f
         vxorpd %xmm3, %xmm3, %xmm3
         vxorpd %xmm4, %xmm4, %xmm4
         vxorpd %xmm5, %xmm5, %xmm5
         4:
         vaddpd ($1, $0, 8), %ymm0, %ymm0
         vaddpd 32($1, $0, 8), %ymm3, %ymm3
         vaddpd 64($1, $0, 8), %ymm4, %ymm4
         vaddpd 96($1, $0, 8), %ymm5, %ymm5
         addq $$16, $0
         cmpq $4, $0
         jl 4b
         vaddpd %ymm4, %ymm0, %ymm0
         vaddpd %ymm5, %ymm3, %ymm3
         vaddpd %ymm3, %ymm0, %ymm0
         cmpq $2, $0
         jge 2f
         3:
         1:
         vaddpd ($1, $0, 8), %ymm0, %ymm0
         addq $$4, $0
         cmpq $2, $0
         jl 1b
         2:
         vextractf128 $$1, %ymm0, %xmm1
         vaddpd %xmm1, %xmm0, %xmm0
         vunpckhpd %xmm0, %xmm0, %xmm1
         vaddsd %xmm1, %xmm0, %xmm0
         vmovsd %xmm0, ($3)
         vzeroupper"
            : "=&r"(idx)
            : "r"(src), "r"(vec_limit), "r"(out_ptr), "r"(wide)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    out_val
  end

  @[TargetFeature("+avx2")]
  def self.sum_f64_avx2_k8(src : Pointer(Float64), len : Int32) : Float64
    vec_limit = (len & ~3).to_i64
    return 0.0_f64 if vec_limit == 0
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    idx = 0_i64
    wide = len >= 32 ? (len & ~31).to_i64 : 0_i64
    asm("xorq $0, $0
         vxorpd %ymm0, %ymm0, %ymm0
         testq $4, $4
         jz 3f
         vxorpd %xmm3, %xmm3, %xmm3
         vxorpd %xmm4, %xmm4, %xmm4
         vxorpd %xmm5, %xmm5, %xmm5
         vxorpd %xmm6, %xmm6, %xmm6
         vxorpd %xmm7, %xmm7, %xmm7
         vxorpd %xmm8, %xmm8, %xmm8
         vxorpd %xmm9, %xmm9, %xmm9
         4:
         vaddpd ($1, $0, 8), %ymm0, %ymm0
         vaddpd 32($1, $0, 8), %ymm3, %ymm3
         vaddpd 64($1, $0, 8), %ymm4, %ymm4
         vaddpd 96($1, $0, 8), %ymm5, %ymm5
         vaddpd 128($1, $0, 8), %ymm6, %ymm6
         vaddpd 160($1, $0, 8), %ymm7, %ymm7
         vaddpd 192($1, $0, 8), %ymm8, %ymm8
         vaddpd 224($1, $0, 8), %ymm9, %ymm9
         addq $$32, $0
         cmpq $4, $0
         jl 4b
         vaddpd %ymm6, %ymm0, %ymm0
         vaddpd %ymm7, %ymm3, %ymm3
         vaddpd %ymm8, %ymm4, %ymm4
         vaddpd %ymm9, %ymm5, %ymm5
         vaddpd %ymm4, %ymm0, %ymm0
         vaddpd %ymm5, %ymm3, %ymm3
         vaddpd %ymm3, %ymm0, %ymm0
         cmpq $2, $0
         jge 2f
         3:
         1:
         vaddpd ($1, $0, 8), %ymm0, %ymm0
         addq $$4, $0
         cmpq $2, $0
         jl 1b
         2:
         vextractf128 $$1, %ymm0, %xmm1
         vaddpd %xmm1, %xmm0, %xmm0
         vunpckhpd %xmm0, %xmm0, %xmm1
         vaddsd %xmm1, %xmm0, %xmm0
         vmovsd %xmm0, ($3)
         vzeroupper"
            : "=&r"(idx)
            : "r"(src), "r"(vec_limit), "r"(out_ptr), "r"(wide)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    out_val
  end

  @[TargetFeature("+avx2,+fma")]
  def self.sum_sq_f32_avx2_fma_k4(src : Pointer(Float32), len : Int32) : Float64
    vec_limit = (len & ~3).to_i64
    return 0.0_f64 if vec_limit == 0
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    idx = 0_i64
    wide = len >= 16 ? (len & ~15).to_i64 : 0_i64
    asm("xorq $0, $0
         vxorpd %ymm0, %ymm0, %ymm0
         testq $4, $4
         jz 3f
         vxorpd %xmm3, %xmm3, %xmm3
         vxorpd %xmm4, %xmm4, %xmm4
         vxorpd %xmm5, %xmm5, %xmm5
         4:
         vmovups ($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vfmadd231pd %ymm1, %ymm1, %ymm0
         vmovups 16($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vfmadd231pd %ymm1, %ymm1, %ymm3
         vmovups 32($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vfmadd231pd %ymm1, %ymm1, %ymm4
         vmovups 48($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vfmadd231pd %ymm1, %ymm1, %ymm5
         addq $$16, $0
         cmpq $4, $0
         jl 4b
         vaddpd %ymm4, %ymm0, %ymm0
         vaddpd %ymm5, %ymm3, %ymm3
         vaddpd %ymm3, %ymm0, %ymm0
         cmpq $2, $0
         jge 2f
         3:
         1:
         vmovups ($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vfmadd231pd %ymm1, %ymm1, %ymm0
         addq $$4, $0
         cmpq $2, $0
         jl 1b
         2:
         vextractf128 $$1, %ymm0, %xmm1
         vaddpd %xmm1, %xmm0, %xmm0
         vunpckhpd %xmm0, %xmm0, %xmm1
         vaddsd %xmm1, %xmm0, %xmm0
         vmovsd %xmm0, ($3)
         vzeroupper"
            : "=&r"(idx)
            : "r"(src), "r"(vec_limit), "r"(out_ptr), "r"(wide)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    out_val
  end

  @[TargetFeature("+avx2,+fma")]
  def self.sum_sq_f32_avx2_fma_k8(src : Pointer(Float32), len : Int32) : Float64
    vec_limit = (len & ~3).to_i64
    return 0.0_f64 if vec_limit == 0
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    idx = 0_i64
    wide = len >= 32 ? (len & ~31).to_i64 : 0_i64
    asm("xorq $0, $0
         vxorpd %ymm0, %ymm0, %ymm0
         testq $4, $4
         jz 3f
         vxorpd %xmm3, %xmm3, %xmm3
         vxorpd %xmm4, %xmm4, %xmm4
         vxorpd %xmm5, %xmm5, %xmm5
         vxorpd %xmm6, %xmm6, %xmm6
         vxorpd %xmm7, %xmm7, %xmm7
         vxorpd %xmm8, %xmm8, %xmm8
         vxorpd %xmm9, %xmm9, %xmm9
         4:
         vmovups ($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vfmadd231pd %ymm1, %ymm1, %ymm0
         vmovups 16($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vfmadd231pd %ymm1, %ymm1, %ymm3
         vmovups 32($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vfmadd231pd %ymm1, %ymm1, %ymm4
         vmovups 48($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vfmadd231pd %ymm1, %ymm1, %ymm5
         vmovups 64($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vfmadd231pd %ymm1, %ymm1, %ymm6
         vmovups 80($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vfmadd231pd %ymm1, %ymm1, %ymm7
         vmovups 96($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vfmadd231pd %ymm1, %ymm1, %ymm8
         vmovups 112($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vfmadd231pd %ymm1, %ymm1, %ymm9
         addq $$32, $0
         cmpq $4, $0
         jl 4b
         vaddpd %ymm6, %ymm0, %ymm0
         vaddpd %ymm7, %ymm3, %ymm3
         vaddpd %ymm8, %ymm4, %ymm4
         vaddpd %ymm9, %ymm5, %ymm5
         vaddpd %ymm4, %ymm0, %ymm0
         vaddpd %ymm5, %ymm3, %ymm3
         vaddpd %ymm3, %ymm0, %ymm0
         cmpq $2, $0
         jge 2f
         3:
         1:
         vmovups ($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vfmadd231pd %ymm1, %ymm1, %ymm0
         addq $$4, $0
         cmpq $2, $0
         jl 1b
         2:
         vextractf128 $$1, %ymm0, %xmm1
         vaddpd %xmm1, %xmm0, %xmm0
         vunpckhpd %xmm0, %xmm0, %xmm1
         vaddsd %xmm1, %xmm0, %xmm0
         vmovsd %xmm0, ($3)
         vzeroupper"
            : "=&r"(idx)
            : "r"(src), "r"(vec_limit), "r"(out_ptr), "r"(wide)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    out_val
  end

  @[TargetFeature("+avx2")]
  def self.sum_sq_f32_avx2_k4(src : Pointer(Float32), len : Int32) : Float64
    vec_limit = (len & ~3).to_i64
    return 0.0_f64 if vec_limit == 0
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    idx = 0_i64
    wide = len >= 16 ? (len & ~15).to_i64 : 0_i64
    asm("xorq $0, $0
         vxorpd %ymm0, %ymm0, %ymm0
         testq $4, $4
         jz 3f
         vxorpd %xmm3, %xmm3, %xmm3
         vxorpd %xmm4, %xmm4, %xmm4
         vxorpd %xmm5, %xmm5, %xmm5
         4:
         vmovups ($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vmulpd %ymm1, %ymm1, %ymm1
         vaddpd %ymm1, %ymm0, %ymm0
         vmovups 16($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vmulpd %ymm1, %ymm1, %ymm1
         vaddpd %ymm1, %ymm3, %ymm3
         vmovups 32($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vmulpd %ymm1, %ymm1, %ymm1
         vaddpd %ymm1, %ymm4, %ymm4
         vmovups 48($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vmulpd %ymm1, %ymm1, %ymm1
         vaddpd %ymm1, %ymm5, %ymm5
         addq $$16, $0
         cmpq $4, $0
         jl 4b
         vaddpd %ymm4, %ymm0, %ymm0
         vaddpd %ymm5, %ymm3, %ymm3
         vaddpd %ymm3, %ymm0, %ymm0
         cmpq $2, $0
         jge 2f
         3:
         1:
         vmovups ($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vmulpd %ymm1, %ymm1, %ymm1
         vaddpd %ymm1, %ymm0, %ymm0
         addq $$4, $0
         cmpq $2, $0
         jl 1b
         2:
         vextractf128 $$1, %ymm0, %xmm1
         vaddpd %xmm1, %xmm0, %xmm0
         vunpckhpd %xmm0, %xmm0, %xmm1
         vaddsd %xmm1, %xmm0, %xmm0
         vmovsd %xmm0, ($3)
         vzeroupper"
            : "=&r"(idx)
            : "r"(src), "r"(vec_limit), "r"(out_ptr), "r"(wide)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    out_val
  end

  @[TargetFeature("+avx2")]
  def self.sum_sq_f32_avx2_k8(src : Pointer(Float32), len : Int32) : Float64
    vec_limit = (len & ~3).to_i64
    return 0.0_f64 if vec_limit == 0
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    idx = 0_i64
    wide = len >= 32 ? (len & ~31).to_i64 : 0_i64
    asm("xorq $0, $0
         vxorpd %ymm0, %ymm0, %ymm0
         testq $4, $4
         jz 3f
         vxorpd %xmm3, %xmm3, %xmm3
         vxorpd %xmm4, %xmm4, %xmm4
         vxorpd %xmm5, %xmm5, %xmm5
         vxorpd %xmm6, %xmm6, %xmm6
         vxorpd %xmm7, %xmm7, %xmm7
         vxorpd %xmm8, %xmm8, %xmm8
         vxorpd %xmm9, %xmm9, %xmm9
         4:
         vmovups ($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vmulpd %ymm1, %ymm1, %ymm1
         vaddpd %ymm1, %ymm0, %ymm0
         vmovups 16($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vmulpd %ymm1, %ymm1, %ymm1
         vaddpd %ymm1, %ymm3, %ymm3
         vmovups 32($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vmulpd %ymm1, %ymm1, %ymm1
         vaddpd %ymm1, %ymm4, %ymm4
         vmovups 48($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vmulpd %ymm1, %ymm1, %ymm1
         vaddpd %ymm1, %ymm5, %ymm5
         vmovups 64($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vmulpd %ymm1, %ymm1, %ymm1
         vaddpd %ymm1, %ymm6, %ymm6
         vmovups 80($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vmulpd %ymm1, %ymm1, %ymm1
         vaddpd %ymm1, %ymm7, %ymm7
         vmovups 96($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vmulpd %ymm1, %ymm1, %ymm1
         vaddpd %ymm1, %ymm8, %ymm8
         vmovups 112($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vmulpd %ymm1, %ymm1, %ymm1
         vaddpd %ymm1, %ymm9, %ymm9
         addq $$32, $0
         cmpq $4, $0
         jl 4b
         vaddpd %ymm6, %ymm0, %ymm0
         vaddpd %ymm7, %ymm3, %ymm3
         vaddpd %ymm8, %ymm4, %ymm4
         vaddpd %ymm9, %ymm5, %ymm5
         vaddpd %ymm4, %ymm0, %ymm0
         vaddpd %ymm5, %ymm3, %ymm3
         vaddpd %ymm3, %ymm0, %ymm0
         cmpq $2, $0
         jge 2f
         3:
         1:
         vmovups ($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vmulpd %ymm1, %ymm1, %ymm1
         vaddpd %ymm1, %ymm0, %ymm0
         addq $$4, $0
         cmpq $2, $0
         jl 1b
         2:
         vextractf128 $$1, %ymm0, %xmm1
         vaddpd %xmm1, %xmm0, %xmm0
         vunpckhpd %xmm0, %xmm0, %xmm1
         vaddsd %xmm1, %xmm0, %xmm0
         vmovsd %xmm0, ($3)
         vzeroupper"
            : "=&r"(idx)
            : "r"(src), "r"(vec_limit), "r"(out_ptr), "r"(wide)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    out_val
  end

  @[TargetFeature("+avx2,+fma")]
  def self.sum_sq_f64_avx2_fma_k4(src : Pointer(Float64), len : Int32) : Float64
    vec_limit = (len & ~3).to_i64
    return 0.0_f64 if vec_limit == 0
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    idx = 0_i64
    wide = len >= 16 ? (len & ~15).to_i64 : 0_i64
    asm("xorq $0, $0
         vxorpd %ymm0, %ymm0, %ymm0
         testq $4, $4
         jz 3f
         vxorpd %xmm3, %xmm3, %xmm3
         vxorpd %xmm4, %xmm4, %xmm4
         vxorpd %xmm5, %xmm5, %xmm5
         4:
         vmovupd ($1, $0, 8), %ymm1
         vfmadd231pd %ymm1, %ymm1, %ymm0
         vmovupd 32($1, $0, 8), %ymm1
         vfmadd231pd %ymm1, %ymm1, %ymm3
         vmovupd 64($1, $0, 8), %ymm1
         vfmadd231pd %ymm1, %ymm1, %ymm4
         vmovupd 96($1, $0, 8), %ymm1
         vfmadd231pd %ymm1, %ymm1, %ymm5
         addq $$16, $0
         cmpq $4, $0
         jl 4b
         vaddpd %ymm4, %ymm0, %ymm0
         vaddpd %ymm5, %ymm3, %ymm3
         vaddpd %ymm3, %ymm0, %ymm0
         cmpq $2, $0
         jge 2f
         3:
         1:
         vmovupd ($1, $0, 8), %ymm1
         vfmadd231pd %ymm1, %ymm1, %ymm0
         addq $$4, $0
         cmpq $2, $0
         jl 1b
         2:
         vextractf128 $$1, %ymm0, %xmm1
         vaddpd %xmm1, %xmm0, %xmm0
         vunpckhpd %xmm0, %xmm0, %xmm1
         vaddsd %xmm1, %xmm0, %xmm0
         vmovsd %xmm0, ($3)
         vzeroupper"
            : "=&r"(idx)
            : "r"(src), "r"(vec_limit), "r"(out_ptr), "r"(wide)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    out_val
  end

  @[TargetFeature("+avx2,+fma")]
  def self.sum_sq_f64_avx2_fma_k8(src : Pointer(Float64), len : Int32) : Float64
    vec_limit = (len & ~3).to_i64
    return 0.0_f64 if vec_limit == 0
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    idx = 0_i64
    wide = len >= 32 ? (len & ~31).to_i64 : 0_i64
    asm("xorq $0, $0
         vxorpd %ymm0, %ymm0, %ymm0
         testq $4, $4
         jz 3f
         vxorpd %xmm3, %xmm3, %xmm3
         vxorpd %xmm4, %xmm4, %xmm4
         vxorpd %xmm5, %xmm5, %xmm5
         vxorpd %xmm6, %xmm6, %xmm6
         vxorpd %xmm7, %xmm7, %xmm7
         vxorpd %xmm8, %xmm8, %xmm8
         vxorpd %xmm9, %xmm9, %xmm9
         4:
         vmovupd ($1, $0, 8), %ymm1
         vfmadd231pd %ymm1, %ymm1, %ymm0
         vmovupd 32($1, $0, 8), %ymm1
         vfmadd231pd %ymm1, %ymm1, %ymm3
         vmovupd 64($1, $0, 8), %ymm1
         vfmadd231pd %ymm1, %ymm1, %ymm4
         vmovupd 96($1, $0, 8), %ymm1
         vfmadd231pd %ymm1, %ymm1, %ymm5
         vmovupd 128($1, $0, 8), %ymm1
         vfmadd231pd %ymm1, %ymm1, %ymm6
         vmovupd 160($1, $0, 8), %ymm1
         vfmadd231pd %ymm1, %ymm1, %ymm7
         vmovupd 192($1, $0, 8), %ymm1
         vfmadd231pd %ymm1, %ymm1, %ymm8
         vmovupd 224($1, $0, 8), %ymm1
         vfmadd231pd %ymm1, %ymm1, %ymm9
         addq $$32, $0
         cmpq $4, $0
         jl 4b
         vaddpd %ymm6, %ymm0, %ymm0
         vaddpd %ymm7, %ymm3, %ymm3
         vaddpd %ymm8, %ymm4, %ymm4
         vaddpd %ymm9, %ymm5, %ymm5
         vaddpd %ymm4, %ymm0, %ymm0
         vaddpd %ymm5, %ymm3, %ymm3
         vaddpd %ymm3, %ymm0, %ymm0
         cmpq $2, $0
         jge 2f
         3:
         1:
         vmovupd ($1, $0, 8), %ymm1
         vfmadd231pd %ymm1, %ymm1, %ymm0
         addq $$4, $0
         cmpq $2, $0
         jl 1b
         2:
         vextractf128 $$1, %ymm0, %xmm1
         vaddpd %xmm1, %xmm0, %xmm0
         vunpckhpd %xmm0, %xmm0, %xmm1
         vaddsd %xmm1, %xmm0, %xmm0
         vmovsd %xmm0, ($3)
         vzeroupper"
            : "=&r"(idx)
            : "r"(src), "r"(vec_limit), "r"(out_ptr), "r"(wide)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    out_val
  end

  @[TargetFeature("+avx2")]
  def self.sum_sq_f64_avx2_k4(src : Pointer(Float64), len : Int32) : Float64
    vec_limit = (len & ~3).to_i64
    return 0.0_f64 if vec_limit == 0
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    idx = 0_i64
    wide = len >= 16 ? (len & ~15).to_i64 : 0_i64
    asm("xorq $0, $0
         vxorpd %ymm0, %ymm0, %ymm0
         testq $4, $4
         jz 3f
         vxorpd %xmm3, %xmm3, %xmm3
         vxorpd %xmm4, %xmm4, %xmm4
         vxorpd %xmm5, %xmm5, %xmm5
         4:
         vmovupd ($1, $0, 8), %ymm1
         vmulpd %ymm1, %ymm1, %ymm1
         vaddpd %ymm1, %ymm0, %ymm0
         vmovupd 32($1, $0, 8), %ymm1
         vmulpd %ymm1, %ymm1, %ymm1
         vaddpd %ymm1, %ymm3, %ymm3
         vmovupd 64($1, $0, 8), %ymm1
         vmulpd %ymm1, %ymm1, %ymm1
         vaddpd %ymm1, %ymm4, %ymm4
         vmovupd 96($1, $0, 8), %ymm1
         vmulpd %ymm1, %ymm1, %ymm1
         vaddpd %ymm1, %ymm5, %ymm5
         addq $$16, $0
         cmpq $4, $0
         jl 4b
         vaddpd %ymm4, %ymm0, %ymm0
         vaddpd %ymm5, %ymm3, %ymm3
         vaddpd %ymm3, %ymm0, %ymm0
         cmpq $2, $0
         jge 2f
         3:
         1:
         vmovupd ($1, $0, 8), %ymm1
         vmulpd %ymm1, %ymm1, %ymm1
         vaddpd %ymm1, %ymm0, %ymm0
         addq $$4, $0
         cmpq $2, $0
         jl 1b
         2:
         vextractf128 $$1, %ymm0, %xmm1
         vaddpd %xmm1, %xmm0, %xmm0
         vunpckhpd %xmm0, %xmm0, %xmm1
         vaddsd %xmm1, %xmm0, %xmm0
         vmovsd %xmm0, ($3)
         vzeroupper"
            : "=&r"(idx)
            : "r"(src), "r"(vec_limit), "r"(out_ptr), "r"(wide)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    out_val
  end

  @[TargetFeature("+avx2")]
  def self.sum_sq_f64_avx2_k8(src : Pointer(Float64), len : Int32) : Float64
    vec_limit = (len & ~3).to_i64
    return 0.0_f64 if vec_limit == 0
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    idx = 0_i64
    wide = len >= 32 ? (len & ~31).to_i64 : 0_i64
    asm("xorq $0, $0
         vxorpd %ymm0, %ymm0, %ymm0
         testq $4, $4
         jz 3f
         vxorpd %xmm3, %xmm3, %xmm3
         vxorpd %xmm4, %xmm4, %xmm4
         vxorpd %xmm5, %xmm5, %xmm5
         vxorpd %xmm6, %xmm6, %xmm6
         vxorpd %xmm7, %xmm7, %xmm7
         vxorpd %xmm8, %xmm8, %xmm8
         vxorpd %xmm9, %xmm9, %xmm9
         4:
         vmovupd ($1, $0, 8), %ymm1
         vmulpd %ymm1, %ymm1, %ymm1
         vaddpd %ymm1, %ymm0, %ymm0
         vmovupd 32($1, $0, 8), %ymm1
         vmulpd %ymm1, %ymm1, %ymm1
         vaddpd %ymm1, %ymm3, %ymm3
         vmovupd 64($1, $0, 8), %ymm1
         vmulpd %ymm1, %ymm1, %ymm1
         vaddpd %ymm1, %ymm4, %ymm4
         vmovupd 96($1, $0, 8), %ymm1
         vmulpd %ymm1, %ymm1, %ymm1
         vaddpd %ymm1, %ymm5, %ymm5
         vmovupd 128($1, $0, 8), %ymm1
         vmulpd %ymm1, %ymm1, %ymm1
         vaddpd %ymm1, %ymm6, %ymm6
         vmovupd 160($1, $0, 8), %ymm1
         vmulpd %ymm1, %ymm1, %ymm1
         vaddpd %ymm1, %ymm7, %ymm7
         vmovupd 192($1, $0, 8), %ymm1
         vmulpd %ymm1, %ymm1, %ymm1
         vaddpd %ymm1, %ymm8, %ymm8
         vmovupd 224($1, $0, 8), %ymm1
         vmulpd %ymm1, %ymm1, %ymm1
         vaddpd %ymm1, %ymm9, %ymm9
         addq $$32, $0
         cmpq $4, $0
         jl 4b
         vaddpd %ymm6, %ymm0, %ymm0
         vaddpd %ymm7, %ymm3, %ymm3
         vaddpd %ymm8, %ymm4, %ymm4
         vaddpd %ymm9, %ymm5, %ymm5
         vaddpd %ymm4, %ymm0, %ymm0
         vaddpd %ymm5, %ymm3, %ymm3
         vaddpd %ymm3, %ymm0, %ymm0
         cmpq $2, $0
         jge 2f
         3:
         1:
         vmovupd ($1, $0, 8), %ymm1
         vmulpd %ymm1, %ymm1, %ymm1
         vaddpd %ymm1, %ymm0, %ymm0
         addq $$4, $0
         cmpq $2, $0
         jl 1b
         2:
         vextractf128 $$1, %ymm0, %xmm1
         vaddpd %xmm1, %xmm0, %xmm0
         vunpckhpd %xmm0, %xmm0, %xmm1
         vaddsd %xmm1, %xmm0, %xmm0
         vmovsd %xmm0, ($3)
         vzeroupper"
            : "=&r"(idx)
            : "r"(src), "r"(vec_limit), "r"(out_ptr), "r"(wide)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    out_val
  end

  @[TargetFeature("+avx2,+fma")]
  def self.sum_centered_sq_f32_avx2_fma_k4(src : Pointer(Float32), len : Int32, mean : Float64) : Float64
    vec_limit = (len & ~3).to_i64
    return 0.0_f64 if vec_limit == 0
    m = mean
    m_ptr = pointerof(m)
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    idx = 0_i64
    wide = len >= 16 ? (len & ~15).to_i64 : 0_i64
    asm("xorq $0, $0
         vxorpd %ymm0, %ymm0, %ymm0
         vbroadcastsd ($3), %ymm2
         testq $5, $5
         jz 3f
         vxorpd %xmm3, %xmm3, %xmm3
         vxorpd %xmm4, %xmm4, %xmm4
         vxorpd %xmm5, %xmm5, %xmm5
         4:
         vmovups ($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vsubpd %ymm2, %ymm1, %ymm1
         vfmadd231pd %ymm1, %ymm1, %ymm0
         vmovups 16($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vsubpd %ymm2, %ymm1, %ymm1
         vfmadd231pd %ymm1, %ymm1, %ymm3
         vmovups 32($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vsubpd %ymm2, %ymm1, %ymm1
         vfmadd231pd %ymm1, %ymm1, %ymm4
         vmovups 48($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vsubpd %ymm2, %ymm1, %ymm1
         vfmadd231pd %ymm1, %ymm1, %ymm5
         addq $$16, $0
         cmpq $5, $0
         jl 4b
         vaddpd %ymm4, %ymm0, %ymm0
         vaddpd %ymm5, %ymm3, %ymm3
         vaddpd %ymm3, %ymm0, %ymm0
         cmpq $2, $0
         jge 2f
         3:
         1:
         vmovups ($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vsubpd %ymm2, %ymm1, %ymm1
         vfmadd231pd %ymm1, %ymm1, %ymm0
         addq $$4, $0
         cmpq $2, $0
         jl 1b
         2:
         vextractf128 $$1, %ymm0, %xmm1
         vaddpd %xmm1, %xmm0, %xmm0
         vunpckhpd %xmm0, %xmm0, %xmm1
         vaddsd %xmm1, %xmm0, %xmm0
         vmovsd %xmm0, ($4)
         vzeroupper"
            : "=&r"(idx)
            : "r"(src), "r"(vec_limit), "r"(m_ptr), "r"(out_ptr), "r"(wide)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    out_val
  end

  @[TargetFeature("+avx2,+fma")]
  def self.sum_centered_sq_f32_avx2_fma_k8(src : Pointer(Float32), len : Int32, mean : Float64) : Float64
    vec_limit = (len & ~3).to_i64
    return 0.0_f64 if vec_limit == 0
    m = mean
    m_ptr = pointerof(m)
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    idx = 0_i64
    wide = len >= 32 ? (len & ~31).to_i64 : 0_i64
    asm("xorq $0, $0
         vxorpd %ymm0, %ymm0, %ymm0
         vbroadcastsd ($3), %ymm2
         testq $5, $5
         jz 3f
         vxorpd %xmm3, %xmm3, %xmm3
         vxorpd %xmm4, %xmm4, %xmm4
         vxorpd %xmm5, %xmm5, %xmm5
         vxorpd %xmm6, %xmm6, %xmm6
         vxorpd %xmm7, %xmm7, %xmm7
         vxorpd %xmm8, %xmm8, %xmm8
         vxorpd %xmm9, %xmm9, %xmm9
         4:
         vmovups ($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vsubpd %ymm2, %ymm1, %ymm1
         vfmadd231pd %ymm1, %ymm1, %ymm0
         vmovups 16($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vsubpd %ymm2, %ymm1, %ymm1
         vfmadd231pd %ymm1, %ymm1, %ymm3
         vmovups 32($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vsubpd %ymm2, %ymm1, %ymm1
         vfmadd231pd %ymm1, %ymm1, %ymm4
         vmovups 48($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vsubpd %ymm2, %ymm1, %ymm1
         vfmadd231pd %ymm1, %ymm1, %ymm5
         vmovups 64($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vsubpd %ymm2, %ymm1, %ymm1
         vfmadd231pd %ymm1, %ymm1, %ymm6
         vmovups 80($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vsubpd %ymm2, %ymm1, %ymm1
         vfmadd231pd %ymm1, %ymm1, %ymm7
         vmovups 96($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vsubpd %ymm2, %ymm1, %ymm1
         vfmadd231pd %ymm1, %ymm1, %ymm8
         vmovups 112($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vsubpd %ymm2, %ymm1, %ymm1
         vfmadd231pd %ymm1, %ymm1, %ymm9
         addq $$32, $0
         cmpq $5, $0
         jl 4b
         vaddpd %ymm6, %ymm0, %ymm0
         vaddpd %ymm7, %ymm3, %ymm3
         vaddpd %ymm8, %ymm4, %ymm4
         vaddpd %ymm9, %ymm5, %ymm5
         vaddpd %ymm4, %ymm0, %ymm0
         vaddpd %ymm5, %ymm3, %ymm3
         vaddpd %ymm3, %ymm0, %ymm0
         cmpq $2, $0
         jge 2f
         3:
         1:
         vmovups ($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vsubpd %ymm2, %ymm1, %ymm1
         vfmadd231pd %ymm1, %ymm1, %ymm0
         addq $$4, $0
         cmpq $2, $0
         jl 1b
         2:
         vextractf128 $$1, %ymm0, %xmm1
         vaddpd %xmm1, %xmm0, %xmm0
         vunpckhpd %xmm0, %xmm0, %xmm1
         vaddsd %xmm1, %xmm0, %xmm0
         vmovsd %xmm0, ($4)
         vzeroupper"
            : "=&r"(idx)
            : "r"(src), "r"(vec_limit), "r"(m_ptr), "r"(out_ptr), "r"(wide)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    out_val
  end

  @[TargetFeature("+avx2")]
  def self.sum_centered_sq_f32_avx2_k4(src : Pointer(Float32), len : Int32, mean : Float64) : Float64
    vec_limit = (len & ~3).to_i64
    return 0.0_f64 if vec_limit == 0
    m = mean
    m_ptr = pointerof(m)
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    idx = 0_i64
    wide = len >= 16 ? (len & ~15).to_i64 : 0_i64
    asm("xorq $0, $0
         vxorpd %ymm0, %ymm0, %ymm0
         vbroadcastsd ($3), %ymm2
         testq $5, $5
         jz 3f
         vxorpd %xmm3, %xmm3, %xmm3
         vxorpd %xmm4, %xmm4, %xmm4
         vxorpd %xmm5, %xmm5, %xmm5
         4:
         vmovups ($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vsubpd %ymm2, %ymm1, %ymm1
         vmulpd %ymm1, %ymm1, %ymm1
         vaddpd %ymm1, %ymm0, %ymm0
         vmovups 16($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vsubpd %ymm2, %ymm1, %ymm1
         vmulpd %ymm1, %ymm1, %ymm1
         vaddpd %ymm1, %ymm3, %ymm3
         vmovups 32($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vsubpd %ymm2, %ymm1, %ymm1
         vmulpd %ymm1, %ymm1, %ymm1
         vaddpd %ymm1, %ymm4, %ymm4
         vmovups 48($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vsubpd %ymm2, %ymm1, %ymm1
         vmulpd %ymm1, %ymm1, %ymm1
         vaddpd %ymm1, %ymm5, %ymm5
         addq $$16, $0
         cmpq $5, $0
         jl 4b
         vaddpd %ymm4, %ymm0, %ymm0
         vaddpd %ymm5, %ymm3, %ymm3
         vaddpd %ymm3, %ymm0, %ymm0
         cmpq $2, $0
         jge 2f
         3:
         1:
         vmovups ($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vsubpd %ymm2, %ymm1, %ymm1
         vmulpd %ymm1, %ymm1, %ymm1
         vaddpd %ymm1, %ymm0, %ymm0
         addq $$4, $0
         cmpq $2, $0
         jl 1b
         2:
         vextractf128 $$1, %ymm0, %xmm1
         vaddpd %xmm1, %xmm0, %xmm0
         vunpckhpd %xmm0, %xmm0, %xmm1
         vaddsd %xmm1, %xmm0, %xmm0
         vmovsd %xmm0, ($4)
         vzeroupper"
            : "=&r"(idx)
            : "r"(src), "r"(vec_limit), "r"(m_ptr), "r"(out_ptr), "r"(wide)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    out_val
  end

  @[TargetFeature("+avx2")]
  def self.sum_centered_sq_f32_avx2_k8(src : Pointer(Float32), len : Int32, mean : Float64) : Float64
    vec_limit = (len & ~3).to_i64
    return 0.0_f64 if vec_limit == 0
    m = mean
    m_ptr = pointerof(m)
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    idx = 0_i64
    wide = len >= 32 ? (len & ~31).to_i64 : 0_i64
    asm("xorq $0, $0
         vxorpd %ymm0, %ymm0, %ymm0
         vbroadcastsd ($3), %ymm2
         testq $5, $5
         jz 3f
         vxorpd %xmm3, %xmm3, %xmm3
         vxorpd %xmm4, %xmm4, %xmm4
         vxorpd %xmm5, %xmm5, %xmm5
         vxorpd %xmm6, %xmm6, %xmm6
         vxorpd %xmm7, %xmm7, %xmm7
         vxorpd %xmm8, %xmm8, %xmm8
         vxorpd %xmm9, %xmm9, %xmm9
         4:
         vmovups ($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vsubpd %ymm2, %ymm1, %ymm1
         vmulpd %ymm1, %ymm1, %ymm1
         vaddpd %ymm1, %ymm0, %ymm0
         vmovups 16($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vsubpd %ymm2, %ymm1, %ymm1
         vmulpd %ymm1, %ymm1, %ymm1
         vaddpd %ymm1, %ymm3, %ymm3
         vmovups 32($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vsubpd %ymm2, %ymm1, %ymm1
         vmulpd %ymm1, %ymm1, %ymm1
         vaddpd %ymm1, %ymm4, %ymm4
         vmovups 48($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vsubpd %ymm2, %ymm1, %ymm1
         vmulpd %ymm1, %ymm1, %ymm1
         vaddpd %ymm1, %ymm5, %ymm5
         vmovups 64($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vsubpd %ymm2, %ymm1, %ymm1
         vmulpd %ymm1, %ymm1, %ymm1
         vaddpd %ymm1, %ymm6, %ymm6
         vmovups 80($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vsubpd %ymm2, %ymm1, %ymm1
         vmulpd %ymm1, %ymm1, %ymm1
         vaddpd %ymm1, %ymm7, %ymm7
         vmovups 96($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vsubpd %ymm2, %ymm1, %ymm1
         vmulpd %ymm1, %ymm1, %ymm1
         vaddpd %ymm1, %ymm8, %ymm8
         vmovups 112($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vsubpd %ymm2, %ymm1, %ymm1
         vmulpd %ymm1, %ymm1, %ymm1
         vaddpd %ymm1, %ymm9, %ymm9
         addq $$32, $0
         cmpq $5, $0
         jl 4b
         vaddpd %ymm6, %ymm0, %ymm0
         vaddpd %ymm7, %ymm3, %ymm3
         vaddpd %ymm8, %ymm4, %ymm4
         vaddpd %ymm9, %ymm5, %ymm5
         vaddpd %ymm4, %ymm0, %ymm0
         vaddpd %ymm5, %ymm3, %ymm3
         vaddpd %ymm3, %ymm0, %ymm0
         cmpq $2, $0
         jge 2f
         3:
         1:
         vmovups ($1, $0, 4), %xmm1
         vcvtps2pd %xmm1, %ymm1
         vsubpd %ymm2, %ymm1, %ymm1
         vmulpd %ymm1, %ymm1, %ymm1
         vaddpd %ymm1, %ymm0, %ymm0
         addq $$4, $0
         cmpq $2, $0
         jl 1b
         2:
         vextractf128 $$1, %ymm0, %xmm1
         vaddpd %xmm1, %xmm0, %xmm0
         vunpckhpd %xmm0, %xmm0, %xmm1
         vaddsd %xmm1, %xmm0, %xmm0
         vmovsd %xmm0, ($4)
         vzeroupper"
            : "=&r"(idx)
            : "r"(src), "r"(vec_limit), "r"(m_ptr), "r"(out_ptr), "r"(wide)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    out_val
  end

  @[TargetFeature("+avx2,+fma")]
  def self.sum_centered_sq_f64_avx2_fma_k4(src : Pointer(Float64), len : Int32, mean : Float64) : Float64
    vec_limit = (len & ~3).to_i64
    return 0.0_f64 if vec_limit == 0
    m = mean
    m_ptr = pointerof(m)
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    idx = 0_i64
    wide = len >= 16 ? (len & ~15).to_i64 : 0_i64
    asm("xorq $0, $0
         vxorpd %ymm0, %ymm0, %ymm0
         vbroadcastsd ($3), %ymm2
         testq $5, $5
         jz 3f
         vxorpd %xmm3, %xmm3, %xmm3
         vxorpd %xmm4, %xmm4, %xmm4
         vxorpd %xmm5, %xmm5, %xmm5
         4:
         vmovupd ($1, $0, 8), %ymm1
         vsubpd %ymm2, %ymm1, %ymm1
         vfmadd231pd %ymm1, %ymm1, %ymm0
         vmovupd 32($1, $0, 8), %ymm1
         vsubpd %ymm2, %ymm1, %ymm1
         vfmadd231pd %ymm1, %ymm1, %ymm3
         vmovupd 64($1, $0, 8), %ymm1
         vsubpd %ymm2, %ymm1, %ymm1
         vfmadd231pd %ymm1, %ymm1, %ymm4
         vmovupd 96($1, $0, 8), %ymm1
         vsubpd %ymm2, %ymm1, %ymm1
         vfmadd231pd %ymm1, %ymm1, %ymm5
         addq $$16, $0
         cmpq $5, $0
         jl 4b
         vaddpd %ymm4, %ymm0, %ymm0
         vaddpd %ymm5, %ymm3, %ymm3
         vaddpd %ymm3, %ymm0, %ymm0
         cmpq $2, $0
         jge 2f
         3:
         1:
         vmovupd ($1, $0, 8), %ymm1
         vsubpd %ymm2, %ymm1, %ymm1
         vfmadd231pd %ymm1, %ymm1, %ymm0
         addq $$4, $0
         cmpq $2, $0
         jl 1b
         2:
         vextractf128 $$1, %ymm0, %xmm1
         vaddpd %xmm1, %xmm0, %xmm0
         vunpckhpd %xmm0, %xmm0, %xmm1
         vaddsd %xmm1, %xmm0, %xmm0
         vmovsd %xmm0, ($4)
         vzeroupper"
            : "=&r"(idx)
            : "r"(src), "r"(vec_limit), "r"(m_ptr), "r"(out_ptr), "r"(wide)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    out_val
  end

  @[TargetFeature("+avx2,+fma")]
  def self.sum_centered_sq_f64_avx2_fma_k8(src : Pointer(Float64), len : Int32, mean : Float64) : Float64
    vec_limit = (len & ~3).to_i64
    return 0.0_f64 if vec_limit == 0
    m = mean
    m_ptr = pointerof(m)
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    idx = 0_i64
    wide = len >= 32 ? (len & ~31).to_i64 : 0_i64
    asm("xorq $0, $0
         vxorpd %ymm0, %ymm0, %ymm0
         vbroadcastsd ($3), %ymm2
         testq $5, $5
         jz 3f
         vxorpd %xmm3, %xmm3, %xmm3
         vxorpd %xmm4, %xmm4, %xmm4
         vxorpd %xmm5, %xmm5, %xmm5
         vxorpd %xmm6, %xmm6, %xmm6
         vxorpd %xmm7, %xmm7, %xmm7
         vxorpd %xmm8, %xmm8, %xmm8
         vxorpd %xmm9, %xmm9, %xmm9
         4:
         vmovupd ($1, $0, 8), %ymm1
         vsubpd %ymm2, %ymm1, %ymm1
         vfmadd231pd %ymm1, %ymm1, %ymm0
         vmovupd 32($1, $0, 8), %ymm1
         vsubpd %ymm2, %ymm1, %ymm1
         vfmadd231pd %ymm1, %ymm1, %ymm3
         vmovupd 64($1, $0, 8), %ymm1
         vsubpd %ymm2, %ymm1, %ymm1
         vfmadd231pd %ymm1, %ymm1, %ymm4
         vmovupd 96($1, $0, 8), %ymm1
         vsubpd %ymm2, %ymm1, %ymm1
         vfmadd231pd %ymm1, %ymm1, %ymm5
         vmovupd 128($1, $0, 8), %ymm1
         vsubpd %ymm2, %ymm1, %ymm1
         vfmadd231pd %ymm1, %ymm1, %ymm6
         vmovupd 160($1, $0, 8), %ymm1
         vsubpd %ymm2, %ymm1, %ymm1
         vfmadd231pd %ymm1, %ymm1, %ymm7
         vmovupd 192($1, $0, 8), %ymm1
         vsubpd %ymm2, %ymm1, %ymm1
         vfmadd231pd %ymm1, %ymm1, %ymm8
         vmovupd 224($1, $0, 8), %ymm1
         vsubpd %ymm2, %ymm1, %ymm1
         vfmadd231pd %ymm1, %ymm1, %ymm9
         addq $$32, $0
         cmpq $5, $0
         jl 4b
         vaddpd %ymm6, %ymm0, %ymm0
         vaddpd %ymm7, %ymm3, %ymm3
         vaddpd %ymm8, %ymm4, %ymm4
         vaddpd %ymm9, %ymm5, %ymm5
         vaddpd %ymm4, %ymm0, %ymm0
         vaddpd %ymm5, %ymm3, %ymm3
         vaddpd %ymm3, %ymm0, %ymm0
         cmpq $2, $0
         jge 2f
         3:
         1:
         vmovupd ($1, $0, 8), %ymm1
         vsubpd %ymm2, %ymm1, %ymm1
         vfmadd231pd %ymm1, %ymm1, %ymm0
         addq $$4, $0
         cmpq $2, $0
         jl 1b
         2:
         vextractf128 $$1, %ymm0, %xmm1
         vaddpd %xmm1, %xmm0, %xmm0
         vunpckhpd %xmm0, %xmm0, %xmm1
         vaddsd %xmm1, %xmm0, %xmm0
         vmovsd %xmm0, ($4)
         vzeroupper"
            : "=&r"(idx)
            : "r"(src), "r"(vec_limit), "r"(m_ptr), "r"(out_ptr), "r"(wide)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    out_val
  end

  @[TargetFeature("+avx2")]
  def self.sum_centered_sq_f64_avx2_k4(src : Pointer(Float64), len : Int32, mean : Float64) : Float64
    vec_limit = (len & ~3).to_i64
    return 0.0_f64 if vec_limit == 0
    m = mean
    m_ptr = pointerof(m)
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    idx = 0_i64
    wide = len >= 16 ? (len & ~15).to_i64 : 0_i64
    asm("xorq $0, $0
         vxorpd %ymm0, %ymm0, %ymm0
         vbroadcastsd ($3), %ymm2
         testq $5, $5
         jz 3f
         vxorpd %xmm3, %xmm3, %xmm3
         vxorpd %xmm4, %xmm4, %xmm4
         vxorpd %xmm5, %xmm5, %xmm5
         4:
         vmovupd ($1, $0, 8), %ymm1
         vsubpd %ymm2, %ymm1, %ymm1
         vmulpd %ymm1, %ymm1, %ymm1
         vaddpd %ymm1, %ymm0, %ymm0
         vmovupd 32($1, $0, 8), %ymm1
         vsubpd %ymm2, %ymm1, %ymm1
         vmulpd %ymm1, %ymm1, %ymm1
         vaddpd %ymm1, %ymm3, %ymm3
         vmovupd 64($1, $0, 8), %ymm1
         vsubpd %ymm2, %ymm1, %ymm1
         vmulpd %ymm1, %ymm1, %ymm1
         vaddpd %ymm1, %ymm4, %ymm4
         vmovupd 96($1, $0, 8), %ymm1
         vsubpd %ymm2, %ymm1, %ymm1
         vmulpd %ymm1, %ymm1, %ymm1
         vaddpd %ymm1, %ymm5, %ymm5
         addq $$16, $0
         cmpq $5, $0
         jl 4b
         vaddpd %ymm4, %ymm0, %ymm0
         vaddpd %ymm5, %ymm3, %ymm3
         vaddpd %ymm3, %ymm0, %ymm0
         cmpq $2, $0
         jge 2f
         3:
         1:
         vmovupd ($1, $0, 8), %ymm1
         vsubpd %ymm2, %ymm1, %ymm1
         vmulpd %ymm1, %ymm1, %ymm1
         vaddpd %ymm1, %ymm0, %ymm0
         addq $$4, $0
         cmpq $2, $0
         jl 1b
         2:
         vextractf128 $$1, %ymm0, %xmm1
         vaddpd %xmm1, %xmm0, %xmm0
         vunpckhpd %xmm0, %xmm0, %xmm1
         vaddsd %xmm1, %xmm0, %xmm0
         vmovsd %xmm0, ($4)
         vzeroupper"
            : "=&r"(idx)
            : "r"(src), "r"(vec_limit), "r"(m_ptr), "r"(out_ptr), "r"(wide)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    out_val
  end

  @[TargetFeature("+avx2")]
  def self.sum_centered_sq_f64_avx2_k8(src : Pointer(Float64), len : Int32, mean : Float64) : Float64
    vec_limit = (len & ~3).to_i64
    return 0.0_f64 if vec_limit == 0
    m = mean
    m_ptr = pointerof(m)
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    idx = 0_i64
    wide = len >= 32 ? (len & ~31).to_i64 : 0_i64
    asm("xorq $0, $0
         vxorpd %ymm0, %ymm0, %ymm0
         vbroadcastsd ($3), %ymm2
         testq $5, $5
         jz 3f
         vxorpd %xmm3, %xmm3, %xmm3
         vxorpd %xmm4, %xmm4, %xmm4
         vxorpd %xmm5, %xmm5, %xmm5
         vxorpd %xmm6, %xmm6, %xmm6
         vxorpd %xmm7, %xmm7, %xmm7
         vxorpd %xmm8, %xmm8, %xmm8
         vxorpd %xmm9, %xmm9, %xmm9
         4:
         vmovupd ($1, $0, 8), %ymm1
         vsubpd %ymm2, %ymm1, %ymm1
         vmulpd %ymm1, %ymm1, %ymm1
         vaddpd %ymm1, %ymm0, %ymm0
         vmovupd 32($1, $0, 8), %ymm1
         vsubpd %ymm2, %ymm1, %ymm1
         vmulpd %ymm1, %ymm1, %ymm1
         vaddpd %ymm1, %ymm3, %ymm3
         vmovupd 64($1, $0, 8), %ymm1
         vsubpd %ymm2, %ymm1, %ymm1
         vmulpd %ymm1, %ymm1, %ymm1
         vaddpd %ymm1, %ymm4, %ymm4
         vmovupd 96($1, $0, 8), %ymm1
         vsubpd %ymm2, %ymm1, %ymm1
         vmulpd %ymm1, %ymm1, %ymm1
         vaddpd %ymm1, %ymm5, %ymm5
         vmovupd 128($1, $0, 8), %ymm1
         vsubpd %ymm2, %ymm1, %ymm1
         vmulpd %ymm1, %ymm1, %ymm1
         vaddpd %ymm1, %ymm6, %ymm6
         vmovupd 160($1, $0, 8), %ymm1
         vsubpd %ymm2, %ymm1, %ymm1
         vmulpd %ymm1, %ymm1, %ymm1
         vaddpd %ymm1, %ymm7, %ymm7
         vmovupd 192($1, $0, 8), %ymm1
         vsubpd %ymm2, %ymm1, %ymm1
         vmulpd %ymm1, %ymm1, %ymm1
         vaddpd %ymm1, %ymm8, %ymm8
         vmovupd 224($1, $0, 8), %ymm1
         vsubpd %ymm2, %ymm1, %ymm1
         vmulpd %ymm1, %ymm1, %ymm1
         vaddpd %ymm1, %ymm9, %ymm9
         addq $$32, $0
         cmpq $5, $0
         jl 4b
         vaddpd %ymm6, %ymm0, %ymm0
         vaddpd %ymm7, %ymm3, %ymm3
         vaddpd %ymm8, %ymm4, %ymm4
         vaddpd %ymm9, %ymm5, %ymm5
         vaddpd %ymm4, %ymm0, %ymm0
         vaddpd %ymm5, %ymm3, %ymm3
         vaddpd %ymm3, %ymm0, %ymm0
         cmpq $2, $0
         jge 2f
         3:
         1:
         vmovupd ($1, $0, 8), %ymm1
         vsubpd %ymm2, %ymm1, %ymm1
         vmulpd %ymm1, %ymm1, %ymm1
         vaddpd %ymm1, %ymm0, %ymm0
         addq $$4, $0
         cmpq $2, $0
         jl 1b
         2:
         vextractf128 $$1, %ymm0, %xmm1
         vaddpd %xmm1, %xmm0, %xmm0
         vunpckhpd %xmm0, %xmm0, %xmm1
         vaddsd %xmm1, %xmm0, %xmm0
         vmovsd %xmm0, ($4)
         vzeroupper"
            : "=&r"(idx)
            : "r"(src), "r"(vec_limit), "r"(m_ptr), "r"(out_ptr), "r"(wide)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    out_val
  end

  def self.sum_f32_sse2_k4(src : Pointer(Float32), len : Int32) : Float64
    vec_limit = (len & ~1).to_i64
    return 0.0_f64 if vec_limit == 0
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    idx = 0_i64
    wide = len >= 8 ? (len & ~7).to_i64 : 0_i64
    asm("xorq $0, $0
         xorpd %xmm0, %xmm0
         testq $4, $4
         jz 3f
         xorpd %xmm3, %xmm3
         xorpd %xmm4, %xmm4
         xorpd %xmm5, %xmm5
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

  def self.sum_f32_sse2_k8(src : Pointer(Float32), len : Int32) : Float64
    vec_limit = (len & ~1).to_i64
    return 0.0_f64 if vec_limit == 0
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    idx = 0_i64
    wide = len >= 16 ? (len & ~15).to_i64 : 0_i64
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
         movsd 32($1, $0, 4), %xmm1
         cvtps2pd %xmm1, %xmm1
         addpd %xmm1, %xmm6
         movsd 40($1, $0, 4), %xmm1
         cvtps2pd %xmm1, %xmm1
         addpd %xmm1, %xmm7
         movsd 48($1, $0, 4), %xmm1
         cvtps2pd %xmm1, %xmm1
         addpd %xmm1, %xmm8
         movsd 56($1, $0, 4), %xmm1
         cvtps2pd %xmm1, %xmm1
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
            : "xmm0", "xmm1", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "cc", "memory" : "volatile")
    out_val
  end

  def self.sum_f64_sse2_k4(src : Pointer(Float64), len : Int32) : Float64
    vec_limit = (len & ~1).to_i64
    return 0.0_f64 if vec_limit == 0
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    idx = 0_i64
    wide = len >= 8 ? (len & ~7).to_i64 : 0_i64
    asm("xorq $0, $0
         xorpd %xmm0, %xmm0
         testq $4, $4
         jz 3f
         xorpd %xmm3, %xmm3
         xorpd %xmm4, %xmm4
         xorpd %xmm5, %xmm5
         4:
         movupd ($1, $0, 8), %xmm1
         addpd %xmm1, %xmm0
         movupd 16($1, $0, 8), %xmm1
         addpd %xmm1, %xmm3
         movupd 32($1, $0, 8), %xmm1
         addpd %xmm1, %xmm4
         movupd 48($1, $0, 8), %xmm1
         addpd %xmm1, %xmm5
         addq $$8, $0
         cmpq $4, $0
         jl 4b
         addpd %xmm4, %xmm0
         addpd %xmm5, %xmm3
         addpd %xmm3, %xmm0
         cmpq $2, $0
         jge 2f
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
            : "xmm0", "xmm1", "xmm3", "xmm4", "xmm5", "cc", "memory" : "volatile")
    out_val
  end

  def self.sum_f64_sse2_k8(src : Pointer(Float64), len : Int32) : Float64
    vec_limit = (len & ~1).to_i64
    return 0.0_f64 if vec_limit == 0
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    idx = 0_i64
    wide = len >= 16 ? (len & ~15).to_i64 : 0_i64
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

  def self.sum_sq_f32_sse2_k4(src : Pointer(Float32), len : Int32) : Float64
    vec_limit = (len & ~1).to_i64
    return 0.0_f64 if vec_limit == 0
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    idx = 0_i64
    wide = len >= 8 ? (len & ~7).to_i64 : 0_i64
    asm("xorq $0, $0
         xorpd %xmm0, %xmm0
         testq $4, $4
         jz 3f
         xorpd %xmm3, %xmm3
         xorpd %xmm4, %xmm4
         xorpd %xmm5, %xmm5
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

  def self.sum_sq_f32_sse2_k8(src : Pointer(Float32), len : Int32) : Float64
    vec_limit = (len & ~1).to_i64
    return 0.0_f64 if vec_limit == 0
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    idx = 0_i64
    wide = len >= 16 ? (len & ~15).to_i64 : 0_i64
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
         movsd 32($1, $0, 4), %xmm1
         cvtps2pd %xmm1, %xmm1
         mulpd %xmm1, %xmm1
         addpd %xmm1, %xmm6
         movsd 40($1, $0, 4), %xmm1
         cvtps2pd %xmm1, %xmm1
         mulpd %xmm1, %xmm1
         addpd %xmm1, %xmm7
         movsd 48($1, $0, 4), %xmm1
         cvtps2pd %xmm1, %xmm1
         mulpd %xmm1, %xmm1
         addpd %xmm1, %xmm8
         movsd 56($1, $0, 4), %xmm1
         cvtps2pd %xmm1, %xmm1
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
            : "xmm0", "xmm1", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "cc", "memory" : "volatile")
    out_val
  end

  def self.sum_sq_f64_sse2_k4(src : Pointer(Float64), len : Int32) : Float64
    vec_limit = (len & ~1).to_i64
    return 0.0_f64 if vec_limit == 0
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    idx = 0_i64
    wide = len >= 8 ? (len & ~7).to_i64 : 0_i64
    asm("xorq $0, $0
         xorpd %xmm0, %xmm0
         testq $4, $4
         jz 3f
         xorpd %xmm3, %xmm3
         xorpd %xmm4, %xmm4
         xorpd %xmm5, %xmm5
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
         addq $$8, $0
         cmpq $4, $0
         jl 4b
         addpd %xmm4, %xmm0
         addpd %xmm5, %xmm3
         addpd %xmm3, %xmm0
         cmpq $2, $0
         jge 2f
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
            : "xmm0", "xmm1", "xmm3", "xmm4", "xmm5", "cc", "memory" : "volatile")
    out_val
  end

  def self.sum_sq_f64_sse2_k8(src : Pointer(Float64), len : Int32) : Float64
    vec_limit = (len & ~1).to_i64
    return 0.0_f64 if vec_limit == 0
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    idx = 0_i64
    wide = len >= 16 ? (len & ~15).to_i64 : 0_i64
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

  def self.sum_centered_sq_f32_sse2_k4(src : Pointer(Float32), len : Int32, mean : Float64) : Float64
    vec_limit = (len & ~1).to_i64
    return 0.0_f64 if vec_limit == 0
    m = mean
    m_ptr = pointerof(m)
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    idx = 0_i64
    wide = len >= 8 ? (len & ~7).to_i64 : 0_i64
    asm("xorq $0, $0
         xorpd %xmm0, %xmm0
         movsd ($3), %xmm2
         unpcklpd %xmm2, %xmm2
         testq $5, $5
         jz 3f
         xorpd %xmm3, %xmm3
         xorpd %xmm4, %xmm4
         xorpd %xmm5, %xmm5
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

  def self.sum_centered_sq_f32_sse2_k8(src : Pointer(Float32), len : Int32, mean : Float64) : Float64
    vec_limit = (len & ~1).to_i64
    return 0.0_f64 if vec_limit == 0
    m = mean
    m_ptr = pointerof(m)
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    idx = 0_i64
    wide = len >= 16 ? (len & ~15).to_i64 : 0_i64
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
         movsd 32($1, $0, 4), %xmm1
         cvtps2pd %xmm1, %xmm1
         subpd %xmm2, %xmm1
         mulpd %xmm1, %xmm1
         addpd %xmm1, %xmm6
         movsd 40($1, $0, 4), %xmm1
         cvtps2pd %xmm1, %xmm1
         subpd %xmm2, %xmm1
         mulpd %xmm1, %xmm1
         addpd %xmm1, %xmm7
         movsd 48($1, $0, 4), %xmm1
         cvtps2pd %xmm1, %xmm1
         subpd %xmm2, %xmm1
         mulpd %xmm1, %xmm1
         addpd %xmm1, %xmm8
         movsd 56($1, $0, 4), %xmm1
         cvtps2pd %xmm1, %xmm1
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
            : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "cc", "memory" : "volatile")
    out_val
  end

  def self.sum_centered_sq_f64_sse2_k4(src : Pointer(Float64), len : Int32, mean : Float64) : Float64
    vec_limit = (len & ~1).to_i64
    return 0.0_f64 if vec_limit == 0
    m = mean
    m_ptr = pointerof(m)
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    idx = 0_i64
    wide = len >= 8 ? (len & ~7).to_i64 : 0_i64
    asm("xorq $0, $0
         xorpd %xmm0, %xmm0
         movsd ($3), %xmm2
         unpcklpd %xmm2, %xmm2
         testq $5, $5
         jz 3f
         xorpd %xmm3, %xmm3
         xorpd %xmm4, %xmm4
         xorpd %xmm5, %xmm5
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
         addq $$8, $0
         cmpq $5, $0
         jl 4b
         addpd %xmm4, %xmm0
         addpd %xmm5, %xmm3
         addpd %xmm3, %xmm0
         cmpq $2, $0
         jge 2f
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
            : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "cc", "memory" : "volatile")
    out_val
  end

  def self.sum_centered_sq_f64_sse2_k8(src : Pointer(Float64), len : Int32, mean : Float64) : Float64
    vec_limit = (len & ~1).to_i64
    return 0.0_f64 if vec_limit == 0
    m = mean
    m_ptr = pointerof(m)
    out_val = 0.0_f64
    out_ptr = pointerof(out_val)
    idx = 0_i64
    wide = len >= 16 ? (len & ~15).to_i64 : 0_i64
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

end

module X86NormBench
  LENGTHS = [16, 32, 64, 128, 256, 512, 1024, 4096, 16384, 65536]
  SINK = [0.0]

  def self.time(iters : Int32, & : ->) : Float64
    best = Float64::MAX
    7.times do
      start = Time.instant
      iters.times { yield }
      best = Math.min(best, (Time.instant - start).total_nanoseconds / iters)
    end
    best
  end

  def self.check(label : String, n : Int32, got : Float64, want : Float64, mass : Float64) : Nil
    return if (got - want).abs <= 1e-12 * Math.max(1.0, mass)
    raise "#{label} at #{n}: got #{got}, the library kernel gave #{want}"
  end

  def self.fmt(ns : Float64) : String
    ns < 100 ? "%.2f" % ns : "%.0f" % ns
  end

  def self.run : Nil
    puts "features: #{SIMD::CPU.features}"
    puts "kernel n lib_ns k4 k8 (library time over the variant's)"
    mean = 0.37

    if SIMD::CPU.avx512?
      LENGTHS.each do |n|
        s = Slice(Float32).new(n) { |i| ((((i * 37 + 11) % 211) - 105) / 64.0).to_f32 }
        mass = 0.0
        s.each { |v| mass += (v.to_f64.abs + mean.abs) ** 2 }
        p = s.to_unsafe
        want = SIMD::X86::Norm.sum_f32_avx512(p, n)
        check("sum_f32_avx512_k4", n, SIMD::X86::Norm.sum_f32_avx512_k4(p, n), want, mass)
        check("sum_f32_avx512_k8", n, SIMD::X86::Norm.sum_f32_avx512_k8(p, n), want, mass)
        iters = ENV["NORM_QUICK"]? ? 1 : Math.max(3, 20_000_000 // n)
        libt = time(iters) { SINK[0] += SIMD::X86::Norm.sum_f32_avx512(p, n) }
        k4 = time(iters) { SINK[0] += SIMD::X86::Norm.sum_f32_avx512_k4(p, n) }
        k8 = time(iters) { SINK[0] += SIMD::X86::Norm.sum_f32_avx512_k8(p, n) }
        puts "sum_f32_avx512 #{n} #{fmt(libt)} #{(libt / k4).round(2)} #{(libt / k8).round(2)}"
      end
    end
    if SIMD::CPU.avx512?
      LENGTHS.each do |n|
        s = Slice(Float64).new(n) { |i| ((((i * 37 + 11) % 211) - 105) / 64.0).to_f64 }
        mass = 0.0
        s.each { |v| mass += (v.to_f64.abs + mean.abs) ** 2 }
        p = s.to_unsafe
        want = SIMD::X86::Norm.sum_f64_avx512(p, n)
        check("sum_f64_avx512_k4", n, SIMD::X86::Norm.sum_f64_avx512_k4(p, n), want, mass)
        check("sum_f64_avx512_k8", n, SIMD::X86::Norm.sum_f64_avx512_k8(p, n), want, mass)
        iters = ENV["NORM_QUICK"]? ? 1 : Math.max(3, 20_000_000 // n)
        libt = time(iters) { SINK[0] += SIMD::X86::Norm.sum_f64_avx512(p, n) }
        k4 = time(iters) { SINK[0] += SIMD::X86::Norm.sum_f64_avx512_k4(p, n) }
        k8 = time(iters) { SINK[0] += SIMD::X86::Norm.sum_f64_avx512_k8(p, n) }
        puts "sum_f64_avx512 #{n} #{fmt(libt)} #{(libt / k4).round(2)} #{(libt / k8).round(2)}"
      end
    end
    if SIMD::CPU.avx512? && SIMD::CPU.fma?
      LENGTHS.each do |n|
        s = Slice(Float32).new(n) { |i| ((((i * 37 + 11) % 211) - 105) / 64.0).to_f32 }
        mass = 0.0
        s.each { |v| mass += (v.to_f64.abs + mean.abs) ** 2 }
        p = s.to_unsafe
        want = SIMD::X86::Norm.sum_sq_f32_avx512_fma(p, n)
        check("sum_sq_f32_avx512_fma_k4", n, SIMD::X86::Norm.sum_sq_f32_avx512_fma_k4(p, n), want, mass)
        check("sum_sq_f32_avx512_fma_k8", n, SIMD::X86::Norm.sum_sq_f32_avx512_fma_k8(p, n), want, mass)
        iters = ENV["NORM_QUICK"]? ? 1 : Math.max(3, 20_000_000 // n)
        libt = time(iters) { SINK[0] += SIMD::X86::Norm.sum_sq_f32_avx512_fma(p, n) }
        k4 = time(iters) { SINK[0] += SIMD::X86::Norm.sum_sq_f32_avx512_fma_k4(p, n) }
        k8 = time(iters) { SINK[0] += SIMD::X86::Norm.sum_sq_f32_avx512_fma_k8(p, n) }
        puts "sum_sq_f32_avx512_fma #{n} #{fmt(libt)} #{(libt / k4).round(2)} #{(libt / k8).round(2)}"
      end
    end
    if SIMD::CPU.avx512? && SIMD::CPU.fma?
      LENGTHS.each do |n|
        s = Slice(Float64).new(n) { |i| ((((i * 37 + 11) % 211) - 105) / 64.0).to_f64 }
        mass = 0.0
        s.each { |v| mass += (v.to_f64.abs + mean.abs) ** 2 }
        p = s.to_unsafe
        want = SIMD::X86::Norm.sum_sq_f64_avx512_fma(p, n)
        check("sum_sq_f64_avx512_fma_k4", n, SIMD::X86::Norm.sum_sq_f64_avx512_fma_k4(p, n), want, mass)
        check("sum_sq_f64_avx512_fma_k8", n, SIMD::X86::Norm.sum_sq_f64_avx512_fma_k8(p, n), want, mass)
        iters = ENV["NORM_QUICK"]? ? 1 : Math.max(3, 20_000_000 // n)
        libt = time(iters) { SINK[0] += SIMD::X86::Norm.sum_sq_f64_avx512_fma(p, n) }
        k4 = time(iters) { SINK[0] += SIMD::X86::Norm.sum_sq_f64_avx512_fma_k4(p, n) }
        k8 = time(iters) { SINK[0] += SIMD::X86::Norm.sum_sq_f64_avx512_fma_k8(p, n) }
        puts "sum_sq_f64_avx512_fma #{n} #{fmt(libt)} #{(libt / k4).round(2)} #{(libt / k8).round(2)}"
      end
    end
    if SIMD::CPU.avx512? && SIMD::CPU.fma?
      LENGTHS.each do |n|
        s = Slice(Float32).new(n) { |i| ((((i * 37 + 11) % 211) - 105) / 64.0).to_f32 }
        mass = 0.0
        s.each { |v| mass += (v.to_f64.abs + mean.abs) ** 2 }
        p = s.to_unsafe
        want = SIMD::X86::Norm.sum_centered_sq_f32_avx512_fma(p, n, mean)
        check("sum_centered_sq_f32_avx512_fma_k4", n, SIMD::X86::Norm.sum_centered_sq_f32_avx512_fma_k4(p, n, mean), want, mass)
        check("sum_centered_sq_f32_avx512_fma_k8", n, SIMD::X86::Norm.sum_centered_sq_f32_avx512_fma_k8(p, n, mean), want, mass)
        iters = ENV["NORM_QUICK"]? ? 1 : Math.max(3, 20_000_000 // n)
        libt = time(iters) { SINK[0] += SIMD::X86::Norm.sum_centered_sq_f32_avx512_fma(p, n, mean) }
        k4 = time(iters) { SINK[0] += SIMD::X86::Norm.sum_centered_sq_f32_avx512_fma_k4(p, n, mean) }
        k8 = time(iters) { SINK[0] += SIMD::X86::Norm.sum_centered_sq_f32_avx512_fma_k8(p, n, mean) }
        puts "sum_centered_sq_f32_avx512_fma #{n} #{fmt(libt)} #{(libt / k4).round(2)} #{(libt / k8).round(2)}"
      end
    end
    if SIMD::CPU.avx512? && SIMD::CPU.fma?
      LENGTHS.each do |n|
        s = Slice(Float64).new(n) { |i| ((((i * 37 + 11) % 211) - 105) / 64.0).to_f64 }
        mass = 0.0
        s.each { |v| mass += (v.to_f64.abs + mean.abs) ** 2 }
        p = s.to_unsafe
        want = SIMD::X86::Norm.sum_centered_sq_f64_avx512_fma(p, n, mean)
        check("sum_centered_sq_f64_avx512_fma_k4", n, SIMD::X86::Norm.sum_centered_sq_f64_avx512_fma_k4(p, n, mean), want, mass)
        check("sum_centered_sq_f64_avx512_fma_k8", n, SIMD::X86::Norm.sum_centered_sq_f64_avx512_fma_k8(p, n, mean), want, mass)
        iters = ENV["NORM_QUICK"]? ? 1 : Math.max(3, 20_000_000 // n)
        libt = time(iters) { SINK[0] += SIMD::X86::Norm.sum_centered_sq_f64_avx512_fma(p, n, mean) }
        k4 = time(iters) { SINK[0] += SIMD::X86::Norm.sum_centered_sq_f64_avx512_fma_k4(p, n, mean) }
        k8 = time(iters) { SINK[0] += SIMD::X86::Norm.sum_centered_sq_f64_avx512_fma_k8(p, n, mean) }
        puts "sum_centered_sq_f64_avx512_fma #{n} #{fmt(libt)} #{(libt / k4).round(2)} #{(libt / k8).round(2)}"
      end
    end
    if SIMD::CPU.supported?(SIMD::Backend::AVX2)
      LENGTHS.each do |n|
        s = Slice(Float32).new(n) { |i| ((((i * 37 + 11) % 211) - 105) / 64.0).to_f32 }
        mass = 0.0
        s.each { |v| mass += (v.to_f64.abs + mean.abs) ** 2 }
        p = s.to_unsafe
        want = SIMD::X86::Norm.sum_f32_avx2(p, n)
        check("sum_f32_avx2_k4", n, SIMD::X86::Norm.sum_f32_avx2_k4(p, n), want, mass)
        check("sum_f32_avx2_k8", n, SIMD::X86::Norm.sum_f32_avx2_k8(p, n), want, mass)
        iters = ENV["NORM_QUICK"]? ? 1 : Math.max(3, 20_000_000 // n)
        libt = time(iters) { SINK[0] += SIMD::X86::Norm.sum_f32_avx2(p, n) }
        k4 = time(iters) { SINK[0] += SIMD::X86::Norm.sum_f32_avx2_k4(p, n) }
        k8 = time(iters) { SINK[0] += SIMD::X86::Norm.sum_f32_avx2_k8(p, n) }
        puts "sum_f32_avx2 #{n} #{fmt(libt)} #{(libt / k4).round(2)} #{(libt / k8).round(2)}"
      end
    end
    if SIMD::CPU.supported?(SIMD::Backend::AVX2)
      LENGTHS.each do |n|
        s = Slice(Float64).new(n) { |i| ((((i * 37 + 11) % 211) - 105) / 64.0).to_f64 }
        mass = 0.0
        s.each { |v| mass += (v.to_f64.abs + mean.abs) ** 2 }
        p = s.to_unsafe
        want = SIMD::X86::Norm.sum_f64_avx2(p, n)
        check("sum_f64_avx2_k4", n, SIMD::X86::Norm.sum_f64_avx2_k4(p, n), want, mass)
        check("sum_f64_avx2_k8", n, SIMD::X86::Norm.sum_f64_avx2_k8(p, n), want, mass)
        iters = ENV["NORM_QUICK"]? ? 1 : Math.max(3, 20_000_000 // n)
        libt = time(iters) { SINK[0] += SIMD::X86::Norm.sum_f64_avx2(p, n) }
        k4 = time(iters) { SINK[0] += SIMD::X86::Norm.sum_f64_avx2_k4(p, n) }
        k8 = time(iters) { SINK[0] += SIMD::X86::Norm.sum_f64_avx2_k8(p, n) }
        puts "sum_f64_avx2 #{n} #{fmt(libt)} #{(libt / k4).round(2)} #{(libt / k8).round(2)}"
      end
    end
    if SIMD::CPU.supported?(SIMD::Backend::AVX2) && SIMD::CPU.fma?
      LENGTHS.each do |n|
        s = Slice(Float32).new(n) { |i| ((((i * 37 + 11) % 211) - 105) / 64.0).to_f32 }
        mass = 0.0
        s.each { |v| mass += (v.to_f64.abs + mean.abs) ** 2 }
        p = s.to_unsafe
        want = SIMD::X86::Norm.sum_sq_f32_avx2_fma(p, n)
        check("sum_sq_f32_avx2_fma_k4", n, SIMD::X86::Norm.sum_sq_f32_avx2_fma_k4(p, n), want, mass)
        check("sum_sq_f32_avx2_fma_k8", n, SIMD::X86::Norm.sum_sq_f32_avx2_fma_k8(p, n), want, mass)
        iters = ENV["NORM_QUICK"]? ? 1 : Math.max(3, 20_000_000 // n)
        libt = time(iters) { SINK[0] += SIMD::X86::Norm.sum_sq_f32_avx2_fma(p, n) }
        k4 = time(iters) { SINK[0] += SIMD::X86::Norm.sum_sq_f32_avx2_fma_k4(p, n) }
        k8 = time(iters) { SINK[0] += SIMD::X86::Norm.sum_sq_f32_avx2_fma_k8(p, n) }
        puts "sum_sq_f32_avx2_fma #{n} #{fmt(libt)} #{(libt / k4).round(2)} #{(libt / k8).round(2)}"
      end
    end
    if SIMD::CPU.supported?(SIMD::Backend::AVX2)
      LENGTHS.each do |n|
        s = Slice(Float32).new(n) { |i| ((((i * 37 + 11) % 211) - 105) / 64.0).to_f32 }
        mass = 0.0
        s.each { |v| mass += (v.to_f64.abs + mean.abs) ** 2 }
        p = s.to_unsafe
        want = SIMD::X86::Norm.sum_sq_f32_avx2(p, n)
        check("sum_sq_f32_avx2_k4", n, SIMD::X86::Norm.sum_sq_f32_avx2_k4(p, n), want, mass)
        check("sum_sq_f32_avx2_k8", n, SIMD::X86::Norm.sum_sq_f32_avx2_k8(p, n), want, mass)
        iters = ENV["NORM_QUICK"]? ? 1 : Math.max(3, 20_000_000 // n)
        libt = time(iters) { SINK[0] += SIMD::X86::Norm.sum_sq_f32_avx2(p, n) }
        k4 = time(iters) { SINK[0] += SIMD::X86::Norm.sum_sq_f32_avx2_k4(p, n) }
        k8 = time(iters) { SINK[0] += SIMD::X86::Norm.sum_sq_f32_avx2_k8(p, n) }
        puts "sum_sq_f32_avx2 #{n} #{fmt(libt)} #{(libt / k4).round(2)} #{(libt / k8).round(2)}"
      end
    end
    if SIMD::CPU.supported?(SIMD::Backend::AVX2) && SIMD::CPU.fma?
      LENGTHS.each do |n|
        s = Slice(Float64).new(n) { |i| ((((i * 37 + 11) % 211) - 105) / 64.0).to_f64 }
        mass = 0.0
        s.each { |v| mass += (v.to_f64.abs + mean.abs) ** 2 }
        p = s.to_unsafe
        want = SIMD::X86::Norm.sum_sq_f64_avx2_fma(p, n)
        check("sum_sq_f64_avx2_fma_k4", n, SIMD::X86::Norm.sum_sq_f64_avx2_fma_k4(p, n), want, mass)
        check("sum_sq_f64_avx2_fma_k8", n, SIMD::X86::Norm.sum_sq_f64_avx2_fma_k8(p, n), want, mass)
        iters = ENV["NORM_QUICK"]? ? 1 : Math.max(3, 20_000_000 // n)
        libt = time(iters) { SINK[0] += SIMD::X86::Norm.sum_sq_f64_avx2_fma(p, n) }
        k4 = time(iters) { SINK[0] += SIMD::X86::Norm.sum_sq_f64_avx2_fma_k4(p, n) }
        k8 = time(iters) { SINK[0] += SIMD::X86::Norm.sum_sq_f64_avx2_fma_k8(p, n) }
        puts "sum_sq_f64_avx2_fma #{n} #{fmt(libt)} #{(libt / k4).round(2)} #{(libt / k8).round(2)}"
      end
    end
    if SIMD::CPU.supported?(SIMD::Backend::AVX2)
      LENGTHS.each do |n|
        s = Slice(Float64).new(n) { |i| ((((i * 37 + 11) % 211) - 105) / 64.0).to_f64 }
        mass = 0.0
        s.each { |v| mass += (v.to_f64.abs + mean.abs) ** 2 }
        p = s.to_unsafe
        want = SIMD::X86::Norm.sum_sq_f64_avx2(p, n)
        check("sum_sq_f64_avx2_k4", n, SIMD::X86::Norm.sum_sq_f64_avx2_k4(p, n), want, mass)
        check("sum_sq_f64_avx2_k8", n, SIMD::X86::Norm.sum_sq_f64_avx2_k8(p, n), want, mass)
        iters = ENV["NORM_QUICK"]? ? 1 : Math.max(3, 20_000_000 // n)
        libt = time(iters) { SINK[0] += SIMD::X86::Norm.sum_sq_f64_avx2(p, n) }
        k4 = time(iters) { SINK[0] += SIMD::X86::Norm.sum_sq_f64_avx2_k4(p, n) }
        k8 = time(iters) { SINK[0] += SIMD::X86::Norm.sum_sq_f64_avx2_k8(p, n) }
        puts "sum_sq_f64_avx2 #{n} #{fmt(libt)} #{(libt / k4).round(2)} #{(libt / k8).round(2)}"
      end
    end
    if SIMD::CPU.supported?(SIMD::Backend::AVX2) && SIMD::CPU.fma?
      LENGTHS.each do |n|
        s = Slice(Float32).new(n) { |i| ((((i * 37 + 11) % 211) - 105) / 64.0).to_f32 }
        mass = 0.0
        s.each { |v| mass += (v.to_f64.abs + mean.abs) ** 2 }
        p = s.to_unsafe
        want = SIMD::X86::Norm.sum_centered_sq_f32_avx2_fma(p, n, mean)
        check("sum_centered_sq_f32_avx2_fma_k4", n, SIMD::X86::Norm.sum_centered_sq_f32_avx2_fma_k4(p, n, mean), want, mass)
        check("sum_centered_sq_f32_avx2_fma_k8", n, SIMD::X86::Norm.sum_centered_sq_f32_avx2_fma_k8(p, n, mean), want, mass)
        iters = ENV["NORM_QUICK"]? ? 1 : Math.max(3, 20_000_000 // n)
        libt = time(iters) { SINK[0] += SIMD::X86::Norm.sum_centered_sq_f32_avx2_fma(p, n, mean) }
        k4 = time(iters) { SINK[0] += SIMD::X86::Norm.sum_centered_sq_f32_avx2_fma_k4(p, n, mean) }
        k8 = time(iters) { SINK[0] += SIMD::X86::Norm.sum_centered_sq_f32_avx2_fma_k8(p, n, mean) }
        puts "sum_centered_sq_f32_avx2_fma #{n} #{fmt(libt)} #{(libt / k4).round(2)} #{(libt / k8).round(2)}"
      end
    end
    if SIMD::CPU.supported?(SIMD::Backend::AVX2)
      LENGTHS.each do |n|
        s = Slice(Float32).new(n) { |i| ((((i * 37 + 11) % 211) - 105) / 64.0).to_f32 }
        mass = 0.0
        s.each { |v| mass += (v.to_f64.abs + mean.abs) ** 2 }
        p = s.to_unsafe
        want = SIMD::X86::Norm.sum_centered_sq_f32_avx2(p, n, mean)
        check("sum_centered_sq_f32_avx2_k4", n, SIMD::X86::Norm.sum_centered_sq_f32_avx2_k4(p, n, mean), want, mass)
        check("sum_centered_sq_f32_avx2_k8", n, SIMD::X86::Norm.sum_centered_sq_f32_avx2_k8(p, n, mean), want, mass)
        iters = ENV["NORM_QUICK"]? ? 1 : Math.max(3, 20_000_000 // n)
        libt = time(iters) { SINK[0] += SIMD::X86::Norm.sum_centered_sq_f32_avx2(p, n, mean) }
        k4 = time(iters) { SINK[0] += SIMD::X86::Norm.sum_centered_sq_f32_avx2_k4(p, n, mean) }
        k8 = time(iters) { SINK[0] += SIMD::X86::Norm.sum_centered_sq_f32_avx2_k8(p, n, mean) }
        puts "sum_centered_sq_f32_avx2 #{n} #{fmt(libt)} #{(libt / k4).round(2)} #{(libt / k8).round(2)}"
      end
    end
    if SIMD::CPU.supported?(SIMD::Backend::AVX2) && SIMD::CPU.fma?
      LENGTHS.each do |n|
        s = Slice(Float64).new(n) { |i| ((((i * 37 + 11) % 211) - 105) / 64.0).to_f64 }
        mass = 0.0
        s.each { |v| mass += (v.to_f64.abs + mean.abs) ** 2 }
        p = s.to_unsafe
        want = SIMD::X86::Norm.sum_centered_sq_f64_avx2_fma(p, n, mean)
        check("sum_centered_sq_f64_avx2_fma_k4", n, SIMD::X86::Norm.sum_centered_sq_f64_avx2_fma_k4(p, n, mean), want, mass)
        check("sum_centered_sq_f64_avx2_fma_k8", n, SIMD::X86::Norm.sum_centered_sq_f64_avx2_fma_k8(p, n, mean), want, mass)
        iters = ENV["NORM_QUICK"]? ? 1 : Math.max(3, 20_000_000 // n)
        libt = time(iters) { SINK[0] += SIMD::X86::Norm.sum_centered_sq_f64_avx2_fma(p, n, mean) }
        k4 = time(iters) { SINK[0] += SIMD::X86::Norm.sum_centered_sq_f64_avx2_fma_k4(p, n, mean) }
        k8 = time(iters) { SINK[0] += SIMD::X86::Norm.sum_centered_sq_f64_avx2_fma_k8(p, n, mean) }
        puts "sum_centered_sq_f64_avx2_fma #{n} #{fmt(libt)} #{(libt / k4).round(2)} #{(libt / k8).round(2)}"
      end
    end
    if SIMD::CPU.supported?(SIMD::Backend::AVX2)
      LENGTHS.each do |n|
        s = Slice(Float64).new(n) { |i| ((((i * 37 + 11) % 211) - 105) / 64.0).to_f64 }
        mass = 0.0
        s.each { |v| mass += (v.to_f64.abs + mean.abs) ** 2 }
        p = s.to_unsafe
        want = SIMD::X86::Norm.sum_centered_sq_f64_avx2(p, n, mean)
        check("sum_centered_sq_f64_avx2_k4", n, SIMD::X86::Norm.sum_centered_sq_f64_avx2_k4(p, n, mean), want, mass)
        check("sum_centered_sq_f64_avx2_k8", n, SIMD::X86::Norm.sum_centered_sq_f64_avx2_k8(p, n, mean), want, mass)
        iters = ENV["NORM_QUICK"]? ? 1 : Math.max(3, 20_000_000 // n)
        libt = time(iters) { SINK[0] += SIMD::X86::Norm.sum_centered_sq_f64_avx2(p, n, mean) }
        k4 = time(iters) { SINK[0] += SIMD::X86::Norm.sum_centered_sq_f64_avx2_k4(p, n, mean) }
        k8 = time(iters) { SINK[0] += SIMD::X86::Norm.sum_centered_sq_f64_avx2_k8(p, n, mean) }
        puts "sum_centered_sq_f64_avx2 #{n} #{fmt(libt)} #{(libt / k4).round(2)} #{(libt / k8).round(2)}"
      end
    end
    if true
      LENGTHS.each do |n|
        s = Slice(Float32).new(n) { |i| ((((i * 37 + 11) % 211) - 105) / 64.0).to_f32 }
        mass = 0.0
        s.each { |v| mass += (v.to_f64.abs + mean.abs) ** 2 }
        p = s.to_unsafe
        want = SIMD::X86::Norm.sum_f32_sse2(p, n)
        check("sum_f32_sse2_k4", n, SIMD::X86::Norm.sum_f32_sse2_k4(p, n), want, mass)
        check("sum_f32_sse2_k8", n, SIMD::X86::Norm.sum_f32_sse2_k8(p, n), want, mass)
        iters = ENV["NORM_QUICK"]? ? 1 : Math.max(3, 20_000_000 // n)
        libt = time(iters) { SINK[0] += SIMD::X86::Norm.sum_f32_sse2(p, n) }
        k4 = time(iters) { SINK[0] += SIMD::X86::Norm.sum_f32_sse2_k4(p, n) }
        k8 = time(iters) { SINK[0] += SIMD::X86::Norm.sum_f32_sse2_k8(p, n) }
        puts "sum_f32_sse2 #{n} #{fmt(libt)} #{(libt / k4).round(2)} #{(libt / k8).round(2)}"
      end
    end
    if true
      LENGTHS.each do |n|
        s = Slice(Float64).new(n) { |i| ((((i * 37 + 11) % 211) - 105) / 64.0).to_f64 }
        mass = 0.0
        s.each { |v| mass += (v.to_f64.abs + mean.abs) ** 2 }
        p = s.to_unsafe
        want = SIMD::X86::Norm.sum_f64_sse2(p, n)
        check("sum_f64_sse2_k4", n, SIMD::X86::Norm.sum_f64_sse2_k4(p, n), want, mass)
        check("sum_f64_sse2_k8", n, SIMD::X86::Norm.sum_f64_sse2_k8(p, n), want, mass)
        iters = ENV["NORM_QUICK"]? ? 1 : Math.max(3, 20_000_000 // n)
        libt = time(iters) { SINK[0] += SIMD::X86::Norm.sum_f64_sse2(p, n) }
        k4 = time(iters) { SINK[0] += SIMD::X86::Norm.sum_f64_sse2_k4(p, n) }
        k8 = time(iters) { SINK[0] += SIMD::X86::Norm.sum_f64_sse2_k8(p, n) }
        puts "sum_f64_sse2 #{n} #{fmt(libt)} #{(libt / k4).round(2)} #{(libt / k8).round(2)}"
      end
    end
    if true
      LENGTHS.each do |n|
        s = Slice(Float32).new(n) { |i| ((((i * 37 + 11) % 211) - 105) / 64.0).to_f32 }
        mass = 0.0
        s.each { |v| mass += (v.to_f64.abs + mean.abs) ** 2 }
        p = s.to_unsafe
        want = SIMD::X86::Norm.sum_sq_f32_sse2(p, n)
        check("sum_sq_f32_sse2_k4", n, SIMD::X86::Norm.sum_sq_f32_sse2_k4(p, n), want, mass)
        check("sum_sq_f32_sse2_k8", n, SIMD::X86::Norm.sum_sq_f32_sse2_k8(p, n), want, mass)
        iters = ENV["NORM_QUICK"]? ? 1 : Math.max(3, 20_000_000 // n)
        libt = time(iters) { SINK[0] += SIMD::X86::Norm.sum_sq_f32_sse2(p, n) }
        k4 = time(iters) { SINK[0] += SIMD::X86::Norm.sum_sq_f32_sse2_k4(p, n) }
        k8 = time(iters) { SINK[0] += SIMD::X86::Norm.sum_sq_f32_sse2_k8(p, n) }
        puts "sum_sq_f32_sse2 #{n} #{fmt(libt)} #{(libt / k4).round(2)} #{(libt / k8).round(2)}"
      end
    end
    if true
      LENGTHS.each do |n|
        s = Slice(Float64).new(n) { |i| ((((i * 37 + 11) % 211) - 105) / 64.0).to_f64 }
        mass = 0.0
        s.each { |v| mass += (v.to_f64.abs + mean.abs) ** 2 }
        p = s.to_unsafe
        want = SIMD::X86::Norm.sum_sq_f64_sse2(p, n)
        check("sum_sq_f64_sse2_k4", n, SIMD::X86::Norm.sum_sq_f64_sse2_k4(p, n), want, mass)
        check("sum_sq_f64_sse2_k8", n, SIMD::X86::Norm.sum_sq_f64_sse2_k8(p, n), want, mass)
        iters = ENV["NORM_QUICK"]? ? 1 : Math.max(3, 20_000_000 // n)
        libt = time(iters) { SINK[0] += SIMD::X86::Norm.sum_sq_f64_sse2(p, n) }
        k4 = time(iters) { SINK[0] += SIMD::X86::Norm.sum_sq_f64_sse2_k4(p, n) }
        k8 = time(iters) { SINK[0] += SIMD::X86::Norm.sum_sq_f64_sse2_k8(p, n) }
        puts "sum_sq_f64_sse2 #{n} #{fmt(libt)} #{(libt / k4).round(2)} #{(libt / k8).round(2)}"
      end
    end
    if true
      LENGTHS.each do |n|
        s = Slice(Float32).new(n) { |i| ((((i * 37 + 11) % 211) - 105) / 64.0).to_f32 }
        mass = 0.0
        s.each { |v| mass += (v.to_f64.abs + mean.abs) ** 2 }
        p = s.to_unsafe
        want = SIMD::X86::Norm.sum_centered_sq_f32_sse2(p, n, mean)
        check("sum_centered_sq_f32_sse2_k4", n, SIMD::X86::Norm.sum_centered_sq_f32_sse2_k4(p, n, mean), want, mass)
        check("sum_centered_sq_f32_sse2_k8", n, SIMD::X86::Norm.sum_centered_sq_f32_sse2_k8(p, n, mean), want, mass)
        iters = ENV["NORM_QUICK"]? ? 1 : Math.max(3, 20_000_000 // n)
        libt = time(iters) { SINK[0] += SIMD::X86::Norm.sum_centered_sq_f32_sse2(p, n, mean) }
        k4 = time(iters) { SINK[0] += SIMD::X86::Norm.sum_centered_sq_f32_sse2_k4(p, n, mean) }
        k8 = time(iters) { SINK[0] += SIMD::X86::Norm.sum_centered_sq_f32_sse2_k8(p, n, mean) }
        puts "sum_centered_sq_f32_sse2 #{n} #{fmt(libt)} #{(libt / k4).round(2)} #{(libt / k8).round(2)}"
      end
    end
    if true
      LENGTHS.each do |n|
        s = Slice(Float64).new(n) { |i| ((((i * 37 + 11) % 211) - 105) / 64.0).to_f64 }
        mass = 0.0
        s.each { |v| mass += (v.to_f64.abs + mean.abs) ** 2 }
        p = s.to_unsafe
        want = SIMD::X86::Norm.sum_centered_sq_f64_sse2(p, n, mean)
        check("sum_centered_sq_f64_sse2_k4", n, SIMD::X86::Norm.sum_centered_sq_f64_sse2_k4(p, n, mean), want, mass)
        check("sum_centered_sq_f64_sse2_k8", n, SIMD::X86::Norm.sum_centered_sq_f64_sse2_k8(p, n, mean), want, mass)
        iters = ENV["NORM_QUICK"]? ? 1 : Math.max(3, 20_000_000 // n)
        libt = time(iters) { SINK[0] += SIMD::X86::Norm.sum_centered_sq_f64_sse2(p, n, mean) }
        k4 = time(iters) { SINK[0] += SIMD::X86::Norm.sum_centered_sq_f64_sse2_k4(p, n, mean) }
        k8 = time(iters) { SINK[0] += SIMD::X86::Norm.sum_centered_sq_f64_sse2_k8(p, n, mean) }
        puts "sum_centered_sq_f64_sse2 #{n} #{fmt(libt)} #{(libt / k4).round(2)} #{(libt / k8).round(2)}"
      end
    end
    STDERR.puts SINK[0]
  end
end

X86NormBench.run
{% else %}
puts "x86-64 only"
{% end %}
