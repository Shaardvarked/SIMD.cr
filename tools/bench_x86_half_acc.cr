require "../src/simd/half_float"

# Scratch benchmark (bench/ branch only): the x86 half-float dot and L2
# kernels with 4 and 8 accumulators against the library's kernels, in one
# process. Ratios are the library kernel's time over the variant's.

{% if flag?(:x86_64) %}
module SIMD::HalfFloatDetail
  @[AlwaysInline]
  def self.f16c_scratch(h : UInt16) : Float32
    bits = 0_u32
    asm("vmovd ${1:k}, %xmm15
         vcvtph2ps %xmm15, %xmm15
         vmovd %xmm15, ${0:k}" : "=r"(bits) : "r"(h.to_u32) : "xmm15")
    bits.unsafe_as(Float32)
  end

  @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl,+fma")]
  def self.fp16_dot_f32_avx512_k4(a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Float32
    blocks = (n // 16).to_u64
    bits = 0_u32
    pa = a
    pb = b
    c = blocks
    asm("vxorps %xmm2, %xmm2, %xmm2
         testq $3, $3
         jz 2f
         vxorps %xmm8, %xmm8, %xmm8
         vxorps %xmm9, %xmm9, %xmm9
         vxorps %xmm10, %xmm10, %xmm10
         cmpq $$4, $3
         jb 3f
         4:
         vcvtph2ps ($1), %zmm0
         vcvtph2ps ($2), %zmm1
         vfmadd231ps %zmm1, %zmm0, %zmm2
         vcvtph2ps 32($1), %zmm0
         vcvtph2ps 32($2), %zmm1
         vfmadd231ps %zmm1, %zmm0, %zmm8
         vcvtph2ps 64($1), %zmm0
         vcvtph2ps 64($2), %zmm1
         vfmadd231ps %zmm1, %zmm0, %zmm9
         vcvtph2ps 96($1), %zmm0
         vcvtph2ps 96($2), %zmm1
         vfmadd231ps %zmm1, %zmm0, %zmm10
         addq $$128, $1
         addq $$128, $2
         subq $$4, $3
         cmpq $$4, $3
         jae 4b
         vaddps %zmm9, %zmm2, %zmm2
         vaddps %zmm10, %zmm8, %zmm8
         vaddps %zmm8, %zmm2, %zmm2
         3:
         testq $3, $3
         jz 2f
         1:
         vcvtph2ps ($1), %zmm0
         vcvtph2ps ($2), %zmm1
         vfmadd231ps %zmm1, %zmm0, %zmm2
         addq $$32, $1
         addq $$32, $2
         decq $3
         jnz 1b
         2:
         vextractf32x8 $$1, %zmm2, %ymm0
         vaddps %ymm0, %ymm2, %ymm2
         vextractf128 $$1, %ymm2, %xmm0
         vaddps %xmm0, %xmm2, %xmm2
         vmovhlps %xmm2, %xmm2, %xmm0
         vaddps %xmm0, %xmm2, %xmm2
         vshufps $$0x55, %xmm2, %xmm2, %xmm0
         vaddss %xmm0, %xmm2, %xmm2
         vmovd %xmm2, $0
         vzeroupper"
            : "=&r"(bits), "=r"(pa), "=r"(pb), "=r"(c)
            : "1"(a), "2"(b), "3"(blocks)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    acc = bits.unsafe_as(Float32)
    i = (blocks.to_i32) * 16
    while i < n
      acc += SIMD::FP16.to_f32_scalar(a[i]) * SIMD::FP16.to_f32_scalar(b[i])
      i += 1
    end
    acc
  end

  @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl,+fma")]
  def self.fp16_dot_f32_avx512_k8(a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Float32
    blocks = (n // 16).to_u64
    bits = 0_u32
    pa = a
    pb = b
    c = blocks
    asm("vxorps %xmm2, %xmm2, %xmm2
         testq $3, $3
         jz 2f
         vxorps %xmm8, %xmm8, %xmm8
         vxorps %xmm9, %xmm9, %xmm9
         vxorps %xmm10, %xmm10, %xmm10
         vxorps %xmm11, %xmm11, %xmm11
         vxorps %xmm12, %xmm12, %xmm12
         vxorps %xmm13, %xmm13, %xmm13
         vxorps %xmm14, %xmm14, %xmm14
         cmpq $$8, $3
         jb 3f
         4:
         vcvtph2ps ($1), %zmm0
         vcvtph2ps ($2), %zmm1
         vfmadd231ps %zmm1, %zmm0, %zmm2
         vcvtph2ps 32($1), %zmm0
         vcvtph2ps 32($2), %zmm1
         vfmadd231ps %zmm1, %zmm0, %zmm8
         vcvtph2ps 64($1), %zmm0
         vcvtph2ps 64($2), %zmm1
         vfmadd231ps %zmm1, %zmm0, %zmm9
         vcvtph2ps 96($1), %zmm0
         vcvtph2ps 96($2), %zmm1
         vfmadd231ps %zmm1, %zmm0, %zmm10
         vcvtph2ps 128($1), %zmm0
         vcvtph2ps 128($2), %zmm1
         vfmadd231ps %zmm1, %zmm0, %zmm11
         vcvtph2ps 160($1), %zmm0
         vcvtph2ps 160($2), %zmm1
         vfmadd231ps %zmm1, %zmm0, %zmm12
         vcvtph2ps 192($1), %zmm0
         vcvtph2ps 192($2), %zmm1
         vfmadd231ps %zmm1, %zmm0, %zmm13
         vcvtph2ps 224($1), %zmm0
         vcvtph2ps 224($2), %zmm1
         vfmadd231ps %zmm1, %zmm0, %zmm14
         addq $$256, $1
         addq $$256, $2
         subq $$8, $3
         cmpq $$8, $3
         jae 4b
         vaddps %zmm11, %zmm2, %zmm2
         vaddps %zmm12, %zmm8, %zmm8
         vaddps %zmm13, %zmm9, %zmm9
         vaddps %zmm14, %zmm10, %zmm10
         vaddps %zmm9, %zmm2, %zmm2
         vaddps %zmm10, %zmm8, %zmm8
         vaddps %zmm8, %zmm2, %zmm2
         3:
         testq $3, $3
         jz 2f
         1:
         vcvtph2ps ($1), %zmm0
         vcvtph2ps ($2), %zmm1
         vfmadd231ps %zmm1, %zmm0, %zmm2
         addq $$32, $1
         addq $$32, $2
         decq $3
         jnz 1b
         2:
         vextractf32x8 $$1, %zmm2, %ymm0
         vaddps %ymm0, %ymm2, %ymm2
         vextractf128 $$1, %ymm2, %xmm0
         vaddps %xmm0, %xmm2, %xmm2
         vmovhlps %xmm2, %xmm2, %xmm0
         vaddps %xmm0, %xmm2, %xmm2
         vshufps $$0x55, %xmm2, %xmm2, %xmm0
         vaddss %xmm0, %xmm2, %xmm2
         vmovd %xmm2, $0
         vzeroupper"
            : "=&r"(bits), "=r"(pa), "=r"(pb), "=r"(c)
            : "1"(a), "2"(b), "3"(blocks)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    acc = bits.unsafe_as(Float32)
    i = (blocks.to_i32) * 16
    while i < n
      acc += SIMD::FP16.to_f32_scalar(a[i]) * SIMD::FP16.to_f32_scalar(b[i])
      i += 1
    end
    acc
  end

  @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl,+fma")]
  def self.fp16_l2_squared_f32_avx512_k4(a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Float32
    blocks = (n // 16).to_u64
    bits = 0_u32
    pa = a
    pb = b
    c = blocks
    asm("vxorps %xmm2, %xmm2, %xmm2
         testq $3, $3
         jz 2f
         vxorps %xmm8, %xmm8, %xmm8
         vxorps %xmm9, %xmm9, %xmm9
         vxorps %xmm10, %xmm10, %xmm10
         cmpq $$4, $3
         jb 3f
         4:
         vcvtph2ps ($1), %zmm0
         vcvtph2ps ($2), %zmm1
         vsubps %zmm1, %zmm0, %zmm0
         vfmadd231ps %zmm0, %zmm0, %zmm2
         vcvtph2ps 32($1), %zmm0
         vcvtph2ps 32($2), %zmm1
         vsubps %zmm1, %zmm0, %zmm0
         vfmadd231ps %zmm0, %zmm0, %zmm8
         vcvtph2ps 64($1), %zmm0
         vcvtph2ps 64($2), %zmm1
         vsubps %zmm1, %zmm0, %zmm0
         vfmadd231ps %zmm0, %zmm0, %zmm9
         vcvtph2ps 96($1), %zmm0
         vcvtph2ps 96($2), %zmm1
         vsubps %zmm1, %zmm0, %zmm0
         vfmadd231ps %zmm0, %zmm0, %zmm10
         addq $$128, $1
         addq $$128, $2
         subq $$4, $3
         cmpq $$4, $3
         jae 4b
         vaddps %zmm9, %zmm2, %zmm2
         vaddps %zmm10, %zmm8, %zmm8
         vaddps %zmm8, %zmm2, %zmm2
         3:
         testq $3, $3
         jz 2f
         1:
         vcvtph2ps ($1), %zmm0
         vcvtph2ps ($2), %zmm1
         vsubps %zmm1, %zmm0, %zmm0
         vfmadd231ps %zmm0, %zmm0, %zmm2
         addq $$32, $1
         addq $$32, $2
         decq $3
         jnz 1b
         2:
         vextractf32x8 $$1, %zmm2, %ymm0
         vaddps %ymm0, %ymm2, %ymm2
         vextractf128 $$1, %ymm2, %xmm0
         vaddps %xmm0, %xmm2, %xmm2
         vmovhlps %xmm2, %xmm2, %xmm0
         vaddps %xmm0, %xmm2, %xmm2
         vshufps $$0x55, %xmm2, %xmm2, %xmm0
         vaddss %xmm0, %xmm2, %xmm2
         vmovd %xmm2, $0
         vzeroupper"
            : "=&r"(bits), "=r"(pa), "=r"(pb), "=r"(c)
            : "1"(a), "2"(b), "3"(blocks)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    acc = bits.unsafe_as(Float32)
    i = (blocks.to_i32) * 16
    while i < n
      diff = SIMD::FP16.to_f32_scalar(a[i]) - SIMD::FP16.to_f32_scalar(b[i])
      acc += diff * diff
      i += 1
    end
    acc
  end

  @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl,+fma")]
  def self.fp16_l2_squared_f32_avx512_k8(a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Float32
    blocks = (n // 16).to_u64
    bits = 0_u32
    pa = a
    pb = b
    c = blocks
    asm("vxorps %xmm2, %xmm2, %xmm2
         testq $3, $3
         jz 2f
         vxorps %xmm8, %xmm8, %xmm8
         vxorps %xmm9, %xmm9, %xmm9
         vxorps %xmm10, %xmm10, %xmm10
         vxorps %xmm11, %xmm11, %xmm11
         vxorps %xmm12, %xmm12, %xmm12
         vxorps %xmm13, %xmm13, %xmm13
         vxorps %xmm14, %xmm14, %xmm14
         cmpq $$8, $3
         jb 3f
         4:
         vcvtph2ps ($1), %zmm0
         vcvtph2ps ($2), %zmm1
         vsubps %zmm1, %zmm0, %zmm0
         vfmadd231ps %zmm0, %zmm0, %zmm2
         vcvtph2ps 32($1), %zmm0
         vcvtph2ps 32($2), %zmm1
         vsubps %zmm1, %zmm0, %zmm0
         vfmadd231ps %zmm0, %zmm0, %zmm8
         vcvtph2ps 64($1), %zmm0
         vcvtph2ps 64($2), %zmm1
         vsubps %zmm1, %zmm0, %zmm0
         vfmadd231ps %zmm0, %zmm0, %zmm9
         vcvtph2ps 96($1), %zmm0
         vcvtph2ps 96($2), %zmm1
         vsubps %zmm1, %zmm0, %zmm0
         vfmadd231ps %zmm0, %zmm0, %zmm10
         vcvtph2ps 128($1), %zmm0
         vcvtph2ps 128($2), %zmm1
         vsubps %zmm1, %zmm0, %zmm0
         vfmadd231ps %zmm0, %zmm0, %zmm11
         vcvtph2ps 160($1), %zmm0
         vcvtph2ps 160($2), %zmm1
         vsubps %zmm1, %zmm0, %zmm0
         vfmadd231ps %zmm0, %zmm0, %zmm12
         vcvtph2ps 192($1), %zmm0
         vcvtph2ps 192($2), %zmm1
         vsubps %zmm1, %zmm0, %zmm0
         vfmadd231ps %zmm0, %zmm0, %zmm13
         vcvtph2ps 224($1), %zmm0
         vcvtph2ps 224($2), %zmm1
         vsubps %zmm1, %zmm0, %zmm0
         vfmadd231ps %zmm0, %zmm0, %zmm14
         addq $$256, $1
         addq $$256, $2
         subq $$8, $3
         cmpq $$8, $3
         jae 4b
         vaddps %zmm11, %zmm2, %zmm2
         vaddps %zmm12, %zmm8, %zmm8
         vaddps %zmm13, %zmm9, %zmm9
         vaddps %zmm14, %zmm10, %zmm10
         vaddps %zmm9, %zmm2, %zmm2
         vaddps %zmm10, %zmm8, %zmm8
         vaddps %zmm8, %zmm2, %zmm2
         3:
         testq $3, $3
         jz 2f
         1:
         vcvtph2ps ($1), %zmm0
         vcvtph2ps ($2), %zmm1
         vsubps %zmm1, %zmm0, %zmm0
         vfmadd231ps %zmm0, %zmm0, %zmm2
         addq $$32, $1
         addq $$32, $2
         decq $3
         jnz 1b
         2:
         vextractf32x8 $$1, %zmm2, %ymm0
         vaddps %ymm0, %ymm2, %ymm2
         vextractf128 $$1, %ymm2, %xmm0
         vaddps %xmm0, %xmm2, %xmm2
         vmovhlps %xmm2, %xmm2, %xmm0
         vaddps %xmm0, %xmm2, %xmm2
         vshufps $$0x55, %xmm2, %xmm2, %xmm0
         vaddss %xmm0, %xmm2, %xmm2
         vmovd %xmm2, $0
         vzeroupper"
            : "=&r"(bits), "=r"(pa), "=r"(pb), "=r"(c)
            : "1"(a), "2"(b), "3"(blocks)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    acc = bits.unsafe_as(Float32)
    i = (blocks.to_i32) * 16
    while i < n
      diff = SIMD::FP16.to_f32_scalar(a[i]) - SIMD::FP16.to_f32_scalar(b[i])
      acc += diff * diff
      i += 1
    end
    acc
  end

  @[TargetFeature("+f16c,+avx2,+fma")]
  def self.fp16_dot_f32_avx2_f16c_fma_k4(a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Float32
    blocks = (n // 8).to_u64
    bits = 0_u32
    pa = a
    pb = b
    c = blocks
    asm("vxorps %xmm2, %xmm2, %xmm2
         testq $3, $3
         jz 2f
         vxorps %xmm8, %xmm8, %xmm8
         vxorps %xmm9, %xmm9, %xmm9
         vxorps %xmm10, %xmm10, %xmm10
         cmpq $$4, $3
         jb 3f
         4:
         vcvtph2ps ($1), %ymm0
         vcvtph2ps ($2), %ymm1
         vfmadd231ps %ymm1, %ymm0, %ymm2
         vcvtph2ps 16($1), %ymm0
         vcvtph2ps 16($2), %ymm1
         vfmadd231ps %ymm1, %ymm0, %ymm8
         vcvtph2ps 32($1), %ymm0
         vcvtph2ps 32($2), %ymm1
         vfmadd231ps %ymm1, %ymm0, %ymm9
         vcvtph2ps 48($1), %ymm0
         vcvtph2ps 48($2), %ymm1
         vfmadd231ps %ymm1, %ymm0, %ymm10
         addq $$64, $1
         addq $$64, $2
         subq $$4, $3
         cmpq $$4, $3
         jae 4b
         vaddps %ymm9, %ymm2, %ymm2
         vaddps %ymm10, %ymm8, %ymm8
         vaddps %ymm8, %ymm2, %ymm2
         3:
         testq $3, $3
         jz 2f
         1:
         vcvtph2ps ($1), %ymm0
         vcvtph2ps ($2), %ymm1
         vfmadd231ps %ymm1, %ymm0, %ymm2
         addq $$16, $1
         addq $$16, $2
         decq $3
         jnz 1b
         2:
         vextractf128 $$1, %ymm2, %xmm0
         vaddps %xmm0, %xmm2, %xmm2
         vmovhlps %xmm2, %xmm2, %xmm0
         vaddps %xmm0, %xmm2, %xmm2
         vshufps $$0x55, %xmm2, %xmm2, %xmm0
         vaddss %xmm0, %xmm2, %xmm2
         vmovd %xmm2, $0
         vzeroupper"
            : "=&r"(bits), "=r"(pa), "=r"(pb), "=r"(c)
            : "1"(a), "2"(b), "3"(blocks)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    acc = bits.unsafe_as(Float32)
    i = (blocks.to_i32) * 8
    while i < n
      acc += SIMD::FP16.to_f32_scalar(a[i]) * SIMD::FP16.to_f32_scalar(b[i])
      i += 1
    end
    acc
  end

  @[TargetFeature("+f16c,+avx2,+fma")]
  def self.fp16_dot_f32_avx2_f16c_fma_k8(a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Float32
    blocks = (n // 8).to_u64
    bits = 0_u32
    pa = a
    pb = b
    c = blocks
    asm("vxorps %xmm2, %xmm2, %xmm2
         testq $3, $3
         jz 2f
         vxorps %xmm8, %xmm8, %xmm8
         vxorps %xmm9, %xmm9, %xmm9
         vxorps %xmm10, %xmm10, %xmm10
         vxorps %xmm11, %xmm11, %xmm11
         vxorps %xmm12, %xmm12, %xmm12
         vxorps %xmm13, %xmm13, %xmm13
         vxorps %xmm14, %xmm14, %xmm14
         cmpq $$8, $3
         jb 3f
         4:
         vcvtph2ps ($1), %ymm0
         vcvtph2ps ($2), %ymm1
         vfmadd231ps %ymm1, %ymm0, %ymm2
         vcvtph2ps 16($1), %ymm0
         vcvtph2ps 16($2), %ymm1
         vfmadd231ps %ymm1, %ymm0, %ymm8
         vcvtph2ps 32($1), %ymm0
         vcvtph2ps 32($2), %ymm1
         vfmadd231ps %ymm1, %ymm0, %ymm9
         vcvtph2ps 48($1), %ymm0
         vcvtph2ps 48($2), %ymm1
         vfmadd231ps %ymm1, %ymm0, %ymm10
         vcvtph2ps 64($1), %ymm0
         vcvtph2ps 64($2), %ymm1
         vfmadd231ps %ymm1, %ymm0, %ymm11
         vcvtph2ps 80($1), %ymm0
         vcvtph2ps 80($2), %ymm1
         vfmadd231ps %ymm1, %ymm0, %ymm12
         vcvtph2ps 96($1), %ymm0
         vcvtph2ps 96($2), %ymm1
         vfmadd231ps %ymm1, %ymm0, %ymm13
         vcvtph2ps 112($1), %ymm0
         vcvtph2ps 112($2), %ymm1
         vfmadd231ps %ymm1, %ymm0, %ymm14
         addq $$128, $1
         addq $$128, $2
         subq $$8, $3
         cmpq $$8, $3
         jae 4b
         vaddps %ymm11, %ymm2, %ymm2
         vaddps %ymm12, %ymm8, %ymm8
         vaddps %ymm13, %ymm9, %ymm9
         vaddps %ymm14, %ymm10, %ymm10
         vaddps %ymm9, %ymm2, %ymm2
         vaddps %ymm10, %ymm8, %ymm8
         vaddps %ymm8, %ymm2, %ymm2
         3:
         testq $3, $3
         jz 2f
         1:
         vcvtph2ps ($1), %ymm0
         vcvtph2ps ($2), %ymm1
         vfmadd231ps %ymm1, %ymm0, %ymm2
         addq $$16, $1
         addq $$16, $2
         decq $3
         jnz 1b
         2:
         vextractf128 $$1, %ymm2, %xmm0
         vaddps %xmm0, %xmm2, %xmm2
         vmovhlps %xmm2, %xmm2, %xmm0
         vaddps %xmm0, %xmm2, %xmm2
         vshufps $$0x55, %xmm2, %xmm2, %xmm0
         vaddss %xmm0, %xmm2, %xmm2
         vmovd %xmm2, $0
         vzeroupper"
            : "=&r"(bits), "=r"(pa), "=r"(pb), "=r"(c)
            : "1"(a), "2"(b), "3"(blocks)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    acc = bits.unsafe_as(Float32)
    i = (blocks.to_i32) * 8
    while i < n
      acc += SIMD::FP16.to_f32_scalar(a[i]) * SIMD::FP16.to_f32_scalar(b[i])
      i += 1
    end
    acc
  end

  @[TargetFeature("+f16c,+avx2")]
  def self.fp16_dot_f32_avx2_f16c_k4(a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Float32
    blocks = (n // 8).to_u64
    bits = 0_u32
    pa = a
    pb = b
    c = blocks
    asm("vxorps %xmm2, %xmm2, %xmm2
         testq $3, $3
         jz 2f
         vxorps %xmm8, %xmm8, %xmm8
         vxorps %xmm9, %xmm9, %xmm9
         vxorps %xmm10, %xmm10, %xmm10
         cmpq $$4, $3
         jb 3f
         4:
         vcvtph2ps ($1), %ymm0
         vcvtph2ps ($2), %ymm1
         vmulps %ymm1, %ymm0, %ymm0
         vaddps %ymm0, %ymm2, %ymm2
         vcvtph2ps 16($1), %ymm0
         vcvtph2ps 16($2), %ymm1
         vmulps %ymm1, %ymm0, %ymm0
         vaddps %ymm0, %ymm8, %ymm8
         vcvtph2ps 32($1), %ymm0
         vcvtph2ps 32($2), %ymm1
         vmulps %ymm1, %ymm0, %ymm0
         vaddps %ymm0, %ymm9, %ymm9
         vcvtph2ps 48($1), %ymm0
         vcvtph2ps 48($2), %ymm1
         vmulps %ymm1, %ymm0, %ymm0
         vaddps %ymm0, %ymm10, %ymm10
         addq $$64, $1
         addq $$64, $2
         subq $$4, $3
         cmpq $$4, $3
         jae 4b
         vaddps %ymm9, %ymm2, %ymm2
         vaddps %ymm10, %ymm8, %ymm8
         vaddps %ymm8, %ymm2, %ymm2
         3:
         testq $3, $3
         jz 2f
         1:
         vcvtph2ps ($1), %ymm0
         vcvtph2ps ($2), %ymm1
         vmulps %ymm1, %ymm0, %ymm0
         vaddps %ymm0, %ymm2, %ymm2
         addq $$16, $1
         addq $$16, $2
         decq $3
         jnz 1b
         2:
         vextractf128 $$1, %ymm2, %xmm0
         vaddps %xmm0, %xmm2, %xmm2
         vmovhlps %xmm2, %xmm2, %xmm0
         vaddps %xmm0, %xmm2, %xmm2
         vshufps $$0x55, %xmm2, %xmm2, %xmm0
         vaddss %xmm0, %xmm2, %xmm2
         vmovd %xmm2, $0
         vzeroupper"
            : "=&r"(bits), "=r"(pa), "=r"(pb), "=r"(c)
            : "1"(a), "2"(b), "3"(blocks)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    acc = bits.unsafe_as(Float32)
    i = (blocks.to_i32) * 8
    while i < n
      acc += SIMD::FP16.to_f32_scalar(a[i]) * SIMD::FP16.to_f32_scalar(b[i])
      i += 1
    end
    acc
  end

  @[TargetFeature("+f16c,+avx2")]
  def self.fp16_dot_f32_avx2_f16c_k8(a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Float32
    blocks = (n // 8).to_u64
    bits = 0_u32
    pa = a
    pb = b
    c = blocks
    asm("vxorps %xmm2, %xmm2, %xmm2
         testq $3, $3
         jz 2f
         vxorps %xmm8, %xmm8, %xmm8
         vxorps %xmm9, %xmm9, %xmm9
         vxorps %xmm10, %xmm10, %xmm10
         vxorps %xmm11, %xmm11, %xmm11
         vxorps %xmm12, %xmm12, %xmm12
         vxorps %xmm13, %xmm13, %xmm13
         vxorps %xmm14, %xmm14, %xmm14
         cmpq $$8, $3
         jb 3f
         4:
         vcvtph2ps ($1), %ymm0
         vcvtph2ps ($2), %ymm1
         vmulps %ymm1, %ymm0, %ymm0
         vaddps %ymm0, %ymm2, %ymm2
         vcvtph2ps 16($1), %ymm0
         vcvtph2ps 16($2), %ymm1
         vmulps %ymm1, %ymm0, %ymm0
         vaddps %ymm0, %ymm8, %ymm8
         vcvtph2ps 32($1), %ymm0
         vcvtph2ps 32($2), %ymm1
         vmulps %ymm1, %ymm0, %ymm0
         vaddps %ymm0, %ymm9, %ymm9
         vcvtph2ps 48($1), %ymm0
         vcvtph2ps 48($2), %ymm1
         vmulps %ymm1, %ymm0, %ymm0
         vaddps %ymm0, %ymm10, %ymm10
         vcvtph2ps 64($1), %ymm0
         vcvtph2ps 64($2), %ymm1
         vmulps %ymm1, %ymm0, %ymm0
         vaddps %ymm0, %ymm11, %ymm11
         vcvtph2ps 80($1), %ymm0
         vcvtph2ps 80($2), %ymm1
         vmulps %ymm1, %ymm0, %ymm0
         vaddps %ymm0, %ymm12, %ymm12
         vcvtph2ps 96($1), %ymm0
         vcvtph2ps 96($2), %ymm1
         vmulps %ymm1, %ymm0, %ymm0
         vaddps %ymm0, %ymm13, %ymm13
         vcvtph2ps 112($1), %ymm0
         vcvtph2ps 112($2), %ymm1
         vmulps %ymm1, %ymm0, %ymm0
         vaddps %ymm0, %ymm14, %ymm14
         addq $$128, $1
         addq $$128, $2
         subq $$8, $3
         cmpq $$8, $3
         jae 4b
         vaddps %ymm11, %ymm2, %ymm2
         vaddps %ymm12, %ymm8, %ymm8
         vaddps %ymm13, %ymm9, %ymm9
         vaddps %ymm14, %ymm10, %ymm10
         vaddps %ymm9, %ymm2, %ymm2
         vaddps %ymm10, %ymm8, %ymm8
         vaddps %ymm8, %ymm2, %ymm2
         3:
         testq $3, $3
         jz 2f
         1:
         vcvtph2ps ($1), %ymm0
         vcvtph2ps ($2), %ymm1
         vmulps %ymm1, %ymm0, %ymm0
         vaddps %ymm0, %ymm2, %ymm2
         addq $$16, $1
         addq $$16, $2
         decq $3
         jnz 1b
         2:
         vextractf128 $$1, %ymm2, %xmm0
         vaddps %xmm0, %xmm2, %xmm2
         vmovhlps %xmm2, %xmm2, %xmm0
         vaddps %xmm0, %xmm2, %xmm2
         vshufps $$0x55, %xmm2, %xmm2, %xmm0
         vaddss %xmm0, %xmm2, %xmm2
         vmovd %xmm2, $0
         vzeroupper"
            : "=&r"(bits), "=r"(pa), "=r"(pb), "=r"(c)
            : "1"(a), "2"(b), "3"(blocks)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    acc = bits.unsafe_as(Float32)
    i = (blocks.to_i32) * 8
    while i < n
      acc += SIMD::FP16.to_f32_scalar(a[i]) * SIMD::FP16.to_f32_scalar(b[i])
      i += 1
    end
    acc
  end

  @[TargetFeature("+f16c,+avx2,+fma")]
  def self.fp16_l2_squared_f32_avx2_f16c_fma_k4(a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Float32
    blocks = (n // 8).to_u64
    bits = 0_u32
    pa = a
    pb = b
    c = blocks
    asm("vxorps %xmm2, %xmm2, %xmm2
         testq $3, $3
         jz 2f
         vxorps %xmm8, %xmm8, %xmm8
         vxorps %xmm9, %xmm9, %xmm9
         vxorps %xmm10, %xmm10, %xmm10
         cmpq $$4, $3
         jb 3f
         4:
         vcvtph2ps ($1), %ymm0
         vcvtph2ps ($2), %ymm1
         vsubps %ymm1, %ymm0, %ymm0
         vfmadd231ps %ymm0, %ymm0, %ymm2
         vcvtph2ps 16($1), %ymm0
         vcvtph2ps 16($2), %ymm1
         vsubps %ymm1, %ymm0, %ymm0
         vfmadd231ps %ymm0, %ymm0, %ymm8
         vcvtph2ps 32($1), %ymm0
         vcvtph2ps 32($2), %ymm1
         vsubps %ymm1, %ymm0, %ymm0
         vfmadd231ps %ymm0, %ymm0, %ymm9
         vcvtph2ps 48($1), %ymm0
         vcvtph2ps 48($2), %ymm1
         vsubps %ymm1, %ymm0, %ymm0
         vfmadd231ps %ymm0, %ymm0, %ymm10
         addq $$64, $1
         addq $$64, $2
         subq $$4, $3
         cmpq $$4, $3
         jae 4b
         vaddps %ymm9, %ymm2, %ymm2
         vaddps %ymm10, %ymm8, %ymm8
         vaddps %ymm8, %ymm2, %ymm2
         3:
         testq $3, $3
         jz 2f
         1:
         vcvtph2ps ($1), %ymm0
         vcvtph2ps ($2), %ymm1
         vsubps %ymm1, %ymm0, %ymm0
         vfmadd231ps %ymm0, %ymm0, %ymm2
         addq $$16, $1
         addq $$16, $2
         decq $3
         jnz 1b
         2:
         vextractf128 $$1, %ymm2, %xmm0
         vaddps %xmm0, %xmm2, %xmm2
         vmovhlps %xmm2, %xmm2, %xmm0
         vaddps %xmm0, %xmm2, %xmm2
         vshufps $$0x55, %xmm2, %xmm2, %xmm0
         vaddss %xmm0, %xmm2, %xmm2
         vmovd %xmm2, $0
         vzeroupper"
            : "=&r"(bits), "=r"(pa), "=r"(pb), "=r"(c)
            : "1"(a), "2"(b), "3"(blocks)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    acc = bits.unsafe_as(Float32)
    i = (blocks.to_i32) * 8
    while i < n
      diff = SIMD::FP16.to_f32_scalar(a[i]) - SIMD::FP16.to_f32_scalar(b[i])
      acc += diff * diff
      i += 1
    end
    acc
  end

  @[TargetFeature("+f16c,+avx2,+fma")]
  def self.fp16_l2_squared_f32_avx2_f16c_fma_k8(a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Float32
    blocks = (n // 8).to_u64
    bits = 0_u32
    pa = a
    pb = b
    c = blocks
    asm("vxorps %xmm2, %xmm2, %xmm2
         testq $3, $3
         jz 2f
         vxorps %xmm8, %xmm8, %xmm8
         vxorps %xmm9, %xmm9, %xmm9
         vxorps %xmm10, %xmm10, %xmm10
         vxorps %xmm11, %xmm11, %xmm11
         vxorps %xmm12, %xmm12, %xmm12
         vxorps %xmm13, %xmm13, %xmm13
         vxorps %xmm14, %xmm14, %xmm14
         cmpq $$8, $3
         jb 3f
         4:
         vcvtph2ps ($1), %ymm0
         vcvtph2ps ($2), %ymm1
         vsubps %ymm1, %ymm0, %ymm0
         vfmadd231ps %ymm0, %ymm0, %ymm2
         vcvtph2ps 16($1), %ymm0
         vcvtph2ps 16($2), %ymm1
         vsubps %ymm1, %ymm0, %ymm0
         vfmadd231ps %ymm0, %ymm0, %ymm8
         vcvtph2ps 32($1), %ymm0
         vcvtph2ps 32($2), %ymm1
         vsubps %ymm1, %ymm0, %ymm0
         vfmadd231ps %ymm0, %ymm0, %ymm9
         vcvtph2ps 48($1), %ymm0
         vcvtph2ps 48($2), %ymm1
         vsubps %ymm1, %ymm0, %ymm0
         vfmadd231ps %ymm0, %ymm0, %ymm10
         vcvtph2ps 64($1), %ymm0
         vcvtph2ps 64($2), %ymm1
         vsubps %ymm1, %ymm0, %ymm0
         vfmadd231ps %ymm0, %ymm0, %ymm11
         vcvtph2ps 80($1), %ymm0
         vcvtph2ps 80($2), %ymm1
         vsubps %ymm1, %ymm0, %ymm0
         vfmadd231ps %ymm0, %ymm0, %ymm12
         vcvtph2ps 96($1), %ymm0
         vcvtph2ps 96($2), %ymm1
         vsubps %ymm1, %ymm0, %ymm0
         vfmadd231ps %ymm0, %ymm0, %ymm13
         vcvtph2ps 112($1), %ymm0
         vcvtph2ps 112($2), %ymm1
         vsubps %ymm1, %ymm0, %ymm0
         vfmadd231ps %ymm0, %ymm0, %ymm14
         addq $$128, $1
         addq $$128, $2
         subq $$8, $3
         cmpq $$8, $3
         jae 4b
         vaddps %ymm11, %ymm2, %ymm2
         vaddps %ymm12, %ymm8, %ymm8
         vaddps %ymm13, %ymm9, %ymm9
         vaddps %ymm14, %ymm10, %ymm10
         vaddps %ymm9, %ymm2, %ymm2
         vaddps %ymm10, %ymm8, %ymm8
         vaddps %ymm8, %ymm2, %ymm2
         3:
         testq $3, $3
         jz 2f
         1:
         vcvtph2ps ($1), %ymm0
         vcvtph2ps ($2), %ymm1
         vsubps %ymm1, %ymm0, %ymm0
         vfmadd231ps %ymm0, %ymm0, %ymm2
         addq $$16, $1
         addq $$16, $2
         decq $3
         jnz 1b
         2:
         vextractf128 $$1, %ymm2, %xmm0
         vaddps %xmm0, %xmm2, %xmm2
         vmovhlps %xmm2, %xmm2, %xmm0
         vaddps %xmm0, %xmm2, %xmm2
         vshufps $$0x55, %xmm2, %xmm2, %xmm0
         vaddss %xmm0, %xmm2, %xmm2
         vmovd %xmm2, $0
         vzeroupper"
            : "=&r"(bits), "=r"(pa), "=r"(pb), "=r"(c)
            : "1"(a), "2"(b), "3"(blocks)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    acc = bits.unsafe_as(Float32)
    i = (blocks.to_i32) * 8
    while i < n
      diff = SIMD::FP16.to_f32_scalar(a[i]) - SIMD::FP16.to_f32_scalar(b[i])
      acc += diff * diff
      i += 1
    end
    acc
  end

  @[TargetFeature("+f16c,+avx2")]
  def self.fp16_l2_squared_f32_avx2_f16c_k4(a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Float32
    blocks = (n // 8).to_u64
    bits = 0_u32
    pa = a
    pb = b
    c = blocks
    asm("vxorps %xmm2, %xmm2, %xmm2
         testq $3, $3
         jz 2f
         vxorps %xmm8, %xmm8, %xmm8
         vxorps %xmm9, %xmm9, %xmm9
         vxorps %xmm10, %xmm10, %xmm10
         cmpq $$4, $3
         jb 3f
         4:
         vcvtph2ps ($1), %ymm0
         vcvtph2ps ($2), %ymm1
         vsubps %ymm1, %ymm0, %ymm0
         vmulps %ymm0, %ymm0, %ymm0
         vaddps %ymm0, %ymm2, %ymm2
         vcvtph2ps 16($1), %ymm0
         vcvtph2ps 16($2), %ymm1
         vsubps %ymm1, %ymm0, %ymm0
         vmulps %ymm0, %ymm0, %ymm0
         vaddps %ymm0, %ymm8, %ymm8
         vcvtph2ps 32($1), %ymm0
         vcvtph2ps 32($2), %ymm1
         vsubps %ymm1, %ymm0, %ymm0
         vmulps %ymm0, %ymm0, %ymm0
         vaddps %ymm0, %ymm9, %ymm9
         vcvtph2ps 48($1), %ymm0
         vcvtph2ps 48($2), %ymm1
         vsubps %ymm1, %ymm0, %ymm0
         vmulps %ymm0, %ymm0, %ymm0
         vaddps %ymm0, %ymm10, %ymm10
         addq $$64, $1
         addq $$64, $2
         subq $$4, $3
         cmpq $$4, $3
         jae 4b
         vaddps %ymm9, %ymm2, %ymm2
         vaddps %ymm10, %ymm8, %ymm8
         vaddps %ymm8, %ymm2, %ymm2
         3:
         testq $3, $3
         jz 2f
         1:
         vcvtph2ps ($1), %ymm0
         vcvtph2ps ($2), %ymm1
         vsubps %ymm1, %ymm0, %ymm0
         vmulps %ymm0, %ymm0, %ymm0
         vaddps %ymm0, %ymm2, %ymm2
         addq $$16, $1
         addq $$16, $2
         decq $3
         jnz 1b
         2:
         vextractf128 $$1, %ymm2, %xmm0
         vaddps %xmm0, %xmm2, %xmm2
         vmovhlps %xmm2, %xmm2, %xmm0
         vaddps %xmm0, %xmm2, %xmm2
         vshufps $$0x55, %xmm2, %xmm2, %xmm0
         vaddss %xmm0, %xmm2, %xmm2
         vmovd %xmm2, $0
         vzeroupper"
            : "=&r"(bits), "=r"(pa), "=r"(pb), "=r"(c)
            : "1"(a), "2"(b), "3"(blocks)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    acc = bits.unsafe_as(Float32)
    i = (blocks.to_i32) * 8
    while i < n
      diff = SIMD::FP16.to_f32_scalar(a[i]) - SIMD::FP16.to_f32_scalar(b[i])
      acc += diff * diff
      i += 1
    end
    acc
  end

  @[TargetFeature("+f16c,+avx2")]
  def self.fp16_l2_squared_f32_avx2_f16c_k8(a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Float32
    blocks = (n // 8).to_u64
    bits = 0_u32
    pa = a
    pb = b
    c = blocks
    asm("vxorps %xmm2, %xmm2, %xmm2
         testq $3, $3
         jz 2f
         vxorps %xmm8, %xmm8, %xmm8
         vxorps %xmm9, %xmm9, %xmm9
         vxorps %xmm10, %xmm10, %xmm10
         vxorps %xmm11, %xmm11, %xmm11
         vxorps %xmm12, %xmm12, %xmm12
         vxorps %xmm13, %xmm13, %xmm13
         vxorps %xmm14, %xmm14, %xmm14
         cmpq $$8, $3
         jb 3f
         4:
         vcvtph2ps ($1), %ymm0
         vcvtph2ps ($2), %ymm1
         vsubps %ymm1, %ymm0, %ymm0
         vmulps %ymm0, %ymm0, %ymm0
         vaddps %ymm0, %ymm2, %ymm2
         vcvtph2ps 16($1), %ymm0
         vcvtph2ps 16($2), %ymm1
         vsubps %ymm1, %ymm0, %ymm0
         vmulps %ymm0, %ymm0, %ymm0
         vaddps %ymm0, %ymm8, %ymm8
         vcvtph2ps 32($1), %ymm0
         vcvtph2ps 32($2), %ymm1
         vsubps %ymm1, %ymm0, %ymm0
         vmulps %ymm0, %ymm0, %ymm0
         vaddps %ymm0, %ymm9, %ymm9
         vcvtph2ps 48($1), %ymm0
         vcvtph2ps 48($2), %ymm1
         vsubps %ymm1, %ymm0, %ymm0
         vmulps %ymm0, %ymm0, %ymm0
         vaddps %ymm0, %ymm10, %ymm10
         vcvtph2ps 64($1), %ymm0
         vcvtph2ps 64($2), %ymm1
         vsubps %ymm1, %ymm0, %ymm0
         vmulps %ymm0, %ymm0, %ymm0
         vaddps %ymm0, %ymm11, %ymm11
         vcvtph2ps 80($1), %ymm0
         vcvtph2ps 80($2), %ymm1
         vsubps %ymm1, %ymm0, %ymm0
         vmulps %ymm0, %ymm0, %ymm0
         vaddps %ymm0, %ymm12, %ymm12
         vcvtph2ps 96($1), %ymm0
         vcvtph2ps 96($2), %ymm1
         vsubps %ymm1, %ymm0, %ymm0
         vmulps %ymm0, %ymm0, %ymm0
         vaddps %ymm0, %ymm13, %ymm13
         vcvtph2ps 112($1), %ymm0
         vcvtph2ps 112($2), %ymm1
         vsubps %ymm1, %ymm0, %ymm0
         vmulps %ymm0, %ymm0, %ymm0
         vaddps %ymm0, %ymm14, %ymm14
         addq $$128, $1
         addq $$128, $2
         subq $$8, $3
         cmpq $$8, $3
         jae 4b
         vaddps %ymm11, %ymm2, %ymm2
         vaddps %ymm12, %ymm8, %ymm8
         vaddps %ymm13, %ymm9, %ymm9
         vaddps %ymm14, %ymm10, %ymm10
         vaddps %ymm9, %ymm2, %ymm2
         vaddps %ymm10, %ymm8, %ymm8
         vaddps %ymm8, %ymm2, %ymm2
         3:
         testq $3, $3
         jz 2f
         1:
         vcvtph2ps ($1), %ymm0
         vcvtph2ps ($2), %ymm1
         vsubps %ymm1, %ymm0, %ymm0
         vmulps %ymm0, %ymm0, %ymm0
         vaddps %ymm0, %ymm2, %ymm2
         addq $$16, $1
         addq $$16, $2
         decq $3
         jnz 1b
         2:
         vextractf128 $$1, %ymm2, %xmm0
         vaddps %xmm0, %xmm2, %xmm2
         vmovhlps %xmm2, %xmm2, %xmm0
         vaddps %xmm0, %xmm2, %xmm2
         vshufps $$0x55, %xmm2, %xmm2, %xmm0
         vaddss %xmm0, %xmm2, %xmm2
         vmovd %xmm2, $0
         vzeroupper"
            : "=&r"(bits), "=r"(pa), "=r"(pb), "=r"(c)
            : "1"(a), "2"(b), "3"(blocks)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    acc = bits.unsafe_as(Float32)
    i = (blocks.to_i32) * 8
    while i < n
      diff = SIMD::FP16.to_f32_scalar(a[i]) - SIMD::FP16.to_f32_scalar(b[i])
      acc += diff * diff
      i += 1
    end
    acc
  end

  @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl,+avx512bf16")]
  def self.bf16_dot_f32_avx512bf16_k4(a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Float32
    blocks = (n // 32).to_u64
    bits = 0_u32
    pa = a
    pb = b
    c = blocks
    asm("vxorps %xmm2, %xmm2, %xmm2
         testq $3, $3
         jz 2f
         vxorps %xmm8, %xmm8, %xmm8
         vxorps %xmm9, %xmm9, %xmm9
         vxorps %xmm10, %xmm10, %xmm10
         cmpq $$4, $3
         jb 3f
         4:
         vmovdqu16 ($1), %zmm0
         vmovdqu16 ($2), %zmm1
         vdpbf16ps %zmm1, %zmm0, %zmm2
         vmovdqu16 64($1), %zmm0
         vmovdqu16 64($2), %zmm1
         vdpbf16ps %zmm1, %zmm0, %zmm8
         vmovdqu16 128($1), %zmm0
         vmovdqu16 128($2), %zmm1
         vdpbf16ps %zmm1, %zmm0, %zmm9
         vmovdqu16 192($1), %zmm0
         vmovdqu16 192($2), %zmm1
         vdpbf16ps %zmm1, %zmm0, %zmm10
         addq $$256, $1
         addq $$256, $2
         subq $$4, $3
         cmpq $$4, $3
         jae 4b
         vaddps %zmm9, %zmm2, %zmm2
         vaddps %zmm10, %zmm8, %zmm8
         vaddps %zmm8, %zmm2, %zmm2
         3:
         testq $3, $3
         jz 2f
         1:
         vmovdqu16 ($1), %zmm0
         vmovdqu16 ($2), %zmm1
         vdpbf16ps %zmm1, %zmm0, %zmm2
         addq $$64, $1
         addq $$64, $2
         decq $3
         jnz 1b
         2:
         vextractf32x8 $$1, %zmm2, %ymm0
         vaddps %ymm0, %ymm2, %ymm2
         vextractf128 $$1, %ymm2, %xmm0
         vaddps %xmm0, %xmm2, %xmm2
         vmovhlps %xmm2, %xmm2, %xmm0
         vaddps %xmm0, %xmm2, %xmm2
         vshufps $$0x55, %xmm2, %xmm2, %xmm0
         vaddss %xmm0, %xmm2, %xmm2
         vmovd %xmm2, $0
         vzeroupper"
            : "=&r"(bits), "=r"(pa), "=r"(pb), "=r"(c)
            : "1"(a), "2"(b), "3"(blocks)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    acc = bits.unsafe_as(Float32)
    i = (blocks.to_i32) * 32
    while i < n
      acc += SIMD::BF16.to_f32_daz_scalar(a[i]) * SIMD::BF16.to_f32_daz_scalar(b[i])
      i += 1
    end
    acc
  end

  @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl,+avx512bf16")]
  def self.bf16_dot_f32_avx512bf16_k8(a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Float32
    blocks = (n // 32).to_u64
    bits = 0_u32
    pa = a
    pb = b
    c = blocks
    asm("vxorps %xmm2, %xmm2, %xmm2
         testq $3, $3
         jz 2f
         vxorps %xmm8, %xmm8, %xmm8
         vxorps %xmm9, %xmm9, %xmm9
         vxorps %xmm10, %xmm10, %xmm10
         vxorps %xmm11, %xmm11, %xmm11
         vxorps %xmm12, %xmm12, %xmm12
         vxorps %xmm13, %xmm13, %xmm13
         vxorps %xmm14, %xmm14, %xmm14
         cmpq $$8, $3
         jb 3f
         4:
         vmovdqu16 ($1), %zmm0
         vmovdqu16 ($2), %zmm1
         vdpbf16ps %zmm1, %zmm0, %zmm2
         vmovdqu16 64($1), %zmm0
         vmovdqu16 64($2), %zmm1
         vdpbf16ps %zmm1, %zmm0, %zmm8
         vmovdqu16 128($1), %zmm0
         vmovdqu16 128($2), %zmm1
         vdpbf16ps %zmm1, %zmm0, %zmm9
         vmovdqu16 192($1), %zmm0
         vmovdqu16 192($2), %zmm1
         vdpbf16ps %zmm1, %zmm0, %zmm10
         vmovdqu16 256($1), %zmm0
         vmovdqu16 256($2), %zmm1
         vdpbf16ps %zmm1, %zmm0, %zmm11
         vmovdqu16 320($1), %zmm0
         vmovdqu16 320($2), %zmm1
         vdpbf16ps %zmm1, %zmm0, %zmm12
         vmovdqu16 384($1), %zmm0
         vmovdqu16 384($2), %zmm1
         vdpbf16ps %zmm1, %zmm0, %zmm13
         vmovdqu16 448($1), %zmm0
         vmovdqu16 448($2), %zmm1
         vdpbf16ps %zmm1, %zmm0, %zmm14
         addq $$512, $1
         addq $$512, $2
         subq $$8, $3
         cmpq $$8, $3
         jae 4b
         vaddps %zmm11, %zmm2, %zmm2
         vaddps %zmm12, %zmm8, %zmm8
         vaddps %zmm13, %zmm9, %zmm9
         vaddps %zmm14, %zmm10, %zmm10
         vaddps %zmm9, %zmm2, %zmm2
         vaddps %zmm10, %zmm8, %zmm8
         vaddps %zmm8, %zmm2, %zmm2
         3:
         testq $3, $3
         jz 2f
         1:
         vmovdqu16 ($1), %zmm0
         vmovdqu16 ($2), %zmm1
         vdpbf16ps %zmm1, %zmm0, %zmm2
         addq $$64, $1
         addq $$64, $2
         decq $3
         jnz 1b
         2:
         vextractf32x8 $$1, %zmm2, %ymm0
         vaddps %ymm0, %ymm2, %ymm2
         vextractf128 $$1, %ymm2, %xmm0
         vaddps %xmm0, %xmm2, %xmm2
         vmovhlps %xmm2, %xmm2, %xmm0
         vaddps %xmm0, %xmm2, %xmm2
         vshufps $$0x55, %xmm2, %xmm2, %xmm0
         vaddss %xmm0, %xmm2, %xmm2
         vmovd %xmm2, $0
         vzeroupper"
            : "=&r"(bits), "=r"(pa), "=r"(pb), "=r"(c)
            : "1"(a), "2"(b), "3"(blocks)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    acc = bits.unsafe_as(Float32)
    i = (blocks.to_i32) * 32
    while i < n
      acc += SIMD::BF16.to_f32_daz_scalar(a[i]) * SIMD::BF16.to_f32_daz_scalar(b[i])
      i += 1
    end
    acc
  end

  @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl,+fma")]
  def self.bf16_l2_squared_f32_avx512_k4(a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Float32
    blocks = (n // 16).to_u64
    bits = 0_u32
    pa = a
    pb = b
    c = blocks
    asm("vxorps %xmm2, %xmm2, %xmm2
         testq $3, $3
         jz 2f
         vxorps %xmm8, %xmm8, %xmm8
         vxorps %xmm9, %xmm9, %xmm9
         vxorps %xmm10, %xmm10, %xmm10
         cmpq $$4, $3
         jb 3f
         4:
         vpmovzxwd ($1), %zmm0
         vpslld $$16, %zmm0, %zmm0
         vpmovzxwd ($2), %zmm1
         vpslld $$16, %zmm1, %zmm1
         vsubps %zmm1, %zmm0, %zmm0
         vfmadd231ps %zmm0, %zmm0, %zmm2
         vpmovzxwd 32($1), %zmm0
         vpslld $$16, %zmm0, %zmm0
         vpmovzxwd 32($2), %zmm1
         vpslld $$16, %zmm1, %zmm1
         vsubps %zmm1, %zmm0, %zmm0
         vfmadd231ps %zmm0, %zmm0, %zmm8
         vpmovzxwd 64($1), %zmm0
         vpslld $$16, %zmm0, %zmm0
         vpmovzxwd 64($2), %zmm1
         vpslld $$16, %zmm1, %zmm1
         vsubps %zmm1, %zmm0, %zmm0
         vfmadd231ps %zmm0, %zmm0, %zmm9
         vpmovzxwd 96($1), %zmm0
         vpslld $$16, %zmm0, %zmm0
         vpmovzxwd 96($2), %zmm1
         vpslld $$16, %zmm1, %zmm1
         vsubps %zmm1, %zmm0, %zmm0
         vfmadd231ps %zmm0, %zmm0, %zmm10
         addq $$128, $1
         addq $$128, $2
         subq $$4, $3
         cmpq $$4, $3
         jae 4b
         vaddps %zmm9, %zmm2, %zmm2
         vaddps %zmm10, %zmm8, %zmm8
         vaddps %zmm8, %zmm2, %zmm2
         3:
         testq $3, $3
         jz 2f
         1:
         vpmovzxwd ($1), %zmm0
         vpslld $$16, %zmm0, %zmm0
         vpmovzxwd ($2), %zmm1
         vpslld $$16, %zmm1, %zmm1
         vsubps %zmm1, %zmm0, %zmm0
         vfmadd231ps %zmm0, %zmm0, %zmm2
         addq $$32, $1
         addq $$32, $2
         decq $3
         jnz 1b
         2:
         vextractf32x8 $$1, %zmm2, %ymm0
         vaddps %ymm0, %ymm2, %ymm2
         vextractf128 $$1, %ymm2, %xmm0
         vaddps %xmm0, %xmm2, %xmm2
         vmovhlps %xmm2, %xmm2, %xmm0
         vaddps %xmm0, %xmm2, %xmm2
         vshufps $$0x55, %xmm2, %xmm2, %xmm0
         vaddss %xmm0, %xmm2, %xmm2
         vmovd %xmm2, $0
         vzeroupper"
            : "=&r"(bits), "=r"(pa), "=r"(pb), "=r"(c)
            : "1"(a), "2"(b), "3"(blocks)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    acc = bits.unsafe_as(Float32)
    i = (blocks.to_i32) * 16
    while i < n
      diff = SIMD::BF16.to_f32_scalar(a[i]) - SIMD::BF16.to_f32_scalar(b[i])
      acc += diff * diff
      i += 1
    end
    acc
  end

  @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl,+fma")]
  def self.bf16_l2_squared_f32_avx512_k8(a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Float32
    blocks = (n // 16).to_u64
    bits = 0_u32
    pa = a
    pb = b
    c = blocks
    asm("vxorps %xmm2, %xmm2, %xmm2
         testq $3, $3
         jz 2f
         vxorps %xmm8, %xmm8, %xmm8
         vxorps %xmm9, %xmm9, %xmm9
         vxorps %xmm10, %xmm10, %xmm10
         vxorps %xmm11, %xmm11, %xmm11
         vxorps %xmm12, %xmm12, %xmm12
         vxorps %xmm13, %xmm13, %xmm13
         vxorps %xmm14, %xmm14, %xmm14
         cmpq $$8, $3
         jb 3f
         4:
         vpmovzxwd ($1), %zmm0
         vpslld $$16, %zmm0, %zmm0
         vpmovzxwd ($2), %zmm1
         vpslld $$16, %zmm1, %zmm1
         vsubps %zmm1, %zmm0, %zmm0
         vfmadd231ps %zmm0, %zmm0, %zmm2
         vpmovzxwd 32($1), %zmm0
         vpslld $$16, %zmm0, %zmm0
         vpmovzxwd 32($2), %zmm1
         vpslld $$16, %zmm1, %zmm1
         vsubps %zmm1, %zmm0, %zmm0
         vfmadd231ps %zmm0, %zmm0, %zmm8
         vpmovzxwd 64($1), %zmm0
         vpslld $$16, %zmm0, %zmm0
         vpmovzxwd 64($2), %zmm1
         vpslld $$16, %zmm1, %zmm1
         vsubps %zmm1, %zmm0, %zmm0
         vfmadd231ps %zmm0, %zmm0, %zmm9
         vpmovzxwd 96($1), %zmm0
         vpslld $$16, %zmm0, %zmm0
         vpmovzxwd 96($2), %zmm1
         vpslld $$16, %zmm1, %zmm1
         vsubps %zmm1, %zmm0, %zmm0
         vfmadd231ps %zmm0, %zmm0, %zmm10
         vpmovzxwd 128($1), %zmm0
         vpslld $$16, %zmm0, %zmm0
         vpmovzxwd 128($2), %zmm1
         vpslld $$16, %zmm1, %zmm1
         vsubps %zmm1, %zmm0, %zmm0
         vfmadd231ps %zmm0, %zmm0, %zmm11
         vpmovzxwd 160($1), %zmm0
         vpslld $$16, %zmm0, %zmm0
         vpmovzxwd 160($2), %zmm1
         vpslld $$16, %zmm1, %zmm1
         vsubps %zmm1, %zmm0, %zmm0
         vfmadd231ps %zmm0, %zmm0, %zmm12
         vpmovzxwd 192($1), %zmm0
         vpslld $$16, %zmm0, %zmm0
         vpmovzxwd 192($2), %zmm1
         vpslld $$16, %zmm1, %zmm1
         vsubps %zmm1, %zmm0, %zmm0
         vfmadd231ps %zmm0, %zmm0, %zmm13
         vpmovzxwd 224($1), %zmm0
         vpslld $$16, %zmm0, %zmm0
         vpmovzxwd 224($2), %zmm1
         vpslld $$16, %zmm1, %zmm1
         vsubps %zmm1, %zmm0, %zmm0
         vfmadd231ps %zmm0, %zmm0, %zmm14
         addq $$256, $1
         addq $$256, $2
         subq $$8, $3
         cmpq $$8, $3
         jae 4b
         vaddps %zmm11, %zmm2, %zmm2
         vaddps %zmm12, %zmm8, %zmm8
         vaddps %zmm13, %zmm9, %zmm9
         vaddps %zmm14, %zmm10, %zmm10
         vaddps %zmm9, %zmm2, %zmm2
         vaddps %zmm10, %zmm8, %zmm8
         vaddps %zmm8, %zmm2, %zmm2
         3:
         testq $3, $3
         jz 2f
         1:
         vpmovzxwd ($1), %zmm0
         vpslld $$16, %zmm0, %zmm0
         vpmovzxwd ($2), %zmm1
         vpslld $$16, %zmm1, %zmm1
         vsubps %zmm1, %zmm0, %zmm0
         vfmadd231ps %zmm0, %zmm0, %zmm2
         addq $$32, $1
         addq $$32, $2
         decq $3
         jnz 1b
         2:
         vextractf32x8 $$1, %zmm2, %ymm0
         vaddps %ymm0, %ymm2, %ymm2
         vextractf128 $$1, %ymm2, %xmm0
         vaddps %xmm0, %xmm2, %xmm2
         vmovhlps %xmm2, %xmm2, %xmm0
         vaddps %xmm0, %xmm2, %xmm2
         vshufps $$0x55, %xmm2, %xmm2, %xmm0
         vaddss %xmm0, %xmm2, %xmm2
         vmovd %xmm2, $0
         vzeroupper"
            : "=&r"(bits), "=r"(pa), "=r"(pb), "=r"(c)
            : "1"(a), "2"(b), "3"(blocks)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    acc = bits.unsafe_as(Float32)
    i = (blocks.to_i32) * 16
    while i < n
      diff = SIMD::BF16.to_f32_scalar(a[i]) - SIMD::BF16.to_f32_scalar(b[i])
      acc += diff * diff
      i += 1
    end
    acc
  end

  @[TargetFeature("+avx2,+fma")]
  def self.bf16_dot_f32_avx2_fma_k4(a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Float32
    blocks = (n // 8).to_u64
    consts = BF16_CONSTS_AVX2.to_unsafe
    bits = 0_u32
    pa = a
    pb = b
    c = blocks
    asm("vxorps %xmm2, %xmm2, %xmm2
         testq $3, $3
         jz 2f
         vmovdqu 0($7), %ymm6
         vpxor %ymm7, %ymm7, %ymm7
         vxorps %xmm8, %xmm8, %xmm8
         vxorps %xmm9, %xmm9, %xmm9
         vxorps %xmm10, %xmm10, %xmm10
         cmpq $$4, $3
         jb 3f
         4:
         vpmovzxwd ($1), %ymm0
         vpslld $$16, %ymm0, %ymm0
         vpand %ymm6, %ymm0, %ymm3
         vpcmpeqd %ymm7, %ymm3, %ymm3
         vpandn %ymm0, %ymm3, %ymm0
         vpmovzxwd ($2), %ymm1
         vpslld $$16, %ymm1, %ymm1
         vpand %ymm6, %ymm1, %ymm4
         vpcmpeqd %ymm7, %ymm4, %ymm4
         vpandn %ymm1, %ymm4, %ymm1
         vfmadd231ps %ymm1, %ymm0, %ymm2
         vpmovzxwd 16($1), %ymm0
         vpslld $$16, %ymm0, %ymm0
         vpand %ymm6, %ymm0, %ymm3
         vpcmpeqd %ymm7, %ymm3, %ymm3
         vpandn %ymm0, %ymm3, %ymm0
         vpmovzxwd 16($2), %ymm1
         vpslld $$16, %ymm1, %ymm1
         vpand %ymm6, %ymm1, %ymm4
         vpcmpeqd %ymm7, %ymm4, %ymm4
         vpandn %ymm1, %ymm4, %ymm1
         vfmadd231ps %ymm1, %ymm0, %ymm8
         vpmovzxwd 32($1), %ymm0
         vpslld $$16, %ymm0, %ymm0
         vpand %ymm6, %ymm0, %ymm3
         vpcmpeqd %ymm7, %ymm3, %ymm3
         vpandn %ymm0, %ymm3, %ymm0
         vpmovzxwd 32($2), %ymm1
         vpslld $$16, %ymm1, %ymm1
         vpand %ymm6, %ymm1, %ymm4
         vpcmpeqd %ymm7, %ymm4, %ymm4
         vpandn %ymm1, %ymm4, %ymm1
         vfmadd231ps %ymm1, %ymm0, %ymm9
         vpmovzxwd 48($1), %ymm0
         vpslld $$16, %ymm0, %ymm0
         vpand %ymm6, %ymm0, %ymm3
         vpcmpeqd %ymm7, %ymm3, %ymm3
         vpandn %ymm0, %ymm3, %ymm0
         vpmovzxwd 48($2), %ymm1
         vpslld $$16, %ymm1, %ymm1
         vpand %ymm6, %ymm1, %ymm4
         vpcmpeqd %ymm7, %ymm4, %ymm4
         vpandn %ymm1, %ymm4, %ymm1
         vfmadd231ps %ymm1, %ymm0, %ymm10
         addq $$64, $1
         addq $$64, $2
         subq $$4, $3
         cmpq $$4, $3
         jae 4b
         vaddps %ymm9, %ymm2, %ymm2
         vaddps %ymm10, %ymm8, %ymm8
         vaddps %ymm8, %ymm2, %ymm2
         3:
         testq $3, $3
         jz 2f
         1:
         vpmovzxwd ($1), %ymm0
         vpslld $$16, %ymm0, %ymm0
         vpand %ymm6, %ymm0, %ymm3
         vpcmpeqd %ymm7, %ymm3, %ymm3
         vpandn %ymm0, %ymm3, %ymm0
         vpmovzxwd ($2), %ymm1
         vpslld $$16, %ymm1, %ymm1
         vpand %ymm6, %ymm1, %ymm4
         vpcmpeqd %ymm7, %ymm4, %ymm4
         vpandn %ymm1, %ymm4, %ymm1
         vfmadd231ps %ymm1, %ymm0, %ymm2
         addq $$16, $1
         addq $$16, $2
         decq $3
         jnz 1b
         2:
         vextractf128 $$1, %ymm2, %xmm0
         vaddps %xmm0, %xmm2, %xmm2
         vmovhlps %xmm2, %xmm2, %xmm0
         vaddps %xmm0, %xmm2, %xmm2
         vshufps $$0x55, %xmm2, %xmm2, %xmm0
         vaddss %xmm0, %xmm2, %xmm2
         vmovd %xmm2, $0
         vzeroupper"
            : "=&r"(bits), "=r"(pa), "=r"(pb), "=r"(c)
            : "1"(a), "2"(b), "3"(blocks), "r"(consts)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    acc = bits.unsafe_as(Float32)
    i = (blocks.to_i32) * 8
    while i < n
      acc += SIMD::BF16.to_f32_daz_scalar(a[i]) * SIMD::BF16.to_f32_daz_scalar(b[i])
      i += 1
    end
    acc
  end

  @[TargetFeature("+avx2,+fma")]
  def self.bf16_dot_f32_avx2_fma_k8(a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Float32
    blocks = (n // 8).to_u64
    consts = BF16_CONSTS_AVX2.to_unsafe
    bits = 0_u32
    pa = a
    pb = b
    c = blocks
    asm("vxorps %xmm2, %xmm2, %xmm2
         testq $3, $3
         jz 2f
         vmovdqu 0($7), %ymm6
         vpxor %ymm7, %ymm7, %ymm7
         vxorps %xmm8, %xmm8, %xmm8
         vxorps %xmm9, %xmm9, %xmm9
         vxorps %xmm10, %xmm10, %xmm10
         vxorps %xmm11, %xmm11, %xmm11
         vxorps %xmm12, %xmm12, %xmm12
         vxorps %xmm13, %xmm13, %xmm13
         vxorps %xmm14, %xmm14, %xmm14
         cmpq $$8, $3
         jb 3f
         4:
         vpmovzxwd ($1), %ymm0
         vpslld $$16, %ymm0, %ymm0
         vpand %ymm6, %ymm0, %ymm3
         vpcmpeqd %ymm7, %ymm3, %ymm3
         vpandn %ymm0, %ymm3, %ymm0
         vpmovzxwd ($2), %ymm1
         vpslld $$16, %ymm1, %ymm1
         vpand %ymm6, %ymm1, %ymm4
         vpcmpeqd %ymm7, %ymm4, %ymm4
         vpandn %ymm1, %ymm4, %ymm1
         vfmadd231ps %ymm1, %ymm0, %ymm2
         vpmovzxwd 16($1), %ymm0
         vpslld $$16, %ymm0, %ymm0
         vpand %ymm6, %ymm0, %ymm3
         vpcmpeqd %ymm7, %ymm3, %ymm3
         vpandn %ymm0, %ymm3, %ymm0
         vpmovzxwd 16($2), %ymm1
         vpslld $$16, %ymm1, %ymm1
         vpand %ymm6, %ymm1, %ymm4
         vpcmpeqd %ymm7, %ymm4, %ymm4
         vpandn %ymm1, %ymm4, %ymm1
         vfmadd231ps %ymm1, %ymm0, %ymm8
         vpmovzxwd 32($1), %ymm0
         vpslld $$16, %ymm0, %ymm0
         vpand %ymm6, %ymm0, %ymm3
         vpcmpeqd %ymm7, %ymm3, %ymm3
         vpandn %ymm0, %ymm3, %ymm0
         vpmovzxwd 32($2), %ymm1
         vpslld $$16, %ymm1, %ymm1
         vpand %ymm6, %ymm1, %ymm4
         vpcmpeqd %ymm7, %ymm4, %ymm4
         vpandn %ymm1, %ymm4, %ymm1
         vfmadd231ps %ymm1, %ymm0, %ymm9
         vpmovzxwd 48($1), %ymm0
         vpslld $$16, %ymm0, %ymm0
         vpand %ymm6, %ymm0, %ymm3
         vpcmpeqd %ymm7, %ymm3, %ymm3
         vpandn %ymm0, %ymm3, %ymm0
         vpmovzxwd 48($2), %ymm1
         vpslld $$16, %ymm1, %ymm1
         vpand %ymm6, %ymm1, %ymm4
         vpcmpeqd %ymm7, %ymm4, %ymm4
         vpandn %ymm1, %ymm4, %ymm1
         vfmadd231ps %ymm1, %ymm0, %ymm10
         vpmovzxwd 64($1), %ymm0
         vpslld $$16, %ymm0, %ymm0
         vpand %ymm6, %ymm0, %ymm3
         vpcmpeqd %ymm7, %ymm3, %ymm3
         vpandn %ymm0, %ymm3, %ymm0
         vpmovzxwd 64($2), %ymm1
         vpslld $$16, %ymm1, %ymm1
         vpand %ymm6, %ymm1, %ymm4
         vpcmpeqd %ymm7, %ymm4, %ymm4
         vpandn %ymm1, %ymm4, %ymm1
         vfmadd231ps %ymm1, %ymm0, %ymm11
         vpmovzxwd 80($1), %ymm0
         vpslld $$16, %ymm0, %ymm0
         vpand %ymm6, %ymm0, %ymm3
         vpcmpeqd %ymm7, %ymm3, %ymm3
         vpandn %ymm0, %ymm3, %ymm0
         vpmovzxwd 80($2), %ymm1
         vpslld $$16, %ymm1, %ymm1
         vpand %ymm6, %ymm1, %ymm4
         vpcmpeqd %ymm7, %ymm4, %ymm4
         vpandn %ymm1, %ymm4, %ymm1
         vfmadd231ps %ymm1, %ymm0, %ymm12
         vpmovzxwd 96($1), %ymm0
         vpslld $$16, %ymm0, %ymm0
         vpand %ymm6, %ymm0, %ymm3
         vpcmpeqd %ymm7, %ymm3, %ymm3
         vpandn %ymm0, %ymm3, %ymm0
         vpmovzxwd 96($2), %ymm1
         vpslld $$16, %ymm1, %ymm1
         vpand %ymm6, %ymm1, %ymm4
         vpcmpeqd %ymm7, %ymm4, %ymm4
         vpandn %ymm1, %ymm4, %ymm1
         vfmadd231ps %ymm1, %ymm0, %ymm13
         vpmovzxwd 112($1), %ymm0
         vpslld $$16, %ymm0, %ymm0
         vpand %ymm6, %ymm0, %ymm3
         vpcmpeqd %ymm7, %ymm3, %ymm3
         vpandn %ymm0, %ymm3, %ymm0
         vpmovzxwd 112($2), %ymm1
         vpslld $$16, %ymm1, %ymm1
         vpand %ymm6, %ymm1, %ymm4
         vpcmpeqd %ymm7, %ymm4, %ymm4
         vpandn %ymm1, %ymm4, %ymm1
         vfmadd231ps %ymm1, %ymm0, %ymm14
         addq $$128, $1
         addq $$128, $2
         subq $$8, $3
         cmpq $$8, $3
         jae 4b
         vaddps %ymm11, %ymm2, %ymm2
         vaddps %ymm12, %ymm8, %ymm8
         vaddps %ymm13, %ymm9, %ymm9
         vaddps %ymm14, %ymm10, %ymm10
         vaddps %ymm9, %ymm2, %ymm2
         vaddps %ymm10, %ymm8, %ymm8
         vaddps %ymm8, %ymm2, %ymm2
         3:
         testq $3, $3
         jz 2f
         1:
         vpmovzxwd ($1), %ymm0
         vpslld $$16, %ymm0, %ymm0
         vpand %ymm6, %ymm0, %ymm3
         vpcmpeqd %ymm7, %ymm3, %ymm3
         vpandn %ymm0, %ymm3, %ymm0
         vpmovzxwd ($2), %ymm1
         vpslld $$16, %ymm1, %ymm1
         vpand %ymm6, %ymm1, %ymm4
         vpcmpeqd %ymm7, %ymm4, %ymm4
         vpandn %ymm1, %ymm4, %ymm1
         vfmadd231ps %ymm1, %ymm0, %ymm2
         addq $$16, $1
         addq $$16, $2
         decq $3
         jnz 1b
         2:
         vextractf128 $$1, %ymm2, %xmm0
         vaddps %xmm0, %xmm2, %xmm2
         vmovhlps %xmm2, %xmm2, %xmm0
         vaddps %xmm0, %xmm2, %xmm2
         vshufps $$0x55, %xmm2, %xmm2, %xmm0
         vaddss %xmm0, %xmm2, %xmm2
         vmovd %xmm2, $0
         vzeroupper"
            : "=&r"(bits), "=r"(pa), "=r"(pb), "=r"(c)
            : "1"(a), "2"(b), "3"(blocks), "r"(consts)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    acc = bits.unsafe_as(Float32)
    i = (blocks.to_i32) * 8
    while i < n
      acc += SIMD::BF16.to_f32_daz_scalar(a[i]) * SIMD::BF16.to_f32_daz_scalar(b[i])
      i += 1
    end
    acc
  end

  @[TargetFeature("+avx2")]
  def self.bf16_dot_f32_avx2_k4(a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Float32
    blocks = (n // 8).to_u64
    consts = BF16_CONSTS_AVX2.to_unsafe
    bits = 0_u32
    pa = a
    pb = b
    c = blocks
    asm("vxorps %xmm2, %xmm2, %xmm2
         testq $3, $3
         jz 2f
         vmovdqu 0($7), %ymm6
         vpxor %ymm7, %ymm7, %ymm7
         vxorps %xmm8, %xmm8, %xmm8
         vxorps %xmm9, %xmm9, %xmm9
         vxorps %xmm10, %xmm10, %xmm10
         cmpq $$4, $3
         jb 3f
         4:
         vpmovzxwd ($1), %ymm0
         vpslld $$16, %ymm0, %ymm0
         vpand %ymm6, %ymm0, %ymm3
         vpcmpeqd %ymm7, %ymm3, %ymm3
         vpandn %ymm0, %ymm3, %ymm0
         vpmovzxwd ($2), %ymm1
         vpslld $$16, %ymm1, %ymm1
         vpand %ymm6, %ymm1, %ymm4
         vpcmpeqd %ymm7, %ymm4, %ymm4
         vpandn %ymm1, %ymm4, %ymm1
         vmulps %ymm1, %ymm0, %ymm0
         vaddps %ymm0, %ymm2, %ymm2
         vpmovzxwd 16($1), %ymm0
         vpslld $$16, %ymm0, %ymm0
         vpand %ymm6, %ymm0, %ymm3
         vpcmpeqd %ymm7, %ymm3, %ymm3
         vpandn %ymm0, %ymm3, %ymm0
         vpmovzxwd 16($2), %ymm1
         vpslld $$16, %ymm1, %ymm1
         vpand %ymm6, %ymm1, %ymm4
         vpcmpeqd %ymm7, %ymm4, %ymm4
         vpandn %ymm1, %ymm4, %ymm1
         vmulps %ymm1, %ymm0, %ymm0
         vaddps %ymm0, %ymm8, %ymm8
         vpmovzxwd 32($1), %ymm0
         vpslld $$16, %ymm0, %ymm0
         vpand %ymm6, %ymm0, %ymm3
         vpcmpeqd %ymm7, %ymm3, %ymm3
         vpandn %ymm0, %ymm3, %ymm0
         vpmovzxwd 32($2), %ymm1
         vpslld $$16, %ymm1, %ymm1
         vpand %ymm6, %ymm1, %ymm4
         vpcmpeqd %ymm7, %ymm4, %ymm4
         vpandn %ymm1, %ymm4, %ymm1
         vmulps %ymm1, %ymm0, %ymm0
         vaddps %ymm0, %ymm9, %ymm9
         vpmovzxwd 48($1), %ymm0
         vpslld $$16, %ymm0, %ymm0
         vpand %ymm6, %ymm0, %ymm3
         vpcmpeqd %ymm7, %ymm3, %ymm3
         vpandn %ymm0, %ymm3, %ymm0
         vpmovzxwd 48($2), %ymm1
         vpslld $$16, %ymm1, %ymm1
         vpand %ymm6, %ymm1, %ymm4
         vpcmpeqd %ymm7, %ymm4, %ymm4
         vpandn %ymm1, %ymm4, %ymm1
         vmulps %ymm1, %ymm0, %ymm0
         vaddps %ymm0, %ymm10, %ymm10
         addq $$64, $1
         addq $$64, $2
         subq $$4, $3
         cmpq $$4, $3
         jae 4b
         vaddps %ymm9, %ymm2, %ymm2
         vaddps %ymm10, %ymm8, %ymm8
         vaddps %ymm8, %ymm2, %ymm2
         3:
         testq $3, $3
         jz 2f
         1:
         vpmovzxwd ($1), %ymm0
         vpslld $$16, %ymm0, %ymm0
         vpand %ymm6, %ymm0, %ymm3
         vpcmpeqd %ymm7, %ymm3, %ymm3
         vpandn %ymm0, %ymm3, %ymm0
         vpmovzxwd ($2), %ymm1
         vpslld $$16, %ymm1, %ymm1
         vpand %ymm6, %ymm1, %ymm4
         vpcmpeqd %ymm7, %ymm4, %ymm4
         vpandn %ymm1, %ymm4, %ymm1
         vmulps %ymm1, %ymm0, %ymm0
         vaddps %ymm0, %ymm2, %ymm2
         addq $$16, $1
         addq $$16, $2
         decq $3
         jnz 1b
         2:
         vextractf128 $$1, %ymm2, %xmm0
         vaddps %xmm0, %xmm2, %xmm2
         vmovhlps %xmm2, %xmm2, %xmm0
         vaddps %xmm0, %xmm2, %xmm2
         vshufps $$0x55, %xmm2, %xmm2, %xmm0
         vaddss %xmm0, %xmm2, %xmm2
         vmovd %xmm2, $0
         vzeroupper"
            : "=&r"(bits), "=r"(pa), "=r"(pb), "=r"(c)
            : "1"(a), "2"(b), "3"(blocks), "r"(consts)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    acc = bits.unsafe_as(Float32)
    i = (blocks.to_i32) * 8
    while i < n
      acc += SIMD::BF16.to_f32_daz_scalar(a[i]) * SIMD::BF16.to_f32_daz_scalar(b[i])
      i += 1
    end
    acc
  end

  @[TargetFeature("+avx2")]
  def self.bf16_dot_f32_avx2_k8(a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Float32
    blocks = (n // 8).to_u64
    consts = BF16_CONSTS_AVX2.to_unsafe
    bits = 0_u32
    pa = a
    pb = b
    c = blocks
    asm("vxorps %xmm2, %xmm2, %xmm2
         testq $3, $3
         jz 2f
         vmovdqu 0($7), %ymm6
         vpxor %ymm7, %ymm7, %ymm7
         vxorps %xmm8, %xmm8, %xmm8
         vxorps %xmm9, %xmm9, %xmm9
         vxorps %xmm10, %xmm10, %xmm10
         vxorps %xmm11, %xmm11, %xmm11
         vxorps %xmm12, %xmm12, %xmm12
         vxorps %xmm13, %xmm13, %xmm13
         vxorps %xmm14, %xmm14, %xmm14
         cmpq $$8, $3
         jb 3f
         4:
         vpmovzxwd ($1), %ymm0
         vpslld $$16, %ymm0, %ymm0
         vpand %ymm6, %ymm0, %ymm3
         vpcmpeqd %ymm7, %ymm3, %ymm3
         vpandn %ymm0, %ymm3, %ymm0
         vpmovzxwd ($2), %ymm1
         vpslld $$16, %ymm1, %ymm1
         vpand %ymm6, %ymm1, %ymm4
         vpcmpeqd %ymm7, %ymm4, %ymm4
         vpandn %ymm1, %ymm4, %ymm1
         vmulps %ymm1, %ymm0, %ymm0
         vaddps %ymm0, %ymm2, %ymm2
         vpmovzxwd 16($1), %ymm0
         vpslld $$16, %ymm0, %ymm0
         vpand %ymm6, %ymm0, %ymm3
         vpcmpeqd %ymm7, %ymm3, %ymm3
         vpandn %ymm0, %ymm3, %ymm0
         vpmovzxwd 16($2), %ymm1
         vpslld $$16, %ymm1, %ymm1
         vpand %ymm6, %ymm1, %ymm4
         vpcmpeqd %ymm7, %ymm4, %ymm4
         vpandn %ymm1, %ymm4, %ymm1
         vmulps %ymm1, %ymm0, %ymm0
         vaddps %ymm0, %ymm8, %ymm8
         vpmovzxwd 32($1), %ymm0
         vpslld $$16, %ymm0, %ymm0
         vpand %ymm6, %ymm0, %ymm3
         vpcmpeqd %ymm7, %ymm3, %ymm3
         vpandn %ymm0, %ymm3, %ymm0
         vpmovzxwd 32($2), %ymm1
         vpslld $$16, %ymm1, %ymm1
         vpand %ymm6, %ymm1, %ymm4
         vpcmpeqd %ymm7, %ymm4, %ymm4
         vpandn %ymm1, %ymm4, %ymm1
         vmulps %ymm1, %ymm0, %ymm0
         vaddps %ymm0, %ymm9, %ymm9
         vpmovzxwd 48($1), %ymm0
         vpslld $$16, %ymm0, %ymm0
         vpand %ymm6, %ymm0, %ymm3
         vpcmpeqd %ymm7, %ymm3, %ymm3
         vpandn %ymm0, %ymm3, %ymm0
         vpmovzxwd 48($2), %ymm1
         vpslld $$16, %ymm1, %ymm1
         vpand %ymm6, %ymm1, %ymm4
         vpcmpeqd %ymm7, %ymm4, %ymm4
         vpandn %ymm1, %ymm4, %ymm1
         vmulps %ymm1, %ymm0, %ymm0
         vaddps %ymm0, %ymm10, %ymm10
         vpmovzxwd 64($1), %ymm0
         vpslld $$16, %ymm0, %ymm0
         vpand %ymm6, %ymm0, %ymm3
         vpcmpeqd %ymm7, %ymm3, %ymm3
         vpandn %ymm0, %ymm3, %ymm0
         vpmovzxwd 64($2), %ymm1
         vpslld $$16, %ymm1, %ymm1
         vpand %ymm6, %ymm1, %ymm4
         vpcmpeqd %ymm7, %ymm4, %ymm4
         vpandn %ymm1, %ymm4, %ymm1
         vmulps %ymm1, %ymm0, %ymm0
         vaddps %ymm0, %ymm11, %ymm11
         vpmovzxwd 80($1), %ymm0
         vpslld $$16, %ymm0, %ymm0
         vpand %ymm6, %ymm0, %ymm3
         vpcmpeqd %ymm7, %ymm3, %ymm3
         vpandn %ymm0, %ymm3, %ymm0
         vpmovzxwd 80($2), %ymm1
         vpslld $$16, %ymm1, %ymm1
         vpand %ymm6, %ymm1, %ymm4
         vpcmpeqd %ymm7, %ymm4, %ymm4
         vpandn %ymm1, %ymm4, %ymm1
         vmulps %ymm1, %ymm0, %ymm0
         vaddps %ymm0, %ymm12, %ymm12
         vpmovzxwd 96($1), %ymm0
         vpslld $$16, %ymm0, %ymm0
         vpand %ymm6, %ymm0, %ymm3
         vpcmpeqd %ymm7, %ymm3, %ymm3
         vpandn %ymm0, %ymm3, %ymm0
         vpmovzxwd 96($2), %ymm1
         vpslld $$16, %ymm1, %ymm1
         vpand %ymm6, %ymm1, %ymm4
         vpcmpeqd %ymm7, %ymm4, %ymm4
         vpandn %ymm1, %ymm4, %ymm1
         vmulps %ymm1, %ymm0, %ymm0
         vaddps %ymm0, %ymm13, %ymm13
         vpmovzxwd 112($1), %ymm0
         vpslld $$16, %ymm0, %ymm0
         vpand %ymm6, %ymm0, %ymm3
         vpcmpeqd %ymm7, %ymm3, %ymm3
         vpandn %ymm0, %ymm3, %ymm0
         vpmovzxwd 112($2), %ymm1
         vpslld $$16, %ymm1, %ymm1
         vpand %ymm6, %ymm1, %ymm4
         vpcmpeqd %ymm7, %ymm4, %ymm4
         vpandn %ymm1, %ymm4, %ymm1
         vmulps %ymm1, %ymm0, %ymm0
         vaddps %ymm0, %ymm14, %ymm14
         addq $$128, $1
         addq $$128, $2
         subq $$8, $3
         cmpq $$8, $3
         jae 4b
         vaddps %ymm11, %ymm2, %ymm2
         vaddps %ymm12, %ymm8, %ymm8
         vaddps %ymm13, %ymm9, %ymm9
         vaddps %ymm14, %ymm10, %ymm10
         vaddps %ymm9, %ymm2, %ymm2
         vaddps %ymm10, %ymm8, %ymm8
         vaddps %ymm8, %ymm2, %ymm2
         3:
         testq $3, $3
         jz 2f
         1:
         vpmovzxwd ($1), %ymm0
         vpslld $$16, %ymm0, %ymm0
         vpand %ymm6, %ymm0, %ymm3
         vpcmpeqd %ymm7, %ymm3, %ymm3
         vpandn %ymm0, %ymm3, %ymm0
         vpmovzxwd ($2), %ymm1
         vpslld $$16, %ymm1, %ymm1
         vpand %ymm6, %ymm1, %ymm4
         vpcmpeqd %ymm7, %ymm4, %ymm4
         vpandn %ymm1, %ymm4, %ymm1
         vmulps %ymm1, %ymm0, %ymm0
         vaddps %ymm0, %ymm2, %ymm2
         addq $$16, $1
         addq $$16, $2
         decq $3
         jnz 1b
         2:
         vextractf128 $$1, %ymm2, %xmm0
         vaddps %xmm0, %xmm2, %xmm2
         vmovhlps %xmm2, %xmm2, %xmm0
         vaddps %xmm0, %xmm2, %xmm2
         vshufps $$0x55, %xmm2, %xmm2, %xmm0
         vaddss %xmm0, %xmm2, %xmm2
         vmovd %xmm2, $0
         vzeroupper"
            : "=&r"(bits), "=r"(pa), "=r"(pb), "=r"(c)
            : "1"(a), "2"(b), "3"(blocks), "r"(consts)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    acc = bits.unsafe_as(Float32)
    i = (blocks.to_i32) * 8
    while i < n
      acc += SIMD::BF16.to_f32_daz_scalar(a[i]) * SIMD::BF16.to_f32_daz_scalar(b[i])
      i += 1
    end
    acc
  end

  @[TargetFeature("+avx2,+fma")]
  def self.bf16_l2_squared_f32_avx2_fma_k4(a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Float32
    blocks = (n // 8).to_u64
    bits = 0_u32
    pa = a
    pb = b
    c = blocks
    asm("vxorps %xmm2, %xmm2, %xmm2
         testq $3, $3
         jz 2f
         vxorps %xmm8, %xmm8, %xmm8
         vxorps %xmm9, %xmm9, %xmm9
         vxorps %xmm10, %xmm10, %xmm10
         cmpq $$4, $3
         jb 3f
         4:
         vpmovzxwd ($1), %ymm0
         vpslld $$16, %ymm0, %ymm0
         vpmovzxwd ($2), %ymm1
         vpslld $$16, %ymm1, %ymm1
         vsubps %ymm1, %ymm0, %ymm0
         vfmadd231ps %ymm0, %ymm0, %ymm2
         vpmovzxwd 16($1), %ymm0
         vpslld $$16, %ymm0, %ymm0
         vpmovzxwd 16($2), %ymm1
         vpslld $$16, %ymm1, %ymm1
         vsubps %ymm1, %ymm0, %ymm0
         vfmadd231ps %ymm0, %ymm0, %ymm8
         vpmovzxwd 32($1), %ymm0
         vpslld $$16, %ymm0, %ymm0
         vpmovzxwd 32($2), %ymm1
         vpslld $$16, %ymm1, %ymm1
         vsubps %ymm1, %ymm0, %ymm0
         vfmadd231ps %ymm0, %ymm0, %ymm9
         vpmovzxwd 48($1), %ymm0
         vpslld $$16, %ymm0, %ymm0
         vpmovzxwd 48($2), %ymm1
         vpslld $$16, %ymm1, %ymm1
         vsubps %ymm1, %ymm0, %ymm0
         vfmadd231ps %ymm0, %ymm0, %ymm10
         addq $$64, $1
         addq $$64, $2
         subq $$4, $3
         cmpq $$4, $3
         jae 4b
         vaddps %ymm9, %ymm2, %ymm2
         vaddps %ymm10, %ymm8, %ymm8
         vaddps %ymm8, %ymm2, %ymm2
         3:
         testq $3, $3
         jz 2f
         1:
         vpmovzxwd ($1), %ymm0
         vpslld $$16, %ymm0, %ymm0
         vpmovzxwd ($2), %ymm1
         vpslld $$16, %ymm1, %ymm1
         vsubps %ymm1, %ymm0, %ymm0
         vfmadd231ps %ymm0, %ymm0, %ymm2
         addq $$16, $1
         addq $$16, $2
         decq $3
         jnz 1b
         2:
         vextractf128 $$1, %ymm2, %xmm0
         vaddps %xmm0, %xmm2, %xmm2
         vmovhlps %xmm2, %xmm2, %xmm0
         vaddps %xmm0, %xmm2, %xmm2
         vshufps $$0x55, %xmm2, %xmm2, %xmm0
         vaddss %xmm0, %xmm2, %xmm2
         vmovd %xmm2, $0
         vzeroupper"
            : "=&r"(bits), "=r"(pa), "=r"(pb), "=r"(c)
            : "1"(a), "2"(b), "3"(blocks)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    acc = bits.unsafe_as(Float32)
    i = (blocks.to_i32) * 8
    while i < n
      diff = SIMD::BF16.to_f32_scalar(a[i]) - SIMD::BF16.to_f32_scalar(b[i])
      acc += diff * diff
      i += 1
    end
    acc
  end

  @[TargetFeature("+avx2,+fma")]
  def self.bf16_l2_squared_f32_avx2_fma_k8(a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Float32
    blocks = (n // 8).to_u64
    bits = 0_u32
    pa = a
    pb = b
    c = blocks
    asm("vxorps %xmm2, %xmm2, %xmm2
         testq $3, $3
         jz 2f
         vxorps %xmm8, %xmm8, %xmm8
         vxorps %xmm9, %xmm9, %xmm9
         vxorps %xmm10, %xmm10, %xmm10
         vxorps %xmm11, %xmm11, %xmm11
         vxorps %xmm12, %xmm12, %xmm12
         vxorps %xmm13, %xmm13, %xmm13
         vxorps %xmm14, %xmm14, %xmm14
         cmpq $$8, $3
         jb 3f
         4:
         vpmovzxwd ($1), %ymm0
         vpslld $$16, %ymm0, %ymm0
         vpmovzxwd ($2), %ymm1
         vpslld $$16, %ymm1, %ymm1
         vsubps %ymm1, %ymm0, %ymm0
         vfmadd231ps %ymm0, %ymm0, %ymm2
         vpmovzxwd 16($1), %ymm0
         vpslld $$16, %ymm0, %ymm0
         vpmovzxwd 16($2), %ymm1
         vpslld $$16, %ymm1, %ymm1
         vsubps %ymm1, %ymm0, %ymm0
         vfmadd231ps %ymm0, %ymm0, %ymm8
         vpmovzxwd 32($1), %ymm0
         vpslld $$16, %ymm0, %ymm0
         vpmovzxwd 32($2), %ymm1
         vpslld $$16, %ymm1, %ymm1
         vsubps %ymm1, %ymm0, %ymm0
         vfmadd231ps %ymm0, %ymm0, %ymm9
         vpmovzxwd 48($1), %ymm0
         vpslld $$16, %ymm0, %ymm0
         vpmovzxwd 48($2), %ymm1
         vpslld $$16, %ymm1, %ymm1
         vsubps %ymm1, %ymm0, %ymm0
         vfmadd231ps %ymm0, %ymm0, %ymm10
         vpmovzxwd 64($1), %ymm0
         vpslld $$16, %ymm0, %ymm0
         vpmovzxwd 64($2), %ymm1
         vpslld $$16, %ymm1, %ymm1
         vsubps %ymm1, %ymm0, %ymm0
         vfmadd231ps %ymm0, %ymm0, %ymm11
         vpmovzxwd 80($1), %ymm0
         vpslld $$16, %ymm0, %ymm0
         vpmovzxwd 80($2), %ymm1
         vpslld $$16, %ymm1, %ymm1
         vsubps %ymm1, %ymm0, %ymm0
         vfmadd231ps %ymm0, %ymm0, %ymm12
         vpmovzxwd 96($1), %ymm0
         vpslld $$16, %ymm0, %ymm0
         vpmovzxwd 96($2), %ymm1
         vpslld $$16, %ymm1, %ymm1
         vsubps %ymm1, %ymm0, %ymm0
         vfmadd231ps %ymm0, %ymm0, %ymm13
         vpmovzxwd 112($1), %ymm0
         vpslld $$16, %ymm0, %ymm0
         vpmovzxwd 112($2), %ymm1
         vpslld $$16, %ymm1, %ymm1
         vsubps %ymm1, %ymm0, %ymm0
         vfmadd231ps %ymm0, %ymm0, %ymm14
         addq $$128, $1
         addq $$128, $2
         subq $$8, $3
         cmpq $$8, $3
         jae 4b
         vaddps %ymm11, %ymm2, %ymm2
         vaddps %ymm12, %ymm8, %ymm8
         vaddps %ymm13, %ymm9, %ymm9
         vaddps %ymm14, %ymm10, %ymm10
         vaddps %ymm9, %ymm2, %ymm2
         vaddps %ymm10, %ymm8, %ymm8
         vaddps %ymm8, %ymm2, %ymm2
         3:
         testq $3, $3
         jz 2f
         1:
         vpmovzxwd ($1), %ymm0
         vpslld $$16, %ymm0, %ymm0
         vpmovzxwd ($2), %ymm1
         vpslld $$16, %ymm1, %ymm1
         vsubps %ymm1, %ymm0, %ymm0
         vfmadd231ps %ymm0, %ymm0, %ymm2
         addq $$16, $1
         addq $$16, $2
         decq $3
         jnz 1b
         2:
         vextractf128 $$1, %ymm2, %xmm0
         vaddps %xmm0, %xmm2, %xmm2
         vmovhlps %xmm2, %xmm2, %xmm0
         vaddps %xmm0, %xmm2, %xmm2
         vshufps $$0x55, %xmm2, %xmm2, %xmm0
         vaddss %xmm0, %xmm2, %xmm2
         vmovd %xmm2, $0
         vzeroupper"
            : "=&r"(bits), "=r"(pa), "=r"(pb), "=r"(c)
            : "1"(a), "2"(b), "3"(blocks)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    acc = bits.unsafe_as(Float32)
    i = (blocks.to_i32) * 8
    while i < n
      diff = SIMD::BF16.to_f32_scalar(a[i]) - SIMD::BF16.to_f32_scalar(b[i])
      acc += diff * diff
      i += 1
    end
    acc
  end

  @[TargetFeature("+avx2")]
  def self.bf16_l2_squared_f32_avx2_k4(a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Float32
    blocks = (n // 8).to_u64
    bits = 0_u32
    pa = a
    pb = b
    c = blocks
    asm("vxorps %xmm2, %xmm2, %xmm2
         testq $3, $3
         jz 2f
         vxorps %xmm8, %xmm8, %xmm8
         vxorps %xmm9, %xmm9, %xmm9
         vxorps %xmm10, %xmm10, %xmm10
         cmpq $$4, $3
         jb 3f
         4:
         vpmovzxwd ($1), %ymm0
         vpslld $$16, %ymm0, %ymm0
         vpmovzxwd ($2), %ymm1
         vpslld $$16, %ymm1, %ymm1
         vsubps %ymm1, %ymm0, %ymm0
         vmulps %ymm0, %ymm0, %ymm0
         vaddps %ymm0, %ymm2, %ymm2
         vpmovzxwd 16($1), %ymm0
         vpslld $$16, %ymm0, %ymm0
         vpmovzxwd 16($2), %ymm1
         vpslld $$16, %ymm1, %ymm1
         vsubps %ymm1, %ymm0, %ymm0
         vmulps %ymm0, %ymm0, %ymm0
         vaddps %ymm0, %ymm8, %ymm8
         vpmovzxwd 32($1), %ymm0
         vpslld $$16, %ymm0, %ymm0
         vpmovzxwd 32($2), %ymm1
         vpslld $$16, %ymm1, %ymm1
         vsubps %ymm1, %ymm0, %ymm0
         vmulps %ymm0, %ymm0, %ymm0
         vaddps %ymm0, %ymm9, %ymm9
         vpmovzxwd 48($1), %ymm0
         vpslld $$16, %ymm0, %ymm0
         vpmovzxwd 48($2), %ymm1
         vpslld $$16, %ymm1, %ymm1
         vsubps %ymm1, %ymm0, %ymm0
         vmulps %ymm0, %ymm0, %ymm0
         vaddps %ymm0, %ymm10, %ymm10
         addq $$64, $1
         addq $$64, $2
         subq $$4, $3
         cmpq $$4, $3
         jae 4b
         vaddps %ymm9, %ymm2, %ymm2
         vaddps %ymm10, %ymm8, %ymm8
         vaddps %ymm8, %ymm2, %ymm2
         3:
         testq $3, $3
         jz 2f
         1:
         vpmovzxwd ($1), %ymm0
         vpslld $$16, %ymm0, %ymm0
         vpmovzxwd ($2), %ymm1
         vpslld $$16, %ymm1, %ymm1
         vsubps %ymm1, %ymm0, %ymm0
         vmulps %ymm0, %ymm0, %ymm0
         vaddps %ymm0, %ymm2, %ymm2
         addq $$16, $1
         addq $$16, $2
         decq $3
         jnz 1b
         2:
         vextractf128 $$1, %ymm2, %xmm0
         vaddps %xmm0, %xmm2, %xmm2
         vmovhlps %xmm2, %xmm2, %xmm0
         vaddps %xmm0, %xmm2, %xmm2
         vshufps $$0x55, %xmm2, %xmm2, %xmm0
         vaddss %xmm0, %xmm2, %xmm2
         vmovd %xmm2, $0
         vzeroupper"
            : "=&r"(bits), "=r"(pa), "=r"(pb), "=r"(c)
            : "1"(a), "2"(b), "3"(blocks)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    acc = bits.unsafe_as(Float32)
    i = (blocks.to_i32) * 8
    while i < n
      diff = SIMD::BF16.to_f32_scalar(a[i]) - SIMD::BF16.to_f32_scalar(b[i])
      acc += diff * diff
      i += 1
    end
    acc
  end

  @[TargetFeature("+avx2")]
  def self.bf16_l2_squared_f32_avx2_k8(a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Float32
    blocks = (n // 8).to_u64
    bits = 0_u32
    pa = a
    pb = b
    c = blocks
    asm("vxorps %xmm2, %xmm2, %xmm2
         testq $3, $3
         jz 2f
         vxorps %xmm8, %xmm8, %xmm8
         vxorps %xmm9, %xmm9, %xmm9
         vxorps %xmm10, %xmm10, %xmm10
         vxorps %xmm11, %xmm11, %xmm11
         vxorps %xmm12, %xmm12, %xmm12
         vxorps %xmm13, %xmm13, %xmm13
         vxorps %xmm14, %xmm14, %xmm14
         cmpq $$8, $3
         jb 3f
         4:
         vpmovzxwd ($1), %ymm0
         vpslld $$16, %ymm0, %ymm0
         vpmovzxwd ($2), %ymm1
         vpslld $$16, %ymm1, %ymm1
         vsubps %ymm1, %ymm0, %ymm0
         vmulps %ymm0, %ymm0, %ymm0
         vaddps %ymm0, %ymm2, %ymm2
         vpmovzxwd 16($1), %ymm0
         vpslld $$16, %ymm0, %ymm0
         vpmovzxwd 16($2), %ymm1
         vpslld $$16, %ymm1, %ymm1
         vsubps %ymm1, %ymm0, %ymm0
         vmulps %ymm0, %ymm0, %ymm0
         vaddps %ymm0, %ymm8, %ymm8
         vpmovzxwd 32($1), %ymm0
         vpslld $$16, %ymm0, %ymm0
         vpmovzxwd 32($2), %ymm1
         vpslld $$16, %ymm1, %ymm1
         vsubps %ymm1, %ymm0, %ymm0
         vmulps %ymm0, %ymm0, %ymm0
         vaddps %ymm0, %ymm9, %ymm9
         vpmovzxwd 48($1), %ymm0
         vpslld $$16, %ymm0, %ymm0
         vpmovzxwd 48($2), %ymm1
         vpslld $$16, %ymm1, %ymm1
         vsubps %ymm1, %ymm0, %ymm0
         vmulps %ymm0, %ymm0, %ymm0
         vaddps %ymm0, %ymm10, %ymm10
         vpmovzxwd 64($1), %ymm0
         vpslld $$16, %ymm0, %ymm0
         vpmovzxwd 64($2), %ymm1
         vpslld $$16, %ymm1, %ymm1
         vsubps %ymm1, %ymm0, %ymm0
         vmulps %ymm0, %ymm0, %ymm0
         vaddps %ymm0, %ymm11, %ymm11
         vpmovzxwd 80($1), %ymm0
         vpslld $$16, %ymm0, %ymm0
         vpmovzxwd 80($2), %ymm1
         vpslld $$16, %ymm1, %ymm1
         vsubps %ymm1, %ymm0, %ymm0
         vmulps %ymm0, %ymm0, %ymm0
         vaddps %ymm0, %ymm12, %ymm12
         vpmovzxwd 96($1), %ymm0
         vpslld $$16, %ymm0, %ymm0
         vpmovzxwd 96($2), %ymm1
         vpslld $$16, %ymm1, %ymm1
         vsubps %ymm1, %ymm0, %ymm0
         vmulps %ymm0, %ymm0, %ymm0
         vaddps %ymm0, %ymm13, %ymm13
         vpmovzxwd 112($1), %ymm0
         vpslld $$16, %ymm0, %ymm0
         vpmovzxwd 112($2), %ymm1
         vpslld $$16, %ymm1, %ymm1
         vsubps %ymm1, %ymm0, %ymm0
         vmulps %ymm0, %ymm0, %ymm0
         vaddps %ymm0, %ymm14, %ymm14
         addq $$128, $1
         addq $$128, $2
         subq $$8, $3
         cmpq $$8, $3
         jae 4b
         vaddps %ymm11, %ymm2, %ymm2
         vaddps %ymm12, %ymm8, %ymm8
         vaddps %ymm13, %ymm9, %ymm9
         vaddps %ymm14, %ymm10, %ymm10
         vaddps %ymm9, %ymm2, %ymm2
         vaddps %ymm10, %ymm8, %ymm8
         vaddps %ymm8, %ymm2, %ymm2
         3:
         testq $3, $3
         jz 2f
         1:
         vpmovzxwd ($1), %ymm0
         vpslld $$16, %ymm0, %ymm0
         vpmovzxwd ($2), %ymm1
         vpslld $$16, %ymm1, %ymm1
         vsubps %ymm1, %ymm0, %ymm0
         vmulps %ymm0, %ymm0, %ymm0
         vaddps %ymm0, %ymm2, %ymm2
         addq $$16, $1
         addq $$16, $2
         decq $3
         jnz 1b
         2:
         vextractf128 $$1, %ymm2, %xmm0
         vaddps %xmm0, %xmm2, %xmm2
         vmovhlps %xmm2, %xmm2, %xmm0
         vaddps %xmm0, %xmm2, %xmm2
         vshufps $$0x55, %xmm2, %xmm2, %xmm0
         vaddss %xmm0, %xmm2, %xmm2
         vmovd %xmm2, $0
         vzeroupper"
            : "=&r"(bits), "=r"(pa), "=r"(pb), "=r"(c)
            : "1"(a), "2"(b), "3"(blocks)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    acc = bits.unsafe_as(Float32)
    i = (blocks.to_i32) * 8
    while i < n
      diff = SIMD::BF16.to_f32_scalar(a[i]) - SIMD::BF16.to_f32_scalar(b[i])
      acc += diff * diff
      i += 1
    end
    acc
  end

  def self.bf16_dot_f32_sse2_k4(a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Float32
    blocks = (n // 4).to_u64
    consts = BF16_CONSTS_AVX2.to_unsafe
    bits = 0_u32
    pa = a
    pb = b
    c = blocks
    asm("xorps %xmm2, %xmm2
         testq $3, $3
         jz 2f
         movdqu 0($7), %xmm6
         pxor %xmm7, %xmm7
         xorps %xmm8, %xmm8
         xorps %xmm9, %xmm9
         xorps %xmm10, %xmm10
         cmpq $$4, $3
         jb 3f
         4:
         movq ($1), %xmm3
         movdqa %xmm7, %xmm0
         punpcklwd %xmm3, %xmm0
         movdqa %xmm0, %xmm4
         pand %xmm6, %xmm4
         pcmpeqd %xmm7, %xmm4
         pandn %xmm0, %xmm4
         movq ($2), %xmm3
         movdqa %xmm7, %xmm1
         punpcklwd %xmm3, %xmm1
         movdqa %xmm1, %xmm5
         pand %xmm6, %xmm5
         pcmpeqd %xmm7, %xmm5
         pandn %xmm1, %xmm5
         mulps %xmm5, %xmm4
         addps %xmm4, %xmm2
         movq 8($1), %xmm3
         movdqa %xmm7, %xmm0
         punpcklwd %xmm3, %xmm0
         movdqa %xmm0, %xmm4
         pand %xmm6, %xmm4
         pcmpeqd %xmm7, %xmm4
         pandn %xmm0, %xmm4
         movq 8($2), %xmm3
         movdqa %xmm7, %xmm1
         punpcklwd %xmm3, %xmm1
         movdqa %xmm1, %xmm5
         pand %xmm6, %xmm5
         pcmpeqd %xmm7, %xmm5
         pandn %xmm1, %xmm5
         mulps %xmm5, %xmm4
         addps %xmm4, %xmm8
         movq 16($1), %xmm3
         movdqa %xmm7, %xmm0
         punpcklwd %xmm3, %xmm0
         movdqa %xmm0, %xmm4
         pand %xmm6, %xmm4
         pcmpeqd %xmm7, %xmm4
         pandn %xmm0, %xmm4
         movq 16($2), %xmm3
         movdqa %xmm7, %xmm1
         punpcklwd %xmm3, %xmm1
         movdqa %xmm1, %xmm5
         pand %xmm6, %xmm5
         pcmpeqd %xmm7, %xmm5
         pandn %xmm1, %xmm5
         mulps %xmm5, %xmm4
         addps %xmm4, %xmm9
         movq 24($1), %xmm3
         movdqa %xmm7, %xmm0
         punpcklwd %xmm3, %xmm0
         movdqa %xmm0, %xmm4
         pand %xmm6, %xmm4
         pcmpeqd %xmm7, %xmm4
         pandn %xmm0, %xmm4
         movq 24($2), %xmm3
         movdqa %xmm7, %xmm1
         punpcklwd %xmm3, %xmm1
         movdqa %xmm1, %xmm5
         pand %xmm6, %xmm5
         pcmpeqd %xmm7, %xmm5
         pandn %xmm1, %xmm5
         mulps %xmm5, %xmm4
         addps %xmm4, %xmm10
         addq $$32, $1
         addq $$32, $2
         subq $$4, $3
         cmpq $$4, $3
         jae 4b
         addps %xmm9, %xmm2
         addps %xmm10, %xmm8
         addps %xmm8, %xmm2
         3:
         testq $3, $3
         jz 2f
         1:
         movq ($1), %xmm3
         movdqa %xmm7, %xmm0
         punpcklwd %xmm3, %xmm0
         movdqa %xmm0, %xmm4
         pand %xmm6, %xmm4
         pcmpeqd %xmm7, %xmm4
         pandn %xmm0, %xmm4
         movq ($2), %xmm3
         movdqa %xmm7, %xmm1
         punpcklwd %xmm3, %xmm1
         movdqa %xmm1, %xmm5
         pand %xmm6, %xmm5
         pcmpeqd %xmm7, %xmm5
         pandn %xmm1, %xmm5
         mulps %xmm5, %xmm4
         addps %xmm4, %xmm2
         addq $$8, $1
         addq $$8, $2
         decq $3
         jnz 1b
         2:
         movhlps %xmm2, %xmm0
         addps %xmm0, %xmm2
         pshufd $$0x55, %xmm2, %xmm0
         addss %xmm0, %xmm2
         movd %xmm2, $0"
            : "=&r"(bits), "=r"(pa), "=r"(pb), "=r"(c)
            : "1"(a), "2"(b), "3"(blocks), "r"(consts)
            : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "cc", "memory" : "volatile")
    acc = bits.unsafe_as(Float32)
    i = (blocks.to_i32) * 4
    while i < n
      acc += SIMD::BF16.to_f32_daz_scalar(a[i]) * SIMD::BF16.to_f32_daz_scalar(b[i])
      i += 1
    end
    acc
  end

  def self.bf16_dot_f32_sse2_k8(a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Float32
    blocks = (n // 4).to_u64
    consts = BF16_CONSTS_AVX2.to_unsafe
    bits = 0_u32
    pa = a
    pb = b
    c = blocks
    asm("xorps %xmm2, %xmm2
         testq $3, $3
         jz 2f
         movdqu 0($7), %xmm6
         pxor %xmm7, %xmm7
         xorps %xmm8, %xmm8
         xorps %xmm9, %xmm9
         xorps %xmm10, %xmm10
         xorps %xmm11, %xmm11
         xorps %xmm12, %xmm12
         xorps %xmm13, %xmm13
         xorps %xmm14, %xmm14
         cmpq $$8, $3
         jb 3f
         4:
         movq ($1), %xmm3
         movdqa %xmm7, %xmm0
         punpcklwd %xmm3, %xmm0
         movdqa %xmm0, %xmm4
         pand %xmm6, %xmm4
         pcmpeqd %xmm7, %xmm4
         pandn %xmm0, %xmm4
         movq ($2), %xmm3
         movdqa %xmm7, %xmm1
         punpcklwd %xmm3, %xmm1
         movdqa %xmm1, %xmm5
         pand %xmm6, %xmm5
         pcmpeqd %xmm7, %xmm5
         pandn %xmm1, %xmm5
         mulps %xmm5, %xmm4
         addps %xmm4, %xmm2
         movq 8($1), %xmm3
         movdqa %xmm7, %xmm0
         punpcklwd %xmm3, %xmm0
         movdqa %xmm0, %xmm4
         pand %xmm6, %xmm4
         pcmpeqd %xmm7, %xmm4
         pandn %xmm0, %xmm4
         movq 8($2), %xmm3
         movdqa %xmm7, %xmm1
         punpcklwd %xmm3, %xmm1
         movdqa %xmm1, %xmm5
         pand %xmm6, %xmm5
         pcmpeqd %xmm7, %xmm5
         pandn %xmm1, %xmm5
         mulps %xmm5, %xmm4
         addps %xmm4, %xmm8
         movq 16($1), %xmm3
         movdqa %xmm7, %xmm0
         punpcklwd %xmm3, %xmm0
         movdqa %xmm0, %xmm4
         pand %xmm6, %xmm4
         pcmpeqd %xmm7, %xmm4
         pandn %xmm0, %xmm4
         movq 16($2), %xmm3
         movdqa %xmm7, %xmm1
         punpcklwd %xmm3, %xmm1
         movdqa %xmm1, %xmm5
         pand %xmm6, %xmm5
         pcmpeqd %xmm7, %xmm5
         pandn %xmm1, %xmm5
         mulps %xmm5, %xmm4
         addps %xmm4, %xmm9
         movq 24($1), %xmm3
         movdqa %xmm7, %xmm0
         punpcklwd %xmm3, %xmm0
         movdqa %xmm0, %xmm4
         pand %xmm6, %xmm4
         pcmpeqd %xmm7, %xmm4
         pandn %xmm0, %xmm4
         movq 24($2), %xmm3
         movdqa %xmm7, %xmm1
         punpcklwd %xmm3, %xmm1
         movdqa %xmm1, %xmm5
         pand %xmm6, %xmm5
         pcmpeqd %xmm7, %xmm5
         pandn %xmm1, %xmm5
         mulps %xmm5, %xmm4
         addps %xmm4, %xmm10
         movq 32($1), %xmm3
         movdqa %xmm7, %xmm0
         punpcklwd %xmm3, %xmm0
         movdqa %xmm0, %xmm4
         pand %xmm6, %xmm4
         pcmpeqd %xmm7, %xmm4
         pandn %xmm0, %xmm4
         movq 32($2), %xmm3
         movdqa %xmm7, %xmm1
         punpcklwd %xmm3, %xmm1
         movdqa %xmm1, %xmm5
         pand %xmm6, %xmm5
         pcmpeqd %xmm7, %xmm5
         pandn %xmm1, %xmm5
         mulps %xmm5, %xmm4
         addps %xmm4, %xmm11
         movq 40($1), %xmm3
         movdqa %xmm7, %xmm0
         punpcklwd %xmm3, %xmm0
         movdqa %xmm0, %xmm4
         pand %xmm6, %xmm4
         pcmpeqd %xmm7, %xmm4
         pandn %xmm0, %xmm4
         movq 40($2), %xmm3
         movdqa %xmm7, %xmm1
         punpcklwd %xmm3, %xmm1
         movdqa %xmm1, %xmm5
         pand %xmm6, %xmm5
         pcmpeqd %xmm7, %xmm5
         pandn %xmm1, %xmm5
         mulps %xmm5, %xmm4
         addps %xmm4, %xmm12
         movq 48($1), %xmm3
         movdqa %xmm7, %xmm0
         punpcklwd %xmm3, %xmm0
         movdqa %xmm0, %xmm4
         pand %xmm6, %xmm4
         pcmpeqd %xmm7, %xmm4
         pandn %xmm0, %xmm4
         movq 48($2), %xmm3
         movdqa %xmm7, %xmm1
         punpcklwd %xmm3, %xmm1
         movdqa %xmm1, %xmm5
         pand %xmm6, %xmm5
         pcmpeqd %xmm7, %xmm5
         pandn %xmm1, %xmm5
         mulps %xmm5, %xmm4
         addps %xmm4, %xmm13
         movq 56($1), %xmm3
         movdqa %xmm7, %xmm0
         punpcklwd %xmm3, %xmm0
         movdqa %xmm0, %xmm4
         pand %xmm6, %xmm4
         pcmpeqd %xmm7, %xmm4
         pandn %xmm0, %xmm4
         movq 56($2), %xmm3
         movdqa %xmm7, %xmm1
         punpcklwd %xmm3, %xmm1
         movdqa %xmm1, %xmm5
         pand %xmm6, %xmm5
         pcmpeqd %xmm7, %xmm5
         pandn %xmm1, %xmm5
         mulps %xmm5, %xmm4
         addps %xmm4, %xmm14
         addq $$64, $1
         addq $$64, $2
         subq $$8, $3
         cmpq $$8, $3
         jae 4b
         addps %xmm11, %xmm2
         addps %xmm12, %xmm8
         addps %xmm13, %xmm9
         addps %xmm14, %xmm10
         addps %xmm9, %xmm2
         addps %xmm10, %xmm8
         addps %xmm8, %xmm2
         3:
         testq $3, $3
         jz 2f
         1:
         movq ($1), %xmm3
         movdqa %xmm7, %xmm0
         punpcklwd %xmm3, %xmm0
         movdqa %xmm0, %xmm4
         pand %xmm6, %xmm4
         pcmpeqd %xmm7, %xmm4
         pandn %xmm0, %xmm4
         movq ($2), %xmm3
         movdqa %xmm7, %xmm1
         punpcklwd %xmm3, %xmm1
         movdqa %xmm1, %xmm5
         pand %xmm6, %xmm5
         pcmpeqd %xmm7, %xmm5
         pandn %xmm1, %xmm5
         mulps %xmm5, %xmm4
         addps %xmm4, %xmm2
         addq $$8, $1
         addq $$8, $2
         decq $3
         jnz 1b
         2:
         movhlps %xmm2, %xmm0
         addps %xmm0, %xmm2
         pshufd $$0x55, %xmm2, %xmm0
         addss %xmm0, %xmm2
         movd %xmm2, $0"
            : "=&r"(bits), "=r"(pa), "=r"(pb), "=r"(c)
            : "1"(a), "2"(b), "3"(blocks), "r"(consts)
            : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "cc", "memory" : "volatile")
    acc = bits.unsafe_as(Float32)
    i = (blocks.to_i32) * 4
    while i < n
      acc += SIMD::BF16.to_f32_daz_scalar(a[i]) * SIMD::BF16.to_f32_daz_scalar(b[i])
      i += 1
    end
    acc
  end

  def self.bf16_l2_squared_f32_sse2_k4(a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Float32
    blocks = (n // 4).to_u64
    bits = 0_u32
    pa = a
    pb = b
    c = blocks
    asm("xorps %xmm2, %xmm2
         testq $3, $3
         jz 2f
         pxor %xmm4, %xmm4
         xorps %xmm8, %xmm8
         xorps %xmm9, %xmm9
         xorps %xmm10, %xmm10
         cmpq $$4, $3
         jb 3f
         4:
         movq ($1), %xmm3
         movdqa %xmm4, %xmm0
         punpcklwd %xmm3, %xmm0
         movq ($2), %xmm3
         movdqa %xmm4, %xmm1
         punpcklwd %xmm3, %xmm1
         subps %xmm1, %xmm0
         mulps %xmm0, %xmm0
         addps %xmm0, %xmm2
         movq 8($1), %xmm3
         movdqa %xmm4, %xmm0
         punpcklwd %xmm3, %xmm0
         movq 8($2), %xmm3
         movdqa %xmm4, %xmm1
         punpcklwd %xmm3, %xmm1
         subps %xmm1, %xmm0
         mulps %xmm0, %xmm0
         addps %xmm0, %xmm8
         movq 16($1), %xmm3
         movdqa %xmm4, %xmm0
         punpcklwd %xmm3, %xmm0
         movq 16($2), %xmm3
         movdqa %xmm4, %xmm1
         punpcklwd %xmm3, %xmm1
         subps %xmm1, %xmm0
         mulps %xmm0, %xmm0
         addps %xmm0, %xmm9
         movq 24($1), %xmm3
         movdqa %xmm4, %xmm0
         punpcklwd %xmm3, %xmm0
         movq 24($2), %xmm3
         movdqa %xmm4, %xmm1
         punpcklwd %xmm3, %xmm1
         subps %xmm1, %xmm0
         mulps %xmm0, %xmm0
         addps %xmm0, %xmm10
         addq $$32, $1
         addq $$32, $2
         subq $$4, $3
         cmpq $$4, $3
         jae 4b
         addps %xmm9, %xmm2
         addps %xmm10, %xmm8
         addps %xmm8, %xmm2
         3:
         testq $3, $3
         jz 2f
         1:
         movq ($1), %xmm3
         movdqa %xmm4, %xmm0
         punpcklwd %xmm3, %xmm0
         movq ($2), %xmm3
         movdqa %xmm4, %xmm1
         punpcklwd %xmm3, %xmm1
         subps %xmm1, %xmm0
         mulps %xmm0, %xmm0
         addps %xmm0, %xmm2
         addq $$8, $1
         addq $$8, $2
         decq $3
         jnz 1b
         2:
         movhlps %xmm2, %xmm0
         addps %xmm0, %xmm2
         pshufd $$0x55, %xmm2, %xmm0
         addss %xmm0, %xmm2
         movd %xmm2, $0"
            : "=&r"(bits), "=r"(pa), "=r"(pb), "=r"(c)
            : "1"(a), "2"(b), "3"(blocks)
            : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm8", "xmm9", "xmm10", "cc", "memory" : "volatile")
    acc = bits.unsafe_as(Float32)
    i = (blocks.to_i32) * 4
    while i < n
      diff = SIMD::BF16.to_f32_scalar(a[i]) - SIMD::BF16.to_f32_scalar(b[i])
      acc += diff * diff
      i += 1
    end
    acc
  end

  def self.bf16_l2_squared_f32_sse2_k8(a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Float32
    blocks = (n // 4).to_u64
    bits = 0_u32
    pa = a
    pb = b
    c = blocks
    asm("xorps %xmm2, %xmm2
         testq $3, $3
         jz 2f
         pxor %xmm4, %xmm4
         xorps %xmm8, %xmm8
         xorps %xmm9, %xmm9
         xorps %xmm10, %xmm10
         xorps %xmm11, %xmm11
         xorps %xmm12, %xmm12
         xorps %xmm13, %xmm13
         xorps %xmm14, %xmm14
         cmpq $$8, $3
         jb 3f
         4:
         movq ($1), %xmm3
         movdqa %xmm4, %xmm0
         punpcklwd %xmm3, %xmm0
         movq ($2), %xmm3
         movdqa %xmm4, %xmm1
         punpcklwd %xmm3, %xmm1
         subps %xmm1, %xmm0
         mulps %xmm0, %xmm0
         addps %xmm0, %xmm2
         movq 8($1), %xmm3
         movdqa %xmm4, %xmm0
         punpcklwd %xmm3, %xmm0
         movq 8($2), %xmm3
         movdqa %xmm4, %xmm1
         punpcklwd %xmm3, %xmm1
         subps %xmm1, %xmm0
         mulps %xmm0, %xmm0
         addps %xmm0, %xmm8
         movq 16($1), %xmm3
         movdqa %xmm4, %xmm0
         punpcklwd %xmm3, %xmm0
         movq 16($2), %xmm3
         movdqa %xmm4, %xmm1
         punpcklwd %xmm3, %xmm1
         subps %xmm1, %xmm0
         mulps %xmm0, %xmm0
         addps %xmm0, %xmm9
         movq 24($1), %xmm3
         movdqa %xmm4, %xmm0
         punpcklwd %xmm3, %xmm0
         movq 24($2), %xmm3
         movdqa %xmm4, %xmm1
         punpcklwd %xmm3, %xmm1
         subps %xmm1, %xmm0
         mulps %xmm0, %xmm0
         addps %xmm0, %xmm10
         movq 32($1), %xmm3
         movdqa %xmm4, %xmm0
         punpcklwd %xmm3, %xmm0
         movq 32($2), %xmm3
         movdqa %xmm4, %xmm1
         punpcklwd %xmm3, %xmm1
         subps %xmm1, %xmm0
         mulps %xmm0, %xmm0
         addps %xmm0, %xmm11
         movq 40($1), %xmm3
         movdqa %xmm4, %xmm0
         punpcklwd %xmm3, %xmm0
         movq 40($2), %xmm3
         movdqa %xmm4, %xmm1
         punpcklwd %xmm3, %xmm1
         subps %xmm1, %xmm0
         mulps %xmm0, %xmm0
         addps %xmm0, %xmm12
         movq 48($1), %xmm3
         movdqa %xmm4, %xmm0
         punpcklwd %xmm3, %xmm0
         movq 48($2), %xmm3
         movdqa %xmm4, %xmm1
         punpcklwd %xmm3, %xmm1
         subps %xmm1, %xmm0
         mulps %xmm0, %xmm0
         addps %xmm0, %xmm13
         movq 56($1), %xmm3
         movdqa %xmm4, %xmm0
         punpcklwd %xmm3, %xmm0
         movq 56($2), %xmm3
         movdqa %xmm4, %xmm1
         punpcklwd %xmm3, %xmm1
         subps %xmm1, %xmm0
         mulps %xmm0, %xmm0
         addps %xmm0, %xmm14
         addq $$64, $1
         addq $$64, $2
         subq $$8, $3
         cmpq $$8, $3
         jae 4b
         addps %xmm11, %xmm2
         addps %xmm12, %xmm8
         addps %xmm13, %xmm9
         addps %xmm14, %xmm10
         addps %xmm9, %xmm2
         addps %xmm10, %xmm8
         addps %xmm8, %xmm2
         3:
         testq $3, $3
         jz 2f
         1:
         movq ($1), %xmm3
         movdqa %xmm4, %xmm0
         punpcklwd %xmm3, %xmm0
         movq ($2), %xmm3
         movdqa %xmm4, %xmm1
         punpcklwd %xmm3, %xmm1
         subps %xmm1, %xmm0
         mulps %xmm0, %xmm0
         addps %xmm0, %xmm2
         addq $$8, $1
         addq $$8, $2
         decq $3
         jnz 1b
         2:
         movhlps %xmm2, %xmm0
         addps %xmm0, %xmm2
         pshufd $$0x55, %xmm2, %xmm0
         addss %xmm0, %xmm2
         movd %xmm2, $0"
            : "=&r"(bits), "=r"(pa), "=r"(pb), "=r"(c)
            : "1"(a), "2"(b), "3"(blocks)
            : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "cc", "memory" : "volatile")
    acc = bits.unsafe_as(Float32)
    i = (blocks.to_i32) * 4
    while i < n
      diff = SIMD::BF16.to_f32_scalar(a[i]) - SIMD::BF16.to_f32_scalar(b[i])
      acc += diff * diff
      i += 1
    end
    acc
  end

  @[TargetFeature("+f16c,+avx2,+fma")]
  def self.fp16_dot_f32_avx2_f16c_fma_tail(a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Float32
    blocks = (n // 8).to_u64
    bits = 0_u32
    pa = a
    pb = b
    c = blocks
    asm("vxorps %xmm2, %xmm2, %xmm2
         testq $3, $3
         jz 2f
         1:
         vcvtph2ps ($1), %ymm0
         vcvtph2ps ($2), %ymm1
         vfmadd231ps %ymm1, %ymm0, %ymm2
         addq $$16, $1
         addq $$16, $2
         decq $3
         jnz 1b
         2:
         vextractf128 $$1, %ymm2, %xmm0
         vaddps %xmm0, %xmm2, %xmm2
         vmovhlps %xmm2, %xmm2, %xmm0
         vaddps %xmm0, %xmm2, %xmm2
         vshufps $$0x55, %xmm2, %xmm2, %xmm0
         vaddss %xmm0, %xmm2, %xmm2
         vmovd %xmm2, $0
         vzeroupper"
            : "=&r"(bits), "=r"(pa), "=r"(pb), "=r"(c)
            : "1"(a), "2"(b), "3"(blocks)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    acc = bits.unsafe_as(Float32)
    i = (blocks.to_i32) * 8
    while i < n
      acc += f16c_scratch(a[i]) * f16c_scratch(b[i])
      i += 1
    end
    acc
  end

end

module X86HalfBench
  LENGTHS = [32, 64, 100, 128, 256, 512, 1024, 4096, 16384, 65536]
  SINK = [0.0_f32]

  def self.time(iters : Int32, & : ->) : Float64
    best = Float64::MAX
    7.times do
      start = Time.instant
      iters.times { yield }
      best = Math.min(best, (Time.instant - start).total_nanoseconds / iters)
    end
    best
  end

  def self.check(label : String, n : Int32, got : Float32, want : Float32, mass : Float64) : Nil
    return if (got.to_f64 - want.to_f64).abs <= 1e-4 * Math.max(1.0, mass)
    raise "#{label} at #{n}: got #{got}, the library kernel gave #{want}"
  end

  def self.fmt(ns : Float64) : String
    ns < 100 ? "%.2f" % ns : "%.0f" % ns
  end

  def self.inputs(n : Int32, typ : Symbol) : {Slice(UInt16), Slice(UInt16), Float64}
    fa = Slice(Float32).new(n) { |i| (((i * 37 + 11) % 211) - 105).to_f32 / 64 }
    fb = Slice(Float32).new(n) { |i| (((i * 53 + 7) % 199) - 99).to_f32 / 64 }
    a = Slice(UInt16).new(n)
    b = Slice(UInt16).new(n)
    if typ == :fp16
      SIMD::FP16.from_f32(a, fa, backend: SIMD::Backend::Scalar)
      SIMD::FP16.from_f32(b, fb, backend: SIMD::Backend::Scalar)
    else
      SIMD::BF16.from_f32(a, fa, backend: SIMD::Backend::Scalar)
      SIMD::BF16.from_f32(b, fb, backend: SIMD::Backend::Scalar)
    end
    mass = 0.0
    n.times { |i| mass += (fa[i].to_f64 * fb[i].to_f64).abs + (fa[i].to_f64 - fb[i].to_f64) ** 2 }
    {a, b, mass}
  end

  def self.run : Nil
    puts "features: #{SIMD::CPU.features}"
    puts "kernel n lib_ns k4 k8 (library time over the variant's)"

    if SIMD::CPU.avx512?
      LENGTHS.each do |n|
        a, b, mass = inputs(n, :fp16)
        pa = a.to_unsafe
        pb = b.to_unsafe
        want = SIMD::HalfFloatDetail.fp16_dot_f32_avx512(pa, pb, n)
        check("fp16_dot_f32_avx512_k4", n, SIMD::HalfFloatDetail.fp16_dot_f32_avx512_k4(pa, pb, n), want, mass)
        check("fp16_dot_f32_avx512_k8", n, SIMD::HalfFloatDetail.fp16_dot_f32_avx512_k8(pa, pb, n), want, mass)
        iters = Math.max(3, 20_000_000 // n)
        libt = time(iters) { SINK[0] += SIMD::HalfFloatDetail.fp16_dot_f32_avx512(pa, pb, n) }
        k4 = time(iters) { SINK[0] += SIMD::HalfFloatDetail.fp16_dot_f32_avx512_k4(pa, pb, n) }
        k8 = time(iters) { SINK[0] += SIMD::HalfFloatDetail.fp16_dot_f32_avx512_k8(pa, pb, n) }
        puts "fp16_dot_f32_avx512 #{n} #{fmt(libt)} #{(libt / k4).round(2)} #{(libt / k8).round(2)}"
      end
    end
    if SIMD::CPU.avx512?
      LENGTHS.each do |n|
        a, b, mass = inputs(n, :fp16)
        pa = a.to_unsafe
        pb = b.to_unsafe
        want = SIMD::HalfFloatDetail.fp16_l2_squared_f32_avx512(pa, pb, n)
        check("fp16_l2_squared_f32_avx512_k4", n, SIMD::HalfFloatDetail.fp16_l2_squared_f32_avx512_k4(pa, pb, n), want, mass)
        check("fp16_l2_squared_f32_avx512_k8", n, SIMD::HalfFloatDetail.fp16_l2_squared_f32_avx512_k8(pa, pb, n), want, mass)
        iters = Math.max(3, 20_000_000 // n)
        libt = time(iters) { SINK[0] += SIMD::HalfFloatDetail.fp16_l2_squared_f32_avx512(pa, pb, n) }
        k4 = time(iters) { SINK[0] += SIMD::HalfFloatDetail.fp16_l2_squared_f32_avx512_k4(pa, pb, n) }
        k8 = time(iters) { SINK[0] += SIMD::HalfFloatDetail.fp16_l2_squared_f32_avx512_k8(pa, pb, n) }
        puts "fp16_l2_squared_f32_avx512 #{n} #{fmt(libt)} #{(libt / k4).round(2)} #{(libt / k8).round(2)}"
      end
    end
    if SIMD::CPU.f16c_fma?
      LENGTHS.each do |n|
        a, b, mass = inputs(n, :fp16)
        pa = a.to_unsafe
        pb = b.to_unsafe
        want = SIMD::HalfFloatDetail.fp16_dot_f32_avx2_f16c_fma(pa, pb, n)
        check("fp16_dot_f32_avx2_f16c_fma_k4", n, SIMD::HalfFloatDetail.fp16_dot_f32_avx2_f16c_fma_k4(pa, pb, n), want, mass)
        check("fp16_dot_f32_avx2_f16c_fma_k8", n, SIMD::HalfFloatDetail.fp16_dot_f32_avx2_f16c_fma_k8(pa, pb, n), want, mass)
        iters = Math.max(3, 20_000_000 // n)
        libt = time(iters) { SINK[0] += SIMD::HalfFloatDetail.fp16_dot_f32_avx2_f16c_fma(pa, pb, n) }
        k4 = time(iters) { SINK[0] += SIMD::HalfFloatDetail.fp16_dot_f32_avx2_f16c_fma_k4(pa, pb, n) }
        k8 = time(iters) { SINK[0] += SIMD::HalfFloatDetail.fp16_dot_f32_avx2_f16c_fma_k8(pa, pb, n) }
        puts "fp16_dot_f32_avx2_f16c_fma #{n} #{fmt(libt)} #{(libt / k4).round(2)} #{(libt / k8).round(2)}"
      end
    end
    if SIMD::CPU.f16c_avx2?
      LENGTHS.each do |n|
        a, b, mass = inputs(n, :fp16)
        pa = a.to_unsafe
        pb = b.to_unsafe
        want = SIMD::HalfFloatDetail.fp16_dot_f32_avx2_f16c(pa, pb, n)
        check("fp16_dot_f32_avx2_f16c_k4", n, SIMD::HalfFloatDetail.fp16_dot_f32_avx2_f16c_k4(pa, pb, n), want, mass)
        check("fp16_dot_f32_avx2_f16c_k8", n, SIMD::HalfFloatDetail.fp16_dot_f32_avx2_f16c_k8(pa, pb, n), want, mass)
        iters = Math.max(3, 20_000_000 // n)
        libt = time(iters) { SINK[0] += SIMD::HalfFloatDetail.fp16_dot_f32_avx2_f16c(pa, pb, n) }
        k4 = time(iters) { SINK[0] += SIMD::HalfFloatDetail.fp16_dot_f32_avx2_f16c_k4(pa, pb, n) }
        k8 = time(iters) { SINK[0] += SIMD::HalfFloatDetail.fp16_dot_f32_avx2_f16c_k8(pa, pb, n) }
        puts "fp16_dot_f32_avx2_f16c #{n} #{fmt(libt)} #{(libt / k4).round(2)} #{(libt / k8).round(2)}"
      end
    end
    if SIMD::CPU.f16c_fma?
      LENGTHS.each do |n|
        a, b, mass = inputs(n, :fp16)
        pa = a.to_unsafe
        pb = b.to_unsafe
        want = SIMD::HalfFloatDetail.fp16_l2_squared_f32_avx2_f16c_fma(pa, pb, n)
        check("fp16_l2_squared_f32_avx2_f16c_fma_k4", n, SIMD::HalfFloatDetail.fp16_l2_squared_f32_avx2_f16c_fma_k4(pa, pb, n), want, mass)
        check("fp16_l2_squared_f32_avx2_f16c_fma_k8", n, SIMD::HalfFloatDetail.fp16_l2_squared_f32_avx2_f16c_fma_k8(pa, pb, n), want, mass)
        iters = Math.max(3, 20_000_000 // n)
        libt = time(iters) { SINK[0] += SIMD::HalfFloatDetail.fp16_l2_squared_f32_avx2_f16c_fma(pa, pb, n) }
        k4 = time(iters) { SINK[0] += SIMD::HalfFloatDetail.fp16_l2_squared_f32_avx2_f16c_fma_k4(pa, pb, n) }
        k8 = time(iters) { SINK[0] += SIMD::HalfFloatDetail.fp16_l2_squared_f32_avx2_f16c_fma_k8(pa, pb, n) }
        puts "fp16_l2_squared_f32_avx2_f16c_fma #{n} #{fmt(libt)} #{(libt / k4).round(2)} #{(libt / k8).round(2)}"
      end
    end
    if SIMD::CPU.f16c_avx2?
      LENGTHS.each do |n|
        a, b, mass = inputs(n, :fp16)
        pa = a.to_unsafe
        pb = b.to_unsafe
        want = SIMD::HalfFloatDetail.fp16_l2_squared_f32_avx2_f16c(pa, pb, n)
        check("fp16_l2_squared_f32_avx2_f16c_k4", n, SIMD::HalfFloatDetail.fp16_l2_squared_f32_avx2_f16c_k4(pa, pb, n), want, mass)
        check("fp16_l2_squared_f32_avx2_f16c_k8", n, SIMD::HalfFloatDetail.fp16_l2_squared_f32_avx2_f16c_k8(pa, pb, n), want, mass)
        iters = Math.max(3, 20_000_000 // n)
        libt = time(iters) { SINK[0] += SIMD::HalfFloatDetail.fp16_l2_squared_f32_avx2_f16c(pa, pb, n) }
        k4 = time(iters) { SINK[0] += SIMD::HalfFloatDetail.fp16_l2_squared_f32_avx2_f16c_k4(pa, pb, n) }
        k8 = time(iters) { SINK[0] += SIMD::HalfFloatDetail.fp16_l2_squared_f32_avx2_f16c_k8(pa, pb, n) }
        puts "fp16_l2_squared_f32_avx2_f16c #{n} #{fmt(libt)} #{(libt / k4).round(2)} #{(libt / k8).round(2)}"
      end
    end
    if SIMD::CPU.avx512_bf16?
      LENGTHS.each do |n|
        a, b, mass = inputs(n, :bf16)
        pa = a.to_unsafe
        pb = b.to_unsafe
        want = SIMD::HalfFloatDetail.bf16_dot_f32_avx512bf16(pa, pb, n)
        check("bf16_dot_f32_avx512bf16_k4", n, SIMD::HalfFloatDetail.bf16_dot_f32_avx512bf16_k4(pa, pb, n), want, mass)
        check("bf16_dot_f32_avx512bf16_k8", n, SIMD::HalfFloatDetail.bf16_dot_f32_avx512bf16_k8(pa, pb, n), want, mass)
        iters = Math.max(3, 20_000_000 // n)
        libt = time(iters) { SINK[0] += SIMD::HalfFloatDetail.bf16_dot_f32_avx512bf16(pa, pb, n) }
        k4 = time(iters) { SINK[0] += SIMD::HalfFloatDetail.bf16_dot_f32_avx512bf16_k4(pa, pb, n) }
        k8 = time(iters) { SINK[0] += SIMD::HalfFloatDetail.bf16_dot_f32_avx512bf16_k8(pa, pb, n) }
        puts "bf16_dot_f32_avx512bf16 #{n} #{fmt(libt)} #{(libt / k4).round(2)} #{(libt / k8).round(2)}"
      end
    end
    if SIMD::CPU.avx512?
      LENGTHS.each do |n|
        a, b, mass = inputs(n, :bf16)
        pa = a.to_unsafe
        pb = b.to_unsafe
        want = SIMD::HalfFloatDetail.bf16_l2_squared_f32_avx512(pa, pb, n)
        check("bf16_l2_squared_f32_avx512_k4", n, SIMD::HalfFloatDetail.bf16_l2_squared_f32_avx512_k4(pa, pb, n), want, mass)
        check("bf16_l2_squared_f32_avx512_k8", n, SIMD::HalfFloatDetail.bf16_l2_squared_f32_avx512_k8(pa, pb, n), want, mass)
        iters = Math.max(3, 20_000_000 // n)
        libt = time(iters) { SINK[0] += SIMD::HalfFloatDetail.bf16_l2_squared_f32_avx512(pa, pb, n) }
        k4 = time(iters) { SINK[0] += SIMD::HalfFloatDetail.bf16_l2_squared_f32_avx512_k4(pa, pb, n) }
        k8 = time(iters) { SINK[0] += SIMD::HalfFloatDetail.bf16_l2_squared_f32_avx512_k8(pa, pb, n) }
        puts "bf16_l2_squared_f32_avx512 #{n} #{fmt(libt)} #{(libt / k4).round(2)} #{(libt / k8).round(2)}"
      end
    end
    if SIMD::CPU.fma? && SIMD::CPU.features.avx2?
      LENGTHS.each do |n|
        a, b, mass = inputs(n, :bf16)
        pa = a.to_unsafe
        pb = b.to_unsafe
        want = SIMD::HalfFloatDetail.bf16_dot_f32_avx2_fma(pa, pb, n)
        check("bf16_dot_f32_avx2_fma_k4", n, SIMD::HalfFloatDetail.bf16_dot_f32_avx2_fma_k4(pa, pb, n), want, mass)
        check("bf16_dot_f32_avx2_fma_k8", n, SIMD::HalfFloatDetail.bf16_dot_f32_avx2_fma_k8(pa, pb, n), want, mass)
        iters = Math.max(3, 20_000_000 // n)
        libt = time(iters) { SINK[0] += SIMD::HalfFloatDetail.bf16_dot_f32_avx2_fma(pa, pb, n) }
        k4 = time(iters) { SINK[0] += SIMD::HalfFloatDetail.bf16_dot_f32_avx2_fma_k4(pa, pb, n) }
        k8 = time(iters) { SINK[0] += SIMD::HalfFloatDetail.bf16_dot_f32_avx2_fma_k8(pa, pb, n) }
        puts "bf16_dot_f32_avx2_fma #{n} #{fmt(libt)} #{(libt / k4).round(2)} #{(libt / k8).round(2)}"
      end
    end
    if SIMD::CPU.features.avx2?
      LENGTHS.each do |n|
        a, b, mass = inputs(n, :bf16)
        pa = a.to_unsafe
        pb = b.to_unsafe
        want = SIMD::HalfFloatDetail.bf16_dot_f32_avx2(pa, pb, n)
        check("bf16_dot_f32_avx2_k4", n, SIMD::HalfFloatDetail.bf16_dot_f32_avx2_k4(pa, pb, n), want, mass)
        check("bf16_dot_f32_avx2_k8", n, SIMD::HalfFloatDetail.bf16_dot_f32_avx2_k8(pa, pb, n), want, mass)
        iters = Math.max(3, 20_000_000 // n)
        libt = time(iters) { SINK[0] += SIMD::HalfFloatDetail.bf16_dot_f32_avx2(pa, pb, n) }
        k4 = time(iters) { SINK[0] += SIMD::HalfFloatDetail.bf16_dot_f32_avx2_k4(pa, pb, n) }
        k8 = time(iters) { SINK[0] += SIMD::HalfFloatDetail.bf16_dot_f32_avx2_k8(pa, pb, n) }
        puts "bf16_dot_f32_avx2 #{n} #{fmt(libt)} #{(libt / k4).round(2)} #{(libt / k8).round(2)}"
      end
    end
    if SIMD::CPU.fma? && SIMD::CPU.features.avx2?
      LENGTHS.each do |n|
        a, b, mass = inputs(n, :bf16)
        pa = a.to_unsafe
        pb = b.to_unsafe
        want = SIMD::HalfFloatDetail.bf16_l2_squared_f32_avx2_fma(pa, pb, n)
        check("bf16_l2_squared_f32_avx2_fma_k4", n, SIMD::HalfFloatDetail.bf16_l2_squared_f32_avx2_fma_k4(pa, pb, n), want, mass)
        check("bf16_l2_squared_f32_avx2_fma_k8", n, SIMD::HalfFloatDetail.bf16_l2_squared_f32_avx2_fma_k8(pa, pb, n), want, mass)
        iters = Math.max(3, 20_000_000 // n)
        libt = time(iters) { SINK[0] += SIMD::HalfFloatDetail.bf16_l2_squared_f32_avx2_fma(pa, pb, n) }
        k4 = time(iters) { SINK[0] += SIMD::HalfFloatDetail.bf16_l2_squared_f32_avx2_fma_k4(pa, pb, n) }
        k8 = time(iters) { SINK[0] += SIMD::HalfFloatDetail.bf16_l2_squared_f32_avx2_fma_k8(pa, pb, n) }
        puts "bf16_l2_squared_f32_avx2_fma #{n} #{fmt(libt)} #{(libt / k4).round(2)} #{(libt / k8).round(2)}"
      end
    end
    if SIMD::CPU.features.avx2?
      LENGTHS.each do |n|
        a, b, mass = inputs(n, :bf16)
        pa = a.to_unsafe
        pb = b.to_unsafe
        want = SIMD::HalfFloatDetail.bf16_l2_squared_f32_avx2(pa, pb, n)
        check("bf16_l2_squared_f32_avx2_k4", n, SIMD::HalfFloatDetail.bf16_l2_squared_f32_avx2_k4(pa, pb, n), want, mass)
        check("bf16_l2_squared_f32_avx2_k8", n, SIMD::HalfFloatDetail.bf16_l2_squared_f32_avx2_k8(pa, pb, n), want, mass)
        iters = Math.max(3, 20_000_000 // n)
        libt = time(iters) { SINK[0] += SIMD::HalfFloatDetail.bf16_l2_squared_f32_avx2(pa, pb, n) }
        k4 = time(iters) { SINK[0] += SIMD::HalfFloatDetail.bf16_l2_squared_f32_avx2_k4(pa, pb, n) }
        k8 = time(iters) { SINK[0] += SIMD::HalfFloatDetail.bf16_l2_squared_f32_avx2_k8(pa, pb, n) }
        puts "bf16_l2_squared_f32_avx2 #{n} #{fmt(libt)} #{(libt / k4).round(2)} #{(libt / k8).round(2)}"
      end
    end
    if true
      LENGTHS.each do |n|
        a, b, mass = inputs(n, :bf16)
        pa = a.to_unsafe
        pb = b.to_unsafe
        want = SIMD::HalfFloatDetail.bf16_dot_f32_sse2(pa, pb, n)
        check("bf16_dot_f32_sse2_k4", n, SIMD::HalfFloatDetail.bf16_dot_f32_sse2_k4(pa, pb, n), want, mass)
        check("bf16_dot_f32_sse2_k8", n, SIMD::HalfFloatDetail.bf16_dot_f32_sse2_k8(pa, pb, n), want, mass)
        iters = Math.max(3, 20_000_000 // n)
        libt = time(iters) { SINK[0] += SIMD::HalfFloatDetail.bf16_dot_f32_sse2(pa, pb, n) }
        k4 = time(iters) { SINK[0] += SIMD::HalfFloatDetail.bf16_dot_f32_sse2_k4(pa, pb, n) }
        k8 = time(iters) { SINK[0] += SIMD::HalfFloatDetail.bf16_dot_f32_sse2_k8(pa, pb, n) }
        puts "bf16_dot_f32_sse2 #{n} #{fmt(libt)} #{(libt / k4).round(2)} #{(libt / k8).round(2)}"
      end
    end
    if true
      LENGTHS.each do |n|
        a, b, mass = inputs(n, :bf16)
        pa = a.to_unsafe
        pb = b.to_unsafe
        want = SIMD::HalfFloatDetail.bf16_l2_squared_f32_sse2(pa, pb, n)
        check("bf16_l2_squared_f32_sse2_k4", n, SIMD::HalfFloatDetail.bf16_l2_squared_f32_sse2_k4(pa, pb, n), want, mass)
        check("bf16_l2_squared_f32_sse2_k8", n, SIMD::HalfFloatDetail.bf16_l2_squared_f32_sse2_k8(pa, pb, n), want, mass)
        iters = Math.max(3, 20_000_000 // n)
        libt = time(iters) { SINK[0] += SIMD::HalfFloatDetail.bf16_l2_squared_f32_sse2(pa, pb, n) }
        k4 = time(iters) { SINK[0] += SIMD::HalfFloatDetail.bf16_l2_squared_f32_sse2_k4(pa, pb, n) }
        k8 = time(iters) { SINK[0] += SIMD::HalfFloatDetail.bf16_l2_squared_f32_sse2_k8(pa, pb, n) }
        puts "bf16_l2_squared_f32_sse2 #{n} #{fmt(libt)} #{(libt / k4).round(2)} #{(libt / k8).round(2)}"
      end
    end
    if SIMD::CPU.f16c_fma?
      [15, 31, 63, 100].each do |n|
        a, b, mass = inputs(n, :fp16)
        pa = a.to_unsafe
        pb = b.to_unsafe
        want = SIMD::HalfFloatDetail.fp16_dot_f32_avx2_f16c_fma(pa, pb, n)
        got = SIMD::HalfFloatDetail.fp16_dot_f32_avx2_f16c_fma_tail(pa, pb, n)
        raise "tail at #{n}: #{got} vs #{want}" unless got == want
        iters = Math.max(3, 20_000_000 // n)
        libt = time(iters) { SINK[0] += SIMD::HalfFloatDetail.fp16_dot_f32_avx2_f16c_fma(pa, pb, n) }
        t = time(iters) { SINK[0] += SIMD::HalfFloatDetail.fp16_dot_f32_avx2_f16c_fma_tail(pa, pb, n) }
        puts "fp16_dot_tail_f16c #{n} #{fmt(libt)} #{(libt / t).round(2)} -"
      end
    end
    STDERR.puts SINK[0]
  end
end

X86HalfBench.run
{% else %}
puts "x86-64 only"
{% end %}
