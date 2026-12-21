# x86-64 half_float kernels for the avx2 tier, moved unchanged from
# backends/x86/half_float.cr by tools/x86_backend_layout.cr (see
# docs/ARCHITECTURE.md, "Backend Directory Layout").
module SIMD::HalfFloatDetail
  @[TargetFeature("+f16c,+avx2")]
  def self.fp16_to_f32_avx2_f16c(dst : Pointer(Float32), src : Pointer(UInt16), n : Int32) : Nil
    blocks = (n // 8).to_u64
    d = dst
    s = src
    c = blocks
    asm("testq $2, $2
         jz 2f
         1:
         vmovdqu ($1), %xmm0
         vcvtph2ps %xmm0, %ymm1
         vmovups %ymm1, ($0)
         addq $$16, $1
         addq $$32, $0
         decq $2
         jnz 1b
         2:
         vzeroupper"
            : "=r"(d), "=r"(s), "=r"(c)
            : "0"(dst), "1"(src), "2"(blocks)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    i = (blocks.to_i32) * 8
    while i < n
      dst[i] = SIMD::FP16.to_f32_scalar(src[i])
      i += 1
    end
    SIMD::X86.finish_win64_avx
  end

  @[TargetFeature("+f16c,+avx2")]
  def self.fp16_from_f32_avx2_f16c(dst : Pointer(UInt16), src : Pointer(Float32), n : Int32) : Nil
    blocks = (n // 8).to_u64
    d = dst
    s = src
    c = blocks
    asm("testq $2, $2
         jz 2f
         1:
         vmovups ($1), %ymm0
         vcvtps2ph $$0, %ymm0, %xmm1
         vmovdqu %xmm1, ($0)
         addq $$32, $1
         addq $$16, $0
         decq $2
         jnz 1b
         2:
         vzeroupper"
            : "=r"(d), "=r"(s), "=r"(c)
            : "0"(dst), "1"(src), "2"(blocks)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    i = (blocks.to_i32) * 8
    while i < n
      dst[i] = SIMD::FP16.from_f32_scalar(src[i])
      i += 1
    end
    SIMD::X86.finish_win64_avx
  end

  @[TargetFeature("+f16c,+avx")]
  def self.fp16_to_f32_f16c_128(dst : Pointer(Float32), src : Pointer(UInt16), n : Int32) : Nil
    blocks = (n // 4).to_u64
    d = dst
    s = src
    c = blocks
    asm("testq $2, $2
         jz 2f
         1:
         vmovq ($1), %xmm0
         vcvtph2ps %xmm0, %xmm1
         vmovups %xmm1, ($0)
         addq $$8, $1
         addq $$16, $0
         decq $2
         jnz 1b
         2:
         vzeroupper"
            : "=r"(d), "=r"(s), "=r"(c)
            : "0"(dst), "1"(src), "2"(blocks)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    i = (blocks.to_i32) * 4
    while i < n
      dst[i] = SIMD::FP16.to_f32_scalar(src[i])
      i += 1
    end
    SIMD::X86.finish_win64_avx
  end

  @[TargetFeature("+f16c,+avx")]
  def self.fp16_from_f32_f16c_128(dst : Pointer(UInt16), src : Pointer(Float32), n : Int32) : Nil
    blocks = (n // 4).to_u64
    d = dst
    s = src
    c = blocks
    asm("testq $2, $2
         jz 2f
         1:
         vmovups ($1), %xmm0
         vcvtps2ph $$0, %xmm0, %xmm1
         vmovq %xmm1, ($0)
         addq $$16, $1
         addq $$8, $0
         decq $2
         jnz 1b
         2:
         vzeroupper"
            : "=r"(d), "=r"(s), "=r"(c)
            : "0"(dst), "1"(src), "2"(blocks)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    i = (blocks.to_i32) * 4
    while i < n
      dst[i] = SIMD::FP16.from_f32_scalar(src[i])
      i += 1
    end
    SIMD::X86.finish_win64_avx
  end

  @[TargetFeature("+f16c,+avx2,+fma")]
  def self.fp16_dot_f32_avx2_f16c_fma(a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Float32
    blocks = (n // 8).to_u64
    bits = 0_u32
    wide = n >= FP16_FMA_WIDE_MIN ? 1_u64 : 0_u64
    pa = a
    pb = b
    c = blocks
    asm("vxorps %xmm2, %xmm2, %xmm2
         testq $3, $3
         jz 2f
         testq $7, $7
         jz 3f
         vxorps %xmm8, %xmm8, %xmm8
         vxorps %xmm9, %xmm9, %xmm9
         vxorps %xmm10, %xmm10, %xmm10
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
            : "1"(a), "2"(b), "3"(blocks), "r"(wide)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
    acc = bits.unsafe_as(Float32)
    i = (blocks.to_i32) * 8
    while i < n
      acc += fp16_to_f32_vcvtph2ps(a[i]) * fp16_to_f32_vcvtph2ps(b[i])
      i += 1
    end
    acc
  end

  @[TargetFeature("+f16c,+avx2")]
  def self.fp16_dot_f32_avx2_f16c(a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Float32
    blocks = (n // 8).to_u64
    bits = 0_u32
    wide = n >= HALF_WIDE_MIN ? 1_u64 : 0_u64
    pa = a
    pb = b
    c = blocks
    asm("vxorps %xmm2, %xmm2, %xmm2
         testq $3, $3
         jz 2f
         testq $7, $7
         jz 3f
         vxorps %xmm8, %xmm8, %xmm8
         vxorps %xmm9, %xmm9, %xmm9
         vxorps %xmm10, %xmm10, %xmm10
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
            : "1"(a), "2"(b), "3"(blocks), "r"(wide)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
    acc = bits.unsafe_as(Float32)
    i = (blocks.to_i32) * 8
    while i < n
      acc += fp16_to_f32_vcvtph2ps(a[i]) * fp16_to_f32_vcvtph2ps(b[i])
      i += 1
    end
    acc
  end

  @[TargetFeature("+f16c,+avx2,+fma")]
  def self.fp16_l2_squared_f32_avx2_f16c_fma(a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Float32
    blocks = (n // 8).to_u64
    bits = 0_u32
    wide = n >= FP16_FMA_WIDE_MIN ? 1_u64 : 0_u64
    pa = a
    pb = b
    c = blocks
    asm("vxorps %xmm2, %xmm2, %xmm2
         testq $3, $3
         jz 2f
         testq $7, $7
         jz 3f
         vxorps %xmm8, %xmm8, %xmm8
         vxorps %xmm9, %xmm9, %xmm9
         vxorps %xmm10, %xmm10, %xmm10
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
            : "1"(a), "2"(b), "3"(blocks), "r"(wide)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
    acc = bits.unsafe_as(Float32)
    i = (blocks.to_i32) * 8
    while i < n
      diff = fp16_to_f32_vcvtph2ps(a[i]) - fp16_to_f32_vcvtph2ps(b[i])
      acc += diff * diff
      i += 1
    end
    acc
  end

  @[TargetFeature("+f16c,+avx2")]
  def self.fp16_l2_squared_f32_avx2_f16c(a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Float32
    blocks = (n // 8).to_u64
    bits = 0_u32
    wide = n >= HALF_WIDE_MIN ? 1_u64 : 0_u64
    pa = a
    pb = b
    c = blocks
    asm("vxorps %xmm2, %xmm2, %xmm2
         testq $3, $3
         jz 2f
         testq $7, $7
         jz 3f
         vxorps %xmm8, %xmm8, %xmm8
         vxorps %xmm9, %xmm9, %xmm9
         vxorps %xmm10, %xmm10, %xmm10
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
            : "1"(a), "2"(b), "3"(blocks), "r"(wide)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
    acc = bits.unsafe_as(Float32)
    i = (blocks.to_i32) * 8
    while i < n
      diff = fp16_to_f32_vcvtph2ps(a[i]) - fp16_to_f32_vcvtph2ps(b[i])
      acc += diff * diff
      i += 1
    end
    acc
  end

  @[TargetFeature("+avx2")]
  def self.bf16_to_f32_avx2(dst : Pointer(Float32), src : Pointer(UInt16), n : Int32) : Nil
    blocks = (n // 8).to_u64
    d = dst
    s = src
    c = blocks
    asm("testq $2, $2
         jz 2f
         1:
         vpmovzxwd ($1), %ymm0
         vpslld $$16, %ymm0, %ymm0
         vmovups %ymm0, ($0)
         addq $$16, $1
         addq $$32, $0
         decq $2
         jnz 1b
         2:
         vzeroupper"
            : "=r"(d), "=r"(s), "=r"(c)
            : "0"(dst), "1"(src), "2"(blocks)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    i = (blocks.to_i32) * 8
    while i < n
      dst[i] = SIMD::BF16.to_f32_scalar(src[i])
      i += 1
    end
    SIMD::X86.finish_win64_avx
  end

  @[TargetFeature("+avx2")]
  def self.bf16_from_f32_avx2(dst : Pointer(UInt16), src : Pointer(Float32), n : Int32) : Nil
    blocks = (n // 8).to_u64
    consts = BF16_CONSTS_AVX2.to_unsafe
    d = dst
    s = src
    c = blocks
    asm("testq $2, $2
         jz 2f
         vmovdqu 0($6), %ymm8
         vmovdqu 32($6), %ymm9
         vmovdqu 64($6), %ymm10
         vmovdqu 96($6), %ymm11
         vmovdqu 128($6), %ymm12
         vpxor %ymm13, %ymm13, %ymm13
         1:
         vmovups ($1), %ymm0
         vpand %ymm8, %ymm0, %ymm1
         vpcmpeqd %ymm13, %ymm1, %ymm1
         vpand %ymm9, %ymm0, %ymm2
         vblendvps %ymm1, %ymm2, %ymm0, %ymm3
         vpsrld $$16, %ymm3, %ymm4
         vpand %ymm11, %ymm4, %ymm4
         vpaddd %ymm10, %ymm4, %ymm4
         vpaddd %ymm3, %ymm4, %ymm4
         vpsrld $$16, %ymm4, %ymm4
         vcmpunordps %ymm0, %ymm0, %ymm5
         vpsrld $$16, %ymm0, %ymm6
         vpor %ymm12, %ymm6, %ymm6
         vblendvps %ymm5, %ymm6, %ymm4, %ymm0
         vpackusdw %ymm0, %ymm0, %ymm0
         vpermq $$0xD8, %ymm0, %ymm0
         vmovdqu %xmm0, ($0)
         addq $$32, $1
         addq $$16, $0
         decq $2
         jnz 1b
         2:
         vzeroupper"
            : "=r"(d), "=r"(s), "=r"(c)
            : "0"(dst), "1"(src), "2"(blocks), "r"(consts)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    i = (blocks.to_i32) * 8
    while i < n
      dst[i] = SIMD::BF16.from_f32_scalar(src[i])
      i += 1
    end
    SIMD::X86.finish_win64_avx
  end

  @[TargetFeature("+avx2,+fma")]
  def self.bf16_dot_f32_avx2_fma(a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Float32
    blocks = (n // 8).to_u64
    consts = BF16_CONSTS_AVX2.to_unsafe
    bits = 0_u32
    wide = n >= HALF_WIDE_MIN ? 1_u64 : 0_u64
    pa = a
    pb = b
    c = blocks
    asm("vxorps %xmm2, %xmm2, %xmm2
         testq $3, $3
         jz 2f
         vmovdqu 0($7), %ymm6
         vpxor %ymm7, %ymm7, %ymm7
         testq $8, $8
         jz 3f
         vxorps %xmm8, %xmm8, %xmm8
         vxorps %xmm9, %xmm9, %xmm9
         vxorps %xmm10, %xmm10, %xmm10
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
            : "1"(a), "2"(b), "3"(blocks), "r"(consts), "r"(wide)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
    acc = bits.unsafe_as(Float32)
    i = (blocks.to_i32) * 8
    while i < n
      acc += SIMD::BF16.to_f32_daz_scalar(a[i]) * SIMD::BF16.to_f32_daz_scalar(b[i])
      i += 1
    end
    acc
  end

  @[TargetFeature("+avx2")]
  def self.bf16_dot_f32_avx2(a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Float32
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
    SIMD::X86.finish_win64_avx
    acc = bits.unsafe_as(Float32)
    i = (blocks.to_i32) * 8
    while i < n
      acc += SIMD::BF16.to_f32_daz_scalar(a[i]) * SIMD::BF16.to_f32_daz_scalar(b[i])
      i += 1
    end
    acc
  end

  @[TargetFeature("+avx2,+fma")]
  def self.bf16_l2_squared_f32_avx2_fma(a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Float32
    blocks = (n // 8).to_u64
    bits = 0_u32
    wide = n >= BF16_L2_FMA_WIDE_MIN ? 1_u64 : 0_u64
    pa = a
    pb = b
    c = blocks
    asm("vxorps %xmm2, %xmm2, %xmm2
         testq $3, $3
         jz 2f
         testq $7, $7
         jz 3f
         vxorps %xmm8, %xmm8, %xmm8
         vxorps %xmm9, %xmm9, %xmm9
         vxorps %xmm10, %xmm10, %xmm10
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
            : "1"(a), "2"(b), "3"(blocks), "r"(wide)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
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
  def self.bf16_l2_squared_f32_avx2(a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Float32
    blocks = (n // 8).to_u64
    bits = 0_u32
    pa = a
    pb = b
    c = blocks
    asm("vxorps %xmm2, %xmm2, %xmm2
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
    SIMD::X86.finish_win64_avx
    acc = bits.unsafe_as(Float32)
    i = (blocks.to_i32) * 8
    while i < n
      diff = SIMD::BF16.to_f32_scalar(a[i]) - SIMD::BF16.to_f32_scalar(b[i])
      acc += diff * diff
      i += 1
    end
    acc
  end

  @[TargetFeature("+f16c,+avx2")]
  def self.fp16_add_avx2_f16c(dst : Pointer(UInt16), a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Nil
    blocks = (n // 8).to_u64
    d = dst
    pa = a
    pb = b
    c = blocks
    asm("testq $3, $3
         jz 2f
         1:
         vcvtph2ps ($1), %ymm0
         vcvtph2ps ($2), %ymm1
         vaddps %ymm1, %ymm0, %ymm0
         vcvtps2ph $$4, %ymm0, %xmm0
         vmovdqu %xmm0, ($0)
         addq $$16, $1
         addq $$16, $2
         addq $$16, $0
         decq $3
         jnz 1b
         2:
         vzeroupper"
            : "=r"(d), "=r"(pa), "=r"(pb), "=r"(c)
            : "0"(dst), "1"(a), "2"(b), "3"(blocks)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    done = (blocks.to_i32) * 8
    rem = n - done
    if rem >= 4 && CPU.f16c?
      SIMD::X86.finish_win64_avx
      fp16_add_f16c_128(dst + done, a + done, b + done, rem)
    else
      i = done
      while i < n
        dst[i] = SIMD::FP16.from_f32_scalar(SIMD::FP16.to_f32_scalar(a[i]) + SIMD::FP16.to_f32_scalar(b[i]))
        i += 1
      end
      SIMD::X86.finish_win64_avx
    end
  end

  @[TargetFeature("+f16c,+avx")]
  def self.fp16_add_f16c_128(dst : Pointer(UInt16), a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Nil
    blocks = (n // 4).to_u64
    d = dst
    pa = a
    pb = b
    c = blocks
    asm("testq $3, $3
         jz 2f
         1:
         vmovq ($1), %xmm0
         vcvtph2ps %xmm0, %xmm0
         vmovq ($2), %xmm1
         vcvtph2ps %xmm1, %xmm1
         vaddps %xmm1, %xmm0, %xmm0
         vcvtps2ph $$4, %xmm0, %xmm0
         vmovq %xmm0, ($0)
         addq $$8, $1
         addq $$8, $2
         addq $$8, $0
         decq $3
         jnz 1b
         2:
         vzeroupper"
            : "=r"(d), "=r"(pa), "=r"(pb), "=r"(c)
            : "0"(dst), "1"(a), "2"(b), "3"(blocks)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    i = (blocks.to_i32) * 4
    while i < n
      dst[i] = SIMD::FP16.from_f32_scalar(SIMD::FP16.to_f32_scalar(a[i]) + SIMD::FP16.to_f32_scalar(b[i]))
      i += 1
    end
    SIMD::X86.finish_win64_avx
  end

  @[TargetFeature("+f16c,+avx2")]
  def self.fp16_sub_avx2_f16c(dst : Pointer(UInt16), a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Nil
    blocks = (n // 8).to_u64
    d = dst
    pa = a
    pb = b
    c = blocks
    asm("testq $3, $3
         jz 2f
         1:
         vcvtph2ps ($1), %ymm0
         vcvtph2ps ($2), %ymm1
         vsubps %ymm1, %ymm0, %ymm0
         vcvtps2ph $$4, %ymm0, %xmm0
         vmovdqu %xmm0, ($0)
         addq $$16, $1
         addq $$16, $2
         addq $$16, $0
         decq $3
         jnz 1b
         2:
         vzeroupper"
            : "=r"(d), "=r"(pa), "=r"(pb), "=r"(c)
            : "0"(dst), "1"(a), "2"(b), "3"(blocks)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    done = (blocks.to_i32) * 8
    rem = n - done
    if rem >= 4 && CPU.f16c?
      SIMD::X86.finish_win64_avx
      fp16_sub_f16c_128(dst + done, a + done, b + done, rem)
    else
      i = done
      while i < n
        dst[i] = SIMD::FP16.from_f32_scalar(SIMD::FP16.to_f32_scalar(a[i]) - SIMD::FP16.to_f32_scalar(b[i]))
        i += 1
      end
      SIMD::X86.finish_win64_avx
    end
  end

  @[TargetFeature("+f16c,+avx")]
  def self.fp16_sub_f16c_128(dst : Pointer(UInt16), a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Nil
    blocks = (n // 4).to_u64
    d = dst
    pa = a
    pb = b
    c = blocks
    asm("testq $3, $3
         jz 2f
         1:
         vmovq ($1), %xmm0
         vcvtph2ps %xmm0, %xmm0
         vmovq ($2), %xmm1
         vcvtph2ps %xmm1, %xmm1
         vsubps %xmm1, %xmm0, %xmm0
         vcvtps2ph $$4, %xmm0, %xmm0
         vmovq %xmm0, ($0)
         addq $$8, $1
         addq $$8, $2
         addq $$8, $0
         decq $3
         jnz 1b
         2:
         vzeroupper"
            : "=r"(d), "=r"(pa), "=r"(pb), "=r"(c)
            : "0"(dst), "1"(a), "2"(b), "3"(blocks)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    i = (blocks.to_i32) * 4
    while i < n
      dst[i] = SIMD::FP16.from_f32_scalar(SIMD::FP16.to_f32_scalar(a[i]) - SIMD::FP16.to_f32_scalar(b[i]))
      i += 1
    end
    SIMD::X86.finish_win64_avx
  end

  @[TargetFeature("+f16c,+avx2")]
  def self.fp16_mul_avx2_f16c(dst : Pointer(UInt16), a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Nil
    blocks = (n // 8).to_u64
    d = dst
    pa = a
    pb = b
    c = blocks
    asm("testq $3, $3
         jz 2f
         1:
         vcvtph2ps ($1), %ymm0
         vcvtph2ps ($2), %ymm1
         vmulps %ymm1, %ymm0, %ymm0
         vcvtps2ph $$4, %ymm0, %xmm0
         vmovdqu %xmm0, ($0)
         addq $$16, $1
         addq $$16, $2
         addq $$16, $0
         decq $3
         jnz 1b
         2:
         vzeroupper"
            : "=r"(d), "=r"(pa), "=r"(pb), "=r"(c)
            : "0"(dst), "1"(a), "2"(b), "3"(blocks)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    done = (blocks.to_i32) * 8
    rem = n - done
    if rem >= 4 && CPU.f16c?
      SIMD::X86.finish_win64_avx
      fp16_mul_f16c_128(dst + done, a + done, b + done, rem)
    else
      i = done
      while i < n
        dst[i] = SIMD::FP16.from_f32_scalar(SIMD::FP16.to_f32_scalar(a[i]) * SIMD::FP16.to_f32_scalar(b[i]))
        i += 1
      end
      SIMD::X86.finish_win64_avx
    end
  end

  @[TargetFeature("+f16c,+avx")]
  def self.fp16_mul_f16c_128(dst : Pointer(UInt16), a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Nil
    blocks = (n // 4).to_u64
    d = dst
    pa = a
    pb = b
    c = blocks
    asm("testq $3, $3
         jz 2f
         1:
         vmovq ($1), %xmm0
         vcvtph2ps %xmm0, %xmm0
         vmovq ($2), %xmm1
         vcvtph2ps %xmm1, %xmm1
         vmulps %xmm1, %xmm0, %xmm0
         vcvtps2ph $$4, %xmm0, %xmm0
         vmovq %xmm0, ($0)
         addq $$8, $1
         addq $$8, $2
         addq $$8, $0
         decq $3
         jnz 1b
         2:
         vzeroupper"
            : "=r"(d), "=r"(pa), "=r"(pb), "=r"(c)
            : "0"(dst), "1"(a), "2"(b), "3"(blocks)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    i = (blocks.to_i32) * 4
    while i < n
      dst[i] = SIMD::FP16.from_f32_scalar(SIMD::FP16.to_f32_scalar(a[i]) * SIMD::FP16.to_f32_scalar(b[i]))
      i += 1
    end
    SIMD::X86.finish_win64_avx
  end

  @[TargetFeature("+f16c,+avx2")]
  def self.fp16_div_avx2_f16c(dst : Pointer(UInt16), a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Nil
    blocks = (n // 8).to_u64
    d = dst
    pa = a
    pb = b
    c = blocks
    asm("testq $3, $3
         jz 2f
         1:
         vcvtph2ps ($1), %ymm0
         vcvtph2ps ($2), %ymm1
         vdivps %ymm1, %ymm0, %ymm0
         vcvtps2ph $$4, %ymm0, %xmm0
         vmovdqu %xmm0, ($0)
         addq $$16, $1
         addq $$16, $2
         addq $$16, $0
         decq $3
         jnz 1b
         2:
         vzeroupper"
            : "=r"(d), "=r"(pa), "=r"(pb), "=r"(c)
            : "0"(dst), "1"(a), "2"(b), "3"(blocks)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    done = (blocks.to_i32) * 8
    rem = n - done
    if rem >= 4 && CPU.f16c?
      SIMD::X86.finish_win64_avx
      fp16_div_f16c_128(dst + done, a + done, b + done, rem)
    else
      i = done
      while i < n
        dst[i] = SIMD::FP16.from_f32_scalar(SIMD::FP16.to_f32_scalar(a[i]) / SIMD::FP16.to_f32_scalar(b[i]))
        i += 1
      end
      SIMD::X86.finish_win64_avx
    end
  end

  @[TargetFeature("+f16c,+avx")]
  def self.fp16_div_f16c_128(dst : Pointer(UInt16), a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Nil
    blocks = (n // 4).to_u64
    d = dst
    pa = a
    pb = b
    c = blocks
    asm("testq $3, $3
         jz 2f
         1:
         vmovq ($1), %xmm0
         vcvtph2ps %xmm0, %xmm0
         vmovq ($2), %xmm1
         vcvtph2ps %xmm1, %xmm1
         vdivps %xmm1, %xmm0, %xmm0
         vcvtps2ph $$4, %xmm0, %xmm0
         vmovq %xmm0, ($0)
         addq $$8, $1
         addq $$8, $2
         addq $$8, $0
         decq $3
         jnz 1b
         2:
         vzeroupper"
            : "=r"(d), "=r"(pa), "=r"(pb), "=r"(c)
            : "0"(dst), "1"(a), "2"(b), "3"(blocks)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    i = (blocks.to_i32) * 4
    while i < n
      dst[i] = SIMD::FP16.from_f32_scalar(SIMD::FP16.to_f32_scalar(a[i]) / SIMD::FP16.to_f32_scalar(b[i]))
      i += 1
    end
    SIMD::X86.finish_win64_avx
  end

  @[TargetFeature("+f16c,+avx2,+fma")]
  def self.fp16_fma_avx2_f16c_fma(dst : Pointer(UInt16), a : Pointer(UInt16), b : Pointer(UInt16), c : Pointer(UInt16), n : Int32) : Nil
    blocks = (n // 8).to_u64
    consts = FP16_RTO_CONSTS_AVX2.to_unsafe
    d = dst
    pa = a
    pb = b
    pc = c
    cnt = blocks
    asm("testq $4, $4
         jz 2f
         vmovdqu 0($10), %ymm10
         vmovdqu 32($10), %ymm11
         vpxor %ymm12, %ymm12, %ymm12
         1:
         vmovq ($1), %xmm0
         vcvtph2ps %xmm0, %xmm0
         vcvtps2pd %xmm0, %ymm0
         vmovq ($2), %xmm1
         vcvtph2ps %xmm1, %xmm1
         vcvtps2pd %xmm1, %ymm1
         vmovq ($3), %xmm2
         vcvtph2ps %xmm2, %xmm2
         vcvtps2pd %xmm2, %ymm2
         vfmadd213pd %ymm2, %ymm0, %ymm1
         vpand %ymm10, %ymm1, %ymm3
         vpcmpeqq %ymm12, %ymm3, %ymm3
         vpandn %ymm11, %ymm3, %ymm3
         vpandn %ymm1, %ymm10, %ymm1
         vpor %ymm3, %ymm1, %ymm1
         vcvtpd2ps %ymm1, %xmm4
         vmovq 8($1), %xmm0
         vcvtph2ps %xmm0, %xmm0
         vcvtps2pd %xmm0, %ymm0
         vmovq 8($2), %xmm1
         vcvtph2ps %xmm1, %xmm1
         vcvtps2pd %xmm1, %ymm1
         vmovq 8($3), %xmm2
         vcvtph2ps %xmm2, %xmm2
         vcvtps2pd %xmm2, %ymm2
         vfmadd213pd %ymm2, %ymm0, %ymm1
         vpand %ymm10, %ymm1, %ymm3
         vpcmpeqq %ymm12, %ymm3, %ymm3
         vpandn %ymm11, %ymm3, %ymm3
         vpandn %ymm1, %ymm10, %ymm1
         vpor %ymm3, %ymm1, %ymm1
         vcvtpd2ps %ymm1, %xmm5
         vinsertf128 $$1, %xmm5, %ymm4, %ymm4
         vcvtps2ph $$4, %ymm4, %xmm0
         vmovdqu %xmm0, ($0)
         addq $$16, $1
         addq $$16, $2
         addq $$16, $3
         addq $$16, $0
         decq $4
         jnz 1b
         2:
         vzeroupper"
            : "=r"(d), "=r"(pa), "=r"(pb), "=r"(pc), "=r"(cnt)
            : "0"(dst), "1"(a), "2"(b), "3"(c), "4"(blocks), "r"(consts)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    i = (blocks.to_i32) * 8
    while i < n
      dst[i] = fp16_fma_scalar(a[i], b[i], c[i])
      i += 1
    end
    SIMD::X86.finish_win64_avx
  end

  @[TargetFeature("+f16c,+avx2")]
  def self.fp16_fma_avx2_f16c(dst : Pointer(UInt16), a : Pointer(UInt16), b : Pointer(UInt16), c : Pointer(UInt16), n : Int32) : Nil
    blocks = (n // 8).to_u64
    consts = FP16_RTO_CONSTS_AVX2.to_unsafe
    d = dst
    pa = a
    pb = b
    pc = c
    cnt = blocks
    asm("testq $4, $4
         jz 2f
         vmovdqu 0($10), %ymm10
         vmovdqu 32($10), %ymm11
         vpxor %ymm12, %ymm12, %ymm12
         1:
         vmovq ($1), %xmm0
         vcvtph2ps %xmm0, %xmm0
         vcvtps2pd %xmm0, %ymm0
         vmovq ($2), %xmm1
         vcvtph2ps %xmm1, %xmm1
         vcvtps2pd %xmm1, %ymm1
         vmovq ($3), %xmm2
         vcvtph2ps %xmm2, %xmm2
         vcvtps2pd %xmm2, %ymm2
         vmulpd %ymm1, %ymm0, %ymm1
         vaddpd %ymm2, %ymm1, %ymm1
         vpand %ymm10, %ymm1, %ymm3
         vpcmpeqq %ymm12, %ymm3, %ymm3
         vpandn %ymm11, %ymm3, %ymm3
         vpandn %ymm1, %ymm10, %ymm1
         vpor %ymm3, %ymm1, %ymm1
         vcvtpd2ps %ymm1, %xmm4
         vmovq 8($1), %xmm0
         vcvtph2ps %xmm0, %xmm0
         vcvtps2pd %xmm0, %ymm0
         vmovq 8($2), %xmm1
         vcvtph2ps %xmm1, %xmm1
         vcvtps2pd %xmm1, %ymm1
         vmovq 8($3), %xmm2
         vcvtph2ps %xmm2, %xmm2
         vcvtps2pd %xmm2, %ymm2
         vmulpd %ymm1, %ymm0, %ymm1
         vaddpd %ymm2, %ymm1, %ymm1
         vpand %ymm10, %ymm1, %ymm3
         vpcmpeqq %ymm12, %ymm3, %ymm3
         vpandn %ymm11, %ymm3, %ymm3
         vpandn %ymm1, %ymm10, %ymm1
         vpor %ymm3, %ymm1, %ymm1
         vcvtpd2ps %ymm1, %xmm5
         vinsertf128 $$1, %xmm5, %ymm4, %ymm4
         vcvtps2ph $$4, %ymm4, %xmm0
         vmovdqu %xmm0, ($0)
         addq $$16, $1
         addq $$16, $2
         addq $$16, $3
         addq $$16, $0
         decq $4
         jnz 1b
         2:
         vzeroupper"
            : "=r"(d), "=r"(pa), "=r"(pb), "=r"(pc), "=r"(cnt)
            : "0"(dst), "1"(a), "2"(b), "3"(c), "4"(blocks), "r"(consts)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    i = (blocks.to_i32) * 8
    while i < n
      dst[i] = fp16_fma_scalar(a[i], b[i], c[i])
      i += 1
    end
    SIMD::X86.finish_win64_avx
  end

  @[TargetFeature("+f16c,+avx")]
  def self.fp16_fma_f16c_128(dst : Pointer(UInt16), a : Pointer(UInt16), b : Pointer(UInt16), c : Pointer(UInt16), n : Int32) : Nil
    blocks = (n // 4).to_u64
    consts = FP16_RTO_CONSTS_AVX2.to_unsafe
    d = dst
    pa = a
    pb = b
    pc = c
    cnt = blocks
    asm("testq $4, $4
         jz 2f
         vmovdqu 0($10), %xmm10
         vmovdqu 32($10), %xmm11
         vpxor %xmm12, %xmm12, %xmm12
         1:
         vmovq ($1), %xmm6
         vcvtph2ps %xmm6, %xmm6
         vmovq ($2), %xmm7
         vcvtph2ps %xmm7, %xmm7
         vmovq ($3), %xmm8
         vcvtph2ps %xmm8, %xmm8
         vcvtps2pd %xmm6, %xmm0
         vcvtps2pd %xmm7, %xmm1
         vcvtps2pd %xmm8, %xmm2
         vmulpd %xmm1, %xmm0, %xmm0
         vaddpd %xmm2, %xmm0, %xmm0
         vpand %xmm10, %xmm0, %xmm3
         vpcmpeqd %xmm12, %xmm3, %xmm3
         vpandn %xmm11, %xmm3, %xmm3
         vpandn %xmm0, %xmm10, %xmm0
         vpor %xmm3, %xmm0, %xmm0
         vcvtpd2ps %xmm0, %xmm4
         vmovhlps %xmm6, %xmm6, %xmm0
         vcvtps2pd %xmm0, %xmm0
         vmovhlps %xmm7, %xmm7, %xmm1
         vcvtps2pd %xmm1, %xmm1
         vmovhlps %xmm8, %xmm8, %xmm2
         vcvtps2pd %xmm2, %xmm2
         vmulpd %xmm1, %xmm0, %xmm0
         vaddpd %xmm2, %xmm0, %xmm0
         vpand %xmm10, %xmm0, %xmm3
         vpcmpeqd %xmm12, %xmm3, %xmm3
         vpandn %xmm11, %xmm3, %xmm3
         vpandn %xmm0, %xmm10, %xmm0
         vpor %xmm3, %xmm0, %xmm0
         vcvtpd2ps %xmm0, %xmm5
         vmovlhps %xmm5, %xmm4, %xmm4
         vcvtps2ph $$4, %xmm4, %xmm0
         vmovq %xmm0, ($0)
         addq $$8, $1
         addq $$8, $2
         addq $$8, $3
         addq $$8, $0
         decq $4
         jnz 1b
         2:
         vzeroupper"
            : "=r"(d), "=r"(pa), "=r"(pb), "=r"(pc), "=r"(cnt)
            : "0"(dst), "1"(a), "2"(b), "3"(c), "4"(blocks), "r"(consts)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    i = (blocks.to_i32) * 4
    while i < n
      dst[i] = fp16_fma_scalar(a[i], b[i], c[i])
      i += 1
    end
    SIMD::X86.finish_win64_avx
  end

  @[TargetFeature("+avx2")]
  def self.bf16_add_avx2(dst : Pointer(UInt16), a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Nil
    blocks = (n // 8).to_u64
    consts = BF16_CONSTS_AVX2.to_unsafe
    d = dst
    pa = a
    pb = b
    c = blocks
    asm("testq $3, $3
         jz 2f
         vmovdqu 0($8), %ymm8
         vmovdqu 32($8), %ymm9
         vmovdqu 64($8), %ymm10
         vmovdqu 96($8), %ymm11
         vmovdqu 128($8), %ymm12
         vpxor %ymm13, %ymm13, %ymm13
         1:
         vpmovzxwd ($1), %ymm0
         vpslld $$16, %ymm0, %ymm0
         vpmovzxwd ($2), %ymm1
         vpslld $$16, %ymm1, %ymm1
         vaddps %ymm1, %ymm0, %ymm0
         vpand %ymm8, %ymm0, %ymm1
         vpcmpeqd %ymm13, %ymm1, %ymm1
         vpand %ymm9, %ymm0, %ymm2
         vblendvps %ymm1, %ymm2, %ymm0, %ymm3
         vpsrld $$16, %ymm3, %ymm4
         vpand %ymm11, %ymm4, %ymm4
         vpaddd %ymm10, %ymm4, %ymm4
         vpaddd %ymm3, %ymm4, %ymm4
         vpsrld $$16, %ymm4, %ymm4
         vcmpunordps %ymm0, %ymm0, %ymm5
         vpsrld $$16, %ymm0, %ymm6
         vpor %ymm12, %ymm6, %ymm6
         vblendvps %ymm5, %ymm6, %ymm4, %ymm0
         vpackusdw %ymm0, %ymm0, %ymm0
         vpermq $$0xD8, %ymm0, %ymm0
         vmovdqu %xmm0, ($0)
         addq $$16, $1
         addq $$16, $2
         addq $$16, $0
         decq $3
         jnz 1b
         2:
         vzeroupper"
            : "=r"(d), "=r"(pa), "=r"(pb), "=r"(c)
            : "0"(dst), "1"(a), "2"(b), "3"(blocks), "r"(consts)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    done = (blocks.to_i32) * 8
    rem = n - done
    if rem >= 4
      SIMD::X86.finish_win64_avx
      bf16_add_sse2(dst + done, a + done, b + done, rem)
    else
      i = done
      while i < n
        dst[i] = SIMD::BF16.from_f32_scalar(SIMD::BF16.to_f32_scalar(a[i]) + SIMD::BF16.to_f32_scalar(b[i]))
        i += 1
      end
      SIMD::X86.finish_win64_avx
    end
  end

  @[TargetFeature("+avx2")]
  def self.bf16_sub_avx2(dst : Pointer(UInt16), a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Nil
    blocks = (n // 8).to_u64
    consts = BF16_CONSTS_AVX2.to_unsafe
    d = dst
    pa = a
    pb = b
    c = blocks
    asm("testq $3, $3
         jz 2f
         vmovdqu 0($8), %ymm8
         vmovdqu 32($8), %ymm9
         vmovdqu 64($8), %ymm10
         vmovdqu 96($8), %ymm11
         vmovdqu 128($8), %ymm12
         vpxor %ymm13, %ymm13, %ymm13
         1:
         vpmovzxwd ($1), %ymm0
         vpslld $$16, %ymm0, %ymm0
         vpmovzxwd ($2), %ymm1
         vpslld $$16, %ymm1, %ymm1
         vsubps %ymm1, %ymm0, %ymm0
         vpand %ymm8, %ymm0, %ymm1
         vpcmpeqd %ymm13, %ymm1, %ymm1
         vpand %ymm9, %ymm0, %ymm2
         vblendvps %ymm1, %ymm2, %ymm0, %ymm3
         vpsrld $$16, %ymm3, %ymm4
         vpand %ymm11, %ymm4, %ymm4
         vpaddd %ymm10, %ymm4, %ymm4
         vpaddd %ymm3, %ymm4, %ymm4
         vpsrld $$16, %ymm4, %ymm4
         vcmpunordps %ymm0, %ymm0, %ymm5
         vpsrld $$16, %ymm0, %ymm6
         vpor %ymm12, %ymm6, %ymm6
         vblendvps %ymm5, %ymm6, %ymm4, %ymm0
         vpackusdw %ymm0, %ymm0, %ymm0
         vpermq $$0xD8, %ymm0, %ymm0
         vmovdqu %xmm0, ($0)
         addq $$16, $1
         addq $$16, $2
         addq $$16, $0
         decq $3
         jnz 1b
         2:
         vzeroupper"
            : "=r"(d), "=r"(pa), "=r"(pb), "=r"(c)
            : "0"(dst), "1"(a), "2"(b), "3"(blocks), "r"(consts)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    done = (blocks.to_i32) * 8
    rem = n - done
    if rem >= 4
      SIMD::X86.finish_win64_avx
      bf16_sub_sse2(dst + done, a + done, b + done, rem)
    else
      i = done
      while i < n
        dst[i] = SIMD::BF16.from_f32_scalar(SIMD::BF16.to_f32_scalar(a[i]) - SIMD::BF16.to_f32_scalar(b[i]))
        i += 1
      end
      SIMD::X86.finish_win64_avx
    end
  end

  @[TargetFeature("+avx2")]
  def self.bf16_mul_avx2(dst : Pointer(UInt16), a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Nil
    blocks = (n // 8).to_u64
    consts = BF16_CONSTS_AVX2.to_unsafe
    d = dst
    pa = a
    pb = b
    c = blocks
    asm("testq $3, $3
         jz 2f
         vmovdqu 0($8), %ymm8
         vmovdqu 32($8), %ymm9
         vmovdqu 64($8), %ymm10
         vmovdqu 96($8), %ymm11
         vmovdqu 128($8), %ymm12
         vpxor %ymm13, %ymm13, %ymm13
         1:
         vpmovzxwd ($1), %ymm0
         vpslld $$16, %ymm0, %ymm0
         vpmovzxwd ($2), %ymm1
         vpslld $$16, %ymm1, %ymm1
         vmulps %ymm1, %ymm0, %ymm0
         vpand %ymm8, %ymm0, %ymm1
         vpcmpeqd %ymm13, %ymm1, %ymm1
         vpand %ymm9, %ymm0, %ymm2
         vblendvps %ymm1, %ymm2, %ymm0, %ymm3
         vpsrld $$16, %ymm3, %ymm4
         vpand %ymm11, %ymm4, %ymm4
         vpaddd %ymm10, %ymm4, %ymm4
         vpaddd %ymm3, %ymm4, %ymm4
         vpsrld $$16, %ymm4, %ymm4
         vcmpunordps %ymm0, %ymm0, %ymm5
         vpsrld $$16, %ymm0, %ymm6
         vpor %ymm12, %ymm6, %ymm6
         vblendvps %ymm5, %ymm6, %ymm4, %ymm0
         vpackusdw %ymm0, %ymm0, %ymm0
         vpermq $$0xD8, %ymm0, %ymm0
         vmovdqu %xmm0, ($0)
         addq $$16, $1
         addq $$16, $2
         addq $$16, $0
         decq $3
         jnz 1b
         2:
         vzeroupper"
            : "=r"(d), "=r"(pa), "=r"(pb), "=r"(c)
            : "0"(dst), "1"(a), "2"(b), "3"(blocks), "r"(consts)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    done = (blocks.to_i32) * 8
    rem = n - done
    if rem >= 4
      SIMD::X86.finish_win64_avx
      bf16_mul_sse2(dst + done, a + done, b + done, rem)
    else
      i = done
      while i < n
        dst[i] = SIMD::BF16.from_f32_scalar(SIMD::BF16.to_f32_scalar(a[i]) * SIMD::BF16.to_f32_scalar(b[i]))
        i += 1
      end
      SIMD::X86.finish_win64_avx
    end
  end

  @[TargetFeature("+avx2")]
  def self.bf16_div_avx2(dst : Pointer(UInt16), a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Nil
    blocks = (n // 8).to_u64
    consts = BF16_CONSTS_AVX2.to_unsafe
    d = dst
    pa = a
    pb = b
    c = blocks
    asm("testq $3, $3
         jz 2f
         vmovdqu 0($8), %ymm8
         vmovdqu 32($8), %ymm9
         vmovdqu 64($8), %ymm10
         vmovdqu 96($8), %ymm11
         vmovdqu 128($8), %ymm12
         vpxor %ymm13, %ymm13, %ymm13
         1:
         vpmovzxwd ($1), %ymm0
         vpslld $$16, %ymm0, %ymm0
         vpmovzxwd ($2), %ymm1
         vpslld $$16, %ymm1, %ymm1
         vdivps %ymm1, %ymm0, %ymm0
         vpand %ymm8, %ymm0, %ymm1
         vpcmpeqd %ymm13, %ymm1, %ymm1
         vpand %ymm9, %ymm0, %ymm2
         vblendvps %ymm1, %ymm2, %ymm0, %ymm3
         vpsrld $$16, %ymm3, %ymm4
         vpand %ymm11, %ymm4, %ymm4
         vpaddd %ymm10, %ymm4, %ymm4
         vpaddd %ymm3, %ymm4, %ymm4
         vpsrld $$16, %ymm4, %ymm4
         vcmpunordps %ymm0, %ymm0, %ymm5
         vpsrld $$16, %ymm0, %ymm6
         vpor %ymm12, %ymm6, %ymm6
         vblendvps %ymm5, %ymm6, %ymm4, %ymm0
         vpackusdw %ymm0, %ymm0, %ymm0
         vpermq $$0xD8, %ymm0, %ymm0
         vmovdqu %xmm0, ($0)
         addq $$16, $1
         addq $$16, $2
         addq $$16, $0
         decq $3
         jnz 1b
         2:
         vzeroupper"
            : "=r"(d), "=r"(pa), "=r"(pb), "=r"(c)
            : "0"(dst), "1"(a), "2"(b), "3"(blocks), "r"(consts)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    done = (blocks.to_i32) * 8
    rem = n - done
    if rem >= 4
      SIMD::X86.finish_win64_avx
      bf16_div_sse2(dst + done, a + done, b + done, rem)
    else
      i = done
      while i < n
        dst[i] = SIMD::BF16.from_f32_scalar(SIMD::BF16.to_f32_scalar(a[i]) / SIMD::BF16.to_f32_scalar(b[i]))
        i += 1
      end
      SIMD::X86.finish_win64_avx
    end
  end

  @[TargetFeature("+avx2,+fma")]
  def self.bf16_fma_avx2_fma(dst : Pointer(UInt16), a : Pointer(UInt16), b : Pointer(UInt16), c : Pointer(UInt16), n : Int32) : Nil
    blocks = (n // 8).to_u64
    consts = BF16_CONSTS_AVX2.to_unsafe
    d = dst
    pa = a
    pb = b
    pc = c
    cnt = blocks
    asm("testq $4, $4
         jz 2f
         vmovdqu 0($10), %ymm8
         vmovdqu 32($10), %ymm9
         vmovdqu 64($10), %ymm10
         vmovdqu 96($10), %ymm11
         vmovdqu 128($10), %ymm12
         vpxor %ymm13, %ymm13, %ymm13
         1:
         vpmovzxwd ($1), %ymm0
         vpslld $$16, %ymm0, %ymm0
         vpmovzxwd ($2), %ymm1
         vpslld $$16, %ymm1, %ymm1
         vpmovzxwd ($3), %ymm2
         vpslld $$16, %ymm2, %ymm2
         vfmadd213ps %ymm2, %ymm1, %ymm0
         vpand %ymm8, %ymm0, %ymm1
         vpcmpeqd %ymm13, %ymm1, %ymm1
         vpand %ymm9, %ymm0, %ymm2
         vblendvps %ymm1, %ymm2, %ymm0, %ymm3
         vpsrld $$16, %ymm3, %ymm4
         vpand %ymm11, %ymm4, %ymm4
         vpaddd %ymm10, %ymm4, %ymm4
         vpaddd %ymm3, %ymm4, %ymm4
         vpsrld $$16, %ymm4, %ymm4
         vcmpunordps %ymm0, %ymm0, %ymm5
         vpsrld $$16, %ymm0, %ymm6
         vpor %ymm12, %ymm6, %ymm6
         vblendvps %ymm5, %ymm6, %ymm4, %ymm0
         vpackusdw %ymm0, %ymm0, %ymm0
         vpermq $$0xD8, %ymm0, %ymm0
         vmovdqu %xmm0, ($0)
         addq $$16, $1
         addq $$16, $2
         addq $$16, $3
         addq $$16, $0
         decq $4
         jnz 1b
         2:
         vzeroupper"
            : "=r"(d), "=r"(pa), "=r"(pb), "=r"(pc), "=r"(cnt)
            : "0"(dst), "1"(a), "2"(b), "3"(c), "4"(blocks), "r"(consts)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    done = (blocks.to_i32) * 8
    rem = n - done
    if rem >= 4
      SIMD::X86.finish_win64_avx
      bf16_fma_sse2(dst + done, a + done, b + done, c + done, rem)
    else
      i = done
      while i < n
        dst[i] = bf16_fma_scalar(a[i], b[i], c[i])
        i += 1
      end
      SIMD::X86.finish_win64_avx
    end
  end

  @[TargetFeature("+avx2")]
  def self.bf16_fma_avx2(dst : Pointer(UInt16), a : Pointer(UInt16), b : Pointer(UInt16), c : Pointer(UInt16), n : Int32) : Nil
    blocks = (n // 8).to_u64
    consts = BF16_CONSTS_AVX2.to_unsafe
    d = dst
    pa = a
    pb = b
    pc = c
    cnt = blocks
    asm("testq $4, $4
         jz 2f
         vmovdqu 0($10), %ymm8
         vmovdqu 32($10), %ymm9
         vmovdqu 64($10), %ymm10
         vmovdqu 96($10), %ymm11
         vmovdqu 128($10), %ymm12
         vpxor %ymm13, %ymm13, %ymm13
         1:
         vpmovzxwd ($1), %ymm0
         vpslld $$16, %ymm0, %ymm0
         vpmovzxwd ($2), %ymm1
         vpslld $$16, %ymm1, %ymm1
         vpmovzxwd ($3), %ymm2
         vpslld $$16, %ymm2, %ymm2
         vcvtps2pd %xmm0, %ymm3
         vcvtps2pd %xmm1, %ymm4
         vcvtps2pd %xmm2, %ymm5
         vmulpd %ymm4, %ymm3, %ymm3
         vaddpd %ymm5, %ymm3, %ymm3
         vcvtpd2ps %ymm3, %xmm3
         vextractf128 $$1, %ymm0, %xmm0
         vextractf128 $$1, %ymm1, %xmm1
         vextractf128 $$1, %ymm2, %xmm2
         vcvtps2pd %xmm0, %ymm4
         vcvtps2pd %xmm1, %ymm5
         vcvtps2pd %xmm2, %ymm6
         vmulpd %ymm5, %ymm4, %ymm4
         vaddpd %ymm6, %ymm4, %ymm4
         vcvtpd2ps %ymm4, %xmm4
         vinsertf128 $$1, %xmm4, %ymm3, %ymm0
         vpand %ymm8, %ymm0, %ymm1
         vpcmpeqd %ymm13, %ymm1, %ymm1
         vpand %ymm9, %ymm0, %ymm2
         vblendvps %ymm1, %ymm2, %ymm0, %ymm3
         vpsrld $$16, %ymm3, %ymm4
         vpand %ymm11, %ymm4, %ymm4
         vpaddd %ymm10, %ymm4, %ymm4
         vpaddd %ymm3, %ymm4, %ymm4
         vpsrld $$16, %ymm4, %ymm4
         vcmpunordps %ymm0, %ymm0, %ymm5
         vpsrld $$16, %ymm0, %ymm6
         vpor %ymm12, %ymm6, %ymm6
         vblendvps %ymm5, %ymm6, %ymm4, %ymm0
         vpackusdw %ymm0, %ymm0, %ymm0
         vpermq $$0xD8, %ymm0, %ymm0
         vmovdqu %xmm0, ($0)
         addq $$16, $1
         addq $$16, $2
         addq $$16, $3
         addq $$16, $0
         decq $4
         jnz 1b
         2:
         vzeroupper"
            : "=r"(d), "=r"(pa), "=r"(pb), "=r"(pc), "=r"(cnt)
            : "0"(dst), "1"(a), "2"(b), "3"(c), "4"(blocks), "r"(consts)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    done = (blocks.to_i32) * 8
    rem = n - done
    if rem >= 4
      SIMD::X86.finish_win64_avx
      bf16_fma_sse2(dst + done, a + done, b + done, c + done, rem)
    else
      i = done
      while i < n
        dst[i] = bf16_fma_scalar(a[i], b[i], c[i])
        i += 1
      end
      SIMD::X86.finish_win64_avx
    end
  end
end
