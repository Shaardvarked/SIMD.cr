# Track 4 Wave 2: x86-64 IEEE 754 binary16 (FP16) & BFloat16 (BF16) SIMD kernels.
#
# Implements AVX-512F/BW/DQ/VL/BF16, AVX2+F16C+FMA, AVX2+FMA, AVX2, F16C-128, and SSE2.

# :nodoc:
module SIMD::HalfFloatDetail
  # Module-level constant tables (R14: zero runtime heap allocation).
  # Layout for 8xUInt32 (32-byte AVX2) / 4xUInt32 (16-byte SSE2) blocks:
  #   offset 0:   0x7F80_0000_u32 (F32 exponent mask)
  #   offset 32:  0x8000_0000_u32 (F32 sign mask)
  #   offset 64:  0x0000_7FFF_u32 (BF16 RNE rounding bias base)
  #   offset 96:  0x0000_0001_u32 (BF16 LSB mask)
  #   offset 128: 0x0000_0040_u32 (BF16 quiet NaN bit after >> 16)
  private BF16_CONSTS_AVX2 = StaticArray[
    0x7F80_0000_u32, 0x7F80_0000_u32, 0x7F80_0000_u32, 0x7F80_0000_u32,
    0x7F80_0000_u32, 0x7F80_0000_u32, 0x7F80_0000_u32, 0x7F80_0000_u32,
    0x8000_0000_u32, 0x8000_0000_u32, 0x8000_0000_u32, 0x8000_0000_u32,
    0x8000_0000_u32, 0x8000_0000_u32, 0x8000_0000_u32, 0x8000_0000_u32,
    0x0000_7FFF_u32, 0x0000_7FFF_u32, 0x0000_7FFF_u32, 0x0000_7FFF_u32,
    0x0000_7FFF_u32, 0x0000_7FFF_u32, 0x0000_7FFF_u32, 0x0000_7FFF_u32,
    0x0000_0001_u32, 0x0000_0001_u32, 0x0000_0001_u32, 0x0000_0001_u32,
    0x0000_0001_u32, 0x0000_0001_u32, 0x0000_0001_u32, 0x0000_0001_u32,
    0x0000_0040_u32, 0x0000_0040_u32, 0x0000_0040_u32, 0x0000_0040_u32,
    0x0000_0040_u32, 0x0000_0040_u32, 0x0000_0040_u32, 0x0000_0040_u32,
  ]

  # Module-level constant table for Boldo-Melquiond Round-to-Odd (F64 -> F32 -> FP16).
  # Layout for 4xUInt64 (32-byte AVX2) / 2xUInt64 (16-byte F16C-128) blocks:
  #   offset 0:  0x0000_0000_1FFF_FFFF_u64 (low 29 dropped F64 mantissa bits)
  #   offset 32: 0x0000_0000_2000_0000_u64 (bit 29 = LSB of F32 significand)
  private FP16_RTO_CONSTS_AVX2 = StaticArray[
    0x0000_0000_1FFF_FFFF_u64, 0x0000_0000_1FFF_FFFF_u64,
    0x0000_0000_1FFF_FFFF_u64, 0x0000_0000_1FFF_FFFF_u64,
    0x0000_0000_2000_0000_u64, 0x0000_0000_2000_0000_u64,
    0x0000_0000_2000_0000_u64, 0x0000_0000_2000_0000_u64,
  ]

  # -------------------------------------------------------------------------
  # x86-64 FP16 kernels
  # -------------------------------------------------------------------------

  @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl")]
  def self.fp16_to_f32_avx512(dst : Pointer(Float32), src : Pointer(UInt16), n : Int32) : Nil
    blocks = (n // 16).to_u64
    d = dst
    s = src
    c = blocks
    asm("testq $2, $2
         jz 2f
         1:
         vmovdqu ($1), %ymm0
         vcvtph2ps %ymm0, %zmm1
         vmovups %zmm1, ($0)
         addq $$32, $1
         addq $$64, $0
         decq $2
         jnz 1b
         2:
         vzeroupper"
            : "=r"(d), "=r"(s), "=r"(c)
            : "0"(dst), "1"(src), "2"(blocks)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    done = (blocks.to_i32) * 16
    rem = n - done
    if rem >= 8 && CPU.f16c_avx2?
      fp16_to_f32_avx2_f16c(dst + done, src + done, rem)
    else
      i = done
      while i < n
        dst[i] = SIMD::FP16.to_f32_scalar(src[i])
        i += 1
      end
    end
  end

  @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl")]
  def self.fp16_from_f32_avx512(dst : Pointer(UInt16), src : Pointer(Float32), n : Int32) : Nil
    blocks = (n // 16).to_u64
    d = dst
    s = src
    c = blocks
    asm("testq $2, $2
         jz 2f
         1:
         vmovups ($1), %zmm0
         vcvtps2ph $$0, %zmm0, %ymm1
         vmovdqu %ymm1, ($0)
         addq $$64, $1
         addq $$32, $0
         decq $2
         jnz 1b
         2:
         vzeroupper"
            : "=r"(d), "=r"(s), "=r"(c)
            : "0"(dst), "1"(src), "2"(blocks)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    done = (blocks.to_i32) * 16
    rem = n - done
    if rem >= 8 && CPU.f16c_avx2?
      fp16_from_f32_avx2_f16c(dst + done, src + done, rem)
    else
      i = done
      while i < n
        dst[i] = SIMD::FP16.from_f32_scalar(src[i])
        i += 1
      end
    end
  end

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
  end

  @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl,+fma")]
  def self.fp16_dot_f32_avx512(a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Float32
    blocks = (n // 16).to_u64
    bits = 0_u32
    pa = a
    pb = b
    c = blocks
    asm("vxorps %xmm2, %xmm2, %xmm2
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

  @[TargetFeature("+f16c,+avx2,+fma")]
  def self.fp16_dot_f32_avx2_f16c_fma(a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Float32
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
      acc += SIMD::FP16.to_f32_scalar(a[i]) * SIMD::FP16.to_f32_scalar(b[i])
      i += 1
    end
    acc
  end

  @[TargetFeature("+f16c,+avx2")]
  def self.fp16_dot_f32_avx2_f16c(a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Float32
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

  @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl,+fma")]
  def self.fp16_l2_squared_f32_avx512(a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Float32
    blocks = (n // 16).to_u64
    bits = 0_u32
    pa = a
    pb = b
    c = blocks
    asm("vxorps %xmm2, %xmm2, %xmm2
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
  def self.fp16_l2_squared_f32_avx2_f16c_fma(a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Float32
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
  def self.fp16_l2_squared_f32_avx2_f16c(a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Float32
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

  # -------------------------------------------------------------------------
  # x86-64 BF16 kernels
  # -------------------------------------------------------------------------

  @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl")]
  def self.bf16_to_f32_avx512(dst : Pointer(Float32), src : Pointer(UInt16), n : Int32) : Nil
    blocks = (n // 16).to_u64
    d = dst
    s = src
    c = blocks
    asm("testq $2, $2
         jz 2f
         1:
         vpmovzxwd ($1), %zmm0
         vpslld $$16, %zmm0, %zmm0
         vmovups %zmm0, ($0)
         addq $$32, $1
         addq $$64, $0
         decq $2
         jnz 1b
         2:
         vzeroupper"
            : "=r"(d), "=r"(s), "=r"(c)
            : "0"(dst), "1"(src), "2"(blocks)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    i = (blocks.to_i32) * 16
    while i < n
      dst[i] = SIMD::BF16.to_f32_scalar(src[i])
      i += 1
    end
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
  end

  def self.bf16_to_f32_sse2(dst : Pointer(Float32), src : Pointer(UInt16), n : Int32) : Nil
    blocks = (n // 4).to_u64
    d = dst
    s = src
    c = blocks
    asm("testq $2, $2
         jz 2f
         pxor %xmm2, %xmm2
         1:
         movq ($1), %xmm0
         movdqa %xmm2, %xmm1
         punpcklwd %xmm0, %xmm1
         movups %xmm1, ($0)
         addq $$8, $1
         addq $$16, $0
         decq $2
         jnz 1b
         2:"
            : "=r"(d), "=r"(s), "=r"(c)
            : "0"(dst), "1"(src), "2"(blocks)
            : "xmm0", "xmm1", "xmm2", "cc", "memory" : "volatile")
    i = (blocks.to_i32) * 4
    while i < n
      dst[i] = SIMD::BF16.to_f32_scalar(src[i])
      i += 1
    end
  end

  @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl,+avx512bf16")]
  def self.bf16_from_f32_avx512bf16(dst : Pointer(UInt16), src : Pointer(Float32), n : Int32) : Nil
    blocks = (n // 16).to_u64
    d = dst
    s = src
    c = blocks
    asm("testq $2, $2
         jz 2f
         1:
         vmovups ($1), %zmm0
         vcvtneps2bf16 %zmm0, %ymm1
         vmovdqu %ymm1, ($0)
         addq $$64, $1
         addq $$32, $0
         decq $2
         jnz 1b
         2:
         vzeroupper"
            : "=r"(d), "=r"(s), "=r"(c)
            : "0"(dst), "1"(src), "2"(blocks)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    done = (blocks.to_i32) * 16
    rem = n - done
    if rem >= 8
      bf16_from_f32_avx2(dst + done, src + done, rem)
    else
      i = done
      while i < n
        dst[i] = SIMD::BF16.from_f32_scalar(src[i])
        i += 1
      end
    end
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
  end

  def self.bf16_from_f32_sse2(dst : Pointer(UInt16), src : Pointer(Float32), n : Int32) : Nil
    blocks = (n // 4).to_u64
    consts = BF16_CONSTS_AVX2.to_unsafe
    d = dst
    s = src
    c = blocks
    asm("testq $2, $2
         jz 2f
         movdqu 0($6), %xmm8
         movdqu 32($6), %xmm9
         movdqu 64($6), %xmm10
         movdqu 96($6), %xmm11
         movdqu 128($6), %xmm12
         pxor %xmm13, %xmm13
         1:
         movups ($1), %xmm0
         movdqa %xmm0, %xmm1
         pand %xmm8, %xmm1
         pcmpeqd %xmm13, %xmm1
         movdqa %xmm0, %xmm2
         pand %xmm9, %xmm2
         movdqa %xmm1, %xmm3
         pandn %xmm0, %xmm3
         pand %xmm1, %xmm2
         por %xmm2, %xmm3
         movdqa %xmm3, %xmm4
         psrld $$16, %xmm4
         pand %xmm11, %xmm4
         paddd %xmm10, %xmm4
         paddd %xmm3, %xmm4
         psrld $$16, %xmm4
         movaps %xmm0, %xmm5
         cmpunordps %xmm0, %xmm5
         movdqa %xmm0, %xmm6
         psrld $$16, %xmm6
         por %xmm12, %xmm6
         movdqa %xmm5, %xmm7
         pandn %xmm4, %xmm7
         pand %xmm5, %xmm6
         por %xmm6, %xmm7
         pshuflw $$0xD8, %xmm7, %xmm7
         pshufhw $$0xD8, %xmm7, %xmm7
         pshufd $$0xD8, %xmm7, %xmm7
         movq %xmm7, ($0)
         addq $$16, $1
         addq $$8, $0
         decq $2
         jnz 1b
         2:"
            : "=r"(d), "=r"(s), "=r"(c)
            : "0"(dst), "1"(src), "2"(blocks), "r"(consts)
            : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7",
              "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13",
              "cc", "memory" : "volatile")
    i = (blocks.to_i32) * 4
    while i < n
      dst[i] = SIMD::BF16.from_f32_scalar(src[i])
      i += 1
    end
  end

  @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl,+avx512bf16")]
  def self.bf16_dot_f32_avx512bf16(a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Float32
    blocks = (n // 32).to_u64
    bits = 0_u32
    pa = a
    pb = b
    c = blocks
    asm("vxorps %xmm2, %xmm2, %xmm2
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

  @[TargetFeature("+avx2,+fma")]
  def self.bf16_dot_f32_avx2_fma(a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Float32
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
    acc = bits.unsafe_as(Float32)
    i = (blocks.to_i32) * 8
    while i < n
      acc += SIMD::BF16.to_f32_daz_scalar(a[i]) * SIMD::BF16.to_f32_daz_scalar(b[i])
      i += 1
    end
    acc
  end

  def self.bf16_dot_f32_sse2(a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Float32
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
            : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "cc", "memory" : "volatile")
    acc = bits.unsafe_as(Float32)
    i = (blocks.to_i32) * 4
    while i < n
      acc += SIMD::BF16.to_f32_daz_scalar(a[i]) * SIMD::BF16.to_f32_daz_scalar(b[i])
      i += 1
    end
    acc
  end

  @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl,+fma")]
  def self.bf16_l2_squared_f32_avx512(a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Float32
    blocks = (n // 16).to_u64
    bits = 0_u32
    pa = a
    pb = b
    c = blocks
    asm("vxorps %xmm2, %xmm2, %xmm2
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
  def self.bf16_l2_squared_f32_avx2_fma(a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Float32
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
    acc = bits.unsafe_as(Float32)
    i = (blocks.to_i32) * 8
    while i < n
      diff = SIMD::BF16.to_f32_scalar(a[i]) - SIMD::BF16.to_f32_scalar(b[i])
      acc += diff * diff
      i += 1
    end
    acc
  end

  def self.bf16_l2_squared_f32_sse2(a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Float32
    blocks = (n // 4).to_u64
    bits = 0_u32
    pa = a
    pb = b
    c = blocks
    asm("xorps %xmm2, %xmm2
         testq $3, $3
         jz 2f
         pxor %xmm4, %xmm4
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
            : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "cc", "memory" : "volatile")
    acc = bits.unsafe_as(Float32)
    i = (blocks.to_i32) * 4
    while i < n
      diff = SIMD::BF16.to_f32_scalar(a[i]) - SIMD::BF16.to_f32_scalar(b[i])
      acc += diff * diff
      i += 1
    end
    acc
  end

  # -------------------------------------------------------------------------
  # x86-64 FP16 arithmetic kernels (Track 4 Expansion · Lane 2)
  # -------------------------------------------------------------------------

  @[TargetFeature("+avx512f,+avx512bw,+avx512vl,+avx512fp16")]
  def self.fp16_add_avx512fp16(dst : Pointer(UInt16), a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Nil
    blocks = (n // 32).to_u64
    d = dst
    pa = a
    pb = b
    c = blocks
    asm("testq $3, $3
         jz 2f
         1:
         vmovdqu16 ($1), %zmm0
         vmovdqu16 ($2), %zmm1
         vaddph %zmm1, %zmm0, %zmm0
         vmovdqu16 %zmm0, ($0)
         addq $$64, $1
         addq $$64, $2
         addq $$64, $0
         decq $3
         jnz 1b
         2:
         vzeroupper"
            : "=r"(d), "=r"(pa), "=r"(pb), "=r"(c)
            : "0"(dst), "1"(a), "2"(b), "3"(blocks)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    done = (blocks.to_i32) * 32
    rem = n - done
    if rem >= 8 && CPU.f16c_avx2?
      fp16_add_avx2_f16c(dst + done, a + done, b + done, rem)
    elsif rem >= 4 && CPU.f16c?
      fp16_add_f16c_128(dst + done, a + done, b + done, rem)
    else
      i = done
      while i < n
        dst[i] = SIMD::FP16.from_f32_scalar(SIMD::FP16.to_f32_scalar(a[i]) + SIMD::FP16.to_f32_scalar(b[i]))
        i += 1
      end
    end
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
      fp16_add_f16c_128(dst + done, a + done, b + done, rem)
    else
      i = done
      while i < n
        dst[i] = SIMD::FP16.from_f32_scalar(SIMD::FP16.to_f32_scalar(a[i]) + SIMD::FP16.to_f32_scalar(b[i]))
        i += 1
      end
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
  end

  @[TargetFeature("+avx512f,+avx512bw,+avx512vl,+avx512fp16")]
  def self.fp16_sub_avx512fp16(dst : Pointer(UInt16), a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Nil
    blocks = (n // 32).to_u64
    d = dst
    pa = a
    pb = b
    c = blocks
    asm("testq $3, $3
         jz 2f
         1:
         vmovdqu16 ($1), %zmm0
         vmovdqu16 ($2), %zmm1
         vsubph %zmm1, %zmm0, %zmm0
         vmovdqu16 %zmm0, ($0)
         addq $$64, $1
         addq $$64, $2
         addq $$64, $0
         decq $3
         jnz 1b
         2:
         vzeroupper"
            : "=r"(d), "=r"(pa), "=r"(pb), "=r"(c)
            : "0"(dst), "1"(a), "2"(b), "3"(blocks)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    done = (blocks.to_i32) * 32
    rem = n - done
    if rem >= 8 && CPU.f16c_avx2?
      fp16_sub_avx2_f16c(dst + done, a + done, b + done, rem)
    elsif rem >= 4 && CPU.f16c?
      fp16_sub_f16c_128(dst + done, a + done, b + done, rem)
    else
      i = done
      while i < n
        dst[i] = SIMD::FP16.from_f32_scalar(SIMD::FP16.to_f32_scalar(a[i]) - SIMD::FP16.to_f32_scalar(b[i]))
        i += 1
      end
    end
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
      fp16_sub_f16c_128(dst + done, a + done, b + done, rem)
    else
      i = done
      while i < n
        dst[i] = SIMD::FP16.from_f32_scalar(SIMD::FP16.to_f32_scalar(a[i]) - SIMD::FP16.to_f32_scalar(b[i]))
        i += 1
      end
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
  end

  @[TargetFeature("+avx512f,+avx512bw,+avx512vl,+avx512fp16")]
  def self.fp16_mul_avx512fp16(dst : Pointer(UInt16), a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Nil
    blocks = (n // 32).to_u64
    d = dst
    pa = a
    pb = b
    c = blocks
    asm("testq $3, $3
         jz 2f
         1:
         vmovdqu16 ($1), %zmm0
         vmovdqu16 ($2), %zmm1
         vmulph %zmm1, %zmm0, %zmm0
         vmovdqu16 %zmm0, ($0)
         addq $$64, $1
         addq $$64, $2
         addq $$64, $0
         decq $3
         jnz 1b
         2:
         vzeroupper"
            : "=r"(d), "=r"(pa), "=r"(pb), "=r"(c)
            : "0"(dst), "1"(a), "2"(b), "3"(blocks)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    done = (blocks.to_i32) * 32
    rem = n - done
    if rem >= 8 && CPU.f16c_avx2?
      fp16_mul_avx2_f16c(dst + done, a + done, b + done, rem)
    elsif rem >= 4 && CPU.f16c?
      fp16_mul_f16c_128(dst + done, a + done, b + done, rem)
    else
      i = done
      while i < n
        dst[i] = SIMD::FP16.from_f32_scalar(SIMD::FP16.to_f32_scalar(a[i]) * SIMD::FP16.to_f32_scalar(b[i]))
        i += 1
      end
    end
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
      fp16_mul_f16c_128(dst + done, a + done, b + done, rem)
    else
      i = done
      while i < n
        dst[i] = SIMD::FP16.from_f32_scalar(SIMD::FP16.to_f32_scalar(a[i]) * SIMD::FP16.to_f32_scalar(b[i]))
        i += 1
      end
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
  end

  @[TargetFeature("+avx512f,+avx512bw,+avx512vl,+avx512fp16")]
  def self.fp16_div_avx512fp16(dst : Pointer(UInt16), a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Nil
    blocks = (n // 32).to_u64
    d = dst
    pa = a
    pb = b
    c = blocks
    # On Intel Sapphire/Emerald/Granite Rapids, 512-bit vdivph is throughput-limited
    # (~1.1 elem/cycle). For finite non-special lanes, F32 vrcp14ps (< 2^-14 error)
    # + one FMA residual correction (q0 = a*r0; e = a - b*q0; q1 = q0 + e*r0, error < 2^-28)
    # is 100% IEEE-754 bit-exact with binary16 division (verified across all 1.007B finite
    # positive pairs) while running >2.4x faster. Blocks with -0.0/Inf/NaN in a (0x9D)
    # or ±0.0/Inf/NaN in b (0x9F) fall back to hardware vdivph.
    asm("testq $3, $3
         jz 2f
         1:
         vfpclassphz $$0x9D, ($1), %k1
         vfpclassphz $$0x9F, ($2), %k2
         kord %k1, %k2, %k1
         ktestd %k1, %k1
         jnz 3f
         vcvtph2ps ($1), %zmm0
         vcvtph2ps ($2), %zmm1
         vcvtph2ps 32($1), %zmm2
         vcvtph2ps 32($2), %zmm3
         vrcp14ps %zmm1, %zmm4
         vrcp14ps %zmm3, %zmm5
         vmulps %zmm4, %zmm0, %zmm6
         vmulps %zmm5, %zmm2, %zmm7
         vfnmadd231ps %zmm1, %zmm6, %zmm0
         vfnmadd231ps %zmm3, %zmm7, %zmm2
         vfmadd231ps %zmm4, %zmm0, %zmm6
         vfmadd231ps %zmm5, %zmm2, %zmm7
         vcvtps2ph $$4, %zmm6, ($0)
         vcvtps2ph $$4, %zmm7, 32($0)
         jmp 4f
         3:
         vmovdqu16 ($1), %zmm0
         vmovdqu16 ($2), %zmm1
         vdivph %zmm1, %zmm0, %zmm0
         vmovdqu16 %zmm0, ($0)
         4:
         addq $$64, $1
         addq $$64, $2
         addq $$64, $0
         decq $3
         jnz 1b
         2:
         vzeroupper"
            : "=r"(d), "=r"(pa), "=r"(pb), "=r"(c)
            : "0"(dst), "1"(a), "2"(b), "3"(blocks)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "k1", "k2", "cc", "memory" : "volatile")
    done = (blocks.to_i32) * 32
    rem = n - done
    if rem >= 8 && CPU.f16c_avx2?
      fp16_div_avx2_f16c(dst + done, a + done, b + done, rem)
    elsif rem >= 4 && CPU.f16c?
      fp16_div_f16c_128(dst + done, a + done, b + done, rem)
    else
      i = done
      while i < n
        dst[i] = SIMD::FP16.from_f32_scalar(SIMD::FP16.to_f32_scalar(a[i]) / SIMD::FP16.to_f32_scalar(b[i]))
        i += 1
      end
    end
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
      fp16_div_f16c_128(dst + done, a + done, b + done, rem)
    else
      i = done
      while i < n
        dst[i] = SIMD::FP16.from_f32_scalar(SIMD::FP16.to_f32_scalar(a[i]) / SIMD::FP16.to_f32_scalar(b[i]))
        i += 1
      end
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
  end

  @[TargetFeature("+avx512f,+avx512bw,+avx512vl,+avx512fp16")]
  def self.fp16_fma_avx512fp16(dst : Pointer(UInt16), a : Pointer(UInt16), b : Pointer(UInt16), c : Pointer(UInt16), n : Int32) : Nil
    blocks = (n // 32).to_u64
    d = dst
    pa = a
    pb = b
    pc = c
    cnt = blocks
    asm("testq $4, $4
         jz 2f
         1:
         vmovdqu16 ($1), %zmm0
         vmovdqu16 ($2), %zmm1
         vmovdqu16 ($3), %zmm2
         vfmadd213ph %zmm2, %zmm0, %zmm1
         vmovdqu16 %zmm1, ($0)
         addq $$64, $1
         addq $$64, $2
         addq $$64, $3
         addq $$64, $0
         decq $4
         jnz 1b
         2:
         vzeroupper"
            : "=r"(d), "=r"(pa), "=r"(pb), "=r"(pc), "=r"(cnt)
            : "0"(dst), "1"(a), "2"(b), "3"(c), "4"(blocks)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    i = (blocks.to_i32) * 32
    while i < n
      dst[i] = fp16_fma_scalar(a[i], b[i], c[i])
      i += 1
    end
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
  end

  # -------------------------------------------------------------------------
  # x86-64 BF16 arithmetic kernels (Track 4 Expansion · Lane 3)
  # -------------------------------------------------------------------------

  @[TargetFeature("+avx512f,+avx512bw,+avx512vl,+avx512bf16")]
  def self.bf16_add_avx512bf16(dst : Pointer(UInt16), a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Nil
    blocks = (n // 16).to_u64
    d = dst
    pa = a
    pb = b
    c = blocks
    asm("testq $3, $3
         jz 2f
         1:
         vpmovzxwd ($1), %zmm0
         vpslld $$16, %zmm0, %zmm0
         vpmovzxwd ($2), %zmm1
         vpslld $$16, %zmm1, %zmm1
         vaddps %zmm1, %zmm0, %zmm0
         vcvtneps2bf16 %zmm0, %ymm0
         vmovdqu %ymm0, ($0)
         addq $$32, $1
         addq $$32, $2
         addq $$32, $0
         decq $3
         jnz 1b
         2:
         vzeroupper"
            : "=r"(d), "=r"(pa), "=r"(pb), "=r"(c)
            : "0"(dst), "1"(a), "2"(b), "3"(blocks)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    done = (blocks.to_i32) * 16
    rem = n - done
    if rem >= 8
      bf16_add_avx2(dst + done, a + done, b + done, rem)
    elsif rem >= 4
      bf16_add_sse2(dst + done, a + done, b + done, rem)
    else
      i = done
      while i < n
        dst[i] = SIMD::BF16.from_f32_scalar(SIMD::BF16.to_f32_scalar(a[i]) + SIMD::BF16.to_f32_scalar(b[i]))
        i += 1
      end
    end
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
      bf16_add_sse2(dst + done, a + done, b + done, rem)
    else
      i = done
      while i < n
        dst[i] = SIMD::BF16.from_f32_scalar(SIMD::BF16.to_f32_scalar(a[i]) + SIMD::BF16.to_f32_scalar(b[i]))
        i += 1
      end
    end
  end

  def self.bf16_add_sse2(dst : Pointer(UInt16), a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Nil
    blocks = (n // 4).to_u64
    consts = BF16_CONSTS_AVX2.to_unsafe
    d = dst
    pa = a
    pb = b
    c = blocks
    asm("testq $3, $3
         jz 2f
         movdqu 0($8), %xmm8
         movdqu 32($8), %xmm9
         movdqu 64($8), %xmm10
         movdqu 96($8), %xmm11
         movdqu 128($8), %xmm12
         pxor %xmm13, %xmm13
         1:
         movq ($1), %xmm1
         movdqa %xmm13, %xmm0
         punpcklwd %xmm1, %xmm0
         movq ($2), %xmm2
         movdqa %xmm13, %xmm1
         punpcklwd %xmm2, %xmm1
         addps %xmm1, %xmm0
         movdqa %xmm0, %xmm1
         pand %xmm8, %xmm1
         pcmpeqd %xmm13, %xmm1
         movdqa %xmm0, %xmm2
         pand %xmm9, %xmm2
         movdqa %xmm1, %xmm3
         pandn %xmm0, %xmm3
         pand %xmm1, %xmm2
         por %xmm2, %xmm3
         movdqa %xmm3, %xmm4
         psrld $$16, %xmm4
         pand %xmm11, %xmm4
         paddd %xmm10, %xmm4
         paddd %xmm3, %xmm4
         psrld $$16, %xmm4
         movaps %xmm0, %xmm5
         cmpunordps %xmm0, %xmm5
         movdqa %xmm0, %xmm6
         psrld $$16, %xmm6
         por %xmm12, %xmm6
         movdqa %xmm5, %xmm7
         pandn %xmm4, %xmm7
         pand %xmm5, %xmm6
         por %xmm6, %xmm7
         pshuflw $$0xD8, %xmm7, %xmm7
         pshufhw $$0xD8, %xmm7, %xmm7
         pshufd $$0xD8, %xmm7, %xmm7
         movq %xmm7, ($0)
         addq $$8, $1
         addq $$8, $2
         addq $$8, $0
         decq $3
         jnz 1b
         2:"
            : "=r"(d), "=r"(pa), "=r"(pb), "=r"(c)
            : "0"(dst), "1"(a), "2"(b), "3"(blocks), "r"(consts)
            : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7",
              "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13",
              "cc", "memory" : "volatile")
    i = (blocks.to_i32) * 4
    while i < n
      dst[i] = SIMD::BF16.from_f32_scalar(SIMD::BF16.to_f32_scalar(a[i]) + SIMD::BF16.to_f32_scalar(b[i]))
      i += 1
    end
  end

  @[TargetFeature("+avx512f,+avx512bw,+avx512vl,+avx512bf16")]
  def self.bf16_sub_avx512bf16(dst : Pointer(UInt16), a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Nil
    blocks = (n // 16).to_u64
    d = dst
    pa = a
    pb = b
    c = blocks
    asm("testq $3, $3
         jz 2f
         1:
         vpmovzxwd ($1), %zmm0
         vpslld $$16, %zmm0, %zmm0
         vpmovzxwd ($2), %zmm1
         vpslld $$16, %zmm1, %zmm1
         vsubps %zmm1, %zmm0, %zmm0
         vcvtneps2bf16 %zmm0, %ymm0
         vmovdqu %ymm0, ($0)
         addq $$32, $1
         addq $$32, $2
         addq $$32, $0
         decq $3
         jnz 1b
         2:
         vzeroupper"
            : "=r"(d), "=r"(pa), "=r"(pb), "=r"(c)
            : "0"(dst), "1"(a), "2"(b), "3"(blocks)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    done = (blocks.to_i32) * 16
    rem = n - done
    if rem >= 8
      bf16_sub_avx2(dst + done, a + done, b + done, rem)
    elsif rem >= 4
      bf16_sub_sse2(dst + done, a + done, b + done, rem)
    else
      i = done
      while i < n
        dst[i] = SIMD::BF16.from_f32_scalar(SIMD::BF16.to_f32_scalar(a[i]) - SIMD::BF16.to_f32_scalar(b[i]))
        i += 1
      end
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
      bf16_sub_sse2(dst + done, a + done, b + done, rem)
    else
      i = done
      while i < n
        dst[i] = SIMD::BF16.from_f32_scalar(SIMD::BF16.to_f32_scalar(a[i]) - SIMD::BF16.to_f32_scalar(b[i]))
        i += 1
      end
    end
  end

  def self.bf16_sub_sse2(dst : Pointer(UInt16), a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Nil
    blocks = (n // 4).to_u64
    consts = BF16_CONSTS_AVX2.to_unsafe
    d = dst
    pa = a
    pb = b
    c = blocks
    asm("testq $3, $3
         jz 2f
         movdqu 0($8), %xmm8
         movdqu 32($8), %xmm9
         movdqu 64($8), %xmm10
         movdqu 96($8), %xmm11
         movdqu 128($8), %xmm12
         pxor %xmm13, %xmm13
         1:
         movq ($1), %xmm1
         movdqa %xmm13, %xmm0
         punpcklwd %xmm1, %xmm0
         movq ($2), %xmm2
         movdqa %xmm13, %xmm1
         punpcklwd %xmm2, %xmm1
         subps %xmm1, %xmm0
         movdqa %xmm0, %xmm1
         pand %xmm8, %xmm1
         pcmpeqd %xmm13, %xmm1
         movdqa %xmm0, %xmm2
         pand %xmm9, %xmm2
         movdqa %xmm1, %xmm3
         pandn %xmm0, %xmm3
         pand %xmm1, %xmm2
         por %xmm2, %xmm3
         movdqa %xmm3, %xmm4
         psrld $$16, %xmm4
         pand %xmm11, %xmm4
         paddd %xmm10, %xmm4
         paddd %xmm3, %xmm4
         psrld $$16, %xmm4
         movaps %xmm0, %xmm5
         cmpunordps %xmm0, %xmm5
         movdqa %xmm0, %xmm6
         psrld $$16, %xmm6
         por %xmm12, %xmm6
         movdqa %xmm5, %xmm7
         pandn %xmm4, %xmm7
         pand %xmm5, %xmm6
         por %xmm6, %xmm7
         pshuflw $$0xD8, %xmm7, %xmm7
         pshufhw $$0xD8, %xmm7, %xmm7
         pshufd $$0xD8, %xmm7, %xmm7
         movq %xmm7, ($0)
         addq $$8, $1
         addq $$8, $2
         addq $$8, $0
         decq $3
         jnz 1b
         2:"
            : "=r"(d), "=r"(pa), "=r"(pb), "=r"(c)
            : "0"(dst), "1"(a), "2"(b), "3"(blocks), "r"(consts)
            : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7",
              "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13",
              "cc", "memory" : "volatile")
    i = (blocks.to_i32) * 4
    while i < n
      dst[i] = SIMD::BF16.from_f32_scalar(SIMD::BF16.to_f32_scalar(a[i]) - SIMD::BF16.to_f32_scalar(b[i]))
      i += 1
    end
  end

  @[TargetFeature("+avx512f,+avx512bw,+avx512vl,+avx512bf16")]
  def self.bf16_mul_avx512bf16(dst : Pointer(UInt16), a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Nil
    blocks = (n // 16).to_u64
    d = dst
    pa = a
    pb = b
    c = blocks
    asm("testq $3, $3
         jz 2f
         1:
         vpmovzxwd ($1), %zmm0
         vpslld $$16, %zmm0, %zmm0
         vpmovzxwd ($2), %zmm1
         vpslld $$16, %zmm1, %zmm1
         vmulps %zmm1, %zmm0, %zmm0
         vcvtneps2bf16 %zmm0, %ymm0
         vmovdqu %ymm0, ($0)
         addq $$32, $1
         addq $$32, $2
         addq $$32, $0
         decq $3
         jnz 1b
         2:
         vzeroupper"
            : "=r"(d), "=r"(pa), "=r"(pb), "=r"(c)
            : "0"(dst), "1"(a), "2"(b), "3"(blocks)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    done = (blocks.to_i32) * 16
    rem = n - done
    if rem >= 8
      bf16_mul_avx2(dst + done, a + done, b + done, rem)
    elsif rem >= 4
      bf16_mul_sse2(dst + done, a + done, b + done, rem)
    else
      i = done
      while i < n
        dst[i] = SIMD::BF16.from_f32_scalar(SIMD::BF16.to_f32_scalar(a[i]) * SIMD::BF16.to_f32_scalar(b[i]))
        i += 1
      end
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
      bf16_mul_sse2(dst + done, a + done, b + done, rem)
    else
      i = done
      while i < n
        dst[i] = SIMD::BF16.from_f32_scalar(SIMD::BF16.to_f32_scalar(a[i]) * SIMD::BF16.to_f32_scalar(b[i]))
        i += 1
      end
    end
  end

  def self.bf16_mul_sse2(dst : Pointer(UInt16), a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Nil
    blocks = (n // 4).to_u64
    consts = BF16_CONSTS_AVX2.to_unsafe
    d = dst
    pa = a
    pb = b
    c = blocks
    asm("testq $3, $3
         jz 2f
         movdqu 0($8), %xmm8
         movdqu 32($8), %xmm9
         movdqu 64($8), %xmm10
         movdqu 96($8), %xmm11
         movdqu 128($8), %xmm12
         pxor %xmm13, %xmm13
         1:
         movq ($1), %xmm1
         movdqa %xmm13, %xmm0
         punpcklwd %xmm1, %xmm0
         movq ($2), %xmm2
         movdqa %xmm13, %xmm1
         punpcklwd %xmm2, %xmm1
         mulps %xmm1, %xmm0
         movdqa %xmm0, %xmm1
         pand %xmm8, %xmm1
         pcmpeqd %xmm13, %xmm1
         movdqa %xmm0, %xmm2
         pand %xmm9, %xmm2
         movdqa %xmm1, %xmm3
         pandn %xmm0, %xmm3
         pand %xmm1, %xmm2
         por %xmm2, %xmm3
         movdqa %xmm3, %xmm4
         psrld $$16, %xmm4
         pand %xmm11, %xmm4
         paddd %xmm10, %xmm4
         paddd %xmm3, %xmm4
         psrld $$16, %xmm4
         movaps %xmm0, %xmm5
         cmpunordps %xmm0, %xmm5
         movdqa %xmm0, %xmm6
         psrld $$16, %xmm6
         por %xmm12, %xmm6
         movdqa %xmm5, %xmm7
         pandn %xmm4, %xmm7
         pand %xmm5, %xmm6
         por %xmm6, %xmm7
         pshuflw $$0xD8, %xmm7, %xmm7
         pshufhw $$0xD8, %xmm7, %xmm7
         pshufd $$0xD8, %xmm7, %xmm7
         movq %xmm7, ($0)
         addq $$8, $1
         addq $$8, $2
         addq $$8, $0
         decq $3
         jnz 1b
         2:"
            : "=r"(d), "=r"(pa), "=r"(pb), "=r"(c)
            : "0"(dst), "1"(a), "2"(b), "3"(blocks), "r"(consts)
            : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7",
              "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13",
              "cc", "memory" : "volatile")
    i = (blocks.to_i32) * 4
    while i < n
      dst[i] = SIMD::BF16.from_f32_scalar(SIMD::BF16.to_f32_scalar(a[i]) * SIMD::BF16.to_f32_scalar(b[i]))
      i += 1
    end
  end

  @[TargetFeature("+avx512f,+avx512bw,+avx512vl,+avx512bf16")]
  def self.bf16_div_avx512bf16(dst : Pointer(UInt16), a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Nil
    blocks = (n // 16).to_u64
    d = dst
    pa = a
    pb = b
    c = blocks
    asm("testq $3, $3
         jz 2f
         1:
         vpmovzxwd ($1), %zmm0
         vpslld $$16, %zmm0, %zmm0
         vpmovzxwd ($2), %zmm1
         vpslld $$16, %zmm1, %zmm1
         vdivps %zmm1, %zmm0, %zmm0
         vcvtneps2bf16 %zmm0, %ymm0
         vmovdqu %ymm0, ($0)
         addq $$32, $1
         addq $$32, $2
         addq $$32, $0
         decq $3
         jnz 1b
         2:
         vzeroupper"
            : "=r"(d), "=r"(pa), "=r"(pb), "=r"(c)
            : "0"(dst), "1"(a), "2"(b), "3"(blocks)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    done = (blocks.to_i32) * 16
    rem = n - done
    if rem >= 8
      bf16_div_avx2(dst + done, a + done, b + done, rem)
    elsif rem >= 4
      bf16_div_sse2(dst + done, a + done, b + done, rem)
    else
      i = done
      while i < n
        dst[i] = SIMD::BF16.from_f32_scalar(SIMD::BF16.to_f32_scalar(a[i]) / SIMD::BF16.to_f32_scalar(b[i]))
        i += 1
      end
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
      bf16_div_sse2(dst + done, a + done, b + done, rem)
    else
      i = done
      while i < n
        dst[i] = SIMD::BF16.from_f32_scalar(SIMD::BF16.to_f32_scalar(a[i]) / SIMD::BF16.to_f32_scalar(b[i]))
        i += 1
      end
    end
  end

  def self.bf16_div_sse2(dst : Pointer(UInt16), a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Nil
    blocks = (n // 4).to_u64
    consts = BF16_CONSTS_AVX2.to_unsafe
    d = dst
    pa = a
    pb = b
    c = blocks
    asm("testq $3, $3
         jz 2f
         movdqu 0($8), %xmm8
         movdqu 32($8), %xmm9
         movdqu 64($8), %xmm10
         movdqu 96($8), %xmm11
         movdqu 128($8), %xmm12
         pxor %xmm13, %xmm13
         1:
         movq ($1), %xmm1
         movdqa %xmm13, %xmm0
         punpcklwd %xmm1, %xmm0
         movq ($2), %xmm2
         movdqa %xmm13, %xmm1
         punpcklwd %xmm2, %xmm1
         divps %xmm1, %xmm0
         movdqa %xmm0, %xmm1
         pand %xmm8, %xmm1
         pcmpeqd %xmm13, %xmm1
         movdqa %xmm0, %xmm2
         pand %xmm9, %xmm2
         movdqa %xmm1, %xmm3
         pandn %xmm0, %xmm3
         pand %xmm1, %xmm2
         por %xmm2, %xmm3
         movdqa %xmm3, %xmm4
         psrld $$16, %xmm4
         pand %xmm11, %xmm4
         paddd %xmm10, %xmm4
         paddd %xmm3, %xmm4
         psrld $$16, %xmm4
         movaps %xmm0, %xmm5
         cmpunordps %xmm0, %xmm5
         movdqa %xmm0, %xmm6
         psrld $$16, %xmm6
         por %xmm12, %xmm6
         movdqa %xmm5, %xmm7
         pandn %xmm4, %xmm7
         pand %xmm5, %xmm6
         por %xmm6, %xmm7
         pshuflw $$0xD8, %xmm7, %xmm7
         pshufhw $$0xD8, %xmm7, %xmm7
         pshufd $$0xD8, %xmm7, %xmm7
         movq %xmm7, ($0)
         addq $$8, $1
         addq $$8, $2
         addq $$8, $0
         decq $3
         jnz 1b
         2:"
            : "=r"(d), "=r"(pa), "=r"(pb), "=r"(c)
            : "0"(dst), "1"(a), "2"(b), "3"(blocks), "r"(consts)
            : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7",
              "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13",
              "cc", "memory" : "volatile")
    i = (blocks.to_i32) * 4
    while i < n
      dst[i] = SIMD::BF16.from_f32_scalar(SIMD::BF16.to_f32_scalar(a[i]) / SIMD::BF16.to_f32_scalar(b[i]))
      i += 1
    end
  end

  @[TargetFeature("+avx512f,+avx512bw,+avx512vl,+avx512bf16")]
  def self.bf16_fma_avx512bf16(dst : Pointer(UInt16), a : Pointer(UInt16), b : Pointer(UInt16), c : Pointer(UInt16), n : Int32) : Nil
    blocks = (n // 16).to_u64
    d = dst
    pa = a
    pb = b
    pc = c
    cnt = blocks
    asm("testq $4, $4
         jz 2f
         1:
         vpmovzxwd ($1), %zmm0
         vpslld $$16, %zmm0, %zmm0
         vpmovzxwd ($2), %zmm1
         vpslld $$16, %zmm1, %zmm1
         vpmovzxwd ($3), %zmm2
         vpslld $$16, %zmm2, %zmm2
         vfmadd213ps %zmm2, %zmm0, %zmm1
         vcvtneps2bf16 %zmm1, %ymm0
         vmovdqu %ymm0, ($0)
         addq $$32, $1
         addq $$32, $2
         addq $$32, $3
         addq $$32, $0
         decq $4
         jnz 1b
         2:
         vzeroupper"
            : "=r"(d), "=r"(pa), "=r"(pb), "=r"(pc), "=r"(cnt)
            : "0"(dst), "1"(a), "2"(b), "3"(c), "4"(blocks)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    done = (blocks.to_i32) * 16
    rem = n - done
    if rem >= 8 && CPU.fma?
      bf16_fma_avx2_fma(dst + done, a + done, b + done, c + done, rem)
    elsif rem >= 8
      bf16_fma_avx2(dst + done, a + done, b + done, c + done, rem)
    elsif rem >= 4
      bf16_fma_sse2(dst + done, a + done, b + done, c + done, rem)
    else
      i = done
      while i < n
        dst[i] = bf16_fma_scalar(a[i], b[i], c[i])
        i += 1
      end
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
      bf16_fma_sse2(dst + done, a + done, b + done, c + done, rem)
    else
      i = done
      while i < n
        dst[i] = bf16_fma_scalar(a[i], b[i], c[i])
        i += 1
      end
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
      bf16_fma_sse2(dst + done, a + done, b + done, c + done, rem)
    else
      i = done
      while i < n
        dst[i] = bf16_fma_scalar(a[i], b[i], c[i])
        i += 1
      end
    end
  end

  def self.bf16_fma_sse2(dst : Pointer(UInt16), a : Pointer(UInt16), b : Pointer(UInt16), c : Pointer(UInt16), n : Int32) : Nil
    blocks = (n // 4).to_u64
    consts = BF16_CONSTS_AVX2.to_unsafe
    d = dst
    pa = a
    pb = b
    pc = c
    cnt = blocks
    asm("testq $4, $4
         jz 2f
         movdqu 0($10), %xmm8
         movdqu 32($10), %xmm9
         movdqu 64($10), %xmm10
         movdqu 96($10), %xmm11
         movdqu 128($10), %xmm12
         pxor %xmm13, %xmm13
         1:
         movq ($1), %xmm1
         movdqa %xmm13, %xmm0
         punpcklwd %xmm1, %xmm0
         movq ($2), %xmm2
         movdqa %xmm13, %xmm1
         punpcklwd %xmm2, %xmm1
         movq ($3), %xmm3
         movdqa %xmm13, %xmm2
         punpcklwd %xmm3, %xmm2
         cvtps2pd %xmm0, %xmm3
         cvtps2pd %xmm1, %xmm4
         cvtps2pd %xmm2, %xmm5
         mulpd %xmm4, %xmm3
         addpd %xmm5, %xmm3
         cvtpd2ps %xmm3, %xmm3
         movhlps %xmm0, %xmm0
         movhlps %xmm1, %xmm1
         movhlps %xmm2, %xmm2
         cvtps2pd %xmm0, %xmm4
         cvtps2pd %xmm1, %xmm5
         cvtps2pd %xmm2, %xmm6
         mulpd %xmm5, %xmm4
         addpd %xmm6, %xmm4
         cvtpd2ps %xmm4, %xmm4
         movlhps %xmm4, %xmm3
         movaps %xmm3, %xmm0
         movdqa %xmm0, %xmm1
         pand %xmm8, %xmm1
         pcmpeqd %xmm13, %xmm1
         movdqa %xmm0, %xmm2
         pand %xmm9, %xmm2
         movdqa %xmm1, %xmm3
         pandn %xmm0, %xmm3
         pand %xmm1, %xmm2
         por %xmm2, %xmm3
         movdqa %xmm3, %xmm4
         psrld $$16, %xmm4
         pand %xmm11, %xmm4
         paddd %xmm10, %xmm4
         paddd %xmm3, %xmm4
         psrld $$16, %xmm4
         movaps %xmm0, %xmm5
         cmpunordps %xmm0, %xmm5
         movdqa %xmm0, %xmm6
         psrld $$16, %xmm6
         por %xmm12, %xmm6
         movdqa %xmm5, %xmm7
         pandn %xmm4, %xmm7
         pand %xmm5, %xmm6
         por %xmm6, %xmm7
         pshuflw $$0xD8, %xmm7, %xmm7
         pshufhw $$0xD8, %xmm7, %xmm7
         pshufd $$0xD8, %xmm7, %xmm7
         movq %xmm7, ($0)
         addq $$8, $1
         addq $$8, $2
         addq $$8, $3
         addq $$8, $0
         decq $4
         jnz 1b
         2:"
            : "=r"(d), "=r"(pa), "=r"(pb), "=r"(pc), "=r"(cnt)
            : "0"(dst), "1"(a), "2"(b), "3"(c), "4"(blocks), "r"(consts)
            : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7",
              "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13",
              "cc", "memory" : "volatile")
    i = (blocks.to_i32) * 4
    while i < n
      dst[i] = bf16_fma_scalar(a[i], b[i], c[i])
      i += 1
    end
  end
end
