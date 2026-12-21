# x86-64 half_float kernels for the avx512 tier, moved unchanged from
# backends/x86/half_float.cr by tools/x86_backend_layout.cr (see
# docs/ARCHITECTURE.md, "Backend Directory Layout").
module SIMD::HalfFloatDetail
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
      SIMD::X86.finish_win64_avx
      fp16_to_f32_avx2_f16c(dst + done, src + done, rem)
    else
      i = done
      while i < n
        dst[i] = SIMD::FP16.to_f32_scalar(src[i])
        i += 1
      end
      SIMD::X86.finish_win64_avx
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
      SIMD::X86.finish_win64_avx
      fp16_from_f32_avx2_f16c(dst + done, src + done, rem)
    else
      i = done
      while i < n
        dst[i] = SIMD::FP16.from_f32_scalar(src[i])
        i += 1
      end
      SIMD::X86.finish_win64_avx
    end
  end

  @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl,+fma")]
  def self.fp16_dot_f32_avx512(a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Float32
    blocks = (n // 16).to_u64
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
            : "1"(a), "2"(b), "3"(blocks), "r"(wide)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
    acc = bits.unsafe_as(Float32)
    i = (blocks.to_i32) * 16
    while i < n
      acc += fp16_to_f32_vcvtph2ps(a[i]) * fp16_to_f32_vcvtph2ps(b[i])
      i += 1
    end
    acc
  end

  @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl,+fma")]
  def self.fp16_l2_squared_f32_avx512(a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Float32
    blocks = (n // 16).to_u64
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
            : "1"(a), "2"(b), "3"(blocks), "r"(wide)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
    acc = bits.unsafe_as(Float32)
    i = (blocks.to_i32) * 16
    while i < n
      diff = fp16_to_f32_vcvtph2ps(a[i]) - fp16_to_f32_vcvtph2ps(b[i])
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
    SIMD::X86.finish_win64_avx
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
      SIMD::X86.finish_win64_avx
      bf16_from_f32_avx2(dst + done, src + done, rem)
    else
      i = done
      while i < n
        dst[i] = SIMD::BF16.from_f32_scalar(src[i])
        i += 1
      end
      SIMD::X86.finish_win64_avx
    end
  end

  @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl,+avx512bf16")]
  def self.bf16_dot_f32_avx512bf16(a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Float32
    blocks = (n // 32).to_u64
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
            : "1"(a), "2"(b), "3"(blocks), "r"(wide)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
    acc = bits.unsafe_as(Float32)
    i = (blocks.to_i32) * 32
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
            : "1"(a), "2"(b), "3"(blocks), "r"(wide)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
    acc = bits.unsafe_as(Float32)
    i = (blocks.to_i32) * 16
    while i < n
      diff = SIMD::BF16.to_f32_scalar(a[i]) - SIMD::BF16.to_f32_scalar(b[i])
      acc += diff * diff
      i += 1
    end
    acc
  end

  # -------------------------------------------------------------------------
  # x86-64 FP16 arithmetic kernels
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
      SIMD::X86.finish_win64_avx
      fp16_add_avx2_f16c(dst + done, a + done, b + done, rem)
    elsif rem >= 4 && CPU.f16c?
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
      SIMD::X86.finish_win64_avx
      fp16_sub_avx2_f16c(dst + done, a + done, b + done, rem)
    elsif rem >= 4 && CPU.f16c?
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
      SIMD::X86.finish_win64_avx
      fp16_mul_avx2_f16c(dst + done, a + done, b + done, rem)
    elsif rem >= 4 && CPU.f16c?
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

  @[TargetFeature("+avx512f,+avx512bw,+avx512vl,+avx512fp16")]
  def self.fp16_div_avx512fp16(dst : Pointer(UInt16), a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Nil
    blocks = (n // 32).to_u64
    d = dst
    pa = a
    pb = b
    c = blocks
    # On Intel Sapphire/Emerald/Granite Rapids, 512-bit vdivph is throughput-limited
    # (~1.1 elem/cycle). For finite non-special lanes, F32 vrcp14ps (< 2^-14 error)
    # plus one FMA residual correction (q0 = a*r0; e = a - b*q0; q1 = q0 + e*r0, error < 2^-28)
    # is IEEE-754 bit-exact with binary16 division (verified across all 1.007B finite
    # positive pairs) and runs >2.4x faster. Blocks with -0.0/Inf/NaN in a (0x9D)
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
      SIMD::X86.finish_win64_avx
      fp16_div_avx2_f16c(dst + done, a + done, b + done, rem)
    elsif rem >= 4 && CPU.f16c?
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
    SIMD::X86.finish_win64_avx
  end

  # -------------------------------------------------------------------------
  # x86-64 BF16 arithmetic kernels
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
      SIMD::X86.finish_win64_avx
      bf16_add_avx2(dst + done, a + done, b + done, rem)
    elsif rem >= 4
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
      SIMD::X86.finish_win64_avx
      bf16_sub_avx2(dst + done, a + done, b + done, rem)
    elsif rem >= 4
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
      SIMD::X86.finish_win64_avx
      bf16_mul_avx2(dst + done, a + done, b + done, rem)
    elsif rem >= 4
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
      SIMD::X86.finish_win64_avx
      bf16_div_avx2(dst + done, a + done, b + done, rem)
    elsif rem >= 4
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
      SIMD::X86.finish_win64_avx
      bf16_fma_avx2_fma(dst + done, a + done, b + done, c + done, rem)
    elsif rem >= 8
      SIMD::X86.finish_win64_avx
      bf16_fma_avx2(dst + done, a + done, b + done, c + done, rem)
    elsif rem >= 4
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
