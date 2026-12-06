# Track 4 Wave 2: AArch64 NEON / ARMv8.6-BF16 FP16 & BF16 SIMD kernels.
#
# Strictly uses AAPCS64 caller-saved v0-v7 / v16-v31 registers.

# :nodoc:
module SIMD::HalfFloatDetail
  # Module-level constant table for AArch64 baseline NEON BF16 (R14: zero heap allocation).
  # Layout (5 x 16 bytes):
  #   offset 0:  0x7F80_0000_u32 (F32 exponent mask)
  #   offset 16: 0x8000_0000_u32 (F32 sign mask)
  #   offset 32: 0x0000_7FFF_u32 (BF16 RNE rounding bias base)
  #   offset 48: 0x0000_0001_u32 (BF16 LSB mask)
  #   offset 64: 0x0040_0000_u32 (BF16 quiet NaN bit before shrn #16)
  private BF16_CONSTS_NEON = StaticArray[
    0x7F80_0000_u32, 0x7F80_0000_u32, 0x7F80_0000_u32, 0x7F80_0000_u32,
    0x8000_0000_u32, 0x8000_0000_u32, 0x8000_0000_u32, 0x8000_0000_u32,
    0x0000_7FFF_u32, 0x0000_7FFF_u32, 0x0000_7FFF_u32, 0x0000_7FFF_u32,
    0x0000_0001_u32, 0x0000_0001_u32, 0x0000_0001_u32, 0x0000_0001_u32,
    0x0040_0000_u32, 0x0040_0000_u32, 0x0040_0000_u32, 0x0040_0000_u32,
  ]

  # Module-level constant table for Boldo-Melquiond Round-to-Odd (F64 -> F32 -> FP16).
  # Layout (2 x 16 bytes):
  #   offset 0:  0x0000_0000_1FFF_FFFF_u64 (low 29 dropped F64 mantissa bits)
  #   offset 16: 0x0000_0000_2000_0000_u64 (bit 29 = LSB of F32 significand)
  private FP16_RTO_CONSTS_NEON = StaticArray[
    0x0000_0000_1FFF_FFFF_u64, 0x0000_0000_1FFF_FFFF_u64,
    0x0000_0000_2000_0000_u64, 0x0000_0000_2000_0000_u64,
  ]

  # -------------------------------------------------------------------------
  # AArch64 NEON FP16 kernels (baseline NEON — no @[TargetFeature], v0-v7/v16-v31 only)
  # -------------------------------------------------------------------------

  def self.fp16_to_f32_neon(dst : Pointer(Float32), src : Pointer(UInt16), n : Int32) : Nil
    blocks = (n // 8).to_u64
    d = dst
    s = src
    c = blocks
    asm("cbz $2, 2f
         1:
         ldr q0, [$1]
         fcvtl v1.4s, v0.4h
         fcvtl2 v2.4s, v0.8h
         stp q1, q2, [$0]
         add $1, $1, #16
         add $0, $0, #32
         subs $2, $2, #1
         b.ne 1b
         2:"
            : "=r"(d), "=r"(s), "=r"(c)
            : "0"(dst), "1"(src), "2"(blocks)
            : "v0", "v1", "v2", "cc", "memory" : "volatile")
    i = (blocks.to_i32) * 8
    while i < n
      dst[i] = SIMD::FP16.to_f32_scalar(src[i])
      i += 1
    end
  end

  def self.fp16_from_f32_neon(dst : Pointer(UInt16), src : Pointer(Float32), n : Int32) : Nil
    blocks = (n // 8).to_u64
    d = dst
    s = src
    c = blocks
    asm("cbz $2, 2f
         1:
         ldp q0, q1, [$1]
         fcvtn v2.4h, v0.4s
         fcvtn2 v2.8h, v1.4s
         str q2, [$0]
         add $1, $1, #32
         add $0, $0, #16
         subs $2, $2, #1
         b.ne 1b
         2:"
            : "=r"(d), "=r"(s), "=r"(c)
            : "0"(dst), "1"(src), "2"(blocks)
            : "v0", "v1", "v2", "cc", "memory" : "volatile")
    i = (blocks.to_i32) * 8
    while i < n
      dst[i] = SIMD::FP16.from_f32_scalar(src[i])
      i += 1
    end
  end

  def self.fp16_dot_f32_neon(a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Float32
    blocks = (n // 8).to_u64
    bits = 0_u32
    pa = a
    pb = b
    c = blocks
    asm("movi v4.4s, #0
         movi v5.4s, #0
         cbz $3, 2f
         1:
         ldr q0, [$1]
         ldr q1, [$2]
         fcvtl v2.4s, v0.4h
         fcvtl v3.4s, v1.4h
         fmla v4.4s, v2.4s, v3.4s
         fcvtl2 v2.4s, v0.8h
         fcvtl2 v3.4s, v1.8h
         fmla v5.4s, v2.4s, v3.4s
         add $1, $1, #16
         add $2, $2, #16
         subs $3, $3, #1
         b.ne 1b
         2:
         fadd v4.4s, v4.4s, v5.4s
         faddp v4.4s, v4.4s, v4.4s
         faddp s4, v4.2s
         fmov ${0:w}, s4"
            : "=&r"(bits), "=r"(pa), "=r"(pb), "=r"(c)
            : "1"(a), "2"(b), "3"(blocks)
            : "v0", "v1", "v2", "v3", "v4", "v5", "cc", "memory" : "volatile")
    acc = bits.unsafe_as(Float32)
    i = (blocks.to_i32) * 8
    while i < n
      acc += SIMD::FP16.to_f32_scalar(a[i]) * SIMD::FP16.to_f32_scalar(b[i])
      i += 1
    end
    acc
  end

  def self.fp16_l2_squared_f32_neon(a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Float32
    blocks = (n // 8).to_u64
    bits = 0_u32
    pa = a
    pb = b
    c = blocks
    asm("movi v4.4s, #0
         movi v5.4s, #0
         cbz $3, 2f
         1:
         ldr q0, [$1]
         ldr q1, [$2]
         fcvtl v2.4s, v0.4h
         fcvtl v3.4s, v1.4h
         fsub v2.4s, v2.4s, v3.4s
         fmla v4.4s, v2.4s, v2.4s
         fcvtl2 v2.4s, v0.8h
         fcvtl2 v3.4s, v1.8h
         fsub v2.4s, v2.4s, v3.4s
         fmla v5.4s, v2.4s, v2.4s
         add $1, $1, #16
         add $2, $2, #16
         subs $3, $3, #1
         b.ne 1b
         2:
         fadd v4.4s, v4.4s, v5.4s
         faddp v4.4s, v4.4s, v4.4s
         faddp s4, v4.2s
         fmov ${0:w}, s4"
            : "=&r"(bits), "=r"(pa), "=r"(pb), "=r"(c)
            : "1"(a), "2"(b), "3"(blocks)
            : "v0", "v1", "v2", "v3", "v4", "v5", "cc", "memory" : "volatile")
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
  # AArch64 NEON / FEAT_BF16 kernels
  # -------------------------------------------------------------------------

  def self.bf16_to_f32_neon(dst : Pointer(Float32), src : Pointer(UInt16), n : Int32) : Nil
    blocks = (n // 8).to_u64
    d = dst
    s = src
    c = blocks
    asm("cbz $2, 2f
         1:
         ldr q0, [$1]
         shll v1.4s, v0.4h, #16
         shll2 v2.4s, v0.8h, #16
         stp q1, q2, [$0]
         add $1, $1, #16
         add $0, $0, #32
         subs $2, $2, #1
         b.ne 1b
         2:"
            : "=r"(d), "=r"(s), "=r"(c)
            : "0"(dst), "1"(src), "2"(blocks)
            : "v0", "v1", "v2", "cc", "memory" : "volatile")
    i = (blocks.to_i32) * 8
    while i < n
      dst[i] = SIMD::BF16.to_f32_scalar(src[i])
      i += 1
    end
  end

  # R5: `bfcvtn` flushes subnormal inputs only when FPCR.FZ is set, and the
  # default is FZ = 0. Each lane with |x| < FLT_MIN (zero or subnormal) is
  # flushed to its signed zero before conversion, so the result matches the
  # scalar oracle and `vcvtneps2bf16` whatever FPCR.FZ holds. FPCR is never
  # written: it is process-global.
  @[TargetFeature("+bf16")]
  def self.bf16_from_f32_bf16(dst : Pointer(UInt16), src : Pointer(Float32), n : Int32) : Nil
    blocks = (n // 8).to_u64
    d = dst
    s = src
    c = blocks
    asm("cbz $2, 2f
         movi v5.4s, #0x80, lsl #16
         1:
         ldp q0, q1, [$1]
         facgt v3.4s, v5.4s, v0.4s
         facgt v4.4s, v5.4s, v1.4s
         ushr v3.4s, v3.4s, #1
         ushr v4.4s, v4.4s, #1
         bic v0.16b, v0.16b, v3.16b
         bic v1.16b, v1.16b, v4.16b
         bfcvtn v2.4h, v0.4s
         bfcvtn2 v2.8h, v1.4s
         str q2, [$0]
         add $1, $1, #32
         add $0, $0, #16
         subs $2, $2, #1
         b.ne 1b
         2:"
            : "=r"(d), "=r"(s), "=r"(c)
            : "0"(dst), "1"(src), "2"(blocks)
            : "v0", "v1", "v2", "v3", "v4", "v5", "cc", "memory" : "volatile")
    i = (blocks.to_i32) * 8
    while i < n
      dst[i] = SIMD::BF16.from_f32_scalar(src[i])
      i += 1
    end
  end

  def self.bf16_from_f32_neon(dst : Pointer(UInt16), src : Pointer(Float32), n : Int32) : Nil
    blocks = (n // 8).to_u64
    consts = BF16_CONSTS_NEON.to_unsafe
    d = dst
    s = src
    c = blocks
    asm("cbz $2, 2f
         ldr q16, [$6, #0]
         ldr q17, [$6, #16]
         ldr q18, [$6, #32]
         ldr q19, [$6, #48]
         ldr q20, [$6, #64]
         1:
         ldp q0, q1, [$1]
         and v2.16b, v0.16b, v16.16b
         cmeq v2.4s, v2.4s, #0
         and v3.16b, v0.16b, v17.16b
         bsl v2.16b, v3.16b, v0.16b
         ushr v3.4s, v2.4s, #16
         and v3.16b, v3.16b, v19.16b
         add v3.4s, v3.4s, v18.4s
         add v3.4s, v2.4s, v3.4s
         fcmeq v4.4s, v0.4s, v0.4s
         orr v5.16b, v0.16b, v20.16b
         bsl v4.16b, v3.16b, v5.16b
         shrn v6.4h, v4.4s, #16
         and v2.16b, v1.16b, v16.16b
         cmeq v2.4s, v2.4s, #0
         and v3.16b, v1.16b, v17.16b
         bsl v2.16b, v3.16b, v1.16b
         ushr v3.4s, v2.4s, #16
         and v3.16b, v3.16b, v19.16b
         add v3.4s, v3.4s, v18.4s
         add v3.4s, v2.4s, v3.4s
         fcmeq v4.4s, v1.4s, v1.4s
         orr v5.16b, v1.16b, v20.16b
         bsl v4.16b, v3.16b, v5.16b
         shrn2 v6.8h, v4.4s, #16
         str q6, [$0]
         add $1, $1, #32
         add $0, $0, #16
         subs $2, $2, #1
         b.ne 1b
         2:"
            : "=r"(d), "=r"(s), "=r"(c)
            : "0"(dst), "1"(src), "2"(blocks), "r"(consts)
            : "v0", "v1", "v2", "v3", "v4", "v5", "v6",
              "v16", "v17", "v18", "v19", "v20",
              "cc", "memory" : "volatile")
    i = (blocks.to_i32) * 8
    while i < n
      dst[i] = SIMD::BF16.from_f32_scalar(src[i])
      i += 1
    end
  end

  @[TargetFeature("+bf16")]
  def self.bf16_dot_f32_bf16(a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Float32
    blocks = (n // 8).to_u64
    bits = 0_u32
    pa = a
    pb = b
    c = blocks
    asm("movi v2.4s, #0
         cbz $3, 2f
         1:
         ldr q0, [$1]
         ldr q1, [$2]
         bfdot v2.4s, v0.8h, v1.8h
         add $1, $1, #16
         add $2, $2, #16
         subs $3, $3, #1
         b.ne 1b
         2:
         faddp v2.4s, v2.4s, v2.4s
         faddp s2, v2.2s
         fmov ${0:w}, s2"
            : "=&r"(bits), "=r"(pa), "=r"(pb), "=r"(c)
            : "1"(a), "2"(b), "3"(blocks)
            : "v0", "v1", "v2", "cc", "memory" : "volatile")
    acc = bits.unsafe_as(Float32)
    i = (blocks.to_i32) * 8
    while i < n
      acc += SIMD::BF16.to_f32_daz_scalar(a[i]) * SIMD::BF16.to_f32_daz_scalar(b[i])
      i += 1
    end
    acc
  end

  def self.bf16_dot_f32_neon(a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Float32
    blocks = (n // 8).to_u64
    consts = BF16_CONSTS_NEON.to_unsafe
    bits = 0_u32
    pa = a
    pb = b
    c = blocks
    asm("movi v4.4s, #0
         movi v5.4s, #0
         cbz $3, 2f
         ldr q16, [$7, #0]
         1:
         ldr q0, [$1]
         ldr q1, [$2]
         shll v2.4s, v0.4h, #16
         and v6.16b, v2.16b, v16.16b
         cmeq v6.4s, v6.4s, #0
         bic v2.16b, v2.16b, v6.16b
         shll v3.4s, v1.4h, #16
         and v7.16b, v3.16b, v16.16b
         cmeq v7.4s, v7.4s, #0
         bic v3.16b, v3.16b, v7.16b
         fmla v4.4s, v2.4s, v3.4s
         shll2 v2.4s, v0.8h, #16
         and v6.16b, v2.16b, v16.16b
         cmeq v6.4s, v6.4s, #0
         bic v2.16b, v2.16b, v6.16b
         shll2 v3.4s, v1.8h, #16
         and v7.16b, v3.16b, v16.16b
         cmeq v7.4s, v7.4s, #0
         bic v3.16b, v3.16b, v7.16b
         fmla v5.4s, v2.4s, v3.4s
         add $1, $1, #16
         add $2, $2, #16
         subs $3, $3, #1
         b.ne 1b
         2:
         fadd v4.4s, v4.4s, v5.4s
         faddp v4.4s, v4.4s, v4.4s
         faddp s4, v4.2s
         fmov ${0:w}, s4"
            : "=&r"(bits), "=r"(pa), "=r"(pb), "=r"(c)
            : "1"(a), "2"(b), "3"(blocks), "r"(consts)
            : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v16", "cc", "memory" : "volatile")
    acc = bits.unsafe_as(Float32)
    i = (blocks.to_i32) * 8
    while i < n
      acc += SIMD::BF16.to_f32_daz_scalar(a[i]) * SIMD::BF16.to_f32_daz_scalar(b[i])
      i += 1
    end
    acc
  end

  def self.bf16_l2_squared_f32_neon(a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Float32
    blocks = (n // 8).to_u64
    bits = 0_u32
    pa = a
    pb = b
    c = blocks
    asm("movi v4.4s, #0
         movi v5.4s, #0
         cbz $3, 2f
         1:
         ldr q0, [$1]
         ldr q1, [$2]
         shll v2.4s, v0.4h, #16
         shll v3.4s, v1.4h, #16
         fsub v2.4s, v2.4s, v3.4s
         fmla v4.4s, v2.4s, v2.4s
         shll2 v2.4s, v0.8h, #16
         shll2 v3.4s, v1.8h, #16
         fsub v2.4s, v2.4s, v3.4s
         fmla v5.4s, v2.4s, v2.4s
         add $1, $1, #16
         add $2, $2, #16
         subs $3, $3, #1
         b.ne 1b
         2:
         fadd v4.4s, v4.4s, v5.4s
         faddp v4.4s, v4.4s, v4.4s
         faddp s4, v4.2s
         fmov ${0:w}, s4"
            : "=&r"(bits), "=r"(pa), "=r"(pb), "=r"(c)
            : "1"(a), "2"(b), "3"(blocks)
            : "v0", "v1", "v2", "v3", "v4", "v5", "cc", "memory" : "volatile")
    acc = bits.unsafe_as(Float32)
    i = (blocks.to_i32) * 8
    while i < n
      diff = SIMD::BF16.to_f32_scalar(a[i]) - SIMD::BF16.to_f32_scalar(b[i])
      acc += diff * diff
      i += 1
    end
    acc
  end

  # -------------------------------------------------------------------------
  # AArch64 baseline NEON FP16 arithmetic kernels (Track 4 Expansion · Lane 2)
  # Strictly uses AAPCS64 caller-saved v0-v7 / v16-v31 registers (zero v8-v15).
  # -------------------------------------------------------------------------

  def self.fp16_add_neon(dst : Pointer(UInt16), a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Nil
    blocks = (n // 8).to_u64
    d = dst
    pa = a
    pb = b
    c = blocks
    asm("cbz $3, 2f
         1:
         ldr q0, [$1]
         ldr q1, [$2]
         fcvtl v2.4s, v0.4h
         fcvtl v3.4s, v1.4h
         fadd v2.4s, v2.4s, v3.4s
         fcvtl2 v4.4s, v0.8h
         fcvtl2 v5.4s, v1.8h
         fadd v4.4s, v4.4s, v5.4s
         fcvtn v6.4h, v2.4s
         fcvtn2 v6.8h, v4.4s
         str q6, [$0]
         add $1, $1, #16
         add $2, $2, #16
         add $0, $0, #16
         subs $3, $3, #1
         b.ne 1b
         2:"
            : "=r"(d), "=r"(pa), "=r"(pb), "=r"(c)
            : "0"(dst), "1"(a), "2"(b), "3"(blocks)
            : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "cc", "memory" : "volatile")
    i = (blocks.to_i32) * 8
    while i < n
      dst[i] = SIMD::FP16.from_f32_scalar(SIMD::FP16.to_f32_scalar(a[i]) + SIMD::FP16.to_f32_scalar(b[i]))
      i += 1
    end
  end

  def self.fp16_sub_neon(dst : Pointer(UInt16), a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Nil
    blocks = (n // 8).to_u64
    d = dst
    pa = a
    pb = b
    c = blocks
    asm("cbz $3, 2f
         1:
         ldr q0, [$1]
         ldr q1, [$2]
         fcvtl v2.4s, v0.4h
         fcvtl v3.4s, v1.4h
         fsub v2.4s, v2.4s, v3.4s
         fcvtl2 v4.4s, v0.8h
         fcvtl2 v5.4s, v1.8h
         fsub v4.4s, v4.4s, v5.4s
         fcvtn v6.4h, v2.4s
         fcvtn2 v6.8h, v4.4s
         str q6, [$0]
         add $1, $1, #16
         add $2, $2, #16
         add $0, $0, #16
         subs $3, $3, #1
         b.ne 1b
         2:"
            : "=r"(d), "=r"(pa), "=r"(pb), "=r"(c)
            : "0"(dst), "1"(a), "2"(b), "3"(blocks)
            : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "cc", "memory" : "volatile")
    i = (blocks.to_i32) * 8
    while i < n
      dst[i] = SIMD::FP16.from_f32_scalar(SIMD::FP16.to_f32_scalar(a[i]) - SIMD::FP16.to_f32_scalar(b[i]))
      i += 1
    end
  end

  def self.fp16_mul_neon(dst : Pointer(UInt16), a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Nil
    blocks = (n // 8).to_u64
    d = dst
    pa = a
    pb = b
    c = blocks
    asm("cbz $3, 2f
         1:
         ldr q0, [$1]
         ldr q1, [$2]
         fcvtl v2.4s, v0.4h
         fcvtl v3.4s, v1.4h
         fmul v2.4s, v2.4s, v3.4s
         fcvtl2 v4.4s, v0.8h
         fcvtl2 v5.4s, v1.8h
         fmul v4.4s, v4.4s, v5.4s
         fcvtn v6.4h, v2.4s
         fcvtn2 v6.8h, v4.4s
         str q6, [$0]
         add $1, $1, #16
         add $2, $2, #16
         add $0, $0, #16
         subs $3, $3, #1
         b.ne 1b
         2:"
            : "=r"(d), "=r"(pa), "=r"(pb), "=r"(c)
            : "0"(dst), "1"(a), "2"(b), "3"(blocks)
            : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "cc", "memory" : "volatile")
    i = (blocks.to_i32) * 8
    while i < n
      dst[i] = SIMD::FP16.from_f32_scalar(SIMD::FP16.to_f32_scalar(a[i]) * SIMD::FP16.to_f32_scalar(b[i]))
      i += 1
    end
  end

  def self.fp16_div_neon(dst : Pointer(UInt16), a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Nil
    blocks = (n // 8).to_u64
    d = dst
    pa = a
    pb = b
    c = blocks
    asm("cbz $3, 2f
         1:
         ldr q0, [$1]
         ldr q1, [$2]
         fcvtl v2.4s, v0.4h
         fcvtl v3.4s, v1.4h
         fdiv v2.4s, v2.4s, v3.4s
         fcvtl2 v4.4s, v0.8h
         fcvtl2 v5.4s, v1.8h
         fdiv v4.4s, v4.4s, v5.4s
         fcvtn v6.4h, v2.4s
         fcvtn2 v6.8h, v4.4s
         str q6, [$0]
         add $1, $1, #16
         add $2, $2, #16
         add $0, $0, #16
         subs $3, $3, #1
         b.ne 1b
         2:"
            : "=r"(d), "=r"(pa), "=r"(pb), "=r"(c)
            : "0"(dst), "1"(a), "2"(b), "3"(blocks)
            : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "cc", "memory" : "volatile")
    i = (blocks.to_i32) * 8
    while i < n
      dst[i] = SIMD::FP16.from_f32_scalar(SIMD::FP16.to_f32_scalar(a[i]) / SIMD::FP16.to_f32_scalar(b[i]))
      i += 1
    end
  end

  def self.fp16_fma_neon(dst : Pointer(UInt16), a : Pointer(UInt16), b : Pointer(UInt16), c : Pointer(UInt16), n : Int32) : Nil
    blocks = (n // 8).to_u64
    consts = FP16_RTO_CONSTS_NEON.to_unsafe
    d = dst
    pa = a
    pb = b
    pc = c
    cnt = blocks
    asm("cbz $4, 2f
         ldr q16, [$10, #0]
         ldr q17, [$10, #16]
         1:
         ldr q0, [$1]
         ldr q1, [$2]
         ldr q2, [$3]
         fcvtl v3.4s, v0.4h
         fcvtl v4.4s, v1.4h
         fcvtl v5.4s, v2.4h
         fcvtl v18.2d, v3.2s
         fcvtl v19.2d, v4.2s
         fcvtl v20.2d, v5.2s
         fmla v20.2d, v18.2d, v19.2d
         and v21.16b, v20.16b, v16.16b
         cmeq v21.2d, v21.2d, #0
         bic v21.16b, v17.16b, v21.16b
         bic v20.16b, v20.16b, v16.16b
         orr v20.16b, v20.16b, v21.16b
         fcvtn v6.2s, v20.2d
         fcvtl2 v18.2d, v3.4s
         fcvtl2 v19.2d, v4.4s
         fcvtl2 v20.2d, v5.4s
         fmla v20.2d, v18.2d, v19.2d
         and v21.16b, v20.16b, v16.16b
         cmeq v21.2d, v21.2d, #0
         bic v21.16b, v17.16b, v21.16b
         bic v20.16b, v20.16b, v16.16b
         orr v20.16b, v20.16b, v21.16b
         fcvtn2 v6.4s, v20.2d
         fcvtn v7.4h, v6.4s
         fcvtl2 v3.4s, v0.8h
         fcvtl2 v4.4s, v1.8h
         fcvtl2 v5.4s, v2.8h
         fcvtl v18.2d, v3.2s
         fcvtl v19.2d, v4.2s
         fcvtl v20.2d, v5.2s
         fmla v20.2d, v18.2d, v19.2d
         and v21.16b, v20.16b, v16.16b
         cmeq v21.2d, v21.2d, #0
         bic v21.16b, v17.16b, v21.16b
         bic v20.16b, v20.16b, v16.16b
         orr v20.16b, v20.16b, v21.16b
         fcvtn v6.2s, v20.2d
         fcvtl2 v18.2d, v3.4s
         fcvtl2 v19.2d, v4.4s
         fcvtl2 v20.2d, v5.4s
         fmla v20.2d, v18.2d, v19.2d
         and v21.16b, v20.16b, v16.16b
         cmeq v21.2d, v21.2d, #0
         bic v21.16b, v17.16b, v21.16b
         bic v20.16b, v20.16b, v16.16b
         orr v20.16b, v20.16b, v21.16b
         fcvtn2 v6.4s, v20.2d
         fcvtn2 v7.8h, v6.4s
         str q7, [$0]
         add $1, $1, #16
         add $2, $2, #16
         add $3, $3, #16
         add $0, $0, #16
         subs $4, $4, #1
         b.ne 1b
         2:"
            : "=r"(d), "=r"(pa), "=r"(pb), "=r"(pc), "=r"(cnt)
            : "0"(dst), "1"(a), "2"(b), "3"(c), "4"(blocks), "r"(consts)
            : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
              "v16", "v17", "v18", "v19", "v20", "v21",
              "cc", "memory" : "volatile")
    i = (blocks.to_i32) * 8
    while i < n
      dst[i] = fp16_fma_scalar(a[i], b[i], c[i])
      i += 1
    end
  end

  # -------------------------------------------------------------------------
  # AArch64 baseline NEON BF16 arithmetic kernels (Track 4 Expansion · Lane 3)
  # Strictly uses AAPCS64 caller-saved v0-v7 / v16-v31 registers (zero v8-v15).
  # -------------------------------------------------------------------------

  def self.bf16_add_neon(dst : Pointer(UInt16), a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Nil
    blocks = (n // 8).to_u64
    consts = BF16_CONSTS_NEON.to_unsafe
    d = dst
    pa = a
    pb = b
    c = blocks
    asm("cbz $3, 2f
         ldr q16, [$8, #0]
         ldr q17, [$8, #16]
         ldr q18, [$8, #32]
         ldr q19, [$8, #48]
         ldr q20, [$8, #64]
         1:
         ldr q0, [$1]
         ldr q1, [$2]
         shll v2.4s, v0.4h, #16
         shll v3.4s, v1.4h, #16
         fadd v2.4s, v2.4s, v3.4s
         and v3.16b, v2.16b, v16.16b
         cmeq v3.4s, v3.4s, #0
         and v4.16b, v2.16b, v17.16b
         bsl v3.16b, v4.16b, v2.16b
         ushr v4.4s, v3.4s, #16
         and v4.16b, v4.16b, v19.16b
         add v4.4s, v4.4s, v18.4s
         add v4.4s, v3.4s, v4.4s
         fcmeq v5.4s, v2.4s, v2.4s
         orr v7.16b, v2.16b, v20.16b
         bsl v5.16b, v4.16b, v7.16b
         shrn v6.4h, v5.4s, #16
         shll2 v2.4s, v0.8h, #16
         shll2 v3.4s, v1.8h, #16
         fadd v2.4s, v2.4s, v3.4s
         and v3.16b, v2.16b, v16.16b
         cmeq v3.4s, v3.4s, #0
         and v4.16b, v2.16b, v17.16b
         bsl v3.16b, v4.16b, v2.16b
         ushr v4.4s, v3.4s, #16
         and v4.16b, v4.16b, v19.16b
         add v4.4s, v4.4s, v18.4s
         add v4.4s, v3.4s, v4.4s
         fcmeq v5.4s, v2.4s, v2.4s
         orr v7.16b, v2.16b, v20.16b
         bsl v5.16b, v4.16b, v7.16b
         shrn2 v6.8h, v5.4s, #16
         str q6, [$0]
         add $1, $1, #16
         add $2, $2, #16
         add $0, $0, #16
         subs $3, $3, #1
         b.ne 1b
         2:"
            : "=r"(d), "=r"(pa), "=r"(pb), "=r"(c)
            : "0"(dst), "1"(a), "2"(b), "3"(blocks), "r"(consts)
            : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
              "v16", "v17", "v18", "v19", "v20",
              "cc", "memory" : "volatile")
    i = (blocks.to_i32) * 8
    while i < n
      dst[i] = SIMD::BF16.from_f32_scalar(SIMD::BF16.to_f32_scalar(a[i]) + SIMD::BF16.to_f32_scalar(b[i]))
      i += 1
    end
  end

  def self.bf16_sub_neon(dst : Pointer(UInt16), a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Nil
    blocks = (n // 8).to_u64
    consts = BF16_CONSTS_NEON.to_unsafe
    d = dst
    pa = a
    pb = b
    c = blocks
    asm("cbz $3, 2f
         ldr q16, [$8, #0]
         ldr q17, [$8, #16]
         ldr q18, [$8, #32]
         ldr q19, [$8, #48]
         ldr q20, [$8, #64]
         1:
         ldr q0, [$1]
         ldr q1, [$2]
         shll v2.4s, v0.4h, #16
         shll v3.4s, v1.4h, #16
         fsub v2.4s, v2.4s, v3.4s
         and v3.16b, v2.16b, v16.16b
         cmeq v3.4s, v3.4s, #0
         and v4.16b, v2.16b, v17.16b
         bsl v3.16b, v4.16b, v2.16b
         ushr v4.4s, v3.4s, #16
         and v4.16b, v4.16b, v19.16b
         add v4.4s, v4.4s, v18.4s
         add v4.4s, v3.4s, v4.4s
         fcmeq v5.4s, v2.4s, v2.4s
         orr v7.16b, v2.16b, v20.16b
         bsl v5.16b, v4.16b, v7.16b
         shrn v6.4h, v5.4s, #16
         shll2 v2.4s, v0.8h, #16
         shll2 v3.4s, v1.8h, #16
         fsub v2.4s, v2.4s, v3.4s
         and v3.16b, v2.16b, v16.16b
         cmeq v3.4s, v3.4s, #0
         and v4.16b, v2.16b, v17.16b
         bsl v3.16b, v4.16b, v2.16b
         ushr v4.4s, v3.4s, #16
         and v4.16b, v4.16b, v19.16b
         add v4.4s, v4.4s, v18.4s
         add v4.4s, v3.4s, v4.4s
         fcmeq v5.4s, v2.4s, v2.4s
         orr v7.16b, v2.16b, v20.16b
         bsl v5.16b, v4.16b, v7.16b
         shrn2 v6.8h, v5.4s, #16
         str q6, [$0]
         add $1, $1, #16
         add $2, $2, #16
         add $0, $0, #16
         subs $3, $3, #1
         b.ne 1b
         2:"
            : "=r"(d), "=r"(pa), "=r"(pb), "=r"(c)
            : "0"(dst), "1"(a), "2"(b), "3"(blocks), "r"(consts)
            : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
              "v16", "v17", "v18", "v19", "v20",
              "cc", "memory" : "volatile")
    i = (blocks.to_i32) * 8
    while i < n
      dst[i] = SIMD::BF16.from_f32_scalar(SIMD::BF16.to_f32_scalar(a[i]) - SIMD::BF16.to_f32_scalar(b[i]))
      i += 1
    end
  end

  def self.bf16_mul_neon(dst : Pointer(UInt16), a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Nil
    blocks = (n // 8).to_u64
    consts = BF16_CONSTS_NEON.to_unsafe
    d = dst
    pa = a
    pb = b
    c = blocks
    asm("cbz $3, 2f
         ldr q16, [$8, #0]
         ldr q17, [$8, #16]
         ldr q18, [$8, #32]
         ldr q19, [$8, #48]
         ldr q20, [$8, #64]
         1:
         ldr q0, [$1]
         ldr q1, [$2]
         shll v2.4s, v0.4h, #16
         shll v3.4s, v1.4h, #16
         fmul v2.4s, v2.4s, v3.4s
         and v3.16b, v2.16b, v16.16b
         cmeq v3.4s, v3.4s, #0
         and v4.16b, v2.16b, v17.16b
         bsl v3.16b, v4.16b, v2.16b
         ushr v4.4s, v3.4s, #16
         and v4.16b, v4.16b, v19.16b
         add v4.4s, v4.4s, v18.4s
         add v4.4s, v3.4s, v4.4s
         fcmeq v5.4s, v2.4s, v2.4s
         orr v7.16b, v2.16b, v20.16b
         bsl v5.16b, v4.16b, v7.16b
         shrn v6.4h, v5.4s, #16
         shll2 v2.4s, v0.8h, #16
         shll2 v3.4s, v1.8h, #16
         fmul v2.4s, v2.4s, v3.4s
         and v3.16b, v2.16b, v16.16b
         cmeq v3.4s, v3.4s, #0
         and v4.16b, v2.16b, v17.16b
         bsl v3.16b, v4.16b, v2.16b
         ushr v4.4s, v3.4s, #16
         and v4.16b, v4.16b, v19.16b
         add v4.4s, v4.4s, v18.4s
         add v4.4s, v3.4s, v4.4s
         fcmeq v5.4s, v2.4s, v2.4s
         orr v7.16b, v2.16b, v20.16b
         bsl v5.16b, v4.16b, v7.16b
         shrn2 v6.8h, v5.4s, #16
         str q6, [$0]
         add $1, $1, #16
         add $2, $2, #16
         add $0, $0, #16
         subs $3, $3, #1
         b.ne 1b
         2:"
            : "=r"(d), "=r"(pa), "=r"(pb), "=r"(c)
            : "0"(dst), "1"(a), "2"(b), "3"(blocks), "r"(consts)
            : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
              "v16", "v17", "v18", "v19", "v20",
              "cc", "memory" : "volatile")
    i = (blocks.to_i32) * 8
    while i < n
      dst[i] = SIMD::BF16.from_f32_scalar(SIMD::BF16.to_f32_scalar(a[i]) * SIMD::BF16.to_f32_scalar(b[i]))
      i += 1
    end
  end

  def self.bf16_div_neon(dst : Pointer(UInt16), a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Nil
    blocks = (n // 8).to_u64
    consts = BF16_CONSTS_NEON.to_unsafe
    d = dst
    pa = a
    pb = b
    c = blocks
    asm("cbz $3, 2f
         ldr q16, [$8, #0]
         ldr q17, [$8, #16]
         ldr q18, [$8, #32]
         ldr q19, [$8, #48]
         ldr q20, [$8, #64]
         1:
         ldr q0, [$1]
         ldr q1, [$2]
         shll v2.4s, v0.4h, #16
         shll v3.4s, v1.4h, #16
         fdiv v2.4s, v2.4s, v3.4s
         and v3.16b, v2.16b, v16.16b
         cmeq v3.4s, v3.4s, #0
         and v4.16b, v2.16b, v17.16b
         bsl v3.16b, v4.16b, v2.16b
         ushr v4.4s, v3.4s, #16
         and v4.16b, v4.16b, v19.16b
         add v4.4s, v4.4s, v18.4s
         add v4.4s, v3.4s, v4.4s
         fcmeq v5.4s, v2.4s, v2.4s
         orr v7.16b, v2.16b, v20.16b
         bsl v5.16b, v4.16b, v7.16b
         shrn v6.4h, v5.4s, #16
         shll2 v2.4s, v0.8h, #16
         shll2 v3.4s, v1.8h, #16
         fdiv v2.4s, v2.4s, v3.4s
         and v3.16b, v2.16b, v16.16b
         cmeq v3.4s, v3.4s, #0
         and v4.16b, v2.16b, v17.16b
         bsl v3.16b, v4.16b, v2.16b
         ushr v4.4s, v3.4s, #16
         and v4.16b, v4.16b, v19.16b
         add v4.4s, v4.4s, v18.4s
         add v4.4s, v3.4s, v4.4s
         fcmeq v5.4s, v2.4s, v2.4s
         orr v7.16b, v2.16b, v20.16b
         bsl v5.16b, v4.16b, v7.16b
         shrn2 v6.8h, v5.4s, #16
         str q6, [$0]
         add $1, $1, #16
         add $2, $2, #16
         add $0, $0, #16
         subs $3, $3, #1
         b.ne 1b
         2:"
            : "=r"(d), "=r"(pa), "=r"(pb), "=r"(c)
            : "0"(dst), "1"(a), "2"(b), "3"(blocks), "r"(consts)
            : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
              "v16", "v17", "v18", "v19", "v20",
              "cc", "memory" : "volatile")
    i = (blocks.to_i32) * 8
    while i < n
      dst[i] = SIMD::BF16.from_f32_scalar(SIMD::BF16.to_f32_scalar(a[i]) / SIMD::BF16.to_f32_scalar(b[i]))
      i += 1
    end
  end

  def self.bf16_fma_neon(dst : Pointer(UInt16), a : Pointer(UInt16), b : Pointer(UInt16), c : Pointer(UInt16), n : Int32) : Nil
    blocks = (n // 8).to_u64
    consts = BF16_CONSTS_NEON.to_unsafe
    d = dst
    pa = a
    pb = b
    pc = c
    cnt = blocks
    asm("cbz $4, 2f
         ldr q16, [$10, #0]
         ldr q17, [$10, #16]
         ldr q18, [$10, #32]
         ldr q19, [$10, #48]
         ldr q20, [$10, #64]
         1:
         ldr q0, [$1]
         ldr q1, [$2]
         ldr q21, [$3]
         shll v2.4s, v21.4h, #16
         shll v3.4s, v0.4h, #16
         shll v4.4s, v1.4h, #16
         fmla v2.4s, v3.4s, v4.4s
         and v3.16b, v2.16b, v16.16b
         cmeq v3.4s, v3.4s, #0
         and v4.16b, v2.16b, v17.16b
         bsl v3.16b, v4.16b, v2.16b
         ushr v4.4s, v3.4s, #16
         and v4.16b, v4.16b, v19.16b
         add v4.4s, v4.4s, v18.4s
         add v4.4s, v3.4s, v4.4s
         fcmeq v5.4s, v2.4s, v2.4s
         orr v7.16b, v2.16b, v20.16b
         bsl v5.16b, v4.16b, v7.16b
         shrn v6.4h, v5.4s, #16
         shll2 v2.4s, v21.8h, #16
         shll2 v3.4s, v0.8h, #16
         shll2 v4.4s, v1.8h, #16
         fmla v2.4s, v3.4s, v4.4s
         and v3.16b, v2.16b, v16.16b
         cmeq v3.4s, v3.4s, #0
         and v4.16b, v2.16b, v17.16b
         bsl v3.16b, v4.16b, v2.16b
         ushr v4.4s, v3.4s, #16
         and v4.16b, v4.16b, v19.16b
         add v4.4s, v4.4s, v18.4s
         add v4.4s, v3.4s, v4.4s
         fcmeq v5.4s, v2.4s, v2.4s
         orr v7.16b, v2.16b, v20.16b
         bsl v5.16b, v4.16b, v7.16b
         shrn2 v6.8h, v5.4s, #16
         str q6, [$0]
         add $1, $1, #16
         add $2, $2, #16
         add $3, $3, #16
         add $0, $0, #16
         subs $4, $4, #1
         b.ne 1b
         2:"
            : "=r"(d), "=r"(pa), "=r"(pb), "=r"(pc), "=r"(cnt)
            : "0"(dst), "1"(a), "2"(b), "3"(c), "4"(blocks), "r"(consts)
            : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
              "v16", "v17", "v18", "v19", "v20", "v21",
              "cc", "memory" : "volatile")
    i = (blocks.to_i32) * 8
    while i < n
      dst[i] = bf16_fma_scalar(a[i], b[i], c[i])
      i += 1
    end
  end
end
