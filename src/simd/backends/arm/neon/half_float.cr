# AArch64 NEON / ARMv8.6-BF16 kernels for FP16 and BF16.
#
# Only AAPCS64 caller-saved v0-v7 / v16-v31 are used, never v8-v15.

# :nodoc:
module SIMD::HalfFloatDetail
  # Module-level constant table for AArch64 baseline NEON BF16 (no heap allocation).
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

  # Module-level constant table for Boldo-Melquiond round-to-odd (F64 -> F32 -> FP16).
  # Layout (2 x 16 bytes):
  #   offset 0:  0x0000_0000_1FFF_FFFF_u64 (low 29 dropped F64 mantissa bits)
  #   offset 16: 0x0000_0000_2000_0000_u64 (bit 29 = LSB of F32 significand)
  private FP16_RTO_CONSTS_NEON = StaticArray[
    0x0000_0000_1FFF_FFFF_u64, 0x0000_0000_1FFF_FFFF_u64,
    0x0000_0000_2000_0000_u64, 0x0000_0000_2000_0000_u64,
  ]

  # From these lengths the dot and squared-L2 kernels run out-of-line
  # versions (`*_wide`) with more accumulators: eight for the FP16 dot, four
  # for the others, whose loops ran no faster with eight. The kernels below
  # keep two (one `bfdot` chain), so each `fmla` or `bfdot` waited for the
  # one before it. On the M5 Pro the four reductions ran 1.05-2.54x as fast
  # from their floors and 0.94-1.01 below them (medians of five runs); the
  # `bfdot` version's medians read 0.77-1.03 up to 192 elements
  # (`docs/BENCHMARKS.md`).
  private FP16_DOT_WIDE_MIN = 128
  private BF16_DOT_WIDE_MIN = 256
  private HALF_L2_WIDE_MIN  = 128

  # -------------------------------------------------------------------------
  # AArch64 NEON FP16 kernels (baseline NEON, no @[TargetFeature])
  # -------------------------------------------------------------------------

  # One binary16 to Float32 with the scalar `fcvt`, for the kernels' last
  # elements: the value `SIMD::FP16.to_f32_scalar` gives (checked on all
  # 65,536 inputs) without its branches on the exponent.
  @[AlwaysInline]
  def self.fp16_to_f32_fcvt(h : UInt16) : Float32
    f = 0.0_f32
    asm("fmov ${0:s}, ${1:w}
         fcvt ${0:s}, ${0:h}"
            : "=w"(f)
            : "r"(h.to_u32))
    f
  end

  # One Float32 to binary16 with the scalar `fcvt` (round to nearest even, as
  # FPCR's default mode), as `SIMD::FP16.from_f32_scalar` rounds. Writing the
  # half register clears the rest of it, so the single-precision `fmov`
  # reads the 16 bits zero-extended; `fmov` from a half register would need
  # FEAT_FP16.
  @[AlwaysInline]
  def self.fp16_from_f32_fcvt(v : Float32) : UInt16
    bits = 0_u32
    tmp = 0.0_f32
    asm("fcvt ${1:h}, ${2:s}
         fmov ${0:w}, ${1:s}"
            : "=r"(bits), "=&w"(tmp)
            : "w"(v))
    bits.to_u16!
  end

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
      dst[i] = fp16_to_f32_fcvt(src[i])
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
    # The last elements keep the scalar oracle: with `fp16_from_f32_fcvt`
    # here, `FP16.from_f32` read 0.65-0.67 of its old time at 8 elements,
    # where this loop does not run (docs/BENCHMARKS.md).
    i = (blocks.to_i32) * 8
    while i < n
      dst[i] = SIMD::FP16.from_f32_scalar(src[i])
      i += 1
    end
  end

  def self.fp16_dot_f32_neon(a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Float32
    return fp16_dot_f32_neon_wide(a, b, n) if SIMD::LibExpect.i1(n >= FP16_DOT_WIDE_MIN, false)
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
      acc += fp16_to_f32_fcvt(a[i]) * fp16_to_f32_fcvt(b[i])
      i += 1
    end
    acc
  end

  @[NoInline]
  def self.fp16_dot_f32_neon_wide(a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Float32
    vec_bytes = (n & ~7).to_i64 * 2
    big = vec_bytes & ~63_i64
    bits = 0_u32
    off = 0_i64
    asm("mov $1, #0
         movi v16.4s, #0
         movi v17.4s, #0
         movi v18.4s, #0
         movi v19.4s, #0
         movi v20.4s, #0
         movi v21.4s, #0
         movi v22.4s, #0
         movi v23.4s, #0
         cbz $5, 2f
         1:
         add x9, $2, $1
         add x10, $3, $1
         ldp q0, q1, [x9]
         ldp q2, q3, [x9, #32]
         ldp q4, q5, [x10]
         ldp q6, q7, [x10, #32]
         fcvtl v24.4s, v0.4h
         fcvtl v25.4s, v4.4h
         fmla v16.4s, v24.4s, v25.4s
         fcvtl2 v26.4s, v0.8h
         fcvtl2 v27.4s, v4.8h
         fmla v17.4s, v26.4s, v27.4s
         fcvtl v28.4s, v1.4h
         fcvtl v29.4s, v5.4h
         fmla v18.4s, v28.4s, v29.4s
         fcvtl2 v30.4s, v1.8h
         fcvtl2 v31.4s, v5.8h
         fmla v19.4s, v30.4s, v31.4s
         fcvtl v24.4s, v2.4h
         fcvtl v25.4s, v6.4h
         fmla v20.4s, v24.4s, v25.4s
         fcvtl2 v26.4s, v2.8h
         fcvtl2 v27.4s, v6.8h
         fmla v21.4s, v26.4s, v27.4s
         fcvtl v28.4s, v3.4h
         fcvtl v29.4s, v7.4h
         fmla v22.4s, v28.4s, v29.4s
         fcvtl2 v30.4s, v3.8h
         fcvtl2 v31.4s, v7.8h
         fmla v23.4s, v30.4s, v31.4s
         add $1, $1, #64
         cmp $1, $5
         b.lo 1b
         fadd v16.4s, v16.4s, v20.4s
         fadd v17.4s, v17.4s, v21.4s
         fadd v18.4s, v18.4s, v22.4s
         fadd v19.4s, v19.4s, v23.4s
         fadd v16.4s, v16.4s, v18.4s
         fadd v17.4s, v17.4s, v19.4s
         2:
         cmp $1, $4
         b.hs 4f
         3:
         ldr q0, [$2, $1]
         ldr q4, [$3, $1]
         fcvtl v24.4s, v0.4h
         fcvtl v25.4s, v4.4h
         fmla v16.4s, v24.4s, v25.4s
         fcvtl2 v26.4s, v0.8h
         fcvtl2 v27.4s, v4.8h
         fmla v17.4s, v26.4s, v27.4s
         add $1, $1, #16
         cmp $1, $4
         b.lo 3b
         4:
         fadd v16.4s, v16.4s, v17.4s
         faddp v16.4s, v16.4s, v16.4s
         faddp s16, v16.2s
         fmov ${0:w}, s16"
            : "=&r"(bits), "=&r"(off)
            : "r"(a), "r"(b), "r"(vec_bytes), "r"(big)
            : "x9", "x10", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", "cc", "memory" : "volatile")
    acc = bits.unsafe_as(Float32)
    i = n & ~7
    while i < n
      acc += fp16_to_f32_fcvt(a[i]) * fp16_to_f32_fcvt(b[i])
      i += 1
    end
    acc
  end

  def self.fp16_l2_squared_f32_neon(a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Float32
    return fp16_l2_squared_f32_neon_wide(a, b, n) if SIMD::LibExpect.i1(n >= HALF_L2_WIDE_MIN, false)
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
      diff = fp16_to_f32_fcvt(a[i]) - fp16_to_f32_fcvt(b[i])
      acc += diff * diff
      i += 1
    end
    acc
  end

  @[NoInline]
  def self.fp16_l2_squared_f32_neon_wide(a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Float32
    vec_bytes = (n & ~7).to_i64 * 2
    big = vec_bytes & ~31_i64
    bits = 0_u32
    off = 0_i64
    asm("mov $1, #0
         movi v16.4s, #0
         movi v17.4s, #0
         movi v18.4s, #0
         movi v19.4s, #0
         cbz $5, 2f
         1:
         add x9, $2, $1
         add x10, $3, $1
         ldp q0, q1, [x9]
         ldp q4, q5, [x10]
         fcvtl v24.4s, v0.4h
         fcvtl v25.4s, v4.4h
         fsub v24.4s, v24.4s, v25.4s
         fmla v16.4s, v24.4s, v24.4s
         fcvtl2 v26.4s, v0.8h
         fcvtl2 v27.4s, v4.8h
         fsub v26.4s, v26.4s, v27.4s
         fmla v17.4s, v26.4s, v26.4s
         fcvtl v28.4s, v1.4h
         fcvtl v29.4s, v5.4h
         fsub v28.4s, v28.4s, v29.4s
         fmla v18.4s, v28.4s, v28.4s
         fcvtl2 v30.4s, v1.8h
         fcvtl2 v31.4s, v5.8h
         fsub v30.4s, v30.4s, v31.4s
         fmla v19.4s, v30.4s, v30.4s
         add $1, $1, #32
         cmp $1, $5
         b.lo 1b
         fadd v16.4s, v16.4s, v18.4s
         fadd v17.4s, v17.4s, v19.4s
         2:
         cmp $1, $4
         b.hs 4f
         3:
         ldr q0, [$2, $1]
         ldr q4, [$3, $1]
         fcvtl v24.4s, v0.4h
         fcvtl v25.4s, v4.4h
         fsub v24.4s, v24.4s, v25.4s
         fmla v16.4s, v24.4s, v24.4s
         fcvtl2 v26.4s, v0.8h
         fcvtl2 v27.4s, v4.8h
         fsub v26.4s, v26.4s, v27.4s
         fmla v17.4s, v26.4s, v26.4s
         add $1, $1, #16
         cmp $1, $4
         b.lo 3b
         4:
         fadd v16.4s, v16.4s, v17.4s
         faddp v16.4s, v16.4s, v16.4s
         faddp s16, v16.2s
         fmov ${0:w}, s16"
            : "=&r"(bits), "=&r"(off)
            : "r"(a), "r"(b), "r"(vec_bytes), "r"(big)
            : "x9", "x10", "v0", "v1", "v4", "v5", "v16", "v17", "v18", "v19", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", "cc", "memory" : "volatile")
    acc = bits.unsafe_as(Float32)
    i = n & ~7
    while i < n
      diff = fp16_to_f32_fcvt(a[i]) - fp16_to_f32_fcvt(b[i])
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

  # `bfcvtn` flushes subnormal inputs only when FPCR.FZ is set, and the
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
    return bf16_dot_f32_bf16_wide(a, b, n) if SIMD::LibExpect.i1(n >= BF16_DOT_WIDE_MIN, false)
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

  @[TargetFeature("+bf16")]
  @[NoInline]
  def self.bf16_dot_f32_bf16_wide(a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Float32
    vec_bytes = (n & ~7).to_i64 * 2
    big = vec_bytes & ~63_i64
    bits = 0_u32
    off = 0_i64
    asm("mov $1, #0
         movi v16.4s, #0
         movi v17.4s, #0
         movi v18.4s, #0
         movi v19.4s, #0
         cbz $5, 2f
         1:
         add x9, $2, $1
         add x10, $3, $1
         ldp q0, q1, [x9]
         ldp q2, q3, [x9, #32]
         ldp q4, q5, [x10]
         ldp q6, q7, [x10, #32]
         bfdot v16.4s, v0.8h, v4.8h
         bfdot v17.4s, v1.8h, v5.8h
         bfdot v18.4s, v2.8h, v6.8h
         bfdot v19.4s, v3.8h, v7.8h
         add $1, $1, #64
         cmp $1, $5
         b.lo 1b
         fadd v16.4s, v16.4s, v18.4s
         fadd v17.4s, v17.4s, v19.4s
         fadd v16.4s, v16.4s, v17.4s
         2:
         cmp $1, $4
         b.hs 4f
         3:
         ldr q0, [$2, $1]
         ldr q4, [$3, $1]
         bfdot v16.4s, v0.8h, v4.8h
         add $1, $1, #16
         cmp $1, $4
         b.lo 3b
         4:
         faddp v16.4s, v16.4s, v16.4s
         faddp s16, v16.2s
         fmov ${0:w}, s16"
            : "=&r"(bits), "=&r"(off)
            : "r"(a), "r"(b), "r"(vec_bytes), "r"(big)
            : "x9", "x10", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v16", "v17", "v18", "v19", "cc", "memory" : "volatile")
    acc = bits.unsafe_as(Float32)
    i = n & ~7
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
    return bf16_l2_squared_f32_neon_wide(a, b, n) if SIMD::LibExpect.i1(n >= HALF_L2_WIDE_MIN, false)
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

  @[NoInline]
  def self.bf16_l2_squared_f32_neon_wide(a : Pointer(UInt16), b : Pointer(UInt16), n : Int32) : Float32
    vec_bytes = (n & ~7).to_i64 * 2
    big = vec_bytes & ~31_i64
    bits = 0_u32
    off = 0_i64
    asm("mov $1, #0
         movi v16.4s, #0
         movi v17.4s, #0
         movi v18.4s, #0
         movi v19.4s, #0
         cbz $5, 2f
         1:
         add x9, $2, $1
         add x10, $3, $1
         ldp q0, q1, [x9]
         ldp q4, q5, [x10]
         shll v24.4s, v0.4h, #16
         shll v25.4s, v4.4h, #16
         fsub v24.4s, v24.4s, v25.4s
         fmla v16.4s, v24.4s, v24.4s
         shll2 v26.4s, v0.8h, #16
         shll2 v27.4s, v4.8h, #16
         fsub v26.4s, v26.4s, v27.4s
         fmla v17.4s, v26.4s, v26.4s
         shll v28.4s, v1.4h, #16
         shll v29.4s, v5.4h, #16
         fsub v28.4s, v28.4s, v29.4s
         fmla v18.4s, v28.4s, v28.4s
         shll2 v30.4s, v1.8h, #16
         shll2 v31.4s, v5.8h, #16
         fsub v30.4s, v30.4s, v31.4s
         fmla v19.4s, v30.4s, v30.4s
         add $1, $1, #32
         cmp $1, $5
         b.lo 1b
         fadd v16.4s, v16.4s, v18.4s
         fadd v17.4s, v17.4s, v19.4s
         2:
         cmp $1, $4
         b.hs 4f
         3:
         ldr q0, [$2, $1]
         ldr q4, [$3, $1]
         shll v24.4s, v0.4h, #16
         shll v25.4s, v4.4h, #16
         fsub v24.4s, v24.4s, v25.4s
         fmla v16.4s, v24.4s, v24.4s
         shll2 v26.4s, v0.8h, #16
         shll2 v27.4s, v4.8h, #16
         fsub v26.4s, v26.4s, v27.4s
         fmla v17.4s, v26.4s, v26.4s
         add $1, $1, #16
         cmp $1, $4
         b.lo 3b
         4:
         fadd v16.4s, v16.4s, v17.4s
         faddp v16.4s, v16.4s, v16.4s
         faddp s16, v16.2s
         fmov ${0:w}, s16"
            : "=&r"(bits), "=&r"(off)
            : "r"(a), "r"(b), "r"(vec_bytes), "r"(big)
            : "x9", "x10", "v0", "v1", "v4", "v5", "v16", "v17", "v18", "v19", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", "cc", "memory" : "volatile")
    acc = bits.unsafe_as(Float32)
    i = n & ~7
    while i < n
      diff = SIMD::BF16.to_f32_scalar(a[i]) - SIMD::BF16.to_f32_scalar(b[i])
      acc += diff * diff
      i += 1
    end
    acc
  end

  # -------------------------------------------------------------------------
  # AArch64 baseline NEON FP16 arithmetic kernels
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
      dst[i] = fp16_from_f32_fcvt(fp16_to_f32_fcvt(a[i]) + fp16_to_f32_fcvt(b[i]))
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
      dst[i] = fp16_from_f32_fcvt(fp16_to_f32_fcvt(a[i]) - fp16_to_f32_fcvt(b[i]))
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
      dst[i] = fp16_from_f32_fcvt(fp16_to_f32_fcvt(a[i]) * fp16_to_f32_fcvt(b[i]))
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
      dst[i] = fp16_from_f32_fcvt(fp16_to_f32_fcvt(a[i]) / fp16_to_f32_fcvt(b[i]))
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
  # AArch64 baseline NEON BF16 arithmetic kernels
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
