# Track 4: AArch64 NEON Quantization Kernels (`dot_u8_i8`, `dot_i8_i8`,
# `quantize_sym_f32_to_i8`, `dequantize_sym_i8_to_f32`, `gemv_u8_i8_i32`).
#
# Strictly uses AAPCS64 caller-saved vector registers `v0..v7` and `v16..v31`
# (ZERO `v8..v15` touches), earlyclobber `"=&r"` scratch/index registers,
# and `"cc", "memory" : "volatile"`.
#
# The 8-bit dot products have two tiers each. The baseline kernels widen with
# `uxtl`/`sxtl` + `smlal`; the `_dotprod` (FEAT_DotProd `sdot`) and `_i8mm`
# (FEAT_I8MM `usdot`) kernels multiply four byte pairs and add them into one
# 32-bit lane. Both add modulo 2^32, so every tier returns the scalar oracle's
# wrapping `Int32` sum bit for bit, whatever the accumulation order.

# :nodoc:
module SIMD::ARM::NEONQuant
  # =========================================================================
  # dot_u8_i8: wrapping Int32 dot product of UInt8 and Int8
  # =========================================================================

  def self.dot_u8_i8_neon(a : Pointer(UInt8), b : Pointer(Int8), len : Int32) : Tuple(Int32, Int32)
    vec_limit = (len & ~15).to_i64
    return {0_i32, 0} if vec_limit == 0
    out_val = 0_i32
    out_ptr = pointerof(out_val)
    off = 0_i64
    asm("mov $0, #0
         movi v0.4s, #0
         movi v1.4s, #0
         1:
         ldr q2, [$1, $0]
         ldr q3, [$2, $0]
         uxtl v4.8h, v2.8b
         sxtl v5.8h, v3.8b
         smlal v0.4s, v4.4h, v5.4h
         smlal2 v1.4s, v4.8h, v5.8h
         uxtl2 v4.8h, v2.16b
         sxtl2 v5.8h, v3.16b
         smlal v0.4s, v4.4h, v5.4h
         smlal2 v1.4s, v4.8h, v5.8h
         add $0, $0, #16
         cmp $0, $3
         b.lo 1b
         add v0.4s, v0.4s, v1.4s
         addv s0, v0.4s
         str s0, [$4]"
            : "=&r"(off)
            : "r"(a), "r"(b), "r"(vec_limit), "r"(out_ptr)
            : "v0", "v1", "v2", "v3", "v4", "v5", "cc", "memory" : "volatile")
    {out_val, vec_limit.to_i32}
  end

  # =========================================================================
  # dot_i8_i8: wrapping Int32 dot product of Int8 and Int8
  # =========================================================================

  def self.dot_i8_i8_neon(a : Pointer(Int8), b : Pointer(Int8), len : Int32) : Tuple(Int32, Int32)
    vec_limit = (len & ~15).to_i64
    return {0_i32, 0} if vec_limit == 0
    out_val = 0_i32
    out_ptr = pointerof(out_val)
    off = 0_i64
    asm("mov $0, #0
         movi v0.4s, #0
         movi v1.4s, #0
         1:
         ldr q2, [$1, $0]
         ldr q3, [$2, $0]
         sxtl v4.8h, v2.8b
         sxtl v5.8h, v3.8b
         smlal v0.4s, v4.4h, v5.4h
         smlal2 v1.4s, v4.8h, v5.8h
         sxtl2 v4.8h, v2.16b
         sxtl2 v5.8h, v3.16b
         smlal v0.4s, v4.4h, v5.4h
         smlal2 v1.4s, v4.8h, v5.8h
         add $0, $0, #16
         cmp $0, $3
         b.lo 1b
         add v0.4s, v0.4s, v1.4s
         addv s0, v0.4s
         str s0, [$4]"
            : "=&r"(off)
            : "r"(a), "r"(b), "r"(vec_limit), "r"(out_ptr)
            : "v0", "v1", "v2", "v3", "v4", "v5", "cc", "memory" : "volatile")
    {out_val, vec_limit.to_i32}
  end

  # =========================================================================
  # dot_u8_i8 on FEAT_I8MM / dot_i8_i8 on FEAT_DotProd
  # =========================================================================
  #
  # 64 bytes per iteration into four independent accumulators, so consecutive
  # dot instructions do not wait on each other, then single 16-byte blocks
  # into the first one. The other three are zeroed and folded only when the
  # main loop runs. Both pointers advance with post-indexed loads. Returns
  # `{sum, done}` with `done = len & ~15`; the caller adds the scalar tail.
  # `SIMD::Quant` calls these from 64 bytes, but any `len` is valid.

  @[TargetFeature("+i8mm")]
  def self.dot_u8_i8_neon_i8mm(a : Pointer(UInt8), b : Pointer(Int8), len : Int32) : Tuple(Int32, Int32)
    vec_limit = len & ~15
    return {0_i32, 0} if vec_limit == 0
    end64 = a + (len & ~63)
    end16 = a + vec_limit
    out_val = 0_i32
    out_ptr = pointerof(out_val)
    cur_a = 0_i64
    cur_b = 0_i64
    asm("mov $0, $2
         mov $1, $3
         movi v0.4s, #0
         cmp $0, $4
         b.hs 2f
         movi v1.4s, #0
         movi v2.4s, #0
         movi v3.4s, #0
         1:
         ldp q4, q5, [$0], #32
         ldp q16, q17, [$1], #32
         ldp q6, q7, [$0], #32
         ldp q18, q19, [$1], #32
         usdot v0.4s, v4.16b, v16.16b
         usdot v1.4s, v5.16b, v17.16b
         usdot v2.4s, v6.16b, v18.16b
         usdot v3.4s, v7.16b, v19.16b
         cmp $0, $4
         b.lo 1b
         add v0.4s, v0.4s, v1.4s
         add v2.4s, v2.4s, v3.4s
         add v0.4s, v0.4s, v2.4s
         2:
         cmp $0, $5
         b.hs 4f
         3:
         ldr q4, [$0], #16
         ldr q16, [$1], #16
         usdot v0.4s, v4.16b, v16.16b
         cmp $0, $5
         b.lo 3b
         4:
         addv s0, v0.4s
         str s0, [$6]"
            : "=&r"(cur_a), "=&r"(cur_b)
            : "r"(a), "r"(b), "r"(end64), "r"(end16), "r"(out_ptr)
            : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v16", "v17", "v18", "v19", "cc", "memory" : "volatile")
    {out_val, vec_limit}
  end

  @[TargetFeature("+dotprod")]
  def self.dot_i8_i8_neon_dotprod(a : Pointer(Int8), b : Pointer(Int8), len : Int32) : Tuple(Int32, Int32)
    vec_limit = len & ~15
    return {0_i32, 0} if vec_limit == 0
    end64 = a + (len & ~63)
    end16 = a + vec_limit
    out_val = 0_i32
    out_ptr = pointerof(out_val)
    cur_a = 0_i64
    cur_b = 0_i64
    asm("mov $0, $2
         mov $1, $3
         movi v0.4s, #0
         cmp $0, $4
         b.hs 2f
         movi v1.4s, #0
         movi v2.4s, #0
         movi v3.4s, #0
         1:
         ldp q4, q5, [$0], #32
         ldp q16, q17, [$1], #32
         ldp q6, q7, [$0], #32
         ldp q18, q19, [$1], #32
         sdot v0.4s, v4.16b, v16.16b
         sdot v1.4s, v5.16b, v17.16b
         sdot v2.4s, v6.16b, v18.16b
         sdot v3.4s, v7.16b, v19.16b
         cmp $0, $4
         b.lo 1b
         add v0.4s, v0.4s, v1.4s
         add v2.4s, v2.4s, v3.4s
         add v0.4s, v0.4s, v2.4s
         2:
         cmp $0, $5
         b.hs 4f
         3:
         ldr q4, [$0], #16
         ldr q16, [$1], #16
         sdot v0.4s, v4.16b, v16.16b
         cmp $0, $5
         b.lo 3b
         4:
         addv s0, v0.4s
         str s0, [$6]"
            : "=&r"(cur_a), "=&r"(cur_b)
            : "r"(a), "r"(b), "r"(end64), "r"(end16), "r"(out_ptr)
            : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v16", "v17", "v18", "v19", "cc", "memory" : "volatile")
    {out_val, vec_limit}
  end

  # =========================================================================
  # quantize_sym_f32_to_i8 Pass 1: max_u32(abs_bits(src[i]))
  # =========================================================================

  def self.max_abs_bits_f32_neon(src : Pointer(Float32), len : Int32) : Tuple(UInt32, Int32)
    vec_limit = (len & ~3).to_i64 * 4_i64
    return {0_u32, 0} if vec_limit == 0
    mask = 0x7FFF_FFFF_u32
    mask_ptr = pointerof(mask)
    out_val = 0_u32
    out_ptr = pointerof(out_val)
    off = 0_i64
    asm("mov $0, #0
         ldr s7, [$3]
         dup v7.4s, v7.s[0]
         movi v0.4s, #0
         1:
         ldr q1, [$1, $0]
         and v1.16b, v1.16b, v7.16b
         umax v0.4s, v0.4s, v1.4s
         add $0, $0, #16
         cmp $0, $2
         b.lo 1b
         umaxv s0, v0.4s
         str s0, [$4]"
            : "=&r"(off)
            : "r"(src), "r"(vec_limit), "r"(mask_ptr), "r"(out_ptr)
            : "v0", "v1", "v7", "cc", "memory" : "volatile")
    {out_val, (len & ~3)}
  end

  # =========================================================================
  # quantize_sym_f32_to_i8 Pass 2: clamp(round_nearest_even(src * inv_scale), -127, 127)
  # =========================================================================

  def self.quantize_sym_f32_to_i8_neon(dst : Pointer(Int8), src : Pointer(Float32), inv_scale : Float32, len : Int32) : Int32
    vec_limit = (len & ~15).to_i64
    return 0 if vec_limit == 0
    inv_s = inv_scale
    lo = -127.0_f32
    hi = 127.0_f32
    inv_s_ptr = pointerof(inv_s)
    lo_ptr = pointerof(lo)
    hi_ptr = pointerof(hi)
    dst_off = 0_i64
    src_off = 0_i64
    asm("mov $0, #0
         mov $1, #0
         ldr s5, [$5]
         dup v5.4s, v5.s[0]
         ldr s6, [$6]
         dup v6.4s, v6.s[0]
         ldr s7, [$7]
         dup v7.4s, v7.s[0]
         1:
         add $1, $3, $0, lsl #2
         ldr q0, [$1, #0]
         ldr q1, [$1, #16]
         ldr q2, [$1, #32]
         ldr q3, [$1, #48]
         fmul v0.4s, v0.4s, v5.4s
         fmax v0.4s, v0.4s, v6.4s
         fmin v0.4s, v0.4s, v7.4s
         fcvtns v0.4s, v0.4s
         fmul v1.4s, v1.4s, v5.4s
         fmax v1.4s, v1.4s, v6.4s
         fmin v1.4s, v1.4s, v7.4s
         fcvtns v1.4s, v1.4s
         fmul v2.4s, v2.4s, v5.4s
         fmax v2.4s, v2.4s, v6.4s
         fmin v2.4s, v2.4s, v7.4s
         fcvtns v2.4s, v2.4s
         fmul v3.4s, v3.4s, v5.4s
         fmax v3.4s, v3.4s, v6.4s
         fmin v3.4s, v3.4s, v7.4s
         fcvtns v3.4s, v3.4s
         sqxtn v0.4h, v0.4s
         sqxtn2 v0.8h, v1.4s
         sqxtn v2.4h, v2.4s
         sqxtn2 v2.8h, v3.4s
         sqxtn v0.8b, v0.8h
         sqxtn2 v0.16b, v2.8h
         str q0, [$2, $0]
         add $0, $0, #16
         cmp $0, $4
         b.lo 1b"
            : "=&r"(dst_off), "=&r"(src_off)
            : "r"(dst), "r"(src), "r"(vec_limit), "r"(inv_s_ptr), "r"(lo_ptr), "r"(hi_ptr)
            : "v0", "v1", "v2", "v3", "v5", "v6", "v7", "cc", "memory" : "volatile")
    vec_limit.to_i32
  end

  # =========================================================================
  # dequantize_sym_i8_to_f32: dst[i] = src[i].to_f32 * scale
  # =========================================================================

  def self.dequantize_sym_i8_to_f32_neon(dst : Pointer(Float32), src : Pointer(Int8), scale : Float32, len : Int32) : Int32
    vec_limit = (len & ~15).to_i64
    return 0 if vec_limit == 0
    s = scale
    s_ptr = pointerof(s)
    src_off = 0_i64
    dst_ptr_cur = 0_i64
    asm("mov $0, #0
         ldr s0, [$5]
         dup v0.4s, v0.s[0]
         1:
         ldr q1, [$3, $0]
         sxtl v2.8h, v1.8b
         sxtl2 v3.8h, v1.16b
         sxtl v4.4s, v2.4h
         scvtf v4.4s, v4.4s
         fmul v4.4s, v4.4s, v0.4s
         sxtl2 v5.4s, v2.8h
         scvtf v5.4s, v5.4s
         fmul v5.4s, v5.4s, v0.4s
         sxtl v6.4s, v3.4h
         scvtf v6.4s, v6.4s
         fmul v6.4s, v6.4s, v0.4s
         sxtl2 v7.4s, v3.8h
         scvtf v7.4s, v7.4s
         fmul v7.4s, v7.4s, v0.4s
         add $1, $2, $0, lsl #2
         str q4, [$1, #0]
         str q5, [$1, #16]
         str q6, [$1, #32]
         str q7, [$1, #48]
         add $0, $0, #16
         cmp $0, $4
         b.lo 1b"
            : "=&r"(src_off), "=&r"(dst_ptr_cur)
            : "r"(dst), "r"(src), "r"(vec_limit), "r"(s_ptr)
            : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "cc", "memory" : "volatile")
    vec_limit.to_i32
  end

  # =========================================================================
  # gemv_u8_i8_i32: 4-row-at-a-time micro-kernel reusing loaded x vectors
  # =========================================================================

  def self.gemv4_u8_i8_neon(
    a0 : Pointer(UInt8),
    a1 : Pointer(UInt8),
    a2 : Pointer(UInt8),
    a3 : Pointer(UInt8),
    x : Pointer(Int8),
    vec_limit : Int64,
    out_ptr : Pointer(Int32),
  ) : Nil
    return if vec_limit == 0
    off = 0_i64
    asm("mov $0, #0
         movi v0.4s, #0
         movi v1.4s, #0
         movi v2.4s, #0
         movi v3.4s, #0
         1:
         ldr q4, [$5, $0]
         sxtl v5.8h, v4.8b
         sxtl2 v6.8h, v4.16b
         ldr q7, [$1, $0]
         uxtl v16.8h, v7.8b
         smlal v0.4s, v16.4h, v5.4h
         smlal2 v0.4s, v16.8h, v5.8h
         uxtl2 v16.8h, v7.16b
         smlal v0.4s, v16.4h, v6.4h
         smlal2 v0.4s, v16.8h, v6.8h
         ldr q7, [$2, $0]
         uxtl v16.8h, v7.8b
         smlal v1.4s, v16.4h, v5.4h
         smlal2 v1.4s, v16.8h, v5.8h
         uxtl2 v16.8h, v7.16b
         smlal v1.4s, v16.4h, v6.4h
         smlal2 v1.4s, v16.8h, v6.8h
         ldr q7, [$3, $0]
         uxtl v16.8h, v7.8b
         smlal v2.4s, v16.4h, v5.4h
         smlal2 v2.4s, v16.8h, v5.8h
         uxtl2 v16.8h, v7.16b
         smlal v2.4s, v16.4h, v6.4h
         smlal2 v2.4s, v16.8h, v6.8h
         ldr q7, [$4, $0]
         uxtl v16.8h, v7.8b
         smlal v3.4s, v16.4h, v5.4h
         smlal2 v3.4s, v16.8h, v5.8h
         uxtl2 v16.8h, v7.16b
         smlal v3.4s, v16.4h, v6.4h
         smlal2 v3.4s, v16.8h, v6.8h
         add $0, $0, #16
         cmp $0, $6
         b.lo 1b
         addv s0, v0.4s
         str s0, [$7, #0]
         addv s1, v1.4s
         str s1, [$7, #4]
         addv s2, v2.4s
         str s2, [$7, #8]
         addv s3, v3.4s
         str s3, [$7, #12]"
            : "=&r"(off)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(x), "r"(vec_limit), "r"(out_ptr)
            : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v16", "cc", "memory" : "volatile")
  end

  # gemv_u8_i8_i32 micro-kernel on FEAT_I8MM: 32 columns per iteration with
  # two `usdot` accumulators per row (v0..v3 even blocks, v4..v7 odd blocks,
  # zeroed and folded only when that loop runs), then at most one 16-column
  # block. `vec_limit` is a multiple of 16.
  @[TargetFeature("+i8mm")]
  def self.gemv4_u8_i8_neon_i8mm(
    a0 : Pointer(UInt8),
    a1 : Pointer(UInt8),
    a2 : Pointer(UInt8),
    a3 : Pointer(UInt8),
    x : Pointer(Int8),
    vec_limit : Int64,
    out_ptr : Pointer(Int32),
  ) : Nil
    return if vec_limit == 0
    end32 = x + (vec_limit & ~31_i64)
    end16 = x + vec_limit
    cur0 = 0_i64
    cur1 = 0_i64
    cur2 = 0_i64
    cur3 = 0_i64
    cur_x = 0_i64
    asm("mov $0, $5
         mov $1, $6
         mov $2, $7
         mov $3, $8
         mov $4, $9
         movi v0.4s, #0
         movi v1.4s, #0
         movi v2.4s, #0
         movi v3.4s, #0
         cmp $4, $10
         b.hs 2f
         movi v4.4s, #0
         movi v5.4s, #0
         movi v6.4s, #0
         movi v7.4s, #0
         1:
         ldp q16, q17, [$4], #32
         ldp q18, q19, [$0], #32
         ldp q20, q21, [$1], #32
         ldp q22, q23, [$2], #32
         ldp q24, q25, [$3], #32
         usdot v0.4s, v18.16b, v16.16b
         usdot v4.4s, v19.16b, v17.16b
         usdot v1.4s, v20.16b, v16.16b
         usdot v5.4s, v21.16b, v17.16b
         usdot v2.4s, v22.16b, v16.16b
         usdot v6.4s, v23.16b, v17.16b
         usdot v3.4s, v24.16b, v16.16b
         usdot v7.4s, v25.16b, v17.16b
         cmp $4, $10
         b.lo 1b
         add v0.4s, v0.4s, v4.4s
         add v1.4s, v1.4s, v5.4s
         add v2.4s, v2.4s, v6.4s
         add v3.4s, v3.4s, v7.4s
         2:
         cmp $4, $11
         b.hs 3f
         ldr q16, [$4]
         ldr q18, [$0]
         ldr q20, [$1]
         ldr q22, [$2]
         ldr q24, [$3]
         usdot v0.4s, v18.16b, v16.16b
         usdot v1.4s, v20.16b, v16.16b
         usdot v2.4s, v22.16b, v16.16b
         usdot v3.4s, v24.16b, v16.16b
         3:
         addv s0, v0.4s
         str s0, [$12, #0]
         addv s1, v1.4s
         str s1, [$12, #4]
         addv s2, v2.4s
         str s2, [$12, #8]
         addv s3, v3.4s
         str s3, [$12, #12]"
            : "=&r"(cur0), "=&r"(cur1), "=&r"(cur2), "=&r"(cur3), "=&r"(cur_x)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(x), "r"(end32), "r"(end16), "r"(out_ptr)
            : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
              "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25",
              "cc", "memory" : "volatile")
  end
end
