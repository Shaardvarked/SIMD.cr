# AArch64 NEON quantization kernels (`dot_u8_i8`, `dot_i8_i8`,
# `quantize_sym_f32_to_i8`, `dequantize_sym_i8_to_f32`, `gemv_u8_i8_i32`).
#
# Uses AAPCS64 caller-saved vector registers `v0..v7` and `v16..v31`, never
# `v8..v15`, earlyclobber `"=&r"` scratch/index registers, and
# `"cc", "memory" : "volatile"`.
#
# The baseline 8-bit dot kernels widen with `uxtl`/`sxtl` + `smlal`, 32 bytes
# per iteration from 64 bytes into eight accumulators so that no accumulator
# takes two dependent `smlal`s per iteration (2.6 times as fast as two
# accumulators from 1 KiB on an Apple M5 Pro); the
# `_dotprod` (FEAT_DotProd `sdot`) and `_i8mm` (FEAT_I8MM `usdot`) kernels
# multiply four byte pairs and add them into one 32-bit lane. Each stops at
# `len & ~15`. Standalone dot products use one masked, overlapping `_tail_`
# block for leftover bytes after a full block and a scalar loop for inputs
# shorter than 16 bytes. `UInt8 x Int8` uses `usdot`
# where the CPU has I8MM, else `sdot` on the `UInt8` lanes
# biased by `^ 0x80`, with `128 * sum` of the `Int8` operand added back. All
# add modulo 2^32, so every tier returns the scalar oracle's wrapping `Int32`
# sum bit for bit, whatever the accumulation order.

# :nodoc:
module SIMD::ARM::NEON::Quantization
  # The 16 bytes at `DOT_TAIL_MASK.to_unsafe + r` are `16 - r` zero bytes and
  # then `r` bytes of 0xFF: the mask the tail kernels at the end of this file
  # AND into their `Int8` operand.
  private DOT_TAIL_MASK = StaticArray[
    0x00_u8, 0x00_u8, 0x00_u8, 0x00_u8, 0x00_u8, 0x00_u8, 0x00_u8, 0x00_u8,
    0x00_u8, 0x00_u8, 0x00_u8, 0x00_u8, 0x00_u8, 0x00_u8, 0x00_u8, 0x00_u8,
    0xFF_u8, 0xFF_u8, 0xFF_u8, 0xFF_u8, 0xFF_u8, 0xFF_u8, 0xFF_u8, 0xFF_u8,
    0xFF_u8, 0xFF_u8, 0xFF_u8, 0xFF_u8, 0xFF_u8, 0xFF_u8, 0xFF_u8, 0xFF_u8,
  ]

  # =========================================================================
  # dot_u8_i8: wrapping Int32 dot product of UInt8 and Int8
  # =========================================================================

  def self.dot_u8_i8_neon(a : Pointer(UInt8), b : Pointer(Int8), len : Int32) : Tuple(Int32, Int32)
    vec_limit = len & ~15
    return {0_i32, 0} if vec_limit == 0
    # The 32-byte loop runs only from 64 bytes, so a short input keeps the
    # short prologue.
    end32 = len >= 64 ? a + (len & ~31) : a
    end16 = a + vec_limit
    out_val = 0_i32
    out_ptr = pointerof(out_val)
    cur_a = 0_i64
    cur_b = 0_i64
    asm("mov $0, $2
         mov $1, $3
         movi v0.4s, #0
         movi v1.4s, #0
         movi v18.4s, #0
         movi v19.4s, #0
         cmp $0, $4
         b.hs 2f
         movi v22.4s, #0
         movi v23.4s, #0
         movi v24.4s, #0
         movi v25.4s, #0
         1:
         ldp q2, q3, [$0], #32
         ldp q16, q17, [$1], #32
         uxtl v4.8h, v2.8b
         uxtl2 v5.8h, v2.16b
         sxtl v6.8h, v16.8b
         sxtl2 v7.8h, v16.16b
         uxtl v20.8h, v3.8b
         uxtl2 v21.8h, v3.16b
         sxtl v26.8h, v17.8b
         sxtl2 v27.8h, v17.16b
         smlal v0.4s, v4.4h, v6.4h
         smlal2 v1.4s, v4.8h, v6.8h
         smlal v18.4s, v5.4h, v7.4h
         smlal2 v19.4s, v5.8h, v7.8h
         smlal v22.4s, v20.4h, v26.4h
         smlal2 v23.4s, v20.8h, v26.8h
         smlal v24.4s, v21.4h, v27.4h
         smlal2 v25.4s, v21.8h, v27.8h
         cmp $0, $4
         b.lo 1b
         add v0.4s, v0.4s, v22.4s
         add v1.4s, v1.4s, v23.4s
         add v18.4s, v18.4s, v24.4s
         add v19.4s, v19.4s, v25.4s
         2:
         cmp $0, $5
         b.hs 4f
         3:
         ldr q2, [$0], #16
         ldr q16, [$1], #16
         uxtl v4.8h, v2.8b
         uxtl2 v5.8h, v2.16b
         sxtl v6.8h, v16.8b
         sxtl2 v7.8h, v16.16b
         smlal v0.4s, v4.4h, v6.4h
         smlal2 v1.4s, v4.8h, v6.8h
         smlal v18.4s, v5.4h, v7.4h
         smlal2 v19.4s, v5.8h, v7.8h
         cmp $0, $5
         b.lo 3b
         4:
         add v0.4s, v0.4s, v1.4s
         add v18.4s, v18.4s, v19.4s
         add v0.4s, v0.4s, v18.4s
         addv s0, v0.4s
         str s0, [$6]"
            : "=&r"(cur_a), "=&r"(cur_b)
            : "r"(a), "r"(b), "r"(end32), "r"(end16), "r"(out_ptr)
            : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v16", "v17", "v18", "v19",
              "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "cc", "memory" : "volatile")
    {out_val, vec_limit}
  end

  # =========================================================================
  # dot_i8_i8: wrapping Int32 dot product of Int8 and Int8
  # =========================================================================

  def self.dot_i8_i8_neon(a : Pointer(Int8), b : Pointer(Int8), len : Int32) : Tuple(Int32, Int32)
    vec_limit = len & ~15
    return {0_i32, 0} if vec_limit == 0
    # The 32-byte loop runs only from 64 bytes, so a short input keeps the
    # short prologue.
    end32 = len >= 64 ? a + (len & ~31) : a
    end16 = a + vec_limit
    out_val = 0_i32
    out_ptr = pointerof(out_val)
    cur_a = 0_i64
    cur_b = 0_i64
    asm("mov $0, $2
         mov $1, $3
         movi v0.4s, #0
         movi v1.4s, #0
         movi v18.4s, #0
         movi v19.4s, #0
         cmp $0, $4
         b.hs 2f
         movi v22.4s, #0
         movi v23.4s, #0
         movi v24.4s, #0
         movi v25.4s, #0
         1:
         ldp q2, q3, [$0], #32
         ldp q16, q17, [$1], #32
         sxtl v4.8h, v2.8b
         sxtl2 v5.8h, v2.16b
         sxtl v6.8h, v16.8b
         sxtl2 v7.8h, v16.16b
         sxtl v20.8h, v3.8b
         sxtl2 v21.8h, v3.16b
         sxtl v26.8h, v17.8b
         sxtl2 v27.8h, v17.16b
         smlal v0.4s, v4.4h, v6.4h
         smlal2 v1.4s, v4.8h, v6.8h
         smlal v18.4s, v5.4h, v7.4h
         smlal2 v19.4s, v5.8h, v7.8h
         smlal v22.4s, v20.4h, v26.4h
         smlal2 v23.4s, v20.8h, v26.8h
         smlal v24.4s, v21.4h, v27.4h
         smlal2 v25.4s, v21.8h, v27.8h
         cmp $0, $4
         b.lo 1b
         add v0.4s, v0.4s, v22.4s
         add v1.4s, v1.4s, v23.4s
         add v18.4s, v18.4s, v24.4s
         add v19.4s, v19.4s, v25.4s
         2:
         cmp $0, $5
         b.hs 4f
         3:
         ldr q2, [$0], #16
         ldr q16, [$1], #16
         sxtl v4.8h, v2.8b
         sxtl2 v5.8h, v2.16b
         sxtl v6.8h, v16.8b
         sxtl2 v7.8h, v16.16b
         smlal v0.4s, v4.4h, v6.4h
         smlal2 v1.4s, v4.8h, v6.8h
         smlal v18.4s, v5.4h, v7.4h
         smlal2 v19.4s, v5.8h, v7.8h
         cmp $0, $5
         b.lo 3b
         4:
         add v0.4s, v0.4s, v1.4s
         add v18.4s, v18.4s, v19.4s
         add v0.4s, v0.4s, v18.4s
         addv s0, v0.4s
         str s0, [$6]"
            : "=&r"(cur_a), "=&r"(cur_b)
            : "r"(a), "r"(b), "r"(end32), "r"(end16), "r"(out_ptr)
            : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v16", "v17", "v18", "v19",
              "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "cc", "memory" : "volatile")
    {out_val, vec_limit}
  end

  # =========================================================================
  # dot_u8_i8 on FEAT_I8MM / dot_i8_i8 on FEAT_DotProd
  # =========================================================================
  #
  # 64 bytes per iteration into four independent accumulators, so consecutive
  # dot instructions do not wait on each other, then single 16-byte blocks
  # into the first one. The other three are zeroed and folded only when the
  # main loop runs. Both pointers advance with post-indexed loads. Returns
  # `{sum, done}` with `done = len & ~15`; the caller finishes the last
  # `len % 16` bytes. After a full block, dot products and gemv's masked
  # row path use a `_tail_` block. Shorter inputs and gemv's plain row path
  # use scalar tails. `SIMD::Quantization`'s `Auto` calls these from
  # `NEON_DOT_EXT_MIN` (32) bytes, but any `len` is valid.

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

  # dot_u8_i8 on FEAT_DotProd without FEAT_I8MM (Apple M1, Neoverse N1).
  # `sdot` multiplies signed bytes only, so each `UInt8` lane's top bit is
  # flipped first (`a ^ 0x80` read as `Int8` is `a - 128`) and `128 * sum(b)`
  # is added back: `sum(a * b) = sum((a - 128) * b) + 128 * sum(b)`, exact in
  # wrapping `Int32` arithmetic. `sum(b)` comes from `sdot` against a vector
  # of ones, in four accumulators of its own (v20, v21, v24, v25) so that no
  # accumulator takes two dependent `sdot`s per iteration. Otherwise the
  # structure of `dot_i8_i8_neon_dotprod`. Returns `{sum, done}` with
  # `done = len & ~15`; the caller finishes the last `len % 16` bytes, as
  # above.
  @[TargetFeature("+dotprod")]
  def self.dot_u8_i8_neon_dotprod(a : Pointer(UInt8), b : Pointer(Int8), len : Int32) : Tuple(Int32, Int32)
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
         movi v20.4s, #0
         movi v22.16b, #0x80
         movi v23.16b, #1
         cmp $0, $4
         b.hs 2f
         movi v1.4s, #0
         movi v2.4s, #0
         movi v3.4s, #0
         movi v21.4s, #0
         movi v24.4s, #0
         movi v25.4s, #0
         1:
         ldp q4, q5, [$0], #32
         ldp q16, q17, [$1], #32
         ldp q6, q7, [$0], #32
         ldp q18, q19, [$1], #32
         eor v4.16b, v4.16b, v22.16b
         eor v5.16b, v5.16b, v22.16b
         eor v6.16b, v6.16b, v22.16b
         eor v7.16b, v7.16b, v22.16b
         sdot v20.4s, v16.16b, v23.16b
         sdot v21.4s, v17.16b, v23.16b
         sdot v24.4s, v18.16b, v23.16b
         sdot v25.4s, v19.16b, v23.16b
         sdot v0.4s, v4.16b, v16.16b
         sdot v1.4s, v5.16b, v17.16b
         sdot v2.4s, v6.16b, v18.16b
         sdot v3.4s, v7.16b, v19.16b
         cmp $0, $4
         b.lo 1b
         add v0.4s, v0.4s, v1.4s
         add v2.4s, v2.4s, v3.4s
         add v0.4s, v0.4s, v2.4s
         add v20.4s, v20.4s, v21.4s
         add v24.4s, v24.4s, v25.4s
         add v20.4s, v20.4s, v24.4s
         2:
         cmp $0, $5
         b.hs 4f
         3:
         ldr q4, [$0], #16
         ldr q16, [$1], #16
         eor v4.16b, v4.16b, v22.16b
         sdot v20.4s, v16.16b, v23.16b
         sdot v0.4s, v4.16b, v16.16b
         cmp $0, $5
         b.lo 3b
         4:
         shl v20.4s, v20.4s, #7
         add v0.4s, v0.4s, v20.4s
         addv s0, v0.4s
         str s0, [$6]"
            : "=&r"(cur_a), "=&r"(cur_b)
            : "r"(a), "r"(b), "r"(end64), "r"(end16), "r"(out_ptr)
            : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v16", "v17", "v18", "v19",
              "v20", "v21", "v22", "v23", "v24", "v25", "cc", "memory" : "volatile")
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
  # `quantize_sym_f32_to_i8` pass 2 clamps the scaled value to [-127, 127]
  # before `fcvtns` rounds to nearest with ties to even.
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

  # gemv_u8_i8_i32 micro-kernel on FEAT_DotProd without FEAT_I8MM: the
  # structure of `gemv4_u8_i8_neon_i8mm`, with each row's bytes biased by
  # `^ 0x80` before `sdot` (see `dot_u8_i8_neon_dotprod`). It writes the four
  # biased sums, `sum((a - 128) * x)` over the first `vec_limit` columns; the
  # caller adds `128 * sum(x)` over those columns, computed once per call.
  @[TargetFeature("+dotprod")]
  def self.gemv4_u8_i8_neon_dotprod(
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
         movi v26.16b, #0x80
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
         eor v18.16b, v18.16b, v26.16b
         eor v19.16b, v19.16b, v26.16b
         eor v20.16b, v20.16b, v26.16b
         eor v21.16b, v21.16b, v26.16b
         eor v22.16b, v22.16b, v26.16b
         eor v23.16b, v23.16b, v26.16b
         eor v24.16b, v24.16b, v26.16b
         eor v25.16b, v25.16b, v26.16b
         sdot v0.4s, v18.16b, v16.16b
         sdot v4.4s, v19.16b, v17.16b
         sdot v1.4s, v20.16b, v16.16b
         sdot v5.4s, v21.16b, v17.16b
         sdot v2.4s, v22.16b, v16.16b
         sdot v6.4s, v23.16b, v17.16b
         sdot v3.4s, v24.16b, v16.16b
         sdot v7.4s, v25.16b, v17.16b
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
         eor v18.16b, v18.16b, v26.16b
         eor v20.16b, v20.16b, v26.16b
         eor v22.16b, v22.16b, v26.16b
         eor v24.16b, v24.16b, v26.16b
         sdot v0.4s, v18.16b, v16.16b
         sdot v1.4s, v20.16b, v16.16b
         sdot v2.4s, v22.16b, v16.16b
         sdot v3.4s, v24.16b, v16.16b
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
              "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26",
              "cc", "memory" : "volatile")
  end

  # `gemv4_u8_i8_neon_i8mm` followed by one 16-column block that ends at
  # column `k = vec_limit + r` (`vec_limit` at least 16, `r` 1 to 15). The
  # block overlaps columns already summed, so its `x` lanes for them are
  # ANDed to zero with `DOT_TAIL_MASK` at `r`, as in the dot products' tail
  # kernels; it reads nothing past column `k`. `SIMD::Quantization.gemv_u8_i8_i32`
  # picks this form once per call (`GEMV_MASKED_MIN`), so the plain
  # kernel keeps its instructions for every other `k`.
  @[TargetFeature("+i8mm")]
  def self.gemv4_u8_i8_neon_i8mm_tail(
    a0 : Pointer(UInt8),
    a1 : Pointer(UInt8),
    a2 : Pointer(UInt8),
    a3 : Pointer(UInt8),
    x : Pointer(Int8),
    vec_limit : Int64,
    r : Int32,
    out_ptr : Pointer(Int32),
  ) : Nil
    tail_off = vec_limit &+ r &- 16
    mask = DOT_TAIL_MASK.to_unsafe + r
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
         ldr q16, [$9, $13]
         ldr q27, [$14]
         and v16.16b, v16.16b, v27.16b
         ldr q18, [$5, $13]
         ldr q20, [$6, $13]
         ldr q22, [$7, $13]
         ldr q24, [$8, $13]
         usdot v0.4s, v18.16b, v16.16b
         usdot v1.4s, v20.16b, v16.16b
         usdot v2.4s, v22.16b, v16.16b
         usdot v3.4s, v24.16b, v16.16b
         addv s0, v0.4s
         str s0, [$12, #0]
         addv s1, v1.4s
         str s1, [$12, #4]
         addv s2, v2.4s
         str s2, [$12, #8]
         addv s3, v3.4s
         str s3, [$12, #12]"
            : "=&r"(cur0), "=&r"(cur1), "=&r"(cur2), "=&r"(cur3), "=&r"(cur_x)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(x), "r"(end32), "r"(end16), "r"(out_ptr), "r"(tail_off), "r"(mask)
            : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
              "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v27",
              "cc", "memory" : "volatile")
  end

  # `gemv4_u8_i8_neon_dotprod` followed by the masked block of
  # `gemv4_u8_i8_neon_i8mm_tail`, biased like the rest. Its zeroed `x` lanes
  # add 0, so the sums are `sum((a - 128) * x)` over all `k` columns, and
  # the caller adds `128 * sum(x)` over all `k`.
  @[TargetFeature("+dotprod")]
  def self.gemv4_u8_i8_neon_dotprod_tail(
    a0 : Pointer(UInt8),
    a1 : Pointer(UInt8),
    a2 : Pointer(UInt8),
    a3 : Pointer(UInt8),
    x : Pointer(Int8),
    vec_limit : Int64,
    r : Int32,
    out_ptr : Pointer(Int32),
  ) : Nil
    tail_off = vec_limit &+ r &- 16
    mask = DOT_TAIL_MASK.to_unsafe + r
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
         movi v26.16b, #0x80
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
         eor v18.16b, v18.16b, v26.16b
         eor v19.16b, v19.16b, v26.16b
         eor v20.16b, v20.16b, v26.16b
         eor v21.16b, v21.16b, v26.16b
         eor v22.16b, v22.16b, v26.16b
         eor v23.16b, v23.16b, v26.16b
         eor v24.16b, v24.16b, v26.16b
         eor v25.16b, v25.16b, v26.16b
         sdot v0.4s, v18.16b, v16.16b
         sdot v4.4s, v19.16b, v17.16b
         sdot v1.4s, v20.16b, v16.16b
         sdot v5.4s, v21.16b, v17.16b
         sdot v2.4s, v22.16b, v16.16b
         sdot v6.4s, v23.16b, v17.16b
         sdot v3.4s, v24.16b, v16.16b
         sdot v7.4s, v25.16b, v17.16b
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
         eor v18.16b, v18.16b, v26.16b
         eor v20.16b, v20.16b, v26.16b
         eor v22.16b, v22.16b, v26.16b
         eor v24.16b, v24.16b, v26.16b
         sdot v0.4s, v18.16b, v16.16b
         sdot v1.4s, v20.16b, v16.16b
         sdot v2.4s, v22.16b, v16.16b
         sdot v3.4s, v24.16b, v16.16b
         3:
         ldr q16, [$9, $13]
         ldr q27, [$14]
         and v16.16b, v16.16b, v27.16b
         ldr q18, [$5, $13]
         ldr q20, [$6, $13]
         ldr q22, [$7, $13]
         ldr q24, [$8, $13]
         eor v18.16b, v18.16b, v26.16b
         eor v20.16b, v20.16b, v26.16b
         eor v22.16b, v22.16b, v26.16b
         eor v24.16b, v24.16b, v26.16b
         sdot v0.4s, v18.16b, v16.16b
         sdot v1.4s, v20.16b, v16.16b
         sdot v2.4s, v22.16b, v16.16b
         sdot v3.4s, v24.16b, v16.16b
         addv s0, v0.4s
         str s0, [$12, #0]
         addv s1, v1.4s
         str s1, [$12, #4]
         addv s2, v2.4s
         str s2, [$12, #8]
         addv s3, v3.4s
         str s3, [$12, #12]"
            : "=&r"(cur0), "=&r"(cur1), "=&r"(cur2), "=&r"(cur3), "=&r"(cur_x)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(x), "r"(end32), "r"(end16), "r"(out_ptr), "r"(tail_off), "r"(mask)
            : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
              "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27",
              "cc", "memory" : "volatile")
  end

  # =========================================================================
  # Tails: the last `len % 16` bytes of a dot product
  # =========================================================================
  #
  # The kernels above stop at `len & ~15`. When at least one 16-byte block
  # ran and `r = len % 16` bytes (1 to 15) remain, `SIMD::Quantization` calls one
  # of these with `a` and `b` at `len - 16`: one 16-byte block that overlaps
  # what was summed, its first `16 - r` lanes of `b` zeroed by
  # `DOT_TAIL_MASK`, so only the `r` remaining products count. A zeroed lane
  # adds 0, so the wrapping `Int32` sum is exact; in the biased-`sdot` form
  # it also drops out of `sum(b)`. The loads end at `len`, inside both
  # slices. One block replaces a scalar loop of up to 15 multiply-adds: on
  # CI's Neoverse N2 runners a 95- or 127-byte dot took 0.70-0.73 of its
  # previous time (docs/history/BENCHMARKS.md). The callers, not the main kernels, handle
  # the tail, so a multiple of 16 pays nothing for it: even a tail check inside
  # the main kernels cost up to 10% there.
  @[TargetFeature("+i8mm")]
  def self.dot_u8_i8_tail_i8mm(a : Pointer(UInt8), b : Pointer(Int8), r : Int32) : Int32
    out_val = 0_i32
    out_ptr = pointerof(out_val)
    mask = DOT_TAIL_MASK.to_unsafe + r
    asm("ldr q4, [$0]
         ldr q16, [$1]
         ldr q20, [$2]
         and v16.16b, v16.16b, v20.16b
         movi v0.4s, #0
         usdot v0.4s, v4.16b, v16.16b
         addv s0, v0.4s
         str s0, [$3]"
            :: "r"(a), "r"(b), "r"(mask), "r"(out_ptr)
            : "v0", "v4", "v16", "v20", "memory" : "volatile")
    out_val
  end

  @[TargetFeature("+dotprod")]
  def self.dot_i8_i8_tail_dotprod(a : Pointer(Int8), b : Pointer(Int8), r : Int32) : Int32
    out_val = 0_i32
    out_ptr = pointerof(out_val)
    mask = DOT_TAIL_MASK.to_unsafe + r
    asm("ldr q4, [$0]
         ldr q16, [$1]
         ldr q20, [$2]
         and v16.16b, v16.16b, v20.16b
         movi v0.4s, #0
         sdot v0.4s, v4.16b, v16.16b
         addv s0, v0.4s
         str s0, [$3]"
            :: "r"(a), "r"(b), "r"(mask), "r"(out_ptr)
            : "v0", "v4", "v16", "v20", "memory" : "volatile")
    out_val
  end

  @[TargetFeature("+dotprod")]
  def self.dot_u8_i8_tail_dotprod(a : Pointer(UInt8), b : Pointer(Int8), r : Int32) : Int32
    out_val = 0_i32
    out_ptr = pointerof(out_val)
    mask = DOT_TAIL_MASK.to_unsafe + r
    asm("ldr q4, [$0]
         ldr q16, [$1]
         ldr q20, [$2]
         and v16.16b, v16.16b, v20.16b
         movi v22.16b, #0x80
         movi v23.16b, #1
         eor v4.16b, v4.16b, v22.16b
         movi v0.4s, #0
         movi v1.4s, #0
         sdot v1.4s, v16.16b, v23.16b
         sdot v0.4s, v4.16b, v16.16b
         shl v1.4s, v1.4s, #7
         add v0.4s, v0.4s, v1.4s
         addv s0, v0.4s
         str s0, [$3]"
            :: "r"(a), "r"(b), "r"(mask), "r"(out_ptr)
            : "v0", "v1", "v4", "v16", "v20", "v22", "v23", "memory" : "volatile")
    out_val
  end

  @[NoInline]
  def self.dot_u8_i8_tail_neon(a : Pointer(UInt8), b : Pointer(Int8), r : Int32) : Int32
    out_val = 0_i32
    out_ptr = pointerof(out_val)
    mask = DOT_TAIL_MASK.to_unsafe + r
    asm("ldr q4, [$0]
         ldr q16, [$1]
         ldr q20, [$2]
         and v16.16b, v16.16b, v20.16b
         uxtl v5.8h, v4.8b
         uxtl2 v6.8h, v4.16b
         sxtl v7.8h, v16.8b
         sxtl2 v16.8h, v16.16b
         smull v0.4s, v5.4h, v7.4h
         smlal2 v0.4s, v5.8h, v7.8h
         smlal v0.4s, v6.4h, v16.4h
         smlal2 v0.4s, v6.8h, v16.8h
         addv s0, v0.4s
         str s0, [$3]"
            :: "r"(a), "r"(b), "r"(mask), "r"(out_ptr)
            : "v0", "v4", "v5", "v6", "v7", "v16", "v20", "memory" : "volatile")
    out_val
  end

  @[NoInline]
  def self.dot_i8_i8_tail_neon(a : Pointer(Int8), b : Pointer(Int8), r : Int32) : Int32
    out_val = 0_i32
    out_ptr = pointerof(out_val)
    mask = DOT_TAIL_MASK.to_unsafe + r
    asm("ldr q4, [$0]
         ldr q16, [$1]
         ldr q20, [$2]
         and v16.16b, v16.16b, v20.16b
         sxtl v5.8h, v4.8b
         sxtl2 v6.8h, v4.16b
         sxtl v7.8h, v16.8b
         sxtl2 v16.8h, v16.16b
         smull v0.4s, v5.4h, v7.4h
         smlal2 v0.4s, v5.8h, v7.8h
         smlal v0.4s, v6.4h, v16.4h
         smlal2 v0.4s, v6.8h, v16.8h
         addv s0, v0.4s
         str s0, [$3]"
            :: "r"(a), "r"(b), "r"(mask), "r"(out_ptr)
            : "v0", "v4", "v5", "v6", "v7", "v16", "v20", "memory" : "volatile")
    out_val
  end
end
