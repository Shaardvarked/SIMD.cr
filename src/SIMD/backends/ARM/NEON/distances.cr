# AArch64 NEON Hamming distance kernels for bit vectors and bytes.
#
# Only AAPCS64 caller-saved v0-v7 are used, never v8-v15.

module SIMD::ARM::NEON::Distances
  # Baseline AArch64 NEON: `cnt` + `uaddlp`/`uadalp` + `addp d, v.2d` + `fmov`, not `addv .2d`.
  # No `"+r"` post-increment.
  def self.hamming_bits_neon(a : Pointer(UInt8), b : Pointer(UInt8), nbytes : UInt64) : UInt64
    vec_limit = nbytes & ~15_u64
    total = 0_u64
    if vec_limit > 0_u64
      off = 0_u64
      asm("movi v4.2d, #0
           mov $1, #0
           1:
           ldr q0, [$2, $1]
           ldr q1, [$3, $1]
           eor v0.16b, v0.16b, v1.16b
           cnt v0.16b, v0.16b
           uaddlp v0.8h, v0.16b
           uaddlp v0.4s, v0.8h
           uadalp v4.2d, v0.4s
           add $1, $1, #16
           cmp $1, $4
           b.lo 1b
           addp d4, v4.2d
           fmov $0, d4"
              : "=&r"(total), "=&r"(off)
              : "r"(a), "r"(b), "r"(vec_limit)
              : "v0", "v1", "v4", "cc", "memory" : "volatile")
    end
    if vec_limit < nbytes
      total &+= SIMD::Scalar::Distances.hamming_bits_swar(a + vec_limit, b + vec_limit, nbytes &- vec_limit)
    end
    total
  end

  def self.bit_set_counts_neon(a : Pointer(UInt8), b : Pointer(UInt8), nbytes : UInt64) : {UInt64, UInt64}
    vec_limit = nbytes & ~15_u64
    inter = 0_u64
    uni = 0_u64
    if vec_limit > 0_u64
      off = 0_u64
      asm("movi v4.2d, #0
           movi v5.2d, #0
           mov $2, #0
           1:
           ldr q0, [$3, $2]
           ldr q1, [$4, $2]
           and v2.16b, v0.16b, v1.16b
           orr v3.16b, v0.16b, v1.16b
           cnt v2.16b, v2.16b
           cnt v3.16b, v3.16b
           uaddlp v2.8h, v2.16b
           uaddlp v2.4s, v2.8h
           uadalp v4.2d, v2.4s
           uaddlp v3.8h, v3.16b
           uaddlp v3.4s, v3.8h
           uadalp v5.2d, v3.4s
           add $2, $2, #16
           cmp $2, $5
           b.lo 1b
           addp d4, v4.2d
           fmov $0, d4
           addp d5, v5.2d
           fmov $1, d5"
              : "=&r"(inter), "=&r"(uni), "=&r"(off)
              : "r"(a), "r"(b), "r"(vec_limit)
              : "v0", "v1", "v2", "v3", "v4", "v5", "cc", "memory" : "volatile")
    end
    if vec_limit < nbytes
      ti, tu = SIMD::Scalar::Distances.bit_set_counts_swar(a + vec_limit, b + vec_limit, nbytes &- vec_limit)
      inter &+= ti
      uni &+= tu
    end
    {inter, uni}
  end

  def self.hamming_bytes_neon(a : Pointer(UInt8), b : Pointer(UInt8), nbytes : UInt64) : UInt64
    vec_limit = nbytes & ~15_u64
    total = 0_u64
    if vec_limit > 0_u64
      off = 0_u64
      asm("movi v4.2d, #0
           movi v6.16b, #1
           mov $1, #0
           1:
           ldr q0, [$2, $1]
           ldr q1, [$3, $1]
           cmeq v2.16b, v0.16b, v1.16b
           mvn v2.16b, v2.16b
           and v2.16b, v2.16b, v6.16b
           uaddlp v2.8h, v2.16b
           uaddlp v2.4s, v2.8h
           uadalp v4.2d, v2.4s
           add $1, $1, #16
           cmp $1, $4
           b.lo 1b
           addp d4, v4.2d
           fmov $0, d4"
              : "=&r"(total), "=&r"(off)
              : "r"(a), "r"(b), "r"(vec_limit)
              : "v0", "v1", "v2", "v4", "v6", "cc", "memory" : "volatile")
    end
    if vec_limit < nbytes
      total &+= SIMD::Scalar::Distances.hamming_bytes_scalar(a + vec_limit, b + vec_limit, nbytes &- vec_limit)
    end
    total
  end
end

# AArch64 NEON Float32 and Float64 distance kernels.
#
# Only AAPCS64 caller-saved v0-v7 and v16-v31 are used, never v8-v15.
#
# The dot and L2 kernels read 128 bytes of each input a step into eight
# accumulators while that many remain, add the eight into two, and finish
# with the 32-byte two-accumulator loop. With two accumulators alone, each
# `fmla` waits for the one before it into the same register: on the M5 Pro
# the eight ran 1.2-1.7x as fast at 256 elements, 1.8-2.6x from 1,024 to
# 16,384 and 1.35-1.9x on longer inputs (`docs/history/BENCHMARKS.md`). Inputs under
# 128 bytes skip the loop with one `cbz`.
#
# The cosine kernels sum `a·b`, `a·a` and `b·b` in Float64, two accumulators
# each. From `COSINE_WIDE_MIN` elements they read 32 bytes (Float32) or 64
# bytes (Float64) of each input a step into twelve, add them into six and
# finish with the six-accumulator loop. On the M5 Pro that ran 1.1-1.3x as
# fast at 256 elements and 1.3-2.0x from 1,024; below 128, twelve gained at
# most 1.09x and lost up to 17%. The kernels are `@[NoInline]`: inline, their
# asm grew past the size at which LLVM inlined `cosine_similarity_*` into the
# caller, and that cost more than the call does.
module SIMD::ARM::NEON::Distances
  # The cosine kernels' twelve-accumulator loop starts at this many elements.
  private COSINE_WIDE_MIN = 128

  def self.dot_f32_neon(a : Pointer(Float32), b : Pointer(Float32), len : Int32) : Float32
    vec_limit = len & ~3
    acc = 0.0_f32
    if vec_limit > 0
      main_bytes = (len & ~7).to_u64 << 2
      vec_bytes = vec_limit.to_u64 << 2
      big_bytes = (len & ~31).to_u64 << 2
      bits = 0_u32
      off = 0_u64
      asm("movi v0.4s, #0
           movi v1.4s, #0
           mov $1, #0
           cbz $6, 5f
           movi v16.4s, #0
           movi v17.4s, #0
           movi v24.4s, #0
           movi v25.4s, #0
           movi v26.4s, #0
           movi v27.4s, #0
           4:
           add x9, $2, $1
           add x10, $3, $1
           ldp q2, q3, [x9]
           ldp q18, q19, [x9, #32]
           ldp q4, q5, [x10]
           ldp q20, q21, [x10, #32]
           fmla v0.4s, v2.4s, v4.4s
           fmla v1.4s, v3.4s, v5.4s
           fmla v16.4s, v18.4s, v20.4s
           fmla v17.4s, v19.4s, v21.4s
           ldp q2, q3, [x9, #64]
           ldp q18, q19, [x9, #96]
           ldp q4, q5, [x10, #64]
           ldp q20, q21, [x10, #96]
           fmla v24.4s, v2.4s, v4.4s
           fmla v25.4s, v3.4s, v5.4s
           fmla v26.4s, v18.4s, v20.4s
           fmla v27.4s, v19.4s, v21.4s
           add $1, $1, #128
           cmp $1, $6
           b.lo 4b
           fadd v0.4s, v0.4s, v16.4s
           fadd v1.4s, v1.4s, v17.4s
           fadd v24.4s, v24.4s, v26.4s
           fadd v25.4s, v25.4s, v27.4s
           fadd v0.4s, v0.4s, v24.4s
           fadd v1.4s, v1.4s, v25.4s
           5:
           cmp $1, $4
           b.hs 2f
           1:
           add x9, $2, $1
           add x10, $3, $1
           ldp q2, q3, [x9]
           ldp q4, q5, [x10]
           fmla v0.4s, v2.4s, v4.4s
           fmla v1.4s, v3.4s, v5.4s
           add $1, $1, #32
           cmp $1, $4
           b.lo 1b
           2:
           cmp $1, $5
           b.hs 3f
           ldr q2, [$2, $1]
           ldr q4, [$3, $1]
           fmla v0.4s, v2.4s, v4.4s
           3:
           fadd v0.4s, v0.4s, v1.4s
           faddp v0.4s, v0.4s, v0.4s
           faddp s0, v0.2s
           fmov ${0:w}, s0"
              : "=&r"(bits), "=&r"(off)
              : "r"(a), "r"(b), "r"(main_bytes), "r"(vec_bytes), "r"(big_bytes)
              : "x9", "x10", "v0", "v1", "v2", "v3", "v4", "v5", "v16", "v17", "v18", "v19", "v20", "v21", "v24", "v25", "v26", "v27", "cc", "memory" : "volatile")
      acc = bits.unsafe_as(Float32)
    end
    i = vec_limit
    while i < len
      acc += a[i] * b[i]
      i += 1
    end
    acc
  end

  def self.dot_f64_neon(a : Pointer(Float64), b : Pointer(Float64), len : Int32) : Float64
    vec_limit = len & ~1
    acc = 0.0_f64
    if vec_limit > 0
      main_bytes = (len & ~3).to_u64 << 3
      vec_bytes = vec_limit.to_u64 << 3
      big_bytes = (len & ~15).to_u64 << 3
      bits = 0_u64
      off = 0_u64
      asm("movi v0.2d, #0
           movi v1.2d, #0
           mov $1, #0
           cbz $6, 5f
           movi v16.2d, #0
           movi v17.2d, #0
           movi v24.2d, #0
           movi v25.2d, #0
           movi v26.2d, #0
           movi v27.2d, #0
           4:
           add x9, $2, $1
           add x10, $3, $1
           ldp q2, q3, [x9]
           ldp q18, q19, [x9, #32]
           ldp q4, q5, [x10]
           ldp q20, q21, [x10, #32]
           fmla v0.2d, v2.2d, v4.2d
           fmla v1.2d, v3.2d, v5.2d
           fmla v16.2d, v18.2d, v20.2d
           fmla v17.2d, v19.2d, v21.2d
           ldp q2, q3, [x9, #64]
           ldp q18, q19, [x9, #96]
           ldp q4, q5, [x10, #64]
           ldp q20, q21, [x10, #96]
           fmla v24.2d, v2.2d, v4.2d
           fmla v25.2d, v3.2d, v5.2d
           fmla v26.2d, v18.2d, v20.2d
           fmla v27.2d, v19.2d, v21.2d
           add $1, $1, #128
           cmp $1, $6
           b.lo 4b
           fadd v0.2d, v0.2d, v16.2d
           fadd v1.2d, v1.2d, v17.2d
           fadd v24.2d, v24.2d, v26.2d
           fadd v25.2d, v25.2d, v27.2d
           fadd v0.2d, v0.2d, v24.2d
           fadd v1.2d, v1.2d, v25.2d
           5:
           cmp $1, $4
           b.hs 2f
           1:
           add x9, $2, $1
           add x10, $3, $1
           ldp q2, q3, [x9]
           ldp q4, q5, [x10]
           fmla v0.2d, v2.2d, v4.2d
           fmla v1.2d, v3.2d, v5.2d
           add $1, $1, #32
           cmp $1, $4
           b.lo 1b
           2:
           cmp $1, $5
           b.hs 3f
           ldr q2, [$2, $1]
           ldr q4, [$3, $1]
           fmla v0.2d, v2.2d, v4.2d
           3:
           fadd v0.2d, v0.2d, v1.2d
           faddp d0, v0.2d
           fmov $0, d0"
              : "=&r"(bits), "=&r"(off)
              : "r"(a), "r"(b), "r"(main_bytes), "r"(vec_bytes), "r"(big_bytes)
              : "x9", "x10", "v0", "v1", "v2", "v3", "v4", "v5", "v16", "v17", "v18", "v19", "v20", "v21", "v24", "v25", "v26", "v27", "cc", "memory" : "volatile")
      acc = bits.unsafe_as(Float64)
    end
    i = vec_limit
    while i < len
      acc += a[i] * b[i]
      i += 1
    end
    acc
  end

  def self.l2_squared_f32_neon(a : Pointer(Float32), b : Pointer(Float32), len : Int32) : Float32
    vec_limit = len & ~3
    acc = 0.0_f32
    if vec_limit > 0
      main_bytes = (len & ~7).to_u64 << 2
      vec_bytes = vec_limit.to_u64 << 2
      big_bytes = (len & ~31).to_u64 << 2
      bits = 0_u32
      off = 0_u64
      asm("movi v0.4s, #0
           movi v1.4s, #0
           mov $1, #0
           cbz $6, 5f
           movi v16.4s, #0
           movi v17.4s, #0
           movi v24.4s, #0
           movi v25.4s, #0
           movi v26.4s, #0
           movi v27.4s, #0
           4:
           add x9, $2, $1
           add x10, $3, $1
           ldp q2, q3, [x9]
           ldp q18, q19, [x9, #32]
           ldp q4, q5, [x10]
           ldp q20, q21, [x10, #32]
           fsub v2.4s, v2.4s, v4.4s
           fsub v3.4s, v3.4s, v5.4s
           fsub v18.4s, v18.4s, v20.4s
           fsub v19.4s, v19.4s, v21.4s
           fmla v0.4s, v2.4s, v2.4s
           fmla v1.4s, v3.4s, v3.4s
           fmla v16.4s, v18.4s, v18.4s
           fmla v17.4s, v19.4s, v19.4s
           ldp q2, q3, [x9, #64]
           ldp q18, q19, [x9, #96]
           ldp q4, q5, [x10, #64]
           ldp q20, q21, [x10, #96]
           fsub v2.4s, v2.4s, v4.4s
           fsub v3.4s, v3.4s, v5.4s
           fsub v18.4s, v18.4s, v20.4s
           fsub v19.4s, v19.4s, v21.4s
           fmla v24.4s, v2.4s, v2.4s
           fmla v25.4s, v3.4s, v3.4s
           fmla v26.4s, v18.4s, v18.4s
           fmla v27.4s, v19.4s, v19.4s
           add $1, $1, #128
           cmp $1, $6
           b.lo 4b
           fadd v0.4s, v0.4s, v16.4s
           fadd v1.4s, v1.4s, v17.4s
           fadd v24.4s, v24.4s, v26.4s
           fadd v25.4s, v25.4s, v27.4s
           fadd v0.4s, v0.4s, v24.4s
           fadd v1.4s, v1.4s, v25.4s
           5:
           cmp $1, $4
           b.hs 2f
           1:
           add x9, $2, $1
           add x10, $3, $1
           ldp q2, q3, [x9]
           ldp q4, q5, [x10]
           fsub v2.4s, v2.4s, v4.4s
           fsub v3.4s, v3.4s, v5.4s
           fmla v0.4s, v2.4s, v2.4s
           fmla v1.4s, v3.4s, v3.4s
           add $1, $1, #32
           cmp $1, $4
           b.lo 1b
           2:
           cmp $1, $5
           b.hs 3f
           ldr q2, [$2, $1]
           ldr q4, [$3, $1]
           fsub v2.4s, v2.4s, v4.4s
           fmla v0.4s, v2.4s, v2.4s
           3:
           fadd v0.4s, v0.4s, v1.4s
           faddp v0.4s, v0.4s, v0.4s
           faddp s0, v0.2s
           fmov ${0:w}, s0"
              : "=&r"(bits), "=&r"(off)
              : "r"(a), "r"(b), "r"(main_bytes), "r"(vec_bytes), "r"(big_bytes)
              : "x9", "x10", "v0", "v1", "v2", "v3", "v4", "v5", "v16", "v17", "v18", "v19", "v20", "v21", "v24", "v25", "v26", "v27", "cc", "memory" : "volatile")
      acc = bits.unsafe_as(Float32)
    end
    i = vec_limit
    while i < len
      diff = a[i] - b[i]
      acc += diff * diff
      i += 1
    end
    acc
  end

  def self.l2_squared_f64_neon(a : Pointer(Float64), b : Pointer(Float64), len : Int32) : Float64
    vec_limit = len & ~1
    acc = 0.0_f64
    if vec_limit > 0
      main_bytes = (len & ~3).to_u64 << 3
      vec_bytes = vec_limit.to_u64 << 3
      big_bytes = (len & ~15).to_u64 << 3
      bits = 0_u64
      off = 0_u64
      asm("movi v0.2d, #0
           movi v1.2d, #0
           mov $1, #0
           cbz $6, 5f
           movi v16.2d, #0
           movi v17.2d, #0
           movi v24.2d, #0
           movi v25.2d, #0
           movi v26.2d, #0
           movi v27.2d, #0
           4:
           add x9, $2, $1
           add x10, $3, $1
           ldp q2, q3, [x9]
           ldp q18, q19, [x9, #32]
           ldp q4, q5, [x10]
           ldp q20, q21, [x10, #32]
           fsub v2.2d, v2.2d, v4.2d
           fsub v3.2d, v3.2d, v5.2d
           fsub v18.2d, v18.2d, v20.2d
           fsub v19.2d, v19.2d, v21.2d
           fmla v0.2d, v2.2d, v2.2d
           fmla v1.2d, v3.2d, v3.2d
           fmla v16.2d, v18.2d, v18.2d
           fmla v17.2d, v19.2d, v19.2d
           ldp q2, q3, [x9, #64]
           ldp q18, q19, [x9, #96]
           ldp q4, q5, [x10, #64]
           ldp q20, q21, [x10, #96]
           fsub v2.2d, v2.2d, v4.2d
           fsub v3.2d, v3.2d, v5.2d
           fsub v18.2d, v18.2d, v20.2d
           fsub v19.2d, v19.2d, v21.2d
           fmla v24.2d, v2.2d, v2.2d
           fmla v25.2d, v3.2d, v3.2d
           fmla v26.2d, v18.2d, v18.2d
           fmla v27.2d, v19.2d, v19.2d
           add $1, $1, #128
           cmp $1, $6
           b.lo 4b
           fadd v0.2d, v0.2d, v16.2d
           fadd v1.2d, v1.2d, v17.2d
           fadd v24.2d, v24.2d, v26.2d
           fadd v25.2d, v25.2d, v27.2d
           fadd v0.2d, v0.2d, v24.2d
           fadd v1.2d, v1.2d, v25.2d
           5:
           cmp $1, $4
           b.hs 2f
           1:
           add x9, $2, $1
           add x10, $3, $1
           ldp q2, q3, [x9]
           ldp q4, q5, [x10]
           fsub v2.2d, v2.2d, v4.2d
           fsub v3.2d, v3.2d, v5.2d
           fmla v0.2d, v2.2d, v2.2d
           fmla v1.2d, v3.2d, v3.2d
           add $1, $1, #32
           cmp $1, $4
           b.lo 1b
           2:
           cmp $1, $5
           b.hs 3f
           ldr q2, [$2, $1]
           ldr q4, [$3, $1]
           fsub v2.2d, v2.2d, v4.2d
           fmla v0.2d, v2.2d, v2.2d
           3:
           fadd v0.2d, v0.2d, v1.2d
           faddp d0, v0.2d
           fmov $0, d0"
              : "=&r"(bits), "=&r"(off)
              : "r"(a), "r"(b), "r"(main_bytes), "r"(vec_bytes), "r"(big_bytes)
              : "x9", "x10", "v0", "v1", "v2", "v3", "v4", "v5", "v16", "v17", "v18", "v19", "v20", "v21", "v24", "v25", "v26", "v27", "cc", "memory" : "volatile")
      acc = bits.unsafe_as(Float64)
    end
    i = vec_limit
    while i < len
      diff = a[i] - b[i]
      acc += diff * diff
      i += 1
    end
    acc
  end

  @[NoInline]
  def self.cosine_parts_f32_neon(a : Pointer(Float32), b : Pointer(Float32), len : Int32) : {Float64, Float64, Float64}
    vec_limit = len & ~3
    dot = 0.0_f64
    na = 0.0_f64
    nb = 0.0_f64
    if vec_limit > 0
      vec_bytes = vec_limit.to_u64 << 2
      big_bytes = len >= COSINE_WIDE_MIN ? (len & ~7).to_u64 << 2 : 0_u64
      dot_bits = 0_u64
      na_bits = 0_u64
      nb_bits = 0_u64
      off = 0_u64
      asm("movi v0.2d, #0
           movi v1.2d, #0
           movi v2.2d, #0
           movi v3.2d, #0
           movi v4.2d, #0
           movi v5.2d, #0
           mov $3, #0
           cbz $7, 1f
           movi v20.2d, #0
           movi v21.2d, #0
           movi v22.2d, #0
           movi v23.2d, #0
           movi v24.2d, #0
           movi v25.2d, #0
           4:
           add x9, $4, $3
           add x10, $5, $3
           ldp q6, q7, [x9]
           ldp q16, q17, [x10]
           fcvtl2 v18.2d, v6.4s
           fcvtl v6.2d, v6.2s
           fcvtl2 v19.2d, v7.4s
           fcvtl v7.2d, v7.2s
           fcvtl2 v26.2d, v16.4s
           fcvtl v16.2d, v16.2s
           fcvtl2 v27.2d, v17.4s
           fcvtl v17.2d, v17.2s
           fmla v0.2d, v6.2d, v16.2d
           fmla v2.2d, v6.2d, v6.2d
           fmla v4.2d, v16.2d, v16.2d
           fmla v1.2d, v18.2d, v26.2d
           fmla v3.2d, v18.2d, v18.2d
           fmla v5.2d, v26.2d, v26.2d
           fmla v20.2d, v7.2d, v17.2d
           fmla v22.2d, v7.2d, v7.2d
           fmla v24.2d, v17.2d, v17.2d
           fmla v21.2d, v19.2d, v27.2d
           fmla v23.2d, v19.2d, v19.2d
           fmla v25.2d, v27.2d, v27.2d
           add $3, $3, #32
           cmp $3, $7
           b.lo 4b
           fadd v0.2d, v0.2d, v20.2d
           fadd v1.2d, v1.2d, v21.2d
           fadd v2.2d, v2.2d, v22.2d
           fadd v3.2d, v3.2d, v23.2d
           fadd v4.2d, v4.2d, v24.2d
           fadd v5.2d, v5.2d, v25.2d
           cmp $3, $6
           b.hs 2f
           1:
           add x9, $4, $3
           add x10, $5, $3
           ld1 {v6.4s}, [x9]
           ld1 {v7.4s}, [x10]
           fcvtl v16.2d, v6.2s
           fcvtl2 v17.2d, v6.4s
           fcvtl v18.2d, v7.2s
           fcvtl2 v19.2d, v7.4s
           fmla v0.2d, v16.2d, v18.2d
           fmla v2.2d, v16.2d, v16.2d
           fmla v4.2d, v18.2d, v18.2d
           fmla v1.2d, v17.2d, v19.2d
           fmla v3.2d, v17.2d, v17.2d
           fmla v5.2d, v19.2d, v19.2d
           add $3, $3, #16
           cmp $3, $6
           b.lo 1b
           2:
           fadd v0.2d, v0.2d, v1.2d
           fadd v2.2d, v2.2d, v3.2d
           fadd v4.2d, v4.2d, v5.2d
           faddp d0, v0.2d
           fmov $0, d0
           faddp d2, v2.2d
           fmov $1, d2
           faddp d4, v4.2d
           fmov $2, d4"
              : "=&r"(dot_bits), "=&r"(na_bits), "=&r"(nb_bits), "=&r"(off)
              : "r"(a), "r"(b), "r"(vec_bytes), "r"(big_bytes)
              : "x9", "x10", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "cc", "memory" : "volatile")
      dot = dot_bits.unsafe_as(Float64)
      na = na_bits.unsafe_as(Float64)
      nb = nb_bits.unsafe_as(Float64)
    end
    i = vec_limit
    while i < len
      va = a[i].to_f64
      vb = b[i].to_f64
      dot += va * vb
      na += va * va
      nb += vb * vb
      i += 1
    end
    {dot, na, nb}
  end

  @[NoInline]
  def self.cosine_parts_f64_neon(a : Pointer(Float64), b : Pointer(Float64), len : Int32) : {Float64, Float64, Float64}
    vec_limit = len & ~1
    dot = 0.0_f64
    na = 0.0_f64
    nb = 0.0_f64
    if vec_limit > 0
      main_bytes = (len & ~3).to_u64 << 3
      vec_bytes = vec_limit.to_u64 << 3
      big_bytes = len >= COSINE_WIDE_MIN ? (len & ~7).to_u64 << 3 : 0_u64
      dot_bits = 0_u64
      na_bits = 0_u64
      nb_bits = 0_u64
      off = 0_u64
      asm("movi v0.2d, #0
           movi v1.2d, #0
           movi v2.2d, #0
           movi v3.2d, #0
           movi v4.2d, #0
           movi v5.2d, #0
           mov $3, #0
           cbz $8, 5f
           movi v20.2d, #0
           movi v21.2d, #0
           movi v22.2d, #0
           movi v23.2d, #0
           movi v24.2d, #0
           movi v25.2d, #0
           4:
           add x9, $4, $3
           add x10, $5, $3
           ldp q6, q7, [x9]
           ldp q16, q17, [x10]
           fmla v0.2d, v6.2d, v16.2d
           fmla v2.2d, v6.2d, v6.2d
           fmla v4.2d, v16.2d, v16.2d
           fmla v1.2d, v7.2d, v17.2d
           fmla v3.2d, v7.2d, v7.2d
           fmla v5.2d, v17.2d, v17.2d
           ldp q18, q19, [x9, #32]
           ldp q6, q7, [x10, #32]
           fmla v20.2d, v18.2d, v6.2d
           fmla v22.2d, v18.2d, v18.2d
           fmla v24.2d, v6.2d, v6.2d
           fmla v21.2d, v19.2d, v7.2d
           fmla v23.2d, v19.2d, v19.2d
           fmla v25.2d, v7.2d, v7.2d
           add $3, $3, #64
           cmp $3, $8
           b.lo 4b
           fadd v0.2d, v0.2d, v20.2d
           fadd v1.2d, v1.2d, v21.2d
           fadd v2.2d, v2.2d, v22.2d
           fadd v3.2d, v3.2d, v23.2d
           fadd v4.2d, v4.2d, v24.2d
           fadd v5.2d, v5.2d, v25.2d
           5:
           cmp $3, $6
           b.hs 2f
           1:
           add x9, $4, $3
           add x10, $5, $3
           ldp q6, q7, [x9]
           ldp q16, q17, [x10]
           fmla v0.2d, v6.2d, v16.2d
           fmla v2.2d, v6.2d, v6.2d
           fmla v4.2d, v16.2d, v16.2d
           fmla v1.2d, v7.2d, v17.2d
           fmla v3.2d, v7.2d, v7.2d
           fmla v5.2d, v17.2d, v17.2d
           add $3, $3, #32
           cmp $3, $6
           b.lo 1b
           2:
           cmp $3, $7
           b.hs 3f
           ldr q6, [$4, $3]
           ldr q16, [$5, $3]
           fmla v0.2d, v6.2d, v16.2d
           fmla v2.2d, v6.2d, v6.2d
           fmla v4.2d, v16.2d, v16.2d
           3:
           fadd v0.2d, v0.2d, v1.2d
           fadd v2.2d, v2.2d, v3.2d
           fadd v4.2d, v4.2d, v5.2d
           faddp d0, v0.2d
           fmov $0, d0
           faddp d2, v2.2d
           fmov $1, d2
           faddp d4, v4.2d
           fmov $2, d4"
              : "=&r"(dot_bits), "=&r"(na_bits), "=&r"(nb_bits), "=&r"(off)
              : "r"(a), "r"(b), "r"(main_bytes), "r"(vec_bytes), "r"(big_bytes)
              : "x9", "x10", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "cc", "memory" : "volatile")
      dot = dot_bits.unsafe_as(Float64)
      na = na_bits.unsafe_as(Float64)
      nb = nb_bits.unsafe_as(Float64)
    end
    i = vec_limit
    while i < len
      va = a[i]
      vb = b[i]
      dot += va * vb
      na += va * va
      nb += vb * vb
      i += 1
    end
    {dot, na, nb}
  end
end
