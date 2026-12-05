# Track 4 Wave 4: AArch64 NEON Interleaved Complex Arithmetic Kernels.
#
# Strictly uses AAPCS64 caller-saved v0-v7 registers.

module SIMD::ARM::NEONComplex
  # Baseline AArch64 NEON: `ldp` + `uzp1`/`uzp2` + `fmul`/`fmls`/`fmla` + `zip1`/`zip2` + `stp`.
  # Strictly caller-saved v0-v7 (zero v8-v15 clobbers), no `"+r"` post-increment.

  def self.mul_f32_neon(dst : Pointer(Float32), a : Pointer(Float32), b : Pointer(Float32), len : Int32) : Nil
    vec_limit = len & ~7
    if vec_limit > 0
      limit_bytes = vec_limit.to_i64 << 2
      off = 0_i64
      asm("mov $0, #0
           1:
           add x9, $2, $0
           ldp q0, q1, [x9]
           uzp1 v2.4s, v0.4s, v1.4s
           uzp2 v3.4s, v0.4s, v1.4s
           add x9, $3, $0
           ldp q0, q1, [x9]
           uzp1 v4.4s, v0.4s, v1.4s
           uzp2 v5.4s, v0.4s, v1.4s
           fmul v6.4s, v2.4s, v4.4s
           fmls v6.4s, v3.4s, v5.4s
           fmul v7.4s, v2.4s, v5.4s
           fmla v7.4s, v3.4s, v4.4s
           zip1 v0.4s, v6.4s, v7.4s
           zip2 v1.4s, v6.4s, v7.4s
           add x9, $1, $0
           stp q0, q1, [x9]
           add $0, $0, #32
           cmp $0, $4
           b.lt 1b"
              : "=&r"(off)
              : "r"(dst), "r"(a), "r"(b), "r"(limit_bytes)
              : "x9", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "cc", "memory" : "volatile")
    end
    if vec_limit < len
      SIMD::Scalar::Complex.mul_f32(dst + vec_limit, a + vec_limit, b + vec_limit, len - vec_limit)
    end
  end

  def self.mul_conj_f32_neon(dst : Pointer(Float32), a : Pointer(Float32), b : Pointer(Float32), len : Int32) : Nil
    vec_limit = len & ~7
    if vec_limit > 0
      limit_bytes = vec_limit.to_i64 << 2
      off = 0_i64
      asm("mov $0, #0
           1:
           add x9, $2, $0
           ldp q0, q1, [x9]
           uzp1 v2.4s, v0.4s, v1.4s
           uzp2 v3.4s, v0.4s, v1.4s
           add x9, $3, $0
           ldp q0, q1, [x9]
           uzp1 v4.4s, v0.4s, v1.4s
           uzp2 v5.4s, v0.4s, v1.4s
           fmul v6.4s, v2.4s, v4.4s
           fmla v6.4s, v3.4s, v5.4s
           fmul v7.4s, v3.4s, v4.4s
           fmls v7.4s, v2.4s, v5.4s
           zip1 v0.4s, v6.4s, v7.4s
           zip2 v1.4s, v6.4s, v7.4s
           add x9, $1, $0
           stp q0, q1, [x9]
           add $0, $0, #32
           cmp $0, $4
           b.lt 1b"
              : "=&r"(off)
              : "r"(dst), "r"(a), "r"(b), "r"(limit_bytes)
              : "x9", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "cc", "memory" : "volatile")
    end
    if vec_limit < len
      SIMD::Scalar::Complex.mul_conj_f32(dst + vec_limit, a + vec_limit, b + vec_limit, len - vec_limit)
    end
  end

  def self.magnitude_sq_f32_neon(dst : Pointer(Float32), a : Pointer(Float32), pairs : Int32) : Nil
    vec_pairs = pairs & ~3
    if vec_pairs > 0
      limit_dst_bytes = vec_pairs.to_i64 << 2
      doff = 0_i64
      soff = 0_i64
      asm("mov $0, #0
           mov $1, #0
           1:
           add x9, $3, $1
           ldp q0, q1, [x9]
           uzp1 v2.4s, v0.4s, v1.4s
           uzp2 v3.4s, v0.4s, v1.4s
           fmul v4.4s, v2.4s, v2.4s
           fmla v4.4s, v3.4s, v3.4s
           str q4, [$2, $0]
           add $0, $0, #16
           add $1, $1, #32
           cmp $0, $4
           b.lt 1b"
              : "=&r"(doff), "=&r"(soff)
              : "r"(dst), "r"(a), "r"(limit_dst_bytes)
              : "x9", "v0", "v1", "v2", "v3", "v4", "cc", "memory" : "volatile")
    end
    if vec_pairs < pairs
      SIMD::Scalar::Complex.magnitude_sq_f32(dst + vec_pairs, a + vec_pairs * 2, pairs - vec_pairs)
    end
  end

  def self.mul_f64_neon(dst : Pointer(Float64), a : Pointer(Float64), b : Pointer(Float64), len : Int32) : Nil
    vec_limit = len & ~3
    if vec_limit > 0
      limit_bytes = vec_limit.to_i64 << 3
      off = 0_i64
      asm("mov $0, #0
           1:
           add x9, $2, $0
           ldp q0, q1, [x9]
           uzp1 v2.2d, v0.2d, v1.2d
           uzp2 v3.2d, v0.2d, v1.2d
           add x9, $3, $0
           ldp q0, q1, [x9]
           uzp1 v4.2d, v0.2d, v1.2d
           uzp2 v5.2d, v0.2d, v1.2d
           fmul v6.2d, v2.2d, v4.2d
           fmls v6.2d, v3.2d, v5.2d
           fmul v7.2d, v2.2d, v5.2d
           fmla v7.2d, v3.2d, v4.2d
           zip1 v0.2d, v6.2d, v7.2d
           zip2 v1.2d, v6.2d, v7.2d
           add x9, $1, $0
           stp q0, q1, [x9]
           add $0, $0, #32
           cmp $0, $4
           b.lt 1b"
              : "=&r"(off)
              : "r"(dst), "r"(a), "r"(b), "r"(limit_bytes)
              : "x9", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "cc", "memory" : "volatile")
    end
    if vec_limit < len
      SIMD::Scalar::Complex.mul_f64(dst + vec_limit, a + vec_limit, b + vec_limit, len - vec_limit)
    end
  end

  def self.mul_conj_f64_neon(dst : Pointer(Float64), a : Pointer(Float64), b : Pointer(Float64), len : Int32) : Nil
    vec_limit = len & ~3
    if vec_limit > 0
      limit_bytes = vec_limit.to_i64 << 3
      off = 0_i64
      asm("mov $0, #0
           1:
           add x9, $2, $0
           ldp q0, q1, [x9]
           uzp1 v2.2d, v0.2d, v1.2d
           uzp2 v3.2d, v0.2d, v1.2d
           add x9, $3, $0
           ldp q0, q1, [x9]
           uzp1 v4.2d, v0.2d, v1.2d
           uzp2 v5.2d, v0.2d, v1.2d
           fmul v6.2d, v2.2d, v4.2d
           fmla v6.2d, v3.2d, v5.2d
           fmul v7.2d, v3.2d, v4.2d
           fmls v7.2d, v2.2d, v5.2d
           zip1 v0.2d, v6.2d, v7.2d
           zip2 v1.2d, v6.2d, v7.2d
           add x9, $1, $0
           stp q0, q1, [x9]
           add $0, $0, #32
           cmp $0, $4
           b.lt 1b"
              : "=&r"(off)
              : "r"(dst), "r"(a), "r"(b), "r"(limit_bytes)
              : "x9", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "cc", "memory" : "volatile")
    end
    if vec_limit < len
      SIMD::Scalar::Complex.mul_conj_f64(dst + vec_limit, a + vec_limit, b + vec_limit, len - vec_limit)
    end
  end

  def self.magnitude_sq_f64_neon(dst : Pointer(Float64), a : Pointer(Float64), pairs : Int32) : Nil
    vec_pairs = pairs & ~1
    if vec_pairs > 0
      limit_dst_bytes = vec_pairs.to_i64 << 3
      doff = 0_i64
      soff = 0_i64
      asm("mov $0, #0
           mov $1, #0
           1:
           add x9, $3, $1
           ldp q0, q1, [x9]
           uzp1 v2.2d, v0.2d, v1.2d
           uzp2 v3.2d, v0.2d, v1.2d
           fmul v4.2d, v2.2d, v2.2d
           fmla v4.2d, v3.2d, v3.2d
           str q4, [$2, $0]
           add $0, $0, #16
           add $1, $1, #32
           cmp $0, $4
           b.lt 1b"
              : "=&r"(doff), "=&r"(soff)
              : "r"(dst), "r"(a), "r"(limit_dst_bytes)
              : "x9", "v0", "v1", "v2", "v3", "v4", "cc", "memory" : "volatile")
    end
    if vec_pairs < pairs
      SIMD::Scalar::Complex.magnitude_sq_f64(dst + vec_pairs, a + vec_pairs * 2, pairs - vec_pairs)
    end
  end
end
