# Track 3 Wave 2: AArch64 NEON + FEAT_PMULL Carry-Less Multiply,
# Castagnoli CRC-32C, split-nibble GF(2)^8 affine transform, and native `rbit` bit_reverse_bytes.
#
# Enforces:
# - LLVM 22 AArch64 Rule: All pmull/pmull2 methods use @[TargetFeature("+aes")] (NOT "+pmull").
# - R6: Keeps all NEON registers strictly in AAPCS64 caller-saved v0-v7 / v16-v31
#   (never touches callee-saved v8-v15) and lists all clobbers explicitly.
# - R14: Zero heap allocation for LUTs (module-level private StaticArray constants).
# - R15: Zero out-of-bounds over-reads or over-writes past exact logical bounds.
module SIMD::ARM::NEONCLMUL
  # Reflected Castagnoli CRC-32C folding & Barrett reduction constants (R14).
  private CRC_K512 = StaticArray[
    0x0000_0000_740e_ef02_u64, # rev_33(x^544 mod P)
    0x0000_0000_9e4a_ddf8_u64, # rev_33(x^480 mod P)
  ]

  private CRC_K128 = StaticArray[
    0x0000_0000_f20c_0dfe_u64, # rev_33(x^160 mod P)
    0x0000_0001_4cd0_0bd6_u64, # rev_33(x^96  mod P)
  ]

  private CRC_K64_MU = StaticArray[
    0x0000_0000_dd45_aab8_u64, # rev_33(x^64 mod P)
    0x0000_0000_dea7_13f1_u64, # rev_33(floor(x^64 / P))
  ]

  private CRC_POLY_MASK32 = StaticArray[
    0x0000_0001_05ec_76f1_u64, # rev_33(P)
    0x0000_0000_ffff_ffff_u64, # low-32-bit mask
  ]

  # --- Scalar 64x64->128 Carry-Less Multiply (LLVM 22: @[TargetFeature("+aes")]) ---

  @[TargetFeature("+aes")]
  def self.clmul64_pmull(a : UInt64, b : UInt64) : {UInt64, UInt64}
    lo = 0_u64
    hi = 0_u64
    asm("fmov d0, $2
         fmov d1, $3
         pmull v0.1q, v0.1d, v1.1d
         umov $0, v0.d[0]
         umov $1, v0.d[1]"
            : "=&r"(lo), "=&r"(hi)
            : "r"(a), "r"(b)
            : "v0", "v1" : "volatile")
    {lo, hi}
  end

  @[TargetFeature("+aes")]
  def self.prefix_xor_u64_pmull(mask : UInt64) : UInt64
    res = 0_u64
    asm("fmov d0, $1
         movi v1.2d, #0xffffffffffffffff
         pmull v0.1q, v0.1d, v1.1d
         umov $0, v0.d[0]"
            : "=&r"(res)
            : "r"(mask)
            : "v0", "v1" : "volatile")
    res
  end

  # --- Batch prefix_xor (2 x UInt64/iter via pmull + pmull2 + uzp1) ---

  @[TargetFeature("+aes")]
  def self.prefix_xor_pmull(dst : Pointer(UInt64), src : Pointer(UInt64), len : Int32) : Nil
    vec_limit = len & ~1
    if vec_limit > 0
      limit_bytes = (vec_limit.to_i64) << 3
      byte_idx = 0_i64
      asm("mov $0, #0
           movi v3.2d, #0xffffffffffffffff
           1:
           ldr q0, [$2, $0]
           pmull v1.1q, v0.1d, v3.1d
           pmull2 v2.1q, v0.2d, v3.2d
           uzp1 v0.2d, v1.2d, v2.2d
           str q0, [$1, $0]
           add $0, $0, #16
           cmp $0, $3
           b.lt 1b"
              : "=&r"(byte_idx)
              : "r"(dst), "r"(src), "r"(limit_bytes)
              : "v0", "v1", "v2", "v3", "cc", "memory" : "volatile")
    end
    if vec_limit < len
      dst[vec_limit] = prefix_xor_u64_pmull(src[vec_limit])
    end
  end

  # --- Castagnoli CRC-32C (64B/iter 4-vector pmull/pmull2 fold -> 16B fold -> Barrett 128->32) ---

  @[TargetFeature("+aes")]
  def self.crc32c_pmull(data : Pointer(UInt8), len : Int32, init : UInt32) : UInt32
    return SIMD::Scalar.crc32c_raw(data, len, init) if len < 16

    crc_in = (init ^ 0xFFFF_FFFF_u32).to_u64
    crc_out_u64 = 0_u64
    k512 = CRC_K512.to_unsafe
    k128 = CRC_K128.to_unsafe
    k64_mu = CRC_K64_MU.to_unsafe
    poly_mask = CRC_POLY_MASK32.to_unsafe
    limit64 = (len & ~63).to_i64
    limit16 = (len & ~15).to_i64

    if len >= 64
      off = 64_i64
      asm("mov $1, #64
           ldr q0, [$2]
           ldr q1, [$2, #16]
           ldr q2, [$2, #32]
           ldr q3, [$2, #48]
           fmov d19, $3
           eor v0.16b, v0.16b, v19.16b
           ldr q4, [$4]
           cmp $1, $8
           b.ge 2f
           1:
           add x9, $2, $1
           pmull v16.1q, v0.1d, v4.1d
           pmull2 v0.1q, v0.2d, v4.2d
           ldr q17, [x9]
           eor v0.16b, v0.16b, v16.16b
           eor v0.16b, v0.16b, v17.16b
           pmull v16.1q, v1.1d, v4.1d
           pmull2 v1.1q, v1.2d, v4.2d
           ldr q17, [x9, #16]
           eor v1.16b, v1.16b, v16.16b
           eor v1.16b, v1.16b, v17.16b
           pmull v16.1q, v2.1d, v4.1d
           pmull2 v2.1q, v2.2d, v4.2d
           ldr q17, [x9, #32]
           eor v2.16b, v2.16b, v16.16b
           eor v2.16b, v2.16b, v17.16b
           pmull v16.1q, v3.1d, v4.1d
           pmull2 v3.1q, v3.2d, v4.2d
           ldr q17, [x9, #48]
           eor v3.16b, v3.16b, v16.16b
           eor v3.16b, v3.16b, v17.16b
           add $1, $1, #64
           cmp $1, $8
           b.lt 1b
           2:
           ldr q5, [$5]
           pmull v16.1q, v0.1d, v5.1d
           pmull2 v0.1q, v0.2d, v5.2d
           eor v0.16b, v0.16b, v16.16b
           eor v0.16b, v0.16b, v1.16b
           pmull v16.1q, v0.1d, v5.1d
           pmull2 v0.1q, v0.2d, v5.2d
           eor v0.16b, v0.16b, v16.16b
           eor v0.16b, v0.16b, v2.16b
           pmull v16.1q, v0.1d, v5.1d
           pmull2 v0.1q, v0.2d, v5.2d
           eor v0.16b, v0.16b, v16.16b
           eor v0.16b, v0.16b, v3.16b
           cmp $1, $9
           b.ge 4f
           3:
           pmull v16.1q, v0.1d, v5.1d
           pmull2 v0.1q, v0.2d, v5.2d
           ldr q17, [$2, $1]
           eor v0.16b, v0.16b, v16.16b
           eor v0.16b, v0.16b, v17.16b
           add $1, $1, #16
           cmp $1, $9
           b.lt 3b
           4:
           movi v19.16b, #0
           ldr q16, [$6]
           ldr q17, [$7]
           ext v18.16b, v17.16b, v19.16b, #8
           ext v1.16b, v0.16b, v19.16b, #8
           dup v2.2d, v5.d[1]
           pmull v0.1q, v0.1d, v2.1d
           eor v0.16b, v0.16b, v1.16b
           ext v1.16b, v0.16b, v19.16b, #4
           and v0.16b, v0.16b, v18.16b
           pmull v0.1q, v0.1d, v16.1d
           eor v0.16b, v0.16b, v1.16b
           and v1.16b, v0.16b, v18.16b
           dup v2.2d, v16.d[1]
           pmull v1.1q, v1.1d, v2.1d
           and v1.16b, v1.16b, v18.16b
           pmull v1.1q, v1.1d, v17.1d
           eor v0.16b, v0.16b, v1.16b
           umov $0, v0.d[0]"
              : "=&r"(crc_out_u64), "=&r"(off)
              : "r"(data), "r"(crc_in), "r"(k512), "r"(k128), "r"(k64_mu), "r"(poly_mask), "r"(limit64), "r"(limit16)
              : "x9", "v0", "v1", "v2", "v3", "v4", "v5", "v16", "v17", "v18", "v19", "cc", "memory" : "volatile")
    else
      off = 16_i64
      asm("mov $1, #16
           ldr q0, [$2]
           fmov d19, $3
           eor v0.16b, v0.16b, v19.16b
           ldr q5, [$4]
           cmp $1, $7
           b.ge 4f
           3:
           pmull v16.1q, v0.1d, v5.1d
           pmull2 v0.1q, v0.2d, v5.2d
           ldr q17, [$2, $1]
           eor v0.16b, v0.16b, v16.16b
           eor v0.16b, v0.16b, v17.16b
           add $1, $1, #16
           cmp $1, $7
           b.lt 3b
           4:
           movi v19.16b, #0
           ldr q16, [$5]
           ldr q17, [$6]
           ext v18.16b, v17.16b, v19.16b, #8
           ext v1.16b, v0.16b, v19.16b, #8
           dup v2.2d, v5.d[1]
           pmull v0.1q, v0.1d, v2.1d
           eor v0.16b, v0.16b, v1.16b
           ext v1.16b, v0.16b, v19.16b, #4
           and v0.16b, v0.16b, v18.16b
           pmull v0.1q, v0.1d, v16.1d
           eor v0.16b, v0.16b, v1.16b
           and v1.16b, v0.16b, v18.16b
           dup v2.2d, v16.d[1]
           pmull v1.1q, v1.1d, v2.1d
           and v1.16b, v1.16b, v18.16b
           pmull v1.1q, v1.1d, v17.1d
           eor v0.16b, v0.16b, v1.16b
           umov $0, v0.d[0]"
              : "=&r"(crc_out_u64), "=&r"(off)
              : "r"(data), "r"(crc_in), "r"(k128), "r"(k64_mu), "r"(poly_mask), "r"(limit16)
              : "v0", "v1", "v2", "v5", "v16", "v17", "v18", "v19", "cc", "memory" : "volatile")
    end

    crc_out = (crc_out_u64 >> 32).to_u32
    rem = len - limit16.to_i32
    return crc_out ^ 0xFFFF_FFFF_u32 if rem == 0
    SIMD::Scalar.crc32c_raw(data + limit16.to_i32, rem, crc_out ^ 0xFFFF_FFFF_u32)
  end

  # --- Split-Nibble LUT GF(2)^8 Affine Transform (baseline NEON `tbl`) ---

  def self.nibble_lut_neon(dst : Pointer(UInt8), src : Pointer(UInt8), len : Int32, lo_lut : Pointer(UInt8), hi_lut : Pointer(UInt8)) : Nil
    vec_limit = len & ~15
    if vec_limit > 0
      limit_i64 = vec_limit.to_i64
      idx = 0_i64
      asm("mov $0, #0
           ldr q1, [$3]
           ldr q2, [$4]
           movi v3.16b, #0x0f
           1:
           ldr q0, [$2, $0]
           and v4.16b, v0.16b, v3.16b
           ushr v5.16b, v0.16b, #4
           tbl v4.16b, {v1.16b}, v4.16b
           tbl v5.16b, {v2.16b}, v5.16b
           eor v0.16b, v4.16b, v5.16b
           str q0, [$1, $0]
           add $0, $0, #16
           cmp $0, $5
           b.lt 1b"
              : "=&r"(idx)
              : "r"(dst), "r"(src), "r"(lo_lut), "r"(hi_lut), "r"(limit_i64)
              : "v0", "v1", "v2", "v3", "v4", "v5", "cc", "memory" : "volatile")
    end
    i = vec_limit
    while i < len
      b = src[i]
      dst[i] = lo_lut[b & 0x0f_u8] ^ hi_lut[b >> 4]
      i += 1
    end
  end

  def self.gf2p8affine_neon(dst : Pointer(UInt8), src : Pointer(UInt8), len : Int32, matrix : UInt64, imm : UInt8) : Nil
    lo_lut = uninitialized StaticArray(UInt8, 16)
    hi_lut = uninitialized StaticArray(UInt8, 16)
    i = 0
    while i < 16
      lo_lut.to_unsafe[i] = SIMD::Scalar.gf2p8affine_byte(i.to_u8, matrix, imm)
      hi_lut.to_unsafe[i] = SIMD::Scalar.gf2p8affine_byte((i << 4).to_u8, matrix, 0_u8)
      i += 1
    end
    nibble_lut_neon(dst, src, len, lo_lut.to_unsafe, hi_lut.to_unsafe)
  end

  # --- Native NEON `rbit` Byte Bit-Reversal (unrolled 4x = 64B/iter -> 16B -> scalar tail) ---

  def self.bit_reverse_bytes_neon(dst : Pointer(UInt8), src : Pointer(UInt8), len : Int32) : Nil
    limit64 = len & ~63
    limit16 = len & ~15
    if limit16 > 0
      limit64_i64 = limit64.to_i64
      limit16_i64 = limit16.to_i64
      idx = 0_i64
      asm("mov $0, #0
           cmp $0, $3
           b.ge 2f
           1:
           add x9, $2, $0
           add x10, $1, $0
           ldr q0, [x9]
           ldr q1, [x9, #16]
           ldr q2, [x9, #32]
           ldr q3, [x9, #48]
           rbit v0.16b, v0.16b
           rbit v1.16b, v1.16b
           rbit v2.16b, v2.16b
           rbit v3.16b, v3.16b
           str q0, [x10]
           str q1, [x10, #16]
           str q2, [x10, #32]
           str q3, [x10, #48]
           add $0, $0, #64
           cmp $0, $3
           b.lt 1b
           2:
           cmp $0, $4
           b.ge 4f
           3:
           ldr q0, [$2, $0]
           rbit v0.16b, v0.16b
           str q0, [$1, $0]
           add $0, $0, #16
           cmp $0, $4
           b.lt 3b
           4:"
              : "=&r"(idx)
              : "r"(dst), "r"(src), "r"(limit64_i64), "r"(limit16_i64)
              : "x9", "x10", "v0", "v1", "v2", "v3", "cc", "memory" : "volatile")
    end
    i = limit16
    while i < len
      dst[i] = SIMD::Scalar.bit_reverse_byte(src[i])
      i += 1
    end
  end
end
