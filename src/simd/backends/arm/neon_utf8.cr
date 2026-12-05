# Track 3 Wave 3: AArch64 NEON SIMD UTF-8 validation (Keiser-Lemire 3-table algorithm).
#
# Enforces Track 3 v2 redlines:
# - R3: Uses `cmtst` (NOT invalid `cmhi #0`) for non-zero byte mask generation.
# - R6: Strictly uses caller-saved registers `v0`-`v7` and `v16`-`v23` (never touches callee-saved `v8`-`v15`).
# - R14: All LUTs are module-level compile-time `StaticArray` constants (zero runtime heap allocation).
# - R15: Zero over-read past `len`; `< 16` byte tail is copied into a zero-initialized 64-byte stack buffer.
module SIMD::ARM::NEONUTF8
  private LUT_NEON = StaticArray[
    # Offset 0: BYTE_1_HIGH
    0x02_u8, 0x02_u8, 0x02_u8, 0x02_u8, 0x02_u8, 0x02_u8, 0x02_u8, 0x02_u8,
    0x80_u8, 0x80_u8, 0x80_u8, 0x80_u8, 0x21_u8, 0x01_u8, 0x15_u8, 0x49_u8,
    # Offset 16: BYTE_1_LOW
    0xe7_u8, 0xa3_u8, 0x83_u8, 0x83_u8, 0x8b_u8, 0xcb_u8, 0xcb_u8, 0xcb_u8,
    0xcb_u8, 0xcb_u8, 0xcb_u8, 0xcb_u8, 0xcb_u8, 0xdb_u8, 0xcb_u8, 0xcb_u8,
    # Offset 32: BYTE_2_HIGH
    0x01_u8, 0x01_u8, 0x01_u8, 0x01_u8, 0x01_u8, 0x01_u8, 0x01_u8, 0x01_u8,
    0xe6_u8, 0xae_u8, 0xba_u8, 0xba_u8, 0x01_u8, 0x01_u8, 0x01_u8, 0x01_u8,
    # Offset 48: MASK_0F (0x0F)
    0x0f_u8, 0x0f_u8, 0x0f_u8, 0x0f_u8, 0x0f_u8, 0x0f_u8, 0x0f_u8, 0x0f_u8,
    0x0f_u8, 0x0f_u8, 0x0f_u8, 0x0f_u8, 0x0f_u8, 0x0f_u8, 0x0f_u8, 0x0f_u8,
    # Offset 64: THRESH_DF (0xDF)
    0xdf_u8, 0xdf_u8, 0xdf_u8, 0xdf_u8, 0xdf_u8, 0xdf_u8, 0xdf_u8, 0xdf_u8,
    0xdf_u8, 0xdf_u8, 0xdf_u8, 0xdf_u8, 0xdf_u8, 0xdf_u8, 0xdf_u8, 0xdf_u8,
    # Offset 80: THRESH_EF (0xEF)
    0xef_u8, 0xef_u8, 0xef_u8, 0xef_u8, 0xef_u8, 0xef_u8, 0xef_u8, 0xef_u8,
    0xef_u8, 0xef_u8, 0xef_u8, 0xef_u8, 0xef_u8, 0xef_u8, 0xef_u8, 0xef_u8,
    # Offset 96: MASK_80 (0x80)
    0x80_u8, 0x80_u8, 0x80_u8, 0x80_u8, 0x80_u8, 0x80_u8, 0x80_u8, 0x80_u8,
    0x80_u8, 0x80_u8, 0x80_u8, 0x80_u8, 0x80_u8, 0x80_u8, 0x80_u8, 0x80_u8,
    # Offset 112: INCOMPLETE_16 ([0xFF]*13, 0xEF, 0xDF, 0xBF)
    0xff_u8, 0xff_u8, 0xff_u8, 0xff_u8, 0xff_u8, 0xff_u8, 0xff_u8, 0xff_u8,
    0xff_u8, 0xff_u8, 0xff_u8, 0xff_u8, 0xff_u8, 0xef_u8, 0xdf_u8, 0xbf_u8,
  ]

  def self.valid_neon(ptr : Pointer(UInt8), len : Int32) : Bool
    full_blocks = (len // 16).to_u64
    rem = len % 16
    tail = StaticArray(UInt8, 64).new(0_u8)
    if rem > 0
      tail.to_unsafe.copy_from(ptr + (full_blocks.to_i32 * 16), rem)
    end
    has_tail = rem > 0 ? 1_u64 : 0_u64
    tail_ptr = tail.to_unsafe
    lut_ptr = LUT_NEON.to_unsafe

    err_max = 0_u32
    cur_ptr = ptr
    count = full_blocks
    has_t = has_tail

    asm("ldr q16, [$8, #0]
         ldr q17, [$8, #16]
         ldr q18, [$8, #32]
         ldr q19, [$8, #48]
         ldr q20, [$8, #64]
         ldr q21, [$8, #80]
         ldr q22, [$8, #96]
         ldr q23, [$8, #112]
         movi v1.16b, #0
         movi v2.16b, #0
         movi v3.16b, #0
         cbz $2, 4f
         1:
         ldr q0, [$1]
         add $1, $1, #16
         umaxv b4, v0.16b
         umov ${0:w}, v4.b[0]
         tbnz ${0:w}, #7, 2f
         orr v2.16b, v2.16b, v3.16b
         movi v1.16b, #0
         movi v3.16b, #0
         b 3f
         2:
         ext v4.16b, v1.16b, v0.16b, #15
         ext v5.16b, v1.16b, v0.16b, #14
         ext v6.16b, v1.16b, v0.16b, #13
         ushr v7.16b, v4.16b, #4
         tbl v7.16b, {v16.16b}, v7.16b
         and v4.16b, v4.16b, v19.16b
         tbl v4.16b, {v17.16b}, v4.16b
         and v7.16b, v7.16b, v4.16b
         ushr v4.16b, v0.16b, #4
         tbl v4.16b, {v18.16b}, v4.16b
         and v7.16b, v7.16b, v4.16b
         uqsub v5.16b, v5.16b, v20.16b
         uqsub v6.16b, v6.16b, v21.16b
         orr v5.16b, v5.16b, v6.16b
         cmtst v5.16b, v5.16b, v5.16b
         and v5.16b, v5.16b, v22.16b
         eor v7.16b, v7.16b, v5.16b
         orr v2.16b, v2.16b, v7.16b
         mov v1.16b, v0.16b
         uqsub v3.16b, v0.16b, v23.16b
         3:
         sub $2, $2, #1
         tst $2, #3
         b.ne 1b
         umaxv b4, v2.16b
         umov ${0:w}, v4.b[0]
         cbnz ${0:w}, 9f
         cbnz $2, 1b
         4:
         cbz $3, 5f
         mov $1, $7
         mov $3, #0
         mov $2, #1
         b 1b
         5:
         orr v2.16b, v2.16b, v3.16b
         9:
         umaxv b4, v2.16b
         umov ${0:w}, v4.b[0]"
            : "=&r"(err_max), "=r"(cur_ptr), "=r"(count), "=r"(has_t)
            : "1"(ptr), "2"(full_blocks), "3"(has_tail), "r"(tail_ptr), "r"(lut_ptr)
            : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
              "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
              "cc", "memory" : "volatile")

    err_max == 0_u32
  end
end
