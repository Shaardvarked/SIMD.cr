# Track 3 Wave 5: AArch64 NEON JSON Stage-1 64-byte block classifier.
#
# Processes 4x16 bytes per block using:
# - cmeq for '\\' and '"'
# - cmhi for unsigned `< 0x20` control characters
# - tbl nibble-hash (`JSON_LO_NIBBLE_LUT` & `JSON_HI_NIBBLE_LUT`, R15) + cmtst for op/ws
# - 3-level `addp` with `{1, 2, 4, 8, 16, 32, 64, 128}` bitmask to extract each 64-bit mask.
#
# Enforces Track 3 v2 redlines:
# - R14: Strictly uses AAPCS64 caller-saved vector registers `v0`-`v7` and `v16`-`v31`
#   (never touches callee-saved `v8`-`v15`), and all LUTs are compile-time StaticArray constants.
# - R15: JSON nibble-hash LUTs have `high_nibble_lut[8..15] == 0_u8`.
module SIMD::ARM::NEONJSON
  private LUT_NEON = StaticArray[
    # Offset 0: JSON_LO_NIBBLE_LUT
    0x01_u8, 0x00_u8, 0x00_u8, 0x00_u8, 0x00_u8, 0x00_u8, 0x00_u8, 0x00_u8,
    0x00_u8, 0x02_u8, 0x0a_u8, 0x10_u8, 0x04_u8, 0x12_u8, 0x00_u8, 0x00_u8,
    # Offset 16: JSON_HI_NIBBLE_LUT
    0x02_u8, 0x00_u8, 0x05_u8, 0x08_u8, 0x00_u8, 0x10_u8, 0x00_u8, 0x10_u8,
    0x00_u8, 0x00_u8, 0x00_u8, 0x00_u8, 0x00_u8, 0x00_u8, 0x00_u8, 0x00_u8,
    # Offset 32: BIT_MASK ({1, 2, 4, 8, 16, 32, 64, 128} x 2)
    0x01_u8, 0x02_u8, 0x04_u8, 0x08_u8, 0x10_u8, 0x20_u8, 0x40_u8, 0x80_u8,
    0x01_u8, 0x02_u8, 0x04_u8, 0x08_u8, 0x10_u8, 0x20_u8, 0x40_u8, 0x80_u8,
  ]

  # Classifies 64 bytes at `ptr` (4x16B) using NEON and writes the 5 bitmasks into `out`:
  #   out_masks[0] = bs_bits ('\\')
  #   out_masks[1] = quote_bits ('"')
  #   out_masks[2] = op_bits ('{', '}', '[', ']', ':', ',')
  #   out_masks[3] = ws_bits (0x20, 0x09, 0x0A, 0x0D)
  #   out_masks[4] = ctrl_bits (< 0x20)
  def self.classify_64_neon(ptr : Pointer(UInt8), out_masks : Pointer(UInt64)) : Nil
    lut = LUT_NEON.to_unsafe
    asm("ldp q0, q1, [$0]
         ldp q2, q3, [$0, #32]
         ldp q16, q17, [$1]
         ldr q18, [$1, #32]

         # 1. Backslash ('\\' = 0x5C)
         movi v19.16b, #0x5c
         cmeq v4.16b, v0.16b, v19.16b
         cmeq v5.16b, v1.16b, v19.16b
         cmeq v6.16b, v2.16b, v19.16b
         cmeq v7.16b, v3.16b, v19.16b
         and v4.16b, v4.16b, v18.16b
         and v5.16b, v5.16b, v18.16b
         and v6.16b, v6.16b, v18.16b
         and v7.16b, v7.16b, v18.16b
         addp v4.16b, v4.16b, v5.16b
         addp v6.16b, v6.16b, v7.16b
         addp v4.16b, v4.16b, v6.16b
         addp v4.16b, v4.16b, v4.16b
         str d4, [$2]

         # 2. Quote ('\"' = 0x22)
         movi v19.16b, #0x22
         cmeq v4.16b, v0.16b, v19.16b
         cmeq v5.16b, v1.16b, v19.16b
         cmeq v6.16b, v2.16b, v19.16b
         cmeq v7.16b, v3.16b, v19.16b
         and v4.16b, v4.16b, v18.16b
         and v5.16b, v5.16b, v18.16b
         and v6.16b, v6.16b, v18.16b
         and v7.16b, v7.16b, v18.16b
         addp v4.16b, v4.16b, v5.16b
         addp v6.16b, v6.16b, v7.16b
         addp v4.16b, v4.16b, v6.16b
         addp v4.16b, v4.16b, v4.16b
         str d4, [$2, #8]

         # 3. Control chars (< 0x20 unsigned: 0x20 > byte)
         movi v19.16b, #0x20
         cmhi v4.16b, v19.16b, v0.16b
         cmhi v5.16b, v19.16b, v1.16b
         cmhi v6.16b, v19.16b, v2.16b
         cmhi v7.16b, v19.16b, v3.16b
         and v4.16b, v4.16b, v18.16b
         and v5.16b, v5.16b, v18.16b
         and v6.16b, v6.16b, v18.16b
         and v7.16b, v7.16b, v18.16b
         addp v4.16b, v4.16b, v5.16b
         addp v6.16b, v6.16b, v7.16b
         addp v4.16b, v4.16b, v6.16b
         addp v4.16b, v4.16b, v4.16b
         str d4, [$2, #32]

         # 4. Nibble-hash cls = LUT_LO[b & 0x0F] & LUT_HI[b >> 4] into v20..v23
         movi v19.16b, #0x0f
         and v20.16b, v0.16b, v19.16b
         tbl v20.16b, {v16.16b}, v20.16b
         ushr v24.16b, v0.16b, #4
         tbl v24.16b, {v17.16b}, v24.16b
         and v20.16b, v20.16b, v24.16b

         and v21.16b, v1.16b, v19.16b
         tbl v21.16b, {v16.16b}, v21.16b
         ushr v24.16b, v1.16b, #4
         tbl v24.16b, {v17.16b}, v24.16b
         and v21.16b, v21.16b, v24.16b

         and v22.16b, v2.16b, v19.16b
         tbl v22.16b, {v16.16b}, v22.16b
         ushr v24.16b, v2.16b, #4
         tbl v24.16b, {v17.16b}, v24.16b
         and v22.16b, v22.16b, v24.16b

         and v23.16b, v3.16b, v19.16b
         tbl v23.16b, {v16.16b}, v23.16b
         ushr v24.16b, v3.16b, #4
         tbl v24.16b, {v17.16b}, v24.16b
         and v23.16b, v23.16b, v24.16b

         # 5. Structural operators: (cls & 0x1C) != 0
         movi v19.16b, #0x1c
         cmtst v4.16b, v20.16b, v19.16b
         cmtst v5.16b, v21.16b, v19.16b
         cmtst v6.16b, v22.16b, v19.16b
         cmtst v7.16b, v23.16b, v19.16b
         and v4.16b, v4.16b, v18.16b
         and v5.16b, v5.16b, v18.16b
         and v6.16b, v6.16b, v18.16b
         and v7.16b, v7.16b, v18.16b
         addp v4.16b, v4.16b, v5.16b
         addp v6.16b, v6.16b, v7.16b
         addp v4.16b, v4.16b, v6.16b
         addp v4.16b, v4.16b, v4.16b
         str d4, [$2, #16]

         # 6. Whitespace: (cls & 0x03) != 0
         movi v19.16b, #0x03
         cmtst v4.16b, v20.16b, v19.16b
         cmtst v5.16b, v21.16b, v19.16b
         cmtst v6.16b, v22.16b, v19.16b
         cmtst v7.16b, v23.16b, v19.16b
         and v4.16b, v4.16b, v18.16b
         and v5.16b, v5.16b, v18.16b
         and v6.16b, v6.16b, v18.16b
         and v7.16b, v7.16b, v18.16b
         addp v4.16b, v4.16b, v5.16b
         addp v6.16b, v6.16b, v7.16b
         addp v4.16b, v4.16b, v6.16b
         addp v4.16b, v4.16b, v4.16b
         str d4, [$2, #24]"
            :
: "r"(ptr), "r"(lut), "r"(out_masks)
            : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
              "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24",
              "memory"
            : "volatile")
  end
end
