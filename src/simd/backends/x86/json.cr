# x86-64 SIMD JSON stage-1 classifiers for 64-byte blocks, one kernel per ISA:
# - AVX-512BW (64B/iter): one 64-byte vmovdqu8 + vpcmpeqb/vpcmpub/vpshufb/vptestmb -> k1..k5 -> kmovq
# - AVX2 (2x32B/iter): two 32-byte vmovdqu + vpcmpeqb/vpmaxub/vpshufb/vpcmpgtb -> vpmovmskb
# - SSSE3 (4x16B/iter): four 16-byte movdqu + pcmpeqb/pmaxub/pshufb/pcmpgtb -> pmovmskb
#
# - Every `psrlw $$4`/`vpsrlw $$4` is followed directly by a `0x0F` mask.
# - `vpbroadcastb` GPR operands are widened to `UInt32` (`0x20_u32`). Each asm block declares
#   the xmm/ymm/zmm registers it touches (Win64-safe), `"cc"` and `"memory"`; the AVX-512
#   block also declares `"k1"`..`"k5"`. The AVX2 and AVX-512 blocks run `vzeroupper`.
# - The nibble-hash LUTs have `high_nibble_lut[8..15] == 0_u8`, so no byte >= 0x80 matches
#   a nibble-hash class.
module SIMD::X86::JSON
  private macro build_json_lut_block(lanes)
    {% lo_lut = [0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0x0a, 0x10, 0x04, 0x12, 0x00, 0x00] %}
    {% hi_lut = [0x02, 0x00, 0x05, 0x08, 0x00, 0x10, 0x00, 0x10, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00] %}
    {% vec_bytes = lanes * 16 %}
    StaticArray[
      # Offset 0 * vec_bytes: JSON_LO_NIBBLE_LUT
      {% for _ in 0...lanes %}{% for v in lo_lut %}{{v}}_u8, {% end %}{% end %}
      # Offset 1 * vec_bytes: JSON_HI_NIBBLE_LUT
      {% for _ in 0...lanes %}{% for v in hi_lut %}{{v}}_u8, {% end %}{% end %}
      # Offset 2 * vec_bytes: MASK_0F (0x0F)
      {% for _ in 0...vec_bytes %}0x0f_u8, {% end %}
      # Offset 3 * vec_bytes: CONST_BS (0x5C '\\')
      {% for _ in 0...vec_bytes %}0x5c_u8, {% end %}
      # Offset 4 * vec_bytes: CONST_QUOTE (0x22 '"')
      {% for _ in 0...vec_bytes %}0x22_u8, {% end %}
      # Offset 5 * vec_bytes: CONST_1F (0x1F)
      {% for _ in 0...vec_bytes %}0x1f_u8, {% end %}
      # Offset 6 * vec_bytes: CONST_1C (0x1C op mask)
      {% for _ in 0...vec_bytes %}0x1c_u8, {% end %}
      # Offset 7 * vec_bytes: CONST_03 (0x03 ws mask)
      {% for _ in 0...vec_bytes %}0x03_u8, {% end %}
    ]
  end

  private LUT_SSSE3  = build_json_lut_block(1)
  private LUT_AVX2   = build_json_lut_block(2)
  private LUT_AVX512 = build_json_lut_block(4)
end
