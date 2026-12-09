# x86-64 SIMD UTF-8 validation (Keiser-Lemire 3-table algorithm), one kernel per ISA:
# - AVX-512BW (64B/iter): valignd $12 + vpalignr + vpshufb + vpcmpgtb/vmovdqu8{%k1}{z}
# - AVX2 (32B/iter): vperm2i128 $0x21 + vpalignr + vpshufb + vpcmpgtb
# - SSSE3 (16B/iter): palignr + pshufb + pcmpgtb
#
# - The AVX2 cross-lane shift is, in AT&T operand order,
#   `vperm2i128 $$0x21, %ymm_curr, %ymm_prev, %ymm_tmp`.
# - AVX-512BW computes `must23` with `vpcmpgtb %zmm_zero, %zmm_is34, %k1` then
#   `vmovdqu8 %zmm_0x80, %zmm_must23{%k1}{z}`.
# - Every `psrlw $$4`/`vpsrlw $$4` is followed by a `0x0F` mask (`pand`/`vpand`/`vpandq`).
# - Each asm block lists the xmm/ymm/zmm/k1 registers it touches as clobbers (Win64-safe); the
#   AVX2 and AVX-512 blocks run `vzeroupper` on both the normal and the early-exit path.
# - The LUTs are module-level compile-time `StaticArray` constants; nothing is heap-allocated.
# - Nothing is read past `len`: a tail shorter than `VEC_BYTES` is copied into a
#   zero-initialized 64-byte stack buffer.
module SIMD::X86::UTF8
  private BYTE_1_HIGH = StaticArray[
    0x02_u8, 0x02_u8, 0x02_u8, 0x02_u8, 0x02_u8, 0x02_u8, 0x02_u8, 0x02_u8,
    0x80_u8, 0x80_u8, 0x80_u8, 0x80_u8, 0x21_u8, 0x01_u8, 0x15_u8, 0x49_u8,
  ]

  private BYTE_1_LOW = StaticArray[
    0xe7_u8, 0xa3_u8, 0x83_u8, 0x83_u8, 0x8b_u8, 0xcb_u8, 0xcb_u8, 0xcb_u8,
    0xcb_u8, 0xcb_u8, 0xcb_u8, 0xcb_u8, 0xcb_u8, 0xdb_u8, 0xcb_u8, 0xcb_u8,
  ]

  private BYTE_2_HIGH = StaticArray[
    0x01_u8, 0x01_u8, 0x01_u8, 0x01_u8, 0x01_u8, 0x01_u8, 0x01_u8, 0x01_u8,
    0xe6_u8, 0xae_u8, 0xba_u8, 0xba_u8, 0x01_u8, 0x01_u8, 0x01_u8, 0x01_u8,
  ]

  private macro build_lut_block(lanes)
    {% b1h = [0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x80, 0x80, 0x80, 0x80, 0x21, 0x01, 0x15, 0x49] %}
    {% b1l = [0xe7, 0xa3, 0x83, 0x83, 0x8b, 0xcb, 0xcb, 0xcb, 0xcb, 0xcb, 0xcb, 0xcb, 0xcb, 0xdb, 0xcb, 0xcb] %}
    {% b2h = [0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0xe6, 0xae, 0xba, 0xba, 0x01, 0x01, 0x01, 0x01] %}
    {% vec_bytes = lanes * 16 %}
    StaticArray[
      # Offset 0 * vec_bytes: BYTE_1_HIGH
      {% for _ in 0...lanes %}{% for v in b1h %}{{v}}_u8, {% end %}{% end %}
      # Offset 1 * vec_bytes: BYTE_1_LOW
      {% for _ in 0...lanes %}{% for v in b1l %}{{v}}_u8, {% end %}{% end %}
      # Offset 2 * vec_bytes: BYTE_2_HIGH
      {% for _ in 0...lanes %}{% for v in b2h %}{{v}}_u8, {% end %}{% end %}
      # Offset 3 * vec_bytes: MASK_0F (0x0F)
      {% for _ in 0...vec_bytes %}0x0f_u8, {% end %}
      # Offset 4 * vec_bytes: THRESH_DF (0xDF)
      {% for _ in 0...vec_bytes %}0xdf_u8, {% end %}
      # Offset 5 * vec_bytes: THRESH_EF (0xEF)
      {% for _ in 0...vec_bytes %}0xef_u8, {% end %}
      # Offset 6 * vec_bytes: MASK_80 (0x80)
      {% for _ in 0...vec_bytes %}0x80_u8, {% end %}
      # Offset 7 * vec_bytes: INCOMPLETE_THRESHOLDS ([0xFF]*(vec_bytes-3), 0xEF, 0xDF, 0xBF)
      {% for _ in 0...(vec_bytes - 3) %}0xff_u8, {% end %}0xef_u8, 0xdf_u8, 0xbf_u8,
    ]
  end

  private LUT_SSSE3  = build_lut_block(1)
  private LUT_AVX2   = build_lut_block(2)
  private LUT_AVX512 = build_lut_block(4)
end
