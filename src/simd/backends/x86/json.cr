# Track 3 Wave 5: x86-64 SIMD JSON Stage-1 64-byte block classifiers.
#
# Implements:
# - AVX-512BW (64B/iter): single 64-byte vmovdqu8 + vpcmpeqb/vpcmpub/vpshufb/vptestmb -> k1..k5 -> kmovq
# - AVX2 (2x32B/iter): two 32-byte vmovdqu + vpcmpeqb/vpmaxub/vpshufb/vpcmpgtb -> vpmovmskb
# - SSSE3 (4x16B/iter): four 16-byte movdqu + pcmpeqb/pmaxub/pshufb/pcmpgtb -> pmovmskb
#
# Enforces Track 3 v2 redlines:
# - R4: Masks with `0x0F` immediately after every `psrlw $$4`/`vpsrlw $$4`.
# - R14: Widens `vpbroadcastb` GPR operands to `UInt32` (`0x20_u32`); declares all touched
#   Win64 callee-saved xmm/ymm/zmm registers, `"k1"`..`"k7"`, `"cc"`, `"memory"`, and `vzeroupper`.
# - R15: JSON nibble-hash LUTs have `high_nibble_lut[8..15] == 0_u8` (zero false positives for >= 0x80).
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

  # Classifies 64 bytes at `ptr` using AVX-512BW and writes the 5 bitmasks into `out`:
  #   out_masks[0] = bs_bits ('\\')
  #   out_masks[1] = quote_bits ('"')
  #   out_masks[2] = op_bits ('{', '}', '[', ']', ':', ',')
  #   out_masks[3] = ws_bits (0x20, 0x09, 0x0A, 0x0D)
  #   out_masks[4] = ctrl_bits (< 0x20)
  @[TargetFeature("+avx512f,+avx512bw,+avx512vl")]
  def self.classify_64_avx512(ptr : Pointer(UInt8), out_masks : Pointer(UInt64)) : Nil
    lut = LUT_AVX512.to_unsafe
    ctrl_limit = 0x20_u32
    asm("vmovdqu8 ($0), %zmm0
         vmovdqu8 192($1), %zmm1
         vpcmpeqb %zmm1, %zmm0, %k1
         kmovq %k1, 0($2)
         vmovdqu8 256($1), %zmm1
         vpcmpeqb %zmm1, %zmm0, %k2
         kmovq %k2, 8($2)
         vpbroadcastb $3, %zmm1
         vpcmpub $$1, %zmm1, %zmm0, %k3
         kmovq %k3, 32($2)
         vmovdqu8 0($1), %zmm2
         vmovdqu8 64($1), %zmm3
         vmovdqu8 128($1), %zmm4
         vpandq %zmm4, %zmm0, %zmm1
         vpshufb %zmm1, %zmm2, %zmm1
         vpsrlw $$4, %zmm0, %zmm5
         vpandq %zmm4, %zmm5, %zmm5
         vpshufb %zmm5, %zmm3, %zmm5
         vpandq %zmm5, %zmm1, %zmm1
         vmovdqu8 384($1), %zmm2
         vptestmb %zmm2, %zmm1, %k4
         kmovq %k4, 16($2)
         vmovdqu8 448($1), %zmm3
         vptestmb %zmm3, %zmm1, %k5
         kmovq %k5, 24($2)
         vzeroupper"
            :
: "r"(ptr), "r"(lut), "r"(out_masks), "r"(ctrl_limit)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "k1", "k2", "k3", "k4", "k5", "cc", "memory"
            : "volatile")
  end

  # Classifies 64 bytes at `ptr` (2x32B) using AVX2 and writes the 5 bitmasks into `out`.
  @[TargetFeature("+avx2")]
  def self.classify_64_avx2(ptr : Pointer(UInt8), out_masks : Pointer(UInt64)) : Nil
    lut = LUT_AVX2.to_unsafe
    asm("vmovdqu 0($1), %ymm6
         vmovdqu 32($1), %ymm7
         vmovdqu 64($1), %ymm8
         vmovdqu 96($1), %ymm9
         vmovdqu 128($1), %ymm10
         vmovdqu 160($1), %ymm11
         vmovdqu 192($1), %ymm12
         vmovdqu 224($1), %ymm13
         vpxor %ymm14, %ymm14, %ymm14

         # --- Low 32 bytes ---
         vmovdqu 0($0), %ymm0
         vpcmpeqb %ymm9, %ymm0, %ymm1
         vpmovmskb %ymm1, %eax
         movl %eax, 0($2)

         vpcmpeqb %ymm10, %ymm0, %ymm1
         vpmovmskb %ymm1, %eax
         movl %eax, 8($2)

         vpmaxub %ymm0, %ymm11, %ymm1
         vpcmpeqb %ymm11, %ymm1, %ymm1
         vpmovmskb %ymm1, %eax
         movl %eax, 32($2)

         vpand %ymm8, %ymm0, %ymm1
         vpshufb %ymm1, %ymm6, %ymm1
         vpsrlw $$4, %ymm0, %ymm2
         vpand %ymm8, %ymm2, %ymm2
         vpshufb %ymm2, %ymm7, %ymm2
         vpand %ymm2, %ymm1, %ymm1

         vpand %ymm12, %ymm1, %ymm3
         vpcmpgtb %ymm14, %ymm3, %ymm3
         vpmovmskb %ymm3, %eax
         movl %eax, 16($2)

         vpand %ymm13, %ymm1, %ymm4
         vpcmpgtb %ymm14, %ymm4, %ymm4
         vpmovmskb %ymm4, %eax
         movl %eax, 24($2)

         # --- High 32 bytes ---
         vmovdqu 32($0), %ymm0
         vpcmpeqb %ymm9, %ymm0, %ymm1
         vpmovmskb %ymm1, %eax
         movl %eax, 4($2)

         vpcmpeqb %ymm10, %ymm0, %ymm1
         vpmovmskb %ymm1, %eax
         movl %eax, 12($2)

         vpmaxub %ymm0, %ymm11, %ymm1
         vpcmpeqb %ymm11, %ymm1, %ymm1
         vpmovmskb %ymm1, %eax
         movl %eax, 36($2)

         vpand %ymm8, %ymm0, %ymm1
         vpshufb %ymm1, %ymm6, %ymm1
         vpsrlw $$4, %ymm0, %ymm2
         vpand %ymm8, %ymm2, %ymm2
         vpshufb %ymm2, %ymm7, %ymm2
         vpand %ymm2, %ymm1, %ymm1

         vpand %ymm12, %ymm1, %ymm3
         vpcmpgtb %ymm14, %ymm3, %ymm3
         vpmovmskb %ymm3, %eax
         movl %eax, 20($2)

         vpand %ymm13, %ymm1, %ymm4
         vpcmpgtb %ymm14, %ymm4, %ymm4
         vpmovmskb %ymm4, %eax
         movl %eax, 28($2)

         vzeroupper"
            :
: "r"(ptr), "r"(lut), "r"(out_masks)
            : "rax", "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory"
            : "volatile")
  end

  # Classifies 64 bytes at `ptr` (4x16B) using SSSE3 and writes the 5 bitmasks into `out`.
  @[TargetFeature("+ssse3")]
  def self.classify_64_ssse3(ptr : Pointer(UInt8), out_masks : Pointer(UInt64)) : Nil
    lut = LUT_SSSE3.to_unsafe
    out16 = out_masks.as(Pointer(UInt16))
    asm("movdqu 0($1), %xmm6
         movdqu 16($1), %xmm7
         movdqu 32($1), %xmm8
         movdqu 48($1), %xmm9
         movdqu 64($1), %xmm10
         movdqu 80($1), %xmm11
         movdqu 96($1), %xmm12
         movdqu 112($1), %xmm13
         pxor %xmm14, %xmm14

         xorq %rcx, %rcx
         1:
         movq %rcx, %rdx
         shlq $$4, %rdx
         movdqu ($0, %rdx), %xmm0

         movdqa %xmm0, %xmm1
         pcmpeqb %xmm9, %xmm1
         pmovmskb %xmm1, %eax
         movw %ax, 0($2, %rcx, 2)

         movdqa %xmm0, %xmm1
         pcmpeqb %xmm10, %xmm1
         pmovmskb %xmm1, %eax
         movw %ax, 8($2, %rcx, 2)

         movdqa %xmm11, %xmm1
         pmaxub %xmm0, %xmm1
         pcmpeqb %xmm11, %xmm1
         pmovmskb %xmm1, %eax
         movw %ax, 32($2, %rcx, 2)

         movdqa %xmm0, %xmm1
         pand %xmm8, %xmm1
         movdqa %xmm6, %xmm2
         pshufb %xmm1, %xmm2

         movdqa %xmm0, %xmm3
         psrlw $$4, %xmm3
         pand %xmm8, %xmm3
         movdqa %xmm7, %xmm4
         pshufb %xmm3, %xmm4

         pand %xmm4, %xmm2

         movdqa %xmm2, %xmm3
         pand %xmm12, %xmm3
         pcmpgtb %xmm14, %xmm3
         pmovmskb %xmm3, %eax
         movw %ax, 16($2, %rcx, 2)

         movdqa %xmm2, %xmm4
         pand %xmm13, %xmm4
         pcmpgtb %xmm14, %xmm4
         pmovmskb %xmm4, %eax
         movw %ax, 24($2, %rcx, 2)

         incq %rcx
         cmpq $$4, %rcx
         jl 1b"
            :
: "r"(ptr), "r"(lut), "r"(out16)
            : "rax", "rcx", "rdx",
              "xmm0", "xmm1", "xmm2", "xmm3", "xmm4",
              "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14",
              "cc", "memory"
            : "volatile")
  end
end
