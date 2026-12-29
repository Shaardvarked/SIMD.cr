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
# - Each asm block lists the xmm/ymm/zmm/k1 registers it touches as clobbers.
#   AVX2 and AVX-512 blocks run `vzeroupper` on both the normal and the early-exit path.
# - The LUTs are module-level compile-time `StaticArray` constants; nothing is heap-allocated.
# - Nothing is read past `len`: a tail shorter than `VEC_BYTES` is copied into a
#   zero-initialized 64-byte stack buffer.
module SIMD::X86::OldUTF8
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

# x86-64 UTF-8 kernels in SSE2/ (tiers 1–2, SSE2 and SSE41).
# Split from src/SIMD/backends/x86/UTF-8.cr by tools/x86-backend-layout.cr.
# See "Backend Directory Layout" in docs/ARCHITECTURE.md.
module SIMD::X86::OldUTF8
  @[TargetFeature("+ssse3")]
  def self.valid_ssse3(ptr : Pointer(UInt8), len : Int32) : Bool
    full_blocks = (len // 16).to_u64
    rem = len % 16
    tail = StaticArray(UInt8, 64).new(0_u8)
    if rem > 0
      tail.to_unsafe.copy_from(ptr + (full_blocks.to_i32 * 16), rem)
    end
    has_tail = rem > 0 ? 1_u64 : 0_u64
    tail_ptr = tail.to_unsafe
    lut_ptr = LUT_SSSE3.to_unsafe

    ok = 0_u32
    tmp_mask = 0_u32
    cur_ptr = ptr
    count = full_blocks
    has_t = has_tail

    asm("movdqu 0($9), %xmm8
         movdqu 16($9), %xmm9
         movdqu 32($9), %xmm10
         movdqu 48($9), %xmm11
         movdqu 64($9), %xmm12
         movdqu 80($9), %xmm13
         movdqu 96($9), %xmm14
         movdqu 112($9), %xmm15
         pxor %xmm1, %xmm1
         pxor %xmm2, %xmm2
         pxor %xmm3, %xmm3
         testq $3, $3
         jz 4f
         1:
         movdqu ($2), %xmm0
         addq $$16, $2
         pmovmskb %xmm0, $1
         testl $1, $1
         jnz 2f
         por %xmm3, %xmm2
         pxor %xmm1, %xmm1
         pxor %xmm3, %xmm3
         jmp 3f
         2:
         movdqa %xmm0, %xmm4
         palignr $$15, %xmm1, %xmm4
         movdqa %xmm0, %xmm5
         palignr $$14, %xmm1, %xmm5
         movdqa %xmm0, %xmm6
         palignr $$13, %xmm1, %xmm6
         movdqa %xmm4, %xmm7
         psrlw $$4, %xmm7
         pand %xmm11, %xmm7
         movdqa %xmm8, %xmm1
         pshufb %xmm7, %xmm1
         pand %xmm11, %xmm4
         movdqa %xmm9, %xmm7
         pshufb %xmm4, %xmm7
         pand %xmm7, %xmm1
         movdqa %xmm0, %xmm4
         psrlw $$4, %xmm4
         pand %xmm11, %xmm4
         movdqa %xmm10, %xmm7
         pshufb %xmm4, %xmm7
         pand %xmm7, %xmm1
         psubusb %xmm12, %xmm5
         psubusb %xmm13, %xmm6
         por %xmm6, %xmm5
         pxor %xmm6, %xmm6
         pcmpgtb %xmm6, %xmm5
         pand %xmm14, %xmm5
         pxor %xmm5, %xmm1
         por %xmm1, %xmm2
         movdqa %xmm0, %xmm1
         movdqa %xmm0, %xmm3
         psubusb %xmm15, %xmm3
         3:
         decq $3
         testq $$3, $3
         jnz 1b
         pxor %xmm4, %xmm4
         pcmpeqb %xmm2, %xmm4
         pmovmskb %xmm4, $1
         cmpl $$0xFFFF, $1
         jne 9f
         testq $3, $3
         jnz 1b
         4:
         testq $4, $4
         jz 5f
         movq $8, $2
         xorq $4, $4
         movq $$1, $3
         jmp 1b
         5:
         por %xmm3, %xmm2
         9:
         pxor %xmm4, %xmm4
         pcmpeqb %xmm2, %xmm4
         pmovmskb %xmm4, $1
         xorl $0, $0
         cmpl $$0xFFFF, $1
         jne 10f
         movl $$1, $0
         10:"
            : "=&r"(ok), "=&r"(tmp_mask), "=r"(cur_ptr), "=r"(count), "=r"(has_t)
            : "2"(ptr), "3"(full_blocks), "4"(has_tail), "r"(tail_ptr), "r"(lut_ptr)
            : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7",
              "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15",
              "cc", "memory" : "volatile")

    ok != 0_u32
  end
end

# x86-64 UTF-8 kernels in AVX2/.
# Split from src/SIMD/backends/x86/UTF-8.cr by tools/x86-backend-layout.cr.
# See "Backend Directory Layout" in docs/ARCHITECTURE.md.
module SIMD::X86::OldUTF8
  @[TargetFeature("+avx2")]
  def self.valid_avx2(ptr : Pointer(UInt8), len : Int32) : Bool
    full_blocks = (len // 32).to_u64
    rem = len % 32
    tail = StaticArray(UInt8, 64).new(0_u8)
    if rem > 0
      tail.to_unsafe.copy_from(ptr + (full_blocks.to_i32 * 32), rem)
    end
    has_tail = rem > 0 ? 1_u64 : 0_u64
    tail_ptr = tail.to_unsafe
    lut_ptr = LUT_AVX2.to_unsafe

    ok = 0_u32
    tmp_mask = 0_u32
    cur_ptr = ptr
    count = full_blocks
    has_t = has_tail

    asm("vmovdqu 0($9), %ymm8
         vmovdqu 32($9), %ymm9
         vmovdqu 64($9), %ymm10
         vmovdqu 96($9), %ymm11
         vmovdqu 128($9), %ymm12
         vmovdqu 160($9), %ymm13
         vmovdqu 192($9), %ymm14
         vmovdqu 224($9), %ymm15
         vpxor %ymm1, %ymm1, %ymm1
         vpxor %ymm2, %ymm2, %ymm2
         vpxor %ymm3, %ymm3, %ymm3
         testq $3, $3
         jz 4f
         1:
         vmovdqu ($2), %ymm0
         addq $$32, $2
         vpmovmskb %ymm0, $1
         testl $1, $1
         jnz 2f
         vpor %ymm3, %ymm2, %ymm2
         vpxor %ymm1, %ymm1, %ymm1
         vpxor %ymm3, %ymm3, %ymm3
         jmp 3f
         2:
         vperm2i128 $$0x21, %ymm0, %ymm1, %ymm4
         vpalignr $$15, %ymm4, %ymm0, %ymm5
         vpalignr $$14, %ymm4, %ymm0, %ymm6
         vpalignr $$13, %ymm4, %ymm0, %ymm7
         vpsrlw $$4, %ymm5, %ymm4
         vpand %ymm11, %ymm4, %ymm4
         vpshufb %ymm4, %ymm8, %ymm4
         vpand %ymm11, %ymm5, %ymm5
         vpshufb %ymm5, %ymm9, %ymm5
         vpand %ymm5, %ymm4, %ymm4
         vpsrlw $$4, %ymm0, %ymm5
         vpand %ymm11, %ymm5, %ymm5
         vpshufb %ymm5, %ymm10, %ymm5
         vpand %ymm5, %ymm4, %ymm4
         vpsubusb %ymm12, %ymm6, %ymm6
         vpsubusb %ymm13, %ymm7, %ymm7
         vpor %ymm7, %ymm6, %ymm6
         vpxor %ymm7, %ymm7, %ymm7
         vpcmpgtb %ymm7, %ymm6, %ymm6
         vpand %ymm14, %ymm6, %ymm6
         vpxor %ymm6, %ymm4, %ymm4
         vpor %ymm4, %ymm2, %ymm2
         vmovdqa %ymm0, %ymm1
         vpsubusb %ymm15, %ymm0, %ymm3
         3:
         decq $3
         testq $$3, $3
         jnz 1b
         vptest %ymm2, %ymm2
         jnz 9f
         testq $3, $3
         jnz 1b
         4:
         testq $4, $4
         jz 5f
         movq $8, $2
         xorq $4, $4
         movq $$1, $3
         jmp 1b
         5:
         vpor %ymm3, %ymm2, %ymm2
         9:
         xorl $0, $0
         vptest %ymm2, %ymm2
         jnz 10f
         movl $$1, $0
         10:
         vzeroupper"
            : "=&r"(ok), "=&r"(tmp_mask), "=r"(cur_ptr), "=r"(count), "=r"(has_t)
            : "2"(ptr), "3"(full_blocks), "4"(has_tail), "r"(tail_ptr), "r"(lut_ptr)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx

    ok != 0_u32
  end
end

# x86-64 UTF-8 kernels in AVX-512/.
# Split from src/SIMD/backends/x86/UTF-8.cr by tools/x86-backend-layout.cr.
# See "Backend Directory Layout" in docs/ARCHITECTURE.md.
module SIMD::X86::OldUTF8
  @[TargetFeature("+avx512f,+avx512bw,+avx512vl")]
  def self.valid_avx512(ptr : Pointer(UInt8), len : Int32) : Bool
    full_blocks = (len // 64).to_u64
    rem = len % 64
    tail = StaticArray(UInt8, 64).new(0_u8)
    if rem > 0
      tail.to_unsafe.copy_from(ptr + (full_blocks.to_i32 * 64), rem)
    end
    has_tail = rem > 0 ? 1_u64 : 0_u64
    tail_ptr = tail.to_unsafe
    lut_ptr = LUT_AVX512.to_unsafe

    ok = 0_u32
    tmp_mask = 0_u64
    cur_ptr = ptr
    count = full_blocks
    has_t = has_tail

    asm("vmovdqu8 0($9), %zmm8
         vmovdqu8 64($9), %zmm9
         vmovdqu8 128($9), %zmm10
         vmovdqu8 192($9), %zmm11
         vmovdqu8 256($9), %zmm12
         vmovdqu8 320($9), %zmm13
         vmovdqu8 384($9), %zmm14
         vmovdqu8 448($9), %zmm15
         vpxorq %zmm1, %zmm1, %zmm1
         vpxorq %zmm2, %zmm2, %zmm2
         vpxorq %zmm3, %zmm3, %zmm3
         testq $3, $3
         jz 4f
         1:
         vmovdqu8 ($2), %zmm0
         addq $$64, $2
         vpmovb2m %zmm0, %k1
         kmovq %k1, $1
         testq $1, $1
         jnz 2f
         vporq %zmm3, %zmm2, %zmm2
         vpxorq %zmm1, %zmm1, %zmm1
         vpxorq %zmm3, %zmm3, %zmm3
         jmp 3f
         2:
         valignd $$12, %zmm1, %zmm0, %zmm4
         vpalignr $$15, %zmm4, %zmm0, %zmm5
         vpalignr $$14, %zmm4, %zmm0, %zmm6
         vpalignr $$13, %zmm4, %zmm0, %zmm7
         vpsrlw $$4, %zmm5, %zmm4
         vpandq %zmm11, %zmm4, %zmm4
         vpshufb %zmm4, %zmm8, %zmm4
         vpandq %zmm11, %zmm5, %zmm5
         vpshufb %zmm5, %zmm9, %zmm5
         vpandq %zmm5, %zmm4, %zmm4
         vpsrlw $$4, %zmm0, %zmm5
         vpandq %zmm11, %zmm5, %zmm5
         vpshufb %zmm5, %zmm10, %zmm5
         vpandq %zmm5, %zmm4, %zmm4
         vpsubusb %zmm12, %zmm6, %zmm6
         vpsubusb %zmm13, %zmm7, %zmm7
         vporq %zmm7, %zmm6, %zmm6
         vpxorq %zmm7, %zmm7, %zmm7
         vpcmpgtb %zmm7, %zmm6, %k1
         vmovdqu8 %zmm14, %zmm6{%k1}{z}
         vpxorq %zmm6, %zmm4, %zmm4
         vporq %zmm4, %zmm2, %zmm2
         vmovdqa64 %zmm0, %zmm1
         vpsubusb %zmm15, %zmm0, %zmm3
         3:
         decq $3
         testq $$3, $3
         jnz 1b
         vpxorq %zmm4, %zmm4, %zmm4
         vpcmpeqb %zmm4, %zmm2, %k1
         kmovq %k1, $1
         cmpq $$-1, $1
         jne 9f
         testq $3, $3
         jnz 1b
         4:
         testq $4, $4
         jz 5f
         movq $8, $2
         xorq $4, $4
         movq $$1, $3
         jmp 1b
         5:
         vporq %zmm3, %zmm2, %zmm2
         9:
         vpxorq %zmm4, %zmm4, %zmm4
         vpcmpeqb %zmm4, %zmm2, %k1
         kmovq %k1, $1
         xorl $0, $0
         cmpq $$-1, $1
         jne 10f
         movl $$1, $0
         10:
         vzeroupper"
            : "=&r"(ok), "=&r"(tmp_mask), "=r"(cur_ptr), "=r"(count), "=r"(has_t)
            : "2"(ptr), "3"(full_blocks), "4"(has_tail), "r"(tail_ptr), "r"(lut_ptr)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "k1", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx

    ok != 0_u32
  end
end
