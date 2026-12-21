# x86-64 utf8 kernels for the avx2 tier, originally split from
# backends/x86/utf8.cr by tools/x86_backend_layout.cr (see
# docs/ARCHITECTURE.md, "Backend Directory Layout").
module SIMD::X86::UTF8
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
