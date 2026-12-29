# x86-64 UTF-8 kernels in SSE2/ (tiers 1–2, SSE2 and SSE41).
# Split from src/SIMD/backends/x86/UTF-8.cr by tools/x86-backend-layout.cr.
# See "Backend Directory Layout" in docs/ARCHITECTURE.md.
module SIMD::X86::UTF8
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
