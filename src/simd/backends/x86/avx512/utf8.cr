# x86-64 utf8 kernels for the avx512 tier, originally split from
# backends/x86/utf8.cr by tools/x86_backend_layout.cr (see
# docs/ARCHITECTURE.md, "Backend Directory Layout").
module SIMD::X86::UTF8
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
