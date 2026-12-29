# :nodoc:
module SIMD::X86::SSSE3
  @[TargetFeature("+ssse3")]
  def self.lookup16_zero(dst : Bytes, table : Bytes, indices : Bytes) : Nil
    dest, lookup, source = dst.to_unsafe, table.to_unsafe, indices.to_unsafe
    processed = 0_u64
    limit = indices.size.to_u64 & ~15_u64
    asm("xorq $0, $0
         testq $4, $4
         jz 2f
         movdqu ($2), %xmm0
         pcmpeqb %xmm3, %xmm3
         psrlw $$12, %xmm3
         packuswb %xmm3, %xmm3
         pxor %xmm4, %xmm4
       1:
         movdqu ($3, $0), %xmm1
         movdqa %xmm3, %xmm2
         pandn %xmm1, %xmm2
         pcmpeqb %xmm4, %xmm2
         movdqa %xmm0, %xmm5
         pshufb %xmm1, %xmm5
         pand %xmm2, %xmm5
         movdqu %xmm5, ($1, $0)
         addq $$16, $0
         cmpq $4, $0
         jb 1b
       2:"
            : "=&r"(processed)
            : "r"(dest), "r"(lookup), "r"(source), "r"(limit)
            : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "memory", "cc" : "volatile")
    i = processed.to_i
    while i < indices.size
      index = indices[i]
      dst[i] = index < 16 ? table[index] : 0_u8
      i += 1
    end
  end
end

module SIMD::X86::AVX2
  @[TargetFeature("+avx2")]
  def self.lookup16_zero(dst : Bytes, table : Bytes, indices : Bytes) : Nil
    dest, lookup, source = dst.to_unsafe, table.to_unsafe, indices.to_unsafe
    processed = 0_u64
    limit = indices.size.to_u64 & ~31_u64
    # Both 128-bit halves receive the same table. The valid-index mask corrects
    # PSHUFB's low-nibble wrapping for 16..127, not just its high-bit zeroing.
    asm("xorq $0, $0
         testq $4, $4
         jz 2f
         vbroadcasti128 ($2), %ymm0
         vpcmpeqb %ymm3, %ymm3, %ymm3
         vpsrlw $$12, %ymm3, %ymm3
         vpackuswb %ymm3, %ymm3, %ymm3
         vpxor %ymm4, %ymm4, %ymm4
       1:
         vmovdqu ($3, $0), %ymm1
         vpandn %ymm1, %ymm3, %ymm2
         vpcmpeqb %ymm4, %ymm2, %ymm2
         vpshufb %ymm1, %ymm0, %ymm5
         vpand %ymm2, %ymm5, %ymm5
         vmovdqu %ymm5, ($1, $0)
         addq $$32, $0
         cmpq $4, $0
         jb 1b
       2:
         vzeroupper"
            : "=&r"(processed)
            : "r"(dest), "r"(lookup), "r"(source), "r"(limit)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "memory", "cc" : "volatile")
    SIMD::X86.finish_win64_avx
    i = processed.to_i
    while i < indices.size
      index = indices[i]
      dst[i] = index < 16 ? table[index] : 0_u8
      i += 1
    end
  end
end
