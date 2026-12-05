module SIMD::X86::SSE2
  def self.bit_not_bytes(dst : Pointer(UInt8), src : Pointer(UInt8), bytes : Int64) : Nil
    stop = bytes & ~15_i64
    done = 0_i64
    asm("xorq $0, $0
         testq $3, $3
         jz 2f
         pcmpeqd %xmm1, %xmm1
         1:
         movdqu ($2,$0), %xmm0
         pxor %xmm1, %xmm0
         movdqu %xmm0, ($1,$0)
         addq $$16, $0
         cmpq $3, $0
         jb 1b
         2:"
            : "=&r"(done) : "r"(dst), "r"(src), "r"(stop)
            : "xmm0", "xmm1", "cc", "memory" : "volatile")
    while done < bytes
      dst[done] = ~src[done]
      done += 1
    end
  end

  def self.bit_andnot_bytes(dst : Pointer(UInt8), a : Pointer(UInt8), b : Pointer(UInt8), bytes : Int64) : Nil
    stop = bytes & ~15_i64
    done = 0_i64
    asm("xorq $0, $0
         testq $4, $4
         jz 2f
         1:
         movdqu ($2,$0), %xmm0
         movdqu ($3,$0), %xmm1
         pandn %xmm0, %xmm1
         movdqu %xmm1, ($1,$0)
         addq $$16, $0
         cmpq $4, $0
         jb 1b
         2:"
            : "=&r"(done) : "r"(dst), "r"(a), "r"(b), "r"(stop)
            : "xmm0", "xmm1", "cc", "memory" : "volatile")
    while done < bytes
      dst[done] = a[done] & ~b[done]
      done += 1
    end
  end
end

module SIMD::X86::AVX2
  @[TargetFeature("+avx2")]
  def self.bit_not_bytes(dst : Pointer(UInt8), src : Pointer(UInt8), bytes : Int64) : Nil
    stop = bytes & ~31_i64
    done = 0_i64
    asm("xorq $0, $0
         testq $3, $3
         jz 2f
         vpcmpeqd %ymm1, %ymm1, %ymm1
         1:
         vmovdqu ($2,$0), %ymm0
         vpxor %ymm1, %ymm0, %ymm0
         vmovdqu %ymm0, ($1,$0)
         addq $$32, $0
         cmpq $3, $0
         jb 1b
         2:
         vzeroupper"
            : "=&r"(done) : "r"(dst), "r"(src), "r"(stop)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    while done < bytes
      dst[done] = ~src[done]
      done += 1
    end
  end

  @[TargetFeature("+avx2")]
  def self.bit_andnot_bytes(dst : Pointer(UInt8), a : Pointer(UInt8), b : Pointer(UInt8), bytes : Int64) : Nil
    stop = bytes & ~31_i64
    done = 0_i64
    asm("xorq $0, $0
         testq $4, $4
         jz 2f
         1:
         vmovdqu ($2,$0), %ymm0
         vmovdqu ($3,$0), %ymm1
         vpandn %ymm0, %ymm1, %ymm0
         vmovdqu %ymm0, ($1,$0)
         addq $$32, $0
         cmpq $4, $0
         jb 1b
         2:
         vzeroupper"
            : "=&r"(done) : "r"(dst), "r"(a), "r"(b), "r"(stop)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    while done < bytes
      dst[done] = a[done] & ~b[done]
      done += 1
    end
  end
end
