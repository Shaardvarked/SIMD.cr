# Fused pipeline: the range predicate remains in packed registers
# until selection and first-set-bit extraction. No public SIMD value ABI.
module SIMD::X86::SSE2
  def self.select_byte_range(dst : Bytes, input : Bytes, low : UInt8, high : UInt8, yes : Bytes, no : Bytes) : Int32?
    dest = dst.to_unsafe
    src = input.to_unsafe
    on_true = yes.to_unsafe
    on_false = no.to_unsafe
    lower = low.to_u64 &* 0x0101010101010101_u64
    upper = high.to_u64 &* 0x0101010101010101_u64
    limit = (dst.size & ~15).to_u64
    offset = 0_u64
    first = UInt64::MAX
    bits = 0_u64
    if limit > 0
      asm("movq $7, %xmm1
           pshufd $$0, %xmm1, %xmm1
           movq $8, %xmm2
           pshufd $$0, %xmm2, %xmm2
           pxor %xmm7, %xmm7
           xorq $0, $0
           movq $$-1, $1
           1:
           movdqu ($3,$0), %xmm0
           movdqa %xmm1, %xmm3
           psubusb %xmm0, %xmm3
           pcmpeqb %xmm7, %xmm3
           movdqa %xmm0, %xmm4
           psubusb %xmm2, %xmm4
           pcmpeqb %xmm7, %xmm4
           pand %xmm4, %xmm3
           pmovmskb %xmm3, $2
           testq $2, $2
           jz 2f
           cmpq $$-1, $1
           jne 2f
           bsfq $2, $2
           addq $0, $2
           movq $2, $1
           2:
           movdqu ($4,$0), %xmm5
           movdqu ($5,$0), %xmm6
           pand %xmm3, %xmm5
           pandn %xmm6, %xmm3
           por %xmm5, %xmm3
           movdqu %xmm3, ($6,$0)
           addq $$16, $0
           cmpq $9, $0
           jb 1b"
              : "=&r"(offset), "=&r"(first), "=&r"(bits)
              : "r"(src), "r"(on_true), "r"(on_false), "r"(dest), "r"(lower), "r"(upper), "r"(limit)
              : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "cc", "memory" : "volatile")
    end
    i = offset.to_i
    while i < dst.size
      match = input[i] >= low && input[i] <= high
      first = i.to_u64 if match && first == UInt64::MAX
      dst[i] = match ? yes[i] : no[i]
      i += 1
    end
    first == UInt64::MAX ? nil : first.to_i
  end
end

module SIMD::X86::AVX2
  @[TargetFeature("+avx2")]
  def self.select_byte_range(dst : Bytes, input : Bytes, low : UInt8, high : UInt8, yes : Bytes, no : Bytes) : Int32?
    dest = dst.to_unsafe
    src = input.to_unsafe
    on_true = yes.to_unsafe
    on_false = no.to_unsafe
    lower = low.to_u64
    upper = high.to_u64
    limit = (dst.size & ~31).to_u64
    offset = 0_u64
    first = UInt64::MAX
    bits = 0_u64
    if limit > 0
      asm("vmovq $7, %xmm1
           vpbroadcastb %xmm1, %ymm1
           vmovq $8, %xmm2
           vpbroadcastb %xmm2, %ymm2
           vpxor %ymm7, %ymm7, %ymm7
           xorq $0, $0
           movq $$-1, $1
           1:
           vmovdqu ($3,$0), %ymm0
           vpsubusb %ymm0, %ymm1, %ymm3
           vpcmpeqb %ymm7, %ymm3, %ymm3
           vpsubusb %ymm2, %ymm0, %ymm4
           vpcmpeqb %ymm7, %ymm4, %ymm4
           vpand %ymm4, %ymm3, %ymm3
           vpmovmskb %ymm3, $2
           testq $2, $2
           jz 2f
           cmpq $$-1, $1
           jne 2f
           bsfq $2, $2
           addq $0, $2
           movq $2, $1
           2:
           vmovdqu ($4,$0), %ymm5
           vmovdqu ($5,$0), %ymm6
           vpand %ymm3, %ymm5, %ymm5
           vpandn %ymm6, %ymm3, %ymm6
           vpor %ymm5, %ymm6, %ymm5
           vmovdqu %ymm5, ($6,$0)
           addq $$32, $0
           cmpq $9, $0
           jb 1b
           vzeroupper"
              : "=&r"(offset), "=&r"(first), "=&r"(bits)
              : "r"(src), "r"(on_true), "r"(on_false), "r"(dest), "r"(lower), "r"(upper), "r"(limit)
              : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
      SIMD::X86.finish_win64_avx
    end
    i = offset.to_i
    while i < dst.size
      match = input[i] >= low && input[i] <= high
      first = i.to_u64 if match && first == UInt64::MAX
      dst[i] = match ? yes[i] : no[i]
      i += 1
    end
    first == UInt64::MAX ? nil : first.to_i
  end
end
