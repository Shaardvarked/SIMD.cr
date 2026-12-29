# Direct packed mask producer: one PMOVMSKB result for every 16/32
# input bytes, written in canonical little-endian bit order.
module SIMD::X86::SSE2
  def self.range_mask_packed(dst : Bytes, input : Bytes, low : UInt8, high : UInt8) : Int32?
    dest = dst.to_unsafe
    src = input.to_unsafe
    lower = low.to_u64 &* 0x0101010101010101_u64
    upper = high.to_u64 &* 0x0101010101010101_u64
    limit = (input.size & ~15).to_u64
    offset = 0_u64
    packed_offset = 0_u64
    first = UInt64::MAX
    bits = 0_u64
    if limit > 0
      asm("movq $6, %xmm1
           pshufd $$0, %xmm1, %xmm1
           movq $7, %xmm2
           pshufd $$0, %xmm2, %xmm2
           pxor %xmm7, %xmm7
           xorq $0, $0
           xorq $1, $1
           movq $$-1, $2
           1:
           movdqu ($4,$0), %xmm0
           movdqa %xmm1, %xmm3
           psubusb %xmm0, %xmm3
           pcmpeqb %xmm7, %xmm3
           movdqa %xmm0, %xmm4
           psubusb %xmm2, %xmm4
           pcmpeqb %xmm7, %xmm4
           pand %xmm4, %xmm3
           pmovmskb %xmm3, $3
           movw ${3:w}, ($5,$1)
           testq $3, $3
           jz 2f
           cmpq $$-1, $2
           jne 2f
           bsfq $3, $3
           addq $0, $3
           movq $3, $2
           2:
           addq $$2, $1
           addq $$16, $0
           cmpq $8, $0
           jb 1b"
              : "=&r"(offset), "=&r"(packed_offset), "=&r"(first), "=&r"(bits)
              : "r"(src), "r"(dest), "r"(lower), "r"(upper), "r"(limit)
              : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm7", "cc", "memory" : "volatile")
    end
    i = offset.to_i
    mask_byte = 0_u8
    while i < input.size
      if input[i] >= low && input[i] <= high
        mask_byte |= 1_u8 << (i & 7)
        first = i.to_u64 if first == UInt64::MAX
      end
      dst[i >> 3] = mask_byte if (i & 7) == 7
      mask_byte = 0_u8 if (i & 7) == 7
      i += 1
    end
    dst[input.size >> 3] = mask_byte if (input.size & 7) != 0
    first == UInt64::MAX ? nil : first.to_i
  end
end

module SIMD::X86::AVX2
  @[TargetFeature("+avx2")]
  def self.range_mask_packed(dst : Bytes, input : Bytes, low : UInt8, high : UInt8) : Int32?
    dest = dst.to_unsafe
    src = input.to_unsafe
    lower = low.to_u64
    upper = high.to_u64
    limit = (input.size & ~31).to_u64
    offset = 0_u64
    packed_offset = 0_u64
    first = UInt64::MAX
    bits = 0_u64
    if limit > 0
      asm("vmovq $6, %xmm1
           vpbroadcastb %xmm1, %ymm1
           vmovq $7, %xmm2
           vpbroadcastb %xmm2, %ymm2
           vpxor %ymm7, %ymm7, %ymm7
           xorq $0, $0
           xorq $1, $1
           movq $$-1, $2
           1:
           vmovdqu ($4,$0), %ymm0
           vpsubusb %ymm0, %ymm1, %ymm3
           vpcmpeqb %ymm7, %ymm3, %ymm3
           vpsubusb %ymm2, %ymm0, %ymm4
           vpcmpeqb %ymm7, %ymm4, %ymm4
           vpand %ymm4, %ymm3, %ymm3
           vpmovmskb %ymm3, $3
           movl ${3:k}, ($5,$1)
           testq $3, $3
           jz 2f
           cmpq $$-1, $2
           jne 2f
           bsfq $3, $3
           addq $0, $3
           movq $3, $2
           2:
           addq $$4, $1
           addq $$32, $0
           cmpq $8, $0
           jb 1b
           vzeroupper"
              : "=&r"(offset), "=&r"(packed_offset), "=&r"(first), "=&r"(bits)
              : "r"(src), "r"(dest), "r"(lower), "r"(upper), "r"(limit)
              : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
      SIMD::X86.finish_win64_avx
    end
    i = offset.to_i
    mask_byte = 0_u8
    while i < input.size
      if input[i] >= low && input[i] <= high
        mask_byte |= 1_u8 << (i & 7)
        first = i.to_u64 if first == UInt64::MAX
      end
      dst[i >> 3] = mask_byte if (i & 7) == 7
      mask_byte = 0_u8 if (i & 7) == 7
      i += 1
    end
    dst[input.size >> 3] = mask_byte if (input.size & 7) != 0
    first == UInt64::MAX ? nil : first.to_i
  end
end
