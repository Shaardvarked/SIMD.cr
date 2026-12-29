# Expand packed Boolean bits into whole-byte lane masks, either to
# caller-owned output or directly into a whole-byte selection. Every vector
# load/store is a complete 16/32-byte block; scalar tails never read padding.
# The low-order packed bit selects the low-order byte in each 8-lane group.
module SIMD::X86::SSE2
  private PACKED_BIT_WEIGHTS = 0x8040201008040201_u64

  def self.unpack_mask(dst : Bytes, packed : Bytes) : Nil
    mask = packed.to_unsafe
    out = dst.to_unsafe
    limit = (dst.size & ~15).to_u64
    offset = 0_u64
    mask_offset = 0_u64
    bits = 0_u64
    if limit > 0
      asm("movq $5, %xmm6
           punpcklqdq %xmm6, %xmm6
           xorq $0, $0
           xorq $1, $1
           1:
           movzwl ($3,$1), ${2:k}
           movd ${2:k}, %xmm0
           punpcklbw %xmm0, %xmm0
           punpcklwd %xmm0, %xmm0
           punpckldq %xmm0, %xmm0
           pand %xmm6, %xmm0
           pcmpeqb %xmm6, %xmm0
           movdqu %xmm0, ($4,$0)
           addq $$2, $1
           addq $$16, $0
           cmpq $6, $0
           jb 1b"
              : "=&r"(offset), "=&r"(mask_offset), "=&r"(bits)
              : "r"(mask), "r"(out), "r"(PACKED_BIT_WEIGHTS), "r"(limit)
              : "xmm0", "xmm6", "cc", "memory" : "volatile")
    end
    i = offset.to_i
    while i < dst.size
      dst[i] = (packed[i >> 3] & (1_u8 << (i & 7))) == 0 ? 0_u8 : 0xff_u8
      i += 1
    end
  end

  def self.select_mask_packed(dst : Bytes, packed : Bytes, yes : Bytes, no : Bytes) : Nil
    mask = packed.to_unsafe
    out = dst.to_unsafe
    positive = yes.to_unsafe
    negative = no.to_unsafe
    limit = (dst.size & ~15).to_u64
    offset = 0_u64
    mask_offset = 0_u64
    bits = 0_u64
    if limit > 0
      asm("movq $7, %xmm6
           punpcklqdq %xmm6, %xmm6
           xorq $0, $0
           xorq $1, $1
           1:
           movzwl ($3,$1), ${2:k}
           movd ${2:k}, %xmm0
           punpcklbw %xmm0, %xmm0
           punpcklwd %xmm0, %xmm0
           punpckldq %xmm0, %xmm0
           pand %xmm6, %xmm0
           pcmpeqb %xmm6, %xmm0
           movdqu ($5,$0), %xmm1
           movdqu ($6,$0), %xmm2
           pxor %xmm2, %xmm1
           pand %xmm0, %xmm1
           pxor %xmm2, %xmm1
           movdqu %xmm1, ($4,$0)
           addq $$2, $1
           addq $$16, $0
           cmpq $8, $0
           jb 1b"
              : "=&r"(offset), "=&r"(mask_offset), "=&r"(bits)
              : "r"(mask), "r"(out), "r"(positive), "r"(negative), "r"(PACKED_BIT_WEIGHTS), "r"(limit)
              : "xmm0", "xmm1", "xmm2", "xmm6", "cc", "memory" : "volatile")
    end
    i = offset.to_i
    while i < dst.size
      dst[i] = (packed[i >> 3] & (1_u8 << (i & 7))) == 0 ? no[i] : yes[i]
      i += 1
    end
  end
end

module SIMD::X86::AVX2
  private PACKED_BIT_WEIGHTS = 0x8040201008040201_u64

  @[TargetFeature("+avx2")]
  def self.unpack_mask(dst : Bytes, packed : Bytes) : Nil
    mask = packed.to_unsafe
    out = dst.to_unsafe
    limit = (dst.size & ~31).to_u64
    offset = 0_u64
    mask_offset = 0_u64
    bits = 0_u64
    if limit > 0
      asm("vmovq $5, %xmm6
           vpbroadcastq %xmm6, %ymm6
           xorq $0, $0
           xorq $1, $1
           1:
           movl ($3,$1), ${2:k}
           vmovd ${2:k}, %xmm0
           vpunpcklbw %xmm0, %xmm0, %xmm0
           vpunpcklwd %xmm0, %xmm0, %xmm0
           vpunpckldq %xmm0, %xmm0, %xmm1
           vpunpckhdq %xmm0, %xmm0, %xmm2
           vinserti128 $$1, %xmm2, %ymm1, %ymm0
           vpand %ymm6, %ymm0, %ymm0
           vpcmpeqb %ymm6, %ymm0, %ymm0
           vmovdqu %ymm0, ($4,$0)
           addq $$4, $1
           addq $$32, $0
           cmpq $6, $0
           jb 1b"
              : "=&r"(offset), "=&r"(mask_offset), "=&r"(bits)
              : "r"(mask), "r"(out), "r"(PACKED_BIT_WEIGHTS), "r"(limit)
              : "ymm0", "ymm1", "ymm2", "ymm6", "cc", "memory" : "volatile")
      asm("vzeroupper" ::: "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15" : "volatile")
      SIMD::X86.finish_win64_avx
    end
    i = offset.to_i
    while i < dst.size
      dst[i] = (packed[i >> 3] & (1_u8 << (i & 7))) == 0 ? 0_u8 : 0xff_u8
      i += 1
    end
  end

  @[TargetFeature("+avx2")]
  def self.select_mask_packed(dst : Bytes, packed : Bytes, yes : Bytes, no : Bytes) : Nil
    mask = packed.to_unsafe
    out = dst.to_unsafe
    positive = yes.to_unsafe
    negative = no.to_unsafe
    limit = (dst.size & ~31).to_u64
    offset = 0_u64
    mask_offset = 0_u64
    bits = 0_u64
    if limit > 0
      asm("vmovq $7, %xmm6
           vpbroadcastq %xmm6, %ymm6
           xorq $0, $0
           xorq $1, $1
           1:
           movl ($3,$1), ${2:k}
           vmovd ${2:k}, %xmm0
           vpunpcklbw %xmm0, %xmm0, %xmm0
           vpunpcklwd %xmm0, %xmm0, %xmm0
           vpunpckldq %xmm0, %xmm0, %xmm1
           vpunpckhdq %xmm0, %xmm0, %xmm2
           vinserti128 $$1, %xmm2, %ymm1, %ymm0
           vpand %ymm6, %ymm0, %ymm0
           vpcmpeqb %ymm6, %ymm0, %ymm0
           vmovdqu ($5,$0), %ymm3
           vmovdqu ($6,$0), %ymm4
           vpxor %ymm4, %ymm3, %ymm3
           vpand %ymm0, %ymm3, %ymm3
           vpxor ($6,$0), %ymm3, %ymm3
           vmovdqu %ymm3, ($4,$0)
           addq $$4, $1
           addq $$32, $0
           cmpq $8, $0
           jb 1b"
              : "=&r"(offset), "=&r"(mask_offset), "=&r"(bits)
              : "r"(mask), "r"(out), "r"(positive), "r"(negative), "r"(PACKED_BIT_WEIGHTS), "r"(limit)
              : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm6", "cc", "memory" : "volatile")
      asm("vzeroupper" ::: "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15" : "volatile")
      SIMD::X86.finish_win64_avx
    end
    i = offset.to_i
    while i < dst.size
      dst[i] = (packed[i >> 3] & (1_u8 << (i & 7))) == 0 ? no[i] : yes[i]
      i += 1
    end
  end
end
