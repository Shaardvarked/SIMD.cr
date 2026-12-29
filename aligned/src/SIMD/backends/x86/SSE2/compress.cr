# x86-64 compress kernels in SSE2/ (tiers 1–2, SSE2 and SSE41).
# Split from src/SIMD/backends/x86/compress.cr by tools/x86-backend-layout.cr.
# See "Backend Directory Layout" in docs/ARCHITECTURE.md.
module SIMD::X86::Compress
  # 8-byte popcntq loads only while byte_idx + 8 <= mask.size; trailing 0..7 bytes byte-by-byte.
  @[TargetFeature("+popcnt")]
  def self.count_mask_bits_popcnt(mask : Bytes) : Int32
    len = mask.size
    ptr = mask.to_unsafe
    total = 0_u64
    limit = (len & ~7).to_u64
    if limit > 0
      offset = 0_u64
      asm("xorq $0, $0
           xorq $1, $1
           1:
           popcntq ($2, $1), %rax
           addq %rax, $0
           addq $$8, $1
           cmpq $3, $1
           jb 1b"
              : "=&r"(total), "=&r"(offset)
              : "r"(ptr), "r"(limit)
              : "rax", "cc", "memory" : "volatile")
    end
    i = limit.to_i32
    while i < len
      total += LUT_POPCNT_8.to_unsafe[ptr[i]].to_u64
      i += 1
    end
    total.to_i32
  end

  # =========================================================================
  # SSSE3 kernels (pshufb and module-level StaticArray LUTs)
  # =========================================================================

  @[TargetFeature("+ssse3")]
  def self.compress_32_ssse3(dst : Pointer(UInt32), src : Pointer(UInt32), mask : Pointer(UInt8), src_len : Int32, selected : Int32) : Int32
    vec_limit = (src_len & ~3).to_i64
    safe_dst_limit = selected >= 4 ? (selected - 4).to_i64 : -1_i64
    src_idx = 0_i64
    dst_idx = 0_i64
    if vec_limit > 0 && safe_dst_limit >= 0
      asm("xorq $0, $0
           xorq $1, $1
           1:
           cmpq $8, $1
           jg 2f
           movq $0, %rdx
           shrq $$3, %rdx
           movzbl ($4, %rdx), %eax
           testq $$4, $0
           jz 3f
           shrl $$4, %eax
           3:
           andl $$15, %eax
           movq %rax, %rdx
           shlq $$4, %rdx
           movdqu ($3, $0, 4), %xmm0
           movdqu ($5, %rdx), %xmm1
           pshufb %xmm1, %xmm0
           movdqu %xmm0, ($2, $1, 4)
           movzbl ($6, %rax), %edx
           addq %rdx, $1
           addq $$4, $0
           cmpq $7, $0
           jb 1b
           2:"
              : "=&r"(src_idx), "=&r"(dst_idx)
              : "r"(dst), "r"(src), "r"(mask), "r"(LUT_COMPRESS_32_SSSE3.to_unsafe), "r"(LUT_POPCNT_8.to_unsafe), "r"(vec_limit), "r"(safe_dst_limit)
              : "rax", "rdx", "xmm0", "xmm1", "cc", "memory" : "volatile")
    end
    i = src_idx.to_i32
    d = dst_idx.to_i32
    while i < src_len
      if (mask[i >> 3] & (1_u8 << (i & 7))) != 0
        dst[d] = src[i]
        d += 1
      end
      i += 1
    end
    d
  end

  @[TargetFeature("+ssse3")]
  def self.expand_32_ssse3(dst : Pointer(UInt32), src : Pointer(UInt32), mask : Pointer(UInt8), dst_len : Int32, src_len : Int32) : Int32
    vec_limit = (dst_len & ~3).to_i64
    safe_src_limit = src_len >= 4 ? (src_len - 4).to_i64 : -1_i64
    dst_idx = 0_i64
    src_idx = 0_i64
    if vec_limit > 0 && safe_src_limit >= 0
      asm("xorq $0, $0
           xorq $1, $1
           1:
           cmpq $8, $1
           jg 2f
           movq $0, %rdx
           shrq $$3, %rdx
           movzbl ($4, %rdx), %eax
           testq $$4, $0
           jz 3f
           shrl $$4, %eax
           3:
           andl $$15, %eax
           movq %rax, %rdx
           shlq $$4, %rdx
           movdqu ($3, $1, 4), %xmm0
           movdqu ($5, %rdx), %xmm1
           pshufb %xmm1, %xmm0
           movdqu %xmm0, ($2, $0, 4)
           movzbl ($6, %rax), %edx
           addq %rdx, $1
           addq $$4, $0
           cmpq $7, $0
           jb 1b
           2:"
              : "=&r"(dst_idx), "=&r"(src_idx)
              : "r"(dst), "r"(src), "r"(mask), "r"(LUT_EXPAND_32_SSSE3.to_unsafe), "r"(LUT_POPCNT_8.to_unsafe), "r"(vec_limit), "r"(safe_src_limit)
              : "rax", "rdx", "xmm0", "xmm1", "cc", "memory" : "volatile")
    end
    i = dst_idx.to_i32
    s = src_idx.to_i32
    while i < dst_len
      if (mask[i >> 3] & (1_u8 << (i & 7))) != 0
        dst[i] = src[s]
        s += 1
      else
        dst[i] = 0_u32
      end
      i += 1
    end
    s
  end

  @[TargetFeature("+ssse3")]
  def self.compress_64_ssse3(dst : Pointer(UInt64), src : Pointer(UInt64), mask : Pointer(UInt8), src_len : Int32, selected : Int32) : Int32
    vec_limit = (src_len & ~1).to_i64
    safe_dst_limit = selected >= 2 ? (selected - 2).to_i64 : -1_i64
    src_idx = 0_i64
    dst_idx = 0_i64
    if vec_limit > 0 && safe_dst_limit >= 0
      asm("xorq $0, $0
           xorq $1, $1
           1:
           cmpq $8, $1
           jg 2f
           movq $0, %rdx
           shrq $$3, %rdx
           movzbl ($4, %rdx), %eax
           movl ${0:k}, %ecx
           andl $$7, %ecx
           shrl %cl, %eax
           andl $$3, %eax
           movq %rax, %rdx
           shlq $$4, %rdx
           movdqu ($3, $0, 8), %xmm0
           movdqu ($5, %rdx), %xmm1
           pshufb %xmm1, %xmm0
           movdqu %xmm0, ($2, $1, 8)
           movzbl ($6, %rax), %edx
           addq %rdx, $1
           addq $$2, $0
           cmpq $7, $0
           jb 1b
           2:"
              : "=&r"(src_idx), "=&r"(dst_idx)
              : "r"(dst), "r"(src), "r"(mask), "r"(LUT_COMPRESS_64_SSSE3.to_unsafe), "r"(LUT_POPCNT_8.to_unsafe), "r"(vec_limit), "r"(safe_dst_limit)
              : "rax", "rcx", "rdx", "xmm0", "xmm1", "cc", "memory" : "volatile")
    end
    i = src_idx.to_i32
    d = dst_idx.to_i32
    while i < src_len
      if (mask[i >> 3] & (1_u8 << (i & 7))) != 0
        dst[d] = src[i]
        d += 1
      end
      i += 1
    end
    d
  end

  @[TargetFeature("+ssse3")]
  def self.expand_64_ssse3(dst : Pointer(UInt64), src : Pointer(UInt64), mask : Pointer(UInt8), dst_len : Int32, src_len : Int32) : Int32
    vec_limit = (dst_len & ~1).to_i64
    safe_src_limit = src_len >= 2 ? (src_len - 2).to_i64 : -1_i64
    dst_idx = 0_i64
    src_idx = 0_i64
    if vec_limit > 0 && safe_src_limit >= 0
      asm("xorq $0, $0
           xorq $1, $1
           1:
           cmpq $8, $1
           jg 2f
           movq $0, %rdx
           shrq $$3, %rdx
           movzbl ($4, %rdx), %eax
           movl ${0:k}, %ecx
           andl $$7, %ecx
           shrl %cl, %eax
           andl $$3, %eax
           movq %rax, %rdx
           shlq $$4, %rdx
           movdqu ($3, $1, 8), %xmm0
           movdqu ($5, %rdx), %xmm1
           pshufb %xmm1, %xmm0
           movdqu %xmm0, ($2, $0, 8)
           movzbl ($6, %rax), %edx
           addq %rdx, $1
           addq $$2, $0
           cmpq $7, $0
           jb 1b
           2:"
              : "=&r"(dst_idx), "=&r"(src_idx)
              : "r"(dst), "r"(src), "r"(mask), "r"(LUT_EXPAND_64_SSSE3.to_unsafe), "r"(LUT_POPCNT_8.to_unsafe), "r"(vec_limit), "r"(safe_src_limit)
              : "rax", "rcx", "rdx", "xmm0", "xmm1", "cc", "memory" : "volatile")
    end
    i = dst_idx.to_i32
    s = src_idx.to_i32
    while i < dst_len
      if (mask[i >> 3] & (1_u8 << (i & 7))) != 0
        dst[i] = src[s]
        s += 1
      else
        dst[i] = 0_u64
      end
      i += 1
    end
    s
  end

  @[TargetFeature("+ssse3")]
  def self.compress_16_ssse3(dst : Pointer(UInt16), src : Pointer(UInt16), mask : Pointer(UInt8), src_len : Int32, selected : Int32) : Int32
    vec_limit = (src_len & ~7).to_i64
    safe_dst_limit = selected >= 8 ? (selected - 8).to_i64 : -1_i64
    src_idx = 0_i64
    dst_idx = 0_i64
    if vec_limit > 0 && safe_dst_limit >= 0
      asm("xorq $0, $0
           xorq $1, $1
           1:
           cmpq $8, $1
           jg 2f
           movq $0, %rdx
           shrq $$3, %rdx
           movzbl ($4, %rdx), %eax
           movq %rax, %rdx
           shlq $$4, %rdx
           movdqu ($3, $0, 2), %xmm0
           movdqu ($5, %rdx), %xmm1
           pshufb %xmm1, %xmm0
           movdqu %xmm0, ($2, $1, 2)
           movzbl ($6, %rax), %edx
           addq %rdx, $1
           addq $$8, $0
           cmpq $7, $0
           jb 1b
           2:"
              : "=&r"(src_idx), "=&r"(dst_idx)
              : "r"(dst), "r"(src), "r"(mask), "r"(LUT_COMPRESS_16.to_unsafe), "r"(LUT_POPCNT_8.to_unsafe), "r"(vec_limit), "r"(safe_dst_limit)
              : "rax", "rdx", "xmm0", "xmm1", "cc", "memory" : "volatile")
    end
    i = src_idx.to_i32
    d = dst_idx.to_i32
    while i < src_len
      if (mask[i >> 3] & (1_u8 << (i & 7))) != 0
        dst[d] = src[i]
        d += 1
      end
      i += 1
    end
    d
  end

  @[TargetFeature("+ssse3")]
  def self.expand_16_ssse3(dst : Pointer(UInt16), src : Pointer(UInt16), mask : Pointer(UInt8), dst_len : Int32, src_len : Int32) : Int32
    vec_limit = (dst_len & ~7).to_i64
    safe_src_limit = src_len >= 8 ? (src_len - 8).to_i64 : -1_i64
    dst_idx = 0_i64
    src_idx = 0_i64
    if vec_limit > 0 && safe_src_limit >= 0
      asm("xorq $0, $0
           xorq $1, $1
           1:
           cmpq $8, $1
           jg 2f
           movq $0, %rdx
           shrq $$3, %rdx
           movzbl ($4, %rdx), %eax
           movq %rax, %rdx
           shlq $$4, %rdx
           movdqu ($3, $1, 2), %xmm0
           movdqu ($5, %rdx), %xmm1
           pshufb %xmm1, %xmm0
           movdqu %xmm0, ($2, $0, 2)
           movzbl ($6, %rax), %edx
           addq %rdx, $1
           addq $$8, $0
           cmpq $7, $0
           jb 1b
           2:"
              : "=&r"(dst_idx), "=&r"(src_idx)
              : "r"(dst), "r"(src), "r"(mask), "r"(LUT_EXPAND_16.to_unsafe), "r"(LUT_POPCNT_8.to_unsafe), "r"(vec_limit), "r"(safe_src_limit)
              : "rax", "rdx", "xmm0", "xmm1", "cc", "memory" : "volatile")
    end
    i = dst_idx.to_i32
    s = src_idx.to_i32
    while i < dst_len
      if (mask[i >> 3] & (1_u8 << (i & 7))) != 0
        dst[i] = src[s]
        s += 1
      else
        dst[i] = 0_u16
      end
      i += 1
    end
    s
  end

  @[TargetFeature("+ssse3")]
  def self.compress_8_ssse3(dst : Pointer(UInt8), src : Pointer(UInt8), mask : Pointer(UInt8), src_len : Int32, selected : Int32) : Int32
    vec_limit = (src_len & ~7).to_i64
    safe_dst_limit = selected >= 8 ? (selected - 8).to_i64 : -1_i64
    src_idx = 0_i64
    dst_idx = 0_i64
    if vec_limit > 0 && safe_dst_limit >= 0
      asm("xorq $0, $0
           xorq $1, $1
           1:
           cmpq $8, $1
           jg 2f
           movq $0, %rdx
           shrq $$3, %rdx
           movzbl ($4, %rdx), %eax
           movq ($3, $0), %xmm0
           movq ($5, %rax, 8), %xmm1
           pshufb %xmm1, %xmm0
           movq %xmm0, ($2, $1)
           movzbl ($6, %rax), %edx
           addq %rdx, $1
           addq $$8, $0
           cmpq $7, $0
           jb 1b
           2:"
              : "=&r"(src_idx), "=&r"(dst_idx)
              : "r"(dst), "r"(src), "r"(mask), "r"(LUT_COMPRESS_8.to_unsafe), "r"(LUT_POPCNT_8.to_unsafe), "r"(vec_limit), "r"(safe_dst_limit)
              : "rax", "rdx", "xmm0", "xmm1", "cc", "memory" : "volatile")
    end
    i = src_idx.to_i32
    d = dst_idx.to_i32
    while i < src_len
      if (mask[i >> 3] & (1_u8 << (i & 7))) != 0
        dst[d] = src[i]
        d += 1
      end
      i += 1
    end
    d
  end

  @[TargetFeature("+ssse3")]
  def self.expand_8_ssse3(dst : Pointer(UInt8), src : Pointer(UInt8), mask : Pointer(UInt8), dst_len : Int32, src_len : Int32) : Int32
    vec_limit = (dst_len & ~7).to_i64
    safe_src_limit = src_len >= 8 ? (src_len - 8).to_i64 : -1_i64
    dst_idx = 0_i64
    src_idx = 0_i64
    if vec_limit > 0 && safe_src_limit >= 0
      asm("xorq $0, $0
           xorq $1, $1
           1:
           cmpq $8, $1
           jg 2f
           movq $0, %rdx
           shrq $$3, %rdx
           movzbl ($4, %rdx), %eax
           movq ($3, $1), %xmm0
           movq ($5, %rax, 8), %xmm1
           pshufb %xmm1, %xmm0
           movq %xmm0, ($2, $0)
           movzbl ($6, %rax), %edx
           addq %rdx, $1
           addq $$8, $0
           cmpq $7, $0
           jb 1b
           2:"
              : "=&r"(dst_idx), "=&r"(src_idx)
              : "r"(dst), "r"(src), "r"(mask), "r"(LUT_EXPAND_8.to_unsafe), "r"(LUT_POPCNT_8.to_unsafe), "r"(vec_limit), "r"(safe_src_limit)
              : "rax", "rdx", "xmm0", "xmm1", "cc", "memory" : "volatile")
    end
    i = dst_idx.to_i32
    s = src_idx.to_i32
    while i < dst_len
      if (mask[i >> 3] & (1_u8 << (i & 7))) != 0
        dst[i] = src[s]
        s += 1
      else
        dst[i] = 0_u8
      end
      i += 1
    end
    s
  end
end
