# x86-64 compress kernels for the avx2 tier, originally split from
# backends/x86/compress.cr by tools/x86_backend_layout.cr (see
# docs/ARCHITECTURE.md, "Backend Directory Layout").
module SIMD::X86::Compress
  # =========================================================================
  # AVX2 kernels (compress stores bounded by `selected`, expand loads by `src_len`;
  # vzeroupper, StaticArray LUTs)
  # =========================================================================

  @[TargetFeature("+avx2")]
  def self.compress_32_avx2(dst : Pointer(UInt32), src : Pointer(UInt32), mask : Pointer(UInt8), src_len : Int32, selected : Int32) : Int32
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
           vmovdqu ($3, $0, 4), %ymm0
           vpmovzxbd ($5, %rax, 8), %ymm1
           vpermd %ymm0, %ymm1, %ymm0
           vmovdqu %ymm0, ($2, $1, 4)
           movzbl ($6, %rax), %edx
           addq %rdx, $1
           addq $$8, $0
           cmpq $7, $0
           jb 1b
           2:
           vzeroupper"
              : "=&r"(src_idx), "=&r"(dst_idx)
              : "r"(dst), "r"(src), "r"(mask), "r"(LUT_COMPRESS_32_AVX2.to_unsafe), "r"(LUT_POPCNT_8.to_unsafe), "r"(vec_limit), "r"(safe_dst_limit)
              : "rax", "rdx", "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
      SIMD::X86.finish_win64_avx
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

  @[TargetFeature("+avx2")]
  def self.expand_32_avx2(dst : Pointer(UInt32), src : Pointer(UInt32), mask : Pointer(UInt8), dst_len : Int32, src_len : Int32) : Int32
    vec_limit = (dst_len & ~7).to_i64
    safe_src_limit = src_len >= 8 ? (src_len - 8).to_i64 : -1_i64
    dst_idx = 0_i64
    src_idx = 0_i64
    if vec_limit > 0 && safe_src_limit >= 0
      asm("xorq $0, $0
           xorq $1, $1
           1:
           cmpq $9, $1
           jg 2f
           movq $0, %rdx
           shrq $$3, %rdx
           movzbl ($4, %rdx), %eax
           vmovdqu ($3, $1, 4), %ymm0
           vpmovzxbd ($5, %rax, 8), %ymm1
           vpermd %ymm0, %ymm1, %ymm0
           vpmovsxbd ($6, %rax, 8), %ymm2
           vpand %ymm2, %ymm0, %ymm0
           vmovdqu %ymm0, ($2, $0, 4)
           movzbl ($7, %rax), %edx
           addq %rdx, $1
           addq $$8, $0
           cmpq $8, $0
           jb 1b
           2:
           vzeroupper"
              : "=&r"(dst_idx), "=&r"(src_idx)
              : "r"(dst), "r"(src), "r"(mask), "r"(LUT_EXPAND_32_AVX2.to_unsafe), "r"(LUT_EXPAND_32_MASK_AVX2.to_unsafe), "r"(LUT_POPCNT_8.to_unsafe), "r"(vec_limit), "r"(safe_src_limit)
              : "rax", "rdx", "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
      SIMD::X86.finish_win64_avx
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

  @[TargetFeature("+avx2")]
  def self.compress_64_avx2(dst : Pointer(UInt64), src : Pointer(UInt64), mask : Pointer(UInt8), src_len : Int32, selected : Int32) : Int32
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
           shlq $$5, %rdx
           vmovdqu ($3, $0, 8), %ymm0
           vmovdqu ($5, %rdx), %ymm1
           vpermd %ymm0, %ymm1, %ymm0
           vmovdqu %ymm0, ($2, $1, 8)
           movzbl ($6, %rax), %edx
           addq %rdx, $1
           addq $$4, $0
           cmpq $7, $0
           jb 1b
           2:
           vzeroupper"
              : "=&r"(src_idx), "=&r"(dst_idx)
              : "r"(dst), "r"(src), "r"(mask), "r"(LUT_COMPRESS_64_AVX2.to_unsafe), "r"(LUT_POPCNT_8.to_unsafe), "r"(vec_limit), "r"(safe_dst_limit)
              : "rax", "rdx", "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
      SIMD::X86.finish_win64_avx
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

  @[TargetFeature("+avx2")]
  def self.expand_64_avx2(dst : Pointer(UInt64), src : Pointer(UInt64), mask : Pointer(UInt8), dst_len : Int32, src_len : Int32) : Int32
    vec_limit = (dst_len & ~3).to_i64
    safe_src_limit = src_len >= 4 ? (src_len - 4).to_i64 : -1_i64
    dst_idx = 0_i64
    src_idx = 0_i64
    if vec_limit > 0 && safe_src_limit >= 0
      asm("xorq $0, $0
           xorq $1, $1
           1:
           cmpq $9, $1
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
           shlq $$5, %rdx
           vmovdqu ($3, $1, 8), %ymm0
           vmovdqu ($5, %rdx), %ymm1
           vpermd %ymm0, %ymm1, %ymm0
           vmovdqu ($6, %rdx), %ymm2
           vpand %ymm2, %ymm0, %ymm0
           vmovdqu %ymm0, ($2, $0, 8)
           movzbl ($7, %rax), %edx
           addq %rdx, $1
           addq $$4, $0
           cmpq $8, $0
           jb 1b
           2:
           vzeroupper"
              : "=&r"(dst_idx), "=&r"(src_idx)
              : "r"(dst), "r"(src), "r"(mask), "r"(LUT_EXPAND_64_AVX2.to_unsafe), "r"(LUT_EXPAND_64_MASK_AVX2.to_unsafe), "r"(LUT_POPCNT_8.to_unsafe), "r"(vec_limit), "r"(safe_src_limit)
              : "rax", "rdx", "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
      SIMD::X86.finish_win64_avx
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

  @[TargetFeature("+avx2")]
  def self.compress_16_avx2(dst : Pointer(UInt16), src : Pointer(UInt16), mask : Pointer(UInt8), src_len : Int32, selected : Int32) : Int32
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
           vmovdqu ($3, $0, 2), %xmm0
           vmovdqu ($5, %rdx), %xmm1
           vpshufb %xmm1, %xmm0, %xmm0
           vmovdqu %xmm0, ($2, $1, 2)
           movzbl ($6, %rax), %edx
           addq %rdx, $1
           addq $$8, $0
           cmpq $7, $0
           jb 1b
           2:
           vzeroupper"
              : "=&r"(src_idx), "=&r"(dst_idx)
              : "r"(dst), "r"(src), "r"(mask), "r"(LUT_COMPRESS_16.to_unsafe), "r"(LUT_POPCNT_8.to_unsafe), "r"(vec_limit), "r"(safe_dst_limit)
              : "rax", "rdx", "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
      SIMD::X86.finish_win64_avx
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

  @[TargetFeature("+avx2")]
  def self.expand_16_avx2(dst : Pointer(UInt16), src : Pointer(UInt16), mask : Pointer(UInt8), dst_len : Int32, src_len : Int32) : Int32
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
           vmovdqu ($3, $1, 2), %xmm0
           vmovdqu ($5, %rdx), %xmm1
           vpshufb %xmm1, %xmm0, %xmm0
           vmovdqu %xmm0, ($2, $0, 2)
           movzbl ($6, %rax), %edx
           addq %rdx, $1
           addq $$8, $0
           cmpq $7, $0
           jb 1b
           2:
           vzeroupper"
              : "=&r"(dst_idx), "=&r"(src_idx)
              : "r"(dst), "r"(src), "r"(mask), "r"(LUT_EXPAND_16.to_unsafe), "r"(LUT_POPCNT_8.to_unsafe), "r"(vec_limit), "r"(safe_src_limit)
              : "rax", "rdx", "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
      SIMD::X86.finish_win64_avx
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

  # BMI2+AVX2 8-bit compress with no shuffle LUT (pdepq/imulq/pextq, operands in AT&T order,
  # build the vpshufb control); the popcount LUT still advances the output index.
  @[TargetFeature("+avx2,+bmi2")]
  def self.compress_8_avx2_bmi2(dst : Pointer(UInt8), src : Pointer(UInt8), mask : Pointer(UInt8), src_len : Int32, selected : Int32) : Int32
    vec_limit = (src_len & ~7).to_i64
    safe_dst_limit = selected >= 8 ? (selected - 8).to_i64 : -1_i64
    src_idx = 0_i64
    dst_idx = 0_i64
    if vec_limit > 0 && safe_dst_limit >= 0
      asm("xorq $0, $0
           xorq $1, $1
           1:
           cmpq $7, $1
           jg 2f
           movq $0, %rdx
           shrq $$3, %rdx
           movzbl ($4, %rdx), %eax
           movabsq $$0x0101010101010101, %rcx
           pdepq %rcx, %rax, %rdx
           imulq $$0xff, %rdx, %rdx
           movabsq $$0x0706050403020100, %rcx
           pextq %rdx, %rcx, %rcx
           vmovq ($3, $0), %xmm0
           vmovq %rcx, %xmm1
           vpshufb %xmm1, %xmm0, %xmm0
           vmovq %xmm0, ($2, $1)
           movzbl ($5, %rax), %edx
           addq %rdx, $1
           addq $$8, $0
           cmpq $6, $0
           jb 1b
           2:
           vzeroupper"
              : "=&r"(src_idx), "=&r"(dst_idx)
              : "r"(dst), "r"(src), "r"(mask), "r"(LUT_POPCNT_8.to_unsafe), "r"(vec_limit), "r"(safe_dst_limit)
              : "rax", "rcx", "rdx", "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
      SIMD::X86.finish_win64_avx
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

  @[TargetFeature("+avx2")]
  def self.compress_8_avx2_lut(dst : Pointer(UInt8), src : Pointer(UInt8), mask : Pointer(UInt8), src_len : Int32, selected : Int32) : Int32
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
           vmovq ($3, $0), %xmm0
           vmovq ($5, %rax, 8), %xmm1
           vpshufb %xmm1, %xmm0, %xmm0
           vmovq %xmm0, ($2, $1)
           movzbl ($6, %rax), %edx
           addq %rdx, $1
           addq $$8, $0
           cmpq $7, $0
           jb 1b
           2:
           vzeroupper"
              : "=&r"(src_idx), "=&r"(dst_idx)
              : "r"(dst), "r"(src), "r"(mask), "r"(LUT_COMPRESS_8.to_unsafe), "r"(LUT_POPCNT_8.to_unsafe), "r"(vec_limit), "r"(safe_dst_limit)
              : "rax", "rdx", "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
      SIMD::X86.finish_win64_avx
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

  @[TargetFeature("+avx2")]
  def self.expand_8_avx2(dst : Pointer(UInt8), src : Pointer(UInt8), mask : Pointer(UInt8), dst_len : Int32, src_len : Int32) : Int32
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
           vmovq ($3, $1), %xmm0
           vmovq ($5, %rax, 8), %xmm1
           vpshufb %xmm1, %xmm0, %xmm0
           vmovq %xmm0, ($2, $0)
           movzbl ($6, %rax), %edx
           addq %rdx, $1
           addq $$8, $0
           cmpq $7, $0
           jb 1b
           2:
           vzeroupper"
              : "=&r"(dst_idx), "=&r"(src_idx)
              : "r"(dst), "r"(src), "r"(mask), "r"(LUT_EXPAND_8.to_unsafe), "r"(LUT_POPCNT_8.to_unsafe), "r"(vec_limit), "r"(safe_src_limit)
              : "rax", "rdx", "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
      SIMD::X86.finish_win64_avx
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
