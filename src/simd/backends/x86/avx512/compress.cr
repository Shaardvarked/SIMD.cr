# x86-64 compress kernels for the avx512 tier, originally split from
# backends/x86/compress.cr by tools/x86_backend_layout.cr (see
# docs/ARCHITECTURE.md, "Backend Directory Layout").
module SIMD::X86::Compress
  # =========================================================================
  # AVX-512 kernels (Zen 4 rule: reg-to-reg vpcompress* + plain/masked store)
  # =========================================================================

  @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl,+popcnt")]
  def self.compress_32_avx512(dst : Pointer(UInt32), src : Pointer(UInt32), mask : Pointer(UInt8), src_len : Int32, selected : Int32) : Int32
    vec_limit = (src_len & ~15).to_i64
    safe_dst_limit = selected >= 16 ? (selected - 16).to_i64 : -1_i64
    src_idx = 0_i64
    dst_idx = 0_i64
    if vec_limit > 0
      mask_off = 0_i64
      asm("xorq $0, $0
           xorq $1, $1
           xorq $2, $2
           1:
           movzwl ($5, $2), %eax
           kmovw %eax, %k1
           popcntl %eax, %edx
           vmovdqu32 ($4, $0, 4), %zmm0
           vpcompressd %zmm0, %zmm1{%k1}{z}
           cmpq $7, $1
           jg 2f
           vmovdqu32 %zmm1, ($3, $1, 4)
           jmp 3f
           2:
           testl %edx, %edx
           jz 3f
           movq $$-1, %rax
           movl $$64, %ecx
           subl %edx, %ecx
           shrq %cl, %rax
           kmovw %eax, %k2
           vmovdqu32 %zmm1, ($3, $1, 4){%k2}
           3:
           addq %rdx, $1
           addq $$16, $0
           addq $$2, $2
           cmpq $6, $0
           jb 1b
           vzeroupper"
              : "=&r"(src_idx), "=&r"(dst_idx), "=&r"(mask_off)
              : "r"(dst), "r"(src), "r"(mask), "r"(vec_limit), "r"(safe_dst_limit)
              : "rax", "rcx", "rdx", "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "k1", "k2", "cc", "memory" : "volatile")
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

  @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl,+popcnt")]
  def self.expand_32_avx512(dst : Pointer(UInt32), src : Pointer(UInt32), mask : Pointer(UInt8), dst_len : Int32, src_len : Int32) : Int32
    vec_limit = (dst_len & ~15).to_i64
    safe_src_limit = src_len >= 16 ? (src_len - 16).to_i64 : -1_i64
    dst_idx = 0_i64
    src_idx = 0_i64
    if vec_limit > 0
      mask_off = 0_i64
      asm("xorq $0, $0
           xorq $1, $1
           xorq $2, $2
           1:
           movzwl ($5, $2), %eax
           kmovw %eax, %k1
           popcntl %eax, %edx
           cmpq $7, $1
           jg 2f
           vmovdqu32 ($4, $1, 4), %zmm0
           jmp 4f
           2:
           testl %edx, %edx
           jz 3f
           movq $$-1, %rax
           movl $$64, %ecx
           subl %edx, %ecx
           shrq %cl, %rax
           kmovw %eax, %k2
           vmovdqu32 ($4, $1, 4), %zmm0{%k2}{z}
           jmp 4f
           3:
           vpxord %zmm0, %zmm0, %zmm0
           4:
           vpexpandd %zmm0, %zmm1{%k1}{z}
           vmovdqu32 %zmm1, ($3, $0, 4)
           addq %rdx, $1
           addq $$16, $0
           addq $$2, $2
           cmpq $6, $0
           jb 1b
           vzeroupper"
              : "=&r"(dst_idx), "=&r"(src_idx), "=&r"(mask_off)
              : "r"(dst), "r"(src), "r"(mask), "r"(vec_limit), "r"(safe_src_limit)
              : "rax", "rcx", "rdx", "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "k1", "k2", "cc", "memory" : "volatile")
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

  @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl,+popcnt")]
  def self.compress_64_avx512(dst : Pointer(UInt64), src : Pointer(UInt64), mask : Pointer(UInt8), src_len : Int32, selected : Int32) : Int32
    vec_limit = (src_len & ~7).to_i64
    safe_dst_limit = selected >= 8 ? (selected - 8).to_i64 : -1_i64
    src_idx = 0_i64
    dst_idx = 0_i64
    if vec_limit > 0
      mask_off = 0_i64
      asm("xorq $0, $0
           xorq $1, $1
           xorq $2, $2
           1:
           movzbl ($5, $2), %eax
           kmovb %eax, %k1
           popcntl %eax, %edx
           vmovdqu64 ($4, $0, 8), %zmm0
           vpcompressq %zmm0, %zmm1{%k1}{z}
           cmpq $7, $1
           jg 2f
           vmovdqu64 %zmm1, ($3, $1, 8)
           jmp 3f
           2:
           testl %edx, %edx
           jz 3f
           movq $$-1, %rax
           movl $$64, %ecx
           subl %edx, %ecx
           shrq %cl, %rax
           kmovb %eax, %k2
           vmovdqu64 %zmm1, ($3, $1, 8){%k2}
           3:
           addq %rdx, $1
           addq $$8, $0
           incq $2
           cmpq $6, $0
           jb 1b
           vzeroupper"
              : "=&r"(src_idx), "=&r"(dst_idx), "=&r"(mask_off)
              : "r"(dst), "r"(src), "r"(mask), "r"(vec_limit), "r"(safe_dst_limit)
              : "rax", "rcx", "rdx", "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "k1", "k2", "cc", "memory" : "volatile")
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

  @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl,+popcnt")]
  def self.expand_64_avx512(dst : Pointer(UInt64), src : Pointer(UInt64), mask : Pointer(UInt8), dst_len : Int32, src_len : Int32) : Int32
    vec_limit = (dst_len & ~7).to_i64
    safe_src_limit = src_len >= 8 ? (src_len - 8).to_i64 : -1_i64
    dst_idx = 0_i64
    src_idx = 0_i64
    if vec_limit > 0
      mask_off = 0_i64
      asm("xorq $0, $0
           xorq $1, $1
           xorq $2, $2
           1:
           movzbl ($5, $2), %eax
           kmovb %eax, %k1
           popcntl %eax, %edx
           cmpq $7, $1
           jg 2f
           vmovdqu64 ($4, $1, 8), %zmm0
           jmp 4f
           2:
           testl %edx, %edx
           jz 3f
           movq $$-1, %rax
           movl $$64, %ecx
           subl %edx, %ecx
           shrq %cl, %rax
           kmovb %eax, %k2
           vmovdqu64 ($4, $1, 8), %zmm0{%k2}{z}
           jmp 4f
           3:
           vpxorq %zmm0, %zmm0, %zmm0
           4:
           vpexpandq %zmm0, %zmm1{%k1}{z}
           vmovdqu64 %zmm1, ($3, $0, 8)
           addq %rdx, $1
           addq $$8, $0
           incq $2
           cmpq $6, $0
           jb 1b
           vzeroupper"
              : "=&r"(dst_idx), "=&r"(src_idx), "=&r"(mask_off)
              : "r"(dst), "r"(src), "r"(mask), "r"(vec_limit), "r"(safe_src_limit)
              : "rax", "rcx", "rdx", "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "k1", "k2", "cc", "memory" : "volatile")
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

  @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl,+avx512vbmi2,+popcnt")]
  def self.compress_16_avx512(dst : Pointer(UInt16), src : Pointer(UInt16), mask : Pointer(UInt8), src_len : Int32, selected : Int32) : Int32
    vec_limit = (src_len & ~31).to_i64
    safe_dst_limit = selected >= 32 ? (selected - 32).to_i64 : -1_i64
    src_idx = 0_i64
    dst_idx = 0_i64
    if vec_limit > 0
      mask_off = 0_i64
      asm("xorq $0, $0
           xorq $1, $1
           xorq $2, $2
           1:
           movl ($5, $2), %eax
           kmovd %eax, %k1
           popcntl %eax, %edx
           vmovdqu16 ($4, $0, 2), %zmm0
           vpcompressw %zmm0, %zmm1{%k1}{z}
           cmpq $7, $1
           jg 2f
           vmovdqu16 %zmm1, ($3, $1, 2)
           jmp 3f
           2:
           testl %edx, %edx
           jz 3f
           movq $$-1, %rax
           movl $$64, %ecx
           subl %edx, %ecx
           shrq %cl, %rax
           kmovd %eax, %k2
           vmovdqu16 %zmm1, ($3, $1, 2){%k2}
           3:
           addq %rdx, $1
           addq $$32, $0
           addq $$4, $2
           cmpq $6, $0
           jb 1b
           vzeroupper"
              : "=&r"(src_idx), "=&r"(dst_idx), "=&r"(mask_off)
              : "r"(dst), "r"(src), "r"(mask), "r"(vec_limit), "r"(safe_dst_limit)
              : "rax", "rcx", "rdx", "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "k1", "k2", "cc", "memory" : "volatile")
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

  @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl,+avx512vbmi2,+popcnt")]
  def self.expand_16_avx512(dst : Pointer(UInt16), src : Pointer(UInt16), mask : Pointer(UInt8), dst_len : Int32, src_len : Int32) : Int32
    vec_limit = (dst_len & ~31).to_i64
    safe_src_limit = src_len >= 32 ? (src_len - 32).to_i64 : -1_i64
    dst_idx = 0_i64
    src_idx = 0_i64
    if vec_limit > 0
      mask_off = 0_i64
      asm("xorq $0, $0
           xorq $1, $1
           xorq $2, $2
           1:
           movl ($5, $2), %eax
           kmovd %eax, %k1
           popcntl %eax, %edx
           cmpq $7, $1
           jg 2f
           vmovdqu16 ($4, $1, 2), %zmm0
           jmp 4f
           2:
           testl %edx, %edx
           jz 3f
           movq $$-1, %rax
           movl $$64, %ecx
           subl %edx, %ecx
           shrq %cl, %rax
           kmovd %eax, %k2
           vmovdqu16 ($4, $1, 2), %zmm0{%k2}{z}
           jmp 4f
           3:
           vpxord %zmm0, %zmm0, %zmm0
           4:
           vpexpandw %zmm0, %zmm1{%k1}{z}
           vmovdqu16 %zmm1, ($3, $0, 2)
           addq %rdx, $1
           addq $$32, $0
           addq $$4, $2
           cmpq $6, $0
           jb 1b
           vzeroupper"
              : "=&r"(dst_idx), "=&r"(src_idx), "=&r"(mask_off)
              : "r"(dst), "r"(src), "r"(mask), "r"(vec_limit), "r"(safe_src_limit)
              : "rax", "rcx", "rdx", "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "k1", "k2", "cc", "memory" : "volatile")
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

  @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl,+avx512vbmi2,+popcnt")]
  def self.compress_8_avx512(dst : Pointer(UInt8), src : Pointer(UInt8), mask : Pointer(UInt8), src_len : Int32, selected : Int32) : Int32
    vec_limit = (src_len & ~63).to_i64
    safe_dst_limit = selected >= 64 ? (selected - 64).to_i64 : -1_i64
    src_idx = 0_i64
    dst_idx = 0_i64
    if vec_limit > 0
      mask_off = 0_i64
      asm("xorq $0, $0
           xorq $1, $1
           xorq $2, $2
           1:
           movq ($5, $2), %rax
           kmovq %rax, %k1
           popcntq %rax, %rdx
           vmovdqu8 ($4, $0), %zmm0
           vpcompressb %zmm0, %zmm1{%k1}{z}
           cmpq $7, $1
           jg 2f
           vmovdqu8 %zmm1, ($3, $1)
           jmp 3f
           2:
           testq %rdx, %rdx
           jz 3f
           movq $$-1, %rax
           movl $$64, %ecx
           subl %edx, %ecx
           shrq %cl, %rax
           kmovq %rax, %k2
           vmovdqu8 %zmm1, ($3, $1){%k2}
           3:
           addq %rdx, $1
           addq $$64, $0
           addq $$8, $2
           cmpq $6, $0
           jb 1b
           vzeroupper"
              : "=&r"(src_idx), "=&r"(dst_idx), "=&r"(mask_off)
              : "r"(dst), "r"(src), "r"(mask), "r"(vec_limit), "r"(safe_dst_limit)
              : "rax", "rcx", "rdx", "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "k1", "k2", "cc", "memory" : "volatile")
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

  @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl,+avx512vbmi2,+popcnt")]
  def self.expand_8_avx512(dst : Pointer(UInt8), src : Pointer(UInt8), mask : Pointer(UInt8), dst_len : Int32, src_len : Int32) : Int32
    vec_limit = (dst_len & ~63).to_i64
    safe_src_limit = src_len >= 64 ? (src_len - 64).to_i64 : -1_i64
    dst_idx = 0_i64
    src_idx = 0_i64
    if vec_limit > 0
      mask_off = 0_i64
      asm("xorq $0, $0
           xorq $1, $1
           xorq $2, $2
           1:
           movq ($5, $2), %rax
           kmovq %rax, %k1
           popcntq %rax, %rdx
           cmpq $7, $1
           jg 2f
           vmovdqu8 ($4, $1), %zmm0
           jmp 4f
           2:
           testq %rdx, %rdx
           jz 3f
           movq $$-1, %rax
           movl $$64, %ecx
           subl %edx, %ecx
           shrq %cl, %rax
           kmovq %rax, %k2
           vmovdqu8 ($4, $1), %zmm0{%k2}{z}
           jmp 4f
           3:
           vpxord %zmm0, %zmm0, %zmm0
           4:
           vpexpandb %zmm0, %zmm1{%k1}{z}
           vmovdqu8 %zmm1, ($3, $0)
           addq %rdx, $1
           addq $$64, $0
           addq $$8, $2
           cmpq $6, $0
           jb 1b
           vzeroupper"
              : "=&r"(dst_idx), "=&r"(src_idx), "=&r"(mask_off)
              : "r"(dst), "r"(src), "r"(mask), "r"(vec_limit), "r"(safe_src_limit)
              : "rax", "rcx", "rdx", "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "k1", "k2", "cc", "memory" : "volatile")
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
