# Track 2 Wave 4: x86-64 branchless stream compaction (compress) and expansion (expand).
#
# Enforces:
# - Zen 4 rule: NEVER emit memory-destination vpcompress{b,w,d,q} or vcompress{ps,pd}.
#   Always reg-to-reg vpcompress* %zmm0, %zmm1{%k1}{z} + plain or masked vmovdqu*.
# - R8: safe_dst_limit is bounded by `selected` (NOT dst.size), keeping dst[selected...] untouched.
# - R9: BMI2+AVX2 8-bit compress uses exact AT&T pdepq/imulq/pextq operand order with zero LUT.
# - R13: Exact AVX-512 @[TargetFeature], safe k_out = n == 0 ? 0 : (~0_u64 >> (64 - n)),
#   "k1"/"k2" clobbers, and vzeroupper at the end of every AVX2/AVX-512 asm block.
# - R14: All shuffle LUTs are module-level private StaticArray constants passed via .to_unsafe.
# - R15: Mask and tight-fit src loads never read past buffer bounds.
module SIMD::X86::Compress
  # --- Compile-time StaticArray LUT generators (R14: zero runtime allocation) ---

  private macro build_lut_popcnt_8
    StaticArray[
      {% for m in 0...256 %}
        {% c = 0 %}
        {% for b in 0...8 %}
          {% if (m & (1 << b)) != 0 %}{% c += 1 %}{% end %}
        {% end %}
        {{c}}_u8,
      {% end %}
    ]
  end

  private macro build_lut_compress_8
    StaticArray[
      {% for m in 0...256 %}
        {% rank = 0 %}
        {% for b in 0...8 %}
          {% if (m & (1 << b)) != 0 %}
            {{b}}_u8,
            {% rank += 1 %}
          {% end %}
        {% end %}
        {% for _ in rank...8 %}
          0x80_u8,
        {% end %}
      {% end %}
    ]
  end

  private macro build_lut_expand_8
    StaticArray[
      {% for m in 0...256 %}
        {% rank = 0 %}
        {% for b in 0...8 %}
          {% if (m & (1 << b)) != 0 %}
            {{rank}}_u8,
            {% rank += 1 %}
          {% else %}
            0x80_u8,
          {% end %}
        {% end %}
      {% end %}
    ]
  end

  private macro build_lut_compress_16
    StaticArray[
      {% for m in 0...256 %}
        {% rank = 0 %}
        {% for b in 0...8 %}
          {% if (m & (1 << b)) != 0 %}
            {{b * 2}}_u8, {{b * 2 + 1}}_u8,
            {% rank += 1 %}
          {% end %}
        {% end %}
        {% for _ in rank...8 %}
          0x80_u8, 0x80_u8,
        {% end %}
      {% end %}
    ]
  end

  private macro build_lut_expand_16
    StaticArray[
      {% for m in 0...256 %}
        {% rank = 0 %}
        {% for b in 0...8 %}
          {% if (m & (1 << b)) != 0 %}
            {{rank * 2}}_u8, {{rank * 2 + 1}}_u8,
            {% rank += 1 %}
          {% else %}
            0x80_u8, 0x80_u8,
          {% end %}
        {% end %}
      {% end %}
    ]
  end

  private macro build_lut_compress_32_avx2
    StaticArray[
      {% for m in 0...256 %}
        {% rank = 0 %}
        {% for b in 0...8 %}
          {% if (m & (1 << b)) != 0 %}
            {{b}}_u8,
            {% rank += 1 %}
          {% end %}
        {% end %}
        {% for _ in rank...8 %}
          0_u8,
        {% end %}
      {% end %}
    ]
  end

  private macro build_lut_expand_32_avx2
    StaticArray[
      {% for m in 0...256 %}
        {% rank = 0 %}
        {% for b in 0...8 %}
          {% if (m & (1 << b)) != 0 %}
            {{rank}}_u8,
            {% rank += 1 %}
          {% else %}
            0_u8,
          {% end %}
        {% end %}
      {% end %}
    ]
  end

  private macro build_lut_expand_32_mask_avx2
    StaticArray[
      {% for m in 0...256 %}
        {% for b in 0...8 %}
          {% if (m & (1 << b)) != 0 %}
            0xff_u8,
          {% else %}
            0x00_u8,
          {% end %}
        {% end %}
      {% end %}
    ]
  end

  private macro build_lut_compress_64_avx2
    StaticArray[
      {% for m in 0...16 %}
        {% rank = 0 %}
        {% for b in 0...4 %}
          {% if (m & (1 << b)) != 0 %}
            {{b * 2}}_u32, {{b * 2 + 1}}_u32,
            {% rank += 1 %}
          {% end %}
        {% end %}
        {% for _ in rank...4 %}
          0_u32, 0_u32,
        {% end %}
      {% end %}
    ]
  end

  private macro build_lut_expand_64_avx2
    StaticArray[
      {% for m in 0...16 %}
        {% rank = 0 %}
        {% for b in 0...4 %}
          {% if (m & (1 << b)) != 0 %}
            {{rank * 2}}_u32, {{rank * 2 + 1}}_u32,
            {% rank += 1 %}
          {% else %}
            0_u32, 0_u32,
          {% end %}
        {% end %}
      {% end %}
    ]
  end

  private macro build_lut_expand_64_mask_avx2
    StaticArray[
      {% for m in 0...16 %}
        {% for b in 0...4 %}
          {% if (m & (1 << b)) != 0 %}
            0xffffffff_u32, 0xffffffff_u32,
          {% else %}
            0_u32, 0_u32,
          {% end %}
        {% end %}
      {% end %}
    ]
  end

  private macro build_lut_compress_32_ssse3
    StaticArray[
      {% for m in 0...16 %}
        {% rank = 0 %}
        {% for b in 0...4 %}
          {% if (m & (1 << b)) != 0 %}
            {{b * 4}}_u8, {{b * 4 + 1}}_u8, {{b * 4 + 2}}_u8, {{b * 4 + 3}}_u8,
            {% rank += 1 %}
          {% end %}
        {% end %}
        {% for _ in rank...4 %}
          0x80_u8, 0x80_u8, 0x80_u8, 0x80_u8,
        {% end %}
      {% end %}
    ]
  end

  private macro build_lut_expand_32_ssse3
    StaticArray[
      {% for m in 0...16 %}
        {% rank = 0 %}
        {% for b in 0...4 %}
          {% if (m & (1 << b)) != 0 %}
            {{rank * 4}}_u8, {{rank * 4 + 1}}_u8, {{rank * 4 + 2}}_u8, {{rank * 4 + 3}}_u8,
            {% rank += 1 %}
          {% else %}
            0x80_u8, 0x80_u8, 0x80_u8, 0x80_u8,
          {% end %}
        {% end %}
      {% end %}
    ]
  end

  private macro build_lut_compress_64_ssse3
    StaticArray[
      {% for m in 0...4 %}
        {% rank = 0 %}
        {% for b in 0...2 %}
          {% if (m & (1 << b)) != 0 %}
            {{b * 8}}_u8, {{b * 8 + 1}}_u8, {{b * 8 + 2}}_u8, {{b * 8 + 3}}_u8,
            {{b * 8 + 4}}_u8, {{b * 8 + 5}}_u8, {{b * 8 + 6}}_u8, {{b * 8 + 7}}_u8,
            {% rank += 1 %}
          {% end %}
        {% end %}
        {% for _ in rank...2 %}
          0x80_u8, 0x80_u8, 0x80_u8, 0x80_u8, 0x80_u8, 0x80_u8, 0x80_u8, 0x80_u8,
        {% end %}
      {% end %}
    ]
  end

  private macro build_lut_expand_64_ssse3
    StaticArray[
      {% for m in 0...4 %}
        {% rank = 0 %}
        {% for b in 0...2 %}
          {% if (m & (1 << b)) != 0 %}
            {{rank * 8}}_u8, {{rank * 8 + 1}}_u8, {{rank * 8 + 2}}_u8, {{rank * 8 + 3}}_u8,
            {{rank * 8 + 4}}_u8, {{rank * 8 + 5}}_u8, {{rank * 8 + 6}}_u8, {{rank * 8 + 7}}_u8,
            {% rank += 1 %}
          {% else %}
            0x80_u8, 0x80_u8, 0x80_u8, 0x80_u8, 0x80_u8, 0x80_u8, 0x80_u8, 0x80_u8,
          {% end %}
        {% end %}
      {% end %}
    ]
  end

  private LUT_POPCNT_8            = build_lut_popcnt_8
  private LUT_COMPRESS_8          = build_lut_compress_8
  private LUT_EXPAND_8            = build_lut_expand_8
  private LUT_COMPRESS_16         = build_lut_compress_16
  private LUT_EXPAND_16           = build_lut_expand_16
  private LUT_COMPRESS_32_AVX2    = build_lut_compress_32_avx2
  private LUT_EXPAND_32_AVX2      = build_lut_expand_32_avx2
  private LUT_EXPAND_32_MASK_AVX2 = build_lut_expand_32_mask_avx2
  private LUT_COMPRESS_64_AVX2    = build_lut_compress_64_avx2
  private LUT_EXPAND_64_AVX2      = build_lut_expand_64_avx2
  private LUT_EXPAND_64_MASK_AVX2 = build_lut_expand_64_mask_avx2
  private LUT_COMPRESS_32_SSSE3   = build_lut_compress_32_ssse3
  private LUT_EXPAND_32_SSSE3     = build_lut_expand_32_ssse3
  private LUT_COMPRESS_64_SSSE3   = build_lut_compress_64_ssse3
  private LUT_EXPAND_64_SSSE3     = build_lut_expand_64_ssse3

  # R15: 8-byte popcntq loads ONLY while byte_idx + 8 <= mask.size; trailing 0..7 bytes byte-by-byte.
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
  # AVX-512 Kernels (Zen 4 rule: reg-to-reg vpcompress* + plain/masked store)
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

  # =========================================================================
  # AVX2 Kernels (R8, R9, R13 vzeroupper, R14 StaticArray LUTs)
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

  # R9: Zero-LUT BMI2+AVX2 8-bit compress with exact AT&T pdepq/imulq/pextq operand order.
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

  # =========================================================================
  # SSSE3 Kernels (pshufb + module-level StaticArray LUTs)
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
