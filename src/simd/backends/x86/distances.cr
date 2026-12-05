# Track 4 Wave 4: x86-64 SIMD Bit-Vector & Byte Hamming Distance Kernels.
#
# Implements AVX-512VPOPCNTDQ/BITALG/BW, AVX2 Mula nibble-LUT, SSSE3, SSE2, and POPCNT.

module SIMD::X86::Distances
  # Module-level zero-allocation StaticArray LUTs (R14).
  private LUT_POPCNT_4BIT_32 = StaticArray[
    0_u8, 1_u8, 1_u8, 2_u8, 1_u8, 2_u8, 2_u8, 3_u8,
    1_u8, 2_u8, 2_u8, 3_u8, 2_u8, 3_u8, 3_u8, 4_u8,
    0_u8, 1_u8, 1_u8, 2_u8, 1_u8, 2_u8, 2_u8, 3_u8,
    1_u8, 2_u8, 2_u8, 3_u8, 2_u8, 3_u8, 3_u8, 4_u8,
  ]

  private MASK_0F_32 = StaticArray[
    0x0f_u8, 0x0f_u8, 0x0f_u8, 0x0f_u8, 0x0f_u8, 0x0f_u8, 0x0f_u8, 0x0f_u8,
    0x0f_u8, 0x0f_u8, 0x0f_u8, 0x0f_u8, 0x0f_u8, 0x0f_u8, 0x0f_u8, 0x0f_u8,
    0x0f_u8, 0x0f_u8, 0x0f_u8, 0x0f_u8, 0x0f_u8, 0x0f_u8, 0x0f_u8, 0x0f_u8,
    0x0f_u8, 0x0f_u8, 0x0f_u8, 0x0f_u8, 0x0f_u8, 0x0f_u8, 0x0f_u8, 0x0f_u8,
  ]

  @[TargetFeature("+popcnt")]
  def self.popcnt64_hw(x : UInt64) : UInt64
    res = 0_u64
    asm("popcntq $1, $0"
            : "=&r"(res)
            : "r"(x)
            : "cc")
    res
  end

  @[TargetFeature("+popcnt")]
  def self.hamming_bits_popcnt(a : Pointer(UInt8), b : Pointer(UInt8), nbytes : UInt64) : UInt64
    total = 0_u64
    i = 0_u64
    limit = nbytes & ~7_u64
    while i < limit
      va = (a + i).as(Pointer(UInt64)).value
      vb = (b + i).as(Pointer(UInt64)).value
      total &+= popcnt64_hw(va ^ vb)
      i &+= 8_u64
    end
    while i < nbytes
      total &+= popcnt64_hw((a[i] ^ b[i]).to_u64)
      i &+= 1_u64
    end
    total
  end

  @[TargetFeature("+popcnt")]
  def self.bit_set_counts_popcnt(a : Pointer(UInt8), b : Pointer(UInt8), nbytes : UInt64) : {UInt64, UInt64}
    inter = 0_u64
    uni = 0_u64
    i = 0_u64
    limit = nbytes & ~7_u64
    while i < limit
      va = (a + i).as(Pointer(UInt64)).value
      vb = (b + i).as(Pointer(UInt64)).value
      inter &+= popcnt64_hw(va & vb)
      uni &+= popcnt64_hw(va | vb)
      i &+= 8_u64
    end
    while i < nbytes
      ba = a[i].to_u64
      bb = b[i].to_u64
      inter &+= popcnt64_hw(ba & bb)
      uni &+= popcnt64_hw(ba | bb)
      i &+= 1_u64
    end
    {inter, uni}
  end

  # --- AVX-512VPOPCNTDQ + BITALG: hamming_bits & bit_set_counts ---

  @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl,+avx512vpopcntdq,+avx512bitalg")]
  def self.hamming_bits_avx512(a : Pointer(UInt8), b : Pointer(UInt8), nbytes : UInt64) : UInt64
    limit = nbytes & ~63_u64
    rem = nbytes & 63_u64
    total = 0_u64
    idx = 0_u64
    tmp = 0_u64
    asm("vpxorq %zmm2, %zmm2, %zmm2
         xorq $1, $1
         cmpq $5, $1
         jae 2f
         1:
         vmovdqu64 ($3, $1), %zmm0
         vpxorq ($4, $1), %zmm0, %zmm0
         vpopcntq %zmm0, %zmm0
         vpaddq %zmm0, %zmm2, %zmm2
         addq $$64, $1
         cmpq $5, $1
         jb 1b
         2:
         testq %rcx, %rcx
         jz 3f
         movq $$1, $2
         shlq %cl, $2
         subq $$1, $2
         kmovq $2, %k1
         vmovdqu8 ($3, $1), %zmm0\x7b%k1}{z}
         vmovdqu8 ($4, $1), %zmm1\x7b%k1}{z}
         vpxorq %zmm1, %zmm0, %zmm0
         vpopcntb %zmm0, %zmm0
         vpxorq %zmm3, %zmm3, %zmm3
         vpsadbw %zmm3, %zmm0, %zmm0
         vpaddq %zmm0, %zmm2, %zmm2
         3:
         vextracti64x4 $$1, %zmm2, %ymm3
         vpaddq %ymm3, %ymm2, %ymm2
         vextracti128 $$1, %ymm2, %xmm3
         vpaddq %xmm3, %xmm2, %xmm2
         vpsrldq $$8, %xmm2, %xmm3
         vpaddq %xmm3, %xmm2, %xmm2
         vmovq %xmm2, $0
         vzeroupper"
            : "=&r"(total), "=&r"(idx), "=&r"(tmp)
            : "r"(a), "r"(b), "r"(limit), "{rcx}"(rem)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "k1", "cc", "memory" : "volatile")
    total
  end

  @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl,+avx512vpopcntdq,+avx512bitalg")]
  def self.bit_set_counts_avx512(a : Pointer(UInt8), b : Pointer(UInt8), nbytes : UInt64) : {UInt64, UInt64}
    limit = nbytes & ~63_u64
    rem = nbytes & 63_u64
    inter = 0_u64
    uni = 0_u64
    idx = 0_u64
    tmp = 0_u64
    asm("vpxorq %zmm4, %zmm4, %zmm4
         vpxorq %zmm5, %zmm5, %zmm5
         xorq $2, $2
         cmpq $6, $2
         jae 2f
         1:
         vmovdqu64 ($4, $2), %zmm0
         vmovdqu64 ($5, $2), %zmm1
         vpandq %zmm1, %zmm0, %zmm2
         vporq %zmm1, %zmm0, %zmm3
         vpopcntq %zmm2, %zmm2
         vpopcntq %zmm3, %zmm3
         vpaddq %zmm2, %zmm4, %zmm4
         vpaddq %zmm3, %zmm5, %zmm5
         addq $$64, $2
         cmpq $6, $2
         jb 1b
         2:
         testq %rcx, %rcx
         jz 3f
         movq $$1, $3
         shlq %cl, $3
         subq $$1, $3
         kmovq $3, %k1
         vmovdqu8 ($4, $2), %zmm0\x7b%k1}{z}
         vmovdqu8 ($5, $2), %zmm1\x7b%k1}{z}
         vpandq %zmm1, %zmm0, %zmm2
         vporq %zmm1, %zmm0, %zmm3
         vpopcntb %zmm2, %zmm2
         vpopcntb %zmm3, %zmm3
         vpxorq %zmm0, %zmm0, %zmm0
         vpsadbw %zmm0, %zmm2, %zmm2
         vpsadbw %zmm0, %zmm3, %zmm3
         vpaddq %zmm2, %zmm4, %zmm4
         vpaddq %zmm3, %zmm5, %zmm5
         3:
         vextracti64x4 $$1, %zmm4, %ymm2
         vpaddq %ymm2, %ymm4, %ymm4
         vextracti128 $$1, %ymm4, %xmm2
         vpaddq %xmm2, %xmm4, %xmm4
         vpsrldq $$8, %xmm4, %xmm2
         vpaddq %xmm2, %xmm4, %xmm4
         vmovq %xmm4, $0
         vextracti64x4 $$1, %zmm5, %ymm3
         vpaddq %ymm3, %ymm5, %ymm5
         vextracti128 $$1, %ymm5, %xmm3
         vpaddq %xmm3, %xmm5, %xmm5
         vpsrldq $$8, %xmm5, %xmm3
         vpaddq %xmm3, %xmm5, %xmm5
         vmovq %xmm5, $1
         vzeroupper"
            : "=&r"(inter), "=&r"(uni), "=&r"(idx), "=&r"(tmp)
            : "r"(a), "r"(b), "r"(limit), "{rcx}"(rem)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "k1", "cc", "memory" : "volatile")
    {inter, uni}
  end

  # --- AVX2 Mula vpshufb nibble-LUT (flushing every 16 vectors <= 31 cap, A6) ---

  @[TargetFeature("+avx2")]
  def self.hamming_bits_avx2(a : Pointer(UInt8), b : Pointer(UInt8), nbytes : UInt64) : UInt64
    vec_limit = nbytes & ~31_u64
    total = 0_u64
    if vec_limit > 0_u64
      lut = LUT_POPCNT_4BIT_32.to_unsafe
      mask = MASK_0F_32.to_unsafe
      idx = 0_u64
      chunk_end = 0_u64
      asm("vmovdqu ($6), %ymm6
           vmovdqu ($7), %ymm7
           vpxor %ymm5, %ymm5, %ymm5
           vpxor %ymm3, %ymm3, %ymm3
           xorq $1, $1
           1:
           leaq 512($1), $2
           cmpq $5, $2
           cmovaq $5, $2
           vpxor %ymm4, %ymm4, %ymm4
           2:
           vmovdqu ($3, $1), %ymm0
           vpxor ($4, $1), %ymm0, %ymm0
           vpand %ymm7, %ymm0, %ymm1
           vpsrlw $$4, %ymm0, %ymm2
           vpand %ymm7, %ymm2, %ymm2
           vpshufb %ymm1, %ymm6, %ymm1
           vpshufb %ymm2, %ymm6, %ymm2
           vpaddb %ymm2, %ymm1, %ymm1
           vpaddb %ymm1, %ymm4, %ymm4
           addq $$32, $1
           cmpq $2, $1
           jb 2b
           vpsadbw %ymm3, %ymm4, %ymm4
           vpaddq %ymm4, %ymm5, %ymm5
           cmpq $5, $1
           jb 1b
           vextracti128 $$1, %ymm5, %xmm4
           vpaddq %xmm4, %xmm5, %xmm5
           vpsrldq $$8, %xmm5, %xmm4
           vpaddq %xmm4, %xmm5, %xmm5
           vmovq %xmm5, $0
           vzeroupper"
              : "=&r"(total), "=&r"(idx), "=&r"(chunk_end)
              : "r"(a), "r"(b), "r"(vec_limit), "r"(lut), "r"(mask)
              : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    end
    rem = nbytes &- vec_limit
    if rem > 0_u64
      tail = CPU.popcnt? ? hamming_bits_popcnt(a + vec_limit, b + vec_limit, rem) : SIMD::Scalar::Distances.hamming_bits_swar(a + vec_limit, b + vec_limit, rem)
      total &+= tail
    end
    total
  end

  @[TargetFeature("+avx2")]
  def self.bit_set_counts_avx2(a : Pointer(UInt8), b : Pointer(UInt8), nbytes : UInt64) : {UInt64, UInt64}
    vec_limit = nbytes & ~31_u64
    inter = 0_u64
    uni = 0_u64
    if vec_limit > 0_u64
      lut = LUT_POPCNT_4BIT_32.to_unsafe
      mask = MASK_0F_32.to_unsafe
      idx = 0_u64
      chunk_end = 0_u64
      asm("vmovdqu ($7), %ymm8
           vmovdqu ($8), %ymm9
           vpxor %ymm10, %ymm10, %ymm10
           vpxor %ymm6, %ymm6, %ymm6
           vpxor %ymm7, %ymm7, %ymm7
           xorq $2, $2
           1:
           leaq 512($2), $3
           cmpq $6, $3
           cmovaq $6, $3
           vpxor %ymm4, %ymm4, %ymm4
           vpxor %ymm5, %ymm5, %ymm5
           2:
           vmovdqu ($4, $2), %ymm0
           vmovdqu ($5, $2), %ymm1
           vpand %ymm1, %ymm0, %ymm2
           vpor %ymm1, %ymm0, %ymm3
           vpand %ymm9, %ymm2, %ymm0
           vpsrlw $$4, %ymm2, %ymm2
           vpand %ymm9, %ymm2, %ymm2
           vpshufb %ymm0, %ymm8, %ymm0
           vpshufb %ymm2, %ymm8, %ymm2
           vpaddb %ymm2, %ymm0, %ymm0
           vpaddb %ymm0, %ymm4, %ymm4
           vpand %ymm9, %ymm3, %ymm1
           vpsrlw $$4, %ymm3, %ymm3
           vpand %ymm9, %ymm3, %ymm3
           vpshufb %ymm1, %ymm8, %ymm1
           vpshufb %ymm3, %ymm8, %ymm3
           vpaddb %ymm3, %ymm1, %ymm1
           vpaddb %ymm1, %ymm5, %ymm5
           addq $$32, $2
           cmpq $3, $2
           jb 2b
           vpsadbw %ymm10, %ymm4, %ymm4
           vpsadbw %ymm10, %ymm5, %ymm5
           vpaddq %ymm4, %ymm6, %ymm6
           vpaddq %ymm5, %ymm7, %ymm7
           cmpq $6, $2
           jb 1b
           vextracti128 $$1, %ymm6, %xmm4
           vpaddq %xmm4, %xmm6, %xmm6
           vpsrldq $$8, %xmm6, %xmm4
           vpaddq %xmm4, %xmm6, %xmm6
           vmovq %xmm6, $0
           vextracti128 $$1, %ymm7, %xmm5
           vpaddq %xmm5, %xmm7, %xmm7
           vpsrldq $$8, %xmm7, %xmm5
           vpaddq %xmm5, %xmm7, %xmm7
           vmovq %xmm7, $1
           vzeroupper"
              : "=&r"(inter), "=&r"(uni), "=&r"(idx), "=&r"(chunk_end)
              : "r"(a), "r"(b), "r"(vec_limit), "r"(lut), "r"(mask)
              : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    end
    rem = nbytes &- vec_limit
    if rem > 0_u64
      ti, tu = CPU.popcnt? ? bit_set_counts_popcnt(a + vec_limit, b + vec_limit, rem) : SIMD::Scalar::Distances.bit_set_counts_swar(a + vec_limit, b + vec_limit, rem)
      inter &+= ti
      uni &+= tu
    end
    {inter, uni}
  end

  # --- SSSE3 Mula pshufb nibble-LUT (flushing every 16 vectors <= 31 cap, A6) ---

  @[TargetFeature("+ssse3")]
  def self.hamming_bits_ssse3(a : Pointer(UInt8), b : Pointer(UInt8), nbytes : UInt64) : UInt64
    vec_limit = nbytes & ~15_u64
    total = 0_u64
    if vec_limit > 0_u64
      lut = LUT_POPCNT_4BIT_32.to_unsafe
      mask = MASK_0F_32.to_unsafe
      idx = 0_u64
      chunk_end = 0_u64
      asm("movdqu ($6), %xmm6
           movdqu ($7), %xmm7
           pxor %xmm5, %xmm5
           pxor %xmm3, %xmm3
           xorq $1, $1
           1:
           leaq 256($1), $2
           cmpq $5, $2
           cmovaq $5, $2
           pxor %xmm4, %xmm4
           2:
           movdqu ($3, $1), %xmm0
           movdqu ($4, $1), %xmm1
           pxor %xmm1, %xmm0
           movdqa %xmm0, %xmm2
           pand %xmm7, %xmm0
           psrlw $$4, %xmm2
           pand %xmm7, %xmm2
           movdqa %xmm6, %xmm1
           pshufb %xmm0, %xmm1
           movdqa %xmm6, %xmm0
           pshufb %xmm2, %xmm0
           paddb %xmm0, %xmm1
           paddb %xmm1, %xmm4
           addq $$16, $1
           cmpq $2, $1
           jb 2b
           psadbw %xmm3, %xmm4
           paddq %xmm4, %xmm5
           cmpq $5, $1
           jb 1b
           movdqa %xmm5, %xmm4
           psrldq $$8, %xmm4
           paddq %xmm4, %xmm5
           movq %xmm5, $0"
              : "=&r"(total), "=&r"(idx), "=&r"(chunk_end)
              : "r"(a), "r"(b), "r"(vec_limit), "r"(lut), "r"(mask)
              : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "cc", "memory" : "volatile")
    end
    rem = nbytes &- vec_limit
    if rem > 0_u64
      tail = CPU.popcnt? ? hamming_bits_popcnt(a + vec_limit, b + vec_limit, rem) : SIMD::Scalar::Distances.hamming_bits_swar(a + vec_limit, b + vec_limit, rem)
      total &+= tail
    end
    total
  end

  @[TargetFeature("+ssse3")]
  def self.bit_set_counts_ssse3(a : Pointer(UInt8), b : Pointer(UInt8), nbytes : UInt64) : {UInt64, UInt64}
    vec_limit = nbytes & ~15_u64
    inter = 0_u64
    uni = 0_u64
    if vec_limit > 0_u64
      lut = LUT_POPCNT_4BIT_32.to_unsafe
      mask = MASK_0F_32.to_unsafe
      idx = 0_u64
      chunk_end = 0_u64
      asm("movdqu ($7), %xmm8
           movdqu ($8), %xmm9
           pxor %xmm10, %xmm10
           pxor %xmm6, %xmm6
           pxor %xmm7, %xmm7
           xorq $2, $2
           1:
           leaq 256($2), $3
           cmpq $6, $3
           cmovaq $6, $3
           pxor %xmm4, %xmm4
           pxor %xmm5, %xmm5
           2:
           movdqu ($4, $2), %xmm0
           movdqu ($5, $2), %xmm1
           movdqa %xmm0, %xmm2
           pand %xmm1, %xmm2
           por %xmm1, %xmm0
           movdqa %xmm2, %xmm3
           pand %xmm9, %xmm2
           psrlw $$4, %xmm3
           pand %xmm9, %xmm3
           movdqa %xmm8, %xmm1
           pshufb %xmm2, %xmm1
           movdqa %xmm8, %xmm2
           pshufb %xmm3, %xmm2
           paddb %xmm2, %xmm1
           paddb %xmm1, %xmm4
           movdqa %xmm0, %xmm3
           pand %xmm9, %xmm0
           psrlw $$4, %xmm3
           pand %xmm9, %xmm3
           movdqa %xmm8, %xmm1
           pshufb %xmm0, %xmm1
           movdqa %xmm8, %xmm0
           pshufb %xmm3, %xmm0
           paddb %xmm0, %xmm1
           paddb %xmm1, %xmm5
           addq $$16, $2
           cmpq $3, $2
           jb 2b
           psadbw %xmm10, %xmm4
           psadbw %xmm10, %xmm5
           paddq %xmm4, %xmm6
           paddq %xmm5, %xmm7
           cmpq $6, $2
           jb 1b
           movdqa %xmm6, %xmm4
           psrldq $$8, %xmm4
           paddq %xmm4, %xmm6
           movq %xmm6, $0
           movdqa %xmm7, %xmm5
           psrldq $$8, %xmm5
           paddq %xmm5, %xmm7
           movq %xmm7, $1"
              : "=&r"(inter), "=&r"(uni), "=&r"(idx), "=&r"(chunk_end)
              : "r"(a), "r"(b), "r"(vec_limit), "r"(lut), "r"(mask)
              : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "cc", "memory" : "volatile")
    end
    rem = nbytes &- vec_limit
    if rem > 0_u64
      ti, tu = CPU.popcnt? ? bit_set_counts_popcnt(a + vec_limit, b + vec_limit, rem) : SIMD::Scalar::Distances.bit_set_counts_swar(a + vec_limit, b + vec_limit, rem)
      inter &+= ti
      uni &+= tu
    end
    {inter, uni}
  end

  # --- hamming_bytes: AVX-512BW (+POPCNT and SWAR), AVX2 (+POPCNT and SWAR), SSE2 (+POPCNT and SWAR) ---

  @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl,+popcnt")]
  def self.hamming_bytes_avx512_popcnt(a : Pointer(UInt8), b : Pointer(UInt8), nbytes : UInt64) : UInt64
    vec_limit = nbytes & ~63_u64
    total = 0_u64
    if vec_limit > 0_u64
      idx = 0_u64
      tmp = 0_u64
      asm("xorq $0, $0
           xorq $1, $1
           1:
           vmovdqu8 ($3, $1), %zmm0
           vpcmpneqb ($4, $1), %zmm0, %k1
           kmovq %k1, $2
           popcntq $2, $2
           addq $2, $0
           addq $$64, $1
           cmpq $5, $1
           jb 1b
           vzeroupper"
              : "=&r"(total), "=&r"(idx), "=&r"(tmp)
              : "r"(a), "r"(b), "r"(vec_limit)
              : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "k1", "cc", "memory" : "volatile")
    end
    if vec_limit < nbytes
      total &+= SIMD::Scalar::Distances.hamming_bytes_scalar(a + vec_limit, b + vec_limit, nbytes &- vec_limit)
    end
    total
  end

  # R9: AVX-512BW SWAR fallback when `!CPU.popcnt?` (zero `popcntq` emitted).
  @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl")]
  def self.hamming_bytes_avx512_swar(a : Pointer(UInt8), b : Pointer(UInt8), nbytes : UInt64) : UInt64
    vec_limit = nbytes & ~63_u64
    total = 0_u64
    idx = 0_u64
    while idx < vec_limit
      mask = 0_u64
      asm("vmovdqu8 ($1), %zmm0
           vpcmpneqb ($2), %zmm0, %k1
           kmovq %k1, $0
           vzeroupper"
              : "=&r"(mask)
              : "r"(a + idx), "r"(b + idx)
              : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "k1", "memory" : "volatile")
      total &+= SIMD::Scalar::Distances.swar_popcnt64(mask)
      idx &+= 64_u64
    end
    if vec_limit < nbytes
      total &+= SIMD::Scalar::Distances.hamming_bytes_scalar(a + vec_limit, b + vec_limit, nbytes &- vec_limit)
    end
    total
  end

  @[TargetFeature("+avx2,+popcnt")]
  def self.hamming_bytes_avx2_popcnt(a : Pointer(UInt8), b : Pointer(UInt8), nbytes : UInt64) : UInt64
    vec_limit = nbytes & ~31_u64
    total = 0_u64
    if vec_limit > 0_u64
      idx = 0_u64
      asm("xorq $0, $0
           xorq $1, $1
           1:
           vmovdqu ($2, $1), %ymm0
           vpcmpeqb ($3, $1), %ymm0, %ymm0
           vpmovmskb %ymm0, %eax
           notl %eax
           popcntl %eax, %eax
           addq %rax, $0
           addq $$32, $1
           cmpq $4, $1
           jb 1b
           vzeroupper"
              : "=&r"(total), "=&r"(idx)
              : "r"(a), "r"(b), "r"(vec_limit)
              : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "rax", "cc", "memory" : "volatile")
    end
    if vec_limit < nbytes
      total &+= SIMD::Scalar::Distances.hamming_bytes_scalar(a + vec_limit, b + vec_limit, nbytes &- vec_limit)
    end
    total
  end

  @[TargetFeature("+avx2")]
  def self.hamming_bytes_avx2_swar(a : Pointer(UInt8), b : Pointer(UInt8), nbytes : UInt64) : UInt64
    vec_limit = nbytes & ~31_u64
    total = 0_u64
    idx = 0_u64
    while idx < vec_limit
      eq_mask = 0_u32
      asm("vmovdqu ($1), %ymm0
           vpcmpeqb ($2), %ymm0, %ymm0
           vpmovmskb %ymm0, $0
           vzeroupper"
              : "=&r"(eq_mask)
              : "r"(a + idx), "r"(b + idx)
              : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "memory" : "volatile")
      neq_mask = (~eq_mask).to_u64
      total &+= SIMD::Scalar::Distances.swar_popcnt64(neq_mask)
      idx &+= 32_u64
    end
    if vec_limit < nbytes
      total &+= SIMD::Scalar::Distances.hamming_bytes_scalar(a + vec_limit, b + vec_limit, nbytes &- vec_limit)
    end
    total
  end

  @[TargetFeature("+popcnt")]
  def self.hamming_bytes_sse2_popcnt(a : Pointer(UInt8), b : Pointer(UInt8), nbytes : UInt64) : UInt64
    vec_limit = nbytes & ~15_u64
    total = 0_u64
    if vec_limit > 0_u64
      idx = 0_u64
      asm("xorq $0, $0
           xorq $1, $1
           1:
           movdqu ($2, $1), %xmm0
           movdqu ($3, $1), %xmm1
           pcmpeqb %xmm1, %xmm0
           pmovmskb %xmm0, %eax
           xorl $$0xFFFF, %eax
           popcntl %eax, %eax
           addq %rax, $0
           addq $$16, $1
           cmpq $4, $1
           jb 1b"
              : "=&r"(total), "=&r"(idx)
              : "r"(a), "r"(b), "r"(vec_limit)
              : "rax", "xmm0", "xmm1", "cc", "memory" : "volatile")
    end
    if vec_limit < nbytes
      total &+= SIMD::Scalar::Distances.hamming_bytes_scalar(a + vec_limit, b + vec_limit, nbytes &- vec_limit)
    end
    total
  end

  def self.hamming_bytes_sse2_swar(a : Pointer(UInt8), b : Pointer(UInt8), nbytes : UInt64) : UInt64
    vec_limit = nbytes & ~15_u64
    total = 0_u64
    idx = 0_u64
    while idx < vec_limit
      eq_mask = 0_u32
      asm("movdqu ($1), %xmm0
           movdqu ($2), %xmm1
           pcmpeqb %xmm1, %xmm0
           pmovmskb %xmm0, $0"
              : "=&r"(eq_mask)
              : "r"(a + idx), "r"(b + idx)
              : "xmm0", "xmm1", "memory" : "volatile")
      neq_mask = (eq_mask ^ 0xFFFF_u32).to_u64
      total &+= SIMD::Scalar::Distances.swar_popcnt64(neq_mask)
      idx &+= 16_u64
    end
    if vec_limit < nbytes
      total &+= SIMD::Scalar::Distances.hamming_bytes_scalar(a + vec_limit, b + vec_limit, nbytes &- vec_limit)
    end
    total
  end
end

# Track 4 Expansion · Lane 1: Vectorized Float32 & Float64 Distance Kernels.
#
# Implements AVX-512F+FMA (2x unrolled), AVX2+FMA (2x unrolled), AVX2 non-FMA,
# and SSE2 for dot product, squared L2 distance, and fused 3-accumulator cosine parts.
module SIMD::X86::Distances
  # ---------------------------------------------------------------------------
  # Float32 Dot Product
  # ---------------------------------------------------------------------------

  @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl,+fma")]
  def self.dot_f32_avx512_fma(a : Pointer(Float32), b : Pointer(Float32), len : Int32) : Float32
    vec_limit = len & ~15
    acc = 0.0_f32
    if vec_limit > 0
      main_limit = (len & ~31).to_i64
      vec_limit_i64 = vec_limit.to_i64
      bits = 0_u32
      idx = 0_i64
      asm("vxorps %xmm0, %xmm0, %xmm0
           vxorps %xmm1, %xmm1, %xmm1
           xorq $1, $1
           cmpq $4, $1
           jae 2f
           1:
           vmovups ($2, $1, 4), %zmm2
           vmovups 64($2, $1, 4), %zmm3
           vfmadd231ps ($3, $1, 4), %zmm2, %zmm0
           vfmadd231ps 64($3, $1, 4), %zmm3, %zmm1
           addq $$32, $1
           cmpq $4, $1
           jb 1b
           2:
           cmpq $5, $1
           jae 3f
           vmovups ($2, $1, 4), %zmm2
           vfmadd231ps ($3, $1, 4), %zmm2, %zmm0
           3:
           vaddps %zmm1, %zmm0, %zmm0
           vextractf32x8 $$1, %zmm0, %ymm2
           vaddps %ymm2, %ymm0, %ymm0
           vextractf128 $$1, %ymm0, %xmm2
           vaddps %xmm2, %xmm0, %xmm0
           vmovhlps %xmm0, %xmm0, %xmm2
           vaddps %xmm2, %xmm0, %xmm0
           vshufps $$0x55, %xmm0, %xmm0, %xmm2
           vaddss %xmm2, %xmm0, %xmm0
           vmovd %xmm0, $0
           vzeroupper"
              : "=&r"(bits), "=&r"(idx)
              : "r"(a), "r"(b), "r"(main_limit), "r"(vec_limit_i64)
              : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
      acc = bits.unsafe_as(Float32)
    end
    i = vec_limit
    while i < len
      acc += a[i] * b[i]
      i += 1
    end
    acc
  end

  @[TargetFeature("+avx2,+fma")]
  def self.dot_f32_avx2_fma(a : Pointer(Float32), b : Pointer(Float32), len : Int32) : Float32
    vec_limit = len & ~7
    acc = 0.0_f32
    if vec_limit > 0
      main_limit = (len & ~15).to_i64
      vec_limit_i64 = vec_limit.to_i64
      bits = 0_u32
      idx = 0_i64
      asm("vxorps %xmm0, %xmm0, %xmm0
           vxorps %xmm1, %xmm1, %xmm1
           xorq $1, $1
           cmpq $4, $1
           jae 2f
           1:
           vmovups ($2, $1, 4), %ymm2
           vmovups 32($2, $1, 4), %ymm3
           vfmadd231ps ($3, $1, 4), %ymm2, %ymm0
           vfmadd231ps 32($3, $1, 4), %ymm3, %ymm1
           addq $$16, $1
           cmpq $4, $1
           jb 1b
           2:
           cmpq $5, $1
           jae 3f
           vmovups ($2, $1, 4), %ymm2
           vfmadd231ps ($3, $1, 4), %ymm2, %ymm0
           3:
           vaddps %ymm1, %ymm0, %ymm0
           vextractf128 $$1, %ymm0, %xmm2
           vaddps %xmm2, %xmm0, %xmm0
           vmovhlps %xmm0, %xmm0, %xmm2
           vaddps %xmm2, %xmm0, %xmm0
           vshufps $$0x55, %xmm0, %xmm0, %xmm2
           vaddss %xmm2, %xmm0, %xmm0
           vmovd %xmm0, $0
           vzeroupper"
              : "=&r"(bits), "=&r"(idx)
              : "r"(a), "r"(b), "r"(main_limit), "r"(vec_limit_i64)
              : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
      acc = bits.unsafe_as(Float32)
    end
    i = vec_limit
    while i < len
      acc += a[i] * b[i]
      i += 1
    end
    acc
  end

  @[TargetFeature("+avx2")]
  def self.dot_f32_avx2(a : Pointer(Float32), b : Pointer(Float32), len : Int32) : Float32
    vec_limit = len & ~7
    acc = 0.0_f32
    if vec_limit > 0
      main_limit = (len & ~15).to_i64
      vec_limit_i64 = vec_limit.to_i64
      bits = 0_u32
      idx = 0_i64
      asm("vxorps %xmm0, %xmm0, %xmm0
           vxorps %xmm1, %xmm1, %xmm1
           xorq $1, $1
           cmpq $4, $1
           jae 2f
           1:
           vmovups ($2, $1, 4), %ymm2
           vmovups 32($2, $1, 4), %ymm3
           vmulps ($3, $1, 4), %ymm2, %ymm2
           vmulps 32($3, $1, 4), %ymm3, %ymm3
           vaddps %ymm2, %ymm0, %ymm0
           vaddps %ymm3, %ymm1, %ymm1
           addq $$16, $1
           cmpq $4, $1
           jb 1b
           2:
           cmpq $5, $1
           jae 3f
           vmovups ($2, $1, 4), %ymm2
           vmulps ($3, $1, 4), %ymm2, %ymm2
           vaddps %ymm2, %ymm0, %ymm0
           3:
           vaddps %ymm1, %ymm0, %ymm0
           vextractf128 $$1, %ymm0, %xmm2
           vaddps %xmm2, %xmm0, %xmm0
           vmovhlps %xmm0, %xmm0, %xmm2
           vaddps %xmm2, %xmm0, %xmm0
           vshufps $$0x55, %xmm0, %xmm0, %xmm2
           vaddss %xmm2, %xmm0, %xmm0
           vmovd %xmm0, $0
           vzeroupper"
              : "=&r"(bits), "=&r"(idx)
              : "r"(a), "r"(b), "r"(main_limit), "r"(vec_limit_i64)
              : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
      acc = bits.unsafe_as(Float32)
    end
    i = vec_limit
    while i < len
      acc += a[i] * b[i]
      i += 1
    end
    acc
  end

  def self.dot_f32_sse2(a : Pointer(Float32), b : Pointer(Float32), len : Int32) : Float32
    vec_limit = len & ~3
    acc = 0.0_f32
    if vec_limit > 0
      main_limit = (len & ~7).to_i64
      vec_limit_i64 = vec_limit.to_i64
      bits = 0_u32
      idx = 0_i64
      asm("xorps %xmm0, %xmm0
           xorps %xmm1, %xmm1
           xorq $1, $1
           cmpq $4, $1
           jae 2f
           1:
           movups ($2, $1, 4), %xmm2
           movups ($3, $1, 4), %xmm3
           movups 16($2, $1, 4), %xmm4
           movups 16($3, $1, 4), %xmm5
           mulps %xmm3, %xmm2
           mulps %xmm5, %xmm4
           addps %xmm2, %xmm0
           addps %xmm4, %xmm1
           addq $$8, $1
           cmpq $4, $1
           jb 1b
           2:
           cmpq $5, $1
           jae 3f
           movups ($2, $1, 4), %xmm2
           movups ($3, $1, 4), %xmm3
           mulps %xmm3, %xmm2
           addps %xmm2, %xmm0
           3:
           addps %xmm1, %xmm0
           movhlps %xmm0, %xmm2
           addps %xmm2, %xmm0
           movaps %xmm0, %xmm2
           shufps $$0x55, %xmm2, %xmm2
           addss %xmm2, %xmm0
           movd %xmm0, $0"
              : "=&r"(bits), "=&r"(idx)
              : "r"(a), "r"(b), "r"(main_limit), "r"(vec_limit_i64)
              : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "cc", "memory" : "volatile")
      acc = bits.unsafe_as(Float32)
    end
    i = vec_limit
    while i < len
      acc += a[i] * b[i]
      i += 1
    end
    acc
  end

  # ---------------------------------------------------------------------------
  # Float64 Dot Product
  # ---------------------------------------------------------------------------

  @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl,+fma")]
  def self.dot_f64_avx512_fma(a : Pointer(Float64), b : Pointer(Float64), len : Int32) : Float64
    vec_limit = len & ~7
    acc = 0.0_f64
    if vec_limit > 0
      main_limit = (len & ~15).to_i64
      vec_limit_i64 = vec_limit.to_i64
      bits = 0_u64
      idx = 0_i64
      asm("vxorpd %xmm0, %xmm0, %xmm0
           vxorpd %xmm1, %xmm1, %xmm1
           xorq $1, $1
           cmpq $4, $1
           jae 2f
           1:
           vmovupd ($2, $1, 8), %zmm2
           vmovupd 64($2, $1, 8), %zmm3
           vfmadd231pd ($3, $1, 8), %zmm2, %zmm0
           vfmadd231pd 64($3, $1, 8), %zmm3, %zmm1
           addq $$16, $1
           cmpq $4, $1
           jb 1b
           2:
           cmpq $5, $1
           jae 3f
           vmovupd ($2, $1, 8), %zmm2
           vfmadd231pd ($3, $1, 8), %zmm2, %zmm0
           3:
           vaddpd %zmm1, %zmm0, %zmm0
           vextractf64x4 $$1, %zmm0, %ymm2
           vaddpd %ymm2, %ymm0, %ymm0
           vextractf128 $$1, %ymm0, %xmm2
           vaddpd %xmm2, %xmm0, %xmm0
           vunpckhpd %xmm0, %xmm0, %xmm2
           vaddsd %xmm2, %xmm0, %xmm0
           vmovq %xmm0, $0
           vzeroupper"
              : "=&r"(bits), "=&r"(idx)
              : "r"(a), "r"(b), "r"(main_limit), "r"(vec_limit_i64)
              : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
      acc = bits.unsafe_as(Float64)
    end
    i = vec_limit
    while i < len
      acc += a[i] * b[i]
      i += 1
    end
    acc
  end

  @[TargetFeature("+avx2,+fma")]
  def self.dot_f64_avx2_fma(a : Pointer(Float64), b : Pointer(Float64), len : Int32) : Float64
    vec_limit = len & ~3
    acc = 0.0_f64
    if vec_limit > 0
      main_limit = (len & ~7).to_i64
      vec_limit_i64 = vec_limit.to_i64
      bits = 0_u64
      idx = 0_i64
      asm("vxorpd %xmm0, %xmm0, %xmm0
           vxorpd %xmm1, %xmm1, %xmm1
           xorq $1, $1
           cmpq $4, $1
           jae 2f
           1:
           vmovupd ($2, $1, 8), %ymm2
           vmovupd 32($2, $1, 8), %ymm3
           vfmadd231pd ($3, $1, 8), %ymm2, %ymm0
           vfmadd231pd 32($3, $1, 8), %ymm3, %ymm1
           addq $$8, $1
           cmpq $4, $1
           jb 1b
           2:
           cmpq $5, $1
           jae 3f
           vmovupd ($2, $1, 8), %ymm2
           vfmadd231pd ($3, $1, 8), %ymm2, %ymm0
           3:
           vaddpd %ymm1, %ymm0, %ymm0
           vextractf128 $$1, %ymm0, %xmm2
           vaddpd %xmm2, %xmm0, %xmm0
           vunpckhpd %xmm0, %xmm0, %xmm2
           vaddsd %xmm2, %xmm0, %xmm0
           vmovq %xmm0, $0
           vzeroupper"
              : "=&r"(bits), "=&r"(idx)
              : "r"(a), "r"(b), "r"(main_limit), "r"(vec_limit_i64)
              : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
      acc = bits.unsafe_as(Float64)
    end
    i = vec_limit
    while i < len
      acc += a[i] * b[i]
      i += 1
    end
    acc
  end

  @[TargetFeature("+avx2")]
  def self.dot_f64_avx2(a : Pointer(Float64), b : Pointer(Float64), len : Int32) : Float64
    vec_limit = len & ~3
    acc = 0.0_f64
    if vec_limit > 0
      main_limit = (len & ~7).to_i64
      vec_limit_i64 = vec_limit.to_i64
      bits = 0_u64
      idx = 0_i64
      asm("vxorpd %xmm0, %xmm0, %xmm0
           vxorpd %xmm1, %xmm1, %xmm1
           xorq $1, $1
           cmpq $4, $1
           jae 2f
           1:
           vmovupd ($2, $1, 8), %ymm2
           vmovupd 32($2, $1, 8), %ymm3
           vmulpd ($3, $1, 8), %ymm2, %ymm2
           vmulpd 32($3, $1, 8), %ymm3, %ymm3
           vaddpd %ymm2, %ymm0, %ymm0
           vaddpd %ymm3, %ymm1, %ymm1
           addq $$8, $1
           cmpq $4, $1
           jb 1b
           2:
           cmpq $5, $1
           jae 3f
           vmovupd ($2, $1, 8), %ymm2
           vmulpd ($3, $1, 8), %ymm2, %ymm2
           vaddpd %ymm2, %ymm0, %ymm0
           3:
           vaddpd %ymm1, %ymm0, %ymm0
           vextractf128 $$1, %ymm0, %xmm2
           vaddpd %xmm2, %xmm0, %xmm0
           vunpckhpd %xmm0, %xmm0, %xmm2
           vaddsd %xmm2, %xmm0, %xmm0
           vmovq %xmm0, $0
           vzeroupper"
              : "=&r"(bits), "=&r"(idx)
              : "r"(a), "r"(b), "r"(main_limit), "r"(vec_limit_i64)
              : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
      acc = bits.unsafe_as(Float64)
    end
    i = vec_limit
    while i < len
      acc += a[i] * b[i]
      i += 1
    end
    acc
  end

  def self.dot_f64_sse2(a : Pointer(Float64), b : Pointer(Float64), len : Int32) : Float64
    vec_limit = len & ~1
    acc = 0.0_f64
    if vec_limit > 0
      main_limit = (len & ~3).to_i64
      vec_limit_i64 = vec_limit.to_i64
      bits = 0_u64
      idx = 0_i64
      asm("xorpd %xmm0, %xmm0
           xorpd %xmm1, %xmm1
           xorq $1, $1
           cmpq $4, $1
           jae 2f
           1:
           movupd ($2, $1, 8), %xmm2
           movupd ($3, $1, 8), %xmm3
           movupd 16($2, $1, 8), %xmm4
           movupd 16($3, $1, 8), %xmm5
           mulpd %xmm3, %xmm2
           mulpd %xmm5, %xmm4
           addpd %xmm2, %xmm0
           addpd %xmm4, %xmm1
           addq $$4, $1
           cmpq $4, $1
           jb 1b
           2:
           cmpq $5, $1
           jae 3f
           movupd ($2, $1, 8), %xmm2
           movupd ($3, $1, 8), %xmm3
           mulpd %xmm3, %xmm2
           addpd %xmm2, %xmm0
           3:
           addpd %xmm1, %xmm0
           movapd %xmm0, %xmm2
           unpckhpd %xmm2, %xmm2
           addsd %xmm2, %xmm0
           movq %xmm0, $0"
              : "=&r"(bits), "=&r"(idx)
              : "r"(a), "r"(b), "r"(main_limit), "r"(vec_limit_i64)
              : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "cc", "memory" : "volatile")
      acc = bits.unsafe_as(Float64)
    end
    i = vec_limit
    while i < len
      acc += a[i] * b[i]
      i += 1
    end
    acc
  end

  # ---------------------------------------------------------------------------
  # Float32 Squared L2 Distance
  # ---------------------------------------------------------------------------

  @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl,+fma")]
  def self.l2_squared_f32_avx512_fma(a : Pointer(Float32), b : Pointer(Float32), len : Int32) : Float32
    vec_limit = len & ~15
    acc = 0.0_f32
    if vec_limit > 0
      main_limit = (len & ~31).to_i64
      vec_limit_i64 = vec_limit.to_i64
      bits = 0_u32
      idx = 0_i64
      asm("vxorps %xmm0, %xmm0, %xmm0
           vxorps %xmm1, %xmm1, %xmm1
           xorq $1, $1
           cmpq $4, $1
           jae 2f
           1:
           vmovups ($2, $1, 4), %zmm2
           vmovups 64($2, $1, 4), %zmm3
           vsubps ($3, $1, 4), %zmm2, %zmm2
           vsubps 64($3, $1, 4), %zmm3, %zmm3
           vfmadd231ps %zmm2, %zmm2, %zmm0
           vfmadd231ps %zmm3, %zmm3, %zmm1
           addq $$32, $1
           cmpq $4, $1
           jb 1b
           2:
           cmpq $5, $1
           jae 3f
           vmovups ($2, $1, 4), %zmm2
           vsubps ($3, $1, 4), %zmm2, %zmm2
           vfmadd231ps %zmm2, %zmm2, %zmm0
           3:
           vaddps %zmm1, %zmm0, %zmm0
           vextractf32x8 $$1, %zmm0, %ymm2
           vaddps %ymm2, %ymm0, %ymm0
           vextractf128 $$1, %ymm0, %xmm2
           vaddps %xmm2, %xmm0, %xmm0
           vmovhlps %xmm0, %xmm0, %xmm2
           vaddps %xmm2, %xmm0, %xmm0
           vshufps $$0x55, %xmm0, %xmm0, %xmm2
           vaddss %xmm2, %xmm0, %xmm0
           vmovd %xmm0, $0
           vzeroupper"
              : "=&r"(bits), "=&r"(idx)
              : "r"(a), "r"(b), "r"(main_limit), "r"(vec_limit_i64)
              : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
      acc = bits.unsafe_as(Float32)
    end
    i = vec_limit
    while i < len
      diff = a[i] - b[i]
      acc += diff * diff
      i += 1
    end
    acc
  end

  @[TargetFeature("+avx2,+fma")]
  def self.l2_squared_f32_avx2_fma(a : Pointer(Float32), b : Pointer(Float32), len : Int32) : Float32
    vec_limit = len & ~7
    acc = 0.0_f32
    if vec_limit > 0
      main_limit = (len & ~15).to_i64
      vec_limit_i64 = vec_limit.to_i64
      bits = 0_u32
      idx = 0_i64
      asm("vxorps %xmm0, %xmm0, %xmm0
           vxorps %xmm1, %xmm1, %xmm1
           xorq $1, $1
           cmpq $4, $1
           jae 2f
           1:
           vmovups ($2, $1, 4), %ymm2
           vmovups 32($2, $1, 4), %ymm3
           vsubps ($3, $1, 4), %ymm2, %ymm2
           vsubps 32($3, $1, 4), %ymm3, %ymm3
           vfmadd231ps %ymm2, %ymm2, %ymm0
           vfmadd231ps %ymm3, %ymm3, %ymm1
           addq $$16, $1
           cmpq $4, $1
           jb 1b
           2:
           cmpq $5, $1
           jae 3f
           vmovups ($2, $1, 4), %ymm2
           vsubps ($3, $1, 4), %ymm2, %ymm2
           vfmadd231ps %ymm2, %ymm2, %ymm0
           3:
           vaddps %ymm1, %ymm0, %ymm0
           vextractf128 $$1, %ymm0, %xmm2
           vaddps %xmm2, %xmm0, %xmm0
           vmovhlps %xmm0, %xmm0, %xmm2
           vaddps %xmm2, %xmm0, %xmm0
           vshufps $$0x55, %xmm0, %xmm0, %xmm2
           vaddss %xmm2, %xmm0, %xmm0
           vmovd %xmm0, $0
           vzeroupper"
              : "=&r"(bits), "=&r"(idx)
              : "r"(a), "r"(b), "r"(main_limit), "r"(vec_limit_i64)
              : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
      acc = bits.unsafe_as(Float32)
    end
    i = vec_limit
    while i < len
      diff = a[i] - b[i]
      acc += diff * diff
      i += 1
    end
    acc
  end

  @[TargetFeature("+avx2")]
  def self.l2_squared_f32_avx2(a : Pointer(Float32), b : Pointer(Float32), len : Int32) : Float32
    vec_limit = len & ~7
    acc = 0.0_f32
    if vec_limit > 0
      main_limit = (len & ~15).to_i64
      vec_limit_i64 = vec_limit.to_i64
      bits = 0_u32
      idx = 0_i64
      asm("vxorps %xmm0, %xmm0, %xmm0
           vxorps %xmm1, %xmm1, %xmm1
           xorq $1, $1
           cmpq $4, $1
           jae 2f
           1:
           vmovups ($2, $1, 4), %ymm2
           vmovups 32($2, $1, 4), %ymm3
           vsubps ($3, $1, 4), %ymm2, %ymm2
           vsubps 32($3, $1, 4), %ymm3, %ymm3
           vmulps %ymm2, %ymm2, %ymm2
           vmulps %ymm3, %ymm3, %ymm3
           vaddps %ymm2, %ymm0, %ymm0
           vaddps %ymm3, %ymm1, %ymm1
           addq $$16, $1
           cmpq $4, $1
           jb 1b
           2:
           cmpq $5, $1
           jae 3f
           vmovups ($2, $1, 4), %ymm2
           vsubps ($3, $1, 4), %ymm2, %ymm2
           vmulps %ymm2, %ymm2, %ymm2
           vaddps %ymm2, %ymm0, %ymm0
           3:
           vaddps %ymm1, %ymm0, %ymm0
           vextractf128 $$1, %ymm0, %xmm2
           vaddps %xmm2, %xmm0, %xmm0
           vmovhlps %xmm0, %xmm0, %xmm2
           vaddps %xmm2, %xmm0, %xmm0
           vshufps $$0x55, %xmm0, %xmm0, %xmm2
           vaddss %xmm2, %xmm0, %xmm0
           vmovd %xmm0, $0
           vzeroupper"
              : "=&r"(bits), "=&r"(idx)
              : "r"(a), "r"(b), "r"(main_limit), "r"(vec_limit_i64)
              : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
      acc = bits.unsafe_as(Float32)
    end
    i = vec_limit
    while i < len
      diff = a[i] - b[i]
      acc += diff * diff
      i += 1
    end
    acc
  end

  def self.l2_squared_f32_sse2(a : Pointer(Float32), b : Pointer(Float32), len : Int32) : Float32
    vec_limit = len & ~3
    acc = 0.0_f32
    if vec_limit > 0
      main_limit = (len & ~7).to_i64
      vec_limit_i64 = vec_limit.to_i64
      bits = 0_u32
      idx = 0_i64
      asm("xorps %xmm0, %xmm0
           xorps %xmm1, %xmm1
           xorq $1, $1
           cmpq $4, $1
           jae 2f
           1:
           movups ($2, $1, 4), %xmm2
           movups ($3, $1, 4), %xmm3
           movups 16($2, $1, 4), %xmm4
           movups 16($3, $1, 4), %xmm5
           subps %xmm3, %xmm2
           subps %xmm5, %xmm4
           mulps %xmm2, %xmm2
           mulps %xmm4, %xmm4
           addps %xmm2, %xmm0
           addps %xmm4, %xmm1
           addq $$8, $1
           cmpq $4, $1
           jb 1b
           2:
           cmpq $5, $1
           jae 3f
           movups ($2, $1, 4), %xmm2
           movups ($3, $1, 4), %xmm3
           subps %xmm3, %xmm2
           mulps %xmm2, %xmm2
           addps %xmm2, %xmm0
           3:
           addps %xmm1, %xmm0
           movhlps %xmm0, %xmm2
           addps %xmm2, %xmm0
           movaps %xmm0, %xmm2
           shufps $$0x55, %xmm2, %xmm2
           addss %xmm2, %xmm0
           movd %xmm0, $0"
              : "=&r"(bits), "=&r"(idx)
              : "r"(a), "r"(b), "r"(main_limit), "r"(vec_limit_i64)
              : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "cc", "memory" : "volatile")
      acc = bits.unsafe_as(Float32)
    end
    i = vec_limit
    while i < len
      diff = a[i] - b[i]
      acc += diff * diff
      i += 1
    end
    acc
  end

  # ---------------------------------------------------------------------------
  # Float64 Squared L2 Distance
  # ---------------------------------------------------------------------------

  @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl,+fma")]
  def self.l2_squared_f64_avx512_fma(a : Pointer(Float64), b : Pointer(Float64), len : Int32) : Float64
    vec_limit = len & ~7
    acc = 0.0_f64
    if vec_limit > 0
      main_limit = (len & ~15).to_i64
      vec_limit_i64 = vec_limit.to_i64
      bits = 0_u64
      idx = 0_i64
      asm("vxorpd %xmm0, %xmm0, %xmm0
           vxorpd %xmm1, %xmm1, %xmm1
           xorq $1, $1
           cmpq $4, $1
           jae 2f
           1:
           vmovupd ($2, $1, 8), %zmm2
           vmovupd 64($2, $1, 8), %zmm3
           vsubpd ($3, $1, 8), %zmm2, %zmm2
           vsubpd 64($3, $1, 8), %zmm3, %zmm3
           vfmadd231pd %zmm2, %zmm2, %zmm0
           vfmadd231pd %zmm3, %zmm3, %zmm1
           addq $$16, $1
           cmpq $4, $1
           jb 1b
           2:
           cmpq $5, $1
           jae 3f
           vmovupd ($2, $1, 8), %zmm2
           vsubpd ($3, $1, 8), %zmm2, %zmm2
           vfmadd231pd %zmm2, %zmm2, %zmm0
           3:
           vaddpd %zmm1, %zmm0, %zmm0
           vextractf64x4 $$1, %zmm0, %ymm2
           vaddpd %ymm2, %ymm0, %ymm0
           vextractf128 $$1, %ymm0, %xmm2
           vaddpd %xmm2, %xmm0, %xmm0
           vunpckhpd %xmm0, %xmm0, %xmm2
           vaddsd %xmm2, %xmm0, %xmm0
           vmovq %xmm0, $0
           vzeroupper"
              : "=&r"(bits), "=&r"(idx)
              : "r"(a), "r"(b), "r"(main_limit), "r"(vec_limit_i64)
              : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
      acc = bits.unsafe_as(Float64)
    end
    i = vec_limit
    while i < len
      diff = a[i] - b[i]
      acc += diff * diff
      i += 1
    end
    acc
  end

  @[TargetFeature("+avx2,+fma")]
  def self.l2_squared_f64_avx2_fma(a : Pointer(Float64), b : Pointer(Float64), len : Int32) : Float64
    vec_limit = len & ~3
    acc = 0.0_f64
    if vec_limit > 0
      main_limit = (len & ~7).to_i64
      vec_limit_i64 = vec_limit.to_i64
      bits = 0_u64
      idx = 0_i64
      asm("vxorpd %xmm0, %xmm0, %xmm0
           vxorpd %xmm1, %xmm1, %xmm1
           xorq $1, $1
           cmpq $4, $1
           jae 2f
           1:
           vmovupd ($2, $1, 8), %ymm2
           vmovupd 32($2, $1, 8), %ymm3
           vsubpd ($3, $1, 8), %ymm2, %ymm2
           vsubpd 32($3, $1, 8), %ymm3, %ymm3
           vfmadd231pd %ymm2, %ymm2, %ymm0
           vfmadd231pd %ymm3, %ymm3, %ymm1
           addq $$8, $1
           cmpq $4, $1
           jb 1b
           2:
           cmpq $5, $1
           jae 3f
           vmovupd ($2, $1, 8), %ymm2
           vsubpd ($3, $1, 8), %ymm2, %ymm2
           vfmadd231pd %ymm2, %ymm2, %ymm0
           3:
           vaddpd %ymm1, %ymm0, %ymm0
           vextractf128 $$1, %ymm0, %xmm2
           vaddpd %xmm2, %xmm0, %xmm0
           vunpckhpd %xmm0, %xmm0, %xmm2
           vaddsd %xmm2, %xmm0, %xmm0
           vmovq %xmm0, $0
           vzeroupper"
              : "=&r"(bits), "=&r"(idx)
              : "r"(a), "r"(b), "r"(main_limit), "r"(vec_limit_i64)
              : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
      acc = bits.unsafe_as(Float64)
    end
    i = vec_limit
    while i < len
      diff = a[i] - b[i]
      acc += diff * diff
      i += 1
    end
    acc
  end

  @[TargetFeature("+avx2")]
  def self.l2_squared_f64_avx2(a : Pointer(Float64), b : Pointer(Float64), len : Int32) : Float64
    vec_limit = len & ~3
    acc = 0.0_f64
    if vec_limit > 0
      main_limit = (len & ~7).to_i64
      vec_limit_i64 = vec_limit.to_i64
      bits = 0_u64
      idx = 0_i64
      asm("vxorpd %xmm0, %xmm0, %xmm0
           vxorpd %xmm1, %xmm1, %xmm1
           xorq $1, $1
           cmpq $4, $1
           jae 2f
           1:
           vmovupd ($2, $1, 8), %ymm2
           vmovupd 32($2, $1, 8), %ymm3
           vsubpd ($3, $1, 8), %ymm2, %ymm2
           vsubpd 32($3, $1, 8), %ymm3, %ymm3
           vmulpd %ymm2, %ymm2, %ymm2
           vmulpd %ymm3, %ymm3, %ymm3
           vaddpd %ymm2, %ymm0, %ymm0
           vaddpd %ymm3, %ymm1, %ymm1
           addq $$8, $1
           cmpq $4, $1
           jb 1b
           2:
           cmpq $5, $1
           jae 3f
           vmovupd ($2, $1, 8), %ymm2
           vsubpd ($3, $1, 8), %ymm2, %ymm2
           vmulpd %ymm2, %ymm2, %ymm2
           vaddpd %ymm2, %ymm0, %ymm0
           3:
           vaddpd %ymm1, %ymm0, %ymm0
           vextractf128 $$1, %ymm0, %xmm2
           vaddpd %xmm2, %xmm0, %xmm0
           vunpckhpd %xmm0, %xmm0, %xmm2
           vaddsd %xmm2, %xmm0, %xmm0
           vmovq %xmm0, $0
           vzeroupper"
              : "=&r"(bits), "=&r"(idx)
              : "r"(a), "r"(b), "r"(main_limit), "r"(vec_limit_i64)
              : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
      acc = bits.unsafe_as(Float64)
    end
    i = vec_limit
    while i < len
      diff = a[i] - b[i]
      acc += diff * diff
      i += 1
    end
    acc
  end

  def self.l2_squared_f64_sse2(a : Pointer(Float64), b : Pointer(Float64), len : Int32) : Float64
    vec_limit = len & ~1
    acc = 0.0_f64
    if vec_limit > 0
      main_limit = (len & ~3).to_i64
      vec_limit_i64 = vec_limit.to_i64
      bits = 0_u64
      idx = 0_i64
      asm("xorpd %xmm0, %xmm0
           xorpd %xmm1, %xmm1
           xorq $1, $1
           cmpq $4, $1
           jae 2f
           1:
           movupd ($2, $1, 8), %xmm2
           movupd ($3, $1, 8), %xmm3
           movupd 16($2, $1, 8), %xmm4
           movupd 16($3, $1, 8), %xmm5
           subpd %xmm3, %xmm2
           subpd %xmm5, %xmm4
           mulpd %xmm2, %xmm2
           mulpd %xmm4, %xmm4
           addpd %xmm2, %xmm0
           addpd %xmm4, %xmm1
           addq $$4, $1
           cmpq $4, $1
           jb 1b
           2:
           cmpq $5, $1
           jae 3f
           movupd ($2, $1, 8), %xmm2
           movupd ($3, $1, 8), %xmm3
           subpd %xmm3, %xmm2
           mulpd %xmm2, %xmm2
           addpd %xmm2, %xmm0
           3:
           addpd %xmm1, %xmm0
           movapd %xmm0, %xmm2
           unpckhpd %xmm2, %xmm2
           addsd %xmm2, %xmm0
           movq %xmm0, $0"
              : "=&r"(bits), "=&r"(idx)
              : "r"(a), "r"(b), "r"(main_limit), "r"(vec_limit_i64)
              : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "cc", "memory" : "volatile")
      acc = bits.unsafe_as(Float64)
    end
    i = vec_limit
    while i < len
      diff = a[i] - b[i]
      acc += diff * diff
      i += 1
    end
    acc
  end

  # ---------------------------------------------------------------------------
  # Float32 Fused 3-Accumulator Cosine Parts {dot, norm_a_sq, norm_b_sq}
  # Widens Float32 loads to Float64 before accumulation to match scalar range/precision.
  # ---------------------------------------------------------------------------

  @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl,+fma")]
  def self.cosine_parts_f32_avx512_fma(a : Pointer(Float32), b : Pointer(Float32), len : Int32) : {Float64, Float64, Float64}
    vec_limit = len & ~7
    dot = 0.0_f64
    na = 0.0_f64
    nb = 0.0_f64
    if vec_limit > 0
      main_limit = (len & ~15).to_i64
      vec_limit_i64 = vec_limit.to_i64
      dot_bits = 0_u64
      na_bits = 0_u64
      nb_bits = 0_u64
      idx = 0_i64
      asm("vxorpd %xmm0, %xmm0, %xmm0
           vxorpd %xmm1, %xmm1, %xmm1
           vxorpd %xmm2, %xmm2, %xmm2
           vxorpd %xmm3, %xmm3, %xmm3
           vxorpd %xmm4, %xmm4, %xmm4
           vxorpd %xmm5, %xmm5, %xmm5
           xorq $3, $3
           cmpq $6, $3
           jae 2f
           1:
           vmovups ($4, $3, 4), %ymm6
           vcvtps2pd %ymm6, %zmm6
           vmovups ($5, $3, 4), %ymm7
           vcvtps2pd %ymm7, %zmm7
           vmovups 32($4, $3, 4), %ymm8
           vcvtps2pd %ymm8, %zmm8
           vmovups 32($5, $3, 4), %ymm9
           vcvtps2pd %ymm9, %zmm9
           vfmadd231pd %zmm7, %zmm6, %zmm0
           vfmadd231pd %zmm6, %zmm6, %zmm2
           vfmadd231pd %zmm7, %zmm7, %zmm4
           vfmadd231pd %zmm9, %zmm8, %zmm1
           vfmadd231pd %zmm8, %zmm8, %zmm3
           vfmadd231pd %zmm9, %zmm9, %zmm5
           addq $$16, $3
           cmpq $6, $3
           jb 1b
           2:
           cmpq $7, $3
           jae 3f
           vmovups ($4, $3, 4), %ymm6
           vcvtps2pd %ymm6, %zmm6
           vmovups ($5, $3, 4), %ymm7
           vcvtps2pd %ymm7, %zmm7
           vfmadd231pd %zmm7, %zmm6, %zmm0
           vfmadd231pd %zmm6, %zmm6, %zmm2
           vfmadd231pd %zmm7, %zmm7, %zmm4
           3:
           vaddpd %zmm1, %zmm0, %zmm0
           vaddpd %zmm3, %zmm2, %zmm2
           vaddpd %zmm5, %zmm4, %zmm4
           vextractf64x4 $$1, %zmm0, %ymm6
           vaddpd %ymm6, %ymm0, %ymm0
           vextractf128 $$1, %ymm0, %xmm6
           vaddpd %xmm6, %xmm0, %xmm0
           vunpckhpd %xmm0, %xmm0, %xmm6
           vaddsd %xmm6, %xmm0, %xmm0
           vmovq %xmm0, $0
           vextractf64x4 $$1, %zmm2, %ymm6
           vaddpd %ymm6, %ymm2, %ymm2
           vextractf128 $$1, %ymm2, %xmm6
           vaddpd %xmm6, %xmm2, %xmm2
           vunpckhpd %xmm2, %xmm2, %xmm6
           vaddsd %xmm6, %xmm2, %xmm2
           vmovq %xmm2, $1
           vextractf64x4 $$1, %zmm4, %ymm6
           vaddpd %ymm6, %ymm4, %ymm4
           vextractf128 $$1, %ymm4, %xmm6
           vaddpd %xmm6, %xmm4, %xmm4
           vunpckhpd %xmm4, %xmm4, %xmm6
           vaddsd %xmm6, %xmm4, %xmm4
           vmovq %xmm4, $2
           vzeroupper"
              : "=&r"(dot_bits), "=&r"(na_bits), "=&r"(nb_bits), "=&r"(idx)
              : "r"(a), "r"(b), "r"(main_limit), "r"(vec_limit_i64)
              : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
      dot = dot_bits.unsafe_as(Float64)
      na = na_bits.unsafe_as(Float64)
      nb = nb_bits.unsafe_as(Float64)
    end
    i = vec_limit
    while i < len
      va = a[i].to_f64
      vb = b[i].to_f64
      dot += va * vb
      na += va * va
      nb += vb * vb
      i += 1
    end
    {dot, na, nb}
  end

  @[TargetFeature("+avx2,+fma")]
  def self.cosine_parts_f32_avx2_fma(a : Pointer(Float32), b : Pointer(Float32), len : Int32) : {Float64, Float64, Float64}
    vec_limit = len & ~3
    dot = 0.0_f64
    na = 0.0_f64
    nb = 0.0_f64
    if vec_limit > 0
      main_limit = (len & ~7).to_i64
      vec_limit_i64 = vec_limit.to_i64
      dot_bits = 0_u64
      na_bits = 0_u64
      nb_bits = 0_u64
      idx = 0_i64
      asm("vxorpd %xmm0, %xmm0, %xmm0
           vxorpd %xmm1, %xmm1, %xmm1
           vxorpd %xmm2, %xmm2, %xmm2
           vxorpd %xmm3, %xmm3, %xmm3
           vxorpd %xmm4, %xmm4, %xmm4
           vxorpd %xmm5, %xmm5, %xmm5
           xorq $3, $3
           cmpq $6, $3
           jae 2f
           1:
           vmovups ($4, $3, 4), %xmm6
           vcvtps2pd %xmm6, %ymm6
           vmovups ($5, $3, 4), %xmm7
           vcvtps2pd %xmm7, %ymm7
           vmovups 16($4, $3, 4), %xmm8
           vcvtps2pd %xmm8, %ymm8
           vmovups 16($5, $3, 4), %xmm9
           vcvtps2pd %xmm9, %ymm9
           vfmadd231pd %ymm7, %ymm6, %ymm0
           vfmadd231pd %ymm6, %ymm6, %ymm2
           vfmadd231pd %ymm7, %ymm7, %ymm4
           vfmadd231pd %ymm9, %ymm8, %ymm1
           vfmadd231pd %ymm8, %ymm8, %ymm3
           vfmadd231pd %ymm9, %ymm9, %ymm5
           addq $$8, $3
           cmpq $6, $3
           jb 1b
           2:
           cmpq $7, $3
           jae 3f
           vmovups ($4, $3, 4), %xmm6
           vcvtps2pd %xmm6, %ymm6
           vmovups ($5, $3, 4), %xmm7
           vcvtps2pd %xmm7, %ymm7
           vfmadd231pd %ymm7, %ymm6, %ymm0
           vfmadd231pd %ymm6, %ymm6, %ymm2
           vfmadd231pd %ymm7, %ymm7, %ymm4
           3:
           vaddpd %ymm1, %ymm0, %ymm0
           vaddpd %ymm3, %ymm2, %ymm2
           vaddpd %ymm5, %ymm4, %ymm4
           vextractf128 $$1, %ymm0, %xmm6
           vaddpd %xmm6, %xmm0, %xmm0
           vunpckhpd %xmm0, %xmm0, %xmm6
           vaddsd %xmm6, %xmm0, %xmm0
           vmovq %xmm0, $0
           vextractf128 $$1, %ymm2, %xmm6
           vaddpd %xmm6, %xmm2, %xmm2
           vunpckhpd %xmm2, %xmm2, %xmm6
           vaddsd %xmm6, %xmm2, %xmm2
           vmovq %xmm2, $1
           vextractf128 $$1, %ymm4, %xmm6
           vaddpd %xmm6, %xmm4, %xmm4
           vunpckhpd %xmm4, %xmm4, %xmm6
           vaddsd %xmm6, %xmm4, %xmm4
           vmovq %xmm4, $2
           vzeroupper"
              : "=&r"(dot_bits), "=&r"(na_bits), "=&r"(nb_bits), "=&r"(idx)
              : "r"(a), "r"(b), "r"(main_limit), "r"(vec_limit_i64)
              : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
      dot = dot_bits.unsafe_as(Float64)
      na = na_bits.unsafe_as(Float64)
      nb = nb_bits.unsafe_as(Float64)
    end
    i = vec_limit
    while i < len
      va = a[i].to_f64
      vb = b[i].to_f64
      dot += va * vb
      na += va * va
      nb += vb * vb
      i += 1
    end
    {dot, na, nb}
  end

  @[TargetFeature("+avx2")]
  def self.cosine_parts_f32_avx2(a : Pointer(Float32), b : Pointer(Float32), len : Int32) : {Float64, Float64, Float64}
    vec_limit = len & ~3
    dot = 0.0_f64
    na = 0.0_f64
    nb = 0.0_f64
    if vec_limit > 0
      main_limit = (len & ~7).to_i64
      vec_limit_i64 = vec_limit.to_i64
      dot_bits = 0_u64
      na_bits = 0_u64
      nb_bits = 0_u64
      idx = 0_i64
      asm("vxorpd %xmm0, %xmm0, %xmm0
           vxorpd %xmm1, %xmm1, %xmm1
           vxorpd %xmm2, %xmm2, %xmm2
           vxorpd %xmm3, %xmm3, %xmm3
           vxorpd %xmm4, %xmm4, %xmm4
           vxorpd %xmm5, %xmm5, %xmm5
           xorq $3, $3
           cmpq $6, $3
           jae 2f
           1:
           vmovups ($4, $3, 4), %xmm6
           vcvtps2pd %xmm6, %ymm6
           vmovups ($5, $3, 4), %xmm7
           vcvtps2pd %xmm7, %ymm7
           vmovups 16($4, $3, 4), %xmm8
           vcvtps2pd %xmm8, %ymm8
           vmovups 16($5, $3, 4), %xmm9
           vcvtps2pd %xmm9, %ymm9
           vmulpd %ymm7, %ymm6, %ymm10
           vaddpd %ymm10, %ymm0, %ymm0
           vmulpd %ymm6, %ymm6, %ymm10
           vaddpd %ymm10, %ymm2, %ymm2
           vmulpd %ymm7, %ymm7, %ymm10
           vaddpd %ymm10, %ymm4, %ymm4
           vmulpd %ymm9, %ymm8, %ymm11
           vaddpd %ymm11, %ymm1, %ymm1
           vmulpd %ymm8, %ymm8, %ymm11
           vaddpd %ymm11, %ymm3, %ymm3
           vmulpd %ymm9, %ymm9, %ymm11
           vaddpd %ymm11, %ymm5, %ymm5
           addq $$8, $3
           cmpq $6, $3
           jb 1b
           2:
           cmpq $7, $3
           jae 3f
           vmovups ($4, $3, 4), %xmm6
           vcvtps2pd %xmm6, %ymm6
           vmovups ($5, $3, 4), %xmm7
           vcvtps2pd %xmm7, %ymm7
           vmulpd %ymm7, %ymm6, %ymm10
           vaddpd %ymm10, %ymm0, %ymm0
           vmulpd %ymm6, %ymm6, %ymm10
           vaddpd %ymm10, %ymm2, %ymm2
           vmulpd %ymm7, %ymm7, %ymm10
           vaddpd %ymm10, %ymm4, %ymm4
           3:
           vaddpd %ymm1, %ymm0, %ymm0
           vaddpd %ymm3, %ymm2, %ymm2
           vaddpd %ymm5, %ymm4, %ymm4
           vextractf128 $$1, %ymm0, %xmm6
           vaddpd %xmm6, %xmm0, %xmm0
           vunpckhpd %xmm0, %xmm0, %xmm6
           vaddsd %xmm6, %xmm0, %xmm0
           vmovq %xmm0, $0
           vextractf128 $$1, %ymm2, %xmm6
           vaddpd %xmm6, %xmm2, %xmm2
           vunpckhpd %xmm2, %xmm2, %xmm6
           vaddsd %xmm6, %xmm2, %xmm2
           vmovq %xmm2, $1
           vextractf128 $$1, %ymm4, %xmm6
           vaddpd %xmm6, %xmm4, %xmm4
           vunpckhpd %xmm4, %xmm4, %xmm6
           vaddsd %xmm6, %xmm4, %xmm4
           vmovq %xmm4, $2
           vzeroupper"
              : "=&r"(dot_bits), "=&r"(na_bits), "=&r"(nb_bits), "=&r"(idx)
              : "r"(a), "r"(b), "r"(main_limit), "r"(vec_limit_i64)
              : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
      dot = dot_bits.unsafe_as(Float64)
      na = na_bits.unsafe_as(Float64)
      nb = nb_bits.unsafe_as(Float64)
    end
    i = vec_limit
    while i < len
      va = a[i].to_f64
      vb = b[i].to_f64
      dot += va * vb
      na += va * va
      nb += vb * vb
      i += 1
    end
    {dot, na, nb}
  end

  def self.cosine_parts_f32_sse2(a : Pointer(Float32), b : Pointer(Float32), len : Int32) : {Float64, Float64, Float64}
    vec_limit = len & ~1
    dot = 0.0_f64
    na = 0.0_f64
    nb = 0.0_f64
    if vec_limit > 0
      vec_limit_i64 = vec_limit.to_i64
      dot_bits = 0_u64
      na_bits = 0_u64
      nb_bits = 0_u64
      idx = 0_i64
      asm("xorpd %xmm0, %xmm0
           xorpd %xmm1, %xmm1
           xorpd %xmm2, %xmm2
           xorq $3, $3
           1:
           movsd ($4, $3, 4), %xmm3
           cvtps2pd %xmm3, %xmm3
           movsd ($5, $3, 4), %xmm4
           cvtps2pd %xmm4, %xmm4
           movapd %xmm3, %xmm5
           mulpd %xmm4, %xmm5
           addpd %xmm5, %xmm0
           mulpd %xmm3, %xmm3
           addpd %xmm3, %xmm1
           mulpd %xmm4, %xmm4
           addpd %xmm4, %xmm2
           addq $$2, $3
           cmpq $6, $3
           jb 1b
           movapd %xmm0, %xmm5
           unpckhpd %xmm5, %xmm5
           addsd %xmm5, %xmm0
           movq %xmm0, $0
           movapd %xmm1, %xmm5
           unpckhpd %xmm5, %xmm5
           addsd %xmm5, %xmm1
           movq %xmm1, $1
           movapd %xmm2, %xmm5
           unpckhpd %xmm5, %xmm5
           addsd %xmm5, %xmm2
           movq %xmm2, $2"
              : "=&r"(dot_bits), "=&r"(na_bits), "=&r"(nb_bits), "=&r"(idx)
              : "r"(a), "r"(b), "r"(vec_limit_i64)
              : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "cc", "memory" : "volatile")
      dot = dot_bits.unsafe_as(Float64)
      na = na_bits.unsafe_as(Float64)
      nb = nb_bits.unsafe_as(Float64)
    end
    i = vec_limit
    while i < len
      va = a[i].to_f64
      vb = b[i].to_f64
      dot += va * vb
      na += va * va
      nb += vb * vb
      i += 1
    end
    {dot, na, nb}
  end

  # ---------------------------------------------------------------------------
  # Float64 Fused 3-Accumulator Cosine Parts {dot, norm_a_sq, norm_b_sq}
  # ---------------------------------------------------------------------------

  @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl,+fma")]
  def self.cosine_parts_f64_avx512_fma(a : Pointer(Float64), b : Pointer(Float64), len : Int32) : {Float64, Float64, Float64}
    vec_limit = len & ~7
    dot = 0.0_f64
    na = 0.0_f64
    nb = 0.0_f64
    if vec_limit > 0
      main_limit = (len & ~15).to_i64
      vec_limit_i64 = vec_limit.to_i64
      dot_bits = 0_u64
      na_bits = 0_u64
      nb_bits = 0_u64
      idx = 0_i64
      asm("vxorpd %xmm0, %xmm0, %xmm0
           vxorpd %xmm1, %xmm1, %xmm1
           vxorpd %xmm2, %xmm2, %xmm2
           vxorpd %xmm3, %xmm3, %xmm3
           vxorpd %xmm4, %xmm4, %xmm4
           vxorpd %xmm5, %xmm5, %xmm5
           xorq $3, $3
           cmpq $6, $3
           jae 2f
           1:
           vmovupd ($4, $3, 8), %zmm6
           vmovupd ($5, $3, 8), %zmm7
           vmovupd 64($4, $3, 8), %zmm8
           vmovupd 64($5, $3, 8), %zmm9
           vfmadd231pd %zmm7, %zmm6, %zmm0
           vfmadd231pd %zmm6, %zmm6, %zmm2
           vfmadd231pd %zmm7, %zmm7, %zmm4
           vfmadd231pd %zmm9, %zmm8, %zmm1
           vfmadd231pd %zmm8, %zmm8, %zmm3
           vfmadd231pd %zmm9, %zmm9, %zmm5
           addq $$16, $3
           cmpq $6, $3
           jb 1b
           2:
           cmpq $7, $3
           jae 3f
           vmovupd ($4, $3, 8), %zmm6
           vmovupd ($5, $3, 8), %zmm7
           vfmadd231pd %zmm7, %zmm6, %zmm0
           vfmadd231pd %zmm6, %zmm6, %zmm2
           vfmadd231pd %zmm7, %zmm7, %zmm4
           3:
           vaddpd %zmm1, %zmm0, %zmm0
           vaddpd %zmm3, %zmm2, %zmm2
           vaddpd %zmm5, %zmm4, %zmm4
           vextractf64x4 $$1, %zmm0, %ymm6
           vaddpd %ymm6, %ymm0, %ymm0
           vextractf128 $$1, %ymm0, %xmm6
           vaddpd %xmm6, %xmm0, %xmm0
           vunpckhpd %xmm0, %xmm0, %xmm6
           vaddsd %xmm6, %xmm0, %xmm0
           vmovq %xmm0, $0
           vextractf64x4 $$1, %zmm2, %ymm6
           vaddpd %ymm6, %ymm2, %ymm2
           vextractf128 $$1, %ymm2, %xmm6
           vaddpd %xmm6, %xmm2, %xmm2
           vunpckhpd %xmm2, %xmm2, %xmm6
           vaddsd %xmm6, %xmm2, %xmm2
           vmovq %xmm2, $1
           vextractf64x4 $$1, %zmm4, %ymm6
           vaddpd %ymm6, %ymm4, %ymm4
           vextractf128 $$1, %ymm4, %xmm6
           vaddpd %xmm6, %xmm4, %xmm4
           vunpckhpd %xmm4, %xmm4, %xmm6
           vaddsd %xmm6, %xmm4, %xmm4
           vmovq %xmm4, $2
           vzeroupper"
              : "=&r"(dot_bits), "=&r"(na_bits), "=&r"(nb_bits), "=&r"(idx)
              : "r"(a), "r"(b), "r"(main_limit), "r"(vec_limit_i64)
              : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
      dot = dot_bits.unsafe_as(Float64)
      na = na_bits.unsafe_as(Float64)
      nb = nb_bits.unsafe_as(Float64)
    end
    i = vec_limit
    while i < len
      va = a[i]
      vb = b[i]
      dot += va * vb
      na += va * va
      nb += vb * vb
      i += 1
    end
    {dot, na, nb}
  end

  @[TargetFeature("+avx2,+fma")]
  def self.cosine_parts_f64_avx2_fma(a : Pointer(Float64), b : Pointer(Float64), len : Int32) : {Float64, Float64, Float64}
    vec_limit = len & ~3
    dot = 0.0_f64
    na = 0.0_f64
    nb = 0.0_f64
    if vec_limit > 0
      main_limit = (len & ~7).to_i64
      vec_limit_i64 = vec_limit.to_i64
      dot_bits = 0_u64
      na_bits = 0_u64
      nb_bits = 0_u64
      idx = 0_i64
      asm("vxorpd %xmm0, %xmm0, %xmm0
           vxorpd %xmm1, %xmm1, %xmm1
           vxorpd %xmm2, %xmm2, %xmm2
           vxorpd %xmm3, %xmm3, %xmm3
           vxorpd %xmm4, %xmm4, %xmm4
           vxorpd %xmm5, %xmm5, %xmm5
           xorq $3, $3
           cmpq $6, $3
           jae 2f
           1:
           vmovupd ($4, $3, 8), %ymm6
           vmovupd ($5, $3, 8), %ymm7
           vmovupd 32($4, $3, 8), %ymm8
           vmovupd 32($5, $3, 8), %ymm9
           vfmadd231pd %ymm7, %ymm6, %ymm0
           vfmadd231pd %ymm6, %ymm6, %ymm2
           vfmadd231pd %ymm7, %ymm7, %ymm4
           vfmadd231pd %ymm9, %ymm8, %ymm1
           vfmadd231pd %ymm8, %ymm8, %ymm3
           vfmadd231pd %ymm9, %ymm9, %ymm5
           addq $$8, $3
           cmpq $6, $3
           jb 1b
           2:
           cmpq $7, $3
           jae 3f
           vmovupd ($4, $3, 8), %ymm6
           vmovupd ($5, $3, 8), %ymm7
           vfmadd231pd %ymm7, %ymm6, %ymm0
           vfmadd231pd %ymm6, %ymm6, %ymm2
           vfmadd231pd %ymm7, %ymm7, %ymm4
           3:
           vaddpd %ymm1, %ymm0, %ymm0
           vaddpd %ymm3, %ymm2, %ymm2
           vaddpd %ymm5, %ymm4, %ymm4
           vextractf128 $$1, %ymm0, %xmm6
           vaddpd %xmm6, %xmm0, %xmm0
           vunpckhpd %xmm0, %xmm0, %xmm6
           vaddsd %xmm6, %xmm0, %xmm0
           vmovq %xmm0, $0
           vextractf128 $$1, %ymm2, %xmm6
           vaddpd %xmm6, %xmm2, %xmm2
           vunpckhpd %xmm2, %xmm2, %xmm6
           vaddsd %xmm6, %xmm2, %xmm2
           vmovq %xmm2, $1
           vextractf128 $$1, %ymm4, %xmm6
           vaddpd %xmm6, %xmm4, %xmm4
           vunpckhpd %xmm4, %xmm4, %xmm6
           vaddsd %xmm6, %xmm4, %xmm4
           vmovq %xmm4, $2
           vzeroupper"
              : "=&r"(dot_bits), "=&r"(na_bits), "=&r"(nb_bits), "=&r"(idx)
              : "r"(a), "r"(b), "r"(main_limit), "r"(vec_limit_i64)
              : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
      dot = dot_bits.unsafe_as(Float64)
      na = na_bits.unsafe_as(Float64)
      nb = nb_bits.unsafe_as(Float64)
    end
    i = vec_limit
    while i < len
      va = a[i]
      vb = b[i]
      dot += va * vb
      na += va * va
      nb += vb * vb
      i += 1
    end
    {dot, na, nb}
  end

  @[TargetFeature("+avx2")]
  def self.cosine_parts_f64_avx2(a : Pointer(Float64), b : Pointer(Float64), len : Int32) : {Float64, Float64, Float64}
    vec_limit = len & ~3
    dot = 0.0_f64
    na = 0.0_f64
    nb = 0.0_f64
    if vec_limit > 0
      main_limit = (len & ~7).to_i64
      vec_limit_i64 = vec_limit.to_i64
      dot_bits = 0_u64
      na_bits = 0_u64
      nb_bits = 0_u64
      idx = 0_i64
      asm("vxorpd %xmm0, %xmm0, %xmm0
           vxorpd %xmm1, %xmm1, %xmm1
           vxorpd %xmm2, %xmm2, %xmm2
           vxorpd %xmm3, %xmm3, %xmm3
           vxorpd %xmm4, %xmm4, %xmm4
           vxorpd %xmm5, %xmm5, %xmm5
           xorq $3, $3
           cmpq $6, $3
           jae 2f
           1:
           vmovupd ($4, $3, 8), %ymm6
           vmovupd ($5, $3, 8), %ymm7
           vmovupd 32($4, $3, 8), %ymm8
           vmovupd 32($5, $3, 8), %ymm9
           vmulpd %ymm7, %ymm6, %ymm10
           vaddpd %ymm10, %ymm0, %ymm0
           vmulpd %ymm6, %ymm6, %ymm10
           vaddpd %ymm10, %ymm2, %ymm2
           vmulpd %ymm7, %ymm7, %ymm10
           vaddpd %ymm10, %ymm4, %ymm4
           vmulpd %ymm9, %ymm8, %ymm11
           vaddpd %ymm11, %ymm1, %ymm1
           vmulpd %ymm8, %ymm8, %ymm11
           vaddpd %ymm11, %ymm3, %ymm3
           vmulpd %ymm9, %ymm9, %ymm11
           vaddpd %ymm11, %ymm5, %ymm5
           addq $$8, $3
           cmpq $6, $3
           jb 1b
           2:
           cmpq $7, $3
           jae 3f
           vmovupd ($4, $3, 8), %ymm6
           vmovupd ($5, $3, 8), %ymm7
           vmulpd %ymm7, %ymm6, %ymm10
           vaddpd %ymm10, %ymm0, %ymm0
           vmulpd %ymm6, %ymm6, %ymm10
           vaddpd %ymm10, %ymm2, %ymm2
           vmulpd %ymm7, %ymm7, %ymm10
           vaddpd %ymm10, %ymm4, %ymm4
           3:
           vaddpd %ymm1, %ymm0, %ymm0
           vaddpd %ymm3, %ymm2, %ymm2
           vaddpd %ymm5, %ymm4, %ymm4
           vextractf128 $$1, %ymm0, %xmm6
           vaddpd %xmm6, %xmm0, %xmm0
           vunpckhpd %xmm0, %xmm0, %xmm6
           vaddsd %xmm6, %xmm0, %xmm0
           vmovq %xmm0, $0
           vextractf128 $$1, %ymm2, %xmm6
           vaddpd %xmm6, %xmm2, %xmm2
           vunpckhpd %xmm2, %xmm2, %xmm6
           vaddsd %xmm6, %xmm2, %xmm2
           vmovq %xmm2, $1
           vextractf128 $$1, %ymm4, %xmm6
           vaddpd %xmm6, %xmm4, %xmm4
           vunpckhpd %xmm4, %xmm4, %xmm6
           vaddsd %xmm6, %xmm4, %xmm4
           vmovq %xmm4, $2
           vzeroupper"
              : "=&r"(dot_bits), "=&r"(na_bits), "=&r"(nb_bits), "=&r"(idx)
              : "r"(a), "r"(b), "r"(main_limit), "r"(vec_limit_i64)
              : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
      dot = dot_bits.unsafe_as(Float64)
      na = na_bits.unsafe_as(Float64)
      nb = nb_bits.unsafe_as(Float64)
    end
    i = vec_limit
    while i < len
      va = a[i]
      vb = b[i]
      dot += va * vb
      na += va * va
      nb += vb * vb
      i += 1
    end
    {dot, na, nb}
  end

  def self.cosine_parts_f64_sse2(a : Pointer(Float64), b : Pointer(Float64), len : Int32) : {Float64, Float64, Float64}
    vec_limit = len & ~1
    dot = 0.0_f64
    na = 0.0_f64
    nb = 0.0_f64
    if vec_limit > 0
      vec_limit_i64 = vec_limit.to_i64
      dot_bits = 0_u64
      na_bits = 0_u64
      nb_bits = 0_u64
      idx = 0_i64
      asm("xorpd %xmm0, %xmm0
           xorpd %xmm1, %xmm1
           xorpd %xmm2, %xmm2
           xorq $3, $3
           1:
           movupd ($4, $3, 8), %xmm3
           movupd ($5, $3, 8), %xmm4
           movapd %xmm3, %xmm5
           mulpd %xmm4, %xmm5
           addpd %xmm5, %xmm0
           mulpd %xmm3, %xmm3
           addpd %xmm3, %xmm1
           mulpd %xmm4, %xmm4
           addpd %xmm4, %xmm2
           addq $$2, $3
           cmpq $6, $3
           jb 1b
           movapd %xmm0, %xmm5
           unpckhpd %xmm5, %xmm5
           addsd %xmm5, %xmm0
           movq %xmm0, $0
           movapd %xmm1, %xmm5
           unpckhpd %xmm5, %xmm5
           addsd %xmm5, %xmm1
           movq %xmm1, $1
           movapd %xmm2, %xmm5
           unpckhpd %xmm5, %xmm5
           addsd %xmm5, %xmm2
           movq %xmm2, $2"
              : "=&r"(dot_bits), "=&r"(na_bits), "=&r"(nb_bits), "=&r"(idx)
              : "r"(a), "r"(b), "r"(vec_limit_i64)
              : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "cc", "memory" : "volatile")
      dot = dot_bits.unsafe_as(Float64)
      na = na_bits.unsafe_as(Float64)
      nb = nb_bits.unsafe_as(Float64)
    end
    i = vec_limit
    while i < len
      va = a[i]
      vb = b[i]
      dot += va * vb
      na += va * va
      nb += vb * vb
      i += 1
    end
    {dot, na, nb}
  end
end
