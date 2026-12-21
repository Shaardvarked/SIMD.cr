# x86-64 distances kernels for the avx2 tier, originally split from
# backends/x86/distances.cr by tools/x86_backend_layout.cr (see
# docs/ARCHITECTURE.md, "Backend Directory Layout").
#
# From 1 KiB of each input the float dot and L2 kernels (`dot_f32`,
# `dot_f64`, `l2_squared_f32`, `l2_squared_f64`) read eight vectors of each
# input a step into eight accumulators with FMA, and four into four without,
# add them into two, and finish with the two-accumulator loop, where each add
# waits for the one before it into the same register. Below 1 KiB the new
# loops measured up to 18% slower on CI's runners, and without FMA eight were
# no faster than four (docs/BENCHMARKS.md, "x86-64 float dot and L2: more
# accumulators").
module SIMD::X86::Distances
  # --- AVX2 Mula vpshufb nibble-LUT (flushing every 16 vectors <= 31 cap) ---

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
    SIMD::X86.finish_win64_avx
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
    SIMD::X86.finish_win64_avx
    {inter, uni}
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
    SIMD::X86.finish_win64_avx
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
    SIMD::X86.finish_win64_avx
    total
  end

  @[TargetFeature("+avx2,+fma")]
  def self.dot_f32_avx2_fma(a : Pointer(Float32), b : Pointer(Float32), len : Int32) : Float32
    vec_limit = len & ~7
    acc = 0.0_f32
    if vec_limit > 0
      main_limit = (len & ~15).to_i64
      big_limit = len >= 256 ? (len & ~63).to_i64 : 0_i64
      vec_limit_i64 = vec_limit.to_i64
      bits = 0_u32
      idx = 0_i64
      asm("vxorps %xmm0, %xmm0, %xmm0
           vxorps %xmm1, %xmm1, %xmm1
           xorq $1, $1
           testq $6, $6
           jz 5f
           vxorps %xmm4, %xmm4, %xmm4
           vxorps %xmm5, %xmm5, %xmm5
           vxorps %xmm6, %xmm6, %xmm6
           vxorps %xmm7, %xmm7, %xmm7
           vxorps %xmm8, %xmm8, %xmm8
           vxorps %xmm9, %xmm9, %xmm9
           4:
           vmovups ($2, $1, 4), %ymm2
           vfmadd231ps ($3, $1, 4), %ymm2, %ymm0
           vmovups 32($2, $1, 4), %ymm3
           vfmadd231ps 32($3, $1, 4), %ymm3, %ymm1
           vmovups 64($2, $1, 4), %ymm10
           vfmadd231ps 64($3, $1, 4), %ymm10, %ymm4
           vmovups 96($2, $1, 4), %ymm11
           vfmadd231ps 96($3, $1, 4), %ymm11, %ymm5
           vmovups 128($2, $1, 4), %ymm2
           vfmadd231ps 128($3, $1, 4), %ymm2, %ymm6
           vmovups 160($2, $1, 4), %ymm3
           vfmadd231ps 160($3, $1, 4), %ymm3, %ymm7
           vmovups 192($2, $1, 4), %ymm10
           vfmadd231ps 192($3, $1, 4), %ymm10, %ymm8
           vmovups 224($2, $1, 4), %ymm11
           vfmadd231ps 224($3, $1, 4), %ymm11, %ymm9
           addq $$64, $1
           cmpq $6, $1
           jb 4b
           vaddps %ymm4, %ymm0, %ymm0
           vaddps %ymm5, %ymm1, %ymm1
           vaddps %ymm8, %ymm6, %ymm6
           vaddps %ymm9, %ymm7, %ymm7
           vaddps %ymm6, %ymm0, %ymm0
           vaddps %ymm7, %ymm1, %ymm1
           5:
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
              : "r"(a), "r"(b), "r"(main_limit), "r"(vec_limit_i64), "r"(big_limit)
              : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
      SIMD::X86.finish_win64_avx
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
      big_limit = len >= 256 ? (len & ~31).to_i64 : 0_i64
      vec_limit_i64 = vec_limit.to_i64
      bits = 0_u32
      idx = 0_i64
      asm("vxorps %xmm0, %xmm0, %xmm0
           vxorps %xmm1, %xmm1, %xmm1
           xorq $1, $1
           testq $6, $6
           jz 5f
           vxorps %xmm4, %xmm4, %xmm4
           vxorps %xmm5, %xmm5, %xmm5
           4:
           vmovups ($2, $1, 4), %ymm2
           vmulps ($3, $1, 4), %ymm2, %ymm2
           vaddps %ymm2, %ymm0, %ymm0
           vmovups 32($2, $1, 4), %ymm3
           vmulps 32($3, $1, 4), %ymm3, %ymm3
           vaddps %ymm3, %ymm1, %ymm1
           vmovups 64($2, $1, 4), %ymm2
           vmulps 64($3, $1, 4), %ymm2, %ymm2
           vaddps %ymm2, %ymm4, %ymm4
           vmovups 96($2, $1, 4), %ymm3
           vmulps 96($3, $1, 4), %ymm3, %ymm3
           vaddps %ymm3, %ymm5, %ymm5
           addq $$32, $1
           cmpq $6, $1
           jb 4b
           vaddps %ymm4, %ymm0, %ymm0
           vaddps %ymm5, %ymm1, %ymm1
           5:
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
              : "r"(a), "r"(b), "r"(main_limit), "r"(vec_limit_i64), "r"(big_limit)
              : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
      SIMD::X86.finish_win64_avx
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
  def self.dot_f64_avx2_fma(a : Pointer(Float64), b : Pointer(Float64), len : Int32) : Float64
    vec_limit = len & ~3
    acc = 0.0_f64
    if vec_limit > 0
      main_limit = (len & ~7).to_i64
      big_limit = len >= 128 ? (len & ~31).to_i64 : 0_i64
      vec_limit_i64 = vec_limit.to_i64
      bits = 0_u64
      idx = 0_i64
      asm("vxorpd %xmm0, %xmm0, %xmm0
           vxorpd %xmm1, %xmm1, %xmm1
           xorq $1, $1
           testq $6, $6
           jz 5f
           vxorps %xmm4, %xmm4, %xmm4
           vxorps %xmm5, %xmm5, %xmm5
           vxorps %xmm6, %xmm6, %xmm6
           vxorps %xmm7, %xmm7, %xmm7
           vxorps %xmm8, %xmm8, %xmm8
           vxorps %xmm9, %xmm9, %xmm9
           4:
           vmovupd ($2, $1, 8), %ymm2
           vfmadd231pd ($3, $1, 8), %ymm2, %ymm0
           vmovupd 32($2, $1, 8), %ymm3
           vfmadd231pd 32($3, $1, 8), %ymm3, %ymm1
           vmovupd 64($2, $1, 8), %ymm10
           vfmadd231pd 64($3, $1, 8), %ymm10, %ymm4
           vmovupd 96($2, $1, 8), %ymm11
           vfmadd231pd 96($3, $1, 8), %ymm11, %ymm5
           vmovupd 128($2, $1, 8), %ymm2
           vfmadd231pd 128($3, $1, 8), %ymm2, %ymm6
           vmovupd 160($2, $1, 8), %ymm3
           vfmadd231pd 160($3, $1, 8), %ymm3, %ymm7
           vmovupd 192($2, $1, 8), %ymm10
           vfmadd231pd 192($3, $1, 8), %ymm10, %ymm8
           vmovupd 224($2, $1, 8), %ymm11
           vfmadd231pd 224($3, $1, 8), %ymm11, %ymm9
           addq $$32, $1
           cmpq $6, $1
           jb 4b
           vaddpd %ymm4, %ymm0, %ymm0
           vaddpd %ymm5, %ymm1, %ymm1
           vaddpd %ymm8, %ymm6, %ymm6
           vaddpd %ymm9, %ymm7, %ymm7
           vaddpd %ymm6, %ymm0, %ymm0
           vaddpd %ymm7, %ymm1, %ymm1
           5:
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
              : "r"(a), "r"(b), "r"(main_limit), "r"(vec_limit_i64), "r"(big_limit)
              : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
      SIMD::X86.finish_win64_avx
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
      big_limit = len >= 128 ? (len & ~15).to_i64 : 0_i64
      vec_limit_i64 = vec_limit.to_i64
      bits = 0_u64
      idx = 0_i64
      asm("vxorpd %xmm0, %xmm0, %xmm0
           vxorpd %xmm1, %xmm1, %xmm1
           xorq $1, $1
           testq $6, $6
           jz 5f
           vxorps %xmm4, %xmm4, %xmm4
           vxorps %xmm5, %xmm5, %xmm5
           4:
           vmovupd ($2, $1, 8), %ymm2
           vmulpd ($3, $1, 8), %ymm2, %ymm2
           vaddpd %ymm2, %ymm0, %ymm0
           vmovupd 32($2, $1, 8), %ymm3
           vmulpd 32($3, $1, 8), %ymm3, %ymm3
           vaddpd %ymm3, %ymm1, %ymm1
           vmovupd 64($2, $1, 8), %ymm2
           vmulpd 64($3, $1, 8), %ymm2, %ymm2
           vaddpd %ymm2, %ymm4, %ymm4
           vmovupd 96($2, $1, 8), %ymm3
           vmulpd 96($3, $1, 8), %ymm3, %ymm3
           vaddpd %ymm3, %ymm5, %ymm5
           addq $$16, $1
           cmpq $6, $1
           jb 4b
           vaddpd %ymm4, %ymm0, %ymm0
           vaddpd %ymm5, %ymm1, %ymm1
           5:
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
              : "r"(a), "r"(b), "r"(main_limit), "r"(vec_limit_i64), "r"(big_limit)
              : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
      SIMD::X86.finish_win64_avx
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
  def self.l2_squared_f32_avx2_fma(a : Pointer(Float32), b : Pointer(Float32), len : Int32) : Float32
    vec_limit = len & ~7
    acc = 0.0_f32
    if vec_limit > 0
      main_limit = (len & ~15).to_i64
      big_limit = len >= 256 ? (len & ~63).to_i64 : 0_i64
      vec_limit_i64 = vec_limit.to_i64
      bits = 0_u32
      idx = 0_i64
      asm("vxorps %xmm0, %xmm0, %xmm0
           vxorps %xmm1, %xmm1, %xmm1
           xorq $1, $1
           testq $6, $6
           jz 5f
           vxorps %xmm4, %xmm4, %xmm4
           vxorps %xmm5, %xmm5, %xmm5
           vxorps %xmm6, %xmm6, %xmm6
           vxorps %xmm7, %xmm7, %xmm7
           vxorps %xmm8, %xmm8, %xmm8
           vxorps %xmm9, %xmm9, %xmm9
           4:
           vmovups ($2, $1, 4), %ymm2
           vsubps ($3, $1, 4), %ymm2, %ymm2
           vfmadd231ps %ymm2, %ymm2, %ymm0
           vmovups 32($2, $1, 4), %ymm3
           vsubps 32($3, $1, 4), %ymm3, %ymm3
           vfmadd231ps %ymm3, %ymm3, %ymm1
           vmovups 64($2, $1, 4), %ymm10
           vsubps 64($3, $1, 4), %ymm10, %ymm10
           vfmadd231ps %ymm10, %ymm10, %ymm4
           vmovups 96($2, $1, 4), %ymm11
           vsubps 96($3, $1, 4), %ymm11, %ymm11
           vfmadd231ps %ymm11, %ymm11, %ymm5
           vmovups 128($2, $1, 4), %ymm2
           vsubps 128($3, $1, 4), %ymm2, %ymm2
           vfmadd231ps %ymm2, %ymm2, %ymm6
           vmovups 160($2, $1, 4), %ymm3
           vsubps 160($3, $1, 4), %ymm3, %ymm3
           vfmadd231ps %ymm3, %ymm3, %ymm7
           vmovups 192($2, $1, 4), %ymm10
           vsubps 192($3, $1, 4), %ymm10, %ymm10
           vfmadd231ps %ymm10, %ymm10, %ymm8
           vmovups 224($2, $1, 4), %ymm11
           vsubps 224($3, $1, 4), %ymm11, %ymm11
           vfmadd231ps %ymm11, %ymm11, %ymm9
           addq $$64, $1
           cmpq $6, $1
           jb 4b
           vaddps %ymm4, %ymm0, %ymm0
           vaddps %ymm5, %ymm1, %ymm1
           vaddps %ymm8, %ymm6, %ymm6
           vaddps %ymm9, %ymm7, %ymm7
           vaddps %ymm6, %ymm0, %ymm0
           vaddps %ymm7, %ymm1, %ymm1
           5:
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
              : "r"(a), "r"(b), "r"(main_limit), "r"(vec_limit_i64), "r"(big_limit)
              : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
      SIMD::X86.finish_win64_avx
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
      big_limit = len >= 256 ? (len & ~31).to_i64 : 0_i64
      vec_limit_i64 = vec_limit.to_i64
      bits = 0_u32
      idx = 0_i64
      asm("vxorps %xmm0, %xmm0, %xmm0
           vxorps %xmm1, %xmm1, %xmm1
           xorq $1, $1
           testq $6, $6
           jz 5f
           vxorps %xmm4, %xmm4, %xmm4
           vxorps %xmm5, %xmm5, %xmm5
           4:
           vmovups ($2, $1, 4), %ymm2
           vsubps ($3, $1, 4), %ymm2, %ymm2
           vmulps %ymm2, %ymm2, %ymm2
           vaddps %ymm2, %ymm0, %ymm0
           vmovups 32($2, $1, 4), %ymm3
           vsubps 32($3, $1, 4), %ymm3, %ymm3
           vmulps %ymm3, %ymm3, %ymm3
           vaddps %ymm3, %ymm1, %ymm1
           vmovups 64($2, $1, 4), %ymm2
           vsubps 64($3, $1, 4), %ymm2, %ymm2
           vmulps %ymm2, %ymm2, %ymm2
           vaddps %ymm2, %ymm4, %ymm4
           vmovups 96($2, $1, 4), %ymm3
           vsubps 96($3, $1, 4), %ymm3, %ymm3
           vmulps %ymm3, %ymm3, %ymm3
           vaddps %ymm3, %ymm5, %ymm5
           addq $$32, $1
           cmpq $6, $1
           jb 4b
           vaddps %ymm4, %ymm0, %ymm0
           vaddps %ymm5, %ymm1, %ymm1
           5:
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
              : "r"(a), "r"(b), "r"(main_limit), "r"(vec_limit_i64), "r"(big_limit)
              : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
      SIMD::X86.finish_win64_avx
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
  def self.l2_squared_f64_avx2_fma(a : Pointer(Float64), b : Pointer(Float64), len : Int32) : Float64
    vec_limit = len & ~3
    acc = 0.0_f64
    if vec_limit > 0
      main_limit = (len & ~7).to_i64
      big_limit = len >= 128 ? (len & ~31).to_i64 : 0_i64
      vec_limit_i64 = vec_limit.to_i64
      bits = 0_u64
      idx = 0_i64
      asm("vxorpd %xmm0, %xmm0, %xmm0
           vxorpd %xmm1, %xmm1, %xmm1
           xorq $1, $1
           testq $6, $6
           jz 5f
           vxorps %xmm4, %xmm4, %xmm4
           vxorps %xmm5, %xmm5, %xmm5
           vxorps %xmm6, %xmm6, %xmm6
           vxorps %xmm7, %xmm7, %xmm7
           vxorps %xmm8, %xmm8, %xmm8
           vxorps %xmm9, %xmm9, %xmm9
           4:
           vmovupd ($2, $1, 8), %ymm2
           vsubpd ($3, $1, 8), %ymm2, %ymm2
           vfmadd231pd %ymm2, %ymm2, %ymm0
           vmovupd 32($2, $1, 8), %ymm3
           vsubpd 32($3, $1, 8), %ymm3, %ymm3
           vfmadd231pd %ymm3, %ymm3, %ymm1
           vmovupd 64($2, $1, 8), %ymm10
           vsubpd 64($3, $1, 8), %ymm10, %ymm10
           vfmadd231pd %ymm10, %ymm10, %ymm4
           vmovupd 96($2, $1, 8), %ymm11
           vsubpd 96($3, $1, 8), %ymm11, %ymm11
           vfmadd231pd %ymm11, %ymm11, %ymm5
           vmovupd 128($2, $1, 8), %ymm2
           vsubpd 128($3, $1, 8), %ymm2, %ymm2
           vfmadd231pd %ymm2, %ymm2, %ymm6
           vmovupd 160($2, $1, 8), %ymm3
           vsubpd 160($3, $1, 8), %ymm3, %ymm3
           vfmadd231pd %ymm3, %ymm3, %ymm7
           vmovupd 192($2, $1, 8), %ymm10
           vsubpd 192($3, $1, 8), %ymm10, %ymm10
           vfmadd231pd %ymm10, %ymm10, %ymm8
           vmovupd 224($2, $1, 8), %ymm11
           vsubpd 224($3, $1, 8), %ymm11, %ymm11
           vfmadd231pd %ymm11, %ymm11, %ymm9
           addq $$32, $1
           cmpq $6, $1
           jb 4b
           vaddpd %ymm4, %ymm0, %ymm0
           vaddpd %ymm5, %ymm1, %ymm1
           vaddpd %ymm8, %ymm6, %ymm6
           vaddpd %ymm9, %ymm7, %ymm7
           vaddpd %ymm6, %ymm0, %ymm0
           vaddpd %ymm7, %ymm1, %ymm1
           5:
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
              : "r"(a), "r"(b), "r"(main_limit), "r"(vec_limit_i64), "r"(big_limit)
              : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
      SIMD::X86.finish_win64_avx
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
      big_limit = len >= 128 ? (len & ~15).to_i64 : 0_i64
      vec_limit_i64 = vec_limit.to_i64
      bits = 0_u64
      idx = 0_i64
      asm("vxorpd %xmm0, %xmm0, %xmm0
           vxorpd %xmm1, %xmm1, %xmm1
           xorq $1, $1
           testq $6, $6
           jz 5f
           vxorps %xmm4, %xmm4, %xmm4
           vxorps %xmm5, %xmm5, %xmm5
           4:
           vmovupd ($2, $1, 8), %ymm2
           vsubpd ($3, $1, 8), %ymm2, %ymm2
           vmulpd %ymm2, %ymm2, %ymm2
           vaddpd %ymm2, %ymm0, %ymm0
           vmovupd 32($2, $1, 8), %ymm3
           vsubpd 32($3, $1, 8), %ymm3, %ymm3
           vmulpd %ymm3, %ymm3, %ymm3
           vaddpd %ymm3, %ymm1, %ymm1
           vmovupd 64($2, $1, 8), %ymm2
           vsubpd 64($3, $1, 8), %ymm2, %ymm2
           vmulpd %ymm2, %ymm2, %ymm2
           vaddpd %ymm2, %ymm4, %ymm4
           vmovupd 96($2, $1, 8), %ymm3
           vsubpd 96($3, $1, 8), %ymm3, %ymm3
           vmulpd %ymm3, %ymm3, %ymm3
           vaddpd %ymm3, %ymm5, %ymm5
           addq $$16, $1
           cmpq $6, $1
           jb 4b
           vaddpd %ymm4, %ymm0, %ymm0
           vaddpd %ymm5, %ymm1, %ymm1
           5:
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
              : "r"(a), "r"(b), "r"(main_limit), "r"(vec_limit_i64), "r"(big_limit)
              : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
      SIMD::X86.finish_win64_avx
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
  def self.cosine_parts_f32_avx2_fma(a : Pointer(Float32), b : Pointer(Float32), len : Int32) : {Float64, Float64, Float64}
    vec_limit = len & ~3
    dot = 0.0_f64
    na = 0.0_f64
    nb = 0.0_f64
    if vec_limit > 0
      big = len >= COSINE_WIDE_MIN ? (len & ~15).to_i64 : 0_i64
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
           testq $8, $8
           jz 5f
           vxorpd %ymm6, %ymm6, %ymm6
           vxorpd %ymm7, %ymm7, %ymm7
           vxorpd %ymm8, %ymm8, %ymm8
           vxorpd %ymm9, %ymm9, %ymm9
           vxorpd %ymm10, %ymm10, %ymm10
           vxorpd %ymm11, %ymm11, %ymm11
           4:
           vcvtps2pd ($4, $3, 4), %ymm12
           vcvtps2pd ($5, $3, 4), %ymm13
           vfmadd231pd %ymm13, %ymm12, %ymm0
           vfmadd231pd %ymm12, %ymm12, %ymm2
           vfmadd231pd %ymm13, %ymm13, %ymm4
           vcvtps2pd 16($4, $3, 4), %ymm14
           vcvtps2pd 16($5, $3, 4), %ymm15
           vfmadd231pd %ymm15, %ymm14, %ymm1
           vfmadd231pd %ymm14, %ymm14, %ymm3
           vfmadd231pd %ymm15, %ymm15, %ymm5
           vcvtps2pd 32($4, $3, 4), %ymm12
           vcvtps2pd 32($5, $3, 4), %ymm13
           vfmadd231pd %ymm13, %ymm12, %ymm6
           vfmadd231pd %ymm12, %ymm12, %ymm7
           vfmadd231pd %ymm13, %ymm13, %ymm8
           vcvtps2pd 48($4, $3, 4), %ymm14
           vcvtps2pd 48($5, $3, 4), %ymm15
           vfmadd231pd %ymm15, %ymm14, %ymm9
           vfmadd231pd %ymm14, %ymm14, %ymm10
           vfmadd231pd %ymm15, %ymm15, %ymm11
           addq $$16, $3
           cmpq $8, $3
           jb 4b
           vaddpd %ymm6, %ymm0, %ymm0
           vaddpd %ymm7, %ymm2, %ymm2
           vaddpd %ymm8, %ymm4, %ymm4
           vaddpd %ymm9, %ymm1, %ymm1
           vaddpd %ymm10, %ymm3, %ymm3
           vaddpd %ymm11, %ymm5, %ymm5
           5:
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
              : "r"(a), "r"(b), "r"(main_limit), "r"(vec_limit_i64), "r"(big)
              : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
      SIMD::X86.finish_win64_avx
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
      big = len >= COSINE_WIDE_MIN ? (len & ~15).to_i64 : 0_i64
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
           testq $8, $8
           jz 5f
           vxorpd %ymm6, %ymm6, %ymm6
           vxorpd %ymm7, %ymm7, %ymm7
           vxorpd %ymm8, %ymm8, %ymm8
           vxorpd %ymm9, %ymm9, %ymm9
           vxorpd %ymm10, %ymm10, %ymm10
           vxorpd %ymm11, %ymm11, %ymm11
           4:
           vcvtps2pd ($4, $3, 4), %ymm12
           vcvtps2pd ($5, $3, 4), %ymm13
           vmulpd %ymm13, %ymm12, %ymm14
           vaddpd %ymm14, %ymm0, %ymm0
           vmulpd %ymm12, %ymm12, %ymm12
           vaddpd %ymm12, %ymm2, %ymm2
           vmulpd %ymm13, %ymm13, %ymm13
           vaddpd %ymm13, %ymm4, %ymm4
           vcvtps2pd 16($4, $3, 4), %ymm12
           vcvtps2pd 16($5, $3, 4), %ymm13
           vmulpd %ymm13, %ymm12, %ymm14
           vaddpd %ymm14, %ymm1, %ymm1
           vmulpd %ymm12, %ymm12, %ymm12
           vaddpd %ymm12, %ymm3, %ymm3
           vmulpd %ymm13, %ymm13, %ymm13
           vaddpd %ymm13, %ymm5, %ymm5
           vcvtps2pd 32($4, $3, 4), %ymm12
           vcvtps2pd 32($5, $3, 4), %ymm13
           vmulpd %ymm13, %ymm12, %ymm14
           vaddpd %ymm14, %ymm6, %ymm6
           vmulpd %ymm12, %ymm12, %ymm12
           vaddpd %ymm12, %ymm7, %ymm7
           vmulpd %ymm13, %ymm13, %ymm13
           vaddpd %ymm13, %ymm8, %ymm8
           vcvtps2pd 48($4, $3, 4), %ymm12
           vcvtps2pd 48($5, $3, 4), %ymm13
           vmulpd %ymm13, %ymm12, %ymm14
           vaddpd %ymm14, %ymm9, %ymm9
           vmulpd %ymm12, %ymm12, %ymm12
           vaddpd %ymm12, %ymm10, %ymm10
           vmulpd %ymm13, %ymm13, %ymm13
           vaddpd %ymm13, %ymm11, %ymm11
           addq $$16, $3
           cmpq $8, $3
           jb 4b
           vaddpd %ymm6, %ymm0, %ymm0
           vaddpd %ymm7, %ymm2, %ymm2
           vaddpd %ymm8, %ymm4, %ymm4
           vaddpd %ymm9, %ymm1, %ymm1
           vaddpd %ymm10, %ymm3, %ymm3
           vaddpd %ymm11, %ymm5, %ymm5
           5:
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
              : "r"(a), "r"(b), "r"(main_limit), "r"(vec_limit_i64), "r"(big)
              : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
      SIMD::X86.finish_win64_avx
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
  def self.cosine_parts_f64_avx2_fma(a : Pointer(Float64), b : Pointer(Float64), len : Int32) : {Float64, Float64, Float64}
    vec_limit = len & ~3
    dot = 0.0_f64
    na = 0.0_f64
    nb = 0.0_f64
    if vec_limit > 0
      big = len >= COSINE_WIDE_MIN ? (len & ~15).to_i64 : 0_i64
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
           testq $8, $8
           jz 5f
           vxorpd %ymm6, %ymm6, %ymm6
           vxorpd %ymm7, %ymm7, %ymm7
           vxorpd %ymm8, %ymm8, %ymm8
           vxorpd %ymm9, %ymm9, %ymm9
           vxorpd %ymm10, %ymm10, %ymm10
           vxorpd %ymm11, %ymm11, %ymm11
           4:
           vmovupd ($4, $3, 8), %ymm12
           vmovupd ($5, $3, 8), %ymm13
           vfmadd231pd %ymm13, %ymm12, %ymm0
           vfmadd231pd %ymm12, %ymm12, %ymm2
           vfmadd231pd %ymm13, %ymm13, %ymm4
           vmovupd 32($4, $3, 8), %ymm14
           vmovupd 32($5, $3, 8), %ymm15
           vfmadd231pd %ymm15, %ymm14, %ymm1
           vfmadd231pd %ymm14, %ymm14, %ymm3
           vfmadd231pd %ymm15, %ymm15, %ymm5
           vmovupd 64($4, $3, 8), %ymm12
           vmovupd 64($5, $3, 8), %ymm13
           vfmadd231pd %ymm13, %ymm12, %ymm6
           vfmadd231pd %ymm12, %ymm12, %ymm7
           vfmadd231pd %ymm13, %ymm13, %ymm8
           vmovupd 96($4, $3, 8), %ymm14
           vmovupd 96($5, $3, 8), %ymm15
           vfmadd231pd %ymm15, %ymm14, %ymm9
           vfmadd231pd %ymm14, %ymm14, %ymm10
           vfmadd231pd %ymm15, %ymm15, %ymm11
           addq $$16, $3
           cmpq $8, $3
           jb 4b
           vaddpd %ymm6, %ymm0, %ymm0
           vaddpd %ymm7, %ymm2, %ymm2
           vaddpd %ymm8, %ymm4, %ymm4
           vaddpd %ymm9, %ymm1, %ymm1
           vaddpd %ymm10, %ymm3, %ymm3
           vaddpd %ymm11, %ymm5, %ymm5
           5:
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
              : "r"(a), "r"(b), "r"(main_limit), "r"(vec_limit_i64), "r"(big)
              : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
      SIMD::X86.finish_win64_avx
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
      big = len >= COSINE_WIDE_MIN ? (len & ~15).to_i64 : 0_i64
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
           testq $8, $8
           jz 5f
           vxorpd %ymm6, %ymm6, %ymm6
           vxorpd %ymm7, %ymm7, %ymm7
           vxorpd %ymm8, %ymm8, %ymm8
           vxorpd %ymm9, %ymm9, %ymm9
           vxorpd %ymm10, %ymm10, %ymm10
           vxorpd %ymm11, %ymm11, %ymm11
           4:
           vmovupd ($4, $3, 8), %ymm12
           vmovupd ($5, $3, 8), %ymm13
           vmulpd %ymm13, %ymm12, %ymm14
           vaddpd %ymm14, %ymm0, %ymm0
           vmulpd %ymm12, %ymm12, %ymm12
           vaddpd %ymm12, %ymm2, %ymm2
           vmulpd %ymm13, %ymm13, %ymm13
           vaddpd %ymm13, %ymm4, %ymm4
           vmovupd 32($4, $3, 8), %ymm12
           vmovupd 32($5, $3, 8), %ymm13
           vmulpd %ymm13, %ymm12, %ymm14
           vaddpd %ymm14, %ymm1, %ymm1
           vmulpd %ymm12, %ymm12, %ymm12
           vaddpd %ymm12, %ymm3, %ymm3
           vmulpd %ymm13, %ymm13, %ymm13
           vaddpd %ymm13, %ymm5, %ymm5
           vmovupd 64($4, $3, 8), %ymm12
           vmovupd 64($5, $3, 8), %ymm13
           vmulpd %ymm13, %ymm12, %ymm14
           vaddpd %ymm14, %ymm6, %ymm6
           vmulpd %ymm12, %ymm12, %ymm12
           vaddpd %ymm12, %ymm7, %ymm7
           vmulpd %ymm13, %ymm13, %ymm13
           vaddpd %ymm13, %ymm8, %ymm8
           vmovupd 96($4, $3, 8), %ymm12
           vmovupd 96($5, $3, 8), %ymm13
           vmulpd %ymm13, %ymm12, %ymm14
           vaddpd %ymm14, %ymm9, %ymm9
           vmulpd %ymm12, %ymm12, %ymm12
           vaddpd %ymm12, %ymm10, %ymm10
           vmulpd %ymm13, %ymm13, %ymm13
           vaddpd %ymm13, %ymm11, %ymm11
           addq $$16, $3
           cmpq $8, $3
           jb 4b
           vaddpd %ymm6, %ymm0, %ymm0
           vaddpd %ymm7, %ymm2, %ymm2
           vaddpd %ymm8, %ymm4, %ymm4
           vaddpd %ymm9, %ymm1, %ymm1
           vaddpd %ymm10, %ymm3, %ymm3
           vaddpd %ymm11, %ymm5, %ymm5
           5:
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
              : "r"(a), "r"(b), "r"(main_limit), "r"(vec_limit_i64), "r"(big)
              : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
      SIMD::X86.finish_win64_avx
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
