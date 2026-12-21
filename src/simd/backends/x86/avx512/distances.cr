# x86-64 distances kernels for the avx512 tier, originally split from
# backends/x86/distances.cr by tools/x86_backend_layout.cr (see
# docs/ARCHITECTURE.md, "Backend Directory Layout").
#
# From 1 KiB of each input the float dot and L2 kernels (`dot_f32`,
# `dot_f64`, `l2_squared_f32`, `l2_squared_f64`) read four vectors of each
# input a step into four accumulators, add them into two, and finish with
# the two-accumulator loop, where each add waits for the one before it into
# the same register. Below 1 KiB the four measured up to 10% slower on CI's
# runners, and eight were no faster than four (docs/BENCHMARKS.md, "x86-64
# float dot and L2: more accumulators").
module SIMD::X86::Distances
  # --- AVX-512VPOPCNTDQ + BITALG: hamming_bits and bit_set_counts ---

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
    SIMD::X86.finish_win64_avx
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
    SIMD::X86.finish_win64_avx
    {inter, uni}
  end

  # --- hamming_bytes: AVX-512BW (+POPCNT and SWAR); AVX2 and SSE2 in avx2/, sse2/ ---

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
    SIMD::X86.finish_win64_avx
    total
  end

  # AVX-512BW SWAR fallback when `!CPU.popcnt?` (emits no `popcntq`).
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
    SIMD::X86.finish_win64_avx
    total
  end

  # ---------------------------------------------------------------------------
  # Float32 dot product
  # ---------------------------------------------------------------------------

  @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl,+fma")]
  def self.dot_f32_avx512_fma(a : Pointer(Float32), b : Pointer(Float32), len : Int32) : Float32
    vec_limit = len & ~15
    acc = 0.0_f32
    if vec_limit > 0
      main_limit = (len & ~31).to_i64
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
           4:
           vmovups ($2, $1, 4), %zmm2
           vfmadd231ps ($3, $1, 4), %zmm2, %zmm0
           vmovups 64($2, $1, 4), %zmm3
           vfmadd231ps 64($3, $1, 4), %zmm3, %zmm1
           vmovups 128($2, $1, 4), %zmm2
           vfmadd231ps 128($3, $1, 4), %zmm2, %zmm4
           vmovups 192($2, $1, 4), %zmm3
           vfmadd231ps 192($3, $1, 4), %zmm3, %zmm5
           addq $$64, $1
           cmpq $6, $1
           jb 4b
           vaddps %zmm4, %zmm0, %zmm0
           vaddps %zmm5, %zmm1, %zmm1
           5:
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
              : "r"(a), "r"(b), "r"(main_limit), "r"(vec_limit_i64), "r"(big_limit)
              : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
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

  # ---------------------------------------------------------------------------
  # Float64 dot product
  # ---------------------------------------------------------------------------

  @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl,+fma")]
  def self.dot_f64_avx512_fma(a : Pointer(Float64), b : Pointer(Float64), len : Int32) : Float64
    vec_limit = len & ~7
    acc = 0.0_f64
    if vec_limit > 0
      main_limit = (len & ~15).to_i64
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
           4:
           vmovupd ($2, $1, 8), %zmm2
           vfmadd231pd ($3, $1, 8), %zmm2, %zmm0
           vmovupd 64($2, $1, 8), %zmm3
           vfmadd231pd 64($3, $1, 8), %zmm3, %zmm1
           vmovupd 128($2, $1, 8), %zmm2
           vfmadd231pd 128($3, $1, 8), %zmm2, %zmm4
           vmovupd 192($2, $1, 8), %zmm3
           vfmadd231pd 192($3, $1, 8), %zmm3, %zmm5
           addq $$32, $1
           cmpq $6, $1
           jb 4b
           vaddpd %zmm4, %zmm0, %zmm0
           vaddpd %zmm5, %zmm1, %zmm1
           5:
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
              : "r"(a), "r"(b), "r"(main_limit), "r"(vec_limit_i64), "r"(big_limit)
              : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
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

  # ---------------------------------------------------------------------------
  # Float32 squared L2 distance
  # ---------------------------------------------------------------------------

  @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl,+fma")]
  def self.l2_squared_f32_avx512_fma(a : Pointer(Float32), b : Pointer(Float32), len : Int32) : Float32
    vec_limit = len & ~15
    acc = 0.0_f32
    if vec_limit > 0
      main_limit = (len & ~31).to_i64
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
           4:
           vmovups ($2, $1, 4), %zmm2
           vsubps ($3, $1, 4), %zmm2, %zmm2
           vfmadd231ps %zmm2, %zmm2, %zmm0
           vmovups 64($2, $1, 4), %zmm3
           vsubps 64($3, $1, 4), %zmm3, %zmm3
           vfmadd231ps %zmm3, %zmm3, %zmm1
           vmovups 128($2, $1, 4), %zmm2
           vsubps 128($3, $1, 4), %zmm2, %zmm2
           vfmadd231ps %zmm2, %zmm2, %zmm4
           vmovups 192($2, $1, 4), %zmm3
           vsubps 192($3, $1, 4), %zmm3, %zmm3
           vfmadd231ps %zmm3, %zmm3, %zmm5
           addq $$64, $1
           cmpq $6, $1
           jb 4b
           vaddps %zmm4, %zmm0, %zmm0
           vaddps %zmm5, %zmm1, %zmm1
           5:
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
              : "r"(a), "r"(b), "r"(main_limit), "r"(vec_limit_i64), "r"(big_limit)
              : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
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

  # ---------------------------------------------------------------------------
  # Float64 squared L2 distance
  # ---------------------------------------------------------------------------

  @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl,+fma")]
  def self.l2_squared_f64_avx512_fma(a : Pointer(Float64), b : Pointer(Float64), len : Int32) : Float64
    vec_limit = len & ~7
    acc = 0.0_f64
    if vec_limit > 0
      main_limit = (len & ~15).to_i64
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
           4:
           vmovupd ($2, $1, 8), %zmm2
           vsubpd ($3, $1, 8), %zmm2, %zmm2
           vfmadd231pd %zmm2, %zmm2, %zmm0
           vmovupd 64($2, $1, 8), %zmm3
           vsubpd 64($3, $1, 8), %zmm3, %zmm3
           vfmadd231pd %zmm3, %zmm3, %zmm1
           vmovupd 128($2, $1, 8), %zmm2
           vsubpd 128($3, $1, 8), %zmm2, %zmm2
           vfmadd231pd %zmm2, %zmm2, %zmm4
           vmovupd 192($2, $1, 8), %zmm3
           vsubpd 192($3, $1, 8), %zmm3, %zmm3
           vfmadd231pd %zmm3, %zmm3, %zmm5
           addq $$32, $1
           cmpq $6, $1
           jb 4b
           vaddpd %zmm4, %zmm0, %zmm0
           vaddpd %zmm5, %zmm1, %zmm1
           5:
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
              : "r"(a), "r"(b), "r"(main_limit), "r"(vec_limit_i64), "r"(big_limit)
              : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "memory" : "volatile")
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

  # ---------------------------------------------------------------------------
  # Float32 fused cosine parts {dot, norm_a_sq, norm_b_sq}, two accumulators each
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

  # ---------------------------------------------------------------------------
  # Float64 fused cosine parts {dot, norm_a_sq, norm_b_sq}, two accumulators each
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
