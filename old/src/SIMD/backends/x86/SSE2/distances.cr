# x86-64 distances kernels in SSE2/ (tiers 1–2, SSE2 and SSE41).
# Split from src/SIMD/backends/x86/distances.cr by tools/x86-backend-layout.cr.
# See "Backend Directory Layout" in docs/ARCHITECTURE.md.
#
# From 1 KiB of each input the float dot and L2 kernels (`dot_f32`,
# `dot_f64`, `l2_squared_f32`, `l2_squared_f64`) read four vectors of each
# input a step into four accumulators, add them into two, and finish with
# the two-accumulator loop, where each add waits for the one before it into
# the same register. Below 1 KiB the four measured up to 18% slower on CI's
# runners (docs/history/BENCHMARKS.md, "x86-64 float dot and L2: more accumulators").
module SIMD::X86::Distances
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

  # --- SSSE3 Mula pshufb nibble-LUT (flushing every 16 vectors <= 31 cap) ---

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

  def self.dot_f32_sse2(a : Pointer(Float32), b : Pointer(Float32), len : Int32) : Float32
    vec_limit = len & ~3
    acc = 0.0_f32
    if vec_limit > 0
      main_limit = (len & ~7).to_i64
      big_limit = len >= 256 ? (len & ~15).to_i64 : 0_i64
      vec_limit_i64 = vec_limit.to_i64
      bits = 0_u32
      idx = 0_i64
      asm("xorps %xmm0, %xmm0
           xorps %xmm1, %xmm1
           xorq $1, $1
           testq $6, $6
           jz 5f
           xorps %xmm4, %xmm4
           xorps %xmm5, %xmm5
           4:
           movups ($2, $1, 4), %xmm2
           movups ($3, $1, 4), %xmm3
           mulps %xmm3, %xmm2
           addps %xmm2, %xmm0
           movups 16($2, $1, 4), %xmm2
           movups 16($3, $1, 4), %xmm3
           mulps %xmm3, %xmm2
           addps %xmm2, %xmm1
           movups 32($2, $1, 4), %xmm2
           movups 32($3, $1, 4), %xmm3
           mulps %xmm3, %xmm2
           addps %xmm2, %xmm4
           movups 48($2, $1, 4), %xmm2
           movups 48($3, $1, 4), %xmm3
           mulps %xmm3, %xmm2
           addps %xmm2, %xmm5
           addq $$16, $1
           cmpq $6, $1
           jb 4b
           addps %xmm4, %xmm0
           addps %xmm5, %xmm1
           5:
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
              : "r"(a), "r"(b), "r"(main_limit), "r"(vec_limit_i64), "r"(big_limit)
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

  def self.dot_f64_sse2(a : Pointer(Float64), b : Pointer(Float64), len : Int32) : Float64
    vec_limit = len & ~1
    acc = 0.0_f64
    if vec_limit > 0
      main_limit = (len & ~3).to_i64
      big_limit = len >= 128 ? (len & ~7).to_i64 : 0_i64
      vec_limit_i64 = vec_limit.to_i64
      bits = 0_u64
      idx = 0_i64
      asm("xorpd %xmm0, %xmm0
           xorpd %xmm1, %xmm1
           xorq $1, $1
           testq $6, $6
           jz 5f
           xorps %xmm4, %xmm4
           xorps %xmm5, %xmm5
           4:
           movupd ($2, $1, 8), %xmm2
           movupd ($3, $1, 8), %xmm3
           mulpd %xmm3, %xmm2
           addpd %xmm2, %xmm0
           movupd 16($2, $1, 8), %xmm2
           movupd 16($3, $1, 8), %xmm3
           mulpd %xmm3, %xmm2
           addpd %xmm2, %xmm1
           movupd 32($2, $1, 8), %xmm2
           movupd 32($3, $1, 8), %xmm3
           mulpd %xmm3, %xmm2
           addpd %xmm2, %xmm4
           movupd 48($2, $1, 8), %xmm2
           movupd 48($3, $1, 8), %xmm3
           mulpd %xmm3, %xmm2
           addpd %xmm2, %xmm5
           addq $$8, $1
           cmpq $6, $1
           jb 4b
           addpd %xmm4, %xmm0
           addpd %xmm5, %xmm1
           5:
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
              : "r"(a), "r"(b), "r"(main_limit), "r"(vec_limit_i64), "r"(big_limit)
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

  def self.l2_squared_f32_sse2(a : Pointer(Float32), b : Pointer(Float32), len : Int32) : Float32
    vec_limit = len & ~3
    acc = 0.0_f32
    if vec_limit > 0
      main_limit = (len & ~7).to_i64
      big_limit = len >= 256 ? (len & ~15).to_i64 : 0_i64
      vec_limit_i64 = vec_limit.to_i64
      bits = 0_u32
      idx = 0_i64
      asm("xorps %xmm0, %xmm0
           xorps %xmm1, %xmm1
           xorq $1, $1
           testq $6, $6
           jz 5f
           xorps %xmm4, %xmm4
           xorps %xmm5, %xmm5
           4:
           movups ($2, $1, 4), %xmm2
           movups ($3, $1, 4), %xmm3
           subps %xmm3, %xmm2
           mulps %xmm2, %xmm2
           addps %xmm2, %xmm0
           movups 16($2, $1, 4), %xmm2
           movups 16($3, $1, 4), %xmm3
           subps %xmm3, %xmm2
           mulps %xmm2, %xmm2
           addps %xmm2, %xmm1
           movups 32($2, $1, 4), %xmm2
           movups 32($3, $1, 4), %xmm3
           subps %xmm3, %xmm2
           mulps %xmm2, %xmm2
           addps %xmm2, %xmm4
           movups 48($2, $1, 4), %xmm2
           movups 48($3, $1, 4), %xmm3
           subps %xmm3, %xmm2
           mulps %xmm2, %xmm2
           addps %xmm2, %xmm5
           addq $$16, $1
           cmpq $6, $1
           jb 4b
           addps %xmm4, %xmm0
           addps %xmm5, %xmm1
           5:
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
              : "r"(a), "r"(b), "r"(main_limit), "r"(vec_limit_i64), "r"(big_limit)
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

  def self.l2_squared_f64_sse2(a : Pointer(Float64), b : Pointer(Float64), len : Int32) : Float64
    vec_limit = len & ~1
    acc = 0.0_f64
    if vec_limit > 0
      main_limit = (len & ~3).to_i64
      big_limit = len >= 128 ? (len & ~7).to_i64 : 0_i64
      vec_limit_i64 = vec_limit.to_i64
      bits = 0_u64
      idx = 0_i64
      asm("xorpd %xmm0, %xmm0
           xorpd %xmm1, %xmm1
           xorq $1, $1
           testq $6, $6
           jz 5f
           xorps %xmm4, %xmm4
           xorps %xmm5, %xmm5
           4:
           movupd ($2, $1, 8), %xmm2
           movupd ($3, $1, 8), %xmm3
           subpd %xmm3, %xmm2
           mulpd %xmm2, %xmm2
           addpd %xmm2, %xmm0
           movupd 16($2, $1, 8), %xmm2
           movupd 16($3, $1, 8), %xmm3
           subpd %xmm3, %xmm2
           mulpd %xmm2, %xmm2
           addpd %xmm2, %xmm1
           movupd 32($2, $1, 8), %xmm2
           movupd 32($3, $1, 8), %xmm3
           subpd %xmm3, %xmm2
           mulpd %xmm2, %xmm2
           addpd %xmm2, %xmm4
           movupd 48($2, $1, 8), %xmm2
           movupd 48($3, $1, 8), %xmm3
           subpd %xmm3, %xmm2
           mulpd %xmm2, %xmm2
           addpd %xmm2, %xmm5
           addq $$8, $1
           cmpq $6, $1
           jb 4b
           addpd %xmm4, %xmm0
           addpd %xmm5, %xmm1
           5:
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
              : "r"(a), "r"(b), "r"(main_limit), "r"(vec_limit_i64), "r"(big_limit)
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

  def self.cosine_parts_f32_sse2(a : Pointer(Float32), b : Pointer(Float32), len : Int32) : {Float64, Float64, Float64}
    vec_limit = len & ~1
    dot = 0.0_f64
    na = 0.0_f64
    nb = 0.0_f64
    if vec_limit > 0
      big = len >= COSINE_WIDE_MIN ? (len & ~7).to_i64 : 0_i64
      vec_limit_i64 = vec_limit.to_i64
      dot_bits = 0_u64
      na_bits = 0_u64
      nb_bits = 0_u64
      idx = 0_i64
      asm("xorpd %xmm0, %xmm0
           xorpd %xmm1, %xmm1
           xorpd %xmm2, %xmm2
           xorq $3, $3
           testq $7, $7
           jz 5f
           xorpd %xmm3, %xmm3
           xorpd %xmm4, %xmm4
           xorpd %xmm5, %xmm5
           xorpd %xmm6, %xmm6
           xorpd %xmm7, %xmm7
           xorpd %xmm8, %xmm8
           xorpd %xmm9, %xmm9
           xorpd %xmm10, %xmm10
           xorpd %xmm11, %xmm11
           4:
           cvtps2pd ($4, $3, 4), %xmm12
           cvtps2pd ($5, $3, 4), %xmm13
           movapd %xmm12, %xmm14
           mulpd %xmm13, %xmm14
           addpd %xmm14, %xmm0
           mulpd %xmm12, %xmm12
           addpd %xmm12, %xmm1
           mulpd %xmm13, %xmm13
           addpd %xmm13, %xmm2
           cvtps2pd 8($4, $3, 4), %xmm12
           cvtps2pd 8($5, $3, 4), %xmm13
           movapd %xmm12, %xmm14
           mulpd %xmm13, %xmm14
           addpd %xmm14, %xmm3
           mulpd %xmm12, %xmm12
           addpd %xmm12, %xmm4
           mulpd %xmm13, %xmm13
           addpd %xmm13, %xmm5
           cvtps2pd 16($4, $3, 4), %xmm12
           cvtps2pd 16($5, $3, 4), %xmm13
           movapd %xmm12, %xmm14
           mulpd %xmm13, %xmm14
           addpd %xmm14, %xmm6
           mulpd %xmm12, %xmm12
           addpd %xmm12, %xmm7
           mulpd %xmm13, %xmm13
           addpd %xmm13, %xmm8
           cvtps2pd 24($4, $3, 4), %xmm12
           cvtps2pd 24($5, $3, 4), %xmm13
           movapd %xmm12, %xmm14
           mulpd %xmm13, %xmm14
           addpd %xmm14, %xmm9
           mulpd %xmm12, %xmm12
           addpd %xmm12, %xmm10
           mulpd %xmm13, %xmm13
           addpd %xmm13, %xmm11
           addq $$8, $3
           cmpq $7, $3
           jb 4b
           addpd %xmm3, %xmm0
           addpd %xmm4, %xmm1
           addpd %xmm5, %xmm2
           addpd %xmm6, %xmm0
           addpd %xmm7, %xmm1
           addpd %xmm8, %xmm2
           addpd %xmm9, %xmm0
           addpd %xmm10, %xmm1
           addpd %xmm11, %xmm2
           5:
           cmpq $6, $3
           jae 2f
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
           2:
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
              : "r"(a), "r"(b), "r"(vec_limit_i64), "r"(big)
              : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "cc", "memory" : "volatile")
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

  def self.cosine_parts_f64_sse2(a : Pointer(Float64), b : Pointer(Float64), len : Int32) : {Float64, Float64, Float64}
    vec_limit = len & ~1
    dot = 0.0_f64
    na = 0.0_f64
    nb = 0.0_f64
    if vec_limit > 0
      big = len >= COSINE_WIDE_MIN ? (len & ~7).to_i64 : 0_i64
      vec_limit_i64 = vec_limit.to_i64
      dot_bits = 0_u64
      na_bits = 0_u64
      nb_bits = 0_u64
      idx = 0_i64
      asm("xorpd %xmm0, %xmm0
           xorpd %xmm1, %xmm1
           xorpd %xmm2, %xmm2
           xorq $3, $3
           testq $7, $7
           jz 5f
           xorpd %xmm3, %xmm3
           xorpd %xmm4, %xmm4
           xorpd %xmm5, %xmm5
           xorpd %xmm6, %xmm6
           xorpd %xmm7, %xmm7
           xorpd %xmm8, %xmm8
           xorpd %xmm9, %xmm9
           xorpd %xmm10, %xmm10
           xorpd %xmm11, %xmm11
           4:
           movupd ($4, $3, 8), %xmm12
           movupd ($5, $3, 8), %xmm13
           movapd %xmm12, %xmm14
           mulpd %xmm13, %xmm14
           addpd %xmm14, %xmm0
           mulpd %xmm12, %xmm12
           addpd %xmm12, %xmm1
           mulpd %xmm13, %xmm13
           addpd %xmm13, %xmm2
           movupd 16($4, $3, 8), %xmm12
           movupd 16($5, $3, 8), %xmm13
           movapd %xmm12, %xmm14
           mulpd %xmm13, %xmm14
           addpd %xmm14, %xmm3
           mulpd %xmm12, %xmm12
           addpd %xmm12, %xmm4
           mulpd %xmm13, %xmm13
           addpd %xmm13, %xmm5
           movupd 32($4, $3, 8), %xmm12
           movupd 32($5, $3, 8), %xmm13
           movapd %xmm12, %xmm14
           mulpd %xmm13, %xmm14
           addpd %xmm14, %xmm6
           mulpd %xmm12, %xmm12
           addpd %xmm12, %xmm7
           mulpd %xmm13, %xmm13
           addpd %xmm13, %xmm8
           movupd 48($4, $3, 8), %xmm12
           movupd 48($5, $3, 8), %xmm13
           movapd %xmm12, %xmm14
           mulpd %xmm13, %xmm14
           addpd %xmm14, %xmm9
           mulpd %xmm12, %xmm12
           addpd %xmm12, %xmm10
           mulpd %xmm13, %xmm13
           addpd %xmm13, %xmm11
           addq $$8, $3
           cmpq $7, $3
           jb 4b
           addpd %xmm3, %xmm0
           addpd %xmm4, %xmm1
           addpd %xmm5, %xmm2
           addpd %xmm6, %xmm0
           addpd %xmm7, %xmm1
           addpd %xmm8, %xmm2
           addpd %xmm9, %xmm0
           addpd %xmm10, %xmm1
           addpd %xmm11, %xmm2
           5:
           cmpq $6, $3
           jae 2f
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
           2:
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
              : "r"(a), "r"(b), "r"(vec_limit_i64), "r"(big)
              : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "cc", "memory" : "volatile")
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
