# Optional AVX2 kernels. The annotated methods contain every AVX2 instruction;
# entrypoints must check OS-enabled YMM state and CPUID before calling them.
# Inline assembly is opaque to LLVM AVX/SSE transition cleanup: every path that
# executes a YMM instruction clears upper register state before returning.

# :nodoc:
module SIMD::X86::AVX2
  WIDTH = 32

  @[TargetFeature("+avx2")]
  def self.find_byte(input : Bytes, needle : UInt8) : Int32?
    return Scalar.find_byte(input, needle) if input.size < WIDTH

    # 128 bytes per step (label 1): four compares or-ed into one mask to
    # test, a match then located in the step (label 7). The 1 to 127 bytes
    # left, or a whole input below 128, run with no loop (label 2): one block
    # up to 32 bytes, two up to 64, three up to 96, else four, the last always
    # ending at the input's end and overlapping bytes already searched, so no
    # scalar tail runs. Their compares are or-ed and tested once; a match is
    # located block by block, in order. The other AVX2 find kernels here and
    # in avx2/byte_search.cr share this layout. `bits` is 0 when nothing
    # matched.
    base = input.to_unsafe
    n = input.size.to_u64
    offset = 0_u64
    bits = 0_u64
    tmp = 0_u64
    asm("vmovq $5, %xmm1
         vpbroadcastb %xmm1, %ymm1
         xorq $0, $0
         cmpq $$128, $4
         jb 2f
         leaq -128($4), $2
       1:
         vmovdqu ($3,$0), %ymm8
         vmovdqu 32($3,$0), %ymm9
         vmovdqu 64($3,$0), %ymm10
         vmovdqu 96($3,$0), %ymm11
         vpcmpeqb %ymm1, %ymm8, %ymm8
         vpcmpeqb %ymm1, %ymm9, %ymm9
         vpcmpeqb %ymm1, %ymm10, %ymm10
         vpcmpeqb %ymm1, %ymm11, %ymm11
         vpor %ymm9, %ymm8, %ymm12
         vpor %ymm11, %ymm10, %ymm13
         vpor %ymm13, %ymm12, %ymm12
         vpmovmskb %ymm12, ${1:k}
         testl ${1:k}, ${1:k}
         jnz 7f
         addq $$128, $0
         cmpq $2, $0
         jbe 1b
         cmpq $4, $0
         jb 2f
         jmp 8f
       7:
         vpmovmskb %ymm8, ${1:k}
         vpmovmskb %ymm9, ${2:k}
         shlq $$32, $2
         orq $2, $1
         jnz 9f
         vpmovmskb %ymm10, ${1:k}
         vpmovmskb %ymm11, ${2:k}
         shlq $$32, $2
         orq $2, $1
         addq $$64, $0
         jmp 9f
       4:
         cmpq $$96, $2
         jbe 3f
         vmovdqu ($3,$0), %ymm8
         vmovdqu 32($3,$0), %ymm9
         vmovdqu 64($3,$0), %ymm10
         vmovdqu -32($3,$4), %ymm11
         vpcmpeqb %ymm1, %ymm8, %ymm8
         vpcmpeqb %ymm1, %ymm9, %ymm9
         vpcmpeqb %ymm1, %ymm10, %ymm10
         vpcmpeqb %ymm1, %ymm11, %ymm11
         vpor %ymm9, %ymm8, %ymm12
         vpor %ymm11, %ymm10, %ymm13
         vpor %ymm13, %ymm12, %ymm12
         vpmovmskb %ymm12, ${1:k}
         testl ${1:k}, ${1:k}
         jz 8f
         vpmovmskb %ymm8, ${1:k}
         vpmovmskb %ymm9, ${2:k}
         shlq $$32, $2
         orq $2, $1
         jnz 9f
         vpmovmskb %ymm10, ${1:k}
         testl ${1:k}, ${1:k}
         jz 69f
         addq $$64, $0
         jmp 9f
       3:
         vmovdqu ($3,$0), %ymm8
         vmovdqu 32($3,$0), %ymm9
         vmovdqu -32($3,$4), %ymm11
         vpcmpeqb %ymm1, %ymm8, %ymm8
         vpcmpeqb %ymm1, %ymm9, %ymm9
         vpcmpeqb %ymm1, %ymm11, %ymm11
         vpor %ymm9, %ymm8, %ymm12
         vpor %ymm11, %ymm12, %ymm12
         vpmovmskb %ymm12, ${1:k}
         testl ${1:k}, ${1:k}
         jz 8f
         vpmovmskb %ymm8, ${1:k}
         vpmovmskb %ymm9, ${2:k}
         shlq $$32, $2
         orq $2, $1
         jnz 9f
         jmp 69f
       62:
         vpmovmskb %ymm8, ${1:k}
         testl ${1:k}, ${1:k}
         jnz 9f
         jmp 69f
       31:
         vmovdqu -32($3,$4), %ymm11
         vpcmpeqb %ymm1, %ymm11, %ymm11
       69:
         vpmovmskb %ymm11, ${1:k}
         leaq -32($4), $0
         jmp 9f
       2:
         movq $4, $2
         subq $0, $2
         cmpq $$64, $2
         ja 4b
         cmpq $$32, $2
         jbe 31b
         vmovdqu ($3,$0), %ymm8
         vmovdqu -32($3,$4), %ymm11
         vpcmpeqb %ymm1, %ymm8, %ymm8
         vpcmpeqb %ymm1, %ymm11, %ymm11
         vpor %ymm11, %ymm8, %ymm12
         vpmovmskb %ymm12, ${1:k}
         testl ${1:k}, ${1:k}
         jnz 62b
       8:
         xorl ${1:k}, ${1:k}
       9:
         vzeroupper"
            : "=&r"(offset), "=&r"(bits), "=&r"(tmp)
            : "r"(base), "r"(n), "r"(needle.to_u64)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory"
            : "volatile")
    bits != 0_u64 ? offset.to_i + bits.trailing_zeros_count : nil
  end

  @[TargetFeature("+avx2")]
  def self.count_byte(input : Bytes, needle : UInt8) : Int32
    return Scalar.count_byte(input, needle) if input.size < WIDTH
    if input.size < 64
      # POPCNT is independent of AVX2. Keep the original SSE2 fallback.
      return short_count_byte_popcnt(input, needle) if CPU.popcnt?
      return SSE2.count_byte(input, needle)
    end

    base = input.to_unsafe
    limit = (input.size & ~31).to_u64
    offset = 0_u64
    total = 0_u64
    # Each comparison produces either 0 or 0xff. Subtracting that byte
    # from zero turns each match into a byte containing 1; vpsadbw safely
    # reduces groups of eight bytes into 64-bit counters. Accumulation is
    # wide from the start, so even very long inputs cannot wrap byte lanes.
    # The needle vector is broadcast once, before the entire loop.
    asm("vmovq $4, %xmm1
         vpbroadcastb %xmm1, %ymm1
         vpxor %ymm7, %ymm7, %ymm7
         vpxor %ymm6, %ymm6, %ymm6
         xorq $1, $1
       1:
         vmovdqu ($2,$1), %ymm0
         vpcmpeqb %ymm1, %ymm0, %ymm0
         vpsubb %ymm0, %ymm7, %ymm0
         vpsadbw %ymm7, %ymm0, %ymm0
         vpaddq %ymm0, %ymm6, %ymm6
         addq $$32, $1
         cmpq $3, $1
         jb 1b
         vextracti128 $$1, %ymm6, %xmm4
         vpaddq %xmm4, %xmm6, %xmm6
         vpsrldq $$8, %xmm6, %xmm4
         vpaddq %xmm4, %xmm6, %xmm6
         vmovq %xmm6, $0"
            : "=&r"(total), "=&r"(offset)
            : "r"(base), "r"(limit), "r"(needle.to_u64)
            : "ymm0", "ymm1", "ymm4", "ymm6", "ymm7", "cc", "memory"
            : "volatile")
    asm("vzeroupper" ::: "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15" : "volatile")
    count = total.to_i
    i = limit.to_i
    while i < input.size
      count += 1 if input[i] == needle
      i += 1
    end
    count
  end

  @[TargetFeature("+avx2")]
  def self.first_non_ascii(input : Bytes) : Int32?
    return Scalar.first_non_ascii(input) if input.size < WIDTH

    base = input.to_unsafe
    n = input.size.to_u64
    offset = 0_u64
    bits = 0_u64
    tmp = 0_u64
    asm("xorq $0, $0
         cmpq $$128, $4
         jb 2f
         leaq -128($4), $2
       1:
         vmovdqu ($3,$0), %ymm8
         vmovdqu 32($3,$0), %ymm9
         vmovdqu 64($3,$0), %ymm10
         vmovdqu 96($3,$0), %ymm11
         vpor %ymm9, %ymm8, %ymm12
         vpor %ymm11, %ymm10, %ymm13
         vpor %ymm13, %ymm12, %ymm12
         vpmovmskb %ymm12, ${1:k}
         testl ${1:k}, ${1:k}
         jnz 7f
         addq $$128, $0
         cmpq $2, $0
         jbe 1b
         cmpq $4, $0
         jb 2f
         jmp 8f
       7:
         vpmovmskb %ymm8, ${1:k}
         vpmovmskb %ymm9, ${2:k}
         shlq $$32, $2
         orq $2, $1
         jnz 9f
         vpmovmskb %ymm10, ${1:k}
         vpmovmskb %ymm11, ${2:k}
         shlq $$32, $2
         orq $2, $1
         addq $$64, $0
         jmp 9f
       4:
         cmpq $$96, $2
         jbe 3f
         vmovdqu ($3,$0), %ymm8
         vmovdqu 32($3,$0), %ymm9
         vmovdqu 64($3,$0), %ymm10
         vmovdqu -32($3,$4), %ymm11
         vpor %ymm9, %ymm8, %ymm12
         vpor %ymm11, %ymm10, %ymm13
         vpor %ymm13, %ymm12, %ymm12
         vpmovmskb %ymm12, ${1:k}
         testl ${1:k}, ${1:k}
         jz 8f
         vpmovmskb %ymm8, ${1:k}
         vpmovmskb %ymm9, ${2:k}
         shlq $$32, $2
         orq $2, $1
         jnz 9f
         vpmovmskb %ymm10, ${1:k}
         testl ${1:k}, ${1:k}
         jz 69f
         addq $$64, $0
         jmp 9f
       3:
         vmovdqu ($3,$0), %ymm8
         vmovdqu 32($3,$0), %ymm9
         vmovdqu -32($3,$4), %ymm11
         vpor %ymm9, %ymm8, %ymm12
         vpor %ymm11, %ymm12, %ymm12
         vpmovmskb %ymm12, ${1:k}
         testl ${1:k}, ${1:k}
         jz 8f
         vpmovmskb %ymm8, ${1:k}
         vpmovmskb %ymm9, ${2:k}
         shlq $$32, $2
         orq $2, $1
         jnz 9f
         jmp 69f
       62:
         vpmovmskb %ymm8, ${1:k}
         testl ${1:k}, ${1:k}
         jnz 9f
         jmp 69f
       31:
         vmovdqu -32($3,$4), %ymm11
       69:
         vpmovmskb %ymm11, ${1:k}
         leaq -32($4), $0
         jmp 9f
       2:
         movq $4, $2
         subq $0, $2
         cmpq $$64, $2
         ja 4b
         cmpq $$32, $2
         jbe 31b
         vmovdqu ($3,$0), %ymm8
         vmovdqu -32($3,$4), %ymm11
         vpor %ymm11, %ymm8, %ymm12
         vpmovmskb %ymm12, ${1:k}
         testl ${1:k}, ${1:k}
         jnz 62b
       8:
         xorl ${1:k}, ${1:k}
       9:
         vzeroupper"
            : "=&r"(offset), "=&r"(bits), "=&r"(tmp)
            : "r"(base), "r"(n)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory"
            : "volatile")
    bits != 0_u64 ? offset.to_i + bits.trailing_zeros_count : nil
  end

  @[TargetFeature("+avx2")]
  def self.xor!(input : Bytes, mask : UInt8) : Nil
    base = input.to_unsafe
    value = mask.to_u64
    i = 0
    while i <= input.size - WIDTH
      asm("vmovq $1, %xmm1
           vpbroadcastb %xmm1, %ymm1
           vmovdqu ($0), %ymm0
           vpxor %ymm1, %ymm0, %ymm0
           vmovdqu %ymm0, ($0)"
              :: "r"(base + i), "r"(value)
              : "ymm0", "ymm1", "memory"
              : "volatile")
      i += WIDTH
    end
    if input.size - i >= 16
      asm("vmovq $1, %xmm1
           vpbroadcastb %xmm1, %xmm1
           vmovdqu ($0), %xmm0
           vpxor %xmm1, %xmm0, %xmm0
           vmovdqu %xmm0, ($0)"
              :: "r"(base + i), "r"(value)
              : "xmm0", "xmm1", "memory"
              : "volatile")
      i += 16
    end
    while i < input.size
      input[i] ^= mask
      i += 1
    end
    asm("vzeroupper" ::: "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15" : "volatile")
  end

  @[TargetFeature("+avx2")]
  def self.add(dst : Slice(Float32), a : Slice(Float32), b : Slice(Float32)) : Nil
    dest = dst.to_unsafe
    left = a.to_unsafe
    right = b.to_unsafe
    i = 0
    while i <= dst.size - 8
      asm("vmovups ($1), %ymm0
           vaddps ($2), %ymm0, %ymm0
           vmovups %ymm0, ($0)"
              :: "r"(dest + i), "r"(left + i), "r"(right + i)
              : "ymm0", "memory"
              : "volatile")
      i += 8
    end
    if dst.size - i >= 4
      asm("vmovups ($1), %xmm0
           vaddps ($2), %xmm0, %xmm0
           vmovups %xmm0, ($0)"
              :: "r"(dest + i), "r"(left + i), "r"(right + i)
              : "xmm0", "memory"
              : "volatile")
      i += 4
    end
    while i < dst.size
      dst[i] = a[i] + b[i]
      i += 1
    end
    asm("vzeroupper" ::: "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15" : "volatile")
  end

  @[TargetFeature("+avx2")]
  def self.mul(dst : Slice(Float32), a : Slice(Float32), b : Slice(Float32)) : Nil
    dest = dst.to_unsafe
    left = a.to_unsafe
    right = b.to_unsafe
    i = 0
    while i <= dst.size - 8
      asm("vmovups ($1), %ymm0
           vmulps ($2), %ymm0, %ymm0
           vmovups %ymm0, ($0)"
              :: "r"(dest + i), "r"(left + i), "r"(right + i)
              : "ymm0", "memory"
              : "volatile")
      i += 8
    end
    if dst.size - i >= 4
      asm("vmovups ($1), %xmm0
           vmulps ($2), %xmm0, %xmm0
           vmovups %xmm0, ($0)"
              :: "r"(dest + i), "r"(left + i), "r"(right + i)
              : "xmm0", "memory"
              : "volatile")
      i += 4
    end
    while i < dst.size
      dst[i] = a[i] * b[i]
      i += 1
    end
    asm("vzeroupper" ::: "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15" : "volatile")
  end
end

macro finished
  # :nodoc:
  module ::SIMD::X86
  end

  # :nodoc:
  module ::SIMD::X86::AVX2
  end

  # :nodoc:
  module ::SIMD::X86::SSSE3
  end

  # :nodoc:
  module ::SIMD::X86::SSE41
  end
end
