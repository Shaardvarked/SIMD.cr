# SSE2 byte-set, byte-range and byte-class search and counting, and pairwise
# equality. Broadcast and comparison use only baseline SSE2 opcodes, except in
# the two SSSE3 nibble kernels (pshufb). Finds return a first-set-bit index.
module SIMD::X86::SSE2
  # The bits that differ between the 16 bytes from `at` on in each input.
  private macro block_difference(a, b, at)
    (Unaligned.load({{a}} + ({{at}}), UInt128) ^ Unaligned.load({{b}} + ({{at}}), UInt128))
  end

  # :nodoc: The comparisons of 16 to 32 bytes, for the caller itself: the first and the last
  # 16 bytes, which can overlap. LLVM makes `pcmpeqb` and `pmovmskb` of this, or their AVX
  # forms in a build with AVX. Calling the AVX2 kernel took twice as long.
  @[AlwaysInline]
  def self.short_equal_bytes?(left : Bytes, right : Bytes) : Bool
    a, b, last = left.to_unsafe, right.to_unsafe, left.size &- WIDTH
    (block_difference(a, b, 0) | block_difference(a, b, last)) == 0_u128
  end

  # A bit for each of 16 bytes that is the same in both inputs.
  @[AlwaysInline]
  private def self.equal_bits(a : UInt8*, b : UInt8*) : UInt32
    bits = 0_u32
    asm("movdqu ($1), %xmm0
         movdqu ($2), %xmm1
         pcmpeqb %xmm1, %xmm0
         pmovmskb %xmm0, $0"
            : "=r"(bits) : "r"(a), "r"(b) : "xmm0", "xmm1", "memory" : "volatile")
    bits
  end

  # :nodoc: When the inputs differ, the bits of both halves go into one mask, so that the CPU
  # has no half to guess. Equal inputs are faster with a test of their own before it.
  @[AlwaysInline]
  def self.short_first_mismatch(left : Bytes, right : Bytes) : Int32?
    a, b, last = left.to_unsafe, right.to_unsafe, left.size &- WIDTH
    equal = short_equal_bytes?(left, right) ? 1_u32 : 0_u32
    # Hides where this comes from. LLVM would otherwise compare one half after the other.
    asm("" : "=r"(equal) : "0"(equal))
    return nil if LLVM.expect_i1(equal != 0, true)
    bits = (equal_bits(a, b) ^ 0xffff_u32) | (equal_bits(a + last, b + last) ^ 0xffff_u32).unsafe_shl(last)
    bits.trailing_zeros_count.to_i32!
  end

  @[AlwaysInline]
  private def self.short_any2_position(input : Bytes, first : UInt8, second : UInt8) : Int64
    return_short_match(input,
      "movq $3, %xmm1
       pshufd $$0, %xmm1, %xmm1
       movq $4, %xmm2
       pshufd $$0, %xmm2, %xmm2
       movdqa %xmm0, %xmm3
       pcmpeqb %xmm1, %xmm0
       pcmpeqb %xmm2, %xmm3
       por %xmm3, %xmm0
       pmovmskb %xmm0, $0",
      [first.to_u64 &* 0x0101010101010101_u64, second.to_u64 &* 0x0101010101010101_u64], ["xmm1", "xmm2", "xmm3"], position: true)
    ptr = input.to_unsafe
    i = 0_i64
    while i < input.size
      return i if ptr[i] == first || ptr[i] == second
      i &+= 1
    end
    -1_i64
  end

  @[AlwaysInline]
  def self.any2_position(input : Bytes, first : UInt8, second : UInt8) : Int64
    return short_any2_position(input, first, second) if input.size < WIDTH

    base = input.to_unsafe
    last = (input.size - WIDTH).to_u64
    a = first.to_u64 &* 0x0101010101010101_u64
    b = second.to_u64 &* 0x0101010101010101_u64
    if input.size < 2 * WIDTH
      # 16 to 31 bytes: the block at 0, then the block ending at the input's end
      # (skipped at 16 bytes), with no loop; a match in the first is the earliest.
      head = 0_u32
      tail = 0_u32
      asm("movq $4, %xmm1
           pshufd $$0, %xmm1, %xmm1
           movq $5, %xmm2
           pshufd $$0, %xmm2, %xmm2
           movdqu ($2), %xmm0
           movdqa %xmm0, %xmm3
           pcmpeqb %xmm1, %xmm0
           pcmpeqb %xmm2, %xmm3
           por %xmm3, %xmm0
           pmovmskb %xmm0, $0
           xorl $1, $1
           testq $3, $3
           jz 1f
           movdqu ($2,$3), %xmm0
           movdqa %xmm0, %xmm3
           pcmpeqb %xmm1, %xmm0
           pcmpeqb %xmm2, %xmm3
           por %xmm3, %xmm0
           pmovmskb %xmm0, $1
         1:"
              : "=&r"(head), "=&r"(tail)
              : "r"(base), "r"(last), "r"(a), "r"(b)
              : "xmm0", "xmm1", "xmm2", "xmm3", "cc", "memory"
              : "volatile")
      return head.trailing_zeros_count.to_i64! if head != 0_u32
      return last.to_i64! &+ tail.trailing_zeros_count if tail != 0_u32
      return -1_i64
    end

    # One 16-byte block per step (label 1). The block ending at the input's end
    # may overlap the one before it; it is taken last, so there is no scalar tail.
    offset = 0_u64
    bits = 0_u32
    asm("movq $4, %xmm1
         pshufd $$0, %xmm1, %xmm1
         movq $5, %xmm2
         pshufd $$0, %xmm2, %xmm2
         xorq $0, $0
         .p2align 5
       1:
         movdqu ($2,$0), %xmm0
         movdqa %xmm0, %xmm3
         pcmpeqb %xmm1, %xmm0
         pcmpeqb %xmm2, %xmm3
         por %xmm3, %xmm0
         pmovmskb %xmm0, $1
         testl $1, $1
         jnz 2f
         addq $$16, $0
         cmpq $3, $0
         jbe 1b
         subq $$16, $0
         cmpq $3, $0
         je 2f
         movq $3, $0
         jmp 1b
       2:"
            : "=&r"(offset), "=&r"(bits)
            : "r"(base), "r"(last), "r"(a), "r"(b)
            : "xmm0", "xmm1", "xmm2", "xmm3", "cc", "memory"
            : "volatile")
    return offset.to_i64! &+ bits.trailing_zeros_count if bits != 0_u32
    -1_i64
  end

  def self.find_any2(input : Bytes, first : UInt8, second : UInt8) : Int32?
    SIMD.position_or_nil(any2_position(input, first, second))
  end

  @[AlwaysInline]
  def self.find_any3(input : Bytes, first : UInt8, second : UInt8, third : UInt8) : Int32?
    return Scalar.find_any3(input, first, second, third) if input.size < WIDTH

    base = input.to_unsafe
    last = (input.size - WIDTH).to_u64
    a = first.to_u64 &* 0x0101010101010101_u64
    b = second.to_u64 &* 0x0101010101010101_u64
    c = third.to_u64 &* 0x0101010101010101_u64
    if input.size < 2 * WIDTH
      # 16 to 31 bytes: the block at 0, then the block ending at the input's end
      # (skipped at 16 bytes), with no loop; a match in the first is the earliest.
      head = 0_u32
      tail = 0_u32
      asm("movq $4, %xmm1
           pshufd $$0, %xmm1, %xmm1
           movq $5, %xmm2
           pshufd $$0, %xmm2, %xmm2
           movq $6, %xmm3
           pshufd $$0, %xmm3, %xmm3
           movdqu ($2), %xmm0
           movdqa %xmm0, %xmm4
           movdqa %xmm0, %xmm5
           pcmpeqb %xmm1, %xmm0
           pcmpeqb %xmm2, %xmm4
           pcmpeqb %xmm3, %xmm5
           por %xmm4, %xmm0
           por %xmm5, %xmm0
           pmovmskb %xmm0, $0
           xorl $1, $1
           testq $3, $3
           jz 1f
           movdqu ($2,$3), %xmm0
           movdqa %xmm0, %xmm4
           movdqa %xmm0, %xmm5
           pcmpeqb %xmm1, %xmm0
           pcmpeqb %xmm2, %xmm4
           pcmpeqb %xmm3, %xmm5
           por %xmm4, %xmm0
           por %xmm5, %xmm0
           pmovmskb %xmm0, $1
         1:"
              : "=&r"(head), "=&r"(tail)
              : "r"(base), "r"(last), "r"(a), "r"(b), "r"(c)
              : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "cc", "memory"
              : "volatile")
      return head.trailing_zeros_count.to_i if head != 0_u32
      return last.to_i + tail.trailing_zeros_count.to_i if tail != 0_u32
      return nil
    end

    # One 16-byte block per step (label 1). The block ending at the input's end
    # may overlap the one before it; it is taken last, so there is no scalar tail.
    offset = 0_u64
    bits = 0_u32
    asm("movq $4, %xmm1
         pshufd $$0, %xmm1, %xmm1
         movq $5, %xmm2
         pshufd $$0, %xmm2, %xmm2
         movq $6, %xmm3
         pshufd $$0, %xmm3, %xmm3
         xorq $0, $0
         .p2align 5
       1:
         movdqu ($2,$0), %xmm0
         movdqa %xmm0, %xmm4
         movdqa %xmm0, %xmm5
         pcmpeqb %xmm1, %xmm0
         pcmpeqb %xmm2, %xmm4
         pcmpeqb %xmm3, %xmm5
         por %xmm4, %xmm0
         por %xmm5, %xmm0
         pmovmskb %xmm0, $1
         testl $1, $1
         jnz 2f
         addq $$16, $0
         cmpq $3, $0
         jbe 1b
         subq $$16, $0
         cmpq $3, $0
         je 2f
         movq $3, $0
         jmp 1b
       2:"
            : "=&r"(offset), "=&r"(bits)
            : "r"(base), "r"(last), "r"(a), "r"(b), "r"(c)
            : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "cc", "memory"
            : "volatile")
    return offset.to_i + bits.trailing_zeros_count if bits != 0_u32
    nil
  end

  @[AlwaysInline]
  def self.find_any4(input : Bytes, n0 : UInt8, n1 : UInt8, n2 : UInt8, n3 : UInt8) : Int32?
    return Scalar.find_any4(input, n0, n1, n2, n3) if input.size < WIDTH

    base = input.to_unsafe
    last = (input.size - WIDTH).to_u64
    w0 = n0.to_u64 &* 0x0101010101010101_u64
    w1 = n1.to_u64 &* 0x0101010101010101_u64
    w2 = n2.to_u64 &* 0x0101010101010101_u64
    w3 = n3.to_u64 &* 0x0101010101010101_u64
    if input.size < 2 * WIDTH
      # 16 to 31 bytes: the block at 0, then the block ending at the input's end
      # (skipped at 16 bytes), with no loop; a match in the first is the earliest.
      head = 0_u32
      tail = 0_u32
      asm("movq $4, %xmm1
           pshufd $$0, %xmm1, %xmm1
           movq $5, %xmm2
           pshufd $$0, %xmm2, %xmm2
           movq $6, %xmm3
           pshufd $$0, %xmm3, %xmm3
           movq $7, %xmm4
           pshufd $$0, %xmm4, %xmm4
           movdqu ($2), %xmm0
           movdqa %xmm0, %xmm5
           movdqa %xmm0, %xmm6
           movdqa %xmm0, %xmm7
           pcmpeqb %xmm1, %xmm0
           pcmpeqb %xmm2, %xmm5
           pcmpeqb %xmm3, %xmm6
           pcmpeqb %xmm4, %xmm7
           por %xmm5, %xmm0
           por %xmm6, %xmm7
           por %xmm7, %xmm0
           pmovmskb %xmm0, $0
           xorl $1, $1
           testq $3, $3
           jz 1f
           movdqu ($2,$3), %xmm0
           movdqa %xmm0, %xmm5
           movdqa %xmm0, %xmm6
           movdqa %xmm0, %xmm7
           pcmpeqb %xmm1, %xmm0
           pcmpeqb %xmm2, %xmm5
           pcmpeqb %xmm3, %xmm6
           pcmpeqb %xmm4, %xmm7
           por %xmm5, %xmm0
           por %xmm6, %xmm7
           por %xmm7, %xmm0
           pmovmskb %xmm0, $1
         1:"
              : "=&r"(head), "=&r"(tail)
              : "r"(base), "r"(last), "r"(w0), "r"(w1), "r"(w2), "r"(w3)
              : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "cc", "memory"
              : "volatile")
      return head.trailing_zeros_count.to_i if head != 0_u32
      return last.to_i + tail.trailing_zeros_count.to_i if tail != 0_u32
      return nil
    end

    # One 16-byte block per step (label 1). The block ending at the input's end
    # may overlap the one before it; it is taken last, so there is no scalar tail.
    offset = 0_u64
    bits = 0_u32
    asm("movq $4, %xmm1
         pshufd $$0, %xmm1, %xmm1
         movq $5, %xmm2
         pshufd $$0, %xmm2, %xmm2
         movq $6, %xmm3
         pshufd $$0, %xmm3, %xmm3
         movq $7, %xmm4
         pshufd $$0, %xmm4, %xmm4
         xorq $0, $0
         .p2align 5
       1:
         movdqu ($2,$0), %xmm0
         movdqa %xmm0, %xmm5
         movdqa %xmm0, %xmm6
         movdqa %xmm0, %xmm7
         pcmpeqb %xmm1, %xmm0
         pcmpeqb %xmm2, %xmm5
         pcmpeqb %xmm3, %xmm6
         pcmpeqb %xmm4, %xmm7
         por %xmm5, %xmm0
         por %xmm6, %xmm7
         por %xmm7, %xmm0
         pmovmskb %xmm0, $1
         testl $1, $1
         jnz 2f
         addq $$16, $0
         cmpq $3, $0
         jbe 1b
         subq $$16, $0
         cmpq $3, $0
         je 2f
         movq $3, $0
         jmp 1b
       2:"
            : "=&r"(offset), "=&r"(bits)
            : "r"(base), "r"(last), "r"(w0), "r"(w1), "r"(w2), "r"(w3)
            : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "cc", "memory"
            : "volatile")
    return offset.to_i + bits.trailing_zeros_count if bits != 0_u32
    nil
  end

  @[TargetFeature("+ssse3")]
  def self.nibble_exact_position_ssse3(haystack : Bytes, lo_lut : Pointer(UInt8), hi_lut : Pointer(UInt8), bitmap : Pointer(UInt64)) : Int64
    if haystack.size < WIDTH
      return_short_match(haystack,
        "movdqu ($3), %xmm1
         movdqu ($4), %xmm2
         movq $5, %xmm3
         pshufd $$0, %xmm3, %xmm3
         movdqa %xmm0, %xmm4
         psrlw $$4, %xmm4
         pand %xmm3, %xmm0
         pand %xmm3, %xmm4
         pshufb %xmm0, %xmm1
         pshufb %xmm4, %xmm2
         pand %xmm2, %xmm1
         pxor %xmm4, %xmm4
         pcmpeqb %xmm4, %xmm1
         pmovmskb %xmm1, $0
         notl $0",
        [lo_lut, hi_lut, 0x0f0f0f0f0f0f0f0f_u64], ["xmm1", "xmm2", "xmm3", "xmm4"], position: true)
      return SIMD.position_or_minus(Scalar.find_any_of_bitmap(haystack, bitmap))
    end

    base = haystack.to_unsafe
    last = (haystack.size - WIDTH).to_u64
    mask_0f = 0x0f0f0f0f0f0f0f0f_u64
    if haystack.size < 2 * WIDTH
      # 16 to 31 bytes: the block at 0, then the block ending at the input's end
      # (skipped at 16 bytes), with no loop; a match in the first is the earliest.
      head = 0_u32
      tail = 0_u32
      asm("movdqu ($4), %xmm1
           movdqu ($5), %xmm2
           movq $6, %xmm3
           pshufd $$0, %xmm3, %xmm3
           pxor %xmm4, %xmm4
           movdqu ($2), %xmm0
           movdqa %xmm0, %xmm5
           pand %xmm3, %xmm5
           movdqa %xmm0, %xmm6
           psrlw $$4, %xmm6
           pand %xmm3, %xmm6
           movdqa %xmm1, %xmm7
           movdqa %xmm2, %xmm8
           pshufb %xmm5, %xmm7
           pshufb %xmm6, %xmm8
           pand %xmm8, %xmm7
           pcmpeqb %xmm4, %xmm7
           pmovmskb %xmm7, $0
           xorl $$65535, $0
           xorl $1, $1
           testq $3, $3
           jz 1f
           movdqu ($2,$3), %xmm0
           movdqa %xmm0, %xmm5
           pand %xmm3, %xmm5
           movdqa %xmm0, %xmm6
           psrlw $$4, %xmm6
           pand %xmm3, %xmm6
           movdqa %xmm1, %xmm7
           movdqa %xmm2, %xmm8
           pshufb %xmm5, %xmm7
           pshufb %xmm6, %xmm8
           pand %xmm8, %xmm7
           pcmpeqb %xmm4, %xmm7
           pmovmskb %xmm7, $1
           xorl $$65535, $1
         1:"
              : "=&r"(head), "=&r"(tail)
              : "r"(base), "r"(last), "r"(lo_lut), "r"(hi_lut), "r"(mask_0f)
              : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "cc", "memory"
              : "volatile")
      return head.trailing_zeros_count.to_i64! if head != 0_u32
      return last.to_i64! &+ tail.trailing_zeros_count if tail != 0_u32
      return -1_i64
    end

    # One 16-byte block per step (label 1). The block ending at the input's end
    # may overlap the one before it; it is taken last, so there is no scalar tail.
    offset = 0_u64
    bits = 0_u32
    asm("movdqu ($4), %xmm1
         movdqu ($5), %xmm2
         movq $6, %xmm3
         pshufd $$0, %xmm3, %xmm3
         pxor %xmm4, %xmm4
         xorq $0, $0
         .p2align 5
       1:
         movdqu ($2,$0), %xmm0
         movdqa %xmm0, %xmm5
         pand %xmm3, %xmm5
         movdqa %xmm0, %xmm6
         psrlw $$4, %xmm6
         pand %xmm3, %xmm6
         movdqa %xmm1, %xmm7
         movdqa %xmm2, %xmm8
         pshufb %xmm5, %xmm7
         pshufb %xmm6, %xmm8
         pand %xmm8, %xmm7
         pcmpeqb %xmm4, %xmm7
         pmovmskb %xmm7, $1
         xorl $$65535, $1
         jnz 2f
         addq $$16, $0
         cmpq $3, $0
         jbe 1b
         subq $$16, $0
         cmpq $3, $0
         je 2f
         movq $3, $0
         jmp 1b
       2:"
            : "=&r"(offset), "=&r"(bits)
            : "r"(base), "r"(last), "r"(lo_lut), "r"(hi_lut), "r"(mask_0f)
            : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "cc", "memory"
            : "volatile")
    return offset.to_i64! &+ bits.trailing_zeros_count if bits != 0_u32
    -1_i64
  end

  @[TargetFeature("+ssse3")]
  def self.find_any_nibble_verified_ssse3(haystack : Bytes, lo_lut : Pointer(UInt8), hi_lut : Pointer(UInt8), bitmap : Pointer(UInt64)) : Int32?
    return Scalar.find_any_of_bitmap(haystack, bitmap) if haystack.size < WIDTH

    # As nibble_exact_position_ssse3's loop, but a candidate byte is checked
    # against the bitmap and the scan resumes after its block when none passes.
    # The block ending at the input's end may be scanned again from a candidate
    # block before it; its candidates there already failed and fail again.
    base = haystack.to_unsafe
    last = (haystack.size - WIDTH).to_u64
    mask_0f = 0x0f0f0f0f0f0f0f0f_u64
    start = 0_u64
    loop do
      offset = 0_u64
      bits = 0_u32
      asm("movdqu ($4), %xmm1
           movdqu ($5), %xmm2
           movq $6, %xmm3
           pshufd $$0, %xmm3, %xmm3
           pxor %xmm4, %xmm4
           movq $7, $0
           .p2align 5
         1:
           movdqu ($2,$0), %xmm0
           movdqa %xmm0, %xmm5
           pand %xmm3, %xmm5
           movdqa %xmm0, %xmm6
           psrlw $$4, %xmm6
           pand %xmm3, %xmm6
           movdqa %xmm1, %xmm7
           movdqa %xmm2, %xmm8
           pshufb %xmm5, %xmm7
           pshufb %xmm6, %xmm8
           pand %xmm8, %xmm7
           pcmpeqb %xmm4, %xmm7
           pmovmskb %xmm7, $1
           xorl $$65535, $1
           jnz 2f
           addq $$16, $0
           cmpq $3, $0
           jbe 1b
           subq $$16, $0
           cmpq $3, $0
           je 2f
           movq $3, $0
           jmp 1b
         2:"
              : "=&r"(offset), "=&r"(bits)
              : "r"(base), "r"(last), "r"(lo_lut), "r"(hi_lut), "r"(mask_0f), "r"(start)
              : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "cc", "memory"
              : "volatile")
      return nil if bits == 0_u32

      while bits != 0_u32
        idx = offset.to_i + bits.trailing_zeros_count
        b = haystack.unsafe_fetch(idx)
        return idx if (bitmap[(b >> 6).to_i32] & (1_u64 << (b & 63))) != 0_u64
        bits &= bits &- 1_u32
      end
      return nil if offset == last
      start = ::Math.min(offset + WIDTH, last)
    end
  end

  @[AlwaysInline]
  def self.first_mismatch(left : Bytes, right : Bytes) : Int32?
    return Scalar.first_mismatch(left, right) if left.size < WIDTH

    base = left.to_unsafe
    last = (left.size - WIDTH).to_u64
    other = right.to_unsafe
    if left.size < 2 * WIDTH
      # 16 to 31 bytes: the block at 0, then the block ending at the input's end
      # (skipped at 16 bytes), with no loop; a match in the first is the earliest.
      head = 0_u32
      tail = 0_u32
      asm("movdqu ($2), %xmm0
           movdqu ($4), %xmm1
           pcmpeqb %xmm1, %xmm0
           pmovmskb %xmm0, $0
           xorl $$65535, $0
           xorl $1, $1
           testq $3, $3
           jz 1f
           movdqu ($2,$3), %xmm0
           movdqu ($4,$3), %xmm1
           pcmpeqb %xmm1, %xmm0
           pmovmskb %xmm0, $1
           xorl $$65535, $1
         1:"
              : "=&r"(head), "=&r"(tail)
              : "r"(base), "r"(last), "r"(other)
              : "xmm0", "xmm1", "cc", "memory"
              : "volatile")
      return head.trailing_zeros_count.to_i if head != 0_u32
      return last.to_i + tail.trailing_zeros_count.to_i if tail != 0_u32
      return nil
    end

    # One 16-byte block per step (label 1). The block ending at the input's end
    # may overlap the one before it; it is taken last, so there is no scalar tail.
    offset = 0_u64
    bits = 0_u32
    asm("xorq $0, $0
         .p2align 5
       1:
         movdqu ($2,$0), %xmm0
         movdqu ($4,$0), %xmm1
         pcmpeqb %xmm1, %xmm0
         pmovmskb %xmm0, $1
         xorl $$65535, $1
         jnz 2f
         addq $$16, $0
         cmpq $3, $0
         jbe 1b
         subq $$16, $0
         cmpq $3, $0
         je 2f
         movq $3, $0
         jmp 1b
       2:"
            : "=&r"(offset), "=&r"(bits)
            : "r"(base), "r"(last), "r"(other)
            : "xmm0", "xmm1", "cc", "memory"
            : "volatile")
    return offset.to_i + bits.trailing_zeros_count if bits != 0_u32
    nil
  end

  # The highest set bit is the last differing byte in this block. When
  # fewer than 16 bytes remain on the left, finish at offset zero.
  @[AlwaysInline]
  def self.last_mismatch(left : Bytes, right : Bytes) : Int32?
    return Scalar.last_mismatch(left, right) if left.size < WIDTH
    base = left.to_unsafe
    other = right.to_unsafe
    offset = (left.size - WIDTH).to_u64
    bits = 0_u32
    asm("1:
         movdqu ($2,$0), %xmm0
         movdqu ($3,$0), %xmm1
         pcmpeqb %xmm1, %xmm0
         pmovmskb %xmm0, $1
         xorl $$65535, $1
         jnz 2f
         testq $0, $0
         jz 2f
         subq $$16, $0
         jae 1b
         xorq $0, $0
         jmp 1b
       2:"
            : "=&r"(offset), "=&r"(bits)
            : "r"(base), "r"(other), "0"(offset)
            : "xmm0", "xmm1", "cc", "memory" : "volatile")
    bits.zero? ? nil : offset.to_i + (31 - bits.leading_zeros_count)
  end

  @[AlwaysInline]
  def self.find_byte_range(input : Bytes, low : UInt8, high : UInt8) : Int32?
    return Scalar.find_byte_range(input, low, high) if input.size < WIDTH

    base = input.to_unsafe
    last = (input.size - WIDTH).to_u64
    low_word = low.to_u64 &* 0x0101010101010101_u64
    span_word = (high &- low).to_u64 &* 0x0101010101010101_u64
    if input.size < 2 * WIDTH
      # 16 to 31 bytes: the block at 0, then the block ending at the input's end
      # (skipped at 16 bytes), with no loop; a match in the first is the earliest.
      head = 0_u32
      tail = 0_u32
      asm("movq $4, %xmm1
           pshufd $$0, %xmm1, %xmm1
           movq $5, %xmm2
           pshufd $$0, %xmm2, %xmm2
           pxor %xmm3, %xmm3
           movdqu ($2), %xmm0
           psubb %xmm1, %xmm0
           psubusb %xmm2, %xmm0
           pcmpeqb %xmm3, %xmm0
           pmovmskb %xmm0, $0
           xorl $1, $1
           testq $3, $3
           jz 1f
           movdqu ($2,$3), %xmm0
           psubb %xmm1, %xmm0
           psubusb %xmm2, %xmm0
           pcmpeqb %xmm3, %xmm0
           pmovmskb %xmm0, $1
         1:"
              : "=&r"(head), "=&r"(tail)
              : "r"(base), "r"(last), "r"(low_word), "r"(span_word)
              : "xmm0", "xmm1", "xmm2", "xmm3", "cc", "memory"
              : "volatile")
      return head.trailing_zeros_count.to_i if head != 0_u32
      return last.to_i + tail.trailing_zeros_count.to_i if tail != 0_u32
      return nil
    end

    # One 16-byte block per step (label 1). The block ending at the input's end
    # may overlap the one before it; it is taken last, so there is no scalar tail.
    offset = 0_u64
    bits = 0_u32
    asm("movq $4, %xmm1
         pshufd $$0, %xmm1, %xmm1
         movq $5, %xmm2
         pshufd $$0, %xmm2, %xmm2
         pxor %xmm3, %xmm3
         xorq $0, $0
         .p2align 5
       1:
         movdqu ($2,$0), %xmm0
         psubb %xmm1, %xmm0
         psubusb %xmm2, %xmm0
         pcmpeqb %xmm3, %xmm0
         pmovmskb %xmm0, $1
         testl $1, $1
         jnz 2f
         addq $$16, $0
         cmpq $3, $0
         jbe 1b
         subq $$16, $0
         cmpq $3, $0
         je 2f
         movq $3, $0
         jmp 1b
       2:"
            : "=&r"(offset), "=&r"(bits)
            : "r"(base), "r"(last), "r"(low_word), "r"(span_word)
            : "xmm0", "xmm1", "xmm2", "xmm3", "cc", "memory"
            : "volatile")
    return offset.to_i + bits.trailing_zeros_count if bits != 0_u32
    nil
  end

  @[AlwaysInline]
  def self.count_byte_range(input : Bytes, low : UInt8, high : UInt8) : Int32
    return Scalar.count_byte_range_in_words(input, low, high) if input.size < WIDTH

    base = input.to_unsafe
    last = (input.size - WIDTH).to_u64
    tail_mask = COUNT_TAIL_MASK.to_unsafe + (input.size & (WIDTH - 1))
    low_word = low.to_u64 &* 0x0101010101010101_u64
    span_word = (high &- low).to_u64 &* 0x0101010101010101_u64
    total = 0_u64
    if input.size < 2 * WIDTH
      # 16 to 31 bytes: the block at 0, then the block ending at the input's end
      # masked (skipped at 16 bytes), with no loop.
      asm("movq $4, %xmm1
           pshufd $$0, %xmm1, %xmm1
           movq $5, %xmm2
           pshufd $$0, %xmm2, %xmm2
           pxor %xmm3, %xmm3
           pxor %xmm14, %xmm14
           movdqu ($1), %xmm0
           psubb %xmm1, %xmm0
           psubusb %xmm2, %xmm0
           pcmpeqb %xmm3, %xmm0
           psadbw %xmm14, %xmm0
           movdqa %xmm0, %xmm15
           testq $2, $2
           jz 1f
           movdqu ($1,$2), %xmm0
           psubb %xmm1, %xmm0
           psubusb %xmm2, %xmm0
           pcmpeqb %xmm3, %xmm0
           movdqu ($3), %xmm13
           pand %xmm13, %xmm0
           psadbw %xmm14, %xmm0
           paddq %xmm0, %xmm15
         1:
           pshufd $$0xee, %xmm15, %xmm13
           paddq %xmm13, %xmm15
           movq %xmm15, $0"
              : "=&r"(total)
              : "r"(base), "r"(last), "r"(tail_mask), "r"(low_word), "r"(span_word)
              : "xmm0", "xmm1", "xmm2", "xmm3", "xmm13", "xmm14", "xmm15", "cc", "memory"
              : "volatile")
      return (total // 255).to_i
    end

    # One 16-byte block per step (label 1), then the block ending at the input's
    # end with the bytes already counted cleared by COUNT_TAIL_MASK (skipped at
    # label 3 when the length is a multiple of 16), so there is no scalar tail.
    # psadbw against zero sums 255 per matching byte.
    offset = 0_u64
    asm("movq $5, %xmm1
         pshufd $$0, %xmm1, %xmm1
         movq $6, %xmm2
         pshufd $$0, %xmm2, %xmm2
         pxor %xmm3, %xmm3
         pxor %xmm14, %xmm14
         pxor %xmm15, %xmm15
         xorq $1, $1
         .p2align 5
       1:
         movdqu ($2,$1), %xmm0
         psubb %xmm1, %xmm0
         psubusb %xmm2, %xmm0
         pcmpeqb %xmm3, %xmm0
         psadbw %xmm14, %xmm0
         paddq %xmm0, %xmm15
         addq $$16, $1
         cmpq $3, $1
         jbe 1b
         subq $$16, $1
         cmpq $3, $1
         je 3f
         movdqu ($2,$3), %xmm0
         psubb %xmm1, %xmm0
         psubusb %xmm2, %xmm0
         pcmpeqb %xmm3, %xmm0
         movdqu ($4), %xmm13
         pand %xmm13, %xmm0
         psadbw %xmm14, %xmm0
         paddq %xmm0, %xmm15
       3:
         pshufd $$0xee, %xmm15, %xmm13
         paddq %xmm13, %xmm15
         movq %xmm15, $0"
            : "=&r"(total), "=&r"(offset)
            : "r"(base), "r"(last), "r"(tail_mask), "r"(low_word), "r"(span_word)
            : "xmm0", "xmm1", "xmm2", "xmm3", "xmm13", "xmm14", "xmm15", "cc", "memory"
            : "volatile")
    (total // 255).to_i
  end
end

module SIMD::X86::SSE2
  # Descriptor: fold mask, range-1 low-1/high+1, range-2 low-1/high+1,
  # equality byte. A disabled range uses low-1 = 0x7f, which no signed byte
  # can exceed. The equality byte is always a member of the class, so no
  # separate enable mask is needed.
  private def self.byte_class_plan(byte_class : SIMD::Byte::Class) : Tuple(UInt8, UInt8, UInt8, UInt8, UInt8, UInt8)
    case byte_class
    when .ascii_digit?
      {0x00_u8, 0x2f_u8, 0x3a_u8, 0x7f_u8, 0x00_u8, 0x30_u8}
    when .ascii_hexadecimal_digit?
      {0x20_u8, 0x2f_u8, 0x3a_u8, 0x60_u8, 0x67_u8, 0x30_u8}
    when .ascii_whitespace?
      {0x00_u8, 0x08_u8, 0x0e_u8, 0x7f_u8, 0x00_u8, 0x20_u8}
    when .ascii_identifier_start?
      {0x20_u8, 0x7f_u8, 0x00_u8, 0x60_u8, 0x7b_u8, 0x5f_u8}
    when .ascii_identifier_continue?
      {0x20_u8, 0x2f_u8, 0x3a_u8, 0x60_u8, 0x7b_u8, 0x5f_u8}
    else
      raise ArgumentError.new("unsupported byte class")
    end
  end

  @[AlwaysInline]
  def self.find_byte_class(input : Bytes, byte_class : SIMD::Byte::Class) : Int32?
    return Scalar.find_byte_class(input, byte_class) if input.size < WIDTH
    return find_byte_range(input, 0x30_u8, 0x39_u8) if byte_class.ascii_digit?

    fold, r1_low_minus, r1_high_plus, r2_low_minus, r2_high_plus, equal = byte_class_plan(byte_class)
    repeat = 0x0101010101010101_u64
    base = input.to_unsafe
    last = (input.size - WIDTH).to_u64
    fold_word = fold.to_u64 &* repeat
    r1_low_word = r1_low_minus.to_u64 &* repeat
    r1_high_word = r1_high_plus.to_u64 &* repeat
    r2_low_word = r2_low_minus.to_u64 &* repeat
    r2_high_word = r2_high_plus.to_u64 &* repeat
    equal_word = equal.to_u64 &* repeat
    if input.size < 2 * WIDTH
      # 16 to 31 bytes: the block at 0, then the block ending at the input's end
      # (skipped at 16 bytes), with no loop; a match in the first is the earliest.
      head = 0_u32
      tail = 0_u32
      asm("movq $4, %xmm1
           pshufd $$0, %xmm1, %xmm1
           movq $5, %xmm2
           pshufd $$0, %xmm2, %xmm2
           movq $6, %xmm3
           pshufd $$0, %xmm3, %xmm3
           movq $7, %xmm4
           pshufd $$0, %xmm4, %xmm4
           movq $8, %xmm5
           pshufd $$0, %xmm5, %xmm5
           movq $9, %xmm6
           pshufd $$0, %xmm6, %xmm6
           movdqu ($2), %xmm0
           movdqa %xmm0, %xmm7
           por %xmm1, %xmm7
           movdqa %xmm0, %xmm8
           pcmpgtb %xmm2, %xmm8
           movdqa %xmm3, %xmm9
           pcmpgtb %xmm0, %xmm9
           pand %xmm9, %xmm8
           movdqa %xmm7, %xmm9
           pcmpgtb %xmm4, %xmm9
           movdqa %xmm5, %xmm10
           pcmpgtb %xmm7, %xmm10
           pand %xmm10, %xmm9
           por %xmm9, %xmm8
           movdqa %xmm0, %xmm9
           pcmpeqb %xmm6, %xmm9
           por %xmm9, %xmm8
           pmovmskb %xmm8, $0
           xorl $1, $1
           testq $3, $3
           jz 1f
           movdqu ($2,$3), %xmm0
           movdqa %xmm0, %xmm7
           por %xmm1, %xmm7
           movdqa %xmm0, %xmm8
           pcmpgtb %xmm2, %xmm8
           movdqa %xmm3, %xmm9
           pcmpgtb %xmm0, %xmm9
           pand %xmm9, %xmm8
           movdqa %xmm7, %xmm9
           pcmpgtb %xmm4, %xmm9
           movdqa %xmm5, %xmm10
           pcmpgtb %xmm7, %xmm10
           pand %xmm10, %xmm9
           por %xmm9, %xmm8
           movdqa %xmm0, %xmm9
           pcmpeqb %xmm6, %xmm9
           por %xmm9, %xmm8
           pmovmskb %xmm8, $1
         1:"
              : "=&r"(head), "=&r"(tail)
              : "r"(base), "r"(last), "r"(fold_word), "r"(r1_low_word), "r"(r1_high_word), "r"(r2_low_word), "r"(r2_high_word), "r"(equal_word)
              : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "cc", "memory"
              : "volatile")
      return head.trailing_zeros_count.to_i if head != 0_u32
      return last.to_i + tail.trailing_zeros_count.to_i if tail != 0_u32
      return nil
    end

    # One 16-byte block per step (label 1). The block ending at the input's end
    # may overlap the one before it; it is taken last, so there is no scalar tail.
    offset = 0_u64
    bits = 0_u32
    asm("movq $4, %xmm1
         pshufd $$0, %xmm1, %xmm1
         movq $5, %xmm2
         pshufd $$0, %xmm2, %xmm2
         movq $6, %xmm3
         pshufd $$0, %xmm3, %xmm3
         movq $7, %xmm4
         pshufd $$0, %xmm4, %xmm4
         movq $8, %xmm5
         pshufd $$0, %xmm5, %xmm5
         movq $9, %xmm6
         pshufd $$0, %xmm6, %xmm6
         xorq $0, $0
         .p2align 5
       1:
         movdqu ($2,$0), %xmm0
         movdqa %xmm0, %xmm7
         por %xmm1, %xmm7
         movdqa %xmm0, %xmm8
         pcmpgtb %xmm2, %xmm8
         movdqa %xmm3, %xmm9
         pcmpgtb %xmm0, %xmm9
         pand %xmm9, %xmm8
         movdqa %xmm7, %xmm9
         pcmpgtb %xmm4, %xmm9
         movdqa %xmm5, %xmm10
         pcmpgtb %xmm7, %xmm10
         pand %xmm10, %xmm9
         por %xmm9, %xmm8
         movdqa %xmm0, %xmm9
         pcmpeqb %xmm6, %xmm9
         por %xmm9, %xmm8
         pmovmskb %xmm8, $1
         testl $1, $1
         jnz 2f
         addq $$16, $0
         cmpq $3, $0
         jbe 1b
         subq $$16, $0
         cmpq $3, $0
         je 2f
         movq $3, $0
         jmp 1b
       2:"
            : "=&r"(offset), "=&r"(bits)
            : "r"(base), "r"(last), "r"(fold_word), "r"(r1_low_word), "r"(r1_high_word), "r"(r2_low_word), "r"(r2_high_word), "r"(equal_word)
            : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "cc", "memory"
            : "volatile")
    return offset.to_i + bits.trailing_zeros_count if bits != 0_u32
    nil
  end

  @[AlwaysInline]
  def self.count_byte_class(input : Bytes, byte_class : SIMD::Byte::Class) : Int32
    return Scalar.count_byte_class(input, byte_class) if input.size < WIDTH
    return count_byte_range(input, 0x30_u8, 0x39_u8) if byte_class.ascii_digit?

    fold, r1_low_minus, r1_high_plus, r2_low_minus, r2_high_plus, equal = byte_class_plan(byte_class)
    repeat = 0x0101010101010101_u64
    base = input.to_unsafe
    last = (input.size - WIDTH).to_u64
    tail_mask = COUNT_TAIL_MASK.to_unsafe + (input.size & (WIDTH - 1))
    fold_word = fold.to_u64 &* repeat
    r1_low_word = r1_low_minus.to_u64 &* repeat
    r1_high_word = r1_high_plus.to_u64 &* repeat
    r2_low_word = r2_low_minus.to_u64 &* repeat
    r2_high_word = r2_high_plus.to_u64 &* repeat
    equal_word = equal.to_u64 &* repeat
    total = 0_u64
    if input.size < 2 * WIDTH
      # 16 to 31 bytes: the block at 0, then the block ending at the input's end
      # masked (skipped at 16 bytes), with no loop.
      asm("movq $4, %xmm1
           pshufd $$0, %xmm1, %xmm1
           movq $5, %xmm2
           pshufd $$0, %xmm2, %xmm2
           movq $6, %xmm3
           pshufd $$0, %xmm3, %xmm3
           movq $7, %xmm4
           pshufd $$0, %xmm4, %xmm4
           movq $8, %xmm5
           pshufd $$0, %xmm5, %xmm5
           movq $9, %xmm6
           pshufd $$0, %xmm6, %xmm6
           pxor %xmm14, %xmm14
           movdqu ($1), %xmm0
           movdqa %xmm0, %xmm7
           por %xmm1, %xmm7
           movdqa %xmm0, %xmm8
           pcmpgtb %xmm2, %xmm8
           movdqa %xmm3, %xmm9
           pcmpgtb %xmm0, %xmm9
           pand %xmm9, %xmm8
           movdqa %xmm7, %xmm9
           pcmpgtb %xmm4, %xmm9
           movdqa %xmm5, %xmm10
           pcmpgtb %xmm7, %xmm10
           pand %xmm10, %xmm9
           por %xmm9, %xmm8
           movdqa %xmm0, %xmm9
           pcmpeqb %xmm6, %xmm9
           por %xmm9, %xmm8
           psadbw %xmm14, %xmm8
           movdqa %xmm8, %xmm15
           testq $2, $2
           jz 1f
           movdqu ($1,$2), %xmm0
           movdqa %xmm0, %xmm7
           por %xmm1, %xmm7
           movdqa %xmm0, %xmm8
           pcmpgtb %xmm2, %xmm8
           movdqa %xmm3, %xmm9
           pcmpgtb %xmm0, %xmm9
           pand %xmm9, %xmm8
           movdqa %xmm7, %xmm9
           pcmpgtb %xmm4, %xmm9
           movdqa %xmm5, %xmm10
           pcmpgtb %xmm7, %xmm10
           pand %xmm10, %xmm9
           por %xmm9, %xmm8
           movdqa %xmm0, %xmm9
           pcmpeqb %xmm6, %xmm9
           por %xmm9, %xmm8
           movdqu ($3), %xmm13
           pand %xmm13, %xmm8
           psadbw %xmm14, %xmm8
           paddq %xmm8, %xmm15
         1:
           pshufd $$0xee, %xmm15, %xmm13
           paddq %xmm13, %xmm15
           movq %xmm15, $0"
              : "=&r"(total)
              : "r"(base), "r"(last), "r"(tail_mask), "r"(fold_word), "r"(r1_low_word), "r"(r1_high_word), "r"(r2_low_word), "r"(r2_high_word), "r"(equal_word)
              : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm13", "xmm14", "xmm15", "cc", "memory"
              : "volatile")
      return (total // 255).to_i
    end

    # One 16-byte block per step (label 1), then the block ending at the input's
    # end with the bytes already counted cleared by COUNT_TAIL_MASK (skipped at
    # label 3 when the length is a multiple of 16), so there is no scalar tail.
    # psadbw against zero sums 255 per matching byte.
    offset = 0_u64
    asm("movq $5, %xmm1
         pshufd $$0, %xmm1, %xmm1
         movq $6, %xmm2
         pshufd $$0, %xmm2, %xmm2
         movq $7, %xmm3
         pshufd $$0, %xmm3, %xmm3
         movq $8, %xmm4
         pshufd $$0, %xmm4, %xmm4
         movq $9, %xmm5
         pshufd $$0, %xmm5, %xmm5
         movq $10, %xmm6
         pshufd $$0, %xmm6, %xmm6
         pxor %xmm14, %xmm14
         pxor %xmm15, %xmm15
         xorq $1, $1
         .p2align 5
       1:
         movdqu ($2,$1), %xmm0
         movdqa %xmm0, %xmm7
         por %xmm1, %xmm7
         movdqa %xmm0, %xmm8
         pcmpgtb %xmm2, %xmm8
         movdqa %xmm3, %xmm9
         pcmpgtb %xmm0, %xmm9
         pand %xmm9, %xmm8
         movdqa %xmm7, %xmm9
         pcmpgtb %xmm4, %xmm9
         movdqa %xmm5, %xmm10
         pcmpgtb %xmm7, %xmm10
         pand %xmm10, %xmm9
         por %xmm9, %xmm8
         movdqa %xmm0, %xmm9
         pcmpeqb %xmm6, %xmm9
         por %xmm9, %xmm8
         psadbw %xmm14, %xmm8
         paddq %xmm8, %xmm15
         addq $$16, $1
         cmpq $3, $1
         jbe 1b
         subq $$16, $1
         cmpq $3, $1
         je 3f
         movdqu ($2,$3), %xmm0
         movdqa %xmm0, %xmm7
         por %xmm1, %xmm7
         movdqa %xmm0, %xmm8
         pcmpgtb %xmm2, %xmm8
         movdqa %xmm3, %xmm9
         pcmpgtb %xmm0, %xmm9
         pand %xmm9, %xmm8
         movdqa %xmm7, %xmm9
         pcmpgtb %xmm4, %xmm9
         movdqa %xmm5, %xmm10
         pcmpgtb %xmm7, %xmm10
         pand %xmm10, %xmm9
         por %xmm9, %xmm8
         movdqa %xmm0, %xmm9
         pcmpeqb %xmm6, %xmm9
         por %xmm9, %xmm8
         movdqu ($4), %xmm13
         pand %xmm13, %xmm8
         psadbw %xmm14, %xmm8
         paddq %xmm8, %xmm15
       3:
         pshufd $$0xee, %xmm15, %xmm13
         paddq %xmm13, %xmm15
         movq %xmm15, $0"
            : "=&r"(total), "=&r"(offset)
            : "r"(base), "r"(last), "r"(tail_mask), "r"(fold_word), "r"(r1_low_word), "r"(r1_high_word), "r"(r2_low_word), "r"(r2_high_word), "r"(equal_word)
            : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm13", "xmm14", "xmm15", "cc", "memory"
            : "volatile")
    (total // 255).to_i
  end
end
