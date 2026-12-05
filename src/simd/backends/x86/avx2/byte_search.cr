# AVX2 membership and comparison. Full blocks stay inside one asm loop;
# scalar tails are bounded and none of these operations writes the input.
module SIMD::X86::AVX2
  @[TargetFeature("+avx2")]
  def self.find_any2(input : Bytes, first : UInt8, second : UInt8) : Int32?
    return Scalar.find_any2(input, first, second) if input.size < WIDTH
    return SSE2.find_any2(input, first, second) if input.size < 64

    base = input.to_unsafe
    limit = (input.size & ~31).to_u64
    offset = 0_u64
    bits = 0_u32
    asm("vmovq $4, %xmm1
         vpbroadcastb %xmm1, %ymm1
         vmovq $5, %xmm2
         vpbroadcastb %xmm2, %ymm2
         xorq $0, $0
       1:
         vmovdqu ($2,$0), %ymm0
         vpcmpeqb %ymm1, %ymm0, %ymm3
         vpcmpeqb %ymm2, %ymm0, %ymm4
         vpor %ymm3, %ymm4, %ymm3
         vpmovmskb %ymm3, $1
         testl $1, $1
         jnz 2f
         addq $$32, $0
         cmpq $3, $0
         jb 1b
       2:"
            : "=&r"(offset), "=&r"(bits)
            : "r"(base), "r"(limit), "r"(first.to_u64), "r"(second.to_u64)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "cc", "memory"
            : "volatile")
    asm("vzeroupper" ::: "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15" : "volatile")
    return offset.to_i + bits.trailing_zeros_count if bits != 0_u32

    i = limit.to_i
    while i < input.size
      value = input[i]
      return i if value == first || value == second
      i += 1
    end
    nil
  end

  # Keep the three needle vectors alive inside one opaque asm region. If
  # broadcast/setup were split into separate asm calls, LLVM could legally
  # reuse the registers between them. Only complete 32-byte blocks are read;
  # the scalar tail never reads outside the slice.
  @[TargetFeature("+avx2")]
  def self.find_any3(input : Bytes, first : UInt8, second : UInt8, third : UInt8) : Int32?
    return Scalar.find_any3(input, first, second, third) if input.size < WIDTH
    if input.size < 64
      # Two YMM loads win mainly above 48 bytes on the matched P04-B A/B.
      return SSE2.find_any3(input, first, second, third) if input.size < 49
      return short_find_any3(input, first, second, third)
    end

    base = input.to_unsafe
    limit = (input.size & ~31).to_u64
    offset = 0_u64
    bits = 0_u32
    asm("vmovq $4, %xmm1
         vpbroadcastb %xmm1, %ymm1
         vmovq $5, %xmm2
         vpbroadcastb %xmm2, %ymm2
         vmovq $6, %xmm3
         vpbroadcastb %xmm3, %ymm3
         xorq $0, $0
       1:
         vmovdqu ($2,$0), %ymm0
         vpcmpeqb %ymm1, %ymm0, %ymm4
         vpcmpeqb %ymm2, %ymm0, %ymm5
         vpcmpeqb %ymm3, %ymm0, %ymm6
         vpor %ymm4, %ymm5, %ymm4
         vpor %ymm4, %ymm6, %ymm4
         vpmovmskb %ymm4, $1
         testl $1, $1
         jnz 2f
         addq $$32, $0
         cmpq $3, $0
         jb 1b
       2:"
            : "=&r"(offset), "=&r"(bits)
            : "r"(base), "r"(limit), "r"(first.to_u64), "r"(second.to_u64), "r"(third.to_u64)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "cc", "memory"
            : "volatile")
    asm("vzeroupper" ::: "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15" : "volatile")
    return offset.to_i + bits.trailing_zeros_count if bits != 0_u32

    i = limit.to_i
    while i < input.size
      value = input[i]
      return i if value == first || value == second || value == third
      i += 1
    end
    nil
  end

  @[TargetFeature("+avx2")]
  def self.find_any4(input : Bytes, n0 : UInt8, n1 : UInt8, n2 : UInt8, n3 : UInt8) : Int32?
    return Scalar.find_any4(input, n0, n1, n2, n3) if input.size < WIDTH
    return SSE2.find_any4(input, n0, n1, n2, n3) if input.size < 64

    base = input.to_unsafe
    limit = (input.size & ~31).to_u64
    offset = 0_u64
    bits = 0_u32
    asm("vmovq $4, %xmm1
         vpbroadcastb %xmm1, %ymm1
         vmovq $5, %xmm2
         vpbroadcastb %xmm2, %ymm2
         vmovq $6, %xmm3
         vpbroadcastb %xmm3, %ymm3
         vmovq $7, %xmm4
         vpbroadcastb %xmm4, %ymm4
         xorq $0, $0
       1:
         vmovdqu ($2,$0), %ymm0
         vpcmpeqb %ymm1, %ymm0, %ymm5
         vpcmpeqb %ymm2, %ymm0, %ymm6
         vpcmpeqb %ymm3, %ymm0, %ymm7
         vpcmpeqb %ymm4, %ymm0, %ymm8
         vpor %ymm5, %ymm6, %ymm5
         vpor %ymm7, %ymm8, %ymm7
         vpor %ymm5, %ymm7, %ymm5
         vpmovmskb %ymm5, $1
         testl $1, $1
         jnz 2f
         addq $$32, $0
         cmpq $3, $0
         jb 1b
       2:
         vzeroupper"
            : "=&r"(offset), "=&r"(bits)
            : "r"(base), "r"(limit), "r"(n0.to_u64), "r"(n1.to_u64), "r"(n2.to_u64), "r"(n3.to_u64)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory"
            : "volatile")
    return offset.to_i + bits.trailing_zeros_count if bits != 0_u32

    i = limit.to_i
    while i < input.size
      value = input.unsafe_fetch(i)
      return i if value == n0 || value == n1 || value == n2 || value == n3
      i += 1
    end
    nil
  end

  @[TargetFeature("+avx2")]
  def self.find_any_nibble_exact(haystack : Bytes, lo_lut : StaticArray(UInt8, 16), hi_lut : StaticArray(UInt8, 16), bitmap : StaticArray(UInt64, 4)) : Int32?
    return Scalar.find_any_of_bitmap(haystack, bitmap) if haystack.size < 16
    if haystack.size < WIDTH
      return CPU.ssse3? ? SSE2.find_any_nibble_exact_ssse3(haystack, lo_lut, hi_lut, bitmap) : Scalar.find_any_of_bitmap(haystack, bitmap)
    end

    base = haystack.to_unsafe
    limit = (haystack.size & ~31).to_u64
    lo_ptr = lo_lut.to_unsafe
    hi_ptr = hi_lut.to_unsafe
    mask_0f = 0x0f_u64
    offset = 0_u64
    bits = 0_u32
    asm("vbroadcasti128 ($4), %ymm1
         vbroadcasti128 ($5), %ymm2
         vmovq $6, %xmm3
         vpbroadcastb %xmm3, %ymm3
         vpxor %ymm4, %ymm4, %ymm4
         xorq $0, $0
       1:
         vmovdqu ($2,$0), %ymm0
         vpand %ymm3, %ymm0, %ymm5
         vpsrlw $$4, %ymm0, %ymm6
         vpand %ymm3, %ymm6, %ymm6
         vpshufb %ymm5, %ymm1, %ymm5
         vpshufb %ymm6, %ymm2, %ymm6
         vpand %ymm6, %ymm5, %ymm5
         vpcmpeqb %ymm4, %ymm5, %ymm5
         vpmovmskb %ymm5, $1
         notl $1
         testl $1, $1
         jnz 2f
         addq $$32, $0
         cmpq $3, $0
         jb 1b
       2:
         vzeroupper"
            : "=&r"(offset), "=&r"(bits)
            : "r"(base), "r"(limit), "r"(lo_ptr), "r"(hi_ptr), "r"(mask_0f)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory"
            : "volatile")
    return offset.to_i + bits.trailing_zeros_count if bits != 0_u32

    Scalar.find_any_of_bitmap(haystack, bitmap, limit.to_i)
  end

  @[TargetFeature("+avx2")]
  def self.find_any_nibble_verified(haystack : Bytes, lo_lut : StaticArray(UInt8, 16), hi_lut : StaticArray(UInt8, 16), bitmap : StaticArray(UInt64, 4)) : Int32?
    return Scalar.find_any_of_bitmap(haystack, bitmap) if haystack.size < 16
    if haystack.size < WIDTH
      return CPU.ssse3? ? SSE2.find_any_nibble_verified_ssse3(haystack, lo_lut, hi_lut, bitmap) : Scalar.find_any_of_bitmap(haystack, bitmap)
    end

    base = haystack.to_unsafe
    limit = (haystack.size & ~31).to_u64
    lo_ptr = lo_lut.to_unsafe
    hi_ptr = hi_lut.to_unsafe
    mask_0f = 0x0f_u64
    offset = 0_u64
    while offset < limit
      cur_offset = offset
      next_offset = 0_u64
      bits = 0_u32
      asm("vbroadcasti128 ($4), %ymm1
           vbroadcasti128 ($5), %ymm2
           vmovq $6, %xmm3
           vpbroadcastb %xmm3, %ymm3
           vpxor %ymm4, %ymm4, %ymm4
           movq $7, $0
         1:
           vmovdqu ($2,$0), %ymm0
           vpand %ymm3, %ymm0, %ymm5
           vpsrlw $$4, %ymm0, %ymm6
           vpand %ymm3, %ymm6, %ymm6
           vpshufb %ymm5, %ymm1, %ymm5
           vpshufb %ymm6, %ymm2, %ymm6
           vpand %ymm6, %ymm5, %ymm5
           vpcmpeqb %ymm4, %ymm5, %ymm5
           vpmovmskb %ymm5, $1
           notl $1
           testl $1, $1
           jnz 2f
           addq $$32, $0
           cmpq $3, $0
           jb 1b
         2:
           vzeroupper"
              : "=&r"(next_offset), "=&r"(bits)
              : "r"(base), "r"(limit), "r"(lo_ptr), "r"(hi_ptr), "r"(mask_0f), "r"(cur_offset)
              : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory"
              : "volatile")
      offset = next_offset
      break if bits == 0_u32

      while bits != 0_u32
        tz = bits.trailing_zeros_count
        idx = offset.to_i + tz
        b = haystack.unsafe_fetch(idx)
        return idx if (bitmap.unsafe_fetch((b >> 6).to_i32) & (1_u64 << (b & 63))) != 0_u64
        bits &= bits &- 1_u32
      end
      offset += WIDTH.to_u64
    end

    Scalar.find_any_of_bitmap(haystack, bitmap, limit.to_i)
  end

  # 49..63-byte AVX2 backend: four bounded SSE2 compares in one ASM
  # region; avoids loop dispatch. This method itself uses only SSE2.
  private def self.short_first_mismatch(left : Bytes, right : Bytes) : Int32?
    a = left.to_unsafe
    b = right.to_unsafe
    length = left.size.to_u64
    bits = 0_u32
    offset = 0_u64
    asm("xorq $1, $1
         movdqu ($2), %xmm0
         movdqu ($3), %xmm1
         pcmpeqb %xmm1, %xmm0
         pmovmskb %xmm0, $0
         xorl $$65535, $0
         testl $0, $0
         jnz 8f
         movq $$16, $1
         movdqu 16($2), %xmm0
         movdqu 16($3), %xmm1
         pcmpeqb %xmm1, %xmm0
         pmovmskb %xmm0, $0
         xorl $$65535, $0
         testl $0, $0
         jnz 8f
         movq $$32, $1
         movdqu ($2,$1), %xmm0
         movdqu ($3,$1), %xmm1
         pcmpeqb %xmm1, %xmm0
         pmovmskb %xmm0, $0
         xorl $$65535, $0
         testl $0, $0
         jnz 8f
         leaq -16($4), $1
         movdqu ($2,$1), %xmm0
         movdqu ($3,$1), %xmm1
         pcmpeqb %xmm1, %xmm0
         pmovmskb %xmm0, $0
         xorl $$65535, $0
       8:"
            : "=&r"(bits), "=&r"(offset)
            : "r"(a), "r"(b), "r"(length)
            : "xmm0", "xmm1", "cc", "memory"
            : "volatile")
    bits == 0 ? nil : offset.to_i + bits.trailing_zeros_count
  end

  @[TargetFeature("+avx2")]
  def self.first_mismatch(left : Bytes, right : Bytes) : Int32?
    return Scalar.first_mismatch(left, right) if left.size < WIDTH
    return short_first_mismatch(left, right) if left.size >= 49 && left.size < 64
    return SSE2.first_mismatch(left, right) if left.size < 64

    a = left.to_unsafe
    b = right.to_unsafe
    limit = (left.size & ~31).to_u64
    offset = 0_u64
    differences = 0_u32
    # Keep both input loads explicitly unaligned. Unlike a legacy SSE2
    # compare-with-memory operand, vmovdqu has the required memory contract.
    asm("xorq $0, $0
       1:
         vmovdqu ($2,$0), %ymm0
         vmovdqu ($3,$0), %ymm1
         vpcmpeqb %ymm1, %ymm0, %ymm0
         vpmovmskb %ymm0, $1
         notl $1
         testl $1, $1
         jnz 2f
         addq $$32, $0
         cmpq $4, $0
         jb 1b
       2:"
            : "=&r"(offset), "=&r"(differences)
            : "r"(a), "r"(b), "r"(limit)
            : "ymm0", "ymm1", "cc", "memory"
            : "volatile")
    asm("vzeroupper" ::: "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15" : "volatile")
    return offset.to_i + differences.trailing_zeros_count if differences != 0_u32

    i = limit.to_i
    while i < left.size
      return i if left[i] != right[i]
      i += 1
    end
    nil
  end

  @[TargetFeature("+avx2")]
  def self.find_byte_range(input : Bytes, low : UInt8, high : UInt8) : Int32?
    return Scalar.find_byte_range(input, low, high) if input.size < WIDTH
    return SSE2.find_byte_range(input, low, high) if input.size < 64

    base = input.to_unsafe
    limit = (input.size & ~31).to_u64
    offset = 0_u64
    bits = 0_u32
    asm("vmovq $4, %xmm1
         vpbroadcastb %xmm1, %ymm1
         vmovq $5, %xmm2
         vpbroadcastb %xmm2, %ymm2
         vpxor %ymm7, %ymm7, %ymm7
         xorq $0, $0
       1:
         vmovdqu ($2,$0), %ymm0
         vpsubusb %ymm0, %ymm1, %ymm3
         vpcmpeqb %ymm7, %ymm3, %ymm3
         vpsubusb %ymm2, %ymm0, %ymm4
         vpcmpeqb %ymm7, %ymm4, %ymm4
         vpand %ymm3, %ymm4, %ymm3
         vpmovmskb %ymm3, $1
         testl $1, $1
         jnz 2f
         addq $$32, $0
         cmpq $3, $0
         jb 1b
       2:"
            : "=&r"(offset), "=&r"(bits)
            : "r"(base), "r"(limit), "r"(low.to_u64), "r"(high.to_u64)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm7", "cc", "memory"
            : "volatile")
    asm("vzeroupper" ::: "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15" : "volatile")
    return offset.to_i + bits.trailing_zeros_count if bits != 0_u32

    i = limit.to_i
    while i < input.size
      value = input[i]
      return i if value >= low && value <= high
      i += 1
    end
    nil
  end

  @[TargetFeature("+avx2")]
  def self.count_byte_range(input : Bytes, low : UInt8, high : UInt8) : Int32
    return Scalar.count_byte_range(input, low, high) if input.size < WIDTH
    return SSE2.count_byte_range(input, low, high) if input.size < 64

    base = input.to_unsafe
    limit = (input.size & ~31).to_u64
    offset = 0_u64
    total = 0_u64
    asm("vmovq $4, %xmm1
         vpbroadcastb %xmm1, %ymm1
         vmovq $5, %xmm2
         vpbroadcastb %xmm2, %ymm2
         vpxor %ymm7, %ymm7, %ymm7
         vpxor %ymm6, %ymm6, %ymm6
         xorq $1, $1
       1:
         vmovdqu ($2,$1), %ymm0
         vpsubusb %ymm0, %ymm1, %ymm3
         vpcmpeqb %ymm7, %ymm3, %ymm3
         vpsubusb %ymm2, %ymm0, %ymm4
         vpcmpeqb %ymm7, %ymm4, %ymm4
         vpand %ymm3, %ymm4, %ymm3
         vpsubb %ymm3, %ymm7, %ymm3
         vpsadbw %ymm7, %ymm3, %ymm3
         vpaddq %ymm3, %ymm6, %ymm6
         addq $$32, $1
         cmpq $3, $1
         jb 1b
         vextracti128 $$1, %ymm6, %xmm4
         vpaddq %xmm4, %xmm6, %xmm6
         vpsrldq $$8, %xmm6, %xmm4
         vpaddq %xmm4, %xmm6, %xmm6
         vmovq %xmm6, $0"
            : "=&r"(total), "=&r"(offset)
            : "r"(base), "r"(limit), "r"(low.to_u64), "r"(high.to_u64)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm6", "ymm7", "cc", "memory"
            : "volatile")
    asm("vzeroupper" ::: "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15" : "volatile")
    count = total.to_i
    i = limit.to_i
    while i < input.size
      value = input[i]
      count += 1 if value >= low && value <= high
      i += 1
    end
    count
  end
end

module SIMD::X86::AVX2
  private def self.byte_class_plan(byte_class : SIMD::ByteClass) : Tuple(UInt8, UInt8, UInt8, UInt8, UInt8, UInt8)
    case byte_class
    when .ascii_digit?
      {0x00_u8, 0x2f_u8, 0x3a_u8, 0x7f_u8, 0x00_u8, 0x30_u8}
    when .ascii_hex_digit?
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

  @[TargetFeature("+avx2")]
  def self.find_byte_class(input : Bytes, byte_class : SIMD::ByteClass) : Int32?
    return Scalar.find_byte_class(input, byte_class) if input.size < WIDTH
    return SSE2.find_byte_class(input, byte_class) if input.size < 64
    return find_byte_range(input, 0x30_u8, 0x39_u8) if byte_class.ascii_digit?

    fold, r1_low_minus, r1_high_plus, r2_low_minus, r2_high_plus, equal = byte_class_plan(byte_class)
    base = input.to_unsafe
    limit = (input.size & ~31).to_u64
    offset = 0_u64
    bits = 0_u32
    asm("vmovq $4, %xmm1
         vpbroadcastb %xmm1, %ymm1
         vmovq $5, %xmm2
         vpbroadcastb %xmm2, %ymm2
         vmovq $6, %xmm3
         vpbroadcastb %xmm3, %ymm3
         vmovq $7, %xmm4
         vpbroadcastb %xmm4, %ymm4
         vmovq $8, %xmm5
         vpbroadcastb %xmm5, %ymm5
         vmovq $9, %xmm6
         vpbroadcastb %xmm6, %ymm6
         xorq $0, $0
       1:
         vmovdqu ($2,$0), %ymm0
         vpor %ymm1, %ymm0, %ymm7
         vpcmpgtb %ymm2, %ymm0, %ymm8
         vpcmpgtb %ymm0, %ymm3, %ymm9
         vpand %ymm9, %ymm8, %ymm8
         vpcmpgtb %ymm4, %ymm7, %ymm9
         vpcmpgtb %ymm7, %ymm5, %ymm10
         vpand %ymm10, %ymm9, %ymm9
         vpor %ymm9, %ymm8, %ymm8
         vpcmpeqb %ymm6, %ymm0, %ymm9
         vpor %ymm9, %ymm8, %ymm8
         vpmovmskb %ymm8, $1
         testl $1, $1
         jnz 2f
         addq $$32, $0
         cmpq $3, $0
         jb 1b
       2:"
            : "=&r"(offset), "=&r"(bits)
            : "r"(base), "r"(limit), "r"(fold.to_u64), "r"(r1_low_minus.to_u64), "r"(r1_high_plus.to_u64), "r"(r2_low_minus.to_u64), "r"(r2_high_plus.to_u64), "r"(equal.to_u64)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "cc", "memory"
            : "volatile")
    asm("vzeroupper" ::: "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15" : "volatile")
    return offset.to_i + bits.trailing_zeros_count if bits != 0_u32

    i = limit.to_i
    while i < input.size
      return i if Scalar.byte_class?(input[i], byte_class)
      i += 1
    end
    nil
  end

  @[TargetFeature("+avx2")]
  def self.count_byte_class(input : Bytes, byte_class : SIMD::ByteClass) : Int32
    return Scalar.count_byte_class(input, byte_class) if input.size < WIDTH
    return SSE2.count_byte_class(input, byte_class) if input.size < 64
    return count_byte_range(input, 0x30_u8, 0x39_u8) if byte_class.ascii_digit?

    fold, r1_low_minus, r1_high_plus, r2_low_minus, r2_high_plus, equal = byte_class_plan(byte_class)
    base = input.to_unsafe
    limit = (input.size & ~31).to_u64
    total = 0_u64
    offset = 0_u64
    asm("vmovq $4, %xmm1
         vpbroadcastb %xmm1, %ymm1
         vmovq $5, %xmm2
         vpbroadcastb %xmm2, %ymm2
         vmovq $6, %xmm3
         vpbroadcastb %xmm3, %ymm3
         vmovq $7, %xmm4
         vpbroadcastb %xmm4, %ymm4
         vmovq $8, %xmm5
         vpbroadcastb %xmm5, %ymm5
         vmovq $9, %xmm6
         vpbroadcastb %xmm6, %ymm6
         vpxor %ymm11, %ymm11, %ymm11
         vpxor %ymm12, %ymm12, %ymm12
         xorq $1, $1
       1:
         vmovdqu ($2,$1), %ymm0
         vpor %ymm1, %ymm0, %ymm7
         vpcmpgtb %ymm2, %ymm0, %ymm8
         vpcmpgtb %ymm0, %ymm3, %ymm9
         vpand %ymm9, %ymm8, %ymm8
         vpcmpgtb %ymm4, %ymm7, %ymm9
         vpcmpgtb %ymm7, %ymm5, %ymm10
         vpand %ymm10, %ymm9, %ymm9
         vpor %ymm9, %ymm8, %ymm8
         vpcmpeqb %ymm6, %ymm0, %ymm9
         vpor %ymm9, %ymm8, %ymm8
         vpsubb %ymm8, %ymm11, %ymm9
         vpsadbw %ymm11, %ymm9, %ymm9
         vpaddq %ymm9, %ymm12, %ymm12
         addq $$32, $1
         cmpq $3, $1
         jb 1b
         vextracti128 $$1, %ymm12, %xmm9
         vpaddq %xmm9, %xmm12, %xmm12
         vpsrldq $$8, %xmm12, %xmm9
         vpaddq %xmm9, %xmm12, %xmm12
         vmovq %xmm12, $0"
            : "=&r"(total), "=&r"(offset)
            : "r"(base), "r"(limit), "r"(fold.to_u64), "r"(r1_low_minus.to_u64), "r"(r1_high_plus.to_u64), "r"(r2_low_minus.to_u64), "r"(r2_high_plus.to_u64), "r"(equal.to_u64)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "cc", "memory"
            : "volatile")
    asm("vzeroupper" ::: "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15" : "volatile")
    count = total.to_i
    i = limit.to_i
    while i < input.size
      count += 1 if Scalar.byte_class?(input[i], byte_class)
      i += 1
    end
    count
  end

  # POPCNT is not implied by AVX2. All callers must check CPU.popcnt?.
  # Kept separate from +avx2 functions so the compiler cannot accidentally
  # select this instruction under a baseline x86-64 target.
  @[TargetFeature("+avx2,+popcnt")]
  def self.count_byte_class_popcnt(input : Bytes, byte_class : SIMD::ByteClass) : Int32
    raise ArgumentError.new("POPCNT requires CPU/OS eligibility") unless SIMD::CPU.popcnt? && SIMD::CPU.features.avx2?
    return count_byte_class(input, byte_class) if input.size < 64 || byte_class.ascii_digit?

    fold, r1_low_minus, r1_high_plus, r2_low_minus, r2_high_plus, equal = byte_class_plan(byte_class)
    base = input.to_unsafe
    limit = (input.size & ~31).to_u64
    total = 0_u64
    offset = 0_u64
    asm("vmovq $4, %xmm1
         vpbroadcastb %xmm1, %ymm1
         vmovq $5, %xmm2
         vpbroadcastb %xmm2, %ymm2
         vmovq $6, %xmm3
         vpbroadcastb %xmm3, %ymm3
         vmovq $7, %xmm4
         vpbroadcastb %xmm4, %ymm4
         vmovq $8, %xmm5
         vpbroadcastb %xmm5, %ymm5
         vmovq $9, %xmm6
         vpbroadcastb %xmm6, %ymm6
         xorq $0, $0
         xorq $1, $1
       1:
         vmovdqu ($2,$1), %ymm0
         vpor %ymm1, %ymm0, %ymm7
         vpcmpgtb %ymm2, %ymm0, %ymm8
         vpcmpgtb %ymm0, %ymm3, %ymm9
         vpand %ymm9, %ymm8, %ymm8
         vpcmpgtb %ymm4, %ymm7, %ymm9
         vpcmpgtb %ymm7, %ymm5, %ymm10
         vpand %ymm10, %ymm9, %ymm9
         vpor %ymm9, %ymm8, %ymm8
         vpcmpeqb %ymm6, %ymm0, %ymm9
         vpor %ymm9, %ymm8, %ymm8
         vpmovmskb %ymm8, %r10d
         popcntl %r10d, %r10d
         addq %r10, $0
         addq $$32, $1
         cmpq $3, $1
         jb 1b"
            : "=&r"(total), "=&r"(offset)
            : "r"(base), "r"(limit), "r"(fold.to_u64), "r"(r1_low_minus.to_u64), "r"(r1_high_plus.to_u64), "r"(r2_low_minus.to_u64), "r"(r2_high_plus.to_u64), "r"(equal.to_u64)
            : "r10", "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "cc", "memory"
            : "volatile")
    asm("vzeroupper" ::: "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15" : "volatile")
    count = total.to_i
    # The scalar tail depends on the processed-byte asm output, not LLVM's
    # recollection of branch flags across the opaque assembly region.
    i = offset.to_i
    while i < input.size
      count += 1 if Scalar.byte_class?(input[i], byte_class)
      i += 1
    end
    count
  end
end
