# SSE2 byte-set membership and pairwise equality. Broadcast and comparison
# use only baseline SSE2 opcodes; the result is a first-set-bit index.
module SIMD::X86::SSE2
  def self.find_any2(input : Bytes, first : UInt8, second : UInt8) : Int32?
    base = input.to_unsafe
    a = first.to_u64 &* 0x0101010101010101_u64
    b = second.to_u64 &* 0x0101010101010101_u64
    i = 0
    if input.size >= WIDTH
      loop do
        bits = 0_u32
        asm("movq $2, %xmm1
             pshufd $$0, %xmm1, %xmm1
             movq $3, %xmm2
             pshufd $$0, %xmm2, %xmm2
             movdqu ($1), %xmm0
             movdqa %xmm0, %xmm3
             pcmpeqb %xmm1, %xmm0
             pcmpeqb %xmm2, %xmm3
             por %xmm3, %xmm0
             pmovmskb %xmm0, $0"
                : "=r"(bits)
                : "r"(base + i), "r"(a), "r"(b)
                : "xmm0", "xmm1", "xmm2", "xmm3", "memory"
                : "volatile")
        return i + bits.trailing_zeros_count if bits != 0_u32
        break if i >= input.size - WIDTH
        i = input.size - i <= WIDTH * 2 ? input.size - WIDTH : i + WIDTH
      end
      return nil
    end
    Scalar.find_any2(input, first, second)
  end

  def self.find_any3(input : Bytes, first : UInt8, second : UInt8, third : UInt8) : Int32?
    base = input.to_unsafe
    a = first.to_u64 &* 0x0101010101010101_u64
    b = second.to_u64 &* 0x0101010101010101_u64
    c = third.to_u64 &* 0x0101010101010101_u64
    i = 0
    if input.size >= WIDTH
      loop do
        bits = 0_u32
        asm("movq $2, %xmm1
             pshufd $$0, %xmm1, %xmm1
             movq $3, %xmm2
             pshufd $$0, %xmm2, %xmm2
             movq $4, %xmm3
             pshufd $$0, %xmm3, %xmm3
             movdqu ($1), %xmm0
             movdqa %xmm0, %xmm4
             movdqa %xmm0, %xmm5
             pcmpeqb %xmm1, %xmm0
             pcmpeqb %xmm2, %xmm4
             pcmpeqb %xmm3, %xmm5
             por %xmm4, %xmm0
             por %xmm5, %xmm0
             pmovmskb %xmm0, $0"
                : "=r"(bits)
                : "r"(base + i), "r"(a), "r"(b), "r"(c)
                : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "memory"
                : "volatile")
        return i + bits.trailing_zeros_count if bits != 0_u32
        break if i >= input.size - WIDTH
        i = input.size - i <= WIDTH * 2 ? input.size - WIDTH : i + WIDTH
      end
      return nil
    end
    Scalar.find_any3(input, first, second, third)
  end

  def self.find_any4(input : Bytes, n0 : UInt8, n1 : UInt8, n2 : UInt8, n3 : UInt8) : Int32?
    return Scalar.find_any4(input, n0, n1, n2, n3) if input.size < WIDTH

    base = input.to_unsafe
    limit = (input.size & ~15).to_u64
    repeat = 0x0101010101010101_u64
    w0 = n0.to_u64 &* repeat
    w1 = n1.to_u64 &* repeat
    w2 = n2.to_u64 &* repeat
    w3 = n3.to_u64 &* repeat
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
         jb 1b
       2:"
            : "=&r"(offset), "=&r"(bits)
            : "r"(base), "r"(limit), "r"(w0), "r"(w1), "r"(w2), "r"(w3)
            : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "cc", "memory"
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

  @[TargetFeature("+ssse3")]
  def self.find_any_nibble_exact_ssse3(haystack : Bytes, lo_lut : StaticArray(UInt8, 16), hi_lut : StaticArray(UInt8, 16), bitmap : StaticArray(UInt64, 4)) : Int32?
    return Scalar.find_any_of_bitmap(haystack, bitmap) if haystack.size < WIDTH

    base = haystack.to_unsafe
    limit = (haystack.size & ~15).to_u64
    lo_ptr = lo_lut.to_unsafe
    hi_ptr = hi_lut.to_unsafe
    mask_0f = 0x0f0f0f0f0f0f0f0f_u64
    offset = 0_u64
    bits = 0_u32
    asm("movdqu ($4), %xmm1
         movdqu ($5), %xmm2
         movq $6, %xmm3
         pshufd $$0, %xmm3, %xmm3
         pxor %xmm4, %xmm4
         xorq $0, $0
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
         testl $1, $1
         jnz 2f
         addq $$16, $0
         cmpq $3, $0
         jb 1b
       2:"
            : "=&r"(offset), "=&r"(bits)
            : "r"(base), "r"(limit), "r"(lo_ptr), "r"(hi_ptr), "r"(mask_0f)
            : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "cc", "memory"
            : "volatile")
    return offset.to_i + bits.trailing_zeros_count if bits != 0_u32

    Scalar.find_any_of_bitmap(haystack, bitmap, limit.to_i)
  end

  @[TargetFeature("+ssse3")]
  def self.find_any_nibble_verified_ssse3(haystack : Bytes, lo_lut : StaticArray(UInt8, 16), hi_lut : StaticArray(UInt8, 16), bitmap : StaticArray(UInt64, 4)) : Int32?
    return Scalar.find_any_of_bitmap(haystack, bitmap) if haystack.size < WIDTH

    base = haystack.to_unsafe
    limit = (haystack.size & ~15).to_u64
    lo_ptr = lo_lut.to_unsafe
    hi_ptr = hi_lut.to_unsafe
    mask_0f = 0x0f0f0f0f0f0f0f0f_u64
    offset = 0_u64
    while offset < limit
      cur_offset = offset
      next_offset = 0_u64
      bits = 0_u32
      asm("movdqu ($4), %xmm1
           movdqu ($5), %xmm2
           movq $6, %xmm3
           pshufd $$0, %xmm3, %xmm3
           pxor %xmm4, %xmm4
           movq $7, $0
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
           testl $1, $1
           jnz 2f
           addq $$16, $0
           cmpq $3, $0
           jb 1b
         2:"
              : "=&r"(next_offset), "=&r"(bits)
              : "r"(base), "r"(limit), "r"(lo_ptr), "r"(hi_ptr), "r"(mask_0f), "r"(cur_offset)
              : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "cc", "memory"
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

  def self.first_mismatch(left : Bytes, right : Bytes) : Int32?
    a = left.to_unsafe
    b = right.to_unsafe
    i = 0
    if left.size >= WIDTH
      loop do
        bits = 0_u32
        asm("movdqu ($1), %xmm0
             movdqu ($2), %xmm1
             pcmpeqb %xmm1, %xmm0
             pmovmskb %xmm0, $0"
                : "=r"(bits)
                : "r"(a + i), "r"(b + i)
                : "xmm0", "xmm1", "memory"
                : "volatile")
        difference = (~bits) & 0xffff_u32
        return i + difference.trailing_zeros_count if difference != 0_u32
        break if i >= left.size - WIDTH
        i = left.size - i <= WIDTH * 2 ? left.size - WIDTH : i + WIDTH
      end
      return nil
    end
    Scalar.first_mismatch(left, right)
  end

  def self.find_byte_range(input : Bytes, low : UInt8, high : UInt8) : Int32?
    base = input.to_unsafe
    low_broadcast = low.to_u64 &* 0x0101010101010101_u64
    high_broadcast = high.to_u64 &* 0x0101010101010101_u64
    i = 0
    if input.size >= WIDTH
      loop do
        bits = 0_u32
        asm("movq $2, %xmm1
             pshufd $$0, %xmm1, %xmm1
             movq $3, %xmm2
             pshufd $$0, %xmm2, %xmm2
             pxor %xmm7, %xmm7
             movdqu ($1), %xmm0
             movdqa %xmm1, %xmm3
             psubusb %xmm0, %xmm3
             pcmpeqb %xmm7, %xmm3
             movdqa %xmm0, %xmm4
             psubusb %xmm2, %xmm4
             pcmpeqb %xmm7, %xmm4
             pand %xmm4, %xmm3
             pmovmskb %xmm3, $0"
                : "=r"(bits)
                : "r"(base + i), "r"(low_broadcast), "r"(high_broadcast)
                : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm7", "memory"
                : "volatile")
        return i + bits.trailing_zeros_count if bits != 0_u32
        break if i >= input.size - WIDTH
        i = input.size - i <= WIDTH * 2 ? input.size - WIDTH : i + WIDTH
      end
      return nil
    end
    Scalar.find_byte_range(input, low, high)
  end

  def self.count_byte_range(input : Bytes, low : UInt8, high : UInt8) : Int32
    base = input.to_unsafe
    low_broadcast = low.to_u64 &* 0x0101010101010101_u64
    high_broadcast = high.to_u64 &* 0x0101010101010101_u64
    count = 0
    i = 0
    while i <= input.size - WIDTH
      bits = 0_u32
      asm("movq $2, %xmm1
           pshufd $$0, %xmm1, %xmm1
           movq $3, %xmm2
           pshufd $$0, %xmm2, %xmm2
           pxor %xmm7, %xmm7
           movdqu ($1), %xmm0
           movdqa %xmm1, %xmm3
           psubusb %xmm0, %xmm3
           pcmpeqb %xmm7, %xmm3
           movdqa %xmm0, %xmm4
           psubusb %xmm2, %xmm4
           pcmpeqb %xmm7, %xmm4
           pand %xmm4, %xmm3
           pmovmskb %xmm3, $0"
              : "=r"(bits)
              : "r"(base + i), "r"(low_broadcast), "r"(high_broadcast)
              : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm7", "memory"
              : "volatile")
      count += bits.popcount
      i += WIDTH
    end
    while i < input.size
      value = input[i]
      count += 1 if value >= low && value <= high
      i += 1
    end
    count
  end
end

module SIMD::X86::SSE2
  # Descriptor: fold mask, range-1 low-1/high+1, range-2 low-1/high+1,
  # equality byte. A disabled range uses low-1 = 0x7f, which no signed byte
  # can exceed. The equality byte is always a member of the class, so no
  # separate enable mask is needed.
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

  def self.find_byte_class(input : Bytes, byte_class : SIMD::ByteClass) : Int32?
    return Scalar.find_byte_class(input, byte_class) if input.size < WIDTH
    return find_byte_range(input, 0x30_u8, 0x39_u8) if byte_class.ascii_digit?

    fold, r1_low_minus, r1_high_plus, r2_low_minus, r2_high_plus, equal = byte_class_plan(byte_class)
    repeat = 0x0101010101010101_u64
    fold_word = fold.to_u64 &* repeat
    r1_low_word = r1_low_minus.to_u64 &* repeat
    r1_high_word = r1_high_plus.to_u64 &* repeat
    r2_low_word = r2_low_minus.to_u64 &* repeat
    r2_high_word = r2_high_plus.to_u64 &* repeat
    equal_word = equal.to_u64 &* repeat
    base = input.to_unsafe
    limit = (input.size & ~15).to_u64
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
         jb 1b
       2:"
            : "=&r"(offset), "=&r"(bits)
            : "r"(base), "r"(limit), "r"(fold_word), "r"(r1_low_word), "r"(r1_high_word), "r"(r2_low_word), "r"(r2_high_word), "r"(equal_word)
            : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "cc", "memory"
            : "volatile")
    return offset.to_i + bits.trailing_zeros_count if bits != 0_u32

    i = limit.to_i
    while i < input.size
      return i if Scalar.byte_class?(input[i], byte_class)
      i += 1
    end
    nil
  end

  def self.count_byte_class(input : Bytes, byte_class : SIMD::ByteClass) : Int32
    return Scalar.count_byte_class(input, byte_class) if input.size < WIDTH
    return count_byte_range(input, 0x30_u8, 0x39_u8) if byte_class.ascii_digit?

    fold, r1_low_minus, r1_high_plus, r2_low_minus, r2_high_plus, equal = byte_class_plan(byte_class)
    repeat = 0x0101010101010101_u64
    fold_word = fold.to_u64 &* repeat
    r1_low_word = r1_low_minus.to_u64 &* repeat
    r1_high_word = r1_high_plus.to_u64 &* repeat
    r2_low_word = r2_low_minus.to_u64 &* repeat
    r2_high_word = r2_high_plus.to_u64 &* repeat
    equal_word = equal.to_u64 &* repeat
    base = input.to_unsafe
    limit = (input.size & ~15).to_u64
    total = 0_u64
    offset = 0_u64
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
         pxor %xmm11, %xmm11
         pxor %xmm12, %xmm12
         xorq $1, $1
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
         movdqa %xmm11, %xmm9
         psubb %xmm8, %xmm9
         psadbw %xmm11, %xmm9
         paddq %xmm9, %xmm12
         addq $$16, $1
         cmpq $3, $1
         jb 1b
         movdqa %xmm12, %xmm9
         psrldq $$8, %xmm9
         paddq %xmm9, %xmm12
         movq %xmm12, $0"
            : "=&r"(total), "=&r"(offset)
            : "r"(base), "r"(limit), "r"(fold_word), "r"(r1_low_word), "r"(r1_high_word), "r"(r2_low_word), "r"(r2_high_word), "r"(equal_word)
            : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "cc", "memory"
            : "volatile")
    count = total.to_i
    i = limit.to_i
    while i < input.size
      count += 1 if Scalar.byte_class?(input[i], byte_class)
      i += 1
    end
    count
  end
end
