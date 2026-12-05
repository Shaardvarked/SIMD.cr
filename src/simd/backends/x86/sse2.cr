# x86-64 SSE2 baseline: fixed 128-bit blocks, unaligned loads and scalar tails.
# Register clobbers name XMM aliases, including for instructions modifying YMM.
# No fixed-register value is expected to survive the asm boundary.

# :nodoc:
module SIMD::X86::SSE2
  WIDTH = 16

  def self.find_byte(input : Bytes, needle : UInt8) : Int32?
    base = input.to_unsafe
    broadcast = needle.to_u64 &* 0x0101010101010101_u64
    i = 0
    if input.size >= WIDTH
      loop do
        bits = 0_u32
        asm("movq $2, %xmm1
           pshufd $$0, %xmm1, %xmm1
           movdqu ($1), %xmm0
           pcmpeqb %xmm1, %xmm0
           pmovmskb %xmm0, $0"
                : "=r"(bits)
                : "r"(base + i), "r"(broadcast)
                : "xmm0", "xmm1", "memory"
                : "volatile")
        return i + bits.trailing_zeros_count if bits != 0_u32
        break if i >= input.size - WIDTH
        i = input.size - i <= WIDTH * 2 ? input.size - WIDTH : i + WIDTH
      end
      return nil
    end
    while i < input.size
      return i if input[i] == needle
      i += 1
    end
    nil
  end

  def self.count_byte(input : Bytes, needle : UInt8) : Int32
    base = input.to_unsafe
    broadcast = needle.to_u64 &* 0x0101010101010101_u64
    count = 0
    i = 0
    while i <= input.size - WIDTH
      bits = 0_u32
      asm("movq $2, %xmm1
           pshufd $$0, %xmm1, %xmm1
           movdqu ($1), %xmm0
           pcmpeqb %xmm1, %xmm0
           pmovmskb %xmm0, $0"
              : "=r"(bits)
              : "r"(base + i), "r"(broadcast)
              : "xmm0", "xmm1", "memory"
              : "volatile")
      count += bits.popcount
      i += WIDTH
    end
    while i < input.size
      count += 1 if input[i] == needle
      i += 1
    end
    count
  end

  def self.first_non_ascii(input : Bytes) : Int32?
    base = input.to_unsafe
    i = 0
    if input.size >= WIDTH
      loop do
        bits = 0_u32
        asm("movdqu ($1), %xmm0
           pmovmskb %xmm0, $0"
                : "=r"(bits)
                : "r"(base + i)
                : "xmm0", "memory"
                : "volatile")
        return i + bits.trailing_zeros_count if bits != 0_u32
        break if i >= input.size - WIDTH
        i = input.size - i <= WIDTH * 2 ? input.size - WIDTH : i + WIDTH
      end
      return nil
    end
    while i < input.size
      return i if input[i] >= 128_u8
      i += 1
    end
    nil
  end

  def self.xor!(input : Bytes, mask : UInt8) : Nil
    base = input.to_unsafe
    broadcast = mask.to_u64 &* 0x0101010101010101_u64
    i = 0
    while i <= input.size - WIDTH
      asm("movq $1, %xmm1
           pshufd $$0, %xmm1, %xmm1
           movdqu ($0), %xmm0
           pxor %xmm1, %xmm0
           movdqu %xmm0, ($0)"
              :: "r"(base + i), "r"(broadcast)
              : "xmm0", "xmm1", "memory"
              : "volatile")
      i += WIDTH
    end
    while i < input.size
      input[i] ^= mask
      i += 1
    end
  end

  def self.add(dst : Slice(Float32), a : Slice(Float32), b : Slice(Float32)) : Nil
    dest = dst.to_unsafe
    left = a.to_unsafe
    right = b.to_unsafe
    i = 0
    while i <= dst.size - 4
      asm("movups ($1), %xmm0
           movups ($2), %xmm1
           addps %xmm1, %xmm0
           movups %xmm0, ($0)"
              :: "r"(dest + i), "r"(left + i), "r"(right + i)
              : "xmm0", "xmm1", "memory"
              : "volatile")
      i += 4
    end
    while i < dst.size
      dst[i] = a[i] + b[i]
      i += 1
    end
  end

  def self.mul(dst : Slice(Float32), a : Slice(Float32), b : Slice(Float32)) : Nil
    dest = dst.to_unsafe
    left = a.to_unsafe
    right = b.to_unsafe
    i = 0
    while i <= dst.size - 4
      asm("movups ($1), %xmm0
           movups ($2), %xmm1
           mulps %xmm1, %xmm0
           movups %xmm0, ($0)"
              :: "r"(dest + i), "r"(left + i), "r"(right + i)
              : "xmm0", "xmm1", "memory"
              : "volatile")
      i += 4
    end
    while i < dst.size
      dst[i] = a[i] * b[i]
      i += 1
    end
  end
end

macro finished
  # :nodoc:
  module ::SIMD::X86::SSE2
  end
end
