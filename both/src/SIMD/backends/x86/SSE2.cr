# x86-64 SSE2 baseline with fixed 128-bit blocks and unaligned loads. The
# byte scans here use Scalar below 16 bytes. Longer scans cover the end
# with a final full block, masked for counts. `xor!` uses a scalar tail.
# Register clobbers name the XMM registers each asm block writes.
# No fixed-register value is expected to survive the asm boundary.

# :nodoc:
module SIMD::X86::SSE2
  WIDTH = 16

  # Sixteen 0x00 then sixteen 0xFF: the 16 bytes from offset k keep only the
  # last k bytes of a block. The count kernels mask the block ending at the
  # input's end with it, so the bytes they already counted are not counted again.
  private COUNT_TAIL_MASK = "\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\xFF\xFF\xFF\xFF\xFF\xFF\xFF\xFF\xFF\xFF\xFF\xFF\xFF\xFF\xFF\xFF"

  @[AlwaysInline]
  # :nodoc: Loads 4 to 15 bytes of `input` into one vector, half from each end, and
  # returns from the caller with the first match. `classify` turns `xmm0` into a
  # mask with a bit for each matching byte, in `$0`. Where the halves overlap, the
  # lower lane of a byte comes first. Under 4 bytes it does nothing. With `position`
  # it returns what `SIMD.position_or_nil` takes.
  private macro return_short_match(input, classify, values, clobbers, position = false)
    {% for load in [{8, "movq ($1), %xmm0\n movhps ($2), %xmm0", 0xffff},
                    {4, "movd ($1), %xmm0\n movd ($2), %xmm1\n punpckldq %xmm1, %xmm0", 0xff}] %}
      {% bytes, read, lanes = load %}
      if {{input}}.size >= {{bytes}}
        %bits = 0_u32
        # Locals, as an `asm` operand that calls a getter gets the wrong address.
        %front = {{input}}.to_unsafe
        %back = %front + ({{input}}.size &- {{bytes}})
        {% for value, k in values %} %value{k} = {{value}}
        {% end %}
        asm("{{read.id}}
             {{classify.id}}
             andl $${{lanes}}, $0"
                : "=&r"(%bits)
                : "r"(%front), "r"(%back){% for value, k in values %}, "r"(%value{k}){% end %}
                : "xmm0", {{clobbers.splat}}, "cc", "memory"
                : "volatile")
        return {{position ? "-1_i64".id : nil}} if %bits == 0_u32
        %lane = %bits.trailing_zeros_count.{{position ? "to_i64!".id : "to_i32!".id}}
        return %lane < {{bytes}} ? %lane : %lane &+ {{input}}.size &- {{bytes * 2}}
      end
    {% end %}
  end

  @[AlwaysInline]
  private def self.short_byte_position(input : Bytes, needle : UInt8) : Int64
    return_short_match(input,
      "movq $3, %xmm1
       pshufd $$0, %xmm1, %xmm1
       pcmpeqb %xmm1, %xmm0
       pmovmskb %xmm0, $0",
      [needle.to_u64 &* 0x0101010101010101_u64], ["xmm1"], position: true)
    ptr = input.to_unsafe
    i = 0_i64
    while i < input.size
      return i if ptr[i] == needle
      i &+= 1
    end
    -1_i64
  end

  def self.find_byte(input : Bytes, needle : UInt8) : Int32?
    SIMD.position_or_nil(byte_position(input, needle))
  end

  # :nodoc: `find_byte`, which returns a position as `SIMD.position_or_nil` takes it.
  def self.byte_position(input : Bytes, needle : UInt8) : Int64
    return short_byte_position(input, needle) if input.size < WIDTH

    base = input.to_unsafe
    last = (input.size - WIDTH).to_u64
    w = needle.to_u64 &* 0x0101010101010101_u64
    if input.size < 2 * WIDTH
      # 16 to 31 bytes: the block at 0, then the block ending at the input's end
      # (skipped at 16 bytes), with no loop; a match in the first is the earliest.
      head = 0_u32
      tail = 0_u32
      asm("movq $4, %xmm1
           pshufd $$0, %xmm1, %xmm1
           movdqu ($2), %xmm0
           pcmpeqb %xmm1, %xmm0
           pmovmskb %xmm0, $0
           xorl $1, $1
           testq $3, $3
           jz 1f
           movdqu ($2,$3), %xmm0
           pcmpeqb %xmm1, %xmm0
           pmovmskb %xmm0, $1
         1:"
              : "=&r"(head), "=&r"(tail)
              : "r"(base), "r"(last), "r"(w)
              : "xmm0", "xmm1", "cc", "memory"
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
         xorq $0, $0
         .p2align 5
       1:
         movdqu ($2,$0), %xmm0
         pcmpeqb %xmm1, %xmm0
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
            : "r"(base), "r"(last), "r"(w)
            : "xmm0", "xmm1", "cc", "memory"
            : "volatile")
    return offset.to_i64! &+ bits.trailing_zeros_count if bits != 0_u32
    -1_i64
  end

  @[AlwaysInline]
  def self.count_byte(input : Bytes, needle : UInt8) : Int32
    return Scalar.count_byte_in_words(input, needle) if input.size < WIDTH

    base = input.to_unsafe
    last = (input.size - WIDTH).to_u64
    tail_mask = COUNT_TAIL_MASK.to_unsafe + (input.size & (WIDTH - 1))
    w = needle.to_u64 &* 0x0101010101010101_u64
    total = 0_u64
    if input.size < 2 * WIDTH
      # 16 to 31 bytes: the block at 0, then the block ending at the input's end
      # masked (skipped at 16 bytes), with no loop.
      asm("movq $4, %xmm1
           pshufd $$0, %xmm1, %xmm1
           pxor %xmm14, %xmm14
           movdqu ($1), %xmm0
           pcmpeqb %xmm1, %xmm0
           psadbw %xmm14, %xmm0
           movdqa %xmm0, %xmm15
           testq $2, $2
           jz 1f
           movdqu ($1,$2), %xmm0
           pcmpeqb %xmm1, %xmm0
           movdqu ($3), %xmm13
           pand %xmm13, %xmm0
           psadbw %xmm14, %xmm0
           paddq %xmm0, %xmm15
         1:
           pshufd $$0xee, %xmm15, %xmm13
           paddq %xmm13, %xmm15
           movq %xmm15, $0"
              : "=&r"(total)
              : "r"(base), "r"(last), "r"(tail_mask), "r"(w)
              : "xmm0", "xmm1", "xmm13", "xmm14", "xmm15", "cc", "memory"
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
         pxor %xmm14, %xmm14
         pxor %xmm15, %xmm15
         xorq $1, $1
         .p2align 5
       1:
         movdqu ($2,$1), %xmm0
         pcmpeqb %xmm1, %xmm0
         psadbw %xmm14, %xmm0
         paddq %xmm0, %xmm15
         addq $$16, $1
         cmpq $3, $1
         jbe 1b
         subq $$16, $1
         cmpq $3, $1
         je 3f
         movdqu ($2,$3), %xmm0
         pcmpeqb %xmm1, %xmm0
         movdqu ($4), %xmm13
         pand %xmm13, %xmm0
         psadbw %xmm14, %xmm0
         paddq %xmm0, %xmm15
       3:
         pshufd $$0xee, %xmm15, %xmm13
         paddq %xmm13, %xmm15
         movq %xmm15, $0"
            : "=&r"(total), "=&r"(offset)
            : "r"(base), "r"(last), "r"(tail_mask), "r"(w)
            : "xmm0", "xmm1", "xmm13", "xmm14", "xmm15", "cc", "memory"
            : "volatile")
    (total // 255).to_i
  end

  @[AlwaysInline]
  def self.first_non_ascii(input : Bytes) : Int32?
    return Scalar.first_non_ascii(input) if input.size < WIDTH

    base = input.to_unsafe
    last = (input.size - WIDTH).to_u64
    if input.size < 2 * WIDTH
      # 16 to 31 bytes: the block at 0, then the block ending at the input's end
      # (skipped at 16 bytes), with no loop; a match in the first is the earliest.
      head = 0_u32
      tail = 0_u32
      asm("movdqu ($2), %xmm0
           pmovmskb %xmm0, $0
           xorl $1, $1
           testq $3, $3
           jz 1f
           movdqu ($2,$3), %xmm0
           pmovmskb %xmm0, $1
         1:"
              : "=&r"(head), "=&r"(tail)
              : "r"(base), "r"(last)
              : "xmm0", "cc", "memory"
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
            : "r"(base), "r"(last)
            : "xmm0", "cc", "memory"
            : "volatile")
    return offset.to_i + bits.trailing_zeros_count if bits != 0_u32
    nil
  end

  def self.xor!(input : Bytes, mask : UInt8) : Nil
    base = input.to_unsafe
    broadcast = mask.to_u64 &* 0x0101010101010101_u64
    n = input.size.to_i64
    stop = n & -16_i64
    i = 0_i64
    while i < stop
      asm("movq $1, %xmm1
           pshufd $$0, %xmm1, %xmm1
           movdqu ($0), %xmm0
           pxor %xmm1, %xmm0
           movdqu %xmm0, ($0)"
              :: "r"(base + i), "r"(broadcast)
              : "xmm0", "xmm1", "memory"
              : "volatile")
      i &+= WIDTH
    end
    remaining = (n &- i) & 15_i64
    while remaining > 0
      byte = base + i
      byte.value ^= mask
      i &+= 1_i64
      remaining &-= 1_i64
    end
  end
end

macro finished
  # :nodoc:
  module ::SIMD::X86::SSE2
  end
end
