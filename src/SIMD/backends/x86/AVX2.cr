# Optional AVX2 kernels. The annotated methods contain every AVX2 instruction;
# entrypoints must check OS-enabled YMM state and CPUID before calling them.
# Inline assembly is opaque to LLVM AVX/SSE transition cleanup: every path that
# executes a YMM instruction clears upper register state before returning.

# :nodoc:
module SIMD::X86::AVX2
  WIDTH = 32

  # 32 zero bytes, then 32 0xFF bytes: the 32 bytes from offset k keep the last
  # k bytes of a block. The count kernels mask the block ending at the input's
  # end with it, so the bytes they already counted are not counted again.
  private COUNT_TAIL_MASK = "\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\xFF\xFF\xFF\xFF\xFF\xFF\xFF\xFF\xFF\xFF\xFF\xFF\xFF\xFF\xFF\xFF\xFF\xFF\xFF\xFF\xFF\xFF\xFF\xFF\xFF\xFF\xFF\xFF\xFF\xFF\xFF\xFF"

  # :nodoc: Searches 32 to 64 bytes, the vector at each end, and returns from the
  # caller. `SIMD.byte_position` holds this code itself, as the call to a kernel and its
  # tests of the length took longer than the search.
  #
  # The caller may be built without AVX. LLVM then ignores a clobber of `ymm0` without
  # an error, so the registers written here are also listed as `xmm0` to `xmm2`. On
  # Windows the caller must be built with AVX, because of `finish_win64_avx`.
  macro return_position_to_64(input, needle)
    %base = {{input}}.to_unsafe
    %last = %base + ({{input}}.size &- 32)
    %byte = {{needle}}.to_u64
    %head = 0_u32
    %tail = 0_u32
    asm("vmovq $4, %xmm0
         vpbroadcastb %xmm0, %ymm0
         vpcmpeqb ($2), %ymm0, %ymm1
         vpcmpeqb ($3), %ymm0, %ymm2
         vpmovmskb %ymm1, $0
         vpmovmskb %ymm2, $1
         vzeroupper"
            : "=&r"(%head), "=&r"(%tail)
            : "r"(%base), "r"(%last), "r"(%byte)
            : "xmm0", "xmm1", "xmm2", "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory"
            : "volatile")
    SIMD::X86.finish_win64_avx
    return %head.trailing_zeros_count.to_i64! if %head != 0_u32
    return %tail.trailing_zeros_count.to_i64! &+ {{input}}.size &- 32 if %tail != 0_u32
    return -1_i64
  end

  @[TargetFeature("+avx2", cpu: "x86-64")]
  def self.byte_position(input : Bytes, needle : UInt8) : Int64
    return SSE2.byte_position(input, needle) if LLVM.expect_i1(input.size < WIDTH, false)
    if input.size <= 2 * WIDTH
      return_position_to_64(input, needle)
    end
    byte_position_over_64(input, needle)
  end

  def self.find_byte(input : Bytes, needle : UInt8) : Int32?
    SIMD.position_or_nil(byte_position(input, needle))
  end

  # :nodoc: The input must have more than 64 bytes. The assembly ends with `vzeroupper`, and
  # `-vzeroupper` keeps LLVM from adding another. The position is less than the length, so it
  # needs no overflow checks. Without the three, text takes 2 to 3% less time on Zen 3. The
  # hint keeps the test for a match a branch, where LLVM would pick two `cmov`.
  @[TargetFeature("+avx2,-vzeroupper", cpu: "x86-64")]
  def self.byte_position_over_64(input : Bytes, needle : UInt8) : Int64
    # 128 bytes per step (label 1): four compares or-ed into one mask to
    # test, a match then located in the step (label 7). The 1 to 127 bytes
    # left, or a whole input of 65 to 128 bytes, run with no loop. This takes
    # one block up to 32 bytes, two up to 64, three up to 96 (label 3), else
    # four (label 4). The last block ends at the input's end and can overlap
    # earlier blocks, avoiding a scalar tail. The kernel tests the combined
    # mask and locates a match in block order. `bits` is 0 when nothing matched.
    # The other AVX2 find kernels here and in AVX2/byte-search.cr take the same steps,
    # except find_any_nibble_verified, which takes one 32-byte block per step.
    #
    # Inputs up to 128 bytes come first and longer ones jump to label 50. Those from
    # 512 bytes go on to label 51, so that the others start the loop with one jump.
    #
    # From 512 bytes it tests the first two blocks together. From 768 it then steps to a
    # 32-byte boundary, so that no load of the loop crosses a cache line. At an odd address
    # half of them would, and each counts as two loads. In the loop `offset` holds the
    # address, as a load with an index cannot stay part of the comparison on Intel CPUs.
    #
    # The two blocks, and the `cmov`s in place of a branch at label 7, save wrongly guessed
    # branches in text that is new to the CPU. Testing four blocks one by one took 7 to 16%
    # less time where matches lie 1 to 16 bytes apart, but 18 to 30% more up to 32, 64 or
    # 100 bytes apart, where the CPU has to guess which block has the match.
    #
    # The padding before label 50 is never run. It puts the loop, 20 or 21 bytes on, at the
    # start of a 64-byte line of code. At other places the search took up to 28% longer on
    # Zen 3 and 13% on Zen 4.
    base = input.to_unsafe
    n = input.size.to_u64
    offset = 0_u64
    bits = 0_u64
    tmp = 0_u64
    {% begin %}
    {% start = env("START") || "P1"; exit = env("EXIT") || "c" %}
    asm("vmovq $5, %xmm1
         vpbroadcastb %xmm1, %ymm1
         xorq $0, $0
         movq $4, $2
         cmpq $$128, $4
         ja 50f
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
         .p2align 6
         .skip 43, 0xcc
       50:
         cmpq $$512, $4
         jae 51f
       5:
         leaq -128($3,$4), $2
         addq $3, $0
         .p2align 5
       1:
         vpcmpeqb ($0), %ymm1, %ymm8
         vpcmpeqb 32($0), %ymm1, %ymm9
         vpcmpeqb 64($0), %ymm1, %ymm10
         vpcmpeqb 96($0), %ymm1, %ymm11
         vpor %ymm9, %ymm8, %ymm12
         vpor %ymm11, %ymm10, %ymm13
         vpor %ymm13, %ymm12, %ymm12
         vpmovmskb %ymm12, ${1:k}
         testl ${1:k}, ${1:k}
         jnz 7f
         subq $$-128, $0
         cmpq $2, $0
         jbe 1b
         subq $3, $0
         cmpq $4, $0
         jae 8f
         movq $4, $2
         subq $0, $2
         cmpq $$64, $2
         ja 4b
         cmpq $$32, $2
         ja 32f
         vmovdqu -32($3,$4), %ymm11
         vpcmpeqb %ymm1, %ymm11, %ymm11
       69:
         vpmovmskb %ymm11, ${1:k}
         leaq -32($4), $0
         jmp 9f
       51:
         {% if start.starts_with?("S") %}
           {% for k in 0...start[1..1].to_i %}
             vpcmpeqb {{k * 32}}($3), %ymm1, %ymm8
             vpmovmskb %ymm8, ${1:k}
             testl ${1:k}, ${1:k}
             jnz 9f
             addq $$32, $0
           {% end %}
         {% elsif start == "Q1" %}
           vpcmpeqb ($3), %ymm1, %ymm8
           vpcmpeqb 32($3), %ymm1, %ymm9
           vpcmpeqb 64($3), %ymm1, %ymm10
           vpcmpeqb 96($3), %ymm1, %ymm11
           vpor %ymm9, %ymm8, %ymm12
           vpor %ymm11, %ymm10, %ymm13
           vpor %ymm13, %ymm12, %ymm12
           addq $3, $0
           vpmovmskb %ymm12, ${1:k}
           testl ${1:k}, ${1:k}
           jnz 7f
           movl $$128, ${0:k}
         {% else %}
           {% for k in 0...(start == "B2" ? 2 : 1) %}
             vpcmpeqb {{k * 64}}($3), %ymm1, %ymm8
             vpcmpeqb {{k * 64 + 32}}($3), %ymm1, %ymm9
             vpmovmskb %ymm8, ${1:k}
             vpmovmskb %ymm9, ${2:k}
             shlq $$32, $2
             orq $2, $1
             jnz 9f
             addq $$64, $0
           {% end %}
         {% end %}
         cmpq $$768, $4
         jb 5b
         leaq {{start == "S1" ? 0 : start == "P1" || start == "S2" ? 32 : 96}}($3), $0
         orq $$31, $0
         subq $3, $0
         incq $0
         jmp 5b
       7:
         subq $3, $0
         {% if exit == "b" %}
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
         {% else %}
         vpmovmskb %ymm10, ${1:k}
         vpmovmskb %ymm11, ${2:k}
         shlq $$32, $2
         orq $2, $1
         vpmovmskb %ymm8, ${2:k}
         vpmovmskb %ymm9, %r11d
         shlq $$32, %r11
         orq %r11, $2
         leaq 64($0), %r11
         cmovnzq $2, $1
         cmovzq %r11, $0
         {% end %}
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
         jmp 69b
       62:
         vpmovmskb %ymm8, ${1:k}
         testl ${1:k}, ${1:k}
         jnz 9f
         jmp 69b
       32:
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
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "r11", "cc", "memory"
            : "volatile")
    {% end %}
    SIMD::X86.finish_win64_avx
    return -1_i64 if LLVM.expect_i1(bits == 0_u64, false)
    (offset &+ bits.trailing_zeros_count).to_i64!
  end

  @[TargetFeature("+avx2", cpu: "x86-64")]
  def self.count_byte(input : Bytes, needle : UInt8) : Int32
    return SSE2.count_byte(input, needle) if input.size < WIDTH
    # From 32 to 63 bytes the bounded two-load POPCNT kernel stays faster.
    return short_count_byte_popcnt(input, needle) if input.size < 64 && CPU.popcnt?

    # 128 bytes per step (label 1): four compares, each match -1, added and
    # subtracted from one byte-lane counter, widened by `vpsadbw` into 64-bit
    # totals once per 62 steps (a lane gains at most 4 per step, and the tail
    # at most 4 more). The 0 to 127 bytes left run as up to three whole blocks
    # and, for the last 1 to 31, the block ending at the input's end, its bytes
    # already counted cleared with COUNT_TAIL_MASK (label 4), so no scalar tail
    # runs. `count_byte_range` and `count_byte_class` share this layout.
    base = input.to_unsafe
    n = input.size.to_u64
    total = 0_u64
    offset = 0_u64
    steps = 0_u64
    last = 0_u64
    asm("vmovq $7, %xmm1
         vpbroadcastb %xmm1, %ymm1
         vpxor %ymm7, %ymm7, %ymm7
         vpxor %ymm0, %ymm0, %ymm0
         vpxor %ymm15, %ymm15, %ymm15
         xorq $1, $1
         cmpq $$128, $5
         jb 2f
         leaq -128($5), $3
       3:
         movl $$62, ${2:k}
       1:
         vmovdqu ($4,$1), %ymm8
         vmovdqu 32($4,$1), %ymm9
         vmovdqu 64($4,$1), %ymm10
         vmovdqu 96($4,$1), %ymm11
         vpcmpeqb %ymm1, %ymm8, %ymm8
         vpcmpeqb %ymm1, %ymm9, %ymm9
         vpcmpeqb %ymm1, %ymm10, %ymm10
         vpcmpeqb %ymm1, %ymm11, %ymm11
         vpaddb %ymm9, %ymm8, %ymm8
         vpaddb %ymm11, %ymm10, %ymm10
         vpaddb %ymm10, %ymm8, %ymm8
         vpsubb %ymm8, %ymm15, %ymm15
         addq $$128, $1
         cmpq $3, $1
         ja 2f
         decl ${2:k}
         jnz 1b
         vpsadbw %ymm7, %ymm15, %ymm12
         vpaddq %ymm12, %ymm0, %ymm0
         vpxor %ymm15, %ymm15, %ymm15
         jmp 3b
       2:
         movq $5, $2
         subq $1, $2
         cmpq $$32, $2
         jb 4f
         vmovdqu ($4,$1), %ymm8
         vpcmpeqb %ymm1, %ymm8, %ymm8
         vpsubb %ymm8, %ymm15, %ymm15
         cmpq $$64, $2
         jb 4f
         vmovdqu 32($4,$1), %ymm8
         vpcmpeqb %ymm1, %ymm8, %ymm8
         vpsubb %ymm8, %ymm15, %ymm15
         cmpq $$96, $2
         jb 4f
         vmovdqu 64($4,$1), %ymm8
         vpcmpeqb %ymm1, %ymm8, %ymm8
         vpsubb %ymm8, %ymm15, %ymm15
       4:
         andl $$31, ${2:k}
         jz 6f
         vmovdqu -32($4,$5), %ymm8
         vpcmpeqb %ymm1, %ymm8, %ymm8
         vmovdqu ($6,$2), %ymm13
         vpand %ymm13, %ymm8, %ymm8
         vpsubb %ymm8, %ymm15, %ymm15
       6:
         vpsadbw %ymm7, %ymm15, %ymm12
         vpaddq %ymm12, %ymm0, %ymm0
         vextracti128 $$1, %ymm0, %xmm12
         vpaddq %xmm12, %xmm0, %xmm0
         vpsrldq $$8, %xmm0, %xmm12
         vpaddq %xmm12, %xmm0, %xmm0
         vmovq %xmm0, $0
         vzeroupper"
            : "=&r"(total), "=&r"(offset), "=&r"(steps), "=&r"(last)
            : "r"(base), "r"(n), "r"(COUNT_TAIL_MASK.to_unsafe), "r"(needle.to_u64)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory"
            : "volatile")
    SIMD::X86.finish_win64_avx
    total.to_i
  end

  @[TargetFeature("+avx2", cpu: "x86-64")]
  def self.first_non_ascii(input : Bytes) : Int32?
    return SSE2.first_non_ascii(input) if input.size < WIDTH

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
    SIMD::X86.finish_win64_avx
    bits != 0_u64 ? offset.to_i + bits.trailing_zeros_count : nil
  end

  @[TargetFeature("+avx2", cpu: "x86-64")]
  def self.xor!(input : Bytes, mask : UInt8) : Nil
    base = input.to_unsafe
    value = mask.to_u64
    n = input.size.to_i64
    stop = n & -32_i64
    i = 0_i64
    while i < stop
      asm("vmovq $1, %xmm1
           vpbroadcastb %xmm1, %ymm1
           vmovdqu ($0), %ymm0
           vpxor %ymm1, %ymm0, %ymm0
           vmovdqu %ymm0, ($0)"
              :: "r"(base + i), "r"(value)
              : "ymm0", "ymm1", "memory"
              : "volatile")
      i &+= WIDTH
    end
    if n &- i >= 16_i64
      asm("vmovq $1, %xmm1
           vpbroadcastb %xmm1, %xmm1
           vmovdqu ($0), %xmm0
           vpxor %xmm1, %xmm0, %xmm0
           vmovdqu %xmm0, ($0)"
              :: "r"(base + i), "r"(value)
              : "xmm0", "xmm1", "memory"
              : "volatile")
      i &+= 16_i64
    end
    remaining = (n &- i) & 15_i64
    while remaining > 0
      byte = base + i
      byte.value ^= mask
      i &+= 1_i64
      remaining &-= 1_i64
    end
    asm("vzeroupper" ::: "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15" : "volatile")
    SIMD::X86.finish_win64_avx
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
