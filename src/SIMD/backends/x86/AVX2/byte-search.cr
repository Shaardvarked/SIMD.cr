# AVX2 membership and comparison. Full blocks stay inside one asm loop, except in
# find_any_nibble_verified, which re-enters its asm after each candidate block the
# bitmap rejects; scalar tails are bounded and none of these operations writes the input.
module SIMD::X86::AVX2
  # :nodoc: `find_any2` for 32 to 64 bytes, returning from the caller, for the same reasons
  # and with the same limits as `return_position_to_64`.
  macro return_any2_position_to_64(input, first, second)
    %base = {{input}}.to_unsafe
    %last = %base + ({{input}}.size &- 32)
    %first = {{first}}.to_u64
    %second = {{second}}.to_u64
    %head = 0_u32
    %tail = 0_u32
    asm("vmovq $4, %xmm0
         vpbroadcastb %xmm0, %ymm0
         vmovq $5, %xmm1
         vpbroadcastb %xmm1, %ymm1
         vmovdqu ($2), %ymm2
         vmovdqu ($3), %ymm3
         vpcmpeqb %ymm0, %ymm2, %ymm4
         vpcmpeqb %ymm1, %ymm2, %ymm2
         vpcmpeqb %ymm0, %ymm3, %ymm5
         vpcmpeqb %ymm1, %ymm3, %ymm3
         vpor %ymm4, %ymm2, %ymm2
         vpor %ymm5, %ymm3, %ymm3
         vpmovmskb %ymm2, $0
         vpmovmskb %ymm3, $1
         vzeroupper"
            : "=&r"(%head), "=&r"(%tail)
            : "r"(%base), "r"(%last), "r"(%first), "r"(%second)
            : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory"
            : "volatile")
    SIMD::X86.finish_win64_avx
    return %head.trailing_zeros_count.to_i64! if %head != 0_u32
    return %tail.trailing_zeros_count.to_i64! &+ {{input}}.size &- 32 if %tail != 0_u32
    return -1_i64
  end

  # Returns the position of the first byte of `input`, which has at least 32, that matches, or -1. `setup` fills the
  # registers 1 to 7 from `values`, the operands from `$5` on. `classify` marks the matches in the register `@`: it turns
  # them into 0xff, or with `flags` into anything but 0, and all others into 0. It may use the registers 12 to 15.
  #
  # The steps are those of `byte_position_over_64`. The bytes left, or a whole input of up to 128, take one to four blocks.
  # The last ends at the input's end and may overlap others, so no byte is tested alone. From 512 bytes the first two blocks
  # are tested together before the loop. From 2,048 bytes the loop then starts at a 32-byte boundary in the input, where no
  # load crosses a cache line. From 1,024 bytes instead, inputs of 1 to 2 KiB took 6% longer on Zen 5 and up to 5% less on Intel.
  #
  # The padding before label 50 is never run. It puts the loop, 20 or 21 bytes on, at the start of a 64-byte line of code.
  # 32 bytes into a line `find_any2` and ranges took 14 to 17% longer on Zen 3.
  private macro return_first_match(input, setup, classify, values, flags = false)
    %base = {{input}}.to_unsafe
    %size = {{input}}.size.to_u64!
    %offset = 0_u64
    %bits = 0_u64
    %left = 0_u64
    {% for value, k in values %} %value{k} = {{value}}
    {% end %}
    {% c8, c9, c10, c11 = [8, 9, 10, 11].map { |r| classify.gsub(/@/, "%ymm#{r}") } %}
    {% test = flags ? "vptest %ymm12, %ymm12" : "vpmovmskb %ymm12, ${1:k}\ntestl ${1:k}, ${1:k}" %}
    {% mask = flags ? "vpcmpeqb %ymm7, @, @\nvpmovmskb @, ~\nnotl ~" : "vpmovmskb @, ~" %}
    {% start = env("START") || "P1"; exit = env("EXIT") || "c" %}
    {% first_two = mask.gsub(/@/, "%ymm8").gsub(/~/, "${1:k}") + "\n" + mask.gsub(/@/, "%ymm9").gsub(/~/, "${2:k}") + "\nshlq $$32, $2\norq $2, $1" %}
    asm("{{setup.id}}
         xorl ${0:k}, ${0:k}
         movq $4, $2
         cmpq $$128, $4
         ja 50f
       2:
         cmpq $$64, $2
         ja 4f
         cmpq $$32, $2
         jbe 31f
         vmovdqu ($3,$0), %ymm8
         vmovdqu -32($3,$4), %ymm11
         {{c8.id}}
         {{c11.id}}
         vpor %ymm11, %ymm8, %ymm12
         {{test.id}}
         jz 8f
         {{mask.gsub(/@/, "%ymm8").gsub(/~/, "${1:k}").id}}
         testl ${1:k}, ${1:k}
         jnz 9f
         jmp 69f
       31:
         vmovdqu -32($3,$4), %ymm11
         {{c11.id}}
       69:
         {{mask.gsub(/@/, "%ymm11").gsub(/~/, "${1:k}").id}}
         leaq -32($4), $0
         jmp 9f
       4:
         cmpq $$96, $2
         jbe 3f
         vmovdqu ($3,$0), %ymm8
         vmovdqu 32($3,$0), %ymm9
         vmovdqu 64($3,$0), %ymm10
         vmovdqu -32($3,$4), %ymm11
         {{c8.id}}
         {{c9.id}}
         {{c10.id}}
         {{c11.id}}
         vpor %ymm9, %ymm8, %ymm12
         vpor %ymm11, %ymm10, %ymm13
         vpor %ymm13, %ymm12, %ymm12
         {{test.id}}
         jz 8f
         {{first_two.id}}
         jnz 9f
         {{mask.gsub(/@/, "%ymm10").gsub(/~/, "${1:k}").id}}
         testl ${1:k}, ${1:k}
         jz 69b
         addq $$64, $0
         jmp 9f
       3:
         vmovdqu ($3,$0), %ymm8
         vmovdqu 32($3,$0), %ymm9
         vmovdqu -32($3,$4), %ymm11
         {{c8.id}}
         {{c9.id}}
         {{c11.id}}
         vpor %ymm9, %ymm8, %ymm12
         vpor %ymm11, %ymm12, %ymm12
         {{test.id}}
         jz 8f
         {{first_two.id}}
         jnz 9f
         jmp 69b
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
         vmovdqu ($0), %ymm8
         vmovdqu 32($0), %ymm9
         vmovdqu 64($0), %ymm10
         vmovdqu 96($0), %ymm11
         {{c8.id}}
         {{c9.id}}
         {{c10.id}}
         {{c11.id}}
         vpor %ymm9, %ymm8, %ymm12
         vpor %ymm11, %ymm10, %ymm13
         vpor %ymm13, %ymm12, %ymm12
         {{test.id}}
         jnz 7f
         subq $$-128, $0
         cmpq $2, $0
         jbe 1b
         subq $3, $0
         movq $4, $2
         subq $0, $2
         ja 2b
         jmp 8f
       51:
         {% if start.starts_with?("S") %}
           {% for _ in 0...start[1..1].to_i %}
             vmovdqu ($3,$0), %ymm8
             {{c8.id}}
             {{mask.gsub(/@/, "%ymm8").gsub(/~/, "${1:k}").id}}
             testl ${1:k}, ${1:k}
             jnz 9f
             addq $$32, $0
           {% end %}
         {% elsif start == "Q1" %}
           vmovdqu ($3), %ymm8
           vmovdqu 32($3), %ymm9
           vmovdqu 64($3), %ymm10
           vmovdqu 96($3), %ymm11
           {{c8.id}}
           {{c9.id}}
           {{c10.id}}
           {{c11.id}}
           vpor %ymm9, %ymm8, %ymm12
           vpor %ymm11, %ymm10, %ymm13
           vpor %ymm13, %ymm12, %ymm12
           addq $3, $0
           {{test.id}}
           jnz 7f
           movl $$128, ${0:k}
         {% else %}
           {% for _ in 0...(start == "B2" ? 2 : 1) %}
             vmovdqu ($3,$0), %ymm8
             vmovdqu 32($3,$0), %ymm9
             {{c8.id}}
             {{c9.id}}
             {{first_two.id}}
             jnz 9f
             addq $$64, $0
           {% end %}
         {% end %}
         cmpq $$2048, $4
         jb 5b
         leaq ($3,$0), $2
         andl $$31, ${2:k}
         subq $2, $0
         jmp 5b
       7:
         subq $3, $0
         {% if exit == "b" %}
         {{first_two.id}}
         jnz 9f
         {{mask.gsub(/@/, "%ymm10").gsub(/~/, "${1:k}").id}}
         {{mask.gsub(/@/, "%ymm11").gsub(/~/, "${2:k}").id}}
         shlq $$32, $2
         orq $2, $1
         addq $$64, $0
         {% else %}
         {{mask.gsub(/@/, "%ymm10").gsub(/~/, "${1:k}").id}}
         {{mask.gsub(/@/, "%ymm11").gsub(/~/, "${2:k}").id}}
         shlq $$32, $2
         orq $2, $1
         {{mask.gsub(/@/, "%ymm8").gsub(/~/, "${2:k}").id}}
         {{mask.gsub(/@/, "%ymm9").gsub(/~/, "%r11d").id}}
         shlq $$32, %r11
         orq %r11, $2
         leaq 64($0), %r11
         cmovnzq $2, $1
         cmovzq %r11, $0
         {% end %}
         jmp 9f
       8:
         xorl ${1:k}, ${1:k}
       9:
         vzeroupper"
            : "=&r"(%offset), "=&r"(%bits), "=&r"(%left)
            : "r"(%base), "r"(%size){% for value, k in values %}, "r"(%value{k}){% end %}
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "r11", "cc", "memory"
            : "volatile")
    SIMD::X86.finish_win64_avx
    return -1_i64 if LLVM.expect_i1(%bits == 0_u64, false)
    return (%offset &+ %bits.trailing_zeros_count).to_i64!
  end

  @[TargetFeature("+avx2")]
  def self.any2_position(input : Bytes, first : UInt8, second : UInt8) : Int64
    return SSE2.any2_position(input, first, second) if input.size < WIDTH

    return_first_match(input,
      "vmovq $5, %xmm1
         vpbroadcastb %xmm1, %ymm1
         vmovq $6, %xmm2
         vpbroadcastb %xmm2, %ymm2",
      "vpcmpeqb %ymm1, @, %ymm12
       vpcmpeqb %ymm2, @, @
       vpor %ymm12, @, @",
      [first.to_u64, second.to_u64])
  end

  def self.find_any2(input : Bytes, first : UInt8, second : UInt8) : Int32?
    SIMD.position_or_nil(any2_position(input, first, second))
  end

  def self.find_any3(input : Bytes, first : UInt8, second : UInt8, third : UInt8) : Int32?
    return SSE2.find_any3(input, first, second, third) if input.size < WIDTH
    SIMD.position_or_nil(any3_position(input, first, second, third))
  end

  # :nodoc: The input must have at least 32 bytes.
  @[TargetFeature("+avx2")]
  def self.any3_position(input : Bytes, first : UInt8, second : UInt8, third : UInt8) : Int64
    return_first_match(input,
      "vmovq $5, %xmm1
         vpbroadcastb %xmm1, %ymm1
         vmovq $6, %xmm2
         vpbroadcastb %xmm2, %ymm2
         vmovq $7, %xmm3
         vpbroadcastb %xmm3, %ymm3",
      "vpcmpeqb %ymm1, @, %ymm12
       vpcmpeqb %ymm2, @, %ymm13
       vpor %ymm13, %ymm12, %ymm12
       vpcmpeqb %ymm3, @, @
       vpor %ymm12, @, @",
      [first.to_u64, second.to_u64, third.to_u64])
  end

  def self.find_any4(input : Bytes, n0 : UInt8, n1 : UInt8, n2 : UInt8, n3 : UInt8) : Int32?
    return SSE2.find_any4(input, n0, n1, n2, n3) if input.size < WIDTH
    SIMD.position_or_nil(any4_position(input, n0, n1, n2, n3))
  end

  @[TargetFeature("+avx2")]
  private def self.any4_position(input : Bytes, n0 : UInt8, n1 : UInt8, n2 : UInt8, n3 : UInt8) : Int64
    return_first_match(input,
      "vmovq $5, %xmm1
         vpbroadcastb %xmm1, %ymm1
         vmovq $6, %xmm2
         vpbroadcastb %xmm2, %ymm2
         vmovq $7, %xmm3
         vpbroadcastb %xmm3, %ymm3
         vmovq $8, %xmm4
         vpbroadcastb %xmm4, %ymm4",
      "vpcmpeqb %ymm1, @, %ymm12
       vpcmpeqb %ymm2, @, %ymm13
       vpor %ymm13, %ymm12, %ymm12
       vpcmpeqb %ymm3, @, %ymm13
       vpcmpeqb %ymm4, @, @
       vpor %ymm13, @, @
       vpor %ymm12, @, @",
      [n0.to_u64, n1.to_u64, n2.to_u64, n3.to_u64])
  end

  # :nodoc: Searches 16 to 32 bytes for a member of a set with exact tables, the one for
  # the high four bits 16 bytes after the other, and returns from the caller. The 16
  # bytes at each end share one vector. Where they overlap, the lower match comes
  # first. The `xmm` clobbers are for callers built without AVX, and Windows needs a
  # caller built with it, as for `return_position_to_64`.
  macro return_member_position_to_32(haystack, tables)
    %base = {{haystack}}.to_unsafe
    %last = %base + ({{haystack}}.size &- 16)
    %tables = {{tables}}
    %nibble = 0x0f_u64
    %bits = 0_u32
    asm("vmovdqu ($1), %xmm0
         vinserti128 $$1, ($2), %ymm0, %ymm0
         vmovq $4, %xmm3
         vpbroadcastb %xmm3, %ymm3
         vbroadcasti128 ($3), %ymm1
         vbroadcasti128 16($3), %ymm2
         vpand %ymm3, %ymm0, %ymm4
         vpsrlw $$4, %ymm0, %ymm0
         vpand %ymm3, %ymm0, %ymm0
         vpshufb %ymm4, %ymm1, %ymm1
         vpshufb %ymm0, %ymm2, %ymm2
         vpxor %xmm3, %xmm3, %xmm3
         vpand %ymm2, %ymm1, %ymm1
         vpcmpeqb %ymm3, %ymm1, %ymm1
         vpmovmskb %ymm1, $0
         notl $0
         vzeroupper"
            : "=&r"(%bits)
            : "r"(%base), "r"(%last), "r"(%tables), "r"(%nibble)
            : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory"
            : "volatile")
    SIMD::X86.finish_win64_avx
    return -1_i64 if %bits == 0_u32
    %lane = %bits.trailing_zeros_count.to_i64!
    return %lane < 16 ? %lane : %lane &+ {{haystack}}.size &- 32
  end

  # :nodoc: `SIMD.find_any_of` holds this search itself, except on Windows and while tracing.
  @[TargetFeature("+avx2")]
  def self.exact_tables_position_to_32(haystack : Bytes, tables : Pointer(UInt8)) : Int64
    return_member_position_to_32(haystack, tables)
  end

  @[TargetFeature("+avx2")]
  def self.nibble_exact_position(haystack : Bytes, lo_lut : Pointer(UInt8), hi_lut : Pointer(UInt8), bitmap : Pointer(UInt64)) : Int64
    if haystack.size < WIDTH
      return SSE2.nibble_exact_position_ssse3(haystack, lo_lut, hi_lut, bitmap) if CPU.ssse3?
      return SIMD.position_or_minus(Scalar.find_any_of_bitmap(haystack, bitmap))
    end

    return_first_match(haystack,
      "vbroadcasti128 ($5), %ymm1
       vbroadcasti128 ($6), %ymm2
       vmovq $7, %xmm3
       vpbroadcastb %xmm3, %ymm3
       vpxor %xmm7, %xmm7, %xmm7",
      "vpand %ymm3, @, %ymm12
       vpsrlw $$4, @, @
       vpand %ymm3, @, @
       vpshufb %ymm12, %ymm1, %ymm12
       vpshufb @, %ymm2, @
       vpand %ymm12, @, @",
      [lo_lut, hi_lut, 0x0f_u64], flags: true)
  end

  @[TargetFeature("+avx2")]
  def self.find_any_nibble_verified(haystack : Bytes, lo_lut : Pointer(UInt8), hi_lut : Pointer(UInt8), bitmap : Pointer(UInt64)) : Int32?
    if haystack.size < WIDTH
      return SSE2.find_any_nibble_verified_ssse3(haystack, lo_lut, hi_lut, bitmap) if CPU.ssse3?
      return Scalar.find_any_of_bitmap(haystack, bitmap)
    end

    # One 32-byte block per step (label 1), the block ending at the input's end
    # taken last, as in SSE2.find_any_nibble_verified_ssse3: a candidate byte is
    # checked against the bitmap and the scan resumes after its block when none
    # passes, so there is no scalar tail.
    base = haystack.to_unsafe
    last = (haystack.size - WIDTH).to_u64
    mask_0f = 0x0f_u64
    start = 0_u64
    loop do
      offset = 0_u64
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
           jbe 1b
           subq $$32, $0
           cmpq $3, $0
           je 2f
           movq $3, $0
           jmp 1b
         2:
           vzeroupper"
              : "=&r"(offset), "=&r"(bits)
              : "r"(base), "r"(last), "r"(lo_lut), "r"(hi_lut), "r"(mask_0f), "r"(start)
              : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory"
              : "volatile")
      SIMD::X86.finish_win64_avx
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

  # 32 to 64 bytes as two vectors that can overlap. This and the next are macros because
  # Crystal does not always inline a method with a `TargetFeature`, and without one LLVM
  # cannot compile `finish_win64_avx`.
  private macro two_vector_first_mismatch(left, right)
    %a, %b, %step = {{left}}.to_unsafe, {{right}}.to_unsafe, {{left}}.size.to_i64 &- WIDTH
    %at = -1_i64
    %bits = 0_u64
    %tmp = 0_u64
    asm("vmovdqu ($3), %ymm0
         vmovdqu ($3,%rcx), %ymm1
         vpcmpeqb ($4), %ymm0, %ymm0
         vpcmpeqb ($4,%rcx), %ymm1, %ymm1
         vpand %ymm1, %ymm0, %ymm2
         vpmovmskb %ymm2, ${1:k}
         movq $$-1, $0
         incl ${1:k}
         jz 1f
         vpmovmskb %ymm0, ${1:k}
         vpmovmskb %ymm1, ${2:k}
         notl ${1:k}
         notl ${2:k}
         shlq %cl, $2
         orq $2, $1
         bsfq $1, $0
       1:
         vzeroupper"
            : "=&r"(%at), "=&r"(%bits), "=&r"(%tmp)
            : "r"(%a), "r"(%b), "{rcx}"(%step)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
    %at < 0 ? nil : %at.to_i32!
  end

  # 64 to 128 bytes as two vectors from the start and two up to the end, which can overlap.
  # No branch depends on the vector with the difference.
  private macro four_vector_first_mismatch(left, right)
    %a, %b, %n = {{left}}.to_unsafe, {{right}}.to_unsafe, {{left}}.size.to_i64
    %at = -1_i64
    %bits = 0_u64
    %tmp = 0_u64
    asm("vmovdqu ($3), %ymm0
         vmovdqu 32($3), %ymm1
         vmovdqu -64($3,$5), %ymm2
         vmovdqu -32($3,$5), %ymm3
         vpcmpeqb ($4), %ymm0, %ymm0
         vpcmpeqb 32($4), %ymm1, %ymm1
         vpcmpeqb -64($4,$5), %ymm2, %ymm2
         vpcmpeqb -32($4,$5), %ymm3, %ymm3
         vpand %ymm1, %ymm0, %ymm4
         vpand %ymm3, %ymm2, %ymm5
         vpand %ymm5, %ymm4, %ymm4
         vpmovmskb %ymm4, ${1:k}
         movq $$-1, $0
         incl ${1:k}
         jz 1f
         vpmovmskb %ymm2, ${0:k}
         vpmovmskb %ymm3, ${2:k}
         notl ${0:k}
         notl ${2:k}
         shlq $$32, $2
         orq $2, $0
         bsfq $0, $0
         leaq -64($0,$5), $0
         vpmovmskb %ymm0, ${1:k}
         vpmovmskb %ymm1, ${2:k}
         notl ${1:k}
         notl ${2:k}
         shlq $$32, $2
         orq $2, $1
         bsfq $1, $1
         cmovnzq $1, $0
       1:
         vzeroupper"
            : "=&r"(%at), "=&r"(%bits), "=&r"(%tmp)
            : "r"(%a), "r"(%b), "r"(%n)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
    SIMD::X86.finish_win64_avx
    %at < 0 ? nil : %at.to_i32!
  end

  @[TargetFeature("+avx2")]
  def self.first_mismatch(left : Bytes, right : Bytes) : Int32?
    return SSE2.first_mismatch(left, right) if left.size < WIDTH
    return medium_first_mismatch(left, right) if left.size <= 4 * WIDTH
    long_first_mismatch(left, right)
  end

  # :nodoc: 32 to 128 bytes. `Auto` calls this and `long_first_mismatch` itself. As one function
  # it took Zen 3 20% longer either at 48 and 64 bytes or at 160.
  @[TargetFeature("+avx2")]
  def self.medium_first_mismatch(left : Bytes, right : Bytes) : Int32?
    return two_vector_first_mismatch(left, right) if left.size <= 2 * WIDTH
    four_vector_first_mismatch(left, right)
  end

  # :nodoc: More than 128 bytes.
  @[TargetFeature("+avx2")]
  def self.long_first_mismatch(left : Bytes, right : Bytes) : Int32?
    base = left.to_unsafe
    n = left.size.to_u64
    other = right.to_unsafe
    offset = 0_u64
    bits = 0_u64
    tmp = 0_u64
    # The loop is 103 bytes, so from the start of a cache line it fills two and from
    # the middle of one it reaches a third. Zen 3 took 34 ns and 41 ns for 3,200 bytes.
    asm("vpxor %ymm7, %ymm7, %ymm7
         xorq $0, $0
         cmpq $$128, $4
         jb 2f
         leaq -128($4), $2
         .p2align 6
       1:
         vmovdqu ($3,$0), %ymm8
         vmovdqu ($5,$0), %ymm12
         vmovdqu 32($3,$0), %ymm9
         vmovdqu 32($5,$0), %ymm13
         vmovdqu 64($3,$0), %ymm10
         vmovdqu 64($5,$0), %ymm14
         vmovdqu 96($3,$0), %ymm11
         vmovdqu 96($5,$0), %ymm15
         vpxor %ymm12, %ymm8, %ymm8
         vpxor %ymm13, %ymm9, %ymm9
         vpxor %ymm14, %ymm10, %ymm10
         vpxor %ymm15, %ymm11, %ymm11
         vpor %ymm9, %ymm8, %ymm12
         vpor %ymm11, %ymm10, %ymm13
         vpor %ymm13, %ymm12, %ymm12
         vptest %ymm12, %ymm12
         jnz 7f
         addq $$128, $0
         cmpq $2, $0
         jbe 1b
         cmpq $4, $0
         jb 2f
         jmp 8f
       7:
         vpcmpeqb %ymm7, %ymm8, %ymm8
         vpmovmskb %ymm8, ${1:k}
         notl ${1:k}
         vpcmpeqb %ymm7, %ymm9, %ymm9
         vpmovmskb %ymm9, ${2:k}
         notl ${2:k}
         shlq $$32, $2
         orq $2, $1
         jnz 9f
         vpcmpeqb %ymm7, %ymm10, %ymm10
         vpmovmskb %ymm10, ${1:k}
         notl ${1:k}
         vpcmpeqb %ymm7, %ymm11, %ymm11
         vpmovmskb %ymm11, ${2:k}
         notl ${2:k}
         shlq $$32, $2
         orq $2, $1
         addq $$64, $0
         jmp 9f
       4:
         cmpq $$96, $2
         jbe 3f
         vmovdqu ($3,$0), %ymm8
         vmovdqu ($5,$0), %ymm12
         vmovdqu 32($3,$0), %ymm9
         vmovdqu 32($5,$0), %ymm13
         vmovdqu 64($3,$0), %ymm10
         vmovdqu 64($5,$0), %ymm14
         vmovdqu -32($3,$4), %ymm11
         vmovdqu -32($5,$4), %ymm15
         vpxor %ymm12, %ymm8, %ymm8
         vpxor %ymm13, %ymm9, %ymm9
         vpxor %ymm14, %ymm10, %ymm10
         vpxor %ymm15, %ymm11, %ymm11
         vpor %ymm9, %ymm8, %ymm12
         vpor %ymm11, %ymm10, %ymm13
         vpor %ymm13, %ymm12, %ymm12
         vptest %ymm12, %ymm12
         jz 8f
         vpcmpeqb %ymm7, %ymm8, %ymm8
         vpmovmskb %ymm8, ${1:k}
         notl ${1:k}
         vpcmpeqb %ymm7, %ymm9, %ymm9
         vpmovmskb %ymm9, ${2:k}
         notl ${2:k}
         shlq $$32, $2
         orq $2, $1
         jnz 9f
         vpcmpeqb %ymm7, %ymm10, %ymm10
         vpmovmskb %ymm10, ${1:k}
         notl ${1:k}
         testl ${1:k}, ${1:k}
         jz 69f
         addq $$64, $0
         jmp 9f
       3:
         vmovdqu ($3,$0), %ymm8
         vmovdqu ($5,$0), %ymm12
         vmovdqu 32($3,$0), %ymm9
         vmovdqu 32($5,$0), %ymm13
         vmovdqu -32($3,$4), %ymm11
         vmovdqu -32($5,$4), %ymm15
         vpxor %ymm12, %ymm8, %ymm8
         vpxor %ymm13, %ymm9, %ymm9
         vpxor %ymm15, %ymm11, %ymm11
         vpor %ymm9, %ymm8, %ymm12
         vpor %ymm11, %ymm12, %ymm12
         vptest %ymm12, %ymm12
         jz 8f
         vpcmpeqb %ymm7, %ymm8, %ymm8
         vpmovmskb %ymm8, ${1:k}
         notl ${1:k}
         vpcmpeqb %ymm7, %ymm9, %ymm9
         vpmovmskb %ymm9, ${2:k}
         notl ${2:k}
         shlq $$32, $2
         orq $2, $1
         jnz 9f
         jmp 69f
       62:
         vpcmpeqb %ymm7, %ymm8, %ymm8
         vpmovmskb %ymm8, ${1:k}
         notl ${1:k}
         testl ${1:k}, ${1:k}
         jnz 9f
         jmp 69f
       31:
         vmovdqu -32($3,$4), %ymm11
         vmovdqu -32($5,$4), %ymm15
         vpxor %ymm15, %ymm11, %ymm11
       69:
         vpcmpeqb %ymm7, %ymm11, %ymm11
         vpmovmskb %ymm11, ${1:k}
         notl ${1:k}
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
         vmovdqu ($5,$0), %ymm12
         vmovdqu -32($3,$4), %ymm11
         vmovdqu -32($5,$4), %ymm15
         vpxor %ymm12, %ymm8, %ymm8
         vpxor %ymm15, %ymm11, %ymm11
         vpor %ymm11, %ymm8, %ymm12
         vptest %ymm12, %ymm12
         jnz 62b
       8:
         xorl ${1:k}, ${1:k}
       9:
         vzeroupper"
            : "=&r"(offset), "=&r"(bits), "=&r"(tmp)
            : "r"(base), "r"(n), "r"(other)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory"
            : "volatile")
    SIMD::X86.finish_win64_avx
    bits != 0_u64 ? offset.to_i + bits.trailing_zeros_count : nil
  end

  # Compare complete blocks in descending order. A short prefix overlaps
  # the equal block to its right, so the same comparison handles it.
  @[TargetFeature("+avx2", cpu: "x86-64")]
  def self.last_mismatch(left : Bytes, right : Bytes) : Int32?
    return SSE2.last_mismatch(left, right) if left.size < WIDTH
    base = left.to_unsafe
    other = right.to_unsafe
    offset = (left.size - WIDTH).to_u64
    bits = 0_u32
    asm("1:
         vmovdqu ($2,$0), %ymm0
         vpcmpeqb ($3,$0), %ymm0, %ymm0
         vpmovmskb %ymm0, $1
         xorl $$-1, $1
         jnz 2f
         testq $0, $0
         jz 2f
         subq $$32, $0
         jae 1b
         xorq $0, $0
         jmp 1b
       2:
         vzeroupper"
            : "=&r"(offset), "=&r"(bits)
            : "r"(base), "r"(other), "0"(offset)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory"
            : "volatile")
    SIMD::X86.finish_win64_avx
    bits.zero? ? nil : offset.to_i + (31 - bits.leading_zeros_count)
  end

  def self.find_byte_range(input : Bytes, low : UInt8, high : UInt8) : Int32?
    return SSE2.find_byte_range(input, low, high) if input.size < WIDTH
    SIMD.position_or_nil(range_position(input, low, high))
  end

  @[TargetFeature("+avx2")]
  private def self.range_position(input : Bytes, low : UInt8, high : UInt8) : Int64
    return_first_match(input,
      "vmovq $5, %xmm1
         vpbroadcastb %xmm1, %ymm1
         vmovq $6, %xmm2
         vpbroadcastb %xmm2, %ymm2",
      "vpsubb %ymm1, @, @
       vpminub %ymm2, @, %ymm12
       vpcmpeqb %ymm12, @, @",
      [low.to_u64, (high &- low).to_u64])
  end

  @[TargetFeature("+avx2")]
  def self.count_byte_range(input : Bytes, low : UInt8, high : UInt8) : Int32
    return SSE2.count_byte_range(input, low, high) if input.size < WIDTH

    base = input.to_unsafe
    n = input.size.to_u64
    total = 0_u64
    offset = 0_u64
    steps = 0_u64
    last = 0_u64
    asm("vmovq $7, %xmm1
         vpbroadcastb %xmm1, %ymm1
         vmovq $8, %xmm2
         vpbroadcastb %xmm2, %ymm2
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
         vpsubb %ymm1, %ymm8, %ymm8
         vpminub %ymm2, %ymm8, %ymm12
         vpcmpeqb %ymm12, %ymm8, %ymm8
         vpsubb %ymm1, %ymm9, %ymm9
         vpminub %ymm2, %ymm9, %ymm12
         vpcmpeqb %ymm12, %ymm9, %ymm9
         vpsubb %ymm1, %ymm10, %ymm10
         vpminub %ymm2, %ymm10, %ymm12
         vpcmpeqb %ymm12, %ymm10, %ymm10
         vpsubb %ymm1, %ymm11, %ymm11
         vpminub %ymm2, %ymm11, %ymm12
         vpcmpeqb %ymm12, %ymm11, %ymm11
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
         vpsubb %ymm1, %ymm8, %ymm8
         vpminub %ymm2, %ymm8, %ymm12
         vpcmpeqb %ymm12, %ymm8, %ymm8
         vpsubb %ymm8, %ymm15, %ymm15
         cmpq $$64, $2
         jb 4f
         vmovdqu 32($4,$1), %ymm8
         vpsubb %ymm1, %ymm8, %ymm8
         vpminub %ymm2, %ymm8, %ymm12
         vpcmpeqb %ymm12, %ymm8, %ymm8
         vpsubb %ymm8, %ymm15, %ymm15
         cmpq $$96, $2
         jb 4f
         vmovdqu 64($4,$1), %ymm8
         vpsubb %ymm1, %ymm8, %ymm8
         vpminub %ymm2, %ymm8, %ymm12
         vpcmpeqb %ymm12, %ymm8, %ymm8
         vpsubb %ymm8, %ymm15, %ymm15
       4:
         andl $$31, ${2:k}
         jz 6f
         vmovdqu -32($4,$5), %ymm8
         vpsubb %ymm1, %ymm8, %ymm8
         vpminub %ymm2, %ymm8, %ymm12
         vpcmpeqb %ymm12, %ymm8, %ymm8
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
            : "r"(base), "r"(n), "r"(COUNT_TAIL_MASK.to_unsafe), "r"(low.to_u64), "r"((high &- low).to_u64)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory"
            : "volatile")
    SIMD::X86.finish_win64_avx
    total.to_i
  end
end

module SIMD::X86::AVX2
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

  def self.find_byte_class(input : Bytes, byte_class : SIMD::Byte::Class) : Int32?
    return SSE2.find_byte_class(input, byte_class) if input.size < WIDTH
    return find_byte_range(input, 0x30_u8, 0x39_u8) if byte_class.ascii_digit?
    SIMD.position_or_nil(class_position(input, byte_class))
  end

  @[TargetFeature("+avx2")]
  private def self.class_position(input : Bytes, byte_class : SIMD::Byte::Class) : Int64
    fold, r1_low_minus, r1_high_plus, r2_low_minus, r2_high_plus, equal = byte_class_plan(byte_class)
    return_first_match(input,
      "vmovq $5, %xmm1
         vpbroadcastb %xmm1, %ymm1
         vmovq $6, %xmm2
         vpbroadcastb %xmm2, %ymm2
         vmovq $7, %xmm3
         vpbroadcastb %xmm3, %ymm3
         vmovq $8, %xmm4
         vpbroadcastb %xmm4, %ymm4
         vmovq $9, %xmm5
         vpbroadcastb %xmm5, %ymm5
         vmovq $10, %xmm6
         vpbroadcastb %xmm6, %ymm6",
      "vpor %ymm1, @, %ymm12
       vpcmpgtb %ymm2, @, %ymm13
       vpcmpgtb @, %ymm3, %ymm14
       vpand %ymm14, %ymm13, %ymm13
       vpcmpgtb %ymm4, %ymm12, %ymm14
       vpcmpgtb %ymm12, %ymm5, %ymm15
       vpand %ymm15, %ymm14, %ymm14
       vpor %ymm14, %ymm13, %ymm13
       vpcmpeqb %ymm6, @, @
       vpor %ymm13, @, @",
      [fold.to_u64, r1_low_minus.to_u64, r1_high_plus.to_u64, r2_low_minus.to_u64, r2_high_plus.to_u64, equal.to_u64])
  end

  @[TargetFeature("+avx2")]
  def self.count_byte_class(input : Bytes, byte_class : SIMD::Byte::Class) : Int32
    return SSE2.count_byte_class(input, byte_class) if input.size < WIDTH
    return count_byte_range(input, 0x30_u8, 0x39_u8) if byte_class.ascii_digit?

    fold, r1_low_minus, r1_high_plus, r2_low_minus, r2_high_plus, equal = byte_class_plan(byte_class)
    base = input.to_unsafe
    n = input.size.to_u64
    total = 0_u64
    offset = 0_u64
    steps = 0_u64
    last = 0_u64
    asm("vmovq $7, %xmm1
         vpbroadcastb %xmm1, %ymm1
         vmovq $8, %xmm2
         vpbroadcastb %xmm2, %ymm2
         vmovq $9, %xmm3
         vpbroadcastb %xmm3, %ymm3
         vmovq $10, %xmm4
         vpbroadcastb %xmm4, %ymm4
         vmovq $11, %xmm5
         vpbroadcastb %xmm5, %ymm5
         vmovq $12, %xmm6
         vpbroadcastb %xmm6, %ymm6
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
         vpor %ymm1, %ymm8, %ymm12
         vpcmpgtb %ymm2, %ymm8, %ymm13
         vpcmpgtb %ymm8, %ymm3, %ymm14
         vpand %ymm14, %ymm13, %ymm13
         vpcmpgtb %ymm4, %ymm12, %ymm14
         vpcmpgtb %ymm12, %ymm5, %ymm12
         vpand %ymm12, %ymm14, %ymm14
         vpor %ymm14, %ymm13, %ymm13
         vpcmpeqb %ymm6, %ymm8, %ymm8
         vpor %ymm13, %ymm8, %ymm8
         vpor %ymm1, %ymm9, %ymm12
         vpcmpgtb %ymm2, %ymm9, %ymm13
         vpcmpgtb %ymm9, %ymm3, %ymm14
         vpand %ymm14, %ymm13, %ymm13
         vpcmpgtb %ymm4, %ymm12, %ymm14
         vpcmpgtb %ymm12, %ymm5, %ymm12
         vpand %ymm12, %ymm14, %ymm14
         vpor %ymm14, %ymm13, %ymm13
         vpcmpeqb %ymm6, %ymm9, %ymm9
         vpor %ymm13, %ymm9, %ymm9
         vpor %ymm1, %ymm10, %ymm12
         vpcmpgtb %ymm2, %ymm10, %ymm13
         vpcmpgtb %ymm10, %ymm3, %ymm14
         vpand %ymm14, %ymm13, %ymm13
         vpcmpgtb %ymm4, %ymm12, %ymm14
         vpcmpgtb %ymm12, %ymm5, %ymm12
         vpand %ymm12, %ymm14, %ymm14
         vpor %ymm14, %ymm13, %ymm13
         vpcmpeqb %ymm6, %ymm10, %ymm10
         vpor %ymm13, %ymm10, %ymm10
         vpor %ymm1, %ymm11, %ymm12
         vpcmpgtb %ymm2, %ymm11, %ymm13
         vpcmpgtb %ymm11, %ymm3, %ymm14
         vpand %ymm14, %ymm13, %ymm13
         vpcmpgtb %ymm4, %ymm12, %ymm14
         vpcmpgtb %ymm12, %ymm5, %ymm12
         vpand %ymm12, %ymm14, %ymm14
         vpor %ymm14, %ymm13, %ymm13
         vpcmpeqb %ymm6, %ymm11, %ymm11
         vpor %ymm13, %ymm11, %ymm11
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
         vpor %ymm1, %ymm8, %ymm12
         vpcmpgtb %ymm2, %ymm8, %ymm13
         vpcmpgtb %ymm8, %ymm3, %ymm14
         vpand %ymm14, %ymm13, %ymm13
         vpcmpgtb %ymm4, %ymm12, %ymm14
         vpcmpgtb %ymm12, %ymm5, %ymm12
         vpand %ymm12, %ymm14, %ymm14
         vpor %ymm14, %ymm13, %ymm13
         vpcmpeqb %ymm6, %ymm8, %ymm8
         vpor %ymm13, %ymm8, %ymm8
         vpsubb %ymm8, %ymm15, %ymm15
         cmpq $$64, $2
         jb 4f
         vmovdqu 32($4,$1), %ymm8
         vpor %ymm1, %ymm8, %ymm12
         vpcmpgtb %ymm2, %ymm8, %ymm13
         vpcmpgtb %ymm8, %ymm3, %ymm14
         vpand %ymm14, %ymm13, %ymm13
         vpcmpgtb %ymm4, %ymm12, %ymm14
         vpcmpgtb %ymm12, %ymm5, %ymm12
         vpand %ymm12, %ymm14, %ymm14
         vpor %ymm14, %ymm13, %ymm13
         vpcmpeqb %ymm6, %ymm8, %ymm8
         vpor %ymm13, %ymm8, %ymm8
         vpsubb %ymm8, %ymm15, %ymm15
         cmpq $$96, $2
         jb 4f
         vmovdqu 64($4,$1), %ymm8
         vpor %ymm1, %ymm8, %ymm12
         vpcmpgtb %ymm2, %ymm8, %ymm13
         vpcmpgtb %ymm8, %ymm3, %ymm14
         vpand %ymm14, %ymm13, %ymm13
         vpcmpgtb %ymm4, %ymm12, %ymm14
         vpcmpgtb %ymm12, %ymm5, %ymm12
         vpand %ymm12, %ymm14, %ymm14
         vpor %ymm14, %ymm13, %ymm13
         vpcmpeqb %ymm6, %ymm8, %ymm8
         vpor %ymm13, %ymm8, %ymm8
         vpsubb %ymm8, %ymm15, %ymm15
       4:
         andl $$31, ${2:k}
         jz 6f
         vmovdqu -32($4,$5), %ymm8
         vpor %ymm1, %ymm8, %ymm12
         vpcmpgtb %ymm2, %ymm8, %ymm13
         vpcmpgtb %ymm8, %ymm3, %ymm14
         vpand %ymm14, %ymm13, %ymm13
         vpcmpgtb %ymm4, %ymm12, %ymm14
         vpcmpgtb %ymm12, %ymm5, %ymm12
         vpand %ymm12, %ymm14, %ymm14
         vpor %ymm14, %ymm13, %ymm13
         vpcmpeqb %ymm6, %ymm8, %ymm8
         vpor %ymm13, %ymm8, %ymm8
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
            : "r"(base), "r"(n), "r"(COUNT_TAIL_MASK.to_unsafe), "r"(fold.to_u64), "r"(r1_low_minus.to_u64), "r"(r1_high_plus.to_u64), "r"(r2_low_minus.to_u64), "r"(r2_high_plus.to_u64), "r"(equal.to_u64)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory"
            : "volatile")
    SIMD::X86.finish_win64_avx
    total.to_i
  end

  # POPCNT is not implied by AVX2. All callers must check CPU.popcnt?.
  # Kept separate from +avx2 functions so the compiler cannot accidentally
  # select this instruction under a baseline x86-64 target.
  @[TargetFeature("+avx2,+popcnt")]
  def self.count_byte_class_popcnt(input : Bytes, byte_class : SIMD::Byte::Class) : Int32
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
    SIMD::X86.finish_win64_avx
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
