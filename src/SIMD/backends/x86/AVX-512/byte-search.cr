# x86-64 byte-scan kernels for the AVX-512 tier: AVX-512 F, BW, DQ and VL,
# which `SIMD::CPU.avx512?` requires, plus BMI2 (`bzhi`, `shrx`) and POPCNT,
# which `CPU.resolve_wide` also checks. Explicit `AVX512` runs them at every
# length and `Auto` from `SIMD::AVX512_SCAN_MIN` bytes (`find_byte` from
# `SIMD::CPU::AVX512_SEARCH_MIN`, and `first_mismatch` below 16 bytes and from
# `SIMD::CPU::AVX512_COMPARE_MIN`); below that, and on a
# CPU without those features, `Auto` follows `CPU.resolve`'s policy: AVX2 from
# 32 bytes, SSE2 from 16, scalar below (src/SIMD/runtime/CPU.cr).
#
# `first_mismatch` has its own steps, described there. The other forward searches
# take 256 bytes per step (label 1) using four 64-byte blocks combined in vector
# registers and tested as one mask. The 0 to 255 bytes left, or a whole input from
# 64 to 255 bytes, run with no loop (label 2): two blocks if 128 or more are
# left, then one if 64 or more, then, for the last 1 to 63, the block ending
# at the input's end, overlapping bytes already searched. An input below 64
# bytes is one block loaded under a mask of its length (label 4), whose
# masked-off bytes are neither read nor faulted on. `bits` is 0 when nothing
# matched. `find_byte` and `bitmap_position` start the loop at a 64-byte boundary
# from 512 bytes, as elsewhere every load would cross a cache line.
#
# `find_byte` and `bitmap_position` search a whole input of 128 to 256 bytes as its first two
# blocks and its last two, which overlap, so that no branch depends on the length (label 10).
# `Auto` holds the search of 65 to 128 bytes itself (`two_block_byte_position` and
# `two_block_bitmap_position`).
# `find_byte` also tests its first eight blocks one by one from 512 bytes. Past them it takes
# 128 bytes per step, compared straight into two masks (label 1), as a match in a step of
# 256 took up to 9 ns longer. Inputs of 8 KiB and more go on with 256 bytes per step after
# 4 KiB (label 14), as AMD's CPUs find nothing up to 1.75 times as fast that way. Sets and
# `find_any2` keep to 256 bytes per step, which cost them more on AMD's CPUs to change.
#
# All of them find the position in a step without branches (labels 7 and 15): `tzcnt` sets the
# carry flag for a block without a match, and `cmovc` then takes the position from the blocks
# after it. In text that is new to the CPU a match costs one wrongly guessed branch that way,
# not two. `tzcnt` is part of BMI1, which the AVX-512 tier needs.
module SIMD::X86::AVX512
  # :nodoc: The comparisons of under 16 bytes, for a caller built without AVX-512. A masked
  # load reads the bytes of the slice only, so one sequence does every length. Registers
  # from 16 on need no `vzeroupper`. A caller built with AVX-512 may keep values in them.
  @[AlwaysInline]
  def self.short_first_mismatch(left : Bytes, right : Bytes) : Int32?
    a, b, n = left.to_unsafe, right.to_unsafe, left.size
    bits = 0_u32
    asm("movl $$-1, $0
         bzhil $3, $0, $0
         kmovd $0, %k1
         vmovdqu8 ($1), %xmm16 {%k1} {z}
         vpcmpneqb ($2), %xmm16, %k1 {%k1}
         kmovd %k1, $0"
            : "=&r"(bits) : "r"(a), "r"(b), "r"(n)
            : "xmm16", "k1", "cc", "memory" : "volatile")
    return nil if LLVM.expect_i1(bits == 0, true)
    bits.trailing_zeros_count.to_i32!
  end

  # :nodoc: Up to 128 bytes, for a caller built without AVX-512. One mask serves two loads,
  # at the start and up to the end, which are the same load up to 64 bytes. No branch depends
  # on the length. The later block's position is worked out first, and `tzcnt` sets the carry
  # flag for a block without a difference, so that `cmovnc` prefers the earlier one.
  @[AlwaysInline]
  def self.two_block_first_mismatch(left : Bytes, right : Bytes) : Int32?
    a, b, n = left.to_unsafe, right.to_unsafe, left.size.to_i64
    second = ::Math.max(n &- 64, 0_i64)
    at = -1_i64
    bits = 0_u64
    asm("movq $$-1, $0
         bzhiq $4, $0, $1
         kmovq $1, %k1
         vmovdqu8 ($2), %zmm16 {%k1} {z}
         vmovdqu8 ($2,$5), %zmm17 {%k1} {z}
         vpcmpneqb ($3), %zmm16, %k2 {%k1}
         vpcmpneqb ($3,$5), %zmm17, %k3 {%k1}
         kortestq %k3, %k2
         jz 1f
         kmovq %k3, $0
         tzcntq $0, $0
         addq $5, $0
         kmovq %k2, $1
         tzcntq $1, $1
         cmovncq $1, $0
       1:"
            : "=&r"(at), "=&r"(bits) : "r"(a), "r"(b), "r"(n), "r"(second)
            : "xmm16", "xmm17", "ymm16", "ymm17", "zmm16", "zmm17", "k1", "k2", "k3", "cc", "memory" : "volatile")
    # With the hint LLVM keeps a branch here. It would select each half of the result.
    return nil if LLVM.expect_i1(at < 0, true)
    at.to_i32!
  end

  # :nodoc: 33 to 128 bytes, for a caller built without AVX-512: two blocks of 32 from the
  # start and two up to the end, which are the same two up to 64 bytes. No branch depends on
  # the length or the content. The blocks are combined as in `four_block_first_mismatch`.
  # 32-byte loads do not wait for the 512-bit units, which cost Emerald Rapids up to 0.9 ns
  # when the inputs are new. `first_mismatch` keeps its two loads of 64 but on Zen 5, as finding
  # the position in four blocks took longer than this saves on the other CPUs.
  @[AlwaysInline]
  def self.half_block_equal_bytes?(left : Bytes, right : Bytes) : Bool
    a, b, n = left.to_unsafe, right.to_unsafe, left.size.to_i64
    third = ::Math.max(n &- 64, 0_i64)
    second = n &- 32 &- third
    equal = 0_u32
    asm("vmovdqu64 ($1), %ymm16
         vmovdqu64 ($1,$4), %ymm17
         vmovdqu64 ($1,$5), %ymm18
         vmovdqu64 -32($1,$3), %ymm19
         vpxorq ($2), %ymm16, %ymm16
         vpternlogq $$0xDE, ($2,$4), %ymm16, %ymm17
         vpternlogq $$0xDE, ($2,$5), %ymm17, %ymm18
         vpternlogq $$0xDE, -32($2,$3), %ymm18, %ymm19
         vptestmb %ymm19, %ymm19, %k1
         kortestd %k1, %k1"
            : "={@ccz}"(equal) : "r"(a), "r"(b), "r"(n), "r"(second), "r"(third)
            : "xmm16", "xmm17", "xmm18", "xmm19", "ymm16", "ymm17", "ymm18", "ymm19",
              "zmm16", "zmm17", "zmm18", "zmm19", "k1", "memory" : "volatile")
    equal != 0
  end

  # :nodoc: 33 to 128 bytes, for a caller built without AVX-512. `how` is
  # `CPU.direct_comparison`: 3, for Zen 5, compares with the loads of `half_block_equal_bytes?`,
  # and 2 with those of `two_block_first_mismatch`. The loads of 32 take Zen 5 0.70 to 0.88 of
  # the time, and the other CPUs up to 24% longer when there is a difference.
  #
  # Both are in one asm block because LLVM counts it as one instruction. With two blocks and a
  # branch in Crystal it no longer made a loop of its own for rows of one length, and every row
  # over 128 bytes took up to 20% longer.
  #
  # Each combined block of 32 has the first difference only if the ones before it are equal, so
  # the masks of the first two, moved to their places, give a position in the first half and
  # those of the last two one in the second half.
  @[AlwaysInline]
  def self.direct_first_mismatch(left : Bytes, right : Bytes, how : Int32) : Int32?
    a, b, n = left.to_unsafe, right.to_unsafe, left.size.to_i64
    last = ::Math.max(n &- 64, 0_i64)
    kind = how.to_u32!.to_u64!
    at = -1_i64
    bits = 0_u64
    asm("movq $$-1, $0
         cmpl $$3, ${1:k}
         je 2f
         bzhiq $4, $0, $1
         kmovq $1, %k1
         vmovdqu8 ($2), %zmm16 {%k1} {z}
         vmovdqu8 ($2,$5), %zmm17 {%k1} {z}
         vpcmpneqb ($3), %zmm16, %k2 {%k1}
         vpcmpneqb ($3,$5), %zmm17, %k3 {%k1}
         kortestq %k3, %k2
         jz 1f
         kmovq %k3, $0
         tzcntq $0, $0
         addq $5, $0
         kmovq %k2, $1
         tzcntq $1, $1
         cmovncq $1, $0
         jmp 1f
       2:
         leaq -32($4), $1
         subq $5, $1
         vmovdqu64 ($2), %ymm16
         vmovdqu64 ($2,$1), %ymm17
         vmovdqu64 ($2,$5), %ymm18
         vmovdqu64 -32($2,$4), %ymm19
         vpxorq ($3), %ymm16, %ymm16
         vpternlogq $$0xDE, ($3,$1), %ymm16, %ymm17
         vpternlogq $$0xDE, ($3,$5), %ymm17, %ymm18
         vpternlogq $$0xDE, -32($3,$4), %ymm18, %ymm19
         vptestmb %ymm19, %ymm19, %k1
         kortestd %k1, %k1
         jz 1f
         vptestmb %ymm17, %ymm17, %k2
         kmovd %k2, ${0:k}
         shlxq $1, $0, $0
         vptestmb %ymm16, %ymm16, %k2
         kmovd %k2, ${1:k}
         orq $1, $0
         vptestmb %ymm18, %ymm18, %k2
         kunpckdq %k2, %k1, %k1
         kmovq %k1, $1
         tzcntq $1, $1
         addq $5, $1
         tzcntq $0, $0
         cmovcq $1, $0
       1:"
            : "=&r"(at), "=&r"(bits) : "r"(a), "r"(b), "r"(n), "r"(last), "1"(kind)
            : "xmm16", "xmm17", "xmm18", "xmm19", "ymm16", "ymm17", "ymm18", "ymm19",
              "zmm16", "zmm17", "zmm18", "zmm19", "k1", "k2", "k3", "cc", "memory" : "volatile")
    # As in `two_block_first_mismatch`.
    return nil if LLVM.expect_i1(at < 0, true)
    at.to_i32!
  end

  # :nodoc: 128 to 256 bytes as two blocks from the start and two up to the end. A function
  # of its own, so that `Auto` jumps to it and to `wide_first_mismatch`. With one of them
  # inline it called the other and returned, and Zen 5 took 23 to 34% longer for some rows.
  #
  # `vpternlogq $0xDE` adds the difference of its block to that of the blocks before it, so
  # the last result covers all four. The first result that is not zero has the first
  # difference, and only that of its own block, as the ones before it were equal.
  @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl,+bmi2")]
  def self.four_block_first_mismatch(left : Bytes, right : Bytes) : Int32?
    a, b, n = left.to_unsafe, right.to_unsafe, left.size.to_i64
    at = -1_i64
    bits = 0_u64
    asm("vmovdqu64 ($2), %zmm16
         vmovdqu64 64($2), %zmm17
         vmovdqu64 -128($2,$4), %zmm18
         vmovdqu64 -64($2,$4), %zmm19
         vpxorq ($3), %zmm16, %zmm16
         vpternlogq $$0xDE, 64($3), %zmm16, %zmm17
         vpternlogq $$0xDE, -128($3,$4), %zmm17, %zmm18
         vpternlogq $$0xDE, -64($3,$4), %zmm18, %zmm19
         vptestmb %zmm19, %zmm19, %k1
         movq $$-1, $0
         kortestq %k1, %k1
         jz 1f
         kmovq %k1, $0
         tzcntq $0, $0
         leaq -64($0,$4), $0
         vptestmb %zmm18, %zmm18, %k1
         kmovq %k1, $1
         tzcntq $1, $1
         leaq -128($1,$4), $1
         cmovncq $1, $0
         vptestmb %zmm17, %zmm17, %k1
         kmovq %k1, $1
         tzcntq $1, $1
         leaq 64($1), $1
         cmovncq $1, $0
         vptestmb %zmm16, %zmm16, %k1
         kmovq %k1, $1
         tzcntq $1, $1
         cmovncq $1, $0
       1:"
            : "=&r"(at), "=&r"(bits) : "r"(a), "r"(b), "r"(n)
            : "xmm16", "xmm17", "xmm18", "xmm19", "ymm16", "ymm17", "ymm18", "ymm19",
              "zmm16", "zmm17", "zmm18", "zmm19", "k1", "cc", "memory" : "volatile")
    return nil if LLVM.expect_i1(at < 0, true)
    at.to_i32!
  end

  # :nodoc: More than 256 bytes: steps of 256 (label 1), then the last 16 bytes (label 4), the
  # last 128 or the last 256 (label 3), whichever is the least that covers what is left. They
  # can overlap the step before. Up to three branches depend on the length. Rows of 272 and 528
  # bytes leave 16, and a load of 16 crosses fewer cache lines than two of 64. The blocks are
  # combined as in `four_block_first_mismatch`.
  @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl,+bmi2")]
  def self.wide_first_mismatch(left : Bytes, right : Bytes) : Int32?
    a, b = left.to_unsafe, right.to_unsafe
    last = left.size.to_i64 &- CPU::AVX512_COMPARE_STEP
    at = 0_i64
    bits = 0_u64
    asm("xorl ${0:k}, ${0:k}
         .p2align 5
       1:
         vmovdqu64 ($2,$0), %zmm16
         vmovdqu64 64($2,$0), %zmm17
         vmovdqu64 128($2,$0), %zmm18
         vmovdqu64 192($2,$0), %zmm19
         vpxorq ($3,$0), %zmm16, %zmm16
         vpternlogq $$0xDE, 64($3,$0), %zmm16, %zmm17
         vpternlogq $$0xDE, 128($3,$0), %zmm17, %zmm18
         vpternlogq $$0xDE, 192($3,$0), %zmm18, %zmm19
         vptestmb %zmm19, %zmm19, %k1
         kortestq %k1, %k1
         jnz 7f
         addq $$256, $0
         cmpq $4, $0
         jb 1b
         movq $0, $1
         subq $4, $1
         cmpq $$128, $1
         jb 3f
         cmpq $$240, $1
         jae 4f
         vmovdqu64 128($2,$4), %zmm16
         vmovdqu64 192($2,$4), %zmm17
         vpxorq 128($3,$4), %zmm16, %zmm16
         vpternlogq $$0xDE, 192($3,$4), %zmm16, %zmm17
         vptestmb %zmm17, %zmm17, %k1
         kortestq %k1, %k1
         jz 5f
         leaq 128($4), $0
         jmp 7f
       4:
         vmovdqu64 240($2,$4), %xmm16
         vpxorq 240($3,$4), %xmm16, %xmm16
         vptestmb %xmm16, %xmm16, %k1
         kortestq %k1, %k1
         jz 5f
         leaq 240($4), $0
         jmp 7f
       3:
         movq $4, $0
         vmovdqu64 ($2,$0), %zmm16
         vmovdqu64 64($2,$0), %zmm17
         vmovdqu64 128($2,$0), %zmm18
         vmovdqu64 192($2,$0), %zmm19
         vpxorq ($3,$0), %zmm16, %zmm16
         vpternlogq $$0xDE, 64($3,$0), %zmm16, %zmm17
         vpternlogq $$0xDE, 128($3,$0), %zmm17, %zmm18
         vpternlogq $$0xDE, 192($3,$0), %zmm18, %zmm19
         vptestmb %zmm19, %zmm19, %k1
         kortestq %k1, %k1
         jnz 7f
       5:
         movq $$-1, $0
         jmp 9f
       7:
         vptestmb %zmm16, %zmm16, %k1
         kmovq %k1, $1
         testq $1, $1
         jnz 8f
         addq $$64, $0
         vptestmb %zmm17, %zmm17, %k1
         kmovq %k1, $1
         testq $1, $1
         jnz 8f
         addq $$64, $0
         vptestmb %zmm18, %zmm18, %k1
         kmovq %k1, $1
         testq $1, $1
         jnz 8f
         addq $$64, $0
         vptestmb %zmm19, %zmm19, %k1
         kmovq %k1, $1
       8:
         tzcntq $1, $1
         addq $1, $0
       9:"
            : "=&r"(at), "=&r"(bits) : "r"(a), "r"(b), "r"(last)
            : "xmm16", "xmm17", "xmm18", "xmm19", "ymm16", "ymm17", "ymm18", "ymm19",
              "zmm16", "zmm17", "zmm18", "zmm19", "k1", "cc", "memory" : "volatile")
    return nil if LLVM.expect_i1(at < 0, true)
    at.to_i32!
  end

  # :nodoc:
  @[AlwaysInline]
  def self.short_equal_bytes?(left : Bytes, right : Bytes) : Bool
    a, b, n = left.to_unsafe, right.to_unsafe, left.size
    mask = 0_u32
    equal = 0_u32
    asm("movl $$-1, $0
         bzhil $4, $0, $0
         kmovd $0, %k1
         vmovdqu8 ($2), %xmm16 {%k1} {z}
         vpcmpneqb ($3), %xmm16, %k1 {%k1}
         kortestd %k1, %k1"
            : "=&r"(mask), "={@ccz}"(equal) : "r"(a), "r"(b), "r"(n)
            : "xmm16", "k1", "memory" : "volatile")
    equal != 0
  end

  @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl,+bmi2,-vzeroupper", cpu: "x86-64")]
  def self.byte_position(input : Bytes, needle : UInt8) : Int64
    return -1_i64 if input.empty?
    base = input.to_unsafe
    n = input.size.to_u64
    offset = 0_u64
    bits = 0_u64
    rest = 0_u64
    asm("vpbroadcastb ${5:k}, %zmm1
         xorq $0, $0
         cmpq $$64, $4
         jb 4f
         cmpq $$256, $4
         jbe 10f
         leaq -128($4), $2
         cmpq $$512, $4
         jb 1f
         vpcmpeqb ($3), %zmm1, %k1
         kmovq %k1, $1
         testq $1, $1
         jnz 9f
         addq $$64, $0
         vpcmpeqb 64($3), %zmm1, %k1
         kmovq %k1, $1
         testq $1, $1
         jnz 9f
         addq $$64, $0
         vpcmpeqb 128($3), %zmm1, %k1
         kmovq %k1, $1
         testq $1, $1
         jnz 9f
         addq $$64, $0
         vpcmpeqb 192($3), %zmm1, %k1
         kmovq %k1, $1
         testq $1, $1
         jnz 9f
         addq $$64, $0
         vpcmpeqb 256($3), %zmm1, %k1
         kmovq %k1, $1
         testq $1, $1
         jnz 9f
         addq $$64, $0
         vpcmpeqb 320($3), %zmm1, %k1
         kmovq %k1, $1
         testq $1, $1
         jnz 9f
         addq $$64, $0
         vpcmpeqb 384($3), %zmm1, %k1
         kmovq %k1, $1
         testq $1, $1
         jnz 9f
         addq $$64, $0
         vpcmpeqb 448($3), %zmm1, %k1
         kmovq %k1, $1
         testq $1, $1
         jnz 9f
         leaq 448($3), $0
         orq $$63, $0
         subq $3, $0
         incq $0
         cmpq $$8192, $4
         jb 12f
         movl $$3968, ${2:k}
       12:
         cmpq $2, $0
         ja 2f
         .p2align 5
       1:
         vpcmpeqb ($3,$0), %zmm1, %k1
         vpcmpeqb 64($3,$0), %zmm1, %k2
         kortestq %k2, %k1
         jnz 7f
         subq $$-128, $0
         cmpq $2, $0
         jbe 1b
       2:
         movq $4, $2
         subq $0, $2
         cmpq $$256, $2
         jae 13f
         cmpq $$128, $2
         jb 3f
         vpcmpeqb ($3,$0), %zmm1, %k1
         vpcmpeqb 64($3,$0), %zmm1, %k2
         kortestq %k2, %k1
         jnz 6f
         addq $$128, $0
         subq $$128, $2
       3:
         cmpq $$64, $2
         jb 5f
         vpcmpeqb ($3,$0), %zmm1, %k1
         kmovq %k1, $1
         testq $1, $1
         jnz 9f
         addq $$64, $0
         subq $$64, $2
       5:
         testq $2, $2
         jz 8f
         leaq -64($4), $0
         vpcmpeqb ($3,$0), %zmm1, %k1
         kmovq %k1, $1
         jmp 9f
       6:
         kmovq %k1, $1
         testq $1, $1
         jnz 9f
         addq $$64, $0
         kmovq %k2, $1
         jmp 9f
       7:
         kmovq %k1, $1
         kmovq %k2, $2
         tzcntq $2, $2
         addq $$64, $2
         tzcntq $1, $1
         cmovcq $2, $1
         addq $1, $0
         movl $$1, ${1:k}
         jmp 9f
       13:
         leaq -256($4), $2
         .p2align 5
       14:
         vpxorq ($3,$0), %zmm1, %zmm2
         vpxorq 64($3,$0), %zmm1, %zmm3
         vpxorq 128($3,$0), %zmm1, %zmm4
         vpxorq 192($3,$0), %zmm1, %zmm5
         vpminub %zmm3, %zmm2, %zmm6
         vpminub %zmm5, %zmm4, %zmm7
         vpminub %zmm7, %zmm6, %zmm6
         vptestnmb %zmm6, %zmm6, %k1
         kortestq %k1, %k1
         jnz 15f
         addq $$256, $0
         cmpq $2, $0
         jbe 14b
         jmp 2b
       15:
         vptestnmb %zmm2, %zmm2, %k2
         vptestnmb %zmm3, %zmm3, %k3
         vptestnmb %zmm4, %zmm4, %k4
         vptestnmb %zmm5, %zmm5, %k5
         kmovq %k5, $1
         tzcntq $1, $1
         addq $$64, $1
         kmovq %k4, $2
         tzcntq $2, $2
         cmovcq $1, $2
         addq $$64, $2
         kmovq %k3, $1
         tzcntq $1, $1
         cmovcq $2, $1
         addq $$64, $1
         kmovq %k2, $2
         tzcntq $2, $2
         cmovcq $1, $2
         addq $2, $0
         movl $$1, ${1:k}
         jmp 9f
       10:
         cmpq $$128, $4
         jb 2b
         vpcmpeqb ($3), %zmm1, %k1
         vpcmpeqb 64($3), %zmm1, %k2
         vpcmpeqb -128($3,$4), %zmm1, %k3
         vpcmpeqb -64($3,$4), %zmm1, %k4
         kortestq %k2, %k1
         jnz 6b
         kortestq %k4, %k3
         jz 8f
         leaq -128($4), $0
         kmovq %k3, $1
         testq $1, $1
         jnz 9f
         addq $$64, $0
         kmovq %k4, $1
         jmp 9f
       4:
         movq $$-1, $1
         bzhiq $4, $1, $1
         kmovq $1, %k7
         vmovdqu8 ($3), %zmm0{%k7}{z}
         vpcmpeqb %zmm0, %zmm1, %k1{%k7}
         kmovq %k1, $1
         jmp 9f
       8:
         xorl ${1:k}, ${1:k}
       9:
         vzeroupper"
            : "=&r"(offset), "=&r"(bits), "=&r"(rest)
            : "r"(base), "r"(n), "r"(needle.to_u32)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15",
              "k1", "k2", "k3", "k4", "k5", "k6", "k7", "cc", "memory"
            : "volatile")
    SIMD::X86.finish_win64_avx
    return -1_i64 if LLVM.expect_i1(bits == 0_u64, false)
    (offset &+ bits.trailing_zeros_count).to_i64!
  end

  def self.find_byte(input : Bytes, needle : UInt8) : Int32?
    SIMD.position_or_nil(byte_position(input, needle))
  end

  # The first byte of `input` that is in the set with this 256-bit `bitmap`.
  # `vpermb` looks up a table of 64 bytes by the low six bits of each index. For a
  # byte `c`, one lookup reads byte `c >> 3` of the bitmap. The bitmap is there
  # twice, as bit 5 of that index comes from the next byte. Another reads bit
  # `c & 7`, from a table that repeats every 8 bytes. So nothing needs masking, and
  # the search is exact for every set.
  @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl,+avx512vbmi,+bmi2", cpu: "x86-64")]
  def self.bitmap_position(input : Bytes, bitmap : Pointer(UInt64)) : Int64
    return -1_i64 if input.empty?
    base = input.to_unsafe
    n = input.size.to_u64
    offset = 0_u64
    bits = 0_u64
    rest = 0_u64
    # As in `find_byte`, but one-block steps (label 2) take the up to 255 bytes left,
    # and from 512 bytes the first four blocks are tested one by one. In text most
    # matches are that near, and the step that holds one is hard to predict. Each pair
    # of blocks is computed before its first test, so a wrong guess costs less.
    asm("vbroadcasti64x4 ($5), %zmm1
         vpbroadcastq $6, %zmm2
         xorq $0, $0
         cmpq $$64, $4
         jb 4f
         cmpq $$256, $4
         jbe 10f
         leaq -256($4), $2
         cmpq $$512, $4
         jb 1f
         vmovdqu64 ($3), %zmm3
         vmovdqu64 64($3), %zmm5
         vpsrlw $$3, %zmm3, %zmm4
         vpsrlw $$3, %zmm5, %zmm6
         vpermb %zmm1, %zmm4, %zmm4
         vpermb %zmm1, %zmm6, %zmm6
         vpermb %zmm2, %zmm3, %zmm3
         vpermb %zmm2, %zmm5, %zmm5
         vptestmb %zmm4, %zmm3, %k1
         vptestmb %zmm6, %zmm5, %k2
         kmovq %k1, $1
         testq $1, $1
         jnz 9f
         movl $$64, ${0:k}
         kmovq %k2, $1
         testq $1, $1
         jnz 9f
         vmovdqu64 128($3), %zmm7
         vmovdqu64 192($3), %zmm9
         vpsrlw $$3, %zmm7, %zmm8
         vpsrlw $$3, %zmm9, %zmm10
         vpermb %zmm1, %zmm8, %zmm8
         vpermb %zmm1, %zmm10, %zmm10
         vpermb %zmm2, %zmm7, %zmm7
         vpermb %zmm2, %zmm9, %zmm9
         vptestmb %zmm8, %zmm7, %k3
         vptestmb %zmm10, %zmm9, %k4
         movl $$128, ${0:k}
         kmovq %k3, $1
         testq $1, $1
         jnz 9f
         movl $$192, ${0:k}
         kmovq %k4, $1
         testq $1, $1
         jnz 9f
         leaq 192($3), $0
         orq $$63, $0
         subq $3, $0
         incq $0
         .p2align 5
       1:
         vmovdqu64 ($3,$0), %zmm3
         vmovdqu64 64($3,$0), %zmm5
         vmovdqu64 128($3,$0), %zmm7
         vmovdqu64 192($3,$0), %zmm9
         vpsrlw $$3, %zmm3, %zmm4
         vpsrlw $$3, %zmm5, %zmm6
         vpsrlw $$3, %zmm7, %zmm8
         vpsrlw $$3, %zmm9, %zmm10
         vpermb %zmm1, %zmm4, %zmm4
         vpermb %zmm1, %zmm6, %zmm6
         vpermb %zmm1, %zmm8, %zmm8
         vpermb %zmm1, %zmm10, %zmm10
         vpermb %zmm2, %zmm3, %zmm3
         vpermb %zmm2, %zmm5, %zmm5
         vpermb %zmm2, %zmm7, %zmm7
         vpermb %zmm2, %zmm9, %zmm9
         vpandq %zmm4, %zmm3, %zmm11
         vpandq %zmm8, %zmm7, %zmm12
         vpternlogq $$0xF8, %zmm6, %zmm5, %zmm11
         vpternlogq $$0xF8, %zmm10, %zmm9, %zmm12
         vporq %zmm12, %zmm11, %zmm11
         vptestmb %zmm11, %zmm11, %k1
         kortestq %k1, %k1
         jnz 7f
         addq $$256, $0
         cmpq $2, $0
         jbe 1b
       2:
         leaq -64($4), $2
         cmpq $2, $0
         ja 5f
       3:
         vmovdqu64 ($3,$0), %zmm3
         vpsrlw $$3, %zmm3, %zmm4
         vpermb %zmm1, %zmm4, %zmm4
         vpermb %zmm2, %zmm3, %zmm3
         vptestmb %zmm4, %zmm3, %k1
         kmovq %k1, $1
         testq $1, $1
         jnz 9f
         addq $$64, $0
         cmpq $2, $0
         jbe 3b
       5:
         xorl ${1:k}, ${1:k}
         cmpq $4, $0
         jae 9f
         movq $2, $0
         jmp 3b
       7:
         vptestmb %zmm4, %zmm3, %k2
         vptestmb %zmm6, %zmm5, %k3
         vptestmb %zmm8, %zmm7, %k4
         vptestmb %zmm10, %zmm9, %k5
         kmovq %k5, $1
         tzcntq $1, $1
         addq $$64, $1
         kmovq %k4, $2
         tzcntq $2, $2
         cmovcq $1, $2
         addq $$64, $2
         kmovq %k3, $1
         tzcntq $1, $1
         cmovcq $2, $1
         addq $$64, $1
         kmovq %k2, $2
         tzcntq $2, $2
         cmovcq $1, $2
         addq $2, $0
         movl $$1, ${1:k}
         jmp 9f
       10:
         cmpq $$128, $4
         jb 2b
         vmovdqu64 ($3), %zmm3
         vpsrlw $$3, %zmm3, %zmm4
         vpermb %zmm1, %zmm4, %zmm4
         vpermb %zmm2, %zmm3, %zmm3
         vptestmb %zmm4, %zmm3, %k1
         vmovdqu64 64($3), %zmm5
         vpsrlw $$3, %zmm5, %zmm6
         vpermb %zmm1, %zmm6, %zmm6
         vpermb %zmm2, %zmm5, %zmm5
         vptestmb %zmm6, %zmm5, %k2
         vmovdqu64 -128($3,$4), %zmm7
         vpsrlw $$3, %zmm7, %zmm8
         vpermb %zmm1, %zmm8, %zmm8
         vpermb %zmm2, %zmm7, %zmm7
         vptestmb %zmm8, %zmm7, %k3
         vmovdqu64 -64($3,$4), %zmm9
         vpsrlw $$3, %zmm9, %zmm10
         vpermb %zmm1, %zmm10, %zmm10
         vpermb %zmm2, %zmm9, %zmm9
         vptestmb %zmm10, %zmm9, %k4
         kortestq %k2, %k1
         jnz 11f
         xorl ${1:k}, ${1:k}
         kortestq %k4, %k3
         jz 9f
         leaq -128($4), $0
         kmovq %k3, $1
         testq $1, $1
         jnz 9f
         addq $$64, $0
         kmovq %k4, $1
         jmp 9f
       11:
         kmovq %k1, $1
         testq $1, $1
         jnz 9f
         addq $$64, $0
         kmovq %k2, $1
         jmp 9f
       4:
         movq $$-1, $1
         bzhiq $4, $1, $1
         kmovq $1, %k7
         vmovdqu8 ($3), %zmm3{%k7}{z}
         vpsrlw $$3, %zmm3, %zmm4
         vpermb %zmm1, %zmm4, %zmm4
         vpermb %zmm2, %zmm3, %zmm3
         vptestmb %zmm4, %zmm3, %k1{%k7}
         kmovq %k1, $1
       9:
         vzeroupper"
            : "=&r"(offset), "=&r"(bits), "=&r"(rest)
            : "r"(base), "r"(n), "r"(bitmap), "r"(0x8040201008040201_u64)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15",
              "k1", "k2", "k3", "k4", "k5", "k6", "k7", "cc", "memory"
            : "volatile")
    SIMD::X86.finish_win64_avx
    return -1_i64 if LLVM.expect_i1(bits == 0_u64, false)
    (offset &+ bits.trailing_zeros_count).to_i64!
  end

  # The first byte of `input` that is `first` or `second`. `input` must have at least 128 bytes.
  # Up to 256 bytes (label 10) are four blocks that overlap, and a longer input ends with its
  # last 256 bytes, or 64 if no more are left, so that few branches depend on the length. From
  # 512 bytes the first four blocks are tested one by one, two of them computed at a time as in
  # `bitmap_position`, and a compare for each byte answers sooner than the table. Testing eight
  # took up to 6% less time in new text and up to 25% more at 1,024 bytes. Elsewhere a lane of
  # `xor` is 0 where it matches, and one test takes the least of all the lanes.
  @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl,+bmi2", cpu: "x86-64")]
  def self.any2_position(input : Bytes, first : UInt8, second : UInt8) : Int64
    base = input.to_unsafe
    n = input.size.to_u64
    offset = 0_u64
    bits = 0_u64
    rest = 0_u64
    asm("vpbroadcastb ${5:k}, %zmm1
         vpbroadcastb ${6:k}, %zmm2
         xorq $0, $0
         leaq -256($4), $2
         cmpq $$256, $4
         jbe 10f
         cmpq $$512, $4
         jb 1f
         vpcmpeqb ($3), %zmm1, %k1
         vpcmpeqb ($3), %zmm2, %k2
         vpcmpeqb 64($3), %zmm1, %k3
         vpcmpeqb 64($3), %zmm2, %k4
         korq %k2, %k1, %k1
         korq %k4, %k3, %k3
         kmovq %k1, $1
         testq $1, $1
         jnz 9f
         movl $$64, ${0:k}
         kmovq %k3, $1
         testq $1, $1
         jnz 9f
         vpcmpeqb 128($3), %zmm1, %k1
         vpcmpeqb 128($3), %zmm2, %k2
         vpcmpeqb 192($3), %zmm1, %k3
         vpcmpeqb 192($3), %zmm2, %k4
         korq %k2, %k1, %k1
         korq %k4, %k3, %k3
         movl $$128, ${0:k}
         kmovq %k1, $1
         testq $1, $1
         jnz 9f
         movl $$192, ${0:k}
         kmovq %k3, $1
         testq $1, $1
         jnz 9f
         leaq 192($3), $0
         orq $$63, $0
         subq $3, $0
         incq $0
         .p2align 5
       1:
         vmovdqu64 ($3,$0), %zmm3
         vmovdqu64 64($3,$0), %zmm4
         vmovdqu64 128($3,$0), %zmm5
         vmovdqu64 192($3,$0), %zmm6
         vpxorq %zmm3, %zmm1, %zmm7
         vpxorq %zmm3, %zmm2, %zmm3
         vpxorq %zmm4, %zmm1, %zmm8
         vpxorq %zmm4, %zmm2, %zmm4
         vpxorq %zmm5, %zmm1, %zmm9
         vpxorq %zmm5, %zmm2, %zmm5
         vpxorq %zmm6, %zmm1, %zmm10
         vpxorq %zmm6, %zmm2, %zmm6
         vpminub %zmm7, %zmm3, %zmm3
         vpminub %zmm8, %zmm4, %zmm4
         vpminub %zmm9, %zmm5, %zmm5
         vpminub %zmm10, %zmm6, %zmm6
         vpminub %zmm4, %zmm3, %zmm7
         vpminub %zmm6, %zmm5, %zmm8
         vpminub %zmm8, %zmm7, %zmm7
         vptestnmb %zmm7, %zmm7, %k1
         kortestq %k1, %k1
         jnz 7f
         addq $$256, $0
         cmpq $2, $0
         jbe 1b
         movq $4, $2
         subq $0, $2
         jz 8f
         cmpq $$64, $2
         jbe 5f
         leaq -256($4), $0
         movq $0, $2
         jmp 1b
       5:
         leaq -64($4), $0
         vpcmpeqb ($3,$0), %zmm1, %k1
         vpcmpeqb ($3,$0), %zmm2, %k2
         korq %k2, %k1, %k1
         kmovq %k1, $1
         jmp 9f
       7:
         vptestnmb %zmm3, %zmm3, %k2
         vptestnmb %zmm4, %zmm4, %k3
         vptestnmb %zmm5, %zmm5, %k4
         vptestnmb %zmm6, %zmm6, %k5
         kmovq %k5, $1
         tzcntq $1, $1
         addq $$64, $1
         kmovq %k4, $2
         tzcntq $2, $2
         cmovcq $1, $2
         addq $$64, $2
         kmovq %k3, $1
         tzcntq $1, $1
         cmovcq $2, $1
         addq $$64, $1
         kmovq %k2, $2
         tzcntq $2, $2
         cmovcq $1, $2
         addq $2, $0
         movl $$1, ${1:k}
         jmp 9f
       10:
         vmovdqu64 ($3), %zmm3
         vmovdqu64 64($3), %zmm4
         vmovdqu64 -128($3,$4), %zmm5
         vmovdqu64 -64($3,$4), %zmm6
         vpxorq %zmm3, %zmm1, %zmm7
         vpxorq %zmm3, %zmm2, %zmm3
         vpxorq %zmm4, %zmm1, %zmm8
         vpxorq %zmm4, %zmm2, %zmm4
         vpxorq %zmm5, %zmm1, %zmm9
         vpxorq %zmm5, %zmm2, %zmm5
         vpxorq %zmm6, %zmm1, %zmm10
         vpxorq %zmm6, %zmm2, %zmm6
         vpminub %zmm7, %zmm3, %zmm3
         vpminub %zmm8, %zmm4, %zmm4
         vpminub %zmm9, %zmm5, %zmm5
         vpminub %zmm10, %zmm6, %zmm6
         vpminub %zmm4, %zmm3, %zmm7
         vpminub %zmm6, %zmm5, %zmm8
         vpminub %zmm8, %zmm7, %zmm8
         vptestnmb %zmm8, %zmm8, %k1
         kortestq %k1, %k1
         jz 8f
         vptestnmb %zmm7, %zmm7, %k1
         kortestq %k1, %k1
         jnz 11f
         vmovdqa64 %zmm5, %zmm3
         vmovdqa64 %zmm6, %zmm4
         leaq -128($4), $0
       11:
         vptestnmb %zmm3, %zmm3, %k1
         kmovq %k1, $1
         testq $1, $1
         jnz 9f
         addq $$64, $0
         vptestnmb %zmm4, %zmm4, %k1
         kmovq %k1, $1
         jmp 9f
       8:
         xorl ${1:k}, ${1:k}
       9:
         vzeroupper"
            : "=&r"(offset), "=&r"(bits), "=&r"(rest)
            : "r"(base), "r"(n), "r"(first.to_u32), "r"(second.to_u32)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15",
              "k1", "k2", "k3", "k4", "k5", "k6", "k7", "cc", "memory"
            : "volatile")
    SIMD::X86.finish_win64_avx
    return -1_i64 if LLVM.expect_i1(bits == 0_u64, false)
    (offset &+ bits.trailing_zeros_count).to_i64!
  end

  # :nodoc: `find_any2` for 1 to 128 bytes, for a caller built without AVX-512.
  @[AlwaysInline]
  def self.short_any2_position(input : Bytes, first : UInt8, second : UInt8) : Int64
    input.size <= 64 ? half_block_any2_position(input, first, second) : two_block_any2_position(input, first, second)
  end

  # :nodoc: `find_any2` for 1 to 64 bytes, for a caller built without AVX-512, in the steps of
  # `half_block_bitmap_position`.
  @[AlwaysInline]
  def self.half_block_any2_position(input : Bytes, first : UInt8, second : UInt8) : Int64
    base = input.to_unsafe
    n = input.size.to_i64
    tail = ::Math.max(n &- 32, 0_i64)
    at = -1_i64
    bits = 0_u64
    asm("vpbroadcastb ${3:k}, %ymm18
         vpbroadcastb ${4:k}, %ymm19
         movq $$-1, $0
         bzhil ${6:k}, ${0:k}, ${1:k}
         kmovd ${1:k}, %k1
         vmovdqu8 ($2), %ymm16 {%k1} {z}
         vmovdqu8 ($2,$5), %ymm17 {%k1} {z}
         vpcmpeqb %ymm18, %ymm16, %k2 {%k1}
         vpcmpeqb %ymm19, %ymm16, %k4 {%k1}
         vpcmpeqb %ymm18, %ymm17, %k3 {%k1}
         vpcmpeqb %ymm19, %ymm17, %k5 {%k1}
         kord %k4, %k2, %k2
         kord %k5, %k3, %k3
         kortestd %k3, %k2
         jz 1f
         kmovd %k3, ${0:k}
         tzcntl ${0:k}, ${0:k}
         addq $5, $0
         kmovd %k2, ${1:k}
         tzcntl ${1:k}, ${1:k}
         cmovncq $1, $0
       1:"
            : "=&r"(at), "=&r"(bits)
            : "r"(base), "r"(first.to_u32), "r"(second.to_u32), "r"(tail), "r"(n)
            : "xmm16", "xmm17", "xmm18", "xmm19", "ymm16", "ymm17", "ymm18", "ymm19",
              "zmm16", "zmm17", "zmm18", "zmm19", "k1", "k2", "k3", "k4", "k5", "cc", "memory" : "volatile")
    at
  end

  # :nodoc: The same for 64 to 128 bytes, as two blocks of 64.
  @[AlwaysInline]
  def self.two_block_any2_position(input : Bytes, first : UInt8, second : UInt8) : Int64
    base = input.to_unsafe
    tail = input.size.to_i64 &- 64
    at = -1_i64
    bits = 0_u64
    asm("vpbroadcastb ${3:k}, %zmm18
         vpbroadcastb ${4:k}, %zmm19
         movq $$-1, $0
         vpcmpeqb ($2), %zmm18, %k1
         vpcmpeqb ($2), %zmm19, %k3
         vpcmpeqb ($2,$5), %zmm18, %k2
         vpcmpeqb ($2,$5), %zmm19, %k4
         korq %k3, %k1, %k1
         korq %k4, %k2, %k2
         kortestq %k2, %k1
         jz 1f
         kmovq %k2, $0
         tzcntq $0, $0
         addq $5, $0
         kmovq %k1, $1
         tzcntq $1, $1
         cmovncq $1, $0
       1:"
            : "=&r"(at), "=&r"(bits)
            : "r"(base), "r"(first.to_u32), "r"(second.to_u32), "r"(tail)
            : "xmm18", "xmm19", "ymm18", "ymm19", "zmm18", "zmm19", "k1", "k2", "k3", "k4", "cc", "memory" : "volatile")
    at
  end

  # :nodoc: `find_byte` for 64 to 128 bytes, for a caller built without AVX-512: the first
  # block and the last. The position is found as in `two_block_first_mismatch`.
  @[AlwaysInline]
  def self.two_block_byte_position(input : Bytes, needle : UInt8) : Int64
    base = input.to_unsafe
    second = input.size.to_i64 &- 64
    at = -1_i64
    bits = 0_u64
    asm("vpbroadcastb ${4:k}, %zmm16
         movq $$-1, $0
         vpcmpeqb ($2), %zmm16, %k1
         vpcmpeqb ($2,$3), %zmm16, %k2
         kortestq %k2, %k1
         jz 1f
         kmovq %k2, $0
         tzcntq $0, $0
         addq $3, $0
         kmovq %k1, $1
         tzcntq $1, $1
         cmovncq $1, $0
       1:"
            : "=&r"(at), "=&r"(bits)
            : "r"(base), "r"(second), "r"(needle.to_u32)
            : "xmm16", "ymm16", "zmm16", "k1", "k2", "cc", "memory" : "volatile")
    at
  end

  # :nodoc: `bitmap_position` for 1 to 128 bytes, for a caller built without AVX-512.
  @[AlwaysInline]
  def self.short_bitmap_position(input : Bytes, bitmap : Pointer(UInt64)) : Int64
    input.size <= 64 ? half_block_bitmap_position(input, bitmap) : two_block_bitmap_position(input, bitmap)
  end

  # :nodoc: `bitmap_position` for 1 to 64 bytes, for a caller built without AVX-512: a block of
  # 32 from the start and one up to the end, with one mask for both. The bitmap fits one
  # register, and an index has the five bits it needs, so nothing is there twice. No branch
  # depends on the length, and 32-byte blocks do not wait for the 512-bit units. The position
  # is found as in `two_block_first_mismatch`.
  @[AlwaysInline]
  def self.half_block_bitmap_position(input : Bytes, bitmap : Pointer(UInt64)) : Int64
    base = input.to_unsafe
    n = input.size.to_i64
    second = ::Math.max(n &- 32, 0_i64)
    at = -1_i64
    bits = 0_u64
    asm("vmovdqu64 ($3), %ymm18
         vpbroadcastq $4, %ymm19
         movq $$-1, $0
         bzhil ${6:k}, ${0:k}, ${1:k}
         kmovd ${1:k}, %k1
         vmovdqu8 ($2), %ymm16 {%k1} {z}
         vmovdqu8 ($2,$5), %ymm17 {%k1} {z}
         vpsrlw $$3, %ymm16, %ymm20
         vpsrlw $$3, %ymm17, %ymm21
         vpermb %ymm18, %ymm20, %ymm20
         vpermb %ymm18, %ymm21, %ymm21
         vpermb %ymm19, %ymm16, %ymm16
         vpermb %ymm19, %ymm17, %ymm17
         vptestmb %ymm20, %ymm16, %k2 {%k1}
         vptestmb %ymm21, %ymm17, %k3 {%k1}
         kortestd %k3, %k2
         jz 1f
         kmovd %k3, ${0:k}
         tzcntl ${0:k}, ${0:k}
         addq $5, $0
         kmovd %k2, ${1:k}
         tzcntl ${1:k}, ${1:k}
         cmovncq $1, $0
       1:"
            : "=&r"(at), "=&r"(bits)
            : "r"(base), "r"(bitmap), "r"(0x8040201008040201_u64), "r"(second), "r"(n)
            : "xmm16", "xmm17", "xmm18", "xmm19", "xmm20", "xmm21", "ymm16", "ymm17", "ymm18", "ymm19", "ymm20", "ymm21",
              "zmm16", "zmm17", "zmm18", "zmm19", "zmm20", "zmm21", "k1", "k2", "k3", "cc", "memory" : "volatile")
    at
  end

  # :nodoc: The same for 64 to 128 bytes, as two blocks of 64. They need no mask. The table is
  # there twice, as in `bitmap_position`.
  @[AlwaysInline]
  def self.two_block_bitmap_position(input : Bytes, bitmap : Pointer(UInt64)) : Int64
    base = input.to_unsafe
    second = input.size.to_i64 &- 64
    at = -1_i64
    bits = 0_u64
    asm("vbroadcasti64x4 ($3), %zmm18
         vpbroadcastq $4, %zmm19
         vmovdqu64 ($2), %zmm16
         vmovdqu64 ($2,$5), %zmm17
         vpsrlw $$3, %zmm16, %zmm20
         vpsrlw $$3, %zmm17, %zmm21
         vpermb %zmm18, %zmm20, %zmm20
         vpermb %zmm18, %zmm21, %zmm21
         vpermb %zmm19, %zmm16, %zmm16
         vpermb %zmm19, %zmm17, %zmm17
         movq $$-1, $0
         vptestmb %zmm20, %zmm16, %k1
         vptestmb %zmm21, %zmm17, %k2
         kortestq %k2, %k1
         jz 1f
         kmovq %k2, $0
         tzcntq $0, $0
         addq $5, $0
         kmovq %k1, $1
         tzcntq $1, $1
         cmovncq $1, $0
       1:"
            : "=&r"(at), "=&r"(bits)
            : "r"(base), "r"(bitmap), "r"(0x8040201008040201_u64), "r"(second)
            : "xmm16", "xmm17", "xmm18", "xmm19", "xmm20", "xmm21", "ymm16", "ymm17", "ymm18", "ymm19", "ymm20", "ymm21",
              "zmm16", "zmm17", "zmm18", "zmm19", "zmm20", "zmm21", "k1", "k2", "cc", "memory" : "volatile")
    at
  end

  # As `find_byte`, testing each byte's top bit.
  @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl,+bmi2", cpu: "x86-64")]
  def self.first_non_ascii(input : Bytes) : Int32?
    return nil if input.empty?
    base = input.to_unsafe
    n = input.size.to_u64
    offset = 0_u64
    bits = 0_u64
    rest = 0_u64
    asm("movl $$0x80, ${1:k}
         vpbroadcastb ${1:k}, %zmm1
         xorq $0, $0
         cmpq $$64, $4
         jb 4f
         cmpq $$256, $4
         jb 2f
         leaq -256($4), $2
         .p2align 5
       1:
         vmovdqu64 ($3,$0), %zmm2
         vmovdqu64 64($3,$0), %zmm3
         vmovdqu64 128($3,$0), %zmm4
         vmovdqu64 192($3,$0), %zmm5
         vporq %zmm3, %zmm2, %zmm6
         vpternlogd $$0xFE, %zmm5, %zmm4, %zmm6
         vpmovb2m %zmm6, %k1
         kortestq %k1, %k1
         jnz 7f
         addq $$256, $0
         cmpq $2, $0
         jbe 1b
       2:
         movq $4, $2
         subq $0, $2
         cmpq $$128, $2
         jb 3f
         vptestmb ($3,$0), %zmm1, %k1
         vptestmb 64($3,$0), %zmm1, %k2
         kortestq %k2, %k1
         jnz 6f
         addq $$128, $0
         subq $$128, $2
       3:
         cmpq $$64, $2
         jb 5f
         vptestmb ($3,$0), %zmm1, %k1
         kmovq %k1, $1
         testq $1, $1
         jnz 9f
         addq $$64, $0
         subq $$64, $2
       5:
         testq $2, $2
         jz 8f
         leaq -64($4), $0
         vptestmb ($3,$0), %zmm1, %k1
         kmovq %k1, $1
         jmp 9f
       6:
         kmovq %k1, $1
         testq $1, $1
         jnz 9f
         addq $$64, $0
         kmovq %k2, $1
         jmp 9f
       7:
         vpmovb2m %zmm2, %k1
         kmovq %k1, $1
         testq $1, $1
         jnz 9f
         addq $$64, $0
         vpmovb2m %zmm3, %k1
         kmovq %k1, $1
         testq $1, $1
         jnz 9f
         addq $$64, $0
         vpmovb2m %zmm4, %k1
         kmovq %k1, $1
         testq $1, $1
         jnz 9f
         addq $$64, $0
         vpmovb2m %zmm5, %k1
         kmovq %k1, $1
         jmp 9f
       4:
         movq $$-1, $1
         bzhiq $4, $1, $1
         kmovq $1, %k7
         vmovdqu8 ($3), %zmm0{%k7}{z}
         vpmovb2m %zmm0, %k1
         kmovq %k1, $1
         jmp 9f
       8:
         xorl ${1:k}, ${1:k}
       9:
         vzeroupper"
            : "=&r"(offset), "=&r"(bits), "=&r"(rest)
            : "r"(base), "r"(n), "r"(0_u64)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15",
              "k1", "k2", "k3", "k4", "k5", "k6", "k7", "cc", "memory"
            : "volatile")
    SIMD::X86.finish_win64_avx
    bits != 0_u64 ? offset.to_i + bits.trailing_zeros_count : nil
  end

  # `left` against `right`, which are the same length. `Auto` picks one of the three itself.
  @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl,+bmi2")]
  def self.first_mismatch(left : Bytes, right : Bytes) : Int32?
    return two_block_first_mismatch(left, right) if left.size <= 128
    return four_block_first_mismatch(left, right) if left.size <= CPU::AVX512_COMPARE_STEP
    wide_first_mismatch(left, right)
  end

  # The wide scan uses one block per reverse step. For inputs shorter than
  # one block, zero both masked-off regions so their bytes compare equal.
  @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl,+bmi2", cpu: "x86-64")]
  def self.last_mismatch(left : Bytes, right : Bytes) : Int32?
    return nil if left.empty?
    base = left.to_unsafe
    other = right.to_unsafe
    offset = left.size.to_u64
    bits = 0_u64
    asm("cmpq $$64, $0
         jb 3f
         subq $$64, $0
       1:
         vmovdqu64 ($2,$0), %zmm0
         vpcmpneqb ($3,$0), %zmm0, %k1
         kortestq %k1, %k1
         jnz 2f
         testq $0, $0
         jz 2f
         subq $$64, $0
         jae 1b
         xorq $0, $0
         jmp 1b
       3:
         movq $$-1, $1
         bzhiq $0, $1, $1
         kmovq $1, %k1
         vmovdqu8 ($2), %zmm0{%k1}{z}
         vmovdqu8 ($3), %zmm1{%k1}{z}
         vpcmpneqb %zmm1, %zmm0, %k1
         xorq $0, $0
       2:
         kmovq %k1, $1
         vzeroupper"
            : "=&r"(offset), "=&r"(bits)
            : "r"(base), "r"(other), "0"(offset)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15",
              "k1", "k2", "k3", "k4", "k5", "k6", "k7", "cc", "memory"
            : "volatile")
    SIMD::X86.finish_win64_avx
    bits.zero? ? nil : offset.to_i + (63 - bits.leading_zeros_count)
  end

  # 256 bytes per step: four compares into mask registers. Below 2 KiB each
  # mask is counted with `popcnt` (label 12). From 2 KiB each adds 1 to the
  # bytes of a byte-lane counter where it matched, two counters taking two
  # blocks each (label 1), summed into 64-bit totals with `vpsadbw` every 63
  # steps and after the last (a lane gains at most 2 per step). On Zen 4 the
  # counters measured faster from 4 KiB; below 2 KiB they were no faster on
  # any CPU measured. The 0 to 255 bytes left run with no loop, each block
  # counted with `popcnt`: two blocks if 128 or more are left, then one if 64
  # or more, then, for the last 1 to 63, the block ending at the input's end
  # with the bytes already counted shifted out of its mask (label 3). An input
  # below 64 bytes is one block loaded under a mask of its length (label 4).
  @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl,+bmi2,+popcnt", cpu: "x86-64")]
  def self.count_byte(input : Bytes, needle : UInt8) : Int32
    return 0 if input.empty?
    base = input.to_unsafe
    n = input.size.to_u64
    offset = 0_u64
    total = 0_u64
    tmp = 0_u64
    left = 0_u64
    asm("vpbroadcastb ${6:k}, %zmm1
         xorq $0, $0
         xorq $1, $1
         cmpq $$64, $5
         jb 4f
         cmpq $$256, $5
         jb 2f
         leaq -256($5), $3
         cmpq $$2048, $5
         jae 13f
         .p2align 5
       12:
         vpcmpeqb ($4,$0), %zmm1, %k1
         vpcmpeqb 64($4,$0), %zmm1, %k2
         vpcmpeqb 128($4,$0), %zmm1, %k3
         vpcmpeqb 192($4,$0), %zmm1, %k4
         kmovq %k1, $2
         popcntq $2, $2
         addq $2, $1
         kmovq %k2, $2
         popcntq $2, $2
         addq $2, $1
         kmovq %k3, $2
         popcntq $2, $2
         addq $2, $1
         kmovq %k4, $2
         popcntq $2, $2
         addq $2, $1
         addq $$256, $0
         cmpq $3, $0
         jbe 12b
         jmp 2f
       13:
         movl $$0x01010101, ${2:k}
         vpbroadcastd ${2:k}, %zmm9
         vpxord %zmm0, %zmm0, %zmm0
         vpxord %zmm8, %zmm8, %zmm8
       10:
         movl $$63, ${2:k}
         vpxord %zmm2, %zmm2, %zmm2
         vpxord %zmm3, %zmm3, %zmm3
         .p2align 5
       1:
         vpcmpeqb ($4,$0), %zmm1, %k1
         vpcmpeqb 64($4,$0), %zmm1, %k2
         vpcmpeqb 128($4,$0), %zmm1, %k3
         vpcmpeqb 192($4,$0), %zmm1, %k4
         vpaddb %zmm9, %zmm2, %zmm2{%k1}
         vpaddb %zmm9, %zmm3, %zmm3{%k2}
         vpaddb %zmm9, %zmm2, %zmm2{%k3}
         vpaddb %zmm9, %zmm3, %zmm3{%k4}
         addq $$256, $0
         cmpq $3, $0
         ja 11f
         decl ${2:k}
         jnz 1b
       11:
         vpaddb %zmm3, %zmm2, %zmm2
         vpsadbw %zmm0, %zmm2, %zmm2
         vpaddq %zmm2, %zmm8, %zmm8
         cmpq $3, $0
         jbe 10b
         vextracti64x4 $$1, %zmm8, %ymm2
         vpaddq %ymm2, %ymm8, %ymm8
         vextracti128 $$1, %ymm8, %xmm2
         vpaddq %xmm2, %xmm8, %xmm8
         vpshufd $$0x4E, %xmm8, %xmm2
         vpaddq %xmm2, %xmm8, %xmm8
         vmovq %xmm8, $1
       2:
         movq $5, $3
         subq $0, $3
         cmpq $$128, $3
         jb 5f
         vpcmpeqb ($4,$0), %zmm1, %k1
         vpcmpeqb 64($4,$0), %zmm1, %k2
         kmovq %k1, $2
         popcntq $2, $2
         addq $2, $1
         kmovq %k2, $2
         popcntq $2, $2
         addq $2, $1
         addq $$128, $0
         subq $$128, $3
       5:
         cmpq $$64, $3
         jb 3f
         vpcmpeqb ($4,$0), %zmm1, %k1
         kmovq %k1, $2
         popcntq $2, $2
         addq $2, $1
         subq $$64, $3
       3:
         testq $3, $3
         jz 9f
         vpcmpeqb -64($4,$5), %zmm1, %k1
         kmovq %k1, $2
         negq $3
         addq $$64, $3
         shrxq $3, $2, $2
         popcntq $2, $2
         addq $2, $1
         jmp 9f
       4:
         movq $$-1, $2
         bzhiq $5, $2, $2
         kmovq $2, %k7
         vmovdqu8 ($4), %zmm0{%k7}{z}
         vpcmpeqb %zmm0, %zmm1, %k1{%k7}
         kmovq %k1, $2
         popcntq $2, $2
         addq $2, $1
       9:
         vzeroupper"
            : "=&r"(offset), "=&r"(total), "=&r"(tmp), "=&r"(left)
            : "r"(base), "r"(n), "r"(needle.to_u32)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15",
              "k1", "k2", "k3", "k4", "k5", "k6", "k7", "cc", "memory"
            : "volatile")
    SIMD::X86.finish_win64_avx
    total.to_i32
  end
end
