# AArch64 SVE2 byte-set search (docs/PLAN.md D12): the kernel behind
# `find_any2`, `find_any3`, `find_any_of`'s four-needle path, and
# `find_any_of` with five to 16 unique needles.
#
# SVE2's `MATCH` compares every byte of a vector with the 16 bytes of the
# needle table in its 128-bit segment, so one instruction tests up to 16
# needles exactly. The caller packs the needles into two 64-bit words, the
# last needle repeated to fill 16 bytes (`needle_words`), and the kernel
# broadcasts them into every segment from general registers: a table built in
# memory per call and loaded with `ld1rqb` made short searches much slower
# (docs/PLAN.md D12). NEON compares once per needle, and from five needles it
# classifies by nibble lookups, verified in scalar code above eight; below 16
# bytes it runs scalar code.
#
# Vector-length agnostic: the first vector (all of a short input) is tested
# under `whilelt` before any other setup; then four vectors per iteration
# while four fit, two if two fit, and `whilelt`-predicated vectors for the
# rest, so there is no scalar tail.
# Full vectors load under `ptrue` only when they lie inside the slice, and
# predicated loads touch active lanes only, so no load reads past the slice.
# Alone, on Neoverse N2 and V3 (128-bit vectors), it beat the NEON kernels at
# every length from 1 byte to 64 KiB; through the public API an out-of-line
# call loses to NEON's inlined loop over one to four vectors, so `Auto` takes
# it only where it measured faster (`SVE2_FEW_LOW` and its neighbours in
# `operations/byte-search.cr`, `docs/history/BENCHMARKS.md`).
#
# Registers: z0-z4 and p0-p7, caller-saved for a function without SVE
# arguments (the low 64 bits of v8-v15 are never touched).
module SIMD::ARM::SVE
  # `needles` (1 to 16 bytes, read up to `count`) as the two words
  # `find_any_match` takes: bytes 0-7 and 8-15 of the table, the last needle
  # repeated past `count`.
  def self.needle_words(needles : Pointer(UInt8), count : Int32) : {UInt64, UInt64}
    last = count - 1
    lo = 0_u64
    hi = 0_u64
    8.times do |k|
      lo |= needles[::Math.min(k, last)].to_u64 << (8 * k)
      hi |= needles[::Math.min(k + 8, last)].to_u64 << (8 * k)
    end
    {lo, hi}
  end

  # The earliest byte of `input` equal to any byte of the 16-byte needle
  # table whose bytes 0-7 are `lo` and 8-15 are `hi`.
  @[TargetFeature("+sve2")]
  def self.find_any_match(input : Bytes, lo : UInt64, hi : UInt64) : Int32?
    ptr = input.to_unsafe
    n = input.size.to_i64
    res = 0_i64
    i = 0_i64
    step = 0_i64
    tmp = 0_i64
    asm("dup z1.d, $6
         dup z2.d, $7
         zip1 z1.d, z1.d, z2.d
         mov $1, #0
         mov $0, #-1
         whilelt p0.b, xzr, $5
         b.none 3f
         ld1b {z0.b}, p0/z, [$4]
         match p1.b, p0/z, z0.b, z1.b
         b.any 2f
         incb $1
         cmp $1, $5
         b.hs 3f
         ptrue p2.b
         cntb $2, all, mul #4
         add $3, $1, $2
         cmp $3, $5
         b.hi 8f
         1:
         add $3, $4, $1
         ld1b {z0.b}, p2/z, [$3]
         ld1b {z2.b}, p2/z, [$3, #1, mul vl]
         ld1b {z3.b}, p2/z, [$3, #2, mul vl]
         ld1b {z4.b}, p2/z, [$3, #3, mul vl]
         match p1.b, p2/z, z0.b, z1.b
         match p3.b, p2/z, z2.b, z1.b
         match p5.b, p2/z, z3.b, z1.b
         match p6.b, p2/z, z4.b, z1.b
         orr p4.b, p2/z, p1.b, p3.b
         orr p7.b, p2/z, p5.b, p6.b
         orrs p4.b, p2/z, p4.b, p7.b
         b.any 5f
         add $1, $1, $2
         add $3, $1, $2
         cmp $3, $5
         b.ls 1b
         8:
         cntb $2, all, mul #2
         add $3, $1, $2
         cmp $3, $5
         b.hi 4f
         add $3, $4, $1
         ld1b {z0.b}, p2/z, [$3]
         ld1b {z2.b}, p2/z, [$3, #1, mul vl]
         match p1.b, p2/z, z0.b, z1.b
         match p3.b, p2/z, z2.b, z1.b
         orrs p4.b, p2/z, p1.b, p3.b
         b.any 5f
         add $1, $1, $2
         4:
         whilelt p0.b, $1, $5
         b.none 3f
         6:
         ld1b {z0.b}, p0/z, [$4, $1]
         match p1.b, p0/z, z0.b, z1.b
         b.any 2f
         incb $1
         whilelt p0.b, $1, $5
         b.first 6b
         b 3f
         5:
         ptest p2, p1.b
         b.any 7f
         incb $1
         mov p1.b, p3.b
         ptest p2, p1.b
         b.any 7f
         incb $1
         mov p1.b, p5.b
         ptest p2, p1.b
         b.any 7f
         incb $1
         mov p1.b, p6.b
         7:
         mov p0.b, p2.b
         2:
         brkb p1.b, p0/z, p1.b
         cntp $0, p0, p1.b
         add $0, $0, $1
         3:"
            : "=&r"(res), "=&r"(i), "=&r"(step), "=&r"(tmp)
            : "r"(ptr), "r"(n), "r"(lo), "r"(hi)
            : "z0", "z1", "z2", "z3", "z4", "p0", "p1", "p2", "p3", "p4", "p5", "p6", "p7", "cc", "memory"
            : "volatile")
    res >= 0 ? res.to_i32 : nil
  end
end
