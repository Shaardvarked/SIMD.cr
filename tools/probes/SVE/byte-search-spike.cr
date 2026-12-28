# Spike (docs/PLAN.md D12): the candidate SVE2 kernel for the byte-set
# searches. SVE2 `MATCH` for `find_any2`/`find_any3`/`find_any4` and
# `find_any_of` with up to 16 needles, measured against the library's NEON
# kernels.
#
# Not part of the library. It needs Linux on a CPU with SVE2 (CI's
# `ubuntu-24.04-arm`: Neoverse N2 or V3, 128-bit vectors), or QEMU's
# `-cpu max` for the correctness pass:
#
#   crystal run --release tools/probes/SVE/byte-search-spike.cr
#   crystal run --release tools/probes/SVE/byte-search-spike.cr -- check
#
# `MATCH` compares each byte with all 16 bytes of the needle table in its
# 128-bit segment, so one instruction tests up to 16 needles exactly; the
# table cycles the needles to fill 16 bytes and `ld1rqb` repeats it in every
# segment. Kernels:
#   sve1  `whilelt` every vector, no scalar code at any length
#   sve2  two full vectors per iteration, then sve1's loop for the rest
#   sve4  four full vectors per iteration, then sve1's loop for the rest
#   neon  the library's kernel (16 bytes per iteration; scalar below 16;
#         nibble lookups for 5 to 16 needles, verified in scalar above 8)
#   neon4 find_any2 only: 64 bytes per iteration, then `neon` for the rest,
#         to tell an SVE gain from an unrolling gain
#
# It times the kernels alone, with the needle table built once. The library's
# kernel (`src/SIMD/backends/ARM/SVE/byte-search.cr`) combines sve4 and sve2,
# tests the first vector before any other setup and takes the needles in
# general registers: through the public API a table built per call, the setup
# and the dispatch test each cost time this probe cannot see (docs/PLAN.md
# D12 has the A/B results). Spike run: 48229027330.
require "../../../src/SIMD"

module Probe::SVE
  def self.table(needles : Bytes) : StaticArray(UInt8, 16)
    t = StaticArray(UInt8, 16).new(0_u8)
    16.times { |i| t[i] = needles[i % needles.size] }
    t
  end

  @[TargetFeature("+sve2")]
  def self.sve1(hay : Bytes, tbl : Pointer(UInt8)) : Int32?
    ptr = hay.to_unsafe
    n = hay.size.to_i64
    res = 0_i64
    i = 0_i64
    asm("ptrue p2.b
         ld1rqb {z1.b}, p2/z, [$4]
         mov $1, #0
         mov $0, #-1
         whilelt p0.b, $1, $3
         b.none 3f
         1:
         ld1b {z0.b}, p0/z, [$2, $1]
         match p1.b, p0/z, z0.b, z1.b
         b.any 2f
         incb $1
         whilelt p0.b, $1, $3
         b.first 1b
         b 3f
         2:
         brkb p1.b, p0/z, p1.b
         cntp $0, p0, p1.b
         add $0, $0, $1
         3:"
            : "=&r"(res), "=&r"(i)
            : "r"(ptr), "r"(n), "r"(tbl)
            : "z0", "z1", "p0", "p1", "p2", "cc", "memory"
            : "volatile")
    res >= 0 ? res.to_i32 : nil
  end

  @[TargetFeature("+sve2")]
  def self.sve2(hay : Bytes, tbl : Pointer(UInt8)) : Int32?
    ptr = hay.to_unsafe
    n = hay.size.to_i64
    res = 0_i64
    i = 0_i64
    step = 0_i64
    tmp = 0_i64
    asm("ptrue p2.b
         ld1rqb {z1.b}, p2/z, [$6]
         mov $1, #0
         mov $0, #-1
         cntb $2, all, mul #2
         cmp $2, $5
         b.hi 4f
         1:
         add $3, $4, $1
         ld1b {z0.b}, p2/z, [$3]
         ld1b {z2.b}, p2/z, [$3, #1, mul vl]
         match p1.b, p2/z, z0.b, z1.b
         match p3.b, p2/z, z2.b, z1.b
         orrs p4.b, p2/z, p1.b, p3.b
         b.any 5f
         add $1, $1, $2
         add $3, $1, $2
         cmp $3, $5
         b.ls 1b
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
         7:
         mov p0.b, p2.b
         2:
         brkb p1.b, p0/z, p1.b
         cntp $0, p0, p1.b
         add $0, $0, $1
         3:"
            : "=&r"(res), "=&r"(i), "=&r"(step), "=&r"(tmp)
            : "r"(ptr), "r"(n), "r"(tbl)
            : "z0", "z1", "z2", "p0", "p1", "p2", "p3", "p4", "cc", "memory"
            : "volatile")
    res >= 0 ? res.to_i32 : nil
  end

  @[TargetFeature("+sve2")]
  def self.sve4(hay : Bytes, tbl : Pointer(UInt8)) : Int32?
    ptr = hay.to_unsafe
    n = hay.size.to_i64
    res = 0_i64
    i = 0_i64
    step = 0_i64
    tmp = 0_i64
    asm("ptrue p2.b
         ld1rqb {z1.b}, p2/z, [$6]
         mov $1, #0
         mov $0, #-1
         cntb $2, all, mul #4
         cmp $2, $5
         b.hi 4f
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
            : "r"(ptr), "r"(n), "r"(tbl)
            : "z0", "z1", "z2", "z3", "z4", "p0", "p1", "p2", "p3", "p4", "p5", "p6", "p7", "cc", "memory"
            : "volatile")
    res >= 0 ? res.to_i32 : nil
  end

  # 64 bytes per iteration, stopping at the matching 64-byte block or the first
  # unscanned byte, where the 16-byte kernel takes over. Returns the index of
  # the first match, or nil.
  def self.neon4_any2(hay : Bytes, first : UInt8, second : UInt8) : Int32?
    n = hay.size
    i = 0_i64
    if n >= 64
      ptr = hay.to_unsafe
      tmp = 0_i64
      bits = 0_u64
      v1 = first.to_u32
      v2 = second.to_u32
      asm("dup v1.16b, ${5:w}
           dup v2.16b, ${6:w}
           mov $0, #0
           1:
           add $1, $3, $0
           ld1 {v16.16b, v17.16b, v18.16b, v19.16b}, [$1]
           cmeq v20.16b, v16.16b, v1.16b
           cmeq v21.16b, v16.16b, v2.16b
           cmeq v22.16b, v17.16b, v1.16b
           cmeq v23.16b, v17.16b, v2.16b
           cmeq v24.16b, v18.16b, v1.16b
           cmeq v25.16b, v18.16b, v2.16b
           cmeq v26.16b, v19.16b, v1.16b
           cmeq v27.16b, v19.16b, v2.16b
           orr v20.16b, v20.16b, v21.16b
           orr v22.16b, v22.16b, v23.16b
           orr v24.16b, v24.16b, v25.16b
           orr v26.16b, v26.16b, v27.16b
           orr v20.16b, v20.16b, v22.16b
           orr v24.16b, v24.16b, v26.16b
           orr v20.16b, v20.16b, v24.16b
           umaxp v20.16b, v20.16b, v20.16b
           fmov $2, d20
           cbnz $2, 2f
           add $0, $0, #64
           add $1, $0, #64
           cmp $1, $4
           b.ls 1b
           2:"
              : "=&r"(i), "=&r"(tmp), "=&r"(bits)
              : "r"(ptr), "r"(n.to_i64), "r"(v1), "r"(v2)
              : "v1", "v2", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
                "v24", "v25", "v26", "v27", "cc", "memory"
              : "volatile")
      if bits != 0_u64
        r = SIMD::ARM::NEON.find_any2(hay[i, 64], first, second)
        return r ? r + i.to_i32 : nil
      end
      return nil if i == n
    end
    start = n >= 16 ? ::Math.min(i, n.to_i64 - 16).to_i32 : 0
    r = SIMD::ARM::NEON.find_any2(hay[start..], first, second)
    r ? r + start : nil
  end

  def self.bitmap(needles : Bytes) : StaticArray(UInt64, 4)
    bm = StaticArray(UInt64, 4).new(0_u64)
    needles.each { |b| bm[b >> 6] |= 1_u64 << (b & 63) }
    bm
  end

  # The library's NEON route for `needles.size` distinct needles.
  def self.neon(hay : Bytes, needles : Bytes, bm : StaticArray(UInt64, 4)) : Int32?
    case needles.size
    when 2 then SIMD::ARM::NEON.find_any2(hay, needles[0], needles[1])
    when 3 then SIMD::ARM::NEON.find_any3(hay, needles[0], needles[1], needles[2])
    when 4 then SIMD::ARM::NEON.find_any4(hay, needles[0], needles[1], needles[2], needles[3])
    else
      tables = StaticArray(UInt8, 32).new(0_u8)
      lo = tables.to_unsafe
      hi = lo + 16
      if needles.size <= 8
        needles.each_with_index do |b, k|
          lo[b & 0x0F] |= 1_u8 << k
          hi[b >> 4] |= 1_u8 << k
        end
        SIMD.position_or_nil(SIMD::ARM::NEON.nibble_exact_position(hay, lo, bm.to_unsafe))
      else
        needles.each do |b|
          bit = 1_u8 << ((b >> 4) & 7)
          lo[b & 0x0F] |= bit
          hi[b >> 4] |= bit
        end
        SIMD::ARM::NEON.find_any_nibble_verified(hay, lo, hi, bm.to_unsafe)
      end
    end
  end

  NEEDLES = {
     2 => "\"\\",
     3 => "\"\\\n",
     4 => "\"\\\n\r",
     8 => "{}[]:,\"\\",
    12 => "{}[]:,\"\\\n\t\r/",
    16 => "{}[]:,\"\\\n\t\r/<>=;",
  }

  # "text": lowercase letters and spaces; "bytes": any byte but the needles.
  def self.haystack(kind : String, len : Int32, needles : Bytes, rng : Random) : Bytes
    Bytes.new(len) do
      if kind == "text"
        rng.rand(6) == 0 ? 0x20_u8 : (0x61 + rng.rand(26)).to_u8
      else
        b = rng.rand(256).to_u8
        while needles.includes?(b)
          b = rng.rand(256).to_u8
        end
        b
      end
    end
  end

  def self.check : Nil
    rng = Random.new(42)
    failures = 0
    cases = 0
    NEEDLES.each do |count, set|
      needles = set.to_slice
      tbl = table(needles)
      bm = bitmap(needles)
      (0..300).each do |len|
        {"text", "bytes"}.each do |kind|
          hay = haystack(kind, len, needles, rng)
          positions = [-1]
          positions += [0, len - 1, len // 2, rng.rand(len)] if len > 0
          positions.each do |pos|
            h = hay.dup
            if pos >= 0
              h[pos] = needles[rng.rand(needles.size)]
              h[pos + rng.rand(len - pos)] = needles[rng.rand(needles.size)] if rng.rand(2) == 0
            end
            want = SIMD::Scalar.find_any_of_bitmap(h, bm)
            got = {
              "sve1" => sve1(h, tbl.to_unsafe), "sve2" => sve2(h, tbl.to_unsafe),
              "sve4" => sve4(h, tbl.to_unsafe), "neon" => neon(h, needles, bm),
            }
            got["neon4"] = neon4_any2(h, needles[0], needles[1]) if count == 2
            got.each do |name, r|
              cases += 1
              next if r == want
              failures += 1
              puts "FAIL #{name} needles=#{count} len=#{len} kind=#{kind} pos=#{pos}: #{r.inspect} != #{want.inspect}" if failures <= 20
            end
          end
        end
      end
    end
    puts "check: #{cases} cases, #{failures} failures"
    exit 1 if failures > 0
  end

  @@sink = 0_i64

  def self.time(calls : Int32, &block : -> Int32?) : Float64
    start = Time.instant
    acc = 0_i64
    calls.times { acc &+= (block.call || -1) }
    @@sink &+= acc
    (Time.instant - start).total_nanoseconds / calls
  end

  def self.bench : Nil
    lengths = [1, 3, 7, 8, 12, 15, 16, 17, 24, 31, 32, 33, 48, 63, 64, 65, 100, 128, 255, 256, 1024, 4096, 65536]
    rounds = 9
    rng = Random.new(7)
    {"text", "bytes"}.each do |kind|
      NEEDLES.each do |count, set|
        needles = set.to_slice
        tbl = table(needles)
        bm = bitmap(needles)
        names = ["neon", "sve1", "sve2", "sve4"]
        names << "neon4" if count == 2
        puts "== #{kind} needles=#{count} (ns per call, median of #{rounds}; ratio to neon)"
        puts "len".rjust(6) + names.map(&.rjust(16)).join
        lengths.each do |len|
          hay = haystack(kind, len, needles, rng)
          calls = (8_000_000 // (len + 32)).clamp(200, 400_000)
          samples = Hash(String, Array(Float64)).new { |h, k| h[k] = [] of Float64 }
          rounds.times do |r|
            names.rotate(r % names.size).each do |name|
              ns = case name
                   when "neon" then time(calls) { neon(hay, needles, bm) }
                   when "sve1" then time(calls) { sve1(hay, tbl.to_unsafe) }
                   when "sve2" then time(calls) { sve2(hay, tbl.to_unsafe) }
                   when "sve4" then time(calls) { sve4(hay, tbl.to_unsafe) }
                   else             time(calls) { neon4_any2(hay, needles[0], needles[1]) }
                   end
              samples[name] << ns
            end
          end
          med = names.map { |nm| s = samples[nm].sort; s[s.size // 2] }
          base = med[0]
          line = len.to_s.rjust(6)
          names.each_with_index do |_, k|
            line += k == 0 ? ("%.1f" % med[k]).rjust(16) : ("%.1f (%.2f)" % {med[k], med[k] / base}).rjust(16)
          end
          puts line
        end
      end
    end
    puts "sink #{@@sink}"
  end
end

{% if flag?(:aarch64) && flag?(:linux) %}
  unless SIMD::CPU.sve2?
    puts "needs SVE2"
    exit 1
  end
  Probe::SVE.check
  Probe::SVE.bench unless ARGV.includes?("check")
{% else %}
  puts "needs Linux on AArch64 with SVE2"
{% end %}
