# Times possible kernels for `SIMD.gather` that are not in the library, against
# the usual loop, C and the kernels that are. Each one checks every index and
# then copies. Prints ns per call as tab-separated text.
#
#   clang -O3 -DNAME=c_base -c tools/benchmark-gather-candidates.c -o base.o
#   clang -O3 -DNAME=c_wide -march=x86-64-v3 -c tools/benchmark-gather-candidates.c -o wide.o
#   GATHER_OBJECTS="$PWD/base.o $PWD/wide.o" crystal build --release tools/benchmark-gather-candidates.cr
#   ./benchmark-gather-candidates check && ./benchmark-gather-candidates
#
# `wide` is C for AVX2 on x86-64 and for SVE2 on Arm.
require "../src/SIMD"

{% begin %}
@[Link(ldflags: {{ env("GATHER_OBJECTS") }})]
lib C
  fun c_base(dst : UInt32*, src : UInt32*, limit : UInt32, idx : Int32*, n : Int64) : Int32
  fun c_wide(dst : UInt32*, src : UInt32*, limit : UInt32, idx : Int32*, n : Int64) : Int32
end
{% end %}

alias Dst = Slice(UInt32)
alias Idx = Slice(Int32)

{% if flag?(:x86_64) %}
  require "./benchmark-gather-x86"
{% else %}
  require "./benchmark-gather-arm"
{% end %}

# The sides to compare. Each returns false for a bad index and copies nothing.
module Sides
  record Side, name : String, run : Proc(Dst, Dst, Idx, Bool)

  macro side(name, available, &block)
    if {{available}}
      ALL << Side.new({{name}}, ->{{name.gsub(/[^a-z0-9]/, "_").id}}(Dst, Dst, Idx))
    end

    @[NoInline]
    def self.{{name.gsub(/[^a-z0-9]/, "_").id}}(dst : Dst, src : Dst, idx : Idx) : Bool
      {{block.body}}
    end
  end

  # `check` and `copy` from `min` indices, plain Crystal below.
  macro pair(name, available, min, check, copy)
    side({{name}}, {{available}}) do
      n = idx.size
      return false if (n >= {{min}} ? {{check}} : SIMD::Scalar.max_index(idx)) >= src.size.to_u32!
      n >= {{min}} ? {{copy}} : SIMD::Scalar.gather(dst, src, idx)
      true
    end
  end

  macro kernel(name)
    Kernels.{{name.id}}(dst.to_unsafe, src.to_unsafe, idx.to_unsafe, n.to_i64)
  end

  ALL      = [] of Side
  FEATURES = SIMD::CPU.features

  side("loop", true) do
    idx.each_with_index { |at, i| dst[i] = src[at] }
    true
  end
  side("plain", true) do
    return false if SIMD::Scalar.max_index(idx) >= src.size.to_u32!
    SIMD::Scalar.gather(dst, src, idx)
    true
  end
  side("c", true) { C.c_base(dst, src, src.size.to_u32!, idx, idx.size.to_i64) != 0 }

  {% if flag?(:x86_64) %}
    AVX2   = FEATURES.avx2?
    AVX512 = SIMD.supported_backends.includes?(SIMD::Backend::AVX512)
    side("c wide", AVX2) { C.c_wide(dst, src, src.size.to_u32!, idx, idx.size.to_i64) != 0 }
    pair("avx2 plain", AVX2, 8, Kernels.max_avx2(idx.to_unsafe, n.to_i64), SIMD::Scalar.gather(dst, src, idx))
    pair("avx2 pairs", AVX2, 8, Kernels.max_avx2(idx.to_unsafe, n.to_i64), kernel(copy_pairs))
    pair("avx2 insert", AVX2, 8, Kernels.max_avx2(idx.to_unsafe, n.to_i64), kernel(copy_insert))
    pair("avx2 gather", AVX2, 8, Kernels.max_avx2(idx.to_unsafe, n.to_i64), kernel(copy_avx2_gather))
    pair("avx512 plain", AVX512, 16, Kernels.max_avx512(idx.to_unsafe, n.to_i64), SIMD::Scalar.gather(dst, src, idx))
    side("avx512 gather", AVX512) do
      n = idx.size.to_i64
      return true if n == 0
      max = n > 16 ? Kernels.max_avx512(idx.to_unsafe, n) : Kernels.max_avx512_short(idx.to_unsafe, n)
      return false if max >= src.size.to_u32!
      n > 16 ? kernel(copy_avx512_gather) : kernel(copy_avx512_short)
      true
    end
  {% else %}
    SVE2 = SIMD.supported_backends.includes?(SIMD::Backend::SVE)
    side("c wide", SVE2) { C.c_wide(dst, src, src.size.to_u32!, idx, idx.size.to_i64) != 0 }
    side("neon", true) do
      return false if SIMD::ARM::NEON.max_index(idx) >= src.size.to_u32!
      SIMD::ARM::NEON.gather(dst, src, idx)
      true
    end
    side("neon plain", true) do
      return false if SIMD::ARM::NEON.max_index(idx) >= src.size.to_u32!
      SIMD::Scalar.gather(dst, src, idx)
      true
    end
    pair("neon sve", SVE2, 4, SIMD::ARM::NEON.max_index(idx), kernel(copy_sve))
    pair("neon sve two", SVE2, 4, SIMD::ARM::NEON.max_index(idx), kernel(copy_sve_two))
    pair("sve", SVE2, 1, Kernels.max_sve(idx.to_unsafe, n.to_i64), kernel(copy_sve))
  {% end %}
  side("public", true) do
    SIMD.gather(dst, src, idx)
    true
  end
end

# Every side at every short length and odd offset, then a bad index in each place.
def check : Nil
  random = Random.new(3)
  src = Dst.new(777) { |i| i.to_u32 &* 2_654_435_761_u32 }
  ((0..200).to_a + [1000]).each do |n|
    {0, 1, 3}.each do |odd|
      idx = Idx.new((Bytes.new(n * 4 + 8).to_unsafe + odd).as(Int32*), n)
      n.times { |i| idx[i] = random.rand(777) }
      Sides::ALL.each do |side|
        room = Dst.new((Bytes.new(n * 4 + 136).to_unsafe + odd).as(UInt32*), n + 32)
        room.fill(7_u32)
        good = side.run.call(room[16, n], src, idx)
        good &&= (0...n).all? { |i| room[16 + i] == src[idx[i]] }
        abort "WRONG #{side.name} n=#{n} odd=#{odd}" unless good && room[0, 16].all?(7_u32) && room[16 + n, 16].all?(7_u32)
        next if side.name.in?("loop", "public") || odd != 1
        n.times do |i|
          kept = idx[i]
          idx[i] = i.even? ? -1 : 777
          room.fill(7_u32)
          abort "MISSED #{side.name} n=#{n} at=#{i}" if side.run.call(room[16, n], src, idx) || !room.all?(7_u32)
          idx[i] = kept
        end
      end
    end
  end
  puts "check passed: #{Sides::ALL.map(&.name).join(", ")}"
end

def time_all : Nil
  random = Random.new(9)
  puts "source\tcount\t#{Sides::ALL.map(&.name).join('\t')}"
  {1024, 16_384, 262_144, 16_777_216}.each do |elements|
    src = Dst.new(elements) { |i| i.to_u32 &* 2_654_435_761_u32 }
    pool = Idx.new(elements <= 1024 ? 4096 : 1 << 20) { random.rand(elements) }
    {1, 2, 4, 8, 12, 16, 24, 31, 32, 64, 256, 1000, 4096, -31}.each do |n|
      # -31 stands for 1 to 31, in random order.
      counts = Slice(Int32).new(1024) { n > 0 ? n : random.rand(1..31) }
      dst = Dst.new(n.abs)
      last = pool.size - n.abs
      turn = 0
      place = 0
      repeats = 8
      time = ->(side : Sides::Side) do
        start = Time.instant
        repeats.times do
          count = counts[turn & 1023]
          turn &+= 1
          side.run.call(dst[0, count], src, pool[place, count])
          place += count
          place = 0 if place > last
        end
        (Time.instant - start).total_nanoseconds
      end
      while time.call(Sides::ALL[0]) < 100_000
        repeats *= 2
      end
      times = Sides::ALL.map { [] of Float64 }
      # Alternate the sides, so that a slow moment reaches all of them.
      15.times { Sides::ALL.each_with_index { |side, i| times[i] << time.call(side) / repeats } }
      puts "#{elements}\t#{n}\t#{times.map { |t| t.sort![7].round(2) }.join('\t')}"
    end
  end
end

ARGV[0]? == "check" ? check : time_all
