# Times possible kernels for `SIMD.scatter` that are not in the library, against
# the usual loop, C and the library. Each one checks every index and then
# writes in index order. Prints ns per call as tab-separated text.
#
#   clang -O3 -DNAME=c_base -c tools/benchmark-scatter-candidates.c -o base.o
#   clang -O3 -DNAME=c_wide -march=x86-64-v3 -c tools/benchmark-scatter-candidates.c -o wide.o
#   clang -O3 -DNAME=c_hand -DHAND -march=x86-64-v3 -c tools/benchmark-scatter-candidates.c -o hand.o
#   SCATTER_OBJECTS="$PWD/base.o $PWD/wide.o $PWD/hand.o" crystal build --release tools/benchmark-scatter-candidates.cr
#   ./benchmark-scatter-candidates check && ./benchmark-scatter-candidates
#
# `wide` and `hand` are C for AVX2 on x86-64 and for SVE2 on Arm.
require "../src/SIMD"

{% begin %}
@[Link(ldflags: {{ env("SCATTER_OBJECTS") }})]
lib C
  {% for name in %w(c_base c_wide c_hand) %}
    fun {{name.id}}(dst : UInt32*, src : UInt32*, limit : UInt32, idx : Int32*, n : Int64) : Int32
  {% end %}
end
{% end %}

alias Dst = Slice(UInt32)
alias Idx = Slice(Int32)

{% if flag?(:x86_64) %}
  require "./benchmark-scatter-x86"
{% else %}
  require "./benchmark-scatter-arm"
{% end %}

# The loop `Scalar.scatter` had until now, which moves both pointers and counts
# what is left.
module SIMD::Scalar
  @[AlwaysInline]
  def self.scatter_counted(dst : Slice(UInt32), src : Slice(UInt32), indices : Slice(Int32)) : Nil
    to, from, at = dst.to_unsafe, src.to_unsafe, indices.to_unsafe
    left = indices.size.to_i64
    return scatter(dst, src, indices) if left < 8
    while left > 8
      scatter_block(to, from, at, 8)
      from += 8_i64
      at += 8_i64
      left &-= 8
    end
    from += left &- 8
    at += left &- 8
    scatter_block(to, from, at, 8)
  end
end

# The sides to compare. Each returns false for a bad index and writes nothing.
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
      return false if (n >= {{min}} ? {{check}} : SIMD::Scalar.max_index(idx)) >= dst.size.to_u32!
      n >= {{min}} ? {{copy}} : SIMD::Scalar.scatter(dst, src, idx)
      true
    end
  end

  macro kernel(name)
    Kernels.{{name.id}}(dst.to_unsafe, src.to_unsafe, idx.to_unsafe, n.to_i64)
  end

  ALL      = [] of Side
  FEATURES = SIMD::CPU.features

  side("loop", true) do
    idx.each_with_index { |at, i| dst[at] = src[i] }
    true
  end
  side("plain", true) do
    return false if SIMD::Scalar.max_index(idx) >= dst.size.to_u32!
    SIMD::Scalar.scatter(dst, src, idx)
    true
  end
  side("c", true) { C.c_base(dst, src, dst.size.to_u32!, idx, idx.size.to_i64) != 0 }

  {% if flag?(:x86_64) %}
    AVX2   = FEATURES.avx2?
    AVX512 = SIMD.supported_backends.includes?(SIMD::Backend::AVX512)
    side("c wide", AVX2) { C.c_wide(dst, src, dst.size.to_u32!, idx, idx.size.to_i64) != 0 }
    side("c hand", AVX2) { C.c_hand(dst, src, dst.size.to_u32!, idx, idx.size.to_i64) != 0 }
    pair("avx2 plain", AVX2, 8, Kernels.max_avx2(idx.to_unsafe, n.to_i64), SIMD::Scalar.scatter(dst, src, idx))
    pair("avx2 counted", AVX2, 8, Kernels.max_avx2(idx.to_unsafe, n.to_i64), SIMD::Scalar.scatter_counted(dst, src, idx))
    pair("avx2 single", AVX2, 8, Kernels.max_avx2(idx.to_unsafe, n.to_i64), kernel(copy_single))
    pair("avx2 pairs", AVX2, 8, Kernels.max_avx2(idx.to_unsafe, n.to_i64), kernel(copy_pairs))
    pair("avx2 both", AVX2, 8, Kernels.max_avx2(idx.to_unsafe, n.to_i64), kernel(copy_both_pairs))
    pair("avx2 extract", AVX2, 8, Kernels.max_avx2(idx.to_unsafe, n.to_i64), kernel(copy_extract))
    pair("avx512 scatter", AVX512, 8, Kernels.max_avx2(idx.to_unsafe, n.to_i64), n >= 16 ? kernel(copy_avx512) : kernel(copy_avx512_half))
  {% else %}
    SVE2 = SIMD.supported_backends.includes?(SIMD::Backend::SVE)
    side("c wide", SVE2) { C.c_wide(dst, src, dst.size.to_u32!, idx, idx.size.to_i64) != 0 }
    side("c hand", SVE2) { C.c_hand(dst, src, dst.size.to_u32!, idx, idx.size.to_i64) != 0 }
    pair("neon plain", true, 8, SIMD::ARM::NEON.max_index(idx), SIMD::Scalar.scatter(dst, src, idx))
    pair("neon counted", true, 8, SIMD::ARM::NEON.max_index(idx), SIMD::Scalar.scatter_counted(dst, src, idx))
    pair("neon pairs", true, 8, SIMD::ARM::NEON.max_index(idx), kernel(copy_pairs))
    pair("neon sve", SVE2, 4, SIMD::ARM::NEON.max_index(idx), kernel(copy_sve))
  {% end %}
  side("public", true) do
    SIMD.scatter(dst, src, idx)
    true
  end
end

# Every side at every short length and odd offset, with few and many repeats,
# against a plain ordered loop. Then a bad index in each place.
def check : Nil
  random = Random.new(3)
  ((0..200).to_a + [1000]).each do |n|
    {0, 1, 3}.each do |odd|
      {777, 5}.each do |places|
        src = Dst.new((Bytes.new(n * 4 + 8).to_unsafe + odd).as(UInt32*), n)
        idx = Idx.new((Bytes.new(n * 4 + 8).to_unsafe + odd).as(Int32*), n)
        n.times do |i|
          src[i] = i.to_u32 &* 2_654_435_761_u32
          idx[i] = random.rand(places)
        end
        expected = Dst.new(777 + 32, 7_u32)
        n.times { |i| expected[16 + idx[i]] = src[i] }
        Sides::ALL.each do |side|
          room = Dst.new((Bytes.new(809 * 4 + 8).to_unsafe + odd).as(UInt32*), 809)
          room.fill(7_u32)
          abort "WRONG #{side.name} n=#{n} odd=#{odd} places=#{places}" unless side.run.call(room[16, 777], src, idx) && room == expected
          next if side.name.in?("loop", "public") || odd != 1 || places == 5
          room.fill(7_u32)
          n.times do |i|
            kept = idx[i]
            idx[i] = i.even? ? -1 : 777
            abort "MISSED #{side.name} n=#{n} at=#{i}" if side.run.call(room[16, 777], src, idx) || !room.all?(7_u32)
            idx[i] = kept
          end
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
    dst = Dst.new(elements) { |i| i.to_u32 }
    pool = Idx.new(elements <= 1024 ? 4096 : 1 << 20) { random.rand(elements) }
    {1, 2, 4, 8, 12, 16, 24, 31, 32, 64, 256, 1000, 4096, -31}.each do |n|
      # -31 stands for 1 to 31, in random order.
      counts = Slice(Int32).new(1024) { n > 0 ? n : random.rand(1..31) }
      src = Dst.new(n.abs) { |i| i.to_u32 &* 2_654_435_761_u32 }
      last = pool.size - n.abs
      turn = 0
      place = 0
      repeats = 8
      time = ->(side : Sides::Side) do
        start = Time.instant
        repeats.times do
          count = counts[turn & 1023]
          turn &+= 1
          side.run.call(dst, src[0, count], pool[place, count])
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
