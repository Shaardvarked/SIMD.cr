# Times `SIMD.gather` against the loop most callers would write.
#
#   crystal run --release tools/benchmark-gather.cr
#   LENS=8,1000 SOURCES=1024 crystal run --release tools/benchmark-gather.cr
#
# Prints ns per call, for each source size in elements and number of random
# indices: the loop `dst[i] = src[indices[i]]`, then each backend in
# `SIMD.supported_backends`, then Auto. Scalar is plain Crystal that checks
# every index first, as `gather` promises. The loop checks as it goes, so a bad
# index leaves its output half written, and it accepts negative indices.
require "../src/SIMD"

module Benchmark::Gather
  LENS    = (ENV["LENS"]? || "1,4,8,16,31,64,256,1000,4096").split(',').map(&.to_i)
  SOURCES = (ENV["SOURCES"]? || "1024,32768,262144,16777216").split(',').map(&.to_i)
  POOL    = 1 << 20 # indices a case walks through, so a large source stays out of cache
  BATCHES =      15
  BATCH   = 300_000 # ns

  @[NoInline]
  def self.loop(dst : Slice(UInt32), src : Slice(UInt32), indices : Slice(Int32), backend : SIMD::Backend) : Nil
    indices.each_with_index { |at, i| dst[i] = src[at] }
  end

  @[NoInline]
  def self.gather(dst : Slice(UInt32), src : Slice(UInt32), indices : Slice(Int32), backend : SIMD::Backend) : Nil
    SIMD.gather(dst, src, indices, backend: backend)
  end

  # Auto as a caller writes it, with the backend known when compiling.
  @[NoInline]
  def self.auto(dst : Slice(UInt32), src : Slice(UInt32), indices : Slice(Int32), backend : SIMD::Backend) : Nil
    SIMD.gather(dst, src, indices)
  end

  def self.run : Nil
    random = Random.new(9)
    backends = SIMD.supported_backends
    puts "source n loop #{backends.map(&.to_s.downcase).join(' ')} auto"
    SOURCES.each do |elements|
      source = Slice(UInt32).new(elements) { |i| i.to_u32 &* 2_654_435_761_u32 }
      # A small source keeps its indices in the fastest cache as well.
      pool = Slice(Int32).new(elements <= 1024 ? 4096 : POOL) { random.rand(elements) }
      LENS.each do |n|
        dst = Slice(UInt32).new(n)
        sides = [{->loop(Slice(UInt32), Slice(UInt32), Slice(Int32), SIMD::Backend), SIMD::Backend::Auto}]
        backends.each { |backend| sides << {->gather(Slice(UInt32), Slice(UInt32), Slice(Int32), SIMD::Backend), backend} }
        sides << {->auto(Slice(UInt32), Slice(UInt32), Slice(Int32), SIMD::Backend), SIMD::Backend::Auto}
        times = sides.map { [] of Float64 }
        windows = pool.size // n
        window = 0
        repeats = 8
        time = ->(side : Int32) do
          call, backend = sides[side]
          start = Time.instant
          repeats.times do
            window = window + 1 < windows ? window + 1 : 0
            call.call(dst, source, pool[window * n, n], backend)
          end
          (Time.instant - start).total_nanoseconds
        end
        while time.call(0) < BATCH
          repeats *= 2
        end
        # Alternate the sides, so that a slow moment reaches all of them.
        BATCHES.times { sides.size.times { |side| times[side] << time.call(side) / repeats } }
        puts "#{elements} #{n} #{times.map { |t| t.sort![BATCHES // 2].round(1) }.join(' ')}"
      end
    end
  end
end

Benchmark::Gather.run
