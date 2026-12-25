# Times `SIMD.gather` or `SIMD.scatter` against the loop most callers would write.
#
#   crystal run --release tools/benchmark-indexed-access.cr
#   OPERATION=scatter crystal run --release tools/benchmark-indexed-access.cr
#   LENS=8,1000 INDEXED=1024 crystal run --release tools/benchmark-indexed-access.cr
#
# Prints ns per call, for each size in elements of the indexed slice and number
# of random indices: the loop `dst[i] = src[indices[i]]` or
# `dst[indices[i]] = src[i]`, then each backend in `SIMD.supported_backends`,
# then Auto. Scalar is plain Crystal that checks every index first, as both
# operations promise. The loop checks as it goes, so a bad index leaves its
# output half written, and it accepts negative indices.
require "../src/SIMD"

module Benchmark::IndexedAccess
  OPERATION = ENV["OPERATION"]? || "gather"
  LENS      = (ENV["LENS"]? || "1,4,8,16,31,64,256,1000,4096").split(',').map(&.to_i)
  INDEXED   = (ENV["INDEXED"]? || "1024,32768,262144,16777216").split(',').map(&.to_i)
  POOL      = 1 << 20 # indices a case walks through, so a large slice stays out of cache
  BATCHES   =      15
  BATCH     = 300_000 # ns

  # `values` has one element per index. `indexed` is the source of a gather and
  # the destination of a scatter.
  alias Call = Proc(Slice(UInt32), Slice(UInt32), Slice(Int32), SIMD::Backend, Nil)

  @[NoInline]
  def self.gather_loop(values : Slice(UInt32), indexed : Slice(UInt32), indices : Slice(Int32), backend : SIMD::Backend) : Nil
    indices.each_with_index { |at, i| values[i] = indexed[at] }
  end

  @[NoInline]
  def self.scatter_loop(values : Slice(UInt32), indexed : Slice(UInt32), indices : Slice(Int32), backend : SIMD::Backend) : Nil
    indices.each_with_index { |at, i| indexed[at] = values[i] }
  end

  # `auto` is the call as a caller writes it, with the backend known when
  # compiling.
  {% for operation, slices in {gather: %w(values indexed), scatter: %w(indexed values)} %}
    @[NoInline]
    def self.{{operation.id}}(values : Slice(UInt32), indexed : Slice(UInt32), indices : Slice(Int32), backend : SIMD::Backend) : Nil
      SIMD.{{operation.id}}({{slices[0].id}}, {{slices[1].id}}, indices, backend: backend)
    end

    @[NoInline]
    def self.{{operation.id}}_auto(values : Slice(UInt32), indexed : Slice(UInt32), indices : Slice(Int32), backend : SIMD::Backend) : Nil
      SIMD.{{operation.id}}({{slices[0].id}}, {{slices[1].id}}, indices)
    end
  {% end %}

  def self.calls : {Call, Call, Call}
    case OPERATION
    when "gather"  then {Call.new { |v, x, i, b| gather_loop(v, x, i, b) }, Call.new { |v, x, i, b| gather(v, x, i, b) }, Call.new { |v, x, i, b| gather_auto(v, x, i, b) }}
    when "scatter" then {Call.new { |v, x, i, b| scatter_loop(v, x, i, b) }, Call.new { |v, x, i, b| scatter(v, x, i, b) }, Call.new { |v, x, i, b| scatter_auto(v, x, i, b) }}
    else                abort "OPERATION must be gather or scatter"
    end
  end

  def self.run : Nil
    random = Random.new(9)
    backends = SIMD.supported_backends
    plain, explicit, auto = calls
    puts "#{OPERATION} n loop #{backends.map(&.to_s.downcase).join(' ')} auto"
    INDEXED.each do |elements|
      indexed = Slice(UInt32).new(elements) { |i| i.to_u32 &* 2_654_435_761_u32 }
      # A small slice keeps its indices in the fastest cache as well.
      pool = Slice(Int32).new(elements <= 1024 ? 4096 : POOL) { random.rand(elements) }
      LENS.each do |n|
        values = Slice(UInt32).new(n) { |i| i.to_u32 }
        sides = [{plain, SIMD::Backend::Auto}]
        backends.each { |backend| sides << {explicit, backend} }
        sides << {auto, SIMD::Backend::Auto}
        times = sides.map { [] of Float64 }
        windows = pool.size // n
        window = 0
        repeats = 8
        time = ->(side : Int32) do
          call, backend = sides[side]
          start = Time.instant
          repeats.times do
            window = window + 1 < windows ? window + 1 : 0
            call.call(values, indexed, pool[window * n, n], backend)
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

Benchmark::IndexedAccess.run
