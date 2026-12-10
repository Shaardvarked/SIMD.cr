require "../src/simd/half_float"

# Times `SIMD::FP16.dot_f32`, `FP16.l2_squared_f32`, `BF16.dot_f32` and
# `BF16.l2_squared_f32` with `SIMD::Backend::Auto`, to compare half-float
# reduction kernels across commits: build this at each, run the builds in
# turn, and divide.
#
#   crystal build --release tools/bench_half_float.cr -o /tmp/bench_half_float
#   /tmp/bench_half_float
#
# Prints one line per length: the length, then ns per call (best of seven
# samples) for each operation in that order. Each result is checked first
# against a Float64 computation of the same values. Set LENS (for example
# "64,4096") to time other lengths.

module HalfFloatBench
  LENGTHS = (ENV["LENS"]? || "8,16,31,64,96,128,192,256,512,1024,4096,16384,65536").split(",").map(&.to_i)
  SINK    = [0.0_f32]

  def self.time(iters : Int32, & : ->) : Float64
    best = Float64::MAX
    7.times do
      start = Time.instant
      iters.times { yield }
      best = Math.min(best, (Time.instant - start).total_nanoseconds / iters)
    end
    best
  end

  def self.check(name : String, n : Int32, got : Float32, want : Float64) : Nil
    return if (got.to_f64 - want).abs <= 1e-4 * Math.max(1.0, want.abs)
    raise "#{name} at #{n}: got #{got}, the Float64 result is #{want}"
  end

  def self.run : Nil
    LENGTHS.each do |n|
      fa = Slice(Float32).new(n) { |i| (((i * 37 + 11) % 211) - 105).to_f32 / 64 }
      fb = Slice(Float32).new(n) { |i| (((i * 53 + 7) % 199) - 99).to_f32 / 64 }
      ha = Slice(UInt16).new(n)
      hb = Slice(UInt16).new(n)
      ba = Slice(UInt16).new(n)
      bb = Slice(UInt16).new(n)
      SIMD::FP16.from_f32(ha, fa)
      SIMD::FP16.from_f32(hb, fb)
      SIMD::BF16.from_f32(ba, fa)
      SIMD::BF16.from_f32(bb, fb)

      {ha, hb, ba, bb}.each_with_index do |h, k|
        n.times do |i|
          v = k < 2 ? SIMD::FP16.to_f32_scalar(h[i]) : SIMD::BF16.to_f32_scalar(h[i])
          raise "input #{k} at #{i} does not round-trip" unless v == (k.even? ? fa[i] : fb[i])
        end
      end
      dot = 0.0
      l2 = 0.0
      n.times do |i|
        dot += fa[i].to_f64 * fb[i].to_f64
        l2 += (fa[i].to_f64 - fb[i].to_f64) ** 2
      end
      check("FP16.dot_f32", n, SIMD::FP16.dot_f32(ha, hb), dot)
      check("FP16.l2_squared_f32", n, SIMD::FP16.l2_squared_f32(ha, hb), l2)
      check("BF16.dot_f32", n, SIMD::BF16.dot_f32(ba, bb), dot)
      check("BF16.l2_squared_f32", n, SIMD::BF16.l2_squared_f32(ba, bb), l2)

      iters = Math.max(3, 20_000_000 // n)
      times = {
        time(iters) { SINK[0] += SIMD::FP16.dot_f32(ha, hb) },
        time(iters) { SINK[0] += SIMD::FP16.l2_squared_f32(ha, hb) },
        time(iters) { SINK[0] += SIMD::BF16.dot_f32(ba, bb) },
        time(iters) { SINK[0] += SIMD::BF16.l2_squared_f32(ba, bb) },
      }
      puts "#{n} #{times.map(&.round(2)).join(" ")}"
    end
    STDERR.puts SINK[0]
  end
end

HalfFloatBench.run
