require "../src/SIMD/normalization"

# Times `SIMD::Mathematics.rmsnorm_f32`, `rmsnorm_f64`, `layernorm_f32` and
# `layernorm_f64` (no weight or bias) with `SIMD::Backend::Auto`, to compare
# normalization kernels across commits: build this at each, run the builds
# in turn, and divide.
#
#   crystal build --release tools/benchmark-normalization.cr -o /tmp/bench_norm
#   /tmp/bench_norm
#
# Prints one line per length: the length, then ns per call (best of five
# samples) for each operation in that order. Each result is checked first
# against a Float64 computation of the same values. Set LENS (for example
# "64,4096") to time other lengths.

module Benchmark::Normalization
  LENGTHS = (ENV["LENS"]? || "8,16,31,64,128,256,512,1024,4096,16384,65536,262144").split(",").map(&.to_i)
  SINK    = [0.0]

  def self.time(iters : Int32, & : ->) : Float64
    best = Float64::MAX
    5.times do
      start = Time.instant
      iters.times { yield }
      best = Math.min(best, (Time.instant - start).total_nanoseconds / iters)
    end
    best
  end

  def self.check(name : String, n : Int32, got : Slice, want : Array(Float64), tol : Float64) : Nil
    n.times do |i|
      next if (got[i].to_f64 - want[i]).abs <= tol * Math.max(1.0, want[i].abs)
      raise "#{name} at #{n}, element #{i}: got #{got[i]}, the Float64 result is #{want[i]}"
    end
  end

  def self.run : Nil
    LENGTHS.each do |n|
      s32 = Slice(Float32).new(n) { |i| ((i * 37 % 1001) - 500).to_f32 / 256 }
      s64 = Slice(Float64).new(n) { |i| s32[i].to_f64 }
      d32 = Slice(Float32).new(n)
      d64 = Slice(Float64).new(n)

      sq = 0.0
      sum = 0.0
      n.times { |i| sq += s64[i] * s64[i]; sum += s64[i] }
      rms = Math.sqrt(sq / n + 1e-5)
      mean = sum / n
      var = 0.0
      n.times { |i| var += (s64[i] - mean) ** 2 }
      sd = Math.sqrt(var / n + 1e-5)
      want_rms = Array(Float64).new(n) { |i| s64[i] / rms }
      want_ln = Array(Float64).new(n) { |i| (s64[i] - mean) / sd }

      SIMD::Mathematics.rmsnorm_f32(d32, s32)
      check("rmsnorm_f32", n, d32, want_rms, 1e-5)
      SIMD::Mathematics.rmsnorm_f64(d64, s64)
      check("rmsnorm_f64", n, d64, want_rms, 1e-10)
      SIMD::Mathematics.layernorm_f32(d32, s32)
      check("layernorm_f32", n, d32, want_ln, 1e-5)
      SIMD::Mathematics.layernorm_f64(d64, s64)
      check("layernorm_f64", n, d64, want_ln, 1e-10)

      iters = Math.max(3, 20_000_000 // n)
      times = {
        time(iters) { SIMD::Mathematics.rmsnorm_f32(d32, s32); SINK[0] += d32[0] },
        time(iters) { SIMD::Mathematics.rmsnorm_f64(d64, s64); SINK[0] += d64[0] },
        time(iters) { SIMD::Mathematics.layernorm_f32(d32, s32); SINK[0] += d32[0] },
        time(iters) { SIMD::Mathematics.layernorm_f64(d64, s64); SINK[0] += d64[0] },
      }
      puts "#{n} #{times.join(" ")}"
    end
    STDERR.puts SINK[0]
  end
end

Benchmark::Normalization.run
