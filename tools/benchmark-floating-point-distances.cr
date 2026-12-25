require "../src/SIMD/distances"

# Times `SIMD.dot_f32`, `l2_squared_f32`, `dot_f64`, `l2_squared_f64`,
# `cosine_similarity_f32` and `cosine_similarity_f64` at lengths from 8 to
# 4 Mi elements, to compare float distance kernels across commits: build
# this at each, run the builds in turn, and divide.
#
#   crystal build --release tools/benchmark-floating-point-distances.cr -o /tmp/bench_fd
#   /tmp/bench_fd
#
# On SME2 hosts, run with SIMD_DISABLE_FEATURES=sme2 to measure NEON
# dot products at lengths where Auto would otherwise select SME2.
#
# Prints one line per length: the length, then ns per call (best of 5
# samples) for each operation in that order, with `SIMD::Backend::Auto`.
# Each result is checked first against a Float64 sum of the same values: at
# 1 Mi elements `Scalar`'s sequential Float32 sum was already 5e-4 off.

module Benchmark::Float::Distances
  LENGTHS = [8, 31, 32, 100, 256, 1024, 4096, 16384, 65536, 262_144, 1 << 20, 4 << 20]

  SINK = [0.0]

  def self.time(iters : Int32, & : ->) : Float64
    best = Float64::MAX
    5.times do
      start = Time.instant
      iters.times { yield }
      best = Math.min(best, (Time.instant - start).total_nanoseconds / iters)
    end
    best
  end

  # `mass` is the sum of the terms' magnitudes; rounding error grows with it,
  # not with the result, which can cancel to near zero.
  def self.check(name : String, n : Int32, got : Float64, want : Float64, mass : Float64, tol : Float64) : Nil
    return if (got - want).abs <= tol * Math.max(1.0, mass)
    raise "#{name} at #{n}: got #{got}, the Float64 sum is #{want}"
  end

  def self.run : Nil
    LENGTHS.each do |n|
      a = Slice(Float32).new(n) { |i| ((i * 37 % 1001) - 500).to_f32 / 256 }
      b = Slice(Float32).new(n) { |i| ((i * 53 % 997) - 498).to_f32 / 256 }
      a64 = Slice(Float64).new(n) { |i| a[i].to_f64 }
      b64 = Slice(Float64).new(n) { |i| b[i].to_f64 }

      dot = dot_mass = 0.0
      n.times do |i|
        dot += a64[i] * b64[i]
        dot_mass += (a64[i] * b64[i]).abs
      end
      l2 = SIMD.l2_squared_f64(a64, b64, backend: SIMD::Backend::Scalar)
      cos = SIMD.cosine_similarity_f64(a64, b64, backend: SIMD::Backend::Scalar)
      check("dot_f32", n, SIMD.dot_f32(a, b).to_f64, dot, dot_mass, 1e-3)
      check("l2_squared_f32", n, SIMD.l2_squared_f32(a, b).to_f64, l2, l2, 1e-3)
      check("dot_f64", n, SIMD.dot_f64(a64, b64), dot, dot_mass, 1e-12)
      check("l2_squared_f64", n, SIMD.l2_squared_f64(a64, b64), l2, l2, 1e-12)
      check("cosine_similarity_f32", n, SIMD.cosine_similarity_f32(a, b), cos, 1.0, 1e-9)
      check("cosine_similarity_f64", n, SIMD.cosine_similarity_f64(a64, b64), cos, 1.0, 1e-9)

      iters = Math.max(3, 50_000_000 // n)
      times = {
        time(iters) { SINK[0] += SIMD.dot_f32(a, b) },
        time(iters) { SINK[0] += SIMD.l2_squared_f32(a, b) },
        time(iters) { SINK[0] += SIMD.dot_f64(a64, b64) },
        time(iters) { SINK[0] += SIMD.l2_squared_f64(a64, b64) },
        time(iters) { SINK[0] += SIMD.cosine_similarity_f32(a, b) },
        time(iters) { SINK[0] += SIMD.cosine_similarity_f64(a64, b64) },
      }
      puts "#{n} #{times.join(" ")}"
    end
    STDERR.puts SINK[0]
  end
end

Benchmark::Float::Distances.run
