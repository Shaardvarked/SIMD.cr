require "../src/SIMD/algebra/linear"

# Times `SIMD::Algebra::Linear.gemv_f32` and `gemv_f64` (`y = A * x`, row-major A of
# m x k) with `SIMD::Backend::Auto`, to compare gemv kernels across commits:
# build this at each, run the builds in turn, and divide.
#
#   crystal build --release tools/benchmark-GEMV-floating-point.cr -o /tmp/bench_gemv
#   /tmp/bench_gemv
#
# Prints one line per shape: m, k, then ns per call (best of five samples)
# for gemv_f32 and gemv_f64. Each result is checked first against a Float64
# sum of the same products. Set SHAPES (for example "4x256,1024x1024") to
# time other shapes.

module Benchmark::GEMV::Float
  SHAPES = (ENV["SHAPES"]? || "1x16,1x1024,3x96,3x4096,4x16,4x64,4x96,4x256,4x1024,16x16,64x64,64x128,64x512,256x256,256x1024,1024x1024,1024x4096,4096x4096")
    .split(",").map { |s| m, k = s.split("x"); {m.to_i, k.to_i} }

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

  # Rounding error grows with the sum of the products' magnitudes, not with
  # the result, which can cancel to near zero.
  def self.check(name : String, m : Int32, k : Int32, y : Slice, a : Slice, x : Slice, tol : Float64) : Nil
    m.times do |i|
      want = mass = 0.0
      k.times do |j|
        p = a[i * k + j].to_f64 * x[j].to_f64
        want += p
        mass += p.abs
      end
      next if (y[i].to_f64 - want).abs <= tol * Math.max(1.0, mass)
      raise "#{name} #{m}x#{k} row #{i}: got #{y[i]}, the Float64 sum is #{want}"
    end
  end

  def self.run : Nil
    SHAPES.each do |(m, k)|
      a = Slice(Float32).new(m * k) { |i| ((i * 37 % 1001) - 500).to_f32 / 256 }
      x = Slice(Float32).new(k) { |i| ((i * 53 % 997) - 498).to_f32 / 256 }
      a64 = Slice(Float64).new(m * k) { |i| a[i].to_f64 }
      x64 = Slice(Float64).new(k) { |i| x[i].to_f64 }
      y = Slice(Float32).new(m)
      y64 = Slice(Float64).new(m)

      SIMD::Algebra::Linear.gemv_f32(y, a, x, m, k)
      check("gemv_f32", m, k, y, a, x, 1e-4)
      SIMD::Algebra::Linear.gemv_f64(y64, a64, x64, m, k)
      check("gemv_f64", m, k, y64, a64, x64, 1e-12)

      iters = Math.max(3, (50_000_000_i64 // (m.to_i64 * k)).to_i32)
      t32 = time(iters) { SIMD::Algebra::Linear.gemv_f32(y, a, x, m, k); SINK[0] += y[0] }
      t64 = time(iters) { SIMD::Algebra::Linear.gemv_f64(y64, a64, x64, m, k); SINK[0] += y64[0] }
      puts "#{m} #{k} #{t32} #{t64}"
    end
    STDERR.puts SINK[0]
  end
end

Benchmark::GEMV::Float.run
