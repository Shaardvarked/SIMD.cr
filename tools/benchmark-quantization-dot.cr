require "../src/SIMD/quantization"

# Times `SIMD::Quantization.dot_u8_i8` and `dot_i8_i8`, to compare byte dot kernels
# across commits: build this at each, run the builds in turn, and divide.
#
#   crystal build --release tools/benchmark-quantization-dot.cr -o /tmp/bench_quant_dot
#   /tmp/bench_quant_dot
#
# Prints one line per length: the length, then ns per call (best of five
# samples) for `dot_u8_i8` and `dot_i8_i8`, each checked first against a
# scalar loop. Set LENS (for example "64,4096") to time other lengths and
# BACKEND (for example "AVX2", which runs AVX-VNNI on a CPU that has it) to
# time an explicit backend instead of `Auto`.

module Benchmark::Quantization::Dot
  LENGTHS = (ENV["LENS"]? || "64,128,256,512,768,1024,2048,4096,8192,16384,65536,262144").split(",").map(&.to_i)
  BACKEND = SIMD::Backend.parse(ENV["BACKEND"]? || "Auto")
  SINK    = [0_i64]

  def self.time(iters : Int32, & : ->) : Float64
    best = Float64::MAX
    5.times do
      start = Time.instant
      iters.times { yield }
      best = Math.min(best, (Time.instant - start).total_nanoseconds / iters)
    end
    best
  end

  def self.run : Nil
    LENGTHS.each do |n|
      a = Slice(UInt8).new(n) { |i| ((i * 37 + 11) % 256).to_u8 }
      s = Slice(Int8).new(n) { |i| ((i * 53 + 7) % 256).to_i8! }
      b = Slice(Int8).new(n) { |i| ((i * 29 + 3) % 256).to_i8! }
      want_u = 0_i32
      want_s = 0_i32
      n.times do |i|
        want_u = want_u &+ a[i].to_i32 &* b[i].to_i32
        want_s = want_s &+ s[i].to_i32 &* b[i].to_i32
      end
      got_u = SIMD::Quantization.dot_u8_i8(a, b, backend: BACKEND)
      raise "dot_u8_i8 at #{n}: got #{got_u}, the scalar loop gave #{want_u}" unless got_u == want_u
      got_s = SIMD::Quantization.dot_i8_i8(s, b, backend: BACKEND)
      raise "dot_i8_i8 at #{n}: got #{got_s}, the scalar loop gave #{want_s}" unless got_s == want_s

      iters = Math.max(3, 50_000_000 // n)
      tu = time(iters) { SINK[0] &+= SIMD::Quantization.dot_u8_i8(a, b, backend: BACKEND) }
      ts = time(iters) { SINK[0] &+= SIMD::Quantization.dot_i8_i8(s, b, backend: BACKEND) }
      puts "#{n} #{tu} #{ts}"
    end
    STDERR.puts SINK[0]
  end
end

Benchmark::Quantization::Dot.run
