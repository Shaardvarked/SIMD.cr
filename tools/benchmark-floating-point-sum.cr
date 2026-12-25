# Times `SIMD.sum` on Float32 and Float64 at each backend this CPU supports,
# the compiler's `sum_float` and Crystal's left-to-right `Slice#sum`.
# Check both fixed-order implementations against Scalar, bit for bit.
#
#   crystal run --release tools/benchmark-floating-point-sum.cr
#   LENS=16,1024,65536 crystal run --release tools/benchmark-floating-point-sum.cr
#
# Prints, per type and length, ns per call: `Slice#sum`, then each backend in
# `SIMD.supported_backends` order, then Auto and generated `sum_float`.
require "../src/SIMD"
require "../src/SIMD/compiler"

module Benchmark::Float::Sum
  LENS    = (ENV["LENS"]? || "8,16,32,64,128,256,1024,4096,16384,65536,262144").split(',').map(&.to_i)
  BUDGET  = 4_000_000 # elements per timed batch
  BATCHES =         7

  {% for type in [Float32, Float64] %}
    SIMD::Kernel::Compiler.compile_family :generated, params: {input: Slice({{type}})}, element_type: {{type}} do
      sum_float(load(:input))
    end
  {% end %}

  @@sink = 0.0

  def self.time(n : Int32, & : -> Float64) : Float64
    reps = Math.max(BUDGET // Math.max(n, 1), 32)
    @@sink += yield
    samples = Array(Float64).new(BATCHES) do
      start = Time.instant
      reps.times { @@sink += yield }
      (Time.instant - start).total_nanoseconds / reps
    end
    samples.sort[BATCHES // 2]
  end

  def self.same?(a : Float32, b : Float32) : Bool
    a.unsafe_as(UInt32) == b.unsafe_as(UInt32)
  end

  def self.same?(a : Float64, b : Float64) : Bool
    a.unsafe_as(UInt64) == b.unsafe_as(UInt64)
  end

  def self.run(type : T.class) : Nil forall T
    backends = SIMD.supported_backends
    puts "#{T} n slice_sum #{backends.map(&.to_s.downcase).join(' ')} auto generated"
    LENS.each do |n|
      x = Slice(T).new(n) { |i| T.new(((i &* 37 &+ 11) % 1000) - 500) / T.new(64) }
      want = SIMD.sum(x, backend: SIMD::Backend::Scalar)
      (backends + [SIMD::Backend::Auto]).each do |b|
        abort "#{T} n=#{n}: #{b} disagrees with Scalar" unless same?(SIMD.sum(x, backend: b), want)
      end
      abort "#{T} n=#{n}: sum_float disagrees with Scalar" unless same?(generated(x), want)
      row = [time(n) { x.sum.to_f64 }]
      backends.each { |b| row << time(n) { SIMD.sum(x, backend: b).to_f64 } }
      row << time(n) { SIMD.sum(x).to_f64 }
      row << time(n) { generated(x).to_f64 }
      puts "#{T} #{n} #{row.map { |v| v.round(1) }.join(' ')}"
    end
  end
end

Benchmark::Float::Sum.run(Float32)
Benchmark::Float::Sum.run(Float64)
