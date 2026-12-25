require "../src/SIMD/quantization"

# Times `SIMD::Quantization.dot_u8_i8` and `dot_i8_i8` on SME2 against their NEON
# kernels, to set `Auto`'s floor (`DOT_SME2_MIN` in src/SIMD/quantization.cr).
# Requires FEAT_SME2 and Crystal built with LLVM 16 or later.
# The M5 Pro runs used Crystal 1.22.1 with LLVM 23.1.4.
#
#   crystal run --release tools/benchmark-dot-SME2.cr
#
# Per length, ns per call (best of 5 samples) of the library with
# `SIMD::Backend::NEON` while SME2 is masked (`SIMD_DISABLE_FEATURES=sme2`,
# the program re-runs itself), so NEON's kernels (I8MM `usdot` and DotProd
# `sdot` on the Apple M4 and M5), and the ratio of that time to the SME2
# kernel's (`SIMD::Backend::NEON` with SME2 at every nonempty length),
# so above 1 is faster than NEON. Each result is checked against `Scalar`
# first.

module Benchmark::Dot::SME2
  LENGTHS = [1024, 2048, 3072, 4096, 6144, 8192, 12288, 16384, 24576, 32768, 65536,
             262_144, 1 << 20, 4 << 20, 16 << 20, 64 << 20, 10_000, 100_003, 1_000_001]

  def self.time(iters : Int32, & : ->) : Float64
    best = Float64::MAX
    5.times do
      start = Time.instant
      iters.times { yield }
      best = Math.min(best, (Time.instant - start).total_nanoseconds / iters)
    end
    best
  end

  def self.inputs(n : Int32) : {Bytes, Slice(Int8), Slice(Int8)}
    {Bytes.new(n) { |i| (i &* 7 &+ i // 977).to_u8! },
     Slice(Int8).new(n) { |i| (i &* 5 &- 90).to_i8! },
     Slice(Int8).new(n) { |i| (i &* 3 &- 50).to_i8! }}
  end

  # ns per call of both dot products under `backend`, one line per length.
  def self.run(backend : SIMD::Backend) : Array({Float64, Float64})
    sink = 0
    result = LENGTHS.map do |n|
      a, ai, b = inputs(n)
      raise "dot_u8_i8 differs from Scalar at n=#{n}" unless SIMD::Quantization.dot_u8_i8(a, b, backend: backend) == SIMD::Quantization.dot_u8_i8(a, b, backend: SIMD::Backend::Scalar)
      raise "dot_i8_i8 differs from Scalar at n=#{n}" unless SIMD::Quantization.dot_i8_i8(ai, b, backend: backend) == SIMD::Quantization.dot_i8_i8(ai, b, backend: SIMD::Backend::Scalar)
      iters = Math.max(3, 400_000_000 // n)
      {time(iters) { sink &+= SIMD::Quantization.dot_u8_i8(a, b, backend: backend) },
       time(iters) { sink &+= SIMD::Quantization.dot_i8_i8(ai, b, backend: backend) }}
    end
    STDERR.puts sink & 1
    result
  end
end

abort "needs FEAT_SME2" unless SIMD::CPU::HARDWARE_FEATURES.sme2?

if ENV["SIMD_DISABLE_FEATURES"]? == "sme2"
  Benchmark::Dot::SME2.run(SIMD::Backend::NEON).each { |(u, i)| puts "#{u} #{i}" }
  exit
end

neon_out = IO::Memory.new
status = Process.run(Process.executable_path.not_nil!, env: {"SIMD_DISABLE_FEATURES" => "sme2"}, output: neon_out, error: Process::Redirect::Close)
abort "the masked run failed" unless status.success?
neon = neon_out.to_s.lines.map { |line| line.split.map(&.to_f) }
sme2 = Benchmark::Dot::SME2.run(SIMD::Backend::NEON)

puts "| n | KiB | dot_u8_i8 neon, ns | SME2 | dot_i8_i8 neon, ns | SME2 |"
puts "| ---: | ---: | ---: | ---: | ---: | ---: |"
Benchmark::Dot::SME2::LENGTHS.each_with_index do |n, idx|
  puts "| #{n} | #{n // 1024} | #{"%.0f" % neon[idx][0]} | #{"%.2f" % (neon[idx][0] / sme2[idx][0])} | #{"%.0f" % neon[idx][1]} | #{"%.2f" % (neon[idx][1] / sme2[idx][1])} |"
end
