require "../src/SIMD/distances"

# Times `SIMD.dot_f32` and `dot_f64` on SME2 against their NEON kernels, to
# set `Auto`'s floors (`DOT_F32_SME2_MIN` and `DOT_F64_SME2_MIN` in
# src/SIMD/distances.cr). Requires FEAT_SME2, FEAT_SME_F64F64 and Crystal
# built with LLVM 16 or later. The M5 Pro runs used Crystal 1.22.1 with LLVM 23.1.4.
#
#   crystal run --release tools/benchmark-floating-point-dot-SME2.cr
#
# Per length in bytes of each input, ns per call (best of 5 samples) of the
# library with `SIMD::Backend::NEON` while SME2 is masked
# (`SIMD_DISABLE_FEATURES=sme2`, the program re-runs itself), so NEON's
# kernels, and the ratio of that time to the SME2 kernel's
# (`SIMD::Backend::NEON` with SME2 at every nonempty length), so above
# 1 is faster than NEON. Each result is checked against a Float64 sum first.

module Benchmark::Float::Dot::SME2
  BYTES = [4096, 8192, 10240, 12288, 13312, 14336, 15360, 16384, 24576, 32768, 65536,
           262_144, 1 << 20, 2 << 20, 4 << 20, 16 << 20, 40_000, 400_012]

  def self.time(iters : Int32, & : ->) : Float64
    best = Float64::MAX
    5.times do
      start = Time.instant
      iters.times { yield }
      best = Math.min(best, (Time.instant - start).total_nanoseconds / iters)
    end
    best
  end

  def self.check(name : String, n : Int32, got : Float64, want : Float64, mass : Float64, tol : Float64) : Nil
    return if (got - want).abs <= tol * Math.max(1.0, mass)
    raise "#{name} at #{n}: got #{got}, the Float64 sum is #{want}"
  end

  # ns per call of both dot products under `backend`, one line per length.
  def self.run(backend : SIMD::Backend) : Array({Float64, Float64})
    sink = 0.0
    result = BYTES.map do |bytes|
      n32 = bytes // 4
      n64 = bytes // 8
      a = Slice(Float32).new(n32) { |i| ((i * 37 % 1001) - 500).to_f32 / 256 }
      b = Slice(Float32).new(n32) { |i| ((i * 53 % 997) - 498).to_f32 / 256 }
      a64 = Slice(Float64).new(n64) { |i| a[i].to_f64 }
      b64 = Slice(Float64).new(n64) { |i| b[i].to_f64 }
      dot32 = mass32 = 0.0
      n32.times do |i|
        product = a[i].to_f64 * b[i].to_f64
        dot32 += product
        mass32 += product.abs
      end
      dot64 = mass64 = 0.0
      n64.times do |i|
        product = a64[i] * b64[i]
        dot64 += product
        mass64 += product.abs
      end
      check("dot_f32", n32, SIMD.dot_f32(a, b, backend: backend).to_f64, dot32, mass32, 1e-4)
      check("dot_f64", n64, SIMD.dot_f64(a64, b64, backend: backend), dot64, mass64, 1e-12)
      iters = Math.max(3, 200_000_000 // bytes)
      {time(iters) { sink += SIMD.dot_f32(a, b, backend: backend) },
       time(iters) { sink += SIMD.dot_f64(a64, b64, backend: backend) }}
    end
    STDERR.puts sink
    result
  end
end

abort "needs FEAT_SME2 and FEAT_SME_F64F64" unless SIMD::CPU::HARDWARE_FEATURES.sme2? && SIMD::CPU::HARDWARE_FEATURES.sme_f64f64?

if ENV["SIMD_DISABLE_FEATURES"]? == "sme2"
  Benchmark::Float::Dot::SME2.run(SIMD::Backend::NEON).each { |(f32, f64)| puts "#{f32} #{f64}" }
  exit
end

neon_out = IO::Memory.new
status = Process.run(Process.executable_path.not_nil!, env: {"SIMD_DISABLE_FEATURES" => "sme2"}, output: neon_out, error: Process::Redirect::Close)
abort "the masked run failed" unless status.success?
neon = neon_out.to_s.lines.map { |line| line.split.map(&.to_f) }
sme2 = Benchmark::Float::Dot::SME2.run(SIMD::Backend::NEON)

puts "| KiB | dot_f32 neon, ns | SME2 | dot_f64 neon, ns | SME2 |"
puts "| ---: | ---: | ---: | ---: | ---: |"
Benchmark::Float::Dot::SME2::BYTES.each_with_index do |bytes, idx|
  kib = bytes % 1024 == 0 ? (bytes // 1024).to_s : "%.1f" % (bytes / 1024)
  puts "| #{kib} | #{"%.0f" % neon[idx][0]} | #{"%.2f" % (neon[idx][0] / sme2[idx][0])} | #{"%.0f" % neon[idx][1]} | #{"%.2f" % (neon[idx][1] / sme2[idx][1])} |"
end
