require "../src/SIMD/quantization"

# Times `SIMD::Quantization.gemv_u8_i8_i32` on SME2 against its NEON kernels, to set
# `Auto`'s SME2 rule and layout switch (`gemv_sme2_auto?` and
# `GEMV_SME2_FOUR_VECTORS_K` in src/SIMD/quantization.cr).
# Requires FEAT_SME2 and Crystal built with LLVM 16 or later.
# The M5 Pro runs used Crystal 1.22.1 with LLVM 23.1.4.
#
#   crystal run --release tools/benchmark-GEMV-SME2.cr
#
# Per shape, ns per call (best of 5 samples) for:
# - `neon`: the library with `SIMD::Backend::NEON` while SME2 is masked
#   (`SIMD_DISABLE_FEATURES=sme2`, the program re-runs itself), so the NEON
#   set alone (I8MM on the Apple M4 and M5);
# - `rows` and `vectors`: the two SME2 kernels called directly, on the rows
#   their whole passes cover (blank when m is under one pass), so the
#   columns compare the layouts on the same rows;
# - `auto`: the library with `Auto`, which uses NEON alone or SME2 for
#   whole passes and NEON for remaining rows.
# Ratios are `neon` over the column, so above 1 is faster than NEON; `rows`
# and `vectors` scale `neon` by the rows they cover. Both processes set
# the endpoints of A and x to 255 and -128 respectively and check each
# result against `Scalar` before timing.

module Benchmark::GEMV::SME2
  def self.inputs_and_reference(m : Int32, k : Int32) : {Bytes, Slice(Int8), Slice(Int32)}
    a = Bytes.new(m * k) { |i| (i &* 7 &+ i // 977).to_u8! }
    a[0] = a[m * k - 1] = 255_u8
    x = Slice(Int8).new(k) { |i| (i &* 3 &- 50).to_i8! }
    x[0] = x[k - 1] = -128_i8
    want = Slice(Int32).new(m)
    SIMD::Quantization.gemv_u8_i8_i32(want, a, x, m, k, backend: SIMD::Backend::Scalar)
    {a, x, want}
  end

  def self.time(iters : Int32, & : ->) : Float64
    best = Float64::MAX
    5.times do
      start = Time.instant
      iters.times { yield }
      best = Math.min(best, (Time.instant - start).total_nanoseconds / iters)
    end
    best
  end

  def self.kernel(four_vectors : Bool, y : Slice(Int32), a : Bytes, x : Slice(Int8), m : Int32, k : Int32) : Int32
    vl = SIMD::CPU.sme_vector_bytes
    rows = four_vectors ? vl // 4 : vl
    step = four_vectors ? vl * 4 : vl
    passes = m // rows
    return 0 if passes == 0
    params = StaticArray(UInt64, 6).new(0_u64)
    params[0] = y.to_unsafe.address
    params[1] = a.to_unsafe.address
    params[2] = x.to_unsafe.address
    params[3] = passes.to_u64
    params[4] = k.to_u64
    params[5] = ((k.to_i64 + step - 1) // step).to_u64
    if four_vectors
      SIMD::ARM::SME::Quantization.gemv_four_vectors(params.to_unsafe)
    else
      SIMD::ARM::SME::Quantization.gemv_four_rows(params.to_unsafe)
    end
    passes * rows
  end

  # A grid of m and k up to 16 MiB of A, then shapes off the powers of two.
  SHAPES = [16, 32, 64, 128, 256, 1024, 4096].flat_map do |m|
    [32, 64, 128, 256, 512, 1024, 2048, 4096].compact_map { |k| {m, k} if m * k <= 16 << 20 }
  end + [{16384, 1024}, {65536, 256}, {48, 1024}, {96, 512}, {100, 1000}, {300, 300}, {1000, 1500}, {200, 3000}]
end

abort "needs FEAT_SME2" unless SIMD::CPU::HARDWARE_FEATURES.sme2?

if ENV["SIMD_DISABLE_FEATURES"]? == "sme2"
  # The child: NEON's times, one line per shape.
  Benchmark::GEMV::SME2::SHAPES.each do |(m, k)|
    a, x, want = Benchmark::GEMV::SME2.inputs_and_reference(m, k)
    y = Slice(Int32).new(m)
    SIMD::Quantization.gemv_u8_i8_i32(y, a, x, m, k, backend: SIMD::Backend::NEON)
    raise "neon differs from Scalar at m=#{m} k=#{k}" unless y == want
    iters = Math.max(3, 200_000_000 // (m * k))
    puts Benchmark::GEMV::SME2.time(iters) { SIMD::Quantization.gemv_u8_i8_i32(y, a, x, m, k, backend: SIMD::Backend::NEON) }
  end
  exit
end

neon_out = IO::Memory.new
status = Process.run(Process.executable_path.not_nil!, env: {"SIMD_DISABLE_FEATURES" => "sme2"}, output: neon_out, error: STDERR)
abort "the masked run failed" unless status.success?
neon = neon_out.to_s.split.map(&.to_f)

vl = SIMD::CPU.sme_vector_bytes
puts "Streaming vector length #{vl} bytes; `rows` runs #{vl} rows a pass, `vectors` #{vl // 4}."
puts "| m | k | A, KiB | neon, ns | rows | vectors | auto |"
puts "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
Benchmark::GEMV::SME2::SHAPES.each_with_index do |(m, k), idx|
  a, x, want = Benchmark::GEMV::SME2.inputs_and_reference(m, k)
  got = Slice(Int32).new(m)
  iters = Math.max(3, 200_000_000 // (m * k))
  cells = [] of String
  [false, true].each do |four_vectors|
    got.fill(-1)
    rows = Benchmark::GEMV::SME2.kernel(four_vectors, got, a, x, m, k)
    if rows == 0
      cells << ""
      next
    end
    raise "#{four_vectors ? "vectors" : "rows"} differs from Scalar at m=#{m} k=#{k}" unless got[0, rows] == want[0, rows]
    t = Benchmark::GEMV::SME2.time(iters) { Benchmark::GEMV::SME2.kernel(four_vectors, got, a, x, m, k) }
    cells << "%.2f" % (neon[idx] * rows / m / t)
  end
  SIMD::Quantization.gemv_u8_i8_i32(got, a, x, m, k)
  raise "auto differs from Scalar at m=#{m} k=#{k}" unless got == want
  t = Benchmark::GEMV::SME2.time(iters) { SIMD::Quantization.gemv_u8_i8_i32(got, a, x, m, k) }
  cells << "%.2f" % (neon[idx] / t)
  puts "| #{m} | #{k} | #{m * k // 1024} | #{"%.0f" % neon[idx]} | #{cells.join(" | ")} |"
end
