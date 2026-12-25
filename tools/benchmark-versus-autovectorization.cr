require "../src/SIMD"

# Compares the ready-made kernels against a plain Crystal loop
# that LLVM is free to auto-vectorize. Each case reports the median of five
# warm samples. Before timing, both sides of every case are checked: the
# counts against SIMD::Scalar.count_byte, SIMD.add's destination byte for byte
# against the plain loop's, and both dot products against a Float64 sum of
# the exact products. A mismatch raises instead of printing a number.
#
# This is a local microbenchmark, not a release gate: it measures one machine
# and one compiler build. Record results with docs/BENCHMARKS.md's environment
# header so numbers stay comparable to the build they came from.

private def median_ns(iterations : Int32, samples : Int32 = 5, &block : -> Int64) : Float64
  3.times { block.call }
  observations = Array(Float64).new(samples)
  checksum = 0_i64
  samples.times do
    start = Time.instant
    iterations.times { checksum &+= block.call }
    elapsed = (Time.instant - start).total_nanoseconds
    observations << elapsed.to_f64 / iterations.to_f64
  end
  puts "checksum=#{checksum}" if ENV["SIMD_BENCH_CHECKSUM"]? == "1"
  observations.sort![observations.size // 2]
end

private def autovec_count_byte(hay : Bytes, needle : UInt8) : Int64
  count = 0_i64
  i = 0
  size = hay.size
  while i < size
    count &+= 1_i64 if hay.unsafe_fetch(i) == needle
    i &+= 1
  end
  count
end

private def autovec_add_u8(dst : Bytes, a : Bytes, b : Bytes) : Nil
  i = 0
  size = dst.size
  while i < size
    dst.unsafe_put(i, a.unsafe_fetch(i) &+ b.unsafe_fetch(i))
    i &+= 1
  end
end

private def observe_add_u8(dst : Bytes) : Int64
  # Keep every store visible to the compiler without summing the whole buffer.
  asm("" :: "r"(dst.to_unsafe) : "memory" : "volatile")
  dst.last.to_i64
end

private def autovec_dot_f32(a : Slice(Float32), b : Slice(Float32)) : Float64
  acc = 0.0_f64
  i = 0
  size = a.size
  while i < size
    acc += a.unsafe_fetch(i).to_f64 * b.unsafe_fetch(i).to_f64
    i &+= 1
  end
  acc
end

private def row(label : String, size : Int32, autovec_ns : Float64, simd_ns : Float64) : Nil
  elems = size.to_f64
  auto_per = autovec_ns / elems
  simd_per = simd_ns / elems
  puts "  %-14s %9.2f %9.2f %8.2fx" % {label, auto_per, simd_per, auto_per / simd_per}
end

puts "CPU: #{SIMD::CPU.features}"
puts "best backend: #{SIMD.backend}"
puts ""
puts "  %-14s %9s %9s %9s" % {"workload", "autovec", "simd", "speedup"}
puts "  ns per element, median of 5 samples, results verified first"

{4096, 1_048_576}.each do |size|
  puts ""
  puts "#{size} elements"

  hay = Bytes.new(size, 0x41_u8)
  hay[size - 1] = 0xCC_u8
  iterations = size >= 1_048_576 ? 40 : 4000
  expected_count = SIMD::Scalar.count_byte(hay, 0x41_u8)
  auto_count = autovec_count_byte(hay, 0x41_u8)
  raise "autovec count mismatch" unless auto_count == expected_count.to_i64
  simd_count = SIMD.count_byte(hay, 0x41_u8)
  raise "SIMD count_byte mismatch: #{simd_count} != #{expected_count}" unless simd_count == expected_count
  auto_ns = median_ns(iterations) { autovec_count_byte(hay, 0x41_u8) }
  simd_ns = median_ns(iterations) { SIMD.count_byte(hay, 0x41_u8).to_i64 }
  row("count_byte", size, auto_ns, simd_ns)

  a = Bytes.new(size) { |i| (i & 0xFF).to_u8 }
  b = Bytes.new(size) { |i| ((i * 7) & 0xFF).to_u8 }
  dst = Bytes.new(size)
  expected_dst = Bytes.new(size)
  autovec_add_u8(expected_dst, a, b)
  SIMD.add(dst, a, b)
  raise "SIMD add mismatch" unless dst == expected_dst
  auto_ns = median_ns(iterations) do
    autovec_add_u8(dst, a, b)
    observe_add_u8(dst)
  end
  simd_ns = median_ns(iterations) do
    SIMD.add(dst, a, b)
    observe_add_u8(dst)
  end
  row("add_u8", size, auto_ns, simd_ns)

  lhs = Slice(Float32).new(size) { |i| ((i % 97) - 48).to_f32 / 7.0_f32 }
  rhs = Slice(Float32).new(size) { |i| ((i % 89) - 44).to_f32 / 5.0_f32 }
  # Each product is exact in Float64, so the oracle is off only by the
  # Float64 rounding of the sum. The kernel sums Float32 lanes in a different
  # order, so it gets a relative tolerance against the sum of |product|.
  exact = 0.0_f64
  magnitude = 0.0_f64
  size.times do |i|
    product = lhs[i].to_f64 * rhs[i].to_f64
    exact += product
    magnitude += product.abs
  end
  auto_dot = autovec_dot_f32(lhs, rhs)
  simd_dot = SIMD.dot_f32(lhs, rhs).to_f64
  raise "autovec dot_f32 mismatch: #{auto_dot} != #{exact}" unless (auto_dot - exact).abs <= 1e-12 * magnitude
  raise "SIMD dot_f32 mismatch: #{simd_dot} != #{exact}" unless (simd_dot - exact).abs <= 1e-6 * magnitude
  iterations = size >= 1_048_576 ? 20 : 4000
  auto_ns = median_ns(iterations) { (autovec_dot_f32(lhs, rhs) * 1e6).to_i64 }
  simd_ns = median_ns(iterations) { (SIMD.dot_f32(lhs, rhs) * 1e6).to_i64 }
  row("dot_f32", size, auto_ns, simd_ns)
end

puts ""
puts "Autovec uses plain loops over the same buffers. LLVM decides what to vectorize."
puts "The plain dot_f32 loop accumulates in Float64. SIMD.dot_f32 uses Float32 lanes."
