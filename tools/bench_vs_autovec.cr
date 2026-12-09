require "../src/simd"

# Compares the ready-made kernels against the equivalent plain Crystal loop
# that LLVM is free to auto-vectorize. Each case reports the median of five
# warm samples. Before timing, only the autovec count_byte is checked against
# the scalar oracle and SIMD.add's byte sum against the autovec loop's;
# SIMD.count_byte and both dot_f32 results are not checked.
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

private def autovec_add_u8(dst : Bytes, a : Bytes, b : Bytes) : Int64
  acc = 0_i64
  i = 0
  size = dst.size
  while i < size
    value = a.unsafe_fetch(i) &+ b.unsafe_fetch(i)
    dst.unsafe_put(i, value)
    acc &+= value
    i &+= 1
  end
  acc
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
  auto_ns = median_ns(iterations) { autovec_count_byte(hay, 0x41_u8) }
  simd_ns = median_ns(iterations) { SIMD.count_byte(hay, 0x41_u8).to_i64 }
  row("count_byte", size, auto_ns, simd_ns)

  a = Bytes.new(size) { |i| (i & 0xFF).to_u8 }
  b = Bytes.new(size) { |i| ((i * 7) & 0xFF).to_u8 }
  dst = Bytes.new(size)
  iterations = size >= 1_048_576 ? 40 : 4000
  auto_ns = median_ns(iterations) { autovec_add_u8(dst, a, b) }
  expected_sum = dst.sum(0_i64)
  SIMD.add(dst, a, b)
  raise "SIMD add mismatch" unless dst.sum(0_i64) == expected_sum
  simd_ns = median_ns(iterations) do
    SIMD.add(dst, a, b)
    dst.unsafe_fetch(size // 2).to_i64
  end
  row("add_u8", size, auto_ns, simd_ns)

  lhs = Slice(Float32).new(size) { |i| ((i % 97) - 48).to_f32 / 7.0_f32 }
  rhs = Slice(Float32).new(size) { |i| ((i % 89) - 44).to_f32 / 5.0_f32 }
  iterations = size >= 1_048_576 ? 20 : 4000
  auto_ns = median_ns(iterations) { (autovec_dot_f32(lhs, rhs) * 1e6).to_i64 }
  simd_ns = median_ns(iterations) { (SIMD.dot_f32(lhs, rhs) * 1e6).to_i64 }
  row("dot_f32", size, auto_ns, simd_ns)
end

puts ""
puts "Autovec column is a plain while loop over the same buffers, built with"
puts "the same release-mode LLVM pipeline; it is what -O3 decides to vectorize."
