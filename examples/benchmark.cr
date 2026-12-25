require "../src/SIMD"

# Local microbenchmark, not a release gate. Keep all measured input identical,
# verify the result before timing, and report medians rather than one-shot time.
BYTES = [15, 16, 31, 32, 47, 63, 64, 95, 127, 128, 191, 255, 256, 383, 511, 512, 1024, 4096, 1_048_576]

private def measure(size : Int32, iterations : Int32, samples : Int32 = 5, &block : -> Int32) : Float64
  # Prevent the benchmark from becoming only a compilation/first-call probe.
  3.times { block.call }
  observations = Array(Float64).new
  checksum = 0_i64
  samples.times do
    start = Time.instant
    iterations.times { checksum &+= block.call }
    elapsed_ns = (Time.instant - start).total_nanoseconds
    observations << (elapsed_ns.to_f64 / iterations.to_f64)
  end
  raise "invalid empty workload" if observations.empty?
  puts "checksum=#{checksum}" if ENV["SIMD_BENCH_CHECKSUM"]? == "1"
  observations.sort![observations.size // 2]
end

puts "CPU: #{SIMD::CPU.features}; auto: #{SIMD.backend}"
BYTES.each do |size|
  haystack = Bytes.new(size, 0x41_u8)
  haystack[size - 1] = 0xCC_u8
  iterations = size < 64 ? 100_000 : size <= 4096 ? 4000 : 40
  puts "\n#{size} bytes, #{iterations} repetitions per sample (ns/call, median of 5)"
  ([SIMD::Backend::Auto] + SIMD.supported_backends).each do |backend|
    expected = SIMD::Scalar.find_byte(haystack, 0xCC_u8)
    actual = SIMD.find_byte(haystack, 0xCC_u8, backend: backend)
    raise "incorrect find_byte" unless expected == actual
    ns = measure(size, iterations) { SIMD.find_byte(haystack, 0xCC_u8, backend: backend) || -1 }
    puts "  %-7s find last: %10.1f" % [backend.to_s, ns]
  end
  ([SIMD::Backend::Auto] + SIMD.supported_backends).each do |backend|
    expected = SIMD::Scalar.count_byte(haystack, 0x41_u8)
    actual = SIMD.count_byte(haystack, 0x41_u8, backend: backend)
    raise "incorrect count_byte" unless expected == actual
    ns = measure(size, iterations) { SIMD.count_byte(haystack, 0x41_u8, backend: backend) }
    puts "  %-7s count:     %10.1f" % [backend.to_s, ns]
  end
end

# SIMD::Quantization 8-bit dot products: `size` elements per operand, so a row is
# directly comparable with the byte-search row of the same size.
BYTES.each do |size|
  u8 = Slice(UInt8).new(size) { |i| ((i &* 73 &+ 19) & 0xff).to_u8 }
  i8_a = Slice(Int8).new(size) { |i| (((i &* 151 &+ 7) & 0xff) - 128).to_i8 }
  i8_b = Slice(Int8).new(size) { |i| (((i &* 29 &+ 101) & 0xff) - 128).to_i8 }
  iterations = size < 64 ? 100_000 : size <= 4096 ? 4000 : 40
  puts "\n#{size} elements, #{iterations} repetitions per sample (ns/call, median of 5)"
  ([SIMD::Backend::Auto] + SIMD.supported_backends).each do |backend|
    expected = SIMD::Quantization.dot_u8_i8(u8, i8_b, backend: SIMD::Backend::Scalar)
    raise "incorrect dot_u8_i8" unless SIMD::Quantization.dot_u8_i8(u8, i8_b, backend: backend) == expected
    ns = measure(size, iterations) { SIMD::Quantization.dot_u8_i8(u8, i8_b, backend: backend) }
    puts "  %-7s dot_u8_i8: %10.1f" % [backend.to_s, ns]
  end
  ([SIMD::Backend::Auto] + SIMD.supported_backends).each do |backend|
    expected = SIMD::Quantization.dot_i8_i8(i8_a, i8_b, backend: SIMD::Backend::Scalar)
    raise "incorrect dot_i8_i8" unless SIMD::Quantization.dot_i8_i8(i8_a, i8_b, backend: backend) == expected
    ns = measure(size, iterations) { SIMD::Quantization.dot_i8_i8(i8_a, i8_b, backend: backend) }
    puts "  %-7s dot_i8_i8: %10.1f" % [backend.to_s, ns]
  end
end

# SIMD::Quantization.gemv_u8_i8_i32 over 64 rows (a multiple of the 4-row
# micro-kernel); `k` takes byte-table sizes, 24 lies below AVX-VNNI's
# 32-column kernel and above AVX2's 16, 127 leaves a partial column block
# after full ones (63 columns past 64, 15 past 112), and 16384 makes A 1 MiB.
GEMV_ROWS = 64
[15, 24, 64, 127, 1024, 16_384].each do |k|
  m = GEMV_ROWS
  a = Slice(UInt8).new(m * k) { |i| ((i &* 73 &+ 19) & 0xff).to_u8 }
  x = Slice(Int8).new(k) { |i| (((i &* 29 &+ 101) & 0xff) - 128).to_i8 }
  y = Slice(Int32).new(m, 0)
  expected = Slice(Int32).new(m, 0)
  SIMD::Quantization.gemv_u8_i8_i32(expected, a, x, m, k, backend: SIMD::Backend::Scalar)
  bytes = m * k
  iterations = bytes < 64 ? 100_000 : bytes <= 4096 ? 4000 : bytes < 1_048_576 ? 400 : 40
  puts "\ngemv #{m}x#{k} (#{bytes} bytes of A), #{iterations} repetitions per sample (ns/call, median of 5)"
  ([SIMD::Backend::Auto] + SIMD.supported_backends).each do |backend|
    y.fill(0)
    SIMD::Quantization.gemv_u8_i8_i32(y, a, x, m, k, backend: backend)
    raise "incorrect gemv_u8_i8_i32" unless y == expected
    ns = measure(bytes, iterations) do
      SIMD::Quantization.gemv_u8_i8_i32(y, a, x, m, k, backend: backend)
      y[m - 1]
    end
    puts "  %-7s gemv_u8_i8_i32: %10.1f" % [backend.to_s, ns]
  end
end
