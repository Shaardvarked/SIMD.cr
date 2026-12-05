require "../src/simd"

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
