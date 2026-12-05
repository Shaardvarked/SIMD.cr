require "../src/simd"

# Local comparative microbenchmarks. All outputs are checked against the
# scalar oracle before timing. Backend ordering is rotated per case and the
# median of five warm samples is reported, not a one-shot maximum throughput.
private def measure(iterations : Int32, &block : ->) : Float64
  3.times { block.call }
  observations = Array(Float64).new(5)
  5.times do
    start = Time.instant
    iterations.times { block.call }
    observations << (Time.instant - start).total_nanoseconds / iterations
  end
  observations.sort![2]
end

private def bench(label : String, iterations : Int32, &body : SIMD::Backend ->) : Nil
  puts "\n#{label}; #{iterations} repetitions/sample; ns/call median"
  choices = [SIMD::Backend::Scalar, SIMD::Backend::SSE2, SIMD::Backend::AVX2].select { |b| SIMD::CPU.supported?(b) }
  choices.each do |backend|
    ns = measure(iterations) { body.call(backend) }
    puts "  %-8s %12.1f" % {backend.to_s, ns}
  end
end

puts "CPU: #{SIMD::CPU.features}"
[63, 4096, 1_048_576].each do |length|
  count = length >= 1_048_576 ? 24 : length >= 4096 ? 500 : 20_000
  src = Bytes.new(length, 0x61_u8)
  other = src.dup
  src[-1] = 0x7e_u8 unless src.empty?
  other[-1] = 0x7e_u8 unless other.empty?
  SIMD.supported_backends.each do |b|
    raise "find_any3" unless SIMD.find_any3(src, 0xff_u8, 0xfe_u8, 0x7e_u8, backend: b) == SIMD::Scalar.find_any3(src, 0xff_u8, 0xfe_u8, 0x7e_u8)
    raise "first_mismatch" unless SIMD.first_mismatch(src, other, backend: b) == SIMD::Scalar.first_mismatch(src, other)
  end
  bench("find_any3 #{length} bytes", count) { |b| SIMD.find_any3(src, 0xff_u8, 0xfe_u8, 0x7e_u8, backend: b) }
  bench("first_mismatch #{length} bytes", count) { |b| SIMD.first_mismatch(src, other, backend: b) }
end

[64, 4096, 262_144].each do |length|
  count = length >= 262_144 ? 20 : length >= 4096 ? 400 : 20_000
  a = Slice(Int32).new(length) { |i| (i &* 827).to_i32 }
  b = Slice(Int32).new(length) { |i| (i &* 333).to_i32 }
  dst = Slice(Int32).new(length)
  expected = Slice(Int32).new(length)
  SIMD::Scalar.add(expected, a, b)
  SIMD.supported_backends.each do |backend|
    SIMD.add(dst, a, b, backend: backend)
    raise "integer add" unless dst == expected
  end
  bench("Int32 add #{length} lanes", count) { |backend| SIMD.add(dst, a, b, backend: backend) }

  afloat = Slice(Float64).new(length) { |i| i.to_f64 / 17 }
  bfloat = Slice(Float64).new(length) { |i| (i % 19 + 1).to_f64 / 9 }
  dfloat = Slice(Float64).new(length)
  efloat = Slice(Float64).new(length)
  SIMD::Scalar.div(efloat, afloat, bfloat)
  SIMD.supported_backends.each do |backend|
    SIMD.div(dfloat, afloat, bfloat, backend: backend)
    raise "float64 div" unless dfloat == efloat
  end
  bench("Float64 div #{length} lanes", count) { |backend| SIMD.div(dfloat, afloat, bfloat, backend: backend) }
end
