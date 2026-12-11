require "../src/simd"
puts SIMD::CPU.features
puts "avx_vnni=#{SIMD::CPU.avx_vnni?} avx512_scans=#{SIMD::CPU.avx512_scans?} floor=#{SIMD::ELEMENTWISE_AVX512_MIN}"
a = Slice(Float32).new(1024, 1.0_f32); d = Slice(Float32).new(1024)
SIMD.add(d, a, a)
