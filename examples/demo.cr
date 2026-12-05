require "../src/simd"

puts "backend=#{SIMD.backend} available=#{SIMD.supported_backends}"
bytes = Bytes[65_u8, 66_u8, 200_u8, 66_u8]
puts "find=#{SIMD.find_byte(bytes, 66_u8)} count=#{SIMD.count_byte(bytes, 66_u8)} non_ascii=#{SIMD.first_non_ascii(bytes)}"
SIMD.xor!(bytes, 17_u8)
puts "xor=#{bytes.hexstring}"
a = Slice[1.0_f32, 2.0_f32, 3.0_f32, 4.0_f32, 5.0_f32, 6.0_f32, 7.0_f32, 8.0_f32]
b = Slice[2.0_f32, 3.0_f32, 4.0_f32, 5.0_f32, 6.0_f32, 7.0_f32, 8.0_f32, 9.0_f32]
dst = Slice(Float32).new(a.size)
SIMD.add(dst, a, b)
puts "add=#{dst}"
SIMD.mul(dst, a, b)
puts "mul=#{dst}"
