require "../src/simd"

# A dynamic length prevents the compiler from specializing away the vector
# bodies in an off-target object-only compile check.
n = ARGV[0]?.try(&.to_i) || 1031
raise "length too small for smoke" unless n >= 64
input = Bytes.new(n, 0x41_u8)
input[n - 1] = 0xF1_u8
raise "byte search failed" unless SIMD.find_byte(input, 0xF1_u8) == n - 1
raise "count failed" unless SIMD.count_byte(input, 0x41_u8) == n - 1
raise "ascii detect failed" unless SIMD.first_non_ascii(input) == n - 1
SIMD.xor!(input, 0x55_u8)
raise "xor failed" unless input[n - 1] == (0xF1_u8 ^ 0x55_u8)
left = Slice(Float32).new(n) { |i| i.to_f32 * 0.5_f32 }
right = Slice(Float32).new(n) { |i| (i % 11).to_f32 }
dst = Slice(Float32).new(n)
SIMD.add(dst, left, right)
raise "add failed" unless dst[n - 1] == left[n - 1] + right[n - 1]
SIMD.mul(dst, left, right)
raise "mul failed" unless dst[n - 1] == left[n - 1] * right[n - 1]
puts "SMOKE PASS: #{n} elements on #{SIMD.backend}"
