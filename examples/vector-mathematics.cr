require "../src/SIMD"
require "../src/SIMD/compiler"

# Cookbook example: numeric vector math kernels built with `compile_family`.
# Demonstrates Float32 `dot_float`, FMA AXPY with scalar `:alpha`,
# `rsqrt_float`, and quantized `UInt8` x `Int8` `dot_widen`.
module Vector::Mathematics
  SIMD::Kernel::Compiler.compile_family :dot_f32,
    params: {input: Slice(Float32), src_b: Slice(Float32)},
    element_type: Float32 do
    x = load(:input)
    y = load(:src_b)
    dot_float(x, y)
  end

  SIMD::Kernel::Compiler.compile_family :axpy_f32,
    params: {dst: Slice(Float32), input: Slice(Float32), src_b: Slice(Float32), alpha: Float32},
    element_type: Float32 do
    x = load(:input)
    y = load(:src_b)
    r = mul_add_float(:alpha, x, y)
    store(:dst, r)
  end

  SIMD::Kernel::Compiler.compile_family :rsqrt_f32,
    params: {dst: Slice(Float32), input: Slice(Float32)},
    element_type: Float32 do
    x = load(:input)
    r = rsqrt_float(x)
    store(:dst, r)
  end

  SIMD::Kernel::Compiler.compile_family :quantized_dot_u8_i8,
    params: {input: Bytes, src_w: Slice(Int8)},
    element_type: UInt8 do
    x = load(:input)
    w = load(:src_w)
    dot_widen(x, w)
  end
end

n = 513 # non-multiple of vector width to exercise tails
a = Slice(Float32).new(n) { |i| ((i % 19) + 1).to_f32 * 0.25_f32 }
b = Slice(Float32).new(n) { |i| ((i % 13) - 6).to_f32 * 0.5_f32 }
alpha = 2.5_f32

# 1. Float32 dot product
dot_actual = Vector::Mathematics.dot_f32(a, b)
dot_expected = 0.0_f64
n.times { |i| dot_expected += a[i].to_f64 * b[i].to_f64 }
raise "dot_f32 mismatch: #{dot_actual} vs #{dot_expected}" unless (dot_actual.to_f64 - dot_expected).abs < 1e-3

# 2. FMA AXPY: dst[i] = alpha * a[i] + b[i]
axpy_out = Slice(Float32).new(n)
Vector::Mathematics.axpy_f32(axpy_out, a, b, alpha)
n.times do |i|
  exp = Math.fma(alpha, a[i], b[i])
  raise "axpy_f32 mismatch at #{i}" unless (axpy_out[i] - exp).abs <= 1e-6_f32
end

# 3. Reciprocal square root: dst[i] = 1.0_f32 / sqrt(a[i])
rsqrt_out = Slice(Float32).new(n)
Vector::Mathematics.rsqrt_f32(rsqrt_out, a)
n.times do |i|
  exp = 1.0_f32 / Math.sqrt(a[i])
  raise "rsqrt_f32 mismatch at #{i}" unless rsqrt_out[i] == exp
end

# 4. Quantized UInt8 x Int8 widening dot product
activations = Bytes.new(n) { |i| ((i * 29 + 7) & 0xff).to_u8 }
weights = Slice(Int8).new(n) { |i| (((i * 41) % 255) - 128).to_i8 }
qdot_actual = Vector::Mathematics.quantized_dot_u8_i8(activations, weights)
qdot_expected = 0_i64
n.times { |i| qdot_expected += activations[i].to_i64 * weights[i].to_i64 }
raise "quantized_dot_u8_i8 mismatch: #{qdot_actual} != #{qdot_expected}" unless qdot_actual == qdot_expected

puts "vector_math: OK (backend=#{SIMD.backend}, n=#{n}, dot_f32=#{dot_actual.round(3)}, axpy[0]=#{axpy_out[0]}, rsqrt[0]=#{rsqrt_out[0].round(4)}, qdot_u8_i8=#{qdot_actual})"
