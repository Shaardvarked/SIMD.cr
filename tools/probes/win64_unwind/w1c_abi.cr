# Real ABI measurements use the same public roots and complete targets.
require "./distances"

lib LibW1C
  fun w1c_drive(argc : Int32, argv : UInt8**) : Int32
end

fun abi_bit_set_counts_avx2_part0(a : UInt8*, b : UInt8*, n : UInt64) : UInt64
  SIMD::X86::Distances.bit_set_counts_avx2(a, b, n)[0]
end

fun abi_bit_set_counts_avx2_part1(a : UInt8*, b : UInt8*, n : UInt64) : UInt64
  SIMD::X86::Distances.bit_set_counts_avx2(a, b, n)[1]
end

fun abi_bit_set_counts_avx512_part0(a : UInt8*, b : UInt8*, n : UInt64) : UInt64
  SIMD::X86::Distances.bit_set_counts_avx512(a, b, n)[0]
end

fun abi_bit_set_counts_avx512_part1(a : UInt8*, b : UInt8*, n : UInt64) : UInt64
  SIMD::X86::Distances.bit_set_counts_avx512(a, b, n)[1]
end

fun abi_cosine_parts_f32_avx2_part0(a : Float32*, b : Float32*, n : Int32) : Float64
  value = SIMD::X86::Distances.cosine_parts_f32_avx2(a, b, n)[0]
  asm("" :: : : "volatile")
  value
end

fun abi_cosine_parts_f32_avx2_part1(a : Float32*, b : Float32*, n : Int32) : Float64
  SIMD::X86::Distances.cosine_parts_f32_avx2(a, b, n)[1]
end

fun abi_cosine_parts_f32_avx2_part2(a : Float32*, b : Float32*, n : Int32) : Float64
  SIMD::X86::Distances.cosine_parts_f32_avx2(a, b, n)[2]
end

fun unbalanced_cosine_parts_f32_avx2_part0(a : Float32*, b : Float32*, n : Int32) : Float64
  SIMD::X86::Distances.cosine_parts_f32_avx2(a, b, n)[0]
end

fun abi_cosine_parts_f32_avx2_fma_part0(a : Float32*, b : Float32*, n : Int32) : Float64
  value = SIMD::X86::Distances.cosine_parts_f32_avx2_fma(a, b, n)[0]
  asm("" :: : : "volatile")
  value
end

fun abi_cosine_parts_f32_avx2_fma_part1(a : Float32*, b : Float32*, n : Int32) : Float64
  SIMD::X86::Distances.cosine_parts_f32_avx2_fma(a, b, n)[1]
end

fun abi_cosine_parts_f32_avx2_fma_part2(a : Float32*, b : Float32*, n : Int32) : Float64
  SIMD::X86::Distances.cosine_parts_f32_avx2_fma(a, b, n)[2]
end

fun unbalanced_cosine_parts_f32_avx2_fma_part0(a : Float32*, b : Float32*, n : Int32) : Float64
  SIMD::X86::Distances.cosine_parts_f32_avx2_fma(a, b, n)[0]
end

fun abi_cosine_parts_f32_avx512_fma_part0(a : Float32*, b : Float32*, n : Int32) : Float64
  value = SIMD::X86::Distances.cosine_parts_f32_avx512_fma(a, b, n)[0]
  asm("" :: : : "volatile")
  value
end

fun abi_cosine_parts_f32_avx512_fma_part1(a : Float32*, b : Float32*, n : Int32) : Float64
  SIMD::X86::Distances.cosine_parts_f32_avx512_fma(a, b, n)[1]
end

fun abi_cosine_parts_f32_avx512_fma_part2(a : Float32*, b : Float32*, n : Int32) : Float64
  SIMD::X86::Distances.cosine_parts_f32_avx512_fma(a, b, n)[2]
end

fun unbalanced_cosine_parts_f32_avx512_fma_part0(a : Float32*, b : Float32*, n : Int32) : Float64
  SIMD::X86::Distances.cosine_parts_f32_avx512_fma(a, b, n)[0]
end

fun abi_cosine_parts_f64_avx2_part0(a : Float64*, b : Float64*, n : Int32) : Float64
  value = SIMD::X86::Distances.cosine_parts_f64_avx2(a, b, n)[0]
  asm("" :: : : "volatile")
  value
end

fun abi_cosine_parts_f64_avx2_part1(a : Float64*, b : Float64*, n : Int32) : Float64
  SIMD::X86::Distances.cosine_parts_f64_avx2(a, b, n)[1]
end

fun abi_cosine_parts_f64_avx2_part2(a : Float64*, b : Float64*, n : Int32) : Float64
  SIMD::X86::Distances.cosine_parts_f64_avx2(a, b, n)[2]
end

fun unbalanced_cosine_parts_f64_avx2_part0(a : Float64*, b : Float64*, n : Int32) : Float64
  SIMD::X86::Distances.cosine_parts_f64_avx2(a, b, n)[0]
end

fun abi_cosine_parts_f64_avx2_fma_part0(a : Float64*, b : Float64*, n : Int32) : Float64
  value = SIMD::X86::Distances.cosine_parts_f64_avx2_fma(a, b, n)[0]
  asm("" :: : : "volatile")
  value
end

fun abi_cosine_parts_f64_avx2_fma_part1(a : Float64*, b : Float64*, n : Int32) : Float64
  SIMD::X86::Distances.cosine_parts_f64_avx2_fma(a, b, n)[1]
end

fun abi_cosine_parts_f64_avx2_fma_part2(a : Float64*, b : Float64*, n : Int32) : Float64
  SIMD::X86::Distances.cosine_parts_f64_avx2_fma(a, b, n)[2]
end

fun unbalanced_cosine_parts_f64_avx2_fma_part0(a : Float64*, b : Float64*, n : Int32) : Float64
  SIMD::X86::Distances.cosine_parts_f64_avx2_fma(a, b, n)[0]
end

fun abi_cosine_parts_f64_avx512_fma_part0(a : Float64*, b : Float64*, n : Int32) : Float64
  value = SIMD::X86::Distances.cosine_parts_f64_avx512_fma(a, b, n)[0]
  asm("" :: : : "volatile")
  value
end

fun abi_cosine_parts_f64_avx512_fma_part1(a : Float64*, b : Float64*, n : Int32) : Float64
  SIMD::X86::Distances.cosine_parts_f64_avx512_fma(a, b, n)[1]
end

fun abi_cosine_parts_f64_avx512_fma_part2(a : Float64*, b : Float64*, n : Int32) : Float64
  SIMD::X86::Distances.cosine_parts_f64_avx512_fma(a, b, n)[2]
end

fun unbalanced_cosine_parts_f64_avx512_fma_part0(a : Float64*, b : Float64*, n : Int32) : Float64
  SIMD::X86::Distances.cosine_parts_f64_avx512_fma(a, b, n)[0]
end

fun abi_dot_f32_avx2(a : Float32*, b : Float32*, n : Int32) : Float32
  SIMD::X86::Distances.dot_f32_avx2(a, b, n)
end

fun abi_dot_f32_avx2_fma(a : Float32*, b : Float32*, n : Int32) : Float32
  SIMD::X86::Distances.dot_f32_avx2_fma(a, b, n)
end

fun abi_dot_f32_avx512_fma(a : Float32*, b : Float32*, n : Int32) : Float32
  SIMD::X86::Distances.dot_f32_avx512_fma(a, b, n)
end

fun abi_dot_f64_avx2(a : Float64*, b : Float64*, n : Int32) : Float64
  SIMD::X86::Distances.dot_f64_avx2(a, b, n)
end

fun abi_dot_f64_avx2_fma(a : Float64*, b : Float64*, n : Int32) : Float64
  SIMD::X86::Distances.dot_f64_avx2_fma(a, b, n)
end

fun abi_dot_f64_avx512_fma(a : Float64*, b : Float64*, n : Int32) : Float64
  SIMD::X86::Distances.dot_f64_avx512_fma(a, b, n)
end

fun abi_hamming_bits_avx2(a : UInt8*, b : UInt8*, n : UInt64) : UInt64
  SIMD::X86::Distances.hamming_bits_avx2(a, b, n)
end

fun abi_hamming_bits_avx512(a : UInt8*, b : UInt8*, n : UInt64) : UInt64
  SIMD::X86::Distances.hamming_bits_avx512(a, b, n)
end

fun abi_hamming_bytes_avx2_popcnt(a : UInt8*, b : UInt8*, n : UInt64) : UInt64
  SIMD::X86::Distances.hamming_bytes_avx2_popcnt(a, b, n)
end

fun abi_hamming_bytes_avx2_swar(a : UInt8*, b : UInt8*, n : UInt64) : UInt64
  SIMD::X86::Distances.hamming_bytes_avx2_swar(a, b, n)
end

fun abi_hamming_bytes_avx512_popcnt(a : UInt8*, b : UInt8*, n : UInt64) : UInt64
  SIMD::X86::Distances.hamming_bytes_avx512_popcnt(a, b, n)
end

fun abi_hamming_bytes_avx512_swar(a : UInt8*, b : UInt8*, n : UInt64) : UInt64
  SIMD::X86::Distances.hamming_bytes_avx512_swar(a, b, n)
end

fun abi_l2_squared_f32_avx2(a : Float32*, b : Float32*, n : Int32) : Float32
  SIMD::X86::Distances.l2_squared_f32_avx2(a, b, n)
end

fun abi_l2_squared_f32_avx2_fma(a : Float32*, b : Float32*, n : Int32) : Float32
  SIMD::X86::Distances.l2_squared_f32_avx2_fma(a, b, n)
end

fun abi_l2_squared_f32_avx512_fma(a : Float32*, b : Float32*, n : Int32) : Float32
  SIMD::X86::Distances.l2_squared_f32_avx512_fma(a, b, n)
end

fun abi_l2_squared_f64_avx2(a : Float64*, b : Float64*, n : Int32) : Float64
  SIMD::X86::Distances.l2_squared_f64_avx2(a, b, n)
end

fun abi_l2_squared_f64_avx2_fma(a : Float64*, b : Float64*, n : Int32) : Float64
  SIMD::X86::Distances.l2_squared_f64_avx2_fma(a, b, n)
end

fun abi_l2_squared_f64_avx512_fma(a : Float64*, b : Float64*, n : Int32) : Float64
  SIMD::X86::Distances.l2_squared_f64_avx512_fma(a, b, n)
end

# The driver starts after Crystal initializes the constant tables.
exit LibW1C.w1c_drive(ARGC_UNSAFE, ARGV_UNSAFE)
