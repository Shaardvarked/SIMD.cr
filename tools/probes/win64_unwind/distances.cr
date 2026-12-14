require "../../../src/simd"
fun probe_hamming_bits(x : UInt8*, y : UInt8*, n : Int32, backend : SIMD::Backend) : UInt64
  SIMD.hamming_bits(Slice.new(x, n), Slice.new(y, n), backend: backend)
end
fun probe_hamming_bytes(x : UInt8*, y : UInt8*, n : Int32, backend : SIMD::Backend) : UInt64
  SIMD.hamming_bytes(Slice.new(x, n), Slice.new(y, n), backend: backend)
end
fun probe_jaccard_bits(x : UInt8*, y : UInt8*, n : Int32, backend : SIMD::Backend) : Float64
  SIMD.jaccard_bits(Slice.new(x, n), Slice.new(y, n), backend: backend)
end
fun probe_dot_f32(x : Float32*, y : Float32*, n : Int32, backend : SIMD::Backend) : Float32
  SIMD.dot_f32(Slice.new(x, n), Slice.new(y, n), backend: backend)
end
fun probe_dot_f64(x : Float64*, y : Float64*, n : Int32, backend : SIMD::Backend) : Float64
  SIMD.dot_f64(Slice.new(x, n), Slice.new(y, n), backend: backend)
end
fun probe_l2_squared_f32(x : Float32*, y : Float32*, n : Int32, backend : SIMD::Backend) : Float32
  SIMD.l2_squared_f32(Slice.new(x, n), Slice.new(y, n), backend: backend)
end
fun probe_l2_squared_f64(x : Float64*, y : Float64*, n : Int32, backend : SIMD::Backend) : Float64
  SIMD.l2_squared_f64(Slice.new(x, n), Slice.new(y, n), backend: backend)
end
fun probe_cosine_similarity_f32(x : Float32*, y : Float32*, n : Int32, backend : SIMD::Backend) : Float64
  SIMD.cosine_similarity_f32(Slice.new(x, n), Slice.new(y, n), backend: backend)
end
fun probe_cosine_similarity_f64(x : Float64*, y : Float64*, n : Int32, backend : SIMD::Backend) : Float64
  SIMD.cosine_similarity_f64(Slice.new(x, n), Slice.new(y, n), backend: backend)
end
fun probe_hamming_bits_u64(x : UInt64*, y : UInt64*, n : Int32, backend : SIMD::Backend) : UInt64
  SIMD.hamming_bits(Slice.new(x, n), Slice.new(y, n), backend: backend)
end
fun probe_jaccard_bits_u64(x : UInt64*, y : UInt64*, n : Int32, backend : SIMD::Backend) : Float64
  SIMD.jaccard_bits(Slice.new(x, n), Slice.new(y, n), backend: backend)
end
fun probe_tanimoto_distance_bits(x : UInt8*, y : UInt8*, n : Int32, backend : SIMD::Backend) : Float64
  SIMD.tanimoto_distance_bits(Slice.new(x, n), Slice.new(y, n), backend: backend)
end
fun probe_tanimoto_distance_bits_u64(x : UInt64*, y : UInt64*, n : Int32, backend : SIMD::Backend) : Float64
  SIMD.tanimoto_distance_bits(Slice.new(x, n), Slice.new(y, n), backend: backend)
end
fun probe_l2_f32(x : Float32*, y : Float32*, n : Int32, backend : SIMD::Backend) : Float32
  SIMD.l2_f32(Slice.new(x, n), Slice.new(y, n), backend: backend)
end
fun probe_l2_f64(x : Float64*, y : Float64*, n : Int32, backend : SIMD::Backend) : Float64
  SIMD.l2_f64(Slice.new(x, n), Slice.new(y, n), backend: backend)
end
fun probe_cosine_distance_f32(x : Float32*, y : Float32*, n : Int32, backend : SIMD::Backend) : Float64
  SIMD.cosine_distance_f32(Slice.new(x, n), Slice.new(y, n), backend: backend)
end
fun probe_cosine_distance_f64(x : Float64*, y : Float64*, n : Int32, backend : SIMD::Backend) : Float64
  SIMD.cosine_distance_f64(Slice.new(x, n), Slice.new(y, n), backend: backend)
end
