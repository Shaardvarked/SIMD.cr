# Static Win64 preflight. Compiled by build.py from a clean snapshot.
require "../../../src/simd"

fun probe_fp16_to_f32(dst : Float32*, src : UInt16*, n : Int32, backend : SIMD::Backend) : Nil
  SIMD::FP16.to_f32(Slice.new(dst, n), Slice.new(src, n), backend: backend)
end

fun probe_fp16_from_f32(dst : UInt16*, src : Float32*, n : Int32, backend : SIMD::Backend) : Nil
  SIMD::FP16.from_f32(Slice.new(dst, n), Slice.new(src, n), backend: backend)
end

fun probe_fp16_dot_f32(a : UInt16*, b : UInt16*, n : Int32, backend : SIMD::Backend) : Float32
  SIMD::FP16.dot_f32(Slice.new(a, n), Slice.new(b, n), backend: backend)
end

fun probe_fp16_l2_squared_f32(a : UInt16*, b : UInt16*, n : Int32, backend : SIMD::Backend) : Float32
  SIMD::FP16.l2_squared_f32(Slice.new(a, n), Slice.new(b, n), backend: backend)
end

fun probe_fp16_add(dst : UInt16*, a : UInt16*, b : UInt16*, n : Int32, backend : SIMD::Backend) : Nil
  SIMD::FP16.add(Slice.new(dst, n), Slice.new(a, n), Slice.new(b, n), backend: backend)
end

fun probe_fp16_sub(dst : UInt16*, a : UInt16*, b : UInt16*, n : Int32, backend : SIMD::Backend) : Nil
  SIMD::FP16.sub(Slice.new(dst, n), Slice.new(a, n), Slice.new(b, n), backend: backend)
end

fun probe_fp16_mul(dst : UInt16*, a : UInt16*, b : UInt16*, n : Int32, backend : SIMD::Backend) : Nil
  SIMD::FP16.mul(Slice.new(dst, n), Slice.new(a, n), Slice.new(b, n), backend: backend)
end

fun probe_fp16_div(dst : UInt16*, a : UInt16*, b : UInt16*, n : Int32, backend : SIMD::Backend) : Nil
  SIMD::FP16.div(Slice.new(dst, n), Slice.new(a, n), Slice.new(b, n), backend: backend)
end

fun probe_fp16_fma(dst : UInt16*, a : UInt16*, b : UInt16*, c : UInt16*, n : Int32, backend : SIMD::Backend) : Nil
  SIMD::FP16.fma(Slice.new(dst, n), Slice.new(a, n), Slice.new(b, n), Slice.new(c, n), backend: backend)
end

fun probe_bf16_to_f32(dst : Float32*, src : UInt16*, n : Int32, backend : SIMD::Backend) : Nil
  SIMD::BF16.to_f32(Slice.new(dst, n), Slice.new(src, n), backend: backend)
end

fun probe_bf16_from_f32(dst : UInt16*, src : Float32*, n : Int32, backend : SIMD::Backend) : Nil
  SIMD::BF16.from_f32(Slice.new(dst, n), Slice.new(src, n), backend: backend)
end

fun probe_bf16_dot_f32(a : UInt16*, b : UInt16*, n : Int32, backend : SIMD::Backend) : Float32
  SIMD::BF16.dot_f32(Slice.new(a, n), Slice.new(b, n), backend: backend)
end

fun probe_bf16_l2_squared_f32(a : UInt16*, b : UInt16*, n : Int32, backend : SIMD::Backend) : Float32
  SIMD::BF16.l2_squared_f32(Slice.new(a, n), Slice.new(b, n), backend: backend)
end

fun probe_bf16_add(dst : UInt16*, a : UInt16*, b : UInt16*, n : Int32, backend : SIMD::Backend) : Nil
  SIMD::BF16.add(Slice.new(dst, n), Slice.new(a, n), Slice.new(b, n), backend: backend)
end

fun probe_bf16_sub(dst : UInt16*, a : UInt16*, b : UInt16*, n : Int32, backend : SIMD::Backend) : Nil
  SIMD::BF16.sub(Slice.new(dst, n), Slice.new(a, n), Slice.new(b, n), backend: backend)
end

fun probe_bf16_mul(dst : UInt16*, a : UInt16*, b : UInt16*, n : Int32, backend : SIMD::Backend) : Nil
  SIMD::BF16.mul(Slice.new(dst, n), Slice.new(a, n), Slice.new(b, n), backend: backend)
end

fun probe_bf16_div(dst : UInt16*, a : UInt16*, b : UInt16*, n : Int32, backend : SIMD::Backend) : Nil
  SIMD::BF16.div(Slice.new(dst, n), Slice.new(a, n), Slice.new(b, n), backend: backend)
end

fun probe_bf16_fma(dst : UInt16*, a : UInt16*, b : UInt16*, c : UInt16*, n : Int32, backend : SIMD::Backend) : Nil
  SIMD::BF16.fma(Slice.new(dst, n), Slice.new(a, n), Slice.new(b, n), Slice.new(c, n), backend: backend)
end
