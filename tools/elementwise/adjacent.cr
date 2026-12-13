# Compile-only probes for mixed widths, masks, sums and byte scans.
require "../../src/simd"

fun check_mul_widened_Int16(d : Int32*, x : Int16*, y : Int16*, n : Int32, b : SIMD::Backend) : Void
  SIMD.mul_widened(Slice.new(d, n), Slice.new(x, n), Slice.new(y, n), backend: b)
  nil
end

fun check_narrow_saturating_Int16(d : Int8*, x : Int16*, n : Int32, b : SIMD::Backend) : Void
  SIMD.narrow_saturating(Slice.new(d, n), Slice.new(x, n), backend: b)
  nil
end

fun check_mul_widened_UInt16(d : UInt32*, x : UInt16*, y : UInt16*, n : Int32, b : SIMD::Backend) : Void
  SIMD.mul_widened(Slice.new(d, n), Slice.new(x, n), Slice.new(y, n), backend: b)
  nil
end

fun check_narrow_saturating_UInt16(d : UInt8*, x : UInt16*, n : Int32, b : SIMD::Backend) : Void
  SIMD.narrow_saturating(Slice.new(d, n), Slice.new(x, n), backend: b)
  nil
end

fun check_pack_mask_u16(d : UInt8*, x : UInt16*, m : Int32, n : Int32, b : SIMD::Backend) : Void
  SIMD.pack_mask_u16(Slice.new(d, m), Slice.new(x, n), backend: b)
  nil
end

fun check_unpack_mask_u16(d : UInt16*, x : UInt8*, m : Int32, n : Int32, b : SIMD::Backend) : Void
  SIMD.unpack_mask_u16(Slice.new(d, n), Slice.new(x, m), backend: b)
  nil
end

fun check_select_mask_packed_u16(d : UInt16*, x : UInt8*, y : UInt16*, z : UInt16*, m : Int32, n : Int32, b : SIMD::Backend) : Void
  SIMD.select_mask_packed_u16(Slice.new(d, n), Slice.new(x, m), Slice.new(y, n), Slice.new(z, n), backend: b)
  nil
end

fun check_sum_Float32(x : Float32*, n : Int32, b : SIMD::Backend) : Float32
  SIMD.sum(Slice.new(x, n), backend: b)
end

fun check_sum_Float64(x : Float64*, n : Int32, b : SIMD::Backend) : Float64
  SIMD.sum(Slice.new(x, n), backend: b)
end

fun check_sum_Int16(x : Int16*, n : Int32, b : SIMD::Backend) : Int64
  SIMD.sum_widened(Slice.new(x, n), backend: b)
end

fun check_sum_UInt8(x : UInt8*, n : Int32, b : SIMD::Backend) : UInt64
  SIMD.sum_widened(Slice.new(x, n), backend: b)
end

fun check_count_byte(x : UInt8*, c : UInt8, n : Int32, b : SIMD::Backend) : Int32
  SIMD.count_byte(Slice.new(x, n), c, backend: b)
end

fun check_find_byte(x : UInt8*, c : UInt8, n : Int32, b : SIMD::Backend) : Int32
  SIMD.find_byte(Slice.new(x, n), c, backend: b) || -1
end

fun check_first_non_ascii(x : UInt8*, n : Int32, b : SIMD::Backend) : Int32
  SIMD.first_non_ascii(Slice.new(x, n), backend: b) || -1
end
