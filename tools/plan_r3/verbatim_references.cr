# Verbatim Scalar bodies (src/simd/backends/scalar/numeric.cr:80-84,
# src/simd/ops/integer_helpers.cr:7), as pointer loops.
macro sat(name, feat)
  @[NoInline]
  {% if feat %} @[TargetFeature({{feat}})] {% end %}
  def {{name.id}}(d : Pointer(UInt8), a : Pointer(UInt8), b : Pointer(UInt8), n : Int32) : Nil
    i = 0
    while i < n
      sum = a[i].to_i32 + b[i].to_i32
      d[i] = sum.clamp(UInt8::MIN.to_i32, UInt8::MAX.to_i32).to_u8
      i += 1
    end
  end
end
macro avg(name, feat)
  @[NoInline]
  {% if feat %} @[TargetFeature({{feat}})] {% end %}
  def {{name.id}}(d : Pointer(UInt8), a : Pointer(UInt8), b : Pointer(UInt8), n : Int32) : Nil
    i = 0
    while i < n
      d[i] = UInt8.new((a[i].to_u32 + b[i].to_u32 + 1_u32) // 2_u32)
      i += 1
    end
  end
end
sat sat_base, nil
sat sat_avx2, "+avx2"
sat sat_avx512, "+avx512f,+avx512bw,+avx512dq,+avx512vl"
avg avg_base, nil
avg avg_avx2, "+avx2"
avg avg_avx512, "+avx512f,+avx512bw,+avx512dq,+avx512vl"
n = ARGV.size + 64
p = Pointer(UInt8).malloc(n)
sat_base(p, p, p + 1, n - 1); sat_avx2(p, p, p + 1, n - 1); sat_avx512(p, p, p + 1, n - 1)
avg_base(p, p, p + 1, n - 1); avg_avx2(p, p, p + 1, n - 1); avg_avx512(p, p, p + 1, n - 1)
puts p[0]
