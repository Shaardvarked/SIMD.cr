macro vshl(name, feat, hoisted)
  @[NoInline]
  {% if feat %} @[TargetFeature({{feat}})] {% end %}
  def {{name.id}}(d : Pointer(UInt32), s : Pointer(UInt32), c : Pointer(UInt32), n : Int32) : Nil
    i = 0
    while i < n
      {% if hoisted %}
        v = s[i]
        k = c[i]
        d[i] = k >= 32 ? 0_u32 : v << k
      {% else %}
        d[i] = c[i] >= 32 ? 0_u32 : s[i] << c[i]
      {% end %}
      i += 1
    end
  end
end
macro minnum(name, feat)
  @[NoInline]
  {% if feat %} @[TargetFeature({{feat}})] {% end %}
  def {{name.id}}(d : Pointer(Float64), a : Pointer(Float64), b : Pointer(Float64), n : Int32) : Nil
    i = 0
    while i < n
      x, y = a[i], b[i]
      d[i] = if y.nan?
               x
             elsif x.nan?
               y
             elsif x == y
               (x.unsafe_as(UInt64) | y.unsafe_as(UInt64)).unsafe_as(Float64)
             elsif x < y
               x
             else
               y
             end
      i += 1
    end
  end
end
macro avgfloor(name, feat)
  @[NoInline]
  {% if feat %} @[TargetFeature({{feat}})] {% end %}
  def {{name.id}}(d : Pointer(UInt8), a : Pointer(UInt8), b : Pointer(UInt8), n : Int32) : Nil
    i = 0
    while i < n
      d[i] = UInt8.new((a[i].to_u32 + b[i].to_u32) // 2_u32)
      i += 1
    end
  end
end
vshl vshl_verbatim_base, nil, false
vshl vshl_hoisted_base, nil, true
minnum minnum64_base, nil
{% if flag?(:x86_64) %}
vshl vshl_verbatim_avx2, "+avx2", false
vshl vshl_hoisted_avx2, "+avx2", true
minnum minnum64_avx2, "+avx2"
avgfloor avgfloor_avx512, "+avx512f,+avx512bw,+avx512dq,+avx512vl"
{% end %}
n = ARGV.size + 64
u = Pointer(UInt32).malloc(n)
f = Pointer(Float64).malloc(n)
b = Pointer(UInt8).malloc(n)
vshl_verbatim_base(u, u, u + 1, n - 1); vshl_hoisted_base(u, u, u + 1, n - 1); minnum64_base(f, f, f + 1, n - 1)
{% if flag?(:x86_64) %} vshl_verbatim_avx2(u, u, u + 1, n - 1); vshl_hoisted_avx2(u, u, u + 1, n - 1); minnum64_avx2(f, f, f + 1, n - 1); avgfloor_avx512(b, b, b + 1, n - 1) {% end %}
puts u[0] + f[0] + b[0]
