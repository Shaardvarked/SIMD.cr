# The one-count shift and rotate references with their guards inside the loop
# (src/simd/ops/shift_reduce.cr:22-51), as loop variants.
macro sra(name, feat)
  @[NoInline]
  {% if feat %} @[TargetFeature({{feat}})] {% end %}
  def {{name.id}}(d : Pointer(Int32), s : Pointer(Int32), count : UInt32, n : Int32) : Nil
    i = 0
    while i < n
      v = s[i]
      d[i] = count >= 32_u32 ? (v < 0 ? -1_i32 : 0_i32) : v >> count
      i += 1
    end
  end
end
macro rotl(name, feat)
  @[NoInline]
  {% if feat %} @[TargetFeature({{feat}})] {% end %}
  def {{name.id}}(d : Pointer(UInt32), s : Pointer(UInt32), count : UInt32, n : Int32) : Nil
    amount = count & 31_u32
    i = 0
    if amount == 0_u32
      while i < n
        d[i] = s[i]
        i += 1
      end
    else
      inverse = 32_u32 - amount
      while i < n
        d[i] = (s[i] << amount) | (s[i] >> inverse)
        i += 1
      end
    end
  end
end
macro shl(name, feat)
  @[NoInline]
  {% if feat %} @[TargetFeature({{feat}})] {% end %}
  def {{name.id}}(d : Pointer(UInt32), s : Pointer(UInt32), count : UInt32, n : Int32) : Nil
    i = 0
    while i < n
      d[i] = count >= 32_u32 ? 0_u32 : s[i] << count
      i += 1
    end
  end
end
sra sra_base, nil
rotl rotl_base, nil
shl shl_base, nil
{% if flag?(:x86_64) %}
sra sra_avx2, "+avx2"
rotl rotl_avx2, "+avx2"
shl shl_avx2, "+avx2"
{% end %}
def never_called_marker : Nil
  puts "NEVER_CALLED_MARKER_7c1"
end
n = ARGV.size + 64
i32 = Pointer(Int32).malloc(n)
u32 = Pointer(UInt32).malloc(n)
c = ARGV.size.to_u32 + 3
sra_base(i32, i32, c, n); rotl_base(u32, u32, c, n); shl_base(u32, u32, c, n)
{% if flag?(:x86_64) %} sra_avx2(i32, i32, c, n); rotl_avx2(u32, u32, c, n); shl_avx2(u32, u32, c, n) {% end %}
puts i32[0] + u32[0]
