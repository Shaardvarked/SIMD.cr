macro bound(name, type, feat)
  @[NoInline]
  {% if feat %} @[TargetFeature({{feat}})] {% end %}
  def {{name.id}}(l : Pointer({{type}}), h : Pointer({{type}}), n : Int32) : Int32?
    bad = 0_u8
    i = 0
    while i < n
      bad |= (l[i] > h[i] ? 1_u8 : 0_u8)
      i += 1
    end
    return nil if bad == 0
    i = 0
    while i < n
      return i if l[i] > h[i]
      i += 1
    end
    nil
  end
end
{% if flag?(:x86_64) %}
bound any_u8_avx2, UInt8, "+avx2"
{% end %}
bound any_u8_base, UInt8, nil
bound any_i32_base, Int32, nil
n = ARGV.size + 64
p8 = Pointer(UInt8).malloc(n)
p32 = Pointer(Int32).malloc(n)
{% if flag?(:x86_64) %} p any_u8_avx2(p8, p8 + 1, n - 1) {% end %}
p any_u8_base(p8, p8 + 1, n - 1)
p any_i32_base(p32, p32 + 1, n - 1)
