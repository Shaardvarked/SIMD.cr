macro bound(name, type, feat)
  @[NoInline]
  {% if feat %} @[TargetFeature({{feat}})] {% end %}
  def {{name.id}}(l : Pointer({{type}}), h : Pointer({{type}}), n : Int32) : Int32?
    i = 0
    while i < n
      return i if l[i] > h[i]
      i += 1
    end
    nil
  end
end
bound first_invalid_u8_base, UInt8, nil
bound first_invalid_u8_avx2, UInt8, "+avx2"
bound first_invalid_i32_base, Int32, nil
n = ARGV.size + 64
p8 = Pointer(UInt8).malloc(n)
p32 = Pointer(Int32).malloc(n)
p first_invalid_u8_base(p8, p8 + 1, n - 1)
p first_invalid_u8_avx2(p8, p8 + 1, n - 1)
p first_invalid_i32_base(p32, p32 + 1, n - 1)
