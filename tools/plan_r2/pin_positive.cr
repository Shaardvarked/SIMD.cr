{% if flag?(:x86_64) %}
  @[NoInline]
  @[TargetFeature("+avx2")]
  def pos_avx2_idx(d : Pointer(Float32), a : Pointer(Float32), b : Pointer(Float32), n : Int32) : Nil
    i = 0
    while i < n
      x, y = a[i], b[i]
      d[i] = if y.nan?
               x
             elsif x.nan?
               y
             elsif x == y
               (x.unsafe_as(UInt32) | y.unsafe_as(UInt32)).unsafe_as(Float32)
             elsif x < y
               x
             else
               y
             end
      i += 1
    end
  end

  @[NoInline]
  @[TargetFeature("+sse4.1")]
  def pos_sse41_shl(d : Pointer(UInt32), a : Pointer(UInt32), c : UInt32, n : Int32) : Nil
    i = 0
    while i < n
      d[i] = a[i] << c
      i += 1
    end
  end
{% end %}

@[NoInline]
def plain_idx(d : Pointer(Float32), a : Pointer(Float32), b : Pointer(Float32), n : Int32) : Nil
  i = 0
  while i < n
    x, y = a[i], b[i]
    d[i] = y.nan? ? x : x.nan? ? y : x < y ? x : y
    i += 1
  end
end

n = ARGV.size + 64
f = Pointer(Float32).malloc(n)
u = Pointer(UInt32).malloc(n)
{% if flag?(:x86_64) %}
  pos_avx2_idx(f, f, f + 1, n - 1)
  pos_sse41_shl(u, u, 3_u32, n)
{% end %}
plain_idx(f, f, f + 1, n - 1)
puts f[0]
