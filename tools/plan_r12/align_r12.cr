# Round 10 (X10b.2): typed loads promise natural alignment; loads through
# llvm.memcpy promise 1. Cross-compile with --release --emit llvm-ir and
# --emit asm for x86_64 (default and --mattr=+popcnt) and aarch64; compare
# the IR alignments and the vector code.
macro ld(p, t)
  begin
    %x = uninitialized {{t}}
    LibIntrinsics.memcpy(pointerof(%x).as(Void*), ({{p}}).as(Void*), sizeof({{t}}).to_u64!, false)
    %x
  end
end

macro st(p, t, v)
  begin
    %y = ({{v}}).as({{t}})
    LibIntrinsics.memcpy(({{p}}).as(Void*), pointerof(%y).as(Void*), sizeof({{t}}).to_u64!, false)
  end
end

macro variants(feat, sfx)
  @[NoInline]
  {% if feat %} @[TargetFeature({{feat}}, cpu: "x86-64")] {% end %}
  def typed_{{sfx.id}}(d : Pointer(Int32), v : Pointer(Int32), l : Pointer(Int32), h : Pointer(Int32), n : Int64) : Nil
    i = 0_i64
    while i < n
      x = (v + i).value
      lo = (l + i).value
      hi = (h + i).value
      t = x < lo ? lo : x
      (d + i).value = t > hi ? hi : t
      i &+= 1
    end
  end

  @[NoInline]
  {% if feat %} @[TargetFeature({{feat}}, cpu: "x86-64")] {% end %}
  def unal_{{sfx.id}}(d : Pointer(Int32), v : Pointer(Int32), l : Pointer(Int32), h : Pointer(Int32), n : Int64) : Nil
    i = 0_i64
    while i < n
      x = ld(v + i, Int32)
      lo = ld(l + i, Int32)
      hi = ld(h + i, Int32)
      t = x < lo ? lo : x
      st(d + i, Int32, t > hi ? hi : t)
      i &+= 1
    end
  end
end

variants nil, base
{% if flag?(:x86_64) %}
  variants "+sse4.1", sse41
  variants "+avx2", avx2
{% end %}

n = (ARGV.size + 64).to_i64
b = Pointer(UInt8).malloc(n * 16 + 16)
d = (b + 1).as(Pointer(Int32))
v = (b + 4 * n + 2).as(Pointer(Int32))
l = (b + 8 * n + 3).as(Pointer(Int32))
h = (b + 12 * n + 5).as(Pointer(Int32))
n.times { |i| v[i] = i.to_i32 - 30; l[i] = -10; h[i] = 10 }
typed_base(d, v, l, h, n); t0 = d[3]
unal_base(d, v, l, h, n); u0 = d[3]
{% if flag?(:x86_64) %}
  typed_sse41(d, v, l, h, n); unal_sse41(d, v, l, h, n)
  typed_avx2(d, v, l, h, n); unal_avx2(d, v, l, h, n)
{% end %}
puts t0, u0, d[n - 1]
