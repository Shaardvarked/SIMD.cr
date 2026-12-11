# Round 8 (X8.1, X8.3, X8.5). Cross-compile with --release --emit asm for
# x86_64-unknown-linux-gnu (default target, and --mattr=+popcnt) and for
# aarch64-unknown-linux-gnu, and read with scan_r10.py.

# X8.1: clamp's body, D7 item 1 primitives, every element loaded first.
# nested: the Scalar source's `x < lo ? lo : x > hi ? hi : x`.
# twostep: `t = x < lo ? lo : x`, then `t > hi ? hi : t` (max, then min).
macro clamp_pair(tag, type, feat)
  @[NoInline]
  {% if feat %} @[TargetFeature({{feat}})] {% end %}
  def clamp_nested_{{tag.id}}(d : Pointer({{type}}), v : Pointer({{type}}), l : Pointer({{type}}), h : Pointer({{type}}), n : Int64) : Nil
    i = 0_i64
    while i < n
      x = (v + i).value
      lo = (l + i).value
      hi = (h + i).value
      (d + i).value = x < lo ? lo : (x > hi ? hi : x)
      i &+= 1
    end
  end

  @[NoInline]
  {% if feat %} @[TargetFeature({{feat}})] {% end %}
  def clamp_twostep_{{tag.id}}(d : Pointer({{type}}), v : Pointer({{type}}), l : Pointer({{type}}), h : Pointer({{type}}), n : Int64) : Nil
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
end

{% for t in [Int8, UInt8, Int16, UInt16, Int32, UInt32] %}
  {% for f in [{"base", nil}, {"sse41", "+sse4.1"}, {"avx2", "+avx2"}, {"avx512", "+avx512f,+avx512bw,+avx512dq,+avx512vl"}] %}
    {% if f[1] == nil || flag?(:x86_64) %}
      clamp_pair {{t.stringify.downcase + "_" + f[0]}}, {{t}}, {{f[1]}}
    {% end %}
  {% end %}
{% end %}

# X8.3: min_num / max_num, one ternary store on the bits, and an if/elsif
# body with a store in each arm.
macro minmax(tag, ftype, btype, op, cmp, feat)
  @[NoInline]
  {% if feat %} @[TargetFeature({{feat}})] {% end %}
  def mm_tern_{{tag.id}}(d : Pointer({{ftype}}), a : Pointer({{ftype}}), b : Pointer({{ftype}}), n : Int64) : Nil
    ab = a.as(Pointer({{btype}}))
    bb = b.as(Pointer({{btype}}))
    db = d.as(Pointer({{btype}}))
    i = 0_i64
    while i < n
      x = (a + i).value
      y = (b + i).value
      xb = (ab + i).value
      yb = (bb + i).value
      (db + i).value = y != y ? xb : (x != x ? yb : (x == y ? (xb {{op.id}} yb) : (x {{cmp.id}} y ? xb : yb)))
      i &+= 1
    end
  end

  @[NoInline]
  {% if feat %} @[TargetFeature({{feat}})] {% end %}
  def mm_arms_{{tag.id}}(d : Pointer({{ftype}}), a : Pointer({{ftype}}), b : Pointer({{ftype}}), n : Int64) : Nil
    ab = a.as(Pointer({{btype}}))
    bb = b.as(Pointer({{btype}}))
    db = d.as(Pointer({{btype}}))
    i = 0_i64
    while i < n
      x = (a + i).value
      y = (b + i).value
      xb = (ab + i).value
      yb = (bb + i).value
      if y != y
        (db + i).value = xb
      elsif x != x
        (db + i).value = yb
      elsif x == y
        (db + i).value = xb {{op.id}} yb
      elsif x {{cmp.id}} y
        (db + i).value = xb
      else
        (db + i).value = yb
      end
      i &+= 1
    end
  end
end

{% for e in [{"f32", Float32, UInt32}, {"f64", Float64, UInt64}] %}
  {% for m in [{"min", "|", "<"}, {"max", "&", ">"}] %}
    {% for f in [{"base", nil}, {"avx2", "+avx2"}, {"avx512", "+avx512f,+avx512bw,+avx512dq,+avx512vl"}] %}
      {% if f[1] == nil || flag?(:x86_64) %}
        minmax {{m[0] + "_" + e[0] + "_" + f[0]}}, {{e[1]}}, {{e[2]}}, {{m[1]}}, {{m[2]}}, {{f[1]}}
      {% end %}
    {% end %}
  {% end %}
{% end %}

# X8.5: what an unattributed @[NoInline] wrapper does with each kind of
# implementation.
@[AlwaysInline]
def loop_base_add(d : Pointer(Float32), a : Pointer(Float32), b : Pointer(Float32), n : Int64) : Nil
  i = 0_i64
  while i < n
    (d + i).value = (a + i).value + (b + i).value
    i &+= 1
  end
end

{% if flag?(:x86_64) %}
  @[TargetFeature("+avx2")]
  def loop_avx2_add(d : Pointer(Float32), a : Pointer(Float32), b : Pointer(Float32), n : Int64) : Nil
    i = 0_i64
    while i < n
      (d + i).value = (a + i).value + (b + i).value
      i &+= 1
    end
  end

  @[NoInline]
  def wrap_avx2(d : Pointer(Float32), a : Pointer(Float32), b : Pointer(Float32), n : Int64) : Nil
    loop_avx2_add(d, a, b, n)
  end
{% end %}

@[NoInline]
def wrap_base(d : Pointer(Float32), a : Pointer(Float32), b : Pointer(Float32), n : Int64) : Nil
  loop_base_add(d, a, b, n)
end

n = (ARGV.size + 64).to_i64
{% for t in [Int8, UInt8, Int16, UInt16, Int32, UInt32] %}
  p_{{t.id.downcase}} = Pointer({{t}}).malloc(n + 3)
  {% for f in ["base", "sse41", "avx2", "avx512"] %}
    {% if f == "base" || flag?(:x86_64) %}
      clamp_nested_{{(t.stringify.downcase + "_" + f).id}}(p_{{t.id.downcase}}, p_{{t.id.downcase}} + 1, p_{{t.id.downcase}} + 2, p_{{t.id.downcase}} + 3, n)
      clamp_twostep_{{(t.stringify.downcase + "_" + f).id}}(p_{{t.id.downcase}}, p_{{t.id.downcase}} + 1, p_{{t.id.downcase}} + 2, p_{{t.id.downcase}} + 3, n)
    {% end %}
  {% end %}
  puts p_{{t.id.downcase}}[0]
{% end %}
pf32 = Pointer(Float32).malloc(n + 2)
pf64 = Pointer(Float64).malloc(n + 2)
{% for e in ["f32", "f64"] %}
  {% for m in ["min", "max"] %}
    {% for f in ["base", "avx2", "avx512"] %}
      {% if f == "base" || flag?(:x86_64) %}
        mm_tern_{{(m + "_" + e + "_" + f).id}}(p{{e.id}}, p{{e.id}} + 1, p{{e.id}} + 2, n)
        mm_arms_{{(m + "_" + e + "_" + f).id}}(p{{e.id}}, p{{e.id}} + 1, p{{e.id}} + 2, n)
      {% end %}
    {% end %}
  {% end %}
{% end %}
wrap_base(pf32, pf32 + 1, pf32 + 2, n)
{% if flag?(:x86_64) %} wrap_avx2(pf32, pf32 + 1, pf32 + 2, n) {% end %}
puts pf32[0], pf64[0]
