# Round 15 re-check (X15.8, X15.11, X15.13): r17's probe with the UInt16
# averages' inputs moved one element on, so no input partially overlaps the
# destination (API section 2), and a cold @[NoInline] wrapper around the
# baseline shift. Cross-compile with --release --emit asm for
# x86_64-unknown-linux-gnu and x86_64-pc-windows-msvc; count_r19.py reads it.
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
  # The one-count shift left, guard inside the loop (X11.18).
  {% if feat %} @[NoInline] {% else %} @[AlwaysInline] {% end %}
  {% if feat %} @[TargetFeature({{feat}}, cpu: "x86-64")] {% end %}
  def shl_{{sfx.id}}(d : Pointer(UInt32), s : Pointer(UInt32), count : UInt32, n : Int64) : Nil
    i = 0_i64
    while i < n
      v = ld(s + i, UInt32)
      st(d + i, UInt32, count >= 32_u32 ? 0_u32 : v.unsafe_shl(count))
      i &+= 1
    end
  end

  # The rotate left, its amount == 0 guard inside the loop (X11.28).
  {% if feat %} @[NoInline] {% else %} @[AlwaysInline] {% end %}
  {% if feat %} @[TargetFeature({{feat}}, cpu: "x86-64")] {% end %}
  def rotl_{{sfx.id}}(d : Pointer(UInt32), s : Pointer(UInt32), count : UInt32, n : Int64) : Nil
    amount = count & 31_u32
    inverse = 32_u32 &- amount
    i = 0_i64
    while i < n
      v = ld(s + i, UInt32)
      st(d + i, UInt32, amount == 0_u32 ? v : (v.unsafe_shl(amount) | v.unsafe_shr(inverse)))
      i &+= 1
    end
  end

  # average_floor and average_ceil on UInt8 (X11.27).
  {% if feat %} @[NoInline] {% else %} @[AlwaysInline] {% end %}
  {% if feat %} @[TargetFeature({{feat}}, cpu: "x86-64")] {% end %}
  def avgf_{{sfx.id}}(d : Pointer(UInt16), a : Pointer(UInt16), b : Pointer(UInt16), n : Int64) : Nil
    i = 0_i64
    while i < n
      x = ld(a + i, UInt16)
      y = ld(b + i, UInt16)
      st(d + i, UInt16, (x.to_u32! &+ y.to_u32!).unsafe_shr(1).to_u16!)
      i &+= 1
    end
  end

  {% if feat %} @[NoInline] {% else %} @[AlwaysInline] {% end %}
  {% if feat %} @[TargetFeature({{feat}}, cpu: "x86-64")] {% end %}
  def avgc_{{sfx.id}}(d : Pointer(UInt16), a : Pointer(UInt16), b : Pointer(UInt16), n : Int64) : Nil
    i = 0_i64
    while i < n
      x = ld(a + i, UInt16)
      y = ld(b + i, UInt16)
      st(d + i, UInt16, (x.to_u32! &+ y.to_u32! &+ 1_u32).unsafe_shr(1).to_u16!)
      i &+= 1
    end
  end

  # clamp, max then min, for the AVX-512 alignment check (X11.28).
  {% if feat %} @[NoInline] {% else %} @[AlwaysInline] {% end %}
  {% if feat %} @[TargetFeature({{feat}}, cpu: "x86-64")] {% end %}
  def clamp_{{sfx.id}}(d : Pointer(Int32), v : Pointer(Int32), l : Pointer(Int32), h : Pointer(Int32), n : Int64) : Nil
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

# The checker's callers: one positional @[NoInline] function per baseline body.
@[NoInline]
def call_shl_base(d : Pointer(UInt32), s : Pointer(UInt32), c : UInt32, n : Int64) : Nil
  shl_base(d, s, c, n)
end

@[NoInline]
def call_rotl_base(d : Pointer(UInt32), s : Pointer(UInt32), c : UInt32, n : Int64) : Nil
  rotl_base(d, s, c, n)
end

@[NoInline]
def call_avgf_base(d : Pointer(UInt16), a : Pointer(UInt16), b : Pointer(UInt16), n : Int64) : Nil
  avgf_base(d, a, b, n)
end

@[NoInline]
def call_avgc_base(d : Pointer(UInt16), a : Pointer(UInt16), b : Pointer(UInt16), n : Int64) : Nil
  avgc_base(d, a, b, n)
end

@[NoInline]
def call_clamp_base(d : Pointer(Int32), v : Pointer(Int32), l : Pointer(Int32), h : Pointer(Int32), n : Int64) : Nil
  clamp_base(d, v, l, h, n)
end

# X15.8: a cold entry point. A positional @[NoInline] wrapper around the
# same @[AlwaysInline] baseline body, which inlines into it, so the wrapper
# is a body of its own for the checker to read, not a transfer to one.
@[NoInline]
def shl_base_cold(d : Pointer(UInt32), s : Pointer(UInt32), c : UInt32, n : Int64) : Nil
  shl_base(d, s, c, n)
end

{% if flag?(:x86_64) %}
  variants "+avx2", avx2
  variants "+avx512f,+avx512bw,+avx512dq,+avx512vl", avx512
{% end %}

n = (ARGV.size + 64).to_i64
c = (ARGV.size + 3).to_u32
buf = Pointer(UInt8).malloc(n * 16 + 16)
(n * 16 + 16).times { |k| buf[k] = (k &* 7).to_u8! }
d32 = (buf + 1).as(Pointer(UInt32))
s32 = (buf + 4 * n + 2).as(Pointer(UInt32))
call_shl_base(d32, s32, c, n); call_rotl_base(d32, s32, c, n); shl_base_cold(d32, s32, c, n)
w = buf.as(Pointer(UInt16)); call_avgf_base(w + 1, w + n + 1, w + 2 * n + 1, n); call_avgc_base(w + 1, w + n + 1, w + 2 * n + 1, n)
i32 = (buf + 1).as(Pointer(Int32))
call_clamp_base(i32, i32 + n, i32 + 2 * n, i32 + 3 * n, n)
{% if flag?(:x86_64) %}
  shl_avx2(d32, s32, c, n); rotl_avx2(d32, s32, c, n)
  avgf_avx2(w + 1, w + n + 1, w + 2 * n + 1, n); avgc_avx2(w + 1, w + n + 1, w + 2 * n + 1, n)
  clamp_avx2(i32, i32 + n, i32 + 2 * n, i32 + 3 * n, n)
  shl_avx512(d32, s32, c, n); rotl_avx512(d32, s32, c, n)
  avgf_avx512(w + 1, w + n + 1, w + 2 * n + 1, n); avgc_avx512(w + 1, w + n + 1, w + 2 * n + 1, n)
  clamp_avx512(i32, i32 + n, i32 + 2 * n, i32 + 3 * n, n)
{% end %}
puts ld(d32 + 3_i64, UInt32)
