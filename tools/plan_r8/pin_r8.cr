# Round 6, X6.1 and X6.2: which "operators" are stdlib methods that a
# @[TargetFeature] function can't inline under --mattr, and what a kernel
# tail that calls an @[AlwaysInline] baseline loop compiles to.
# Cross-compile with --release --emit asm for x86_64-unknown-linux-gnu, with
# and without --mattr=+popcnt, and read each function with pinscan_r7.py.

macro pair(name, type, bad, good)
  @[NoInline]
  @[TargetFeature("+avx2")]
  def bad_{{name.id}}(d : Pointer({{type}}), a : Pointer({{type}}), b : Pointer({{type}}), n : Int32) : Nil
    i = 0_i64
    while i < n
      x = (a + i).value
      y = (b + i).value
      (d + i).value = {{bad}}
      i &+= 1
    end
  end

  @[NoInline]
  @[TargetFeature("+avx2")]
  def good_{{name.id}}(d : Pointer({{type}}), a : Pointer({{type}}), b : Pointer({{type}}), n : Int32) : Nil
    i = 0_i64
    while i < n
      x = (a + i).value
      y = (b + i).value
      (d + i).value = {{good}}
      i &+= 1
    end
  end
end

pair bitnot_u8, UInt8, ~x, x ^ 0xff_u8
pair andnot_u32, UInt32, x & ~y, x & (y ^ 0xffff_ffff_u32)
pair absbits_u32, UInt32, x & ~0x8000_0000_u32, x & 0x7fff_ffff_u32
pair negwrap_i32, Int32, Int32.zero &- x, 0 &- x
pair avg_u32, UInt32, (x &+ y) // 2_u32, (x &+ y).unsafe_shr(1)
pair mulhigh_i16, Int16, Int16.new!((Int32.new(x) &* Int32.new(y)) >> 16), ((x.to_i32! &* y.to_i32!).unsafe_shr(16)).to_i16!

# The rotate's `amount == 0` copy guard compares pointers.
@[NoInline]
@[TargetFeature("+avx2")]
def bad_ptreq(d : Pointer(UInt32), a : Pointer(UInt32), n : Int32) : Nil
  return if d == a
  i = 0_i64
  while i < n
    (d + i).value = (a + i).value
    i &+= 1
  end
end

@[NoInline]
@[TargetFeature("+avx2")]
def good_ptreq(d : Pointer(UInt32), a : Pointer(UInt32), n : Int32) : Nil
  return if d.address == a.address
  i = 0_i64
  while i < n
    (d + i).value = (a + i).value
    i &+= 1
  end
end

# X6.2: an AVX2 kernel's tail through an @[AlwaysInline] baseline loop,
# against an inline primitive tail bounded by the lane count.
@[AlwaysInline]
def base_add_f32(d : Pointer(Float32), a : Pointer(Float32), b : Pointer(Float32), n : Int32) : Nil
  i = 0_i64
  while i < n
    (d + i).value = (a + i).value + (b + i).value
    i &+= 1
  end
end

@[NoInline]
@[TargetFeature("+avx2")]
def kern_tail_base(d : Pointer(Float32), a : Pointer(Float32), b : Pointer(Float32), n : Int32) : Nil
  i = 0_i64
  lim = (n & -8).to_i64
  while i < lim
    asm("vmovups ($1), %ymm0
         vaddps ($2), %ymm0, %ymm0
         vmovups %ymm0, ($0)" :: "r"(d + i), "r"(a + i), "r"(b + i) : "ymm0", "memory" : "volatile")
    i &+= 8
  end
  base_add_f32(d + i, a + i, b + i, (n &- i).to_i32!) if i < n
end

@[NoInline]
@[TargetFeature("+avx2")]
def kern_tail_inline(d : Pointer(Float32), a : Pointer(Float32), b : Pointer(Float32), n : Int32) : Nil
  i = 0_i64
  lim = (n & -8).to_i64
  while i < lim
    asm("vmovups ($1), %ymm0
         vaddps ($2), %ymm0, %ymm0
         vmovups %ymm0, ($0)" :: "r"(d + i), "r"(a + i), "r"(b + i) : "ymm0", "memory" : "volatile")
    i &+= 8
  end
  rem = (n &- i.to_i32!) & 7
  j = 0
  while j < rem
    (d + i).value = (a + i).value + (b + i).value
    i &+= 1
    j &+= 1
  end
end


@[NoInline]
@[TargetFeature("+avx2")]
def kern_tail_down(d : Pointer(Float32), a : Pointer(Float32), b : Pointer(Float32), n : Int32) : Nil
  i = 0_i64
  lim = (n & -8).to_i64
  while i < lim
    asm("vmovups ($1), %ymm0
         vaddps ($2), %ymm0, %ymm0
         vmovups %ymm0, ($0)" :: "r"(d + i), "r"(a + i), "r"(b + i) : "ymm0", "memory" : "volatile")
    i &+= 8
  end
  rem = n & 7
  while rem > 0
    (d + i).value = (a + i).value + (b + i).value
    i &+= 1
    rem &-= 1
  end
end

@[NoInline]
@[TargetFeature("+avx2")]
def kern_tail_unrolled(d : Pointer(Float32), a : Pointer(Float32), b : Pointer(Float32), n : Int32) : Nil
  i = 0_i64
  lim = (n & -8).to_i64
  while i < lim
    asm("vmovups ($1), %ymm0
         vaddps ($2), %ymm0, %ymm0
         vmovups %ymm0, ($0)" :: "r"(d + i), "r"(a + i), "r"(b + i) : "ymm0", "memory" : "volatile")
    i &+= 8
  end
  {% for k in 0...7 %}
    return if i >= n
    (d + i).value = (a + i).value + (b + i).value
    i &+= 1
  {% end %}
end

n = ARGV.size + 64
u8 = Pointer(UInt8).malloc(n)
u32 = Pointer(UInt32).malloc(n)
i32 = Pointer(Int32).malloc(n)
i16 = Pointer(Int16).malloc(n)
f = Pointer(Float32).malloc(n)
{% for k in %w(bad good) %}
  {{k.id}}_bitnot_u8(u8, u8, u8 + 1, n - 1)
  {{k.id}}_andnot_u32(u32, u32, u32 + 1, n - 1)
  {{k.id}}_absbits_u32(u32, u32, u32 + 1, n - 1)
  {{k.id}}_negwrap_i32(i32, i32, i32 + 1, n - 1)
  {{k.id}}_avg_u32(u32, u32, u32 + 1, n - 1)
  {{k.id}}_mulhigh_i16(i16, i16, i16 + 1, n - 1)
  {{k.id}}_ptreq(u32, u32 + 1, n - 1)
{% end %}
kern_tail_base(f, f, f + 1, n - 1)
kern_tail_inline(f, f, f + 1, n - 1)
kern_tail_down(f, f, f + 1, n - 1)
kern_tail_unrolled(f, f, f + 1, n - 1)
puts u8[0], u32[0], i32[0], i16[0], f[0]
