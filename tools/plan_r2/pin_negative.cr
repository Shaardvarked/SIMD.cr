{% if flag?(:x86_64) %}
  # Negative features, stdlib Pointer#[] (as D7 would write it naively).
  @[NoInline]
  @[TargetFeature("-sse3")]
  def neg_sse2_idx(d : Pointer(Float32), a : Pointer(Float32), b : Pointer(Float32), n : Int32) : Nil
    i = 0
    while i < n
      d[i] = a[i] + b[i]
      i += 1
    end
  end

  # Negative features, primitives only (F1 option 1).
  @[NoInline]
  @[TargetFeature("-sse3")]
  def neg_sse2_prim(d : Pointer(Float32), a : Pointer(Float32), b : Pointer(Float32), n : Int32) : Nil
    i = 0_i64
    while i < n
      (d + i).value = (a + i).value + (b + i).value
      i &+= 1
    end
  end

  # X1: does -sse3 stop BMI2 (shlx) under --mcpu=x86-64-v4?
  @[NoInline]
  @[TargetFeature("-sse3")]
  def neg_sse2_shl(d : Pointer(UInt32), a : Pointer(UInt32), c : Pointer(UInt32), n : Int32) : Nil
    i = 0_i64
    while i < n
      x = (c + i).value
      (d + i).value = x >= 32_u32 ? 0_u32 : (a + i).value << x
      i &+= 1
    end
  end

  @[NoInline]
  @[TargetFeature("+avx2,-avx512f")]
  def neg_avx2_prim(d : Pointer(UInt8), a : Pointer(UInt8), b : Pointer(UInt8), n : Int32) : Nil
    i = 0_i64
    while i < n
      (d + i).value = (a + i).value &+ (b + i).value
      i &+= 1
    end
  end

  @[NoInline]
  @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl")]
  def pos_avx512_prim(d : Pointer(Float32), a : Pointer(Float32), b : Pointer(Float32), n : Int32) : Nil
    i = 0_i64
    while i < n
      (d + i).value = (a + i).value + (b + i).value
      i &+= 1
    end
  end
{% else %}
  @[NoInline]
  @[TargetFeature("-sve")]
  def neg_neon_idx(d : Pointer(Float32), a : Pointer(Float32), b : Pointer(Float32), n : Int32) : Nil
    i = 0
    while i < n
      d[i] = a[i] + b[i]
      i += 1
    end
  end

  @[NoInline]
  @[TargetFeature("-sve")]
  def neg_neon_prim(d : Pointer(Float32), a : Pointer(Float32), b : Pointer(Float32), n : Int32) : Nil
    i = 0_i64
    while i < n
      (d + i).value = (a + i).value + (b + i).value
      i &+= 1
    end
  end
{% end %}

# No @[TargetFeature]: inherits --mcpu (X1's "baseline" point).
@[NoInline]
def plain_base(d : Pointer(Float32), a : Pointer(Float32), b : Pointer(Float32), n : Int32) : Nil
  i = 0_i64
  while i < n
    (d + i).value = (a + i).value + (b + i).value
    i &+= 1
  end
end

n = ARGV.size + 64
fa = Pointer(Float32).malloc(n)
fd = Pointer(Float32).malloc(n)
ua = Pointer(UInt32).malloc(n)
ba = Pointer(UInt8).malloc(n)
{% if flag?(:x86_64) %}
  neg_sse2_idx(fd, fa, fa, n)
  neg_sse2_prim(fd, fa, fa, n)
  neg_sse2_shl(ua, ua, ua, n)
  neg_avx2_prim(ba, ba, ba, n)
  pos_avx512_prim(fd, fa, fa, n)
{% else %}
  neg_neon_idx(fd, fa, fa, n)
  neg_neon_prim(fd, fa, fa, n)
{% end %}
plain_base(fd, fa, fa, n)
puts fd[0]
