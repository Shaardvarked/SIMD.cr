# Round 5, X5.1: positive @[TargetFeature] strings under --mattr and --mcpu.
# Each op is written two ways: ordinary Crystal (Pointer#[], Math.sqrt,
# unsafe_as), and primitives ((p + i).value, the LLVM sqrt intrinsic).
# Cross-compile with --release --emit asm for x86_64-unknown-linux-gnu and
# read each function with pinscan_r7.py.

lib LibIntrinsics
  fun sqrt_f32 = "llvm.sqrt.f32"(x : Float32) : Float32
end

macro variants(fs, sfx)
  {% attrs = fs ? "@[TargetFeature(#{fs})]".id : "".id %}

  @[NoInline]
  {{attrs}}
  def ord_add_f32_{{sfx.id}}(d : Pointer(Float32), a : Pointer(Float32), b : Pointer(Float32), n : Int32) : Nil
    i = 0
    while i < n
      d[i] = a[i] + b[i]
      i += 1
    end
  end

  @[NoInline]
  {{attrs}}
  def prim_add_f32_{{sfx.id}}(d : Pointer(Float32), a : Pointer(Float32), b : Pointer(Float32), n : Int32) : Nil
    i = 0_i64
    while i < n
      (d + i).value = (a + i).value + (b + i).value
      i &+= 1
    end
  end

  @[NoInline]
  {{attrs}}
  def ord_mul_i32_{{sfx.id}}(d : Pointer(Int32), a : Pointer(Int32), b : Pointer(Int32), n : Int32) : Nil
    i = 0
    while i < n
      d[i] = a[i] &* b[i]
      i += 1
    end
  end

  @[NoInline]
  {{attrs}}
  def prim_mul_i32_{{sfx.id}}(d : Pointer(Int32), a : Pointer(Int32), b : Pointer(Int32), n : Int32) : Nil
    i = 0_i64
    while i < n
      (d + i).value = (a + i).value &* (b + i).value
      i &+= 1
    end
  end

  @[NoInline]
  {{attrs}}
  def ord_sqrt_f32_{{sfx.id}}(d : Pointer(Float32), a : Pointer(Float32), n : Int32) : Nil
    i = 0
    while i < n
      d[i] = ::Math.sqrt(a[i])
      i += 1
    end
  end

  @[NoInline]
  {{attrs}}
  def prim_sqrt_f32_{{sfx.id}}(d : Pointer(Float32), a : Pointer(Float32), n : Int32) : Nil
    i = 0_i64
    while i < n
      (d + i).value = LibIntrinsics.sqrt_f32((a + i).value)
      i &+= 1
    end
  end

  @[NoInline]
  {{attrs}}
  def ord_absbits_f32_{{sfx.id}}(d : Pointer(Float32), a : Pointer(Float32), n : Int32) : Nil
    i = 0
    while i < n
      d[i] = (a[i].unsafe_as(UInt32) & 0x7fff_ffff_u32).unsafe_as(Float32)
      i += 1
    end
  end

  @[NoInline]
  {{attrs}}
  def prim_absbits_f32_{{sfx.id}}(d : Pointer(Float32), a : Pointer(Float32), n : Int32) : Nil
    du = d.as(Pointer(UInt32))
    au = a.as(Pointer(UInt32))
    i = 0_i64
    while i < n
      (du + i).value = (au + i).value & 0x7fff_ffff_u32
      i &+= 1
    end
  end
end

variants(nil, "base")
variants("+sse4.1", "sse41")
variants("+avx2", "avx2")
variants("+avx512f,+avx512bw,+avx512dq,+avx512vl", "avx512")
variants("+avx512f,+avx512bw,+avx512dq,+avx512vl,-prefer-256-bit", "avx512w")

n = ARGV.size + 64
f = Pointer(Float32).malloc(n)
g = Pointer(Int32).malloc(n)
{% for sfx in %w(base sse41 avx2 avx512 avx512w) %}
  ord_add_f32_{{sfx.id}}(f, f, f + 1, n - 1)
  prim_add_f32_{{sfx.id}}(f, f, f + 1, n - 1)
  ord_mul_i32_{{sfx.id}}(g, g, g + 1, n - 1)
  prim_mul_i32_{{sfx.id}}(g, g, g + 1, n - 1)
  ord_sqrt_f32_{{sfx.id}}(f, f + 1, n - 1)
  prim_sqrt_f32_{{sfx.id}}(f, f + 1, n - 1)
  ord_absbits_f32_{{sfx.id}}(f, f + 1, n - 1)
  prim_absbits_f32_{{sfx.id}}(f, f + 1, n - 1)
{% end %}
puts f[0], g[0]
