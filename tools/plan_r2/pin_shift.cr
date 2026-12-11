@[NoInline]
@[TargetFeature("-sse3")]
def neg_sse2_shl(d : Pointer(UInt32), a : Pointer(UInt32), c : Pointer(UInt32), n : Int32) : Nil
  i = 0_i64
  while i < n
    x = (c + i).value
    (d + i).value = x >= 32_u32 ? 0_u32 : (a + i).value.unsafe_shl(x)
    i &+= 1
  end
end

@[NoInline]
@[TargetFeature("+avx2,-avx512f")]
def neg_avx2_prim(d : Pointer(UInt32), a : Pointer(UInt32), c : Pointer(UInt32), n : Int32) : Nil
  i = 0_i64
  while i < n
    x = (c + i).value
    (d + i).value = x >= 32_u32 ? 0_u32 : (a + i).value.unsafe_shl(x)
    i &+= 1
  end
end
n = ARGV.size + 64
u = Pointer(UInt32).malloc(n)
neg_sse2_shl(u, u, u, n)
neg_avx2_prim(u, u, u, n)
puts u[0]
