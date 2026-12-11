@[NoInline]
def ref_adds_u8(d : Pointer(UInt8), a : Pointer(UInt8), b : Pointer(UInt8), n : Int32) : Nil
  i = 0_i64
  while i < n
    sum = (a + i).value.to_i32! &+ (b + i).value.to_i32!
    (d + i).value = (sum < 0 ? 0 : sum > 255 ? 255 : sum).to_u8!
    i &+= 1
  end
end
@[NoInline]
def ref_avg_u8(d : Pointer(UInt8), a : Pointer(UInt8), b : Pointer(UInt8), n : Int32) : Nil
  i = 0_i64
  while i < n
    (d + i).value = ((a + i).value.to_u32! &+ (b + i).value.to_u32! &+ 1_u32).unsafe_div(2_u32).to_u8!
    i &+= 1
  end
end
n = ARGV.size + 64
p = Pointer(UInt8).malloc(n)
ref_adds_u8(p, p, p + 1, n - 1)
ref_avg_u8(p, p, p + 1, n - 1)
puts p[0]
