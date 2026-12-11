@[NoInline]
def ref_add(d : Pointer(Float32), a : Pointer(Float32), b : Pointer(Float32), n : Int32) : Nil
  i = 0_i64
  while i < n
    (d + i).value = (a + i).value + (b + i).value
    i &+= 1
  end
end
n = ARGV.size + 64
p = Pointer(Float32).malloc(n)
ref_add(p, p, p + 1, n - 1)
puts p[0]
