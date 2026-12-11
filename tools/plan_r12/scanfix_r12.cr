# Round 10 (X10b.19): a scanner fixture. A vectorized +avx2 primitive loop
# whose last act, `d + n` with `n : Int32`, is the stdlib method
# Pointer#+(Int), which LLVM emits as a tail `jmp` under --mattr=+popcnt.
# scan_r10.py and pinscan_r8.py missed that jump; scan_r12.py counts it.
@[NoInline]
@[TargetFeature("+avx2")]
def tailjmp_add(d : Pointer(UInt32), a : Pointer(UInt32), b : Pointer(UInt32), n : Int32) : Pointer(UInt32)
  i = 0_i64
  while i < n
    (d + i).value = (a + i).value &+ (b + i).value
    i &+= 1
  end
  d + n
end

n = ARGV.size + 64
p = Pointer(UInt32).malloc(n * 3)
q = tailjmp_add(p, p + n, p + 2 * n, n)
puts q.address & 1
