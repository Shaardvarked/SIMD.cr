# Round 7 (X7.1, X7.2). Cross-compile for x86_64-unknown-linux-gnu with
# --release --emit asm, with and without --mattr=+popcnt, and read with
# plan_r8/pinscan_r8.py.

# X7.1: an Int32 index makes `p + i` the stdlib wrapper Pointer#+(Int).
@[NoInline]
@[TargetFeature("+avx2")]
def idx32_add(d : Pointer(Float32), a : Pointer(Float32), b : Pointer(Float32), n : Int32) : Nil
  i = 0
  while i < n
    (d + i).value = (a + i).value + (b + i).value
    i &+= 1
  end
end

@[NoInline]
@[TargetFeature("+avx2")]
def idx64_add(d : Pointer(Float32), a : Pointer(Float32), b : Pointer(Float32), n : Int32) : Nil
  i = 0_i64
  while i < n
    (d + i).value = (a + i).value + (b + i).value
    i &+= 1
  end
end

# X7.2: count-down tails after a 32-byte-only vector loop, so the remainder
# runs up to 2 * lanes - 1 elements: Float32 (mask 15) and UInt8 (mask 31).
macro tail32(name, type, step, mask)
  @[NoInline]
  @[TargetFeature("+avx2")]
  def {{name.id}}(d : Pointer({{type}}), a : Pointer({{type}}), b : Pointer({{type}}), n : Int64) : Nil
    i = 0_i64
    lim = n & -{{step}}_i64
    while i < lim
      asm("vmovdqu ($1), %ymm0
           vpor ($2), %ymm0, %ymm0
           vmovdqu %ymm0, ($0)" :: "r"(d + i), "r"(a + i), "r"(b + i) : "ymm0", "memory" : "volatile")
      i &+= {{step}}
    end
    rem = (n &- i) & {{mask}}_i64
    while rem > 0
      (d + i).value = (a + i).value | (b + i).value
      i &+= 1
      rem &-= 1
    end
  end
end

tail32 tail_u32_m15, UInt32, 8, 15
tail32 tail_u8_m31, UInt8, 32, 31
tail32 tail_u8_m15, UInt8, 32, 15

n = ARGV.size + 64
f = Pointer(Float32).malloc(n)
u = Pointer(UInt32).malloc(n)
b = Pointer(UInt8).malloc(n)
idx32_add(f, f, f + 1, n - 1)
idx64_add(f, f, f + 1, n - 1)
tail_u32_m15(u, u, u + 1, (n - 1).to_i64)
tail_u8_m31(b, b, b + 1, (n - 1).to_i64)
tail_u8_m15(b, b, b + 1, (n - 1).to_i64)
puts f[0], u[0], b[0]
