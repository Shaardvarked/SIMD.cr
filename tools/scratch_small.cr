# Scratch: small-size shapes of a NEON elementwise kernel (Float32 fadd),
# each behind a NoInline call taking (dest, a, b, n). Prints ns per call and
# the ratio to `old` (>1: faster) per n (elements).
#   old  one-vector indexed loop, Crystal tail loop (the library before)
#   cur  neon_loops as in the branch: 64 B loop; 32/16/8 B bit tests; tail
#   pre  last 16 B loaded first; (bytes-1)>>4 vectors as 4/2/1 blocks; the
#        preloaded vector stored last over the end; no tail (n >= 4)
#   ovl  below 64 B: four vectors at 0, min(16,b-16), min(32,b-16), b-16,
#        all loaded before any store, no branches; from 64 B as `pre`

module Small
  @[NoInline]
  def self.old(d : Pointer(Float32), a : Pointer(Float32), b : Pointer(Float32), n : Int32) : Nil
    vec = n & ~3
    if vec > 0
      limit = vec.to_i64 * 4
      off = 0_i64
      asm("mov $0, #0
           1:
           ldr q0, [$2, $0]
           ldr q1, [$3, $0]
           fadd v0.4s, v0.4s, v1.4s
           str q0, [$1, $0]
           add $0, $0, #16
           cmp $0, $4
           b.lo 1b"
           : "=&r"(off) : "r"(d), "r"(a), "r"(b), "r"(limit) : "v0", "v1", "cc", "memory" : "volatile")
    end
    i = vec
    while i < n
      d[i] = a[i] + b[i]
      i += 1
    end
  end

  @[NoInline]
  def self.cur(d : Pointer(Float32), a : Pointer(Float32), b : Pointer(Float32), n : Int32) : Nil
    bytes = n.to_i64 * 4
    dd, aa, bb = d, a, b
    c4 = bytes >> 6
    rem = bytes & 63
    asm("cbz $3, 2f
         1:
         ldp q0, q2, [$1]
         ldp q4, q6, [$1, #32]
         add $1, $1, #64
         ldp q1, q3, [$2]
         ldp q5, q7, [$2, #32]
         add $2, $2, #64
         fadd v0.4s, v0.4s, v1.4s
         fadd v2.4s, v2.4s, v3.4s
         fadd v4.4s, v4.4s, v5.4s
         fadd v6.4s, v6.4s, v7.4s
         stp q0, q2, [$0]
         stp q4, q6, [$0, #32]
         add $0, $0, #64
         subs $3, $3, #1
         b.ne 1b
         2:
         tbz $4, #5, 3f
         ldp q0, q2, [$1]
         add $1, $1, #32
         ldp q1, q3, [$2]
         add $2, $2, #32
         fadd v0.4s, v0.4s, v1.4s
         fadd v2.4s, v2.4s, v3.4s
         stp q0, q2, [$0]
         add $0, $0, #32
         3:
         tbz $4, #4, 4f
         ldr q0, [$1]
         add $1, $1, #16
         ldr q1, [$2]
         add $2, $2, #16
         fadd v0.4s, v0.4s, v1.4s
         str q0, [$0]
         add $0, $0, #16
         4:
         tbz $4, #3, 5f
         ldr d0, [$1]
         ldr d1, [$2]
         fadd v0.2s, v0.2s, v1.2s
         str d0, [$0]
         5:"
         : "=r"(dd), "=r"(aa), "=r"(bb), "=r"(c4), "=r"(rem)
         : "0"(dd), "1"(aa), "2"(bb), "3"(c4), "4"(rem)
         : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "cc", "memory" : "volatile")
    i = (bytes & ~7_i64) // 4
    while i < n
      d[i] = a[i] + b[i]
      i += 1
    end
  end

  # Shared by pre and ovl from 64 bytes.
  macro pre_body
    k = (bytes - 1) >> 4
    c4 = k >> 2
    dd, aa, bb = d, a, b
    asm("sub x9, $9, #16
         add x10, $0, x9
         ldr q24, [$1, x9]
         ldr q25, [$2, x9]
         cbz $3, 2f
         1:
         ldp q0, q2, [$1]
         ldp q4, q6, [$1, #32]
         add $1, $1, #64
         ldp q1, q3, [$2]
         ldp q5, q7, [$2, #32]
         add $2, $2, #64
         fadd v0.4s, v0.4s, v1.4s
         fadd v2.4s, v2.4s, v3.4s
         fadd v4.4s, v4.4s, v5.4s
         fadd v6.4s, v6.4s, v7.4s
         stp q0, q2, [$0]
         stp q4, q6, [$0, #32]
         add $0, $0, #64
         subs $3, $3, #1
         b.ne 1b
         2:
         tbz $8, #1, 3f
         ldp q0, q2, [$1]
         add $1, $1, #32
         ldp q1, q3, [$2]
         add $2, $2, #32
         fadd v0.4s, v0.4s, v1.4s
         fadd v2.4s, v2.4s, v3.4s
         stp q0, q2, [$0]
         add $0, $0, #32
         3:
         tbz $8, #0, 4f
         ldr q0, [$1]
         add $1, $1, #16
         ldr q1, [$2]
         add $2, $2, #16
         fadd v0.4s, v0.4s, v1.4s
         str q0, [$0]
         add $0, $0, #16
         4:
         fadd v24.4s, v24.4s, v25.4s
         str q24, [x10]"
         : "=r"(dd), "=r"(aa), "=r"(bb), "=r"(c4)
         : "0"(dd), "1"(aa), "2"(bb), "3"(c4), "r"(k), "r"(bytes), "r"(d)
         : "x9", "x10", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v24", "v25", "cc", "memory" : "volatile")
  end

  @[NoInline]
  def self.pre(d : Pointer(Float32), a : Pointer(Float32), b : Pointer(Float32), n : Int32) : Nil
    bytes = n.to_i64 * 4
    return old(d, a, b, n) if bytes < 16
    pre_body
  end

  @[NoInline]
  def self.ovl(d : Pointer(Float32), a : Pointer(Float32), b : Pointer(Float32), n : Int32) : Nil
    bytes = n.to_i64 * 4
    return old(d, a, b, n) if bytes < 16
    if bytes < 64
      asm("sub x9, $3, #16
           mov x10, #16
           cmp x9, x10
           csel x10, x9, x10, lo
           mov x11, #32
           cmp x9, x11
           csel x11, x9, x11, lo
           ldr q0, [$1]
           ldr q1, [$1, x10]
           ldr q2, [$1, x11]
           ldr q3, [$1, x9]
           ldr q4, [$2]
           ldr q5, [$2, x10]
           ldr q6, [$2, x11]
           ldr q7, [$2, x9]
           fadd v0.4s, v0.4s, v4.4s
           fadd v1.4s, v1.4s, v5.4s
           fadd v2.4s, v2.4s, v6.4s
           fadd v3.4s, v3.4s, v7.4s
           str q0, [$0]
           str q1, [$0, x10]
           str q2, [$0, x11]
           str q3, [$0, x9]"
           :: "r"(d), "r"(a), "r"(b), "r"(bytes)
           : "x9", "x10", "x11", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "memory" : "volatile")
      return
    end
    pre_body
  end

  @[NoInline]
  def self.ovl2(d : Pointer(Float32), a : Pointer(Float32), b : Pointer(Float32), n : Int32) : Nil
    bytes = n.to_i64 * 4
    return old(d, a, b, n) if bytes < 16
    if bytes < 32
      asm("sub x9, $3, #16
           ldr q0, [$1]
           ldr q1, [$1, x9]
           ldr q4, [$2]
           ldr q5, [$2, x9]
           fadd v0.4s, v0.4s, v4.4s
           fadd v1.4s, v1.4s, v5.4s
           str q0, [$0]
           str q1, [$0, x9]"
           :: "r"(d), "r"(a), "r"(b), "r"(bytes)
           : "x9", "v0", "v1", "v4", "v5", "memory" : "volatile")
      return
    end
    return ovl(d, a, b, n)
  end

  def self.time(n : Int32, & : ->) : Float64
    reps = Math.max(2_000_000 // n, 200_000)
    yield
    samples = Array(Float64).new(7) do
      start = Time.instant
      reps.times { yield }
      (Time.instant - start).total_nanoseconds / reps
    end
    samples.sort[3]
  end

  def self.run
    lens = [4, 5, 7, 8, 9, 12, 15, 16, 17, 25, 32, 64, 100, 256]
    rounds = (ENV["ROUNDS"]? || "7").to_i
    names = %w(old cur pre ovl ovl2)
    res = Hash({String, Int32}, Array(Float64)).new { |h, k| h[k] = [] of Float64 }
    # check
    lens.each do |n|
      a = Slice(Float32).new(n) { |i| i.to_f32 * 1.5_f32 }
      b = Slice(Float32).new(n) { |i| 100.0_f32 - i }
      want = Slice(Float32).new(n) { |i| a[i] + b[i] }
      {% for f in %w(cur pre ovl ovl2) %}
        d = Slice(Float32).new(n + 8, -1.0_f32)
        {{f.id}}(d.to_unsafe, a.to_unsafe, b.to_unsafe, n)
        abort "{{f.id}} n=#{n}" unless d[0, n] == want && d[n, 8].all?(-1.0_f32)
        aa = a.dup
        {{f.id}}(aa.to_unsafe, aa.to_unsafe, b.to_unsafe, n)
        abort "{{f.id}} alias n=#{n}" unless aa == want
      {% end %}
    end
    rounds.times do
      lens.each do |n|
        a = Slice(Float32).new(n) { |i| i.to_f32 }
        b = Slice(Float32).new(n) { |i| 2.0_f32 * i }
        d = Slice(Float32).new(n)
        {% for f in %w(old cur pre ovl ovl2) %}
          res[{ {{f}}, n }] << time(n) { {{f.id}}(d.to_unsafe, a.to_unsafe, b.to_unsafe, n) }
        {% end %}
      end
    end
    puts "n " + names.map { |f| "#{f}_ns" }.join(" ") + " " + names[1..].map { |f| "#{f}/old" }.join(" ")
    lens.each do |n|
      med = names.map { |f| v = res[{f, n}].sort; v[v.size // 2] }
      puts "#{n} " + med.map { |m| "%.2f" % m }.join(" ") + " " + med[1..].map { |m| "%.2f" % (med[0] / m) }.join(" ")
    end
  end
end

Small.run
