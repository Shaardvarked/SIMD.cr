# Scratch: NEON elementwise main-loop load/store forms, one binary, for 1, 2
# and 3 inputs (abs, fadd, bsl) at 64 bytes per step. Prints, per form and
# size, time relative to the old one-vector indexed loop (>1: faster).
#   old    ldr q, [base, idx] one vector a step (the library before)
#   post   ldp/stp q with post-index writeback, two per pointer (neon_loops)
#   imm    ldp/stp q [p], [p, #32], then add p, p, #64 per pointer
#   idxp   add x, base, idx; ldp q [x], [x, #32]; one idx add
#   ld1    add x, base, idx; ld1/st1 {4 regs}, [x]
#   ldr4   add x, base, idx; ldr q [x], [x,#16], [x,#32], [x,#48]

module Forms
  macro kernel(form, inputs, op)
    def self.k_{{form.id}}_{{inputs}}(d : Pointer(Float32), a : Pointer(Float32), b : Pointer(Float32), c : Pointer(Float32), bytes : Int64) : Nil
      {% if form == "old" %}
        off = 0_i64
        asm("mov $0, #0
             1:
             ldr q0, [$2, $0]
             {% if inputs >= 2 %}ldr q1, [$3, $0]{% end %}
             {% if inputs >= 3 %}ldr q2, [$4, $0]{% end %}
             {{op.gsub(/A/, "v0").gsub(/B/, "v1").gsub(/C/, "v2").id}}
             str q0, [$1, $0]
             add $0, $0, #16
             cmp $0, $5
             b.lo 1b"
             : "=&r"(off)
             : "r"(d), "r"(a), "r"(b), "r"(c), "r"(bytes)
             : "v0", "v1", "v2", "cc", "memory" : "volatile")
      {% elsif form == "post" || form == "imm" %}
        cnt = bytes >> 6
        dd, aa, bb, cc = d, a, b, c
        asm("1:
             {% for x in (inputs == 3 ? [1, 2, 3] : (inputs == 2 ? [1, 2] : [1])) %}
               {% r = x == 3 ? 16 : (x - 1) * 4 %}
               {% if form == "post" %}
                 ldp q{{r}}, q{{r + 1}}, [${{x}}], #32
                 ldp q{{r + 2}}, q{{r + 3}}, [${{x}}], #32
               {% else %}
                 ldp q{{r}}, q{{r + 1}}, [${{x}}]
                 ldp q{{r + 2}}, q{{r + 3}}, [${{x}}, #32]
                 add ${{x}}, ${{x}}, #64
               {% end %}
             {% end %}
             {% for s in 0..3 %}
               {{op.gsub(/A/, "v" + s.stringify).gsub(/B/, "v" + (s + 4).stringify).gsub(/C/, "v" + (s + 16).stringify).id}}
             {% end %}
             {% if form == "post" %}
               stp q0, q1, [$0], #32
               stp q2, q3, [$0], #32
             {% else %}
               stp q0, q1, [$0]
               stp q2, q3, [$0, #32]
               add $0, $0, #64
             {% end %}
             subs $4, $4, #1
             b.ne 1b"
             : "=r"(dd), "=r"(aa), "=r"(bb), "=r"(cc), "=r"(cnt)
             : "0"(dd), "1"(aa), "2"(bb), "3"(cc), "4"(cnt)
             : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v16", "v17", "v18", "v19", "x9", "cc", "memory" : "volatile")
      {% else %}
        off = 0_i64
        asm("mov $0, #0
             1:
             {% for x in (inputs == 3 ? [2, 3, 4] : (inputs == 2 ? [2, 3] : [2])) %}
               {% r = (x - 2) * 4 %}
               {% r = r == 8 ? 16 : r %}
               add x9, ${{x}}, $0
               {% if form == "idxp" %}
                 ldp q{{r}}, q{{r + 1}}, [x9]
                 ldp q{{r + 2}}, q{{r + 3}}, [x9, #32]
               {% elsif form == "ld1" %}
                 ld1 {v{{r}}.16b, v{{r + 1}}.16b, v{{r + 2}}.16b, v{{r + 3}}.16b}, [x9]
               {% else %}
                 ldr q{{r}}, [x9]
                 ldr q{{r + 1}}, [x9, #16]
                 ldr q{{r + 2}}, [x9, #32]
                 ldr q{{r + 3}}, [x9, #48]
               {% end %}
             {% end %}
             {% for s in 0..3 %}
               {{op.gsub(/A/, "v" + s.stringify).gsub(/B/, "v" + (s + 4).stringify).gsub(/C/, "v" + (s + 16).stringify).id}}
             {% end %}
             add x9, $1, $0
             {% if form == "idxp" %}
               stp q0, q1, [x9]
               stp q2, q3, [x9, #32]
             {% elsif form == "ld1" %}
               st1 {v0.16b, v1.16b, v2.16b, v3.16b}, [x9]
             {% else %}
               str q0, [x9]
               str q1, [x9, #16]
               str q2, [x9, #32]
               str q3, [x9, #48]
             {% end %}
             add $0, $0, #64
             cmp $0, $5
             b.lo 1b"
             : "=&r"(off)
             : "r"(d), "r"(a), "r"(b), "r"(c), "r"(bytes)
             : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v16", "v17", "v18", "v19", "x9", "cc", "memory" : "volatile")
      {% end %}
    end
  end

  FORMS = %w(old post imm idxp ld1 ldr4)
  {% for f in %w(old post imm idxp ld1 ldr4) %}
    kernel {{f}}, 1, "abs A.4s, A.4s"
    kernel {{f}}, 2, "fadd A.4s, A.4s, B.4s"
    kernel {{f}}, 3, "bsl A.16b, B.16b, C.16b"
  {% end %}

  def self.time(n : Int32, & : ->) : Float64
    reps = Math.max(4_000_000 // n, 64)
    yield
    samples = Array(Float64).new(7) do
      start = Time.instant
      reps.times { yield }
      (Time.instant - start).total_nanoseconds / reps
    end
    samples.sort[3]
  end

  def self.run
    lens = [64, 256, 1024, 4096, 16384]
    rounds = (ENV["ROUNDS"]? || "5").to_i
    res = Hash({Int32, String, Int32}, Array(Float64)).new { |h, k| h[k] = [] of Float64 }
    rounds.times do
      lens.each do |n|
        a = Slice(Float32).new(n) { |i| (i % 97).to_f32 - 40 }
        b = Slice(Float32).new(n) { |i| (i % 89).to_f32 }
        c = Slice(Float32).new(n) { |i| (i % 13).to_f32 }
        d = Slice(Float32).new(n)
        bytes = n.to_i64 * 4
        {% for inputs in [1, 2, 3] %}
          {% for f in %w(old post imm idxp ld1 ldr4) %}
            res[{ {{inputs}}, {{f}}, n }] << time(n) { k_{{f.id}}_{{inputs}}(d.to_unsafe, a.to_unsafe, b.to_unsafe, c.to_unsafe, bytes) }
          {% end %}
        {% end %}
      end
    end
    puts "inputs form " + lens.join(" ")
    [1, 2, 3].each do |inputs|
      FORMS.each do |f|
        row = lens.map do |n|
          o = res[{inputs, "old", n}].sort[rounds // 2]
          v = res[{inputs, f, n}].sort[rounds // 2]
          "%.2f" % (o / v)
        end
        puts "#{inputs} #{f} #{row.join(" ")}"
      end
    end
  end
end

Forms.run
