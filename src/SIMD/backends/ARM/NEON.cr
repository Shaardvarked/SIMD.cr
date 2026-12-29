# Baseline 128-bit AArch64 Advanced SIMD/NEON kernels. Dispatch selects
# optional SVE and SVE2 paths only when the corresponding features are enabled.

# :nodoc:
module SIMD::ARM
end

# :nodoc:
module SIMD::ARM::NEON
  WIDTH = 16

  # :nodoc:
  # The loops of an elementwise kernel in one asm statement, for inputs of 16
  # bytes or more; the macro leaves `i` at 0 below that, for the caller's
  # tail, and sets it to `n` otherwise. The caller defines `i`, `dest`, `left`,
  # `right` (`left` again for one input) and `n`; `third` is the third input
  # and `extra` a 64-bit value for `setup`.
  # - Over 64 bytes (32 with `unroll` 2): `unroll` vectors a step (`ldp` and
  #   `stp`), then two and one by the bits of what is left, then the last 16
  #   bytes, which were loaded before anything was stored and are stored last,
  #   over the end of what came before.
  # - Up to 32 bytes, two vectors, at the start and at the last 16 bytes; up
  #   to 64, four. All are loaded before any is stored, with no branch
  #   between them, and at 32 and 64 bytes none overlaps.
  # Every element is computed from the inputs as they were before the call,
  # so `dest` may be `left` or `right` itself, and an element written twice
  # gets the same value twice. There is no scalar tail from 16 bytes, and
  # short inputs take few branches, which cost them most.
  #
  # The pointers advance by an `add` after their loads or stores, not by
  # post-indexed writeback: with writeback, two-input kernels ran 0.81-0.84
  # of the old one-vector loop on Neoverse V3 from 256 bytes and three-input
  # ones 0.75-0.90, against 1.00-1.08 and 0.98-1.01 without.
  #
  # `body` works on one vector with these names: `%A` holds `left`'s vector
  # and, at the end, the result; `%B` `right`'s (`inputs` 2 or 3); `%C`
  # `third`'s (`inputs` 3); `%T0` to `%T4` are scratch (`temps` of them);
  # `%K0` and `%K1` are constants `setup` puts in place before the loops.
  # `%S` is the lane arrangement (`shape`) and `%SB` the same register as
  # bytes (`16b`). In `setup`, `%E` is `extra` and `%EW` its low 32 bits.
  # Read extra only in setup, before writing any tied output. The allocator
  # may assign the same register to extra and an output.
  # Every vector of a step has its own registers, so the vectors' bodies are
  # independent. Registers are v0-v7 and v16-v31 (v8-v15 are callee-saved);
  # v27-v29 hold the last 16 bytes of the inputs.
  macro neon_loops(type, shape, inputs, body, setup = "", unroll = 4, temps = 0, third = left, extra = 0_i64)
    {% t = type.stringify %}
    {% size = (t == "Int8" || t == "UInt8") ? 1 : ((t == "Int16" || t == "UInt16") ? 2 : ((t == "Int32" || t == "UInt32" || t == "Float32") ? 4 : 8)) %}
    {% per = inputs + temps %}
    {% if unroll * per > 19 %}
      {% raise "neon_loops: #{unroll} vectors of #{per} registers do not fit beside the last vector and two constants" %}
    {% end %}
    {% unless unroll == 2 || unroll == 4 %}
      {% raise "neon_loops: unroll must be 2 or 4" %}
    {% end %}
    {% regs = [0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29] %}
    {% last = [27, 28, 29] %}
    {% pairs = unroll == 4 ? [0, 2] : [0] %}
    {% ins = inputs >= 3 ? [1, 2, 3] : (inputs == 2 ? [1, 2] : [1]) %}
    {% adv = "#" + (unroll * 16).stringify %}
    {% steps = [] of StringLiteral %}
    {% for s in 0..unroll %}
      {% base = s == unroll ? 0 : s * per %}
      {% text = body.gsub(/%A/, "v" + (s == unroll ? last[0] : regs[base]).stringify) %}
      {% text = text.gsub(/%B/, "v" + (s == unroll ? last[1] : regs[base + 1]).stringify) %}
      {% text = text.gsub(/%C/, "v" + (s == unroll ? last[2] : regs[base + 2]).stringify) %}
      {% text = text.gsub(/%T0/, "v" + regs[base + inputs].stringify) %}
      {% text = text.gsub(/%T1/, "v" + regs[base + inputs + 1].stringify) %}
      {% text = text.gsub(/%T2/, "v" + regs[base + inputs + 2].stringify) %}
      {% text = text.gsub(/%T3/, "v" + regs[base + inputs + 3].stringify) %}
      {% text = text.gsub(/%T4/, "v" + regs[base + inputs + 4].stringify) %}
      {% text = text.gsub(/%K0/, "v31").gsub(/%K1/, "v30") %}
      {% text = text.gsub(/%SB/, "16b").gsub(/%S/, shape) %}
      {% steps << text %}
    {% end %}
    {% prologue = setup.gsub(/%K0/, "v31").gsub(/%K1/, "v30").gsub(/%EW/, "${12:w}").gsub(/%E/, "$12") %}
    %bytes = n.to_i64 * {{size}}
    if %bytes >= 16
      %d, %l, %r, %t = dest, left, right, {{third}}
      %k = (%bytes - 1) >> 4
      %c = %k >> {{unroll == 4 ? 2 : 1}}
      asm("{{prologue.id}}
           sub x9, $11, #16
           cmp $11, #32
           b.hi 6f
           {% for x in ins %}
             ldr q{{regs[x - 1]}}, [${{x}}]
             ldr q{{regs[per + x - 1]}}, [${{x}}, x9]
           {% end %}
           {{steps[0].id}}
           {{steps[1].id}}
           str q{{regs[0]}}, [$0]
           str q{{regs[per]}}, [$0, x9]
           b 9f
           6:
           {% if unroll == 4 %}
             cmp $11, #64
             b.hi 7f
             mov x11, #32
             cmp x9, x11
             csel x11, x9, x11, lo
             {% for x in ins %}
               ldp q{{regs[x - 1]}}, q{{regs[per + x - 1]}}, [${{x}}]
               ldr q{{regs[2 * per + x - 1]}}, [${{x}}, x11]
               ldr q{{regs[3 * per + x - 1]}}, [${{x}}, x9]
             {% end %}
             {% for s in 0...4 %}
               {{steps[s].id}}
             {% end %}
             stp q{{regs[0]}}, q{{regs[per]}}, [$0]
             str q{{regs[2 * per]}}, [$0, x11]
             str q{{regs[3 * per]}}, [$0, x9]
             b 9f
             7:
           {% end %}
           add x10, $0, x9
           {% for x in ins %}
             ldr q{{last[x - 1]}}, [${{x}}, x9]
           {% end %}
           cbz $4, 2f
           1:
           {% for x in ins %}
             {% for s in pairs %}
               ldp q{{regs[s * per + x - 1]}}, q{{regs[(s + 1) * per + x - 1]}}, [${{x}}{% if s > 0 %}, #32{% end %}]
             {% end %}
             add ${{x}}, ${{x}}, {{adv.id}}
           {% end %}
           {% for s in 0...unroll %}
             {{steps[s].id}}
           {% end %}
           {% for s in pairs %}
             stp q{{regs[s * per]}}, q{{regs[(s + 1) * per]}}, [$0{% if s > 0 %}, #32{% end %}]
           {% end %}
           add $0, $0, {{adv.id}}
           subs $4, $4, #1
           b.ne 1b
           2:
           {% if unroll == 4 %}
             tbz $10, #1, 3f
             {% for x in ins %}
               ldp q{{regs[x - 1]}}, q{{regs[per + x - 1]}}, [${{x}}]
               add ${{x}}, ${{x}}, #32
             {% end %}
             {{steps[0].id}}
             {{steps[1].id}}
             stp q{{regs[0]}}, q{{regs[per]}}, [$0]
             add $0, $0, #32
             3:
           {% end %}
           tbz $10, #0, 4f
           {% for x in ins %}
             ldr q{{regs[x - 1]}}, [${{x}}]
             add ${{x}}, ${{x}}, #16
           {% end %}
           {{steps[0].id}}
           str q{{regs[0]}}, [$0]
           4:
           {{steps[unroll].id}}
           str q{{last[0]}}, [x10]
           9:"
              : "=r"(%d), "=r"(%l), "=r"(%r), "=r"(%t), "=r"(%c)
              : "0"(%d), "1"(%l), "2"(%r), "3"(%t), "4"(%c), "r"(%k), "r"(%bytes), "r"({{extra}})
              : "x9", "x10", "x11", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
                "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", "cc", "memory"
              : "volatile")
      i = n.to_i64
    end
  end

  # :nodoc: The offset of the first matching byte in `input`, which has at
  # least 16, or `nil`. Every search for the first byte of a kind is this
  # macro with its own `classify`: instructions that turn the bytes in the
  # register written `@` into all ones or all zeros per lane (any nonzero value
  # is enough from `cmtst`), using v0 to v7 as `setup` left them. `setup` reads
  # `values` as `$7` and up.
  #
  # 16 to 32 bytes are the first vector and the last (label 1), each with its
  # own test. Longer inputs take 64 bytes per step (label 6): two pairs of
  # vectors, or-ed and folded by `umaxp` into one word to test. For 33 to 63
  # bytes the second pair ends at the input's end instead of following the
  # first, and so does the last step of a longer input if over 32 bytes are
  # left; 32 or fewer go through label 1. Vectors that overlap only read again
  # what held no match. Label 9 finds the first vector with a match in a step.
  #
  # It selects the vector instead of branching to it, as a branch is guessed wrongly in
  # text that is new to the CPU. In `find_byte` new text took 8 to 18% fewer cycles per
  # match that way, and an 8 KiB text that the CPU knows by heart up to 24% more, as the
  # CPU no longer guesses the position.
  #
  # With `near`, inputs of 128 bytes and more take their first 512, or 2,048 on macOS,
  # in steps of 32 with a test for each vector (label 7). A match there costs one wrongly
  # guessed branch, and past them two, the end of each loop. With 512 an M5 Pro was 16%
  # behind C where matches lay 513 to 1,024 bytes apart. With 2,048 it is level, and a
  # search of 1 to 2 KiB that finds nothing takes up to 12% longer. Neoverse N2 lost more
  # that way, up to 19%, than it gained, 4%, and was ahead of C before.
  # `find_byte` goes without: its matches are further apart, and at 256 bytes it
  # would lose up to 46% where there is none.
  #
  # With `position` the result is what `SIMD.position_or_nil` takes.
  #
  # The padding before label 5 is never run. It puts label 6, five instructions
  # on, at a multiple of 8 bytes. At other addresses, which is half of all
  # builds, Apple's fast cores took 41 cycles for 1 KiB in `find_byte`, not 37.
  # On Linux label 6, there seven instructions on, is 24 bytes past a multiple of 32.
  # At a multiple of 32 `find_any2` and sets took 10% longer on Neoverse V3.
  # Windows goes without, as LLVM must know a function's length there. Each `nop` has
  # a line of its own, because LLVM counts lines to estimate a function's length.
  #
  # On Linux `find_byte` tests one vector of an input from 1 KiB, then starts the loop at
  # a multiple of 16 bytes (label 12), so that no load crosses a cache line. That takes 14
  # to 21% less time on Neoverse N2 where the data is not in the L1 cache, and up to 0.1 ns
  # more under 128 bytes. The bytes of a `String` start 12 past such a multiple. Neoverse
  # V3 gains nothing, and an M5 Pro took up to 38% longer. The other searches gained
  # nothing on either Neoverse.
  #
  # The layout follows from counting instructions: Apple's slower cores run
  # these loops at about six per cycle whatever they are, so a search of 16 to
  # 64 bytes costs what its bookkeeping costs (docs/WHY-IT-MATCHES-C.md).
  private macro first_match(input, setup, classify, values, clobbers, near = true, position = false)
    %ptr = {{input}}.to_unsafe
    %last = ({{input}}.size - WIDTH).to_i64
    %offset = 0_i64
    %bits = 0_u64
    %front = 0_u64
    %back = 0_u64
    %limit = 0_i64
    # Locals, as an `asm` operand that calls a getter gets the wrong address.
    {% for value, k in values %} %value{k} = {{value}}
    {% end %}
    {% c16, c17, c18, c19 = [16, 17, 18, 19].map { |r| classify.gsub(/@/, "v#{r}.16b") } %}
    asm("{{setup.id}}
         cmp $6, #16
         b.hi 5f
         mov $0, #0
         1:
         ldr q16, [$5, $0]
         {{c16.id}}
         shrn v16.8b, v16.8h, #4
         fmov $1, d16
         cbnz $1, 2f
         cmp $0, $6
         b.hs 4f
         mov $0, $6
         b 1b
         {% if !near && flag?(:linux) %} .p2align 5
         {{("nop\n" * 7).id}}
         {% elsif !flag?(:win32) %} .p2align 3
         nop {% end %}
         5:
         mov $2, $5
         subs $4, $6, #48
         csel $3, $4, xzr, lt
         add $3, $5, $3
         add $4, $5, $4
         {% if near %}
           cmp $6, #112
           b.lt 6f
           add $0, $6, #16
           and $0, $0, #0xffffffffffffffe0
           mov $1, {{(flag?(:darwin) ? "#2048" : "#512").id}}
           cmp $0, $1
           csel $0, $0, $1, lo
           add $3, $5, $0
           {% unless flag?(:win32) %} .p2align 3 {% end %}
           7:
           ldp q16, q17, [$2]
           {{c16.id}}
           {{c17.id}}
           shrn v16.8b, v16.8h, #4
           shrn v17.8b, v17.8h, #4
           fmov $1, d16
           cbnz $1, 10f
           fmov $1, d17
           cbnz $1, 11f
           add $2, $2, #32
           cmp $2, $3
           b.lo 7b
           b 8f
           11:
           add $2, $2, #16
           10:
           sub $0, $2, $5
           b 2f
           {% if flag?(:linux) %} .p2align 5
           {{("nop\n" * 6).id}}
           {% elsif !flag?(:win32) %} .p2align 3 {% end %}
         {% elsif flag?(:linux) %}
           cmp $6, #1008
           b.ge 12f
         {% end %}
         6:
         ldp q16, q17, [$2]
         ldp q18, q19, [$3, #32]
         {{c16.id}}
         {{c17.id}}
         {{c18.id}}
         {{c19.id}}
         orr v20.16b, v16.16b, v17.16b
         orr v21.16b, v18.16b, v19.16b
         orr v20.16b, v20.16b, v21.16b
         umaxp v20.16b, v20.16b, v20.16b
         fmov $1, d20
         cbnz $1, 9f
         add $2, $2, #64
         8:
         mov $3, $2
         subs $0, $4, $2
         b.ge 6b
         cmn $0, #64
         b.le 4f
         mov $3, $4
         cmn $0, #32
         csel $2, $2, $4, le
         b.gt 6b
         sub $0, $2, $5
         cmp $0, $6
         csel $0, $6, $0, hi
         b 1b
         {% if !near && flag?(:linux) %}
           12:
           ldr q16, [$5]
           {{c16.id}}
           shrn v16.8b, v16.8h, #4
           fmov $1, d16
           mov $0, #0
           cbnz $1, 2f
           add $2, $5, #16
           and $2, $2, #0xfffffffffffffff0
           mov $3, $2
           b 6b
         {% end %}
         9:
         shrn v16.8b, v16.8h, #4
         shrn v17.8b, v17.8h, #4
         shrn v18.8b, v18.8h, #4
         shrn v19.8b, v19.8h, #4
         sub $2, $2, $5
         sub $3, $3, $5
         fmov $1, d16
         fmov $4, d17
         add x16, $2, #16
         cmp $1, #0
         csel $1, $1, $4, ne
         csel $2, $2, x16, ne
         fmov $4, d18
         fmov x17, d19
         add $0, $3, #32
         add $3, $3, #48
         cmp $4, #0
         csel $4, $4, x17, ne
         csel $0, $0, $3, ne
         cmp $1, #0
         csel $1, $1, $4, ne
         csel $0, $2, $0, ne
         2:
         rbit $4, $1
         clz $4, $4
         add $0, $0, $4, lsr #2
         4:"
            : "=&r"(%offset), "=&r"(%bits), "=&r"(%front), "=&r"(%back), "=&r"(%limit)
            : "r"(%ptr), "r"(%last){% for value, k in values %}, "r"(%value{k}){% end %}
            : {{clobbers.splat}}, "v16", "v17", "v18", "v19", "v20", "v21", "x16", "x17", "cc", "memory"
            : "volatile")
    {% if position %}
      LLVM.expect_i1(%bits == 0_u64, false) ? -1_i64 : %offset
    {% else %}
      %bits == 0_u64 ? nil : found(%offset)
    {% end %}
  end

  # :nodoc: As `first_match`, for `input` of 4 to 15 bytes; expands to nothing
  # for fewer. A load from each end fills one vector, v0, and where the two
  # overlap the lower lane of a byte comes first. `setup` reads `values` as `$3`
  # and up. With `position` it returns what `SIMD.position_or_nil` takes.
  private macro return_short_match(input, setup, classify, values, clobbers, position = false)
    {% for load in [{8, "d", "$0"}, {4, "s", "${0:w}"}] %}
      {% bytes, r, word = load[0], load[1].id, load[2].id %}
      if {{input}}.size >= {{bytes}}
        %bits = 0_u64
        # Locals for the operands, as in `first_match`.
        %front = {{input}}.to_unsafe
        %back = %front + ({{input}}.size &- {{bytes}})
        {% for value, k in values %} %value{k} = {{value}}
        {% end %}
        asm("ldr {{r}}0, [$1]
             ldr {{r}}16, [$2]
             {{setup.id}}
             mov v0.{{r}}[1], v16.{{r}}[0]
             {{classify.id}}
             shrn v0.8b, v0.8h, #4
             fmov {{word}}, {{r}}0"
                : "=r"(%bits)
                : "r"(%front), "r"(%back){% for value, k in values %}, "r"(%value{k}){% end %}
                : "v0", {{clobbers.splat}}, "v16", "memory"
                : "volatile")
        return {{position ? "-1_i64".id : nil}} if %bits == 0_u64
        %lane = %bits.trailing_zeros_count.{{position ? "to_i64!".id : "to_i32!".id}} >> 2
        return %lane < {{bytes}} ? %lane : %lane &+ {{input}}.size &- {{bytes * 2}}
      end
    {% end %}
  end

  # The offset of a match. LLVM can't work out an `asm` result before the test
  # that leads to it, so the caller branches on whether there was a match.
  # Without this it selects between the offset and `nil`, about ten
  # instructions more for a search that finds nothing.
  @[AlwaysInline]
  private def self.found(offset : Int64) : Int32
    asm("" : "=r"(offset) : "0"(offset))
    offset.to_i32!
  end

  def self.find_byte(input : Bytes, needle : UInt8) : Int32?
    SIMD.position_or_nil(byte_position(input, needle))
  end

  # :nodoc: `find_byte`, which returns a position as `SIMD.position_or_nil` takes it.
  def self.byte_position(input : Bytes, needle : UInt8) : Int64
    value = needle.to_u32
    if input.size >= WIDTH
      return first_match(input, "dup v1.16b, ${7:w}", "cmeq @, @, v1.16b", [value], ["v1"], near: false, position: true)
    end
    return_short_match(input, "dup v1.16b, ${3:w}", "cmeq v0.16b, v0.16b, v1.16b", [value], ["v1"], position: true)
    ptr = input.to_unsafe
    i = 0_i64
    while i < input.size
      return i if ptr[i] == needle
      i &+= 1
    end
    -1_i64
  end

  # 64 bytes of 0, then 64 of 0xff. The 64 bytes from `k` on are a mask for the last `k` bytes of 64.
  private LAST_BYTES = {% begin %} StaticArray[{% for i in 0...128 %} {{i < 64 ? 0 : 255}}_u8, {% end %}] {% end %}

  # Returns how many bytes of `input`, which has at least 16, match. `setup` fills registers from `values`, which are the
  # operands from `$1` on, and `classify` turns the bytes in the register `@` into ones where they match. Both may use only
  # `clobbers`.
  #
  # A match is -1, so subtracting it counts it in its byte lane. From 65 bytes four vectors run in one step, at most 254
  # times before the lanes are added up. The last 64 bytes overlap that, and a mask drops what is counted already. Shorter
  # inputs take one or two vectors from each end in the same way. No byte is tested alone.
  private macro return_count(input, setup, classify, values, clobbers)
    {% a = "$" + (values.size + 1).stringify %}
    {% b = "$" + (values.size + 2).stringify %}
    {% c = "$" + (values.size + 3).stringify %}
    # Locals for the operands, as in `first_match`.
    %start = {{input}}.to_unsafe
    %size = {{input}}.size.to_u64!
    %end = %start + %size
    %masks = LAST_BYTES.to_unsafe
    {% for value, k in values %} %value{k} = {{value}}
    {% end %}
    %count = 0_u32
    if %size <= 32
      asm("{{setup.id}}
           ldr q16, [{{a.id}}]
           ldur q17, [{{b.id}}, #-16]
           ldr q18, [{{c.id}}]
           {{classify.gsub(/@/, "v16.16b").id}}
           {{classify.gsub(/@/, "v17.16b").id}}
           and v17.16b, v17.16b, v18.16b
           add v16.16b, v16.16b, v17.16b
           addv b16, v16.16b
           fmov ${0:w}, s16"
              : "=r"(%count)
              : {% for value, k in values %} "r"(%value{k}), {% end %} "r"(%start), "r"(%end), "r"(%masks + (%size &+ 32))
              : {{clobbers.splat}}, "v16", "v17", "v18", "memory"
              : "volatile")
      return (0_u32 &- %count).to_u8!.to_i32
    elsif %size <= 64
      asm("{{setup.id}}
           ldp q16, q17, [{{a.id}}]
           ldp q18, q19, [{{b.id}}, #-32]
           ldp q20, q21, [{{c.id}}]
           {% for r in 16..19 %} {{classify.gsub(/@/, "v#{r}.16b").id}}
           {% end %}
           and v18.16b, v18.16b, v20.16b
           and v19.16b, v19.16b, v21.16b
           add v16.16b, v16.16b, v17.16b
           add v18.16b, v18.16b, v19.16b
           add v16.16b, v16.16b, v18.16b
           addv b16, v16.16b
           fmov ${0:w}, s16"
              : "=r"(%count)
              : {% for value, k in values %} "r"(%value{k}), {% end %} "r"(%start), "r"(%end), "r"(%masks + %size)
              : {{clobbers.splat}}, "v16", "v17", "v18", "v19", "v20", "v21", "memory"
              : "volatile")
      return (0_u32 &- %count).to_u8!.to_i32
    end
    # x9 is the place in the input, x10 the end of whole steps and x11 the place to add up the lanes.
    asm("{{setup.id}}
         mov x9, {{a.id}}
         sub x10, {{b.id}}, #1
         sub x10, x10, x9
         and x10, x10, #-64
         add x10, x10, x9
         movi v24.16b, #0
         1:
         mov x11, #16256
         add x11, x11, x9
         cmp x11, x10
         csel x11, x10, x11, hi
         {% for r in 20..23 %} movi v{{r}}.16b, #0
         {% end %}
         2:
         ldp q16, q17, [x9]
         ldp q18, q19, [x9, #32]
         add x9, x9, #64
         {% for r in 16..19 %} {{classify.gsub(/@/, "v#{r}.16b").id}}
         {% end %}
         {% for r in 16..19 %} sub v{{r + 4}}.16b, v{{r + 4}}.16b, v{{r}}.16b
         {% end %}
         cmp x9, x11
         b.lo 2b
         cmp x9, x10
         b.lo 3f
         ldp q16, q17, [{{b.id}}, #-64]
         ldp q18, q19, [{{b.id}}, #-32]
         ldp q4, q5, [{{c.id}}]
         ldp q6, q7, [{{c.id}}, #32]
         {% for r in 16..19 %} {{classify.gsub(/@/, "v#{r}.16b").id}}
         {% end %}
         {% for r in 16..19 %} and v{{r}}.16b, v{{r}}.16b, v{{r - 12}}.16b
         {% end %}
         {% for r in 16..19 %} sub v{{r + 4}}.16b, v{{r + 4}}.16b, v{{r}}.16b
         {% end %}
         3:
         uaddlp v20.8h, v20.16b
         uadalp v20.8h, v21.16b
         uadalp v20.8h, v22.16b
         uadalp v20.8h, v23.16b
         uadalp v24.4s, v20.8h
         cmp x9, x10
         b.lo 1b
         addv s24, v24.4s
         fmov ${0:w}, s24"
            : "=r"(%count)
            : {% for value, k in values %} "r"(%value{k}), {% end %} "r"(%start), "r"(%end), "r"(%masks + (((%size &- 1) & 63) &+ 1))
            : {{clobbers.splat}}, "x9", "x10", "x11", "v4", "v5", "v6", "v7", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "cc", "memory"
            : "volatile")
    %count.to_i32!
  end

  def self.count_byte(input : Bytes, needle : UInt8) : Int32
    return Scalar.count_byte_in_words(input, needle) if input.size < WIDTH

    return_count(input, "dup v1.16b, ${1:w}", "cmeq @, @, v1.16b", [needle.to_u32], ["v1"])
  end

  def self.first_non_ascii(input : Bytes) : Int32?
    ptr = input.to_unsafe
    if input.size >= WIDTH
      last = (input.size - WIDTH).to_i64
      match_offset = -1_i64
      bits = 0_u64
      tmp = 0_i64
      asm("mov $0, #0
           ldr q0, [$3]
           cmlt v0.16b, v0.16b, #0
           shrn v0.8b, v0.8h, #4
           fmov $1, d0
           cbnz $1, 2f
           cbz $4, 3f
           cmp $4, #48
           b.ge 8f
           mov $0, #16
           cmp $0, $4
           csel $0, $4, $0, hi
           1:
           ldr q0, [$3, $0]
           cmlt v0.16b, v0.16b, #0
           shrn v0.8b, v0.8h, #4
           fmov $1, d0
           cbnz $1, 2f
           cmp $0, $4
           b.hs 3f
           add $0, $0, #16
           cmp $0, $4
           csel $0, $4, $0, hi
           b 1b
           3:
           mov $0, #-1
           b 4f
           8:
           add $2, $3, $0
           ld1 {v16.16b, v17.16b, v18.16b, v19.16b}, [$2]
           cmlt v16.16b, v16.16b, #0
           cmlt v17.16b, v17.16b, #0
           cmlt v18.16b, v18.16b, #0
           cmlt v19.16b, v19.16b, #0
           orr v20.16b, v16.16b, v17.16b
           orr v21.16b, v18.16b, v19.16b
           orr v20.16b, v20.16b, v21.16b
           umaxp v20.16b, v20.16b, v20.16b
           fmov $1, d20
           cbnz $1, 9f
           add $0, $0, #64
           add $2, $0, #48
           cmp $2, $4
           b.le 8b
           add $2, $4, #16
           cmp $0, $2
           b.hs 3b
           cmp $0, $4
           csel $0, $4, $0, hi
           b 1b
           9:
           shrn v16.8b, v16.8h, #4
           fmov $1, d16
           cbnz $1, 2f
           add $0, $0, #16
           shrn v17.8b, v17.8h, #4
           fmov $1, d17
           cbnz $1, 2f
           add $0, $0, #16
           shrn v18.8b, v18.8h, #4
           fmov $1, d18
           cbnz $1, 2f
           add $0, $0, #16
           shrn v19.8b, v19.8h, #4
           fmov $1, d19
           2:
           rbit $1, $1
           clz $1, $1
           add $0, $0, $1, lsr #2
           4:"
              : "=&r"(match_offset), "=&r"(bits), "=&r"(tmp)
              : "r"(ptr), "r"(last)
              : "v0", "v16", "v17", "v18", "v19", "v20", "v21", "cc", "memory"
              : "volatile")
      return match_offset >= 0 ? match_offset.to_i32 : nil
    end
    i = 0
    while i < input.size
      return i if input[i] >= 128_u8
      i += 1
    end
    nil
  end

  @[AlwaysInline]
  def self.xor!(input : Bytes, mask : UInt8) : Nil
    xor_neon(input.to_unsafe, mask, input.size)
  end

  @[AlwaysInline]
  def self.xor_neon(dest : Pointer(UInt8), mask : UInt8, n : Int32) : Nil
    left = right = dest
    i = 0_i64
    neon_loops UInt8, "16b", 1, "eor %A.%SB, %A.%SB, %K0.%SB", setup: "dup %K0.16b, %EW", extra: mask.to_i64
    remaining = (n.to_i64 &- i) & 15_i64
    while remaining > 0
      dest[i] ^= mask
      i &+= 1_i64
      remaining &-= 1_i64
    end
  end

  # `add` and `mul` of Float32; numeric.cr has the other elementwise kernels.
  {% for op in [{"add", "fadd"}, {"mul", "fmul"}] %}
    @[AlwaysInline]
    def self.{{op[0].id}}(dst : Slice(Float32), a : Slice(Float32), b : Slice(Float32)) : Nil
      {{op[0].id}}_neon(dst.to_unsafe, a.to_unsafe, b.to_unsafe, dst.size)
    end

    @[AlwaysInline]
    def self.{{op[0].id}}_neon(dest : Pointer(Float32), left : Pointer(Float32), right : Pointer(Float32), n : Int32) : Nil
      i = 0_i64
      neon_loops Float32, "4s", 2, "{{op[1].id}} %A.%S, %A.%S, %B.%S"
      if i < n
        SIMD::Loops.numeric_tail({{op[0].id}}, Float32, 4, dest, left, right, i, n)
      end
    end
  {% end %}
end
