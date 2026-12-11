# AVX2 YMM arithmetic plus VEX-encoded XMM remainder blocks. No FMA3,
# AVX-512, or other CPU features beyond AVX2 are assumed.
module SIMD::X86::AVX2
  # The vector loops of one elementwise kernel, in one asm statement: four
  # vectors a step, then one, then a half (an XMM register) if that many
  # elements remain. Leaves `i` at the first element they did not cover. Each
  # step loads its `a` vectors and applies `b` from memory before it stores,
  # so `dst` may be `a` or `b` itself.
  macro elementwise_loops(type, lanes, load, opcode, store)
    {% t = type.stringify %}
    {% size = (t == "Int8" || t == "UInt8") ? 1 : ((t == "Int16" || t == "UInt16") ? 2 : ((t == "Int32" || t == "UInt32" || t == "Float32") ? 4 : 8)) %}
    lim4 = (n & ~{{lanes * 8 - 1}}).to_i64
    lim1 = (n & ~{{lanes * 2 - 1}}).to_i64
    limx = (n & ~{{lanes - 1}}).to_i64
    asm("xorq $0, $0
         cmpq $4, $0
         jge 2f
         1:
         v{{load.id}} ($2, $0, {{size}}), %ymm0
         v{{load.id}} 32($2, $0, {{size}}), %ymm1
         v{{load.id}} 64($2, $0, {{size}}), %ymm2
         v{{load.id}} 96($2, $0, {{size}}), %ymm3
         v{{opcode.id}} ($3, $0, {{size}}), %ymm0, %ymm0
         v{{opcode.id}} 32($3, $0, {{size}}), %ymm1, %ymm1
         v{{opcode.id}} 64($3, $0, {{size}}), %ymm2, %ymm2
         v{{opcode.id}} 96($3, $0, {{size}}), %ymm3, %ymm3
         v{{store.id}} %ymm0, ($1, $0, {{size}})
         v{{store.id}} %ymm1, 32($1, $0, {{size}})
         v{{store.id}} %ymm2, 64($1, $0, {{size}})
         v{{store.id}} %ymm3, 96($1, $0, {{size}})
         addq $${{lanes * 8}}, $0
         cmpq $4, $0
         jl 1b
         2:
         cmpq $5, $0
         jge 3f
         4:
         v{{load.id}} ($2, $0, {{size}}), %ymm0
         v{{opcode.id}} ($3, $0, {{size}}), %ymm0, %ymm0
         v{{store.id}} %ymm0, ($1, $0, {{size}})
         addq $${{lanes * 2}}, $0
         cmpq $5, $0
         jl 4b
         3:
         cmpq $6, $0
         jge 5f
         v{{load.id}} ($2, $0, {{size}}), %xmm0
         v{{opcode.id}} ($3, $0, {{size}}), %xmm0, %xmm0
         v{{store.id}} %xmm0, ($1, $0, {{size}})
         addq $${{lanes}}, $0
         5:
         vzeroupper"
            : "=&r"(i)
            : "r"(dest), "r"(left), "r"(right), "r"(lim4), "r"(lim1), "r"(limx)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory"
            : "volatile")
  end

  # The loops of an elementwise kernel whose step is longer than one
  # instruction, in one asm statement, shaped like `elementwise_loops`:
  # `unroll` vectors a step (1, 2 or 4), then one, then a half (an XMM
  # register) if that many elements remain, leaving `i` at the first element
  # they did not cover. The caller defines `i`, `n`, `dest`, `left` and
  # `right` (`left` again for one input); `third` is the third input's
  # pointer and `extra` a 64-bit value for `setup` (a shift count, say).
  #
  # `body` works on one vector, with these names for its registers: `%A`
  # holds `left`'s vector and, at the end, the result; `%B` holds `right`'s
  # (`inputs` 2 or 3) and `%C` `third`'s (`inputs` 3); `%T0` to `%T3` are
  # scratch (`temps` of them); `%K0` and `%K1` are constants that `setup`
  # puts in place once, before the loops, and `%E` names `extra` there.
  # `%M` and `%N` are `right`'s and `third`'s vectors in memory: a body that
  # reads `right` once uses `%M` as that instruction's memory operand, and
  # the step then does not load `%B` (`%N` and `%C` likewise). For mul_high
  # and bit_andnot at 256 to 4,096 elements that ran 0.98-1.30x as fast as a
  # separate load on Zen 3, 4 and 5, and 0.93-1.09x on Ice Lake.
  # Each vector of a step gets its own registers, so the vectors' bodies are
  # independent. Every step loads its inputs before it stores, so `dest` may
  # be `left` or `right` itself.
  macro stream_loops(type, lanes, inputs, body, setup = "", unroll = 4, temps = 0, third = left, extra = 0_i64)
    {% t = type.stringify %}
    {% size = (t == "Int8" || t == "UInt8") ? 1 : ((t == "Int16" || t == "UInt16") ? 2 : ((t == "Int32" || t == "UInt32" || t == "Float32") ? 4 : 8)) %}
    {% per = inputs + temps %}
    {% fold_b = body.includes?("%M") %}
    {% fold_c = body.includes?("%N") %}
    {% if unroll * per > 14 %}
      {% raise "stream_loops: #{unroll} vectors of #{per} registers do not fit beside two constants" %}
    {% end %}
    {% unless unroll == 1 || unroll == 2 || unroll == 4 %}
      {% raise "stream_loops: unroll must be 1, 2 or 4" %}
    {% end %}
    {% steps = [] of StringLiteral %}
    {% for width in ["ymm", "xmm"] %}
      {% for s in 0...unroll %}
        {% base = s * per %}
        {% text = body.gsub(/%A/, "%" + width + base.stringify) %}
        {% text = text.gsub(/%B/, "%" + width + (base + 1).stringify) %}
        {% text = text.gsub(/%C/, "%" + width + (base + 2).stringify) %}
        {% text = text.gsub(/%T0/, "%" + width + (base + inputs).stringify) %}
        {% text = text.gsub(/%T1/, "%" + width + (base + inputs + 1).stringify) %}
        {% text = text.gsub(/%T2/, "%" + width + (base + inputs + 2).stringify) %}
        {% text = text.gsub(/%T3/, "%" + width + (base + inputs + 3).stringify) %}
        {% text = text.gsub(/%K0/, "%" + width + "15").gsub(/%K1/, "%" + width + "14") %}
        {% text = text.gsub(/%M/, (s * 32).stringify + "($3, $0, " + size.stringify + ")") %}
        {% text = text.gsub(/%N/, (s * 32).stringify + "($7, $0, " + size.stringify + ")") %}
        {% steps << text %}
      {% end %}
    {% end %}
    {% prologue = setup.gsub(/%K0/, "%ymm15").gsub(/%K1/, "%ymm14").gsub(/%E/, "$8") %}
    lim4 = (n & ~{{lanes * 2 * unroll - 1}}).to_i64
    lim1 = (n & ~{{lanes * 2 - 1}}).to_i64
    limx = (n & ~{{lanes - 1}}).to_i64
    asm("xorq $0, $0
         {{prologue.id}}
         cmpq $4, $0
         jge 2f
         1:
         {% for s in 0...unroll %}
           vmovdqu {{s * 32}}($2, $0, {{size}}), %ymm{{s * per}}
           {% if inputs >= 2 && !fold_b %}vmovdqu {{s * 32}}($3, $0, {{size}}), %ymm{{s * per + 1}}{% end %}
           {% if inputs == 3 && !fold_c %}vmovdqu {{s * 32}}($7, $0, {{size}}), %ymm{{s * per + 2}}{% end %}
         {% end %}
         {% for s in 0...unroll %}
           {{steps[s].id}}
         {% end %}
         {% for s in 0...unroll %}
           vmovdqu %ymm{{s * per}}, {{s * 32}}($1, $0, {{size}})
         {% end %}
         addq $${{lanes * 2 * unroll}}, $0
         cmpq $4, $0
         jl 1b
         2:
         cmpq $5, $0
         jge 3f
         4:
         vmovdqu ($2, $0, {{size}}), %ymm0
         {% if inputs >= 2 && !fold_b %}vmovdqu ($3, $0, {{size}}), %ymm1{% end %}
         {% if inputs == 3 && !fold_c %}vmovdqu ($7, $0, {{size}}), %ymm2{% end %}
         {{steps[0].id}}
         vmovdqu %ymm0, ($1, $0, {{size}})
         addq $${{lanes * 2}}, $0
         cmpq $5, $0
         jl 4b
         3:
         cmpq $6, $0
         jge 5f
         vmovdqu ($2, $0, {{size}}), %xmm0
         {% if inputs >= 2 && !fold_b %}vmovdqu ($3, $0, {{size}}), %xmm1{% end %}
         {% if inputs == 3 && !fold_c %}vmovdqu ($7, $0, {{size}}), %xmm2{% end %}
         {{steps[unroll].id}}
         vmovdqu %xmm0, ($1, $0, {{size}})
         addq $${{lanes}}, $0
         5:
         vzeroupper"
            : "=&r"(i)
            : "r"(dest), "r"(left), "r"(right), "r"(lim4), "r"(lim1), "r"(limx), "r"({{third}}), "r"({{extra}})
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory"
            : "volatile")
  end

  # Each kernel is a slice method, inlined where it is called, around one that
  # takes the three pointers and the length: four arguments in registers, where
  # three slices passed nine, some on the stack.
  macro numeric_kernel(name, type, lanes, load, opcode, store)
    @[AlwaysInline]
    def self.{{name.id}}(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}})) : Nil
      {{name.id}}_avx2(dst.to_unsafe, a.to_unsafe, b.to_unsafe, dst.size)
    end

    @[TargetFeature("+avx2")]
    def self.{{name.id}}_avx2(dest : Pointer({{type}}), left : Pointer({{type}}), right : Pointer({{type}}), n : Int32) : Nil
      i = 0_i64
      elementwise_loops {{type}}, {{lanes}}, {{load}}, {{opcode}}, {{store}}
      while i < n
        {% if name == :add %}
          {% if type == Int8 || type == UInt8 || type == Int16 || type == UInt16 || type == Int32 || type == UInt32 || type == Int64 || type == UInt64 %}
            dest[i] = left[i] &+ right[i]
          {% else %}
            dest[i] = left[i] + right[i]
          {% end %}
        {% elsif name == :sub %}
          {% if type == Int8 || type == UInt8 || type == Int16 || type == UInt16 || type == Int32 || type == UInt32 || type == Int64 || type == UInt64 %}
            dest[i] = left[i] &- right[i]
          {% else %}
            dest[i] = left[i] - right[i]
          {% end %}
        {% elsif name == :mul %}
          {% if type == Int16 || type == UInt16 %}
            dest[i] = left[i] &* right[i]
          {% else %}
            dest[i] = left[i] * right[i]
          {% end %}
        {% elsif name == :div %}
          dest[i] = left[i] / right[i]
        {% else %}
          Scalar.{{name.id}}(Slice.new(dest + i, n - i), Slice.new(left + i, n - i), Slice.new(right + i, n - i))
          break
        {% end %}
        i += 1
      end
    end
  end

  macro integer_family(type, lanes, suffix)
    numeric_kernel add, {{type}}, {{lanes}}, movdqu, padd{{suffix.id}}, movdqu
    numeric_kernel sub, {{type}}, {{lanes}}, movdqu, psub{{suffix.id}}, movdqu
  end

  integer_family Int8, 16, b
  integer_family UInt8, 16, b
  integer_family Int16, 8, w
  integer_family UInt16, 8, w
  integer_family Int32, 4, d
  integer_family UInt32, 4, d
  integer_family Int64, 2, q
  integer_family UInt64, 2, q

  macro bitwise_family(type, lanes)
    numeric_kernel bit_and, {{type}}, {{lanes}}, movdqu, pand, movdqu
    numeric_kernel bit_or, {{type}}, {{lanes}}, movdqu, por, movdqu
    numeric_kernel bit_xor, {{type}}, {{lanes}}, movdqu, pxor, movdqu
  end

  bitwise_family Int8, 16
  bitwise_family UInt8, 16
  bitwise_family Int16, 8
  bitwise_family UInt16, 8
  bitwise_family Int32, 4
  bitwise_family UInt32, 4
  bitwise_family Int64, 2
  bitwise_family UInt64, 2

  # AVX2 YMM and VEX XMM memory forms selected from the supplied XML.
  # numeric_kernel handles partial vectors with scalar code.
  numeric_kernel min, UInt8, 16, movdqu, pminub, movdqu
  numeric_kernel max, UInt8, 16, movdqu, pmaxub, movdqu
  numeric_kernel min, Int16, 8, movdqu, pminsw, movdqu
  numeric_kernel max, Int16, 8, movdqu, pmaxsw, movdqu
  numeric_kernel equal_mask, UInt8, 16, movdqu, pcmpeqb, movdqu
  numeric_kernel equal_mask, Int16, 8, movdqu, pcmpeqw, movdqu
  numeric_kernel greater_mask, Int16, 8, movdqu, pcmpgtw, movdqu

  # AVX2 direct min/max forms; SSE2 fallback synthesizes the
  # SSE4.1-only 128-bit operations rather than issuing unsupported opcodes.
  numeric_kernel min, Int8, 16, movdqu, pminsb, movdqu
  numeric_kernel max, Int8, 16, movdqu, pmaxsb, movdqu
  numeric_kernel min, UInt16, 8, movdqu, pminuw, movdqu
  numeric_kernel max, UInt16, 8, movdqu, pmaxuw, movdqu
  numeric_kernel equal_mask, Int8, 16, movdqu, pcmpeqb, movdqu
  numeric_kernel greater_mask, Int8, 16, movdqu, pcmpgtb, movdqu
  numeric_kernel equal_mask, UInt16, 8, movdqu, pcmpeqw, movdqu

  # AVX2 has no unsigned-word greater-than mask; use saturating
  # subtraction and invert the zero comparison in both vector widths.
  @[AlwaysInline]
  def self.greater_mask(dst : Slice(UInt16), a : Slice(UInt16), b : Slice(UInt16)) : Nil
    greater_mask_avx2(dst.to_unsafe, a.to_unsafe, b.to_unsafe, dst.size)
  end

  @[TargetFeature("+avx2")]
  def self.greater_mask_avx2(dest : Pointer(UInt16), left : Pointer(UInt16), right : Pointer(UInt16), n : Int32) : Nil
    i = 0
    while i <= n - 16
      asm("vmovdqu ($1), %ymm0
           vpsubusw ($2), %ymm0, %ymm0
           vpxor %ymm1, %ymm1, %ymm1
           vpcmpeqw %ymm1, %ymm0, %ymm0
           vpcmpeqw %ymm1, %ymm1, %ymm1
           vpxor %ymm1, %ymm0, %ymm0
           vmovdqu %ymm0, ($0)"
              :: "r"(dest + i), "r"(left + i), "r"(right + i)
              : "ymm0", "ymm1", "memory" : "volatile")
      i += 16
    end
    if n - i >= 8
      asm("vmovdqu ($1), %xmm0
           vpsubusw ($2), %xmm0, %xmm0
           vpxor %xmm1, %xmm1, %xmm1
           vpcmpeqw %xmm1, %xmm0, %xmm0
           vpcmpeqw %xmm1, %xmm1, %xmm1
           vpxor %xmm1, %xmm0, %xmm0
           vmovdqu %xmm0, ($0)"
              :: "r"(dest + i), "r"(left + i), "r"(right + i)
              : "xmm0", "xmm1", "memory" : "volatile")
      i += 8
    end
    asm("vzeroupper" ::: "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15" : "volatile")
    if i < n
      Scalar.greater_mask(Slice.new(dest + i, n - i), Slice.new(left + i, n - i), Slice.new(right + i, n - i))
    end
  end

  numeric_kernel mul, Int16, 8, movdqu, pmullw, movdqu
  numeric_kernel mul, UInt16, 8, movdqu, pmullw, movdqu

  macro saturating_kernel(name, type, lanes, opcode)
    @[AlwaysInline]
    def self.{{name.id}}(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}})) : Nil
      {{name.id}}_avx2(dst.to_unsafe, a.to_unsafe, b.to_unsafe, dst.size)
    end

    @[TargetFeature("+avx2")]
    def self.{{name.id}}_avx2(dest : Pointer({{type}}), left : Pointer({{type}}), right : Pointer({{type}}), n : Int32) : Nil
      i = 0_i64
      elementwise_loops {{type}}, {{lanes}}, movdqu, {{opcode}}, movdqu
      if i < n
        Scalar.{{name.id}}(Slice.new(dest + i, n - i), Slice.new(left + i, n - i), Slice.new(right + i, n - i))
      end
    end
  end

  saturating_kernel add_saturating, Int8, 16, paddsb
  saturating_kernel add_saturating, UInt8, 16, paddusb
  saturating_kernel add_saturating, Int16, 8, paddsw
  saturating_kernel add_saturating, UInt16, 8, paddusw
  saturating_kernel sub_saturating, Int8, 16, psubsb
  saturating_kernel sub_saturating, UInt8, 16, psubusb
  saturating_kernel sub_saturating, Int16, 8, psubsw
  saturating_kernel sub_saturating, UInt16, 8, psubusw

  numeric_kernel add, Float32, 4, movups, addps, movups
  numeric_kernel sub, Float32, 4, movups, subps, movups
  numeric_kernel mul, Float32, 4, movups, mulps, movups
  numeric_kernel div, Float32, 4, movups, divps, movups
  numeric_kernel add, Float64, 2, movupd, addpd, movupd
  numeric_kernel sub, Float64, 2, movupd, subpd, movupd
  numeric_kernel mul, Float64, 2, movupd, mulpd, movupd
  numeric_kernel div, Float64, 2, movupd, divpd, movupd

  # :nodoc: Lane numbers for the masks of `sum_avx2`'s last, partial block.
  SUM_LANES_32 = StaticArray(Int32, 32).new { |i| i }
  # :nodoc: As `SUM_LANES_32`, for Float64's 16 lanes.
  SUM_LANES_16 = StaticArray(Int64, 16).new { |i| i.to_i64 }

  # `SIMD.sum` (src/simd/ops/float_sum.cr): adds the first `limit` elements, a
  # whole number of 128-byte blocks, into four accumulators that hold a
  # block's partial sums, element `j` of every block going to partial `j`;
  # then the `rest` elements after them, fewer than a block, with masked loads
  # that read nothing past them (a masked-off lane adds +0.0, which leaves a
  # partial unchanged); then folds the partials pairwise in registers and
  # stores the sum to `total`. Each partial is one chain of additions, so the
  # loop runs at one block per addition latency: more registers, or AVX-512's,
  # would not make it faster.
  {% for entry in [{Float32, "ps", 32, "d", "SUM_LANES_32"}, {Float64, "pd", 16, "q", "SUM_LANES_16"}] %}
    @[TargetFeature("+avx2")]
    def self.sum_avx2(src : Pointer({{entry[0]}}), limit : Int64, rest : Int64, total : Pointer({{entry[0]}})) : Nil
      lanes = {{entry[4].id}}.to_unsafe
      i = 0_i64
      asm("xorq $0, $0
           vxorps %ymm0, %ymm0, %ymm0
           vxorps %ymm1, %ymm1, %ymm1
           vxorps %ymm2, %ymm2, %ymm2
           vxorps %ymm3, %ymm3, %ymm3
           cmpq $2, $0
           jge 2f
           1:
           vadd{{entry[1].id}} ($1, $0, {{128 // entry[2]}}), %ymm0, %ymm0
           vadd{{entry[1].id}} 32($1, $0, {{128 // entry[2]}}), %ymm1, %ymm1
           vadd{{entry[1].id}} 64($1, $0, {{128 // entry[2]}}), %ymm2, %ymm2
           vadd{{entry[1].id}} 96($1, $0, {{128 // entry[2]}}), %ymm3, %ymm3
           addq $${{entry[2]}}, $0
           cmpq $2, $0
           jl 1b
           2:
           testq $3, $3
           jz 3f
           vmovq $3, %xmm4
           vpbroadcast{{entry[3].id}} %xmm4, %ymm4
           vpcmpgt{{entry[3].id}} ($4), %ymm4, %ymm5
           vmaskmov{{entry[1].id}} ($1, $0, {{128 // entry[2]}}), %ymm5, %ymm6
           vadd{{entry[1].id}} %ymm6, %ymm0, %ymm0
           vpcmpgt{{entry[3].id}} 32($4), %ymm4, %ymm5
           vmaskmov{{entry[1].id}} 32($1, $0, {{128 // entry[2]}}), %ymm5, %ymm6
           vadd{{entry[1].id}} %ymm6, %ymm1, %ymm1
           vpcmpgt{{entry[3].id}} 64($4), %ymm4, %ymm5
           vmaskmov{{entry[1].id}} 64($1, $0, {{128 // entry[2]}}), %ymm5, %ymm6
           vadd{{entry[1].id}} %ymm6, %ymm2, %ymm2
           vpcmpgt{{entry[3].id}} 96($4), %ymm4, %ymm5
           vmaskmov{{entry[1].id}} 96($1, $0, {{128 // entry[2]}}), %ymm5, %ymm6
           vadd{{entry[1].id}} %ymm6, %ymm3, %ymm3
           3:
           vadd{{entry[1].id}} %ymm2, %ymm0, %ymm0
           vadd{{entry[1].id}} %ymm3, %ymm1, %ymm1
           vadd{{entry[1].id}} %ymm1, %ymm0, %ymm0
           vextractf128 $$1, %ymm0, %xmm1
           vadd{{entry[1].id}} %xmm1, %xmm0, %xmm0
           {% if entry[0].stringify == "Float32" %}
             vmovhlps %xmm0, %xmm0, %xmm1
             vaddps %xmm1, %xmm0, %xmm0
             vmovshdup %xmm0, %xmm1
             vaddss %xmm1, %xmm0, %xmm0
             vmovss %xmm0, ($5)
           {% else %}
             vunpckhpd %xmm0, %xmm0, %xmm1
             vaddsd %xmm1, %xmm0, %xmm0
             vmovsd %xmm0, ($5)
           {% end %}
           vzeroupper"
              : "=&r"(i)
              : "r"(src), "r"(limit), "r"(rest), "r"(lanes), "r"(total)
              : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory"
              : "volatile")
    end
  {% end %}
end
