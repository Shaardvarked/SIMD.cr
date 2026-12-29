# :nodoc:
module SIMD::X86
  # The vector loops stop at the last complete step. Bound each remainder
  # to less than one step, including after the UInt16 128-lane batch.
  macro widen_tail(type, wide, lanes, dest, left, right, offset, n)
    %i = {{offset}}
    %remaining = {{n}}.to_i64 & {{lanes - 1}}_i64
    while %remaining > 0
      %x = SIMD::Unaligned.load({{left}} + %i, {{type}})
      %y = SIMD::Unaligned.load({{right}} + %i, {{type}})
      # The full product fits after widening both factors.
      SIMD::Unaligned.store({{dest}} + %i, {{wide}}, {{wide}}.new!(%x) &* {{wide}}.new!(%y))
      %i &+= 1_i64
      %remaining &-= 1_i64
    end
  end

  macro narrow_tail(source, target, lanes, dest, input, offset, n)
    %i = {{offset}}
    %remaining = {{n}}.to_i64 & {{lanes - 1}}_i64
    while %remaining > 0
      %x = SIMD::Unaligned.load({{input}} + %i, {{source}})
      {{dest}}[%i] = %x < {{target}}::MIN ? {{target}}::MIN : %x > {{target}}::MAX ? {{target}}::MAX : {{target}}.new!(%x)
      %i &+= 1_i64
      %remaining &-= 1_i64
    end
  end
end

module SIMD::X86::SSE2
  {% for type in [Int32, UInt32] %}
    # PMULUDQ gives lanes 0 and 2. A shifted copy supplies lanes 1 and 3;
    # low halves have identical modular semantics for signed and unsigned input.
    def self.mul(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}})) : Nil
      dest, left, right = dst.to_unsafe, a.to_unsafe, b.to_unsafe
      i = 0_i64
      stop = dst.size.to_i64 & -4_i64
      while i < stop
        asm("movdqu ($1), %xmm0
             movdqu ($2), %xmm1
             movdqa %xmm0, %xmm2
             movdqa %xmm1, %xmm3
             pmuludq %xmm1, %xmm0
             psrldq $$4, %xmm2
             psrldq $$4, %xmm3
             pmuludq %xmm3, %xmm2
             pshufd $$136, %xmm0, %xmm0
             pshufd $$136, %xmm2, %xmm2
             punpckldq %xmm2, %xmm0
             movdqu %xmm0, ($0)"
            :: "r"(dest + i), "r"(left + i), "r"(right + i)
            : "xmm0", "xmm1", "xmm2", "xmm3", "memory" : "volatile")
        i &+= 4_i64
      end
      SIMD::Loops.numeric_tail(mul, {{type}}, 4, dest, left, right, i, dst.size)
    end
  {% end %}

  {% for type, wide in {Int16 => Int32, UInt16 => UInt32} %}
    def self.mul_high(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}})) : Nil
      dest, left, right = dst.to_unsafe, a.to_unsafe, b.to_unsafe
      i = 0_i64
      stop = dst.size.to_i64 & -8_i64
      while i < stop
        asm("movdqu ($1), %xmm0
             movdqu ($2), %xmm1
             {% if type == Int16 %}pmulhw{% else %}pmulhuw{% end %} %xmm1, %xmm0
             movdqu %xmm0, ($0)"
            :: "r"(dest + i), "r"(left + i), "r"(right + i)
            : "xmm0", "xmm1", "memory" : "volatile")
        i &+= 8_i64
      end
      SIMD::Loops.numeric_tail(mul_high, {{type}}, 8, dest, left, right, i, dst.size)
    end

    def self.mul_widened(dst : Slice({{wide}}), a : Slice({{type}}), b : Slice({{type}})) : Nil
      dest, left, right = dst.to_unsafe, a.to_unsafe, b.to_unsafe
      i = 0_i64
      while i < (dst.size.to_i64 & -8_i64)
        asm("movdqu ($1), %xmm0
             movdqu ($2), %xmm1
             movdqa %xmm0, %xmm2
             pmullw %xmm1, %xmm0
             {% if type == Int16 %}pmulhw{% else %}pmulhuw{% end %} %xmm1, %xmm2
             movdqa %xmm0, %xmm3
             punpcklwd %xmm2, %xmm0
             punpckhwd %xmm2, %xmm3
             movdqu %xmm0, ($0)
             movdqu %xmm3, 16($0)"
            :: "r"(dest + i), "r"(left + i), "r"(right + i)
            : "xmm0", "xmm1", "xmm2", "xmm3", "memory" : "volatile")
        i &+= 8_i64
      end
      SIMD::X86.widen_tail({{type}}, {{wide}}, 8, dest, left, right, i, dst.size)
    end
  {% end %}

  {% for source, target in {Int16 => Int8, UInt16 => UInt8} %}
    def self.narrow_saturating(dst : Slice({{target}}), src : Slice({{source}})) : Nil
      dest, input = dst.to_unsafe, src.to_unsafe
      i = 0_i64
      while i < (dst.size.to_i64 & -16_i64)
        asm("movdqu ($1), %xmm0
             movdqu 16($1), %xmm1
             {% if source == UInt16 %}
               pcmpeqw %xmm4, %xmm4
               psrlw $$8, %xmm4
               movdqa %xmm0, %xmm2
               movdqa %xmm1, %xmm3
               psubusw %xmm4, %xmm2
               psubusw %xmm4, %xmm3
               psubw %xmm2, %xmm0
               psubw %xmm3, %xmm1
               packuswb %xmm1, %xmm0
             {% else %}
               packsswb %xmm1, %xmm0
             {% end %}
             movdqu %xmm0, ($0)"
            :: "r"(dest + i), "r"(input + i)
            : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "memory" : "volatile")
        i &+= 16_i64
      end
      SIMD::X86.narrow_tail({{source}}, {{target}}, 16, dest, input, i, dst.size)
    end
  {% end %}
end

# :nodoc:
module SIMD::X86::SSE41
  {% for type in [Int32, UInt32] %}
    @[TargetFeature("+sse4.1", cpu: "x86-64")]
    def self.mul(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}})) : Nil
      dest, left, right = dst.to_unsafe, a.to_unsafe, b.to_unsafe
      i = 0_i64
      stop = dst.size.to_i64 & -4_i64
      while i < stop
        asm("movdqu ($1), %xmm0
             movdqu ($2), %xmm1
             pmulld %xmm1, %xmm0
             movdqu %xmm0, ($0)"
            :: "r"(dest + i), "r"(left + i), "r"(right + i)
            : "xmm0", "xmm1", "memory" : "volatile")
        i &+= 4_i64
      end
      SIMD::Loops.numeric_tail(mul, {{type}}, 4, dest, left, right, i, dst.size)
    end
  {% end %}
end

module SIMD::X86::AVX2
  # Each kernel is a slice method, inlined where it is called, around one that
  # takes the pointers and the length (`stream_loops`, AVX2/numeric.cr).
  {% for type in [Int32, UInt32] %}
    @[AlwaysInline]
    def self.mul(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}})) : Nil
      mul_avx2(dst.to_unsafe, a.to_unsafe, b.to_unsafe, dst.size)
    end

    @[TargetFeature("+avx2", cpu: "x86-64")]
    def self.mul_avx2(dest : Pointer({{type}}), left : Pointer({{type}}), right : Pointer({{type}}), n : Int32) : Nil
      i = 0_i64
      stream_loops {{type}}, 4, 2, "vpmulld %M, %A, %A"
      SIMD::Loops.numeric_tail(mul, {{type}}, 4, dest, left, right, i, n)
    end
  {% end %}

  {% for type, wide in {Int16 => Int32, UInt16 => UInt32} %}
    @[AlwaysInline]
    def self.mul_high(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}})) : Nil
      mul_high_avx2(dst.to_unsafe, a.to_unsafe, b.to_unsafe, dst.size)
    end

    @[TargetFeature("+avx2", cpu: "x86-64")]
    def self.mul_high_avx2(dest : Pointer({{type}}), left : Pointer({{type}}), right : Pointer({{type}}), n : Int32) : Nil
      i = 0_i64
      stream_loops {{type}}, 8, 2, "{% if type.stringify == "Int16" %}vpmulhw{% else %}vpmulhuw{% end %} %M, %A, %A"
      SIMD::Loops.numeric_tail(mul_high, {{type}}, 8, dest, left, right, i, n)
    end

    @[TargetFeature("+avx2", cpu: "x86-64")]
    def self.mul_widened(dst : Slice({{wide}}), a : Slice({{type}}), b : Slice({{type}})) : Nil
      dest, left, right = dst.to_unsafe, a.to_unsafe, b.to_unsafe
      i = 0_i64
      while i < (dst.size.to_i64 & -16_i64)
        asm("vmovdqu ($1), %ymm0
             vmovdqu ($2), %ymm1
             vpmullw %ymm1, %ymm0, %ymm2
             {% if type == Int16 %}vpmulhw{% else %}vpmulhuw{% end %} %ymm1, %ymm0, %ymm3
             vpunpcklwd %ymm3, %ymm2, %ymm4
             vpunpckhwd %ymm3, %ymm2, %ymm5
             vperm2i128 $$32, %ymm5, %ymm4, %ymm0
             vperm2i128 $$49, %ymm5, %ymm4, %ymm1
             vmovdqu %ymm0, ($0)
             vmovdqu %ymm1, 32($0)"
            :: "r"(dest + i), "r"(left + i), "r"(right + i)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "memory" : "volatile")
        i &+= 16_i64
      end
      asm("vzeroupper" ::: "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15" : "volatile")
      SIMD::X86.widen_tail({{type}}, {{wide}}, 16, dest, left, right, i, dst.size)
      SIMD::X86.finish_win64_avx
    end
  {% end %}

  {% for source, target in {Int16 => Int8, UInt16 => UInt8} %}
    @[TargetFeature("+avx2", cpu: "x86-64")]
    def self.narrow_saturating(dst : Slice({{target}}), src : Slice({{source}})) : Nil
      dest, input = dst.to_unsafe, src.to_unsafe
      i = 0_i64
      {% if source == UInt16 %}
        # Batch four vectors under one clamp-mask setup. The older loop
        # reconstructed 0x00ff in every 32-element iteration, unlike C's
        # hoisted bound. Keep the original loop for the 32..127 remainder.
        while i < (dst.size.to_i64 & -128_i64)
          asm("vpcmpeqw %ymm4, %ymm4, %ymm4
               vpsrlw $$8, %ymm4, %ymm4
               {% for block in 0...4 %}
                 vmovdqu {{block * 64}}($1), %ymm0
                 vmovdqu {{block * 64 + 32}}($1), %ymm1
                 vpminuw %ymm4, %ymm0, %ymm0
                 vpminuw %ymm4, %ymm1, %ymm1
                 vpackuswb %ymm1, %ymm0, %ymm0
                 vpermq $$216, %ymm0, %ymm0
                 vmovdqu %ymm0, {{block * 32}}($0)
               {% end %}"
              :: "r"(dest + i), "r"(input + i)
              : "ymm0", "ymm1", "ymm4", "memory" : "volatile")
          i &+= 128_i64
        end
      {% end %}
      while i < (dst.size.to_i64 & -32_i64)
        asm("vmovdqu ($1), %ymm0
             vmovdqu 32($1), %ymm1
             {% if source == UInt16 %}
               vpcmpeqw %ymm4, %ymm4, %ymm4
               vpsrlw $$8, %ymm4, %ymm4
               vpminuw %ymm4, %ymm0, %ymm0
               vpminuw %ymm4, %ymm1, %ymm1
               vpackuswb %ymm1, %ymm0, %ymm0
             {% else %}
               vpacksswb %ymm1, %ymm0, %ymm0
             {% end %}
             vpermq $$216, %ymm0, %ymm0
             vmovdqu %ymm0, ($0)"
            :: "r"(dest + i), "r"(input + i)
            : "ymm0", "ymm1", "ymm4", "memory" : "volatile")
        i &+= 32_i64
      end
      asm("vzeroupper" ::: "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15" : "volatile")
      SIMD::X86.narrow_tail({{source}}, {{target}}, 32, dest, input, i, dst.size)
      SIMD::X86.finish_win64_avx
    end
  {% end %}
end
