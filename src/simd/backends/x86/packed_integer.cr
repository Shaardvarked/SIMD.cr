module SIMD::X86::SSE2
  {% for type in [Int32, UInt32] %}
    # PMULUDQ gives lanes 0 and 2. A shifted copy supplies lanes 1 and 3;
    # low halves have identical modular semantics for signed and unsigned input.
    def self.mul(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}})) : Nil
      dest, left, right = dst.to_unsafe, a.to_unsafe, b.to_unsafe
      i = 0
      while i <= dst.size - 4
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
        i += 4
      end
      while i < dst.size
        dest[i] = left[i] &* right[i]
        i += 1
      end
    end
  {% end %}

  {% for type, wide in {Int16 => Int32, UInt16 => UInt32} %}
    def self.mul_high(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}})) : Nil
      dest, left, right = dst.to_unsafe, a.to_unsafe, b.to_unsafe
      i = 0
      while i <= dst.size - 8
        asm("movdqu ($1), %xmm0
             movdqu ($2), %xmm1
             {% if type == Int16 %}pmulhw{% else %}pmulhuw{% end %} %xmm1, %xmm0
             movdqu %xmm0, ($0)"
            :: "r"(dest + i), "r"(left + i), "r"(right + i)
            : "xmm0", "xmm1", "memory" : "volatile")
        i += 8
      end
      while i < dst.size
        dest[i] = {{type}}.new!(({{wide}}.new(left[i]) * {{wide}}.new(right[i])) >> 16)
        i += 1
      end
    end

    def self.mul_widened(dst : Slice({{wide}}), a : Slice({{type}}), b : Slice({{type}})) : Nil
      dest, left, right = dst.to_unsafe, a.to_unsafe, b.to_unsafe
      i = 0
      while i <= dst.size - 8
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
        i += 8
      end
      while i < dst.size
        dest[i] = {{wide}}.new(left[i]) * {{wide}}.new(right[i])
        i += 1
      end
    end
  {% end %}

  {% for source, target in {Int16 => Int8, UInt16 => UInt8} %}
    def self.narrow_saturating(dst : Slice({{target}}), src : Slice({{source}})) : Nil
      dest, input = dst.to_unsafe, src.to_unsafe
      i = 0
      while i <= dst.size - 16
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
        i += 16
      end
      while i < dst.size
        value = input[i]
        dest[i] = value < {{target}}::MIN ? {{target}}::MIN : value > {{target}}::MAX ? {{target}}::MAX : {{target}}.new(value)
        i += 1
      end
    end
  {% end %}
end

# :nodoc:
module SIMD::X86::SSE41
  {% for type in [Int32, UInt32] %}
    @[TargetFeature("+sse4.1")]
    def self.mul(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}})) : Nil
      dest, left, right = dst.to_unsafe, a.to_unsafe, b.to_unsafe
      i = 0
      while i <= dst.size - 4
        asm("movdqu ($1), %xmm0
             movdqu ($2), %xmm1
             pmulld %xmm1, %xmm0
             movdqu %xmm0, ($0)"
            :: "r"(dest + i), "r"(left + i), "r"(right + i)
            : "xmm0", "xmm1", "memory" : "volatile")
        i += 4
      end
      while i < dst.size
        dest[i] = left[i] &* right[i]
        i += 1
      end
    end
  {% end %}
end

module SIMD::X86::AVX2
  {% for type in [Int32, UInt32] %}
    @[TargetFeature("+avx2")]
    def self.mul(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}})) : Nil
      dest, left, right = dst.to_unsafe, a.to_unsafe, b.to_unsafe
      i = 0
      while i <= dst.size - 8
        asm("vmovdqu ($1), %ymm0
             vmovdqu ($2), %ymm1
             vpmulld %ymm1, %ymm0, %ymm0
             vmovdqu %ymm0, ($0)"
            :: "r"(dest + i), "r"(left + i), "r"(right + i)
            : "ymm0", "ymm1", "memory" : "volatile")
        i += 8
      end
      asm("vzeroupper" ::: "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15" : "volatile")
      while i < dst.size
        dest[i] = left[i] &* right[i]
        i += 1
      end
    end
  {% end %}

  {% for type, wide in {Int16 => Int32, UInt16 => UInt32} %}
    @[TargetFeature("+avx2")]
    def self.mul_high(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}})) : Nil
      dest, left, right = dst.to_unsafe, a.to_unsafe, b.to_unsafe
      i = 0
      # Four blocks per ASM boundary; retain 16-element remainder path.
      while i <= dst.size - 64
        asm("{% for block in 0...4 %}
               vmovdqu {{block * 32}}($1), %ymm0
               vmovdqu {{block * 32}}($2), %ymm1
               {% if type == Int16 %}vpmulhw{% else %}vpmulhuw{% end %} %ymm1, %ymm0, %ymm0
               vmovdqu %ymm0, {{block * 32}}($0)
             {% end %}"
            :: "r"(dest + i), "r"(left + i), "r"(right + i)
            : "ymm0", "ymm1", "memory" : "volatile")
        i += 64
      end
      while i <= dst.size - 16
        asm("vmovdqu ($1), %ymm0
             vmovdqu ($2), %ymm1
             {% if type == Int16 %}vpmulhw{% else %}vpmulhuw{% end %} %ymm1, %ymm0, %ymm0
             vmovdqu %ymm0, ($0)"
            :: "r"(dest + i), "r"(left + i), "r"(right + i)
            : "ymm0", "ymm1", "memory" : "volatile")
        i += 16
      end
      asm("vzeroupper" ::: "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15" : "volatile")
      while i < dst.size
        dest[i] = {{type}}.new!(({{wide}}.new(left[i]) * {{wide}}.new(right[i])) >> 16)
        i += 1
      end
    end

    @[TargetFeature("+avx2")]
    def self.mul_widened(dst : Slice({{wide}}), a : Slice({{type}}), b : Slice({{type}})) : Nil
      dest, left, right = dst.to_unsafe, a.to_unsafe, b.to_unsafe
      i = 0
      while i <= dst.size - 16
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
        i += 16
      end
      asm("vzeroupper" ::: "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15" : "volatile")
      while i < dst.size
        dest[i] = {{wide}}.new(left[i]) * {{wide}}.new(right[i])
        i += 1
      end
    end
  {% end %}

  {% for source, target in {Int16 => Int8, UInt16 => UInt8} %}
    @[TargetFeature("+avx2")]
    def self.narrow_saturating(dst : Slice({{target}}), src : Slice({{source}})) : Nil
      dest, input = dst.to_unsafe, src.to_unsafe
      i = 0
      {% if source == UInt16 %}
        # Batch four vectors under one clamp-mask setup. The older loop
        # reconstructed 0x00ff in every 32-element iteration, unlike C's
        # hoisted bound. Keep the original loop for the 32..127 remainder.
        while i <= dst.size - 128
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
          i += 128
        end
      {% end %}
      while i <= dst.size - 32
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
        i += 32
      end
      asm("vzeroupper" ::: "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15" : "volatile")
      while i < dst.size
        value = input[i]
        dest[i] = value < {{target}}::MIN ? {{target}}::MIN : value > {{target}}::MAX ? {{target}}::MAX : {{target}}.new(value)
        i += 1
      end
    end
  {% end %}
end
