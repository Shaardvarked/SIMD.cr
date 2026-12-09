# Manually audited `abs_wrapping` and integer min/max instruction paths. 128-bit
# optional ISAs are independently CPUID-gated at their callers; explicit SSE2
# uses SSE2 only.
module SIMD::X86::SSE2
  # SSE2 wrapping abs: (x XOR (x < 0 ? -1 : 0)) - sign_mask.
  # INT16_MIN intentionally remains INT16_MIN, matching PABSW semantics.
  def self.abs_wrapping(dst : Slice(Int16), src : Slice(Int16)) : Nil
    i = 0
    while i <= dst.size - 8
      asm("movdqu ($1), %xmm0
           pxor %xmm1, %xmm1
           pcmpgtw %xmm0, %xmm1
           pxor %xmm1, %xmm0
           psubw %xmm1, %xmm0
           movdqu %xmm0, ($0)"
              :: "r"(dst.to_unsafe + i), "r"(src.to_unsafe + i)
              : "xmm0", "xmm1", "memory" : "volatile")
      i += 8
    end
    while i < dst.size
      value = src[i]
      dst[i] = value < 0 ? (0_i16 &- value) : value
      i += 1
    end
  end

  # SSE2 lacks 32-bit signed/unsigned packed min/max. Compare then blend with
  # XOR/AND. Unsigned comparison toggles only the sign bit of both operands.
  macro extended_minmax(name, type)
    def self.{{name.id}}(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}})) : Nil
      i = 0
      while i <= dst.size - 4
        asm("movdqu ($1), %xmm0
             movdqu ($2), %xmm1
             movdqa %xmm0, %xmm2
             {% if type.stringify == "UInt32" %}
               pcmpeqd %xmm4, %xmm4
               pslld $$31, %xmm4
               pxor %xmm4, %xmm2
               movdqa %xmm1, %xmm5
               pxor %xmm4, %xmm5
               pcmpgtd %xmm5, %xmm2
             {% else %}
               pcmpgtd %xmm1, %xmm2
             {% end %}
             movdqa %xmm0, %xmm3
             pxor %xmm1, %xmm3
             pand %xmm2, %xmm3
             {% if name.stringify == "min" %}
               pxor %xmm3, %xmm0
               movdqu %xmm0, ($0)
             {% else %}
               pxor %xmm3, %xmm1
               movdqu %xmm1, ($0)
             {% end %}"
            :: "r"(dst.to_unsafe + i), "r"(a.to_unsafe + i), "r"(b.to_unsafe + i)
            : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "memory" : "volatile")
        i += 4
      end
      if i < dst.size
        Scalar.{{name.id}}(dst[i, dst.size - i], a[i, dst.size - i], b[i, dst.size - i])
      end
    end
  end

  extended_minmax min, Int32
  extended_minmax max, Int32
  extended_minmax min, UInt32
  extended_minmax max, UInt32
end

# :nodoc:
module SIMD::X86::SSSE3
  @[TargetFeature("+ssse3")]
  def self.abs_wrapping(dst : Slice(Int16), src : Slice(Int16)) : Nil
    i = 0
    while i <= dst.size - 8
      asm("movdqu ($1), %xmm0
           pabsw %xmm0, %xmm0
           movdqu %xmm0, ($0)"
              :: "r"(dst.to_unsafe + i), "r"(src.to_unsafe + i)
              : "xmm0", "memory" : "volatile")
      i += 8
    end
    if i < dst.size
      Scalar.abs_wrapping(dst[i, dst.size - i], src[i, dst.size - i])
    end
  end
end

# The SSE4.1 min/max instruction has a register-register form. Load both
# inputs before combining: the earlier mixed register/memory inline-asm form
# was reproduced as unsafe under optimized nested callers in Crystal 1.21.

# :nodoc:
module SIMD::X86::SSE41
  macro extended_minmax(name, type, opcode)
    @[TargetFeature("+sse4.1")]
    def self.{{name.id}}(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}})) : Nil
      i = 0
      while i <= dst.size - 4
        asm("movdqu ($1), %xmm0
             movdqu ($2), %xmm1
             {{opcode.id}} %xmm1, %xmm0
             movdqu %xmm0, ($0)"
            :: "r"(dst.to_unsafe + i), "r"(a.to_unsafe + i), "r"(b.to_unsafe + i)
            : "xmm0", "xmm1", "memory" : "volatile")
        i += 4
      end
      if i < dst.size
        Scalar.{{name.id}}(dst[i, dst.size - i], a[i, dst.size - i], b[i, dst.size - i])
      end
    end
  end

  extended_minmax min, Int32, pminsd
  extended_minmax max, Int32, pmaxsd
  extended_minmax min, UInt32, pminud
  extended_minmax max, UInt32, pmaxud
end

module SIMD::X86::AVX2
  @[TargetFeature("+avx2")]
  def self.abs_wrapping(dst : Slice(Int16), src : Slice(Int16)) : Nil
    i = 0
    while i <= dst.size - 16
      asm("vmovdqu ($1), %ymm0
           vpabsw %ymm0, %ymm0
           vmovdqu %ymm0, ($0)"
              :: "r"(dst.to_unsafe + i), "r"(src.to_unsafe + i)
              : "ymm0", "memory" : "volatile")
      i += 16
    end
    if dst.size - i >= 8
      asm("vmovdqu ($1), %xmm0
           vpabsw %xmm0, %xmm0
           vmovdqu %xmm0, ($0)"
              :: "r"(dst.to_unsafe + i), "r"(src.to_unsafe + i)
              : "xmm0", "memory" : "volatile")
      i += 8
    end
    asm("vzeroupper" ::: "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15" : "volatile")
    if i < dst.size
      Scalar.abs_wrapping(dst[i, dst.size - i], src[i, dst.size - i])
    end
  end

  macro extended_minmax(name, type, opcode)
    @[TargetFeature("+avx2")]
    def self.{{name.id}}(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}})) : Nil
      i = 0
      while i <= dst.size - 8
        asm("vmovdqu ($1), %ymm0
             {{opcode.id}} ($2), %ymm0, %ymm0
             vmovdqu %ymm0, ($0)"
            :: "r"(dst.to_unsafe + i), "r"(a.to_unsafe + i), "r"(b.to_unsafe + i)
            : "ymm0", "memory" : "volatile")
        i += 8
      end
      if dst.size - i >= 4
        asm("vmovdqu ($1), %xmm0
             {{opcode.id}} ($2), %xmm0, %xmm0
             vmovdqu %xmm0, ($0)"
            :: "r"(dst.to_unsafe + i), "r"(a.to_unsafe + i), "r"(b.to_unsafe + i)
            : "xmm0", "memory" : "volatile")
        i += 4
      end
      asm("vzeroupper" ::: "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15" : "volatile")
      if i < dst.size
        Scalar.{{name.id}}(dst[i, dst.size - i], a[i, dst.size - i], b[i, dst.size - i])
      end
    end
  end

  extended_minmax min, Int32, vpminsd
  extended_minmax max, Int32, vpmaxsd
  extended_minmax min, UInt32, vpminud
  extended_minmax max, UInt32, vpmaxud
end
