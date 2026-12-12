# `abs_wrapping` and integer min/max instruction paths. 128-bit optional ISAs
# are CPUID-gated independently at their callers; explicit SSE2 uses SSE2 only.
module SIMD::X86::SSE2
  # SSE2 wrapping abs: (x XOR (x < 0 ? -1 : 0)) - sign_mask.
  # INT16_MIN intentionally remains INT16_MIN, matching PABSW semantics.
  def self.abs_wrapping(dst : Slice(Int16), src : Slice(Int16)) : Nil
    i = 0_i64
    stop = dst.size.to_i64 & -8_i64
    while i < stop
      asm("movdqu ($1), %xmm0
           pxor %xmm1, %xmm1
           pcmpgtw %xmm0, %xmm1
           pxor %xmm1, %xmm0
           psubw %xmm1, %xmm0
           movdqu %xmm0, ($0)"
              :: "r"(dst.to_unsafe + i), "r"(src.to_unsafe + i)
              : "xmm0", "xmm1", "memory" : "volatile")
      i &+= 8
    end
    SIMD::Loops.unary_tail(abs_wrapping, Int16, 8, dst.to_unsafe, src.to_unsafe, i, dst.size)
  end

  # SSE2 lacks 32-bit signed/unsigned packed min/max. Compare then blend with
  # XOR/AND. Unsigned comparison toggles only the sign bit of both operands.
  macro extended_minmax(name, type)
    def self.{{name.id}}(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}})) : Nil
      i = 0_i64
      stop = dst.size.to_i64 & -4_i64
      while i < stop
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
        i &+= 4
      end
      SIMD::Loops.numeric_tail({{name}}, {{type}}, 4, dst.to_unsafe, a.to_unsafe, b.to_unsafe, i, dst.size)
    end
  end

  extended_minmax min, Int32
  extended_minmax max, Int32
  extended_minmax min, UInt32
  extended_minmax max, UInt32
end

# :nodoc:
module SIMD::X86::SSSE3
  @[TargetFeature("+ssse3", cpu: "x86-64")]
  def self.abs_wrapping(dst : Slice(Int16), src : Slice(Int16)) : Nil
    i = 0_i64
    stop = dst.size.to_i64 & -8_i64
    while i < stop
      asm("movdqu ($1), %xmm0
           pabsw %xmm0, %xmm0
           movdqu %xmm0, ($0)"
              :: "r"(dst.to_unsafe + i), "r"(src.to_unsafe + i)
              : "xmm0", "memory" : "volatile")
      i &+= 8
    end
    SIMD::Loops.unary_tail(abs_wrapping, Int16, 8, dst.to_unsafe, src.to_unsafe, i, dst.size)
  end
end

# The SSE4.1 min/max instruction has a register-register form. Load both
# inputs before combining: the earlier mixed register/memory inline-asm form
# was reproduced as unsafe under optimized nested callers in Crystal 1.21.

# :nodoc:
module SIMD::X86::SSE41
  macro extended_minmax(name, type, opcode)
    @[TargetFeature("+sse4.1", cpu: "x86-64")]
    def self.{{name.id}}(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}})) : Nil
      i = 0_i64
      stop = dst.size.to_i64 & -4_i64
      while i < stop
        asm("movdqu ($1), %xmm0
             movdqu ($2), %xmm1
             {{opcode.id}} %xmm1, %xmm0
             movdqu %xmm0, ($0)"
            :: "r"(dst.to_unsafe + i), "r"(a.to_unsafe + i), "r"(b.to_unsafe + i)
            : "xmm0", "xmm1", "memory" : "volatile")
        i &+= 4
      end
      SIMD::Loops.numeric_tail({{name}}, {{type}}, 4, dst.to_unsafe, a.to_unsafe, b.to_unsafe, i, dst.size)
    end
  end

  extended_minmax min, Int32, pminsd
  extended_minmax max, Int32, pmaxsd
  extended_minmax min, UInt32, pminud
  extended_minmax max, UInt32, pmaxud
end

module SIMD::X86::AVX2
  # Each kernel is a slice method, inlined where it is called, around one that
  # takes the pointers and the length (`stream_loops`, avx2/numeric.cr).
  @[AlwaysInline]
  def self.abs_wrapping(dst : Slice(Int16), src : Slice(Int16)) : Nil
    abs_wrapping_avx2(dst.to_unsafe, src.to_unsafe, dst.size)
  end

  # VPABSW leaves INT16_MIN as INT16_MIN, as `Scalar.abs_wrapping` does.
  @[TargetFeature("+avx2", cpu: "x86-64")]
  def self.abs_wrapping_avx2(dest : Pointer(Int16), left : Pointer(Int16), n : Int32) : Nil
    i = 0_i64
    right = left
    stream_loops Int16, 8, 1, "vpabsw %A, %A"
    SIMD::Loops.unary_tail(abs_wrapping, Int16, 8, dest, left, i, n)
  end

  macro extended_minmax(name, type, opcode)
    @[AlwaysInline]
    def self.{{name.id}}(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}})) : Nil
      {{name.id}}_avx2(dst.to_unsafe, a.to_unsafe, b.to_unsafe, dst.size)
    end

    @[TargetFeature("+avx2", cpu: "x86-64")]
    def self.{{name.id}}_avx2(dest : Pointer({{type}}), left : Pointer({{type}}), right : Pointer({{type}}), n : Int32) : Nil
      i = 0_i64
      stream_loops {{type}}, 4, 2, "{{opcode.id}} %M, %A, %A"
      SIMD::Loops.numeric_tail({{name}}, {{type}}, 4, dest, left, right, i, n)
    end
  end

  extended_minmax min, Int32, vpminsd
  extended_minmax max, Int32, vpmaxsd
  extended_minmax min, UInt32, vpminud
  extended_minmax max, UInt32, vpmaxud
end
