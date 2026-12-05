# Packed integer and floating-point arithmetic using the x86-64 SSE2 baseline.
# Registers are fully clobbered and every load/store is bounded by the slice.
module SIMD::X86::SSE2
  macro numeric_kernel(name, type, lanes, load, opcode, store)
    def self.{{name.id}}(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}})) : Nil
      dest = dst.to_unsafe
      left = a.to_unsafe
      right = b.to_unsafe
      i = 0
      while i <= dst.size - {{lanes}}
        asm("{{load.id}} ($1), %xmm0
             {{load.id}} ($2), %xmm1
             {{opcode.id}} %xmm1, %xmm0
             {{store.id}} %xmm0, ($0)"
                :: "r"(dest + i), "r"(left + i), "r"(right + i)
                : "xmm0", "xmm1", "memory"
                : "volatile")
        i += {{lanes}}
      end
      while i < dst.size
        # Full blocks use hardware; tails reuse the reference semantics.
        {% if name == :add %}
          {% if type == Int8 || type == UInt8 || type == Int16 || type == UInt16 || type == Int32 || type == UInt32 || type == Int64 || type == UInt64 %}
            dst[i] = a[i] &+ b[i]
          {% else %}
            dst[i] = a[i] + b[i]
          {% end %}
        {% elsif name == :sub %}
          {% if type == Int8 || type == UInt8 || type == Int16 || type == UInt16 || type == Int32 || type == UInt32 || type == Int64 || type == UInt64 %}
            dst[i] = a[i] &- b[i]
          {% else %}
            dst[i] = a[i] - b[i]
          {% end %}
        {% elsif name == :mul %}
          {% if type == Int16 || type == UInt16 %}
            dst[i] = a[i] &* b[i]
          {% else %}
            dst[i] = a[i] * b[i]
          {% end %}
        {% elsif name == :div %}
          dst[i] = a[i] / b[i]
        {% else %}
          Scalar.{{name.id}}(dst[i, dst.size - i], a[i, dst.size - i], b[i, dst.size - i])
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

  # Exact SSE2 register forms selected from the supplied x86 instruction XML.
  # MOVDQU loads are required before legacy packed arithmetic for unaligned slices.
  numeric_kernel min, UInt8, 16, movdqu, pminub, movdqu
  numeric_kernel max, UInt8, 16, movdqu, pmaxub, movdqu
  numeric_kernel min, Int16, 8, movdqu, pminsw, movdqu
  numeric_kernel max, Int16, 8, movdqu, pmaxsw, movdqu
  numeric_kernel equal_mask, UInt8, 16, movdqu, pcmpeqb, movdqu
  numeric_kernel equal_mask, Int16, 8, movdqu, pcmpeqw, movdqu
  numeric_kernel greater_mask, Int16, 8, movdqu, pcmpgtw, movdqu

  # P03-A2: signed-byte min/max and unsigned-word min/max cannot use
  # PMINSB/PMAXSB/PMINUW/PMAXUW at the SSE2 baseline (SSE4.1 only).
  # Signed byte: compare + XOR-mask-select. Unsigned word: saturating
  # subtraction yields the positive difference without wrapping.
  macro synthesized_minmax(name, type, lanes)
    def self.{{name.id}}(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}})) : Nil
      dest, left, right = dst.to_unsafe, a.to_unsafe, b.to_unsafe
      i = 0
      while i <= dst.size - {{lanes}}
        {% if type.stringify == "Int8" %}
          {% if name.stringify == "min" %}
            asm("movdqu ($1), %xmm0
                 movdqu ($2), %xmm1
                 movdqa %xmm0, %xmm2
                 pcmpgtb %xmm1, %xmm2
                 pxor %xmm0, %xmm1
                 pand %xmm2, %xmm1
                 pxor %xmm1, %xmm0
                 movdqu %xmm0, ($0)"
                 :: "r"(dest + i), "r"(left + i), "r"(right + i)
                 : "xmm0", "xmm1", "xmm2", "memory" : "volatile")
          {% else %}
            asm("movdqu ($1), %xmm0
                 movdqu ($2), %xmm1
                 movdqa %xmm0, %xmm2
                 pcmpgtb %xmm1, %xmm2
                 pxor %xmm1, %xmm0
                 pand %xmm2, %xmm0
                 pxor %xmm0, %xmm1
                 movdqu %xmm1, ($0)"
                 :: "r"(dest + i), "r"(left + i), "r"(right + i)
                 : "xmm0", "xmm1", "xmm2", "memory" : "volatile")
          {% end %}
        {% else %}
          {% if name.stringify == "min" %}
            asm("movdqu ($1), %xmm0
                 movdqu ($2), %xmm1
                 movdqa %xmm0, %xmm2
                 psubusw %xmm1, %xmm2
                 psubw %xmm2, %xmm0
                 movdqu %xmm0, ($0)"
                 :: "r"(dest + i), "r"(left + i), "r"(right + i)
                 : "xmm0", "xmm1", "xmm2", "memory" : "volatile")
          {% else %}
            asm("movdqu ($1), %xmm0
                 movdqu ($2), %xmm1
                 movdqa %xmm1, %xmm2
                 psubusw %xmm0, %xmm2
                 paddw %xmm2, %xmm0
                 movdqu %xmm0, ($0)"
                 :: "r"(dest + i), "r"(left + i), "r"(right + i)
                 : "xmm0", "xmm1", "xmm2", "memory" : "volatile")
          {% end %}
        {% end %}
        i += {{lanes}}
      end
      if i < dst.size
        Scalar.{{name.id}}(dst[i, dst.size - i], a[i, dst.size - i], b[i, dst.size - i])
      end
    end
  end

  synthesized_minmax min, Int8, 16
  synthesized_minmax max, Int8, 16
  synthesized_minmax min, UInt16, 8
  synthesized_minmax max, UInt16, 8
  numeric_kernel equal_mask, Int8, 16, movdqu, pcmpeqb, movdqu
  numeric_kernel greater_mask, Int8, 16, movdqu, pcmpgtb, movdqu
  numeric_kernel equal_mask, UInt16, 8, movdqu, pcmpeqw, movdqu

  # Unsigned greater-than: saturated a-b > 0; compare with zero and invert.
  # No signed comparison of unsigned words, and no SSE4 instruction.
  def self.greater_mask(dst : Slice(UInt16), a : Slice(UInt16), b : Slice(UInt16)) : Nil
    dest, left, right = dst.to_unsafe, a.to_unsafe, b.to_unsafe
    i = 0
    while i <= dst.size - 8
      asm("movdqu ($1), %xmm0
           movdqu ($2), %xmm1
           psubusw %xmm1, %xmm0
           pxor %xmm1, %xmm1
           pcmpeqw %xmm1, %xmm0
           pcmpeqw %xmm1, %xmm1
           pxor %xmm1, %xmm0
           movdqu %xmm0, ($0)"
              :: "r"(dest + i), "r"(left + i), "r"(right + i)
              : "xmm0", "xmm1", "memory" : "volatile")
      i += 8
    end
    if i < dst.size
      Scalar.greater_mask(dst[i, dst.size - i], a[i, dst.size - i], b[i, dst.size - i])
    end
  end

  numeric_kernel mul, Int16, 8, movdqu, pmullw, movdqu
  numeric_kernel mul, UInt16, 8, movdqu, pmullw, movdqu

  macro saturating_kernel(name, type, lanes, opcode)
    def self.{{name.id}}(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}})) : Nil
      dest = dst.to_unsafe
      left = a.to_unsafe
      right = b.to_unsafe
      i = 0
      while i <= dst.size - {{lanes}}
        asm("movdqu ($1), %xmm0
             movdqu ($2), %xmm1
             {{opcode.id}} %xmm1, %xmm0
             movdqu %xmm0, ($0)"
                :: "r"(dest + i), "r"(left + i), "r"(right + i)
                : "xmm0", "xmm1", "memory"
                : "volatile")
        i += {{lanes}}
      end
      if i < dst.size
        Scalar.{{name.id}}(dst[i, dst.size - i], a[i, dst.size - i], b[i, dst.size - i])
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

  numeric_kernel sub, Float32, 4, movups, subps, movups
  numeric_kernel div, Float32, 4, movups, divps, movups
  numeric_kernel add, Float64, 2, movupd, addpd, movupd
  numeric_kernel sub, Float64, 2, movupd, subpd, movupd
  numeric_kernel mul, Float64, 2, movupd, mulpd, movupd
  numeric_kernel div, Float64, 2, movupd, divpd, movupd
end
