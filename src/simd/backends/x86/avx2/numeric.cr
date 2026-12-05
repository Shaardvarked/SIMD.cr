# AVX2 YMM arithmetic plus VEX-encoded XMM remainder blocks. No FMA3,
# AVX-512, or other CPU features beyond AVX2 are assumed.
module SIMD::X86::AVX2
  macro numeric_kernel(name, type, lanes, load, opcode, store)
    @[TargetFeature("+avx2")]
    def self.{{name.id}}(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}})) : Nil
      dest = dst.to_unsafe
      left = a.to_unsafe
      right = b.to_unsafe
      i = 0
      while i <= dst.size - {{lanes * 2}}
        asm("v{{load.id}} ($1), %ymm0
             v{{opcode.id}} ($2), %ymm0, %ymm0
             v{{store.id}} %ymm0, ($0)"
                :: "r"(dest + i), "r"(left + i), "r"(right + i)
                : "ymm0", "memory"
                : "volatile")
        i += {{lanes * 2}}
      end
      if dst.size - i >= {{lanes}}
        asm("v{{load.id}} ($1), %xmm0
             v{{opcode.id}} ($2), %xmm0, %xmm0
             v{{store.id}} %xmm0, ($0)"
                :: "r"(dest + i), "r"(left + i), "r"(right + i)
                : "xmm0", "memory"
                : "volatile")
        i += {{lanes}}
      end
      asm("vzeroupper" ::: "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15" : "volatile")
      while i < dst.size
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

  # Exact AVX2 YMM and VEX XMM memory forms selected from the supplied XML.
  # Numeric kernel retains conservative scalar handling of partial vectors.
  numeric_kernel min, UInt8, 16, movdqu, pminub, movdqu
  numeric_kernel max, UInt8, 16, movdqu, pmaxub, movdqu
  numeric_kernel min, Int16, 8, movdqu, pminsw, movdqu
  numeric_kernel max, Int16, 8, movdqu, pmaxsw, movdqu
  numeric_kernel equal_mask, UInt8, 16, movdqu, pcmpeqb, movdqu
  numeric_kernel equal_mask, Int16, 8, movdqu, pcmpeqw, movdqu
  numeric_kernel greater_mask, Int16, 8, movdqu, pcmpgtw, movdqu

  # P03-A2 AVX2 direct min/max forms; SSE2 fallback synthesizes the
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
  @[TargetFeature("+avx2")]
  def self.greater_mask(dst : Slice(UInt16), a : Slice(UInt16), b : Slice(UInt16)) : Nil
    dest, left, right = dst.to_unsafe, a.to_unsafe, b.to_unsafe
    i = 0
    while i <= dst.size - 16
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
    if dst.size - i >= 8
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
    if i < dst.size
      Scalar.greater_mask(dst[i, dst.size - i], a[i, dst.size - i], b[i, dst.size - i])
    end
  end

  numeric_kernel mul, Int16, 8, movdqu, pmullw, movdqu
  numeric_kernel mul, UInt16, 8, movdqu, pmullw, movdqu

  macro saturating_kernel(name, type, lanes, opcode)
    @[TargetFeature("+avx2")]
    def self.{{name.id}}(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}})) : Nil
      dest = dst.to_unsafe
      left = a.to_unsafe
      right = b.to_unsafe
      i = 0
      while i <= dst.size - {{lanes * 2}}
        asm("vmovdqu ($1), %ymm0
             v{{opcode.id}} ($2), %ymm0, %ymm0
             vmovdqu %ymm0, ($0)"
                :: "r"(dest + i), "r"(left + i), "r"(right + i)
                : "ymm0", "memory"
                : "volatile")
        i += {{lanes * 2}}
      end
      if dst.size - i >= {{lanes}}
        asm("vmovdqu ($1), %xmm0
             v{{opcode.id}} ($2), %xmm0, %xmm0
             vmovdqu %xmm0, ($0)"
                :: "r"(dest + i), "r"(left + i), "r"(right + i)
                : "xmm0", "memory"
                : "volatile")
        i += {{lanes}}
      end
      asm("vzeroupper" ::: "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15" : "volatile")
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
