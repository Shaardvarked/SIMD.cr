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

  # SSE2 register forms selected from the supplied x86 instruction XML.
  # MOVDQU loads are required before legacy packed arithmetic for unaligned slices.
  numeric_kernel min, UInt8, 16, movdqu, pminub, movdqu
  numeric_kernel max, UInt8, 16, movdqu, pmaxub, movdqu
  numeric_kernel min, Int16, 8, movdqu, pminsw, movdqu
  numeric_kernel max, Int16, 8, movdqu, pmaxsw, movdqu
  numeric_kernel equal_mask, UInt8, 16, movdqu, pcmpeqb, movdqu
  numeric_kernel equal_mask, Int16, 8, movdqu, pcmpeqw, movdqu
  numeric_kernel greater_mask, Int16, 8, movdqu, pcmpgtw, movdqu

  # Signed-byte min/max and unsigned-word min/max cannot use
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

  # `SIMD.sum` (src/simd/ops/float_sum.cr): adds the first `limit` elements, a
  # whole number of 128-byte blocks, into eight accumulators that hold a
  # block's partial sums, element `j` of every block going to partial `j`;
  # then the block at `tail` unless it is null (the rest of the input, padded
  # with +0.0); then folds the partials pairwise in registers and stores the
  # sum to `total`.
  {% for entry in [{Float32, "ps", 32}, {Float64, "pd", 16}] %}
    def self.sum_sse2(src : Pointer({{entry[0]}}), limit : Int64, tail : Pointer({{entry[0]}}), total : Pointer({{entry[0]}})) : Nil
      i = 0_i64
      asm("xorq $0, $0
           xorps %xmm0, %xmm0
           xorps %xmm1, %xmm1
           xorps %xmm2, %xmm2
           xorps %xmm3, %xmm3
           xorps %xmm4, %xmm4
           xorps %xmm5, %xmm5
           xorps %xmm6, %xmm6
           xorps %xmm7, %xmm7
           cmpq $2, $0
           jge 2f
           1:
           movups ($1, $0, {{128 // entry[2]}}), %xmm8
           movups 16($1, $0, {{128 // entry[2]}}), %xmm9
           movups 32($1, $0, {{128 // entry[2]}}), %xmm10
           movups 48($1, $0, {{128 // entry[2]}}), %xmm11
           movups 64($1, $0, {{128 // entry[2]}}), %xmm12
           movups 80($1, $0, {{128 // entry[2]}}), %xmm13
           movups 96($1, $0, {{128 // entry[2]}}), %xmm14
           movups 112($1, $0, {{128 // entry[2]}}), %xmm15
           add{{entry[1].id}} %xmm8, %xmm0
           add{{entry[1].id}} %xmm9, %xmm1
           add{{entry[1].id}} %xmm10, %xmm2
           add{{entry[1].id}} %xmm11, %xmm3
           add{{entry[1].id}} %xmm12, %xmm4
           add{{entry[1].id}} %xmm13, %xmm5
           add{{entry[1].id}} %xmm14, %xmm6
           add{{entry[1].id}} %xmm15, %xmm7
           addq $${{entry[2]}}, $0
           cmpq $2, $0
           jl 1b
           2:
           testq $3, $3
           jz 3f
           movups ($3), %xmm8
           movups 16($3), %xmm9
           movups 32($3), %xmm10
           movups 48($3), %xmm11
           movups 64($3), %xmm12
           movups 80($3), %xmm13
           movups 96($3), %xmm14
           movups 112($3), %xmm15
           add{{entry[1].id}} %xmm8, %xmm0
           add{{entry[1].id}} %xmm9, %xmm1
           add{{entry[1].id}} %xmm10, %xmm2
           add{{entry[1].id}} %xmm11, %xmm3
           add{{entry[1].id}} %xmm12, %xmm4
           add{{entry[1].id}} %xmm13, %xmm5
           add{{entry[1].id}} %xmm14, %xmm6
           add{{entry[1].id}} %xmm15, %xmm7
           3:
           add{{entry[1].id}} %xmm4, %xmm0
           add{{entry[1].id}} %xmm5, %xmm1
           add{{entry[1].id}} %xmm6, %xmm2
           add{{entry[1].id}} %xmm7, %xmm3
           add{{entry[1].id}} %xmm2, %xmm0
           add{{entry[1].id}} %xmm3, %xmm1
           add{{entry[1].id}} %xmm1, %xmm0
           {% if entry[0].stringify == "Float32" %}
             movhlps %xmm0, %xmm1
             addps %xmm1, %xmm0
             pshufd $$0x55, %xmm0, %xmm1
             addss %xmm1, %xmm0
             movss %xmm0, ($4)
           {% else %}
             movapd %xmm0, %xmm1
             unpckhpd %xmm1, %xmm1
             addsd %xmm1, %xmm0
             movsd %xmm0, ($4)
           {% end %}"
              : "=&r"(i)
              : "r"(src), "r"(limit), "r"(tail), "r"(total)
              : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15", "cc", "memory"
              : "volatile")
    end
  {% end %}
end
