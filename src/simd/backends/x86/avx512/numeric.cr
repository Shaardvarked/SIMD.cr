# x86-64 elementwise kernels for the AVX-512 tier: AVX-512 F, BW, DQ and VL,
# which `SIMD::CPU.avx512?` requires. `CPU.resolve_wide_inline` also checks
# AVX2, BMI2 and POPCNT. Eligible explicit `AVX512` calls run these kernels
# at every length. Auto also requires AVX-VNNI or AVX512-FP16 and at least
# `SIMD::ELEMENTWISE_AVX512_MIN` bytes (src/simd/runtime/cpu.cr).
#
# One asm statement runs the loops: four 64-byte vectors a step, then one,
# then the 1 to 63 bytes left under a mask of their length, so no element
# runs scalar code. Masked-off elements are neither read nor faulted on, and
# each step loads its `a` and `b` vectors before it stores, so `dst` may be
# `a` or `b` itself.
module SIMD::X86::AVX512
  # The kernel of one operation: an inlined slice method around one that takes
  # the three pointers and the length in registers. `op` is the instruction,
  # `mov` the unmasked move and `mmov` the masked one (an element-sized
  # `vmovdqu` for integers).
  macro elementwise_kernel(name, type, op, mov, mmov)
    {% t = type.stringify %}
    {% size = (t == "Int8" || t == "UInt8") ? 1 : ((t == "Int16" || t == "UInt16") ? 2 : ((t == "Int32" || t == "UInt32" || t == "Float32") ? 4 : 8)) %}
    {% lanes = 64 // size %}
    @[AlwaysInline]
    def self.{{name.id}}(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}})) : Nil
      {{name.id}}_avx512(dst.to_unsafe, a.to_unsafe, b.to_unsafe, dst.size)
    end

    @[TargetFeature("+avx512f,+avx512bw,+avx512dq,+avx512vl", cpu: "x86-64")]
    def self.{{name.id}}_avx512(dest : Pointer({{type}}), left : Pointer({{type}}), right : Pointer({{type}}), n : Int32) : Nil
      len = n.to_i64
      lim4 = len & -{{lanes * 4}}_i64
      lim1 = len & -{{lanes}}_i64
      # All lane counts are powers of two at most 64. Masking the
      # remainder keeps the shift count in 0..63, even for UInt8.
      # Also mask division itself. Inactive operands are zero, and 0/0
      # would spuriously set the floating-point invalid flag.
      tail = 1_u64.unsafe_shl(n & {{lanes - 1}}) &- 1_u64
      i = 0_i64
      asm("xorq $0, $0
           cmpq $4, $0
           jge 2f
           1:
           {{mov.id}} ($2, $0, {{size}}), %zmm0
           {{mov.id}} 64($2, $0, {{size}}), %zmm1
           {{mov.id}} 128($2, $0, {{size}}), %zmm2
           {{mov.id}} 192($2, $0, {{size}}), %zmm3
           {{op.id}} ($3, $0, {{size}}), %zmm0, %zmm0
           {{op.id}} 64($3, $0, {{size}}), %zmm1, %zmm1
           {{op.id}} 128($3, $0, {{size}}), %zmm2, %zmm2
           {{op.id}} 192($3, $0, {{size}}), %zmm3, %zmm3
           {{mov.id}} %zmm0, ($1, $0, {{size}})
           {{mov.id}} %zmm1, 64($1, $0, {{size}})
           {{mov.id}} %zmm2, 128($1, $0, {{size}})
           {{mov.id}} %zmm3, 192($1, $0, {{size}})
           addq $${{lanes * 4}}, $0
           cmpq $4, $0
           jl 1b
           2:
           cmpq $5, $0
           jge 3f
           4:
           {{mov.id}} ($2, $0, {{size}}), %zmm0
           {{op.id}} ($3, $0, {{size}}), %zmm0, %zmm0
           {{mov.id}} %zmm0, ($1, $0, {{size}})
           addq $${{lanes}}, $0
           cmpq $5, $0
           jl 4b
           3:
           cmpq $6, $0
           jge 5f
           kmovq $7, %k1
           {{mmov.id}} ($2, $0, {{size}}), %zmm0\{%k1}{z}
           {{mmov.id}} ($3, $0, {{size}}), %zmm1\{%k1}{z}
           {% if name.stringify == "div" %}
             {{op.id}} %zmm1, %zmm0, %zmm0\{%k1}
           {% else %}
             {{op.id}} %zmm1, %zmm0, %zmm0
           {% end %}
           {{mmov.id}} %zmm0, ($1, $0, {{size}})\{%k1}
           5:
           vzeroupper"
              : "=&r"(i)
              : "r"(dest), "r"(left), "r"(right), "r"(lim4), "r"(lim1), "r"(len), "r"(tail)
              : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "k1", "cc", "memory"
              : "volatile")
      SIMD::X86.finish_win64_avx
    end
  end

  {% for entry in [{Int8, "b", "vmovdqu8"}, {UInt8, "b", "vmovdqu8"}, {Int16, "w", "vmovdqu16"}, {UInt16, "w", "vmovdqu16"},
                   {Int32, "d", "vmovdqu32"}, {UInt32, "d", "vmovdqu32"}, {Int64, "q", "vmovdqu64"}, {UInt64, "q", "vmovdqu64"}] %}
    elementwise_kernel add, {{entry[0]}}, vpadd{{entry[1].id}}, vmovdqu64, {{entry[2].id}}
    elementwise_kernel sub, {{entry[0]}}, vpsub{{entry[1].id}}, vmovdqu64, {{entry[2].id}}
    elementwise_kernel bit_and, {{entry[0]}}, vpandq, vmovdqu64, {{entry[2].id}}
    elementwise_kernel bit_or, {{entry[0]}}, vporq, vmovdqu64, {{entry[2].id}}
    elementwise_kernel bit_xor, {{entry[0]}}, vpxorq, vmovdqu64, {{entry[2].id}}
  {% end %}

  {% for entry in [{Int8, "sb", "vmovdqu8"}, {UInt8, "usb", "vmovdqu8"}, {Int16, "sw", "vmovdqu16"}, {UInt16, "usw", "vmovdqu16"}] %}
    elementwise_kernel add_saturating, {{entry[0]}}, vpadd{{entry[1].id}}, vmovdqu64, {{entry[2].id}}
    elementwise_kernel sub_saturating, {{entry[0]}}, vpsub{{entry[1].id}}, vmovdqu64, {{entry[2].id}}
  {% end %}

  {% for entry in [{Int8, "sb", "vmovdqu8"}, {UInt8, "ub", "vmovdqu8"}, {Int16, "sw", "vmovdqu16"}, {UInt16, "uw", "vmovdqu16"}] %}
    elementwise_kernel min, {{entry[0]}}, vpmin{{entry[1].id}}, vmovdqu64, {{entry[2].id}}
    elementwise_kernel max, {{entry[0]}}, vpmax{{entry[1].id}}, vmovdqu64, {{entry[2].id}}
  {% end %}

  elementwise_kernel mul, Int16, vpmullw, vmovdqu64, vmovdqu16
  elementwise_kernel mul, UInt16, vpmullw, vmovdqu64, vmovdqu16

  {% for entry in [{Float32, "ps", "vmovups"}, {Float64, "pd", "vmovupd"}] %}
    elementwise_kernel add, {{entry[0]}}, vadd{{entry[1].id}}, {{entry[2].id}}, {{entry[2].id}}
    elementwise_kernel sub, {{entry[0]}}, vsub{{entry[1].id}}, {{entry[2].id}}, {{entry[2].id}}
    elementwise_kernel mul, {{entry[0]}}, vmul{{entry[1].id}}, {{entry[2].id}}, {{entry[2].id}}
    elementwise_kernel div, {{entry[0]}}, vdiv{{entry[1].id}}, {{entry[2].id}}, {{entry[2].id}}
  {% end %}
end
