# SSE2/AVX2 floating-point square root and bitwise sign operations.
# Explicit pointer locals are required at optimized ASM call boundaries.
module SIMD::X86::SSE2
  macro float_unary(name, type, lanes, suffix, sign_shift)
    def self.{{name.id}}(dst : Slice({{type}}), src : Slice({{type}})) : Nil
      d, s = dst.to_unsafe, src.to_unsafe
      i = 0
      while i <= dst.size - {{lanes}}
        {% if name.stringify == "sqrt" %}
          asm("movupd ($1), %xmm0
               sqrt{{suffix.id}} %xmm0, %xmm0
               movupd %xmm0, ($0)"
               :: "r"(d + i), "r"(s + i)
               : "xmm0", "memory" : "volatile")
        {% else %}
          asm("movdqu ($1), %xmm0
               pcmpeqd %xmm1, %xmm1
               {% if name.stringify == "abs_bits" %}
                 psrl{{sign_shift[0].id}} $${{sign_shift[1]}}, %xmm1
                 pand %xmm1, %xmm0
               {% else %}
                 psll{{sign_shift[0].id}} $${{sign_shift[2]}}, %xmm1
                 pxor %xmm1, %xmm0
               {% end %}
               movdqu %xmm0, ($0)"
               :: "r"(d + i), "r"(s + i)
               : "xmm0", "xmm1", "memory" : "volatile")
        {% end %}
        i += {{lanes}}
      end
      if i < dst.size
        Scalar.{{name.id}}(dst[i, dst.size - i], src[i, dst.size - i])
      end
    end
  end

  {% for entry in [{Float32, 4, "ps", {"d", 1, 31}}, {Float64, 2, "pd", {"q", 1, 63}}] %}
    {% type = entry[0] %}
    {% lanes = entry[1] %}
    {% suffix = entry[2] %}
    {% shift = entry[3] %}
    float_unary abs_bits, {{type}}, {{lanes}}, {{suffix}}, {{shift}}
    {% unless type.stringify == "Float32" %}
      float_unary negate_bits, {{type}}, {{lanes}}, {{suffix}}, {{shift}}
    {% end %}
    float_unary sqrt, {{type}}, {{lanes}}, {{suffix}}, {{shift}}
  {% end %}

  macro float_copy_sign(type, lanes, shift_opcode, shift_count)
    def self.copy_sign_bits(dst : Slice({{type}}), magnitude : Slice({{type}}), sign_source : Slice({{type}})) : Nil
      d, m, s = dst.to_unsafe, magnitude.to_unsafe, sign_source.to_unsafe
      i = 0
      while i <= dst.size - {{lanes}}
        asm("movdqu ($1), %xmm0
             movdqu ($2), %xmm1
             pcmpeqd %xmm2, %xmm2
             {{shift_opcode.id}} $${{shift_count}}, %xmm2
             pxor %xmm0, %xmm1
             pand %xmm2, %xmm1
             pxor %xmm1, %xmm0
             movdqu %xmm0, ($0)"
             :: "r"(d + i), "r"(m + i), "r"(s + i)
             : "xmm0", "xmm1", "xmm2", "memory" : "volatile")
        i += {{lanes}}
      end
      if i < dst.size
        Scalar.copy_sign_bits(dst[i, dst.size - i], magnitude[i, dst.size - i], sign_source[i, dst.size - i])
      end
    end
  end

  float_copy_sign Float64, 2, psllq, 63
end

module SIMD::X86::AVX2
  # Each kernel is a slice method, inlined where it is called, around one that
  # takes the pointers and the length (`stream_loops`, avx2/numeric.cr). The
  # sign mask is built once, in `%K0`.
  {% for entry in [{Float32, 4, "ps", "d", 31}, {Float64, 2, "pd", "q", 63}] %}
    {% type = entry[0] %}
    {% lanes = entry[1] %}
    {% for op in [:abs_bits, :negate_bits, :sqrt] %}
      @[AlwaysInline]
      def self.{{op.id}}(dst : Slice({{type}}), src : Slice({{type}})) : Nil
        {{op.id}}_avx2(dst.to_unsafe, src.to_unsafe, dst.size)
      end

      @[TargetFeature("+avx2")]
      def self.{{op.id}}_avx2(dest : Pointer({{type}}), left : Pointer({{type}}), n : Int32) : Nil
        i = 0_i64
        right = left
        {% if op == :abs_bits %}
          stream_loops {{type}}, {{lanes}}, 1, "vand{{entry[2].id}} %K0, %A, %A",
            setup: "vpcmpeqd %K0, %K0, %K0
                    vpsrl{{entry[3].id}} $$1, %K0, %K0"
        {% elsif op == :negate_bits %}
          stream_loops {{type}}, {{lanes}}, 1, "vxor{{entry[2].id}} %K0, %A, %A",
            setup: "vpcmpeqd %K0, %K0, %K0
                    vpsll{{entry[3].id}} $${{entry[4]}}, %K0, %K0"
        {% else %}
          stream_loops {{type}}, {{lanes}}, 1, "vsqrt{{entry[2].id}} %A, %A"
        {% end %}
        Scalar.{{op.id}}(Slice.new(dest + i, (n - i).to_i32), Slice.new(left + i, (n - i).to_i32)) if i < n
      end
    {% end %}

    @[AlwaysInline]
    def self.copy_sign_bits(dst : Slice({{type}}), magnitude : Slice({{type}}), sign_source : Slice({{type}})) : Nil
      copy_sign_bits_avx2(dst.to_unsafe, magnitude.to_unsafe, sign_source.to_unsafe, dst.size)
    end

    # The magnitude's bits with the sign bit of `right`: `a ^ ((a ^ b) & sign)`.
    @[TargetFeature("+avx2")]
    def self.copy_sign_bits_avx2(dest : Pointer({{type}}), left : Pointer({{type}}), right : Pointer({{type}}), n : Int32) : Nil
      i = 0_i64
      stream_loops {{type}}, {{lanes}}, 2, "vxor{{entry[2].id}} %M, %A, %B
                                             vand{{entry[2].id}} %K0, %B, %B
                                             vxor{{entry[2].id}} %B, %A, %A",
        setup: "vpcmpeqd %K0, %K0, %K0
                vpsll{{entry[3].id}} $${{entry[4]}}, %K0, %K0"
      if i < n
        rest = (n - i).to_i32
        Scalar.copy_sign_bits(Slice.new(dest + i, rest), Slice.new(left + i, rest), Slice.new(right + i, rest))
      end
    end
  {% end %}
end

# Float32 SSE2 negate/copy-sign kernels initialize a mask once, then
# process complete blocks in one bounded ASM loop.
module SIMD::X86::SSE2
  {% for op in [:negate_bits] %}
    def self.{{op.id}}(dst : Slice(Float32), src : Slice(Float32)) : Nil
      d, s = dst.to_unsafe, src.to_unsafe
      bytes = dst.size.to_i64 * 4_i64
      stop = bytes & ~15_i64
      done = 0_i64
      if stop > 0
        asm("xorq $0, $0
             pcmpeqd %xmm7, %xmm7
             {% if op == :abs_bits %}
               psrld $$1, %xmm7
             {% else %}
               pslld $$31, %xmm7
             {% end %}
             1:
             movdqu ($2,$0), %xmm0
             {% if op == :abs_bits %}
               pand %xmm7, %xmm0
             {% else %}
               pxor %xmm7, %xmm0
             {% end %}
             movdqu %xmm0, ($1,$0)
             addq $$16, $0
             cmpq $3, $0
             jb 1b"
             : "=&r"(done) : "r"(d), "r"(s), "r"(stop)
             : "xmm0", "xmm7", "cc", "memory" : "volatile")
      end
      i = (done // 4).to_i
      Scalar.{{op.id}}(dst[i, dst.size - i], src[i, src.size - i]) if i < dst.size
    end
  {% end %}

  def self.copy_sign_bits(dst : Slice(Float32), magnitude : Slice(Float32), sign_source : Slice(Float32)) : Nil
    d, m, s = dst.to_unsafe, magnitude.to_unsafe, sign_source.to_unsafe
    stop = dst.size.to_i64 * 4_i64 & ~15_i64
    done = 0_i64
    if stop > 0
      asm("xorq $0, $0
           pcmpeqd %xmm7, %xmm7
           pslld $$31, %xmm7
           1:
           movdqu ($2,$0), %xmm0
           movdqu ($3,$0), %xmm1
           pxor %xmm0, %xmm1
           pand %xmm7, %xmm1
           pxor %xmm1, %xmm0
           movdqu %xmm0, ($1,$0)
           addq $$16, $0
           cmpq $4, $0
           jb 1b"
              : "=&r"(done) : "r"(d), "r"(m), "r"(s), "r"(stop)
              : "xmm0", "xmm1", "xmm7", "cc", "memory" : "volatile")
    end
    i = (done // 4).to_i
    Scalar.copy_sign_bits(dst[i, dst.size - i], magnitude[i, magnitude.size - i], sign_source[i, sign_source.size - i]) if i < dst.size
  end
end
