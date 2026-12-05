# P07: SSE2/AVX2 floating-point square root and bitwise sign operations.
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
  macro float_unary(name, type, lanes, suffix, sign_shift)
    @[TargetFeature("+avx2")]
    def self.{{name.id}}(dst : Slice({{type}}), src : Slice({{type}})) : Nil
      d, s = dst.to_unsafe, src.to_unsafe
      i = 0
      while i <= dst.size - {{lanes * 2}}
        {% if name.stringify == "sqrt" %}
          asm("vmovupd ($1), %ymm0
               vsqrt{{suffix.id}} %ymm0, %ymm0
               vmovupd %ymm0, ($0)"
               :: "r"(d + i), "r"(s + i)
               : "ymm0", "memory" : "volatile")
        {% else %}
          asm("vmovdqu ($1), %ymm0
               vpcmpeqd %ymm1, %ymm1, %ymm1
               {% if name.stringify == "abs_bits" %}
                 vpsrl{{sign_shift[0].id}} $${{sign_shift[1]}}, %ymm1, %ymm1
                 vpand %ymm1, %ymm0, %ymm0
               {% else %}
                 vpsll{{sign_shift[0].id}} $${{sign_shift[2]}}, %ymm1, %ymm1
                 vpxor %ymm1, %ymm0, %ymm0
               {% end %}
               vmovdqu %ymm0, ($0)"
               :: "r"(d + i), "r"(s + i)
               : "ymm0", "ymm1", "memory" : "volatile")
        {% end %}
        i += {{lanes * 2}}
      end
      asm("vzeroupper" ::: "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15" : "volatile")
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
    float_unary negate_bits, {{type}}, {{lanes}}, {{suffix}}, {{shift}}
    float_unary sqrt, {{type}}, {{lanes}}, {{suffix}}, {{shift}}
  {% end %}

  macro float_copy_sign(type, lanes, shift_opcode, shift_count)
    @[TargetFeature("+avx2")]
    def self.copy_sign_bits(dst : Slice({{type}}), magnitude : Slice({{type}}), sign_source : Slice({{type}})) : Nil
      d, m, s = dst.to_unsafe, magnitude.to_unsafe, sign_source.to_unsafe
      i = 0
      while i <= dst.size - {{lanes * 2}}
        asm("vmovdqu ($1), %ymm0
             vmovdqu ($2), %ymm1
             vpcmpeqd %ymm2, %ymm2, %ymm2
             {{shift_opcode.id}} $${{shift_count}}, %ymm2, %ymm2
             vpxor %ymm0, %ymm1, %ymm1
             vpand %ymm2, %ymm1, %ymm1
             vpxor %ymm1, %ymm0, %ymm0
             vmovdqu %ymm0, ($0)"
             :: "r"(d + i), "r"(m + i), "r"(s + i)
             : "ymm0", "ymm1", "ymm2", "memory" : "volatile")
        i += {{lanes * 2}}
      end
      asm("vzeroupper" ::: "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15" : "volatile")
      if i < dst.size
        Scalar.copy_sign_bits(dst[i, dst.size - i], magnitude[i, dst.size - i], sign_source[i, dst.size - i])
      end
    end
  end

  float_copy_sign Float32, 4, vpslld, 31
  float_copy_sign Float64, 2, vpsllq, 63
end

# P09: Float32 SSE2 negate/copy-sign kernels initialize a mask once, then
# process complete blocks in one bounded ASM loop. AVX2 and Float64 stay
# unchanged because whole-loop experiments did not win consistently.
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
