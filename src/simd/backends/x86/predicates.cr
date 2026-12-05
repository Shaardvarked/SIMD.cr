module SIMD::X86::SSE2
  macro comparison(name, type, opcode, lanes, unsigned = false)
    def self.{{name.id}}(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}})) : Nil
      dest = dst.to_unsafe
      left = a.to_unsafe
      right = b.to_unsafe
      i = 0
      while i <= dst.size - {{lanes}}
        asm("movdqu ($1), %xmm0
             movdqu ($2), %xmm1
             {% if unsigned %}
               pcmpeqd %xmm2, %xmm2
               {% if lanes == 16 %}
                 psllw $$7, %xmm2
                 packsswb %xmm2, %xmm2
               {% else %}
                 pslld $$31, %xmm2
               {% end %}
               pxor %xmm2, %xmm0
               pxor %xmm2, %xmm1
             {% end %}
             {{opcode.id}} %xmm1, %xmm0
             movdqu %xmm0, ($0)"
            :: "r"(dest + i), "r"(left + i), "r"(right + i)
            : "xmm0", "xmm1", "xmm2", "memory" : "volatile")
        i += {{lanes}}
      end
      while i < dst.size
        dst[i] = a[i] {{name.stringify == "equal_mask" ? "==".id : ">".id}} b[i] ? {{type}}.new!(-1) : {{type}}.zero
        i += 1
      end
    end
  end

  comparison equal_mask, Int32, pcmpeqd, 4
  comparison equal_mask, UInt32, pcmpeqd, 4
  comparison greater_mask, Int32, pcmpgtd, 4
  comparison greater_mask, UInt32, pcmpgtd, 4, true
  comparison greater_mask, UInt8, pcmpgtb, 16, true
end

module SIMD::X86::AVX2
  macro comparison(name, type, opcode, lanes, unsigned = false)
    @[TargetFeature("+avx2")]
    def self.{{name.id}}(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}})) : Nil
      dest = dst.to_unsafe
      left = a.to_unsafe
      right = b.to_unsafe
      i = 0
      while i <= dst.size - {{lanes}}
        asm("vmovdqu ($1), %ymm0
             vmovdqu ($2), %ymm1
             {% if unsigned %}
               vpcmpeqd %ymm2, %ymm2, %ymm2
               {% if lanes == 32 %}
                 vpsllw $$7, %ymm2, %ymm2
                 vpacksswb %ymm2, %ymm2, %ymm2
               {% else %}
                 vpslld $$31, %ymm2, %ymm2
               {% end %}
               vpxor %ymm2, %ymm0, %ymm0
               vpxor %ymm2, %ymm1, %ymm1
             {% end %}
             {{opcode.id}} %ymm1, %ymm0, %ymm0
             vmovdqu %ymm0, ($0)"
            :: "r"(dest + i), "r"(left + i), "r"(right + i)
            : "ymm0", "ymm1", "ymm2", "memory" : "volatile")
        i += {{lanes}}
      end
      asm("vzeroupper" ::: "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15" : "volatile")
      while i < dst.size
        dst[i] = a[i] {{name.stringify == "equal_mask" ? "==".id : ">".id}} b[i] ? {{type}}.new!(-1) : {{type}}.zero
        i += 1
      end
    end
  end

  comparison equal_mask, Int32, vpcmpeqd, 8
  comparison equal_mask, UInt32, vpcmpeqd, 8
  comparison greater_mask, Int32, vpcmpgtd, 8
  comparison greater_mask, UInt32, vpcmpgtd, 8, true
  comparison greater_mask, UInt8, vpcmpgtb, 32, true
end

# A fused equality-and-invert path avoids a second complete buffer traversal
# for != masks. The one-ASM loop loads both sources before each destination
# store, preserving exact input/destination aliasing and logical lane order.
module SIMD::X86::AVX2
  macro fused_not_equal(type, opcode)
    @[TargetFeature("+avx2")]
    def self.not_equal_mask(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}})) : Nil
      dest, left, right = dst.to_unsafe, a.to_unsafe, b.to_unsafe
      bytes = dst.size.to_i64 * sizeof({{type}})
      stop = bytes & ~31_i64
      done = 0_i64
      if stop > 0
        asm("xorq $0, $0
             vpcmpeqd %ymm2, %ymm2, %ymm2
             1:
             vmovdqu ($2,$0), %ymm0
             {{opcode.id}} ($3,$0), %ymm0, %ymm1
             vpxor %ymm2, %ymm1, %ymm1
             vmovdqu %ymm1, ($1,$0)
             addq $$32, $0
             cmpq $4, $0
             jb 1b
             vzeroupper"
            : "=&r"(done) : "r"(dest), "r"(left), "r"(right), "r"(stop)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
      end
      while done < bytes
        i = (done // sizeof({{type}})).to_i
        dst[i] = a[i] != b[i] ? {{type}}.new!(-1) : {{type}}.zero
        done += sizeof({{type}})
      end
    end
  end

  fused_not_equal Int8, vpcmpeqb
  fused_not_equal UInt8, vpcmpeqb
  fused_not_equal Int16, vpcmpeqw
  fused_not_equal UInt16, vpcmpeqw
  fused_not_equal Int32, vpcmpeqd
  fused_not_equal UInt32, vpcmpeqd
end

# <= maps the native greater-than comparison into an all-bits-true mask
# in a single pass. Unsigned lanes use a signed-order bit flip; no AVX2
# feature beyond ordinary packed compares, XOR and packing is required.
module SIMD::X86::AVX2
  macro fused_less_equal(type, opcode, unsigned = false)
    @[TargetFeature("+avx2")]
    def self.less_equal_mask(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}})) : Nil
      dest, left, right = dst.to_unsafe, a.to_unsafe, b.to_unsafe
      bytes = dst.size.to_i64 * sizeof({{type}})
      stop = bytes & ~31_i64
      done = 0_i64
      if stop > 0
        asm("xorq $0, $0
             vpcmpeqd %ymm2, %ymm2, %ymm2
             {% if unsigned %}
               {% if type.stringify == "UInt8" %}
                 vpsllw $$7, %ymm2, %ymm3
                 vpacksswb %ymm3, %ymm3, %ymm3
               {% elsif type.stringify == "UInt16" %}
                 vpsllw $$15, %ymm2, %ymm3
               {% else %}
                 vpslld $$31, %ymm2, %ymm3
               {% end %}
             {% end %}
             1:
             vmovdqu ($2,$0), %ymm0
             vmovdqu ($3,$0), %ymm1
             {% if unsigned %}
               vpxor %ymm3, %ymm0, %ymm0
               vpxor %ymm3, %ymm1, %ymm1
             {% end %}
             {{opcode.id}} %ymm1, %ymm0, %ymm0
             vpxor %ymm2, %ymm0, %ymm0
             vmovdqu %ymm0, ($1,$0)
             addq $$32, $0
             cmpq $4, $0
             jb 1b
             vzeroupper"
            : "=&r"(done) : "r"(dest), "r"(left), "r"(right), "r"(stop)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
      end
      while done < bytes
        i = (done // sizeof({{type}})).to_i
        dst[i] = a[i] <= b[i] ? {{type}}.new!(-1) : {{type}}.zero
        done += sizeof({{type}})
      end
    end
  end

  fused_less_equal Int8, vpcmpgtb
  fused_less_equal UInt8, vpcmpgtb, true
  fused_less_equal Int16, vpcmpgtw
  fused_less_equal UInt16, vpcmpgtw, true
  fused_less_equal Int32, vpcmpgtd
  fused_less_equal UInt32, vpcmpgtd, true
end
