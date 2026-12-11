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
  # Each kernel is a slice method, inlined where it is called, around one that
  # takes the pointers and the length (`stream_loops`, avx2/numeric.cr).
  # Unsigned lanes compare in signed order once both sides are XORed with the
  # top-bit bias, built once in `%K0`.
  macro comparison(name, type, opcode, lanes, unsigned = false)
    @[AlwaysInline]
    def self.{{name.id}}(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}})) : Nil
      {{name.id}}_avx2(dst.to_unsafe, a.to_unsafe, b.to_unsafe, dst.size)
    end

    @[TargetFeature("+avx2")]
    def self.{{name.id}}_avx2(dest : Pointer({{type}}), left : Pointer({{type}}), right : Pointer({{type}}), n : Int32) : Nil
      i = 0_i64
      {% if unsigned %}
        stream_loops {{type}}, {{lanes}}, 2, "vpxor %K0, %A, %A
                                              vpxor %M, %K0, %B
                                              {{opcode.id}} %B, %A, %A",
          setup: "vpcmpeqd %K0, %K0, %K0
                  {% if lanes == 16 %}
                    vpsllw $$7, %K0, %K0
                    vpacksswb %K0, %K0, %K0
                  {% else %}
                    vpslld $$31, %K0, %K0
                  {% end %}"
      {% else %}
        stream_loops {{type}}, {{lanes}}, 2, "{{opcode.id}} %M, %A, %A"
      {% end %}
      if i < n
        rest = (n - i).to_i32
        Scalar.{{name.id}}(Slice.new(dest + i, rest), Slice.new(left + i, rest), Slice.new(right + i, rest))
      end
    end
  end

  comparison equal_mask, Int32, vpcmpeqd, 4
  comparison equal_mask, UInt32, vpcmpeqd, 4
  comparison greater_mask, Int32, vpcmpgtd, 4
  comparison greater_mask, UInt32, vpcmpgtd, 4, true
  comparison greater_mask, UInt8, vpcmpgtb, 16, true
end

# A fused equality-and-invert path avoids a second complete buffer traversal
# for != masks. Each step loads both sources before it stores, preserving
# exact input/destination aliasing and logical lane order.
module SIMD::X86::AVX2
  macro fused_not_equal(type, opcode, lanes)
    @[AlwaysInline]
    def self.not_equal_mask(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}})) : Nil
      not_equal_mask_avx2(dst.to_unsafe, a.to_unsafe, b.to_unsafe, dst.size)
    end

    # The equality mask XORed with the all-ones `%K0`.
    @[TargetFeature("+avx2")]
    def self.not_equal_mask_avx2(dest : Pointer({{type}}), left : Pointer({{type}}), right : Pointer({{type}}), n : Int32) : Nil
      i = 0_i64
      stream_loops {{type}}, {{lanes}}, 2, "{{opcode.id}} %M, %A, %A
                                            vpxor %K0, %A, %A",
        setup: "vpcmpeqd %K0, %K0, %K0"
      while i < n
        dest[i] = left[i] != right[i] ? {{type}}.new!(-1) : {{type}}.zero
        i += 1
      end
    end
  end

  fused_not_equal Int8, vpcmpeqb, 16
  fused_not_equal UInt8, vpcmpeqb, 16
  fused_not_equal Int16, vpcmpeqw, 8
  fused_not_equal UInt16, vpcmpeqw, 8
  fused_not_equal Int32, vpcmpeqd, 4
  fused_not_equal UInt32, vpcmpeqd, 4
end

# <= maps the native greater-than comparison into an all-bits-true mask
# in a single pass. Unsigned lanes use a signed-order bit flip; no AVX2
# feature beyond ordinary packed compares, XOR and packing is required.
module SIMD::X86::AVX2
  macro fused_less_equal(type, opcode, lanes, unsigned = false)
    @[AlwaysInline]
    def self.less_equal_mask(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}})) : Nil
      less_equal_mask_avx2(dst.to_unsafe, a.to_unsafe, b.to_unsafe, dst.size)
    end

    # The greater-than mask XORed with the all-ones `%K0`; unsigned lanes
    # first XOR both sides with the top-bit bias in `%K1`.
    @[TargetFeature("+avx2")]
    def self.less_equal_mask_avx2(dest : Pointer({{type}}), left : Pointer({{type}}), right : Pointer({{type}}), n : Int32) : Nil
      i = 0_i64
      {% if unsigned %}
        stream_loops {{type}}, {{lanes}}, 2, "vpxor %K1, %A, %A
                                              vpxor %M, %K1, %B
                                              {{opcode.id}} %B, %A, %A
                                              vpxor %K0, %A, %A",
          setup: "vpcmpeqd %K0, %K0, %K0
                  {% if type.stringify == "UInt8" %}
                    vpsllw $$7, %K0, %K1
                    vpacksswb %K1, %K1, %K1
                  {% elsif type.stringify == "UInt16" %}
                    vpsllw $$15, %K0, %K1
                  {% else %}
                    vpslld $$31, %K0, %K1
                  {% end %}"
      {% else %}
        stream_loops {{type}}, {{lanes}}, 2, "{{opcode.id}} %M, %A, %A
                                              vpxor %K0, %A, %A",
          setup: "vpcmpeqd %K0, %K0, %K0"
      {% end %}
      while i < n
        dest[i] = left[i] <= right[i] ? {{type}}.new!(-1) : {{type}}.zero
        i += 1
      end
    end
  end

  fused_less_equal Int8, vpcmpgtb, 16
  fused_less_equal UInt8, vpcmpgtb, 16, true
  fused_less_equal Int16, vpcmpgtw, 8
  fused_less_equal UInt16, vpcmpgtw, 8, true
  fused_less_equal Int32, vpcmpgtd, 4
  fused_less_equal UInt32, vpcmpgtd, 4, true
end
