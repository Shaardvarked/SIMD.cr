# Manually audited SSE2/AVX2 operations. Each full block is an unaligned-safe
# bounded load/store; 0..WIDTH-1 remaining elements use scalar reference code.
module SIMD::X86::SSE2
  {% for type in [UInt8, UInt16] %}
    {% for name in [:average_ceil, :average_floor, :abs_diff] %}
      def self.{{name.id}}(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}})) : Nil
        d, l, r = dst.to_unsafe, a.to_unsafe, b.to_unsafe
        i = 0
        while i <= dst.size - {{type == UInt8 ? 16 : type == UInt16 ? 8 : type == Int8 ? 16 : type == Int16 ? 8 : type == Int32 ? 4 : 2}}
          {% if name == :average_floor %}
            pattern = {% if type == UInt8 %}0x0101010101010101_u64{% else %}0x0001000100010001_u64{% end %}
            asm("movdqu ($1), %xmm0
                 movdqu ($2), %xmm1
                 movdqa %xmm0, %xmm2
                 pxor %xmm1, %xmm2
                 movq $3, %xmm3
                 pshufd $$0, %xmm3, %xmm3
                 pand %xmm3, %xmm2
                 {% if type == UInt8 %}pavgb{% else %}pavgw{% end %} %xmm1, %xmm0
                 {% if type == UInt8 %}psubb{% else %}psubw{% end %} %xmm2, %xmm0
                 movdqu %xmm0, ($0)"
              :: "r"(d + i), "r"(l + i), "r"(r + i), "r"(pattern)
              : "xmm0", "xmm1", "xmm2", "xmm3", "memory" : "volatile")
          {% elsif name == :average_ceil %}
            asm("movdqu ($1), %xmm0
                 movdqu ($2), %xmm1
                 {% if type == UInt8 %}pavgb{% else %}pavgw{% end %} %xmm1, %xmm0
                 movdqu %xmm0, ($0)"
              :: "r"(d + i), "r"(l + i), "r"(r + i)
              : "xmm0", "xmm1", "memory" : "volatile")
          {% else %}
            asm("movdqu ($1), %xmm0
                 movdqu ($2), %xmm1
                 movdqa %xmm0, %xmm2
                 movdqa %xmm1, %xmm3
                 {% if type == UInt8 %}psubusb{% else %}psubusw{% end %} %xmm1, %xmm2
                 {% if type == UInt8 %}psubusb{% else %}psubusw{% end %} %xmm0, %xmm3
                 por %xmm3, %xmm2
                 movdqu %xmm2, ($0)"
              :: "r"(d + i), "r"(l + i), "r"(r + i)
              : "xmm0", "xmm1", "xmm2", "xmm3", "memory" : "volatile")
          {% end %}
          i += {{type == UInt8 ? 16 : type == UInt16 ? 8 : type == Int8 ? 16 : type == Int16 ? 8 : type == Int32 ? 4 : 2}}
        end
        while i < dst.size
          x, y = l[i], r[i]
          {% if name == :average_ceil %}
            d[i] = {{type}}.new((x.to_u32 + y.to_u32 + 1_u32) // 2_u32)
          {% elsif name == :average_floor %}
            d[i] = {{type}}.new((x.to_u32 + y.to_u32) // 2_u32)
          {% else %}
            d[i] = x >= y ? x - y : y - x
          {% end %}
          i += 1
        end
      end
    {% end %}
  {% end %}

  {% for type, suffix in {Int8 => "b", Int16 => "w", Int32 => "d", Int64 => "q"} %}
    def self.negate_wrapping(dst : Slice({{type}}), src : Slice({{type}})) : Nil
      d, s = dst.to_unsafe, src.to_unsafe
      i = 0
      while i <= dst.size - {{type == UInt8 ? 16 : type == UInt16 ? 8 : type == Int8 ? 16 : type == Int16 ? 8 : type == Int32 ? 4 : 2}}
        asm("movdqu ($1), %xmm0
             pxor %xmm1, %xmm1
             psub{{suffix.id}} %xmm0, %xmm1
             movdqu %xmm1, ($0)"
          :: "r"(d + i), "r"(s + i)
          : "xmm0", "xmm1", "memory" : "volatile")
        i += {{type == UInt8 ? 16 : type == UInt16 ? 8 : type == Int8 ? 16 : type == Int16 ? 8 : type == Int32 ? 4 : 2}}
      end
      while i < dst.size
        d[i] = {{type}}.zero &- s[i]
        i += 1
      end
    end
  {% end %}

  def self.select_bits_bytes(dst : Pointer(UInt8), mask : Pointer(UInt8), a : Pointer(UInt8), b : Pointer(UInt8), bytes : Int64) : Nil
    i = 0_i64
    while i <= bytes - 16
      asm("movdqu ($1), %xmm0
           movdqu ($2), %xmm1
           movdqu ($3), %xmm2
           pxor %xmm1, %xmm0
           pand %xmm2, %xmm0
           pxor %xmm1, %xmm0
           movdqu %xmm0, ($0)"
              :: "r"(dst + i), "r"(a + i), "r"(b + i), "r"(mask + i)
              : "xmm0", "xmm1", "xmm2", "memory" : "volatile")
      i += 16
    end
    while i < bytes
      dst[i] = (mask[i] & a[i]) | (~mask[i] & b[i])
      i += 1
    end
  end
end

module SIMD::X86::AVX2
  {% for type in [UInt8, UInt16] %}
    {% for name in [:average_ceil, :average_floor, :abs_diff] %}
      @[TargetFeature("+avx2")]
      def self.{{name.id}}(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}})) : Nil
        d, l, r = dst.to_unsafe, a.to_unsafe, b.to_unsafe
        i = 0
        while i <= dst.size - {{type == UInt8 ? 32 : type == UInt16 ? 16 : type == Int8 ? 32 : type == Int16 ? 16 : type == Int32 ? 8 : 4}}
          {% if name == :average_floor %}
            pattern = {% if type == UInt8 %}0x0101010101010101_u64{% else %}0x0001000100010001_u64{% end %}
            asm("vmovdqu ($1), %ymm0
                 vmovdqu ($2), %ymm1
                 vpxor %ymm1, %ymm0, %ymm2
                 vmovq $3, %xmm3
                 vpbroadcastq %xmm3, %ymm3
                 vpand %ymm3, %ymm2, %ymm2
                 {% if type == UInt8 %}vpavgb{% else %}vpavgw{% end %} %ymm1, %ymm0, %ymm0
                 {% if type == UInt8 %}vpsubb{% else %}vpsubw{% end %} %ymm2, %ymm0, %ymm0
                 vmovdqu %ymm0, ($0)"
              :: "r"(d + i), "r"(l + i), "r"(r + i), "r"(pattern)
              : "ymm0", "ymm1", "ymm2", "ymm3", "memory" : "volatile")
          {% elsif name == :average_ceil %}
            asm("vmovdqu ($1), %ymm0
                 vmovdqu ($2), %ymm1
                 {% if type == UInt8 %}vpavgb{% else %}vpavgw{% end %} %ymm1, %ymm0, %ymm0
                 vmovdqu %ymm0, ($0)"
              :: "r"(d + i), "r"(l + i), "r"(r + i)
              : "ymm0", "ymm1", "memory" : "volatile")
          {% else %}
            asm("vmovdqu ($1), %ymm0
                 vmovdqu ($2), %ymm1
                 {% if type == UInt8 %}vpsubusb{% else %}vpsubusw{% end %} %ymm1, %ymm0, %ymm2
                 {% if type == UInt8 %}vpsubusb{% else %}vpsubusw{% end %} %ymm0, %ymm1, %ymm3
                 vpor %ymm3, %ymm2, %ymm2
                 vmovdqu %ymm2, ($0)"
              :: "r"(d + i), "r"(l + i), "r"(r + i)
              : "ymm0", "ymm1", "ymm2", "ymm3", "memory" : "volatile")
          {% end %}
          i += {{type == UInt8 ? 32 : type == UInt16 ? 16 : type == Int8 ? 32 : type == Int16 ? 16 : type == Int32 ? 8 : 4}}
        end
        asm("vzeroupper" ::: "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15" : "volatile")
        while i < dst.size
          x, y = l[i], r[i]
          {% if name == :average_ceil %}
            d[i] = {{type}}.new((x.to_u32 + y.to_u32 + 1_u32) // 2_u32)
          {% elsif name == :average_floor %}
            d[i] = {{type}}.new((x.to_u32 + y.to_u32) // 2_u32)
          {% else %}
            d[i] = x >= y ? x - y : y - x
          {% end %}
          i += 1
        end
      end
    {% end %}
  {% end %}

  {% for type, suffix in {Int8 => "b", Int16 => "w", Int32 => "d", Int64 => "q"} %}
    @[TargetFeature("+avx2")]
    def self.negate_wrapping(dst : Slice({{type}}), src : Slice({{type}})) : Nil
      d, s = dst.to_unsafe, src.to_unsafe
      i = 0
      while i <= dst.size - {{type == UInt8 ? 32 : type == UInt16 ? 16 : type == Int8 ? 32 : type == Int16 ? 16 : type == Int32 ? 8 : 4}}
        asm("vmovdqu ($1), %ymm0
             vpxor %ymm1, %ymm1, %ymm1
             vpsub{{suffix.id}} %ymm0, %ymm1, %ymm1
             vmovdqu %ymm1, ($0)"
          :: "r"(d + i), "r"(s + i)
          : "ymm0", "ymm1", "memory" : "volatile")
        i += {{type == UInt8 ? 32 : type == UInt16 ? 16 : type == Int8 ? 32 : type == Int16 ? 16 : type == Int32 ? 8 : 4}}
      end
      asm("vzeroupper" ::: "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15" : "volatile")
      while i < dst.size
        d[i] = {{type}}.zero &- s[i]
        i += 1
      end
    end
  {% end %}

  @[TargetFeature("+avx2")]
  def self.select_bits_bytes(dst : Pointer(UInt8), mask : Pointer(UInt8), a : Pointer(UInt8), b : Pointer(UInt8), bytes : Int64) : Nil
    i = 0_i64
    while i <= bytes - 32
      asm("vmovdqu ($1), %ymm0
           vmovdqu ($2), %ymm1
           vmovdqu ($3), %ymm2
           vpxor %ymm1, %ymm0, %ymm0
           vpand %ymm2, %ymm0, %ymm0
           vpxor %ymm1, %ymm0, %ymm0
           vmovdqu %ymm0, ($0)"
              :: "r"(dst + i), "r"(a + i), "r"(b + i), "r"(mask + i)
              : "ymm0", "ymm1", "ymm2", "memory" : "volatile")
      i += 32
    end
    asm("vzeroupper" ::: "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15" : "volatile")
    while i < bytes
      dst[i] = (mask[i] & a[i]) | (~mask[i] & b[i])
      i += 1
    end
  end
end
