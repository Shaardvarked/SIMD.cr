# SSE2/AVX2 operations. Each full block is an unaligned-safe bounded
# load/store. Primitive tails handle fewer than 16 remaining bytes.
module SIMD::X86::SSE2
  {% for type, lanes in {UInt8 => 16, UInt16 => 8} %}
    {% for name in [:average_ceil, :average_floor, :abs_diff] %}
      def self.{{name.id}}(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}})) : Nil
        d, l, r = dst.to_unsafe, a.to_unsafe, b.to_unsafe
        i = 0_i64
        stop = dst.size.to_i64 & -{{lanes}}_i64
        while i < stop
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
          i &+= {{lanes}}_i64
        end
        SIMD::Loops.numeric_tail({{name.id}}, {{type}}, {{lanes}}, d, l, r, i, dst.size)
      end
    {% end %}
  {% end %}

  {% for type, suffix in {Int8 => "b", Int16 => "w", Int32 => "d", Int64 => "q"} %}
    {% lanes = type == Int8 ? 16 : type == Int16 ? 8 : type == Int32 ? 4 : 2 %}
    def self.negate_wrapping(dst : Slice({{type}}), src : Slice({{type}})) : Nil
      d, s = dst.to_unsafe, src.to_unsafe
      i = 0_i64
      stop = dst.size.to_i64 & -{{lanes}}_i64
      while i < stop
        asm("movdqu ($1), %xmm0
             pxor %xmm1, %xmm1
             psub{{suffix.id}} %xmm0, %xmm1
             movdqu %xmm1, ($0)"
          :: "r"(d + i), "r"(s + i)
          : "xmm0", "xmm1", "memory" : "volatile")
        i &+= {{lanes}}_i64
      end
      SIMD::Loops.unary_tail(negate_wrapping, {{type}}, {{lanes}}, d, s, i, dst.size)
    end
  {% end %}

  def self.select_bits_bytes(dst : Pointer(UInt8), mask : Pointer(UInt8), a : Pointer(UInt8), b : Pointer(UInt8), bytes : Int64) : Nil
    i = 0_i64
    stop = bytes & -16_i64
    while i < stop
      asm("movdqu ($1), %xmm0
           movdqu ($2), %xmm1
           movdqu ($3), %xmm2
           pxor %xmm1, %xmm0
           pand %xmm2, %xmm0
           pxor %xmm1, %xmm0
           movdqu %xmm0, ($0)"
              :: "r"(dst + i), "r"(a + i), "r"(b + i), "r"(mask + i)
              : "xmm0", "xmm1", "xmm2", "memory" : "volatile")
      i &+= 16_i64
    end
    remaining = (bytes &- i) & 15_i64
    while remaining > 0
      m, x, y = mask[i], a[i], b[i]
      dst[i] = (m & x) | ((m ^ 0xff_u8) & y)
      i &+= 1_i64
      remaining &-= 1_i64
    end
  end
end

module SIMD::X86::AVX2
  # Each kernel is a slice method, inlined where it is called, around one that
  # takes the pointers and the length (`stream_loops`, avx2/numeric.cr).
  # average_floor is the rounded-up average less `(a ^ b) & 1`, with the ones
  # in `%K0`; abs_diff is `(a - b) | (b - a)`, both saturating at zero.
  {% for type, lanes in {UInt8 => 16, UInt16 => 8} %}
    {% s = type.stringify == "UInt8" ? "b" : "w" %}
    {% for name in [:average_ceil, :average_floor, :abs_diff] %}
      @[AlwaysInline]
      def self.{{name.id}}(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}})) : Nil
        {{name.id}}_avx2(dst.to_unsafe, a.to_unsafe, b.to_unsafe, dst.size)
      end

      @[TargetFeature("+avx2", cpu: "x86-64")]
      def self.{{name.id}}_avx2(dest : Pointer({{type}}), left : Pointer({{type}}), right : Pointer({{type}}), n : Int32) : Nil
        i = 0_i64
        {% if name == :average_ceil %}
          stream_loops {{type}}, {{lanes}}, 2, "vpavg{{s.id}} %M, %A, %A"
        {% elsif name == :average_floor %}
          stream_loops {{type}}, {{lanes}}, 2, "vpxor %B, %A, %T0
                                                vpand %K0, %T0, %T0
                                                vpavg{{s.id}} %B, %A, %A
                                                vpsub{{s.id}} %T0, %A, %A",
            temps: 1,
            setup: "vpcmpeqd %K0, %K0, %K0
                    vpabs{{s.id}} %K0, %K0"
        {% else %}
          stream_loops {{type}}, {{lanes}}, 2, "vpsubus{{s.id}} %B, %A, %T0
                                                vpsubus{{s.id}} %A, %B, %B
                                                vpor %B, %T0, %A",
            temps: 1
        {% end %}
        SIMD::Loops.numeric_tail({{name.id}}, {{type}}, {{lanes}}, dest, left, right, i, n)
      end
    {% end %}
  {% end %}

  {% for type, entry in {Int8 => {16, "b"}, Int16 => {8, "w"}, Int32 => {4, "d"}, Int64 => {2, "q"}} %}
    @[AlwaysInline]
    def self.negate_wrapping(dst : Slice({{type}}), src : Slice({{type}})) : Nil
      negate_wrapping_avx2(dst.to_unsafe, src.to_unsafe, dst.size)
    end

    # `0 - x`, with the zero in `%K0`.
    @[TargetFeature("+avx2", cpu: "x86-64")]
    def self.negate_wrapping_avx2(dest : Pointer({{type}}), left : Pointer({{type}}), n : Int32) : Nil
      i = 0_i64
      right = left
      stream_loops {{type}}, {{entry[0]}}, 1, "vpsub{{entry[1].id}} %A, %K0, %A",
        setup: "vpxor %K0, %K0, %K0"
      SIMD::Loops.unary_tail(negate_wrapping, {{type}}, {{entry[0]}}, dest, left, i, n)
    end
  {% end %}

  # Same arguments as SSE2's, for any element type: `dst`, `mask`, `a` and `b`
  # as bytes.
  @[AlwaysInline]
  def self.select_bits_bytes(dst : Pointer(UInt8), mask : Pointer(UInt8), a : Pointer(UInt8), b : Pointer(UInt8), bytes : Int64) : Nil
    select_bits_bytes_avx2(dst, a, b, mask, bytes)
  end

  # `b ^ ((a ^ b) & mask)`, with `a` in `left`, `b` in `right` and the mask
  # in `third`.
  @[TargetFeature("+avx2", cpu: "x86-64")]
  def self.select_bits_bytes_avx2(dest : Pointer(UInt8), left : Pointer(UInt8), right : Pointer(UInt8), third : Pointer(UInt8), n : Int64) : Nil
    i = 0_i64
    stream_loops UInt8, 16, 3, "vpxor %B, %A, %A
                                vpand %N, %A, %A
                                vpxor %B, %A, %A",
      third: third
    remaining = (n &- i) & 15_i64
    while remaining > 0
      mask, a, b = (third + i).value, (left + i).value, (right + i).value
      (dest + i).value = (mask & a) | ((mask ^ 0xff_u8) & b)
      i &+= 1_i64
      remaining &-= 1_i64
    end
  end
end
