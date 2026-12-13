# :nodoc:
module SIMD::X86
  # The bounds are valid and both transforms end with a 16-byte step.
  # Load every input before overwriting any alias.
  macro clamp_tail(type, lanes, dest, values, low, high, offset, n)
    %i = {{offset}}
    %remaining = ({{n}}.to_i64 &- %i) & {{lanes - 1}}_i64
    while %remaining > 0
      %x = SIMD::Unaligned.load({{values}} + %i, {{type}})
      %lo = SIMD::Unaligned.load({{low}} + %i, {{type}})
      %hi = SIMD::Unaligned.load({{high}} + %i, {{type}})
      %bounded = %x < %lo ? %lo : %x
      SIMD::Unaligned.store({{dest}} + %i, {{type}}, %bounded > %hi ? %hi : %bounded)
      %i &+= 1_i64
      %remaining &-= 1_i64
    end
  end

  # The scan has no half-width cleanup. Revisit the entire failing
  # vector, or check the remaining lanes after a clean prefix.
  macro clamp_rescan(type, vector_bytes, low, high, scanned, invalid, n, disagreement)
    {% t = type.stringify %}
    {% size = (t == "Int8" || t == "UInt8") ? 1 : ((t == "Int16" || t == "UInt16") ? 2 : 4) %}
    {% lanes = vector_bytes // size %}
    %i = {{scanned}}.unsafe_shr({{size == 4 ? 2 : size == 2 ? 1 : 0}})
    %remaining = {{invalid}} != 0 ? {{lanes}}_i64 : ({{n}}.to_i64 &- %i) & {{lanes - 1}}_i64
    while %remaining > 0
      %lo = SIMD::Unaligned.load({{low}} + %i, {{type}})
      %hi = SIMD::Unaligned.load({{high}} + %i, {{type}})
      return %i.to_i32! if %lo > %hi
      %i &+= 1_i64
      %remaining &-= 1_i64
    end
    raise {{disagreement}} if {{invalid}} != 0
  end
end

# Process complete clamp buffers inside one ASM loop. This eliminates
# per-register Crystal loop and ASM constraints overhead while preserving
# full-vector unaligned accesses, exact input aliasing, and scalar tails.
module SIMD::X86::SSE2
  {% for entry in [{UInt8, 16, "ub"}, {Int16, 8, "sw"}] %}
    {% type = entry[0] %}
    {% suffix = entry[2] %}
    def self.clamp(dst : Slice({{type}}), values : Slice({{type}}), low : Slice({{type}}), high : Slice({{type}})) : Nil
      d, v, l, h = dst.to_unsafe, values.to_unsafe, low.to_unsafe, high.to_unsafe
      stop = (dst.size.to_i64 &* sizeof({{type}})) & -16_i64
      done = 0_i64
      if stop > 0
        asm("xorq $0, $0
             1:
             movdqu ($2,$0), %xmm0
             movdqu ($3,$0), %xmm1
             movdqu ($4,$0), %xmm2
             pmax{{suffix.id}} %xmm1, %xmm0
             pmin{{suffix.id}} %xmm2, %xmm0
             movdqu %xmm0, ($1,$0)
             addq $$16, $0
             cmpq $5, $0
             jb 1b"
             : "=&r"(done) : "r"(d), "r"(v), "r"(l), "r"(h), "r"(stop)
             : "xmm0", "xmm1", "xmm2", "cc", "memory" : "volatile")
      end
      i = done.unsafe_shr({{type == Int16 ? 1 : 0}})
      SIMD::X86.clamp_tail({{type}}, {{entry[1]}}, d, v, l, h, i, dst.size)
    end
  {% end %}
end

module SIMD::X86::AVX2
  # Each kernel is a slice method, inlined where it is called, around one that
  # takes the pointers and the length (`stream_loops`, avx2/numeric.cr):
  # `max(values, low)`, then its `min` with `high`.
  {% for entry in [{Int8, 16, "sb"}, {UInt8, 16, "ub"}, {Int16, 8, "sw"}, {UInt16, 8, "uw"}, {Int32, 4, "sd"}, {UInt32, 4, "ud"}] %}
    {% type = entry[0] %}
    {% lanes = entry[1] %}
    {% suffix = entry[2] %}
    @[AlwaysInline]
    def self.clamp(dst : Slice({{type}}), values : Slice({{type}}), low : Slice({{type}}), high : Slice({{type}})) : Nil
      clamp_avx2(dst.to_unsafe, values.to_unsafe, low.to_unsafe, high.to_unsafe, dst.size)
    end

    @[TargetFeature("+avx2", cpu: "x86-64")]
    def self.clamp_avx2(dest : Pointer({{type}}), left : Pointer({{type}}), right : Pointer({{type}}), third : Pointer({{type}}), n : Int32) : Nil
      i = 0_i64
      stream_loops {{type}}, {{lanes}}, 3, "vpmax{{suffix.id}} %M, %A, %A
                                             vpmin{{suffix.id}} %N, %A, %A",
        third: third
      SIMD::X86.clamp_tail({{type}}, {{lanes}}, dest, left, right, third, i, n)
    end
  {% end %}
end

# Bounds validity must be established for the entire input before any
# destination writes. Compare low/high in AVX2 registers and return the first
# invalid element index. A failing vector is scanned scalarly to preserve the
# precise existing ArgumentError index; valid vectors never enter that path.
module SIMD::X86::AVX2
  {% for entry in [{Int8, "sb"}, {UInt8, "ub"}, {Int16, "sw"}, {UInt16, "uw"}, {Int32, "sd"}, {UInt32, "ud"}] %}
    {% type = entry[0] %}
    {% suffix = entry[1] %}
    @[TargetFeature("+avx2", cpu: "x86-64")]
    def self.first_invalid_clamp_bound(low : Slice({{type}}), high : Slice({{type}})) : Int32?
      lp, hp = low.to_unsafe, high.to_unsafe
      stop = (low.size.to_i64 &* sizeof({{type}})) & -32_i64
      scanned = 0_i64
      invalid = 0_i64
      if stop > 0
        asm("xorq $0, $0
             xorq $1, $1
             1:
             vmovdqu ($2,$0), %ymm0
             vmovdqu ($3,$0), %ymm1
             vpmax{{suffix.id}} %ymm1, %ymm0, %ymm2
             vpxor %ymm1, %ymm2, %ymm2
             vptest %ymm2, %ymm2
             jnz 2f
             addq $$32, $0
             cmpq $4, $0
             jb 1b
             jmp 3f
             2:
             movq $$1, $1
             3:
             vzeroupper"
             : "=&r"(scanned), "=&r"(invalid)
             : "r"(lp), "r"(hp), "r"(stop)
             : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
        SIMD::X86.finish_win64_avx
      end
      SIMD::X86.clamp_rescan({{type}}, 32, lp, hp, scanned, invalid, low.size, "range bounds validation vector/scalar disagreement")
      nil
    end
  {% end %}
end

# AVX2 saturating 32-bit arithmetic. Signed overflow is detected via
# sign changes in (a ^ result) & (+/-)(a ^ b); unsigned carry/borrow uses
# sign-biased comparisons. No widened temporary buffers or runtime C.
#
# Each kernel is a slice method, inlined where it is called, around one that
# takes the pointers and the length (`stream_loops`, avx2/numeric.cr). `%K0`
# holds `Int32::MAX` (Int32) or the sign bit, the compare's bias (UInt32). An
# Int32 vector needs six registers, so a step runs two; a UInt32 vector
# reuses its input registers once read, needs three, and a step runs four.
module SIMD::X86::AVX2
  {% for type in [Int32, UInt32] %}
    {% for op in [:add_saturating, :sub_saturating] %}
      {% wrap = op == :add_saturating ? "vpaddd" : "vpsubd" %}
      @[AlwaysInline]
      def self.{{op.id}}(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}})) : Nil
        {{op.id}}_avx2(dst.to_unsafe, a.to_unsafe, b.to_unsafe, dst.size)
      end

      @[TargetFeature("+avx2", cpu: "x86-64")]
      def self.{{op.id}}_avx2(dest : Pointer({{type}}), left : Pointer({{type}}), right : Pointer({{type}}), n : Int32) : Nil
        i = 0_i64
        {% if type == Int32 %}
          # Where `(a ^ r) & ~(a ^ b)` (add; `& (a ^ b)` for sub) is
          # negative, `r` becomes `(a >> 31) ^ Int32::MAX`.
          stream_loops {{type}}, 4, 2, "{{wrap.id}} %B, %A, %T0
                                        vpxor %B, %A, %T1
                                        vpxor %T0, %A, %T2
                                        {% if op == :add_saturating %}vpandn %T2, %T1, %T2{% else %}vpand %T1, %T2, %T2{% end %}
                                        vpsrad $$31, %T2, %T2
                                        vpsrad $$31, %A, %T3
                                        vpxor %K0, %T3, %T3
                                        vpxor %T0, %T3, %T3
                                        vpand %T2, %T3, %T3
                                        vpxor %T3, %T0, %A",
            setup: "vpcmpeqd %K0, %K0, %K0
                    vpsrld $$1, %K0, %K0",
            unroll: 2, temps: 4
        {% elsif op == :add_saturating %}
          # A carry (`a > r`, unsigned) sets every bit of `r`.
          stream_loops {{type}}, 4, 2, "vpaddd %M, %A, %T0
                                        vpxor %K0, %A, %A
                                        vpxor %K0, %T0, %B
                                        vpcmpgtd %B, %A, %A
                                        vpor %A, %T0, %A",
            setup: "vpcmpeqd %K0, %K0, %K0
                    vpslld $$31, %K0, %K0",
            temps: 1
        {% else %}
          # A borrow (`b > a`, unsigned) clears every bit of `r`.
          stream_loops {{type}}, 4, 2, "vpsubd %B, %A, %T0
                                        vpxor %K0, %A, %A
                                        vpxor %K0, %B, %B
                                        vpcmpgtd %A, %B, %B
                                        vpandn %T0, %B, %A",
            setup: "vpcmpeqd %K0, %K0, %K0
                    vpslld $$31, %K0, %K0",
            temps: 1
        {% end %}
        SIMD::Loops.numeric_tail({{op.id}}, {{type}}, 4, dest, left, right, i, n)
      end
    {% end %}
  {% end %}
end

# SSE2-only 32-bit saturation, preserving the same scalar contract and allowing
# truly SSE2-only hardware to avoid per-element widened Int64 intermediates.
module SIMD::X86::SSE2
  {% for type in [Int32, UInt32] %}
    {% for op in [:add_saturating, :sub_saturating] %}
      def self.{{op.id}}(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}})) : Nil
        d, l, r = dst.to_unsafe, a.to_unsafe, b.to_unsafe
        stop = dst.size.to_i64 & -4_i64
        done = 0_i64
        if stop > 0
          asm("xorq $0, $0
               pcmpeqd %xmm7, %xmm7
               {% if type == Int32 %}
                 psrld $$1, %xmm7
               {% else %}
                 pslld $$31, %xmm7
               {% end %}
               1:
               movdqu ($2,$0,4), %xmm0
               movdqu ($3,$0,4), %xmm1
               movdqa %xmm0, %xmm2
               {% if op == :add_saturating %}
                 paddd %xmm1, %xmm2
               {% else %}
                 psubd %xmm1, %xmm2
               {% end %}
               {% if type == Int32 %}
                 movdqa %xmm0, %xmm3
                 pxor %xmm1, %xmm3
                 movdqa %xmm0, %xmm4
                 pxor %xmm2, %xmm4
                 {% if op == :add_saturating %}
                   pandn %xmm4, %xmm3
                 {% else %}
                   pand %xmm4, %xmm3
                 {% end %}
                 psrad $$31, %xmm3
                 movdqa %xmm0, %xmm5
                 psrad $$31, %xmm5
                 pxor %xmm7, %xmm5
                 pxor %xmm2, %xmm5
                 pand %xmm3, %xmm5
                 pxor %xmm5, %xmm2
               {% else %}
                 movdqa %xmm0, %xmm3
                 pxor %xmm7, %xmm3
                 {% if op == :add_saturating %}
                   movdqa %xmm2, %xmm4
                   pxor %xmm7, %xmm4
                   movdqa %xmm3, %xmm5
                   pcmpgtd %xmm4, %xmm5
                   por %xmm5, %xmm2
                 {% else %}
                   movdqa %xmm1, %xmm4
                   pxor %xmm7, %xmm4
                   pcmpgtd %xmm3, %xmm4
                   pandn %xmm2, %xmm4
                   movdqa %xmm4, %xmm2
                 {% end %}
               {% end %}
               movdqu %xmm2, ($1,$0,4)
               addq $$4, $0
               cmpq $4, $0
               jb 1b"
               : "=&r"(done) : "r"(d), "r"(l), "r"(r), "r"(stop)
               : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm7", "cc", "memory" : "volatile")
        end
        SIMD::Loops.numeric_tail({{op.id}}, {{type}}, 4, d, l, r, done, dst.size)
      end
    {% end %}
  {% end %}
end

# SSE2 first-invalid-bound pass for the two clamp element types accelerated
# on baseline x86. Reuses packed max then checks whether any byte changed.
module SIMD::X86::SSE2
  {% for entry in [{UInt8, "ub"}, {Int16, "sw"}] %}
    {% type = entry[0] %}
    {% suffix = entry[1] %}
    def self.first_invalid_clamp_bound(low : Slice({{type}}), high : Slice({{type}})) : Int32?
      lp, hp = low.to_unsafe, high.to_unsafe
      stop = (low.size.to_i64 &* sizeof({{type}})) & -16_i64
      scanned = 0_i64
      invalid = 0_i64
      if stop > 0
        asm("xorq $0, $0
             xorq $1, $1
             1:
             movdqu ($2,$0), %xmm0
             movdqu ($3,$0), %xmm1
             movdqa %xmm0, %xmm2
             pmax{{suffix.id}} %xmm1, %xmm2
             pxor %xmm1, %xmm2
             pxor %xmm3, %xmm3
             pcmpeqb %xmm3, %xmm2
             pmovmskb %xmm2, %eax
             cmpl $$65535, %eax
             jne 2f
             addq $$16, $0
             cmpq $4, $0
             jb 1b
             jmp 3f
             2:
             movq $$1, $1
             3:"
             : "=&r"(scanned), "=&r"(invalid)
             : "r"(lp), "r"(hp), "r"(stop)
             : "eax", "xmm0", "xmm1", "xmm2", "xmm3", "cc", "memory" : "volatile")
      end
      SIMD::X86.clamp_rescan({{type}}, 16, lp, hp, scanned, invalid, low.size, "range SSE2 bounds validation vector/scalar disagreement")
      nil
    end
  {% end %}
end
