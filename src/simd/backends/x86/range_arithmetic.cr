# P09: process complete clamp buffers inside one ASM loop. This eliminates
# per-register Crystal loop and ASM constraints overhead while preserving
# full-vector unaligned accesses, exact input aliasing, and scalar tails.
module SIMD::X86::SSE2
  {% for entry in [{UInt8, 16, "ub"}, {Int16, 8, "sw"}] %}
    {% type = entry[0] %}
    {% suffix = entry[2] %}
    def self.clamp(dst : Slice({{type}}), values : Slice({{type}}), low : Slice({{type}}), high : Slice({{type}})) : Nil
      d, v, l, h = dst.to_unsafe, values.to_unsafe, low.to_unsafe, high.to_unsafe
      bytes = dst.size.to_i64 * sizeof({{type}})
      stop = bytes & ~15_i64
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
      i = (done // sizeof({{type}})).to_i
      Scalar.clamp(dst[i, dst.size - i], values[i, values.size - i], low[i, low.size - i], high[i, high.size - i]) if i < dst.size
    end
  {% end %}
end

module SIMD::X86::AVX2
  {% for entry in [{Int8, 32, "sb"}, {UInt8, 32, "ub"}, {Int16, 16, "sw"}, {UInt16, 16, "uw"}, {Int32, 8, "sd"}, {UInt32, 8, "ud"}] %}
    {% type = entry[0] %}
    {% suffix = entry[2] %}
    @[TargetFeature("+avx2")]
    def self.clamp(dst : Slice({{type}}), values : Slice({{type}}), low : Slice({{type}}), high : Slice({{type}})) : Nil
      d, v, l, h = dst.to_unsafe, values.to_unsafe, low.to_unsafe, high.to_unsafe
      bytes = dst.size.to_i64 * sizeof({{type}})
      stop = bytes & ~31_i64
      done = 0_i64
      if stop > 0
        asm("xorq $0, $0
             1:
             vmovdqu ($2,$0), %ymm0
             vmovdqu ($3,$0), %ymm1
             vmovdqu ($4,$0), %ymm2
             vpmax{{suffix.id}} %ymm1, %ymm0, %ymm0
             vpmin{{suffix.id}} %ymm2, %ymm0, %ymm0
             vmovdqu %ymm0, ($1,$0)
             addq $$32, $0
             cmpq $5, $0
             jb 1b
             vzeroupper"
             : "=&r"(done) : "r"(d), "r"(v), "r"(l), "r"(h), "r"(stop)
             : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
      end
      i = (done // sizeof({{type}})).to_i
      Scalar.clamp(dst[i, dst.size - i], values[i, values.size - i], low[i, low.size - i], high[i, high.size - i]) if i < dst.size
    end
  {% end %}
end

# P09: bounds validity must be established for the entire input before any
# destination writes. Compare low/high in AVX2 registers and return the first
# invalid element index. A failing vector is scanned scalarly to preserve the
# precise existing ArgumentError index; valid vectors never enter that path.
module SIMD::X86::AVX2
  {% for entry in [{Int8, "sb"}, {UInt8, "ub"}, {Int16, "sw"}, {UInt16, "uw"}, {Int32, "sd"}, {UInt32, "ud"}] %}
    {% type = entry[0] %}
    {% suffix = entry[1] %}
    @[TargetFeature("+avx2")]
    def self.first_invalid_clamp_bound(low : Slice({{type}}), high : Slice({{type}})) : Int32?
      lp, hp = low.to_unsafe, high.to_unsafe
      bytes = low.size.to_i64 * sizeof({{type}})
      stop = bytes & ~31_i64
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
      end
      i = (scanned // sizeof({{type}})).to_i
      if invalid != 0
        end_index = i + (32 // sizeof({{type}}))
        while i < end_index
          return i if lp[i] > hp[i]
          i += 1
        end
        raise "P09 bounds validation vector/scalar disagreement"
      end
      while i < low.size
        return i if lp[i] > hp[i]
        i += 1
      end
      nil
    end
  {% end %}
end

# P09 AVX2 saturating 32-bit arithmetic. Signed overflow is detected via
# sign changes in (a ^ result) & (+/-)(a ^ b); unsigned carry/borrow uses
# sign-biased comparisons. No widened temporary buffers or runtime C.
module SIMD::X86::AVX2
  {% for type in [Int32, UInt32] %}
    {% for op in [:add_saturating, :sub_saturating] %}
      @[TargetFeature("+avx2")]
      def self.{{op.id}}(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}})) : Nil
        d, l, r = dst.to_unsafe, a.to_unsafe, b.to_unsafe
        stop = dst.size.to_i64 & ~7_i64
        done = 0_i64
        if stop > 0
          asm("xorq $0, $0
               vpcmpeqd %ymm7, %ymm7, %ymm7
               {% if type == Int32 %}
                 vpsrld $$1, %ymm7, %ymm7
               {% else %}
                 vpslld $$31, %ymm7, %ymm7
               {% end %}
               1:
               vmovdqu ($2,$0,4), %ymm0
               vmovdqu ($3,$0,4), %ymm1
               {% if op == :add_saturating %}
                 vpaddd %ymm1, %ymm0, %ymm2
               {% else %}
                 vpsubd %ymm1, %ymm0, %ymm2
               {% end %}
               {% if type == Int32 %}
                 vpxor %ymm1, %ymm0, %ymm3
                 vpxor %ymm2, %ymm0, %ymm4
                 {% if op == :add_saturating %}
                   vpandn %ymm4, %ymm3, %ymm4
                 {% else %}
                   vpand %ymm3, %ymm4, %ymm4
                 {% end %}
                 vpsrad $$31, %ymm4, %ymm4
                 vpsrad $$31, %ymm0, %ymm5
                 vpxor %ymm7, %ymm5, %ymm5
                 vpxor %ymm2, %ymm5, %ymm5
                 vpand %ymm4, %ymm5, %ymm5
                 vpxor %ymm5, %ymm2, %ymm2
               {% else %}
                 vpxor %ymm7, %ymm0, %ymm3
                 {% if op == :add_saturating %}
                   vpxor %ymm7, %ymm2, %ymm4
                   vpcmpgtd %ymm4, %ymm3, %ymm5
                   vpor %ymm5, %ymm2, %ymm2
                 {% else %}
                   vpxor %ymm7, %ymm1, %ymm4
                   vpcmpgtd %ymm3, %ymm4, %ymm5
                   vpandn %ymm2, %ymm5, %ymm2
                 {% end %}
               {% end %}
               vmovdqu %ymm2, ($1,$0,4)
               addq $$8, $0
               cmpq $4, $0
               jb 1b
               vzeroupper"
               : "=&r"(done) : "r"(d), "r"(l), "r"(r), "r"(stop)
               : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory" : "volatile")
        end
        i = done.to_i
        while i < dst.size
          {% if op == :add_saturating %}
            wide = l[i].to_i64 + r[i].to_i64
          {% else %}
            wide = l[i].to_i64 - r[i].to_i64
          {% end %}
          {% if type == Int32 %}
            d[i] = wide.clamp(Int32::MIN.to_i64, Int32::MAX.to_i64).to_i32
          {% else %}
            d[i] = wide.clamp(0_i64, UInt32::MAX.to_i64).to_u32
          {% end %}
          i += 1
        end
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
        stop = dst.size.to_i64 & ~3_i64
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
        i = done.to_i
        while i < dst.size
          {% if op == :add_saturating %}
            wide = l[i].to_i64 + r[i].to_i64
          {% else %}
            wide = l[i].to_i64 - r[i].to_i64
          {% end %}
          {% if type == Int32 %}
            d[i] = wide.clamp(Int32::MIN.to_i64, Int32::MAX.to_i64).to_i32
          {% else %}
            d[i] = wide.clamp(0_i64, UInt32::MAX.to_i64).to_u32
          {% end %}
          i += 1
        end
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
      bytes = low.size.to_i64 * sizeof({{type}})
      stop = bytes & ~15_i64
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
      i = (scanned // sizeof({{type}})).to_i
      if invalid != 0
        end_index = i + (16 // sizeof({{type}}))
        while i < end_index
          return i if lp[i] > hp[i]
          i += 1
        end
        raise "P09 SSE2 bounds validation vector/scalar disagreement"
      end
      while i < low.size
        return i if lp[i] > hp[i]
        i += 1
      end
      nil
    end
  {% end %}
end
