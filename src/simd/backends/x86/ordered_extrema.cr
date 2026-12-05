# P08: SSE2/AVX2 extrema using native MIN/MAX, ordered-equal tie fixup,
# and explicit second-input NaN correction. Data pointers are materialized
# before ASM. Every full block is unaligned and bounded; tails are scalar.
module SIMD::X86::SSE2
  {% for entry in [{Float32, 4, "ps"}, {Float64, 2, "pd"}] %}
    {% type = entry[0] %}
    {% lanes = entry[1] %}
    {% suffix = entry[2] %}
    {% for op in [:min_num, :max_num] %}
      def self.{{op.id}}(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}})) : Nil
        d, l, r = dst.to_unsafe, a.to_unsafe, b.to_unsafe
        i = 0
        while i <= dst.size - {{lanes}}
          asm("movupd ($1), %xmm0
               movupd ($2), %xmm1
               movapd %xmm0, %xmm2
               {% if op == :min_num %}min{{suffix.id}}{% else %}max{{suffix.id}}{% end %} %xmm1, %xmm2
               movapd %xmm0, %xmm3
               cmpeq{{suffix.id}} %xmm1, %xmm3
               movapd %xmm0, %xmm4
               {% if op == :min_num %}or{{suffix.id}}{% else %}and{{suffix.id}}{% end %} %xmm1, %xmm4
               and{{suffix.id}} %xmm3, %xmm4
               andn{{suffix.id}} %xmm2, %xmm3
               or{{suffix.id}} %xmm4, %xmm3
               movapd %xmm1, %xmm4
               cmpunord{{suffix.id}} %xmm1, %xmm4
               movapd %xmm0, %xmm5
               and{{suffix.id}} %xmm4, %xmm5
               andn{{suffix.id}} %xmm3, %xmm4
               or{{suffix.id}} %xmm5, %xmm4
               movupd %xmm4, ($0)"
               :: "r"(d + i), "r"(l + i), "r"(r + i)
               : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "memory" : "volatile")
          i += {{lanes}}
        end
        Scalar.{{op.id}}(dst[i, dst.size - i], a[i, a.size - i], b[i, b.size - i]) if i < dst.size
      end
    {% end %}
  {% end %}
end

module SIMD::X86::AVX2
  {% for entry in [{Float32, 8, "ps"}, {Float64, 4, "pd"}] %}
    {% type = entry[0] %}
    {% lanes = entry[1] %}
    {% suffix = entry[2] %}
    {% for op in [:min_num, :max_num] %}
      @[TargetFeature("+avx2")]
      def self.{{op.id}}(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}})) : Nil
        d, l, r = dst.to_unsafe, a.to_unsafe, b.to_unsafe
        i = 0
        while i <= dst.size - {{lanes}}
          asm("vmovupd ($1), %ymm0
               vmovupd ($2), %ymm1
               {% if op == :min_num %}vmin{{suffix.id}}{% else %}vmax{{suffix.id}}{% end %} %ymm1, %ymm0, %ymm2
               vcmp{{suffix.id}} $$0, %ymm1, %ymm0, %ymm3
               {% if op == :min_num %}vor{{suffix.id}}{% else %}vand{{suffix.id}}{% end %} %ymm1, %ymm0, %ymm4
               vand{{suffix.id}} %ymm4, %ymm3, %ymm4
               vandn{{suffix.id}} %ymm2, %ymm3, %ymm3
               vor{{suffix.id}} %ymm4, %ymm3, %ymm3
               vcmp{{suffix.id}} $$3, %ymm1, %ymm1, %ymm4
               vand{{suffix.id}} %ymm4, %ymm0, %ymm5
               vandn{{suffix.id}} %ymm3, %ymm4, %ymm4
               vor{{suffix.id}} %ymm5, %ymm4, %ymm4
               vmovupd %ymm4, ($0)"
               :: "r"(d + i), "r"(l + i), "r"(r + i)
               : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "memory" : "volatile")
          i += {{lanes}}
        end
        asm("vzeroupper" ::: "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15" : "volatile")
        Scalar.{{op.id}}(dst[i, dst.size - i], a[i, a.size - i], b[i, b.size - i]) if i < dst.size
      end
    {% end %}
  {% end %}
end
