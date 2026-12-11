# SSE2/AVX2 extrema using native MIN/MAX, ordered-equal tie fixup,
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
  # Each kernel is a slice method, inlined where it is called, around one that
  # takes the pointers and the length (`stream_loops`, avx2/numeric.cr). A
  # vector needs six registers, so a step runs two.
  {% for entry in [{Float32, 4, "ps"}, {Float64, 2, "pd"}] %}
    {% type = entry[0] %}
    {% lanes = entry[1] %}
    {% suffix = entry[2] %}
    {% for op in [:min_num, :max_num] %}
      {% native = op == :min_num ? "vmin" : "vmax" %}
      {% tie = op == :min_num ? "vor" : "vand" %}
      @[AlwaysInline]
      def self.{{op.id}}(dst : Slice({{type}}), a : Slice({{type}}), b : Slice({{type}})) : Nil
        {{op.id}}_avx2(dst.to_unsafe, a.to_unsafe, b.to_unsafe, dst.size)
      end

      # The native result, `a | b` (`a & b` for max) where `a == b`, then `a`
      # where `b` is NaN.
      @[TargetFeature("+avx2")]
      def self.{{op.id}}_avx2(dest : Pointer({{type}}), left : Pointer({{type}}), right : Pointer({{type}}), n : Int32) : Nil
        i = 0_i64
        stream_loops {{type}}, {{lanes}}, 2, "{{native.id}}{{suffix.id}} %B, %A, %T0
                                               vcmp{{suffix.id}} $$0, %B, %A, %T1
                                               {{tie.id}}{{suffix.id}} %B, %A, %T2
                                               vand{{suffix.id}} %T2, %T1, %T2
                                               vandn{{suffix.id}} %T0, %T1, %T1
                                               vor{{suffix.id}} %T2, %T1, %T1
                                               vcmp{{suffix.id}} $$3, %B, %B, %T2
                                               vand{{suffix.id}} %T2, %A, %T3
                                               vandn{{suffix.id}} %T1, %T2, %T2
                                               vor{{suffix.id}} %T3, %T2, %A",
          unroll: 2, temps: 4
        if i < n
          rest = (n - i).to_i32
          Scalar.{{op.id}}(Slice.new(dest + i, rest), Slice.new(left + i, rest), Slice.new(right + i, rest))
        end
      end
    {% end %}
  {% end %}
end
