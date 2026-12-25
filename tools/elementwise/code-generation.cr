# Compile-only entry points for check-code-generation.py. Each lane pointer comes
# from a caller that promises no alignment. A runtime backend keeps both
# the checked Scalar path and explicitly requested kernels reachable.
require "../../src/SIMD"
require "./inventory"

macro check_codegen(name, lane, shape, dispatcher, swap)
  fun check_{{name.gsub(/!/, "").id}}_{{lane.id}}_{{shape.id}}(d : {{lane}}*, a : {{lane}}*, b : {{lane}}*, c : {{lane}}*, counts : UInt32*, n : Int32, count : UInt32, backend : SIMD::Backend) : Void
    SIMD.{{name.id}}(
      Slice.new(d, n),
      {% if shape == "mask" %}
        count.to_u8!,
      {% else %}
        Slice.new(a, n),
        {% if shape == "count" %}
          count,
        {% elsif shape == "counts" %}
          Slice.new(counts, n),
        {% elsif shape == "binary" || shape == "ternary" %}
          Slice.new(b, n),
          {% if shape == "ternary" %}
            Slice.new(c, n),
          {% end %}
        {% end %}
      {% end %}
      backend: backend)
  end
end

each_elementwise_signature check_codegen
