require "./spec-helper"
require "../src/SIMD/compiler"

# Exact register-pressure estimate. For each 16/32-bit sum_widen and for
# Int16 dot_widen, the largest probe graph that takes the vector lowering and
# the smallest that still needs the fallback (UInt32 sum_widen with 14 live
# vectors and Int16 dot_widen with 12 moved to the vector side with this
# estimate; since the pair-sum bias the 16-bit "edge" graphs take the vector
# path too, and spec/compiler-pair-bias_spec.cr holds the new 16-bit boundaries).
# Expected values come from an independent Int128 oracle over the
# per-element graph values.
module SIMD::X86::Family::Generated
  # {type, tag, K that fits the vector path, K of the fallback graph, whether
  # the fallback graph adds one more value (z = w_K + v1) before the sum}.
  {% for cfg in [{UInt32, "u32", 14, 14, true}, {Int32, "i32", 12, 13, false}, {Int16, "i16", 11, 12, false}, {UInt16, "u16", 10, 11, false}] %}
    {% type = cfg[0] %}{% tag = cfg[1] %}
    {% for side in [{"fit", cfg[2], false}, {"edge", cfg[3], cfg[4]}] %}
      {% k = side[1] %}{% extra = side[2] %}
      SIMD::Kernel::Compiler.compile_family :pressure_{{side[0].id}}_sum_{{tag.id}},
        params: {input: Slice({{type}}), src_other: Slice({{type}})}, element_type: {{type}}, fold_linear: false do
        x = load(:input)
        y = load(:src_other)
        {% for i in 1..k %}
          v{{i}} = {{ (i % 2 == 0 ? "add_wrap" : "sub_wrap").id }}({{ (i == 1 ? "x" : "v#{i - 1}").id }}, {{ (i % 3 == 0 ? "x" : "y").id }})
        {% end %}
        {% for i in 1..k %}
          w{{i}} = add_wrap({{ (i == 1 ? "v#{k}" : "w#{i - 1}").id }}, v{{i}})
        {% end %}
        {% if extra %}
          z = add_wrap(w{{k}}, v1)
          sum_widen(z)
        {% else %}
          sum_widen(w{{k}})
        {% end %}
      end
    {% end %}
  {% end %}

  {% for k in [12, 13] %}
    SIMD::Kernel::Compiler.compile_family :pressure_p{{k}}_dot_i16,
      params: {input: Slice(Int16), src_other: Slice(Int16)}, element_type: Int16, fold_linear: false do
      x = load(:input)
      y = load(:src_other)
      {% for i in 1..k %}
        v{{i}} = {{ (i % 2 == 0 ? "add_wrap" : "sub_wrap").id }}({{ (i == 1 ? "x" : "v#{i - 1}").id }}, {{ (i % 3 == 0 ? "x" : "y").id }})
      {% end %}
      {% for i in 1..k %}
        w{{i}} = add_wrap({{ (i == 1 ? "v#{k}" : "w#{i - 1}").id }}, v{{i}})
      {% end %}
      dot_widen(w{{k}}, v1)
    end
  {% end %}
end

private PRESSURE_BACKENDS = {SIMD::Backend::Scalar, SIMD::Backend::SSE2, SIMD::Backend::AVX2, SIMD::Backend::Auto}
private PRESSURE_LENGTHS  = [0, 1, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 129, 255, 257, 1025, 4097, 65_537]

private def pressure_backends
  PRESSURE_BACKENDS.reject { |b| b != SIMD::Backend::Scalar && b != SIMD::Backend::Auto && !SIMD::CPU.supported?(b) }
end

private def pressure_value(type : T.class, i : Int32, salt : Int64) : T forall T
  bits = (i.to_i64 &* 0x9e3779b97f4a7c15_u64.to_i64! &+ salt) ^ (i.to_i64 << 29)
  {% begin %}
    {% if T == UInt16 %}bits.to_u16!
    {% elsif T == Int16 %}bits.to_i16!
    {% elsif T == UInt32 %}bits.to_u32!
    {% else %}bits.to_i32!{% end %}
  {% end %}
end

# Per-element {w_K, v_1} of the K-vector graph, in wrapping arithmetic.
private def pressure_graph(a : T, b : T, k : Int32) : {T, T} forall T
  v = [] of T
  (1..k).each do |i|
    previous = i == 1 ? a : v[-1]
    other = i % 3 == 0 ? a : b
    v << (i % 2 == 0 ? (previous &+ other) : (previous &- other))
  end
  w = v[-1]
  v.each { |item| w = w &+ item }
  {w, v[0]}
end

private def pressure_widen(values : Enumerable(T)) forall T
  total = 0_i128
  values.each { |v| total += v.to_i128 }
  {% if T == Int16 || T == Int32 %}
    total.to_i64
  {% else %}
    total.to_u64
  {% end %}
end

private def pressure_inputs(type : T.class, n : Int32) forall T
  {
    {Slice(T).new(n) { |i| pressure_value(T, i, 0x4040_i64) }, Slice(T).new(n) { |i| pressure_value(T, i, -0x1d_i64) }},
    {Slice(T).new(n, T::MAX), Slice(T).new(n, T::MIN)},
    {Slice(T).new(n, T::MIN), Slice(T).new(n) { |i| i.even? ? T::MAX : T::MIN }},
  }
end

{% for cfg in [{UInt32, "u32", 14, 14, true}, {Int32, "i32", 12, 13, false}, {Int16, "i16", 11, 12, false}, {UInt16, "u16", 10, 11, false}] %}
  {% type = cfg[0] %}{% tag = cfg[1] %}
  describe "#{{{type.stringify}}} sum_widen on both sides of the vector-path boundary" do
    it "matches the oracle for the last graph that fits and the first that falls back" do
      PRESSURE_LENGTHS.each do |n|
        pressure_inputs({{type}}, n).each do |x, y|
          fit = pressure_widen((0...n).map { |i| pressure_graph(x[i], y[i], {{cfg[2]}})[0] })
          edge = pressure_widen((0...n).map { |i| w, v1 = pressure_graph(x[i], y[i], {{cfg[3]}}); {{cfg[4]}} ? w &+ v1 : w })
          pressure_backends.each do |backend|
            SIMD::X86::Family::Generated.pressure_fit_sum_{{tag.id}}(x, y, backend: backend).should eq(fit)
            SIMD::X86::Family::Generated.pressure_edge_sum_{{tag.id}}(x, y, backend: backend).should eq(edge)
          end
        end
      end
    end
  end
{% end %}

describe "Int16 dot_widen on both sides of the bias-path boundary" do
  it "matches the oracle with 12 (bias lowering) and 13 (sign-fix fallback) live vectors" do
    PRESSURE_LENGTHS.each do |n|
      pressure_inputs(Int16, n).each do |x, y|
        {% for k in [12, 13] %}
          total = 0_i128
          n.times do |i|
            w, v1 = pressure_graph(x[i], y[i], {{k}})
            total += w.to_i128 * v1.to_i128
          end
          pressure_backends.each do |backend|
            SIMD::X86::Family::Generated.pressure_p{{k}}_dot_i16(x, y, backend: backend).should eq(total.to_i64)
          end
        {% end %}
      end
    end
  end
end
