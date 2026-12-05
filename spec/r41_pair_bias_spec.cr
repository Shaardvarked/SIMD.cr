require "./spec_helper"
require "../src/simd/compiler"

# R41 16-bit sum_widen: each pmaddwd pair sum (in [-2^16, 2^16 - 2]) is made
# a positive dword by adding the ones register read as dwords (2^16 + 1), so
# the separate pair-sum bias register is gone and the post-loop correction is
# offset / 4 (UInt16) or offset / 4 + (offset << 14) (Int16). One fixed
# register fewer moves each 16-bit vector-path boundary up by one graph
# (docs/evidence/r41/allocator-trace.log). Expected values come from an
# independent Int128 oracle, never from a generated method.
module SIMD::X86::GeneratedFamily
  {% for type in [Int16, UInt16] %}
    SIMD::KernelCompiler.compile_family :r41_sum_{{type.id.downcase}},
      params: {input: Slice({{type}})}, element_type: {{type}} do
      x = load(:input)
      sum_widen(x)
    end
  {% end %}

  # {type, tag, K: the last graph that takes the vector path since R41, then
  # the first that keeps the per-block fold}.
  {% for cfg in [{Int16, "i16", 12, 13}, {UInt16, "u16", 11, 12}] %}
    {% for side in [{"fit", cfg[2]}, {"edge", cfg[3]}] %}
      {% k = side[1] %}
      SIMD::KernelCompiler.compile_family :r41_{{side[0].id}}_{{cfg[1].id}},
        params: {input: Slice({{cfg[0]}}), src_other: Slice({{cfg[0]}})}, element_type: {{cfg[0]}}, fold_linear: false do
        x = load(:input)
        y = load(:src_other)
        {% for i in 1..k %}
          v{{i}} = {{ (i % 2 == 0 ? "add_wrap" : "sub_wrap").id }}({{ (i == 1 ? "x" : "v#{i - 1}").id }}, {{ (i % 3 == 0 ? "x" : "y").id }})
        {% end %}
        {% for i in 1..k %}
          w{{i}} = add_wrap({{ (i == 1 ? "v#{k}" : "w#{i - 1}").id }}, v{{i}})
        {% end %}
        sum_widen(w{{k}})
      end
    {% end %}
  {% end %}
end

private R41_BACKENDS = {SIMD::Backend::Scalar, SIMD::Backend::SSE2, SIMD::Backend::AVX2, SIMD::Backend::Auto}
private R41_LENGTHS  = (0..300).to_a + [383, 384, 385, 511, 512, 513, 1023, 1024, 1025, 4095, 4096, 4097]

private def r41_backends
  R41_BACKENDS.reject { |b| b != SIMD::Backend::Scalar && b != SIMD::Backend::Auto && !SIMD::CPU.supported?(b) }
end

private def r41_value(type : T.class, i : Int32, salt : Int64) : T forall T
  bits = (i.to_i64 &* 0x9e3779b97f4a7c15_u64.to_i64! &+ salt) ^ (i.to_i64 << 29)
  {% begin %}
    {% if T == UInt16 %}bits.to_u16!{% else %}bits.to_i16!{% end %}
  {% end %}
end

private def r41_oracle(values : Enumerable(T)) forall T
  total = 0_i128
  values.each { |v| total += v.to_i128 }
  {% if T == Int16 %}total.to_i64{% else %}total.to_u64{% end %}
end

private def r41_check(x : Slice(Int16))
  expected = r41_oracle(x.to_a)
  r41_backends.each { |b| SIMD::X86::GeneratedFamily.r41_sum_int16(x, backend: b).should eq(expected) }
end

private def r41_check(x : Slice(UInt16))
  expected = r41_oracle(x.to_a)
  r41_backends.each { |b| SIMD::X86::GeneratedFamily.r41_sum_uint16(x, backend: b).should eq(expected) }
end

# Per-element w_K of the K-vector graph, in wrapping arithmetic.
private def r41_graph(a : T, b : T, k : Int32) : T forall T
  v = [] of T
  (1..k).each do |i|
    previous = i == 1 ? a : v[-1]
    other = i % 3 == 0 ? a : b
    v << (i % 2 == 0 ? (previous &+ other) : (previous &- other))
  end
  w = v[-1]
  v.each { |item| w = w &+ item }
  w
end

{% for type in [Int16, UInt16] %}
  describe "R41 {{type}} sum_widen with the ones register as pair-sum bias" do
    it "matches the oracle at every length to 300, larger boundaries and three offsets" do
      R41_LENGTHS.each do |n|
        xs = Slice({{type}}).new(n + 3) { |i| r41_value({{type}}, i, 0x4141_i64) }
        {0, 1, 3}.each { |offset| r41_check(xs[offset, n]) }
      end
    end

    it "is exact for the smallest and largest pair sums over long runs" do
      # MIN + MIN is the smallest pair sum (-2^16 after the UInt16 word bias)
      # and becomes 1; MAX + MAX the largest. A million elements push every
      # 64-bit lane well past 2^32.
      {65_536, 1_000_003}.each do |n|
        { {{type}}::MIN, {{type}}::MAX, {{type}}.new(1), {{type}}.new(0) }.each do |v|
          r41_check(Slice({{type}}).new(n, v))
        end
        r41_check(Slice({{type}}).new(n) { |i| i.even? ? {{type}}::MIN : {{type}}::MAX })
        r41_check(Slice({{type}}).new(n) { |i| (i // 2).even? ? {{type}}::MIN : {{type}}::MAX })
      end
    end
  end
{% end %}

{% for cfg in [{Int16, "i16", 12, 13}, {UInt16, "u16", 11, 12}] %}
  describe "R41 {{cfg[0]}} sum_widen on both sides of the moved vector-path boundary" do
    it "matches the oracle for the last graph that fits and the first that falls back" do
      [0, 1, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 129, 255, 257, 1025, 4097, 65_537].each do |n|
        {
          {Slice({{cfg[0]}}).new(n) { |i| r41_value({{cfg[0]}}, i, 0x41_i64) }, Slice({{cfg[0]}}).new(n) { |i| r41_value({{cfg[0]}}, i, -0x29_i64) }},
          {Slice({{cfg[0]}}).new(n, {{cfg[0]}}::MAX), Slice({{cfg[0]}}).new(n, {{cfg[0]}}::MIN)},
          {Slice({{cfg[0]}}).new(n, {{cfg[0]}}::MIN), Slice({{cfg[0]}}).new(n) { |i| i.even? ? {{cfg[0]}}::MAX : {{cfg[0]}}::MIN }},
        }.each do |x, y|
          fit = r41_oracle((0...n).map { |i| r41_graph(x[i], y[i], {{cfg[2]}}) })
          edge = r41_oracle((0...n).map { |i| r41_graph(x[i], y[i], {{cfg[3]}}) })
          r41_backends.each do |backend|
            SIMD::X86::GeneratedFamily.r41_fit_{{cfg[1].id}}(x, y, backend: backend).should eq(fit)
            SIMD::X86::GeneratedFamily.r41_edge_{{cfg[1].id}}(x, y, backend: backend).should eq(edge)
          end
        end
      end
    end
  end
{% end %}
