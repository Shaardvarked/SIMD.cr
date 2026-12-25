require "./spec-helper"
require "../src/SIMD/compiler"

# Unrolled wrapping sums and vector-accumulated widening sums. Every
# expected value comes from an independent Int128 oracle over the scalar
# element values (wrapped to the element type for sum_wrap, to the 64-bit
# widened type for sum_widen), never from a generated method.
module SIMD::X86::Family::Generated
  {% for spec in [{UInt8, "u8"}, {UInt16, "u16"}, {Int16, "i16"}, {UInt32, "u32"}, {Int32, "i32"}] %}
    {% type = spec[0] %}
    {% tag = spec[1] %}
    {% slice = type.stringify == "UInt8" ? "Bytes" : "Slice(#{type})" %}
    {% for term in ["sum_wrap", "sum_widen"] %}
      SIMD::Kernel::Compiler.compile_family :unroll_{{term.id}}_{{tag.id}},
        params: {input: {{slice.id}}}, element_type: {{type}} do
        x = load(:input)
        {{term.id}}(x)
      end

      # One ordered store, then the sum of a derived vector.
      SIMD::Kernel::Compiler.compile_family :unroll_store_{{term.id}}_{{tag.id}},
        params: {dst: {{slice.id}}, input: {{slice.id}}, src_other: {{slice.id}}}, element_type: {{type}} do
        x = load(:input)
        y = load(:src_other)
        total = add_wrap(x, y)
        difference = sub_wrap(x, y)
        store(:dst, total)
        {{term.id}}(difference)
      end

      # K live derived vectors force fewer unrolled accumulators (sum_wrap:
      # 4/2/1 at K = 10/12/14), and on SSE2/AVX2 sum_widen's per-block
      # fallback for UInt16 at K = 12 and 14 and for Int16 and Int32 at K = 14.
      # UInt32 at K = 14 takes the vector path; compiler-pressure-estimate_spec.cr
      # keeps a UInt32 fallback graph and compiler-pair-bias_spec.cr the 16-bit
      # boundary graphs.
      {% for k in [10, 12, 14] %}
        SIMD::Kernel::Compiler.compile_family :unroll_p{{k}}_{{term.id}}_{{tag.id}},
          params: {input: {{slice.id}}, src_other: {{slice.id}}}, element_type: {{type}}, fold_linear: false do
          x = load(:input)
          y = load(:src_other)
          {% for i in 1..k %}
            v{{i}} = {{ (i % 2 == 0 ? "add_wrap" : "sub_wrap").id }}({{ (i == 1 ? "x" : "v#{i - 1}").id }}, {{ (i % 3 == 0 ? "x" : "y").id }})
          {% end %}
          {% for i in 1..k %}
            w{{i}} = add_wrap({{ (i == 1 ? "v#{k}" : "w#{i - 1}").id }}, v{{i}})
          {% end %}
          {{term.id}}(w{{k}})
        end
      {% end %}
    {% end %}
  {% end %}
end

private UNROLL_BACKENDS = {SIMD::Backend::Scalar, SIMD::Backend::SSE2, SIMD::Backend::AVX2, SIMD::Backend::Auto}
# Every length up to 300 crosses one and two 4-way unrolled AVX2/SSE2
# iterations for every element width, the 1..3 single-block remainder loop
# and every scalar tail length; the rest are larger boundaries.
private UNROLL_LENGTHS = (0..300).to_a + [383, 384, 385, 511, 512, 513, 1023, 1024, 1025, 4097]

private def unroll_backends
  UNROLL_BACKENDS.reject { |b| b != SIMD::Backend::Scalar && b != SIMD::Backend::Auto && !SIMD::CPU.supported?(b) }
end

private def unroll_value(type : T.class, i : Int32, salt : Int64) : T forall T
  bits = (i.to_i64 &* 0x9e3779b97f4a7c15_u64.to_i64! &+ salt) ^ (i.to_i64 << 29)
  {% begin %}
    {% if T == UInt8 %}bits.to_u8!
    {% elsif T == UInt16 %}bits.to_u16!
    {% elsif T == Int16 %}bits.to_i16!
    {% elsif T == UInt32 %}bits.to_u32!
    {% else %}bits.to_i32!{% end %}
  {% end %}
end

# Exact Int128 total of the element values.
private def unroll_total(values : Enumerable(T)) : Int128 forall T
  total = 0_i128
  values.each { |v| total += v.to_i128 }
  total
end

private def unroll_wrap(values : Enumerable(T)) : T forall T
  total = unroll_total(values)
  {% begin %}
    {% if T == UInt8 %}total.to_u8!
    {% elsif T == UInt16 %}total.to_u16!
    {% elsif T == Int16 %}total.to_i16!
    {% elsif T == UInt32 %}total.to_u32!
    {% else %}total.to_i32!{% end %}
  {% end %}
end

private def unroll_widen(values : Enumerable(T)) forall T
  total = unroll_total(values)
  {% if T == Int16 || T == Int32 %}
    total.to_i64
  {% else %}
    total.to_u64
  {% end %}
end

# Per-element value of the K-vector pressure graph, in the element's
# wrapping arithmetic, mirroring the graph above.
private def unroll_pressure_value(a : T, b : T, k : Int32) : T forall T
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

{% for spec in [{UInt8, "u8"}, {UInt16, "u16"}, {Int16, "i16"}, {UInt32, "u32"}, {Int32, "i32"}] %}
  {% type = spec[0] %}
  {% tag = spec[1] %}
  {% wide = (type == Int16 || type == Int32) ? Int64 : UInt64 %}
  describe "#{{{type.stringify}}} unrolled sum_wrap and vector sum_widen" do
    it "returns zero of the result type for empty input on every backend" do
      empty = Slice({{type}}).new(0)
      unroll_backends.each do |backend|
        wrapped = SIMD::X86::Family::Generated.unroll_sum_wrap_{{tag.id}}(empty, backend: backend)
        typeof(wrapped).should eq({{type}})
        wrapped.should eq({{type}}.zero)
        widened = SIMD::X86::Family::Generated.unroll_sum_widen_{{tag.id}}(empty, backend: backend)
        typeof(widened).should eq({{wide}})
        widened.should eq({{wide}}.zero)
      end
    end

    it "matches the oracle at every length to 300, larger boundaries and three offsets" do
      UNROLL_LENGTHS.each do |n|
        xs = Slice({{type}}).new(n + 3) { |i| unroll_value({{type}}, i, 0x5150_i64) }
        {0, 1, 3}.each do |offset|
          x = xs[offset, n]
          wrapped = unroll_wrap(x.to_a)
          widened = unroll_widen(x.to_a)
          unroll_backends.each do |backend|
            SIMD::X86::Family::Generated.unroll_sum_wrap_{{tag.id}}(x, backend: backend).should eq(wrapped)
            SIMD::X86::Family::Generated.unroll_sum_widen_{{tag.id}}(x, backend: backend).should eq(widened)
          end
        end
      end
    end

    it "keeps the widened total exact at the type extremes" do
      corners = [{{type}}::MIN, {{type}}::MAX, {{type}}::MIN &+ 1, {{type}}::MAX &- 1, {{type}}.zero, {{type}}.new(1)]
      {1, 31, 64, 65, 129, 257, 1025}.each do |n|
        corners.each do |c|
          x = Slice({{type}}).new(n, c)
          unroll_backends.each do |backend|
            SIMD::X86::Family::Generated.unroll_sum_wrap_{{tag.id}}(x, backend: backend).should eq(unroll_wrap(x.to_a))
            SIMD::X86::Family::Generated.unroll_sum_widen_{{tag.id}}(x, backend: backend).should eq(unroll_widen(x.to_a))
          end
        end
        # Alternating extremes, so neighbouring lanes and pairs differ.
        x = Slice({{type}}).new(n) { |i| i.even? ? {{type}}::MIN : {{type}}::MAX }
        unroll_backends.each do |backend|
          SIMD::X86::Family::Generated.unroll_sum_wrap_{{tag.id}}(x, backend: backend).should eq(unroll_wrap(x.to_a))
          SIMD::X86::Family::Generated.unroll_sum_widen_{{tag.id}}(x, backend: backend).should eq(unroll_widen(x.to_a))
        end
      end
    end

    it "counts one extreme element in every lane, unrolled copy and tail position once" do
      n = 300
      (0...n).each do |p|
        x = Slice({{type}}).new(n, {{type}}.new(1))
        x[p] = {{type}}::MAX
        y = Slice({{type}}).new(n, {{type}}.zero)
        y[p] = {{type}}::MIN
        unroll_backends.each do |backend|
          SIMD::X86::Family::Generated.unroll_sum_wrap_{{tag.id}}(x, backend: backend).should eq(unroll_wrap(x.to_a))
          SIMD::X86::Family::Generated.unroll_sum_widen_{{tag.id}}(x, backend: backend).should eq(unroll_widen(x.to_a))
          SIMD::X86::Family::Generated.unroll_sum_widen_{{tag.id}}(y, backend: backend).should eq(unroll_widen(y.to_a))
        end
      end
    end

    it "keeps a long extreme total exact past 2^32" do
      {100_003, 65_536}.each do |n|
        [{{type}}::MAX, {{type}}::MIN].each do |c|
          x = Slice({{type}}).new(n, c)
          expected = unroll_widen(x.to_a)
          unroll_backends.each do |backend|
            SIMD::X86::Family::Generated.unroll_sum_widen_{{tag.id}}(x, backend: backend).should eq(expected)
            SIMD::X86::Family::Generated.unroll_sum_wrap_{{tag.id}}(x, backend: backend).should eq(unroll_wrap(x.to_a))
          end
        end
      end
    end

    it "sums a derived vector after an ordered store" do
      [0, 1, 7, 33, 129, 257, 1025].each do |n|
        x = Slice({{type}}).new(n) { |i| unroll_value({{type}}, i, 77_i64) }
        y = Slice({{type}}).new(n) { |i| unroll_value({{type}}, i, -9_i64) }
        totals = x.to_a.zip(y.to_a).map { |p, q| p &+ q }
        differences = x.to_a.zip(y.to_a).map { |p, q| p &- q }
        unroll_backends.each do |backend|
          dst = Slice({{type}}).new(n)
          SIMD::X86::Family::Generated.unroll_store_sum_wrap_{{tag.id}}(dst, x, y, backend: backend).should eq(unroll_wrap(differences))
          dst.to_a.should eq(totals)
          dst = Slice({{type}}).new(n)
          SIMD::X86::Family::Generated.unroll_store_sum_widen_{{tag.id}}(dst, x, y, backend: backend).should eq(unroll_widen(differences))
          dst.to_a.should eq(totals)
        end
      end
    end

    it "stays correct with 10, 12 and 14 live vectors (fewer accumulators, then the per-block fallback)" do
      [1, 31, 63, 64, 65, 255, 257, 1025].each do |n|
        x = Slice({{type}}).new(n) { |i| unroll_value({{type}}, i, 5_i64) }
        y = Slice({{type}}).new(n) { |i| unroll_value({{type}}, i, -31_i64) }
        {% for k in [10, 12, 14] %}
          w = (0...n).map { |i| unroll_pressure_value(x[i], y[i], {{k}}) }
          wrapped = unroll_wrap(w)
          widened = unroll_widen(w)
          unroll_backends.each do |backend|
            SIMD::X86::Family::Generated.unroll_p{{k}}_sum_wrap_{{tag.id}}(x, y, backend: backend).should eq(wrapped)
            SIMD::X86::Family::Generated.unroll_p{{k}}_sum_widen_{{tag.id}}(x, y, backend: backend).should eq(widened)
          end
        {% end %}
      end
    end
  end
{% end %}
