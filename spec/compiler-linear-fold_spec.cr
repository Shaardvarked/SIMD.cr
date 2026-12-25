require "./spec-helper"
require "../src/SIMD/compiler"

# Linear folding: chains of add_wrap/sub_wrap are rebuilt from their
# coefficients modulo 2^bits when that leaves fewer operations and no more
# live values. Every expected value comes from evaluating the authored graph
# element by element in wrapping arithmetic of the element type (sums through
# an independent Int128 oracle), never from a generated method. Each folding
# graph is also compiled with `fold_linear: false` and must agree with it.
module SIMD::X86::Family::Generated
  {% for spec in [{UInt8, "u8", 8}, {UInt16, "u16", 16}, {Int16, "i16", 16}, {UInt32, "u32", 32}, {Int32, "i32", 32}] %}
    {% type = spec[0] %}
    {% tag = spec[1] %}
    {% bits = spec[2] %}
    {% slice = type.stringify == "UInt8" ? "Bytes" : "Slice(#{type})" %}
    {% for fold in [true, false] %}
      {% suffix = fold ? "" : "_plain" %}

      # The extremum and widening-sum specs' pressure chain: 12 live derived vectors, stored.
      SIMD::Kernel::Compiler.compile_family :fold_chain_store_{{tag.id}}{{suffix.id}},
        params: {dst: {{slice.id}}, input: {{slice.id}}, src_other: {{slice.id}}}, element_type: {{type}}, fold_linear: {{fold}} do
        x = load(:input)
        y = load(:src_other)
        {% for i in 1..12 %}
          v{{i}} = {{ (i % 2 == 0 ? "add_wrap" : "sub_wrap").id }}({{ (i == 1 ? "x" : "v#{i - 1}").id }}, {{ (i % 3 == 0 ? "x" : "y").id }})
        {% end %}
        {% for i in 1..12 %}
          w{{i}} = add_wrap({{ (i == 1 ? "v12" : "w#{i - 1}").id }}, v{{i}})
        {% end %}
        store(:dst, w12)
      end

      # The same chain with 14 vectors into sum_widen (the per-block fallback
      # for 16-bit and Int32 when not folded).
      SIMD::Kernel::Compiler.compile_family :fold_chain_sum_{{tag.id}}{{suffix.id}},
        params: {input: {{slice.id}}, src_other: {{slice.id}}}, element_type: {{type}}, fold_linear: {{fold}} do
        x = load(:input)
        y = load(:src_other)
        {% for i in 1..14 %}
          v{{i}} = {{ (i % 2 == 0 ? "add_wrap" : "sub_wrap").id }}({{ (i == 1 ? "x" : "v#{i - 1}").id }}, {{ (i % 3 == 0 ? "x" : "y").id }})
        {% end %}
        {% for i in 1..14 %}
          w{{i}} = add_wrap({{ (i == 1 ? "v14" : "w#{i - 1}").id }}, v{{i}})
        {% end %}
        sum_widen(w14)
      end

      # A zero combination: (x + y) - (y + x), rebuilt as v - v.
      SIMD::Kernel::Compiler.compile_family :fold_zero_{{tag.id}}{{suffix.id}},
        params: {dst: {{slice.id}}, input: {{slice.id}}, src_other: {{slice.id}}}, element_type: {{type}}, fold_linear: {{fold}} do
        x = load(:input)
        y = load(:src_other)
        p = add_wrap(x, y)
        q = add_wrap(y, x)
        z = sub_wrap(p, q)
        store(:dst, z)
      end

      # Only a negative term: six operations that leave -x.
      SIMD::Kernel::Compiler.compile_family :fold_negative_{{tag.id}}{{suffix.id}},
        params: {dst: {{slice.id}}, input: {{slice.id}}, src_other: {{slice.id}}}, element_type: {{type}}, fold_linear: {{fold}} do
        x = load(:input)
        y = load(:src_other)
        t1 = sub_wrap(y, x)
        t2 = sub_wrap(t1, y)
        t3 = add_wrap(t2, x)
        t4 = sub_wrap(t3, x)
        t5 = sub_wrap(t4, y)
        t6 = add_wrap(t5, y)
        store(:dst, t6)
      end

      # Coefficient 3 (doubling plus one add), with y cancelling out.
      SIMD::Kernel::Compiler.compile_family :fold_triple_{{tag.id}}{{suffix.id}},
        params: {dst: {{slice.id}}, input: {{slice.id}}, src_other: {{slice.id}}}, element_type: {{type}}, fold_linear: {{fold}} do
        x = load(:input)
        y = load(:src_other)
        a = add_wrap(x, y)
        b = add_wrap(a, x)
        c = add_wrap(b, x)
        r = sub_wrap(c, y)
        store(:dst, r)
      end

      # The largest coefficient, 2^(bits-1), reached by doubling and then
      # through +y -y +y -y; and the same value as its negation (which is the
      # same coefficient modulo 2^bits).
      {% for side in ["half", "half_negated"] %}
        SIMD::Kernel::Compiler.compile_family :fold_{{side.id}}_{{tag.id}}{{suffix.id}},
          params: {dst: {{slice.id}}, input: {{slice.id}}, src_other: {{slice.id}}}, element_type: {{type}}, fold_linear: {{fold}} do
          x = load(:input)
          y = load(:src_other)
          d0 = add_wrap(x, x)
          {% for i in 1...(bits - 1) %}
            d{{i}} = add_wrap(d{{i - 1}}, d{{i - 1}})
          {% end %}
          {% top = "d#{bits - 2}" %}
          {% if side == "half" %}
            e1 = add_wrap({{top.id}}, y)
          {% else %}
            m1 = add_wrap(y, {{top.id}})
            n1 = sub_wrap(y, m1)
            e1 = add_wrap(n1, y)
          {% end %}
          e2 = sub_wrap(e1, y)
          e3 = add_wrap(e2, y)
          e4 = sub_wrap(e3, y)
          store(:dst, e4)
        end
      {% end %}

      # Shared subexpressions feeding a store and a terminal.
      SIMD::Kernel::Compiler.compile_family :fold_shared_{{tag.id}}{{suffix.id}},
        params: {dst: {{slice.id}}, input: {{slice.id}}, src_other: {{slice.id}}}, element_type: {{type}}, fold_linear: {{fold}} do
        x = load(:input)
        y = load(:src_other)
        s = add_wrap(x, y)
        a = sub_wrap(s, y)
        b = add_wrap(s, a)
        c = sub_wrap(b, s)
        f = add_wrap(c, a)
        g = sub_wrap(b, a)
        store(:dst, f)
        sum_widen(g)
      end

      # A chain around a non-linear operation: the max is a leaf, and a chain
      # that cancels back to exactly that leaf needs no operation at all.
      SIMD::Kernel::Compiler.compile_family :fold_around_max_{{tag.id}}{{suffix.id}},
        params: {dst: {{slice.id}}, input: {{slice.id}}, src_other: {{slice.id}}}, element_type: {{type}}, fold_linear: {{fold}} do
        x = load(:input)
        y = load(:src_other)
        t1 = add_wrap(x, y)
        t2 = sub_wrap(t1, y)
        t = add_wrap(t2, x)
        m = max_value(t, y)
        u1 = sub_wrap(m, x)
        u = add_wrap(u1, x)
        r1 = add_wrap(u, x)
        r = sub_wrap(r1, x)
        store(:dst, r)
      end

      # Two opposite differences: x - y stored and y - x summed, each behind
      # a redundant +y/-y (+x/-x) pair. sub_wrap must not be treated as
      # commutative when identical rebuilt operations are shared.
      SIMD::Kernel::Compiler.compile_family :fold_opposite_{{tag.id}}{{suffix.id}},
        params: {dst: {{slice.id}}, input: {{slice.id}}, src_other: {{slice.id}}}, element_type: {{type}}, fold_linear: {{fold}} do
        x = load(:input)
        y = load(:src_other)
        a1 = sub_wrap(x, y)
        a2 = add_wrap(a1, y)
        a3 = sub_wrap(a2, y)
        b1 = sub_wrap(y, x)
        b2 = add_wrap(b1, x)
        b3 = sub_wrap(b2, x)
        store(:dst, a3)
        sum_widen(b3)
      end

      # Folding would save add/sub operations here but keep both loads live
      # to the end in place of s, so the peak-live guard keeps the graph.
      SIMD::Kernel::Compiler.compile_family :fold_peak_{{tag.id}}{{suffix.id}},
        params: {dst: {{slice.id}}, input: {{slice.id}}, src_other: {{slice.id}}}, element_type: {{type}}, fold_linear: {{fold}} do
        x = load(:input)
        y = load(:src_other)
        s = add_wrap(x, y)
        n1 = bit_not(s)
        n2 = bit_and(n1, s)
        n3 = bit_or(n1, s)
        n4 = min_value(n2, s)
        n5 = max_value(n3, s)
        t = add_wrap(s, s)
        r1 = add_wrap(t, n1)
        r2 = add_wrap(r1, n2)
        r3 = add_wrap(r2, n3)
        r4 = add_wrap(r3, n4)
        r5 = add_wrap(r4, n5)
        r6 = add_wrap(r5, n1)
        r7 = sub_wrap(r6, n1)
        r8 = add_wrap(r7, n2)
        r9 = sub_wrap(r8, n2)
        store(:dst, r9)
      end

      # Nothing to gain: 2x - y is already two operations.
      SIMD::Kernel::Compiler.compile_family :fold_minimal_{{tag.id}}{{suffix.id}},
        params: {dst: {{slice.id}}, input: {{slice.id}}, src_other: {{slice.id}}}, element_type: {{type}}, fold_linear: {{fold}} do
        x = load(:input)
        y = load(:src_other)
        d = add_wrap(x, x)
        r = sub_wrap(d, y)
        store(:dst, r)
      end
    {% end %}
  {% end %}

  # Int16 dot_widen with 13 live vectors: the sign-fix fallback when not
  # folded, the bias lowering when folded.
  {% for fold in [true, false] %}
    SIMD::Kernel::Compiler.compile_family :fold_chain_dot_i16{{(fold ? "" : "_plain").id}},
      params: {input: Slice(Int16), src_other: Slice(Int16)}, element_type: Int16, fold_linear: {{fold}} do
      x = load(:input)
      y = load(:src_other)
      {% for i in 1..13 %}
        v{{i}} = {{ (i % 2 == 0 ? "add_wrap" : "sub_wrap").id }}({{ (i == 1 ? "x" : "v#{i - 1}").id }}, {{ (i % 3 == 0 ? "x" : "y").id }})
      {% end %}
      {% for i in 1..13 %}
        w{{i}} = add_wrap({{ (i == 1 ? "v13" : "w#{i - 1}").id }}, v{{i}})
      {% end %}
      dot_widen(w13, v1)
    end
  {% end %}
end

private FOLD_BACKENDS = {SIMD::Backend::Scalar, SIMD::Backend::SSE2, SIMD::Backend::AVX2, SIMD::Backend::Auto}
private FOLD_LENGTHS  = (0..70).to_a + [127, 128, 129, 255, 256, 257, 1023, 1025, 4097, 65_537]

private def fold_backends
  FOLD_BACKENDS.reject { |b| b != SIMD::Backend::Scalar && b != SIMD::Backend::Auto && !SIMD::CPU.supported?(b) }
end

private def fold_value(type : T.class, i : Int32, salt : Int64) : T forall T
  bits = (i.to_i64 &* 0x9e3779b97f4a7c15_u64.to_i64! &+ salt) ^ (i.to_i64 << 29)
  {% begin %}
    {% if T == UInt8 %}bits.to_u8!
    {% elsif T == UInt16 %}bits.to_u16!
    {% elsif T == Int16 %}bits.to_i16!
    {% elsif T == UInt32 %}bits.to_u32!
    {% else %}bits.to_i32!{% end %}
  {% end %}
end

private def fold_inputs(type : T.class, n : Int32) forall T
  {
    {Slice(T).new(n) { |i| fold_value(T, i, 0x4242_i64) }, Slice(T).new(n) { |i| fold_value(T, i, -0x5f_i64) }},
    {Slice(T).new(n, T::MAX), Slice(T).new(n, T::MIN)},
    {Slice(T).new(n, T::MIN), Slice(T).new(n) { |i| i.even? ? T::MAX : T::MIN }},
    {Slice(T).new(n) { |i| T.new(i % 3) }, Slice(T).new(n) { |i| i.odd? ? T::MAX : T.new(1) }},
  }
end

# The K-vector chain evaluated as authored: {w_K, v_1}.
private def fold_chain(a : T, b : T, k : Int32) : {T, T} forall T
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

private def fold_widen(values : Enumerable(T)) forall T
  total = 0_i128
  values.each { |v| total += v.to_i128 }
  {% if T == Int16 || T == Int32 %}
    total.to_i64
  {% else %}
    total.to_u64
  {% end %}
end

# 2^(bits-1) * a in wrapping arithmetic, by the same doublings as the graph.
private def fold_half(a : T) : T forall T
  d = a &+ a
  (sizeof(T) * 8 - 2).times { d = d &+ d }
  d
end

private def fold_slice_for(type : T.class, n : Int32) forall T
  {% if T == UInt8 %}Bytes.new(n){% else %}Slice(T).new(n){% end %}
end

macro fold_store_case(kernel, type, &expected)
  FOLD_LENGTHS.each do |n|
    fold_inputs({{type}}, n).each do |x, y|
      want = Slice({{type}}).new(n) { |i| a = x[i]; b = y[i]; {{expected.body}} }
      fold_backends.each do |backend|
        {% for variant in ["", "_plain"] %}
          dst = fold_slice_for({{type}}, n)
          dst.fill({{type}}.new(7))
          SIMD::X86::Family::Generated.{{kernel.id}}{{variant.id}}(dst, x, y, backend: backend)
          dst.to_a.should eq(want.to_a)
        {% end %}
      end
    end
  end
end

{% for spec in [{UInt8, "u8"}, {UInt16, "u16"}, {Int16, "i16"}, {UInt32, "u32"}, {Int32, "i32"}] %}
  {% type = spec[0] %}
  {% tag = spec[1] %}
  describe "linear fold, #{{{type.stringify}}}" do
    it "stores the 12-vector chain exactly" do
      fold_store_case(fold_chain_store_{{tag.id}}, {{type}}) { fold_chain(a, b, 12)[0] }
    end

    it "sums the 14-vector chain exactly" do
      FOLD_LENGTHS.each do |n|
        fold_inputs({{type}}, n).each do |x, y|
          want = fold_widen((0...n).map { |i| fold_chain(x[i], y[i], 14)[0] })
          fold_backends.each do |backend|
            SIMD::X86::Family::Generated.fold_chain_sum_{{tag.id}}(x, y, backend: backend).should eq(want)
            SIMD::X86::Family::Generated.fold_chain_sum_{{tag.id}}_plain(x, y, backend: backend).should eq(want)
          end
        end
      end
    end

    it "rebuilds a zero combination, a negative-only one and coefficient 3" do
      fold_store_case(fold_zero_{{tag.id}}, {{type}}) { (a &+ b) &- (b &+ a) }
      fold_store_case(fold_negative_{{tag.id}}, {{type}}) { {{type}}.zero &- a }
      fold_store_case(fold_triple_{{tag.id}}, {{type}}) { a &+ a &+ a }
    end

    it "handles the coefficient 2^(bits-1) reached either way" do
      fold_store_case(fold_half_{{tag.id}}, {{type}}) { fold_half(a) }
      fold_store_case(fold_half_negated_{{tag.id}}, {{type}}) { {{type}}.zero &- fold_half(a) }
    end

    it "keeps shared values, a store and a terminal consistent" do
      FOLD_LENGTHS.each do |n|
        fold_inputs({{type}}, n).each do |x, y|
          stored = (0...n).map { |i| x[i] &+ x[i] }
          summed = fold_widen((0...n).map { |i| x[i] &+ y[i] })
          fold_backends.each do |backend|
            {% for variant in ["", "_plain"] %}
              dst = fold_slice_for({{type}}, n)
              SIMD::X86::Family::Generated.fold_shared_{{tag.id}}{{variant.id}}(dst, x, y, backend: backend).should eq(summed)
              dst.to_a.should eq(stored)
            {% end %}
          end
        end
      end
    end

    it "keeps opposite differences apart" do
      FOLD_LENGTHS.each do |n|
        fold_inputs({{type}}, n).each do |x, y|
          stored = (0...n).map { |i| x[i] &- y[i] }
          summed = fold_widen((0...n).map { |i| y[i] &- x[i] })
          fold_backends.each do |backend|
            {% for variant in ["", "_plain"] %}
              dst = fold_slice_for({{type}}, n)
              SIMD::X86::Family::Generated.fold_opposite_{{tag.id}}{{variant.id}}(dst, x, y, backend: backend).should eq(summed)
              dst.to_a.should eq(stored)
            {% end %}
          end
        end
      end
    end

    it "is exact where the peak-live guard keeps the authored graph" do
      fold_store_case(fold_peak_{{tag.id}}, {{type}}) do
        s = a &+ b
        n1 = ~s
        n2 = n1 & s
        n3 = n1 | s
        n4 = n2 < s ? n2 : s
        n5 = n3 > s ? n3 : s
        (s &+ s) &+ n1 &+ n2 &+ n3 &+ n4 &+ n5
      end
    end

    it "folds around a non-linear operation and leaves minimal graphs alone" do
      fold_store_case(fold_around_max_{{tag.id}}, {{type}}) { t = a &+ a; t > b ? t : b }
      fold_store_case(fold_minimal_{{tag.id}}, {{type}}) { (a &+ a) &- b }
    end
  end
{% end %}

describe "linear fold, Int16 dot_widen with 13 live vectors" do
  it "matches the oracle folded and unfolded" do
    FOLD_LENGTHS.each do |n|
      fold_inputs(Int16, n).each do |x, y|
        total = 0_i128
        n.times do |i|
          w, v1 = fold_chain(x[i], y[i], 13)
          total += w.to_i128 * v1.to_i128
        end
        fold_backends.each do |backend|
          SIMD::X86::Family::Generated.fold_chain_dot_i16(x, y, backend: backend).should eq(total.to_i64)
          SIMD::X86::Family::Generated.fold_chain_dot_i16_plain(x, y, backend: backend).should eq(total.to_i64)
        end
      end
    end
  end
end
