require "./spec-helper"
require "../src/SIMD/compiler"

# Generated widening dot product. Every expected value comes from an
# independent Int128 oracle (exact per-element products, wrapped to 64 bits
# once at the end), never from a generated method.
module SIMD::X86::Family::Generated
  {% for spec in [{UInt8, "u8"}, {UInt16, "u16"}, {Int16, "i16"}, {UInt32, "u32"}, {Int32, "i32"}] %}
    {% type = spec[0] %}
    {% tag = spec[1] %}
    {% slice = type.stringify == "UInt8" ? "Bytes" : "Slice(#{type})" %}
    SIMD::Kernel::Compiler.compile_family :dot_widen_dot_{{tag.id}},
      params: {input: {{slice.id}}, src_other: {{slice.id}}}, element_type: {{type}} do
      x = load(:input)
      y = load(:src_other)
      dot_widen(x, y)
    end

    # Both operands are the same register.
    SIMD::Kernel::Compiler.compile_family :dot_widen_square_{{tag.id}},
      params: {input: {{slice.id}}}, element_type: {{type}} do
      x = load(:input)
      dot_widen(x, x)
    end

    # One ordered store, then a dot product of a derived vector.
    SIMD::Kernel::Compiler.compile_family :dot_widen_store_dot_{{tag.id}},
      params: {dst: {{slice.id}}, input: {{slice.id}}, src_other: {{slice.id}}}, element_type: {{type}} do
      x = load(:input)
      y = load(:src_other)
      total = add_wrap(x, y)
      difference = sub_wrap(x, y)
      store(:dst, total)
      dot_widen(total, difference)
    end

    # Ten live derived vectors leave the accumulator, scratch and fold
    # registers only just enough room.
    SIMD::Kernel::Compiler.compile_family :dot_widen_pressure_dot_{{tag.id}},
      params: {input: {{slice.id}}, src_other: {{slice.id}}}, element_type: {{type}}, fold_linear: false do
      x = load(:input)
      y = load(:src_other)
      {% for i in 1..8 %}
        v{{i}} = {{ (i % 2 == 0 ? "add_wrap" : "sub_wrap").id }}({{ (i == 1 ? "x" : "v#{i - 1}").id }}, {{ (i % 3 == 0 ? "x" : "y").id }})
      {% end %}
      {% for i in 1..8 %}
        w{{i}} = add_wrap({{ (i == 1 ? "v8" : "w#{i - 1}").id }}, v{{i}})
      {% end %}
      dot_widen(w8, v1)
    end
  {% end %}
end

private DOT_WIDEN_LENGTHS = [1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 1023, 1025]

# Auto and every explicit backend this CPU accepts: the UInt8 dot runs its
# AVX512-VNNI, AVX-VNNI or DotProd kernel at every length under the explicit
# backend whose tier holds it (docs/PLAN.md D4).
private def dot_widen_backends
  [SIMD::Backend::Auto] + explicit_backends
end

private def dot_widen_value(type : T.class, i : Int32, salt : Int64) : T forall T
  bits = (i.to_i64 &* 0x9e3779b97f4a7c15_u64.to_i64! &+ salt) ^ (i.to_i64 << 29)
  {% begin %}
    {% if T == UInt8 %}bits.to_u8!
    {% elsif T == UInt16 %}bits.to_u16!
    {% elsif T == Int16 %}bits.to_i16!
    {% elsif T == UInt32 %}bits.to_u32!
    {% else %}bits.to_i32!{% end %}
  {% end %}
end

# Exact Int128 sum of exact products, wrapped to the 64-bit result type once.
private def dot_widen_oracle(x : Enumerable(T), y : Enumerable(T)) forall T
  total = 0_i128
  x.zip(y) { |a, b| total += a.to_i128 * b.to_i128 }
  {% if T == Int16 || T == Int32 %}
    total.to_i64!
  {% else %}
    total.to_u64!
  {% end %}
end

{% for spec in [{UInt8, "u8"}, {UInt16, "u16"}, {Int16, "i16"}, {UInt32, "u32"}, {Int32, "i32"}] %}
  {% type = spec[0] %}
  {% tag = spec[1] %}
  {% result = (type == Int16 || type == Int32) ? Int64 : UInt64 %}
  describe "#{{{type.stringify}}} generated dot_widen" do
    it "returns a zero of the widened type for empty input on every backend" do
      empty = Slice({{type}}).new(0)
      dot_widen_backends.each do |backend|
        got = SIMD::X86::Family::Generated.dot_widen_dot_{{tag.id}}(empty, empty, backend: backend)
        typeof(got).should eq({{result}})
        got.should eq({{result}}.zero)
        SIMD::X86::Family::Generated.dot_widen_square_{{tag.id}}(empty, backend: backend).should eq({{result}}.zero)
        SIMD::X86::Family::Generated.dot_widen_store_dot_{{tag.id}}(Slice({{type}}).new(0), empty, empty, backend: backend).should eq({{result}}.zero)
      end
    end

    it "matches an exact oracle over vector boundaries and offsets" do
      DOT_WIDEN_LENGTHS.each do |n|
        xs = Slice({{type}}).new(n + 3) { |i| dot_widen_value({{type}}, i, 0x1234_i64) }
        ys = Slice({{type}}).new(n + 3) { |i| dot_widen_value({{type}}, i, -0x777_i64) }
        {0, 1, 3}.each do |offset|
          x = xs[offset, n]
          y = ys[3 - offset, n]
          expected = dot_widen_oracle(x.to_a, y.to_a)
          square = dot_widen_oracle(x.to_a, x.to_a)
          dot_widen_backends.each do |backend|
            SIMD::X86::Family::Generated.dot_widen_dot_{{tag.id}}(x, y, backend: backend).should eq(expected)
            SIMD::X86::Family::Generated.dot_widen_square_{{tag.id}}(x, backend: backend).should eq(square)
          end
        end
      end
    end

    it "keeps every product exact at the type extremes" do
      corners = [{{type}}::MIN, {{type}}::MAX, {{type}}::MIN &+ 1, {{type}}::MAX &- 1, {{type}}.zero, {{type}}.new(1)]
      corners.each do |a|
        corners.each do |b|
          {1, 17, 64, 65, 129}.each do |n|
            x = Slice({{type}}).new(n, a)
            y = Slice({{type}}).new(n, b)
            expected = dot_widen_oracle(x.to_a, y.to_a)
            dot_widen_backends.each do |backend|
              SIMD::X86::Family::Generated.dot_widen_dot_{{tag.id}}(x, y, backend: backend).should eq(expected)
            end
          end
        end
      end
    end

    it "places an extreme product in every lane and tail position" do
      # Puts one MIN*MIN product (Int16: 2^30, beside a 1*MAX partner in its
      # pmaddwd pair) and the Int32 sign corrections in each lane of each
      # block and in the tail. The 2^31 pair sum is in the corner test above.
      {33, 70}.each do |n|
        n.times do |position|
          x = Slice({{type}}).new(n) { |i| i == position ? {{type}}::MIN : {{type}}.new(1) }
          y = Slice({{type}}).new(n) { |i| i == position ? {{type}}::MIN : {{type}}::MAX }
          mixed = Slice({{type}}).new(n) { |i| i == position ? {{type}}::MAX : {{type}}::MIN }
          dot_widen_backends.each do |backend|
            SIMD::X86::Family::Generated.dot_widen_dot_{{tag.id}}(x, y, backend: backend).should eq(dot_widen_oracle(x.to_a, y.to_a))
            SIMD::X86::Family::Generated.dot_widen_dot_{{tag.id}}(mixed, y, backend: backend).should eq(dot_widen_oracle(mixed.to_a, y.to_a))
            SIMD::X86::Family::Generated.dot_widen_square_{{tag.id}}(y, backend: backend).should eq(dot_widen_oracle(y.to_a, y.to_a))
          end
        end
      end
    end

    it "accumulates past 32 bits without losing the high half" do
      n = 100_003
      x = Slice({{type}}).new(n, {{type}}::MIN)
      y = Slice({{type}}).new(n) { |i| i.even? ? {{type}}::MIN : {{type}}::MAX }
      expected = dot_widen_oracle(x.to_a, y.to_a)
      square = dot_widen_oracle(x.to_a, x.to_a)
      dot_widen_backends.each do |backend|
        SIMD::X86::Family::Generated.dot_widen_dot_{{tag.id}}(x, y, backend: backend).should eq(expected)
        SIMD::X86::Family::Generated.dot_widen_square_{{tag.id}}(y, backend: backend).should eq(dot_widen_oracle(y.to_a, y.to_a))
        SIMD::X86::Family::Generated.dot_widen_square_{{tag.id}}(x, backend: backend).should eq(square)
      end
    end

    it "takes the dot product of derived vectors after an ordered store" do
      DOT_WIDEN_LENGTHS.each do |n|
        x = Slice({{type}}).new(n) { |i| dot_widen_value({{type}}, i, 77_i64) }
        y = Slice({{type}}).new(n) { |i| dot_widen_value({{type}}, i, -991_i64) }
        sums = x.to_a.zip(y.to_a).map { |p, q| p &+ q }
        differences = x.to_a.zip(y.to_a).map { |p, q| p &- q }
        dot_widen_backends.each do |backend|
          dst = Slice({{type}}).new(n, {{type}}.zero)
          SIMD::X86::Family::Generated.dot_widen_store_dot_{{tag.id}}(dst, x, y, backend: backend).should eq(dot_widen_oracle(sums, differences))
          dst.to_a.should eq(sums)
        end
      end
    end

    it "stays correct under register pressure" do
      DOT_WIDEN_LENGTHS.each do |n|
        x = Slice({{type}}).new(n) { |i| dot_widen_value({{type}}, i, 5_i64) }
        y = Slice({{type}}).new(n) { |i| dot_widen_value({{type}}, i, -31_i64) }
        lefts = [] of {{type}}
        rights = [] of {{type}}
        n.times do |i|
          a = x[i]
          b = y[i]
          v = [] of {{type}}
          {% for j in 1..8 %}
            previous = {{ j == 1 ? "a".id : "v[-1]".id }}
            other = {{ (j % 3 == 0 ? "a" : "b").id }}
            v << {{ (j % 2 == 0 ? "(previous &+ other)" : "(previous &- other)").id }}
          {% end %}
          w = v[-1]
          v.each { |item| w = w &+ item }
          lefts << w
          rights << v[0]
        end
        expected = dot_widen_oracle(lefts, rights)
        dot_widen_backends.each do |backend|
          SIMD::X86::Family::Generated.dot_widen_pressure_dot_{{tag.id}}(x, y, backend: backend).should eq(expected)
        end
      end
    end

    it "permits an exact store alias and rejects unsafe buffers before writing" do
      x = Slice({{type}}).new(17) { |i| dot_widen_value({{type}}, i, 5_i64) }
      y = Slice({{type}}).new(17) { |i| dot_widen_value({{type}}, i, 9_i64) }
      sums = x.to_a.zip(y.to_a).map { |p, q| p &+ q }
      differences = x.to_a.zip(y.to_a).map { |p, q| p &- q }
      SIMD::X86::Family::Generated.dot_widen_store_dot_{{tag.id}}(x, x, y).should eq(dot_widen_oracle(sums, differences))
      x.to_a.should eq(sums)
      short = Slice({{type}}).new(16, {{type}}.zero)
      expect_raises(ArgumentError, /length mismatch/) { SIMD::X86::Family::Generated.dot_widen_store_dot_{{tag.id}}(short, x, y) }
      short.to_a.should eq(Array({{type}}).new(16, {{type}}.zero))
      expect_raises(ArgumentError, /length mismatch/) { SIMD::X86::Family::Generated.dot_widen_dot_{{tag.id}}(x, short) }
      readonly = Slice({{type}}).new(x.to_unsafe, x.size, read_only: true)
      expect_raises(ArgumentError, /read-only/) { SIMD::X86::Family::Generated.dot_widen_store_dot_{{tag.id}}(readonly, x, y) }
    end
  end
{% end %}
