require "./spec-helper"
require "../src/SIMD/compiler"

# Generated min/max scalar terminals. Every expected value comes from an
# independent Array#min/#max (or explicit literal) oracle, never from a
# generated method.
module SIMD::X86::Family::Generated
  {% for spec in [{UInt8, "u8"}, {UInt16, "u16"}, {Int16, "i16"}, {UInt32, "u32"}, {Int32, "i32"}] %}
    {% type = spec[0] %}
    {% tag = spec[1] %}
    {% slice = type.stringify == "UInt8" ? "Bytes" : "Slice(#{type})" %}
    SIMD::Kernel::Compiler.compile_family :extremum_min_{{tag.id}},
      params: {input: {{slice.id}}}, element_type: {{type}} do
      values = load(:input)
      min_reduce(values)
    end

    SIMD::Kernel::Compiler.compile_family :extremum_max_{{tag.id}},
      params: {input: {{slice.id}}}, element_type: {{type}} do
      values = load(:input)
      max_reduce(values)
    end

    # One ordered store followed by an extremum of a derived vector.
    SIMD::Kernel::Compiler.compile_family :extremum_store_add_max_{{tag.id}},
      params: {dst: {{slice.id}}, input: {{slice.id}}, src_other: {{slice.id}}}, element_type: {{type}} do
      x = load(:input)
      y = load(:src_other)
      total = add_wrap(x, y)
      store(:dst, total)
      max_reduce(total)
    end

    SIMD::Kernel::Compiler.compile_family :extremum_sub_min_{{tag.id}},
      params: {input: {{slice.id}}, src_other: {{slice.id}}}, element_type: {{type}} do
      x = load(:input)
      y = load(:src_other)
      difference = sub_wrap(x, y)
      min_reduce(difference)
    end

    # The extremum loop keeps up to four independent accumulators in
    # registers the graph body leaves free. These graphs hold 8, 10 and 12
    # derived vectors live, which leaves room for 4, 4 and 2 accumulators on
    # AVX2; on SSE2 for 4, 4 and 2 (UInt8, Int16), 4, 2 and 1 (UInt16, Int32)
    # or 4, 1 and 1 (UInt32), so all three loop shapes are exercised.
    {% for k in [8, 10, 12] %}
      SIMD::Kernel::Compiler.compile_family :extremum_pressure{{k}}_min_{{tag.id}},
        params: {input: {{slice.id}}, src_other: {{slice.id}}}, element_type: {{type}}, fold_linear: false do
        x = load(:input)
        y = load(:src_other)
        {% for i in 1..k %}
          v{{i}} = {{ (i % 2 == 0 ? "add_wrap" : "sub_wrap").id }}({{ (i == 1 ? "x" : "v#{i - 1}").id }}, {{ (i % 3 == 0 ? "x" : "y").id }})
        {% end %}
        {% for i in 1..k %}
          w{{i}} = add_wrap({{ (i == 1 ? "v#{k}" : "w#{i - 1}").id }}, v{{i}})
        {% end %}
        min_reduce(w{{k}})
      end
    {% end %}
  {% end %}
end

private EXTREMUM_BACKENDS = {SIMD::Backend::Scalar, SIMD::Backend::SSE2, SIMD::Backend::AVX2, SIMD::Backend::Auto}
private EXTREMUM_LENGTHS  = [1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 1023, 1025]

private def extremum_backends
  EXTREMUM_BACKENDS.reject { |b| b != SIMD::Backend::Scalar && b != SIMD::Backend::Auto && !SIMD::CPU.supported?(b) }
end

private def extremum_value(type : T.class, i : Int32, salt : Int64) : T forall T
  bits = (i.to_i64 &* 0x9e3779b97f4a7c15_u64.to_i64! &+ salt) ^ (i.to_i64 << 29)
  {% begin %}
    {% if T == UInt8 %}bits.to_u8!
    {% elsif T == UInt16 %}bits.to_u16!
    {% elsif T == Int16 %}bits.to_i16!
    {% elsif T == UInt32 %}bits.to_u32!
    {% else %}bits.to_i32!{% end %}
  {% end %}
end

{% for spec in [{UInt8, "u8"}, {UInt16, "u16"}, {Int16, "i16"}, {UInt32, "u32"}, {Int32, "i32"}] %}
  {% type = spec[0] %}
  {% tag = spec[1] %}
  describe "#{{{type.stringify}}} generated min/max reduction" do
    it "returns nil for empty input on every backend" do
      empty = Slice({{type}}).new(0)
      extremum_backends.each do |backend|
        SIMD::X86::Family::Generated.extremum_min_{{tag.id}}(empty, backend: backend).should be_nil
        SIMD::X86::Family::Generated.extremum_max_{{tag.id}}(empty, backend: backend).should be_nil
        SIMD::X86::Family::Generated.extremum_sub_min_{{tag.id}}(empty, empty, backend: backend).should be_nil
        SIMD::X86::Family::Generated.extremum_store_add_max_{{tag.id}}(Slice({{type}}).new(0), empty, empty, backend: backend).should be_nil
      end
    end

    it "matches an independent oracle over vector boundaries and offsets" do
      EXTREMUM_LENGTHS.each do |n|
        storage = Slice({{type}}).new(n + 3) { |i| extremum_value({{type}}, i, 0x1234_i64) }
        {0, 1, 3}.each do |offset|
          view = storage[offset, n]
          array = view.to_a
          extremum_backends.each do |backend|
            SIMD::X86::Family::Generated.extremum_min_{{tag.id}}(view, backend: backend).should eq(array.min)
            SIMD::X86::Family::Generated.extremum_max_{{tag.id}}(view, backend: backend).should eq(array.max)
          end
        end
      end
    end

    it "finds a unique extremum in every lane and tail position" do
      {33, 70}.each do |n|
        n.times do |position|
          low = Slice({{type}}).new(n, {{type}}::MAX)
          low[position] = {{type}}::MIN
          high = Slice({{type}}).new(n, {{type}}::MIN)
          high[position] = {{type}}::MAX
          # A near-extreme unique value catches identity or bias mistakes.
          near = Slice({{type}}).new(n) { |i| i == position ? {{type}}::MIN &+ 1 : {{type}}::MAX &- 1 }
          extremum_backends.each do |backend|
            SIMD::X86::Family::Generated.extremum_min_{{tag.id}}(low, backend: backend).should eq({{type}}::MIN)
            SIMD::X86::Family::Generated.extremum_max_{{tag.id}}(high, backend: backend).should eq({{type}}::MAX)
            SIMD::X86::Family::Generated.extremum_min_{{tag.id}}(near, backend: backend).should eq({{type}}::MIN &+ 1)
            SIMD::X86::Family::Generated.extremum_max_{{tag.id}}(near, backend: backend).should eq({{type}}::MAX &- 1)
          end
        end
      end
    end

    it "respects element signedness at the sign-bit boundary" do
      half = ({{type}}::MAX.to_i64 - {{type}}::MIN.to_i64 + 1) // 2
      # The two values on either side of the middle of the type's range:
      # -1/0 for signed types (sign bit set/clear), 0x7f../0x80.. for unsigned.
      below = ({{type}}::MIN.to_i64 + half - 1)
      above = ({{type}}::MIN.to_i64 + half)
      a = {{type}}.new(below)
      b = {{type}}.new(above)
      (1..40).each do |n|
        data = Slice({{type}}).new(n) { |i| i.even? ? a : b }
        array = data.to_a
        extremum_backends.each do |backend|
          SIMD::X86::Family::Generated.extremum_min_{{tag.id}}(data, backend: backend).should eq(array.min)
          SIMD::X86::Family::Generated.extremum_max_{{tag.id}}(data, backend: backend).should eq(array.max)
        end
      end
      # Unsigned zero/all-ones and signed MIN/MAX with a single element.
      extremum_backends.each do |backend|
        SIMD::X86::Family::Generated.extremum_min_{{tag.id}}(Slice({{type}}).new(1, {{type}}::MAX), backend: backend).should eq({{type}}::MAX)
        SIMD::X86::Family::Generated.extremum_max_{{tag.id}}(Slice({{type}}).new(1, {{type}}::MIN), backend: backend).should eq({{type}}::MIN)
        SIMD::X86::Family::Generated.extremum_min_{{tag.id}}(Slice({{type}}).new(65, {{type}}::MAX), backend: backend).should eq({{type}}::MAX)
        SIMD::X86::Family::Generated.extremum_max_{{tag.id}}(Slice({{type}}).new(65, {{type}}::MIN), backend: backend).should eq({{type}}::MIN)
      end
    end

    it "reduces the final derived vector after an ordered store" do
      EXTREMUM_LENGTHS.each do |n|
        x = Slice({{type}}).new(n) { |i| extremum_value({{type}}, i, 77_i64) }
        y = Slice({{type}}).new(n) { |i| extremum_value({{type}}, i, -991_i64) }
        sums = x.to_a.zip(y.to_a).map { |p, q| p &+ q }
        differences = x.to_a.zip(y.to_a).map { |p, q| p &- q }
        extremum_backends.each do |backend|
          dst = Slice({{type}}).new(n, {{type}}.zero)
          SIMD::X86::Family::Generated.extremum_store_add_max_{{tag.id}}(dst, x, y, backend: backend).should eq(sums.max)
          dst.to_a.should eq(sums)
          SIMD::X86::Family::Generated.extremum_sub_min_{{tag.id}}(x, y, backend: backend).should eq(differences.min)
        end
      end
    end

    it "finds a unique extremum in every unrolled accumulator stream" do
      # Two 4-way AVX2 unrolled iterations, three single-block remainder
      # iterations and a scalar tail (five unrolled plus two remainder on
      # SSE2), so the extremum lands in each accumulator, every remainder
      # block and the tail on every backend.
      n = (2 * 128 + 3 * 32) // sizeof({{type}}) + 3
      n.times do |position|
        low = Slice({{type}}).new(n, {{type}}::MAX &- 1)
        low[position] = {{type}}::MIN &+ 1
        high = Slice({{type}}).new(n, {{type}}::MIN &+ 1)
        high[position] = {{type}}::MAX &- 1
        extremum_backends.each do |backend|
          SIMD::X86::Family::Generated.extremum_min_{{tag.id}}(low, backend: backend).should eq({{type}}::MIN &+ 1)
          SIMD::X86::Family::Generated.extremum_max_{{tag.id}}(high, backend: backend).should eq({{type}}::MAX &- 1)
        end
      end
    end

    it "keeps 4, 2 and 1 accumulator loops correct under register pressure" do
      {% for k in [8, 10, 12] %}
        EXTREMUM_LENGTHS.each do |n|
          x = Slice({{type}}).new(n) { |i| extremum_value({{type}}, i, 5_i64) }
          y = Slice({{type}}).new(n) { |i| extremum_value({{type}}, i, -31_i64) }
          expected = (0...n).map do |i|
            a = x[i]
            b = y[i]
            v = [] of {{type}}
            {% for j in 1..k %}
              previous = {{ j == 1 ? "a".id : "v[-1]".id }}
              other = {{ (j % 3 == 0 ? "a" : "b").id }}
              v << {{ (j % 2 == 0 ? "(previous &+ other)" : "(previous &- other)").id }}
            {% end %}
            w = v[-1]
            v.each { |item| w = w &+ item }
            w
          end
          extremum_backends.each do |backend|
            SIMD::X86::Family::Generated.extremum_pressure{{k}}_min_{{tag.id}}(x, y, backend: backend).should eq(expected.min)
          end
        end
      {% end %}
    end

    it "permits an exact store alias and rejects unsafe buffers before writing" do
      x = Slice({{type}}).new(17) { |i| extremum_value({{type}}, i, 5_i64) }
      y = Slice({{type}}).new(17) { |i| extremum_value({{type}}, i, 9_i64) }
      oracle = x.to_a.zip(y.to_a).map { |p, q| p &+ q }
      SIMD::X86::Family::Generated.extremum_store_add_max_{{tag.id}}(x, x, y).should eq(oracle.max)
      x.to_a.should eq(oracle)
      short = Slice({{type}}).new(16, {{type}}.zero)
      expect_raises(ArgumentError, /length mismatch/) { SIMD::X86::Family::Generated.extremum_store_add_max_{{tag.id}}(short, x, y) }
      short.to_a.should eq(Array({{type}}).new(16, {{type}}.zero))
      expect_raises(ArgumentError, /length mismatch/) { SIMD::X86::Family::Generated.extremum_sub_min_{{tag.id}}(x, short) }
      readonly = Slice({{type}}).new(x.to_unsafe, x.size, read_only: true)
      expect_raises(ArgumentError, /read-only/) { SIMD::X86::Family::Generated.extremum_store_add_max_{{tag.id}}(readonly, x, y) }
    end
  end
{% end %}
