require "./spec-helper"
require "../src/SIMD/compiler"
require "./support/register-poison"

# AVX-512 integer kernels allocate zmm0-zmm31. Each graph here keeps
# about twenty vectors live (18 chained add/sub values, then 18 more adds),
# more than the 16 registers of SSE2 and AVX2, so it compiles only for
# :avx512 and must use zmm16 and up. Widening and wrapping sums, min or
# max, dot (8- and 16-bit), count and store terminals over UInt8, UInt16,
# Int16, UInt32 and Int32, lengths across the masked tail, offsets 0 and 1
# into buffers whose elements past the end would change the result, each
# kernel run after zmm0-zmm31 and k1-k7 are set to all-ones. A store must
# leave the bytes past the end of its destination untouched.
module Test::Registers::Kernels
  macro g(name, type, terminal, tail = true)
    {% slice = type.stringify == "UInt8" ? "Bytes" : "Slice(#{type})" %}
    {% params = (terminal == :store ? "{dst: #{slice.id}, " : "{") + "input: #{slice.id}, src_b: #{slice.id}}" %}
    SIMD::Kernel::Compiler.compile {{name}}, :avx512, masked_tail: {{tail}}, fold_linear: false, element_type: {{type}},
      params: {{params.id}} do
      x = load(:input)
      y = load(:src_b)
      {% for i in 1..18 %}
        v{{i}} = {{ (i % 2 == 0 ? "add_wrap" : "sub_wrap").id }}({{ (i == 1 ? "x" : "v#{i - 1}").id }}, {{ (i % 3 == 0 ? "x" : "y").id }})
      {% end %}
      {% for i in 1..18 %}
        w{{i}} = add_wrap({{ (i == 1 ? "v18" : "w#{i - 1}").id }}, v{{i}})
      {% end %}
      {% if terminal == :widen %}
        sum_widen(w18)
      {% elsif terminal == :wrap %}
        sum_wrap(w18)
      {% elsif terminal == :min %}
        min_reduce(w18)
      {% elsif terminal == :max %}
        max_reduce(w18)
      {% elsif terminal == :dot %}
        dot_widen(w18, v1)
      {% elsif terminal == :count %}
        m = {{(type.stringify.starts_with?("Int") ? "cmp_lt_signed" : "cmp_lt_unsigned").id}}(w18, x)
        count_match(m)
      {% else %}
        store(:dst, w18)
      {% end %}
    end
  end

  {% if flag?(:x86_64) %}
    {% for t in [{UInt8, "u8", [:widen, :wrap, :min, :dot, :count, :store]},
                 {UInt16, "u16", [:widen, :wrap, :max, :dot, :count, :store]},
                 {Int16, "i16", [:widen, :wrap, :min, :dot, :count, :store]},
                 {UInt32, "u32", [:widen, :wrap, :max, :count, :store]},
                 {Int32, "i32", [:widen, :wrap, :min, :count, :store]}] %}
    {% for term in t[2] %}
      g :regs_{{term.id}}_{{t[1].id}}, {{t[0]}}, {{term}}
    {% end %}
    g :regs_widen_{{t[1].id}}_n, {{t[0]}}, :widen, false
      g :regs_store_{{t[1].id}}_n, {{t[0]}}, :store, false
    {% end %}
  {% end %}
end

module Test::Registers
  PAD     = 40
  LENGTHS = (0..200).to_a + [255, 256, 257, 1023, 4097]

  # The graph's two per-element values, in the element's wrapping arithmetic.
  def self.values(a : T, b : T) : Tuple(T, T) forall T
    v = [] of T
    (1..18).each do |i|
      previous = i == 1 ? a : v[-1]
      other = i % 3 == 0 ? a : b
      v << (i % 2 == 0 ? (previous &+ other) : (previous &- other))
    end
    w = v[-1]
    v.each { |item| w = w &+ item }
    {w, v[0]}
  end

  # 0 random, 1 the type's maximum, 2 zero, 3 alternating maximum and minimum.
  def self.element(t : T.class, kind : Int32, i : Int32, rng : Random) : T forall T
    case kind
    when 0 then T.new!(rng.rand(UInt32::MAX.to_u64 + 1))
    when 1 then T::MAX
    when 2 then T.zero
    else        i.even? ? T::MAX : T::MIN
    end
  end

  # Views at offset off into buffers padded with the type's maximum.
  def self.views(t : T.class, n : Int32, kind : Int32, off : Int32, rng : Random) forall T
    a = Slice(T).new(off + n + PAD, T::MAX)
    b = Slice(T).new(off + n + PAD, T::MAX)
    n.times do |i|
      a[off + i] = element(T, kind, i, rng)
      b[off + i] = element(T, kind, i &* 7 &+ 3, rng)
    end
    {a[off, n], b[off, n]}
  end
end

{% if flag?(:x86_64) %}
{% for t in [{UInt8, "u8", UInt64, [:widen, :wrap, :min, :dot, :count, :store]},
             {UInt16, "u16", UInt64, [:widen, :wrap, :max, :dot, :count, :store]},
             {Int16, "i16", Int64, [:widen, :wrap, :min, :dot, :count, :store]},
             {UInt32, "u32", UInt64, [:widen, :wrap, :max, :count, :store]},
             {Int32, "i32", Int64, [:widen, :wrap, :min, :count, :store]}] %}
  {% type = t[0] %}{% tag = t[1] %}{% wide = t[2] %}
  describe "#{{{type.stringify}}} kernels beyond 16 registers" do
    it "matches the per-element oracle for every terminal, length and offset" do
      next unless SIMD::CPU.avx512?
      rng = Random.new(53)
      Test::Registers::LENGTHS.each do |n|
        4.times do |kind|
          {0, 1}.each do |off|
            a, b = Test::Registers.views({{type}}, n, kind, off, rng)
            pairs = (0...n).map { |i| Test::Registers.values(a[i], b[i]) }
            {% for term in t[3] %}
              {% if term == :store %}
                {% for suffix in ["", "_n"] %}
                  buffer = Slice({{type}}).new(n + Test::Registers::PAD) { |i| {{type}}.new!(i &* 37 &+ 11) }
                  before = buffer.dup
                  Test::Support.poison_zmm
                  Test::Registers::Kernels.regs_store_{{tag.id}}{{suffix.id}}(buffer[0, n], a, b)
                  n.times { |i| buffer[i].should eq(pairs[i][0]) }
                  (n...buffer.size).each { |i| buffer[i].should eq(before[i]) }
                {% end %}
              {% else %}
                {% if term == :widen %}
                  want = pairs.sum({{wide}}.zero) { |w, _| {{wide}}.new(w) }
                {% elsif term == :wrap %}
                  want = pairs.reduce({{type}}.zero) { |s, (w, _)| s &+ w }
                {% elsif term == :min %}
                  want = n == 0 ? nil : pairs.min_of { |w, _| w }
                {% elsif term == :max %}
                  want = n == 0 ? nil : pairs.max_of { |w, _| w }
                {% elsif term == :dot %}
                  want = pairs.sum({{wide}}.zero) { |w, v| {{wide}}.new(w) &* {{wide}}.new(v) }
                {% else %}
                  want = (0...n).count { |i| pairs[i][0] < a[i] }
                {% end %}
                Test::Support.poison_zmm
                Test::Registers::Kernels.regs_{{term.id}}_{{tag.id}}(a, b).should eq(want)
                {% if term == :widen %}
                  Test::Support.poison_zmm
                  Test::Registers::Kernels.regs_widen_{{tag.id}}_n(a, b).should eq(want)
                {% end %}
              {% end %}
            {% end %}
          end
        end
      end
    end
  end
{% end %}
{% end %}
