require "./spec-helper"
require "../src/SIMD/compiler"

# Int16 dot_widen: each pmaddwd pair sum is biased by 0x7FFF0000 to an
# unsigned dword, summed as whole qwords plus a high-dword accumulator, and
# the bias is removed once after the loop. Expected values come from an
# independent Int128 oracle, never from a generated method.
module SIMD::X86::Family::Generated
  SIMD::Kernel::Compiler.compile_family :dot_bias_dot_i16,
    params: {input: Slice(Int16), src_other: Slice(Int16)}, element_type: Int16 do
    x = load(:input)
    y = load(:src_other)
    dot_widen(x, y)
  end

  SIMD::Kernel::Compiler.compile_family :dot_bias_square_i16,
    params: {input: Slice(Int16)}, element_type: Int16 do
    x = load(:input)
    dot_widen(x, x)
  end

  # K live derived vectors: the bias lowering at K = 10, the dot_widen sign-fix
  # fallback at K = 12 and 14. Since
  # the exact register-pressure estimate, K = 12 takes the bias lowering too.
  {% for k in [10, 12, 14] %}
    SIMD::Kernel::Compiler.compile_family :dot_bias_p{{k}}_dot_i16,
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

private DOT_BIAS_BACKENDS = {SIMD::Backend::Scalar, SIMD::Backend::SSE2, SIMD::Backend::AVX2, SIMD::Backend::Auto}
private DOT_BIAS_LENGTHS  = (0..300).to_a + [383, 384, 385, 511, 512, 513, 1023, 1024, 1025, 4095, 4096, 4097]

private def dot_bias_backends
  DOT_BIAS_BACKENDS.reject { |b| b != SIMD::Backend::Scalar && b != SIMD::Backend::Auto && !SIMD::CPU.supported?(b) }
end

private def dot_bias_value(i : Int32, salt : Int64) : Int16
  ((i.to_i64 &* 0x9e3779b97f4a7c15_u64.to_i64! &+ salt) ^ (i.to_i64 << 29)).to_i16!
end

private def dot_bias_oracle(x : Enumerable(Int16), y : Enumerable(Int16)) : Int64
  total = 0_i128
  x.zip(y) { |a, b| total += a.to_i128 * b.to_i128 }
  total.to_i64
end

private def dot_bias_check(x : Slice(Int16), y : Slice(Int16))
  expected = dot_bias_oracle(x.to_a, y.to_a)
  square = dot_bias_oracle(x.to_a, x.to_a)
  dot_bias_backends.each do |backend|
    SIMD::X86::Family::Generated.dot_bias_dot_i16(x, y, backend: backend).should eq(expected)
    SIMD::X86::Family::Generated.dot_bias_square_i16(x, backend: backend).should eq(square)
  end
end

# Per-element vectors of the K-vector pressure graph, in wrapping Int16.
private def dot_bias_pressure_pair(a : Int16, b : Int16, k : Int32) : {Int16, Int16}
  v = [] of Int16
  (1..k).each do |i|
    previous = i == 1 ? a : v[-1]
    other = i % 3 == 0 ? a : b
    v << (i % 2 == 0 ? (previous &+ other) : (previous &- other))
  end
  w = v[-1]
  v.each { |item| w = w &+ item }
  {w, v[0]}
end

describe "Int16 dot_widen with biased pair sums" do
  it "returns Int64 zero for empty input on every backend" do
    empty = Slice(Int16).new(0)
    dot_bias_backends.each do |backend|
      got = SIMD::X86::Family::Generated.dot_bias_dot_i16(empty, empty, backend: backend)
      typeof(got).should eq(Int64)
      got.should eq(0_i64)
      SIMD::X86::Family::Generated.dot_bias_square_i16(empty, backend: backend).should eq(0_i64)
    end
  end

  it "matches the oracle at every length to 300, larger boundaries and three offsets" do
    DOT_BIAS_LENGTHS.each do |n|
      xs = Slice(Int16).new(n + 3) { |i| dot_bias_value(i, 0x3901_i64) }
      ys = Slice(Int16).new(n + 3) { |i| dot_bias_value(i, -0x2b7_i64) }
      {0, 1, 3}.each do |offset|
        dot_bias_check(xs[offset, n], ys[3 - offset, n])
      end
    end
  end

  it "is exact for the largest and smallest pair sums over long runs" do
    # MIN * MIN pairs sum to 2^31 (the pmaddwd wrap) and bias to 0xFFFF0000;
    # MIN * MAX pairs are the smallest sum and bias to 0. Runs this long carry
    # every 64-bit lane past 2^32 many times.
    {65_536, 100_003}.each do |n|
      {
        {Int16::MIN, Int16::MIN}, {Int16::MIN, Int16::MAX}, {Int16::MAX, Int16::MAX},
        {Int16::MAX, Int16::MIN}, {Int16::MIN, 0_i16}, {-1_i16, -1_i16},
      }.each do |a, b|
        dot_bias_check(Slice(Int16).new(n, a), Slice(Int16).new(n, b))
      end
      alternating = Slice(Int16).new(n) { |i| i.even? ? Int16::MIN : Int16::MAX }
      dot_bias_check(alternating, alternating)
      pairs = Slice(Int16).new(n) { |i| (i // 2).even? ? Int16::MIN : Int16::MAX }
      dot_bias_check(pairs, Slice(Int16).new(n, Int16::MIN))
    end
  end

  it "places a 2^31 pair sum in every lane and tail position" do
    {300, 301}.each do |n|
      n.times do |position|
        x = Slice(Int16).new(n) { |i| i == position ? Int16::MIN : dot_bias_value(i, 7_i64) }
        y = Slice(Int16).new(n) { |i| i == position ? Int16::MIN : dot_bias_value(i, 11_i64) }
        dot_bias_check(x, y)
        mixed = Slice(Int16).new(n) { |i| (i | 1) == (position | 1) ? Int16::MIN : Int16::MAX }
        dot_bias_check(mixed, mixed)
      end
    end
  end

  it "stays correct with 10, 12 and 14 live vectors (bias lowering, then the sign-fix fallback)" do
    [1, 15, 16, 17, 31, 63, 64, 65, 255, 257, 1025, 65_537].each do |n|
      {
        {Slice(Int16).new(n) { |i| dot_bias_value(i, 5_i64) }, Slice(Int16).new(n) { |i| dot_bias_value(i, -31_i64) }},
        {Slice(Int16).new(n, Int16::MIN), Slice(Int16).new(n, Int16::MAX)},
      }.each do |x, y|
        {% for k in [10, 12, 14] %}
          pairs = (0...n).map { |i| dot_bias_pressure_pair(x[i], y[i], {{k}}) }
          expected = dot_bias_oracle(pairs.map(&.[0]), pairs.map(&.[1]))
          dot_bias_backends.each do |backend|
            SIMD::X86::Family::Generated.dot_bias_p{{k}}_dot_i16(x, y, backend: backend).should eq(expected)
          end
        {% end %}
      end
    end
  end
end
