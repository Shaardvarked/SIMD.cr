require "./spec-helper"
require "../src/SIMD/compiler"
require "./support/register-poison"
require "./support/canary-buffers"

# Float32/Float64 graphs. Check Scalar, Auto and supported SSE2 and AVX2
# backends against an elementwise oracle. For reductions, B = 128 / sizeof(T)
# lanes (32 for Float32, 16 for Float64). Add element i to p[i % B], then
# fold p[j] += p[j + h] for j < h, halving h from B/2 through 1.
# Results must match bit for bit, treating any two NaNs as equal.
macro float_families(t, st, suffix)
  module SIMD::X86::Family::Generated
    SIMD::Kernel::Compiler.compile_family :float_sum_{{suffix.id}}, params: {input: {{st}}}, element_type: {{t}}, private_kernels: false do
      x = load(:input)
      sum_float(x)
    end

    SIMD::Kernel::Compiler.compile_family :float_dot_{{suffix.id}}, params: {input: {{st}}, src_b: {{st}}}, element_type: {{t}}, private_kernels: false do
      x = load(:input)
      dot_float(x, :src_b)
    end

    # Squared distance: one value used as both operands of the product.
    SIMD::Kernel::Compiler.compile_family :float_dist_{{suffix.id}}, params: {input: {{st}}, src_b: {{st}}}, element_type: {{t}} do
      x = load(:input)
      y = load(:src_b)
      d = sub_float(x, y)
      dot_float(d, d)
    end

    # sum((x*y - y*x) + (z - (x - y) * z) + z): x*y and y*x share one value,
    # sub_float keeps its operand order (also when only its second operand
    # dies there), and an unused product is dropped.
    SIMD::Kernel::Compiler.compile_family :float_mix_{{suffix.id}}, params: {input: {{st}}, src_b: {{st}}, src_c: {{st}}}, element_type: {{t}} do
      x = load(:input)
      y = load(:src_b)
      z = load(:src_c)
      unused = mul_float(z, z)
      p = mul_float(x, y)
      q = mul_float(y, x)
      zero = sub_float(p, q)
      d = sub_float(x, y)
      e = mul_float(d, z)
      r = sub_float(z, e)
      f = add_float(zero, r)
      g = add_float(f, z)
      sum_float(g)
    end

    # Nine sources each read twice, so ten values are live at once: SSE2
    # keeps its eight accumulators in memory, AVX2 its four in registers.
    SIMD::Kernel::Compiler.compile_family :float_wide_{{suffix.id}},
      params: {input: {{st}}, src_b: {{st}}, src_c: {{st}}, src_d: {{st}}, src_e: {{st}}, src_f: {{st}}, src_g: {{st}}, src_h: {{st}}, src_i: {{st}}},
      element_type: {{t}} do
      a = load(:input)
      b = load(:src_b)
      c = load(:src_c)
      d = load(:src_d)
      e = load(:src_e)
      f = load(:src_f)
      g = load(:src_g)
      h = load(:src_h)
      i = load(:src_i)
      s1 = add_float(a, b)
      s2 = add_float(s1, c)
      s3 = add_float(s2, d)
      s4 = add_float(s3, e)
      s5 = add_float(s4, f)
      s6 = add_float(s5, g)
      s7 = add_float(s6, h)
      s8 = add_float(s7, i)
      m1 = mul_float(s8, a)
      m2 = sub_float(m1, b)
      m3 = mul_float(m2, c)
      m4 = sub_float(d, m3)
      m5 = add_float(m4, e)
      m6 = mul_float(f, m5)
      m7 = sub_float(m6, g)
      m8 = add_float(h, m7)
      m9 = mul_float(m8, i)
      sum_float(m9)
    end

    SIMD::Kernel::Compiler.compile_family :float_store_{{suffix.id}}, params: {dst: {{st}}, input: {{st}}, src_b: {{st}}}, element_type: {{t}} do
      x = load(:input)
      y = load(:src_b)
      p = mul_float(x, y)
      s = add_float(p, x)
      d = sub_float(s, y)
      store(:dst, d)
    end
  end
end

float_families Float32, Slice(Float32), f32
float_families Float64, Slice(Float64), f64

module Test::Float
  BACKENDS = [SIMD::Backend::Scalar, SIMD::Backend::SSE2, SIMD::Backend::AVX2, SIMD::Backend::Auto]
  LENGTHS  = (0..70).to_a + [127, 128, 129, 255, 256, 257, 1023, 1025, 4097]

  def self.supported(backends)
    backends.select { |b| b.auto? || SIMD::CPU.supported?(b) }
  end

  def self.canonical(values : Array(T)) : T forall T
    lanes = 128 // sizeof(T)
    p = Array(T).new(lanes, T.zero)
    values.each_with_index { |v, i| p[i % lanes] = p[i % lanes] + v }
    h = lanes // 2
    while h > 0
      h.times { |j| p[j] = p[j] + p[j + h] }
      h //= 2
    end
    p[0]
  end

  # Random values, values of every magnitude, subnormals, signed zeros,
  # infinities and NaN, and large values that cancel.
  def self.inputs(t : T.class, n : Int32, kind : Int32, rng : Random) : Slice(T) forall T
    Slice(T).new(n) do |i|
      case kind
      when 0 then T.new(rng.rand(-1.0..1.0))
      when 1 then T.new(rng.rand(-1.0..1.0) * 10.0 ** rng.rand(-30..30))
      when 2
        r = rng.rand(12)
        r == 0 ? T::INFINITY : (r == 1 ? -T::INFINITY : (r == 2 ? T::NAN : (r == 3 ? T.new(-0.0) : (r == 4 ? T::MIN_SUBNORMAL * rng.rand(1..9) : T.new(rng.rand(-4.0..4.0))))))
      when 3 then T.new(i.even? ? 1.0e8 : -1.0e8) + T.new(rng.rand(-1.0..1.0))
      when 4 then T.new(-0.0)
      else        T::MIN_SUBNORMAL * T.new(rng.rand(-3..3))
      end
    end
  end
end

macro float_checks(t, suffix)
  describe "{{t}} generated float graphs" do
    g = SIMD::X86::Family::Generated
    rng = Random.new(4400 + {{t == Float32 ? 32 : 64}})

    it "sums and dot products match the canonical order across the tested backends" do
      Test::Float::LENGTHS.each do |n|
        6.times do |kind|
          a = Test::Float.inputs({{t}}, n, kind, rng)
          b = Test::Float.inputs({{t}}, n, (kind + 1) % 6, rng)
          sum = Test::Float.canonical(a.to_a)
          dot = Test::Float.canonical(a.to_a.zip(b.to_a).map { |x, y| x * y })
          dist = Test::Float.canonical(a.to_a.zip(b.to_a).map { |x, y| (x - y) * (x - y) })
          Test::Float.supported(Test::Float::BACKENDS).each do |backend|
            Test::Support.same_bits?(g.float_sum_{{suffix.id}}(a, backend: backend), sum).should be_true, "sum #{backend} n=#{n} kind=#{kind}"
            Test::Support.same_bits?(g.float_dot_{{suffix.id}}(a, b, backend: backend), dot).should be_true, "dot #{backend} n=#{n} kind=#{kind}"
            Test::Support.same_bits?(g.float_dist_{{suffix.id}}(a, b, backend: backend), dist).should be_true, "dist #{backend} n=#{n} kind=#{kind}"
          end
        end
      end
    end

    it "keeps operand order, shared products and long graphs exact" do
      (Test::Float::LENGTHS + [65537]).each do |n|
        [0, 1, 3].each do |kind|
          x = Test::Float.inputs({{t}}, n, kind, rng)
          y = Test::Float.inputs({{t}}, n, kind, rng)
          z = Test::Float.inputs({{t}}, n, kind, rng)
          extra = Array.new(6) { Test::Float.inputs({{t}}, n, kind, rng) }
          mix = Test::Float.canonical((0...n).map { |i| a, b, c = x[i], y[i], z[i]; ((a * b - b * a) + (c - (a - b) * c)) + c })
          wide = Test::Float.canonical((0...n).map do |i|
            a, b, c, d, e, f, gg, h, ii = x[i], y[i], z[i], extra[0][i], extra[1][i], extra[2][i], extra[3][i], extra[4][i], extra[5][i]
            s8 = ((((((((a + b) + c) + d) + e) + f) + gg) + h) + ii)
            m4 = d - ((s8 * a) - b) * c
            m7 = f * (m4 + e) - gg
            (h + m7) * ii
          end)
          Test::Float.supported(Test::Float::BACKENDS).each do |backend|
            Test::Support.same_bits?(g.float_mix_{{suffix.id}}(x, y, z, backend: backend), mix).should be_true, "mix #{backend} n=#{n}"
            got = g.float_wide_{{suffix.id}}(x, y, z, extra[0], extra[1], extra[2], extra[3], extra[4], extra[5], backend: backend)
            Test::Support.same_bits?(got, wide).should be_true, "wide #{backend} n=#{n}"
          end
        end
      end
    end

    it "stores elementwise results exactly" do
      Test::Float::LENGTHS.each do |n|
        [0, 1, 2].each do |kind|
          x = Test::Float.inputs({{t}}, n, kind, rng)
          y = Test::Float.inputs({{t}}, n, kind + 1, rng)
          want = (0...n).map { |i| (x[i] * y[i] + x[i]) - y[i] }
          Test::Float.supported(Test::Float::BACKENDS).each do |backend|
            dst = Slice({{t}}).new(n, {{t}}.new(7))
            g.float_store_{{suffix.id}}(dst, x, y, backend: backend).should be_nil
            n.times { |i| Test::Support.same_bits?(dst[i], want[i]).should be_true, "store #{backend} n=#{n} i=#{i}" }
          end
          # In place: the destination is the first source.
          Test::Float.supported(Test::Float::BACKENDS).each do |backend|
            same = x.dup
            g.float_store_{{suffix.id}}(same, same, y, backend: backend)
            n.times { |i| Test::Support.same_bits?(same[i], want[i]).should be_true, "in-place #{backend} n=#{n} i=#{i}" }
          end
        end
      end
    end

    it "matches SIMD.sum bit for bit, treating any two NaNs as equal" do
      Test::Float::LENGTHS.each do |n|
        6.times do |kind|
          a = Test::Float.inputs({{t}}, n, kind, rng)
          Test::Support.same_bits?(g.float_sum_{{suffix.id}}(a), SIMD.sum(a)).should be_true, "n=#{n} kind=#{kind}"
        end
      end
    end

    it "sums empty input to positive zero and rejects mismatched buffers" do
      empty = Slice({{t}}).new(0)
      Test::Float.supported(Test::Float::BACKENDS).each do |backend|
        r = g.float_sum_{{suffix.id}}(empty, backend: backend)
        Test::Support.same_bits?(r, {{t}}.zero).should be_true
      end
      a = Slice({{t}}).new(40, {{t}}.new(1))
      expect_raises(ArgumentError, /source length mismatch/) { g.float_dot_{{suffix.id}}(a, a[0, 39]) }
      expect_raises(ArgumentError, /destination length mismatch/) { g.float_store_{{suffix.id}}(a[0, 39], a, a) }
      expect_raises(ArgumentError, /partial overlap/) { g.float_store_{{suffix.id}}(a[1, 39], a[0, 39], a[0, 39]) }
    end

    {% if flag?(:x86_64) %}
      it "starts from zeroed accumulators whatever the vector registers hold" do
        a = Test::Float.inputs({{t}}, 1000, 0, rng)
        b = Test::Float.inputs({{t}}, 1000, 0, rng)
        sum = Test::Float.canonical(a.to_a)
        dot = Test::Float.canonical(a.to_a.zip(b.to_a).map { |x, y| x * y })
        Test::Support.poison_xmm
        Test::Support.same_bits?(g.float_sum_{{suffix.id}}_sse2(a), sum).should be_true
        Test::Support.poison_xmm
        Test::Support.same_bits?(g.float_dot_{{suffix.id}}_sse2(a, b), dot).should be_true
        if SIMD::CPU.supported?(SIMD::Backend::AVX2)
          Test::Support.poison_xmm
          Test::Support.same_bits?(g.float_sum_{{suffix.id}}_avx2(a), sum).should be_true
          Test::Support.poison_xmm
          Test::Support.same_bits?(g.float_dot_{{suffix.id}}_avx2(a, b), dot).should be_true
        end
      end
    {% end %}

    it "is more accurate than the left-to-right sum on a long series" do
      n = 1 << 20
      a = Slice({{t}}).new(n) { |i| {{t}}.new(0.1) }
      exact = n.to_f64 * {{t}}.new(0.1).to_f64
      naive = {{t}}.zero
      a.each { |v| naive += v }
      blocked = g.float_sum_{{suffix.id}}(a)
      (blocked.to_f64 - exact).abs.should be <= (naive.to_f64 - exact).abs
    end
  end
end

float_checks Float32, f32
float_checks Float64, f64

describe "float family dispatch" do
  it "compiles scalar, SSE2 and AVX2 kernels for a float sum, and no SSE4.1 kernel" do
    g = SIMD::X86::Family::Generated
    g.responds_to?(:float_sum_f32_scalar).should be_true
    {% if flag?(:x86_64) %}
      g.responds_to?(:float_sum_f32_sse2).should be_true
      g.responds_to?(:float_sum_f32_avx2).should be_true
      g.responds_to?(:float_sum_f32_sse41).should be_false
    {% end %}
  end
end
