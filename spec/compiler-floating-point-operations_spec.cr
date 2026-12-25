require "./spec-helper"
require "../src/SIMD/compiler"
require "./support/register-poison"
require "./support/canary-buffers"

# Division, square root, min/max, abs/neg, comparisons, masks, choose,
# count_match and scalar parameters in Float32/Float64 graphs. Check Scalar,
# Auto and supported SSE2 and AVX2 backends against oracles with explicit
# NaN and signed-zero rules. Selected SSE2 and AVX2 kernels also run directly
# with poisoned vector registers. Results must match bit for bit, treating
# any two NaNs as equal.
macro float_ops_families(t, st, suffix)
  module SIMD::X86::Family::Generated
    # max(-min(y, x), sqrt(|x|) / y): every new arithmetic operation, with x
    # and y live past their first use; min and max read their operands in the
    # opposite order to their definition, so neither may be reordered.
    SIMD::Kernel::Compiler.compile_family :float_ops_math_{{suffix.id}}, params: {dst: {{st}}, input: {{st}}, src_b: {{st}}}, element_type: {{t}} do
      x = load(:input)
      y = load(:src_b)
      a = abs_float(x)
      s = sqrt_float(a)
      q = div_float(s, y)
      m = min_float(y, x)
      n = neg_float(m)
      r = max_float(n, q)
      store(:dst, r)
    end

    # min and max alone, operands in the opposite order to their
    # definition: NaN and signed-zero results show directly.
    SIMD::Kernel::Compiler.compile_family :float_ops_min_{{suffix.id}}, params: {dst: {{st}}, input: {{st}}, src_b: {{st}}}, element_type: {{t}} do
      x = load(:input)
      y = load(:src_b)
      m = min_float(y, x)
      store(:dst, m)
    end

    SIMD::Kernel::Compiler.compile_family :float_ops_max_{{suffix.id}}, params: {dst: {{st}}, input: {{st}}, src_b: {{st}}}, element_type: {{t}} do
      x = load(:input)
      y = load(:src_b)
      m = max_float(y, x)
      store(:dst, m)
    end

    # min(max(x * scale, lo), hi): scalar parameters as either operand.
    SIMD::Kernel::Compiler.compile_family :float_ops_clamp_{{suffix.id}}, params: {dst: {{st}}, input: {{st}}, scale: {{t}}, lo: {{t}}, hi: {{t}}}, element_type: {{t}} do
      x = load(:input)
      p = mul_float(x, :scale)
      a = max_float(p, :lo)
      b = min_float(:hi, a)
      store(:dst, b)
    end

    # Each of the six comparisons sets its own bit of an exact small sum:
    # sum of choose(cmp_k(x, y), w_k, zero).
    SIMD::Kernel::Compiler.compile_family :float_ops_cmps_{{suffix.id}},
      params: {dst: {{st}}, input: {{st}}, src_b: {{st}}, w1: {{t}}, w2: {{t}}, w4: {{t}}, w8: {{t}}, w16: {{t}}, w32: {{t}}, zero: {{t}}},
      element_type: {{t}} do
      x = load(:input)
      y = load(:src_b)
      m1 = cmp_lt_float(x, y)
      m2 = cmp_le_float(x, y)
      m3 = cmp_gt_float(x, y)
      m4 = cmp_ge_float(x, y)
      m5 = cmp_eq_float(x, y)
      m6 = cmp_ne_float(y, x)
      c1 = choose(m1, :w1, :zero)
      c2 = choose(m2, :w2, :zero)
      c3 = choose(m3, :w4, :zero)
      c4 = choose(m4, :w8, :zero)
      c5 = choose(m5, :w16, :zero)
      c6 = choose(m6, :w32, :zero)
      s1 = add_float(c1, c2)
      s2 = add_float(s1, c3)
      s3 = add_float(s2, c4)
      s4 = add_float(s3, c5)
      s5 = add_float(s4, c6)
      store(:dst, s5)
    end

    # choose with every combination of dying inputs: y stays live past the
    # first choose, the mask of the second dies there, z dies at the last.
    SIMD::Kernel::Compiler.compile_family :float_ops_select_{{suffix.id}}, params: {dst: {{st}}, input: {{st}}, src_b: {{st}}, src_c: {{st}}}, element_type: {{t}} do
      x = load(:input)
      y = load(:src_b)
      z = load(:src_c)
      m1 = cmp_le_float(x, y)
      m2 = cmp_eq_float(x, z)
      m = mask_or(m1, m2)
      r = choose(m, y, z)
      k = cmp_ne_float(r, y)
      w = choose(k, x, y)
      u = add_float(w, r)
      v = choose(m1, u, z)
      store(:dst, v)
    end

    # Masks combined and counted: lo <= x < hi, and how many lanes are NaN.
    SIMD::Kernel::Compiler.compile_family :float_ops_range_{{suffix.id}}, params: {input: {{st}}, lo: {{t}}, hi: {{t}}}, element_type: {{t}}, private_kernels: false do
      x = load(:input)
      a = cmp_ge_float(x, :lo)
      b = cmp_lt_float(x, :hi)
      m = mask_and(a, b)
      count_match(m)
    end

    SIMD::Kernel::Compiler.compile_family :float_ops_nan_{{suffix.id}}, params: {input: {{st}}}, element_type: {{t}} do
      x = load(:input)
      m = cmp_ne_float(x, x)
      count_match(m)
    end

    # Four bands, eight scalar parameters: SSE2 counts in memory.
    SIMD::Kernel::Compiler.compile_family :float_ops_band_{{suffix.id}},
      params: {input: {{st}}, a1: {{t}}, b1: {{t}}, a2: {{t}}, b2: {{t}}, a3: {{t}}, b3: {{t}}, a4: {{t}}, b4: {{t}}},
      element_type: {{t}}, private_kernels: false do
      x = load(:input)
      l1 = cmp_ge_float(x, :a1)
      h1 = cmp_lt_float(x, :b1)
      l2 = cmp_ge_float(x, :a2)
      h2 = cmp_lt_float(x, :b2)
      l3 = cmp_ge_float(x, :a3)
      h3 = cmp_lt_float(x, :b3)
      l4 = cmp_ge_float(x, :a4)
      h4 = cmp_lt_float(x, :b4)
      i1 = mask_and(l1, h1)
      i2 = mask_and(l2, h2)
      i3 = mask_and(l3, h3)
      i4 = mask_and(l4, h4)
      o1 = mask_or(i1, i2)
      o2 = mask_or(i3, i4)
      o = mask_or(o1, o2)
      count_match(o)
    end

    # not (x < y) is x >= y or unordered.
    SIMD::Kernel::Compiler.compile_family :float_ops_not_{{suffix.id}}, params: {input: {{st}}, src_b: {{st}}}, element_type: {{t}}, private_kernels: false do
      x = load(:input)
      y = load(:src_b)
      m = cmp_lt_float(x, y)
      n = mask_not(m)
      count_match(n)
    end

    # Identities: neg(neg(x)) is x, abs(abs(y)) is abs(y), min(x, x) is x,
    # choose(m, y, y) is y, mask_and(m, m) is m; then a ReLU sum.
    SIMD::Kernel::Compiler.compile_family :float_ops_alias_{{suffix.id}}, params: {input: {{st}}, src_b: {{st}}, zero: {{t}}}, element_type: {{t}} do
      x = load(:input)
      y = load(:src_b)
      n1 = neg_float(x)
      n2 = neg_float(n1)
      a1 = abs_float(y)
      a2 = abs_float(a1)
      lo = min_float(n2, n2)
      m = cmp_gt_float(lo, :zero)
      mm = mask_and(m, m)
      same = choose(mm, a2, a2)
      relu = choose(mm, lo, :zero)
      s = add_float(relu, same)
      sum_float(s)
    end

    # A polynomial in |x| with six coefficients, negated and summed: eight
    # hoisted registers, so SSE2's eight accumulators move to memory.
    SIMD::Kernel::Compiler.compile_family :float_ops_poly_{{suffix.id}},
      params: {input: {{st}}, c0: {{t}}, c1: {{t}}, c2: {{t}}, c3: {{t}}, c4: {{t}}, c5: {{t}}},
      element_type: {{t}}, private_kernels: false do
      x = load(:input)
      ax = abs_float(x)
      t5 = mul_float(ax, :c5)
      t4 = add_float(t5, :c4)
      u4 = mul_float(t4, ax)
      t3 = add_float(u4, :c3)
      u3 = mul_float(t3, ax)
      t2 = add_float(u3, :c2)
      u2 = mul_float(t2, ax)
      t1 = add_float(u2, :c1)
      u1 = mul_float(t1, ax)
      t0 = add_float(u1, :c0)
      r = neg_float(t0)
      sum_float(r)
    end
  end
end

float_ops_families Float32, Slice(Float32), f32
float_ops_families Float64, Slice(Float64), f64

module Test::Float::Operations
  BACKENDS = [SIMD::Backend::Scalar, SIMD::Backend::SSE2, SIMD::Backend::AVX2, SIMD::Backend::Auto]
  LENGTHS  = (0..70).to_a + [127, 128, 129, 255, 256, 257, 1023, 1025, 4097]

  def self.supported
    BACKENDS.select { |b| b.auto? || SIMD::CPU.supported?(b) }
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

  # minps/maxps: the second operand when either is NaN or neither is
  # strictly smaller (larger), so min(+0, -0) is -0 and min(-0, +0) is +0.
  def self.min(a : T, b : T) : T forall T
    return b if a.nan? || b.nan?
    a < b ? a : b
  end

  def self.max(a : T, b : T) : T forall T
    return b if a.nan? || b.nan?
    a > b ? a : b
  end

  def self.abs(a : Float32) : Float32
    (a.unsafe_as(UInt32) & 0x7fff_ffff_u32).unsafe_as(Float32)
  end

  def self.abs(a : Float64) : Float64
    (a.unsafe_as(UInt64) & 0x7fff_ffff_ffff_ffff_u64).unsafe_as(Float64)
  end

  def self.neg(a : Float32) : Float32
    (a.unsafe_as(UInt32) ^ 0x8000_0000_u32).unsafe_as(Float32)
  end

  def self.neg(a : Float64) : Float64
    (a.unsafe_as(UInt64) ^ 0x8000_0000_0000_0000_u64).unsafe_as(Float64)
  end

  def self.ordered?(a, b) : Bool
    !a.nan? && !b.nan?
  end

  # Inputs drawn so that equal pairs, signed zeros, infinities, NaN and
  # subnormals are common; kind 3 shares values with `other` half the time.
  def self.inputs(t : T.class, n : Int32, kind : Int32, rng : Random, other : Slice(T)? = nil) : Slice(T) forall T
    specials = [T.zero, T.new(-0.0), T.new(1), T.new(-1), T::INFINITY, -T::INFINITY, T::NAN, T::MIN_SUBNORMAL, -T::MIN_SUBNORMAL, T.new(2.5), T.new(-2.5)]
    Slice(T).new(n) do |i|
      case kind
      when 0 then T.new(rng.rand(-4.0..4.0))
      when 1 then T.new(rng.rand(-1.0..1.0) * 10.0 ** rng.rand(-30..30))
      when 2 then specials[rng.rand(specials.size)]
      else
        o = other
        o && rng.rand(2) == 0 ? o[i] : specials[rng.rand(specials.size)]
      end
    end
  end
end

macro float_ops_checks(t, suffix)
  describe "{{t}} float graph operations" do
    g = SIMD::X86::Family::Generated
    rng = Random.new(4700 + {{t == Float32 ? 32 : 64}})

    it "divides, takes square roots, minima, maxima, absolute values and negations exactly" do
      Test::Float::Operations::LENGTHS.each do |n|
        4.times do |kind|
          x = Test::Float::Operations.inputs({{t}}, n, kind, rng)
          y = Test::Float::Operations.inputs({{t}}, n, kind, rng, x)
          math = (0...n).map do |i|
            q = Math.sqrt(Test::Float::Operations.abs(x[i])) / y[i]
            Test::Float::Operations.max(Test::Float::Operations.neg(Test::Float::Operations.min(y[i], x[i])), q)
          end
          scale, lo, hi = {{t}}.new(rng.rand(-3.0..3.0)), {{t}}.new(-1.5), {{t}}.new(2.0)
          scale = {{t}}.new(-0.0) if kind == 2
          clamp = (0...n).map { |i| Test::Float::Operations.min(hi, Test::Float::Operations.max(x[i] * scale, lo)) }
          Test::Float::Operations.supported.each do |backend|
            dst = Slice({{t}}).new(n, {{t}}.new(7))
            g.float_ops_math_{{suffix.id}}(dst, x, y, backend: backend)
            n.times { |i| Test::Support.same_bits?(dst[i], math[i]).should be_true, "math #{backend} n=#{n} kind=#{kind} i=#{i} x=#{x[i]} y=#{y[i]} got=#{dst[i]} want=#{math[i]}" }
            g.float_ops_min_{{suffix.id}}(dst, x, y, backend: backend)
            n.times { |i| Test::Support.same_bits?(dst[i], Test::Float::Operations.min(y[i], x[i])).should be_true, "min #{backend} n=#{n} i=#{i} x=#{x[i]} y=#{y[i]} got=#{dst[i]}" }
            g.float_ops_max_{{suffix.id}}(dst, x, y, backend: backend)
            n.times { |i| Test::Support.same_bits?(dst[i], Test::Float::Operations.max(y[i], x[i])).should be_true, "max #{backend} n=#{n} i=#{i} x=#{x[i]} y=#{y[i]} got=#{dst[i]}" }
            g.float_ops_clamp_{{suffix.id}}(dst, x, scale, lo, hi, backend: backend)
            n.times { |i| Test::Support.same_bits?(dst[i], clamp[i]).should be_true, "clamp #{backend} n=#{n} i=#{i}" }
          end
          # In place.
          Test::Float::Operations.supported.each do |backend|
            same = x.dup
            g.float_ops_math_{{suffix.id}}(same, same, y, backend: backend)
            n.times { |i| Test::Support.same_bits?(same[i], math[i]).should be_true, "math in place #{backend} n=#{n} i=#{i}" }
          end
        end
      end
    end

    it "compares with the IEEE rules for NaN and signed zeros" do
      w = [1, 2, 4, 8, 16, 32].map { |k| {{t}}.new(k) }
      Test::Float::Operations::LENGTHS.each do |n|
        4.times do |kind|
          x = Test::Float::Operations.inputs({{t}}, n, kind, rng)
          y = Test::Float::Operations.inputs({{t}}, n, kind, rng, x)
          want = (0...n).map do |i|
            a, b = x[i], y[i]
            o = Test::Float::Operations.ordered?(a, b)
            bits = 0
            bits |= 1 if o && a < b
            bits |= 2 if o && a <= b
            bits |= 4 if o && a > b
            bits |= 8 if o && a >= b
            bits |= 16 if o && a == b
            bits |= 32 unless o && a == b
            {{t}}.new(bits)
          end
          Test::Float::Operations.supported.each do |backend|
            dst = Slice({{t}}).new(n, {{t}}.new(-1))
            g.float_ops_cmps_{{suffix.id}}(dst, x, y, w[0], w[1], w[2], w[3], w[4], w[5], {{t}}.zero, backend: backend)
            n.times { |i| Test::Support.same_bits?(dst[i], want[i]).should be_true, "cmps #{backend} n=#{n} i=#{i} x=#{x[i]} y=#{y[i]} got=#{dst[i]} want=#{want[i]}" }
          end
        end
      end
    end

    it "chooses between values that stay live or die" do
      Test::Float::Operations::LENGTHS.each do |n|
        4.times do |kind|
          x = Test::Float::Operations.inputs({{t}}, n, kind, rng)
          y = Test::Float::Operations.inputs({{t}}, n, kind, rng, x)
          z = Test::Float::Operations.inputs({{t}}, n, kind, rng, y)
          want = (0...n).map do |i|
            a, b, c = x[i], y[i], z[i]
            m1 = Test::Float::Operations.ordered?(a, b) && a <= b
            m = m1 || (Test::Float::Operations.ordered?(a, c) && a == c)
            r = m ? b : c
            k = !(Test::Float::Operations.ordered?(r, b) && r == b)
            u = (k ? a : b) + r
            m1 ? u : c
          end
          Test::Float::Operations.supported.each do |backend|
            dst = Slice({{t}}).new(n, {{t}}.new(7))
            g.float_ops_select_{{suffix.id}}(dst, x, y, z, backend: backend)
            n.times { |i| Test::Support.same_bits?(dst[i], want[i]).should be_true, "select #{backend} n=#{n} kind=#{kind} i=#{i}" }
          end
        end
      end
    end

    it "counts matching lanes, NaNs and negated masks" do
      Test::Float::Operations::LENGTHS.each do |n|
        4.times do |kind|
          x = Test::Float::Operations.inputs({{t}}, n, kind, rng)
          y = Test::Float::Operations.inputs({{t}}, n, kind, rng, x)
          lo, hi = {{t}}.new(-1), {{t}}.new(2.5)
          range = x.count { |v| !v.nan? && v >= lo && v < hi }
          nans = x.count(&.nan?)
          nots = (0...n).count { |i| !(Test::Float::Operations.ordered?(x[i], y[i]) && x[i] < y[i]) }
          bands = [{{t}}.new(-3), {{t}}.new(-2), {{t}}.new(-1), {{t}}.new(-0.0), {{t}}.new(0.5), {{t}}.new(1), {{t}}.new(2.5), {{t}}::INFINITY]
          band = x.count { |v| (0...4).any? { |k| !v.nan? && v >= bands[2 * k] && v < bands[2 * k + 1] } }
          Test::Float::Operations.supported.each do |backend|
            g.float_ops_band_{{suffix.id}}(x, *Tuple({{t}}, {{t}}, {{t}}, {{t}}, {{t}}, {{t}}, {{t}}, {{t}}).from(bands), backend: backend).should eq(band), "band #{backend} n=#{n}"
            g.float_ops_range_{{suffix.id}}(x, lo, hi, backend: backend).should eq(range), "range #{backend} n=#{n}"
            g.float_ops_nan_{{suffix.id}}(x, backend: backend).should eq(nans), "nan #{backend} n=#{n}"
            g.float_ops_not_{{suffix.id}}(x, y, backend: backend).should eq(nots), "not #{backend} n=#{n}"
          end
        end
      end
    end

    it "applies identities and keeps eight hoisted registers with memory accumulators" do
      (Test::Float::Operations::LENGTHS + [65537]).each do |n|
        [0, 1, 3].each do |kind|
          x = Test::Float::Operations.inputs({{t}}, n, kind, rng)
          y = Test::Float::Operations.inputs({{t}}, n, kind, rng, x)
          zero = {{t}}.zero
          relu = Test::Float::Operations.canonical((0...n).map do |i|
            r = Test::Float::Operations.ordered?(x[i], zero) && x[i] > zero ? x[i] : zero
            r + Test::Float::Operations.abs(y[i])
          end)
          c = (0...6).map { {{t}}.new(rng.rand(-2.0..2.0)) }
          poly = Test::Float::Operations.canonical(x.to_a.map do |v|
            ax = Test::Float::Operations.abs(v)
            p = ax * c[5] + c[4]
            p = p * ax + c[3]
            p = p * ax + c[2]
            p = p * ax + c[1]
            p = p * ax + c[0]
            Test::Float::Operations.neg(p)
          end)
          Test::Float::Operations.supported.each do |backend|
            Test::Support.same_bits?(g.float_ops_alias_{{suffix.id}}(x, y, zero, backend: backend), relu).should be_true, "alias #{backend} n=#{n}"
            Test::Support.same_bits?(g.float_ops_poly_{{suffix.id}}(x, c[0], c[1], c[2], c[3], c[4], c[5], backend: backend), poly).should be_true, "poly #{backend} n=#{n}"
          end
        end
      end
    end

    {% if flag?(:x86_64) %}
      it "zeroes count accumulators and broadcasts parameters whatever the registers hold" do
        x = Test::Float::Operations.inputs({{t}}, 1000, 2, rng)
        y = Test::Float::Operations.inputs({{t}}, 1000, 3, rng, x)
        lo, hi = {{t}}.new(-1), {{t}}.new(2.5)
        range = x.count { |v| !v.nan? && v >= lo && v < hi }
        nots = (0...1000).count { |i| !(Test::Float::Operations.ordered?(x[i], y[i]) && x[i] < y[i]) }
        c = (0...6).map { |k| {{t}}.new(k + 1) }
        poly = Test::Float::Operations.canonical(x.to_a.map do |v|
          ax = Test::Float::Operations.abs(v)
          p = ax * c[5] + c[4]
          p = p * ax + c[3]
          p = p * ax + c[2]
          p = p * ax + c[1]
          p = p * ax + c[0]
          Test::Float::Operations.neg(p)
        end)
        Test::Support.poison_xmm
        g.float_ops_range_{{suffix.id}}_sse2(x, lo, hi).should eq(range)
        Test::Support.poison_xmm
        g.float_ops_not_{{suffix.id}}_sse2(x, y).should eq(nots)
        bands = Tuple.new({{t}}.new(-3), {{t}}.new(-2), {{t}}.new(-1), {{t}}.new(-0.0), {{t}}.new(0.5), {{t}}.new(1), {{t}}.new(2.5), {{t}}::INFINITY)
        band = x.count { |v| (0...4).any? { |k| !v.nan? && v >= bands[2 * k] && v < bands[2 * k + 1] } }
        Test::Support.poison_xmm
        g.float_ops_band_{{suffix.id}}_sse2(x, *bands).should eq(band)
        Test::Support.poison_xmm
        Test::Support.same_bits?(g.float_ops_poly_{{suffix.id}}_sse2(x, c[0], c[1], c[2], c[3], c[4], c[5]), poly).should be_true
        if SIMD::CPU.supported?(SIMD::Backend::AVX2)
          Test::Support.poison_xmm
          g.float_ops_range_{{suffix.id}}_avx2(x, lo, hi).should eq(range)
          Test::Support.poison_xmm
          g.float_ops_not_{{suffix.id}}_avx2(x, y).should eq(nots)
          Test::Support.poison_xmm
          Test::Support.same_bits?(g.float_ops_poly_{{suffix.id}}_avx2(x, c[0], c[1], c[2], c[3], c[4], c[5]), poly).should be_true
        end
      end
    {% end %}
  end
end

float_ops_checks Float32, f32
float_ops_checks Float64, f64
