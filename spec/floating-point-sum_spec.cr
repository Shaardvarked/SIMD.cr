require "./spec-helper"
require "./support/canary-buffers"
require "./support/guard-page"
require "./support/register-poison"

# SIMD.sum (src/SIMD/operations/floating-point-sum.cr). Each 128-byte block
# has B = 128 // sizeof(T) lanes (32 Float32 or 16 Float64). Add element i
# to p[i % B], then fold with p[j] += p[j + h] for h = B/2, B/4, ..., 1.
# In the default floating-point environment compare results bit for bit,
# treating any two NaNs as equal.
module Test::Float::Sum
  LENGTHS = (0..70).to_a + [95, 96, 97, 127, 128, 129, 255, 256, 257, 1023, 1025, 4097, 65_537]

  def self.backends : Array(SIMD::Backend)
    SIMD.supported_backends + [SIMD::Backend::Auto]
  end

  def self.canonical(values : Slice(T)) : T forall T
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

  # Random values, a range of decimal exponents, mixed special values,
  # large values that cancel, all -0.0, and small multiples of MIN_SUBNORMAL.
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

{% for t in [Float32, Float64] %}
  describe "SIMD.sum({{t}})" do
    rng = Random.new({{t.stringify == "Float32" ? 3200 : 6400}})

    it "returns the canonical order's bits on every backend" do
      Test::Float::Sum::LENGTHS.each do |n|
        6.times do |kind|
          a = Test::Float::Sum.inputs({{t}}, n, kind, rng)
          want = Test::Float::Sum.canonical(a)
          Test::Float::Sum.backends.each do |backend|
            got = SIMD.sum(a, backend: backend)
            Test::Support.same_bits?(got, want).should be_true, "#{backend} n=#{n} kind=#{kind}: #{got} vs #{want}"
          end
        end
      end
    end

    it "keeps the canonical sum on odd byte offsets" do
      random = Random.new(4301)
      {0, 1, 15, 16, 17, 31, 32, 33, 65, 129}.each do |n|
        6.times do |kind|
          aligned = Test::Float::Sum.inputs({{t}}, n, kind, random)
          expected = Test::Float::Sum.canonical(aligned)
          {1, 3, 7}.each do |offset|
            raw = Bytes.new(aligned.bytesize + 16, 0xa5_u8)
            raw[offset, aligned.bytesize].copy_from(aligned.to_unsafe_bytes)
            before = raw.dup
            source = Slice({{t}}).new((raw.to_unsafe + offset).as({{t}}*), n, read_only: true)
            Test::Float::Sum.backends.each do |backend|
              Test::Support.same_bits?(SIMD.sum(source, backend: backend), expected).should be_true
            end
            raw.should eq(before)
          end
        end
      end
    end

    it "sums empty input and negative zeros to positive zero under default rounding" do
      Test::Float::Sum.backends.each do |backend|
        Test::Support.same_bits?(SIMD.sum(Slice({{t}}).new(0), backend: backend), {{t}}.zero).should be_true
        [1, 31, 32, 33, 300].each do |n|
          # The repeated-value initializer can turn -0.0 into +0.0.
          input = Slice({{t}}).new(n) { {{t}}.new(-0.0) }
          input.all? { |x| x.zero? && x.sign_bit == -1 }.should be_true
          r = SIMD.sum(input, backend: backend)
          Test::Support.same_bits?(r, {{t}}.zero).should be_true, "#{backend} n=#{n}"
        end
      end
    end

    it "propagates NaN and infinities" do
      Test::Float::Sum.backends.each do |backend|
        [5, 40, 200].each do |n|
          a = Slice({{t}}).new(n) { |i| {{t}}.new(i) }
          a[n - 2] = {{t}}::INFINITY
          SIMD.sum(a, backend: backend).should eq({{t}}::INFINITY)
          a[0] = -{{t}}::INFINITY
          SIMD.sum(a, backend: backend).nan?.should be_true
          a[0] = {{t}}::NAN
          a[n - 2] = {{t}}.new(1)
          SIMD.sum(a, backend: backend).nan?.should be_true
        end
      end
    end

    it "reads nothing past the input's end" do
      bytes = Test::Support.guarded_bytes
      Test::Support.with_guarded_end do |stop|
        [1, 31, 32, 33, 100, 1000].each do |n|
          next if n * sizeof({{t}}) > bytes
          a = Slice({{t}}).new((stop - n * sizeof({{t}})).as(Pointer({{t}})), n)
          n.times { |i| a[i] = {{t}}.new(i % 7) - {{t}}.new(3) }
          want = Test::Float::Sum.canonical(a)
          Test::Float::Sum.backends.each do |backend|
            Test::Support.same_bits?(SIMD.sum(a, backend: backend), want).should be_true, "#{backend} n=#{n}"
          end
        end
      end
    end

    it "starts from zeroed accumulators whatever the vector registers hold" do
      a = Test::Float::Sum.inputs({{t}}, 1000, 0, rng)
      want = Test::Float::Sum.canonical(a)
      Test::Float::Sum.backends.each do |backend|
        {% if flag?(:x86_64) %}
          Test::Support.poison_for_cpu
        {% end %}
        Test::Support.same_bits?(SIMD.sum(a, backend: backend), want).should be_true, "#{backend}"
      end
    end

    it "is closer to the exact sum than the left-to-right sum on a long series" do
      n = 1 << 20
      a = Slice({{t}}).new(n, {{t}}.new(0.1))
      exact = n.to_f64 * {{t}}.new(0.1).to_f64
      naive = {{t}}.zero
      a.each { |v| naive += v }
      (SIMD.sum(a).to_f64 - exact).abs.should be <= (naive.to_f64 - exact).abs
    end

    it "rejects a backend this CPU does not support" do
      unsupported = SIMD::Backend.values.find { |b| !b.auto? && !SIMD::CPU.supported?(b) }
      if backend = unsupported
        expect_raises(ArgumentError) { SIMD.sum(Slice({{t}}).new(64, {{t}}.new(1)), backend: backend) }
      end
    end
  end
{% end %}
