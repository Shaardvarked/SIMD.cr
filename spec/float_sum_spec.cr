require "./spec_helper"
require "./support/canary_buffers"
require "./support/guard_page"
require "./support/register_poison"

# SIMD.sum (src/simd/ops/float_sum.cr). Every backend must return the bits of
# the order written out here: element i added to partial sum p[i % B] (B = 128
# bytes of elements), then p[j] += p[j + h] for h = B/2 .. 1. Only NaN
# payloads may differ.
module FloatSumSpec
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

  # Random values, values of every magnitude, subnormals, signed zeros,
  # infinities and NaN, large values that cancel, all -0.0, and subnormals
  # alone.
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
      FloatSumSpec::LENGTHS.each do |n|
        6.times do |kind|
          a = FloatSumSpec.inputs({{t}}, n, kind, rng)
          want = FloatSumSpec.canonical(a)
          FloatSumSpec.backends.each do |backend|
            got = SIMD.sum(a, backend: backend)
            SIMDTestSupport.same_bits?(got, want).should be_true, "#{backend} n=#{n} kind=#{kind}: #{got} vs #{want}"
          end
        end
      end
    end

    it "keeps the canonical sum on odd byte offsets" do
      random = Random.new(4301)
      {0, 1, 15, 16, 17, 31, 32, 33, 65, 129}.each do |n|
        6.times do |kind|
          aligned = FloatSumSpec.inputs({{t}}, n, kind, random)
          expected = FloatSumSpec.canonical(aligned)
          {1, 3, 7}.each do |offset|
            raw = Bytes.new(aligned.bytesize + 16, 0xa5_u8)
            raw[offset, aligned.bytesize].copy_from(aligned.to_unsafe_bytes)
            before = raw.dup
            source = Slice({{t}}).new((raw.to_unsafe + offset).as({{t}}*), n, read_only: true)
            FloatSumSpec.backends.each do |backend|
              SIMDTestSupport.same_bits?(SIMD.sum(source, backend: backend), expected).should be_true
            end
            raw.should eq(before)
          end
        end
      end
    end

    it "sums empty input and negative zeros to positive zero" do
      FloatSumSpec.backends.each do |backend|
        SIMDTestSupport.same_bits?(SIMD.sum(Slice({{t}}).new(0), backend: backend), {{t}}.zero).should be_true
        [1, 31, 32, 33, 300].each do |n|
          r = SIMD.sum(Slice({{t}}).new(n, {{t}}.new(-0.0)), backend: backend)
          SIMDTestSupport.same_bits?(r, {{t}}.zero).should be_true, "#{backend} n=#{n}"
        end
      end
    end

    it "propagates NaN and infinities" do
      FloatSumSpec.backends.each do |backend|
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
      bytes = SIMDTestSupport.guarded_bytes
      SIMDTestSupport.with_guarded_end do |stop|
        [1, 31, 32, 33, 100, 1000].each do |n|
          next if n * sizeof({{t}}) > bytes
          a = Slice({{t}}).new((stop - n * sizeof({{t}})).as(Pointer({{t}})), n)
          n.times { |i| a[i] = {{t}}.new(i % 7) - {{t}}.new(3) }
          want = FloatSumSpec.canonical(a)
          FloatSumSpec.backends.each do |backend|
            SIMDTestSupport.same_bits?(SIMD.sum(a, backend: backend), want).should be_true, "#{backend} n=#{n}"
          end
        end
      end
    end

    it "starts from zeroed accumulators whatever the vector registers hold" do
      a = FloatSumSpec.inputs({{t}}, 1000, 0, rng)
      want = FloatSumSpec.canonical(a)
      FloatSumSpec.backends.each do |backend|
        {% if flag?(:x86_64) %}
          SIMDTestSupport.poison_for_cpu
        {% end %}
        SIMDTestSupport.same_bits?(SIMD.sum(a, backend: backend), want).should be_true, "#{backend}"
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
