require "./spec_helper"
require "../src/simd/compiler"
require "./support/register_poison"
require "./support/canary_buffers"

# rsqrt_float(x) = 1.0 / sqrt_float(x) in Float32/Float64 graphs, the square
# root and the divide each correctly rounded (never the rsqrtps or vrsqrt14
# estimate). Every kernel below is compiled for :sse2, :sse41, :avx2 and
# :avx512 (masked tail from one element) and must return exactly what the
# scalar projection returns over lengths 0-300 and longer inputs, at offsets
# into buffers whose elements past the end are set, with zmm0-zmm31 and k1-k7
# (ymm0-ymm15 with AVX2 only, xmm0-xmm15 below that) set to all-ones before
# each AVX call. The scalar projection itself must be `1 / Math.sqrt(x)` in
# the element type. Float results are compared bit for bit (signed zeros,
# infinities), any NaN matching any NaN.
module RsqrtKernels
  macro f(name, params, element_type, &block)
    {% for isa in [:sse2, :sse41, :avx2] %}
      SIMD::KernelCompiler.compile :{{name.id}}_{{isa.id}}, {{isa}}, params: {{params}}, element_type: {{element_type}} do
        {{block.body}}
      end
    {% end %}
    SIMD::KernelCompiler.compile :{{name.id}}_avx512, :avx512, masked_tail: 1, params: {{params}}, element_type: {{element_type}} do
      {{block.body}}
    end
    SIMD::KernelCompiler.compile :{{name.id}}_ref, :sse2, scalar_only: true, params: {{params}}, element_type: {{element_type}} do
      {{block.body}}
    end
  end

  {% if flag?(:x86_64) %}
  {% for t in [Float32, Float64] %}
    {% sfx = t.stringify.downcase.id %}
    # The source dies at the rsqrt.
    f :rs_{{sfx}}, {dst: Slice({{t}}), input: Slice({{t}})}, {{t}} do
      x = load(:input)
      y = rsqrt_float(x)
      store(:dst, y)
    end

    # The source stays live past it; an rsqrt of an rsqrt; sqrt beside it.
    f :rsmix_{{sfx}}, {dst: Slice({{t}}), input: Slice({{t}}), src_b: Slice({{t}})}, {{t}} do
      x = load(:input)
      y = load(:src_b)
      a = rsqrt_float(x)
      b = sqrt_float(x)
      c = rsqrt_float(a)
      d = mul_float(a, b)
      e = sub_float(c, d)
      m = cmp_lt_float(x, y)
      n = choose(m, e, x)
      store(:dst, n)
    end

    # Normalising a 2-D vector: x / |(x, y)|.
    f :rsnorm_{{sfx}}, {dst: Slice({{t}}), input: Slice({{t}}), src_b: Slice({{t}})}, {{t}} do
      x = load(:input)
      y = load(:src_b)
      a = mul_float(x, x)
      b = mul_float(y, y)
      c = add_float(a, b)
      r = rsqrt_float(c)
      d = mul_float(x, r)
      store(:dst, d)
    end

    # With a scalar parameter and the other bit-mask constants hoisted too.
    f :rsparam_{{sfx}}, {dst: Slice({{t}}), input: Slice({{t}}), scale: {{t}}}, {{t}} do
      x = load(:input)
      a = abs_float(x)
      b = mul_float(a, :scale)
      c = rsqrt_float(b)
      d = neg_float(c)
      store(:dst, d)
    end

    f :rssum_{{sfx}}, {input: Slice({{t}})}, {{t}} do
      x = load(:input)
      a = abs_float(x)
      y = rsqrt_float(a)
      sum_float(y)
    end
  {% end %}

  # Twelve values live across the rsqrts, so SSE2 has to find the root's
  # scratch register among the last free ones.
  f :rspress, {dst: Slice(Float32), input: Slice(Float32), src_b: Slice(Float32), src_c: Slice(Float32)}, Float32 do
    x = load(:input)
    y = load(:src_b)
    z = load(:src_c)
    a = add_float(x, y)
    b = add_float(y, z)
    c = add_float(x, z)
    d = mul_float(x, y)
    e = mul_float(y, z)
    g = mul_float(x, z)
    h = sub_float(x, y)
    k = sub_float(y, z)
    m = sub_float(x, z)
    p = rsqrt_float(a)
    q = rsqrt_float(b)
    r = rsqrt_float(c)
    s1 = add_float(p, d)
    s2 = add_float(q, e)
    s3 = add_float(r, g)
    s4 = add_float(s1, h)
    s5 = add_float(s2, k)
    s6 = add_float(s3, m)
    s7 = add_float(s4, s5)
    s8 = add_float(s7, s6)
    s9 = add_float(s8, x)
    sa = add_float(s9, y)
    sb = add_float(sa, z)
    store(:dst, sb)
  end
  {% end %}
end

module SIMD::X86::GeneratedFamily
  SIMD::KernelCompiler.compile_family :rsqrt_f32, params: {dst: Slice(Float32), input: Slice(Float32)}, element_type: Float32 do
    x = load(:input)
    y = rsqrt_float(x)
    store(:dst, y)
  end

  SIMD::KernelCompiler.compile_family :rsqrt_norm64, params: {dst: Slice(Float64), input: Slice(Float64), src_b: Slice(Float64)}, element_type: Float64 do
    x = load(:input)
    y = load(:src_b)
    a = mul_float(x, x)
    b = mul_float(y, y)
    c = add_float(a, b)
    r = rsqrt_float(c)
    d = mul_float(x, r)
    store(:dst, d)
  end

  SIMD::KernelCompiler.compile_family :rsqrt_sum, params: {input: Slice(Float64)}, element_type: Float64, private_kernels: false do
    x = load(:input)
    a = abs_float(x)
    y = rsqrt_float(a)
    sum_float(y)
  end

  SIMD::KernelCompiler.compile_family :rsqrt_div_dot, params: {input: Slice(Float32), src_b: Slice(Float32)}, element_type: Float32, private_kernels: false do
    x = load(:input)
    y = load(:src_b)
    q = div_float(x, y)
    dot_float(q, y)
  end

  SIMD::KernelCompiler.compile_family :rsqrt_sqrt_sum, params: {input: Slice(Float32)}, element_type: Float32, private_kernels: false do
    x = load(:input)
    s = sqrt_float(abs_float(x))
    sum_float(s)
  end

  SIMD::KernelCompiler.compile_family :rsqrt_plain_sum, params: {input: Slice(Float32)}, element_type: Float32, private_kernels: false do
    x = load(:input)
    sum_float(x)
  end

  SIMD::KernelCompiler.compile_family :rsqrt_plain_dot, params: {input: Slice(Float32), src_b: Slice(Float32)}, element_type: Float32, private_kernels: false do
    x = load(:input)
    y = load(:src_b)
    dot_float(x, y)
  end
end

module RsqrtSpec
  PAD     = 80
  LENGTHS = (0..300).to_a + [511, 512, 513, 1023, 4097]
  F32     = [0.0, -0.0, 1.0, 4.0, 0.25, 2.0, 3.0, -1.0, -4.0, 1.0e-40, -1.0e-40, 1.0e-45, 1.17549435e-38,
             3.4e38, 1.0e-30, 7.0e30, Float64::INFINITY, -Float64::INFINITY, Float64::NAN]
  F64 = [0.0, -0.0, 1.0, 4.0, 0.25, 2.0, 3.0, -1.0, -4.0, 5.0e-324, -5.0e-324, 2.2250738585072014e-308,
         1.7976931348623157e308, 1.0e-300, 7.0e300, Float64::INFINITY, -Float64::INFINITY, Float64::NAN]

  def self.avx2? : Bool
    SIMD::CPU.supported?(SIMD::Backend::AVX2)
  end

  def self.run?(isa : String) : Bool
    case isa
    when "sse41"  then SIMD::CPU.sse41?
    when "avx2"   then avx2?
    when "avx512" then SIMD::CPU.avx512?
    else               true
    end
  end

  # kind 0 positive over many magnitudes, 1 the special values in turn, 2
  # small mixed-sign values, 3 perfect squares and their neighbours.
  def self.floats(t : T.class, kind : Int32, n : Int32, off : Int32, rng : Random) : Slice(T) forall T
    specials = T == Float32 ? F32 : F64
    buf = Slice(T).new(off + n + PAD, T::NAN)
    n.times do |i|
      buf[off + i] = case kind
                     when 1 then T.new(specials[(i * 7 + 3) % specials.size])
                     when 2 then T.new((rng.rand - 0.5) * 8)
                     when 3 then T.new((i % 97 + 1) ** 2) + T.new(i % 3 - 1) * T::EPSILON * T.new((i % 97 + 1) ** 2)
                     else        T.new(10.0 ** (rng.rand * 60 - 30))
                     end
    end
    buf[off, n]
  end
end

private macro float_store(name, t, sources, isas = %w(sse2 sse41 avx2 avx512))
  it "{{name.id}} matches the scalar projection bit for bit and writes nothing past dst" do
    rng = Random.new(721)
    RsqrtSpec::LENGTHS.each do |n|
      {0, 1}.each do |off|
        (0..3).each do |kind|
          {% for i in 0...sources %}
            s{{i}} = RsqrtSpec.floats({{t}}, {{i}} == 0 ? kind : (kind + 1) % 4, n, off, rng)
          {% end %}
          want = Slice({{t}}).new(n + RsqrtSpec::PAD) { |i| {{t}}.new(i) }
          RsqrtKernels.{{name.id}}_ref(want[0, n]{% for i in 0...sources %}, s{{i}}{% end %})
          {% for isa in isas %}
            if RsqrtSpec.run?({{isa}})
              got = Slice({{t}}).new(n + RsqrtSpec::PAD) { |i| {{t}}.new(i) }
              SIMDTestSupport.poison_for_cpu
              RsqrtKernels.{{name.id}}_{{isa.id}}(got[0, n]{% for i in 0...sources %}, s{{i}}{% end %})
              SIMDTestSupport.same_bits?(got, want).should be_true, "{{name.id}} {{isa.id}} n=#{n} off=#{off} kind=#{kind}"
            end
          {% end %}
        end
      end
    end
  end
end

{% if flag?(:x86_64) %}
describe "rsqrt_float" do
  {% for t in [Float32, Float64] %}
    {% sfx = t.stringify.downcase.id %}
    float_store :rs_{{sfx}}, {{t}}, 1
    float_store :rsmix_{{sfx}}, {{t}}, 2
    float_store :rsnorm_{{sfx}}, {{t}}, 2

    it "rsparam_{{sfx}} matches the scalar projection bit for bit" do
      rng = Random.new(722)
      RsqrtSpec::LENGTHS.each do |n|
        (0..3).each do |kind|
          s = RsqrtSpec.floats({{t}}, kind, n, 1, rng)
          {% for scale in [1.0, 0.5, 3.0e-5] %}
            want = Slice({{t}}).new(n)
            RsqrtKernels.rsparam_{{sfx}}_ref(want, s, {{t}}.new({{scale}}))
            {% for isa in %w(sse2 sse41 avx2 avx512) %}
              if RsqrtSpec.run?({{isa}})
                got = Slice({{t}}).new(n)
                SIMDTestSupport.poison_for_cpu
                RsqrtKernels.rsparam_{{sfx}}_{{isa.id}}(got, s, {{t}}.new({{scale}}))
                SIMDTestSupport.same_bits?(got, want).should be_true, "rsparam {{isa.id}} n=#{n} kind=#{kind} scale={{scale}}"
              end
            {% end %}
          {% end %}
        end
      end
    end

    it "rssum_{{sfx}} matches the scalar projection" do
      rng = Random.new(723)
      RsqrtSpec::LENGTHS.each do |n|
        {0, 2, 3}.each do |kind|
          s = RsqrtSpec.floats({{t}}, kind, n, 1, rng)
          want = RsqrtKernels.rssum_{{sfx}}_ref(s)
          {% for isa in %w(sse2 sse41 avx2 avx512) %}
            if RsqrtSpec.run?({{isa}})
              SIMDTestSupport.poison_for_cpu
              got = RsqrtKernels.rssum_{{sfx}}_{{isa.id}}(s)
              # Same summation order on every backend, as in every float graph.
              SIMDTestSupport.same_bits?(Slice[got], Slice[want]).should be_true, "rssum {{isa.id}} n=#{n} kind=#{kind}"
            end
          {% end %}
        end
      end
    end

    it "the {{sfx}} scalar projection is 1 / Math.sqrt(x), with IEEE special cases" do
      src = (({{t == Float32 ? "RsqrtSpec::F32".id : "RsqrtSpec::F64".id}}).map { |v| {{t}}.new(v) } + [{{t}}::MIN_POSITIVE, {{t}}::MAX, {{t}}.new(2) ** 100]).to_a
      s = Slice.new(src.size) { |i| src[i] }
      got = Slice({{t}}).new(s.size)
      RsqrtKernels.rs_{{sfx}}_ref(got, s)
      s.each_with_index do |x, i|
        expected = {{t}}.new(1) / Math.sqrt(x)
        if expected.nan?
          got[i].nan?.should be_true, "#{x}"
        else
          got[i].should eq(expected), "#{x}"
          got[i].sign_bit.should eq(expected.sign_bit), "#{x}"
        end
      end
      # Signed zeros give signed infinities, +inf gives +0, negatives NaN.
      RsqrtKernels.rs_{{sfx}}_ref(got[0, 4], Slice[{{t}}.new(0), -{{t}}.new(0), {{t}}::INFINITY, {{t}}.new(-1)])
      got[0].should eq({{t}}::INFINITY)
      got[1].should eq(-{{t}}::INFINITY)
      got[2].should eq({{t}}.new(0))
      got[2].sign_bit.should eq(1)
      got[3].nan?.should be_true
      # Exact where the root is: 1/sqrt(4) = 0.5, 1/sqrt(0.25) = 2.
      RsqrtKernels.rs_{{sfx}}_ref(got[0, 2], Slice[{{t}}.new(4), {{t}}.new(0.25)])
      got[0].should eq({{t}}.new(0.5))
      got[1].should eq({{t}}.new(2))
    end
  {% end %}

  float_store :rspress, Float32, 3

  it "ignores the caller's rounding mode only as far as the scalar loop does" do
    # sqrt and div both round under MXCSR, exactly as the scalar projection
    # rounds under the same mode, so the kernels still match it.
    src = Slice(Float32).new(257) { |i| Float32.new(i + 2) * 1.3_f32 }
    # fesetround values for downward, upward and toward zero: glibc and
    # Apple use the MXCSR rounding-control bits; the Windows CRT uses its
    # own _RC_DOWN/_RC_UP/_RC_CHOP, and rejects the glibc values.
    {% if flag?(:win32) %}[0x100, 0x200, 0x300]{% else %}[0x400, 0x800, 0xC00]{% end %}.each do |mode|
      old = LibR72Fenv.fegetround
      LibR72Fenv.fesetround(mode).should eq(0)
      begin
        want = Slice(Float32).new(src.size)
        RsqrtKernels.rs_float32_ref(want, src)
        {% for isa in %w(sse2 sse41 avx2 avx512) %}
          if RsqrtSpec.run?({{isa}})
            got = Slice(Float32).new(src.size)
            SIMDTestSupport.poison_for_cpu
            RsqrtKernels.rs_float32_{{isa.id}}(got, src)
            SIMDTestSupport.same_bits?(got, want).should be_true, "{{isa.id}} mode=#{mode}"
          end
        {% end %}
      ensure
        LibR72Fenv.fesetround(old)
      end
    end
  end
end

lib LibR72Fenv
  fun fesetround(mode : Int32) : Int32
  fun fegetround : Int32
end
{% end %}

describe "rsqrt_float families" do
  it "Auto, SSE2 and AVX2 match the Scalar backend" do
    rng = Random.new(7272)
    backends = [SIMD::Backend::Auto]
    backends << SIMD::Backend::SSE2 if SIMD::CPU.supported?(SIMD::Backend::SSE2)
    backends << SIMD::Backend::AVX2 if RsqrtSpec.avx2?
    gen = SIMD::X86::GeneratedFamily
    ((0..300).to_a + [1000, 4097, 70000]).each do |n|
      f = RsqrtSpec.floats(Float32, n % 4, n, 0, rng)
      x = RsqrtSpec.floats(Float64, n % 4, n, 1, rng)
      y = RsqrtSpec.floats(Float64, (n + 2) % 4, n, 0, rng)
      wf = Slice(Float32).new(n)
      gen.rsqrt_f32(wf, f, backend: SIMD::Backend::Scalar)
      wn = Slice(Float64).new(n)
      gen.rsqrt_norm64(wn, x, y, backend: SIMD::Backend::Scalar)
      ws = gen.rsqrt_sum(y, backend: SIMD::Backend::Scalar)
      backends.each do |be|
        SIMDTestSupport.poison_for_cpu
        df = Slice(Float32).new(n)
        gen.rsqrt_f32(df, f, backend: be)
        SIMDTestSupport.same_bits?(df, wf).should be_true, "rsqrt #{be} n=#{n}"
        dn = Slice(Float64).new(n)
        gen.rsqrt_norm64(dn, x, y, backend: be)
        SIMDTestSupport.same_bits?(dn, wn).should be_true, "norm64 #{be} n=#{n}"
        SIMDTestSupport.same_bits?(Slice[gen.rsqrt_sum(y, backend: be)], Slice[ws]).should be_true, "sum #{be} n=#{n}"
      end
    end
  end

  it "respects float_no_avx512 for rsqrt_float/div_float/sqrt_float with sum_float and dot_float" do
    gen = SIMD::X86::GeneratedFamily
    gen.responds_to?(:rsqrt_sum_avx512).should be_false
    gen.responds_to?(:rsqrt_div_dot_avx512).should be_false
    gen.responds_to?(:rsqrt_sqrt_sum_avx512).should be_false
    {% if flag?(:x86_64) %}
      gen.responds_to?(:rsqrt_plain_sum_avx512).should be_true
      gen.responds_to?(:rsqrt_plain_dot_avx512).should be_true
    {% end %}
  end
end
