require "./spec_helper"
require "../src/simd/compiler"

# R45: saturating add/sub (UInt8, UInt16, Int16) and the rounding average
# (UInt8, UInt16) as graph operations. Every family runs on Scalar, SSE2,
# AVX2 and Auto against an oracle computed here in a wider type.
macro r45_sat_families(t, st, suffix)
  module SIMD::X86::GeneratedFamily
    SIMD::KernelCompiler.compile_family :r45_sat_{{suffix.id}},
      params: {dst: {{st}}, input: {{st}}, src_b: {{st}}, src_c: {{st}}}, element_type: {{t}}, private_kernels: false do
      x = load(:input)
      y = load(:src_b)
      z = load(:src_c)
      s = add_sat(x, y)
      d = sub_sat(s, z)
      store(:dst, d)
    end

    # add_sat in both operand orders shares one value; sub_sat keeps its
    # order with the dying value as its second operand, and sub_sat(x, y) and
    # sub_sat(y, x) stay two values. n = sub_sat(x, m) has a dying second
    # operand while x stays live.
    SIMD::KernelCompiler.compile_family :r45_order_{{suffix.id}},
      params: {dst: {{st}}, input: {{st}}, src_b: {{st}}}, element_type: {{t}}, private_kernels: false do
      x = load(:input)
      y = load(:src_b)
      a = add_sat(x, y)
      b = add_sat(y, x)
      d = sub_sat(y, a)
      e = sub_sat(x, y)
      f = add_wrap(d, b)
      g = bit_xor(f, e)
      h = sub_sat(y, x)
      k = add_wrap(g, h)
      m = bit_or(x, y)
      n = sub_sat(x, m)
      q = bit_xor(k, n)
      r = bit_and(q, x)
      store(:dst, r)
    end

    SIMD::KernelCompiler.compile_family :r45_satred_{{suffix.id}},
      params: {input: {{st}}, src_b: {{st}}}, element_type: {{t}} do
      x = load(:input)
      y = load(:src_b)
      d = sub_sat(x, y)
      max_reduce(d)
    end
  end
end

macro r45_avg_families(t, st, suffix)
  module SIMD::X86::GeneratedFamily
    SIMD::KernelCompiler.compile_family :r45_avg_{{suffix.id}},
      params: {dst: {{st}}, input: {{st}}, src_b: {{st}}}, element_type: {{t}} do
      x = load(:input)
      y = load(:src_b)
      a = avg_round(x, y)
      b = avg_round(y, x)
      c = avg_round(a, x)
      d = add_sat(c, b)
      store(:dst, d)
    end
  end
end

r45_sat_families(UInt8, Bytes, u8)
r45_sat_families(UInt16, Slice(UInt16), u16)
r45_sat_families(Int16, Slice(Int16), i16)
r45_avg_families(UInt8, Bytes, u8)
r45_avg_families(UInt16, Slice(UInt16), u16)

R45_LENGTHS  = (0..70).to_a + [127, 128, 129, 255, 256, 257, 1023, 1025, 4097, 65537]
R45_BACKENDS = {SIMD::Backend::Scalar, SIMD::Backend::SSE2, SIMD::Backend::AVX2, SIMD::Backend::Auto}

def r45_backends
  R45_BACKENDS.select { |b| b.scalar? || b.auto? || SIMD::CPU.supported?(b) }
end

def r45_patterns(type : T.class, n : Int32, seed : Int32) forall T
  rng = Random.new(seed)
  extremes = [T::MIN, T::MAX, T.zero, T.new(1), T::MAX - T.new(1), T::MIN + T.new(1), T::MAX // T.new(2), T::MIN // T.new(2)]
  [
    Slice(T).new(n) { rng.rand(T::MIN..T::MAX) },
    Slice(T).new(n) { |i| extremes[(i * 5 + seed) % extremes.size] },
    Slice(T).new(n) { |i| (i + seed).even? ? T::MAX : T::MIN },
    Slice(T).new(n) { |i| T.new((i * 7 + seed) % 13) },
  ]
end

def r45_add_sat(a : T, b : T) : T forall T
  T.new((a.to_i64 + b.to_i64).clamp(T::MIN.to_i64, T::MAX.to_i64))
end

def r45_sub_sat(a : T, b : T) : T forall T
  T.new((a.to_i64 - b.to_i64).clamp(T::MIN.to_i64, T::MAX.to_i64))
end

def r45_avg(a : T, b : T) : T forall T
  T.new((a.to_i64 + b.to_i64 + 1) // 2)
end

macro r45_checks(t, suffix, avg)
  describe "R45 saturating and average operations on {{t}}" do
    it "matches the oracle on every backend" do
      R45_LENGTHS.each do |n|
        xs = r45_patterns({{t}}, n, 1)
        ys = r45_patterns({{t}}, n, 2)
        zs = r45_patterns({{t}}, n, 3)
        xs.each_with_index do |x, k|
          y = ys[(k + 1) % ys.size]
          z = zs[(k + 2) % zs.size]
          want_sat = Slice({{t}}).new(n) { |i| r45_sub_sat(r45_add_sat(x[i], y[i]), z[i]) }
          want_order = Slice({{t}}).new(n) do |i|
            a = r45_add_sat(x[i], y[i])
            k = ((r45_sub_sat(y[i], a) &+ a) ^ r45_sub_sat(x[i], y[i])) &+ r45_sub_sat(y[i], x[i])
            (k ^ r45_sub_sat(x[i], x[i] | y[i])) & x[i]
          end
          want_red = n == 0 ? nil : (0...n).max_of { |i| r45_sub_sat(x[i], y[i]) }
          {% if avg %}
            want_avg = Slice({{t}}).new(n) do |i|
              a = r45_avg(x[i], y[i])
              r45_add_sat(r45_avg(a, x[i]), a)
            end
          {% end %}
          r45_backends.each do |backend|
            got = Slice({{t}}).new(n, {{t}}.new(7))
            SIMD::X86::GeneratedFamily.r45_sat_{{suffix.id}}(got, x, y, z, backend: backend)
            got.should eq(want_sat)
            SIMD::X86::GeneratedFamily.r45_order_{{suffix.id}}(got, x, y, backend: backend)
            got.should eq(want_order)
            SIMD::X86::GeneratedFamily.r45_satred_{{suffix.id}}(x, y, backend: backend).should eq(want_red)
            {% if avg %}
              SIMD::X86::GeneratedFamily.r45_avg_{{suffix.id}}(got, x, y, backend: backend)
              got.should eq(want_avg)
            {% end %}
          end
          {% if flag?(:x86_64) %}
            got = Slice({{t}}).new(n, {{t}}.new(7))
            SIMD::X86::GeneratedFamily.r45_sat_{{suffix.id}}_sse2(got, x, y, z)
            got.should eq(want_sat)
            SIMD::X86::GeneratedFamily.r45_order_{{suffix.id}}_sse2(got, x, y)
            got.should eq(want_order)
            if SIMD::CPU.supported?(SIMD::Backend::AVX2)
              SIMD::X86::GeneratedFamily.r45_sat_{{suffix.id}}_avx2(got, x, y, z)
              got.should eq(want_sat)
              SIMD::X86::GeneratedFamily.r45_order_{{suffix.id}}_avx2(got, x, y)
              got.should eq(want_order)
            end
          {% end %}
        end
      end
    end
  end
end

r45_checks(UInt8, u8, true)
r45_checks(UInt16, u16, true)
r45_checks(Int16, i16, false)
