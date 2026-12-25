require "./spec-helper"
require "../src/SIMD/compiler"

# SSE4.1 kernels (pmulld, pmuldq, pmin/pmax{uw,sd,ud}) and native
# vector min/max. Every family is checked on Scalar, SSE2, AVX2 and Auto,
# and, where it has one, its SSE4.1 kernel is called directly, against an
# oracle written here element by element.
macro sse41_value_families(t, st, suffix)
  module SIMD::X86::Family::Generated
    SIMD::Kernel::Compiler.compile_family :sse41_min_{{suffix.id}},
      params: {dst: {{st}}, input: {{st}}, src_b: {{st}}}, element_type: {{t}}, private_kernels: false do
      x = load(:input)
      y = load(:src_b)
      m = min_value(x, y)
      store(:dst, m)
    end

    SIMD::Kernel::Compiler.compile_family :sse41_max_{{suffix.id}},
      params: {dst: {{st}}, input: {{st}}, src_b: {{st}}}, element_type: {{t}}, private_kernels: false do
      x = load(:input)
      y = load(:src_b)
      m = max_value(y, x)
      store(:dst, m)
    end

    # Clamp, plus min and max of the same pair (shared by value numbering)
    # combined with wrapping arithmetic so every result reaches the store.
    SIMD::Kernel::Compiler.compile_family :sse41_mix_{{suffix.id}},
      params: {dst: {{st}}, input: {{st}}, src_b: {{st}}, src_lo: {{st}}, src_hi: {{st}}}, element_type: {{t}}, private_kernels: false do
      x = load(:input)
      y = load(:src_b)
      lo = load(:src_lo)
      hi = load(:src_hi)
      c = clamp_value(x, lo, hi)
      small = min_value(x, y)
      large = max_value(y, x)
      again = min_value(y, x)
      same = max_value(x, x)
      spread = sub_wrap(large, small)
      twice = add_wrap(spread, again)
      plus = add_wrap(twice, same)
      total = bit_xor(plus, c)
      store(:dst, total)
    end

    # Clamp whose value is also its lower bound: max(x, x) aliases to x.
    SIMD::Kernel::Compiler.compile_family :sse41_clamp_self_{{suffix.id}},
      params: {dst: {{st}}, input: {{st}}, src_hi: {{st}}}, element_type: {{t}}, private_kernels: false do
      x = load(:input)
      hi = load(:src_hi)
      c = clamp_value(x, x, hi)
      store(:dst, c)
    end

    SIMD::Kernel::Compiler.compile_family :sse41_minred_{{suffix.id}},
      params: {input: {{st}}, src_b: {{st}}}, element_type: {{t}}, private_kernels: false do
      x = load(:input)
      y = load(:src_b)
      d = sub_wrap(x, y)
      min_reduce(d)
    end

    SIMD::Kernel::Compiler.compile_family :sse41_maxred_{{suffix.id}},
      params: {input: {{st}}}, element_type: {{t}}, private_kernels: false do
      x = load(:input)
      max_reduce(x)
    end
  end
end

sse41_value_families(UInt8, Bytes, u8)
sse41_value_families(UInt16, Slice(UInt16), u16)
sse41_value_families(Int16, Slice(Int16), i16)
sse41_value_families(UInt32, Slice(UInt32), u32)
sse41_value_families(Int32, Slice(Int32), i32)

macro sse41_mul_families(t, suffix)
  module SIMD::X86::Family::Generated
    SIMD::Kernel::Compiler.compile_family :sse41_mul_{{suffix.id}},
      params: {dst: Slice({{t}}), input: Slice({{t}}), src_b: Slice({{t}})}, element_type: {{t}}, private_kernels: false do
      x = load(:input)
      y = load(:src_b)
      p = mul_wrap(x, y)
      store(:dst, p)
    end

    # The product is read again as both operands' second input.
    SIMD::Kernel::Compiler.compile_family :sse41_mul_chain_{{suffix.id}},
      params: {dst: Slice({{t}}), input: Slice({{t}}), src_b: Slice({{t}})}, element_type: {{t}}, private_kernels: false do
      x = load(:input)
      y = load(:src_b)
      p = mul_wrap(x, y)
      q = mul_wrap(y, p)
      r = mul_wrap(q, q)
      s = add_wrap(r, x)
      store(:dst, s)
    end

    SIMD::Kernel::Compiler.compile_family :sse41_dot_{{suffix.id}},
      params: {input: Slice({{t}}), src_b: Slice({{t}})}, element_type: {{t}}, private_kernels: false do
      x = load(:input)
      y = load(:src_b)
      dot_widen(x, y)
    end

    SIMD::Kernel::Compiler.compile_family :sse41_square_{{suffix.id}},
      params: {input: Slice({{t}})}, element_type: {{t}}, private_kernels: false do
      x = load(:input)
      dot_widen(x, x)
    end

    SIMD::Kernel::Compiler.compile_family :sse41_dot_mul_{{suffix.id}},
      params: {input: Slice({{t}}), src_b: Slice({{t}})}, element_type: {{t}}, private_kernels: false do
      x = load(:input)
      y = load(:src_b)
      p = mul_wrap(x, y)
      dot_widen(p, y)
    end
  end
end

sse41_mul_families(UInt32, u32)
sse41_mul_families(Int32, i32)

SSE41_LENGTHS  = (0..70).to_a + [127, 128, 129, 255, 256, 257, 1023, 1025, 4097]
SSE41_BACKENDS = {SIMD::Backend::Scalar, SIMD::Backend::SSE2, SIMD::Backend::AVX2, SIMD::Backend::Auto}

def sse41_backends
  SSE41_BACKENDS.select { |b| b.scalar? || b.auto? || SIMD::CPU.supported?(b) }
end

def sse41_patterns(type : T.class, n : Int32, seed : Int32) forall T
  rng = Random.new(seed)
  extremes = [T::MIN, T::MAX, T.zero, T.new(1), T::MAX - T.new(1), T::MIN + T.new(1), T::MAX // T.new(2), T::MIN // T.new(2)]
  [
    Slice(T).new(n) { rng.rand(T::MIN..T::MAX) },
    Slice(T).new(n) { |i| extremes[(i * 5 + seed) % extremes.size] },
    Slice(T).new(n) { |i| (i + seed).even? ? T::MAX : T::MIN },
    Slice(T).new(n) { |i| T.new((i * 7 + seed) % 13) },
  ]
end

def sse41_min(a : T, b : T) : T forall T
  b < a ? b : a
end

def sse41_max(a : T, b : T) : T forall T
  b > a ? b : a
end

macro sse41_value_checks(t, suffix)
  describe "native min/max on {{t}}" do
    it "matches the oracle for min, max, clamp and shared min/max" do
      SSE41_LENGTHS.each do |n|
        xs = sse41_patterns({{t}}, n, 1)
        ys = sse41_patterns({{t}}, n, 2)
        los = sse41_patterns({{t}}, n, 3)
        his = sse41_patterns({{t}}, n, 4)
        xs.each_with_index do |x, k|
          y = ys[(k + 1) % ys.size]
          lo = los[(k + 2) % los.size]
          hi = his[(k + 3) % his.size]
          want_min = Slice({{t}}).new(n) { |i| sse41_min(x[i], y[i]) }
          want_max = Slice({{t}}).new(n) { |i| sse41_max(x[i], y[i]) }
          want_mix = Slice({{t}}).new(n) do |i|
            c = sse41_min(sse41_max(x[i], lo[i]), hi[i])
            ((sse41_max(x[i], y[i]) &- sse41_min(x[i], y[i])) &+ sse41_min(x[i], y[i]) &+ x[i]) ^ c
          end
          want_self = Slice({{t}}).new(n) { |i| sse41_min(x[i], hi[i]) }
          want_minred = n == 0 ? nil : (0...n).min_of { |i| x[i] &- y[i] }
          want_maxred = n == 0 ? nil : x.max
          sse41_backends.each do |backend|
            got = Slice({{t}}).new(n, {{t}}.new(7))
            SIMD::X86::Family::Generated.sse41_min_{{suffix.id}}(got, x, y, backend: backend)
            got.should eq(want_min)
            SIMD::X86::Family::Generated.sse41_max_{{suffix.id}}(got, x, y, backend: backend)
            got.should eq(want_max)
            SIMD::X86::Family::Generated.sse41_mix_{{suffix.id}}(got, x, y, lo, hi, backend: backend)
            got.should eq(want_mix)
            SIMD::X86::Family::Generated.sse41_clamp_self_{{suffix.id}}(got, x, hi, backend: backend)
            got.should eq(want_self)
            SIMD::X86::Family::Generated.sse41_minred_{{suffix.id}}(x, y, backend: backend).should eq(want_minred)
            SIMD::X86::Family::Generated.sse41_maxred_{{suffix.id}}(x, backend: backend).should eq(want_maxred)
          end
          {% if flag?(:x86_64) && t.stringify != "UInt8" && t.stringify != "Int16" %}
            if SIMD::CPU.sse41?
              got = Slice({{t}}).new(n, {{t}}.new(7))
              SIMD::X86::Family::Generated.sse41_min_{{suffix.id}}_sse41(got, x, y)
              got.should eq(want_min)
              SIMD::X86::Family::Generated.sse41_max_{{suffix.id}}_sse41(got, x, y)
              got.should eq(want_max)
              SIMD::X86::Family::Generated.sse41_mix_{{suffix.id}}_sse41(got, x, y, lo, hi)
              got.should eq(want_mix)
              SIMD::X86::Family::Generated.sse41_clamp_self_{{suffix.id}}_sse41(got, x, hi)
              got.should eq(want_self)
              SIMD::X86::Family::Generated.sse41_minred_{{suffix.id}}_sse41(x, y).should eq(want_minred)
              SIMD::X86::Family::Generated.sse41_maxred_{{suffix.id}}_sse41(x).should eq(want_maxred)
            end
          {% end %}
        end
      end
    end
  end
end

sse41_value_checks(UInt8, u8)
sse41_value_checks(UInt16, u16)
sse41_value_checks(Int16, i16)
sse41_value_checks(UInt32, u32)
sse41_value_checks(Int32, i32)

macro sse41_mul_checks(t, suffix, wide)
  describe "SSE4.1 multiply and dot product on {{t}}" do
    it "matches the oracle for mul_wrap and dot_widen" do
      (SSE41_LENGTHS + [65537]).each do |n|
        xs = sse41_patterns({{t}}, n, 5)
        ys = sse41_patterns({{t}}, n, 6)
        xs.each_with_index do |x, k|
          y = ys[(k + 2) % ys.size]
          want_mul = Slice({{t}}).new(n) { |i| x[i] &* y[i] }
          want_chain = Slice({{t}}).new(n) do |i|
            q = y[i] &* (x[i] &* y[i])
            (q &* q) &+ x[i]
          end
          want_dot = 0_u64
          want_square = 0_u64
          want_dot_mul = 0_u64
          n.times do |i|
            want_dot = want_dot &+ (x[i].to_{{wide.id}} &* y[i].to_{{wide.id}}).to_u64!
            want_square = want_square &+ (x[i].to_{{wide.id}} &* x[i].to_{{wide.id}}).to_u64!
            want_dot_mul = want_dot_mul &+ ((x[i] &* y[i]).to_{{wide.id}} &* y[i].to_{{wide.id}}).to_u64!
          end
          sse41_backends.each do |backend|
            got = Slice({{t}}).new(n, {{t}}.new(7))
            SIMD::X86::Family::Generated.sse41_mul_{{suffix.id}}(got, x, y, backend: backend)
            got.should eq(want_mul)
            SIMD::X86::Family::Generated.sse41_mul_chain_{{suffix.id}}(got, x, y, backend: backend)
            got.should eq(want_chain)
            SIMD::X86::Family::Generated.sse41_dot_{{suffix.id}}(x, y, backend: backend).should eq(want_dot.to_{{wide.id}}!)
            SIMD::X86::Family::Generated.sse41_square_{{suffix.id}}(x, backend: backend).should eq(want_square.to_{{wide.id}}!)
            SIMD::X86::Family::Generated.sse41_dot_mul_{{suffix.id}}(x, y, backend: backend).should eq(want_dot_mul.to_{{wide.id}}!)
          end
          {% if flag?(:x86_64) %}
            if SIMD::CPU.sse41?
              got = Slice({{t}}).new(n, {{t}}.new(7))
              SIMD::X86::Family::Generated.sse41_mul_{{suffix.id}}_sse41(got, x, y)
              got.should eq(want_mul)
              SIMD::X86::Family::Generated.sse41_mul_chain_{{suffix.id}}_sse41(got, x, y)
              got.should eq(want_chain)
              {% if t.stringify == "Int32" %}
                SIMD::X86::Family::Generated.sse41_dot_{{suffix.id}}_sse41(x, y).should eq(want_dot.to_{{wide.id}}!)
                SIMD::X86::Family::Generated.sse41_square_{{suffix.id}}_sse41(x).should eq(want_square.to_{{wide.id}}!)
              {% end %}
              SIMD::X86::Family::Generated.sse41_dot_mul_{{suffix.id}}_sse41(x, y).should eq(want_dot_mul.to_{{wide.id}}!)
            end
          {% end %}
        end
      end
    end
  end
end

sse41_mul_checks(UInt32, u32, u64)
sse41_mul_checks(Int32, i32, i64)

{% if flag?(:x86_64) %}
  describe "SSE4.1 kernel dispatch" do
    it "compiles an SSE4.1 kernel only where SSE4.1 lowers the op differently" do
      SIMD::X86::Family::Generated.responds_to?(:sse41_min_u8_sse41).should be_false
      SIMD::X86::Family::Generated.responds_to?(:sse41_min_i16_sse41).should be_false
      SIMD::X86::Family::Generated.responds_to?(:sse41_min_u16_sse41).should be_true
      SIMD::X86::Family::Generated.responds_to?(:sse41_mul_u32_sse41).should be_true
      SIMD::X86::Family::Generated.responds_to?(:sse41_dot_u32_sse41).should be_false
      SIMD::X86::Family::Generated.responds_to?(:sse41_dot_i32_sse41).should be_true
    end
  end
{% end %}
