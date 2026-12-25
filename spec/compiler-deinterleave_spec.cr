require "./spec-helper"
require "../src/SIMD/compiler"
require "./support/register-poison"
require "./support/canary-buffers"
require "./support/guard-page"

# Interleaved sources read with load_lane(:source, lane, lanes), 2-4 lanes.
# Every kernel below is compiled for :sse41, :avx2 and :avx512 (both the
# default tail and masked_tail: 1, which a deinterleaving kernel turns off)
# and must match its scalar projection in every destination and result, over
# plane lengths 0-300 and longer, at offsets into buffers whose elements past
# the end are extreme values, and must not write past any destination.
# zmm0-zmm31 and k1-k7 (ymm0-ymm15 with AVX2 only, xmm0-xmm15 below that) are
# set to all-ones before each call.
module Test::Deinterleave::Kernels
  macro g(name, params, element_type, &block)
    {% for isa in [:sse41, :avx2, :avx512] %}
      SIMD::Kernel::Compiler.compile :{{name.id}}_{{isa.id}}, {{isa}}, params: {{params}}, element_type: {{element_type}} do
        {{block.body}}
      end
    {% end %}
    SIMD::Kernel::Compiler.compile :{{name.id}}_avx512m, :avx512, masked_tail: 1, params: {{params}}, element_type: {{element_type}} do
      {{block.body}}
    end
    SIMD::Kernel::Compiler.compile :{{name.id}}_ref, :sse2, scalar_only: true, params: {{params}}, element_type: {{element_type}} do
      {{block.body}}
    end
  end

  {% if flag?(:x86_64) %}
    # Three byte planes (RGB).
    g :rgb, {dst: Bytes, dst_g: Bytes, dst_b: Bytes, input: Bytes}, UInt8 do
      r = load_lane(:input, 0, 3)
      g = load_lane(:input, 1, 3)
      b = load_lane(:input, 2, 3)
      store(:dst, r)
      store(:dst_g, g)
      store(:dst_b, b)
    end
    # Four byte planes (RGBA).
    g :rgba, {dst: Bytes, dst_g: Bytes, dst_b: Bytes, dst_a: Bytes, input: Bytes}, UInt8 do
      r = load_lane(:input, 0, 4)
      g = load_lane(:input, 1, 4)
      b = load_lane(:input, 2, 4)
      a = load_lane(:input, 3, 4)
      store(:dst, r)
      store(:dst_g, g)
      store(:dst_b, b)
      store(:dst_a, a)
    end
    # Int16 I/Q pairs, with the difference as a third plane.
    g :iq, {dst: Slice(Int16), dst_q: Slice(Int16), dst_d: Slice(Int16), input: Slice(Int16)}, Int16 do
      i = load_lane(:input, 0, 2)
      q = load_lane(:input, 1, 2)
      d = sub_wrap(i, q)
      store(:dst, i)
      store(:dst_q, q)
      store(:dst_d, d)
    end
    # One lane of four (the others dead), added to a plain source.
    g :pick, {dst: Slice(UInt32), input: Slice(UInt32), src_b: Slice(UInt32)}, UInt32 do
      x = load(:input)
      c = load_lane(:src_b, 2, 4)
      s = add_wrap(x, c)
      store(:dst, s)
    end
    # Three UInt16 lanes with a plain byte source and a truncated byte plane
    # (SSE runs the two-blocks-per-iteration store loop through the three-lane index).
    g :mix3, {dst: Slice(UInt16), dst_lo: Bytes, input: Slice(UInt16), src_b: Bytes}, UInt16 do
      r = load_lane(:input, 0, 3)
      g = load_lane(:input, 1, 3)
      b = load_lane(:input, 2, 3)
      w = load(:src_b)
      s = add_wrap(r, b)
      t = mul_wrap(g, w)
      store(:dst, s)
      store_trunc(:dst_lo, t)
    end
    # Two interleaved sources with different lane counts.
    g :two, {dst: Slice(Int32), input: Slice(Int32), src_b: Slice(Int32)}, Int32 do
      a = load_lane(:input, 1, 2)
      b = load_lane(:src_b, 0, 3)
      c = load_lane(:src_b, 2, 3)
      d = sub_wrap(a, b)
      e = max_value(d, c)
      store(:dst, e)
    end
    # Reductions over interleaved bytes (unrolled reduction loops).
    g :eqcount, {input: Bytes}, UInt8 do
      r = load_lane(:input, 0, 3)
      g = load_lane(:input, 1, 3)
      m = cmp_eq(r, g)
      count_match(m)
    end
    g :minlane, {input: Slice(Int16)}, Int16 do
      a = load_lane(:input, 1, 3)
      b = load_lane(:input, 2, 3)
      c = add_wrap(a, b)
      min_reduce(c)
    end
    g :dotlanes, {input: Slice(Int32)}, Int32 do
      a = load_lane(:input, 0, 2)
      b = load_lane(:input, 1, 2)
      c = mul_wrap(a, b)
      sum_wrap(c)
    end
  {% end %}
end

module SIMD::X86::Family::Generated
  SIMD::Kernel::Compiler.compile_family :deint_rgb, params: {dst: Bytes, dst_g: Bytes, dst_b: Bytes, input: Bytes}, element_type: UInt8 do
    r = load_lane(:input, 0, 3)
    g = load_lane(:input, 1, 3)
    b = load_lane(:input, 2, 3)
    store(:dst, r)
    store(:dst_g, g)
    store(:dst_b, b)
  end
  SIMD::Kernel::Compiler.compile_family :deint_mix, params: {dst: Slice(UInt16), input: Slice(UInt16), src_b: Slice(UInt16)}, element_type: UInt16 do
    a = load(:input)
    b = load_lane(:src_b, 3, 4)
    s = add_wrap(a, b)
    store(:dst, s)
  end
  # A byte dot product of interleaved pairs (also gets VNNI kernels).
  SIMD::Kernel::Compiler.compile_family :deint_dot, params: {input: Bytes}, element_type: UInt8 do
    a = load_lane(:input, 0, 2)
    b = load_lane(:input, 1, 2)
    dot_widen(a, b)
  end
end

module Test::Deinterleave
  PAD     = 80
  LENGTHS = (0..300).to_a + [511, 512, 513, 1023, 4097]

  # kind 0 random, 1 all MIN, 2 all MAX, 3 alternating extremes, 4 small.
  # Elements past the end are MIN or MAX.
  def self.buf(t : T.class, kind : Int32, n : Int32, off : Int32, rng : Random, high_pad : Bool) : Slice(T) forall T
    b = Slice(T).new(off + n + PAD, high_pad ? T::MAX : T::MIN)
    extremes = {T::MIN, T::MAX, T.zero, T.new(1), T::MAX &- T.new(1), T::MIN &+ T.new(1), T.new!(-1)}
    n.times do |i|
      b[off + i] = case kind
                   when 1 then T::MIN
                   when 2 then T::MAX
                   when 3 then extremes[(i * 5 + 3) % extremes.size]
                   when 4 then T.new!(rng.rand(-3..3))
                   else        T.new!(rng.rand(UInt64::MAX))
                   end
    end
    b[off, n]
  end

  def self.dest(t : T.class, n : Int32, salt : Int32) : Slice(T) forall T
    Test::Support.dest_canary(t, n, PAD, salt)
  end

  # Memory that ends at an inaccessible page: a load past the end of a
  # source (a full-width chunk load in a masked tail) crashes the spec.
  def self.guarded : UInt8*
    Test::Support.guarded_end
  end

  def self.isas : Array(String)
    list = [] of String
    list << "sse41" if SIMD::CPU.sse41?
    list << "avx2" if SIMD::CPU.supported?(SIMD::Backend::AVX2)
    list += ["avx512", "avx512m"] if SIMD::CPU.avx512?
    list
  end
end

# `dests` lists each destination's element type; `sources` each source's
# element type and lane count (1 for a plain source).
private macro lanes(name, dests, sources)
  it "{{name.id}} matches the scalar projection and writes nothing past its destinations" do
    rng = Random.new(66)
    Test::Deinterleave::LENGTHS.each do |n|
      {0, 1, 3}.each do |off|
        (0..4).each do |kind|
          {% for s, i in sources %}
            s{{i}} = Test::Deinterleave.buf({{s[0]}}, kind, n * {{s[1]}}, off, rng, {{i}}.odd?)
          {% end %}
          {% for t, i in dests %}
            w{{i}} = Test::Deinterleave.dest({{t}}, n, {{i * 13 + 5}})
          {% end %}
          want = Test::Deinterleave::Kernels.{{name.id}}_ref({% for t, i in dests %}w{{i}}[0, n], {% end %}{% for s, i in sources %}{{",".id if i > 0}}s{{i}}{% end %})
          Test::Deinterleave.isas.each do |isa|
            {% for t, i in dests %}
              g{{i}} = Test::Deinterleave.dest({{t}}, n, {{i * 13 + 5}})
            {% end %}
            Test::Support.poison_for_cpu
            got = case isa
                  {% for isa in %w(sse41 avx2 avx512) %}
                    when {{isa}} then Test::Deinterleave::Kernels.{{name.id}}_{{isa.id}}({% for t, i in dests %}g{{i}}[0, n], {% end %}{% for s, i in sources %}{{",".id if i > 0}}s{{i}}{% end %})
                  {% end %}
                  else Test::Deinterleave::Kernels.{{name.id}}_avx512m({% for t, i in dests %}g{{i}}[0, n], {% end %}{% for s, i in sources %}{{",".id if i > 0}}s{{i}}{% end %})
                  end
            got.should eq(want), "{{name.id}} result #{isa} n=#{n} off=#{off} kind=#{kind}"
            {% for t, i in dests %}
              g{{i}}.should eq(w{{i}}), "{{name.id}} destination {{i}} #{isa} n=#{n} off=#{off} kind=#{kind}"
            {% end %}
          end
        end
      end
    end
  end
end

{% if flag?(:x86_64) %}
  describe "deinterleaving kernels" do
    lanes :rgb, [UInt8, UInt8, UInt8], [{UInt8, 3}]
    lanes :rgba, [UInt8, UInt8, UInt8, UInt8], [{UInt8, 4}]
    lanes :iq, [Int16, Int16, Int16], [{Int16, 2}]
    lanes :pick, [UInt32], [{UInt32, 1}, {UInt32, 4}]
    lanes :mix3, [UInt16, UInt8], [{UInt16, 3}, {UInt8, 1}]
    lanes :two, [Int32], [{Int32, 2}, {Int32, 3}]
    lanes :eqcount, [] of Nil, [{UInt8, 3}]
    lanes :minlane, [] of Nil, [{Int16, 3}]
    lanes :dotlanes, [] of Nil, [{Int32, 2}]

    it "reads and writes nothing past sources and destinations that end at an inaccessible page" do
      ends = Array.new(5) { Test::Deinterleave.guarded }
      rng = Random.new(662)
      (1..200).each do |n|
        inp = Bytes.new(ends[0] - 3 * n, 3 * n)
        inp.each_index { |i| inp[i] = rng.rand(256).to_u8 }
        q = Slice(Int16).new((ends[4] - 4 * n).as(Int16*), 2 * n)
        q.each_index { |i| q[i] = rng.rand(65536).to_u16!.to_i16! }
        wr = Bytes.new(n); wg = Bytes.new(n); wb = Bytes.new(n)
        Test::Deinterleave::Kernels.rgb_ref(wr, wg, wb, inp)
        wi = Slice(Int16).new(n); wq = Slice(Int16).new(n); wd = Slice(Int16).new(n)
        Test::Deinterleave::Kernels.iq_ref(wi, wq, wd, q)
        Test::Deinterleave.isas.each do |isa|
          r = Bytes.new(ends[1] - n, n); g = Bytes.new(ends[2] - n, n); b = Bytes.new(ends[3] - n, n)
          case isa
          when "sse41"  then Test::Deinterleave::Kernels.rgb_sse41(r, g, b, inp)
          when "avx2"   then Test::Deinterleave::Kernels.rgb_avx2(r, g, b, inp)
          when "avx512" then Test::Deinterleave::Kernels.rgb_avx512(r, g, b, inp)
          else               Test::Deinterleave::Kernels.rgb_avx512m(r, g, b, inp)
          end
          {r, g, b}.should eq({wr, wg, wb}), "rgb #{isa} n=#{n}"
          i = Slice(Int16).new((ends[1] - 2 * n).as(Int16*), n); qq = Slice(Int16).new((ends[2] - 2 * n).as(Int16*), n); d = Slice(Int16).new((ends[3] - 2 * n).as(Int16*), n)
          case isa
          when "sse41"  then Test::Deinterleave::Kernels.iq_sse41(i, qq, d, q)
          when "avx2"   then Test::Deinterleave::Kernels.iq_avx2(i, qq, d, q)
          when "avx512" then Test::Deinterleave::Kernels.iq_avx512(i, qq, d, q)
          else               Test::Deinterleave::Kernels.iq_avx512m(i, qq, d, q)
          end
          {i, qq, d}.should eq({wi, wq, wd}), "iq #{isa} n=#{n}"
        end
      end
    end

    it "the scalar projection reads lane l of element i at i * lanes + l" do
      inp = Bytes.new(12) { |i| i.to_u8 }
      r = Bytes.new(4); g = Bytes.new(4); b = Bytes.new(4)
      Test::Deinterleave::Kernels.rgb_ref(r, g, b, inp)
      {r, g, b}.should eq({Bytes[0, 3, 6, 9], Bytes[1, 4, 7, 10], Bytes[2, 5, 8, 11]})
    end
  end
{% end %}

describe "deinterleaving families" do
  it "Auto and each x86 backend match the Scalar backend" do
    rng = Random.new(660)
    backends = [SIMD::Backend::Auto]
    backends << SIMD::Backend::SSE2 if SIMD::CPU.supported?(SIMD::Backend::SSE2)
    backends << SIMD::Backend::AVX2 if SIMD::CPU.supported?(SIMD::Backend::AVX2)
    gen = SIMD::X86::Family::Generated
    ((0..200).to_a + [1000, 4097, 70000]).each do |n|
      b3 = Test::Deinterleave.buf(UInt8, n.odd? ? 3 : 0, 3 * n, 1, rng, true)
      u16 = Test::Deinterleave.buf(UInt16, 0, n, 0, rng, false)
      u16x4 = Test::Deinterleave.buf(UInt16, n % 3 == 0 ? 3 : 0, 4 * n, 2, rng, true)
      b2 = Test::Deinterleave.buf(UInt8, n % 5 == 0 ? 2 : 0, 2 * n, 1, rng, false)
      wr = Bytes.new(n); wg = Bytes.new(n); wb = Bytes.new(n)
      gen.deint_rgb(wr, wg, wb, b3, backend: SIMD::Backend::Scalar)
      wm = Slice(UInt16).new(n)
      gen.deint_mix(wm, u16, u16x4, backend: SIMD::Backend::Scalar)
      wd = gen.deint_dot(b2, backend: SIMD::Backend::Scalar)
      backends.each do |be|
        Test::Support.poison_for_cpu
        gr = Bytes.new(n); gg = Bytes.new(n); gb = Bytes.new(n)
        gen.deint_rgb(gr, gg, gb, b3, backend: be)
        {gr, gg, gb}.should eq({wr, wg, wb}), "rgb #{be} n=#{n}"
        gm = Slice(UInt16).new(n)
        gen.deint_mix(gm, u16, u16x4, backend: be)
        gm.should eq(wm), "mix #{be} n=#{n}"
        gen.deint_dot(b2, backend: be).should eq(wd), "dot #{be} n=#{n}"
      end
    end
  end

  it "writes in place over a plain source of the same element size" do
    rng = Random.new(661)
    gen = SIMD::X86::Family::Generated
    [0, 1, 7, 8, 33, 129, 1000, 4097].each do |n|
      a = Slice(UInt16).new(n) { rng.rand(65536).to_u16 }
      q = Slice(UInt16).new(4 * n) { rng.rand(65536).to_u16 }
      want = Slice(UInt16).new(n) { |i| a[i] &+ q[4 * i + 3] }
      [SIMD::Backend::Auto, SIMD::Backend::Scalar].each do |be|
        x = a.dup
        gen.deint_mix(x, x, q, backend: be)
        x.should eq(want), "in place #{be} n=#{n}"
      end
    end
  end

  it "rejects lengths that do not fit the interleave and destinations over an interleaved source" do
    gen = SIMD::X86::Family::Generated
    expect_raises(ArgumentError, /not a multiple of its lane count/) { gen.deint_rgb(Bytes.new(3), Bytes.new(3), Bytes.new(3), Bytes.new(10)) }
    expect_raises(ArgumentError, /destination length mismatch/) { gen.deint_rgb(Bytes.new(3), Bytes.new(4), Bytes.new(3), Bytes.new(9)) }
    expect_raises(ArgumentError, /source length mismatch/) { gen.deint_mix(Slice(UInt16).new(4), Slice(UInt16).new(4), Slice(UInt16).new(15)) }
    expect_raises(ArgumentError, /not a multiple of its lane count/) { gen.deint_dot(Bytes.new(7)) }
    buf = Bytes.new(30)
    expect_raises(ArgumentError, /overlaps an interleaved source/) { gen.deint_rgb(buf[0, 10], Bytes.new(10), Bytes.new(10), buf) }
    expect_raises(ArgumentError, /overlaps an interleaved source/) { gen.deint_rgb(Bytes.new(10), Bytes.new(10), buf[20, 10], buf) }
    q = Slice(UInt16).new(16)
    expect_raises(ArgumentError, /overlaps an interleaved source/) { gen.deint_mix(q[0, 4], Slice(UInt16).new(4), q) }
    d = Bytes.new(10)
    expect_raises(ArgumentError, /destinations overlap/) { gen.deint_rgb(d, d, Bytes.new(10), Bytes.new(30)) }
    expect_raises(ArgumentError, /read-only/) { gen.deint_rgb(Bytes.new(2), Bytes.new(2, read_only: true), Bytes.new(2), Bytes.new(6)) }
    a = Slice(UInt16).new(8)
    expect_raises(ArgumentError, /partial overlap/) { gen.deint_mix(a[0, 4], a[2, 4], Slice(UInt16).new(16)) }
  end
end
