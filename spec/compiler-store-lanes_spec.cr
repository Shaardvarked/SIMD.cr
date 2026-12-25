require "./spec-helper"
require "../src/SIMD/compiler"
require "./support/register-poison"
require "./support/canary-buffers"
require "./support/guard-page"

# Interleaving stores, store_lanes(:dst, p0, p1[, p2[, p3]]), which writes
# element i of plane l at dst[i * k + l]. Every kernel below is compiled for
# each ISA that can run it (:sse2 for two and four planes, :sse41, :avx2,
# :avx512 and :avx512 with masked_tail: 1, which an interleaving kernel turns
# off) and must match its scalar projection in every destination and result,
# over plane lengths 0-300 and longer, at offsets into buffers whose elements
# past the end are extreme values, and must not write past any destination.
# zmm0-zmm31 and k1-k7 (ymm0-ymm15 with AVX2 only, xmm0-xmm15 below that) are
# set to all-ones before each call.
module Test::Lanes::Kernels
  macro g(name, params, element_type, sse2 = true, &block)
    {% for isa in (sse2 ? [:sse2, :sse41, :avx2, :avx512] : [:sse41, :avx2, :avx512]) %}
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
  # Byte pairs, triples (RGB) and quads (RGBA).
  g :p2, {dst: Bytes, input: Bytes, src_b: Bytes}, UInt8 do
    a = load(:input)
    b = load(:src_b)
    store_lanes(:dst, a, b)
  end
  g :p3, {dst: Bytes, input: Bytes, src_g: Bytes, src_b: Bytes}, UInt8, false do
    r = load(:input)
    g = load(:src_g)
    b = load(:src_b)
    store_lanes(:dst, r, g, b)
  end
  g :p4, {dst: Bytes, input: Bytes, src_g: Bytes, src_b: Bytes, src_a: Bytes}, UInt8 do
    r = load(:input)
    g = load(:src_g)
    b = load(:src_b)
    a = load(:src_a)
    store_lanes(:dst, r, g, b, a)
  end
  # RGBA to BGRA, read with load_lane and written with store_lanes.
  g :swap, {dst: Bytes, input: Bytes}, UInt8, false do
    r = load_lane(:input, 0, 4)
    g = load_lane(:input, 1, 4)
    b = load_lane(:input, 2, 4)
    a = load_lane(:input, 3, 4)
    store_lanes(:dst, b, g, r, a)
  end
  # Premultiplied alpha on RGB with a fourth source: a computed plane.
  g :premul, {dst: Bytes, input: Bytes, src_g: Bytes, src_b: Bytes, src_a: Bytes}, UInt8, false do
    r = load(:input)
    g = load(:src_g)
    b = load(:src_b)
    a = load(:src_a)
    pr = min_value(r, a)
    pg = min_value(g, a)
    pb = min_value(b, a)
    store_lanes(:dst, pr, pg, pb)
  end
  # UInt16 triples with a computed plane, Int16 quads.
  g :p3w, {dst: Slice(UInt16), input: Slice(UInt16), src_g: Slice(UInt16), src_b: Slice(UInt16)}, UInt16, false do
    r = load(:input)
    g = load(:src_g)
    b = load(:src_b)
    s = add_wrap(r, b)
    store_lanes(:dst, r, g, s)
  end
  g :p2w, {dst: Slice(Int16), input: Slice(Int16), src_b: Slice(Int16)}, Int16 do
    i = load(:input)
    q = load(:src_b)
    d = sub_wrap(i, q)
    store_lanes(:dst, i, d)
  end
  g :p4w, {dst: Slice(Int16), input: Slice(Int16), src_g: Slice(Int16), src_b: Slice(Int16), src_a: Slice(Int16)}, Int16 do
    r = load(:input)
    g = load(:src_g)
    b = load(:src_b)
    a = load(:src_a)
    store_lanes(:dst, r, g, b, a)
  end
  # An interleaved pair, a plain sum plane and a widening sum of it.
  SIMD::Kernel::Compiler.compile :mixed_ref, :sse2, scalar_only: true, params: {dst: Bytes, dst_s: Bytes, input: Bytes, src_b: Bytes}, element_type: UInt8 do
    a = load(:input)
    b = load(:src_b)
    s = add_wrap(a, b)
    store_lanes(:dst, a, b)
    store(:dst_s, s)
    sum_widen(s)
  end
  {% for isa in [:sse2, :sse41, :avx2, :avx512] %}
    SIMD::Kernel::Compiler.compile :mixed_{{isa.id}}, {{isa}}, params: {dst: Bytes, dst_s: Bytes, input: Bytes, src_b: Bytes}, element_type: UInt8 do
      a = load(:input)
      b = load(:src_b)
      s = add_wrap(a, b)
      store_lanes(:dst, a, b)
      store(:dst_s, s)
      sum_widen(s)
    end
  {% end %}
  # 32-bit pairs, triples and quads.
  g :p2d, {dst: Slice(UInt32), input: Slice(UInt32), src_b: Slice(UInt32)}, UInt32 do
    a = load(:input)
    b = load(:src_b)
    store_lanes(:dst, a, b)
  end
  g :p3d, {dst: Slice(Int32), input: Slice(Int32), src_g: Slice(Int32), src_b: Slice(Int32)}, Int32, false do
    r = load(:input)
    g = load(:src_g)
    b = load(:src_b)
    store_lanes(:dst, r, g, b)
  end
  g :p4d, {dst: Slice(UInt32), input: Slice(UInt32), src_g: Slice(UInt32), src_b: Slice(UInt32), src_a: Slice(UInt32)}, UInt32 do
    r = load(:input)
    g = load(:src_g)
    b = load(:src_b)
    a = load(:src_a)
    store_lanes(:dst, r, g, b, a)
  end
  {% end %}
end

module SIMD::X86::Family::Generated
  SIMD::Kernel::Compiler.compile_family :store_lanes_rgba, params: {dst: Bytes, input: Bytes, src_g: Bytes, src_b: Bytes, src_a: Bytes}, element_type: UInt8 do
    r = load(:input)
    g = load(:src_g)
    b = load(:src_b)
    a = load(:src_a)
    store_lanes(:dst, r, g, b, a)
  end
  SIMD::Kernel::Compiler.compile_family :store_lanes_rgb, params: {dst: Bytes, input: Bytes, src_g: Bytes, src_b: Bytes}, element_type: UInt8 do
    r = load(:input)
    g = load(:src_g)
    b = load(:src_b)
    store_lanes(:dst, r, g, b)
  end
  SIMD::Kernel::Compiler.compile_family :store_lanes_iq, params: {dst: Slice(Int16), input: Slice(Int16), src_b: Slice(Int16)}, element_type: Int16 do
    i = load(:input)
    q = load(:src_b)
    store_lanes(:dst, i, q)
  end
  SIMD::Kernel::Compiler.compile_family :store_lanes_swap, params: {dst: Bytes, input: Bytes}, element_type: UInt8 do
    r = load_lane(:input, 0, 4)
    g = load_lane(:input, 1, 4)
    b = load_lane(:input, 2, 4)
    a = load_lane(:input, 3, 4)
    store_lanes(:dst, b, g, r, a)
  end
end

module Test::Lanes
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

  # Memory that ends at an inaccessible page.
  def self.guarded : UInt8*
    Test::Support.guarded_end
  end

  def self.isas(sse2 : Bool) : Array(String)
    list = [] of String
    list << "sse2" if sse2
    list << "sse41" if SIMD::CPU.sse41?
    list << "avx2" if SIMD::CPU.supported?(SIMD::Backend::AVX2)
    list += ["avx512", "avx512m"] if SIMD::CPU.avx512?
    list
  end
end

# `dest` is the destination's element type and lane count; `sources` each
# source's element type and lane count (1 for a plain source).
private macro interleave(name, dest, sources, sse2 = true)
  it "{{name.id}} matches the scalar projection and writes nothing past its destination" do
    rng = Random.new(68)
    Test::Lanes::LENGTHS.each do |n|
      {0, 1, 3}.each do |off|
        (0..4).each do |kind|
          {% for s, i in sources %}
            s{{i}} = Test::Lanes.buf({{s[0]}}, kind, n * {{s[1]}}, off, rng, {{i}}.odd?)
          {% end %}
          w = Test::Lanes.dest({{dest[0]}}, n * {{dest[1]}}, 5)
          Test::Lanes::Kernels.{{name.id}}_ref(w[0, n * {{dest[1]}}], {% for s, i in sources %}{{",".id if i > 0}}s{{i}}{% end %})
          Test::Lanes.isas({{sse2}}).each do |isa|
            got = Test::Lanes.dest({{dest[0]}}, n * {{dest[1]}}, 5)
            Test::Support.poison_for_cpu
            case isa
            {% if sse2 %}
              when "sse2" then Test::Lanes::Kernels.{{name.id}}_sse2(got[0, n * {{dest[1]}}], {% for s, i in sources %}{{",".id if i > 0}}s{{i}}{% end %})
            {% end %}
            {% for isa in %w(sse41 avx2 avx512) %}
              when {{isa}} then Test::Lanes::Kernels.{{name.id}}_{{isa.id}}(got[0, n * {{dest[1]}}], {% for s, i in sources %}{{",".id if i > 0}}s{{i}}{% end %})
            {% end %}
            else Test::Lanes::Kernels.{{name.id}}_avx512m(got[0, n * {{dest[1]}}], {% for s, i in sources %}{{",".id if i > 0}}s{{i}}{% end %})
            end
            got.should eq(w), "{{name.id}} #{isa} n=#{n} off=#{off} kind=#{kind}"
          end
        end
      end
    end
  end
end

{% if flag?(:x86_64) %}
  describe "interleaving store kernels" do
    interleave :p2, {UInt8, 2}, [{UInt8, 1}, {UInt8, 1}]
    interleave :p3, {UInt8, 3}, [{UInt8, 1}, {UInt8, 1}, {UInt8, 1}], false
    interleave :p4, {UInt8, 4}, [{UInt8, 1}, {UInt8, 1}, {UInt8, 1}, {UInt8, 1}]
    interleave :swap, {UInt8, 4}, [{UInt8, 4}], false
    interleave :premul, {UInt8, 3}, [{UInt8, 1}, {UInt8, 1}, {UInt8, 1}, {UInt8, 1}], false
    interleave :p3w, {UInt16, 3}, [{UInt16, 1}, {UInt16, 1}, {UInt16, 1}], false
    interleave :p2w, {Int16, 2}, [{Int16, 1}, {Int16, 1}]
    interleave :p4w, {Int16, 4}, [{Int16, 1}, {Int16, 1}, {Int16, 1}, {Int16, 1}]
    interleave :p2d, {UInt32, 2}, [{UInt32, 1}, {UInt32, 1}]
    interleave :p3d, {Int32, 3}, [{Int32, 1}, {Int32, 1}, {Int32, 1}], false
    interleave :p4d, {UInt32, 4}, [{UInt32, 1}, {UInt32, 1}, {UInt32, 1}, {UInt32, 1}]

    it "an interleaved store beside a plain store and a reduction matches the scalar projection" do
      rng = Random.new(683)
      Test::Lanes::LENGTHS.each do |n|
        a = Test::Lanes.buf(UInt8, n % 5, n, 1, rng, true)
        b = Test::Lanes.buf(UInt8, 0, n, 2, rng, false)
        wd = Test::Lanes.dest(UInt8, 2 * n, 5); ws = Test::Lanes.dest(UInt8, n, 9)
        want = Test::Lanes::Kernels.mixed_ref(wd[0, 2 * n], ws[0, n], a, b)
        Test::Lanes.isas(true).each do |isa|
          gd = Test::Lanes.dest(UInt8, 2 * n, 5); gs = Test::Lanes.dest(UInt8, n, 9)
          Test::Support.poison_for_cpu
          got = case isa
                when "sse2"  then Test::Lanes::Kernels.mixed_sse2(gd[0, 2 * n], gs[0, n], a, b)
                when "sse41" then Test::Lanes::Kernels.mixed_sse41(gd[0, 2 * n], gs[0, n], a, b)
                when "avx2"  then Test::Lanes::Kernels.mixed_avx2(gd[0, 2 * n], gs[0, n], a, b)
                else              Test::Lanes::Kernels.mixed_avx512(gd[0, 2 * n], gs[0, n], a, b)
                end
          {got, gd, gs}.should eq({want, wd, ws}), "mixed #{isa} n=#{n}"
        end
      end
    end

    it "swaps in place: the destination may be the interleaved source" do
      rng = Random.new(681)
      Test::Lanes::LENGTHS.each do |n|
        src = Test::Lanes.buf(UInt8, 0, 4 * n, 0, rng, true)
        want = Bytes.new(4 * n)
        Test::Lanes::Kernels.swap_ref(want, src)
        Test::Lanes.isas(false).each do |isa|
          x = src.dup
          Test::Support.poison_for_cpu
          case isa
          when "sse41"  then Test::Lanes::Kernels.swap_sse41(x, x)
          when "avx2"   then Test::Lanes::Kernels.swap_avx2(x, x)
          when "avx512" then Test::Lanes::Kernels.swap_avx512(x, x)
          else               Test::Lanes::Kernels.swap_avx512m(x, x)
          end
          x.should eq(want), "swap in place #{isa} n=#{n}"
        end
      end
    end

    it "reads and writes nothing past sources and a destination that end at an inaccessible page" do
      ends = Array.new(5) { Test::Lanes.guarded }
      rng = Random.new(682)
      (1..200).each do |n|
        r = Bytes.new(ends[0] - n, n); g = Bytes.new(ends[1] - n, n); b = Bytes.new(ends[2] - n, n)
        {r, g, b}.each { |s| s.each_index { |i| s[i] = rng.rand(256).to_u8 } }
        want = Bytes.new(3 * n)
        Test::Lanes::Kernels.p3_ref(want, r, g, b)
        w4 = Slice(UInt32).new(4 * n)
        q = Slice(UInt32).new((ends[3] - 4 * n).as(UInt32*), n)
        q.each_index { |i| q[i] = rng.rand(UInt32) }
        Test::Lanes::Kernels.p4d_ref(w4, q, q, q, q)
        Test::Lanes.isas(false).each do |isa|
          d = Bytes.new(ends[4] - 3 * n, 3 * n)
          case isa
          when "sse41"  then Test::Lanes::Kernels.p3_sse41(d, r, g, b)
          when "avx2"   then Test::Lanes::Kernels.p3_avx2(d, r, g, b)
          when "avx512" then Test::Lanes::Kernels.p3_avx512(d, r, g, b)
          else               Test::Lanes::Kernels.p3_avx512m(d, r, g, b)
          end
          d.should eq(want), "p3 #{isa} n=#{n}"
          d4 = Slice(UInt32).new((ends[4] - 16 * n).as(UInt32*), 4 * n)
          case isa
          when "sse41"  then Test::Lanes::Kernels.p4d_sse41(d4, q, q, q, q)
          when "avx2"   then Test::Lanes::Kernels.p4d_avx2(d4, q, q, q, q)
          when "avx512" then Test::Lanes::Kernels.p4d_avx512(d4, q, q, q, q)
          else               Test::Lanes::Kernels.p4d_avx512m(d4, q, q, q, q)
          end
          d4.should eq(w4), "p4d #{isa} n=#{n}"
        end
      end
    end

    it "the scalar projection writes plane l of element i at i * k + l" do
      d = Bytes.new(6)
      Test::Lanes::Kernels.p3_ref(d, Bytes[1, 2], Bytes[3, 4], Bytes[5, 6])
      d.should eq(Bytes[1, 3, 5, 2, 4, 6])
      w = Slice(Int16).new(4)
      Test::Lanes::Kernels.p2w_ref(w, Slice(Int16).new(2) { |i| (10 * i + 7).to_i16 }, Slice(Int16).new(2) { |i| (i + 2).to_i16 })
      w.to_a.should eq([7, 5, 17, 14])
    end
  end
{% end %}

# Public helpers make the emitted set observable even without AVX-512 hardware.
{% for planes in [2, 3, 4] %}
  {% for kind, types in {unsigned: {UInt8, UInt8}, signed: {Int8, Int8}, mixed: {UInt8, Int8}} %}
    {% t = types[0] %}
    {% w = types[1] %}
    {% name = "dot#{planes}_#{kind.id}".id %}

    module Test::Lanes::Dots
      SIMD::Kernel::Compiler.compile_family :{{name}}, element_type: {{t}}, private_kernels: false,
        params: {dst: Slice({{t}}), input: Slice({{t}}), src_b: Slice({{t}}), src_w: Slice({{w}})} do
        a = load(:input)
        b = load(:src_b)
        weights = load(:src_w)
        {% if planes == 2 %}
          store_lanes(:dst, a, b)
        {% elsif planes == 3 %}
          store_lanes(:dst, a, b, a)
        {% else %}
          store_lanes(:dst, a, b, a, b)
        {% end %}
        dot_widen(a, weights)
      end
    end

    it "interleaves {{planes}} planes and returns the {{kind.id}} byte dot with default options" do
      family = Test::Lanes::Dots
      {% if flag?(:x86_64) %}
        family.responds_to?(:{{name}}_avx512).should eq({{planes == 3}})
        family.responds_to?(:{{name}}_avx512_vnni).should eq({{planes == 3}})
        family.responds_to?(:{{name}}_avx2_vnni).should eq({{planes == 3}})
      {% end %}
      [0, 1, 21, 31, 32, 63, 64, 65, 129].each do |n|
        a = Slice({{t}}).new(n) { |i| {{t}}.new!(255 - 61 * i) }
        b = Slice({{t}}).new(n) { |i| {{t}}.new!(17 * i) }
        weights = Slice({{w}}).new(n) { |i| {{w}}.new!(37 * i - 128) }
        dot = (0...n).sum(0_i128) { |i| a[i].to_i128 * weights[i] }
        want = Slice({{t}}).new(n * {{planes}} + 2, {{t}}.new(42))
        n.times do |i|
          {{planes}}.times { |j| want[1 + i * {{planes}} + j] = j.even? ? a[i] : b[i] }
        end
        ([SIMD::Backend::Auto] + explicit_backends).each do |backend|
          got = Slice({{t}}).new(want.size, {{t}}.new(42))
          events = SIMD::CPU.capture_dispatch do
            family.{{name}}(got[1, n * {{planes}}], a, b, weights, backend: backend).to_i128.should eq(dot)
          end
          got.should eq(want)
          {% if planes != 3 %}
            events.map(&.ran).should eq(["avx2"]) if backend.avx512?
          {% end %}
        end
      end
    end
  {% end %}
{% end %}

module Test::Lanes::Dots
  SIMD::Kernel::Compiler.compile_family :pair_counts, params: {dst: Bytes, input: Bytes},
    element_type: UInt8, private_kernels: false do
    a = load(:input)
    bits = popcount(a)
    store_lanes(:dst, a, bits)
  end
end

describe "interleaving store families" do
  it "omits the unreachable AVX-512 extension for a two-plane popcount without a dot" do
    family = Test::Lanes::Dots
    family.responds_to?(:pair_counts_avx512_ext).should be_false
    dst = Bytes.new(6)
    family.pair_counts(dst, Bytes[0, 7, 255])
    dst.should eq(Bytes[0, 0, 7, 3, 255, 8])
  end

  {% if flag?(:x86_64) %}
    it "keeps the four-plane Auto cache limit and skips it for explicit AVX2" do
      if SIMD::CPU.features.avx2?
        # Three input planes and four output planes per logical element.
        cutoff = SIMD::CPU.l1d_bytes // 7
        [cutoff, cutoff + 1].each do |n|
          a = Bytes.new(n, 2_u8)
          b = Bytes.new(n, 3_u8)
          dst = Bytes.new(4 * n)
          events = SIMD::CPU.capture_dispatch do
            Test::Lanes::Dots.dot4_unsigned(dst, a, b, b)
            Test::Lanes::Dots.dot4_unsigned(dst, a, b, b, backend: SIMD::Backend::AVX2)
          end
          events.map(&.ran).should eq([n == cutoff ? "avx2" : "sse2", "avx2"])
        end
      end
    end
  {% end %}

  it "Auto and each x86 backend match the Scalar backend" do
    rng = Random.new(680)
    backends = [SIMD::Backend::Auto]
    backends << SIMD::Backend::SSE2 if SIMD::CPU.supported?(SIMD::Backend::SSE2)
    backends << SIMD::Backend::AVX2 if SIMD::CPU.supported?(SIMD::Backend::AVX2)
    gen = SIMD::X86::Family::Generated
    ((0..200).to_a + [1000, 4097, 6145, 70000]).each do |n|
      pl = Array.new(4) { |p| Test::Lanes.buf(UInt8, n % 5 == p ? 3 : 0, n, p, rng, p.odd?) }
      iq = Array.new(2) { |p| Test::Lanes.buf(Int16, 0, n, p, rng, true) }
      px = Test::Lanes.buf(UInt8, 0, 4 * n, 1, rng, false)
      w4 = Bytes.new(4 * n); w3 = Bytes.new(3 * n); wi = Slice(Int16).new(2 * n); ws = Bytes.new(4 * n)
      gen.store_lanes_rgba(w4, pl[0], pl[1], pl[2], pl[3], backend: SIMD::Backend::Scalar)
      gen.store_lanes_rgb(w3, pl[0], pl[1], pl[2], backend: SIMD::Backend::Scalar)
      gen.store_lanes_iq(wi, iq[0], iq[1], backend: SIMD::Backend::Scalar)
      gen.store_lanes_swap(ws, px, backend: SIMD::Backend::Scalar)
      backends.each do |be|
        Test::Support.poison_for_cpu
        g4 = Bytes.new(4 * n); g3 = Bytes.new(3 * n); gi = Slice(Int16).new(2 * n); gs = Bytes.new(4 * n)
        gen.store_lanes_rgba(g4, pl[0], pl[1], pl[2], pl[3], backend: be)
        g4.should eq(w4), "rgba #{be} n=#{n}"
        gen.store_lanes_rgb(g3, pl[0], pl[1], pl[2], backend: be)
        g3.should eq(w3), "rgb #{be} n=#{n}"
        gen.store_lanes_iq(gi, iq[0], iq[1], backend: be)
        gi.should eq(wi), "iq #{be} n=#{n}"
        gen.store_lanes_swap(gs, px, backend: be)
        gs.should eq(ws), "swap #{be} n=#{n}"
        x = px.dup
        gen.store_lanes_swap(x, x, backend: be)
        x.should eq(ws), "swap in place #{be} n=#{n}"
      end
    end
  end

  it "rejects destination lengths that do not fit the interleave and overlapping buffers" do
    gen = SIMD::X86::Family::Generated
    expect_raises(ArgumentError) { gen.store_lanes_rgb(Bytes.new(8), Bytes.new(3), Bytes.new(3), Bytes.new(3)) }
    expect_raises(ArgumentError) { gen.store_lanes_rgb(Bytes.new(9), Bytes.new(3), Bytes.new(4), Bytes.new(3)) }
    expect_raises(ArgumentError) { gen.store_lanes_iq(Slice(Int16).new(5), Slice(Int16).new(3), Slice(Int16).new(3)) }
    expect_raises(ArgumentError) { gen.store_lanes_swap(Bytes.new(8), Bytes.new(12)) }
    buf = Bytes.new(40)
    expect_raises(ArgumentError, /interleaved destination overlaps a source/) { gen.store_lanes_rgb(buf[0, 30], buf[25, 10], Bytes.new(10), Bytes.new(10)) }
    expect_raises(ArgumentError, /interleaved destination overlaps a source/) { gen.store_lanes_rgb(buf[10, 30], buf[5, 10], Bytes.new(10), Bytes.new(10)) }
    expect_raises(ArgumentError, /interleaved destination overlaps a source/) { gen.store_lanes_swap(buf[0, 36], buf[4, 36]) }
    expect_raises(ArgumentError, /read-only/) { gen.store_lanes_iq(Slice(Int16).new(4, read_only: true), Slice(Int16).new(2), Slice(Int16).new(2)) }
  end
end
