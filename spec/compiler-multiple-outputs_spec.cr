require "./spec-helper"
require "../src/SIMD/compiler"
require "./support/register-poison"
require "./support/canary-buffers"

# Integer graphs that store to several destinations (:dst and :dst_<name>, one
# store each), optionally followed by one reduction. Every kernel below is
# compiled for :sse2 (unless it needs SSE4.1), :sse41, :avx2 and :avx512 (both
# the default tail and a masked tail from one element) and must store exactly
# what the scalar projection does, in every destination, over lengths 0-300
# and longer, at offsets into buffers whose elements past the end are extreme
# values, and must not write past any destination. zmm0-zmm31 and k1-k7
# (ymm0-ymm15 with AVX2 only, xmm0-xmm15 below that) are set to all-ones
# before each AVX2 or AVX-512 call.
module Test::Outputs::Kernels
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
    g :two, {dst: Slice(UInt16), dst_diff: Slice(UInt16), input: Slice(UInt16), src_b: Slice(UInt16)}, UInt16 do
      a = load(:input)
      b = load(:src_b)
      s = add_wrap(a, b)
      d = sub_wrap(a, b)
      store(:dst, s)
      store(:dst_diff, d)
    end
    g :three, {dst: Slice(UInt16), dst_lo: Bytes, dst_sat: Bytes, input: Bytes, src_b: Bytes}, UInt16 do
      a = load(:input)
      b = load(:src_b)
      c = mul_wrap(a, b)
      d = shr_const(c, 4)
      store(:dst, c)
      store_trunc(:dst_lo, c)
      store_sat(:dst_sat, d)
    end
    g :nsum, {dst: Slice(Int16), dst_b: Slice(Int8), input: Slice(Int32)}, Int32 do
      a = load(:input)
      store_sat(:dst, a)
      store_trunc(:dst_b, a)
      sum_wrap(a)
    end
    g :mm8, {dst: Bytes, dst_max: Bytes, input: Bytes, src_b: Bytes}, UInt8 do
      a = load(:input)
      b = load(:src_b)
      lo = min_value(a, b)
      hi = max_value(a, b)
      store(:dst, lo)
      store(:dst_max, hi)
    end
    g :sb, {dst: Slice(Int8), dst_x: Slice(Int8), input: Slice(Int8), src_b: Slice(Int8)}, Int8 do
      a = load(:input)
      b = load(:src_b)
      m = cmp_gt_signed(a, b)
      x = choose(m, a, b)
      store(:dst, a)
      store(:dst_x, x)
      count_match(m)
    end
    # Four same-width destinations, one value stored twice: the AVX2 loop
    # groups its stores by destination over two blocks.
    g :tri, {dst: Slice(Int32), dst_d: Slice(Int32), dst_m: Slice(Int32), dst_s: Slice(Int32), input: Slice(Int32), src_b: Slice(Int32)}, Int32 do
      a = load(:input)
      b = load(:src_b)
      s = add_wrap(a, b)
      d = sub_wrap(a, b)
      m = max_value(s, d)
      store(:dst, s)
      store(:dst_d, d)
      store(:dst_m, m)
      store(:dst_s, s)
    end
    g :quad, {dst: Slice(UInt32), dst_h: Slice(UInt16), dst_b: Bytes, dst_s: Slice(Int16), input: Slice(UInt32), src_b: Slice(UInt32)}, UInt32, sse2: false do
      a = load(:input)
      b = load(:src_b)
      c = add_wrap(a, b)
      store(:dst, c)
      store_trunc(:dst_h, a)
      store_trunc(:dst_b, b)
      store_sat(:dst_s, c)
      max_reduce(c)
    end
  {% end %}
end

module SIMD::X86::Family::Generated
  SIMD::Kernel::Compiler.compile_family :multi_sumdiff, params: {dst: Slice(UInt16), dst_diff: Slice(UInt16), input: Slice(UInt16), src_b: Slice(UInt16)}, element_type: UInt16 do
    a = load(:input)
    b = load(:src_b)
    s = add_wrap(a, b)
    d = sub_wrap(a, b)
    store(:dst, s)
    store(:dst_diff, d)
  end
  SIMD::Kernel::Compiler.compile_family :multi_split, params: {dst: Slice(UInt16), dst_lo: Bytes, input: Bytes, src_b: Bytes}, element_type: UInt16 do
    a = load(:input)
    b = load(:src_b)
    c = mul_wrap(a, b)
    d = shr_const(c, 8)
    store(:dst, c)
    store_trunc(:dst_lo, d)
  end
  SIMD::Kernel::Compiler.compile_family :multi_nsum, params: {dst: Slice(Int16), dst_b: Slice(Int8), input: Slice(Int32)}, element_type: Int32 do
    a = load(:input)
    store_sat(:dst, a)
    store_trunc(:dst_b, a)
    sum_wrap(a)
  end
end

module Test::Outputs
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

  # A destination with a recognisable pattern past its end.
  def self.dest(t : T.class, n : Int32, salt : Int32) : Slice(T) forall T
    Test::Support.dest_canary(t, n, PAD, salt)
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

# `dests` lists each destination's element type, `sources` each source's.
# The whole destination buffer, past the end included, must match.
private macro multi(name, dests, sources, sse2 = true)
  it "{{name.id}} matches the scalar projection in every destination and writes nothing past them" do
    rng = Random.new(65)
    Test::Outputs::LENGTHS.each do |n|
      {0, 1, 3}.each do |off|
        (0..4).each do |kind|
          {% for t, i in sources %}
            s{{i}} = Test::Outputs.buf({{t}}, kind == 3 && {{i}} == 1 ? 0 : kind, n, off, rng, {{i}}.odd?)
          {% end %}
          {% for t, i in dests %}
            w{{i}} = Test::Outputs.dest({{t}}, n, {{i * 13 + 5}})
          {% end %}
          want = Test::Outputs::Kernels.{{name.id}}_ref({% for t, i in dests %}w{{i}}[0, n], {% end %}{% for t, i in sources %}{{",".id if i > 0}}s{{i}}{% end %})
          Test::Outputs.isas({{sse2}}).each do |isa|
            {% for t, i in dests %}
              g{{i}} = Test::Outputs.dest({{t}}, n, {{i * 13 + 5}})
            {% end %}
            Test::Support.poison_for_cpu unless isa == "sse2"
            got = case isa
                  {% for isa in %w(sse2 sse41 avx2 avx512) %}
                    {% unless isa == "sse2" && !sse2 %}
                      when {{isa}} then Test::Outputs::Kernels.{{name.id}}_{{isa.id}}({% for t, i in dests %}g{{i}}[0, n], {% end %}{% for t, i in sources %}{{",".id if i > 0}}s{{i}}{% end %})
                    {% end %}
                  {% end %}
                  else Test::Outputs::Kernels.{{name.id}}_avx512m({% for t, i in dests %}g{{i}}[0, n], {% end %}{% for t, i in sources %}{{",".id if i > 0}}s{{i}}{% end %})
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
  describe "multiple-output kernels" do
    multi :two, [UInt16, UInt16], [UInt16, UInt16]
    multi :three, [UInt16, UInt8, UInt8], [UInt8, UInt8]
    multi :nsum, [Int16, Int8], [Int32]
    multi :mm8, [UInt8, UInt8], [UInt8, UInt8]
    multi :sb, [Int8, Int8], [Int8, Int8]
    multi :tri, [Int32, Int32, Int32, Int32], [Int32, Int32]
    multi :quad, [UInt32, UInt16, UInt8, Int16], [UInt32, UInt32], sse2: false

    it "computes each destination from the graph's values" do
      a = Slice[1_u16, 65535_u16, 300_u16]
      b = Slice[2_u16, 1_u16, 400_u16]
      s = Slice(UInt16).new(3)
      d = Slice(UInt16).new(3)
      Test::Outputs::Kernels.two_sse2(s, d, a, b)
      s.should eq(Slice[3_u16, 0_u16, 700_u16])
      d.should eq(Slice[65535_u16, 65534_u16, 65436_u16])
    end
  end
{% end %}

describe "multiple-output families" do
  it "Auto and each x86 backend match the Scalar backend" do
    rng = Random.new(650)
    backends = [SIMD::Backend::Auto]
    backends << SIMD::Backend::SSE2 if SIMD::CPU.supported?(SIMD::Backend::SSE2)
    backends << SIMD::Backend::AVX2 if SIMD::CPU.supported?(SIMD::Backend::AVX2)
    gen = SIMD::X86::Family::Generated
    ((0..200).to_a + [1000, 4097, 70000]).each do |n|
      u16a = Test::Outputs.buf(UInt16, n.odd? ? 3 : 0, n, 1, rng, true)
      u16b = Test::Outputs.buf(UInt16, 0, n, 0, rng, false)
      u8a = Test::Outputs.buf(UInt8, 0, n, 2, rng, true)
      u8b = Test::Outputs.buf(UInt8, n.even? ? 3 : 0, n, 0, rng, false)
      i32 = Test::Outputs.buf(Int32, n % 3 == 0 ? 3 : 0, n, 1, rng, true)
      ws = Slice(UInt16).new(n); wd = Slice(UInt16).new(n)
      gen.multi_sumdiff(ws, wd, u16a, u16b, backend: SIMD::Backend::Scalar)
      ww = Slice(UInt16).new(n); wl = Bytes.new(n)
      gen.multi_split(ww, wl, u8a, u8b, backend: SIMD::Backend::Scalar)
      wn = Slice(Int16).new(n); wb = Slice(Int8).new(n)
      wsum = gen.multi_nsum(wn, wb, i32, backend: SIMD::Backend::Scalar)
      backends.each do |be|
        Test::Support.poison_for_cpu
        gs = Slice(UInt16).new(n); gd = Slice(UInt16).new(n)
        gen.multi_sumdiff(gs, gd, u16a, u16b, backend: be)
        {gs, gd}.should eq({ws, wd}), "sumdiff #{be} n=#{n}"
        gw = Slice(UInt16).new(n); gl = Bytes.new(n)
        gen.multi_split(gw, gl, u8a, u8b, backend: be)
        {gw, gl}.should eq({ww, wl}), "split #{be} n=#{n}"
        gn = Slice(Int16).new(n); gb = Slice(Int8).new(n)
        gen.multi_nsum(gn, gb, i32, backend: be).should eq(wsum), "nsum sum #{be} n=#{n}"
        {gn, gb}.should eq({wn, wb}), "nsum #{be} n=#{n}"
      end
    end
  end

  it "writes in place when a destination is exactly a source" do
    rng = Random.new(651)
    gen = SIMD::X86::Family::Generated
    [0, 1, 7, 8, 33, 129, 1000, 4097].each do |n|
      a = Slice(UInt16).new(n) { rng.rand(65536).to_u16 }
      b = Slice(UInt16).new(n) { rng.rand(65536).to_u16 }
      want_s = Slice(UInt16).new(n) { |i| a[i] &+ b[i] }
      want_d = Slice(UInt16).new(n) { |i| a[i] &- b[i] }
      [SIMD::Backend::Auto, SIMD::Backend::Scalar].each do |be|
        x = a.dup; y = b.dup
        gen.multi_sumdiff(x, y, x, y, backend: be)
        {x, y}.should eq({want_s, want_d}), "in place #{be} n=#{n}"
      end
    end
  end

  it "rejects overlapping destinations, partial overlaps, mismatched lengths and read-only destinations" do
    gen = SIMD::X86::Family::Generated
    a = Slice(UInt16).new(16)
    b = Slice(UInt16).new(16)
    shared = Slice(UInt16).new(16)
    expect_raises(ArgumentError, /destinations overlap/) { gen.multi_sumdiff(shared, shared, a, b) }
    big = Slice(UInt16).new(24)
    expect_raises(ArgumentError, /destinations overlap/) { gen.multi_sumdiff(big[0, 16], big[8, 16], a, b) }
    expect_raises(ArgumentError, /partial overlap/) { gen.multi_sumdiff(big[0, 16], Slice(UInt16).new(16), big[4, 16], b) }
    expect_raises(ArgumentError, /destination length mismatch/) { gen.multi_sumdiff(Slice(UInt16).new(16), Slice(UInt16).new(15), a, b) }
    expect_raises(ArgumentError, /read-only/) { gen.multi_sumdiff(Slice(UInt16).new(16), Slice(UInt16).new(16, read_only: true), a, b) }
    wide = Slice(UInt16).new(16)
    expect_raises(ArgumentError, /another element size/) do
      gen.multi_split(wide, Bytes.new(16), wide.to_unsafe_bytes[0, 16], Bytes.new(16))
    end
  end
end
