require "./spec-helper"
require "../src/SIMD/compiler"
require "./support/register-poison"
require "./support/guard-page"

# Int8 graphs and u8 x i8 dot products. Every kernel below is compiled for
# :sse2, :sse41, :avx2 and :avx512 (masked tail from one element), the dot
# products also as vpdpbusd kernels (AVX-VNNI on ymm, AVX512-VNNI on zmm), and
# each must return exactly what the scalar projection returns over lengths
# 0-300 and across the VNNI chunk folds, at offsets 0, 1 and 3 (stores: 0 and
# 2) into buffers whose bytes past the end are extreme values (a read past the
# end changes the result), with the extreme products (-128 * -128, -128 * 127,
# 255 * -128) in the data. zmm0-zmm31 and k1-k7 (ymm0-ymm15 with AVX2 only,
# xmm0-xmm15 below that) are set to all-ones before each AVX-512 or AVX2 call,
# and a store must not write past dst.
module Test::Signed8::Kernels
  macro g(name, params, element_type = Int8, vnni = false, &block)
    {% for isa in [:sse2, :sse41, :avx2] %}
      SIMD::Kernel::Compiler.compile :{{name.id}}_{{isa.id}}, {{isa}}, params: {{params}}, element_type: {{element_type}} do
        {{block.body}}
      end
    {% end %}
    SIMD::Kernel::Compiler.compile :{{name.id}}_avx512, :avx512, masked_tail: 1, params: {{params}}, element_type: {{element_type}} do
      {{block.body}}
    end
    {% if vnni %}
      SIMD::Kernel::Compiler.compile :{{name.id}}_avx2_vnni, :avx2, vnni: true, params: {{params}}, element_type: {{element_type}} do
        {{block.body}}
      end
      SIMD::Kernel::Compiler.compile :{{name.id}}_avx512_vnni, :avx512, vnni: true, masked_tail: 1, params: {{params}}, element_type: {{element_type}} do
        {{block.body}}
      end
    {% end %}
    SIMD::Kernel::Compiler.compile :{{name.id}}_ref, :sse2, scalar_only: true, params: {{params}}, element_type: {{element_type}} do
      {{block.body}}
    end
  end

  {% if flag?(:x86_64) %}
    g :dot, {input: Slice(Int8), src_b: Slice(Int8)}, Int8, true do
      x = load(:input)
      y = load(:src_b)
      dot_widen(x, y)
    end

    # Both operands are the same register.
    g :square, {input: Slice(Int8)}, Int8, true do
      x = load(:input)
      dot_widen(x, x)
    end

    # Computed operands: the masked tail must zero both past the end.
    g :dot_computed, {input: Slice(Int8), src_b: Slice(Int8)}, Int8, true do
      x = load(:input)
      y = load(:src_b)
      s = add_sat(x, y)
      m = max_value(x, y)
      dot_widen(s, m)
    end

    # u8 x i8: the signed source may be written first or second.
    g :mixed, {input: Bytes, src_w: Slice(Int8)}, UInt8, true do
      x = load(:input)
      w = load(:src_w)
      dot_widen(x, w)
    end

    g :mixed_swapped, {input: Bytes, src_w: Slice(Int8)}, UInt8, true do
      x = load(:input)
      w = load(:src_w)
      dot_widen(w, x)
    end

    g :mixed_computed, {input: Bytes, src_b: Bytes, src_w: Slice(Int8)}, UInt8, true do
      x = load(:input)
      y = load(:src_b)
      w = load(:src_w)
      a = avg_round(x, y)
      dot_widen(a, w)
    end

    g :sum, {input: Slice(Int8)} do
      x = load(:input)
      sum_widen(x)
    end

    g :sum_wrapped, {input: Slice(Int8)} do
      x = load(:input)
      sum_wrap(x)
    end

    g :minimum, {input: Slice(Int8)} do
      x = load(:input)
      min_reduce(x)
    end

    g :maximum, {input: Slice(Int8), src_b: Slice(Int8)} do
      x = load(:input)
      y = load(:src_b)
      d = sub_sat(x, y)
      max_reduce(d)
    end

    g :below, {input: Slice(Int8), src_b: Slice(Int8)} do
      x = load(:input)
      y = load(:src_b)
      lt = cmp_lt_signed(x, y)
      count_match(lt)
    end

    g :first_above, {input: Slice(Int8), src_b: Slice(Int8)} do
      x = load(:input)
      y = load(:src_b)
      gt = cmp_gt_signed(x, y)
      first_match(gt)
    end

    # Saturating, extrema, clamp, range, compare, select and multiply.
    g :mix, {dst: Slice(Int8), input: Slice(Int8), src_b: Slice(Int8), lo: Int8, hi: Int8} do
      x = load(:input)
      y = load(:src_b)
      s = add_sat(x, y)
      d = sub_sat(x, y)
      c = clamp_value(s, d, y)
      m = max_value(c, x)
      n = min_value(m, y)
      inr = between(n, :lo, :hi)
      lt = cmp_lt_signed(x, y)
      any = mask_or(inr, lt)
      p = mul_wrap(x, y)
      o = choose(any, n, p)
      store(:dst, o)
    end

    g :wrap, {dst: Slice(Int8), input: Slice(Int8), src_b: Slice(Int8)} do
      x = load(:input)
      y = load(:src_b)
      s = add_wrap(x, y)
      t = sub_wrap(s, y)
      e = cmp_eq(t, x)
      u = bit_xor(s, y)
      v = choose(e, u, t)
      store(:dst, v)
    end
  {% end %}
end

module SIMD::X86::Family::Generated
  SIMD::Kernel::Compiler.compile_family :i8_dot, params: {input: Slice(Int8), src_b: Slice(Int8)}, element_type: Int8, private_kernels: false do
    x = load(:input)
    y = load(:src_b)
    dot_widen(x, y)
  end
  SIMD::Kernel::Compiler.compile_family :i8_mixed, params: {input: Bytes, src_w: Slice(Int8)}, private_kernels: false do
    x = load(:input)
    w = load(:src_w)
    dot_widen(x, w)
  end
  SIMD::Kernel::Compiler.compile_family :i8_sum, params: {input: Slice(Int8)}, element_type: Int8, private_kernels: false do
    x = load(:input)
    sum_widen(x)
  end
  SIMD::Kernel::Compiler.compile_family :i8_min, params: {input: Slice(Int8)}, element_type: Int8, private_kernels: false do
    x = load(:input)
    min_reduce(x)
  end
  SIMD::Kernel::Compiler.compile_family :i8_clamp, params: {dst: Slice(Int8), input: Slice(Int8), src_lo: Slice(Int8), src_hi: Slice(Int8)}, element_type: Int8, private_kernels: false do
    x = load(:input)
    l = load(:src_lo)
    h = load(:src_hi)
    c = clamp_value(x, l, h)
    store(:dst, c)
  end
end

module Test::Signed8
  PAD = 80
  # One AVX-512 VNNI chunk fold is 8192 blocks of 64 bytes; AVX2's is 8192
  # of 32.
  CHUNK      = 8192 * 64
  LENGTHS    = (0..300).to_a + [511, 512, 513, 1023, 4097]
  LONG       = [8192 * 32 - 1, 8192 * 32 + 33, CHUNK - 1, CHUNK, CHUNK + 65, 3 * CHUNK + 17]
  EXTREMES_I = [-128_i8, 127_i8, -1_i8, 0_i8, 1_i8, -127_i8]
  EXTREMES_U = [255_u8, 0_u8, 128_u8, 127_u8, 1_u8]

  def self.avx2? : Bool
    SIMD::CPU.supported?(SIMD::Backend::AVX2)
  end

  # kind 0 random, 1 all -128, 2 all 127, 3 alternating extremes, 4 small.
  def self.int8(kind : Int32, n : Int32, off : Int32, rng : Random, pad : Int8) : Slice(Int8)
    buf = Slice(Int8).new(off + n + PAD, pad)
    n.times do |i|
      buf[off + i] = case kind
                     when 1 then -128_i8
                     when 2 then 127_i8
                     when 3 then EXTREMES_I[(i * 7 + kind) % EXTREMES_I.size]
                     when 4 then rng.rand(-3..3).to_i8
                     else        rng.rand(-128..127).to_i8
                     end
    end
    buf[off, n]
  end

  def self.uint8(kind : Int32, n : Int32, off : Int32, rng : Random) : Bytes
    buf = Bytes.new(off + n + PAD, 255_u8)
    n.times do |i|
      buf[off + i] = case kind
                     when 1, 2 then 255_u8
                     when 3    then EXTREMES_U[(i * 5 + 1) % EXTREMES_U.size]
                     when 4    then rng.rand(0..3).to_u8
                     else           rng.rand(0..255).to_u8
                     end
    end
    buf[off, n]
  end
end

private macro reduction(name, slices, vnni = false, lengths = Test::Signed8::LENGTHS)
  it "{{name.id}} matches the scalar projection on every backend" do
    rng = Random.new(58)
    {{lengths}}.each do |n|
      {0, 1, 3}.each do |off|
        (0..4).each do |kind|
          next if n > 4097 && kind > 1
          {% for s, i in slices %}
            {% if s == "u" %}
              s{{i}} = Test::Signed8.uint8(kind, n, off, rng)
            {% else %}
              s{{i}} = Test::Signed8.int8(kind == 2 ? 1 : kind, n, off, rng, {{i}} == 0 ? -128_i8 : 127_i8)
            {% end %}
          {% end %}
          %want = Test::Signed8::Kernels.{{name.id}}_ref({% for s, i in slices %}{{",".id if i > 0}}s{{i}}{% end %})
          Test::Signed8::Kernels.{{name.id}}_sse2({% for s, i in slices %}{{",".id if i > 0}}s{{i}}{% end %}).should eq(%want), "{{name.id}} sse2 n=#{n} off=#{off} kind=#{kind}"
          if SIMD::CPU.sse41?
            Test::Signed8::Kernels.{{name.id}}_sse41({% for s, i in slices %}{{",".id if i > 0}}s{{i}}{% end %}).should eq(%want), "{{name.id}} sse41 n=#{n} off=#{off} kind=#{kind}"
          end
          if Test::Signed8.avx2?
            Test::Support.poison_for_cpu
            Test::Signed8::Kernels.{{name.id}}_avx2({% for s, i in slices %}{{",".id if i > 0}}s{{i}}{% end %}).should eq(%want), "{{name.id}} avx2 n=#{n} off=#{off} kind=#{kind}"
          end
          if SIMD::CPU.avx512?
            Test::Support.poison_for_cpu
            Test::Signed8::Kernels.{{name.id}}_avx512({% for s, i in slices %}{{",".id if i > 0}}s{{i}}{% end %}).should eq(%want), "{{name.id}} avx512 n=#{n} off=#{off} kind=#{kind}"
          end
          {% if vnni %}
            if SIMD::CPU.avx_vnni? && Test::Signed8.avx2?
              Test::Support.poison_for_cpu
              Test::Signed8::Kernels.{{name.id}}_avx2_vnni({% for s, i in slices %}{{",".id if i > 0}}s{{i}}{% end %}).should eq(%want), "{{name.id}} avx2 vnni n=#{n} off=#{off} kind=#{kind}"
            end
            if SIMD::CPU.avx512_vnni?
              Test::Support.poison_for_cpu
              Test::Signed8::Kernels.{{name.id}}_avx512_vnni({% for s, i in slices %}{{",".id if i > 0}}s{{i}}{% end %}).should eq(%want), "{{name.id}} avx512 vnni n=#{n} off=#{off} kind=#{kind}"
            end
          {% end %}
        end
      end
    end
  end
end

private macro storing(name, args, slices)
  it "{{name.id}} matches the scalar projection and writes nothing past dst" do
    rng = Random.new(58)
    Test::Signed8::LENGTHS.each do |n|
      {0, 2}.each do |off|
        (0..4).each do |kind|
          {% for s, i in slices %}
            s{{i}} = Test::Signed8.int8(kind, n, off, rng, {{i}} == 0 ? -128_i8 : 127_i8)
          {% end %}
          want = Slice(Int8).new(n + Test::Signed8::PAD) { |i| (i &* 37 &+ 11).to_i8! }
          Test::Signed8::Kernels.{{name.id}}_ref(want[0, n], {{args.splat}})
          {% for isa in %w(sse2 sse41 avx2 avx512) %}
            run = case {{isa}}
                  when "sse41"  then SIMD::CPU.sse41?
                  when "avx2"   then Test::Signed8.avx2?
                  when "avx512" then SIMD::CPU.avx512?
                  else               true
                  end
            if run
              got = Slice(Int8).new(n + Test::Signed8::PAD) { |i| (i &* 37 &+ 11).to_i8! }
              Test::Support.poison_for_cpu if {{isa}} != "sse2"
              Test::Signed8::Kernels.{{name.id}}_{{isa.id}}(got[0, n], {{args.splat}})
              got.should eq(want), "{{name.id}} {{isa.id}} n=#{n} off=#{off} kind=#{kind}"
            end
          {% end %}
        end
      end
    end
  end
end

{% if flag?(:x86_64) %}
  describe "Int8 kernels" do
    reduction :dot, ["i", "i"], true
    reduction :square, ["i"], true
    reduction :dot_computed, ["i", "i"], true
    reduction :mixed, ["u", "i"], true
    reduction :mixed_swapped, ["u", "i"], true
    reduction :mixed_computed, ["u", "u", "i"], true
    reduction :sum, ["i"]
    reduction :sum_wrapped, ["i"]
    reduction :minimum, ["i"]
    reduction :maximum, ["i", "i"]
    reduction :below, ["i", "i"]
    reduction :first_above, ["i", "i"]
    storing :mix, [s0, s1, -20_i8, 33_i8], [Int8, Int8]
    storing :wrap, [s0, s1], [Int8, Int8]

    it "Int8 and u8 x i8 dot products return Int64" do
      typeof(Test::Signed8::Kernels.dot_ref(Slice(Int8).new(1), Slice(Int8).new(1))).should eq(Int64)
      typeof(Test::Signed8::Kernels.mixed_avx2(Bytes.new(1), Slice(Int8).new(1))).should eq(Int64)
      typeof(Test::Signed8::Kernels.sum_sse2(Slice(Int8).new(1))).should eq(Int64)
      typeof(Test::Signed8::Kernels.minimum_sse2(Slice(Int8).new(1))).should eq(Int8?)
    end

    it "reaches the extremes: -128 * -128 and 255 * -128 summed over long inputs" do
      n = 3 * Test::Signed8::CHUNK + 17
      a = Slice(Int8).new(n, -128_i8)
      u = Bytes.new(n, 255_u8)
      Test::Signed8::Kernels.dot_ref(a, a).should eq(16384_i64 * n)
      Test::Signed8::Kernels.mixed_ref(u, a).should eq(-32640_i64 * n)
      Test::Signed8::Kernels.sum_ref(a).should eq(-128_i64 * n)
    end
  end

  describe "Int8 dot products across VNNI chunk folds" do
    reduction :dot, ["i", "i"], true, Test::Signed8::LONG
    reduction :mixed, ["u", "i"], true, Test::Signed8::LONG
    reduction :sum, ["i"], false, Test::Signed8::LONG
  end
{% end %}

describe "Int8 families" do
  # Every explicit backend runs the dots' VNNI, DotProd or I8MM kernel at
  # every length where its tier holds one (docs/PLAN.md D4).
  it "Auto and every explicit backend match the Scalar backend" do
    rng = Random.new(580)
    backends = [SIMD::Backend::Auto] + explicit_backends
    ((0..300).to_a + [1000, 4097, 70000]).each do |n|
      a = Test::Signed8.int8(0, n, 1, rng, -128_i8)
      b = Test::Signed8.int8(n.odd? ? 3 : 0, n, 0, rng, 127_i8)
      lo = Test::Signed8.int8(0, n, 0, rng, 0_i8)
      u = Test::Signed8.uint8(n.even? ? 3 : 0, n, 2, rng)
      gen = SIMD::X86::Family::Generated
      want = {gen.i8_dot(a, b, backend: SIMD::Backend::Scalar), gen.i8_mixed(u, b, backend: SIMD::Backend::Scalar),
              gen.i8_sum(a, backend: SIMD::Backend::Scalar), gen.i8_min(a, backend: SIMD::Backend::Scalar)}
      wd = Slice(Int8).new(n)
      gen.i8_clamp(wd, a, lo, b, backend: SIMD::Backend::Scalar)
      backends.each do |be|
        Test::Support.poison_for_cpu
        got = {gen.i8_dot(a, b, backend: be), gen.i8_mixed(u, b, backend: be), gen.i8_sum(a, backend: be), gen.i8_min(a, backend: be)}
        got.should eq(want), "#{be} n=#{n}"
        d = Slice(Int8).new(n)
        gen.i8_clamp(d, a, lo, b, backend: be)
        d.should eq(wd), "clamp #{be} n=#{n}"
      end
    end
  end

  {% if flag?(:x86_64) %}
    it "has VNNI kernels for Int8 and u8 x i8 dots and an SSE4.1 kernel for Int8 extrema" do
      gen = SIMD::X86::Family::Generated
      gen.responds_to?(:i8_dot_avx512_vnni).should be_true
      gen.responds_to?(:i8_mixed_avx2_vnni).should be_true
      gen.responds_to?(:i8_min_sse41).should be_true
      gen.responds_to?(:i8_clamp_sse41).should be_true
      gen.responds_to?(:i8_sum_avx512_vnni).should be_false
    end
  {% end %}

  # Both sources end at an inaccessible page, so a read past either end
  # faults: the Int8 and u8 x i8 dots at every backend, including the VNNI,
  # DotProd and I8MM kernels explicit backends now run below Auto's minimums.
  it "never reads past the end of either source at any backend" do
    rng = Random.new(581)
    backends = [SIMD::Backend::Auto] + explicit_backends
    end_a = Test::Support.guarded_end
    end_b = Test::Support.guarded_end
    gen = SIMD::X86::Family::Generated
    (0..300).each do |n|
      a = Slice(Int8).new((end_a - n).as(Int8*), n)
      u = Bytes.new(end_a - n, n)
      b = Slice(Int8).new((end_b - n).as(Int8*), n)
      n.times { |i| u[i] = rng.rand(256).to_u8 }
      n.times { |i| b[i] = rng.rand(-128..127).to_i8 }
      want_mixed = gen.i8_mixed(u, b, backend: SIMD::Backend::Scalar)
      want_dot = gen.i8_dot(a, b, backend: SIMD::Backend::Scalar)
      backends.each do |be|
        gen.i8_mixed(u, b, backend: be).should eq(want_mixed), "mixed #{be} n=#{n}"
        gen.i8_dot(a, b, backend: be).should eq(want_dot), "dot #{be} n=#{n}"
      end
    end
  end

  it "rejects mismatched source lengths" do
    expect_raises(ArgumentError, /source length mismatch/) do
      SIMD::X86::Family::Generated.i8_mixed(Bytes.new(4), Slice(Int8).new(3))
    end
    expect_raises(ArgumentError, /source length mismatch/) do
      SIMD::X86::Family::Generated.i8_dot(Slice(Int8).new(4), Slice(Int8).new(5))
    end
  end
end
