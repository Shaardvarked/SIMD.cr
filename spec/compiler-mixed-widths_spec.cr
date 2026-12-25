require "./spec-helper"
require "../src/SIMD/compiler"
require "./support/register-poison"

# Mixed-width integer graphs. A 16- or 32-bit graph reads narrower slices
# (zero- or sign-extended on load by the slice's own signedness), shifts
# 16-bit lanes, takes the high half of 16-bit products, and stores into a
# narrower destination with store_trunc (wrapping) or store_sat (clamping to
# the destination's range). Every kernel below is compiled for :sse2 (unless
# it needs SSE4.1), :sse41, :avx2 and :avx512 (both the default tail and a
# masked tail from one element), and must return or store exactly what the
# scalar projection does over lengths 0-300 and longer, at offsets into
# buffers whose elements past the end are extreme values (a read past the end
# changes the result), with each type's MIN and MAX in the data. zmm0-zmm31
# and k1-k7 (ymm0-ymm15 with AVX2 only, xmm0-xmm15 below that) are set to
# all-ones before each AVX2 or AVX-512 call, and a store must not write past
# dst.
module Test::Widths::Kernels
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
  # Narrow loads.
  g :w16, {dst: Slice(UInt16), input: Bytes, src_b: Slice(Int8)}, UInt16 do
    a = load(:input)
    b = load(:src_b)
    c = mul_wrap(a, b)
    store(:dst, c)
  end
  g :w32, {dst: Slice(Int32), input: Slice(Int16), src_b: Bytes, src_c: Slice(Int8), src_d: Slice(UInt16)}, Int32 do
    a = load(:input)
    b = load(:src_b)
    c = load(:src_c)
    d = load(:src_d)
    e = add_wrap(a, b)
    f = sub_wrap(c, d)
    h = mul_wrap(e, f)
    store(:dst, h)
  end
  g :u32b, {dst: Slice(UInt32), input: Bytes, src_b: Slice(UInt32)}, UInt32 do
    a = load(:input)
    b = load(:src_b)
    c = add_wrap(a, b)
    m = cmp_lt_unsigned(a, b)
    d = choose(m, c, b)
    store(:dst, d)
  end
  g :pick16, {dst: Slice(Int16), input: Slice(Int16), yes: Slice(Int8), no: Bytes}, Int16 do
    a = load(:input)
    z = load(:no)
    m = cmp_gt_signed(a, z)
    c = choose(m, :yes, :no)
    store(:dst, c)
  end

  # Shifts and mul_high.
  g :scale8, {dst: Bytes, input: Bytes, src_b: Bytes}, UInt16 do
    a = load(:input)
    b = load(:src_b)
    c = mul_wrap(a, b)
    d = shr_const(c, 7)
    store_sat(:dst, d)
  end
  g :q15, {dst: Slice(Int16), input: Slice(Int16), src_b: Slice(Int16)}, Int16 do
    a = load(:input)
    b = load(:src_b)
    c = mul_high(a, b)
    d = shl_const(c, 1)
    e = sar_const(a, 15)
    f = bit_xor(d, e)
    store(:dst, f)
  end
  g :mhu, {dst: Bytes, input: Slice(UInt16), src_b: Slice(UInt16)}, UInt16 do
    a = load(:input)
    b = load(:src_b)
    c = mul_high(a, b)
    d = shr_const(c, 16)
    e = add_wrap(c, d)
    store_trunc(:dst, e)
  end
  g :sar32, {dst: Slice(Int16), input: Slice(Int32)}, Int32 do
    a = load(:input)
    b = sar_const(a, 9)
    c = shl_const(a, 31)
    d = add_wrap(b, c)
    store_trunc(:dst, d)
  end

  # Narrow stores, every source and destination pairing.
  {% for et in %w(Int16 UInt16) %}
    {% for dt in ["Bytes", "Slice(Int8)"] %}
      {% tag = (et.downcase + "_" + (dt == "Bytes" ? "u8" : "i8")) %}
      g :sat_{{tag.id}}, {dst: {{dt.id}}, input: Slice({{et.id}}), src_b: Slice({{et.id}})}, {{et.id}} do
        a = load(:input)
        b = load(:src_b)
        c = add_wrap(a, b)
        store_sat(:dst, c)
      end
      g :tr_{{tag.id}}, {dst: {{dt.id}}, input: Slice({{et.id}}), src_b: Slice({{et.id}})}, {{et.id}} do
        a = load(:input)
        b = load(:src_b)
        c = sub_wrap(a, b)
        store_trunc(:dst, c)
      end
    {% end %}
  {% end %}
  {% for et in %w(Int32 UInt32) %}
    {% for dt in ["Bytes", "Slice(Int8)", "Slice(UInt16)", "Slice(Int16)"] %}
      {% short = {"Bytes" => "u8", "Slice(Int8)" => "i8", "Slice(UInt16)" => "u16", "Slice(Int16)" => "i16"}[dt] %}
      {% tag = et.downcase + "_" + short %}
      g :sat_{{tag.id}}, {dst: {{dt.id}}, input: Slice({{et.id}}), src_b: Slice({{et.id}})}, {{et.id}}, {{!(et == "UInt32" || (et == "Int32" && short == "u16"))}} do
        a = load(:input)
        b = load(:src_b)
        c = add_wrap(a, b)
        store_sat(:dst, c)
      end
      g :tr_{{tag.id}}, {dst: {{dt.id}}, input: Slice({{et.id}}), src_b: Slice({{et.id}})}, {{et.id}} do
        a = load(:input)
        b = load(:src_b)
        c = sub_wrap(a, b)
        store_trunc(:dst, c)
      end
    {% end %}
  {% end %}

  # Reductions over narrow loads, and a store beside a reduction.
  g :sum16, {input: Bytes}, UInt16 do
    a = load(:input)
    sum_widen(a)
  end
  g :sum32, {input: Slice(Int8)}, Int32 do
    a = load(:input)
    sum_widen(a)
  end
  g :dot16, {input: Slice(Int8), src_b: Bytes}, Int16 do
    a = load(:input)
    b = load(:src_b)
    dot_widen(a, b)
  end
  g :max32, {input: Slice(Int16)}, Int32 do
    a = load(:input)
    max_reduce(a)
  end
  g :below, {input: Bytes, src_b: Slice(UInt16)}, UInt16 do
    a = load(:input)
    b = load(:src_b)
    m = cmp_lt_unsigned(a, b)
    count_match(m)
  end
  g :first32, {input: Slice(UInt16), src_b: Slice(Int8)}, Int32 do
    a = load(:input)
    b = load(:src_b)
    m = cmp_gt_signed(b, a)
    first_match(m)
  end
  {% end %}
end

module SIMD::X86::Family::Generated
  SIMD::Kernel::Compiler.compile_family :mixed_widen, params: {dst: Slice(Int32), input: Slice(Int16), src_b: Bytes}, element_type: Int32, private_kernels: false do
    a = load(:input)
    b = load(:src_b)
    c = add_wrap(a, b)
    store(:dst, c)
  end
  SIMD::Kernel::Compiler.compile_family :mixed_scale8, params: {dst: Bytes, input: Bytes, src_b: Bytes}, element_type: UInt16, private_kernels: false do
    a = load(:input)
    b = load(:src_b)
    c = mul_wrap(a, b)
    d = shr_const(c, 7)
    store_sat(:dst, d)
  end
  SIMD::Kernel::Compiler.compile_family :mixed_narrow, params: {dst: Slice(Int16), input: Slice(UInt32), src_b: Slice(UInt32)}, element_type: UInt32, private_kernels: false do
    a = load(:input)
    b = load(:src_b)
    c = add_wrap(a, b)
    store_sat(:dst, c)
  end
  SIMD::Kernel::Compiler.compile_family :mixed_sum, params: {input: Bytes}, element_type: UInt16 do
    a = load(:input)
    sum_widen(a)
  end
end

module Test::Widths
  PAD     = 80
  LENGTHS = (0..300).to_a + [511, 512, 513, 1023, 4097]

  def self.avx2? : Bool
    SIMD::CPU.supported?(SIMD::Backend::AVX2)
  end

  # kind 0 random, 1 all MIN, 2 all MAX, 3 alternating extremes around
  # zero and the type's limits, 4 small. Elements past the end are `pad`.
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

  def self.isas(sse2 : Bool) : Array(String)
    list = [] of String
    list << "sse2" if sse2
    list << "sse41" if SIMD::CPU.sse41?
    list << "avx2" if avx2?
    list += ["avx512", "avx512m"] if SIMD::CPU.avx512?
    list
  end
end

# `types` lists the dst element type first, then each source's.
private macro storing(name, types, sse2 = true)
  it "{{name.id}} matches the scalar projection and writes nothing past dst" do
    rng = Random.new(61)
    Test::Widths::LENGTHS.each do |n|
      {0, 1, 3}.each do |off|
        (0..4).each do |kind|
          {% for t, i in types %}{% if i > 0 %}
            s{{i}} = Test::Widths.buf({{t}}, kind == 3 && {{i}} == 2 ? 0 : kind, n, off, rng, {{i}}.odd?)
          {% end %}{% end %}
          want = Slice({{types[0]}}).new(n + Test::Widths::PAD) { |i| {{types[0]}}.new!(i &* 37 &+ 11) }
          Test::Widths::Kernels.{{name.id}}_ref(want[0, n]{% for t, i in types %}{% if i > 0 %}, s{{i}}{% end %}{% end %})
          Test::Widths.isas({{sse2}}).each do |isa|
            got = Slice({{types[0]}}).new(n + Test::Widths::PAD) { |i| {{types[0]}}.new!(i &* 37 &+ 11) }
            Test::Support.poison_for_cpu unless isa == "sse2"
            case isa
            {% for isa in %w(sse2 sse41 avx2 avx512 avx512m) %}
              {% unless isa == "sse2" && !sse2 %}
                when {{isa}} then Test::Widths::Kernels.{{name.id}}_{{isa.id}}(got[0, n]{% for t, i in types %}{% if i > 0 %}, s{{i}}{% end %}{% end %})
              {% end %}
            {% end %}
            end
            got.should eq(want), "{{name.id}} #{isa} n=#{n} off=#{off} kind=#{kind}"
          end
        end
      end
    end
  end
end

private macro reduction(name, types)
  it "{{name.id}} matches the scalar projection on every backend" do
    rng = Random.new(61)
    Test::Widths::LENGTHS.each do |n|
      {0, 1, 3}.each do |off|
        (0..4).each do |kind|
          {% for t, i in types %}
            s{{i}} = Test::Widths.buf({{t}}, kind == 3 && {{i}} == 1 ? 0 : kind, n, off, rng, {{i}}.even?)
          {% end %}
          want = Test::Widths::Kernels.{{name.id}}_ref({% for t, i in types %}{{",".id if i > 0}}s{{i}}{% end %})
          Test::Widths.isas(true).each do |isa|
            Test::Support.poison_for_cpu unless isa == "sse2"
            got = case isa
                  {% for isa in %w(sse2 sse41 avx2 avx512) %}
                    when {{isa}} then Test::Widths::Kernels.{{name.id}}_{{isa.id}}({% for t, i in types %}{{",".id if i > 0}}s{{i}}{% end %})
                  {% end %}
                  else Test::Widths::Kernels.{{name.id}}_avx512m({% for t, i in types %}{{",".id if i > 0}}s{{i}}{% end %})
                  end
            got.should eq(want), "{{name.id}} #{isa} n=#{n} off=#{off} kind=#{kind}"
          end
        end
      end
    end
  end
end

{% if flag?(:x86_64) %}
describe "mixed-width kernels" do
  storing :w16, [UInt16, UInt8, Int8]
  storing :w32, [Int32, Int16, UInt8, Int8, UInt16]
  storing :u32b, [UInt32, UInt8, UInt32]
  storing :pick16, [Int16, Int16, Int8, UInt8]
  storing :scale8, [UInt8, UInt8, UInt8]
  storing :q15, [Int16, Int16, Int16]
  storing :mhu, [UInt8, UInt16, UInt16]
  storing :sar32, [Int16, Int32]
  {% for et in %w(int16 uint16) %}
    {% src = et == "int16" ? Int16 : UInt16 %}
    storing :sat_{{et.id}}_u8, [UInt8, {{src}}, {{src}}]
    storing :sat_{{et.id}}_i8, [Int8, {{src}}, {{src}}]
    storing :tr_{{et.id}}_u8, [UInt8, {{src}}, {{src}}]
    storing :tr_{{et.id}}_i8, [Int8, {{src}}, {{src}}]
  {% end %}
  {% for et in %w(int32 uint32) %}
    {% src = et == "int32" ? Int32 : UInt32 %}
    {% for pair in [["u8", UInt8], ["i8", Int8], ["u16", UInt16], ["i16", Int16]] %}
      storing :sat_{{et.id}}_{{pair[0].id}}, [{{pair[1]}}, {{src}}, {{src}}], {{!(et == "uint32" || (et == "int32" && pair[0] == "u16"))}}
      storing :tr_{{et.id}}_{{pair[0].id}}, [{{pair[1]}}, {{src}}, {{src}}]
    {% end %}
  {% end %}
  reduction :sum16, [UInt8]
  reduction :sum32, [Int8]
  reduction :dot16, [Int8, UInt8]
  reduction :max32, [Int16]
  reduction :below, [UInt8, UInt16]
  reduction :first32, [UInt16, Int8]

  it "saturates and truncates to the destination's range" do
    a = Slice(Int32).new(4) { |i| {-70000, -129, 255, 70000}[i] }
    z = Slice(Int32).new(4, 0)
    u8 = Bytes.new(4)
    Test::Widths::Kernels.sat_int32_u8_ref(u8, a, z)
    u8.should eq(Bytes[0, 0, 255, 255])
    i16 = Slice(Int16).new(4)
    Test::Widths::Kernels.sat_int32_i16_ref(i16, a, z)
    i16.to_a.should eq([-32768, -129, 255, 32767])
    Test::Widths::Kernels.tr_int32_i8_ref(Slice(Int8).new(4), a, z)
    t = Slice(Int8).new(4)
    Test::Widths::Kernels.tr_int32_i8_ref(t, a, z)
    t.to_a.should eq([a[0].to_i8!, a[1].to_i8!, a[2].to_i8!, a[3].to_i8!])
  end
end
{% end %}

describe "mixed-width families" do
  it "Auto and each x86 backend match the Scalar backend" do
    rng = Random.new(610)
    backends = [SIMD::Backend::Auto]
    backends << SIMD::Backend::SSE2 if SIMD::CPU.supported?(SIMD::Backend::SSE2)
    backends << SIMD::Backend::AVX2 if Test::Widths.avx2?
    ((0..200).to_a + [1000, 4097, 70000]).each do |n|
      i16 = Test::Widths.buf(Int16, n.odd? ? 3 : 0, n, 1, rng, true)
      u8a = Test::Widths.buf(UInt8, 0, n, 0, rng, false)
      u8b = Test::Widths.buf(UInt8, n.even? ? 3 : 0, n, 2, rng, true)
      u32a = Test::Widths.buf(UInt32, n % 3 == 0 ? 3 : 0, n, 0, rng, true)
      u32b = Test::Widths.buf(UInt32, 4, n, 1, rng, false)
      gen = SIMD::X86::Family::Generated
      w32 = Slice(Int32).new(n)
      gen.mixed_widen(w32, i16, u8a, backend: SIMD::Backend::Scalar)
      w8 = Bytes.new(n)
      gen.mixed_scale8(w8, u8a, u8b, backend: SIMD::Backend::Scalar)
      w16 = Slice(Int16).new(n)
      gen.mixed_narrow(w16, u32a, u32b, backend: SIMD::Backend::Scalar)
      ws = gen.mixed_sum(u8b, backend: SIMD::Backend::Scalar)
      backends.each do |be|
        Test::Support.poison_for_cpu
        g32 = Slice(Int32).new(n)
        gen.mixed_widen(g32, i16, u8a, backend: be)
        g32.should eq(w32), "widen #{be} n=#{n}"
        g8 = Bytes.new(n)
        gen.mixed_scale8(g8, u8a, u8b, backend: be)
        g8.should eq(w8), "scale8 #{be} n=#{n}"
        g16 = Slice(Int16).new(n)
        gen.mixed_narrow(g16, u32a, u32b, backend: be)
        g16.should eq(w16), "narrow #{be} n=#{n}"
        gen.mixed_sum(u8b, backend: be).should eq(ws), "sum #{be} n=#{n}"
      end
    end
  end

  {% if flag?(:x86_64) %}
    it "has SSE4.1 kernels for mixed-width graphs and an AVX-512 kernel for the widening graph" do
      gen = SIMD::X86::Family::Generated
      gen.responds_to?(:mixed_widen_sse41).should be_true
      gen.responds_to?(:mixed_scale8_sse41).should be_true
      gen.responds_to?(:mixed_narrow_sse41).should be_true
      gen.responds_to?(:mixed_widen_avx512).should be_true
    end
  {% end %}

  it "rejects mismatched lengths" do
    expect_raises(ArgumentError, /length mismatch/) do
      SIMD::X86::Family::Generated.mixed_widen(Slice(Int32).new(4), Slice(Int16).new(4), Bytes.new(3))
    end
    expect_raises(ArgumentError, /length mismatch/) do
      SIMD::X86::Family::Generated.mixed_scale8(Bytes.new(5), Bytes.new(4), Bytes.new(4))
    end
  end
end
