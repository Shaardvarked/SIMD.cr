require "./spec-helper"
require "../src/SIMD/compiler"

module SIMD::X86::Family::Generated
  {% for suffix, type in {:u8 => UInt8, :u16 => UInt16, :i16 => Int16, :u32 => UInt32, :i32 => Int32} %}
    {% opname = (":reduce_count_#{suffix.id}").id %}
    SIMD::Kernel::Compiler.compile_family {{opname}},
      params: {input: {% if suffix == :u8 %}Bytes{% else %}Slice({{type}}){% end %}, low: {{type}}, high: {{type}}}, element_type: {{type}} do
      x = load(:input)
      m = between(x, :low, :high)
      count_match(m)
    end
  {% end %}

  SIMD::Kernel::Compiler.compile_family :reduce_count,
    params: {input: Bytes, low: UInt8, high: UInt8} do
    values = load(:input)
    matches = between(values, :low, :high)
    count_match(matches)
  end
  SIMD::Kernel::Compiler.compile_family :reduce_any,
    params: {input: Bytes, low: UInt8, high: UInt8} do
    values = load(:input)
    matches = between(values, :low, :high)
    any_match(matches)
  end
  SIMD::Kernel::Compiler.compile_family :reduce_all,
    params: {input: Bytes, low: UInt8, high: UInt8} do
    values = load(:input)
    matches = between(values, :low, :high)
    all_match(matches)
  end
  SIMD::Kernel::Compiler.compile_family :reduce_first_only,
    params: {input: Bytes, low: UInt8, high: UInt8} do
    values = load(:input)
    matches = between(values, :low, :high)
    first_match(matches)
  end
end

describe "mask scalar reductions" do
  it "matches independent count, any, all and first oracles" do
    [0, 1, 7, 15, 16, 17, 31, 32, 33, 127].each do |n|
      src = Bytes.new(n) { |i| (i &* 37 % 256).to_u8 }
      expected_count = src.count { |x| x >= 80 && x <= 160 }
      expected_first = src.index { |x| x >= 80 && x <= 160 }
      {SIMD::Backend::Scalar, SIMD::Backend::SSE2, SIMD::Backend::AVX2, SIMD::Backend::Auto}.each do |backend|
        next if backend != SIMD::Backend::Scalar && backend != SIMD::Backend::Auto && !SIMD::CPU.supported?(backend)
        SIMD::X86::Family::Generated.reduce_count(src, 80_u8, 160_u8, backend: backend).should eq(expected_count)
        SIMD::X86::Family::Generated.reduce_any(src, 80_u8, 160_u8, backend: backend).should eq(expected_count > 0)
        SIMD::X86::Family::Generated.reduce_all(src, 80_u8, 160_u8, backend: backend).should eq(expected_count == n)
        SIMD::X86::Family::Generated.reduce_first_only(src, 80_u8, 160_u8, backend: backend).should eq(expected_first)
      end
    end
  end

  it "counts predicate elements, not predicate bytes, across every typed vector width" do
    {% for suffix, type in {:u8 => UInt8, :u16 => UInt16, :i16 => Int16, :u32 => UInt32, :i32 => Int32} %}
      {% opname = "reduce_count_#{suffix.id}".id %}
      {% low = suffix == :i16 || suffix == :i32 ? -15 : 10 %}
      {% high = suffix == :i16 || suffix == :i32 ? 15 : 30 %}
      [0, 1, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 513].each do |n|
        data = Slice({{type}}).new(n) { |i| {{type}}.new({{suffix == :i16 || suffix == :i32 ? "(i * 11 % 91) - 45".id : "(i * 11 % 91)".id}}) }
        expected = data.count { |v| v >= {{type}}.new({{low}}) && v <= {{type}}.new({{high}}) }
        {SIMD::Backend::Scalar, SIMD::Backend::SSE2, SIMD::Backend::AVX2, SIMD::Backend::Auto}.each do |backend|
          next if backend != SIMD::Backend::Scalar && backend != SIMD::Backend::Auto && !SIMD::CPU.supported?(backend)
          SIMD::X86::Family::Generated.{{opname}}(data, {{type}}.new({{low}}), {{type}}.new({{high}}), backend: backend).should eq(expected)
        end
      end
    {% end %}
  end
end
