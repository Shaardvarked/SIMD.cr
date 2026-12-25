require "./spec-helper"
require "../src/SIMD/compiler"

module SIMD::X86::Family::Generated
  {% for suffix, type in {:u8 => UInt8, :u16 => UInt16, :i16 => Int16, :u32 => UInt32, :i32 => Int32} %}
    {% opname = (":reduce_sum_#{suffix.id}").id %}
    SIMD::Kernel::Compiler.compile_family {{opname}},
      params: {input: {% if suffix == :u8 %}Bytes{% else %}Slice({{type}}){% end %}, src_other: {% if suffix == :u8 %}Bytes{% else %}Slice({{type}}){% end %}}, element_type: {{type}} do
      x = load(:input)
      y = load(:src_other)
      z = add_wrap(x, y)
      sum_wrap(z)
    end
  {% end %}

  SIMD::Kernel::Compiler.compile_family :reduce_sum,
    params: {input: Slice(UInt32), src_other: Slice(UInt32)}, element_type: UInt32 do
    values = load(:input)
    others = load(:src_other)
    added = add_wrap(values, others)
    sum_wrap(added)
  end
end

describe "wrapping vector-to-scalar sum" do
  it "folds wrapping sums for all element widths without widening or losing signedness" do
    {% for suffix, type in {:u8 => UInt8, :u16 => UInt16, :i16 => Int16, :u32 => UInt32, :i32 => Int32} %}
      {% opname = "reduce_sum_#{suffix.id}".id %}
      [0, 1, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 511].each do |n|
        a = Slice({{type}}).new(n) { |i| {% if suffix == :u8 %}(i * 41).to_u8!{% elsif suffix == :u16 %}(i * 31841).to_u16!{% elsif suffix == :i16 %}(i * 31841).to_i16!{% elsif suffix == :u32 %}(i.to_u32! &* 0x9e3779b9_u32){% else %}(i.to_i32! &* 0x72e459d1_i32){% end %} }
        b = Slice({{type}}).new(n) { |i| {% if suffix == :u8 %}(i * 77).to_u8!{% elsif suffix == :u16 %}(i * 313).to_u16!{% elsif suffix == :i16 %}(i * 313).to_i16!{% elsif suffix == :u32 %}(i.to_u32! &* 0x72e459d1_u32){% else %}(i.to_i32! &* 0x55e459d1_i32){% end %} }
        expected = a.zip(b).reduce({{type}}.new(0)) { |total, (x, y)| total &+ (x &+ y) }
        {SIMD::Backend::Scalar, SIMD::Backend::SSE2, SIMD::Backend::AVX2, SIMD::Backend::Auto}.each do |backend|
          next if backend != SIMD::Backend::Scalar && backend != SIMD::Backend::Auto && !SIMD::CPU.supported?(backend)
          SIMD::X86::Family::Generated.{{opname}}(a, b, backend: backend).should eq(expected)
        end
      end
    {% end %}
  end

  it "rejects mismatched reduction inputs" do
    x = Slice(UInt32).new(5, 1_u32)
    y = Slice(UInt32).new(4, 1_u32)
    expect_raises(ArgumentError, /length mismatch/) { SIMD::X86::Family::Generated.reduce_sum(x, y) }
  end
end
