require "./spec-helper"
require "../src/SIMD/compiler"

{% if flag?(:x86_64) %}
{% for isa, target in {:sse2 => SIMD::X86::SSE2, :avx2 => SIMD::X86::AVX2} %}
  module {{target}}
    {% for count in [0, 1, 13, 31, 32, 63, 255] %}
      {% name = (":const_shift_unsigned_#{count}_#{isa.id}").id %}
      SIMD::Kernel::Compiler.compile {{name}}, {{isa}},
        params: {dst: Slice(UInt32), input: Slice(UInt32), yes: Slice(UInt32), no: Slice(UInt32)},
        element_type: UInt32 do
        x = load(:input)
        left = shl_const(x, {{count}})
        right = shr_const(x, {{count}})
        together = bit_xor(left, right)
        accepts = cmp_gt_unsigned(together, x)
        selection = choose(accepts, :yes, :no)
        store(:dst, selection)
        first_match(accepts)
      end
      {% name_signed = (":const_shift_signed_#{count}_#{isa.id}").id %}
      SIMD::Kernel::Compiler.compile {{name_signed}}, {{isa}},
        params: {dst: Slice(Int32), input: Slice(Int32), yes: Slice(Int32), no: Slice(Int32)},
        element_type: Int32 do
        x = load(:input)
        shifted = sar_const(x, {{count}})
        accepts = cmp_lt_signed(shifted, x)
        selection = choose(accepts, :yes, :no)
        store(:dst, selection)
        first_match(accepts)
      end
    {% end %}
  end
{% end %}
{% end %}

module SIMD::X86::Family::Generated
  SIMD::Kernel::Compiler.compile_family :const_shift_family,
    params: {dst: Slice(UInt32), input: Slice(UInt32), yes: Slice(UInt32), no: Slice(UInt32)},
    element_type: UInt32 do
    x = load(:input)
    left = shl_const(x, 13)
    right = shr_const(x, 13)
    together = bit_xor(left, right)
    accepts = cmp_gt_unsigned(together, x)
    selection = choose(accepts, :yes, :no)
    store(:dst, selection)
    first_match(accepts)
  end
end

describe "constant-count shift graph compiler" do
  it "matches independent UInt32 logical-shift oracles for every x86 immediate boundary" do
    edges = [0_u32, 1_u32, 0x7fffffff_u32, 0x80000000_u32, UInt32::MAX, 0xdeadbeef_u32, 0x01020304_u32]
    [0, 1, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 257].each do |n|
      input = Slice(UInt32).new(n) { |i| edges[(i * 7 + i // 3) % edges.size] }
      yes = Slice(UInt32).new(n) { |i| (i &* 13).to_u32! }
      no = Slice(UInt32).new(n) { |i| (i &* 73).to_u32! }
      {% for count in [0, 1, 13, 31, 32, 63, 255] %}
        expected = Slice(UInt32).new(n)
        first = nil.as(Int32?)
        n.times do |i|
          left = {% if count >= 32 %}0_u32{% else %}input[i] << {{count}}{% end %}
          right = {% if count >= 32 %}0_u32{% else %}input[i] >> {{count}}{% end %}
          accepted = (left ^ right) > input[i]
          expected[i] = accepted ? yes[i] : no[i]
          first ||= i if accepted
        end
        {% if flag?(:x86_64) %}
          {% for isa, target in {:sse2 => SIMD::X86::SSE2, :avx2 => SIMD::X86::AVX2} %}
            {% name = "const_shift_unsigned_#{count}_#{isa.id}".id %}
            if SIMD::CPU.supported?(SIMD::Backend::{{isa == :sse2 ? "SSE2".id : "AVX2".id}})
              dst = Slice(UInt32).new(n, 0xdeadbeef_u32)
              {{target}}.{{name}}(dst, input, yes, no).should eq(first)
              dst.should eq(expected)
            end
          {% end %}
        {% end %}
        {% if count == 13 %}
          {SIMD::Backend::Scalar, SIMD::Backend::Auto}.each do |backend|
            dst = Slice(UInt32).new(n)
            SIMD::X86::Family::Generated.const_shift_family(dst, input, yes, no, backend: backend).should eq(first)
            dst.should eq(expected)
          end
        {% end %}
      {% end %}
    end
  end

  {% if flag?(:x86_64) %}
  it "matches signed arithmetic right-shift with sign fill for counts >= 32" do
    edges = [Int32::MIN, -123456789, -1, 0, 1, 123456789, Int32::MAX]
    [0, 1, 4, 7, 8, 15, 16, 17, 255, 1023].each do |n|
      input = Slice(Int32).new(n) { |i| edges[(i * 5 + i // 2) % edges.size] }
      yes = Slice(Int32).new(n, 13)
      no = Slice(Int32).new(n, -7)
      {% for count in [0, 1, 13, 31, 32, 63, 255] %}
        expected = Slice(Int32).new(n)
        first = nil.as(Int32?)
        n.times do |i|
          shifted = {% if count >= 32 %}input[i] < 0 ? -1 : 0{% else %}input[i] >> {{count}}{% end %}
          accepted = shifted < input[i]
          expected[i] = accepted ? yes[i] : no[i]
          first ||= i if accepted
        end
        {% for isa, target in {:sse2 => SIMD::X86::SSE2, :avx2 => SIMD::X86::AVX2} %}
          {% name = "const_shift_signed_#{count}_#{isa.id}".id %}
          if SIMD::CPU.supported?(SIMD::Backend::{{isa == :sse2 ? "SSE2".id : "AVX2".id}})
            dst = Slice(Int32).new(n)
            {{target}}.{{name}}(dst, input, yes, no).should eq(first)
            dst.should eq(expected)
          end
        {% end %}
      {% end %}
    end
  end
  {% end %}
end
