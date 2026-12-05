require "./spec_helper"
require "../src/simd/compiler"

{% if flag?(:x86_64) %}
{% for isa, target in {:sse2 => SIMD::X86::SSE2, :avx2 => SIMD::X86::AVX2} %}
  module {{target}}
    SIMD::KernelCompiler.compile :r20_u32_graph, {{isa}},
      params: {dst: Slice(UInt32), input: Slice(UInt32), low: UInt32, high: UInt32,
               yes: Slice(UInt32), no: Slice(UInt32), src_aux: Slice(UInt32)},
      element_type: UInt32 do
      x = load(:input)
      y = load(:yes)
      z = load(:no)
      aux = load(:src_aux)
      sum = add_wrap(x, y)
      accepted = between(sum, :low, :high)
      difference = sub_wrap(x, z)
      mixed = bit_xor(difference, aux)
      less = cmp_lt_unsigned(mixed, x)
      result = mask_xor(accepted, less)
      chosen = choose(result, :yes, :no)
      store(:dst, chosen)
      first_match(result)
    end
  end
{% end %}
{% end %}

module SIMD::X86::GeneratedFamily
  SIMD::KernelCompiler.compile_family :r20_u32_family,
    params: {dst: Slice(UInt32), input: Slice(UInt32), low: UInt32, high: UInt32,
             yes: Slice(UInt32), no: Slice(UInt32), src_aux: Slice(UInt32)},
    element_type: UInt32 do
    x = load(:input)
    y = load(:yes)
    z = load(:no)
    aux = load(:src_aux)
    sum = add_wrap(x, y)
    accepted = between(sum, :low, :high)
    difference = sub_wrap(x, z)
    mixed = bit_xor(difference, aux)
    less = cmp_lt_unsigned(mixed, x)
    result = mask_xor(accepted, less)
    chosen = choose(result, :yes, :no)
    store(:dst, chosen)
    first_match(result)
  end
end

describe "R20 32-bit typed graph compiler" do
  it "matches independent wrapping, unsigned-comparison, selection and first-match oracles" do
    [0, 1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 32, 33, 255, 256, 257, 4097, 65537].each do |n|
      [0, 1, 2].each do |offset|
        input_backing = Slice(UInt32).new(n + offset + 1) do |i|
          case i % 11
          when 0 then 0_u32
          when 1 then 1_u32
          when 2 then 0x7fffffff_u32
          when 3 then 0x80000000_u32
          when 4 then UInt32::MAX
          else        ((i.to_u64 * 11939_u64 + 0x87654321_u64) & 0xffffffff_u64).to_u32
          end
        end
        input = input_backing[offset, n]
        yes = Slice(UInt32).new(n) { |i| ((i.to_u64 * 1692397_u64 + 0xfffefdea_u64) & 0xffffffff_u64).to_u32 }
        no = Slice(UInt32).new(n) { |i| ((i.to_u64 * 171913_u64 + 0x80000001_u64) & 0xffffffff_u64).to_u32 }
        aux = Slice(UInt32).new(n) { |i| ((i.to_u64 * 1000003_u64 + 0x11111111_u64) & 0xffffffff_u64).to_u32 }
        [{0_u32, 0_u32}, {0_u32, 0xffffffff_u32}, {1_u32, 0x7fffffff_u32}, {0x80000000_u32, 0xffffffff_u32}, {0x7fffffff_u32, 0x80000000_u32}].each do |bounds|
          expected = Slice(UInt32).new(n)
          first = nil.as(Int32?)
          input.each_with_index do |value, i|
            sum = ((value.to_u64 + yes[i].to_u64) & 0xffffffff_u64).to_u32
            difference = ((value.to_u64 + 0x1_0000_0000_u64 - no[i].to_u64) & 0xffffffff_u64).to_u32
            mixed = difference ^ aux[i]
            accepted = (sum >= bounds[0] && sum <= bounds[1]) != (mixed < value)
            expected[i] = accepted ? yes[i] : no[i]
            first ||= i if accepted
          end
          [SIMD::Backend::Scalar, SIMD::Backend::SSE2, SIMD::Backend::AVX2, SIMD::Backend::Auto].each do |backend|
            next unless SIMD::CPU.supported?(backend)
            actual = Slice(UInt32).new(n + 5, 0xdeadbeef_u32)
            target = actual[2, n]
            SIMD::X86::GeneratedFamily.r20_u32_family(target, input, *bounds, yes, no, aux, backend: backend).should eq(first)
            target.should eq(expected)
            actual[0, 2].all?(&.== 0xdeadbeef_u32).should be_true
            actual[n + 2, 3].all?(&.== 0xdeadbeef_u32).should be_true
          end
        end
      end
    end
  end
end

{% if flag?(:x86_64) %}
module SIMD::X86::AVX2
  SIMD::KernelCompiler.compile :r20_u32_minmax, :avx2,
    params: {dst: Slice(UInt32), input: Slice(UInt32), low: UInt32, high: UInt32, yes: Slice(UInt32), no: Slice(UInt32)},
    element_type: UInt32, range_lowering: :minmax do
    values = load(:input)
    inside = between(values, :low, :high)
    selected = choose(inside, :yes, :no)
    store(:dst, selected)
    first_match(inside)
  end
end

{% for isa, target in {:sse2 => SIMD::X86::SSE2, :avx2 => SIMD::X86::AVX2} %}
  module {{target}}
    SIMD::KernelCompiler.compile :r20_u32_predicates, {{isa}},
      params: {dst: Slice(UInt32), input: Slice(UInt32), yes: Slice(UInt32), no: Slice(UInt32), src_aux: Slice(UInt32)},
      element_type: UInt32 do
      x = load(:input)
      y = load(:yes)
      z = load(:no)
      aux = load(:src_aux)
      joined = bit_or(x, aux)
      intersection = bit_and(y, z)
      mixed = bit_xor(joined, intersection)
      greater = cmp_gt_unsigned(mixed, x)
      equal = cmp_eq(mixed, aux)
      accepted = mask_and_not(greater, equal)
      selected = choose(accepted, :yes, :no)
      store(:dst, selected)
      first_match(accepted)
    end
  end
{% end %}
{% end %}

describe "R20 additional UInt32 comparison and minmax code paths" do
  {% if flag?(:x86_64) %}
    it "supports unsigned minmax and sign-bit ordering at UInt32 extremes" do
      entries = [0_u32, 1_u32, 0x7ffffffe_u32, 0x7fffffff_u32, 0x80000000_u32, 0x80000001_u32, 0xfffffffe_u32, 0xffffffff_u32]
      input = Slice(UInt32).new(1031) { |i| entries[(i * 13 + i // 3) % entries.size] }
      yes = Slice(UInt32).new(input.size, 71_u32)
      no = Slice(UInt32).new(input.size, 19_u32)
      [{0_u32, 0_u32}, {0_u32, UInt32::MAX}, {0x7fffffff_u32, 0x80000000_u32}, {0x80000000_u32, UInt32::MAX}].each do |lo, hi|
        oracle = Slice(UInt32).new(input.size) { |i| input[i] >= lo && input[i] <= hi ? yes[i] : no[i] }
        first = input.index { |v| v >= lo && v <= hi }
        dst = Slice(UInt32).new(input.size)
        SIMD::X86::AVX2.r20_u32_minmax(dst, input, lo, hi, yes, no).should eq(first)
        dst.should eq(oracle)
      end
    end

    it "supports equality, unsigned greater-than and fused bitwise masks" do
      n = 8193
      input = Slice(UInt32).new(n) { |i| (i &* 934891).to_u32! }
      yes = Slice(UInt32).new(n) { |i| (i &* 191).to_u32! }
      no = Slice(UInt32).new(n) { |i| (i &* 7871).to_u32! }
      aux = Slice(UInt32).new(n) { |i| ((i &* 239) ^ 0x80000000).to_u32! }
      expected = Slice(UInt32).new(n)
      first = nil.as(Int32?)
      n.times do |i|
        mixed = (input[i] | aux[i]) ^ (yes[i] & no[i])
        accept = mixed > input[i] && mixed != aux[i]
        expected[i] = accept ? yes[i] : no[i]
        first ||= i if accept
      end
      [SIMD::Backend::SSE2, SIMD::Backend::AVX2].each do |backend|
        next unless SIMD::CPU.supported?(backend)
        dst = Slice(UInt32).new(n)
        if backend.sse2?
          SIMD::X86::SSE2.r20_u32_predicates(dst, input, yes, no, aux).should eq(first)
        else
          SIMD::X86::AVX2.r20_u32_predicates(dst, input, yes, no, aux).should eq(first)
        end
        dst.should eq(expected)
      end
    end
  {% end %}
end
