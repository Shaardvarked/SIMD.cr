require "./spec_helper"
require "../src/simd/compiler"

{% if flag?(:x86_64) %}
{% for isa, target in {:sse2 => SIMD::X86::SSE2, :avx2 => SIMD::X86::AVX2} %}
  module {{target}}
    SIMD::KernelCompiler.compile :r23_commutative_graph, {{isa}}, trace: true,
      params: {dst: Slice(UInt32), input: Slice(UInt32), yes: Slice(UInt32), no: Slice(UInt32), src_aux: Slice(UInt32)},
      element_type: UInt32 do
      x = load(:input)
      aux = load(:src_aux)
      forward = add_wrap(x, aux)
      reverse = add_wrap(aux, x)
      below = cmp_lt_unsigned(forward, aux)
      above = cmp_gt_unsigned(aux, reverse)
      same = cmp_eq(forward, reverse)
      left = mask_and(below, above)
      right = mask_and(above, below)
      merged_left = mask_or(left, same)
      merged_right = mask_or(same, right)
      output_mask = mask_xor(merged_left, merged_right)
      choose_mask = mask_xor(output_mask, below)
      result = choose(choose_mask, :yes, :no)
      store(:dst, result)
      first_match(choose_mask)
    end
  end
{% end %}
{% end %}

describe "R23 commutative graph value numbering" do
  {% if flag?(:x86_64) %}
    it "coalesces reversed add, compare and mask expression inputs without changing semantics" do
      n = 4099
      input = Slice(UInt32).new(n) { |i| (i.to_u64 &* 13371337_u64).to_u32! }
      aux = Slice(UInt32).new(n) { |i| ((i.to_u64 &* 17131_u64) ^ 0x80000000_u64).to_u32! }
      yes = Slice(UInt32).new(n, 123_u32)
      no = Slice(UInt32).new(n, 99_u32)
      first = nil.as(Int32?)
      expected = Slice(UInt32).new(n)
      n.times do |i|
        sum = (input[i].to_u64 + aux[i].to_u64).to_u32!
        accepted = sum < aux[i]
        expected[i] = accepted ? yes[i] : no[i]
        first ||= i if accepted
      end
      [SIMD::Backend::SSE2, SIMD::Backend::AVX2].each do |backend|
        next unless SIMD::CPU.supported?(backend)
        dst = Slice(UInt32).new(n)
        result = backend.sse2? ? SIMD::X86::SSE2.r23_commutative_graph(dst, input, yes, no, aux) : SIMD::X86::AVX2.r23_commutative_graph(dst, input, yes, no, aux)
        result.should eq(first)
        dst.should eq(expected)
      end
    end
  {% end %}
end
