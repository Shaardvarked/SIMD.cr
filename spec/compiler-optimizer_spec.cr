require "./spec-helper"
require "../src/SIMD/compiler"

{% if flag?(:x86_64) %}
{% for isa, target in {:sse2 => SIMD::X86::SSE2, :avx2 => SIMD::X86::AVX2} %}
  module {{target}}
    SIMD::Kernel::Compiler.compile :optimizer_value_numbering, {{isa}},
      params: {dst: Slice(UInt16), input: Slice(UInt16), low: UInt16, high: UInt16,
               low_other: UInt16, high_other: UInt16, yes: Slice(UInt16), no: Slice(UInt16)},
      element_type: UInt16 do
      x = load(:input)
      x_again = bit_or(x, x)
      a = between(x, :low, :high)
      repeated = between(x_again, :low, :high)
      idempotent = mask_and(a, repeated)
      same = mask_or(idempotent, idempotent)
      alternate = between(x, :low_other, :high_other)
      alternate_again = between(x, :low_other, :high_other)
      difference = mask_xor(same, alternate)
      difference_again = mask_xor(same, alternate_again)
      merged = mask_or(difference, difference_again)
      chosen = choose(merged, :yes, :no)
      store(:dst, chosen)
      first_match(merged)
    end

    SIMD::Kernel::Compiler.compile :optimizer_distinct_bounds, {{isa}},
      params: {dst: Slice(UInt16), input: Slice(UInt16), low: UInt16, high: UInt16,
               low_other: UInt16, high_other: UInt16, yes: Slice(UInt16), no: Slice(UInt16)},
      element_type: UInt16 do
      x = load(:input)
      a = between(x, :low, :high)
      b = between(x, :low_other, :high_other)
      selected = mask_xor(a, b)
      chosen = choose(selected, :yes, :no)
      store(:dst, chosen)
      first_match(selected)
    end

    SIMD::Kernel::Compiler.compile :optimizer_identical_branches, {{isa}},
      params: {dst: Slice(UInt16), input: Slice(UInt16), low: UInt16, high: UInt16, yes: Slice(UInt16), no: Slice(UInt16)},
      element_type: UInt16 do
      x = load(:input)
      accepted = between(x, :low, :high)
      output = choose(accepted, :yes, :yes)
      store(:dst, output)
      first_match(accepted)
    end
  end
{% end %}
{% end %}

describe "typed SSA graph value numbering" do
  {% if flag?(:x86_64) %}
    it "coalesces repeated pure expressions without changing native results or a distinct bound predicate" do
      [0, 1, 7, 8, 9, 16, 17, 32, 33, 257, 4097].each do |n|
        input = Slice(UInt16).new(n) { |i| ((i * 15427 + 631) & 65535).to_u16 }
        yes = Slice(UInt16).new(n) { |i| (i * 7).to_u16! }
        no = Slice(UInt16).new(n) { |i| (i * 41).to_u16! }
        ranges = {20_u16, 450_u16, 30000_u16, 44000_u16}
        expected = Slice(UInt16).new(n)
        first = nil.as(Int32?)
        input.each_with_index do |v, i|
          a = v >= ranges[0] && v <= ranges[1]
          b = v >= ranges[2] && v <= ranges[3]
          bit = a != b
          expected[i] = bit ? yes[i] : no[i]
          first ||= i if bit
        end
        [SIMD::Backend::SSE2, SIMD::Backend::AVX2].each do |backend|
          next unless SIMD::CPU.supported?(backend)
          target = backend.sse2? ? SIMD::X86::SSE2 : SIMD::X86::AVX2
          out_opt = Slice(UInt16).new(n)
          out_distinct = Slice(UInt16).new(n)
          if backend.sse2?
            SIMD::X86::SSE2.optimizer_value_numbering(out_opt, input, *ranges, yes, no).should eq(first)
            SIMD::X86::SSE2.optimizer_distinct_bounds(out_distinct, input, *ranges, yes, no).should eq(first)
          else
            SIMD::X86::AVX2.optimizer_value_numbering(out_opt, input, *ranges, yes, no).should eq(first)
            SIMD::X86::AVX2.optimizer_distinct_bounds(out_distinct, input, *ranges, yes, no).should eq(first)
          end
          out_opt.should eq(expected)
          out_distinct.should eq(expected)
        end
      end
    end

    it "folds identical selections while preserving final first-match semantics" do
      [0, 1, 8, 9, 16, 17, 33, 1025].each do |n|
        input = Slice(UInt16).new(n) { |i| (i * 87).to_u16! }
        yes = Slice(UInt16).new(n) { |i| (i * 17).to_u16! }
        no = Slice(UInt16).new(n, 0_u16)
        expected_first = input.index { |v| v >= 50_u16 && v <= 250_u16 }
        [SIMD::Backend::SSE2, SIMD::Backend::AVX2].each do |backend|
          next unless SIMD::CPU.supported?(backend)
          dst = Slice(UInt16).new(n, 0x1234_u16)
          if backend.sse2?
            SIMD::X86::SSE2.optimizer_identical_branches(dst, input, 50_u16, 250_u16, yes, no).should eq(expected_first)
          else
            SIMD::X86::AVX2.optimizer_identical_branches(dst, input, 50_u16, 250_u16, yes, no).should eq(expected_first)
          end
          dst.should eq(yes)
        end
      end
    end
  {% end %}
end
