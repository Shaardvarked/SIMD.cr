require "./spec_helper"
require "../src/simd/compiler"

{% if flag?(:x86_64) %}
{% for isa, target in {:sse2 => SIMD::X86::SSE2, :avx2 => SIMD::X86::AVX2} %}
  module {{target}}
    SIMD::KernelCompiler.compile :r21_i32_graph, {{isa}},
      params: {dst: Slice(Int32), input: Slice(Int32), low: Int32, high: Int32,
               yes: Slice(Int32), no: Slice(Int32), src_aux: Slice(Int32)},
      element_type: Int32 do
      x = load(:input)
      y = load(:yes)
      z = load(:no)
      aux = load(:src_aux)
      sum = add_wrap(x, y)
      difference = sub_wrap(x, z)
      mixed = bit_xor(difference, aux)
      greater = cmp_gt_signed(mixed, x)
      less = cmp_lt_signed(mixed, x)
      same = cmp_eq(mixed, aux)
      different = mask_or(greater, less)
      ordered = mask_and_not(different, same)
      ranged = between(sum, :low, :high)
      accepted = mask_xor(ranged, ordered)
      chosen = choose(accepted, :yes, :no)
      store(:dst, chosen)
      first_match(accepted)
    end
  end
{% end %}
{% end %}

module SIMD::X86::GeneratedFamily
  SIMD::KernelCompiler.compile_family :r21_i32_family,
    params: {dst: Slice(Int32), input: Slice(Int32), low: Int32, high: Int32,
             yes: Slice(Int32), no: Slice(Int32), src_aux: Slice(Int32)},
    element_type: Int32 do
    x = load(:input)
    y = load(:yes)
    z = load(:no)
    aux = load(:src_aux)
    sum = add_wrap(x, y)
    difference = sub_wrap(x, z)
    mixed = bit_xor(difference, aux)
    greater = cmp_gt_signed(mixed, x)
    less = cmp_lt_signed(mixed, x)
    same = cmp_eq(mixed, aux)
    different = mask_or(greater, less)
    ordered = mask_and_not(different, same)
    ranged = between(sum, :low, :high)
    accepted = mask_xor(ranged, ordered)
    chosen = choose(accepted, :yes, :no)
    store(:dst, chosen)
    first_match(accepted)
  end
end

describe "R21 signed 32-bit macro graph compiler" do
  it "matches independent widened-arithmetic and signed-order oracles for scalar, SSE2 and AVX2" do
    edges = [Int32::MIN, Int32::MIN + 1, -123456789, -1, 0, 1, 127, 0x7ffffffe, Int32::MAX]
    [0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 257, 4099].each do |n|
      [0, 1, 3].each do |offset|
        backing = Slice(Int32).new(n + offset + 2) { |i| edges[(i * 7 + i // 3) % edges.size] }
        input = backing[offset, n]
        yes = Slice(Int32).new(n) { |i| edges[(i * 5 + 3) % edges.size] }
        no = Slice(Int32).new(n) { |i| edges[(i * 3 + 1) % edges.size] }
        aux = Slice(Int32).new(n) { |i| (i.to_i64 &* 312871_i64).to_i32! ^ Int32::MIN }
        [{Int32::MIN, Int32::MAX}, {Int32::MIN, -1}, {0, Int32::MAX}, {-1, 1}, {Int32::MAX, Int32::MAX}, {Int32::MIN, Int32::MIN}].each do |low, high|
          expected = Slice(Int32).new(n)
          first = nil.as(Int32?)
          n.times do |i|
            value = input[i]
            sum = (value.to_i64 + yes[i].to_i64).to_i32!
            difference = (value.to_i64 - no[i].to_i64).to_i32!
            mixed = difference ^ aux[i]
            ordered = (mixed > value || mixed < value) && mixed != aux[i]
            accepted = (sum >= low && sum <= high) != ordered
            expected[i] = accepted ? yes[i] : no[i]
            first ||= i if accepted
          end
          {SIMD::Backend::Scalar, SIMD::Backend::SSE2, SIMD::Backend::AVX2, SIMD::Backend::Auto}.each do |backend|
            next unless SIMD::CPU.supported?(backend)
            padded = Slice(Int32).new(n + 4, 0x3d5f2341_i32)
            target = padded[1, n]
            SIMD::X86::GeneratedFamily.r21_i32_family(target, input, low, high, yes, no, aux, backend: backend).should eq(first)
            target.should eq(expected)
            padded[0].should eq(0x3d5f2341_i32)
            padded[n + 1, 3].all?(&.== 0x3d5f2341_i32).should be_true
          end
        end
      end
    end
  end

  it "rejects invalid inclusive ranges before touching output" do
    input = Slice(Int32).new(37, Int32::MIN)
    yes = Slice(Int32).new(37, -1)
    no = Slice(Int32).new(37, 1)
    aux = Slice(Int32).new(37, 17)
    dst = Slice(Int32).new(37, 123)
    expect_raises(ArgumentError, /invalid inclusive range/) do
      SIMD::X86::GeneratedFamily.r21_i32_family(dst, input, 1, -1, yes, no, aux)
    end
    dst.all?(&.== 123).should be_true
  end
end
