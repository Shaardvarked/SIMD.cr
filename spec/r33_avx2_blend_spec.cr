require "./spec_helper"
require "../src/simd/compiler"

module SIMD::X86::GeneratedFamily
  # The first alternative remains live after choose, forcing the allocator
  # to consider reuse of the *false* branch's final source register.
  SIMD::KernelCompiler.compile_family :r33_blend_false_reuse,
    params: {dst: Slice(UInt32), input: Slice(UInt32), src_other: Slice(UInt32)}, element_type: UInt32 do
    a = load(:input)
    b = load(:src_other)
    predicate = cmp_lt_unsigned(a, b)
    chosen = choose(predicate, a, b)
    total = add_wrap(chosen, a)
    store(:dst, total)
  end

  # Conversely, this graph can reuse the true operand while preserving the
  # later use of the false operand.
  SIMD::KernelCompiler.compile_family :r33_blend_true_reuse,
    params: {dst: Slice(UInt32), input: Slice(UInt32), src_other: Slice(UInt32)}, element_type: UInt32 do
    a = load(:input)
    b = load(:src_other)
    predicate = cmp_lt_unsigned(a, b)
    chosen = choose(predicate, b, a)
    total = add_wrap(chosen, a)
    store(:dst, total)
  end
end

describe "R33 AVX2 blend instruction selection and register reuse" do
  it "selects the correct word lanes across both last-use directions" do
    [0, 1, 3, 4, 7, 8, 15, 16, 17, 31, 32, 65, 513].each do |n|
      a = Slice(UInt32).new(n) { |i| i.to_u32! &* 0x9e3779b9_u32 }
      b = Slice(UInt32).new(n) { |i| (i.to_u32! &* 0x72e459d1_u32) ^ 0x80000000_u32 }
      first = a.zip(b).map { |x, y| (x < y ? x : y) &+ x }
      second = a.zip(b).map { |x, y| (x < y ? y : x) &+ x }
      {SIMD::Backend::Scalar, SIMD::Backend::SSE2, SIMD::Backend::AVX2, SIMD::Backend::Auto}.each do |backend|
        next if backend != SIMD::Backend::Scalar && backend != SIMD::Backend::Auto && !SIMD::CPU.supported?(backend)
        first_result = Slice(UInt32).new(n, 0_u32)
        second_result = Slice(UInt32).new(n, 0_u32)
        SIMD::X86::GeneratedFamily.r33_blend_false_reuse(first_result, a, b, backend: backend)
        SIMD::X86::GeneratedFamily.r33_blend_true_reuse(second_result, a, b, backend: backend)
        first_result.to_a.should eq(first)
        second_result.to_a.should eq(second)
      end
    end
  end
end
