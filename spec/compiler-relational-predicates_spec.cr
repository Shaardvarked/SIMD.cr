require "./spec-helper"
require "../src/SIMD/compiler"

module SIMD::X86::Family::Generated
  SIMD::Kernel::Compiler.compile_family :relational_relations_i32,
    params: {input: Slice(Int32), src_rhs: Slice(Int32)}, element_type: Int32 do
    a = load(:input)
    b = load(:src_rhs)
    le = cmp_le_signed(a, b)
    ge = cmp_ge_signed(b, a)
    ne = cmp_ne(a, b)
    eq = mask_not(ne)
    different = mask_not(eq)
    both = mask_and(le, ge)
    matches = mask_and(both, different)
    count_match(matches)
  end
end

describe "richer signed comparisons" do
  it "agrees with independent signed reference including extremes" do
    [0, 1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 129].each do |n|
      a = Slice(Int32).new(n) { |i| [Int32::MIN, Int32::MAX, -1, 0, 1, 47, -100][i % 7] }
      b = Slice(Int32).new(n) { |i| [Int32::MAX, Int32::MIN, -1, 0, 3, 47, 10][i % 7] }
      expected = a.each_index.count { |i| a[i] < b[i] }
      {SIMD::Backend::Scalar, SIMD::Backend::SSE2, SIMD::Backend::AVX2, SIMD::Backend::Auto}.each do |backend|
        next if backend != SIMD::Backend::Scalar && backend != SIMD::Backend::Auto && !SIMD::CPU.supported?(backend)
        SIMD::X86::Family::Generated.relational_relations_i32(a, b, backend: backend).should eq(expected)
      end
    end
  end
end
