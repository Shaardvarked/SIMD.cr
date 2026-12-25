require "./spec-helper"
require "../src/SIMD/compiler"

module SIMD::X86::Family::Generated
  SIMD::Kernel::Compiler.compile_family :alloc_shared_zero_and_cse,
    params: {input: Bytes, src_other: Bytes, low: UInt8, high: UInt8} do
    x = load(:input)
    y = load(:src_other)
    mask = between(x, :low, :high)
    left = mul_wrap(x, y)
    right = mul_wrap(y, x)
    both = add_wrap(left, right)
    selected = choose(mask, both, x)
    sum_widen(selected)
  end
end

describe "invariant reuse and multiply value numbering" do
  it "deduplicates commutative products and reuses the range zero vector" do
    [0, 1, 15, 16, 17, 31, 32, 33, 255, 512].each do |n|
      x = Bytes.new(n) { |i| (i * 131 + 17).to_u8! }
      y = Bytes.new(n) { |i| (i * 47 + 201).to_u8! }
      expected = x.zip(y).reduce(0_u64) do |sum, (a, b)|
        twice = (a &* b) &+ (a &* b)
        sum + (a >= 33_u8 && a <= 197_u8 ? twice.to_u64 : a.to_u64)
      end
      {SIMD::Backend::Scalar, SIMD::Backend::SSE2, SIMD::Backend::AVX2, SIMD::Backend::Auto}.each do |backend|
        next if backend != SIMD::Backend::Scalar && backend != SIMD::Backend::Auto && !SIMD::CPU.supported?(backend)
        SIMD::X86::Family::Generated.alloc_shared_zero_and_cse(x, y, 33_u8, 197_u8, backend: backend).should eq(expected)
      end
    end
  end
end
