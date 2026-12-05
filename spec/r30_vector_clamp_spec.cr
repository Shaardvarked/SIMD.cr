require "./spec_helper"
require "../src/simd/compiler"

module SIMD::X86::GeneratedFamily
  SIMD::KernelCompiler.compile_family :r30_clamp_i32,
    params: {dst: Slice(Int32), input: Slice(Int32), src_lower: Slice(Int32), src_upper: Slice(Int32)}, element_type: Int32 do
    value = load(:input)
    lo = load(:src_lower)
    hi = load(:src_upper)
    clamped = clamp_value(value, lo, hi)
    store(:dst, clamped)
  end
end

describe "R30 vector-valued clamp" do
  it "implements min(max(value, lower), upper), including inverted bounds" do
    [0, 1, 3, 4, 7, 8, 9, 15, 16, 17, 33, 257].each do |n|
      src = Slice(Int32).new(n) { |i| [Int32::MIN, Int32::MAX, -44, 0, 15, 49, 101][i % 7] }
      lower = Slice(Int32).new(n) { |i| [-18, 30, Int32::MIN, Int32::MAX, -1][i % 5] }
      upper = Slice(Int32).new(n) { |i| [18, -30, Int32::MAX, Int32::MIN, 7][i % 5] }
      expected = Slice(Int32).new(n) { |i| ((src[i] > lower[i] ? src[i] : lower[i]) < upper[i] ? (src[i] > lower[i] ? src[i] : lower[i]) : upper[i]) }
      {SIMD::Backend::Scalar, SIMD::Backend::SSE2, SIMD::Backend::AVX2, SIMD::Backend::Auto}.each do |backend|
        next if backend != SIMD::Backend::Scalar && backend != SIMD::Backend::Auto && !SIMD::CPU.supported?(backend)
        output = Slice(Int32).new(n, -13)
        SIMD::X86::GeneratedFamily.r30_clamp_i32(output, src, lower, upper, backend: backend).should be_nil
        output.should eq(expected)
      end
    end
  end
end
