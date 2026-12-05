require "./spec_helper"
require "../src/simd/compiler"

module SIMD::X86::GeneratedFamily
  SIMD::KernelCompiler.compile_family :r31_mul_widen_u16,
    params: {dst: Slice(UInt16), input: Slice(UInt16), src_other: Slice(UInt16)}, element_type: UInt16 do
    x = load(:input)
    y = load(:src_other)
    p = mul_wrap(x, y)
    store(:dst, p)
    sum_widen(p)
  end
end

describe "R31/R32 native UInt16 multiply and widened sum" do
  it "agrees with independent scalar wrapping multiplication on all backends" do
    [0, 1, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 127, 257, 1025].each do |n|
      input = Slice(UInt16).new(n) { |i| (i.to_i64 &* 0x9e3779b9_i64 &+ 0x7fffffff_i64).to_u16! }
      other = Slice(UInt16).new(n) { |i| (i.to_i64 &* 0x72e459d1_i64 &+ 0x12345678_i64).to_u16! }
      oracle = input.zip(other).map { |a, b| a &* b }
      sum = oracle.reduce(0_u64) { |total, v| total + v.to_u64 }
      {SIMD::Backend::Scalar, SIMD::Backend::SSE2, SIMD::Backend::AVX2, SIMD::Backend::Auto}.each do |backend|
        next if backend != SIMD::Backend::Scalar && backend != SIMD::Backend::Auto && !SIMD::CPU.supported?(backend)
        dst = Slice(UInt16).new(n, 0_u16)
        SIMD::X86::GeneratedFamily.r31_mul_widen_u16(dst, input, other, backend: backend).should eq(sum)
        dst.to_a.should eq(oracle)
      end
    end
  end

  it "permits exact aliases and rejects unsafe destinations before modifying data" do
    src = Slice(UInt16).new(17) { |i| (i * 201).to_u16! }
    other = Slice(UInt16).new(17) { |i| (i * 53).to_u16! }
    oracle = src.zip(other).map { |a, b| a &* b }
    result = oracle.reduce(0_u64) { |total, value| total + value.to_u64 }
    selected = SIMD::CPU.supported?(SIMD::Backend::SSE2) ? SIMD::Backend::SSE2 : SIMD::Backend::Scalar
    SIMD::X86::GeneratedFamily.r31_mul_widen_u16(src, src, other, backend: selected).should eq(result)
    src.to_a.should eq(oracle)
    buffer = Slice(UInt16).new(16, 0_u16)
    expect_raises(ArgumentError, /length mismatch/) { SIMD::X86::GeneratedFamily.r31_mul_widen_u16(buffer, src, other) }
    buffer.to_a.should eq(Array(UInt16).new(16, 0_u16))
    storage = Slice(UInt16).new(18, 0_u16)
    expect_raises(ArgumentError, /partial overlap/) { SIMD::X86::GeneratedFamily.r31_mul_widen_u16(storage[1, 17], storage[0, 17], other) }
    readonly = Slice(UInt16).new(buffer.to_unsafe, buffer.size, read_only: true)
    expect_raises(ArgumentError, /read-only/) { SIMD::X86::GeneratedFamily.r31_mul_widen_u16(readonly, buffer, buffer) }
  end
end
