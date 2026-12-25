require "./spec-helper"
require "../src/SIMD/compiler"

module SIMD::X86::Family::Generated
  SIMD::Kernel::Compiler.compile_family :widen_only_unsigned_word_widen,
    params: {input: Slice(UInt16)}, element_type: UInt16 do
    values = load(:input)
    sum_widen(values)
  end

  SIMD::Kernel::Compiler.compile_family :widen_only_signed_dword_widen,
    params: {input: Slice(Int32)}, element_type: Int32 do
    values = load(:input)
    sum_widen(values)
  end
end

describe "reduction-only 64-bit accumulation" do
  it "widens a large unsigned word sum beyond UInt32 without carry loss" do
    data = Slice(UInt16).new(131_073, UInt16::MAX)
    expected = data.size.to_u64 * UInt16::MAX.to_u64
    expected.should be > UInt32::MAX.to_u64
    {SIMD::Backend::Scalar, SIMD::Backend::SSE2, SIMD::Backend::AVX2, SIMD::Backend::Auto}.each do |backend|
      next if backend != SIMD::Backend::Scalar && backend != SIMD::Backend::Auto && !SIMD::CPU.supported?(backend)
      SIMD::X86::Family::Generated.widen_only_unsigned_word_widen(data, backend: backend).should eq(expected)
      SIMD::X86::Family::Generated.widen_only_unsigned_word_widen(Slice(UInt16).new(0), backend: backend).should eq(0_u64)
    end
  end

  it "sign-extends negative dwords before widened accumulation" do
    data = Slice(Int32).new(17, Int32::MIN)
    expected = data.size.to_i64 * Int32::MIN.to_i64
    expected.should be < Int32::MIN.to_i64
    {SIMD::Backend::Scalar, SIMD::Backend::SSE2, SIMD::Backend::AVX2, SIMD::Backend::Auto}.each do |backend|
      next if backend != SIMD::Backend::Scalar && backend != SIMD::Backend::Auto && !SIMD::CPU.supported?(backend)
      SIMD::X86::Family::Generated.widen_only_signed_dword_widen(data, backend: backend).should eq(expected)
      SIMD::X86::Family::Generated.widen_only_signed_dword_widen(Slice(Int32).new(0), backend: backend).should eq(0_i64)
    end
  end
end
