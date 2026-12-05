require "./spec_helper"
require "../src/simd/compiler"

module SIMD::X86::GeneratedFamily
  SIMD::KernelCompiler.compile_family :r28_extrema_u32,
    params: {dst: Slice(UInt32), input: Slice(UInt32), src_rhs: Slice(UInt32)}, element_type: UInt32 do
    a = load(:input)
    b = load(:src_rhs)
    low = min_value(a, b)
    reverse = min_value(b, a)
    high = max_value(b, a)
    diff = sub_wrap(high, reverse)
    predicate = cmp_le_unsigned(low, high)
    store(:dst, diff)
    all_match(predicate)
  end

  SIMD::KernelCompiler.compile_family :r28_extrema_i16,
    params: {dst: Slice(Int16), input: Slice(Int16), src_rhs: Slice(Int16)}, element_type: Int16 do
    a = load(:input)
    b = load(:src_rhs)
    small = min_value(b, a)
    big = max_value(a, b)
    diff = sub_wrap(big, small)
    matches = cmp_ge_signed(big, small)
    store(:dst, diff)
    all_match(matches)
  end
end

describe "R28 vector min/max graph normalization" do
  it "selects correct unsigned extrema across sign boundary and vector tails" do
    [0, 1, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 65, 257].each do |n|
      a = Slice(UInt32).new(n) { |i| ((i.to_u64 * 7134493_u64) ^ (i.odd? ? 0x80000000_u64 : 0_u64)).to_u32! }
      b = Slice(UInt32).new(n) { |i| ((i.to_u64 * 2447231_u64) ^ (i.even? ? 0xffffffff_u64 : 0_u64)).to_u32! }
      {SIMD::Backend::Scalar, SIMD::Backend::SSE2, SIMD::Backend::AVX2, SIMD::Backend::Auto}.each do |backend|
        next if backend != SIMD::Backend::Scalar && backend != SIMD::Backend::Auto && !SIMD::CPU.supported?(backend)
        dest = Slice(UInt32).new(n, 0xfeed1234_u32)
        SIMD::X86::GeneratedFamily.r28_extrema_u32(dest, a, b, backend: backend).should be_true
        dest.should eq(Slice(UInt32).new(n) { |i| (a[i] < b[i] ? b[i] &- a[i] : a[i] &- b[i]) })
      end
    end
  end

  it "uses signed compare semantics at negative and positive boundaries" do
    [0, 1, 7, 8, 9, 15, 16, 17, 63].each do |n|
      a = Slice(Int16).new(n) { |i| (((i * 104729 + 59) & 65535) - 32768).to_i16! }
      b = Slice(Int16).new(n) { |i| (((i * 23071 + 71) & 65535) - 32768).to_i16! }
      {SIMD::Backend::Scalar, SIMD::Backend::SSE2, SIMD::Backend::AVX2, SIMD::Backend::Auto}.each do |backend|
        next if backend != SIMD::Backend::Scalar && backend != SIMD::Backend::Auto && !SIMD::CPU.supported?(backend)
        dest = Slice(Int16).new(n, -77_i16)
        SIMD::X86::GeneratedFamily.r28_extrema_i16(dest, a, b, backend: backend).should be_true
        dest.should eq(Slice(Int16).new(n) { |i| a[i] > b[i] ? a[i] &- b[i] : b[i] &- a[i] })
      end
    end
  end
end
