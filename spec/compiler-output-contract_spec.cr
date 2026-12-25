require "./spec-helper"
require "../src/SIMD/compiler"

module SIMD::X86::Family::Generated
  SIMD::Kernel::Compiler.compile_family :reduce_store_only,
    params: {dst: Bytes, input: Bytes} do
    values = load(:input)
    store(:dst, values)
  end
  SIMD::Kernel::Compiler.compile_family :reduce_store_and_count,
    params: {dst: Bytes, input: Bytes, low: UInt8, high: UInt8} do
    x = load(:input)
    m = between(x, :low, :high)
    store(:dst, x)
    count_match(m)
  end
  SIMD::Kernel::Compiler.compile_family :reduce_store_and_sum,
    params: {dst: Slice(UInt32), input: Slice(UInt32)}, element_type: UInt32 do
    x = load(:input)
    y = shl_const(x, 1)
    store(:dst, y)
    sum_wrap(y)
  end
end

describe "optional scalar and vector graph outputs" do
  it "supports an ordered optional store followed by a scalar reduction" do
    [0, 1, 15, 16, 17, 31, 32, 33, 72].each do |n|
      bytes = Bytes.new(n) { |i| (i * 71).to_u8! }
      words = Slice(UInt32).new(n) { |i| (i.to_u32! &* 0x71ed4823_u32) }
      {SIMD::Backend::Scalar, SIMD::Backend::SSE2, SIMD::Backend::AVX2, SIMD::Backend::Auto}.each do |backend|
        next if backend != SIMD::Backend::Scalar && backend != SIMD::Backend::Auto && !SIMD::CPU.supported?(backend)
        out_bytes = Bytes.new(n, 0xee_u8)
        SIMD::X86::Family::Generated.reduce_store_and_count(out_bytes, bytes, 18_u8, 145_u8, backend: backend).should eq(bytes.count { |b| b >= 18 && b <= 145 })
        out_bytes.should eq(bytes)
        out_words = Slice(UInt32).new(n)
        SIMD::X86::Family::Generated.reduce_store_and_sum(out_words, words, backend: backend).should eq(words.reduce(0_u32) { |s, v| s &+ (v << 1) })
        out_words.should eq(words.map { |v| v << 1 }.to_slice)
      end
    end
  end

  it "permits a store-only graph with Nil return" do
    [0, 1, 15, 16, 17, 31, 32, 33].each do |n|
      input = Bytes.new(n) { |i| (i * 17 % 256).to_u8 }
      {SIMD::Backend::Scalar, SIMD::Backend::SSE2, SIMD::Backend::AVX2, SIMD::Backend::Auto}.each do |backend|
        next if backend != SIMD::Backend::Scalar && backend != SIMD::Backend::Auto && !SIMD::CPU.supported?(backend)
        dst = Bytes.new(n, 0xa5_u8)
        SIMD::X86::Family::Generated.reduce_store_only(dst, input, backend: backend).should be_nil
        dst.should eq(input)
      end
    end
  end
  it "rejects invalid output length and leaves all output bytes untouched" do
    input = Bytes[1, 2, 3, 4]
    dst = Bytes.new(3, 0xa5_u8)
    expect_raises(ArgumentError, /length mismatch/) { SIMD::X86::Family::Generated.reduce_store_and_count(dst, input, 1_u8, 3_u8) }
    dst.should eq(Bytes.new(3, 0xa5_u8))
  end
end
