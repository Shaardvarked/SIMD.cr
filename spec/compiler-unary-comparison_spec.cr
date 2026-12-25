require "./spec-helper"
require "../src/SIMD/compiler"

module SIMD::X86::Family::Generated
  SIMD::Kernel::Compiler.compile_family :unary_cmp_complements,
    params: {dst: Bytes, input: Bytes, src_rhs: Bytes} do
    a = load(:input)
    b = load(:src_rhs)
    changed = cmp_ne(a, b)
    unchanged = mask_not(changed)
    restored = mask_not(unchanged)
    xor = bit_xor(a, b)
    negative = bit_not(xor)
    restored_xor = bit_not(negative)
    store(:dst, restored_xor)
    count_match(restored)
  end
end

describe "unary complement and inequality" do
  it "matches independent byte XOR and inequality for scalar/SSE2/AVX2/auto" do
    [0, 1, 7, 15, 16, 17, 31, 32, 33, 64, 257].each do |n|
      a = Bytes.new(n) { |i| ((i * 19 + 201) & 255).to_u8 }
      b = Bytes.new(n) { |i| ((i * 37 + 17) & 255).to_u8 }
      {SIMD::Backend::Scalar, SIMD::Backend::SSE2, SIMD::Backend::AVX2, SIMD::Backend::Auto}.each do |backend|
        next if backend != SIMD::Backend::Scalar && backend != SIMD::Backend::Auto && !SIMD::CPU.supported?(backend)
        dest = Bytes.new(n, 0x5a_u8)
        SIMD::X86::Family::Generated.unary_cmp_complements(dest, a, b, backend: backend).should eq(n.times.count { |i| a[i] != b[i] })
        dest.should eq(Bytes.new(n) { |i| a[i] ^ b[i] })
      end
    end
  end
end
