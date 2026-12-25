require "./spec-helper"
require "../src/SIMD/compiler"

{% if flag?(:x86_64) %}
{% for isa, target in {:sse2 => SIMD::X86::SSE2, :avx2 => SIMD::X86::AVX2} %}
  module {{target}}
    SIMD::Kernel::Compiler.compile :packed_out_word_bits, {{isa}},
      params: {dst: Bytes, input: Slice(UInt16), low: UInt16, high: UInt16},
      element_type: UInt16 do
      source = load(:input)
      predicate = between(source, :low, :high)
      store_packed(:dst, predicate)
      first_match(predicate)
    end
  end
{% end %}

module SIMD::X86::Family::Generated
  SIMD::Kernel::Compiler.compile_family :packed_out_word_family_bits,
    params: {dst: Bytes, input: Slice(UInt16), low: UInt16, high: UInt16},
    element_type: UInt16 do
    source = load(:input)
    predicate = between(source, :low, :high)
    store_packed(:dst, predicate)
    first_match(predicate)
  end
end

module Test::Packed::Scalar
  SIMD::Kernel::Compiler.compile :word_bits, :sse2,
    params: {dst: Bytes, input: Slice(UInt16), low: UInt16, high: UInt16},
    element_type: UInt16, scalar_only: true do
    source = load(:input)
    predicate = between(source, :low, :high)
    store_packed(:dst, predicate)
    first_match(predicate)
  end
end
{% end %}

describe "generated typed packed UInt16 output" do
  {% if flag?(:x86_64) %}
    it "matches an independent scalar bitset and first-match oracle across block boundaries and tails" do
      [0, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 255, 256, 257, 4097, 65537].each do |length|
        (0..2).each do |offset|
          backing = Slice(UInt16).new(length + offset + 1) { |i| ((i * 1847 + 19) & 65535).to_u16 }
          source = backing[offset, length]
          [{0_u16, 0_u16}, {4_u16, 510_u16}, {30000_u16, 40000_u16}, {0_u16, 65535_u16}, {65535_u16, 65535_u16}].each do |bounds|
            expected = Bytes.new((length + 7) // 8, 0_u8)
            first = nil.as(Int32?)
            source.each_with_index do |element, i|
              if element >= bounds[0] && element <= bounds[1]
                expected[i // 8] |= 1_u8 << (i % 8)
                first ||= i
              end
            end
            [SIMD::Backend::Scalar, SIMD::Backend::SSE2, SIMD::Backend::AVX2].each do |backend|
              next unless SIMD::CPU.supported?(backend)
              guarded = Bytes.new(expected.size + 13, 0xb6_u8)
              dst = guarded[7, expected.size]
              observed = case backend
                         when .scalar? then Test::Packed::Scalar.word_bits(dst, source, *bounds)
                         when .sse2?   then SIMD::X86::SSE2.packed_out_word_bits(dst, source, *bounds)
                         else               SIMD::X86::AVX2.packed_out_word_bits(dst, source, *bounds)
                         end
              observed.should eq(first)
              dst.should eq(expected)
              family_guard = Bytes.new(expected.size + 9, 0x9b_u8)
              family_dst = family_guard[4, expected.size]
              SIMD::X86::Family::Generated.packed_out_word_family_bits(family_dst, source, *bounds, backend: backend).should eq(first)
              family_dst.should eq(expected)
              family_guard[0, 4].all?(&.== 0x9b_u8).should be_true
              family_guard[4 + expected.size, 5].all?(&.== 0x9b_u8).should be_true
              guarded[0, 7].all?(&.== 0xb6_u8).should be_true
              guarded[7 + expected.size, 6].all?(&.== 0xb6_u8).should be_true
            end
          end
        end
      end
    end

    it "rejects unsafe packed-family calls before writes" do
      data = Slice(UInt16).new(17) { |i| (i * 101).to_u16 }
      dst = Bytes.new(3, 0x75_u8)
      # The backend is validated before the arguments, so use the best one this
      # CPU supports: SIMD_DISABLE_FEATURES can mask AVX2 and even SSE2, never
      # Scalar.
      backend = [SIMD::Backend::AVX2, SIMD::Backend::SSE2].find(SIMD::Backend::Scalar) { |b| SIMD::CPU.supported?(b) }
      call = ->(outbuf : Bytes, src : Slice(UInt16), lo : UInt16, hi : UInt16) do
        SIMD::X86::Family::Generated.packed_out_word_family_bits(outbuf, src, lo, hi, backend: backend)
      end
      expect_raises(ArgumentError, /packed destination length/) { call.call(Bytes.new(2), data, 0_u16, 100_u16) }
      expect_raises(ArgumentError, /invalid inclusive range/) { call.call(dst, data, 100_u16, 0_u16) }
      expect_raises(ArgumentError, /read-only/) { call.call(Bytes.new(dst.to_unsafe, 3, read_only: true), data, 0_u16, 100_u16) }
      expect_raises(ArgumentError, /overlaps source/) { call.call(Bytes.new(data.to_unsafe.as(UInt8*), 3), data, 0_u16, 100_u16) }
      expect_raises(ArgumentError, /unsupported/) do
        SIMD::X86::Family::Generated.packed_out_word_family_bits(dst, data, 0_u16, 100_u16, backend: SIMD::Backend::NEON)
      end
      dst.should eq(Bytes.new(3, 0x75_u8))
    end
  {% end %}
end
