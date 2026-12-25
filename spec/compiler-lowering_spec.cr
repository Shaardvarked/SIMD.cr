require "./spec-helper"
require "../src/SIMD/compiler"
require "./support/compiler-fixtures/lowering-graphs"

# Deliberately independent of the compiler's scalar lowering: enumerate the
# 256 possible byte values, then select through a lookup table.
module Test::Lowering::Oracle
  def self.call(dst : Bytes, input : Bytes, a : Tuple(UInt8, UInt8), b : Tuple(UInt8, UInt8), yes : Bytes, no : Bytes, mode : Symbol)
    mask = Array(Bool).new(256) do |value|
      left = (a[0].to_i..a[1].to_i).includes?(value)
      right = (b[0].to_i..b[1].to_i).includes?(value)
      case mode
      when :or       then left || right
      when :exclude  then left && !right
      when :and      then left && right
      when :xor      then left != right
      when :same_xor then false
      when :dead     then left
      else                raise "invalid mode"
      end
    end
    first = nil.as(Int32?)
    input.each_with_index do |byte, i|
      hit = mask[byte]
      first ||= i if hit
      dst[i] = hit ? yes[i] : no[i]
    end
    first
  end
end

{% if flag?(:x86_64) %}
  private def lowering_backend_calls(backend : SIMD::Backend, mode : Symbol, dst : Bytes, input : Bytes, bounds : Tuple(UInt8, UInt8, UInt8, UInt8), yes : Bytes, no : Bytes)
    if backend.avx2?
      lowering_invoke(SIMD::X86::AVX2, mode, dst, input, bounds, yes, no)
    else
      lowering_invoke(SIMD::X86::SSE2, mode, dst, input, bounds, yes, no)
    end
  end

  private def lowering_invoke(backend : T.class, mode : Symbol, dst : Bytes, input : Bytes, bounds : Tuple(UInt8, UInt8, UInt8, UInt8), yes : Bytes, no : Bytes) forall T
    case mode
    when :or         then backend.lowering_union_minmax(dst, input, *bounds, 77_u8, yes, no)
    when :reordered  then backend.lowering_union_reordered(dst, input, *bounds, 77_u8, yes, no)
    when :saturating then backend.lowering_union_saturating(dst, input, *bounds, 77_u8, yes, no)
    when :exclude    then backend.lowering_exclude_minmax(dst, input, *bounds, yes, no)
    when :xor        then backend.lowering_mask_xor(dst, input, *bounds, yes, no)
    when :and        then backend.lowering_mask_and(dst, input, *bounds, yes, no)
    when :same_xor   then backend.lowering_same_xor(dst, input, bounds[0], bounds[1], yes, no)
    when :dead       then backend.lowering_dead(dst, input, *bounds, yes, no)
    else                  raise "unknown graph"
    end
  end
{% end %}

describe "explicit ABI, lowering alternatives and mask operations" do
  {% if flag?(:x86_64) %}
    it "compares against an enumerated oracle for both ISAs over tails, alignments and range shapes" do
      modes = [:or, :reordered, :saturating, :exclude, :xor, :and, :same_xor, :dead]
      cases = [
        {0_u8, 0_u8, 255_u8, 255_u8}, {0_u8, 255_u8, 0_u8, 255_u8},
        {31_u8, 31_u8, 48_u8, 48_u8}, {30_u8, 90_u8, 60_u8, 140_u8},
        {0_u8, 127_u8, 128_u8, 255_u8}, {192_u8, 255_u8, 180_u8, 210_u8},
      ]
      [0, 1, 15, 16, 17, 31, 32, 33, 65, 257, 4096, 4097, 1_048_576].each do |n|
        [0, 1, 31].each do |offset|
          input = Bytes.new(n + offset) { |i| ((i * 31 + 17) & 255).to_u8 }[offset, n]
          yes = Bytes.new(n, 7_u8)
          no = Bytes.new(n, 245_u8)
          cases.each do |bounds|
            modes.each do |mode|
              expected = Bytes.new(n)
              expected_mode = (mode == :reordered || mode == :saturating) ? :or : mode
              first = Test::Lowering::Oracle.call(expected, input, {bounds[0], bounds[1]}, {bounds[2], bounds[3]}, yes, no, expected_mode)
              [SIMD::Backend::SSE2, SIMD::Backend::AVX2].each do |backend|
                next unless SIMD::CPU.supported?(backend)
                storage = Bytes.new(n + offset + 32, 0xa5_u8)
                dst = storage[offset, n]
                lowering_backend_calls(backend, mode, dst, input, bounds, yes, no).should eq(first)
                dst.should eq(expected)
                storage[0, offset].all? { |byte| byte == 0xa5_u8 }.should be_true
                storage[offset + n, 32].all? { |byte| byte == 0xa5_u8 }.should be_true
              end
            end
          end
        end
      end
    end

    it "reproduces the single-range select and packed outputs in both native lowerings" do
      [0, 1, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 257, 4096].each do |n|
        [{0_u8, 0_u8}, {0_u8, 255_u8}, {17_u8, 190_u8}, {200_u8, 200_u8}].each do |(low, high)|
          input = Bytes.new(n) { |i| ((i * 67 + 13) & 255).to_u8 }
          yes = Bytes.new(n) { |i| ((i * 3 + 5) & 255).to_u8 }
          no = Bytes.new(n) { |i| ((i * 11 + 17) & 255).to_u8 }
          selected = Bytes.new(n)
          first = nil.as(Int32?)
          packed = Bytes.new((n + 7) // 8)
          input.each_with_index do |byte, i|
            hit = (low.to_i..high.to_i).includes?(byte.to_i)
            first ||= i if hit
            selected[i] = hit ? yes[i] : no[i]
            packed[i >> 3] |= 1_u8 << (i & 7) if hit
          end
          [SIMD::Backend::SSE2, SIMD::Backend::AVX2].each do |backend|
            next unless SIMD::CPU.supported?(backend)
            dst = Bytes.new(n)
            bits = Bytes.new((n + 7) // 8, 0xff_u8)
            if backend.avx2?
              SIMD::X86::AVX2.lowering_single_minmax(dst, input, low, high, yes, no).should eq(first)
              dst.should eq(selected)
              SIMD::X86::AVX2.select_byte_range_generated(dst, input, low, high, yes, no).should eq(first)
              dst.should eq(selected)
              SIMD::X86::AVX2.lowering_packed_minmax(bits, input, low, high).should eq(first)
              bits.should eq(packed)
              SIMD::X86::AVX2.range_mask_packed_generated(bits, input, low, high).should eq(first)
            else
              SIMD::X86::SSE2.lowering_single_minmax(dst, input, low, high, yes, no).should eq(first)
              dst.should eq(selected)
              SIMD::X86::SSE2.select_byte_range_generated(dst, input, low, high, yes, no).should eq(first)
              dst.should eq(selected)
              SIMD::X86::SSE2.lowering_packed_minmax(bits, input, low, high).should eq(first)
              bits.should eq(packed)
              SIMD::X86::SSE2.range_mask_packed_generated(bits, input, low, high).should eq(first)
            end
            bits.should eq(packed)
          end
        end
      end
    end

    it "keeps explicit signature stable when pure predicates reorder or die" do
      input = Bytes[0, 15, 33, 90, 150, 220, 250]
      yes = Bytes.new(input.size, 13_u8)
      no = Bytes.new(input.size, 17_u8)
      dst = Bytes.new(input.size)
      [SIMD::Backend::SSE2, SIMD::Backend::AVX2].each do |backend|
        next unless SIMD::CPU.supported?(backend)
        lhs = lowering_backend_calls(backend, :or, dst, input, {10_u8, 70_u8, 150_u8, 230_u8}, yes, no)
        lhs.should eq(lowering_backend_calls(backend, :reordered, dst, input, {10_u8, 70_u8, 150_u8, 230_u8}, yes, no))
        rhs = lowering_backend_calls(backend, :dead, dst, input, {10_u8, 70_u8, 150_u8, 230_u8}, yes, no)
        rhs.should eq(1)
      end
    end

    it "preserves full-vector and scalar-tail behavior under exact destination aliases" do
      [16, 17, 32, 33, 64, 65].each do |n|
        ranges = {20_u8, 150_u8, 90_u8, 230_u8}
        original = Bytes.new(n) { |i| ((i * 29 + 17) & 255).to_u8 }
        yes_original = Bytes.new(n) { |i| ((i * 3 + 7) & 255).to_u8 }
        no_original = Bytes.new(n) { |i| ((i * 5 + 13) & 255).to_u8 }
        [:or, :xor, :and, :exclude].each do |mode|
          expected = Bytes.new(n)
          first = Test::Lowering::Oracle.call(expected, original, {ranges[0], ranges[1]}, {ranges[2], ranges[3]}, yes_original, no_original, mode)
          [SIMD::Backend::SSE2, SIMD::Backend::AVX2].each do |backend|
            next unless SIMD::CPU.supported?(backend)
            3.times do |which|
              input, yes, no = original.dup, yes_original.dup, no_original.dup
              dst = {input, yes, no}[which]
              lowering_backend_calls(backend, mode, dst, input, ranges, yes, no).should eq(first)
              dst.should eq(expected)
            end
          end
        end
      end
    end
  {% end %}
end
