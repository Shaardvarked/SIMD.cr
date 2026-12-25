require "./spec-helper"
require "../src/SIMD/compiler"
require "./support/compiler-fixtures/byte-set-reference"
require "./support/compiler-fixtures/lifetime-graphs"

{% if flag?(:x86_64) %}
  private def ownership_native(dst : Bytes, input : Bytes, bounds : Tuple(UInt8, UInt8, UInt8, UInt8), yes : Bytes, no : Bytes, exclude : Bool, backend : SIMD::Backend)
    if backend.avx2?
      if exclude
        SIMD::X86::AVX2.exclude_range_generated(dst, input, *bounds, yes, no)
      else
        SIMD::X86::AVX2.classify_select_generated(dst, input, *bounds, yes, no)
      end
    else
      if exclude
        SIMD::X86::SSE2.exclude_range_generated(dst, input, *bounds, yes, no)
      else
        SIMD::X86::SSE2.classify_select_generated(dst, input, *bounds, yes, no)
      end
    end
  end

  private def ownership_backends
    [SIMD::Backend::SSE2, SIMD::Backend::AVX2].select { |b| SIMD::CPU.supported?(b) }
  end
{% end %}

describe "composed predicates and register ownership" do
  {% if flag?(:x86_64) %}
    it "matches independently enumerated sets over boundaries, alignments and range shapes" do
      ranges = [
        {0_u8, 0_u8, 255_u8, 255_u8}, {30_u8, 90_u8, 180_u8, 240_u8},
        {30_u8, 180_u8, 90_u8, 220_u8}, {50_u8, 50_u8, 50_u8, 50_u8},
        {0_u8, 255_u8, 0_u8, 255_u8}, {0_u8, 255_u8, 100_u8, 100_u8},
        {128_u8, 240_u8, 192_u8, 255_u8}, {0_u8, 127_u8, 128_u8, 255_u8},
      ]
      [0, 1, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 255, 256, 257, 4095, 4096, 4097, 1_048_576].each do |n|
        [0, 1, 31].each do |offset|
          input = Bytes.new(n + 32) { |i| ((i * 53 + 19) & 255).to_u8 }[offset, n]
          yes = Bytes.new(n + 8) { |i| ((i * 17 + 71) & 255).to_u8 }[3, n]
          no = Bytes.new(n + 8) { |i| ((i * 119 + 53) & 255).to_u8 }[5, n]
          ranges.each do |bounds|
            [false, true].each do |exclude|
              expected = Bytes.new(n)
              first = Test::Ownership::Reference.select(expected, input, *bounds, yes, no, exclude)
              ownership_backends.each do |backend|
                storage = Bytes.new(n + 64, 0xa9_u8)
                dst = storage[offset, n]
                ownership_native(dst, input, bounds, yes, no, exclude, backend).should eq(first)
                dst.should eq(expected)
                storage[0, offset].all? { |v| v == 0xa9_u8 }.should be_true
                storage[offset + n, storage.size - offset - n].all? { |v| v == 0xa9_u8 }.should be_true
              end
            end
          end
        end
      end
    end

    it "keeps the combined predicate alive until an isolated late first match" do
      n = 97
      input = Bytes.new(n, 250_u8)
      yes = Bytes.new(n, 21_u8)
      no = Bytes.new(n, 39_u8)
      dst = Bytes.new(n)
      n.times do |position|
        [false, true].each do |exclude|
          input.fill(250_u8)
          input[position] = position.even? ? 48_u8 : 65_u8
          bounds = exclude ? {40_u8, 90_u8, 70_u8, 80_u8} : {48_u8, 57_u8, 65_u8, 90_u8}
          ownership_backends.each do |backend|
            ownership_native(dst, input, bounds, yes, no, exclude, backend).should eq(position)
            n.times { |i| dst[i].should eq(i == position ? 21_u8 : 39_u8) }
          end
        end
      end
      input.fill(250_u8)
      ownership_backends.each do |backend|
        ownership_native(dst, input, {48_u8, 57_u8, 65_u8, 90_u8}, yes, no, false, backend).should be_nil
      end
    end

    it "preserves every permitted exact destination alias and equal choice arms" do
      [1, 16, 17, 32, 33, 65, 257].each do |n|
        bounds = {20_u8, 190_u8, 120_u8, 220_u8}
        original = {Bytes.new(n) { |i| ((i * 17 + 5) & 255).to_u8 },
                    Bytes.new(n) { |i| ((i * 31 + 8) & 255).to_u8 },
                    Bytes.new(n) { |i| ((i * 43 + 9) & 255).to_u8 }}
        [false, true].each do |exclude|
          expected = Bytes.new(n)
          first = Test::Ownership::Reference.select(expected, original[0], *bounds, original[1], original[2], exclude)
          ownership_backends.each do |backend|
            3.times do |which|
              a, b, c = original[0].dup, original[1].dup, original[2].dup
              dst = {a, b, c}[which]
              ownership_native(dst, a, bounds, b, c, exclude, backend).should eq(first)
              dst.should eq(expected)
            end
            dst = Bytes.new(n)
            if backend.avx2?
              SIMD::X86::AVX2.ownership_identical_arms(dst, original[0], 0_u8, 255_u8, original[1], original[2]).should eq(0)
            else
              SIMD::X86::SSE2.ownership_identical_arms(dst, original[0], 0_u8, 255_u8, original[1], original[2]).should eq(0)
            end
            dst.should eq(original[1])
          end
        end
      end
    end

    it "preserves a live destructive operand and distinct packed/search predicates" do
      [0, 1, 15, 16, 17, 31, 32, 33, 65, 257, 4097].each do |n|
        input = Bytes.new(n) { |i| ((i * 23 + 1) & 255).to_u8 }
        yes = Bytes.new(n, 73_u8)
        no = Bytes.new(n, 29_u8)
        bounds = {20_u8, 180_u8, 110_u8, 230_u8}
        expected = Bytes.new(n)
        Test::Ownership::Reference.select(expected, input, *bounds, yes, no, true)
        first_b = input.index { |v| (110..230).includes?(v.to_i) }
        expected_packed = Bytes.new((n + 7) // 8)
        input.each_with_index { |v, i| expected_packed[i >> 3] |= 1_u8 << (i & 7) if (20..230).includes?(v.to_i) }
        ownership_backends.each do |backend|
          dst = Bytes.new(n)
          packed = Bytes.new((n + 7) // 8, 0xff_u8)
          if backend.avx2?
            SIMD::X86::AVX2.ownership_lifetime(dst, input, *bounds, yes, no).should eq(first_b)
            SIMD::X86::AVX2.ownership_packed_distinct(packed, input, *bounds).should eq(first_b)
          else
            SIMD::X86::SSE2.ownership_lifetime(dst, input, *bounds, yes, no).should eq(first_b)
            SIMD::X86::SSE2.ownership_packed_distinct(packed, input, *bounds).should eq(first_b)
          end
          dst.should eq(expected)
          packed.should eq(expected_packed)
        end
      end
    end
  {% end %}
end
