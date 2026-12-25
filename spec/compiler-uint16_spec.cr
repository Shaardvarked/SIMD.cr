require "./spec-helper"
require "../src/SIMD/compiler"
require "./support/compiler-fixtures/lowering-graphs"
{% if flag?(:x86_64) %}
  require "./support/compiler-fixtures/uint16-graphs"
{% end %}

# Independent scalar oracle: simple widened arithmetic and inclusive unsigned
# comparisons, intentionally unrelated to the SIMD saturation algorithm.
module Test::Unsigned16::Oracle
  def self.call(dst : Slice(UInt16), input : Slice(UInt16), bounds : Tuple(UInt16, UInt16, UInt16, UInt16), yes : Slice(UInt16), no : Slice(UInt16), mode : Symbol) : Int32?
    first = nil.as(Int32?)
    input.each_with_index do |value, i|
      sum = ((value.to_u32 + yes[i].to_u32) & 0xffff_u32).to_u16
      a_value = mode == :arithmetic ? sum : value
      a = bounds[0] <= a_value && a_value <= bounds[1]
      b = bounds[2] <= value && value <= bounds[3]
      hit = case mode
            when :union, :reordered then a || b
            when :arithmetic        then a && !b
            when :and               then a && b
            when :xor               then a != b
            else                         raise "unknown oracle mode"
            end
      dst[i] = hit ? yes[i] : no[i]
      first ||= i if hit
    end
    first
  end

  def self.byte_add(dst : Bytes, input : Bytes, low : UInt8, high : UInt8, yes : Bytes, no : Bytes) : Int32?
    first = nil.as(Int32?)
    input.each_with_index do |value, i|
      sum = ((value.to_u16 + yes[i].to_u16) & 255_u16).to_u8
      hit = low <= sum && sum <= high
      dst[i] = hit ? yes[i] : no[i]
      first ||= i if hit
    end
    first
  end
end

{% if flag?(:x86_64) %}
  private def u16_word_call(backend : SIMD::Backend, mode : Symbol, dst : Slice(UInt16), input : Slice(UInt16), bounds : Tuple(UInt16, UInt16, UInt16, UInt16), yes : Slice(UInt16), no : Slice(UInt16)) : Int32?
    if backend.avx2?
      u16_word_invoke(SIMD::X86::AVX2, mode, dst, input, bounds, yes, no)
    else
      u16_word_invoke(SIMD::X86::SSE2, mode, dst, input, bounds, yes, no)
    end
  end

  private def u16_word_invoke(target : T.class, mode : Symbol, dst : Slice(UInt16), input : Slice(UInt16), bounds : Tuple(UInt16, UInt16, UInt16, UInt16), yes : Slice(UInt16), no : Slice(UInt16)) : Int32? forall T
    case mode
    when :union      then target.u16_word_union(dst, input, *bounds, 0_u16, yes, no)
    when :reordered  then target.u16_word_union_reordered(dst, input, *bounds, 0_u16, yes, no)
    when :arithmetic then target.u16_word_arithmetic(dst, input, *bounds, 0_u16, yes, no)
    when :and        then target.u16_word_and(dst, input, *bounds, yes, no)
    when :xor        then target.u16_word_xor(dst, input, *bounds, yes, no)
    else                  raise "unknown graph mode"
    end
  end

  private def u16_byte_call(backend : SIMD::Backend, dst : Bytes, input : Bytes, low : UInt8, high : UInt8, yes : Bytes, no : Bytes) : Int32?
    if backend.avx2?
      SIMD::X86::AVX2.u16_byte_add(dst, input, low, high, yes, no)
    else
      SIMD::X86::SSE2.u16_byte_add(dst, input, low, high, yes, no)
    end
  end

  @[NoInline]
  private def u16_nested_word_call(backend : SIMD::Backend, dst : Slice(UInt16), input : Slice(UInt16), bounds : Tuple(UInt16, UInt16, UInt16, UInt16), yes : Slice(UInt16), no : Slice(UInt16))
    sentinel = (input.size.to_u64 &* 0x12345_u64) ^ 0xfeedbeef_u64
    result = u16_word_call(backend, :arithmetic, dst, input, bounds, yes, no)
    raise "nested call corrupted scalar state" unless sentinel == ((input.size.to_u64 &* 0x12345_u64) ^ 0xfeedbeef_u64)
    result
  end
{% end %}

private def u16_fixture_word(n : Int32, offset : Int32, seed = 20261012_u32) : Slice(UInt16)
  state = seed
  backing = Slice(UInt16).new(n + offset + 2) do |i|
    state = state &* 1664525_u32 &+ 1013904223_u32
    case i % 19
    when 0 then 0_u16
    when 1 then 1_u16
    when 2 then 0x7fff_u16
    when 3 then 0x8000_u16
    when 4 then 0xfffe_u16
    when 5 then 0xffff_u16
    else        (state >> 16).to_u16
    end
  end
  backing[offset, n]
end

describe "unified UInt16 kernel compiler" do
  {% if flag?(:x86_64) %}
    it "matches an independent oracle for G1/G2/AND/XOR, offsets, word vector boundaries and tails" do
      modes = [:union, :reordered, :arithmetic, :and, :xor]
      ranges = [
        {0_u16, 0_u16, 0xffff_u16, 0xffff_u16},
        {0_u16, 0xffff_u16, 0_u16, 0xffff_u16},
        {0x7fff_u16, 0x7fff_u16, 0x8000_u16, 0x8000_u16},
        {0x7ffe_u16, 0x8001_u16, 0xfffe_u16, 0xffff_u16},
        {10_u16, 8000_u16, 4000_u16, 16000_u16},
        {0x8000_u16, 0xffff_u16, 0x7fff_u16, 0x8001_u16},
      ]
      [0, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 257, 4096, 4097].each do |n|
        [0, 1, 2].each do |offset|
          input = u16_fixture_word(n, offset)
          yes = u16_fixture_word(n, (offset + 1) % 3, 0xdeadbeef_u32)
          no = u16_fixture_word(n, (offset + 2) % 3, 0xfeed1234_u32)
          ranges.each do |bounds|
            modes.each do |mode|
              expected = Slice(UInt16).new(n)
              first = Test::Unsigned16::Oracle.call(expected, input, bounds, yes, no, mode == :reordered ? :union : mode)
              [SIMD::Backend::SSE2, SIMD::Backend::AVX2].each do |backend|
                next unless SIMD::CPU.supported?(backend)
                storage = Slice(UInt16).new(n + offset + 3, 0xa55a_u16)
                dst = storage[offset, n]
                u16_word_call(backend, mode, dst, input, bounds, yes, no).should eq(first)
                dst.should eq(expected)
                storage[0, offset].all? { |x| x == 0xa55a_u16 }.should be_true
                storage[offset + n, 3].all? { |x| x == 0xa55a_u16 }.should be_true
              end
            end
          end
        end
      end
    end

    it "handles exhaustive 16-bit range membership, extreme wraps and nil matches" do
      input = Slice(UInt16).new(65_536) { |i| i.to_u16 }
      yes = Slice(UInt16).new(input.size, 1_u16)
      no = Slice(UInt16).new(input.size, 0xfffe_u16)
      [{0_u16, 0_u16, 65535_u16, 65535_u16},
       {0x7fff_u16, 0x8000_u16, 0x8000_u16, 0x8001_u16},
       {0_u16, 0xffff_u16, 0_u16, 0_u16},
       {0xfffe_u16, 0xffff_u16, 0_u16, 1_u16}].each do |bounds|
        [:union, :arithmetic, :xor].each do |mode|
          expected = Slice(UInt16).new(input.size)
          first = Test::Unsigned16::Oracle.call(expected, input, bounds, yes, no, mode)
          [SIMD::Backend::SSE2, SIMD::Backend::AVX2].each do |backend|
            next unless SIMD::CPU.supported?(backend)
            dst = Slice(UInt16).new(input.size)
            u16_word_call(backend, mode, dst, input, bounds, yes, no).should eq(first)
            dst.should eq(expected)
          end
        end
      end
      # 1,048,576 UInt16 elements: distinguish element count from byte offsets
      # beyond the short-vector/exhaustive control range.
      large_input = u16_fixture_word(1_048_576, 2)
      large_yes = u16_fixture_word(large_input.size, 1, 0x1234abcd_u32)
      large_no = u16_fixture_word(large_input.size, 0, 0xfedc1234_u32)
      large_bounds = {0_u16, 16_u16, 0x8000_u16, 0xffff_u16}
      large_expected = Slice(UInt16).new(large_input.size)
      large_first = Test::Unsigned16::Oracle.call(large_expected, large_input, large_bounds, large_yes, large_no, :arithmetic)
      [SIMD::Backend::SSE2, SIMD::Backend::AVX2].each do |backend|
        next unless SIMD::CPU.supported?(backend)
        large_dst = Slice(UInt16).new(large_input.size)
        u16_word_call(backend, :arithmetic, large_dst, large_input, large_bounds, large_yes, large_no).should eq(large_first)
        large_dst.should eq(large_expected)
      end
      [SIMD::Backend::SSE2, SIMD::Backend::AVX2].each do |backend|
        next unless SIMD::CPU.supported?(backend)
        dst = Slice(UInt16).new(input.size)
        # No value is in both singleton ranges ({0} and {65535}), so :and matches nothing.
        u16_word_call(backend, :and, dst, input, {0_u16, 0_u16, 65535_u16, 65535_u16}, yes, no).should be_nil
        dst.all? { |x| x == 0xfffe_u16 }.should be_true
      end
    end

    it "preserves exact aliases, shared live sources, wrap boundaries and nested ABI" do
      [0, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 65, 257].each do |n|
        original = u16_fixture_word(n, 1)
        yes_original = u16_fixture_word(n, 2, 0x66aabb33_u32)
        no_original = u16_fixture_word(n, 0, 0x7799cc22_u32)
        bounds = {0_u16, 0x8000_u16, 0x7fff_u16, 0xffff_u16}
        expected = Slice(UInt16).new(n)
        first = Test::Unsigned16::Oracle.call(expected, original, bounds, yes_original, no_original, :arithmetic)
        [SIMD::Backend::SSE2, SIMD::Backend::AVX2].each do |backend|
          next unless SIMD::CPU.supported?(backend)
          3.times do |which|
            input, yes, no = original.dup, yes_original.dup, no_original.dup
            dst = {input, yes, no}[which]
            u16_nested_word_call(backend, dst, input, bounds, yes, no).should eq(first)
            dst.should eq(expected)
          end
        end
      end
    end

    it "keeps byte add_wrap correct and byte generated ABI unchanged" do
      [0, 1, 15, 16, 17, 31, 32, 33, 257, 4097].each do |n|
        input = Bytes.new(n) { |i| ((i * 37 + 255) & 255).to_u8 }
        yes = Bytes.new(n) { |i| ((i * 17 + 1) & 255).to_u8 }
        no = Bytes.new(n, 0xb3_u8)
        expected = Bytes.new(n)
        first = Test::Unsigned16::Oracle.byte_add(expected, input, 0_u8, 17_u8, yes, no)
        [SIMD::Backend::SSE2, SIMD::Backend::AVX2].each do |backend|
          next unless SIMD::CPU.supported?(backend)
          dst = Bytes.new(n)
          u16_byte_call(backend, dst, input, 0_u8, 17_u8, yes, no).should eq(first)
          dst.should eq(expected)
        end
      end
    end

    it "retains native packed-mask selection alongside old byte and new word kernels" do
      input = Bytes.new(65) { |i| ((i * 37 + 17) & 255).to_u8 }
      yes = Bytes.new(input.size, 7_u8)
      no = Bytes.new(input.size, 237_u8)
      expected = Bytes.new(input.size)
      packed = Bytes.new((input.size + 7) // 8)
      input.each_with_index do |value, i|
        if 30_u8 <= value && value <= 90_u8
          packed[i >> 3] |= 1_u8 << (i & 7)
          expected[i] = yes[i]
        else
          expected[i] = no[i]
        end
      end
      SIMD.range_mask_packed(packed, input, 30_u8, 90_u8, backend: SIMD::Backend::Scalar)
      [SIMD::Backend::SSE2, SIMD::Backend::AVX2].each do |backend|
        next unless SIMD::CPU.supported?(backend)
        selected = Bytes.new(input.size)
        SIMD.select_mask_packed(selected, packed, yes, no, backend: backend)
        selected.should eq(expected)
        generated = Bytes.new(input.size)
        if backend.avx2?
          SIMD::X86::AVX2.lowering_single_minmax(generated, input, 30_u8, 90_u8, yes, no)
        else
          SIMD::X86::SSE2.lowering_single_minmax(generated, input, 30_u8, 90_u8, yes, no)
        end
        generated.should eq(expected)
        words = u16_fixture_word(33, 1)
        wyes = Slice(UInt16).new(words.size, 43_u16)
        wno = Slice(UInt16).new(words.size, 77_u16)
        word_expected = Slice(UInt16).new(words.size)
        first = Test::Unsigned16::Oracle.call(word_expected, words, {0_u16, 1_u16, 0xffff_u16, 0xffff_u16}, wyes, wno, :union)
        word_dst = Slice(UInt16).new(words.size)
        u16_word_call(backend, :union, word_dst, words, {0_u16, 1_u16, 0xffff_u16, 0xffff_u16}, wyes, wno).should eq(first)
        word_dst.should eq(word_expected)
      end
    end
  {% end %}
end
