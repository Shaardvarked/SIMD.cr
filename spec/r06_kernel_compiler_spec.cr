require "./spec_helper"
require "../src/simd/compiler"

# Independent reference rather than another assembly lowering.
private def generated_range_reference(dst : Bytes, input : Bytes, low : UInt8, high : UInt8, yes : Bytes, no : Bytes) : Int32?
  first = nil.as(Int32?)
  input.size.times do |i|
    ok = input[i] >= low && input[i] <= high
    first ||= i if ok
    dst[i] = ok ? yes[i] : no[i]
  end
  first
end

private def generated_packed_reference(dst : Bytes, input : Bytes, low : UInt8, high : UInt8) : Int32?
  dst.fill(0_u8)
  first = nil.as(Int32?)
  input.size.times do |i|
    if input[i] >= low && input[i] <= high
      dst[i >> 3] |= 1_u8 << (i & 7)
      first ||= i
    end
  end
  first
end

describe "experimental macro-compiled SIMD graphs" do
  {% if flag?(:x86_64) %}
    it "reproduces fused one-pass composition and packed masks with independent scalar semantics" do
      [0, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 4095, 4096, 4097].each do |len|
        3.times do |unaligned|
          input = Bytes.new(len + 7) { |i| ((i * 53 + len * 19 + unaligned * 11) & 255).to_u8 }[unaligned, len]
          yes = Bytes.new(len + 11) { |i| ((i * 17 + 39) & 255).to_u8 }[2, len]
          no = Bytes.new(len + 13) { |i| ((i * 119 + 15) & 255).to_u8 }[4, len]
          [{0_u8, 255_u8}, {48_u8, 57_u8}, {128_u8, 240_u8}, {0_u8, 0_u8}, {255_u8, 255_u8}].each do |lo, hi|
            selected = Bytes.new(len)
            expected_first = generated_range_reference(selected, input, lo, hi, yes, no)
            packed = Bytes.new((len + 7) // 8)
            packed_first = generated_packed_reference(packed, input, lo, hi)
            packed_first.should eq(expected_first)
            SIMD.supported_backends.each do |backend|
              next unless backend.sse2? || backend.avx2?
              actual_buffer = Bytes.new(len + 18, 0x9d_u8)
              actual = actual_buffer[7, len]
              actual_packed_buffer = Bytes.new(packed.size + 16, 0xcd_u8)
              actual_packed = actual_packed_buffer[3, packed.size]
              if backend.avx2?
                SIMD::X86::AVX2.select_byte_range_generated(actual, input, lo, hi, yes, no).should eq(expected_first)
                SIMD::X86::AVX2.range_mask_packed_generated(actual_packed, input, lo, hi).should eq(expected_first)
              else
                SIMD::X86::SSE2.select_byte_range_generated(actual, input, lo, hi, yes, no).should eq(expected_first)
                SIMD::X86::SSE2.range_mask_packed_generated(actual_packed, input, lo, hi).should eq(expected_first)
              end
              actual.should eq(selected)
              actual_packed.should eq(packed)
              actual_buffer[0, 7].should eq(Bytes.new(7, 0x9d_u8))
              actual_buffer[7 + len, 11].should eq(Bytes.new(11, 0x9d_u8))
              actual_packed_buffer[0, 3].should eq(Bytes.new(3, 0xcd_u8))
              actual_packed_buffer[3 + packed.size, 13].should eq(Bytes.new(13, 0xcd_u8))
            end
          end
        end
      end
    end

    it "preserves exact destination aliases of one-pass composition in both native backends" do
      [16, 17, 31, 32, 33, 65, 256].each do |len|
        3.times do |which|
          original = {Bytes.new(len) { |i| ((i * 17 + 77) & 255).to_u8 },
                      Bytes.new(len) { |i| ((i * 43 + 12) & 255).to_u8 },
                      Bytes.new(len) { |i| ((i * 79 + 99) & 255).to_u8 }}
          expected = Bytes.new(len)
          first = generated_range_reference(expected, original[0], 30_u8, 180_u8, original[1], original[2])
          SIMD.supported_backends.each do |backend|
            next unless backend.sse2? || backend.avx2?
            a, b, c = original[0].dup, original[1].dup, original[2].dup
            dst = {a, b, c}[which]
            if backend.avx2?
              SIMD::X86::AVX2.select_byte_range_generated(dst, a, 30_u8, 180_u8, b, c).should eq(first)
            else
              SIMD::X86::SSE2.select_byte_range_generated(dst, a, 30_u8, 180_u8, b, c).should eq(first)
            end
            dst.should eq(expected)
          end
        end
      end
    end
  {% end %}
end
