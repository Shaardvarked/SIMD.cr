require "./spec-helper"
require "../src/SIMD/compiler"
require "./support/compiler-fixtures/int16-graphs"

private def i16_reference(dst : Slice(Int16), input : Slice(Int16), low : Int16, high : Int16, yes : Slice(Int16), no : Slice(Int16)) : Int32?
  first = nil.as(Int32?)
  input.each_with_index do |v, i|
    wrapped = ((v.to_i32 + yes[i].to_i32) & 65535)
    signed = wrapped >= 32768 ? wrapped - 65536 : wrapped
    hit = (signed >= low && signed <= high) || (v < yes[i]) != (v > yes[i])
    dst[i] = hit ? yes[i] : no[i]
    first ||= i if hit
  end
  first
end

private def i16_signed_data(n : Int32, offset : Int32, seed : Int32) : Slice(Int16)
  Slice(Int16).new(n + offset + 3) do |i|
    case i % 17
    when 0 then Int16::MIN
    when 1 then Int16::MAX
    when 2 then -1_i16
    when 3 then 0_i16
    when 4 then 1_i16
    else        ((i &* 4711 + seed) & 65535).to_u16.unsafe_as(Int16)
    end
  end[offset, n]
end

describe "signed Int16 kernel compilation" do
  it "matches independent signed oracle on zero/short/vector/tail and boundary values" do
    lengths = [0, 1, 2, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 65, 257, 4097]
    ranges = [{Int16::MIN, Int16::MAX}, {-100_i16, 100_i16}, {-32_768_i16, -32_768_i16}, {32_767_i16, 32_767_i16}, {-500_i16, -1_i16}, {0_i16, 1000_i16}]
    lengths.each do |n|
      (0..2).each do |offset|
        values = i16_signed_data(n, offset, 104)
        yes = i16_signed_data(n, (offset + 1) % 3, 271)
        no = i16_signed_data(n, (offset + 2) % 3, 819)
        ranges.each do |lo, hi|
          expected = Slice(Int16).new(n)
          first = i16_reference(expected, values, lo, hi, yes, no)
          [SIMD::Backend::Scalar, SIMD::Backend::SSE2, SIMD::Backend::AVX2, SIMD::Backend::Auto].each do |backend|
            next unless SIMD::CPU.supported?(backend)
            backing = Slice(Int16).new(n + 7, 9123_i16)
            destination = backing[3, n]
            SIMD::X86::Family::Signed.i16_signed_filter(destination, values, lo, hi, yes, no, backend: backend).should eq(first)
            destination.should eq(expected)
            backing[0, 3].all?(&.== 9123_i16).should be_true
            backing[n + 3, 4].all?(&.== 9123_i16).should be_true
          end
        end
      end
    end
  end

  it "covers all 65536 signed element values with inclusive cross-zero comparisons" do
    values = Slice(Int16).new(65536) { |i| (i - 32768).to_i16 }
    yes = Slice(Int16).new(values.size, -1_i16)
    no = Slice(Int16).new(values.size, 7_i16)
    reference = Slice(Int16).new(values.size)
    first = i16_reference(reference, values, -27000_i16, 15000_i16, yes, no)
    [SIMD::Backend::Scalar, SIMD::Backend::SSE2, SIMD::Backend::AVX2].each do |backend|
      next unless SIMD::CPU.supported?(backend)
      output = Slice(Int16).new(values.size)
      SIMD::X86::Family::Signed.i16_signed_filter(output, values, -27000_i16, 15000_i16, yes, no, backend: backend).should eq(first)
      output.should eq(reference)
    end
  end
end
