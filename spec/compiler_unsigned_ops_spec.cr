require "./spec_helper"
require "../src/simd/compiler"
require "./support/compiler_fixtures/unsigned_graphs"

private def unsigned_oracle(dst : Slice(T), values : Slice(T), other : Slice(T), yes : Slice(T), no : Slice(T)) : Int32? forall T
  first = nil.as(Int32?)
  values.size.times do |i|
    diff = values[i] &- other[i]
    mixed = diff ^ other[i]
    merged = (mixed & values[i]) | other[i]
    hit = merged < values[i] || ((values[i] == other[i]) != (values[i] > other[i]))
    dst[i] = hit ? yes[i] : no[i]
    first ||= i if hit
  end
  first
end

private def unsigned_call(target : T.class, dst : Bytes, a : Bytes, b : Bytes, yes : Bytes, no : Bytes) forall T
  target.unsigned_byte_mixed(dst, a, b, yes, no)
end

private def unsigned_call(target : T.class, dst : Slice(UInt16), a : Slice(UInt16), b : Slice(UInt16), yes : Slice(UInt16), no : Slice(UInt16)) forall T
  target.unsigned_word_mixed(dst, a, b, yes, no)
end

describe "generated unsigned graph operations" do
  {% if flag?(:x86_64) %}
  it "matches independent scalar UInt8 and UInt16 arithmetic/bitwise/comparison composition" do
    [0, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 1025, 4097].each do |n|
      [0, 1, 2].each do |offset|
        aa = Bytes.new(n + offset + 3) { |i| ((i * 1009 + n * 131) & 255).to_u8 }
        bb = Bytes.new(n + offset + 3) { |i| ((i * 203 + 0x80) & 255).to_u8 }
        word_a = Slice(UInt16).new(n + offset + 3) { |i| ((i * 1009 + n * 131) & 65535).to_u16 }
        word_b = Slice(UInt16).new(n + offset + 3) { |i| ((i * 203 + 0x8000) & 65535).to_u16 }
        [{aa[offset, n], bb[1, n]}, {word_a[offset, n], word_b[1, n]}].each do |values, other|
          case values
          when Bytes
            typed = other.as(Bytes)
            yes = Bytes.new(n, 0xff_u8)
            no = Bytes.new(n, 0_u8)
            expected = Bytes.new(n)
            first = unsigned_oracle(expected, values, typed, yes, no)
            {% for isa, target in {:sse2 => SIMD::X86::SSE2, :avx2 => SIMD::X86::AVX2} %}
              if SIMD::CPU.supported?(SIMD::Backend::{{isa.id.stringify.upcase.id}})
                got = Bytes.new(n)
                unsigned_call({{target}}, got, values, typed, yes, no).should eq(first)
                got.should eq(expected)
              end
            {% end %}
          when Slice(UInt16)
            typed = other.as(Slice(UInt16))
            yes = Slice(UInt16).new(n, 0xffff_u16)
            no = Slice(UInt16).new(n, 0_u16)
            expected = Slice(UInt16).new(n)
            first = unsigned_oracle(expected, values, typed, yes, no)
            {% for isa, target in {:sse2 => SIMD::X86::SSE2, :avx2 => SIMD::X86::AVX2} %}
              if SIMD::CPU.supported?(SIMD::Backend::{{isa.id.stringify.upcase.id}})
                got = Slice(UInt16).new(n)
                unsigned_call({{target}}, got, values, typed, yes, no).should eq(first)
                got.should eq(expected)
              end
            {% end %}
          end
        end
      end
    end
  end
  {% end %}
end
