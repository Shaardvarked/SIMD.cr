require "./spec_helper"

describe "P04-D gated SSSE3 and SSE4.1 integer operations" do
  it "detects independent optional ISA bits without conflating them with AVX2" do
    {% if flag?(:x86_64) %}
      (SIMD::CPU.hardware_features & SIMD::CPU.features).should eq(SIMD::CPU.features)
      SIMD::CPU.ssse3?.should eq(SIMD::CPU.features.ssse3? && SIMD::CPU.features.sse2?)
      SIMD::CPU.sse41?.should eq(SIMD::CPU.features.sse41? && SIMD::CPU.features.ssse3? && SIMD::CPU.features.sse2?)
    {% end %}
  end

  it "implements wrapping absolute Int16, including MIN" do
    values = [-32768_i16, -32767_i16, -1234_i16, -1_i16, 0_i16, 1_i16, 1234_i16, 32767_i16]
    lengths = [0, 1, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 4096]
    lengths.each do |length|
      (0..5).each do |offset|
        store = Slice(Int16).new(length + offset + 12, -990_i16)
        src = store[offset, length]
        length.times { |i| src[i] = values[(i * 7 + offset) % values.size] }
        before = store.dup
        expected = Slice(Int16).new(length)
        SIMD::Scalar.abs_wrapping(expected, src)
        ([SIMD::Backend::Auto] + explicit_backends).each do |backend|
          out_store = Slice(Int16).new(length + 13, 9876_i16)
          dst = out_store[6, length]
          SIMD.abs_wrapping(dst, src, backend: backend)
          dst.should eq(expected), "abs #{backend} length=#{length} offset=#{offset}"
          out_store[0, 6].all?(&.==(9876_i16)).should be_true
          out_store[length + 6, 7].all?(&.==(9876_i16)).should be_true
          inplace = src.dup
          SIMD.abs_wrapping(inplace, inplace, backend: backend)
          inplace.should eq(expected)
        end
        SIMD.abs_wrapping(Slice(Int16).new(length), src).should be_nil
        store.should eq(before)
      end
    end
    input = Slice[-32768_i16, -3_i16, 0_i16, 3_i16]
    output = Slice(Int16).new(4)
    SIMD.abs_wrapping(output, input)
    output.should eq(Slice[-32768_i16, 3_i16, 0_i16, 3_i16])
  end

  {% for type in [Int32, UInt32] %}
    it "implements {{type}} packed min/max at signedness extremes and unaligned tails" do
      values = [0_u32, 1_u32, 0x7fffffff_u32, 0x80000000_u32, 0xffffffff_u32, 0xfffffffe_u32, 0x12345678_u32].map(&.unsafe_as({{type}}))
      lengths = [0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 4096]
      lengths.each do |length|
        (0..5).each do |offset|
          aa = Slice({{type}}).new(length + offset + 16, {{type}}::MAX)
          bb = Slice({{type}}).new(length + offset + 16, {{type}}::MAX)
          a, b = aa[offset, length], bb[offset + 1, length]
          length.times do |i|
            a[i] = values[(i + offset) % values.size]
            b[i] = values[(i * 5 + offset + 2) % values.size]
          end
          before_a, before_b = aa.dup, bb.dup
          ([SIMD::Backend::Auto] + explicit_backends).each do |backend|
            {% for op in [:min, :max] %}
              expected = Slice({{type}}).new(length)
              SIMD::Scalar.{{op.id}}(expected, a, b)
              out_store = Slice({{type}}).new(length + 14, {{type}}::MAX)
              output = out_store[6, length]
              SIMD.{{op.id}}(output, a, b, backend: backend)
              output.should eq(expected), "{{op.id}} {{type}} #{backend} length=#{length} offset=#{offset}"
              out_store[0, 6].all?(&.==({{type}}::MAX)).should be_true
              out_store[length + 6, 8].all?(&.==({{type}}::MAX)).should be_true
              inplace_a, inplace_b = a.dup, b.dup
              SIMD.{{op.id}}(inplace_a, inplace_a, b, backend: backend)
              SIMD.{{op.id}}(inplace_b, a, inplace_b, backend: backend)
              inplace_a.should eq(expected)
              inplace_b.should eq(expected)
            {% end %}
          end
          aa.should eq(before_a)
          bb.should eq(before_b)
        end
      end
    end
  {% end %}

  it "rejects partial aliases and size mismatches without modifying destination" do
    dst = Slice(Int16).new(24, -17_i16)
    snapshot = dst.dup
    expect_raises(ArgumentError, /partial overlap/) { SIMD.abs_wrapping(dst[1, 10], dst[0, 10]) }
    expect_raises(ArgumentError, /length mismatch/) { SIMD.abs_wrapping(dst[1, 10], dst[0, 9]) }
    dst.should eq(snapshot)
    {% for type in [Int32, UInt32] %}
      arr = Slice({{type}}).new(24, {{type}}::MAX)
      orig = arr.dup
      b = Slice({{type}}).new(10, {{type}}::MIN)
      {% for op in [:min, :max] %}
        expect_raises(ArgumentError, /partial overlap/) { SIMD.{{op.id}}(arr[1, 10], arr[0, 10], b) }
        expect_raises(ArgumentError, /length mismatch/) { SIMD.{{op.id}}(arr[1, 10], arr[0, 9], b) }
      {% end %}
      arr.should eq(orig)
    {% end %}
  end
end
