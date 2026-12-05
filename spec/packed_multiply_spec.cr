require "./spec_helper"

describe "packed multiplication contracts" do
  {% for type in [Int32, UInt32] %}
    it "wraps {{type}} multiplication with SSE2 synthesis and optional packed paths" do
      values = [0_u32, 1_u32, 2_u32, 0x7fffffff_u32, 0x80000000_u32, 0xffffffff_u32, 0x12345678_u32, 0xdeadbeef_u32]
      ((0..73).to_a + [95, 96, 97, 127, 128, 129, 191, 192, 193, 255, 256, 257, 4096, 65_536]).each do |n|
        (0..7).each do |offset|
          a = Slice({{type}}).new(n + 8) { |i| values[(i + offset) % values.size].unsafe_as({{type}}) }[offset, n]
          b = Slice({{type}}).new(n + 8) { |i| values[(i * 3 + 2) % values.size].unsafe_as({{type}}) }[7 - offset, n]
          expected = Slice({{type}}).new(n) do |i|
            {{type}}.new!((a[i].unsafe_as(UInt32).to_u64 * b[i].unsafe_as(UInt32).to_u64) & 0xffffffff_u64)
          end
          ([SIMD::Backend::Auto] + SIMD.supported_backends).each do |backend|
            store = Slice({{type}}).new(n + 6, {{type}}::MAX)
            dst = store[3, n]
            SIMD.mul(dst, a, b, backend: backend)
            dst.should eq(expected), "{{type}} #{backend} n=#{n} offset=#{offset}"
            store[0, 3].all?(&.==({{type}}::MAX)).should be_true
            store[n + 3, 3].all?(&.==({{type}}::MAX)).should be_true
            aa, bb = a.dup, b.dup
            SIMD.mul(aa, aa, b, backend: backend)
            SIMD.mul(bb, a, bb, backend: backend)
            aa.should eq(expected)
            bb.should eq(expected)
          end
          {% if flag?(:x86_64) %}
            if SIMD::CPU.sse41?
              dst = Slice({{type}}).new(n)
              SIMD::X86::SSE41.mul(dst, a, b)
              dst.should eq(expected)
            end
          {% end %}
        end
      end
    end
  {% end %}

  {% for type, wide in {Int16 => Int32, UInt16 => UInt32} %}
    it "computes {{type}} high halves and exact widened products without AVX2 lane reordering" do
      ((0..73).to_a + [95, 96, 97, 127, 128, 129, 191, 192, 193, 255, 256, 257, 4096, 65_536]).each do |n|
        (0..7).each do |offset|
          a = Slice({{type}}).new(n + 8) { |i| {{type}}.new!((i.to_i64 * 40503 + offset * 7919) & 0xffff) }[offset, n]
          b = Slice({{type}}).new(n + 8) { |i| {{type}}.new!((i.to_i64 * 33179 + 65535) & 0xffff) }[7 - offset, n]
          exact = Slice({{wide}}).new(n) { |i| {{wide}}.new(a[i].to_i64 * b[i].to_i64) }
          high = Slice({{type}}).new(n) { |i| {{type}}.new!(exact[i].to_i64 >> 16) }
          ([SIMD::Backend::Auto] + SIMD.supported_backends).each do |backend|
            storage = Slice({{wide}}).new(n + 4, {{wide}}::MAX)
            SIMD.mul_widened(storage[2, n], a, b, backend: backend)
            storage[2, n].should eq(exact), "wide {{type}} #{backend} n=#{n} offset=#{offset}"
            storage[0, 2].all?(&.==({{wide}}::MAX)).should be_true
            storage[n + 2, 2].all?(&.==({{wide}}::MAX)).should be_true
            result = Slice({{type}}).new(n)
            SIMD.mul_high(result, a, b, backend: backend)
            result.should eq(high)
            inplace = a.dup
            SIMD.mul_high(inplace, inplace, b, backend: backend)
            inplace.should eq(high)
            right_alias = b.dup
            SIMD.mul_high(right_alias, a, right_alias, backend: backend)
            right_alias.should eq(high)
          end
        end
      end
      a = Slice[{{type}}::MIN, {{type}}::MAX, {{type}}.new(0), {{type}}.new(1)]
      b = Slice[{{type}}::MIN, {{type}}::MAX, {{type}}::MAX, {{type}}::MAX]
      result = Slice({{wide}}).new(4)
      SIMD.mul_widened(result, a, b)
      result.should eq(Slice({{wide}}).new(4) { |i| {{wide}}.new(a[i].to_i64 * b[i].to_i64) })
    end
  {% end %}

  it "rejects partial and mixed-width overlaps and invalid lengths atomically" do
    storage = Bytes.new(128, 9_u8)
    a = Slice(UInt16).new(storage.to_unsafe.as(UInt16*), 16)
    d = Slice(UInt32).new(storage.to_unsafe.as(UInt32*), 16)
    b = Slice(UInt16).new(16, 17_u16)
    before = storage.dup
    expect_raises(ArgumentError, /overlaps input/) { SIMD.mul_widened(d, a, b) }
    expect_raises(ArgumentError, /length mismatch/) { SIMD.mul_widened(d, a[0, 15], b) }
    expect_raises(ArgumentError, /partial overlap/) { SIMD.mul_high(a[1, 8], a[0, 8], b[0, 8]) }
    x = Slice(UInt32).new(20, 42_u32)
    snapshot = x.dup
    expect_raises(ArgumentError, /partial overlap/) { SIMD.mul(x[1, 8], x[0, 8], x[10, 8]) }
    x.should eq(snapshot)
    storage.should eq(before)
  end
end
