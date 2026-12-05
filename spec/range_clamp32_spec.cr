require "./spec_helper"

describe "P08 portable integer clamp and 32-bit saturation" do
  {% for type in [Int32, UInt32] %}
    it "clamps {{type}} bounds with exact aliases and all CPU tiers" do
      extremes = [{{type}}::MIN, {{type}}::MAX, {{type}}.new(0), {{type}}.new(1), {{type}}.new(2), {{type}}.new(5), {{type}}.new(8)]
      {% if type == Int8 || type == Int16 || type == Int32 %}
        extremes += [{{type}}.new(-1), {{type}}.new(-2), {{type}}.new(-5)]
      {% end %}
      [0, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 4096].each do |n|
        [0, 1, 3].each do |offset|
          values = Slice({{type}}).new(n + offset + 6) { |i| extremes[(i * 3 + offset) % extremes.size] }[offset, n]
          low = Slice({{type}}).new(n + offset + 6) { |i| extremes[(i * 7 + 1 + offset) % extremes.size] }[offset + 1, n]
          high = Slice({{type}}).new(n + offset + 6) { |i| extremes[(i * 5 + 2 + offset) % extremes.size] }[offset + 2, n]
          n.times do |i|
            if low[i] > high[i]
              lo, hi = low[i], high[i]
              low[i], high[i] = hi, lo
            end
          end
          expected = Slice({{type}}).new(n) { |i| values[i].clamp(low[i], high[i]) }
          ([SIMD::Backend::Auto] + SIMD.supported_backends).each do |backend|
            data = Slice({{type}}).new(n + 2) { {{type}}.new(9) }
            SIMD.clamp(data[1, n], values, low, high, backend: backend)
            data[1, n].should eq(expected)
            data.first.should eq({{type}}.new(9))
            data.last.should eq({{type}}.new(9))
            x = values.dup
            SIMD.clamp(x, x, low, high, backend: backend)
            x.should eq(expected)
            lo = low.dup
            SIMD.clamp(lo, values, lo, high, backend: backend)
            lo.should eq(expected)
            hi = high.dup
            SIMD.clamp(hi, values, low, hi, backend: backend)
            hi.should eq(expected)
          end
        end
      end
    end

    it "rejects invalid {{type}} bounds, lengths, overlap and read-only before writes" do
      storage = Slice({{type}}).new(48) { |i| {{type}}.new(i % 10) }
      snapshot = storage.dup
      source = Slice({{type}}).new(16) { {{type}}.new(5) }
      low = Slice({{type}}).new(16) { {{type}}.new(1) }
      high = Slice({{type}}).new(16) { {{type}}.new(9) }
      high[15] = {{type}}.zero
      ([SIMD::Backend::Auto] + SIMD.supported_backends).each do |backend|
        expect_raises(ArgumentError, /lower bound/) { SIMD.clamp(storage[10, 16], source, low, high, backend: backend) }
        expect_raises(ArgumentError, /length mismatch/) { SIMD.clamp(storage[10, 16], source[0, 15], low, high, backend: backend) }
        expect_raises(ArgumentError, /partial overlap/) { SIMD.clamp(storage[10, 16], storage[9, 16], low, high, backend: backend) }
        readonly = Slice({{type}}).new(storage.to_unsafe, storage.size, read_only: true)
        expect_raises(ArgumentError, /read-only/) { SIMD.clamp(readonly, storage, storage, storage, backend: backend) }
      end
      storage.should eq(snapshot)
    end
  {% end %}

  it "rejects a late invalid Int32 bound without changing any destination" do
    n = 129
    values = Slice(Int32).new(n) { Int32.new(7) }
    high = Slice(Int32).new(n) { Int32.new(9) }
    [0, 1, 15, 16, 31, 32, 63, 64, 95, 96, 127, 128].each do |bad_index|
      low = Slice(Int32).new(n) { Int32.new(3) }
      low[bad_index] = Int32.new(10)
      ([SIMD::Backend::Auto] + SIMD.supported_backends).each do |backend|
        dest = Slice(Int32).new(n) { Int32.new(42) }
        expect_raises(ArgumentError, /element #{bad_index}/) do
          SIMD.clamp(dest, values, low, high, backend: backend)
        end
        dest.all? { |x| x == Int32.new(42) }.should be_true
        alias_low = low.dup
        expect_raises(ArgumentError, /element #{bad_index}/) do
          SIMD.clamp(alias_low, values, alias_low, high, backend: backend)
        end
        alias_low.should eq(low)
      end
    end
  end

  it "rejects a late invalid UInt32 bound without changing any destination" do
    n = 129
    values = Slice(UInt32).new(n) { UInt32.new(7) }
    high = Slice(UInt32).new(n) { UInt32.new(9) }
    [0, 1, 15, 16, 31, 32, 63, 64, 95, 96, 127, 128].each do |bad_index|
      low = Slice(UInt32).new(n) { UInt32.new(3) }
      low[bad_index] = UInt32.new(10)
      ([SIMD::Backend::Auto] + SIMD.supported_backends).each do |backend|
        dest = Slice(UInt32).new(n) { UInt32.new(42) }
        expect_raises(ArgumentError, /element #{bad_index}/) do
          SIMD.clamp(dest, values, low, high, backend: backend)
        end
        dest.all? { |x| x == UInt32.new(42) }.should be_true
        alias_low = low.dup
        expect_raises(ArgumentError, /element #{bad_index}/) do
          SIMD.clamp(alias_low, values, alias_low, high, backend: backend)
        end
        alias_low.should eq(low)
      end
    end
  end
end
