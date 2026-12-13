require "./spec_helper"
require "./support/guard_page"

# Only the implementation dereferences the typed views. Initialize and
# inspect odd addresses as bytes, with independent storage per operand.
private class AdjacentBuffers
  LENGTHS = [0, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 127, 128, 129, 161]
  @sentinels = [] of Bytes

  def initialize(@offsets : Array(Int32), @ends : Array(UInt8*))
  end

  def view(slot, values : Slice(T), *, writable = false) : Slice(T) forall T
    size = values.bytesize
    if @ends.empty?
      start = 16 + @offsets[slot]
      storage = Bytes.new(start + size + 16, 0xcd_u8)
      @sentinels << storage[0, start] << storage[start + size, 16]
      ptr = storage.to_unsafe + start
    else
      raise "fixture too large" if size > SIMDTestSupport.guarded_bytes
      ptr = @ends[slot] - size
    end
    Bytes.new(ptr, size).copy_from(values.to_unsafe_bytes)
    Slice(T).new(ptr.as(T*), values.size, read_only: !writable)
  end

  def check
    @sentinels.each { |s| s.all?(&.==(0xcd_u8)).should be_true }
  end

  def self.each_layout(&)
    ends = [] of UInt8*
    begin
      4.times { ends << SIMDTestSupport.guarded_end }
      # Vary each address independently, then put each buffer against its
      # own inaccessible page. Even the zero-length pointers are guarded.
      layouts = [[1, 3, 7, 1]]
      4.times do |slot|
        {1, 3, 7}.each { |off| layouts << Array.new(4) { |i| i == slot ? off : 0 } }
      end
      LENGTHS.each do |n|
        layouts.each do |offsets|
          buffers = new(offsets, [] of UInt8*)
          yield n, buffers
          buffers.check
        end
        yield n, new([] of Int32, ends)
      end
    ensure
      ends.each { |ptr| SIMDTestSupport.release_guarded_end(ptr) }
    end
  end
end

describe "mixed widths at byte offsets and page ends" do
  {% for entry in [{Int16, Int32, Int8}, {UInt16, UInt32, UInt8}] %}
    {% source = entry[0] %}
    {% wide = entry[1] %}
    {% small = entry[2] %}
    it "widens and saturates {{source}} in lane order" do
      AdjacentBuffers.each_layout do |n, buf|
        edges = { {{source}}::MIN, {{source}}::MAX, {{source}}.new(127), {{source}}.new(128), {{source}}.new(255), {{source}}.new(256), {{source}}.new!(-129) }
        x = Slice({{source}}).new(n) { |i| edges[i % edges.size] }
        y = Slice({{source}}).new(n) { |i| {{source}}.new!((i + 1) * 49151) }
        a = buf.view(0, x)
        b = buf.view(1, y)
        dst = buf.view(2, Slice({{wide}}).new(n, {{wide}}.zero), writable: true)
        small = buf.view(3, Slice({{small}}).new(n, {{small}}.zero), writable: true)
        expected = Slice({{small}}).new(n) { |i| {{small}}.new(x[i].to_i64.clamp({{small}}::MIN.to_i64, {{small}}::MAX.to_i64)) }
        ([SIMD::Backend::Auto] + explicit_backends).each do |bk|
          { {b, y}, {a, x} }.each do |(other, rhs)|
            product = Slice({{wide}}).new(n) { |i| {{wide}}.new(x[i].to_i64 * rhs[i].to_i64) }
            dst.to_unsafe_bytes.fill(0xaa_u8)
            SIMD.mul_widened(dst, a, other, backend: bk)
            dst.to_unsafe_bytes.should eq(product.to_unsafe_bytes)
          end
          small.to_unsafe_bytes.fill(0xaa_u8)
          SIMD.narrow_saturating(small, a, backend: bk)
          small.to_unsafe_bytes.should eq(expected.to_unsafe_bytes)
          a.to_unsafe_bytes.should eq(x.to_unsafe_bytes)
          b.to_unsafe_bytes.should eq(y.to_unsafe_bytes)
        end
      end
    end
  {% end %}

  it "packs canonical UInt16 bits and allows selection onto either input" do
    AdjacentBuffers.each_layout do |n, buf|
      lanes = Slice(UInt16).new(n) { |i| i % 5 < 2 ? UInt16::MAX : 0_u16 }
      mask = Bytes.new((n + 7) // 8, 0_u8)
      lanes.each_with_index { |v, i| mask[i // 8] |= 1_u8 << (i % 8) unless v.zero? }
      yes = Slice(UInt16).new(n) { |i| (35 + i).to_u16 }
      no = Slice(UInt16).new(n) { |i| (65535 - i).to_u16 }
      chosen = Slice(UInt16).new(n) { |i| lanes[i].zero? ? no[i] : yes[i] }
      ([SIMD::Backend::Auto] + explicit_backends).each do |bk|
        packed = buf.view(0, Bytes.new(mask.size, 0xff_u8), writable: true)
        SIMD.pack_mask_u16(packed, buf.view(1, lanes), backend: bk)
        packed.should eq(mask)
        dst = buf.view(1, Slice(UInt16).new(n, 42_u16), writable: true)
        a = buf.view(2, yes, writable: true)
        b = buf.view(3, no, writable: true)
        events = SIMD::CPU.capture_dispatch do
          SIMD.unpack_mask_u16(dst, packed, backend: bk)
          dst.to_unsafe_bytes.should eq(lanes.to_unsafe_bytes)
          {dst, a, b}.each do |output|
            a.to_unsafe_bytes.copy_from(yes.to_unsafe_bytes)
            b.to_unsafe_bytes.copy_from(no.to_unsafe_bytes)
            SIMD.select_mask_packed_u16(output, packed, a, b, backend: bk)
            output.to_unsafe_bytes.should eq(chosen.to_unsafe_bytes)
          end
        end
        events.should be_empty
        packed.should eq(mask)
        next if n == 0
        corrupt = lanes.dup
        corrupt[n - 1] = 1_u16
        packed.fill(0x5a_u8)
        events = SIMD::CPU.capture_dispatch do
          expect_raises(ArgumentError, "noncanonical lane mask") do
            SIMD.pack_mask_u16(packed, buf.view(1, corrupt), backend: bk)
          end
        end
        events.map(&.op).should eq(["SIMD.pack_mask_u16"])
        packed.should eq(Bytes.new(mask.size, 0x5a_u8))
      end
    end
  end

  it "rejects mismatched lengths, overlap and bad padding before tracing or writing" do
    storage = Bytes.new(96, 0x5a_u8)
    words = Slice(UInt16).new((storage.to_unsafe + 1).as(UInt16*), 17)
    wide = Slice(UInt32).new((storage.to_unsafe + 3).as(UInt32*), 17)
    other = Slice(UInt16).new(17, 0_u16)
    shifted = Slice(UInt16).new((storage.to_unsafe + 2).as(UInt16*), 17)
    bad = Bytes[0, 0, 128]
    packed = storage[1, 3]
    packed[2] = 1_u8
    read_only = Slice(UInt16).new(words.to_unsafe, 17, read_only: true)
    before = storage.dup
    SIMD::Backend.values.reject { |bk| SIMD::CPU.supported?(bk) }.each do |bk|
      events = SIMD::CPU.capture_dispatch do
        expect_raises(ArgumentError, "unsupported SIMD backend") { SIMD.mul_widened(wide, words, other[0, 16], backend: bk) }
        expect_raises(ArgumentError, "unsupported SIMD backend") { SIMD.pack_mask_u16(packed, words, backend: bk) }
        expect_raises(ArgumentError, "unsupported SIMD backend") { SIMD.unpack_mask_u16(read_only, bad, backend: bk) }
        expect_raises(ArgumentError, "unsupported SIMD backend") { SIMD.select_mask_packed_u16(words, bad, shifted, other, backend: bk) }
      end
      events.should be_empty
      storage.should eq(before)
    end
    ([SIMD::Backend::Auto] + explicit_backends).each do |bk|
      events = SIMD::CPU.capture_dispatch do
        expect_raises(ArgumentError, "length mismatch") { SIMD.mul_widened(wide, words, other[0, 16], backend: bk) }
        expect_raises(ArgumentError, "widening destination overlaps input") { SIMD.mul_widened(wide, other, words, backend: bk) }
        expect_raises(ArgumentError, "narrowing destination overlaps input") { SIMD.narrow_saturating(storage[3, 17], words, backend: bk) }
        expect_raises(ArgumentError, "packed mask must not overlap lanes") { SIMD.pack_mask_u16(storage[1, 3], words, backend: bk) }
        expect_raises(ArgumentError, "destination slice is read-only") { SIMD.unpack_mask_u16(read_only, packed, backend: bk) }
        expect_raises(ArgumentError, "packed mask must not overlap lanes") { SIMD.unpack_mask_u16(words, packed, backend: bk) }
        expect_raises(ArgumentError, "packed mask must not overlap destination") do
          SIMD.select_mask_packed_u16(words, packed, shifted, other, backend: bk)
        end
        expect_raises(ArgumentError, "nonzero packed mask padding") { SIMD.unpack_mask_u16(words, bad, backend: bk) }
        expect_raises(ArgumentError, "nonzero packed mask padding") { SIMD.select_mask_packed_u16(words, bad, shifted, other, backend: bk) }
        expect_raises(ArgumentError, "partial overlap with destination is not supported") do
          SIMD.select_mask_packed_u16(words, Bytes[0, 0, 0], other, shifted, backend: bk)
        end
      end
      events.should be_empty
      storage.should eq(before)
    end
  end

  it "checks extents and writability before direct Scalar stores" do
    words = Slice(UInt16).new(9, 42_u16)
    wide = Slice(UInt32).new(9, 33_u32)
    readonly = Slice(UInt16).new(words.to_unsafe, 9, read_only: true)
    expect_raises(IndexError) { SIMD::Scalar.mul_widened(wide, words, words[0, 8]) }
    expect_raises(IndexError) { SIMD::Scalar.unpack_mask_u16(words, Bytes[0]) }
    expect_raises(IndexError) { SIMD::Scalar.select_mask_packed_u16(words, Bytes[0, 0], words, words[0, 8]) }
    expect_raises(Exception, "read-only Slice") { SIMD::Scalar.unpack_mask_u16(readonly, Bytes[0, 0]) }
    expect_raises(Exception, "read-only Slice") { SIMD::Scalar.select_mask_packed_u16(readonly, Bytes[0, 0], words, words) }
    words.should eq(Slice(UInt16).new(9, 42_u16))
    wide.should eq(Slice(UInt32).new(9, 33_u32))
  end

  it "sums signed words at the accumulation restart and its vector and scalar tails" do
    (AdjacentBuffers::LENGTHS + [262143, 262144, 262145, 262176, 262193]).each do |n|
      input = Slice(Int16).new(n) { |i| i < 262144 ? Int16::MIN : (i.even? ? Int16::MAX : -3_i16) }
      expected = input.sum(0_i64, &.to_i64)
      {1, 3, 7}.each do |offset|
        buf = AdjacentBuffers.new([offset], [] of UInt8*)
        src = buf.view(0, input)
        ([SIMD::Backend::Auto] + explicit_backends).each do |bk|
          SIMD.sum_widened(src, backend: bk).should eq(expected)
        end
        src.to_unsafe_bytes.should eq(input.to_unsafe_bytes)
        buf.check
      end
    end
  end
end
