require "./spec-helper"

def readonly_view(slice : Slice(T)) : Slice(T) forall T
  Slice(T).new(slice.to_unsafe, slice.size, read_only: true)
end

describe "public destination write permissions" do
  it "rejects read-only byte destinations without changing their backing storage" do
    ([SIMD::Backend::Auto] + explicit_backends).each do |backend|
      storage = Bytes.new(64, 15_u8)
      readonly = readonly_view(storage)
      expect_raises(ArgumentError, "destination slice is read-only") { SIMD.xor!(readonly, 255_u8, backend: backend) }
      expect_raises(ArgumentError, "destination slice is read-only") { SIMD.lookup16_zero(readonly, Bytes.new(16), storage, backend: backend) }
      storage.should eq(Bytes.new(64, 15_u8))
    end
  end
  it "covers existing integer arithmetic, saturation, masks and uniform shifts" do
    ([SIMD::Backend::Auto] + explicit_backends).each do |backend|
      a = Slice(UInt32).new(33, 7_u32)
      dst = readonly_view(a)
      {% for name in [:add, :sub, :mul, :bit_and, :bit_or, :bit_xor, :min, :max, :equal_mask, :greater_mask, :less_mask, :not_equal_mask, :less_equal_mask, :greater_equal_mask, :bit_andnot] %}
        expect_raises(ArgumentError) { SIMD.{{name.id}}(dst, a, a, backend: backend) }
      {% end %}
      expect_raises(ArgumentError) { SIMD.bit_not(dst, a, backend: backend) }
      expect_raises(ArgumentError) { SIMD.shift_left(dst, a, 1_u32, backend: backend) }
      expect_raises(ArgumentError) { SIMD.shift_right(dst, a, a, backend: backend) }
      expect_raises(ArgumentError, "destination slice is read-only") { SIMD.gather(dst, Slice(UInt32).new(8), Slice(Int32).new(33), backend: backend) }
      expect_raises(ArgumentError, "destination slice is read-only") { SIMD.scatter(dst, Slice(UInt32).new(8), Slice(Int32).new(8), backend: backend) }
      mask = Bytes.new(5)
      expect_raises(ArgumentError, "destination slice is read-only") { SIMD.masked_load(dst, Slice(UInt32).new(33), mask: mask, backend: backend) }
      expect_raises(ArgumentError, "destination slice is read-only") { SIMD.masked_store(dst, Slice(UInt32).new(33), mask: mask, backend: backend) }
      expect_raises(ArgumentError, "destination slice is read-only") { SIMD.gather(dst, Slice(UInt32).new(8), Slice(Int32).new(33), mask: mask, backend: backend) }
      expect_raises(ArgumentError, "destination slice is read-only") { SIMD.scatter(dst, Slice(UInt32).new(33), Slice(Int32).new(33), mask: mask, backend: backend) }
      a.should eq(Slice(UInt32).new(33, 7_u32))
      s = Slice(Int16).new(33, -9_i16)
      expect_raises(ArgumentError) { SIMD.abs_wrapping(readonly_view(s), s, backend: backend) }
      expect_raises(ArgumentError) { SIMD.add_saturating(readonly_view(s), s, s, backend: backend) }
      expect_raises(ArgumentError) { SIMD.mul_high(readonly_view(s), s, s, backend: backend) }
      s.should eq(Slice(Int16).new(33, -9_i16))
    end
  end
  it "covers mixed-width destinations" do
    ([SIMD::Backend::Auto] + explicit_backends).each do |backend|
      input = Slice(Int16).new(33, -256_i16)
      wide = Slice(Int32).new(33, 7_i32)
      narrow = Slice(Int8).new(33, 9_i8)
      expect_raises(ArgumentError) { SIMD.mul_widened(readonly_view(wide), input, input, backend: backend) }
      expect_raises(ArgumentError) { SIMD.narrow_saturating(readonly_view(narrow), input, backend: backend) }
      wide.should eq(Slice(Int32).new(33, 7_i32))
      narrow.should eq(Slice(Int8).new(33, 9_i8))
    end
  end
  it "covers both original and generic floating-point entrypoints" do
    ([SIMD::Backend::Auto] + explicit_backends).each do |backend|
      {% for type in [Float32, Float64] %}
        input = Slice({{type}}).new(33, {{type}}.new(7))
        {% for name in [:add, :sub, :mul, :div] %}
          expect_raises(ArgumentError) { SIMD.{{name.id}}(readonly_view(input), input, input, backend: backend) }
        {% end %}
        input.should eq(Slice({{type}}).new(33, {{type}}.new(7)))
      {% end %}
    end
  end
  it "permits read-only inputs and rejects empty read-only destination slices" do
    input = readonly_view(Slice(UInt32).new(33, 7_u32))
    dst = Slice(UInt32).new(33)
    SIMD.mul(dst, input, input)
    dst.should eq(Slice(UInt32).new(33, 49_u32))
    empty = readonly_view(Bytes.new(0))
    expect_raises(ArgumentError, /read-only/) { SIMD.xor!(empty, 255_u8) }
    expect_raises(ArgumentError, /read-only/) { SIMD.lookup16_zero(empty, Bytes.new(16), empty) }
    expect_raises(ArgumentError, /read-only/) { SIMD.bit_not(empty, empty) }
    expect_raises(ArgumentError, /read-only/) { SIMD.gather(readonly_view(Slice(UInt32).new(0)), input, Slice(Int32).new(0)) }
    expect_raises(ArgumentError, /read-only/) { SIMD.scatter(readonly_view(Slice(UInt32).new(4)), Slice(UInt32).new(0), Slice(Int32).new(0)) }

    ro0 = readonly_view(Bytes.new(0))
    src64 = Bytes.new(64, 1_u8)
    zero_mask = Bytes.new(8, 0_u8)
    expect_raises(ArgumentError, /read-only/) { SIMD.compress(ro0, src64, zero_mask) }

    ro0_u32 = readonly_view(Slice(UInt32).new(0))
    ws64 = Bytes.new(64, ' '.ord.to_u8)
    expect_raises(ArgumentError, /read-only/) { SIMD::JSON.index_structural(ro0_u32, ws64) }
  end
end
