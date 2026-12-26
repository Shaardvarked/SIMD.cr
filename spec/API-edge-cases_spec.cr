require "./spec-helper"
require "../tools/elementwise/comparison"

# Private helper module for the hand-written API edge cases,
# sub-tier x86 differential checks, CPU.validate! unit specs, and missing
# read-only / overlap / unaligned / Auto threshold tests.
private module Cases
  def self.neg_slice(type : T.class, len : Int32) : Slice(T) forall T
    Slice(T).new(Pointer(T).new(0x1000_u64), len)
  end

  def self.readonly_view(slice : Slice(T)) : Slice(T) forall T
    Slice(T).new(slice.to_unsafe, slice.size, read_only: true)
  end

  def self.test_backends : Array(SIMD::Backend)
    [SIMD::Backend::Auto] + explicit_backends
  end

  def self.unaligned_view(type : T.class, backing : Bytes, byte_offset : Int32, count : Int32) : Slice(T) forall T
    ptr = (backing.to_unsafe + byte_offset).as(Pointer(T))
    Slice(T).new(ptr, count)
  end

  # Generate inputs and run the Scalar oracle on aligned slices first.
  # Only the code being tested gets an odd address. Copy and inspect its
  # storage as bytes so the fixture never makes an unaligned typed access.
  def self.offset_copy(input : Slice(T), byte_offset : Int32) : Slice(T) forall T
    view = unaligned_view(T, Bytes.new(input.bytesize + 16), byte_offset, input.size)
    view.to_unsafe_bytes.copy_from(input.to_unsafe_bytes)
    view
  end

  def self.packed_bytes(length : Int32) : Int32
    (length + 7) // 8
  end

  def self.make_packed_mask(length : Int32, seed : UInt32) : Bytes
    pbytes = packed_bytes(length)
    out = Bytes.new(pbytes)
    state = seed
    pbytes.times do |i|
      state = state &* 1664525_u32 &+ 1013904223_u32
      out[i] = (state >> 24).to_u8
    end
    rem = length & 7
    if rem != 0 && pbytes > 0
      out[pbytes - 1] &= ((1_u8 << rem) - 1_u8)
    end
    out
  end

  def self.fill_u16_lanes(slice : Slice(UInt16), seed : UInt32) : Nil
    state = seed
    slice.size.times do |i|
      state = state &* 1664525_u32 &+ 1013904223_u32
      slice[i] = (state & 1_u32) == 0_u32 ? 0_u16 : 0xffff_u16
    end
  end
end

describe "consolidated negative-slice-length matrix (-1 and Int32::MIN)" do
  it "rejects negative and Int32::MIN lengths across core and extended byte search families" do
    backends = Cases.test_backends
    valid_u8 = Bytes.new(16, 0x41_u8)
    needles_u8 = Bytes[0x41_u8, 0x42_u8, 0x43_u8]

    [-1, Int32::MIN].each do |neg_len|
      neg_u8 = Cases.neg_slice(UInt8, neg_len)

      backends.each do |bk|
        # 1. Core byte search (src/SIMD.cr)
        expect_raises(ArgumentError, /non-negative/) { SIMD.find_byte(neg_u8, 0x41_u8, backend: bk) }
        expect_raises(ArgumentError, /non-negative/) { SIMD.count_byte(neg_u8, 0x41_u8, backend: bk) }
        expect_raises(ArgumentError, /non-negative/) { SIMD.first_non_ascii(neg_u8, backend: bk) }
        expect_raises(ArgumentError, /non-negative/) { SIMD.xor!(neg_u8, 0x5A_u8, backend: bk) }

        # 2. Extended byte search (src/SIMD/operations/byte-search.cr)
        expect_raises(ArgumentError, /non-negative/) { SIMD.find_any2(neg_u8, 0x41_u8, 0x42_u8, backend: bk) }
        expect_raises(ArgumentError, /non-negative/) { SIMD.find_any3(neg_u8, 0x41_u8, 0x42_u8, 0x43_u8, backend: bk) }

        expect_raises(ArgumentError, /length mismatch|non-negative/) { SIMD.first_mismatch(neg_u8, valid_u8, backend: bk) }
        expect_raises(ArgumentError, /length mismatch|non-negative/) { SIMD.first_mismatch(valid_u8, neg_u8, backend: bk) }
        expect_raises(ArgumentError, /non-negative/) { SIMD.first_mismatch(neg_u8, neg_u8, backend: bk) }
        expect_raises(ArgumentError, /non-negative/) { SIMD.last_mismatch(neg_u8, valid_u8, backend: bk) }
        expect_raises(ArgumentError, /length mismatch|non-negative/) { SIMD.last_mismatch(valid_u8, neg_u8, backend: bk) }
        expect_raises(ArgumentError, /non-negative/) { SIMD.last_mismatch(neg_u8, neg_u8, backend: bk) }

        expect_raises(ArgumentError, /length mismatch|non-negative/) { SIMD.equal_bytes?(neg_u8, valid_u8, backend: bk) }
        expect_raises(ArgumentError, /length mismatch|non-negative/) { SIMD.equal_bytes?(valid_u8, neg_u8, backend: bk) }
        expect_raises(ArgumentError, /non-negative/) { SIMD.equal_bytes?(neg_u8, neg_u8, backend: bk) }

        expect_raises(ArgumentError, /non-negative/) { SIMD.find_byte_range(neg_u8, 0x20_u8, 0x7E_u8, backend: bk) }
        expect_raises(ArgumentError, /non-negative/) { SIMD.count_byte_range(neg_u8, 0x20_u8, 0x7E_u8, backend: bk) }
        expect_raises(ArgumentError, /non-negative/) { SIMD.find_byte_class(neg_u8, SIMD::Byte::Class::ASCIIDigit, backend: bk) }
        expect_raises(ArgumentError, /non-negative/) { SIMD.count_byte_class(neg_u8, SIMD::Byte::Class::ASCIIDigit, backend: bk) }

        expect_raises(ArgumentError, /length mismatch|non-negative/) { SIMD.find_any_of(neg_u8, needles_u8, backend: bk) }
        expect_raises(ArgumentError, /length mismatch|non-negative/) { SIMD.find_any_of(valid_u8, neg_u8, backend: bk) }
        expect_raises(ArgumentError, /non-negative/) { SIMD.find_any_of(neg_u8, neg_u8, backend: bk) }
      end
    end
  end

  it "rejects negative and Int32::MIN lengths across shift_reduce (including shift-reduce.cr:83 Auto short-buffer branch)" do
    backends = Cases.test_backends
    valid_u32 = Slice(UInt32).new(16, 1_u32)
    valid_i32 = Slice(Int32).new(16, -1_i32)

    [-1, Int32::MIN].each do |neg_len|
      neg_u8 = Cases.neg_slice(UInt8, neg_len)
      neg_i16 = Cases.neg_slice(Int16, neg_len)
      neg_u32 = Cases.neg_slice(UInt32, neg_len)
      neg_i32 = Cases.neg_slice(Int32, neg_len)

      backends.each do |bk|
        # 3. Shift and reduce (src/SIMD/operations/shift-reduce.cr)
        # Matching negative lengths with Auto hit `shift_resolve`'s `backend.auto? && n < 64`
        expect_raises(ArgumentError, /non-negative/) { SIMD.shift_left(neg_u32, neg_u32, 3_u32, backend: bk) }
        expect_raises(ArgumentError, /length mismatch|non-negative/) { SIMD.shift_left(neg_u32, valid_u32, 3_u32, backend: bk) }
        expect_raises(ArgumentError, /length mismatch|non-negative/) { SIMD.shift_left(valid_u32, neg_u32, 3_u32, backend: bk) }

        expect_raises(ArgumentError, /non-negative/) { SIMD.shift_right(neg_u32, neg_u32, 3_u32, backend: bk) }
        expect_raises(ArgumentError, /length mismatch|non-negative/) { SIMD.shift_right(neg_u32, valid_u32, 3_u32, backend: bk) }
        expect_raises(ArgumentError, /length mismatch|non-negative/) { SIMD.shift_right(valid_u32, neg_u32, 3_u32, backend: bk) }

        expect_raises(ArgumentError, /non-negative/) { SIMD.rotate_left(neg_u32, neg_u32, 3_u32, backend: bk) }
        expect_raises(ArgumentError, /length mismatch|non-negative/) { SIMD.rotate_left(neg_u32, valid_u32, 3_u32, backend: bk) }
        expect_raises(ArgumentError, /length mismatch|non-negative/) { SIMD.rotate_left(valid_u32, neg_u32, 3_u32, backend: bk) }

        expect_raises(ArgumentError, /non-negative/) { SIMD.shift_right_arithmetic(neg_i32, neg_i32, 3_u32, backend: bk) }
        expect_raises(ArgumentError, /length mismatch|non-negative/) { SIMD.shift_right_arithmetic(neg_i32, valid_i32, 3_u32, backend: bk) }
        expect_raises(ArgumentError, /length mismatch|non-negative/) { SIMD.shift_right_arithmetic(valid_i32, neg_i32, 3_u32, backend: bk) }

        expect_raises(ArgumentError, /non-negative/) { SIMD.rotate_right(neg_u32, neg_u32, 3_u32, backend: bk) }
        expect_raises(ArgumentError, /length mismatch|non-negative/) { SIMD.rotate_right(neg_u32, valid_u32, 3_u32, backend: bk) }
        expect_raises(ArgumentError, /length mismatch|non-negative/) { SIMD.rotate_right(valid_u32, neg_u32, 3_u32, backend: bk) }

        expect_raises(ArgumentError, /non-negative/) { SIMD.sum_widened(neg_u8, backend: bk) }
        expect_raises(ArgumentError, /non-negative/) { SIMD.sum_widened(neg_i16, backend: bk) }
      end
    end
  end

  it "rejects negative and Int32::MIN lengths across numeric, predicates, logical, and lookup families" do
    backends = Cases.test_backends
    valid_u8 = Bytes.new(16, 1_u8)
    valid_table = Bytes.new(16) { |i| i.to_u8 }
    valid_i16 = Slice(Int16).new(16, 1_i16)
    valid_u16 = Slice(UInt16).new(16, 1_u16)
    valid_i32 = Slice(Int32).new(16, 1_i32)
    valid_u32 = Slice(UInt32).new(16, 1_u32)
    valid_f32 = Slice(Float32).new(16, 1.0_f32)
    valid_f64 = Slice(Float64).new(16, 1.0_f64)

    [-1, Int32::MIN].each do |neg_len|
      neg_u8 = Cases.neg_slice(UInt8, neg_len)
      neg_i16 = Cases.neg_slice(Int16, neg_len)
      neg_u16 = Cases.neg_slice(UInt16, neg_len)
      neg_i32 = Cases.neg_slice(Int32, neg_len)
      neg_u32 = Cases.neg_slice(UInt32, neg_len)
      neg_f32 = Cases.neg_slice(Float32, neg_len)
      neg_f64 = Cases.neg_slice(Float64, neg_len)

      backends.each do |bk|
        # 4. Numeric (src/SIMD/operations/numeric.cr)
        {% for op in [:add, :sub] %}
          expect_raises(ArgumentError, /non-negative/) { SIMD.{{op.id}}(neg_u8, neg_u8, neg_u8, backend: bk) }
          expect_raises(ArgumentError, /length mismatch|non-negative/) { SIMD.{{op.id}}(neg_u8, valid_u8, valid_u8, backend: bk) }
          expect_raises(ArgumentError, /length mismatch|non-negative/) { SIMD.{{op.id}}(valid_u8, neg_u8, valid_u8, backend: bk) }
          expect_raises(ArgumentError, /length mismatch|non-negative/) { SIMD.{{op.id}}(valid_u8, valid_u8, neg_u8, backend: bk) }
          expect_raises(ArgumentError, /non-negative/) { SIMD.{{op.id}}(neg_f32, neg_f32, neg_f32, backend: bk) }
          expect_raises(ArgumentError, /non-negative/) { SIMD.{{op.id}}(neg_f64, neg_f64, neg_f64, backend: bk) }
        {% end %}

        expect_raises(ArgumentError, /non-negative/) { SIMD.mul(neg_i16, neg_i16, neg_i16, backend: bk) }
        expect_raises(ArgumentError, /length mismatch|non-negative/) { SIMD.mul(neg_i16, valid_i16, valid_i16, backend: bk) }
        expect_raises(ArgumentError, /length mismatch|non-negative/) { SIMD.mul(valid_i16, neg_i16, valid_i16, backend: bk) }
        expect_raises(ArgumentError, /length mismatch|non-negative/) { SIMD.mul(valid_i16, valid_i16, neg_i16, backend: bk) }
        expect_raises(ArgumentError, /non-negative/) { SIMD.mul(neg_u16, neg_u16, neg_u16, backend: bk) }
        expect_raises(ArgumentError, /non-negative/) { SIMD.mul(neg_f32, neg_f32, neg_f32, backend: bk) }
        expect_raises(ArgumentError, /non-negative/) { SIMD.mul(neg_f64, neg_f64, neg_f64, backend: bk) }

        expect_raises(ArgumentError, /non-negative/) { SIMD.div(neg_f32, neg_f32, neg_f32, backend: bk) }
        expect_raises(ArgumentError, /length mismatch|non-negative/) { SIMD.div(neg_f32, valid_f32, valid_f32, backend: bk) }
        expect_raises(ArgumentError, /length mismatch|non-negative/) { SIMD.div(valid_f32, neg_f32, valid_f32, backend: bk) }
        expect_raises(ArgumentError, /length mismatch|non-negative/) { SIMD.div(valid_f32, valid_f32, neg_f32, backend: bk) }
        expect_raises(ArgumentError, /non-negative/) { SIMD.div(neg_f64, neg_f64, neg_f64, backend: bk) }

        {% for op in [:add_saturating, :sub_saturating, :min, :max] %}
          expect_raises(ArgumentError, /non-negative/) { SIMD.{{op.id}}(neg_u8, neg_u8, neg_u8, backend: bk) }
          expect_raises(ArgumentError, /non-negative/) { SIMD.{{op.id}}(neg_i16, neg_i16, neg_i16, backend: bk) }
          expect_raises(ArgumentError, /non-negative/) { SIMD.{{op.id}}(neg_i32, neg_i32, neg_i32, backend: bk) }
          expect_raises(ArgumentError, /length mismatch|non-negative/) { SIMD.{{op.id}}(neg_i32, valid_i32, valid_i32, backend: bk) }
          expect_raises(ArgumentError, /length mismatch|non-negative/) { SIMD.{{op.id}}(valid_i32, neg_i32, valid_i32, backend: bk) }
          expect_raises(ArgumentError, /length mismatch|non-negative/) { SIMD.{{op.id}}(valid_i32, valid_i32, neg_i32, backend: bk) }
          expect_raises(ArgumentError, /non-negative/) { SIMD.{{op.id}}(neg_u32, neg_u32, neg_u32, backend: bk) }
        {% end %}

        {% for op in [:bit_and, :bit_or, :bit_xor] %}
          expect_raises(ArgumentError, /non-negative/) { SIMD.{{op.id}}(neg_u32, neg_u32, neg_u32, backend: bk) }
          expect_raises(ArgumentError, /length mismatch|non-negative/) { SIMD.{{op.id}}(neg_u32, valid_u32, valid_u32, backend: bk) }
          expect_raises(ArgumentError, /length mismatch|non-negative/) { SIMD.{{op.id}}(valid_u32, neg_u32, valid_u32, backend: bk) }
          expect_raises(ArgumentError, /length mismatch|non-negative/) { SIMD.{{op.id}}(valid_u32, valid_u32, neg_u32, backend: bk) }
        {% end %}

        expect_raises(ArgumentError, /non-negative/) { SIMD.abs_wrapping(neg_i16, neg_i16, backend: bk) }
        expect_raises(ArgumentError, /length mismatch|non-negative/) { SIMD.abs_wrapping(neg_i16, valid_i16, backend: bk) }
        expect_raises(ArgumentError, /length mismatch|non-negative/) { SIMD.abs_wrapping(valid_i16, neg_i16, backend: bk) }

        {% for op in [:equal_mask, :greater_mask] %}
          expect_raises(ArgumentError, /non-negative/) { SIMD.{{op.id}}(neg_i16, neg_i16, neg_i16, backend: bk) }
          expect_raises(ArgumentError, /length mismatch|non-negative/) { SIMD.{{op.id}}(neg_i16, valid_i16, valid_i16, backend: bk) }
          expect_raises(ArgumentError, /length mismatch|non-negative/) { SIMD.{{op.id}}(valid_i16, neg_i16, valid_i16, backend: bk) }
          expect_raises(ArgumentError, /length mismatch|non-negative/) { SIMD.{{op.id}}(valid_i16, valid_i16, neg_i16, backend: bk) }
          expect_raises(ArgumentError, /non-negative/) { SIMD.{{op.id}}(neg_u32, neg_u32, neg_u32, backend: bk) }
        {% end %}

        # 5. Predicates (src/SIMD/operations/predicates.cr)
        {% for op in [:less_mask, :not_equal_mask, :less_equal_mask, :greater_equal_mask] %}
          expect_raises(ArgumentError, /non-negative/) { SIMD.{{op.id}}(neg_i16, neg_i16, neg_i16, backend: bk) }
          expect_raises(ArgumentError, /length mismatch|non-negative/) { SIMD.{{op.id}}(neg_i16, valid_i16, valid_i16, backend: bk) }
          expect_raises(ArgumentError, /length mismatch|non-negative/) { SIMD.{{op.id}}(valid_i16, neg_i16, valid_i16, backend: bk) }
          expect_raises(ArgumentError, /length mismatch|non-negative/) { SIMD.{{op.id}}(valid_i16, valid_i16, neg_i16, backend: bk) }
          expect_raises(ArgumentError, /non-negative/) { SIMD.{{op.id}}(neg_u32, neg_u32, neg_u32, backend: bk) }
        {% end %}

        # 6. Logical (src/SIMD/operations/logical.cr)
        expect_raises(ArgumentError, /non-negative/) { SIMD.bit_not(neg_u32, neg_u32, backend: bk) }
        expect_raises(ArgumentError, /length mismatch|non-negative/) { SIMD.bit_not(neg_u32, valid_u32, backend: bk) }
        expect_raises(ArgumentError, /length mismatch|non-negative/) { SIMD.bit_not(valid_u32, neg_u32, backend: bk) }

        expect_raises(ArgumentError, /non-negative/) { SIMD.bit_andnot(neg_u32, neg_u32, neg_u32, backend: bk) }
        expect_raises(ArgumentError, /length mismatch|non-negative/) { SIMD.bit_andnot(neg_u32, valid_u32, valid_u32, backend: bk) }
        expect_raises(ArgumentError, /length mismatch|non-negative/) { SIMD.bit_andnot(valid_u32, neg_u32, valid_u32, backend: bk) }
        expect_raises(ArgumentError, /length mismatch|non-negative/) { SIMD.bit_andnot(valid_u32, valid_u32, neg_u32, backend: bk) }

        # 7. Lookup (src/SIMD/operations/lookup.cr)
        expect_raises(ArgumentError, /length mismatch|non-negative/) { SIMD.lookup16_zero(neg_u8, valid_table, valid_u8, backend: bk) }
        expect_raises(ArgumentError, /length mismatch|non-negative/) { SIMD.lookup16_zero(valid_u8, valid_table, neg_u8, backend: bk) }
        expect_raises(ArgumentError, /lookup table must contain exactly 16 bytes/) { SIMD.lookup16_zero(valid_u8, neg_u8, valid_u8, backend: bk) }
        expect_raises(ArgumentError, /length mismatch|non-negative/) { SIMD.lookup16_zero(neg_u8, valid_table, neg_u8, backend: bk) }

        # 8. Indexed access (src/SIMD/operations/indexed-access.cr)
        expect_raises(ArgumentError, /length mismatch|non-negative/) { SIMD.gather(neg_u32, valid_u32, valid_i32, backend: bk) }
        expect_raises(ArgumentError, /length mismatch|non-negative/) { SIMD.gather(valid_u32, valid_u32, neg_i32, backend: bk) }
        expect_raises(ArgumentError, /non-negative/) { SIMD.gather(neg_u32, valid_u32, neg_i32, backend: bk) }
        expect_raises(ArgumentError, /non-negative/) { SIMD.gather(Slice(UInt32).new(16), neg_u32, valid_i32, backend: bk) }
        expect_raises(ArgumentError, /length mismatch|non-negative/) { SIMD.scatter(valid_u32, neg_u32, valid_i32, backend: bk) }
        expect_raises(ArgumentError, /length mismatch|non-negative/) { SIMD.scatter(valid_u32, valid_u32, neg_i32, backend: bk) }
        expect_raises(ArgumentError, /non-negative/) { SIMD.scatter(Slice(UInt32).new(16), neg_u32, neg_i32, backend: bk) }
        expect_raises(ArgumentError, /non-negative/) { SIMD.scatter(neg_u32, valid_u32, valid_i32, backend: bk) }

        # 9. Masked access (src/SIMD/operations/masked-access.cr)
        mask = Bytes.new(2)
        expect_raises(ArgumentError, "length mismatch") { SIMD.masked_load(neg_u32, valid_u32, mask: mask, backend: bk) }
        expect_raises(ArgumentError, /non-negative/) { SIMD.masked_load(neg_u32, neg_u32, mask: mask, backend: bk) }
        expect_raises(ArgumentError, /non-negative/) { SIMD.masked_load(Slice(UInt32).new(16), valid_u32, mask: neg_u8, backend: bk) }
        expect_raises(ArgumentError, "length mismatch") { SIMD.masked_store(valid_u32, neg_u32, mask: mask, backend: bk) }
        expect_raises(ArgumentError, /non-negative/) { SIMD.masked_store(neg_u32, neg_u32, mask: mask, backend: bk) }
        expect_raises(ArgumentError, /non-negative/) { SIMD.masked_store(Slice(UInt32).new(16), valid_u32, mask: neg_u8, backend: bk) }
        expect_raises(ArgumentError, "length mismatch") { SIMD.gather(neg_u32, valid_u32, valid_i32, mask: mask, backend: bk) }
        expect_raises(ArgumentError, /non-negative/) { SIMD.gather(neg_u32, valid_u32, neg_i32, mask: mask, backend: bk) }
        expect_raises(ArgumentError, /non-negative/) { SIMD.gather(Slice(UInt32).new(16), neg_u32, valid_i32, mask: mask, backend: bk) }
        expect_raises(ArgumentError, "length mismatch") { SIMD.scatter(valid_u32, valid_u32, neg_i32, mask: mask, backend: bk) }
        expect_raises(ArgumentError, /non-negative/) { SIMD.scatter(Slice(UInt32).new(16), neg_u32, neg_i32, mask: mask, backend: bk) }
        expect_raises(ArgumentError, /non-negative/) { SIMD.scatter(neg_u32, valid_u32, valid_i32, mask: mask, backend: bk) }
      end
    end
  end

  it "rejects negative and Int32::MIN lengths across packed integer, packed masks, variable shift, integer helpers, float extensions, ordered extrema, clamp, and composition families" do
    backends = Cases.test_backends
    valid_u8 = Bytes.new(16, 0_u8)
    valid_i8 = Slice(Int8).new(16, 0_i8)
    valid_packed = Bytes.new(2, 0_u8)
    valid_i16 = Slice(Int16).new(16, 1_i16)
    valid_u16 = Slice(UInt16).new(16, 0_u16)
    valid_i32 = Slice(Int32).new(16, 1_i32)
    valid_u32 = Slice(UInt32).new(16, 1_u32)
    valid_f32 = Slice(Float32).new(16, 1.0_f32)
    valid_f64 = Slice(Float64).new(16, 1.0_f64)

    [-1, Int32::MIN].each do |neg_len|
      neg_u8 = Cases.neg_slice(UInt8, neg_len)
      neg_i8 = Cases.neg_slice(Int8, neg_len)
      neg_i16 = Cases.neg_slice(Int16, neg_len)
      neg_u16 = Cases.neg_slice(UInt16, neg_len)
      neg_i32 = Cases.neg_slice(Int32, neg_len)
      neg_u32 = Cases.neg_slice(UInt32, neg_len)
      neg_f32 = Cases.neg_slice(Float32, neg_len)
      neg_f64 = Cases.neg_slice(Float64, neg_len)

      backends.each do |bk|
        # 8. Packed integer (src/SIMD/operations/packed-integer.cr)
        expect_raises(ArgumentError, /non-negative/) { SIMD.mul(neg_i32, neg_i32, neg_i32, backend: bk) }
        expect_raises(ArgumentError, /non-negative/) { SIMD.mul(neg_u32, neg_u32, neg_u32, backend: bk) }
        expect_raises(ArgumentError, /length mismatch|non-negative/) { SIMD.mul(neg_u32, valid_u32, valid_u32, backend: bk) }

        expect_raises(ArgumentError, /non-negative/) { SIMD.mul_high(neg_i16, neg_i16, neg_i16, backend: bk) }
        expect_raises(ArgumentError, /non-negative/) { SIMD.mul_high(neg_u16, neg_u16, neg_u16, backend: bk) }
        expect_raises(ArgumentError, /length mismatch|non-negative/) { SIMD.mul_high(valid_u16, neg_u16, valid_u16, backend: bk) }

        expect_raises(ArgumentError, /non-negative/) { SIMD.mul_widened(neg_i32, neg_i16, neg_i16, backend: bk) }
        expect_raises(ArgumentError, /non-negative/) { SIMD.mul_widened(neg_u32, neg_u16, neg_u16, backend: bk) }
        expect_raises(ArgumentError, /length mismatch|non-negative/) { SIMD.mul_widened(neg_u32, valid_u16, valid_u16, backend: bk) }
        expect_raises(ArgumentError, /length mismatch|non-negative/) { SIMD.mul_widened(valid_u32, neg_u16, valid_u16, backend: bk) }

        expect_raises(ArgumentError, /non-negative/) { SIMD.narrow_saturating(neg_i8, neg_i16, backend: bk) }
        expect_raises(ArgumentError, /non-negative/) { SIMD.narrow_saturating(neg_u8, neg_u16, backend: bk) }
        expect_raises(ArgumentError, /length mismatch|non-negative/) { SIMD.narrow_saturating(neg_u8, valid_u16, backend: bk) }
        expect_raises(ArgumentError, /length mismatch|non-negative/) { SIMD.narrow_saturating(valid_u8, neg_u16, backend: bk) }

        # 9. Packed masks (src/SIMD/operations/packed-masks.cr)
        expect_raises(ArgumentError, /length mismatch|negative logical mask length|non-negative/) { SIMD.range_mask_packed(neg_u8, valid_u8, 0_u8, 10_u8, backend: bk) }
        expect_raises(ArgumentError, /length mismatch|negative logical mask length|non-negative/) { SIMD.range_mask_packed(valid_packed, neg_u8, 0_u8, 10_u8, backend: bk) }
        expect_raises(ArgumentError, /negative logical mask length|non-negative/) { SIMD.range_mask_packed(neg_u8, neg_u8, 0_u8, 10_u8, backend: bk) }

        expect_raises(ArgumentError, /length mismatch|negative logical mask length|non-negative/) { SIMD.pack_mask(neg_u8, valid_u8, backend: bk) }
        expect_raises(ArgumentError, /length mismatch|negative logical mask length|non-negative/) { SIMD.pack_mask(valid_packed, neg_u8, backend: bk) }
        expect_raises(ArgumentError, /negative logical mask length|non-negative/) { SIMD.pack_mask(neg_u8, neg_u8, backend: bk) }

        expect_raises(ArgumentError, /length mismatch|negative logical mask length|non-negative/) { SIMD.unpack_mask(neg_u8, valid_packed, backend: bk) }
        expect_raises(ArgumentError, /length mismatch|negative logical mask length|non-negative/) { SIMD.unpack_mask(valid_u8, neg_u8, backend: bk) }
        expect_raises(ArgumentError, /negative logical mask length|non-negative/) { SIMD.unpack_mask(neg_u8, neg_u8, backend: bk) }

        {% for op in [:mask_and_packed, :mask_or_packed, :mask_xor_packed, :mask_andnot_packed] %}
          expect_raises(ArgumentError, /negative logical mask length|non-negative/) { SIMD.{{op.id}}(valid_packed, valid_packed, valid_packed, neg_len, backend: bk) }
          expect_raises(ArgumentError, /length mismatch|negative logical mask length|non-negative/) { SIMD.{{op.id}}(neg_u8, valid_packed, valid_packed, 16, backend: bk) }
          expect_raises(ArgumentError, /length mismatch|negative logical mask length|non-negative/) { SIMD.{{op.id}}(valid_packed, neg_u8, valid_packed, 16, backend: bk) }
          expect_raises(ArgumentError, /length mismatch|negative logical mask length|non-negative/) { SIMD.{{op.id}}(valid_packed, valid_packed, neg_u8, 16, backend: bk) }
        {% end %}

        expect_raises(ArgumentError, /negative logical mask length|non-negative/) { SIMD.mask_not_packed(valid_packed, valid_packed, neg_len, backend: bk) }
        expect_raises(ArgumentError, /length mismatch|negative logical mask length|non-negative/) { SIMD.mask_not_packed(neg_u8, valid_packed, 16, backend: bk) }
        expect_raises(ArgumentError, /length mismatch|negative logical mask length|non-negative/) { SIMD.mask_not_packed(valid_packed, neg_u8, 16, backend: bk) }

        expect_raises(ArgumentError, /length mismatch|negative logical mask length|non-negative/) { SIMD.select_mask_packed(neg_u8, valid_packed, valid_u8, valid_u8, backend: bk) }
        expect_raises(ArgumentError, /length mismatch|negative logical mask length|non-negative/) { SIMD.select_mask_packed(valid_u8, neg_u8, valid_u8, valid_u8, backend: bk) }
        expect_raises(ArgumentError, /length mismatch|negative logical mask length|non-negative/) { SIMD.select_mask_packed(valid_u8, valid_packed, neg_u8, valid_u8, backend: bk) }
        expect_raises(ArgumentError, /length mismatch|negative logical mask length|non-negative/) { SIMD.select_mask_packed(valid_u8, valid_packed, valid_u8, neg_u8, backend: bk) }
        expect_raises(ArgumentError, /negative logical mask length|non-negative/) { SIMD.select_mask_packed(neg_u8, neg_u8, neg_u8, neg_u8, backend: bk) }

        expect_raises(ArgumentError, /length mismatch|negative logical mask length|non-negative/) { SIMD.pack_mask_u16(neg_u8, valid_u16, backend: bk) }
        expect_raises(ArgumentError, /length mismatch|negative logical mask length|non-negative/) { SIMD.pack_mask_u16(valid_packed, neg_u16, backend: bk) }
        expect_raises(ArgumentError, /negative logical mask length|non-negative/) { SIMD.pack_mask_u16(neg_u8, neg_u16, backend: bk) }

        expect_raises(ArgumentError, /length mismatch|negative logical mask length|non-negative/) { SIMD.unpack_mask_u16(neg_u16, valid_packed, backend: bk) }
        expect_raises(ArgumentError, /length mismatch|negative logical mask length|non-negative/) { SIMD.unpack_mask_u16(valid_u16, neg_u8, backend: bk) }
        expect_raises(ArgumentError, /negative logical mask length|non-negative/) { SIMD.unpack_mask_u16(neg_u16, neg_u8, backend: bk) }

        expect_raises(ArgumentError, /length mismatch|negative logical mask length|non-negative/) { SIMD.select_mask_packed_u16(neg_u16, valid_packed, valid_u16, valid_u16, backend: bk) }
        expect_raises(ArgumentError, /length mismatch|negative logical mask length|non-negative/) { SIMD.select_mask_packed_u16(valid_u16, neg_u8, valid_u16, valid_u16, backend: bk) }
        expect_raises(ArgumentError, /length mismatch|negative logical mask length|non-negative/) { SIMD.select_mask_packed_u16(valid_u16, valid_packed, neg_u16, valid_u16, backend: bk) }
        expect_raises(ArgumentError, /length mismatch|negative logical mask length|non-negative/) { SIMD.select_mask_packed_u16(valid_u16, valid_packed, valid_u16, neg_u16, backend: bk) }
        expect_raises(ArgumentError, /negative logical mask length|non-negative/) { SIMD.select_mask_packed_u16(neg_u16, neg_u8, neg_u16, neg_u16, backend: bk) }

        # 10. Variable shift (src/SIMD/operations/variable-shift.cr)
        expect_raises(ArgumentError, /non-negative/) { SIMD.shift_left(neg_u32, neg_u32, neg_u32, backend: bk) }
        expect_raises(ArgumentError, /length mismatch|non-negative/) { SIMD.shift_left(neg_u32, valid_u32, valid_u32, backend: bk) }
        expect_raises(ArgumentError, /length mismatch|non-negative/) { SIMD.shift_left(valid_u32, neg_u32, valid_u32, backend: bk) }
        expect_raises(ArgumentError, /length mismatch|non-negative/) { SIMD.shift_left(valid_u32, valid_u32, neg_u32, backend: bk) }

        expect_raises(ArgumentError, /non-negative/) { SIMD.shift_right(neg_u32, neg_u32, neg_u32, backend: bk) }
        expect_raises(ArgumentError, /length mismatch|non-negative/) { SIMD.shift_right(neg_u32, valid_u32, valid_u32, backend: bk) }
        expect_raises(ArgumentError, /length mismatch|non-negative/) { SIMD.shift_right(valid_u32, valid_u32, neg_u32, backend: bk) }

        expect_raises(ArgumentError, /non-negative/) { SIMD.shift_right_arithmetic(neg_i32, neg_i32, neg_u32, backend: bk) }
        expect_raises(ArgumentError, /length mismatch|non-negative/) { SIMD.shift_right_arithmetic(neg_i32, valid_i32, valid_u32, backend: bk) }
        expect_raises(ArgumentError, /length mismatch|non-negative/) { SIMD.shift_right_arithmetic(valid_i32, neg_i32, valid_u32, backend: bk) }
        expect_raises(ArgumentError, /length mismatch|non-negative/) { SIMD.shift_right_arithmetic(valid_i32, valid_i32, neg_u32, backend: bk) }

        # 11. Integer helpers (src/SIMD/operations/integer-helpers.cr)
        {% for op in [:average_ceil, :average_floor, :abs_diff] %}
          expect_raises(ArgumentError, /non-negative/) { SIMD.{{op.id}}(neg_u8, neg_u8, neg_u8, backend: bk) }
          expect_raises(ArgumentError, /non-negative/) { SIMD.{{op.id}}(neg_u16, neg_u16, neg_u16, backend: bk) }
          expect_raises(ArgumentError, /length mismatch|non-negative/) { SIMD.{{op.id}}(neg_u16, valid_u16, valid_u16, backend: bk) }
          expect_raises(ArgumentError, /length mismatch|non-negative/) { SIMD.{{op.id}}(valid_u16, neg_u16, valid_u16, backend: bk) }
        {% end %}

        expect_raises(ArgumentError, /non-negative/) { SIMD.negate_wrapping(neg_i16, neg_i16, backend: bk) }
        expect_raises(ArgumentError, /length mismatch|non-negative/) { SIMD.negate_wrapping(neg_i32, valid_i32, backend: bk) }
        expect_raises(ArgumentError, /length mismatch|non-negative/) { SIMD.negate_wrapping(valid_i32, neg_i32, backend: bk) }

        expect_raises(ArgumentError, /non-negative/) { SIMD.select_bits(neg_u16, neg_u16, neg_u16, neg_u16, backend: bk) }
        expect_raises(ArgumentError, /length mismatch|non-negative/) { SIMD.select_bits(neg_u32, valid_u32, valid_u32, valid_u32, backend: bk) }
        expect_raises(ArgumentError, /length mismatch|non-negative/) { SIMD.select_bits(valid_u32, neg_u32, valid_u32, valid_u32, backend: bk) }

        # 12. Float extensions (src/SIMD/operations/floating-point-extensions.cr)
        {% for op in [:abs_bits, :negate_bits, :sqrt] %}
          expect_raises(ArgumentError, /non-negative/) { SIMD.{{op.id}}(neg_f32, neg_f32, backend: bk) }
          expect_raises(ArgumentError, /length mismatch|non-negative/) { SIMD.{{op.id}}(neg_f32, valid_f32, backend: bk) }
          expect_raises(ArgumentError, /length mismatch|non-negative/) { SIMD.{{op.id}}(valid_f32, neg_f32, backend: bk) }
          expect_raises(ArgumentError, /non-negative/) { SIMD.{{op.id}}(neg_f64, neg_f64, backend: bk) }
        {% end %}

        expect_raises(ArgumentError, /non-negative/) { SIMD.copy_sign_bits(neg_f32, neg_f32, neg_f32, backend: bk) }
        expect_raises(ArgumentError, /length mismatch|non-negative/) { SIMD.copy_sign_bits(neg_f32, valid_f32, valid_f32, backend: bk) }
        expect_raises(ArgumentError, /length mismatch|non-negative/) { SIMD.copy_sign_bits(valid_f32, neg_f32, valid_f32, backend: bk) }
        expect_raises(ArgumentError, /length mismatch|non-negative/) { SIMD.copy_sign_bits(valid_f32, valid_f32, neg_f32, backend: bk) }
        expect_raises(ArgumentError, /non-negative/) { SIMD.copy_sign_bits(neg_f64, neg_f64, neg_f64, backend: bk) }

        # 13. Ordered extrema, range arithmetic (4-slice clamp), and composition
        {% for op in [:min_num, :max_num] %}
          expect_raises(ArgumentError, /non-negative/) { SIMD.{{op.id}}(neg_f32, neg_f32, neg_f32, backend: bk) }
          expect_raises(ArgumentError, /length mismatch|non-negative/) { SIMD.{{op.id}}(neg_f32, valid_f32, valid_f32, backend: bk) }
          expect_raises(ArgumentError, /length mismatch|non-negative/) { SIMD.{{op.id}}(valid_f32, neg_f32, valid_f32, backend: bk) }
          expect_raises(ArgumentError, /length mismatch|non-negative/) { SIMD.{{op.id}}(valid_f32, valid_f32, neg_f32, backend: bk) }
          expect_raises(ArgumentError, /non-negative/) { SIMD.{{op.id}}(neg_f64, neg_f64, neg_f64, backend: bk) }
        {% end %}

        expect_raises(ArgumentError, /non-negative/) { SIMD.clamp(neg_i8, neg_i8, neg_i8, neg_i8, backend: bk) }
        expect_raises(ArgumentError, /length mismatch|non-negative/) { SIMD.clamp(neg_i8, valid_i8, valid_i8, valid_i8, backend: bk) }
        expect_raises(ArgumentError, /non-negative/) { SIMD.clamp(neg_u16, neg_u16, neg_u16, neg_u16, backend: bk) }
        expect_raises(ArgumentError, /non-negative/) { SIMD.clamp(neg_i32, neg_i32, neg_i32, neg_i32, backend: bk) }
        expect_raises(ArgumentError, /length mismatch|non-negative/) { SIMD.clamp(valid_i32, neg_i32, valid_i32, valid_i32, backend: bk) }
        expect_raises(ArgumentError, /length mismatch|non-negative/) { SIMD.clamp(valid_i32, valid_i32, neg_i32, valid_i32, backend: bk) }
        expect_raises(ArgumentError, /length mismatch|non-negative/) { SIMD.clamp(valid_i32, valid_i32, valid_i32, neg_i32, backend: bk) }

        expect_raises(ArgumentError, /non-negative/) { SIMD.select_byte_range(neg_u8, neg_u8, 0_u8, 10_u8, neg_u8, neg_u8, backend: bk) }
        expect_raises(ArgumentError, /length mismatch|non-negative/) { SIMD.select_byte_range(neg_u8, valid_u8, 0_u8, 10_u8, valid_u8, valid_u8, backend: bk) }
        expect_raises(ArgumentError, /length mismatch|non-negative/) { SIMD.select_byte_range(valid_u8, neg_u8, 0_u8, 10_u8, valid_u8, valid_u8, backend: bk) }
        expect_raises(ArgumentError, /length mismatch|non-negative/) { SIMD.select_byte_range(valid_u8, valid_u8, 0_u8, 10_u8, neg_u8, valid_u8, backend: bk) }
        expect_raises(ArgumentError, /length mismatch|non-negative/) { SIMD.select_byte_range(valid_u8, valid_u8, 0_u8, 10_u8, valid_u8, neg_u8, backend: bk) }
      end
    end
  end
end

{% if flag?(:x86_64) %}
  describe "direct x86 sub-tier differential tests (SSSE3 & SSE4.1)" do
    it "matches SIMD::Scalar for SIMD::X86::SSSE3.abs_wrapping across lengths 0..131" do
      next unless SIMD::CPU.ssse3?

      edges = [Int16::MIN, Int16::MIN &+ 1_i16, -1000_i16, -1_i16, 0_i16, 1_i16, 1000_i16, Int16::MAX]
      (0..131).each do |n|
        src = Slice(Int16).new(n) do |i|
          if i < edges.size
            edges[i]
          else
            val = ((i * 257 - 16384) & 0xffff).to_i16!
            i.even? ? val : (0_i16 &- val)
          end
        end
        expected = Slice(Int16).new(n, 0_i16)
        actual = Slice(Int16).new(n, 0_i16)

        SIMD::Scalar.abs_wrapping(expected, src)
        SIMD::X86::SSSE3.abs_wrapping(actual, src)
        actual.should eq(expected), "SSSE3.abs_wrapping mismatch at n=#{n}"

        # Exact in-place alias check
        inplace = src.dup
        SIMD::X86::SSSE3.abs_wrapping(inplace, inplace)
        inplace.should eq(expected), "SSSE3.abs_wrapping in-place mismatch at n=#{n}"
      end
    end

    it "matches SIMD::Scalar for SIMD::X86::SSE41.min and max on Int32 and UInt32 across lengths 0..131" do
      next unless SIMD::CPU.sse41?

      i32_edges = [Int32::MIN, Int32::MIN &+ 1, -1, 0, 1, Int32::MAX &- 1, Int32::MAX]
      u32_edges = [UInt32::MIN, 1_u32, 0x7fff_ffff_u32, 0x8000_0000_u32, 0x8000_0001_u32, UInt32::MAX &- 1_u32, UInt32::MAX]

      (0..131).each do |n|
        a_i32 = Slice(Int32).new(n) { |i| i < i32_edges.size ? i32_edges[i] : ((i &* 0x10203041) ^ (i.odd? ? -1 : 0)) }
        b_i32 = Slice(Int32).new(n) { |i| i < i32_edges.size ? i32_edges[(i + 3) % i32_edges.size] : ((i &* 0x07050301) ^ (i.even? ? Int32::MIN : 0)) }
        exp_min_i32 = Slice(Int32).new(n)
        act_min_i32 = Slice(Int32).new(n)
        exp_max_i32 = Slice(Int32).new(n)
        act_max_i32 = Slice(Int32).new(n)

        SIMD::Scalar.min(exp_min_i32, a_i32, b_i32)
        SIMD::X86::SSE41.min(act_min_i32, a_i32, b_i32)
        act_min_i32.should eq(exp_min_i32), "SSE41.min(Int32) mismatch at n=#{n}"

        SIMD::Scalar.max(exp_max_i32, a_i32, b_i32)
        SIMD::X86::SSE41.max(act_max_i32, a_i32, b_i32)
        act_max_i32.should eq(exp_max_i32), "SSE41.max(Int32) mismatch at n=#{n}"

        a_u32 = Slice(UInt32).new(n) { |i| i < u32_edges.size ? u32_edges[i] : (i.to_u32 &* 2654435761_u32) }
        b_u32 = Slice(UInt32).new(n) { |i| i < u32_edges.size ? u32_edges[(i + 2) % u32_edges.size] : ((i.to_u32 &* 1597334677_u32) ^ 0x8000_0000_u32) }
        exp_min_u32 = Slice(UInt32).new(n)
        act_min_u32 = Slice(UInt32).new(n)
        exp_max_u32 = Slice(UInt32).new(n)
        act_max_u32 = Slice(UInt32).new(n)

        SIMD::Scalar.min(exp_min_u32, a_u32, b_u32)
        SIMD::X86::SSE41.min(act_min_u32, a_u32, b_u32)
        act_min_u32.should eq(exp_min_u32), "SSE41.min(UInt32) mismatch at n=#{n}"

        SIMD::Scalar.max(exp_max_u32, a_u32, b_u32)
        SIMD::X86::SSE41.max(act_max_u32, a_u32, b_u32)
        act_max_u32.should eq(exp_max_u32), "SSE41.max(UInt32) mismatch at n=#{n}"
      end
    end

    it "matches SIMD::Scalar for SIMD::X86::SSE41.mul on Int32 and UInt32 across lengths 0..131" do
      next unless SIMD::CPU.sse41?

      i32_edges = [Int32::MIN, -1, 0, 1, 0x10001, Int32::MAX]
      u32_edges = [0_u32, 1_u32, 0xffff_u32, 0x8000_0000_u32, UInt32::MAX]

      (0..131).each do |n|
        a_i32 = Slice(Int32).new(n) { |i| i < i32_edges.size ? i32_edges[i] : (i &* -131071) }
        b_i32 = Slice(Int32).new(n) { |i| i < i32_edges.size ? i32_edges[(i + 2) % i32_edges.size] : (i &* 65537 &+ 3) }
        exp_i32 = Slice(Int32).new(n)
        act_i32 = Slice(Int32).new(n)

        SIMD::Scalar.mul(exp_i32, a_i32, b_i32)
        SIMD::X86::SSE41.mul(act_i32, a_i32, b_i32)
        act_i32.should eq(exp_i32), "SSE41.mul(Int32) mismatch at n=#{n}"

        a_u32 = Slice(UInt32).new(n) { |i| i < u32_edges.size ? u32_edges[i] : (i.to_u32 &* 2654435761_u32) }
        b_u32 = Slice(UInt32).new(n) { |i| i < u32_edges.size ? u32_edges[(i + 1) % u32_edges.size] : (i.to_u32 &* 2246822519_u32 &+ 1_u32) }
        exp_u32 = Slice(UInt32).new(n)
        act_u32 = Slice(UInt32).new(n)

        SIMD::Scalar.mul(exp_u32, a_u32, b_u32)
        SIMD::X86::SSE41.mul(act_u32, a_u32, b_u32)
        act_u32.should eq(exp_u32), "SSE41.mul(UInt32) mismatch at n=#{n}"
      end
    end
  end
{% end %}

describe "SIMD::CPU.validate! direct unit specs" do
  it "accepts supported backends and rejects unsupported backends across every SIMD::Backend enum value" do
    SIMD::CPU.supported?(SIMD::Backend::Auto).should be_true
    SIMD::CPU.supported?(SIMD::Backend::Scalar).should be_true

    SIMD::Backend.each do |backend|
      if SIMD::CPU.supported?(backend)
        SIMD::CPU.validate!(backend).should be_nil
      else
        expect_raises(ArgumentError, /unsupported SIMD backend/) do
          SIMD::CPU.validate!(backend)
        end
      end
    end
  end
end

describe "read-only destination rejection (including empty read-only slices)" do
  it "rejects both non-empty and empty read-only destinations across all supported backends" do
    n = 35
    pbytes = Cases.packed_bytes(n)

    Cases.test_backends.each do |bk|
      # SIMD.mul (Int16, UInt16)
      i16 = Slice(Int16).new(n, 7_i16)
      u16 = Slice(UInt16).new(n, 7_u16)
      expect_raises(ArgumentError, /read-only/) { SIMD.mul(Cases.readonly_view(i16), i16, i16, backend: bk) }
      expect_raises(ArgumentError, /read-only/) { SIMD.mul(Cases.readonly_view(u16), u16, u16, backend: bk) }
      expect_raises(ArgumentError, /read-only/) { SIMD.mul(Cases.readonly_view(Slice(Int16).new(0)), Slice(Int16).new(0), Slice(Int16).new(0), backend: bk) }
      expect_raises(ArgumentError, /read-only/) { SIMD.mul(Cases.readonly_view(Slice(UInt16).new(0)), Slice(UInt16).new(0), Slice(UInt16).new(0), backend: bk) }

      # SIMD.add_saturating / sub_saturating (Int32, UInt32)
      i32 = Slice(Int32).new(n, 7_i32)
      u32 = Slice(UInt32).new(n, 7_u32)
      expect_raises(ArgumentError, /read-only/) { SIMD.add_saturating(Cases.readonly_view(i32), i32, i32, backend: bk) }
      expect_raises(ArgumentError, /read-only/) { SIMD.sub_saturating(Cases.readonly_view(i32), i32, i32, backend: bk) }
      expect_raises(ArgumentError, /read-only/) { SIMD.add_saturating(Cases.readonly_view(u32), u32, u32, backend: bk) }
      expect_raises(ArgumentError, /read-only/) { SIMD.sub_saturating(Cases.readonly_view(u32), u32, u32, backend: bk) }
      expect_raises(ArgumentError, /read-only/) { SIMD.add_saturating(Cases.readonly_view(Slice(Int32).new(0)), Slice(Int32).new(0), Slice(Int32).new(0), backend: bk) }
      expect_raises(ArgumentError, /read-only/) { SIMD.sub_saturating(Cases.readonly_view(Slice(UInt32).new(0)), Slice(UInt32).new(0), Slice(UInt32).new(0), backend: bk) }

      # SIMD.select_byte_range
      u8 = Bytes.new(n, 0x30_u8)
      expect_raises(ArgumentError, /read-only/) { SIMD.select_byte_range(Cases.readonly_view(u8), u8, 0x20_u8, 0x40_u8, u8, u8, backend: bk) }
      expect_raises(ArgumentError, /read-only/) { SIMD.select_byte_range(Cases.readonly_view(Bytes.new(0)), Bytes.new(0), 0x20_u8, 0x40_u8, Bytes.new(0), Bytes.new(0), backend: bk) }

      # SIMD.rotate_left / rotate_right / uniform shift_right_arithmetic
      expect_raises(ArgumentError, /read-only/) { SIMD.rotate_left(Cases.readonly_view(u32), u32, 5_u32, backend: bk) }
      expect_raises(ArgumentError, /read-only/) { SIMD.rotate_right(Cases.readonly_view(u32), u32, 5_u32, backend: bk) }
      expect_raises(ArgumentError, /read-only/) { SIMD.shift_right_arithmetic(Cases.readonly_view(i32), i32, 5_u32, backend: bk) }
      expect_raises(ArgumentError, /read-only/) { SIMD.rotate_left(Cases.readonly_view(Slice(UInt32).new(0)), Slice(UInt32).new(0), 5_u32, backend: bk) }
      expect_raises(ArgumentError, /read-only/) { SIMD.rotate_right(Cases.readonly_view(Slice(UInt32).new(0)), Slice(UInt32).new(0), 5_u32, backend: bk) }
      expect_raises(ArgumentError, /read-only/) { SIMD.shift_right_arithmetic(Cases.readonly_view(Slice(Int32).new(0)), Slice(Int32).new(0), 5_u32, backend: bk) }

      # Variable shift_left / shift_right / shift_right_arithmetic
      expect_raises(ArgumentError, /read-only/) { SIMD.shift_left(Cases.readonly_view(u32), u32, u32, backend: bk) }
      expect_raises(ArgumentError, /read-only/) { SIMD.shift_right(Cases.readonly_view(u32), u32, u32, backend: bk) }
      expect_raises(ArgumentError, /read-only/) { SIMD.shift_right_arithmetic(Cases.readonly_view(i32), i32, u32, backend: bk) }
      expect_raises(ArgumentError, /read-only/) { SIMD.shift_left(Cases.readonly_view(Slice(UInt32).new(0)), Slice(UInt32).new(0), Slice(UInt32).new(0), backend: bk) }
      expect_raises(ArgumentError, /read-only/) { SIMD.shift_right(Cases.readonly_view(Slice(UInt32).new(0)), Slice(UInt32).new(0), Slice(UInt32).new(0), backend: bk) }
      expect_raises(ArgumentError, /read-only/) { SIMD.shift_right_arithmetic(Cases.readonly_view(Slice(Int32).new(0)), Slice(Int32).new(0), Slice(UInt32).new(0), backend: bk) }

      # Packed mask operations
      lanes_u8 = Bytes.new(n, 0xff_u8)
      lanes_u16 = Slice(UInt16).new(n, 0xffff_u16)
      packed_a = Cases.make_packed_mask(n, 0x1111_u32)
      packed_b = Cases.make_packed_mask(n, 0x2222_u32)
      packed_dst = Bytes.new(pbytes, 0_u8)
      ro_packed = Cases.readonly_view(packed_dst)
      empty_ro_u8 = Cases.readonly_view(Bytes.new(0))
      empty_ro_u16 = Cases.readonly_view(Slice(UInt16).new(0))

      expect_raises(ArgumentError, /read-only/) { SIMD.pack_mask(ro_packed, lanes_u8, backend: bk) }
      expect_raises(ArgumentError, /read-only/) { SIMD.unpack_mask(Cases.readonly_view(u8), packed_a, backend: bk) }
      expect_raises(ArgumentError, /read-only/) { SIMD.pack_mask_u16(ro_packed, lanes_u16, backend: bk) }
      expect_raises(ArgumentError, /read-only/) { SIMD.unpack_mask_u16(Cases.readonly_view(u16), packed_a, backend: bk) }
      expect_raises(ArgumentError, /read-only/) { SIMD.mask_and_packed(ro_packed, packed_a, packed_b, n, backend: bk) }
      expect_raises(ArgumentError, /read-only/) { SIMD.mask_or_packed(ro_packed, packed_a, packed_b, n, backend: bk) }
      expect_raises(ArgumentError, /read-only/) { SIMD.mask_xor_packed(ro_packed, packed_a, packed_b, n, backend: bk) }
      expect_raises(ArgumentError, /read-only/) { SIMD.mask_andnot_packed(ro_packed, packed_a, packed_b, n, backend: bk) }
      expect_raises(ArgumentError, /read-only/) { SIMD.mask_not_packed(ro_packed, packed_a, n, backend: bk) }
      expect_raises(ArgumentError, /read-only/) { SIMD.select_mask_packed_u16(Cases.readonly_view(u16), packed_a, u16, u16, backend: bk) }

      expect_raises(ArgumentError, /read-only/) { SIMD.pack_mask(empty_ro_u8, Bytes.new(0), backend: bk) }
      expect_raises(ArgumentError, /read-only/) { SIMD.unpack_mask(empty_ro_u8, Bytes.new(0), backend: bk) }
      expect_raises(ArgumentError, /read-only/) { SIMD.pack_mask_u16(empty_ro_u8, Slice(UInt16).new(0), backend: bk) }
      expect_raises(ArgumentError, /read-only/) { SIMD.unpack_mask_u16(empty_ro_u16, Bytes.new(0), backend: bk) }
      expect_raises(ArgumentError, /read-only/) { SIMD.mask_and_packed(empty_ro_u8, Bytes.new(0), Bytes.new(0), 0, backend: bk) }
      expect_raises(ArgumentError, /read-only/) { SIMD.mask_or_packed(empty_ro_u8, Bytes.new(0), Bytes.new(0), 0, backend: bk) }
      expect_raises(ArgumentError, /read-only/) { SIMD.mask_xor_packed(empty_ro_u8, Bytes.new(0), Bytes.new(0), 0, backend: bk) }
      expect_raises(ArgumentError, /read-only/) { SIMD.mask_andnot_packed(empty_ro_u8, Bytes.new(0), Bytes.new(0), 0, backend: bk) }
      expect_raises(ArgumentError, /read-only/) { SIMD.mask_not_packed(empty_ro_u8, Bytes.new(0), 0, backend: bk) }
      expect_raises(ArgumentError, /read-only/) { SIMD.select_mask_packed_u16(empty_ro_u16, Bytes.new(0), Slice(UInt16).new(0), Slice(UInt16).new(0), backend: bk) }

      # average_ceil / average_floor / abs_diff (UInt8, UInt16)
      {% for op in [:average_ceil, :average_floor, :abs_diff] %}
        expect_raises(ArgumentError, /read-only/) { SIMD.{{op.id}}(Cases.readonly_view(u8), u8, u8, backend: bk) }
        expect_raises(ArgumentError, /read-only/) { SIMD.{{op.id}}(Cases.readonly_view(u16), u16, u16, backend: bk) }
        expect_raises(ArgumentError, /read-only/) { SIMD.{{op.id}}(empty_ro_u8, Bytes.new(0), Bytes.new(0), backend: bk) }
        expect_raises(ArgumentError, /read-only/) { SIMD.{{op.id}}(empty_ro_u16, Slice(UInt16).new(0), Slice(UInt16).new(0), backend: bk) }
      {% end %}

      # abs_bits / sqrt / max_num (Float32, Float64)
      f32 = Slice(Float32).new(n, 4.0_f32)
      f64 = Slice(Float64).new(n, 4.0_f64)
      expect_raises(ArgumentError, /read-only/) { SIMD.abs_bits(Cases.readonly_view(f32), f32, backend: bk) }
      expect_raises(ArgumentError, /read-only/) { SIMD.abs_bits(Cases.readonly_view(f64), f64, backend: bk) }
      expect_raises(ArgumentError, /read-only/) { SIMD.sqrt(Cases.readonly_view(f32), f32, backend: bk) }
      expect_raises(ArgumentError, /read-only/) { SIMD.sqrt(Cases.readonly_view(f64), f64, backend: bk) }
      expect_raises(ArgumentError, /read-only/) { SIMD.max_num(Cases.readonly_view(f32), f32, f32, backend: bk) }
      expect_raises(ArgumentError, /read-only/) { SIMD.max_num(Cases.readonly_view(f64), f64, f64, backend: bk) }
      expect_raises(ArgumentError, /read-only/) { SIMD.abs_bits(Cases.readonly_view(Slice(Float32).new(0)), Slice(Float32).new(0), backend: bk) }
      expect_raises(ArgumentError, /read-only/) { SIMD.sqrt(Cases.readonly_view(Slice(Float64).new(0)), Slice(Float64).new(0), backend: bk) }
      expect_raises(ArgumentError, /read-only/) { SIMD.max_num(Cases.readonly_view(Slice(Float32).new(0)), Slice(Float32).new(0), Slice(Float32).new(0), backend: bk) }

      # UInt16 mul_high / mul_widened / narrow_saturating
      expect_raises(ArgumentError, /read-only/) { SIMD.mul_high(Cases.readonly_view(u16), u16, u16, backend: bk) }
      expect_raises(ArgumentError, /read-only/) { SIMD.mul_widened(Cases.readonly_view(u32), u16, u16, backend: bk) }
      expect_raises(ArgumentError, /read-only/) { SIMD.narrow_saturating(Cases.readonly_view(u8), u16, backend: bk) }
      expect_raises(ArgumentError, /read-only/) { SIMD.mul_high(empty_ro_u16, Slice(UInt16).new(0), Slice(UInt16).new(0), backend: bk) }
      expect_raises(ArgumentError, /read-only/) { SIMD.mul_widened(Cases.readonly_view(Slice(UInt32).new(0)), Slice(UInt16).new(0), Slice(UInt16).new(0), backend: bk) }
      expect_raises(ArgumentError, /read-only/) { SIMD.narrow_saturating(empty_ro_u8, Slice(UInt16).new(0), backend: bk) }

      # 4-slice SIMD.clamp (Int8, UInt16, Int32)
      i8_lo = Slice(Int8).new(n, -10_i8)
      i8_hi = Slice(Int8).new(n, 10_i8)
      i8_val = Slice(Int8).new(n, 5_i8)
      u16_lo = Slice(UInt16).new(n, 1_u16)
      u16_hi = Slice(UInt16).new(n, 100_u16)
      i32_lo = Slice(Int32).new(n, -100_i32)
      i32_hi = Slice(Int32).new(n, 100_i32)
      expect_raises(ArgumentError, /read-only/) { SIMD.clamp(Cases.readonly_view(i8_val), i8_val, i8_lo, i8_hi, backend: bk) }
      expect_raises(ArgumentError, /read-only/) { SIMD.clamp(Cases.readonly_view(u16), u16, u16_lo, u16_hi, backend: bk) }
      expect_raises(ArgumentError, /read-only/) { SIMD.clamp(Cases.readonly_view(i32), i32, i32_lo, i32_hi, backend: bk) }
      expect_raises(ArgumentError, /read-only/) { SIMD.clamp(Cases.readonly_view(Slice(Int32).new(0)), Slice(Int32).new(0), Slice(Int32).new(0), Slice(Int32).new(0), backend: bk) }
    end
  end
end

describe "partial-overlap rejection and exact in-place alias behavior" do
  it "rejects partial overlaps and enforces in-place alias contracts across all supported backends" do
    n = 33
    pbytes = Cases.packed_bytes(n)

    Cases.test_backends.each do |bk|
      # SIMD.mul (Int16, UInt16)
      buf_i16 = Slice(Int16).new(n + 2) { |i| (i * 17 - 100).to_i16 }
      expect_raises(ArgumentError, /overlap/) { SIMD.mul(buf_i16[1, n], buf_i16[0, n], buf_i16[0, n], backend: bk) }
      expected_i16 = Slice(Int16).new(n)
      SIMD::Scalar.mul(expected_i16, buf_i16[0, n], buf_i16[0, n])
      alias_i16 = buf_i16[0, n].dup
      SIMD.mul(alias_i16, alias_i16, alias_i16, backend: bk)
      alias_i16.should eq(expected_i16)

      buf_u16 = Slice(UInt16).new(n + 2) { |i| (i * 29 + 5).to_u16 }
      expect_raises(ArgumentError, /overlap/) { SIMD.mul(buf_u16[1, n], buf_u16[0, n], buf_u16[0, n], backend: bk) }
      expected_u16 = Slice(UInt16).new(n)
      SIMD::Scalar.mul(expected_u16, buf_u16[0, n], buf_u16[0, n])
      alias_u16 = buf_u16[0, n].dup
      SIMD.mul(alias_u16, alias_u16, alias_u16, backend: bk)
      alias_u16.should eq(expected_u16)

      # SIMD.add_saturating / sub_saturating (Int32, UInt32)
      buf_i32 = Slice(Int32).new(n + 2) { |i| i.even? ? (Int32::MAX - 5) : (Int32::MIN + 5) }
      expect_raises(ArgumentError, /overlap/) { SIMD.add_saturating(buf_i32[1, n], buf_i32[0, n], buf_i32[0, n], backend: bk) }
      expect_raises(ArgumentError, /overlap/) { SIMD.sub_saturating(buf_i32[1, n], buf_i32[0, n], buf_i32[0, n], backend: bk) }
      alias_i32 = buf_i32[0, n].dup
      exp_i32 = Slice(Int32).new(n)
      SIMD::Scalar.add_saturating(exp_i32, alias_i32, alias_i32)
      SIMD.add_saturating(alias_i32, alias_i32, alias_i32, backend: bk)
      alias_i32.should eq(exp_i32)

      buf_u32 = Slice(UInt32).new(n + 2) { |i| i.even? ? (UInt32::MAX - 5_u32) : 10_u32 }
      expect_raises(ArgumentError, /overlap/) { SIMD.add_saturating(buf_u32[1, n], buf_u32[0, n], buf_u32[0, n], backend: bk) }
      expect_raises(ArgumentError, /overlap/) { SIMD.sub_saturating(buf_u32[1, n], buf_u32[0, n], buf_u32[0, n], backend: bk) }
      alias_u32 = buf_u32[0, n].dup
      exp_u32 = Slice(UInt32).new(n)
      SIMD::Scalar.sub_saturating(exp_u32, alias_u32, alias_u32)
      SIMD.sub_saturating(alias_u32, alias_u32, alias_u32, backend: bk)
      alias_u32.should eq(exp_u32)

      # SIMD.select_byte_range
      buf_u8 = Bytes.new(n + 2) { |i| (i * 7).to_u8 }
      yes_u8 = Bytes.new(n, 0xAA_u8)
      no_u8 = Bytes.new(n, 0x55_u8)
      expect_raises(ArgumentError, /overlap/) { SIMD.select_byte_range(buf_u8[1, n], buf_u8[0, n], 10_u8, 80_u8, yes_u8, no_u8, backend: bk) }
      alias_u8 = buf_u8[0, n].dup
      exp_u8 = Bytes.new(n)
      exp_idx = SIMD::Scalar.select_byte_range(exp_u8, alias_u8, 10_u8, 80_u8, yes_u8, no_u8)
      act_idx = SIMD.select_byte_range(alias_u8, alias_u8, 10_u8, 80_u8, yes_u8, no_u8, backend: bk)
      act_idx.should eq(exp_idx)
      alias_u8.should eq(exp_u8)

      # rotate_left / rotate_right / uniform shift_right_arithmetic
      expect_raises(ArgumentError, /overlap/) { SIMD.rotate_left(buf_u32[1, n], buf_u32[0, n], 7_u32, backend: bk) }
      expect_raises(ArgumentError, /overlap/) { SIMD.rotate_right(buf_u32[1, n], buf_u32[0, n], 7_u32, backend: bk) }
      expect_raises(ArgumentError, /overlap/) { SIMD.shift_right_arithmetic(buf_i32[1, n], buf_i32[0, n], 7_u32, backend: bk) }

      rot_alias = buf_u32[0, n].dup
      SIMD::Scalar.rotate_left(exp_u32, rot_alias, 7_u32)
      SIMD.rotate_left(rot_alias, rot_alias, 7_u32, backend: bk)
      rot_alias.should eq(exp_u32)

      # Variable shifts
      counts_u32 = Slice(UInt32).new(n) { |i| (i % 35).to_u32 }
      expect_raises(ArgumentError, /overlap/) { SIMD.shift_left(buf_u32[1, n], buf_u32[0, n], counts_u32, backend: bk) }
      expect_raises(ArgumentError, /overlap/) { SIMD.shift_right(buf_u32[1, n], buf_u32[0, n], counts_u32, backend: bk) }
      expect_raises(ArgumentError, /overlap/) { SIMD.shift_right_arithmetic(buf_i32[1, n], buf_i32[0, n], counts_u32, backend: bk) }
      expect_raises(ArgumentError, /overlap/) { SIMD.shift_left(buf_u32[1, n], counts_u32, buf_u32[0, n], backend: bk) }

      vsh_alias = buf_u32[0, n].dup
      SIMD::Scalar.shift_right(exp_u32, vsh_alias, counts_u32)
      SIMD.shift_right(vsh_alias, vsh_alias, counts_u32, backend: bk)
      vsh_alias.should eq(exp_u32)

      # Packed masks (exact overlap forbidden for shape-mismatched ops; allowed for same-shape mask_*_packed)
      packed_ok = Cases.make_packed_mask(n, 0x3333_u32)

      pack_buf = Bytes.new(n + 4, 0xff_u8)
      expect_raises(ArgumentError, /overlap/) { SIMD.pack_mask(pack_buf[0, pbytes], pack_buf[0, n], backend: bk) }
      unpack_buf = Bytes.new(n + 4, 0_u8)
      unpack_buf[0, pbytes].copy_from(packed_ok)
      expect_raises(ArgumentError, /overlap/) { SIMD.unpack_mask(unpack_buf[0, n], unpack_buf[0, pbytes], backend: bk) }

      u16_pack_backing = Bytes.new((n + 2) * 2, 0_u8)
      u16_lanes_view = Cases.unaligned_view(UInt16, u16_pack_backing, 0, n)
      Cases.fill_u16_lanes(u16_lanes_view, 0x1234_u32)
      expect_raises(ArgumentError, /overlap/) { SIMD.pack_mask_u16(u16_pack_backing[0, pbytes], u16_lanes_view, backend: bk) }
      u16_pack_backing[0, pbytes].copy_from(packed_ok)
      expect_raises(ArgumentError, /overlap/) { SIMD.unpack_mask_u16(u16_lanes_view, u16_pack_backing[0, pbytes], backend: bk) }
      expect_raises(ArgumentError, /overlap/) { SIMD.select_mask_packed_u16(u16_lanes_view, u16_pack_backing[0, pbytes], buf_u16[0, n], buf_u16[0, n], backend: bk) }
      expect_raises(ArgumentError, /overlap/) { SIMD.select_mask_packed_u16(buf_u16[1, n], packed_ok, buf_u16[0, n], buf_u16[0, n], backend: bk) }

      pb_overlap = Bytes.new(pbytes + 2, 0_u8)
      pb_overlap[0, pbytes].copy_from(packed_ok)
      expect_raises(ArgumentError, /overlap/) { SIMD.mask_and_packed(pb_overlap[1, pbytes], pb_overlap[0, pbytes], packed_ok, n, backend: bk) }
      expect_raises(ArgumentError, /overlap/) { SIMD.mask_or_packed(pb_overlap[1, pbytes], pb_overlap[0, pbytes], packed_ok, n, backend: bk) }
      expect_raises(ArgumentError, /overlap/) { SIMD.mask_xor_packed(pb_overlap[1, pbytes], pb_overlap[0, pbytes], packed_ok, n, backend: bk) }
      expect_raises(ArgumentError, /overlap/) { SIMD.mask_andnot_packed(pb_overlap[1, pbytes], pb_overlap[0, pbytes], packed_ok, n, backend: bk) }
      expect_raises(ArgumentError, /overlap/) { SIMD.mask_not_packed(pb_overlap[1, pbytes], pb_overlap[0, pbytes], n, backend: bk) }

      # Exact in-place alias for mask_not_packed is allowed
      not_alias = packed_ok.dup
      exp_not = Bytes.new(pbytes)
      SIMD.mask_not_packed(exp_not, packed_ok, n, backend: SIMD::Backend::Scalar)
      SIMD.mask_not_packed(not_alias, not_alias, n, backend: bk)
      not_alias.should eq(exp_not)

      # average_ceil / average_floor / abs_diff
      {% for op in [:average_ceil, :average_floor, :abs_diff] %}
        expect_raises(ArgumentError, /overlap/) { SIMD.{{op.id}}(buf_u8[1, n], buf_u8[0, n], buf_u8[0, n], backend: bk) }
        expect_raises(ArgumentError, /overlap/) { SIMD.{{op.id}}(buf_u16[1, n], buf_u16[0, n], buf_u16[0, n], backend: bk) }
      {% end %}

      # abs_bits / sqrt / max_num
      buf_f32 = Slice(Float32).new(n + 2) { |i| (i + 1).to_f32 }
      buf_f64 = Slice(Float64).new(n + 2) { |i| (i + 1).to_f64 }
      expect_raises(ArgumentError, /overlap/) { SIMD.abs_bits(buf_f32[1, n], buf_f32[0, n], backend: bk) }
      expect_raises(ArgumentError, /overlap/) { SIMD.sqrt(buf_f32[1, n], buf_f32[0, n], backend: bk) }
      expect_raises(ArgumentError, /overlap/) { SIMD.max_num(buf_f32[1, n], buf_f32[0, n], buf_f32[0, n], backend: bk) }
      expect_raises(ArgumentError, /overlap/) { SIMD.abs_bits(buf_f64[1, n], buf_f64[0, n], backend: bk) }
      expect_raises(ArgumentError, /overlap/) { SIMD.sqrt(buf_f64[1, n], buf_f64[0, n], backend: bk) }
      expect_raises(ArgumentError, /overlap/) { SIMD.max_num(buf_f64[1, n], buf_f64[0, n], buf_f64[0, n], backend: bk) }

      # UInt16 mul_high / mul_widened / narrow_saturating
      expect_raises(ArgumentError, /overlap/) { SIMD.mul_high(buf_u16[1, n], buf_u16[0, n], buf_u16[0, n], backend: bk) }
      wide_backing = Bytes.new(n * 4)
      wide_u32 = Cases.unaligned_view(UInt32, wide_backing, 0, n)
      narrow_u16 = Cases.unaligned_view(UInt16, wide_backing, 0, n)
      expect_raises(ArgumentError, /overlap/) { SIMD.mul_widened(wide_u32, narrow_u16, buf_u16[0, n], backend: bk) }
      expect_raises(ArgumentError, /overlap/) { SIMD.narrow_saturating(wide_backing[0, n], narrow_u16, backend: bk) }

      # 4-slice SIMD.clamp
      lo_i32 = Slice(Int32).new(n, -1000)
      hi_i32 = Slice(Int32).new(n, 1000)
      expect_raises(ArgumentError, /overlap/) { SIMD.clamp(buf_i32[1, n], buf_i32[0, n], lo_i32, hi_i32, backend: bk) }
      clamp_alias = buf_i32[0, n].dup
      SIMD::Scalar.clamp(exp_i32, clamp_alias, lo_i32, hi_i32)
      SIMD.clamp(clamp_alias, clamp_alias, lo_i32, hi_i32, backend: bk)
      clamp_alias.should eq(exp_i32)
    end
  end
end

describe "unaligned offsets (+1, +3, +7 bytes and element offsets) & Auto threshold sweep (0..131)" do
  it "matches Scalar for Int16/UInt16 mul, Int32/UInt32 saturating add/sub, and UInt16 mul_high/mul_widened/narrow_saturating" do
    backends = Cases.test_backends
    byte_offsets = [1, 3, 7]

    (0..131).each do |n|
      # Auto threshold sweep across every length 0..131 + unaligned byte offsets on key boundary lengths
      offsets = (n <= 17 || n == 31 || n == 32 || n == 33 || n == 63 || n == 64 || n == 65 || n == 128 || n == 131) ? byte_offsets : [1]

      offsets.each do |off|
        d_i16_raw = Bytes.new(n * 2 + 16)
        a_i16 = Slice(Int16).new(n)
        b_i16 = Slice(Int16).new(n)
        d_i16 = Cases.unaligned_view(Int16, d_i16_raw, off + 2, n)
        n.times do |i|
          a_i16[i] = ((i * 317 - 1000) & 0xffff).to_i16!
          b_i16[i] = ((i * 521 + 33) & 0xffff).to_i16!
        end
        exp_i16 = Slice(Int16).new(n)
        SIMD::Scalar.mul(exp_i16, a_i16, b_i16)

        d_u16_raw = Bytes.new(n * 2 + 16)
        w_u32_raw = Bytes.new(n * 4 + 16)
        n_u8_raw = Bytes.new(n + 16)
        a_u16 = Slice(UInt16).new(n)
        b_u16 = Slice(UInt16).new(n)
        d_u16 = Cases.unaligned_view(UInt16, d_u16_raw, off + 2, n)
        w_u32 = Cases.unaligned_view(UInt32, w_u32_raw, off, n)
        n_u8 = n_u8_raw[off, n]
        n.times do |i|
          a_u16[i] = ((i * 4099 + 1) & 0xffff).to_u16
          b_u16[i] = ((i * 2503 + 65500) & 0xffff).to_u16
        end
        exp_u16_mul = Slice(UInt16).new(n)
        exp_u16_hi = Slice(UInt16).new(n)
        exp_u32_wide = Slice(UInt32).new(n)
        exp_u8_nar = Bytes.new(n)
        SIMD::Scalar.mul(exp_u16_mul, a_u16, b_u16)
        SIMD::Scalar.mul_high(exp_u16_hi, a_u16, b_u16)
        SIMD::Scalar.mul_widened(exp_u32_wide, a_u16, b_u16)
        SIMD::Scalar.narrow_saturating(exp_u8_nar, a_u16)

        d_i32_raw = Bytes.new(n * 4 + 16)
        a_i32 = Slice(Int32).new(n)
        b_i32 = Slice(Int32).new(n)
        d_i32 = Cases.unaligned_view(Int32, d_i32_raw, off + 2, n)
        i32_vals = [Int32::MIN, Int32::MAX, -1_000_000_000, 1_000_000_000, -1, 0, 1]
        n.times do |i|
          a_i32[i] = i32_vals[i % i32_vals.size]
          b_i32[i] = i32_vals[(i * 3 + 2) % i32_vals.size]
        end
        exp_i32_add = Slice(Int32).new(n)
        exp_i32_sub = Slice(Int32).new(n)
        SIMD::Scalar.add_saturating(exp_i32_add, a_i32, b_i32)
        SIMD::Scalar.sub_saturating(exp_i32_sub, a_i32, b_i32)

        d_u32_raw = Bytes.new(n * 4 + 16)
        a_u32 = Slice(UInt32).new(n)
        b_u32 = Slice(UInt32).new(n)
        d_u32 = Cases.unaligned_view(UInt32, d_u32_raw, off + 2, n)
        u32_vals = [0_u32, 1_u32, 0x7fff_ffff_u32, 0x8000_0000_u32, UInt32::MAX &- 10_u32, UInt32::MAX]
        n.times do |i|
          a_u32[i] = u32_vals[i % u32_vals.size]
          b_u32[i] = u32_vals[(i * 5 + 1) % u32_vals.size]
        end
        exp_u32_add = Slice(UInt32).new(n)
        exp_u32_sub = Slice(UInt32).new(n)
        SIMD::Scalar.add_saturating(exp_u32_add, a_u32, b_u32)
        SIMD::Scalar.sub_saturating(exp_u32_sub, a_u32, b_u32)

        a_i16 = Cases.offset_copy(a_i16, off)
        b_i16 = Cases.offset_copy(b_i16, off + 1)
        a_u16 = Cases.offset_copy(a_u16, off)
        b_u16 = Cases.offset_copy(b_u16, off + 1)
        a_i32 = Cases.offset_copy(a_i32, off)
        b_i32 = Cases.offset_copy(b_i32, off + 1)
        a_u32 = Cases.offset_copy(a_u32, off)
        b_u32 = Cases.offset_copy(b_u32, off + 1)

        backends.each do |bk|
          SIMD.mul(d_i16, a_i16, b_i16, backend: bk)
          d_i16.to_unsafe_bytes.should eq(exp_i16.to_unsafe_bytes)

          SIMD.mul(d_u16, a_u16, b_u16, backend: bk)
          d_u16.to_unsafe_bytes.should eq(exp_u16_mul.to_unsafe_bytes)

          SIMD.mul_high(d_u16, a_u16, b_u16, backend: bk)
          d_u16.to_unsafe_bytes.should eq(exp_u16_hi.to_unsafe_bytes)

          SIMD.mul_widened(w_u32, a_u16, b_u16, backend: bk)
          w_u32.to_unsafe_bytes.should eq(exp_u32_wide.to_unsafe_bytes)

          SIMD.narrow_saturating(n_u8, a_u16, backend: bk)
          n_u8.should eq(exp_u8_nar)

          SIMD.add_saturating(d_i32, a_i32, b_i32, backend: bk)
          d_i32.to_unsafe_bytes.should eq(exp_i32_add.to_unsafe_bytes)
          SIMD.sub_saturating(d_i32, a_i32, b_i32, backend: bk)
          d_i32.to_unsafe_bytes.should eq(exp_i32_sub.to_unsafe_bytes)

          SIMD.add_saturating(d_u32, a_u32, b_u32, backend: bk)
          d_u32.to_unsafe_bytes.should eq(exp_u32_add.to_unsafe_bytes)
          SIMD.sub_saturating(d_u32, a_u32, b_u32, backend: bk)
          d_u32.to_unsafe_bytes.should eq(exp_u32_sub.to_unsafe_bytes)
        end
      end
    end
  end

  it "matches Scalar for select_byte_range, rotate_left/right, shift_right_arithmetic, and variable shifts across 0..131" do
    backends = Cases.test_backends
    rot_counts = [0_u32, 1_u32, 13_u32, 31_u32, 32_u32, 33_u32]
    sar_counts = [0_u32, 1_u32, 15_u32, 31_u32, 32_u32, 64_u32]
    var_count_pool = [0_u32, 1_u32, 7_u32, 15_u32, 31_u32, 32_u32, 99_u32]

    (0..131).each do |n|
      off = [1, 3, 7][n % 3]

      # select_byte_range
      in_raw = Bytes.new(n + 16) { |i| ((i * 37 + 11) & 0xff).to_u8 }
      yes_raw = Bytes.new(n + 16) { |i| ((i * 13 + 3) & 0xff).to_u8 }
      no_raw = Bytes.new(n + 16) { |i| ((i * 29 + 7) & 0xff).to_u8 }
      dst_raw = Bytes.new(n + 16, 0_u8)
      in_u8 = in_raw[off, n]
      yes_u8 = yes_raw[off + 1, n]
      no_u8 = no_raw[off + 2, n]
      dst_u8 = dst_raw[off + 3, n]
      exp_u8 = Bytes.new(n)
      exp_first = SIMD::Scalar.select_byte_range(exp_u8, in_u8, 0x30_u8, 0x7A_u8, yes_u8, no_u8)

      # rotate_left / rotate_right / shift_right_arithmetic / variable shifts
      u32_dst_raw = Bytes.new(n * 4 + 16)
      i32_dst_raw = Bytes.new(n * 4 + 16)

      u32_in = Slice(UInt32).new(n)
      u32_dst = Cases.unaligned_view(UInt32, u32_dst_raw, off + 1, n)
      u32_cnt = Slice(UInt32).new(n)
      i32_in = Slice(Int32).new(n)
      i32_dst = Cases.unaligned_view(Int32, i32_dst_raw, off + 1, n)

      n.times do |i|
        u32_in[i] = (i.to_u32 &* 2654435761_u32) ^ 0xA5A5_5A5A_u32
        u32_cnt[i] = var_count_pool[i % var_count_pool.size]
        i32_in[i] = i.even? ? (Int32::MIN &+ (i * 12345)) : (Int32::MAX &- (i * 12345))
      end

      exp_vshl = Slice(UInt32).new(n)
      exp_vshr = Slice(UInt32).new(n)
      exp_vsar = Slice(Int32).new(n)
      SIMD::Scalar.shift_left(exp_vshl, u32_in, u32_cnt)
      SIMD::Scalar.shift_right(exp_vshr, u32_in, u32_cnt)
      SIMD::Scalar.shift_right_arithmetic(exp_vsar, i32_in, u32_cnt)

      rc = rot_counts[n % rot_counts.size]
      sc = sar_counts[n % sar_counts.size]
      exp_rol = Slice(UInt32).new(n)
      exp_ror = Slice(UInt32).new(n)
      exp_sar = Slice(Int32).new(n)
      SIMD::Scalar.rotate_left(exp_rol, u32_in, rc)
      SIMD::Scalar.rotate_right(exp_ror, u32_in, rc)
      SIMD::Scalar.shift_right_arithmetic(exp_sar, i32_in, sc)

      u32_in = Cases.offset_copy(u32_in, off)
      u32_cnt = Cases.offset_copy(u32_cnt, off + 2)
      i32_in = Cases.offset_copy(i32_in, off)

      backends.each do |bk|
        act_first = SIMD.select_byte_range(dst_u8, in_u8, 0x30_u8, 0x7A_u8, yes_u8, no_u8, backend: bk)
        act_first.should eq(exp_first)
        dst_u8.should eq(exp_u8)

        SIMD.rotate_left(u32_dst, u32_in, rc, backend: bk)
        u32_dst.to_unsafe_bytes.should eq(exp_rol.to_unsafe_bytes)

        SIMD.rotate_right(u32_dst, u32_in, rc, backend: bk)
        u32_dst.to_unsafe_bytes.should eq(exp_ror.to_unsafe_bytes)

        SIMD.shift_right_arithmetic(i32_dst, i32_in, sc, backend: bk)
        i32_dst.to_unsafe_bytes.should eq(exp_sar.to_unsafe_bytes)

        SIMD.shift_left(u32_dst, u32_in, u32_cnt, backend: bk)
        u32_dst.to_unsafe_bytes.should eq(exp_vshl.to_unsafe_bytes)

        SIMD.shift_right(u32_dst, u32_in, u32_cnt, backend: bk)
        u32_dst.to_unsafe_bytes.should eq(exp_vshr.to_unsafe_bytes)

        SIMD.shift_right_arithmetic(i32_dst, i32_in, u32_cnt, backend: bk)
        i32_dst.to_unsafe_bytes.should eq(exp_vsar.to_unsafe_bytes)
      end
    end

    # Also sweep all rotate/sar edge counts at Auto short (17) and long (80) lengths
    [17, 80].each do |n|
      u32_in = Slice(UInt32).new(n) { |i| (i.to_u32 &* 0x9E37_79B9_u32) ^ 0x8000_0001_u32 }
      i32_in = Slice(Int32).new(n) { |i| i.even? ? Int32::MIN : -1 }
      u32_dst = Slice(UInt32).new(n)
      i32_dst = Slice(Int32).new(n)
      exp_u32 = Slice(UInt32).new(n)
      exp_i32 = Slice(Int32).new(n)

      rot_counts.each do |c|
        SIMD::Scalar.rotate_left(exp_u32, u32_in, c)
        backends.each do |bk|
          SIMD.rotate_left(u32_dst, u32_in, c, backend: bk)
          u32_dst.should eq(exp_u32)
        end

        SIMD::Scalar.rotate_right(exp_u32, u32_in, c)
        backends.each do |bk|
          SIMD.rotate_right(u32_dst, u32_in, c, backend: bk)
          u32_dst.should eq(exp_u32)
        end
      end

      sar_counts.each do |c|
        SIMD::Scalar.shift_right_arithmetic(exp_i32, i32_in, c)
        backends.each do |bk|
          SIMD.shift_right_arithmetic(i32_dst, i32_in, c, backend: bk)
          i32_dst.should eq(exp_i32)
        end
      end
    end
  end

  it "matches Scalar for pack_mask_u16/unpack_mask_u16/select_mask_packed_u16, integer helpers, float extensions/max_num, and 4-slice clamp across 0..131" do
    backends = Cases.test_backends
    f32_edges = [-0.0_f32, 0.0_f32, -1.5_f32, 0.25_f32, 4.0_f32, Float32::INFINITY, -Float32::INFINITY, Float32::NAN, 1.0e-40_f32]
    f64_edges = [-0.0_f64, 0.0_f64, -1.5_f64, 0.25_f64, 4.0_f64, Float64::INFINITY, -Float64::INFINITY, Float64::NAN, 1.0e-310_f64]

    (0..131).each do |n|
      off = [1, 3, 7][n % 3]
      pbytes = Cases.packed_bytes(n)

      # pack_mask_u16 / unpack_mask_u16 / select_mask_packed_u16
      dst_u16_raw = Bytes.new(n * 2 + 16)
      packed_raw = Bytes.new(pbytes + 16)

      lanes_u16 = Slice(UInt16).new(n)
      yes_u16 = Slice(UInt16).new(n)
      no_u16 = Slice(UInt16).new(n)
      dst_u16 = Cases.unaligned_view(UInt16, dst_u16_raw, off + 3, n)
      packed_dst = packed_raw[off, pbytes]

      Cases.fill_u16_lanes(lanes_u16, (n * 97 + 13).to_u32)
      n.times do |i|
        yes_u16[i] = ((i * 503 + 11) & 0xffff).to_u16
        no_u16[i] = ((i * 701 + 29) & 0xffff).to_u16
      end

      exp_packed = Bytes.new(pbytes)
      exp_unpacked = Slice(UInt16).new(n)
      exp_selected = Slice(UInt16).new(n)
      SIMD::Scalar.pack_mask_u16(exp_packed, lanes_u16)
      SIMD::Scalar.unpack_mask_u16(exp_unpacked, exp_packed)
      SIMD::Scalar.select_mask_packed_u16(exp_selected, exp_packed, yes_u16, no_u16)

      # average_ceil / average_floor / abs_diff (UInt8, UInt16)
      u8_a_raw = Bytes.new(n + 16) { |i| ((i * 53 + 7) & 0xff).to_u8 }
      u8_b_raw = Bytes.new(n + 16) { |i| ((i * 97 + 200) & 0xff).to_u8 }
      u8_d_raw = Bytes.new(n + 16)
      u8_a = u8_a_raw[off, n]
      u8_b = u8_b_raw[off + 1, n]
      u8_d = u8_d_raw[off + 2, n]
      exp_u8_ceil = Bytes.new(n)
      exp_u8_floor = Bytes.new(n)
      exp_u8_absd = Bytes.new(n)
      SIMD::Scalar.average_ceil(exp_u8_ceil, u8_a, u8_b)
      SIMD::Scalar.average_floor(exp_u8_floor, u8_a, u8_b)
      SIMD::Scalar.abs_diff(exp_u8_absd, u8_a, u8_b)

      exp_u16_ceil = Slice(UInt16).new(n)
      exp_u16_floor = Slice(UInt16).new(n)
      exp_u16_absd = Slice(UInt16).new(n)
      SIMD::Scalar.average_ceil(exp_u16_ceil, yes_u16, no_u16)
      SIMD::Scalar.average_floor(exp_u16_floor, yes_u16, no_u16)
      SIMD::Scalar.abs_diff(exp_u16_absd, yes_u16, no_u16)

      # abs_bits / sqrt / max_num (Float32, Float64)
      f32_d_raw = Bytes.new(n * 4 + 16)
      f32_a = Slice(Float32).new(n)
      f32_b = Slice(Float32).new(n)
      f32_d = Cases.unaligned_view(Float32, f32_d_raw, off + 2, n)
      n.times do |i|
        f32_a[i] = f32_edges[i % f32_edges.size]
        f32_b[i] = f32_edges[(i * 2 + 1) % f32_edges.size]
      end
      exp_f32_abs = Slice(Float32).new(n)
      exp_f32_sqrt = Slice(Float32).new(n)
      exp_f32_max = Slice(Float32).new(n)
      SIMD::Scalar.abs_bits(exp_f32_abs, f32_a)
      SIMD::Scalar.sqrt(exp_f32_sqrt, f32_a)
      SIMD::Scalar.max_num(exp_f32_max, f32_a, f32_b)

      f64_d_raw = Bytes.new(n * 8 + 16)
      f64_a = Slice(Float64).new(n)
      f64_b = Slice(Float64).new(n)
      f64_d = Cases.unaligned_view(Float64, f64_d_raw, off + 2, n)
      n.times do |i|
        f64_a[i] = f64_edges[i % f64_edges.size]
        f64_b[i] = f64_edges[(i * 2 + 1) % f64_edges.size]
      end
      exp_f64_abs = Slice(Float64).new(n)
      exp_f64_sqrt = Slice(Float64).new(n)
      exp_f64_max = Slice(Float64).new(n)
      SIMD::Scalar.abs_bits(exp_f64_abs, f64_a)
      SIMD::Scalar.sqrt(exp_f64_sqrt, f64_a)
      SIMD::Scalar.max_num(exp_f64_max, f64_a, f64_b)

      # 4-slice SIMD.clamp (each slice at a different unaligned byte offset, off to off + 3)
      c_dst_raw = Bytes.new(n * 4 + 16)
      c_val = Slice(Int32).new(n)
      c_lo = Slice(Int32).new(n)
      c_hi = Slice(Int32).new(n)
      c_dst = Cases.unaligned_view(Int32, c_dst_raw, off + 3, n)
      n.times do |i|
        lo = (i * 19 - 500)
        hi = lo + (i % 40)
        c_lo[i] = lo
        c_hi[i] = hi
        c_val[i] = case i % 3
                   when 0 then lo - 100
                   when 1 then lo + (i % 20)
                   else        hi + 100
                   end
      end
      exp_clamp = Slice(Int32).new(n)
      SIMD::Scalar.clamp(exp_clamp, c_val, c_lo, c_hi)

      lanes_u16 = Cases.offset_copy(lanes_u16, off)
      yes_u16 = Cases.offset_copy(yes_u16, off + 1)
      no_u16 = Cases.offset_copy(no_u16, off + 2)
      f32_a = Cases.offset_copy(f32_a, off)
      f32_b = Cases.offset_copy(f32_b, off + 1)
      f64_a = Cases.offset_copy(f64_a, off)
      f64_b = Cases.offset_copy(f64_b, off + 1)
      c_val = Cases.offset_copy(c_val, off)
      c_lo = Cases.offset_copy(c_lo, off + 1)
      c_hi = Cases.offset_copy(c_hi, off + 2)

      backends.each do |bk|
        SIMD.pack_mask_u16(packed_dst, lanes_u16, backend: bk)
        packed_dst.should eq(exp_packed)

        SIMD.unpack_mask_u16(dst_u16, exp_packed, backend: bk)
        dst_u16.to_unsafe_bytes.should eq(exp_unpacked.to_unsafe_bytes)

        SIMD.select_mask_packed_u16(dst_u16, exp_packed, yes_u16, no_u16, backend: bk)
        dst_u16.to_unsafe_bytes.should eq(exp_selected.to_unsafe_bytes)

        SIMD.average_ceil(u8_d, u8_a, u8_b, backend: bk)
        u8_d.should eq(exp_u8_ceil)
        SIMD.average_floor(u8_d, u8_a, u8_b, backend: bk)
        u8_d.should eq(exp_u8_floor)
        SIMD.abs_diff(u8_d, u8_a, u8_b, backend: bk)
        u8_d.should eq(exp_u8_absd)

        SIMD.average_ceil(dst_u16, yes_u16, no_u16, backend: bk)
        dst_u16.to_unsafe_bytes.should eq(exp_u16_ceil.to_unsafe_bytes)
        SIMD.average_floor(dst_u16, yes_u16, no_u16, backend: bk)
        dst_u16.to_unsafe_bytes.should eq(exp_u16_floor.to_unsafe_bytes)
        SIMD.abs_diff(dst_u16, yes_u16, no_u16, backend: bk)
        dst_u16.to_unsafe_bytes.should eq(exp_u16_absd.to_unsafe_bytes)

        SIMD.abs_bits(f32_d, f32_a, backend: bk)
        ::Elementwise::Comparison.same_slice?(:abs_bits, f32_d, exp_f32_abs).should be_true
        SIMD.sqrt(f32_d, f32_a, backend: bk)
        ::Elementwise::Comparison.same_slice?(:sqrt, f32_d, exp_f32_sqrt).should be_true
        SIMD.max_num(f32_d, f32_a, f32_b, backend: bk)
        ::Elementwise::Comparison.same_slice?(:max_num, f32_d, exp_f32_max).should be_true

        SIMD.abs_bits(f64_d, f64_a, backend: bk)
        ::Elementwise::Comparison.same_slice?(:abs_bits, f64_d, exp_f64_abs).should be_true
        SIMD.sqrt(f64_d, f64_a, backend: bk)
        ::Elementwise::Comparison.same_slice?(:sqrt, f64_d, exp_f64_sqrt).should be_true
        SIMD.max_num(f64_d, f64_a, f64_b, backend: bk)
        ::Elementwise::Comparison.same_slice?(:max_num, f64_d, exp_f64_max).should be_true

        SIMD.clamp(c_dst, c_val, c_lo, c_hi, backend: bk)
        c_dst.to_unsafe_bytes.should eq(exp_clamp.to_unsafe_bytes)
      end
    end
  end
end
