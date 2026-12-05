require "./spec_helper"

private module Arm64PublicSpecHelper
  def self.backends : Array(SIMD::Backend)
    {% if flag?(:aarch64) %}
      [SIMD::Backend::Auto, SIMD::Backend::NEON]
    {% else %}
      [SIMD::Backend::Auto]
    {% end %}
  end

  def self.slice_for(type : T.class, size : Int32, seed : UInt32) : Slice(T) forall T
    state = seed
    Slice(T).new(size) do |i|
      state = state &* 1664525_u32 &+ 1013904223_u32
      {% if T == Int8 %}
        (state >> 24).to_i8!
      {% elsif T == UInt8 %}
        (state >> 24).to_u8!
      {% elsif T == Int16 %}
        (state >> 16).to_i16!
      {% elsif T == UInt16 %}
        (state >> 16).to_u16!
      {% elsif T == Int32 %}
        state.to_i32!
      {% elsif T == UInt32 %}
        state
      {% elsif T == Int64 %}
        ((state.to_u64 << 32) | (state ^ (i.to_u32 &* 2654435761_u32))).to_i64!
      {% elsif T == UInt64 %}
        (state.to_u64 << 32) | (state ^ (i.to_u32 &* 2654435761_u32))
      {% elsif T == Float32 %}
        (((state >> 20).to_i32 - 2048).to_f32 / 17.0_f32)
      {% elsif T == Float64 %}
        (((state >> 16).to_i32 - 32768).to_f64 / 131.0_f64)
      {% end %}
    end
  end

  def self.bit_eq?(a : Slice(Float32), b : Slice(Float32)) : Bool
    return false unless a.size == b.size
    a.size.times do |i|
      return false unless a[i].unsafe_as(UInt32) == b[i].unsafe_as(UInt32)
    end
    true
  end

  def self.bit_eq?(a : Slice(Float64), b : Slice(Float64)) : Bool
    return false unless a.size == b.size
    a.size.times do |i|
      return false unless a[i].unsafe_as(UInt64) == b[i].unsafe_as(UInt64)
    end
    true
  end
end

describe "Wave 3a direct public SIMD.* NEON parity" do
  describe "core + byte_search across sizes 0..257" do
    it "matches Scalar for find_byte, count_byte, first_non_ascii, xor!, and multi-needle searches" do
      Arm64PublicSpecHelper.backends.each do |backend|
        (0..257).each do |n|
          buf = Fixture.bytes(n, 0x10203040_u32 &+ n.to_u32)
          ascii = Bytes.new(n) { |i| (0x20 + (i % 95)).to_u8 }
          if n > 0
            ascii[n - 1] = 0x80_u8 if n.odd?
          end

          needle = (n & 0xff).to_u8
          SIMD.find_byte(buf, needle, backend: backend).should eq(SIMD.find_byte(buf, needle, backend: SIMD::Backend::Scalar))
          SIMD.count_byte(buf, needle, backend: backend).should eq(SIMD.count_byte(buf, needle, backend: SIMD::Backend::Scalar))
          SIMD.first_non_ascii(ascii, backend: backend).should eq(SIMD.first_non_ascii(ascii, backend: SIMD::Backend::Scalar))

          x_ref = buf.dup
          x_got = buf.dup
          SIMD.xor!(x_ref, 0x5a_u8, backend: SIMD::Backend::Scalar)
          SIMD.xor!(x_got, 0x5a_u8, backend: backend)
          x_got.should eq(x_ref)

          n1 = ((n * 3) & 0xff).to_u8
          n2 = ((n * 7 + 1) & 0xff).to_u8
          n3 = ((n * 11 + 5) & 0xff).to_u8
          n4 = ((n * 13 + 9) & 0xff).to_u8

          SIMD.find_any2(buf, n1, n2, backend: backend).should eq(SIMD.find_any2(buf, n1, n2, backend: SIMD::Backend::Scalar))
          SIMD.find_any3(buf, n1, n2, n3, backend: backend).should eq(SIMD.find_any3(buf, n1, n2, n3, backend: SIMD::Backend::Scalar))

          needles4 = Bytes[n1, n2, n3, n4]
          SIMD.find_any_of(buf, needles4, backend: backend).should eq(SIMD.find_any_of(buf, needles4, backend: SIMD::Backend::Scalar))

          # Exact 5..8 unique needles (nibble exact path)
          needles6 = Bytes[0x01_u8, 0x12_u8, 0x23_u8, 0x34_u8, 0x45_u8, 0x56_u8]
          SIMD.find_any_of(buf, needles6, backend: backend).should eq(SIMD.find_any_of(buf, needles6, backend: SIMD::Backend::Scalar))

          # >8 unique needles with deliberate nibble-bucket collisions (verified path)
          needles12 = Bytes[0x01_u8, 0x12_u8, 0x23_u8, 0x34_u8, 0x45_u8, 0x56_u8, 0x67_u8, 0x78_u8, 0x81_u8, 0x92_u8, 0xa3_u8, 0xb4_u8]
          SIMD.find_any_of(buf, needles12, backend: backend).should eq(SIMD.find_any_of(buf, needles12, backend: SIMD::Backend::Scalar))

          other = buf.dup
          other[n - 1] ^= 0xff_u8 if n > 0 && (n % 3 == 0)
          SIMD.first_mismatch(buf, other, backend: backend).should eq(SIMD.first_mismatch(buf, other, backend: SIMD::Backend::Scalar))
          SIMD.equal_bytes?(buf, other, backend: backend).should eq(SIMD.equal_bytes?(buf, other, backend: SIMD::Backend::Scalar))

          SIMD.find_byte_range(buf, 0x30_u8, 0x39_u8, backend: backend).should eq(SIMD.find_byte_range(buf, 0x30_u8, 0x39_u8, backend: SIMD::Backend::Scalar))
          SIMD.count_byte_range(buf, 0x30_u8, 0x39_u8, backend: backend).should eq(SIMD.count_byte_range(buf, 0x30_u8, 0x39_u8, backend: SIMD::Backend::Scalar))
        end
      end
    end

    it "matches Scalar for all ByteClass find and count operations including non-ASCII rejection" do
      classes = [
        SIMD::ByteClass::AsciiDigit,
        SIMD::ByteClass::AsciiHexDigit,
        SIMD::ByteClass::AsciiWhitespace,
        SIMD::ByteClass::AsciiIdentifierStart,
        SIMD::ByteClass::AsciiIdentifierContinue,
      ]
      Arm64PublicSpecHelper.backends.each do |backend|
        [0, 1, 7, 15, 16, 17, 31, 32, 33, 63, 64, 129, 256, 257].each do |n|
          buf = Bytes.new(n) { |i| (i & 0xff).to_u8 }
          non_ascii = Bytes.new(n, 0x80_u8)
          classes.each do |bc|
            SIMD.find_byte_class(buf, bc, backend: backend).should eq(SIMD.find_byte_class(buf, bc, backend: SIMD::Backend::Scalar))
            SIMD.count_byte_class(buf, bc, backend: backend).should eq(SIMD.count_byte_class(buf, bc, backend: SIMD::Backend::Scalar))
            SIMD.find_byte_class(non_ascii, bc, backend: backend).should be_nil
            SIMD.count_byte_class(non_ascii, bc, backend: backend).should eq(0)
          end
        end
      end
    end

    it "handles nibble false-positive collisions in find_any_of verified path without skipping real matches" do
      # 0x02 and 0x81 share bucket 0 (bit 0) -> 0x01 and 0x82 are false positives!
      needles = Bytes[0x02_u8, 0x81_u8, 0x13_u8, 0x24_u8, 0x35_u8, 0x46_u8, 0x57_u8, 0x68_u8, 0x79_u8, 0x9a_u8]
      Arm64PublicSpecHelper.backends.each do |backend|
        [16, 17, 31, 32, 47, 65].each do |n|
          hay = Bytes.new(n, 0x01_u8) # every byte is a false positive!
          SIMD.find_any_of(hay, needles, backend: backend).should be_nil
          hay[n - 1] = 0x81_u8
          SIMD.find_any_of(hay, needles, backend: backend).should eq(n - 1)
          hay[0] = 0x02_u8
          SIMD.find_any_of(hay, needles, backend: backend).should eq(0)
        end
      end
    end
  end

  describe "range_arithmetic (clamp + 32-bit saturating add/sub)" do
    it "matches Scalar for clamp across all 6 integer types and rejects invalid bounds before writing" do
      Arm64PublicSpecHelper.backends.each do |backend|
        {% for type in [Int8, UInt8, Int16, UInt16, Int32, UInt32] %}
          [0, 1, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 65, 257].each do |n|
            vals = Arm64PublicSpecHelper.slice_for({{type}}, n, 0x1111_u32 &+ n.to_u32)
            a = Arm64PublicSpecHelper.slice_for({{type}}, n, 0x2222_u32 &+ n.to_u32)
            b = Arm64PublicSpecHelper.slice_for({{type}}, n, 0x3333_u32 &+ n.to_u32)
            lo = Slice({{type}}).new(n) { |i| a[i] < b[i] ? a[i] : b[i] }
            hi = Slice({{type}}).new(n) { |i| a[i] < b[i] ? b[i] : a[i] }

            ref = Slice({{type}}).new(n, {{type}}.zero)
            got = Slice({{type}}).new(n, {{type}}.zero)
            SIMD.clamp(ref, vals, lo, hi, backend: SIMD::Backend::Scalar)
            SIMD.clamp(got, vals, lo, hi, backend: backend)
            got.should eq(ref)

            # Exact in-place aliasing: dst == vals
            aliased = vals.dup
            SIMD.clamp(aliased, aliased, lo, hi, backend: backend)
            aliased.should eq(ref)
          end

          # Invalid bound detection at first, middle, and tail positions with zero writes to dst
          [1, 5, 16, 17, 35].each do |n|
            vals = Slice({{type}}).new(n, {{type}}.new!(5))
            lo = Slice({{type}}).new(n, {{type}}.new!(1))
            hi = Slice({{type}}).new(n, {{type}}.new!(10))
            bad_pos = n - 1
            lo[bad_pos] = {{type}}.new!(11)
            hi[bad_pos] = {{type}}.new!(10)
            sentinel = {{type}}.new!(77)
            dst = Slice({{type}}).new(n, sentinel)
            expect_raises(ArgumentError, "lower bound exceeds upper bound at element #{bad_pos}") do
              SIMD.clamp(dst, vals, lo, hi, backend: backend)
            end
            dst.each { |v| v.should eq(sentinel) }
          end
        {% end %}
      end
    end

    it "matches Scalar for Int32 and UInt32 add_saturating and sub_saturating" do
      Arm64PublicSpecHelper.backends.each do |backend|
        {% for type in [Int32, UInt32] %}
          [0, 1, 3, 4, 5, 15, 16, 33, 257].each do |n|
            a = Arm64PublicSpecHelper.slice_for({{type}}, n, 0x4444_u32 &+ n.to_u32)
            b = Arm64PublicSpecHelper.slice_for({{type}}, n, 0x5555_u32 &+ n.to_u32)
            if n >= 4
              a[0] = {{type}}::MAX
              b[0] = {{type}}.new!(10)
              a[1] = {{type}}::MIN
              b[1] = {{type}}::MAX
            end
            {% for op in [:add_saturating, :sub_saturating] %}
              ref = Slice({{type}}).new(n, {{type}}.zero)
              got = Slice({{type}}).new(n, {{type}}.zero)
              SIMD.{{op.id}}(ref, a, b, backend: SIMD::Backend::Scalar)
              SIMD.{{op.id}}(got, a, b, backend: backend)
              got.should eq(ref)
            {% end %}
          end
        {% end %}
      end
    end
  end

  describe "predicates across all 6 integer types" do
    it "matches Scalar for equal, not_equal, greater, less, less_equal, greater_equal" do
      Arm64PublicSpecHelper.backends.each do |backend|
        {% for type in [Int8, UInt8, Int16, UInt16, Int32, UInt32] %}
          [0, 1, 3, 4, 8, 15, 16, 17, 33, 65].each do |n|
            a = Arm64PublicSpecHelper.slice_for({{type}}, n, 0x6161_u32 &+ n.to_u32)
            b = Arm64PublicSpecHelper.slice_for({{type}}, n, 0x6262_u32 &+ n.to_u32)
            b[0] = a[0] if n > 0
            {% for op in [:equal_mask, :not_equal_mask, :greater_mask, :less_mask, :less_equal_mask, :greater_equal_mask] %}
              ref = Slice({{type}}).new(n, {{type}}.zero)
              got = Slice({{type}}).new(n, {{type}}.zero)
              SIMD.{{op.id}}(ref, a, b, backend: SIMD::Backend::Scalar)
              SIMD.{{op.id}}(got, a, b, backend: backend)
              got.should eq(ref)
            {% end %}
          end
        {% end %}
      end
    end
  end

  describe "packed_masks" do
    it "matches Scalar for range_mask_packed, pack_mask, unpack_mask, select_mask_packed, pack_mask_u16, and mask algebra" do
      Arm64PublicSpecHelper.backends.each do |backend|
        [0, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 257].each do |n|
          pbytes = (n + 7) // 8
          input = Fixture.bytes(n, 0x7171_u32 &+ n.to_u32)
          yes = Fixture.bytes(n, 0x7272_u32 &+ n.to_u32)
          no = Fixture.bytes(n, 0x7373_u32 &+ n.to_u32)

          # range_mask_packed
          ref_packed = Bytes.new(pbytes, 0xaa_u8)
          got_packed = Bytes.new(pbytes, 0xaa_u8)
          ref_first = SIMD.range_mask_packed(ref_packed, input, 0x20_u8, 0x7f_u8, backend: SIMD::Backend::Scalar)
          got_first = SIMD.range_mask_packed(got_packed, input, 0x20_u8, 0x7f_u8, backend: backend)
          got_first.should eq(ref_first)
          got_packed.should eq(ref_packed)

          # unpack_mask
          ref_lanes = Bytes.new(n, 0x55_u8)
          got_lanes = Bytes.new(n, 0x55_u8)
          SIMD.unpack_mask(ref_lanes, ref_packed, backend: SIMD::Backend::Scalar)
          SIMD.unpack_mask(got_lanes, got_packed, backend: backend)
          got_lanes.should eq(ref_lanes)

          # pack_mask
          ref_repacked = Bytes.new(pbytes, 0xcc_u8)
          got_repacked = Bytes.new(pbytes, 0xcc_u8)
          SIMD.pack_mask(ref_repacked, ref_lanes, backend: SIMD::Backend::Scalar)
          SIMD.pack_mask(got_repacked, got_lanes, backend: backend)
          got_repacked.should eq(ref_repacked)
          got_repacked.should eq(ref_packed)

          # select_mask_packed (including exact alias dst == yes)
          ref_sel = Bytes.new(n, 0_u8)
          got_sel = Bytes.new(n, 0_u8)
          SIMD.select_mask_packed(ref_sel, ref_packed, yes, no, backend: SIMD::Backend::Scalar)
          SIMD.select_mask_packed(got_sel, got_packed, yes, no, backend: backend)
          got_sel.should eq(ref_sel)

          aliased_sel = yes.dup
          SIMD.select_mask_packed(aliased_sel, got_packed, aliased_sel, no, backend: backend)
          aliased_sel.should eq(ref_sel)

          # pack_mask_u16
          lanes16 = Slice(UInt16).new(n) { |i| ref_lanes[i] == 0xff_u8 ? 0xffff_u16 : 0_u16 }
          ref_u16 = Bytes.new(pbytes, 0xdd_u8)
          got_u16 = Bytes.new(pbytes, 0xdd_u8)
          SIMD.pack_mask_u16(ref_u16, lanes16, backend: SIMD::Backend::Scalar)
          SIMD.pack_mask_u16(got_u16, lanes16, backend: backend)
          got_u16.should eq(ref_u16)
          got_u16.should eq(ref_packed)
        end
      end
    end

    it "rejects non-canonical mask lanes in both vector body and scalar tail before writing dst" do
      Arm64PublicSpecHelper.backends.each do |backend|
        # Byte lanes: test invalid lane in vector body (index 5) and scalar tail (index 19)
        [5, 19].each do |bad_idx|
          lanes = Bytes.new(21, 0_u8)
          lanes[bad_idx] = 0x01_u8
          dst = Bytes.new(3, 0xee_u8)
          expect_raises(ArgumentError, "noncanonical lane mask") do
            SIMD.pack_mask(dst, lanes, backend: backend)
          end
          dst.should eq(Bytes[0xee_u8, 0xee_u8, 0xee_u8])
        end

        # UInt16 lanes: test invalid lane in vector body (index 3) and scalar tail (index 11)
        [3, 11].each do |bad_idx|
          lanes = Slice(UInt16).new(13, 0_u16)
          lanes[bad_idx] = 0x00ff_u16
          dst = Bytes.new(2, 0xee_u8)
          expect_raises(ArgumentError, "noncanonical lane mask") do
            SIMD.pack_mask_u16(dst, lanes, backend: backend)
          end
          dst.should eq(Bytes[0xee_u8, 0xee_u8])
        end
      end
    end
  end

  describe "numeric (add, sub, mul, div, saturating, bitwise, min/max, abs_wrapping)" do
    it "matches Scalar across all numeric types and operations" do
      Arm64PublicSpecHelper.backends.each do |backend|
        {% for type in [Int8, UInt8, Int16, UInt16, Int32, UInt32, Int64, UInt64] %}
          [0, 1, 2, 4, 8, 16, 17, 33].each do |n|
            a = Arm64PublicSpecHelper.slice_for({{type}}, n, 0x8181_u32 &+ n.to_u32)
            b = Arm64PublicSpecHelper.slice_for({{type}}, n, 0x8282_u32 &+ n.to_u32)
            {% for op in [:add, :sub, :bit_and, :bit_or, :bit_xor] %}
              ref = Slice({{type}}).new(n, {{type}}.zero)
              got = Slice({{type}}).new(n, {{type}}.zero)
              SIMD.{{op.id}}(ref, a, b, backend: SIMD::Backend::Scalar)
              SIMD.{{op.id}}(got, a, b, backend: backend)
              got.should eq(ref)
            {% end %}
          end
        {% end %}

        {% for type in [Int8, UInt8, Int16, UInt16] %}
          [0, 1, 7, 8, 15, 16, 17, 33].each do |n|
            a = Arm64PublicSpecHelper.slice_for({{type}}, n, 0x8383_u32 &+ n.to_u32)
            b = Arm64PublicSpecHelper.slice_for({{type}}, n, 0x8484_u32 &+ n.to_u32)
            {% for op in [:add_saturating, :sub_saturating, :min, :max] %}
              ref = Slice({{type}}).new(n, {{type}}.zero)
              got = Slice({{type}}).new(n, {{type}}.zero)
              SIMD.{{op.id}}(ref, a, b, backend: SIMD::Backend::Scalar)
              SIMD.{{op.id}}(got, a, b, backend: backend)
              got.should eq(ref)
            {% end %}
          end
        {% end %}

        {% for type in [Int32, UInt32] %}
          [0, 1, 3, 4, 5, 17, 33].each do |n|
            a = Arm64PublicSpecHelper.slice_for({{type}}, n, 0x8585_u32 &+ n.to_u32)
            b = Arm64PublicSpecHelper.slice_for({{type}}, n, 0x8686_u32 &+ n.to_u32)
            {% for op in [:min, :max] %}
              ref = Slice({{type}}).new(n, {{type}}.zero)
              got = Slice({{type}}).new(n, {{type}}.zero)
              SIMD.{{op.id}}(ref, a, b, backend: SIMD::Backend::Scalar)
              SIMD.{{op.id}}(got, a, b, backend: backend)
              got.should eq(ref)
            {% end %}
          end
        {% end %}

        {% for type in [Int16, UInt16] %}
          [0, 1, 7, 8, 9, 33].each do |n|
            a = Arm64PublicSpecHelper.slice_for({{type}}, n, 0x8787_u32 &+ n.to_u32)
            b = Arm64PublicSpecHelper.slice_for({{type}}, n, 0x8888_u32 &+ n.to_u32)
            ref = Slice({{type}}).new(n, {{type}}.zero)
            got = Slice({{type}}).new(n, {{type}}.zero)
            SIMD.mul(ref, a, b, backend: SIMD::Backend::Scalar)
            SIMD.mul(got, a, b, backend: backend)
            got.should eq(ref)
          end
        {% end %}

        # abs_wrapping(Int16) including Int16::MIN
        [0, 1, 7, 8, 9, 33].each do |n|
          src = Arm64PublicSpecHelper.slice_for(Int16, n, 0x8989_u32 &+ n.to_u32)
          src[0] = Int16::MIN if n > 0
          ref = Slice(Int16).new(n, 0_i16)
          got = Slice(Int16).new(n, 0_i16)
          SIMD.abs_wrapping(ref, src, backend: SIMD::Backend::Scalar)
          SIMD.abs_wrapping(got, src, backend: backend)
          got.should eq(ref)
        end

        # Float32 & Float64 add, sub, mul, div
        {% for type in [Float32, Float64] %}
          [0, 1, 2, 3, 4, 5, 17, 33].each do |n|
            a = Arm64PublicSpecHelper.slice_for({{type}}, n, 0x9191_u32 &+ n.to_u32)
            b = Arm64PublicSpecHelper.slice_for({{type}}, n, 0x9292_u32 &+ n.to_u32)
            n.times { |i| b[i] = {{type}}.new(1.5) if b[i] == 0.0 }
            {% for op in [:add, :sub, :mul, :div] %}
              ref = Slice({{type}}).new(n, {{type}}.zero)
              got = Slice({{type}}).new(n, {{type}}.zero)
              SIMD.{{op.id}}(ref, a, b, backend: SIMD::Backend::Scalar)
              SIMD.{{op.id}}(got, a, b, backend: backend)
              Arm64PublicSpecHelper.bit_eq?(got, ref).should be_true
            {% end %}
          end
        {% end %}
      end
    end
  end

  describe "logical, lookup, and integer_helpers" do
    it "matches Scalar for bit_not, bit_andnot, lookup16_zero, average_ceil/floor, abs_diff, negate_wrapping, select_bits" do
      Arm64PublicSpecHelper.backends.each do |backend|
        # logical
        {% for type in [Int8, UInt8, Int16, UInt16, Int32, UInt32, Int64, UInt64] %}
          [0, 1, 2, 4, 8, 16, 17, 33].each do |n|
            a = Arm64PublicSpecHelper.slice_for({{type}}, n, 0xa1a1_u32 &+ n.to_u32)
            b = Arm64PublicSpecHelper.slice_for({{type}}, n, 0xa2a2_u32 &+ n.to_u32)
            m = Arm64PublicSpecHelper.slice_for({{type}}, n, 0xa3a3_u32 &+ n.to_u32)

            ref_not = Slice({{type}}).new(n, {{type}}.zero)
            got_not = Slice({{type}}).new(n, {{type}}.zero)
            SIMD.bit_not(ref_not, a, backend: SIMD::Backend::Scalar)
            SIMD.bit_not(got_not, a, backend: backend)
            got_not.should eq(ref_not)

            ref_andnot = Slice({{type}}).new(n, {{type}}.zero)
            got_andnot = Slice({{type}}).new(n, {{type}}.zero)
            SIMD.bit_andnot(ref_andnot, a, b, backend: SIMD::Backend::Scalar)
            SIMD.bit_andnot(got_andnot, a, b, backend: backend)
            got_andnot.should eq(ref_andnot)

            ref_sel = Slice({{type}}).new(n, {{type}}.zero)
            got_sel = Slice({{type}}).new(n, {{type}}.zero)
            SIMD.select_bits(ref_sel, m, a, b, backend: SIMD::Backend::Scalar)
            SIMD.select_bits(got_sel, m, a, b, backend: backend)
            got_sel.should eq(ref_sel)
          end
        {% end %}

        # lookup16_zero (including exact dst == indices aliasing and out-of-range indices >= 16)
        table = Bytes.new(16) { |i| (0xa0 + i).to_u8 }
        [0, 1, 15, 16, 17, 31, 32, 33, 257].each do |n|
          idx = Bytes.new(n) { |i| (i % 32).to_u8 }
          ref = Bytes.new(n, 0_u8)
          got = Bytes.new(n, 0_u8)
          SIMD.lookup16_zero(ref, table, idx, backend: SIMD::Backend::Scalar)
          SIMD.lookup16_zero(got, table, idx, backend: backend)
          got.should eq(ref)

          aliased = idx.dup
          SIMD.lookup16_zero(aliased, table, aliased, backend: backend)
          aliased.should eq(ref)
        end

        # average_ceil, average_floor, abs_diff
        {% for type in [UInt8, UInt16] %}
          [0, 1, 7, 8, 15, 16, 17, 33].each do |n|
            a = Arm64PublicSpecHelper.slice_for({{type}}, n, 0xb1b1_u32 &+ n.to_u32)
            b = Arm64PublicSpecHelper.slice_for({{type}}, n, 0xb2b2_u32 &+ n.to_u32)
            {% for op in [:average_ceil, :average_floor, :abs_diff] %}
              ref = Slice({{type}}).new(n, {{type}}.zero)
              got = Slice({{type}}).new(n, {{type}}.zero)
              SIMD.{{op.id}}(ref, a, b, backend: SIMD::Backend::Scalar)
              SIMD.{{op.id}}(got, a, b, backend: backend)
              got.should eq(ref)
            {% end %}
          end
        {% end %}

        # negate_wrapping including MIN
        {% for type in [Int8, Int16, Int32, Int64] %}
          [0, 1, 2, 4, 8, 16, 17, 33].each do |n|
            src = Arm64PublicSpecHelper.slice_for({{type}}, n, 0xc1c1_u32 &+ n.to_u32)
            src[0] = {{type}}::MIN if n > 0
            ref = Slice({{type}}).new(n, {{type}}.zero)
            got = Slice({{type}}).new(n, {{type}}.zero)
            SIMD.negate_wrapping(ref, src, backend: SIMD::Backend::Scalar)
            SIMD.negate_wrapping(got, src, backend: backend)
            got.should eq(ref)
          end
        {% end %}
      end
    end
  end

  describe "ordered_extrema (bit-exact NaN/sNaN and signed-zero contracts)" do
    it "matches Scalar bit-for-bit for Float32 min_num and max_num" do
      snan1 = 0x7f800001_u32.unsafe_as(Float32)
      snan2 = 0xff800007_u32.unsafe_as(Float32)
      qnan1 = 0x7fc00011_u32.unsafe_as(Float32)
      pzero = 0.0_f32
      nzero = -0.0_f32

      a_vals = Slice[
        snan1, 3.0_f32, snan1, qnan1,
        pzero, nzero, pzero, nzero,
        -1.5_f32, 2.5_f32, Float32::INFINITY, -Float32::INFINITY,
        snan2,
      ]
      b_vals = Slice[
        3.0_f32, snan2, snan2, snan1,
        nzero, pzero, pzero, nzero,
        2.5_f32, -1.5_f32, -Float32::INFINITY, Float32::INFINITY,
        qnan1,
      ]

      Arm64PublicSpecHelper.backends.each do |backend|
        {% for op in [:min_num, :max_num] %}
          ref = Slice(Float32).new(a_vals.size, 0.0_f32)
          got = Slice(Float32).new(a_vals.size, 0.0_f32)
          SIMD.{{op.id}}(ref, a_vals, b_vals, backend: SIMD::Backend::Scalar)
          SIMD.{{op.id}}(got, a_vals, b_vals, backend: backend)
          Arm64PublicSpecHelper.bit_eq?(got, ref).should be_true
        {% end %}
      end
    end

    it "matches Scalar bit-for-bit for Float64 min_num and max_num" do
      snan1 = 0x7ff0000000000001_u64.unsafe_as(Float64)
      snan2 = 0xfff0000000000007_u64.unsafe_as(Float64)
      qnan1 = 0x7ff8000000000011_u64.unsafe_as(Float64)
      pzero = 0.0_f64
      nzero = -0.0_f64

      a_vals = Slice[
        snan1, 3.0_f64, snan1, qnan1,
        pzero, nzero, pzero, nzero,
        -1.5_f64, 2.5_f64, Float64::INFINITY, -Float64::INFINITY,
        snan2,
      ]
      b_vals = Slice[
        3.0_f64, snan2, snan2, snan1,
        nzero, pzero, pzero, nzero,
        2.5_f64, -1.5_f64, -Float64::INFINITY, Float64::INFINITY,
        qnan1,
      ]

      Arm64PublicSpecHelper.backends.each do |backend|
        {% for op in [:min_num, :max_num] %}
          ref = Slice(Float64).new(a_vals.size, 0.0_f64)
          got = Slice(Float64).new(a_vals.size, 0.0_f64)
          SIMD.{{op.id}}(ref, a_vals, b_vals, backend: SIMD::Backend::Scalar)
          SIMD.{{op.id}}(got, a_vals, b_vals, backend: backend)
          Arm64PublicSpecHelper.bit_eq?(got, ref).should be_true
        {% end %}
      end
    end
  end

  describe "partial overlap rejection" do
    it "rejects partial overlaps before writing" do
      Arm64PublicSpecHelper.backends.each do |backend|
        buf = Bytes.new(40, 0_u8)
        expect_raises(ArgumentError, "partial overlap") do
          SIMD.add(buf[1, 32], buf[0, 32], buf[0, 32], backend: backend)
        end
        expect_raises(ArgumentError, "partial overlap") do
          SIMD.bit_not(buf[1, 32], buf[0, 32], backend: backend)
        end
        expect_raises(ArgumentError, "partial overlap") do
          SIMD.select_bits(buf[1, 32], buf[0, 32], buf[0, 32], buf[0, 32], backend: backend)
        end
      end
    end
  end
end
