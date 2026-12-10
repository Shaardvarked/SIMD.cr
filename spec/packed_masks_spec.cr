require "./spec_helper"

private def packed_masks_truth(input : Bytes, lo : UInt8, hi : UInt8) : {Bytes, Int32?}
  output = Bytes.new((input.size + 7) // 8, 0_u8)
  first = nil.as(Int32?)
  input.size.times do |i|
    if input[i] >= lo && input[i] <= hi
      output[i >> 3] |= 1_u8 << (i & 7)
      first ||= i
    end
  end
  {output, first}
end

describe "caller-owned packed Boolean masks" do
  it "packs byte-range predicates with LSB lane order and canonical zero padding" do
    [0, 1, 2, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 4096, 4099].each do |n|
      3.times do |offset|
        input = Bytes.new(n + offset + 4) { |i| ((i * 29 + n * 7 + offset * 13) & 255).to_u8 }[offset, n]
        [{0_u8, 255_u8}, {48_u8, 57_u8}, {0_u8, 0_u8}, {255_u8, 255_u8}, {128_u8, 200_u8}].each do |lo, hi|
          expected, first = packed_masks_truth(input, lo, hi)
          ([SIMD::Backend::Auto] + explicit_backends).each do |backend|
            backing = Bytes.new(expected.size + 15, 0xa6_u8)
            result = backing[7, expected.size]
            SIMD.range_mask_packed(result, input, lo, hi, backend: backend).should eq(first)
            result.should eq(expected)
            backing[0, 7].all?(&.== 0xa6_u8).should be_true
            backing[7 + expected.size, 8].all?(&.== 0xa6_u8).should be_true
          end
        end
      end
    end
  end

  it "packs and unpacks canonical full-lane masks exactly" do
    [0, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 127, 4099].each do |n|
      lanes = Bytes.new(n) { |i| (i % 3 == 0 || i % 11 == 0) ? 0xff_u8 : 0_u8 }
      expected = Bytes.new((n + 7) // 8)
      n.times { |i| expected[i >> 3] |= 1_u8 << (i & 7) if lanes[i] == 0xff_u8 }
      ([SIMD::Backend::Auto] + explicit_backends).each do |backend|
        packed = Bytes.new(expected.size, 0xcc_u8)
        SIMD.pack_mask(packed, lanes, backend: backend)
        packed.should eq(expected)
        restored = Bytes.new(n, 0xa6_u8)
        SIMD.unpack_mask(restored, packed, backend: backend)
        restored.should eq(lanes)
      end
    end
  end

  it "composes masks with canonical padding and exact output aliases" do
    [0, 1, 7, 8, 9, 31, 32, 33, 255].each do |n|
      size = (n + 7) // 8
      a = Bytes.new(size) { |i| ((i * 71 + 0x6d) & 255).to_u8 }
      b = Bytes.new(size) { |i| ((i * 13 + 0x35) & 255).to_u8 }
      valid = n & 7
      if valid != 0
        a[size - 1] &= 0xff_u8 >> (8 - valid)
        b[size - 1] &= 0xff_u8 >> (8 - valid)
      end
      ([SIMD::Backend::Auto] + explicit_backends).each do |backend|
        {
          "and"    => ->(result : Bytes, x : Bytes, y : Bytes) { SIMD.mask_and_packed(result, x, y, n, backend: backend) },
          "or"     => ->(result : Bytes, x : Bytes, y : Bytes) { SIMD.mask_or_packed(result, x, y, n, backend: backend) },
          "xor"    => ->(result : Bytes, x : Bytes, y : Bytes) { SIMD.mask_xor_packed(result, x, y, n, backend: backend) },
          "andnot" => ->(result : Bytes, x : Bytes, y : Bytes) { SIMD.mask_andnot_packed(result, x, y, n, backend: backend) },
        }.each do |name, call|
          result = Bytes.new(size)
          call.call(result, a, b)
          expected = Bytes.new(size) do |i|
            case name
            when "and" then a[i] & b[i]
            when "or"  then a[i] | b[i]
            when "xor" then a[i] ^ b[i]
            else            a[i] & ~b[i]
            end
          end
          result.should eq(expected)
          alias_out = a.dup
          call.call(alias_out, alias_out, b)
          alias_out.should eq(expected)
        end
        inverted = a.dup
        SIMD.mask_not_packed(inverted, inverted, n, backend: backend)
        expected_not = Bytes.new(size) { |i| ~a[i] }
        expected_not[size - 1] &= 0xff_u8 >> (8 - valid) if valid != 0
        inverted.should eq(expected_not)
      end
    end
  end

  it "selects whole bytes from a packed mask, supporting exact data aliases" do
    [0, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 65, 4099].each do |n|
      data = Bytes.new(n) { |i| ((i * 29 + 43) & 255).to_u8 }
      yes = Bytes.new(n) { |i| ((i * 31 + 9) & 255).to_u8 }
      no = Bytes.new(n) { |i| ((i * 7 + 88) & 255).to_u8 }
      mask, _ = packed_masks_truth(data, 60_u8, 120_u8)
      expected = Bytes.new(n) { |i| (mask[i >> 3] & (1_u8 << (i & 7))) == 0 ? no[i] : yes[i] }
      ([SIMD::Backend::Auto] + explicit_backends).each do |backend|
        output = Bytes.new(n)
        SIMD.select_mask_packed(output, mask, yes, no, backend: backend)
        output.should eq(expected)
        y_alias = yes.dup
        SIMD.select_mask_packed(y_alias, mask, y_alias, no, backend: backend)
        y_alias.should eq(expected)
        n_alias = no.dup
        SIMD.select_mask_packed(n_alias, mask, yes, n_alias, backend: backend)
        n_alias.should eq(expected)
      end
    end
  end

  it "expands and selects dense, sparse, alternating and unaligned packed bits across native widths" do
    ((0..70).to_a + [79, 95, 96, 97, 127, 128, 129, 255, 256, 257, 4095, 4096, 4097, 65536]).each do |n|
      3.times do |offset|
        [0_u8, 0xff_u8, 0x55_u8, 0xaa_u8, 0x80_u8].each do |pattern|
          mask_backing = Bytes.new((n + 7) // 8 + offset + 8, 0xa6_u8)
          mask = mask_backing[offset, (n + 7) // 8]
          mask.fill(pattern)
          mask[mask.size - 1] &= 0xff_u8 >> (8 - (n & 7)) if (n & 7) != 0
          yes = Bytes.new(n + offset + 8) { |i| (i * 37 + 9).to_u8! }[offset, n]
          no = Bytes.new(n + offset + 8) { |i| (i * 13 + 41).to_u8! }[offset, n]
          expected_lanes = Bytes.new(n) { |i| (mask[i >> 3] & (1_u8 << (i & 7))) != 0 ? 0xff_u8 : 0_u8 }
          expected = Bytes.new(n) { |i| expected_lanes[i] == 0xff_u8 ? yes[i] : no[i] }
          ([SIMD::Backend::Auto] + explicit_backends).each do |backend|
            lane_backing = Bytes.new(n + 16, 0xa6_u8)
            output_backing = Bytes.new(n + 16, 0xa6_u8)
            lanes = lane_backing[7, n]
            output = output_backing[7, n]
            SIMD.unpack_mask(lanes, mask, backend: backend)
            SIMD.select_mask_packed(output, mask, yes, no, backend: backend)
            lanes.should eq(expected_lanes)
            output.should eq(expected)
            lane_backing[0, 7].all?(&.== 0xa6_u8).should be_true
            output_backing[7 + n, 9].all?(&.== 0xa6_u8).should be_true
            same_yes = yes.dup
            same_no = no.dup
            SIMD.select_mask_packed(same_yes, mask, same_yes, no, backend: backend)
            SIMD.select_mask_packed(same_no, mask, yes, same_no, backend: backend)
            same_yes.should eq(expected)
            same_no.should eq(expected)
          end
          mask_backing[0, offset].all?(&.== 0xa6_u8).should be_true
          mask_backing[offset + mask.size, 8].all?(&.== 0xa6_u8).should be_true
        end
      end
    end
  end

  it "rejects bad packed masks before writes on vector-sized buffers" do
    [16, 32, 33, 4097].each do |n|
      packed = Bytes.new((n + 7) // 8, 0_u8)
      yes = Bytes.new(n, 0x37_u8)
      no = Bytes.new(n, 0x58_u8)
      dst = Bytes.new(n, 0x99_u8)
      ([SIMD::Backend::Auto] + explicit_backends).each do |backend|
        if (n & 7) != 0
          packed[packed.size - 1] = 0x80_u8
          expect_raises(ArgumentError, /padding/) { SIMD.unpack_mask(dst, packed, backend: backend) }
          expect_raises(ArgumentError, /padding/) { SIMD.select_mask_packed(dst, packed, yes, no, backend: backend) }
          dst.all?(&.== 0x99_u8).should be_true
          packed[packed.size - 1] = 0_u8
        end
        read_only = Slice(UInt8).new(dst.to_unsafe, n, read_only: true)
        expect_raises(ArgumentError, /read-only/) { SIMD.unpack_mask(read_only, packed, backend: backend) }
        expect_raises(ArgumentError, /read-only/) { SIMD.select_mask_packed(read_only, packed, yes, no, backend: backend) }
        dst.all?(&.== 0x99_u8).should be_true
      end
    end
  end

  it "fails before writes on malformed sizes, masks, aliases, ranges and read-only output" do
    src = Bytes[5, 77, 130, 250, 20, 4, 50, 7, 35]
    dst = Bytes.new(2, 0x4c_u8)
    expect_raises(ArgumentError, /range/) { SIMD.range_mask_packed(dst, src, 201_u8, 200_u8) }
    expect_raises(ArgumentError, /length/) { SIMD.range_mask_packed(Bytes.new(1), src, 0_u8, 255_u8) }
    expect_raises(ArgumentError, /overlap/) { SIMD.range_mask_packed(src[1, 2], src, 0_u8, 255_u8) }
    expect_raises(ArgumentError, /read-only/) do
      SIMD.range_mask_packed(Slice(UInt8).new(dst.to_unsafe, 2, read_only: true), src, 0_u8, 255_u8)
    end
    expect_raises(ArgumentError, /noncanonical/) { SIMD.pack_mask(dst, Bytes[0_u8, 0xfe_u8, 0xff_u8, 0_u8, 0_u8, 0_u8, 0_u8, 0_u8, 0_u8]) }
    expect_raises(ArgumentError, /padding/) { SIMD.unpack_mask(Bytes.new(9), Bytes[0xff, 0x80]) }
    expect_raises(ArgumentError, /padding/) { SIMD.mask_and_packed(dst, Bytes[0xff, 0x02], Bytes[0_u8, 0x01], 9) }
    expect_raises(ArgumentError, /length/) { SIMD.mask_or_packed(dst, Bytes[0_u8], Bytes[0_u8], 9) }
    overlap_buf = Bytes.new(9, 0_u8)
    overlap_buf[0] = 1_u8
    overlap_buf[1] = 1_u8
    expect_raises(ArgumentError, /overlap/) { SIMD.select_mask_packed(overlap_buf, overlap_buf[0, 2], overlap_buf, overlap_buf) }
    expect_raises(ArgumentError, /negative/) { SIMD.mask_not_packed(Bytes.new(0), Bytes.new(0), -1) }
    dst.should eq(Bytes.new(2, 0x4c_u8))
    unless SIMD::CPU.supported?(SIMD::Backend::NEON)
      expect_raises(ArgumentError, /unsupported/) { SIMD.range_mask_packed(dst, src, 0_u8, 255_u8, backend: SIMD::Backend::NEON) }
      dst.should eq(Bytes.new(2, 0x4c_u8))
    end
  end
end
