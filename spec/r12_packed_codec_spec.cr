require "./spec_helper"

# Independent scalar reference deliberately does not call SIMD::Scalar.
private def r12_expected_bits(lanes : Slice(T)) : Bytes forall T
  result = Bytes.new((lanes.size + 7) // 8, 0_u8)
  lanes.each_with_index do |v, i|
    result[i // 8] |= 1_u8 << (i % 8) if v != 0
  end
  result
end

describe "R12 compact mask codecs" do
  it "packs canonical UInt8 masks on every supported backend with arbitrary offsets" do
    sizes = (0..40).to_a + [63, 64, 65, 127, 128, 129, 255, 256, 257, 4097, 65537]
    sizes.each do |n|
      (0..2).each do |offset|
        data = Bytes.new(n + offset + 8) { |i| ((i * 61 + n * 3) & 7) < 3 ? 0xff_u8 : 0_u8 }
        lanes = data[offset, n]
        expected = r12_expected_bits(lanes)
        [SIMD::Backend::Scalar, SIMD::Backend::SSE2, SIMD::Backend::AVX2, SIMD::Backend::Auto].each do |backend|
          next unless SIMD::CPU.supported?(backend)
          backing = Bytes.new(expected.size + 11, 0x69_u8)
          dst = backing[5, expected.size]
          SIMD.pack_mask(dst, lanes, backend: backend)
          dst.should eq(expected)
          backing[0, 5].all?(&.== 0x69_u8).should be_true
          backing[5 + expected.size, 6].all?(&.== 0x69_u8).should be_true
        end
      end
    end
  end

  it "packs, expands and selects UInt16 lanes with one logical bit per element" do
    sizes = (0..40).to_a + [63, 64, 65, 127, 128, 129, 257, 4097, 65537]
    sizes.each do |n|
      (0..2).each do |offset|
        backing = Slice(UInt16).new(n + offset + 7) { |i| ((i * 29 + n * 7) % 9) < 4 ? 0xffff_u16 : 0_u16 }
        lanes = backing[offset, n]
        expected = r12_expected_bits(lanes)
        yes = Slice(UInt16).new(n) { |i| (i &* 73).to_u16! }
        no = Slice(UInt16).new(n) { |i| (i &* 17).to_u16! }
        selected = Slice(UInt16).new(n) { |i| lanes[i] == 0xffff_u16 ? yes[i] : no[i] }
        [SIMD::Backend::Scalar, SIMD::Backend::SSE2, SIMD::Backend::AVX2, SIMD::Backend::Auto].each do |backend|
          next unless SIMD::CPU.supported?(backend)
          guard = Bytes.new(expected.size + 11, 0x69_u8)
          packed = guard[5, expected.size]
          SIMD.pack_mask_u16(packed, lanes, backend: backend)
          packed.should eq(expected)
          guard[0, 5].all?(&.== 0x69_u8).should be_true
          guard[5 + expected.size, 6].all?(&.== 0x69_u8).should be_true
          full = Slice(UInt16).new(n, 0xcafe_u16)
          SIMD.unpack_mask_u16(full, packed, backend: backend)
          full.should eq(lanes)
          output = Slice(UInt16).new(n, 0xcafe_u16)
          SIMD.select_mask_packed_u16(output, packed, yes, no, backend: backend)
          output.should eq(selected)
          y_alias = yes.dup
          n_alias = no.dup
          SIMD.select_mask_packed_u16(y_alias, packed, y_alias, no, backend: backend)
          SIMD.select_mask_packed_u16(n_alias, packed, yes, n_alias, backend: backend)
          y_alias.should eq(selected)
          n_alias.should eq(selected)
        end
      end
    end
  end

  it "rejects malformed word masks, padding, unsafe overlaps and read-only destinations before writes" do
    lanes = Slice(UInt16).new(17) { |i| i.odd? ? 0xffff_u16 : 0_u16 }
    packed = Bytes.new(3, 0xa6_u8)
    corrupt = lanes.dup
    corrupt[16] = 0x8000_u16
    expect_raises(ArgumentError, /noncanonical/) { SIMD.pack_mask_u16(packed, corrupt) }
    packed.should eq(Bytes.new(3, 0xa6_u8))
    expect_raises(ArgumentError, /length mismatch/) { SIMD.pack_mask_u16(Bytes.new(2), lanes) }
    SIMD.pack_mask_u16(packed, lanes)
    bad = packed.dup
    bad[2] |= 0x80_u8
    dst = Slice(UInt16).new(17, 0xabc0_u16)
    yes = Slice(UInt16).new(17, 1_u16)
    no = Slice(UInt16).new(17, 2_u16)
    expect_raises(ArgumentError, /padding/) { SIMD.unpack_mask_u16(dst, bad) }
    expect_raises(ArgumentError, /padding/) { SIMD.select_mask_packed_u16(dst, bad, yes, no) }
    dst.all?(&.== 0xabc0_u16).should be_true
    backing = Slice(UInt16).new(18, 0_u16)
    expect_raises(ArgumentError, /partial overlap/) do
      SIMD.select_mask_packed_u16(backing[1, 17], packed, backing[0, 17], no)
    end
    expect_raises(ArgumentError, /read-only/) { SIMD.unpack_mask_u16(Slice(UInt16).new(dst.to_unsafe, dst.size, read_only: true), packed) }
  end
  it "exhaustively compresses every 16-word Boolean pattern without treating word bytes as separate elements" do
    lanes = Slice(UInt16).new(16, 0_u16)
    reference = Bytes.new(2)
    [SIMD::Backend::Scalar, SIMD::Backend::SSE2, SIMD::Backend::AVX2].each do |backend|
      next unless SIMD::CPU.supported?(backend)
      output = Bytes.new(2)
      65536.times do |bits|
        16.times { |i| lanes[i] = (bits & (1 << i)) == 0 ? 0_u16 : 0xffff_u16 }
        reference[0] = (bits & 255).to_u8!
        reference[1] = (bits >> 8).to_u8!
        SIMD.pack_mask_u16(output, lanes, backend: backend)
        output.should eq(reference)
      end
    end
  end
  it "rejects noncanonical vector and tail lanes without partially committing packed output" do
    [1, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 257].each do |n|
      (0..2).each do |offset|
        raw_byte = Bytes.new(n + offset + 1, 0xff_u8)
        raw_word = Slice(UInt16).new(n + offset + 1, 0xffff_u16)
        bytes = raw_byte[offset, n]
        words = raw_word[offset, n]
        indices = [0, n // 2, n - 1, 7, 8, 15, 16, 31, 32, 63, 64].select { |i| i < n }.uniq
        indices.each do |bad_index|
          {1_u8, 0x03_u8, 0x7f_u8, 0x80_u8, 0xfe_u8}.each do |bad|
            bytes[bad_index] = bad
            words[bad_index] = (bad.to_u16 << 8) | bad.to_u16
            [SIMD::Backend::Scalar, SIMD::Backend::SSE2, SIMD::Backend::AVX2, SIMD::Backend::Auto].each do |backend|
              next unless SIMD::CPU.supported?(backend)
              packed_out = Bytes.new((n + 7) // 8, 0x6d_u8)
              expect_raises(ArgumentError, /noncanonical/) { SIMD.pack_mask(packed_out, bytes, backend: backend) }
              packed_out.all?(&.== 0x6d_u8).should be_true
              expect_raises(ArgumentError, /noncanonical/) { SIMD.pack_mask_u16(packed_out, words, backend: backend) }
              packed_out.all?(&.== 0x6d_u8).should be_true
            end
            bytes[bad_index] = 0xff_u8
            words[bad_index] = 0xffff_u16
          end
        end
      end
    end
  end
end
