require "./spec_helper"

private def reference_find_any_of(haystack : Bytes, needles : Bytes) : Int32?
  return nil if haystack.empty? || needles.empty?
  haystack.each_with_index do |b, i|
    return i if needles.includes?(b)
  end
  nil
end

describe "R78 String overloads for first_mismatch and equal_bytes?" do
  backends = SIMD.supported_backends + [SIMD::Backend::Auto]

  it "matches Bytes results across empty, UTF-8, and embedded-NUL strings" do
    pairs = [
      {"", ""},
      {"a", "a"},
      {"a", "b"},
      {"hello\0world", "hello\0world"},
      {"hello\0world", "hello\0worlX"},
      {"caf\u00e9 \u{1F680} \u65E5\u672C\u8A9E", "caf\u00e9 \u{1F680} \u65E5\u672C\u8A9E"},
      {"caf\u00e9 \u{1F680} \u65E5\u672C\u8A9E", "caf\u00e9 \u{1F680} \u65E5\u672C\u8A9F"},
      {("abc\0def" * 20), ("abc\0def" * 20)},
      {("abc\0def" * 20), ("abc\0def" * 10) + "abc\0deX" + ("abc\0def" * 9)},
    ]

    pairs.each do |left, right|
      backends.each do |backend|
        SIMD.first_mismatch(left, right, backend: backend).should eq(
          SIMD.first_mismatch(left.to_slice, right.to_slice, backend: backend)
        )
        SIMD.equal_bytes?(left, right, backend: backend).should eq(
          SIMD.equal_bytes?(left.to_slice, right.to_slice, backend: backend)
        )
      end
    end
  end

  it "handles lengths 0..131 with equal strings and mismatches at boundary indices" do
    (0..131).each do |len|
      base = String.new(len) do |buf|
        len.times { |i| buf[i] = ('a'.ord + (i % 26)).to_u8 }
        {len, len}
      end

      backends.each do |backend|
        SIMD.first_mismatch(base, base, backend: backend).should be_nil
        SIMD.equal_bytes?(base, base, backend: backend).should be_true
      end

      next if len == 0

      positions = [0, 15, 16, 31, 32, 48, 49, 63, 64, len // 2, len - 1].select { |p| p < len }.uniq
      positions.each do |pos|
        mutated = String.new(len) do |buf|
          base.to_slice.copy_to(buf, len)
          buf[pos] = buf[pos] ^ 0x01_u8
          {len, len}
        end

        backends.each do |backend|
          SIMD.first_mismatch(base, mutated, backend: backend).should eq(pos)
          SIMD.equal_bytes?(base, mutated, backend: backend).should be_false
        end
      end
    end
  end

  it "handles unequal string lengths identically to Bytes" do
    unequal_pairs = [
      {"", "a"},
      {"short", "longer"},
      {"a" * 32, "a" * 33},
      {"a" * 64, "a" * 63},
    ]

    unequal_pairs.each do |left, right|
      backends.each do |backend|
        SIMD.equal_bytes?(left, right, backend: backend).should be_false
        expect_raises(ArgumentError, /length mismatch/) do
          SIMD.first_mismatch(left, right, backend: backend)
        end
      end
    end
  end
end

describe "R78 SIMD.find_any_of" do
  backends = SIMD.supported_backends + [SIMD::Backend::Auto]

  it "handles all 4 Bytes/String overload combinations across all backends" do
    haystack_str = ("abcdefghijklmnopqrstuvwxyz" * 4) + "\r\n\t;:,!?"
    haystack_bytes = haystack_str.to_slice
    needles_str = ";:!?0123456789"
    needles_bytes = needles_str.to_slice
    expected = reference_find_any_of(haystack_bytes, needles_bytes)

    backends.each do |backend|
      SIMD.find_any_of(haystack_bytes, needles_bytes, backend: backend).should eq(expected)
      SIMD.find_any_of(haystack_str, needles_str, backend: backend).should eq(expected)
      SIMD.find_any_of(haystack_bytes, needles_str, backend: backend).should eq(expected)
      SIMD.find_any_of(haystack_str, needles_bytes, backend: backend).should eq(expected)
    end
  end

  it "matches reference across needle counts 0, 1, 2, 3, 4, 5, 8, 9, 16, 64, 255, 256 and lengths 0..131" do
    needle_sets = [
      Bytes.empty,                                                                   # 0
      Bytes[0x7a_u8],                                                                # 1
      Bytes[0x7a_u8, 0x7b_u8],                                                       # 2
      Bytes[0x7a_u8, 0x7b_u8, 0x7c_u8],                                              # 3
      Bytes[0x7a_u8, 0x7b_u8, 0x7c_u8, 0x7d_u8],                                     # 4
      Bytes[0x7a_u8, 0x7b_u8, 0x7c_u8, 0x7d_u8, 0x7e_u8],                            # 5
      Bytes[0x12_u8, 0x34_u8, 0x56_u8, 0x78_u8, 0x9a_u8, 0xbc_u8, 0xde_u8, 0xf0_u8], # 8
      Bytes.new(9) { |i| (0x70 + i).to_u8 },                                         # 9
      Bytes.new(16) { |i| (0x80 + i * 3).to_u8 },                                    # 16
      Bytes.new(64) { |i| (0xc0 + i).to_u8 },                                        # 64
      Bytes.new(255) { |i| (i + 1).to_u8 },                                          # 255 (all except 0x00)
      Bytes.new(256) { |i| i.to_u8 },                                                # 256 (all bytes)
    ]

    lengths = [0, 1, 15, 16, 17, 31, 32, 33, 48, 49, 63, 64, 65, 95, 96, 127, 128, 131]

    lengths.each do |len|
      # All-zero haystack (no match for all sets except 256)
      zeros = Bytes.new(len, 0x00_u8)
      needle_sets.each do |needles|
        expected = reference_find_any_of(zeros, needles)
        backends.each do |backend|
          SIMD.find_any_of(zeros, needles, backend: backend).should eq(expected)
        end
      end

      next if len == 0

      # Place a match near the end (and at boundary indices)
      hit_positions = [0, 15, 16, 31, 32, 63, 64, len - 1].select { |p| p < len }.uniq
      needle_sets.each do |needles|
        next if needles.empty?
        target = needles[needles.size - 1]
        hit_positions.each do |pos|
          hay = Bytes.new(len, 0x00_u8)
          hay[pos] = target
          expected = reference_find_any_of(hay, needles)
          backends.each do |backend|
            SIMD.find_any_of(hay, needles, backend: backend).should eq(expected)
          end
        end
      end
    end
  end

  it "deduplicates duplicate-heavy needle slices correctly" do
    dup_sets = [
      "aaaaaaaaaa".to_slice,             # 1 distinct
      "aaaaabbbbbccccc".to_slice[0, 10], # 2 distinct
      "abcabcabcabcabc".to_slice,        # 3 distinct
      "abcdabcdabcdabcd".to_slice,       # 4 distinct
      "abcdeabcdeabcdeabcde".to_slice,   # 5 distinct
      ("0123456789" * 4).to_slice,       # 10 distinct
    ]

    haystack = (("z" * 70) + "e" + ("z" * 40) + "a" + ("z" * 10) + "9").to_slice
    dup_sets.each do |needles|
      expected = reference_find_any_of(haystack, needles)
      backends.each do |backend|
        SIMD.find_any_of(haystack, needles, backend: backend).should eq(expected)
      end
    end
  end

  it "produces zero false positives on shared-nibble traps (0x12/0x34 vs 0x14/0x32) and x^0x80 collision traps" do
    # Exact 5..8 nibble-LUT false-positive traps:
    # Needles have nibbles (1,2), (3,4), (5,6), (7,8), (9,A) -> cross-combinations 0x14, 0x32, 0x58, 0x76, 0x92, 0x1A must NOT match!
    exact_needles = Bytes[0x12_u8, 0x34_u8, 0x56_u8, 0x78_u8, 0x9a_u8]
    traps = Bytes[0x14_u8, 0x32_u8, 0x58_u8, 0x76_u8, 0x92_u8, 0x1a_u8, 0x36_u8, 0x54_u8]

    [16, 31, 32, 64, 97, 131].each do |len|
      hay = Bytes.new(len) { |i| traps[i % traps.size] }
      backends.each do |backend|
        SIMD.find_any_of(hay, exact_needles, backend: backend).should be_nil
      end

      # Now place a real needle at the very last byte after all trap blocks
      hay[len - 1] = 0x9a_u8
      backends.each do |backend|
        SIMD.find_any_of(hay, exact_needles, backend: backend).should eq(len - 1)
      end
    end

    # Verified 9..255 nibble-LUT x^0x80 collision traps:
    # Needles include 0x41 ('A') and 0xC2 (high nibble 0xC), plus 7 others ->
    # byte 0xC1 (0x41 ^ 0x80) triggers the nibble prefilter (lo_lut[1] has bucket 4, hi_lut[0xC] has bucket 4)
    # and MUST be rejected by bitmap verification across multiple chunks!
    verified_needles = Bytes[0x41_u8, 0xc2_u8, 0x12_u8, 0x34_u8, 0x56_u8, 0x78_u8, 0x23_u8, 0x45_u8, 0x67_u8]
    [16, 31, 32, 64, 96, 131].each do |len|
      hay = Bytes.new(len, 0xc1_u8) # Every single byte is a prefilter false positive!
      backends.each do |backend|
        SIMD.find_any_of(hay, verified_needles, backend: backend).should be_nil
      end

      # Place a real match after multiple false-positive vector chunks
      hay[len - 1] = 0x67_u8
      backends.each do |backend|
        SIMD.find_any_of(hay, verified_needles, backend: backend).should eq(len - 1)
      end

      # Place false positives before a real match inside the SAME 16-byte / 32-byte chunk
      if len >= 32
        hay2 = Bytes.new(len, 0xc1_u8)
        hay2[19] = 0x41_u8
        backends.each do |backend|
          SIMD.find_any_of(hay2, verified_needles, backend: backend).should eq(19)
        end
      end
    end
  end

  it "matches Scalar bit-for-bit across an exhaustive 256-byte haystack and slice offsets 0..35" do
    full_256 = Bytes.new(256) { |i| i.to_u8 }
    needle_sets = [
      Bytes[0x00_u8, 0x41_u8, 0x7f_u8, 0x80_u8, 0xff_u8],                                     # 5 (exact)
      Bytes[0x12_u8, 0x34_u8, 0x56_u8, 0x78_u8, 0x92_u8, 0xb4_u8, 0xd6_u8, 0xf8_u8],          # 8 (exact + x^0x80 pairs)
      Bytes[0x41_u8, 0xc1_u8, 0x42_u8, 0x83_u8, 0x14_u8, 0x95_u8, 0x26_u8, 0xa7_u8, 0xf9_u8], # 9 (verified + x^0x80)
      Bytes.new(16) { |i| (0x80 + i * 7).to_u8 },                                             # 16 (verified, high bytes)
    ]

    needle_sets.each do |needles|
      (0..35).each do |start|
        slice = full_256[start, full_256.size - start]
        expected = SIMD.find_any_of(slice, needles, backend: SIMD::Backend::Scalar)
        backends.each do |backend|
          SIMD.find_any_of(slice, needles, backend: backend).should eq(expected)
        end
      end
    end
  end
end

describe "RT5 negative-length slice guards in byte_search" do
  backends = SIMD.supported_backends + [SIMD::Backend::Auto]
  neg1 = Bytes.new(Pointer(UInt8).null, -1)
  neg_min = Bytes.new(Pointer(UInt8).null, Int32::MIN)
  neg_slices = [neg1, neg_min]

  it "rejects negative-length slices in SIMD.find_byte_range before early returns (RT5-02)" do
    backends.each do |backend|
      neg_slices.each do |neg|
        expect_raises(ArgumentError, /SIMD length must be non-negative/) do
          SIMD.find_byte_range(neg, 0_u8, 255_u8, backend: backend)
        end
        expect_raises(ArgumentError, /SIMD length must be non-negative/) do
          SIMD.find_byte_range(neg, 65_u8, 65_u8, backend: backend)
        end
        expect_raises(ArgumentError, /SIMD length must be non-negative/) do
          SIMD.find_byte_range(neg, 65_u8, 90_u8, backend: backend)
        end
      end
    end
  end

  it "rejects negative-length slices in SIMD.count_byte_range before early returns (RT5-03)" do
    backends.each do |backend|
      neg_slices.each do |neg|
        expect_raises(ArgumentError, /SIMD length must be non-negative/) do
          SIMD.count_byte_range(neg, 0_u8, 255_u8, backend: backend)
        end
        expect_raises(ArgumentError, /SIMD length must be non-negative/) do
          SIMD.count_byte_range(neg, 65_u8, 65_u8, backend: backend)
        end
        expect_raises(ArgumentError, /SIMD length must be non-negative/) do
          SIMD.count_byte_range(neg, 65_u8, 90_u8, backend: backend)
        end
      end
    end
  end

  it "rejects negative-length haystack and needles in SIMD.find_any_of across all bypass paths (RT5-04)" do
    all_256 = Bytes.new(256) { |i| i.to_u8 }
    non_empty = "hello world 1234567890".to_slice

    backends.each do |backend|
      neg_slices.each do |neg|
        expect_raises(ArgumentError, /SIMD length must be non-negative/) do
          SIMD.find_any_of(neg, Bytes.empty, backend: backend)
        end
        expect_raises(ArgumentError, /SIMD length must be non-negative/) do
          SIMD.find_any_of(Bytes.empty, neg, backend: backend)
        end
        expect_raises(ArgumentError, /SIMD length must be non-negative/) do
          SIMD.find_any_of(non_empty, neg, backend: backend)
        end
        expect_raises(ArgumentError, /SIMD length must be non-negative/) do
          SIMD.find_any_of(neg, all_256, backend: backend)
        end
      end
    end
  end

  it "rejects negative-length slices in SIMD.equal_bytes? before length equality check (RT5-05)" do
    one_byte = Bytes[1_u8]

    backends.each do |backend|
      neg_slices.each do |neg|
        expect_raises(ArgumentError, /SIMD length must be non-negative/) do
          SIMD.equal_bytes?(neg, one_byte, backend: backend)
        end
        expect_raises(ArgumentError, /SIMD length must be non-negative/) do
          SIMD.equal_bytes?(one_byte, neg, backend: backend)
        end
        expect_raises(ArgumentError, /SIMD length must be non-negative/) do
          SIMD.equal_bytes?(neg, neg, backend: backend)
        end
      end
      expect_raises(ArgumentError, /SIMD length must be non-negative/) do
        SIMD.equal_bytes?(neg1, neg_min, backend: backend)
      end
      expect_raises(ArgumentError, /SIMD length must be non-negative/) do
        SIMD.equal_bytes?(neg_min, neg1, backend: backend)
      end
    end
  end
end
