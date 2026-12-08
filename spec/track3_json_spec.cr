require "json"
require "./spec_helper"
require "./support/guard_page"

private module Track3JSONOracle
  # Exact sequential bit-by-bit reference for backslash escaping (R10).
  def self.find_escaped_ref(bs_bits : UInt64, prev_escaped : UInt64) : {UInt64, UInt64}
    escaped = 0_u64
    cur = prev_escaped & 1_u64
    64.times do |i|
      escaped |= (cur << i)
      is_bs = (bs_bits >> i) & 1_u64
      cur = is_bs & (cur ^ 1_u64)
    end
    {escaped, cur}
  end

  # Independent byte-by-byte Stage-1 reference oracle.
  def self.index_structural_ref(src : Bytes, *, validate_utf8 : Bool = true) : Array(UInt32)
    if validate_utf8
      raise SIMD::JSON::Error.new("invalid UTF-8") unless String.new(src).valid_encoding?
    end

    out = [] of UInt32
    in_string = false
    escaped = false
    in_scalar = false

    src.each_with_index do |b, idx|
      if in_string
        if b < 0x20_u8
          raise SIMD::JSON::Error.new("unescaped control character in JSON string")
        end
        if escaped
          escaped = false
        elsif b == 0x5c_u8 # '\\'
          escaped = true
        elsif b == 0x22_u8 # '"'
          in_string = false
        end
        in_scalar = false
      else
        if b == 0x22_u8 # '"'
          out << idx.to_u32
          in_string = true
          escaped = false
          in_scalar = false
        elsif b == 0x7b_u8 || b == 0x7d_u8 || b == 0x5b_u8 || b == 0x5d_u8 || b == 0x3a_u8 || b == 0x2c_u8
          out << idx.to_u32
          in_scalar = false
        elsif b == 0x20_u8 || b == 0x09_u8 || b == 0x0a_u8 || b == 0x0d_u8
          in_scalar = false
        else
          unless in_scalar
            out << idx.to_u32
            in_scalar = true
          end
        end
      end
    end

    raise SIMD::JSON::Error.new("unclosed JSON string") if in_string
    out
  end
end

# Auto and every explicit backend this CPU accepts, SSE41, AVX512 and SVE
# included: an explicit backend runs the best classifier at or below its
# tier, at every length (docs/PLAN.md D4).
private def json_active_backends : Array(SIMD::Backend)
  [SIMD::Backend::Auto] + explicit_backends
end

private def assert_json_parity(src : Bytes, *, validate_utf8 : Bool = true, label : String = "")
  expected = Track3JSONOracle.index_structural_ref(src, validate_utf8: validate_utf8)
  canary = 0xdead_beef_u32

  json_active_backends.each do |backend|
    # Tight-fit dst
    tight = Slice(UInt32).new(expected.size, canary)
    written = SIMD::JSON.index_structural(tight, src, validate_utf8: validate_utf8, backend: backend)
    written.should eq(expected.size), "count mismatch (#{label}, backend=#{backend})"
    tight.to_a.should eq(expected), "offsets mismatch (#{label}, backend=#{backend})"

    # Over-sized dst with canary tail (R8)
    extra = 17
    wide = Slice(UInt32).new(expected.size + extra, canary)
    written2 = SIMD::JSON.index_structural(wide, src, validate_utf8: validate_utf8, backend: backend)
    written2.should eq(expected.size), "wide count mismatch (#{label}, backend=#{backend})"
    wide[0, written2].to_a.should eq(expected), "wide offsets mismatch (#{label}, backend=#{backend})"
    extra.times do |j|
      wide[written2 + j].should eq(canary), "tail canary clobbered at #{written2 + j} (#{label}, backend=#{backend})"
    end

    # Convenience copy wrapper
    copied = SIMD::JSON.index_structural_copy(src, validate_utf8: validate_utf8, backend: backend)
    copied.to_a.should eq(expected), "copy mismatch (#{label}, backend=#{backend})"
  end
end

describe "SIMD::JSON Stage-1 structural indexer" do
  describe "R10 backslash escape carry formula (find_escaped)" do
    it "matches sequential reference across all 16-bit patterns placed at low and high block edges" do
      {0_u64, 1_u64}.each do |prev|
        65536.times do |pat|
          p64 = pat.to_u64
          # Low 16 bits
          SIMD::JSON.find_escaped(p64, prev).should eq(Track3JSONOracle.find_escaped_ref(p64, prev))
          # High 16 bits (exercises bit 63 carry boundary)
          hi = p64 << 48
          SIMD::JSON.find_escaped(hi, prev).should eq(Track3JSONOracle.find_escaped_ref(hi, prev))
          # Replicated across all 64 bits
          rep = p64 | (p64 << 16) | (p64 << 32) | (p64 << 48)
          SIMD::JSON.find_escaped(rep, prev).should eq(Track3JSONOracle.find_escaped_ref(rep, prev))
        end
      end
    end

    it "matches sequential reference on all-1s, alternating runs, and multi-block carry handoffs" do
      edge_masks = [
        0x0000_0000_0000_0000_u64,
        0xFFFF_FFFF_FFFF_FFFF_u64,
        0x5555_5555_5555_5555_u64,
        0xAAAA_AAAA_AAAA_AAAA_u64,
        0x8000_0000_0000_0000_u64,
        0xC000_0000_0000_0000_u64,
        0xE000_0000_0000_0000_u64,
        0x7FFF_FFFF_FFFF_FFFF_u64,
        0xFFFF_FFFF_FFFF_FFFE_u64,
        0x0000_0000_0000_0001_u64,
      ]

      edge_masks.each do |m1|
        edge_masks.each do |m2|
          {0_u64, 1_u64}.each do |prev0|
            e1, c1 = SIMD::JSON.find_escaped(m1, prev0)
            re1, rc1 = Track3JSONOracle.find_escaped_ref(m1, prev0)
            {e1, c1}.should eq({re1, rc1})

            e2, c2 = SIMD::JSON.find_escaped(m2, c1)
            re2, rc2 = Track3JSONOracle.find_escaped_ref(m2, rc1)
            {e2, c2}.should eq({re2, rc2})
          end
        end
      end
    end
  end

  describe "core JSON constructs and ::JSON stdlib interoperability (A4)" do
    it "indexes empty, whitespace-only, primitives, strings, and nested objects/arrays" do
      samples = [
        "",
        "   \t\r\n  ",
        "null",
        "true",
        "false",
        "0",
        "-12345.6789e+10",
        "\"\"",
        "\"hello world\"",
        "{}",
        "[]",
        "{\"a\":1,\"b\":true,\"c\":false,\"d\":null,\"e\":[-1,0,3.14,\"x\"]}",
        "{\n  \"users\": [\n    {\"id\": 1, \"name\": \"Alice\", \"active\": true, \"score\": 99.5},\n    {\"id\": 2, \"name\": \"Bob\", \"active\": false, \"score\": null}\n  ],\n  \"meta\": {\"count\": 2, \"tags\": [\"simd\", \"json\", \"stage1\"]}\n}",
      ]

      samples.each_with_index do |s, idx|
        unless s.strip.empty?
          # Verify valid JSON via stdlib ::JSON (A4)
          ::JSON.parse(s).should_not be_nil
        end
        assert_json_parity(s.to_slice, label: "sample_#{idx}")

        # Verify String overload matches Bytes overload
        expected = Track3JSONOracle.index_structural_ref(s.to_slice)
        json_active_backends.each do |backend|
          dst = Slice(UInt32).new(expected.size + 4, 0xaaaa_aaaa_u32)
          n = SIMD::JSON.index_structural(dst, s, backend: backend)
          n.should eq(expected.size)
          dst[0, n].to_a.should eq(expected)
          SIMD::JSON.index_structural_copy(s, backend: backend).to_a.should eq(expected)
        end
      end
    end

    it "handles primitive tokens crossing 64-byte block boundaries" do
      # Number and keyword spanning offset 63->64 and 127->128
      (55..70).each do |pad|
        s = (" " * pad) + "1234567890.123456789"
        ::JSON.parse(s).should_not be_nil
        assert_json_parity(s.to_slice, label: "cross_64_num_pad_#{pad}")
      end

      (120..132).each do |pad|
        s = "[" + (" " * pad) + "true,false,null,42]"
        ::JSON.parse(s).should_not be_nil
        assert_json_parity(s.to_slice, label: "cross_128_kw_pad_#{pad}")
      end
    end
  end

  describe "backslash runs across 64-byte block boundaries" do
    it "handles backslash runs of lengths 0, 1, 2, 3, 62, 63, 64, 65, 66, 127, 128 at block boundaries" do
      run_lengths = [0, 1, 2, 3, 62, 63, 64, 65, 66, 127, 128]
      # Test several lead paddings so the end of the backslash run lands right before,
      # on, and right after 64B and 128B boundaries.
      paddings = [0, 1, 2, 60, 61, 62, 63, 64, 65]

      run_lengths.each do |bs_len|
        paddings.each do |pad|
          # For odd bs_len, the quote right after the run is escaped, so follow with a real closing quote.
          # For even bs_len, the quote right after the run closes the string!
          tail_quote = bs_len.odd? ? "\\\"end\"" : "\"tail\":1"
          json = if bs_len.odd?
                   (" " * pad) + "{\"" + ("\\" * bs_len) + "\"x\":1}"
                 else
                   (" " * pad) + "{\"" + ("\\" * bs_len) + "\":1}"
                 end
          # Note: when bs_len is odd, the `\"` after the run is escaped; the quote after `x` closes the key.
          # Make sure our odd case is valid JSON: `{"<bs_len backslashes>"x":1}` -> key has escaped quote + x.
          if bs_len.odd?
            # In valid JSON, `\"` is an escaped quote; wait: an odd number of backslashes before `"`
            # is (bs_len-1)/2 literal backslashes followed by `\"` (escaped quote).
            ::JSON.parse(json).should_not be_nil
          else
            ::JSON.parse(json).should_not be_nil
          end
          assert_json_parity(json.to_slice, label: "bs_len=#{bs_len}_pad=#{pad}")

          # Also test an escaped quote followed by structural characters inside the string
          if bs_len.odd?
            json2 = (" " * pad) + "[\"" + ("\\" * bs_len) + "\"{[,:]}end\",42]"
            ::JSON.parse(json2).should_not be_nil
            assert_json_parity(json2.to_slice, label: "bs_odd_ops_len=#{bs_len}_pad=#{pad}")
          end
          _ = tail_quote
        end
      end
    end
  end

  describe "non-ASCII UTF-8 bytes inside strings (R15)" do
    it "never misclassifies 0x80..0xFF UTF-8 sequences as structural or control characters" do
      # Includes 2-byte (é, ñ, Ω), 3-byte (日本語, €, —), and 4-byte (🚀, 𝄞) UTF-8 chars
      # covering high bytes across 0x80..0xF4, including low nibbles matching 0x09,0x0A,0x0C,0x0D,0x0B.
      utf8_payload = "café naïve Ω 日本語 € — 🚀 𝄞 𐍈 \u{0080}\u{00A0}\u{07FF}\u{0800}\u{FFFF}\u{10FFFF}"
      (0..65).each do |pad|
        s = (" " * pad) + "{\"k\":\"#{utf8_payload}\",\"n\":123}"
        ::JSON.parse(s).should_not be_nil
        assert_json_parity(s.to_slice, label: "utf8_pad_#{pad}")
      end
    end
  end

  describe "error handling, tail padding (R12), and atomicity (R16)" do
    it "rejects unclosed strings at EOF across full-block and < 64-byte tail lengths" do
      unclosed_cases = [
        "\"",
        "\"abc",
        "{\"a\":\"unclosed",
        "{\"a\":\"unclosed\\\"",            # trailing escaped quote keeps string open
        (" " * 63) + "\"",                  # opening quote at byte 63 (exact 64B block)
        (" " * 64) + "\"abc",               # opening quote in < 64B tail
        "{\"k\":\"" + ("a" * 58),           # exact 64 bytes, unclosed
        "{\"k\":\"" + ("a" * 59),           # 65 bytes (tail = 1), unclosed
        "{\"k\":\"" + ("a" * 120) + "\\\"", # > 128 bytes, ends with escaped quote
      ]

      unclosed_cases.each do |s|
        json_active_backends.each do |backend|
          dst = Slice(UInt32).new(s.bytesize + 8, 0_u32)
          expect_raises(SIMD::JSON::Error, /unclosed/) do
            SIMD::JSON.index_structural(dst, s, backend: backend)
          end
        end
      end
    end

    it "rejects unescaped control characters (< 0x20) inside strings while allowing whitespace outside" do
      # Every control byte 0x00..0x1F inside a string must raise SIMD::JSON::Error
      (0x00_u8..0x1f_u8).each do |ctrl|
        # Place both in first 64B block and in < 64B tail after a 64B block
        [0, 64].each do |pad|
          buf = Bytes.new(pad + 6)
          pad.times { |i| buf[i] = 0x20_u8 }
          buf[pad + 0] = '"'.ord.to_u8
          buf[pad + 1] = 'a'.ord.to_u8
          buf[pad + 2] = ctrl
          buf[pad + 3] = 'b'.ord.to_u8
          buf[pad + 4] = '"'.ord.to_u8
          buf[pad + 5] = ' '.ord.to_u8

          json_active_backends.each do |backend|
            dst = Slice(UInt32).new(16, 0_u32)
            expect_raises(SIMD::JSON::Error, /control/) do
              SIMD::JSON.index_structural(dst, buf, backend: backend)
            end
          end
        end
      end

      # Whitespace (0x09, 0x0A, 0x0D, 0x20) outside strings is valid
      ws_json = "\t\r\n {\t\"k\"\n:\r 123\t}\r\n "
      ::JSON.parse(ws_json).should_not be_nil
      assert_json_parity(ws_json.to_slice, label: "ws_outside_strings")
    end

    it "enforces upfront UTF-8 atomicity: leaves dst completely untouched on invalid UTF-8 (R16)" do
      # Valid 64-byte JSON prefix followed by invalid UTF-8 byte (0xFF) in block 2
      prefix = "{\"alpha\":1,\"beta\":2,\"gamma\":3,\"delta\":4,\"epsilon\":5,\"zeta\":\"ok\"}"
      invalid = Bytes.new(prefix.bytesize + 10)
      invalid.copy_from(prefix.to_unsafe, prefix.bytesize)
      invalid[prefix.bytesize] = ' '.ord.to_u8
      invalid[prefix.bytesize + 1] = '"'.ord.to_u8
      invalid[prefix.bytesize + 2] = 0xff_u8
      invalid[prefix.bytesize + 3] = '"'.ord.to_u8
      (4...10).each { |i| invalid[prefix.bytesize + i] = ' '.ord.to_u8 }

      canary = 0xcafe_babe_u32
      json_active_backends.each do |backend|
        dst = Slice(UInt32).new(64, canary)
        expect_raises(SIMD::JSON::Error, /UTF-8/) do
          SIMD::JSON.index_structural(dst, invalid, validate_utf8: true, backend: backend)
        end
        # Atomicity: dst must be completely untouched!
        dst.all? { |v| v == canary }.should be_true

        # With validate_utf8: false, indexing succeeds
        written = SIMD::JSON.index_structural(dst, invalid, validate_utf8: false, backend: backend)
        written.should eq(Track3JSONOracle.index_structural_ref(invalid, validate_utf8: false).size)
      end
    end

    it "rejects undersized dst, read-only dst and overlapping dst/src (R11, R16)" do
      src = "{\"a\":1,\"b\":[2,3,4]}".to_slice
      expected_count = Track3JSONOracle.index_structural_ref(src).size

      json_active_backends.each do |backend|
        # Undersized dst
        small_dst = Slice(UInt32).new(expected_count - 1, 0_u32)
        expect_raises(ArgumentError, /too small/) do
          SIMD::JSON.index_structural(small_dst, src, backend: backend)
        end

        # Read-only dst (even with empty src, R16)
        ro_dst = Slice(UInt32).new(Pointer(UInt32).new(0x1000_u64), 4, read_only: true)
        expect_raises(ArgumentError, /read-only/) do
          SIMD::JSON.index_structural(ro_dst, Bytes.empty, backend: backend)
        end

        # Overlapping dst and src (same backing memory)
        backing = Bytes.new(64, ' '.ord.to_u8)
        backing[0] = '{'.ord.to_u8
        backing[1] = '}'.ord.to_u8
        overlap_dst = Slice(UInt32).new(backing.to_unsafe.as(Pointer(UInt32)), 16)
        expect_raises(ArgumentError, /overlap/) do
          SIMD::JSON.index_structural(overlap_dst, backing, backend: backend)
        end
      end
    end

    # Each call also has a bad argument (a read-only, overlapping or undersized
    # `dst`, or invalid UTF-8); the backend is reported first.
    it "rejects every explicit backend this CPU lacks, before any argument check" do
      src = "{\"a\":1}".to_slice
      backing = Bytes.new(64, ' '.ord.to_u8)
      overlap = Slice(UInt32).new(backing.to_unsafe.as(Pointer(UInt32)), 16)
      read_only = Slice(UInt32).new(Pointer(UInt32).new(0x1000_u64), 4, read_only: true)
      [SIMD::Backend::SSE2, SIMD::Backend::SSE41, SIMD::Backend::AVX2, SIMD::Backend::AVX512, SIMD::Backend::NEON, SIMD::Backend::SVE].each do |backend|
        next if SIMD::CPU.supported?(backend)
        expect_raises(ArgumentError, /unsupported SIMD backend/) { SIMD::JSON.index_structural(Slice(UInt32).new(4), Bytes.empty, backend: backend) }
        expect_raises(ArgumentError, /unsupported SIMD backend/) { SIMD::JSON.index_structural(read_only, src, backend: backend) }
        expect_raises(ArgumentError, /unsupported SIMD backend/) { SIMD::JSON.index_structural(overlap, backing, backend: backend) }
        expect_raises(ArgumentError, /unsupported SIMD backend/) { SIMD::JSON.index_structural(Slice(UInt32).new(1), src, backend: backend) }
        expect_raises(ArgumentError, /unsupported SIMD backend/) { SIMD::JSON.index_structural_copy(Bytes[0x22, 0xff, 0x22], backend: backend) }
      end
    end
  end

  # docs/PLAN.md D8: a traced call reports each selection once, not once per
  # 64-byte block; the prefix-XOR event's `n` is the number of masks.
  describe "dispatch events" do
    it "selects the classifier and the prefix-XOR kernel once per call, whatever the length" do
      doc = %({"a": [1, "x\\"y"], "b": null})
      json_active_backends.each do |backend|
        word = SIMD::CPU.capture_dispatch { SIMD.prefix_xor(1_u64, backend: backend) }
        [1, 64, 65, 4096].each do |n|
          src = Bytes.new(n, ' '.ord.to_u8)
          if n >= doc.bytesize
            src.copy_from(doc.to_slice)
          else
            src[0] = '1'.ord.to_u8
          end
          {true, false}.each do |validate|
            events = SIMD::CPU.capture_dispatch { SIMD::JSON.index_structural_copy(src, validate_utf8: validate, backend: backend) }
            ops = ["JSON.index_structural", "SIMD.prefix_xor"]
            ops.unshift("UTF8.valid?") if validate
            events.map(&.op).should eq(ops), "n=#{n} backend=#{backend} validate_utf8=#{validate}"
            events.last.n.should eq((n + 63) // 64)
            events.last.ran.should eq(word[0].ran)
          end
        end
      end
    end
  end

  # Every full 64-byte block is read in place and the tail through a padded
  # copy, so no classifier may touch a byte outside `src` or `dst`.
  describe "guard pages" do
    it "never reads or writes outside src or dst at any backend, at block and tail lengths" do
      source = ("[1, \"a\\\"b\", {\"k\": true}, null, -2.5e3]\n" * 8).to_slice
      lengths = (0..70).to_a + [127, 128, 129, 191, 192, 193]
      SIMDTestSupport.with_guarded_start do |src_start|
        SIMDTestSupport.with_guarded_end do |src_end|
          SIMDTestSupport.with_guarded_start do |dst_start|
            SIMDTestSupport.with_guarded_end do |dst_end|
              lengths.each do |n|
                # A prefix that ends inside a string would be rejected, so the
                # input is the longest accepted prefix, padded with spaces to n.
                input = Bytes.new(n, 0x20_u8)
                m = n
                while (Track3JSONOracle.index_structural_ref(source[0, m]) rescue nil).nil?
                  m -= 1
                end
                input.copy_from(source.to_unsafe, m)
                expected = Track3JSONOracle.index_structural_ref(input)
                {src_start, src_end - n}.each do |src_ptr|
                  src = Bytes.new(src_ptr, n)
                  src.copy_from(input)
                  {dst_start, dst_end - expected.size * 4}.each do |dst_ptr|
                    dst = Slice(UInt32).new(dst_ptr.as(Pointer(UInt32)), expected.size)
                    json_active_backends.each do |backend|
                      dst.fill(0xdead_beef_u32)
                      SIMD::JSON.index_structural(dst, src, backend: backend).should eq(expected.size)
                      dst.to_a.should eq(expected), "n=#{n} backend=#{backend}"
                    end
                  end
                end
              end
            end
          end
        end
      end
    end
  end
end
