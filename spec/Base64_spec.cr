require "base64"
require "./spec-helper"
require "./support/guard-page"

# Auto and every explicit backend this CPU accepts, SSE41, AVX512 and SVE
# included: an explicit backend runs the best kernel at or below its tier, at
# every length (docs/PLAN.md D4).
private def active_base64_backends : Array(SIMD::Backend)
  [SIMD::Backend::Auto] + explicit_backends
end

# `n` bytes that start right after (at_end false) or end right before
# (at_end true) an inaccessible page.
private def base64_guard_slice(ptr : UInt8*, n : Int32, at_end : Bool) : Bytes
  Bytes.new(at_end ? ptr - n : ptr, n)
end

private def with_base64_guards(& : UInt8*, UInt8*, Bool ->)
  Test::Support.with_guarded_start do |p1|
    Test::Support.with_guarded_start do |p2|
      yield p1, p2, false
    end
  end
  Test::Support.with_guarded_end do |p1|
    Test::Support.with_guarded_end do |p2|
      yield p1, p2, true
    end
  end
end

private def std_alphabet_bytes : Bytes
  "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/".to_slice
end

private def url_alphabet_bytes : Bytes
  "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_".to_slice
end

describe SIMD::Base64 do
  describe "backends" do
    # Each call also has a bad argument (a destination too small, or a
    # length of 1 mod 4); the backend is reported first.
    it "rejects every explicit backend this CPU lacks, before any argument check" do
      [SIMD::Backend::SSE2, SIMD::Backend::SSE41, SIMD::Backend::AVX2, SIMD::Backend::AVX512, SIMD::Backend::NEON, SIMD::Backend::SVE].each do |backend|
        next if SIMD::CPU.supported?(backend)
        small = Bytes.new(1)
        src = Bytes.new(3, 'A'.ord.to_u8)
        bad = "AAAAA".to_slice
        expect_raises(ArgumentError, /unsupported SIMD backend/) { SIMD::Base64.encode(small, src, backend: backend) }
        expect_raises(ArgumentError, /unsupported SIMD backend/) { SIMD::Base64.encode_urlsafe(small, src, backend: backend) }
        expect_raises(ArgumentError, /unsupported SIMD backend/) { SIMD::Base64.decode(small, bad, backend: backend) }
        expect_raises(ArgumentError, /unsupported SIMD backend/) { SIMD::Base64.decode_urlsafe(small, bad, backend: backend) }
        expect_raises(ArgumentError, /unsupported SIMD backend/) { SIMD::Base64.encode_to_string(src, backend: backend) }
        expect_raises(ArgumentError, /unsupported SIMD backend/) { SIMD::Base64.decode_to_bytes(bad, backend: backend) }
      end
    end
  end

  describe "size helpers" do
    it "computes exact encoded_size for padded and unpadded outputs" do
      SIMD::Base64.encoded_size(0, padding: true).should eq(0)
      SIMD::Base64.encoded_size(0, padding: false).should eq(0)
      SIMD::Base64.encoded_size(1, padding: true).should eq(4)
      SIMD::Base64.encoded_size(1, padding: false).should eq(2)
      SIMD::Base64.encoded_size(2, padding: true).should eq(4)
      SIMD::Base64.encoded_size(2, padding: false).should eq(3)
      SIMD::Base64.encoded_size(3, padding: true).should eq(4)
      SIMD::Base64.encoded_size(3, padding: false).should eq(4)
      SIMD::Base64.encoded_size(48, padding: true).should eq(64)
      SIMD::Base64.encoded_size(49, padding: false).should eq(66)
      # Largest non-overflowing unpadded input: (1_610_612_735 // 3) * 4 + 3 == Int32::MAX
      SIMD::Base64.encoded_size(1_610_612_735, padding: false).should eq(Int32::MAX)
    end

    it "computes max_decoded_size accurately" do
      SIMD::Base64.max_decoded_size(0).should eq(0)
      SIMD::Base64.max_decoded_size(2).should eq(3)
      SIMD::Base64.max_decoded_size(4).should eq(3)
      SIMD::Base64.max_decoded_size(64).should eq(48)
      SIMD::Base64.max_decoded_size(Int32::MAX).should eq(1_610_612_736)
    end

    it "rejects negative lengths with ArgumentError and overflows with OverflowError" do
      expect_raises(ArgumentError) { SIMD::Base64.encoded_size(-1) }
      expect_raises(ArgumentError) { SIMD::Base64.encoded_size(-1, padding: false) }
      expect_raises(ArgumentError) { SIMD::Base64.max_decoded_size(-1) }

      # 1_610_612_734 padded -> 2_147_483_648 > Int32::MAX
      # 1_610_612_736 unpadded -> 2_147_483_648 > Int32::MAX
      expect_raises(OverflowError) { SIMD::Base64.encoded_size(1_610_612_734, padding: true) }
      expect_raises(OverflowError) { SIMD::Base64.encoded_size(1_610_612_736, padding: false) }
      expect_raises(OverflowError) { SIMD::Base64.encoded_size(Int32::MAX, padding: true) }
      expect_raises(OverflowError) { SIMD::Base64.encoded_size(Int32::MAX, padding: false) }
    end
  end

  describe "round-trip encode & decode across lengths 0..300" do
    it "matches ::Base64.strict_encode and round-trips Standard Base64 (padded & unpadded) across all active backends" do
      active_base64_backends.each do |backend|
        (0..300).each do |len|
          raw = Fixture.bytes(len, seed: 0x1020_3040_u32 &+ len.to_u32)
          expected_padded = ::Base64.strict_encode(raw)
          expected_unpadded = expected_padded.rstrip('=')

          # Padded encode with tight-fit dst
          enc_len = SIMD::Base64.encoded_size(len, padding: true)
          enc_buf = Bytes.new(enc_len)
          written = SIMD::Base64.encode(enc_buf, raw, padding: true, backend: backend)
          written.should eq(enc_len)
          String.new(enc_buf).should eq(expected_padded)

          # Padded decode with tight-fit dst
          dec_buf = Bytes.new(len)
          dec_written = SIMD::Base64.decode(dec_buf, enc_buf, backend: backend)
          dec_written.should eq(len)
          dec_buf.should eq(raw)

          # Unpadded encode with tight-fit dst
          unpad_len = SIMD::Base64.encoded_size(len, padding: false)
          unpad_buf = Bytes.new(unpad_len)
          written_unpad = SIMD::Base64.encode(unpad_buf, raw, padding: false, backend: backend)
          written_unpad.should eq(unpad_len)
          String.new(unpad_buf).should eq(expected_unpadded)

          # Unpadded decode with tight-fit dst
          dec_unpad = Bytes.new(len)
          dec_unpad_written = SIMD::Base64.decode(dec_unpad, unpad_buf, backend: backend)
          dec_unpad_written.should eq(len)
          dec_unpad.should eq(raw)
        end
      end
    end

    it "matches ::Base64.urlsafe_encode and round-trips URL-safe Base64 (padded & unpadded) across all active backends" do
      active_base64_backends.each do |backend|
        (0..300).each do |len|
          raw = Fixture.bytes(len, seed: 0x9988_7766_u32 &+ len.to_u32)
          expected_padded = ::Base64.urlsafe_encode(raw, padding: true)
          expected_unpadded = ::Base64.urlsafe_encode(raw, padding: false)

          # Padded URL-safe encode and decode
          enc_len = SIMD::Base64.encoded_size(len, padding: true)
          enc_buf = Bytes.new(enc_len)
          written = SIMD::Base64.encode_urlsafe(enc_buf, raw, padding: true, backend: backend)
          written.should eq(enc_len)
          String.new(enc_buf).should eq(expected_padded)

          dec_buf = Bytes.new(len)
          dec_written = SIMD::Base64.decode_urlsafe(dec_buf, enc_buf, backend: backend)
          dec_written.should eq(len)
          dec_buf.should eq(raw)

          # Unpadded URL-safe encode and decode
          unpad_len = SIMD::Base64.encoded_size(len, padding: false)
          unpad_buf = Bytes.new(unpad_len)
          written_unpad = SIMD::Base64.encode_urlsafe(unpad_buf, raw, padding: false, backend: backend)
          written_unpad.should eq(unpad_len)
          String.new(unpad_buf).should eq(expected_unpadded)

          dec_unpad = Bytes.new(len)
          dec_unpad_written = SIMD::Base64.decode_urlsafe(dec_unpad, unpad_buf, backend: backend)
          dec_unpad_written.should eq(len)
          dec_unpad.should eq(raw)
        end
      end
    end

    it "supports allocating convenience wrappers encode_to_string and decode_to_bytes" do
      active_base64_backends.each do |backend|
        [0, 1, 2, 3, 15, 24, 48, 65, 130].each do |len|
          raw = Fixture.bytes(len, seed: 0xCAFE_BABE_u32 &+ len.to_u32)

          s_std = SIMD::Base64.encode_to_string(raw, urlsafe: false, padding: true, backend: backend)
          s_std.should eq(::Base64.strict_encode(raw))
          SIMD::Base64.decode_to_bytes(s_std, urlsafe: false, backend: backend).should eq(raw)
          SIMD::Base64.decode_to_bytes(s_std.to_slice, urlsafe: false, backend: backend).should eq(raw)

          s_url = SIMD::Base64.encode_to_string(raw, urlsafe: true, padding: false, backend: backend)
          s_url.should eq(::Base64.urlsafe_encode(raw, padding: false))
          SIMD::Base64.decode_to_bytes(s_url, urlsafe: true, backend: backend).should eq(raw)
        end
      end
    end
  end

  describe "exhaustive 256-byte character validation in every position" do
    it "validates all 256 byte values in every quad position for Standard Base64 (SIMD body & scalar tail)" do
      valid_set = std_alphabet_bytes.to_a
      # Test both 8-byte scalar body (mutating quad 0 so trailing '=' isn't valid padding)
      # and 64-byte SIMD body (mutating quad 14, inside AVX-512VBMI/AVX2/SSSE3/NEON body).
      [{8, 0}, {64, 56}].each do |block_len, base_pos|
        active_base64_backends.each do |backend|
          src = Bytes.new(block_len, 'A'.ord.to_u8)
          dst = Bytes.new((block_len // 4) * 3)

          4.times do |lane|
            pos = base_pos + lane
            256.times do |byte_val|
              src.fill('A'.ord.to_u8)
              src[pos] = byte_val.to_u8
              if valid_set.includes?(byte_val.to_u8)
                idx = valid_set.index!(byte_val.to_u8)
                written = SIMD::Base64.decode(dst, src, backend: backend)
                written.should eq(dst.size)
                out_off = (pos // 4) * 3
                expected_24 = idx << (18 - lane * 6)
                dst[out_off].should eq(((expected_24 >> 16) & 0xFF).to_u8)
                dst[out_off + 1].should eq(((expected_24 >> 8) & 0xFF).to_u8)
                dst[out_off + 2].should eq((expected_24 & 0xFF).to_u8)
              else
                expect_raises(SIMD::Base64::Error) do
                  SIMD::Base64.decode(dst, src, backend: backend)
                end
              end
            end
          end
        end
      end
    end

    it "validates all 256 byte values in every quad position for URL-safe Base64 (SIMD body & scalar tail)" do
      valid_set = url_alphabet_bytes.to_a
      [{8, 0}, {64, 56}].each do |block_len, base_pos|
        active_base64_backends.each do |backend|
          src = Bytes.new(block_len, 'A'.ord.to_u8)
          dst = Bytes.new((block_len // 4) * 3)

          4.times do |lane|
            pos = base_pos + lane
            256.times do |byte_val|
              src.fill('A'.ord.to_u8)
              src[pos] = byte_val.to_u8
              if valid_set.includes?(byte_val.to_u8)
                idx = valid_set.index!(byte_val.to_u8)
                written = SIMD::Base64.decode_urlsafe(dst, src, backend: backend)
                written.should eq(dst.size)
                out_off = (pos // 4) * 3
                expected_24 = idx << (18 - lane * 6)
                dst[out_off].should eq(((expected_24 >> 16) & 0xFF).to_u8)
                dst[out_off + 1].should eq(((expected_24 >> 8) & 0xFF).to_u8)
                dst[out_off + 2].should eq((expected_24 & 0xFF).to_u8)
              else
                expect_raises(SIMD::Base64::Error) do
                  SIMD::Base64.decode_urlsafe(dst, src, backend: backend)
                end
              end
            end
          end
        end
      end
    end
  end

  describe "strict canonical trailing bits, malformed padding, and invalid lengths" do
    it "rejects non-canonical trailing padding bits (padded and unpadded)" do
      invalid_canonical = [
        "AB==",
        "AB",
        "AC==",
        "AP==",
        "A/==",
        "AAB=",
        "AAB",
        "AAC=",
        "AAD=",
        "AA/=",
        ("AAAA" * 16) + "AB==",
        ("AAAA" * 16) + "AAB=",
      ]
      active_base64_backends.each do |backend|
        invalid_canonical.each do |bad|
          dst = Bytes.new(SIMD::Base64.max_decoded_size(bad.bytesize))
          expect_raises(SIMD::Base64::Error) do
            SIMD::Base64.decode(dst, bad.to_slice, backend: backend)
          end
        end
      end

      # Valid canonical tails succeed
      SIMD::Base64.decode_to_bytes("AQ==").should eq(Bytes[0x01_u8])
      SIMD::Base64.decode_to_bytes("AQ").should eq(Bytes[0x01_u8])
      SIMD::Base64.decode_to_bytes("AAE=").should eq(Bytes[0x00_u8, 0x01_u8])
      SIMD::Base64.decode_to_bytes("AAE").should eq(Bytes[0x00_u8, 0x01_u8])
    end

    # The kernels decode the end of an input with blocks that overlap, so a wrong limit would leave a few characters
    # unchecked at some lengths only.
    it "finds one bad character at every position of every length" do
      dst = Bytes.new(300)
      (2..330).each do |n|
        next if n % 4 == 1
        good = ::Base64.strict_encode(Fixture.bytes(260, seed: n.to_u32)).to_slice[0, n].dup
        good[n - 1] = 'A'.ord.to_u8 # no bits left over
        active_base64_backends.each do |backend|
          SIMD::Base64.decode(dst, good, backend: backend).should eq(n * 3 // 4)
          n.times do |i|
            kept = good[i]
            good[i] = {'*'.ord.to_u8, 0xC1_u8, '='.ord.to_u8}[i % 3]
            found = begin
              SIMD::Base64.decode(dst, good, backend: backend)
              ""
            rescue error : SIMD::Base64::Error
              error.message
            end
            fail "n=#{n} i=#{i} backend=#{backend}: #{found.inspect}" unless found == "invalid base64 character" || i >= n - 2 && n % 4 == 0 && found
            good[i] = kept
          end
        end
      end
    end

    it "rejects every bit left over in the last character at every length" do
      alphabet = std_alphabet_bytes
      dst = Bytes.new(150)
      (2..200).each do |n|
        unused = {2 => 15, 3 => 3}[n % 4]? || next
        src = ::Base64.strict_encode(Fixture.bytes(160, seed: n.to_u32)).to_slice[0, n].dup
        active_base64_backends.each do |backend|
          64.times do |number|
            src[n - 1] = alphabet[number]
            if number & unused == 0
              SIMD::Base64.decode(dst, src, backend: backend).should eq(n * 3 // 4)
            else
              expect_raises(SIMD::Base64::Error, "non-canonical trailing base64 padding bits") { SIMD::Base64.decode(dst, src, backend: backend) }
            end
          end
        end
      end
    end

    # A kernel that reports an error where there is none would only be slow: the scalar code then decodes the input.
    it "decodes and encodes everything in the vector kernel at every length" do
      dst = Bytes.new(600)
      (1..420).each do |n|
        raw = Fixture.bytes(n, seed: n.to_u32)
        {::Base64.strict_encode(raw), ::Base64.urlsafe_encode(raw, padding: false)}.each_with_index do |text, i|
          active_base64_backends.each do |backend|
            events = SIMD::CPU.capture_dispatch do
              i == 0 ? SIMD::Base64.decode(dst, text.to_slice, backend: backend) : SIMD::Base64.decode_urlsafe(dst, text.to_slice, backend: backend)
              i == 0 ? SIMD::Base64.encode(dst, raw, backend: backend) : SIMD::Base64.encode_urlsafe(dst, raw, padding: false, backend: backend)
            end
            events.map(&.done).should eq(events.map { |event| event.ran == "scalar" ? 0 : event.n })
          end
        end
      end
    end

    it "rejects invalid padding and length mod 4 == 1" do
      malformed = [
        "=",
        "A",
        "=====",
        "AAAAA",
        "===",
        "====",
        "A===",
        "AA=A",
        "A=AA",
        "=AAA",
        "A=",
        "AA=",
        ("AAAA" * 16) + "A",
        ("AAAA" * 16) + "AA=A",
        ("AAAA" * 16) + "A===",
      ]
      active_base64_backends.each do |backend|
        malformed.each do |bad|
          dst = Bytes.new(SIMD::Base64.max_decoded_size(bad.bytesize) + 4)
          expect_raises(SIMD::Base64::Error) do
            SIMD::Base64.decode(dst, bad.to_slice, backend: backend)
          end
          expect_raises(SIMD::Base64::Error) do
            SIMD::Base64.decode_urlsafe(dst, bad.to_slice, backend: backend)
          end
        end
      end
    end

    it "rejects cross-alphabet characters (+/ in urlsafe, -_ in standard)" do
      active_base64_backends.each do |backend|
        dst = Bytes.new(64)
        expect_raises(SIMD::Base64::Error) { SIMD::Base64.decode_urlsafe(dst, "AA+/".to_slice, backend: backend) }
        expect_raises(SIMD::Base64::Error) { SIMD::Base64.decode(dst, "AA-_".to_slice, backend: backend) }
        expect_raises(SIMD::Base64::Error) { SIMD::Base64.decode_urlsafe(dst, ("AAAA" * 15 + "AA+/").to_slice, backend: backend) }
        expect_raises(SIMD::Base64::Error) { SIMD::Base64.decode(dst, ("AAAA" * 15 + "AA-_").to_slice, backend: backend) }
      end
    end
  end

  describe "tight-fit buffers, canary preservation, aliasing, and read-only validation" do
    it "preserves canary bytes immediately past written length for encode and decode" do
      canary = 0xA5_u8
      active_base64_backends.each do |backend|
        [1, 2, 3, 12, 16, 24, 28, 32, 48, 49, 64, 96, 100].each do |len|
          raw = Fixture.bytes(len, seed: 0x55AA_1234_u32 &+ len.to_u32)

          # Encode with 16 canary bytes past required length
          enc_req = SIMD::Base64.encoded_size(len, padding: true)
          enc_full = Bytes.new(enc_req + 16, canary)
          written = SIMD::Base64.encode(enc_full[0, enc_req + 16], raw, padding: true, backend: backend)
          written.should eq(enc_req)
          enc_full[enc_req, 16].all? { |b| b == canary }.should be_true

          # Decode with 16 canary bytes past exact decoded length
          dec_full = Bytes.new(len + 16, canary)
          dec_written = SIMD::Base64.decode(dec_full[0, len + 16], enc_full[0, enc_req], backend: backend)
          dec_written.should eq(len)
          dec_full[0, len].should eq(raw)
          dec_full[len, 16].all? { |b| b == canary }.should be_true
        end
      end
    end

    it "rejects undersized destination buffers" do
      raw = Fixture.bytes(10)
      enc = SIMD::Base64.encode_to_string(raw).to_slice

      expect_raises(ArgumentError) { SIMD::Base64.encode(Bytes.new(15), raw) }
      expect_raises(ArgumentError) { SIMD::Base64.encode_urlsafe(Bytes.new(15), raw) }
      expect_raises(ArgumentError) { SIMD::Base64.decode(Bytes.new(9), enc) }
      expect_raises(ArgumentError) { SIMD::Base64.decode_urlsafe(Bytes.new(9), enc) }
    end

    it "rejects overlapping source/destination slices and read-only destinations" do
      buf = Bytes.new(128, 'A'.ord.to_u8)

      # Overlap (in-place and partial)
      expect_raises(ArgumentError) { SIMD::Base64.encode(buf[0, 64], buf[0, 48]) }
      expect_raises(ArgumentError) { SIMD::Base64.encode(buf[10, 64], buf[0, 48]) }
      expect_raises(ArgumentError) { SIMD::Base64.decode(buf[0, 48], buf[0, 64]) }
      expect_raises(ArgumentError) { SIMD::Base64.decode(buf[10, 48], buf[0, 64]) }

      # Read-only destination
      ro_dst = Bytes.new(buf.to_unsafe, 64, read_only: true)
      src = Bytes.new(16, 'A'.ord.to_u8)
      expect_raises(ArgumentError) { SIMD::Base64.encode(ro_dst, src) }
      expect_raises(ArgumentError) { SIMD::Base64.decode(ro_dst, src) }

      # Unsupported backend raises even on empty input
      {% if flag?(:x86_64) %}
        expect_raises(ArgumentError) { SIMD::Base64.encode(Bytes.empty, Bytes.empty, backend: SIMD::Backend::NEON) }
        expect_raises(ArgumentError) { SIMD::Base64.decode(Bytes.empty, Bytes.empty, backend: SIMD::Backend::NEON) }
      {% elsif flag?(:aarch64) %}
        expect_raises(ArgumentError) { SIMD::Base64.encode(Bytes.empty, Bytes.empty, backend: SIMD::Backend::AVX2) }
        expect_raises(ArgumentError) { SIMD::Base64.decode(Bytes.empty, Bytes.empty, backend: SIMD::Backend::AVX2) }
      {% end %}
    end

    it "rejects forged negative-length slices with ArgumentError" do
      dst = Bytes.new(16)
      [-4, -1].each do |neg_len|
        neg_slice = Bytes.new(Pointer(UInt8).null, neg_len)

        expect_raises(ArgumentError, "slice length must be non-negative") { SIMD::Base64.decode_to_bytes(neg_slice) }
        expect_raises(ArgumentError, "slice length must be non-negative") { SIMD::Base64.decode_to_bytes(neg_slice, urlsafe: true) }
        expect_raises(ArgumentError, "slice length must be non-negative") { SIMD::Base64.decode(dst, neg_slice) }
        expect_raises(ArgumentError, "slice length must be non-negative") { SIMD::Base64.decode_urlsafe(dst, neg_slice) }
        expect_raises(ArgumentError, "slice length must be non-negative") { SIMD::Base64.encode(dst, neg_slice) }
        expect_raises(ArgumentError, "slice length must be non-negative") { SIMD::Base64.encode_urlsafe(dst, neg_slice) }
        expect_raises(ArgumentError, "slice length must be non-negative") { SIMD::Base64.encode_to_string(neg_slice) }
        expect_raises(ArgumentError, "slice length must be non-negative") { SIMD::Base64.encode_to_string(neg_slice, urlsafe: true) }
        expect_raises(ArgumentError, "slice length must be non-negative") { SIMD::Base64.encode(neg_slice, Bytes.empty) }
        expect_raises(ArgumentError, "slice length must be non-negative") { SIMD::Base64.decode(neg_slice, Bytes.empty) }
      end
    end
  end
end

# Encode and decode beside guard pages at every backend and every length up to
# several rounds of the longest loop (256 characters), so every kernel an
# explicit backend runs is checked against both ends of its buffers on every host;
# tools/encoding-guard-pages.cr does the same on Linux x86-64 under each
# feature mask.
describe "SIMD::Base64 beside guard pages" do
  it "never reads or writes past either end of its buffers at any backend" do
    lengths = (0..420).to_a
    with_base64_guards do |p_in, p_out, at_end|
      lengths.each do |len|
        raw = Fixture.bytes(len, seed: 0x0B64_0000_u32 &+ len.to_u32)
        {
          {false, true, ::Base64.strict_encode(raw).to_slice},
          {true, false, ::Base64.urlsafe_encode(raw, padding: false).to_slice},
        }.each do |urlsafe, padding, encoded|
          active_base64_backends.each do |backend|
            context = "len=#{len} urlsafe=#{urlsafe} at_end=#{at_end} backend=#{backend}"
            src = base64_guard_slice(p_in, len, at_end)
            src.copy_from(raw)
            dst = base64_guard_slice(p_out, encoded.size, at_end)
            written = if urlsafe
                        SIMD::Base64.encode_urlsafe(dst, src, padding: padding, backend: backend)
                      else
                        SIMD::Base64.encode(dst, src, padding: padding, backend: backend)
                      end
            written.should eq(encoded.size), "#{context}: encode wrote #{written}"
            dst.should eq(encoded), "#{context}: encode"

            src = base64_guard_slice(p_in, encoded.size, at_end)
            src.copy_from(encoded)
            dst = base64_guard_slice(p_out, len, at_end)
            written = urlsafe ? SIMD::Base64.decode_urlsafe(dst, src, backend: backend) : SIMD::Base64.decode(dst, src, backend: backend)
            written.should eq(len), "#{context}: decode wrote #{written}"
            dst.should eq(raw), "#{context}: decode"
          end
        end
      end
    end
  end
end
