# ARM64 native conformance harness for CLMUL/CRC-32C and GF(2^8), UTF-8 validation, Base64 and
# JSON structural indexing.
# Run on real AArch64 hardware (Linux or macOS):
#   crystal run --release tools/probes/track3_arm64/native_conformance.cr
#   SIMD_DISABLE_FEATURES=pmull crystal run --release tools/probes/track3_arm64/native_conformance.cr
#   SIMD_DISABLE_FEATURES=neon crystal run --release tools/probes/track3_arm64/native_conformance.cr
#
# Also cross-compiled in local verification for aarch64-unknown-linux-gnu.
require "../../../src/simd"

{% if flag?(:aarch64) %}
  module Track3Arm64Check
    SIZES    = (0..68).to_a + [127, 128, 129, 257]
    BACKENDS = [SIMD::Backend::NEON, SIMD::Backend::Auto]
    class_property checks = 0_i64

    def self.check(actual, expected, what : String) : Nil
      raise "Track3 ARM64 #{what}: got #{actual.inspect}, want #{expected.inspect}" unless actual == expected
      @@checks += 1
    end

    def self.check_raises(error_class : E.class, what : String, & : ->) : Nil forall E
      raised = false
      begin
        yield
      rescue E
        raised = true
      end
      raise "Track3 ARM64 #{what}: expected #{E} to be raised" unless raised
      @@checks += 1
    end

    def self.active_backends : Array(SIMD::Backend)
      BACKENDS.select { |b| !b.neon? || SIMD::CPU.supported?(b) }
    end

    private def self.make_bytes(len : Int32, seed : UInt32 = 0_u32) : Bytes
      Bytes.new(len) { |i| ((i.to_u32 &* 73_u32 &+ 19_u32 &+ seed) & 0xff_u32).to_u8 }
    end

    private def self.make_valid_utf8(len : Int32) : Bytes
      buf = Bytes.new(len, 'a'.ord.to_u8)
      pos = 0
      step = 0
      while pos < len
        rem = len - pos
        kind = step % 4
        step += 1
        if kind == 3 && rem >= 4
          buf[pos] = 0xf0_u8
          buf[pos + 1] = 0x9f_u8
          buf[pos + 2] = 0x9a_u8
          buf[pos + 3] = 0x80_u8
          pos += 4
        elsif kind == 2 && rem >= 3
          buf[pos] = 0xe2_u8
          buf[pos + 1] = 0x82_u8
          buf[pos + 2] = 0xac_u8
          pos += 3
        elsif kind == 1 && rem >= 2
          buf[pos] = 0xc3_u8
          buf[pos + 1] = 0xa9_u8
          pos += 2
        else
          buf[pos] = (0x30_u8 + (pos % 60).to_u8)
          pos += 1
        end
      end
      buf
    end

    private def self.make_json_bytes(len : Int32) : Bytes
      return Bytes.empty if len == 0
      return "0".to_slice if len == 1
      return "{}".to_slice if len == 2
      pattern = "{\"k\":\"v\\\"1\", \"n\":42, \"f\":false},"
      io = IO::Memory.new(len)
      io.write_byte('['.ord.to_u8)
      body_budget = len - 2
      while io.size - 1 + pattern.bytesize <= body_budget
        io << pattern
      end
      rem = body_budget - (io.size - 1)
      if io.size > 1 && rem == 0
        bytes = io.to_slice
        bytes[bytes.size - 1] = ' '.ord.to_u8
      elsif rem > 0
        if io.size > 1
          io.write_byte('1'.ord.to_u8)
          (rem - 1).times { io.write_byte(' '.ord.to_u8) }
        else
          rem.times { io.write_byte(' '.ord.to_u8) }
        end
      end
      io.write_byte(']'.ord.to_u8)
      io.to_slice
    end

    def self.run_wave2_clmul_gfni : Nil
      sc = SIMD::Backend::Scalar
      u64_canary = 0x5a5a_5a5a_5a5a_5a5a_u64
      u8_canary = 0x5a_u8
      matrix = 0x8142_2418_1008_0402_u64
      imm = 0x3c_u8

      # Scalar clmul64 and prefix_xor edge values
      pairs = [
        {0_u64, 0_u64},
        {1_u64, 1_u64},
        {0xFFFF_FFFF_FFFF_FFFF_u64, 0xFFFF_FFFF_FFFF_FFFF_u64},
        {0x8000_0000_0000_0000_u64, 0x8000_0000_0000_0000_u64},
        {0x0123_4567_89ab_cdef_u64, 0xfedc_ba98_7654_3210_u64},
      ]
      pairs.each do |a, b|
        want_cm = SIMD.clmul64(a, b, backend: sc)
        want_px = SIMD.prefix_xor(a, backend: sc)
        active_backends.each do |bk|
          check(SIMD.clmul64(a, b, backend: bk), want_cm, "clmul64 #{a.to_s(16)} #{bk}")
          check(SIMD.prefix_xor(a, backend: bk), want_px, "prefix_xor scalar #{a.to_s(16)} #{bk}")
        end
      end

      SIZES.each do |n|
        u64_src = Slice(UInt64).new(n) { |i| (i.to_u64 &* 0x9e3779b97f4a7c15_u64) ^ 0x0123456789abcdef_u64 }
        want_px = Slice(UInt64).new(n, 0_u64)
        SIMD.prefix_xor(want_px, u64_src, backend: sc)

        raw = make_bytes(n, 29_u32)
        want_crc = SIMD.crc32c(raw, 0x1357_9bdf_u32, backend: sc)
        want_aff = Bytes.new(n, 0_u8)
        SIMD.gf2p8affine(want_aff, raw, matrix, imm, backend: sc)
        want_rev = Bytes.new(n, 0_u8)
        SIMD.bit_reverse_bytes(want_rev, raw, backend: sc)

        active_backends.each do |bk|
          got_px = Slice(UInt64).new(n, u64_canary)
          SIMD.prefix_xor(got_px, u64_src, backend: bk)
          check(got_px, want_px, "prefix_xor slice n=#{n} #{bk}")

          # In-place prefix_xor (src == dst)
          ip_px = Slice(UInt64).new(n) { |i| u64_src[i] }
          SIMD.prefix_xor(ip_px, ip_px, backend: bk)
          check(ip_px, want_px, "prefix_xor inplace n=#{n} #{bk}")

          check(SIMD.crc32c(raw, 0x1357_9bdf_u32, backend: bk), want_crc, "crc32c n=#{n} #{bk}")

          got_aff = Bytes.new(n, u8_canary)
          SIMD.gf2p8affine(got_aff, raw, matrix, imm, backend: bk)
          check(got_aff, want_aff, "gf2p8affine n=#{n} #{bk}")

          # In-place gf2p8affine (src == dst)
          ip_aff = Bytes.new(n) { |i| raw[i] }
          SIMD.gf2p8affine(ip_aff, ip_aff, matrix, imm, backend: bk)
          check(ip_aff, want_aff, "gf2p8affine inplace n=#{n} #{bk}")

          got_rev = Bytes.new(n, u8_canary)
          SIMD.bit_reverse_bytes(got_rev, raw, backend: bk)
          check(got_rev, want_rev, "bit_reverse_bytes n=#{n} #{bk}")

          # In-place bit_reverse_bytes (src == dst)
          ip_rev = Bytes.new(n) { |i| raw[i] }
          SIMD.bit_reverse_bytes(ip_rev, ip_rev, backend: bk)
          check(ip_rev, want_rev, "bit_reverse_bytes inplace n=#{n} #{bk}")
        end
      end
    end

    def self.run_wave3_utf8 : Nil
      sc = SIMD::Backend::Scalar
      SIZES.each do |n|
        ascii = Bytes.new(n) { |i| (0x20_u8 + (i % 95).to_u8) }
        valid = make_valid_utf8(n)
        invalid = make_valid_utf8(n)
        invalid[n - 1] = 0xff_u8 if n > 0

        w_ascii = SIMD::UTF8.valid?(ascii, backend: sc)
        w_valid = SIMD::UTF8.valid?(valid, backend: sc)
        w_invalid = SIMD::UTF8.valid?(invalid, backend: sc)

        active_backends.each do |bk|
          check(SIMD::UTF8.valid?(ascii, backend: bk), w_ascii, "utf8 ascii n=#{n} #{bk}")
          check(SIMD::UTF8.valid?(valid, backend: bk), w_valid, "utf8 valid n=#{n} #{bk}")
          check(SIMD::UTF8.valid?(invalid, backend: bk), w_invalid, "utf8 invalid n=#{n} #{bk}")
        end
      end

      # RFC 3629 invalid classes (standalone and embedded inside vectorized chunks)
      rfc3629_invalids = [
        {"overlong_2b", Bytes[0xc0_u8, 0x80_u8]},
        {"overlong_2b_c1", Bytes[0xc1_u8, 0xbf_u8]},
        {"overlong_3b", Bytes[0xe0_u8, 0x80_u8, 0x80_u8]},
        {"overlong_3b_9f", Bytes[0xe0_u8, 0x9f_u8, 0xbf_u8]},
        {"overlong_4b", Bytes[0xf0_u8, 0x80_u8, 0x80_u8, 0x80_u8]},
        {"overlong_4b_8f", Bytes[0xf0_u8, 0x8f_u8, 0xbf_u8, 0xbf_u8]},
        {"surrogate_low", Bytes[0xed_u8, 0xa0_u8, 0x80_u8]},
        {"surrogate_high", Bytes[0xed_u8, 0xbf_u8, 0xbf_u8]},
        {"above_u10ffff", Bytes[0xf4_u8, 0x90_u8, 0x80_u8, 0x80_u8]},
        {"above_u10ffff_f5", Bytes[0xf5_u8, 0x80_u8, 0x80_u8, 0x80_u8]},
        {"lone_continuation_80", Bytes[0x80_u8]},
        {"lone_continuation_bf", Bytes[0xbf_u8]},
        {"truncated_2b_eof", Bytes[0xc3_u8]},
        {"truncated_3b_1_eof", Bytes[0xe2_u8]},
        {"truncated_3b_2_eof", Bytes[0xe2_u8, 0x82_u8]},
        {"truncated_4b_1_eof", Bytes[0xf0_u8]},
        {"truncated_4b_2_eof", Bytes[0xf0_u8, 0x9f_u8]},
        {"truncated_4b_3_eof", Bytes[0xf0_u8, 0x9f_u8, 0x9a_u8]},
      ]

      rfc3629_invalids.each do |label, seq|
        # Standalone
        check(SIMD::UTF8.valid?(seq, backend: sc), false, "utf8 #{label} scalar")
        active_backends.each do |bk|
          check(SIMD::UTF8.valid?(seq, backend: bk), false, "utf8 #{label} standalone #{bk}")
        end

        # Prefixed with ASCII to exercise NEON 16B/32B/64B paths + tail/EOF
        [15, 16, 31, 32, 63, 64].each do |prefix_len|
          buf = Bytes.new(prefix_len + seq.size, 'A'.ord.to_u8)
          seq.each_with_index { |b, i| buf[prefix_len + i] = b }
          check(SIMD::UTF8.valid?(buf, backend: sc), false, "utf8 #{label} prefix=#{prefix_len} scalar")
          active_backends.each do |bk|
            check(SIMD::UTF8.valid?(buf, backend: bk), false, "utf8 #{label} prefix=#{prefix_len} #{bk}")
          end
        end
      end

      # Incomplete multibyte sequences crossing 16B/32B/64B boundaries followed by pure ASCII
      incomplete_leads = [
        {"inc_2b", Bytes[0xc3_u8]},
        {"inc_3b_1", Bytes[0xe2_u8]},
        {"inc_3b_2", Bytes[0xe2_u8, 0x82_u8]},
        {"inc_4b_1", Bytes[0xf0_u8]},
        {"inc_4b_2", Bytes[0xf0_u8, 0x9f_u8]},
        {"inc_4b_3", Bytes[0xf0_u8, 0x9f_u8, 0x9a_u8]},
      ]
      [16, 32, 64].each do |boundary|
        incomplete_leads.each do |label, lead|
          prefix_len = boundary - lead.size
          suffix_len = 64
          buf = Bytes.new(prefix_len + lead.size + suffix_len, 'A'.ord.to_u8)
          lead.each_with_index { |b, i| buf[prefix_len + i] = b }
          check(SIMD::UTF8.valid?(buf, backend: sc), false, "utf8 #{label} cross=#{boundary} scalar")
          active_backends.each do |bk|
            check(SIMD::UTF8.valid?(buf, backend: bk), false, "utf8 #{label} cross=#{boundary} #{bk}")
          end
        end
      end
    end

    def self.run_wave4_base64 : Nil
      sc = SIMD::Backend::Scalar
      canary = 0x5a_u8
      extra = 19

      SIZES.each do |n|
        raw = make_bytes(n, 41_u32)
        pad_len = SIMD::Base64.encoded_size(n, padding: true)
        unpad_len = SIMD::Base64.encoded_size(n, padding: false)

        want_std_pad = Bytes.new(pad_len, 0_u8)
        SIMD::Base64.encode(want_std_pad, raw, padding: true, backend: sc)
        want_std_unpad = Bytes.new(unpad_len, 0_u8)
        SIMD::Base64.encode(want_std_unpad, raw, padding: false, backend: sc)
        want_url_pad = Bytes.new(pad_len, 0_u8)
        SIMD::Base64.encode_urlsafe(want_url_pad, raw, padding: true, backend: sc)
        want_url_unpad = Bytes.new(unpad_len, 0_u8)
        SIMD::Base64.encode_urlsafe(want_url_unpad, raw, padding: false, backend: sc)

        active_backends.each do |bk|
          # encode (padding: true) — tight-fit + canary tail
          tight_std_pad = Bytes.new(pad_len, canary)
          wt1 = SIMD::Base64.encode(tight_std_pad, raw, padding: true, backend: bk)
          check(wt1, pad_len, "b64 std enc pad tight count n=#{n} #{bk}")
          check(tight_std_pad, want_std_pad, "b64 std enc pad tight data n=#{n} #{bk}")

          got_std_pad = Bytes.new(pad_len + extra, canary)
          w1 = SIMD::Base64.encode(got_std_pad, raw, padding: true, backend: bk)
          check(w1, pad_len, "b64 std enc pad count n=#{n} #{bk}")
          check(got_std_pad[0, w1], want_std_pad, "b64 std enc pad data n=#{n} #{bk}")
          extra.times { |j| check(got_std_pad[w1 + j], canary, "b64 std enc pad canary n=#{n} j=#{j} #{bk}") }

          # encode (padding: false) — tight-fit + canary tail
          tight_std_unpad = Bytes.new(unpad_len, canary)
          wt2 = SIMD::Base64.encode(tight_std_unpad, raw, padding: false, backend: bk)
          check(wt2, unpad_len, "b64 std enc unpad tight count n=#{n} #{bk}")
          check(tight_std_unpad, want_std_unpad, "b64 std enc unpad tight data n=#{n} #{bk}")

          got_std_unpad = Bytes.new(unpad_len + extra, canary)
          w2 = SIMD::Base64.encode(got_std_unpad, raw, padding: false, backend: bk)
          check(w2, unpad_len, "b64 std enc unpad count n=#{n} #{bk}")
          check(got_std_unpad[0, w2], want_std_unpad, "b64 std enc unpad data n=#{n} #{bk}")
          extra.times { |j| check(got_std_unpad[w2 + j], canary, "b64 std enc unpad canary n=#{n} j=#{j} #{bk}") }

          # encode_urlsafe (padding: false) — tight-fit + canary tail
          tight_url_unpad = Bytes.new(unpad_len, canary)
          wt3 = SIMD::Base64.encode_urlsafe(tight_url_unpad, raw, padding: false, backend: bk)
          check(wt3, unpad_len, "b64 url enc unpad tight count n=#{n} #{bk}")
          check(tight_url_unpad, want_url_unpad, "b64 url enc unpad tight data n=#{n} #{bk}")

          got_url_unpad = Bytes.new(unpad_len + extra, canary)
          w3 = SIMD::Base64.encode_urlsafe(got_url_unpad, raw, padding: false, backend: bk)
          check(w3, unpad_len, "b64 url enc unpad count n=#{n} #{bk}")
          check(got_url_unpad[0, w3], want_url_unpad, "b64 url enc unpad data n=#{n} #{bk}")
          extra.times { |j| check(got_url_unpad[w3 + j], canary, "b64 url enc unpad canary n=#{n} j=#{j} #{bk}") }

          # encode_urlsafe (padding: true) — tight-fit + canary tail
          tight_url_pad = Bytes.new(pad_len, canary)
          wt4 = SIMD::Base64.encode_urlsafe(tight_url_pad, raw, padding: true, backend: bk)
          check(wt4, pad_len, "b64 url enc pad tight count n=#{n} #{bk}")
          check(tight_url_pad, want_url_pad, "b64 url enc pad tight data n=#{n} #{bk}")

          got_url_pad = Bytes.new(pad_len + extra, canary)
          w4 = SIMD::Base64.encode_urlsafe(got_url_pad, raw, padding: true, backend: bk)
          check(w4, pad_len, "b64 url enc pad count n=#{n} #{bk}")
          check(got_url_pad[0, w4], want_url_pad, "b64 url enc pad data n=#{n} #{bk}")
          extra.times { |j| check(got_url_pad[w4 + j], canary, "b64 url enc pad canary n=#{n} j=#{j} #{bk}") }

          # decode (padded) — tight-fit + canary tail
          tight_dec_std = Bytes.new(n, canary)
          wt5 = SIMD::Base64.decode(tight_dec_std, want_std_pad, backend: bk)
          check(wt5, n, "b64 std dec tight count n=#{n} #{bk}")
          check(tight_dec_std, raw, "b64 std dec tight data n=#{n} #{bk}")

          dec_std = Bytes.new(n + extra, canary)
          w5 = SIMD::Base64.decode(dec_std, want_std_pad, backend: bk)
          check(w5, n, "b64 std dec count n=#{n} #{bk}")
          check(dec_std[0, w5], raw, "b64 std dec data n=#{n} #{bk}")
          extra.times { |j| check(dec_std[w5 + j], canary, "b64 std dec canary n=#{n} j=#{j} #{bk}") }

          # decode_urlsafe (unpadded and padded) — tight-fit + canary tail
          tight_dec_url = Bytes.new(n, canary)
          wt6 = SIMD::Base64.decode_urlsafe(tight_dec_url, want_url_unpad, backend: bk)
          check(wt6, n, "b64 url dec unpad tight count n=#{n} #{bk}")
          check(tight_dec_url, raw, "b64 url dec unpad tight data n=#{n} #{bk}")

          dec_url = Bytes.new(n + extra, canary)
          w6 = SIMD::Base64.decode_urlsafe(dec_url, want_url_unpad, backend: bk)
          check(w6, n, "b64 url dec unpad count n=#{n} #{bk}")
          check(dec_url[0, w6], raw, "b64 url dec unpad data n=#{n} #{bk}")
          extra.times { |j| check(dec_url[w6 + j], canary, "b64 url dec unpad canary n=#{n} j=#{j} #{bk}") }

          tight_dec_url_pad = Bytes.new(n, canary)
          wt7 = SIMD::Base64.decode_urlsafe(tight_dec_url_pad, want_url_pad, backend: bk)
          check(wt7, n, "b64 url dec pad tight count n=#{n} #{bk}")
          check(tight_dec_url_pad, raw, "b64 url dec pad tight data n=#{n} #{bk}")

          dec_url_pad = Bytes.new(n + extra, canary)
          w7 = SIMD::Base64.decode_urlsafe(dec_url_pad, want_url_pad, backend: bk)
          check(w7, n, "b64 url dec pad count n=#{n} #{bk}")
          check(dec_url_pad[0, w7], raw, "b64 url dec pad data n=#{n} #{bk}")
          extra.times { |j| check(dec_url_pad[w7 + j], canary, "b64 url dec pad canary n=#{n} j=#{j} #{bk}") }
        end
      end

      # Invalid-input and non-canonical trailing-bit SIMD::Base64::Error checks
      prefix64 = "A" * 64
      common_invalids = [
        {"bad_len_1", "A"},
        {"bad_len_65", prefix64 + "A"},
        {"bad_char_short", "AA!A"},
        {"bad_char_vec", prefix64 + "AA!A"},
        {"bad_pad_mid", "AA=A"},
        {"bad_pad_triple", "A==="},
        {"bad_pad_quad", "===="},
        {"non_canonical_2c_pad", "AB=="},
        {"non_canonical_2c_unpad", "AB"},
        {"non_canonical_2c_vec", prefix64 + "AB=="},
        {"non_canonical_3c_pad", "AAB="},
        {"non_canonical_3c_unpad", "AAB"},
        {"non_canonical_3c_vec", prefix64 + "AAB="},
      ]
      std_only_invalids = [
        {"url_dash_in_std", prefix64 + "AA-A"},
        {"url_underscore_in_std", prefix64 + "AA_A"},
      ]
      url_only_invalids = [
        {"std_plus_in_url", prefix64 + "AA+A"},
        {"std_slash_in_url", prefix64 + "AA/A"},
      ]

      (common_invalids + std_only_invalids).each do |label, str|
        src = str.to_slice
        dst = Bytes.new(SIMD::Base64.max_decoded_size(src.size) + 8, canary)
        check_raises(SIMD::Base64::Error, "b64 std invalid #{label} scalar") do
          SIMD::Base64.decode(dst, src, backend: sc)
        end
        active_backends.each do |bk|
          check_raises(SIMD::Base64::Error, "b64 std invalid #{label} #{bk}") do
            SIMD::Base64.decode(dst, src, backend: bk)
          end
        end
      end

      (common_invalids + url_only_invalids).each do |label, str|
        src = str.to_slice
        dst = Bytes.new(SIMD::Base64.max_decoded_size(src.size) + 8, canary)
        check_raises(SIMD::Base64::Error, "b64 url invalid #{label} scalar") do
          SIMD::Base64.decode_urlsafe(dst, src, backend: sc)
        end
        active_backends.each do |bk|
          check_raises(SIMD::Base64::Error, "b64 url invalid #{label} #{bk}") do
            SIMD::Base64.decode_urlsafe(dst, src, backend: bk)
          end
        end
      end
    end

    def self.run_wave5_json : Nil
      sc = SIMD::Backend::Scalar
      canary = 0x5a5a_5a5a_u32
      extra = 17

      SIZES.each do |n|
        src = make_json_bytes(n)
        want = SIMD::JSON.index_structural_copy(src, backend: sc)

        active_backends.each do |bk|
          # Tight-fit dst
          tight = Slice(UInt32).new(want.size, canary)
          wt = SIMD::JSON.index_structural(tight, src, backend: bk)
          check(wt, want.size, "json tight count n=#{n} #{bk}")
          check(tight, want, "json tight offsets n=#{n} #{bk}")

          # Over-sized dst with canary tail
          dst = Slice(UInt32).new(want.size + extra, canary)
          w = SIMD::JSON.index_structural(dst, src, backend: bk)
          check(w, want.size, "json count n=#{n} #{bk}")
          check(dst[0, w], want, "json offsets n=#{n} #{bk}")
          extra.times { |j| check(dst[w + j], canary, "json canary n=#{n} j=#{j} #{bk}") }
        end
      end

      # Long backslash runs (63/64/65/127/128/129) crossing 64B boundaries
      [0, 1, 31, 62, 63].each do |pad_spaces|
        [63, 64, 65, 127, 128, 129].each do |bs_count|
          prefix = "[" + (" " * pad_spaces) + "\""
          bs_run = "\\" * bs_count
          suffix = bs_count.odd? ? "\"\", 1]" : "\", 1]"
          src = (prefix + bs_run + suffix).to_slice
          want = SIMD::JSON.index_structural_copy(src, backend: sc)

          active_backends.each do |bk|
            tight = Slice(UInt32).new(want.size, canary)
            wt = SIMD::JSON.index_structural(tight, src, backend: bk)
            check(wt, want.size, "json bs=#{bs_count} pad=#{pad_spaces} tight count #{bk}")
            check(tight, want, "json bs=#{bs_count} pad=#{pad_spaces} tight offsets #{bk}")

            dst = Slice(UInt32).new(want.size + extra, canary)
            w = SIMD::JSON.index_structural(dst, src, backend: bk)
            check(w, want.size, "json bs=#{bs_count} pad=#{pad_spaces} wide count #{bk}")
            check(dst[0, w], want, "json bs=#{bs_count} pad=#{pad_spaces} wide offsets #{bk}")
            extra.times { |j| check(dst[w + j], canary, "json bs=#{bs_count} pad=#{pad_spaces} canary j=#{j} #{bk}") }
          end
        end
      end

      # Unclosed string at EOF (short, >64B, and escaped final quote after 65 backslashes)
      unclosed_cases = [
        {"unclosed_short", "{\"a\":\"unclosed"},
        {"unclosed_vec", "[" + (" " * 64) + "\"unclosed"},
        {"unclosed_escaped_quote", "[" + (" " * 62) + "\"" + ("\\" * 65) + "\""},
      ]
      unclosed_cases.each do |label, str|
        src = str.to_slice
        dst = Slice(UInt32).new(src.size + 8, canary)
        check_raises(SIMD::JSON::Error, "json #{label} scalar") do
          SIMD::JSON.index_structural(dst, src, backend: sc)
        end
        active_backends.each do |bk|
          check_raises(SIMD::JSON::Error, "json #{label} #{bk}") do
            SIMD::JSON.index_structural(dst, src, backend: bk)
          end
        end
      end

      # Unescaped control characters (< 0x20) inside strings (short, and past a 64B boundary)
      [0x00_u8, 0x01_u8, 0x09_u8, 0x0a_u8, 0x0d_u8, 0x1f_u8].each do |ctrl|
        [0, 64].each do |prefix_len|
          io = IO::Memory.new
          prefix_len.times { io.write_byte(' '.ord.to_u8) }
          io << "\"a"
          io.write_byte(ctrl)
          io << "b\""
          src = io.to_slice
          dst = Slice(UInt32).new(src.size + 8, canary)
          check_raises(SIMD::JSON::Error, "json ctrl=0x#{ctrl.to_s(16)} prefix=#{prefix_len} scalar") do
            SIMD::JSON.index_structural(dst, src, backend: sc)
          end
          active_backends.each do |bk|
            check_raises(SIMD::JSON::Error, "json ctrl=0x#{ctrl.to_s(16)} prefix=#{prefix_len} #{bk}") do
              SIMD::JSON.index_structural(dst, src, backend: bk)
            end
          end
        end
      end

      # validate_utf8: true atomicity — dst must remain untouched on invalid UTF-8
      utf8_bad_io = IO::Memory.new
      utf8_bad_io << "[1,2,3,{\"k\":\"v\"},"
      64.times { utf8_bad_io.write_byte(' '.ord.to_u8) }
      utf8_bad_io << "\""
      utf8_bad_io.write_byte(0xc0_u8)
      utf8_bad_io.write_byte(0x80_u8)
      utf8_bad_io << "\"]"
      bad_utf8_json = utf8_bad_io.to_slice

      ([sc] + active_backends).each do |bk|
        dst = Slice(UInt32).new(bad_utf8_json.size + 8, canary)
        check_raises(SIMD::JSON::Error, "json validate_utf8 atomicity #{bk}") do
          SIMD::JSON.index_structural(dst, bad_utf8_json, validate_utf8: true, backend: bk)
        end
        dst.size.times do |i|
          check(dst[i], canary, "json validate_utf8 dst untouched i=#{i} #{bk}")
        end
      end
    end
  end

  Track3Arm64Check.run_wave2_clmul_gfni
  Track3Arm64Check.run_wave3_utf8
  Track3Arm64Check.run_wave4_base64
  Track3Arm64Check.run_wave5_json
  puts "TRACK3 ARM64 NATIVE CONFORMANCE PASS: #{Track3Arm64Check.checks} checks; neon=#{SIMD::CPU.features.neon?} pmull=#{SIMD::CPU.pmull?}"
{% else %}
  abort "This ARM64 native conformance probe requires aarch64"
{% end %}
