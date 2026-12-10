# Protected-page checks of the CLMUL, UTF-8, Base64 and JSON kernels:
#   - SIMD.prefix_xor (out of place and in place), SIMD.crc32c,
#     SIMD.gf2p8affine (out of place and in place), SIMD.bit_reverse_bytes (out of place and in place)
#   - SIMD::UTF8.valid? (ASCII, valid multibyte, invalid UTF-8)
#   - SIMD::Base64.encode / encode_urlsafe / decode / decode_urlsafe
#     (padded and unpadded; tight-fit src and dst, and canary tails: nothing written past the output)
#   - SIMD::JSON.index_structural (tight-fit src and dst, and canary tails: nothing written past the output)
#
# All slices abut PROT_NONE on both :left and :right edges with 3 must-fault SIGSEGV controls.
require "../src/simd"

{% if flag?(:linux) && flag?(:x86_64) %}
  require "c/sys/mman"
  require "c/unistd"

  module EncodingGuard
    PAGE = LibC.sysconf(LibC::SC_PAGESIZE).to_i

    struct GuardArena
      getter base : Pointer(UInt8)
      getter usable_pages : Int32

      def initialize(@usable_pages : Int32 = 1)
        total = (@usable_pages + 2) * PAGE
        mem = LibC.mmap(nil, total, LibC::PROT_NONE, LibC::MAP_PRIVATE | LibC::MAP_ANONYMOUS, -1, 0)
        raise "mmap failed" if mem == LibC::MAP_FAILED
        @base = mem.as(Pointer(UInt8))
        middle = @base + PAGE
        unless LibC.mprotect(middle.as(Void*), @usable_pages * PAGE, LibC::PROT_READ | LibC::PROT_WRITE) == 0
          LibC.munmap(mem, total)
          raise "mprotect failed"
        end
      end

      def slice(type : T.class, count : Int32, edge : Symbol) : Slice(T) forall T
        usable_bytes = @usable_pages * PAGE
        bytes = count * sizeof(T)
        raise "invalid guard slice: #{bytes} > #{usable_bytes}" unless bytes >= 0 && bytes <= usable_bytes
        middle = @base + PAGE
        start = edge == :right ? middle + usable_bytes - bytes : middle
        Slice(T).new(start.as(T*), count)
      end

      def release : Nil
        raise "munmap failed" unless LibC.munmap(@base.as(Void*), (@usable_pages + 2) * PAGE) == 0
      end
    end

    def self.must_fault(mode : Symbol) : NoReturn
      arena = GuardArena.new(1)
      s = arena.slice(UInt8, 16, mode == :left ? :left : :right)
      ptr = s.to_unsafe
      case mode
      when :read
        val = (ptr + 16).value
        abort "unexpected survival after guard read: #{val}"
      when :left
        val = (ptr - 1).value
        abort "unexpected survival after left guard read: #{val}"
      when :write
        (ptr + 16).value = 1_u8
        abort "unexpected survival after guard write"
      else
        abort "unknown negative control mode: #{mode}"
      end
    end

    private def self.make_bytes(len : Int32, seed : UInt32 = 0_u32) : Bytes
      Bytes.new(len) { |i| ((i.to_u32 &* 73_u32 &+ 19_u32 &+ seed) & 0xff_u32).to_u8 }
    end

    private def self.make_u64s(len : Int32) : Slice(UInt64)
      Slice(UInt64).new(len) { |i| (i.to_u64 &* 0x9e3779b97f4a7c15_u64) ^ 0x0123456789abcdef_u64 }
    end

    private def self.make_valid_utf8(len : Int32) : Bytes
      # Build a valid UTF-8 byte buffer of exact length `len` mixing ASCII, 2B, 3B, 4B sequences.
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
      if len == 1
        return "0".to_slice
      end
      if len == 2
        return "{}".to_slice
      end
      # Build a valid JSON array of exact byte length `len` with quotes, escapes, numbers, ops.
      pattern = "{\"k\":\"v\\\"1\", \"n\":42, \"f\":false},"
      io = IO::Memory.new(len)
      io.write_byte('['.ord.to_u8)
      body_budget = len - 2
      while io.size - 1 + pattern.bytesize <= body_budget
        io << pattern
      end
      rem = body_budget - (io.size - 1)
      if io.size > 1 && rem == 0
        # Replace trailing comma with space so it's valid JSON
        bytes = io.to_slice
        bytes[bytes.size - 1] = ' '.ord.to_u8
      elsif rem > 0
        if io.size > 1
          # Finish after comma with a number of length rem
          io.write_byte('1'.ord.to_u8)
          (rem - 1).times { io.write_byte(' '.ord.to_u8) }
        else
          rem.times { io.write_byte(' '.ord.to_u8) }
        end
      end
      io.write_byte(']'.ord.to_u8)
      io.to_slice
    end

    def self.run : Nil
      assertions = 0_i64
      a_src = GuardArena.new(1)
      a_dst = GuardArena.new(1)

      # `Auto` and every explicit backend this CPU/OS accepts, in tier order
      # (docs/PLAN.md D7; specs use `explicit_backends` from spec_helper).
      backends = [SIMD::Backend::Auto] + [
        SIMD::Backend::Scalar, SIMD::Backend::SSE2, SIMD::Backend::SSE41,
        SIMD::Backend::AVX2, SIMD::Backend::AVX512, SIMD::Backend::NEON, SIMD::Backend::SVE,
      ].select { |b| SIMD::CPU.supported?(b) }

      lengths = (0..135).to_a + (255..260).to_a
      affine_matrix = 0x8142_2418_1008_0402_u64
      affine_imm = 0x5a_u8
      byte_canary = 0xa5_u8
      u32_canary = 0xdead_beef_u32
      u64_canary = 0xdead_beef_cafe_babe_u64

      lengths.each do |len|
        # --- prefix_xor (UInt64 slices, at most 74 elements so 592 bytes fits easily) ---
        if len <= 68 || len >= 255
          u64_len = len <= 68 ? len : (len - 255 + 69)
          ref_u64 = make_u64s(u64_len)
          want_px = Slice(UInt64).new(u64_len, 0_u64)
          SIMD.prefix_xor(want_px, ref_u64, backend: SIMD::Backend::Scalar)

          {:left, :right}.each do |edge|
            g_src = a_src.slice(UInt64, u64_len, edge)
            u64_len.times { |i| g_src[i] = ref_u64[i] }

            backends.each do |backend|
              # Out-of-place
              g_dst = a_dst.slice(UInt64, u64_len, edge)
              u64_len.times { |i| g_dst[i] = u64_canary }
              SIMD.prefix_xor(g_dst, g_src, backend: backend)
              raise "prefix_xor mismatch n=#{u64_len} #{edge} #{backend}" unless g_dst == want_px
              assertions += 1

              # In-place
              g_ip = a_dst.slice(UInt64, u64_len, edge)
              u64_len.times { |i| g_ip[i] = ref_u64[i] }
              SIMD.prefix_xor(g_ip, g_ip, backend: backend)
              raise "prefix_xor inplace mismatch n=#{u64_len} #{edge} #{backend}" unless g_ip == want_px
              assertions += 1
            end
          end
        end

        # --- crc32c, gf2p8affine, bit_reverse_bytes ---
        raw = make_bytes(len, 17_u32)
        want_crc = SIMD.crc32c(raw, 0x1234_5678_u32, backend: SIMD::Backend::Scalar)
        want_aff = Bytes.new(len, 0_u8)
        SIMD.gf2p8affine(want_aff, raw, affine_matrix, affine_imm, backend: SIMD::Backend::Scalar)
        want_rev = Bytes.new(len, 0_u8)
        SIMD.bit_reverse_bytes(want_rev, raw, backend: SIMD::Backend::Scalar)

        # --- UTF-8 (ASCII, valid multibyte, invalid) ---
        ascii_bytes = Bytes.new(len) { |i| (0x20_u8 + (i % 95).to_u8) }
        utf8_valid = make_valid_utf8(len)
        utf8_invalid = make_valid_utf8(len)
        if len > 0
          utf8_invalid[len - 1] = 0xff_u8
        end
        want_invalid = len == 0

        # --- Base64 (std padded and unpadded, url padded and unpadded) ---
        pad_enc_len = SIMD::Base64.encoded_size(len, padding: true)
        unpad_enc_len = SIMD::Base64.encoded_size(len, padding: false)

        want_std_pad = Bytes.new(pad_enc_len, 0_u8)
        SIMD::Base64.encode(want_std_pad, raw, padding: true, backend: SIMD::Backend::Scalar)

        want_std_unpad = Bytes.new(unpad_enc_len, 0_u8)
        SIMD::Base64.encode(want_std_unpad, raw, padding: false, backend: SIMD::Backend::Scalar)

        want_url_pad = Bytes.new(pad_enc_len, 0_u8)
        SIMD::Base64.encode_urlsafe(want_url_pad, raw, padding: true, backend: SIMD::Backend::Scalar)

        want_url_unpad = Bytes.new(unpad_enc_len, 0_u8)
        SIMD::Base64.encode_urlsafe(want_url_unpad, raw, padding: false, backend: SIMD::Backend::Scalar)

        # --- JSON Stage-1 ---
        json_src = make_json_bytes(len)
        want_json = SIMD::JSON.index_structural_copy(json_src, backend: SIMD::Backend::Scalar)

        {:left, :right}.each do |edge|
          # 1. crc32c, gf2p8affine and bit_reverse_bytes byte kernels
          g_raw = a_src.slice(UInt8, len, edge)
          len.times { |i| g_raw[i] = raw[i] }

          backends.each do |backend|
            got_crc = SIMD.crc32c(g_raw, 0x1234_5678_u32, backend: backend)
            raise "crc32c mismatch n=#{len} #{edge} #{backend}" unless got_crc == want_crc
            assertions += 1

            g_dst = a_dst.slice(UInt8, len, edge)
            len.times { |i| g_dst[i] = byte_canary }
            SIMD.gf2p8affine(g_dst, g_raw, affine_matrix, affine_imm, backend: backend)
            raise "gf2p8affine mismatch n=#{len} #{edge} #{backend}" unless g_dst == want_aff
            assertions += 1

            # In-place gf2p8affine
            len.times { |i| g_dst[i] = raw[i] }
            SIMD.gf2p8affine(g_dst, g_dst, affine_matrix, affine_imm, backend: backend)
            raise "gf2p8affine inplace mismatch n=#{len} #{edge} #{backend}" unless g_dst == want_aff
            assertions += 1

            # Out-of-place bit_reverse_bytes
            len.times { |i| g_dst[i] = byte_canary }
            SIMD.bit_reverse_bytes(g_dst, g_raw, backend: backend)
            raise "bit_reverse_bytes mismatch n=#{len} #{edge} #{backend}" unless g_dst == want_rev
            assertions += 1

            # In-place bit_reverse_bytes
            len.times { |i| g_dst[i] = raw[i] }
            SIMD.bit_reverse_bytes(g_dst, g_dst, backend: backend)
            raise "bit_reverse_bytes inplace mismatch n=#{len} #{edge} #{backend}" unless g_dst == want_rev
            assertions += 1
          end

          # 2. UTF-8
          g_ascii = a_src.slice(UInt8, len, edge)
          len.times { |i| g_ascii[i] = ascii_bytes[i] }
          backends.each do |backend|
            raise "utf8 ascii mismatch n=#{len} #{edge} #{backend}" unless SIMD::UTF8.valid?(g_ascii, backend: backend)
            assertions += 1
          end

          g_u8v = a_src.slice(UInt8, len, edge)
          len.times { |i| g_u8v[i] = utf8_valid[i] }
          backends.each do |backend|
            raise "utf8 valid mismatch n=#{len} #{edge} #{backend}" unless SIMD::UTF8.valid?(g_u8v, backend: backend)
            assertions += 1
          end

          g_u8i = a_src.slice(UInt8, len, edge)
          len.times { |i| g_u8i[i] = utf8_invalid[i] }
          backends.each do |backend|
            raise "utf8 invalid mismatch n=#{len} #{edge} #{backend}" unless SIMD::UTF8.valid?(g_u8i, backend: backend) == want_invalid
            assertions += 1
          end

          # 3. Base64 encode and decode (tight-fit and canary tail, the same for all 4 APIs)
          extra = 19
          g_b64_raw = a_src.slice(UInt8, len, edge)
          len.times { |i| g_b64_raw[i] = raw[i] }

          backends.each do |backend|
            # encode (padding: true) — tight-fit + canary tail
            g_enc = a_dst.slice(UInt8, pad_enc_len, edge)
            pad_enc_len.times { |i| g_enc[i] = byte_canary }
            w = SIMD::Base64.encode(g_enc, g_b64_raw, padding: true, backend: backend)
            raise "b64 std enc pad mismatch n=#{len} #{edge} #{backend}" unless w == pad_enc_len && g_enc == want_std_pad
            assertions += 1

            g_enc_wide = a_dst.slice(UInt8, pad_enc_len + extra, edge)
            (pad_enc_len + extra).times { |i| g_enc_wide[i] = byte_canary }
            w2 = SIMD::Base64.encode(g_enc_wide, g_b64_raw, padding: true, backend: backend)
            raise "b64 std enc pad wide mismatch n=#{len} #{edge} #{backend}" unless w2 == pad_enc_len && g_enc_wide[0, w2] == want_std_pad
            extra.times do |j|
              raise "b64 std enc pad canary clobbered n=#{len} #{edge} #{backend}" unless g_enc_wide[w2 + j] == byte_canary
            end
            assertions += 1

            # encode (padding: false) — tight-fit + canary tail
            g_enc_unpad = a_dst.slice(UInt8, unpad_enc_len, edge)
            unpad_enc_len.times { |i| g_enc_unpad[i] = byte_canary }
            w3 = SIMD::Base64.encode(g_enc_unpad, g_b64_raw, padding: false, backend: backend)
            raise "b64 std enc unpad mismatch n=#{len} #{edge} #{backend}" unless w3 == unpad_enc_len && g_enc_unpad == want_std_unpad
            assertions += 1

            g_enc_unpad_wide = a_dst.slice(UInt8, unpad_enc_len + extra, edge)
            (unpad_enc_len + extra).times { |i| g_enc_unpad_wide[i] = byte_canary }
            w4 = SIMD::Base64.encode(g_enc_unpad_wide, g_b64_raw, padding: false, backend: backend)
            raise "b64 std enc unpad wide mismatch n=#{len} #{edge} #{backend}" unless w4 == unpad_enc_len && g_enc_unpad_wide[0, w4] == want_std_unpad
            extra.times do |j|
              raise "b64 std enc unpad canary clobbered n=#{len} #{edge} #{backend}" unless g_enc_unpad_wide[w4 + j] == byte_canary
            end
            assertions += 1

            # encode_urlsafe (padding: false) — tight-fit + canary tail
            g_url_unpad = a_dst.slice(UInt8, unpad_enc_len, edge)
            unpad_enc_len.times { |i| g_url_unpad[i] = byte_canary }
            w5 = SIMD::Base64.encode_urlsafe(g_url_unpad, g_b64_raw, padding: false, backend: backend)
            raise "b64 url enc unpad mismatch n=#{len} #{edge} #{backend}" unless w5 == unpad_enc_len && g_url_unpad == want_url_unpad
            assertions += 1

            g_url_unpad_wide = a_dst.slice(UInt8, unpad_enc_len + extra, edge)
            (unpad_enc_len + extra).times { |i| g_url_unpad_wide[i] = byte_canary }
            w6 = SIMD::Base64.encode_urlsafe(g_url_unpad_wide, g_b64_raw, padding: false, backend: backend)
            raise "b64 url enc unpad wide mismatch n=#{len} #{edge} #{backend}" unless w6 == unpad_enc_len && g_url_unpad_wide[0, w6] == want_url_unpad
            extra.times do |j|
              raise "b64 url enc unpad canary clobbered n=#{len} #{edge} #{backend}" unless g_url_unpad_wide[w6 + j] == byte_canary
            end
            assertions += 1

            # encode_urlsafe (padding: true) — tight-fit + canary tail
            g_url_pad = a_dst.slice(UInt8, pad_enc_len, edge)
            pad_enc_len.times { |i| g_url_pad[i] = byte_canary }
            w7 = SIMD::Base64.encode_urlsafe(g_url_pad, g_b64_raw, padding: true, backend: backend)
            raise "b64 url enc pad mismatch n=#{len} #{edge} #{backend}" unless w7 == pad_enc_len && g_url_pad == want_url_pad
            assertions += 1

            g_url_pad_wide = a_dst.slice(UInt8, pad_enc_len + extra, edge)
            (pad_enc_len + extra).times { |i| g_url_pad_wide[i] = byte_canary }
            w8 = SIMD::Base64.encode_urlsafe(g_url_pad_wide, g_b64_raw, padding: true, backend: backend)
            raise "b64 url enc pad wide mismatch n=#{len} #{edge} #{backend}" unless w8 == pad_enc_len && g_url_pad_wide[0, w8] == want_url_pad
            extra.times do |j|
              raise "b64 url enc pad canary clobbered n=#{len} #{edge} #{backend}" unless g_url_pad_wide[w8 + j] == byte_canary
            end
            assertions += 1
          end

          # Std decode (padded) — tight-fit + canary tail
          g_std_in = a_src.slice(UInt8, pad_enc_len, edge)
          pad_enc_len.times { |i| g_std_in[i] = want_std_pad[i] }
          backends.each do |backend|
            g_dec = a_dst.slice(UInt8, len, edge)
            len.times { |i| g_dec[i] = byte_canary }
            w = SIMD::Base64.decode(g_dec, g_std_in, backend: backend)
            raise "b64 std dec mismatch n=#{len} #{edge} #{backend}" unless w == len && g_dec == raw
            assertions += 1

            g_dec_wide = a_dst.slice(UInt8, len + extra, edge)
            (len + extra).times { |i| g_dec_wide[i] = byte_canary }
            w2 = SIMD::Base64.decode(g_dec_wide, g_std_in, backend: backend)
            raise "b64 std dec wide mismatch n=#{len} #{edge} #{backend}" unless w2 == len && g_dec_wide[0, w2] == raw
            extra.times do |j|
              raise "b64 std dec canary clobbered n=#{len} #{edge} #{backend}" unless g_dec_wide[w2 + j] == byte_canary
            end
            assertions += 1
          end

          # URL decode (unpadded) — tight-fit + canary tail
          g_url_in = a_src.slice(UInt8, unpad_enc_len, edge)
          unpad_enc_len.times { |i| g_url_in[i] = want_url_unpad[i] }
          backends.each do |backend|
            g_dec = a_dst.slice(UInt8, len, edge)
            len.times { |i| g_dec[i] = byte_canary }
            w = SIMD::Base64.decode_urlsafe(g_dec, g_url_in, backend: backend)
            raise "b64 url dec unpad mismatch n=#{len} #{edge} #{backend}" unless w == len && g_dec == raw
            assertions += 1

            g_dec_wide = a_dst.slice(UInt8, len + extra, edge)
            (len + extra).times { |i| g_dec_wide[i] = byte_canary }
            w2 = SIMD::Base64.decode_urlsafe(g_dec_wide, g_url_in, backend: backend)
            raise "b64 url dec unpad wide mismatch n=#{len} #{edge} #{backend}" unless w2 == len && g_dec_wide[0, w2] == raw
            extra.times do |j|
              raise "b64 url dec unpad canary clobbered n=#{len} #{edge} #{backend}" unless g_dec_wide[w2 + j] == byte_canary
            end
            assertions += 1
          end

          # URL decode (padded) — tight-fit + canary tail
          g_url_pad_in = a_src.slice(UInt8, pad_enc_len, edge)
          pad_enc_len.times { |i| g_url_pad_in[i] = want_url_pad[i] }
          backends.each do |backend|
            g_dec = a_dst.slice(UInt8, len, edge)
            len.times { |i| g_dec[i] = byte_canary }
            w = SIMD::Base64.decode_urlsafe(g_dec, g_url_pad_in, backend: backend)
            raise "b64 url dec pad mismatch n=#{len} #{edge} #{backend}" unless w == len && g_dec == raw
            assertions += 1

            g_dec_wide = a_dst.slice(UInt8, len + extra, edge)
            (len + extra).times { |i| g_dec_wide[i] = byte_canary }
            w2 = SIMD::Base64.decode_urlsafe(g_dec_wide, g_url_pad_in, backend: backend)
            raise "b64 url dec pad wide mismatch n=#{len} #{edge} #{backend}" unless w2 == len && g_dec_wide[0, w2] == raw
            extra.times do |j|
              raise "b64 url dec pad canary clobbered n=#{len} #{edge} #{backend}" unless g_dec_wide[w2 + j] == byte_canary
            end
            assertions += 1
          end

          # 4. JSON Stage-1 tight-fit + canary tail
          g_jsrc = a_src.slice(UInt8, len, edge)
          len.times { |i| g_jsrc[i] = json_src[i] }
          backends.each do |backend|
            g_jdst = a_dst.slice(UInt32, want_json.size, edge)
            want_json.size.times { |i| g_jdst[i] = u32_canary }
            w = SIMD::JSON.index_structural(g_jdst, g_jsrc, backend: backend)
            raise "json tight mismatch n=#{len} #{edge} #{backend}" unless w == want_json.size && g_jdst == want_json
            assertions += 1

            extra_json = 17
            g_jwide = a_dst.slice(UInt32, want_json.size + extra_json, edge)
            (want_json.size + extra_json).times { |i| g_jwide[i] = u32_canary }
            w2 = SIMD::JSON.index_structural(g_jwide, g_jsrc, backend: backend)
            raise "json wide mismatch n=#{len} #{edge} #{backend}" unless w2 == want_json.size && g_jwide[0, w2] == want_json
            extra_json.times do |j|
              raise "json canary clobbered n=#{len} #{edge} #{backend}" unless g_jwide[w2 + j] == u32_canary
            end
            assertions += 1
          end
        end
      end

      puts "ENCODING GUARD PASS: #{assertions} protected-memory assertions"
    ensure
      a_src.try &.release
      a_dst.try &.release
    end
  end

  if ARGV == ["--negative-read"]
    EncodingGuard.must_fault(:read)
  elsif ARGV == ["--negative-left"]
    EncodingGuard.must_fault(:left)
  elsif ARGV == ["--negative-write"]
    EncodingGuard.must_fault(:write)
  elsif ARGV.empty?
    EncodingGuard.run
  else
    abort "Usage: encoding_guard_pages [--negative-read | --negative-left | --negative-write]"
  end
{% else %}
  abort "Track 3 guarded memory checks require Linux/x86-64"
{% end %}
